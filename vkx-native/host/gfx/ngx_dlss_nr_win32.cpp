#include "gfx/ngx_dlss_nr_internal.h"

#if defined(__linux__) && defined(__x86_64__)

#include "diag/diag.h"
#include "os/thread.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <linux/futex.h>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace host::gfx::nr_detail {

namespace {

// --------------------------------------------------------------------------- Win32 runtime thunks for nvngx_dlssnr.dll

thread_local uint32_t t_last_error = 0;

struct WinCritSec {
    void* debug_info;
    int32_t lock_count;
    int32_t recursion_count;
    void* owning_thread;
    void* lock_semaphore; // stores std::recursive_mutex*
    uintptr_t spin_count;
};

std::mutex g_cs_init_mu;

std::recursive_mutex* ensure_cs_mutex(WinCritSec* cs) {
    if (!cs)
        return nullptr;
    auto* p = __atomic_load_n(&cs->lock_semaphore, __ATOMIC_ACQUIRE);
    if (p)
        return static_cast<std::recursive_mutex*>(p);
    std::lock_guard<std::mutex> lk(g_cs_init_mu);
    if (!cs->lock_semaphore)
        __atomic_store_n(&cs->lock_semaphore, new std::recursive_mutex(), __ATOMIC_RELEASE);
    return static_cast<std::recursive_mutex*>(cs->lock_semaphore);
}

// Futex-backed Win32 SRWLOCK (8 bytes, zero-initialized).
inline uint32_t* srw_word(void* srw) noexcept {
    return reinterpret_cast<uint32_t*>(srw);
}

// Handle table for Win32 events & files.
struct WinHandleObj {
    enum class Kind { Event, File, Find } kind = Kind::Event;
    // Event state
    bool manual_reset = false;
    bool signaled = false;
    std::mutex mu;
    std::condition_variable cv;
    // File state
    int fd = -1;
};

std::mutex g_handles_mu;
std::unordered_map<uintptr_t, std::unique_ptr<WinHandleObj>> g_handles;
std::atomic<uintptr_t> g_next_handle{0x20000000ull};

uintptr_t alloc_handle(std::unique_ptr<WinHandleObj> obj) {
    uintptr_t h = g_next_handle.fetch_add(4, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_handles_mu);
    g_handles.emplace(h, std::move(obj));
    return h;
}

WinHandleObj* lookup_handle(uintptr_t h) {
    std::lock_guard<std::mutex> lk(g_handles_mu);
    auto it = g_handles.find(h);
    return it != g_handles.end() ? it->second.get() : nullptr;
}

// TLS & FLS tables (private to nvngx_dlssnr.dll).
constexpr uint32_t kMaxTlsSlots = 256u;
std::mutex g_tls_mu;
bool g_tls_used[kMaxTlsSlots]{};
bool g_fls_used[kMaxTlsSlots]{};
using FlsCallback = void(NR_MS_ABI*)(void*);
FlsCallback g_fls_cb[kMaxTlsSlots]{};

struct ThreadTlsState {
    void* tls[kMaxTlsSlots]{};
    void* fls[kMaxTlsSlots]{};
    ~ThreadTlsState() {
        for (uint32_t i = 0; i < kMaxTlsSlots; ++i) {
            void* v = fls[i];
            fls[i] = nullptr;
            FlsCallback cb = nullptr;
            {
                std::lock_guard<std::mutex> lk(g_tls_mu);
                if (g_fls_used[i])
                    cb = g_fls_cb[i];
            }
            if (cb && v)
                cb(v);
        }
    }
};
thread_local ThreadTlsState t_tls_state;

// PE .rsrc directory structures.
struct PeRsrcDir {
    uint32_t characteristics;
    uint32_t time_date_stamp;
    uint16_t major_version;
    uint16_t minor_version;
    uint16_t num_named_entries;
    uint16_t num_id_entries;
};
struct PeRsrcEntry {
    uint32_t name_or_id;
    uint32_t offset_to_data;
};
struct PeRsrcDataEntry {
    uint32_t offset_to_data_rva;
    uint32_t size;
    uint32_t code_page;
    uint32_t reserved;
};

bool rsrc_name_matches_ascii(const uint8_t* rsrc_base, uint32_t name_offset, const char* want) {
    const uint8_t* p = rsrc_base + (name_offset & 0x7FFFFFFFu);
    uint16_t len = 0;
    std::memcpy(&len, p, sizeof(len));
    const auto* w = reinterpret_cast<const uint16_t*>(p + 2);
    size_t want_len = std::strlen(want);
    if (len != want_len)
        return false;
    for (size_t i = 0; i < want_len; ++i) {
        if (std::tolower(static_cast<unsigned char>(w[i] & 0xFFu)) !=
            std::tolower(static_cast<unsigned char>(want[i]))) {
            return false;
        }
    }
    return true;
}

const PeRsrcEntry* find_rsrc_entry(const uint8_t* rsrc_base, uint32_t dir_off, const char* key) {
    const auto* dir = reinterpret_cast<const PeRsrcDir*>(rsrc_base + dir_off);
    const auto* entries = reinterpret_cast<const PeRsrcEntry*>(dir + 1);
    const uint32_t total = static_cast<uint32_t>(dir->num_named_entries) + dir->num_id_entries;
    const uintptr_t kv = reinterpret_cast<uintptr_t>(key);
    const bool is_int = (kv <= 0xFFFFu);
    for (uint32_t i = 0; i < total; ++i) {
        const bool entry_named = (entries[i].name_or_id & 0x80000000u) != 0;
        if (is_int && !entry_named && entries[i].name_or_id == static_cast<uint32_t>(kv))
            return &entries[i];
        if (!is_int && entry_named && rsrc_name_matches_ascii(rsrc_base, entries[i].name_or_id, key))
            return &entries[i];
    }
    return nullptr;
}

void* NR_MS_ABI w_FindResourceA(void* /*hMod*/, const char* lpName, const char* lpType) {
    if (!g_bridge.dll_base || !g_bridge.rsrc_rva || !lpName || !lpType)
        return nullptr;
    const uint8_t* rsrc = g_bridge.dll_base + g_bridge.rsrc_rva;
    const PeRsrcEntry* e_type = find_rsrc_entry(rsrc, 0, lpType);
    if (!e_type || !(e_type->offset_to_data & 0x80000000u))
        return nullptr;
    const PeRsrcEntry* e_name = find_rsrc_entry(rsrc, e_type->offset_to_data & 0x7FFFFFFFu, lpName);
    if (!e_name)
        return nullptr;
    if (!(e_name->offset_to_data & 0x80000000u))
        return const_cast<uint8_t*>(rsrc + e_name->offset_to_data);
    // Level 3 (language): pick first entry.
    const auto* lang_dir = reinterpret_cast<const PeRsrcDir*>(rsrc + (e_name->offset_to_data & 0x7FFFFFFFu));
    const uint32_t nlang = static_cast<uint32_t>(lang_dir->num_named_entries) + lang_dir->num_id_entries;
    if (nlang == 0)
        return nullptr;
    const auto* first_lang = reinterpret_cast<const PeRsrcEntry*>(lang_dir + 1);
    if (first_lang->offset_to_data & 0x80000000u)
        return nullptr;
    return const_cast<uint8_t*>(rsrc + first_lang->offset_to_data);
}

uint32_t NR_MS_ABI w_SizeofResource(void* /*hMod*/, void* hResInfo) {
    if (!hResInfo)
        return 0;
    return reinterpret_cast<const PeRsrcDataEntry*>(hResInfo)->size;
}

void* NR_MS_ABI w_LoadResource(void* /*hMod*/, void* hResInfo) {
    if (!hResInfo || !g_bridge.dll_base)
        return nullptr;
    const auto* e = reinterpret_cast<const PeRsrcDataEntry*>(hResInfo);
    return g_bridge.dll_base + e->offset_to_data_rva;
}

void* NR_MS_ABI w_LockResource(void* hResData) {
    return hResData;
}

// Heap / memory
void* NR_MS_ABI w_GetProcessHeap() {
    return reinterpret_cast<void*>(kProcessHeapSentinel);
}
void* NR_MS_ABI w_HeapAlloc(void*, uint32_t flags, size_t bytes) {
    size_t sz = bytes ? bytes : 1;
    void* p = (flags & 0x8u) ? std::calloc(1, sz) : std::malloc(sz);
    return p;
}
void* NR_MS_ABI w_HeapReAlloc(void*, uint32_t flags, void* mem, size_t bytes) {
    size_t old_sz = mem ? malloc_usable_size(mem) : 0;
    void* p = std::realloc(mem, bytes ? bytes : 1);
    if (p && (flags & 0x8u) && bytes > old_sz)
        std::memset(static_cast<uint8_t*>(p) + old_sz, 0, bytes - old_sz);
    return p;
}
int32_t NR_MS_ABI w_HeapFree(void*, uint32_t, void* mem) {
    std::free(mem);
    return 1;
}
size_t NR_MS_ABI w_HeapSize(void*, uint32_t, const void* mem) {
    return mem ? malloc_usable_size(const_cast<void*>(mem)) : 0;
}
void* NR_MS_ABI w_LocalAlloc(uint32_t flags, size_t bytes) {
    return (flags & 0x40u) ? std::calloc(1, bytes ? bytes : 1) : std::malloc(bytes ? bytes : 1);
}
void* NR_MS_ABI w_LocalFree(void* mem) {
    std::free(mem);
    return nullptr;
}

// Synchronization
int32_t NR_MS_ABI w_InitializeCriticalSectionAndSpinCount(WinCritSec* cs, uint32_t spin) {
    if (!cs)
        return 0;
    std::memset(cs, 0, sizeof(*cs));
    cs->spin_count = spin;
    (void)ensure_cs_mutex(cs);
    return 1;
}
int32_t NR_MS_ABI w_InitializeCriticalSectionEx(WinCritSec* cs, uint32_t spin, uint32_t) {
    return w_InitializeCriticalSectionAndSpinCount(cs, spin);
}
void NR_MS_ABI w_EnterCriticalSection(WinCritSec* cs) {
    if (auto* m = ensure_cs_mutex(cs))
        m->lock();
}
int32_t NR_MS_ABI w_TryEnterCriticalSection(WinCritSec* cs) {
    if (auto* m = ensure_cs_mutex(cs))
        return m->try_lock() ? 1 : 0;
    return 0;
}
void NR_MS_ABI w_LeaveCriticalSection(WinCritSec* cs) {
    if (auto* m = ensure_cs_mutex(cs))
        m->unlock();
}
void NR_MS_ABI w_DeleteCriticalSection(WinCritSec* cs) {
    if (!cs)
        return;
    std::lock_guard<std::mutex> lk(g_cs_init_mu);
    if (cs->lock_semaphore) {
        delete static_cast<std::recursive_mutex*>(cs->lock_semaphore);
        cs->lock_semaphore = nullptr;
    }
}
void NR_MS_ABI w_InitializeSRWLock(void* srw) {
    if (srw)
        *reinterpret_cast<uint64_t*>(srw) = 0;
}
void NR_MS_ABI w_AcquireSRWLockExclusive(void* srw) {
    uint32_t* w = srw_word(srw);
    uint32_t expected = 0;
    if (__atomic_compare_exchange_n(w, &expected, 1u, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
        return;
    while (true) {
        if (expected == 2u || __atomic_compare_exchange_n(w, &expected, 2u, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, 2u, nullptr, nullptr, 0);
        expected = 0;
        if (__atomic_compare_exchange_n(w, &expected, 2u, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
            return;
    }
}
void NR_MS_ABI w_ReleaseSRWLockExclusive(void* srw) {
    uint32_t* w = srw_word(srw);
    if (__atomic_exchange_n(w, 0u, __ATOMIC_RELEASE) == 2u)
        syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}
void NR_MS_ABI w_InitializeSListHead(void* head) {
    if (head)
        std::memset(head, 0, 16);
}
void* NR_MS_ABI w_InterlockedFlushSList(void* head) {
    if (!head)
        return nullptr;
    return __atomic_exchange_n(reinterpret_cast<void**>(head), nullptr, __ATOMIC_ACQ_REL);
}

// Events / Handles
void* NR_MS_ABI w_CreateEventW(void*, int32_t manual_reset, int32_t initial_state, const char16_t*) {
    auto obj = std::make_unique<WinHandleObj>();
    obj->kind = WinHandleObj::Kind::Event;
    obj->manual_reset = (manual_reset != 0);
    obj->signaled = (initial_state != 0);
    return reinterpret_cast<void*>(alloc_handle(std::move(obj)));
}
int32_t NR_MS_ABI w_SetEvent(void* h) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::Event)
        return 0;
    {
        std::lock_guard<std::mutex> lk(o->mu);
        o->signaled = true;
    }
    o->cv.notify_all();
    return 1;
}
int32_t NR_MS_ABI w_ResetEvent(void* h) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::Event)
        return 0;
    std::lock_guard<std::mutex> lk(o->mu);
    o->signaled = false;
    return 1;
}
uint32_t NR_MS_ABI w_WaitForSingleObjectEx(void* h, uint32_t ms, int32_t) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::Event)
        return 0xFFFFFFFFu;
    std::unique_lock<std::mutex> lk(o->mu);
    auto pred = [&] { return o->signaled; };
    bool got = false;
    if (ms == 0xFFFFFFFFu) {
        o->cv.wait(lk, pred);
        got = true;
    } else {
        got = o->cv.wait_for(lk, std::chrono::milliseconds(ms), pred);
    }
    if (!got)
        return 0x00000102u; // WAIT_TIMEOUT
    if (!o->manual_reset)
        o->signaled = false;
    return 0u; // WAIT_OBJECT_0
}
int32_t NR_MS_ABI w_CloseHandle(void* h) {
    uintptr_t key = reinterpret_cast<uintptr_t>(h);
    if (key == kStdInHandle || key == kStdOutHandle || key == kStdErrHandle)
        return 1;
    std::unique_ptr<WinHandleObj> obj;
    {
        std::lock_guard<std::mutex> lk(g_handles_mu);
        auto it = g_handles.find(key);
        if (it == g_handles.end())
            return 0;
        obj = std::move(it->second);
        g_handles.erase(it);
    }
    if (obj && obj->kind == WinHandleObj::Kind::File && obj->fd >= 0)
        ::close(obj->fd);
    return 1;
}

// TLS / FLS
uint32_t NR_MS_ABI w_TlsAlloc() {
    std::lock_guard<std::mutex> lk(g_tls_mu);
    for (uint32_t i = 0; i < kMaxTlsSlots; ++i) {
        if (!g_tls_used[i]) {
            g_tls_used[i] = true;
            return i;
        }
    }
    return 0xFFFFFFFFu;
}
int32_t NR_MS_ABI w_TlsFree(uint32_t idx) {
    if (idx >= kMaxTlsSlots)
        return 0;
    std::lock_guard<std::mutex> lk(g_tls_mu);
    g_tls_used[idx] = false;
    return 1;
}
void* NR_MS_ABI w_TlsGetValue(uint32_t idx) {
    t_last_error = 0;
    return idx < kMaxTlsSlots ? t_tls_state.tls[idx] : nullptr;
}
int32_t NR_MS_ABI w_TlsSetValue(uint32_t idx, void* v) {
    if (idx >= kMaxTlsSlots)
        return 0;
    t_tls_state.tls[idx] = v;
    return 1;
}
uint32_t NR_MS_ABI w_FlsAlloc(FlsCallback cb) {
    std::lock_guard<std::mutex> lk(g_tls_mu);
    for (uint32_t i = 0; i < kMaxTlsSlots; ++i) {
        if (!g_fls_used[i]) {
            g_fls_used[i] = true;
            g_fls_cb[i] = cb;
            return i;
        }
    }
    return 0xFFFFFFFFu;
}
int32_t NR_MS_ABI w_FlsFree(uint32_t idx) {
    if (idx >= kMaxTlsSlots)
        return 0;
    FlsCallback cb = nullptr;
    void* val = t_tls_state.fls[idx];
    t_tls_state.fls[idx] = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_tls_mu);
        cb = g_fls_cb[idx];
        g_fls_used[idx] = false;
        g_fls_cb[idx] = nullptr;
    }
    if (cb && val)
        cb(val);
    return 1;
}
void* NR_MS_ABI w_FlsGetValue(uint32_t idx) {
    t_last_error = 0;
    return idx < kMaxTlsSlots ? t_tls_state.fls[idx] : nullptr;
}
int32_t NR_MS_ABI w_FlsSetValue(uint32_t idx, void* v) {
    if (idx >= kMaxTlsSlots)
        return 0;
    t_tls_state.fls[idx] = v;
    return 1;
}

// Modules / dynamic loading
void* resolve_module_name(const std::string& lower) {
    if (lower.empty())
        return g_bridge.dll_base;
    if (lower.find("nvapi64") != std::string::npos)
        return reinterpret_cast<void*>(kNvapiModule);
    if (lower.find("kernel32") != std::string::npos || lower.find("kernelbase") != std::string::npos)
        return reinterpret_cast<void*>(kKernel32Module);
    if (lower.find("nvngx_dlssnr") != std::string::npos)
        return g_bridge.dll_base;
    if (lower.find("nvngx") != std::string::npos)
        return reinterpret_cast<void*>(kHostNgxCoreModule);
    return nullptr;
}

void* NR_MS_ABI w_GetModuleHandleA(const char* name) {
    return resolve_module_name(name ? host::ascii_lower(name) : std::string{});
}
void* NR_MS_ABI w_GetModuleHandleW(const char16_t* name) {
    return resolve_module_name(name ? host::ascii_lower(utf16_to_utf8(name)) : std::string{});
}
int32_t NR_MS_ABI w_GetModuleHandleExA(uint32_t flags, const char* name_or_addr, void** out_mod) {
    if (!out_mod)
        return 0;
    if (flags & 0x4u) { // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        const auto addr = reinterpret_cast<uintptr_t>(name_or_addr);
        const auto base = reinterpret_cast<uintptr_t>(g_bridge.dll_base);
        if (base && addr >= base && addr < base + g_bridge.dll_image_size)
            *out_mod = g_bridge.dll_base;
        else
            *out_mod = reinterpret_cast<void*>(kHostNgxCoreModule);
        return 1;
    }
    *out_mod = w_GetModuleHandleA(name_or_addr);
    return *out_mod != nullptr ? 1 : 0;
}
int32_t NR_MS_ABI w_GetModuleHandleExW(uint32_t flags, const char16_t* name_or_addr, void** out_mod) {
    if (!out_mod)
        return 0;
    if (flags & 0x4u) {
        const auto addr = reinterpret_cast<uintptr_t>(name_or_addr);
        const auto base = reinterpret_cast<uintptr_t>(g_bridge.dll_base);
        if (base && addr >= base && addr < base + g_bridge.dll_image_size)
            *out_mod = g_bridge.dll_base;
        else
            *out_mod = reinterpret_cast<void*>(kHostNgxCoreModule);
        return 1;
    }
    *out_mod = w_GetModuleHandleW(name_or_addr);
    return *out_mod != nullptr ? 1 : 0;
}
uint32_t NR_MS_ABI w_GetModuleFileNameA(void* hMod, char* buf, uint32_t size) {
    if (!buf || size == 0)
        return 0;
    const std::string& path = (reinterpret_cast<uintptr_t>(hMod) == kHostNgxCoreModule)
                                  ? std::string("C:\\Windows\\System32\\nvngx.dll")
                                  : g_bridge.dll_path;
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(path.size(), size - 1));
    std::memcpy(buf, path.data(), n);
    buf[n] = '\0';
    return n;
}
uint32_t NR_MS_ABI w_GetModuleFileNameW(void* hMod, char16_t* buf, uint32_t size) {
    if (!buf || size == 0)
        return 0;
    const std::u16string path = (reinterpret_cast<uintptr_t>(hMod) == kHostNgxCoreModule)
                                    ? std::u16string(u"C:\\Windows\\System32\\nvngx.dll")
                                    : g_bridge.dll_path_w;
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(path.size(), size - 1));
    std::memcpy(buf, path.data(), n * sizeof(char16_t));
    buf[n] = 0;
    return n;
}
void* NR_MS_ABI w_LoadLibraryW(const char16_t* name) {
    void* h = w_GetModuleHandleW(name);
    if (!h)
        t_last_error = 126u; // ERROR_MOD_NOT_FOUND
    return h;
}
void* NR_MS_ABI w_LoadLibraryExW(const char16_t* name, void*, uint32_t) {
    return w_LoadLibraryW(name);
}
int32_t NR_MS_ABI w_FreeLibrary(void*) {
    return 1;
}
void* NR_MS_ABI w_GetProcAddress(void* hMod, const char* name) {
    if (!hMod || !name)
        return nullptr;
    if (reinterpret_cast<uintptr_t>(hMod) == kNvapiModule) {
        if (std::strcmp(name, "nvapi_QueryInterface") == 0)
            return reinterpret_cast<void*>(&shim_nvapi_QueryInterface);
        return nullptr;
    }
    if (reinterpret_cast<uintptr_t>(hMod) == kKernel32Module && g_bridge.kernel32_registry) {
        return g_bridge.kernel32_registry->lookup("kernel32.dll", name);
    }
    return nullptr;
}

// Pointer encoding, errors, process/thread, timing
void* NR_MS_ABI w_EncodePointer(void* p) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(p) ^ 0x5A5A3C3C12345678ull);
}
void* NR_MS_ABI w_DecodePointer(void* p) {
    return w_EncodePointer(p);
}
uint32_t NR_MS_ABI w_GetLastError() {
    return t_last_error;
}
void NR_MS_ABI w_SetLastError(uint32_t e) {
    t_last_error = e;
}
void* NR_MS_ABI w_GetCurrentProcess() {
    return reinterpret_cast<void*>(~uintptr_t(0));
}
uint32_t NR_MS_ABI w_GetCurrentProcessId() {
    return static_cast<uint32_t>(::getpid());
}
uint32_t NR_MS_ABI w_GetCurrentThreadId() {
    return static_cast<uint32_t>(syscall(SYS_gettid));
}
int32_t NR_MS_ABI w_QueryPerformanceCounter(int64_t* out) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    if (out)
        *out = static_cast<int64_t>(ts.tv_sec) * 1000000000ll + ts.tv_nsec;
    return 1;
}
int32_t NR_MS_ABI w_QueryPerformanceFrequency(int64_t* out) {
    if (out)
        *out = 1000000000ll;
    return 1;
}
void NR_MS_ABI w_GetSystemTimeAsFileTime(uint64_t* out) {
    if (!out)
        return;
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    // Seconds between 1601-01-01 and 1970-01-01 = 11644473600.
    *out =
        (static_cast<uint64_t>(ts.tv_sec) + 11644473600ull) * 10000000ull + static_cast<uint64_t>(ts.tv_nsec) / 100ull;
}
void NR_MS_ABI w_Sleep(uint32_t ms) {
    if (ms == 0)
        sched_yield();
    else
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// Character conversion & locale
int32_t NR_MS_ABI w_MultiByteToWideChar(uint32_t, uint32_t, const char* src, int32_t src_len, char16_t* dst,
                                        int32_t dst_len) {
    if (!src)
        return 0;
    std::string s = (src_len < 0) ? std::string(src) : std::string(src, static_cast<size_t>(src_len));
    std::u16string w = utf8_to_utf16(s);
    const bool include_nul = (src_len < 0);
    const int32_t needed = static_cast<int32_t>(w.size() + (include_nul ? 1u : 0u));
    if (dst_len == 0)
        return needed;
    if (!dst || dst_len < needed) {
        t_last_error = 122u;
        return 0;
    }
    if (!w.empty())
        std::memcpy(dst, w.data(), w.size() * sizeof(char16_t));
    if (include_nul)
        dst[w.size()] = 0;
    return needed;
}
int32_t NR_MS_ABI w_WideCharToMultiByte(uint32_t, uint32_t, const char16_t* src, int32_t src_len, char* dst,
                                        int32_t dst_len, const char*, int32_t* used_default) {
    if (used_default)
        *used_default = 0;
    if (!src)
        return 0;
    std::string s = utf16_to_utf8(src, src_len);
    const bool include_nul = (src_len < 0);
    const int32_t needed = static_cast<int32_t>(s.size() + (include_nul ? 1u : 0u));
    if (dst_len == 0)
        return needed;
    if (!dst || dst_len < needed) {
        t_last_error = 122u;
        return 0;
    }
    if (!s.empty())
        std::memcpy(dst, s.data(), s.size());
    if (include_nul)
        dst[s.size()] = '\0';
    return needed;
}
int32_t NR_MS_ABI w_CompareStringW(uint32_t, uint32_t flags, const char16_t* a, int32_t alen, const char16_t* b,
                                   int32_t blen) {
    std::string sa = utf16_to_utf8(a, alen);
    std::string sb = utf16_to_utf8(b, blen);
    if (flags & 1u) { // NORM_IGNORECASE
        sa = host::ascii_lower(sa);
        sb = host::ascii_lower(sb);
    }
    if (sa < sb)
        return 1; // CSTR_LESS_THAN
    if (sa > sb)
        return 3; // CSTR_GREATER_THAN
    return 2;     // CSTR_EQUAL
}
int32_t NR_MS_ABI w_LCMapStringEx(const char16_t*, uint32_t flags, const char16_t* src, int32_t slen, char16_t* dst,
                                  int32_t dlen, void*, void*, intptr_t) {
    if (!src)
        return 0;
    std::u16string out;
    for (int32_t i = 0; slen < 0 ? (src[i] != 0) : (i < slen); ++i) {
        char16_t c = src[i];
        if (c < 128) {
            if (flags & 0x100u)
                c = static_cast<char16_t>(std::tolower(static_cast<unsigned char>(c)));
            else if (flags & 0x200u)
                c = static_cast<char16_t>(std::toupper(static_cast<unsigned char>(c)));
        }
        out.push_back(c);
    }
    const bool nul = (slen < 0);
    const int32_t need = static_cast<int32_t>(out.size() + (nul ? 1u : 0u));
    if (dlen == 0)
        return need;
    if (!dst || dlen < need)
        return 0;
    if (!out.empty())
        std::memcpy(dst, out.data(), out.size() * sizeof(char16_t));
    if (nul)
        dst[out.size()] = 0;
    return need;
}
int32_t NR_MS_ABI w_LCMapStringW(uint32_t, uint32_t flags, const char16_t* src, int32_t slen, char16_t* dst,
                                 int32_t dlen) {
    return w_LCMapStringEx(nullptr, flags, src, slen, dst, dlen, nullptr, nullptr, 0);
}
int32_t NR_MS_ABI w_GetStringTypeW(uint32_t info_type, const char16_t* src, int32_t len, uint16_t* out) {
    if (!src || !out || info_type != 1u)
        return 0;
    int32_t n = (len < 0) ? 0 : len;
    if (len < 0) {
        while (src[n] != 0)
            ++n;
        ++n;
    }
    for (int32_t i = 0; i < n; ++i) {
        uint16_t t = 0;
        const unsigned char c = src[i] < 128 ? static_cast<unsigned char>(src[i]) : 0;
        if (std::isupper(c))
            t |= 0x0001u;
        if (std::islower(c))
            t |= 0x0002u;
        if (std::isdigit(c))
            t |= 0x0004u;
        if (std::isspace(c))
            t |= 0x0008u;
        if (std::ispunct(c))
            t |= 0x0010u;
        if (std::iscntrl(c))
            t |= 0x0020u;
        if (c == ' ' || c == '\t')
            t |= 0x0040u;
        if (std::isxdigit(c))
            t |= 0x0080u;
        if (std::isalpha(c))
            t |= 0x0100u;
        out[i] = t;
    }
    return 1;
}
uint32_t NR_MS_ABI w_GetACP() {
    return 65001u;
}
uint32_t NR_MS_ABI w_GetOEMCP() {
    return 65001u;
}
int32_t NR_MS_ABI w_GetCPInfo(uint32_t, void* info) {
    if (!info)
        return 0;
    std::memset(info, 0, 20);
    *reinterpret_cast<uint32_t*>(info) = 1u;
    reinterpret_cast<uint8_t*>(info)[4] = '?';
    return 1;
}
int32_t NR_MS_ABI w_IsValidCodePage(uint32_t) {
    return 1;
}
int32_t NR_MS_ABI w_IsValidLocale(uint32_t, uint32_t) {
    return 1;
}
uint32_t NR_MS_ABI w_GetUserDefaultLCID() {
    return 0x0409u;
}
int32_t NR_MS_ABI w_GetLocaleInfoW(uint32_t, uint32_t, char16_t* buf, int32_t cch) {
    if (cch == 0)
        return 1;
    if (buf)
        buf[0] = 0;
    return 1;
}
int32_t NR_MS_ABI w_EnumSystemLocalesW(void*, uint32_t) {
    return 1;
}
int32_t NR_MS_ABI w_GetDateFormatW(uint32_t, uint32_t, const void*, const char16_t*, char16_t* out, int32_t cch) {
    if (cch == 0)
        return 1;
    if (out)
        out[0] = 0;
    return 1;
}
int32_t NR_MS_ABI w_GetTimeFormatW(uint32_t, uint32_t, const void*, const char16_t*, char16_t* out, int32_t cch) {
    if (cch == 0)
        return 1;
    if (out)
        out[0] = 0;
    return 1;
}
uint32_t NR_MS_ABI w_GetTimeZoneInformation(void* tzi) {
    if (tzi)
        std::memset(tzi, 0, 172);
    return 0;
}

// File I/O (used for optional NGX log files)
void* NR_MS_ABI w_CreateFileW(const char16_t* name, uint32_t access, uint32_t, void*, uint32_t disp, uint32_t, void*) {
    if (!name)
        return reinterpret_cast<void*>(~uintptr_t(0));
    std::string path = normalize_win_path(utf16_to_utf8(name));
    int flags = 0;
    const bool want_r = (access & 0x80000000u) != 0;
    const bool want_w = (access & 0x40000000u) != 0;
    flags = (want_r && want_w) ? O_RDWR : (want_w ? O_WRONLY : O_RDONLY);
    switch (disp) {
    case 1:
        flags |= O_CREAT | O_EXCL;
        break; // CREATE_NEW
    case 2:
        flags |= O_CREAT | O_TRUNC;
        break; // CREATE_ALWAYS
    case 3:
        break; // OPEN_EXISTING
    case 4:
        flags |= O_CREAT;
        break; // OPEN_ALWAYS
    case 5:
        flags |= O_TRUNC;
        break; // TRUNCATE_EXISTING
    default:
        break;
    }
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        t_last_error = 2u; // ERROR_FILE_NOT_FOUND
        return reinterpret_cast<void*>(~uintptr_t(0));
    }
    auto obj = std::make_unique<WinHandleObj>();
    obj->kind = WinHandleObj::Kind::File;
    obj->fd = fd;
    return reinterpret_cast<void*>(alloc_handle(std::move(obj)));
}
int32_t NR_MS_ABI w_WriteFile(void* h, const void* buf, uint32_t len, uint32_t* written, void*) {
    if (written)
        *written = 0;
    uintptr_t k = reinterpret_cast<uintptr_t>(h);
    int fd = -1;
    if (k == kStdOutHandle)
        fd = STDOUT_FILENO;
    else if (k == kStdErrHandle)
        fd = STDERR_FILENO;
    else if (auto* o = lookup_handle(k); o && o->kind == WinHandleObj::Kind::File)
        fd = o->fd;
    if (fd < 0)
        return 0;
    ssize_t n = ::write(fd, buf, len);
    if (n < 0)
        return 0;
    if (written)
        *written = static_cast<uint32_t>(n);
    return 1;
}
int32_t NR_MS_ABI w_ReadFile(void* h, void* buf, uint32_t len, uint32_t* read_n, void*) {
    if (read_n)
        *read_n = 0;
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::File || o->fd < 0)
        return 0;
    ssize_t n = ::read(o->fd, buf, len);
    if (n < 0)
        return 0;
    if (read_n)
        *read_n = static_cast<uint32_t>(n);
    return 1;
}
int32_t NR_MS_ABI w_SetFilePointerEx(void* h, int64_t dist, int64_t* out_pos, uint32_t method) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::File || o->fd < 0)
        return 0;
    int whence = (method == 1) ? SEEK_CUR : (method == 2 ? SEEK_END : SEEK_SET);
    off_t p = ::lseek(o->fd, dist, whence);
    if (p < 0)
        return 0;
    if (out_pos)
        *out_pos = static_cast<int64_t>(p);
    return 1;
}
int32_t NR_MS_ABI w_SetEndOfFile(void* h) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::File || o->fd < 0)
        return 0;
    off_t p = ::lseek(o->fd, 0, SEEK_CUR);
    return p >= 0 && ::ftruncate(o->fd, p) == 0 ? 1 : 0;
}
int32_t NR_MS_ABI w_GetFileSizeEx(void* h, int64_t* out_sz) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (!o || o->kind != WinHandleObj::Kind::File || o->fd < 0)
        return 0;
    struct stat st{};
    if (::fstat(o->fd, &st) != 0)
        return 0;
    if (out_sz)
        *out_sz = static_cast<int64_t>(st.st_size);
    return 1;
}
int32_t NR_MS_ABI w_FlushFileBuffers(void* h) {
    auto* o = lookup_handle(reinterpret_cast<uintptr_t>(h));
    if (o && o->kind == WinHandleObj::Kind::File && o->fd >= 0)
        ::fsync(o->fd);
    return 1;
}
uint32_t NR_MS_ABI w_GetFileAttributesW(const char16_t* name) {
    if (!name)
        return 0xFFFFFFFFu;
    std::string path = normalize_win_path(utf16_to_utf8(name));
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        t_last_error = 2u;
        return 0xFFFFFFFFu;
    }
    return S_ISDIR(st.st_mode) ? 0x10u : 0x80u;
}
uint32_t NR_MS_ABI w_GetFullPathNameW(const char16_t* name, uint32_t buf_len, char16_t* buf, char16_t** file_part) {
    if (file_part)
        *file_part = nullptr;
    if (!name)
        return 0;
    std::u16string w(name);
    if (buf_len == 0 || !buf)
        return static_cast<uint32_t>(w.size() + 1);
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(w.size(), buf_len - 1));
    std::memcpy(buf, w.data(), n * sizeof(char16_t));
    buf[n] = 0;
    return n;
}
void* NR_MS_ABI w_FindFirstFileExW(const char16_t*, uint32_t, void*, uint32_t, void*, uint32_t) {
    t_last_error = 2u;
    return reinterpret_cast<void*>(~uintptr_t(0));
}
int32_t NR_MS_ABI w_FindNextFileW(void*, void*) {
    return 0;
}
int32_t NR_MS_ABI w_FindClose(void*) {
    return 1;
}

// Environment, console, debug, version, registry, SEH
const char* NR_MS_ABI w_GetCommandLineA() {
    return "vkx-host";
}
const char16_t* NR_MS_ABI w_GetCommandLineW() {
    return u"vkx-host";
}
char16_t* NR_MS_ABI w_GetEnvironmentStringsW() {
    auto* p = static_cast<char16_t*>(std::calloc(2, sizeof(char16_t)));
    return p;
}
int32_t NR_MS_ABI w_FreeEnvironmentStringsW(char16_t* p) {
    std::free(p);
    return 1;
}
int32_t NR_MS_ABI w_SetEnvironmentVariableW(const char16_t*, const char16_t*) {
    return 1;
}
void NR_MS_ABI w_GetStartupInfoW(void* si) {
    if (si) {
        std::memset(si, 0, 104);
        *reinterpret_cast<uint32_t*>(si) = 104u;
    }
}
uint32_t NR_MS_ABI w_GetSystemDirectoryW(char16_t* buf, uint32_t sz) {
    const std::u16string s = u"C:\\Windows\\System32";
    if (!buf || sz == 0)
        return static_cast<uint32_t>(s.size() + 1);
    uint32_t n = static_cast<uint32_t>(std::min<size_t>(s.size(), sz - 1));
    std::memcpy(buf, s.data(), n * sizeof(char16_t));
    buf[n] = 0;
    return n;
}
void* NR_MS_ABI w_GetStdHandle(uint32_t n) {
    if (n == static_cast<uint32_t>(-10))
        return reinterpret_cast<void*>(kStdInHandle);
    if (n == static_cast<uint32_t>(-11))
        return reinterpret_cast<void*>(kStdOutHandle);
    if (n == static_cast<uint32_t>(-12))
        return reinterpret_cast<void*>(kStdErrHandle);
    return reinterpret_cast<void*>(~uintptr_t(0));
}
int32_t NR_MS_ABI w_SetStdHandle(uint32_t, void*) {
    return 1;
}
uint32_t NR_MS_ABI w_GetFileType(void* h) {
    uintptr_t k = reinterpret_cast<uintptr_t>(h);
    if (k == kStdInHandle || k == kStdOutHandle || k == kStdErrHandle)
        return 2u; // FILE_TYPE_CHAR
    return lookup_handle(k) ? 1u : 0u;
}
int32_t NR_MS_ABI w_GetConsoleMode(void*, uint32_t* mode) {
    if (mode)
        *mode = 0;
    return 0;
}
uint32_t NR_MS_ABI w_GetConsoleOutputCP() {
    return 65001u;
}
void* NR_MS_ABI w_GetConsoleWindow() {
    return nullptr;
}
int32_t NR_MS_ABI w_AllocConsole() {
    return 0;
}
int32_t NR_MS_ABI w_SetConsoleTitleA(const char*) {
    return 0;
}
int32_t NR_MS_ABI w_ReadConsoleW(void*, void*, uint32_t, uint32_t* read_n, void*) {
    if (read_n)
        *read_n = 0;
    return 0;
}
int32_t NR_MS_ABI w_WriteConsoleA(void*, const void*, uint32_t len, uint32_t* written, void*) {
    if (written)
        *written = len;
    return 1;
}
int32_t NR_MS_ABI w_WriteConsoleW(void*, const void*, uint32_t len, uint32_t* written, void*) {
    if (written)
        *written = len;
    return 1;
}
void NR_MS_ABI w_OutputDebugStringA(const char*) {}
void NR_MS_ABI w_OutputDebugStringW(const char16_t*) {}
int32_t NR_MS_ABI w_IsDebuggerPresent() {
    return 0;
}
int32_t NR_MS_ABI w_IsProcessorFeaturePresent(uint32_t feat) {
    // True for standard x86-64 features (SSE/SSE2/SSE3/AVX/AVX2/CMPXCHG16B/FASTFAIL).
    return feat <= 40u ? 1 : 0;
}
uint64_t NR_MS_ABI w_VerSetConditionMask(uint64_t mask, uint32_t, uint8_t) {
    return mask;
}
int32_t NR_MS_ABI w_VerifyVersionInfoW(void*, uint32_t, uint64_t) {
    return 1;
}
void NR_MS_ABI w_RtlCaptureContext(void* ctx) {
    if (ctx)
        std::memset(ctx, 0, 1232);
}
void* NR_MS_ABI w_RtlLookupFunctionEntry(uint64_t, uint64_t* base, void*) {
    if (base)
        *base = reinterpret_cast<uint64_t>(g_bridge.dll_base);
    return nullptr;
}
void* NR_MS_ABI w_RtlPcToFileHeader(void* pc, void** base) {
    const auto p = reinterpret_cast<uintptr_t>(pc);
    const auto b = reinterpret_cast<uintptr_t>(g_bridge.dll_base);
    void* res = (b && p >= b && p < b + g_bridge.dll_image_size) ? g_bridge.dll_base : nullptr;
    if (base)
        *base = res;
    return res;
}
void NR_MS_ABI w_RtlUnwind(void*, void*, void*, void*) {}
void NR_MS_ABI w_RtlUnwindEx(void*, void*, void*, void*, void*, void*) {}
void* NR_MS_ABI w_RtlVirtualUnwind(uint32_t, uint64_t, uint64_t, void*, void*, void**, uint64_t*, void*) {
    return nullptr;
}
void NR_MS_ABI w_RaiseException(uint32_t code, uint32_t, uint32_t, const uintptr_t*) {
    DIAG(gpu_dlss_failed, "type=nr_win32_exception code=%#x", code);
    std::abort();
}
void* NR_MS_ABI w_SetUnhandledExceptionFilter(void*) {
    return nullptr;
}
int32_t NR_MS_ABI w_UnhandledExceptionFilter(void*) {
    return 0;
}
void NR_MS_ABI w_ExitProcess(uint32_t code) {
    host::os::exit_now(static_cast<int>(code));
}
int32_t NR_MS_ABI w_TerminateProcess(void*, uint32_t code) {
    host::os::exit_now(static_cast<int>(code));
}

// ADVAPI32 / VERSION / USER32
int32_t NR_MS_ABI w_RegOpenKeyExW(void*, const char16_t*, uint32_t, uint32_t, void** out_key) {
    if (out_key)
        *out_key = nullptr;
    return 2; // ERROR_FILE_NOT_FOUND
}
int32_t NR_MS_ABI w_RegQueryValueExW(void*, const char16_t*, uint32_t*, uint32_t*, uint8_t*, uint32_t*) {
    return 2;
}
int32_t NR_MS_ABI w_RegCloseKey(void*) {
    return 0;
}
uint32_t NR_MS_ABI w_GetFileVersionInfoSizeA(const char*, uint32_t* h) {
    if (h)
        *h = 0;
    return 0;
}
int32_t NR_MS_ABI w_GetFileVersionInfoA(const char*, uint32_t, uint32_t, void*) {
    return 0;
}
int32_t NR_MS_ABI w_VerQueryValueA(const void*, const char*, void**, uint32_t*) {
    return 0;
}
uint32_t NR_MS_ABI w_GetWindowThreadProcessId(void*, uint32_t* pid) {
    if (pid)
        *pid = w_GetCurrentProcessId();
    return w_GetCurrentThreadId();
}

} // namespace

void bind_win32_imports(host::ImportRegistry& reg) {
    auto k = [&](const char* sym, auto fn) { reg.bind("KERNEL32.dll", sym, reinterpret_cast<void*>(fn)); };
    k("AcquireSRWLockExclusive", &w_AcquireSRWLockExclusive);
    k("AllocConsole", &w_AllocConsole);
    k("CloseHandle", &w_CloseHandle);
    k("CompareStringW", &w_CompareStringW);
    k("CreateEventW", &w_CreateEventW);
    k("CreateFileW", &w_CreateFileW);
    k("DecodePointer", &w_DecodePointer);
    k("DeleteCriticalSection", &w_DeleteCriticalSection);
    k("EncodePointer", &w_EncodePointer);
    k("EnterCriticalSection", &w_EnterCriticalSection);
    k("EnumSystemLocalesW", &w_EnumSystemLocalesW);
    k("ExitProcess", &w_ExitProcess);
    k("FindClose", &w_FindClose);
    k("FindFirstFileExW", &w_FindFirstFileExW);
    k("FindNextFileW", &w_FindNextFileW);
    k("FindResourceA", &w_FindResourceA);
    k("FlsAlloc", &w_FlsAlloc);
    k("FlsFree", &w_FlsFree);
    k("FlsGetValue", &w_FlsGetValue);
    k("FlsSetValue", &w_FlsSetValue);
    k("FlushFileBuffers", &w_FlushFileBuffers);
    k("FreeEnvironmentStringsW", &w_FreeEnvironmentStringsW);
    k("FreeLibrary", &w_FreeLibrary);
    k("GetACP", &w_GetACP);
    k("GetCPInfo", &w_GetCPInfo);
    k("GetCommandLineA", &w_GetCommandLineA);
    k("GetCommandLineW", &w_GetCommandLineW);
    k("GetConsoleMode", &w_GetConsoleMode);
    k("GetConsoleOutputCP", &w_GetConsoleOutputCP);
    k("GetConsoleWindow", &w_GetConsoleWindow);
    k("GetCurrentProcess", &w_GetCurrentProcess);
    k("GetCurrentProcessId", &w_GetCurrentProcessId);
    k("GetCurrentThreadId", &w_GetCurrentThreadId);
    k("GetDateFormatW", &w_GetDateFormatW);
    k("GetEnvironmentStringsW", &w_GetEnvironmentStringsW);
    k("GetFileAttributesW", &w_GetFileAttributesW);
    k("GetFileSizeEx", &w_GetFileSizeEx);
    k("GetFileType", &w_GetFileType);
    k("GetFullPathNameW", &w_GetFullPathNameW);
    k("GetLastError", &w_GetLastError);
    k("GetLocaleInfoW", &w_GetLocaleInfoW);
    k("GetModuleFileNameA", &w_GetModuleFileNameA);
    k("GetModuleFileNameW", &w_GetModuleFileNameW);
    k("GetModuleHandleA", &w_GetModuleHandleA);
    k("GetModuleHandleExA", &w_GetModuleHandleExA);
    k("GetModuleHandleExW", &w_GetModuleHandleExW);
    k("GetModuleHandleW", &w_GetModuleHandleW);
    k("GetOEMCP", &w_GetOEMCP);
    k("GetProcAddress", &w_GetProcAddress);
    k("GetProcessHeap", &w_GetProcessHeap);
    k("GetStartupInfoW", &w_GetStartupInfoW);
    k("GetStdHandle", &w_GetStdHandle);
    k("GetStringTypeW", &w_GetStringTypeW);
    k("GetSystemDirectoryW", &w_GetSystemDirectoryW);
    k("GetSystemTimeAsFileTime", &w_GetSystemTimeAsFileTime);
    k("GetTimeFormatW", &w_GetTimeFormatW);
    k("GetTimeZoneInformation", &w_GetTimeZoneInformation);
    k("GetUserDefaultLCID", &w_GetUserDefaultLCID);
    k("HeapAlloc", &w_HeapAlloc);
    k("HeapFree", &w_HeapFree);
    k("HeapReAlloc", &w_HeapReAlloc);
    k("HeapSize", &w_HeapSize);
    k("InitializeCriticalSectionAndSpinCount", &w_InitializeCriticalSectionAndSpinCount);
    k("InitializeCriticalSectionEx", &w_InitializeCriticalSectionEx);
    k("InitializeSListHead", &w_InitializeSListHead);
    k("InitializeSRWLock", &w_InitializeSRWLock);
    k("InterlockedFlushSList", &w_InterlockedFlushSList);
    k("IsDebuggerPresent", &w_IsDebuggerPresent);
    k("IsProcessorFeaturePresent", &w_IsProcessorFeaturePresent);
    k("IsValidCodePage", &w_IsValidCodePage);
    k("IsValidLocale", &w_IsValidLocale);
    k("LCMapStringEx", &w_LCMapStringEx);
    k("LCMapStringW", &w_LCMapStringW);
    k("LeaveCriticalSection", &w_LeaveCriticalSection);
    k("LoadLibraryExW", &w_LoadLibraryExW);
    k("LoadLibraryW", &w_LoadLibraryW);
    k("LoadResource", &w_LoadResource);
    k("LocalAlloc", &w_LocalAlloc);
    k("LocalFree", &w_LocalFree);
    k("LockResource", &w_LockResource);
    k("MultiByteToWideChar", &w_MultiByteToWideChar);
    k("OutputDebugStringA", &w_OutputDebugStringA);
    k("OutputDebugStringW", &w_OutputDebugStringW);
    k("QueryPerformanceCounter", &w_QueryPerformanceCounter);
    k("QueryPerformanceFrequency", &w_QueryPerformanceFrequency);
    k("RaiseException", &w_RaiseException);
    k("ReadConsoleW", &w_ReadConsoleW);
    k("ReadFile", &w_ReadFile);
    k("ReleaseSRWLockExclusive", &w_ReleaseSRWLockExclusive);
    k("ResetEvent", &w_ResetEvent);
    k("RtlCaptureContext", &w_RtlCaptureContext);
    k("RtlLookupFunctionEntry", &w_RtlLookupFunctionEntry);
    k("RtlPcToFileHeader", &w_RtlPcToFileHeader);
    k("RtlUnwind", &w_RtlUnwind);
    k("RtlUnwindEx", &w_RtlUnwindEx);
    k("RtlVirtualUnwind", &w_RtlVirtualUnwind);
    k("SetConsoleTitleA", &w_SetConsoleTitleA);
    k("SetEndOfFile", &w_SetEndOfFile);
    k("SetEnvironmentVariableW", &w_SetEnvironmentVariableW);
    k("SetEvent", &w_SetEvent);
    k("SetFilePointerEx", &w_SetFilePointerEx);
    k("SetLastError", &w_SetLastError);
    k("SetStdHandle", &w_SetStdHandle);
    k("SetUnhandledExceptionFilter", &w_SetUnhandledExceptionFilter);
    k("SizeofResource", &w_SizeofResource);
    k("Sleep", &w_Sleep);
    k("TerminateProcess", &w_TerminateProcess);
    k("TlsAlloc", &w_TlsAlloc);
    k("TlsFree", &w_TlsFree);
    k("TlsGetValue", &w_TlsGetValue);
    k("TlsSetValue", &w_TlsSetValue);
    k("TryEnterCriticalSection", &w_TryEnterCriticalSection);
    k("UnhandledExceptionFilter", &w_UnhandledExceptionFilter);
    k("VerSetConditionMask", &w_VerSetConditionMask);
    k("VerifyVersionInfoW", &w_VerifyVersionInfoW);
    k("WaitForSingleObjectEx", &w_WaitForSingleObjectEx);
    k("WideCharToMultiByte", &w_WideCharToMultiByte);
    k("WriteConsoleA", &w_WriteConsoleA);
    k("WriteConsoleW", &w_WriteConsoleW);
    k("WriteFile", &w_WriteFile);

    reg.bind("ADVAPI32.dll", "RegOpenKeyExW", reinterpret_cast<void*>(&w_RegOpenKeyExW));
    reg.bind("ADVAPI32.dll", "RegQueryValueExW", reinterpret_cast<void*>(&w_RegQueryValueExW));
    reg.bind("ADVAPI32.dll", "RegCloseKey", reinterpret_cast<void*>(&w_RegCloseKey));

    reg.bind("VERSION.dll", "GetFileVersionInfoSizeA", reinterpret_cast<void*>(&w_GetFileVersionInfoSizeA));
    reg.bind("VERSION.dll", "GetFileVersionInfoA", reinterpret_cast<void*>(&w_GetFileVersionInfoA));
    reg.bind("VERSION.dll", "VerQueryValueA", reinterpret_cast<void*>(&w_VerQueryValueA));

    reg.bind("USER32.dll", "GetWindowThreadProcessId", reinterpret_cast<void*>(&w_GetWindowThreadProcessId));
}

} // namespace host::gfx::nr_detail

#endif
