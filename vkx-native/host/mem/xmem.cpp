// CPU side of the console memory manager. Call sites quoted here are in title.exe and were read with
// native/x.

#include "mem/xmem.h"
#include "diag/config_parse.h"
#include "diag/diag.h"
#include "os/clock.h"
#include "os/self.h"
#include "os/thread_safety.h"
#include "os/vm.h"
#include "win32/win32_api.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "loader/import_registry.h"
#include "threads/guest_thread.h"

namespace host::mem {
namespace {

// ---------------------------------------------------------------- Windows and XMem constants
constexpr uint32_t kMemCommit = 0x1000;
constexpr uint32_t kMemReserve = 0x2000;
constexpr uint32_t kMemReplacePlaceholder = 0x4000;
constexpr uint32_t kMemReservePlaceholder = 0x40000;
constexpr uint32_t kMemPhysical = 0x400000;
constexpr uint32_t kMemLargePages = 0x20000000;
constexpr uint32_t kMem64kPages = kMemLargePages | kMemPhysical;
constexpr uint32_t kKnownAllocType =
    kMemCommit | kMemReserve | kMemReplacePlaceholder | kMemReservePlaceholder | kMemPhysical | kMemLargePages;

constexpr uint32_t kFreeDecommit = 0x4000;
constexpr uint32_t kFreeRelease = 0x8000;
constexpr uint32_t kFreePreservePlaceholder = 0x2;

constexpr uint32_t kAttrCpu = 0x1;       // XMEM_CPU
constexpr uint32_t kAttrGraphics = 0x2;  // XMEM_GRAPHICS (0x3 = CPU | 0x2; places region in GPU window)
constexpr uint32_t kAttrLow4G = 0x4;     // XMEM_GRAPHICS_32BIT_ADDRESS (0x7 = GRAPHICS | 0x4; below 4 GiB)
constexpr uint32_t kAttrTool = 0x10;     // XMEM_TOOL (tools partition)
constexpr uint32_t kAttrMappable = 0x20; // XMEM_MAPPABLE (required for XMemMapPhysicalPages[Scatter])
constexpr uint32_t kAttr2MbAlign = 0x40; // XMEM_2MB_ALIGN (2 MiB virtual address alignment)
constexpr uint32_t kAttrPolicy = 0x80 | 0x100 | 0x200; // bandwidth policy (XMEM_STANDARD/GPU_OPTIMAL_BANDWIDTH_*)
constexpr uint32_t kAttrAddrBitsMask = 0x7000;         // XMEM_46BIT_ADDRESS (0x1000) .. XMEM_40BIT_ADDRESS (0x7000)
constexpr uint32_t kKnownAttr =
    kAttrCpu | kAttrGraphics | kAttrLow4G | kAttrTool | kAttrMappable | kAttr2MbAlign | kAttrPolicy | kAttrAddrBitsMask;

constexpr uint32_t kPageNoAccess = 0x01;
constexpr uint32_t kPageReadOnly = 0x02;
constexpr uint32_t kPageReadWrite = 0x04;
constexpr uint32_t kPageWriteCombine = 0x400;
constexpr uint32_t kGfxNoAccess = 0x800;
constexpr uint32_t kGfxReadOnly = 0x1000;
constexpr uint32_t kGfxReadWrite = 0x2000;
constexpr uint32_t kGfxExecuteRead = 0x8000;
constexpr uint32_t kGfxCoherent = 0x20000;
constexpr uint32_t kGfxNoCache = 0x40000;
constexpr uint32_t kKnownProtect = kPageNoAccess | kPageReadOnly | kPageReadWrite | kPageWriteCombine | kGfxNoAccess |
                                   kGfxReadOnly | kGfxReadWrite | kGfxExecuteRead | kGfxCoherent | kGfxNoCache;

constexpr uint32_t kErrorNotEnoughMemory = 8;
constexpr uint32_t kErrorInvalidParameter = 87;
constexpr uint32_t kErrorInvalidAddress = 487;

// XMemAllocatePhysicalPages flags (GDK xmem.h): bandwidth policy, XMEM_TOOL, XMEM_2MB_CLUSTERS (0x20000000),
// plus optional 32-bit XMemMakeTag in the upper 32 bits of the ULONGLONG XMemFlags parameter.
constexpr uint32_t kPhysKnownFlags = kAttrTool | kAttrPolicy | kMemLargePages;
constexpr uint32_t kXMemTransferTitleToSystem = 0;
constexpr uint32_t kXMemTransferToolsToSystem = 1;
constexpr uint32_t kXMemTransferToolsToTitle = 2;
constexpr uint32_t kD3D12VmFlagLegacyLowerBound = 1;
constexpr uint32_t kD3D12VmMaxPageTable4MbPages = 33;
constexpr uint32_t kD3D12VmMaxFramePreserveBytes = 64u * 1024u * 1024u;
constexpr int32_t kHrOk = 0;
constexpr int32_t kHrInvalidArg = static_cast<int32_t>(0x80070057u);

constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

// ---------------------------------------------------------------- loud stop
std::function<std::string(uint64_t)> g_describe;

[[noreturn]] void stop(uint64_t caller, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
[[noreturn]] void stop(uint64_t caller, const char* fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    std::string where = g_describe ? g_describe(caller) : std::string();
    char q[600], qw[300];
    DIAG_STOP(host_unimplemented, kUnimplementedExitCode, "component=xmem caller=%#llx at=%s text=%s",
              static_cast<unsigned long long>(caller), diag::quote(qw, sizeof qw, where.c_str()),
              diag::quote(q, sizeof q, msg));
}

using host::win32::set_last_error;

// ---------------------------------------------------------------- protections
bool decode_protect(uint32_t protect, Visibility& v) {
    if (protect & ~kKnownProtect)
        return false;
    switch (protect & 0xff) {
    case kPageNoAccess:
        v.cpu = CpuAccess::None;
        break;
    case kPageReadOnly:
        v.cpu = CpuAccess::Read;
        break;
    case kPageReadWrite:
        v.cpu = CpuAccess::ReadWrite;
        break;
    default:
        return false;
    }
    v.cpu_write_combine = protect & kPageWriteCombine;
    switch (protect & (kGfxNoAccess | kGfxReadOnly | kGfxReadWrite | kGfxExecuteRead)) {
    case 0:
    case kGfxNoAccess:
        v.gpu = GpuAccess::None;
        break;
    case kGfxReadOnly:
        v.gpu = GpuAccess::Read;
        break;
    case kGfxReadWrite:
        v.gpu = GpuAccess::ReadWrite;
        break;
    case kGfxExecuteRead:
        v.gpu = GpuAccess::ExecuteRead;
        break;
    default:
        return false;
    }
    v.gpu_coherent = protect & kGfxCoherent;
    v.gpu_nocache = protect & kGfxNoCache;
    return true;
}

os::Access cpu_access(uint32_t protect) {
    switch (protect & 0xff) {
    case kPageReadOnly:
        return os::Access::read;
    case kPageReadWrite:
        return os::Access::read_write;
    default:
        return os::Access::none;
    }
}

// ---------------------------------------------------------------- frames
class FrameAllocator {
  public:
    void init() {
        bits_.assign(kMaxFrames / 64, 0);
        bits_[0] = 1; // index 0 is never a frame: frame id 0 means "unmap"
        used_ = 1;
        hint_ = 1;
        // Written once now (6 MiB) so the scatter path never takes a first-touch fault on them.
        map_count_.reset(static_cast<uint16_t*>(std::malloc(kMaxFrames * sizeof(uint16_t))));
        cls_.reset(static_cast<uint8_t*>(std::malloc(kMaxFrames)));
        std::memset(map_count_.get(), 0, kMaxFrames * sizeof(uint16_t));
        std::memset(cls_.get(), 0, kMaxFrames);
    }
    uint64_t free_count() const { return kMaxFrames - used_; }
    uint64_t in_use() const { return used_ - 1; }
    bool allocated(uint64_t i) const { return i < kMaxFrames && (bits_[i >> 6] >> (i & 63) & 1); }

    // Allocates n frames, one contiguous run aligned to `align` frames if one exists, else the lowest free runs.
    bool alloc(uint64_t n, uint64_t align, std::vector<std::pair<uint64_t, uint64_t>>& runs) {
        runs.clear();
        if (n == 0 || n > free_count())
            return false;
        for (uint64_t i = hint_;;) {
            i = next_zero(i);
            i = align_up(i, align);
            if (i + n > kMaxFrames)
                break;
            uint64_t j = next_one(i, i + n);
            if (j >= i + n) {
                set_range(i, n, true);
                runs.emplace_back(i, n);
                if (i == hint_)
                    hint_ = i + n;
                return true;
            }
            i = j + 1;
        }
        uint64_t left = n;
        for (uint64_t i = hint_; left;) {
            i = next_zero(i);
            uint64_t j = std::min(next_one(i, i + left), i + left);
            set_range(i, j - i, true);
            runs.emplace_back(i, j - i);
            left -= j - i;
            i = j;
        }
        hint_ = next_zero(hint_);
        return true;
    }
    void free_run(uint64_t start, uint64_t n) {
        set_range(start, n, false);
        hint_ = std::min(hint_, start);
    }
    uint16_t& map_count(uint64_t i) { return map_count_.get()[i]; }
    uint8_t& cls(uint64_t i) { return cls_.get()[i]; }

  private:
    struct FreeDeleter {
        void operator()(void* p) const { std::free(p); }
    };
    uint64_t next_zero(uint64_t i) const {
        uint64_t w = i >> 6;
        if (w >= bits_.size())
            return kMaxFrames;
        uint64_t m = ~bits_[w] & (~0ull << (i & 63));
        while (!m) {
            if (++w >= bits_.size())
                return kMaxFrames;
            m = ~bits_[w];
        }
        return (w << 6) + __builtin_ctzll(m);
    }
    uint64_t next_one(uint64_t i, uint64_t limit) const {
        uint64_t w = i >> 6;
        if (w >= bits_.size())
            return kMaxFrames;
        uint64_t m = bits_[w] & (~0ull << (i & 63));
        while (!m) {
            if (++w >= bits_.size() || (w << 6) >= limit)
                return std::max<uint64_t>(limit, std::min<uint64_t>(w << 6, kMaxFrames));
            m = bits_[w];
        }
        return (w << 6) + __builtin_ctzll(m);
    }
    void set_range(uint64_t start, uint64_t n, bool on) {
        uint64_t i = start, end = start + n;
        while (i < end) {
            uint64_t w = i >> 6, b = i & 63, take = std::min<uint64_t>(64 - b, end - i);
            uint64_t mask = (take == 64 ? ~0ull : ((1ull << take) - 1)) << b;
            if (on)
                bits_[w] |= mask;
            else
                bits_[w] &= ~mask;
            i += take;
        }
        used_ = on ? used_ + n : used_ - n;
    }

    std::vector<uint64_t> bits_;
    uint64_t used_ = 0;
    uint64_t hint_ = 1;
    std::unique_ptr<uint16_t, FreeDeleter> map_count_;
    std::unique_ptr<uint8_t, FreeDeleter> cls_;
};

// ---------------------------------------------------------------- address windows
class WindowAllocator {
  public:
    void init(uint64_t lo, uint64_t hi) {
        free_.clear();
        free_[lo] = hi - lo;
    }
    uint64_t alloc(uint64_t size, uint64_t align) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            uint64_t b = align_up(it->first, align), end = it->first + it->second;
            if (b + size > end || b + size < b)
                continue;
            uint64_t fb = it->first;
            free_.erase(it);
            if (b > fb)
                free_[fb] = b - fb;
            if (b + size < end)
                free_[b + size] = end - (b + size);
            return b;
        }
        return 0;
    }
    void release(uint64_t base, uint64_t size) {
        auto next = free_.lower_bound(base);
        if (next != free_.end() && next->first == base + size) {
            size += next->second;
            next = free_.erase(next);
        }
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == base) {
                prev->second += size;
                return;
            }
        }
        free_[base] = size;
    }

  private:
    std::map<uint64_t, uint64_t> free_;
};

// ---------------------------------------------------------------- regions
struct RegionImpl : Region {
    std::vector<uint32_t> frames;            // frame index per 64 KiB page, 0: nothing mapped
    std::map<uint64_t, uint32_t> overrides;  // page -> protection set by VirtualProtect (rare)
    std::map<uint64_t, uint64_t> whole_runs; // whole_run_views only: mapped contiguous runs [first_page -> pages)
    uint64_t npages = 0;
    uint64_t mapped = 0; // pages with a frame
    bool has_pages() const { return !frames.empty(); }
    uint32_t page_protect(uint64_t i) const {
        if (overrides.empty())
            return protect;
        auto it = overrides.find(i);
        return it == overrides.end() ? protect : it->second;
    }
    bool owns_frames() const { return backing == Backing::Committed || backing == Backing::Heap; }
    bool mappable() const { return backing == Backing::Reserved && (attributes & kAttrMappable); }
};

struct AtomicStats {
    std::atomic<uint64_t> regions{0};
    std::atomic<uint64_t> frames_in_use{0};
    std::atomic<uint64_t> title_used_bytes{0};
    std::atomic<uint64_t> title_budget_bytes{0};
    std::atomic<uint64_t> mmap_calls{0};
    std::atomic<uint64_t> mprotect_calls{0};
    std::atomic<uint64_t> punch_calls{0};
    std::atomic<uint64_t> pins{0};
    std::atomic<uint64_t> deferred_frees{0};
};

struct FreeDeleter {
    void operator()(void* p) const { std::free(p); }
};

struct State {
    host::os::CheckedMutex mu;
    // Protects `regions_` map structure and `RegionImpl::frames` table updates for concurrent lock-free-of-VM readers
    // (frame_at, frames_at, with_region). Lock order is strictly `mu` before `lookup_mu` and `mu` before `pin_mu`
    // (`lookup_mu` and `pin_mu` are never nested); neither is ever held across OS VM syscalls, sys_zero, or
    // GpuObserver callbacks.
    mutable host::os::CheckedSharedMutex lookup_mu;
    // Decouples hot pin_frames / retain_backing / unpin_frames from `mu` so VM stalls (sys_map_frames / sys_restore)
    // never block DirectStorage, render/submit, or completion threads. Protects `frame_pin_flags`, `pins`, `deferred`.
    host::os::CheckedMutex pin_mu;
    std::atomic<bool> ready{false};
    std::atomic<bool> trace_vm{false};
    os::FrameSection file; // the frame file: frame index i is bytes [i * kPageSize, (i + 1) * kPageSize)
    Config config HOST_GUARDED_BY(mu);
    uint64_t title_budget HOST_GUARDED_BY(mu) = 0;
    uint64_t title_used_peak HOST_GUARDED_BY(mu) = 0;
    uint64_t phys_pages_allocated HOST_GUARDED_BY(mu) = 0;
    uint64_t tools_budget HOST_GUARDED_BY(mu) = 0;
    uint64_t tools_frames HOST_GUARDED_BY(mu) = 0;
    uint32_t kernel_pool_limit HOST_GUARDED_BY(mu) = 0;
    FrameAllocator frames HOST_GUARDED_BY(mu);
    WindowAllocator windows[3] HOST_GUARDED_BY(mu);
    // Backing::External regions count toward title memory (`external_bytes`). `external_base`/`external_end` tracks
    // every Window::External span (both Backing::External regions and GPU-placed placeholders) so owns() stays
    // lock-free.
    uint64_t external_bytes HOST_GUARDED_BY(mu) = 0;
    std::atomic<uint64_t> external_base[kMaxExternalRegions]{}, external_end[kMaxExternalRegions]{};
    RegionImpl* last HOST_GUARDED_BY(mu) = nullptr; // lookup cache (used only under `mu`)
    uint64_t next_id HOST_GUARDED_BY(mu) = 1;
    GpuObserver* observer HOST_GUARDED_BY(mu) = nullptr;
    // Per-frame pinnability state protected strictly by `pin_mu`: 0 = not pinnable (free, committing, deferred, or
    // being zeroed/freed), kPinPhys = live physical page, kPinCommitted = live committed/heap page.
    std::unique_ptr<uint8_t, FreeDeleter> frame_pin_flags HOST_GUARDED_BY(pin_mu);
    // Frames a host writer (storage through the GPU side's resolver) holds for a write in flight, and frames the game
    // freed while held: returned to the allocator and punched only at the last unpin (q36 "lifetime"). Protected by
    // `pin_mu`.
    std::unordered_map<uint32_t, uint32_t> pins HOST_GUARDED_BY(pin_mu);
    std::unordered_set<uint32_t> deferred HOST_GUARDED_BY(pin_mu);
    std::atomic<const void*> hooks{nullptr};
    VirtualMemoryConfig vm_config HOST_GUARDED_BY(mu);
    AtomicStats counters;
    std::vector<std::pair<uint64_t, uint64_t>> scratch_runs HOST_GUARDED_BY(mu);
    std::vector<FrameRun> scratch_frames HOST_GUARDED_BY(mu);
    std::map<uint64_t, uint64_t>
        phys_spans HOST_GUARDED_BY(mu); // XMemAllocatePhysicalPages contiguous runs: first_frame_index -> pages

    // Dual-lock invariant for `regions_`: every mutation acquires BOTH `mu` and exclusive `lookup_mu`, so read-only
    // traversal is safe under EITHER `mu` (exclusive) OR `lookup_mu` (shared).
    const std::map<uint64_t, std::unique_ptr<RegionImpl>>& regions_under_mu() const noexcept
        HOST_REQUIRES(mu) HOST_NO_THREAD_SAFETY_ANALYSIS {
        return regions_;
    }
    const std::map<uint64_t, std::unique_ptr<RegionImpl>>& regions_under_lookup() const noexcept
        HOST_REQUIRES_SHARED(lookup_mu) {
        return regions_;
    }
    std::map<uint64_t, std::unique_ptr<RegionImpl>>& regions_mut() noexcept HOST_REQUIRES(mu, lookup_mu) {
        return regions_;
    }

  private:
    std::map<uint64_t, std::unique_ptr<RegionImpl>> regions_ HOST_GUARDED_BY(lookup_mu);
};

State& S() {
    static State s;
    return s;
}

uint64_t title_used_locked(const State& s) HOST_REQUIRES(s.mu);

void sync_stats_locked(State& s) HOST_REQUIRES(s.mu) {
    s.counters.regions.store(s.regions_under_mu().size(), std::memory_order_relaxed);
    s.counters.frames_in_use.store(s.frames.in_use(), std::memory_order_relaxed);
    s.counters.title_used_bytes.store(title_used_locked(s), std::memory_order_relaxed);
    s.counters.title_budget_bytes.store(s.title_budget, std::memory_order_relaxed);
}

void emit_alloc_refused(const char* op, const char* why, uint64_t bytes, uint64_t caller, uint64_t used,
                        uint64_t budget) {
    DIAG(xmem_alloc_refused, "op=%s why=%s bytes=%llu caller=%#llx used_mib=%llu budget_mib=%llu", op, why,
         static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(caller),
         static_cast<unsigned long long>(used >> 20), static_cast<unsigned long long>(budget >> 20));
}

void emit_map_refused(const char* op, const char* why, uint64_t va, uint64_t count, uint64_t caller) {
    DIAG(xmem_map_refused, "op=%s why=%s va=%#llx count=%llu caller=%#llx", op, why,
         static_cast<unsigned long long>(va), static_cast<unsigned long long>(count),
         static_cast<unsigned long long>(caller));
}

WindowAllocator& window_alloc_locked(State& s, Window w) HOST_REQUIRES(s.mu) {
    if (w == Window::External)
        stop(0, "window_alloc called for Window::External");
    return s.windows[static_cast<int>(w)];
}

RegionImpl* find_locked(State& s, uint64_t addr) HOST_REQUIRES(s.mu) {
    if (s.last && addr - s.last->base < s.last->size)
        return s.last;
    const auto& regions = s.regions_under_mu();
    auto it = regions.upper_bound(addr);
    if (it == regions.begin())
        return nullptr;
    --it;
    RegionImpl* r = it->second.get();
    if (addr - r->base >= r->size)
        return nullptr;
    s.last = r;
    return r;
}

// The OS refused a change to the address space or the frame file: the guest's memory would not be what it was told.
[[noreturn]] void os_refused(const char* op, uint64_t at, os::VmResult r = os::VmResult::refused) {
    DIAG_STOP(xmem_os_refused, kUnimplementedExitCode, "op=%s at=%#llx result=%s os_error=%d", op,
              static_cast<unsigned long long>(at), os::to_string(r), os::vm_error());
}

constexpr uint64_t kSlowVmThresholdNs = 50'000'000ull; // 50 ms default warning threshold
constexpr uint64_t kTraceVmThresholdNs = 1'000'000ull; // 1 ms when VKX_TRACE_XMEM=1

// OS operations, counted. Regions that may later replace or release individual pages use os::map_view_granules (one
// contiguous splittable view per run on Windows, split lazily only on partial overwrite/release); whole-run regions
// (e.g. Row::FrameSource) map one non-splittable view per contiguous run (os::map_view).
void sys_map_frames(uint64_t va, uint64_t frame_index, uint64_t pages, os::Access access, bool whole_run) {
    State& s = S();
    s.counters.mmap_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = os::mono_ns();
    const os::VmResult r =
        whole_run ? os::map_view(va, pages * kPageSize, s.file.fd, frame_index * kPageSize, access)
                  : os::map_view_granules(va, pages * kPageSize, s.file.fd, frame_index * kPageSize, access);
    const uint64_t dt = os::mono_ns() - t0;
    const uint64_t thresh = s.trace_vm.load(std::memory_order_relaxed) ? kTraceVmThresholdNs : kSlowVmThresholdNs;
    if (dt >= thresh)
        DIAG(xmem_slow_vm, "op=map_frames va=%#llx pages=%llu ms=%.2f whole_run=%d",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(pages), double(dt) / 1e6,
             whole_run ? 1 : 0);
    if (r != os::VmResult::ok)
        os_refused("map_frames", va, r);
}
void sys_restore(uint64_t va, uint64_t bytes, bool whole_run = false) {
    State& s = S();
    s.counters.mmap_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = os::mono_ns();
    const os::VmResult r = os::release(va, bytes);
    const uint64_t dt = os::mono_ns() - t0;
    const uint64_t thresh = s.trace_vm.load(std::memory_order_relaxed) ? kTraceVmThresholdNs : kSlowVmThresholdNs;
    if (dt >= thresh)
        DIAG(xmem_slow_vm, "op=release va=%#llx pages=%llu ms=%.2f whole_run=%d", static_cast<unsigned long long>(va),
             static_cast<unsigned long long>(bytes / kPageSize), double(dt) / 1e6, whole_run ? 1 : 0);
    if (r != os::VmResult::ok)
        os_refused("release", va, r);
}
void sys_protect(uint64_t va, uint64_t bytes, os::Access access, const char* op) {
    S().counters.mprotect_calls.fetch_add(1, std::memory_order_relaxed);
    if (const os::VmResult r = os::protect(va, bytes, access); r != os::VmResult::ok)
        os_refused(op, va, r);
}
// Freed frames come back zeroed. One whose old bytes could not be dropped must never be handed out again: stop.
void sys_zero_locked(State& s, uint64_t frame_index, uint64_t n) HOST_REQUIRES(s.mu) {
    s.counters.punch_calls.fetch_add(1, std::memory_order_relaxed);
    if (!os::zero_frames(s.file, frame_index * kPageSize, n * kPageSize))
        os_refused("zero_freed_frames", frame_index * kPageSize);
    if (s.observer)
        s.observer->on_frames_punched(frame_index, n);
}
// Frames the allocator just handed out get memory (Windows commits them; Linux has nothing to do). False, with the
// runs given back to the allocator, at the OS's commit limit: the allocation then fails as out of memory.
bool commit_runs_locked(State& s, const std::vector<std::pair<uint64_t, uint64_t>>& runs) HOST_REQUIRES(s.mu) {
    for (auto [start, len] : runs)
        if (!os::commit_frames(s.file, start * kPageSize, len * kPageSize)) {
            DIAG(xmem_commit_refused, "frames=%llu at=%#llx os_error=%d", static_cast<unsigned long long>(len),
                 static_cast<unsigned long long>(start * kPageSize), os::vm_error());
            for (auto [first, count] : runs)
                s.frames.free_run(first, count);
            return false;
        }
    return true;
}

// Reserve every writable destination before changing a VMA. Only a conflicting GPU read
// requires dropping the XMem lock. The caller revalidates the target after such a wait.
void unpin_frames_under_mu(State& s, const uint64_t* ids, size_t n) HOST_REQUIRES(s.mu) HOST_EXCLUDES(s.pin_mu);
bool admit_writable_locked(State& s, WritableAdmission& guard, std::span<const uint64_t> bindings) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.pin_mu) {
    auto* observer = s.observer;
    if ((guard.frames.empty() && guard.read_only_frames.empty()) || !observer || !observer->on_pre_map_writable)
        return false;
    observer->on_pre_map_writable(guard);
    if (!guard.wait)
        return false;
    // Read-only destinations in the same scatter/contiguous call must survive the
    // unlocked wait too. A zero scatter entry just removes the old mapping.
    std::vector<uint64_t> held;
    held.reserve(bindings.size());
    {
        host::os::CheckedLockGuard plk(s.pin_mu);
        for (auto id : bindings)
            if (id) {
                ++s.pins[static_cast<uint32_t>(frame_index(id))];
                held.push_back(id);
            }
    }
    s.counters.pins.fetch_add(held.size(), std::memory_order_relaxed);
    s.mu.unlock();
    try {
        guard.wait();
    } catch (...) {
        s.mu.lock();
        unpin_frames_under_mu(s, held.data(), held.size());
        throw;
    }
    s.mu.lock();
    unpin_frames_under_mu(s, held.data(), held.size());
    return true;
}

// Maps frames run by run into a region's pages [first, first+n), CPU-visible when the page protection allows.
// `ids` may be null (unmap). Calls the observer once per region segment.
void apply_pages_locked(State& s, RegionImpl& r, uint64_t first, uint64_t n, const uint64_t* ids) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.lookup_mu) {
    FrameAllocator& fa = s.frames;
    s.scratch_frames.clear();
    // On OSes where partial overwrites of a multi-granule view lazily split the view (Windows), overwriting a
    // previously mapped contiguous VA span with multiple non-contiguous runs would otherwise trigger repeated lazy
    // splits of the old view on every sub-run. Release the whole span once up front so every sub-run lands on a
    // clean placeholder with zero interior splits.
    if constexpr (os::kSplitsViewsOnPartialReplace) {
        if (!r.whole_run_views && r.window != Window::External && ids != nullptr && n > 1) {
            const uint64_t first_idx = frame_index(ids[0]);
            uint64_t run0_end = 1;
            if (first_idx) {
                while (run0_end < n && frame_index(ids[run0_end]) == first_idx + run0_end)
                    ++run0_end;
            } else {
                while (run0_end < n && ids[run0_end] == 0)
                    ++run0_end;
            }
            if (run0_end < n) {
                uint32_t* pf_all = r.frames.data() + first;
                bool any_mapped = false;
                for (uint64_t k = 0; k < n; ++k) {
                    if (pf_all[k]) {
                        any_mapped = true;
                        break;
                    }
                }
                if (any_mapped) {
                    for (uint64_t k = 0; k < n; ++k) {
                        if (pf_all[k]) {
                            --fa.map_count(pf_all[k]);
                            --r.mapped;
                        }
                    }
                    {
                        host::os::CheckedExclusiveLock l(s.lookup_mu);
                        std::fill_n(pf_all, n, 0u);
                        if (!r.overrides.empty())
                            r.overrides.erase(r.overrides.lower_bound(first), r.overrides.lower_bound(first + n));
                    }
                    const uint64_t span_va = r.base + first * kPageSize;
                    const uint64_t span_bytes = n * kPageSize;
                    if (s.observer)
                        s.observer->on_before_unmap(r, span_va, span_bytes);
                    sys_restore(span_va, span_bytes, false);
                    if (s.observer && s.observer->on_pages_detached)
                        s.observer->on_pages_detached(r, span_va, span_bytes);
                }
            }
        }
    }
    uint64_t i = 0;
    while (i < n) {
        uint64_t idx = ids ? frame_index(ids[i]) : 0;
        uint64_t j = i + 1;
        if (idx) {
            while (j < n && frame_index(ids[j]) == idx + (j - i))
                ++j;
        } else {
            while (j < n && (ids == nullptr || ids[j] == 0))
                ++j;
        }
        uint64_t len = j - i, page = first + i, va = r.base + page * kPageSize;
        if (r.whole_run_views) {
            const uint64_t op_lo = page;
            const uint64_t op_hi = page + len;
            auto it = r.whole_runs.lower_bound(op_lo);
            if (it != r.whole_runs.begin() && std::prev(it)->first + std::prev(it)->second > op_lo)
                --it;
            while (it != r.whole_runs.end() && it->first < op_hi) {
                const uint64_t run_lo = it->first;
                const uint64_t run_hi = it->first + it->second;
                if (run_lo < op_lo || run_hi > op_hi) {
                    stop(r.caller,
                         "whole_run_views region 0x%llx partially unmapped/replaced at pages [%llu, %llu) cutting "
                         "mapped run [%llu, %llu)",
                         static_cast<unsigned long long>(r.base), static_cast<unsigned long long>(op_lo),
                         static_cast<unsigned long long>(op_hi), static_cast<unsigned long long>(run_lo),
                         static_cast<unsigned long long>(run_hi));
                }
                it = r.whole_runs.erase(it);
            }
            if (idx)
                r.whole_runs[op_lo] = len;
        }
        bool had_any = false;
        uint32_t* pf = r.frames.data() + page;
        for (uint64_t k = 0; k < len; ++k) {
            if (pf[k]) {
                --fa.map_count(pf[k]);
                --r.mapped;
                had_any = true;
            }
            if (idx) {
                ++fa.map_count(idx + k);
                ++r.mapped;
            }
        }
        if (had_any || !r.overrides.empty()) {
            host::os::CheckedExclusiveLock l(s.lookup_mu);
            if (had_any)
                std::fill_n(pf, len, 0u);
            if (!r.overrides.empty())
                r.overrides.erase(r.overrides.lower_bound(page), r.overrides.lower_bound(page + len));
        }
        if (had_any && s.observer)
            s.observer->on_before_unmap(r, va, len * kPageSize);
        if (r.window != Window::External) {
            if (idx) // a no-access page maps the frame too: VirtualProtect later exposes the right bytes
                sys_map_frames(va, idx, len, cpu_access(r.protect), r.whole_run_views);
            else if (had_any)
                sys_restore(va, len * kPageSize, r.whole_run_views);
        }
        if (had_any && s.observer && s.observer->on_pages_detached)
            s.observer->on_pages_detached(r, va, len * kPageSize);
        if (idx) {
            host::os::CheckedExclusiveLock l(s.lookup_mu);
            for (uint64_t k = 0; k < len; ++k)
                pf[k] = static_cast<uint32_t>(idx + k);
        }
        if (s.observer) {
            if (idx)
                s.scratch_frames.push_back({va, frame_id(idx), len});
            else
                s.observer->on_pages_unmapped(r, va, len);
        }
        i = j;
    }
    if (s.observer && !s.scratch_frames.empty())
        s.observer->on_pages_mapped(r, s.scratch_frames);
}

constexpr uint8_t kClsCommitted = 0x80; // a committed region owns the frame: it is not a physical page to map
constexpr uint8_t kClsTool = 0x40;      // frame belongs to the XMEM_TOOL partition (else title partition)
constexpr uint8_t kClsDeferred = 0x20;  // guest freed while pinned; awaiting final unpin (read/written under `mu`)

constexpr uint8_t kPinPhys = 1;      // live physical page (pinnable by pin_frames and retain_backing)
constexpr uint8_t kPinCommitted = 2; // live committed/heap page (pinnable by retain_backing only)

// Publishes newly allocated and committed frame runs to the `pin_mu` layer. Caller holds `s.mu` (NOT `pin_mu`).
void publish_pin_flags(State& s, const std::vector<std::pair<uint64_t, uint64_t>>& runs, uint8_t flag)
    HOST_REQUIRES(s.mu) HOST_EXCLUDES(s.pin_mu) {
    host::os::CheckedLockGuard plk(s.pin_mu);
    for (auto [start, len] : runs)
        std::memset(s.frame_pin_flags.get() + start, flag, len);
}

// A frame the game may map or free through the physical-page calls: allocated, not freed-while-pinned, and not owned
// by a committed region (whose release would punch it under the other mapping). Caller holds `s.mu`.
bool usable_locked(State& s, uint64_t i) HOST_REQUIRES(s.mu) {
    return s.frames.allocated(i) && (s.frames.cls(i) & (kClsCommitted | kClsDeferred)) == 0;
}

// Zeroes, notifies observer, and returns already-unpinned frames to the allocator. Caller holds `s.mu` (NOT `pin_mu`)
// and has already cleared `frame_pin_flags[i]` for every `i` in `idx`.
void finish_free_frames_locked(State& s, std::vector<uint64_t>& idx) HOST_REQUIRES(s.mu) {
    if (idx.empty())
        return;
    std::sort(idx.begin(), idx.end());
    for (uint64_t i : idx) {
        if (s.frames.cls(i) & kClsTool)
            --s.tools_frames;
        s.frames.cls(i) = 0;
    }
    for (size_t i = 0; i < idx.size();) {
        size_t j = i + 1;
        while (j < idx.size() && idx[j] == idx[i] + (j - i))
            ++j;
        sys_zero_locked(s, idx[i], j - i); // before the frames can be allocated again
        s.frames.free_run(idx[i], j - i);
        i = j;
    }
    sync_stats_locked(s);
}

void free_frame_list_locked(State& s, std::vector<uint64_t>& idx) HOST_REQUIRES(s.mu) HOST_EXCLUDES(s.pin_mu) {
    if (idx.empty())
        return;
    size_t deferred_now = 0;
    {
        // Unconditionally clear pinnability before checking pins so no concurrent pin_frames/retain_backing can grab
        // a frame that is about to be zeroed and freed (or deferred).
        host::os::CheckedLockGuard plk(s.pin_mu);
        size_t k = 0;
        for (uint64_t i : idx) {
            s.frame_pin_flags.get()[i] = 0;
            if (!s.pins.empty() && s.pins.count(static_cast<uint32_t>(i))) {
                s.deferred.insert(static_cast<uint32_t>(i));
                ++deferred_now;
                s.frames.cls(i) |= kClsDeferred;
            } else {
                idx[k++] = i;
            }
        }
        idx.resize(k);
    }
    if (deferred_now)
        s.counters.deferred_frees.fetch_add(deferred_now, std::memory_order_relaxed);
    finish_free_frames_locked(s, idx);
}

// Decrements pin counts under `pin_mu` only, collecting any deferred frames whose last pin just dropped into `release`.
void unpin_collect_deferred(State& s, const uint64_t* ids, size_t n, std::vector<uint64_t>& release)
    HOST_EXCLUDES(s.pin_mu) {
    host::os::CheckedLockGuard plk(s.pin_mu);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t f = static_cast<uint32_t>(frame_index(ids[i]));
        auto it = s.pins.find(f);
        if (it == s.pins.end())
            stop(0, "unpin of frame 0x%llx that is not pinned", static_cast<unsigned long long>(ids[i]));
        if (--it->second == 0) {
            s.pins.erase(it);
            if (s.deferred.erase(f))
                release.push_back(f);
        }
    }
}

void unpin_frames_under_mu(State& s, const uint64_t* ids, size_t n) {
    if (n == 0)
        return;
    std::vector<uint64_t> release;
    unpin_collect_deferred(s, ids, n, release);
    finish_free_frames_locked(s, release);
}

uint64_t tools_used_locked(const State& s) HOST_REQUIRES(s.mu) {
    return s.tools_frames * kPageSize;
}

uint64_t title_used_locked(const State& s) {
    return (s.frames.in_use() - s.tools_frames) * kPageSize + s.external_bytes;
}

// Constructs a region and notifies GpuObserver::on_region_created BEFORE publishing it into s.regions so concurrent
// lookup_mu readers never observe half-initialized observer fields (whole_run_views, gpu_policy) or uncommitted pages.
std::unique_ptr<RegionImpl> make_region_locked(State& s, uint64_t base, uint64_t size, uint32_t page_size, Window w,
                                               Backing b, uint32_t alloc_type, uint32_t attributes, uint32_t protect,
                                               const Visibility& vis, uint64_t caller, uint64_t heap_attributes = 0,
                                               uint32_t tag = 0) HOST_REQUIRES(s.mu) {
    auto r = std::make_unique<RegionImpl>();
    r->id = s.next_id++;
    r->base = base;
    r->size = size;
    r->page_size = page_size;
    r->window = w;
    r->backing = b;
    r->alloc_type = alloc_type;
    r->attributes = attributes;
    r->tag = tag;
    r->protect = protect;
    r->vis = vis;
    r->caller = caller;
    r->heap_attributes = heap_attributes; // complete before the observer sees the record
    r->npages = size / kPageSize;
    if (b != Backing::Placeholder && b != Backing::External)
        r->frames.assign(r->npages, 0); // written now so later random access takes no first-touch faults
    if (s.observer)
        s.observer->on_region_created(*r);
    if (r->whole_run_views && (r->backing != Backing::Reserved || cpu_access(r->protect) != os::Access::read_write)) {
        stop(caller,
             "whole_run_views set on region 0x%llx (backing=%d protect=0x%x): requires Backing::Reserved with "
             "read-write initial protection",
             static_cast<unsigned long long>(r->base), static_cast<int>(r->backing), r->protect);
    }
    return r;
}

RegionImpl* publish_region_locked(State& s, std::unique_ptr<RegionImpl> r) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.lookup_mu) {
    RegionImpl* raw = r.get();
    {
        host::os::CheckedExclusiveLock l(s.lookup_mu);
        s.regions_mut()[raw->base] = std::move(r);
    }
    sync_stats_locked(s);
    return raw;
}

RegionImpl* create_region_locked(State& s, uint64_t base, uint64_t size, uint32_t page_size, Window w, Backing b,
                                 uint32_t alloc_type, uint32_t attributes, uint32_t protect, const Visibility& vis,
                                 uint64_t caller, uint64_t heap_attributes = 0, uint32_t tag = 0) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.lookup_mu) {
    return publish_region_locked(s, make_region_locked(s, base, size, page_size, w, b, alloc_type, attributes, protect,
                                                       vis, caller, heap_attributes, tag));
}

void discard_unpublished_region_locked(State& s, std::unique_ptr<RegionImpl> r, bool return_va) HOST_REQUIRES(s.mu) {
    if (s.observer)
        s.observer->on_region_released(*r);
    if (return_va && r->window != Window::External)
        window_alloc_locked(s, r->window).release(r->base, r->size);
    sync_stats_locked(s);
}

// Commits a whole region from fresh frames. False (nothing changed) when the owning partition's budget is exhausted.
bool commit_region_locked(State& s, RegionImpl& r, const char*& fail_why) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.pin_mu, s.lookup_mu) {
    const bool is_tool = (r.attributes & kAttrTool) != 0;
    const uint64_t n = r.npages;
    const bool over_budget = is_tool ? (tools_used_locked(s) + n * kPageSize > s.tools_budget)
                                     : (title_used_locked(s) + n * kPageSize > s.title_budget);
    if (over_budget) {
        fail_why = is_tool ? "tools_over_budget" : "over_budget";
        return false;
    }
    if (!s.frames.alloc(n, r.page_size / kPageSize, s.scratch_runs)) {
        fail_why = "frames_exhausted";
        return false;
    }
    if (!commit_runs_locked(s, s.scratch_runs)) {
        fail_why = "commit_failed";
        return false;
    }
    if (is_tool)
        s.tools_frames += n;
    else
        s.title_used_peak = std::max(s.title_used_peak, title_used_locked(s));
    sync_stats_locked(s);
    const uint8_t cls_bits = is_tool ? static_cast<uint8_t>(kClsCommitted | kClsTool) : kClsCommitted;
    std::vector<uint64_t> ids;
    ids.reserve(n);
    for (auto [start, len] : s.scratch_runs)
        for (uint64_t k = 0; k < len; ++k) {
            ids.push_back(frame_id(start + k));
            s.frames.cls(start + k) = cls_bits;
        }
    publish_pin_flags(s, s.scratch_runs, kPinCommitted);
    // No MADV_HUGEPAGE for 2 MiB-page regions: with defrag=madvise a first touch compacts memory synchronously
    // (55-153 ms measured with 1.3 GB free), and no huge page was obtained.
    apply_pages_locked(s, r, 0, n, ids.data());
    return true;
}

void release_region_locked(State& s, RegionImpl* r, bool return_va) HOST_REQUIRES(s.mu)
    HOST_EXCLUDES(s.lookup_mu, s.pin_mu) {
    // Unpublish first under unique lookup_mu (draining all in-flight with_region/copy_readable_span/frames_at readers)
    // before unmapping pages, freeing frames, or notifying observer release; `dead` keeps *r alive until teardown ends.
    std::unique_ptr<RegionImpl> dead;
    {
        host::os::CheckedExclusiveLock l(s.lookup_mu);
        if (s.last == r)
            s.last = nullptr;
        auto& regions = s.regions_mut();
        auto it = regions.find(r->base);
        if (it != regions.end()) {
            dead = std::move(it->second);
            regions.erase(it);
        }
    }
    if (r->has_pages() && r->mapped) {
        std::vector<uint64_t> owned;
        for (uint64_t i = 0; i < r->npages; ++i) {
            uint32_t f = r->frames[i];
            if (!f)
                continue;
            --s.frames.map_count(f);
            if (r->owns_frames())
                owned.push_back(f);
        }
        std::fill(r->frames.begin(), r->frames.end(), 0u);
        r->whole_runs.clear();
        if (s.observer)
            s.observer->on_before_unmap(*r, r->base, r->size);
        if (r->window != Window::External)
            sys_restore(r->base, r->size, r->whole_run_views);
        if (s.observer && s.observer->on_pages_detached)
            s.observer->on_pages_detached(*r, r->base, r->size);
        if (!owned.empty())
            free_frame_list_locked(s, owned);
    }
    if (s.observer)
        s.observer->on_region_released(*r);
    if (r->backing == Backing::External) {
        s.external_bytes -= r->size;
        for (size_t i = 0; i < kMaxExternalRegions; ++i)
            if (s.external_base[i].load(std::memory_order_relaxed) == r->base) {
                s.external_end[i].store(0, std::memory_order_release);
                s.external_base[i].store(0, std::memory_order_release);
            }
    } else if (r->window == Window::External) {
        if (return_va) {
            for (size_t i = 0; i < kMaxExternalRegions; ++i) {
                const uint64_t eb = s.external_base[i].load(std::memory_order_relaxed);
                const uint64_t ee = s.external_end[i].load(std::memory_order_relaxed);
                if (eb && r->base >= eb && r->base < ee) {
                    // Clear the external slot only once every region inside [eb, ee) has been released.
                    const auto& regions = s.regions_under_mu();
                    auto it = regions.lower_bound(eb);
                    if (it == regions.end() || it->first >= ee) {
                        s.external_end[i].store(0, std::memory_order_release);
                        s.external_base[i].store(0, std::memory_order_release);
                        if (s.observer)
                            s.observer->on_external_span_released(eb, ee - eb);
                    }
                    break;
                }
            }
        }
    } else if (return_va) {
        window_alloc_locked(s, r->window).release(r->base, r->size);
    }
    sync_stats_locked(s);
}

Window choose_window(uint32_t attributes, const Visibility& v) {
    if (attributes & kAttrLow4G)
        return Window::Low4G;
    if ((attributes & kAttrGraphics) || v.gpu != GpuAccess::None)
        return Window::Gpu;
    return Window::Cpu;
}

bool overlaps_regions_locked(const State& s, uint64_t base, uint64_t size) HOST_REQUIRES(s.mu) {
    if (size == 0 || base + size < base)
        return true;
    const uint64_t end = base + size;
    const auto& regions = s.regions_under_mu();
    auto it = regions.upper_bound(base);
    if (it != regions.begin()) {
        const RegionImpl* prev = std::prev(it)->second.get();
        if (prev->base + prev->size > base)
            return true;
    }
    return it != regions.end() && it->first < end;
}

void claim_external_slot_locked(State& s, uint64_t at, uint64_t rsize, uint64_t va_align, uint64_t caller,
                                uint64_t req_size) HOST_REQUIRES(s.mu) {
    const bool bad_span = at + rsize < at || (at < kLowWindowEnd && at + rsize > kLowWindowBase) ||
                          (at < kCpuWindowEnd && at + rsize > kGpuWindowBase);
    size_t slot = kMaxExternalRegions;
    bool ext_overlap = false;
    if (!bad_span) {
        for (size_t i = 0; i < kMaxExternalRegions; ++i) {
            const uint64_t eb = s.external_base[i].load(std::memory_order_relaxed);
            if (!eb) {
                if (slot == kMaxExternalRegions)
                    slot = i;
            } else {
                const uint64_t ee = s.external_end[i].load(std::memory_order_relaxed);
                if (eb < at + rsize && at < ee)
                    ext_overlap = true;
            }
        }
    }
    if (bad_span || at % va_align || slot == kMaxExternalRegions || ext_overlap ||
        overlaps_regions_locked(s, at, rsize)) {
        stop(caller, "XMemVirtualAlloc(0x%llx): the GPU side placed it at 0x%llx, which host::mem cannot take",
             static_cast<unsigned long long>(req_size), static_cast<unsigned long long>(at));
    }
    s.external_end[slot].store(at + rsize, std::memory_order_release);
    s.external_base[slot].store(at, std::memory_order_release);
}

} // namespace

// ================================================================ setup

namespace {
constexpr uint64_t kMinTitleBytes = 8ull << 30;  // 8 GiB
constexpr uint64_t kMaxTitleBytes = 64ull << 30; // 64 GiB

// The host's physical memory in bytes (Linux: MemTotal); 0 when it cannot be read.
uint64_t read_mem_total_bytes() noexcept {
    os::MemoryStatus ms;
    return os::memory_status(ms) ? ms.total_phys : 0;
}
} // namespace

uint64_t derive_title_budget_bytes(uint64_t host_mem_total_bytes) noexcept {
    constexpr uint64_t kMinReserveBytes = 4ull << 30;       // 4 GiB
    constexpr uint64_t kSeriesXHostThreshold = 16ull << 30; // 16 GiB

    if (host_mem_total_bytes == 0)
        return kSeriesXTitleBytes;
    const uint64_t reserve = std::max<uint64_t>(kMinReserveBytes, host_mem_total_bytes / 4);
    uint64_t derived = host_mem_total_bytes > reserve ? (host_mem_total_bytes - reserve) : kMinTitleBytes;
    if (host_mem_total_bytes >= kSeriesXHostThreshold)
        derived = std::max(derived, kSeriesXTitleBytes);
    derived = std::clamp(derived, kMinTitleBytes, kMaxTitleBytes);
    return derived & ~(kPageSize - 1);
}

bool parse_title_budget_spec(std::string_view spec, uint64_t& out_bytes) noexcept {
    if (spec == "auto") {
        out_bytes = derive_title_budget_bytes(read_mem_total_bytes());
        return true;
    }
    if (spec == "stock") {
        out_bytes = kSeriesXTitleBytes;
        return true;
    }
    uint64_t mib = 0;
    if (diag::cfg::parse_u64(spec, mib, 1) != diag::cfg::Error::none)
        return false;
    const uint64_t bytes = mib >= (kMaxTitleBytes >> 20) ? kMaxTitleBytes : (mib << 20);
    out_bytes = std::clamp(bytes, kMinTitleBytes, kMaxTitleBytes) & ~(kPageSize - 1);
    return true;
}

void initialize(const Config& config) {
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    if (s.ready.load(std::memory_order_relaxed))
        return;
    s.config = config;
    s.title_budget = config.title_budget_bytes;
    s.tools_budget = config.tools_budget_bytes;
    s.tools_frames = 0;
    // Windows: the launcher reserved these before the process ran (platform_windows/launch); claiming adopts them.
    // Claimed first, so the frame file's host view (128 GiB, OS-placed) cannot land in one.
    const uint64_t lo[3] = {kLowWindowBase, kGpuWindowBase, kCpuWindowBase};
    const uint64_t hi[3] = {kLowWindowEnd, kGpuWindowEnd, kCpuWindowEnd};
    for (int i = 0; i < 3; ++i) {
        if (const os::VmResult r = os::claim_window(lo[i], hi[i] - lo[i]); r != os::VmResult::ok)
            os_refused("claim_window", lo[i], r); // taken: something else is mapped there
        s.windows[i].init(lo[i], hi[i]);
    }
    // Linux: a sealed memfd, so a device that cannot import host pointers of it imports frames as dma-bufs made by
    // /dev/udmabuf. Windows: a SEC_RESERVE section whose frames are committed as they are handed out (os/vm.h).
    if (!os::create_frame_section("xmem-frames", kMaxFrames * kPageSize, s.file))
        os_refused("create_frame_file", 0);
    // Index 0 is never a frame, so nothing else commits it: the GPU side imports it to learn how the device takes the
    // frame file (gfx/memory choose_import), and a WDDM driver refuses an uncommitted page (NVIDIA 617.42: after which
    // every HOST_CACHED import fails).
    if (!os::commit_frames(s.file, 0, kPageSize))
        os_refused("commit_frame_zero", 0);
    s.frames.init();
    {
        host::os::CheckedLockGuard plk(s.pin_mu);
        auto* flags = static_cast<uint8_t*>(std::malloc(kMaxFrames));
        if (!flags)
            os_refused("alloc_frame_pin_flags", 0);
        s.frame_pin_flags.reset(flags);
        std::memset(s.frame_pin_flags.get(), 0, kMaxFrames);
    }
    s.ready.store(true, std::memory_order_release);
    sync_stats_locked(s);
}

bool initialized() {
    return S().ready.load(std::memory_order_acquire);
}

void set_allocation_hooks(const void* table) {
    S().hooks.store(table, std::memory_order_release);
}
const void* allocation_hooks() {
    return S().hooks.load(std::memory_order_acquire);
}

namespace {
thread_local const ScopedDefaultAllocOverride* g_tls_default_alloc_override = nullptr;
} // namespace

ScopedDefaultAllocOverride::ScopedDefaultAllocOverride(uint64_t match_attributes, ScopedDefaultAllocFn fn, void* ctx,
                                                       ScopedDefaultFreeFn free_fn) noexcept
    : prev_(g_tls_default_alloc_override), match_attributes_(match_attributes), fn_(fn), free_fn_(free_fn), ctx_(ctx) {
    g_tls_default_alloc_override = this;
}

ScopedDefaultAllocOverride::~ScopedDefaultAllocOverride() noexcept {
    g_tls_default_alloc_override = prev_;
}

void* dispatch_scoped_default_alloc(uint64_t size, uint64_t attributes, bool& handled) {
    const ScopedDefaultAllocOverride* ov = g_tls_default_alloc_override;
    if (!ov || !ov->fn_ || ov->match_attributes_ != attributes) {
        handled = false;
        return nullptr;
    }
    handled = true;
    // Unlink during callback so any re-entrant XMemAllocDefault inside the override uses normal XMem.
    g_tls_default_alloc_override = ov->prev_;
    void* out = ov->fn_(ov->ctx_, size, attributes);
    g_tls_default_alloc_override = ov;
    return out;
}

bool dispatch_scoped_default_free(void* ptr, uint64_t attributes) {
    const ScopedDefaultAllocOverride* ov = g_tls_default_alloc_override;
    if (!ptr || !ov || !ov->free_fn_ || ov->match_attributes_ != attributes)
        return false;
    g_tls_default_alloc_override = ov->prev_;
    const bool handled = ov->free_fn_(ov->ctx_, ptr, attributes);
    g_tls_default_alloc_override = ov;
    return handled;
}
void set_observer(GpuObserver* observer) {
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    s.observer = observer;
}
void set_caller_describer(std::function<std::string(uint64_t)> describe) {
    g_describe = std::move(describe);
}
void set_trace_vm(bool enabled) {
    S().trace_vm.store(enabled, std::memory_order_relaxed);
}

bool owns(uint64_t a) {
    if ((a >= kLowWindowBase && a < kLowWindowEnd) || (a >= kGpuWindowBase && a < kCpuWindowEnd))
        return true;
    const State& s = S();
    for (size_t i = 0; i < kMaxExternalRegions; ++i) {
        const uint64_t base = s.external_base[i].load(std::memory_order_acquire);
        if (!base)
            continue;
        const uint64_t end = s.external_end[i].load(std::memory_order_acquire);
        if (a >= base && a < end && s.external_base[i].load(std::memory_order_acquire) == base)
            return true;
    }
    return false;
}

os::Fd frame_file() {
    return S().file.fd;
}
uint8_t* frame_host(uint64_t id) {
    return S().file.host + frame_index(id) * kPageSize;
}
uint64_t frame_file_offset(uint64_t id) {
    return frame_index(id) * kPageSize;
}
bool commit_frame_span(uint64_t offset, uint64_t bytes) {
    State& s = S();
    if (os::commit_frames(s.file, offset, bytes))
        return true;
    DIAG(xmem_commit_refused, "frames=%llu at=%#llx os_error=%d", static_cast<unsigned long long>(bytes / kPageSize),
         static_cast<unsigned long long>(offset), os::vm_error());
    return false;
}
bool discard_frame_span(uint64_t offset, uint64_t bytes) {
    const State& s = S();
    if (s.file.fd == os::kNoFd)
        return false;
    return os::discard_frames(s.file, offset, bytes);
}

bool with_region(uint64_t addr, const std::function<void(const Region&)>& fn) {
    const State& s = S();
    host::os::CheckedSharedLock lk(s.lookup_mu);
    const auto& regions = s.regions_under_lookup();
    auto it = regions.upper_bound(addr);
    if (it == regions.begin())
        return false;
    --it;
    const RegionImpl* r = it->second.get();
    if (addr - r->base >= r->size)
        return false;
    fn(*r);
    return true;
}

bool copy_readable_span(uint64_t va, void* dst, size_t bytes) {
    if (!va || !dst || !bytes || bytes > UINT64_MAX - va)
        return false;
    const State& s = S();
    host::os::CheckedSharedLock lk(s.lookup_mu);
    const auto& regions = s.regions_under_lookup();
    auto it = regions.upper_bound(va);
    if (it == regions.begin())
        return false;
    --it;
    const RegionImpl* r = it->second.get();
    if (va < r->base || va >= r->base + r->size || bytes > r->base + r->size - va || r->backing == Backing::Placeholder)
        return false;
    if (r->has_pages()) {
        const uint64_t first = (va - r->base) / kPageSize;
        const uint64_t last = (va + bytes - 1ull - r->base) / kPageSize;
        if (r->overrides.empty()) {
            if (r->vis.cpu == CpuAccess::None)
                return false;
            for (uint64_t p = first; p <= last; ++p)
                if (r->frames[p] == 0)
                    return false;
        } else {
            for (uint64_t p = first; p <= last; ++p)
                if (r->frames[p] == 0 || cpu_access(r->page_protect(p)) == os::Access::none)
                    return false;
        }
    } else if (r->vis.cpu == CpuAccess::None) {
        return false;
    }
    std::memcpy(dst, reinterpret_cast<const void*>(va), bytes);
    return true;
}

bool with_readable_range(uint64_t va, size_t bytes, const std::function<bool(uint64_t, size_t)>& fn) {
    if (!va || !bytes || !fn || bytes > UINT64_MAX - va)
        return false;
    const uint64_t end = va + bytes;
    const State& s = S();
    host::os::CheckedSharedLock lk(s.lookup_mu);
    const auto& regions = s.regions_under_lookup();
    uint64_t cur = va;
    while (cur < end) {
        auto it = regions.upper_bound(cur);
        if (it == regions.begin())
            return false;
        --it;
        const RegionImpl* r = it->second.get();
        if (cur < r->base || cur >= r->base + r->size || r->backing == Backing::Placeholder)
            return false;
        const uint64_t take = std::min<uint64_t>(end - cur, r->base + r->size - cur);
        if (r->has_pages()) {
            const uint64_t first = (cur - r->base) / kPageSize;
            const uint64_t last = (cur + take - 1ull - r->base) / kPageSize;
            if (r->overrides.empty()) {
                if (r->vis.cpu == CpuAccess::None)
                    return false;
                for (uint64_t p = first; p <= last; ++p)
                    if (r->frames[p] == 0)
                        return false;
            } else {
                for (uint64_t p = first; p <= last; ++p)
                    if (r->frames[p] == 0 || cpu_access(r->page_protect(p)) == os::Access::none)
                        return false;
            }
        } else if (r->vis.cpu == CpuAccess::None) {
            return false;
        }
        if (!fn(cur, static_cast<size_t>(take)))
            return true;
        cur += take;
    }
    return true;
}

void frames_at(uint64_t va, size_t page_count, uint64_t* out_frames) {
    if (!page_count || !out_frames)
        return;
    const uint64_t base_va = va & ~(kPageSize - 1);
    const State& s = S();
    host::os::CheckedSharedLock lk(s.lookup_mu);
    const auto& regions = s.regions_under_lookup();
    size_t i = 0;
    while (i < page_count) {
        const uint64_t cur = base_va + static_cast<uint64_t>(i) * kPageSize;
        auto it = regions.upper_bound(cur);
        if (it != regions.begin()) {
            const RegionImpl* r = std::prev(it)->second.get();
            if (cur - r->base < r->size) {
                const uint64_t first = (cur - r->base) / kPageSize;
                const size_t take = static_cast<size_t>(std::min<uint64_t>(page_count - i, r->npages - first));
                if (!r->has_pages()) {
                    std::fill_n(out_frames + i, take, 0ull);
                } else {
                    for (size_t k = 0; k < take; ++k) {
                        const uint32_t f = r->frames[first + k];
                        out_frames[i + k] = f ? frame_id(f) : 0;
                    }
                }
                i += take;
                continue;
            }
        }
        // `cur` lies in an unallocated gap before `it` (or past the last region): skip the entire gap in one step.
        size_t skip = page_count - i;
        if (it != regions.end()) {
            const uint64_t gap_pages = (it->first - cur) / kPageSize;
            skip = static_cast<size_t>(std::min<uint64_t>(skip, std::max<uint64_t>(1ull, gap_pages)));
        }
        std::fill_n(out_frames + i, skip, 0ull);
        i += skip;
    }
}

uint64_t frame_at(uint64_t va) {
    uint64_t out = 0;
    frames_at(va, 1, &out);
    return out;
}

// Lock-free telemetry snapshot: each field is loaded with memory_order_relaxed, so concurrent mutators can produce
// minor cross-field skew (acceptable for periodic monitoring/logging).
Stats stats() {
    const State& s = S();
    Stats out;
    out.regions = s.counters.regions.load(std::memory_order_relaxed);
    out.frames_in_use = s.counters.frames_in_use.load(std::memory_order_relaxed);
    out.title_used_bytes = s.counters.title_used_bytes.load(std::memory_order_relaxed);
    out.title_budget_bytes = s.counters.title_budget_bytes.load(std::memory_order_relaxed);
    out.mmap_calls = s.counters.mmap_calls.load(std::memory_order_relaxed);
    out.mprotect_calls = s.counters.mprotect_calls.load(std::memory_order_relaxed);
    out.punch_calls = s.counters.punch_calls.load(std::memory_order_relaxed);
    out.pins = s.counters.pins.load(std::memory_order_relaxed);
    out.deferred_frees = s.counters.deferred_frees.load(std::memory_order_relaxed);
    return out;
}

VirtualMemoryConfig virtual_memory_config() {
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    return s.vm_config;
}

namespace {
bool hold_frames(State& s, const uint64_t* ids, size_t n, bool committed_ok) HOST_EXCLUDES(s.pin_mu) {
    if (n == 0)
        return true;
    host::os::CheckedLockGuard plk(s.pin_mu);
    const uint8_t* flags = s.frame_pin_flags.get();
    if (!flags)
        return false;
    for (size_t i = 0; i < n; ++i) {
        if (!frame_id_well_formed(ids[i]))
            return false;
        const uint8_t st = flags[frame_index(ids[i])];
        if (!(committed_ok ? (st != 0) : (st == kPinPhys)))
            return false;
    }
    for (size_t i = 0; i < n; ++i)
        ++s.pins[static_cast<uint32_t>(frame_index(ids[i]))];
    s.counters.pins.fetch_add(n, std::memory_order_relaxed);
    return true;
}
} // namespace

bool pin_frames(const uint64_t* ids, size_t n) {
    return hold_frames(S(), ids, n, false);
}
bool retain_backing(const uint64_t* ids, size_t n) {
    return hold_frames(S(), ids, n, true);
}
bool retain_backing_in_observer(const uint64_t* ids, size_t n) {
    // Observer callbacks hold `s.mu` (never `s.pin_mu`); acquiring `s.pin_mu` obeys `mu` -> `pin_mu`.
    return hold_frames(S(), ids, n, true);
}

void unpin_frames(const uint64_t* ids, size_t n) {
    if (n == 0)
        return;
    State& s = S();
    std::vector<uint64_t> release;
    unpin_collect_deferred(s, ids, n, release);
    if (!release.empty()) {
        // `pin_mu` is already released above, obeying strict `mu` -> `pin_mu` lock ordering.
        host::os::CheckedLockGuard lk(s.mu);
        finish_free_frames_locked(s, release);
    }
}

bool set_cpu_write_guard(uint64_t va, uint64_t size, bool guard) {
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    RegionImpl* r = find_locked(s, va);
    if (!r || r->window == Window::External || !r->has_pages() || va % kPageSize || size % kPageSize ||
        va + size > r->base + r->size)
        return false;
    uint64_t first = (va - r->base) / kPageSize, n = size / kPageSize;
    for (uint64_t i = 0; i < n;) {
        if (!r->frames[first + i]) {
            ++i;
            continue;
        }
        uint64_t j = i;
        uint32_t p = r->page_protect(first + i);
        while (j < n && r->frames[first + j] && r->page_protect(first + j) == p)
            ++j;
        os::Access access = cpu_access(p);
        if (guard && access == os::Access::read_write)
            access = os::Access::read;
        sys_protect(r->base + (first + i) * kPageSize, (j - i) * kPageSize, access, "write_guard");
        i = j;
    }
    return true;
}

// ================================================================ Win32 forwarding

Handled virtual_free(uint64_t addr, uint64_t size, uint32_t type) {
    if (!owns(addr))
        return Handled::NotOurs;
    State& s = S();
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    host::os::CheckedLockGuard lk(s.mu);
    RegionImpl* r = find_locked(s, addr);
    if (!r) {
        set_last_error(kErrorInvalidAddress);
        return Handled::Failed;
    }
    if (type == kFreeRelease) {
        if (size != 0 || addr != r->base) {
            set_last_error(kErrorInvalidParameter);
            return Handled::Failed;
        }
        release_region_locked(s, r, true);
        return Handled::Ok;
    }
    if (type == (kFreeRelease | kFreePreservePlaceholder)) {
        // Split a placeholder so [addr, addr+size) becomes a placeholder of its own (0x141e864cd..0x141e8655e).
        if (r->backing != Backing::Placeholder || size == 0 || addr % kPageSize || size % kPageSize ||
            addr + size > r->base + r->size) {
            set_last_error(kErrorInvalidParameter);
            return Handled::Failed;
        }
        if (addr == r->base && size == r->size)
            return Handled::Ok;
        uint64_t base = r->base, end = r->base + r->size;
        uint32_t at = r->alloc_type, attr = r->attributes, prot = r->protect, tag = r->tag;
        Visibility vis = r->vis;
        Window w = r->window;
        uint64_t rc = r->caller;
        release_region_locked(s, r, false);
        if (addr > base)
            create_region_locked(s, base, addr - base, kPageSize, w, Backing::Placeholder, at, attr, prot, vis, rc, 0,
                                 tag);
        create_region_locked(s, addr, size, kPageSize, w, Backing::Placeholder, at, attr, prot, vis, rc, 0, tag);
        if (addr + size < end)
            create_region_locked(s, addr + size, end - addr - size, kPageSize, w, Backing::Placeholder, at, attr, prot,
                                 vis, rc, 0, tag);
        return Handled::Ok;
    }
    if (type == kFreeDecommit) {
        if (!r->owns_frames() || addr % kPageSize || size == 0 || size % kPageSize || addr + size > r->base + r->size) {
            set_last_error(kErrorInvalidParameter);
            return Handled::Failed;
        }
        uint64_t first = (addr - r->base) / kPageSize, n = size / kPageSize;
        std::vector<uint64_t> owned;
        for (uint64_t i = 0; i < n; ++i)
            if (uint32_t f = r->frames[first + i])
                owned.push_back(f);
        apply_pages_locked(s, *r, first, n, nullptr);
        free_frame_list_locked(s, owned);
        return Handled::Ok;
    }
    stop(caller, "VirtualFree(0x%llx, 0x%llx, 0x%x) on console memory", static_cast<unsigned long long>(addr),
         static_cast<unsigned long long>(size), type);
}

Handled virtual_protect(uint64_t addr, uint64_t size, uint32_t new_protect, uint32_t* old_protect) {
    if (!owns(addr))
        return Handled::NotOurs;
    State& s = S();
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    Visibility v;
    if (!decode_protect(new_protect, v))
        stop(caller, "VirtualProtect with protection 0x%x on console memory", new_protect);
    host::os::CheckedLockGuard lk(s.mu);
    RegionImpl* r = find_locked(s, addr);
    uint64_t lo = addr & ~(kPageSize - 1), hi = align_up(addr + size, kPageSize);
    if (r && r->window == Window::External)
        stop(caller, "VirtualProtect(0x%llx, 0x%llx, 0x%x) on memory the GPU side placed: not built",
             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(size), new_protect);
    if (!r || !r->has_pages() || size == 0 || hi > r->base + r->size) {
        set_last_error(kErrorInvalidAddress);
        return Handled::Failed;
    }
    uint64_t first = (lo - r->base) / kPageSize, n = (hi - lo) / kPageSize;
    for (uint64_t i = 0; i < n; ++i)
        if (!r->frames[first + i]) {
            set_last_error(kErrorInvalidAddress);
            return Handled::Failed;
        }
    WritableAdmission admission;
    const bool want_ro = s.observer && s.observer->admit_read_only_count.load(std::memory_order_acquire) != 0;
    if (s.observer && s.observer->on_pre_map_writable && (v.cpu == CpuAccess::ReadWrite || want_ro)) {
        auto& ids = admission.frames;
        auto& ro_ids = admission.read_only_frames;
        std::vector<uint64_t> all_ids;
        if (want_ro)
            all_ids.reserve(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t fid = frame_id(r->frames[first + i]);
            if (v.cpu == CpuAccess::ReadWrite && cpu_access(r->page_protect(first + i)) != os::Access::read_write) {
                ids.push_back(fid);
                if (want_ro)
                    all_ids.push_back(fid);
            } else if (want_ro) {
                ro_ids.push_back(fid);
                all_ids.push_back(fid);
            }
        }
        const auto identity = r->id;
        const std::span<const uint64_t> bindings =
            want_ro ? std::span<const uint64_t>(all_ids) : std::span<const uint64_t>(ids);
        if (admit_writable_locked(s, admission, bindings)) {
            r = find_locked(s, addr);
            if (!r || r->id != identity) {
                set_last_error(kErrorInvalidAddress);
                return Handled::Failed;
            }
            std::vector<uint64_t> current_w, current_ro;
            for (uint64_t i = 0; i < n; ++i) {
                if (!r->frames[first + i]) {
                    set_last_error(kErrorInvalidAddress);
                    return Handled::Failed;
                }
                const uint64_t fid = frame_id(r->frames[first + i]);
                if (v.cpu == CpuAccess::ReadWrite && cpu_access(r->page_protect(first + i)) != os::Access::read_write)
                    current_w.push_back(fid);
                else if (want_ro)
                    current_ro.push_back(fid);
            }
            if (current_w != ids || current_ro != ro_ids) {
                set_last_error(kErrorInvalidAddress);
                return Handled::Failed;
            }
        }
    }
    if (old_protect)
        *old_protect = r->page_protect(first);
    const os::Access new_access = cpu_access(new_protect);
    if (new_access == os::Access::none) {
        {
            host::os::CheckedExclusiveLock l(s.lookup_mu);
            for (uint64_t i = 0; i < n; ++i)
                r->overrides[first + i] = new_protect;
        }
        sys_protect(lo, hi - lo, new_access, "virtual_protect");
    } else {
        sys_protect(lo, hi - lo, new_access, "virtual_protect");
        host::os::CheckedExclusiveLock l(s.lookup_mu);
        for (uint64_t i = 0; i < n; ++i)
            r->overrides[first + i] = new_protect;
    }
    if (s.observer)
        s.observer->on_protect_changed(*r, lo, hi - lo, new_protect);
    return Handled::Ok;
}

// ================================================================ the imported functions

extern "C" {

// Argument order matches GDK xmem.h and all 23 game sites: r9 = ULONGLONG XMemFlags, stack = protection.
// Game types seen: 0x20402000 (reserve 64 KiB), 0x20403000 (reserve+commit 64 KiB), 0x20003000 (reserve+commit 2 MiB;
// slots 4 and 2 request odd MiB counts, rounded up), 0x20401000 (commit with null base at 0x1424786b9 ->
// reserve+commit), 0x42000 (placeholder at 0x141e8649a), 0x20406000 (replace placeholder 64 KiB).
XMEM_MS_ABI void* host_XMemVirtualAlloc(void* base_ptr, uint64_t size, uint32_t type, uint64_t attributes,
                                        uint32_t protect) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    uint64_t base = reinterpret_cast<uint64_t>(base_ptr);
    const uint32_t attr_lo = static_cast<uint32_t>(attributes);
    const uint32_t tag = static_cast<uint32_t>(attributes >> 32);
    Visibility vis;
    if (type & ~kKnownAllocType)
        stop(caller, "XMemVirtualAlloc allocation type 0x%x has unknown bits 0x%x", type, type & ~kKnownAllocType);
    if (attr_lo & ~kKnownAttr)
        stop(caller, "XMemVirtualAlloc attributes 0x%x have unknown bits 0x%x", attr_lo, attr_lo & ~kKnownAttr);
    if (!decode_protect(protect, vis))
        stop(caller, "XMemVirtualAlloc protection 0x%x is not a known combination", protect);
    if ((type & kMemPhysical) && !(type & kMemLargePages))
        stop(caller, "XMemVirtualAlloc allocation type 0x%x: MEM_PHYSICAL without a page mode", type);
    const bool reserve = type & kMemReserve, commit = type & kMemCommit;
    const bool replace = type & kMemReplacePlaceholder, placeholder = type & kMemReservePlaceholder;
    const uint32_t page = ((type & kMem64kPages) == kMemLargePages) ? kLargePageSize : kPageSize;
    const uint64_t va_align = (attr_lo & kAttr2MbAlign) ? std::max<uint64_t>(page, kLargePageSize) : page;
    if (size == 0 || (!reserve && !commit) || (placeholder && (!reserve || commit || replace || base)) ||
        (replace && !reserve)) {
        set_last_error(kErrorInvalidParameter);
        return nullptr;
    }
    if (base && !replace)
        stop(caller, "XMemVirtualAlloc(0x%llx, 0x%llx, 0x%x) at a fixed address outside a placeholder",
             static_cast<unsigned long long>(base), static_cast<unsigned long long>(size), type);
    if (commit && replace)
        stop(caller, "XMemVirtualAlloc commit while replacing a placeholder (type 0x%x)", type);

    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    if (!s.ready.load(std::memory_order_relaxed))
        stop(caller, "XMemVirtualAlloc before host::mem::initialize");
    const uint64_t rsize = align_up(size, page);

    if (replace) {
        RegionImpl* ph = find_locked(s, base);
        if (!ph || ph->backing != Backing::Placeholder || ph->base != base || ph->size != rsize || base % va_align) {
            set_last_error(kErrorInvalidParameter);
            return nullptr;
        }
        Window w = ph->window;
        release_region_locked(s, ph, false);
        create_region_locked(s, base, rsize, page, w, Backing::Reserved, type, attr_lo, protect, vis, caller, 0, tag);
        return base_ptr;
    }

    if (placeholder && s.observer) {
        if (const uint64_t at = s.observer->place_placeholder(rsize, va_align, attr_lo, protect)) {
            claim_external_slot_locked(s, at, rsize, va_align, caller, size);
            create_region_locked(s, at, rsize, page, Window::External, Backing::Placeholder, type, attr_lo, protect,
                                 vis, caller, 0, tag);
            return reinterpret_cast<void*>(at);
        }
    }

    if (commit && !placeholder && s.observer && title_used_locked(s) + rsize <= s.title_budget) {
        if (const uint64_t at = s.observer->place_region(rsize, va_align, attr_lo, protect)) {
            claim_external_slot_locked(s, at, rsize, va_align, caller, size);
            s.external_bytes += rsize;
            s.title_used_peak = std::max(s.title_used_peak, title_used_locked(s));
            create_region_locked(s, at, rsize, page, Window::External, Backing::External, type, attr_lo, protect, vis,
                                 caller, 0, tag);
            return reinterpret_cast<void*>(at);
        }
    }
    Window w = choose_window(attr_lo, vis);
    uint64_t va = window_alloc_locked(s, w).alloc(rsize, va_align);
    if (!va) {
        emit_alloc_refused("XMemVirtualAlloc", "va_exhausted", rsize, caller, title_used_locked(s), s.title_budget);
        set_last_error(kErrorNotEnoughMemory);
        return nullptr;
    }
    Backing b = placeholder ? Backing::Placeholder : commit ? Backing::Committed : Backing::Reserved;
    auto r = make_region_locked(s, va, rsize, page, w, b, type, attr_lo, protect, vis, caller, 0, tag);
    const char* fail_why = nullptr;
    if (commit && !commit_region_locked(s, *r, fail_why)) {
        const bool is_tool = (attr_lo & kAttrTool) != 0;
        if (fail_why && std::strcmp(fail_why, "commit_failed") != 0)
            emit_alloc_refused("XMemVirtualAlloc", fail_why, rsize, caller,
                               is_tool ? tools_used_locked(s) : title_used_locked(s),
                               is_tool ? s.tools_budget : s.title_budget);
        discard_unpublished_region_locked(s, std::move(r), true);
        set_last_error(kErrorNotEnoughMemory);
        return nullptr;
    }
    publish_region_locked(s, std::move(r));
    return reinterpret_cast<void*>(va);
}

// flags seen: 0x180 (XMEM_STANDARD_BANDWIDTH_PREFERRED), 0x280 (XMEM_GPU_OPTIMAL_BANDWIDTH_REQUIRED),
// 0x380 (XMEM_GPU_OPTIMAL_BANDWIDTH_PREFERRED); also accepts XMEM_TOOL (0x10), XMEM_2MB_CLUSTERS (0x20000000),
// and upper-32 XMemMakeTag tags per GDK xmem.h.
// All or nothing: over budget returns FALSE and sets *count = 0 (callers test both, 0x141e6c22d).
XMEM_MS_ABI int32_t host_XMemAllocatePhysicalPages(uint64_t flags, uint64_t* count, uint64_t* frames) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const uint32_t flags_lo = static_cast<uint32_t>(flags);
    if (flags_lo & ~kPhysKnownFlags)
        stop(caller, "XMemAllocatePhysicalPages flags 0x%x have unknown bits 0x%x", flags_lo,
             flags_lo & ~kPhysKnownFlags);
    if (!count || !frames) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    uint64_t n = *count;
    if (n == 0)
        return 1;
    const bool clusters_2mb = (flags_lo & kMemLargePages) != 0;
    if (clusters_2mb && (n % 32u) != 0) {
        *count = 0;
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    const bool is_tool = (flags_lo & kAttrTool) != 0;
    const uint64_t align_frames = clusters_2mb ? 32u : 1u;
    const bool over_budget = is_tool ? (tools_used_locked(s) + n * kPageSize > s.tools_budget)
                                     : (title_used_locked(s) + n * kPageSize > s.title_budget);
    if (over_budget) {
        emit_alloc_refused("XMemAllocatePhysicalPages", is_tool ? "tools_over_budget" : "over_budget", n * kPageSize,
                           caller, is_tool ? tools_used_locked(s) : title_used_locked(s),
                           is_tool ? s.tools_budget : s.title_budget);
        *count = 0;
        set_last_error(kErrorNotEnoughMemory);
        return 0;
    }
    if (!s.frames.alloc(n, align_frames, s.scratch_runs)) {
        emit_alloc_refused("XMemAllocatePhysicalPages", "frames_exhausted", n * kPageSize, caller,
                           is_tool ? tools_used_locked(s) : title_used_locked(s),
                           is_tool ? s.tools_budget : s.title_budget);
        *count = 0;
        set_last_error(kErrorNotEnoughMemory);
        return 0;
    }
    if (!commit_runs_locked(s, s.scratch_runs)) {
        *count = 0;
        set_last_error(kErrorNotEnoughMemory);
        return 0;
    }
    if (is_tool) {
        s.tools_frames += n;
    } else {
        s.phys_pages_allocated += n;
        s.title_used_peak = std::max(s.title_used_peak, title_used_locked(s));
    }
    sync_stats_locked(s);
    const uint8_t cls_bits = static_cast<uint8_t>(((flags_lo & kAttrPolicy) >> 7) | (is_tool ? kClsTool : 0u));
    uint64_t k = 0;
    for (auto [start, len] : s.scratch_runs) {
        s.phys_spans[start] = len;
        for (uint64_t i = 0; i < len; ++i) {
            s.frames.cls(start + i) = cls_bits;
            frames[k++] = frame_id(start + i);
        }
    }
    publish_pin_flags(s, s.scratch_runs, kPinPhys);
    return 1;
}

// Game unmaps before freeing (0x1424730e9..0x142473133); freeing a still-mapped frame stops loudly.
XMEM_MS_ABI int32_t host_XMemFreePhysicalPages(uint64_t count, const uint64_t* frames) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    if (count && !frames) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t id = frames[i];
        if (!frame_id_well_formed(id) || !usable_locked(s, frame_index(id))) {
            set_last_error(kErrorInvalidParameter);
            return 0;
        }
        if (s.frames.map_count(frame_index(id)))
            stop(caller, "XMemFreePhysicalPages of frame 0x%llx that is still mapped",
                 static_cast<unsigned long long>(id));
    }
    std::vector<uint64_t> idx(count);
    for (uint64_t i = 0; i < count; ++i)
        idx[i] = frame_index(frames[i]);
    std::sort(idx.begin(), idx.end());
    if (std::adjacent_find(idx.begin(), idx.end()) != idx.end()) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    uint64_t title_freed = 0;
    for (uint64_t i : idx) {
        if ((s.frames.cls(i) & kClsTool) == 0)
            ++title_freed;
        auto it = s.phys_spans.upper_bound(i);
        if (it != s.phys_spans.begin()) {
            --it;
            if (i < it->first + it->second)
                s.phys_spans.erase(it);
        }
    }
    s.phys_pages_allocated -= std::min(s.phys_pages_allocated, title_freed);
    free_frame_list_locked(s, idx);
    return 1;
}

XMEM_MS_ABI void* host_XMemMapPhysicalPages(void* va_ptr, uint64_t count, const uint64_t* frames) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    uint64_t va = reinterpret_cast<uint64_t>(va_ptr);
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    if (!count || va % kPageSize) {
        set_last_error(kErrorInvalidParameter);
        return nullptr;
    }
    // Validate everything first: the range may cross adjacent reservations (0x14247311f unmaps A and B in one call).
    struct Seg {
        RegionImpl* r;
        uint64_t first, n, offset;
    };
    Seg segs[8];
    int nsegs = 0;
    std::vector<Seg> more;
    for (uint64_t done = 0, a = va; done < count;) {
        RegionImpl* r = find_locked(s, a);
        if (!r || !r->mappable()) {
            emit_map_refused("XMemMapPhysicalPages", "invalid_address", a, count, caller);
            set_last_error(kErrorInvalidAddress);
            return nullptr;
        }
        uint64_t first = (a - r->base) / kPageSize, n = std::min(count - done, r->npages - first);
        Seg sg{r, first, n, done};
        if (nsegs < 8)
            segs[nsegs++] = sg;
        else
            more.push_back(sg);
        done += n;
        a += n * kPageSize;
    }
    if (frames)
        for (uint64_t i = 0; i < count; ++i)
            if (!frame_id_well_formed(frames[i]) || !usable_locked(s, frame_index(frames[i]))) {
                emit_map_refused("XMemMapPhysicalPages", "invalid_frame", va, count, caller);
                set_last_error(kErrorInvalidParameter);
                return nullptr;
            }
    std::vector<uint64_t> stable_frames;
    WritableAdmission admission;
    if (frames && s.observer && s.observer->on_pre_map_writable) {
        const bool want_ro = s.observer->admit_read_only_count.load(std::memory_order_acquire) != 0;
        stable_frames.assign(frames, frames + count);
        frames = stable_frames.data();
        auto& ids = admission.frames;
        auto& ro_ids = admission.read_only_frames;
        std::vector<std::pair<uint64_t, uint64_t>> regions;
        auto reserve = [&](const Seg& sg) {
            regions.emplace_back(sg.r->base, sg.r->id);
            if (sg.r->vis.cpu == CpuAccess::ReadWrite)
                ids.insert(ids.end(), frames + sg.offset, frames + sg.offset + sg.n);
            else if (want_ro)
                ro_ids.insert(ro_ids.end(), frames + sg.offset, frames + sg.offset + sg.n);
        };
        for (int i = 0; i < nsegs; ++i)
            reserve(segs[i]);
        for (auto& sg : more)
            reserve(sg);
        if (admit_writable_locked(s, admission, stable_frames)) {
            for (auto [base, id] : regions) {
                const auto* cur = find_locked(s, base);
                if (!cur || cur->id != id) {
                    emit_map_refused("XMemMapPhysicalPages", "region_changed_during_admit", va, count, caller);
                    set_last_error(kErrorInvalidAddress);
                    return nullptr;
                }
            }
            for (uint64_t i = 0; i < count; ++i)
                if (!usable_locked(s, frame_index(frames[i]))) {
                    emit_map_refused("XMemMapPhysicalPages", "frame_freed_during_admit", va, count, caller);
                    set_last_error(kErrorInvalidParameter);
                    return nullptr;
                }
        }
    }
    auto apply = [&](const Seg& sg) HOST_REQUIRES(s.mu) HOST_EXCLUDES(s.lookup_mu) {
        apply_pages_locked(s, *sg.r, sg.first, sg.n, frames ? frames + sg.offset : nullptr);
    };
    for (int i = 0; i < nsegs; ++i)
        apply(segs[i]);
    for (auto& sg : more)
        apply(sg);
    return va_ptr;
}

// One 64 KiB page per entry: frames == null unmaps every entry (0x140b18dde); frames[i] == 0 unmaps entry i
// (0x140f2cbf8). NumberOfPages is ULONG_PTR (64-bit) per GDK xmem.h.
XMEM_MS_ABI int32_t host_XMemMapPhysicalPagesScatter(void* const* vas, uint64_t count, const uint64_t* frames) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    if (!vas) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    if (count > kMaxFrames) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t a = reinterpret_cast<uint64_t>(vas[i]);
        RegionImpl* r = a % kPageSize ? nullptr : find_locked(s, a);
        if (!r || !r->mappable()) {
            emit_map_refused("XMemMapPhysicalPagesScatter", "invalid_address", a, count, caller);
            set_last_error(kErrorInvalidAddress);
            return 0;
        }
        if (frames && frames[i] && (!frame_id_well_formed(frames[i]) || !usable_locked(s, frame_index(frames[i])))) {
            emit_map_refused("XMemMapPhysicalPagesScatter", "invalid_frame", a, count, caller);
            set_last_error(kErrorInvalidParameter);
            return 0;
        }
    }
    // Apply in address order (the result equals applying the list in order: for a repeated address the last entry
    // wins), in runs of consecutive addresses inside one region whose frames are consecutive or all unmaps. Address
    // order lets runs the list did not keep adjacent coalesce, and the kernel splits its mappings in order.
    static thread_local std::vector<std::pair<uint64_t, uint64_t>> order;
    static thread_local std::vector<uint64_t> ids;
    order.resize(count);
    for (uint64_t i = 0; i < count; ++i)
        order[i] = {reinterpret_cast<uint64_t>(vas[i]), i};
    std::sort(order.begin(), order.end());
    uint64_t m = 0;
    for (uint64_t i = 0; i < count; ++i) {
        if (i + 1 < count && order[i + 1].first == order[i].first)
            continue; // a later entry for the same address wins
        order[m++] = order[i];
    }
    ids.resize(m);
    for (uint64_t i = 0; i < m; ++i)
        ids[i] = frames ? frames[order[i].second] : 0;
    WritableAdmission admission;
    if (frames && s.observer && s.observer->on_pre_map_writable) {
        const bool want_ro = s.observer->admit_read_only_count.load(std::memory_order_acquire) != 0;
        auto& writes = admission.frames;
        auto& ro_ids = admission.read_only_frames;
        std::vector<uint64_t> region_ids;
        for (uint64_t i = 0; i < m; ++i) {
            const auto* r = find_locked(s, order[i].first);
            region_ids.push_back(r->id);
            if (ids[i]) {
                if (r->vis.cpu == CpuAccess::ReadWrite)
                    writes.push_back(ids[i]);
                else if (want_ro)
                    ro_ids.push_back(ids[i]);
            }
        }
        if (admit_writable_locked(s, admission, ids))
            for (uint64_t i = 0; i < m; ++i) {
                const auto* r = find_locked(s, order[i].first);
                if (!r || r->id != region_ids[i] || (ids[i] && !usable_locked(s, frame_index(ids[i])))) {
                    emit_map_refused("XMemMapPhysicalPagesScatter", "region_or_frame_changed_during_admit",
                                     order[i].first, count, caller);
                    set_last_error(kErrorInvalidAddress);
                    return 0;
                }
            }
    }
    for (uint64_t i = 0; i < m;) {
        uint64_t a = order[i].first;
        RegionImpl* r = find_locked(s, a);
        uint64_t j = i + 1;
        while (j < m) {
            uint64_t aj = order[j].first;
            if (aj != a + (j - i) * kPageSize || aj - r->base >= r->size)
                break;
            ++j;
        }
        apply_pages_locked(s, *r, (a - r->base) / kPageSize, j - i, frames ? ids.data() + i : nullptr);
        i = j;
    }
    return 1;
}

// XALLOC_ATTRIBUTES (GDK xmem.h:464-475):
//   [13:0]  ObjectType, [15:14] PageSize (0=default, 1=64 KiB, 2=2 MiB, 3=invalid),
//   [23:16] AllocatorId, [28:24] Alignment (log2 when nonzero), [32:29] MemoryType (0=heap, 7=PHYSICAL_CACHEABLE, ..),
//   [33]    Address32BitMapping (1 -> Low4G window below 4 GiB), [63:34] Reserved (must be 0).
// Placed in Window::Gpu (or Window::Low4G when Address32BitMapping is set) so the graphics layer can hand any block to
// GPU.
XMEM_MS_ABI void* host_XMemAllocDefault(uint64_t size, uint64_t attributes) {
    bool scoped_handled = false;
    void* scoped_ptr = dispatch_scoped_default_alloc(size, attributes, scoped_handled);
    if (scoped_handled)
        return scoped_ptr;
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const uint32_t page_class = (attributes >> 14) & 3, align_log2 = (attributes >> 24) & 0x1f;
    const bool addr_32bit = ((attributes >> 33) & 1u) != 0;
    if (attributes >> 34)
        stop(caller, "XMemAllocDefault attributes 0x%llx have reserved bits above 33",
             static_cast<unsigned long long>(attributes));
    if (page_class == 3)
        stop(caller, "XMemAllocDefault page-size selector 3 (attributes 0x%llx)",
             static_cast<unsigned long long>(attributes));
    if (size == 0)
        return nullptr;
    const uint32_t page = page_class == 2 ? kLargePageSize : kPageSize;
    uint64_t align = std::max<uint64_t>(page, align_log2 ? (1ull << align_log2) : 0);
    uint64_t rsize = align_up(size, page);
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    Visibility vis;
    vis.cpu = CpuAccess::ReadWrite;
    const Window win = addr_32bit ? Window::Low4G : Window::Gpu;
    uint64_t va = window_alloc_locked(s, win).alloc(rsize, align);
    if (!va) {
        emit_alloc_refused("XMemAllocDefault", "va_exhausted", rsize, caller, title_used_locked(s), s.title_budget);
        set_last_error(kErrorNotEnoughMemory);
        return nullptr;
    }
    auto r = make_region_locked(s, va, rsize, page, win, Backing::Heap, 0, 0, kPageReadWrite, vis, caller, attributes);
    const char* fail_why = nullptr;
    if (!commit_region_locked(s, *r, fail_why)) {
        if (fail_why && std::strcmp(fail_why, "commit_failed") != 0)
            emit_alloc_refused("XMemAllocDefault", fail_why, rsize, caller, title_used_locked(s), s.title_budget);
        discard_unpublished_region_locked(s, std::move(r), true);
        set_last_error(kErrorNotEnoughMemory);
        return nullptr;
    }
    publish_region_locked(s, std::move(r));
    return reinterpret_cast<void*>(va);
}

XMEM_MS_ABI void host_XMemFreeDefault(void* ptr, uint64_t attributes) {
    if (dispatch_scoped_default_free(ptr, attributes))
        return;
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if (!ptr)
        return;
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    RegionImpl* r = find_locked(s, reinterpret_cast<uint64_t>(ptr));
    if (!r || r->backing != Backing::Heap || r->base != reinterpret_cast<uint64_t>(ptr))
        stop(caller, "XMemFreeDefault(%p, 0x%llx) of memory XMemAllocDefault did not return", ptr,
             static_cast<unsigned long long>(attributes));
    release_region_locked(s, r, true);
}

// The console library hands XMemAlloc/XMemFree to the title's exported __XMemAllocationHooks__ table (0x146844380:
// {alloc 0x144deb420, free 0x144e38ec0, 0x146188660}). Each entry picks a chain by allocator id ((attributes >> 16) &
// 0xff, 0x144deb467) from 0x146843370 / 0x146843b80, calls fn(size, attributes, ctx, next) (0x144deb4eb), and ends at
// nodes 0x1461889b0 / 0x1461889d0 (XMemAllocDefault / XMemFreeDefault). The third word points to .rdata (dword
// 0x665e1b60), meaning unknown and unread here.
XMEM_MS_ABI void* host_XMemAlloc(uint64_t size, uint64_t attributes) {
    if (const void* t = S().hooks.load(std::memory_order_acquire)) {
        GuestFn<void*(uint64_t, uint64_t)> fn(static_cast<void* const*>(t)[0]);
        return fn(size, attributes);
    }
    return host_XMemAllocDefault(size, attributes);
}

XMEM_MS_ABI void host_XMemFree(void* ptr, uint64_t attributes) {
    if (const void* t = S().hooks.load(std::memory_order_acquire)) {
        GuestFn<void(void*, uint64_t)> fn(static_cast<void* const*>(t)[1]);
        fn(ptr, attributes);
        return;
    }
    host_XMemFreeDefault(ptr, attributes);
}

// XMEM_WORKING_SET_STATISTICS (GDK xmem.h:172-203), 0x78 bytes, version 2 in bits 31..28.
// Section flags: 0x01 TITLE, 0x02 TOOLS, 0x04 STACK, 0x08 KERNEL_POOL, 0x10 CPU_PTE.
XMEM_MS_ABI int32_t host_XMemGetWorkingSetStatistics(uint32_t selector, void* out) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if ((selector >> 28) != 2)
        stop(caller, "XMemGetWorkingSetStatistics selector 0x%x: only the extended layout (0x2.......) is known",
             selector);
    if (selector & 0x0fffffe0u)
        stop(caller, "XMemGetWorkingSetStatistics selector 0x%x has unknown section bits", selector);
    if (!out) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    uint8_t buf[0x78] = {};
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(buf + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { std::memcpy(buf + off, &v, 8); };
    if (selector & 0x01u) {
        const uint64_t used = title_used_locked(s);
        s.title_used_peak = std::max(s.title_used_peak, used);
        put64(0x00, s.title_budget);                                // GameLimit
        put64(0x08, used);                                          // GameUsed
        put32(0x24, static_cast<uint32_t>(s.phys_pages_allocated)); // GameAllocatedPhysicalPageCount
        put64(0x58, s.title_used_peak);                             // GameUsedPeak
    }
    if (selector & 0x02u) {
        put64(0x10, s.tools_budget);       // ToolsLimit
        put64(0x18, tools_used_locked(s)); // ToolsUsed
    }
    if (selector & 0x08u) {
        put32(0x48, 0);                   // KernelPoolUsed
        put32(0x4c, s.kernel_pool_limit); // KernelPoolLimit
    }
    // 0x04 STACK (+0x20 StackUsed) and 0x10 CPU_PTE (+0x64 CpuPageTableSize) stay 0 on this host.
    std::memcpy(out, buf, sizeof buf);
    return 1;
}

// Returns TRUE: the game breaks on FALSE at 0x142215fd7.
XMEM_MS_ABI int32_t host_XMemIsToolsMemAvailable() {
    return 1;
}

// enum _XMEM_TRANSFER_TYPE (GDK xmem.h:217-221):
//   0 = XMemTransferTitleToSystem, 1 = XMemTransferToolsToSystem, 2 = XMemTransferToolsToTitle.
XMEM_MS_ABI int32_t host_XMemTransferMemory(uint32_t direction, uint64_t bytes) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    switch (direction) {
    case kXMemTransferTitleToSystem: {
        const uint64_t used = title_used_locked(s);
        if (bytes > s.title_budget - used) {
            set_last_error(kErrorNotEnoughMemory);
            return 0;
        }
        s.title_budget -= bytes;
        const uint64_t next_kp = static_cast<uint64_t>(s.kernel_pool_limit) + bytes;
        s.kernel_pool_limit = static_cast<uint32_t>(std::min<uint64_t>(next_kp, UINT32_MAX));
        sync_stats_locked(s);
        return 1;
    }
    case kXMemTransferToolsToSystem: {
        if (bytes > s.tools_budget - tools_used_locked(s)) {
            set_last_error(kErrorNotEnoughMemory);
            return 0;
        }
        s.tools_budget -= bytes;
        const uint64_t next_kp = static_cast<uint64_t>(s.kernel_pool_limit) + bytes;
        s.kernel_pool_limit = static_cast<uint32_t>(std::min<uint64_t>(next_kp, UINT32_MAX));
        sync_stats_locked(s);
        return 1;
    }
    case kXMemTransferToolsToTitle: {
        if (bytes > s.tools_budget - tools_used_locked(s)) {
            set_last_error(kErrorNotEnoughMemory);
            return 0;
        }
        s.tools_budget -= bytes;
        s.title_budget += bytes;
        sync_stats_locked(s);
        return 1;
    }
    default:
        stop(caller, "XMemTransferMemory direction %u is not a valid XMEM_TRANSFER_TYPE (0..2)", direction);
    }
}

// D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION (GDK Scarlett/d3d12_xs.h:13133-13176, 32 bytes, _Inout_):
//   +0x00 Flags (0 or 1=ENABLE_LEGACY_LOWER_BOUND)
//   +0x04 PageTableMemory4MBPageCount (0=default 5, or 1..33; game passes 4 on Series X / 3 on Series S at 0x141e1cfdd)
//   +0x08 FrameBufferPreserveMemorySizeBytes (0, -1, or <= 64 MiB)
//   +0x10 OUT MinimumValidGraphicsAddress (uint64_t)
//   +0x18 OUT MaximumValidGraphicsAddress (uint64_t)
XMEM_MS_ABI int32_t host_D3D12ConfigureVirtualMemoryX(void* config) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if (!config)
        return kHrInvalidArg;
    uint32_t w[8];
    std::memcpy(w, config, sizeof w);
    if (w[0] & ~kD3D12VmFlagLegacyLowerBound)
        stop(caller, "D3D12ConfigureVirtualMemoryX Flags 0x%x has unknown bits", w[0]);
    if (w[1] > kD3D12VmMaxPageTable4MbPages)
        return kHrInvalidArg;
    if (w[2] != 0 && w[2] != 0xffffffffu && w[2] > kD3D12VmMaxFramePreserveBytes)
        return kHrInvalidArg;
    const uint64_t min_va = kLowWindowBase;
    const uint64_t max_va = kGpuWindowEnd - 1u;
    std::memcpy(&w[4], &min_va, sizeof(min_va));
    std::memcpy(&w[6], &max_va, sizeof(max_va));
    std::memcpy(config, w, sizeof w);
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    s.vm_config.set = true;
    std::memcpy(s.vm_config.words, w, sizeof w);
    return kHrOk;
}

} // extern "C"

// XMemVirtualQuery(process, address, record) -> nonzero on success (GDK xmem.h:150-161 XMEM_BASIC_INFORMATION, 0x40
// B). The one importer is XboxBvhBuilder.dll (ValidateRehydrateAccelerationStructureBuildDesc, 0x180019bb0).
XMEM_MS_ABI int32_t host_XMemVirtualQuery(void* process, const void* address, void* out) {
    uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    if (reinterpret_cast<intptr_t>(process) != -1)
        stop(caller, "XMemVirtualQuery for process handle %p (only GetCurrentProcess() is known)", process);
    uint64_t a = reinterpret_cast<uint64_t>(address);
    if (!owns(a))
        stop(caller, "XMemVirtualQuery of 0x%llx outside console memory", static_cast<unsigned long long>(a));
    if (!out) {
        set_last_error(kErrorInvalidParameter);
        return 0;
    }
    struct Record {
        uint64_t base_address, allocation_base;
        uint32_t allocation_protect;
        uint16_t partition_id, pad0;
        uint64_t region_size;
        uint32_t state, protect, type, pad1;
        uint64_t xmem_flags; // +0x30: ULONGLONG XMemFlags (includes upper-32 tag)
        uint32_t tag_code;   // +0x38: DWORD TagCode
        char tag_fourcc[4];  // +0x3c: CHAR TagFourCC[4]
    } rec{};
    static_assert(sizeof(Record) == 0x40);
    constexpr uint32_t kMemCommit = 0x1000, kMemReserve = 0x2000, kMemFree = 0x10000, kMemPrivate = 0x20000;
    State& s = S();
    {
        host::os::CheckedLockGuard lk(s.mu);
        uint64_t page = a & ~(kPageSize - 1);
        RegionImpl* r = find_locked(s, a);
        if (!r) {
            const auto& regions = s.regions_under_mu();
            auto it = regions.upper_bound(a);
            uint64_t end = it == regions.end() ? 0 : it->first;
            for (Window w : {Window::Low4G, Window::Gpu, Window::Cpu}) {
                uint64_t lo = w == Window::Low4G ? kLowWindowBase : w == Window::Gpu ? kGpuWindowBase : kCpuWindowBase;
                uint64_t hi = w == Window::Low4G ? kLowWindowEnd : w == Window::Gpu ? kGpuWindowEnd : kCpuWindowEnd;
                if (a >= lo && a < hi && (!end || end > hi))
                    end = hi;
            }
            for (size_t i = 0; i < kMaxExternalRegions; ++i) {
                const uint64_t lo = s.external_base[i].load(std::memory_order_relaxed);
                const uint64_t hi = s.external_end[i].load(std::memory_order_relaxed);
                if (lo && a >= lo && a < hi && (!end || end > hi))
                    end = hi;
            }
            rec.base_address = page;
            rec.region_size = (end > page) ? (end - page) : 0;
            rec.state = kMemFree;
            rec.protect = kPageNoAccess;
        } else {
            uint64_t i = (page - r->base) / kPageSize;
            const bool external = (r->backing == Backing::External);
            bool committed = external || (r->has_pages() && r->frames[i] != 0);
            uint32_t prot = committed ? (external ? r->protect : r->page_protect(i)) : 0;
            uint64_t j = external ? r->npages : (i + 1);
            while (j < r->npages && (r->has_pages() && r->frames[j] != 0) == committed &&
                   (!committed || r->page_protect(j) == prot))
                ++j;
            rec.base_address = page;
            rec.allocation_base = r->base;
            rec.allocation_protect = r->protect;
            rec.region_size = (j - i) * kPageSize;
            rec.state = committed ? kMemCommit : kMemReserve;
            rec.protect = prot;
            rec.type = kMemPrivate;
            // XMemAllocDefault blocks carry no attribute word; they are CPU and graphics memory (q20 #1)
            const uint32_t flags_lo = r->backing == Backing::Heap ? 0x3u : r->attributes;
            rec.xmem_flags = (static_cast<uint64_t>(r->tag) << 32) | flags_lo;
            rec.tag_code = r->tag;
            std::memcpy(rec.tag_fourcc, &r->tag, sizeof(rec.tag_fourcc));
        }
    }
    std::memcpy(out, &rec, sizeof rec);
    return 1;
}

bool physical_span_of(uint64_t id, uint64_t& first_index, uint64_t& count) {
    if (!frame_id_well_formed(id))
        return false;
    const uint64_t idx = frame_index(id);
    State& s = S();
    host::os::CheckedLockGuard lk(s.mu);
    auto it = s.phys_spans.upper_bound(idx);
    if (it == s.phys_spans.begin())
        return false;
    --it;
    if (idx >= it->first + it->second)
        return false;
    first_index = it->first;
    count = it->second;
    return true;
}

void register_imports(ImportRegistry& reg) {
    struct {
        const char* name;
        void* fn;
    } const xm[] = {
        {"XMemAlloc", reinterpret_cast<void*>(&host_XMemAlloc)},
        {"XMemAllocDefault", reinterpret_cast<void*>(&host_XMemAllocDefault)},
        {"XMemAllocatePhysicalPages", reinterpret_cast<void*>(&host_XMemAllocatePhysicalPages)},
        {"XMemFree", reinterpret_cast<void*>(&host_XMemFree)},
        {"XMemFreeDefault", reinterpret_cast<void*>(&host_XMemFreeDefault)},
        {"XMemFreePhysicalPages", reinterpret_cast<void*>(&host_XMemFreePhysicalPages)},
        {"XMemGetWorkingSetStatistics", reinterpret_cast<void*>(&host_XMemGetWorkingSetStatistics)},
        {"XMemIsToolsMemAvailable", reinterpret_cast<void*>(&host_XMemIsToolsMemAvailable)},
        {"XMemMapPhysicalPages", reinterpret_cast<void*>(&host_XMemMapPhysicalPages)},
        {"XMemMapPhysicalPagesScatter", reinterpret_cast<void*>(&host_XMemMapPhysicalPagesScatter)},
        {"XMemTransferMemory", reinterpret_cast<void*>(&host_XMemTransferMemory)},
        {"XMemVirtualAlloc", reinterpret_cast<void*>(&host_XMemVirtualAlloc)},
        {"XMemVirtualQuery", reinterpret_cast<void*>(&host_XMemVirtualQuery)},
    };
    for (auto& e : xm)
        reg.bind("xmem.dll", e.name, e.fn);
    reg.bind("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX",
             reinterpret_cast<void*>(&host_D3D12ConfigureVirtualMemoryX));
}

} // namespace host::mem
