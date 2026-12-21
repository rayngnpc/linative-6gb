#include "loader/import_registry.h"
#include "diag/diag.h"
#include "os/file.h"
#include "os/self.h"
#include "os/vm.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace host {

std::string ascii_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c + ('a' - 'A'));
    }
    return s;
}

void ImportRegistry::bind(const std::string& dll, const std::string& symbol, void* ms_abi_fn) {
    std::lock_guard lk(mutex_);
    bindings_[ascii_lower(dll) + "!" + symbol] = ms_abi_fn;
}

void ImportRegistry::bind_ordinal(const std::string& dll, uint16_t ordinal, void* ms_abi_fn) {
    bind(dll, "#" + std::to_string(ordinal), ms_abi_fn);
}

void* ImportRegistry::lookup(const std::string& dll_lower, const std::string& symbol) const {
    std::lock_guard lk(mutex_);
    auto it = bindings_.find(dll_lower + "!" + symbol);
    return it == bindings_.end() ? nullptr : it->second;
}

void ImportRegistry::clear() {
    std::lock_guard lk(mutex_);
    bindings_.clear();
}

size_t ImportRegistry::size() const {
    std::lock_guard lk(mutex_);
    return bindings_.size();
}

namespace {

constexpr size_t kStubBytes = 32;
constexpr size_t kChunkBytes = 256u * 1024u; // 8,192 stubs per chunk

std::string fallback_format_rip(uint64_t rip) {
    char buf[160];
    std::string file;
    uint64_t off = 0;
    if (os::module_for_address(rip, file, off)) {
        std::snprintf(buf, sizeof(buf), "0x%016llx (%s+0x%llx)", static_cast<unsigned long long>(rip), file.c_str(),
                      static_cast<unsigned long long>(off));
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(rip));
    return buf;
}

struct TrapContext {
    std::string label;
    const StubPool* owner;
};

} // namespace

extern "C" [[noreturn]] __attribute__((ms_abi)) void host_unimplemented_import_trap(const void* record_ptr,
                                                                                    uint64_t caller_rip) {
    // StubRecord has the exact layout { std::string label; const StubPool* owner; }.
    struct RecordView {
        std::string label;
        const StubPool* owner;
    };
    const auto* rec = static_cast<const RecordView*>(record_ptr);
    const std::string where =
        (rec && rec->owner) ? rec->owner->resolve_caller(caller_rip) : fallback_format_rip(caller_rip);
    const char* name = rec ? rec->label.c_str() : "<unknown>";

    char q[400];
    DIAG_STOP(host_unimplemented, kUnimplementedExitCode, "callee=%s caller=%s", name,
              diag::quote(q, sizeof q, where.c_str()));
}

StubPool::StubPool(CallerResolver resolver) : resolver_(std::move(resolver)) {}

StubPool::~StubPool() {
    for (const auto& c : chunks_) {
        if (c.base)
            os::unmap_view(c.base, c.size);
        if (c.write)
            os::unmap_view(c.write, c.size);
    }
    chunks_.clear();
}

void StubPool::set_resolver(CallerResolver resolver) {
    std::lock_guard lk(mutex_);
    resolver_ = std::move(resolver);
}

std::string StubPool::resolve_caller(uint64_t caller_rip) const {
    CallerResolver r;
    {
        std::lock_guard lk(mutex_);
        r = resolver_;
    }
    if (r) {
        std::string desc = r(caller_rip);
        if (!desc.empty())
            return desc;
    }
    return fallback_format_rip(caller_rip);
}

void StubPool::allocate_chunk() {
    const os::Fd sec = os::create_section("host-import-stubs", kChunkBytes);
    if (sec == os::kNoFd)
        throw std::runtime_error("create_section failed for unimplemented import stub pool");
    void* rx = os::map_view_anywhere(sec, 0, kChunkBytes, os::Access::read_execute);
    void* rw = os::map_view_anywhere(sec, 0, kChunkBytes, os::Access::read_write);
    os::close(sec);
    if (!rx || !rw) {
        if (rx)
            os::unmap_view(rx, kChunkBytes);
        if (rw)
            os::unmap_view(rw, kChunkBytes);
        throw std::runtime_error("map_view_anywhere failed for unimplemented import stub pool");
    }
    chunks_.push_back({static_cast<uint8_t*>(rx), static_cast<uint8_t*>(rw), kChunkBytes, 0});
}

void* StubPool::get_or_create(const std::string& dll, const std::string& symbol) {
    std::lock_guard lk(mutex_);
    const std::string key = ascii_lower(dll) + "!" + symbol;
    if (auto it = stubs_.find(key); it != stubs_.end()) {
        return it->second;
    }

    if (chunks_.empty() || chunks_.back().used + kStubBytes > chunks_.back().size) {
        allocate_chunk();
    }
    Chunk& chunk = chunks_.back();
    uint8_t* code_dst = chunk.base + chunk.used;
    uint8_t* write_dst = chunk.write + chunk.used;
    chunk.used += kStubBytes;

    auto rec = std::make_unique<StubRecord>();
    rec->label = dll + "!" + symbol;
    rec->owner = this;
    const void* rec_addr = rec.get();
    records_.push_back(std::move(rec));

    // Per-import 32-byte Win64-ABI trampoline:
    //   mov rdx, [rsp]          ; caller return address
    //   mov rcx, rec_addr       ; StubRecord*
    //   mov rax, &host_unimplemented_import_trap
    //   sub rsp, 0x28           ; 16-byte align + 32-byte Win64 shadow space
    //   call rax                ; noreturn
    //   int3; int3
    uint8_t stub[kStubBytes];
    const uint64_t rec_u64 = reinterpret_cast<uint64_t>(rec_addr);
    const uint64_t trap_u64 = reinterpret_cast<uint64_t>(&host_unimplemented_import_trap);

    stub[0] = 0x48;
    stub[1] = 0x8B;
    stub[2] = 0x14;
    stub[3] = 0x24;
    stub[4] = 0x48;
    stub[5] = 0xB9;
    std::memcpy(stub + 6, &rec_u64, 8);
    stub[14] = 0x48;
    stub[15] = 0xB8;
    std::memcpy(stub + 16, &trap_u64, 8);
    stub[24] = 0x48;
    stub[25] = 0x83;
    stub[26] = 0xEC;
    stub[27] = 0x28;
    stub[28] = 0xFF;
    stub[29] = 0xD0;
    stub[30] = 0xCC;
    stub[31] = 0xCC;

    // Written through the write view before the address is handed out; the bytes are new to every CPU (never
    // executed before), and the caller publishes the address with a release store (an IAT write under a lock).
    std::memcpy(write_dst, stub, kStubBytes);
    std::atomic_thread_fence(std::memory_order_release);

    stubs_.emplace(key, code_dst);
    return code_dst;
}

size_t StubPool::stub_count() const {
    std::lock_guard lk(mutex_);
    return stubs_.size();
}

} // namespace host
