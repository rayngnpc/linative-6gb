// The C ABI's memory part (0.2): host::mem started, its imports looked up, kernel32's forwards.
#include "vkx.h"
#include "vkx_host.h"

#include "loader/import_registry.h"
#include "mem/xmem.h"

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>

namespace host::gfx {
void register_gfx_imports(host::ImportRegistry& registry); // gfx/d3d12_xs.h: d3d12_xs.dll and xg_xs.dll
} // namespace host::gfx

namespace {

std::mutex g_mu;
host::ImportRegistry* g_registry = nullptr; // set once, under g_mu, by vkx_mem_start; never freed

std::string dll_key(const char* dll) {
    std::string k(dll);
    for (char& c : k)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (k.find('.') == std::string::npos)
        k += ".dll";
    return k;
}

std::string describe(uint64_t address) {
    const VkxHostCallbacks* h = vkx::host();
    if (!h || !h->describe_address)
        return {};
    char buf[256] = {};
    h->describe_address(address, buf, sizeof buf);
    buf[sizeof buf - 1] = 0;
    return buf;
}

int32_t handled(host::mem::Handled h) {
    switch (h) {
    case host::mem::Handled::NotOurs:
        return VKX_MEM_NOT_OURS;
    case host::mem::Handled::Ok:
        return VKX_MEM_OK;
    case host::mem::Handled::Failed:
        return VKX_MEM_FAILED;
    }
    return VKX_MEM_FAILED;
}

} // namespace

extern "C" int32_t vkx_mem_start(const VkxMemConfig* config) {
    if (!vkx::host())
        return -2;
    if (!config || config->struct_size < sizeof(VkxMemConfig))
        return -1;
    std::lock_guard lk(g_mu);
    if (g_registry)
        return 0;
    host::mem::Config cfg;
    const char* spec = config->title_budget && config->title_budget[0] ? config->title_budget : "auto";
    if (!host::mem::parse_title_budget_spec(spec, cfg.title_budget_bytes))
        return -1;
    host::mem::initialize(cfg);
    host::mem::set_trace_vm(config->trace_vm != 0);
    host::mem::set_caller_describer(describe);
    auto* reg = new host::ImportRegistry;
    host::mem::register_imports(*reg);
    host::gfx::register_gfx_imports(*reg);
    g_registry = reg;
    return 0;
}

extern "C" int32_t vkx_mem_started(void) {
    return host::mem::initialized() ? 1 : 0;
}

extern "C" void* vkx_lookup_export(const char* dll, const char* name) {
    if (!dll || !name)
        return nullptr;
    host::ImportRegistry* reg;
    {
        std::lock_guard lk(g_mu);
        reg = g_registry;
    }
    return reg ? reg->lookup(dll_key(dll), name) : nullptr;
}

extern "C" void vkx_mem_set_allocation_hooks(const void* table) {
    host::mem::set_allocation_hooks(table);
}

extern "C" int32_t vkx_mem_owns(uint64_t address) {
    return host::mem::initialized() && host::mem::owns(address) ? 1 : 0;
}

extern "C" int32_t vkx_mem_virtual_free(uint64_t address, uint64_t size, uint32_t free_type) {
    if (!host::mem::initialized() || !host::mem::owns(address))
        return VKX_MEM_NOT_OURS;
    return handled(host::mem::virtual_free(address, size, free_type));
}

extern "C" int32_t vkx_mem_virtual_protect(uint64_t address, uint64_t size, uint32_t new_protect,
                                           uint32_t* old_protect) {
    if (!host::mem::initialized() || !host::mem::owns(address))
        return VKX_MEM_NOT_OURS;
    return handled(host::mem::virtual_protect(address, size, new_protect, old_protect));
}

extern "C" int32_t vkx_mem_virtual_query(uint64_t address, VkxMemQuery* out) {
    static_assert(sizeof(VkxMemQuery) == 0x38 && offsetof(VkxMemQuery, region_size) == 0x18 &&
                  offsetof(VkxMemQuery, state) == 0x20 && offsetof(VkxMemQuery, xmem_flags) == 0x30);
    if (!out || !host::mem::initialized() || !host::mem::owns(address))
        return VKX_MEM_NOT_OURS;
    uint8_t rec[0x40] = {};
    host::mem::host_XMemVirtualQuery(reinterpret_cast<void*>(intptr_t{-1}), reinterpret_cast<const void*>(address),
                                     rec);
    std::memcpy(out, rec, sizeof *out);
    return VKX_MEM_OK;
}

extern "C" int32_t vkx_mem_stats(VkxMemStats* out) {
    if (!out || out->struct_size < sizeof(VkxMemStats) || !host::mem::initialized())
        return -1;
    const host::mem::Stats s = host::mem::stats();
    out->regions = s.regions;
    out->frames_in_use = s.frames_in_use;
    out->title_used_bytes = s.title_used_bytes;
    out->title_budget_bytes = s.title_budget_bytes;
    out->mmap_calls = s.mmap_calls;
    out->mprotect_calls = s.mprotect_calls;
    out->punch_calls = s.punch_calls;
    return 0;
}

extern "C" uint64_t vkx_mem_frame_at(uint64_t address) {
    return host::mem::initialized() ? host::mem::frame_at(address) : 0;
}
