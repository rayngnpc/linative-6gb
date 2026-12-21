// vkx: DLLs the library loads itself (DLSS-NR's nvngx_dlssnr.dll) through the host's PE loader (vkx.h 0.12
// load_module / init_module / module_export), in place of the shared port's PeLoader. The imports go to the given
// registry first (their Win32 thunks, ngx_dlss_nr_win32.cpp), then to the host's own; DllMain runs on a host thread.
#include "vkx.h"
#include "vkx_host.h"

#include "gfx/d3d12_xs.h"
#include "gfx/ngx_dlss_nr.h"
#include "gfx/ngx_dlss_nr_internal.h"
#include "gfx/vk_backend.h"
#include "loader/import_registry.h"
#include "runlog.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

namespace host::gfx::nr_detail {
namespace {
struct ResolveCtx {
    host::ImportRegistry* reg;
    uint32_t hits = 0;
};

uint64_t resolve(void* c, const char* module, const char* name) {
    auto* ctx = static_cast<ResolveCtx*>(c);
    if (!module || !name)
        return 0;
    std::string m(module);
    std::transform(m.begin(), m.end(), m.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
    void* f = ctx->reg->lookup(m, name);
    if (f)
        ++ctx->hits;
    return reinterpret_cast<uint64_t>(f);
}
} // namespace

bool nr_host_load(const std::string& path, host::ImportRegistry& reg, NrHostModule& out, std::string& err) {
    const VkxHostCallbacks* h = vkx::host();
    if (!h || !h->load_module || !h->init_module || !h->module_export) {
        err = "the host gave no PE loader (vkx.h load_module)";
        return false;
    }
    ResolveCtx ctx{&reg};
    char why[512] = {};
    uint64_t size = 0;
    const uint64_t base = h->load_module(path.c_str(), &resolve, &ctx, &size, why, sizeof why);
    if (!base) {
        err = why[0] ? why : "load_module failed";
        return false;
    }
    out.base = base;
    out.size = size;
    out.from_thunks = ctx.hits;
    host::app::runlog_line(false, "[dlss-nr] %s mapped by the host at 0x%llx (%llu MiB), %u imports to the NR thunks",
                           path.c_str(), static_cast<unsigned long long>(base),
                           static_cast<unsigned long long>(size >> 20), ctx.hits);
    return true;
}

void nr_host_init(const NrHostModule& m, std::string& err) {
    const VkxHostCallbacks* h = vkx::host();
    char why[512] = {};
    if (!h || !h->init_module)
        err = "the host gave no PE loader (vkx.h init_module)";
    else if (h->init_module(m.base, why, sizeof why) != 0)
        err = why[0] ? why : "init_module failed";
}

void* nr_export(const NrHostModule& m, const char* name) {
    const VkxHostCallbacks* h = vkx::host();
    return h && h->module_export && m.base ? reinterpret_cast<void*>(h->module_export(m.base, name)) : nullptr;
}

// The section table of the mapped image (its headers are mapped at its base).
bool nr_section(const NrHostModule& m, const char* name, uint32_t& rva, uint32_t& size) {
    rva = size = 0;
    if (!m.base || m.size < 0x400)
        return false;
    const auto* b = reinterpret_cast<const uint8_t*>(m.base);
    uint32_t nt = 0;
    std::memcpy(&nt, b + 0x3c, 4);
    if (nt + 24 > m.size || std::memcmp(b + nt, "PE\0\0", 4) != 0)
        return false;
    uint16_t nsec = 0, opt = 0;
    std::memcpy(&nsec, b + nt + 6, 2);
    std::memcpy(&opt, b + nt + 20, 2);
    const uint8_t* s = b + nt + 24 + opt;
    for (uint16_t i = 0; i < nsec; ++i, s += 40) {
        if (s + 40 > b + m.size)
            return false;
        if (std::strncmp(reinterpret_cast<const char*>(s), name, 8) == 0) {
            std::memcpy(&size, s + 8, 4);
            std::memcpy(&rva, s + 12, 4);
            return true;
        }
    }
    return false;
}
} // namespace host::gfx::nr_detail

// Tests: loads a DLL through the host's PE loader as DLSS-NR's is (the NR Win32 thunks first), runs its DllMain on a
// host thread and resolves `export_name`. 1 done (out_export, out_thunk_imports set), 0 refused (why), -1 no host.
extern "C" int32_t vkx_module_test_load(const char* path, const char* export_name, uint64_t* out_export,
                                        uint32_t* out_thunk_imports, char* why, uint64_t why_len) {
    auto fail = [&](const std::string& e) {
        if (why && why_len) {
            const size_t n = std::min<size_t>(e.size(), why_len - 1);
            std::memcpy(why, e.data(), n);
            why[n] = 0;
        }
        return 0;
    };
    if (!vkx::host())
        return -1;
    static host::ImportRegistry reg; // the thunks' registry lives as long as the module
    static bool bound = false;
    if (!bound) {
        host::gfx::nr_detail::bind_win32_imports(reg);
        bound = true;
    }
    host::gfx::nr_detail::NrHostModule m;
    std::string err;
    if (!host::gfx::nr_detail::nr_host_load(path ? path : "", reg, m, err))
        return fail(err);
    host::gfx::nr_detail::nr_host_init(m, err);
    if (!err.empty())
        return fail(err);
    if (out_export)
        *out_export = reinterpret_cast<uint64_t>(host::gfx::nr_detail::nr_export(m, export_name ? export_name : ""));
    if (out_thunk_imports)
        *out_thunk_imports = m.from_thunks;
    return 1;
}

// DLSS-NR on the started device with this DLL path (empty: their search): 1 initialised, 0 refused (why, also logged),
// -1 before vkx_start. NR's Vulkan extensions are enabled on the device only when the device was made for NR.
extern "C" int32_t vkx_dlss_nr_probe(const char* dll_path, char* why, uint64_t why_len) {
    auto* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    if (!dev)
        return -1;
    static host::gfx::NgxDlssNr nr;
    std::string err;
    const bool ok = nr.initialize(dev->instance(), dev->physical_device(), dev->device(), dev->config().dlss_feature_dir,
                                  dev->config().dlss_data_dir, &err, dll_path ? dll_path : "");
    if (!ok) {
        host::app::runlog_line(true, "[dlss-nr] not available: %s", err.c_str());
        if (why && why_len) {
            const size_t n = std::min<size_t>(err.size(), why_len - 1);
            std::memcpy(why, err.data(), n);
            why[n] = 0;
        }
    }
    return ok ? 1 : 0;
}
