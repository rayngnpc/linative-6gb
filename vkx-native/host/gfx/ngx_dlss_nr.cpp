#include "gfx/ngx_dlss_nr.h"
#include "gfx/ngx_dlss_nr_internal.h"

#include "loader/import_registry.h"
#include <cstdint>
#include "os/self.h"
#include "threads/guest_thread.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace host::gfx {

#if defined(__linux__) && defined(__x86_64__)

namespace {

using namespace nr_detail;

constexpr uint32_t kNgxFeatureDlssNr = 18u;
constexpr uint32_t kNgxVersionApi = 0x0000015u; // NVSDK_NGX_Version_API
constexpr uint32_t kNgxResultSuccess = 0x00000001u;
constexpr uint32_t kNgxResultFailFeatureNotSupported = 0xBAD00001u;
constexpr uint32_t kNgxResultFailPlatformError = 0xBAD00002u;
constexpr uint32_t kNgxResultFailInvalidParameter = 0xBAD00004u;
constexpr uint32_t kNgxResultFailNotInitialized = 0xBAD00008u;

inline bool ngx_succeeded(uint32_t r) noexcept {
    return (r & 0xFFF00000u) != 0xBAD00000u && r != 0u;
}

// Matches NVSDK_NGX_Resource_VK from nvsdk_ngx_defs_vk.h (identical layout on Win64 and Linux x64).
struct NgxImageViewInfoVk {
    VkImageView ImageView;
    VkImage Image;
    VkImageSubresourceRange SubresourceRange;
    VkFormat Format;
    uint32_t Width;
    uint32_t Height;
};
struct NgxBufferInfoVk {
    VkBuffer Buffer;
    uint32_t SizeInBytes;
};
struct NgxResourceVk {
    union {
        NgxImageViewInfoVk ImageViewInfo;
        NgxBufferInfoVk BufferInfo;
    } Resource;
    uint32_t Type; // 0 = VK_IMAGEVIEW, 1 = VK_BUFFER
    bool ReadWrite;
};

static_assert(sizeof(NgxImageViewInfoVk) == 48, "NgxImageViewInfoVk ABI mismatch");
static_assert(sizeof(NgxResourceVk) == 56, "NgxResourceVk ABI mismatch");

NgxResourceVk make_ngx_vk_resource(const DlssImageResource& r) noexcept {
    NgxResourceVk out{};
    out.Resource.ImageViewInfo.ImageView = r.view;
    out.Resource.ImageViewInfo.Image = r.image;
    out.Resource.ImageViewInfo.SubresourceRange = r.subresource_range;
    out.Resource.ImageViewInfo.Format = r.format;
    out.Resource.ImageViewInfo.Width = r.width;
    out.Resource.ImageViewInfo.Height = r.height;
    out.Type = 0u; // NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW
    out.ReadWrite = r.read_write;
    return out;
}

// --------------------------------------------------------------------------- MSVC-ABI NVSDK_NGX_Parameter
// Verified against nvngx_dlssnr.dll disassembly: MSVC reverses each overloaded virtual group.
//   Set[0..7]: void*, ID3D12Resource*, ID3D11Resource*, int, unsigned int, double, float, unsigned long long
//   Get[8..15]: void**, ID3D12Resource**, ID3D11Resource**, int*, unsigned int*, double*, float*, unsigned long long*
//   Reset[16]

struct MsvcNgxParam;

struct MsvcNgxParamVtable {
    void(NR_MS_ABI* set_ptr)(MsvcNgxParam*, const char*, void*);
    void(NR_MS_ABI* set_d3d12)(MsvcNgxParam*, const char*, void*);
    void(NR_MS_ABI* set_d3d11)(MsvcNgxParam*, const char*, void*);
    void(NR_MS_ABI* set_i)(MsvcNgxParam*, const char*, int32_t);
    void(NR_MS_ABI* set_ui)(MsvcNgxParam*, const char*, uint32_t);
    void(NR_MS_ABI* set_d)(MsvcNgxParam*, const char*, double);
    void(NR_MS_ABI* set_f)(MsvcNgxParam*, const char*, float);
    void(NR_MS_ABI* set_ull)(MsvcNgxParam*, const char*, uint64_t);

    uint32_t(NR_MS_ABI* get_ptr)(const MsvcNgxParam*, const char*, void**);
    uint32_t(NR_MS_ABI* get_d3d12)(const MsvcNgxParam*, const char*, void**);
    uint32_t(NR_MS_ABI* get_d3d11)(const MsvcNgxParam*, const char*, void**);
    uint32_t(NR_MS_ABI* get_i)(const MsvcNgxParam*, const char*, int32_t*);
    uint32_t(NR_MS_ABI* get_ui)(const MsvcNgxParam*, const char*, uint32_t*);
    uint32_t(NR_MS_ABI* get_d)(const MsvcNgxParam*, const char*, double*);
    uint32_t(NR_MS_ABI* get_f)(const MsvcNgxParam*, const char*, float*);
    uint32_t(NR_MS_ABI* get_ull)(const MsvcNgxParam*, const char*, uint64_t*);

    void(NR_MS_ABI* reset)(MsvcNgxParam*);
};

struct MsvcNgxParam {
    const MsvcNgxParamVtable* vtable;
    using Value = std::variant<uint64_t, int32_t, uint32_t, float, double, void*>;
    mutable std::mutex mu;
    std::unordered_map<std::string, Value> values;

    MsvcNgxParam();

    void set_ull(const char* k, uint64_t v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void set_i(const char* k, int32_t v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void set_ui(const char* k, uint32_t v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void set_f(const char* k, float v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void set_d(const char* k, double v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void set_ptr(const char* k, void* v) {
        if (!k)
            return;
        std::lock_guard<std::mutex> lk(mu);
        values[k] = v;
    }
    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        values.clear();
    }

    template <typename T> uint32_t get_numeric(const char* k, T* out) const {
        if (!k || !out)
            return kNgxResultFailInvalidParameter;
        std::lock_guard<std::mutex> lk(mu);
        auto it = values.find(k);
        if (it == values.end())
            return kNgxResultFailInvalidParameter;
        bool ok = false;
        std::visit(
            [&](const auto& val) {
                using V = std::decay_t<decltype(val)>;
                if constexpr (!std::is_same_v<V, void*>) {
                    *out = static_cast<T>(val);
                    ok = true;
                }
            },
            it->second);
        return ok ? kNgxResultSuccess : kNgxResultFailInvalidParameter;
    }

    uint32_t get_ptr(const char* k, void** out) const {
        if (!k || !out)
            return kNgxResultFailInvalidParameter;
        std::lock_guard<std::mutex> lk(mu);
        auto it = values.find(k);
        if (it == values.end())
            return kNgxResultFailInvalidParameter;
        if (auto* p = std::get_if<void*>(&it->second)) {
            *out = *p;
            return kNgxResultSuccess;
        }
        return kNgxResultFailInvalidParameter;
    }
};

void NR_MS_ABI mp_set_ptr(MsvcNgxParam* s, const char* k, void* v) {
    s->set_ptr(k, v);
}
void NR_MS_ABI mp_set_i(MsvcNgxParam* s, const char* k, int32_t v) {
    s->set_i(k, v);
}
void NR_MS_ABI mp_set_ui(MsvcNgxParam* s, const char* k, uint32_t v) {
    s->set_ui(k, v);
}
void NR_MS_ABI mp_set_d(MsvcNgxParam* s, const char* k, double v) {
    s->set_d(k, v);
}
void NR_MS_ABI mp_set_f(MsvcNgxParam* s, const char* k, float v) {
    s->set_f(k, v);
}
void NR_MS_ABI mp_set_ull(MsvcNgxParam* s, const char* k, uint64_t v) {
    s->set_ull(k, v);
}
uint32_t NR_MS_ABI mp_get_ptr(const MsvcNgxParam* s, const char* k, void** o) {
    return s->get_ptr(k, o);
}
uint32_t NR_MS_ABI mp_get_i(const MsvcNgxParam* s, const char* k, int32_t* o) {
    return s->get_numeric(k, o);
}
uint32_t NR_MS_ABI mp_get_ui(const MsvcNgxParam* s, const char* k, uint32_t* o) {
    return s->get_numeric(k, o);
}
uint32_t NR_MS_ABI mp_get_d(const MsvcNgxParam* s, const char* k, double* o) {
    return s->get_numeric(k, o);
}
uint32_t NR_MS_ABI mp_get_f(const MsvcNgxParam* s, const char* k, float* o) {
    return s->get_numeric(k, o);
}
uint32_t NR_MS_ABI mp_get_ull(const MsvcNgxParam* s, const char* k, uint64_t* o) {
    return s->get_numeric(k, o);
}
void NR_MS_ABI mp_reset(MsvcNgxParam* s) {
    s->reset();
}

const MsvcNgxParamVtable kMsvcNgxParamVtable = {
    &mp_set_ptr, &mp_set_ptr, &mp_set_ptr, &mp_set_i,  &mp_set_ui, &mp_set_d, &mp_set_f,   &mp_set_ull, &mp_get_ptr,
    &mp_get_ptr, &mp_get_ptr, &mp_get_i,   &mp_get_ui, &mp_get_d,  &mp_get_f, &mp_get_ull, &mp_reset,
};

MsvcNgxParam::MsvcNgxParam() : vtable(&kMsvcNgxParamVtable) {}

using PfnNgxVkInitExt2 = uint32_t(NR_MS_ABI*)(uint64_t app_id, const char16_t* data_path, VkInstance inst,
                                              VkPhysicalDevice pd, VkDevice dev, decltype(&ms_vkGetInstanceProcAddr),
                                              decltype(&ms_vkGetDeviceProcAddr), uint32_t sdk_ver,
                                              const MsvcNgxParam* params);
using PfnNgxVkCreateFeature1 = uint32_t(NR_MS_ABI*)(VkDevice dev, VkCommandBuffer cmd, uint32_t feature_id,
                                                    const MsvcNgxParam* params, void** out_handle);
using PfnNgxVkEvaluateFeature = uint32_t(NR_MS_ABI*)(VkCommandBuffer cmd, const void* handle,
                                                     const MsvcNgxParam* params, void* callback);
using PfnNgxVkReleaseFeature = uint32_t(NR_MS_ABI*)(void* handle);
using PfnNgxVkShutdown1 = uint32_t(NR_MS_ABI*)(VkDevice dev);

} // namespace

struct NgxDlssNr::Impl {
    mutable std::mutex mu;
    bool initialized = false;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t gpu_arch = 0;
    std::string dll_path;

    std::unique_ptr<host::ImportRegistry> registry;
    // vkx: the module mapped by the host's PE loader (vkx.h load_module), in place of the shared port's PeLoader.
    // The host never unloads it (no DLL_PROCESS_DETACH): a later initialize reuses it and its thunks' registry.
    nr_detail::NrHostModule module;

    PfnNgxVkInitExt2 fn_init_ext2 = nullptr;
    PfnNgxVkCreateFeature1 fn_create_feature1 = nullptr;
    PfnNgxVkEvaluateFeature fn_evaluate_feature = nullptr;
    PfnNgxVkReleaseFeature fn_release_feature = nullptr;
    PfnNgxVkShutdown1 fn_shutdown1 = nullptr;

    MsvcNgxParam init_params;
    MsvcNgxParam create_params;
    MsvcNgxParam eval_params;
    void* feature_handle = nullptr;

    uint32_t last_result = 0;
    std::string last_error;

    bool set_error_locked(std::string msg, std::string* out_error = nullptr) {
        last_error = std::move(msg);
        if (out_error)
            *out_error = last_error;
        return false;
    }

    static void run_in_guest_gate(const std::function<void()>& fn) {
        if (host::GuestThread::current() != nullptr) {
            fn();
            return;
        }
        host::GuestThread::enter_current(fn, false);
    }

    void destroy_feature_locked() {
        if (feature_handle && fn_release_feature) {
            void* h = feature_handle;
            feature_handle = nullptr;
            run_in_guest_gate([&] { (void)fn_release_feature(h); });
        }
    }

    void shutdown_locked() {
        destroy_feature_locked();
        if (initialized && fn_shutdown1) {
            VkDevice dev = device;
            run_in_guest_gate([&] { (void)fn_shutdown1(dev); });
        }
        initialized = false;
        device = VK_NULL_HANDLE;
        fn_init_ext2 = nullptr;
        fn_create_feature1 = nullptr;
        fn_evaluate_feature = nullptr;
        fn_release_feature = nullptr;
        fn_shutdown1 = nullptr;
        {
            std::lock_guard<std::mutex> blk(g_bridge.mu);
            if (module.base && g_bridge.dll_base == reinterpret_cast<uint8_t*>(module.base)) {
                g_bridge.dll_base = nullptr;
                g_bridge.dll_image_size = 0;
                g_bridge.rsrc_rva = 0;
                g_bridge.rsrc_size = 0;
                g_bridge.kernel32_registry = nullptr;
                g_bridge.device = VK_NULL_HANDLE;
                g_bridge.phys = VK_NULL_HANDLE;
                g_bridge.instance = VK_NULL_HANDLE;
            }
        }
    }
};

NgxDlssNr::NgxDlssNr() : impl_(std::make_unique<Impl>()) {}
NgxDlssNr::~NgxDlssNr() {
    shutdown();
}

std::string NgxDlssNr::locate_dll(const std::string& feature_search_path, const std::string& explicit_dll_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto check = [&](const fs::path& p) -> std::string {
        if (!p.empty() && fs::is_regular_file(p, ec))
            return fs::weakly_canonical(p, ec).string();
        return {};
    };
    if (!explicit_dll_path.empty()) {
        if (auto r = check(explicit_dll_path); !r.empty())
            return r;
    }
    if (!feature_search_path.empty()) {
        fs::path fp(feature_search_path);
        if (auto r = check(fp / "nvngx_dlssnr.dll"); !r.empty())
            return r;
        if (auto r = check(fp / ".." / ".." / "Windows_x86_64" / "rel" / "nvngx_dlssnr.dll"); !r.empty())
            return r;
        if (auto r = check(fp / ".." / ".." / ".." / ".." / "dlss-nr" / "nvngx_dlssnr.dll"); !r.empty())
            return r;
    }
    if (auto r = check(fs::path("/dlss-nr/nvngx_dlssnr.dll")); !r.empty())
        return r;
    if (auto r = check(fs::path("local") / "third-party" / "dlss-nr" / "nvngx_dlssnr.dll"); !r.empty())
        return r;
    if (const auto self = host::os::self_executable(); !self.empty()) {
        fs::path cur = fs::path(self).parent_path();
        for (int depth = 0; depth < 7 && !cur.empty(); ++depth) {
            if (auto r = check(cur / "local" / "third-party" / "dlss-nr" / "nvngx_dlssnr.dll"); !r.empty())
                return r;
            cur = cur.parent_path();
        }
    }
    return {};
}

void NgxDlssNr::required_instance_extensions(std::vector<std::string>& out) {
    auto add = [&](const char* e) {
        if (std::find(out.begin(), out.end(), e) == out.end())
            out.emplace_back(e);
    };
    add(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
}

void NgxDlssNr::required_device_extensions(std::vector<std::string>& out) {
    auto add = [&](const char* e) {
        if (std::find(out.begin(), out.end(), e) == out.end())
            out.emplace_back(e);
    };
    add(VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
    add(VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME);
    add(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    add(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
}

bool NgxDlssNr::initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                           const std::string& feature_search_path, const std::string& data_path, std::string* out_error,
                           const std::string& explicit_dll_path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->initialized)
        return true;
    if (instance == VK_NULL_HANDLE || physical_device == VK_NULL_HANDLE || device == VK_NULL_HANDLE)
        return impl_->set_error_locked("DLSS-NR initialize requires valid VkInstance/VkPhysicalDevice/VkDevice",
                                       out_error);

    const std::string dll = locate_dll(feature_search_path, explicit_dll_path);
    if (dll.empty()) {
        impl_->last_result = kNgxResultFailFeatureNotSupported;
        return impl_->set_error_locked(
            "nvngx_dlssnr.dll not found (set VKX_DLSSNR_DLL or place in local/third-party/dlss-nr/)", out_error);
    }

    // Verify NVIDIA GPU and required Vulkan extensions before mapping 159 MiB PE image.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device, &props);
    if (props.vendorID != 0x10deu) {
        impl_->last_result = kNgxResultFailFeatureNotSupported;
        return impl_->set_error_locked("DLSS-NR requires an NVIDIA GPU", out_error);
    }

    load_real_vk_table(instance, device);
    if (!has_required_nr_vk_procs()) {
        impl_->last_result = kNgxResultFailFeatureNotSupported;
        return impl_->set_error_locked(
            "Required Vulkan extensions missing on VkDevice (VK_NVX_binary_import / VK_NVX_image_view_handle / "
            "VK_KHR_buffer_device_address / VK_KHR_push_descriptor)",
            out_error);
    }

    uint32_t gpu_impl = 0, gpu_rev = 0;
    const uint32_t gpu_arch = infer_nvidia_arch_from_pci(props, gpu_impl, gpu_rev);
    const uint64_t luid = query_device_luid(physical_device);

    if (!impl_->registry) {
        impl_->registry = std::make_unique<host::ImportRegistry>();
        bind_win32_imports(*impl_->registry);
    }
    if (!impl_->module.base) {
        std::string err;
        if (!nr_host_load(dll, *impl_->registry, impl_->module, err)) {
            impl_->last_result = kNgxResultFailPlatformError;
            return impl_->set_error_locked("the host's PE loader refused nvngx_dlssnr.dll: " + err, out_error);
        }
    }

    // Locate .rsrc section for embedded CG2R weights (from the mapped headers).
    uint32_t rsrc_rva = 0, rsrc_sz = 0;
    nr_section(impl_->module, ".rsrc", rsrc_rva, rsrc_sz);

    {
        std::lock_guard<std::mutex> blk(g_bridge.mu);
        g_bridge.dll_base = reinterpret_cast<uint8_t*>(impl_->module.base);
        g_bridge.dll_image_size = uint32_t(impl_->module.size);
        g_bridge.rsrc_rva = rsrc_rva;
        g_bridge.rsrc_size = rsrc_sz;
        g_bridge.dll_path = dll;
        g_bridge.dll_path_w = utf8_to_utf16(dll);
        g_bridge.instance = instance;
        g_bridge.phys = physical_device;
        g_bridge.device = device;
        g_bridge.synthetic_luid = luid;
        g_bridge.gpu_arch_id = gpu_arch;
        g_bridge.gpu_impl_id = gpu_impl;
        g_bridge.gpu_rev_id = gpu_rev;
        g_bridge.pci_vendor_id = props.vendorID;
        g_bridge.pci_device_id = props.deviceID;
        g_bridge.kernel32_registry = impl_->registry.get();
    }

    // Resolve Vulkan snippet exports.
    impl_->fn_init_ext2 =
        reinterpret_cast<PfnNgxVkInitExt2>(nr_export(impl_->module, "NVSDK_NGX_VULKAN_Init_Ext2"));
    impl_->fn_create_feature1 =
        reinterpret_cast<PfnNgxVkCreateFeature1>(nr_export(impl_->module, "NVSDK_NGX_VULKAN_CreateFeature1"));
    impl_->fn_evaluate_feature =
        reinterpret_cast<PfnNgxVkEvaluateFeature>(nr_export(impl_->module, "NVSDK_NGX_VULKAN_EvaluateFeature"));
    impl_->fn_release_feature =
        reinterpret_cast<PfnNgxVkReleaseFeature>(nr_export(impl_->module, "NVSDK_NGX_VULKAN_ReleaseFeature"));
    impl_->fn_shutdown1 = reinterpret_cast<PfnNgxVkShutdown1>(nr_export(impl_->module, "NVSDK_NGX_VULKAN_Shutdown1"));

    if (!impl_->fn_init_ext2 || !impl_->fn_create_feature1 || !impl_->fn_evaluate_feature ||
        !impl_->fn_release_feature || !impl_->fn_shutdown1) {
        impl_->shutdown_locked();
        impl_->last_result = kNgxResultFailPlatformError;
        return impl_->set_error_locked("nvngx_dlssnr.dll missing required NVSDK_NGX_VULKAN_* exports", out_error);
    }

    // Activate PE DLL (TLS callbacks + DllMain(DLL_PROCESS_ATTACH)): vkx, on a host thread made for it (vkx.h
    // init_module; once).
    std::string act_err;
    nr_host_init(impl_->module, act_err);
    if (!act_err.empty()) {
        impl_->shutdown_locked();
        impl_->last_result = kNgxResultFailPlatformError;
        return impl_->set_error_locked("nvngx_dlssnr.dll DllMain activation failed: " + act_err, out_error);
    }

    const std::string resolved_data = data_path.empty() ? "." : data_path;
    std::error_code ec;
    std::filesystem::create_directories(resolved_data, ec);
    const std::u16string data_w = utf8_to_utf16(resolved_data);

    impl_->init_params.reset();
    uint32_t res = kNgxResultFailPlatformError;
    impl_->run_in_guest_gate([&] {
        res =
            impl_->fn_init_ext2(0x1337ull, data_w.c_str(), instance, physical_device, device, &ms_vkGetInstanceProcAddr,
                                &ms_vkGetDeviceProcAddr, kNgxVersionApi, &impl_->init_params);
    });
    impl_->last_result = res;
    if (!ngx_succeeded(res)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "NVSDK_NGX_VULKAN_Init_Ext2(nvngx_dlssnr.dll) failed: 0x%08x", res);
        impl_->shutdown_locked();
        return impl_->set_error_locked(buf, out_error);
    }

    impl_->initialized = true;
    impl_->device = device;
    impl_->gpu_arch = gpu_arch;
    impl_->dll_path = dll;
    impl_->last_error.clear();
    return true;
}

bool NgxDlssNr::initialized() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized;
}

bool NgxDlssNr::feature_created() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->feature_handle != nullptr;
}

DlssNrCapabilities NgxDlssNr::query_capabilities() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    DlssNrCapabilities caps{};
    caps.nr_available = impl_->initialized;
    caps.ngx_result = impl_->last_result;
    caps.gpu_arch = impl_->gpu_arch;
    caps.dll_path = impl_->dll_path;
    if (!impl_->initialized)
        caps.diagnostic = impl_->last_error.empty() ? "DLSS-NR not initialized" : impl_->last_error;
    return caps;
}

bool NgxDlssNr::create_feature(VkCommandBuffer cmd, const DlssNrCreateParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) {
        impl_->last_result = kNgxResultFailNotInitialized;
        return impl_->set_error_locked("DLSS-NR create_feature called before initialize()", out_error);
    }
    if (cmd == VK_NULL_HANDLE || params.width == 0 || params.height == 0) {
        impl_->last_result = kNgxResultFailInvalidParameter;
        return impl_->set_error_locked("DLSS-NR create_feature requires valid cmd and non-zero width/height",
                                       out_error);
    }
    if (impl_->feature_handle != nullptr) {
        impl_->last_result = kNgxResultFailInvalidParameter;
        return impl_->set_error_locked("DLSS-NR feature already exists; call destroy_feature() first", out_error);
    }

    const float ratio = std::clamp(params.scaling_ratio, 0.25f, 1.0f);
    impl_->create_params.reset();
    impl_->create_params.set_ui("CreationNodeMask", params.creation_node_mask ? params.creation_node_mask : 1u);
    impl_->create_params.set_ui("VisibilityNodeMask", params.visibility_node_mask ? params.visibility_node_mask : 1u);
    impl_->create_params.set_ui("DLSSNR.Width", params.width);
    impl_->create_params.set_ui("DLSSNR.Height", params.height);
    impl_->create_params.set_f("DLSSNR.ScalingRatio", ratio);
    impl_->create_params.set_i("DLSSNR.Hint.Render.Preset", params.render_preset);

    void* handle = nullptr;
    uint32_t res = kNgxResultFailPlatformError;
    impl_->run_in_guest_gate([&] {
        res = impl_->fn_create_feature1(impl_->device, cmd, kNgxFeatureDlssNr, &impl_->create_params, &handle);
    });
    impl_->last_result = res;
    if (!ngx_succeeded(res) || !handle) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "NVSDK_NGX_VULKAN_CreateFeature1(DLSSNR %ux%u ratio=%.2f preset=%d) failed: 0x%08x", params.width,
                      params.height, ratio, params.render_preset, res);
        return impl_->set_error_locked(buf, out_error);
    }

    impl_->feature_handle = handle;
    impl_->last_error.clear();
    return true;
}

bool NgxDlssNr::evaluate(VkCommandBuffer cmd, const DlssNrEvalParams& params, std::string* out_error) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || !impl_->feature_handle) {
        impl_->last_result = kNgxResultFailNotInitialized;
        return impl_->set_error_locked("DLSS-NR evaluate called without active feature", out_error);
    }
    if (cmd == VK_NULL_HANDLE || !params.color.valid() || !params.output.valid()) {
        impl_->last_result = kNgxResultFailInvalidParameter;
        return impl_->set_error_locked("DLSS-NR evaluate requires valid cmd, color, and output resources", out_error);
    }

    NgxResourceVk color_res = make_ngx_vk_resource(params.color);
    NgxResourceVk output_res = make_ngx_vk_resource(params.output);
    NgxResourceVk depth_res{};
    NgxResourceVk mv_res{};
    NgxResourceVk mask_res{};
    const bool has_depth = params.depth.valid();
    const bool has_mv = params.motion_vectors.valid();
    const bool has_mask = params.control_mask.valid();
    if (has_depth)
        depth_res = make_ngx_vk_resource(params.depth);
    if (has_mv)
        mv_res = make_ngx_vk_resource(params.motion_vectors);
    if (has_mask)
        mask_res = make_ngx_vk_resource(params.control_mask);

    auto set_subrect = [&](const char* prefix, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                           const DlssImageResource& r) {
        const uint32_t rw = w ? w : r.width;
        const uint32_t rh = h ? h : r.height;
        std::string p(prefix);
        impl_->eval_params.set_i((p + "SubrectBaseX").c_str(), static_cast<int32_t>(x));
        impl_->eval_params.set_i((p + "SubrectBaseY").c_str(), static_cast<int32_t>(y));
        impl_->eval_params.set_i((p + "SubrectWidth").c_str(), static_cast<int32_t>(rw));
        impl_->eval_params.set_i((p + "SubrectHeight").c_str(), static_cast<int32_t>(rh));
    };

    impl_->eval_params.reset();
    impl_->eval_params.set_ptr("DLSSNR.Color", &color_res);
    set_subrect("DLSSNR.Color", params.color_subrect_x, params.color_subrect_y, params.color_subrect_w,
                params.color_subrect_h, params.color);

    impl_->eval_params.set_ptr("DLSSNR.Output", &output_res);
    set_subrect("DLSSNR.Output", params.output_subrect_x, params.output_subrect_y, params.output_subrect_w,
                params.output_subrect_h, params.output);

    if (has_depth) {
        impl_->eval_params.set_ptr("DLSSNR.Depth", &depth_res);
        set_subrect("DLSSNR.Depth", params.depth_subrect_x, params.depth_subrect_y, params.depth_subrect_w,
                    params.depth_subrect_h, params.depth);
    }
    if (has_mv) {
        impl_->eval_params.set_ptr("DLSSNR.MVec", &mv_res);
        set_subrect("DLSSNR.MVec", params.mv_subrect_x, params.mv_subrect_y, params.mv_subrect_w, params.mv_subrect_h,
                    params.motion_vectors);
    }
    if (has_mask) {
        impl_->eval_params.set_ptr("DLSSNR.ControlMask", &mask_res);
        set_subrect("DLSSNR.ControlMask", params.control_mask_subrect_x, params.control_mask_subrect_y,
                    params.control_mask_subrect_w, params.control_mask_subrect_h, params.control_mask);
    }

    impl_->eval_params.set_f("DLSSNR.MVecScaleX", params.mv_scale_x);
    impl_->eval_params.set_f("DLSSNR.MVecScaleY", params.mv_scale_y);
    impl_->eval_params.set_f("DLSSNR.Intensity", std::clamp(params.intensity, 0.0f, 1.0f));
    impl_->eval_params.set_f("DLSSNR.ScalingRatio", std::clamp(params.scaling_ratio, 0.25f, 1.0f));
    impl_->eval_params.set_f("DLSSNR.LocalToneStrength", params.local_tone_strength);
    impl_->eval_params.set_f("DLSSNR.LocalStructureStrength", params.local_structure_strength);
    impl_->eval_params.set_f("DLSSNR.SkinStructureStrength", params.skin_structure_strength);
    impl_->eval_params.set_ui("DLSSNR.Style", params.style);
    impl_->eval_params.set_i("DLSSNR.DepthInverted", params.depth_inverted ? 1 : 0);
    impl_->eval_params.set_i("DLSSNR.Reset", params.reset ? 1 : 0);
    impl_->eval_params.set_i("DLSSNR.Enabled", params.enabled ? 1 : 0);
    impl_->eval_params.set_i("DLSSNR.UICorrection", 0);
    impl_->eval_params.set_i("DLSSNR.UseAutoMask", params.use_auto_mask ? 1 : 0);

    if (params.manage_barriers)
        emit_nr_barriers_pre(cmd, params);

    uint32_t res = kNgxResultFailPlatformError;
    impl_->run_in_guest_gate(
        [&] { res = impl_->fn_evaluate_feature(cmd, impl_->feature_handle, &impl_->eval_params, nullptr); });

    if (params.manage_barriers)
        emit_nr_barriers_post(cmd, params);

    impl_->last_result = res;
    if (!ngx_succeeded(res)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "NVSDK_NGX_VULKAN_EvaluateFeature(DLSSNR) failed: 0x%08x", res);
        return impl_->set_error_locked(buf, out_error);
    }
    impl_->last_error.clear();
    return true;
}

void NgxDlssNr::destroy_feature() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->destroy_feature_locked();
}

void NgxDlssNr::shutdown() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->shutdown_locked();
}

uint32_t NgxDlssNr::last_ngx_result() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->last_result;
}

std::string NgxDlssNr::last_error() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->last_error;
}

#else // non-Linux or non-x86_64 stub

struct NgxDlssNr::Impl {};
NgxDlssNr::NgxDlssNr() : impl_(std::make_unique<Impl>()) {}
NgxDlssNr::~NgxDlssNr() = default;
std::string NgxDlssNr::locate_dll(const std::string&, const std::string&) {
    return {};
}
void NgxDlssNr::required_instance_extensions(std::vector<std::string>&) {}
void NgxDlssNr::required_device_extensions(std::vector<std::string>&) {}
bool NgxDlssNr::initialize(VkInstance, VkPhysicalDevice, VkDevice, const std::string&, const std::string&,
                           std::string* out_error, const std::string&) {
    if (out_error)
        *out_error = "In-process DLSS-NR PE bridge is only supported on Linux x86_64";
    return false;
}
bool NgxDlssNr::initialized() const noexcept {
    return false;
}
bool NgxDlssNr::feature_created() const noexcept {
    return false;
}
DlssNrCapabilities NgxDlssNr::query_capabilities() const {
    DlssNrCapabilities c{};
    c.diagnostic = "DLSS-NR unavailable on this platform";
    return c;
}
bool NgxDlssNr::create_feature(VkCommandBuffer, const DlssNrCreateParams&, std::string* out_error) {
    if (out_error)
        *out_error = "DLSS-NR unavailable on this platform";
    return false;
}
bool NgxDlssNr::evaluate(VkCommandBuffer, const DlssNrEvalParams&, std::string* out_error) {
    if (out_error)
        *out_error = "DLSS-NR unavailable on this platform";
    return false;
}
void NgxDlssNr::destroy_feature() {}
void NgxDlssNr::shutdown() {}
uint32_t NgxDlssNr::last_ngx_result() const noexcept {
    return 0;
}
std::string NgxDlssNr::last_error() const {
    return "DLSS-NR unavailable on this platform";
}

#endif

} // namespace host::gfx
