#include "gfx/radeon_fg.h"
#include "gfx/anr_fg.h"
#include "gfx/fg_cut_hold.h"
#include "../../sdk/radeon_fg/parameters.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace host::gfx {
namespace {
using namespace radeon;
namespace fs = std::filesystem;

// PengVIn 4789c53c, dlssg-amd 784abb8c + scalar-mma.patch, Linux DLSS-G 310.9.16.
constexpr const char* nvml_name = "libnvidia-ml.so.1";
constexpr const char* feature_name = "libnvidia-ngx-dlssg.so";
constexpr std::string_view fg_hash = "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7";

struct Close {
    void operator()(void* lib) const { dlclose(lib); }
};
using Library = std::unique_ptr<void, Close>;

template <class T> T symbol(const Library& lib, const char* name) {
    return reinterpret_cast<T>(dlsym(lib.get(), name));
}

bool error(std::string& why, const char* message) {
    why = message;
    return false;
}

bool ngx_ok(uint32_t code, const char* operation, std::string& why, bool anr = false) {
    if (anr ? code == 1 : (code & 0xfff00000) != 0xbad00000) return true;
    char text[96];
    std::snprintf(text, sizeof(text), "%s %s failed (0x%08x)", anr ? "ANR FG" : "Radeon DLSS-G", operation, code);
    return error(why, text);
}

bool file(const fs::path& path, uintmax_t minimum = 1) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) && fs::file_size(path, ec) >= minimum && !ec;
}

// Do not introduce an OpenSSL link dependency for builds that never opt in.
bool verified_feature(const fs::path& path, std::string& why) {
    Library crypto(dlopen("libcrypto.so.3", RTLD_LOCAL | RTLD_NOW));
    using Hash = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);
    auto sha256 = crypto ? symbol<Hash>(crypto, "SHA256") : nullptr;
    if (!sha256) return error(why, "Radeon DLSS-G verification requires libcrypto.so.3");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return error(why, "Missing native Linux DLSS-G 310.9.16");
    struct stat st{};
    void* data = MAP_FAILED;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
        data = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return error(why, "Cannot read native Linux DLSS-G");
    unsigned char hash[32]{};
    const bool ok = sha256(static_cast<unsigned char*>(data), st.st_size, hash) != nullptr;
    munmap(data, st.st_size);
    char hex[65]{};
    for (size_t i = 0; i < sizeof(hash); ++i)
        std::snprintf(hex + i * 2, 3, "%02x", hash[i]);
#ifdef VKX_RADEON_FG_TEST_SHA256
    constexpr std::string_view expected = VKX_RADEON_FG_TEST_SHA256;
#else
    constexpr auto expected = fg_hash;
#endif
    return (ok && expected == hex) || error(why, "Native DLSS-G 310.9.16 SHA-256 mismatch");
}

bool kernels(const fs::path& cache, bool scalar) {
    std::ifstream stamps(cache / "setup-done.txt");
    std::string line;
    bool stamped = false;
    while (std::getline(stamps, line)) {
        if (line.starts_with(fg_hash) && line.size() > fg_hash.size() && line[fg_hash.size()] == ' ') {
            // Scalar must be the patched T0 translator without the T1 WMMA replacements.
            const auto version = line.substr(fg_hash.size() + 1);
            stamped = scalar ? version == "beb50fb50b3b821b"
                             : (version == "ea558fca1c5d5ce9" || version == "b8df348699f3ee11");
        }
    }
    if (!stamped) return false;
    std::ifstream modules(cache / ("modules-" + std::string(fg_hash.substr(0, 16)) + ".txt"));
    bool any = false;
    while (std::getline(modules, line)) {
        std::istringstream row(line);
        std::string hash, arch, name;
        if (!(row >> hash >> arch >> name) || hash.size() != 64 ||
            hash.find_first_not_of("0123456789abcdef") != hash.npos || !arch.starts_with("sm_"))
            return false;
        const auto dir = cache / "kernels" / hash;
        do {
            if (name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_$") !=
                    name.npos ||
                !file(dir / (name + ".spv"), 20) || !file(dir / (name + ".meta")))
                return false;
            if (scalar) {
                // The stamp hashes translator sources, not PTXC_SCALAR_MMA. Reject a
                // T0 cache built without the switch even if it has the same stamp.
                std::ifstream meta(dir / (name + ".meta"));
                std::string field;
                while (std::getline(meta, field) && !field.starts_with("mma ")) {
                }
                if (field != "mma 0") return false;
            }
            any = true;
        } while (row >> name);
    }
    return any && modules.eof();
}

struct Rect {
    uint32_t x, y, w, h;
    bool fits(const DlssImageResource& r) const {
        return w && h && w <= r.width && h <= r.height && x <= r.width - w && y <= r.height - h;
    }
};

bool general(const DlssImageResource& r) {
    return r.valid() && r.current_layout == VK_IMAGE_LAYOUT_GENERAL && r.restore_layout == VK_IMAGE_LAYOUT_GENERAL &&
           r.subresource_range.aspectMask && r.subresource_range.levelCount == 1 && r.subresource_range.layerCount == 1;
}

Resource resource(const DlssImageResource& r, bool writable = false) {
    return {r.view, r.image, r.subresource_range, r.format, r.width, r.height, 0, writable};
}

// DLSS-G 310.9.16 first accesses some of its newly bound scratch images in
// GENERAL without recording a layout transition. Intercept only the procedure
// addresses given to the feature, never the application's Vulkan dispatch.
struct ProviderDispatch {
    VkDevice device;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkCmdPipelineBarrier barrier;
};

// Vulkan proc addresses have no userdata. An NGX call on this thread borrows its
// runtime's dispatch. Only synchronous CreateFeature gets a recording command
// buffer and an image set, neither of which survives the call or crosses threads.
struct ProviderCall {
    const ProviderDispatch& dispatch;
    VkCommandBuffer creation;
    std::vector<VkImage> pending;
    static inline thread_local ProviderCall* current{};
    ProviderCall* previous = current;

    explicit ProviderCall(const ProviderDispatch& d, VkCommandBuffer cmd = VK_NULL_HANDLE)
        : dispatch(d), creation(cmd) {
        if (cmd) pending.reserve(32);
        current = this;
    }
    ~ProviderCall() { current = previous; }
    ProviderCall(const ProviderCall&) = delete;
    ProviderCall& operator=(const ProviderCall&) = delete;

    static bool internal_color(const VkImageCreateInfo& ci) {
        if (ci.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED || ci.imageType != VK_IMAGE_TYPE_2D ||
            !(ci.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
            (ci.flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_DISJOINT_BIT |
                         VK_IMAGE_CREATE_PROTECTED_BIT | VK_IMAGE_CREATE_ALIAS_BIT)))
            return false;
        for (auto* ext = static_cast<const VkBaseInStructure*>(ci.pNext); ext; ext = ext->pNext) {
            if (ext->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO ||
                ext->sType == VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR)
                return false;
        }
        // Explicit scratch formats; never guess an aspect for other formats.
        switch (ci.format) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R32_SFLOAT:
            return true;
        default:
            return false;
        }
    }

    static ProviderCall* recording(VkDevice device) {
        return current && current->creation && current->dispatch.device == device ? current : nullptr;
    }
    template <class T> static T next(VkDevice device, const char* name) {
        // Cached provider entrypoints can also be used from an NGX worker.
        auto get = current ? current->dispatch.gdpa : vkGetDeviceProcAddr;
        return reinterpret_cast<T>(get(device, name));
    }
    static VkResult VKAPI_CALL create_image(VkDevice device, const VkImageCreateInfo* ci,
                                            const VkAllocationCallbacks* alloc, VkImage* image) {
        auto fn = next<PFN_vkCreateImage>(device, "vkCreateImage");
        if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
        const auto result = fn(device, ci, alloc, image);
        if (auto* call = recording(device); call && result == VK_SUCCESS && *image && internal_color(*ci))
            call->pending.push_back(*image);
        return result;
    }
    static void VKAPI_CALL destroy_image(VkDevice device, VkImage image, const VkAllocationCallbacks* alloc) {
        if (auto* call = recording(device)) std::erase(call->pending, image);
        if (auto fn = next<PFN_vkDestroyImage>(device, "vkDestroyImage")) fn(device, image, alloc);
    }
    static VkResult VKAPI_CALL bind_image(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
        auto fn = next<PFN_vkBindImageMemory>(device, "vkBindImageMemory");
        if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
        const auto result = fn(device, image, memory, offset);
        auto* call = recording(device);
        if (!call || result != VK_SUCCESS || !std::erase(call->pending, image)) return result;
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.image = image;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        call->dispatch.barrier(call->creation, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                               0, nullptr, 0, nullptr, 1, &b);
        return result;
    }
    static PFN_vkVoidFunction wrap(const char* name, PFN_vkVoidFunction real) {
        if (!real) return nullptr;
        if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(gdpa);
        if (!std::strcmp(name, "vkGetInstanceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(gipa);
        if (!std::strcmp(name, "vkCreateImage")) return reinterpret_cast<PFN_vkVoidFunction>(create_image);
        if (!std::strcmp(name, "vkDestroyImage")) return reinterpret_cast<PFN_vkVoidFunction>(destroy_image);
        if (!std::strcmp(name, "vkBindImageMemory")) return reinterpret_cast<PFN_vkVoidFunction>(bind_image);
        return real;
    }
    static PFN_vkVoidFunction VKAPI_CALL gipa(VkInstance instance, const char* name) {
        auto get = current ? current->dispatch.gipa : vkGetInstanceProcAddr;
        return wrap(name, get(instance, name));
    }
    static PFN_vkVoidFunction VKAPI_CALL gdpa(VkDevice device, const char* name) {
        auto get = current ? current->dispatch.gdpa : vkGetDeviceProcAddr;
        return wrap(name, get(device, name));
    }
};

} // namespace

bool RadeonFgRuntime::needs_scalar_mma(uint32_t id) {
    // Unknown AMD IDs follow PengVIn's conservative RDNA2 path, including APUs.
    return !((id >= 0x7440 && id <= 0x74ff) || (id >= 0x7550 && id <= 0x75ff) || id == 0x15bf || id == 0x1900 ||
             id == 0x150e || id == 0x1586 || id == 0x1114);
}

bool RadeonFgRuntime::check_install(const fs::path& root, uint32_t id, std::string& why) {
    why.clear();
    if (!root.is_absolute() || !id)
        return error(why, "Radeon DLSS-G needs an absolute install directory and device ID");
    if (!file(root / "nvxrt/nvxrt_layer.json") || !file(root / "nvxrt/libVkLayer_nvxrt.so"))
        return error(why, "Radeon DLSS-G needs the nvxrt layer and manifest");
    if (!file(root / nvml_name)) return error(why, "Missing private DLSS-G NVML compatibility library");
    auto cache = root / "cache";
    const bool scalar = needs_scalar_mma(id);
    const auto marker = cache / "scalar" / std::to_string(id);
    std::error_code ec;
    if (scalar && !file(marker, 0)) return error(why, "Missing RDNA2 scalar MMA device marker");
    if (!scalar && fs::exists(marker, ec)) return error(why, "Unexpected scalar MMA device marker on RDNA3/4");
    if (scalar) cache /= "scalar";
    if (!kernels(cache, scalar))
        return error(why,
                     scalar ? "Incomplete or stale RDNA2 scalar MMA kernel cache" : "Incomplete DLSS-G kernel cache");
    return verified_feature(root / feature_name, why);
}

struct RadeonFgRuntime::State {
    std::mutex mutex;
    Library nvml, library;
    std::unique_ptr<AnrFg> anr;
    VkPhysicalDevice physical = VK_NULL_HANDLE; // ANR: the scene-cut hold's buffer memory
    ProviderDispatch dispatch{};
    uint32_t max_generated = 1;
    Params init;
    uint32_t (*create)(VkDevice, VkCommandBuffer, int, Params*, void**){};
    uint32_t (*evaluate)(VkCommandBuffer, const void*, Params*, void*){};
    uint32_t (*release)(void*){};
    uint32_t (*shutdown)(VkDevice){};
    ~State() {
        ProviderCall call(dispatch);
        if (shutdown) shutdown(dispatch.device);
    }
};

std::shared_ptr<RadeonFgRuntime> RadeonFgRuntime::open(const fs::path& root, const std::wstring& log_dir,
                                                       VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                                       PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                                                       std::string& why) {
    why.clear();
    auto fail = [&](const char* reason) -> std::shared_ptr<RadeonFgRuntime> {
        why = reason;
        return {};
    };
    if (!instance || !physical || !device || !gipa || !gdpa || !log_dir.starts_with(L'/'))
        return fail("Invalid Vulkan handles or DLSS-G log directory");
    auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(instance, "vkGetPhysicalDeviceProperties2"));
    if (!props) return fail("Radeon DLSS-G requires vkGetPhysicalDeviceProperties2");
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    props(physical, &properties);
    if (properties.properties.vendorID != 0x1002) return fail("Radeon DLSS-G requires an AMD device");
    const char* cache = std::getenv("NVXRT_CACHE");
    if (!cache || fs::path(cache) != root / "cache")
        return fail("Set NVXRT_CACHE to the DLSS-G cache before Vulkan startup");
    const char* exec = std::getenv("NVXRT_EXEC");
    if ((exec && std::string_view(exec) != "1") || std::getenv("NVXRT_SKIP"))
        return fail("nvxrt execution is disabled or filtered");
    for (const char* fn : {"vkCreateCuModuleNVX", "vkCreateCuFunctionNVX", "vkDestroyCuModuleNVX",
                           "vkDestroyCuFunctionNVX", "vkCmdCuLaunchKernelNVX", "vkGetImageViewHandleNVX",
                           "vkGetImageViewHandle64NVX", "vkGetImageViewAddressNVX"}) {
        if (!gdpa(device, fn)) return fail("nvxrt device dispatch unavailable; enable both NVX extensions");
    }
    if (!check_install(root, properties.properties.deviceID, why)) return {};
    auto state = std::make_shared<State>();
    state->dispatch = {device, gipa, gdpa,
                       reinterpret_cast<PFN_vkCmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"))};
    if (!state->dispatch.barrier) return fail("No Vulkan barrier dispatch for Radeon DLSS-G");
    // The feature opens NVML by SONAME. Never redirect an existing NVML client or
    // share one device UUID between concurrent runtimes.
    static std::mutex load_mutex;
    std::lock_guard lock(load_mutex);
    if (Library(dlopen(nvml_name, RTLD_NOLOAD | RTLD_NOW)))
        return fail("NVML already loaded; refusing shared DLSS-G NVML state");
    state->nvml.reset(dlopen((root / nvml_name).c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!state->nvml || Library(dlopen(nvml_name, RTLD_NOLOAD | RTLD_NOW)).get() != state->nvml.get())
        return fail("Cannot resolve private DLSS-G NVML by SONAME");
    const auto set_uuid = symbol<void (*)(const uint8_t*)>(state->nvml, "pengvin_nvml_stub_set_uuid");
    if (!set_uuid) return fail("Wrong DLSS-G NVML compatibility library");
    set_uuid(id.deviceUUID);
    auto& lib = state->library;
    lib.reset(dlopen((root / feature_name).c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!lib) return fail("Cannot load the native DLSS-G feature library");
    using Init = uint32_t (*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                              PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t, const Params*);
    const auto init = symbol<Init>(lib, "NVSDK_NGX_VULKAN_Init_Ext2");
    const auto populate = symbol<uint32_t (*)(Params*)>(lib, "NVSDK_NGX_VULKAN_PopulateParameters_Impl");
    state->create = symbol<decltype(state->create)>(lib, "NVSDK_NGX_VULKAN_CreateFeature1");
    state->evaluate = symbol<decltype(state->evaluate)>(lib, "NVSDK_NGX_VULKAN_EvaluateFeature");
    state->release = symbol<decltype(state->release)>(lib, "NVSDK_NGX_VULKAN_ReleaseFeature");
    if (!init || !populate || !state->create || !state->evaluate || !state->release)
        return fail("Missing native Vulkan DLSS-G feature exports");
    ProviderCall call(state->dispatch);
    const auto result = init(0x564b5846, log_dir.c_str(), instance, physical, device, ProviderCall::gipa,
                             ProviderCall::gdpa, 0x15, &state->init);
    if (!ngx_ok(result, "Init_Ext2", why)) return {};
    state->shutdown = symbol<decltype(state->shutdown)>(lib, "NVSDK_NGX_VULKAN_Shutdown1");
    Params caps;
    if (!ngx_ok(populate(&caps), "PopulateParameters_Impl", why)) return {};
    uint32_t max = 1;
    caps.Get("DLSSG.MultiFrameCountMax", &max);
    state->max_generated = std::clamp(max, 1u, 5u);
    return std::shared_ptr<RadeonFgRuntime>(new RadeonFgRuntime(std::move(state)));
}

std::shared_ptr<RadeonFgRuntime> RadeonFgRuntime::from_anr(std::unique_ptr<AnrFg> anr, VkPhysicalDevice physical,
                                                           VkDevice dev, PFN_vkCmdPipelineBarrier barrier) {
    auto state = std::make_shared<State>();
    state->physical = physical;
    state->dispatch.device = dev;
    state->dispatch.barrier = barrier;
    state->max_generated = anr->maximum;
    state->anr = std::move(anr);
    return std::shared_ptr<RadeonFgRuntime>(new RadeonFgRuntime(std::move(state)));
}

uint32_t RadeonFgRuntime::max_generated() const {
    return state_->max_generated;
}

struct RadeonFg::Feature {
    std::shared_ptr<RadeonFgRuntime::State> runtime;
    void* handle{};
    DlssFgCreateParams desc{};
    Params params;
    // NGX keeps the parameter map across evaluations. Keep its pointer targets alive, too.
    DlssFgEvalParams frame{};
    Resource back{}, depth{}, motion{}, hudless{}, output{};
    // ANR's scene cuts (fg_cut_hold.h): its DLSSG.OutputDisableInterpolation word and the pass that reads it.
    std::unique_ptr<FgCutHold> cut;
    bool failed = false;
};

RadeonFg::RadeonFg(std::unique_ptr<Feature> feature) : feature_(std::move(feature)) {}
RadeonFg::~RadeonFg() {
    std::lock_guard lock(feature_->runtime->mutex);
    ProviderCall call(feature_->runtime->dispatch);
    if (feature_->runtime->anr) feature_->runtime->anr->release(feature_->handle);
    else feature_->runtime->release(feature_->handle);
}

std::shared_ptr<RadeonFg> RadeonFgRuntime::create(VkCommandBuffer cmd, const DlssFgCreateParams& desc, bool lite,
                                                  std::string& why) {
    why.clear();
    if (!cmd || !desc.width || !desc.height ||
        (desc.backbuffer_format != VK_FORMAT_R8G8B8A8_UNORM &&
         desc.backbuffer_format != VK_FORMAT_A2B10G10R10_UNORM_PACK32)) {
        why = "Unsupported Radeon DLSS-G create parameters";
        return {};
    }
    if (state_->anr && (desc.width < 640 || desc.height < 360 || desc.width > 7680 || desc.height > 4320)) {
        why = "ANR FG V.B20 requires 640x360 through 7680x4320";
        return {};
    }
    auto f = std::make_unique<RadeonFg::Feature>();
    f->runtime = state_;
    f->desc = desc;
    if (!f->desc.render_width) f->desc.render_width = desc.width;
    if (!f->desc.render_height) f->desc.render_height = desc.height;
    auto& p = f->params;
    p.Set("CreationNodeMask", desc.creation_node_mask);
    p.Set("VisibilityNodeMask", desc.visibility_node_mask);
    if (state_->anr) { p.Set("Width", desc.width); p.Set("Height", desc.height); }
    p.Set("DLSSG.Width", desc.width);
    p.Set("DLSSG.Height", desc.height);
    p.Set("DLSSG.BackbufferFormat", unsigned(desc.backbuffer_format));
    p.Set("DLSSG.RenderWidth", f->desc.render_width);
    p.Set("DLSSG.RenderHeight", f->desc.render_height);
    p.Set("DLSSG.InternalWidth", f->desc.render_width);
    p.Set("DLSSG.InternalHeight", f->desc.render_height);
    p.Set("DLSSG.DynamicResolution", unsigned(desc.dynamic_resolution));
    if (lite) {
        p.Set("DLSSG.LiteCandidateBlendingEnabled", 1u);
        p.Set("DLSSG.UserInterfaceRecompositionEnabled", 0u);
    }
    std::lock_guard lock(state_->mutex);
    uint32_t code;
    {
        ProviderCall call(state_->dispatch, cmd);
        code = state_->anr ? state_->anr->create(cmd, p, &f->handle) : state_->create(state_->dispatch.device, cmd, 11, &p, &f->handle);
        // The scene-cut word joins the map after creation, cleared on the same command buffer before any evaluation.
        if (state_->anr && FgCutHold::wanted()) {
            f->cut = FgCutHold::create(state_->dispatch.device, state_->physical);
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "vkx: ANR scene cuts %s\n",
                             f->cut ? "show the rendered frame in place of generated ones"
                                    : "not held back (the hold's buffer or pipeline could not be made)");
            if (f->cut) {
                f->cut->clear(cmd);
                p.Set("DLSSG.OutputDisableInterpolation",
                      static_cast<void*>(const_cast<NgxBufferResource*>(f->cut->resource())));
            }
        }
    }
    if (!ngx_ok(code, "CreateFeature1", why, bool(state_->anr))) return {};
    if (!f->handle) {
        why = "DLSS-G CreateFeature1 returned no handle";
        return {};
    }
    return std::shared_ptr<RadeonFg>(new RadeonFg(std::move(f)));
}

bool RadeonFg::record(VkCommandBuffer cmd, const DlssFgEvalParams& input, std::string& why) {
    why.clear();
    auto& f = *feature_;
    std::lock_guard lock(f.runtime->mutex);
    if (f.failed) return error(why, "NGX FG feature failed; recreate before reuse");
    if (!cmd || !input.multi_frame_count || input.multi_frame_count > f.runtime->max_generated ||
        !input.multi_frame_index || input.multi_frame_index > input.multi_frame_count)
        return error(why, "Invalid DLSS-G command buffer or generated frame index");
    const auto& b = input.backbuffer;
    const auto& d = input.depth;
    const auto& m = input.motion_vectors;
    const auto& o = input.output_interpolated;
    const auto& h = input.hudless.image || input.hudless.view ? input.hudless : b;
    if (!general(b) || !general(d) || !general(m) || !general(h) || !general(o) || !o.read_write ||
        o.image == b.image || o.image == d.image || o.image == m.image || o.image == h.image ||
        b.format != f.desc.backbuffer_format || h.format != b.format || o.format != b.format ||
        m.format != VK_FORMAT_R16G16_SFLOAT ||
        (d.format != VK_FORMAT_R32_SFLOAT && d.format != VK_FORMAT_D32_SFLOAT &&
         d.format != VK_FORMAT_D32_SFLOAT_S8_UINT) ||
        input.ui.image || input.ui_alpha.image || input.output_real.image)
        return error(why, "Unsupported NGX FG images; expected GENERAL and a distinct storage output");
    const Rect back{input.backbuffer_subrect_x, input.backbuffer_subrect_y,
                    input.backbuffer_subrect_w ? input.backbuffer_subrect_w : b.width,
                    input.backbuffer_subrect_h ? input.backbuffer_subrect_h : b.height};
    const Rect out{input.output_interp_subrect_x, input.output_interp_subrect_y,
                   input.output_interp_subrect_w ? input.output_interp_subrect_w : o.width,
                   input.output_interp_subrect_h ? input.output_interp_subrect_h : o.height};
    const Rect depth{input.depth_subrect_x, input.depth_subrect_y,
                     input.depth_subrect_w ? input.depth_subrect_w : d.width,
                     input.depth_subrect_h ? input.depth_subrect_h : d.height};
    const Rect mv{input.mv_subrect_x, input.mv_subrect_y, input.mv_subrect_w ? input.mv_subrect_w : m.width,
                  input.mv_subrect_h ? input.mv_subrect_h : m.height};
    if (!back.fits(b) || !back.fits(h) || !out.fits(o) || !depth.fits(d) || !mv.fits(m) || back.w != f.desc.width ||
        back.h != f.desc.height || out.w != back.w || out.h != back.h || depth.w > f.desc.render_width ||
        depth.h > f.desc.render_height || !std::isfinite(input.mv_scale_x) || !std::isfinite(input.mv_scale_y))
        return error(why, "Invalid DLSS-G active rect or motion scale");

    f.frame = input;
    auto& v = f.frame;
    auto& p = f.params;
    f.back = resource(b);
    f.hudless = resource(h);
    f.depth = resource(d);
    f.motion = resource(m);
    f.output = resource(o, true);
    p.Set("DLSSG.Backbuffer", &f.back);
    p.Set("DLSSG.HUDLess", h.image != b.image ? &f.hudless : &f.back);
    p.Set("DLSSG.Depth", &f.depth);
    p.Set("DLSSG.MVecs", &f.motion);
    p.Set("DLSSG.OutputInterpolated", &f.output);
    p.Set("DLSSG.MultiFrameCount", v.multi_frame_count);
    p.Set("DLSSG.MultiFrameIndex", v.multi_frame_index);
    if (v.backbuffer_frame_id)
        p.Set("DLSSG.BackbufferFrameID", static_cast<unsigned long long>(v.backbuffer_frame_id));
    else
        p.erase("DLSSG.BackbufferFrameID");
    p.Set("DLSSG.Reset", unsigned(v.reset));
    p.Set("DLSSG.CameraViewToClip", v.camera_view_to_clip);
    p.Set("DLSSG.ClipToCameraView", v.clip_to_camera_view);
    p.Set("DLSSG.ClipToLensClip", v.clip_to_lens_clip);
    p.Set("DLSSG.ClipToPrevClip", v.clip_to_prev_clip);
    p.Set("DLSSG.PrevClipToClip", v.prev_clip_to_clip);
    // ANR consumes pixel scales (nr-record FORMAT.md); Linux DLSS-G uses normalized motion.
    p.Set("DLSSG.MvecScaleX", f.runtime->anr ? v.mv_scale_x : v.mv_scale_x / float(mv.w));
    p.Set("DLSSG.MvecScaleY", f.runtime->anr ? v.mv_scale_y : v.mv_scale_y / float(mv.h));
    p.Set("DLSSG.JitterOffsetX", v.jitter_offset_x);
    p.Set("DLSSG.JitterOffsetY", v.jitter_offset_y);
    p.Set("DLSSG.CameraPinholeOffsetX", v.camera_pinhole_offset_x);
    p.Set("DLSSG.CameraPinholeOffsetY", v.camera_pinhole_offset_y);
#define CAMERA(axis, field)                                                                                            \
    p.Set("DLSSG.Camera" axis "X", v.field[0]);                                                                        \
    p.Set("DLSSG.Camera" axis "Y", v.field[1]);                                                                        \
    p.Set("DLSSG.Camera" axis "Z", v.field[2])
    CAMERA("Pos", camera_pos);
    CAMERA("Up", camera_up);
    CAMERA("Right", camera_right);
    CAMERA("Fwd", camera_fwd);
#undef CAMERA
    p.Set("DLSSG.CameraNear", v.camera_near);
    p.Set("DLSSG.CameraFar", v.camera_far);
    p.Set("DLSSG.CameraFOV", v.camera_fov);
    p.Set("DLSSG.CameraAspectRatio", v.camera_aspect_ratio);
    // ANR uses this flag to select the PQ model. The Linux feature expects display-encoded buffers.
    p.Set("DLSSG.ColorBuffersHDR", unsigned(f.runtime->anr && b.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32));
    p.Set("DLSSG.DepthInverted", unsigned(v.depth_inverted));
    p.Set("DLSSG.CameraMotionIncluded", unsigned(v.camera_motion_included));
    p.Set("DLSSG.NotRenderingGameFrames", unsigned(v.not_rendering_game_frames));
    p.Set("DLSSG.OrthoProjection", unsigned(v.ortho_projection));
    p.Set("DLSSG.MvecDilated", unsigned(v.mv_dilated));
    p.Set("DLSSG.MvecJittered", unsigned(v.mv_jittered));
    p.Set("DLSSG.MvecInvalidValue", v.mv_invalid_value);
    p.Set("DLSSG.MinRelativeLinearDepthObjectSeparation", v.min_relative_linear_depth_object_separation);
    p.Set("DLSSG.MenuDetectionEnabled", unsigned(v.menu_detection_enabled));
#define RECT(name, rect)                                                                                               \
    p.Set("DLSSG." name "SubrectBaseX", rect.x);                                                                       \
    p.Set("DLSSG." name "SubrectBaseY", rect.y);                                                                       \
    p.Set("DLSSG." name "SubrectWidth", rect.w);                                                                       \
    p.Set("DLSSG." name "SubrectHeight", rect.h)
    RECT("InputBackbuffer", back);
    if (f.runtime->anr) { RECT("Backbuffer", back); }
    RECT("HUDLess", back);
    RECT("OutputInterpolated", out);
    RECT("Depth", depth);
    RECT("MVecs", mv);
#undef RECT
    // The layer binds sampled and storage descriptors with GENERAL. In subrect
    // mode the presenter already emits these dependencies around interpolation.
    auto barrier = [&](bool before) {
        if (!v.manage_barriers && !f.runtime->anr) return;
        std::array<VkImageMemoryBarrier, 4> inputs{};
        uint32_t count = 0;
        // V.B20 transitions its borrowed inputs to GENERAL and back. It expects
        // color as shader-read and the OptiScaler guidance copies as transfer
        // destinations, even when the presenter owns subrect clears.
        if (f.runtime->anr) {
            for (const auto* image : {&b, &d, &m, &h}) {
                if (std::any_of(inputs.begin(), inputs.begin() + count,
                                [&](const auto& entry){ return entry.image == image->image; })) continue;
                auto& entry = inputs[count++];
                entry.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                const auto expected = image == &b ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                   : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                entry.oldLayout = before ? VK_IMAGE_LAYOUT_GENERAL : expected;
                entry.newLayout = before ? expected : VK_IMAGE_LAYOUT_GENERAL;
                entry.srcQueueFamilyIndex = entry.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                entry.image = image->image;
                entry.subresourceRange = image->subresource_range;
                if (image->barrier_aspect_mask) entry.subresourceRange.aspectMask = image->barrier_aspect_mask;
                entry.srcAccessMask = entry.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            }
        }
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        f.runtime->dispatch.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                    &memory, 0, nullptr, count, inputs.data());
    };
    barrier(true);
    ProviderCall call(f.runtime->dispatch);
    const auto code = f.runtime->anr ? f.runtime->anr->evaluate(cmd, f.handle, p) : f.runtime->evaluate(cmd, f.handle, &p, nullptr);
    barrier(false);
    f.failed = !ngx_ok(code, "EvaluateFeature", why, bool(f.runtime->anr));
    // After the evaluation's all-commands barrier: the rendered frame over the generated one when ANR flagged a cut.
    if (!f.failed && f.cut)
        f.cut->record(cmd, b.view, o.view,
                      {int32_t(back.x), int32_t(back.y), int32_t(out.x), int32_t(out.y), int32_t(back.w),
                       int32_t(back.h)});
    return !f.failed;
}

} // namespace host::gfx
