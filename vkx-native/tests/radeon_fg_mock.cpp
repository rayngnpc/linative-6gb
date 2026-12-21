// Compile against NVIDIA's public headers, not the adapter's parameter/resource
// definitions: a reordered vtable or different union layout must fail this test.
#include <vulkan/vulkan.h>
#include <nvsdk_ngx_params.h>
#include <nvsdk_ngx_defs_vk.h>
#include <nvsdk_ngx_defs_dlssg.h>
#include <cassert>
#include <cstring>
#include <dlfcn.h>
#include <thread>

namespace {
using P = NVSDK_NGX_Parameter;
using R = NVSDK_NGX_Resource_VK;
constexpr auto ok = NVSDK_NGX_Result_Success;
constexpr auto bad = NVSDK_NGX_Result_FAIL_InvalidParameter;
unsigned calls[6]{};
PFN_vkCreateImage make_image{};
PFN_vkBindImageMemory bind_image{};
PFN_vkDestroyImage drop_image{};
VkDevice gpu{};

VkImage make(unsigned id, VkFormat format = VK_FORMAT_R16G16_SFLOAT, VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED,
             VkImageCreateFlags flags = 0) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.flags = flags;
    ci.initialLayout = layout;
    ci.extent = {id, 160, 1};
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.mipLevels = ci.arrayLayers = 1;
    VkImage image{};
    const auto rc = make_image(gpu, &ci, nullptr, &image);
    assert(rc == (id == 111 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS));
    return image;
}
void bind(VkImage image) {
    assert(bind_image(gpu, image, VkDeviceMemory(123), 0) == VK_SUCCESS);
}

void test_create_scope() {
    bind(VkImage(100)); // made at init, not by CreateFeature
    bind(VkImage(400)); // application image
    auto scratch = make(101);
    assert(bind_image(gpu, scratch, VkDeviceMemory(123), 1) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
    bind(scratch); // exactly one transition, after successful bind
    bind(scratch);
    bind(make(102, VK_FORMAT_D32_SFLOAT));
    bind(make(103, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM));
    bind(make(104, VK_FORMAT_R8_UNORM, VK_IMAGE_LAYOUT_PREINITIALIZED));
    bind(make(105, VK_FORMAT_R8_UNORM, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_CREATE_SPARSE_BINDING_BIT));
    auto old = make(106);
    drop_image(gpu, old, nullptr);
    bind(make(106, VK_FORMAT_D16_UNORM)); // reused handle
    auto on_worker = make(107);
    std::thread([=] { bind(on_worker); }).join();
    auto other_device = make(108);
    assert(bind_image(VkDevice(8), other_device, VkDeviceMemory(123), 0) == VK_SUCCESS);
    make(110);       // bound later, after CreateFeature returns
    bind(make(111)); // failed creation must not enter the set
}

template <class T = unsigned> T get(const P* p, const char* name) {
    T value{};
    assert(p->Get(name, &value) == ok);
    return value;
}

void test_nvml() {
    auto* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD);
    assert(lib);
    auto count = reinterpret_cast<int (*)(unsigned*)>(dlsym(lib, "nvmlDeviceGetCount_v2"));
    auto device = reinterpret_cast<int (*)(unsigned, const void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto uuid = reinterpret_cast<int (*)(const void*, char*, unsigned)>(dlsym(lib, "nvmlDeviceGetUUID"));
    auto arch = reinterpret_cast<int (*)(const void*, unsigned*)>(dlsym(lib, "nvmlDeviceGetArchitecture"));
    auto driver = reinterpret_cast<int (*)(char*, unsigned)>(dlsym(lib, "nvmlSystemGetDriverVersion"));
    const void* handle = nullptr;
    unsigned n = 0;
    char text[41]{};
    assert(count && device && uuid && arch && driver);
    assert(count(&n) == 0 && n == 1 && count(nullptr) == 2);
    assert(device(1, &handle) == 2 && device(0, &handle) == 0 && handle);
    assert(uuid(handle, text, sizeof(text)) == 0 && !strcmp(text, "GPU-00112233-4455-6677-8899-aabbccddeeff"));
    assert(uuid(nullptr, text, sizeof(text)) == 2 && uuid(handle, text, 4) == 7 && !strcmp(text, "GPU"));
    assert(arch(handle, &n) == 0 && n == 10 && driver(text, 8) == 0 && !strcmp(text, "596.36"));
    dlclose(lib);
}
} // namespace

extern "C" {
unsigned* radeon_mock_calls() {
    return calls;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long app, const wchar_t* logs, VkInstance instance,
                                            VkPhysicalDevice physical, VkDevice dev, PFN_vkGetInstanceProcAddr gipa,
                                            PFN_vkGetDeviceProcAddr gdpa, NVSDK_NGX_Version ver, const P* init) {
    assert(app && logs && instance && physical && dev && gipa && gdpa && ver == NVSDK_NGX_Version_API && init);
    test_nvml();
    gpu = dev;
    auto get = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(instance, "vkGetDeviceProcAddr"));
    assert(get == gdpa && !gdpa(dev, "vkMissingMockFunction"));
    make_image = reinterpret_cast<PFN_vkCreateImage>(gipa(instance, "vkCreateImage"));
    bind_image = reinterpret_cast<PFN_vkBindImageMemory>(get(dev, "vkBindImageMemory"));
    drop_image = reinterpret_cast<PFN_vkDestroyImage>(gdpa(dev, "vkDestroyImage"));
    assert(make_image && bind_image && drop_image);
    make(100);
    bind(make(99));
    ++calls[0];
    return ok;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_PopulateParameters_Impl(P* p) {
    p->Set("int", -17);
    p->Set("ull", 0x123456789abcdef0ULL);
    p->Set("float", 0.125f);
    p->Set("double", 0.5);
    p->Set("11", reinterpret_cast<ID3D11Resource*>(p));
    p->Set("12", reinterpret_cast<ID3D12Resource*>(p));
    assert(get<int>(p, "int") == -17 && get<double>(p, "int") == -17.0);
    assert(get<unsigned long long>(p, "ull") == 0x123456789abcdef0ULL);
    assert(get<double>(p, "float") == 0.125 && get<float>(p, "double") == 0.5f);
    assert(get<ID3D11Resource*>(p, "11") == reinterpret_cast<ID3D11Resource*>(p));
    assert(get<ID3D12Resource*>(p, "12") == reinterpret_cast<ID3D12Resource*>(p));
    p->Reset();
    unsigned untouched = 20;
    assert(p->Get("int", &untouched) == NVSDK_NGX_Result_Fail && untouched == 20);
    p->Set(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, 8u);
    return ok;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_CreateFeature1(VkDevice device, VkCommandBuffer cmd, NVSDK_NGX_Feature feature, P* p,
                                                 void** handle) {
    assert(device && cmd && feature == NVSDK_NGX_Feature_FrameGeneration);
    assert(get(p, "DLSSG.Width") == 1280 && get(p, "DLSSG.Height") == 720);
    assert(get(p, "DLSSG.RenderWidth") == 640 && get(p, "DLSSG.InternalHeight") == 360);
    assert(get(p, "CreationNodeMask") == 1 && get(p, "VisibilityNodeMask") == 1);
    if (calls[1]++ == 0) {
        assert(get(p, "DLSSG.LiteCandidateBlendingEnabled") == 1);
        assert(get(p, "DLSSG.UserInterfaceRecompositionEnabled") == 0);
    } else {
        unsigned ignored;
        assert(p->Get("DLSSG.LiteCandidateBlendingEnabled", &ignored) == NVSDK_NGX_Result_Fail);
    }
    if (calls[5] == 1) {
        bind(VkImage(110)); // pending state cannot carry over to another create call
        return bad;
    }
    test_create_scope();
    *handle = p;
    return ok;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer cmd, const void* handle, P* p, void* callback) {
    assert(cmd && handle == p && !callback);
    bind(VkImage(110));
    bind(make(120));
    auto image = [&](const char* key) { return static_cast<const R*>(get<void*>(p, key)); };
    auto* back = image(NVSDK_NGX_DLSSG_Parameter_Backbuffer);
    auto* output = image(NVSDK_NGX_DLSSG_Parameter_OutputInterpolated);
    assert(back->Type == NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW && !back->ReadWrite && output->ReadWrite);
    assert(back->Resource.ImageViewInfo.Width == 1440 &&
           back->Resource.ImageViewInfo.Format == VK_FORMAT_R8G8B8A8_UNORM);
    assert(image("DLSSG.Depth")->Resource.ImageViewInfo.SubresourceRange.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
    assert(image("DLSSG.MVecs")->Resource.ImageViewInfo.Format == VK_FORMAT_R16G16_SFLOAT);
    assert(get(p, "DLSSG.InputBackbufferSubrectBaseX") == 80 && get(p, "DLSSG.OutputInterpolatedSubrectWidth") == 1280);
    assert(get(p, "DLSSG.HUDLessSubrectBaseX") == 80 && get(p, "DLSSG.DepthSubrectHeight") == 360);
    assert(get<float>(p, "DLSSG.MvecScaleX") == -1.f && get<float>(p, "DLSSG.MvecScaleY") == .5f);
    assert(get<float>(p, "DLSSG.CameraPosZ") == 42.f && get<float>(p, "DLSSG.JitterOffsetX") == -.25f);
    assert(get(p, "DLSSG.MvecJittered") && get(p, "DLSSG.DepthInverted") && get(p, "DLSSG.MultiFrameCount") == 3);
    assert(static_cast<float*>(get<void*>(p, "DLSSG.PrevClipToClip"))[13] == 3.5f);
    const auto index = get(p, "DLSSG.MultiFrameIndex");
    assert(index == calls[2] + 1 && get(p, "DLSSG.Reset") == (index == 1));
    assert((image("DLSSG.HUDLess")->Resource.ImageViewInfo.Image == back->Resource.ImageViewInfo.Image) ==
           (index == 1));
    assert((image("DLSSG.HUDLess") == back) == (index == 1));
    if (index == 3) {
        unsigned long long omitted;
        assert(p->Get("DLSSG.BackbufferFrameID", &omitted) == NVSDK_NGX_Result_Fail);
    } else {
        assert(get<unsigned long long>(p, "DLSSG.BackbufferFrameID") == (1ULL << 43));
    }
    ++calls[2];
    return calls[5] == 2 ? bad : ok;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_ReleaseFeature(void* handle) {
    assert(handle);
    ++calls[3];
    return ok;
}
NVSDK_NGX_Result NVSDK_NGX_VULKAN_Shutdown1(VkDevice device) {
    assert(device && calls[3] == 1);
    ++calls[4];
    return ok;
}
}
