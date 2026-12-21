#include "gfx/radeon_fg.h"

#include <cassert>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace host::gfx;

namespace {
unsigned vendor = 0x1002, barriers = 0, transitions = 0, outside_dispatches = 0;
bool dispatch = true;
VkResult create_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* image) {
    *image = reinterpret_cast<VkImage>(uintptr_t(info->extent.width));
    return info->extent.width == 111 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
VkResult bind_image(VkDevice, VkImage, VkDeviceMemory memory, VkDeviceSize offset) {
    assert(memory == VkDeviceMemory(123));
    return offset ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
void destroy_image(VkDevice, VkImage, const VkAllocationCallbacks*) {}
void props(VkPhysicalDevice, VkPhysicalDeviceProperties2* out) {
    out->properties.vendorID = vendor;
    out->properties.deviceID = 0x73a5;
    auto* id = static_cast<VkPhysicalDeviceIDProperties*>(out->pNext);
    assert(id && id->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES);
    for (unsigned i = 0; i < 16; ++i)
        id->deviceUUID[i] = uint8_t(i * 17);
}
void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags, uint32_t count,
             const VkMemoryBarrier* memory, uint32_t buffers, const VkBufferMemoryBarrier*, uint32_t images,
             const VkImageMemoryBarrier* b) {
    if (images) {
        assert(cmd == VkCommandBuffer(4) && !count && !buffers && images == 1 && b->image == VkImage(101));
        assert(src == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT && dst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        assert(b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && b->newLayout == VK_IMAGE_LAYOUT_GENERAL);
        assert(b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED && b->dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED);
        assert(b->dstAccessMask == (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT));
        assert(b->subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !b->subresourceRange.baseMipLevel &&
               !b->subresourceRange.baseArrayLayer && b->subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS &&
               b->subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS);
        ++transitions;
        return;
    }
    assert(src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT && dst == src && count == 1 && !buffers && !images);
    assert(memory->srcAccessMask & VK_ACCESS_MEMORY_WRITE_BIT);
    assert(memory->dstAccessMask & VK_ACCESS_MEMORY_READ_BIT);
    ++barriers;
}
PFN_vkVoidFunction gdpa(VkDevice, const char* name) {
    if (!strcmp(name, "vkCreateImage")) return reinterpret_cast<PFN_vkVoidFunction>(create_image);
    if (!strcmp(name, "vkBindImageMemory")) return reinterpret_cast<PFN_vkVoidFunction>(bind_image);
    if (!strcmp(name, "vkDestroyImage")) return reinterpret_cast<PFN_vkVoidFunction>(destroy_image);
    if (!strcmp(name, "vkCmdPipelineBarrier")) return reinterpret_cast<PFN_vkVoidFunction>(barrier);
    if (!strcmp(name, "vkMissingMockFunction")) return nullptr;
    return dispatch ? +[] {} : nullptr;
}
PFN_vkVoidFunction gipa(VkInstance, const char* name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(gdpa);
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2")) return reinterpret_cast<PFN_vkVoidFunction>(props);
    return gdpa(nullptr, name);
}
void write(const fs::path& path, const std::string& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << data;
    assert(out.good());
}
void mock_cache(const fs::path& cache, bool scalar) {
    const std::string module(64, 'a');
    const std::string stamp = "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7 ";
    write(cache / "setup-done.txt", stamp + (scalar ? "beb50fb50b3b821b\n" : "ea558fca1c5d5ce9\n"));
    write(cache / "modules-574839cae01c835d.txt", module + " sm_120 fake\n");
    write(cache / "kernels" / module / "fake.spv", std::string(20, 'x'));
    write(cache / "kernels" / module / "fake.meta", scalar ? "entry fake\nmma 0\n" : "entry fake\nmma 1\n");
}
} // namespace

// A cached entrypoint called on a different thread must forward to the loader,
// never borrow the synchronous recorder's command buffer or tracking set.
extern "C" PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice device, const char* name) {
    ++outside_dispatches;
    return gdpa(device, name);
}
extern "C" PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char* name) {
    ++outside_dispatches;
    return gipa(instance, name);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const fs::path root(argv[1]);
    using Runtime = RadeonFgRuntime;
    assert(Runtime::needs_scalar_mma(0x73a5) && Runtime::needs_scalar_mma(0x164e) && Runtime::needs_scalar_mma(0x1681));
    assert(Runtime::needs_scalar_mma(0xdead) && !Runtime::needs_scalar_mma(0x15bf));
    assert(!Runtime::needs_scalar_mma(0x744c) && !Runtime::needs_scalar_mma(0x7550));
    std::string why;
    auto open = [&] {
        return Runtime::open(root, L"/mock", VkInstance(1), VkPhysicalDevice(2), VkDevice(3), gipa, gdpa, why);
    };
    vendor = 0x10de;
    assert(!open() && why.find("AMD") != why.npos);
    vendor = 0x1002;
    dispatch = false;
    assert(!open() && why.find("dispatch") != why.npos);
    dispatch = true;
    assert(!open() && why.find("manifest") != why.npos);
    write(root / "nvxrt/nvxrt_layer.json", "mock");
    write(root / "nvxrt/libVkLayer_nvxrt.so", "mock");
    const auto cache = root / "cache";
    mock_cache(cache, false);
    assert(Runtime::check_install(root, 0x744c, why));
    assert(!open() && why.find("marker") != why.npos);
    const auto scalar = cache / "scalar";
    write(scalar / std::to_string(0x73a5), "");
    mock_cache(scalar, false);
    assert(!open() && why.find("scalar MMA kernel") != why.npos);
    mock_cache(scalar, true);
    assert(Runtime::check_install(root, 0x73a5, why));
    const auto meta = scalar / "kernels" / std::string(64, 'a') / "fake.meta";
    write(meta, "entry fake\nmma 1\n");
    assert(!Runtime::check_install(root, 0x73a5, why));
    fs::remove(meta);
    assert(!Runtime::check_install(root, 0x73a5, why));
    mock_cache(scalar, true);
    write(scalar / "modules-574839cae01c835d.txt", std::string(64, 'a') + " sm_120 ../fake\n");
    assert(!Runtime::check_install(root, 0x73a5, why));
    mock_cache(scalar, true);
    const auto so = root / "libnvidia-ngx-dlssg.so";
    fs::rename(so, root / "mock.so");
    write(so, "wrong digest");
    assert(!open() && why.find("SHA-256") != why.npos);
    fs::rename(root / "mock.so", so);
    auto runtime = open();
    if (!runtime) std::cerr << why << '\n';
    assert(runtime && runtime->max_generated() == 5);
    assert(!open() && why.find("already loaded") != why.npos);
    auto* mock = dlopen(so.c_str(), RTLD_NOW | RTLD_NOLOAD);
    assert(mock);
    auto* calls = reinterpret_cast<unsigned* (*)()>(dlsym(mock, "radeon_mock_calls"))();
    assert(calls[0] == 1);
    auto cmd = VkCommandBuffer(4);
    DlssFgCreateParams desc{1280, 720, VK_FORMAT_R8G8B8A8_UNORM, 640, 360, true};
    assert(!runtime->create(nullptr, desc, true, why));
    auto fg = runtime->create(cmd, desc, true, why);
    assert(fg && calls[1] == 1 && transitions == 1 && outside_dispatches == 1);
    calls[5] = 1;
    assert(!runtime->create(cmd, desc, false, why) && why.find("bad00005") != why.npos);
    calls[5] = 0;
    runtime.reset();
    assert(!calls[4]);
    DlssFgEvalParams p{};
    const auto img = [](uintptr_t id, VkFormat fmt, unsigned w, unsigned h, bool rw = false) {
        return make_dlss_image_resource(VkImage(id), VkImageView(id + 10), fmt, w, h, rw,
                                        fmt == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                    : VK_IMAGE_ASPECT_COLOR_BIT);
    };
    p.backbuffer = img(1, desc.backbuffer_format, 1440, 720);
    p.output_interpolated = img(2, desc.backbuffer_format, 1440, 720, true);
    p.motion_vectors = img(3, VK_FORMAT_R16G16_SFLOAT, 768, 384);
    p.depth = img(4, VK_FORMAT_D32_SFLOAT, 640, 360);
    p.backbuffer_subrect_w = p.output_interp_subrect_w = 1280;
    p.backbuffer_subrect_x = p.output_interp_subrect_x = 80;
    p.mv_subrect_w = 640;
    p.mv_subrect_h = 360;
    p.mv_scale_x = -640;
    p.mv_scale_y = 180;
    p.mv_jittered = true;
    p.camera_pos[2] = 42;
    p.jitter_offset_x = -.25f;
    p.prev_clip_to_clip[13] = 3.5f;
    p.multi_frame_count = 3;
    p.backbuffer_frame_id = 1ULL << 43;
    p.reset = true;
    auto invalid = p;
    invalid.multi_frame_index = 4;
    assert(!fg->record(cmd, invalid, why));
    invalid = p;
    invalid.output_interpolated.image = invalid.depth.image;
    assert(!fg->record(cmd, invalid, why));
    invalid = p;
    invalid.mv_subrect_x = UINT32_MAX;
    assert(!fg->record(cmd, invalid, why));
    invalid = p;
    invalid.motion_vectors.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    assert(!fg->record(cmd, invalid, why) && !barriers && !calls[2]);
    assert(fg->record(cmd, p, why) && barriers == 2);
    p.multi_frame_index = 2;
    p.hudless = img(5, desc.backbuffer_format, 1440, 720);
    p.manage_barriers = p.reset = false;
    assert(fg->record(cmd, p, why) && barriers == 2);
    p.multi_frame_index = 3;
    p.backbuffer_frame_id = 0;
    calls[5] = 2;
    p.manage_barriers = true;
    assert(!fg->record(cmd, p, why) && why.find("bad00005") != why.npos && barriers == 4);
    assert(!fg->record(cmd, p, why) && calls[2] == 3 && barriers == 4);
    fg.reset();
    assert(calls[3] == 1 && calls[4] == 1 && transitions == 1 && outside_dispatches == 1);
    dlclose(mock);
    assert(!dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_NOLOAD));
    std::cout
        << "Radeon DLSS-G CPU mock: device/cache guards, NVML, SDK ABI, Lite/full, MFG, errors and retirement passed\n";
}
