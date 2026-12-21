#include "diag/diag.h"
#include <SDL3/SDL.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gfx/gfx_auditor.h"
#include "gfx/screenshot_tonemap.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_internal.h"
#include "gfx/vk_submit_internal.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;
using namespace vk_present_detail;

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::FrameDumpState>::operator()(FrameDumpState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::FrameDumpState> VkDeviceContext::make_frame_dump_state() {
    return PimplPtr<FrameDumpState>(new FrameDumpState{});
}

void VkDeviceContext::destroy_present_staging() noexcept {
    if (!frame_dump_)
        return;
    if (device_) {
        if (frame_dump_->staging_map)
            vkUnmapMemory(device_, frame_dump_->staging_mem);
        if (frame_dump_->staging_buf)
            vkDestroyBuffer(device_, frame_dump_->staging_buf, nullptr);
        if (frame_dump_->staging_mem)
            gpu_memory_.card().free(frame_dump_->staging_mem);
    }
    frame_dump_->staging_map = nullptr;
    frame_dump_->staging_buf = VK_NULL_HANDLE;
    frame_dump_->staging_mem = VK_NULL_HANDLE;
    frame_dump_->staging_cap = 0;
}

bool VkDeviceContext::ensure_staging(uint64_t bytes) {
    DumpSlot s{frame_dump_->staging_buf, frame_dump_->staging_mem, frame_dump_->staging_map, frame_dump_->staging_cap};
    const bool ok = ensure_dump_slot(s, bytes);
    frame_dump_->staging_buf = s.buffer;
    frame_dump_->staging_mem = s.memory;
    frame_dump_->staging_map = s.map;
    frame_dump_->staging_cap = s.cap;
    return ok;
}

bool VkDeviceContext::ensure_dump_slot(DumpSlot& s, uint64_t bytes) {
    if (s.buffer && s.cap >= bytes)
        return true;
    if (s.map)
        vkUnmapMemory(device_, s.memory);
    if (s.buffer)
        vkDestroyBuffer(device_, s.buffer, nullptr);
    if (s.memory)
        gpu_memory_.card().free(s.memory);
    s.map = nullptr;
    s.buffer = VK_NULL_HANDLE;
    s.memory = VK_NULL_HANDLE;
    s.cap = 0;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(device_, &bci, nullptr, &s.buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, s.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX)
        ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &s.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, s.buffer, nullptr);
        s.buffer = VK_NULL_HANDLE;
        return false;
    }
    vkBindBufferMemory(device_, s.buffer, s.memory, 0);
    if (vkMapMemory(device_, s.memory, 0, bytes, 0, &s.map) != VK_SUCCESS) {
        gpu_memory_.card().free(s.memory);
        vkDestroyBuffer(device_, s.buffer, nullptr);
        s.memory = VK_NULL_HANDLE;
        s.buffer = VK_NULL_HANDLE;
        s.map = nullptr;
        return false;
    }
    s.cap = bytes;
    return true;
}

void VkDeviceContext::ensure_dump_config_locked() {
    if (frame_dump_->dump_env_loaded)
        return;
    frame_dump_->dump_env_loaded = true;
    if (!config_.display.dump_frames_dir.empty())
        frame_dump_->dump_dir = config_.display.dump_frames_dir;
    if (config_.display.dump_frames_every_set) {
        frame_dump_->dump_every = config_.display.dump_frames_every;
        frame_dump_->dump_latest_every = config_.display.dump_frames_every ? 25 : 0;
    } else if (config_.display.dump_frames_every) {
        frame_dump_->dump_every = config_.display.dump_frames_every;
        frame_dump_->dump_latest_every = 25;
    } else {
        // A directory alone only selects the destination for explicit frames and bursts.
        frame_dump_->dump_every = frame_dump_->dump_latest_every = 0;
    }
}

void VkDeviceContext::set_frame_dump_for_test(const std::string& dir, uint64_t every, uint64_t latest_every) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    frame_dump_->dump_dir = dir;
    frame_dump_->dump_every = every;
    frame_dump_->dump_latest_every = latest_every;
    frame_dump_->dump_env_loaded = true;
}

void VkDeviceContext::wait_frame_dumps_for_test() {
    wait_idle();
    std::unique_lock<std::mutex> lk(frame_dump_->dump_mutex);
    frame_dump_->dump_idle_cv.wait(lk,
                                   [&] { return frame_dump_->dump_queue.empty() && frame_dump_->dump_writing == 0; });
}

namespace {
void unpack_4bpp_pixel_rgba8(const uint8_t* p, VkFormat fmt, bool bgra_fallback, uint8_t& r, uint8_t& g, uint8_t& b,
                             uint8_t& a) noexcept {
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        uint32_t w = 0;
        std::memcpy(&w, p, 4);
        const uint8_t c0 = uint8_t((w & 0x3FFu) >> 2);
        const uint8_t c1 = uint8_t(((w >> 10) & 0x3FFu) >> 2);
        const uint8_t c2 = uint8_t(((w >> 20) & 0x3FFu) >> 2);
        const uint8_t c3 = uint8_t(((w >> 30) & 0x3u) * 85u);
        if (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
            r = c2;
            g = c1;
            b = c0;
        } else {
            r = c0;
            g = c1;
            b = c2;
        }
        a = c3;
        return;
    }
    const bool bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB) ||
                      (fmt == VK_FORMAT_UNDEFINED && bgra_fallback);
    r = p[bgra ? 2 : 0];
    g = p[1];
    b = p[bgra ? 0 : 2];
    a = p[3];
}
} // namespace

namespace vk_present_detail {

PresentedImageReadback unpack_readback(const uint8_t* px, uint32_t w, uint32_t h, VkFormat fmt) {
    PresentedImageReadback out;
    out.width = w;
    out.height = h;
    out.rgba8.resize(size_t(w) * h * 4);
    const bool bgra = fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB;
    for (size_t i = 0; i < out.rgba8.size(); i += 4)
        unpack_4bpp_pixel_rgba8(px + i, fmt, bgra, out.rgba8[i + 0], out.rgba8[i + 1], out.rgba8[i + 2],
                                out.rgba8[i + 3]);
    return out;
}

void write_ppm_rgb_from_pixels(const std::string& path, uint32_t tw, uint32_t th, const uint8_t* px, bool bgra,
                               VkFormat fmt) {
    const std::string tmp = path + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        std::fprintf(f, "P6\n%u %u\n255\n", tw, th);
        std::vector<uint8_t> rgb(size_t(tw) * th * 3);
        const size_t n = size_t(tw) * th;
        for (size_t p = 0; p < n; ++p) {
            uint8_t r = 0, g = 0, b = 0, a = 0;
            unpack_4bpp_pixel_rgba8(px + p * 4, fmt, bgra, r, g, b, a);
            rgb[p * 3 + 0] = r;
            rgb[p * 3 + 1] = g;
            rgb[p * 3 + 2] = b;
        }
        std::fwrite(rgb.data(), 1, rgb.size(), f);
        std::fclose(f);
        std::rename(tmp.c_str(), path.c_str());
    }
}

bool write_png_rgba_from_pixels(const std::string& path, uint32_t tw, uint32_t th, const uint8_t* px, bool bgra,
                                VkFormat fmt, float pq_paper_white_nits) {
    if (!px || !tw || !th || path.empty())
        return false;
    std::vector<uint8_t> rgba(size_t(tw) * th * 4);
    const size_t n = size_t(tw) * th;
    // An HDR10 picture (PQ, Rec.2020) is tone mapped to sRGB (screenshot_tonemap.h); its 10-bit codes truncated to
    // 8 bits would look washed out.
    const bool pq = pq_paper_white_nits > 0.0f &&
                    (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    for (size_t p = 0; p < n; ++p) {
        uint8_t r = 0, g = 0, b = 0, a = 255;
        if (pq) {
            uint32_t w = 0;
            std::memcpy(&w, px + p * 4, 4);
            const uint32_t c0 = w & 0x3FFu, c1 = (w >> 10) & 0x3FFu, c2 = (w >> 20) & 0x3FFu;
            if (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32)
                screenshot_tonemap::pq10_to_srgb8(c2, c1, c0, pq_paper_white_nits, r, g, b);
            else
                screenshot_tonemap::pq10_to_srgb8(c0, c1, c2, pq_paper_white_nits, r, g, b);
        } else {
            unpack_4bpp_pixel_rgba8(px + p * 4, fmt, bgra, r, g, b, a);
        }
        rgba[p * 4 + 0] = r;
        rgba[p * 4 + 1] = g;
        rgba[p * 4 + 2] = b;
        rgba[p * 4 + 3] = 255; // opaque screenshot regardless of swapchain alpha
    }
    const std::string tmp = path + ".tmp";
    if (SDL_Surface* surf = SDL_CreateSurfaceFrom(int(tw), int(th), SDL_PIXELFORMAT_RGBA32, rgba.data(), int(tw * 4))) {
        const bool ok = SDL_SavePNG(surf, tmp.c_str());
        SDL_DestroySurface(surf);
        if (ok && std::rename(tmp.c_str(), path.c_str()) == 0) {
            char quoted[512];
            DIAG(gpu_present_info, "what=screenshot path=%s width=%u height=%u hdr10=%d",
                 diag::quote(quoted, sizeof quoted, path.c_str()), tw, th, pq ? 1 : 0);
            return true;
        }
        std::remove(tmp.c_str());
    }
    return false;
}

} // namespace vk_present_detail

void VkDeviceContext::request_screenshot(std::string png_path) {
    if (png_path.empty())
        return;
    std::lock_guard<std::mutex> lk(frame_dump_->screenshot_mutex);
    frame_dump_->pending_screenshot_path = std::move(png_path);
}

int32_t VkDeviceContext::take_screenshot(std::string png_path, uint32_t timeout_ms) {
    if (png_path.empty())
        return -1;
    FrameDumpState& fd = *frame_dump_;
    std::unique_lock<std::mutex> lk(fd.screenshot_mutex);
    fd.screenshot_results.erase(png_path);
    fd.screenshot_waiting.insert(png_path);
    fd.pending_screenshot_path = png_path;
    const bool ended = fd.screenshot_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                                 [&] { return fd.screenshot_results.count(png_path) != 0; });
    fd.screenshot_waiting.erase(png_path);
    if (!ended) {
        // No frame took it in time (paused or minimised window): a later frame must not write it after the answer.
        if (fd.pending_screenshot_path == png_path)
            fd.pending_screenshot_path.clear();
        return 1;
    }
    const int32_t r = fd.screenshot_results[png_path];
    fd.screenshot_results.erase(png_path);
    return r;
}

void VkDeviceContext::finish_screenshot(const std::string& png_path, bool written) {
    if (png_path.empty())
        return;
    {
        std::lock_guard<std::mutex> lk(frame_dump_->screenshot_mutex);
        if (!frame_dump_->screenshot_waiting.count(png_path))
            return; // F12, or a waiter that gave up
        frame_dump_->screenshot_results[png_path] = written ? 0 : -2;
    }
    frame_dump_->screenshot_cv.notify_all();
}

void VkDeviceContext::enqueue_async_dump(DumpJob&& job) {
    DumpSlot& slot = job.from_health_ring ? frame_dump_->health_ring[job.slot] : frame_dump_->dump_ring[job.slot];
    if (device_lost_.load(std::memory_order_acquire) || os::process_id() != worker_pid_) {
        slot.in_use.store(false, std::memory_order_release);
        return;
    }
    std::lock_guard<std::mutex> lk(frame_dump_->dump_mutex);
    if (frame_dump_->stop_dump_writer) {
        slot.in_use.store(false, std::memory_order_release);
        return;
    }
    if (!frame_dump_->dump_writer_thread.joinable())
        frame_dump_->dump_writer_thread = std::thread([this] { dump_writer_loop(); });
    frame_dump_->dump_queue.push_back(std::move(job));
    frame_dump_->dump_cv.notify_one();
}

void VkDeviceContext::dump_writer_loop() {
    for (;;) {
        DumpJob job;
        {
            std::unique_lock<std::mutex> lk(frame_dump_->dump_mutex);
            frame_dump_->dump_cv.wait(
                lk, [&] { return frame_dump_->stop_dump_writer || !frame_dump_->dump_queue.empty(); });
            if (frame_dump_->dump_queue.empty())
                return;
            job = std::move(frame_dump_->dump_queue.front());
            frame_dump_->dump_queue.pop_front();
            ++frame_dump_->dump_writing;
        }
        DumpSlot& slot = job.from_health_ring ? frame_dump_->health_ring[job.slot] : frame_dump_->dump_ring[job.slot];
        const auto* px = static_cast<const uint8_t*>(slot.map);
        if (px && job.check_health && __builtin_expect(GfxAuditor::frame_health_enabled(), 0)) {
            const VkFormat hfmt = job.health_format != VK_FORMAT_UNDEFINED
                                      ? job.health_format
                                      : (job.bgra ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM);
            const uint32_t bpp = frame_health_format_bpp(hfmt);
            if (bpp)
                GfxAuditor::instance().check_frame_health(job.frame + 1, hfmt, job.width, job.height, px,
                                                          size_t(job.width) * job.height * bpp);
        }
        if (!job.from_health_ring && !job.png_path.empty()) {
            finish_screenshot(job.png_path, px && write_png_rgba_from_pixels(job.png_path, job.width, job.height, px,
                                                                             job.bgra, job.health_format,
                                                                             job.pq_paper_white_nits));
        }
        if (px && !job.from_health_ring && !job.dir.empty()) {
            if (job.dump_numbered) {
                char name[64];
                if (job.fg_index > 0) {
                    std::snprintf(name, sizeof name, "/frame_%05llu_fg%u.ppm",
                                  static_cast<unsigned long long>(job.frame), job.fg_index);
                } else {
                    std::snprintf(name, sizeof name, "/frame_%05llu.ppm", static_cast<unsigned long long>(job.frame));
                }
                write_ppm_rgb_from_pixels(job.dir + name, job.width, job.height, px, job.bgra, job.health_format);
            }
            if (job.dump_latest && job.fg_index == 0)
                write_ppm_rgb_from_pixels(job.dir + "/frame_latest.ppm", job.width, job.height, px, job.bgra,
                                          job.health_format);
        }
        slot.in_use.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(frame_dump_->dump_mutex);
            --frame_dump_->dump_writing;
            if (frame_dump_->dump_queue.empty() && frame_dump_->dump_writing == 0)
                frame_dump_->dump_idle_cv.notify_all();
        }
    }
}

void VkDeviceContext::shutdown_dump_writer() {
    if (frame_dump_->dump_writer_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(frame_dump_->dump_mutex);
            frame_dump_->stop_dump_writer = true;
        }
        frame_dump_->dump_cv.notify_all();
        frame_dump_->dump_writer_thread.join();
    }
    GfxAuditor::instance().report_summary_once();
    auto free_slot = [&](DumpSlot& s) {
        if (s.map)
            vkUnmapMemory(device_, s.memory);
        if (s.buffer)
            vkDestroyBuffer(device_, s.buffer, nullptr);
        if (s.memory)
            gpu_memory_.card().free(s.memory);
        s.map = nullptr;
        s.buffer = VK_NULL_HANDLE;
        s.memory = VK_NULL_HANDLE;
        s.cap = 0;
        s.in_use.store(false, std::memory_order_relaxed);
    };
    free_slot(frame_dump_->anr_ui);
    for (DumpSlot& s : frame_dump_->dump_ring)
        free_slot(s);
    for (DumpSlot& s : frame_dump_->health_ring)
        free_slot(s);
}

bool VkDeviceContext::readback_offscreen_for_test(PresentedImageReadback& out) {
    out = {};
    if (surface_ != VK_NULL_HANDLE || present_->offscreen_image == VK_NULL_HANDLE ||
        present_->target_extent.width == 0 || present_->target_extent.height == 0) {
        return false;
    }
    wait_idle();
    const uint32_t w = present_->target_extent.width;
    const uint32_t h = present_->target_extent.height;
    const uint64_t bytes = uint64_t(w) * h * 4;
    if (!ensure_staging(bytes))
        return false;
    const bool ok = run_now([&](VkCommandBuffer cmd) {
        cmd_image_barrier(cmd, layout_barrier(present_->offscreen_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, present_->offscreen_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               frame_dump_->staging_buf, 1, &reg);
        cmd_image_barrier(cmd, layout_barrier(present_->offscreen_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0));
    });
    if (!ok)
        return false;
    out = unpack_readback(static_cast<const uint8_t*>(frame_dump_->staging_map), w, h, present_->swapchain_format);
    return true;
}

PresentedImageReadback VkDeviceContext::last_readback() const {
    std::lock_guard<std::mutex> lock(present_->readback_mutex);
    return present_->last_readback;
}

std::vector<PresentedImageReadback> VkDeviceContext::last_fg_readbacks() const {
    std::lock_guard<std::mutex> lock(present_->readback_mutex);
    return dlss_->last_fg_readbacks;
}

} // namespace host::gfx
