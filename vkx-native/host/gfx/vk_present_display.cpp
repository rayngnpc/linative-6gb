#include "diag/diag.h"
#include <SDL3/SDL_video.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <string>
#include <utility>

#include "gfx/d3d12_xs.h"
#include "gfx/gfx_auditor.h"
#include "gfx/present_diag.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_internal.h"
#include "gfx/vk_submit_internal.h"
#include "os/thread.h"
#include "threads/guest_thread.h"

namespace host::gfx {

using namespace vk_submit_detail;
using namespace vk_present_detail;

bool surface_extent_is_zero(const VkSurfaceCapabilitiesKHR& caps) noexcept;

void VkDeviceContext::drain_hidden_releases(bool wait_all) {
    if (present_->pending_hidden_releases.empty() || device_lost_.load(std::memory_order_acquire))
        return;
    uint64_t done = 0;
    if (wait_all) {
        wait_present_timeline(present_->pending_hidden_releases.back().first);
        done = UINT64_MAX;
    } else if (!present_timeline_ || vkGetSemaphoreCounterValue(device_, present_timeline_, &done) != VK_SUCCESS) {
        return;
    }
    while (!present_->pending_hidden_releases.empty() && present_->pending_hidden_releases.front().first <= done) {
        const uint32_t idx = present_->pending_hidden_releases.front().second;
        present_->pending_hidden_releases.pop_front();
        if (present_->swapchain != VK_NULL_HANDLE && !device_lost_.load(std::memory_order_acquire))
            (void)present_->swapchain_maint.release_image(present_->swapchain, idx);
    }
}

bool VkDeviceContext::ensure_picture_sampler() noexcept {
    auto& pic = present_->picture;
    if (pic.map)
        return true;
    if (pic.unavailable || !device_)
        return false;
    pic.unavailable = true; // until it is made: one attempt per run
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = VkDeviceSize(kPictureSampleBytes) * PresentState::kDisplaySlots;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    gpu_memory_.card().share_between_queues(bci);
    if (vkCreateBuffer(device_, &bci, nullptr, &pic.buffer) != VK_SUCCESS) {
        pic.buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, pic.buffer, &req);
    uint32_t mt = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX)
        mt = find_memory_type(req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (mt == UINT32_MAX ||
        gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &pic.memory) != VK_SUCCESS) {
        pic.memory = VK_NULL_HANDLE;
        vkDestroyBuffer(device_, pic.buffer, nullptr);
        pic.buffer = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(device_, pic.buffer, pic.memory, 0) != VK_SUCCESS ||
        vkMapMemory(device_, pic.memory, 0, VK_WHOLE_SIZE, 0, &pic.map) != VK_SUCCESS) {
        pic.map = nullptr;
        vkDestroyBuffer(device_, pic.buffer, nullptr);
        gpu_memory_.card().free(pic.memory);
        pic.buffer = VK_NULL_HANDLE;
        pic.memory = VK_NULL_HANDLE;
        return false;
    }
    pic.unavailable = false;
    return true;
}

void VkDeviceContext::read_picture_sample(uint32_t display_slot) noexcept {
    auto& pic = present_->picture;
    auto& p = pic.pending[display_slot];
    if (!p.on)
        return;
    p.on = false;
    if (!pic.map || device_lost_.load(std::memory_order_acquire))
        return;
    const auto* texels = static_cast<const uint8_t*>(pic.map) + size_t(display_slot) * kPictureSampleBytes;
    const PictureSample s = classify_picture_sample(texels, kPictureSamples, p.format);
    if (!s.read)
        return;
    const int lit = s.lit > 0 ? 1 : 0;
    // Two sites, each limited on its own: the steady samples, and the turns between black and lit.
    DIAG(gpu_present_picture, "frame=%llu lit=%u/%u max=%.3f mean=%.3f size=%ux%u format=%d skipping=%s",
         static_cast<unsigned long long>(p.frame), s.lit, kPictureSamples, double(s.max_value), double(s.mean_value),
         p.width, p.height, int(p.format), present_skip_name(p.skipping));
    if (pic.last_lit != -1 && lit != pic.last_lit)
        DIAG(gpu_present_picture, "frame=%llu became=%s lit=%u/%u max=%.3f skipping=%s",
             static_cast<unsigned long long>(p.frame), lit ? "lit" : "black", s.lit, kPictureSamples,
             double(s.max_value), present_skip_name(p.skipping));
    pic.last_lit = lit;
}

void VkDeviceContext::drain_present_worker() {
    if (os::process_id() != worker_pid_ || !present_->worker_thread.joinable() ||
        std::this_thread::get_id() == present_->worker_thread.get_id())
        return;
    std::unique_lock<std::mutex> lock(present_->queue_mutex);
    present_->drained_cv.wait(lock, [&] {
        return (present_->queue.empty() && !present_->worker_busy) || device_lost_.load(std::memory_order_acquire);
    });
}

void VkDeviceContext::present_worker_loop() {
    diag::set_thread_name("gfx_present");
    present_->worker_tid.store(os::thread_id(), std::memory_order_release);
    uint64_t active_fg_burst_frame = UINT64_MAX;
    auto drop_superseded_item = [this](DisplayItem& item) {
        const uint32_t drop_slot = item.ring_slot;
        const bool drop_metrics = item.stamp_metrics;
        const uint32_t drop_health = item.float_health_slot;
        item.ring_slot = UINT32_MAX;
        item.stamp_metrics = false;
        item.float_health_slot = UINT32_MAX;

        if (drop_slot != UINT32_MAX || drop_metrics || drop_health != UINT32_MAX) {
            std::function<void()> release_resources = [this, drop_slot, drop_metrics, drop_health] {
                if (drop_slot != UINT32_MAX)
                    release_ring_slot(drop_slot);
                if (drop_metrics)
                    profile_.metrics.stamp_reserved.store(false, std::memory_order_release);
                if (drop_health != UINT32_MAX)
                    frame_dump_->health_ring[drop_health].in_use.store(false, std::memory_order_release);
            };
            const bool async_ok = (os::process_id() == worker_pid_ && completion_thread_.joinable());
            if (!try_defer_on_q0_retire(completion_, item.write_q0_serial, q_completed_[0], device_lost_, async_ok,
                                        release_resources)) {
                if (item.write_q0_serial > 0 && !device_lost_.load(std::memory_order_acquire) &&
                    q_completed_[0].load(std::memory_order_acquire) < item.write_q0_serial) {
                    wait_queue_serial(0, item.write_q0_serial);
                }
                release_resources();
            }
        }
        if (item.fg_reset_or_skipped)
            dlss_->pending_fg_readbacks.clear();
        if (!item.is_generated && item.payload) {
            const int32_t hr = device_lost_.load(std::memory_order_acquire) ? kDxgiErrorDeviceRemoved : kS_OK;
            item.payload->finish(hr, false, hr == kS_OK ? item.write_q0_serial : 0);
        }
    };
    for (;;) {
        DisplayItem item{};
        std::vector<DisplayItem> dropped;
        bool have_item = false;
        {
            std::unique_lock<std::mutex> lock(present_->queue_mutex);
            if (present_->queue.empty()) {
                present_->worker_busy = false;
                present_->drained_cv.notify_all();
                if (present_->stop_worker.load(std::memory_order_acquire))
                    return;
                present_->queue_cv.wait(lock, [&] {
                    return !present_->queue.empty() || present_->stop_worker.load(std::memory_order_acquire);
                });
            }
            if (!present_->queue.empty()) {
                // When uncapped (VSync Off, or Auto mode switched to non-FIFO / MAILBOX), drop superseded older queued
                // frames instead of presenting stale backlog sequentially. Preserve items requiring synchronous
                // readback, items of the latest queued frame (keeps its DLSS FG/MFG burst intact), and items finishing
                // an already-started FG burst.
                const bool uncapped_coalesce = (config_.display.vsync == VsyncMode::Off) ||
                                               (config_.display.vsync == VsyncMode::Auto &&
                                                !present_->swapchain_is_fifo.load(std::memory_order_acquire));
                if (uncapped_coalesce && present_->queue.size() > 1) {
                    const uint64_t latest_frame = present_->queue.back().frame;
                    while (present_->queue.size() > 1) {
                        const DisplayItem& front = present_->queue.front();
                        if ((config_.display.fg_pacing && front.fg_burst_size > 1) ||
                            front.sync_readback || front.frame >= latest_frame ||
                            front.frame == active_fg_burst_frame) {
                            break;
                        }
                        dropped.push_back(std::move(present_->queue.front()));
                        present_->queue.pop_front();
                    }
                }
                item = std::move(present_->queue.front());
                present_->queue.pop_front();
                present_->worker_busy = true;
                have_item = true;
            }
        }
        for (DisplayItem& old : dropped)
            drop_superseded_item(old);
        if (have_item) {
            active_fg_burst_frame = item.is_generated ? item.frame : UINT64_MAX;
            display_present_on_worker(item);
        }
    }
}

void VkDeviceContext::display_present_on_worker(DisplayItem& item) {
    struct ReleaseItemSlotGuard {
        VkDeviceContext* ctx;
        DisplayItem* it;
        ~ReleaseItemSlotGuard() {
            if (it->ring_slot != UINT32_MAX) {
                // Ensure q0 has finished writing ring_slot (and reading slot-keyed HUD/overlay staging buffers) before
                // returning the slot on early error/drop exits.
                if (it->write_q0_serial > 0 && !ctx->device_lost_.load(std::memory_order_acquire))
                    ctx->wait_queue_serial(0, it->write_q0_serial);
                ctx->release_ring_slot(it->ring_slot);
                it->ring_slot = UINT32_MAX;
            }
            if (it->stamp_metrics) {
                ctx->profile_.metrics.stamp_reserved.store(false, std::memory_order_release);
                it->stamp_metrics = false;
            }
            if (it->float_health_slot != UINT32_MAX) {
                ctx->frame_dump_->health_ring[it->float_health_slot].in_use.store(false, std::memory_order_release);
                it->float_health_slot = UINT32_MAX;
            }
        }
    } slot_guard{this, &item};

    auto fail_display = [&](int32_t hr) {
        if (!item.is_generated && item.payload)
            item.payload->finish(hr, false, 0);
    };
    if (device_lost_.load(std::memory_order_acquire)) {
        fail_display(kDxgiErrorDeviceRemoved);
        return;
    }

    const bool track_stutter = stutter_log_active();
    const bool record_timing = present_capture_.active();
    const bool measure_laps = track_stutter || record_timing;
    uint64_t ps_t = measure_laps ? now_monotonic_ns() : 0;
    auto ps_lap = [&]() -> uint64_t {
        if (!measure_laps)
            return 0;
        const uint64_t now = now_monotonic_ns();
        const uint64_t d = now - ps_t;
        ps_t = now;
        return d;
    };

    std::function<void()> test_after_acquire;
    VkResult test_present_result = VK_SUCCESS;
    std::function<void()> test_present_submit_hook;
    std::function<void()> test_recreate_wait_hook;
    bool test_present_metering_probe = false;
    std::function<void(const PresentMeteringProbe&)> test_present_metering_hook;
    PresentFeedback present_feedback;
    std::function<void(uint64_t)> present_unaimed_cb;
    {
        std::lock_guard<std::mutex> cl(present_->config_mutex);
        test_after_acquire = present_->test_after_acquire;
        test_present_result = present_->test_present_result;
        test_present_submit_hook = present_->test_submit_hook;
        test_recreate_wait_hook = present_->test_recreate_wait_hook;
        test_present_metering_probe = present_->test_metering_probe;
        test_present_metering_hook = present_->test_metering_hook;
        present_feedback = present_->feedback;
        present_unaimed_cb = present_->unaimed_cb;
    }

    const uint64_t cur_frame = item.frame;
    const uint64_t present_frame = cur_frame + 1;
    auto translate_shown_id = [this](uint64_t reported_id) noexcept -> uint64_t {
        for (const auto& e : present_->id_map) {
            if (e.vk_id == reported_id && e.sched_id != 0)
                return e.sched_id;
        }
        return reported_id;
    };
    auto drain_present_timing = [this, translate_shown_id](const PresentFeedback& fb, bool clear_retry,
                                                           VkResult pr_result, bool record_result) {
        if (!present_->timing.attached())
            return;
        if (record_result)
            present_->timing.on_present_result(pr_result);
        present_->timing.drain(
            [&](uint64_t id, uint64_t ns) {
                if (fb.shown)
                    fb.shown(translate_shown_id(id), ns);
            },
            [&](DisplayTiming t) {
                present_->display_refresh_ns.store(t.refresh_ns, std::memory_order_relaxed);
                if (fb.display) {
                    present_->display_known.store(true, std::memory_order_release);
                    t.surface_generation = present_->surface_generation;
                    fb.display(t);
                }
            });
        display_target_vrr_.store(present_->timing.is_vrr(), std::memory_order_release);
        if (clear_retry)
            present_->timing.clear_query_for_retry();
    };

    const uint32_t dslot_index = present_->display_cursor++ % PresentState::kDisplaySlots;
    DisplaySlot& dslot = present_->display_slots[dslot_index];
    wait_present_timeline(dslot.serial);
    read_picture_sample(dslot_index); // the slot's last submission (and its sample copy) has finished
    const uint64_t wait_slot_ns = ps_lap();

    uint64_t recreate_ns = 0;
    uint32_t index = 0;
    bool surface_minimized = false;
    VkImage target = present_->offscreen_image;
    VkImageLayout target_from = present_->offscreen_initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout target_final = VK_IMAGE_LAYOUT_GENERAL;
    if (!surface_) {
        if (swapchain_needs_recreate_.load(std::memory_order_acquire)) {
            if (test_recreate_wait_hook)
                test_recreate_wait_hook();
            wait_present_timeline(present_q_submitted_.load(std::memory_order_acquire));
            if (device_lost_.load(std::memory_order_acquire)) {
                fail_display(kDxgiErrorDeviceRemoved);
                return;
            }
            swapchain_needs_recreate_.store(false, std::memory_order_release);
        }
    } else {
        // Images acquired for a hidden (or untransferable) frame go back only through this release. Waiting for every
        // pending one before acquiring again keeps them from piling up: with releases still pending, the acquire
        // below could reach the swapchain's limit and wait for an image only this thread can release, timing out
        // after a second with the frame failed (issue #3's window test: about 20 of 70 hidden frames). Nothing
        // waits when no release is pending.
        drain_hidden_releases(/*wait_all=*/true);
        present_->swapchain_maint.reap();
        const bool surf_hdr10 = present_->surface_supports_hdr10.load(std::memory_order_acquire);
        const bool req_hdr10 = should_request_hdr10_swapchain(item.color_space, config_.display.hdr_mode, surf_hdr10);
        if (req_hdr10 != present_->swapchain_want_hdr10) {
            present_->swapchain_want_hdr10 = req_hdr10;
            if (surf_hdr10 || present_->swapchain_color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT)
                swapchain_needs_recreate_.store(true, std::memory_order_release);
        }
        if (present_->timing_ok && present_->display_known.load(std::memory_order_acquire) &&
            present_feedback.queue_frames && present_feedback.queue_frames() != present_->fifo) {
            present_->fifo = !present_->fifo;
            if (config_.display.vsync == VsyncMode::Auto) {
                const VkPresentModeKHR desired_pm = select_swapchain_present_mode(
                    present_->swapchain_supported_modes, present_->timing_ok && present_->fifo, config_.display.vsync,
                    present_->fifo_latest_ready_ok);
                if (!present_->swapchain_maint.request_present_mode(desired_pm)) {
                    swapchain_needs_recreate_.store(true, std::memory_order_release);
                }
            }
        }
        for (int attempt = 0;; ++attempt) {
            if (swapchain_needs_recreate_.load(std::memory_order_acquire) || !present_->swapchain) {
                // On Win32, minimizing a window reports 0x0 surface capabilities; defer swapchain recreation until the
                // window is restored instead of failing vkCreateSwapchainKHR with a device-lost error.
                VkSurfaceCapabilitiesKHR caps{};
                if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_, surface_, &caps) == VK_SUCCESS &&
                    surface_extent_is_zero(caps)) {
                    swapchain_needs_recreate_.store(true, std::memory_order_release);
                    surface_minimized = true;
                    break;
                }
                // Drain ONLY prior present_vk_queue_ submissions and hidden-window releases before replacing the
                // swapchain — q0 and gfx_submit keep rendering into the host output ring uninterrupted.
                const uint64_t start = track_stutter ? now_monotonic_ns() : 0;
                if (test_recreate_wait_hook)
                    test_recreate_wait_hook();
                wait_present_timeline(present_q_submitted_.load(std::memory_order_acquire));
                drain_hidden_releases(/*wait_all=*/true);
                if (device_lost_.load(std::memory_order_acquire)) {
                    fail_display(kDxgiErrorDeviceRemoved);
                    return;
                }
                swapchain_needs_recreate_.store(false, std::memory_order_release);
                if (!create_swapchain(present_->target_extent.width, present_->target_extent.height)) {
                    VkSurfaceCapabilitiesKHR post_caps{};
                    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys_, surface_, &post_caps) == VK_SUCCESS &&
                        surface_extent_is_zero(post_caps)) {
                        swapchain_needs_recreate_.store(true, std::memory_order_release);
                        surface_minimized = true;
                        break;
                    }
                    fail_display(kDxgiErrorDeviceRemoved);
                    return;
                }
                if (track_stutter)
                    recreate_ns += now_monotonic_ns() - start;
            }
            VkResult ar;
            {
                const GuestThread::CallScope in_call("vkAcquireNextImageKHR");
                const diag::SlowSpan span("vkAcquireNextImageKHR (waiting for a free swapchain image)", 0,
                                          diag::tl::Bucket::present);
                ar = vkAcquireNextImageKHR(device_, present_->swapchain, 1'000'000'000ull, dslot.acquire,
                                           VK_NULL_HANDLE, &index);
            }
            if (ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR) {
                if (ar == VK_SUBOPTIMAL_KHR)
                    swapchain_needs_recreate_.store(true, std::memory_order_release);
                break;
            }
            if (ar == VK_ERROR_OUT_OF_DATE_KHR && attempt == 0) {
                swapchain_needs_recreate_.store(true, std::memory_order_release);
                continue;
            }
            if (ar == VK_ERROR_DEVICE_LOST)
                stop_device_lost("vkAcquireNextImageKHR");
            DIAG(gpu_vk_error, "operation=vkAcquireNextImageKHR code=%d", int(ar));
            fail_display(kE_FAIL);
            return;
        }
        if (!surface_minimized) {
            present_->swapchain_maint.wait_image_semaphore_ready(index);
            target = present_->swapchain_images[index];
            target_from = VK_IMAGE_LAYOUT_UNDEFINED;
            target_final = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        }
    }
    const uint64_t acquire_ns = ps_lap();

    PresentSchedule schedule{};
    if (!item.is_generated) {
        if (item.payload && item.payload->on_accepted)
            item.payload->on_accepted(present_frame);
        if (test_after_acquire)
            test_after_acquire();
        if (item.payload && item.payload->accept)
            schedule = item.payload->accept();
    }
    const uint64_t accept_ns = ps_lap();

    if (device_lost_.load(std::memory_order_acquire)) {
        fail_display(kDxgiErrorDeviceRemoved);
        return;
    }

    // gpu.present_skipped: one line where a run of frames that never reach the display starts, one where it ends.
    auto note_skip = [&](PresentSkip why) {
        if (item.is_generated)
            return;
        const PresentSkipLog::Change c = present_->skip_log.note(why);
        if (c.ended)
            DIAG(gpu_present_skipped, "state=end reason=%s skipped=%llu frame=%llu",
                 present_skip_name(c.ended_reason), static_cast<unsigned long long>(c.ended_count),
                 static_cast<unsigned long long>(present_frame));
        if (c.started) {
            const uint64_t wf = window_state_.window ? uint64_t(SDL_GetWindowFlags(window_state_.window)) : 0;
            DIAG(gpu_present_skipped, "state=start reason=%s frame=%llu flags=%s swapchain=%ux%u",
                 present_skip_name(c.reason), static_cast<unsigned long long>(present_frame),
                 window_flag_names(wf).c_str(), present_->swapchain_extent.width,
                 present_->swapchain_extent.height);
        }
    };

    if (surface_minimized) {
        present_->fg_clock = {};
        note_skip(PresentSkip::zero_surface);
        dlss_->fg_metering_active = false;
        if (item.write_q0_serial > 0 && !device_lost_.load(std::memory_order_acquire))
            wait_queue_serial(0, item.write_q0_serial);
        release_ring_slot(item.ring_slot);
        item.ring_slot = UINT32_MAX;
        if (item.is_generated)
            return;
        {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            ++stats_.presents;
            if (item.fg_have_frame)
                ++stats_.fg_real_frames;
        }
        drain_present_timing(present_feedback, /*clear_retry=*/false, VK_SUCCESS, /*record_result=*/false);
        finish_present_metrics(/*frame_shown=*/false, item.stamp_metrics, item.write_q0_serial, present_frame);
        item.stamp_metrics = false;
        if (item.payload)
            item.payload->finish(kS_OK, false, 0);
        return;
    }

    const uint32_t tw = present_->target_extent.width, th = present_->target_extent.height;
    if (surface_ && !item.is_generated) {
        check_hdr_pq_to_sdr_mismatch(item.color_space, present_->swapchain_color_space,
                                     window_state_.hdr_pq_to_sdr_active);
        check_native_display_extent_mismatch(native_display_extent(), {tw, th},
                                             window_state_.native_display_mismatch_reported);
    }

    const PresentRingSlot& ring = present_->ring[item.ring_slot];
    const bool exact_copy = (ring.width == tw && ring.height == th && ring.format == present_->swapchain_format);
    const bool can_blit = !exact_copy && present_family_has_graphics_;
    const bool colorspace_mismatch =
        surface_ != VK_NULL_HANDLE && ((item.ring_color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT) !=
                                       (present_->swapchain_color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT));
    const bool cannot_transfer = surface_ != VK_NULL_HANDLE && ((!exact_copy && !can_blit) || colorspace_mismatch);
    const bool hidden_release = surface_ != VK_NULL_HANDLE && window_state_.window != nullptr &&
                                window_hidden_.load(std::memory_order_acquire) &&
                                present_->swapchain_maint.can_release_images();
    const bool release_instead_of_present =
        hidden_release || (cannot_transfer && present_->swapchain_maint.can_release_images());
    const bool skip_present_untransferable = cannot_transfer && !release_instead_of_present;
    if (cannot_transfer) {
        DIAG(gpu_frame_dropped, "operation=present_mismatch ring_fmt=%d sc_fmt=%d ring_cs=%d sc_cs=%d",
             int(ring.format), int(present_->swapchain_format), int(item.ring_color_space),
             int(present_->swapchain_color_space));
        if (skip_present_untransferable)
            swapchain_needs_recreate_.store(true, std::memory_order_release);
    }
    const bool skip_present = release_instead_of_present || skip_present_untransferable;
    if (skip_present)
        dlss_->fg_metering_active = false;
    if (surface_ != VK_NULL_HANDLE)
        note_skip(hidden_release ? PresentSkip::hidden_window
                  : skip_present ? PresentSkip::untransferable
                                 : PresentSkip::none);

    vkResetCommandBuffer(dslot.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(dslot.cmd, &bi);
    // gpu.present_picture: a sparse copy of the composed picture (the ring image is in TRANSFER_SRC_OPTIMAL, as for
    // the copy to the swapchain below), read when this display slot comes round again.
    if (!item.is_generated && picture_sample_due(++present_->picture.accepted) && ensure_picture_sampler()) {
        VkBufferImageCopy regions[kPictureSamples];
        const uint32_t n = picture_sample_regions(ring.width, ring.height, ring.format,
                                                  VkDeviceSize(dslot_index) * kPictureSampleBytes, regions);
        if (n) {
            vkCmdCopyImageToBuffer(dslot.cmd, ring.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   present_->picture.buffer, n, regions);
            cmd_copy_to_host_barrier(dslot.cmd);
            present_->picture.pending[dslot_index] = {true, present_frame, ring.format, ring.width, ring.height,
                                                      present_->skip_log.current()};
        }
    }
    if (!skip_present && (exact_copy || can_blit)) {
        const VkPipelineStageFlags2 dst_stage = can_blit ? VK_PIPELINE_STAGE_2_BLIT_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
        cmd_image_barrier(dslot.cmd,
                          layout_barrier(target, VK_IMAGE_ASPECT_COLOR_BIT, target_from,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                                         dst_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT));

        if (exact_copy) {
            VkImageCopy2 copy{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.extent = {tw, th, 1};
            VkCopyImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
            ci.srcImage = ring.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ci.dstImage = target;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ci.regionCount = 1;
            ci.pRegions = &copy;
            vkCmdCopyImage2(dslot.cmd, &ci);
        } else {
            VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[0] = {0, 0, 0};
            blit.srcOffsets[1] = {int32_t(ring.width), int32_t(ring.height), 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {int32_t(tw), int32_t(th), 1};
            VkBlitImageInfo2 bl{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
            bl.srcImage = ring.image;
            bl.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bl.dstImage = target;
            bl.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bl.regionCount = 1;
            bl.pRegions = &blit;
            bl.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(dslot.cmd, &bl);
        }

        cmd_image_barrier(dslot.cmd,
                          layout_barrier(target, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         target_final, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0));
    }
    vkEndCommandBuffer(dslot.cmd);

    // Cross-thread submission rule (VUID-vkQueuePresentKHR-pWaitSemaphores-03268): wait until `submitter_` has
    // actually submitted `item.write_q0_serial` on `queues_[0]` before submitting work on `present_vk_queue_` that
    // waits on `timelines_[0] >= item.write_q0_serial` or calling `vkQueuePresentKHR`. `publish_device_lost()` sets
    // `kDirectLost` in `q_vk_submitted_[0]` so `atomic::wait` wakes cleanly on device loss.
    if (item.write_q0_serial > 0) {
        for (uint64_t sub = q_vk_submitted_[0].load(std::memory_order_acquire);
             (sub & kDirectLost) == 0 && sub < item.write_q0_serial;
             sub = q_vk_submitted_[0].load(std::memory_order_acquire)) {
            q_vk_submitted_[0].wait(sub, std::memory_order_acquire);
        }
        if (device_lost_.load(std::memory_order_acquire) ||
            (q_vk_submitted_[0].load(std::memory_order_acquire) & kDirectLost) != 0) {
            fail_display(kDxgiErrorDeviceRemoved);
            return;
        }
    }

    // Submit DIRECTLY on present_vk_queue_ (never vk_submitter, never queues_[0]).
    const uint64_t copy_serial = present_q_submitted_.fetch_add(1, std::memory_order_acq_rel) + 1;
    VkSemaphoreSubmitInfo waits[2]{};
    uint32_t wait_count = 0;
    if (item.write_q0_serial > 0) {
        waits[wait_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0], item.write_q0_serial,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    }
    if (surface_ != VK_NULL_HANDLE) {
        waits[wait_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, dslot.acquire, 0,
                               VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    }
    VkSemaphoreSubmitInfo signals[2]{};
    uint32_t sig_count = 0;
    signals[sig_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, present_timeline_, copy_serial,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    if (surface_ != VK_NULL_HANDLE && !skip_present) {
        signals[sig_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, present_->present_done[index], 0,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    }
    const VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, dslot.cmd, 0};
    VkSubmitInfo2 sinfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sinfo.waitSemaphoreInfoCount = wait_count;
    sinfo.pWaitSemaphoreInfos = wait_count ? waits : nullptr;
    sinfo.commandBufferInfoCount = 1;
    sinfo.pCommandBufferInfos = &cbsi;
    sinfo.signalSemaphoreInfoCount = sig_count;
    sinfo.pSignalSemaphoreInfos = signals;

    const bool ll_oob = item.is_generated;
    ++present_submit_calls_;
    const VkResult sr = vkQueueSubmit2(present_vk_queue_, 1, &sinfo, VK_NULL_HANDLE);
    if (sr == VK_ERROR_DEVICE_LOST)
        stop_device_lost("vkQueueSubmit2.present", kMaxQueues, copy_serial);
    if (sr != VK_SUCCESS) {
        DIAG(gpu_vk_error, "operation=vkQueueSubmit2.present code=%d", int(sr));
        stop_loudly("vkQueueSubmit2.present failed after acquire (present_timeline_ unsignaled)", 0);
    }
    dslot.serial = copy_serial;
    if (!surface_)
        present_->offscreen_initialized = true;

    // Build VkPresentInfoKHR / Flip Metering / PresentTiming chain and call vkQueuePresentKHR on present_vk_queue_.
    SwapchainMaintenance::PresentAttach maint{};
    VkPresentIdKHR present_id_khr{VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
    VkSetPresentConfigNV present_config{VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV};
    bool has_present_config = false;
    bool chained_timing = false;
    uint64_t present_id_val = 0;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    VkSwapchainKHR sc_handle = present_->swapchain;
    VkSemaphore wait_sem = VK_NULL_HANDLE;

    if ((surface_ != VK_NULL_HANDLE || test_present_metering_probe) && !skip_present) {
        const void* pi_next = surface_ ? present_->swapchain_maint.begin_present(maint, nullptr) : nullptr;
        const bool metering_usable = (surface_ ? present_metering_ext_ : test_present_metering_probe) &&
                                     !present_metering_disabled_.load(std::memory_order_acquire);
        auto invoke_metering_probe = [&](bool is_gen, uint32_t gen_idx, uint64_t tgt_ns) {
            if (!test_present_metering_hook)
                return;
            PresentMeteringProbe probe{is_gen,
                                       gen_idx,
                                       has_present_config,
                                       has_present_config ? present_config.numFramesPerBatch : 0u,
                                       tgt_ns,
                                       has_present_config ? &present_config.presentConfigFeedback : nullptr};
            test_present_metering_hook(probe);
        };
        if (item.is_generated) {
            if (item.fg_gen_index == 1) {
                present_->fg_burst_metered = false;
                if (metering_usable && item.fg_burst_size > 1u) {
                    const uint32_t batch = std::min(8u, item.fg_burst_size);
                    present_config.pNext = pi_next;
                    present_config.numFramesPerBatch = batch;
                    present_config.presentConfigFeedback = 0;
                    pi_next = &present_config;
                    has_present_config = true;
                    present_->fg_burst_metered = dlss_->fg_metering_active = true;
                    if (!dlss_->fg_metering_logged) {
                        dlss_->fg_metering_logged = true;
                        DIAG(gpu_present_info, "what=flip_metering batch=%u", batch);
                    }
                }
            }
            invoke_metering_probe(true, item.fg_gen_index, 0);
            if (has_present_config && present_config.presentConfigFeedback != 0u)
                present_->fg_burst_metered = dlss_->fg_metering_active = false;
        } else {
            const uint64_t vk_present_id = (item.ll_present_id != 0) ? item.ll_present_id : schedule.id;
            if (item.ll_present_id != 0 && schedule.id != 0)
                present_->id_map[present_->id_map_cursor++ & 31u] = {item.ll_present_id, schedule.id};
            const bool completing_fg_burst =
                present_->fg_burst_metered && !present_metering_disabled_.load(std::memory_order_acquire);
            if (metering_usable && dlss_->fg_metering_active && !present_->fg_burst_metered) {
                present_config.pNext = pi_next;
                present_config.numFramesPerBatch = 1u;
                present_config.presentConfigFeedback = 0;
                pi_next = &present_config;
                has_present_config = true;
                dlss_->fg_metering_active = false;
            }
            present_->fg_burst_metered = false;
            const bool suppress_target = completing_fg_burst || config_.display.vsync == VsyncMode::Off;
            const uint64_t target_ns = suppress_target ? 0ull : schedule.not_before_ns;
            if (suppress_target && schedule.id != 0 && present_unaimed_cb)
                present_unaimed_cb(schedule.id);
            invoke_metering_probe(false, 0, target_ns);
            if (surface_ != VK_NULL_HANDLE) {
                if (present_->timing.attached() && vk_present_id != 0) {
                    if (maint.mode_switch)
                        present_->timing.set_present_mode(maint.mode);
                    pi_next = present_->timing.chain(vk_present_id, target_ns, pi_next);
                    chained_timing = true;
                }
                if (!chained_timing && low_latency_.enabled() && low_latency_.present_id_khr_enabled() &&
                    item.ll_present_id != 0) {
                    present_id_val = item.ll_present_id;
                    present_id_khr.pNext = pi_next;
                    present_id_khr.swapchainCount = 1;
                    present_id_khr.pPresentIds = &present_id_val;
                    pi_next = &present_id_khr;
                }
            }
        }
        if (surface_ != VK_NULL_HANDLE) {
            wait_sem = present_->present_done[index];
            pi.pNext = pi_next;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &wait_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &sc_handle;
            pi.pImageIndices = &index;
        }
    }

    // The WSI semaphore already orders the copy before scanout. At a known
    // cadence, pace from production, without a second CPU wait for that copy.
    // Uncapped bursts retain the first-ready-copy anchor.
    if (config_.display.fg_pacing) {
        if (pi.swapchainCount && item.fg_burst_size > 1 && !present_metering_ext_) {
            uint64_t period = 0;
            if (item.fg_gen_index == 1) {
                if (auto* pacing = active_pacing()) period = pacing->interval_ns();
                if (!period) wait_present_timeline(copy_serial);
            }
            const uint64_t delay = present_->fg_clock.delay_ns(item.frame, item.fg_gen_index, item.fg_burst_size,
                                                               item.fg_produced_ns, now_monotonic_ns(), period);
            if (delay && !present_->stop_worker.load(std::memory_order_acquire)) {
                if (!present_->fg_pacing_logged) {
                    DIAG_ALWAYS(gpu_present_info, "what=software_fg_pacing burst=%u index=%u delay_us=%llu",
                                item.fg_burst_size, item.fg_gen_index, static_cast<unsigned long long>(delay / 1000));
                    present_->fg_pacing_logged = true;
                }
                std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            }
        } else {
            present_->fg_clock = {};
        }
    }
    VkResult pr = VK_SUCCESS;
    uint64_t present_ns = 0;
    if (pi.swapchainCount) {
        const GuestThread::CallScope in_call("vkQueuePresentKHR");
        const diag::SlowSpan span("vkQueuePresentKHR (the driver queuing the frame for the display)", copy_serial,
                                  diag::tl::Bucket::present);
        if (item.ll_present_id)
            low_latency_.mark(item.ll_present_id, ll_oob ? VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV
                                                         : VK_LATENCY_MARKER_PRESENT_START_NV);
        anti_lag_.present(item.anti_lag_id);
        const uint64_t begin_present = record_timing ? now_monotonic_ns() : 0;
        pr = vkQueuePresentKHR(present_vk_queue_, &pi);
        if (chained_timing && pr == VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT) {
            drain_present_timing(present_feedback, /*clear_retry=*/true, pr, /*record_result=*/true);
            pr = vkQueuePresentKHR(present_vk_queue_, &pi);
        }
        if (record_timing)
            present_ns = now_monotonic_ns() - begin_present;
        if (chained_timing)
            present_->timing.on_present_result(pr);
        if (item.ll_present_id)
            low_latency_.mark(item.ll_present_id,
                              ll_oob ? VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV : VK_LATENCY_MARKER_PRESENT_END_NV);
    }
    if (has_present_config) {
        const uint32_t fb = present_config.presentConfigFeedback;
        if (pr == VK_SUCCESS && fb == 0u) {
            if (present_config.numFramesPerBatch > 1u)
                present_metering_batches_.fetch_add(1, std::memory_order_relaxed);
        } else if (fb != 0u && !present_metering_disabled_.exchange(true, std::memory_order_acq_rel)) {
            DIAG(gpu_present_metering_rejected, "batch=%u feedback=%#x code=%d", present_config.numFramesPerBatch, fb,
                 int(pr));
        }
    }

    if (test_present_submit_hook)
        test_present_submit_hook();
    if (surface_ != VK_NULL_HANDLE && !skip_present) {
        present_->swapchain_maint.end_present(maint, index, VK_SUCCESS, pr);
        const VkPresentModeKHR effective_pm = present_->swapchain_maint.current_present_mode();
        present_->swapchain_is_fifo.store(is_fifo_present_mode(effective_pm), std::memory_order_release);
        present_->timing.set_present_mode(effective_pm);
    }

    VkResult effective_pr = pr;
    if (!item.is_generated && test_present_result != VK_SUCCESS)
        effective_pr = test_present_result;
    if (pi.swapchainCount && !skip_present && (effective_pr == VK_SUCCESS || effective_pr == VK_SUBOPTIMAL_KHR))
        present_capture_.present(item.frame, item.width, item.height, item.is_generated,
                                 record_timing ? acquire_ns : 0, present_ns);
    if (effective_pr == VK_ERROR_DEVICE_LOST)
        stop_device_lost("vkQueuePresentKHR", kMaxQueues, copy_serial);
    if (surface_ != VK_NULL_HANDLE && (effective_pr == VK_SUBOPTIMAL_KHR || effective_pr == VK_ERROR_OUT_OF_DATE_KHR))
        swapchain_needs_recreate_.store(true, std::memory_order_release);

    if (release_instead_of_present)
        present_->pending_hidden_releases.emplace_back(copy_serial, index);

    // Hand ring slot to gfx_completion on present_timeline_.
    {
        const uint32_t retire_slot = item.ring_slot;
        item.ring_slot = UINT32_MAX; // transferred
        if (os::process_id() != worker_pid_ || !completion_thread_.joinable()) {
            wait_present_timeline(copy_serial);
            drain_hidden_releases(/*wait_all=*/false);
            release_ring_slot(retire_slot);
        } else {
            completion_.register_present_retire(device_, {copy_serial, retire_slot});
        }
    }

    const uint64_t submit_present_ns = ps_lap();

    if (item.is_generated) {
        if (effective_pr == VK_ERROR_OUT_OF_DATE_KHR) {
            DIAG(gpu_frame_dropped, "operation=generated_frame_present code=%d", int(effective_pr));
        } else if (effective_pr != VK_SUCCESS && effective_pr != VK_SUBOPTIMAL_KHR) {
            DIAG(gpu_vk_error, "operation=generated_frame_present code=%d", int(effective_pr));
        }
        if (item.sync_readback) {
            wait_queue_serial(0, item.write_q0_serial);
            if (!surface_)
                wait_present_timeline(copy_serial);
            const auto* px = static_cast<const uint8_t*>(frame_dump_->staging_map) + item.staging_offset;
            const bool bgra = item.format == VK_FORMAT_B8G8R8A8_UNORM || item.format == VK_FORMAT_B8G8R8A8_SRGB;
            if (item.dump_numbered && !item.dump_dir.empty()) {
                char name[64];
                std::snprintf(name, sizeof name, "/frame_%05llu_fg%u.ppm", static_cast<unsigned long long>(cur_frame),
                              item.fg_gen_index);
                write_ppm_rgb_from_pixels(item.dump_dir + name, item.width, item.height, px, bgra, item.format);
            }
            dlss_->pending_fg_readbacks.push_back(unpack_readback(px, item.width, item.height, item.format));
        }
        return;
    }

    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.presents;
        if (item.fg_have_frame)
            ++stats_.fg_real_frames;
    }

    int32_t result = kS_OK;
    bool frame_shown = false;
    if (surface_ != VK_NULL_HANDLE) {
        frame_shown = !skip_present && (effective_pr == VK_SUCCESS || effective_pr == VK_SUBOPTIMAL_KHR);
        drain_present_timing(present_feedback, /*clear_retry=*/false, VK_SUCCESS, /*record_result=*/false);
        if (!skip_present && effective_pr != VK_SUCCESS && effective_pr != VK_SUBOPTIMAL_KHR) {
            if (effective_pr == VK_ERROR_OUT_OF_DATE_KHR)
                DIAG(gpu_frame_dropped, "code=%d", int(effective_pr));
            else
                DIAG(gpu_vk_error, "operation=vkQueuePresentKHR code=%d", int(effective_pr));
            result = effective_pr == VK_ERROR_OUT_OF_DATE_KHR ? kS_OK : kE_FAIL;
        }
    } else {
        frame_shown = effective_pr == VK_SUCCESS || effective_pr == VK_SUBOPTIMAL_KHR;
        if (effective_pr == VK_ERROR_OUT_OF_DATE_KHR)
            DIAG(gpu_frame_dropped, "code=%d", int(effective_pr));
    }
    finish_present_metrics(frame_shown, item.stamp_metrics, item.write_q0_serial, present_frame);
    item.stamp_metrics = false;

    if (item.sync_readback) {
        wait_queue_serial(0, item.write_q0_serial);
        if (!surface_)
            wait_present_timeline(copy_serial);
        if (item.float_health_slot != UINT32_MAX) {
            if (frame_dump_->health_ring[item.float_health_slot].map) {
                GfxAuditor::instance().check_frame_health(
                    present_frame, item.float_health_format, item.float_health_w, item.float_health_h,
                    frame_dump_->health_ring[item.float_health_slot].map, size_t(item.float_health_bytes));
            }
            frame_dump_->health_ring[item.float_health_slot].in_use.store(false, std::memory_order_release);
            item.float_health_slot = UINT32_MAX;
        } else if (item.check_health) {
            GfxAuditor::instance().check_frame_health(present_frame, item.format, item.width, item.height,
                                                      static_cast<const uint8_t*>(frame_dump_->staging_map) +
                                                          item.staging_offset,
                                                      size_t(item.staging_bytes));
        }
        const auto* px = static_cast<const uint8_t*>(frame_dump_->staging_map) + item.staging_offset;
        const bool bgra = item.format == VK_FORMAT_B8G8R8A8_UNORM || item.format == VK_FORMAT_B8G8R8A8_SRGB;
        PresentedImageReadback rb = unpack_readback(px, item.width, item.height, item.format);
        if (!item.screenshot_path.empty()) {
            const float pq_white = item.ring_color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT
                                       ? std::max(display_hdr_state().paper_white_nits, 1.0f)
                                       : 0.0f;
            finish_screenshot(item.screenshot_path,
                              write_png_rgba_from_pixels(item.screenshot_path, item.width, item.height, px, bgra,
                                                         item.format, pq_white));
        }
        if ((item.dump_numbered || item.dump_latest) && !item.dump_dir.empty()) {
            if (item.dump_numbered) {
                char name[64];
                std::snprintf(name, sizeof name, "/frame_%05llu.ppm", static_cast<unsigned long long>(cur_frame));
                write_ppm_rgb_from_pixels(item.dump_dir + name, item.width, item.height, px, bgra, item.format);
            }
            if (item.dump_latest)
                write_ppm_rgb_from_pixels(item.dump_dir + "/frame_latest.ppm", item.width, item.height, px, bgra,
                                          item.format);
        }
        {
            std::lock_guard<std::mutex> rl(present_->readback_mutex);
            present_->last_readback = std::move(rb);
            if (item.fg_reset_or_skipped) {
                dlss_->pending_fg_readbacks.clear();
                dlss_->last_fg_readbacks.clear();
            } else if (!dlss_->pending_fg_readbacks.empty()) {
                dlss_->last_fg_readbacks = std::move(dlss_->pending_fg_readbacks);
                dlss_->pending_fg_readbacks.clear();
            }
        }
    } else if (item.fg_reset_or_skipped) {
        dlss_->pending_fg_readbacks.clear();
    }

    const uint64_t readback_ns = ps_lap();
    if (__builtin_expect(track_stutter, 0)) {
        const uint64_t total_ns = wait_slot_ns + acquire_ns + accept_ns + submit_present_ns + readback_ns;
        if (__builtin_expect(total_ns >= profile_.stutter_threshold_ns.load(std::memory_order_relaxed), 0)) {
            char detail[320];
            std::snprintf(detail, sizeof detail,
                          "wait_slot=%llu acquire=%llu accept=%llu submit_present=%llu readback=%llu sync_rb=%u "
                          "recreate=%llu",
                          static_cast<unsigned long long>(wait_slot_ns / 1000),
                          static_cast<unsigned long long>(acquire_ns / 1000),
                          static_cast<unsigned long long>(accept_ns / 1000),
                          static_cast<unsigned long long>(submit_present_ns / 1000),
                          static_cast<unsigned long long>(readback_ns / 1000), unsigned(item.sync_readback),
                          static_cast<unsigned long long>(recreate_ns / 1000));
            log_stutter_event("PRESENT", total_ns, detail);
        }
    }

    if (item.payload)
        item.payload->finish(result, frame_shown, (result == kS_OK && frame_shown) ? item.write_q0_serial : 0);
}

} // namespace host::gfx
