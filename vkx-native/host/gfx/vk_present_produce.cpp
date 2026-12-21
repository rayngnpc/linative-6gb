#include "gfx/radeon_fg.h"
#include "diag/diag.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

#include "gfx/anr_ui_probe.h"
#include "gfx/gfx_auditor.h"
#include "gfx/vk_backend.h"
#include "gfx/motion_fg.h"
#include "gfx/amd_fg.h"
#include "gfx/xe_fg.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_internal.h"
#include "gfx/vk_submit_internal.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;
using namespace vk_present_detail;

void dlss_fg_note_present_subrect(const VkDeviceContext* owner, uint32_t w, uint32_t h) noexcept;

void VkDeviceContext::produce_present_on_submit_worker(const std::shared_ptr<vk_detail::PresentPayload>& payload) {
    if (!payload)
        return;
    auto release_produce_state = [&]() {
        if (!payload->reserved_slots.empty()) {
            release_ring_slots(payload->reserved_slots);
            payload->reserved_slots.clear();
        }
        if (payload->source_ref) {
            payload->source_ref->release();
            payload->source_ref = nullptr;
        }
        if (payload->interface_ref) {
            payload->interface_ref->release();
            payload->interface_ref = nullptr;
        }
    };
    auto fail_produce = [&](int32_t hr) {
        release_produce_state();
        payload->finish(hr, false, 0);
    };

    if (device_lost_.load(std::memory_order_acquire)) {
        fail_produce(kDxgiErrorDeviceRemoved);
        return;
    }

    const PresentRequest& req = payload->req;
    Image* src = req.source;
    if (__builtin_expect(checking_mode(), 0)) {
        // Frame generation presents later than the title's frame ends; another pooled target may have taken the
        // bytes by then, which no title pass's read shows.
        check_present_pool_read(src, "PresentX picture");
        check_present_pool_read(payload->interface_ref, "PresentX interface plane");
    }
    const uint64_t cur_frame = payload->frame;
    const uint64_t present_frame = cur_frame + 1;
    const uint64_t busy_base = payload->busy_base;
    const bool sync_readback = payload->sync_readback;

    // Claim the Reflex present ID right at frame N's FIFO position on gfx_submit (strictly after frame N's render
    // batches and strictly before frame N+1's render batches).
    const uint64_t ll_present_id = surface_ ? low_latency_.begin_present_frame() : 0ull;

    std::string dump_dir;
    uint64_t dump_every = 100;
    uint64_t dump_latest_every = 25;
    bool test_fg_abort_before_g1 = false;
    PresentOverlay present_overlay;
    PresentHudSource present_hud;
    {
        std::lock_guard<std::mutex> cl(present_->config_mutex);
        ensure_dump_config_locked();
        dump_dir = frame_dump_->dump_dir;
        dump_every = frame_dump_->dump_every;
        dump_latest_every = frame_dump_->dump_latest_every;
        test_fg_abort_before_g1 = present_->test_fg_abort_before_g1;
        present_overlay = present_->overlay;
        present_hud = present_->hud;
    }

    const uint32_t tw = display_target_w_.load(std::memory_order_acquire);
    const uint32_t th = display_target_h_.load(std::memory_order_acquire);
    const VkFormat ring_format = VkFormat(display_target_format_.load(std::memory_order_acquire));
    const VkColorSpaceKHR ring_cs = VkColorSpaceKHR(display_target_color_space_.load(std::memory_order_acquire));
    if (tw == 0 || th == 0) {
        fail_produce(kDxgiErrorDeviceRemoved);
        return;
    }

    auto pop_reserved_slot = [&]() -> uint32_t {
        if (payload->reserved_slots.empty())
            return UINT32_MAX;
        const uint32_t s = payload->reserved_slots.back();
        payload->reserved_slots.pop_back();
        return s;
    };

    auto take_present_cb = [&]() -> VkCommandBuffer {
        return take_fixup_buffer_locked(UINT64_MAX, 0, /*force_universal=*/true);
    };
    auto stamp_present_cb = [&](VkCommandBuffer cmd, uint64_t serial) {
        for (auto& f : submit_bufs_.fixups) {
            if (f.cmd == cmd) {
                f.serial = serial;
                f.queue = 0;
                return;
            }
        }
    };

    // q0 ring writes NEVER wait on `present_timeline_`: the slot is only freed after `present_timeline_` has already
    // completed on `gfx_completion`, keeping the Submitter -> display queue dependency strictly one-way / acyclic.
    // Reflex render-submit markers and VkLatencySubmissionPresentIdNV attach here on q0 (present_vk_queue_ emits only
    // PRESENT_START / PRESENT_END around vkQueuePresentKHR).
    auto post_ring_write = [this](VkCommandBuffer cmd, uint64_t vk_serial, uint64_t ll_id, bool ll_oob,
                                  std::atomic<uint64_t>* post_tsc = nullptr, uint64_t flow = 0) {
        const VkCommandBufferSubmitInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        const VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0], vk_serial,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
        auto complete = [this, vk_serial](VkResult r) {
            if (r == VK_ERROR_DEVICE_LOST)
                stop_device_lost("vkQueueSubmit2.present_produce", 0, vk_serial);
            if (r != VK_SUCCESS) {
                DIAG(gpu_vk_error, "operation=vkQueueSubmit2.present_produce code=%d", int(r));
                stop_loudly("vkQueueSubmit2.present_produce failed (q0 timeline would remain unsignaled)", 0);
            }
            note_vk_submitted(0, vk_serial);
        };
        auto submit_on_q0 = [this, cb, sig, ll_id, ll_oob, post_tsc, complete = std::move(complete)](VkQueue q) {
            VkSubmitInfo2 info{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
            info.commandBufferInfoCount = 1;
            info.pCommandBufferInfos = &cb;
            info.signalSemaphoreInfoCount = 1;
            info.pSignalSemaphoreInfos = &sig;
            VkLatencySubmissionPresentIdNV ll_sub{VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV};
            if (ll_id && !ll_oob)
                info.pNext = low_latency_.chain_submission_id(ll_sub, ll_id, info.pNext);
            const bool marked = ll_id && low_latency_.begin_present_submit(ll_id, ll_oob);
            if (post_tsc)
                post_tsc->store(diag::tl::now(), std::memory_order_release);
            const VkResult sr = vkQueueSubmit2(q, 1, &info, VK_NULL_HANDLE);
            if (marked)
                low_latency_.end_present_submit(ll_id, ll_oob);
            complete(sr);
        };
        if (os::process_id() != worker_pid_) {
            submit_on_q0(queues_[0]);
            return;
        }
        if (ll_id != 0) {
            submitter_.post([submit_on_q0 = std::move(submit_on_q0), flow](VkQueue q) {
                TL_ZONE_B(submit, "vkQueueSubmit2 (present ring reflex)", submit);
                TL_FLOW_IN(submit, "submission", flow);
                submit_on_q0(q);
                TL_FLOW_OUT(submit, "submission", flow);
            });
            return;
        }
        submitter_.post_submit(
            {queues_[0], {}, {cb}, {sig}, std::move(complete), memory::Submitter::Site::Main, post_tsc, flow});
    };

    auto push_display_item = [&](DisplayItem&& item) {
        if (os::process_id() != worker_pid_ || !present_->worker_thread.joinable()) {
            display_present_on_worker(item);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(present_->queue_mutex);
            present_->queue.push_back(std::move(item));
        }
        present_->queue_cv.notify_one();
    };

    const VkFormat want_fg_format =
        (ring_cs == VK_COLOR_SPACE_HDR10_ST2084_EXT) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    const bool direct_fg_supported = present_family_has_graphics_ || (ring_format == want_fg_format);
    const bool ring_uses_fg_format = dlss_fg_active_ && direct_fg_supported;
    const VkFormat active_ring_format = ring_uses_fg_format ? want_fg_format : ring_format;

    D3D12Rect clamped_src_rect{
        std::clamp<int32_t>(req.src_rect.left, 0, int32_t(src->width)),
        std::clamp<int32_t>(req.src_rect.top, 0, int32_t(src->height)),
        std::clamp<int32_t>(req.src_rect.right, 0, int32_t(src->width)),
        std::clamp<int32_t>(req.src_rect.bottom, 0, int32_t(src->height)),
    };
    if (clamped_src_rect.right <= clamped_src_rect.left || clamped_src_rect.bottom <= clamped_src_rect.top) {
        clamped_src_rect = {0, 0, int32_t(src->width), int32_t(src->height)};
    }
    if (dlss_fg_active_) {
        std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
        dlss_->last_present_src_rect = clamped_src_rect;
    }

    bool hud_asked = false;
    PresentHud hud_source{};
    auto draw_hud = [&](VkCommandBuffer cmd, VkImage image, uint32_t width, uint32_t height, uint32_t ring_slot) {
        if (!hud_asked) {
            hud_asked = true;
            hud_source =
                present_hud({cur_frame, width, height, uint32_t(clamped_src_rect.right - clamped_src_rect.left),
                             uint32_t(clamped_src_rect.bottom - clamped_src_rect.top)});
        }
        present_->perf_hud_draw.set_target_size(width, height);
        const PerfHudTarget target =
            perf_hud_target(image, active_ring_format, ring_cs, width, height, display_hdr_state().paper_white_nits);
        if ((hud_source.atlas || hud_source.picture) &&
            present_->perf_hud_draw.prepare(*this, ring_slot, hud_source.quads, hud_source.atlas,
                                            hud_source.picture)) {
            present_->perf_hud_draw.record(*this, cmd, target, ring_slot);
        }
        // The host's interface over all of it, laid out for this output's size.
        if (hud_source.ui && hud_source.ui->width == width && hud_source.ui->height == height &&
            present_->ui_draw.prepare(*this, ring_slot, *hud_source.ui)) {
            present_->ui_draw.record(*this, cmd, target, present_->perf_hud_draw.target_view(*this, target),
                                     ring_slot);
        }
    };

    if (__builtin_expect(
            GfxAuditor::dump_frames_at_enabled() && dump_dir.empty() && !frame_dump_->dump_at_missing_dir_warned, 0)) {
        frame_dump_->dump_at_missing_dir_warned = true;
        DIAG(gfx_audit_config, "var=GFX_DUMP_FRAMES_AT why=missing_GFX_DUMP_FRAMES_DIR");
    }
    const bool dump_at = GfxAuditor::dump_frames_at_enabled() && !dump_dir.empty() &&
                         GfxAuditor::instance().should_dump_frame_at(present_frame, busy_base);
    bool dump_burst = false;
    if (!dump_dir.empty()) {
        uint32_t rem = dump_burst_remaining_.load(std::memory_order_acquire);
        while (rem > 0u) {
            if (dump_burst_remaining_.compare_exchange_weak(rem, rem - 1u, std::memory_order_acq_rel)) {
                dump_burst = true;
                break;
            }
        }
    }
    const bool dump_numbered =
        dump_at || dump_burst ||
        (!dump_dir.empty() && dump_every != 0 && (cur_frame == 10 || cur_frame % dump_every == 0));
    const bool dump_latest =
        !dump_dir.empty() && (cur_frame > 0 && dump_latest_every != 0 && cur_frame % dump_latest_every == 0);
    const bool dump_this_frame = dump_numbered || dump_latest;
    std::string screenshot_path;
    {
        std::lock_guard<std::mutex> lk(frame_dump_->screenshot_mutex);
        if (!frame_dump_->pending_screenshot_path.empty())
            screenshot_path.swap(frame_dump_->pending_screenshot_path);
    }
    const bool check_health = GfxAuditor::frame_health_enabled() &&
                              GfxAuditor::instance().should_check_frame_health(present_frame, dump_this_frame);

    auto acquire_ring_buf = [&](DumpSlot* slots, uint32_t cap, uint32_t& cursor, uint64_t bytes,
                                uint32_t& out_slot) -> VkBuffer {
        for (uint32_t k = 0; k < cap; ++k) {
            const uint32_t cand = (cursor + k) % cap;
            if (!slots[cand].in_use.load(std::memory_order_acquire)) {
                if (ensure_dump_slot(slots[cand], bytes)) {
                    slots[cand].in_use.store(true, std::memory_order_release);
                    cursor = (cand + 1) % cap;
                    out_slot = cand;
                    return slots[cand].buffer;
                }
                break;
            }
        }
        return VK_NULL_HANDLE;
    };

    const uint64_t rb_bytes = uint64_t(tw) * th * 4;
    const bool readback_4bpp_ok = (active_ring_format != VK_FORMAT_R16G16B16A16_SFLOAT);

    const bool full_dst =
        (req.dst_rect[0] == 0.0f && req.dst_rect[1] == 0.0f && req.dst_rect[2] == 1.0f && req.dst_rect[3] == 1.0f);
    PresentRect dst_r{int32_t(req.dst_rect[0] * float(tw)), int32_t(req.dst_rect[1] * float(th)),
                      int32_t(req.dst_rect[2] * float(tw)), int32_t(req.dst_rect[3] * float(th))};
    if (surface_ && full_dst) {
        dst_r = fit_aspect_rect(clamped_src_rect.right - clamped_src_rect.left,
                                clamped_src_rect.bottom - clamped_src_rect.top, dst_r.x0, dst_r.y0, dst_r.x1, dst_r.y1);
    }
    const uint32_t fg_sub_x = static_cast<uint32_t>(std::clamp(dst_r.x0, 0, int32_t(tw)));
    const uint32_t fg_sub_y = static_cast<uint32_t>(std::clamp(dst_r.y0, 0, int32_t(th)));
    const uint32_t fg_sub_w =
        static_cast<uint32_t>(std::clamp(dst_r.x1, int32_t(fg_sub_x), int32_t(tw)) - int32_t(fg_sub_x));
    const uint32_t fg_sub_h =
        static_cast<uint32_t>(std::clamp(dst_r.y1, int32_t(fg_sub_y), int32_t(th)) - int32_t(fg_sub_y));
    const bool fg_need_border_clear =
        (dst_r.x0 > 0 || dst_r.y0 > 0 || dst_r.x1 < int32_t(tw) || dst_r.y1 < int32_t(th));
    if (dlss_fg_active_ && fg_sub_w > 0 && fg_sub_h > 0) {
        dlss_fg_note_present_subrect(this, fg_sub_w, fg_sub_h);
    }

    // The interface plane (interface_plane_draw.h), placed once and laid over every picture this present makes, real
    // and generated, before anything reads the picture back. Both planes cover the whole screen on the console: the
    // interface goes where the picture is, its aspect kept. Nothing until the title has drawn into it.
    Image* const iface_img = payload->interface_ref;
    InterfacePlane iface{};
    bool iface_on = false;
    if (iface_img) {
        InterfacePlaneDraw& ipd = present_->interface_plane_draw;
        const D3D12Rect& ir = req.interface_src_rect;
        int32_t is[4] = {std::clamp<int32_t>(ir.left, 0, int32_t(iface_img->width)),
                         std::clamp<int32_t>(ir.top, 0, int32_t(iface_img->height)),
                         std::clamp<int32_t>(ir.right, 0, int32_t(iface_img->width)),
                         std::clamp<int32_t>(ir.bottom, 0, int32_t(iface_img->height))};
        if (is[2] <= is[0] || is[3] <= is[1]) {
            is[0] = is[1] = 0;
            is[2] = int32_t(iface_img->width);
            is[3] = int32_t(iface_img->height);
        }
        const float* d = req.interface_dst_rect;
        const bool iface_full = d[0] == 0.0f && d[1] == 0.0f && d[2] == 1.0f && d[3] == 1.0f;
        PresentRect a = iface_full ? fit_aspect_rect(is[2] - is[0], is[3] - is[1], dst_r.x0, dst_r.y0, dst_r.x1, dst_r.y1)
                                   : PresentRect{int32_t(d[0] * float(tw)), int32_t(d[1] * float(th)),
                                                 int32_t(d[2] * float(tw)), int32_t(d[3] * float(th))};
        a.x0 = std::clamp(a.x0, 0, int32_t(tw)), a.x1 = std::clamp(a.x1, 0, int32_t(tw));
        a.y0 = std::clamp(a.y0, 0, int32_t(th)), a.y1 = std::clamp(a.y1, 0, int32_t(th));
        iface.view = ipd.source_view(*this, *iface_img, a.x1 > a.x0 && a.y1 > a.y0);
        if (iface.view) {
            iface.image = iface_img->image;
            iface.width = iface_img->width;
            iface.height = iface_img->height;
            iface.uv[0] = float(is[0]) / float(iface_img->width);
            iface.uv[1] = float(is[1]) / float(iface_img->height);
            iface.uv[2] = float(is[2]) / float(iface_img->width);
            iface.uv[3] = float(is[3]) / float(iface_img->height);
            iface.area = {{a.x0, a.y0}, {uint32_t(a.x1 - a.x0), uint32_t(a.y1 - a.y0)}};
            iface_on = true;
            ipd.note(iface_img->width, iface_img->height, uint32_t(iface_img->format), req.interface_color_space, is,
                     iface.area, tw, th);
        }
    }
    // A retained title image is not immutable. Snapshot once at G1, on q0 in
    // the same command buffer as the picture blit, before provider evaluation.
    // Reuse the storage across bursts only after the previous shader reads.
    std::shared_ptr<FgImage> frozen_ui;
    std::shared_ptr<AnrUiProbe> ui_probe;
    enum class Snapshot { Copied, NoPlane, NoView, NoTransferSrc, Multisample, Allocation };
    auto freeze_interface = [&](VkCommandBuffer cmd) {
        if (!iface_img) return Snapshot::NoPlane;
        if (!iface_on) return Snapshot::NoView;
        if (!(iface_img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) return Snapshot::NoTransferSrc;
        if (iface_img->samples != 1) return Snapshot::Multisample;
        auto& snapshot = present_->interface_snapshot;
        const VkFormat format = unorm_view_format(iface_img->format);
        if (!snapshot || snapshot->width != iface.width || snapshot->height != iface.height ||
            snapshot->format != format) {
            FgImage next{};
            if (!create_fg_image_detached(next, iface.width, iface.height, format,
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                              (config_.anr_worker ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u),
                                          VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, false,
                                          /*discard_on_first_use=*/true)) return Snapshot::Allocation;
            snapshot = make_fg_image_ref(next);
        }
        const VkImageMemoryBarrier2 pre[] = {
            layout_barrier(iface.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
            layout_barrier(snapshot->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT)};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = pre;
        vkCmdPipelineBarrier2(cmd, &dep);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {iface.width, iface.height, 1};
        vkCmdCopyImage(cmd, iface.image, VK_IMAGE_LAYOUT_GENERAL, snapshot->image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        const VkImageMemoryBarrier2 post[] = {
            layout_barrier(iface.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
            layout_barrier(snapshot->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
        dep.pImageMemoryBarriers = post;
        vkCmdPipelineBarrier2(cmd, &dep);
        frozen_ui = snapshot;
        return Snapshot::Copied;
    };
    // The ring slot's colour view, made on first use (the slot's other handles go with it, destroy_ring_slot).
    auto attachment_view = [&](PresentRingSlot& slot) {
        if (slot.attachment_view == VK_NULL_HANDLE) {
            VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            usage.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &usage};
            vi.image = slot.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = slot.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(device_, &vi, nullptr, &slot.attachment_view) != VK_SUCCESS)
                slot.attachment_view = VK_NULL_HANDLE;
        }
        return slot.attachment_view;
    };
    // Leaves the slot's image in TRANSFER_DST_OPTIMAL.
    auto draw_interface = [&](VkCommandBuffer cmd, PresentRingSlot& slot, VkImageLayout from,
                              VkPipelineStageFlags2 from_stage, VkAccessFlags2 from_access) {
        InterfacePlane plane = iface;
        if (frozen_ui) {
            plane.image = frozen_ui->image;
            plane.view = frozen_ui->view;
        }
        present_->interface_plane_draw.record(
            *this, cmd,
            perf_hud_target(slot.image, active_ring_format, ring_cs, tw, th, display_hdr_state().paper_white_nits),
            attachment_view(slot), from, from_stage, from_access, plane);
    };
    const bool present_reads_aliased = (src && src->rt_pool_shared_memory) || (iface_on && iface_img->rt_pool_shared_memory);

    // Opt-in Stage 5C DLSS Frame Generation / Multi-Frame Generation on gfx_submit (strict console FIFO order on q0).
    // Loads the immutable `FgBundle` published by Close() once and pins it whole on `Retire::callbacks` until q0
    // completes; NGX writes generated frames directly into `PresentRingSlot`.
    bool fg_have_frame = false;
    bool fg_reset_seed_only = false;
    bool fg_backbuffer_ready = false;
    bool fg_reset_or_skipped = false;
    uint32_t fg_gen_emitted = 0;
    bool fg_eligible = false; // a 3D frame (FG inputs captured) on a shown window and settled swapchain
    DlssFgEvalParams fg_eval{};
    std::shared_ptr<const FgBundle> fg_bundle = dlss_fg_active_ ? load_fg_bundle() : std::shared_ptr<const FgBundle>{};
    const FgImage* fg_bb = (fg_bundle && fg_bundle->backbuffer) ? fg_bundle->backbuffer.get() : nullptr;
    const bool cropped = fg_bundle && fg_bundle->cropped_output;
    const uint32_t color_w = cropped ? fg_sub_w : tw, color_h = cropped ? fg_sub_h : th;
    const bool pad_inputs = fg_need_border_clear && !cropped;
    std::shared_ptr<FgImage> fg_depth_ref, fg_mv_ref, fg_hudless_ref;

    std::shared_ptr<void> amd_lease;
    float fg_delta_ms = 0, fg_meters = 1;
    auto interpolate = [&](VkCommandBuffer cb, std::string& error) {
        if (cropped) {
            // Inputs and output have the same local origin. The interface plane
            // is never in these images; draw it on the ring after placement.
            auto local = fg_eval;
            local.output_interpolated = fg_bundle->cropped_output->as_dlss_resource();
            const bool ok = fg_bundle->radeon ? fg_bundle->radeon->record(cb, local, error)
                                              : dlss_->ngx_dlss.evaluate_fg(cb, fg_bundle->fg_handle.get(), local, &error);
            if (!ok) return false;
            if (!fg_eval.reset) {
                // Both providers end with an all-commands memory dependency.
                // The caller orders this transfer before overlay and readback.
                VkImageCopy copy{};
                copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.dstOffset = {int32_t(fg_sub_x), int32_t(fg_sub_y), 0};
                copy.extent = {fg_sub_w, fg_sub_h, 1};
                vkCmdCopyImage(cb, local.output_interpolated.image, VK_IMAGE_LAYOUT_GENERAL,
                               fg_eval.output_interpolated.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            }
            return true;
        }
        if (fg_bundle->radeon) return fg_bundle->radeon->record(cb, fg_eval, error);
        if (fg_bundle->intel) return fg_bundle->intel->record(cb, fg_eval, error);
        if (fg_bundle->amd) {
            amd_lease = fg_bundle->amd->record(cb, fg_eval, fg_delta_ms, fg_meters, error);
            return bool(amd_lease);
        }
        if (!fg_bundle->motion)
            return dlss_->ngx_dlss.evaluate_fg(cb, fg_bundle->fg_handle.get(), fg_eval, &error);
        const DlssImageResource history[]{fg_bundle->history[0]->as_dlss_resource(),
                                          fg_bundle->history[1]->as_dlss_resource()};
        return fg_bundle->motion->record(cb, fg_eval, history, error);
    };
    auto blit_src_to_fg_backbuffer = [&](VkCommandBuffer bcmd, bool& src_transitioned) {
        src_transitioned = !src->initialized.load(std::memory_order_acquire);
        VkImageMemoryBarrier2 b_pre[2];
        b_pre[0] = layout_barrier(
            src->image, src->aspects, src_transitioned ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        b_pre[1] = layout_barrier(fg_bb->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                  pad_inputs ? VK_PIPELINE_STAGE_2_CLEAR_BIT : VK_PIPELINE_STAGE_2_BLIT_BIT,
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkDependencyInfo bdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        bdep.imageMemoryBarrierCount = 2;
        bdep.pImageMemoryBarriers = b_pre;
        vkCmdPipelineBarrier2(bcmd, &bdep);

        if (pad_inputs) {
            const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange crange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(bcmd, fg_bb->image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &crange);
            cmd_image_barrier(bcmd, layout_barrier(fg_bb->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                                   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                                                   VK_ACCESS_2_TRANSFER_WRITE_BIT));
        }

        VkImageBlit2 sblit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        sblit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        sblit.srcOffsets[0] = {clamped_src_rect.left, clamped_src_rect.top, 0};
        sblit.srcOffsets[1] = {clamped_src_rect.right, clamped_src_rect.bottom, 1};
        sblit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        sblit.dstOffsets[0] = {cropped ? 0 : dst_r.x0, cropped ? 0 : dst_r.y0, 0};
        sblit.dstOffsets[1] = {cropped ? int32_t(fg_sub_w) : dst_r.x1, cropped ? int32_t(fg_sub_h) : dst_r.y1, 1};
        VkBlitImageInfo2 sbl{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        sbl.srcImage = src->image;
        sbl.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        sbl.dstImage = fg_bb->image;
        sbl.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        sbl.regionCount = 1;
        sbl.pRegions = &sblit;
        sbl.filter = (sblit.srcOffsets[1].x - sblit.srcOffsets[0].x == dst_r.x1 - dst_r.x0 &&
                      sblit.srcOffsets[1].y - sblit.srcOffsets[0].y == dst_r.y1 - dst_r.y0)
                         ? VK_FILTER_NEAREST
                         : VK_FILTER_LINEAR;
        vkCmdBlitImage2(bcmd, &sbl);

        cmd_image_barrier(bcmd, layout_barrier(fg_bb->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                               VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_BLIT_BIT,
                                               VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
    };

    if (dlss_fg_active_) {
        if (fg_bundle && fg_bundle->ready() && fg_bundle->fg_generation != dlss_->active_fg_generation) {
            dlss_->active_fg_generation = fg_bundle->fg_generation;
            dlss_->fg_create_params = fg_bundle->fg_params;
            dlss_->fg_needs_reset.store(true, std::memory_order_release);
        }

        FgCapturedMeta meta{};
        const bool have_meta = vk_detail::consume_frame_entry(dlss_->fg_captured_queue, cur_frame, meta);
        DlssState::FgFrameCamera cur_fg_cam{};
        const bool have_fg_cam = vk_detail::consume_frame_entry(dlss_->fg_camera_queue, cur_frame, cur_fg_cam);

        bool hudless_was_valid = false;
        bool hudless_seen_any = false;
        uint64_t hudless_capture_frame = 0;
        D3D12Rect hudless_rect{};
        {
            std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
            hudless_seen_any = dlss_->fg_hudless_seen_any;
            FgHudlessEntry h{};
            if (vk_detail::consume_frame_entry(dlss_->fg_hudless_queue, cur_frame, h)) {
                hudless_was_valid = h.valid && h.image != nullptr;
                hudless_capture_frame = h.frame;
                hudless_rect = h.src_rect;
                fg_hudless_ref = std::move(h.image);
            }
        }
        const uint32_t hudless_w = fg_hudless_ref ? fg_hudless_ref->width : 0u;
        const uint32_t hudless_h = fg_hudless_ref ? fg_hudless_ref->height : 0u;
        const bool window_hidden = window_hidden_.load(std::memory_order_acquire);
        const bool swapchain_recreate = surface_ && swapchain_needs_recreate_.load(std::memory_order_acquire);
        fg_eligible = have_meta && !window_hidden && !swapchain_recreate;
        const char* fg_skip_reason = nullptr;
        bool fg_use_hudless = false;
        if (!have_meta) {
            fg_skip_reason = "no_meta";
        } else if (!direct_fg_supported) {
            fg_skip_reason = "unsupported_format";
        } else if (!fg_bundle || !fg_bundle->ready()) {
            fg_skip_reason = "no_bundle";
        } else if (!fg_bb || fg_bb->image == VK_NULL_HANDLE || fg_bb->width != color_w || fg_bb->height != color_h ||
                   fg_bb->format != want_fg_format) {
            fg_skip_reason = "bb_mismatch";
        } else if (fg_sub_w == 0 || fg_sub_h == 0 || fg_bundle->fg_params.width != fg_sub_w ||
                   fg_bundle->fg_params.height != fg_sub_h) {
            fg_skip_reason = "subrect_mismatch";
        } else if (!meta.depth_img || meta.depth_img->image == VK_NULL_HANDLE || !meta.mv_img ||
                   meta.mv_img->image == VK_NULL_HANDLE) {
            fg_skip_reason = "missing_depth_mv";
        } else if (window_hidden) {
            fg_skip_reason = "window_hidden";
        } else if (swapchain_recreate) {
            fg_skip_reason = "swapchain_recreate";
        } else if (fg_user_paused_.load(std::memory_order_acquire)) {
            fg_skip_reason = "user_off"; // frame generation switched off in the menu (1x presents)
        } else {
            fg_have_frame = true;
            iface.generating = true;
            fg_use_hudless = config_.display.dlss_hudless && hudless_was_valid && !pad_inputs &&
                             fg_hudless_ref && fg_hudless_ref->image != VK_NULL_HANDLE;
        }

        if (!fg_have_frame) {
            dlss_->fg_needs_reset.store(true, std::memory_order_release);
            dlss_->fg_prev_camera = {};
            fg_reset_or_skipped = true;
            ++dlss_->fg_window_skipped;
            if (!fg_skip_reason || fg_skip_reason[0] != 'u') { // the menu's switch: not a fault, nothing to report
            DIAG(gpu_dlss_fg_skipped, "reason=%s frame=%llu target=%ux%u subrect=%ux%u",
                 fg_skip_reason ? fg_skip_reason : "unknown", static_cast<unsigned long long>(cur_frame), tw, th,
                 fg_sub_w, fg_sub_h);
            {
                std::lock_guard<std::mutex> sl(stats_mutex_);
                ++stats_.fg_skipped_frames;
            }
            }
        } else {
            const bool was_needs_reset = dlss_->fg_needs_reset.exchange(false, std::memory_order_acq_rel);
            const bool fg_reset = meta.reset || was_needs_reset;
            ++dlss_->fg_backbuffer_frame_id;
            fg_depth_ref = std::move(meta.depth_img);
            fg_mv_ref = std::move(meta.mv_img);

            const bool hudless_rect_ok =
                hudless_rect.left == clamped_src_rect.left && hudless_rect.top == clamped_src_rect.top &&
                hudless_rect.right == clamped_src_rect.right && hudless_rect.bottom == clamped_src_rect.bottom;
            fg_eval.backbuffer = fg_bb->as_dlss_resource();
            if (pad_inputs) {
                // Letterbox/pillarbox active region: align DLSS-FG backbuffer and interpolated output subrects with
                // the depth and motion-vector subrects (dlss_fg_programming_guide.md "Subrect Handling").
                fg_eval.backbuffer_subrect_x = fg_sub_x;
                fg_eval.backbuffer_subrect_y = fg_sub_y;
                fg_eval.backbuffer_subrect_w = fg_sub_w;
                fg_eval.backbuffer_subrect_h = fg_sub_h;
                fg_eval.output_interp_subrect_x = fg_sub_x;
                fg_eval.output_interp_subrect_y = fg_sub_y;
                fg_eval.output_interp_subrect_w = fg_sub_w;
                fg_eval.output_interp_subrect_h = fg_sub_h;
            }
            // With a separate interface the current picture *is* the clean
            // plate. A second tone map can differ enough for NGX to classify
            // the entire moving scene as UI and copy the real frame instead.
            const bool separate_ui = iface_on && (config_.anr_worker || !config_.motion_fg);
            if (separate_ui) {
                fg_eval.hudless = fg_eval.backbuffer;
                fg_hudless_ref.reset();
            } else if (fg_use_hudless && hudless_rect_ok && hudless_w == color_w && hudless_h == color_h &&
                       fg_hudless_ref->format == fg_bb->format) {
                fg_eval.hudless = fg_hudless_ref->as_dlss_resource();
            } else {
                if (config_.display.dlss_hudless) {
                    const char* drop_reason = "not_captured";
                    if (!hudless_was_valid || !fg_hudless_ref || fg_hudless_ref->image == VK_NULL_HANDLE)
                        drop_reason = "not_captured";
                    else if (pad_inputs)
                        drop_reason = "letterbox_border";
                    else if (!hudless_rect_ok)
                        drop_reason = "src_rect_mismatch";
                    else if (fg_hudless_ref->width != color_w || fg_hudless_ref->height != color_h)
                        drop_reason = "extent_mismatch";
                    else if (fg_hudless_ref->format != fg_bb->format)
                        drop_reason = "format_mismatch";
                    DIAG(gpu_dlss_fg_hudless_dropped, "reason=%s frame=%llu hudless=%ux%u target=%ux%u", drop_reason,
                         static_cast<unsigned long long>(cur_frame), hudless_w, hudless_h, color_w, color_h);
                }
                fg_hudless_ref.reset();
            }
            fg_eval.depth = fg_depth_ref->as_dlss_resource();
            fg_eval.motion_vectors = fg_mv_ref->as_dlss_resource();
            fg_eval.depth_subrect_w = std::min(meta.render_w, fg_depth_ref->width);
            fg_eval.depth_subrect_h = std::min(meta.render_h, fg_depth_ref->height);
            fg_eval.mv_subrect_w = std::min(meta.render_w, fg_mv_ref->width);
            fg_eval.mv_subrect_h = std::min(meta.render_h, fg_mv_ref->height);
            fg_eval.multi_frame_count = dlss_fg_multi_frame_count_;
            fg_eval.multi_frame_index = 1;
            fg_eval.backbuffer_frame_id = dlss_->fg_backbuffer_frame_id;
            fg_eval.jitter_offset_x = meta.jitter_x;
            fg_eval.jitter_offset_y = meta.jitter_y;
            fg_delta_ms = meta.delta_ms;
            fg_meters = meta.meters;
            fg_eval.mv_scale_x = meta.mv_scale_x;
            fg_eval.mv_scale_y = meta.mv_scale_y;
            if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
                if (config_.display.dlss_hudless && !separate_ui) {
                    dlss_hook_checker_.check_freshness(DlssHookKind::FgHudless, hudless_was_valid, hudless_seen_any,
                                                       hudless_capture_frame, cur_frame);
                }
                DlssEvalCheckInput fg_in{};
                fg_in.render_w = fg_eval.depth_subrect_w;
                fg_in.render_h = fg_eval.depth_subrect_h;
                fg_in.output_w = fg_sub_w;
                fg_in.output_h = fg_sub_h;
                fg_in.depth_w = fg_eval.depth.width;
                fg_in.depth_h = fg_eval.depth.height;
                fg_in.mv_w = fg_eval.motion_vectors.width;
                fg_in.mv_h = fg_eval.motion_vectors.height;
                fg_in.output_res_w = fg_eval.backbuffer.width;
                fg_in.output_res_h = fg_eval.backbuffer.height;
                if (fg_eval.hudless.valid()) {
                    fg_in.fg_hudless_w = fg_eval.hudless.width;
                    fg_in.fg_hudless_h = fg_eval.hudless.height;
                }
                fg_in.jitter_x = meta.jitter_x;
                fg_in.jitter_y = meta.jitter_y;
                fg_in.mv_scale_x = meta.mv_scale_x;
                fg_in.mv_scale_y = meta.mv_scale_y;
                fg_in.check_camera_planes = true;
                fg_in.camera_near = meta.camera_near;
                fg_in.camera_far = meta.camera_far;
                fg_in.inverted_depth = meta.depth_inverted;
                fg_in.check_camera_fov = true;
                fg_in.camera_fov = meta.camera_fov_y;
                fg_in.allow_zero_fov = true;
                dlss_hook_checker_.check_eval("fg_eval", cur_frame, fg_in);
            }
            normalize_fg_near_far(meta.camera_near, meta.camera_far, meta.depth_inverted, fg_eval.camera_near,
                                  fg_eval.camera_far);
            fg_eval.camera_fov =
                (meta.camera_fov_y >= 0.05f && meta.camera_fov_y <= 3.0f) ? meta.camera_fov_y : 1.0471976f;
            fg_eval.camera_aspect_ratio = float(fg_sub_w) / float(fg_sub_h);
            float cam_fov_deg = 0.0f;
            float cam_aspect = 0.0f;
            bool have_cam_fov_aspect = false;
            if (meta.has_camera_fov_aspect) {
                cam_fov_deg = meta.camera_fov_deg;
                cam_aspect = meta.camera_aspect;
                have_cam_fov_aspect = true;
            } else {
                const CameraMatricesSnapshot cam_snap = camera_matrices();
                if (cam_snap.valid && cam_snap.has_normalized_jitter) {
                    cam_fov_deg = cam_snap.fov_y_deg;
                    cam_aspect = cam_snap.aspect;
                    have_cam_fov_aspect = true;
                }
            }
            if (have_cam_fov_aspect && cam_fov_deg > 1.0f && cam_fov_deg < 179.0f) {
                fg_eval.camera_fov = cam_fov_deg * 0.0174532925f;
                if (cam_aspect > 0.1f && cam_aspect < 20.0f)
                    fg_eval.camera_aspect_ratio = cam_aspect;
            }
            {
                std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                dlss_->fg_last_eval.depth_subrect_w = fg_eval.depth_subrect_w;
                dlss_->fg_last_eval.depth_subrect_h = fg_eval.depth_subrect_h;
                dlss_->fg_last_eval.mv_subrect_w = fg_eval.mv_subrect_w;
                dlss_->fg_last_eval.mv_subrect_h = fg_eval.mv_subrect_h;
                dlss_->fg_last_eval.jitter_x = meta.jitter_x;
                dlss_->fg_last_eval.jitter_y = meta.jitter_y;
                dlss_->fg_last_eval.had_hudless = fg_eval.hudless.valid();
                dlss_->fg_last_eval.camera_fov = fg_eval.camera_fov;
                dlss_->fg_last_eval.camera_aspect = fg_eval.camera_aspect_ratio;
            }
            dlss_detail::FgCameraMatrixInput cur_cam_in{};
            if (have_fg_cam && cur_fg_cam.valid) {
                cur_cam_in.valid = true;
                std::memcpy(cur_cam_in.world_to_view, cur_fg_cam.world_to_view, sizeof(cur_cam_in.world_to_view));
                std::memcpy(cur_cam_in.view_to_clip, cur_fg_cam.view_to_clip, sizeof(cur_cam_in.view_to_clip));
            } else {
                const CameraMatricesSnapshot cam_snap = camera_matrices();
                if (cam_snap.valid && cam_snap.has_normalized_jitter) {
                    cur_cam_in.valid = true;
                    std::memcpy(cur_cam_in.world_to_view, cam_snap.world_to_view, sizeof(cur_cam_in.world_to_view));
                    std::memcpy(cur_cam_in.view_to_clip, cam_snap.view_to_clip, sizeof(cur_cam_in.view_to_clip));
                    std::memcpy(cur_cam_in.normalized_jitter, cam_snap.normalized_jitter,
                                sizeof(cur_cam_in.normalized_jitter));
                    cur_cam_in.has_normalized_jitter = cam_snap.has_normalized_jitter;
                }
            }
            dlss_detail::FgCameraMatrixInput prev_cam_in{};
            if (dlss_->fg_prev_camera.valid) {
                prev_cam_in.valid = true;
                std::memcpy(prev_cam_in.world_to_view, dlss_->fg_prev_camera.world_to_view,
                            sizeof(prev_cam_in.world_to_view));
                std::memcpy(prev_cam_in.view_to_clip, dlss_->fg_prev_camera.view_to_clip,
                            sizeof(prev_cam_in.view_to_clip));
            }
            dlss_detail::FgDerivedCameraMatrices derived{};
            dlss_detail::derive_fg_camera_matrices(cur_cam_in, prev_cam_in, fg_reset, fg_eval.camera_fov,
                                                   fg_eval.camera_aspect_ratio, fg_eval.camera_near, fg_eval.camera_far,
                                                   meta.depth_inverted, derived);
            std::memcpy(fg_eval.camera_view_to_clip, derived.camera_view_to_clip, sizeof(fg_eval.camera_view_to_clip));
            std::memcpy(fg_eval.clip_to_camera_view, derived.clip_to_camera_view, sizeof(fg_eval.clip_to_camera_view));
            std::memcpy(fg_eval.clip_to_prev_clip, derived.clip_to_prev_clip, sizeof(fg_eval.clip_to_prev_clip));
            std::memcpy(fg_eval.prev_clip_to_clip, derived.prev_clip_to_clip, sizeof(fg_eval.prev_clip_to_clip));
            if (derived.used_live_matrices) {
                std::memcpy(fg_eval.camera_pos, derived.camera_pos, sizeof(fg_eval.camera_pos));
                std::memcpy(fg_eval.camera_right, derived.camera_right, sizeof(fg_eval.camera_right));
                std::memcpy(fg_eval.camera_up, derived.camera_up, sizeof(fg_eval.camera_up));
                std::memcpy(fg_eval.camera_fwd, derived.camera_fwd, sizeof(fg_eval.camera_fwd));
                dlss_->fg_prev_camera.frame = cur_frame;
                std::memcpy(dlss_->fg_prev_camera.world_to_view, cur_cam_in.world_to_view,
                            sizeof(dlss_->fg_prev_camera.world_to_view));
                std::memcpy(dlss_->fg_prev_camera.view_to_clip, derived.camera_view_to_clip,
                            sizeof(dlss_->fg_prev_camera.view_to_clip));
                dlss_->fg_prev_camera.valid = true;
            } else {
                dlss_->fg_prev_camera = {};
            }
            fg_eval.color_buffers_hdr = (ring_cs == VK_COLOR_SPACE_HDR10_ST2084_EXT);
            fg_eval.depth_inverted = meta.depth_inverted;
            fg_eval.camera_motion_included = true;
            fg_eval.reset = fg_reset;
            fg_eval.mv_jittered = meta.mv_jittered;
            // Cropped NGX images use normal whole-image transitions. Providers
            // using padded inputs keep the presenter's explicit dependencies.
            fg_eval.manage_barriers = !pad_inputs;

            if (fg_reset) {
                fg_reset_seed_only = true;
                fg_reset_or_skipped = true;
            } else {
                const bool gen_staging_ok = sync_readback && readback_4bpp_ok &&
                                            ensure_staging(rb_bytes * uint64_t(dlss_fg_multi_frame_count_ + 1u));
                for (uint32_t g = 1; g <= dlss_fg_multi_frame_count_; ++g) {
                    if (__builtin_expect(test_fg_abort_before_g1, 0) ||
                        window_hidden_.load(std::memory_order_acquire)) {
                        dlss_->fg_needs_reset.store(true, std::memory_order_release);
                        break;
                    }
                    const uint32_t g_ring_idx = pop_reserved_slot();
                    if (g_ring_idx == UINT32_MAX ||
                        !ensure_present_ring_image(g_ring_idx, tw, th, active_ring_format, /*need_storage=*/true)) {
                        if (g_ring_idx != UINT32_MAX)
                            release_ring_slot(g_ring_idx);
                        dlss_->fg_needs_reset.store(true, std::memory_order_release);
                        break;
                    }
                    PresentRingSlot& gring = present_->ring[g_ring_idx];
                    VkCommandBuffer gcmd = take_present_cb();
                    if (!gcmd) {
                        release_ring_slot(g_ring_idx);
                        dlss_->fg_needs_reset.store(true, std::memory_order_release);
                        break;
                    }
                    VkCommandBufferBeginInfo gbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    gbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkBeginCommandBuffer(gcmd, &gbi);
                    GpuTimeline::Batch gbr = gpu_timeline_.begin(2, 0, 0, diag::tl::now());
                    if (const uint32_t s = gbr.stamp(GpuRun::Host, uint32_t(present_frame), 0); s != UINT32_MAX)
                        gbr.write(gcmd, s);

                    bool src_transitioned_in_fg = false;
                    Snapshot snapshot_state = Snapshot::NoPlane;
                    if (g == 1) {
                        snapshot_state = freeze_interface(gcmd);
                        blit_src_to_fg_backbuffer(gcmd, src_transitioned_in_fg);
                        // The normal title plane spans the fitted picture. Avoid
                        // comparing unrelated pixels on custom source/dest crops.
                        if (config_.anr_worker && frozen_ui && readback_4bpp_ok &&
                            frozen_ui->format == VK_FORMAT_R8G8B8A8_UNORM &&
                            dlss_fg_multi_frame_count_ <= AnrUiProbe::max_generated &&
                            iface.uv[0] == 0 && iface.uv[1] == 0 && iface.uv[2] == 1 && iface.uv[3] == 1 &&
                            iface.area.offset.x == int32_t(fg_sub_x) && iface.area.offset.y == int32_t(fg_sub_y) &&
                            iface.area.extent.width == fg_sub_w && iface.area.extent.height == fg_sub_h &&
                            now_monotonic_ns() >= frame_dump_->anr_ui_next_ns &&
                            !frame_dump_->anr_ui.in_use.load(std::memory_order_acquire)) {
                            frame_dump_->anr_ui_next_ns = now_monotonic_ns() + 1'000'000'000ull;
                            if (ensure_dump_slot(frame_dump_->anr_ui, AnrUiProbe::bytes)) {
                                ui_probe = std::make_shared<AnrUiProbe>(frame_dump_->anr_ui);
                                ui_probe->sample(gcmd, AnrUiProbe::Source, iface.image, VK_IMAGE_LAYOUT_GENERAL,
                                                 0, 0, iface.width, iface.height);
                                ui_probe->sample(gcmd, AnrUiProbe::Snapshot, frozen_ui->image, VK_IMAGE_LAYOUT_GENERAL,
                                                 0, 0, iface.width, iface.height);
                                ui_probe->sample(gcmd, AnrUiProbe::Input, fg_bb->image, VK_IMAGE_LAYOUT_GENERAL,
                                                 0, 0, color_w, color_h);
                            }
                        }
                    }

                    // Full-size outputs go directly to the ring. Clear padded
                    // slots before writing or copying their active rectangle.
                    if (fg_need_border_clear) {
                        cmd_image_barrier(
                            gcmd, layout_barrier(gring.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                                 VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                                                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
                        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
                        const VkImageSubresourceRange crange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        vkCmdClearColorImage(gcmd, gring.image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &crange);
                        cmd_image_barrier(
                            gcmd, layout_barrier(gring.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                                 VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
                    } else {
                        cmd_image_barrier(
                            gcmd, layout_barrier(gring.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                                 VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));
                    }

                    fg_eval.multi_frame_index = g;
                    fg_eval.output_interpolated = gring.as_dlss_resource();
                    if (!fg_eval.manage_barriers) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                        mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                        vkCmdPipelineBarrier(gcmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    }
                    std::string fg_err;
                    if (!interpolate(gcmd, fg_err)) {
                        char quoted[768];
                        DIAG(gpu_dlss_failed, "type=evaluate_fg index=%u count=%u text=%s", g,
                             dlss_fg_multi_frame_count_, diag::quote(quoted, sizeof quoted, fg_err.c_str()));
                        if (g == 1) { // the snapshot copy was never submitted
                            frozen_ui.reset();
                            ui_probe.reset();
                        }
                        gbr.cancel();
                        vkEndCommandBuffer(gcmd);
                        stamp_present_cb(gcmd, 0);
                        release_ring_slot(g_ring_idx);
                        dlss_->fg_needs_reset.store(true, std::memory_order_release);
                        break;
                    }
                    if (!fg_eval.manage_barriers) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                        vkCmdPipelineBarrier(gcmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    }

                    bool gen_sync_rb = false;
                    uint64_t gen_staging_off = 0;
                    uint32_t gen_dump_slot = UINT32_MAX;
                    VkBuffer gen_copy_dst = VK_NULL_HANDLE;
                    if (gen_staging_ok) {
                        gen_copy_dst = frame_dump_->staging_buf;
                        gen_staging_off = rb_bytes * uint64_t(g - 1u);
                        gen_sync_rb = true;
                    } else if (dump_numbered && !sync_readback && readback_4bpp_ok) {
                        gen_copy_dst = acquire_ring_buf(frame_dump_->dump_ring, FrameDumpState::kDumpRingSlots,
                                                        frame_dump_->dump_cursor, rb_bytes, gen_dump_slot);
                    }
                    VkImageLayout glast = VK_IMAGE_LAYOUT_GENERAL;
                    if (ui_probe) {
                        ui_probe->sample(gcmd, AnrUiProbe::before(g), gring.image, glast,
                                         fg_sub_x, fg_sub_y, fg_sub_w, fg_sub_h);
                        ui_probe->sample(gcmd, AnrUiProbe::plane(g), frozen_ui->image, VK_IMAGE_LAYOUT_GENERAL,
                                         0, 0, iface.width, iface.height);
                    }
                    if (iface_on) { // the interface over the generated picture, before any dump reads it
                        draw_interface(gcmd, gring, glast, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                       VK_ACCESS_2_MEMORY_WRITE_BIT);
                        glast = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    if (gen_copy_dst != VK_NULL_HANDLE) {
                        cmd_image_barrier(
                            gcmd, layout_barrier(gring.image, VK_IMAGE_ASPECT_COLOR_BIT, glast,
                                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
                        VkBufferImageCopy greg{};
                        greg.bufferOffset = gen_staging_off;
                        greg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        greg.imageExtent = {tw, th, 1};
                        vkCmdCopyImageToBuffer(gcmd, gring.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gen_copy_dst, 1,
                                               &greg);
                        glast = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    }
                    if (present_hud) { // on generated pictures too, after any dump has read them
                        cmd_image_barrier(
                            gcmd,
                            layout_barrier(
                                gring.image, VK_IMAGE_ASPECT_COLOR_BIT, glast, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                glast == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ? VK_PIPELINE_STAGE_2_COPY_BIT
                                                                              : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                glast == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ? VK_ACCESS_2_TRANSFER_READ_BIT
                                                                              : VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
                        draw_hud(gcmd, gring.image, tw, th, g_ring_idx);
                        glast = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    if (glast != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                        cmd_image_barrier(
                            gcmd,
                            layout_barrier(
                                gring.image, VK_IMAGE_ASPECT_COLOR_BIT, glast, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                glast == VK_IMAGE_LAYOUT_GENERAL ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                                                                 : (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                                                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT),
                                glast == VK_IMAGE_LAYOUT_GENERAL
                                    ? VK_ACCESS_2_MEMORY_WRITE_BIT
                                    : (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0));
                    }
                    if (ui_probe)
                        ui_probe->sample(gcmd, AnrUiProbe::after(g), gring.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         fg_sub_x, fg_sub_y, fg_sub_w, fg_sub_h);
                    if (g == 1 && iface_on && present_->test_reuse_interface)
                        present_->test_reuse_interface(gcmd);
                    if (const uint32_t s = gbr.stamp(GpuRun::None, 0, 0); s != UINT32_MAX)
                        gbr.write(gcmd, s);
                    vkEndCommandBuffer(gcmd);

                    uint64_t g_vk_serial = 0;
                    {
                        QueueCommit commit(*this, 0);
                        const uint64_t g_ticket = commit.allocate_ticket();
                        g_vk_serial = commit.vk_serial();
                        stamp_present_cb(gcmd, g_vk_serial);
                        gbr.set_ticket(g_ticket);
                        TL_FLOW_OUT(submit, "submission", g_ticket);
                        commit.post_and_publish([&] {
                            post_ring_write(gcmd, g_vk_serial, ll_present_id, /*ll_oob=*/true, gbr.post_tsc(),
                                            g_ticket);
                        });
                        {
                            const uint64_t present_pass_mask[4]{};
                            record_peer_batch_meta_locked(0, g_vk_serial, present_pass_mask,
                                                          /*has_unknown_pass=*/present_reads_aliased,
                                                          /*may_read_images=*/present_reads_aliased,
                                                          /*may_access_buffers=*/false);
                        }
                        present_->last_q0_serial = std::max(present_->last_q0_serial, g_vk_serial);
                        if (g == 1) {
                            fg_backbuffer_ready = true;
                            if (src_transitioned_in_fg)
                                stamp_image_writer_frontier(src, 0, g_vk_serial, true);
                            src->initialized.store(true, std::memory_order_release);
                            src->published_to_gpu.store(true, std::memory_order_release);
                            src->newly_created_unpublished.store(false, std::memory_order_release);
                        }
                        Retire gentry = completion_.acquire_retire();
                        gentry.serial = g_ticket;
                        gentry.exec_ticket = g_ticket;
                        gentry.lane = 0;
                        gentry.lane_fence_target = true;
                        if (__builtin_expect(checking_mode(), 0))
                            gentry.exec_frame = cur_frame;
                        gentry.brackets = gbr.finish();
                        if (g == 1) {
                            src->retain();
                            gentry.release_objects.push_back(src);
                        }
                        if (iface_on && (g == 1 || !frozen_ui)) { // G1 copies the title image
                            iface_img->retain();
                            gentry.release_objects.push_back(iface_img);
                        }
                        // Pin the whole FG bundle + captures until this q0 submission completes.
                        gentry.callbacks.push_back(
                            [b = fg_bundle, d = fg_depth_ref, m = fg_mv_ref, hl = fg_hudless_ref, fg = amd_lease, ui = frozen_ui] {});
                        // Pin probe storage even if a later slot or the real present fails.
                        if (ui_probe) gentry.callbacks.push_back([ui_probe] {});
                        if (gen_dump_slot != UINT32_MAX) {
                            const bool bgra = active_ring_format == VK_FORMAT_B8G8R8A8_UNORM ||
                                              active_ring_format == VK_FORMAT_B8G8R8A8_SRGB;
                            gentry.callbacks.push_back(
                                [this, dslot = gen_dump_slot, cur_frame, tw, th, bgra, g, dir = dump_dir,
                                 fmt = active_ring_format] {
                                    enqueue_async_dump({dslot, cur_frame, tw, th, bgra, true, false, dir, g,
                                                        false, false, fmt});
                                });
                        }
                        commit.finish_and_unlock(std::move(gentry));
                    }

                    if (g == 1 && config_.anr_worker) {
                        const unsigned bit = 1u << unsigned(snapshot_state);
                        if (!(frame_dump_->anr_snapshot_reported & bit)) {
                            frame_dump_->anr_snapshot_reported |= bit;
                            constexpr const char* reasons[] = {"copied", "no_plane", "no_view", "no_transfer_src",
                                                               "multisample", "allocation"};
                            DIAG_ALWAYS(gpu_present_info,
                                        "what=anr_ui_snapshot state=%s reason=%s frame=%llu size=%ux%u format=%u "
                                        "usage=0x%x samples=%u picture=%ux%u pos=%u,%u guide=%s probe=%u",
                                        frozen_ui ? "used" : "skipped", reasons[unsigned(snapshot_state)],
                                        static_cast<unsigned long long>(cur_frame), iface_img ? iface_img->width : 0,
                                        iface_img ? iface_img->height : 0, iface_img ? unsigned(iface_img->format) : 0,
                                        iface_img ? iface_img->usage : 0, iface_img ? iface_img->samples : 0,
                                        color_w, color_h, fg_sub_x, fg_sub_y,
                                        fg_eval.hudless.image == fg_eval.backbuffer.image ? "same_scene" :
                                        fg_eval.hudless.valid() ? "capture" : "backbuffer_fallback", unsigned(bool(ui_probe)));
                        }
                    }
                    DisplayItem gitem{};
                    gitem.ring_slot = g_ring_idx;
                    gitem.width = tw;
                    gitem.height = th;
                    gitem.format = active_ring_format;
                    gitem.ring_color_space = ring_cs;
                    gitem.write_q0_serial = g_vk_serial;
                    gitem.frame = cur_frame;
                    gitem.ll_present_id = ll_present_id;
                    gitem.color_space = req.color_space;
                    gitem.is_generated = true;
                    gitem.fg_gen_index = g;
                    if (g == 1 && config_.display.fg_pacing)
                        gitem.fg_produced_ns = now_monotonic_ns();
                    gitem.fg_burst_size = 1u + dlss_fg_multi_frame_count_;
                    gitem.sync_readback = gen_sync_rb;
                    gitem.staging_offset = gen_staging_off;
                    gitem.staging_bytes = rb_bytes;
                    gitem.dump_numbered = dump_numbered;
                    gitem.dump_dir = dump_dir;
                    push_display_item(std::move(gitem));

                    ++fg_gen_emitted;
                    ++dlss_->fg_window_generated;
                    present_->generated_presented.fetch_add(1, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> sl(stats_mutex_);
                        ++stats_.fg_generated_frames;
                    }
                }
            }
        }
    }

    if (fg_eligible) {
        feature_use_.fg_eligible_frames.fetch_add(1, std::memory_order_relaxed);
        if (fg_gen_emitted > 0)
            feature_use_.fg_generating_frames.fetch_add(1, std::memory_order_relaxed);
    }

    // Real frame: take one reserved ring slot and immediately release any unused FG slots.
    const uint32_t real_ring_idx = pop_reserved_slot();
    if (!payload->reserved_slots.empty()) {
        release_ring_slots(payload->reserved_slots);
        payload->reserved_slots.clear();
    }
    if (real_ring_idx == UINT32_MAX ||
        !ensure_present_ring_image(real_ring_idx, tw, th, active_ring_format, /*need_storage=*/ring_uses_fg_format)) {
        if (real_ring_idx != UINT32_MAX)
            release_ring_slot(real_ring_idx);
        fail_produce(kE_FAIL);
        return;
    }
    PresentRingSlot& ring = present_->ring[real_ring_idx];
    VkCommandBuffer cmd = take_present_cb();
    if (!cmd) {
        release_ring_slot(real_ring_idx);
        fail_produce(kE_FAIL);
        return;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    debug_labels_.begin(cmd, "present f%llu", (unsigned long long)cur_frame);
    bool stamp_metrics = false;
    if (profile_.metrics.last_us.load(std::memory_order_relaxed) >=
            profile_.metrics.next_sample_us.load(std::memory_order_relaxed) &&
        !profile_.metrics.stamp_reserved.exchange(true, std::memory_order_acq_rel)) {
        stamp_metrics = true;
    }
    if (stamp_metrics && profile_.metrics.pool)
        vkCmdResetQueryPool(cmd, profile_.metrics.pool, 0, 1);
    GpuTimeline::Batch pbr = gpu_timeline_.begin(2, 0, 0, diag::tl::now());
    if (const uint32_t s = pbr.stamp(GpuRun::Present, uint32_t(present_frame), 0); s != UINT32_MAX)
        pbr.write(cmd, s);

    bool src_transitioned_in_main = false;
    bool ring_seeded_general = false;
    if (fg_reset_seed_only && fg_bundle && fg_bundle->ready() && fg_bb && fg_bb->image != VK_NULL_HANDLE &&
        fg_bb->width == color_w && fg_bb->height == color_h && ring.has_storage && ring.view != VK_NULL_HANDLE) {
        blit_src_to_fg_backbuffer(cmd, src_transitioned_in_main);

        // Use the real frame's ring image as throwaway `output_interpolated` during reset-seed evaluation, then
        // immediately overwrite `ring.image` with the real frame below (eliminates `fg_interp_outputs_`).
        cmd_image_barrier(cmd, layout_barrier(ring.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                              VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                              VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT));

        fg_eval.multi_frame_index = 1;
        fg_eval.output_interpolated = ring.as_dlss_resource();
        if (!fg_eval.manage_barriers) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
        }
        std::string seed_err;
        if (interpolate(cmd, seed_err)) {
            if (!fg_eval.manage_barriers) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                     &mb, 0, nullptr, 0, nullptr);
            }
            fg_backbuffer_ready = true;
            ring_seeded_general = true;
        } else {
            char quoted[768];
            DIAG(gpu_dlss_failed, "type=evaluate_fg_seed text=%s",
                 diag::quote(quoted, sizeof quoted, seed_err.c_str()));
            dlss_->fg_needs_reset.store(true, std::memory_order_release);
            ring_seeded_general = true;
        }
    }

    const bool use_fg_backbuffer =
        fg_backbuffer_ready && fg_bb && fg_bb->image != VK_NULL_HANDLE && fg_bb->width == color_w && fg_bb->height == color_h;
    VkImage real_src_image = use_fg_backbuffer ? fg_bb->image : src->image;
    VkImageAspectFlags real_src_aspects = use_fg_backbuffer ? VK_IMAGE_ASPECT_COLOR_BIT : src->aspects;
    const VkFormat real_src_format = use_fg_backbuffer ? fg_bb->format : src->format;
    const uint32_t real_src_w = use_fg_backbuffer ? fg_bb->width : src->width;
    const uint32_t real_src_h = use_fg_backbuffer ? fg_bb->height : src->height;
    const bool main_src_from_undef =
        !use_fg_backbuffer && !src_transitioned_in_main && !src->initialized.load(std::memory_order_acquire);
    if (main_src_from_undef)
        src_transitioned_in_main = true;
    VkImageLayout real_src_from = main_src_from_undef ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;

    const int32_t src_x0 = use_fg_backbuffer ? 0 : clamped_src_rect.left;
    const int32_t src_y0 = use_fg_backbuffer ? 0 : clamped_src_rect.top;
    const int32_t src_x1 = use_fg_backbuffer ? int32_t(color_w) : clamped_src_rect.right;
    const int32_t src_y1 = use_fg_backbuffer ? int32_t(color_h) : clamped_src_rect.bottom;
    const bool already_placed = use_fg_backbuffer && !cropped;
    const int32_t dst_x0 = already_placed ? 0 : dst_r.x0;
    const int32_t dst_y0 = already_placed ? 0 : dst_r.y0;
    const int32_t dst_x1 = already_placed ? int32_t(tw) : dst_r.x1;
    const int32_t dst_y1 = already_placed ? int32_t(th) : dst_r.y1;
    const int32_t src_w = src_x1 - src_x0;
    const int32_t src_h = src_y1 - src_y0;
    const int32_t dst_w = dst_x1 - dst_x0;
    const int32_t dst_h = dst_y1 - dst_y0;
    if (config_.on_present_viewport && tw > 0 && th > 0 && dst_r.x1 > dst_r.x0 && dst_r.y1 > dst_r.y0) {
        const uint32_t content_w = uint32_t(clamped_src_rect.right - clamped_src_rect.left);
        const uint32_t content_h = uint32_t(clamped_src_rect.bottom - clamped_src_rect.top);
        const float vx0 = float(dst_r.x0) / float(tw);
        const float vy0 = float(dst_r.y0) / float(th);
        const float vw = float(dst_r.x1 - dst_r.x0) / float(tw);
        const float vh = float(dst_r.y1 - dst_r.y0) / float(th);
        if (content_w > 0 && content_h > 0 &&
            (content_w != present_->last_vp_src_w || content_h != present_->last_vp_src_h ||
             vx0 != present_->last_vp_x0 || vy0 != present_->last_vp_y0 || vw != present_->last_vp_w ||
             vh != present_->last_vp_h)) {
            present_->last_vp_src_w = content_w;
            present_->last_vp_src_h = content_h;
            present_->last_vp_x0 = vx0;
            present_->last_vp_y0 = vy0;
            present_->last_vp_w = vw;
            present_->last_vp_h = vh;
            config_.on_present_viewport(content_w, content_h, vx0, vy0, vw, vh);
        }
    }
    const bool need_border_clear = !already_placed && fg_need_border_clear &&
                                   ((surface_ && full_dst) || (use_fg_backbuffer && cropped));
    const bool use_direct_copy = (real_src_format == active_ring_format) && src_w > 0 && src_h > 0 && src_w == dst_w &&
                                 src_h == dst_h && src_x0 >= 0 && src_y0 >= 0 && uint32_t(src_x1) <= real_src_w &&
                                 uint32_t(src_y1) <= real_src_h && dst_x0 >= 0 && dst_y0 >= 0 &&
                                 uint32_t(dst_x1) <= tw && uint32_t(dst_y1) <= th;

    const bool check_health_float_src = check_health && !use_fg_backbuffer && is_float_health_format(src->format);
    uint32_t float_health_slot = UINT32_MAX;
    uint64_t float_health_bytes = 0;
    if (__builtin_expect(check_health_float_src, 0)) {
        const uint32_t bpp = frame_health_format_bpp(src->format);
        const uint64_t hbytes = uint64_t(src->width) * src->height * bpp;
        if (bpp && hbytes &&
            acquire_ring_buf(frame_dump_->health_ring, FrameDumpState::kHealthRingSlots, frame_dump_->health_cursor,
                             hbytes, float_health_slot)) {
            float_health_bytes = hbytes;
        }
    }

    const bool want_sanity_color = __builtin_expect(render_sanity_sentinel_.enabled(), 0) &&
                                   render_sanity_sentinel_.should_check_frame(present_frame);
    const VkPipelineStageFlags2 xfer_stage =
        use_direct_copy ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_BLIT_BIT;
    const bool src_needs_copy_stage = float_health_slot != UINT32_MAX || (want_sanity_color && !use_fg_backbuffer);
    VkImageMemoryBarrier2 pre[2];
    pre[0] = layout_barrier(real_src_image, real_src_aspects, real_src_from, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            src_needs_copy_stage ? (xfer_stage | VK_PIPELINE_STAGE_2_COPY_BIT) : xfer_stage,
                            VK_ACCESS_2_TRANSFER_READ_BIT);
    pre[1] = layout_barrier(
        ring.image, VK_IMAGE_ASPECT_COLOR_BIT,
        ring_seeded_general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ring_seeded_general ? VK_ACCESS_2_MEMORY_WRITE_BIT : 0,
        need_border_clear ? VK_PIPELINE_STAGE_2_CLEAR_BIT : xfer_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);
    if (need_border_clear) {
        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange crange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, ring.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &crange);
        cmd_image_barrier(cmd,
                          layout_barrier(ring.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                         VK_ACCESS_2_TRANSFER_WRITE_BIT, xfer_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    }
    if (__builtin_expect(float_health_slot != UINT32_MAX, 0)) {
        VkBufferImageCopy hreg{};
        hreg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        hreg.imageExtent = {src->width, src->height, 1};
        vkCmdCopyImageToBuffer(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL,
                               frame_dump_->health_ring[float_health_slot].buffer, 1, &hreg);
        cmd_copy_to_host_barrier(cmd);
    }
    uint32_t sanity_color_slot = UINT32_MAX;
    if (__builtin_expect(want_sanity_color, 0)) {
        sanity_color_slot = render_sanity_sentinel_.try_record_present_color(
            cmd, present_frame, src, req.src_rect.left, req.src_rect.top, req.src_rect.right, req.src_rect.bottom,
            /*emit_src_barrier=*/use_fg_backbuffer);
    }
    if (use_direct_copy) {
        VkImageCopy2 copy{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
        copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.srcOffset = {src_x0, src_y0, 0};
        copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.dstOffset = {dst_x0, dst_y0, 0};
        copy.extent = {uint32_t(src_w), uint32_t(src_h), 1};
        VkCopyImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
        ci.srcImage = real_src_image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ci.dstImage = ring.image;
        ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ci.regionCount = 1;
        ci.pRegions = &copy;
        vkCmdCopyImage2(cmd, &ci);
    } else {
        VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {src_x0, src_y0, 0};
        blit.srcOffsets[1] = {src_x1, src_y1, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {dst_x0, dst_y0, 0};
        blit.dstOffsets[1] = {dst_x1, dst_y1, 1};
        VkBlitImageInfo2 bl{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        bl.srcImage = real_src_image;
        bl.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        bl.dstImage = ring.image;
        bl.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bl.regionCount = 1;
        bl.pRegions = &blit;
        bl.filter = (src_w == dst_w && src_h == dst_h) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        vkCmdBlitImage2(cmd, &bl);
    }
    if (iface_on) { // the interface over the picture, before any readback of it
        if (ui_probe)
            ui_probe->sample(cmd, AnrUiProbe::RealPlane, frozen_ui->image, VK_IMAGE_LAYOUT_GENERAL,
                             0, 0, iface.width, iface.height);
        draw_interface(cmd, ring, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    if (present_overlay)
        present_overlay(cmd, ring.image, active_ring_format, tw, th, real_ring_idx);

    bool did_sync_readback = false;
    const uint64_t real_staging_off = rb_bytes * uint64_t(fg_gen_emitted);
    uint32_t async_dump_slot = UINT32_MAX;
    VkBuffer copy_dst = VK_NULL_HANDLE;
    const bool need_async_target_copy =
        readback_4bpp_ok &&
        (dump_this_frame || !screenshot_path.empty() || (check_health && !check_health_float_src)) && !sync_readback;
    if (readback_4bpp_ok && sync_readback && ensure_staging(real_staging_off + rb_bytes)) {
        copy_dst = frame_dump_->staging_buf;
        did_sync_readback = true;
    } else if (need_async_target_copy) {
        copy_dst = acquire_ring_buf(frame_dump_->dump_ring, FrameDumpState::kDumpRingSlots, frame_dump_->dump_cursor,
                                    rb_bytes, async_dump_slot);
    }
    if (!screenshot_path.empty() && copy_dst == VK_NULL_HANDLE) {
        // No read-back for this picture (a 16-bit float ring, or no staging memory): the waiting photo ends now.
        DIAG(gpu_present_info, "what=screenshot_refused format=%d staging=%d", int(active_ring_format),
             readback_4bpp_ok ? 0 : 1);
        finish_screenshot(screenshot_path, false);
        screenshot_path.clear();
    }
    // The paper white an HDR10 photo is tone mapped with (0: SDR, written as is).
    const float screenshot_pq_white =
        (!screenshot_path.empty() && ring_cs == VK_COLOR_SPACE_HDR10_ST2084_EXT)
            ? std::max(display_hdr_state().paper_white_nits, 1.0f)
            : 0.0f;
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (copy_dst != VK_NULL_HANDLE) {
        cmd_image_barrier(cmd, layout_barrier(ring.image, VK_IMAGE_ASPECT_COLOR_BIT, last,
                                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                              VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
        VkBufferImageCopy region{};
        region.bufferOffset = did_sync_readback ? real_staging_off : 0ull;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {tw, th, 1};
        vkCmdCopyImageToBuffer(cmd, ring.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_dst, 1, &region);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    if (present_hud) { // drawn after dump/capture copies have read the picture
        if (last != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            cmd_image_barrier(cmd, layout_barrier(ring.image, VK_IMAGE_ASPECT_COLOR_BIT, last,
                                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                                                  VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                                  VK_ACCESS_2_TRANSFER_WRITE_BIT));
        }
        draw_hud(cmd, ring.image, tw, th, real_ring_idx);
        last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    }
    cmd_image_barrier(
        cmd, layout_barrier(ring.image, VK_IMAGE_ASPECT_COLOR_BIT, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0));
    if (ui_probe)
        ui_probe->sample(cmd, AnrUiProbe::Real, ring.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         fg_sub_x, fg_sub_y, fg_sub_w, fg_sub_h);
    if (stamp_metrics && profile_.metrics.pool) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, profile_.metrics.pool, 0);
        vkCmdCopyQueryPoolResults(cmd, profile_.metrics.pool, 0, 1, profile_.metrics.readback_buf, 0, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        cmd_copy_to_host_barrier(cmd);
    }
    if (const uint32_t s = pbr.stamp(GpuRun::None, 0, 0); s != UINT32_MAX)
        pbr.write(cmd, s);
    debug_labels_.end(cmd);
    vkEndCommandBuffer(cmd);

    uint64_t vk_serial = 0;
    {
        QueueCommit commit(*this, 0);
        const uint64_t ticket = commit.allocate_ticket();
        vk_serial = commit.vk_serial();
        stamp_present_cb(cmd, vk_serial);
        pbr.set_ticket(ticket);
        pbr.set_present(present_frame, payload->last_exec_ticket);
        TL_FLOW_OUT(submit, "submission", ticket);
        commit.post_and_publish(
            [&] { post_ring_write(cmd, vk_serial, ll_present_id, /*ll_oob=*/false, pbr.post_tsc(), ticket); });
        {
            const uint64_t present_pass_mask[4]{};
            record_peer_batch_meta_locked(0, vk_serial, present_pass_mask, /*has_unknown_pass=*/present_reads_aliased,
                                          /*may_read_images=*/present_reads_aliased, /*may_access_buffers=*/false);
        }
        present_->last_q0_serial = vk_serial;
        for (uint32_t q = 1; q < kMaxQueues; ++q)
            present_->last_peer_serial[q] = q_submitted_[q].load(std::memory_order_acquire);
        present_posted_frame_.store(present_frame, std::memory_order_release);
        note_native_slot_frame();
        // PRESENT-1: Stamp q0 writer serial BEFORE publishing initialized=true so peer-queue Map readbacks wait on
        // PresentX's UNDEFINED -> GENERAL layout transition.
        if (src_transitioned_in_main)
            stamp_image_writer_frontier(src, 0, vk_serial, true);
        src->initialized.store(true, std::memory_order_release);
        src->published_to_gpu.store(true, std::memory_order_release);
        src->newly_created_unpublished.store(false, std::memory_order_release);

        Retire entry = completion_.acquire_retire();
        entry.serial = ticket;
        entry.exec_ticket = ticket;
        entry.lane = 0;
        entry.lane_fence_target = true;
        if (__builtin_expect(checking_mode(), 0))
            entry.exec_frame = cur_frame;
        entry.brackets = pbr.finish();
        src->retain(); // the blit reads it until this q0 submission completes
        entry.release_objects.push_back(src);
        if (iface_on && !frozen_ui) { // no generated frames or no copy support
            iface_img->retain();
            entry.release_objects.push_back(iface_img);
        }
        if (use_fg_backbuffer || ring_seeded_general || frozen_ui) {
            entry.callbacks.push_back([b = fg_bundle, d = fg_depth_ref, m = fg_mv_ref, hl = fg_hudless_ref,
                                       fg = amd_lease, ui = frozen_ui] {});
        }
        if (ui_probe) {
            entry.callbacks.push_back([ui_probe, cur_frame, fg_gen_emitted, active_ring_format] {
                ui_probe->report(cur_frame, fg_gen_emitted, active_ring_format);
            });
        }
        nvperf_.on_present(present_frame, busy_base);
        if (float_health_slot != UINT32_MAX && !did_sync_readback) {
            const uint32_t hw = src->width;
            const uint32_t hh = src->height;
            const VkFormat hfmt = src->format;
            entry.callbacks.push_back([this, hslot = float_health_slot, cur_frame, hw, hh, hfmt] {
                enqueue_async_dump({hslot,
                                    cur_frame,
                                    hw,
                                    hh,
                                    false,
                                    false,
                                    false,
                                    {},
                                    0,
                                    /*check_health=*/true,
                                    /*from_health_ring=*/true,
                                    hfmt});
            });
            float_health_slot = UINT32_MAX;
        }
        if (__builtin_expect(sanity_color_slot != UINT32_MAX, 0)) {
            entry.callbacks.push_back(
                [this, sslot = sanity_color_slot] { render_sanity_sentinel_.on_color_copy_completed(sslot); });
            sanity_color_slot = UINT32_MAX;
        }
        if (async_dump_slot != UINT32_MAX) {
            const bool bgra =
                active_ring_format == VK_FORMAT_B8G8R8A8_UNORM || active_ring_format == VK_FORMAT_B8G8R8A8_SRGB;
            const bool async_check_health = check_health && float_health_slot == UINT32_MAX && !check_health_float_src;
            const std::string async_dir = dump_this_frame ? dump_dir : std::string{};
            entry.callbacks.push_back([this, dslot = async_dump_slot, cur_frame, tw, th, bgra, dump_numbered,
                                       dump_latest, dir = async_dir, async_check_health, async_fmt = active_ring_format,
                                       png = screenshot_path, png_white = screenshot_pq_white] {
                enqueue_async_dump({dslot, cur_frame, tw, th, bgra, dump_numbered, dump_latest, dir, 0,
                                    async_check_health, false, async_fmt, png, png_white});
            });
        }
        commit.finish_and_unlock(std::move(entry));
    }

    // Retire now owns `src` (and the interface plane); drop enqueue's references before handing off to gfx_present.
    release_produce_state();

    DisplayItem item{};
    item.payload = payload;
    item.ring_slot = real_ring_idx;
    item.width = tw;
    item.height = th;
    item.format = active_ring_format;
    item.ring_color_space = ring_cs;
    item.write_q0_serial = vk_serial;
    item.frame = cur_frame;
    item.ll_present_id = ll_present_id;
    item.anti_lag_id = payload->anti_lag_id;
    item.color_space = req.color_space;
    item.is_generated = false;
    item.fg_gen_index = 0;
    item.fg_burst_size = fg_gen_emitted > 0 ? (1u + fg_gen_emitted) : 0u;
    item.fg_have_frame = fg_have_frame;
    item.fg_reset_or_skipped = fg_reset_or_skipped;
    item.stamp_metrics = stamp_metrics;
    item.sync_readback = did_sync_readback;
    item.staging_offset = real_staging_off;
    item.staging_bytes = rb_bytes;
    item.float_health_slot = did_sync_readback ? float_health_slot : UINT32_MAX;
    item.float_health_bytes = float_health_bytes;
    item.float_health_format = src->format;
    item.float_health_w = src->width;
    item.float_health_h = src->height;
    item.check_health = check_health;
    item.dump_numbered = dump_numbered;
    item.dump_latest = dump_latest;
    item.dump_dir = dump_dir;
    item.screenshot_path = std::move(screenshot_path);
    push_display_item(std::move(item));

    if (dlss_fg_active_) {
        const uint64_t now_ns = now_monotonic_ns();
        if (dlss_->fg_window_start_ns == 0)
            dlss_->fg_window_start_ns = now_ns;
        ++dlss_->fg_window_real;
        if (now_ns - dlss_->fg_window_start_ns >= 5'000'000'000ull) {
            const double secs = double(now_ns - dlss_->fg_window_start_ns) * 1e-9;
            const uint64_t disp = dlss_->fg_window_real + dlss_->fg_window_generated;
            DIAG_ALWAYS(gpu_dlss_status,
                        "what=fg_frames mode=%s count=%u rendered_fps=%.2f real=%llu "
                        "displayed_fps=%.2f total=%llu generated=%llu skipped=%llu window_s=%.3f",
                        dlss_fg_mode_name(config_.dlss_fg_mode), dlss_fg_multi_frame_count_,
                        double(dlss_->fg_window_real) / secs, static_cast<unsigned long long>(dlss_->fg_window_real),
                        double(disp) / secs, static_cast<unsigned long long>(disp),
                        static_cast<unsigned long long>(dlss_->fg_window_generated),
                        static_cast<unsigned long long>(dlss_->fg_window_skipped), secs);
            dlss_->fg_window_start_ns = now_ns;
            dlss_->fg_window_real = 0;
            dlss_->fg_window_generated = 0;
            dlss_->fg_window_skipped = 0;
        }
    }
}

} // namespace host::gfx
