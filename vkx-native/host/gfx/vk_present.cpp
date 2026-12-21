#include "diag/diag.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "gfx/frame_capture_internal.h"
#include "gfx/gfx_auditor.h"
#include "gfx/memory/gpu_wait.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_internal.h"
#include "gfx/vk_submit_internal.h"
#include "os/thread.h"
#include "threads/guest_thread.h"

namespace host::gfx {

using namespace vk_submit_detail;

void VkDeviceContext::set_present_test_hooks(std::function<void()> after_acquire, VkResult forced_result) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->test_after_acquire = std::move(after_acquire);
    present_->test_present_result = forced_result;
}

void VkDeviceContext::set_present_submit_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->test_submit_hook = std::move(hook);
}

void VkDeviceContext::set_present_inflight_wait_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->test_inflight_wait_hook = std::move(hook);
}

void VkDeviceContext::set_present_recreate_wait_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->test_recreate_wait_hook = std::move(hook);
}

void VkDeviceContext::set_present_metering_probe_for_test(bool force_enable,
                                                          std::function<void(const PresentMeteringProbe&)> hook,
                                                          bool abort_before_g1) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->test_metering_probe = force_enable;
    present_->test_metering_hook = std::move(hook);
    present_->test_fg_abort_before_g1 = abort_before_g1;
    if (!force_enable) {
        dlss_->fg_metering_active = false;
        present_metering_disabled_.store(false, std::memory_order_release);
    }
}

void VkDeviceContext::set_run_now_hooks_for_test(std::function<void()> on_submitter,
                                                 std::function<void()> before_wait) {
    std::lock_guard<std::mutex> lk(present_->run_now_hook_mutex);
    present_->test_run_now_submit_hook = std::move(on_submitter);
    present_->test_run_now_wait_hook = std::move(before_wait);
}

void VkDeviceContext::set_present_feedback(PresentFeedback feedback) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->feedback = std::move(feedback);
}

void VkDeviceContext::set_present_unaimed_callback(std::function<void(uint64_t id)> cb) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->unaimed_cb = std::move(cb);
}

void VkDeviceContext::set_present_overlay(PresentOverlay overlay) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->overlay = std::move(overlay);
}

void VkDeviceContext::set_present_hud(PresentHudSource source) {
    std::lock_guard<std::mutex> plock(present_->config_mutex);
    present_->hud = std::move(source);
    if (present_->hud)
        present_->hud_ever_used.store(true, std::memory_order_release);
}

vk_detail::PresentPayload::~PresentPayload() {
    if (owner && !reserved_slots.empty())
        owner->release_ring_slots(reserved_slots);
    reserved_slots.clear();
    if (source_ref)
        source_ref->release();
    if (interface_ref)
        interface_ref->release();
}

void VkDeviceContext::init_present_ring_locked() {
    if (present_->ring_capacity != 0)
        return;
    present_->ring_capacity = desired_present_ring_capacity();
    present_->free_ring_slots.clear();
    present_->free_ring_slots.reserve(present_->ring_capacity);
    for (uint32_t i = present_->ring_capacity; i > 0; --i)
        present_->free_ring_slots.push_back(i - 1u);
}

bool VkDeviceContext::reserve_ring_slots_locked(uint32_t count, std::vector<uint32_t>& out) {
    init_present_ring_locked();
    if (count == 0 || present_->free_ring_slots.size() < count)
        return false;
    out.clear();
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        out.push_back(present_->free_ring_slots.back());
        present_->free_ring_slots.pop_back();
    }
    return true;
}

void VkDeviceContext::release_ring_slots(std::span<const uint32_t> slots) noexcept {
    if (slots.empty())
        return;
    {
        std::lock_guard<std::mutex> lk(present_->ring_mutex);
        if (present_->ring_capacity != 0)
            for (uint32_t idx : slots)
                if (idx < kMaxPresentRingSlots)
                    present_->free_ring_slots.push_back(idx);
    }
    present_->ring_cv.notify_all();
}

void VkDeviceContext::destroy_ring_slot(PresentRingSlot& slot) noexcept {
    if (slot.view != VK_NULL_HANDLE)
        vkDestroyImageView(device_, slot.view, nullptr);
    if (slot.attachment_view != VK_NULL_HANDLE)
        vkDestroyImageView(device_, slot.attachment_view, nullptr);
    if (slot.image != VK_NULL_HANDLE)
        vkDestroyImage(device_, slot.image, nullptr);
    if (slot.memory != VK_NULL_HANDLE)
        gpu_memory_.card().free(slot.memory);
    slot = {};
}

bool VkDeviceContext::ensure_present_ring_image(uint32_t idx, uint32_t w, uint32_t h, VkFormat fmt, bool need_storage) {
    if (idx >= kMaxPresentRingSlots || w == 0 || h == 0 || fmt == VK_FORMAT_UNDEFINED)
        return false;
    auto drain_retired_hud_images_if_q0_idle = [&] {
        const uint64_t last_q0 = present_->last_q0_serial;
        const bool q0_idle = (last_q0 == 0 || device_lost_.load(std::memory_order_acquire) ||
                              q_completed_[0].load(std::memory_order_acquire) >= last_q0);
        if (!q0_idle)
            return false;
        std::vector<VkImage> stale_images;
        {
            std::lock_guard<std::mutex> lk(present_->retired_hud_images_mutex);
            stale_images.swap(present_->retired_hud_images);
        }
        if (!stale_images.empty()) {
            present_->perf_hud_draw.drop_views(device_);
            for (VkImage img : stale_images)
                if (img != VK_NULL_HANDLE)
                    vkDestroyImage(device_, img, nullptr);
        }
        return true;
    };

    PresentRingSlot& slot = present_->ring[idx];
    if (slot.image != VK_NULL_HANDLE && slot.width == w && slot.height == h && slot.format == fmt &&
        slot.has_storage == need_storage && (!need_storage || slot.view != VK_NULL_HANDLE)) {
        if (__builtin_expect(present_->hud_ever_used.load(std::memory_order_relaxed), 0))
            (void)drain_retired_hud_images_if_q0_idle();
        return true;
    }

    // Detach the old slot before creating the replacement so the old VkImage handle remains live during
    // vkCreateImage (guaranteeing a distinct handle) and retire it asynchronously via q0 Retire callbacks instead of
    // synchronously stalling gfx_submit on `last_q0_serial`.
    PresentRingSlot old_slot = slot;
    slot = {};
    const uint64_t retire_serial = present_->last_q0_serial;
    struct RetireOldSlotGuard {
        VkDeviceContext* ctx;
        PresentRingSlot old_slot;
        uint64_t retire_serial;
        ~RetireOldSlotGuard() {
            if (old_slot.image == VK_NULL_HANDLE && old_slot.view == VK_NULL_HANDLE &&
                old_slot.memory == VK_NULL_HANDLE) {
                return;
            }
            const bool q0_idle = (retire_serial == 0 || ctx->device_lost_.load(std::memory_order_acquire) ||
                                  ctx->q_completed_[0].load(std::memory_order_acquire) >= retire_serial);
            if (q0_idle) {
                ctx->present_->perf_hud_draw.drop_views(ctx->device_);
                std::vector<VkImage> stale_images;
                {
                    std::lock_guard<std::mutex> lk(ctx->present_->retired_hud_images_mutex);
                    stale_images.swap(ctx->present_->retired_hud_images);
                }
                for (VkImage img : stale_images)
                    if (img != VK_NULL_HANDLE)
                        vkDestroyImage(ctx->device_, img, nullptr);
                ctx->destroy_ring_slot(old_slot);
                return;
            }
            std::function<void()> retire_cb = [ctx = this->ctx, old_slot = this->old_slot]() mutable {
                if (ctx->present_->hud_ever_used.load(std::memory_order_acquire)) {
                    // Free VRAM and storage view immediately; hold the bare VkImage handle until
                    // perf_hud_draw.drop_views() runs on an idle q0 or at shutdown so no future vkCreateImage can
                    // reuse the handle and match a stale entry in PerfHudDraw::views_.
                    if (old_slot.view != VK_NULL_HANDLE)
                        vkDestroyImageView(ctx->device_, old_slot.view, nullptr);
                    if (old_slot.attachment_view != VK_NULL_HANDLE)
                        vkDestroyImageView(ctx->device_, old_slot.attachment_view, nullptr);
                    if (old_slot.memory != VK_NULL_HANDLE)
                        ctx->gpu_memory_.card().free(old_slot.memory);
                    if (old_slot.image != VK_NULL_HANDLE) {
                        std::lock_guard<std::mutex> lk(ctx->present_->retired_hud_images_mutex);
                        ctx->present_->retired_hud_images.push_back(old_slot.image);
                    }
                    old_slot = {};
                } else {
                    ctx->destroy_ring_slot(old_slot);
                }
            };
            const bool async_ok = (os::process_id() == ctx->worker_pid_ && ctx->completion_thread_.joinable());
            if (!vk_present_detail::try_defer_on_q0_retire(ctx->completion_, retire_serial, ctx->q_completed_[0],
                                                           ctx->device_lost_, async_ok, retire_cb)) {
                if (retire_serial > 0 && !ctx->device_lost_.load(std::memory_order_acquire) &&
                    ctx->q_completed_[0].load(std::memory_order_acquire) < retire_serial) {
                    ctx->wait_queue_serial(0, retire_serial);
                }
                retire_cb();
            }
        }
    } retire_old_guard{this, old_slot, retire_serial};

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                (need_storage ? (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) : 0u);
    const uint32_t qfs[2] = {family_, present_family_};
    ici.sharingMode = (present_family_ != family_) ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    ici.queueFamilyIndexCount = (present_family_ != family_) ? 2u : 0u;
    ici.pQueueFamilyIndices = (present_family_ != family_) ? qfs : nullptr;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &slot.image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, slot.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        gpu_memory_.card().allocate(memory::MemClass::Target, ai, &slot.memory) != VK_SUCCESS ||
        vkBindImageMemory(device_, slot.image, slot.memory, 0) != VK_SUCCESS) {
        destroy_ring_slot(slot);
        return false;
    }
    if (need_storage) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = slot.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device_, &vi, nullptr, &slot.view) != VK_SUCCESS) {
            destroy_ring_slot(slot);
            return false;
        }
    }
    slot.width = w;
    slot.height = h;
    slot.format = fmt;
    slot.has_storage = need_storage;
    return true;
}

void VkDeviceContext::destroy_present_ring() {
    for (auto& slot : present_->ring)
        destroy_ring_slot(slot);
    std::vector<VkImage> stale_images;
    {
        std::lock_guard<std::mutex> lk(present_->retired_hud_images_mutex);
        stale_images.swap(present_->retired_hud_images);
    }
    for (VkImage img : stale_images)
        if (img != VK_NULL_HANDLE)
            vkDestroyImage(device_, img, nullptr);
    std::lock_guard<std::mutex> lk(present_->ring_mutex);
    present_->free_ring_slots.clear();
    present_->ring_capacity = 0;
}

int32_t VkDeviceContext::enqueue_present(const PresentRequest& req, std::function<PresentSchedule()> accept,
                                         PresentDoneCallback on_done, uint64_t* out_present_frame,
                                         std::function<void(uint64_t present_frame)> on_accepted,
                                         uint64_t* out_present_submit_seq) {
    if (out_present_frame)
        *out_present_frame = 0;
    if (out_present_submit_seq)
        *out_present_submit_seq = 0;
    if (device_lost_.load(std::memory_order_acquire) || submit_q_.stop_worker.load(std::memory_order_acquire))
        return kDxgiErrorDeviceRemoved;
    Image* src = req.source;
    if (!src || !(src->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(format_features(src->format) & VK_FORMAT_FEATURE_2_BLIT_SRC_BIT))
        return kDxgiErrorInvalidCall;

    const bool inline_worker = (os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
                                std::this_thread::get_id() == submit_q_.worker_thread.get_id());
    const uint32_t needed_slots =
        (dlss_fg_active_ && dlss_fg_multi_frame_count_ > 0) ? (1u + dlss_fg_multi_frame_count_) : 1u;
    std::vector<uint32_t> reserved_slots;
    {
        std::function<void()> inflight_wait_hook;
        if (!inline_worker) {
            std::lock_guard<std::mutex> cl(present_->config_mutex);
            inflight_wait_hook = present_->test_inflight_wait_hook;
        }
        std::unique_lock<std::mutex> rl(present_->ring_mutex);
        if (!reserve_ring_slots_locked(needed_slots, reserved_slots)) {
            if (!inline_worker && inflight_wait_hook) {
                rl.unlock();
                inflight_wait_hook();
                rl.lock();
            }
            if (!reserve_ring_slots_locked(needed_slots, reserved_slots)) {
                const GuestThread::WaitScope note("a free present output ring slot (ring full)",
                                                  present_->ring_capacity, diag::tl::Bucket::present);
                present_->ring_cv.wait(rl, [&] {
                    return device_lost_.load(std::memory_order_acquire) ||
                           submit_q_.stop_worker.load(std::memory_order_acquire) ||
                           reserve_ring_slots_locked(needed_slots, reserved_slots);
                });
            }
        }
    }
    if (device_lost_.load(std::memory_order_acquire) || submit_q_.stop_worker.load(std::memory_order_acquire) ||
        reserved_slots.size() != needed_slots) {
        release_ring_slots(reserved_slots);
        return kDxgiErrorDeviceRemoved;
    }

    const bool sync_rb = req.capture_readback || present_->auto_readback.load(std::memory_order_acquire);
    const bool wait_sync = inline_worker || sync_rb;
    struct SyncState {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        int32_t hr = kS_OK;
    };
    auto sync = wait_sync ? std::make_shared<SyncState>() : std::shared_ptr<SyncState>{};
    auto payload = std::make_shared<vk_detail::PresentPayload>();
    payload->owner = this;
    payload->reserved_slots = std::move(reserved_slots);
    uint64_t enqueued_present_frame = 0, enqueued_busy_base = UINT64_MAX;
    {
        std::lock_guard<std::mutex> el(present_->enqueue_mutex);
        if (device_lost_.load(std::memory_order_acquire) || submit_q_.stop_worker.load(std::memory_order_acquire))
            return kDxgiErrorDeviceRemoved;

        std::unique_lock<std::mutex> sq_lock(submit_q_.mutex, std::defer_lock);
        if (!inline_worker) {
            sq_lock.lock();
            wait_submit_queue_space_locked(sq_lock);
            if (device_lost_.load(std::memory_order_acquire) || submit_q_.stop_worker.load(std::memory_order_acquire))
                return kDxgiErrorDeviceRemoved;
        }

        const uint64_t cur_frame = profile_.frame.fetch_add(1, std::memory_order_acq_rel);
        wait_epoch_on_present(); // gate 56: peer serials submitted before the next frame
        const uint64_t present_frame = cur_frame + 1;
        const uint64_t draws = close_stats_.draws.load(std::memory_order_relaxed);
        if (profile_.busy_base == UINT64_MAX &&
            draws - profile_.draws_at_present >= vk_detail::FrameProfileState::kBusyDraws) {
            profile_.busy_base = present_frame;
            diag::tl::note_busy_frame(profile_.busy_base);
        }
        profile_.draws_at_present = draws;
        frame_capture_.on_present(present_frame, profile_.busy_base);
        if (__builtin_expect(profile_.gpu_op_on, 0)) {
            profile_.armed.store(is_profiled_frame(present_frame), std::memory_order_release);
            profile_.list_close_armed.store(is_profiled_list_close_frame(present_frame), std::memory_order_release);
        }

        payload->req = req;
        src->retain();
        payload->source_ref = src;
        if (req.interface_plane) {
            req.interface_plane->retain();
            payload->interface_ref = req.interface_plane;
        }
        payload->frame = cur_frame;
        payload->anti_lag_id = anti_lag_.claim();
        payload->busy_base = profile_.busy_base;
        payload->last_exec_ticket = profile_.last_execute_ticket.load(std::memory_order_acquire);
        payload->sync_readback = sync_rb;
        payload->accept = std::move(accept);
        payload->on_accepted = std::move(on_accepted);
        if (sync) {
            payload->on_done = [sync, cb = std::move(on_done)](int32_t r, bool sh, uint64_t ser) {
                if (cb)
                    cb(r, sh, ser);
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    sync->hr = r;
                    sync->done = true;
                }
                sync->cv.notify_all();
            };
        } else {
            payload->on_done = std::move(on_done);
        }
        enqueued_present_frame = present_frame;
        enqueued_busy_base = profile_.busy_base;
        if (out_present_frame)
            *out_present_frame = present_frame;

        SubmitOp op;
        op.kind = SubmitOp::Kind::Present;
        op.lane = 0;
        op.present = payload;
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (out_present_submit_seq)
            *out_present_submit_seq = op.submit_seq;
        if (__builtin_expect(checking_mode(), 0))
            note_present_enqueued_for_check(present_frame, op.submit_seq);
        if (inline_worker) {
            process_submit_op(op);
        } else {
            if ((submit_q_.parked_lanes.load(std::memory_order_acquire) & 1u) != 0)
                submit_q_.parked_wake_epoch.fetch_add(1, std::memory_order_release);
            submit_q_.queue.push_back(std::move(op));
            sq_lock.unlock();
            submit_q_.cv.notify_one();
        }
    }

    if (__builtin_expect(GfxAuditor::any_opt_in_enabled(), 0) && enqueued_present_frame != 0) {
        std::string dump_dir;
        {
            std::lock_guard<std::mutex> cl(present_->config_mutex);
            ensure_dump_config_locked();
            dump_dir = frame_dump_->dump_dir;
        }
        GfxAuditor::GuestPageReader reader;
        if (__builtin_expect(GfxAuditor::dump_textures_enabled(), 0)) {
            reader = [this](uint64_t va, uint64_t bytes, std::vector<uint8_t>& out) -> bool {
                if (!va || !bytes)
                    return false;
                out.resize(size_t(bytes));
                if (gpu_memory_.classification_of(va).arena_alias)
                    return gpu_memory_.try_read_alias_bytes(va, size_t(bytes), out.data());
                return frame_capture_detail::read_memory(va, out.data(), size_t(bytes));
            };
        }
        GfxAuditor::instance().on_present(enqueued_present_frame, enqueued_busy_base, reader, dump_dir);
    }
    if (auto obs = present_observer_.load(std::memory_order_acquire);
        __builtin_expect(obs != nullptr && enqueued_present_frame != 0, 0)) {
        obs(enqueued_present_frame);
    }

    if (sync) {
        const GuestThread::WaitScope note("the present readback to finish on the present worker", 0,
                                          diag::tl::Bucket::present);
        std::unique_lock<std::mutex> lk(sync->mu);
        sync->cv.wait(lk, [&] { return sync->done; });
        return sync->hr;
    }
    return kS_OK;
}

int32_t VkDeviceContext::present(const PresentRequest& req, bool* shown, const std::function<PresentSchedule()>& accept,
                                 uint64_t* out_present_q0_serial) {
    if (shown)
        *shown = false;
    if (out_present_q0_serial)
        *out_present_q0_serial = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false, res_shown = false;
    int32_t res_hr = kS_OK;
    uint64_t res_ser = 0;
    const int32_t enq_hr = enqueue_present(req, accept, [&](int32_t hr, bool sh, uint64_t ser) {
        {
            std::lock_guard<std::mutex> lk(mu);
            res_hr = hr;
            res_shown = sh;
            res_ser = ser;
            done = true;
        }
        cv.notify_one();
    });
    if (enq_hr != kS_OK && !done)
        return enq_hr;
    {
        const GuestThread::WaitScope note("the present to complete", 0, diag::tl::Bucket::present);
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return done; });
    }
    if (shown)
        *shown = res_shown;
    if (out_present_q0_serial)
        *out_present_q0_serial = res_ser;
    return res_hr;
}

// q0 already signals an ALL_COMMANDS timeline point for retirement. Waiting on the same point
// allows coalescing at the FIFO without extending this command pool's lifetime to a later job.
bool VkDeviceContext::run_synchronous(uint32_t q, const std::function<void(VkCommandBuffer)>& record,
                                      const uint64_t* writer_q_serial) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = family_;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(device_, &pci, nullptr, &pool) != VK_SUCCESS)
        return false;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.commandBufferCount = 1u;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const bool use_timeline = q == 0 && timelines_[0];
    bool ok = vkAllocateCommandBuffers(device_, &ai, &cmd) == VK_SUCCESS;
    ok = ok && (use_timeline || vkCreateFence(device_, &fci, nullptr, &fence) == VK_SUCCESS) &&
         vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
    // Its brackets (gpu_timeline.h), written into its buffer: q0 only, where a retire entry reads them; a peer
    // queue's is work no bracket covers.
    GpuTimeline::Batch hbr;
    if (q == 0)
        hbr = gpu_timeline_.begin(2, 0, 0, diag::tl::now());
    if (ok) {
        if (const uint32_t s = hbr.stamp(GpuRun::Host, uint32_t(frame_number()), 0); s != UINT32_MAX)
            hbr.write(cmd, s);
        record(cmd);
        if (const uint32_t s = hbr.stamp(GpuRun::None, 0, 0); s != UINT32_MAX)
            hbr.write(cmd, s);
        ok = vkEndCommandBuffer(cmd) == VK_SUCCESS;
    }
    if (!ok) {
        if (fence)
            vkDestroyFence(device_, fence, nullptr);
        vkDestroyCommandPool(device_, pool, nullptr);
        return false;
    }
    std::vector<VkSemaphoreSubmitInfo> waits;
    std::function<void()> on_submit, before_wait;
    if (writer_q_serial) {
        for (uint32_t wq = 0; wq < vk_queue_count_; ++wq) {
            if (wq == q || timelines_[wq] == VK_NULL_HANDLE)
                continue;
            const uint64_t wv = std::max(writer_q_serial[wq], q_completed_[wq].load(std::memory_order_acquire));
            if (wv > 0) {
                waits.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[wq], wv,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
        }
    } else {
        std::lock_guard lock(present_->run_now_hook_mutex);
        on_submit = present_->test_run_now_submit_hook;
        before_wait = present_->test_run_now_wait_hook;
    }

    uint64_t serial = 0;
    std::vector<VkCommandBufferSubmitInfo> submit_cbs;
    submit_cbs.reserve(2);
    auto result = std::make_shared<std::atomic<VkResult>>(VK_NOT_READY);
    auto post = [&] {
        auto done = [this, q, serial, on_submit = std::move(on_submit), result](VkResult r) {
            if (r == VK_ERROR_DEVICE_LOST)
                stop_device_lost("vkQueueSubmit2.synchronous", q, serial);
            if (r != VK_SUCCESS)
                DIAG(gpu_vk_error, "operation=vkQueueSubmit2.synchronous code=%d", int(r));
            else if (q == 0)
                note_vk_submitted(0, serial);
            if (on_submit)
                on_submit();
            result->store(r, std::memory_order_release);
            result->notify_one();
        };
        memory::Submitter::SubmitJob job{queues_[q], std::move(waits), std::move(submit_cbs), {}, std::move(done)};
        if (q == 0 && timelines_[0])
            job.signals.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0], serial,
                                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        job.post_tsc = hbr.post_tsc();
        if (use_timeline)
            submitter_.post_submit(std::move(job));
        else
            submitter_.post([this, job = std::move(job), fence](VkQueue) {
                ++direct_submit_calls_;
                const auto info = job.info();
                if (job.post_tsc)
                    job.post_tsc->store(diag::tl::now(), std::memory_order_release);
                job.on_done(vkQueueSubmit2(job.queue, 1, &info, fence));
            });
    };
    if (q == 0) {
        QueueCommit commit(*this, 0);
        serial = commit.vk_serial();
        submit_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0});
        const uint32_t cb_count = uint32_t(submit_cbs.size());
        commit.post_and_publish(post, nullptr, 0, /*track_run_now=*/true);
        {
            const uint64_t empty_pass_mask[4]{};
            record_peer_batch_meta_locked(0, serial, empty_pass_mask, /*has_unknown_pass=*/true,
                                          /*may_read_images=*/true, /*may_access_buffers=*/true);
        }
        Retire entry = completion_.acquire_retire();
        entry.lane_fence_target = false;
        if (__builtin_expect(checking_mode(), 0))
            entry.exec_frame = frame_number();
        entry.cb_count = cb_count;
        entry.brackets = hbr.finish();
        commit.finish_and_unlock(std::move(entry));
    } else {
        submit_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0});
        // A peer readback never advances the guest worker's timeline on its queue.
        std::lock_guard lock(fault_sync_mutex_);
        active_run_now_.fetch_add(1, std::memory_order_acq_rel);
        gpu_timeline_.note_unbracketed(q);
        post();
    }

    // Flush any active gfx_submit cork before blocking on the submitter callback (e.g. cold ensure_detiler() called
    // inside a corked Execute batch) so synchronous run_now() can never deadlock against a corked submitter_.
    submitter_.uncork();
    result->wait(VK_NOT_READY, std::memory_order_acquire);
    VkResult r = result->load(std::memory_order_acquire);
    if (r == VK_SUCCESS) {
        if (before_wait)
            before_wait();
        r = use_timeline ? memory::wait_timeline(device_, timelines_[0], serial) : memory::wait_fence(device_, fence);
    }
    if (r == VK_SUCCESS && q == 0)
        advance_q_completed(0, serial);
    active_run_now_.fetch_sub(1, std::memory_order_acq_rel);
    if (r == VK_ERROR_DEVICE_LOST)
        stop_device_lost("synchronous wait", q, serial);
    if (r == VK_TIMEOUT) {
        report_stall("GPU hang diagnostic (synchronous submission)", q, serial, q_completed_[q].load());
        stop_loudly("run_now: its submission did not complete in the GPU wait limit", 0);
    }
    if (fence)
        vkDestroyFence(device_, fence, nullptr);
    vkDestroyCommandPool(device_, pool, nullptr);
    return r == VK_SUCCESS;
}

bool VkDeviceContext::run_now(const std::function<void(VkCommandBuffer)>& record) {
    run_now_calls_.fetch_add(1, std::memory_order_relaxed);
    return run_synchronous(0, record, nullptr);
}

bool VkDeviceContext::run_now_readback(Image* img, const uint64_t (&writer_q_serial)[kMaxQueues],
                                       RetileReadback& out_rb) {
    run_now_calls_.fetch_add(1, std::memory_order_relaxed);
    // Stage 3G-3: Pick an idle same-family peer queue when q0 has unrelated in-flight backlog so a small readback
    // never stalls behind unrelated later q0 work, while ordering strictly after `writer_q_serial` via timeline
    // semaphore waits (and after any already-completed queue work for cross-queue SyncVal visibility).
    uint32_t q_rb = 0;
    if (!dedicated_compute() && vk_queue_count_ > 1) {
        auto queue_backlog = [&](uint32_t q) noexcept -> uint64_t {
            const uint64_t sub = q_submitted_[q].load(std::memory_order_acquire);
            const uint64_t done = q_completed_[q].load(std::memory_order_acquire);
            return sub > done ? (sub - done) : 0ull;
        };
        uint64_t best_backlog = queue_backlog(0);
        if (best_backlog > 0) {
            for (uint32_t q = 1; q < vk_queue_count_; ++q) {
                const uint64_t bl = queue_backlog(q);
                if (bl < best_backlog) {
                    best_backlog = bl;
                    q_rb = q;
                    if (bl == 0)
                        break;
                }
            }
        }
    }

    const bool ok =
        run_synchronous(q_rb, [&](VkCommandBuffer cmd) { out_rb = record_retile_readback(img, cmd); }, writer_q_serial);
    if (!ok)
        release_retile(out_rb);
    return ok;
}

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::PresentState>::operator()(PresentState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::PresentState> VkDeviceContext::make_present_state() {
    return PimplPtr<PresentState>(new PresentState{});
}

bool VkDeviceContext::is_windowed() const noexcept {
    return present_->swapchain != VK_NULL_HANDLE;
}

uint32_t VkDeviceContext::display_width() const noexcept {
    return present_->swapchain_extent.width ? present_->swapchain_extent.width : present_->last_vp_src_w;
}

uint32_t VkDeviceContext::display_height() const noexcept {
    return present_->swapchain_extent.height ? present_->swapchain_extent.height : present_->last_vp_src_h;
}

void VkDeviceContext::set_swapchain_color_space_for_test(VkColorSpaceKHR cs) noexcept {
    present_->swapchain_color_space = cs;
    display_target_color_space_.store(uint32_t(cs), std::memory_order_release);
}

uint32_t VkDeviceContext::desired_present_ring_capacity() const noexcept {
    return (dlss_fg_active_ && dlss_fg_multi_frame_count_ > 0)
               ? std::min(kMaxPresentRingSlots, 2u * (1u + dlss_fg_multi_frame_count_))
               : kDefaultPresentRingSlots;
}

uint32_t VkDeviceContext::present_ring_capacity_for_test() const noexcept {
    std::lock_guard<std::mutex> lk(present_->ring_mutex);
    return present_->ring_capacity != 0 ? present_->ring_capacity : desired_present_ring_capacity();
}

uint32_t VkDeviceContext::ring_slots_in_use_for_test() const noexcept {
    std::lock_guard<std::mutex> lk(present_->ring_mutex);
    return present_->ring_capacity >= present_->free_ring_slots.size()
               ? (present_->ring_capacity - uint32_t(present_->free_ring_slots.size()))
               : 0u;
}

void VkDeviceContext::set_auto_readback(bool on) noexcept {
    present_->auto_readback.store(on);
}

} // namespace host::gfx
