#include <map>
#include <fcntl.h>
#include <time.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "gfx/memory/gpu_wait.h"
#include "gfx/runtime_invariants.h"
#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/ab_toggle.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_census.h"
#include "gfx/d3d12_xs.h"
#include "gfx/xg_layout.h"
#include "threads/guest_thread.h"

#include "gfx/vk_submit_internal.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;

namespace {

// Narrow consumer pipeline stages for a q0 fixup command buffer waiting on GpuMemory's timeline:
//   - RangeTable publish, B1 mip copies, descriptor rebinds, and CPU refreshes execute in ALL_TRANSFER;
//   - GPU detiles additionally execute in COMPUTE_SHADER;
//   - First-use / aliased image layout barriers with ALL_COMMANDS dst/src stages require graphics+compute+transfer.
VkPipelineStageFlags2 fixup_mem_wait_stages(bool has_stale, const std::vector<VkImageMemoryBarrier2>& init_barriers,
                                            bool has_depth_clears = false) noexcept {
    VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (has_stale)
        stages |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (has_depth_clears) {
        stages |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        return stages;
    }
    for (const VkImageMemoryBarrier2& b : init_barriers) {
        if ((b.dstStageMask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) ||
            (b.srcStageMask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) {
            stages |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            break;
        }
        stages |= b.dstStageMask;
    }
    return stages;
}

// Narrow consumer pipeline stages for a submitted batch on `vk_q`:
//   - Compute-only queue family without graphics handoff (`away.empty()`): COMPUTE_SHADER | DRAW_INDIRECT |
//     ALL_TRANSFER (plus AS_BUILD | AS_COPY when native RT ops are recorded in this batch);
//   - Universal queue (q0) or family handoff: adds ALL_GRAPHICS.
VkPipelineStageFlags2 batch_consumer_wait_stages(bool compute_only_batch, bool batch_has_rt_ops,
                                                 bool native_rt_maint1) noexcept {
    VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (!compute_only_batch)
        stages |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    if (batch_has_rt_ops) {
        stages |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        if (native_rt_maint1)
            stages |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
    }
    return stages;
}

bool stage_mask_covers_queue(VkPipelineStageFlags2 mask, bool compute_only_queue, bool native_rt,
                             bool native_rt_maint1) noexcept {
    if (mask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
        return true;
    const VkPipelineStageFlags2 full = batch_consumer_wait_stages(compute_only_queue, native_rt, native_rt_maint1);
    return (mask & full) == full;
}

struct PreRecordedFixupCb {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    bool compute_pool = false;
};

struct PreRecordedSegExtra {
    uint32_t seg_ord = 0;
    VkCommandBuffer handoff_cb = VK_NULL_HANDLE;
    VkCommandBuffer query_resets_cb = VK_NULL_HANDLE;
    VkCommandBuffer dlss_cb = VK_NULL_HANDLE;
    bool dlss_mb = false; // gate 78 (GFX_MB_P3): dlss_cb is compute-pool, forked onto the M-b queue
    uint64_t p3_signal = 0;                    // gate 79 (GFX_P3_HOLE): the fork's P3 timeline value (no join here)
    VkCommandBuffer p3_copy_in = VK_NULL_HANDLE; // gate 79: depth -> snapshot, on queue 0 ahead of the fork
    VkCommandBuffer rt_cb = VK_NULL_HANDLE;
};

struct PreRecordedMainBatch {
    const VkDeviceContext* owner = nullptr;
    const vk_detail::AdmittedBatch* batch = nullptr;
    VkCommandBuffer profile_resets_cb = VK_NULL_HANDLE;
    VkCommandBuffer streamed_init_cb = VK_NULL_HANDLE;
    VkCommandBuffer tlas_pub_cb = VK_NULL_HANDLE;
    VkCommandBuffer cpu_reads_tail_cb = VK_NULL_HANDLE;
    bool rt_published = false;
    bool rt_recorded = false;
    bool rt_in_place_as_update = false;
    std::vector<PreRecordedSegExtra> seg_extras;
    std::vector<PreRecordedFixupCb> stamp_list;

    void reset() noexcept {
        owner = nullptr;
        batch = nullptr;
        profile_resets_cb = VK_NULL_HANDLE;
        streamed_init_cb = VK_NULL_HANDLE;
        tlas_pub_cb = VK_NULL_HANDLE;
        cpu_reads_tail_cb = VK_NULL_HANDLE;
        rt_published = false;
        rt_recorded = false;
        rt_in_place_as_update = false;
        seg_extras.clear();
        stamp_list.clear();
    }
};

thread_local PreRecordedMainBatch tls_prerecorded_main{};

bool has_non_streamed_fixup_work(const vk_detail::FixupPlan& fixup) noexcept {
    return !fixup.init_barriers.empty() || !fixup.init_depth_clears.empty() || !fixup.stale.empty() ||
           !fixup.rebinds.empty() || !fixup.prepared.direct_uploads.empty() || fixup.has_arena_writes ||
           !fixup.arena_writes.empty() || fixup.has_buffer_nulls || !fixup.buffer_nulls.empty();
}

void stamp_fixup_buffer_serial(vk_detail::SubmitBuffersState& bufs, const PreRecordedFixupCb& rec, uint32_t vk_q,
                               uint64_t serial) noexcept {
    if (!rec.cmd)
        return;
    auto& vec = rec.compute_pool ? bufs.compute_fixups : bufs.fixups;
    for (size_t i = vec.size(); i-- > 0;) {
        if (vec[i].cmd == rec.cmd) {
            vec[i].serial = serial;
            vec[i].queue = vk_q;
            return;
        }
    }
}

} // namespace

VkPipelineStageFlags2 batch_consumer_wait_stages_for_test(bool compute_only_batch, bool batch_has_rt_ops,
                                                          bool native_rt_maint1) noexcept {
    return batch_consumer_wait_stages(compute_only_batch, batch_has_rt_ops, native_rt_maint1);
}

bool stage_mask_covers_queue_for_test(VkPipelineStageFlags2 mask, bool compute_only_queue, bool native_rt,
                                      bool native_rt_maint1) noexcept {
    return stage_mask_covers_queue(mask, compute_only_queue, native_rt, native_rt_maint1);
}

void VkDeviceContext::set_map_tiles_pre_enqueue_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> hlk(test_seams_.map_tiles_hook_mu);
    test_seams_.map_tiles_pre_enqueue_hook = std::move(hook);
}

void VkDeviceContext::set_q0_wait_watch_for_test(VkSemaphore sem) {
    std::lock_guard<std::mutex> lk(test_seams_.q0_wait_watch_mu);
    test_seams_.q0_wait_watch_val.store(0, std::memory_order_release);
    test_seams_.q0_wait_watch_sem.store(sem, std::memory_order_release);
}

bool VkDeviceContext::wait_for_q0_wait_value_for_test(uint64_t min_value, uint32_t timeout_ms) {
    std::unique_lock<std::mutex> lk(test_seams_.q0_wait_watch_mu);
    return test_seams_.q0_wait_watch_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
        return test_seams_.q0_wait_watch_val.load(std::memory_order_acquire) >= min_value;
    });
}

void VkDeviceContext::record_q0_submitted_waits_for_test(const VkSubmitInfo2& info) noexcept {
    const VkSemaphore watch = test_seams_.q0_wait_watch_sem.load(std::memory_order_acquire);
    if (__builtin_expect(watch == VK_NULL_HANDLE, 1))
        return;
    uint64_t max_val = 0;
    for (uint32_t i = 0; i < info.waitSemaphoreInfoCount; ++i) {
        if (info.pWaitSemaphoreInfos[i].semaphore == watch && info.pWaitSemaphoreInfos[i].value > max_val)
            max_val = info.pWaitSemaphoreInfos[i].value;
    }
    if (max_val > 0) {
        std::lock_guard<std::mutex> lk(test_seams_.q0_wait_watch_mu);
        uint64_t cur = test_seams_.q0_wait_watch_val.load(std::memory_order_relaxed);
        if (max_val > cur)
            test_seams_.q0_wait_watch_val.store(max_val, std::memory_order_release);
        test_seams_.q0_wait_watch_cv.notify_all();
    }
}

// perf-frametime gate 56: the A/B phase of the batch being admitted (its first segment's recording frame; 0: unknown,
// the device's frame counter then)
thread_local uint32_t t_wait_ab_frame = 0;

bool VkDeviceContext::wait_narrow_now() const noexcept {
    if (!wait_ab())
        return true;
    return ab_phase_b(t_wait_ab_frame ? t_wait_ab_frame : uint32_t(frame_number()));
}

// M3: the learned async passes, written beside the pipeline store (<dir of pipelines.capture>/async_passes.txt) the
// moment a new one appears (a bench run ends by _exit), atomically (tmp + rename), merged with what the file held, so
// the next load's RT-pool plan already excludes them. One pass number per line.
std::string async_pass_file_path() {
    const std::string& cap = runtime_config().pipeline_capture_path;
    if (cap.empty())
        return {};
    const size_t slash = cap.find_last_of('/');
    return (slash == std::string::npos ? std::string(".") : cap.substr(0, slash)) + "/async_passes.txt";
}

bool read_async_pass_file(uint64_t (&out)[4]) {
    for (int w = 0; w < 4; ++w)
        out[w] = 0;
    const std::string path = async_pass_file_path();
    FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "r");
    if (!f)
        return false;
    unsigned v;
    while (std::fscanf(f, "%u", &v) == 1)
        if (v < 256)
            out[v >> 6] |= 1ull << (v & 63);
    std::fclose(f);
    return true;
}

void VkDeviceContext::persist_async_pass_mask() const {
    const std::string path = async_pass_file_path();
    if (path.empty())
        return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    uint64_t m[4];
    read_async_pass_file(m);
    for (int w = 0; w < 4; ++w)
        m[w] |= conflict_pass_mask_[w].load(std::memory_order_acquire);
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f)
        return;
    for (uint32_t pb = 0; pb < 256; ++pb)
        if (m[pb >> 6] & (1ull << (pb & 63)))
            std::fprintf(f, "%u\n", pb);
    const bool ok = std::fflush(f) == 0;
    std::fclose(f);
    if (ok)
        std::rename(tmp.c_str(), path.c_str());
}

void VkDeviceContext::async_pass_mask(uint64_t (&out)[4]) const noexcept {
    for (int w = 0; w < 4; ++w)
        out[w] = async_pass_mask_[w].load(std::memory_order_acquire);
}

// M3 (GFX_FIXUP_NULL_DEFER=1): buffer-descriptor nulls are held, stamped with every async queue's submitted serial,
// and go into a fix-up only once all those serials completed - no async reader of the old descriptor can still be in
// flight, so the fix-up needs no wait for them (FixupPlan::nulls_matured). Without the switch, or in the A/B's
// phase A, every held and new null goes in at once with vkx's own global wait. A hold older than 120 frames or larger
// than 16384 entries also goes in with the wait (counted; expected 0).
void VkDeviceContext::fixup_take_buffer_nulls(FixupPlan& fixup) {
    static const bool on = [] {
        const char* v = std::getenv("GFX_FIXUP_NULL_DEFER"); // Milestone 3: on unless =0
        return !(v && v[0] == '0');
    }();
    if (!on) {
        if (__builtin_expect(heaps_.has_pending_buffer_nulls(), 0))
            heaps_.take_pending_gpu_buffer_nulls(fixup.buffer_nulls);
        return;
    }
    std::vector<DescriptorHeapStore::PendingGpuBufferNull> fresh;
    if (heaps_.has_pending_buffer_nulls())
        heaps_.take_pending_gpu_buffer_nulls(fresh);
    std::lock_guard<std::mutex> lk(null_hold_mu_);
    const uint64_t f = frame_number();
    for (auto& n : fresh) {
        NullHold h{n, {}, f};
        for (uint32_t qi = 0; qi < kMaxQueues; ++qi)
            h.stamp[qi] = qi < vk_queue_count_ ? q_submitted_[qi].load(std::memory_order_acquire) : 0;
        null_hold_.push_back(h);
    }
    if (null_hold_.empty())
        return;
    if (null_hold_.size() > null_ctr_[2].load(std::memory_order_relaxed))
        null_ctr_[2].store(null_hold_.size(), std::memory_order_relaxed);
    const bool narrow = wait_narrow_now();
    // partition pressure: a held null keeps its slot, so above 90% of any buffer partition everything held goes in now
    // (with vkx's wait) and the slots return to the allocator
    bool pressure = false;
    for (int k = 0; k < 4 && !pressure; ++k) {
        const DescriptorHeapStore::BufferPartitionStats ps = heaps_.buffer_partition_stats(NativeBufferViewKind(k + 1));
        pressure = ps.capacity && uint64_t(ps.live) * 10u > uint64_t(ps.capacity) * 9u;
    }
    const bool fallback = pressure || null_hold_.size() > 16384u || f > null_hold_.front().frame + 120u;
    if (!narrow || fallback) {
        for (auto& h : null_hold_)
            fixup.buffer_nulls.push_back(h.n);
        null_ctr_[fallback && narrow ? 1 : 3].fetch_add(null_hold_.size(), std::memory_order_relaxed);
        null_hold_.clear();
        return;
    }
    uint64_t done[kMaxQueues];
    for (uint32_t qi = 0; qi < kMaxQueues; ++qi)
        done[qi] = qi < vk_queue_count_ ? q_completed_[qi].load(std::memory_order_acquire) : 0;
    size_t keep = 0, moved = 0;
    for (size_t i = 0; i < null_hold_.size(); ++i) {
        bool matured = true;
        for (uint32_t qi = 1; qi < vk_queue_count_; ++qi)
            if (done[qi] < null_hold_[i].stamp[qi])
                matured = false;
        if (matured) {
            fixup.buffer_nulls.push_back(null_hold_[i].n);
            ++moved;
        } else {
            null_hold_[keep++] = null_hold_[i];
        }
    }
    null_hold_.resize(keep);
    if (moved) {
        fixup.nulls_matured = true;
        const uint64_t prev = null_ctr_[0].fetch_add(moved, std::memory_order_relaxed);
        if ((prev + moved) / 20000u != prev / 20000u)
            std::fprintf(stderr, "[gfx] M3 null hold: frame %llu matured %llu fallback %llu peak held %llu waited %llu\n",
                         static_cast<unsigned long long>(f), static_cast<unsigned long long>(prev + moved),
                         static_cast<unsigned long long>(null_ctr_[1].load()),
                         static_cast<unsigned long long>(null_ctr_[2].load()),
                         static_cast<unsigned long long>(null_ctr_[3].load()));
    }
}

bool VkDeviceContext::fixup_nulls_may_drain() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GFX_FIXUP_NULL_DEFER");
        return v && v[0] == '1';
    }();
    if (!on || !wait_narrow_now())
        return true;
    bool idle = true;
    for (uint32_t qi = 1; qi < vk_queue_count_; ++qi)
        if (q_completed_[qi].load(std::memory_order_acquire) < q_submitted_[qi].load(std::memory_order_acquire))
            idle = false;
    const uint64_t f = frame_number();
    if (idle) {
        null_defer_first_frame_ = 0;
        wait_ctr_[1].fetch_add(1, std::memory_order_relaxed);
        return true; // no async batch in flight: the null write cannot race a reader (its wait is already signalled)
    }
    if (!null_defer_first_frame_)
        null_defer_first_frame_ = f;
    if (f >= null_defer_first_frame_ + 8u) { // never starve: after 8 frames, vkx's own waited null write
        null_defer_first_frame_ = 0;
        wait_ctr_[2].fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    wait_ctr_[0].fetch_add(1, std::memory_order_relaxed);
    return false;
}

void VkDeviceContext::wait_epoch_on_present() noexcept {
    for (uint32_t qi = 0; qi < kMaxQueues; ++qi)
        wait_epoch_serial_[qi].store(q_submitted_[qi].load(std::memory_order_acquire), std::memory_order_release);
}

void VkDeviceContext::append_fixup_async_reader_waits_locked(FixupPlan& fixup,
                                                             std::vector<VkSemaphoreSubmitInfo>& out_waits) {
    // Any surviving coalesced descriptor rebind carrying a producer timeline dependency (e.g. StreamedTextureManager's
    // detile_timeline_) establishes a device-side happens-before from the producing detile/copy queue onto q0's fixup
    // CB (descriptor update) and subsequent q0 image readers/writers without global ALL_COMMANDS.
    VkPipelineStageFlags2 rebind_wait_stages = 0;
    VkAccessFlags2 ignored_write = 0, ignored_rw = 0;
    fixup_image_barrier_masks(rebind_wait_stages, ignored_write, ignored_rw);
    if (fixup.rebind_waits_prepared) {
        for (const auto& [sem, val] : fixup.rebind_waits) {
            if (sem != VK_NULL_HANDLE && val > 0) {
                add_semaphore_wait(out_waits,
                                   {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, sem, val, rebind_wait_stages, 0});
            }
        }
    } else if (!fixup.rebinds.empty()) {
        std::vector<uint32_t> slot_indices;
        slot_indices.reserve(fixup.rebinds.size());
        for (const PendingDescriptorRebind& rb : fixup.rebinds)
            slot_indices.push_back(rb.index);
        std::vector<uint8_t> keep;
        mark_last_rebind_per_slot(slot_indices.data(), slot_indices.size(), keep, nullptr);
        for (size_t i = 0; i < fixup.rebinds.size(); ++i) {
            if (!keep[i])
                continue;
            const PendingDescriptorRebind& rb = fixup.rebinds[i];
            if (rb.wait_semaphore != VK_NULL_HANDLE && rb.wait_value > 0) {
                add_semaphore_wait(out_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, rb.wait_semaphore,
                                               rb.wait_value, rebind_wait_stages, 0});
            }
        }
    }
    if (!fixup.needs_async_reader_wait())
        return;
    const VkPipelineStageFlags2 peer_wait_stage =
        config_.diag.conservative_barriers
            ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
            : batch_consumer_wait_stages(/*compute_only_batch=*/false, caps_.native_rt, caps_.native_rt_maintenance1);
    const bool need_global = fixup.needs_global_peer_wait();
    const uint64_t waits_before = fixup.fixup_reader_waits; // gate 55 diagnostic
    static const bool arena_epoch_on = [] {
        const char* v = std::getenv("GFX_FIXUP_ARENA_EPOCH"); // Milestone 3: on unless =0
        return !(v && v[0] == '0');
    }();
    const bool has_arena = fixup.has_arena_writes || !fixup.arena_writes.empty();
    const bool arena_epoch = arena_epoch_on && has_arena && wait_narrow_now();
    const bool other_global = fixup.has_aliased_buffer_init || fixup.has_aliased_buffer_stale ||
                              fixup.prepared.has_card_written_source ||
                              ((fixup.has_buffer_nulls || !fixup.buffer_nulls.empty()) && !fixup.nulls_matured);
    const bool image_wait = fixup.has_aliased_init || fixup.has_aliased_stale || fixup.has_published_init ||
                            fixup.has_visible_redetile || !fixup.rebinds.empty();
    if (has_arena && arena_epoch_on)
        wait_ctr_[arena_epoch ? 3 : 4].fetch_add(1, std::memory_order_relaxed);
    for (uint32_t qi = 1; qi < vk_queue_count_; ++qi) {
        const uint64_t qs = q_submitted_[qi].load(std::memory_order_acquire);
        if (qs == 0)
            continue;
        uint64_t need_s = need_global ? qs : frontiers_.last_image_reader_serial[qi];
        if (arena_epoch) {
            // gate 56 arena-epoch: the game's CPU overwrites (arena writes) wait only for async work submitted before
            // this frame began (a same-frame overlap would be a race on the console too); every other trigger as
            // before (other global ones: the latest serial; image ones: the last image reader)
            const uint64_t ep = std::min(qs, wait_epoch_serial_[qi].load(std::memory_order_acquire));
            need_s = std::max({other_global ? qs : uint64_t(0), ep, image_wait ? frontiers_.last_image_reader_serial[qi] : uint64_t(0)});
        }
        if (need_s == 0 || need_s <= frontiers_.last_waited_peer[0][qi]) {
            ++fixup.fixup_reader_waits_elided;
            continue;
        }
        add_semaphore_wait(
            out_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[qi], need_s, peer_wait_stage, 0});
        ++fixup.fixup_reader_waits;
    }
    static const bool fixup_diag = [] { // gate 55 counters: GFX_FIXUP_DIAG=1 only
        const char* v = std::getenv("GFX_FIXUP_DIAG");
        return v && v[0] == '1';
    }();
    if (__builtin_expect(fixup_diag, 0))
        fixup_wait_diag(fixup, need_global, waits_before);
}

// DIAGNOSTIC (gate 56): the wait log's flags for a fix-up submission: FIX:<triggers>:<A|B>
std::string VkDeviceContext::fixup_diag_label(const FixupPlan& fixup) const {
    std::string l = "FIX:";
    const bool fl[8] = {fixup.has_aliased_init, fixup.has_aliased_stale,
                        fixup.has_aliased_buffer_init || fixup.has_aliased_buffer_stale, fixup.has_published_init,
                        fixup.has_visible_redetile, fixup.prepared.has_card_written_source,
                        fixup.has_arena_writes || !fixup.arena_writes.empty(),
                        fixup.has_buffer_nulls || !fixup.buffer_nulls.empty()};
    static const char* const k[8] = {"ai", "as", "ab", "pi", "rd", "gs", "ar", "nu"};
    bool any = false;
    for (int i = 0; i < 8; ++i)
        if (fl[i]) {
            l += std::string(any ? "+" : "") + k[i];
            any = true;
        }
    if (!fixup.rebinds.empty()) {
        uint32_t k[4] = {}; // gate 57: publish, null, mip swap, replacement
        for (const PendingDescriptorRebind& rb : fixup.rebinds)
            ++k[rb.is_publish ? 0 : !rb.image ? 1 : (rb.old_image && rb.wait_semaphore != VK_NULL_HANDLE) ? 2 : 3];
        char t[64];
        std::snprintf(t, sizeof t, "rb(p%u,n%u,m%u,r%u)", k[0], k[1], k[2], k[3]);
        l += std::string(any ? "+" : "") + t;
    }
    l += wait_narrow_now() ? ":B" : ":A";
    return l;
}

// DIAGNOSTIC (perf-frametime, gate 55): which triggers the fix-ups that actually wait on async queues carry. Passive
// counters, printed every 2000 waiting fix-ups; no behaviour change.
void VkDeviceContext::fixup_wait_diag(const FixupPlan& fixup, bool need_global, uint64_t waits_before) {
    if (fixup.fixup_reader_waits == waits_before)
        return;
    struct Ctr {
        std::mutex mu;
        uint64_t n = 0, global = 0, f[8] = {}, arena_n = 0, arena_bytes = 0, nulls = 0, rb[4] = {}, stale_imgs = 0,
                 stale_pool = 0, stale_placed = 0, stale_streamed = 0, init_imgs = 0, init_pool = 0;
        std::map<std::string, uint64_t> combo;
    };
    static Ctr c;
    // f: 0 aliased image init, 1 aliased image stale, 2 aliased buffer init/stale, 3 published init, 4 visible
    // redetile, 5 GPU-written source, 6 arena writes, 7 buffer nulls; rb: 0 publish, 1 null write, 2 in-place mip swap
    // (image, old image, producer wait: the deferrable kind), 3 other replacement
    const bool fl[8] = {fixup.has_aliased_init, fixup.has_aliased_stale,
                        fixup.has_aliased_buffer_init || fixup.has_aliased_buffer_stale, fixup.has_published_init,
                        fixup.has_visible_redetile, fixup.prepared.has_card_written_source,
                        fixup.has_arena_writes || !fixup.arena_writes.empty(),
                        fixup.has_buffer_nulls || !fixup.buffer_nulls.empty()};
    static const char* const kNames[8] = {"alias_img_init", "alias_img_stale", "alias_buf", "published_init",
                                          "visible_redetile", "gpu_source", "arena", "nulls"};
    std::string combo;
    for (int i = 0; i < 8; ++i)
        if (fl[i])
            combo += std::string(combo.empty() ? "" : "+") + kNames[i];
    if (!fixup.rebinds.empty())
        combo += std::string(combo.empty() ? "" : "+") + "rebinds";
    if (combo.empty())
        combo = "none";
    std::lock_guard<std::mutex> lk(c.mu);
    ++c.n;
    c.global += need_global ? 1u : 0u;
    for (int i = 0; i < 8; ++i)
        c.f[i] += fl[i] ? 1u : 0u;
    c.arena_n += fixup.arena_writes.size();
    for (const auto& w : fixup.arena_writes)
        c.arena_bytes += w.len;
    c.nulls += fixup.buffer_nulls.size();
    for (const PendingDescriptorRebind& rb : fixup.rebinds)
        ++c.rb[rb.is_publish ? 0 : !rb.image ? 1 : (rb.old_image && rb.wait_semaphore != VK_NULL_HANDLE) ? 2 : 3];
    for (const Image* img : fixup.stale) {
        ++c.stale_imgs;
        c.stale_pool += img->rt_pool_shared_memory ? 1u : 0u;
        c.stale_placed += img->rt_pool_is_placed_alias ? 1u : 0u;
        c.stale_streamed += img->streamed_managed ? 1u : 0u;
    }
    for (const Image* img : fixup.to_init) {
        ++c.init_imgs;
        c.init_pool += (img->rt_pool_shared_memory || img->rt_pool_is_placed_alias) ? 1u : 0u;
    }
    ++c.combo[combo];
    if (c.n % 2000u != 0u)
        return;
    std::string top;
    std::vector<std::pair<uint64_t, std::string>> v;
    for (const auto& [k, n] : c.combo)
        v.push_back({n, k});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 12; ++i)
        top += " " + v[i].second + "=" + std::to_string(v[i].first);
    DescriptorHeapStore::BufferPartitionStats ps[4];
    for (int k = 0; k < 4; ++k)
        ps[k] = heaps_.buffer_partition_stats(NativeBufferViewKind(k + 1));
    std::fprintf(stderr,
                 "[gfx] fixup wait diag: frame %llu waiting fix-ups %llu (global %llu); triggers alias_img_init %llu "
                 "alias_img_stale %llu alias_buf %llu published_init %llu visible_redetile %llu gpu_source %llu arena "
                 "%llu (%llu writes, %llu bytes) nulls %llu (%llu slots); rebinds publish %llu null %llu mipswap %llu "
                 "other %llu; stale images %llu (rt-pool %llu, placed alias %llu, streamed %llu); init images %llu "
                 "(pool/alias %llu); gate 56: nulls deferred %llu drained-idle %llu forced %llu, arena narrowed %llu kept %llu; "
                 "M3 null hold: matured %llu fallback %llu peak held %llu waited %llu; buffer slots live/peak/capacity "
                 "ssbo-ro %u/%u/%u ssbo-rw %u/%u/%u utexel %u/%u/%u stexel %u/%u/%u; combos:%s\n",
                 static_cast<unsigned long long>(frame_number()), (unsigned long long)c.n, (unsigned long long)c.global,
                 (unsigned long long)c.f[0], (unsigned long long)c.f[1], (unsigned long long)c.f[2],
                 (unsigned long long)c.f[3], (unsigned long long)c.f[4], (unsigned long long)c.f[5],
                 (unsigned long long)c.f[6], (unsigned long long)c.arena_n, (unsigned long long)c.arena_bytes,
                 (unsigned long long)c.f[7], (unsigned long long)c.nulls, (unsigned long long)c.rb[0],
                 (unsigned long long)c.rb[1], (unsigned long long)c.rb[2], (unsigned long long)c.rb[3],
                 (unsigned long long)c.stale_imgs, (unsigned long long)c.stale_pool, (unsigned long long)c.stale_placed,
                 (unsigned long long)c.stale_streamed, (unsigned long long)c.init_imgs, (unsigned long long)c.init_pool,
                 (unsigned long long)wait_ctr_[0].load(), (unsigned long long)wait_ctr_[1].load(),
                 (unsigned long long)wait_ctr_[2].load(), (unsigned long long)wait_ctr_[3].load(),
                 (unsigned long long)wait_ctr_[4].load(), (unsigned long long)null_ctr_[0].load(),
                 (unsigned long long)null_ctr_[1].load(), (unsigned long long)null_ctr_[2].load(),
                 (unsigned long long)null_ctr_[3].load(), ps[0].live, ps[0].peak, ps[0].capacity, ps[1].live, ps[1].peak,
                 ps[1].capacity, ps[2].live, ps[2].peak, ps[2].capacity, ps[3].live, ps[3].peak, ps[3].capacity, top.c_str());
}

void VkDeviceContext::record_peer_batch_meta_locked(uint32_t vk_q, uint64_t vk_serial, const uint64_t (&pass_mask)[4],
                                                    bool has_unknown_pass, bool may_read_images,
                                                    bool may_access_buffers) noexcept {
    if (vk_q >= kMaxQueues || vk_serial == 0)
        return;
    if (vk_q != 0) { // M3: the passes async work runs (the RT-pool planner's async exclusion)
        bool grew = false;
        for (int w = 0; w < 4; ++w)
            if (pass_mask[w]) {
                const uint64_t old = async_pass_mask_[w].fetch_or(pass_mask[w], std::memory_order_acq_rel);
                grew |= (old | pass_mask[w]) != old;
            }
        (void)grew;
    }
    constexpr uint32_t kCap = vk_detail::QueueFrontierState::kPeerBatchRingCap;
    const uint32_t head = frontiers_.recent_batch_head[vk_q];
    if (frontiers_.recent_batch_count[vk_q] == kCap) {
        const uint64_t evicted = frontiers_.recent_batches[vk_q][head].vk_serial;
        if (evicted > frontiers_.recent_batch_evicted_serial[vk_q])
            frontiers_.recent_batch_evicted_serial[vk_q] = evicted;
    } else {
        ++frontiers_.recent_batch_count[vk_q];
    }
    auto& slot = frontiers_.recent_batches[vk_q][head];
    slot.vk_serial = vk_serial;
    for (int w = 0; w < 4; ++w)
        slot.pass_mask[w] = pass_mask[w];
    slot.has_unknown_pass = has_unknown_pass;
    slot.may_read_images = may_read_images;
    slot.may_access_buffers = may_access_buffers;
    frontiers_.recent_batch_head[vk_q] = (head + 1u) % kCap;
    if (vk_serial > frontiers_.recent_batch_last_recorded[vk_q])
        frontiers_.recent_batch_last_recorded[vk_q] = vk_serial;
}

// DIAGNOSTIC (perf-frametime): GFX_WAIT_LOG writer, shared by main and fix-up submissions.
namespace {
std::mutex g_waitdiag_mu;
FILE* g_waitdiag_file = nullptr;
} // namespace

void VkDeviceContext::waitdiag_flush() {
    std::lock_guard<std::mutex> lk(g_waitdiag_mu);
    if (g_waitdiag_file)
        std::fflush(g_waitdiag_file);
}

void VkDeviceContext::waitdiag_write_line(uint64_t vk_serial, uint32_t vk_q, size_t segs, const char* flags,
                                          const std::vector<VkSemaphoreSubmitInfo>& waits, const VkSemaphore* mem_sem,
                                          const std::string& sigs, const uint64_t* peer_serial) {
    std::lock_guard<std::mutex> lk(g_waitdiag_mu);
    if (!g_waitdiag_file) {
        g_waitdiag_file = std::fopen(std::getenv("GFX_WAIT_LOG"), "w");
        if (!g_waitdiag_file)
            return;
        std::setvbuf(g_waitdiag_file, nullptr, _IOFBF, 1 << 20);
    }
    FILE* f = g_waitdiag_file;
    std::fprintf(f, "%llu\t%u\t%llu\t%zu\t%s\t", static_cast<unsigned long long>(vk_serial), vk_q,
                 static_cast<unsigned long long>(frame_number()), segs, flags);
    for (const auto& w : waits) {
        char name[24];
        std::snprintf(name, sizeof name, "x");
        for (uint32_t pq = 0; pq < vk_queue_count_; ++pq)
            if (w.semaphore == timelines_[pq])
                std::snprintf(name, sizeof name, "t%u", pq);
        if (w.semaphore == sync_cells_.frame_flag_sem)
            std::snprintf(name, sizeof name, "ff");
        else if (mem_sem && w.semaphore == *mem_sem)
            std::snprintf(name, sizeof name, "mem");
        else
            for (uint32_t ci = 0; ci < kSyncCellCount; ++ci)
                if (w.semaphore == sync_cells_.sems[ci]) {
                    std::snprintf(name, sizeof name, "c%u", ci);
                    break;
                }
        std::fprintf(f, "%s>=%llu@%llx[", name, static_cast<unsigned long long>(w.value),
                     static_cast<unsigned long long>(w.stageMask));
        bool first = true;
        for (size_t i = 0; i < waitdiag::t_adds.size(); ++i) {
            const auto& a = waitdiag::t_adds[i];
            if (a.vec != &waits || a.sem != w.semaphore)
                continue;
            std::fprintf(f, "%s%c%u", first ? "" : ",", a.file, a.line);
            first = false;
            if (i < waitdiag::t_add_reasons.size() && waitdiag::t_add_reasons[i].code) {
                const auto& r = waitdiag::t_add_reasons[i];
                std::fprintf(f, "{%c v=%llu img=%llu n=%u ov=%u pass=%llu-%llu unk=%d unb=%d}", r.code,
                             static_cast<unsigned long long>(r.m_serial), static_cast<unsigned long long>(r.img_id),
                             r.n_imgs, r.ov_pass, static_cast<unsigned long long>(r.m_pass_lo),
                             static_cast<unsigned long long>(r.m_pass_hi), int(r.m_unknown), int(r.unbounded));
            }
        }
        std::fprintf(f, "] ");
    }
    std::fprintf(f, "\t%s\tpeer", sigs.c_str());
    for (uint32_t pq = 0; pq < vk_queue_count_; ++pq)
        std::fprintf(f, " %llu", static_cast<unsigned long long>(peer_serial ? peer_serial[pq] : 0));
    std::fprintf(f, "\n");
}

// DIAGNOSTIC (perf-frametime gate 57, GFX_HANDOFF_LOG=1): which handed-off RT-pool images make a peer batch conflict
// (their own aliasing peers' phases meet the batch's passes), by first overlapping pass; with their sizes and the pool
// images that share their bytes. Passive; a summary on stderr every 3000 conflicts.
bool VkDeviceContext::handoff_log_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GFX_HANDOFF_LOG");
        return v && v[0] == '1';
    }();
    return on;
}

void VkDeviceContext::handoff_log_conflict(const Image* const* imgs, size_t count, const uint64_t (&pass_mask)[4],
                                           bool may_read_images, bool may_access_buffers, bool unknown_pass) const {
    struct E {
        uint64_t bytes = 0, n = 0, peers = 0, peer_bytes = 0;
        char code = 0;
        uint32_t first = 0, last = 0;
    };
    static std::mutex mu;
    static std::map<std::pair<uint32_t, uint64_t>, E> agg; // (overlapping pass, image id)
    static uint64_t events = 0, unknown = 0;
    std::lock_guard<std::mutex> lk(mu);
    ++events;
    unknown += unknown_pass ? 1u : 0u;
    for (size_t i = 0; i < count; ++i) {
        const Image* img = imgs[i];
        if (!img || !img->rt_pool_planned)
            continue;
        for (int kind = 0; kind < 2; ++kind) { // 0 image peers, 1 buffer peers
            const uint64_t* ph = kind ? img->rt_pool_peer_buf_phases : img->rt_pool_peer_img_phases;
            if (kind ? !(img->rt_pool_overlaps_buffer && may_access_buffers) : !may_read_images)
                continue;
            uint32_t ov = 0xffff;
            for (uint32_t pb = 0; pb < 256 && ov == 0xffff; ++pb)
                if ((pass_mask[pb >> 6] & ph[pb >> 6]) & (1ull << (pb & 63)))
                    ov = pb;
            if (ov == 0xffff)
                continue;
            E& e = agg[{ov, img->image_id}];
            if (!e.n) {
                e.bytes = img->memory_bytes;
                e.code = kind ? 'B' : 'I';
                if (img->rt_pool_backing)
                    img->rt_pool_backing->for_each_overlapping_member(img, [&](const Image* peer) {
                        ++e.peers;
                        e.peer_bytes += peer->memory_bytes;
                    });
            }
            ++e.n;
        }
    }
    if (events % 3000u != 0u)
        return;
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> by_ov; // images, bytes
    for (const auto& [k, e] : agg) {
        by_ov[k.first].first += 1;
        by_ov[k.first].second += e.bytes;
    }
    std::string s;
    char b[200];
    for (const auto& [ov, v] : by_ov) {
        std::snprintf(b, sizeof b, " pass %u: %llu images %.1f MiB;", ov, (unsigned long long)v.first, v.second / 1048576.0);
        s += b;
    }
    std::fprintf(stderr, "[gfx] handoff diag: conflicts %llu (unknown pass %llu); by overlapping pass:%s\n",
                 (unsigned long long)events, (unsigned long long)unknown, s.c_str());
    std::vector<std::pair<uint64_t, std::pair<uint32_t, uint64_t>>> top;
    for (const auto& [k, e] : agg)
        top.push_back({e.n, k});
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < top.size() && i < 40; ++i) {
        const E& e = agg[top[i].second];
        std::fprintf(stderr, "[gfx] handoff diag:   pass %u img %llu %c %.2f MiB hits %llu, shares bytes with %llu pool "
                             "images (%.1f MiB)\n", top[i].second.first, (unsigned long long)top[i].second.second, e.code,
                     e.bytes / 1048576.0, (unsigned long long)e.n, (unsigned long long)e.peers,
                     e.peer_bytes / 1048576.0);
    }
}

uint64_t VkDeviceContext::compute_handoff_peer_wait_serial_locked(uint32_t vk_q, uint32_t qi, uint64_t covered,
                                                                  const Image* const* imgs,
                                                                  size_t count) const noexcept {
    if (qi == vk_q || qi >= vk_queue_count_ || count == 0)
        return 0;
    const uint64_t qs = q_submitted_[qi].load(std::memory_order_acquire);
    if (qs == 0 || qs <= covered)
        return 0;
    if (config_.diag.conservative_barriers)
        return qs;

    const uint64_t last_rec = frontiers_.recent_batch_last_recorded[qi];
    const uint64_t evicted = frontiers_.recent_batch_evicted_serial[qi];
    const uint64_t img_reader_s = frontiers_.last_image_reader_serial[qi];
    uint64_t need = 0;
    // DIAGNOSTIC (perf-frametime): which rule set `need` (GFX_WAIT_LOG only; no behaviour change).
    const bool why_on = waitdiag::enabled();
    waitdiag::Reason why{};
    why.n_imgs = uint32_t(count);
    const auto note = [&](char code, uint64_t img_id, uint64_t m_serial) {
        if (why_on) {
            why.code = code;
            why.img_id = img_id;
            why.m_serial = m_serial;
        }
    };
    const auto finish = [&](uint64_t result) -> uint64_t {
        if (why_on)
            waitdiag::t_reason = result ? why : waitdiag::Reason{};
        return result;
    };

    bool any_unplanned_buffer_alias = false;
    bool any_unplanned_image_alias = false;
    bool any_unbounded_img_phase = false;
    bool any_unbounded_buf_phase = false;
    bool any_overlaps_buffer = false;
    uint64_t union_img_phases[4]{};
    uint64_t union_buf_phases[4]{};

    for (size_t i = 0; i < count; ++i) {
        const Image* img = imgs[i];
        if (!img)
            continue;
        if (img->last_direct_use_q_serial[qi] > need) {
            need = img->last_direct_use_q_serial[qi];
            note('D', img->image_id, need);
        }
        if (img->last_handoff_q_serial[qi] > need) {
            need = img->last_handoff_q_serial[qi];
            note('D', img->image_id, need);
        }
        if (img->rt_pool_shared_memory && img->rt_pool_backing) {
            img->rt_pool_backing->for_each_overlapping_member(img, [&](const Image* peer) {
                if (peer->last_direct_use_q_serial[qi] > need) {
                    need = peer->last_direct_use_q_serial[qi];
                    note('D', peer->image_id, need);
                }
                if (peer->last_handoff_q_serial[qi] > need) {
                    need = peer->last_handoff_q_serial[qi];
                    note('D', peer->image_id, need);
                }
            });
        }
        if (!img->rt_pool_planned) {
            if (img->rt_pool_is_placed_alias)
                any_unplanned_image_alias = true;
            else
                any_unplanned_buffer_alias = true;
            if (why_on)
                why.img_id = img->image_id;
            continue;
        }
        // gate 56: in the A/B's phase A the sharing plan's alias metadata (memory is the no-share plan's either way)
        const bool lg = img->rt_legacy_valid && wait_ab() && !wait_narrow_now();
        const bool img_bounded = lg ? img->rt_legacy_img_bounded : img->rt_pool_peer_img_phases_bounded;
        const uint64_t* img_ph = lg ? img->rt_legacy_img_phases : img->rt_pool_peer_img_phases;
        const bool ovl_buf = lg ? img->rt_legacy_overlaps_buffer : img->rt_pool_overlaps_buffer;
        const bool buf_bounded = lg ? img->rt_legacy_buf_bounded : img->rt_pool_peer_buf_phases_bounded;
        const uint64_t* buf_ph = lg ? img->rt_legacy_buf_phases : img->rt_pool_peer_buf_phases;
        if (img_bounded) {
            for (int w = 0; w < 4; ++w)
                union_img_phases[w] |= img_ph[w];
        } else {
            any_unbounded_img_phase = true;
        }
        if (ovl_buf) {
            any_overlaps_buffer = true;
            if (buf_bounded) {
                for (int w = 0; w < 4; ++w)
                    union_buf_phases[w] |= buf_ph[w];
            } else {
                any_unbounded_buf_phase = true;
            }
        }
    }
    if (why_on)
        why.unbounded = any_unbounded_img_phase || any_unbounded_buf_phase;

    if (any_unplanned_buffer_alias) {
        note('U', why.img_id, qs);
        return finish(qs);
    }
    if (any_unplanned_image_alias && img_reader_s > need) {
        need = img_reader_s;
        note('A', why.img_id, need);
    }

    // Unrecorded serials on `qi` (e.g. standalone q0 fixups or synchronous run_now) fail closed.
    if (qs > last_rec) {
        note('R', 0, qs);
        return finish(qs);
    }

    // Ring entries evicted before `recent_batches[qi]` fail closed for serials > covered.
    if (evicted > covered) {
        const uint64_t ev_need = any_overlaps_buffer ? evicted : std::min(evicted, img_reader_s);
        if (ev_need > need) {
            need = ev_need;
            note('E', 0, need);
        }
    }

    const uint32_t ring_n = frontiers_.recent_batch_count[qi];
    for (uint32_t k = 0; k < ring_n; ++k) {
        const auto& m = frontiers_.recent_batches[qi][k];
        if (m.vk_serial <= covered || m.vk_serial <= need)
            continue;
        bool conflicts = false;
        char code = 0;
        if (m.may_read_images) {
            if (m.has_unknown_pass || any_unbounded_img_phase ||
                Image::phase_masks_overlap(m.pass_mask, union_img_phases)) {
                conflicts = true;
                code = 'I';
            }
        }
        if (!conflicts && any_overlaps_buffer && m.may_access_buffers) {
            if (m.has_unknown_pass || any_unbounded_buf_phase ||
                Image::phase_masks_overlap(m.pass_mask, union_buf_phases)) {
                conflicts = true;
                code = 'B';
            }
        }
        if (conflicts) {
            need = m.vk_serial;
            { // M3: the async passes that really make a handed-off pool image wait (persisted for the next load's plan)
                const uint64_t* un = code == 'I' ? union_img_phases : union_buf_phases;
                bool grew = false;
                for (int w = 0; w < 4; ++w)
                    if (const uint64_t bits = m.pass_mask[w] & un[w]) {
                        const uint64_t old = conflict_pass_mask_[w].fetch_or(bits, std::memory_order_acq_rel);
                        grew |= (old | bits) != old;
                    }
                if (__builtin_expect(grew, 0))
                    persist_async_pass_mask();
            }
            if (__builtin_expect(handoff_log_on(), 0))
                handoff_log_conflict(imgs, count, m.pass_mask, m.may_read_images, m.may_access_buffers, m.has_unknown_pass);
            if (why_on) {
                note(code, 0, need);
                why.m_unknown = m.has_unknown_pass;
                why.m_pass_lo = 0xffff;
                why.m_pass_hi = 0;
                why.ov_pass = 0xffff;
                const uint64_t* un = code == 'I' ? union_img_phases : union_buf_phases;
                for (uint32_t pb = 0; pb < 256; ++pb) {
                    if (m.pass_mask[pb >> 6] & (1ull << (pb & 63))) {
                        if (why.m_pass_lo == 0xffff)
                            why.m_pass_lo = pb;
                        why.m_pass_hi = pb;
                        if (why.ov_pass == 0xffff && (un[pb >> 6] & (1ull << (pb & 63))))
                            why.ov_pass = pb;
                    }
                }
            }
        }
    }

    return finish((need > covered) ? need : 0);
}

bool VkDeviceContext::try_add_mem_timeline_wait_locked(uint32_t vk_q, std::vector<VkSemaphoreSubmitInfo>& out_waits,
                                                       VkSemaphore mem_sem, uint64_t value,
                                                       VkPipelineStageFlags2 stage_mask,
                                                       AdmittedBatch::PendingMemWait& out_pending) {
    out_pending = {};
    if (mem_sem == VK_NULL_HANDLE || vk_q >= kMaxQueues)
        return false;
    mem_waits_total_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t cur_epoch = mem_wait_epoch_.load(std::memory_order_acquire);
    QueueMemWaitTracker& tracker = mem_wait_trackers_[vk_q];
    if (tracker.epoch != cur_epoch) {
        tracker.reset();
        tracker.epoch = cur_epoch;
    }
    if (!device_lost_.load(std::memory_order_acquire) && tracker.is_dominated(mem_sem, value, stage_mask)) {
        mem_waits_elided_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    add_semaphore_wait(out_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, mem_sem, value, stage_mask, 0});
    out_pending = {mem_sem, value, stage_mask, cur_epoch};
    return true;
}

void VkDeviceContext::commit_mem_timeline_wait_locked(uint32_t vk_q,
                                                      const AdmittedBatch::PendingMemWait& pending) noexcept {
    if (pending.semaphore == VK_NULL_HANDLE || vk_q >= kMaxQueues)
        return;
    QueueMemWaitTracker& tracker = mem_wait_trackers_[vk_q];
    const uint64_t cur_epoch = mem_wait_epoch_.load(std::memory_order_acquire);
    if (device_lost_.load(std::memory_order_acquire) || cur_epoch != pending.epoch) {
        tracker.reset();
        tracker.epoch = cur_epoch;
        return;
    }
    tracker.record_acquired(pending.semaphore, pending.value, pending.stage_mask);
}

void VkDeviceContext::submit_standalone_q0_fixup(AdmittedBatch& batch, Retire& entry, bool track_stutter) {
    FixupPlan& fixup = batch.fixup;
    // Pre-record the fixup CB off both q0_submit_mutex_ and streamed_image_order_mutex_ whenever GPU detile does not
    // require the final q0 timeline serial for slice/heap-slot retirement tagging.
    Retire fix_retire = completion_.acquire_retire();
    fix_retire.vk_queue = 0;
    fix_retire.lane_fence_target = false; // helper q0 fixup, not the guest submission itself
    if (__builtin_expect(checking_mode(), 0))
        fix_retire.exec_frame = batch.item ? batch.item->exec_frame : frame_number();
    fix_retire.serial = 0; // only the main batch on `vk_q` advances completed_ticket_ for `item.ticket`
    fix_retire.exec_ticket = batch.item->ticket;
    fix_retire.release_objects.swap(entry.release_objects);

    const bool has_non_streamed = has_non_streamed_fixup_work(fixup);
    const bool prerecord_fixup = has_non_streamed && !fixup.prepared.has_gpu_detile();
    VkCommandBuffer fix = VK_NULL_HANDLE;
    if (prerecord_fixup) {
        const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
        fix = record_fixup_cb_locked(UINT64_MAX, fixup.init_barriers, fixup.stale, fixup.prepared, fixup.rebinds,
                                     fix_retire, &fixup.init_depth_clears, &fixup.arena_writes, &fixup.buffer_nulls);
        if (__builtin_expect(track_stutter, 0)) {
            const uint64_t fc_dt = now_monotonic_ns() - fc0;
            batch.sub_fixup_cb_ns += fc_dt;
            batch.cb_build_ns += fc_dt;
        }
    }

    uint64_t ql_ns = 0;
    QueueCommit commit(*this, 0, track_stutter ? &ql_ns : nullptr);
    if (__builtin_expect(track_stutter, 0))
        batch.sub_q0_lock_ns += ql_ns;
    const uint64_t fix_vk_serial = commit.vk_serial();
    fix_retire.vk_serial = fix_vk_serial;

    const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
    if (fix != VK_NULL_HANDLE) {
        stamp_fixup_buffer_serial(submit_bufs_, {fix, false}, 0, fix_vk_serial);
    } else if (has_non_streamed) {
        fix = record_fixup_cb_locked(fix_vk_serial, fixup.init_barriers, fixup.stale, fixup.prepared, fixup.rebinds,
                                     fix_retire, &fixup.init_depth_clears, &fixup.arena_writes, &fixup.buffer_nulls);
    }

    std::unique_lock<std::mutex> streamed_order_lk(streamed_image_order_mutex_, std::defer_lock);
    std::vector<VkSemaphoreSubmitInfo> streamed_init_waits;
    VkCommandBuffer streamed_init_cb = VK_NULL_HANDLE;
    if (__builtin_expect(!fixup.streamed_init_candidates.empty(), 0)) {
        streamed_order_lk.lock();
        VkPipelineStageFlags2 img_stages = 0;
        VkAccessFlags2 img_write = 0, img_rw = 0;
        fixup_image_barrier_masks(img_stages, img_write, img_rw);
        VkSemaphore detile_sem = streamed_textures_ ? streamed_textures_->detile_timeline() : VK_NULL_HANDLE;
        std::vector<VkImageMemoryBarrier2> streamed_barriers;
        streamed_barriers.reserve(fixup.streamed_init_candidates.size());
        for (Image* img : fixup.streamed_init_candidates) {
            if (!img->initialized.load(std::memory_order_acquire)) {
                streamed_barriers.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED,
                                                           VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                                           img_stages, img_rw));
                img->initialized.store(true, std::memory_order_release);
                img->streamed_guest_serial[0] = std::max(img->streamed_guest_serial[0], fix_vk_serial);
            } else if (detile_sem != VK_NULL_HANDLE) {
                const uint64_t ds = img->streamed_detile_serial.load(std::memory_order_acquire);
                if (ds > 0)
                    add_semaphore_wait(streamed_init_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                                             detile_sem, ds, img_stages, 0});
            }
        }
        if (!streamed_barriers.empty()) {
            streamed_init_cb = take_fixup_buffer_locked(fix_vk_serial, 0);
            if (!streamed_init_cb)
                stop_loudly("submit_worker: vkAllocateCommandBuffers failed for streamed init", 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(streamed_init_cb, &bi);
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = uint32_t(streamed_barriers.size());
            dep.pImageMemoryBarriers = streamed_barriers.data();
            vkCmdPipelineBarrier2(streamed_init_cb, &dep);
            vkEndCommandBuffer(streamed_init_cb);
            fixup.init_barriers.insert(fixup.init_barriers.end(), streamed_barriers.begin(), streamed_barriers.end());
        }
    }
    // Its brackets: a stamp before and after (gpu_timeline.h), on q0's family.
    std::vector<VkCommandBufferSubmitInfo> fix_cbs;
    GpuTimeline::Batch fb = gpu_timeline_.begin(2, 0, batch.item->ticket, batch.item->enqueue_tsc);
    const uint32_t fix_frame = batch.seg_frames.empty()
                                   ? uint32_t(batch.item ? batch.item->enqueue_frame : frame_number())
                                   : batch.seg_frames[0];
    t_wait_ab_frame = fix_frame; // gate 56
    if (streamed_init_cb != VK_NULL_HANDLE || fix != VK_NULL_HANDLE) {
        if (const uint32_t s = fb.stamp(GpuRun::Fixup, fix_frame, 0); s != UINT32_MAX)
            if (VkCommandBuffer cb = fb.cb(s, false))
                fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0});
        if (streamed_init_cb != VK_NULL_HANDLE)
            fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, streamed_init_cb, 0});
        if (fix != VK_NULL_HANDLE)
            fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, fix, 0});
        if (const uint32_t s = fb.stamp(GpuRun::None, 0, 0); s != UINT32_MAX)
            if (VkCommandBuffer cb = fb.cb(s, false))
                fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0});
    }
    fix_retire.cb_count = uint32_t(fix_cbs.size());
    if (__builtin_expect(track_stutter, 0)) {
        const uint64_t fc_dt = now_monotonic_ns() - fc0;
        batch.sub_fixup_cb_ns += fc_dt;
        batch.cb_build_ns += fc_dt;
    }

    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0], fix_vk_serial,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    std::vector<VkSemaphoreSubmitInfo> fix_waits;
    fix_waits.reserve(kMaxQueues + 1);
    AdmittedBatch::PendingMemWait pending_mem_wait{};
    if (batch.mem_sync.timeline != VK_NULL_HANDLE)
        try_add_mem_timeline_wait_locked(
            0, fix_waits, batch.mem_sync.timeline, batch.mem_sync.value,
            fixup_mem_wait_stages(!fixup.stale.empty(), fixup.init_barriers, !fixup.init_depth_clears.empty()),
            pending_mem_wait);
    // A16 + P1-04 + Phase 3 Rank 2: Order visible/shared fixup mutations on q0 after unwaited peer async-queue work
    // (strictly prior to this batch, so acyclic); brand-new exclusive image init/first-detile batches and already-
    // waited peer serials skip redundant waits.
    append_fixup_async_reader_waits_locked(fixup, fix_waits);
    for (const auto& sw : streamed_init_waits)
        add_semaphore_wait(fix_waits, sw);
    uint64_t waited_peer[kMaxQueues]{};
    for (const auto& w : fix_waits) {
        if (!stage_mask_covers_queue(w.stageMask, /*compute_only_queue=*/false, caps_.native_rt,
                                     caps_.native_rt_maintenance1))
            continue;
        for (uint32_t qi = 1; qi < vk_queue_count_; ++qi) {
            if (w.semaphore == timelines_[qi] && w.value > waited_peer[qi])
                waited_peer[qi] = w.value;
        }
    }
    const uint32_t fix_wait_count = uint32_t(fix_waits.size());
    if (__builtin_expect(RuntimeInvariants::enabled() && fix_wait_count > 0, 0))
        RuntimeInvariants::instance().on_queue_waits(0, fix_waits.data(), fix_wait_count, timelines_, vk_queue_count_);
    fix_retire.wait_count = std::min<uint32_t>(fix_wait_count, 8);
    for (uint32_t wi = 0; wi < fix_retire.wait_count; ++wi)
        fix_retire.waits[wi] = {fix_waits[wi].semaphore, fix_waits[wi].value};
    memory::Submitter::SubmitJob job{queues_[0], std::move(fix_waits),          std::move(fix_cbs), {sig},
                                     {},         memory::Submitter::Site::Fixup};
    if (dedicated_compute())
        check_batch_waits(0, job.info(), true);
    record_q0_submitted_waits_for_test(job.info());
    job.post_tsc = fb.post_tsc();
    job.flow = batch.item->ticket;
    fix_retire.brackets = fb.finish();
    job.on_done = [this, sig](VkResult res) {
        if (res == VK_SUCCESS) {
            note_vk_submitted(0, sig.value);
        } else {
            invalidate_mem_wait_trackers();
            if (res == VK_ERROR_DEVICE_LOST)
                stop_device_lost("vkQueueSubmit2.fixup", 0, sig.value);
            else
                stop_loudly("ExecuteCommandLists: fixup vkQueueSubmit2 failed on the submission thread", 0);
        }
    };
    commit.post_and_publish([&] { submitter_.post_submit(std::move(job)); });
    if (streamed_order_lk.owns_lock())
        streamed_order_lk.unlock();
    commit_mem_timeline_wait_locked(0, pending_mem_wait);
    if (pending_mem_wait.semaphore != VK_NULL_HANDLE && pending_mem_wait.value > 0)
        gpu_memory_.note_q0_timeline_wait(batch.mem_sync.timeline_causes, pending_mem_wait.value);
    for (uint32_t qi = 1; qi < vk_queue_count_; ++qi) {
        if (waited_peer[qi] > frontiers_.last_waited_peer[0][qi])
            frontiers_.last_waited_peer[0][qi] = waited_peer[qi];
    }
    fixup.prepared.submitted(fix_vk_serial, fix_retire);
    if (fixup.has_image_work())
        advance_atomic_max(frontiers_.last_global_fixup_q0, fix_vk_serial);
    if (fixup.has_arena_writes || fixup.has_buffer_nulls)
        advance_atomic_max(frontiers_.last_arena_fixup_q0, fix_vk_serial);
    {
        const uint64_t fix_pass_mask[4]{};
        const bool fix_has_aliased_img = fixup.has_aliased_init;
        const bool fix_has_aliased_buf = fixup.has_aliased_buffer_init || fixup.has_arena_writes;
        record_peer_batch_meta_locked(0, fix_vk_serial, fix_pass_mask,
                                      /*has_unknown_pass=*/fix_has_aliased_img || fix_has_aliased_buf,
                                      /*may_read_images=*/fix_has_aliased_img,
                                      /*may_access_buffers=*/fix_has_aliased_buf);
    }
    if (__builtin_expect(fault_history_.detailed(), 0)) {
        for (Image* img : fixup.stale)
            fault_history_.note_image_use(img->image_id, 0, fix_vk_serial, batch.item->ticket, 0, "detile");
        for (Image* img : submit_bufs_.scratch_init)
            fault_history_.note_image_use(img->image_id, 0, fix_vk_serial, batch.item->ticket, 0, "init");
    }
    for (Image* img : submit_bufs_.scratch_init) {
        stamp_image_writer_frontier(img, 0, fix_vk_serial, true);
        img->initialized.store(true, std::memory_order_release);
        img->published_to_gpu.store(true, std::memory_order_release);
        img->newly_created_unpublished.store(false, std::memory_order_release);
    }
    submit_bufs_.scratch_init.clear();
    for (Image* img : fixup.stale) {
        img->published_to_gpu.store(true, std::memory_order_release);
        img->newly_created_unpublished.store(false, std::memory_order_release);
        stamp_image_writer_frontier(img, 0, fix_vk_serial, true);
    }
    for (const PendingDescriptorRebind& rb : fixup.rebinds) {
        if (!rb.image)
            continue;
        rb.image->published_to_gpu.store(true, std::memory_order_release);
        rb.image->newly_created_unpublished.store(false, std::memory_order_release);
        stamp_image_writer_frontier(rb.image, 0, fix_vk_serial, true);
    }
    fixup.release_active_writers();
    commit.finish_and_unlock(std::move(fix_retire));
}

void VkDeviceContext::submit_buffer_nulls_fixup_on_worker() {
    if (!heaps_.has_pending_buffer_nulls() || device_lost_.load(std::memory_order_acquire))
        return;
    submit_bufs_.scratch_init.clear();
    AdmittedBatch batch{};
    ParkedItem synthetic{};
    synthetic.lane = 0;
    synthetic.ticket = 0;
    batch.item = &synthetic;
    heaps_.take_pending_gpu_buffer_nulls(batch.fixup.buffer_nulls);
    if (batch.fixup.buffer_nulls.empty())
        return;
    batch.fixup.has_buffer_nulls = true;
    Retire dummy_entry{};
    submit_standalone_q0_fixup(batch, dummy_entry, /*track_stutter=*/false);
}

VkCommandBuffer VkDeviceContext::record_profile_resets_locked(const AdmittedBatch& batch, uint32_t vk_q,
                                                              uint64_t vk_serial) {
    if (__builtin_expect(batch.readback_recordings.empty(), 1) ||
        std::none_of(batch.readback_recordings.begin(), batch.readback_recordings.end(),
                     [](const Recording* rec) { return rec->profile_ts_used != 0; }))
        return VK_NULL_HANDLE;
    // A closed list runs again unchanged (repeat replay), so its recorded stamps need their queries reset before each
    // execution: here, exactly the [0, profile_ts_used) they write, ahead of the batch's first segment. Measured on the
    // RTX 5080, a reset of a whole 4096-query pool inside each list cost ~11 us a list; an exact one ~0.7 us.
    VkCommandBuffer cb = take_fixup_buffer_locked(vk_serial, vk_q);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!cb || vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS)
        stop_loudly("submit_worker: could not begin the frame-profile query reset", 0);
    for (const Recording* rec : batch.readback_recordings) {
        for (size_t pi = 0; pi < rec->profile_ts_pools.size(); ++pi) {
            const uint32_t base = uint32_t(pi) * Recording::kProfileTsPerPool;
            if (base >= rec->profile_ts_used)
                break;
            vkCmdResetQueryPool(cb, rec->profile_ts_pools[pi], 0,
                                std::min(Recording::kProfileTsPerPool, rec->profile_ts_used - base));
        }
    }
    if (vkEndCommandBuffer(cb) != VK_SUCCESS)
        stop_loudly("submit_worker: could not finish the frame-profile query reset", 0);
    return cb;
}

VkCommandBuffer
VkDeviceContext::record_seg_query_resets_cb_locked(uint64_t serial, uint32_t vk_q, uint32_t seg_ord,
                                                   const std::vector<Recording::Segment::QueryReset>& resets) {
    VkCommandBuffer cb = take_fixup_buffer_locked(serial, vk_q);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!cb || vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS)
        stop_loudly("submit_worker: could not begin segment query resets", 0);
    if (serial == UINT64_MAX)
        debug_labels_.begin(cb, "seg query resets s%u", seg_ord);
    else
        debug_labels_.begin(cb, "seg query resets v%llu s%u", (unsigned long long)serial, seg_ord);
    if (seg_ord > 0) {
        // Order any earlier segment's query reads (CopyQueryPoolResults) or occlusion writes in the same batch before
        // resetting reused query slots for this segment (execution dependency only; zero cache flush).
        const bool home_compute = dedicated_compute() && vk_q != 0;
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask =
            VK_PIPELINE_STAGE_2_COPY_BIT | (home_compute ? 0ull : VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT);
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &dep);
    }
    for (const auto& r : resets)
        vkCmdResetQueryPool(cb, r.pool, r.first, r.count);
    debug_labels_.end(cb);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS)
        stop_loudly("submit_worker: could not finish segment query resets", 0);
    return cb;
}

VkCommandBuffer VkDeviceContext::record_inline_handoff_cb_locked(uint64_t serial, uint32_t vk_q, uint32_t seg_ord,
                                                                 const AdmittedBatch::InlineHandoff* items,
                                                                 size_t count) {
    const bool home_compute = dedicated_compute() && vk_q != 0;
    VkPipelineStageFlags2 img_stages = 0;
    VkAccessFlags2 img_write = 0, img_rw = 0;
    fixup_image_barrier_masks(img_stages, img_write, img_rw);
    if (home_compute && !conservative_barriers()) {
        img_stages &= ~VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        img_write &= ~(VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        img_rw &= ~(VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    }
    std::vector<std::pair<Image*, VkImageMemoryBarrier2>> pre_init_barriers;
    std::vector<std::pair<Image*, VkImageMemoryBarrier2>> handoff_barriers;
    std::vector<Image*> handoff_depth_clears;
    pre_init_barriers.reserve(count);
    handoff_barriers.reserve(count);
    for (size_t idx = 0; idx < count; ++idx) {
        const auto& ho = items[idx];
        Image* img = ho.img;
        if (ho.pre_alias_init) {
            pre_init_barriers.push_back(
                {img, layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                     img_stages, img_write, img_stages, img_rw)});
        } else if (!home_compute && img->rt_pool_is_placed_alias && img->rt_pool_shared_memory &&
                   (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && (img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
            handoff_depth_clears.push_back(img);
        } else {
            handoff_barriers.push_back(
                {img, layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                     img_stages, img_write, img_stages, img_rw)});
        }
    }
    VkCommandBuffer hcb = take_fixup_buffer_locked(serial, vk_q);
    if (!hcb)
        stop_loudly("submit_worker: vkAllocateCommandBuffers failed for inline RT-pool handoff", 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(hcb, &bi);
    if (serial == UINT64_MAX)
        debug_labels_.begin(hcb, "rt-pool handoff s%u", seg_ord);
    else
        debug_labels_.begin(hcb, "rt-pool handoff v%llu s%u", (unsigned long long)serial, seg_ord);
    // Memory aliasing: an image barrier on image B scopes availability to B, and Vulkan defines each barrier in a
    // single VkDependencyInfo as an independent dependency. Issue a preceding image-stage memory barrier so reads and
    // writes through any overlapping aliased image A on the same VkDeviceMemory finish BEFORE B's UNDEFINED ->
    // GENERAL/TRANSFER_DST transition executes, and serialize any overlapping transitions.
    VkMemoryBarrier2 alias_mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    alias_mem.srcStageMask = img_stages;
    alias_mem.srcAccessMask = img_write;
    alias_mem.dstStageMask = img_stages;
    alias_mem.dstAccessMask = img_rw;
    VkDependencyInfo alias_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    alias_dep.memoryBarrierCount = 1;
    alias_dep.pMemoryBarriers = &alias_mem;
    vkCmdPipelineBarrier2(hcb, &alias_dep);

    auto emit_serialized_barriers = [&](const std::vector<std::pair<Image*, VkImageMemoryBarrier2>>& list) {
        if (list.empty())
            return;
        auto overlaps_pool = [](const Image* a, const Image* b) noexcept {
            if (!a || !b || !a->rt_pool_shared_memory || !b->rt_pool_shared_memory)
                return false;
            if (a == b)
                return true;
            if (!a->memory || a->memory != b->memory || !a->memory_bytes || !b->memory_bytes)
                return false;
            const uint64_t a_end =
                a->memory_bytes <= UINT64_MAX - a->memory_offset ? a->memory_offset + a->memory_bytes : UINT64_MAX;
            const uint64_t b_end =
                b->memory_bytes <= UINT64_MAX - b->memory_offset ? b->memory_offset + b->memory_bytes : UINT64_MAX;
            return a->memory_offset < b_end && b->memory_offset < a_end;
        };
        std::vector<Image*> batch_imgs;
        std::vector<VkImageMemoryBarrier2> batch_ibs;
        batch_imgs.reserve(list.size());
        batch_ibs.reserve(list.size());
        auto flush_handoff_batch = [&]() {
            if (batch_ibs.empty())
                return;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = uint32_t(batch_ibs.size());
            dep.pImageMemoryBarriers = batch_ibs.data();
            vkCmdPipelineBarrier2(hcb, &dep);
            batch_imgs.clear();
            batch_ibs.clear();
        };
        for (const auto& [img, ib] : list) {
            bool overlaps = false;
            for (const Image* prev : batch_imgs) {
                if (overlaps_pool(prev, img)) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) {
                flush_handoff_batch();
                vkCmdPipelineBarrier2(hcb, &alias_dep);
            }
            batch_imgs.push_back(img);
            batch_ibs.push_back(ib);
        }
        flush_handoff_batch();
    };

    if (!pre_init_barriers.empty()) {
        emit_serialized_barriers(pre_init_barriers);
        // Re-serialize before the primary first-use peer takes ownership of the shared memory.
        vkCmdPipelineBarrier2(hcb, &alias_dep);
    }
    emit_serialized_barriers(handoff_barriers);
    if (!handoff_depth_clears.empty()) {
        std::vector<VkImageMemoryBarrier2> pre_clear;
        std::vector<VkImageMemoryBarrier2> post_clear;
        pre_clear.reserve(handoff_depth_clears.size());
        post_clear.reserve(handoff_depth_clears.size());
        for (Image* img : handoff_depth_clears) {
            pre_clear.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED,
                                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, img_stages, img_write,
                                               VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
            post_clear.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                                VK_ACCESS_2_TRANSFER_WRITE_BIT, img_stages, img_rw));
        }
        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.imageMemoryBarrierCount = uint32_t(pre_clear.size());
        pre_dep.pImageMemoryBarriers = pre_clear.data();
        vkCmdPipelineBarrier2(hcb, &pre_dep);
        const VkClearDepthStencilValue cdv{1.0f, 0u};
        for (Image* img : handoff_depth_clears) {
            VkImageSubresourceRange sr{img->aspects, 0u, std::max(1u, img->mips), 0u, std::max(1u, img->layers)};
            vkCmdClearDepthStencilImage(hcb, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cdv, 1u, &sr);
        }
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.imageMemoryBarrierCount = uint32_t(post_clear.size());
        post_dep.pImageMemoryBarriers = post_clear.data();
        vkCmdPipelineBarrier2(hcb, &post_dep);
    }
    debug_labels_.end(hcb);
    vkEndCommandBuffer(hcb);
    return hcb;
}

void VkDeviceContext::assemble_batch_commands_and_waits_locked(AdmittedBatch& batch, VkCommandBuffer fix_cb,
                                                               uint64_t vk_serial, Retire& entry,
                                                               std::vector<BufferRun>& away, bool track_stutter,
                                                               uint64_t& fixup_xq_wait, uint64_t& rt_reader_wait_count,
                                                               uint64_t& rt_consumer_waits_elided,
                                                               uint64_t& tlas_pub_waits_elided) {
    const uint32_t vk_q = batch.vk_q;
    submit_bufs_.scratch_cbs.clear();
    submit_bufs_.split_forks.clear();
    std::vector<std::pair<uint32_t, uint32_t>> split_fork_ends; // a culling segment's fork id -> the index after it
    std::vector<uint32_t> mb_pending; // gate 73: M-b forks (indices in split_forks) not joined yet
    auto mb_join_now = [&] {
        for (const uint32_t k : mb_pending)
            submit_bufs_.split_forks[k].join_at = uint32_t(submit_bufs_.scratch_cbs.size());
        mb_pending.clear();
    };
    bool mb_join_next = false; // gate 77: join the pending forks before the next buffer queue 0 appends
    bool last_compute = dedicated_compute() && vk_q != 0; // the family of the buffer appended last
    auto push_cb = [&](VkCommandBuffer cmd, bool compute) {
        const uint32_t i = uint32_t(submit_bufs_.scratch_cbs.size());
        last_compute = compute;
        submit_bufs_.scratch_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0});
        if (__builtin_expect(dedicated_compute() && compute != bool(vk_q), 0)) {
            if (!away.empty() && away.back().second == i)
                ++away.back().second;
            else
                away.emplace_back(i, i + 1);
        }
    };
    // Submission brackets (gpu_timeline.h): bracket(next) before each run's first buffer stamps the end of the run
    // before it, on that run's family and queue (a buffer of the other family goes to the other queue,
    // submit_family_batch); bracket(None) after the last buffer ends the last run. A run with no buffer gets no stamp,
    // and the lists' segments in a row are one run (labelled with the first's frame). The opening stamp waits until
    // the first real buffer is appended so it shares that buffer's family (keeping graphics-first excursions at index 0
    // for submit_family_batch's coalesced shortcut).
    GpuTimeline::Batch& br = batch.brackets;
    size_t at_stamp = SIZE_MAX;
    GpuRun open = GpuRun::None;
    bool opening_pending = false;
    GpuRun opening_run = GpuRun::None;
    uint32_t opening_frame = 0;
    auto emit_stamp = [&](GpuRun next, uint32_t frame, bool fam) {
        open = next;
        const uint32_t q = !dedicated_compute() || fam == (vk_q != 0) ? vk_q : (vk_q ? 0u : 1u);
        const uint32_t s = br.stamp(next, frame, q);
        if (s == UINT32_MAX)
            return;
        if (VkCommandBuffer cb = br.cb(s, fam)) {
            push_cb(cb, fam);
            at_stamp = submit_bufs_.scratch_cbs.size();
            ++batch.bracket_cbs;
        }
    };
    auto append = [&](VkCommandBuffer cmd, bool compute) {
        if (__builtin_expect(opening_pending, 0)) {
            opening_pending = false;
            emit_stamp(opening_run, opening_frame, compute);
        }
        push_cb(cmd, compute);
    };
    // A segment's own buffer goes in unless it carries nothing the card must run (Recording::Segment::cb_skip):
    // its builder resets and RT ops around it still do, in the same order.
    auto append_segment_cb = [&](const Recording::Segment& seg) {
        const uint8_t content = seg.cb_content;
        struct ForkEnd { // a culling segment's fork point: after whatever this segment appends (perf-frametime)
            const Recording::Segment& s;
            std::vector<std::pair<uint32_t, uint32_t>>& ends;
            std::vector<VkCommandBufferSubmitInfo>& cbs;
            ~ForkEnd() {
                if (__builtin_expect(s.split_fork_id != 0, 0))
                    ends.push_back({s.split_fork_id, uint32_t(cbs.size())});
            }
        } fork_end{seg, split_fork_ends, submit_bufs_.scratch_cbs};
        // gate 73: queue 0 waits for the pending offloads from a join segment, and before any segment that signals a
        // game sync cell (a waiter on it, on any queue, may read what the offloads write)
        if (__builtin_expect(!mb_pending.empty() && (seg.mb_join || !seg.signals.empty() || mb_join_next), 0)) {
            mb_join_now();
            mb_join_next = false;
        }
        if (__builtin_expect(seg.mb_offload, 0) && !seg.cb_skip) { // gate 73: fork it onto the M-b queue
            const bool eligible = vk_q == 0 && dedicated_compute() && mb_queue_ != VK_NULL_HANDLE &&
                                  seg.waits.empty() && seg.signals.empty() && seg.alias_events.empty() &&
                                  seg.rt_ops.empty() && seg.dlss_evals.empty() && seg.dlss_nr_evals.empty() &&
                                  !seg.pre_cmd && seg.emitted_pool_handoffs.empty() && !seg.host_writes;
            if (eligible) {
                mb_pending.push_back(uint32_t(submit_bufs_.split_forks.size()));
                submit_bufs_.split_forks.push_back(
                    {uint32_t(submit_bufs_.scratch_cbs.size()), UINT32_MAX, seg.cmd, true});
                if (++mb_forks_submitted_ % 5000u == 1u)
                    std::fprintf(stderr, "[gfx] M-b: %llu offload segments forked onto the M-b queue, %llu run in line\n",
                                 static_cast<unsigned long long>(mb_forks_submitted_),
                                 static_cast<unsigned long long>(mb_forks_refused_));
                return;
            }
            mb_join_now(); // fail closed: an offload the M-b queue cannot take runs in line, in order
            ++mb_forks_refused_;
        }
        if (seg.cb_skip) {
            if (seg.crumb_reset_slot != UINT32_MAX)
                reset_breadcrumb_on_host(seg.crumb_reset_slot, seg.diag_rec_id);
            if (content == 0)
                ++batch.cbs_elided_empty;
            else
                ++batch.cbs_elided_barrier;
            return;
        }
        if (__builtin_expect(seg.pre_cmd != VK_NULL_HANDLE, 0)) { // split geometry prologue (perf-frametime)
            uint32_t fork_at = UINT32_MAX;
            if (seg.pre_async)
                for (const auto& [id, at] : split_fork_ends)
                    if (id == seg.pre_fork_id)
                        fork_at = at;
            if (fork_at != UINT32_MAX && vk_q == 0 && dedicated_compute())
                submit_bufs_.split_forks.push_back({fork_at, uint32_t(submit_bufs_.scratch_cbs.size()), seg.pre_cmd});
            else
                append(seg.pre_cmd, seg.pre_async ? true : seg.compute_family); // in line (async: an other-family run)
        }
        append(seg.cmd, seg.compute_family);
        switch (content & ~Recording::kSegCbBarrier) {
        case 0:
            batch.cbs_barrier_only += content == Recording::kSegCbBarrier;
            break;
        case Recording::kSegCbMarker:
            ++batch.cbs_marker_only;
            break;
        case Recording::kSegCbTimestamp:
            ++batch.cbs_timestamp_only;
            break;
        case Recording::kSegCbQuery:
            ++batch.cbs_query_only;
            break;
        default:
            break;
        }
    };
    auto bracket = [&](GpuRun next, uint32_t frame) {
        if (!br.on())
            return;
        if (opening_pending) {
            if (next == GpuRun::None) {
                opening_pending = false;
                return;
            }
            opening_run = next;
            opening_frame = frame;
            return;
        }
        if (submit_bufs_.scratch_cbs.empty()) {
            if (next != GpuRun::None) {
                opening_pending = true;
                opening_run = next;
                opening_frame = frame;
            }
            return;
        }
        if (at_stamp == submit_bufs_.scratch_cbs.size()) {
            br.relabel(next, frame);
            open = next;
            return;
        }
        if (next == GpuRun::List && open == GpuRun::List)
            return;
        emit_stamp(next, frame, last_compute);
    };
    const bool have_prerecorded = (tls_prerecorded_main.owner == this && tls_prerecorded_main.batch == &batch);
    const uint32_t frame0 = batch.seg_frames.empty() ? uint32_t(batch.item ? batch.item->enqueue_frame : frame_number())
                                                     : batch.seg_frames[0];
    t_wait_ab_frame = frame0; // gate 56
    bracket(GpuRun::List, frame0); // the batch's start
    // gpu_op's query resets (they touch only its own queries, so their place among the leading buffers is free): in
    // the first run, whatever it turns out to be.
    if (VkCommandBuffer resets = have_prerecorded ? tls_prerecorded_main.profile_resets_cb
                                                  : record_profile_resets_locked(batch, vk_q, vk_serial)) {
        append(resets, dedicated_compute() && vk_q != 0);
        at_stamp = submit_bufs_.scratch_cbs.size();
    }
    const VkCommandBuffer inline_streamed_init_cb =
        have_prerecorded ? tls_prerecorded_main.streamed_init_cb : VK_NULL_HANDLE;
    if (inline_streamed_init_cb || fix_cb) {
        bracket(GpuRun::Fixup, frame0);
        if (inline_streamed_init_cb)
            append(inline_streamed_init_cb, false);
        if (fix_cb)
            append(fix_cb, false);
    }
    // Past this index, the buffers the batch's segments run (RT publish, resets, segment and RT buffers, the item's
    // extra): with none of them, no translated shader runs to write the fault mailbox.
    const size_t first_segment_cb = submit_bufs_.scratch_cbs.size();
    if (__builtin_expect(batch.item && batch.item->p3_pre_cb != VK_NULL_HANDLE && vk_q == 0, 0)) { // gate 79
        append(batch.item->p3_pre_cb, /*compute=*/false);
        p3_tag_cb(batch.item->p3_pre_cb, vk_serial);
        batch.item->p3_pre_cb = VK_NULL_HANDLE;
    }
    // take_fixup_buffer_locked(.., vk_q) allocates from vk_q's own family, so RT command buffers never leave the lane.
    const bool home_compute = dedicated_compute() && vk_q != 0;
    bool rt_published = have_prerecorded ? tls_prerecorded_main.rt_published : false;
    bool rt_recorded = have_prerecorded ? tls_prerecorded_main.rt_recorded : false;
    bool rt_in_place_as_update = have_prerecorded ? tls_prerecorded_main.rt_in_place_as_update : false;
    uint32_t submit_prof_op_idx = uint32_t(entry.submit_profile_spans.size()) + 1u;
    if (have_prerecorded) {
        if (tls_prerecorded_main.tlas_pub_cb != VK_NULL_HANDLE) {
            bracket(GpuRun::Rt, frame0);
            append(tls_prerecorded_main.tlas_pub_cb, home_compute);
        }
        size_t extra_cursor = 0;
        const auto& extras = tls_prerecorded_main.seg_extras;
        for (uint32_t seg_ord = 0; seg_ord < uint32_t(batch.segs.size()); ++seg_ord) {
            Recording::Segment* seg = batch.segs[seg_ord];
            const uint32_t seg_frame = seg_ord < batch.seg_frames.size() ? batch.seg_frames[seg_ord] : frame0;
            const PreRecordedSegExtra* ex = (extra_cursor < extras.size() && extras[extra_cursor].seg_ord == seg_ord)
                                                ? &extras[extra_cursor++]
                                                : nullptr;
            if (ex && ex->handoff_cb != VK_NULL_HANDLE) {
                bracket(GpuRun::List, seg_frame);
                append(ex->handoff_cb, /*compute=*/home_compute);
            }
            if (ex && ex->query_resets_cb != VK_NULL_HANDLE) {
                bracket(GpuRun::List, seg_frame);
                append(ex->query_resets_cb, /*compute=*/home_compute);
            }
            if (!seg->cb_skip || !seg->dlss_evals.empty() || !seg->dlss_nr_evals.empty())
                bracket(GpuRun::List, seg_frame);
            append_segment_cb(*seg);
            if (ex && ex->dlss_cb != VK_NULL_HANDLE) {
                if (ex->dlss_mb && ex->p3_signal) { // gate 79: snapshot on queue 0, then the fork; no join here
                    if (ex->p3_copy_in) {
                        append(ex->p3_copy_in, /*compute=*/false);
                        p3_tag_cb(ex->p3_copy_in, vk_serial);
                    }
                    submit_bufs_.split_forks.push_back({uint32_t(submit_bufs_.scratch_cbs.size()), UINT32_MAX,
                                                        ex->dlss_cb, true, ex->p3_signal});
                    if (++p3_dlss_forks_ % 1000u == 1u)
                        std::fprintf(stderr, "[gfx] P3: %llu DLSS evaluations forked with a deferred join\n",
                                     static_cast<unsigned long long>(p3_dlss_forks_));
                } else if (ex->dlss_mb) { // gate 78: fork onto the M-b queue, joined before queue 0's next buffer
                    mb_pending.push_back(uint32_t(submit_bufs_.split_forks.size()));
                    submit_bufs_.split_forks.push_back(
                        {uint32_t(submit_bufs_.scratch_cbs.size()), UINT32_MAX, ex->dlss_cb, true});
                    mb_join_next = true;
                    if (++p3_dlss_forks_ % 1000u == 1u)
                        std::fprintf(stderr, "[gfx] M-b P3: %llu DLSS evaluations forked onto the M-b queue (pre-recorded)\n",
                                     static_cast<unsigned long long>(p3_dlss_forks_));
                } else {
                    append(ex->dlss_cb, /*compute=*/false);
                }
            }
            if (ex && ex->rt_cb != VK_NULL_HANDLE) {
                bracket(GpuRun::Rt, seg_frame);
                append(ex->rt_cb, home_compute);
            }
        }
        if (batch.item_finished && batch.item->extra)
            append(batch.item->extra, false);
        if (__builtin_expect(batch.item_finished && batch.item->p3_post_cb != VK_NULL_HANDLE && vk_q == 0, 0)) {
            append(batch.item->p3_post_cb, false); // gate 79: frame N+1's depth back, after the tail's last list
            p3_tag_cb(batch.item->p3_post_cb, vk_serial);
            batch.item->p3_post_cb = VK_NULL_HANDLE;
        }
        if (tls_prerecorded_main.cpu_reads_tail_cb != VK_NULL_HANDLE)
            append(tls_prerecorded_main.cpu_reads_tail_cb, false);
        tls_prerecorded_main.reset();
    } else {
        if (caps_.native_rt && rt_manager_.needs_tlas_publish()) {
            VkCommandBuffer rt_cb = take_fixup_buffer_locked(vk_serial, vk_q);
            if (!rt_cb)
                stop_loudly("submit_worker: vkAllocateCommandBuffers failed for pending RtTlasTable publish", 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(rt_cb, &bi);
            debug_labels_.begin(rt_cb, "rt tlas v%llu", (unsigned long long)vk_serial);
            uint32_t rt_ts = UINT32_MAX;
            uint64_t rt_frame = 0;
            if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(rt_frame), 0)) {
                rt_ts = alloc_submit_ts_pair_locked();
                vkCmdResetQueryPool(rt_cb, fixup_ts_pool_, rt_ts, 2);
                vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts);
            }
            bool flushed_table = false;
            const uint64_t rt0 = track_stutter ? now_monotonic_ns() : 0;
            const RtOpResult res = rt_manager_.flush_pending_tlas_publish(rt_cb, batch.item->ticket, entry.callbacks,
                                                                          &flushed_table, home_compute);
            if (__builtin_expect(track_stutter, 0))
                batch.sub_rt_admit_ns += now_monotonic_ns() - rt0;
            if (__builtin_expect(rt_ts != UINT32_MAX, 0)) {
                vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts + 1);
                if (flushed_table) {
                    Retire::SubmitProfileSpan sp{};
                    sp.kind = Recording::kProfileRtTlasPublish;
                    sp.ts_begin = rt_ts;
                    sp.frame = rt_frame;
                    sp.op_idx = submit_prof_op_idx++;
                    sp.dim0 = 1;
                    sp.wg0 = 1;
                    entry.submit_profile_spans.push_back(sp);
                }
            }
            debug_labels_.end(rt_cb);
            vkEndCommandBuffer(rt_cb);
            if (!res.ok) {
                {
                    std::lock_guard<std::mutex> lk(rt_err_mutex_);
                    last_rt_error_ = res;
                }
                if (rt_stop_on_error_.load(std::memory_order_acquire))
                    stop_loudly(res.why.c_str(), 0);
            }
            // Emit ahead of the batch's recordings so shaders in segment 0 see the updated table.
            bracket(GpuRun::Rt, frame0);
            append(rt_cb, home_compute);
            rt_published |= flushed_table;
            rt_recorded |= flushed_table;
        }
        size_t handoff_cursor = batch.folded_fixup.inline_handoff_count;
        for (uint32_t seg_ord = 0; seg_ord < uint32_t(batch.segs.size()); ++seg_ord) {
            Recording::Segment* seg = batch.segs[seg_ord];
            const uint32_t seg_frame = seg_ord < batch.seg_frames.size() ? batch.seg_frames[seg_ord] : frame0;
            if (__builtin_expect(handoff_cursor < batch.inline_handoffs.size() &&
                                     batch.inline_handoffs[handoff_cursor].before_seg_ord == seg_ord,
                                 0)) {
                const size_t start = handoff_cursor;
                while (handoff_cursor < batch.inline_handoffs.size() &&
                       batch.inline_handoffs[handoff_cursor].before_seg_ord == seg_ord) {
                    ++handoff_cursor;
                }
                VkCommandBuffer hcb = record_inline_handoff_cb_locked(
                    vk_serial, vk_q, seg_ord, batch.inline_handoffs.data() + start, handoff_cursor - start);
                bracket(GpuRun::List, seg_frame);
                append(hcb, /*compute=*/home_compute);
            }
            if (__builtin_expect(!seg->cb_skip && !seg->query_resets.empty(), 0)) {
                VkCommandBuffer qcb = record_seg_query_resets_cb_locked(vk_serial, vk_q, seg_ord, seg->query_resets);
                bracket(GpuRun::List, seg_frame);
                append(qcb, /*compute=*/home_compute);
            }
            if (!seg->cb_skip || !seg->dlss_evals.empty() || !seg->dlss_nr_evals.empty())
                bracket(GpuRun::List, seg_frame);
            append_segment_cb(*seg);
            if (__builtin_expect(!seg->dlss_rr_commits.empty(), 0))
                dlss_rr_commit_captures_submit(seg->dlss_rr_commits, batch.item->enqueue_frame);
            if (__builtin_expect(!seg->dlss_rr_pre_transp_commits.empty(), 0))
                dlss_rr_commit_pre_transp_captures_submit(seg->dlss_rr_pre_transp_commits, batch.item->enqueue_frame);
            if (__builtin_expect(!seg->dlss_evals.empty() || !seg->dlss_nr_evals.empty(), 0)) {
                // gate 77 (GFX_MB_P3): DLSS on the M-b compute queue, a fork joined before queue 0's next buffer
                const bool p3_dlss = vk_q == 0 && mb_queue_ != VK_NULL_HANDLE && dedicated_compute() &&
                                     seg->dlss_nr_evals.empty() && mb_p3_on(batch.item->enqueue_frame);
                VkCommandBuffer dlss_cb = p3_dlss ? take_fixup_buffer_locked(vk_serial, vk_q, false, /*force_compute=*/true)
                                                  : take_fixup_buffer_locked(vk_serial, vk_q, /*force_universal=*/true);
                dlss_detail::tl_dlss_compute_queue = p3_dlss;
                if (!dlss_cb)
                    stop_loudly("submit_worker: vkAllocateCommandBuffers failed for DLSS evaluate", 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(dlss_cb, &bi);
                debug_labels_.begin(dlss_cb, "dlss eval v%llu", (unsigned long long)vk_serial);
                uint64_t dlss_frame = 0;
                uint32_t dlss_ts = UINT32_MAX;
                if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(dlss_frame), 0)) {
                    dlss_ts = alloc_submit_ts_pair_locked();
                    vkCmdResetQueryPool(dlss_cb, fixup_ts_pool_, dlss_ts, 2);
                    vkCmdWriteTimestamp2(dlss_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, dlss_ts);
                }
                for (const Recording::DlssEvalOp& ev : seg->dlss_evals) {
                    if (!dlss_sr_submit_record_evaluate(dlss_cb, ev, batch.item->enqueue_frame, entry))
                        stop_loudly("DlssEvaluate: submit-time NGX evaluation failed (see stderr)", 0);
                    if (ev.diag_op_idx != UINT32_MAX && ev.rec && ev.rec->breadcrumb_slot != UINT32_MAX)
                        write_breadcrumb(dlss_cb, ev.rec->breadcrumb_slot, ev.diag_op_idx + 1,
                                         breadcrumb_mode() == BreadcrumbMode::Full);
                }
                for (const Recording::DlssNrEvalOp& nr_ev : seg->dlss_nr_evals)
                    (void)dlss_nr_submit_record_evaluate(dlss_cb, nr_ev, batch.item->enqueue_frame, entry);
                if (__builtin_expect(dlss_ts != UINT32_MAX, 0)) {
                    vkCmdWriteTimestamp2(dlss_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, dlss_ts + 1);
                    Retire::SubmitProfileSpan sp{};
                    sp.kind = Recording::kProfileDlss;
                    sp.ts_begin = dlss_ts;
                    sp.frame = dlss_frame;
                    sp.op_idx = submit_prof_op_idx++;
                    sp.seg = seg_ord;
                    sp.dim0 = uint32_t(seg->dlss_evals.size() + seg->dlss_nr_evals.size());
                    entry.submit_profile_spans.push_back(sp);
                }
                debug_labels_.end(dlss_cb);
                vkEndCommandBuffer(dlss_cb);
                dlss_detail::tl_dlss_compute_queue = false;
                if (p3_dlss) {
                    mb_pending.push_back(uint32_t(submit_bufs_.split_forks.size()));
                    submit_bufs_.split_forks.push_back({uint32_t(submit_bufs_.scratch_cbs.size()), UINT32_MAX, dlss_cb, true});
                    mb_join_next = true; // until the queue-0 hole (step 4): the tail reads DLSS output right after
                    if (++p3_dlss_forks_ % 1000u == 1u)
                        std::fprintf(stderr, "[gfx] M-b P3: %llu DLSS evaluations forked onto the M-b queue\n",
                                     static_cast<unsigned long long>(p3_dlss_forks_));
                } else {
                    append(dlss_cb, /*compute=*/false);
                }
            }
            if (!seg->rt_ops.empty()) {
                VkCommandBuffer rt_cb = take_fixup_buffer_locked(vk_serial, vk_q);
                if (!rt_cb)
                    stop_loudly("submit_worker: vkAllocateCommandBuffers failed for native RT ops", 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(rt_cb, &bi);
                debug_labels_.begin(rt_cb, "rt ops v%llu", (unsigned long long)vk_serial);
                auto async_err_cb = [this](const RtOpResult& err) {
                    if (err.ok)
                        return;
                    {
                        std::lock_guard<std::mutex> lk(rt_err_mutex_);
                        last_rt_error_ = err;
                    }
                    if (rt_stop_on_error_.load(std::memory_order_acquire))
                        stop_loudly(err.why.c_str(), 0);
                };
                bool seg_published_table = false;
                bool seg_in_place_as_update = false;
                RtManager::AdmitTimings seg_rt_timings{};
                const uint64_t rt0 = track_stutter ? now_monotonic_ns() : 0;
                RtOpResult res = RtOpResult::success();
                uint64_t rt_frame = 0;
                if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(rt_frame), 0)) {
                    auto rt_kind_of = [](const RtOpPayload& op) noexcept -> uint8_t {
                        if (op.kind == RtOpPayload::Kind::Copy)
                            return Recording::kProfileRtAsCopy;
                        return op.build.inputs_type == 0u ? Recording::kProfileRtTlasBuild
                                                          : Recording::kProfileRtBlasBuild;
                    };
                    for (size_t i = 0; i < seg->rt_ops.size();) {
                        const uint8_t kind = rt_kind_of(seg->rt_ops[i]);
                        size_t j = i + 1;
                        while (j < seg->rt_ops.size() && rt_kind_of(seg->rt_ops[j]) == kind)
                            ++j;
                        const uint32_t rt_ts = alloc_submit_ts_pair_locked();
                        vkCmdResetQueryPool(rt_cb, fixup_ts_pool_, rt_ts, 2);
                        vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts);
                        bool run_pub = false;
                        bool run_in_place = false;
                        RtManager::AdmitTimings run_timings{};
                        res = rt_manager_.admit_ops(rt_cb, seg->rt_ops.data() + i, j - i, gpu_memory_,
                                                    batch.item->ticket, entry.callbacks, entry.pre_fence_callbacks,
                                                    async_err_cb, &run_pub, track_stutter ? &run_timings : nullptr,
                                                    &run_in_place, home_compute, batch.item->enqueue_unmap_seq);
                        vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts + 1);
                        seg_published_table |= run_pub;
                        seg_in_place_as_update |= run_in_place;
                        if (track_stutter) {
                            seg_rt_timings.lock_ns += run_timings.lock_ns;
                            seg_rt_timings.reap_ns += run_timings.reap_ns;
                            seg_rt_timings.slab_alloc_ns += run_timings.slab_alloc_ns;
                            seg_rt_timings.blas_ns += run_timings.blas_ns;
                            seg_rt_timings.tlas_ns += run_timings.tlas_ns;
                            seg_rt_timings.copy_ns += run_timings.copy_ns;
                            seg_rt_timings.spare_hits += run_timings.spare_hits;
                            seg_rt_timings.sync_allocs += run_timings.sync_allocs;
                        }
                        Retire::SubmitProfileSpan sp{};
                        sp.kind = kind;
                        sp.ts_begin = rt_ts;
                        sp.frame = rt_frame;
                        sp.op_idx = submit_prof_op_idx++;
                        sp.seg = seg_ord;
                        sp.dim0 = uint32_t(j - i);
                        for (size_t k = i; k < j; ++k) {
                            const RtOpPayload& op = seg->rt_ops[k];
                            if (kind == Recording::kProfileRtAsCopy) {
                                if (op.copy.mode == 1u)
                                    ++sp.dim1;
                                else
                                    ++sp.dim2;
                            } else if (kind == Recording::kProfileRtBlasBuild) {
                                if (op.build.inputs_flags & (1u << 5))
                                    ++sp.dim1;
                                if (op.build.is_rebuild_from_geometry)
                                    ++sp.dim2;
                                sp.wg0 += uint32_t(op.build.geoms.size());
                            } else {
                                if (op.build.inputs_flags & (1u << 5))
                                    ++sp.dim1;
                                sp.dim2 += op.build.num_descs;
                            }
                        }
                        if (kind == Recording::kProfileRtTlasBuild)
                            sp.wg0 = run_pub ? 1u : 0u;
                        entry.submit_profile_spans.push_back(sp);
                        if (!res.ok)
                            break;
                        i = j;
                    }
                } else {
                    res = rt_manager_.admit_ops(rt_cb, seg->rt_ops, gpu_memory_, batch.item->ticket, entry.callbacks,
                                                entry.pre_fence_callbacks, std::move(async_err_cb),
                                                &seg_published_table, track_stutter ? &seg_rt_timings : nullptr,
                                                &seg_in_place_as_update, home_compute, batch.item->enqueue_unmap_seq);
                }
                if (__builtin_expect(track_stutter, 0)) {
                    batch.sub_rt_admit_ns += now_monotonic_ns() - rt0;
                    batch.sub_rt_ops += uint32_t(seg->rt_ops.size());
                    tls_rt_admit_timings.lock_ns += seg_rt_timings.lock_ns;
                    tls_rt_admit_timings.reap_ns += seg_rt_timings.reap_ns;
                    tls_rt_admit_timings.slab_alloc_ns += seg_rt_timings.slab_alloc_ns;
                    tls_rt_admit_timings.blas_ns += seg_rt_timings.blas_ns;
                    tls_rt_admit_timings.tlas_ns += seg_rt_timings.tlas_ns;
                    tls_rt_admit_timings.copy_ns += seg_rt_timings.copy_ns;
                    tls_rt_admit_timings.spare_hits += seg_rt_timings.spare_hits;
                    tls_rt_admit_timings.sync_allocs += seg_rt_timings.sync_allocs;
                }
                debug_labels_.end(rt_cb);
                vkEndCommandBuffer(rt_cb);
                if (!res.ok) {
                    {
                        std::lock_guard<std::mutex> lk(rt_err_mutex_);
                        last_rt_error_ = res;
                    }
                    if (rt_stop_on_error_.load(std::memory_order_acquire))
                        stop_loudly(res.why.c_str(), 0);
                }
                bracket(GpuRun::Rt, seg_frame);
                append(rt_cb, home_compute);
                rt_published |= seg_published_table;
                rt_in_place_as_update |= seg_in_place_as_update;
                rt_recorded = true;
            }
        }
        if (batch.item_finished && batch.item->extra)
            append(batch.item->extra, false);
        if (__builtin_expect(batch.item_finished && batch.item->p3_post_cb != VK_NULL_HANDLE && vk_q == 0, 0)) {
            append(batch.item->p3_post_cb, false); // gate 79: frame N+1's depth back, after the tail's last list
            p3_tag_cb(batch.item->p3_post_cb, vk_serial);
            batch.item->p3_post_cb = VK_NULL_HANDLE;
        }
        if (!batch.cpu_reads.empty())
            if (VkCommandBuffer tail = record_cpu_reads_tail_locked(vk_q, vk_serial, batch.cpu_reads, entry))
                append(tail, false);
    }
    if (batch.host_writes) {
        append((dedicated_compute() && vk_q ? submit_bufs_.compute_host_cb : submit_bufs_.batch_host_cb), vk_q != 0);
    } else if (!batch.segs.empty() && submit_bufs_.scratch_cbs.size() > first_segment_cb) {
        // VM-03: Any translated shader in this batch may write RangeTable's GPU fault mailbox; emit the
        // buffer-scoped SHADER_WRITE -> HOST_READ|WRITE dependency so quiescent CPU fault drain/clear is ordered.
        append((dedicated_compute() && vk_q ? submit_bufs_.compute_fault_host_cb : submit_bufs_.fault_host_cb),
               vk_q != 0);
    }
    bracket(GpuRun::None, 0); // the last run's end (the tail buffers above are in it)

    // On a dedicated compute queue family (`vk_q != 0`), wait masks submitted on `queues_[vk_q]` must never name
    // graphics stages (VUID-VkSemaphoreSubmitInfo-stageMask-03930). When `away` is non-empty, `submit_family_batch`
    // either runs the leading prefix on `queues_[vk_q]` and relays via an ALL_COMMANDS bridge to `q0`, or promotes
    // waits to ALL_COMMANDS directly on `q0`.
    const bool compute_only_queue = dedicated_compute() && vk_q != 0;
    const bool batch_has_rt_ops = caps_.native_rt && (rt_recorded || rt_published);
    const VkPipelineStageFlags2 consumer_stage =
        batch_consumer_wait_stages(compute_only_queue, batch_has_rt_ops, caps_.native_rt_maintenance1);
    batch.pending_mem_wait = {};
    if (batch.mem_sync.timeline != VK_NULL_HANDLE)
        try_add_mem_timeline_wait_locked(vk_q, batch.sem_waits, batch.mem_sync.timeline, batch.mem_sync.value,
                                         consumer_stage, batch.pending_mem_wait);
    fixup_xq_wait = 0;
    const uint64_t global_fixup_q0 = frontiers_.last_global_fixup_q0.load(std::memory_order_acquire);
    const uint64_t arena_fixup_q0 = frontiers_.last_arena_fixup_q0.load(std::memory_order_acquire);
    const uint64_t covered_q0 =
        (vk_q != 0) ? std::max(frontiers_.last_waited_peer[vk_q][0], batch.sync_cell_peer_serial[0]) : 0ull;
    uint64_t need_q0_fixup = 0;
    if (vk_q != 0 && global_fixup_q0 > frontiers_.last_seen_fixup_q0[vk_q]) {
        // H1: retain the cross-queue semaphore wait on q0's latest image fixup even when q_completed_[0] has
        // already passed it on the CPU, so the consumer queue receives a Vulkan memory-visibility dependency.
        // A batch that touches no image (no image-using shader, no image op, no unknown image write) skips this image
        // wait; the image fixups stay owed (`last_seen_fixup_q0` keeps its value) to the queue's next image user.
        // If `vk_q` already established a full-queue happens-before covering `global_fixup_q0` (via a prior full wait
        // or a `gfxGpuSync` ALL_COMMANDS wait on this batch), advance `last_seen_fixup_q0` and skip the duplicate wait.
        if (!batch.batch_may_read_images && !batch.has_unknown_image_write) {
            batch.fixup_xq_wait_elided = true;
        } else if (global_fixup_q0 <= covered_q0) {
            frontiers_.last_seen_fixup_q0[vk_q] = global_fixup_q0;
            batch.fixup_xq_wait_elided = true;
        } else {
            need_q0_fixup = std::max(need_q0_fixup, global_fixup_q0);
        }
    }
    if (vk_q != 0 && arena_fixup_q0 > frontiers_.last_seen_arena_fixup_q0[vk_q]) {
        // Buffer-accessing peer batches (including shaderless CopyBufferRegion / transfer-only / RT batches) MUST
        // acquire q0's latest ArenaHeap overwrite / buffer-null fixup serial unless already covered by `covered_q0`.
        if (batch.batch_may_access_buffers || batch.batch_may_read_images || batch.has_unknown_image_write ||
            batch_has_rt_ops) {
            if (arena_fixup_q0 <= covered_q0) {
                frontiers_.last_seen_arena_fixup_q0[vk_q] = arena_fixup_q0;
            } else {
                need_q0_fixup = std::max(need_q0_fixup, arena_fixup_q0);
            }
        }
    }
    if (need_q0_fixup > 0) {
        // Cover all stages that can execute on `vk_q` so subsequent batches on `vk_q` can safely treat
        // `frontiers_.last_seen_fixup_q0[vk_q]` / `frontiers_.last_seen_arena_fixup_q0[vk_q]` as fully acquired.
        const VkPipelineStageFlags2 fixup_xq_stage =
            batch_consumer_wait_stages(compute_only_queue, caps_.native_rt, caps_.native_rt_maintenance1);
        add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0],
                                             need_q0_fixup, fixup_xq_stage, 0});
        if (need_q0_fixup > frontiers_.last_seen_fixup_q0[vk_q])
            frontiers_.last_seen_fixup_q0[vk_q] = need_q0_fixup;
        if (need_q0_fixup > frontiers_.last_seen_arena_fixup_q0[vk_q])
            frontiers_.last_seen_arena_fixup_q0[vk_q] = need_q0_fixup;
        if (need_q0_fixup >= global_fixup_q0)
            batch.fixup_xq_wait_elided = false;
        fixup_xq_wait = 1;
    }
    // Acquire peer compute queues' inline/in-band RT-pool handoff layout transitions (folded leading handoffs publish
    // only their pre-segment barrier serial, so waiting queues never stall behind peer compute shaders).
    for (uint32_t pq = 1; pq < vk_queue_count_; ++pq) {
        if (pq == vk_q)
            continue;
        const uint64_t peer_h = frontiers_.last_peer_handoff_q[pq].load(std::memory_order_acquire);
        if (peer_h <= frontiers_.last_seen_peer_handoff[vk_q][pq])
            continue;
        if (!batch.batch_may_read_images && !batch.has_unknown_image_write)
            continue;
        if (peer_h > std::max(frontiers_.last_waited_peer[vk_q][pq], batch.sync_cell_peer_serial[pq])) {
            const VkPipelineStageFlags2 fixup_xq_stage =
                batch_consumer_wait_stages(compute_only_queue, caps_.native_rt, caps_.native_rt_maintenance1);
            add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[pq],
                                                 peer_h, fixup_xq_stage, 0});
            fixup_xq_wait = 1;
        }
        frontiers_.last_seen_peer_handoff[vk_q][pq] = peer_h;
    }
    rt_reader_wait_count = 0;
    rt_consumer_waits_elided = 0;
    tlas_pub_waits_elided = 0;
    if (caps_.native_rt) {
        const bool batch_needs_rt_publish = batch_has_rt_ops || batch.batch_may_read_rt;
        // Direction A: Order cross-queue RT consumers and RT AS ops after any peer queue's native AS build/update/copy
        // or RtTlasTable publish. Pure non-RT batches skip waiting (and do not advance frontiers_.last_seen_rt_publish
        // so the next RT consumer/op on this queue still acquires full cross-queue visibility).
        // `frontiers_.last_seen_rt_publish` tracks shader-stage visibility (COMPUTE_SHADER [+ ALL_GRAPHICS]); batches
        // that themselves execute RT ops check `frontiers_.last_waited_peer` so a prior shader-only wait never elides
        // an AS/TRANSFER dependency.
        for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
            if (pq == vk_q)
                continue;
            const uint64_t pub_s = frontiers_.last_rt_publish_serial[pq];
            if (pub_s == 0)
                continue;
            if (!batch_has_rt_ops && pub_s <= frontiers_.last_seen_rt_publish[vk_q][pq])
                continue;
            if (!batch_needs_rt_publish) {
                ++rt_consumer_waits_elided;
                continue;
            }
            if (pub_s > frontiers_.last_waited_peer[vk_q][pq]) {
                VkPipelineStageFlags2 dir_a_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                if (!compute_only_queue)
                    dir_a_stage |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
                if (batch_has_rt_ops) {
                    dir_a_stage |=
                        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    if (caps_.native_rt_maintenance1)
                        dir_a_stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
                }
                add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[pq],
                                                     pub_s, dir_a_stage, 0});
            } else {
                ++rt_consumer_waits_elided;
            }
            if (pub_s > frontiers_.last_seen_rt_publish[vk_q][pq])
                frontiers_.last_seen_rt_publish[vk_q][pq] = pub_s;
        }
        if (rt_published || rt_in_place_as_update) {
            // Direction B (P0-02 + Phase 3 Rank 2): This batch updates the shared 8-byte RtTlasTable indirect pointer
            // via vkCmdUpdateBuffer (CLEAR / ALL_TRANSFER) and/or updates a BLAS in place (AS_BUILD). Wait ONLY on
            // peer queues that have submitted a segment that may read TLAS/AS since our last full-coverage wait on
            // that peer, and narrow the wait stage to the actual mutating stage(s) so preceding compute dispatches and
            // ping-pong BLAS builds in the same batch can overlap with prior peer RT shader readers.
            VkPipelineStageFlags2 dir_b_stage = 0;
            if (rt_published)
                dir_b_stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            if (rt_in_place_as_update) {
                dir_b_stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                if (caps_.native_rt_maintenance1)
                    dir_b_stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
            }
            for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                if (pq == vk_q)
                    continue;
                const uint64_t qs = q_submitted_[pq].load(std::memory_order_acquire);
                if (qs == 0)
                    continue;
                const uint64_t need_s = frontiers_.last_rt_reader_serial[pq];
                const uint64_t covered_tlas =
                    std::max(frontiers_.last_waited_peer[vk_q][pq], frontiers_.last_waited_rt_reader_tlas[vk_q][pq]);
                const uint64_t covered_as =
                    std::max(frontiers_.last_waited_peer[vk_q][pq], frontiers_.last_waited_rt_reader_as[vk_q][pq]);
                const uint64_t covered = (rt_published && rt_in_place_as_update) ? std::min(covered_tlas, covered_as)
                                         : rt_published                          ? covered_tlas
                                                                                 : covered_as;
                if (need_s == 0 || need_s <= covered) {
                    ++tlas_pub_waits_elided;
                    continue;
                }
                add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[pq],
                                                     need_s, dir_b_stage, 0});
                if (rt_published && need_s > frontiers_.last_waited_rt_reader_tlas[vk_q][pq])
                    frontiers_.last_waited_rt_reader_tlas[vk_q][pq] = need_s;
                if (rt_in_place_as_update && need_s > frontiers_.last_waited_rt_reader_as[vk_q][pq])
                    frontiers_.last_waited_rt_reader_as[vk_q][pq] = need_s;
                ++rt_reader_wait_count;
            }
        }
        if (batch_has_rt_ops)
            frontiers_.last_rt_publish_serial[vk_q] = vk_serial;
    }
    if (batch.folded_fixup.inline_handoff_count < batch.inline_handoffs.size() || !batch.intralist_handoffs.empty()) {
        // Remaining mid-batch inline and in-band RT-pool handoffs transition shared VkDeviceMemory images from
        // UNDEFINED -> GENERAL; order after any peer queue serial that directly used an overlapping peer OR ran in a
        // phase overlapping any handed-off image / overlapping peer's planned lifetime (failing closed on unknown
        // passes, unplanned aliases, or ring eviction).
        std::vector<const Image*> handoff_imgs;
        handoff_imgs.reserve((batch.inline_handoffs.size() - batch.folded_fixup.inline_handoff_count) +
                             batch.intralist_handoffs.size());
        for (size_t hi = batch.folded_fixup.inline_handoff_count; hi < batch.inline_handoffs.size(); ++hi)
            handoff_imgs.push_back(batch.inline_handoffs[hi].img);
        for (const auto& h : batch.intralist_handoffs)
            handoff_imgs.push_back(h.img);
        const VkPipelineStageFlags2 handoff_wait_stage =
            config_.diag.conservative_barriers
                ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                : batch_consumer_wait_stages(compute_only_queue, caps_.native_rt, caps_.native_rt_maintenance1);
        for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
            if (qi == vk_q)
                continue;
            const uint64_t qs = q_submitted_[qi].load(std::memory_order_acquire);
            if (qs == 0)
                continue;
            const uint64_t covered = std::max(frontiers_.last_waited_peer[vk_q][qi], batch.sync_cell_peer_serial[qi]);
            const uint64_t need_s =
                compute_handoff_peer_wait_serial_locked(vk_q, qi, covered, handoff_imgs.data(), handoff_imgs.size());
            if (need_s == 0) {
                ++batch.inline_handoff_peer_waits_elided;
                continue;
            }
            add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[qi],
                                                 need_s, handoff_wait_stage, 0});
            ++batch.inline_handoff_peer_waits;
        }
    }
    if (!batch.direct_pool_images.empty()) {
        // Order direct accesses to RT-pool shared-memory images after any already-initialized peer handoff on those
        // exact images (brand-new handoffs still publish via `last_global_fixup_q0` / `last_peer_handoff_q`).
        const VkPipelineStageFlags2 direct_wait_stage =
            config_.diag.conservative_barriers
                ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                : batch_consumer_wait_stages(compute_only_queue, caps_.native_rt, caps_.native_rt_maintenance1);
        for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
            if (pq == vk_q)
                continue;
            const uint64_t covered = std::max(frontiers_.last_waited_peer[vk_q][pq], batch.sync_cell_peer_serial[pq]);
            uint64_t need_h = 0;
            for (const Image* img : batch.direct_pool_images) {
                if (img && img->last_handoff_q_serial[pq] > need_h)
                    need_h = img->last_handoff_q_serial[pq];
            }
            if (need_h > covered) {
                add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[pq],
                                                     need_h, direct_wait_stage, 0});
                fixup_xq_wait = 1;
            }
        }
    }
    if (batch.item->has_extra_wait)
        add_semaphore_wait(batch.sem_waits, batch.item->extra_wait);
    if (batch.item->has_gate_wait)
        add_semaphore_wait(batch.sem_waits, batch.item->gate_wait);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        // Propagate transitive peer-queue happens-before established by gfxGpuSync timeline semaphores into
        // RuntimeInvariants (without adding extra Vulkan semaphore waits on timelines_[pq]).
        std::vector<VkSemaphoreSubmitInfo> inv_waits;
        const VkSemaphoreSubmitInfo* wait_ptr = batch.sem_waits.data();
        size_t wait_cnt = batch.sem_waits.size();
        bool any_peer_sync = false;
        for (uint32_t pq = 0; pq < vk_queue_count_; ++pq)
            any_peer_sync |= (pq != vk_q && batch.sync_cell_peer_serial[pq] > 0);
        if (any_peer_sync) {
            inv_waits = batch.sem_waits;
            for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                if (pq != vk_q && batch.sync_cell_peer_serial[pq] > 0)
                    add_semaphore_wait(inv_waits,
                                       {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[pq],
                                        batch.sync_cell_peer_serial[pq], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
            wait_ptr = inv_waits.data();
            wait_cnt = inv_waits.size();
        }
        if (!batch.segs.empty()) {
            std::vector<RuntimeInvariants::SubmittedSegmentRef> srefs;
            srefs.reserve(batch.segs.size());
            for (const Recording::Segment* seg : batch.segs) {
                uint32_t sidx = 0;
                for (const Recording* rec : batch.item->recs) {
                    const auto* base = rec->segments.data();
                    if (seg >= base && seg < base + rec->segments.size()) {
                        sidx = uint32_t(seg - base);
                        break;
                    }
                }
                srefs.push_back({seg->diag_rec_id, sidx, seg->compute_family});
            }
            uint64_t completed[kMaxQueues]{};
            for (uint32_t q = 0; q < vk_queue_count_; ++q) {
                uint64_t done = q_completed_[q].load(std::memory_order_acquire);
                if (timelines_[q] != VK_NULL_HANDLE) {
                    uint64_t cur = 0;
                    if (vkGetSemaphoreCounterValue(device_, timelines_[q], &cur) == VK_SUCCESS)
                        done = std::max(done, cur);
                }
                completed[q] = done;
            }
            RuntimeInvariants::instance().on_batch_submit(vk_q, vk_serial, srefs.data(), srefs.size(), wait_ptr,
                                                          wait_cnt, timelines_, vk_queue_count_, completed);
        } else if (wait_cnt > 0) {
            RuntimeInvariants::instance().on_queue_waits(vk_q, wait_ptr, wait_cnt, timelines_, vk_queue_count_);
        }
    }
}

void VkDeviceContext::submit_admitted_batch_and_retire(AdmittedBatch& batch, QueueCommit& commit, Retire& entry,
                                                       std::vector<BufferRun>&& away, bool track_stutter,
                                                       uint64_t fixup_xq_wait, uint64_t rt_reader_wait_count,
                                                       uint64_t rt_consumer_waits_elided,
                                                       uint64_t tlas_pub_waits_elided,
                                                       std::unique_lock<std::mutex>* streamed_order_lock) {
    ParkedItem& item = *batch.item;
    const uint32_t vk_q = batch.vk_q;
    std::vector<vk_detail::SubmitBuffersState::SplitFork> forks = std::move(submit_bufs_.split_forks); // perf-frametime
    submit_bufs_.split_forks.clear();
    uint64_t p3_sig = 0; // gate 79: a deferred-join DLSS fork in this batch
    for (const auto& f : forks)
        if (f.p3_signal)
            p3_sig = f.p3_signal;
    const bool folded_fixup = batch.folded_fixup.active;
    const uint64_t fix_vk_serial = batch.folded_fixup.vk_serial;
    const uint64_t vk_serial = folded_fixup ? batch.folded_fixup.main_vk_serial : commit.vk_serial();
    if (__builtin_expect(batch.frame_suffix_ring_mask != 0 || item.pending_ring_mask != 0 ||
                             !batch.frame_suffix_fixed_spans.empty() || item.pending_fixed_mask != 0,
                         0)) {
        uint32_t remaining_ring_mask = 0;
        uint64_t remaining_fixed_mask = 0;
        if (!batch.item_finished && (item.pending_ring_mask != 0 || item.pending_fixed_mask != 0)) {
            if (batch.next_rec < item.pending_frame_rec_offsets.size()) {
                // Use the recording segment offsets captured at Execute while every recording was live so earlier
                // retired/reset recordings in `item.recs[0..batch.next_rec-1]` are never dereferenced.
                const size_t start_flat =
                    size_t(item.pending_frame_rec_offsets[batch.next_rec]) + size_t(batch.next_seg);
                for (size_t fi = start_flat; fi < item.pending_frame_seg_masks.size(); ++fi) {
                    remaining_ring_mask |= item.pending_frame_seg_masks[fi].ring_mask;
                    remaining_fixed_mask |= item.pending_frame_seg_masks[fi].fixed_mask;
                }
            } else {
                for (uint32_t rr = batch.next_rec; rr < item.recs.size(); ++rr) {
                    const auto& segs = item.recs[rr]->segments;
                    const uint32_t s0 = (rr == batch.next_rec) ? batch.next_seg : 0u;
                    for (uint32_t ss = s0; ss < segs.size(); ++ss)
                        remaining_ring_mask |= segs[ss].frame_suffix_ring_mask;
                }
            }
        }
        if (batch.frame_suffix_ring_mask != 0 || item.pending_ring_mask != 0) {
            const uint32_t release_mask = item.pending_ring_mask & ~remaining_ring_mask;
            item.pending_ring_mask &= remaining_ring_mask;
            gpu_memory_.note_frame_arena_ring_reader_submitted(release_mask, batch.frame_suffix_ring_mask, vk_q,
                                                               vk_serial, item.pool4_rot_gen);
            if ((item.pending_ring_mask &
                 (1u << (static_cast<uint32_t>(memory::FrameArenaCheckRingId::RangeDPool4) * 4u))) == 0u)
                item.pool4_rot_gen = 0;
        }
        if (!batch.frame_suffix_fixed_spans.empty() || item.pending_fixed_mask != 0) {
            const uint64_t release_fixed_mask = item.pending_fixed_mask & ~remaining_fixed_mask;
            item.pending_fixed_mask &= remaining_fixed_mask;
            gpu_memory_.publish_frame_arena_fixed_readers_submitted(
                release_fixed_mask, batch.frame_suffix_fixed_spans.data(), batch.frame_suffix_fixed_spans.size(), vk_q,
                vk_serial);
        }
    }
    if (__builtin_expect(!batch.slot2_accesses.empty() || item.slot2_pending_token != 0 ||
                             (!batch.item_finished && checking_mode() && gpu_memory_.slot2_checking().enabled()),
                         0)) {
        const uint64_t hint_done = q_completed_[vk_q].load(std::memory_order_acquire);
        if (!batch.item_finished) {
            std::vector<memory::Slot2Interval> remaining_slot2;
            std::vector<memory::Slot2PendingDescSlot> remaining_descs;
            for (uint32_t rr = batch.next_rec; rr < item.recs.size(); ++rr) {
                const auto& segs = item.recs[rr]->segments;
                const uint32_t s0 = (rr == batch.next_rec) ? batch.next_seg : 0u;
                for (uint32_t ss = s0; ss < segs.size(); ++ss) {
                    if (!segs[ss].slot2_accesses.empty())
                        memory::Slot2Checking::merge_intervals_into(remaining_slot2, segs[ss].slot2_accesses);
                    if (!segs[ss].pool_desc_slots.empty())
                        collect_slot2_descriptor_accesses(segs[ss], remaining_slot2, &remaining_descs);
                }
            }
            item.slot2_pending_token = gpu_memory_.slot2_checking().note_submitted(
                item.slot2_pending_token, std::move(batch.slot2_accesses), vk_q, vk_serial, hint_done, &remaining_slot2,
                &remaining_descs);
        } else {
            item.slot2_pending_token = gpu_memory_.slot2_checking().note_submitted(
                item.slot2_pending_token, std::move(batch.slot2_accesses), vk_q, vk_serial, hint_done);
        }
    }
    FixupPlan& fixup = batch.fixup;
    const bool need_fixup = fixup.needed();
    const uint64_t post_t0 = __builtin_expect(track_stutter, 0) ? now_monotonic_ns() : 0;

    // Build Vulkan timeline signals: queue timeline first (always index 0), followed by strictly increasing per-cell
    // gfxGpuSync timeline signals (using monotonic per-cell `sem_seq` + generation bumped on AllocCell reuse).
    // When a cell's producer queue changes, add a wait on the previous producer's queue serial to `batch.sem_waits`
    // BEFORE signaling so cross-queue execution order can never invert Vulkan timeline signal values.
    std::vector<VkSemaphoreSubmitInfo> job_signals;
    job_signals.reserve(1 + batch.signals.size());
    job_signals.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[vk_q], vk_serial,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
    struct PendingCellSignal {
        uint32_t idx = 0;
        uint64_t cell_va = 0;
        uint64_t value = 0;
        uint64_t eff_gen = 0;
        uint64_t sem_val = 0;
        bool emit_vk_signal = false;
    };
    std::vector<PendingCellSignal> cell_signals;
    uint64_t batch_sync_cell_signals = 0;
    uint64_t batch_sync_cell_deduped = 0;
    for (const auto& sig : batch.signals) {
        if (sig.sync_cell_idx < 0 || uint32_t(sig.sync_cell_idx) >= kSyncCellCount)
            continue;
        const uint32_t idx = uint32_t(sig.sync_cell_idx);
        const uint64_t eff_gen = sig.sync_cell_gen ? sig.sync_cell_gen : sync_cell_generation(idx);
        auto it = std::find_if(cell_signals.begin(), cell_signals.end(),
                               [idx](const PendingCellSignal& p) { return p.idx == idx; });
        if (it != cell_signals.end()) {
            if (eff_gen > it->eff_gen || (eff_gen == it->eff_gen && sig.value > it->value)) {
                it->eff_gen = eff_gen;
                it->value = sig.value;
            } else {
                ++batch_sync_cell_deduped;
            }
        } else {
            cell_signals.push_back({idx, sig.cell_va, sig.value, eff_gen, 0, false});
        }
    }
    for (auto& cs : cell_signals) {
        const SyncCellProdState& st = sync_cells_.state[cs.idx];
        const bool newer_gen = cs.eff_gen > st.cur_gen;
        const bool higher_val = (cs.eff_gen == st.cur_gen) && (cs.value > st.cur_val);
        if (newer_gen || higher_val) {
            cs.emit_vk_signal = true;
            const uint64_t prev_sem = sync_cells_.sem_seq[cs.idx].load(std::memory_order_relaxed);
            cs.sem_val = prev_sem + 1;
            // Blocker #1: Two semaphore signals in the same Vulkan submit are unordered relative to each other; wait
            // directly on `sync_cells_.sems[idx] >= prev_sem` with `VK_PIPELINE_STAGE_2_NONE` when switching producer
            // queues so GPU signal order strictly matches admission order on the cell's own timeline semaphore without
            // stalling this batch's shader/draw stages behind the previous producer. (If this batch ALSO has a consumer
            // wait on the same cell, `add_semaphore_wait` ORs its stageMask.)
            if (st.last_vk_queue < vk_queue_count_ && st.last_vk_queue != vk_q && prev_sem > 0) {
                add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                                     sync_cells_.sems[cs.idx], prev_sem, VK_PIPELINE_STAGE_2_NONE, 0});
                if (st.last_vk_serial > batch.dep_queue_serial[st.last_vk_queue])
                    batch.dep_queue_serial[st.last_vk_queue] = st.last_vk_serial;
            }
            job_signals.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, sync_cells_.sems[cs.idx],
                                   cs.sem_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            ++batch_sync_cell_signals;
        } else {
            ++batch_sync_cell_deduped;
        }
        if (cs.eff_gen >= st.cur_gen)
            entry.retired_cell_writes.push_back({cs.idx, cs.cell_va, cs.value, cs.eff_gen});
    }

    if (__builtin_expect(waitdiag::enabled(), 0)) {
        // DIAGNOSTIC (perf-frametime): one line per submission of an armed frame: its final waits, where each was
        // added (and why, for hand-off waits), and the gfxGpuSync cells it signals.
        if (profile_.armed.load(std::memory_order_relaxed)) {
            std::string sigs;
            for (const auto& cs : cell_signals)
                if (cs.emit_vk_signal)
                    sigs += "c" + std::to_string(cs.idx) + "=" + std::to_string(cs.sem_val) + " ";
            char flags[8];
            std::snprintf(flags, sizeof flags, "%d%d%d", int(batch.batch_may_read_rt), int(batch.batch_may_read_images),
                          int(batch.batch_may_access_buffers));
            waitdiag_write_line(vk_serial, vk_q, batch.segs.size(), flags, batch.sem_waits, &batch.mem_sync.timeline,
                                sigs, batch.sync_cell_peer_serial);
        } else {
            waitdiag_flush();
        }
        waitdiag::t_adds.clear();
        waitdiag::t_add_reasons.clear();
    }
    const bool compute_only_queue = dedicated_compute() && vk_q != 0;
    uint64_t waited_peer[kMaxQueues]{};
    for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
        if (pq != vk_q && batch.sync_cell_peer_serial[pq] > waited_peer[pq])
            waited_peer[pq] = batch.sync_cell_peer_serial[pq];
        if (batch.dep_queue_serial[pq] > entry.dep_queue_serial[pq])
            entry.dep_queue_serial[pq] = batch.dep_queue_serial[pq];
    }
    for (const auto& w : batch.sem_waits) {
        for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
            if (w.semaphore == timelines_[pq]) {
                if (w.value > entry.dep_queue_serial[pq])
                    entry.dep_queue_serial[pq] = w.value;
                if (pq != vk_q &&
                    stage_mask_covers_queue(w.stageMask, compute_only_queue, caps_.native_rt,
                                            caps_.native_rt_maintenance1) &&
                    w.value > waited_peer[pq])
                    waited_peer[pq] = w.value;
            }
        }
    }

    // Collect host-side retirement stores (timestamps & host-only marker dwords) from every segment in this batch so
    // gfx_completion publishes them to ordinary host memory strictly BEFORE fences become visible.
    for (const Recording::Segment* seg : batch.segs) {
        for (const auto& tw : seg->timestamp_writes)
            entry.retired_timestamps.push_back({tw.pool, tw.query, tw.dst_va});
        for (const auto& dw : seg->host_dword_writes)
            entry.retired_dword_writes.push_back({dw.dst_va, dw.value});
    }

    entry.lane = item.lane;
    entry.lane_fence_target = true;
    entry.exec_ticket = item.ticket;
    entry.cb_count = uint32_t(submit_bufs_.scratch_cbs.size());
    entry.wait_count = uint32_t(std::min<size_t>(batch.sem_waits.size(), 8));
    for (uint32_t wi = 0; wi < entry.wait_count; ++wi)
        entry.waits[wi] = {batch.sem_waits[wi].semaphore, batch.sem_waits[wi].value};
    std::string census_line; // perf-frametime gate 67: census progress (submit_done once vkQueueSubmit2 returned)
    if (__builtin_expect(census::enabled(), 0)) {
        char cb[96];
        for (size_t rr = item.rec_idx; rr <= batch.next_rec && rr < item.recs.size(); ++rr)
            if (item.recs[rr] && item.recs[rr]->census) {
                std::snprintf(cb, sizeof cb, " rec %u frame %llu", item.recs[rr]->census->rec_id,
                              static_cast<unsigned long long>(item.recs[rr]->census->frame));
                census_line += cb;
            }
        if (!census_line.empty())
            for (const auto& w : batch.sem_waits) {
                std::snprintf(cb, sizeof cb, " wait %llu", static_cast<unsigned long long>(w.value));
                census_line += cb;
            }
    }
    memory::Submitter::SubmitJob job{
        queues_[vk_q],
        std::move(batch.sem_waits),
        submit_bufs_.scratch_cbs,
        std::move(job_signals),
        [this, vk_q, vk_serial, census_line = std::move(census_line)](VkResult res) {
            if (__builtin_expect(!census_line.empty(), 0)) {
                std::fprintf(stderr, "[gfx] census: submit_done queue %u serial %llu result %d t %.1f ms:%s\n", vk_q,
                             static_cast<unsigned long long>(vk_serial), int(res), census::wall_ms(), census_line.c_str());
                std::fflush(stderr);
            }
            if (res == VK_SUCCESS) {
                note_vk_submitted(vk_q, vk_serial);
            } else {
                invalidate_mem_wait_trackers();
                if (res == VK_ERROR_DEVICE_LOST)
                    stop_device_lost("vkQueueSubmit2.batch", vk_q, vk_serial);
                else
                    stop_loudly("ExecuteCommandLists: vkQueueSubmit2 failed on the submission thread", 0);
            }
        },
        memory::Submitter::Site::Main,
        batch.brackets.post_tsc(),
        item.ticket};
    entry.brackets = batch.brackets.finish();
    auto attach_reflex_hook = [&](memory::Submitter::SubmitJob& target_job) {
        if (vk_q == 0)
            low_latency_.attach_submit_hook(target_job.hook);
    };
    auto post_batch_fn = [&] {
        if (folded_fixup) {
            memory::Submitter::SubmitJob fix_job = std::move(batch.folded_fixup.job);
            if (vk_q == 0) {
                record_q0_submitted_waits_for_test(fix_job.info());
                record_q0_submitted_waits_for_test(job.info());
            }
            if (away.empty() && forks.empty()) {
                if (dedicated_compute()) {
                    check_batch_waits(vk_q, fix_job.info(), true);
                    check_batch_waits(vk_q, job.info(), true);
                }
                attach_reflex_hook(job);
                fix_job.flow = 0;
                submitter_.post_submit_pair(std::move(fix_job), std::move(job));
                if (batch.split_after_signal && vk_queue_count_ > 1u)
                    submitter_.uncork();
            } else {
                if (dedicated_compute())
                    check_batch_waits(vk_q, fix_job.info(), true);
                submitter_.post_on(queues_[vk_q], [this, vk_q, fix_job = std::move(fix_job), job = std::move(job),
                                                   away = std::move(away), forks = std::move(forks)](VkQueue q) {
                    TL_ZONE_B(submit, "vkQueueSubmit2 (family handoff)", submit);
                    TL_FLOW_IN(submit, "submission", job.flow);
                    if (fix_job.post_tsc)
                        fix_job.post_tsc->store(diag::tl::now(), std::memory_order_release);
                    VkSubmitInfo2 fix_info = fix_job.info();
                    VkResult sr = VK_SUCCESS;
                    {
                        ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
                        sr = vkQueueSubmit2(q, 1, &fix_info, VK_NULL_HANDLE);
                    }
                    ++direct_submit_calls_;
                    fix_job.on_done(sr);
                    if (sr != VK_SUCCESS) {
                        TL_FLOW_OUT(submit, "submission", job.flow);
                        return;
                    }
                    if (job.post_tsc)
                        job.post_tsc->store(diag::tl::now(), std::memory_order_release);
                    job.on_done(submit_split_forks(vk_q, job.info(), away, forks));
                    TL_FLOW_OUT(submit, "submission", job.flow);
                });
            }
            return;
        }
        if (away.empty() && forks.empty()) {
            if (vk_q == 0)
                record_q0_submitted_waits_for_test(job.info());
            if (dedicated_compute())
                check_batch_waits(vk_q, job.info(), true);
            attach_reflex_hook(job);
            submitter_.post_submit(std::move(job));
            if (batch.split_after_signal && vk_queue_count_ > 1u)
                submitter_.uncork();
        } else {
            submitter_.post([this, vk_q, job = std::move(job), away = std::move(away), forks = std::move(forks)](VkQueue) {
                TL_ZONE_B(submit, "vkQueueSubmit2 (family handoff)", submit);
                TL_FLOW_IN(submit, "submission", job.flow);
                if (job.post_tsc)
                    job.post_tsc->store(diag::tl::now(), std::memory_order_release);
                job.on_done(submit_split_forks(vk_q, job.info(), away, forks));
                TL_FLOW_OUT(submit, "submission", job.flow);
            });
        }
    };
    if (folded_fixup) {
        auto publish = [&] {
            std::lock_guard<std::mutex> flk(fault_sync_mutex_);
            post_batch_fn();
            q_submitted_[vk_q].store(vk_serial, std::memory_order_release);
        };
        if (!batch.card_writes.empty())
            gpu_memory_.card_writes(batch.card_writes.data(), batch.card_writes.size(), publish);
        else
            publish();
    } else {
        commit.post_and_publish(post_batch_fn, batch.card_writes.empty() ? nullptr : batch.card_writes.data(),
                                batch.card_writes.size(), false);
    }
    if (streamed_order_lock && streamed_order_lock->owns_lock())
        streamed_order_lock->unlock();
    if (__builtin_expect(nvperf_.range_recording_active(), 0) && !batch.segs.empty()) {
        std::vector<std::shared_ptr<const NvPerfRangeMeta>> metas;
        metas.reserve(batch.segs.size());
        for (const Recording::Segment* seg : batch.segs) {
            if (seg->cb_skip)
                continue;
            if (seg->nvperf_meta) {
                metas.push_back(seg->nvperf_meta);
                continue;
            }
            uint32_t sidx = 0;
            for (const Recording* rec : item.recs) {
                const auto* base = rec->segments.data();
                if (seg >= base && seg < base + rec->segments.size()) {
                    sidx = uint32_t(seg - base);
                    break;
                }
            }
            auto empty_meta = std::make_shared<NvPerfRangeMeta>();
            empty_meta->rec_id = seg->diag_rec_id;
            empty_meta->seg_idx = sidx;
            empty_meta->rt_ops = uint32_t(seg->rt_ops.size());
            metas.push_back(std::move(empty_meta));
        }
        if (!metas.empty())
            nvperf_.note_submitted_ranges(std::move(metas), vk_q);
    }
    const bool folded_has_fixup = folded_fixup && batch.folded_fixup.has_fixup_work;
    if (folded_fixup) {
        commit_mem_timeline_wait_locked(vk_q, batch.folded_fixup.pending_mem_wait);
        if (vk_q == 0 && batch.folded_fixup.pending_mem_wait.semaphore != VK_NULL_HANDLE &&
            batch.folded_fixup.pending_mem_wait.value > 0)
            gpu_memory_.note_q0_timeline_wait(batch.mem_sync.timeline_causes,
                                              batch.folded_fixup.pending_mem_wait.value);
        if (folded_has_fixup) {
            fixup.prepared.submitted(fix_vk_serial, batch.folded_fixup.retire);
            if (fixup.has_arena_writes || fixup.has_buffer_nulls)
                advance_atomic_max(frontiers_.last_arena_fixup_q0, fix_vk_serial);
            for (Image* img : fixup.stale) {
                img->published_to_gpu.store(true, std::memory_order_release);
                img->newly_created_unpublished.store(false, std::memory_order_release);
                stamp_image_writer_frontier(img, 0, fix_vk_serial, true);
            }
            for (const PendingDescriptorRebind& rb : fixup.rebinds) {
                if (!rb.image)
                    continue;
                rb.image->published_to_gpu.store(true, std::memory_order_release);
                rb.image->newly_created_unpublished.store(false, std::memory_order_release);
                stamp_image_writer_frontier(rb.image, 0, fix_vk_serial, true);
            }
        }
        bool folded_has_uninit_handoff = false;
        for (size_t hi = 0; hi < batch.folded_fixup.inline_handoff_count && hi < batch.inline_handoffs.size(); ++hi) {
            if (batch.inline_handoffs[hi].was_uninitialized) {
                folded_has_uninit_handoff = true;
                break;
            }
        }
        if (vk_q == 0) {
            if ((folded_has_fixup && fixup.has_image_work()) || folded_has_uninit_handoff)
                advance_atomic_max(frontiers_.last_global_fixup_q0, fix_vk_serial);
        } else if (folded_has_uninit_handoff) {
            advance_atomic_max(frontiers_.last_peer_handoff_q[vk_q], fix_vk_serial);
        }
    }
    commit_mem_timeline_wait_locked(vk_q, batch.pending_mem_wait);
    if (vk_q == 0 && batch.pending_mem_wait.semaphore != VK_NULL_HANDLE && batch.pending_mem_wait.value > 0)
        gpu_memory_.note_q0_timeline_wait(batch.mem_sync.timeline_causes, batch.pending_mem_wait.value);
    for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
        if (pq != vk_q && waited_peer[pq] > frontiers_.last_waited_peer[vk_q][pq])
            frontiers_.last_waited_peer[vk_q][pq] = waited_peer[pq];
    }
    bool batch_has_rt_ops_meta = false;
    for (const Recording::Segment* seg : batch.segs) {
        if (!seg->rt_ops.empty()) {
            batch_has_rt_ops_meta = true;
            break;
        }
    }
    const bool batch_touches_images = batch.batch_may_read_images || batch.has_unknown_image_write ||
                                      !batch.inline_handoffs.empty() || !batch.intralist_handoffs.empty() ||
                                      !batch.direct_pool_images.empty();
    const bool batch_touches_buffers = batch.batch_may_access_buffers || batch_has_rt_ops_meta;
    if (batch.batch_may_read_rt)
        frontiers_.last_rt_reader_serial[vk_q] = vk_serial;
    if (batch_touches_images)
        frontiers_.last_image_reader_serial[vk_q] = vk_serial;
    record_peer_batch_meta_locked(vk_q, vk_serial, batch.pass_mask, batch.has_unknown_pass, batch_touches_images,
                                  batch_touches_buffers);
    q_unsubmitted_[vk_q].fetch_sub(entry.finished_items, std::memory_order_acq_rel);
    for (Image* img : batch.direct_pool_images) {
        if (img && vk_serial > img->last_direct_use_q_serial[vk_q])
            img->last_direct_use_q_serial[vk_q] = vk_serial;
    }
    for (Image* img : submit_bufs_.scratch_init) {
        const uint64_t init_s = folded_has_fixup ? fix_vk_serial : vk_serial;
        stamp_image_writer_frontier(img, vk_q, init_s, true);
        if (init_s > img->last_handoff_q_serial[vk_q])
            img->last_handoff_q_serial[vk_q] = init_s;
        img->initialized.store(true, std::memory_order_release);
        img->published_to_gpu.store(true, std::memory_order_release);
        img->newly_created_unpublished.store(false, std::memory_order_release);
    }
    for (size_t hi = 0; hi < batch.inline_handoffs.size(); ++hi) {
        const auto& h = batch.inline_handoffs[hi];
        const uint64_t h_serial =
            (folded_fixup && hi < batch.folded_fixup.inline_handoff_count) ? fix_vk_serial : vk_serial;
        stamp_image_writer_frontier(h.img, vk_q, h_serial, true);
        if (h_serial > h.img->last_handoff_q_serial[vk_q])
            h.img->last_handoff_q_serial[vk_q] = h_serial;
        if (vk_serial > h.img->last_direct_use_q_serial[vk_q])
            h.img->last_direct_use_q_serial[vk_q] = vk_serial;
        h.img->initialized.store(true, std::memory_order_release);
        h.img->published_to_gpu.store(true, std::memory_order_release);
        h.img->newly_created_unpublished.store(false, std::memory_order_release);
    }
    for (const auto& h : batch.intralist_handoffs) {
        stamp_image_writer_frontier(h.img, vk_q, vk_serial, true);
        if (vk_serial > h.img->last_handoff_q_serial[vk_q])
            h.img->last_handoff_q_serial[vk_q] = vk_serial;
        if (vk_serial > h.img->last_direct_use_q_serial[vk_q])
            h.img->last_direct_use_q_serial[vk_q] = vk_serial;
        if (h.full_image)
            h.img->initialized.store(true, std::memory_order_release);
        h.img->published_to_gpu.store(true, std::memory_order_release);
        h.img->newly_created_unpublished.store(false, std::memory_order_release);
    }
    // Only brand-new (`was_uninitialized`) mid-batch inline or in-band handoffs publish `vk_serial` globally so peer
    // queues never observe UNDEFINED layout. Already-initialized RT-pool reuse handoffs publish per-image
    // `last_handoff_q_serial[vk_q]` instead, avoiding false serialization of independent async compute batches.
    bool has_midbatch_uninit_handoffs = false;
    for (size_t hi = batch.folded_fixup.inline_handoff_count; hi < batch.inline_handoffs.size(); ++hi) {
        if (batch.inline_handoffs[hi].was_uninitialized) {
            has_midbatch_uninit_handoffs = true;
            break;
        }
    }
    if (!has_midbatch_uninit_handoffs) {
        for (const auto& h : batch.intralist_handoffs) {
            if (h.was_uninitialized) {
                has_midbatch_uninit_handoffs = true;
                break;
            }
        }
    }
    if (has_midbatch_uninit_handoffs) {
        if (vk_q == 0)
            advance_atomic_max(frontiers_.last_global_fixup_q0, vk_serial);
        else
            advance_atomic_max(frontiers_.last_peer_handoff_q[vk_q], vk_serial);
    }
    if (entry.had_fixup) {
        fixup.prepared.submitted(vk_serial, entry);
        for (Image* img : fixup.stale) {
            img->published_to_gpu.store(true, std::memory_order_release);
            img->newly_created_unpublished.store(false, std::memory_order_release);
            stamp_image_writer_frontier(img, 0, vk_serial, true);
        }
        for (const PendingDescriptorRebind& rb : fixup.rebinds) {
            if (!rb.image)
                continue;
            rb.image->published_to_gpu.store(true, std::memory_order_release);
            rb.image->newly_created_unpublished.store(false, std::memory_order_release);
            stamp_image_writer_frontier(rb.image, 0, vk_serial, true);
        }
    }
    if (__builtin_expect(fault_history_.detailed(), 0)) {
        if (folded_has_fixup) {
            for (Image* img : fixup.stale)
                fault_history_.note_image_use(img->image_id, 0, fix_vk_serial, item.ticket, 0, "detile");
            for (Image* img : submit_bufs_.scratch_init)
                fault_history_.note_image_use(img->image_id, 0, fix_vk_serial, item.ticket, 0, "init");
        } else {
            if (entry.had_fixup) {
                for (Image* img : fixup.stale)
                    fault_history_.note_image_use(img->image_id, 0, vk_serial, item.ticket, 0, "detile");
            }
            for (Image* img : submit_bufs_.scratch_init)
                fault_history_.note_image_use(img->image_id, vk_q, vk_serial, item.ticket, 0, "init");
        }
        for (size_t hi = 0; hi < batch.inline_handoffs.size(); ++hi) {
            const auto& h = batch.inline_handoffs[hi];
            const uint64_t h_serial =
                (folded_fixup && hi < batch.folded_fixup.inline_handoff_count) ? fix_vk_serial : vk_serial;
            fault_history_.note_image_use(h.img->image_id, vk_q, h_serial, item.ticket, 0, "init");
        }
        for (const auto* seg : batch.segs)
            if (!seg->buffer_uses.empty())
                fault_history_.note_device_uses(seg->buffer_uses.data(), seg->buffer_uses.size(), vk_q, vk_serial,
                                                item.ticket, seg->diag_rec_id);
        for (Recording* rec : batch.retire_recs)
            for (Image* img : rec->first_use)
                fault_history_.note_image_use(img->image_id, vk_q, vk_serial, item.ticket, rec->diag_rec_id, "rec");
        for (const auto& cw : batch.card_writes)
            fault_history_.note_guest_use(cw.first, cw.second, vk_q, vk_serial, item.ticket, 0, "card_write");
        for (const auto& sig : batch.signals)
            fault_history_.note_guest_use(sig.cell_va, 8, vk_q, vk_serial, item.ticket, 0, "signal");
    }
    if (!batch.item_finished && batch.next_seg != 0) {
        // Publish ONLY images touched by admitted segments of the partially-submitted recording (never publish an
        // unadmitted later segment's in-band RT-pool handoff or image before that segment actually runs).
        const Recording* partial_rec = item.recs[batch.next_rec];
        const auto* seg_base = partial_rec->segments.data();
        const auto* seg_end = seg_base + partial_rec->segments.size();
        for (const Recording::Segment* seg : batch.segs) {
            if (seg < seg_base || seg >= seg_end)
                continue;
            for (Image* img : seg->direct_images) {
                img->published_to_gpu.store(true, std::memory_order_release);
                img->newly_created_unpublished.store(false, std::memory_order_release);
                stamp_image_writer_frontier(img, vk_q, vk_serial, true);
            }
        }
    }
    uint64_t retile_count = 0;
    for (Recording* rec : batch.retire_recs) {
        for (Image* img : rec->first_use) {
            img->published_to_gpu.store(true, std::memory_order_release);
            img->newly_created_unpublished.store(false, std::memory_order_release);
            stamp_image_writer_frontier(img, vk_q, vk_serial, true);
        }
        if (!rec->on_complete.empty()) {
            for (const auto& fn : rec->on_complete)
                entry.pre_fence_callbacks.push_back(fn);
        }
        if (!rec->retiles.empty()) {
            retile_count += rec->retiles.size();
            entry.pre_fence_callbacks.push_back([this, rec] {
                const bool lost = device_lost_.load(std::memory_order_acquire);
                for (const auto& op : rec->retiles) {
                    if (lost) {
                        if (op.handoff)
                            op.handoff->mark_aborted(op.handoff_gen);
                        continue;
                    }
                    finish_retile_into(op.rb, op.dst_va, op.dst_bytes, nullptr, op.host_write_bracket, op.src_offset);
                    if (op.handoff)
                        op.handoff->mark_complete(op.handoff_gen);
                }
            });
        }
        if (!rec->copy_backs.empty()) {
            bool any_pool_backed = false;
            for (const auto& cb : rec->copy_backs) {
                if (cb && cb->is_pool_backed()) {
                    cb->mark_submitted();
                    any_pool_backed = true;
                }
            }
            if (any_pool_backed) {
                entry.pre_fence_callbacks.push_back([this, rec] {
                    if (device_lost_.load(std::memory_order_acquire))
                        return;
                    for (const auto& cb : rec->copy_backs) {
                        if (cb)
                            cb->complete_to_host();
                    }
                });
            }
        }
    }
    for (uint32_t h : batch.uav_write_slots)
        Image::atomic_max_u64(pending_writers_.uav_slot_writer_serial[h & kUavSlotHashMask][vk_q], vk_serial);
    if (batch.has_unknown_image_write)
        Image::atomic_max_u64(pending_writers_.unknown_writer_q_serial[vk_q], vk_serial);
    if (item.pending_writer_mask) {
        if (batch.item_finished)
            remove_parked_pending_writer(item);
        else
            update_parked_pending_writer(item, batch.next_rec, batch.next_seg);
    }
    fixup.release_active_writers();
    const uint32_t posted_cbs = entry.cb_count;
    entry.recordings = std::move(batch.retire_recs);
    if (__builtin_expect(p3_sig != 0, 0)) {
        // gate 79: this batch's retire waits for the DLSS join (p3_join_now registers it with the join's serial)
        p3_.stash = std::move(entry);
        entry = Retire{};
        p3_.has_stash = true;
        p3_.join_value = p3_sig;
    }
    if (folded_fixup) {
        commit.finish_pair_and_unlock(std::move(batch.folded_fixup.retire), fix_vk_serial, std::move(entry), vk_serial);
    } else {
        commit.finish_and_unlock(std::move(entry));
    }
    if (__builtin_expect(track_stutter, 0)) {
        const uint64_t post_end_ns = now_monotonic_ns();
        batch.post_ns = post_end_ns > post_t0 ? (post_end_ns - post_t0) : 0;
        const uint64_t thresh_ns = profile_.stutter_threshold_ns.load(std::memory_order_relaxed);
        const uint64_t worker_total_ns =
            (batch.worker_start_ns && post_end_ns > batch.worker_start_ns) ? (post_end_ns - batch.worker_start_ns) : 0;
        const uint64_t outside_flush_ns = worker_total_ns > batch.flush_ns ? (worker_total_ns - batch.flush_ns) : 0;
        if (__builtin_expect(outside_flush_ns >= thresh_ns, 0)) {
            char detail[640];
            std::snprintf(
                detail, sizeof detail,
                "q=%u lane=%u serial=%llu ticket=%llu segs=%zu cbs=%u admit_us=%llu(uav_reads_cnt=%u mapped_cnt=%u "
                "alias_ev_cnt=%u first_use_cnt=%u check_uav_us=%llu alias_us=%llu cpu_read_lock_us=%llu "
                "mapped_scan_us=%llu wait_us=%llu first_use_us=%llu) acq_ret_us=%llu flush_us=%llu detile_prep_us=%llu "
                "post_flush_us=%llu rt_admit_us=%llu cb_build_us=%llu post_us=%llu q0_lock_us=%llu",
                vk_q, item.lane, static_cast<unsigned long long>(vk_serial),
                static_cast<unsigned long long>(item.ticket), batch.segs.size(), posted_cbs,
                static_cast<unsigned long long>(batch.admit_ns / 1000), batch.admit_uav_reads_cnt,
                batch.admit_mapped_cnt, batch.admit_alias_ev_cnt, batch.admit_first_use_cnt,
                static_cast<unsigned long long>(batch.admit_check_uav_ns / 1000),
                static_cast<unsigned long long>(batch.admit_alias_ns / 1000),
                static_cast<unsigned long long>(batch.admit_cpu_read_lock_ns / 1000),
                static_cast<unsigned long long>(batch.admit_mapped_scan_ns / 1000),
                static_cast<unsigned long long>(batch.admit_wait_ns / 1000),
                static_cast<unsigned long long>(batch.admit_first_use_ns / 1000),
                static_cast<unsigned long long>(batch.acquire_retire_ns / 1000),
                static_cast<unsigned long long>(batch.flush_ns / 1000),
                static_cast<unsigned long long>(fixup.prepare_ns / 1000),
                static_cast<unsigned long long>(batch.post_flush_plan_ns / 1000),
                static_cast<unsigned long long>(batch.sub_rt_admit_ns / 1000),
                static_cast<unsigned long long>(batch.cb_build_ns / 1000),
                static_cast<unsigned long long>(batch.post_ns / 1000),
                static_cast<unsigned long long>(batch.sub_q0_lock_ns / 1000));
            log_stutter_event("ADMIT", outside_flush_ns, detail);
        }
        const uint64_t sub_total_ns = batch.sub_q0_lock_ns + batch.sub_fixup_cb_ns + batch.sub_rt_admit_ns;
        if (__builtin_expect(sub_total_ns >= thresh_ns, 0)) {
            const uint64_t rec_ns =
                batch.sub_fixup_cb_ns >= fixup.prepare_ns ? batch.sub_fixup_cb_ns - fixup.prepare_ns : 0;
            const FixupRecBreakdown& bd = tls_fixup_rec_breakdown;
            const RtManager::AdmitTimings& rtt = tls_rt_admit_timings;
            char detail[640];
            if (batch.sub_rt_admit_ns > 0) {
                std::snprintf(detail, sizeof detail,
                              "q=%u serial=%llu q0_lock=%llu fixup=%llu(res=%llu plan=%llu buf=%llu view=%llu "
                              "rec=%llu stale=%zu) rt_admit=%llu(lock=%llu reap=%llu slab=%llu blas=%llu tlas=%llu "
                              "copy=%llu spare=%u sync=%u) need_fixup=%u rt_ops=%u",
                              vk_q, static_cast<unsigned long long>(vk_serial),
                              static_cast<unsigned long long>(batch.sub_q0_lock_ns / 1000),
                              static_cast<unsigned long long>(batch.sub_fixup_cb_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.resolve_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.plan_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.buf_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.view_ns / 1000),
                              static_cast<unsigned long long>(rec_ns / 1000), fixup.stale_work.size(),
                              static_cast<unsigned long long>(batch.sub_rt_admit_ns / 1000),
                              static_cast<unsigned long long>(rtt.lock_ns / 1000),
                              static_cast<unsigned long long>(rtt.reap_ns / 1000),
                              static_cast<unsigned long long>(rtt.slab_alloc_ns / 1000),
                              static_cast<unsigned long long>(rtt.blas_ns / 1000),
                              static_cast<unsigned long long>(rtt.tlas_ns / 1000),
                              static_cast<unsigned long long>(rtt.copy_ns / 1000), rtt.spare_hits, rtt.sync_allocs,
                              unsigned(need_fixup), batch.sub_rt_ops);
            } else {
                std::snprintf(detail, sizeof detail,
                              "q=%u serial=%llu q0_lock=%llu fixup=%llu(res=%llu plan=%llu buf=%llu view=%llu "
                              "rec=%llu[cb=%llu rng=%llu init=%llu det=%llu reb=%llu end=%llu] stale=%zu rebinds=%u "
                              "inits=%u) rt_admit=0 need_fixup=%u rt_ops=%u",
                              vk_q, static_cast<unsigned long long>(vk_serial),
                              static_cast<unsigned long long>(batch.sub_q0_lock_ns / 1000),
                              static_cast<unsigned long long>(batch.sub_fixup_cb_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.resolve_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.plan_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.buf_ns / 1000),
                              static_cast<unsigned long long>(fixup.prepared.view_ns / 1000),
                              static_cast<unsigned long long>(rec_ns / 1000),
                              static_cast<unsigned long long>(bd.cb_ns / 1000),
                              static_cast<unsigned long long>(bd.range_ns / 1000),
                              static_cast<unsigned long long>(bd.init_ns / 1000),
                              static_cast<unsigned long long>(bd.detile_ns / 1000),
                              static_cast<unsigned long long>(bd.rebind_ns / 1000),
                              static_cast<unsigned long long>(bd.end_ns / 1000), fixup.stale_work.size(),
                              bd.rebind_count, bd.init_count, unsigned(need_fixup), batch.sub_rt_ops);
            }
            log_stutter_event("SUBMIT", sub_total_ns, detail);
        }
        tls_fixup_rec_breakdown = {};
        tls_rt_admit_timings = {};
    }

    for (const auto& cs : cell_signals) {
        if (!cs.emit_vk_signal)
            continue;
        SyncCellProdState& st = sync_cells_.state[cs.idx];
        if (cs.eff_gen > st.cur_gen) {
            st.cur_gen = cs.eff_gen;
            st.cur_val = 0;
            st.first_sem_in_gen = 0;
        }
        st.cur_val = cs.value;
        if (st.first_sem_in_gen == 0)
            st.first_sem_in_gen = cs.sem_val;
        st.last_vk_queue = vk_q;
        st.last_vk_serial = vk_serial;
        SyncCellHistory::Entry evicted{};
        if (sync_cells_.history[cs.idx].push(cs.eff_gen, cs.value, cs.sem_val, vk_q, vk_serial, evicted)) {
            if (evicted.gen != st.last_evicted_gen) {
                st.last_evicted_gen = evicted.gen;
                st.last_evicted_val = 0;
                for (uint32_t qi = 0; qi < kMaxQueues; ++qi)
                    st.evicted_max_serial[qi] = 0;
            }
            if (evicted.value > st.last_evicted_val)
                st.last_evicted_val = evicted.value;
            st.last_evicted_sem = evicted.sem_val;
            if (evicted.vk_queue < kMaxQueues && evicted.vk_serial > st.evicted_max_serial[evicted.vk_queue])
                st.evicted_max_serial[evicted.vk_queue] = evicted.vk_serial;
        }
        sync_cells_.sem_seq[cs.idx].store(cs.sem_val, std::memory_order_release);
    }
    for (const auto& sig : batch.signals)
        if (sig.sync_cell_idx < 0)
            record_marker_signal(sig.cell_va, sig.value, vk_q, vk_serial);
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.submissions;
        stats_.command_buffers += (submit_bufs_.scratch_cbs.size() - batch.bracket_cbs) +
                                  (folded_fixup ? batch.folded_fixup.non_bracket_cbs : 0u);
        ++stats_.queue_submissions[item.lane];
        stats_.retile_readbacks += retile_count;
        stats_.image_initialisations +=
            fixup.init_barriers.size() + fixup.init_depth_clears.size() + batch.inline_handoffs.size();
        stats_.aliased_init_barriers += fixup.aliased_init_count + batch.inline_handoffs.size();
        stats_.rt_reader_waits += rt_reader_wait_count;
        stats_.rt_consumer_waits_elided += rt_consumer_waits_elided;
        stats_.tlas_pub_waits_elided += tlas_pub_waits_elided;
        stats_.fixup_async_waits_elided += fixup.fixup_reader_waits_elided + batch.inline_handoff_peer_waits_elided;
        stats_.completed_cell_waits_elided += batch.completed_cell_waits_elided;
        stats_.slot74_waits += batch.resolved_waits;
        stats_.slot74_cross_queue_waits += batch.resolved_cross_q;
        stats_.sync_cell_signals += batch_sync_cell_signals;
        stats_.sync_cell_signals_deduped += batch_sync_cell_deduped;
        stats_.sync_cell_waits += batch.resolved_sync_cell_waits;
        stats_.in_batch_sync_cell_waits += batch.in_batch_sync_cell_waits;
        stats_.slot74_fallback_waits += batch.resolved_fallback_waits;
        stats_.frame_flag_waits += batch.resolved_frame_flag_waits;
        stats_.fixup_cross_queue_waits += fixup_xq_wait;
        stats_.fixup_cross_queue_waits_elided += batch.fixup_xq_wait_elided;
        stats_.segment_cbs_elided_empty += batch.cbs_elided_empty;
        stats_.segment_cbs_elided_barrier += batch.cbs_elided_barrier;
        stats_.segment_cbs_barrier_only += batch.cbs_barrier_only;
        stats_.segment_cbs_marker_only += batch.cbs_marker_only;
        stats_.segment_cbs_timestamp_only += batch.cbs_timestamp_only;
        stats_.segment_cbs_query_only += batch.cbs_query_only;
        stats_.marker_splits += batch.split_after_signal;
        stats_.merged_unwaited_markers += batch.merged_unwaited_markers;
        stats_.in_batch_marker_waits += batch.in_batch_marker_waits;
        for (const Recording* rec : batch.readback_recordings)
            stats_.profile_query_resets += rec->profile_ts_used;
        stats_.fixup_async_reader_waits += fixup.fixup_reader_waits + batch.inline_handoff_peer_waits;
        stats_.fixup_async_wait_batches += (fixup.fixup_reader_waits != 0 || batch.inline_handoff_peer_waits != 0);
        stats_.fixup_exclusive_wait_free_batches += (need_fixup && !fixup.needs_async_reader_wait());
        stats_.flush_total_ns += batch.flush_ns;
        if (batch.flush_ns > stats_.flush_max_ns)
            stats_.flush_max_ns = batch.flush_ns;
        stats_.after_flush_total_ns += now_monotonic_ns() - batch.flush_start_ns - batch.flush_ns;
        stats_.flushes_without_scan += batch.scan ? 0 : 1;
        ++stats_.scan_by_reason[batch.scan_reason_mask];
        if (batch.scan) {
            ++stats_.scan_submissions;
            ++stats_.scan_by_lane[item.lane];
            if (batch.resolved_cpu_waits > 0)
                ++stats_.scan_wait_with_cpu;
            else if (batch.has_gpu_only_wait)
                ++stats_.scan_wait_gpu_only;
            if (batch.is_split_cont)
                ++stats_.scan_split_continuation;
        } else {
            if (batch.has_gpu_only_wait)
                ++stats_.skip_wait_gpu_only;
            if (!batch.allow_park)
                ++stats_.skip_unparked;
        }
    }
}

bool VkDeviceContext::try_submit_item(ParkedItem& item, bool allow_park) {
    if (item.kind == ParkedItem::Kind::Signal) {
        process_signal_op(item.lane, item.fence, item.fence_value, item.frame_fence, item.present_submit_seq,
                          item.enqueue_tsc);
        return true;
    }
    if (item.kind == ParkedItem::Kind::Present) {
        if (item.present)
            produce_present_on_submit_worker(item.present);
        return true;
    }
    const uint32_t vk_q = vk_queue_for_lane(item.lane);

    for (;;) {
        AdmittedBatch batch;
        if (!admit_batch_segments(item, vk_q, allow_park, batch)) {
            if (batch.aborted_on_loss && allow_park) {
                const uint32_t rem_items =
                    item.coalesced_bounds.empty()
                        ? 1u
                        : uint32_t(item.coalesced_bounds.size() -
                                   std::min<size_t>(item.coalesced_bound_idx, item.coalesced_bounds.size()));
                if (rem_items) {
                    q_unsubmitted_[vk_q].fetch_sub(rem_items, std::memory_order_acq_rel);
                    q_queued_[vk_q].fetch_sub(rem_items, std::memory_order_acq_rel);
                }
                if (item.pending_ring_mask) {
                    gpu_memory_.note_frame_arena_ring_reader_cancelled(item.pending_ring_mask, item.pool4_rot_gen);
                    item.pending_ring_mask = 0;
                    item.pool4_rot_gen = 0;
                }
                if (item.pending_fixed_mask) {
                    gpu_memory_.note_frame_arena_fixed_reader_cancelled(item.pending_fixed_mask);
                    item.pending_fixed_mask = 0;
                }
                if (item.slot2_pending_token) {
                    gpu_memory_.slot2_checking().note_cancelled(item.slot2_pending_token);
                    item.slot2_pending_token = 0;
                }
                if (__builtin_expect(checking_mode() && item.lane != 0, 0))
                    note_peer_execute_finished(item.submit_seq);
                for (size_t i = item.rec_idx; i < item.recs.size(); ++i)
                    release_submission(item.recs[i]);
                if (item.coalesced_bounds.empty()) {
                    if (item.ticket)
                        completion_.advance_completed_ticket(item.ticket);
                } else {
                    for (size_t bi = item.coalesced_bound_idx; bi < item.coalesced_bounds.size(); ++bi)
                        if (item.coalesced_bounds[bi].ticket)
                            completion_.advance_completed_ticket(item.coalesced_bounds[bi].ticket);
                }
                return true;
            }
            return false;
        }
        // Validate DLSS evaluate / RR / FG capture queue-0 & universal-family invariants per admitted segment BEFORE
        // posting any command buffer (catches split recordings before their final segment retires).
        for (const Recording::Segment* seg : batch.segs) {
            const char* bad_op = nullptr;
            if (!seg->dlss_evals.empty() && vk_q != 0)
                bad_op = "dlss_eval";
            else if (!seg->dlss_nr_evals.empty() && vk_q != 0)
                bad_op = "dlss_nr_eval";
            else if (!seg->dlss_rr_commits.empty() && (vk_q != 0 || seg->compute_family))
                bad_op = "rr_gbuffer";
            else if (!seg->dlss_rr_pre_transp_commits.empty() && (vk_q != 0 || seg->compute_family))
                bad_op = "rr_pre_transp";
            else if (seg->has_dlss_hudless && (vk_q != 0 || seg->compute_family))
                bad_op = "fg_hudless";
            if (__builtin_expect(bad_op != nullptr, 0)) {
                DIAG(gpu_dlss_failed, "type=capture_non_q0 op=%s queue=%u compute=%u", bad_op, vk_q,
                     unsigned(seg->compute_family));
                stop_loudly("DLSS evaluate / RR / FG capture submitted on non-q0 queue or compute-family segment", 0);
            }
        }
        TL_ZONE_V(zone, submit, "submit batch", submit);
        zone.set_arg(item.ticket);
        TL_FLOW_IN(submit, "submission", item.ticket);

        if (__builtin_expect(!batch.readback_recordings.empty(), 0)) {
            // The completion thread must read the previous execution's queries and packet staging before this
            // batch reuses them.
            bool need_wait = false;
            for (const Recording* rec : batch.readback_recordings)
                if (rec->readback_inflight.load(std::memory_order_acquire) != 0)
                    need_wait = true;
            if (need_wait) {
                // Flush any corked same-queue submission ahead of us so its readback can actually retire on the GPU.
                if (__builtin_expect(submitter_.is_corked(), 0))
                    submitter_.uncork();
                std::unique_lock<std::mutex> lock(completion_.mutex);
                completion_.fence_waiter_count.fetch_add(1u, std::memory_order_seq_cst);
                completion_.fence_cv.wait(lock, [&] {
                    if (device_lost_.load(std::memory_order_acquire))
                        return true;
                    for (const Recording* rec : batch.readback_recordings)
                        if (rec->readback_inflight.load(std::memory_order_acquire) != 0)
                            return false;
                    return true;
                });
                completion_.fence_waiter_count.fetch_sub(1u, std::memory_order_release);
            }
            for (Recording* rec : batch.readback_recordings)
                rec->readback_inflight.fetch_add(1, std::memory_order_release);
        }

        const uint64_t ar0 = __builtin_expect(batch.track_stutter, 0) ? now_monotonic_ns() : 0;
        Retire entry = completion_.acquire_retire();
        if (__builtin_expect(batch.track_stutter, 0))
            batch.acquire_retire_ns = now_monotonic_ns() - ar0;
        uint32_t next_bound_idx = item.coalesced_bound_idx;
        if (item.coalesced_bounds.empty()) {
            entry.serial = batch.item_finished ? item.ticket : 0;
            entry.finished_items = batch.item_finished ? 1u : 0u;
        } else {
            entry.serial = 0;
            entry.finished_items = 0;
            while (next_bound_idx < item.coalesced_bounds.size() &&
                   item.coalesced_bounds[next_bound_idx].rec_end <= batch.next_rec) {
                const uint64_t t = item.coalesced_bounds[next_bound_idx].ticket;
                if (t != 0) {
                    if (entry.serial == 0)
                        entry.serial = t;
                    else
                        entry.extra_serials.push_back(t);
                }
                ++entry.finished_items;
                ++next_bound_idx;
            }
        }
        if (__builtin_expect(checking_mode(), 0)) {
            entry.exec_frame = item.exec_frame;
            entry.submit_seq = item.submit_seq;
        }
        flush_and_prepare_fixups(batch, entry);

        const bool track_stutter = batch.track_stutter;
        const bool need_fixup = batch.fixup.needed();
        // Validate & commit DLSS-FG HUD-less captures in strict GPU submission order BEFORE standalone_fixup /
        // folded_q0_fixup / submit_bufs_.scratch_init / inline_handoffs / retire_recs stamp this batch's own vk_serial
        // & initialized=true onto uninitialized images.
        bool batch_has_hudless = false;
        for (const Recording* rec : batch.retire_recs) {
            if (__builtin_expect(!rec->dlss_hudless_captures.empty(), 0)) {
                batch_has_hudless = true;
                break;
            }
        }
        if (__builtin_expect(batch_has_hudless, 0))
            dlss_fg_commit_hudless_captures_from_batch(batch.retire_recs, batch.uav_write_slots, item.enqueue_frame);

        // Fixup CBs always execute on q0 so image layouts and detiles are globally ordered before q1..q4 read them.
        // - Compute queue (`vk_q != 0`): submits a standalone q0 fixup ahead of the compute queue's batch.
        // - Universal queue (`vk_q == 0`) with multiple queues (`vk_queue_count_ > 1`): folds the fixup and main
        //   VkSubmitInfo2s into ONE vkQueueSubmit2(q0, 2, ...) call while preserving fixup's earlier timeline signal
        //   (`frontiers_.last_global_fixup_q0`) so peer compute queues never stall behind q0's graphics segments.
        // - Single-queue device (`vk_queue_count_ == 1`): records fix_cb inline at the head of the single
        // VkSubmitInfo2.
        const bool standalone_fixup = need_fixup && vk_q != 0;
        const bool has_leading_handoff = !batch.inline_handoffs.empty() && batch.inline_handoffs[0].before_seg_ord == 0;
        bool has_uninit_leading_handoff = false;
        for (const auto& h : batch.inline_handoffs) {
            if (h.before_seg_ord != 0)
                break;
            if (h.was_uninitialized) {
                has_uninit_leading_handoff = true;
                break;
            }
        }
        const bool folded_has_fixup_work = need_fixup && vk_q == 0 && vk_queue_count_ > 1;
        const bool folded_pre_submit = vk_queue_count_ > 1 && (folded_has_fixup_work || has_uninit_leading_handoff);
        const bool inline_fixup = need_fixup && vk_q == 0 && vk_queue_count_ == 1;
        if (standalone_fixup)
            submit_standalone_q0_fixup(batch, entry, track_stutter);

        // Pre-record fixup, inline-handoff, RT (TLAS publish & per-segment BLAS/TLAS), DLSS, and profile-reset
        // command buffers strictly OFF q0_submit_mutex_ and OFF streamed_image_order_mutex_ so gfx_submit,
        // run_now()/present, and StreamedTextureManager never serialize on CPU CB recording. Only GPU-detile fixups
        // (which tag detiler slice/heap-slot retirements with the final q0 timeline serial) and rare CPU readback
        // tails record under q0_submit_mutex_ (and still outside streamed_image_order_mutex_).
        const bool home_compute = dedicated_compute() && vk_q != 0;
        const bool has_non_streamed = has_non_streamed_fixup_work(batch.fixup);
        const bool need_locked_gpu_detile_fixup = has_non_streamed && batch.fixup.prepared.has_gpu_detile();
        VkCommandBuffer pre_folded_fix_cb = VK_NULL_HANDLE;
        VkCommandBuffer pre_leading_hcb = VK_NULL_HANDLE;
        VkCommandBuffer pre_inline_fix_cb = VK_NULL_HANDLE;
        PreRecordedFixupCb fix_stamp_arr[2]{};
        uint32_t fix_stamp_cnt = 0;

        if (folded_pre_submit) {
            FixupPlan& fixup = batch.fixup;
            Retire& fix_retire = batch.folded_fixup.retire;
            fix_retire = completion_.acquire_retire();
            fix_retire.vk_queue = vk_q;
            fix_retire.lane_fence_target = false;
            fix_retire.serial = 0;
            if (__builtin_expect(checking_mode(), 0))
                fix_retire.exec_frame = item.exec_frame;
            fix_retire.exec_ticket = item.ticket;
            if (folded_has_fixup_work)
                fix_retire.release_objects.swap(entry.release_objects);

            const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
            if (folded_has_fixup_work && has_non_streamed && !need_locked_gpu_detile_fixup) {
                pre_folded_fix_cb = record_fixup_cb_locked(UINT64_MAX, fixup.init_barriers, fixup.stale, fixup.prepared,
                                                           fixup.rebinds, fix_retire, &fixup.init_depth_clears,
                                                           &fixup.arena_writes, &fixup.buffer_nulls);
                fix_stamp_arr[fix_stamp_cnt++] = {pre_folded_fix_cb, false};
            }
            if (has_leading_handoff) {
                size_t leading_n = 0;
                while (leading_n < batch.inline_handoffs.size() &&
                       batch.inline_handoffs[leading_n].before_seg_ord == 0) {
                    ++leading_n;
                }
                pre_leading_hcb =
                    record_inline_handoff_cb_locked(UINT64_MAX, vk_q, 0u, batch.inline_handoffs.data(), leading_n);
                fix_stamp_arr[fix_stamp_cnt++] = {pre_leading_hcb, home_compute};
                batch.folded_fixup.inline_handoff_count = uint32_t(leading_n);
            }
            if (__builtin_expect(track_stutter && fix_stamp_cnt > 0, 0)) {
                const uint64_t fc_dt = now_monotonic_ns() - fc0;
                batch.sub_fixup_cb_ns += fc_dt;
                batch.cb_build_ns += fc_dt;
            }
        }
        if (inline_fixup && has_non_streamed && !need_locked_gpu_detile_fixup) {
            const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
            pre_inline_fix_cb = record_fixup_cb_locked(
                UINT64_MAX, batch.fixup.init_barriers, batch.fixup.stale, batch.fixup.prepared, batch.fixup.rebinds,
                entry, &batch.fixup.init_depth_clears, &batch.fixup.arena_writes, &batch.fixup.buffer_nulls);
            if (__builtin_expect(track_stutter, 0)) {
                const uint64_t fc_dt = now_monotonic_ns() - fc0;
                batch.sub_fixup_cb_ns += fc_dt;
                batch.cb_build_ns += fc_dt;
            }
        }

        const uint64_t pre_main_t0 = __builtin_expect(track_stutter, 0) ? now_monotonic_ns() : 0;
        tls_prerecorded_main.reset();
        tls_prerecorded_main.owner = this;
        tls_prerecorded_main.batch = &batch;
        if (pre_inline_fix_cb != VK_NULL_HANDLE)
            tls_prerecorded_main.stamp_list.push_back({pre_inline_fix_cb, false});
        if (VkCommandBuffer resets = record_profile_resets_locked(batch, vk_q, UINT64_MAX)) {
            tls_prerecorded_main.profile_resets_cb = resets;
            tls_prerecorded_main.stamp_list.push_back({resets, home_compute});
        }
        uint32_t submit_prof_op_idx = uint32_t(entry.submit_profile_spans.size()) + 1u;
        if (caps_.native_rt && rt_manager_.needs_tlas_publish()) {
            VkCommandBuffer rt_cb = take_fixup_buffer_locked(UINT64_MAX, vk_q);
            if (!rt_cb)
                stop_loudly("submit_worker: vkAllocateCommandBuffers failed for pending RtTlasTable publish", 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(rt_cb, &bi);
            debug_labels_.begin(rt_cb, "rt tlas t%llu", (unsigned long long)item.ticket);
            uint32_t rt_ts = UINT32_MAX;
            uint64_t rt_frame = 0;
            if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(rt_frame), 0)) {
                rt_ts = alloc_submit_ts_pair_locked();
                vkCmdResetQueryPool(rt_cb, fixup_ts_pool_, rt_ts, 2);
                vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts);
            }
            bool flushed_table = false;
            const uint64_t rt0 = track_stutter ? now_monotonic_ns() : 0;
            const RtOpResult res = rt_manager_.flush_pending_tlas_publish(rt_cb, item.ticket, entry.callbacks,
                                                                          &flushed_table, home_compute);
            if (__builtin_expect(track_stutter, 0))
                batch.sub_rt_admit_ns += now_monotonic_ns() - rt0;
            if (__builtin_expect(rt_ts != UINT32_MAX, 0)) {
                vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts + 1);
                if (flushed_table) {
                    Retire::SubmitProfileSpan sp{};
                    sp.kind = Recording::kProfileRtTlasPublish;
                    sp.ts_begin = rt_ts;
                    sp.frame = rt_frame;
                    sp.op_idx = submit_prof_op_idx++;
                    sp.dim0 = 1;
                    sp.wg0 = 1;
                    entry.submit_profile_spans.push_back(sp);
                }
            }
            debug_labels_.end(rt_cb);
            vkEndCommandBuffer(rt_cb);
            if (!res.ok) {
                {
                    std::lock_guard<std::mutex> lk(rt_err_mutex_);
                    last_rt_error_ = res;
                }
                if (rt_stop_on_error_.load(std::memory_order_acquire))
                    stop_loudly(res.why.c_str(), 0);
            }
            tls_prerecorded_main.tlas_pub_cb = rt_cb;
            tls_prerecorded_main.stamp_list.push_back({rt_cb, home_compute});
            tls_prerecorded_main.rt_published |= flushed_table;
            tls_prerecorded_main.rt_recorded |= flushed_table;
        }
        size_t handoff_cursor = batch.folded_fixup.inline_handoff_count;
        for (uint32_t seg_ord = 0; seg_ord < uint32_t(batch.segs.size()); ++seg_ord) {
            Recording::Segment* seg = batch.segs[seg_ord];
            PreRecordedSegExtra ex{};
            ex.seg_ord = seg_ord;
            bool any_ex = false;
            if (__builtin_expect(handoff_cursor < batch.inline_handoffs.size() &&
                                     batch.inline_handoffs[handoff_cursor].before_seg_ord == seg_ord,
                                 0)) {
                const size_t start = handoff_cursor;
                while (handoff_cursor < batch.inline_handoffs.size() &&
                       batch.inline_handoffs[handoff_cursor].before_seg_ord == seg_ord) {
                    ++handoff_cursor;
                }
                ex.handoff_cb = record_inline_handoff_cb_locked(
                    UINT64_MAX, vk_q, seg_ord, batch.inline_handoffs.data() + start, handoff_cursor - start);
                tls_prerecorded_main.stamp_list.push_back({ex.handoff_cb, home_compute});
                any_ex = true;
            }
            if (__builtin_expect(!seg->cb_skip && !seg->query_resets.empty(), 0)) {
                ex.query_resets_cb = record_seg_query_resets_cb_locked(UINT64_MAX, vk_q, seg_ord, seg->query_resets);
                tls_prerecorded_main.stamp_list.push_back({ex.query_resets_cb, home_compute});
                any_ex = true;
            }
            if (__builtin_expect(!seg->dlss_rr_commits.empty(), 0))
                dlss_rr_commit_captures_submit(seg->dlss_rr_commits, item.enqueue_frame);
            if (__builtin_expect(!seg->dlss_rr_pre_transp_commits.empty(), 0))
                dlss_rr_commit_pre_transp_captures_submit(seg->dlss_rr_pre_transp_commits, item.enqueue_frame);
            if (__builtin_expect(!seg->dlss_evals.empty() || !seg->dlss_nr_evals.empty(), 0)) {
                // Submit-order NGX DLSS evaluation (SR/RR/NR): runs strictly after preceding CL_Deferred / CL_Water /
                // PostFX commits and strictly before subsequent CL_HUD / PresentX in a dedicated universal-family
                // command buffer (never mixes classic NGX descriptor sets with VK_EXT_descriptor_heap, and never
                // acquires dlss_mutex_ or calls run_now() / flush_gpu_memory() / wait_idle()).
                // gate 78 (GFX_MB_P3): the pre-recorded path too: a compute-pool buffer, forked onto the M-b queue
                const bool p3_dlss = vk_q == 0 && mb_queue_ != VK_NULL_HANDLE && dedicated_compute() &&
                                     seg->dlss_nr_evals.empty() && mb_p3_on(item.enqueue_frame);
                // gate 79 (GFX_P3_HOLE): the deferred-join fork, reading a depth snapshot taken on queue 0 just before
                VkCommandBuffer p3_copy_in = VK_NULL_HANDLE;
                // (only as the item's last segment: nothing after it on queue 0 may read what the evaluate writes)
                bool p3_hole = false;
                if (p3_dlss && p3_hole_enabled()) {
                    // segments after it in the batch may only carry barriers, markers or timestamps (nothing that
                    // reads or writes memory, signals, or runs RT/DLSS work)
                    bool tail_ok = true;
                    for (size_t k = seg_ord + 1; k < batch.segs.size(); ++k) {
                        const Recording::Segment* t = batch.segs[k];
                        if (!t->cb_skip && (t->cb_content & ~(Recording::kSegCbBarrier | Recording::kSegCbMarker |
                                                              Recording::kSegCbTimestamp)) != 0)
                            tail_ok = false;
                        if (!t->signals.empty() || !t->rt_ops.empty() || !t->dlss_evals.empty() ||
                            !t->dlss_nr_evals.empty() || !t->query_resets.empty())
                            tail_ok = false;
                    }
                    const uint32_t why = p3_.has_stash                     ? 0u
                                         : p3_.hold                        ? 1u
                                         : seg->dlss_evals.size() != 1     ? 2u
                                         : !tail_ok                        ? 3u
                                         : (!batch.item_finished && !batch.p3_split) ? 4u
                                         : (batch.item_finished && batch.item->extra != VK_NULL_HANDLE)
                                             ? 5u
                                             : (p3_prepare_snapshot_locked(seg->dlss_evals[0].op.depth, p3_copy_in)
                                                    ? 7u
                                                    : 6u);
                    p3_hole = why == 7u;
                    if (p3_hole) {
                        const DlssEvaluateDesc& o = seg->dlss_evals[0].op;
                        const Image* g[5] = {o.color, o.motion_vectors, o.output, o.exposure, o.reactive};
                        for (int k = 0; k < 5; ++k)
                            g_p3_guard_images[k].store(g[k] ? reinterpret_cast<uint64_t>(g[k]->image) : 0,
                                                       std::memory_order_relaxed);
                    }
                    if (!p3_hole && (++p3_.n_refuse[why], ++p3_.n_refuse_total % 500u == 1u))
                        std::fprintf(stderr,
                                     "[gfx] P3: %llu deferred-join refusals: stash %llu hold %llu evals %llu "
                                     "not-last-seg %llu (seg %u of %zu) unfinished %llu extra %llu snapshot %llu\n",
                                     (unsigned long long)p3_.n_refuse_total, (unsigned long long)p3_.n_refuse[0],
                                     (unsigned long long)p3_.n_refuse[1], (unsigned long long)p3_.n_refuse[2],
                                     (unsigned long long)p3_.n_refuse[3], seg_ord, batch.segs.size(),
                                     (unsigned long long)p3_.n_refuse[4], (unsigned long long)p3_.n_refuse[5],
                                     (unsigned long long)p3_.n_refuse[6]);
                }
                VkCommandBuffer dlss_cb = p3_dlss ? take_fixup_buffer_locked(UINT64_MAX, vk_q, false, /*force_compute=*/true)
                                                  : take_fixup_buffer_locked(UINT64_MAX, vk_q, /*force_universal=*/true);
                if (!dlss_cb)
                    stop_loudly("submit_worker: vkAllocateCommandBuffers failed for DLSS evaluate", 0);
                dlss_detail::tl_dlss_compute_queue = p3_dlss;
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(dlss_cb, &bi);
                debug_labels_.begin(dlss_cb, "dlss eval t%llu", (unsigned long long)item.ticket);
                uint64_t dlss_frame = 0;
                uint32_t dlss_ts = UINT32_MAX;
                if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(dlss_frame), 0)) {
                    dlss_ts = alloc_submit_ts_pair_locked();
                    vkCmdResetQueryPool(dlss_cb, fixup_ts_pool_, dlss_ts, 2);
                    vkCmdWriteTimestamp2(dlss_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, dlss_ts);
                }
                for (const Recording::DlssEvalOp& ev : seg->dlss_evals) {
                    bool ev_ok = false;
                    if (p3_hole) { // gate 79: NGX and the FG/NR capture read the snapshot
                        Recording::DlssEvalOp ev2 = ev;
                        ev2.eval_params.depth.image = p3_.snap->image;
                        ev2.eval_params.depth.view = p3_.snap->view;
                        dlss_detail::tl_p3_depth_src = p3_.snap->image;
                        ev_ok = dlss_sr_submit_record_evaluate(dlss_cb, ev2, item.enqueue_frame, entry);
                        dlss_detail::tl_p3_depth_src = VK_NULL_HANDLE;
                    } else {
                        ev_ok = dlss_sr_submit_record_evaluate(dlss_cb, ev, item.enqueue_frame, entry);
                    }
                    if (!ev_ok)
                        stop_loudly("DlssEvaluate: submit-time NGX evaluation failed (see stderr)", 0);
                    // Its breadcrumb, once NGX's work has left the pipe: a loss inside NGX leaves the recording's slot
                    // at this operation (the translator writes none for it into the segment buffer, which runs first).
                    if (ev.diag_op_idx != UINT32_MAX && ev.rec && ev.rec->breadcrumb_slot != UINT32_MAX)
                        write_breadcrumb(dlss_cb, ev.rec->breadcrumb_slot, ev.diag_op_idx + 1,
                                         breadcrumb_mode() == BreadcrumbMode::Full);
                }
                for (const Recording::DlssNrEvalOp& nr_ev : seg->dlss_nr_evals) {
                    // DLSS 5 Neural Rendering runs in-place on the post-tonemap pre-HUD scene buffer; on a transient
                    // failure, dlss_nr_submit_record_evaluate emits gpu_dlss_failed and leaves display_buf intact.
                    (void)dlss_nr_submit_record_evaluate(dlss_cb, nr_ev, item.enqueue_frame, entry);
                }
                if (__builtin_expect(dlss_ts != UINT32_MAX, 0)) {
                    vkCmdWriteTimestamp2(dlss_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, dlss_ts + 1);
                    Retire::SubmitProfileSpan sp{};
                    sp.kind = Recording::kProfileDlss;
                    sp.ts_begin = dlss_ts;
                    sp.frame = dlss_frame;
                    sp.op_idx = submit_prof_op_idx++;
                    sp.seg = seg_ord;
                    sp.dim0 = uint32_t(seg->dlss_evals.size() + seg->dlss_nr_evals.size());
                    entry.submit_profile_spans.push_back(sp);
                }
                debug_labels_.end(dlss_cb);
                vkEndCommandBuffer(dlss_cb);
                dlss_detail::tl_dlss_compute_queue = false;
                ex.dlss_cb = dlss_cb;
                ex.dlss_mb = p3_dlss;
                if (p3_hole) {
                    // gate 79: its reuse waits for the join (p3_join_now stamps it with the join's serial)
                    ex.p3_signal = ++p3_.value;
                    ex.p3_copy_in = p3_copy_in;
                    p3_.stash_cbs.push_back(dlss_cb);
                    entry.callbacks.push_back([s = p3_.snap, n = p3_.n1] {});
                } else {
                    tls_prerecorded_main.stamp_list.push_back({dlss_cb, p3_dlss});
                }
                any_ex = true;
            }
            if (!seg->rt_ops.empty()) {
                // B04 + descriptor-heap isolation: admit native RT ops in exact queue admission order into a dedicated
                // command buffer so Close() never mutates device RT state and classic compute push constants never mix
                // into a VK_EXT_descriptor_heap command buffer.
                VkCommandBuffer rt_cb = take_fixup_buffer_locked(UINT64_MAX, vk_q);
                if (!rt_cb)
                    stop_loudly("submit_worker: vkAllocateCommandBuffers failed for native RT ops", 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(rt_cb, &bi);
                debug_labels_.begin(rt_cb, "rt ops t%llu", (unsigned long long)item.ticket);
                auto async_err_cb = [this](const RtOpResult& err) {
                    if (err.ok)
                        return;
                    {
                        std::lock_guard<std::mutex> lk(rt_err_mutex_);
                        last_rt_error_ = err;
                    }
                    if (rt_stop_on_error_.load(std::memory_order_acquire))
                        stop_loudly(err.why.c_str(), 0);
                };
                bool seg_published_table = false;
                bool seg_in_place_as_update = false;
                RtManager::AdmitTimings seg_rt_timings{};
                const uint64_t rt0 = track_stutter ? now_monotonic_ns() : 0;
                RtOpResult res = RtOpResult::success();
                uint64_t rt_frame = 0;
                if (__builtin_expect(fixup_ts_pool_ && frame_profile_armed(rt_frame), 0)) {
                    // Stage 6E: Group contiguous same-category RT ops (BLAS build, TLAS build, AS copy) inside `rt_cb`
                    // and stamp each category separately with zero change to the emitted Vulkan AS commands.
                    auto rt_kind_of = [](const RtOpPayload& op) noexcept -> uint8_t {
                        if (op.kind == RtOpPayload::Kind::Copy)
                            return Recording::kProfileRtAsCopy;
                        return op.build.inputs_type == 0u ? Recording::kProfileRtTlasBuild
                                                          : Recording::kProfileRtBlasBuild;
                    };
                    for (size_t i = 0; i < seg->rt_ops.size();) {
                        const uint8_t kind = rt_kind_of(seg->rt_ops[i]);
                        size_t j = i + 1;
                        while (j < seg->rt_ops.size() && rt_kind_of(seg->rt_ops[j]) == kind)
                            ++j;
                        const uint32_t rt_ts = alloc_submit_ts_pair_locked();
                        vkCmdResetQueryPool(rt_cb, fixup_ts_pool_, rt_ts, 2);
                        vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts);
                        bool run_pub = false;
                        bool run_in_place = false;
                        RtManager::AdmitTimings run_timings{};
                        res = rt_manager_.admit_ops(rt_cb, seg->rt_ops.data() + i, j - i, gpu_memory_, item.ticket,
                                                    entry.callbacks, entry.pre_fence_callbacks, async_err_cb, &run_pub,
                                                    track_stutter ? &run_timings : nullptr, &run_in_place, home_compute,
                                                    item.enqueue_unmap_seq);
                        vkCmdWriteTimestamp2(rt_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, rt_ts + 1);
                        seg_published_table |= run_pub;
                        seg_in_place_as_update |= run_in_place;
                        if (track_stutter) {
                            seg_rt_timings.lock_ns += run_timings.lock_ns;
                            seg_rt_timings.reap_ns += run_timings.reap_ns;
                            seg_rt_timings.slab_alloc_ns += run_timings.slab_alloc_ns;
                            seg_rt_timings.blas_ns += run_timings.blas_ns;
                            seg_rt_timings.tlas_ns += run_timings.tlas_ns;
                            seg_rt_timings.copy_ns += run_timings.copy_ns;
                            seg_rt_timings.spare_hits += run_timings.spare_hits;
                            seg_rt_timings.sync_allocs += run_timings.sync_allocs;
                        }
                        Retire::SubmitProfileSpan sp{};
                        sp.kind = kind;
                        sp.ts_begin = rt_ts;
                        sp.frame = rt_frame;
                        sp.op_idx = submit_prof_op_idx++;
                        sp.seg = seg_ord;
                        sp.dim0 = uint32_t(j - i);
                        for (size_t k = i; k < j; ++k) {
                            const RtOpPayload& op = seg->rt_ops[k];
                            if (kind == Recording::kProfileRtAsCopy) {
                                if (op.copy.mode == 1u)
                                    ++sp.dim1;
                                else
                                    ++sp.dim2;
                            } else if (kind == Recording::kProfileRtBlasBuild) {
                                if (op.build.inputs_flags & (1u << 5))
                                    ++sp.dim1;
                                if (op.build.is_rebuild_from_geometry)
                                    ++sp.dim2;
                                sp.wg0 += uint32_t(op.build.geoms.size());
                            } else {
                                if (op.build.inputs_flags & (1u << 5))
                                    ++sp.dim1;
                                sp.dim2 += op.build.num_descs;
                            }
                        }
                        if (kind == Recording::kProfileRtTlasBuild)
                            sp.wg0 = run_pub ? 1u : 0u;
                        entry.submit_profile_spans.push_back(sp);
                        if (!res.ok)
                            break;
                        i = j;
                    }
                } else {
                    res = rt_manager_.admit_ops(rt_cb, seg->rt_ops, gpu_memory_, item.ticket, entry.callbacks,
                                                entry.pre_fence_callbacks, std::move(async_err_cb),
                                                &seg_published_table, track_stutter ? &seg_rt_timings : nullptr,
                                                &seg_in_place_as_update, home_compute, item.enqueue_unmap_seq);
                }
                if (__builtin_expect(track_stutter, 0)) {
                    batch.sub_rt_admit_ns += now_monotonic_ns() - rt0;
                    batch.sub_rt_ops += uint32_t(seg->rt_ops.size());
                    tls_rt_admit_timings.lock_ns += seg_rt_timings.lock_ns;
                    tls_rt_admit_timings.reap_ns += seg_rt_timings.reap_ns;
                    tls_rt_admit_timings.slab_alloc_ns += seg_rt_timings.slab_alloc_ns;
                    tls_rt_admit_timings.blas_ns += seg_rt_timings.blas_ns;
                    tls_rt_admit_timings.tlas_ns += seg_rt_timings.tlas_ns;
                    tls_rt_admit_timings.copy_ns += seg_rt_timings.copy_ns;
                    tls_rt_admit_timings.spare_hits += seg_rt_timings.spare_hits;
                    tls_rt_admit_timings.sync_allocs += seg_rt_timings.sync_allocs;
                }
                debug_labels_.end(rt_cb);
                vkEndCommandBuffer(rt_cb);
                if (!res.ok) {
                    {
                        std::lock_guard<std::mutex> lk(rt_err_mutex_);
                        last_rt_error_ = res;
                    }
                    if (rt_stop_on_error_.load(std::memory_order_acquire))
                        stop_loudly(res.why.c_str(), 0);
                }
                ex.rt_cb = rt_cb;
                tls_prerecorded_main.stamp_list.push_back({rt_cb, home_compute});
                tls_prerecorded_main.rt_published |= seg_published_table;
                tls_prerecorded_main.rt_in_place_as_update |= seg_in_place_as_update;
                tls_prerecorded_main.rt_recorded = true;
                any_ex = true;
            }
            if (any_ex)
                tls_prerecorded_main.seg_extras.push_back(ex);
        }
        // At most: a start, a fixup, an RT publish, the lists, and two more per segment with RT work after it.
        uint32_t rt_segs = 0;
        for (const Recording::Segment* seg : batch.segs)
            rt_segs += !seg->rt_ops.empty();
        batch.brackets = gpu_timeline_.begin(4 + 2 * rt_segs, vk_q, item.ticket, item.enqueue_tsc);
        if (__builtin_expect(track_stutter, 0)) {
            const uint64_t pre_dt = now_monotonic_ns() - pre_main_t0;
            batch.cb_build_ns += pre_dt > batch.sub_rt_admit_ns ? (pre_dt - batch.sub_rt_admit_ns) : 0;
        }

        // Narrow QueueCommit strictly to queue serial assignment, serial-dependent GPU-detile/readback CBs,
        // wait assembly, submitter handoff, and retirement registration.
        {
            uint64_t ql_ns = 0;
            QueueCommit commit(*this, vk_q, (vk_q == 0 && track_stutter) ? &ql_ns : nullptr);
            if (__builtin_expect(track_stutter, 0))
                batch.sub_q0_lock_ns += ql_ns;
            uint64_t fix_vk_serial = 0;
            uint64_t vk_serial = commit.vk_serial();
            if (folded_pre_submit) {
                fix_vk_serial = commit.vk_serial();
                vk_serial = vk_submitted_.fetch_add(1, std::memory_order_acq_rel) + 1;
                batch.folded_fixup.active = true;
                batch.folded_fixup.has_fixup_work = folded_has_fixup_work;
                batch.folded_fixup.vk_serial = fix_vk_serial;
                batch.folded_fixup.main_vk_serial = vk_serial;
            }
            for (uint32_t i = 0; i < fix_stamp_cnt; ++i)
                stamp_fixup_buffer_serial(submit_bufs_, fix_stamp_arr[i], vk_q, fix_vk_serial);
            for (const PreRecordedFixupCb& rec : tls_prerecorded_main.stamp_list)
                stamp_fixup_buffer_serial(submit_bufs_, rec, vk_q, vk_serial);
            entry.vk_queue = vk_q;
            entry.vk_serial = vk_serial;
            for (Recording::Segment* seg : batch.segs)
                seg->vk_serial = vk_serial;

            // GPU-detile fixups (which tag detiler slice/heap-slot retirement with final q0 serial) and rare
            // CPU-readback tails still record outside streamed_image_order_mutex_.
            if (folded_pre_submit && folded_has_fixup_work && need_locked_gpu_detile_fixup) {
                const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
                pre_folded_fix_cb = record_fixup_cb_locked(fix_vk_serial, batch.fixup.init_barriers, batch.fixup.stale,
                                                           batch.fixup.prepared, batch.fixup.rebinds,
                                                           batch.folded_fixup.retire, &batch.fixup.init_depth_clears,
                                                           &batch.fixup.arena_writes, &batch.fixup.buffer_nulls);
                if (__builtin_expect(track_stutter, 0)) {
                    const uint64_t fc_dt = now_monotonic_ns() - fc0;
                    batch.sub_fixup_cb_ns += fc_dt;
                    batch.cb_build_ns += fc_dt;
                }
            }
            if (inline_fixup && need_locked_gpu_detile_fixup) {
                const uint64_t fc0 = track_stutter ? now_monotonic_ns() : 0;
                pre_inline_fix_cb = record_fixup_cb_locked(
                    vk_serial, batch.fixup.init_barriers, batch.fixup.stale, batch.fixup.prepared, batch.fixup.rebinds,
                    entry, &batch.fixup.init_depth_clears, &batch.fixup.arena_writes, &batch.fixup.buffer_nulls);
                if (__builtin_expect(track_stutter, 0)) {
                    const uint64_t fc_dt = now_monotonic_ns() - fc0;
                    batch.sub_fixup_cb_ns += fc_dt;
                    batch.cb_build_ns += fc_dt;
                }
            }
            if (!batch.cpu_reads.empty())
                tls_prerecorded_main.cpu_reads_tail_cb =
                    record_cpu_reads_tail_locked(vk_q, vk_serial, batch.cpu_reads, entry);

            // Serialize streamed-image UNDEFINED -> GENERAL claiming and bidirectional timeline waits with
            // StreamedTextureManager detile/copy submits strictly across wait collection + post_and_publish().
            std::unique_lock<std::mutex> streamed_order_lk(streamed_image_order_mutex_, std::defer_lock);
            std::vector<VkSemaphoreSubmitInfo> streamed_init_waits;
            VkCommandBuffer folded_streamed_init_cb = VK_NULL_HANDLE;
            if (__builtin_expect(!batch.streamed_images.empty() ||
                                     (!standalone_fixup && !batch.fixup.streamed_init_candidates.empty()),
                                 0)) {
                streamed_order_lk.lock();
                VkSemaphore detile_sem = streamed_textures_ ? streamed_textures_->detile_timeline() : VK_NULL_HANDLE;
                if (!standalone_fixup && !batch.fixup.streamed_init_candidates.empty()) {
                    VkPipelineStageFlags2 img_stages = 0;
                    VkAccessFlags2 img_write = 0, img_rw = 0;
                    fixup_image_barrier_masks(img_stages, img_write, img_rw);
                    std::vector<VkImageMemoryBarrier2> streamed_barriers;
                    streamed_barriers.reserve(batch.fixup.streamed_init_candidates.size());
                    for (Image* img : batch.fixup.streamed_init_candidates) {
                        if (!img->initialized.load(std::memory_order_acquire)) {
                            streamed_barriers.push_back(layout_barrier(
                                img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                VK_PIPELINE_STAGE_2_NONE, 0, img_stages, img_rw));
                            img->initialized.store(true, std::memory_order_release);
                            if (folded_has_fixup_work)
                                img->streamed_guest_serial[0] = std::max(img->streamed_guest_serial[0], fix_vk_serial);
                        } else if (folded_has_fixup_work && detile_sem != VK_NULL_HANDLE) {
                            const uint64_t ds = img->streamed_detile_serial.load(std::memory_order_acquire);
                            if (ds > 0)
                                add_semaphore_wait(streamed_init_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                                                         nullptr, detile_sem, ds, img_stages, 0});
                        }
                    }
                    if (!streamed_barriers.empty()) {
                        const uint64_t init_serial = folded_has_fixup_work ? fix_vk_serial : vk_serial;
                        VkCommandBuffer scb = take_fixup_buffer_locked(init_serial, 0);
                        if (!scb)
                            stop_loudly("submit_worker: vkAllocateCommandBuffers failed for streamed init", 0);
                        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        vkBeginCommandBuffer(scb, &bi);
                        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        dep.imageMemoryBarrierCount = uint32_t(streamed_barriers.size());
                        dep.pImageMemoryBarriers = streamed_barriers.data();
                        vkCmdPipelineBarrier2(scb, &dep);
                        vkEndCommandBuffer(scb);
                        batch.fixup.init_barriers.insert(batch.fixup.init_barriers.end(), streamed_barriers.begin(),
                                                         streamed_barriers.end());
                        if (folded_has_fixup_work)
                            folded_streamed_init_cb = scb;
                        else
                            tls_prerecorded_main.streamed_init_cb = scb;
                    }
                }
                const VkPipelineStageFlags2 streamed_wait_stage =
                    config_.diag.conservative_barriers
                        ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                        : ((home_compute ? 0ull : VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
                for (const auto& [img, is_write] : batch.streamed_images) {
                    if (detile_sem != VK_NULL_HANDLE) {
                        uint64_t ds = img->streamed_detile_serial.load(std::memory_order_acquire);
                        if (is_write)
                            ds = std::max(ds, img->streamed_detile_read_serial.load(std::memory_order_acquire));
                        if (ds > 0)
                            add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                                                 detile_sem, ds, streamed_wait_stage, 0});
                    }
                    img->streamed_guest_serial[vk_q] = std::max(img->streamed_guest_serial[vk_q], vk_serial);
                }
            }

            if (folded_pre_submit) {
                FixupPlan& fixup = batch.fixup;
                Retire& fix_retire = batch.folded_fixup.retire;
                fix_retire.vk_serial = fix_vk_serial;

                const bool pre_home_compute = home_compute;
                std::vector<VkCommandBufferSubmitInfo> fix_cbs;
                GpuTimeline::Batch fb = gpu_timeline_.begin(2, vk_q, item.ticket, item.enqueue_tsc);
                const uint32_t fix_frame =
                    batch.seg_frames.empty() ? uint32_t(item.enqueue_frame) : batch.seg_frames[0];
                const bool any_fix_cb = (folded_streamed_init_cb != VK_NULL_HANDLE ||
                                         pre_folded_fix_cb != VK_NULL_HANDLE || pre_leading_hcb != VK_NULL_HANDLE);
                if (any_fix_cb) {
                    if (const uint32_t s = fb.stamp(GpuRun::Fixup, fix_frame, vk_q); s != UINT32_MAX)
                        if (VkCommandBuffer cb = fb.cb(s, pre_home_compute))
                            fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0});
                    if (folded_streamed_init_cb != VK_NULL_HANDLE) {
                        fix_cbs.push_back(
                            {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, folded_streamed_init_cb, 0});
                        ++batch.folded_fixup.non_bracket_cbs;
                    }
                    if (pre_folded_fix_cb != VK_NULL_HANDLE) {
                        fix_cbs.push_back(
                            {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, pre_folded_fix_cb, 0});
                        ++batch.folded_fixup.non_bracket_cbs;
                    }
                    if (pre_leading_hcb != VK_NULL_HANDLE) {
                        fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, pre_leading_hcb, 0});
                        ++batch.folded_fixup.non_bracket_cbs;
                    }
                    if (const uint32_t s = fb.stamp(GpuRun::None, 0, 0); s != UINT32_MAX)
                        if (VkCommandBuffer cb = fb.cb(s, pre_home_compute))
                            fix_cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0});
                }
                fix_retire.cb_count = uint32_t(fix_cbs.size());

                VkSemaphoreSubmitInfo fix_sig{
                    VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[vk_q], fix_vk_serial,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
                std::vector<VkSemaphoreSubmitInfo> fix_waits;
                fix_waits.reserve(kMaxQueues + 1);
                const VkPipelineStageFlags2 pre_peer_stage =
                    config_.diag.conservative_barriers
                        ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                        : batch_consumer_wait_stages(pre_home_compute, caps_.native_rt, caps_.native_rt_maintenance1);
                if (batch.mem_sync.timeline != VK_NULL_HANDLE) {
                    const VkPipelineStageFlags2 mem_st =
                        folded_has_fixup_work ? fixup_mem_wait_stages(!fixup.stale.empty(), fixup.init_barriers,
                                                                      !fixup.init_depth_clears.empty())
                                              : pre_peer_stage;
                    try_add_mem_timeline_wait_locked(vk_q, fix_waits, batch.mem_sync.timeline, batch.mem_sync.value,
                                                     mem_st, batch.folded_fixup.pending_mem_wait);
                }
                if (folded_has_fixup_work) {
                    append_fixup_async_reader_waits_locked(fixup, fix_waits);
                    for (const auto& sw : streamed_init_waits)
                        add_semaphore_wait(fix_waits, sw);
                }
                if (has_leading_handoff) {
                    std::vector<const Image*> lead_imgs;
                    lead_imgs.reserve(batch.folded_fixup.inline_handoff_count);
                    for (size_t hi = 0;
                         hi < batch.folded_fixup.inline_handoff_count && hi < batch.inline_handoffs.size(); ++hi) {
                        lead_imgs.push_back(batch.inline_handoffs[hi].img);
                    }
                    for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
                        if (qi == vk_q)
                            continue;
                        const uint64_t qs = q_submitted_[qi].load(std::memory_order_acquire);
                        if (qs == 0)
                            continue;
                        const uint64_t need_s = compute_handoff_peer_wait_serial_locked(
                            vk_q, qi, frontiers_.last_waited_peer[vk_q][qi], lead_imgs.data(), lead_imgs.size());
                        if (need_s == 0) {
                            ++batch.inline_handoff_peer_waits_elided;
                            continue;
                        }
                        add_semaphore_wait(fix_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[qi],
                                                       need_s, pre_peer_stage, 0});
                        ++batch.inline_handoff_peer_waits;
                    }
                }
                for (const auto& w : fix_waits) {
                    if (!stage_mask_covers_queue(w.stageMask, pre_home_compute, caps_.native_rt,
                                                 caps_.native_rt_maintenance1))
                        continue;
                    for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
                        if (qi != vk_q && w.semaphore == timelines_[qi] && w.value > batch.folded_fixup.waited_peer[qi])
                            batch.folded_fixup.waited_peer[qi] = w.value;
                    }
                }
                if (__builtin_expect(waitdiag::enabled(), 0) && profile_.armed.load(std::memory_order_relaxed))
                    waitdiag_write_line(fix_vk_serial, vk_q, 0, fixup_diag_label(fixup).c_str(), fix_waits, &batch.mem_sync.timeline, "",
                                        nullptr); // DIAGNOSTIC (perf-frametime)
                const uint32_t fix_wait_count = uint32_t(fix_waits.size());
                if (__builtin_expect(RuntimeInvariants::enabled() && fix_wait_count > 0, 0))
                    RuntimeInvariants::instance().on_queue_waits(vk_q, fix_waits.data(), fix_wait_count, timelines_,
                                                                 vk_queue_count_);
                for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
                    if (qi != vk_q && batch.folded_fixup.waited_peer[qi] > frontiers_.last_waited_peer[vk_q][qi])
                        frontiers_.last_waited_peer[vk_q][qi] = batch.folded_fixup.waited_peer[qi];
                }
                fix_retire.wait_count = std::min<uint32_t>(fix_wait_count, 8);
                for (uint32_t wi = 0; wi < fix_retire.wait_count; ++wi)
                    fix_retire.waits[wi] = {fix_waits[wi].semaphore, fix_waits[wi].value};
                batch.folded_fixup.job = memory::Submitter::SubmitJob{
                    queues_[vk_q],
                    std::move(fix_waits),
                    std::move(fix_cbs),
                    {fix_sig},
                    [this, vk_q, fix_vk_serial](VkResult res) {
                        if (res == VK_SUCCESS) {
                            note_vk_submitted(vk_q, fix_vk_serial);
                        } else {
                            invalidate_mem_wait_trackers();
                            if (res == VK_ERROR_DEVICE_LOST)
                                stop_device_lost("vkQueueSubmit2.fixup", vk_q, fix_vk_serial);
                            else
                                stop_loudly("ExecuteCommandLists: fixup vkQueueSubmit2 failed on the submission thread",
                                            0);
                        }
                    },
                    memory::Submitter::Site::Fixup,
                    fb.post_tsc(),
                    item.ticket};
                fix_retire.brackets = fb.finish();
            }

            VkCommandBuffer fix_cb = pre_inline_fix_cb;
            if (inline_fixup) {
                if (batch.fixup.has_image_work())
                    advance_atomic_max(frontiers_.last_global_fixup_q0, vk_serial);
                if (batch.fixup.has_arena_writes || batch.fixup.has_buffer_nulls)
                    advance_atomic_max(frontiers_.last_arena_fixup_q0, vk_serial);
                append_fixup_async_reader_waits_locked(batch.fixup, batch.sem_waits);
            }
            entry.had_fixup = (fix_cb != VK_NULL_HANDLE || tls_prerecorded_main.streamed_init_cb != VK_NULL_HANDLE);

            std::vector<BufferRun> away;
            uint64_t fixup_xq_wait = 0, rt_reader_wait_count = 0;
            uint64_t rt_consumer_waits_elided = 0, tlas_pub_waits_elided = 0;
            const uint64_t cb0 = __builtin_expect(track_stutter, 0) ? now_monotonic_ns() : 0;
            assemble_batch_commands_and_waits_locked(batch, fix_cb, vk_serial, entry, away, track_stutter,
                                                     fixup_xq_wait, rt_reader_wait_count, rt_consumer_waits_elided,
                                                     tlas_pub_waits_elided);
            if (__builtin_expect(track_stutter, 0))
                batch.cb_build_ns += now_monotonic_ns() - cb0;
            submit_admitted_batch_and_retire(batch, commit, entry, std::move(away), track_stutter, fixup_xq_wait,
                                             rt_reader_wait_count, rt_consumer_waits_elided, tlas_pub_waits_elided,
                                             streamed_order_lk.owns_lock() ? &streamed_order_lk : nullptr);
        }
        TL_FLOW_OUT(submit, "submission", item.ticket);

        if (batch.item_finished) {
            if (__builtin_expect(checking_mode() && item.lane != 0, 0))
                note_peer_execute_finished(item.submit_seq);
            return true;
        }

        // Advance item past what was just submitted.
        item.rec_idx = batch.next_rec;
        item.seg_idx = batch.next_seg;
        if (!item.coalesced_bounds.empty() && next_bound_idx > item.coalesced_bound_idx) {
            item.coalesced_bound_idx = next_bound_idx;
            if (item.coalesced_bound_idx < item.coalesced_bounds.size()) {
                item.ticket = item.coalesced_bounds[item.coalesced_bound_idx].ticket;
                if (!item.pending_writer_mask)
                    item.submit_seq = item.coalesced_bounds[item.coalesced_bound_idx].submit_seq;
            }
        }
        item.has_extra_wait = false;
        item.has_gate_wait = false;

        if (__builtin_expect(batch.p3_split && p3_.has_stash, 0)) {
            // gate 79: the deferred-join DLSS batch went out; the item's rest is held behind the join (p3_tick)
            item.p3_dlss_rest = true;
            if (allow_park) {
                register_parked_pending_writer(item);
                if (lane_park_.parked[item.lane].empty())
                    lane_park_.parked_since_ns[item.lane] = now_monotonic_ns();
                lane_park_.parked[item.lane].push_front(std::move(item));
                submit_q_.parked_lanes.fetch_or(1u << 0, std::memory_order_acq_rel);
            }
            return false;
        }
        if (batch.blocked_mid) {
            if (allow_park) {
                park_lane_item(item, batch.blocked_cell, batch.blocked_datum);
            } else {
                lane_park_.park_cell[item.lane] = batch.blocked_cell;
                lane_park_.park_datum[item.lane] = batch.blocked_datum;
            }
            return false;
        }
        if (allow_park && batch.split_after_signal && submit_q_.parked_lanes.load(std::memory_order_acquire) > 0)
            try_unpark_lanes();
    }
}


// gate 79 (GFX_P3_HOLE): Full Phase 3, batch side (see P3Hole in vk_backend.h)
VkCommandBuffer VkDeviceContext::p3_take_cb() {
    uint64_t done = 0;
    if (vkGetSemaphoreCounterValue(device_, timelines_[0], &done) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    for (size_t i = 0; i < p3_.ring.size(); ++i) {
        auto& r = p3_.ring[i];
        if (r.tag != UINT64_MAX && r.tag <= done) {
            if (r.kind && p3_.qpool) { // its last use's GPU time (complete: its serial is done)
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(device_, p3_.qpool, uint32_t(i * 2), 2, sizeof ts, ts, sizeof ts[0],
                                          VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                    ts[1] >= ts[0]) {
                    p3_.copy_ns[r.kind] += uint64_t(double(ts[1] - ts[0]) * timestamp_period_ns());
                    ++p3_.copy_n[r.kind];
                }
            }
            r.kind = 0;
            vkResetCommandBuffer(r.cb, 0);
            r.tag = UINT64_MAX;
            return r.cb;
        }
    }
    if (p3_.ring.size() >= 64)
        return VK_NULL_HANDLE;
    if (p3_.pool == VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ci.queueFamilyIndex = family_;
        if (vkCreateCommandPool(device_, &ci, nullptr, &p3_.pool) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 128;
        if (vkCreateQueryPool(device_, &qi, nullptr, &p3_.qpool) != VK_SUCCESS)
            p3_.qpool = VK_NULL_HANDLE;
    }
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = p3_.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &ai, &cb) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    p3_.ring.push_back({cb, UINT64_MAX});
    return cb;
}

void VkDeviceContext::p3_ts(VkCommandBuffer cb, uint8_t kind, bool end) {
    if (!p3_.qpool)
        return;
    for (size_t i = 0; i < p3_.ring.size(); ++i) {
        if (p3_.ring[i].cb != cb)
            continue;
        if (!end) {
            p3_.ring[i].kind = kind;
            vkCmdResetQueryPool(cb, p3_.qpool, uint32_t(i * 2), 2);
        }
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, p3_.qpool, uint32_t(i * 2 + (end ? 1 : 0)));
        return;
    }
}

void VkDeviceContext::p3_tag_cb(VkCommandBuffer cb, uint64_t serial) {
    for (auto& r : p3_.ring)
        if (r.cb == cb) {
            r.tag = serial;
            return;
        }
}

void VkDeviceContext::p3_full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

namespace {
void p3_copy_image(VkCommandBuffer cb, VkImage src, VkImage dst, VkImageAspectFlags aspects, uint32_t w, uint32_t h) {
    VkImageCopy r{};
    r.srcSubresource = {aspects, 0, 0, 1};
    r.dstSubresource = {aspects, 0, 0, 1};
    r.extent = {w, h, 1};
    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
}
} // namespace

bool VkDeviceContext::p3_prepare_snapshot_locked(const Image* depth, VkCommandBuffer& copy_in) {
    copy_in = VK_NULL_HANDLE;
    constexpr VkImageUsageFlags kXfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!depth || depth->image == VK_NULL_HANDLE || depth->mips != 1 || depth->layers != 1 || depth->samples != 1 ||
        (depth->usage & kXfer) != kXfer || !(depth->aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        ++p3_.n_snap_refused;
        return false;
    }
    if (p3_.sem == VK_NULL_HANDLE) {
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
        if (vkCreateSemaphore(device_, &ci, nullptr, &p3_.sem) != VK_SUCCESS) {
            ++p3_.n_snap_refused;
            return false;
        }
    }
    const auto old_snap = p3_.snap, old_n1 = p3_.n1;
    if (!ensure_fg_image_ref(p3_.snap, depth->width, depth->height, depth->format,
                             kXfer | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, depth->aspects, false) ||
        !ensure_fg_image_ref(p3_.n1, depth->width, depth->height, depth->format, kXfer, VK_IMAGE_ASPECT_DEPTH_BIT,
                             depth->aspects, false)) {
        ++p3_.n_snap_refused;
        return false;
    }
    VkCommandBuffer cb = p3_take_cb();
    if (!cb) {
        ++p3_.n_snap_refused;
        return false;
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier2 init[2]{};
    uint32_t n_init = 0;
    for (const auto& [img, old] : {std::pair{p3_.snap, old_snap}, std::pair{p3_.n1, old_n1}}) {
        if (img == old)
            continue; // already in GENERAL
        VkImageMemoryBarrier2& b = init[n_init++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img->image;
        b.subresourceRange = {depth->aspects, 0, 1, 0, 1};
    }
    if (n_init) {
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = n_init;
        di.pImageMemoryBarriers = init;
        vkCmdPipelineBarrier2(cb, &di);
    }
    p3_full_barrier(cb);
    p3_ts(cb, 1, false);
    p3_copy_image(cb, depth->image, p3_.snap->image, depth->aspects, depth->width, depth->height);
    p3_full_barrier(cb);
    p3_ts(cb, 1, true);
    vkEndCommandBuffer(cb);
    p3_.depth = depth->image;
    p3_.depth_fmt = depth->format;
    p3_.depth_aspects = depth->aspects;
    p3_.depth_w = depth->width;
    p3_.depth_h = depth->height;
    g_p3_depth_image.store(reinterpret_cast<uint64_t>(depth->image), std::memory_order_relaxed);
    copy_in = cb;
    return true;
}

// An empty queue-0 submission that waits for the deferred DLSS fork: the DLSS batch's retire and its DLSS buffers
// take this submission's serial, and everything after it on queue 0 runs after the evaluate. `restore_cb` (optional)
// rides in it: frame N's depth back from the snapshot (and frame N+1's saved) for the tail.
void VkDeviceContext::p3_join_now(VkCommandBuffer restore_cb) {
    if (!p3_.has_stash)
        return;
    QueueCommit commit(*this, 0, nullptr);
    const uint64_t serial = commit.vk_serial();
    {
        const uint64_t mask[4]{};
        record_peer_batch_meta_locked(0, serial, mask, /*has_unknown_pass=*/true,
                                      /*may_read_images=*/restore_cb != VK_NULL_HANDLE, /*may_access_buffers=*/false);
    }
    for (VkCommandBuffer c : p3_.stash_cbs)
        stamp_fixup_buffer_serial(submit_bufs_, {c, true}, 0, serial);
    p3_.stash_cbs.clear();
    if (restore_cb)
        p3_tag_cb(restore_cb, serial);
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[0], serial,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    std::vector<VkSemaphoreSubmitInfo> waits{{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, p3_.sem,
                                              p3_.join_value, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0}};
    std::vector<VkCommandBufferSubmitInfo> cbs;
    if (restore_cb)
        cbs.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, restore_cb, 0});
    Retire r = std::move(p3_.stash);
    p3_.stash = Retire{};
    r.wait_count = 1;
    r.waits[0] = {p3_.sem, p3_.join_value};
    r.callbacks.push_back([s = p3_.snap, n = p3_.n1] {});
    p3_.has_stash = false;
    p3_.join_value = 0;
    memory::Submitter::SubmitJob job{queues_[0], std::move(waits), std::move(cbs), {sig}, {},
                                     memory::Submitter::Site::Fixup};
    job.on_done = [this, sig](VkResult res) {
        if (res == VK_SUCCESS) {
            note_vk_submitted(0, sig.value);
        } else if (res == VK_ERROR_DEVICE_LOST) {
            stop_device_lost("vkQueueSubmit2.p3_join", 0, sig.value);
        } else {
            stop_loudly("P3: the DLSS join vkQueueSubmit2 failed on the submission thread", 0);
        }
    };
    commit.post_and_publish([&] { submitter_.post_submit(std::move(job)); });
    commit.finish_and_unlock(std::move(r));
}

} // namespace host::gfx
