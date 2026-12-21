#include "diag/diag.h"
#include "diag/game_phases.h"
#include "gfx/ab_toggle.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/hitch_report.h"
#include "gfx/pipeline_capture.h"

#include "gfx/root_args.h"
#include "gfx/topology.h"
#include <fcntl.h>
#include <functional>

#include <sys/stat.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/desc/hw_descriptors.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/desc/root_signature.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/xg_layout.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"

#include "gfx/d3d12_xs_objects.h"

namespace host::gfx {

namespace xs_detail {

// ---------------------------------------------------------------- queue
// Slot 16 (0x142482608): Signal(fence, value): published when the work submitted before it on this queue completes.
GFX_MS_ABI int32_t queue_signal(XsCommandQueue* self, XsFence* fence, uint64_t value) {
    if (!fence)
        return kE_POINTER;
    const uint64_t ff = self->frame_fence.exchange(0, std::memory_order_acquire);
    const uint64_t pseq = ff ? self->frame_fence_submit_seq.exchange(0, std::memory_order_relaxed) : 0;
    ctx_of(self->dev).signal_fence(fence->state, value, self->lane, ff, pseq);
    return kS_OK;
}
GFX_MS_ABI int32_t queue_timestamp_frequency(XsCommandQueue* self, uint64_t* out) {
    if (!out)
        return kE_POINTER;
    *out = ctx_of(self->dev).timestamp_frequency_hz();
    return kS_OK;
}
GFX_MS_ABI int32_t queue_suspend(XsCommandQueue* self, uint32_t) {
    self->suspended = true;
    ctx_of(self->dev).wait_idle();
    return kS_OK;
}
GFX_MS_ABI int32_t queue_resume(XsCommandQueue* self) {
    self->suspended = false;
    return kS_OK;
}

// Slot 31 (0x140f2cc7f, copy queue): the arena's GPU-only page mapping (q36 op 2, and its unmaps). Arguments read
// at the call: RDX = record count, R8 = records, R9 = the page pool's base (mem_page_pool_va), [rsp+0x20] a dword
// (0x1471bfaca), [rsp+0x28] 0. A record (0x18 bytes, 0x140f2c7d7..0x140f2c7ed) is {alias VA, dword range count,
// pad, ranges}; a range (12 bytes, 0x140f2c828..0x140f2c833) is {dword kind, dword pool page index, dword pages}:
// kind 1 maps consecutive pool pages, kind 2 (0x140f2c8ca: a qword 2, index 0) unmaps.
struct TileRecord {
    uint64_t alias_va;
    uint32_t ranges;
    uint32_t pad;
    const uint32_t* range_words;
};
static_assert(sizeof(TileRecord) == 0x18);
GFX_MS_ABI void queue_map_tiles_31(XsCommandQueue* self, uint32_t count, const TileRecord* records, uint64_t pool_va,
                                   uint32_t, uint32_t) {
    VkDeviceContext& ctx = ctx_of(self->dev);
    std::vector<memory::GpuMemory::UnmapRange> pending_unmaps;
    std::vector<uint64_t> pending_vas;
    std::vector<uint32_t> pending_pages;
    auto flush_pending_unmaps = [&] {
        if (pending_unmaps.empty())
            return;
        // Retire all stale slot-70 entries synchronously under `submit_queue_mutex_ -> slot70_mutex` and enqueue the
        // MapTiles unmap ops in the same critical section so `submit_epoch` and FIFO order are strictly atomic.
        ctx.enqueue_gpu_pages_unmapped_batch(
            pending_vas, pending_pages, [&](uint64_t submit_epoch, std::vector<uint64_t>& out_seqs) {
                out_seqs.resize(pending_unmaps.size());
                evict_address_textures_in_ranges_batch(self->dev, pending_unmaps.data(), pending_unmaps.size(),
                                                       /*defer_release=*/false, nullptr, out_seqs.data(), submit_epoch);
            });
        pending_unmaps.clear();
        pending_vas.clear();
        pending_pages.clear();
    };
    for (uint32_t r = 0; r < count; ++r) {
        uint64_t va = records[r].alias_va;
        for (uint32_t k = 0; k < records[r].ranges; ++k) {
            const uint32_t* w = records[r].range_words + 3 * k;
            const uint32_t kind = w[0], index = w[1], pages = w[2];
            if (kind == 1) {
                flush_pending_unmaps();
                // Resolve backing frames BEFORE entering `submit_queue_mutex_ -> slot70_mutex` so epoch inspection,
                // remap-token tagging, and FIFO enqueue happen in one atomic critical section (no intervening Execute
                // can land in the submit FIFO between the epoch check and the remap op).
                std::vector<uint64_t> frames(pages);
                for (uint32_t p = 0; p < pages; ++p) {
                    frames[p] = host::mem::frame_at(pool_va + (uint64_t(index) + p) * host::mem::kPageSize);
                    if (!frames[p])
                        stopf(CALLER, "copy-queue page map: pool page %u has no frame", index + p);
                }
                const uint64_t map_bytes = uint64_t(pages) * host::mem::kPageSize;
                ctx.enqueue_gpu_pages_mapped_atomic(va, std::move(frames), pages, [&](uint64_t cur_epoch) -> uint64_t {
                    uint64_t remap_token = 0;
                    if (map_bytes &&
                        __builtin_expect(self->dev->slot70_pending_unmap_count.load(std::memory_order_relaxed) != 0,
                                         0)) {
                        const uint64_t map_end = (va <= UINT64_MAX - map_bytes) ? (va + map_bytes) : UINT64_MAX;
                        std::lock_guard<std::mutex> lock(self->dev->slot70_mutex);
                        self->dev->slot70_pending_intervals.query_overlap(va, map_end, [&](uint64_t seq) {
                            auto pit = self->dev->slot70_pending_by_seq.find(seq);
                            if (pit == self->dev->slot70_pending_by_seq.end())
                                return;
                            auto& p = pit->second;
                            // Pair remap revalidation strictly within the same submit epoch (all serialized under
                            // submit_queue_mutex_) and only for unmaps not yet touched by an intervening Slot-70 lookup
                            // (`!p.touched`), so back-to-back Slot-31 unmap+remap calls with no intervening
                            // Execute/Signal/Present/FlushMemory/Slot-70 lookup pair cleanly under worker lag.
                            if (p.submit_epoch != cur_epoch || p.touched || p.va >= p.end)
                                return;
                            if (!remap_token)
                                remap_token = XsDevice::kSlot70RemapTokenBit | (self->dev->slot70_remap_token_next++);
                            p.remap_token = remap_token;
                            self->dev->slot70_pending_by_remap[remap_token].push_back(seq);
                        });
                    }
                    return remap_token;
                });
            } else if (kind == 2) {
                const uint64_t bytes = uint64_t(pages) * host::mem::kPageSize;
                pending_unmaps.push_back({va, bytes, 0});
                pending_vas.push_back(va);
                pending_pages.push_back(pages);
            } else {
                flush_pending_unmaps();
                stopf(CALLER, "copy-queue page map: range kind %u (1 map and 2 unmap are read)", kind);
            }
            va += uint64_t(pages) * host::mem::kPageSize;
        }
    }
    flush_pending_unmaps();
}

// Slot 32 (0x1424824c1): PresentX(plane count, planes, params)
GFX_MS_ABI int32_t queue_present_x(XsCommandQueue* self, uint32_t count, const D3D12XboxPresentPlaneParams* planes,
                                   const D3D12XboxPresentParams*) {
    const GuestThread::CallScope in_call("Queue#32 PresentX");
    const uint64_t entry_tsc = diag::tl::now(); // the game frame phases' PresentX start (diag/game_phases.h)
    VkDeviceContext& ctx = ctx_of(self->dev);
    const bool track = __builtin_expect(ctx.stutter_log_active(), 0);
    const uint64_t t0 = track ? xs_mono_ns() : 0;
    const uint64_t caller_rip = track ? CALLER : 0;
    const uint64_t ticket = track ? ctx.submitted_serial() : 0;
    if (count == 0 || !planes) { // PresentX(0, 0, 0) before the display buffers are freed (0x14248d847)
        ctx.wait_idle();
        if (__builtin_expect(track, 0)) {
            const uint64_t total_ns = xs_mono_ns() - t0;
            if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
                char detail[224];
                std::snprintf(detail, sizeof detail,
                              "tid=%llu ticket=%llu rip=0x%llx count=0 ensure=0 present=%llu post=0 hr=0x0",
                              static_cast<unsigned long long>(xs_tid()), static_cast<unsigned long long>(ticket),
                              static_cast<unsigned long long>(caller_rip),
                              static_cast<unsigned long long>(total_ns / 1000));
                ctx.log_stutter_event("PRESENT_X", total_ns, detail);
            }
        }
        return kS_OK;
    }
    // One plane, or two: the picture and the interface, which the title draws into a 3840x2160 buffer of its own
    // where its video settings ask for that (preset_overrides.h interface_plane_wanted). The picture is the first,
    // except under HDR, where the title gives the interface first (sRGB) and the picture second (HDR10).
    if (count > 2)
        stopf(CALLER, "PresentX with %u planes (one or two are read)", count);
    const uint64_t caller = CALLER;
    auto plane_image = [&](const D3D12XboxPresentPlaneParams& p) {
        if (p.resource_count != 1 || !p.pp_resources || !p.pp_resources[0])
            stopf(caller, "PresentX plane with %u resources", p.resource_count);
        XsResource* r = as_resource(p.pp_resources[0]);
        Image* img = r && r->kind == ResourceKind::Texture ? ensure_placed_image(r, caller) : nullptr;
        if (!img)
            stopf(caller, "PresentX of a buffer");
        if (__builtin_expect(placed_census_enabled(), 0))
            ctx.placed_census().on_exposure(*img, kCensusExpResCopyRead, 0u, 0u);
        return img;
    };
    const uint32_t base = present_picture_plane(count, planes);
    const auto& p = planes[base];
    Image* img = plane_image(p);
    PresentRequest req;
    req.source = img;
    req.color_space = p.color_space;
    req.src_rect = p.src_rect ? *p.src_rect : D3D12Rect{0, 0, int32_t(img->width), int32_t(img->height)};
    if (p.dst_rect)
        std::memcpy(req.dst_rect, p.dst_rect, sizeof req.dst_rect);
    if (count == 2) {
        const auto& ip = planes[1u - base];
        Image* ui = plane_image(ip);
        req.interface_plane = ui;
        req.interface_color_space = ip.color_space;
        req.interface_src_rect =
            ip.src_rect ? *ip.src_rect : D3D12Rect{0, 0, int32_t(ui->width), int32_t(ui->height)};
        if (ip.dst_rect)
            std::memcpy(req.interface_dst_rect, ip.dst_rect, sizeof req.interface_dst_rect);
    }
    const uint64_t t_pres0 = track ? xs_mono_ns() : 0;
    const uint64_t ensure_ns = track ? (t_pres0 - t0) : 0;
    FramePacingPolicy* pacing = self->dev->pacing;
    const uint64_t token = p.token;
    const diag::phases::PresentMark phase_mark = diag::phases::capture_present();
    auto authorized_ns = std::make_shared<std::atomic<uint64_t>>(0);
    // Paced at the acceptance point on gfx_present (after acquire, before submission); only a frame the presentation
    // engine took counts as presented. PresentX hands off to the queue owner and returns immediately so the game's
    // submit thread can Signal the frame fence and enqueue the next frame without waiting on WSI or the GPU.
    uint64_t present_frame = 0;
    uint64_t present_submit_seq = 0;
    const int32_t hr = ctx.enqueue_present(
        req,
        [pacing, &ctx, token, authorized_ns] {
            // Cap pacing happens at simulation origin (phase 0x0b via vkLatencySleepNV or host clock, or blocking
            // WaitFrameEventX(0)), so gfx_present does not sleep for the cap during steady-state gameplay. If a frame
            // arrives without a recorded sim-origin pace (startup/menus/tests), authorize() falls back cleanly so the
            // cap is still honoured.
            const FramePacingPolicy::PresentPlan paced =
                pacing->authorize(token, /*skip_sleep=*/false,
                                  /*expect_sim_origin_pace=*/ctx.low_latency().active() || pacing->sim_origin_active());
            const uint64_t paced_us = diag::now_us();
            authorized_ns->store(paced.at_ns, std::memory_order_release);
            if (paced.hitch)
                report_hitch(paced.seq, paced.gap_ns, paced.cadence_ns, paced_us);
            return VkDeviceContext::PresentSchedule{paced.seq, paced.target.not_before_ns};
        },
        [pacing, &ctx, token, authorized_ns](int32_t done_hr, bool shown, uint64_t present_q0_serial) {
            ctx.low_latency().poll_deferred_enable(diag::now_us()); // DIAGNOSTIC (perf-frametime)
            const bool present_ok = (done_hr == kS_OK && shown);
            const bool coalesced_drop = (done_hr == kS_OK && !shown);
            const uint64_t auth_ns = authorized_ns->load(std::memory_order_acquire);
            pacing->present_done(token, present_ok, (present_ok || coalesced_drop) ? present_q0_serial : 0, auth_ns,
                                 coalesced_drop);
            PacingWindow window;
            if (pacing->take_window(5'000'000'000ull,
                                    &window)) { // where the frames' time went, every 5 s (frame_pacing.h)
                if (ctx.low_latency().enabled()) {
                    const LowLatencyTimingSummary ll = ctx.low_latency().latest_timing();
                    if (ll.valid) {
                        logf("[frames] %s | reflex(id=%llu sim_to_gpu=%.2fms in_to_gpu=%.2fms)\n",
                             describe(window).c_str(), static_cast<unsigned long long>(ll.present_id),
                             double(ll.sim_to_gpu_end_us) * 1e-3, double(ll.input_to_gpu_end_us) * 1e-3);
                    } else {
                        logf("[frames] %s\n", describe(window).c_str());
                    }
                } else {
                    logf("[frames] %s\n", describe(window).c_str());
                }
                // DIAGNOSTIC (perf-frametime): GFX_DIAG_PERIODIC=1 prints cumulative wait and RT counters every window.
                static const bool diag_periodic = [] {
                    const char* v = std::getenv("GFX_DIAG_PERIODIC");
                    return v && v[0] == '1';
                }();
                if (diag_periodic) {
                    const SubmitStats st = ctx.stats();
                    const auto u = [](uint64_t x) { return static_cast<unsigned long long>(x); };
                    logf("[gfx] waitdiag: frame=%llu slot74_waits=%llu slot74_xq=%llu sync_cell_waits=%llu "
                         "in_batch_sync_cell=%llu frame_flag_waits=%llu sync_cell_signals=%llu marker_splits=%llu "
                         "fixup_xq=%llu fixup_xq_elided=%llu fixup_async_reader=%llu fixup_async_elided=%llu "
                         "rt_reader=%llu rt_consumer_elided=%llu tlas_pub_elided=%llu mem_waits=%llu mem_elided=%llu "
                         "calls(fixup=%llu main=%llu merged=%llu present=%llu) handoff_splits=%llu\n",
                         u(ctx.frame_number()), u(st.slot74_waits), u(st.slot74_cross_queue_waits),
                         u(st.sync_cell_waits), u(st.in_batch_sync_cell_waits), u(st.frame_flag_waits),
                         u(st.sync_cell_signals), u(st.marker_splits), u(st.fixup_cross_queue_waits),
                         u(st.fixup_cross_queue_waits_elided), u(st.fixup_async_reader_waits),
                         u(st.fixup_async_waits_elided), u(st.rt_reader_waits), u(st.rt_consumer_waits_elided),
                         u(st.tlas_pub_waits_elided), u(st.mem_waits_total), u(st.mem_waits_elided), u(st.fixup_calls),
                         u(st.main_calls), u(st.merged_calls), u(st.present_calls), u(diag_handoff_splits()));
                    logf("[gfx] %s\n", format_rt_diag().c_str());
                    if (const std::string rts = ctx.format_rt_stats_lockfree(); !rts.empty())
                        logf("[gfx] rtstats: %s\n", rts.c_str());
                }
                static std::atomic<uint64_t> last_logged_enh_buf{0};
                const uint64_t cur_enh_buf = ctx.barrier_census().enhanced_buffer;
                if (cur_enh_buf != 0 &&
                    cur_enh_buf != last_logged_enh_buf.exchange(cur_enh_buf, std::memory_order_relaxed)) {
                    if (const std::string bsum = ctx.format_enhanced_barrier_summary_lockfree(); !bsum.empty())
                        logf("[gfx] %s\n", bsum.c_str());
                }
            }
        },
        &present_frame,
        [token, entry_tsc, phase_mark](uint64_t accepted_frame) {
            if (accepted_frame != 0) // emit the ledger mark only for presents that actually acquired a target
                diag::phases::on_present(accepted_frame, token, entry_tsc, phase_mark);
        },
        &present_submit_seq);
    const uint64_t t_post0 = track ? xs_mono_ns() : 0;
    const uint64_t present_ns = track ? (t_post0 - t_pres0) : 0;
    if (hr == kS_OK && present_frame != 0) { // the next Signal here is this present's frame fence
        self->frame_fence_submit_seq.store(present_submit_seq, std::memory_order_relaxed);
        self->frame_fence.store(present_frame, std::memory_order_release);
    }
    gpl_end_frame(self->dev);
    if (__builtin_expect(track, 0)) {
        const uint64_t t_end = xs_mono_ns();
        const uint64_t post_ns = t_end - t_post0;
        const uint64_t total_ns = t_end - t0;
        if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
            char detail[256];
            std::snprintf(detail, sizeof detail,
                          "tid=%llu ticket=%llu rip=0x%llx count=%u ensure=%llu present=%llu post=%llu hr=0x%x",
                          static_cast<unsigned long long>(xs_tid()), static_cast<unsigned long long>(ticket),
                          static_cast<unsigned long long>(caller_rip), count,
                          static_cast<unsigned long long>(ensure_ns / 1000),
                          static_cast<unsigned long long>(present_ns / 1000),
                          static_cast<unsigned long long>(post_ns / 1000), static_cast<uint32_t>(hr));
            ctx.log_stutter_event("PRESENT_X", total_ns, detail);
        }
    }
    return hr;
}

// Slot 35 (0x1424821dd): ExecuteCommandLists(count, lists, frame token, flags). Void: a failure stops here.
GFX_MS_ABI void queue_execute_lists(XsCommandQueue* self, uint32_t count, XsCommandList* const* lists, uint64_t,
                                    uint32_t) {
    const GuestThread::CallScope in_call("Queue#35 ExecuteCommandLists");
    TL_ZONE_B(submit, "ExecuteCommandLists", submit);
    VkDeviceContext& ctx = ctx_of(self->dev);
    const bool track = __builtin_expect(ctx.stutter_log_active(), 0);
    const uint64_t t_enter = track ? xs_mono_ns() : 0;
    const uint64_t caller_rip = track ? CALLER : 0;
    uint64_t prev_ret = 0, prev_ticket = 0, gap_ns = 0;
    if (__builtin_expect(track, 0)) {
        prev_ret = self->last_execute_return_ns.load(std::memory_order_relaxed);
        prev_ticket = self->last_execute_ticket.load(std::memory_order_relaxed);
        if (prev_ret != 0 && t_enter > prev_ret)
            gap_ns = t_enter - prev_ret;
    }
    Recording* recs[256];
    uint32_t n = 0;
    uint64_t ticket = 0;
    const uint64_t t_enq0 = track ? xs_mono_ns() : 0;
    for (uint32_t i = 0; i < count; ++i) {
        XsCommandList* l = lists[i];
        if (l->open)
            stopf(CALLER, "ExecuteCommandLists of a list that is still open (list %p)", static_cast<void*>(l));
        if (!l->current)
            continue; // closed empty
        if (l->current->per_use_queries) {
            if (l->current->ts_reserved.load(std::memory_order_acquire))
                stopf(CALLER, "a list with GPU timestamps executed again while its previous execution is pending");
            for (uint32_t j = 0; j < n; ++j)
                if (recs[j] == l->current)
                    stopf(CALLER,
                          "a list with GPU timestamps executed more than once in the same ExecuteCommandLists call");
        }
        if (n == 256)
            stopf(CALLER, "ExecuteCommandLists of more than 256 non-empty lists");
        recs[n++] = l->current;
    }
    if (!n)
        return;
#if defined(__x86_64__)
    // Defense-in-depth WC write-combining fence: flush any Range C BAR1 descriptor stores issued on this submitter
    // thread after list_close (e.g. direct writes into pre-closed tables) before vkQueueSubmit2.
    if (memory::range_c_shadow_active())
        _mm_sfence();
#endif
    ctx.sync_barrier_census_into_submit_stats();
    VkResult failure = VK_SUCCESS;
    if (__builtin_expect(self->lane == 0 && n > 1 && p3_hole_enabled(), 0) && mb_p3_on(ctx.frame_number())) {
        // gate 79 (GFX_P3_HOLE): frame N's hoistable tail lists (GFX_P3_HOIST) go first, in their own execution, so
        // they can run ahead of the DLSS evaluate while the rest of the tail is held
        const uint64_t* hm = p3_hoist_mask();
        Recording* hoist[256];
        Recording* rest[256];
        uint32_t nh = 0, nr = 0;
        for (uint32_t i = 0; i < n; ++i) {
            bool any = false, within = true;
            for (const auto& seg : recs[i]->segments) {
                if (seg.has_unknown_pass) {
                    within = false;
                    break;
                }
                for (int w = 0; w < 4; ++w) {
                    within &= (seg.pass_mask[w] & ~hm[w]) == 0;
                    any |= seg.pass_mask[w] != 0;
                }
            }
            if (i > 0 && any && within)
                hoist[nh++] = recs[i];
            else
                rest[nr++] = recs[i];
        }
        if (nh && nr) {
            if (!ctx.execute(hoist, nh, &failure, VK_NULL_HANDLE, nullptr, self->lane, nullptr))
                stopf(CALLER, "ExecuteCommandLists: vkQueueSubmit2 failed (%d); the queue call cannot report it",
                      int(failure));
            std::memcpy(recs, rest, nr * sizeof(Recording*));
            n = nr;
        }
    }
    if (!ctx.execute(recs, n, &failure, VK_NULL_HANDLE, nullptr, self->lane, track ? &ticket : nullptr))
        stopf(CALLER, "ExecuteCommandLists: vkQueueSubmit2 failed (%d); the queue call cannot report it", int(failure));
    const uint64_t t_enq1 = track ? xs_mono_ns() : 0;
    // The execution is enqueued, so a retired image's destruction already waits for it (Image::last_release), and the
    // list's pin has done its work. Held to the next Reset it kept every image retired since alive for as long as the
    // game left the list alone, and the game keeps closed lists that it executes again and again without a Reset
    // (run 101: from sub_142482660, 12 s in): such a list held them for good (run 99: 25,792 retired images, 10.0 GiB,
    // behind a pin 21,000 epochs old). A later execution of the same recording needs no pin either: what a draw
    // samples is named by the table slots as they stand in the game's heap when it runs, as on the console, not by
    // anything resolved at Close.
    bool reap = false;
    for (uint32_t i = 0; i < count; ++i) {
        XsCommandList* l = lists[i];
        if (l->current && l->slot70_pin().exchange(UINT64_MAX, std::memory_order_seq_cst) != UINT64_MAX)
            reap = true;
    }
    const bool did_reap = (reap && self->dev->slot70_retired_count.load(std::memory_order_seq_cst) != 0);
    uint64_t reap_ns = 0;
    if (did_reap) {
        const uint64_t tr0 = track ? xs_mono_ns() : 0;
        reap_retired_address_textures(self->dev);
        if (track)
            reap_ns = xs_mono_ns() - tr0;
    }
    if (__builtin_expect(track, 0)) {
        const uint64_t t_exit = xs_mono_ns();
        self->last_execute_return_ns.store(t_exit, std::memory_order_relaxed);
        self->last_execute_ticket.store(ticket, std::memory_order_relaxed);
        const uint64_t thresh_ns = ctx.stutter_threshold_ns();
        // Production gap threshold is >= 5 ms; if a test lowers stutter_threshold_ns below 2 ms, honor it for gaps too.
        const uint64_t gap_thresh = thresh_ns < 2'000'000ull ? thresh_ns : std::max<uint64_t>(thresh_ns, 5'000'000ull);
        if (__builtin_expect(gap_ns >= gap_thresh && prev_ret != 0, 0)) {
            char detail[288];
            std::snprintf(detail, sizeof detail,
                          "tid=%llu lane=%u prev_ticket=%llu ticket=%llu lists=%u rip=0x%llx prev_ret_ns=%llu "
                          "enter_ns=%llu",
                          static_cast<unsigned long long>(xs_tid()), self->lane,
                          static_cast<unsigned long long>(prev_ticket), static_cast<unsigned long long>(ticket), n,
                          static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(prev_ret),
                          static_cast<unsigned long long>(t_enter));
            ctx.log_stutter_event("EXEC_GAP", gap_ns, detail);
        }
        const uint64_t total_ns = t_exit - t_enter;
        if (__builtin_expect(total_ns >= thresh_ns, 0)) {
            const uint64_t enq_ns = t_enq1 - t_enq0;
            char detail[288];
            std::snprintf(
                detail, sizeof detail,
                "tid=%llu lane=%u ticket=%llu lists=%u count=%u enqueue=%llu reap=%llu did_reap=%u "
                "rip=0x%llx",
                static_cast<unsigned long long>(xs_tid()), self->lane, static_cast<unsigned long long>(ticket), n,
                count, static_cast<unsigned long long>(enq_ns / 1000), static_cast<unsigned long long>(reap_ns / 1000),
                unsigned(did_reap), static_cast<unsigned long long>(caller_rip));
            ctx.log_stutter_event("EXEC", total_ns, detail);
        }
    }
}

const std::array<void*, 48>& queue_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameQueue, 48>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsCommandQueue>);
        t[2] = reinterpret_cast<void*>(&release_delete<XsCommandQueue>);
        t[16] = reinterpret_cast<void*>(&queue_signal);
        t[18] = reinterpret_cast<void*>(&queue_timestamp_frequency);
        t[23] = reinterpret_cast<void*>(&queue_suspend);
        t[24] = reinterpret_cast<void*>(&queue_resume);
        t[31] = reinterpret_cast<void*>(&queue_map_tiles_31);
        t[32] = reinterpret_cast<void*>(&queue_present_x);
        t[35] = reinterpret_cast<void*>(&queue_execute_lists);
        return t;
    }();
    return vt;
}

} // namespace xs_detail

} // namespace host::gfx
