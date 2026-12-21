// GpuMemory device lifecycle (initialize/shutdown), tier summary, and write-guard registration.
// Observer, resolve/resource, query/diagnostic, and subsystem implementations live in sibling .cpp units.

#include "diag/diag.h"
#include "gfx/rtx_compat.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/rebar_prefault.h"
#include "gfx/memory/memory_type_pick.h"
#include "gfx/memory/range_c_shadow.h"

#include <cinttypes>

namespace host::gfx::memory {

// ================================================================ GpuMemory

namespace {
GpuMemory::Impl* g_guard_impl = nullptr; // the instance whose tables the fault handler reads
uint64_t guard_frame_lookup(uint64_t va) {
    GpuMemory::Impl* m = g_guard_impl;
    return m ? m->frame_at_racy(va) : 0;
}
} // namespace

MemoryDiagStats::VramPagesByOwner GpuMemory::Impl::compute_vram_pages_by_owner_locked() const {
    return {};
}

void GpuMemory::set_trace_memory_diag(bool on) {
    StateLockGuard lk(impl_->state_mu);
    impl_->opt.trace_memory_diag = on;
    impl_->trace_memory_diag_atomic.store(on, std::memory_order_release);
    impl_->state_mu.set_enabled(on);
}

void GpuMemory::set_diag_observer(DiagObserver* obs) {
    impl_->diag_observer.store(obs, std::memory_order_release);
}

bool GpuMemory::trace_memory_diag() const {
    return impl_->trace_memory_diag_atomic.load(std::memory_order_acquire);
}

MemoryDiagStats GpuMemory::memory_diag_stats() const {
    const Impl& m = *impl_;
    MemoryDiagStats out{};
    out.trace_enabled = m.trace_memory_diag_atomic.load(std::memory_order_acquire);
    {
        StateLockGuard lk(m.state_mu);
        for (size_t i = 0; i < static_cast<size_t>(RawViewClass::Count); ++i) {
            out.raw_view_by_class[i] = {m.raw_view_by_class[i].bytes, m.raw_view_by_class[i].copies};
            out.raw_view_total_bytes += m.raw_view_by_class[i].bytes;
            out.raw_view_total_copies += m.raw_view_by_class[i].copies;
        }
        for (size_t i = 0; i < static_cast<size_t>(RawViewCaller::Count); ++i)
            out.raw_view_by_caller[i] = {m.raw_view_by_caller[i].bytes, m.raw_view_by_caller[i].copies};
        out.vram_pages = m.compute_vram_pages_by_owner_locked();
    }
    for (size_t i = 0; i < static_cast<size_t>(StateMuHolder::Count); ++i) {
        const auto& s = m.state_mu.stat(static_cast<StateMuHolder>(i));
        const uint64_t acq = s.acquires.load(std::memory_order_relaxed);
        const uint64_t w = s.wait_ns.load(std::memory_order_relaxed);
        const uint64_t h = s.hold_ns.load(std::memory_order_relaxed);
        const uint64_t mx = s.max_hold_ns.load(std::memory_order_relaxed);
        out.state_mu_by_holder[i] = {acq, w, h, mx};
        out.state_mu_total_acquires += acq;
        out.state_mu_total_wait_ns += w;
        out.state_mu_total_hold_ns += h;
    }
    for (size_t i = 0; i < static_cast<size_t>(FlushListenerId::Count); ++i) {
        const auto& fl = m.flush_listener_stats[i];
        out.flush_listeners[i] = {
            fl.calls.load(std::memory_order_relaxed),     fl.cb_ns.load(std::memory_order_relaxed),
            fl.max_cb_ns.load(std::memory_order_relaxed), fl.prep_ns.load(std::memory_order_relaxed),
            fl.items.load(std::memory_order_relaxed),
        };
    }
    return out;
}

std::string GpuMemory::Impl::tier_summary_locked() const {
    char line[1024];
    const ArenaHeap::Stats ahs = arena_heap.stats();
    std::snprintf(line, sizeof(line),
                  "arena_heap blocks=%" PRIu64 " (%.1f MiB) live_chunks=%" PRIu64 " (%.1f MiB, peak=%.1f MiB) "
                  "commits=%" PRIu64 " (%.1f MiB) bvh_skipped=%" PRIu64 " (%.1f MiB)",
                  ahs.blocks, ahs.block_bytes / 1048576.0, ahs.live_chunks, ahs.live_bytes / 1048576.0,
                  ahs.peak_live_bytes / 1048576.0, ahs.commit_calls, ahs.commit_bytes / 1048576.0,
                  ahs.bvh_store_skipped_chunks, ahs.bvh_store_skipped_bytes / 1048576.0);
    std::string summary(line);
    static constexpr const char* names[] = {"other",         "storage_fill",       "video_decode",
                                            "placed_chunks", "explicit_writeback", "cold_fault",
                                            "hot_scan",      "host_write"};
    static_assert(std::size(names) == size_t(UploadSource::Count));
    summary += " upload_bytes";
    for (size_t i = 0; i < std::size(names); ++i)
        summary += " " + std::string(names[i]) + "=" + std::to_string(st.upload_bytes_by_source[i]);
    if (opt.write_guard)
        summary += "\ncommit_contract writes_without_commit=" + std::to_string(st.writes_without_commit);
    static constexpr const char* reason_names[] = {"bind_rebind",  "resource_cover", "raw_view", "detile_seed",
                                                   "watch_repair", "detach",         "producer", "other"};
    static_assert(std::size(reason_names) == size_t(UploadReason::Count));
    summary += "\nupload_by_reason";
    for (size_t r = 0; r < std::size(reason_names); ++r)
        summary += " " + std::string(reason_names[r]) + "=" + std::to_string(st.upload_bytes_by_reason[r]);
    summary += " video_host_only_avoided=" + std::to_string(st.video_host_only_bytes_avoided) +
               " placed_host_only_avoided=" + std::to_string(st.placed_host_only_bytes_avoided);
    summary += "\ndetile_pages host=" + std::to_string(st.detile_host_pages) +
               " mirror=" + std::to_string(st.detile_mirror_pages) + " zero=" + std::to_string(st.detile_zero_pages) +
               " skipped_unselected=" + std::to_string(st.detile_pages_skipped_unselected) +
               " leases_deduped=" + std::to_string(st.detile_host_leases_deduped);
    static constexpr const char* mirror_names[] = {"not_arena",   "cpu_view",   "other_cpu",    "multi_video", "pinned",
                                                   "gpu_written", "pool_inact", "no_chunk_bda", "race"};
    static_assert(std::size(mirror_names) == size_t(Stats::kMirrorReasonCount));
    summary += " mirror_why(";
    for (size_t i = 0; i < std::size(mirror_names); ++i) {
        if (i)
            summary += ' ';
        summary += std::string(mirror_names[i]) + "=" + std::to_string(st.detile_mirror_reasons[i]);
    }
    summary += ")";
    const auto vp = compute_vram_pages_by_owner_locked();
    std::snprintf(line, sizeof(line),
                  "\nvram_pages_by_owner(op0=%llu op2=%llu[overlap: gpu=%llu raw_gpu=%llu view=%llu res=%llu] "
                  "slot2=%llu video_only=%llu idle=%llu)",
                  static_cast<unsigned long long>(vp.op0), static_cast<unsigned long long>(vp.op2),
                  static_cast<unsigned long long>(vp.op2_gpu), static_cast<unsigned long long>(vp.op2_raw_gpu),
                  static_cast<unsigned long long>(vp.op2_view), static_cast<unsigned long long>(vp.op2_res),
                  static_cast<unsigned long long>(vp.slot2), static_cast<unsigned long long>(vp.video_only),
                  static_cast<unsigned long long>(vp.idle));
    summary += line;
    if (st.staged_upload_bytes || st.staged_staging_peak_bytes || st.staged_cap_fallbacks ||
        st.avoided_live_source_waits || st.partitioned_fresh_batches) {
        std::snprintf(line, sizeof(line),
                      " staged_uploads(bytes=%llu copies=%llu peak_alloc=%llu peak_inflight=%llu cap_fallbacks=%llu "
                      "avoided_waits=%llu) fresh_partitions(batches=%llu bytes=%llu)",
                      static_cast<unsigned long long>(st.staged_upload_bytes),
                      static_cast<unsigned long long>(st.staged_upload_copies),
                      static_cast<unsigned long long>(st.staged_staging_peak_bytes),
                      static_cast<unsigned long long>(st.staged_inflight_peak_bytes),
                      static_cast<unsigned long long>(st.staged_cap_fallbacks),
                      static_cast<unsigned long long>(st.avoided_live_source_waits),
                      static_cast<unsigned long long>(st.partitioned_fresh_batches),
                      static_cast<unsigned long long>(st.partitioned_fresh_bytes));
        summary += line;
    }
    if (st.reader_waits || st.reader_waits_all_queues || st.reader_waits_narrowed ||
        st.reader_waits_elided_peer_edges) {
        std::snprintf(
            line, sizeof(line),
            " reader_waits(total=%llu peer_queues=%llu all_queues=%llu narrowed=%llu elided_edges=%llu"
            " causes[rebind=%llu prefix=%llu suffix=%llu mirror=%llu owned=%llu op2=%llu epoch=%llu flags=%llu])",
            static_cast<unsigned long long>(st.reader_waits),
            static_cast<unsigned long long>(st.reader_waits_peer_queues),
            static_cast<unsigned long long>(st.reader_waits_all_queues),
            static_cast<unsigned long long>(st.reader_waits_narrowed),
            static_cast<unsigned long long>(st.reader_waits_elided_peer_edges),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitRebind]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitDirectPrefix]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitDirectSuffix]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitDirectMirror]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitOwned]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitOp2]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitCopiesEpoch]),
            static_cast<unsigned long long>(st.reader_waits_by_cause[Stats::kReaderWaitCopiesFlags]));
        summary += line;
    }
    if (st.reader_waits_by_cause[Stats::kReaderWaitCopiesEpoch] || st.reader_waits_copies_epoch_unexposed_elided ||
        st.reader_waits_copies_epoch_unbound_elided || st.reader_waits_copies_epoch_retired_elided ||
        st.reader_waits_copies_epoch_watermark_narrowed || st.narrow_rebind_quiescent_frames) {
        std::snprintf(
            line, sizeof(line),
            "\ncopies_epoch_detail(q0=%llu peer=%llu elided[unexp=%llu unbound=%llu retired=%llu] "
            "wm_narrow=%llu quiesc_rebind=%llu src[other=%llu fill=%llu vid=%llu placed=%llu cold=%llu hot=%llu "
            "hw=%llu] rsn[rebind=%llu res=%llu raw_view=%llu det=%llu watch=%llu detach=%llu prod=%llu "
            "other=%llu])",
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_q0),
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_peer),
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_unexposed_elided),
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_unbound_elided),
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_retired_elided),
            static_cast<unsigned long long>(st.reader_waits_copies_epoch_watermark_narrowed),
            static_cast<unsigned long long>(st.narrow_rebind_quiescent_frames),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::Other)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::StorageFill)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::VideoDecode)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::PlacedChunks)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::ColdFault)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::HotScan)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_source[static_cast<size_t>(UploadSource::HostWrite)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::BindRebind)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::ResourceCover)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::RawView)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::DetileSeedRestore)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::WatchRepair)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::Detach)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::ProducerDirect)]),
            static_cast<unsigned long long>(
                st.reader_waits_copies_epoch_by_reason[static_cast<size_t>(UploadReason::Other)]));
        summary += line;
    }
    const FrameCommitStatsTotals fc = sum_frame_commit_stats_locked();
    const uint64_t fc_pre_b = fc.prefix_bytes;
    const uint64_t fc_pre_c = fc.prefix_calls;
    const uint64_t fc_suf_b = fc.suffix_bytes;
    const uint64_t fc_suf_c = fc.suffix_calls;
    if (fc_pre_c || fc_suf_c) {
        std::snprintf(line, sizeof(line),
                      "\nframe_arena_commit(prefix_calls=%llu prefix_bytes=%llu suffix_calls=%llu suffix_bytes=%llu)",
                      static_cast<unsigned long long>(fc_pre_c), static_cast<unsigned long long>(fc_pre_b),
                      static_cast<unsigned long long>(fc_suf_c), static_cast<unsigned long long>(fc_suf_b));
        summary += line;
    }
    if (st.staged_cap_fallbacks) {
        summary += "\nstaging_denials(backing_only=" + std::to_string(st.staged_backing_fallbacks) +
                   " cap_or_disabled=" + std::to_string(st.staged_cap_fallbacks - st.staged_backing_fallbacks) + ")";
    }
    if (st.placed_sysmem_count) {
        std::snprintf(line, sizeof(line), "\nplaced wb sysmem %llu MiB in %llu buffers (0 VRAM)",
                      static_cast<unsigned long long>(st.placed_sysmem_bytes >> 20),
                      static_cast<unsigned long long>(st.placed_sysmem_count));
        summary += line;
    }
    if (const HostStagingSlabPool::Usage u = staging_pool ? staging_pool->usage() : HostStagingSlabPool::Usage{};
        u.slabs_created) {
        std::snprintf(line, sizeof(line),
                      "\nstaging_pool(cap=%lluMiB slabs=%.0fMiB peak=%.0fMiB live "
                      "upload/detile/streamed_tex/copy_back=%.1f/%.1f/%.1f/%.1fMiB peaks=%.1f/%.1f/%.1f/%.1fMiB "
                      "created=%llu freed=%llu denied=%llu)",
                      static_cast<unsigned long long>(u.cap_bytes >> 20), u.slab_bytes / 1048576.0,
                      u.peak_slab_bytes / 1048576.0, u.client_bytes[0] / 1048576.0, u.client_bytes[1] / 1048576.0,
                      u.client_bytes[2] / 1048576.0, u.client_bytes[3] / 1048576.0, u.client_peak_bytes[0] / 1048576.0,
                      u.client_peak_bytes[1] / 1048576.0, u.client_peak_bytes[2] / 1048576.0,
                      u.client_peak_bytes[3] / 1048576.0, static_cast<unsigned long long>(u.slabs_created),
                      static_cast<unsigned long long>(u.slabs_freed), static_cast<unsigned long long>(u.denials));
        summary += line;
    }
    {
        uint64_t rv_bytes = 0, rv_copies = 0;
        for (const RawViewBucket& b : raw_view_by_class) {
            rv_bytes += b.bytes;
            rv_copies += b.copies;
        }
        if (rv_copies || rv_bytes) {
            char buf[512];
            const auto& bc = raw_view_by_class;
            const auto& bw = raw_view_by_caller;
            std::snprintf(
                buf, sizeof(buf),
                "\nraw_view_uploads(bytes=%llu copies=%llu by_class[op0=%llu/%llu op2=%llu/%llu video=%llu/%llu "
                "other=%llu/%llu] by_caller[resolve=%llu/%llu note_address_view=%llu/%llu "
                "prepare_card_write_destinations=%llu/%llu copy_back=%llu/%llu "
                "map_checks=%llu/%llu other=%llu/%llu])",
                static_cast<unsigned long long>(rv_bytes), static_cast<unsigned long long>(rv_copies),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Op0)].bytes),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Op0)].copies),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Op2)].bytes),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Op2)].copies),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Video)].bytes),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Video)].copies),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Other)].bytes),
                static_cast<unsigned long long>(bc[size_t(RawViewClass::Other)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::Resolve)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::Resolve)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::NoteAddressView)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::NoteAddressView)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::PrepareCardWriteDestinations)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::PrepareCardWriteDestinations)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::RecordCopyBack)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::RecordCopyBack)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::MapChecks)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::MapChecks)].copies),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::Other)].bytes),
                static_cast<unsigned long long>(bw[size_t(RawViewCaller::Other)].copies));
            summary += buf;
        }
    }
    {
        static constexpr const char* kHolderNames[] = {
            "other",         "flush_main",  "flush_t2mon",   "flush_trim",  "wait",        "has_pending", "release_ls",
            "pre_map_w",     "settle_cold", "settle_detile", "excl_tex",    "prep_card_w", "copy_back",   "hw_begin",
            "try_hw_begin",  "hw_end",      "card_writes",   "spare_block", "restore_rng", "bind_vo_rng", "filled_run",
            "event_publish", "event_writ",  "resolve",       "observer",    "shutdown",
        };
        static_assert(std::size(kHolderNames) == static_cast<size_t>(StateMuHolder::Count));
        struct Snap {
            size_t idx;
            uint64_t acq, wait_ns, hold_ns, max_ns;
        };
        std::vector<Snap> active;
        uint64_t tot_acq = 0, tot_wait = 0, tot_hold = 0;
        for (size_t i = 0; i < static_cast<size_t>(StateMuHolder::Count); ++i) {
            const auto& st_h = state_mu.stat(static_cast<StateMuHolder>(i));
            const uint64_t acq = st_h.acquires.load(std::memory_order_relaxed);
            if (!acq)
                continue;
            const uint64_t w = st_h.wait_ns.load(std::memory_order_relaxed);
            const uint64_t h = st_h.hold_ns.load(std::memory_order_relaxed);
            const uint64_t mx = st_h.max_hold_ns.load(std::memory_order_relaxed);
            tot_acq += acq;
            tot_wait += w;
            tot_hold += h;
            active.push_back({i, acq, w, h, mx});
        }
        if (!active.empty()) {
            std::sort(active.begin(), active.end(), [](const Snap& a, const Snap& b) {
                if (a.hold_ns != b.hold_ns)
                    return a.hold_ns > b.hold_ns;
                if (a.wait_ns != b.wait_ns)
                    return a.wait_ns > b.wait_ns;
                if (a.acq != b.acq)
                    return a.acq > b.acq;
                return a.idx < b.idx;
            });
            char hdr[128];
            std::snprintf(hdr, sizeof(hdr), "\nstate_mu_top(total=%llu/%.2fms/%.2fms |",
                          static_cast<unsigned long long>(tot_acq), tot_hold / 1e6, tot_wait / 1e6);
            summary += hdr;
            const size_t limit = std::min<size_t>(active.size(), 8);
            char cell[96];
            for (size_t i = 0; i < limit; ++i) {
                const Snap& s = active[i];
                std::snprintf(cell, sizeof(cell), " %s=%llu/%.2fms/%.2fms(max%.2fms)", kHolderNames[s.idx],
                              static_cast<unsigned long long>(s.acq), s.hold_ns / 1e6, s.wait_ns / 1e6, s.max_ns / 1e6);
                summary += cell;
            }
            summary += ")";
        }
    }
    {
        uint64_t tot_calls = 0;
        for (const FlushListenerStat& fl : flush_listener_stats)
            tot_calls += fl.calls.load(std::memory_order_relaxed);
        if (tot_calls) {
            const auto& lu = flush_listener_stats[size_t(FlushListenerId::Unmap)];
            const auto& lc = flush_listener_stats[size_t(FlushListenerId::Change)];
            const auto& lt = flush_listener_stats[size_t(FlushListenerId::BudgetTrim)];
            char buf[320];
            std::snprintf(
                buf, sizeof(buf),
                "\nflush_listeners(%s=%llu/%.2fms(prep=%.2fms max=%.2fms items=%llu) "
                "%s=%llu/%.2fms(prep=%.2fms max=%.2fms items=%llu) %s=%llu/%.2fms(max=%.2fms))",
                lu.name, static_cast<unsigned long long>(lu.calls.load(std::memory_order_relaxed)),
                lu.cb_ns.load(std::memory_order_relaxed) / 1e6, lu.prep_ns.load(std::memory_order_relaxed) / 1e6,
                lu.max_cb_ns.load(std::memory_order_relaxed) / 1e6,
                static_cast<unsigned long long>(lu.items.load(std::memory_order_relaxed)), lc.name,
                static_cast<unsigned long long>(lc.calls.load(std::memory_order_relaxed)),
                lc.cb_ns.load(std::memory_order_relaxed) / 1e6, lc.prep_ns.load(std::memory_order_relaxed) / 1e6,
                lc.max_cb_ns.load(std::memory_order_relaxed) / 1e6,
                static_cast<unsigned long long>(lc.items.load(std::memory_order_relaxed)), lt.name,
                static_cast<unsigned long long>(lt.calls.load(std::memory_order_relaxed)),
                lt.cb_ns.load(std::memory_order_relaxed) / 1e6, lt.max_cb_ns.load(std::memory_order_relaxed) / 1e6);
            summary += buf;
        }
    }
    return summary;
}

GpuMemory::GpuMemory() : impl_(std::make_unique<Impl>()) {
    on_pre_map_writable = impl_->make_pre_map_writable_hook();
    on_pages_detached = [this](Region& region, uint64_t va, uint64_t bytes) {
        impl_->pages_detached(region, va, bytes);
    };
}
GpuMemory::~GpuMemory() {
    if (impl_)
        range_a_prefix_clear_spot_check_if_owner(impl_.get());
    shutdown();
}

void DeviceRequirements::add(VkPhysicalDevice device, std::vector<const char*>& extensions,
                             VkPhysicalDeviceFeatures& core, VkPhysicalDeviceVulkan12Features& v12) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> has(n);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &n, has.data());
    auto listed = [&](const char* e) {
        return std::any_of(has.begin(), has.end(),
                           [&](const VkExtensionProperties& p) { return std::strcmp(p.extensionName, e) == 0; });
    };
    auto enable = [&](const char* e) {
        if (std::none_of(extensions.begin(), extensions.end(), [&](const char* x) { return std::strcmp(x, e) == 0; }))
            extensions.push_back(e);
    };
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device, &props);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(device, &mp);
    const bool is_unified = is_unified_memory_device(props, mp);
    // FrameArena OPAQUE_FD twin mapping needs VK_KHR_external_memory_fd independently of dma-buf support;
    // dma-buf frame-file imports additionally require VK_EXT_external_memory_dma_buf.
    if (listed(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)) {
        enable(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        if (listed(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME))
            enable(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    }
    if (listed(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        enable(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    // Optional discrete placement extensions: probe feature support before chaining onto v12.pNext.
    const bool has_placed_ext =
        listed(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME) && listed(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME);
    const bool has_prio_ext = listed(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    const bool has_pageable_ext = has_prio_ext && listed(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT q_placed{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT q_prio{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT q_page{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
    void* q_next = nullptr;
    if (has_pageable_ext) {
        q_page.pNext = q_next;
        q_next = &q_page;
    }
    if (has_prio_ext) {
        q_prio.pNext = q_next;
        q_next = &q_prio;
    }
    if (has_placed_ext) {
        q_placed.pNext = q_next;
        q_next = &q_placed;
    }
    if (q_next) {
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, q_next};
        vkGetPhysicalDeviceFeatures2(device, &f2);
    }
    const bool will_use_placed =
        !is_unified && has_placed_ext && q_placed.memoryMapPlaced && q_placed.memoryUnmapReserve;
    // Discrete GPUs with VK_EXT_map_memory_placed own every GPU-visible byte in Vulkan memory and never expose guest
    // RAM via VK_EXT_external_memory_host (Design §4).
    if (is_unified || !will_use_placed)
        enable(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (has_placed_ext && q_placed.memoryMapPlaced && q_placed.memoryUnmapReserve) {
        enable(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
        enable(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME);
        placed = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
        placed.memoryMapPlaced = VK_TRUE;
        placed.memoryUnmapReserve = VK_TRUE;
        placed.pNext = v12.pNext;
        v12.pNext = &placed;
    }
    if (has_prio_ext && q_prio.memoryPriority) {
        enable(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        priority = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
        priority.memoryPriority = VK_TRUE;
        priority.pNext = v12.pNext;
        v12.pNext = &priority;
    }
    if (has_pageable_ext && q_prio.memoryPriority && q_page.pageableDeviceLocalMemory) {
        enable(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        pageable = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
        pageable.pageableDeviceLocalMemory = VK_TRUE;
        pageable.pNext = v12.pNext;
        v12.pNext = &pageable;
    }
    v12.bufferDeviceAddress = VK_TRUE;
    v12.timelineSemaphore = VK_TRUE;
}

bool GpuMemory::initialize(const DeviceContext& ctx, const Options& options) {
    Impl& m = *impl_;
    m.ctx = ctx;
    m.mem_queue = ctx.mem_queue;
    const uint32_t mem_family = (ctx.mem_queue != VK_NULL_HANDLE && ctx.mem_queue_family != UINT32_MAX)
                                    ? ctx.mem_queue_family
                                    : ctx.queue_family;
    m.card.set_queue_families(ctx.queue_family, ctx.compute_family, mem_family);
    m.card.set_zero_initialize_memory(ctx.zero_init_device_memory);
    m.opt = options;
    // Live steering keeps a share of the driver's budget free for the driver (issue 31); a fixed budget is the
    // caller's own figure and keeps none.
    m.card.set_driver_reserve_cap(m.opt.vram_budget_bytes == kLiveVramBudget ? CardMemory::kDriverReserveCap : 0);
    m.card.set_amdgpu_steer(m.opt.amdgpu_steer);
    m.trace_memory_diag_atomic.store(m.opt.trace_memory_diag, std::memory_order_release);
    m.state_mu.set_enabled(m.opt.trace_memory_diag);
    if (m.opt.staging_chunk_bytes % kPage || m.opt.vram_block_bytes % kPage) {
        DIAG(gpu_init_failed, "type=gpu_memory why=unaligned_chunk_or_block staging=%zu vram_block=%zu",
             m.opt.staging_chunk_bytes, m.opt.vram_block_bytes);
        return false;
    }
    vkGetPhysicalDeviceMemoryProperties(ctx.physical_device, &m.mem_props);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    m.get_host_ptr_props = nullptr;
    m.device_min_host_ptr_alignment = kSub;
    m.min_host_ptr_alignment = kSub;
    uint32_t nfam = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &nfam, nullptr);
    std::vector<VkQueueFamilyProperties> fams(nfam);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &nfam, fams.data());
    if (mem_family >= nfam || !(fams[mem_family].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
        DIAG(gpu_init_failed, "type=gpu_memory why=no_transfer_queue family=%u", mem_family);
        return false;
    }
    const bool mem_supports_cmd_query_reset =
        (fams[mem_family].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
    m.host_query_reset = ctx.host_query_reset && !mem_supports_cmd_query_reset;
    m.timestamps = fams[mem_family].timestampValidBits >= 32 && (mem_supports_cmd_query_reset || m.host_query_reset);
    if (!ctx.submitter) {
        DIAG(gpu_init_failed, "type=gpu_memory why=no_submitter");
        return false;
    }

    // Probe a normal non-sparse buffer for device-local and mapped memory types.
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kPage;
    bi.usage = mirror_usage_for(options);
    VkBuffer probe = VK_NULL_HANDLE;
    m.card.share_between_queues(bi);
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &probe) != VK_SUCCESS) {
        DIAG(gpu_init_failed, "type=gpu_memory why=probe_buffer_failed");
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, probe, &req);
    vkDestroyBuffer(ctx.device, probe, nullptr);
    m.device_local_type = m.find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (m.device_local_type == UINT32_MAX) {
        DIAG(gpu_init_failed, "type=gpu_memory why=no_device_local_type");
        return false;
    }
    m.device_local_heap = m.mem_props.memoryTypes[m.device_local_type].heapIndex;
    // Detect unified/integrated memory vs discrete VRAM + query discrete placement capabilities (M4: one discrete
    // path).
    {
        m.unified_memory = is_unified_memory_device(props, m.mem_props);
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(ctx.physical_device, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> exts(en);
        vkEnumerateDeviceExtensionProperties(ctx.physical_device, nullptr, &en, exts.data());
        auto has_ext = [&](const char* e) {
            return std::any_of(exts.begin(), exts.end(),
                               [&](const VkExtensionProperties& p) { return std::strcmp(p.extensionName, e) == 0; });
        };
        m.has_memory_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        VkPhysicalDeviceMapMemoryPlacedFeaturesEXT q_placed{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
        VkPhysicalDeviceMemoryPriorityFeaturesEXT q_prio{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
        q_placed.pNext = &q_prio;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q_placed};
        vkGetPhysicalDeviceFeatures2(ctx.physical_device, &f2);
        m.has_memory_priority = has_ext(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) && q_prio.memoryPriority;
        m.card.init(ctx.physical_device, ctx.device, m.has_memory_priority, m.has_memory_budget);
        m.map_memory2 = reinterpret_cast<PFN_vkMapMemory2>(vkGetDeviceProcAddr(ctx.device, "vkMapMemory2"));
        if (!m.map_memory2)
            m.map_memory2 = reinterpret_cast<PFN_vkMapMemory2>(vkGetDeviceProcAddr(ctx.device, "vkMapMemory2KHR"));
        m.unmap_memory2 = reinterpret_cast<PFN_vkUnmapMemory2>(vkGetDeviceProcAddr(ctx.device, "vkUnmapMemory2"));
        if (!m.unmap_memory2)
            m.unmap_memory2 =
                reinterpret_cast<PFN_vkUnmapMemory2>(vkGetDeviceProcAddr(ctx.device, "vkUnmapMemory2KHR"));
        m.has_placed_ext = has_ext(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME) && q_placed.memoryMapPlaced &&
                           q_placed.memoryUnmapReserve && m.map_memory2 && m.unmap_memory2;
        m.has_placed = !m.unified_memory && m.has_placed_ext;
        // Gate VK_EXT_external_memory_host strictly to unified/integrated devices or discrete devices without
        // VK_EXT_map_memory_placed (Windows WDDM): discrete GPUs with placed ReBAR never expose guest RAM (Design §4).
        if (m.unified_memory || !m.has_placed) {
            m.get_host_ptr_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(ctx.device, "vkGetMemoryHostPointerPropertiesEXT"));
            if (!m.get_host_ptr_props) {
                DIAG(gpu_init_failed, "type=gpu_memory why=missing_external_memory_host");
                return false;
            }
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_ext_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 hp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host_ext_props};
            vkGetPhysicalDeviceProperties2(ctx.physical_device, &hp2);
            m.device_min_host_ptr_alignment = std::max<uint64_t>(host_ext_props.minImportedHostPointerAlignment, 1);
            m.min_host_ptr_alignment = m.device_min_host_ptr_alignment;
        }
        m.get_memory_fd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(ctx.device, "vkGetMemoryFdKHR"));
        m.has_dmabuf_ext =
            has_ext(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) && has_ext(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        if (m.has_dmabuf_ext) {
            m.get_mem_fd_props = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
                vkGetDeviceProcAddr(ctx.device, "vkGetMemoryFdPropertiesKHR"));
        }
        // Find ReBAR type (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, preferring non-cached WC BAR1 on discrete).
        const VkMemoryPropertyFlags rebar_want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        // Only types vkx's buffers may use (req.memoryTypeBits): issue 30, NVIDIA 595 on an RTX 3090.
        const uint32_t buffer_types = req.memoryTypeBits;
        m.rebar_type = pick_memory_type(m.mem_props, buffer_types, rebar_want, 0, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        // Find Vulkan-native WB-cached system RAM type (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, !DEVICE_LOCAL)
        // for unified ae_placed placement with 0 VRAM cost and ~4 ns CPU reads.
        const VkMemoryPropertyFlags wb_sys_want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        m.placed_wb_sysmem_type =
            pick_memory_type(m.mem_props, buffer_types, wb_sys_want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // HostHeap memory type: prefer HOST_VISIBLE|HOST_CACHED|HOST_COHERENT non-DEVICE_LOCAL (discrete), then any
        // HOST_VISIBLE|HOST_CACHED|HOST_COHERENT (unified/llvmpipe), then HOST_VISIBLE|HOST_COHERENT.
        m.host_cached_type = m.placed_wb_sysmem_type;
        if (m.host_cached_type == UINT32_MAX)
            m.host_cached_type = pick_memory_type(m.mem_props, buffer_types, wb_sys_want);
        if (m.host_cached_type == UINT32_MAX)
            m.host_cached_type = pick_memory_type(m.mem_props, buffer_types,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        // The frame arena's buffer is exportable for its twin CPU mapping, and an exportable buffer may allow fewer
        // types than a plain one (issue 30: NVIDIA 595 on an RTX 3090 drops the ReBAR type). Ask with the same
        // usage and the OPAQUE_FD handle type. Without an answer, assume the plain buffer's types (as before).
        m.export_types = buffer_types;
        if (m.get_memory_fd) {
            VkExternalMemoryBufferCreateInfo ext_bi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            ext_bi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkBufferCreateInfo ebi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext_bi};
            ebi.size = kPage;
            ebi.usage = mirror_usage_for(options);
            m.card.share_between_queues(ebi);
            VkBuffer export_probe = VK_NULL_HANDLE;
            if (vkCreateBuffer(ctx.device, &ebi, nullptr, &export_probe) == VK_SUCCESS) {
                VkMemoryRequirements ereq{};
                vkGetBufferMemoryRequirements(ctx.device, export_probe, &ereq);
                vkDestroyBuffer(ctx.device, export_probe, nullptr);
                m.export_types = ereq.memoryTypeBits;
            }
        }
        m.twin_types = pick_twin_types(m.mem_props, buffer_types, m.export_types);
        if (m.rebar_type != UINT32_MAX) {
            m.rebar_heap = m.mem_props.memoryTypes[m.rebar_type].heapIndex;
            const uint64_t heap_sz = m.mem_props.memoryHeaps[m.rebar_heap].size;
            uint64_t budget = heap_sz;
            if (m.has_memory_budget) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
                VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud};
                vkGetPhysicalDeviceMemoryProperties2(ctx.physical_device, &mp2);
                if (bud.heapBudget[m.rebar_heap] > 0)
                    budget = bud.heapBudget[m.rebar_heap];
            }
            // Reserve 64 MiB of BAR for host-owned buffers (RangeTable, RootTableArena, DescriptorHeapStore), and
            // cap GpuMemory Tier 2 at 8% of current VRAM budget (keeping 92% free for RTs/depth/Slot 2/streaming, M4).
            const uint64_t usable_bar = heap_sz > (64ull << 20) ? heap_sz - (64ull << 20) : 0;
            uint64_t auto_cap = std::min<uint64_t>(usable_bar, (budget * 8) / 100);
            if (m.unified_memory)
                auto_cap = 0;
            if (m.opt.bar_budget_bytes != UINT64_MAX) {
                m.bar_cap = std::min(m.opt.bar_budget_bytes, heap_sz);
                m.bar_cap_explicit = true;
            } else {
                m.bar_cap = auto_cap;
                m.bar_cap_explicit = false;
            }
        }
        {
            // One line naming the card, its driver and the heaps below, before any requirement check can stop the
            // run: a player's log then says which driver and whether Resizable BAR was on.
            VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
            vkGetPhysicalDeviceProperties2(ctx.physical_device, &p2);
            const uint64_t bar_mib = (m.rebar_type != UINT32_MAX && m.rebar_heap != UINT32_MAX)
                                         ? m.mem_props.memoryHeaps[m.rebar_heap].size >> 20
                                         : 0;
            DIAG(gpu_device,
                 "name=\"%s\" vendor=%#06x device=%#06x driver=\"%s %s\" api=%u.%u.%u vram_mib=%llu bar_mib=%llu "
                 "bar_type=%d unified=%d buffer_types=%#x export_types=%#x twin_types=%d,%d",
                 props.deviceName, props.vendorID, props.deviceID, drv.driverName, drv.driverInfo,
                 VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
                 VK_API_VERSION_PATCH(props.apiVersion),
                 static_cast<unsigned long long>(m.mem_props.memoryHeaps[m.device_local_heap].size >> 20),
                 static_cast<unsigned long long>(bar_mib),
                 m.rebar_type == UINT32_MAX ? -1 : static_cast<int>(m.rebar_type), m.unified_memory ? 1 : 0,
                 req.memoryTypeBits, m.export_types,
                 m.twin_types.rebar == UINT32_MAX ? -1 : static_cast<int>(m.twin_types.rebar),
                 m.twin_types.sysmem == UINT32_MAX ? -1 : static_cast<int>(m.twin_types.sysmem));
        }
        if (!m.unified_memory) {
            const uint64_t rebar_sz = (m.rebar_type != UINT32_MAX && m.rebar_heap != UINT32_MAX)
                                          ? m.mem_props.memoryHeaps[m.rebar_heap].size
                                          : 0;
            const uint64_t dev_sz = m.mem_props.memoryHeaps[m.device_local_heap].size;
            // Keep the normal mapping whenever BAR capacity is sufficient. The
            // small-aperture path still needs both placed mapping and FD export.
            m.small_bar_host = rtx_compat::host_twin(rtx_compat::affected(props.vendorID, props.deviceName),
                                                     rebar_sz, dev_sz, m.twin_types.sysmem != UINT32_MAX,
                                                     m.has_placed, m.get_memory_fd != nullptr);
            const std::string req_err =
                check_discrete_requirements(props.deviceName, m.has_placed_ext, rebar_sz, dev_sz,
                                            m.get_memory_fd != nullptr, m.get_host_ptr_props != nullptr, m.small_bar_host);
            if (!req_err.empty())
                stop("%s", req_err.c_str());
            if (m.small_bar_host)
                DIAG_ALWAYS(gpu_device, "type=small_bar_host bar_mib=%llu coherent_type=%u arena=host slot2=host",
                            static_cast<unsigned long long>(rebar_sz >> 20), m.placed_wb_sysmem_type);
        }
    }
    // Initialize HostHeap (Pool 0 + READBACK committed buffers, in an arena below 2^40 on discrete GPUs).
    if (m.host_cached_type == UINT32_MAX) {
        const VkMemoryPropertyFlags wb = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t t = 0; t < m.mem_props.memoryTypeCount; ++t)
            if ((m.mem_props.memoryTypes[t].propertyFlags & wb) == wb) {
                m.host_cached_type = t;
                break;
            }
        if (m.host_cached_type == UINT32_MAX)
            for (uint32_t t = 0; t < m.mem_props.memoryTypeCount; ++t)
                if ((m.mem_props.memoryTypes[t].propertyFlags & hv) == hv) {
                    m.host_cached_type = t;
                    break;
                }
    }
    {
        HostHeap::Config hh{};
        hh.device = ctx.device;
        hh.card = &m.card;
        hh.directory = &m.directory;
        hh.mem_type = m.host_cached_type;
        hh.usage = mirror_usage_for(m.opt);
        hh.has_placed = m.has_placed_ext;
        hh.require_below_40bit = !m.unified_memory || m.has_placed_ext;
        hh.stop_on_refusal = m.opt.stop_on_alloc_refused;
        hh.map_memory2 = m.map_memory2;
        hh.unmap_memory2 = m.unmap_memory2;
        hh.on_block_added = [&m](uint64_t gva, uint64_t bytes, uint64_t bda) {
            StateLockGuard lk(m.state_mu);
            m.diag_map(gva, bytes, bda, "host_heap");
        };
        hh.on_block_removed = [&m](uint64_t gva, uint64_t bytes, uint64_t bda) {
            StateLockGuard lk(m.state_mu);
            m.diag_unmap_guest(gva, bytes, bda);
            m.diag_unmap_device(bda, bytes, gva);
        };
        hh.defer_destroy = [&m](std::function<void()> fn) {
            StateLockGuard lk(m.state_mu);
            m.defer_destroy_locked(std::move(fn));
        };
        m.host_heap.initialize(hh);
        host::os::CheckedLockGuard clk(m.committed_mu);
        m.committed_va_free.clear();
        m.committed_va_free.emplace(Impl::kCommittedVaBase, Impl::kCommittedVaEnd - Impl::kCommittedVaBase);
        m.retired_committed_vas = std::make_shared<Impl::RetiredVaQueue>();
    }
    // Initialize ArenaHeap (per-chunk / per-subpage-page mapped device-local buffers, P4).
    {
        ArenaHeap::Config ah{};
        ah.device = ctx.device;
        ah.card = &m.card;
        ah.directory = &m.directory;
        const uint32_t arena_mt = (!m.unified_memory && m.rebar_type != UINT32_MAX) ? m.rebar_type : m.host_cached_type;
        ah.mem_type = arena_mt;
        ah.host_coherent = arena_mt != UINT32_MAX && (m.mem_props.memoryTypes[arena_mt].propertyFlags &
                                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const uint32_t fallback_mt =
            (m.placed_wb_sysmem_type != UINT32_MAX) ? m.placed_wb_sysmem_type : m.host_cached_type;
        ah.fallback_mem_type = fallback_mt;
        ah.host_only = m.small_bar_host;
        ah.fallback_host_coherent = fallback_mt != UINT32_MAX && (m.mem_props.memoryTypes[fallback_mt].propertyFlags &
                                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        ah.unified_memory = m.unified_memory;
        ah.usage = mirror_usage_for(m.opt);
        ah.on_span_mapped = [&m](uint64_t gva, uint64_t bytes, uint64_t bda) {
            m.diag_map(gva, bytes, bda, "arena_heap");
        };
        ah.on_span_unmapped = [&m](uint64_t gva, uint64_t bytes, uint64_t bda) {
            m.diag_unmap_guest(gva, bytes, bda);
            m.diag_unmap_device(bda, bytes, gva);
        };
        ah.defer_destroy = [&m](std::function<void()> fn) {
            StateLockGuard lk(m.state_mu);
            m.defer_destroy_locked(std::move(fn));
        };
        ah.stop_on_refusal = m.opt.stop_on_alloc_refused;
        ah.prefault = arena_mt != UINT32_MAX &&
                      rebar_prefault_wanted(m.opt.rebar_prefault, m.mem_props.memoryTypes[arena_mt].propertyFlags);
        m.arena_heap.initialize(ah);
    }
    m.write_guard_atomic.store(m.opt.write_guard, std::memory_order_release);
    m.frame_suffix_check_enabled.store(m.opt.write_guard, std::memory_order_release);
    m.slot2_checking.set_enabled(m.opt.write_guard);
    if (!m.opt.mem_watch_ranges.empty())
        set_mem_watch_ranges(m.opt.mem_watch_ranges.data(), m.opt.mem_watch_ranges.size());
    m.block_bytes = m.opt.vram_block_bytes;
    m.pages_per_block = static_cast<uint32_t>(m.block_bytes / kPage);
    m.vram_budget_is_live.store(m.opt.vram_budget_bytes == kLiveVramBudget, std::memory_order_release);

    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &tci;
    vkCreateSemaphore(ctx.device, &sci, nullptr, &m.timeline);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = mem_family;
    if (vkCreateCommandPool(ctx.device, &pci, nullptr, &m.pool) != VK_SUCCESS)
        stop("creating memory upload command pool failed");
    m.ring.clear();

    // Bookkeeping (reserved, touched only where used) and the frame-file view copies are made from.
    m.table = reserve_array<std::atomic<uint32_t>>((kTableEnd - kTableBase) / kPage);
    m.states = reserve_array<RegionState*>(kMaxStates);
    m.frames = reserve_array<FrameInfo>(host::mem::kMaxFrames);
    m.primary_va = reserve_array<uint64_t>(host::mem::kMaxFrames);
    // Borrow host::mem's single permanent RW view of xmem-frames (already MADV_DONTDUMP on Linux) instead of mapping a
    // second 128 GiB alias. On Windows, sharing one host view eliminates double Working Set PTE accounting and ensures
    // os::discard_frames (MEM_RESET + VirtualUnlock on section.host) evicts every host-side PTE (DirectStorage,
    // uploads, detile snapshots, and xmem zeroing) in one call.
    uint8_t* v = host::mem::frame_host(0);
    if (!v) {
        DIAG(gpu_init_failed, "type=gpu_memory why=frame_host_unavailable");
        return false;
    }
    m.view = v;
    if (m.unified_memory || !m.has_placed)
        m.init_unified_import_mode();
    m.retire_queue.init();
    m.census = m.opt.write_census;
    {
        uint64_t cap = m.opt.staging_pool_cap_bytes;
        if (!cap) {
            os::MemoryStatus ram;
            cap = HostStagingSlabPool::default_cap_bytes(os::memory_status(ram) && ram.total_phys ? ram.total_phys
                                                                                                  : 16ull << 30);
        }
        HostStagingSlabPool::Limits limits = HostStagingSlabPool::default_limits(cap);
        m.staging_pool =
            std::make_shared<HostStagingSlabPool>(ctx.device, m.card, m.mem_props, m.unified_memory, limits);
    }
    m.resolver = std::make_unique<FrameResolver>(m);
    {
        VkCommandPoolCreateInfo rpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        rpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        rpci.queueFamilyIndex = mem_family;
        if (vkCreateCommandPool(ctx.device, &rpci, nullptr, &m.readback_pool) != VK_SUCCESS)
            stop("creating dedicated readback command pool failed");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = m.readback_pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(ctx.device, &cai, &m.readback_cmd) != VK_SUCCESS)
            stop("allocating dedicated readback command buffer failed");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(ctx.device, &fci, nullptr, &m.readback_fence) != VK_SUCCESS)
            stop("creating dedicated readback fence failed");
        // Dedicated 64 KiB HOST_CACHED staging buffer for readback_frame() / copy_back_placed_locked() so
        // synchronous readbacks NEVER invoke staging_chunk_for_copy() / vkAllocateMemory under lock.
        VkBufferCreateInfo rbi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        rbi.size = kPage;
        rbi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        m.card.share_between_queues(rbi);
        if (vkCreateBuffer(ctx.device, &rbi, nullptr, &m.readback_buf) != VK_SUCCESS) {
            DIAG(gpu_init_failed, "type=gpu_memory why=readback_buffer_create_failed");
            return false;
        }
        VkMemoryRequirements rreq{};
        vkGetBufferMemoryRequirements(ctx.device, m.readback_buf, &rreq);
        VkMemoryAllocateInfo rai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        rai.allocationSize = rreq.size;
        constexpr VkMemoryPropertyFlags kCoherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        rai.memoryTypeIndex = m.find_type(rreq.memoryTypeBits, kCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (rai.memoryTypeIndex == UINT32_MAX)
            rai.memoryTypeIndex = m.find_type(rreq.memoryTypeBits, kCoherent);
        void* rmap = nullptr;
        if (rai.memoryTypeIndex == UINT32_MAX ||
            m.card.allocate(MemClass::Internal, rai, &m.readback_mem) != VK_SUCCESS ||
            vkBindBufferMemory(ctx.device, m.readback_buf, m.readback_mem, 0) != VK_SUCCESS ||
            vkMapMemory(ctx.device, m.readback_mem, 0, kPage, 0, &rmap) != VK_SUCCESS || !rmap) {
            DIAG(gpu_init_failed, "type=gpu_memory why=readback_buffer_alloc_map_failed");
            return false;
        }
        m.readback_ptr = static_cast<uint8_t*>(rmap);
        // S1: Eagerly allocate zero_page() off-lock during initialize() so detile resolution never allocates under
        // lock.
        (void)m.zero_page();
    }
    g_guard_impl = &m;
    if (m.opt.write_guard) {
        guard::set_frame_lookup(guard_frame_lookup);
        guard::install();
    }
    m.ready.store(true, std::memory_order_release);
    m.card.start_async_free();
    m.memcpy_pool.start();
    {
        host::os::CheckedLockGuard lk(m.dead_pool_mu);
        m.dead_pool_shutdown = false;
    }
    m.start_dead_pool_worker();
    return true;
}

void GpuMemory::shutdown() {
    Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire))
        return;
    m.stop_dead_pool_worker();
    {
        StateLockGuard lk(m.state_mu);
        m.log_memory_fit_summary_locked("end");
    }
    host::mem::set_observer(nullptr);
    if (guard::installed()) {
        {
            StateLockGuard lk(m.state_mu);
            (void)m.verify_commit_contract_locked();
        }
        guard::uninstall();
        guard::set_frame_lookup(nullptr);
    }
    g_guard_impl = nullptr;
    m.ctx.submitter->wait_idle();
    m.memcpy_pool.stop();
    m.images.shutdown();
    GpuMemory::Impl::ReclaimPayloads shutdown_reclaim;
    {
        StateMuTagScope tag(StateMuHolder::Shutdown);
        StateLockGuard lk(m.state_mu);
        m.submission_enqueued = nullptr;
        m.submission_completed = nullptr;
        decltype(m.deferred) drained_deferred;
        {
            host::os::CheckedLockGuard ulk(m.upload_mu);
            drained_deferred.swap(m.deferred);
        }
        for (auto& df : drained_deferred) {
            df.fn();
            shutdown_reclaim.retired_fns.push_back(std::move(df.fn));
        }
        m.deferred_guard_ops.clear();
        m.to_unpin.insert(m.to_unpin.end(), m.lease_pending.begin(), m.lease_pending.end());
        m.lease_pending.clear();
    }
    m.release_leases();
    VkDevice d = m.ctx.device;
    std::vector<std::shared_ptr<VideoPublishSnapshot>> shutdown_video_snaps;
    std::shared_ptr<DetileSnapshotArena> shutdown_detile_snapshots;
    std::vector<uint64_t> unpins;
    {
        StateMuTagScope tag(StateMuHolder::Shutdown);
        StateLock state_lk(m.state_mu);
        m.clear_video_snapshots_locked(&shutdown_video_snaps);
        m.dying.clear();
        decltype(m.pending_destroy) drained_destroy;
        drained_destroy.swap(m.pending_destroy);
        decltype(m.deferred) drained_deferred2;
        {
            host::os::CheckedLockGuard ulk(m.upload_mu);
            drained_deferred2.swap(m.deferred);
        }
        for (auto& fn : drained_destroy) {
            fn();
            shutdown_reclaim.retired_fns.push_back(std::move(fn));
        }
        for (auto& df : drained_deferred2) {
            df.fn();
            shutdown_reclaim.retired_fns.push_back(std::move(df.fn));
        }
        for (int pass = 0; pass < 4 && !m.pending_destroy.empty(); ++pass) {
            decltype(m.pending_destroy) more;
            more.swap(m.pending_destroy);
            for (auto& fn : more) {
                if (m.lockfree_query_readers.load(std::memory_order_seq_cst) == 0)
                    fn();
                shutdown_reclaim.retired_fns.push_back(std::move(fn));
            }
        }
        for (auto& fn : m.pending_destroy)
            shutdown_reclaim.retired_fns.push_back(std::move(fn));
        m.pending_destroy.clear();
        shutdown_reclaim.absorb(m.pending_offlock_reclaim);
        m.has_pending_offlock_reclaim.store(false, std::memory_order_release);
        shutdown_detile_snapshots = std::move(m.detile_snapshots);

        host::os::CheckedUniqueLock ulk(m.upload_mu);
        for (auto& [rva, res] : m.live) {
            if (res.video_only_buf) {
                if (res.video_only_buf->buffer)
                    vkDestroyBuffer(d, res.video_only_buf->buffer, nullptr);
                if (res.video_only_buf->memory)
                    m.card.free(res.video_only_buf->memory);
                res.video_only_buf.reset();
            }
            if (res.owns_placed && res.placed) {
                m.free_placed_now(res.placed);
                res.placed = nullptr;
            }
        }
        if (PlacedBuffer* pb = std::exchange(m.pending_wpool, nullptr)) {
            if (pb->mapped && pb->memory)
                vkUnmapMemory(d, pb->memory);
            if (pb->buffer)
                vkDestroyBuffer(d, pb->buffer, nullptr);
            if (pb->memory)
                m.card.free(pb->memory);
            delete pb;
        }
        m.free_pending_ae_placeholder_locked();
        for (uint32_t i = 0; i < m.nstates; ++i) {
            if (RegionState* rs = m.states[i]; rs && rs->pool_placed) {
                rs->pool_placed = false;
                PlacedBuffer* pb = rs->placed.exchange(nullptr);
                m.free_placed_now(pb);
            }
            if (RegionState* rs = m.states[i]; rs && rs->pool_demand)
                m.release_demand_spans_locked(rs, true);
        }
        range_c_shadow_unregister();
        range_a_prefix_clear_spot_check_if_owner(&m);
        if (m.ae_placed) {
            PlacedBuffer* pb = m.ae_placed;
            m.ae_placed = nullptr;
            m.clear_frame_arena_commit_locked();
            for (int i = 0; i < 5; ++i)
                if (m.ae_regions[i])
                    m.ae_regions[i]->placed.store(nullptr);
            m.free_placed_now(pb);
        }
        m.frame_suffix_reader_sem_count.store(0, std::memory_order_release);
        for (size_t q = 0; q < Impl::kMaxFrameSuffixCheckQueues; ++q)
            m.frame_suffix_reader_sems[q].store(VK_NULL_HANDLE, std::memory_order_relaxed);
        m.slot2_checking.set_reader_semaphores(VK_NULL_HANDLE, nullptr, 0);
        m.slot2_checking.reset();
        m.drain_deferred_ae_unmaps_locked(/*force_all=*/true);
        m.guard_uncommitted_writes.clear();
        m.guard_committed_pages.clear();
        for (auto& e : m.external_states)
            e.store(nullptr, std::memory_order_release);
        for (uint32_t i = 0; i < m.nstates; ++i) {
            RegionState* rs = m.states[i];
            if (!rs)
                continue;
            if (PlacedBuffer* pb = rs->placed.exchange(nullptr))
                m.free_placed_now(pb);
            delete rs;
        }
        for (int i = 0; i < 5; ++i)
            m.ae_regions[i] = nullptr;
        m.active_placed.clear();
        m.nstates = 0;
        m.fill_cov_overflow.clear();
        if (m.zero_buffer) {
            vkDestroyBuffer(d, m.zero_buffer, nullptr);
            m.card.free(m.zero_memory);
            m.zero_page_bda = 0;
            m.zero_buffer = VK_NULL_HANDLE;
            m.zero_memory = VK_NULL_HANDLE;
        }
        m.external_buffers.clear();
        m.committed_pool_ranges.clear();
        m.publish_ext_pool_snapshot_locked();
        m.note_device_span_change();
        m.owned_copies.clear();
        if (m.readback_ptr && m.readback_mem) {
            vkUnmapMemory(d, m.readback_mem);
            m.readback_ptr = nullptr;
        }
        if (m.readback_buf) {
            vkDestroyBuffer(d, m.readback_buf, nullptr);
            m.readback_buf = VK_NULL_HANDLE;
        }
        if (m.readback_mem) {
            m.card.free(m.readback_mem);
            m.readback_mem = VK_NULL_HANDLE;
        }
        vkDestroyFence(d, m.readback_fence, nullptr);
        m.readback_fence = VK_NULL_HANDLE;
        m.readback_cmd = VK_NULL_HANDLE;
        if (m.readback_pool) {
            vkDestroyCommandPool(d, m.readback_pool, nullptr);
            m.readback_pool = VK_NULL_HANDLE;
        }
        m.readback_failed = false;
        vkDestroyCommandPool(d, m.pool, nullptr);
        m.pool = VK_NULL_HANDLE;
        unpins.insert(unpins.end(), m.shutdown_unpins.begin(), m.shutdown_unpins.end());
        m.shutdown_unpins.clear();
    }
    shutdown_reclaim.release();
    shutdown_detile_snapshots.reset();
    shutdown_video_snaps.clear();
    m.arena_heap.shutdown();
    if (m.staging_pool) {
        m.staging_pool->set_verify_invariants(false);
        m.staging_pool->shutdown();
        m.staging_pool.reset();
    }
    m.card.stop_async_free();
    m.drain_pending_unpins_unlocked();
    if (!unpins.empty())
        host::mem::unpin_frames(unpins.data(), unpins.size());
    vkDestroySemaphore(d, m.timeline, nullptr);
    m.view = nullptr; // borrowed from host::mem::frame_host(0); host::mem owns the view
    {
        std::vector<CommittedBufferObj*> leftover;
        {
            host::os::CheckedLockGuard clk(m.committed_mu);
            if (m.retired_committed_vas) {
                host::os::CheckedLockGuard rlk(m.retired_committed_vas->mu);
                m.retired_committed_vas->alive.store(false, std::memory_order_release);
                m.retired_committed_vas->spans.clear();
            }
            m.committed_va_free.clear();
            leftover.assign(m.committed_buffers.begin(), m.committed_buffers.end());
            m.committed_buffers.clear();
            m.note_device_span_change();
        }
        for (CommittedBufferObj* cb : leftover) {
            m.directory.remove_general(cb->gpu_va, cb->bytes);
            if (!cb->from_host_heap) {
                if (cb->cpu_ptr && cb->memory)
                    vkUnmapMemory(d, cb->memory);
                if (cb->buffer)
                    vkDestroyBuffer(d, cb->buffer, nullptr);
                if (cb->memory)
                    m.card.free(cb->memory);
            }
            delete cb;
        }
    }
    m.host_heap.shutdown();
    m.shutdown_unified_import();
    m.directory.reset();
    m.ready.store(false, std::memory_order_release);
    os::unmap(m.table, (kTableEnd - kTableBase) / kPage * sizeof(std::atomic<uint32_t>));
    os::unmap(m.states, kMaxStates * sizeof(RegionState*));
    os::unmap(m.frames, host::mem::kMaxFrames * sizeof(FrameInfo));
    os::unmap(m.primary_va, host::mem::kMaxFrames * sizeof(uint64_t));
}

void GpuMemory::set_submission_listener(SubmissionListener listener) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    host::os::CheckedLockGuard ulk(m.upload_mu);
    m.submission_listener = std::move(listener);
}

void GpuMemory::set_flush_stutter_listener(FlushStutterListener listener, uint64_t threshold_ns) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.flush_stutter_threshold_ns.store(threshold_ns, std::memory_order_relaxed);
    m.flush_stutter_listener = std::move(listener);
    m.flush_stutter_active.store(static_cast<bool>(m.flush_stutter_listener), std::memory_order_release);
}

void GpuMemory::set_flush_stutter_threshold(uint64_t threshold_ns) noexcept {
    impl_->flush_stutter_threshold_ns.store(threshold_ns, std::memory_order_relaxed);
}

ArenaHeap& GpuMemory::arena_heap() {
    return impl_->arena_heap;
}

const ArenaHeap& GpuMemory::arena_heap() const {
    return impl_->arena_heap;
}

void GpuMemory::Impl::defer_destroy_locked(std::function<void()> fn) {
    if (!fn)
        return;
    host::os::CheckedLockGuard ulk(upload_mu);
    Deferred d{};
    d.value = submitted;
    if (!readers.empty()) {
        d.reader_values.reserve(readers.size());
        for (const Reader& r : readers) {
            if (!r.timeline || !r.last_submitted)
                continue;
            const uint64_t target = r.retire_target ? r.retire_target() : r.last_submitted() + 1;
            if (target)
                d.reader_values.emplace_back(r.timeline, target);
        }
    }
    if (submission_enqueued)
        d.ticket = submission_enqueued();
    d.fn = std::move(fn);
    deferred.push_back(std::move(d));
    st.retire_pending = deferred.size();
}

void GpuMemory::Impl::add_va(uint32_t f, uint64_t va) {
    if (!primary_va[f])
        primary_va[f] = va;
    else
        extra_va.emplace(f, va);
}

void GpuMemory::Impl::remove_va(uint32_t f, uint64_t va) {
    if (primary_va[f] == va) {
        auto it = extra_va.find(f);
        if (it != extra_va.end()) {
            primary_va[f] = it->second;
            extra_va.erase(it);
        } else {
            primary_va[f] = 0;
        }
        return;
    }
    auto [lo, hi] = extra_va.equal_range(f);
    for (auto it = lo; it != hi; ++it)
        if (it->second == va) {
            extra_va.erase(it);
            return;
        }
}

void GpuMemory::Impl::trace(const char* fmt, ...) {
    if (!opt.trace)
        return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(opt.trace, fmt, ap);
    va_end(ap);
    std::fputc('\n', opt.trace);
}

} // namespace host::gfx::memory
