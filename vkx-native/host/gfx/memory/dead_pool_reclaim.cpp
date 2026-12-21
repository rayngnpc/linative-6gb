// Options::reclaim_dead_pool_ram: frame-file pages of page-pool frames whose arena allocation the game freed.
//
// The game returns a freed allocation's 64 KiB pages to its page pool (memArena_FreeResource 0x144f8ed40 ->
// sub_144f8f330 0x144f8f330, memArena_FreeSubpage 0x144f8ef80 for a subpage page that became empty, read): their
// bytes are dead, the next allocation over a frame writes it before reading. The frames stay mapped in the page pool
// (pool_maps == 1), so without this their DDR5 stays committed for the rest of the run.
//
// Provenance arrives lock-free from the free paths (note_pool_pages_freed, any thread, under the guest's page-pool
// lock). It is matched against the arena pages the game unmaps (CPU view or GPU alias), in either order, under
// state_mu. A matched frame is `pool_freed`; once nothing but the page pool maps it and nothing reads, writes or
// copies it, it waits in `dead_pool_queue`. Reused before it ages, the mark goes in O(1) with no syscall. Aged frames
// (>= 2 s, or >= 128 MiB waiting) are pinned (Rank 0), revalidated (never a frame whose staging chunk is imported or
// pre-pinned: punching those frees nothing and stales the chunk, ab02a7a5), coalesced into runs and punched.

#include "gfx/memory/gpu_memory_internal.h"
#include "os/process.h"
#include "os/thread.h"

namespace host::gfx::memory {

namespace {

constexpr uint64_t kProvenanceMaxAgeNs = 4'000'000'000ull; // an unmatched free or unmap older than this is dropped
constexpr size_t kProvenanceMaxEntries = 1u << 16;
constexpr size_t kDeadPoolWatermarkFrames = (128ull << 20) / kPage;
constexpr size_t kDeadPoolMaxBatchFrames = 256; // 16 MiB per pin/discard/release cycle so snapshot_readers stays brief
constexpr uint64_t kDeadPoolWakeIntervalNs = 250'000'000ull; // coalesce freed frames off q0 (~4 wakes/sec)

host::os::CheckedMutex g_dp_atfork_mu;
std::vector<GpuMemory::Impl*> g_dp_atfork_impls HOST_GUARDED_BY(g_dp_atfork_mu);
std::once_flag g_dp_atfork_once;

void dp_atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS {
    g_dp_atfork_mu.lock();
    for (GpuMemory::Impl* impl : g_dp_atfork_impls)
        impl->dead_pool_atfork_prepare();
}

void dp_atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_dp_atfork_impls.rbegin(); it != g_dp_atfork_impls.rend(); ++it)
        (*it)->dead_pool_atfork_parent();
    g_dp_atfork_mu.unlock();
}

void dp_atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_dp_atfork_impls.rbegin(); it != g_dp_atfork_impls.rend(); ++it)
        (*it)->dead_pool_atfork_child();
    g_dp_atfork_impls.clear();
    g_dp_atfork_mu.unlock();
}

void ensure_dp_atfork_registered() {
    std::call_once(g_dp_atfork_once, [] { os::at_fork(dp_atfork_prepare, dp_atfork_parent, dp_atfork_child); });
}

// Gives the RAM behind frame-file bytes back (dead pool frames whose next allocation writes before reading).
// Linux punches holes in the memfd; Windows resets and evicts working-set pages via MEM_RESET + VirtualUnlock on the
// shared host view. Emits gpu.degraded once only if the OS actually refuses discard.
bool discard_frame_file(uint64_t offset, uint64_t bytes) {
    if (host::mem::frame_file() == os::kNoFd)
        return false;
    if (host::mem::discard_frame_span(offset, bytes))
        return true;
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
        DIAG(gpu_degraded, "type=frame_file_punch why=discard_failed os_error=%d", os::vm_error());
    return false;
}

} // namespace

// Callers hold frame pins and kPoolPunching on exactly these frames until all runs finish.
// Guest VA order can differ from physical order. Coalesce by physical frame, keeping its generation alongside it.
GpuMemory::Impl::DiscardRunResult
GpuMemory::Impl::punch_frame_runs_unlocked(std::span<std::pair<uint32_t, uint32_t>> reserved) {
    if (!std::is_sorted(reserved.begin(), reserved.end()))
        std::sort(reserved.begin(), reserved.end());
    DiscardRunResult out{};
    for (size_t i = 0; i < reserved.size();) {
        size_t end = i + 1;
        while (end < reserved.size() && reserved[end].first == reserved[end - 1].first + 1)
            ++end;
        const uint32_t pages = static_cast<uint32_t>(end - i);
        if (discard_frame_file(uint64_t(reserved[i].first) * kPage, uint64_t(pages) * kPage)) {
            out.frames += pages;
            ++out.calls;
        }
        i = end;
    }
    return out;
}

void GpuMemory::note_pool_pages_freed(uint64_t cpu_va, uint64_t bytes) noexcept {
    Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire) || bytes < kPage)
        return;
    // Capture the monotonic live tick at free-push time so any frame that becomes live after this free (even before
    // drain_pool_free_provenance_locked runs) is strictly ordered above `tick` and cannot be falsely marked dead.
    const uint64_t tick = m.dead_pool_live_tick.load(std::memory_order_acquire);
    if (!m.pool_free_ring.push(cpu_va, bytes, tick)) {
        const uint64_t dropped = m.pool_free_dropped.fetch_add(1, std::memory_order_relaxed) + 1;
        DIAG(mem_dead_pool_ring_dropped, "dropped=%llu cap=%zu", static_cast<unsigned long long>(dropped),
             PoolFreeRing::kCap);
    }
}

void GpuMemory::Impl::drain_pool_free_provenance_locked() {
    if (pool_free_ring.empty())
        return;
    const uint64_t now = now_ns();
    uint64_t cpu_va = 0, bytes = 0, tick = 0;
    while (pool_free_ring.pop(cpu_va, bytes, tick)) {
        RegionState* rs = lookup(cpu_va);
        if (!rs || rs->dead || !rs->cls.arena_cpu_view)
            continue;
        // Whole 64 KiB pages only: a page that keeps a live sub-allocation is not dead.
        const uint64_t lo = (cpu_va - rs->base + kPage - 1) & ~(kPage - 1);
        const uint64_t hi = (cpu_va - rs->base + bytes) & ~(kPage - 1);
        for (uint64_t off = lo; off < hi; off += kPage) {
            ++st.dead_pool_freed_pages;
            if (auto it = pool_recent_unmaps.find(off); it != pool_recent_unmaps.end()) {
                const auto [f, epoch, at, unmap_tick] = it->second;
                (void)at;
                (void)unmap_tick;
                pool_recent_unmaps.erase(it);
                if (frames[f].pool_alloc_epoch == epoch)
                    mark_pool_freed_locked(f);
                continue;
            }
            const uint64_t p = off / kPage;
            const uint32_t cur_f = p < rs->frames.size() ? rs->frames[p] : 0;
            const uint32_t cur_epoch = cur_f ? frames[cur_f].pool_alloc_epoch : 0;
            pool_freed_offs[off] = {cur_f, cur_epoch, now, tick};
        }
    }
    if (pool_freed_offs.size() > kProvenanceMaxEntries)
        std::erase_if(pool_freed_offs, [&](const auto& e) { return now - e.second.ns > kProvenanceMaxAgeNs; });
}

void GpuMemory::Impl::note_arena_page_released_locked(uint64_t arena_off, uint32_t f) {
    if (!f)
        return;
    drain_pool_free_provenance_locked();
    if (auto it = pool_freed_offs.find(arena_off); it != pool_freed_offs.end()) {
        const RecentArenaUnmap rec = it->second;
        pool_freed_offs.erase(it);
        const bool matched =
            rec.f != 0 ? (rec.f == f && rec.epoch == frames[f].pool_alloc_epoch) : (frames[f].live_tick <= rec.tick);
        if (matched)
            mark_pool_freed_locked(f);
        return;
    }
    // The free may follow its unmap (memArena_FreeResource queues the unmap first).
    const uint64_t now = now_ns();
    if (pool_recent_unmaps.size() > kProvenanceMaxEntries)
        std::erase_if(pool_recent_unmaps, [&](const auto& e) { return now - e.second.ns > kProvenanceMaxAgeNs; });
    pool_recent_unmaps[arena_off] = {f, frames[f].pool_alloc_epoch, now, frames[f].live_tick};
}

void GpuMemory::Impl::note_arena_page_mapped_locked(uint64_t arena_off) {
    // Drain pending free provenance before erasing so an older free of this VA (or of the frame being mapped)
    // cannot arrive later and match a newer allocation.
    drain_pool_free_provenance_locked();
    // A new allocation took the page: any earlier free of it is history.
    pool_freed_offs.erase(arena_off);
    pool_recent_unmaps.erase(arena_off);
}

void GpuMemory::Impl::note_frame_live_locked(uint32_t f) {
    if (!f)
        return;
    drain_pool_free_provenance_locked();
    ++frames[f].pool_alloc_epoch;
    frames[f].live_tick = dead_pool_live_tick.fetch_add(1, std::memory_order_acq_rel) + 1;
    clear_pool_freed_locked(f);
}

void GpuMemory::Impl::mark_pool_freed_locked(uint32_t f) {
    FrameInfo& fi = frames[f];
    if (!fi.pool_maps)
        return; // not a page-pool frame: its bytes are not the pool's to drop
    if (!(fi.pool_freed & kPoolFreed))
        ++st.dead_pool_frames_marked;
    fi.pool_freed |= kPoolFreed;
    maybe_queue_dead_pool_frame_locked(f);
}

// A frame mapped or bound again is live: its mark (and any queued punch) goes in O(1).
void GpuMemory::Impl::clear_pool_freed_locked(uint32_t f) {
    FrameInfo& fi = frames[f];
    if (!(fi.pool_freed & (kPoolFreed | kPoolFreedQueued)))
        return;
    if (fi.pool_freed & kPoolFreedQueued)
        ++st.dead_pool_reused;
    fi.pool_freed &= static_cast<uint8_t>(~(kPoolFreed | kPoolFreedQueued));
}

bool GpuMemory::Impl::dead_pool_idle_locked(uint32_t f) const {
    const FrameInfo& fi = frames[f];
    return (fi.pool_freed & kPoolFreed) && !(fi.pool_freed & kPoolPunching) && fi.video == 0 && fi.map_count == 1 &&
           fi.pool_maps == 1 && fi.cpu_view_maps == 0 && fi.other_writable_cpu_maps == 0 &&
           fi.pending_writable_maps == 0 && fi.pins == 0 && fi.host_writers == 0 && fi.snapshot_readers == 0 &&
           !fi.upload_pending && !fi.inflight_mask && !fi.tier2_placed && !fi.gpu_dirty && !fi.card_claim &&
           !fi.copy_back_leases && !has_active_detile_lease_locked(f);
}

void GpuMemory::Impl::maybe_queue_dead_pool_frame_locked(uint32_t f) {
    FrameInfo& fi = frames[f];
    if ((fi.pool_freed & (kPoolFreedQueued | kPoolPunching)) || !dead_pool_idle_locked(f))
        return;
    fi.filled_unbacked = 0;
    clear_filled_coverage_locked(f);
    fi.pool_freed |= kPoolFreedQueued;
    dead_pool_queue.push_back({f, fi.pool_alloc_epoch, now_ns()});
    dead_pool_queued_count.store(dead_pool_queue.size(), std::memory_order_release);
}

bool GpuMemory::Impl::take_aged_dead_pool_frames_locked(std::vector<DeadPoolEntry>& out) {
    out.clear();
    if (dead_pool_queue.empty()) {
        dead_pool_queued_count.store(0, std::memory_order_release);
        return false;
    }
    const uint64_t now = now_ns();
    const uint64_t min_age = dead_pool_min_age_ns.load(std::memory_order_acquire);
    const bool watermark = dead_pool_queue.size() >= kDeadPoolWatermarkFrames;
    while (!dead_pool_queue.empty()) {
        const DeadPoolEntry e = dead_pool_queue.front();
        if (!watermark && now - e.queued_ns < min_age)
            break;
        dead_pool_queue.pop_front();
        const FrameInfo& fi = frames[e.f];
        // Reused since it was queued (the mark went) or a different allocation epoch: nothing to do, no syscall.
        if (fi.pool_alloc_epoch != e.epoch || !(fi.pool_freed & kPoolFreedQueued))
            continue;
        out.push_back(e);
    }
    dead_pool_queued_count.store(dead_pool_queue.size(), std::memory_order_release);
    return !out.empty();
}

void GpuMemory::Impl::reclaim_dead_pool_frames_unlocked(std::vector<DeadPoolEntry>& entries) {
    if (entries.empty())
        return;
    // Sort by physical frame index before chunking so contiguous runs land in the same chunk and still coalesce.
    std::sort(entries.begin(), entries.end(), [](const DeadPoolEntry& a, const DeadPoolEntry& b) {
        return a.f < b.f || (a.f == b.f && a.epoch < b.epoch);
    });
    std::vector<uint64_t> fids;
    std::vector<uint8_t> pinned;
    std::vector<std::pair<uint32_t, uint32_t>> punch; // (frame, pool_alloc_epoch) captured under state_mu
    fids.reserve(kDeadPoolMaxBatchFrames);
    punch.reserve(kDeadPoolMaxBatchFrames);

    // Process in bounded chunks so fi.snapshot_readers is held for < 1 ms per batch and any streaming/submit thread
    // that reuses a frame wakes promptly instead of waiting for a multi-GiB drain.
    for (size_t base = 0; base < entries.size(); base += kDeadPoolMaxBatchFrames) {
        const size_t count = std::min(kDeadPoolMaxBatchFrames, entries.size() - base);
        fids.clear();
        for (size_t i = 0; i < count; ++i)
            fids.push_back(host::mem::frame_id(entries[base + i].f));
        // Rank 0 strictly off every GpuMemory lock: host::mem cannot recycle a pinned frame mid-discard.
        bool all_pinned = false;
        pinned.clear();
        if (host::mem::pin_frames(fids.data(), fids.size())) {
            all_pinned = true;
        } else {
            pinned.resize(count, 0);
            for (size_t i = 0; i < count; ++i)
                pinned[i] = host::mem::pin_frames(&fids[i], 1) ? 1 : 0;
        }

        punch.clear();
        std::function<void()> punch_hook;
        {
            StateLockGuard lk(state_mu);
            punch_hook = dead_pool_punch_hook;
            for (size_t i = 0; i < count; ++i) {
                const DeadPoolEntry& e = entries[base + i];
                const uint32_t f = e.f;
                FrameInfo& fi = frames[f];
                if ((!all_pinned && !pinned[i]) || fi.pool_alloc_epoch != e.epoch ||
                    !(fi.pool_freed & kPoolFreedQueued) || fi.pins != 0 || !dead_pool_idle_locked(f)) {
                    fi.pool_freed &= static_cast<uint8_t>(~kPoolFreedQueued);
                    continue;
                }
                clear_filled_coverage_locked(f);
                fi.pool_freed |= kPoolPunching; // arena maps/binds wait on this until discard finishes
                ++fi.snapshot_readers;          // storage/host writers wait on this until the frames are discarded
                punch.emplace_back(f, fi.pool_alloc_epoch);
            }
        }

        if (!punch.empty()) {
            if (punch_hook)
                punch_hook();

            const DiscardRunResult res = punch_frame_runs_unlocked(punch);

            {
                StateLockGuard lk(state_mu);
                for (const auto& [f, epoch] : punch) {
                    (void)epoch;
                    FrameInfo& fi = frames[f];
                    fi.pool_freed = 0;
                    if (fi.snapshot_readers > 0)
                        --fi.snapshot_readers;
                }
                st.dead_pool_punched_frames += res.frames;
                st.dead_pool_punch_calls += res.calls;
            }
            snapshot_cv.notify_all();
        }
        if (all_pinned) {
            host::mem::unpin_frames(fids.data(), fids.size());
        } else {
            size_t n_pinned = 0;
            for (size_t i = 0; i < count; ++i)
                if (pinned[i])
                    fids[n_pinned++] = fids[i];
            if (n_pinned)
                host::mem::unpin_frames(fids.data(), n_pinned);
        }
    }
    entries.clear();
}

void GpuMemory::Impl::reclaim_aged_dead_pool_frames_unlocked() {
    if (!ready.load(std::memory_order_acquire))
        return;
    std::vector<DeadPoolEntry> entries;
    bool has_entries = false;
    {
        StateLockGuard lk(state_mu);
        drain_pool_free_provenance_locked();
        has_entries = take_aged_dead_pool_frames_locked(entries);
    }
    drain_pending_offlock_reclaim_unlocked();
    if (!has_entries)
        return;
    reclaim_dead_pool_frames_unlocked(entries);
}

void GpuMemory::Impl::start_dead_pool_worker() {
    ensure_dp_atfork_registered();
    host::os::CheckedLockGuard afk(g_dp_atfork_mu);
    host::os::CheckedLockGuard lk(dead_pool_mu);
    const uint32_t me = os::process_id();
    if (dead_pool_shutdown || (dead_pool_running && dead_pool_pid.load(std::memory_order_relaxed) == me))
        return;
    dead_pool_stop = false;
    dead_pool_wake = false;
    dead_pool_inflight = false;
    dead_pool_thread = {};
    auto entry = +[](void* arg) { static_cast<GpuMemory::Impl*>(arg)->dead_pool_worker_loop(); };
    const int rc = os::start_joinable_thread(dead_pool_thread, entry, this);
    if (rc != 0)
        stop("gfx/memory: failed to start dead-pool reclaim worker (rc=%d)", rc);
    dead_pool_running = true;
    dead_pool_pid.store(me, std::memory_order_release);
    if (std::find(g_dp_atfork_impls.begin(), g_dp_atfork_impls.end(), this) == g_dp_atfork_impls.end())
        g_dp_atfork_impls.push_back(this);
}

void GpuMemory::Impl::stop_dead_pool_worker() {
    if (dead_pool_pid.load(std::memory_order_acquire) != os::process_id()) {
        host::os::CheckedLockGuard lk(dead_pool_mu);
        dead_pool_shutdown = true;
        return; // forked child or worker never started
    }
    os::JoinableThread worker;
    {
        host::os::CheckedLockGuard lk(dead_pool_mu);
        dead_pool_shutdown = true;
        dead_pool_stop = true;
        if (dead_pool_running)
            worker = dead_pool_thread;
        dead_pool_running = false;
        dead_pool_thread = {};
        dead_pool_pid.store(0, std::memory_order_release);
        dead_pool_cv.notify_all();
    }
    os::join_thread(worker);
    {
        host::os::CheckedLockGuard afk(g_dp_atfork_mu);
        g_dp_atfork_impls.erase(std::remove(g_dp_atfork_impls.begin(), g_dp_atfork_impls.end(), this),
                                g_dp_atfork_impls.end());
    }
    {
        host::os::CheckedLockGuard lk(dead_pool_mu);
        dead_pool_wake = false;
        dead_pool_inflight = false;
        dead_pool_done_cv.notify_all();
    }
}

void GpuMemory::Impl::dead_pool_atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS {
    host::os::CheckedUniqueLock lk(dead_pool_mu);
    if (dead_pool_running)
        lk.wait(dead_pool_done_cv, [&]() HOST_REQUIRES(dead_pool_mu) { return !dead_pool_inflight; });
    (void)lk.native().release(); // keep dead_pool_mu locked across fork()
}

void GpuMemory::Impl::dead_pool_atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS {
    dead_pool_mu.unlock();
}

void GpuMemory::Impl::dead_pool_atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS {
    dead_pool_running = false;
    dead_pool_inflight = false;
    dead_pool_wake = false;
    dead_pool_thread = {}; // the parent's thread: dropped, never joined
    dead_pool_pid.store(0, std::memory_order_release);
    dead_pool_mu.unlock();
}

void GpuMemory::Impl::dead_pool_worker_loop() {
    for (;;) {
        {
            host::os::CheckedUniqueLock lk(dead_pool_mu);
            for (;;) {
                if (dead_pool_stop)
                    return;
                if (dead_pool_wake) {
                    dead_pool_wake = false;
                    break;
                }
                const bool has_pending =
                    ready.load(std::memory_order_acquire) &&
                    (dead_pool_queued_count.load(std::memory_order_acquire) > 0 || !pool_free_ring.empty());
                if (has_pending) {
                    const uint64_t wait_ms = std::clamp<uint64_t>(
                        dead_pool_min_age_ns.load(std::memory_order_relaxed) / 4'000'000ull, 10ull, 250ull);
                    lk.wait_for(dead_pool_cv, std::chrono::milliseconds(wait_ms),
                                [&]() HOST_REQUIRES(dead_pool_mu) { return dead_pool_stop || dead_pool_wake; });
                    if (dead_pool_stop)
                        return;
                    dead_pool_wake = false;
                    break;
                }
                lk.wait(dead_pool_cv, [&]() HOST_REQUIRES(dead_pool_mu) { return dead_pool_stop || dead_pool_wake; });
            }
            dead_pool_inflight = true;
        }
        reclaim_aged_dead_pool_frames_unlocked();
        {
            host::os::CheckedLockGuard lk(dead_pool_mu);
            dead_pool_inflight = false;
            dead_pool_done_cv.notify_all();
        }
    }
}

void GpuMemory::Impl::schedule_dead_pool_reclaim_unlocked(bool force) {
    if (!ready.load(std::memory_order_acquire))
        return;
    const uint64_t queued = dead_pool_queued_count.load(std::memory_order_acquire);
    const size_t ring_sz = pool_free_ring.size_approx();
    const bool has_work = queued > 0 || ring_sz > 0;
    if (!force && !has_work)
        return;
    const bool urgent = force || queued >= kDeadPoolWatermarkFrames || ring_sz >= PoolFreeRing::kCap / 2 ||
                        dead_pool_min_age_ns.load(std::memory_order_relaxed) == 0;
    if (!urgent) {
        const uint64_t now = now_ns();
        const uint64_t last = dead_pool_last_wake_ns.load(std::memory_order_relaxed);
        if (now > last && now - last < kDeadPoolWakeIntervalNs)
            return;
        dead_pool_last_wake_ns.store(now, std::memory_order_relaxed);
    }
    if (dead_pool_pid.load(std::memory_order_acquire) != os::process_id())
        return; // worker only runs in the owning process (started in initialize)
    {
        host::os::CheckedLockGuard lk(dead_pool_mu);
        if (!dead_pool_running || dead_pool_stop)
            return;
        dead_pool_wake = true;
    }
    dead_pool_cv.notify_one();
}

void GpuMemory::set_dead_pool_min_age_for_test(uint64_t ns) {
    impl_->dead_pool_min_age_ns.store(ns, std::memory_order_release);
}

void GpuMemory::set_dead_pool_punch_hook_for_test(std::function<void()> fn) {
    StateLockGuard lk(impl_->state_mu);
    impl_->dead_pool_punch_hook = std::move(fn);
}

void GpuMemory::wait_dead_pool_idle_for_test() {
    Impl& m = *impl_;
    if (m.ready.load(std::memory_order_acquire))
        m.start_dead_pool_worker();
    host::os::CheckedUniqueLock lk(m.dead_pool_mu);
    if (!m.dead_pool_running || m.dead_pool_stop || m.dead_pool_pid.load(std::memory_order_acquire) != os::process_id())
        return;
    m.dead_pool_wake = true;
    m.dead_pool_cv.notify_one();
    lk.wait(m.dead_pool_done_cv, [&]() HOST_REQUIRES(m.dead_pool_mu) {
        return m.dead_pool_stop || !m.dead_pool_running || (!m.dead_pool_wake && !m.dead_pool_inflight);
    });
}

} // namespace host::gfx::memory
