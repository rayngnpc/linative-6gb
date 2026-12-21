// Direct commit-copy event publication (ArenaHeap + FrameArena suffix) and Bink video plane publication.

#include "gfx/memory/gpu_memory_internal.h"

namespace host::gfx::memory {

void GpuMemory::Impl::drain_event_retirements_locked() {
    const uint64_t ov = retire_queue.overflows.load(std::memory_order_acquire);
    if (__builtin_expect(ov != 0, 0))
        stop_why("retire_queue_overflow",
                 "event retirement queue overflowed (%llu dropped retirements; capacity %zu): successor write tracking "
                 "cannot be trusted",
                 static_cast<unsigned long long>(ov), LockFreeRetireQueue::kCap);
}

const char* event_source_name(EventSource src) {
    switch (src) {
    case EventSource::PlacedChunks:
        return "placed_chunks";
    case EventSource::ExplicitWriteback:
        return "explicit_writeback";
    case EventSource::VideoDecode:
        return "video_decode";
    case EventSource::VirtualPlaced:
        return "virtual_placed";
    }
    return "unknown";
}

uint64_t GpuMemory::next_event_seq() noexcept {
    return host::gfx::memory::next_event_seq();
}

void GpuMemory::retire_event_range_lockfree(uint64_t cpu_va, uint64_t bytes, uint64_t /*seq*/) noexcept {
    if (!bytes)
        return;
    Impl& m = *impl_;
    // Retire the freed sub-interval in ArenaHeap (preserving sibling subpages on the same 64 KiB SubpagePage)
    // so a new occupant fences behind in-flight GPU readers before overwriting those bytes.
    m.arena_heap.retire_subrange(cpu_va, bytes);
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        m.emit_mem_watch_hit_impl(MemWatchKind::Unmap, cpu_va, bytes, -1, 0, 0, "retire_subrange", nullptr, 0, nullptr,
                                  false);
    }
    const bool checking = m.write_guard_atomic.load(std::memory_order_relaxed) && guard::installed();
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(cpu_va);
    if (rs && !rs->dead && !rs->frames.empty()) {
        const uint64_t end = std::min(cpu_va + bytes, rs->base + rs->size);
        for (uint64_t cur = cpu_va; cur < end;) {
            const uint64_t p = (cur - rs->base) / kPage;
            const uint64_t page_va = rs->base + p * kPage;
            const uint32_t off = static_cast<uint32_t>(cur - page_va);
            const uint32_t step = static_cast<uint32_t>(std::min(end - cur, page_va + kPage - cur));
            const uint32_t f = p < rs->frames.size() ? rs->frames[p] : 0;
            if (f)
                m.clear_filled_span_locked(f, off, step, m.frames[f].gen);
            cur += step;
        }
    }
    if (checking) {
        const uint64_t lo = cpu_va & ~(kSub - 1);
        const uint64_t hi = (cpu_va + bytes + kSub - 1) & ~(kSub - 1);
        m.check_guard_uncommitted_locked(lo, hi, "subpage retire");
        // Only disarm/forget 4 KiB pages completely contained inside [cpu_va, cpu_va + bytes)
        // so sibling sub-chunks sharing a 4 KiB page keep their write-guard protection.
        const uint64_t full_lo = (cpu_va + kSub - 1) & ~(kSub - 1);
        const uint64_t full_hi = (cpu_va + bytes) & ~(kSub - 1);
        if (full_lo < full_hi) {
            guard::set_level(full_lo, (full_hi - full_lo) / kSub, guard::Level::ReadWrite);
            guard::forget_pages(full_lo, (full_hi - full_lo) / kSub);
            m.forget_guard_committed_pages_locked(full_lo, full_hi);
        }
    }
}

void GpuMemory::publish_event_spans(const EventPublishSpan* spans, size_t count, EventSource source,
                                    EventTrackPolicy policy, uint64_t caller_pc, uint64_t /*seq*/,
                                    const char* /*origin_label*/) {
    if (!spans || !count)
        return;
    Impl& m = *impl_;
    const bool bvh_host_only = (policy == EventTrackPolicy::HostOnly);
    std::vector<std::pair<uint64_t, uint64_t>> guard_committed;
    const bool checking = m.write_guard_atomic.load(std::memory_order_relaxed) && guard::installed();
    uint64_t pub_spans = 0;
    uint64_t pub_bytes = 0;

    for (size_t i = 0; i < count; ++i) {
        const EventPublishSpan& sp = spans[i];
        if (!sp.bytes)
            continue;
        if (source == EventSource::ExplicitWriteback && m.frame_suffix_may_overlap_fast(sp.cpu_va, sp.bytes) &&
            m.commit_frame_arena_suffix_lockfree(sp.cpu_va, sp.bytes, caller_pc))
            continue;
        if (__builtin_expect(!m.arena_heap.may_touch_alias_lockfree(sp.cpu_va, sp.bytes), 1))
            continue;
        uint64_t gpu_va = 0, copied_bytes = 0;
        const void* src_ptr = bvh_host_only ? nullptr : reinterpret_cast<const void*>(sp.cpu_va);
        if (m.arena_heap.commit_span(sp.cpu_va, src_ptr, sp.bytes, bvh_host_only, &gpu_va, &copied_bytes)) {
            if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
                m.emit_mem_watch_hit_impl(MemWatchKind::Commit, sp.cpu_va, sp.bytes, -1, 0, 0,
                                          event_source_name(source), nullptr, caller_pc, src_ptr, false);
            }
            ++pub_spans;
            pub_bytes += sp.bytes;
            if (!bvh_host_only && checking && copied_bytes && source != EventSource::VirtualPlaced)
                guard_committed.emplace_back(sp.cpu_va, sp.bytes);
            continue;
        }
    }
    if (pub_spans || !guard_committed.empty()) {
        StateLockGuard lk(m.state_mu);
        if (bvh_host_only) {
            m.st.placed_host_only_bytes_avoided += pub_bytes;
        } else if (pub_bytes) {
            m.st.upload_bytes += pub_bytes;
            UploadSource us = UploadSource::Other;
            switch (source) {
            case EventSource::PlacedChunks:
                us = UploadSource::PlacedChunks;
                break;
            case EventSource::ExplicitWriteback:
                us = UploadSource::ExplicitWriteback;
                break;
            case EventSource::VideoDecode:
                us = UploadSource::VideoDecode;
                break;
            case EventSource::VirtualPlaced:
                us = UploadSource::Other;
                break;
            }
            m.st.upload_bytes_by_source[static_cast<size_t>(us)] += pub_bytes;
        }
        for (size_t i = 0; i < count; ++i) {
            const EventPublishSpan& sp = spans[i];
            if (!sp.bytes)
                continue;
            RegionState* rs = m.lookup(sp.cpu_va);
            if (!rs || rs->dead || !rs->cls.arena_cpu_view || rs->frames.empty())
                continue;
            const uint64_t end = std::min(sp.cpu_va + sp.bytes, rs->base + rs->size);
            for (uint64_t cur = sp.cpu_va; cur < end;) {
                const uint64_t p = (cur - rs->base) / kPage;
                const uint64_t page_va = rs->base + p * kPage;
                const uint32_t off = static_cast<uint32_t>(cur - page_va);
                const uint32_t step = static_cast<uint32_t>(std::min(end - cur, page_va + kPage - cur));
                const uint32_t f = p < rs->frames.size() ? rs->frames[p] : 0;
                if (f)
                    m.record_filled_span_locked(f, off, step, m.frames[f].gen);
                cur += step;
            }
        }
        for (auto [cva, cbytes] : guard_committed)
            m.note_guard_committed_locked(cva, cbytes);
    }
}

void GpuMemory::publish_event_bytes(uint64_t cpu_va, uint64_t bytes, EventSource source, EventTrackPolicy policy,
                                    uint64_t caller_pc, uint64_t /*seq*/, const char* /*origin_label*/) {
    if (__builtin_expect(!bytes, 0))
        return;
    Impl& m = *impl_;
    if (source == EventSource::ExplicitWriteback && m.frame_suffix_may_overlap_fast(cpu_va, bytes) &&
        m.commit_frame_arena_suffix_lockfree(cpu_va, bytes, caller_pc))
        return;
    if (__builtin_expect(!m.arena_heap.may_touch_alias_lockfree(cpu_va, bytes), 1))
        return;
    const bool bvh_host_only = (policy == EventTrackPolicy::HostOnly);
    uint64_t gpu_va = 0, copied_bytes = 0;
    const void* src_ptr = bvh_host_only ? nullptr : reinterpret_cast<const void*>(cpu_va);
    if (!m.arena_heap.commit_span(cpu_va, src_ptr, bytes, bvh_host_only, &gpu_va, &copied_bytes))
        return;
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        m.emit_mem_watch_hit_impl(MemWatchKind::Commit, cpu_va, bytes, -1, 0, 0, event_source_name(source), nullptr,
                                  caller_pc, src_ptr, false);
    }
    const bool checking = m.write_guard_atomic.load(std::memory_order_relaxed) && guard::installed();
    StateLockGuard lk(m.state_mu);
    if (bvh_host_only) {
        m.st.placed_host_only_bytes_avoided += bytes;
    } else {
        m.st.upload_bytes += bytes;
        UploadSource us = UploadSource::Other;
        switch (source) {
        case EventSource::PlacedChunks:
            us = UploadSource::PlacedChunks;
            break;
        case EventSource::ExplicitWriteback:
            us = UploadSource::ExplicitWriteback;
            break;
        case EventSource::VideoDecode:
            us = UploadSource::VideoDecode;
            break;
        case EventSource::VirtualPlaced:
            us = UploadSource::Other;
            break;
        }
        m.st.upload_bytes_by_source[static_cast<size_t>(us)] += bytes;
    }
    RegionState* rs = m.lookup(cpu_va);
    if (rs && !rs->dead && rs->cls.arena_cpu_view && !rs->frames.empty()) {
        const uint64_t end = std::min(cpu_va + bytes, rs->base + rs->size);
        for (uint64_t cur = cpu_va; cur < end;) {
            const uint64_t p = (cur - rs->base) / kPage;
            const uint64_t page_va = rs->base + p * kPage;
            const uint32_t off = static_cast<uint32_t>(cur - page_va);
            const uint32_t step = static_cast<uint32_t>(std::min(end - cur, page_va + kPage - cur));
            const uint32_t f = p < rs->frames.size() ? rs->frames[p] : 0;
            if (f)
                m.record_filled_span_locked(f, off, step, m.frames[f].gen);
            cur += step;
        }
    }
    if (!bvh_host_only && checking && copied_bytes && source != EventSource::VirtualPlaced)
        m.note_guard_committed_locked(cpu_va, bytes);
}

void GpuMemory::note_virtual_placed_spans(const EventPublishSpan*, size_t, uint64_t, uint64_t, const char*) {}

} // namespace host::gfx::memory
