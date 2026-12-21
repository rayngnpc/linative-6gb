// Frame coherence & reader/writer leases: storage lease release, CPU writer admission, host write tokens
// (host_write_begin/end with direct ArenaHeap commit), CopyBackLease stub, and card_writes handoff.

#include "gfx/memory/gpu_memory_internal.h"
#include "os/thread.h"

namespace host::gfx::memory {

void GpuMemory::Impl::release_leases() {
    std::vector<uint64_t> ids;
    {
        StateMuTagScope tag(StateMuHolder::ReleaseLeases);
        StateLockGuard lk(state_mu);
        ids.swap(to_unpin);
        st.leases_released += ids.size();
    }
    if (!ids.empty())
        host::mem::unpin_frames(ids.data(), ids.size());
    drain_pending_unpins_unlocked();
}

std::function<void(host::mem::WritableAdmission&)> GpuMemory::Impl::make_pre_map_writable_hook() {
    return [this](host::mem::WritableAdmission& guard) {
        const std::span<const uint64_t> ids = guard.frames;
        const std::span<const uint64_t> ro_ids = guard.read_only_frames;
        StateMuTagScope tag(StateMuHolder::PreMapWritable);
        StateLockGuard lk(state_mu);
        bool conflict = false;
        for (auto id : ids) {
            auto f = static_cast<uint32_t>(host::mem::frame_index(id));
            ++frames[f].pending_writable_maps;
            conflict |= frames[f].detile_prepared || submitted_leases.contains(f) || frames[f].snapshot_readers > 0;
        }
        for (auto id : ro_ids) {
            auto f = static_cast<uint32_t>(host::mem::frame_index(id));
            ++frames[f].pending_ro_maps;
        }
        if (conflict)
            guard.wait = [this, ids] {
                StateMuTagScope wtag(StateMuHolder::PreMapWritable);
                StateLock lk(state_mu);
                uint64_t observed = 0;
                for (auto id : ids) {
                    const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(id));
                    wait_detile_writer(lk, f, observed);
                    if (frames[f].snapshot_readers > 0)
                        snapshot_cv.wait(lk, [&] { return frames[f].snapshot_readers == 0; });
                }
            };
        if (!ids.empty() || !ro_ids.empty())
            guard.finish = [this, ids, ro_ids] {
                StateMuTagScope ftag(StateMuHolder::PreMapWritable);
                StateLockGuard flk(state_mu);
                for (auto id : ids)
                    --frames[host::mem::frame_index(id)].pending_writable_maps;
                for (auto id : ro_ids)
                    --frames[host::mem::frame_index(id)].pending_ro_maps;
            };
    };
}

uint64_t GpuMemory::arena_live_token_snapshot() const noexcept {
    return impl_ ? impl_->arena_heap.live_token_snapshot() : 0ull;
}

void GpuMemory::note_exclusive_streamed_texture(uint64_t va, uint64_t bytes, uint64_t max_live_token_exclusive) {
    if (!bytes)
        return;
    impl_->arena_heap.release_exclusive_texture_chunks(va, bytes, max_live_token_exclusive);
}
void GpuMemory::unnote_exclusive_streamed_texture(uint64_t, uint64_t) {}
void GpuMemory::prepare_card_write_destinations(std::span<const std::pair<uint64_t, uint64_t>>) {}

struct CopyBackLease::State {
    struct PoolSlice {
        size_t run_idx = 0;
        uint32_t run_off = 0;
        uint32_t frame = 0;
        uint32_t frame_off = 0;
        uint32_t bytes = 0;
    };
    struct FallbackSlice {
        uint64_t dst_off = 0;
        uint32_t frame = 0;
        uint32_t frame_off = 0;
        uint32_t bytes = 0;
    };
    GpuMemory::Impl* m = nullptr;
    std::vector<uint64_t> frames;
    std::shared_ptr<HostStagingSlabPool> pool;
    std::vector<StagingRun> pool_runs;
    std::vector<PoolSlice> pool_slices;
    uint64_t pool_live_bytes = 0;
    VkBuffer fallback_buffer = VK_NULL_HANDLE;
    VkDeviceMemory fallback_memory = VK_NULL_HANDLE;
    uint8_t* fallback_ptr = nullptr;
    std::vector<FallbackSlice> fallback_slices;
    std::atomic<bool> completed{false};

    ~State() {
        if (pool) {
            for (const StagingRun& r : pool_runs)
                pool->free_run(StagingClient::CopyBack, r);
            if (m && pool_live_bytes)
                m->copy_back_pool_live_bytes_atomic.fetch_sub(pool_live_bytes, std::memory_order_relaxed);
        }
        if (m && (fallback_buffer || fallback_memory)) {
            if (fallback_ptr && fallback_memory) {
                vkUnmapMemory(m->ctx.device, fallback_memory);
                fallback_ptr = nullptr;
            }
            m->card.free_async(fallback_memory, fallback_buffer);
            fallback_memory = VK_NULL_HANDLE;
            fallback_buffer = VK_NULL_HANDLE;
        }
        if (!frames.empty())
            host::mem::unpin_frames(frames.data(), frames.size());
    }
};

CopyBackLease::CopyBackLease(std::unique_ptr<State> state) : state_(std::move(state)) {}
CopyBackLease::~CopyBackLease() = default;

bool CopyBackLease::is_pool_backed() const noexcept {
    return state_ && state_->pool != nullptr;
}

void CopyBackLease::mark_submitted() {
    if (state_)
        state_->completed.store(false, std::memory_order_release);
}

void CopyBackLease::complete_to_host() {
    if (!state_ || !state_->m || (!state_->pool && !state_->fallback_ptr))
        return;
    if (state_->completed.exchange(true, std::memory_order_acq_rel))
        return;
    GpuMemory::Impl& m = *state_->m;
    if (state_->pool) {
        for (const auto& sl : state_->pool_slices) {
            const StagingRun& run = state_->pool_runs[sl.run_idx];
            if (!run.host_ptr || !sl.bytes)
                continue;
            std::memcpy(m.view + static_cast<uint64_t>(sl.frame) * kPage + sl.frame_off, run.host_ptr + sl.run_off,
                        sl.bytes);
        }
    } else if (state_->fallback_ptr) {
        for (const auto& sl : state_->fallback_slices) {
            if (!sl.bytes)
                continue;
            std::memcpy(m.view + static_cast<uint64_t>(sl.frame) * kPage + sl.frame_off,
                        state_->fallback_ptr + sl.dst_off, sl.bytes);
        }
    }
}

std::shared_ptr<CopyBackLease> GpuMemory::record_copy_back(VkCommandBuffer cmd, uint64_t va, uint64_t bytes) {
    Impl& m = *impl_;
    auto state = std::make_unique<CopyBackLease::State>();
    struct PageCopy {
        uint64_t lo = 0;
        uint32_t frame = 0;
        uint32_t frame_off = 0;
        uint32_t len = 0;
        VkBuffer src_buf = VK_NULL_HANDLE;
        uint64_t src_off = 0;
    };
    std::vector<PageCopy> copies;
    std::vector<uint64_t> ids;
    std::shared_ptr<HostStagingSlabPool> pool;
    uint64_t planned_bytes = 0;
    {
        StateMuTagScope tag(StateMuHolder::CopyBack);
        StateLock lk(m.state_mu);
        RegionState* rs = bytes ? m.lookup(va) : nullptr;
        if (!rs || rs->dead || !rs->cls.arena_alias || rs->bound.empty())
            return {};
        pool = m.staging_pool;
        if (!pool)
            return {};
        const uint64_t end = va + std::min(bytes, rs->size - (va - rs->base));
        const uint64_t first = (va - rs->base) / kPage;
        const uint64_t last = (end - rs->base + kPage - 1) / kPage;
        for (uint64_t p = first; p < last; ++p) {
            const uint32_t f = p < rs->bound.size() ? rs->bound[p] : 0;
            if (!f)
                continue;
            const uint64_t page = rs->base + p * kPage;
            const uint64_t lo = std::max(va, page);
            const uint64_t hi = std::min(end, page + kPage);
            if (hi <= lo)
                continue;
            VkBuffer src_buf = VK_NULL_HANDLE;
            uint64_t src_off = 0;
            if (!m.lookup_copy_back_source_locked(lo, hi - lo, src_buf, src_off))
                continue;
            ids.push_back(host::mem::frame_id(f));
            copies.push_back(
                PageCopy{lo, f, static_cast<uint32_t>(lo - page), static_cast<uint32_t>(hi - lo), src_buf, src_off});
            planned_bytes += (hi - lo);
        }
    }
    if (copies.empty() || !planned_bytes)
        return {};
    if (!host::mem::retain_backing(ids.data(), ids.size()))
        return {};
    state->m = &m;
    state->frames = std::move(ids);

    const size_t pages_needed = static_cast<size_t>((planned_bytes + kStagingPageBytes - 1) / kStagingPageBytes);
    std::vector<StagingRun> runs;
    pool->alloc_scattered_pages(StagingClient::CopyBack, pages_needed, runs, /*beyond_cap=*/true);
    const bool use_pool = runs.size() == pages_needed;
    if (use_pool) {
        state->pool = std::move(pool);
        state->pool_runs = std::move(runs);
        state->pool_live_bytes = static_cast<uint64_t>(pages_needed) * kStagingPageBytes;
        m.copy_back_pool_live_bytes_atomic.fetch_add(state->pool_live_bytes, std::memory_order_relaxed);
    } else {
        for (const StagingRun& r : runs)
            pool->free_run(StagingClient::CopyBack, r);
        runs.clear();
        // Dedicated fallback host-visible buffer so staging-pool exhaustion never silently drops a copy-back.
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = planned_bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        m.card.share_between_queues(bi);
        VkBuffer fb_buf = VK_NULL_HANDLE;
        VkDeviceMemory fb_mem = VK_NULL_HANDLE;
        void* fb_map = nullptr;
        bool fb_ok = vkCreateBuffer(m.ctx.device, &bi, nullptr, &fb_buf) == VK_SUCCESS;
        if (fb_ok) {
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(m.ctx.device, fb_buf, &req);
            constexpr VkMemoryPropertyFlags kCoherent =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t mt = m.find_type(req.memoryTypeBits, kCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (mt == UINT32_MAX)
                mt = m.find_type(req.memoryTypeBits, kCoherent);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = mt;
            fb_ok = mt != UINT32_MAX && m.card.allocate(MemClass::Internal, ai, &fb_mem) == VK_SUCCESS &&
                    vkBindBufferMemory(m.ctx.device, fb_buf, fb_mem, 0) == VK_SUCCESS &&
                    vkMapMemory(m.ctx.device, fb_mem, 0, planned_bytes, 0, &fb_map) == VK_SUCCESS && fb_map != nullptr;
        }
        if (!fb_ok) {
            if (fb_buf)
                vkDestroyBuffer(m.ctx.device, fb_buf, nullptr);
            if (fb_mem)
                m.card.free(fb_mem);
            stop("record_copy_back: staging pool exhausted and dedicated fallback buffer allocation failed for "
                 "0x%llx (+0x%llx)",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(planned_bytes));
        }
        state->fallback_buffer = fb_buf;
        state->fallback_memory = fb_mem;
        state->fallback_ptr = static_cast<uint8_t*>(fb_map);
    }

    // Ensure prior GPU writes to ArenaHeap buffers are visible to transfer reads.
    VkMemoryBarrier2 pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    pre.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    pre.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    pre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.memoryBarrierCount = 1;
    pre_dep.pMemoryBarriers = &pre;
    vkCmdPipelineBarrier2(cmd, &pre_dep);

    if (use_pool) {
        size_t run_idx = 0;
        uint32_t run_off = 0;
        for (const PageCopy& pc : copies) {
            uint32_t rem = pc.len;
            uint32_t cur_off = 0;
            while (rem > 0) {
                const uint32_t avail = static_cast<uint32_t>(kStagingPageBytes - run_off);
                const uint32_t step = std::min(rem, avail);
                const StagingRun& run = state->pool_runs[run_idx];
                VkBufferCopy2 reg{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
                reg.srcOffset = pc.src_off + cur_off;
                reg.dstOffset = run.buf_offset + run_off;
                reg.size = step;
                VkCopyBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
                ci.srcBuffer = pc.src_buf;
                ci.dstBuffer = run.buffer;
                ci.regionCount = 1;
                ci.pRegions = &reg;
                vkCmdCopyBuffer2(cmd, &ci);
                state->pool_slices.push_back(
                    CopyBackLease::State::PoolSlice{run_idx, run_off, pc.frame, pc.frame_off + cur_off, step});
                rem -= step;
                cur_off += step;
                run_off += step;
                if (run_off == kStagingPageBytes) {
                    ++run_idx;
                    run_off = 0;
                }
            }
        }
    } else {
        uint64_t dst_off = 0;
        for (const PageCopy& pc : copies) {
            VkBufferCopy2 reg{VK_STRUCTURE_TYPE_BUFFER_COPY_2};
            reg.srcOffset = pc.src_off;
            reg.dstOffset = dst_off;
            reg.size = pc.len;
            VkCopyBufferInfo2 ci{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2};
            ci.srcBuffer = pc.src_buf;
            ci.dstBuffer = state->fallback_buffer;
            ci.regionCount = 1;
            ci.pRegions = &reg;
            vkCmdCopyBuffer2(cmd, &ci);
            state->fallback_slices.push_back(
                CopyBackLease::State::FallbackSlice{dst_off, pc.frame, pc.frame_off, pc.len});
            dst_off += pc.len;
        }
    }

    VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    post.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    post.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.memoryBarrierCount = 1;
    post_dep.pMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &post_dep);

    {
        StateMuTagScope tag(StateMuHolder::CopyBack);
        StateLockGuard lk(m.state_mu);
        if (use_pool) {
            ++m.st.copy_back_pool_calls;
            m.st.copy_back_pool_bytes += planned_bytes;
        }
        m.st.copy_back_bytes += planned_bytes;
    }
    return std::shared_ptr<CopyBackLease>(new CopyBackLease(std::move(state)));
}

// ---------------------------------------------------------------- host write tokens

bool GpuMemory::Impl::host_write_range_touches_table(uint64_t va, uint64_t bytes) const noexcept {
    if (!bytes || !ready.load(std::memory_order_acquire) || !table)
        return false;
    const uint64_t end = (va <= UINT64_MAX - bytes) ? (va + bytes) : UINT64_MAX;
    const uint64_t lo_t = std::max(va, kTableBase);
    const uint64_t hi_t = std::min(end, kTableEnd);
    if (lo_t >= hi_t)
        return false;
    LockfreeQueryGuard guard(*this);
    for (uint64_t page = lo_t & ~(kPage - 1); page < hi_t; page += kPage) {
        const uint32_t e = table[(page - kTableBase) / kPage].load(std::memory_order_seq_cst);
        if (!e)
            continue;
        RegionState* rs = states[(e & kSlotMask) - 1];
        if (!region_skips_host_write(rs))
            return true;
        if (rs && page >= rs->base && rs->size >= kPage && page < rs->base + rs->size) {
            const uint64_t rs_last = rs->base + rs->size - kPage;
            if (rs_last > page)
                page = rs_last;
        }
    }
    return false;
}

namespace {

uint64_t register_host_write_locked(GpuMemory::Impl& m, uint64_t va, uint64_t bytes, HostWriteSource src,
                                    size_t src_idx, bool checking_guard) HOST_REQUIRES(m.state_mu) {
    HostWrite hw{};
    hw.va = va;
    hw.bytes = bytes;
    hw.src = src;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : va + bytes;
    if (bytes) {
        for (uint64_t page = va & ~(kPage - 1); page < end;) {
            RegionState* rs = m.lookup(page);
            if (rs && !rs->dead && !rs->frames.empty()) {
                const uint64_t idx = (page - rs->base) / kPage;
                const uint32_t f = idx < rs->frames.size() ? rs->frames[idx] : 0;
                if (f) {
                    ++m.frames[f].host_writers;
                    m.note_frame_live_locked(f);
                    const uint64_t plo = std::max(va, page);
                    const uint64_t phi = std::min(end, page + kPage);
                    const uint16_t mask = host::storage::subpage_mask_for_span(plo - page, phi - plo);
                    hw.frames.push_back({f, mask, static_cast<uint32_t>(plo - page), static_cast<uint32_t>(phi - page),
                                         m.frames[f].gen});
                }
            }
            if (end - page <= kPage)
                break;
            page += kPage;
        }
    }
    // --checking: disarm PROT_READ and pin each 4 KiB page against concurrent note_guard_committed_locked re-arming
    // until host_write_end so kernel io_uring reads into guest VA never race into -EFAULT.
    if (checking_guard) {
        m.disarm_guard_range_locked(va, bytes);
        const uint64_t lo = va & ~(kSub - 1);
        const uint64_t hi =
            (end <= UINT64_MAX - (kSub - 1)) ? ((end + kSub - 1) & ~(kSub - 1)) : (UINT64_MAX & ~(kSub - 1));
        for (uint64_t p = lo; p < hi; p += kSub)
            ++m.guard_host_write_pins[p];
        hw.guard_pinned = (hi > lo);
    }
    ++m.st.host_writes;
    ++m.st.host_writes_by_source[src_idx];
    if (hw.frames.empty() && !hw.guard_pinned)
        return 0;
    const uint64_t tok = m.next_token++;
    m.host_writes.emplace(tok, std::move(hw));
    return tok;
}

bool close_host_write_locked(GpuMemory::Impl& m, uint64_t token, bool written, uint64_t fill_stamp, bool& woke_writer,
                             uint64_t& out_va, uint64_t& out_bytes) HOST_REQUIRES(m.state_mu) {
    auto it = m.host_writes.find(token);
    if (it == m.host_writes.end())
        return false;
    HostWrite hw = std::move(it->second);
    m.host_writes.erase(it);
    for (const auto& pg : hw.frames) {
        if (m.frames[pg.frame].host_writers > 0 && --m.frames[pg.frame].host_writers == 0)
            woke_writer = true;
        if (written && pg.gen == m.frames[pg.frame].gen) {
            m.record_filled_span_locked(pg.frame, pg.lo, pg.hi - pg.lo, pg.gen);
            m.frames[pg.frame].fill_origin |= 2u;
            __atomic_store_n(&m.frames[pg.frame].fill_ns, fill_stamp, __ATOMIC_RELEASE);
        }
    }
    if (hw.guard_pinned && hw.bytes) {
        const uint64_t end = (hw.bytes > UINT64_MAX - hw.va) ? UINT64_MAX : hw.va + hw.bytes;
        const uint64_t lo = hw.va & ~(kSub - 1);
        const uint64_t hi =
            (end <= UINT64_MAX - (kSub - 1)) ? ((end + kSub - 1) & ~(kSub - 1)) : (UINT64_MAX & ~(kSub - 1));
        for (uint64_t p = lo; p < hi; p += kSub) {
            auto pit = m.guard_host_write_pins.find(p);
            if (pit != m.guard_host_write_pins.end() && --pit->second == 0)
                m.guard_host_write_pins.erase(pit);
        }
    }
    if (written && hw.bytes) {
        RegionState* rs = m.lookup(hw.va);
        if (rs && !rs->dead && rs->cls.arena_cpu_view) {
            out_va = hw.va;
            out_bytes = hw.bytes;
            return true;
        }
    }
    return false;
}

} // namespace

uint64_t GpuMemory::Impl::host_write_begin_impl(GpuMemory&, uint64_t va, uint64_t bytes, HostWriteSource src,
                                                bool nonblocking, bool* would_block) {
    if (would_block)
        *would_block = false;
    const size_t src_idx = static_cast<size_t>(src) < Stats::kHostWriteSources ? static_cast<size_t>(src) : 0u;
    const bool checking_guard = __builtin_expect(opt.write_guard && guard::installed() && bytes, 0);
    if (!checking_guard && !host_write_range_touches_table(va, bytes)) {
        host_writes_fast_skipped[src_idx].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    StateMuTagScope tag(nonblocking ? StateMuHolder::TryHostWriteBegin : StateMuHolder::HostWriteBegin);
    if (nonblocking) {
        if (!state_mu.try_lock()) {
            // Bounded pause-only retry on transient state_mu contention (<= 20 us) so DStorage decode workers do not
            // bounce onto VaPublishTask + bounce_pool_ over a microsecond lock overlap; real detile/snapshot waits
            // still return would_block immediately once state_mu is acquired.
            constexpr uint64_t kNonblockingLockRetryNs = 20'000ull;
            const uint64_t rt0 = now_ns();
            const uint64_t deadline = rt0 + kNonblockingLockRetryNs;
            host_write_lock_retries.fetch_add(1, std::memory_order_relaxed);
            while (!state_mu.try_lock()) {
                const uint64_t now = now_ns();
                if (now >= deadline) {
                    const uint64_t retry_wait_ns = now - rt0;
                    state_mu.add_wait_ns(retry_wait_ns);
                    host_write_lock_retry_ns.fetch_add(retry_wait_ns, std::memory_order_relaxed);
                    if (would_block)
                        *would_block = true;
                    return 0;
                }
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
            const uint64_t retry_wait_ns = now_ns() - rt0;
            state_mu.add_wait_ns(retry_wait_ns);
            host_write_lock_retry_hits.fetch_add(1, std::memory_order_relaxed);
            host_write_lock_retry_ns.fetch_add(retry_wait_ns, std::memory_order_relaxed);
        }
    } else {
        state_mu.lock();
    }
    StateLock lk(state_mu, std::adopt_lock);

    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : va + bytes;
    uint64_t observed = 0;
    for (;;) {
        bool waited = false;
        if (bytes) {
            for (uint64_t page = va & ~(kPage - 1); page < end;) {
                RegionState* rs = lookup(page);
                if (rs && !rs->dead && !rs->frames.empty()) {
                    const uint64_t idx = (page - rs->base) / kPage;
                    const uint32_t f = idx < rs->frames.size() ? rs->frames[idx] : 0;
                    if (f && (has_active_detile_lease_locked(f) || frames[f].snapshot_readers > 0)) {
                        if (nonblocking) {
                            if (would_block)
                                *would_block = true;
                            return 0;
                        }
                        if (frames[f].snapshot_readers > 0) {
                            snapshot_cv.wait(lk, [&] { return frames[f].snapshot_readers == 0; });
                            waited = true;
                            break;
                        }
                        if (wait_detile_writer(lk, f, observed)) {
                            waited = true;
                            break;
                        }
                    }
                }
                if (end - page <= kPage)
                    break;
                page += kPage;
            }
        }
        if (!waited)
            break;
    }

    return register_host_write_locked(*this, va, bytes, src, src_idx, checking_guard);
}

uint64_t GpuMemory::host_write_begin(uint64_t va, uint64_t bytes, HostWriteSource src) {
    return impl_->host_write_begin_impl(*this, va, bytes, src, /*nonblocking=*/false, nullptr);
}

void GpuMemory::host_write_begin_batch(const HostWriteRange* ranges, uint64_t* out_tokens, size_t count,
                                       HostWriteSource src) {
    if (!count || !ranges || !out_tokens)
        return;
    Impl& m = *impl_;
    const size_t src_idx = static_cast<size_t>(src) < Stats::kHostWriteSources ? static_cast<size_t>(src) : 0u;
    const bool guard_on = __builtin_expect(m.opt.write_guard && guard::installed(), 0);

    constexpr size_t kInlineCap = 64;
    size_t active_stack[kInlineCap];
    std::vector<size_t> active_heap;
    size_t* active = active_stack;
    size_t active_count = 0;
    if (count > kInlineCap) {
        active_heap.resize(count);
        active = active_heap.data();
    }

    uint64_t fast_skipped = 0;
    for (size_t i = 0; i < count; ++i) {
        out_tokens[i] = 0;
        const bool checking_guard = guard_on && ranges[i].bytes != 0;
        if (!checking_guard && !m.host_write_range_touches_table(ranges[i].va, ranges[i].bytes)) {
            ++fast_skipped;
            continue;
        }
        active[active_count++] = i;
    }
    if (fast_skipped)
        m.host_writes_fast_skipped[src_idx].fetch_add(fast_skipped, std::memory_order_relaxed);
    if (active_count == 0)
        return;

    StateMuTagScope tag(StateMuHolder::HostWriteBegin);
    StateLock lk(m.state_mu);

    // Wait for any active detile lease or snapshot reader across all active ranges under this single lock acquisition
    // (dropping state_mu only if a frame actually needs a wait, then re-verifying all ranges before registering).
    uint64_t observed = 0;
    for (;;) {
        bool waited = false;
        for (size_t ai = 0; ai < active_count && !waited; ++ai) {
            const uint64_t va = ranges[active[ai]].va;
            const uint64_t bytes = ranges[active[ai]].bytes;
            if (!bytes)
                continue;
            const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : va + bytes;
            for (uint64_t page = va & ~(kPage - 1); page < end;) {
                RegionState* rs = m.lookup(page);
                if (rs && !rs->dead && !rs->frames.empty()) {
                    const uint64_t idx = (page - rs->base) / kPage;
                    const uint32_t f = idx < rs->frames.size() ? rs->frames[idx] : 0;
                    if (f && (m.has_active_detile_lease_locked(f) || m.frames[f].snapshot_readers > 0)) {
                        if (m.frames[f].snapshot_readers > 0) {
                            m.snapshot_cv.wait(lk, [&] { return m.frames[f].snapshot_readers == 0; });
                            waited = true;
                            break;
                        }
                        if (m.wait_detile_writer(lk, f, observed)) {
                            waited = true;
                            break;
                        }
                    }
                }
                if (end - page <= kPage)
                    break;
                page += kPage;
            }
        }
        if (!waited)
            break;
    }

    for (size_t ai = 0; ai < active_count; ++ai) {
        const size_t i = active[ai];
        const bool checking_guard = guard_on && ranges[i].bytes != 0;
        out_tokens[i] = register_host_write_locked(m, ranges[i].va, ranges[i].bytes, src, src_idx, checking_guard);
    }
}

uint64_t GpuMemory::try_host_write_begin(uint64_t va, uint64_t bytes, bool& would_block, HostWriteSource src) {
    return impl_->host_write_begin_impl(*this, va, bytes, src, /*nonblocking=*/true, &would_block);
}

std::string GpuMemory::wait_breakdown_summary() const {
    const Impl& m = *impl_;
    const uint64_t retry_n = m.host_write_lock_retries.load(std::memory_order_relaxed);
    const uint64_t retry_hits = m.host_write_lock_retry_hits.load(std::memory_order_relaxed);
    const uint64_t retry_ns = m.host_write_lock_retry_ns.load(std::memory_order_relaxed);
    char buf[160];
    std::snprintf(buf, sizeof buf, "resolver_waits=0 | host_write_waits=0 (try_retry=%llu/%llu %.2f ms)",
                  static_cast<unsigned long long>(retry_hits), static_cast<unsigned long long>(retry_n),
                  retry_ns / 1e6);
    return buf;
}

void GpuMemory::host_write_end(uint64_t token, bool written) {
    if (token == 0)
        return;
    host_write_end_batch(&token, 1, written);
}

void GpuMemory::host_write_end_batch(const uint64_t* tokens, size_t count, bool written) {
    if (!tokens || !count)
        return;
    bool any_nonzero = false;
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] != 0) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero)
        return;

    Impl& m = *impl_;
    constexpr size_t kInlineCap = 64;
    struct PendingCommit {
        uint64_t va = 0;
        uint64_t bytes = 0;
    };
    PendingCommit commits_stack[kInlineCap];
    std::vector<PendingCommit> commits_heap;
    PendingCommit* commits = commits_stack;
    size_t commit_count = 0;
    if (count > kInlineCap) {
        commits_heap.resize(count);
        commits = commits_heap.data();
    }

    const uint64_t fill_stamp = written ? now_ns() : 0;
    {
        StateMuTagScope tag(StateMuHolder::HostWriteEnd);
        StateLockGuard lk(m.state_mu);
        bool woke_writer = false;
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] == 0)
                continue;
            uint64_t cva = 0, cbytes = 0;
            if (close_host_write_locked(m, tokens[i], written, fill_stamp, woke_writer, cva, cbytes)) {
                commits[commit_count++] = {cva, cbytes};
            }
        }
        if (woke_writer)
            m.snapshot_cv.notify_all();
    }

    if (commit_count == 0)
        return;

    for (size_t i = 0; i < commit_count; ++i) {
        m.arena_heap.commit_span(commits[i].va, reinterpret_cast<const void*>(commits[i].va), commits[i].bytes,
                                 /*bvh_host_only=*/false);
    }
}

void GpuMemory::card_writes(uint64_t va, uint64_t bytes) {
    if (!bytes)
        return;
    const std::pair<uint64_t, uint64_t> r{va, bytes};
    card_writes(&r, 1, {});
}

void GpuMemory::card_writes(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                            const std::function<void()>& submit) {
    if (submit)
        submit();
    if (!ranges || !count)
        return;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t va = ranges[i].first;
        const uint64_t bytes = ranges[i].second;
        if (!bytes)
            continue;
        RegionState* rs = m.lookup(va);
        if (!rs || rs->dead || !rs->cls.arena_alias || rs->bound.empty())
            continue;
        const uint64_t end = va + std::min(bytes, rs->size - (va - rs->base));
        const uint64_t p0 = (va - rs->base) / kPage;
        const uint64_t p1 = std::min<uint64_t>(rs->bound.size(), (end - rs->base + kPage - 1) / kPage);
        for (uint64_t p = p0; p < p1; ++p) {
            if (const uint32_t f = rs->bound[p])
                m.frames[f].gpu_dirty = 1;
        }
    }
}

} // namespace host::gfx::memory
