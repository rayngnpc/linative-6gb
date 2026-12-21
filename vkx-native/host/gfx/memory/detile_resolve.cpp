// DetileReadLease, DetileSnapshotArena, placement coverage queries, and detile page resolution via ArenaHeap.

#include "gfx/memory/gpu_memory_internal.h"

#include <cinttypes>

namespace host::gfx::memory {

// ---------------------------------------------------------------- DetileReadLease & detile page resolution

struct DetileSnapshotArena {
    struct Slot {
        uint8_t* map;
        VkDeviceAddress bda;
        uint32_t slab, page;
    };
    std::shared_ptr<HostStagingSlabPool> pool;

    explicit DetileSnapshotArena(std::shared_ptr<HostStagingSlabPool> p) : pool(std::move(p)) {}
    size_t acquire_more(size_t wanted, std::vector<Slot>& out, bool beyond_cap = false) {
        if (!wanted || !pool)
            return 0;
        std::vector<StagingRun> runs;
        const size_t got = pool->alloc_scattered_pages(StagingClient::Detile, wanted, runs, beyond_cap);
        out.reserve(out.size() + got);
        for (const StagingRun& run : runs)
            out.push_back({run.host_ptr, run.bda, run.slab, run.first_page});
        return got;
    }
    void release(std::span<const Slot> slots) {
        for (const Slot& slot : slots)
            pool->free_page(StagingClient::Detile, slot.slab, slot.page);
    }
};

void GpuMemory::Impl::release_detile_snapshots() {
    std::shared_ptr<DetileSnapshotArena> dropped;
    {
        StateLockGuard lk(state_mu);
        dropped = std::move(detile_snapshots);
    }
}

void GpuMemory::Impl::erase_video_snapshot_locked(uint32_t f,
                                                  std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped) {
    if (f)
        ++frames[f].video_snapshot_seq;
    if (__builtin_expect(video_snapshots.empty(), 1))
        return;
    const auto it = video_snapshots.find(f);
    if (it == video_snapshots.end())
        return;
    queue_video_snapshot_drop_locked(std::move(it->second), out_dropped);
    video_snapshots.erase(it);
}

void GpuMemory::Impl::clear_video_snapshots_locked(std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped) {
    if (video_snapshots.empty())
        return;
    for (auto& [f, snap] : video_snapshots) {
        if (f)
            ++frames[f].video_snapshot_seq;
        queue_video_snapshot_drop_locked(std::move(snap), out_dropped);
    }
    video_snapshots.clear();
}

struct DetileReadLease::State {
    GpuMemory::Impl& m;
    std::vector<uint64_t> held;
    std::vector<uint32_t> reads;
    std::shared_ptr<DetileSnapshotArena> snapshots;
    std::vector<DetileSnapshotArena::Slot> slots;
    std::vector<std::shared_ptr<VideoPublishSnapshot>> video_snapshots;
    uint64_t serial = 0;

    explicit State(GpuMemory::Impl& impl) : m(impl) {}

    void release_snapshot_slots() {
        if (snapshots) {
            snapshots->release(slots);
            slots.clear();
            snapshots.reset();
        }
    }

    ~State() {
        release_snapshot_slots();
        video_snapshots.clear();
        if (!reads.empty()) {
            StateLockGuard lk(m.state_mu);
            for (auto f : reads) {
                if (!serial) {
                    --m.frames[f].detile_prepared;
                } else {
                    auto [lo, hi] = m.submitted_leases.equal_range(f);
                    auto it = std::find_if(lo, hi, [&](auto& e) { return e.second == serial; });
                    if (it != hi)
                        m.submitted_leases.erase(it);
                }
            }
            m.detile_cv.notify_all();
        }
        if (!held.empty())
            host::mem::unpin_frames(held.data(), held.size());
    }
};

DetileReadLease::DetileReadLease(std::unique_ptr<State> state) : state_(std::move(state)) {}
DetileReadLease::~DetileReadLease() = default;

bool DetileReadLease::has_host_reads() const {
    return state_ && !state_->reads.empty();
}

void DetileReadLease::mark_submitted(uint64_t serial) {
    auto& s = *state_;
    StateLockGuard lk(s.m.state_mu);
    if (!serial || s.serial)
        stop("invalid detile submission serial");
    s.serial = serial;
    for (auto f : s.reads) {
        --s.m.frames[f].detile_prepared;
        s.m.submitted_leases.emplace(f, serial);
    }
    if (!s.reads.empty())
        s.m.detile_cv.notify_all();
}

void GpuMemory::set_q0_serial_waiter(std::function<uint64_t(uint64_t)> wait) {
    StateLockGuard lk(impl_->state_mu);
    if (!wait && !impl_->submitted_leases.empty())
        stop("removing q0 waiter with submitted detile leases");
    impl_->wait_q0 = std::move(wait);
    impl_->waiter_installed.store(bool(impl_->wait_q0), std::memory_order_release);
}

bool GpuMemory::Impl::has_active_detile_lease_locked(uint32_t f) const {
    return frames[f].detile_prepared != 0 || (!submitted_leases.empty() && submitted_leases.contains(f));
}

bool GpuMemory::Impl::wait_detile_writer(StateLock& lk, uint32_t f, uint64_t& observed) {
    bool waited = false;
    for (;;) {
        if (frames[f].detile_prepared) {
            waited = true;
            detile_cv.wait(lk, [&] { return !frames[f].detile_prepared; });
            detile_prepared_waits.fetch_add(1, std::memory_order_relaxed);
            ++st.detile_prepared_waits;
            continue;
        }
        auto [lo, hi] = submitted_leases.equal_range(f);
        uint64_t needed = 0;
        for (auto it = lo; it != hi; ++it)
            needed = std::max(needed, it->second);
        if (needed <= observed)
            return waited;
        auto wait = wait_q0;
        lk.unlock_for(state_mu);
        observed = wait(needed);
        detile_q0_waits.fetch_add(1, std::memory_order_relaxed);
        lk.lock_for(state_mu);
        ++st.detile_q0_waits;
        waited = true;
    }
}

VkDeviceAddress GpuMemory::zero_page_bda() const noexcept {
    return impl_ ? impl_->zero_page_bda : 0;
}

VkDeviceAddress GpuMemory::Impl::zero_page() {
    if (zero_page_bda)
        return zero_page_bda;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kPage;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &zero_buffer) != VK_SUCCESS)
        stop("creating zero page");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, zero_buffer, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.memoryTypeIndex =
        find_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    ai.allocationSize = req.size;
    void* ptr = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX || card.allocate(MemClass::SysMem, ai, &zero_memory) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, zero_buffer, zero_memory, 0) != VK_SUCCESS ||
        vkMapMemory(ctx.device, zero_memory, 0, kPage, 0, &ptr) != VK_SUCCESS)
        stop("initializing zero page");
    std::memset(ptr, 0, kPage);
    vkUnmapMemory(ctx.device, zero_memory);
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = zero_buffer;
    return zero_page_bda = vkGetBufferDeviceAddress(ctx.device, &da);
}

uint64_t GpuMemory::prepare_detile_source(uint64_t va, uint64_t bytes) {
    if (!va || !bytes)
        return 0;
    RegionState* rs = impl_->lookup(va);
    if (!rs || rs->dead.load(std::memory_order_acquire) || va - rs->base + bytes > rs->size)
        return 0;
    if (rs->cls.arena_alias && __builtin_expect(impl_->write_guard_atomic.load(std::memory_order_relaxed), 0))
        check_arena_gpu_virtual_subpage_cold(rs, va, bytes, "prepare_detile_source");
    return 0;
}

uint64_t GpuMemory::arena_resident_vram_bytes(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const {
    return impl_->arena_heap.resident_vram_bytes(ranges);
}

bool GpuMemory::bound_frame_and_gen(uint64_t va, uint32_t& out_frame, uint32_t& out_gen) const {
    out_frame = 0;
    out_gen = 0;
    if (!va)
        return false;
    const Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire) || !m.table || !m.frames)
        return false;
    {
        Impl::LockfreeQueryGuard guard(m);
        RegionState* rs = m.lookup(va);
        if (!rs || rs->dead.load(std::memory_order_acquire))
            return false;
        const uint64_t page = (va - rs->base) / kPage;
        if (page >= rs->bound.size())
            return false;
        const uint32_t f1 = __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE);
        if (!f1)
            return false;
        const uint32_t g = __atomic_load_n(&m.frames[f1].gen, __ATOMIC_ACQUIRE);
        const uint32_t f2 = __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE);
        if (__builtin_expect(f1 == f2, 1)) {
            out_frame = f1;
            out_gen = g;
            return true;
        }
    }
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || rs->dead.load(std::memory_order_acquire))
        return false;
    const uint64_t page = (va - rs->base) / kPage;
    if (page >= rs->bound.size())
        return false;
    const uint32_t f = __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE);
    if (!f)
        return false;
    out_frame = f;
    out_gen = __atomic_load_n(&m.frames[f].gen, __ATOMIC_ACQUIRE);
    return true;
}

bool GpuMemory::query_placement_coverage_batch(std::span<const PlacementCoverageQuery> queries,
                                               std::vector<PlacementCoverageResult>& out, bool try_lock_only) const {
    out.clear();
    out.resize(queries.size());
    if (queries.empty())
        return true;
    Impl& m = *impl_;
    if (try_lock_only) {
        if (!m.state_mu.try_lock())
            return false;
    } else {
        m.state_mu.lock();
    }
    StateLock lk(m.state_mu, std::adopt_lock);

    auto combine_cov = [](MipCoverage a, MipCoverage b) noexcept -> MipCoverage {
        if (a == MipCoverage::Unknown || b == MipCoverage::Unknown)
            return MipCoverage::Unknown;
        if (a == MipCoverage::Valid || b == MipCoverage::Valid)
            return MipCoverage::Valid;
        if (a == MipCoverage::MappedUnfilled || b == MipCoverage::MappedUnfilled)
            return MipCoverage::MappedUnfilled;
        return MipCoverage::Unmapped;
    };

    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const PlacementCoverageQuery& q = queries[qi];
        PlacementCoverageResult& r = out[qi];
        r.locked = true;
        r.mip_count = std::min<uint32_t>(q.mip_count, 16u);
        r.mip_coverage.fill(MipCoverage::Unmapped);
        if (!q.va || !q.layout_bytes)
            continue;
        RegionState* rs = m.lookup(q.va);
        if (!rs || rs->dead.load(std::memory_order_acquire))
            continue;
        r.valid_region = true;
        r.is_arena_alias = rs->cls.arena_alias;
        const uint64_t avail_in_region = rs->base + rs->size - q.va;
        r.range_limit_bytes = std::min(q.layout_bytes, avail_in_region);
        const uint64_t p0 = (q.va - rs->base) / kPage;
        const uint64_t p1 = r.range_limit_bytes ? (q.va + r.range_limit_bytes - 1 - rs->base) / kPage : p0;
        r.total_pages = r.range_limit_bytes ? uint32_t(p1 - p0 + 1) : 0;

        bool contig = true;
        for (uint64_t p = p0; p <= p1 && p < rs->bound.size(); ++p) {
            const uint32_t f = rs->bound[p];
            if (p == p0 && f) {
                r.base_frame = f;
                r.base_frame_gen = m.frames[f].gen;
            }
            const bool page_mapped = rs->reserved ? (f != 0) : true;
            if (page_mapped) {
                ++r.mapped_pages;
                if (contig) {
                    const uint64_t page_end = rs->base + (p + 1) * kPage;
                    const uint64_t covered = page_end > q.va ? std::min(r.range_limit_bytes, page_end - q.va) : 0;
                    r.contiguous_mapped_bytes = covered;
                }
            } else {
                contig = false;
            }
        }
        if (q.expected_base_frame == 0) {
            r.same_gen_mapped_bytes = r.contiguous_mapped_bytes;
        } else if (r.base_frame == q.expected_base_frame && r.base_frame_gen == q.expected_base_frame_gen) {
            r.same_gen_mapped_bytes = r.contiguous_mapped_bytes;
        } else {
            r.same_gen_mapped_bytes = 0;
        }
        r.filled_run_bytes = m.filled_run_locked(q.va, r.range_limit_bytes, {});

        std::array<bool, 16> mip_seen{};
        for (const PlacementMipSpan& sp : q.spans) {
            if (sp.mip >= 16u || sp.end <= sp.begin)
                continue;
            const uint64_t span_len = sp.end - sp.begin;
            MipCoverage sp_cov = MipCoverage::Unmapped;
            if (sp.end <= avail_in_region) {
                const uint64_t sp_va = q.va + sp.begin;
                const uint64_t sp_p0 = (sp_va - rs->base) / kPage;
                const uint64_t sp_p1 = (q.va + sp.end - 1 - rs->base) / kPage;
                bool all_mapped = true;
                bool all_clean_op2_unfilled = rs->cls.arena_alias;
                if (sp_p1 >= rs->bound.size() && rs->reserved) {
                    all_mapped = false;
                } else if (rs->reserved) {
                    for (uint64_t p = sp_p0; p <= sp_p1; ++p) {
                        const uint32_t f = rs->bound[p];
                        if (!f) {
                            all_mapped = false;
                            break;
                        }
                        if (all_clean_op2_unfilled) {
                            const FrameInfo& fi = m.frames[f];
                            if (fi.pins > 0 || fi.cpu_view_maps > 0 || (fi.fill_origin & 3u) != 0)
                                all_clean_op2_unfilled = false;
                        }
                    }
                }
                if (!all_mapped) {
                    sp_cov = MipCoverage::Unmapped;
                } else if (sp.end <= r.filled_run_bytes) {
                    sp_cov = MipCoverage::Valid;
                } else if (m.filled_run_locked(sp_va, span_len, {}) >= span_len) {
                    sp_cov = MipCoverage::Valid;
                } else if (all_clean_op2_unfilled) {
                    sp_cov = MipCoverage::MappedUnfilled;
                } else {
                    sp_cov = MipCoverage::Unknown;
                }
            }
            if (!mip_seen[sp.mip]) {
                r.mip_coverage[sp.mip] = sp_cov;
                mip_seen[sp.mip] = true;
            } else {
                r.mip_coverage[sp.mip] = combine_cov(r.mip_coverage[sp.mip], sp_cov);
            }
        }
    }
    return true;
}

GpuMemory::MirrorFrameBreakdown GpuMemory::query_mirror_intersection(std::span<const std::pair<uint64_t, uint64_t>>,
                                                                     bool) const {
    MirrorFrameBreakdown res{};
    res.locked = true;
    return res;
}

void GpuMemory::resolve_detile_pages_batch(std::span<const DetilePageRequest> reqs, DetileBatchPlan& out) {
    out = {};
    const size_t n = reqs.size();
    if (!n)
        return;
    out.resolved.assign(n, false);
    out.retired.assign(n, 0);
    out.table_base_va.assign(n, 0);
    out.page_bdas.resize(n);
    auto& m = *impl_;

    struct ReqWork {
        RegionState* rs = nullptr;
        uint64_t va = 0, bytes = 0;
        uint64_t first = 0, last = 0;
        uint64_t selected_count = 0;
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        bool valid = false;
        bool is_demand_cpu_only = false;
        uint64_t demand_region_gen = 0;
        uint64_t demand_extent_gen = 0;
        uint32_t demand_c0 = 0, demand_c1 = 0;
        std::vector<uint64_t> demand_chunk_gens;
    };
    std::vector<ReqWork> works(n);

    StateLock lk(m.state_mu);
    // RAII guards declared AFTER `lk` so on normal return or any exception (even while `lk` is unlocked) they
    // re-acquire `state_mu`, release every pinned reader/snapshot counter, and notify waiters before `lk` unlocks.
    struct DemandPinGuard {
        GpuMemory::Impl& impl;
        StateLock& lock;
        std::vector<std::pair<RegionState*, uint32_t>> pins;
        void add(GpuMemory::Impl& owner, RegionState* rs, uint32_t chunk) HOST_REQUIRES(owner.state_mu) {
            (void)owner;
            pins.emplace_back(rs, chunk); // push before increment so allocation failure never leaks a pin
            ++rs->demand_cpu_only_readers[chunk];
        }
        void release() noexcept HOST_NO_THREAD_SAFETY_ANALYSIS {
            if (pins.empty())
                return;
            if (!lock.owns_lock())
                lock.lock();
            for (const auto& [drs, dc] : pins) {
                if (drs && dc < drs->demand_cpu_only_readers.size() && drs->demand_cpu_only_readers[dc] > 0)
                    --drs->demand_cpu_only_readers[dc];
            }
            pins.clear();
            impl.detile_cv.notify_all();
            impl.snapshot_cv.notify_all();
        }
        ~DemandPinGuard() { release(); }
    };
    struct FrameSnapshotPinGuard {
        GpuMemory::Impl& impl;
        StateLock& lock;
        std::vector<uint32_t> frames;
        void add(GpuMemory::Impl& owner, uint32_t f) HOST_REQUIRES(owner.state_mu) {
            frames.push_back(f); // push before increment so allocation failure never leaks a pin
            ++owner.frames[f].detile_prepared;
            ++owner.frames[f].snapshot_readers;
        }
        void release() noexcept HOST_NO_THREAD_SAFETY_ANALYSIS {
            if (frames.empty())
                return;
            if (!lock.owns_lock())
                lock.lock();
            for (uint32_t f : frames) {
                if (impl.frames[f].detile_prepared > 0)
                    --impl.frames[f].detile_prepared;
                if (impl.frames[f].snapshot_readers > 0)
                    --impl.frames[f].snapshot_readers;
            }
            frames.clear();
            impl.detile_cv.notify_all();
            impl.snapshot_cv.notify_all();
        }
        ~FrameSnapshotPinGuard() { release(); }
    };
    DemandPinGuard demand_pin_guard{m, lk, {}};
    FrameSnapshotPinGuard frame_pin_guard{m, lk, {}};

    auto check_range = [&](const DetilePageRequest& req, uint64_t va, uint64_t bytes, RegionState*& rs_out,
                           bool& retired_out, uint64_t& extent_gen_out) -> bool {
        retired_out = false;
        extent_gen_out = 0;
        rs_out = m.lookup(va);
        if (req.expect_demand_cpu_only) {
            if (!rs_out || !bytes || bytes > rs_out->size - (va - rs_out->base) || rs_out->dead ||
                !rs_out->pool_demand || rs_out->demand_closing) {
                retired_out = true;
                return false;
            }
            if (req.expected_region_gen != 0 && rs_out->demand_gen != req.expected_region_gen) {
                retired_out = true;
                return false;
            }
            const uint64_t c0 = (va - rs_out->base) / kDemandChunkBytes;
            const uint64_t c1 = (va + bytes - 1 - rs_out->base) / kDemandChunkBytes;
            for (uint64_t c = c0; c <= c1; ++c) {
                if (c >= rs_out->demand_cpu_only.size() || rs_out->demand_cpu_only[c] != 1) {
                    retired_out = true;
                    return false;
                }
            }
            if (req.expected_chunk_gen_hash != 0 &&
                rs_out->hash_demand_cpu_only_chunk_gens_locked(c0, c1) != req.expected_chunk_gen_hash) {
                retired_out = true;
                return false;
            }
            if (!rs_out->demand_cpu_only_live_coverage_locked(va, bytes, &extent_gen_out) ||
                (req.expected_extent_gen != 0 && extent_gen_out != req.expected_extent_gen)) {
                retired_out = true;
                return false;
            }
            return true;
        }
        if (!rs_out || !bytes || bytes > rs_out->size - (va - rs_out->base))
            return false;
        if (rs_out->dead) {
            if (rs_out->pool_demand)
                retired_out = true;
            return false;
        }
        if (rs_out->pool_demand) {
            const uint64_t c0 = (va - rs_out->base) / kDemandChunkBytes;
            const uint64_t c1 = (va + bytes - 1 - rs_out->base) / kDemandChunkBytes;
            bool all_gpu_placed = true;
            for (uint64_t c = c0; c <= c1; ++c) {
                if (c >= rs_out->demand_chunk_count || !rs_out->demand_chunks[c].load(std::memory_order_acquire)) {
                    all_gpu_placed = false;
                    break;
                }
            }
            if (all_gpu_placed)
                return false; // GPU-visible PlacedBuffer span: caller may resolve() directly.
            if (rs_out->demand_closing) {
                retired_out = true;
                return false;
            }
            for (uint64_t c = c0; c <= c1; ++c) {
                if (c >= rs_out->demand_cpu_only.size() || rs_out->demand_cpu_only[c] != 1) {
                    retired_out = true;
                    return false;
                }
            }
            if (!rs_out->demand_cpu_only_live_coverage_locked(va, bytes, &extent_gen_out)) {
                retired_out = true;
                return false;
            }
            return true;
        }
        if (!rs_out->cls.arena_alias && rs_out->cls.row != Row::VideoOnly)
            return false;
        return true;
    };

    for (size_t i = 0; i < n; ++i) {
        const auto& req = reqs[i];
        auto& w = works[i];
        bool ret_primary = false, ret_fallback = false;
        uint64_t ext_gen = 0;
        if (check_range(req, req.layout_va, req.layout_bytes, w.rs, ret_primary, ext_gen)) {
            w.va = req.layout_va;
            w.bytes = req.layout_bytes;
            w.valid = true;
            w.is_demand_cpu_only = w.rs->pool_demand;
            w.demand_extent_gen = ext_gen;
        } else if (req.fallback_bytes &&
                   check_range(req, req.fallback_va, req.fallback_bytes, w.rs, ret_fallback, ext_gen)) {
            w.va = req.fallback_va;
            w.bytes = req.fallback_bytes;
            w.valid = true;
            w.is_demand_cpu_only = w.rs->pool_demand;
            w.demand_extent_gen = ext_gen;
        }
        if (!w.valid) {
            if (ret_primary || ret_fallback)
                out.retired[i] = 1;
            continue;
        }
        if (w.is_demand_cpu_only) {
            w.demand_region_gen = w.rs->demand_gen;
            w.demand_c0 = static_cast<uint32_t>((w.va - w.rs->base) / kDemandChunkBytes);
            w.demand_c1 = static_cast<uint32_t>((w.va + w.bytes - 1 - w.rs->base) / kDemandChunkBytes);
            w.demand_chunk_gens.reserve(w.demand_c1 - w.demand_c0 + 1);
            for (uint32_t c = w.demand_c0; c <= w.demand_c1; ++c) {
                demand_pin_guard.add(m, w.rs, c);
                w.demand_chunk_gens.push_back(c < w.rs->demand_cpu_only_gen.size() ? w.rs->demand_cpu_only_gen[c] : 0u);
            }
        }
        w.first = (w.va - w.rs->base) / kPage;
        w.last = (w.va - w.rs->base + w.bytes + kPage - 1) / kPage;
        const uint64_t span_pages = w.last - w.first;
        if (req.selected_pages.empty()) {
            w.ranges.emplace_back(w.first, w.last);
            w.selected_count = span_pages;
        } else {
            const uint64_t origin_page = req.layout_va & ~(kPage - 1);
            const uint64_t table_page = w.rs->base + w.first * kPage;
            if (table_page >= origin_page) {
                const uint64_t shift = (table_page - origin_page) / kPage;
                for (const auto& [r0, r1] : req.selected_pages) {
                    if (r0 >= r1 || r1 <= shift)
                        continue;
                    const uint64_t rel0 = std::min<uint64_t>(r0 > shift ? r0 - shift : 0, span_pages);
                    const uint64_t rel1 = std::min<uint64_t>(r1 - shift, span_pages);
                    if (rel0 < rel1)
                        w.ranges.emplace_back(w.first + rel0, w.first + rel1);
                }
            } else {
                const uint64_t shift = (origin_page - table_page) / kPage;
                for (const auto& [r0, r1] : req.selected_pages) {
                    if (r0 >= r1)
                        continue;
                    const uint64_t rel0 = std::min<uint64_t>(uint64_t(r0) + shift, span_pages);
                    const uint64_t rel1 = std::min<uint64_t>(uint64_t(r1) + shift, span_pages);
                    if (rel0 < rel1)
                        w.ranges.emplace_back(w.first + rel0, w.first + rel1);
                }
            }
            if (w.ranges.size() > 1) {
                std::sort(w.ranges.begin(), w.ranges.end());
                size_t k = 0;
                for (const auto& r : w.ranges) {
                    if (k > 0 && r.first <= w.ranges[k - 1].second)
                        w.ranges[k - 1].second = std::max(w.ranges[k - 1].second, r.second);
                    else
                        w.ranges[k++] = r;
                }
                w.ranges.resize(k);
            }
            for (const auto& [r0, r1] : w.ranges)
                w.selected_count += (r1 - r0);
        }
    }

    auto state = std::make_unique<DetileReadLease::State>(m);

    // Count unique CPU-readable pages that need immutable DetileSnapshotArena slots (prevents concurrent storage/CPU
    // reuse of streaming-arena frames from racing an in-flight GPU detile!).
    size_t unique_need = 0;
    {
        std::unordered_set<uint64_t> seen_keys;
        for (size_t i = 0; i < n; ++i) {
            const auto& w = works[i];
            if (!w.valid)
                continue;
            const bool cpu_only_demand = w.rs->pool_demand;
            for (const auto& [p0, p1] : w.ranges) {
                for (uint64_t p = p0; p < p1; ++p) {
                    const uint32_t f = cpu_only_demand
                                           ? 0u
                                           : (w.rs->cls.arena_alias ? (p < w.rs->bound.size() ? w.rs->bound[p] : 0)
                                                                    : (p < w.rs->frames.size() ? w.rs->frames[p] : 0));
                    if (!f && !cpu_only_demand && (w.rs->cls.arena_alias || w.rs->reserved))
                        continue;
                    if (f && !m.view)
                        continue;
                    if (f && (m.frames[f].gpu_writers || m.frames[f].gpu_auth_subpages || m.frames[f].gpu_dirty ||
                              m.frames[f].card_claim || m.frames[f].cpu_view_maps > 1))
                        continue;
                    if (f && (m.frames[f].host_writers || m.frames[f].pins || m.frames[f].event_write_active)) {
                        const uint64_t pva = w.rs->base + p * kPage;
                        StorageObject obj{};
                        if (m.directory.lookup(pva, kPage, obj) && obj.device_address &&
                            obj.storage_class != StorageClass::CpuOnly)
                            continue;
                    }
                    const uint64_t key = f ? (uint64_t(f) << 1) : ((w.rs->base + p * kPage) | 1ull);
                    if (seen_keys.insert(key).second)
                        ++unique_need;
                }
            }
        }
    }

    auto resolve_hook = m.detile_resolve_hook_for_test;
    auto snap_hook = m.detile_snapshot_hook_for_test;
    if (unique_need > 0 && m.staging_pool) {
        if (!m.detile_snapshots)
            m.detile_snapshots = std::make_shared<DetileSnapshotArena>(m.staging_pool);
        state->snapshots = m.detile_snapshots;
        lk.unlock();
        if (resolve_hook)
            resolve_hook();
        state->snapshots->acquire_more(unique_need, state->slots, /*beyond_cap=*/false);
        lk.lock();
    } else if (resolve_hook) {
        lk.unlock();
        resolve_hook();
        lk.lock();
    }

    // Wait for any active host/storage/event writer on frames that have NO committed GPU directory entry (e.g. op-2
    // streamed texture pages backed solely by m.view) so unlocked 64 KiB snapshots never tear mid-write. Frames that
    // already have a committed GPU buffer read from that last completed commit without waiting.
    for (;;) {
        uint32_t busy_f = 0;
        for (size_t i = 0; i < n && !busy_f; ++i) {
            const auto& w = works[i];
            if (!w.valid || !w.rs || w.rs->dead || w.rs->pool_demand)
                continue;
            for (const auto& [p0, p1] : w.ranges) {
                for (uint64_t p = p0; p < p1; ++p) {
                    const uint32_t f = w.rs->cls.arena_alias ? (p < w.rs->bound.size() ? w.rs->bound[p] : 0)
                                                             : (p < w.rs->frames.size() ? w.rs->frames[p] : 0);
                    if (!f)
                        continue;
                    const FrameInfo& fi = m.frames[f];
                    if (fi.gpu_writers || fi.gpu_auth_subpages || fi.gpu_dirty || fi.card_claim || fi.cpu_view_maps > 1)
                        continue;
                    if (!fi.host_writers && !fi.pins && !fi.event_write_active)
                        continue;
                    const uint64_t pva = w.rs->base + p * kPage;
                    StorageObject obj{};
                    if (m.directory.lookup(pva, kPage, obj) && obj.device_address &&
                        obj.storage_class != StorageClass::CpuOnly)
                        continue;
                    busy_f = f;
                    break;
                }
                if (busy_f)
                    break;
            }
        }
        if (!busy_f)
            break;
        m.snapshot_cv.wait(lk, [&] {
            const FrameInfo& fi = m.frames[busy_f];
            return fi.host_writers == 0 && fi.pins == 0 && fi.event_write_active == 0;
        });
    }

    struct CopyItem {
        size_t slot = 0;
        uint32_t frame = 0;
        uint64_t cpu_va = 0;
    };
    std::vector<CopyItem> copies;
    std::unordered_map<uint64_t, size_t> key_to_slot;
    size_t next_slot = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto& w = works[i];
        if (!w.valid || !w.rs)
            continue;
        if (w.is_demand_cpu_only) {
            // Re-verify under state_mu after unlocking for snapshot slot acquisition: our Phase-1 reader pin prevented
            // os::release/ABA, and checking state == 1 + matching region/chunk/sub-extent generation catches any
            // release (state == 2), partial sub-extent invalidation, or region teardown while we were unlocked.
            bool still_live =
                !w.rs->dead && !w.rs->demand_closing && w.rs->pool_demand && w.rs->demand_gen == w.demand_region_gen;
            if (still_live) {
                for (uint32_t c = w.demand_c0; c <= w.demand_c1; ++c) {
                    const size_t gi = static_cast<size_t>(c - w.demand_c0);
                    if (c >= w.rs->demand_cpu_only.size() || w.rs->demand_cpu_only[c] != 1 ||
                        c >= w.rs->demand_cpu_only_gen.size() ||
                        w.rs->demand_cpu_only_gen[c] != w.demand_chunk_gens[gi]) {
                        still_live = false;
                        break;
                    }
                }
            }
            if (still_live) {
                uint64_t cur_ext_gen = 0;
                if (!w.rs->demand_cpu_only_live_coverage_locked(w.va, w.bytes, &cur_ext_gen) ||
                    cur_ext_gen != w.demand_extent_gen)
                    still_live = false;
            }
            if (!still_live) {
                out.retired[i] = 1;
                continue;
            }
        } else if (w.rs->dead) {
            continue;
        }
        out.resolved[i] = true;
        out.table_base_va[i] = w.rs->base + w.first * kPage;
        auto& bdas = out.page_bdas[i];
        bdas.assign(w.last - w.first, 0);
        m.st.detile_pages_skipped_unselected += (w.last - w.first) - w.selected_count;
        const bool cpu_only_demand = w.is_demand_cpu_only;
        for (const auto& [p0, p1] : w.ranges) {
            for (uint64_t p = p0; p < p1; ++p) {
                const uint64_t slot_idx = p - w.first;
                const uint64_t pva = w.rs->base + p * kPage;
                const uint32_t f = cpu_only_demand
                                       ? 0u
                                       : (w.rs->cls.arena_alias ? (p < w.rs->bound.size() ? w.rs->bound[p] : 0)
                                                                : (p < w.rs->frames.size() ? w.rs->frames[p] : 0));
                if (!f && !cpu_only_demand && (w.rs->cls.arena_alias || w.rs->reserved)) {
                    bdas[slot_idx] = m.zero_page();
                    ++m.st.detile_zero_pages;
                    continue;
                }
                const bool card_written = f != 0 && (m.frames[f].gpu_writers || m.frames[f].gpu_auth_subpages ||
                                                     m.frames[f].gpu_dirty || m.frames[f].card_claim);
                const bool active_writer =
                    f != 0 && (m.frames[f].host_writers || m.frames[f].pins || m.frames[f].event_write_active);
                const bool host_eligible =
                    !card_written && !active_writer && !(f != 0 && m.frames[f].cpu_view_maps > 1);
                if (host_eligible && (!f || m.view) && state->snapshots) {
                    const uint64_t key = f ? (uint64_t(f) << 1) : (pva | 1ull);
                    auto it = key_to_slot.find(key);
                    if (it != key_to_slot.end()) {
                        bdas[slot_idx] = state->slots[it->second].bda;
                        ++m.st.detile_host_leases_deduped;
                        ++m.st.detile_host_pages;
                        continue;
                    }
                    if (next_slot < state->slots.size()) {
                        const size_t sl = next_slot++;
                        key_to_slot.emplace(key, sl);
                        copies.push_back(CopyItem{sl, f, f ? 0ull : pva});
                        if (f)
                            frame_pin_guard.add(m, f);
                        bdas[slot_idx] = state->slots[sl].bda;
                        ++m.st.detile_host_pages;
                        continue;
                    }
                }
                if (card_written)
                    out.has_card_written_source = true;
                StorageObject obj{};
                if (m.directory.lookup(pva, kPage, obj) && obj.device_address &&
                    obj.storage_class != StorageClass::CpuOnly) {
                    bdas[slot_idx] = obj.device_address + (pva - obj.guest_va);
                    ++m.st.detile_mirror_pages;
                } else {
                    bdas[slot_idx] = m.zero_page();
                    ++m.st.detile_zero_pages;
                }
            }
        }
    }

    // Release any unused pre-acquired slots (e.g. if a concurrent unmap/rebind reduced unique frames).
    if (state->snapshots && next_slot < state->slots.size()) {
        state->snapshots->release(std::span<const DetileSnapshotArena::Slot>(state->slots.data() + next_slot,
                                                                             state->slots.size() - next_slot));
        state->slots.resize(next_slot);
    }

    if (!copies.empty()) {
        lk.unlock();
        for (const CopyItem& ci : copies) {
            uint8_t* dst = state->slots[ci.slot].map;
            const void* src_ptr = ci.frame ? static_cast<const void*>(m.view + static_cast<uint64_t>(ci.frame) * kPage)
                                           : reinterpret_cast<const void*>(ci.cpu_va);
            std::memcpy(dst, src_ptr, kPage);
            if (snap_hook)
                snap_hook(dst, ci.frame);
        }
        lk.lock();
    }
    frame_pin_guard.release();
    demand_pin_guard.release();

    lk.unlock();
    if (state->snapshots && !state->slots.empty())
        out.lease = std::shared_ptr<DetileReadLease>(new DetileReadLease(std::move(state)));
}

bool GpuMemory::resolve_detile_pages(uint64_t va, uint64_t bytes, DetilePagePlan& out) {
    out = {};
    DetilePageRequest req{va, bytes, 0, 0};
    DetileBatchPlan batch;
    resolve_detile_pages_batch(std::span<const DetilePageRequest>(&req, 1), batch);
    if (batch.resolved.empty() || !batch.resolved[0])
        return false;
    out.table_base_va = batch.table_base_va[0];
    out.page_bdas = std::move(batch.page_bdas[0]);
    out.lease = std::move(batch.lease);
    out.needs_flush = batch.needs_flush;
    out.has_card_written_source = batch.has_card_written_source;
    return true;
}

bool GpuMemory::snapshot_detile_source_pages(uint64_t origin_page_va, std::span<const VkDeviceAddress> page_bdas,
                                             const std::shared_ptr<DetileReadLease>& lease, uint32_t first_page,
                                             uint32_t last_page_excl, std::vector<uint8_t>& out_page_storage,
                                             std::vector<uint32_t>& out_page_offsets, bool* out_has_live_source,
                                             std::vector<uint32_t>* out_live_pages, bool* out_raced) const {
    out_page_storage.clear();
    out_page_offsets.clear();
    if (out_has_live_source)
        *out_has_live_source = false;
    if (out_live_pages)
        out_live_pages->clear();
    if (out_raced)
        *out_raced = false;
    if (!impl_ || first_page >= last_page_excl || last_page_excl > page_bdas.size())
        return false;
    Impl& m = *impl_;
    const VkDeviceAddress zpage = m.zero_page();
    const DetileReadLease::State* st = (lease && lease->state_) ? lease->state_.get() : nullptr;

    out_page_offsets.assign(last_page_excl, UINT32_MAX);
    out_page_storage.reserve(static_cast<size_t>(last_page_excl - first_page) * kPage);

    bool has_live_source = false;
    std::vector<uint32_t> arena_pages;
    auto append_page = [&](uint32_t p, const uint8_t* src_64k) {
        const size_t off = out_page_storage.size();
        out_page_storage.resize(off + kPage);
        std::memcpy(out_page_storage.data() + off, src_64k, kPage);
        out_page_offsets[p] = static_cast<uint32_t>(off);
    };

    for (uint32_t p = first_page; p < last_page_excl; ++p) {
        const VkDeviceAddress bda = page_bdas[p];
        if (bda == 0 || (zpage != 0 && bda == zpage))
            continue;
        const uint8_t* leased_ptr = nullptr;
        if (st) {
            for (const auto& sl : st->slots) {
                if (sl.bda == bda && sl.map) {
                    leased_ptr = sl.map;
                    break;
                }
            }
        }
        if (leased_ptr)
            append_page(p, leased_ptr);
        else
            arena_pages.push_back(p);
    }

    if (!arena_pages.empty()) {
        has_live_source = true;
        StateLockGuard lk(m.state_mu);
        for (uint32_t p : arena_pages) {
            const uint64_t pva = origin_page_va + static_cast<uint64_t>(p) * kPage;
            const RegionState* rs = m.lookup(pva);
            if (!rs || rs->dead || pva < rs->base || pva - rs->base >= rs->size)
                return false;
            const uint64_t rp = (pva - rs->base) / kPage;
            if (rp >= rs->bound.size())
                return false;
            const uint32_t f = rs->bound[rp];
            if (!f) {
                if (out_live_pages)
                    out_live_pages->push_back(p);
                continue;
            }
            if (m.frames[f].event_write_active) {
                if (out_raced)
                    *out_raced = true;
                return false;
            }
            const uint8_t* src_ptr = m.view ? (m.view + static_cast<uint64_t>(f) * kPage) : nullptr;
            if (!src_ptr)
                return false;
            append_page(p, src_ptr);
            if (out_live_pages)
                out_live_pages->push_back(p);
        }
    }
    if (out_has_live_source)
        *out_has_live_source = has_live_source;
    return true;
}

bool GpuMemory::verify_detile_source_pages_unchanged(uint64_t origin_page_va, std::span<const uint32_t> live_pages,
                                                     std::span<const uint8_t> snap_page_storage,
                                                     std::span<const uint32_t> snap_page_offsets) const {
    if (!impl_)
        return false;
    if (live_pages.empty())
        return true;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    for (uint32_t p : live_pages) {
        const uint64_t pva = origin_page_va + static_cast<uint64_t>(p) * kPage;
        const RegionState* rs = m.lookup(pva);
        if (!rs || rs->dead || pva < rs->base || pva - rs->base >= rs->size)
            return false;
        const uint64_t rp = (pva - rs->base) / kPage;
        if (rp >= rs->bound.size())
            return false;
        const uint32_t f = rs->bound[rp];
        const uint32_t snap_off = (p < snap_page_offsets.size()) ? snap_page_offsets[p] : UINT32_MAX;
        if (snap_off == UINT32_MAX) {
            if (f != 0)
                return false;
            continue;
        }
        if (!f || static_cast<size_t>(snap_off) + kPage > snap_page_storage.size())
            return false;
        const uint8_t* src_ptr = m.view ? (m.view + static_cast<uint64_t>(f) * kPage) : nullptr;
        if (!src_ptr)
            return false;
        if (std::memcmp(src_ptr, snap_page_storage.data() + snap_off, kPage) != 0)
            return false;
    }
    return true;
}

} // namespace host::gfx::memory
