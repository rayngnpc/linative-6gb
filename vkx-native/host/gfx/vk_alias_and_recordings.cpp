#include "diag/diag.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <set>
#include <utility>

#include "gfx/desc/pipeline_desc.h"
#include "gfx/rt_registry.h"
#include "gfx/runtime_invariants.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_init_internal.h"
#include "gfx/xg_layout.h"
#include "os/clock.h"

namespace host::gfx {

using vk_init_detail::depth_held_format;

QueryPool::~QueryPool() {
    if (pool)
        vkDestroyQueryPool(ctx->device(), pool, nullptr);
}

struct CommandPoolChunk {
    static constexpr uint32_t kMaxCbsPerChunk = 64;
    static constexpr uint32_t kAllocBatch = 16;

    uint64_t mgr_id = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t family_index = 0;
    bool compute_family = false;
    uint64_t frame_epoch = 0;
    std::vector<VkCommandBuffer> buffers;
    uint32_t next_buf = 0;
    // Reference count:
    //   - +1 while exclusively owned by a CommandPoolLease, a thread's TlsCmdPoolSlot ring, or an
    //     active lease-less acquire_command_buffer() call;
    //   - +1 per live Recording whose `pool_chunks` references this chunk.
    // While a chunk sits in its owning thread's TLS ring, active_refs >= 1 so gfx_completion's
    // release_chunk_ref() performs only a lock-free fetch_sub(1) and never acquires
    // CommandPoolManager::mutex or touches pool/buffers. Observing active_refs == 1u (acquire) on
    // the owning thread guarantees zero live/in-flight Recordings remain, so the owning thread may
    // call vkResetCommandPool() directly outside CommandPoolManager::mutex.
    std::atomic<uint32_t> active_refs{0};
};

struct VkDeviceContext::CommandPoolManager {
    uint64_t id = 0;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t families[2] = {}; // [0] = universal, [1] = dedicated compute (or universal if none)
    bool use_test_ops = false;
    CommandPoolTestOps test_ops{};
    std::atomic<bool> dead{false};
    std::mutex mutex;
    std::vector<std::shared_ptr<CommandPoolChunk>> all_chunks;
    std::vector<std::shared_ptr<CommandPoolChunk>> free_chunks[2];
    std::atomic<uint64_t> chunks_created{0};
    std::atomic<uint64_t> chunks_recycled{0};
    std::atomic<uint64_t> cbs_allocated{0};
    std::atomic<uint64_t> cbs_reused{0};
    std::atomic<uint64_t> tls_ring_recycled{0};
    std::atomic<uint64_t> global_mutex_acquires{0};

    VkResult create_pool_raw(uint32_t family, VkCommandPool* out_pool) const noexcept {
        if (__builtin_expect(use_test_ops, 0))
            return test_ops.create_pool(test_ops.user, family, out_pool);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = 0; // wholesale vkResetCommandPool on recycle (avoids per-CB reset cost)
        pci.queueFamilyIndex = family;
        return vkCreateCommandPool(device, &pci, nullptr, out_pool);
    }

    VkResult reset_pool_raw(VkCommandPool pool) const noexcept {
        if (__builtin_expect(use_test_ops, 0))
            return test_ops.reset_pool(test_ops.user, pool);
        return vkResetCommandPool(device, pool, 0);
    }

    void destroy_pool_raw(VkCommandPool pool) const noexcept {
        if (__builtin_expect(use_test_ops, 0)) {
            test_ops.destroy_pool(test_ops.user, pool);
            return;
        }
        if (device)
            vkDestroyCommandPool(device, pool, nullptr);
    }

    VkResult alloc_cbs_raw(VkCommandPool pool, uint32_t count, VkCommandBuffer* out_cbs) const noexcept {
        if (__builtin_expect(use_test_ops, 0))
            return test_ops.alloc_cbs(test_ops.user, pool, count, out_cbs);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = count;
        return vkAllocateCommandBuffers(device, &ai, out_cbs);
    }

    void release_chunk_ref(const std::shared_ptr<CommandPoolChunk>& c) noexcept {
        if (!c)
            return;
        if (c->active_refs.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
            if (__builtin_expect(dead.load(std::memory_order_acquire), 0))
                return;
            std::lock_guard<std::mutex> lock(mutex);
            global_mutex_acquires.fetch_add(1, std::memory_order_relaxed);
            if (!dead.load(std::memory_order_acquire) && c->pool != VK_NULL_HANDLE)
                free_chunks[c->compute_family ? 1u : 0u].push_back(c);
        }
    }

    std::shared_ptr<CommandPoolChunk> acquire_fresh_chunk(bool compute_fam, uint64_t frame_epoch) {
        const uint32_t idx = compute_fam ? 1u : 0u;
        std::shared_ptr<CommandPoolChunk> c;
        {
            std::lock_guard<std::mutex> lock(mutex);
            global_mutex_acquires.fetch_add(1, std::memory_order_relaxed);
            if (dead.load(std::memory_order_acquire))
                return nullptr;
            auto& fl = free_chunks[idx];
            if (!fl.empty()) {
                c = std::move(fl.back());
                fl.pop_back();
            }
        }
        if (c) {
            if (reset_pool_raw(c->pool) != VK_SUCCESS)
                return nullptr;
            c->next_buf = 0;
            c->frame_epoch = frame_epoch;
            c->active_refs.store(1u, std::memory_order_release);
            chunks_recycled.fetch_add(1, std::memory_order_relaxed);
            return c;
        }
        VkCommandPool pool = VK_NULL_HANDLE;
        if (create_pool_raw(families[idx], &pool) != VK_SUCCESS || !pool)
            return nullptr;
        c = std::make_shared<CommandPoolChunk>();
        c->mgr_id = id;
        c->pool = pool;
        c->family_index = families[idx];
        c->compute_family = compute_fam;
        c->frame_epoch = frame_epoch;
        c->active_refs.store(1u, std::memory_order_release);
        bool aborted = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            global_mutex_acquires.fetch_add(1, std::memory_order_relaxed);
            if (dead.load(std::memory_order_acquire)) {
                aborted = true;
            } else {
                all_chunks.push_back(c);
            }
        }
        if (aborted) {
            destroy_pool_raw(pool);
            c->pool = VK_NULL_HANDLE;
            return nullptr;
        }
        chunks_created.fetch_add(1, std::memory_order_relaxed);
        return c;
    }

    CommandPoolStats stats() const noexcept {
        return {
            chunks_created.load(std::memory_order_relaxed),    chunks_recycled.load(std::memory_order_relaxed),
            cbs_allocated.load(std::memory_order_relaxed),     cbs_reused.load(std::memory_order_relaxed),
            tls_ring_recycled.load(std::memory_order_relaxed), global_mutex_acquires.load(std::memory_order_relaxed)};
    }

    void shutdown() {
        std::vector<std::shared_ptr<CommandPoolChunk>> to_destroy;
        {
            std::lock_guard<std::mutex> lock(mutex);
            dead.store(true, std::memory_order_release);
            free_chunks[0].clear();
            free_chunks[1].clear();
            to_destroy.swap(all_chunks);
        }
        for (const auto& c : to_destroy) {
            if (c->pool && (device || use_test_ops)) {
                destroy_pool_raw(c->pool);
                c->pool = VK_NULL_HANDLE;
            }
        }
    }
};

namespace {
std::atomic<uint64_t> g_next_cmd_pool_mgr_id{1};

struct TlsCmdPoolSlot {
    // Per-family per-thread ring capacity: holds 3+ frames in flight even at 2 chunks/frame/thread
    // (e.g. renderThread_Entry) so steady-state frame rollovers never touch CommandPoolManager::mutex.
    static constexpr size_t kRingCap = 8;

    uint64_t mgr_id = 0;
    std::weak_ptr<VkDeviceContext::CommandPoolManager> mgr;
    // Exclusively owned per-thread chunks per family ([0] = universal, [1] = dedicated compute).
    // Chunks are moved out of the ring on acquire and parked back on lease release so no two open
    // recorders ever share a VkCommandPool concurrently even if a list is handed off across threads
    // before Close(). Each slot holds either a current-epoch chunk with remaining CB capacity or a
    // retired chunk awaiting GPU completion (`active_refs == 1u` -> lock-free vkResetCommandPool).
    std::shared_ptr<CommandPoolChunk> ring[2][kRingCap];

    void detach_all() noexcept {
        if (auto m = mgr.lock()) {
            for (int f = 0; f < 2; ++f) {
                for (size_t i = 0; i < kRingCap; ++i) {
                    if (ring[f][i]) {
                        m->release_chunk_ref(ring[f][i]);
                        ring[f][i].reset();
                    }
                }
            }
        } else {
            for (int f = 0; f < 2; ++f) {
                for (size_t i = 0; i < kRingCap; ++i)
                    ring[f][i].reset();
            }
        }
        mgr.reset();
        mgr_id = 0;
    }

    ~TlsCmdPoolSlot() { detach_all(); }
};

thread_local TlsCmdPoolSlot g_tls_cmd_pools;

void park_in_tls_ring(VkDeviceContext::CommandPoolManager* mgr, TlsCmdPoolSlot& tls, uint32_t fam_idx,
                      std::shared_ptr<CommandPoolChunk> chunk, uint64_t epoch) noexcept {
    if (!chunk || chunk->mgr_id != mgr->id)
        return;
    if (__builtin_expect(mgr->dead.load(std::memory_order_acquire), 0)) {
        mgr->release_chunk_ref(chunk);
        return;
    }

    const auto is_current_usable = [epoch](const CommandPoolChunk& c) noexcept {
        return c.frame_epoch == epoch && c.next_buf < CommandPoolChunk::kMaxCbsPerChunk;
    };
    const bool incoming_current = is_current_usable(*chunk);
    auto& ring = tls.ring[fam_idx];

    size_t empty_idx = TlsCmdPoolSlot::kRingCap;
    for (size_t i = 0; i < TlsCmdPoolSlot::kRingCap; ++i) {
        if (!ring[i]) {
            empty_idx = i;
            break;
        }
    }
    if (empty_idx < TlsCmdPoolSlot::kRingCap) {
        if (incoming_current && empty_idx != 0 && ring[0] && !is_current_usable(*ring[0])) {
            // Keep the active current-epoch chunk at slot 0 so acquire hits on iteration 0.
            ring[empty_idx] = std::move(ring[0]);
            ring[0] = std::move(chunk);
        } else {
            ring[empty_idx] = std::move(chunk);
        }
        return;
    }

    // Ring is full: classify candidates so static-list-pinned (oldest busy) chunks are evicted
    // first without taking CommandPoolManager::mutex (since their Recordings still hold active_refs).
    size_t oldest_busy_retired = TlsCmdPoolSlot::kRingCap;
    uint64_t oldest_busy_epoch = UINT64_MAX;
    size_t any_idle_retired = TlsCmdPoolSlot::kRingCap;
    size_t fullest_current = TlsCmdPoolSlot::kRingCap;
    uint32_t fullest_next_buf = 0;
    for (size_t i = 0; i < TlsCmdPoolSlot::kRingCap; ++i) {
        const auto& s = ring[i];
        if (is_current_usable(*s)) {
            if (fullest_current == TlsCmdPoolSlot::kRingCap || s->next_buf > fullest_next_buf) {
                fullest_current = i;
                fullest_next_buf = s->next_buf;
            }
            continue;
        }
        if (s->active_refs.load(std::memory_order_acquire) == 1u) {
            if (any_idle_retired == TlsCmdPoolSlot::kRingCap)
                any_idle_retired = i;
        } else if (oldest_busy_retired == TlsCmdPoolSlot::kRingCap || s->frame_epoch < oldest_busy_epoch) {
            oldest_busy_retired = i;
            oldest_busy_epoch = s->frame_epoch;
        }
    }

    size_t victim = TlsCmdPoolSlot::kRingCap;
    if (incoming_current) {
        if (oldest_busy_retired < TlsCmdPoolSlot::kRingCap)
            victim = oldest_busy_retired;
        else if (any_idle_retired < TlsCmdPoolSlot::kRingCap)
            victim = any_idle_retired;
        else if (fullest_current < TlsCmdPoolSlot::kRingCap && fullest_next_buf > chunk->next_buf)
            victim = fullest_current;
    } else {
        const bool incoming_idle = (chunk->active_refs.load(std::memory_order_acquire) == 1u);
        if (oldest_busy_retired < TlsCmdPoolSlot::kRingCap &&
            (incoming_idle || oldest_busy_epoch < chunk->frame_epoch)) {
            victim = oldest_busy_retired;
        }
    }

    if (victim < TlsCmdPoolSlot::kRingCap) {
        auto evicted = std::move(ring[victim]);
        if (incoming_current && victim != 0 && ring[0] && !is_current_usable(*ring[0])) {
            ring[victim] = std::move(ring[0]);
            ring[0] = std::move(chunk);
        } else {
            ring[victim] = std::move(chunk);
        }
        mgr->release_chunk_ref(evicted);
        return;
    }

    mgr->release_chunk_ref(chunk);
}

VkCommandBuffer acquire_command_buffer_impl(const std::shared_ptr<VkDeviceContext::CommandPoolManager>& mgr_sp,
                                            Recording& rec, bool use_compute, uint64_t epoch,
                                            std::shared_ptr<CommandPoolChunk>* lease) {
    if (!mgr_sp)
        return VK_NULL_HANDLE;
    VkDeviceContext::CommandPoolManager* mgr = mgr_sp.get();
    if (__builtin_expect(mgr->dead.load(std::memory_order_acquire), 0))
        return VK_NULL_HANDLE;
    const uint32_t fam_idx = use_compute ? 1u : 0u;

    TlsCmdPoolSlot& tls = g_tls_cmd_pools;
    const auto bind_tls = [&] {
        if (__builtin_expect(tls.mgr_id != mgr->id, 0)) {
            tls.detach_all();
            tls.mgr_id = mgr->id;
            tls.mgr = mgr_sp;
        }
    };

    std::shared_ptr<CommandPoolChunk> chunk;
    if (lease && *lease) {
        if ((*lease)->mgr_id == mgr->id && (*lease)->compute_family == use_compute &&
            (*lease)->next_buf < CommandPoolChunk::kMaxCbsPerChunk) {
            chunk = *lease;
        } else {
            auto old = std::move(*lease);
            if (old->mgr_id == mgr->id) {
                bind_tls();
                const uint32_t old_fam = old->compute_family ? 1u : 0u;
                park_in_tls_ring(mgr, tls, old_fam, std::move(old), epoch);
            }
        }
    }

    if (!chunk) {
        bind_tls();
        auto& ring = tls.ring[fam_idx];
        size_t current_idx = TlsCmdPoolSlot::kRingCap;
        size_t resettable_idx = TlsCmdPoolSlot::kRingCap;
        size_t resettable_bufs = 0;
        for (size_t i = 0; i < TlsCmdPoolSlot::kRingCap; ++i) {
            const auto& s = ring[i];
            if (!s)
                continue;
            if (s->frame_epoch == epoch && s->next_buf < CommandPoolChunk::kMaxCbsPerChunk) {
                current_idx = i;
                break;
            }
            if (s->active_refs.load(std::memory_order_acquire) == 1u) {
                if (resettable_idx == TlsCmdPoolSlot::kRingCap || s->buffers.size() > resettable_bufs) {
                    resettable_idx = i;
                    resettable_bufs = s->buffers.size();
                }
            }
        }

        if (current_idx < TlsCmdPoolSlot::kRingCap) {
            chunk = std::move(ring[current_idx]);
        } else if (resettable_idx < TlsCmdPoolSlot::kRingCap) {
            auto cand = std::move(ring[resettable_idx]);
            if (__builtin_expect(mgr->dead.load(std::memory_order_acquire) || cand->pool == VK_NULL_HANDLE, 0))
                return VK_NULL_HANDLE;
            if (mgr->reset_pool_raw(cand->pool) != VK_SUCCESS)
                return VK_NULL_HANDLE;
            cand->next_buf = 0;
            cand->frame_epoch = epoch;
            mgr->chunks_recycled.fetch_add(1, std::memory_order_relaxed);
            mgr->tls_ring_recycled.fetch_add(1, std::memory_order_relaxed);
            chunk = std::move(cand);
        } else {
            chunk = mgr->acquire_fresh_chunk(use_compute, epoch);
            if (!chunk)
                return VK_NULL_HANDLE;
        }
        if (lease)
            *lease = chunk;
    }

    if (__builtin_expect(chunk->next_buf >= chunk->buffers.size(), 0)) {
        const uint32_t rem = CommandPoolChunk::kMaxCbsPerChunk - uint32_t(chunk->buffers.size());
        const uint32_t batch = std::min(CommandPoolChunk::kAllocBatch, rem);
        const size_t old_sz = chunk->buffers.size();
        chunk->buffers.resize(old_sz + batch, VK_NULL_HANDLE);
        if (mgr->alloc_cbs_raw(chunk->pool, batch, chunk->buffers.data() + old_sz) != VK_SUCCESS) {
            chunk->buffers.resize(old_sz);
            if (!lease)
                mgr->release_chunk_ref(chunk);
            return VK_NULL_HANDLE;
        }
        mgr->cbs_allocated.fetch_add(batch, std::memory_order_relaxed);
    } else {
        mgr->cbs_reused.fetch_add(1, std::memory_order_relaxed);
    }

    // Attach this chunk to `rec` at most once per chunk so `reset_recording` drops one ref per chunk.
    bool already_attached = false;
    for (const auto& existing : rec.pool_chunks) {
        if (existing.get() == chunk.get()) {
            already_attached = true;
            break;
        }
    }
    if (!already_attached) {
        chunk->active_refs.fetch_add(1, std::memory_order_relaxed);
        rec.pool_chunks.push_back(chunk);
    }

    const VkCommandBuffer cb = chunk->buffers[chunk->next_buf++];
    // Without a caller-owned exclusive lease, do not park this chunk back into TLS so no concurrent caller can share
    // its VkCommandPool while `cb` is still being recorded; `rec.pool_chunks` keeps it alive until retirement.
    if (!lease)
        mgr->release_chunk_ref(chunk);
    return cb;
}

void release_command_pool_lease_impl(const std::shared_ptr<VkDeviceContext::CommandPoolManager>& mgr_sp,
                                     std::shared_ptr<CommandPoolChunk>& lease, uint64_t epoch) noexcept {
    if (!lease)
        return;
    auto chunk = std::move(lease);
    if (!mgr_sp)
        return;
    VkDeviceContext::CommandPoolManager* mgr = mgr_sp.get();
    if (chunk->mgr_id != mgr->id)
        return;
    const uint32_t fam_idx = chunk->compute_family ? 1u : 0u;
    TlsCmdPoolSlot& tls = g_tls_cmd_pools;
    if (__builtin_expect(tls.mgr_id != mgr->id, 0)) {
        tls.detach_all();
        tls.mgr_id = mgr->id;
        tls.mgr = mgr_sp;
    }
    park_in_tls_ring(mgr, tls, fam_idx, std::move(chunk), epoch);
}

void release_recording_pools_impl(VkDeviceContext::CommandPoolManager* mgr, Recording& rec) noexcept {
    if (rec.pool_chunks.empty())
        return;
    if (mgr) {
        for (const auto& c : rec.pool_chunks)
            mgr->release_chunk_ref(c);
    }
    rec.pool_chunks.clear();
    rec.cmd = VK_NULL_HANDLE;
}
} // namespace

void VkDeviceContext::init_command_pools() {
    auto m = std::make_shared<CommandPoolManager>();
    m->id = g_next_cmd_pool_mgr_id.fetch_add(1, std::memory_order_relaxed);
    m->device = device_;
    m->families[0] = family_;
    m->families[1] = family_for_queue(true);
    cmd_pools_ = std::move(m);
}

void VkDeviceContext::shutdown_command_pools() {
    if (cmd_pools_) {
        cmd_pools_->shutdown();
        cmd_pools_.reset();
    }
}

CommandPoolStats VkDeviceContext::command_pool_stats() const noexcept {
    if (!cmd_pools_)
        return {};
    return cmd_pools_->stats();
}

CommandPoolTestHarness CommandPoolTestHarness::create(uint32_t universal_family, uint32_t compute_family,
                                                      const CommandPoolTestOps& ops) {
    auto m = std::make_shared<VkDeviceContext::CommandPoolManager>();
    m->id = g_next_cmd_pool_mgr_id.fetch_add(1, std::memory_order_relaxed);
    m->device = VK_NULL_HANDLE;
    m->families[0] = universal_family;
    m->families[1] = compute_family;
    m->use_test_ops = true;
    m->test_ops = ops;
    return {std::move(m)};
}

VkCommandBuffer CommandPoolTestHarness::acquire(Recording& rec, bool compute_family, uint64_t frame_epoch,
                                                std::shared_ptr<CommandPoolChunk>* lease) const {
    auto m = std::static_pointer_cast<VkDeviceContext::CommandPoolManager>(mgr);
    return acquire_command_buffer_impl(m, rec, compute_family, frame_epoch, lease);
}

void CommandPoolTestHarness::release_lease(std::shared_ptr<CommandPoolChunk>& lease,
                                           uint64_t frame_epoch) const noexcept {
    auto m = std::static_pointer_cast<VkDeviceContext::CommandPoolManager>(mgr);
    release_command_pool_lease_impl(m, lease, frame_epoch);
}

void CommandPoolTestHarness::release_recording(Recording& rec) const noexcept {
    auto* m = static_cast<VkDeviceContext::CommandPoolManager*>(mgr.get());
    release_recording_pools_impl(m, rec);
}

CommandPoolStats CommandPoolTestHarness::stats() const noexcept {
    const auto* m = static_cast<const VkDeviceContext::CommandPoolManager*>(mgr.get());
    return m ? m->stats() : CommandPoolStats{};
}

void CommandPoolTestHarness::shutdown() {
    if (auto* m = static_cast<VkDeviceContext::CommandPoolManager*>(mgr.get())) {
        m->shutdown();
        mgr.reset();
    }
}

QueryPool* VkDeviceContext::create_query_pool(uint32_t d3d_type, uint32_t count) {
    auto* qp = new QueryPool(this);
    qp->d3d_type = d3d_type;
    qp->count = std::max(1u, count);
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryCount = qp->count;
    switch (d3d_type) {
    case 0: // occlusion
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        break;
    case 1: // timestamp
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        break;
    case 2: // pipeline statistics: Vulkan's bit order is D3D12_QUERY_DATA_PIPELINE_STATISTICS' field order
        qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qci.pipelineStatistics = 0x7FF; // all eleven counters: 11 qwords = the 0x58-byte record q23 reads
        break;
    default:
        qp->release();
        return nullptr;
    }
    if (vkCreateQueryPool(device_, &qci, nullptr, &qp->pool) != VK_SUCCESS) {
        qp->pool = VK_NULL_HANDLE;
        qp->release();
        return nullptr;
    }
    // Queries start reset (Vulkan 1.2 host reset), so a resolve of a never-written query reads zeros, not garbage.
    vkResetQueryPool(device_, qp->pool, 0, qp->count);
    return qp;
}

VkCommandPool VkDeviceContext::make_command_pool(uint32_t family, VkCommandPoolCreateFlags flags) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = flags;
    pci.queueFamilyIndex = family;
    VkCommandPool pool = VK_NULL_HANDLE;
    return vkCreateCommandPool(device_, &pci, nullptr, &pool) == VK_SUCCESS ? pool : VK_NULL_HANDLE;
}

Recording* VkDeviceContext::create_recording(bool compute) {
    auto* rec = new Recording();
    rec->compute_family = compute && dedicated_compute();
    return rec;
}

VkCommandBuffer VkDeviceContext::acquire_command_buffer(Recording& rec, bool compute_family, CommandPoolLease* lease) {
    if (!cmd_pools_)
        return VK_NULL_HANDLE;
    const bool use_compute = compute_family && dedicated_compute();
    return acquire_command_buffer_impl(cmd_pools_, rec, use_compute, frame_number(), lease);
}

void VkDeviceContext::release_command_pool_lease(CommandPoolLease& lease) noexcept {
    release_command_pool_lease_impl(cmd_pools_, lease, frame_number());
}

void VkDeviceContext::release_recording_pools(Recording& rec) {
    release_recording_pools_impl(cmd_pools_.get(), rec);
}

// Single synchronized release point for per-recording payload (called only while idle or by the thread that claimed
// `kReleasing` in `Recording::life`). Any new per-recording payload must be released here, never beside it.
void VkDeviceContext::reset_recording(Recording* rec, bool preserve_close_meta) {
    for (auto& fn : rec->on_reset)
        fn();
    rec->on_reset.clear();
    rec->extra_sem_waits.clear();
    rec->streamed_written_images.clear();
    rec->on_complete.clear();
    if (__builtin_expect(rec->sanity_dlss_slot != UINT32_MAX, 0)) {
        render_sanity_sentinel_.release_dlss_recording(rec->sanity_dlss_slot);
        rec->sanity_dlss_slot = UINT32_MAX;
    }
    rec->copy_backs.clear();
    rec->p3_dsv_clears.clear(); // gate 79
    rec->p3_rt_images.clear();
    rec->p3_ds_written.clear();
    rec->dlss_hudless_captures.clear();
    for (auto& op : rec->retiles) {
        if (op.handoff)
            op.handoff->mark_aborted(op.handoff_gen);
        release_retile(op.rb);
    }
    rec->retiles.clear();
    if (__builtin_expect(placed_census_enabled(), 0))
        for (Image* img : rec->first_use)
            placed_census_.on_recording_ref_delta(img->image_id, -1);
    for (HostObject* o : rec->retained)
        o->release();
    rec->retained.clear();
    if (!rec->retained_buffer_views.empty()) {
        std::vector<NativeBufferView*> dead;
        for (NativeBufferView* v : rec->retained_buffer_views) {
            if (v->release_live_only())
                dead.push_back(v);
        }
        rec->retained_buffer_views.clear();
        if (!dead.empty())
            retire_buffer_views_batch(dead.data(), dead.size());
    }
    rec->pool_buffer_hold.reset();
    rec->first_use.clear();
    rec->written_images.clear();
    rec->tracks_written_images = false;
    rec->has_witnesses = false;
    rec->op_trace.clear();
    rec->push_history.clear();
    rec->push_history_dropped = 0;
    rec->list_pipelines.clear();
    rec->list_pipelines_overflow = 0;
    rec->op_root_views.clear();
    rec->op_root_tables.clear();
    rec->segments.clear();
    release_recording_pools(*rec);
    rec->per_use_queries = false;
    if (!preserve_close_meta)
        rec->ts_reserved.store(false, std::memory_order_release);
    rec->timestamps_used = 0;
    rec->profile_ts_used = 0;
    rec->requires_readback = false;
    rec->readback_inflight.store(0, std::memory_order_relaxed);
    rec->profile_args_used = 0;
    rec->profile_frame = UINT64_MAX;
    if (!preserve_close_meta)
        rec->closed_frame = UINT64_MAX;
    rec->profile_ops.clear();
    frame_capture_.release_recording(*rec);
    rec->translated = false;
}

void VkDeviceContext::destroy_recording(Recording* rec) {
    reset_recording(rec);
    for (VkQueryPool qp : rec->timestamp_pools)
        vkDestroyQueryPool(device_, qp, nullptr);
    for (VkQueryPool qp : rec->profile_ts_pools)
        vkDestroyQueryPool(device_, qp, nullptr);
    if (rec->profile_args) {
        vkDestroyBuffer(device_, rec->profile_args, nullptr);
        gpu_memory_.card().free(rec->profile_args_memory);
    }
    delete rec;
}

// The thread that moved the recording to kReleasing: release the payload, then make it reusable, in that order; the
// last access is the store, after which the list may reuse it, or this thread destroys it if the list let go meanwhile.
void VkDeviceContext::finish_release(Recording* rec) {
    reset_recording(rec);
    const uint32_t was = rec->life.fetch_and(~Recording::kStateMask, std::memory_order_acq_rel);
    if (!(was & Recording::kListHolds))
        destroy_recording(rec); // nothing can be pending: a recording being released is never submitted
}

void VkDeviceContext::abandon_recording(Recording* rec) { // the list's thread, which holds it
    uint32_t s = rec->life.load(std::memory_order_acquire);
    for (;;) {
        if (s & Recording::kStateMask)
            return; // already given up
        // Nothing pending: release now. Else the retirement of its last submission does.
        const uint32_t to = s | ((s & Recording::kPendingMask) ? Recording::kAbandoned : Recording::kReleasing);
        if (rec->life.compare_exchange_weak(s, to, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (to & Recording::kReleasing)
                finish_release(rec);
            return;
        }
    }
}

void VkDeviceContext::release_submission(Recording* rec) {
    uint32_t s = rec->life.load(std::memory_order_acquire);
    uint32_t to;
    do {
        to = s - 1;
        // Its last submission retired after the list gave it up: this thread releases the payload.
        if (!(to & Recording::kPendingMask) && (to & Recording::kStateMask) == Recording::kAbandoned &&
            (to & Recording::kListHolds))
            to = (to & ~Recording::kStateMask) | Recording::kReleasing;
    } while (!rec->life.compare_exchange_weak(s, to, std::memory_order_acq_rel, std::memory_order_acquire));
    if (auto hook = test_seams_.retire_hook.load(std::memory_order_acquire))
        hook(0);
    if (to & Recording::kPendingMask)
        return;
    reap_retired_buffer_views();
    if ((to & Recording::kStateMask) == Recording::kReleasing)
        finish_release(rec);
    else if (!(to & Recording::kListHolds))
        destroy_recording(rec);
}

void VkDeviceContext::release_list(Recording* rec) {
    const uint32_t was = rec->life.fetch_and(~Recording::kListHolds, std::memory_order_acq_rel);
    // Pending work, or a payload release in progress: the completion thread destroys it when it is done.
    if (!(was & Recording::kPendingMask) && (was & Recording::kStateMask) != Recording::kReleasing)
        destroy_recording(rec);
}

uint64_t VkDeviceContext::add_unmap_hook(UnmapHook hook) {
    std::lock_guard<std::mutex> lock(hooks_.unmap_mutex);
    hooks_.unmap.emplace_back(hooks_.unmap_next, std::move(hook));
    return hooks_.unmap_next++;
}

void VkDeviceContext::remove_unmap_hook(uint64_t id) {
    std::lock_guard<std::mutex> lock(hooks_.unmap_mutex);
    std::erase_if(hooks_.unmap, [id](const auto& e) { return e.first == id; });
}

void VkDeviceContext::retire_image(Image* img) {
    if (textures::TextureCommitTracker::instance().active())
        textures::TextureCommitTracker::instance().on_host_image_retired(img->image_id);
    fault_history_.on_image_retire(img->image_id, 0, snapshot_queues());
    const uint64_t submitted = submitted_serial();
    {
        std::lock_guard<std::mutex> lock(deferred_mutex_);
        if (completed_serial() < submitted) {
            if (!img->deferred_bytes_counted) {
                img->deferred_bytes_counted = true;
                deferred_image_bytes_.fetch_add(img->memory_bytes, std::memory_order_relaxed);
            }
            deferred_images_.emplace_back(submitted, img);
            uint64_t prev_min = deferred_min_ticket_.load(std::memory_order_relaxed);
            while (submitted < prev_min &&
                   !deferred_min_ticket_.compare_exchange_weak(prev_min, submitted, std::memory_order_release,
                                                               std::memory_order_relaxed))
                ;
            if (__builtin_expect(placed_census_enabled(), 0))
                placed_census_.on_gpu_retire_enter(img->image_id);
            if (img->memory_bytes)
                gpu_memory_.note_freeable();
            return;
        }
    }
    // Even when the GPU has already drained (completed_serial() >= submitted), offload ~Image (vkDestroyImage,
    // vkFreeMemory, sparse binds, fault history) to gfx_reaper so renderThread_Entry never falls into a
    // self-amplifying inline destruction storm during streaming bursts. Falls back to inline delete only when the
    // reaper is stopped/inactive, in a forked child, or when already running on gfx_reaper itself.
    const uint64_t mem_bytes = img->memory_bytes;
    if (image_reaper_.post_destroy(img)) {
        if (mem_bytes)
            gpu_memory_.note_freeable();
        return;
    }
    delete img;
}

size_t VkDeviceContext::deferred_image_count() const {
    std::lock_guard<std::mutex> lock(deferred_mutex_);
    return deferred_images_.size();
}

void VkDeviceContext::needs_initialisation(Image* img) {
    img->retain();
    std::lock_guard<std::mutex> lock(stale_mutex_);
    pending_init_.push_back(img);
}

namespace {

void push_alias_note(vk_detail::CheckingAliasState& st, uint8_t kind, const char* what,
                     const Image::AliasRegion& r = {}) noexcept {
    Image::AliasNote& n = st.recent[st.recent_next];
    n.what = what;
    n.kind = kind;
    n.base_mip = r.base_mip;
    n.mip_count = r.mip_count;
    n.base_layer = r.base_layer;
    n.layer_count = r.layer_count;
    n.x0 = r.x0;
    n.y0 = r.y0;
    n.x1 = r.x1;
    n.y1 = r.y1;
    st.recent_next = (st.recent_next + 1) % Image::kAliasRecentCap;
    if (st.recent_count < Image::kAliasRecentCap)
        ++st.recent_count;
}

void snapshot_spoiler(vk_detail::CheckingAliasState& dst, const Image& src,
                      const vk_detail::CheckingAliasState* src_st) noexcept {
    dst.spoiled_by_id = src.image_id;
    dst.spoiled_by_va = src.guest_va;
    dst.spoiled_by_format = src.dxgi_format;
    dst.spoiled_by_width = src.width;
    dst.spoiled_by_height = src.height;
    dst.spoiled_by_layers = src.layers;
    dst.spoiled_by_mips = src.mips;
    dst.spoiled_by_rt_pool = src.rt_pool_planned;
    if (src_st) {
        for (uint32_t i = 0; i < Image::kAliasRecentCap; ++i)
            dst.spoiled_by_recent[i] = src_st->recent[i];
        dst.spoiled_by_recent_count = src_st->recent_count;
        dst.spoiled_by_recent_next = src_st->recent_next;
    } else {
        dst.spoiled_by_recent_count = 0;
        dst.spoiled_by_recent_next = 0;
    }
}

void clear_spoiler(vk_detail::CheckingAliasState& dst) noexcept {
    dst.spoiled_by_id = 0;
    dst.spoiled_by_va = 0;
    dst.spoiled_by_format = 0;
    dst.spoiled_by_width = 0;
    dst.spoiled_by_height = 0;
    dst.spoiled_by_layers = 0;
    dst.spoiled_by_mips = 0;
    dst.spoiled_by_rt_pool = false;
    dst.spoiled_by_recent_count = 0;
    dst.spoiled_by_recent_next = 0;
}

std::string format_alias_recent(const Image::AliasNote* notes, uint32_t count, uint32_t next) {
    if (!count)
        return "none";
    static const char* const kKinds[] = {"?", "Write", "Init", "Read", "Discard", "Reg"};
    const uint32_t start = count < Image::kAliasRecentCap ? 0u : next;
    std::string out;
    for (uint32_t i = 0; i < count; ++i) {
        const Image::AliasNote& n = notes[(start + i) % Image::kAliasRecentCap];
        if (i)
            out += ", ";
        const char* k = n.kind < 6 ? kKinds[n.kind] : "?";
        char buf[160];
        if (n.kind == 5) {
            std::snprintf(buf, sizeof buf, "%s(%s)", k, n.what ? n.what : "");
        } else if (n.x1 || n.y1) {
            std::snprintf(buf, sizeof buf, "%s(%s m%u+%u l%u+%u [%u,%u,%u,%u])", k, n.what ? n.what : "", n.base_mip,
                          n.mip_count, n.base_layer, n.layer_count, n.x0, n.y0, n.x1, n.y1);
        } else {
            std::snprintf(buf, sizeof buf, "%s(%s m%u+%u l%u+%u)", k, n.what ? n.what : "", n.base_mip, n.mip_count,
                          n.base_layer, n.layer_count);
        }
        out += buf;
    }
    return out;
}

} // namespace

void VkDeviceContext::register_placed(Image* img) {
    uint64_t visits = 0;
    const bool track_nonpool = !img->rt_pool_planned;
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        const Image* prior_writer = nullptr;
        const uint64_t img_end =
            (img->guest_va <= UINT64_MAX - img->guest_bytes) ? (img->guest_va + img->guest_bytes) : UINT64_MAX;
        alias_.placed_intervals.query_overlap(
            img->guest_va, img_end,
            [&](Image* other) {
                const bool both_isolated_placed_alias = img->rt_pool_is_placed_alias &&
                                                        other->rt_pool_is_placed_alias && !img->rt_pool_shared_memory &&
                                                        !other->rt_pool_shared_memory;
                if (!both_isolated_placed_alias) {
                    other->aliased.store(true, std::memory_order_release);
                    img->aliased.store(true, std::memory_order_release);
                }
                if (track_nonpool && !other->rt_pool_planned) {
                    auto oit = alias_.checking_state.find(other);
                    if (oit != alias_.checking_state.end() && oit->second.written)
                        prior_writer = other;
                }
            },
            visits);
        // Planned RT-pool textures are managed by RtRegistry rather than alias_.placed_intervals. When a non-planned
        // placed image lands at an overlapping VA (checking mode), check alias_.pool_checking_state so a prior write by
        // a planned RT-pool parent still starts this image uninitialised and marks it aliased.
        if (track_nonpool && !img->rt_pool_dedicated_subres_dsv && !prior_writer && img->guest_va && img->guest_bytes &&
            !alias_.pool_checking_state.empty()) {
            for (const auto& [other, pst] : alias_.pool_checking_state) {
                if (!other || !pst.has_own_write || !other->guest_va || !other->guest_bytes)
                    continue;
                const uint64_t o_end = (other->guest_va <= UINT64_MAX - other->guest_bytes)
                                           ? (other->guest_va + other->guest_bytes)
                                           : UINT64_MAX;
                if (other->guest_va < img_end && img->guest_va < o_end) {
                    img->aliased.store(true, std::memory_order_release);
                    prior_writer = other;
                    break;
                }
            }
        }
        if (track_nonpool) {
            CheckingAliasState& st = alias_.checking_state[img];
            push_alias_note(st, 5, "registered");
            if (prior_writer) {
                st.initialised = false;
                st.init_regions.clear();
                auto pit = alias_.checking_state.find(prior_writer);
                snapshot_spoiler(st, *prior_writer, pit != alias_.checking_state.end() ? &pit->second : nullptr);
            } else {
                st.initialised = true;
                st.init_regions.clear();
                clear_spoiler(st);
            }
        }
        alias_.placed_intervals.insert(img->guest_va, img->guest_bytes, img);
        if (img->guest_va) {
            bool already_present = false;
            auto [lo, hi] = alias_.placed_by_va.equal_range(img->guest_va);
            for (auto it = lo; it != hi; ++it) {
                if (it->second == img) {
                    already_present = true;
                    break;
                }
            }
            if (!already_present)
                alias_.placed_by_va.emplace(img->guest_va, img);
        }
    }
    if (visits)
        alias_.query_visits.fetch_add(visits, std::memory_order_relaxed);
    if (img->guest_va)
        fault_history_.on_image_update_guest(img->image_id, img->guest_va, img->guest_bytes, nullptr);
    if (__builtin_expect(placed_census_enabled(), 0))
        placed_census_.on_placed_index_change(img->image_id, true);
}

void VkDeviceContext::unregister_placed(Image* img) {
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        alias_.placed_intervals.erase(img->guest_va, img);
        if (!alias_.checking_state.empty())
            alias_.checking_state.erase(img);
        if (img->guest_va) {
            auto [lo, hi] = alias_.placed_by_va.equal_range(img->guest_va);
            for (auto it = lo; it != hi;) {
                if (it->second == img)
                    it = alias_.placed_by_va.erase(it);
                else
                    ++it;
            }
        }
    }
    if (__builtin_expect(placed_census_enabled(), 0))
        placed_census_.on_placed_index_change(img->image_id, false);
}

namespace {

bool placed_clear_values_equal(bool has_a, const D3D12ClearValue& a, bool has_b, const D3D12ClearValue* b) noexcept {
    if (has_a != has_b)
        return false;
    if (!has_a)
        return true;
    if (a.format != b->format)
        return false;
    if (dxgi_format_has_depth(a.format)) {
        if (std::memcmp(&a.depth_stencil.depth, &b->depth_stencil.depth, sizeof(float)) != 0)
            return false;
        return !dxgi_format_has_stencil(a.format) || a.depth_stencil.stencil == b->depth_stencil.stencil;
    }
    return std::memcmp(a.color, b->color, sizeof(a.color)) == 0;
}

} // namespace

Image* VkDeviceContext::acquire_identical_placed_image(uint64_t guest_va, const D3D12ResourceDesc& desc,
                                                       const D3D12ClearValue* clear_value, bool is_rt_pool,
                                                       bool wants_guest_pixels) {
    if (!guest_va)
        return nullptr;
    std::lock_guard<std::mutex> lock(alias_.mutex);
    auto [lo, hi] = alias_.placed_by_va.equal_range(guest_va);
    for (auto it = lo; it != hi; ++it) {
        Image* im = it->second;
        const D3D12ResourceDesc& a = im->placed_desc;
        if (im->placed_rt_pool_requested != is_rt_pool || im->contents_from_guest != wants_guest_pixels)
            continue;
        if (a.dimension != desc.dimension || a.alignment != desc.alignment || a.width != desc.width ||
            a.height != desc.height || a.depth_or_array_size != desc.depth_or_array_size ||
            a.mip_levels != desc.mip_levels || a.format != desc.format ||
            a.sample_desc.count != desc.sample_desc.count || a.sample_desc.quality != desc.sample_desc.quality ||
            a.layout != desc.layout || a.flags != desc.flags)
            continue;
        if (!placed_clear_values_equal(im->has_placed_clear_value, im->placed_clear_value, clear_value != nullptr,
                                       clear_value))
            continue;
        uint32_t n = im->placed_owner.load(std::memory_order_acquire);
        while (n != 0) {
            if (im->placed_owner.compare_exchange_weak(n, n + 1, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                im->retain();
                return im;
            }
        }
    }
    return nullptr;
}

void VkDeviceContext::set_continue_past_alias_for_test(bool v) noexcept {
    std::lock_guard<std::mutex> lock(alias_.mutex);
    config_.continue_past_alias = v;
    alias_.logged_pairs.clear();
}

uint64_t VkDeviceContext::alias_diag_logged_count() const noexcept {
    std::lock_guard<std::mutex> lock(alias_.mutex);
    return alias_.logged_pairs.size();
}

Image* VkDeviceContext::find_placed_or_guest_image(uint64_t guest_va) {
    if (!guest_va)
        return nullptr;
    if (Image* pooled = rt_registry().find_committed_image_at_base_va(guest_va))
        return pooled;
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        auto [lo, hi] = alias_.placed_by_va.equal_range(guest_va);
        for (auto it = lo; it != hi; ++it)
            if (it->second->try_retain())
                return it->second;
    }
    if (Image* found = find_slot70_image_at_va(this, guest_va))
        return found;
    return nullptr;
}

void VkDeviceContext::collect_placed_guest_images_at_va(uint64_t guest_va, std::vector<Image*>& out) {
    if (!guest_va)
        return;
    std::lock_guard<std::mutex> lock(alias_.mutex);
    auto [lo, hi] = alias_.placed_by_va.equal_range(guest_va);
    for (auto it = lo; it != hi; ++it) {
        Image* im = it->second;
        if (!im || !im->contents_from_guest.load(std::memory_order_acquire))
            continue;
        if (std::find(out.begin(), out.end(), im) != out.end())
            continue;
        if (im->try_retain())
            out.push_back(im);
    }
}

void VkDeviceContext::collect_placed_guest_images_overlapping(uint64_t va, uint64_t bytes, std::vector<Image*>& out) {
    if (!bytes)
        return;
    const uint64_t end = (va <= UINT64_MAX - bytes) ? (va + bytes) : UINT64_MAX;
    std::lock_guard<std::mutex> lock(alias_.mutex);
    if (alias_.placed_intervals.empty())
        return;
    alias_.placed_intervals.query_overlap(va, end, [&](Image* im) {
        if (!im || !im->contents_from_guest.load(std::memory_order_acquire))
            return;
        if (std::find(out.begin(), out.end(), im) != out.end())
            return;
        if (im->try_retain())
            out.push_back(im);
    });
}

namespace {

VkFormat canonical_color_vk_format(VkFormat f) noexcept {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case VK_FORMAT_BC2_SRGB_BLOCK:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case VK_FORMAT_BC3_SRGB_BLOCK:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    default:
        return f;
    }
}

uint32_t canonical_image_format_key(const VkDeviceContext& ctx, const D3D12ResourceDesc& d) {
    const uint32_t held = depth_held_format(d.format, d.flags);
    if (dxgi_format_has_depth(held))
        return 0x80000000u | held;
    const VkFormat vk = ctx.device_format(map_dxgi_format_strict(held));
    if (vk != VK_FORMAT_UNDEFINED)
        return uint32_t(canonical_color_vk_format(vk));
    return 0x40000000u | held;
}

} // namespace

bool VkDeviceContext::image_desc_matches_for_sharing(const D3D12ResourceDesc& a, const D3D12ResourceDesc& b) const {
    return a.dimension == b.dimension && a.width == b.width && a.height == b.height &&
           a.depth_or_array_size == b.depth_or_array_size && a.mip_levels == b.mip_levels &&
           a.sample_desc.count == b.sample_desc.count && a.sample_desc.quality == b.sample_desc.quality &&
           a.layout == b.layout && canonical_image_format_key(*this, a) == canonical_image_format_key(*this, b);
}

VkFormatCompatClass vk_format_compat_class(VkFormat f) noexcept {
    switch (f) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8_SRGB:
        return VkFormatCompatClass::Uncompressed8;
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
    case VK_FORMAT_A1B5G5R5_UNORM_PACK16:
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
    case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
        return VkFormatCompatClass::Uncompressed16;
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return VkFormatCompatClass::Uncompressed32;
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R64_UINT:
    case VK_FORMAT_R64_SINT:
    case VK_FORMAT_R64_SFLOAT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
        return VkFormatCompatClass::Uncompressed64;
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R32G32B32_UINT:
    case VK_FORMAT_R32G32B32_SINT:
        return VkFormatCompatClass::Uncompressed96;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
        return VkFormatCompatClass::Uncompressed128;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        return VkFormatCompatClass::Bc1Rgb;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        return VkFormatCompatClass::Bc1Rgba;
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
        return VkFormatCompatClass::Bc2;
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
        return VkFormatCompatClass::Bc3;
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return VkFormatCompatClass::Bc4;
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
        return VkFormatCompatClass::Bc5;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        return VkFormatCompatClass::Bc6h;
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return VkFormatCompatClass::Bc7;
    default:
        return VkFormatCompatClass::Unknown;
    }
}

bool vk_formats_view_compatible(VkFormat image_format, VkFormat view_format,
                                VkImageCreateFlags image_create_flags) noexcept {
    if (image_format == VK_FORMAT_UNDEFINED || view_format == VK_FORMAT_UNDEFINED)
        return false;
    if (image_format == view_format)
        return true;
    const VkFormatCompatClass ca = vk_format_compat_class(image_format);
    const VkFormatCompatClass cb = vk_format_compat_class(view_format);
    if (ca == VkFormatCompatClass::Unknown || cb == VkFormatCompatClass::Unknown)
        return false;
    if (ca == cb)
        return true;
    // VUID-VkImageViewCreateInfo-image-01583: an uncompressed view of a block-compressed image is valid ONLY when
    // BLOCK_TEXEL_VIEW_COMPATIBLE_BIT is set and texel size matches block size (64-bit or 128-bit).
    if (image_create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) {
        if ((ca == VkFormatCompatClass::Bc1Rgb || ca == VkFormatCompatClass::Bc1Rgba ||
             ca == VkFormatCompatClass::Bc4) &&
            cb == VkFormatCompatClass::Uncompressed64)
            return true;
        if ((ca == VkFormatCompatClass::Bc2 || ca == VkFormatCompatClass::Bc3 || ca == VkFormatCompatClass::Bc5 ||
             ca == VkFormatCompatClass::Bc6h || ca == VkFormatCompatClass::Bc7) &&
            cb == VkFormatCompatClass::Uncompressed128)
            return true;
    }
    return false;
}

bool VkDeviceContext::image_view_compatible(const Image& im, const D3D12ResourceDesc& want) const {
    // An A8_UNORM render target is held in VK_FORMAT_A8_UNORM where the card can (held_image_format), and that format is
    // alone in its compatibility class. A render target `want` must be held as the image is, for its pipelines draw in
    // that format; a sampled one reads it through an A8_UNORM view, or an R8_UNORM one through srv_channel_base.
    if (im.format == VK_FORMAT_A8_UNORM || ((want.flags & 1u) && want.format == 65u)) {
        if (want.flags & 1u) {
            if (held_image_format(want) != im.format)
                return false;
        } else if (want.format != 65u && want.format != 60u && want.format != 61u) {
            return false;
        }
    }
    if (image_desc_matches_for_sharing(im.xg_desc, want))
        return true;
    // P0-05: Another format the image's bytes can be viewed as: same extent, mips, samples and layout; neither a depth
    // format (depth images are not mutable); same console tiled layout (is_bc & block metrics); image held in its own
    // format (not widened for rendering); AND same Vulkan format compatibility class (VUID-VkImageViewCreateInfo-
    // image-01761: e.g. BC3 != BC7 and BC1 != BC4 even though they share block size and shape).
    const D3D12ResourceDesc& a = im.xg_desc;
    if (a.dimension != want.dimension || a.width != want.width || a.height != want.height ||
        a.depth_or_array_size != want.depth_or_array_size || a.mip_levels != want.mip_levels ||
        a.sample_desc.count != want.sample_desc.count || a.sample_desc.quality != want.sample_desc.quality ||
        a.layout != want.layout)
        return false;
    const uint32_t fa = depth_held_format(a.format, a.flags), fb = depth_held_format(want.format, want.flags);
    if (dxgi_format_has_depth(fa) || dxgi_format_has_depth(fb) || (im.aspects & ~VK_IMAGE_ASPECT_COLOR_BIT))
        return false;
    const FormatMetrics ma = format_metrics(fa), mb = format_metrics(fb);
    if (!ma.bytes_per_element || ma.bytes_per_element != mb.bytes_per_element || ma.is_bc != mb.is_bc ||
        ma.block_width != mb.block_width || ma.block_height != mb.block_height)
        return false;
    const VkFormat vk_a = device_format(map_dxgi_format_strict(fa));
    const VkFormat vk_b = device_format(map_dxgi_format_strict(fb));
    if (vk_a == VK_FORMAT_UNDEFINED || vk_b == VK_FORMAT_UNDEFINED || im.format != vk_a)
        return false;
    const VkFormatCompatClass ca = vk_format_compat_class(vk_a);
    if (ca == VkFormatCompatClass::Unknown || ca != vk_format_compat_class(vk_b))
        return false;
    if (vk_a != vk_b && !im.allows_view_format(vk_b)) {
        format_list_misses_.fetch_add(1, std::memory_order_relaxed);
        static std::mutex log_mu;
        static std::unordered_set<uint64_t> logged_pairs;
        const uint64_t key = (uint64_t(fa) << 32) | (uint64_t(fb) << 16) | (a.flags & 0xFFFFu);
        bool first = false;
        {
            std::lock_guard<std::mutex> lk(log_mu);
            first = logged_pairs.insert(key).second;
        }
        if (first)
            DIAG(gpu_format_list_miss, "src_dxgi=%u src_vk=%d flags=%#x w=%u h=%u dst_dxgi=%u dst_vk=%d", fa, int(vk_a),
                 a.flags, im.width, im.height, fb, int(vk_b));
        return false;
    }
    return true;
}

uint64_t VkDeviceContext::canonical_image_desc_hash(uint64_t guest_va, const D3D12ResourceDesc& d) const {
    struct Key {
        uint64_t va;
        uint64_t width;
        uint32_t dimension;
        uint32_t height;
        uint16_t depth_or_array_size;
        uint16_t mip_levels;
        uint32_t fmt_key;
        uint32_t sample_count;
        uint32_t sample_quality;
        uint32_t layout;
        uint32_t zero;
    };
    const Key k{guest_va,
                d.width,
                d.dimension,
                d.height,
                d.depth_or_array_size,
                d.mip_levels,
                canonical_image_format_key(*this, d),
                d.sample_desc.count,
                d.sample_desc.quality,
                d.layout,
                0u};
    uint64_t h = 14695981039346656037ull;
    const auto* p = reinterpret_cast<const uint8_t*>(&k);
    for (size_t i = 0; i < sizeof k; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

Image* VkDeviceContext::find_matching_placed_image(uint64_t guest_va, const D3D12ResourceDesc& xg_desc) const {
    if (!guest_va)
        return nullptr;
    std::lock_guard<std::mutex> lock(alias_.mutex);
    auto [lo, hi] = alias_.placed_by_va.equal_range(guest_va);
    for (auto it = lo; it != hi; ++it) {
        Image* im = it->second;
        if ((im->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && image_view_compatible(*im, xg_desc) && im->try_retain())
            return im;
    }
    return nullptr;
}

namespace {

uint8_t alias_effective_aspects(const Image& img, uint8_t aspects) noexcept {
    return uint8_t((aspects ? aspects : uint8_t(img.aspects)) & uint8_t(img.aspects));
}

bool alias_region_full_image(const Image& img, const Image::AliasRegion& r) noexcept {
    if (alias_effective_aspects(img, r.aspects) != uint8_t(img.aspects))
        return false;
    const uint32_t bm = r.mip_count ? r.base_mip : 0u;
    const uint32_t mc = r.mip_count ? r.mip_count : img.mips;
    const uint32_t bl = r.layer_count ? r.base_layer : 0u;
    const uint32_t lc = r.layer_count ? r.layer_count : img.layers;
    if (bm != 0 || mc < img.mips || bl != 0 || lc < img.layers)
        return false;
    if (r.x1 == 0 && r.y1 == 0)
        return true;
    return img.mips == 1 && r.x0 == 0 && r.y0 == 0 && r.x1 >= img.width && r.y1 >= img.height;
}

bool alias_region_contains(const Image& img, const Image::AliasRegion& outer,
                           const Image::AliasRegion& inner) noexcept {
    const uint8_t oa = alias_effective_aspects(img, outer.aspects);
    const uint8_t ia = alias_effective_aspects(img, inner.aspects);
    if ((oa & ia) != ia)
        return false;
    const uint32_t obm = outer.mip_count ? outer.base_mip : 0u;
    const uint32_t ome = obm + (outer.mip_count ? outer.mip_count : img.mips);
    const uint32_t ibm = inner.mip_count ? inner.base_mip : 0u;
    const uint32_t ime = ibm + (inner.mip_count ? inner.mip_count : img.mips);
    if (obm > ibm || ome < ime)
        return false;
    const uint32_t obl = outer.layer_count ? outer.base_layer : 0u;
    const uint32_t ole = obl + (outer.layer_count ? outer.layer_count : img.layers);
    const uint32_t ibl = inner.layer_count ? inner.base_layer : 0u;
    const uint32_t ile = ibl + (inner.layer_count ? inner.layer_count : img.layers);
    if (obl > ibl || ole < ile)
        return false;
    if (outer.x1 == 0 && outer.y1 == 0)
        return true;
    if (inner.x1 == 0 && inner.y1 == 0)
        return ime == ibm + 1 && outer.x0 == 0 && outer.y0 == 0 && outer.x1 >= std::max(1u, img.width >> ibm) &&
               outer.y1 >= std::max(1u, img.height >> ibm);
    return outer.x0 <= inner.x0 && outer.y0 <= inner.y0 && outer.x1 >= inner.x1 && outer.y1 >= inner.y1;
}

bool alias_rect_covered(uint32_t rx0, uint32_t ry0, uint32_t rx1, uint32_t ry1, uint32_t mip, uint32_t layer,
                        uint8_t aspect_bit, const Image& img, const std::vector<Image::AliasRegion>& inits) {
    const uint32_t mw = std::max(1u, img.width >> mip);
    const uint32_t mh = std::max(1u, img.height >> mip);
    struct Rect {
        uint32_t x0, y0, x1, y1;
    };
    std::vector<Rect> clipped;
    clipped.reserve(inits.size());
    for (const Image::AliasRegion& r : inits) {
        if ((alias_effective_aspects(img, r.aspects) & aspect_bit) == 0)
            continue;
        const uint32_t bm = r.mip_count ? r.base_mip : 0u;
        const uint32_t me = bm + (r.mip_count ? r.mip_count : img.mips);
        if (mip < bm || mip >= me)
            continue;
        const uint32_t bl = r.layer_count ? r.base_layer : 0u;
        const uint32_t le = bl + (r.layer_count ? r.layer_count : img.layers);
        if (layer < bl || layer >= le)
            continue;
        const uint32_t ix0 = (r.x1 == 0 && r.y1 == 0) ? 0u : r.x0;
        const uint32_t iy0 = (r.x1 == 0 && r.y1 == 0) ? 0u : r.y0;
        const uint32_t ix1 = (r.x1 == 0 && r.y1 == 0) ? mw : std::min(r.x1, mw);
        const uint32_t iy1 = (r.x1 == 0 && r.y1 == 0) ? mh : std::min(r.y1, mh);
        if (ix0 <= rx0 && iy0 <= ry0 && ix1 >= rx1 && iy1 >= ry1)
            return true; // fast path: one init covers the whole read rect
        const uint32_t cx0 = std::max(rx0, ix0), cy0 = std::max(ry0, iy0);
        const uint32_t cx1 = std::min(rx1, ix1), cy1 = std::min(ry1, iy1);
        if (cx0 < cx1 && cy0 < cy1)
            clipped.push_back({cx0, cy0, cx1, cy1});
    }
    if (clipped.empty())
        return false;
    std::vector<uint32_t> ys;
    ys.reserve(clipped.size() * 2 + 2);
    ys.push_back(ry0);
    ys.push_back(ry1);
    for (const Rect& c : clipped) {
        ys.push_back(c.y0);
        ys.push_back(c.y1);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::vector<std::pair<uint32_t, uint32_t>> xs;
    xs.reserve(clipped.size());
    for (size_t i = 0; i + 1 < ys.size(); ++i) {
        const uint32_t ya = ys[i], yb = ys[i + 1];
        xs.clear();
        for (const Rect& c : clipped)
            if (c.y0 <= ya && c.y1 >= yb)
                xs.emplace_back(c.x0, c.x1);
        if (xs.empty())
            return false;
        std::sort(xs.begin(), xs.end());
        uint32_t reach = rx0;
        for (const auto& [xa, xb] : xs) {
            if (xa > reach)
                return false;
            reach = std::max(reach, xb);
            if (reach >= rx1)
                break;
        }
        if (reach < rx1)
            return false;
    }
    return true;
}

bool alias_region_covered(const Image& img, const vk_detail::CheckingAliasState& st, const Image::AliasRegion& read_r) {
    if (st.initialised)
        return true;
    if (st.init_regions.empty())
        return false;
    const uint8_t want_aspects = alias_effective_aspects(img, read_r.aspects);
    const uint32_t bm = read_r.mip_count ? read_r.base_mip : 0u;
    const uint32_t me = std::min(img.mips, bm + (read_r.mip_count ? read_r.mip_count : img.mips));
    const uint32_t bl = read_r.layer_count ? read_r.base_layer : 0u;
    const uint32_t le = std::min(img.layers, bl + (read_r.layer_count ? read_r.layer_count : img.layers));
    for (uint8_t bit : {uint8_t(VK_IMAGE_ASPECT_COLOR_BIT), uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT),
                        uint8_t(VK_IMAGE_ASPECT_STENCIL_BIT)}) {
        if ((want_aspects & bit) == 0)
            continue;
        for (uint32_t m = bm; m < me; ++m) {
            const uint32_t mw = std::max(1u, img.width >> m);
            const uint32_t mh = std::max(1u, img.height >> m);
            const uint32_t rx0 = (read_r.x1 == 0 && read_r.y1 == 0) ? 0u : std::min(read_r.x0, mw);
            const uint32_t ry0 = (read_r.x1 == 0 && read_r.y1 == 0) ? 0u : std::min(read_r.y0, mh);
            const uint32_t rx1 = (read_r.x1 == 0 && read_r.y1 == 0) ? mw : std::min(read_r.x1, mw);
            const uint32_t ry1 = (read_r.x1 == 0 && read_r.y1 == 0) ? mh : std::min(read_r.y1, mh);
            if (rx0 >= rx1 || ry0 >= ry1)
                continue;
            for (uint32_t l = bl; l < le; ++l)
                if (!alias_rect_covered(rx0, ry0, rx1, ry1, m, l, bit, img, st.init_regions))
                    return false;
        }
    }
    return true;
}

void alias_region_discard(const Image& img, vk_detail::CheckingAliasState& st, const Image::AliasRegion& discard_r) {
    std::vector<RuntimeInvariants::AliasRegionSpec> specs;
    specs.reserve(st.init_regions.size());
    for (const Image::AliasRegion& r : st.init_regions)
        specs.push_back({r.base_mip, r.mip_count, r.base_layer, r.layer_count, r.x0, r.y0, r.x1, r.y1, r.aspects});
    const RuntimeInvariants::AliasRegionSpec d{discard_r.base_mip,    discard_r.mip_count, discard_r.base_layer,
                                               discard_r.layer_count, discard_r.x0,        discard_r.y0,
                                               discard_r.x1,          discard_r.y1,        discard_r.aspects};
    RuntimeInvariants::alias_region_discard(img.mips, img.layers, uint8_t(img.aspects), st.initialised, specs, d);
    st.init_regions.clear();
    st.init_regions.reserve(specs.size());
    for (const RuntimeInvariants::AliasRegionSpec& s : specs)
        st.init_regions.push_back(
            {s.base_mip, s.mip_count, s.base_layer, s.layer_count, s.x0, s.y0, s.x1, s.y1, s.aspects});
}

} // namespace

// The trace over the read image's bytes, oldest first: the last 24 events of any image overlapping them, each with its
// admitted segment (one replay_alias_events call), image, shape, kind, call and subresources.
std::vector<vk_detail::AliasTraceEntry> VkDeviceContext::alias_trace_for_test(const Image& read) const {
    std::lock_guard<std::mutex> lock(alias_.mutex);
    return overlapping_alias_trace_locked(read);
}

std::vector<vk_detail::AliasTraceEntry> VkDeviceContext::overlapping_alias_trace_locked(const Image& read) const {
    const size_t n = alias_.trace.size();
    const size_t start = n < vk_detail::AliasTrackerState::kTraceCap ? 0 : alias_.trace_next;
    std::vector<AliasTraceEntry> hits;
    for (size_t i = 0; i < n; ++i) {
        const AliasTraceEntry& t = alias_.trace[(start + i) % n];
        if (t.va < read.guest_va + read.guest_bytes && read.guest_va < t.va + t.bytes)
            hits.push_back(t);
    }
    return hits;
}

std::string VkDeviceContext::format_alias_trace(const Image& read) const {
    static const char* const kKinds[] = {"Write", "Init", "Read", "Discard"};
    const auto hits = overlapping_alias_trace_locked(read);
    const size_t from = hits.size() > 24 ? hits.size() - 24 : 0;
    char head[96];
    std::snprintf(head, sizeof head, " In order at 0x%llx (%zu of %zu events over these bytes):",
                  static_cast<unsigned long long>(read.guest_va), hits.size() - from, hits.size());
    std::string out = head;
    for (size_t i = from; i < hits.size(); ++i) {
        const AliasTraceEntry& t = hits[i];
        const Image::AliasRegion& r = t.region;
        char one[200];
        std::snprintf(one, sizeof one, " [s%llu] #%llu %ux%ux%u %s(%s m%u+%u l%u+%u",
                      static_cast<unsigned long long>(t.batch), static_cast<unsigned long long>(t.image_id), t.width,
                      t.height, t.layers, t.kind < 4 ? kKinds[t.kind] : "?", t.what ? t.what : "", r.base_mip,
                      r.mip_count, r.base_layer, r.layer_count);
        out += one;
        if (r.x1 || r.y1) {
            std::snprintf(one, sizeof one, " [%u,%u,%u,%u]", r.x0, r.y0, r.x1, r.y1);
            out += one;
        }
        out += ");";
    }
    return out;
}

// In submission order: a write or an initialisation through one alias leaves every other overlapping alias not
// initialised; a read of an uninitialised subresource/rectangle of a spoiled alias stops, naming both and the call.
// (A shader's sample is not seen here: descriptors are bindless. Copies out, blended draws and depth-tested draws are.)
void VkDeviceContext::replay_alias_events(const std::vector<Recording::AliasEvent>& events, size_t begin, size_t end) {
    if (begin >= events.size())
        return;
    const size_t stop = std::min(end, events.size());
    if (begin >= stop)
        return;
    std::string stop_msg;
    std::vector<std::string> diag_logs;
    {
        std::lock_guard<std::mutex> lock(alias_.mutex);
        ++alias_.batch;
        auto state_of = [&](const Image* im) -> CheckingAliasState& {
            auto [it, inserted] = alias_.checking_state.try_emplace(im);
            if (inserted)
                it->second.initialised = true;
            return it->second;
        };
        for (size_t idx = begin; idx < stop; ++idx) {
            const Recording::AliasEvent& e = events[idx];
            Image* img = e.image;
            CheckingAliasState& st = state_of(img);
            if (e.kind == Recording::AliasEvent::Init || e.kind == Recording::AliasEvent::Write)
                st.written = true;
            if (e.kind != Recording::AliasEvent::Read)
                push_alias_note(st, uint8_t(e.kind) + 1u, e.what, e.region);
            if (!img->aliased.load(std::memory_order_relaxed))
                continue;
            {
                AliasTraceEntry t;
                t.image_id = img->image_id, t.va = img->guest_va, t.bytes = img->guest_bytes;
                t.batch = alias_.batch, t.what = e.what, t.region = e.region;
                t.width = img->width, t.height = img->height, t.layers = img->layers;
                t.kind = uint8_t(e.kind);
                if (alias_.trace.size() < vk_detail::AliasTrackerState::kTraceCap)
                    alias_.trace.push_back(t);
                else
                    alias_.trace[alias_.trace_next] = t;
                alias_.trace_next = (alias_.trace_next + 1) % vk_detail::AliasTrackerState::kTraceCap;
            }
            if (e.kind == Recording::AliasEvent::Read) {
                if (!alias_region_covered(*img, st, e.region)) {
                    const uint32_t bm = e.region.mip_count ? e.region.base_mip : 0u;
                    const uint32_t mc = e.region.mip_count ? e.region.mip_count : img->mips;
                    const uint32_t bl = e.region.layer_count ? e.region.base_layer : 0u;
                    const uint32_t lc = e.region.layer_count ? e.region.layer_count : img->layers;
                    const bool img_shared = img->rt_pool_planned;
                    const char* backing =
                        (img_shared && st.spoiled_by_rt_pool)
                            ? "both are bound into shared RT-pool memory (ALIAS_BIT), so another layout/format wrote "
                              "over these bytes"
                        : (img_shared || st.spoiled_by_rt_pool)
                            ? "one uses shared RT-pool memory and the other keeps its own Vulkan memory"
                            : "each keeps its own Vulkan memory here, so the game reads bytes another resource wrote";
                    const std::string target_hist = format_alias_recent(st.recent, st.recent_count, st.recent_next);
                    const std::string spoiler_hist = format_alias_recent(
                        st.spoiled_by_recent, st.spoiled_by_recent_count, st.spoiled_by_recent_next);
                    char buf[1536];
                    std::snprintf(
                        buf, sizeof buf,
                        "%s an aliased placed resource that is not initialised: #%llu at 0x%llx, DXGI %u, %ux%ux%u "
                        "m%u (mip %u+%u layer %u+%u rect [%u,%u,%u,%u], recent: %s); the alias written last over it "
                        "is #%llu at 0x%llx, DXGI %u, %ux%ux%u m%u (recent: %s). %s",
                        e.what, static_cast<unsigned long long>(img->image_id),
                        static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width, img->height,
                        img->layers, img->mips, bm, mc, bl, lc, e.region.x0, e.region.y0, e.region.x1, e.region.y1,
                        target_hist.c_str(), static_cast<unsigned long long>(st.spoiled_by_id),
                        static_cast<unsigned long long>(st.spoiled_by_va), st.spoiled_by_format, st.spoiled_by_width,
                        st.spoiled_by_height, st.spoiled_by_layers, st.spoiled_by_mips, spoiler_hist.c_str(), backing);
                    if (!config_.continue_past_alias) {
                        stop_msg = std::string(buf) + format_alias_trace(*img);
                        break;
                    }
                    const AliasPairKey key{img->image_id, st.spoiled_by_id};
                    if (std::find(alias_.logged_pairs.begin(), alias_.logged_pairs.end(), key) ==
                        alias_.logged_pairs.end()) {
                        alias_.logged_pairs.push_back(key);
                        diag_logs.emplace_back(std::string(buf) + format_alias_trace(*img));
                    }
                }
                continue;
            }
            if (e.kind == Recording::AliasEvent::Init) {
                if (!st.initialised) {
                    if (alias_region_full_image(*img, e.region)) {
                        st.initialised = true;
                        st.init_regions.clear();
                    } else {
                        bool already = false;
                        for (const Image::AliasRegion& cur : st.init_regions)
                            if (alias_region_contains(*img, cur, e.region)) {
                                already = true;
                                break;
                            }
                        if (!already) {
                            auto& regs = st.init_regions;
                            regs.erase(std::remove_if(regs.begin(), regs.end(),
                                                      [&](const Image::AliasRegion& cur) {
                                                          return alias_region_contains(*img, e.region, cur);
                                                      }),
                                       regs.end());
                            regs.push_back(e.region);
                        }
                    }
                }
            } else if (e.kind == Recording::AliasEvent::Discard) {
                alias_region_discard(*img, st, e.region);
                snapshot_spoiler(st, *img, &st);
            }
            const CheckingAliasState img_st_copy = st;
            uint64_t visits = 0;
            const uint64_t img_end =
                (img->guest_va <= UINT64_MAX - img->guest_bytes) ? (img->guest_va + img->guest_bytes) : UINT64_MAX;
            alias_.placed_intervals.query_overlap(
                img->guest_va, img_end,
                [&](Image* other) {
                    if (other != img) {
                        CheckingAliasState& ost = state_of(other);
                        ost.initialised = false;
                        ost.init_regions.clear();
                        snapshot_spoiler(ost, *img, &img_st_copy);
                    }
                },
                visits);
            if (visits)
                alias_.query_visits.fetch_add(visits, std::memory_order_relaxed);
        }
    }
    for (const std::string& m : diag_logs) {
        char quoted[900];
        DIAG(gpu_continue_past, "type=alias text=%s", diag::quote(quoted, sizeof quoted, m.c_str()));
    }
    if (!stop_msg.empty())
        stop_loudly_reason("alias", "uninitialized_alias_read", stop_msg.c_str(), 0);
}

void VkDeviceContext::spoil_nonpool_aliases_locked(const Image& writer) {
    if (!writer.guest_va || !writer.guest_bytes || alias_.checking_state.empty())
        return;
    const uint64_t end =
        (writer.guest_va <= UINT64_MAX - writer.guest_bytes) ? (writer.guest_va + writer.guest_bytes) : UINT64_MAX;
    uint64_t visits = 0;
    alias_.placed_intervals.query_overlap(
        writer.guest_va, end,
        [&](Image* other) {
            if (other == &writer || other->rt_pool_planned || other->rt_pool_dedicated_subres_dsv)
                return;
            other->aliased.store(true, std::memory_order_release);
            auto [it, inserted] = alias_.checking_state.try_emplace(other);
            it->second.initialised = false;
            it->second.init_regions.clear();
            snapshot_spoiler(it->second, writer, nullptr);
        },
        visits);
    if (visits)
        alias_.query_visits.fetch_add(visits, std::memory_order_relaxed);
}

void VkDeviceContext::unregister_pool_checking_image(const Image* img) noexcept {
    if (!img)
        return;
    std::lock_guard<std::mutex> lock(alias_.mutex);
    if (!alias_.pool_checking_state.empty())
        alias_.pool_checking_state.erase(img);
}

void VkDeviceContext::mark_stale(Image* img, Image::DetileCause cause, uint32_t mip_mask) {
    if (!mip_mask)
        return;
    std::vector<PendingDirectImageUpload> superseded;
    bool already_stale = false;
    {
        // Synchronize dirty_mip_mask, stale flag, and stale_ queue insertion under stale_mutex_ so any caller
        // returning from mark_stale (whether it set stale or coalesced into an already-stale mark) is guaranteed
        // that `img` is already visible in `stale_` (or already swapped into the active fixup batch).
        std::lock_guard<std::mutex> lock(stale_mutex_);
        img->dirty_mip_mask.fetch_or(mip_mask, std::memory_order_acq_rel);
        already_stale = img->stale.exchange(true, std::memory_order_acq_rel);
        const bool has_direct_history = direct_upload_seq_.load(std::memory_order_acquire) != 0;
        if (!already_stale) {
            const uint64_t now = os::mono_ns();
            img->detile_cause.store(uint8_t(cause), std::memory_order_relaxed);
            img->stale_marked_ns.store(now, std::memory_order_release);
            img->retain();
            if (img->xg_spans.spans.empty() && img->xg_desc.dimension > 1u && img->samples <= 1)
                img->xg_spans = xg_compute_layout_spans(img->xg_desc);
            stale_.push_back(img);
        }
        if (has_direct_history) {
            const uint64_t stale_seq = direct_upload_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
            img->last_stale_seq.store(stale_seq, std::memory_order_release);
            // Any unsealed direct upload for `img` (enqueued in the same pre-Execute interval) is superseded by this
            // newer CPU write/redetile so prepare_batch_fixup never suppresses the partial write with an older
            // snapshot.
            const uint64_t sealed = direct_upload_sealed_seq_.load(std::memory_order_acquire);
            size_t keep = 0;
            for (size_t i = 0; i < pending_direct_uploads_.size(); ++i) {
                PendingDirectImageUpload& cur = pending_direct_uploads_[i];
                if (cur.image == img && cur.enqueue_seq > sealed) {
                    superseded.push_back(cur);
                } else {
                    if (keep != i)
                        pending_direct_uploads_[keep] = cur;
                    ++keep;
                }
            }
            pending_direct_uploads_.resize(keep);
        }
    }
    for (PendingDirectImageUpload& old : superseded) {
        if (old.slab)
            release_tex_staging(old.slab);
        if (old.image)
            old.image->release();
    }
    if (!already_stale && __builtin_expect(placed_census_enabled(), 0))
        placed_census_.on_stale_change(img->image_id, true);
}

// The images registered for change notifications (created over game memory): those whose pixels come from the
// game's bytes, and the multisampled ones, whose bytes nothing may write.
void prepare_guest_image_metadata(Image* img) {
    if (!img)
        return;
    // Precompute subresource byte spans once (its xg_desc never changes) so narrow Unmap and detile span queries read
    // a flat table with zero allocations.
    if (img->xg_spans.spans.empty() && img->xg_desc.dimension > 1u && img->samples <= 1)
        img->xg_spans = xg_compute_layout_spans(img->xg_desc);
    if (img->ctx && img->guest_va)
        img->ctx->fault_history().on_image_update_guest(img->image_id, img->guest_va, img->guest_bytes, nullptr);
}

bool VkDeviceContext::alias_initialised_for_test(const Image* img) const noexcept {
    std::lock_guard<std::mutex> lock(alias_.mutex);
    auto it = alias_.checking_state.find(img);
    return it == alias_.checking_state.end() ? true : it->second.initialised;
}

vk_detail::CheckingAliasState VkDeviceContext::checking_alias_state_for_test(const Image* img) const {
    std::lock_guard<std::mutex> lock(alias_.mutex);
    auto it = alias_.checking_state.find(img);
    return it == alias_.checking_state.end() ? vk_detail::CheckingAliasState{} : it->second;
}

} // namespace host::gfx
