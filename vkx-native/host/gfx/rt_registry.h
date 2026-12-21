#pragma once

// Host render-target pool registry and non-sparse memory planner owner (native/host/gfx/rt_registry.*).
//
// Fed by named code patches at RAGE's RT-pool registration, commit, resource-creation, alias-list,
// placed-alias shadow creation, decommit, and render-pass-ID points:
//  - Records every pooled render target, pooled buffer, and placed-alias shadow target keyed by the
//    game's object pointer (grcTexture* / grcBuffer*).
//  - At pool commit (`on_commit_end`), plans non-sparse aliased placement from each target's closed
//    [first_phase, last_phase] lifetime and real Vulkan VkMemoryRequirements (`plan_rt_pool`),
//    allocates one VkDeviceMemory per memory-type group, binds every pooled image and buffer once
//    (setting VK_IMAGE_CREATE_ALIAS_BIT only where lifetimes actually share memory), and registers
//    pooled non-sparse buffers with GpuMemory.
//  - At decommit (`on_decommit_all`), tears down the plan cleanly so resolution changes re-plan.
//  - Resolves format-reinterpreted Slot-70 texture views at a pooled target's base VA directly
//    through the registry rather than by address-overlap tracking.

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/rt_pool_checking.h"
#include "gfx/rt_pool_plan.h"
#include "os/thread_safety.h"

namespace host::gfx {

class Image;
class RtPooledBuffer;
struct RtPoolBacking;
class VkDeviceContext;

enum class RtPoolKind : uint8_t {
    RtPool = 0,      // RAGE render-target page pool (gfx_rt_pool_groups)
    PlacedAlias = 1, // Pool-2 per-context shadow alias triples (sub_140f7d7c0 / sub_14327d180)
};

enum class RtResourceKind : uint8_t {
    Texture = 0,
    Buffer = 1,
};

struct RtPlannedMemoryReqs {
    uint64_t alias_size = 0;         // size with VK_IMAGE_CREATE_ALIAS_BIT (non-sparse)
    uint64_t alias_alignment = 0;    // alignment with VK_IMAGE_CREATE_ALIAS_BIT
    uint32_t memory_type_bits = 0;   // supported Vulkan memory types
    bool requires_dedicated = false; // VkMemoryDedicatedRequirements::requiresDedicatedAllocation
    bool prefers_dedicated = false;  // VkMemoryDedicatedRequirements::prefersDedicatedAllocation (ignored for packing)
    uint32_t vk_format = 0;
    uint32_t vk_usage = 0;
    uint32_t vk_create_flags = 0;
};

struct RtPlannedReqsResolver {
    void* user_ctx = nullptr;
    void (*query_image)(void* user_ctx, const D3D12ResourceDesc& desc, RtPlannedMemoryReqs& out) = nullptr;
    void (*query_buffer)(void* user_ctx, uint64_t bytes, RtPlannedMemoryReqs& out) = nullptr;
};

// Snapshot of a game texture/buffer read by a hook at registration or alias-list time.
struct RtGuestObjectInfo {
    uint64_t guest_obj = 0; // grcTexture* or grcBuffer*
    RtPoolKind pool_kind = RtPoolKind::RtPool;
    RtResourceKind res_kind = RtResourceKind::Texture;
    uint32_t pool_index = 0;
    uint16_t node_index = 0;
    uint32_t first_phase = 0; // inclusive gfxRenderPassId (pool_a)
    uint32_t last_phase = 0;  // inclusive gfxRenderPassId (pool_b)
    bool has_lifetime = false;
    std::string name;          // extra_data tag 0 C-string if present
    uint64_t metadata_key = 0; // extra_data tag 5 64-bit hash if present
    // Texture descriptor (grcTexture::desc +0x38)
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_or_array = 0;
    uint32_t mips = 0;
    uint32_t samples = 1;
    uint8_t dimension = 0; // 0=1D, 1=2D, 2=cube, 3=3D
    uint32_t dxgi_format = 0;
    uint16_t bind_flags = 0;
    uint16_t resource_flags = 0;
    uint16_t usage_flags = 0;
    // Buffer fields (grcBuffer)
    uint32_t element_count = 0;
    uint32_t element_stride = 0;
    // Backing links
    uint64_t guest_va = 0;
    void* d3d_resource = nullptr;
};

struct RtCommitRecord {
    uint64_t guest_obj = 0;     // *record.node_ptr (grcTexture* / grcBuffer*)
    uint64_t console_bytes = 0; // aligned byte size at record +0x08
    uint64_t guest_va = 0;      // reserved VA slice at record +0x10
};

// Sentinel packed lifetime (first_phase=UINT32_MAX, last_phase=0): impossible for any valid inclusive [first, last]
// interval, allowing one 64-bit atomic load on the hot path to read (active, first_phase, last_phase) tear-free.
inline constexpr uint64_t kRtInactiveLifetime = (uint64_t{UINT32_MAX} << 32);

inline constexpr uint64_t rt_pack_lifetime(uint32_t first_phase, uint32_t last_phase) noexcept {
    return (uint64_t{first_phase} << 32) | uint64_t{last_phase};
}

// Stable per-target hot-path state owned by RtRegistry (stored in a deque so addresses stay valid across inserts).
struct RtAccessSlot {
    std::atomic<uint64_t> guest_obj{0};
    std::atomic<uint64_t> access_count{0};
    std::atomic<uint32_t> observed_min_phase{UINT32_MAX};
    std::atomic<uint32_t> observed_max_phase{0};
    std::atomic<uint64_t> lifetime_packed{kRtInactiveLifetime};
};

struct RtTargetRecord {
    uint64_t id = 0;
    uint64_t guest_obj = 0;
    RtPoolKind pool_kind = RtPoolKind::RtPool;
    RtResourceKind res_kind = RtResourceKind::Texture;
    uint32_t pool_index = 0;
    uint16_t node_index = 0;
    uint32_t first_phase = 0;
    uint32_t last_phase = 0;
    bool has_lifetime = false;
    std::string name;
    uint64_t metadata_key = 0;

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth_or_array = 0;
    uint32_t mips = 0;
    uint32_t samples = 1;
    uint8_t dimension = 0;
    uint32_t dxgi_format = 0;
    uint16_t bind_flags = 0;
    uint16_t resource_flags = 0;
    uint16_t usage_flags = 0;
    uint32_t element_count = 0;
    uint32_t element_stride = 0;

    bool committed = false;
    uint64_t guest_va = 0;
    uint64_t console_bytes = 0;
    uint64_t guest_bytes = 0;
    void* d3d_resource = nullptr;
    uint64_t image_id = 0;
    Image* host_image = nullptr;
    uint32_t d3d_flags = 0;
    D3D12ResourceDesc d3d_desc{};
    bool has_d3d_desc = false;
    RtPlannedMemoryReqs planned{};
    bool planned_reqs_valid = false;

    // Host-planned placement outcome for this target.
    uint64_t planned_offset = 0;
    uint32_t planned_group_index = UINT32_MAX;
    bool planned_dedicated = false;
    bool planned_shares_memory = false;

    // Sorted unique guest_obj addresses declared by RAGE's grcResource_SetRtPoolAliases.
    std::vector<uint64_t> declared_aliases;
    bool alias_list_set = false;

    uint32_t observed_min_phase = UINT32_MAX;
    uint32_t observed_max_phase = 0;
    uint64_t access_count = 0;
    RtAccessSlot* slot = nullptr;
};

struct RtRegistryStats {
    uint32_t hooks_bound = 0;
    uint32_t hooks_expected = 8;
    uint32_t hooks_failed = 0;
    bool partially_bound = false;
    std::vector<std::string> failed_hook_names;
    uint64_t register_texture_calls = 0;
    uint64_t register_buffer_calls = 0;
    uint64_t set_alias_list_calls = 0;
    uint64_t commit_count = 0;
    uint64_t decommit_count = 0;
    uint64_t pass_id_changes = 0;
    uint32_t last_pass_id = UINT32_MAX;

    uint64_t total_targets = 0;
    uint64_t rt_pool_textures = 0;
    uint64_t rt_pool_buffers = 0;
    uint64_t placed_alias_textures = 0;
    uint64_t committed_targets = 0;

    uint64_t console_peak_bytes = 0;
    uint64_t console_va_total_bytes = 0;
    uint64_t planned_total_bytes = 0;
    uint64_t planned_aliased_heap_bytes = 0;
    uint64_t planned_dedicated_bytes = 0;
    uint64_t planned_logical_sum_bytes = 0;
    uint64_t planned_chromatic_lb_bytes = 0;
    uint32_t planned_group_count = 0;
    uint32_t planned_dedicated_count = 0;
    uint32_t planned_aliased_images = 0;
    uint32_t planned_unaliased_images = 0;
    uint32_t planned_buffers = 0;
    uint64_t planned_total_shared_pairs = 0;
    uint64_t slot70_registry_hits = 0;
    uint64_t rt_pool_images_created = 0;
    uint64_t placed_alias_images_created = 0;
    uint64_t lifetime_checks = 0;
    uint64_t target_accesses = 0;
    uint64_t accesses_without_pass_id = 0;
    uint64_t accesses_no_pass_ctx_unset = 0;
    uint64_t accesses_no_pass_no_owner_ctx = 0;
    std::vector<std::pair<std::string, uint64_t>> no_pass_ctx_unset_sites;
    std::string first_no_pass_ctx_unset;
    uint64_t raw_va_pool_refs = 0;
    uint64_t raw_va_attributed_buffers = 0;
    uint64_t raw_va_attributed_textures = 0;
    std::string first_raw_va_texture;

    // Checking-mode pooled-target read-after-peer-overwrite detector coverage counters.
    uint64_t pool_alias_reads = 0;
    uint64_t pool_alias_writes = 0;
    uint64_t pool_alias_discards = 0;
    uint64_t pool_alias_desc_scans = 0;
    uint64_t pool_alias_desc_srv_reads = 0;
    uint64_t pool_alias_desc_uav_writes = 0;
    uint64_t pool_alias_buf_uav_writes = 0;
    uint64_t pool_alias_hazards = 0;
    uint64_t pool_alias_hazards_declared = 0;
    uint64_t pool_alias_hazards_undeclared = 0;
    uint64_t pool_alias_hazards_in_lifetime = 0;
    uint64_t pool_alias_hazards_out_of_lifetime = 0;
    uint64_t pool_alias_out_of_lifetime_reads = 0;
    uint64_t pool_alias_reads_no_pass = 0;
    std::vector<std::pair<std::string, uint64_t>> out_of_lifetime_read_sites;
    std::string first_out_of_lifetime_read;
    std::vector<std::pair<std::string, uint64_t>> hazard_sites;
    uint64_t hazard_sites_overflow = 0;

    RtMismatchTable mismatches{};
    std::string dump_path;

    uint64_t mismatch(RtMismatchKind k) const noexcept { return mismatches.count(k); }
    uint64_t checked(RtMismatchKind k) const noexcept { return mismatches.checked(k); }
    uint64_t total_mismatches() const noexcept { return mismatches.total(); }
};

struct RtDumpContext {
    std::string device_name;
    uint32_t display_width = 0;
    uint32_t display_height = 0;
    uint64_t host_current_backing_bytes = 0;
    uint64_t host_current_logical_bytes = 0;
};

// Pure helper: whether two closed [first, last] phase intervals overlap.
inline constexpr bool rt_intervals_overlap(uint32_t a_first, uint32_t a_last, uint32_t b_first,
                                           uint32_t b_last) noexcept {
    return a_first <= b_last && b_first <= a_last;
}

// Pure helpers: whether an enhanced barrier transitions into an active state (including COMMON = 0) rather than
// discarding/retiring the resource (D3D12_BARRIER_ACCESS_NO_ACCESS = 0x80000000 or
// D3D12_BARRIER_LAYOUT_UNDEFINED = 0xffffffff).
inline constexpr uint32_t kD3d12BarrierAccessNoAccess = 0x80000000u;
inline constexpr uint32_t kD3d12BarrierLayoutUndefined = 0xffffffffu;

inline constexpr bool rt_texture_barrier_is_active_access(uint32_t access_after, uint32_t layout_after) noexcept {
    return access_after != kD3d12BarrierAccessNoAccess && layout_after != kD3d12BarrierLayoutUndefined;
}

inline constexpr bool rt_buffer_barrier_is_active_access(uint32_t access_after) noexcept {
    return access_after != kD3d12BarrierAccessNoAccess;
}

// One target handed to VkDeviceContext::bind_rt_pool_plan() at commit end.
struct RtPoolBindItem {
    uint64_t guest_obj = 0;
    bool is_buffer = false;
    bool has_lifetime = false;
    uint32_t first_phase = 0;
    uint32_t last_phase = 0;
    uint64_t guest_va = 0;
    uint64_t guest_bytes = 0;
    D3D12ResourceDesc d3d_desc{};
    Image* image = nullptr;       // non-null for textures (already prepare_image'd; VkImage created + bound here)
    void* d3d_resource = nullptr; // XsResource*
    RtPooledBuffer* out_buffer = nullptr; // populated for buffers
};

// Immutable flat active-pool snapshot published atomically on commit/decommit/shutdown:
//  - `pool_ranges` (sorted [base, end)) serves lock-free is_pool_va() queries,
//  - `buffers` (sorted by guest_va, ref-counted directly via HostObject::retain/release) both
//    retains every committed RtPooledBuffer + VkBuffer + RtPoolBacking across decommit until any
//    closed Recording retires and serves lock-free checking-mode VA -> backing lookup.
struct RtActivePoolSnapshot {
    std::vector<std::pair<uint64_t, uint64_t>> pool_ranges;
    std::vector<RtPooledBuffer*> buffers;        // sorted by guest_va (owning refs)
    std::vector<RtPooledBuffer*> buffers_by_bda; // sorted by device_address (non-owning aliases of `buffers`)
    uint64_t bda_min = UINT64_MAX;
    uint64_t bda_max = 0;
    RtActivePoolSnapshot() = default;
    RtActivePoolSnapshot(const RtActivePoolSnapshot&) = delete;
    RtActivePoolSnapshot& operator=(const RtActivePoolSnapshot&) = delete;
    ~RtActivePoolSnapshot();
};

// Active Vulkan backing state owned by RtRegistry for one committed RT pool until decommit/shutdown.
struct RtActivePoolState {
    uint32_t pool_index = 0;
    VkDeviceContext* ctx = nullptr;
    std::vector<std::shared_ptr<RtPoolBacking>> group_backings;
    std::vector<RtPooledBuffer*> buffers; // owned refs, released on decommit/shutdown
    std::vector<uint64_t> buffer_vas;
    RtPlanResult plan{};
};

class RtRegistry {
  public:
    RtRegistry() = default;
    ~RtRegistry() = default;

    // Resets all state (unit tests).
    void reset();

    void set_checking_enabled(bool enabled) noexcept { checking_.enabled.store(enabled, std::memory_order_release); }
    bool checking_enabled() const noexcept { return checking_.enabled.load(std::memory_order_relaxed); }

    void set_dump_path(std::string path);
    void set_dump_context(const RtDumpContext& ctx);
    bool try_set_dump_context(const RtDumpContext& ctx);
    void set_planned_reqs_resolver(const RtPlannedReqsResolver& resolver);
    void note_hook_bound() noexcept;
    void note_hook_bind_failed(const char* rule_name);
    void set_hooks_bound_for_test(uint32_t count) noexcept;

    class ScopedLockForTest {
      public:
        explicit ScopedLockForTest(RtRegistry& reg) : lk_(reg.mu_) {}

      private:
        host::os::CheckedUniqueLock lk_;
    };

    // --- Game patch callbacks ---
    void on_register_object(const RtGuestObjectInfo& info);
    void on_create_begin(uint64_t guest_obj, uint64_t expected_va) noexcept;
    void on_create_end(uint64_t guest_obj, void* d3d_resource) noexcept;
    void on_placed_alias_create_begin(uint64_t va, uint64_t backing_bytes) noexcept;
    void on_placed_alias_create_end() noexcept;
    void on_set_alias_list(uint64_t guest_obj, const uint64_t* aliases, uint32_t count,
                           const RtGuestObjectInfo* fallback_info);
    void on_commit_begin(uint32_t pool_index, uint64_t record_count);
    void on_commit_end(uint32_t pool_index, uint64_t pool_base, uint64_t pool_size, uint64_t console_peak_bytes,
                       const RtCommitRecord* records, uint64_t record_count);
    void on_decommit_all();
    void on_device_shutdown(VkDeviceContext* ctx);
    void on_set_render_pass_id(uint32_t pass_id) noexcept;

    // --- TLS queries for slot 133 ---
    // Non-zero iff the current thread is inside grcRtPool_CommitGroup -> grcRtPool_CreatePlacedResource.
    uint64_t active_commit_guest_obj() const noexcept;
    // True iff the current thread is inside sub_1414a61f0 (slot-2 shadow-map placed-alias triple creation).
    bool active_placed_alias_scope(uint64_t& out_va, uint64_t& out_backing_bytes) const noexcept;

    // --- Host graphics callbacks ---
    RtAccessSlot* on_commit_texture_created(uint64_t guest_obj, VkDeviceContext* ctx, void* d3d_resource, Image* img,
                                            uint64_t image_id, uint64_t va, uint64_t guest_bytes,
                                            const D3D12ResourceDesc& desc, uint64_t caller);
    RtAccessSlot* on_commit_buffer_created(uint64_t guest_obj, VkDeviceContext* ctx, void* d3d_resource, uint64_t va,
                                           uint64_t bytes, const D3D12ResourceDesc& desc, uint64_t caller);
    // Returns true iff the untracked image matched Scaleform's verified unequal-size dedicated sub-resolution DSV
    // mapping (gfxRenderTargetMappingContext_CreateDepthMapping, 0x1457c10c0) over an existing committed RT-pool DSV.
    bool on_untracked_rt_pool_image(uint64_t image_id, uint64_t va, uint64_t guest_bytes, const D3D12ResourceDesc& desc,
                                    uint64_t caller);
    void on_untracked_placed_alias_image(uint64_t image_id, uint64_t va, uint64_t guest_bytes,
                                         const D3D12ResourceDesc& desc, uint64_t caller);
    void on_placed_alias_texture_created(void* d3d_resource, Image* img, uint64_t image_id, uint64_t va,
                                         uint64_t guest_bytes, const D3D12ResourceDesc& desc);
    void on_resource_released(const void* d3d_resource, const Image* img);

    // Retains active committed pooled buffers so a closed Recording keeps every pooled VkBuffer + RtPoolBacking alive
    // past on_decommit_all() until GPU completion. Fast-returns nullptr without locking when no pool is committed.
    std::shared_ptr<const RtActivePoolSnapshot> retain_active_pool_buffers() const noexcept {
        if (!has_active_snapshot_.load(std::memory_order_acquire))
            return nullptr;
        host::os::CheckedSharedLock lk(active_snapshot_mu_);
        return active_snapshot_;
    }

    // Resolves a pooled texture at its exact base guest VA (e.g. the 25 Slot-70 format-reinterpreted views).
    // Returns a retained Image* (caller must release()), or nullptr if `va` is not a committed pooled texture base.
    Image* find_committed_image_at_base_va(uint64_t va);

    // Truly lock-free read-only check (zero atomic RMWs, zero shared_ptr / MSVC atomic<shared_ptr> spinlock traffic)
    // for whether `va` lies inside a committed RT pool VA range.
    bool is_pool_va(uint64_t va) const noexcept {
        if (!va)
            return false;
        for (;;) {
            const uint64_t s0 = snapshot_seq_.load(std::memory_order_acquire);
            if (__builtin_expect((s0 & 1u) != 0u, 0))
                continue;
            const uint32_t cnt = pool_ranges_count_.load(std::memory_order_relaxed);
            if (__builtin_expect(cnt == 0u, 1)) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (__builtin_expect(snapshot_seq_.load(std::memory_order_relaxed) == s0, 1))
                    return false;
                continue;
            }
            const uint64_t lo = pool_va_min_.load(std::memory_order_relaxed);
            const uint64_t hi = pool_va_max_.load(std::memory_order_relaxed);
            if (va < lo || va >= hi) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (__builtin_expect(snapshot_seq_.load(std::memory_order_relaxed) == s0, 1))
                    return false;
                continue;
            }
            if (__builtin_expect(cnt <= kInlinePoolRangeCap, 1)) {
                bool hit = false;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint64_t b = pool_ranges_inline_[i].base.load(std::memory_order_relaxed);
                    const uint64_t e = pool_ranges_inline_[i].end.load(std::memory_order_relaxed);
                    if (va >= b && va < e) {
                        hit = true;
                        break;
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (__builtin_expect(snapshot_seq_.load(std::memory_order_relaxed) == s0, 1))
                    return hit;
                continue;
            }
            break;
        }
        return is_pool_va_slow(va);
    }

    // Looks up the backing + offset + size of a committed pooled buffer by guest VA (lock-free via active_snapshot_)
    // so a buffer write can invalidate overlapping pooled images in the same RtPoolBacking.
    bool lookup_pooled_buffer_by_va(uint64_t va, std::shared_ptr<RtPoolBacking>& out_backing, uint64_t& out_offset,
                                    uint64_t& out_size) const;
    bool lookup_pooled_buffer_by_bda(uint64_t bda, uint64_t desc_bytes, uint16_t pass_id,
                                     std::shared_ptr<RtPoolBacking>& out_backing, uint64_t& out_offset,
                                     uint64_t& out_size, uint64_t& out_guest_va) const;

    // Checking-mode hazard description & declared-alias queries.
    bool describe_target_for_hazard(const Image* img, RtHazardTargetInfo& out) const;
    bool describe_buffer_for_hazard(uint64_t va, RtHazardTargetInfo& out) const;
    bool are_declared_aliases(uint64_t obj_a, uint64_t obj_b) const;

    // Checking-mode pooled-target read-after-peer-overwrite detector coverage counters (implemented in
    // rt_pool_checking.cpp).
    void note_pool_alias_read() noexcept { checking_.pool_alias_reads.fetch_add(1, std::memory_order_relaxed); }
    void note_pool_alias_write() noexcept { checking_.pool_alias_writes.fetch_add(1, std::memory_order_relaxed); }
    void note_pool_alias_discard() noexcept { checking_.pool_alias_discards.fetch_add(1, std::memory_order_relaxed); }
    void note_pool_alias_desc_scan(uint64_t srv_reads, uint64_t uav_writes) noexcept {
        checking_.pool_alias_desc_scans.fetch_add(1, std::memory_order_relaxed);
        if (srv_reads)
            checking_.pool_alias_desc_srv_reads.fetch_add(srv_reads, std::memory_order_relaxed);
        if (uav_writes)
            checking_.pool_alias_desc_uav_writes.fetch_add(uav_writes, std::memory_order_relaxed);
    }
    void note_pool_alias_buf_uav_writes(uint64_t count) noexcept {
        if (count)
            checking_.pool_alias_buf_uav_writes.fetch_add(count, std::memory_order_relaxed);
    }
    // Records one hazard in the split counters + capped distinct-site table; returns true on first occurrence
    // of a distinct site within the cap (for capped continue-and-count logging).
    bool record_pool_alias_hazard(bool declared_alias, int in_lifetime, const std::string& distinct_key);
    void note_pool_alias_read_no_pass() noexcept {
        checking_.pool_alias_reads_no_pass.fetch_add(1, std::memory_order_relaxed);
    }
    void note_pool_out_of_lifetime_read(const Image* img, uint16_t pass_id, const char* op,
                                        const std::string* pso_identity = nullptr, uint16_t slot_param = 0xFFFFu,
                                        uint32_t slot_byte_off = 0);

    // Checking-only: attributes a raw-VA reference inside a committed RT-pool range, or records UnattributedRawVa.
    void on_raw_va_reference(uint64_t va, const char* op, uint64_t caller) noexcept {
        if (__builtin_expect(!checking_.enabled.load(std::memory_order_relaxed) || !is_pool_va(va), 1))
            return;
        on_raw_va_reference_slow(va, op, caller);
    }

    // Checking-only: updates per-target access/phase stats and checks committed lifetime.
    void on_target_access(RtAccessSlot* slot, uint32_t pass_id, const char* op, uint64_t caller,
                          bool has_owner_ctx = true, uint32_t list_type = 0) noexcept {
        if (__builtin_expect(!checking_.enabled.load(std::memory_order_relaxed), 1))
            return;
        checking_.target_accesses.fetch_add(1, std::memory_order_relaxed);
        if (__builtin_expect(!slot, 0))
            return;
        if (__builtin_expect(pass_id == UINT32_MAX, 0)) {
            on_target_access_no_pass(slot, has_owner_ctx, list_type, op, caller);
            return;
        }
        slot->access_count.fetch_add(1, std::memory_order_relaxed);
        uint32_t cur_min = slot->observed_min_phase.load(std::memory_order_relaxed);
        while (__builtin_expect(pass_id < cur_min, 0) &&
               !slot->observed_min_phase.compare_exchange_weak(cur_min, pass_id, std::memory_order_relaxed)) {
        }
        uint32_t cur_max = slot->observed_max_phase.load(std::memory_order_relaxed);
        while (__builtin_expect(pass_id > cur_max, 0) &&
               !slot->observed_max_phase.compare_exchange_weak(cur_max, pass_id, std::memory_order_relaxed)) {
        }
        const uint64_t packed = slot->lifetime_packed.load(std::memory_order_acquire);
        if (__builtin_expect(packed != kRtInactiveLifetime, 1)) {
            checking_.lifetime_checks.fetch_add(1, std::memory_order_relaxed);
            const uint32_t first = static_cast<uint32_t>(packed >> 32);
            const uint32_t last = static_cast<uint32_t>(packed);
            if (__builtin_expect(pass_id < first || pass_id > last, 0))
                on_target_access_lifetime_mismatch(slot, pass_id, op, caller);
        }
    }

    // Optional JSON dump for offline inspection / regression tests.
    void populate_planned_memory_reqs(const RtPlannedReqsResolver* resolver_override = nullptr);
    bool try_populate_planned_memory_reqs(const RtPlannedReqsResolver* resolver_override = nullptr);
    bool write_dump(const std::string& path, const RtDumpContext* ctx_override = nullptr,
                    const RtPlannedReqsResolver* resolver_override = nullptr);
    bool try_write_dump(const std::string& path, const RtDumpContext* ctx_override = nullptr,
                        const RtPlannedReqsResolver* resolver_override = nullptr);

    RtRegistryStats stats() const;
    bool try_stats(RtRegistryStats& out) const;
    std::string format_stop_summary(uint64_t host_current_backing_bytes) const;
    bool try_format_stop_summary(uint64_t host_current_backing_bytes, std::string& out) const;
    static std::string format_stop_summary_from_stats(const RtRegistryStats& rs, uint64_t host_current_backing_bytes);
    std::vector<RtTargetRecord> snapshot_targets() const;

  private:
    struct PoolRange {
        uint32_t pool_index = 0;
        uint64_t base = 0;
        uint64_t size = 0;
        uint64_t console_peak_bytes = 0;
    };

    struct PendingPlacedAlias {
        void* d3d_resource = nullptr;
        Image* host_image = nullptr;
        uint64_t image_id = 0;
        uint64_t va = 0;
        uint64_t guest_bytes = 0;
        D3D12ResourceDesc desc{};
    };

    using PendingMismatch = RtMismatchTable::PendingEvent;

    [[gnu::noinline]] void on_target_access_no_pass(RtAccessSlot* slot, bool has_owner_ctx, uint32_t list_type,
                                                    const char* op, uint64_t caller) noexcept;
    [[gnu::noinline]] void on_target_access_lifetime_mismatch(RtAccessSlot* slot, uint32_t pass_id, const char* op,
                                                              uint64_t caller) noexcept;
    [[gnu::noinline]] void on_raw_va_reference_slow(uint64_t va, const char* op, uint64_t caller) noexcept;
    [[gnu::noinline]] bool is_pool_va_slow(uint64_t va) const noexcept;
    void cross_check_pool_locked(uint32_t pool_index, std::vector<PendingMismatch>& out_events) HOST_REQUIRES(mu_);
    void publish_snapshots_locked() HOST_REQUIRES(mu_);
    void sync_slot_lifetime_locked(RtTargetRecord& rec) noexcept HOST_REQUIRES(mu_);
    void teardown_active_pools(std::vector<RtActivePoolState>& torn_down);
    RtRegistryStats stats_locked() const HOST_REQUIRES(mu_);
    bool write_dump_locked(const std::string& path, const RtDumpContext& ctx) const HOST_REQUIRES(mu_);
    static void emit_mismatch_event(const PendingMismatch& ev);

    mutable host::os::CheckedMutex mu_;
    uint64_t next_id_ HOST_GUARDED_BY(mu_) = 1;
    std::deque<RtAccessSlot> access_slots_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint64_t, RtTargetRecord> targets_ HOST_GUARDED_BY(mu_); // guest_obj -> record
    std::unordered_map<const Image*, uint64_t> image_to_obj_ HOST_GUARDED_BY(mu_);
    std::unordered_map<const void*, uint64_t> resource_to_obj_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint64_t, Image*> committed_base_va_to_img_ HOST_GUARDED_BY(mu_);
    std::unordered_map<const void*, PendingPlacedAlias> pending_placed_alias_ HOST_GUARDED_BY(mu_);
    std::vector<PoolRange> pool_ranges_ HOST_GUARDED_BY(mu_);
    std::vector<RtActivePoolState> active_pools_ HOST_GUARDED_BY(mu_);
    VkDeviceContext* commit_ctx_ HOST_GUARDED_BY(mu_) = nullptr; // captured from slot 133 during active commit

    // Read-only seqlock-published pool VA & BDA bounds for truly lock-free hot-path rejection (zero atomic RMWs,
    // avoiding MSVC STL's non-lock-free std::atomic<std::shared_ptr<T>> spinlock + WaitOnAddress contention across
    // subrender threads), paired with shared_mutex-guarded active_snapshot_ for rare hit/retain paths.
    static constexpr uint32_t kInlinePoolRangeCap = 16;
    struct InlinePoolRange {
        std::atomic<uint64_t> base{0};
        std::atomic<uint64_t> end{0};
    };
    alignas(64) std::atomic<uint64_t> snapshot_seq_{0};
    std::atomic<uint32_t> pool_ranges_count_{0};
    std::atomic<bool> has_active_snapshot_{false};
    std::atomic<bool> has_active_buffers_{false};
    std::atomic<uint64_t> pool_va_min_{UINT64_MAX};
    std::atomic<uint64_t> pool_va_max_{0};
    std::atomic<uint64_t> bda_min_{UINT64_MAX};
    std::atomic<uint64_t> bda_max_{0};
    InlinePoolRange pool_ranges_inline_[kInlinePoolRangeCap]{};

    mutable host::os::CheckedSharedMutex active_snapshot_mu_;
    std::shared_ptr<const RtActivePoolSnapshot> active_snapshot_ HOST_GUARDED_BY(active_snapshot_mu_){};

    std::atomic<uint32_t> hooks_bound_{0};
    std::atomic<uint32_t> hooks_failed_{0};
    std::atomic<uint64_t> pass_id_changes_{0};
    std::atomic<uint32_t> last_pass_id_{UINT32_MAX};
    std::atomic<uint64_t> slot70_registry_hits_{0};

    RtPoolCheckingCounters checking_{};

    std::vector<std::string> failed_hook_names_ HOST_GUARDED_BY(mu_);
    uint64_t register_texture_calls_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t register_buffer_calls_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t set_alias_list_calls_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t commit_count_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t decommit_count_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t rt_pool_images_created_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t placed_alias_images_created_ HOST_GUARDED_BY(mu_) = 0;

    std::string dump_path_ HOST_GUARDED_BY(mu_);
    RtDumpContext dump_ctx_ HOST_GUARDED_BY(mu_){};
    RtPlannedReqsResolver planned_resolver_ HOST_GUARDED_BY(mu_){};
};

RtRegistry& rt_registry() noexcept;

} // namespace host::gfx
