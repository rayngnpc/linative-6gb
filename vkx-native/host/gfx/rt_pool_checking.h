#pragma once

// Checking-mode-only verification for host-planned RT-pool memory aliasing:
//  - Commit-time cross-checks (AliasAsymmetric, AliasLiveOverlap),
//  - Runtime lifetime and raw-VA checks (LifetimeViolation, UnattributedRawVa, no_pass accounting),
//  - Submit-time pooled-target read-after-peer-overwrite hazard detector
//  (`VkDeviceContext::replay_pool_access_events`).
//
// Separated from product code (`rt_registry.{h,cpp}`) so the product path (registration, plan,
// backing, bind, lifetime, base-VA lookup) stays small and readable, and zero checking work runs
// when `--checking` is off.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/registry_mismatches.h"

namespace host::gfx {

namespace memory {
class GpuMemory;
}

enum class RtPoolKind : uint8_t;
struct Recording;
struct RootLayout;
class RootBinder;
struct RtTargetRecord;

enum class RtMismatchKind : uint8_t {
    UntrackedRtPoolImage = 0,
    UntrackedPlacedAliasImage = 1,
    AliasAsymmetric = 2,
    AliasLiveOverlap = 3,
    LifetimeViolation = 4,
    UnattributedRawVa = 5,
    RenderDimFloorCeilSplit = 6,
    Count = 7,
};

const char* rt_mismatch_kind_name(RtMismatchKind kind) noexcept;

using RtMismatchTable = RegistryMismatchTable<RtMismatchKind, static_cast<size_t>(RtMismatchKind::Count)>;

// Summary of one RT-pool or placed-alias target for checking-mode hazard diagnostics.
struct RtHazardTargetInfo {
    bool tracked = false;
    bool is_buffer = false;
    bool has_lifetime = false;
    RtPoolKind pool_kind{};
    uint64_t guest_obj = 0;
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint32_t first_phase = 0;
    uint32_t last_phase = 0;
    std::string name;
    std::string label;
};

// Checking-only counters and mismatch state embedded on RtRegistry.
struct RtPoolCheckingCounters {
    std::atomic<bool> enabled{false};

    std::atomic<uint64_t> target_accesses{0};
    std::atomic<uint64_t> lifetime_checks{0};
    std::atomic<uint64_t> accesses_without_pass_id{0};
    std::atomic<uint64_t> accesses_no_pass_ctx_unset{0};
    std::atomic<uint64_t> accesses_no_pass_no_owner_ctx{0};
    std::atomic<uint64_t> raw_va_pool_refs{0};
    std::atomic<uint64_t> raw_va_attributed_buffers{0};
    std::atomic<uint64_t> raw_va_attributed_textures{0};

    std::atomic<uint64_t> pool_alias_reads{0};
    std::atomic<uint64_t> pool_alias_writes{0};
    std::atomic<uint64_t> pool_alias_discards{0};
    std::atomic<uint64_t> pool_alias_desc_scans{0};
    std::atomic<uint64_t> pool_alias_desc_srv_reads{0};
    std::atomic<uint64_t> pool_alias_desc_uav_writes{0};
    std::atomic<uint64_t> pool_alias_buf_uav_writes{0};
    std::atomic<uint64_t> pool_alias_hazards{0};
    std::atomic<uint64_t> pool_alias_hazards_declared{0};
    std::atomic<uint64_t> pool_alias_hazards_undeclared{0};
    std::atomic<uint64_t> pool_alias_hazards_in_lifetime{0};
    std::atomic<uint64_t> pool_alias_hazards_out_of_lifetime{0};
    std::atomic<uint64_t> pool_alias_out_of_lifetime_reads{0};
    std::atomic<uint64_t> pool_alias_reads_no_pass{0};

    mutable std::mutex detail_mu;
    std::unordered_map<std::string, uint64_t> no_pass_ctx_unset_sites;
    std::string first_no_pass_ctx_unset;
    std::string first_raw_va_texture;
    std::unordered_map<std::string, uint64_t> out_of_lifetime_read_sites;
    std::string first_out_of_lifetime_read;
    static constexpr size_t kMaxDistinctHazardSites = 64;
    std::unordered_map<std::string, uint64_t> hazard_sites;
    uint64_t hazard_sites_overflow = 0;

    RtMismatchTable mismatches{};

    void reset() {
        target_accesses.store(0, std::memory_order_release);
        lifetime_checks.store(0, std::memory_order_release);
        accesses_without_pass_id.store(0, std::memory_order_release);
        accesses_no_pass_ctx_unset.store(0, std::memory_order_release);
        accesses_no_pass_no_owner_ctx.store(0, std::memory_order_release);
        raw_va_pool_refs.store(0, std::memory_order_release);
        raw_va_attributed_buffers.store(0, std::memory_order_release);
        raw_va_attributed_textures.store(0, std::memory_order_release);
        pool_alias_reads.store(0, std::memory_order_release);
        pool_alias_writes.store(0, std::memory_order_release);
        pool_alias_discards.store(0, std::memory_order_release);
        pool_alias_desc_scans.store(0, std::memory_order_release);
        pool_alias_desc_srv_reads.store(0, std::memory_order_release);
        pool_alias_desc_uav_writes.store(0, std::memory_order_release);
        pool_alias_buf_uav_writes.store(0, std::memory_order_release);
        pool_alias_hazards.store(0, std::memory_order_release);
        pool_alias_hazards_declared.store(0, std::memory_order_release);
        pool_alias_hazards_undeclared.store(0, std::memory_order_release);
        pool_alias_hazards_in_lifetime.store(0, std::memory_order_release);
        pool_alias_hazards_out_of_lifetime.store(0, std::memory_order_release);
        pool_alias_out_of_lifetime_reads.store(0, std::memory_order_release);
        pool_alias_reads_no_pass.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> dl(detail_mu);
            no_pass_ctx_unset_sites.clear();
            first_no_pass_ctx_unset.clear();
            first_raw_va_texture.clear();
            out_of_lifetime_read_sites.clear();
            first_out_of_lifetime_read.clear();
            hazard_sites.clear();
            hazard_sites_overflow = 0;
        }
        mismatches.reset();
    }
};

std::string rt_format_target_label(const RtTargetRecord& rec);

// --- Checking-only pipeline FSSM used-image-slot decoding and descriptor-table scan ---
// Product files hand raw shader containers to these hooks behind `rt_registry().checking_enabled()` /
// `ctx_.checking_mode()`, keeping all FSSM decoding, slot storage, and descriptor scanning here.
struct RtPoolCheckingStage {
    const void* data = nullptr;
    size_t size = 0;
    uint32_t payload_index = 0;
    const RootLayout* own_layout = nullptr;
};

// Implemented in d3d12_pipelines.cpp: returns the PipelineEntry* key and identity string for a COM PSO.
const void* pipeline_checking_entry_key(const void* com_pso, bool compute, const char*& out_identity) noexcept;

void rt_pool_checking_register_pipeline_stages(const void* entry_key, std::span<const RtPoolCheckingStage> stages);
void rt_pool_checking_clear_pipelines() noexcept;
void rt_pool_checking_record_desc_scan(const void* com_pso, bool compute, const RootBinder& binder,
                                       const RootLayout* fallback_layout, uint16_t pass_id, const char* op,
                                       Recording& rec, size_t seg_idx, uint32_t& order_seq,
                                       memory::GpuMemory* gpu_memory = nullptr);

} // namespace host::gfx
