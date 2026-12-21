#pragma once

// Internal types and helpers shared between d3d12_xs.cpp (device/queue/list/resource/descriptor COM layer)
// and d3d12_pipelines.cpp (pipeline store, graphics/compute pipeline build, sampler order, pipeline cache IO).

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/d3d12_xs.h"
#include "gfx/desc/hw_descriptors.h"
#include "gfx/desc/root_signature.h"
#include "gfx/frame_pacing.h"
#include "gfx/fssm_used_resources.h"
#include "gfx/gfx_abi.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "os/file.h"
#include "threads/guest_thread.h"

namespace host::gfx {

#define CALLER reinterpret_cast<uint64_t>(__builtin_return_address(0))

[[noreturn]] void stopf(uint64_t rip, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// Writes `text` to `runtime_config().log` and (when distinct by fstat) to `stderr`, flushing each.
void emit_log_and_stderr(std::string_view text);
uint64_t fnv1a(const void* p, size_t n);

struct XsDeviceHeader {
    void* const* vtable;            // +0x00
    std::atomic<uint32_t> refs;     // +0x08
    uint32_t pad_0c;                // +0x0c
    uint64_t reserved_10;           // +0x10
    uint8_t use_device_descriptors; // +0x18: nonzero (q21)
    uint8_t pad_19[7];
};
static_assert(offsetof(XsDeviceHeader, use_device_descriptors) == 0x18);

struct RootEntry {
    RootLayout layout;
    uint32_t key = 0;
};

struct DeferredGplLink;
struct GplCache;
struct SavedGraphicsDesc;

struct PipelineEntry {
    uint64_t hash = 0;
    uint64_t unique_id = 0; // monotonic process-wide entry id (never reused across frees)
    bool compute = false;
    std::once_flag init_once;     // compute: populates lazy metadata / checks prewarm once at slot 62
    std::once_flag built;         // builds or materializes `pipeline` once
    std::once_flag prebuild_once; // offline prebuild_compute_pipeline builds once without holding pso_mutex
    std::once_flag
        gfx_link_once; // graphics: restores deferred PR/FS libraries and fast-links once for workers and draws
    std::atomic<bool> ready{false};
    // Split geometry (perf-frametime): the twins (SplitTwin), published by split_ready once both pipelines exist.
    std::shared_ptr<SplitTwin> split_twin;
    std::atomic<bool> split_ready{false};
    std::atomic<bool> split_started{false};
    // gate 63 (M4B): an automatic split candidate's description, kept until it is bound in 3 frames (atomic access)
    std::shared_ptr<SavedGraphicsDesc> split_saved;
    std::atomic<bool> store_compiled{false};  // compute: compiled & persisted to store (restore may stay lazy)
    std::atomic<bool> urgent_dispatch{false}; // compute: promoted/needed by Close; keep VkPipeline resident
    std::atomic<bool> link_queued{false};     // graphics: submitted to PipelineScheduler (session or critical)
    std::atomic<bool> link_promoted{false};   // graphics: promoted to Critical (bind-time) priority
    bool in_compute_manifest = false;         // immutable after init_once: present in compute_used.bin (keep resident)
    bool gfx_deferred = false;                // immutable after `built`: true when slot 86 deferred GPL build/link
    bool compile_at_create = false;           // this live PSO depends on a cold shader library
    std::shared_ptr<DeferredGplLink> deferred_gfx;
    // Immutable library slot references published once in build_graphics for lock-free library-granular scheduling.
    std::shared_ptr<void> sched_pr_slot;
    std::shared_ptr<void> sched_fs_slot;
    // Cold pruned PR slot paired with a warm unpruned fallback on immediate-link PSOs; queued at Upgrade on first draw.
    std::shared_ptr<void> upgrade_pr_slot;
    std::atomic<bool> upgrade_pr_queued{false};
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::atomic<bool> continued{false}; // a diagnosis run went on past its refusal (refused_at_creation)
    std::string identity;
    // graphics: D3D12 topology type (0x13 = console rect list, drawn with the geometry stage)
    uint32_t topology_type = 0;
    uint64_t program_hash = 0;             // compute: the program's hash
    uint64_t stage_hash[3] = {};           // [0]=CS or VS/MS, [1]=PS, [2]=GS (channel gpu_op)
    uint32_t console_group[3] = {1, 1, 1}; // compute: the console's group shape (thread-count dispatches)
    uint32_t root_key = 0;                 // the signature key the translation was made for (0: not stated)
    std::string canonical;                 // kind-specific identity compared on every lookup (find_or_add)
    LaunchLayout launch = LaunchLayout::RootRegisters;
    // native-v1 (native_binding_abi.h): compute, its program; graphics, any of its stages. Root views are heap
    // indices and push byte 176 names the bound heap's words (Translator::bind_arguments).
    bool native_abi = false;
    bool reads_thread_counts = false;
    bool has_global_store = false;
    std::atomic<bool> all_addrs_from_desc{false}; // compute descriptor-provenance proof (lock-free, no GplCache map)
    std::atomic<bool> bound_recorded{false};      // graphics first-draw PR/FS manifest + upgrade check done once
    uint32_t wave_groups = 1;                     // compute: workgroups launched per console group along x
    // Program's own PRIV/RTS0 root-signature UAV slots and layout (not the Q38-shared bound
    // ID3D12RootSignature object whose table extents may differ from the shader's allocated Range C tables).
    TableUavSlots uav_slots;
    bool uav_has_unbounded = false;
    bool table_uav_unbounded = false;
    bool own_directly_indexed = false;
    // True when `own_directly_indexed` is set and FSSM CombinedDescriptorLoadInfo did not prove zero dynamic UAV
    // texture loads (false for bindless-SRV-only game shaders like CS_RaytracingResolve).
    bool direct_uav_image_possible = false;
    FssmDirectHeapAccess direct_heap_access{};
    std::shared_ptr<const RootLayout> own_root_layout;
    std::shared_ptr<const GraphicsPacketPipeline> graphics_packet;
    std::shared_ptr<const ShaderUsedTableSlots> used_table_slots;
    struct HeapTracePipeline {
        std::once_flag build;
        std::shared_ptr<const std::vector<uint8_t>> bytecode;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    std::unique_ptr<HeapTracePipeline> heap_trace;
    std::unique_ptr<HeapTracePipeline> census;      // perf-frametime gate 67: the access-census variant
    std::atomic<VkPipeline> census_pipeline{VK_NULL_HANDLE};
    VkPipeline census_gfx = VK_NULL_HANDLE; // gate 67c: graphics census variant (GFX_CENSUS_GFX), built at creation
    std::atomic<bool> census_requested{false};
    // GDK-GFX-01: lazy opt-in `quad_sample_mask = true` graphics pipeline variants (compiled on demand only when a
    // draw executes under OMSetSampleMaskX with a quad mask differing from the PSO's static replicated sample_mask).
    uint32_t static_sample_mask = 0xFFFFFFFFu;
    bool has_ps = false;
    std::once_flag quad_sample_mask_once;
    std::atomic<VkPipeline> quad_sample_mask_pipeline{VK_NULL_HANDLE};
    std::atomic<bool> quad_sample_mask_done{false};
    std::atomic<bool> quad_sample_mask_queued{false};
    struct QuadMaskGfxInfo;
    std::shared_ptr<QuadMaskGfxInfo> quad_mask_info;
    // Opt-in GFX_INSTANCE_COMPUTE_RUNS=1: lazily built/restored batched compute pipeline variant (reads per-instance
    // root args from inst_table[inst_idx] and workgroup coords from wg_map[WorkgroupId.x]). Lock-free fast path once
    // `batched_cs_resolved` is published. `batched_cs_bytes` is only accessed inside `batched_cs_once`.
    std::once_flag batched_cs_restore_once;
    std::once_flag batched_cs_once;
    std::atomic<VkPipeline> batched_cs_pipeline{VK_NULL_HANDLE};
    std::atomic<bool> batched_cs_resolved{false};
    std::atomic<bool> batched_cs_queued{false};
    std::atomic<bool> batched_cs_family_owned{
        false}; // true when `batched_cs_pipeline` is owned by GplCache::family_batched_pipelines
    uint64_t batched_family_id = 0;
    uint32_t batched_variant_id = 0;
    uint32_t batched_flags = 0;
    std::shared_ptr<const std::vector<uint8_t>> batched_cs_bytes;
    // Tier 1 Multi-Draw Mesh-Shader Folding: lazily built/restored companion graphics pipeline using `.batched.spv`
    // (`BATCHED_MESH_DRAW` / SPIR-V `BuiltIn DrawIndex`) for `native-v1` mesh PSOs (depth-only or MS+PS).
    std::once_flag batched_ms_restore_once;
    std::once_flag batched_ms_once;
    std::atomic<VkPipeline> batched_ms_pipeline{VK_NULL_HANDLE};
    std::atomic<bool> batched_ms_resolved{false};
    std::atomic<bool> batched_ms_queued{false};
    // DLSS-RR console spatial denoiser bypass companion pipeline (compiled lazily once only when
    // VkDeviceContext::dlss_rr_spatial_bypass_active() is true for a program in dlss_rr_spatial_bypass_overrides.toml).
    std::once_flag dlss_rr_bypass_once;
    std::atomic<VkPipeline> dlss_rr_bypass_pipeline{VK_NULL_HANDLE};
    // Lock-free PGO specialization fast-path state (published under GplCache::PgoState::mu, read with acquire on
    // render/subrender threads).
    std::atomic<uint8_t> pgo_eligible{0};    // 0 = bypass PGO lookup, 1 = eligible
    std::atomic<uint64_t> pgo_stage_hash{0}; // CS or PS stage hash registered in PgoState
    // Lazy compute creation (areas/design/pipeline-miss.md §3.4): slot 62 returns a valid XsPipelineState* without
    // building VkPipeline; first dispatch materializes from PipelineBinaryStore or `deferred_bytecode` (retained on
    // cold miss because the game frees its copy right after slot 62 via sub_1402a1fb0).
    StoreKey cs_store_key{};
    uint64_t cs_size = 0;
    uint64_t create_rip = 0;
    std::vector<uint8_t> deferred_bytecode;
    uint64_t resident_bytes = 0;
    bool prebuild_done = false;
    bool prebuild_ok = false;
    // Why the build was refused (no translation, a limit, the driver); empty when `pipeline` is
    // valid. Set once, inside the build: the game's call stops loudly with it, the ahead-of-time build records it.
    std::string refusal;
    // graphics: the vertex-buffer bindings the pipeline reads (bit per input slot; slot 31 is the layer's constant
    // stand-in, design 5.4), so a draw binds only those.
    uint32_t vertex_bindings = 0;
    // graphics: a mesh program in the vertex program's place (q66): drawn only by ExecuteIndirect with argument type
    // 10 (DispatchMesh); topology_type is 0, since no input assembly applies.
    bool mesh = false;
    // What a draw does to its targets' contents (aliased placed resources): blended render targets and a tested depth
    // read them; non-zero colorWriteMask targets and depth-writing pipelines write them.
    uint8_t blend_mask = 0;
    uint8_t color_write_mask = 0;
    bool depth_reads = false, depth_writes = false;
    uint32_t alias_rw_mask = 0;
    PipelineDynamicState dyn_state{};
    FoDynamicState fo_dyn_state{};
    // Distinct-library usage counters: set once at first draw/dispatch that binds this pipeline.
    std::atomic<bool>* pr_bound_flag = nullptr;
    std::atomic<bool>* fs_bound_flag = nullptr;
    const void* pr_slot_ref = nullptr;
    const void* fs_slot_ref = nullptr;
    std::atomic<bool> compute_bound_flag{false};
    std::atomic<PipelineRtUse> rt_use{PipelineRtUse::Unknown};
    std::atomic<PipelineImageUse> image_use{PipelineImageUse::Unknown};
};

struct GplCache;

struct XsDevice : XsDeviceHeader {
    VkDeviceContext* ctx = nullptr;
    FramePacingPolicy* pacing = nullptr;
    D3D12XboxCreateDeviceParams params{};
    std::mutex root_mutex;
    std::unordered_map<uint32_t, std::shared_ptr<RootEntry>> roots; // by the game's key flags | id << 16 (q38)
    std::mutex pso_mutex;
    std::unordered_map<uint64_t, std::shared_ptr<PipelineEntry>> psos; // by the decoded description's hash
    GplCache* gpl_cache = nullptr;                                     // owned; destroyed after psos in device_release
    VkPipelineCache vk_cache = VK_NULL_HANDLE;
    std::once_flag sampler_init_once;
    std::mutex sampler_file_mu;
    os::Fd sampler_fd = os::kNoFd;
    bool sampler_installing = false;            // the recorded ones are not written again
    std::atomic<int64_t> last_cache_save_ns{0}; // steady clock: when the driver's cache was last saved while building
    std::atomic<uint32_t> pipelines_built{0};   // Vulkan pipelines this device created (tests count shared builds)
    std::atomic<uint64_t> slot57_calls{0}, slot55_calls{0}, slot67_calls{0};
    // Per-VA serialization for placed-texture creation, slot-70 adoption, one-time setup (resource_created,
    // mark_stale, MSAA flush, register_placed), and last-owner detach (unregister_placed + evict_address_texture)
    // (N3). Distinct VAs proceed concurrently; alias_mutex_ is never held across allocation or memory flushes.
    std::mutex placed_va_mutex;
    std::condition_variable placed_va_cv;
    std::unordered_set<uint64_t> placed_va_inflight;
    std::mutex slot70_mutex;
    struct Slot70IntervalEntry {
        uint64_t key = 0;
        Image* img = nullptr;
        bool operator<(const Slot70IntervalEntry& o) const noexcept {
            if (key != o.key)
                return key < o.key;
            return reinterpret_cast<uintptr_t>(img) < reinterpret_cast<uintptr_t>(o.img);
        }
    };
    std::unordered_map<uint64_t, Image*> address_textures; // slot 70/71 textures over game memory, by (va, desc)
    std::multimap<uint64_t, std::pair<uint64_t, Image*>>
        address_textures_by_va;                          // ordered by guest_va for exact/next-neighbour VA lookups
    IntervalIndex<Slot70IntervalEntry> slot70_intervals; // P1-01: O(log N + hits) overlap index for range eviction
    // Monotonic cache-mutation generation (under slot70_mutex), bumped on every insert or eviction.
    uint64_t slot70_mutation_gen = 1;
    // Monotonic generation (under slot70_mutex) bumped whenever a pending Slot-70 unmap/remap token is applied/erased.
    // Off-lock Slot-70 image builds capture this before creating an image and revalidate live backing if it changed.
    uint64_t slot70_remap_applied_gen = 0;
    // S7: Queued Slot-31 unmaps whose unmap_seq has already advanced synchronously under slot70_mutex, tracked until
    // the submit worker actually applies gpu_pages_mapped(). Any Slot-70 lookup overlapping a pending unmap stamps
    // `created_unmap_seq < p.seq` and sets `p.touched = true` (wait-free, zero starvation) so
    // `on_slot70_map_tiles_unmap_applied` evicts the pre-unmap entry the moment `gpu_pages_mapped` runs; a small
    // recent-applied ring catches off-lock races.
    struct PendingSlot70Unmap {
        uint64_t va = 0;
        uint64_t end = 0;
        uint64_t seq = 0;
        uint64_t remap_token = 0;
        uint64_t submit_epoch = 0;
        bool touched = false;
    };
    struct RecentAppliedSlot70Unmap {
        uint64_t va = 0;
        uint64_t end = 0;
        uint64_t epoch = 0;
    };
    static constexpr uint32_t kSlot70RecentAppliedCap = 512;
    static constexpr uint64_t kSlot70RemapTokenBit = 1ull << 63;
    // Indexed by unique monotonic seq, [va, end) interval, and remap_token so bursts of pending unmaps stay O(log N)
    // instead of quadratic deque scans/compactions. `slot70_pending_by_seq` and `slot70_pending_by_remap` are guarded
    // by `slot70_mutex`; `slot70_pending_intervals` is additionally guarded by leaf `slot70_pending_mutex` (strict
    // lock order: `slot70_mutex` -> `slot70_pending_mutex`, never reversed) with an atomic `[min_va, max_end)` bounding
    // box so `publish_buffer_descriptor_seqlock` never contends on `slot70_mutex` and skips even the shared lock for
    // non-overlapping VAs.
    std::unordered_map<uint64_t, PendingSlot70Unmap> slot70_pending_by_seq;
    mutable std::shared_mutex slot70_pending_mutex;
    IntervalIndex<uint64_t> slot70_pending_intervals;
    std::atomic<uint64_t> slot70_pending_min_va{UINT64_MAX};
    std::atomic<uint64_t> slot70_pending_max_end{0};
    std::unordered_map<uint64_t, std::vector<uint64_t>> slot70_pending_by_remap;
    std::atomic<uint32_t> slot70_pending_unmap_count{0};

    // Precondition: caller holds unique_lock(slot70_pending_mutex).
    void refresh_slot70_pending_bounds_locked() noexcept {
        if (slot70_pending_intervals.empty()) {
            slot70_pending_min_va.store(UINT64_MAX, std::memory_order_seq_cst);
            slot70_pending_max_end.store(0, std::memory_order_seq_cst);
        } else {
            slot70_pending_min_va.store(slot70_pending_intervals.min_lo(), std::memory_order_seq_cst);
            slot70_pending_max_end.store(slot70_pending_intervals.max_hi(), std::memory_order_seq_cst);
        }
    }

    // Lock-free bounding-box pre-check + shared-lock overlap probe (never acquires `slot70_mutex`).
    bool slot70_pending_overlaps(uint64_t view_va, uint64_t view_end) const noexcept {
        const uint64_t p_min = slot70_pending_min_va.load(std::memory_order_seq_cst);
        const uint64_t p_max = slot70_pending_max_end.load(std::memory_order_seq_cst);
        if (view_end <= p_min || view_va >= p_max)
            return false;
        bool hit = false;
        std::shared_lock<std::shared_mutex> plk(slot70_pending_mutex);
        slot70_pending_intervals.query_overlap(view_va, view_end, [&](uint64_t) { hit = true; });
        return hit;
    }
    uint64_t slot70_remap_token_next = 1;
    std::array<RecentAppliedSlot70Unmap, kSlot70RecentAppliedCap> slot70_recent_applied{};
    uint32_t slot70_recent_applied_head = 0;
    std::atomic<uint64_t> slot70_applied_unmap_seq{0};
    uint64_t unmap_hook = 0;             // VkDeviceContext::add_unmap_hook: unmapped memory drops its slot-70 textures
    uint64_t map_tiles_applied_hook = 0; // VkDeviceContext::add_map_tiles_unmap_applied_hook (S7)
    std::atomic<uint64_t> slot70_unmap_evictions{0};
    std::atomic<uint64_t> slot70_hits{0}; // views of a texture already cached
    // Evidence for whether old address views outlive their replacement:
    // images a newer overlapping view replaced, those of them the game had been given a descriptor for, and
    // CopyDescriptorsSimple copies, made after a replacement, of a descriptor naming a replaced image's view.
    std::atomic<uint64_t> slot70_replaced{0}, slot70_replaced_described{0}, slot70_replaced_copies{0};
    std::atomic<uint64_t> slot70_cube_same_va_evictions{0};
    std::atomic<uint64_t> slot70_unmap_seq_spared{0};
    // GFX_LOG_ADDRESS_VIEWS=1: logs address views, replacements, guest frees, and mip underfills.
    bool log_address_view_replacements = false;
    // GFX_STOP_ON_MIP_UNDERFILL: 0=off, 1=stop on most>0 underfill, 2=stop on partial or most>0, 3=stop on all.
    uint32_t stop_on_mip_underfill = 0;
    std::atomic<uint64_t> placed_shared{0};
    std::atomic<uint64_t> lazy_placed_deferred{0};
    std::atomic<uint64_t> lazy_placed_materialized{0};
    std::atomic<uint64_t> lazy_placed_released_unmaterialized{0};
    std::atomic<bool> slot70_any_replaced{false}; // gates the copy-time test (slot 24) until the first replacement
    // Gates count_replaced_view_copies() in slot 24 (enabled only for checking/address-view logging/tests).
    std::atomic<bool> track_replaced_view_copies{false};
    // Tests (set_slot70_insert_hook_for_test, set_slot70_build_hook_for_test, slot70_evict_query_visits_for_test):
    std::atomic<bool> slot70_insert_hook_armed{false};
    std::mutex slot70_insert_hook_mutex;
    std::function<void()> slot70_insert_hook;
    std::atomic<bool> slot70_build_hook_armed{false};
    std::mutex slot70_build_hook_mutex;
    std::function<void()> slot70_build_hook;
    std::atomic<uint64_t> slot70_evict_query_visits{0};
    // Epoch lifetime for evicted slot-70 textures: an evicted image cannot be released while any open or closed
    // drawing/dispatching command list created/reset before its eviction still exists (copies of its bindless
    // descriptor may still be drawn with until those lists reset/destroy and their submissions complete).
    // Lock-free inline slot table avoids slot70_mutex on CreateCommandList for the first 2048 lists (recycled on
    // destroy); simultaneous lists beyond kSlot70InlineSlots overflow into live_list_epochs under slot70_mutex.
    static constexpr uint32_t kSlot70InlineSlots = 2048;
    // Cache-line-isolated per-list epoch slots so concurrent Reset/Close across gfxSubrender threads never false-share.
    struct alignas(64) Slot70EpochSlot {
        std::atomic<uint64_t> epoch{UINT64_MAX};
    };
    alignas(64) std::array<Slot70EpochSlot, kSlot70InlineSlots> slot70_inline_epochs{};
    std::atomic<uint32_t> slot70_inline_next{0};
    alignas(64) std::atomic<uint64_t> slot70_epoch{1};
    std::atomic<uint32_t> slot70_retired_count{0};
    std::vector<std::pair<uint64_t, Image*>> retired_address_textures;
    std::vector<uint32_t> slot70_free_slots; // recycled inline indices, protected by slot70_mutex
    std::vector<std::atomic<uint64_t>*>
        live_list_epochs;                       // overflow lists (> 2048 simultaneous), protected by slot70_mutex
    std::atomic<uint32_t> next_compute_lane{0}; // maps async compute queues to lanes 1..4
    // Synthetic < 4 GiB GPU descriptor handle allocator for shader-visible descriptor heaps whose CPU VA >= 4 GiB
    // (e.g. 48-bit Direct Live ReBAR FrameArena or HostHeap). Inline root-table packets truncate GPU handles to 32
    // bits, so >= 4 GiB shader-visible heaps receive non-overlapping 64 KiB-aligned ranges in [0xc0000000, 0xe0000000)
    // (strictly below host::mem::kLowWindowBase so they never alias Low4G heaps) and return them on release.
    struct SyntheticHeapGpuRange {
        uint64_t base = 0;
        uint64_t bytes = 0;
    };
    static constexpr uint64_t kSyntheticHeapGpuStart = 0xc0000000ull;
    static constexpr uint64_t kSyntheticHeapGpuEnd = 0xe0000000ull;
    static_assert(kSyntheticHeapGpuEnd <= host::mem::kLowWindowBase,
                  "synthetic descriptor-heap GPU handles must stay strictly below Window::Low4G");
    static constexpr uint64_t kSyntheticHeapGpuAlign = 0x10000ull;
    std::mutex synthetic_heap_gpu_mutex;
    uint64_t synthetic_heap_gpu_next = kSyntheticHeapGpuStart;
    std::vector<SyntheticHeapGpuRange> synthetic_heap_gpu_free;
    XsDevice() : XsDeviceHeader{nullptr, {1}, 0, 0, 1, {}} {
        for (auto& e : slot70_inline_epochs)
            e.epoch.store(UINT64_MAX, std::memory_order_relaxed);
    }
    ~XsDevice();
};

struct XsRootSignature {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    std::vector<uint8_t> blob;
    uint64_t blob_hash = 0; // cached FNV-1a hash of `blob` for pipeline capture (GFX-B08)
    std::shared_ptr<RootEntry> entry;
    std::u16string name;
};

// q17: >= 0x30 readable bytes; +0x10..+0x2f are copied into the list before the room test.
struct alignas(16) XsPipelineState {
    void* const* vtable;        // +0x00
    std::atomic<uint32_t> refs; // +0x08
    uint32_t pad_0c;            // +0x0c
    uint8_t inline_packet[32];  // +0x10..+0x2f (only room paths read them)
    XsDevice* dev = nullptr;
    std::shared_ptr<PipelineEntry> entry;
    void* root = nullptr; // retained XsRootSignature
    std::u16string name;
    XsPipelineState() : vtable(nullptr), refs(1), pad_0c(0), inline_packet{} {}
};
static_assert(offsetof(XsPipelineState, inline_packet) == 0x10);

template <typename T> GFX_MS_ABI uint32_t add_ref(T* self) {
    return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}
template <typename T> GFX_MS_ABI uint32_t release_delete(T* self) {
    const uint32_t r = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (r == 0)
        delete self;
    return r;
}
uint32_t release_com(void* obj);
void add_ref_com(void* obj);
std::u16string copy_wide(const char16_t* s);
std::string narrow(const std::u16string& w);
template <typename T> GFX_MS_ABI int32_t set_name(T* self, const char16_t* name) {
    self->name = copy_wide(name);
    return kS_OK;
}

// d3d12_xs.cpp
XsDevice* active_com_device() noexcept;

// d3d12_pipelines.cpp
const std::array<void*, 16>& pso_vtable();
uint32_t install_sampler(XsDevice* dev, const HwSamplerDescriptor& unindexed, const DecodedSamplerState& st,
                         uint64_t rip);
void install_recorded_samplers(XsDevice* dev);
void close_sampler_file(XsDevice* dev) noexcept;
std::string pipeline_cache_path();
void save_pipeline_cache(XsDevice* dev);
void save_pipeline_cache_now_and_then(XsDevice* dev);
void start_compute_prewarm(XsDevice* dev);
void stop_compute_prewarm(XsDevice* dev);
void destroy_gpl_cache(XsDevice* dev);
void gpl_end_frame(XsDevice* dev) noexcept;
GFX_MS_ABI int32_t device_create_pipeline_state(XsDevice* self, const D3D12PipelineStateStreamDesc* sd, const Guid*,
                                                void** out);
GFX_MS_ABI int32_t device_create_compute_pipeline(XsDevice* self, const D3D12ComputePipelineStateDesc* d, void*, void*,
                                                  const Guid*, void** out);
GFX_MS_ABI int32_t device_derive_pso_55(XsDevice* self, void* cached, uint32_t patches, const void*, const Guid*,
                                        void** out);
GFX_MS_ABI int32_t device_rehydrate_pso_57(XsDevice* self, const void* node_desc, const Guid*, void** out);
GFX_MS_ABI int32_t device_deserialize_compute_67(XsDevice* self, const void* desc, const Guid*, void** out);
GFX_MS_ABI int32_t device_create_state_object_101();

// Stage 3G-5: Pre-encoded Vulkan image descriptors prepared outside slot70_mutex during B1 in-place promotion
// (implemented in vk_init.cpp and consumed by VkDeviceContext::rebind_heap_index so vkWriteResourceDescriptorsEXT
// never runs under slot70_mutex while preserving strict in-order pending_rebinds_ publication).
struct PreencodedImageDescriptor {
    const ImageView* view = nullptr;
    bool storage = false;
    std::vector<uint8_t> bytes;
};

void prepare_rebind_descriptor_offlock(VkDeviceContext* ctx, ImageView* new_view, bool storage,
                                       std::vector<uint8_t>& out_bytes);

class ScopedPreencodedImageDescriptors {
  public:
    explicit ScopedPreencodedImageDescriptors(const std::vector<PreencodedImageDescriptor>* entries) noexcept;
    ~ScopedPreencodedImageDescriptors() noexcept;
    ScopedPreencodedImageDescriptors(const ScopedPreencodedImageDescriptors&) = delete;
    ScopedPreencodedImageDescriptors& operator=(const ScopedPreencodedImageDescriptors&) = delete;

  private:
    const std::vector<PreencodedImageDescriptor>* prev_ = nullptr;
};

namespace xs_detail {
bool bink_in_register_scope() noexcept;
bool bink_plane_is_registered(uint64_t va);
} // namespace xs_detail

} // namespace host::gfx
