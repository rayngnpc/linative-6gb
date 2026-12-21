#pragma once
// Host-side observation adapters for the streaming and explicit-writeback sites.
// Their bound jumps enter a host adapter which observes the event and replays the displaced stock instructions.

#include "gfx/memory/event_types.h"
#include "patch_site.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace host::app {

struct GameEventCallerStat {
    uint64_t pc = 0;
    uint64_t calls = 0;
    uint64_t spans = 0;
    uint64_t bytes = 0;
    uint64_t full_fallback_calls = 0; // cpu_map_unmap: calls falling back to full mapped_size (written_end == 0)
    uint64_t full_fallback_bytes = 0; // cpu_map_unmap: bytes published by those written_end == 0 fallback calls
};

// Checking-mode tracker summary for non-read-only grcTexture_MapCpu records per caller return PC.
struct CpuMapOutstandingStat {
    uint64_t caller_pc = 0;
    uint64_t maps = 0;
    uint64_t outstanding = 0;
    uint64_t max_age_frames = 0;
};

struct GameEventStats {
    bool placed_applied = false;
    bool release_applied = false;
    bool mip_applied = false;
    bool writeback_applied = false;
    bool sub390_commit_applied = false;
    bool sw_decode_multi_applied = false;
    bool sw_decode_single_applied = false;
    bool cpu_map_unmap_applied = false;
    bool cpu_map_track_applied = false;
    bool map_data_applied = false;
    bool map_types_applied = false;
    bool meta_data_applied = false;
    bool small_slab_applied = false;

    uint64_t placed_calls = 0;
    uint64_t placed_calls_with_phys = 0;
    uint64_t placed_phys_spans = 0;
    uint64_t placed_phys_bytes = 0;
    uint64_t placed_virt_spans = 0;
    uint64_t placed_virt_bytes = 0;

    uint64_t release_calls = 0;
    uint64_t release_pages_4k = 0;
    uint64_t release_bytes = 0;

    uint64_t pool_free_calls = 0; // arena page ranges returned to the page pool (stream.pool_free_provenance)
    uint64_t pool_free_bytes = 0;

    uint64_t mip_calls = 0;
    uint64_t mip_backing_swaps = 0;
    uint64_t mip_status_only = 0;
    uint64_t mip_bytes = 0;
    uint64_t mip_swap_bytes = 0;
    uint64_t mip_status_bytes = 0;

    uint64_t writeback_calls = 0;
    uint64_t writeback_zero_size = 0;
    uint64_t writeback_bytes = 0;

    uint64_t sw_decode_calls = 0;
    uint64_t sw_decode_bytes = 0;

    uint64_t cpu_map_unmap_calls = 0;
    uint64_t cpu_map_unmap_bytes = 0;
    uint64_t cpu_map_unmap_full_fallback_calls = 0; // calls falling back to full mapped_size because written_end == 0
    uint64_t cpu_map_unmap_full_fallback_bytes = 0;
    uint64_t cpu_map_unmap_non_arena_skipped = 0; // non-arena (Slot 2 / Pool 0 / committed) unmaps filtered out
    uint64_t cpu_map_outstanding_total = 0;       // checking-mode count of currently unclosed non-RO CPU mappings

    uint64_t map_data_held = 0;       // MapDataStore placements published after sub_140465c20's fixups
    uint64_t map_data_late_flush = 0; // held placements published by the thread's next placed_chunks call instead
    uint64_t small_slab_calls = 0;    // physical chunks below 0x801 bytes retired as their slab allocator frees them
    uint64_t small_slab_bytes = 0;

    std::vector<GameEventCallerStat> placed_callers;
    std::vector<GameEventCallerStat> release_callers;
    std::vector<GameEventCallerStat> writeback_callers;
    std::vector<GameEventCallerStat> sw_decode_callers;
    std::vector<GameEventCallerStat> cpu_map_unmap_callers;
    std::vector<CpuMapOutstandingStat> cpu_map_outstanding;
};

using GameEventSpan = host::gfx::memory::EventPublishSpan;

// Classification of a stream.placed_chunks caller return PC (S02): a measured caller the image holds, or KeepTracked.
struct PlacedCallerClass {
    host::gfx::memory::EventTrackPolicy policy = host::gfx::memory::EventTrackPolicy::KeepTracked;
    const char* family = nullptr;
};
PlacedCallerClass game_events_classify_placed_caller(uint64_t caller_pc) noexcept;
// Finds the measured callers in the image at `image_base` (each where its bytes are); returns how many it found.
size_t game_events_bind_placed_callers(uint64_t image_base) noexcept;
// Byte-verified MapDataStore placed_chunks return PC bound by stream.map_data_post_fixup (0 if unbound).
uint64_t game_events_map_data_placed_return() noexcept;
// True when stream.cpu_map_unmap is configured to skip gfxBvh_FillGeometryDescs+0x468 full-buffer fallbacks
// (bvh_announce publishes exact TLAS instance bytes instead). Driven by RtManager via
// game_events_set_skip_sw_bvh_rehydrate() so game_events can never stay ON when RtManager fails init or shuts down.
bool game_events_skip_sw_bvh_rehydrate() noexcept;
void game_events_set_skip_sw_bvh_rehydrate(bool enable) noexcept;
// Lock-free translation from a streaming-arena GPU alias VA to its CPU-view VA using the arena base globals bound
// by stream.placed_chunks. Returns 0 when unbound or when `gpu_va` is outside [alias_base, alias_base + alias_size).
uint64_t game_events_translate_gpu_to_cpu_arena_va(uint64_t gpu_va, uint64_t alias_base, uint64_t alias_size) noexcept;
// Lock-free translation from a streaming-arena CPU-view VA to its GPU-alias VA (returns `va` unchanged when
// unbound or outside the CPU arena).
uint64_t game_events_translate_cpu_to_gpu_arena_va(uint64_t va) noexcept;

// Optional downstream consumer (GpuMemory / gfx in main.cpp). Callbacks are invoked directly from guest threads;
// `retire_subpages` and `observe_release_gpu` run under the guest page-pool lock and MUST be strictly lock-free and
// wait-free.
struct GameEventSink {
    void* ctx = nullptr;
    void (*publish_placed)(void* ctx, const GameEventSpan* spans, size_t count,
                           host::gfx::memory::EventTrackPolicy policy, const char* family, uint64_t caller_pc,
                           uint64_t seq) noexcept = nullptr;
    void (*publish_virtual)(void* ctx, const GameEventSpan* spans, size_t count, const char* family, uint64_t caller_pc,
                            uint64_t seq) noexcept = nullptr;
    void (*publish_writeback)(void* ctx, uint64_t cpu_va, uint64_t bytes, uint64_t caller_pc,
                              uint64_t seq) noexcept = nullptr;
    // Set false when `publish_writeback` ignores `seq` (production GpuMemory::publish_event_bytes) to skip global
    // `next_event_seq()` atomic contention across worker threads. Defaults true for tests asserting monotonic `seq`.
    bool publish_writeback_needs_seq = true;
    // Batched lock-free FrameArena commit (memory.sub390_commit -> GpuMemory::commit_frame_arena_spans_lockfree).
    void (*commit_frame_arena_spans)(void* ctx, const host::gfx::memory::FrameArenaSpan* spans, size_t count,
                                     uint64_t caller_pc) noexcept = nullptr;
    void (*retire_subpages)(void* ctx, uint64_t cpu_va, uint64_t bytes, uint64_t seq) noexcept = nullptr;
    // Wait-free texture-cache observation hooks (stream.release_subpages translated to GPU VA, stream.mip_residency).
    void (*observe_release_gpu)(void* ctx, uint64_t gpu_va, uint64_t cpu_va, uint64_t bytes,
                                uint64_t caller_pc) noexcept = nullptr;
    void (*free_mip_block)(void* ctx, uint64_t gpu_va, uint32_t bytes) noexcept = nullptr;
    // Arena pages returned to the page pool (stream.pool_free_provenance, memory.subpage_virtual_free): CPU-view VA.
    void (*pool_free)(void* ctx, uint64_t cpu_va, uint64_t bytes) noexcept = nullptr;
    // Physical streaming-arena chunks placed by memArena_PlaceResource (stream.place_resource): CPU-view VA + bytes.
    void (*place_arena_chunk)(void* ctx, uint64_t cpu_va, uint64_t bytes) noexcept = nullptr;
    // Pool-0 HostHeap allocator/deallocator + M8 ownership check (memory.pool0_alloc/free,
    // memory.allocator_free_check).
    void* (*pool0_alloc)(void* ctx, uint64_t size, uint64_t align) noexcept = nullptr;
    bool (*pool0_free)(void* ctx, void* ptr) noexcept = nullptr;
    bool (*host_heap_contains)(void* ctx, const void* ptr) noexcept = nullptr;
    // Completion-only mip residency observer (0x1443c4bf0): does not observe retire/evict (0x140121c70 / 0x1443c4d90).
    void (*observe_mip_residency)(void* ctx, uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes,
                                  uint8_t completed_rank, uint8_t cap_rank) noexcept = nullptr;
    // Observe-only cross-check feed for TextureRegistry (carries grcTexture* identity, handle*, slot, layout, ranks).
    void (*observe_mip_residency_tex)(void* ctx, uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                      uint32_t layout_index, uint64_t old_gpu_va, uint64_t res_gpu_va,
                                      uint64_t res_bytes, uint8_t from_rank, uint8_t to_rank, uint8_t completed_rank,
                                      uint8_t cap_rank) noexcept = nullptr;
    // Boot-time Range E layout hook (memory.range_e_layout): reports Pool 2's base VA (*0x1477ae200) and validated
    // triple-buffered per-frame clwb rings (Pool 2 at *0x1477ae200[0..2] and Pool 3 at *0x1477ae218[0..2], plus Pool 1
    // at *0x1477ae1e8[0..1]) once grcGpuHeap_LayoutRangesDE finishes.
    void (*observe_range_e_layout)(void* ctx, uint64_t suffix_va, const host::gfx::memory::Tier3SuffixRing* rings,
                                   size_t ring_count) noexcept = nullptr;
    // Boot-time Direct Live ReBAR Range E suffix WB buffer redirect (memory.range_e_suffix_redirect): allocates a
    // standalone WB CPU-RAM buffer for Range E's GPU-RO suffix [Pool 2..Range E end) before grcGpuHeap_LayoutRangesDE
    // lays out Pool 2..Sub390.
    bool (*allocate_direct_frame_arena_suffix)(void* ctx, uint64_t range_e_base, uint64_t p2_offset_in_range_e,
                                               uint64_t* out_wb_va, uint64_t* out_suffix_size) noexcept = nullptr;
    // Boot-time Range E Sub390 pool layout hook (memory.sub390_boot_publish): reports Sub390's VA/size and the 24
    // primary gfxSub390Pool descriptors (slot_base, element_size, element_count, used_flags) so checking-mode suffix
    // parity spot-checks verify live slots while skipping retired intrusive freelist links.
    void (*observe_sub390_layout)(void* ctx, uint64_t sub390_va, uint64_t sub390_size,
                                  const host::gfx::memory::Sub390PrimaryPoolDesc* pools,
                                  size_t pool_count) noexcept = nullptr;
    // Checking-only FrameArena ring-wrap hooks (memory.range_de_rotate_check, memory.sub390_retire_check; null when
    // --checking is off): register tracked Range D/E & Sub390 Pool 6 MeshArena rings and check incoming slots on
    // rotation against in-flight GPU readers.
    void (*observe_frame_arena_check_ring)(void* ctx, host::gfx::memory::FrameArenaCheckRingId id, uint64_t base,
                                           uint64_t stride, uint32_t count) noexcept = nullptr;
    void (*observe_frame_arena_ring_rotate)(void* ctx, host::gfx::memory::FrameArenaCheckRingId id,
                                            uint32_t incoming_slot, uint64_t caller_pc) noexcept = nullptr;
    // Checking-only persistent descriptor free observer (memory.range_a_freelist_free; null when --checking
    // is off): fires BEFORE the guest Treiber push publishes the freed slot to AllocPersistent.
    void (*note_persistent_desc_free)(void* ctx, uint64_t cpu_handle) noexcept = nullptr;
};

// The diagnostics' settings (the launch configuration's game_events_log, trace_asset_offsets).
// Takes effect at once; unconfigured: no logs, no traced offsets.
struct GameEventsConfig {
    std::string log = "0";     // 0: none, all, or the number of lines per event kind
    std::string asset_offsets; // archive offsets (hex) to trace, comma-separated, each optionally "+<probe offset>"
    bool checking = false;     // checking-mode diagnostics (outstanding non-RO cpu_map tracker; zero overhead when off)
    bool skip_sw_bvh_rehydrate = false;
};
void game_events_configure(const GameEventsConfig& cfg);
// Frame-boundary notification (present): updates checking-mode outstanding cpu_map ages and emits once-per-caller
// mem.cpu_map_unclosed warnings when a non-RO mapping stays open across frames. Zero-cost no-op when checking is off.
void game_events_on_frame(uint64_t frame) noexcept;
void game_events_set_sink(const GameEventSink& sink);
void game_events_clear_sink();
// Commits a post-placement CPU write span through the active writeback sink (fast lock-free no-op for non-ArenaHeap
// destinations or when no sink is bound).
void game_events_publish_arena_write(uint64_t cpu_va, uint64_t bytes, uint64_t caller_pc) noexcept;

// Adapter entry points registered through code_patch_function() in view.cpp.
void* game_events_placed_chunks_entry();
void* game_events_release_subpages_entry();
void* game_events_map_data_post_fixup_entry();
void* game_events_map_types_post_fixup_entry();
void* game_events_meta_data_post_fixup_entry();
void* game_events_release_small_slab_entry();
void* game_events_mip_residency_entry();
void* game_events_free_mip_block_entry();
void* game_events_pool_free_entry();
void* game_events_place_resource_entry();
void* game_events_pool0_alloc_entry();
void* game_events_pool0_free_entry();
void* game_events_allocator_free_check_entry();
void* game_events_explicit_writeback_entry();
void* game_events_range_e_layout_entry();
void* game_events_range_e_suffix_redirect_entry();
void* game_events_range_e_suffix_offset_entry();
void* game_events_range_e_suffix_bind_cbv_gfx_entry();
void* game_events_range_e_suffix_bind_cbv_cmp_entry();
void* game_events_range_de_rotate_check_entry();
void* game_events_sub390_retire_check_entry();
void* game_events_subpage_virtual_alloc_enter_entry();
void* game_events_subpage_virtual_alloc_op_entry();
void* game_events_subpage_virtual_find_entry();
void* game_events_subpage_virtual_free_op_entry();
void* game_events_sub390_commit_entry();
void* game_events_sub390_boot_publish_entry();
void* game_events_sw_decode_multi_entry();
void* game_events_sw_decode_single_entry();
void* game_events_cpu_map_unmap_entry();
void* game_events_cpu_map_track_entry();
void* game_events_desc_table_build_gfx_entry();
void* game_events_desc_table_build_cmp_entry();
void* game_events_pass_desc_update_raw_srv_entry();
void* game_events_range_a_freelist_init_entry();
void* game_events_range_a_freelist_alloc_entry();
void* game_events_range_a_freelist_free_entry();

// Binding hooks called from CodePatchFunction::on_applied after each patch jump is written: the resume point and the
// game addresses each patch binds (`[[target]]`, native/mods/patches/<name>.toml).
bool game_events_on_placed_chunks_applied(const PatchSite& p, std::string& err);
bool game_events_on_release_subpages_applied(const PatchSite& p, std::string& err);
bool game_events_on_map_data_post_fixup_applied(const PatchSite& p, std::string& err);
bool game_events_on_map_types_post_fixup_applied(const PatchSite& p, std::string& err);
bool game_events_on_meta_data_post_fixup_applied(const PatchSite& p, std::string& err);
bool game_events_on_release_small_slab_applied(const PatchSite& p, std::string& err);
bool game_events_on_free_mip_block_applied(const PatchSite& p, std::string& err);
bool game_events_on_pool_free_applied(const PatchSite& p, std::string& err);
void game_events_bind_pool_free_for_test(uint64_t resume, const uint64_t* cpu_base_ptr);
bool game_events_on_place_resource_applied(const PatchSite& p, std::string& err);
void game_events_bind_place_resource_for_test(uint64_t resume, const uint64_t* used_ptr, const uint64_t* peak_ptr);
bool game_events_on_pool0_alloc_applied(const PatchSite& p, std::string& err);
bool game_events_on_pool0_free_applied(const PatchSite& p, std::string& err);
void game_events_bind_pool0_free_for_test(uint64_t get_pool, uint64_t free_via_vtable);
bool game_events_on_allocator_free_check_applied(const PatchSite& p, std::string& err);
bool game_events_on_mip_residency_applied(const PatchSite& p, std::string& err);
bool game_events_on_explicit_writeback_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_e_layout_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_e_suffix_redirect_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_e_suffix_offset_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_e_suffix_bind_cbv_gfx_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_e_suffix_bind_cbv_cmp_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_de_rotate_check_applied(const PatchSite& p, std::string& err);
bool game_events_on_sub390_retire_check_applied(const PatchSite& p, std::string& err);
bool game_events_on_subpage_virtual_alloc_enter_applied(const PatchSite& p, std::string& err);
bool game_events_on_subpage_virtual_alloc_op_applied(const PatchSite& p, std::string& err);
bool game_events_on_subpage_virtual_find_applied(const PatchSite& p, std::string& err);
bool game_events_on_subpage_virtual_free_op_applied(const PatchSite& p, std::string& err);
bool game_events_on_sub390_commit_applied(const PatchSite& p, std::string& err);
bool game_events_on_sub390_boot_publish_applied(const PatchSite& p, std::string& err);
bool game_events_on_sw_decode_multi_applied(const PatchSite& p, std::string& err);
bool game_events_on_sw_decode_single_applied(const PatchSite& p, std::string& err);
bool game_events_on_cpu_map_unmap_applied(const PatchSite& p, std::string& err);
bool game_events_on_cpu_map_track_applied(const PatchSite& p, std::string& err);
// Optional streaming-arena size global (`mem_arena_size`, resolved independently from `host_located()` so a locator
// miss leaves `stream.cpu_map_{unmap,track}` installed with arena filtering failed open).
void game_events_bind_cpu_map_arena_size(const uint64_t* arena_size_ptr) noexcept;
bool game_events_on_desc_table_build_gfx_applied(const PatchSite& p, std::string& err);
bool game_events_on_desc_table_build_cmp_applied(const PatchSite& p, std::string& err);
bool game_events_on_pass_desc_update_raw_srv_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_a_freelist_init_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_a_freelist_alloc_applied(const PatchSite& p, std::string& err);
bool game_events_on_range_a_freelist_free_applied(const PatchSite& p, std::string& err);

void game_event_log(const char* line) noexcept;

// Direct binders for synthetic tests where the target globals/helpers sit at test-chosen addresses.
void game_events_bind_placed_chunks_for_test(uint64_t resume, const uint64_t* cpu_base_ptr,
                                             const uint64_t* gpu_base_ptr);
void game_events_bind_release_subpages_for_test(uint64_t resume, uint64_t helper_addr);
void game_events_bind_map_data_post_fixup_for_test(uint64_t resume, uint64_t placed_return);
void game_events_bind_map_types_post_fixup_for_test(uint64_t resume, uint64_t placed_return);
void game_events_bind_meta_data_post_fixup_for_test(uint64_t resume, uint64_t placed_return);
void game_events_bind_release_small_slab_for_test(uint64_t resume);
void game_events_bind_mip_residency_for_test(uint64_t resume);
void game_events_bind_explicit_writeback_for_test(uint64_t resume);
void game_events_bind_range_e_layout_for_test(const uint64_t* base_ptr, const uint64_t* p2_ptr,
                                              bool has_full_rings = false);
void game_events_bind_range_e_suffix_redirect_for_test(uint64_t resume) noexcept;
void game_events_bind_range_e_suffix_offset_for_test(const uint64_t* range_c_base_ptr) noexcept;
void game_events_bind_range_e_suffix_bind_cbv_for_test(const uint64_t* range_c_base_ptr, void* gfx_callee,
                                                       void* cmp_callee) noexcept;
void game_events_bind_range_de_rotate_check_for_test(const uint64_t* rings_ptr, const uint32_t* sizes_ptr,
                                                     const uint32_t* counts_ptr, const uint8_t* indices_ptr,
                                                     uint64_t* pool5_base_ptr);
void game_events_bind_sub390_retire_check_for_test(const uint32_t* mesh_bank_ptr, const uint64_t* vb_bytes_ptr,
                                                   const uint64_t* vb_base_ptr, const uint64_t* ib_bytes_ptr,
                                                   const uint64_t* ib_base_ptr, uint32_t* ib_cursor_ptr);
void game_events_bind_subpage_virtual_for_test(uint64_t alloc_enter_resume, uint64_t alloc_op_resume,
                                               uint64_t find_pt_addr, uint64_t find_head, uint64_t find_unlinked,
                                               uint64_t find_not_found, uint64_t free_pt_addr, uint64_t free_op_resume);
void game_events_bind_sub390_commit_for_test(uint64_t resume, uint64_t site, const uint8_t* registry_ptr,
                                             const uint8_t* const* pool3_buf_ptr, const uint64_t* vb_base_ptr,
                                             const uint64_t* ib_base_ptr, const uint8_t* const* srv_pool_buf_ptr,
                                             const uint8_t* const* blob500_buf_ptr);
void game_events_bind_sub390_boot_publish_for_test(const uint64_t* base_ptr, const uint64_t* size_ptr, uint64_t site);
void game_events_bind_sw_decode_for_test(uint64_t multi_callee, uint64_t multi_site, uint64_t single_callee,
                                         uint64_t single_site);
void game_events_bind_cpu_map_unmap_for_test(uint64_t resume, uint64_t bink_start, uint64_t bink_end,
                                             uint64_t bvh_tlas_return = 0);
void game_events_bind_cpu_map_track_for_test(uint64_t bink_start, uint64_t bink_end);
// Binds streaming-arena bounds (cpu_base, gpu_base, arena_size in bytes) used by stream.cpu_map_{unmap,track} to filter
// out non-arena Slot 2 / Pool 0 / committed mappings. Passing nullptr for any pointer clears back to fail-open.
void game_events_bind_cpu_map_arena_bounds_for_test(const uint64_t* cpu_base_ptr, const uint64_t* gpu_base_ptr,
                                                    const uint64_t* arena_size_ptr) noexcept;
struct DescTableBuildTestBindings {
    const void* const* null_srv = nullptr; // array of 5 pointers to 32-byte null SRV descriptors
    const void* const* null_uav = nullptr; // array of 5 pointers to 32-byte null UAV descriptors
    const void* const* null_cbv = nullptr; // pointer to 1 pointer to 32-byte null CBV descriptor
    uint64_t gfx_srv_inline_thunk = 0;     // MS-ABI uint64_t(cmd_ctx, slot, old_ptr, inline_bytes)
    uint64_t gfx_cbv_inline_thunk = 0;     // MS-ABI uint64_t(cmd_ctx, slot, old_ptr, inline_bytes)
    uint64_t cmp_srv_inline_thunk = 0;     // MS-ABI uint64_t(cmd_ctx, slot, old_ptr, inline_bytes)
    uint64_t cmp_cbv_inline_thunk = 0;     // MS-ABI uint64_t(cmd_ctx, slot, old_ptr, inline_bytes)
};
void game_events_bind_desc_table_build_for_test(const DescTableBuildTestBindings& b) noexcept;
struct PassDescUpdateRawSrvTestBindings {
    void* const* gfx_device = nullptr; // pointer to ID3D12Device11* (vtable[70] invoked directly)
    const uint32_t* desc_stride = nullptr;
    const uint64_t* arena_cpu_base = nullptr;
    const uint64_t* arena_size = nullptr;
    const uint64_t* arena_gpu_base = nullptr;
};
void game_events_bind_pass_desc_update_raw_srv_for_test(const PassDescUpdateRawSrvTestBindings& b) noexcept;
struct RangeAFreelistTestBindings {
    void* main_desc_heap = nullptr; // pointer to heap pointer (`*main_desc_heap` has stride at +0x30)
    uint64_t suballoc_alloc = 0;    // MS-ABI void(void* suballoc, uint64_t* out_base, uint64_t count, uint32_t align)
    void* free_list = nullptr;      // 24-byte { void* heap; uint64_t base; uint64_t head; }
};
void game_events_bind_range_a_freelist_for_test(const RangeAFreelistTestBindings& b) noexcept;

// Optional per-event logger (set by view.cpp to runlog_line; gated by VKX_GAME_EVENTS_LOG).
using GameEventLogFn = void (*)(const char* line);
void game_events_set_logger(GameEventLogFn fn);
// Drain any deferred diagnostic records queued lock-free by stream.release_subpages (S03).
void game_events_drain_logs();

// Reset counters and per-caller tables (for unit tests).
void game_events_reset_stats();

// Snapshot current counters (lock-free atomic reads; safe during stop/watchdog reports).
GameEventStats game_events_stats();

// Format stop-report lines (empty when no event patch was applied and no events were seen).
// Optional `streaming_vram_bytes` (and `guest_used_bytes`, defaulting to `pt.total_mapped_bytes()` when 0) compute
// the stop-time `vram_per_guest_byte` / `vram_per_gpu_mapped_byte` ratios off-lock.
std::vector<std::string> game_events_format_report(uint64_t elapsed_us,
                                                   const std::function<std::string(uint64_t)>& describe_pc,
                                                   uint64_t streaming_vram_bytes = 0, uint64_t guest_used_bytes = 0);

} // namespace host::app
