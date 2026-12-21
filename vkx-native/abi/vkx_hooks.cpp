// The C ABI's observation hooks (0.6): the rules vkx places (host/app/hooks/rules.inc, made by tools/hook_rules.py
// from the shared port's patch rule files), bound against the executable's stock bytes as their binder binds them
// (patch/src/code_patch.cpp: the one match of a pattern in a section, the stock bytes at each write, targets at a place,
// decoded through an instruction, or located by another pattern), the host function each jump goes to (their
// host_patches.cpp table, for the groups ported), and the call that tells a host function where its site is (their
// code_patch_engine.cpp: after the jump is written, with the covered run's end as the resume address). The host
// (nativ64) writes the sites; this file only binds, answers and calls.
#include "vkx.h"
#include "vkx_host.h"

#include "boot_pipeline_drain.h"
#include "bvh_announce.h"
#include "dlss_seam.h"
#include "entity_batch_commit.h"
#include "game_events.h"
#include "gfx/adaptive_res.h"
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/memory_fit.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/textures/texture_registry.h"
#include "gfx/d3d12_xs.h"
#include "gfx/rt_manager.h"
#include "gfx/rt_registry.h"
#include "gfx/vk_backend.h"
#include "guest_hook.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"
#include "mods/core/code_patch.h"
#include "patch_site.h"
#include "player_hooks.h"
#include "preset_overrides.h"
#include "range_e_publish_gpu_flag.h"
#include "rt_local_shadows_resolve.h"
#include "rt_pool_hooks.h"
#include "runlog.h"
#include "slot2_demand.h"
#include "smallblock_check.h"
#include "sr_spatial_filter_fullres.h"
#include "streamed_texture_hooks.h"
#include "texture_commit_hooks.h"
#include "texture_readback_hooks.h"
#include "ultrawide_layout.h"
#include "vehicle_2lyr_lock.h"
#include "vehicle_glass_vb_publish.h"
#include "video_events.h"

#include <algorithm>
#include <span>
#include <charconv>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct HookStubPiece {
    int kind; // 0 a byte, 1 abs64 of an image RVA, 2 abs64 of a located name, 3 abs64 of the resume address
    uint32_t value;
    const char* located;
};
struct HookWrite {
    uint32_t at;
    const uint8_t* expect;
    uint32_t expect_len;
    const uint8_t* bytes;
    uint32_t bytes_len;
    const char* jump;
    bool returns_to_caller;
    const HookStubPiece* stub;
    uint32_t stub_len;
};
struct HookTarget {
    const char* name;
    int kind; // 0 at, 1 decode, 2 located
    uint32_t at;
    const char* located;
};
struct HookLocated {
    const char* name;
    const char* section;
    const int16_t* pattern;
    uint32_t len;
    uint32_t at;
    bool decode;
};
struct HookRule {
    const char* name;
    const char* group;
    const char* section;
    const int16_t* pattern;
    uint32_t pattern_len;
    uint32_t stated_rva;
    const HookWrite* writes;
    uint32_t write_count;
    const HookTarget* targets;
    uint32_t target_count;
};

#include "rules.inc"

constexpr size_t kRuleCount = sizeof(kRules) / sizeof(kRules[0]);

// ---------------------------------------------------------------- the host functions (their host_patches.cpp)
using host::app::PatchSite;
struct HostFunction {
    const char* name;
    void* (*entry)();
    bool (*on_applied)(const PatchSite&, std::string&);
};
using namespace host::app;
const HostFunction kFunctions[] = {
    {"stream.placed_chunks", &game_events_placed_chunks_entry, &game_events_on_placed_chunks_applied},
    {"stream.release_subpages", &game_events_release_subpages_entry, &game_events_on_release_subpages_applied},
    {"stream.map_data_post_fixup", &game_events_map_data_post_fixup_entry, &game_events_on_map_data_post_fixup_applied},
    {"stream.map_types_post_fixup", &game_events_map_types_post_fixup_entry,
     &game_events_on_map_types_post_fixup_applied},
    {"stream.meta_data_post_fixup", &game_events_meta_data_post_fixup_entry,
     &game_events_on_meta_data_post_fixup_applied},
    {"stream.release_small_slab", &game_events_release_small_slab_entry, &game_events_on_release_small_slab_applied},
    {"stream.free_mip_block", &game_events_free_mip_block_entry, &game_events_on_free_mip_block_applied},
    {"stream.pool_free_provenance", &game_events_pool_free_entry, &game_events_on_pool_free_applied},
    {"stream.place_resource", &game_events_place_resource_entry, &game_events_on_place_resource_applied},
    {"stream.mip_residency", &game_events_mip_residency_entry, &game_events_on_mip_residency_applied},
    {"stream.sw_decode_multi", &game_events_sw_decode_multi_entry, &game_events_on_sw_decode_multi_applied},
    {"stream.sw_decode_single", &game_events_sw_decode_single_entry, &game_events_on_sw_decode_single_applied},
    {"stream.cpu_map_unmap", &game_events_cpu_map_unmap_entry, &game_events_on_cpu_map_unmap_applied},
    {"stream.cpu_map_track", &game_events_cpu_map_track_entry, &game_events_on_cpu_map_track_applied},
    {"stream.tex_create", &streamed_tex_create_entry, &streamed_tex_on_create_applied},
    {"stream.tex_commit_cap", &streamed_tex_commit_cap_entry, &streamed_tex_on_commit_cap_applied},
    {"stream.tex_update_residency", &streamed_tex_update_residency_entry, &streamed_tex_on_update_residency_applied},
    {"stream.tex_read_into", &streamed_tex_read_into_entry, &streamed_tex_on_read_into_applied},
    {"stream.tex_request", &streamed_tex_request_entry, &streamed_tex_on_request_applied},
    {"stream.tex_publish", &streamed_tex_publish_entry, &streamed_tex_on_publish_applied},
    {"stream.tex_evict", &streamed_tex_evict_entry, &streamed_tex_on_evict_applied},
    {"stream.tex_retire", &streamed_tex_retire_entry, &streamed_tex_on_retire_applied},
    {"stream.tex_detach", &streamed_tex_detach_entry, &streamed_tex_on_detach_applied},
    {"stream.tex_load_pool", &streamed_tex_load_pool_entry, &streamed_tex_on_load_pool_applied},
    // memory (their host_patches.cpp kPatchFunctions, in their order)
    {"memory.budgets", [] { return host::gfx::memory::game_budgets_entry(); },
     [](const PatchSite& p, std::string& err) { return host::gfx::memory::game_budgets_bind(p.site, err); }},
    {"memory.budgets_model_ceiling", [] { return host::gfx::memory::game_budgets_model_ceiling_entry(); }, nullptr},
    {"memory.budgets_update_boundary", [] { return host::gfx::memory::game_budgets_update_boundary_entry(); },
     [](const PatchSite& p, std::string& err) {
         host::gfx::memory::GameBudgetUpdateBoundaryTargets t{};
         if (!p.target("reap_pending", t.reap_pending, err) ||
             !p.target("published_pool_counts", t.published_pool_counts, err) ||
             !p.target("update_groups", t.update_groups, err) || !p.target("lock", t.lock, err) ||
             !p.target("evict_over_budget", t.evict_over_budget, err) ||
             !p.target("build_request_batch", t.build_request_batch, err) || !p.target("unlock", t.unlock, err) ||
             !p.target("rotate_lanes", t.rotate_lanes, err) || !p.target("process", t.process, err))
             return false;
         return host::gfx::memory::game_budgets_bind_update_boundary(t, err);
     }},
    {"memory.pool0_alloc", &game_events_pool0_alloc_entry, &game_events_on_pool0_alloc_applied},
    {"memory.pool0_free", &game_events_pool0_free_entry, &game_events_on_pool0_free_applied},
    {"memory.allocator_free_check", &game_events_allocator_free_check_entry,
     &game_events_on_allocator_free_check_applied},
    {"memory.range_e_layout", &game_events_range_e_layout_entry, &game_events_on_range_e_layout_applied},
    {"memory.range_e_suffix_redirect", &game_events_range_e_suffix_redirect_entry,
     &game_events_on_range_e_suffix_redirect_applied},
    {"memory.range_e_suffix_offset", &game_events_range_e_suffix_offset_entry,
     &game_events_on_range_e_suffix_offset_applied},
    {"memory.range_e_suffix_bind_cbv_gfx", &game_events_range_e_suffix_bind_cbv_gfx_entry,
     &game_events_on_range_e_suffix_bind_cbv_gfx_applied},
    {"memory.range_e_suffix_bind_cbv_cmp", &game_events_range_e_suffix_bind_cbv_cmp_entry,
     &game_events_on_range_e_suffix_bind_cbv_cmp_applied},
    {"memory.range_de_rotate_check", &game_events_range_de_rotate_check_entry,
     &game_events_on_range_de_rotate_check_applied},
    {"memory.sub390_retire_check", &game_events_sub390_retire_check_entry, &game_events_on_sub390_retire_check_applied},
    {"memory.subpage_virtual_alloc_enter", &game_events_subpage_virtual_alloc_enter_entry,
     &game_events_on_subpage_virtual_alloc_enter_applied},
    {"memory.subpage_virtual_alloc_op", &game_events_subpage_virtual_alloc_op_entry,
     &game_events_on_subpage_virtual_alloc_op_applied},
    {"memory.subpage_virtual_find", &game_events_subpage_virtual_find_entry,
     &game_events_on_subpage_virtual_find_applied},
    {"memory.subpage_virtual_free_op", &game_events_subpage_virtual_free_op_entry,
     &game_events_on_subpage_virtual_free_op_applied},
    {"memory.sub390_commit", &game_events_sub390_commit_entry, &game_events_on_sub390_commit_applied},
    {"memory.sub390_boot_publish", &game_events_sub390_boot_publish_entry, &game_events_on_sub390_boot_publish_applied},
    {"memory.entity_batch_update_transform_commit", &entity_batch_update_transform_entry,
     &entity_batch_update_transform_on_applied},
    {"memory.entity_batch_adjust_z_commit", &entity_batch_adjust_z_entry, &entity_batch_adjust_z_on_applied},
    {"memory.entity_batch_copy_dist_commit", &entity_batch_copy_dist_entry, &entity_batch_copy_dist_on_applied},
    {"memory.smallblock_free_check", &smallblock_free_check_entry, &smallblock_on_free_check_applied},
    {"memory.smallblock_alloc_check", &smallblock_alloc_check_entry, &smallblock_on_alloc_check_applied},
    {"memory.range_a_freelist_init", &game_events_range_a_freelist_init_entry,
     &game_events_on_range_a_freelist_init_applied},
    {"memory.range_a_freelist_alloc", &game_events_range_a_freelist_alloc_entry,
     &game_events_on_range_a_freelist_alloc_applied},
    {"memory.range_a_freelist_free", &game_events_range_a_freelist_free_entry,
     &game_events_on_range_a_freelist_free_applied},
    {"memory.slot2_alloc_low", &slot2_demand_alloc_low_entry, nullptr},
    {"memory.slot2_alloc_high", &slot2_demand_alloc_high_entry, nullptr},
    {"memory.slot2_free", &slot2_demand_free_entry, nullptr},
    {"memory.slot2_get_size", &slot2_demand_get_size_entry, nullptr},
    {"memory.slot2_largest_free", &slot2_demand_largest_free_entry, nullptr},
    {"memory.slot2_create_subheap", &slot2_demand_create_subheap_entry, &slot2_demand_on_create_subheap_applied},
    {"memory.slot2_pipeline_cache", &slot2_demand_pipeline_cache_entry, &slot2_demand_on_pipeline_cache_applied},
    {"memory.slot2_texture_tiled", &slot2_demand_texture_tiled_entry, &slot2_demand_on_texture_tiled_applied},
    {"memory.slot2_texture_placed", &slot2_demand_texture_placed_entry, &slot2_demand_on_texture_placed_applied},
    {"memory.slot2_shadow_alias", &slot2_demand_shadow_alias_entry, &slot2_demand_on_shadow_alias_applied},
    {"memory.slot2_shadow_alias_alt", &slot2_demand_shadow_alias_alt_entry, &slot2_demand_on_shadow_alias_alt_applied},
    // graphics, part 1 (their kPatchFunctions rows for the handlers vkx carries)
    {"graphics.explicit_writeback", &game_events_explicit_writeback_entry, &game_events_on_explicit_writeback_applied},
    {"graphics.vehicle_glass_vb_initial", &vehicle_glass_vb_initial_entry, &vehicle_glass_vb_initial_on_applied},
    {"graphics.vehicle_glass_vb_rebuild", &vehicle_glass_vb_rebuild_entry, &vehicle_glass_vb_rebuild_on_applied},
    {"graphics.vehicle_glass_vb_tracked", &vehicle_glass_vb_tracked_entry, &vehicle_glass_vb_tracked_on_applied},
    {"graphics.desc_table_build_gfx", &game_events_desc_table_build_gfx_entry,
     &game_events_on_desc_table_build_gfx_applied},
    {"graphics.desc_table_build_cmp", &game_events_desc_table_build_cmp_entry,
     &game_events_on_desc_table_build_cmp_applied},
    {"graphics.pass_desc_update_raw_srv", &game_events_pass_desc_update_raw_srv_entry,
     &game_events_on_pass_desc_update_raw_srv_applied},
    {"graphics.rt-pool-register-texture", &rt_pool_register_texture_entry, &rt_pool_on_register_texture_applied},
    {"graphics.rt-pool-register-buffer", &rt_pool_register_buffer_entry, &rt_pool_on_register_buffer_applied},
    {"graphics.rt-pool-commit-group", &rt_pool_commit_group_entry, &rt_pool_on_commit_group_applied},
    {"graphics.rt-pool-create-resource", &rt_pool_create_resource_entry, &rt_pool_on_create_resource_applied},
    {"graphics.rt-pool-set-alias-list", &rt_pool_set_alias_list_entry, &rt_pool_on_set_alias_list_applied},
    {"graphics.rt-pool-decommit", &rt_pool_decommit_entry, &rt_pool_on_decommit_applied},
    {"graphics.render-pass-id", &rt_pool_render_pass_id_entry, &rt_pool_on_render_pass_id_applied},
    {"graphics.rt-pool-placed-alias-scope", &rt_pool_placed_alias_scope_entry, &rt_pool_on_placed_alias_scope_applied},
    {"graphics.rt-pool-grow", &rt_pool_grow_entry, &rt_pool_on_grow_applied},
    {"graphics.texture-readback-copy", &texture_readback_copy_entry, &texture_readback_on_copy_applied},
    {"graphics.texture-readback-detile", &texture_readback_detile_entry, &texture_readback_on_detile_applied},
    {"graphics.texture-readback-jpeg", &texture_readback_jpeg_entry, &texture_readback_on_jpeg_applied},
    {"graphics.texture-readback-png", &texture_readback_png_entry, &texture_readback_on_png_applied},
    {"graphics.texture-readback-destroy", &texture_readback_destroy_entry, &texture_readback_on_destroy_applied},
    {"graphics.boot-pipeline-drain", &boot_pipeline_drain_stub_entry, &boot_pipeline_drain_on_applied},
    {"graphics.vehicle-2lyr-slot-ensure-lock", &vehicle_2lyr_slot_ensure_entry, &vehicle_2lyr_slot_ensure_on_applied},
    {"graphics.range_e_publish_gpu_flag", &range_e_publish_gpu_flag_stub_entry, &range_e_publish_gpu_flag_on_applied},
    {"graphics.gpu_sync_alloc_cell", &gpu_sync_alloc_cell_stub_entry, &gpu_sync_alloc_cell_on_applied},
    {"graphics.sr_spatial_filter_tile_list", &sr_spatial_filter_tile_list_entry,
     &sr_spatial_filter_on_tile_list_applied},
    {"graphics.sr_spatial_filter_dispatch_offset", &sr_spatial_filter_dispatch_offset_entry,
     &sr_spatial_filter_on_dispatch_offset_applied},
    {"graphics.sr_fullres_denoiser", &sr_fullres_denoiser_entry, &sr_fullres_denoiser_on_applied},
    {"graphics.texture_place_commit", &texture_place_commit_entry, &texture_place_commit_on_applied},
    {"graphics.texture_create_commit", &texture_create_commit_entry, &texture_create_commit_on_applied},
    {"graphics.texture_release_commit", &texture_release_commit_entry, &texture_release_commit_on_applied},
    // graphics, part 2
    {"graphics.reflex_frame_trace", &player_hooks_reflex_trace_entry, &player_hooks_on_reflex_trace_applied},
    {"graphics.viewport_perspective", &player_hooks_viewport_perspective_entry,
     &player_hooks_on_viewport_perspective_applied},
    {"graphics.dlss_rr_capture", &player_hooks_rr_capture_entry, &player_hooks_on_rr_capture_applied},
    {"graphics.dlss_hudless_capture", &player_hooks_hudless_capture_entry, &player_hooks_on_hudless_capture_applied},
    {"graphics.dlss_session_loading_hudless", &player_hooks_session_loading_hudless_entry,
     &player_hooks_on_session_loading_hudless_applied},
    {"graphics.dlss_rr_pretransp_capture", &player_hooks_rr_pretransp_capture_entry,
     &player_hooks_on_rr_pretransp_capture_applied},
    {"graphics.blocking_fence_wait_spin", &player_hooks_blocking_fence_wait_spin_entry,
     &player_hooks_on_blocking_fence_wait_spin_applied},
    // The timing group (0.17), their host_patches.cpp:216-221.
    {"water.step_gate", &player_hooks_water_step_gate_entry, &player_hooks_on_water_step_gate_applied},
    {"water.wave_step_gate", &player_hooks_water_wave_step_gate_entry, &player_hooks_on_water_wave_step_gate_applied},
    {"water.grid_scroll_delta", &player_hooks_water_grid_scroll_delta_entry,
     &player_hooks_on_water_grid_scroll_delta_applied},
    {"rope.step_follows_time", &player_hooks_rope_step_follows_time_entry, nullptr},
    {"gi_probes.cadence_normalize", &player_hooks_gi_probes_cadence_entry, &player_hooks_on_gi_probes_cadence_applied},
    {"graphics.blocking_fence_wait_sleep1", &player_hooks_blocking_fence_wait_sleep1_entry,
     &player_hooks_on_blocking_fence_wait_sleep1_applied},
    {"dlss-sizing-slot10", [] { return reinterpret_cast<void*>(&dlss_sizing_slot10); }, nullptr},
    {"dlss-fsr-slot15-reuse-history", [] { return reinterpret_cast<void*>(&dlss_fsr_slot15_reuse_history); }, nullptr},
    {"dlss-alloc-rt-pool", [] { return reinterpret_cast<void*>(&dlss_alloc_rt_pool_frames); }, nullptr},
    {"graphics.bink-register-scope", &video_events_register_scope_entry, &video_events_on_register_scope_applied},
    {"graphics.bink-create-scope", &video_events_create_scope_entry, &video_events_on_create_scope_applied},
    {"graphics.bink-create-deferred-scope", &video_events_create_deferred_scope_entry,
     &video_events_on_create_deferred_scope_applied},
    {"graphics.bink-create-streamed-scope", &video_events_create_streamed_scope_entry,
     &video_events_on_create_streamed_scope_applied},
    {"graphics.rt_local_shadows_unpack", &rt_local_shadows_unpack_entry, &rt_local_shadows_on_unpack_applied},
    {"graphics.rt_local_shadows_bind", &rt_local_shadows_bind_entry, &rt_local_shadows_on_bind_applied},
    {"graphics.bvh_streamed_is_packed", &bvh_streamed_is_packed_entry, nullptr},
    {"graphics.ultrawide-aspect-ratio", &ultrawide_aspect_ratio_entry, nullptr},
    {"graphics.ultrawide-ui-safezone", &ultrawide_ui_safezone_entry, &ultrawide_ui_safezone_on_applied},
    {"graphics.ultrawide-ui-safezone-panel", &ultrawide_ui_safezone_panel_entry,
     &ultrawide_ui_safezone_panel_on_applied},
    {"graphics.ultrawide-scaleform-viewport", &ultrawide_scaleform_viewport_entry,
     &ultrawide_scaleform_viewport_on_applied},
    {"graphics.ultrawide-scaleform-scalemode", &ultrawide_scaleform_scalemode_entry,
     &ultrawide_scaleform_scalemode_on_applied},
    {"graphics.ultrawide-bink-ortho", &ultrawide_bink_ortho_entry, &ultrawide_bink_ortho_on_applied},
    {"graphics.ultrawide-startup-splash", &ultrawide_startup_splash_entry, &ultrawide_startup_splash_on_applied},
    {"graphics.preset_overrides", &preset_overrides_stub_address, &preset_overrides_on_applied},
};

const HostFunction* function_named(std::string_view name) {
    for (const HostFunction& f : kFunctions)
        if (name == f.name)
            return &f;
    return nullptr;
}

// ---------------------------------------------------------------- when a rule is placed (their kHostPatchRules)
// Their table, in its order (abi/host_patch_rules.inc, tools/host_patch_rules.py): Host rules are applied by their
// host when the row's condition holds; Feature rules by their feature code, each under its own decision.
struct HostPatchRow {
    const char* name;
    bool feature;
    const char* when; // their condition's name; "" for Feature rows
};
#include "host_patch_rules.inc"
constexpr size_t kHostPatchRowCount = sizeof(kHostPatchRows) / sizeof(kHostPatchRows[0]);
// vkx's own rules (rules/*.toml, after theirs in rules.inc), placed after their Feature rows.
constexpr HostPatchRow kOwnPatchRows[] = {
    {"graphics.rt-pool-grow", true, ""}, // with the RT pool expand rules: grows their synthetic array's count
};

enum class When {
    always,
    checking,
    smallblock,
    demand_slot2,
    range_e,
    budgets,
    reflex,
    viewport,
    dlss_rr,
    dlss_hudless,
    dlss_rr_pretransp,
    // Feature rows, each under the decision of their main's feature code:
    direct_frame_arena, // main.cpp:1520, once the device can use the direct ReBAR frame arena
    gpu_heap,           // main.cpp:1464, always (apply_slot2_heap_patch)
    rt_pool_expand,     // main.cpp:1483 (no DLSS seam) or 1425 (apply_dlss_exe_patches): the RT pool's readers/alloc
    dlss_seam,          // main.cpp:1423, dlss_sr != off (selector, sizing slot 10, FSR slot 15)
    native_display,     // main.cpp:1324, native_display_mode (mode table, buffer budget, TAA2 scale)
    ui_pool,            // the buffer budget alone: native display mode, or a preset on the Series S baseline
    ultrawide,          // main.cpp:1351, ultrawide != off at an ultrawide native display size
    preset_select,      // main.cpp:1398, a preset other than medium
    preset_fields,      // main.cpp:1398, per-field overrides (native display resolution)
    high_fps,           // host_patches.cpp high_fps_on: main.cpp:1300, fps_limit above 30 (the timing group)
};
constexpr std::string_view kDirectFrameArenaRules[] = {
    "memory.range_a_freelist_init",      "memory.range_a_freelist_alloc",      "memory.range_a_freelist_free",
    "memory.range_e_suffix_redirect",    "memory.range_e_suffix_offset",       "memory.range_e_suffix_bind_cbv_gfx",
    "memory.range_e_suffix_bind_cbv_cmp",
};
constexpr std::string_view kDlssSeamRules[] = {"graphics.dlss-selector", "graphics.dlss-sizing-slot10",
                                               "graphics.dlss-fsr-slot15"};
constexpr std::string_view kRtPoolExpandRules[] = {"graphics.dlss-rt-pool-readers", "graphics.dlss-rt-pool-alloc",
                                                   "graphics.rt-pool-grow"};
constexpr std::string_view kNativeDisplayRules[] = {"graphics.native-display-mode-table",
                                                    "graphics.native-display-buffer-budget",
                                                    "graphics.native-taa2-scale"};

template <size_t N>
bool listed(const std::string_view (&list)[N], std::string_view name) {
    for (std::string_view n : list)
        if (n == name)
            return true;
    return false;
}

When when_of(const HostPatchRow& row) {
    const std::string_view w = row.when, n = row.name;
    if (row.feature) {
        if (listed(kDirectFrameArenaRules, n))
            return When::direct_frame_arena;
        if (n == "graphics.gpu_heap")
            return When::gpu_heap;
        if (listed(kRtPoolExpandRules, n))
            return When::rt_pool_expand;
        if (listed(kDlssSeamRules, n))
            return When::dlss_seam;
        if (n == "graphics.native-display-buffer-budget")
            return When::ui_pool;
        if (listed(kNativeDisplayRules, n))
            return When::native_display;
        if (n == "graphics.preset-select")
            return When::preset_select;
        if (n == "graphics.native-display-resolution")
            return When::preset_fields;
        if (n.starts_with("graphics.ultrawide-"))
            return When::ultrawide;
        return When::always; // none left: every Feature row of these groups is named above
    }
    if (w == "checking_only")
        return When::checking;
    if (w == "smallblock_check_on")
        return When::smallblock;
    if (w == "demand_slot2")
        return When::demand_slot2;
    if (w == "range_e")
        return When::range_e;
    if (w == "budgets")
        return When::budgets;
    if (w == "reflex_markers_on")
        return When::reflex;
    if (w == "viewport_perspective_on")
        return When::viewport;
    if (w == "dlss_rr_on")
        return When::dlss_rr;
    if (w == "dlss_hudless_on")
        return When::dlss_hudless;
    if (w == "dlss_rr_pretransp_on")
        return When::dlss_rr_pretransp;
    if (w == "high_fps_on")
        return When::high_fps;
    return When::always;
}

// Their preset feature's inputs from the switches (main.cpp:1366-1396: the preset, and the native display size when
// native display mode is on; the per-setting overrides stay at "preset").
// 0.17: the per-setting overrides ("key=value,..."), as their --gi-quality ... --lod-scale set them. Empty: parsed.
std::string apply_preset_fields(PresetOverrideConfig& c, std::string_view spec) {
    constexpr std::string_view kLevels[] = {"preset", "low", "medium", "high", "ultra"};
    constexpr std::string_view kRtShadows[] = {"preset", "off", "medium", "high", "ultra"};
    constexpr std::string_view kOnOff[] = {"preset", "off", "on"};
    struct Field {
        std::string_view key;
        std::string PresetOverrideConfig::* member;
        std::span<const std::string_view> values;
    };
    const Field fields[] = {
        {"gi_quality", &PresetOverrideConfig::gi_quality, kLevels},
        {"shadow_quality", &PresetOverrideConfig::shadow_quality, kLevels},
        {"rt_shadows", &PresetOverrideConfig::rt_shadows, kRtShadows},
        {"reflection_quality", &PresetOverrideConfig::reflection_quality, kLevels},
        {"hair_quality", &PresetOverrideConfig::hair_quality, kLevels},
        {"tessellation", &PresetOverrideConfig::tessellation, kLevels},
        {"volumetrics_quality", &PresetOverrideConfig::volumetrics_quality, kLevels},
        {"bvh_quality", &PresetOverrideConfig::bvh_quality, kLevels},
        {"texture_quality", &PresetOverrideConfig::texture_quality, kLevels},
        {"terrain_quality", &PresetOverrideConfig::terrain_quality, kLevels},
        {"tree_quality", &PresetOverrideConfig::tree_quality, kLevels},
        {"grass_quality", &PresetOverrideConfig::grass_quality, kLevels},
        {"water_quality", &PresetOverrideConfig::water_quality, kLevels},
        {"particle_quality", &PresetOverrideConfig::particle_quality, kLevels},
        {"population_density", &PresetOverrideConfig::population_density, kLevels},
        {"ped_density", &PresetOverrideConfig::ped_density, kLevels},
        {"vehicle_density", &PresetOverrideConfig::vehicle_density, kLevels},
        {"ai_quality", &PresetOverrideConfig::ai_quality, kLevels},
        {"physics_quality", &PresetOverrideConfig::physics_quality, kLevels},
        {"motion_blur", &PresetOverrideConfig::motion_blur, kOnOff},
        {"sharpen", &PresetOverrideConfig::sharpen, kOnOff},
    };
    while (!spec.empty()) {
        const size_t comma = spec.find(',');
        const std::string_view item = spec.substr(0, comma);
        spec = comma == std::string_view::npos ? std::string_view{} : spec.substr(comma + 1);
        if (item.empty())
            continue;
        const size_t eq = item.find('=');
        if (eq == std::string_view::npos)
            return "preset_fields: \"" + std::string(item) + "\" is not key=value";
        const std::string_view key = item.substr(0, eq), value = item.substr(eq + 1);
        if (key == "lod_scale") {
            uint32_t pct = 0;
            const auto r = std::from_chars(value.data(), value.data() + value.size(), pct);
            if (r.ec != std::errc{} || r.ptr != value.data() + value.size() || (pct != 0 && (pct < 25 || pct > 300)))
                return "preset_fields: lod_scale " + std::string(value) + " is not 0 or 25..300";
            c.lod_scale = pct;
            continue;
        }
        const Field* f = nullptr;
        for (const Field& x : fields)
            if (x.key == key)
                f = &x;
        if (!f)
            return "preset_fields: no setting " + std::string(key);
        if (std::find(f->values.begin(), f->values.end(), value) == f->values.end())
            return "preset_fields: " + std::string(key) + " " + std::string(value) + " is not one of its values";
        c.*(f->member) = std::string(value);
    }
    return "";
}

PresetOverrideConfig preset_config(const VkxHookSwitches& sw) {
    PresetOverrideConfig c;
    c.preset = sw.graphics_preset && sw.graphics_preset[0] ? sw.graphics_preset : "medium";
    if (sw.display_width && sw.display_height) {
        c.display_width = sw.display_width;
        c.display_height = sw.display_height;
    }
    c.fps_limit = sw.fps_limit;
    if (sw.preset_fields)
        (void)apply_preset_fields(c, sw.preset_fields); // checked at bind (-2)
    // DIAGNOSTIC (perf-frametime): GFX_PRESET_FIELDS adds per-field overrides ("key=value,...", after the runner's) for
    // A/B measurements of one family at a time; an unparsable list is ignored from its first bad item.
    if (const char* extra = std::getenv("GFX_PRESET_FIELDS"); extra && extra[0])
        (void)apply_preset_fields(c, extra);
    return c;
}

// Low and Series S select the Series S baseline (preset_overrides_base_key 0xDEADBEEF).
bool series_s_baseline(const VkxHookSwitches& sw) {
    return preset_overrides_base_key(preset_config(sw).preset) == 0xDEADBEEFu;
}

// Their predicates (host_patches.cpp always/checking_only/...) and their main's feature decisions: nullptr when
// wanted, else the switch that turns the rule on.
const char* unwanted_by(When when, const VkxHookSwitches& sw) {
    const bool display = sw.display_width && sw.display_height;
    switch (when) {
    case When::always:
    case When::gpu_heap:
    case When::rt_pool_expand:
        return nullptr;
    case When::checking:
        return sw.checking ? nullptr : "checking";
    case When::smallblock:
        return sw.smallblock_check || sw.checking ? nullptr : "smallblock_check (or checking)";
    case When::demand_slot2:
        return sw.demand_slot2 ? nullptr : "demand_slot2";
    case When::range_e:
        return sw.range_e ? nullptr : "range_e";
    case When::budgets:
        return sw.budgets ? nullptr : "budgets";
    case When::reflex:
        return sw.reflex_markers ? nullptr : "reflex_markers";
    case When::viewport:
        return sw.viewport_perspective ? nullptr : "viewport_perspective";
    case When::dlss_rr:
        return sw.dlss_rr_capture && sw.dlss_sr ? nullptr : "dlss_rr_capture (with dlss_sr)";
    case When::dlss_hudless:
        return sw.dlss_hudless_capture ? nullptr : "dlss_hudless_capture";
    case When::dlss_rr_pretransp:
        return sw.dlss_rr_pretransp_capture && sw.dlss_sr ? nullptr : "dlss_rr_pretransp_capture (with dlss_sr)";
    case When::direct_frame_arena:
        return sw.direct_frame_arena ? nullptr : "direct_frame_arena";
    case When::dlss_seam:
        return sw.dlss_sr ? nullptr : "dlss_sr";
    case When::native_display:
        return display ? nullptr : "display_width/display_height (native display mode)";
    case When::ui_pool:
        return display || series_s_baseline(sw) ? nullptr
                                                : "display_width/display_height (native display mode) or a Series S "
                                                  "baseline preset";
    case When::ultrawide:
        return sw.ultrawide && display && (is_ultrawide_resolution(sw.display_width, sw.display_height) ||
                                            is_native_tall(sw.display_width, sw.display_height))
                   ? nullptr
                   : "ultrawide (at an ultrawide display_width/display_height)";
    case When::preset_select:
        return preset_overrides_base_key(preset_config(sw).preset) != 0xBEEFBABEu ? nullptr
                                                                                   : "graphics_preset (not medium)";
    case When::preset_fields:
        return preset_overrides_needed(preset_config(sw)) ? nullptr : "graphics_preset overrides or display size";
    case When::high_fps:
        return sw.fps_limit > 30 ? nullptr : "fps_limit above 30";
    }
    return nullptr;
}

// The rules that place together or not at all (their apply_host_patches).
constexpr std::string_view kSub390Writers[] = {"memory.sub390_commit", "memory.sub390_boot_publish"};
constexpr std::string_view kDemandSlot2Rules[] = {
    "memory.slot2_demand_alloc",           "memory.slot2_demand_alloc_high",
    "memory.slot2_demand_free",            "memory.slot2_demand_get_size",
    "memory.slot2_demand_largest_free",    "memory.slot2_demand_carve",
    "memory.slot2_pipeline_cache_cpu_only", "memory.slot2_texture_cpu_only_tiled",
    "memory.slot2_texture_cpu_only_placed", "memory.slot2_shadow_alias_cpu_only",
    "memory.slot2_shadow_alias_alt_cpu_only",
};
constexpr std::string_view kRtRegistryRules[] = {
    "graphics.rt-pool-register-texture", "graphics.rt-pool-register-buffer", "graphics.rt-pool-commit-group",
    "graphics.rt-pool-create-resource",  "graphics.rt-pool-set-alias-list",  "graphics.rt-pool-decommit",
    "graphics.render-pass-id",           "graphics.rt-pool-placed-alias-scope",
};
constexpr std::string_view kLiveBudgetRules[] = {"memory.budgets", "memory.budgets_clamp_batch",
                                                 "memory.budgets_subpage_jae", "memory.budgets_clamp_free"};


// ---------------------------------------------------------------- binding (their code_patch.cpp, ported)
struct Section {
    std::string name;
    uint32_t rva = 0;
    const uint8_t* bytes = nullptr;
    size_t len = 0;
};

uint32_t le32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint16_t le16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

bool sections_of(const uint8_t* f, size_t n, std::vector<Section>& out) {
    if (n < 0x40 || f[0] != 'M' || f[1] != 'Z')
        return false;
    const uint32_t nt = le32(f + 0x3c);
    if (uint64_t(nt) + 24 > n || le32(f + nt) != 0x4550)
        return false;
    const uint16_t nsec = le16(f + nt + 6), opt = le16(f + nt + 20);
    const size_t table = nt + 24 + opt;
    if (table + size_t(nsec) * 40 > n)
        return false;
    for (uint16_t i = 0; i < nsec; ++i) {
        const uint8_t* s = f + table + size_t(i) * 40;
        const std::string name(reinterpret_cast<const char*>(s), strnlen(reinterpret_cast<const char*>(s), 8));
        const uint32_t vsize = le32(s + 8), va = le32(s + 12), raw = le32(s + 16), ptr = le32(s + 20);
        const size_t from = std::min<size_t>(ptr, n);
        out.push_back({name, va, f + from, std::min<size_t>(std::min(vsize ? vsize : raw, raw), n - from)});
    }
    return true;
}

// The one place a pattern occurs in a section (anchored on its longest run of fixed bytes), as their find_unique_in.
bool find_unique(const std::vector<Section>& image, const char* section, const int16_t* pat, size_t plen,
                 uint32_t& rva, const uint8_t*& bytes, size_t& left, std::string& why) {
    for (const Section& sec : image) {
        if (sec.name != section)
            continue;
        if (plen == 0 || plen > sec.len) {
            why = "the pattern matches nowhere";
            return false;
        }
        size_t run_start = 0, run_len = 0;
        for (size_t i = 0; i < plen;) {
            if (pat[i] < 0) {
                ++i;
                continue;
            }
            size_t j = i;
            while (j < plen && pat[j] >= 0)
                ++j;
            if (j - i > run_len) {
                run_start = i;
                run_len = j - i;
            }
            i = j;
        }
        const size_t max_pos = sec.len - plen;
        std::vector<size_t> hits;
        auto matches = [&](size_t pos) {
            for (size_t k = 0; k < plen; ++k)
                if (pat[k] >= 0 && sec.bytes[pos + k] != uint8_t(pat[k]))
                    return false;
            return true;
        };
        if (run_len == 0) {
            why = "the pattern fixes no byte";
            return false;
        }
        const uint8_t anchor = uint8_t(pat[run_start]);
        const uint8_t* cur = sec.bytes + run_start;
        const uint8_t* limit = sec.bytes + max_pos + run_start + 1;
        while (cur < limit && hits.size() < 2) {
            const void* found = std::memchr(cur, anchor, size_t(limit - cur));
            if (!found)
                break;
            const size_t pos = size_t(static_cast<const uint8_t*>(found) - sec.bytes) - run_start;
            if (matches(pos))
                hits.push_back(pos);
            cur = static_cast<const uint8_t*>(found) + 1;
        }
        if (hits.size() != 1) {
            why = hits.empty() ? "the pattern matches nowhere" : "the pattern matches more than once";
            return false;
        }
        rva = sec.rva + uint32_t(hits[0]);
        bytes = sec.bytes + hits[0];
        left = sec.len - hits[0];
        return true;
    }
    why = std::string("no section ") + section;
    return false;
}

// What an instruction reaches: a call/jmp/jcc's target or a rip-relative operand's address (their decode_target).
bool decode_target(const uint8_t* b, size_t avail, uint32_t rva, uint32_t& target, std::string& why) {
    size_t i = 0;
    bool p66 = false;
    for (; i < avail && (b[i] == 0x66 || b[i] == 0xf2 || b[i] == 0xf3); ++i)
        p66 |= b[i] == 0x66;
    if (i < avail && (b[i] & 0xf0) == 0x40)
        ++i;
    if (i >= avail) {
        why = "the instruction runs past the section";
        return false;
    }
    auto rel = [&](size_t at, int n) {
        if (at + size_t(n) > avail) {
            why = "the instruction runs past the section";
            return false;
        }
        const int32_t v = n == 1 ? int8_t(b[at]) : int32_t(le32(b + at));
        target = uint32_t(int64_t(rva) + int64_t(at) + n + v);
        return true;
    };
    const uint8_t op = b[i];
    if (op == 0xe8 || op == 0xe9)
        return rel(i + 1, 4);
    if (op == 0xeb || (op & 0xf0) == 0x70)
        return rel(i + 1, 1);
    size_t modrm = 0;
    int imm = 0;
    if (op == 0x0f) {
        if (i + 1 >= avail) {
            why = "the instruction runs past the section";
            return false;
        }
        const uint8_t op2 = b[i + 1];
        if ((op2 & 0xf0) == 0x80)
            return rel(i + 2, 4);
        if (op2 != 0xb6 && op2 != 0xb7 && op2 != 0xbe && op2 != 0xbf && op2 != 0xaf && op2 != 0x10 && op2 != 0x11 &&
            op2 != 0x28 && op2 != 0x29) {
            why = "decode reaches no target through this instruction";
            return false;
        }
        modrm = i + 2;
    } else {
        const bool alu = op < 0x40 && (op & 7) < 4;
        if (alu || op == 0x63 || op == 0x84 || op == 0x85 || op == 0x86 || op == 0x87 || (op >= 0x88 && op <= 0x8b) ||
            op == 0x8d || op == 0xff)
            imm = 0;
        else if (op == 0x80 || op == 0x83 || op == 0xc6 || (op == 0xf6 && i + 1 < avail && ((b[i + 1] >> 3) & 7) < 2))
            imm = 1;
        else if (op == 0x81 || op == 0xc7)
            imm = p66 ? 2 : 4;
        else {
            why = "decode reaches no target through this instruction";
            return false;
        }
        modrm = i + 1;
    }
    if (modrm + 5 + size_t(imm) > avail) {
        why = "the instruction runs past the section";
        return false;
    }
    if ((b[modrm] & 0xc7) != 0x05) {
        why = "the instruction's operand is not rip-relative";
        return false;
    }
    const size_t end = modrm + 5 + size_t(imm);
    target = uint32_t(int64_t(rva) + int64_t(end) + int32_t(le32(b + modrm + 1)));
    return true;
}

bool bind_located(const std::vector<Section>& image, const char* name, uint32_t& rva, std::string& why) {
    for (size_t i = 0; i < kLocatedCount; ++i) {
        const HookLocated& l = kLocated[i];
        if (std::strcmp(l.name, name) != 0)
            continue;
        uint32_t m = 0;
        const uint8_t* b = nullptr;
        size_t left = 0;
        if (!find_unique(image, l.section, l.pattern, l.len, m, b, left, why)) {
            why += std::string(" (located ") + name + ")";
            return false;
        }
        if (!l.decode) {
            rva = m + l.at;
            return true;
        }
        return decode_target(b + l.at, left - l.at, m + l.at, rva, why);
    }
    why = std::string(name) + " is not a located name";
    return false;
}

// ---------------------------------------------------------------- the bound state
struct Bound {
    const HookRule* rule = nullptr;
    bool bound = false, wanted = false;
    std::string why;
    uint32_t match_rva = 0;
    std::vector<VkxHookWrite> writes;
    std::vector<std::vector<uint8_t>> write_bytes; // the jump writes' own bytes (the entry address)
    std::vector<std::pair<std::string, uint32_t>> targets;
    std::vector<std::vector<uint32_t>> stub_rvas; // per write: each stub piece's RVA (located names bound)
    std::vector<const HostFunction*> functions; // per write: the host function its jump goes to, else null
    bool told = false;                          // vkx_hooks_applied ran for it (its writes are in the image)
    bool ported = true;                         // vkx carries its handlers (false: graphics part 2)
};
std::mutex g_mu;
std::vector<Bound> g_bound;
VkxHookSwitches g_switches{};
bool g_memory = false;         // the memory group is in the bind
std::string g_refusal;         // a check across rules that failed at bind: the run must not start
uint32_t g_page_pool_used = 0; // RVA of mem_page_pool_used (memory.budgets), 0: unbound
uint32_t g_arena_size = 0;     // RVA of mem_arena_size (stream.cpu_map_*), 0: unbound
bool g_live_budgets = false;
uint32_t g_rt_pool_bss = 0;            // RVA of the RT pool pointer the expand rules' readers load (0: not placed)
uint64_t g_rt_pool_slot = 0;           // its address in the image, once written
uint64_t g_rt_pool_dlss_frames = 0;    // the DLSS seam's RT pool target (dlss_sr), else 0
uint32_t g_display_count_rva = 0, g_display_buffers_rva = 0; // gfx_display_buffer_count / gfx_display_buffers
std::string g_display_buffers_why;   // every live budget rule written (their live_budget_control_enabled, with the used ptr)
std::string g_page_pool_used_why, g_arena_size_why;
std::vector<std::string> g_group_names;

bool in_groups(const char* group, const char* groups) {
    if (!groups || !groups[0])
        return true;
    const std::string_view list(groups), g(group);
    size_t at = 0;
    while (at <= list.size()) {
        const size_t comma = list.find(',', at);
        const std::string_view one = list.substr(at, comma == std::string_view::npos ? list.npos : comma - at);
        if (one == g)
            return true;
        if (comma == std::string_view::npos)
            break;
        at = comma + 1;
    }
    return false;
}

void bind_rule(const std::vector<Section>& image, Bound& b) {
    const HookRule& r = *b.rule;
    const uint8_t* m = nullptr;
    size_t left = 0;
    if (!find_unique(image, r.section, r.pattern, r.pattern_len, b.match_rva, m, left, b.why))
        return;
    for (uint32_t i = 0; i < r.write_count; ++i) {
        const HookWrite& w = r.writes[i];
        if (w.at + w.expect_len > left) {
            b.why = "a write runs past the section";
            return;
        }
        if (std::memcmp(m + w.at, w.expect, w.expect_len) != 0) {
            b.why = "the site does not hold the stock bytes the rule expects";
            return;
        }
        VkxHookWrite vw{};
        vw.rva = b.match_rva + w.at;
        vw.expect = w.expect;
        vw.expect_len = w.expect_len;
        std::vector<uint32_t> rvas;
        if (w.stub_len) {
            // Code placed near the image, reached by a jmp rel32 at the site; the rest of the site becomes NOPs.
            if (w.expect_len < 5) {
                b.why = "a stub's site covers fewer than the 5 bytes of its jump";
                return;
            }
            uint32_t code_len = 0;
            for (uint32_t k = 0; k < w.stub_len; ++k) {
                const HookStubPiece& piece = w.stub[k];
                uint32_t rva = piece.value;
                if (piece.kind == 2 && !bind_located(image, piece.located, rva, b.why))
                    return;
                rvas.push_back(rva);
                code_len += piece.kind == 0 ? 1 : 8;
            }
            vw.stub_len = code_len;
            std::vector<uint8_t> site(w.expect_len, 0x90); // e9 rel32 filled in by the host once the stub is placed
            site[0] = 0xe9;
            b.write_bytes.push_back(std::move(site));
        } else if (w.jump[0]) {
            const HostFunction* f = function_named(w.jump);
            if (!f) {
                b.why = std::string("vkx has no host function ") + w.jump;
                return;
            }
            const uint64_t entry = reinterpret_cast<uint64_t>(f->entry());
            std::vector<uint8_t> j = {0xff, 0x25, 0, 0, 0, 0}; // jmp [rip+0], then the address
            for (int k = 0; k < 8; ++k)
                j.push_back(uint8_t(entry >> (8 * k)));
            if (j.size() > w.expect_len) {
                b.why = "a jump's site covers fewer than 14 bytes";
                return;
            }
            b.write_bytes.push_back(std::move(j));
            vw.entry = entry;
        } else {
            b.write_bytes.emplace_back(w.bytes, w.bytes + w.bytes_len);
        }
        b.writes.push_back(vw);
        b.stub_rvas.push_back(std::move(rvas));
        b.functions.push_back(w.jump[0] && !w.stub_len ? function_named(w.jump) : nullptr);
    }
    for (size_t i = 0; i < b.writes.size(); ++i) {
        b.writes[i].bytes = b.write_bytes[i].data();
        b.writes[i].bytes_len = uint32_t(b.write_bytes[i].size());
    }
    for (uint32_t i = 0; i < r.target_count; ++i) {
        const HookTarget& t = r.targets[i];
        uint32_t rva = 0;
        if (t.kind == 0)
            rva = b.match_rva + t.at;
        else if (t.kind == 1) {
            if (!decode_target(m + t.at, left - t.at, b.match_rva + t.at, rva, b.why)) {
                b.why += std::string(" (target ") + t.name + ")";
                return;
            }
        } else if (!bind_located(image, t.located, rva, b.why))
            return;
        b.targets.emplace_back(t.name, rva);
    }
    b.bound = true;
}

} // namespace

// host/app/hooks need guest_hook_configure before any stub runs; game events are configured once.
// graphics.gpu_heap (their apply_slot2_heap_patch, feature_patches.cpp:77, with no mod session): demand-backed slot 2
// takes the largest heap the 32-bit extents allow (kSlot2DemandHeapBytes); otherwise the rule's own bytes, the bump
// their graphics_menu asks for (host_config.h:146 `graphics_menu = true`, main.cpp:1458).
uint64_t g_slot2_heap_bytes = 0, g_slot2_heap_stock = 0;
void size_slot2_heap(Bound& b, const VkxHookSwitches& sw) {
    if (b.writes.size() != 1 || b.writes[0].expect_len != 8 || b.write_bytes[0].size() != 8) {
        b.bound = false;
        b.why = "graphics.gpu_heap: expected a single 8-byte write";
        return;
    }
    std::memcpy(&g_slot2_heap_stock, b.writes[0].expect, 8);
    if (sw.demand_slot2) {
        const uint64_t v = host::app::kSlot2DemandHeapBytes;
        std::memcpy(b.write_bytes[0].data(), &v, 8);
    }
    std::memcpy(&g_slot2_heap_bytes, b.write_bytes[0].data(), 8);
}

// The UI memory pool's two sizes (preset_overrides.h interface_plane_ui_pool_bytes): `mov eax, 0x5200000` (with a
// Series S), `mov ecx, 0x4000000`, the pool's name, then the pick and its store into the pool's descriptor. The same
// function asserts the pool's slack a little further on: graphics.native-display-buffer-budget.
constexpr int16_t kUiPoolSizes[] = {0xb8, 0x00, 0x00, 0x20, 0x05, 0xb9, 0x00, 0x00, 0x00, 0x04, 0x48, 0x8d, 0x15, -1,
                                    -1,   -1,   -1,   0x49, 0x89, 0xf8, 0x48, 0x0f, 0x45, 0xc8, 0x48, 0x89, 0x4f, 0x08};
constexpr uint8_t kUiPoolSeriesS[] = {0x00, 0x00, 0x20, 0x05};
constexpr uint8_t kUiPoolSeriesX[] = {0x00, 0x00, 0x00, 0x04};
// How far before the budget assert the sizes may lie and still be the same function's (0x1cf bytes in the title).
constexpr uint32_t kUiPoolReach = 0x400;
std::string g_ui_pool_why; // optional extension only; failure must not unbind the budget assert

// With the interface plane (preset_overrides.h interface_plane_wanted) the UI pool holds its two 3840x2160 buffers
// as well as the display size's targets: both of the pool's sizes become what that takes, written with the budget
// rule, whose slack assert stands in the same function.
// The HUD at the screen edges (VkxHookSwitches::hud_edges): with the interface plane on an ultrawide display, the plane
// takes the canvas size of interface_plane_size.
bool hud_edges_wanted(const VkxHookSwitches& sw) {
    return sw.hud_edges && sw.ultrawide && host::app::is_ultrawide_resolution(sw.display_width, sw.display_height);
}

host::app::InterfacePlaneSize plane_size(const VkxHookSwitches& sw) {
    return host::app::interface_plane_size(sw.display_width, sw.display_height, hud_edges_wanted(sw),
                                           sw.hud_scale_pct);
}

void size_ui_pool(const std::vector<Section>& image, Bound& b, const VkxHookSwitches& sw) {
    const bool display = sw.display_width && sw.display_height;
    const bool plane = display && sw.interface_plane && host::app::interface_plane_wanted(
        sw.display_width, sw.display_height, sw.frame_generation != 0);
    // The Series S baseline (Low, Series S) lays out the Series S display targets, which need the Series S pool
    // (0x5200000); on this machine the title picks the Series X size (0x4000000) and its UI allocator stops at
    // start (int3 at image+0x56a2afd, 0x870000 asked with 0x40000 left). Both sizes take at least the Series S one.
    if (!plane && !series_s_baseline(sw) &&
        !(host::app::is_native_tall(sw.display_width, sw.display_height) &&
          host::app::interface_plane_ui_pool_bytes(sw.display_width, sw.display_height, false) > (64u << 20)))
        return;
    uint32_t rva = 0;
    const uint8_t* m = nullptr;
    size_t left = 0;
    if (!find_unique(image, ".text", kUiPoolSizes, std::size(kUiPoolSizes), rva, m, left, g_ui_pool_why))
        return;
    if (rva >= b.match_rva || b.match_rva - rva > kUiPoolReach) {
        g_ui_pool_why = "the sizes are not within reach before the budget assert";
        return;
    }
    const auto canvas = plane_size(sw);
    const uint32_t bytes = std::max(82u << 20,
        host::app::interface_plane_ui_pool_bytes(sw.display_width, sw.display_height, plane ? canvas.width : 0u,
                                                 plane ? canvas.height : 0u));
    for (const auto& [at, expect] : {std::pair{rva + 1u, kUiPoolSeriesS}, std::pair{rva + 6u, kUiPoolSeriesX}}) {
        VkxHookWrite vw{};
        vw.rva = at;
        vw.expect_len = 4;
        vw.expect = expect;
        b.write_bytes.emplace_back(reinterpret_cast<const uint8_t*>(&bytes),
                                   reinterpret_cast<const uint8_t*>(&bytes) + 4);
        b.writes.push_back(vw);
        b.stub_rvas.emplace_back();
        b.functions.push_back(nullptr);
    }
    for (size_t i = 0; i < b.writes.size(); ++i) {
        b.writes[i].bytes = b.write_bytes[i].data();
        b.writes[i].bytes_len = uint32_t(b.write_bytes[i].size());
    }
}

// The bytes their feature code writes in place of a rule's own (feature_patches.cpp): the native display mode table's
// packed width | height << 32 (apply_native_display_mode_patches), the preset select key
// (apply_preset_override_patches); and the UI pool's sizes with the budget rule (size_ui_pool).
void feature_bytes(const std::vector<Section>& image, Bound& b, const VkxHookSwitches& sw) {
    const std::string_view n = b.rule->name;
    auto put = [&](const void* v, size_t len, const char* what) {
        if (b.writes.size() != 1 || b.writes[0].expect_len != len || b.write_bytes[0].size() != len) {
            b.bound = false;
            b.why = std::string(n) + ": expected a single " + what + " write";
            return;
        }
        std::memcpy(b.write_bytes[0].data(), v, len);
    };
    if (n == "graphics.native-display-mode-table") {
        const uint64_t packed = uint64_t(sw.display_width) | (uint64_t(sw.display_height) << 32);
        put(&packed, 8, "8-byte");
    } else if (n == "graphics.preset-select") {
        const uint32_t key = preset_overrides_base_key(preset_config(sw).preset);
        put(&key, 4, "4-byte");
    } else if (n == "graphics.native-display-buffer-budget") {
        size_ui_pool(image, b, sw);
    }
}

constexpr size_t kHookSwitchesV17 = offsetof(VkxHookSwitches, interface_plane);
constexpr size_t kInterfacePlaneEnd = kHookSwitchesV17 + sizeof(VkxHookSwitches::interface_plane);
// 0.44: hud_edges lies in an 0.43 struct's tail padding, so both fields are read only when hud_scale_pct is covered.
constexpr size_t kHudEdgesEnd = offsetof(VkxHookSwitches, hud_scale_pct) + sizeof(VkxHookSwitches::hud_scale_pct);

// Their host's defaults for a run with graphics (host_config.h and main.cpp; phase4.md lists each source line).
extern "C" void vkx_hooks_default_switches(VkxHookSwitches* out) {
    if (!out || out->struct_size < kHookSwitchesV17)
        return;
    if (out->struct_size >= kInterfacePlaneEnd)
        out->interface_plane = 1;
    if (out->struct_size >= kHudEdgesEnd) {
        out->hud_edges = 0;
        out->hud_scale_pct = 100;
    }
    out->checking = 0;           // host_config.h:133 `bool checking = false`
    out->demand_slot2 = 1;       // host_config.h:158 `bool demand_slot2 = true`, main.cpp:764 (with graphics)
    out->range_e = 1;            // main.cpp:1302 `/*range_e_rebar=*/true`
    out->budgets = 1;            // host_config.h:129 `memory_budgets = "auto"`, main.cpp:1241 (auto with graphics)
    out->smallblock_check = 0;   // host_config.h:177 `bool smallblock_check = false`
    out->direct_frame_arena = 0; // main.cpp:1520: decided by the device after it starts; vkx places at image load
    out->reflex_markers = 1;     // host_config.h:71 `low_latency = "on"`; main.cpp:1245 reflex_on (with graphics)
    // main.cpp:1257 want_perspective_hook = ultrawide != "off" || fov || fov_scale != 100 || dlss_rr || dlss_fg || mod
    // scripts. Their ultrawide default "auto" (host_config.h:88) turns it on; under vkx ultrawide is off (nativ64 has
    // its own HUD/ultrawide handling) and fov 0 (86), fov_scale 100 (87), dlss_rr false (75), dlss_fg "off" (73).
    out->viewport_perspective = 0;
    out->dlss_sr = 0;                    // host_config.h:72 `dlss_sr = "off"`; main.cpp:1109 dlss_seam_requested
    out->dlss_rr_capture = 0;            // main.cpp:1267: dlss_rr (host_config.h:75, false) and dlss_sr
    out->dlss_hudless_capture = 0;       // main.cpp:1271: dlss_fg != off (73) with dlss_hudless, or dlss_nr (78, false)
    out->dlss_rr_pretransp_capture = 0;  // main.cpp:1269: dlss_sr and dlss_rr_pretransp
    out->display_width = 0;              // theirs: native_display_mode = true (host_config.h:145) at the device's
    out->display_height = 0;             // extent (main.cpp:1324); off under vkx
    out->ultrawide = 0;                  // theirs: "auto" (host_config.h:88, main.cpp:1351); off under vkx
    out->fps_limit = 0;                  // host_config.h `fps_limit = 0`: the game's own pacing
    out->frame_generation = 0;
    out->fov_deg = 0;                    // host_config.h:86 `fov = 0`
    out->fov_scale_pct = 100;            // host_config.h:87 `fov_scale = 100`
    out->preset_fields = nullptr;        // every per-setting override at "preset"
    out->graphics_preset = nullptr;      // host_config.h:94 "medium": their preset code writes nothing
}

namespace {
std::string g_switches_error; // why the last bind returned -2
} // namespace

extern "C" const char* vkx_hooks_switches_error(void) {
    return g_switches_error.c_str();
}

extern "C" int32_t vkx_hooks_bind(const void* pe_file, uint64_t size, const char* groups,
                                  const VkxHookSwitches* switches) {
    std::lock_guard lk(g_mu);
    g_bound.clear();
    g_refusal.clear();
    g_ui_pool_why.clear();
    g_page_pool_used = g_arena_size = 0;
    g_slot2_heap_bytes = g_slot2_heap_stock = 0;
    g_page_pool_used_why.clear();
    g_arena_size_why.clear();
    g_switches = VkxHookSwitches{sizeof(VkxHookSwitches)};
    vkx_hooks_default_switches(&g_switches);
    if (switches) {
        const uint32_t n = std::min<uint32_t>(switches->struct_size, sizeof(VkxHookSwitches));
        std::memcpy(&g_switches, switches,
                    n < kInterfacePlaneEnd ? std::min<size_t>(n, kHookSwitchesV17)
                    : n < kHudEdgesEnd     ? kInterfacePlaneEnd
                                           : n);
        g_switches.struct_size = sizeof(VkxHookSwitches);
    }
    const VkxHookSwitches& sw = g_switches;
    g_switches_error.clear();
    if (sw.preset_fields) {
        PresetOverrideConfig probe;
        g_switches_error = apply_preset_fields(probe, sw.preset_fields);
        if (!g_switches_error.empty())
            return -2;
    }
    std::vector<Section> image;
    if (!pe_file || !sections_of(static_cast<const uint8_t*>(pe_file), size, image))
        return -1;
    host::app::guest_hook_configure();
    host::app::game_events_configure({"0", "", sw.checking != 0, false});
    // As their main: RtManager pushes its negotiated skip_sw_bvh_rehydrate state into the game events.
    host::gfx::RtManager::set_skip_sw_bvh_rehydrate_observer(&host::app::game_events_set_skip_sw_bvh_rehydrate);
    g_memory = in_groups("memory", groups);
    if (g_memory)
        host::app::slot2_demand_configure(sw.demand_slot2 != 0);
    // Their order: the Host rows of their table (one session, apply_host_patches), then the Feature rows (their main
    // applies those after it).
    // vkx's own rows last (kOwnPatchRows).
    for (const int pass : {0, 1, 2})
        for (size_t r = 0; r < (pass < 2 ? kHostPatchRowCount : std::size(kOwnPatchRows)); ++r) {
            const HostPatchRow& row = pass < 2 ? kHostPatchRows[r] : kOwnPatchRows[r];
            if (pass < 2 && row.feature != (pass == 1))
                continue;
            const HookRule* rule = nullptr;
            for (size_t i = 0; i < kRuleCount && !rule; ++i)
                if (std::strcmp(kRules[i].name, row.name) == 0)
                    rule = &kRules[i];
            if (!rule || !in_groups(rule->group, groups))
                continue;
            Bound b;
            b.rule = rule;
            const When when = when_of(row);
            const char* off = unwanted_by(when, sw);
            b.wanted = off == nullptr;
            if (b.wanted)
                bind_rule(image, b);
            else
                b.why = std::string("off: needs ") + off;
            if (when == When::gpu_heap && b.bound)
                size_slot2_heap(b, sw);
            if (b.bound)
                feature_bytes(image, b, sw);
            g_bound.push_back(std::move(b));
        }
    // Their native display mode's size check (apply_native_display_mode_patches): even, within the 64 MiB display block.
    if (sw.display_width || sw.display_height) {
        const uint32_t w = sw.display_width, h = sw.display_height;
        if (!host::app::is_native_tall(w, h) && (w < 320u || h < 200u || w > 5120u || h > 2160u || (w & 1u) ||
            (h & 1u) || uint64_t(w) * uint64_t(h) > 3840ull * 2160ull))
            g_refusal = "native display size " + std::to_string(w) + "x" + std::to_string(h) +
                        " out of the supported range (even dimensions, at most 3840x2160 pixels, e.g. 5120x1440)";
    }
    // The RT pool expand (their apply_rt_pool_expand_patch / apply_dlss_exe_patches): the pointer slot its three
    // readers load (derive_rt_pool_bss_rva), and with the DLSS seam its target, which may be none (then not placed).
    g_rt_pool_bss = 0;
    g_rt_pool_dlss_frames = 0;
    if (sw.dlss_sr) {
        const uint32_t ow = sw.display_width && sw.display_height ? sw.display_width : 3840u; // main.cpp:1424
        const uint32_t oh = sw.display_width && sw.display_height ? sw.display_height : 2160u;
        g_rt_pool_dlss_frames = host::app::dlss_seam_query_rt_pool_target_frames(ow, oh);
    }
    for (Bound& b : g_bound) {
        if (!listed(kRtPoolExpandRules, b.rule->name) || !b.wanted)
            continue;
        if (sw.dlss_sr && !g_rt_pool_dlss_frames) {
            b.wanted = false;
            b.why = "off: the DLSS seam's RT pool target is the stock one";
            continue;
        }
        if (std::string_view(b.rule->name) != "graphics.dlss-rt-pool-readers" || !b.bound)
            continue;
        uint32_t agreed = 0;
        for (size_t k = 0; k < b.writes.size(); ++k) {
            const VkxHookWrite& w = b.writes[k];
            if (b.writes.size() != 3 || w.expect_len != 7 || w.expect[0] != 0x4c || w.expect[1] != 0x8d ||
                w.expect[2] != 0x1d) {
                g_refusal = "graphics.dlss-rt-pool-readers: expected 3 lea r11, [rip+disp32] writes";
                break;
            }
            int32_t disp = 0;
            std::memcpy(&disp, w.expect + 3, 4);
            const uint32_t rva = uint32_t(int64_t(w.rva) + 7 + disp);
            if (k && rva != agreed) {
                g_refusal = "graphics.dlss-rt-pool-readers: the readers disagree on the RT pool slot";
                break;
            }
            agreed = rva;
        }
        g_rt_pool_bss = agreed;
    }
    // DLSS FG/NR HUD-less capture: the display buffer count and buffers (their apply_host_patches,
    // host_patches.cpp:966).
    g_display_count_rva = g_display_buffers_rva = 0;
    g_display_buffers_why.clear();
    if (sw.dlss_hudless_capture) {
        std::vector<mods::ImageSection> secs;
        for (const Section& x : image)
            secs.push_back({x.name, x.rva, x.bytes, x.len});
        uint64_t count = 0, bufs = 0;
        if (host::app::player_hooks_bind_display_buffer_count_from_sections(secs, 0, count, bufs,
                                                                            g_display_buffers_why)) {
            g_display_count_rva = uint32_t(count);
            g_display_buffers_rva = uint32_t(bufs);
        }
    }
    // Their apply_host_patches, before anything is written: the checks across rules.
    size_t sub390 = 0, slot2 = 0, slot2_wanted = 0;
    bool pool0_alloc = false, pool0_free = false, pool0_users = false;
    for (const Bound& b : g_bound) {
        const std::string_view n = b.rule->name;
        if (listed(kDemandSlot2Rules, n) && b.wanted)
            ++slot2_wanted;
        if (!b.wanted || !b.bound)
            continue;
        sub390 += listed(kSub390Writers, n);
        slot2 += listed(kDemandSlot2Rules, n);
        pool0_alloc |= n == "memory.pool0_alloc";
        pool0_free |= n == "memory.pool0_free";
        pool0_users |= n == "memory.angular_lookup_pool0" || n == "memory.entity_material_dword_pool0";
    }
    if (g_memory) {
        // The stock full-range CLWB is skipped only when every sub390 writer bound.
        if (sub390 != std::size(kSub390Writers))
            for (Bound& b : g_bound)
                if (std::string_view(b.rule->name) == "memory.sub390_skip_full_clwb" && b.wanted) {
                    b.wanted = false;
                    b.why = "off: only " + std::to_string(sub390) + " of 2 sub390 writers bound";
                }
        // Pool 0's alloc and free redirect together; the pool-0 readers need both.
        if (pool0_alloc != pool0_free || (pool0_users && (!pool0_alloc || !pool0_free)))
            g_refusal = std::string("memory.pool0_alloc and memory.pool0_free must bind together (pool0_alloc=") +
                        (pool0_alloc ? "bound" : "unbound") + " pool0_free=" + (pool0_free ? "bound" : "unbound") +
                        " pool0 readers=" + (pool0_users ? "bound" : "unbound") + ")";
        // The demand-backed heap leaves every chunk no hook committed PROT_NONE: all of them, or no run.
        else if (slot2_wanted && slot2 != std::size(kDemandSlot2Rules))
            g_refusal = "demand_slot2: only " + std::to_string(slot2) + " of " +
                        std::to_string(std::size(kDemandSlot2Rules)) + " memory.slot2_demand_* rules bind on this image";
        if (sw.budgets && !bind_located(image, "mem_page_pool_used", g_page_pool_used, g_page_pool_used_why))
            g_page_pool_used = 0;
    }
    if (in_groups("stream", groups) && !bind_located(image, "mem_arena_size", g_arena_size, g_arena_size_why))
        g_arena_size = 0;
    return int32_t(g_bound.size());
}

extern "C" int32_t vkx_hooks_finish(uint64_t image_base, char* why, uint64_t why_len) {
    std::lock_guard lk(g_mu);
    auto refuse = [&](const std::string& e) {
        if (why && why_len) {
            const size_t n = std::min<size_t>(e.size(), why_len - 1);
            std::memcpy(why, e.data(), n);
            why[n] = 0;
        }
        return -1;
    };
    if (!g_refusal.empty())
        return refuse(g_refusal);
    size_t live = 0, slot2 = 0, slot2_wanted = 0;
    bool pool0_alloc = false, pool0_free = false;
    for (const Bound& b : g_bound) {
        const std::string_view n = b.rule->name;
        slot2_wanted += listed(kDemandSlot2Rules, n) && b.wanted;
        if (!b.told)
            continue;
        live += listed(kLiveBudgetRules, n);
        slot2 += listed(kDemandSlot2Rules, n);
        pool0_alloc |= n == "memory.pool0_alloc";
        pool0_free |= n == "memory.pool0_free";
    }
    // A pair or set bound but not all written (the host refused one rule's writes) must not run half-patched.
    if (pool0_alloc != pool0_free)
        return refuse("memory.pool0_alloc and memory.pool0_free were not both written");
    if (slot2_wanted && slot2 != std::size(kDemandSlot2Rules))
        return refuse("demand_slot2: only " + std::to_string(slot2) + " of " +
                      std::to_string(std::size(kDemandSlot2Rules)) + " memory.slot2_demand_* rules were written");
    if (g_memory && g_switches.budgets) {
        g_live_budgets = live == std::size(kLiveBudgetRules);
        host::gfx::memory::game_budgets_set_used_ptr(
            g_page_pool_used ? reinterpret_cast<const uint64_t*>(image_base + g_page_pool_used) : nullptr);
    }
    // Some of the RT-pool registry hooks bound but not all (another build): said to the registry (their
    // apply_host_patches, host_patches.cpp:984).
    size_t rt_written = 0;
    std::vector<const char*> rt_missing;
    for (const Bound& b : g_bound)
        if (listed(kRtRegistryRules, b.rule->name) && b.wanted) {
            if (b.told)
                ++rt_written;
            else
                rt_missing.push_back(b.rule->name);
        }
    if (rt_written && !rt_missing.empty())
        for (const char* n : rt_missing)
            host::gfx::rt_registry().note_hook_bind_failed(n);
    // Graphics (their main.cpp:1243-1292 and the feature functions), for what was placed.
    auto placed = [&](std::string_view n) {
        for (const Bound& b : g_bound)
            if (n == b.rule->name)
                return b.told;
        return false;
    };
    const VkxHookSwitches& sw = g_switches;
    host::app::dlss_seam_set_camera_reader(&host::app::player_hooks_read_current_guest_viewport_camera);
    host::app::dlss_seam_set_session_loading_detector(&host::app::player_hooks_is_session_loading_postfx_context);
    host::gfx::adaptive_res_set_loading_probe(&host::app::player_hooks_session_loading_screen);
    host::gfx::memory::memory_fit_set_loading_probe(&host::app::player_hooks_session_loading_screen);
    if (sw.dlss_sr || sw.dlss_rr_capture || sw.dlss_hudless_capture)
        host::app::player_hooks_set_game_base(image_base);
    if (placed("graphics.dlss-rr-capture")) {
        host::app::player_hooks_configure_rr(image_base, host::app::parse_dlss_rr_denoiser_mode("auto"));
        host::app::dlss_seam_set_on_create_callback(&host::app::player_hooks_apply_rr_denoiser_tuning);
        host::app::rt_pool_set_pass3f_observer(&host::app::player_hooks_apply_rr_denoiser_tuning);
    }
    if (placed("graphics.viewport-perspective")) {
        host::app::PlayerCameraConfig c{};
        c.ultrawide_aspect = sw.ultrawide != 0;
        c.fov_override_deg = static_cast<float>(sw.fov_deg);
        c.fov_scale = static_cast<float>(sw.fov_scale_pct ? sw.fov_scale_pct : 100) * 0.01f;
        host::app::player_hooks_configure_camera(c);
    }
    // Their main.cpp:1245-1254: with Reflex on, the limit paces frames through the Reflex markers; frame generation
    // paces itself.
    if (placed("graphics.reflex-frame-trace") && sw.fps_limit > 0) {
        const uint64_t us = sw.frame_generation ? 0u : (1'000'000ull + sw.fps_limit - 1ull) / sw.fps_limit;
        host::app::player_hooks_set_reflex_interval_us(static_cast<uint32_t>(std::min<uint64_t>(us, UINT32_MAX)));
    }
    // The host applies a rule's writes all or none. A pattern match alone says nothing about placement.
    if (host::app::is_native_tall(sw.display_width, sw.display_height)) {
        if (!placed("graphics.native-display-resolution") || !placed("graphics.ultrawide-aspect-ratio"))
            return refuse("3:2 or 16:10 display needs resolution and aspect hooks");
        if (host::app::interface_plane_ui_pool_bytes(sw.display_width, sw.display_height, false) > (64u << 20)) {
            bool budget = false;
            for (const Bound& b : g_bound)
                if (std::string_view(b.rule->name) == "graphics.native-display-buffer-budget")
                    budget = b.told && b.writes.size() == b.rule->write_count + 2;
            if (!budget) return refuse("3:2 or 16:10 display needs the larger checked display pool");
        }
    }
    bool plane = false;
    if (sw.interface_plane && placed("graphics.native-display-resolution") &&
        host::app::interface_plane_wanted(sw.display_width, sw.display_height, sw.frame_generation != 0)) {
        for (const Bound& b : g_bound)
            if (std::string_view(b.rule->name) == "graphics.native-display-buffer-budget")
                plane = b.told && b.writes.size() == b.rule->write_count + 2;
        if (!plane)
            host::app::runlog_line(true, "vkx: interface plane off: UI pool: %s",
                                   g_ui_pool_why.empty() ? "budget writes not placed" : g_ui_pool_why.c_str());
    }
    const auto canvas = plane_size(sw);
    const bool edges = plane && hud_edges_wanted(sw);
    if (edges)
        host::app::runlog_line(true, "vkx: HUD at the screen edges: interface plane %ux%u (HUD %u%%), UI pool %u MiB",
                               canvas.width, canvas.height, sw.hud_scale_pct ? sw.hud_scale_pct : 100u,
                               std::max(82u << 20, host::app::interface_plane_ui_pool_bytes(
                                                       sw.display_width, sw.display_height, canvas.width,
                                                       canvas.height)) >> 20);
    else if (sw.hud_edges)
        host::app::runlog_line(true, "vkx: HUD at the screen edges not applied (%s): HUD in the centred 16:9 area",
                               !hud_edges_wanted(sw) ? "needs an ultrawide display" : "needs the interface plane");
    if (placed("graphics.ultrawide-aspect-ratio"))
        host::app::ultrawide_layout_configure(sw.display_width, sw.display_height, plane, edges,
                                              plane ? canvas.width : host::app::kInterfacePlaneWidth,
                                              plane ? canvas.height : host::app::kInterfacePlaneHeight);
    if (placed("graphics.preset-select") || placed("graphics.native-display-resolution")) {
        auto cfg = preset_config(sw);
        cfg.interface_plane = plane;
        if (plane) {
            cfg.plane_width = canvas.width;
            cfg.plane_height = canvas.height;
        }
        host::app::preset_overrides_configure(cfg);
    }
    if (placed("graphics.dlss-hudless-capture")) {
        if (!g_display_count_rva)
            return refuse("graphics.dlss-hudless-capture: gfx_display_buffer_count unbound: " + g_display_buffers_why);
        host::app::player_hooks_set_display_buffer_count_addr(image_base + g_display_count_rva);
        const uint64_t bound_bufs = host::app::player_hooks_bound_display_buffers_addr();
        if (bound_bufs && bound_bufs != image_base + g_display_buffers_rva)
            return refuse("graphics.dlss-hudless-capture: gfx_display_buffers address mismatch between display_composite"
                          " and grcDevice_CreateWindowAndDevice");
    }
    // The RT pool's pointer slot; its target follows at vkx_start (vkx_hooks_wire_sink), when the size is known,
    // or is the DLSS seam's now.
    g_rt_pool_slot = placed("graphics.dlss-rt-pool-readers") && g_rt_pool_bss ? image_base + g_rt_pool_bss : 0;
    if (g_rt_pool_slot)
        host::app::dlss_seam_configure_rt_pool_target(reinterpret_cast<uint64_t**>(image_base + g_rt_pool_bss),
                                                      g_rt_pool_dlss_frames ? g_rt_pool_dlss_frames
                                                                            : host::app::dlss_rt_pool_frames_for_render(
                                                                                  1280u, 720u));
    host::app::game_events_bind_cpu_map_arena_size(
        g_arena_size ? reinterpret_cast<const uint64_t*>(image_base + g_arena_size) : nullptr);
    return 0;
}

extern "C" int32_t vkx_hooks_site(uint32_t i, VkxHookSite* out) {
    std::lock_guard lk(g_mu);
    if (!out || out->struct_size < sizeof(VkxHookSite) || i >= g_bound.size())
        return -1;
    const Bound& b = g_bound[i];
    out->name = b.rule->name;
    out->group = b.rule->group;
    out->bound = b.bound ? 1 : 0;
    out->wanted = b.wanted ? 1 : 0;
    out->why = b.why.c_str();
    out->match_rva = b.match_rva;
    out->stated_rva = b.rule->stated_rva;
    out->write_count = uint32_t(b.writes.size());
    out->writes = b.writes.data();
    out->target_count = uint32_t(b.targets.size());
    out->ported = b.ported ? 1 : 0;
    return 0;
}

extern "C" int32_t vkx_hooks_applied(uint32_t i, uint64_t image_base, uint64_t preferred_base, char* why,
                                     uint64_t why_len) {
    std::lock_guard lk(g_mu);
    if (i >= g_bound.size() || !g_bound[i].bound)
        return -1;
    Bound& b = g_bound[i];
    b.told = true;
    // Each jump whose host function wants its site, in write order (their engine: the covered run is the jump, then
    // each write of the rule that begins where the run ends).
    int32_t told = 2;
    for (size_t k = 0; k < b.writes.size(); ++k) {
        const VkxHookWrite& jump = b.writes[k];
        const HostFunction* f = b.functions[k];
        if (!jump.entry || !f || !f->on_applied)
            continue;
        uint64_t end = jump.rva + jump.bytes_len;
        for (bool grew = true; grew;) {
            grew = false;
            for (const VkxHookWrite& o : b.writes)
                if (o.rva == end) {
                    end += o.expect_len;
                    grew = true;
                }
        }
        PatchSite site{b.rule->name, image_base, preferred_base, image_base + jump.rva, image_base + end, {}};
        for (const auto& [name, rva] : b.targets)
            site.targets.push_back({name, image_base + rva});
        std::string err;
        if (!f->on_applied(site, err)) {
            if (why && why_len) {
                const size_t n = std::min<size_t>(err.size(), why_len - 1);
                std::memcpy(why, err.data(), n);
                why[n] = 0;
            }
            return 0;
        }
        told = 1;
    }
    return told;
}

// The code of write k of rule i (a stub) for an image at image_base: its bytes with every abs64 filled in. Returns its
// length (also when out is too small, writing nothing), or -1.
extern "C" int64_t vkx_hooks_stub_code(uint32_t i, uint32_t k, uint64_t image_base, uint8_t* out, uint64_t cap) {
    std::lock_guard lk(g_mu);
    if (i >= g_bound.size() || !g_bound[i].bound || k >= g_bound[i].writes.size())
        return -1;
    const Bound& b = g_bound[i];
    const VkxHookWrite& vw = b.writes[k];
    if (!vw.stub_len)
        return -1;
    if (cap < vw.stub_len)
        return vw.stub_len;
    // Write k of the bound rule is write k of its rule: bind_rule pushes them in order and stops at the first refusal.
    const HookWrite& w = b.rule->writes[k];
    const uint64_t resume = image_base + vw.rva + vw.expect_len;
    size_t at = 0;
    for (uint32_t p = 0; p < w.stub_len; ++p) {
        const HookStubPiece& piece = w.stub[p];
        if (piece.kind == 0) {
            out[at++] = uint8_t(piece.value);
            continue;
        }
        const uint64_t v = piece.kind == 3 ? resume : image_base + b.stub_rvas[k][p];
        std::memcpy(out + at, &v, 8);
        at += 8;
    }
    return int64_t(at);
}

// The events' sink: the GPU memory side and the texture registry, as their main wires them (app/src/main.cpp,
// "GameEventSink sink"), outside checking mode and without the direct frame-arena suffix.
extern "C" int32_t vkx_hooks_wire_sink(void) {
    host::gfx::VkDeviceContext* dev = host::gfx::started() ? host::gfx::active_device() : nullptr;
    if (!dev)
        return -1;
    // DLSS RR's pre-transparency colour (and the reactive mask made from it) follows the capture rule's switch: the
    // device reads the flag per frame, and nothing renders before this runs.
    dev->set_dlss_rr_pretransp(g_switches.dlss_rr_pretransp_capture != 0 && g_switches.dlss_sr != 0);
    using host::gfx::memory::GpuMemory;
    GameEventSink sink;
    sink.ctx = &dev->gpu_memory();
    sink.publish_placed = [](void* ctx, const GameEventSpan* spans, size_t count,
                             host::gfx::memory::EventTrackPolicy policy, const char* family, uint64_t caller_pc,
                             uint64_t seq) noexcept {
        static_cast<GpuMemory*>(ctx)->publish_event_spans(spans, count, host::gfx::memory::EventSource::PlacedChunks,
                                                          policy, caller_pc, seq, family);
    };
    sink.publish_virtual = [](void* ctx, const GameEventSpan* spans, size_t count, const char* family,
                              uint64_t caller_pc, uint64_t seq) noexcept {
        static_cast<GpuMemory*>(ctx)->note_virtual_placed_spans(spans, count, caller_pc, seq, family);
    };
    sink.publish_writeback = [](void* ctx, uint64_t cpu_va, uint64_t bytes, uint64_t caller_pc,
                                uint64_t seq) noexcept {
        static_cast<GpuMemory*>(ctx)->publish_event_bytes(cpu_va, bytes,
                                                          host::gfx::memory::EventSource::ExplicitWriteback,
                                                          host::gfx::memory::EventTrackPolicy::KeepTracked, caller_pc,
                                                          seq);
    };
    sink.publish_writeback_needs_seq = false;
    sink.commit_frame_arena_spans = [](void* ctx, const host::gfx::memory::FrameArenaSpan* spans, size_t count,
                                       uint64_t caller_pc) noexcept {
        static_cast<GpuMemory*>(ctx)->commit_frame_arena_spans_lockfree(spans, count, caller_pc);
    };
    sink.retire_subpages = [](void* ctx, uint64_t cpu_va, uint64_t bytes, uint64_t seq) noexcept {
        static_cast<GpuMemory*>(ctx)->retire_event_range_lockfree(cpu_va, bytes, seq);
    };
    sink.pool_free = [](void* ctx, uint64_t cpu_va, uint64_t bytes) noexcept {
        auto* gm = static_cast<GpuMemory*>(ctx);
        gm->arena_chunk_freed(cpu_va, bytes);
        gm->note_pool_pages_freed(cpu_va, bytes);
    };
    sink.place_arena_chunk = [](void* ctx, uint64_t cpu_va, uint64_t bytes) noexcept {
        static_cast<GpuMemory*>(ctx)->arena_chunk_placed(cpu_va, bytes);
    };
    sink.pool0_alloc = [](void* ctx, uint64_t size, uint64_t align) noexcept -> void* {
        return static_cast<GpuMemory*>(ctx)->host_heap_alloc(size, align);
    };
    sink.pool0_free = [](void* ctx, void* ptr) noexcept -> bool {
        return static_cast<GpuMemory*>(ctx)->host_heap_free(ptr);
    };
    sink.host_heap_contains = [](void* ctx, const void* ptr) noexcept -> bool {
        return static_cast<GpuMemory*>(ctx)->host_heap_contains(ptr);
    };
    sink.observe_mip_residency_tex = [](void*, uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                                        uint32_t layout_index, uint64_t old_gpu_va, uint64_t res_gpu_va,
                                        uint64_t res_bytes, uint8_t from_rank, uint8_t to_rank, uint8_t completed_rank,
                                        uint8_t cap_rank) noexcept {
        host::gfx::textures::TextureRegistry::instance().on_mip_residency(texture_ptr, handle_ptr, slot_index,
                                                                          layout_index, old_gpu_va, res_gpu_va,
                                                                          res_bytes, from_rank, to_rank,
                                                                          completed_rank, cap_rank);
    };
    sink.observe_range_e_layout = [](void* ctx, uint64_t suffix_va, const host::gfx::memory::Tier3SuffixRing* rings,
                                     size_t ring_count) noexcept {
        static_cast<GpuMemory*>(ctx)->carve_ae_tier3_suffix(suffix_va, rings, ring_count);
    };
    VkxHookSwitches sw;
    bool memory = false, live = false;
    {
        std::lock_guard lk(g_mu);
        sw = g_switches;
        memory = g_memory;
        live = g_live_budgets;
    }
    GpuMemory& gm = dev->gpu_memory();
    if (sw.direct_frame_arena && gm.can_use_direct_frame_arena()) {
        sink.allocate_direct_frame_arena_suffix = [](void* ctx, uint64_t range_e_base, uint64_t p2_offset_in_range_e,
                                                     uint64_t* out_wb_va, uint64_t* out_suffix_size) noexcept -> bool {
            uint64_t wb_va = 0, suffix_size = 0;
            if (!static_cast<GpuMemory*>(ctx)->allocate_direct_frame_arena_suffix(range_e_base, p2_offset_in_range_e,
                                                                                 wb_va, suffix_size))
                return false;
            if (out_wb_va)
                *out_wb_va = wb_va;
            if (out_suffix_size)
                *out_suffix_size = suffix_size;
            return true;
        };
    }
    if (sw.checking) {
        sink.observe_sub390_layout = [](void* ctx, uint64_t sub390_va, uint64_t sub390_size,
                                        const host::gfx::memory::Sub390PrimaryPoolDesc* pools,
                                        size_t pool_count) noexcept {
            static_cast<GpuMemory*>(ctx)->register_sub390_check_layout(sub390_va, sub390_size, pools, pool_count);
        };
        sink.observe_frame_arena_check_ring = [](void* ctx, host::gfx::memory::FrameArenaCheckRingId id, uint64_t base,
                                                 uint64_t stride, uint32_t count) noexcept {
            static_cast<GpuMemory*>(ctx)->register_frame_arena_check_ring(id, base, stride, count);
        };
        sink.observe_frame_arena_ring_rotate = [](void* ctx, host::gfx::memory::FrameArenaCheckRingId id,
                                                  uint32_t incoming_slot, uint64_t caller_pc) noexcept {
            static_cast<GpuMemory*>(ctx)->check_frame_arena_ring_rotate(id, incoming_slot, caller_pc);
        };
        sink.note_persistent_desc_free = [](void*, uint64_t cpu_handle) noexcept {
            if (auto* d = host::gfx::active_device())
                d->bindless_note_persistent_slot_freed(cpu_handle);
        };
    }
    // Demand-backed slot 2 (their main.cpp:1603): set before the game creates the heap (its first guest code).
    if (memory && host::app::slot2_demand_requested()) {
        host::app::Slot2DemandBacking b;
        b.ctx = &gm;
        b.heap = [](void* ctx, uint64_t* base, uint64_t* bytes) {
            return ctx && static_cast<GpuMemory*>(ctx)->demand_resource_heap(*base, *bytes);
        };
        b.commit = [](void* ctx, uint64_t va, uint64_t bytes) {
            return static_cast<GpuMemory*>(ctx)->commit_demand_span(va, bytes);
        };
        b.release = [](void* ctx, uint64_t va) { static_cast<GpuMemory*>(ctx)->release_demand_span(va); };
        b.commit_cpu_only = [](void* ctx, uint64_t va, uint64_t bytes, bool suballocated) {
            return static_cast<GpuMemory*>(ctx)->commit_demand_cpu_only_span(va, bytes, suballocated);
        };
        b.release_cpu_only = [](void* ctx, uint64_t va) {
            static_cast<GpuMemory*>(ctx)->release_demand_cpu_only_span(va);
        };
        b.publish_cpu_only_sub = [](void* ctx, uint64_t va, uint64_t bytes) {
            return static_cast<GpuMemory*>(ctx)->publish_demand_cpu_only_subrange(va, bytes);
        };
        b.invalidate_cpu_only_sub = [](void* ctx, uint64_t va, uint64_t bytes) {
            static_cast<GpuMemory*>(ctx)->invalidate_demand_cpu_only_subrange(va, bytes);
        };
        b.bvh_subheap_cpu_only = host::gfx::native_rt_enabled();
        if (gm.slot2_checking().enabled())
            b.on_free = [](void* ctx, uint64_t va, uint64_t bytes, uint64_t caller_pc) {
                static_cast<GpuMemory*>(ctx)->check_slot2_free(va, bytes, caller_pc);
            };
        const bool use_wpool = gm.can_place_wpool_bytes(host::app::kSlot2DemandHeapBytes);
        gm.set_demand_resource_heap(true, /*prefer_wpool=*/use_wpool);
        host::app::slot2_demand_set_backing(b);
    }
    game_events_set_sink(sink);
    // The RT pool's size without the DLSS seam (their main.cpp:1483-1490): by the present size (their native display
    // size, else window_size), at least 896 MiB when the slot 2 heap grew; the game reads it at boot.
    uint64_t rt_slot = 0, heap = 0, heap_stock = 0, dlss_frames = 0;
    {
        std::lock_guard lk(g_mu);
        rt_slot = g_rt_pool_slot;
        heap = g_slot2_heap_bytes;
        heap_stock = g_slot2_heap_stock;
        dlss_frames = g_rt_pool_dlss_frames;
    }
    if (rt_slot && !dlss_frames) {
        VkExtent2D e = dev->target_extent();
        if (sw.display_width && sw.display_height)
            e = {sw.display_width, sw.display_height};
        uint64_t frames = host::app::dlss_rt_pool_frames_for_render(e.width, e.height);
        if (heap > heap_stock && frames < 0x3800ull)
            frames = 0x3800ull;
        host::app::dlss_seam_configure_rt_pool_target(reinterpret_cast<uint64_t**>(rt_slot), frames);
    }
    // The game's budgets at the card's (their main.cpp:1767, memory_budgets "auto" with graphics); the live controller
    // only when every live budget rule was written and mem_page_pool_used bound (their live_budget_control_enabled).
    if (memory && sw.budgets) {
        const uint32_t dev_heap = gm.card().device_heap_index();
        const uint64_t total_vram =
            dev_heap < gm.card().properties().memoryHeapCount ? gm.card().properties().memoryHeaps[dev_heap].size : 0;
        const uint64_t boot_budget = gm.card().device_heap().budget;
        const bool enable_live = live && host::gfx::memory::game_budgets_has_used_ptr();
        const uint64_t title_budget = host::mem::stats().title_budget_bytes;
        const auto cb = enable_live ? host::gfx::memory::boot_budgets_for_card(total_vram, boot_budget, title_budget)
                                    : host::gfx::memory::static_budgets_for_card(boot_budget, 0, title_budget);
        host::gfx::memory::set_game_budgets(cb.budgets);
        if (!enable_live)
            gm.set_sized_for_budget(boot_budget);
        gm.configure_live_budgets(cb.budgets.page_pool, enable_live);
    }
    return 0;
}

// For tests/hooks_test.cpp only (not in vkx.h): the binder's two primitives on bytes the test makes.
extern "C" int32_t vkx_hooks_test_find(const uint8_t* bytes, size_t len, const int16_t* pat, size_t plen,
                                       uint32_t* rva) {
    std::vector<Section> image{{".text", 0x1000, bytes, len}};
    const uint8_t* m = nullptr;
    size_t left = 0;
    std::string why;
    return find_unique(image, ".text", pat, plen, *rva, m, left, why) ? 1 : 0;
}
extern "C" int32_t vkx_hooks_test_decode(const uint8_t* b, size_t avail, uint32_t rva, uint32_t* target) {
    std::string why;
    return decode_target(b, avail, rva, *target, why) ? 1 : 0;
}
// The host function each jump of the given groups goes to exists and has an entry.
extern "C" int32_t vkx_hooks_test_functions(const char* groups) {
    int32_t missing = 0;
    for (size_t i = 0; i < kRuleCount; ++i) {
        if (!in_groups(kRules[i].group, groups))
            continue;
        for (uint32_t k = 0; k < kRules[i].write_count; ++k) {
            const char* j = kRules[i].writes[k].jump;
            const HostFunction* f = j[0] ? function_named(j) : nullptr;
            // An entry always; a site callback where their table has one (the slot 2 entries and the model
            // ceiling need none).
            if (j[0] && (!f || !f->entry()))
                ++missing;
        }
    }
    return missing;
}

// Tests: 1 when rules.inc holds a rule of this name (the ported handler tests' stand-in for their rule reader).
extern "C" int vkx_hooks_test_rule_known(const char* name) {
    for (size_t i = 0; i < kRuleCount; ++i)
        if (name && std::strcmp(kRules[i].name, name) == 0)
            return 1;
    return 0;
}

// Tests: what vkx_hooks_wire_sink set up for the memory group: the game's page-pool budget (0 before), whether slot 2
// was asked to be demand-backed, and whether the live budget controller is on.
extern "C" void vkx_hooks_test_memory_wiring(uint64_t* page_pool, int32_t* slot2_requested, int32_t* live) {
    *page_pool = host::gfx::memory::game_budgets().page_pool;
    *slot2_requested = host::app::slot2_demand_requested() ? 1 : 0;
    std::lock_guard lk(g_mu);
    *live = g_live_budgets && host::gfx::memory::game_budgets_has_used_ptr() ? 1 : 0;
}

// ---------------------------------------------------------------- shim/app/mods/core/code_patch.h
// Their binder's calls the handlers make themselves (player_hooks), on vkx's port of it.
namespace mods {

bool find_unique(const std::vector<ImageSection>& image, const std::string& section, const std::vector<int>& pattern,
                 ImageMatch& out, std::string* err) {
    std::vector<Section> secs;
    for (const ImageSection& s : image)
        secs.push_back({s.name, s.rva, s.bytes, s.len});
    std::vector<int16_t> pat(pattern.begin(), pattern.end());
    std::string why;
    if (!::find_unique(secs, section.c_str(), pat.data(), pat.size(), out.rva, out.bytes, out.left, why)) {
        if (err)
            *err = why;
        return false;
    }
    return true;
}

bool decode_target(const uint8_t* insn, size_t avail, uint32_t rva, uint32_t& target, std::string* err) {
    std::string why;
    if (!::decode_target(insn, avail, rva, target, why)) {
        if (err)
            *err = why;
        return false;
    }
    return true;
}

} // namespace mods

// ---------------------------------------------------------------- the package DLLs' imports vkx wraps
// Their main installs wrappers over two package DLLs' exports as it loads them (main.cpp:1148-1160): Bink's always
// (install_video_events), the FidelityFX loader's with the DLSS seam (install_dlss_ffx_hooks). nativ64 binds the
// title's imports itself, one at a time; for each it offers the export here and binds what comes back.
//
// XboxBvhBuilder.dll is served whole by the host, as their main does (main.cpp:1105, install_bvh_builder_imports):
// the title's builder imports go to bvh_announce's native Vulkan builds, never to the DLL. The DLL's own builder
// records list slot 148, which stops loudly.
namespace {
std::atomic<bool> g_bink_wrapped{false}, g_ffx_wrapped{false}, g_import_dlss{false};
std::atomic<uint32_t> g_bvh_offered{0}, g_bvh_bound{0};
bool same_module(const char* a, const char* b) {
    return a && strcasecmp(a, b) == 0;
}
const host::ImportRegistry& bvh_builder_registry() {
    static const host::ImportRegistry* reg = [] {
        auto* r = new host::ImportRegistry;
        host::app::install_bvh_builder_imports(*r);
        return r;
    }();
    return *reg;
}
} // namespace

extern "C" void* vkx_hooks_bvh_builder_export(const char* name) {
    return name ? bvh_builder_registry().lookup("xboxbvhbuilder.dll", name) : nullptr;
}

extern "C" uint64_t vkx_hooks_wrap_import(const char* module, const char* name, uint64_t real,
                                         const VkxHookSwitches* switches) {
    void* wrap = nullptr;
    // The loader binds imports before the rules are placed: the switches come with each import.
    const bool dlss = switches && switches->struct_size >= kHookSwitchesV17 && switches->dlss_sr;
    g_import_dlss = dlss;
    if (same_module(module, "Bink2Scarlett.dll")) {
        wrap = host::app::video_events_wrap_import(name, reinterpret_cast<void*>(real));
        if (wrap)
            g_bink_wrapped = true;
    } else if (same_module(module, "XboxBvhBuilder.dll") || same_module(module, "XboxBvhBuilder")) {
        g_bvh_offered.fetch_add(1);
        wrap = vkx_hooks_bvh_builder_export(name);
        if (wrap)
            g_bvh_bound.fetch_add(1);
    } else if (same_module(module, "amd_fidelityfx_loader_xbox.dll")) {
        if (dlss) {
            wrap = host::app::dlss_ffx_wrap_import(name, reinterpret_cast<void*>(real));
            if (wrap)
                g_ffx_wrapped = true;
        }
    }
    return reinterpret_cast<uint64_t>(wrap);
}

extern "C" int32_t vkx_hooks_imports_check(char* why, uint64_t why_len) {
    std::string e;
    if (g_bink_wrapped && !host::app::video_events_wrapped_complete())
        e = "Bink2Scarlett.dll: the title does not import every export the video hooks need";
    if (e.empty() && g_import_dlss && !host::app::dlss_ffx_wrapped_complete())
        e = "amd_fidelityfx_loader_xbox.dll missing required FFX exports";
    if (e.empty() && g_bvh_bound.load() != g_bvh_offered.load())
        e = "XboxBvhBuilder.dll: the title imports a builder export the host does not serve (its own builder would "
            "run)";
    if (e.empty())
        return g_bink_wrapped ? 1 : 0;
    if (why && why_len) {
        const size_t n = std::min<size_t>(e.size(), why_len - 1);
        std::memcpy(why, e.data(), n);
        why[n] = 0;
    }
    return -1;
}
