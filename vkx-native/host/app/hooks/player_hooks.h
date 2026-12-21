#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mods {
struct ImageSection;
} // namespace mods

namespace host::gfx {
struct CameraMatricesSnapshot;
struct DlssHudlessHdrParams;
class Image;
} // namespace host::gfx

namespace host::app {

struct PatchSite;

// Runtime target addresses decoded from the loaded game executable for DLSS-FG HUD-less capture (pass 0xb2).
// Bound via graphics.dlss-hudless-capture's [[target]] decode= chain and grcDevice_CreateWindowAndDevice; never
// hardcoded.
struct HudlessCaptureTargets {
    uint64_t display_buffers = 0;         // void* const* gfx_display_buffers (0x14a9439a8)
    uint64_t current_display_buf_idx = 0; // uint32_t current display buffer index (0x14a9437b0)
    uint64_t display_buffer_count = 0;    // uint32_t gfx_display_buffer_count (0x14a94390c)
    uint64_t rt_pools_initialized = 0;    // uint8_t == 1 when RT pools active (0x14801335c)
    uint64_t hdr_output_idx = 0;          // uint32_t active display output index (0x14a94392c)
    uint64_t hdr_adapter_idx = 0;         // uint32_t active display adapter index (0x14a943928)
    uint64_t hdr_display_table_slot = 0;  // uint8_t display table slot 0/1 (0x1475ddbf0)
    uint64_t hdr_display_table_base = 0;  // display table struct base (0x1475ddbe8)
    uint64_t hdr_intermediate_rt = 0;     // grcRenderTarget* linear R11G11B10_FLOAT (0x147665c98)
    // Analytic HDR ACES+PQ display-mapping globals (decoded via display_composite -> sub_14011fdf0):
    uint64_t hdr_peak_nits = 0;         // uint32_t peak luminance nits (0x149162c68)
    uint64_t hdr_knee_rolloff = 0;      // float[2] shoulder knee_ratio + rolloff (0x149162c40)
    uint64_t hdr_black_pt = 0;          // float black point offset (0x149162c7c)
    uint64_t hdr_paper_white_scale = 0; // float paper white scale (0x149162cc0, b26+0x8c)
    // float paper-white fraction (0x149162c74, grcHdr_GetPaperWhiteFraction, b26+0x94). Shader 25526
    // (PS_BlitHDRACES_8811c139) reads b26+0x94 (v76 -> v120), NOT b26+0x90 (0x149162c8c gfx_hdr_contrast).
    // When *hdr_contrast < 0.0f (dirty after HDR calibration change), the game's getter at
    // hdr_paper_white_fraction_fn (0x1401201b0) calls grcHdr_UpdateDerivedLuminance (0x1456a6ea0) before returning.
    uint64_t hdr_contrast = 0;
    uint64_t hdr_paper_white_fraction_fn =
        0;                           // float (__attribute__((ms_abi)) *)() grcHdr_GetPaperWhiteFraction (0x1401201b0)
    uint64_t hdr_xyz_to_rec2020 = 0; // float[9] CIE XYZ -> Rec.2020 matrix (0x147b95a0c)

    bool complete() const noexcept {
        return display_buffers != 0 && current_display_buf_idx != 0 && display_buffer_count != 0 &&
               rt_pools_initialized != 0 && hdr_output_idx != 0 && hdr_adapter_idx != 0 &&
               hdr_display_table_slot != 0 && hdr_display_table_base != 0;
    }
    bool hdr_aces_complete() const noexcept {
        return hdr_intermediate_rt != 0 && hdr_peak_nits != 0 && hdr_knee_rolloff != 0 && hdr_black_pt != 0 &&
               hdr_paper_white_scale != 0 && hdr_contrast != 0 && hdr_xyz_to_rec2020 != 0;
    }
};

enum class HudlessResolveStatus : uint8_t {
    Ok = 0,
    OkHdrIntermediate,
    UnboundTargets,
    HdrIntermediateActive,
    HdrStateInvalid,
    OutOfBounds,
    NullTarget,
};

// Runtime configuration for the grcViewport::Perspective (0x1451d15d0) hook:
//   - ultrawide_aspect: when true, overrides hardcoded 16:9 aspect ratios to match ultrawide display viewports
//   (21:9/32:9).
//   - fov_override_deg: 0 = keep game FOV; 30..120 = override base vertical FOV (preserving ADS zoom ratio below 45
//   deg).
//   - fov_scale: multiplier on game vertical FOV (1.0 = unchanged; applied when fov_override_deg == 0).
struct PlayerCameraConfig {
    bool ultrawide_aspect = true;
    float fov_override_deg = 0.0f;
    float fov_scale = 1.0f;
};

// Console RT denoiser tuning policy when DLSS 4 Ray Reconstruction (--dlss-rr) is active:
//   - Stock:  leave console RTGI + specular RT denoiser globals untouched (for A/B comparison).
//   - Auto:   dial back console temporal accumulation and spatial blur so DLSS-RR denoises crisp RT signals.
//   - Bypass: push console RT temporal/spatial denoisers to their safe minimums (1 frame, 0.0 spatial width).
enum class DlssRrDenoiserMode : uint8_t {
    Stock = 0,
    Auto = 1,
    Bypass = 2,
};

DlssRrDenoiserMode parse_dlss_rr_denoiser_mode(const std::string& mode) noexcept;

void player_hooks_configure_camera(const PlayerCameraConfig& cfg) noexcept;
void player_hooks_set_reflex_interval_us(uint32_t min_interval_us) noexcept;
void player_hooks_configure_rr(uint64_t game_base, DlssRrDenoiserMode denoiser_mode) noexcept;
void player_hooks_apply_rr_denoiser_tuning() noexcept;
// Testable pure helper applying console RT denoiser tuning to a game image base (using verified .data RVAs).
void player_hooks_apply_rr_denoiser_tuning_at(uint8_t* game_base, DlssRrDenoiserMode mode) noexcept;

// Patch function table entries registered in view.cpp (kPatchFunctions).
void* player_hooks_reflex_trace_entry() noexcept;
bool player_hooks_on_reflex_trace_applied(const PatchSite& p, std::string& err);

void* player_hooks_viewport_perspective_entry() noexcept;
bool player_hooks_on_viewport_perspective_applied(const PatchSite& p, std::string& err);

void* player_hooks_rr_capture_entry() noexcept;
bool player_hooks_on_rr_capture_applied(const PatchSite& p, std::string& err);

void* player_hooks_hudless_capture_entry() noexcept;
bool player_hooks_on_hudless_capture_applied(const PatchSite& p, std::string& err);

void* player_hooks_session_loading_hudless_entry() noexcept;
bool player_hooks_on_session_loading_hudless_applied(const PatchSite& p, std::string& err);

void* player_hooks_rr_pretransp_capture_entry() noexcept;
bool player_hooks_on_rr_pretransp_capture_applied(const PatchSite& p, std::string& err);

void* player_hooks_blocking_fence_wait_spin_entry() noexcept;
bool player_hooks_on_blocking_fence_wait_spin_applied(const PatchSite& p, std::string& err);

void* player_hooks_blocking_fence_wait_sleep1_entry() noexcept;
bool player_hooks_on_blocking_fence_wait_sleep1_applied(const PatchSite& p, std::string& err);

void* player_hooks_water_step_gate_entry() noexcept;
bool player_hooks_on_water_step_gate_applied(const PatchSite& p, std::string& err);
void* player_hooks_water_wave_step_gate_entry() noexcept;
bool player_hooks_on_water_wave_step_gate_applied(const PatchSite& p, std::string& err);
void* player_hooks_water_grid_scroll_delta_entry() noexcept;
bool player_hooks_on_water_grid_scroll_delta_applied(const PatchSite& p, std::string& err);
void player_hooks_water_step_gate_reset() noexcept;
// Pure C++ 30 Hz ring-locked + origin-aware gates for CWaterSim_DispatchAdaptiveSubsteps (grid) and pass +0x29
// (surface waves). Return true when the engine's 30 Hz grcFixedStepState ring advanced OR the current slot's world
// origin snapped on a non-tick frame (or reset/pending), false to skip redundant PDE.
bool player_hooks_water_should_run_grid_pde(const void* sim, bool force_run, uint32_t grid_flags,
                                            uint64_t grid_origin_xy = 0) noexcept;
bool player_hooks_water_should_run_wave_pde(const void* sim, bool force_run, uint32_t wave_cursor,
                                            uint64_t wave_origin_xy = 0) noexcept;
// Pure C++ per-buffer incremental cell scroll delta for CWaterSim_DispatchGridScroll (0x14005a760). Returns packed
// (uint64_t(uint32_t(dy)) << 32) | uint32_t(dx) so single-buffered textures scroll once per actual origin move.
uint64_t player_hooks_water_compute_grid_scroll_delta(const void* sim, const void* state_buffer, bool first_update,
                                                      float origin_x, float origin_y, float cell_size_x,
                                                      float cell_size_y) noexcept;

// MS-ABI replacement for ropeUpdateList_SetStepTimes (0x14476cc10): writes clamp(game_delta, 1e-4f, 1/30 s) to
// list+0x10 (fixed_step_seconds), raw game_delta to list+0x14, and 0 to list+0x18 (worker_cursor).
void* player_hooks_rope_step_follows_time_entry() noexcept;
void __attribute__((ms_abi)) player_hooks_rope_set_step_times(void* list, float game_delta) noexcept;

// Contiguous 5-dword world-space GI probe scheduler budget block in .data (verified at 0x146b4dd80 for primary
// probes and 0x146b4de0c for irradiance-cache probes; loaded in gfxGi_LoadOcclusionAndVolumeVisualSettings).
struct GiProbeBudgetBlock {
    uint32_t max_gather;     // +0x00 stock 256 (RootArg_constant_3 in CS_*_Schedule)
    uint32_t max_shade;      // +0x04 stock 256 (RootArg_constant_3 in CS_*_Schedule)
    uint32_t min_gather_age; // +0x08 stock 64  (b3+0x128 primary / b3+0xc8 IC)
    uint32_t min_shade_age;  // +0x0c stock 64  (b3+0x12c primary / b3+0x2c IC)
    uint32_t age_step_max;   // +0x10 stock 4   (b3+0x124 primary / b3+0x120 IC)
};
static_assert(sizeof(GiProbeBudgetBlock) == 20, "GiProbeBudgetBlock must match guest 5-dword layout");

// World-space GI probe cadence normalizer (gi-probes-cadence-follows-time, CRenderer_UpdateLightingFrameState+0x36):
// normalizes per-frame probe gather/shade budgets and staleness thresholds to unscaled frame time (>= 36 Hz real-world
// convergence, 100% stock parity at <= 36 fps, newly-allocated probes and resets bypass the cap natively in GPU
// shaders).
void* player_hooks_gi_probes_cadence_entry() noexcept;
bool player_hooks_on_gi_probes_cadence_applied(const PatchSite& p, std::string& err);
void player_hooks_gi_probes_cadence_reset() noexcept;
void player_hooks_gi_probes_normalize_step(float dt_sec, bool frame_active, GiProbeBudgetBlock* primary,
                                           GiProbeBudgetBlock* ic) noexcept;

// Set the loaded guest image base for hooks that read .data globals (DLSS-RR G-buffer/pre-transp & FG HUD-less).
void player_hooks_set_game_base(uint64_t game_base) noexcept;

// Pure C++ perspective adjustment & post-rebuild matrix latch helpers (unit-tested directly and invoked from the asm
// wrapper around grcViewport::Perspective 0x1451d15d0).
bool player_hooks_adjust_perspective_pre(const float* vp, float& io_fov_deg, float& io_aspect, float near_clip,
                                         float far_clip, uint64_t caller_retaddr = 0) noexcept;
void player_hooks_latch_perspective_post(const float* vp) noexcept;
// Convenience wrapper for legacy unit tests (pre-call adjustment without caller_retaddr).
void player_hooks_adjust_perspective(const float* vp, float& io_fov_deg, float& io_aspect, float near_clip,
                                     float far_clip) noexcept;
// Test helper: bind g_gameViewport address and CViewport_RebuildPerspective return PC (0 clears binding).
void player_hooks_set_viewport_targets_for_test(uint64_t game_viewport_ptr, uint64_t rebuild_return_pc) noexcept;
// Test helper: inject a camera-matrices sink overriding host::gfx::active_device()->update_camera_matrices()
// (nullptr restores the default active_device() path).
using PlayerCameraMatricesSink = void (*)(const float world_to_view[16], const float view_to_clip[16], float fov_y_deg,
                                          float aspect, float near_clip, float far_clip);
void player_hooks_set_camera_matrices_sink_for_test(PlayerCameraMatricesSink sink) noexcept;
// Read camera matrices directly from a guest grcViewport (validating projection_mode == 1 and finite fields).
bool player_hooks_read_grc_viewport_camera(const void* vp, host::gfx::CameraMatricesSnapshot& out) noexcept;
// Read camera matrices from the calling guest render thread's TLS->current_viewport ([*(gs:[0x58]) + 0x12b8]).
// Safe on non-guest host threads (returns false when GuestThread::current() is null).
bool player_hooks_read_current_guest_viewport_camera(host::gfx::CameraMatricesSnapshot& out) noexcept;
// Test helpers: configure targets for host_player_viewport_perspective /
// host_player_rr_pretransp_capture_stub.
void player_hooks_set_viewport_rebuild_fn_for_test(uint64_t rebuild_fn) noexcept;
void player_hooks_set_pretransp_stub_targets_for_test(uint64_t has_coronas_fn, uint64_t skip_coronas_addr,
                                                      uint64_t resume_addr) noexcept;

// Pure C++ Reflex frame-trace dispatcher (unit-tested directly and invoked from the asm trampoline).
void player_hooks_on_frame_trace_mark(uint64_t game_frame_id, uint32_t phase) noexcept;

struct RrCaptureRvas {
    uint64_t gbuf0_albedo = 0;       // g_CDeferredGBufferFillColorTargets[0] (0x9188b40)
    uint64_t gbuf1_normal_rough = 0; // g_CDeferredGBufferFillColorTargets[1] (0x9188b48)
    uint64_t gbuf2_specular = 0;     // g_CDeferredGBufferFillColorTargets[2] (0x9188b50)
    uint64_t depth = 0;              // gfx_depth_copy_source_rt (0x7665bc0)
    uint64_t sr_enabled_a = 0;       // gfx_sr_enabled (0x876e10c)
    uint64_t sr_enabled_b = 0;       // gfx_sr_pass_enabled (0x876e1c0)
    uint64_t sr_opaque_hit_dist = 0; // gfx_sr_opaque_hit_distance_rt[0] (0x876e2d0)
};

struct RrCaptureD3dResources {
    void* gbuf0_albedo = nullptr;
    void* gbuf1_normal_rough = nullptr;
    void* gbuf2_specular = nullptr;
    void* depth = nullptr;
    void* specular_hit_dist = nullptr;
};

RrCaptureRvas player_hooks_rr_capture_rvas() noexcept;
bool player_hooks_resolve_rr_capture_d3d_resources(uint64_t game_base, RrCaptureD3dResources& out) noexcept;

// Pure C++ DLSS-RR pass-0x4b G-buffer + specular hit-distance capture dispatcher.
// `tls_current_vp` is *(const void**)(rageTls + 0x12b8) bound by CRenderPhaseDeferredLighting_LightsToGBuffer_Draw
// (0x1415b4b3a) to that rendered frame's reverse-Z lights_viewport copy (phase+0x780).
void player_hooks_on_rr_capture(void* gfx_ctx, const void* tls_current_vp = nullptr) noexcept;

// Pure C++ DLSS-FG pass-0xb2 pre-HUD display-buffer capture dispatcher (DLSSG.HUDLess).
// `tls_current_dl_cmd` is *(uint64_t*)(tls + 0x10e8) (rageTls::current_dl_command, active dlCommand* while inside a
// draw-list command, null-tested by grcDevice_UseHdrIntermediate; defaults to 1u = fail-closed if HDR output is active
// and caller did not supply guest TLS).
void player_hooks_on_hudless_capture(void* gfx_ctx, uint64_t tls_current_dl_cmd = 1u) noexcept;

// Pure C++ DLSS-FG HUD-less capture gate/fallback for CRenderer_DrawSessionLoading (0x144fd1b20, mode 5 ->
// PostFX_Draw(-1) at 0x144fd1ef7, which bypasses CHud_Draw 0x1432b5990). Returns true iff a valid HUD-less capture was
// recorded; failures are diagnosed loudly (never silent no-op).
bool player_hooks_on_session_loading_postfx_hudless_capture(void* gfx_ctx, uint32_t session_mode,
                                                            uint64_t tls_current_dl_cmd = 0u) noexcept;

// Returns true when the calling guest render thread is executing PostFX_Draw(-1) from CRenderer_DrawSessionLoading
// (mode == 5 and TLS->current_dl_command == 0; normal gameplay CRenderPhasePostFX_Draw & CHud_ExecuteDrawList run
// inside a draw-list command with current_dl_command != 0).
bool player_hooks_is_session_loading_postfx_context() noexcept;
// The session loading screen is up (g_CLoadingScreens_SessionMode == 5), from any thread; false before the game's base
// is known (player_hooks_set_game_base). Adaptive resolution's freeze (gfx/adaptive_res.h).
bool player_hooks_session_loading_screen() noexcept;
bool player_hooks_is_session_loading_postfx_tls(uint64_t tls_current_dl_cmd, uint32_t session_mode) noexcept;


// Pure C++ DLSS-RR pass-0x58 pre-transparency HDR scene color capture dispatcher (DLSSD.ColorBeforeTransparency).
void player_hooks_on_rr_pretransp_capture(void* gfx_ctx) noexcept;

// Decode and bind Wave 16 HUD-less and pre-transparency target addresses from loaded sections or mapped image memory.
bool player_hooks_bind_hudless_from_sections(const std::vector<mods::ImageSection>& sections, uint32_t composite_rva,
                                             uint64_t runtime_base, HudlessCaptureTargets& out,
                                             std::string& err) noexcept;
bool player_hooks_bind_hudless_from_composite(uint64_t image_base, uint64_t composite_fn, HudlessCaptureTargets& out,
                                              std::string& err) noexcept;
bool player_hooks_bind_display_buffer_count_from_sections(const std::vector<mods::ImageSection>& sections,
                                                          uint64_t runtime_base, uint64_t& out_count_addr,
                                                          uint64_t& out_buffers_addr, std::string& err) noexcept;
bool player_hooks_bind_pretransp_from_sections(const std::vector<mods::ImageSection>& sections, uint32_t bind_rt_rva,
                                               uint64_t runtime_base, uint64_t& out_hdr_scene_color,
                                               std::string& err) noexcept;
bool player_hooks_bind_pretransp_from_bind_rt(uint64_t image_base, uint64_t bind_rt_fn, uint64_t& out_hdr_scene_color,
                                              std::string& err) noexcept;

// Set/inspect bound Wave 16 target addresses (used by patch binding and unit tests).
void player_hooks_set_hudless_targets(const HudlessCaptureTargets& targets) noexcept;
void player_hooks_set_display_buffer_count_addr(uint64_t addr) noexcept;
uint64_t player_hooks_bound_display_buffers_addr() noexcept;
void player_hooks_set_rr_pretransp_target(uint64_t hdr_scene_color_addr) noexcept;
void player_hooks_set_cmd_ctx_begin_fn(uint64_t fn_addr) noexcept;
// Testable helper: returns *(gfx_ctx + 0x127c8), lazily invoking gfxCommandContext_Begin(gfx_ctx + 0x12780) when
// null and bound (subrender drawlists open their command list lazily on first draw/marker).
void* player_hooks_ensure_open_cmd_list(void* gfx_ctx) noexcept;
// Resolves a guest grcRenderTarget* to its backing host::gfx::Image* (nullptr if null/unmapped).
host::gfx::Image* player_hooks_resolve_grc_rt_ptr_image(void* rt) noexcept;

// Pure C++ resolution helper for HUD-less capture (resolves SDR display buffer or HDR intermediate + ACES+PQ params
// when hdr_aces_complete() && out_hdr_params != nullptr, failing closed otherwise).
HudlessResolveStatus
player_hooks_resolve_hudless_rt(const HudlessCaptureTargets& targets, uint64_t tls_current_dl_cmd, void*& out_rt,
                                uint32_t* out_idx = nullptr, uint32_t* out_count = nullptr,
                                host::gfx::DlssHudlessHdrParams* out_hdr_params = nullptr) noexcept;

} // namespace host::app
