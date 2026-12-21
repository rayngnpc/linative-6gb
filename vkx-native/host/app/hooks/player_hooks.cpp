#include "player_hooks.h"

#include "diag/diag.h"
#include "diag/game_phases.h"
#include "dlss_seam.h"
#include "gfx/d3d12_xs.h"
#include "gfx/fence_wait.h"
#include "gfx/frame_pacing.h"
#include "gfx/vk_backend.h"
#include "guest_hook.h"
#include "loader/import_registry.h"
#include "loader/pe_image.h"
#include "mod_runtime.h"
#include "mods/core/code_patch.h"
#include "runlog.h"
#include "threads/guest_thread.h"
#include "patch_site.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>

namespace host::gfx::xs_detail {
void diag_maybe_inject_stall(); // DIAGNOSTIC (perf-frametime), d3d12_xs.cpp
}
namespace host::app {
namespace {

std::atomic<bool> g_ultrawide_aspect{true};
std::atomic<float> g_fov_override_deg{0.0f};
std::atomic<float> g_fov_scale{1.0f};
std::atomic<uint32_t> g_reflex_interval_us{0};
std::atomic<uint64_t> g_fence_wait_spin_site{0};
std::atomic<uint64_t> g_fence_wait_sleep1_site{0};
std::atomic<uint64_t> g_rr_game_base{0};
std::atomic<uint8_t> g_rr_denoiser_mode{static_cast<uint8_t>(DlssRrDenoiserMode::Stock)};
std::atomic<bool> g_rr_logged_denoiser_tune{false};

// Bound runtime addresses for Wave 16 HUD-less and pre-transparency hooks (decoded from the loaded image; never
// hardcoded RVAs).
std::atomic<uint64_t> g_hudless_display_buffers{0};
std::atomic<uint64_t> g_hudless_current_idx{0};
std::atomic<uint64_t> g_hudless_display_buf_count{0};
std::atomic<uint64_t> g_hudless_rt_pools_init{0};
std::atomic<uint64_t> g_hudless_hdr_output_idx{0};
std::atomic<uint64_t> g_hudless_hdr_adapter_idx{0};
std::atomic<uint64_t> g_hudless_hdr_table_slot{0};
std::atomic<uint64_t> g_hudless_hdr_table_base{0};
std::atomic<uint64_t> g_hudless_hdr_intermediate_rt{0};
std::atomic<uint64_t> g_hudless_hdr_peak_nits{0};
std::atomic<uint64_t> g_hudless_hdr_knee_rolloff{0};
std::atomic<uint64_t> g_hudless_hdr_black_pt{0};
std::atomic<uint64_t> g_hudless_hdr_paper_white_scale{0};
std::atomic<uint64_t> g_hudless_hdr_contrast{0};
std::atomic<uint64_t> g_hudless_hdr_pw_fraction_fn{0};
std::atomic<uint64_t> g_hudless_hdr_xyz_to_rec2020{0};
std::atomic<uint64_t> g_hdr_scene_color_addr{0};
std::atomic<uint64_t> g_cmd_ctx_begin_fn{0};
// Bound runtime targets for graphics.viewport-perspective (decoded via located symbols; never hardcoded RVAs):
//   - g_game_viewport_ptr: address of CViewport* g_gameViewport (0x14a94d9f0; embedded grcViewport at +0x10).
//   - g_viewport_rebuild_return_pc: return PC inside CViewport_RebuildPerspective (0x145b6d96e).
//   - g_viewport_rebuild_perspective_fn: entry of grcViewport_RebuildPerspective (0x144fa2370).
std::atomic<uint64_t> g_game_viewport_ptr{0};
std::atomic<uint64_t> g_viewport_rebuild_return_pc{0};
std::atomic<uint64_t> g_viewport_rebuild_perspective_fn{0};
std::atomic<PlayerCameraMatricesSink> g_camera_matrices_sink_for_test{nullptr};

std::atomic<bool> g_hudless_resolve_failed_logged{false};
std::atomic<bool> g_hudless_session_loading_failed_logged{false};
std::atomic<bool> g_hudless_session_loading_live_logged{false};
std::atomic<bool> g_pretransp_resolve_failed_logged{false};

// Optional test overrides for offline CPU selftesting of HUD-less capture (CHud_Draw and session-loading PostFX_Draw).
struct HudlessTestHooks {
    bool (*is_fg_active)() = nullptr;
    host::gfx::Image* (*resolve_rt_image)(void* rt) = nullptr;
    bool (*record_hudless)(void* cmd_list, host::gfx::Image* img, const host::gfx::DlssHudlessHdrParams* hdr) = nullptr;
    void (*note_drop)(const char* hook, const char* reason) = nullptr;
};
HudlessTestHooks g_hudless_test_hooks{};

// Verified .data RVA for g_CLoadingScreens_SessionMode (0x147453ed0; read at CRenderer_DrawSessionLoading 0x144fd1b2e).
// Mode 5 is the sole session-loading state that calls PostFX_Draw(-1) at 0x144fd1ef7 (bypassing CHud_Draw).
constexpr uint64_t kRvaSessionLoadingMode = 0x7453ed0ull;

// Verified title.exe .data RVAs (relative to image base 0x140000000):
//   Main-scene deferred G-buffer grcRenderTarget* globals (CDeferredGBuffer_AllocateTargets 0x145706610 /
//   CDeferredGBuffer_BindTargetsByMask 0x145215700 / gfxContext_BindDeferredGBufferFillSrvs 0x1401d9910 /
//   gfxGBuffer_InitGlobalShaderBindings 0x145d8c740 / gfxSceneTargets_Allocate 0x141edbbde /
//   PS_DeferredTextured 11417 & PS_Cable_Deferred 11296).
//   NOTE: 0x1476585a0..0x1476585e0 are the mirror-reflection G-buffer (sole PrepareTargets caller
//   CRenderPhaseMirrorReflection_Draw 0x14329c030, life [0x3d..0x4d]), NOT the main-scene G-buffer!
constexpr uint64_t kRvaGbuf0BaseColor = 0x9188b40ull;   // g_CDeferredGBufferFillColorTargets[0]: R8G8B8A8_UNORM_SRGB
                                                        // (life 0x28..0xaa), rgb albedo + 5-bit materialId
constexpr uint64_t kRvaGbuf1NormalRough = 0x9188b48ull; // g_CDeferredGBufferFillColorTargets[1]: R8G8B8A8_UNORM (life
                                                        // 0x28..0xa6), x 1-roughness + yzw 24-bit oct normal
constexpr uint64_t kRvaGbuf2Specular =
    0x9188b50ull; // g_CDeferredGBufferFillColorTargets[2]: R8G8B8A8_UNORM (life 0x28..0x97), rgb sqrt(1 - sqrt(1 - f0))
constexpr uint64_t kRvaGbufDepth =
    0x7665bc0ull; // gfx_depth_copy_source_rt: committed D32_FLOAT_S8X24_UINT inverted hardware depth (pool=0)
//   Stochastic Reflections (gfxSr_AllocateTargets 0x141eea9e0 / gfxSr_PrepareOpaque 0x14358df90 /
//   gfxSr_TransitionDenoiserInputs 0x143595e10 / gfxSr_Denoise 0x143596520 / CS_TemporalResolveOpaque 24464):
constexpr uint64_t kRvaSrEnabledA = 0x876e10cull; // uint8_t == 1 when SR active
constexpr uint64_t kRvaSrEnabledB = 0x876e1c0ull; // uint8_t == 1 when SR active
constexpr uint64_t kRvaSrOpaqueHitDist =
    0x876e2d0ull; // grcRenderTarget* layer 0 opaque R32_FLOAT (life 0x46..0x54, abs = meters)
constexpr uint64_t kRvaSrFrameIndex =
    0x876e1f0ull; // int32_t SR frame counter -> b17[+0x200..+0x204] half-res ray-origin seed (0x14358ed29)
//   Console RT denoiser globals (CStochasticReflections_LoadVisualSettings 0x1415eb440 /
//   gfxSr_AllocateTargets 0x141eea9e0 / gfxSr_PrepareOpaque 0x14358df90 /
//   CStochasticReflections_IsBilateralBlurEnabled 0x1452d22f0 / CIndirectDiffuseLighting_PrepareFrame 0x143566be0):
constexpr uint64_t kRvaSpecTempFramesMax = 0x6b4df4cull;  // int32_t (stock 8)
constexpr uint64_t kRvaSpecTempFramesMin = 0x6b4df50ull;  // int32_t (stock 8)
constexpr uint64_t kRvaSpecBilateralWidth = 0x6b4e02cull; // float (stock 0.01f; b17+0x294, kernel radius in #24478)
constexpr uint64_t kRvaSpecBilateralMaxSamples =
    0x6b4e030ull; // int32_t gfx_sr_bilateral_blur_max_samples (stock 4/16;
                  // b17+0x298; >0 gates CStochasticReflections_IsBilateralBlurEnabled
                  // 0x1452d22f0; 0 skips 7 transitions in TransitionDenoiseHistory)
constexpr uint64_t kRvaSpecBilateralCone =
    0x6b4e034ull; // float (stock 0.01f; b17+0x28c, denominator of rcp() in #24478)
constexpr uint64_t kRvaSpecBilateralVarianceMin =
    0x876e1b4ull;                                         // float g_CStochasticReflections_BilateralFilterVarianceMin
                                                          // (stock ~0.01f; b17+0x284; read by #24478 AND #24470
                                                          // disocclusion variance clamp — never set to 1e9f)
constexpr uint64_t kRvaSpecRoughDenoise = 0x6b4e008ull;   // float (stock 1.0f)
constexpr uint64_t kRvaDiffProbeTempMax = 0x6b4dc78ull;   // uint32_t (stock 16)
constexpr uint64_t kRvaDiffBlendMaxFrames = 0x6b4dc7cull; // int32_t (stock 16)
constexpr uint64_t kRvaDiffBlendDynFrames = 0x6b4dc80ull; // int32_t (stock 16)

struct CodeView {
    const std::vector<mods::ImageSection>* sections = nullptr;
    const uint8_t* mapped_base = nullptr;

    bool read(uint32_t rva, uint8_t* dst, size_t n) const noexcept {
        if (sections) {
            for (const mods::ImageSection& s : *sections) {
                if (rva >= s.rva && uint64_t(rva - s.rva) + n <= s.len) {
                    std::memcpy(dst, s.bytes + (rva - s.rva), n);
                    return true;
                }
            }
            return false;
        }
        if (!mapped_base)
            return false;
        std::memcpy(dst, mapped_base + rva, n);
        return true;
    }
};

bool decode_rva_insn(const CodeView& cv, uint32_t rva, const uint8_t* prefix, size_t prefix_len, size_t insn_len,
                     uint32_t& out_target, std::string& err, const char* label) noexcept {
    std::array<uint8_t, 16> buf{};
    if (insn_len > buf.size() || !cv.read(rva, buf.data(), insn_len)) {
        err = std::string(label) + ": failed to read instruction bytes";
        return false;
    }
    if (prefix_len > 0 && std::memcmp(buf.data(), prefix, prefix_len) != 0) {
        err = std::string(label) + ": unexpected opcode bytes";
        return false;
    }
    std::string derr;
    if (!mods::decode_target(buf.data(), insn_len, rva, out_target, &derr)) {
        err = std::string(label) + ": " + derr;
        return false;
    }
    return true;
}

bool decode_vex_rip32(const CodeView& cv, uint32_t rva, const uint8_t prefix4[4], uint32_t& out_target,
                      std::string& err, const char* label) noexcept {
    std::array<uint8_t, 8> buf{};
    if (!cv.read(rva, buf.data(), buf.size())) {
        err = std::string(label) + ": failed to read VEX instruction bytes";
        return false;
    }
    if (std::memcmp(buf.data(), prefix4, 4) != 0) {
        err = std::string(label) + ": unexpected VEX opcode bytes";
        return false;
    }
    int32_t disp = 0;
    std::memcpy(&disp, buf.data() + 4, sizeof(disp));
    const int64_t target = int64_t(rva) + 8 + int64_t(disp);
    if (target < 0 || target > int64_t(UINT32_MAX)) {
        err = std::string(label) + ": RIP-relative target out of range";
        return false;
    }
    out_target = static_cast<uint32_t>(target);
    return true;
}

bool bind_hudless_impl(const CodeView& cv, uint32_t composite_rva, uint64_t runtime_base, HudlessCaptureTargets& out,
                       std::string& err) noexcept {
    // 1. grcIm_CompositeToDisplay (0x140125ba0) + 0x1b2: xor ecx, ecx; call sub_14031a7f0
    std::array<uint8_t, 7> comp_bytes{};
    if (!cv.read(composite_rva + 0x1b0u, comp_bytes.data(), comp_bytes.size()) || comp_bytes[0] != 0x31 ||
        comp_bytes[1] != 0xc9 || comp_bytes[2] != 0xe8) {
        err = "graphics.dlss-hudless-capture: display_composite+0x1b0 does not match xor ecx,ecx; call";
        return false;
    }
    uint32_t get_rt_rva = 0;
    if (!decode_rva_insn(cv, composite_rva + 0x1b2u, &comp_bytes[2], 1, 5, get_rt_rva, err,
                         "graphics.dlss-hudless-capture: sub_14031a7f0")) {
        return false;
    }

    // 2. sub_14031a7f0 (69 B):
    //    +0x04: e8 ...              call sub_1451d7000
    //    +0x2d: e9 ...              jmp  grcDevice_GetCurrentDisplayBuffer (0x1451d6fe0)
    //    +0x32: 48 8b 05 ...        mov  rax, [0x147665c98] (hdr_intermediate_rt)
    const uint8_t kCall = 0xe8;
    const uint8_t kJmp = 0xe9;
    const uint8_t kMovRaxRip[3] = {0x48, 0x8b, 0x05};
    uint32_t hdr_pred_rva = 0;
    uint32_t cur_disp_fn_rva = 0;
    uint32_t hdr_interm_rt_rva = 0;
    if (!decode_rva_insn(cv, get_rt_rva + 0x04u, &kCall, 1, 5, hdr_pred_rva, err,
                         "graphics.dlss-hudless-capture: sub_1451d7000") ||
        !decode_rva_insn(cv, get_rt_rva + 0x2du, &kJmp, 1, 5, cur_disp_fn_rva, err,
                         "graphics.dlss-hudless-capture: grcDevice_GetCurrentDisplayBuffer") ||
        !decode_rva_insn(cv, get_rt_rva + 0x32u, kMovRaxRip, 3, 7, hdr_interm_rt_rva, err,
                         "graphics.dlss-hudless-capture: hdr_intermediate_rt")) {
        return false;
    }

    // 3. grcDevice_GetCurrentDisplayBuffer (0x1451d6fe0, 18 B):
    //    +0x00: 8b 05 ...           mov eax, [gfx_current_display_buf_idx]
    //    +0x06: 48 8b 0d ...        mov rcx, [gfx_display_buffers]
    const uint8_t kMovEaxRip[2] = {0x8b, 0x05};
    const uint8_t kMovRcxRip[3] = {0x48, 0x8b, 0x0d};
    uint32_t cur_idx_rva = 0;
    uint32_t disp_bufs_rva = 0;
    if (!decode_rva_insn(cv, cur_disp_fn_rva + 0x00u, kMovEaxRip, 2, 6, cur_idx_rva, err,
                         "graphics.dlss-hudless-capture: gfx_current_display_buf_idx") ||
        !decode_rva_insn(cv, cur_disp_fn_rva + 0x06u, kMovRcxRip, 3, 7, disp_bufs_rva, err,
                         "graphics.dlss-hudless-capture: gfx_display_buffers")) {
        return false;
    }

    // 4. grcDevice_UseHdrIntermediate (0x1451d7000, 93 B):
    //    +0x07: e8 ...                   call grcDevice_IsHdrOutputActiveThunk (0x144fd22c0 -> jmp 0x140120140)
    //    +0x18: 80 3d ... 01             cmp byte ptr [gfx_rt_pools_initialized], 1
    //    +0x4e: 48 83 b8 e8 10 00 00 00  cmp qword ptr [rax + 0x10e8], 0  ; rageTls::current_dl_command != nullptr
    const uint8_t kCmpByteRip[2] = {0x80, 0x3d};
    uint32_t hdr_supported_rva = 0;
    uint32_t rt_pools_init_rva = 0;
    if (!decode_rva_insn(cv, hdr_pred_rva + 0x07u, &kCall, 1, 5, hdr_supported_rva, err,
                         "graphics.dlss-hudless-capture: hdr_supported_fn") ||
        !decode_rva_insn(cv, hdr_pred_rva + 0x18u, kCmpByteRip, 2, 7, rt_pools_init_rva, err,
                         "graphics.dlss-hudless-capture: gfx_rt_pools_initialized")) {
        return false;
    }
    std::array<uint8_t, 8> tls_cmp{};
    constexpr std::array<uint8_t, 8> kExpectedTlsCmp = {0x48, 0x83, 0xb8, 0xe8, 0x10, 0x00, 0x00, 0x00};
    if (!cv.read(hdr_pred_rva + 0x4eu, tls_cmp.data(), tls_cmp.size()) || tls_cmp != kExpectedTlsCmp) {
        err = "graphics.dlss-hudless-capture: sub_1451d7000+0x4e TLS +0x10e8 check changed";
        return false;
    }

    // Follow 5-byte jmp thunk (0x144fd22c0 -> 0x140120140) if present.
    uint8_t first_op = 0;
    if (!cv.read(hdr_supported_rva, &first_op, 1)) {
        err = "graphics.dlss-hudless-capture: failed to read hdr_supported_fn entry";
        return false;
    }
    if (first_op == 0xe9) {
        uint32_t target_rva = 0;
        if (!decode_rva_insn(cv, hdr_supported_rva, &kJmp, 1, 5, target_rva, err,
                             "graphics.dlss-hudless-capture: hdr_supported_thunk")) {
            return false;
        }
        hdr_supported_rva = target_rva;
    }

    // 5. sub_140120140 (96 B):
    //    +0x06: 8b 35 ...       mov esi, [hdr_output_idx]
    //    +0x0c: 8b 3d ...       mov edi, [hdr_adapter_idx]
    //    +0x17: 0f b6 0d ...    movzx ecx, byte ptr [hdr_display_table_slot]
    //    +0x1e: 48 8d 05 ...    lea rax, [hdr_display_table_base]
    const uint8_t kMovEsiRip[2] = {0x8b, 0x35};
    const uint8_t kMovEdiRip[2] = {0x8b, 0x3d};
    const uint8_t kMovzxEcxRip[3] = {0x0f, 0xb6, 0x0d};
    const uint8_t kLeaRaxRip[3] = {0x48, 0x8d, 0x05};
    uint32_t hdr_out_idx_rva = 0;
    uint32_t hdr_adap_idx_rva = 0;
    uint32_t hdr_slot_rva = 0;
    uint32_t hdr_tbl_base_rva = 0;
    if (!decode_rva_insn(cv, hdr_supported_rva + 0x06u, kMovEsiRip, 2, 6, hdr_out_idx_rva, err,
                         "graphics.dlss-hudless-capture: hdr_output_idx") ||
        !decode_rva_insn(cv, hdr_supported_rva + 0x0cu, kMovEdiRip, 2, 6, hdr_adap_idx_rva, err,
                         "graphics.dlss-hudless-capture: hdr_adapter_idx") ||
        !decode_rva_insn(cv, hdr_supported_rva + 0x17u, kMovzxEcxRip, 3, 7, hdr_slot_rva, err,
                         "graphics.dlss-hudless-capture: hdr_display_table_slot") ||
        !decode_rva_insn(cv, hdr_supported_rva + 0x1eu, kLeaRaxRip, 3, 7, hdr_tbl_base_rva, err,
                         "graphics.dlss-hudless-capture: hdr_display_table_base")) {
        return false;
    }

    out.display_buffers = runtime_base + disp_bufs_rva;
    out.current_display_buf_idx = runtime_base + cur_idx_rva;
    out.rt_pools_initialized = runtime_base + rt_pools_init_rva;
    out.hdr_output_idx = runtime_base + hdr_out_idx_rva;
    out.hdr_adapter_idx = runtime_base + hdr_adap_idx_rva;
    out.hdr_display_table_slot = runtime_base + hdr_slot_rva;
    out.hdr_display_table_base = runtime_base + hdr_tbl_base_rva;
    out.hdr_intermediate_rt = runtime_base + hdr_interm_rt_rva;

    // 6. Optional Wave 20 1A HDR ACES+PQ constants chain from display_composite (0x140125ba0) + 0x386:
    //    call 0x14011f850 -> jmp 0x14011fdf0 -> peak_nits / knee+rolloff / black_pt / paper_white_scale / contrast /
    //    xyz_to_rec2020 (0x147b95a0c). Present in the real binary; minimal synthetic test images without +0x386 keep
    //    hdr_aces_complete() == false (fail-closed HDR).
    uint8_t aces_call_op = 0;
    if (cv.read(composite_rva + 0x386u, &aces_call_op, 1) && aces_call_op == 0xe8) {
        uint32_t hdr_cb_rva = 0;
        if (!decode_rva_insn(cv, composite_rva + 0x386u, &kCall, 1, 5, hdr_cb_rva, err,
                             "graphics.dlss-hudless-capture: hdr_cb_call")) {
            return false;
        }
        uint8_t cb_op = 0;
        if (!cv.read(hdr_cb_rva, &cb_op, 1)) {
            err = "graphics.dlss-hudless-capture: failed to read hdr_cb_call target";
            return false;
        }
        if (cb_op == 0xe9) {
            uint32_t real_cb_rva = 0;
            if (!decode_rva_insn(cv, hdr_cb_rva, &kJmp, 1, 5, real_cb_rva, err,
                                 "graphics.dlss-hudless-capture: hdr_cb_thunk")) {
                return false;
            }
            hdr_cb_rva = real_cb_rva;
        }
        const uint8_t kMovEaxRip[2] = {0x8b, 0x05};
        const uint8_t kVmovsdXmm2Rip[4] = {0xc5, 0xfb, 0x10, 0x15};
        const uint8_t kVmovssXmm0Rip[4] = {0xc5, 0xfa, 0x10, 0x05};
        const uint8_t kLeaRcxRip[3] = {0x48, 0x8d, 0x0d};
        uint32_t peak_rva = 0, knee_rva = 0, black_rva = 0;
        uint32_t pw_fn_rva = 0, pw_rva = 0;
        uint32_t contrast_fn_rva = 0, contrast_rva = 0;
        uint32_t prim_fn_rva = 0, prim_tbl_fn_rva = 0, prim_tbl_rva = 0;
        if (!decode_rva_insn(cv, hdr_cb_rva + 0x59u, kMovEaxRip, 2, 6, peak_rva, err,
                             "graphics.dlss-hudless-capture: hdr_peak_nits") ||
            !decode_vex_rip32(cv, hdr_cb_rva + 0xe1u, kVmovsdXmm2Rip, knee_rva, err,
                              "graphics.dlss-hudless-capture: hdr_knee_rolloff") ||
            !decode_vex_rip32(cv, hdr_cb_rva + 0x12eu, kVmovssXmm0Rip, black_rva, err,
                              "graphics.dlss-hudless-capture: hdr_black_pt") ||
            !decode_rva_insn(cv, hdr_cb_rva + 0x19du, &kCall, 1, 5, pw_fn_rva, err,
                             "graphics.dlss-hudless-capture: hdr_paper_white_fn") ||
            !decode_vex_rip32(cv, pw_fn_rva, kVmovssXmm0Rip, pw_rva, err,
                              "graphics.dlss-hudless-capture: hdr_paper_white_scale") ||
            // +0x1b9 calls grcHdr_GetPaperWhiteFraction (0x1401201b0 -> 0x149162c74, stored into b26+0x94).
            // Shader 25526 (PS_BlitHDRACES_8811c139) reads b26+0x94 (v76 -> v120), NOT b26+0x90 (+0x1ab
            // grcHdr_GetContrastThunk -> 0x149162c8c, which is unused by shader 25526).
            !decode_rva_insn(cv, hdr_cb_rva + 0x1b9u, &kCall, 1, 5, contrast_fn_rva, err,
                             "graphics.dlss-hudless-capture: hdr_paper_white_fraction_fn") ||
            !decode_vex_rip32(cv, contrast_fn_rva + 0x04u, kVmovssXmm0Rip, contrast_rva, err,
                              "graphics.dlss-hudless-capture: hdr_paper_white_fraction") ||
            !decode_rva_insn(cv, hdr_cb_rva + 0x1e4u, &kCall, 1, 5, prim_fn_rva, err,
                             "graphics.dlss-hudless-capture: hdr_primaries_fn") ||
            !decode_rva_insn(cv, prim_fn_rva + 0x0du, &kCall, 1, 5, prim_tbl_fn_rva, err,
                             "graphics.dlss-hudless-capture: hdr_primaries_tbl_fn") ||
            !decode_rva_insn(cv, prim_tbl_fn_rva + 0x03u, kLeaRcxRip, 3, 7, prim_tbl_rva, err,
                             "graphics.dlss-hudless-capture: hdr_xyz_to_rec2020")) {
            return false;
        }
        out.hdr_peak_nits = runtime_base + peak_rva;
        out.hdr_knee_rolloff = runtime_base + knee_rva;
        out.hdr_black_pt = runtime_base + black_rva;
        out.hdr_paper_white_scale = runtime_base + pw_rva;
        out.hdr_contrast = runtime_base + contrast_rva;
        out.hdr_paper_white_fraction_fn = runtime_base + contrast_fn_rva;
        out.hdr_xyz_to_rec2020 = runtime_base + prim_tbl_rva + 3u * 0x24u;
    }
    return true;
}

bool bind_pretransp_impl(const CodeView& cv, uint32_t bind_rt_rva, uint64_t runtime_base, uint64_t& out_hdr_scene_color,
                         std::string& err) noexcept {
    // 1. sub_1404ade10 + 0x23: call sub_1452b8c10
    const uint8_t kCall = 0xe8;
    uint32_t getter_rva = 0;
    if (!decode_rva_insn(cv, bind_rt_rva + 0x23u, &kCall, 1, 5, getter_rva, err,
                         "graphics.dlss-rr-pretransp-capture: sub_1452b8c10")) {
        return false;
    }
    // 2. sub_1452b8c10 (8 B): 48 8b 05 ... c3 (mov rax, [hdr_scene_color]; ret)
    std::array<uint8_t, 8> getter_bytes{};
    if (!cv.read(getter_rva, getter_bytes.data(), getter_bytes.size()) || getter_bytes[0] != 0x48 ||
        getter_bytes[1] != 0x8b || getter_bytes[2] != 0x05 || getter_bytes[7] != 0xc3) {
        err = "graphics.dlss-rr-pretransp-capture: hdr_scene_color getter does not match mov rax,[rip+disp32]; ret";
        return false;
    }
    uint32_t hdr_rva = 0;
    std::string derr;
    if (!mods::decode_target(getter_bytes.data(), 7, getter_rva, hdr_rva, &derr)) {
        err = "graphics.dlss-rr-pretransp-capture: hdr_scene_color: " + derr;
        return false;
    }
    out_hdr_scene_color = runtime_base + hdr_rva;
    return true;
}

HudlessCaptureTargets load_hudless_targets() noexcept {
    HudlessCaptureTargets t{};
    t.display_buffers = g_hudless_display_buffers.load(std::memory_order_acquire);
    t.current_display_buf_idx = g_hudless_current_idx.load(std::memory_order_acquire);
    t.display_buffer_count = g_hudless_display_buf_count.load(std::memory_order_acquire);
    t.rt_pools_initialized = g_hudless_rt_pools_init.load(std::memory_order_acquire);
    t.hdr_output_idx = g_hudless_hdr_output_idx.load(std::memory_order_acquire);
    t.hdr_adapter_idx = g_hudless_hdr_adapter_idx.load(std::memory_order_acquire);
    t.hdr_display_table_slot = g_hudless_hdr_table_slot.load(std::memory_order_acquire);
    t.hdr_display_table_base = g_hudless_hdr_table_base.load(std::memory_order_acquire);
    t.hdr_intermediate_rt = g_hudless_hdr_intermediate_rt.load(std::memory_order_acquire);
    t.hdr_peak_nits = g_hudless_hdr_peak_nits.load(std::memory_order_acquire);
    t.hdr_knee_rolloff = g_hudless_hdr_knee_rolloff.load(std::memory_order_acquire);
    t.hdr_black_pt = g_hudless_hdr_black_pt.load(std::memory_order_acquire);
    t.hdr_paper_white_scale = g_hudless_hdr_paper_white_scale.load(std::memory_order_acquire);
    t.hdr_contrast = g_hudless_hdr_contrast.load(std::memory_order_acquire);
    t.hdr_paper_white_fraction_fn = g_hudless_hdr_pw_fraction_fn.load(std::memory_order_acquire);
    t.hdr_xyz_to_rec2020 = g_hudless_hdr_xyz_to_rec2020.load(std::memory_order_acquire);
    return t;
}

const char* hudless_status_reason(HudlessResolveStatus s) noexcept {
    switch (s) {
    case HudlessResolveStatus::UnboundTargets:
        return "unbound_targets";
    case HudlessResolveStatus::HdrIntermediateActive:
        return "hdr_intermediate_active";
    case HudlessResolveStatus::HdrStateInvalid:
        return "hdr_state_invalid";
    case HudlessResolveStatus::OutOfBounds:
        return "out_of_bounds";
    case HudlessResolveStatus::NullTarget:
        return "null_rt";
    case HudlessResolveStatus::OkHdrIntermediate:
        return "ok_hdr_intermediate";
    case HudlessResolveStatus::Ok:
    default:
        return "ok";
    }
}

void* resolve_grc_rt_ptr_d3d_resource(void* rt) noexcept {
    if (!rt)
        return nullptr;
    void* tex = nullptr;
    std::memcpy(&tex, static_cast<const uint8_t*>(rt) + 8, sizeof(tex));
    if (!tex)
        return nullptr;
    void* d3d_res = nullptr;
    std::memcpy(&d3d_res, static_cast<const uint8_t*>(tex) + 0x20, sizeof(d3d_res));
    return d3d_res;
}

host::gfx::Image* resolve_grc_rt_ptr_image(void* rt) noexcept {
    void* d3d_res = resolve_grc_rt_ptr_d3d_resource(rt);
    return d3d_res ? host::gfx::resource_image(d3d_res) : nullptr;
}

void* resolve_grc_rt_d3d_resource(uint64_t game_base, uint64_t rva) noexcept {
    void* rt = nullptr;
    std::memcpy(&rt, reinterpret_cast<const uint8_t*>(game_base + rva), sizeof(rt));
    return resolve_grc_rt_ptr_d3d_resource(rt);
}

void note_rr_gbuffer_drop_if_checking(const char* reason) noexcept {
    if (auto* dev = host::gfx::active_device(); dev && __builtin_expect(dev->dlss_hook_check_enabled(), 0))
        dev->note_dlss_hook_drop("rr_gbuffer", reason);
}

void note_hudless_drop_if_checking(const char* reason) noexcept {
    if (g_hudless_test_hooks.note_drop) {
        g_hudless_test_hooks.note_drop("fg_hudless", reason);
        return;
    }
    if (auto* dev = host::gfx::active_device();
        dev && __builtin_expect(dev->dlss_hook_check_enabled(), 0) && dev->dlss_hudless_enabled()) {
        dev->note_dlss_hook_drop("fg_hudless", reason);
    }
}

bool hudless_fg_active() noexcept {
    if (g_hudless_test_hooks.is_fg_active)
        return g_hudless_test_hooks.is_fg_active();
    return host::gfx::dlss_fg_active();
}

host::gfx::Image* hudless_resolve_image(void* rt) noexcept {
    if (g_hudless_test_hooks.resolve_rt_image)
        return g_hudless_test_hooks.resolve_rt_image(rt);
    return resolve_grc_rt_ptr_image(rt);
}

bool hudless_record_capture(void* cmd_list, host::gfx::Image* img,
                            const host::gfx::DlssHudlessHdrParams* hdr) noexcept {
    if (g_hudless_test_hooks.record_hudless)
        return g_hudless_test_hooks.record_hudless(cmd_list, img, hdr);
    return host::gfx::record_dlss_fg_hudless_capture(cmd_list, img, hdr);
}

void note_rr_pretransp_drop_if_checking(const char* reason) noexcept {
    if (auto* dev = host::gfx::active_device();
        dev && __builtin_expect(dev->dlss_hook_check_enabled(), 0) && dev->dlss_rr_pretransp_enabled()) {
        dev->note_dlss_hook_drop("rr_pre_transp", reason);
    }
}

} // namespace

void player_hooks_set_game_base(uint64_t game_base) noexcept {
    g_rr_game_base.store(game_base, std::memory_order_release);
}

DlssRrDenoiserMode parse_dlss_rr_denoiser_mode(const std::string& mode) noexcept {
    if (mode == "stock")
        return DlssRrDenoiserMode::Stock;
    if (mode == "bypass")
        return DlssRrDenoiserMode::Bypass;
    return DlssRrDenoiserMode::Auto;
}

void player_hooks_configure_rr(uint64_t game_base, DlssRrDenoiserMode denoiser_mode) noexcept {
    g_rr_game_base.store(game_base, std::memory_order_release);
    g_rr_denoiser_mode.store(static_cast<uint8_t>(denoiser_mode), std::memory_order_release);
    g_rr_logged_denoiser_tune.store(false, std::memory_order_relaxed);
}

void player_hooks_apply_rr_denoiser_tuning_at(uint8_t* base, DlssRrDenoiserMode mode) noexcept {
    // Only explicit Bypass overrides console denoiser globals. Stock opaque SR bilateral passes (#24477..#24479) cost
    // only ~0.012 ms at 4K High, while disabling IsBilateralBlurEnabled (0x146b4e030=0) skips 7 resource transitions in
    // CStochasticReflections_TransitionDenoiseHistory (0x1404d5ac0) + UAV bindings in DenoiseWater (0x1404d6570),
    // shifting queue sync (+28% fixup_xq_waits, +0.2..1.3 ms p50 regression).
    if (!base || mode != DlssRrDenoiserMode::Bypass)
        return;

    // Keep gfx_sr_bilateral_blur_max_samples >= 1 so CStochasticReflections_IsBilateralBlurEnabled (0x1452d22f0) stays
    // true and all history/UAV transitions execute cleanly. Leave kRvaSpecBilateralVarianceMin (b17+0x284) untouched so
    // #24470 does not clamp disoccluded pixel variance to 1.0 (127), and leave kRvaSpecBilateralCone (b17+0x28c)
    // untouched so #24478 does not compute rcp(0.0f) = +Inf. Zeroing kRvaSpecBilateralWidth (b17+0x294) cleanly
    // collapses the bilateral kernel radius without division by zero.
    const int32_t spec_bilateral_samples = 1;
    const float spec_bilateral_width = 0.0f;
    std::memcpy(base + kRvaSpecBilateralMaxSamples, &spec_bilateral_samples, sizeof(spec_bilateral_samples));
    std::memcpy(base + kRvaSpecBilateralWidth, &spec_bilateral_width, sizeof(spec_bilateral_width));

    // Explicit Bypass additionally crushes temporal accumulation across diffuse GI and specular reflections for A/B.
    const uint32_t probe_frames = 1u;
    const int32_t diff_frames = 1;
    std::memcpy(base + kRvaDiffProbeTempMax, &probe_frames, sizeof(probe_frames));
    std::memcpy(base + kRvaDiffBlendMaxFrames, &diff_frames, sizeof(diff_frames));
    std::memcpy(base + kRvaDiffBlendDynFrames, &diff_frames, sizeof(diff_frames));

    const int32_t spec_frames = 1;
    const float spec_rough_scale = 0.0f;
    std::memcpy(base + kRvaSpecTempFramesMax, &spec_frames, sizeof(spec_frames));
    std::memcpy(base + kRvaSpecTempFramesMin, &spec_frames, sizeof(spec_frames));
    std::memcpy(base + kRvaSpecRoughDenoise, &spec_rough_scale, sizeof(spec_rough_scale));
}

void player_hooks_apply_rr_denoiser_tuning() noexcept {
    const uint64_t base = g_rr_game_base.load(std::memory_order_acquire);
    const auto mode = static_cast<DlssRrDenoiserMode>(g_rr_denoiser_mode.load(std::memory_order_acquire));
    if (!base || mode != DlssRrDenoiserMode::Bypass || !host::gfx::dlss_rr_active())
        return;
    player_hooks_apply_rr_denoiser_tuning_at(reinterpret_cast<uint8_t*>(base), mode);
    if (!g_rr_logged_denoiser_tune.exchange(true, std::memory_order_relaxed)) {
        DIAG(gpu_dlss_status,
             "what=rr_denoiser_tuned mode=bypass spec_sr=bypass diff_frames=1 probe_frames=1 bilateral=0.000");
    }
}

RrCaptureRvas player_hooks_rr_capture_rvas() noexcept {
    return {
        kRvaGbuf0BaseColor, kRvaGbuf1NormalRough, kRvaGbuf2Specular,   kRvaGbufDepth,
        kRvaSrEnabledA,     kRvaSrEnabledB,       kRvaSrOpaqueHitDist,
    };
}

bool player_hooks_resolve_rr_capture_d3d_resources(uint64_t game_base, RrCaptureD3dResources& out) noexcept {
    out = {};
    if (!game_base)
        return false;
    out.gbuf0_albedo = resolve_grc_rt_d3d_resource(game_base, kRvaGbuf0BaseColor);
    out.gbuf1_normal_rough = resolve_grc_rt_d3d_resource(game_base, kRvaGbuf1NormalRough);
    out.gbuf2_specular = resolve_grc_rt_d3d_resource(game_base, kRvaGbuf2Specular);
    out.depth = resolve_grc_rt_d3d_resource(game_base, kRvaGbufDepth);
    if (!out.gbuf0_albedo || !out.gbuf1_normal_rough || !out.gbuf2_specular || !out.depth)
        return false;
    const uint8_t sr_a = *reinterpret_cast<const uint8_t*>(game_base + kRvaSrEnabledA);
    const uint8_t sr_b = *reinterpret_cast<const uint8_t*>(game_base + kRvaSrEnabledB);
    if (sr_a == 1u && sr_b == 1u)
        out.specular_hit_dist = resolve_grc_rt_d3d_resource(game_base, kRvaSrOpaqueHitDist);
    return true;
}

void player_hooks_on_rr_capture(void* gfx_ctx, const void* tls_current_vp) noexcept {
    if (!gfx_ctx || !host::gfx::dlss_rr_active())
        return;
    const uint64_t base = g_rr_game_base.load(std::memory_order_acquire);
    if (!base) {
        note_rr_gbuffer_drop_if_checking("drop_no_game_base");
        return;
    }
    player_hooks_apply_rr_denoiser_tuning();

    // gfxFsrUpscaler_Dispatch (0x1428ef700) reads the open ID3D12GraphicsCommandList* from *(ctx + 0x127c8).
    void* cmd_list = player_hooks_ensure_open_cmd_list(gfx_ctx);
    if (!cmd_list) {
        note_rr_gbuffer_drop_if_checking("drop_null_cmd_list");
        return;
    }

    RrCaptureD3dResources res{};
    if (!player_hooks_resolve_rr_capture_d3d_resources(base, res)) {
        note_rr_gbuffer_drop_if_checking("drop_null_gbuffer");
        return;
    }
    host::gfx::DlssRrCaptureDesc cap{};
    cap.gbuf0_albedo = host::gfx::resource_image(res.gbuf0_albedo);
    cap.gbuf1_normal_rough = host::gfx::resource_image(res.gbuf1_normal_rough);
    cap.gbuf2_specular = host::gfx::resource_image(res.gbuf2_specular);
    cap.depth = host::gfx::resource_image(res.depth);
    if (!cap.gbuf0_albedo || !cap.gbuf1_normal_rough || !cap.gbuf2_specular || !cap.depth) {
        note_rr_gbuffer_drop_if_checking("drop_null_gbuffer");
        return;
    }
    if (res.specular_hit_dist) {
        cap.specular_hit_dist = host::gfx::resource_image(res.specular_hit_dist);
        int32_t sr_frame = 0;
        std::memcpy(&sr_frame, reinterpret_cast<const uint8_t*>(base + kRvaSrFrameIndex), sizeof(sr_frame));
        const uint32_t m = static_cast<uint32_t>(sr_frame % 4);
        cap.sr_ray_seed_x = static_cast<uint8_t>(m & 1u);
        cap.sr_ray_seed_y = static_cast<uint8_t>((m >> 1u) & 1u);
        cap.has_sr_ray_seed = true;
    }
    // Capture this rendered frame's exact grcViewport from TLS->current_viewport (bound by
    // CRenderPhaseDeferredLighting_LightsToGBuffer_Draw at 0x1415b4b3a to phase+0x780, and restored after any
    // mirror-reflection lighting pass by CRenderPhaseMirrorReflection_PopLightingViewport at 0x1415b62d7) so G-buffer
    // normal unpacking never mixes frame N+1 update-thread matrices into frame N.
    if (tls_current_vp)
        (void)player_hooks_read_grc_viewport_camera(tls_current_vp, cap.camera);
    else
        (void)player_hooks_read_current_guest_viewport_camera(cap.camera);
    if (!host::gfx::record_dlss_rr_capture(cmd_list, cap))
        note_rr_gbuffer_drop_if_checking("drop_record_failed");
}

bool player_hooks_bind_hudless_from_sections(const std::vector<mods::ImageSection>& sections, uint32_t composite_rva,
                                             uint64_t runtime_base, HudlessCaptureTargets& out,
                                             std::string& err) noexcept {
    CodeView cv{};
    cv.sections = &sections;
    return bind_hudless_impl(cv, composite_rva, runtime_base, out, err);
}

bool player_hooks_bind_hudless_from_composite(uint64_t image_base, uint64_t composite_fn, HudlessCaptureTargets& out,
                                              std::string& err) noexcept {
    if (!image_base || composite_fn < image_base || (composite_fn - image_base) > UINT32_MAX) {
        err = "graphics.dlss-hudless-capture: invalid display_composite address";
        return false;
    }
    CodeView cv{};
    cv.mapped_base = reinterpret_cast<const uint8_t*>(image_base);
    return bind_hudless_impl(cv, static_cast<uint32_t>(composite_fn - image_base), image_base, out, err);
}

bool player_hooks_bind_display_buffer_count_from_sections(const std::vector<mods::ImageSection>& sections,
                                                          uint64_t runtime_base, uint64_t& out_count_addr,
                                                          uint64_t& out_buffers_addr, std::string& err) noexcept {
    // Unique .text sequence in grcDevice_CreateWindowAndDevice (0x142479373):
    //   +0x00: 8b 05 ?? ?? ?? ??        mov eax, dword ptr [gfx_display_buffer_count] (0x14a94390c)
    //   +0x06: b9 80 00 00 00           mov ecx, 0x80
    //   +0x0b: 89 05 ?? ?? ?? ??        mov dword ptr [0x14a9437b4], eax
    //   +0x11: e8 ?? ?? ?? ??           call sysMemAllocator_Alloc16
    //   +0x16: c5 f8 57 c0              vxorps xmm0, xmm0, xmm0
    //   +0x1a: b9 80 00 00 00           mov ecx, 0x80
    //   +0x1f: 48 89 05 ?? ?? ?? ??     mov qword ptr [gfx_display_buffers], rax (0x14a9439a8)
    //   +0x26: c5 fc                    vmovups ymmword ptr [rax], ymm0
    static const std::vector<int> kPattern = {
        0x8b, 0x05, -1,   -1,   -1,   -1,   0xb9, 0x80, 0x00, 0x00, 0x00, 0x89, 0x05, -1,
        -1,   -1,   -1,   0xe8, -1,   -1,   -1,   -1,   0xc5, 0xf8, 0x57, 0xc0, 0xb9, 0x80,
        0x00, 0x00, 0x00, 0x48, 0x89, 0x05, -1,   -1,   -1,   -1,   0xc5, 0xfc,
    };
    mods::ImageMatch m{};
    std::string ferr;
    if (!mods::find_unique(sections, ".text", kPattern, m, &ferr)) {
        err = "gfx_display_buffer_count: " + ferr;
        return false;
    }
    uint32_t count_rva = 0;
    uint32_t bufs_rva = 0;
    if (!mods::decode_target(m.bytes, 6, m.rva, count_rva, &ferr) ||
        !mods::decode_target(m.bytes + 0x1fu, 7, m.rva + 0x1fu, bufs_rva, &ferr)) {
        err = "gfx_display_buffer_count: " + ferr;
        return false;
    }
    out_count_addr = runtime_base + count_rva;
    out_buffers_addr = runtime_base + bufs_rva;
    return true;
}

bool player_hooks_bind_pretransp_from_sections(const std::vector<mods::ImageSection>& sections, uint32_t bind_rt_rva,
                                               uint64_t runtime_base, uint64_t& out_hdr_scene_color,
                                               std::string& err) noexcept {
    CodeView cv{};
    cv.sections = &sections;
    return bind_pretransp_impl(cv, bind_rt_rva, runtime_base, out_hdr_scene_color, err);
}

bool player_hooks_bind_pretransp_from_bind_rt(uint64_t image_base, uint64_t bind_rt_fn, uint64_t& out_hdr_scene_color,
                                              std::string& err) noexcept {
    if (!image_base || bind_rt_fn < image_base || (bind_rt_fn - image_base) > UINT32_MAX) {
        err = "graphics.dlss-rr-pretransp-capture: invalid bind_hdr_scene_rt address";
        return false;
    }
    CodeView cv{};
    cv.mapped_base = reinterpret_cast<const uint8_t*>(image_base);
    return bind_pretransp_impl(cv, static_cast<uint32_t>(bind_rt_fn - image_base), image_base, out_hdr_scene_color,
                               err);
}

void player_hooks_set_hudless_targets(const HudlessCaptureTargets& targets) noexcept {
    g_hudless_display_buffers.store(targets.display_buffers, std::memory_order_release);
    g_hudless_current_idx.store(targets.current_display_buf_idx, std::memory_order_release);
    g_hudless_display_buf_count.store(targets.display_buffer_count, std::memory_order_release);
    g_hudless_rt_pools_init.store(targets.rt_pools_initialized, std::memory_order_release);
    g_hudless_hdr_output_idx.store(targets.hdr_output_idx, std::memory_order_release);
    g_hudless_hdr_adapter_idx.store(targets.hdr_adapter_idx, std::memory_order_release);
    g_hudless_hdr_table_slot.store(targets.hdr_display_table_slot, std::memory_order_release);
    g_hudless_hdr_table_base.store(targets.hdr_display_table_base, std::memory_order_release);
    g_hudless_hdr_intermediate_rt.store(targets.hdr_intermediate_rt, std::memory_order_release);
    g_hudless_hdr_peak_nits.store(targets.hdr_peak_nits, std::memory_order_release);
    g_hudless_hdr_knee_rolloff.store(targets.hdr_knee_rolloff, std::memory_order_release);
    g_hudless_hdr_black_pt.store(targets.hdr_black_pt, std::memory_order_release);
    g_hudless_hdr_paper_white_scale.store(targets.hdr_paper_white_scale, std::memory_order_release);
    g_hudless_hdr_contrast.store(targets.hdr_contrast, std::memory_order_release);
    g_hudless_hdr_pw_fraction_fn.store(targets.hdr_paper_white_fraction_fn, std::memory_order_release);
    g_hudless_hdr_xyz_to_rec2020.store(targets.hdr_xyz_to_rec2020, std::memory_order_release);
    g_hudless_resolve_failed_logged.store(false, std::memory_order_relaxed);
    g_hudless_session_loading_failed_logged.store(false, std::memory_order_relaxed);
    g_hudless_session_loading_live_logged.store(false, std::memory_order_relaxed);
}

void player_hooks_set_display_buffer_count_addr(uint64_t addr) noexcept {
    g_hudless_display_buf_count.store(addr, std::memory_order_release);
}

uint64_t player_hooks_bound_display_buffers_addr() noexcept {
    return g_hudless_display_buffers.load(std::memory_order_acquire);
}

void player_hooks_set_rr_pretransp_target(uint64_t hdr_scene_color_addr) noexcept {
    g_hdr_scene_color_addr.store(hdr_scene_color_addr, std::memory_order_release);
    g_pretransp_resolve_failed_logged.store(false, std::memory_order_relaxed);
}

void player_hooks_set_cmd_ctx_begin_fn(uint64_t fn_addr) noexcept {
    g_cmd_ctx_begin_fn.store(fn_addr, std::memory_order_release);
}

host::gfx::Image* player_hooks_resolve_grc_rt_ptr_image(void* rt) noexcept {
    return resolve_grc_rt_ptr_image(rt);
}

void* player_hooks_ensure_open_cmd_list(void* gfx_ctx) noexcept {
    if (!gfx_ctx)
        return nullptr;
    auto* ctx_bytes = static_cast<uint8_t*>(gfx_ctx);
    void* cmd_list = nullptr;
    std::memcpy(&cmd_list, ctx_bytes + 0x127c8, sizeof(cmd_list));
    if (cmd_list)
        return cmd_list;
    const uint64_t begin_fn = g_cmd_ctx_begin_fn.load(std::memory_order_acquire);
    if (!begin_fn)
        return nullptr;
    // Subrender workers (sub_1443c4370) begin each drawlist with *(gfx_ctx + 0x127c8) == nullptr and open the
    // direct ID3D12GraphicsCommandList* lazily via gfxCommandContext_Begin(gfx_ctx + 0x12780) (0x140188430).
    using CmdCtxBeginFn = void(__attribute__((ms_abi))*)(void*);
    reinterpret_cast<CmdCtxBeginFn>(begin_fn)(ctx_bytes + 0x12780);
    std::memcpy(&cmd_list, ctx_bytes + 0x127c8, sizeof(cmd_list));
    return cmd_list;
}

HudlessResolveStatus player_hooks_resolve_hudless_rt(const HudlessCaptureTargets& t, uint64_t tls_current_dl_cmd,
                                                     void*& out_rt, uint32_t* out_idx, uint32_t* out_count,
                                                     host::gfx::DlssHudlessHdrParams* out_hdr_params) noexcept {
    out_rt = nullptr;
    if (out_idx)
        *out_idx = 0;
    if (out_count)
        *out_count = 0;
    if (out_hdr_params)
        *out_hdr_params = {};
    if (!t.complete())
        return HudlessResolveStatus::UnboundTargets;

    // Replicate grcDevice_UseHdrIntermediate(0) (0x1451d7000):
    //   hdr_output_active = grcDevice_IsHdrOutputActive() != 0 (adapter output flags bit 2)
    //   rt_pools_init     = *(uint8_t*)0x14801335c == 1
    //   hdr_intermediate  = hdr_output_active && rt_pools_init && (tls_current_dl_cmd != 0)
    // where tls_current_dl_cmd is rageTls::current_dl_command (*(dlCommand**)(tls + 0x10e8), non-null while inside a
    // draw-list command). When true, PostFX_Draw (0x1417bd7f0) and UI composite (0x140125ba0) render into *0x147665c98
    // (R11G11B10_FLOAT linear pre-ACES/pre-PQ), and gfx_display_buffers[idx] is NOT written until pass 0xbf
    // (0x1408e8ec0 -> 0x142618030 -> shader 25526 PS_BlitHDRACES_8811c139). Fail closed so we never capture a stale
    // backbuffer containing old HUD or blit linear floating-point values into a PQ ST.2084 UNORM10 guide.
    uint8_t slot = 0;
    std::memcpy(&slot, reinterpret_cast<const uint8_t*>(t.hdr_display_table_slot), sizeof(slot));
    if (slot > 1u)
        return HudlessResolveStatus::HdrStateInvalid;

    bool hdr_output_active = false;
    uint32_t output_idx = 0;
    uint32_t adapter_idx = 0;
    std::memcpy(&output_idx, reinterpret_cast<const uint8_t*>(t.hdr_output_idx), sizeof(output_idx));
    std::memcpy(&adapter_idx, reinterpret_cast<const uint8_t*>(t.hdr_adapter_idx), sizeof(adapter_idx));
    const auto* tbl = reinterpret_cast<const uint8_t*>(t.hdr_display_table_base);
    uint32_t adapter_count = 0;
    std::memcpy(&adapter_count, tbl + uint64_t(slot) * 4u + 0x20u, sizeof(adapter_count));
    if (adapter_idx < adapter_count) {
        const uint8_t* adapter = nullptr;
        std::memcpy(&adapter, tbl + uint64_t(slot) * 8u + uint64_t(adapter_idx) * 8u + 0x10u, sizeof(adapter));
        if (adapter) {
            uint32_t output_count = 0;
            std::memcpy(&output_count, adapter + 0x154u, sizeof(output_count));
            if (output_idx < output_count) {
                uint8_t flags = 0;
                std::memcpy(&flags, adapter + uint64_t(output_idx) * 0x140u + 0x268u, sizeof(flags));
                hdr_output_active = ((flags & 4u) != 0u);
            }
        }
    }

    uint8_t rt_pools_init = 0;
    std::memcpy(&rt_pools_init, reinterpret_cast<const uint8_t*>(t.rt_pools_initialized), sizeof(rt_pools_init));
    if (hdr_output_active && rt_pools_init == 1u && tls_current_dl_cmd != 0u) {
        if (!out_hdr_params || !t.hdr_aces_complete())
            return HudlessResolveStatus::HdrIntermediateActive;
        void* hdr_rt = nullptr;
        std::memcpy(&hdr_rt, reinterpret_cast<const uint8_t*>(t.hdr_intermediate_rt), sizeof(hdr_rt));
        if (!hdr_rt)
            return HudlessResolveStatus::NullTarget;
        uint32_t peak_u32 = 1000u;
        std::memcpy(&peak_u32, reinterpret_cast<const uint8_t*>(t.hdr_peak_nits), sizeof(peak_u32));
        float kr[2] = {0.9f, 0.5f};
        std::memcpy(kr, reinterpret_cast<const uint8_t*>(t.hdr_knee_rolloff), sizeof(kr));
        float bp = 0.0f, pw = 1.0f, ct = 1.0f;
        std::memcpy(&bp, reinterpret_cast<const uint8_t*>(t.hdr_black_pt), sizeof(bp));
        std::memcpy(&pw, reinterpret_cast<const uint8_t*>(t.hdr_paper_white_scale), sizeof(pw));
        std::memcpy(&ct, reinterpret_cast<const uint8_t*>(t.hdr_contrast), sizeof(ct));
        // Match grcHdr_GetPaperWhiteFraction (0x1401201b0): when cached g_gfxHdrPaperWhiteFraction (0x149162c74) is
        // negative (dirty after HDR calibration change), call the getter so grcHdr_UpdateDerivedLuminance (0x1456a6ea0)
        // recomputes and returns the live fraction.
        if (ct < 0.0f && t.hdr_paper_white_fraction_fn != 0) {
            using GetPaperWhiteFractionFn = float(__attribute__((ms_abi))*)();
            ct = reinterpret_cast<GetPaperWhiteFractionFn>(t.hdr_paper_white_fraction_fn)();
        }
        float mat[9]{};
        std::memcpy(mat, reinterpret_cast<const uint8_t*>(t.hdr_xyz_to_rec2020), sizeof(mat));

        if (auto* dev = host::gfx::active_device(); dev && __builtin_expect(dev->dlss_hook_check_enabled(), 0)) {
            // Validate raw guest HDR ACES+PQ parameters BEFORE fallback clamping hides NaN/Inf/out-of-range values.
            host::gfx::DlssHudlessHdrParams raw_hp{};
            raw_hp.enabled = true;
            raw_hp.peak_nits = static_cast<float>(peak_u32);
            raw_hp.knee_ratio = kr[0];
            raw_hp.rolloff = kr[1];
            raw_hp.black_pt = bp;
            raw_hp.paper_white_scale = pw;
            raw_hp.contrast = ct;
            std::memcpy(raw_hp.xyz_to_rec2020, mat, sizeof(mat));
            raw_hp.d60_to_d65 = 1u;
            dev->check_dlss_hudless_hdr(raw_hp);
        }

        host::gfx::DlssHudlessHdrParams hp{};
        hp.enabled = true;
        if (peak_u32 >= 80u && peak_u32 <= 10000u)
            hp.peak_nits = static_cast<float>(peak_u32);
        if (std::isfinite(kr[0]) && kr[0] > 0.0f && kr[0] < 1.0f)
            hp.knee_ratio = kr[0];
        if (std::isfinite(kr[1]) && kr[1] >= 0.0f)
            hp.rolloff = kr[1];
        if (std::isfinite(bp))
            hp.black_pt = bp;
        if (std::isfinite(pw) && pw > 0.0f)
            hp.paper_white_scale = pw;
        if (std::isfinite(ct) && ct > 0.0f)
            hp.contrast = ct;
        float msum = 0.0f;
        for (int k = 0; k < 9; ++k)
            msum += std::fabs(mat[k]);
        if (std::isfinite(msum) && msum > 0.1f)
            std::memcpy(hp.xyz_to_rec2020, mat, sizeof(mat));
        hp.d60_to_d65 = 1u;
        *out_hdr_params = hp;
        out_rt = hdr_rt;
        return HudlessResolveStatus::OkHdrIntermediate;
    }

    void* const* bufs = nullptr;
    std::memcpy(&bufs, reinterpret_cast<const uint8_t*>(t.display_buffers), sizeof(bufs));
    uint32_t idx = 0;
    std::memcpy(&idx, reinterpret_cast<const uint8_t*>(t.current_display_buf_idx), sizeof(idx));
    uint32_t count = 0;
    std::memcpy(&count, reinterpret_cast<const uint8_t*>(t.display_buffer_count), sizeof(count));
    if (out_idx)
        *out_idx = idx;
    if (out_count)
        *out_count = count;
    if (!bufs || count == 0u || count > 8u || idx >= count)
        return HudlessResolveStatus::OutOfBounds;

    void* rt = nullptr;
    std::memcpy(&rt, reinterpret_cast<const uint8_t*>(bufs) + uint64_t(idx) * sizeof(void*), sizeof(rt));
    if (!rt)
        return HudlessResolveStatus::NullTarget;
    out_rt = rt;
    return HudlessResolveStatus::Ok;
}

void player_hooks_on_hudless_capture(void* gfx_ctx, uint64_t tls_current_dl_cmd) noexcept {
    const bool do_nr = host::gfx::dlss_nr_active();
    const bool do_fg = hudless_fg_active();
    if (!gfx_ctx || (!do_nr && !do_fg))
        return;
    // The game reached its pre-HUD pass: a chance for DLSS NR whatever happens below (gfx/feature_check.h).
    if (do_nr)
        if (auto* dev = host::gfx::active_device())
            dev->feature_use().nr_chances.fetch_add(1, std::memory_order_relaxed);

    // Resolve targets before lazily opening a command list so fail-closed/unready paths never touch guest context.
    const HudlessCaptureTargets targets = load_hudless_targets();
    void* rt = nullptr;
    uint32_t idx = 0;
    uint32_t count = 0;
    host::gfx::DlssHudlessHdrParams hdr_params{};
    const HudlessResolveStatus status =
        player_hooks_resolve_hudless_rt(targets, tls_current_dl_cmd, rt, &idx, &count, &hdr_params);
    if (status != HudlessResolveStatus::Ok && status != HudlessResolveStatus::OkHdrIntermediate) {
        if (!g_hudless_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=hudless_resolve reason=%s idx=%u count=%u", hudless_status_reason(status), idx,
                 count);
        }
        note_hudless_drop_if_checking(hudless_status_reason(status));
        return;
    }
    host::gfx::Image* img = hudless_resolve_image(rt);
    if (!img) {
        if (!g_hudless_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=hudless_resolve reason=null_image idx=%u count=%u", idx, count);
        }
        note_hudless_drop_if_checking("drop_null_image");
        return;
    }
    void* cmd_list = player_hooks_ensure_open_cmd_list(gfx_ctx);
    if (!cmd_list) {
        if (!g_hudless_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=hudless_resolve reason=null_cmd_list idx=%u count=%u", idx, count);
        }
        note_hudless_drop_if_checking("drop_null_cmd_list");
        return;
    }
    const host::gfx::DlssHudlessHdrParams* hdr_ptr =
        (status == HudlessResolveStatus::OkHdrIntermediate) ? &hdr_params : nullptr;
    // Run DLSS 5 Neural Rendering FIRST (post-tonemap, pre-HUD) so the subsequent DLSS-FG HUD-less capture records
    // the neural-rendered scene and CHud_Draw composites crisp HUD/UI strictly on top of it.
    if (do_nr) {
        if (!host::gfx::record_dlss_nr_evaluate(cmd_list, img, hdr_ptr)) {
            if (!g_hudless_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
                DIAG(gpu_dlss_failed, "type=nr_record reason=record_failed idx=%u count=%u", idx, count);
            }
        }
    }
    if (do_fg) {
        if (!hudless_record_capture(cmd_list, img, hdr_ptr)) {
            if (!g_hudless_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
                DIAG(gpu_dlss_failed, "type=hudless_resolve reason=record_failed idx=%u count=%u", idx, count);
            }
            note_hudless_drop_if_checking("drop_record_failed");
        }
    }
}

bool player_hooks_is_session_loading_postfx_tls(uint64_t tls_current_dl_cmd, uint32_t session_mode) noexcept {
    // CRenderer_DrawSessionLoading (0x144fd1b20) runs directly from the loading callback (outside draw-list execution,
    // so rageTls::current_dl_command at +0x10e8 == 0) and invokes PostFX_Draw(-1) at 0x144fd1ef7 iff
    // g_CLoadingScreens_SessionMode == 5.
    return session_mode == 5u && tls_current_dl_cmd == 0u;
}

bool player_hooks_is_session_loading_postfx_context() noexcept {
    auto* gt = host::GuestThread::current();
    if (!gt || !gt->teb() || !gt->teb()->tls_array)
        return false;
    const auto* rage_tls = static_cast<const uint8_t*>(gt->teb()->tls_array[0]);
    if (!rage_tls)
        return false;
    uint64_t tls_dl_cmd = 0;
    std::memcpy(&tls_dl_cmd, rage_tls + 0x10e8, sizeof(tls_dl_cmd));
    if (tls_dl_cmd != 0u)
        return false;
    const uint64_t base = g_rr_game_base.load(std::memory_order_acquire);
    if (!base)
        return false;
    uint32_t session_mode = 0;
    std::memcpy(&session_mode, reinterpret_cast<const uint8_t*>(base + kRvaSessionLoadingMode), sizeof(session_mode));
    return player_hooks_is_session_loading_postfx_tls(tls_dl_cmd, session_mode);
}

bool player_hooks_session_loading_screen() noexcept {
    const uint64_t base = g_rr_game_base.load(std::memory_order_acquire);
    if (!base)
        return false;
    uint32_t session_mode = 0;
    std::memcpy(&session_mode, reinterpret_cast<const uint8_t*>(base + kRvaSessionLoadingMode), sizeof(session_mode));
    return session_mode == 5u;
}

bool player_hooks_on_session_loading_postfx_hudless_capture(void* gfx_ctx, uint32_t session_mode,
                                                            uint64_t tls_current_dl_cmd) noexcept {
    if (!gfx_ctx || !hudless_fg_active())
        return false;
    if (session_mode != 5u)
        return false;

    const HudlessCaptureTargets targets = load_hudless_targets();
    void* rt = nullptr;
    uint32_t idx = 0;
    uint32_t count = 0;
    host::gfx::DlssHudlessHdrParams hdr_params{};
    const HudlessResolveStatus status =
        player_hooks_resolve_hudless_rt(targets, tls_current_dl_cmd, rt, &idx, &count, &hdr_params);
    if (status != HudlessResolveStatus::Ok && status != HudlessResolveStatus::OkHdrIntermediate) {
        if (!g_hudless_session_loading_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=hudless_session_loading_resolve reason=%s session_mode=%u idx=%u count=%u",
                 hudless_status_reason(status), session_mode, idx, count);
        }
        note_hudless_drop_if_checking(hudless_status_reason(status));
        return false;
    }
    host::gfx::Image* img = hudless_resolve_image(rt);
    if (!img) {
        if (!g_hudless_session_loading_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed,
                 "type=hudless_session_loading_resolve reason=null_image session_mode=%u idx=%u count=%u", session_mode,
                 idx, count);
        }
        note_hudless_drop_if_checking("drop_null_image");
        return false;
    }
    void* cmd_list = player_hooks_ensure_open_cmd_list(gfx_ctx);
    if (!cmd_list) {
        if (!g_hudless_session_loading_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed,
                 "type=hudless_session_loading_resolve reason=null_cmd_list session_mode=%u idx=%u count=%u",
                 session_mode, idx, count);
        }
        note_hudless_drop_if_checking("drop_null_cmd_list");
        return false;
    }
    const host::gfx::DlssHudlessHdrParams* hdr_ptr =
        status == HudlessResolveStatus::OkHdrIntermediate ? &hdr_params : nullptr;
    if (!hudless_record_capture(cmd_list, img, hdr_ptr)) {
        if (!g_hudless_session_loading_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed,
                 "type=hudless_session_loading_resolve reason=record_failed session_mode=%u idx=%u count=%u",
                 session_mode, idx, count);
        }
        note_hudless_drop_if_checking("drop_record_failed");
        return false;
    }
    if (!g_hudless_session_loading_live_logged.exchange(true, std::memory_order_relaxed)) {
        DIAG(gpu_dlss_status, "what=hudless_session_loading_live hdr=%d idx=%u", int(hdr_ptr != nullptr), idx);
    }
    return true;
}

void player_hooks_on_rr_pretransp_capture(void* gfx_ctx) noexcept {
    if (!gfx_ctx || !host::gfx::dlss_rr_active())
        return;
    const uint64_t hdr_addr = g_hdr_scene_color_addr.load(std::memory_order_acquire);
    if (!hdr_addr) {
        if (!g_pretransp_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=pretransp_resolve reason=unbound_target");
        }
        note_rr_pretransp_drop_if_checking("drop_unbound_target");
        return;
    }
    void* rt = nullptr;
    std::memcpy(&rt, reinterpret_cast<const uint8_t*>(hdr_addr), sizeof(rt));
    host::gfx::Image* img = resolve_grc_rt_ptr_image(rt);
    if (!img) {
        if (!g_pretransp_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=pretransp_resolve reason=%s", rt ? "null_image" : "null_rt");
        }
        note_rr_pretransp_drop_if_checking(rt ? "drop_null_image" : "drop_null_rt");
        return;
    }
    void* cmd_list = player_hooks_ensure_open_cmd_list(gfx_ctx);
    if (!cmd_list) {
        if (!g_pretransp_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=pretransp_resolve reason=null_cmd_list");
        }
        note_rr_pretransp_drop_if_checking("drop_null_cmd_list");
        return;
    }
    if (!host::gfx::record_dlss_rr_pre_transp_capture(cmd_list, img)) {
        if (!g_pretransp_resolve_failed_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_dlss_failed, "type=pretransp_resolve reason=record_failed");
        }
        note_rr_pretransp_drop_if_checking("drop_record_failed");
    }
}

void player_hooks_configure_camera(const PlayerCameraConfig& cfg) noexcept {
    g_ultrawide_aspect.store(cfg.ultrawide_aspect, std::memory_order_release);
    g_fov_override_deg.store(cfg.fov_override_deg, std::memory_order_release);
    g_fov_scale.store(cfg.fov_scale, std::memory_order_release);
}

void player_hooks_set_reflex_interval_us(uint32_t min_interval_us) noexcept {
    g_reflex_interval_us.store(min_interval_us, std::memory_order_release);
}

void player_hooks_on_frame_trace_mark(uint64_t game_frame_id, uint32_t phase) noexcept {
    if (game_frame_id == ~0ull)
        return;
    auto* dev = host::gfx::active_device();
    auto* pacing = host::gfx::active_pacing();
    if (dev && dev->anti_lag().active()) {
        // The simulation start is the fallback when the title skipped its pace wait.
        if (phase == 0x0bu || phase == 1u) dev->anti_lag().input(game_frame_id);
        if (phase == 3u) dev->anti_lag().render(game_frame_id);
    }
    const bool reflex_active = dev && dev->low_latency().active();
    // vkx's own q0 pacer (gfx/q0_pacer.h), chosen only where Reflex is not active. Like the driver's INPUT above, the
    // simulation start is the fallback when the title skipped its pace wait; input() runs once per frame id.
    const bool q0_paced = !reflex_active && dev && dev->q0_pacer().active();
    if (q0_paced && phase == 1u)
        dev->q0_pacer().input(game_frame_id, /*fallback=*/true);
    if (phase == 0x0bu) { // gfxFrameTrace_PaceWait (0x1409ef0f0): simulation-origin pacing slot (+0x80..+0x88)
        host::gfx::xs_detail::diag_maybe_inject_stall(); // DIAGNOSTIC (perf-frametime)
        if (reflex_active) {
            const bool fg_active = pacing && pacing->fg_multi_frame_count() > 0u;
            uint32_t min_interval_us = (!fg_active && pacing) ? pacing->sim_origin_interval_us() : 0u;
            if (!fg_active && min_interval_us == 0u)
                min_interval_us = g_reflex_interval_us.load(std::memory_order_acquire);
            const bool reflex_paced = dev->low_latency().on_game_pace_wait(game_frame_id, min_interval_us);
            if (fg_active) {
                // VK_NV_low_latency2's minimumIntervalUs gates consecutive vkQueuePresentKHR calls, which multiplies
                // across DLSS FG/MFG out-of-band presents (e.g. quantizing 48 base FPS -> 24 base FPS at 144 Hz FG-3x).
                // Keep Reflex sleep with min_interval_us=0 for GPU queue low latency and enforce the real-frame cap on
                // the host pacing clock instead.
                pacing->pace_sim_origin(game_frame_id);
            } else if (reflex_paced && pacing) {
                pacing->note_sim_origin_paced(game_frame_id);
            }
        } else {
            // The q0 pacer's sleep holds only for GPU queue latency, as Reflex's does with min_interval_us=0 under
            // frame generation: the frame-rate cap stays with the host pacing clock just after. Its deadline is
            // absolute (cadence grid or display deadline), so the two sleeps end at the later of the two deadlines
            // and never add up. With or without frame generation.
            if (q0_paced)
                dev->q0_pacer().input(game_frame_id);
            if (pacing)
                pacing->pace_sim_origin(game_frame_id);
        }
        return;
    }
    if (!reflex_active)
        return;
    auto& ll = dev->low_latency();
    switch (phase) {
    case 1u: // appFsm_State3Frame (0x140812691): simulation start
        ll.on_game_sim_start(game_frame_id);
        break;
    case 2u: // appFsm_State3Frame (0x1408126b8): handoff after renderThread_SyncFrame (includes sync wait)
        ll.on_game_sim_end(game_frame_id);
        break;
    case 3u: // grcDevice_BeginFrame (0x142484028): render-submit start
        ll.on_game_render_begin(game_frame_id);
        break;
    case 8u: // grcDevice_PreparePresent (0x1424847e9): end of render recording, BEFORE EnqueuePresent &
             // grcGpuSubmit_RetireOlderFrame so RENDERSUBMIT_END excludes GPU retire wait and precedes PRESENT_START
    case 4u: // grcDevice_EndFrame (0x140c9e60f): idempotent fallback if phase 8 did not run
        ll.on_game_render_end(game_frame_id);
        break;
    default:
        break;
    }
}

bool player_hooks_adjust_perspective_pre(const float* vp, float& io_fov_deg, float& io_aspect, float /*near_clip*/,
                                         float /*far_clip*/, uint64_t caller_retaddr) noexcept {
    if (!vp || !std::isfinite(io_fov_deg))
        return false;
    // Filter strictly to the active main gameplay viewport (&g_gameViewport->grc_viewport at +0x10,
    // CViewport_GetGrcViewport 0x144e3bfa0) whenever g_gameViewport is bound. Auxiliary callers sharing
    // grcViewport_Perspective (mirror reflections, ped/studio shots, frontend/map, culling, anim-scene streaming)
    // must neither have their projection mutated nor overwrite the DLSS camera snapshot.
    const uint64_t gv_slot = g_game_viewport_ptr.load(std::memory_order_acquire);
    const bool known_game_vp = (gv_slot != 0);
    if (known_game_vp) {
        const uint8_t* game_vp = nullptr;
        std::memcpy(&game_vp, reinterpret_cast<const uint8_t*>(gv_slot), sizeof(game_vp));
        if (!game_vp || reinterpret_cast<const uint8_t*>(vp) != game_vp + 0x10)
            return false;
    }

    // grcViewport layout verified via native/x (0x1451d15d0 / 0x144fa2370 / 0x1451d1b40):
    //   +0x040 (float[16]): WorldToView
    //   +0x080 (float[16]): ViewToClip (written AFTER entry inside grcViewport_RebuildPerspective at 0x144fa2439)
    //   +0x6d0..+0x6dc:     near_clip, far_clip, fov_y_deg, aspect
    //   +0x714 (uint8_t):   projection_mode (1 = GRC_VIEWPORT_PERSPECTIVE, written at 0x1451d15f0)
    //   +0x720 (float[2]):  window width, height
    // When g_gameViewport is bound, ALWAYS return true so the post-rebuild hook latches narrow scope zooms (<10 deg),
    // wide projections (>115 deg), square targets, or small windows instead of leaving DLSS on stale pre-zoom
    // matrices; apply the FOV/aspect/window heuristics ONLY to gate the ultrawide/FOV adjustments.
    float win_w = 0.0f, win_h = 0.0f;
    std::memcpy(&win_w, reinterpret_cast<const uint8_t*>(vp) + 0x720, sizeof(win_w));
    std::memcpy(&win_h, reinterpret_cast<const uint8_t*>(vp) + 0x724, sizeof(win_h));
    const bool valid_win = std::isfinite(win_w) && std::isfinite(win_h) && win_w >= 640.0f && win_h >= 360.0f;
    const float win_aspect = valid_win ? (win_w / win_h) : 0.0f;
    const bool allow_adjust = valid_win && win_aspect >= 1.25f &&
                              !(io_aspect > 0.0f && std::fabs(io_aspect - 1.0f) < 0.02f) && io_fov_deg >= 10.0f &&
                              io_fov_deg <= 115.0f;
    if (!allow_adjust)
        return known_game_vp;

    // 1. Native Ultrawide (21:9 / 32:9): when the game passes a hardcoded 16:9 aspect (1.75..1.80) on a wider display
    //    viewport, expand aspect to the true display aspect (Hor+) instead of stretching horizontally.
    if (g_ultrawide_aspect.load(std::memory_order_acquire) && (win_aspect > 1.85f || win_aspect == 1.5f)) {
        if (io_aspect >= 1.74f && io_aspect <= 1.82f) {
            io_aspect = win_aspect;
        }
    }

    // 2. Custom Camera FOV (--fov or --fov-scale):
    //    CViewport_RebuildPerspective (0x145b6d93b..0x145b6d96e) feeds the viewport's already-stored vp->fov_y_deg
    //    (+0x6d8) back into grcViewport_Perspective. Skip re-applying FOV overrides/scaling when called from that
    //    rebuild site so --fov-scale never compounds across rebuilds.
    const uint64_t rebuild_ret = g_viewport_rebuild_return_pc.load(std::memory_order_acquire);
    const bool from_rebuild = (rebuild_ret != 0 && caller_retaddr == rebuild_ret);
    if (!from_rebuild) {
        // When overriding base FOV (--fov), scale zoomed/ADS shots (<44 deg) proportionally relative to the title's ~50 deg
        // default vertical FOV so sniper/ADS zoom stays natural instead of snapping out to hipfire FOV.
        const float override_deg = g_fov_override_deg.load(std::memory_order_acquire);
        const float scale = g_fov_scale.load(std::memory_order_acquire);
        if (override_deg >= 30.0f && override_deg <= 120.0f) {
            constexpr float kStockBaseFovDeg = 50.0f;
            if (io_fov_deg < 44.0f) {
                io_fov_deg = std::clamp(io_fov_deg * (override_deg / kStockBaseFovDeg), 12.0f, 120.0f);
            } else {
                io_fov_deg = override_deg;
            }
        } else if (std::fabs(scale - 1.0f) > 1e-4f) {
            io_fov_deg = std::clamp(io_fov_deg * scale, 15.0f, 120.0f);
        }
    }
    return true;
}

bool player_hooks_read_grc_viewport_camera(const void* vp, host::gfx::CameraMatricesSnapshot& out) noexcept {
    out = {};
    if (!vp)
        return false;
    const auto* bytes = static_cast<const uint8_t*>(vp);
    uint8_t proj_mode = 0;
    std::memcpy(&proj_mode, bytes + 0x714, sizeof(proj_mode));
    if (proj_mode != 1u) // GRC_VIEWPORT_PERSPECTIVE (0x1451d15f0 / 0x144e6c0a2)
        return false;
    std::memcpy(out.world_to_view, bytes + 0x40, sizeof(out.world_to_view));
    std::memcpy(out.view_to_clip, bytes + 0x80, sizeof(out.view_to_clip));
    std::memcpy(&out.near_clip, bytes + 0x6d0, sizeof(out.near_clip));
    std::memcpy(&out.far_clip, bytes + 0x6d4, sizeof(out.far_clip));
    std::memcpy(&out.fov_y_deg, bytes + 0x6d8, sizeof(out.fov_y_deg));
    std::memcpy(&out.aspect, bytes + 0x6dc, sizeof(out.aspect));
    std::memcpy(out.normalized_jitter, bytes + 0x708, sizeof(out.normalized_jitter));
    out.has_normalized_jitter = std::isfinite(out.normalized_jitter[0]) && std::isfinite(out.normalized_jitter[1]);
    if (!out.has_normalized_jitter) {
        out.normalized_jitter[0] = 0.0f;
        out.normalized_jitter[1] = 0.0f;
    }
    if (!std::isfinite(out.fov_y_deg) || !std::isfinite(out.aspect) || out.fov_y_deg <= 0.0f ||
        out.fov_y_deg >= 180.0f || out.aspect <= 0.0f) {
        out = {};
        return false;
    }
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(out.world_to_view[i]) || !std::isfinite(out.view_to_clip[i])) {
            out = {};
            return false;
        }
    }
    out.valid = true;
    return true;
}

bool player_hooks_read_current_guest_viewport_camera(host::gfx::CameraMatricesSnapshot& out) noexcept {
    out = {};
    auto* gt = host::GuestThread::current();
    if (!gt || !gt->teb() || !gt->teb()->tls_array)
        return false;
    const auto* rage_tls = static_cast<const uint8_t*>(gt->teb()->tls_array[0]);
    if (!rage_tls)
        return false;
    const void* vp = nullptr;
    std::memcpy(&vp, rage_tls + 0x12b8, sizeof(vp));
    return player_hooks_read_grc_viewport_camera(vp, out);
}

void player_hooks_latch_perspective_post(const float* vp) noexcept {
    if (!vp)
        return;
    // Latch live WorldToView + freshly rebuilt ViewToClip matrices AFTER grcViewport_RebuildPerspective (0x144fa2439)
    // has updated vp+0x80 and vp+0x6d0..+0x6dc.
    const auto sink = g_camera_matrices_sink_for_test.load(std::memory_order_acquire);
    auto* dev = sink ? nullptr : host::gfx::active_device();
    if (!sink && !dev)
        return;
    const auto* bytes = reinterpret_cast<const uint8_t*>(vp);
    float w2v[16], v2c[16];
    float near_clip = 0.0f, far_clip = 0.0f, fov_y_deg = 0.0f, aspect = 0.0f;
    std::memcpy(w2v, bytes + 0x40, sizeof(w2v));
    std::memcpy(v2c, bytes + 0x80, sizeof(v2c));
    std::memcpy(&near_clip, bytes + 0x6d0, sizeof(near_clip));
    std::memcpy(&far_clip, bytes + 0x6d4, sizeof(far_clip));
    std::memcpy(&fov_y_deg, bytes + 0x6d8, sizeof(fov_y_deg));
    std::memcpy(&aspect, bytes + 0x6dc, sizeof(aspect));
    if (sink) {
        sink(w2v, v2c, fov_y_deg, aspect, near_clip, far_clip);
    } else {
        dev->update_camera_matrices(w2v, v2c, fov_y_deg, aspect, near_clip, far_clip);
        // Publish row-major WorldToClip = WorldToView * ViewToClip for Luau ui.world_to_screen().
        float w2c[16];
        bool finite = true;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float v = w2v[r * 4 + 0] * v2c[0 * 4 + c] + w2v[r * 4 + 1] * v2c[1 * 4 + c] +
                                w2v[r * 4 + 2] * v2c[2 * 4 + c] + w2v[r * 4 + 3] * v2c[3 * 4 + c];
                w2c[r * 4 + c] = v;
                finite = finite && std::isfinite(v);
            }
        }
        if (finite)
            mod_runtime_publish_camera_view_proj(w2c);
    }
}

void player_hooks_adjust_perspective(const float* vp, float& io_fov_deg, float& io_aspect, float near_clip,
                                     float far_clip) noexcept {
    (void)player_hooks_adjust_perspective_pre(vp, io_fov_deg, io_aspect, near_clip, far_clip, 0);
}

void player_hooks_set_viewport_targets_for_test(uint64_t game_viewport_ptr, uint64_t rebuild_return_pc) noexcept {
    g_game_viewport_ptr.store(game_viewport_ptr, std::memory_order_release);
    g_viewport_rebuild_return_pc.store(rebuild_return_pc, std::memory_order_release);
}

void player_hooks_set_camera_matrices_sink_for_test(PlayerCameraMatricesSink sink) noexcept {
    g_camera_matrices_sink_for_test.store(sink, std::memory_order_release);
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_reflex_trace_dispatch(uint64_t game_frame_id, uint32_t phase) {
    player_hooks_on_frame_trace_mark(game_frame_id, phase);
}

// Whole-function ms_abi replacement for grcViewport::Perspective (0x1451d15d0..0x1451d16ad, read).
extern "C" __attribute__((noinline, ms_abi, visibility("hidden"), used)) void
host_player_viewport_perspective(uint8_t* vp, float fov_y_deg, float aspect, float near_clip, float far_clip,
                                 uint8_t preserve_base) noexcept {
    if (!vp)
        return;
    const uint64_t caller_retaddr = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const bool should_latch = player_hooks_adjust_perspective_pre(reinterpret_cast<const float*>(vp), fov_y_deg, aspect,
                                                                  near_clip, far_clip, caller_retaddr);

    vp[0x714] = 1u;
    std::memcpy(vp + 0x6d0, &near_clip, sizeof(near_clip));
    std::memcpy(vp + 0x6d4, &far_clip, sizeof(far_clip));
    if (aspect == 0.0f) {
        float m200 = 0.0f;
        float m214 = 0.0f;
        std::memcpy(&m200, vp + 0x200, sizeof(m200));
        std::memcpy(&m214, vp + 0x214, sizeof(m214));
        aspect = std::trunc(std::fma(2.0f, m200, 0.5f)) / std::trunc(std::fma(-2.0f, m214, 0.5f));
    }
    std::memcpy(vp + 0x6dc, &aspect, sizeof(aspect));
    std::memcpy(vp + 0x6d8, &fov_y_deg, sizeof(fov_y_deg));
    if (preserve_base == 0u) {
        std::memcpy(vp + 0x6e0, &near_clip, sizeof(near_clip));
        std::memcpy(vp + 0x6e4, &far_clip, sizeof(far_clip));
        std::memcpy(vp + 0x6e8, &fov_y_deg, sizeof(fov_y_deg));
        std::memcpy(vp + 0x6ec, &aspect, sizeof(aspect));
    }
    const float tan_half_y = std::tan(fov_y_deg * std::bit_cast<float>(0x3c0efa35u));
    const float tan_half_x = aspect * tan_half_y;
    std::memcpy(vp + 0x6f4, &tan_half_y, sizeof(tan_half_y));
    std::memcpy(vp + 0x6f0, &tan_half_x, sizeof(tan_half_x));

    using RebuildPerspectiveFn = void(__attribute__((ms_abi))*)(void* vp);
    if (const uint64_t rebuild_fn = g_viewport_rebuild_perspective_fn.load(std::memory_order_acquire))
        reinterpret_cast<RebuildPerspectiveFn>(rebuild_fn)(vp);

    if (should_latch)
        player_hooks_latch_perspective_post(reinterpret_cast<const float*>(vp));
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_rr_capture_dispatch(void* gfx_ctx, const void* tls_current_vp) {
    player_hooks_on_rr_capture(gfx_ctx, tls_current_vp);
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_hudless_capture_dispatch(void* gfx_ctx, uint64_t tls_current_dl_cmd) {
    player_hooks_on_hudless_capture(gfx_ctx, tls_current_dl_cmd);
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_session_loading_postfx_post(void* gfx_ctx, uint32_t session_mode) noexcept {
    uint64_t tls_dl_cmd = 0;
    if (auto* gt = host::GuestThread::current(); gt && gt->teb() && gt->teb()->tls_array) {
        if (const auto* rage_tls = static_cast<const uint8_t*>(gt->teb()->tls_array[0]))
            std::memcpy(&tls_dl_cmd, rage_tls + 0x10e8, sizeof(tls_dl_cmd));
    }
    (void)player_hooks_on_session_loading_postfx_hudless_capture(gfx_ctx, session_mode, tls_dl_cmd);
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_rr_pretransp_capture_dispatch(void* gfx_ctx) {
    player_hooks_on_rr_pretransp_capture(gfx_ctx);
}

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_player_blocking_fence_wait_dispatch(const std::atomic<uint64_t>* word, uint64_t target, uint64_t cb_ctx,
                                         uint64_t cb_fn, uint64_t default_cb_fn, uint32_t from_spin_site) noexcept {
    if (from_spin_site)
        diag::phases::on_fence_wait();
    if (!word)
        return;
    const bool use_default = (cb_ctx == 0 && cb_fn == default_cb_fn && default_cb_fn != 0);
    if (!use_default) {
        const uint64_t site = from_spin_site ? g_fence_wait_spin_site.load(std::memory_order_acquire)
                                             : g_fence_wait_sleep1_site.load(std::memory_order_acquire);
        char what[256];
        std::snprintf(what, sizeof what,
                      "blocking GPU-fence wait callee sysIpc_WaitValueMwaitx (%s site 0x%" PRIx64
                      ") called with unsupported custom predicate cb_fn=0x%" PRIx64 " cb_ctx=0x%" PRIx64
                      " (expected default grcGpuSubmit_FenceValueReached 0x%" PRIx64 ")",
                      from_spin_site ? "spin" : "sleep1", site, cb_fn, cb_ctx, default_cb_fn);
        host::app::loud_stop(host::kUnimplementedExitCode, what, nullptr, true);
    }
    (void)host::gfx::fence_wake_table().wait_reached(word, target, host::gfx::kDefaultGpuFenceWaitTimeoutNs);
}

extern "C" __attribute__((visibility("hidden"))) uint64_t host_fence_wait_spin_watchdog = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_fence_wait_spin_loop_head = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_fence_wait_sleep1_watchdog = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_fence_wait_sleep1_resume = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_fence_wait_default_predicate = 0;
extern "C" void host_fence_wait_spin_stub();
extern "C" void host_fence_wait_sleep1_stub();

extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_reflex_trace_return = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_rr_capture_return = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_hudless_capture_return = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_session_loading_postfx_draw = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_session_loading_postfx_resume = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_rr_pretransp_capture_return = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_rr_pretransp_has_coronas = 0;
extern "C" __attribute__((visibility("hidden"))) uint64_t host_player_rr_pretransp_skip_coronas = 0;
extern "C" void host_player_reflex_trace_stub();
extern "C" void host_player_rr_capture_stub();
extern "C" void host_player_hudless_capture_stub();
extern "C" void host_player_session_loading_postfx_stub();
extern "C" void host_player_rr_pretransp_capture_stub();

// The assembly trampolines (including host_player_session_loading_postfx_stub) live in player_hooks_stubs.S
// (portable ELF + COFF via os/asm.h).

void* player_hooks_reflex_trace_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_reflex_trace_stub);
}

bool player_hooks_on_reflex_trace_applied(const PatchSite& p, std::string&) {
    host_player_reflex_trace_return = p.resume;
    return true;
}

void* player_hooks_viewport_perspective_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_viewport_perspective);
}

bool player_hooks_on_viewport_perspective_applied(const PatchSite& p, std::string& err) {
    uint64_t game_vp_ptr = 0, rebuild_ret = 0, rebuild_fn = 0;
    if (!p.target("game_viewport", game_vp_ptr, err) || !p.target("rebuild_return", rebuild_ret, err) ||
        !p.target("rebuild_perspective", rebuild_fn, err))
        return false;
    g_game_viewport_ptr.store(game_vp_ptr, std::memory_order_release);
    g_viewport_rebuild_return_pc.store(rebuild_ret, std::memory_order_release);
    g_viewport_rebuild_perspective_fn.store(rebuild_fn, std::memory_order_release);
    return true;
}

void player_hooks_set_viewport_rebuild_fn_for_test(uint64_t rebuild_fn) noexcept {
    g_viewport_rebuild_perspective_fn.store(rebuild_fn, std::memory_order_release);
}

void player_hooks_set_pretransp_stub_targets_for_test(uint64_t has_coronas_fn, uint64_t skip_coronas_addr,
                                                      uint64_t resume_addr) noexcept {
    host_player_rr_pretransp_has_coronas = has_coronas_fn;
    host_player_rr_pretransp_skip_coronas = skip_coronas_addr;
    host_player_rr_pretransp_capture_return = resume_addr;
}

void* player_hooks_rr_capture_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_rr_capture_stub);
}

bool player_hooks_on_rr_capture_applied(const PatchSite& p, std::string&) {
    host_player_rr_capture_return = p.resume;
    return true;
}

void* player_hooks_hudless_capture_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_hudless_capture_stub);
}

bool player_hooks_on_hudless_capture_applied(const PatchSite& p, std::string& err) {
    uint64_t composite_fn = 0;
    if (!p.target("display_composite", composite_fn, err))
        return false;
    uint64_t cmd_ctx_begin_fn = 0;
    if (!p.target("cmd_ctx_begin", cmd_ctx_begin_fn, err))
        return false;
    HudlessCaptureTargets t{};
    if (!player_hooks_bind_hudless_from_composite(p.image_base, composite_fn, t, err))
        return false;
    // Preserve any display_buffer_count address already bound by view.cpp.
    t.display_buffer_count = g_hudless_display_buf_count.load(std::memory_order_acquire);
    player_hooks_set_hudless_targets(t);
    player_hooks_set_cmd_ctx_begin_fn(cmd_ctx_begin_fn);
    host_player_hudless_capture_return = p.resume;
    return true;
}

void* player_hooks_session_loading_hudless_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_session_loading_postfx_stub);
}

bool player_hooks_on_session_loading_hudless_applied(const PatchSite& p, std::string& err) {
    uint64_t postfx_draw = 0;
    uint64_t after_postfx = 0;
    if (!p.target("postfx_draw", postfx_draw, err) || !p.target("after_postfx", after_postfx, err))
        return false;
    host_player_session_loading_postfx_draw = postfx_draw;
    host_player_session_loading_postfx_resume = after_postfx;
    return true;
}

void* player_hooks_rr_pretransp_capture_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_rr_pretransp_capture_stub);
}

bool player_hooks_on_rr_pretransp_capture_applied(const PatchSite& p, std::string& err) {
    uint64_t has_coronas_fn = 0, skip_coronas_addr = 0, bind_rt_fn = 0, cmd_ctx_begin_fn = 0;
    if (!p.target("has_coronas", has_coronas_fn, err) || !p.target("skip_coronas", skip_coronas_addr, err) ||
        !p.target("bind_hdr_scene_rt", bind_rt_fn, err) || !p.target("cmd_ctx_begin", cmd_ctx_begin_fn, err))
        return false;
    uint64_t hdr_scene_color_addr = 0;
    if (!player_hooks_bind_pretransp_from_bind_rt(p.image_base, bind_rt_fn, hdr_scene_color_addr, err))
        return false;
    player_hooks_set_rr_pretransp_target(hdr_scene_color_addr);
    if (!g_cmd_ctx_begin_fn.load(std::memory_order_acquire))
        player_hooks_set_cmd_ctx_begin_fn(cmd_ctx_begin_fn);
    host_player_rr_pretransp_has_coronas = has_coronas_fn;
    host_player_rr_pretransp_skip_coronas = skip_coronas_addr;
    host_player_rr_pretransp_capture_return = p.resume;
    return true;
}

void* player_hooks_blocking_fence_wait_spin_entry() noexcept {
    guest_hook_configure();
    return reinterpret_cast<void*>(&host_fence_wait_spin_stub);
}

bool player_hooks_on_blocking_fence_wait_spin_applied(const PatchSite& p, std::string& err) {
    uint64_t watchdog = 0, loop_head = 0;
    if (!p.target("watchdog_poll", watchdog, err) || !p.target("loop_head", loop_head, err))
        return false;
    guest_hook_configure();
    g_fence_wait_spin_site.store(p.site, std::memory_order_release);
    host_fence_wait_spin_watchdog = watchdog;
    host_fence_wait_spin_loop_head = loop_head;
    return true;
}

void* player_hooks_blocking_fence_wait_sleep1_entry() noexcept {
    guest_hook_configure();
    return reinterpret_cast<void*>(&host_fence_wait_sleep1_stub);
}

bool player_hooks_on_blocking_fence_wait_sleep1_applied(const PatchSite& p, std::string& err) {
    uint64_t watchdog = 0, default_pred = 0;
    if (!p.target("watchdog_poll", watchdog, err) || !p.target("default_predicate", default_pred, err))
        return false;
    guest_hook_configure();
    g_fence_wait_sleep1_site.store(p.site, std::memory_order_release);
    host_fence_wait_sleep1_watchdog = watchdog;
    host_fence_wait_default_predicate = default_pred;
    host_fence_wait_sleep1_resume = p.resume;
    return true;
}

// -----------------------------------------------------------------------------
// 7. CWaterSimulation 30 Hz ring-locked PDE gates & incremental grid scroll
//    (0x140aa2a8c, 0x140aa3f0b, 0x14005a76e)
// -----------------------------------------------------------------------------
namespace {

struct WaterSimSlot {
    const void* sim = nullptr;
    uint32_t last_grid_flags = 0;
    uint32_t last_wave_cursor = 0;
    uint64_t last_grid_origin_xy = 0;
    uint64_t last_wave_origin_xy = 0;
    bool has_grid = false;
    bool has_wave = false;
};

struct WaterScrollSlot {
    const void* sim = nullptr;
    const void* state_buffer = nullptr;
    float last_origin_x = 0.0f;
    float last_origin_y = 0.0f;
    bool initialized = false;
};

struct WaterStepGateState {
    std::mutex mu;
    std::array<WaterSimSlot, 4> slots{};
    size_t next_slot = 0;
    std::array<WaterScrollSlot, 8> scroll_slots{};
    size_t next_scroll_slot = 0;
};

WaterStepGateState& water_gate_state() {
    static auto* s = new WaterStepGateState();
    return *s;
}

WaterSimSlot& find_or_alloc_water_slot_locked(WaterStepGateState& st, const void* sim) noexcept {
    for (auto& e : st.slots) {
        if (e.sim == sim)
            return e;
    }
    auto& slot = st.slots[st.next_slot];
    st.next_slot = (st.next_slot + 1) % st.slots.size();
    slot = WaterSimSlot{sim, 0, 0, 0, 0, false, false};
    return slot;
}

WaterScrollSlot& find_or_alloc_water_scroll_slot_locked(WaterStepGateState& st, const void* sim,
                                                        const void* state_buffer) noexcept {
    for (auto& e : st.scroll_slots) {
        if (e.sim == sim && e.state_buffer == state_buffer)
            return e;
    }
    auto& slot = st.scroll_slots[st.next_scroll_slot];
    st.next_scroll_slot = (st.next_scroll_slot + 1) % st.scroll_slots.size();
    slot = WaterScrollSlot{sim, state_buffer, 0.0f, 0.0f, false};
    return slot;
}

int32_t compute_axis_scroll_cells(float origin, float& last_origin, float cell_size) noexcept {
    if (!std::isfinite(origin) || !std::isfinite(cell_size) || cell_size <= 0.0f) {
        last_origin = std::isfinite(origin) ? origin : 0.0f;
        return 0;
    }
    const double delta = (double(origin) - double(last_origin)) / double(cell_size);
    if (!std::isfinite(delta)) {
        last_origin = origin;
        return 0;
    }
    constexpr double kMaxCells = 65536.0;
    if (delta >= kMaxCells) {
        last_origin = origin;
        return int32_t(kMaxCells);
    }
    if (delta <= -kMaxCells) {
        last_origin = origin;
        return -int32_t(kMaxCells);
    }
    const int32_t cells = static_cast<int32_t>(std::floor(delta));
    if (cells != 0)
        last_origin = static_cast<float>(double(last_origin) + double(cells) * double(cell_size));
    return cells;
}

} // namespace

extern "C" {
__attribute__((visibility("hidden"))) uint64_t host_player_water_dispatch_adaptive_substeps = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_water_dispatch_height_lookup = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_water_step_gate_return = 0;
void host_player_water_step_gate_stub();

__attribute__((visibility("hidden"))) uint64_t host_player_water_get_frame_index = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_water_wave_step_return = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_water_wave_filter_passes = 0;
void host_player_water_wave_step_gate_stub();

__attribute__((visibility("hidden"))) uint64_t host_player_water_grid_scroll_return = 0;
void host_player_water_grid_scroll_delta_stub();

__attribute__((ms_abi, visibility("hidden"), used)) uint8_t
host_player_water_should_run_grid_pde_dispatch(const void* sim, uint8_t first_update) {
    if (!sim)
        return 1u;
    // CWaterSimulation offsets (read, 0x140aa2a00 / 0x142e69460 / 0x1401360c0):
    // update_pending +0x34, first_update +0x2d1c0, grid_history.origin_x_samples +0x2d2d0,
    // grid_history.origin_y_samples +0x2d2d8, grid_history.flags +0x2d2e4.
    const auto* bytes = reinterpret_cast<const uint8_t*>(sim);
    const bool force_run = (first_update != 0) || (bytes[0x2d1c0] != 0) || (bytes[0x34] != 0);
    uint32_t grid_flags = 0;
    std::memcpy(&grid_flags, bytes + 0x2d2e4, sizeof grid_flags);
    const size_t cur = static_cast<size_t>(grid_flags & 1u);
    uint32_t ox = 0, oy = 0;
    std::memcpy(&ox, bytes + 0x2d2d0 + cur * 4u, sizeof ox);
    std::memcpy(&oy, bytes + 0x2d2d8 + cur * 4u, sizeof oy);
    const uint64_t grid_origin_xy = (static_cast<uint64_t>(oy) << 32) | static_cast<uint64_t>(ox);
    return player_hooks_water_should_run_grid_pde(sim, force_run, grid_flags, grid_origin_xy) ? 1u : 0u;
}

__attribute__((ms_abi, visibility("hidden"), used)) uint8_t
host_player_water_should_run_wave_pde_dispatch(const void* sim) {
    if (!sim)
        return 1u;
    // CWaterSimulation offsets (read, 0x140aa3e90 / 0x144fefbd0 / 0x145ecd780):
    // update_pending +0x34, first_update +0x2d1c0, surface_wave.history.texture_cursor +0x2d250,
    // surface_wave.history.origins_xy[0..1] +0x2d254.
    const auto* bytes = reinterpret_cast<const uint8_t*>(sim);
    const bool force_run = (bytes[0x2d1c0] != 0) || (bytes[0x34] != 0);
    uint32_t wave_cursor = 0;
    uint64_t wave_origin_xy = 0;
    std::memcpy(&wave_cursor, bytes + 0x2d250, sizeof wave_cursor);
    std::memcpy(&wave_origin_xy, bytes + 0x2d254, sizeof wave_origin_xy);
    return player_hooks_water_should_run_wave_pde(sim, force_run, wave_cursor, wave_origin_xy) ? 1u : 0u;
}

__attribute__((ms_abi, visibility("hidden"), used)) uint64_t
host_player_water_grid_scroll_delta_dispatch(const void* sim, const void* state_buffer) {
    if (!sim)
        return 0u;
    // CWaterSimulation offsets (read, 0x14005a760 / 0x142e68260 / 0x142e69460):
    // grid_cell_size[0..1] +0x08/+0x0c, grid_origin_x +0x20, grid_origin_y +0x28, first_update +0x2d1c0.
    const auto* bytes = reinterpret_cast<const uint8_t*>(sim);
    const bool first_update = (bytes[0x2d1c0] != 0);
    float cell_x = 0.0f, cell_y = 0.0f, origin_x = 0.0f, origin_y = 0.0f;
    std::memcpy(&cell_x, bytes + 0x08, sizeof cell_x);
    std::memcpy(&cell_y, bytes + 0x0c, sizeof cell_y);
    std::memcpy(&origin_x, bytes + 0x20, sizeof origin_x);
    std::memcpy(&origin_y, bytes + 0x28, sizeof origin_y);
    return player_hooks_water_compute_grid_scroll_delta(sim, state_buffer, first_update, origin_x, origin_y, cell_x,
                                                        cell_y);
}
} // extern "C"

bool player_hooks_water_should_run_grid_pde(const void* sim, bool force_run, uint32_t grid_flags,
                                            uint64_t grid_origin_xy) noexcept {
    auto& st = water_gate_state();
    std::lock_guard lk(st.mu);
    auto& slot = find_or_alloc_water_slot_locked(st, sim);
    if (force_run || !slot.has_grid || slot.last_grid_flags != grid_flags ||
        slot.last_grid_origin_xy != grid_origin_xy) {
        slot.last_grid_flags = grid_flags;
        slot.last_grid_origin_xy = grid_origin_xy;
        slot.has_grid = true;
        return true;
    }
    return false;
}

bool player_hooks_water_should_run_wave_pde(const void* sim, bool force_run, uint32_t wave_cursor,
                                            uint64_t wave_origin_xy) noexcept {
    auto& st = water_gate_state();
    std::lock_guard lk(st.mu);
    auto& slot = find_or_alloc_water_slot_locked(st, sim);
    if (force_run || !slot.has_wave || slot.last_wave_cursor != wave_cursor ||
        slot.last_wave_origin_xy != wave_origin_xy) {
        slot.last_wave_cursor = wave_cursor;
        slot.last_wave_origin_xy = wave_origin_xy;
        slot.has_wave = true;
        return true;
    }
    return false;
}

uint64_t player_hooks_water_compute_grid_scroll_delta(const void* sim, const void* state_buffer, bool first_update,
                                                      float origin_x, float origin_y, float cell_size_x,
                                                      float cell_size_y) noexcept {
    auto& st = water_gate_state();
    std::lock_guard lk(st.mu);
    auto& slot = find_or_alloc_water_scroll_slot_locked(st, sim, state_buffer);
    if (first_update || !slot.initialized) {
        slot.last_origin_x = std::isfinite(origin_x) ? origin_x : 0.0f;
        slot.last_origin_y = std::isfinite(origin_y) ? origin_y : 0.0f;
        slot.initialized = true;
        return 0u;
    }
    const int32_t dx = compute_axis_scroll_cells(origin_x, slot.last_origin_x, cell_size_x);
    const int32_t dy = compute_axis_scroll_cells(origin_y, slot.last_origin_y, cell_size_y);
    return (static_cast<uint64_t>(static_cast<uint32_t>(dy)) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(dx));
}

void player_hooks_water_step_gate_reset() noexcept {
    auto& st = water_gate_state();
    std::lock_guard lk(st.mu);
    st.slots = {};
    st.next_slot = 0;
    st.scroll_slots = {};
    st.next_scroll_slot = 0;
}

void* player_hooks_water_step_gate_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_water_step_gate_stub);
}

bool player_hooks_on_water_step_gate_applied(const PatchSite& p, std::string& err) {
    uint64_t adaptive = 0, height_lookup = 0;
    if (!p.target("dispatch_adaptive_substeps", adaptive, err) ||
        !p.target("dispatch_height_lookup", height_lookup, err))
        return false;
    player_hooks_water_step_gate_reset();
    host_player_water_dispatch_adaptive_substeps = adaptive;
    host_player_water_dispatch_height_lookup = height_lookup;
    host_player_water_step_gate_return = p.resume;
    return true;
}

void* player_hooks_water_wave_step_gate_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_water_wave_step_gate_stub);
}

bool player_hooks_on_water_wave_step_gate_applied(const PatchSite& p, std::string& err) {
    uint64_t get_frame_index = 0, filter_passes = 0;
    if (!p.target("get_frame_index", get_frame_index, err) || !p.target("filter_passes", filter_passes, err))
        return false;
    host_player_water_get_frame_index = get_frame_index;
    host_player_water_wave_filter_passes = filter_passes;
    host_player_water_wave_step_return = p.resume;
    return true;
}

void* player_hooks_water_grid_scroll_delta_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_water_grid_scroll_delta_stub);
}

bool player_hooks_on_water_grid_scroll_delta_applied(const PatchSite& p, std::string& /*err*/) {
    host_player_water_grid_scroll_return = p.resume;
    return true;
}

void __attribute__((ms_abi)) player_hooks_rope_set_step_times(void* list, float game_delta) noexcept {
    // ropeUpdateList layout (0x14476cc10, read): +0x10 fixed_step_seconds, +0x14 game_delta_seconds, +0x18
    // worker_cursor. Clamp fixed_step_seconds to [1e-4 s, 1/30 s] so time-corrected Verlet stays NaN-safe on pause/0,
    // matches stock stability on >33.3 ms hitches, and scales linearly at 30/60/120/144+ fps and during slow-motion.
    constexpr float kMinStepSec = 0.0001f;
    constexpr float kMaxStepSec = 1.0f / 30.0f;
    float clamped = (game_delta > kMinStepSec) ? game_delta : kMinStepSec;
    if (clamped > kMaxStepSec)
        clamped = kMaxStepSec;
    auto* base = static_cast<uint8_t*>(list);
    std::memcpy(base + 0x10, &clamped, sizeof(clamped));
    std::memcpy(base + 0x14, &game_delta, sizeof(game_delta));
    const uint32_t zero_cursor = 0;
    std::memcpy(base + 0x18, &zero_cursor, sizeof(zero_cursor));
}

void* player_hooks_rope_step_follows_time_entry() noexcept {
    return reinterpret_cast<void*>(&player_hooks_rope_set_step_times);
}

namespace {

struct GiProbesCadenceTrack {
    bool has_base = false;
    GiProbeBudgetBlock base{};
    GiProbeBudgetBlock last_written{};
};

struct GiProbesCadenceState {
    std::mutex mu;
    float ema_dt_sec = 1.0f / 30.0f;
    GiProbesCadenceTrack primary;
    GiProbesCadenceTrack ic;
};

GiProbesCadenceState& gi_probes_cadence_state() noexcept {
    static GiProbesCadenceState st;
    return st;
}

bool budget_blocks_equal(const GiProbeBudgetBlock& a, const GiProbeBudgetBlock& b) noexcept {
    return a.max_gather == b.max_gather && a.max_shade == b.max_shade && a.min_gather_age == b.min_gather_age &&
           a.min_shade_age == b.min_shade_age && a.age_step_max == b.age_step_max;
}

uint32_t scale_probe_budget(uint32_t base, float scale) noexcept {
    if (base == 0u)
        return 0u;
    const uint32_t floor_count = std::min<uint32_t>(base, 32u);
    const uint32_t scaled = static_cast<uint32_t>(std::lround(static_cast<double>(base) * static_cast<double>(scale)));
    return std::clamp(scaled, floor_count, base);
}

uint32_t scale_probe_min_age(uint32_t base, float scale) noexcept {
    if (base == 0u)
        return 0u;
    // CS_*_UpdateVirtualTable computes rcp(255.0f - min_age): cap at 208 so denominator stays >= 47.0f.
    const uint32_t ceil_age = std::max<uint32_t>(base, 208u);
    const uint32_t scaled = static_cast<uint32_t>(std::lround(static_cast<double>(base) / static_cast<double>(scale)));
    return std::clamp(scaled, base, ceil_age);
}

uint32_t scale_probe_age_step(uint32_t base, float scale) noexcept {
    if (base <= 1u)
        return base;
    // Keep active-vs-calm urgency differentiation (>= 2 when stock is 4): 4 at 30-60 fps, 3 at 90-144 fps.
    const float step_scale = std::clamp(scale * 1.6f, 0.75f, 1.0f);
    const uint32_t floor_step = std::min<uint32_t>(base, 2u);
    const uint32_t scaled =
        static_cast<uint32_t>(std::lround(static_cast<double>(base) * static_cast<double>(step_scale)));
    return std::clamp(scaled, floor_step, base);
}

void apply_gi_probe_block(GiProbeBudgetBlock* dst, GiProbesCadenceTrack& track, float scale) noexcept {
    if (!dst)
        return;
    GiProbeBudgetBlock cur{};
    std::memcpy(&cur, dst, sizeof(cur));
    // Capture initial visualsettings.dat values and auto-recapture if guest code reloads visualsettings at runtime.
    if (!track.has_base || !budget_blocks_equal(cur, track.last_written)) {
        track.base = cur;
        track.has_base = true;
    }
    GiProbeBudgetBlock out = track.base;
    if (scale < 0.999f) {
        out.max_gather = scale_probe_budget(track.base.max_gather, scale);
        out.max_shade = scale_probe_budget(track.base.max_shade, scale);
        out.min_gather_age = scale_probe_min_age(track.base.min_gather_age, scale);
        out.min_shade_age = scale_probe_min_age(track.base.min_shade_age, scale);
        out.age_step_max = scale_probe_age_step(track.base.age_step_max, scale);
    }
    std::memcpy(dst, &out, sizeof(out));
    track.last_written = out;
}

} // namespace

extern "C" {
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_update_frame_state = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_update_indirect_diffuse = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_update_stochastic_reflections = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_cadence_return = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_unscaled_timer = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_primary_budgets = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_ic_budgets = 0;
__attribute__((visibility("hidden"))) uint64_t host_player_gi_probes_frame_active = 0;
void host_player_gi_probes_cadence_stub();

__attribute__((ms_abi, visibility("hidden"), used)) void host_player_gi_probes_cadence_dispatch() noexcept {
    if (!host_player_gi_probes_unscaled_timer || !host_player_gi_probes_frame_active)
        return;
    // gfxGameTimer::dt_sec at +0x0c (verified at 0x1422260e5 / 0x14222679c, unscaled QPC frame delta).
    float dt_sec = 0.0f;
    std::memcpy(&dt_sec, reinterpret_cast<const uint8_t*>(host_player_gi_probes_unscaled_timer) + 0x0c, sizeof(dt_sec));
    const bool frame_active = (*reinterpret_cast<const uint8_t*>(host_player_gi_probes_frame_active) != 0);
    auto* primary = reinterpret_cast<GiProbeBudgetBlock*>(host_player_gi_probes_primary_budgets);
    auto* ic = reinterpret_cast<GiProbeBudgetBlock*>(host_player_gi_probes_ic_budgets);
    player_hooks_gi_probes_normalize_step(dt_sec, frame_active, primary, ic);
}
} // extern "C"

void player_hooks_gi_probes_cadence_reset() noexcept {
    auto& st = gi_probes_cadence_state();
    std::lock_guard lk(st.mu);
    st.ema_dt_sec = 1.0f / 30.0f;
    st.primary = {};
    st.ic = {};
}

void player_hooks_gi_probes_normalize_step(float dt_sec, bool frame_active, GiProbeBudgetBlock* primary,
                                           GiProbeBudgetBlock* ic) noexcept {
    constexpr float kConsoleDtSec = 1.0f / 30.0f;
    constexpr float kMinDtSec = 1.0f / 240.0f;
    constexpr float kMaxDtSec = 1.0f / 15.0f;
    constexpr float kStallResetDtSec = 0.25f;
    constexpr float kEmaAlpha = 0.125f;
    // Target 36 Hz real-world convergence (20% faster than Xbox Series X 30 Hz, 100% stock parity at <= 36 fps).
    constexpr float kTargetCadenceHz = 36.0f;
    constexpr float kMinScale = 0.25f;

    auto& st = gi_probes_cadence_state();
    std::lock_guard lk(st.mu);
    if (!frame_active || !std::isfinite(dt_sec) || dt_sec <= 0.0f || dt_sec > kStallResetDtSec) {
        st.ema_dt_sec = kConsoleDtSec;
    } else {
        const float clamped_dt = std::clamp(dt_sec, kMinDtSec, kMaxDtSec);
        st.ema_dt_sec = st.ema_dt_sec * (1.0f - kEmaAlpha) + clamped_dt * kEmaAlpha;
    }
    const float scale = std::clamp(st.ema_dt_sec * kTargetCadenceHz, kMinScale, 1.0f);
    apply_gi_probe_block(primary, st.primary, scale);
    apply_gi_probe_block(ic, st.ic, scale);
}

void* player_hooks_gi_probes_cadence_entry() noexcept {
    return reinterpret_cast<void*>(&host_player_gi_probes_cadence_stub);
}

bool player_hooks_on_gi_probes_cadence_applied(const PatchSite& p, std::string& err) {
    uint64_t update_fn = 0, diffuse_fn = 0, sr_fn = 0, timer = 0, primary = 0, ic = 0, active = 0;
    if (!p.target("update_frame_state", update_fn, err) || !p.target("update_indirect_diffuse", diffuse_fn, err) ||
        !p.target("update_stochastic_reflections", sr_fn, err) || !p.target("gfx_unscaled_game_timer", timer, err) ||
        !p.target("gi_probes_primary_budgets", primary, err) || !p.target("gi_probes_ic_budgets", ic, err) ||
        !p.target("gi_probes_frame_active", active, err))
        return false;
    player_hooks_gi_probes_cadence_reset();
    host_player_gi_probes_update_frame_state = update_fn;
    host_player_gi_probes_update_indirect_diffuse = diffuse_fn;
    host_player_gi_probes_update_stochastic_reflections = sr_fn;
    host_player_gi_probes_unscaled_timer = timer;
    host_player_gi_probes_primary_budgets = primary;
    host_player_gi_probes_ic_budgets = ic;
    host_player_gi_probes_frame_active = active;
    host_player_gi_probes_cadence_return = p.resume;
    return true;
}

} // namespace host::app
