// Ported from the shared port's host/app/tests/test_sr_spatial_filter_fullres.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline patch-binding and synthetic guest ABI test for `graphics.sr-spatial-filter-fullres`
// (host/app/src/sr_spatial_filter_fullres.{h,cpp}, sr_spatial_filter_fullres_stub.S).
//
// Proves:
// 1. `graphics.sr-spatial-filter-fullres.toml` parses cleanly and binds uniquely on `title.exe` at
//    `0x143597a1c`, decoding `halfres_tile_lists` (RVA 0x876e750) and matching both write sites (`0x143597a4a`
//    and `0x143597c0c`).
// 2. When `LayerRayData[0]` mip-adjusted width >= `LayerRenderTargets[0]` mip-adjusted width (full-res, e.g.
//    1707 vs 1707), the stubs select full-res 16x16 tile lists `[r12 - 0x40 + r14*16]` (`0x14876e710` /
//    `0x14876e720`) and indirect dispatch offsets `0x40` / `0x60`.
// 3. When `LayerRayData[0]` mip-adjusted width < `LayerRenderTargets[0]` mip-adjusted width (stock half-res, e.g.
//    854 vs 1707, or mip shift 1 on 1707), the stubs select stock half-res tile lists `[r12 + r14*8]`
//    (`0x14876e750` / `0x14876e758`) and indirect dispatch offsets `0x00` / `0x20`, preserving all unrelated
//    registers (`rdx`, `rsi`, `r12`, `rbx`).

#include "guest_hook.h"
#include "vkx_rules.h"
#include "sr_spatial_filter_fullres.h"
#include "test_support/check.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void sr_spatial_filter_tile_list_stub();
void sr_spatial_filter_dispatch_offset_stub();
void sr_fullres_denoiser_stub();
extern uint64_t sr_spatial_filter_ray_data_ptr;
extern uint64_t sr_spatial_filter_render_target_ptr;
extern uint64_t sr_spatial_filter_tile_list_resume;
extern uint64_t sr_spatial_filter_dispatch_offset_resume;
extern uint64_t sr_fullres_denoiser_ray_data_ptr;
extern uint64_t sr_fullres_denoiser_render_target_ptr;
extern uint64_t sr_fullres_denoiser_temporal_resolve1_ptr;
extern uint64_t sr_fullres_denoiser_resume;
extern uint8_t sr_fullres_denoiser_saved_tr1;
extern uint8_t sr_fullres_denoiser_override_active;

struct TileListOut {
    uint64_t rax;
    uint32_t r15d;
    uint32_t pad;
    uint64_t rbx;
    uint64_t r12;
    uint64_t r9;
};

struct DispatchOut {
    uint64_t rcx;
    uint64_t rdx;
    uint32_t r8d;
    uint32_t pad;
    uint64_t rbx;
};

__attribute__((ms_abi)) void sr_test_call_tile_list(void* halfres_base, uint64_t r14_idx, uint32_t edx_binding,
                                                    TileListOut* out);
__attribute__((ms_abi)) void sr_test_call_dispatch_offset(void* fake_ctx, uint64_t arg_buf, uint64_t r14_idx,
                                                          DispatchOut* out);
__attribute__((ms_abi)) uint64_t sr_test_call_fullres_denoiser();
}

__asm__(".text\n"
        ".globl sr_test_call_tile_list\n"
        ".p2align 4\n"
        "sr_test_call_tile_list:\n"
        // MS-ABI: rcx=halfres_base (r12), rdx=r14_idx, r8d=edx_binding, r9=out
        "  push %rbx\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  mov %rcx, %r12\n"
        "  mov %rdx, %r14\n"
        "  mov %r8d, %edx\n"
        "  mov %r9, %r13\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  movabs $0x9988776655443322, %r9\n"
        "  lea 1f(%rip), %rax\n"
        "  mov %rax, sr_spatial_filter_tile_list_resume(%rip)\n"
        "  jmp sr_spatial_filter_tile_list_stub\n"
        "1:\n"
        "  mov %rax, 0(%r13)\n"
        "  mov %r15d, 8(%r13)\n"
        "  mov %rbx, 16(%r13)\n"
        "  mov %r12, 24(%r13)\n"
        "  mov %r9, 32(%r13)\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rbx\n"
        "  ret\n"
        ".globl sr_test_call_dispatch_offset\n"
        ".p2align 4\n"
        "sr_test_call_dispatch_offset:\n"
        // MS-ABI: rcx=fake_ctx (rsi), rdx=arg_buf (rdx), r8=r14_idx, r9=out
        "  push %rbx\n"
        "  push %rsi\n"
        "  push %r13\n"
        "  push %r14\n"
        "  sub $8, %rsp\n"
        "  mov %rcx, %rsi\n"
        "  mov %r8, %r14\n"
        "  mov %r9, %r13\n"
        "  movabs $0x8877665544332211, %rbx\n"
        "  lea 2f(%rip), %rax\n"
        "  mov %rax, sr_spatial_filter_dispatch_offset_resume(%rip)\n"
        "  jmp sr_spatial_filter_dispatch_offset_stub\n"
        "2:\n"
        "  mov %rcx, 0(%r13)\n"
        "  mov %rdx, 8(%r13)\n"
        "  mov %r8d, 16(%r13)\n"
        "  mov %rbx, 24(%r13)\n"
        "  add $8, %rsp\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %rsi\n"
        "  pop %rbx\n"
        "  ret\n"
        ".globl sr_test_call_fullres_denoiser\n"
        ".p2align 4\n"
        "sr_test_call_fullres_denoiser:\n"
        "  lea 3f(%rip), %rax\n"
        "  mov %rax, sr_fullres_denoiser_resume(%rip)\n"
        "  movabs $0x123456789abcdef0, %rax\n"
        "  jmp sr_fullres_denoiser_stub\n"
        "3:\n"
        // Undo the displaced 15-byte prologue of gfxSr_PrepareOpaque (push r15..rbx; sub $0x498, %rsp).
        "  add $0x498, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n");

namespace {

struct FakeGrcBuffer {
    uint8_t pad[0x28];
    uint64_t srv_view;
};

struct FakeGrcTexture {
    uint8_t pad[0x38];
    uint16_t width;
    uint16_t height;
};

struct FakeGrcRenderTarget {
    uint64_t vtable;
    FakeGrcTexture* texture;
    uint8_t pad_10[2];
    uint8_t view_flags; // bits [4:1] = mip shift (0x14358e0dc..0x14358e0ea)
    uint8_t pad_13[5];
};

void test_stubs_fullres_and_halfres() {
    alignas(16) uint64_t globals_block[12] = {};
    FakeGrcBuffer full0{{}, 0xfeed0001ull};
    FakeGrcBuffer full1{{}, 0xfeed0002ull};
    FakeGrcBuffer half0{{}, 0xcafe0001ull};
    FakeGrcBuffer half1{{}, 0xcafe0002ull};
    globals_block[0] = reinterpret_cast<uint64_t>(&full0); // +0x00 (0x14876e710)
    globals_block[2] = reinterpret_cast<uint64_t>(&full1); // +0x10 (0x14876e720)
    globals_block[8] = reinterpret_cast<uint64_t>(&half0); // +0x40 (0x14876e750 = r12)
    globals_block[9] = reinterpret_cast<uint64_t>(&half1); // +0x48 (0x14876e758)
    void* halfres_base = &globals_block[8];

    FakeGrcTexture ray_tex{{}, 1707, 960};
    FakeGrcTexture full_tex{{}, 1707, 960};
    FakeGrcRenderTarget ray_rt{0, &ray_tex, {}, 0, {}};
    FakeGrcRenderTarget full_rt{0, &full_tex, {}, 0, {}};
    FakeGrcRenderTarget* ray_slot = &ray_rt;
    FakeGrcRenderTarget* full_slot = &full_rt;
    sr_spatial_filter_ray_data_ptr = reinterpret_cast<uint64_t>(&ray_slot);
    sr_spatial_filter_render_target_ptr = reinterpret_cast<uint64_t>(&full_slot);

    std::vector<uint8_t> fake_ctx(0x12200, 0);
    constexpr uint32_t kBinding = 0x1c; // >> 2 == 7
    constexpr uint64_t kArgBuf = 0xdeadbeef12345678ull;

    // 1. Full-res (1707 >= 1707): expects full0/full1 SRVs and indirect offsets 0x40 / 0x60.
    TileListOut t0{}, t1{};
    sr_test_call_tile_list(halfres_base, 0, kBinding, &t0);
    sr_test_call_tile_list(halfres_base, 1, kBinding, &t1);
    DispatchOut d0{}, d1{};
    fake_ctx[0x121a4] = 0;
    sr_test_call_dispatch_offset(fake_ctx.data(), kArgBuf, 0, &d0);
    const bool query0 = fake_ctx[0x121a4] == 1;
    fake_ctx[0x121a4] = 0;
    sr_test_call_dispatch_offset(fake_ctx.data(), kArgBuf, 1, &d1);
    const bool query1 = fake_ctx[0x121a4] == 1;

    const bool fullres_ok = t0.rax == full0.srv_view && t0.r15d == (kBinding >> 2) && t0.rbx == 0x1122334455667788ull &&
                            t0.r12 == reinterpret_cast<uint64_t>(halfres_base) && t0.r9 == 0x9988776655443322ull &&
                            t1.rax == full1.srv_view && t1.r15d == (kBinding >> 2) && t1.r9 == 0x9988776655443322ull &&
                            d0.rcx == reinterpret_cast<uint64_t>(fake_ctx.data()) && d0.rdx == kArgBuf &&
                            d0.r8d == 0x40 && d0.rbx == 0x8877665544332211ull && query0 &&
                            d1.rcx == reinterpret_cast<uint64_t>(fake_ctx.data()) && d1.rdx == kArgBuf &&
                            d1.r8d == 0x60 && d1.rbx == 0x8877665544332211ull && query1;
    host::test::report("sr_spatial_filter_fullres_selects_fullres_tiles_and_0x40_0x60", fullres_ok,
                       "t0=" + std::to_string(t0.rax) + " t1=" + std::to_string(t1.rax) +
                           " d0=" + std::to_string(d0.r8d) + " d1=" + std::to_string(d1.r8d));

    // 2. Half-res (854 < 1707): expects stock half0/half1 SRVs and indirect offsets 0x00 / 0x20.
    ray_tex.width = 854;
    sr_test_call_tile_list(halfres_base, 0, kBinding, &t0);
    sr_test_call_tile_list(halfres_base, 1, kBinding, &t1);
    sr_test_call_dispatch_offset(fake_ctx.data(), kArgBuf, 0, &d0);
    sr_test_call_dispatch_offset(fake_ctx.data(), kArgBuf, 1, &d1);
    const bool halfres_ok = t0.rax == half0.srv_view && t1.rax == half1.srv_view && d0.r8d == 0x00 && d1.r8d == 0x20 &&
                            d0.rdx == kArgBuf && d1.rdx == kArgBuf;
    host::test::report("sr_spatial_filter_halfres_preserves_stock_tiles_and_0x00_0x20", halfres_ok,
                       "t0=" + std::to_string(t0.rax) + " t1=" + std::to_string(t1.rax) +
                           " d0=" + std::to_string(d0.r8d) + " d1=" + std::to_string(d1.r8d));

    // 3. Mip-shifted half-res view (1707 >> 1 == 853 < 1707): selects stock half-res.
    ray_tex.width = 1707;
    ray_rt.view_flags = 1u << 1;
    sr_test_call_tile_list(halfres_base, 0, kBinding, &t0);
    sr_test_call_dispatch_offset(fake_ctx.data(), kArgBuf, 0, &d0);
    host::test::report("sr_spatial_filter_mip_shift_halfres_uses_stock", t0.rax == half0.srv_view && d0.r8d == 0x00,
                       "");

    // 4. Null full-res pointer fallback: safely falls back to stock half-res pointer without faulting.
    ray_rt.view_flags = 0;
    globals_block[0] = 0;
    sr_test_call_tile_list(halfres_base, 0, kBinding, &t0);
    host::test::report("sr_spatial_filter_null_fullres_falls_back_to_halfres", t0.rax == half0.srv_view, "");
}

void test_fullres_denoiser_stub() {
    FakeGrcTexture ray_tex[3] = {{{}, 1280, 720}, {{}, 1280, 720}, {{}, 1280, 720}};
    FakeGrcTexture rt_tex[3] = {{{}, 2560, 1440}, {{}, 2560, 1440}, {{}, 2560, 1440}};
    FakeGrcRenderTarget ray_rt[3] = {
        {0, &ray_tex[0], {}, 0, {}}, {0, &ray_tex[1], {}, 0, {}}, {0, &ray_tex[2], {}, 0, {}}};
    FakeGrcRenderTarget rt_rt[3] = {{0, &rt_tex[0], {}, 0, {}}, {0, &rt_tex[1], {}, 0, {}}, {0, &rt_tex[2], {}, 0, {}}};
    FakeGrcRenderTarget* ray_slots[3] = {&ray_rt[0], &ray_rt[1], &ray_rt[2]};
    FakeGrcRenderTarget* rt_slots[3] = {&rt_rt[0], &rt_rt[1], &rt_rt[2]};
    uint8_t temporal_resolve1 = 1;

    sr_fullres_denoiser_ray_data_ptr = reinterpret_cast<uint64_t>(ray_slots);
    sr_fullres_denoiser_render_target_ptr = reinterpret_cast<uint64_t>(rt_slots);
    sr_fullres_denoiser_temporal_resolve1_ptr = reinterpret_cast<uint64_t>(&temporal_resolve1);
    sr_fullres_denoiser_saved_tr1 = 0;
    sr_fullres_denoiser_override_active = 0;

    // 1. All half-res: preserves TemporalResolve1 = 1 (rax is dead at gfxSr_PrepareOpaque entry).
    (void)sr_test_call_fullres_denoiser();
    host::test::report("sr_fullres_denoiser_halfres_keeps_temporal_resolve1",
                       temporal_resolve1 == 1 && sr_fullres_denoiser_override_active == 0, "");

    // 2. Any layer full-res (test layer 2 Water alone): forces TemporalResolve1 = 0 and saves stock value.
    ray_tex[2].width = 2560;
    sr_test_call_fullres_denoiser();
    host::test::report(
        "sr_fullres_denoiser_layer2_fullres_forces_zero",
        temporal_resolve1 == 0 && sr_fullres_denoiser_override_active == 1 && sr_fullres_denoiser_saved_tr1 == 1, "");

    // 3. VisualSettings reload sets TemporalResolve1 back to 1 while still full-res: re-zeros on next frame.
    temporal_resolve1 = 1;
    sr_test_call_fullres_denoiser();
    host::test::report("sr_fullres_denoiser_rezeros_after_visualsettings_reload", temporal_resolve1 == 0, "");

    // 4. Switching all layers back to half-res restores saved TemporalResolve1 = 1.
    ray_tex[2].width = 1280;
    sr_test_call_fullres_denoiser();
    host::test::report("sr_fullres_denoiser_restores_stock_when_halfres",
                       temporal_resolve1 == 1 && sr_fullres_denoiser_override_active == 0, "");

    // 5. All 3 layers full-res (Ultra) forces 0; null layer pointers don't fault.
    ray_tex[0].width = 2560;
    ray_slots[1] = nullptr;
    rt_slots[2] = nullptr;
    sr_test_call_fullres_denoiser();
    host::test::report("sr_fullres_denoiser_layer0_fullres_and_null_safe", temporal_resolve1 == 0, "");
}

void test_cpp_helpers_direct() {
    alignas(16) uint64_t globals_block[12] = {};
    FakeGrcBuffer full0{{}, 0xaaaa0001ull};
    FakeGrcBuffer full1{{}, 0xaaaa0002ull};
    FakeGrcBuffer half0{{}, 0xbbbb0001ull};
    FakeGrcBuffer half1{{}, 0xbbbb0002ull};
    globals_block[0] = reinterpret_cast<uint64_t>(&full0);
    globals_block[2] = reinterpret_cast<uint64_t>(&full1);
    globals_block[8] = reinterpret_cast<uint64_t>(&half0);
    globals_block[9] = reinterpret_cast<uint64_t>(&half1);
    const uint64_t* halfres_base = &globals_block[8];

    FakeGrcTexture ray_tex{{}, 1920, 1080};
    FakeGrcTexture rt_tex{{}, 1920, 1080};
    FakeGrcRenderTarget ray_rt{0, &ray_tex, {}, 0, {}};
    FakeGrcRenderTarget rt_rt{0, &rt_tex, {}, 0, {}};
    FakeGrcRenderTarget* ray_slot = &ray_rt;
    FakeGrcRenderTarget* rt_slot = &rt_rt;
    sr_spatial_filter_ray_data_ptr = reinterpret_cast<uint64_t>(&ray_slot);
    sr_spatial_filter_render_target_ptr = reinterpret_cast<uint64_t>(&rt_slot);

    const bool full_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == full0.srv_view &&
                         sr_spatial_filter_select_tile_srv(halfres_base, 1) == full1.srv_view &&
                         sr_spatial_filter_compute_dispatch_offset(0) == 0x40u &&
                         sr_spatial_filter_compute_dispatch_offset(1) == 0x60u;

    ray_tex.width = 960;
    const bool half_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == half0.srv_view &&
                         sr_spatial_filter_select_tile_srv(halfres_base, 1) == half1.srv_view &&
                         sr_spatial_filter_compute_dispatch_offset(0) == 0x00u &&
                         sr_spatial_filter_compute_dispatch_offset(1) == 0x20u;

    // Mip shift drops 1920 >> 1 = 960 < 1920 (half-res), and shift >= 11 clamps width to 1 (both 1 >= 1 -> full-res).
    ray_tex.width = 1920;
    ray_rt.view_flags = 1u << 1;
    const bool mip_half_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == half0.srv_view &&
                             sr_spatial_filter_compute_dispatch_offset(0) == 0x00u;
    ray_rt.view_flags = 15u << 1;
    rt_rt.view_flags = 15u << 1;
    const bool mip_clamp1_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == full0.srv_view &&
                               sr_spatial_filter_compute_dispatch_offset(0) == 0x40u;

    // Null global / texture / full-res slot safety.
    ray_rt.view_flags = 0;
    rt_rt.view_flags = 0;
    globals_block[0] = 0;
    const bool null_slot_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == half0.srv_view;
    ray_rt.texture = nullptr;
    const bool null_tex_ok = sr_spatial_filter_select_tile_srv(halfres_base, 1) == half1.srv_view &&
                             sr_spatial_filter_compute_dispatch_offset(1) == 0x20u;
    sr_spatial_filter_ray_data_ptr = 0;
    const bool null_ptr_ok = sr_spatial_filter_select_tile_srv(halfres_base, 0) == half0.srv_view &&
                             sr_spatial_filter_compute_dispatch_offset(0) == 0x00u;

    // Direct sr_fullres_denoiser_sync check (including null pointers no-op).
    sr_fullres_denoiser_ray_data_ptr = 0;
    sr_fullres_denoiser_render_target_ptr = 0;
    sr_fullres_denoiser_temporal_resolve1_ptr = 0;
    sr_fullres_denoiser_sync();

    FakeGrcTexture d_ray_tex[3] = {{{}, 960, 540}, {{}, 1920, 1080}, {{}, 960, 540}};
    FakeGrcTexture d_rt_tex[3] = {{{}, 1920, 1080}, {{}, 1920, 1080}, {{}, 1920, 1080}};
    FakeGrcRenderTarget d_ray_rt[3] = {
        {0, &d_ray_tex[0], {}, 0, {}}, {0, &d_ray_tex[1], {}, 0, {}}, {0, &d_ray_tex[2], {}, 0, {}}};
    FakeGrcRenderTarget d_rt_rt[3] = {
        {0, &d_rt_tex[0], {}, 0, {}}, {0, &d_rt_tex[1], {}, 0, {}}, {0, &d_rt_tex[2], {}, 0, {}}};
    FakeGrcRenderTarget* d_ray_slots[3] = {&d_ray_rt[0], &d_ray_rt[1], &d_ray_rt[2]};
    FakeGrcRenderTarget* d_rt_slots[3] = {&d_rt_rt[0], &d_rt_rt[1], &d_rt_rt[2]};
    uint8_t tr1 = 1;
    sr_fullres_denoiser_ray_data_ptr = reinterpret_cast<uint64_t>(d_ray_slots);
    sr_fullres_denoiser_render_target_ptr = reinterpret_cast<uint64_t>(d_rt_slots);
    sr_fullres_denoiser_temporal_resolve1_ptr = reinterpret_cast<uint64_t>(&tr1);
    sr_fullres_denoiser_saved_tr1 = 0;
    sr_fullres_denoiser_override_active = 0;
    sr_fullres_denoiser_sync();
    const bool sync_force_ok =
        (tr1 == 0 && sr_fullres_denoiser_override_active == 1 && sr_fullres_denoiser_saved_tr1 == 1);
    d_ray_tex[1].width = 960;
    sr_fullres_denoiser_sync();
    const bool sync_restore_ok = (tr1 == 1 && sr_fullres_denoiser_override_active == 0);

    host::test::report("sr_spatial_filter_cpp_helpers_direct",
                       full_ok && half_ok && mip_half_ok && mip_clamp1_ok && null_slot_ok && null_tex_ok &&
                           null_ptr_ok && sync_force_ok && sync_restore_ok,
                       "");
}

void test_patch_binds_on_exe(const std::string& patches_dir_arg, const std::string& exe_path_arg) {
    vkx_test::skipped("test_sr_spatial_filter_fullres: test_patch_binds_on_exe", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_stubs_fullres_and_halfres();
    test_fullres_denoiser_stub();
    test_cpp_helpers_direct();
    test_patch_binds_on_exe(argc >= 2 ? argv[1] : "", argc >= 3 ? argv[2] : "");
    return host::test::failures() == 0 ? 0 : 1;
}
