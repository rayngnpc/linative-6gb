// vkx_hooks_test: the observation hooks without the title. The binder's primitives on synthetic bytes (unique match,
// a second match refused, decode through call/jcc/rip-relative operands), every rule's jump names a host function,
// and two stream handlers run through their real stubs from a synthetic guest frame whose every register, flag and
// xmm is checked (the harness is the shared port's, app/tests/test_game_events.cpp): stream.release_small_slab and
// stream.free_mip_block. Prints one PASS or FAIL line per check; exit 0 when all pass.
#include "game_events.h"
#include "dlss_seam.h"
#include "ultrawide_layout.h"
#include "gfx/gfx_abi.h"
#include "gfx/vk_swapchain_maint.h"
#include "guest_hook.h"
#include "patch_site.h"
#include "preset_overrides.h"
#include "rt_pool_hooks.h"
#include "vkx.h"
#include "../abi/vkx_start_diag.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" __attribute__((ms_abi)) void host_preset_overrides_on_applied(uint8_t*);
extern "C" int32_t vkx_hooks_test_find(const uint8_t*, size_t, const int16_t*, size_t, uint32_t*);
extern "C" int32_t vkx_hooks_test_decode(const uint8_t*, size_t, uint32_t, uint32_t*);
extern "C" int32_t vkx_hooks_test_functions(const char* groups);

namespace {
int failures = 0;
void check(const char* name, bool ok, const std::string& detail = "") {
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : ": ", detail.c_str());
    failures += !ok;
}

struct Xmm {
    uint64_t lo, hi;
    bool operator==(const Xmm& o) const { return lo == o.lo && hi == o.hi; }
};
struct RegState {
    uint64_t rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rflags;
    uint64_t extra0, extra1;
    Xmm xmm[16];
};
void init_sentinels(RegState& s) {
    s = {};
    s.rax = 0x1111222233334444ull;
    s.rbx = 0x2222333344445555ull;
    s.rcx = 0x3333444455556666ull;
    s.rdx = 0x4444555566667777ull;
    s.rsi = 0x5555666677778888ull;
    s.rdi = 0x6666777788889999ull;
    s.rbp = 0x777788889999aaaaull;
    s.r8 = 0x88889999aaaabbbbull;
    s.r9 = 0x9999aaaabbbbccccull;
    s.r10 = 0xaaaabbbbccccddddull;
    s.r11 = 0xbbbbccccddddeeeeull;
    s.r12 = 0xccccddddeeeeffffull;
    s.r13 = 0xddddeeeeffff0001ull;
    s.r14 = 0xeeeeffff00010002ull;
    s.r15 = 0xffff000100020003ull;
    s.rflags = 0x8d5;
    for (int i = 0; i < 16; ++i)
        s.xmm[i] = {0x0101010101010101ull * uint64_t(i + 1), 0x1010101010101010ull * uint64_t(i + 1)};
}
} // namespace

extern "C" {
void* g_test_adapter = nullptr;
RegState* g_test_out = nullptr;
uint64_t g_test_entry_rsp = 0;
__attribute__((sysv_abi)) void test_run_jmp_site(const RegState* in, RegState* out, void* adapter);
void test_jmp_site_resume();
__attribute__((sysv_abi)) uint32_t test_mip_block(uint64_t va, uint32_t bytes, void* adapter);
void test_block_resume();
}

asm(R"(
    .text
    .globl test_mip_block
test_mip_block:
    push %rbx
    sub $32, %rsp
    mov %esi, %ebx
    jmp *%rdx
    .globl test_block_resume
test_block_resume:
    setne %al
    movzbl %al, %eax
    add $32, %rsp
    pop %rbx
    ret

.macro HOST_PROLOGUE
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    sub $424, %rsp
    mov %rsi, g_test_out(%rip)
    mov %rdx, g_test_adapter(%rip)
    movups 152(%rdi), %xmm0
    movups 168(%rdi), %xmm1
    movups 184(%rdi), %xmm2
    movups 200(%rdi), %xmm3
    movups 216(%rdi), %xmm4
    movups 232(%rdi), %xmm5
    movups 248(%rdi), %xmm6
    movups 264(%rdi), %xmm7
    movups 280(%rdi), %xmm8
    movups 296(%rdi), %xmm9
    movups 312(%rdi), %xmm10
    movups 328(%rdi), %xmm11
    movups 344(%rdi), %xmm12
    movups 360(%rdi), %xmm13
    movups 376(%rdi), %xmm14
    movups 392(%rdi), %xmm15
    mov 128(%rdi), %rax
    and $0x8d5, %rax
    pushfq
    pop %rcx
    and $-0x8d6, %rcx
    or %rax, %rcx
    push %rcx
    popfq
    mov 0(%rdi), %rax
    mov 8(%rdi), %rbx
    mov 16(%rdi), %rcx
    mov 24(%rdi), %rdx
    mov 32(%rdi), %rsi
    mov 48(%rdi), %rbp
    mov 64(%rdi), %r8
    mov 72(%rdi), %r9
    mov 80(%rdi), %r10
    mov 88(%rdi), %r11
    mov 96(%rdi), %r12
    mov 104(%rdi), %r13
    mov 112(%rdi), %r14
    mov 120(%rdi), %r15
    mov 40(%rdi), %rdi
.endm

.macro CAPTURE_AND_EPILOGUE
    pushfq
    push %rax
    mov g_test_out(%rip), %rax
    mov %rbx, 8(%rax)
    mov %rcx, 16(%rax)
    mov %rdx, 24(%rax)
    mov %rsi, 32(%rax)
    mov %rdi, 40(%rax)
    mov %rbp, 48(%rax)
    mov %r8,  64(%rax)
    mov %r9,  72(%rax)
    mov %r10, 80(%rax)
    mov %r11, 88(%rax)
    mov %r12, 96(%rax)
    mov %r13, 104(%rax)
    mov %r14, 112(%rax)
    mov %r15, 120(%rax)
    movups %xmm0,  152(%rax)
    movups %xmm1,  168(%rax)
    movups %xmm2,  184(%rax)
    movups %xmm3,  200(%rax)
    movups %xmm4,  216(%rax)
    movups %xmm5,  232(%rax)
    movups %xmm6,  248(%rax)
    movups %xmm7,  264(%rax)
    movups %xmm8,  280(%rax)
    movups %xmm9,  296(%rax)
    movups %xmm10, 312(%rax)
    movups %xmm11, 328(%rax)
    movups %xmm12, 344(%rax)
    movups %xmm13, 360(%rax)
    movups %xmm14, 376(%rax)
    movups %xmm15, 392(%rax)
    pop %rcx
    mov %rcx, 0(%rax)
    pop %rcx
    mov %rcx, 128(%rax)
    mov %rsp, 56(%rax)
    add $424, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.endm

    .p2align 4
    .globl test_run_jmp_site
test_run_jmp_site:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_jmp_site_resume
test_jmp_site_resume:
    CAPTURE_AND_EPILOGUE
)");

namespace {

void binder_checks() {
    // Unique match on the longest fixed run, a wildcard honoured, a second match refused.
    std::vector<uint8_t> text(0x4000, 0x90);
    const uint8_t sig[] = {0x48, 0x8b, 0x05, 0x11, 0x22, 0x33, 0x44, 0xe8, 0xaa, 0xbb, 0xcc, 0xdd, 0xc3};
    std::copy(std::begin(sig), std::end(sig), text.begin() + 0x1234);
    const int16_t pat[] = {0x48, 0x8b, 0x05, -1, -1, -1, -1, 0xe8, -1, -1, -1, -1, 0xc3};
    uint32_t rva = 0;
    check("binder_unique_match", vkx_hooks_test_find(text.data(), text.size(), pat, 13, &rva) == 1 &&
                                     rva == 0x1000 + 0x1234);
    std::copy(std::begin(sig), std::end(sig), text.begin() + 0x3000);
    check("binder_refuses_two_matches", vkx_hooks_test_find(text.data(), text.size(), pat, 13, &rva) == 0);
    const int16_t none[] = {0x0f, 0x0b, 0xcc, 0xcc};
    check("binder_refuses_no_match", vkx_hooks_test_find(text.data(), text.size(), none, 4, &rva) == 0);
    // Decode: rip-relative mov (target = next instruction + disp), call rel32, jcc rel8, jcc rel32, a cmp with imm8.
    uint32_t t = 0;
    const uint8_t mov[] = {0x48, 0x8b, 0x05, 0x10, 0x00, 0x00, 0x00};
    check("decode_rip_relative_mov", vkx_hooks_test_decode(mov, sizeof mov, 0x2000, &t) == 1 && t == 0x2000 + 7 + 0x10);
    const uint8_t call[] = {0xe8, 0xfb, 0xff, 0xff, 0xff};
    check("decode_call_rel32", vkx_hooks_test_decode(call, sizeof call, 0x3000, &t) == 1 && t == 0x3000);
    const uint8_t jne8[] = {0x75, 0x05};
    check("decode_jcc_rel8", vkx_hooks_test_decode(jne8, sizeof jne8, 0x100, &t) == 1 && t == 0x107);
    const uint8_t je32[] = {0x0f, 0x84, 0x00, 0x01, 0x00, 0x00};
    check("decode_jcc_rel32", vkx_hooks_test_decode(je32, sizeof je32, 0x100, &t) == 1 && t == 0x206);
    const uint8_t cmp[] = {0x83, 0x3d, 0x20, 0x00, 0x00, 0x00, 0x01}; // cmp dword [rip+0x20], 1
    check("decode_rip_relative_with_imm8", vkx_hooks_test_decode(cmp, sizeof cmp, 0x500, &t) == 1 && t == 0x527);
    const uint8_t reg[] = {0x48, 0x89, 0xc3}; // mov rbx, rax: no address
    check("decode_refuses_register_operand", vkx_hooks_test_decode(reg, sizeof reg, 0, &t) == 0);
    check("every_stream_jump_names_a_host_function", vkx_hooks_test_functions("stream") == 0);
    check("every_memory_jump_names_a_host_function", vkx_hooks_test_functions("memory") == 0);
    check("every_ported_graphics_jump_names_a_host_function", vkx_hooks_test_functions("graphics") == 0);
    check("every_timing_jump_names_a_host_function", vkx_hooks_test_functions("timing") == 0);
}

// 0.17: the per-setting overrides parse at bind (-2 and why), before the image is looked at (-1: no PE here).
void preset_fields_checks() {
    VkxHookSwitches sw{sizeof(VkxHookSwitches)};
    vkx_hooks_default_switches(&sw);
    check("default_fov_scale_is_100", sw.fov_scale_pct == 100 && sw.fps_limit == 0 && !sw.preset_fields);
    const auto bind = [&](const char* fields) {
        sw.preset_fields = fields;
        return vkx_hooks_bind(nullptr, 0, "graphics", &sw);
    };
    check("preset_fields_accepts_known_settings",
          bind("motion_blur=off,sharpen=on,lod_scale=125,gi_quality=high,rt_shadows=off") == -1 &&
              std::string(vkx_hooks_switches_error()).empty());
    check("preset_fields_accepts_empty", bind("") == -1);
    check("preset_fields_refuses_unknown_key", bind("bloom=off") == -2 &&
                                                   std::string(vkx_hooks_switches_error()).find("bloom") !=
                                                       std::string::npos);
    check("preset_fields_refuses_unknown_value", bind("motion_blur=high") == -2);
    check("preset_fields_refuses_lod_out_of_range", bind("lod_scale=500") == -2);
    check("preset_fields_refuses_no_equals", bind("sharpen") == -2);
}

// The interface plane at native display sizes (preset_overrides.h): asked for at every size but 3840x2160, with the
// UI pool sized for its two 3840x2160 buffers and two targets at the display's size.
void interface_plane_checks() {
    using namespace host::app;
    using namespace host::gfx;
    ultrawide_layout_configure(3840, 2560, false);
    auto tall = ultrawide_layout_config();
    check("three_two_full_width", tall.active && tall.safezone_w == 3840 && tall.ndc_x_scale == 1.0f &&
          ultrawide_get_display_aspect() == 1.5f && !tall.interface_plane);
    check("three_two_display_budget", interface_plane_ui_pool_bytes(3840, 2560, false) == (76u << 20) &&
          interface_plane_ui_pool_bytes(3840, 2560) == (140u << 20));
    check("three_two_bounds", is_three_two(3000, 2000) && !is_three_two(3843, 2562) && !is_three_two(1920, 1200));
    ultrawide_layout_configure(1920, 1200, true);
    auto sixteen_ten = ultrawide_layout_config();
    check("sixteen_ten_full_width", sixteen_ten.active && sixteen_ten.safezone_w == 1920 &&
          sixteen_ten.ndc_x_scale == 1.0f && ultrawide_get_display_aspect() == 1.6f && !sixteen_ten.hud_edges);
    check("sixteen_ten_bounds", is_native_tall(1920, 1200) && is_native_tall(3840, 2400) && is_native_tall(1280, 800) &&
          is_native_tall(3000, 2000) && !is_native_tall(1920, 1080) && !is_native_tall(1200, 750) &&
          !is_native_tall(3842, 2401) && !is_ultrawide_resolution(1920, 1200));
    // No edges canvas at 16:10: the interface plane stays 3840x2160, fitted inside the taller display.
    const auto tall_plane = interface_plane_size(2560, 1600, true);
    check("sixteen_ten_plane_stays_16_9", tall_plane.width == 3840 && tall_plane.height == 2160);
    check("sixteen_ten_display_budget", interface_plane_ui_pool_bytes(3840, 2400, false) > (64u << 20));
    ultrawide_layout_configure(1920, 1080, false);
    check("sixteen_nine_untouched", !ultrawide_layout_config().active);
    ultrawide_layout_configure(1920, 1080, false);
    D3D12XboxPresentPlaneParams planes[2]{};
    check("present_sdr_picture_first", present_picture_plane(2, planes) == 0);
    planes[1].color_space = 0xc;
    check("present_hdr_picture_second", present_picture_plane(2, planes) == 1 && present_picture_plane(1, planes) == 0);
    planes[0].color_space = 0xc;
    planes[1].color_space = 0;
    check("present_hdr_picture_first", present_picture_plane(2, planes) == 0);
    const auto wide = fit_aspect_rect(3840, 2160, 0, 0, 5120, 1440);
    check("interface_5120_fits_centered", wide.x0 == 1280 && wide.x1 == 3840 && wide.y0 == 0 && wide.y1 == 1440);
    check("interface_plane_wanted_but_at_4k", interface_plane_wanted(3440, 1440) && interface_plane_wanted(2560, 1440) &&
                                                  interface_plane_wanted(1920, 1080) &&
                                                  !interface_plane_wanted(3840, 2160) && !interface_plane_wanted(0, 0));
    // The console's own sizes: 64 MiB is two 3840x2160 targets, 82 MiB (Series S) adds two 1920x1080 ones.
    check("interface_plane_pool_matches_the_console", interface_plane_ui_pool_bytes(1920, 1080) == 0x5200000u &&
                                                          interface_plane_ui_pool_bytes(3840, 2160) == 0x8000000u &&
                                                          interface_plane_ui_pool_bytes(3440, 1440) == 0x6a00000u &&
                                                          interface_plane_ui_pool_bytes(2560, 1440) == 94u << 20 &&
                                                          interface_plane_ui_pool_bytes(5120, 1440) == 124u << 20);
    auto settings = [](uint32_t w, uint32_t h, uint8_t* fw) {
        PresetOverrideConfig cfg;
        cfg.display_width = w;
        cfg.display_height = h;
        cfg.interface_plane = interface_plane_wanted(w, h);
        std::memset(fw, 0xee, 0x1000);
        preset_overrides_apply_to_struct(fw, cfg);
    };
    auto u32 = [](const uint8_t* fw, size_t at) {
        uint32_t v = 0;
        std::memcpy(&v, fw + at, 4);
        return v;
    };
    using namespace fw_settings_offset;
    static uint8_t fw[0x1000];
    settings(3440, 1440, fw);
    const bool plane = fw[kUiOverlay] == 1 && u32(fw, kUiOverlayWidth) == 3840u && u32(fw, kUiOverlayHeight) == 2160u &&
                       u32(fw, kResolutionWidth) == 3440u && u32(fw, kResolutionHeight) == 1440u;
    settings(3840, 2160, fw);
    const bool at_4k = fw[kUiOverlay] == 0 && u32(fw, kUiOverlayWidth) == 0xeeeeeeeeu &&
                       u32(fw, kResolutionWidth) == 3840u;
    check("interface_plane_settings", plane && at_4k);
    {
        // Pedestrian and vehicle density apart (after the population pair), and the values line shows them.
        auto i32 = [](const uint8_t* f, size_t at) {
            int32_t v = 0;
            std::memcpy(&v, f + at, 4);
            return v;
        };
        PresetOverrideConfig cfg;
        cfg.population_density = "high";
        cfg.ped_density = "low";
        std::memset(fw, 0, sizeof fw);
        check("ped_density_needed", preset_overrides_needed(cfg));
        preset_overrides_apply_to_struct(fw, cfg);
        check("ped_density_alone", i32(fw, kPedDensity) == 0 && i32(fw, kVehicleDensity) == 2);
        cfg.population_density = "preset";
        cfg.ped_density = "preset";
        cfg.vehicle_density = "medium";
        std::memset(fw, 0, sizeof fw);
        int32_t ped = 3;
        std::memcpy(fw + kPedDensity, &ped, 4);
        preset_overrides_apply_to_struct(fw, cfg);
        check("vehicle_density_alone", i32(fw, kPedDensity) == 3 && i32(fw, kVehicleDensity) == 1);
        const std::string line = preset_values_line(fw);
        check("preset_values_line", line.find("ped_density=3 vehicle_density=1 ") != std::string::npos &&
                                        line.find("lod_scale=0.000 ") == 0);
    }

    // The HUD at the screen edges: the canvas at the display's shape and 4K height.
    auto size_is = [](InterfacePlaneSize s, uint32_t w, uint32_t h) { return s.width == w && s.height == h; };
    check("plane_size_edges", size_is(interface_plane_size(3440, 1440, true), 5160, 2160) &&
                                  size_is(interface_plane_size(2560, 1080, true), 5120, 2160) &&
                                  size_is(interface_plane_size(5120, 1440, true), 7680, 2160) &&
                                  size_is(interface_plane_size(5120, 2160, true), 5120, 2160));
    check("plane_size_centred", size_is(interface_plane_size(3440, 1440, false), 3840, 2160) &&
                                    size_is(interface_plane_size(2560, 1440, true), 3840, 2160) &&
                                    size_is(interface_plane_size(1920, 1200, true), 3840, 2160) &&
                                    size_is(interface_plane_size(3840, 2560, true), 3840, 2160));
    // HUD scale: 150 % at 3440x1440 is the display itself; 80 % hits the 6450x2700 cap exactly or below it.
    const auto s80 = interface_plane_size(5120, 1440, true, 80);
    check("plane_size_hud_scale", size_is(interface_plane_size(3440, 1440, true, 150), 3440, 1440) &&
                                      size_is(interface_plane_size(3440, 1440, true, 125), 4128, 1728) &&
                                      size_is(interface_plane_size(3440, 1440, true, 80), 6450, 2700) &&
                                      size_is(interface_plane_size(3440, 1440, true, 0), 5160, 2160) &&
                                      size_is(interface_plane_size(3440, 1440, true, 300), 3440, 1440) &&
                                      uint64_t(s80.width) * s80.height <= 6450ull * 2700ull && s80.width > 7680 &&
                                      s80.width % 2 == 0 && s80.height % 2 == 0);
    check("plane_pool_edges", interface_plane_ui_pool_bytes(3440, 1440, 5160, 2160) == 0x8000000u &&
                                  interface_plane_ui_pool_bytes(2560, 1080, 5120, 2160) == 108u << 20 &&
                                  interface_plane_ui_pool_bytes(5120, 1440, 7680, 2160) == 188u << 20 &&
                                  interface_plane_ui_pool_bytes(3440, 1440, 3840, 2160) ==
                                      interface_plane_ui_pool_bytes(3440, 1440));
    PresetOverrideConfig edges_cfg;
    edges_cfg.display_width = 3440;
    edges_cfg.display_height = 1440;
    edges_cfg.interface_plane = true;
    edges_cfg.plane_width = 5160;
    edges_cfg.plane_height = 2160;
    std::memset(fw, 0xee, sizeof fw);
    preset_overrides_apply_to_struct(fw, edges_cfg);
    check("plane_settings_edges", fw[kUiOverlay] == 1 && u32(fw, kUiOverlayWidth) == 5160u &&
                                      u32(fw, kUiOverlayHeight) == 2160u && u32(fw, kResolutionWidth) == 3440u);
    const auto full = fit_aspect_rect(5160, 2160, 33, 0, 3406, 1412);
    check("plane_edges_fills_picture", full.x0 == 33 && full.x1 == 3406 && full.y0 == 0 && full.y1 == 1412);
}

// A single synthetic .text section. Exercise the real binder and finish path, including a host that
// declines the budget writes after a successful match. No stub or image code runs.
void swapchain_format_checks() {
    // Issue 22: a compositor that lists BGRA8 before RGBA8 got a BGRA8 swapchain, and frame generation skipped every
    // frame with reason=unsupported_format when the present queue had no graphics. SDR now prefers RGBA8.
    const VkColorSpaceKHR srgb = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    const auto pick = [](std::vector<VkSurfaceFormatKHR> f, bool hdr) {
        return host::gfx::select_swapchain_surface_format(f, hdr).format;
    };
    check("swapchain prefers RGBA8 when BGRA8 is listed first",
          pick({{VK_FORMAT_B8G8R8A8_UNORM, srgb}, {VK_FORMAT_R8G8B8A8_UNORM, srgb}}, false) == VK_FORMAT_R8G8B8A8_UNORM);
    check("swapchain keeps RGBA8 when it is listed first",
          pick({{VK_FORMAT_R8G8B8A8_UNORM, srgb}, {VK_FORMAT_B8G8R8A8_UNORM, srgb}}, false) == VK_FORMAT_R8G8B8A8_UNORM);
    check("swapchain takes BGRA8 when RGBA8 is not offered",
          pick({{VK_FORMAT_B8G8R8A8_SRGB, srgb}, {VK_FORMAT_B8G8R8A8_UNORM, srgb}}, false) == VK_FORMAT_B8G8R8A8_UNORM);
    check("HDR still prefers A2B10G10R10",
          pick({{VK_FORMAT_B8G8R8A8_UNORM, srgb}, {VK_FORMAT_R8G8B8A8_UNORM, srgb},
                {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT}}, true) ==
              VK_FORMAT_A2B10G10R10_UNORM_PACK32);
}

void interface_budget_checks() {
    using namespace host::app::fw_settings_offset;
    constexpr uint32_t budget = 0x700, pool = budget - 0x1cf;
    constexpr uint8_t sizes[] = {0xb8, 0, 0, 0x20, 5, 0xb9, 0, 0, 0, 4, 0x48, 0x8d, 0x15, 1, 2, 3, 4,
                                 0x49, 0x89, 0xf8, 0x48, 0x0f, 0x45, 0xc8, 0x48, 0x89, 0x4f, 8};
    constexpr uint8_t slack[] = {72, 139, 68, 36, 120, 72, 43, 68, 36, 112, 72, 3, 5, 1, 2, 3, 4,
                                 72, 61, 255, 255, 31, 0, 118, 1, 204};
    constexpr uint8_t preset[] = {73, 139, 87, 8, 72, 137, 241, 73, 137, 192, 73, 137, 249, 198, 68, 36, 32, 0,
                                  232, 225, 141, 48, 2, 72, 139, 124, 36, 64, 137, 198, 235, 2, 49, 246, 76, 137, 116, 36, 40};
    VkxHookSwitches sw{sizeof(sw)};
    vkx_hooks_default_switches(&sw);
    sw.display_width = 2560;
    sw.display_height = 1440;
    uint32_t expect_pool = 0, expect_plane_w = 3840;
    auto run = [&](std::initializer_list<uint32_t> offsets, bool extended, bool place = true) {
        uint8_t pe[0x1000]{};
        auto put = [&](size_t at, uint32_t v) { std::memcpy(pe + at, &v, 4); };
        put(0, 0x5a4d);
        put(0x3c, 0x80);
        put(0x80, 0x4550);
        put(0x86, 1);
        std::memcpy(pe + 0x98, ".text", 5);
        put(0x98 + 12, 0x100);
        put(0x98 + 16, sizeof(pe) - 0x100);
        put(0x98 + 20, 0x100);
        std::memcpy(pe + budget, slack, sizeof slack);
        std::memcpy(pe + 0x900, preset, sizeof preset);
        for (auto off : offsets)
            std::memcpy(pe + off, sizes, sizeof sizes);
        const int n = vkx_hooks_bind(pe, sizeof pe, "graphics", &sw);
        bool budget_ok = false, preset_ok = false;
        for (int i = 0; i < n; ++i) {
            VkxHookSite site{sizeof(site)};
            if (vkx_hooks_site(i, &site) || !site.bound || !site.wanted)
                continue;
            if (!std::strcmp(site.name, "graphics.native-display-resolution"))
                preset_ok = vkx_hooks_applied(i, 0x140000000, 0x140000000, nullptr, 0) == 1;
            if (std::strcmp(site.name, "graphics.native-display-buffer-budget"))
                continue;
            auto write = [&](int k, uint32_t at, const char* bytes, size_t len) {
                const auto& w = site.writes[k];
                return w.rva == at && w.expect_len == len && !std::memcmp(w.expect, pe + at, len) &&
                       w.bytes_len == len && !std::memcmp(w.bytes, bytes, len);
            };
            const uint32_t pool_bytes = expect_pool ? expect_pool : sw.display_width == 3840 ? 0x8000000u : 0x5e00000u;
            char pool_size[4];
            std::memcpy(pool_size, &pool_bytes, 4);
            budget_ok = site.write_count == (extended ? 3u : 1u) && write(0, budget + 23, "\x90\x90\x90", 3) &&
                        (!extended || (write(1, pool + 1, pool_size, 4) && write(2, pool + 6, pool_size, 4))) &&
                        (!place || vkx_hooks_applied(i, 0x140000000, 0x140000000, nullptr, 0) == 2);
        }
        if (!budget_ok || !preset_ok || vkx_hooks_finish(0x140000000, nullptr, 0))
            return false;
        uint8_t fw[0x1000];
        std::memset(fw, 0xee, sizeof fw);
        host_preset_overrides_on_applied(fw);
        uint32_t plane_w = 0;
        std::memcpy(&plane_w, fw + kUiOverlayWidth, 4);
        return fw[kUiOverlay] == (extended && place) &&
               (extended && place ? plane_w == expect_plane_w : fw[kUiOverlayWidth + 1] == 0xee);
    };
    check("interface_budget_three_writes", run({pool}, true));
    check("interface_budget_not_placed", run({pool}, true, false));
    check("interface_budget_missing", run({}, false));
    check("interface_budget_ambiguous", run({pool, pool + 64}, false));
    check("interface_budget_after_assert", run({budget + 64}, false));
    check("interface_budget_out_of_reach", run({budget - 0x401}, false));
    check("interface_plane_default_on", sw.interface_plane == 1 && VKX_ABI_MINOR >= 28);
    sw.interface_plane = 0;
    check("interface_budget_off_original_only", run({pool}, false));
    static_assert(offsetof(VkxHookSwitches, interface_plane) == 96 && offsetof(VkxHookSwitches, hud_edges) == 100 &&
                  sizeof(VkxHookSwitches) == 112);
    sw.struct_size = offsetof(VkxHookSwitches, interface_plane);
    sw.fov_scale_pct = 0;
    vkx_hooks_default_switches(&sw);
    check("interface_old_caller_canary", sw.interface_plane == 0 && sw.fov_scale_pct == 100);
    sw.display_width = 2560;
    sw.display_height = 1440;
    check("interface_old_caller_defaults_on", run({pool}, true));
    sw.struct_size = sizeof(sw);
    sw.interface_plane = 1;
    sw.display_width = 3840;
    sw.display_height = 2160;
    check("interface_budget_4k_original_only", run({pool}, false));
    sw.frame_generation = 1;
    check("interface_4k_fg_separate", run({pool}, true));
    check("interface_4k_fg_missing_budget", run({}, false));
    sw.interface_plane = 0;
    check("interface_4k_fg_manual_off", run({pool}, false));

    // 0.44, the HUD at the screen edges: a 5160x2160 plane at 3440x1440 and the UI pool for it (128 MiB).
    sw.interface_plane = 1;
    sw.frame_generation = 0;
    sw.display_width = 3440;
    sw.display_height = 1440;
    sw.ultrawide = 1;
    check("hud_edges_default_off", sw.hud_edges == 0 && sw.hud_scale_pct == 100 && VKX_ABI_MINOR >= 44);
    expect_pool = 0x6a00000u;
    check("hud_centred_plane_3840", run({pool}, true));
    sw.hud_edges = 1;
    expect_pool = 0x8000000u;
    expect_plane_w = 5160;
    check("hud_edges_plane_5160", run({pool}, true));
    sw.ultrawide = 0;
    expect_pool = 0x6a00000u;
    expect_plane_w = 3840;
    check("hud_edges_needs_ultrawide", run({pool}, true));
    sw.ultrawide = 1;
    sw.display_width = 2560;
    expect_pool = 0;
    check("hud_edges_16_9_keeps_3840", run({pool}, true));
    // An 0.43 caller: its struct_size (104) covers hud_edges, which lies in its tail padding; it is not read.
    sw.display_width = 3440;
    sw.struct_size = 104;
    sw.hud_edges = 0x5a5a5a5a;
    expect_pool = 0x6a00000u;
    check("hud_edges_043_caller_padding_ignored", run({pool}, true));
    sw.struct_size = 104;
    sw.hud_scale_pct = 7;
    vkx_hooks_default_switches(&sw);
    check("hud_edges_043_defaults_untouched", sw.hud_scale_pct == 7);
    sw.struct_size = sizeof(sw);
    sw.hud_edges = 0;
    sw.hud_scale_pct = 100;
    sw.ultrawide = 0;
    expect_pool = 0;
}

// The shared port's check (test_game_events.cpp 3c): physical entries (R14 >= RAX) retire [RCX, RCX + R9), virtual
// ones nothing; the replayed cmov selects the size, stored at rdi+0xbc20, with the stock flags; everything else kept.
void release_small_slab() {
    struct Ret {
        uint64_t va, bytes, seq;
    };
    static std::vector<Ret> rets;
    rets.clear();
    host::app::GameEventSink sink{};
    sink.retire_subpages = [](void*, uint64_t va, uint64_t bytes, uint64_t seq) noexcept {
        rets.push_back({va, bytes, seq});
    };
    host::app::game_events_set_sink(sink);
    host::app::game_events_reset_stats();
    host::app::game_events_bind_release_small_slab_for_test(reinterpret_cast<uint64_t>(&test_jmp_site_resume));
    static uint64_t alloc_ctx[0xbc30 / 8];
    auto run = [&](uint64_t r14, uint64_t rax, RegState& in, RegState& out) {
        init_sentinels(in);
        in.rdi = reinterpret_cast<uint64_t>(alloc_ctx);
        in.r14 = r14;
        in.rax = rax;
        in.rcx = 0x10005000300ull;
        in.rdx = 0x2a0;
        in.r9 = 0x300;
        alloc_ctx[0xbc20 / 8] = 0;
        test_run_jmp_site(&in, &out, host::app::game_events_release_small_slab_entry());
    };
    RegState in_p{}, out_p{}, in_v{}, out_v{};
    run(5, 2, in_p, out_p);
    const uint64_t rsp_p = g_test_entry_rsp, stored_p = alloc_ctx[0xbc20 / 8];
    const bool phys = rets.size() == 1 && rets[0].va == 0x10005000300ull && rets[0].bytes == 0x300 &&
                      out_p.rdx == 0x300 && stored_p == 0x300 && (out_p.rflags & 0x41u) == 0;
    run(1, 2, in_v, out_v);
    const uint64_t rsp_v = g_test_entry_rsp, stored_v = alloc_ctx[0xbc20 / 8];
    const bool virt = rets.size() == 1 && out_v.rdx == 0x2a0 && stored_v == 0x2a0 && (out_v.rflags & 0x41u) == 0x1u;
    auto same = [](const RegState& in, const RegState& out, uint64_t rsp) {
        bool xmm = true;
        for (int i = 0; i < 16; ++i)
            xmm &= in.xmm[i] == out.xmm[i];
        return xmm && out.rax == in.rax && out.rbx == in.rbx && out.rcx == in.rcx && out.rsi == in.rsi &&
               out.rdi == in.rdi && out.rbp == in.rbp && out.rsp == rsp && out.r8 == in.r8 && out.r9 == in.r9 &&
               out.r10 == in.r10 && out.r11 == in.r11 && out.r12 == in.r12 && out.r13 == in.r13 && out.r14 == in.r14 &&
               out.r15 == in.r15;
    };
    const auto st = host::app::game_events_stats();
    host::app::game_events_clear_sink();
    char d[160];
    std::snprintf(d, sizeof d, "phys=%d virt=%d regs=%d/%d calls=%llu", int(phys), int(virt),
                  int(same(in_p, out_p, rsp_p)), int(same(in_v, out_v, rsp_v)),
                  static_cast<unsigned long long>(st.small_slab_calls));
    check("release_small_slab_retires_physical_chunks_and_replays_size_select",
          phys && virt && same(in_p, out_p, rsp_p) && same(in_v, out_v, rsp_v) && st.small_slab_calls == 1 &&
              st.small_slab_bytes == 0x300,
          d);
}

// The shared port's check (test_game_events.cpp, mip block): the freed block's guest address and size reach the sink,
// and the replayed bucket test sets the flags the stock code branches on.
void free_mip_block() {
    struct Seen {
        uint64_t va = 0;
        uint32_t bytes = 0, calls = 0;
    } seen;
    host::app::GameEventSink sink{};
    sink.ctx = &seen;
    sink.free_mip_block = [](void* ctx, uint64_t va, uint32_t bytes) noexcept {
        auto& r = *static_cast<Seen*>(ctx);
        r.va = va;
        r.bytes = bytes;
        ++r.calls;
    };
    host::app::game_events_set_sink(sink);
    host::app::PatchSite site;
    site.resume = reinterpret_cast<uint64_t>(&test_block_resume);
    std::string unused;
    host::app::game_events_on_free_mip_block_applied(site, unused);
    bool ok = true;
    for (uint32_t bytes : {0x2000u, 0x10000u, 0x18000u, 0x40000u}) {
        const uint64_t va = 0x14001234000ull + bytes;
        const uint32_t slab = test_mip_block(va, bytes, host::app::game_events_free_mip_block_entry());
        ok &= seen.va == va && seen.bytes == bytes && slab == unsigned(bytes < 0x10000 || bytes == 0x18000);
    }
    host::app::game_events_clear_sink();
    check("free_mip_block_observes_guest_address_and_replays_bucket_selection", ok && seen.calls == 4);
}

void start_diagnostics_checks() {
    using host::gfx::BreadcrumbMode;
    VkxStartConfig start{};
    host::app::TranslatorConfig translator;
    auto config = [&] {
        translator = {};
        host::gfx::VkBackendConfig vk;
        if (!vkx::apply_start_diagnostics(start, vk, translator)) std::abort();
        return vk;
    };
    static_assert(offsetof(VkxStartConfig, checking) == 208 && offsetof(VkxStartConfig, diagnostics) == 216);
    static_assert(offsetof(VkxStartConfig, reflex) == 320 && offsetof(VkxStartConfig, nvperf) == 336 && offsetof(VkxStartConfig, no_batch_shader) == 360 && offsetof(VkxStartConfig, fsr) == 368 && offsetof(VkxStartConfig, motion_fg) == 392 && offsetof(VkxStartConfig, disable_anti_lag) == 396 && offsetof(VkxStartConfig, radeon_fg_dir) == 400 && offsetof(VkxStartConfig, hud_transparency_plus_one) == 408 && offsetof(VkxStartConfig, vsync) == 412 && offsetof(VkxStartConfig, anr_worker) == 416 && offsetof(VkxStartConfig, anr_generated) == 424 && offsetof(VkxStartConfig, rt_pool_isolate) == 428 && sizeof(VkxStartConfig) == 432 && offsetof(VkxDiagnostics, shader_hashes) == 40);
    start.reflex = start.fg_pacing = start.custom_compute_only = 1;
    start.struct_size = 320;
    using host::gfx::LowLatencyMode;
    auto vk = config();
    check("old_start_ignores_performance_tail", vk.display.low_latency == LowLatencyMode::On && !vk.display.fg_pacing &&
          !translator.custom_compute_only);
    start.struct_size = sizeof(start);
    vk = config();
    check("reflex_off_pace_compute_only", vk.display.low_latency == LowLatencyMode::Off && vk.display.fg_pacing &&
          translator.custom_compute_only);
    start.rt_pool_lookback = 2;
    start.profile_lazy = 1;
    vk = config();
    check("profiling_options", vk.perf.rt_pool_lookback == 2 && vk.perf.profile_lazy);
    check("defer_cold_compute_requires_bytecode", vk.perf.defer_cold_compute(true) &&
          !vk.perf.defer_cold_compute(false));
    start.rt_pool_lookback = 9;
    check("reject_excessive_overlap", !vkx::apply_start_diagnostics(start, vk, translator));
    start.rt_pool_lookback = start.profile_lazy = 0;
    check("default_compute_stays_eager", !config().perf.defer_cold_compute(true));
    start.reflex = 2;
    check("reflex_boost", config().display.low_latency == LowLatencyMode::Boost);
    start.reflex = 3;
    check("refuse_unknown_reflex", !vkx::apply_start_diagnostics(start, vk, translator));
    start.reflex = start.fg_pacing = start.custom_compute_only = 0;
    vk = config();
    check("zeroed_start_keeps_list_without_checking", vk.diag.breadcrumb_mode == BreadcrumbMode::List &&
          !vk.memory_write_guard && !vk.fault.compact && !translator.sampler_faults);
    check("recording_probes_off", !vk.diag.draw_reemit && !vk.diag.late_draw_reset &&
          !vk.diag.no_compute_batch && !vk.diag.indirect_sentinel);
    for (uint32_t m = 1; m <= 0x400; m <<= 1) {
        start.diagnostics.recording_flags = m;
        auto one = config();
        check("one_recording_group", one.diag.draw_reemit == m && one.diag.refresh_draw_arguments() == (m == 0x400) &&
              !one.diag.late_draw_reset &&
              !one.diag.no_compute_batch && !one.diag.indirect_sentinel);
    }
    start.diagnostics.recording_flags = 0xfff;
    vk = config();
    check("reported_late_reset", vk.diag.draw_reemit == 0x7ff && vk.diag.late_draw_reset &&
          !vk.diag.refresh_draw_arguments());
    start.diagnostics.recording_flags = 0x37ff;
    vk = config();
    check("current_draw_and_compute_controls", vk.diag.draw_reemit == 0x7ff && vk.diag.refresh_draw_arguments() &&
          vk.diag.no_compute_batch && vk.diag.indirect_sentinel);
    start.diagnostics.recording_flags = 0x100000;
    vk = config();
    check("rolling_history_only", vk.performance_history && !translator.loop_guard && !vk.diag.draw_reemit);
    start.diagnostics.recording_flags = 0x200000;
    vk = config();
    check("compute_reemit_keeps_batching", vk.diag.compute_reemit && !vk.diag.no_compute_batch &&
          !vk.diag.null_table_zero_span && !vk.diag.push_history && !vk.fault.nv_diagnostics && !vk.diag.draw_reemit);
    start.diagnostics.recording_flags = 0x1c00000;
    vk = config();
    check("push_probes_keep_batching", !vk.diag.compute_reemit && !vk.diag.no_compute_batch &&
          vk.diag.null_table_zero_span && vk.diag.push_history && vk.fault.nv_diagnostics);
    start.diagnostics.recording_flags = 0x2000000;
    vk = config();
    check("proven_paths_imply_state_probes", vk.diag.proven_paths && vk.diag.compute_reemit &&
          vk.diag.null_table_zero_span && !vk.diag.no_compute_batch && !vk.diag.push_history);
    start.diagnostics.recording_flags = 0x2001000;
    vk = config();
    check("proven_paths_with_batching_off", vk.diag.proven_paths && vk.diag.no_compute_batch);
    start.diagnostics.recording_flags = 0x10000000; // bit 26 is the pool switch (0.41), 27 the hazard log (0.42)
    check("refuse_unknown_push_probe", !vkx::apply_start_diagnostics(start, vk, translator));
    start.diagnostics.recording_flags = 0xfc000;
    start.no_batch_shader = 0x1234;
    vk = config();
    check("independent_compute_guards", vk.diag.indirect_guard && !vk.diag.indirect_sentinel &&
          vk.diag.descriptor_guard && vk.diag.heap_watch && vk.rt.no_update_compaction &&
          translator.loop_guard && translator.sampler_faults && vk.stop_on_sampler_fault && !vk.diag.no_compute_batch && vk.diag.no_batch_shader == 0x1234);
    start.struct_size = 360;
    check("ignore_new_hash_for_031", !config().diag.no_batch_shader);
    start.struct_size = sizeof(start);
    start.no_batch_shader = 0;
    start.diagnostics.recording_flags = 0;
    start.breadcrumbs = VKX_BREADCRUMBS_OFF;
    check("start_can_disable_breadcrumbs", config().diag.breadcrumb_mode == BreadcrumbMode::Off);
    start.checking = 1;
    start.breadcrumbs = VKX_BREADCRUMBS_FULL;
    vk = config();
    check("start_selects_per_op_breadcrumbs", vk.diag.breadcrumb_mode == BreadcrumbMode::Full);
    check("start_enables_device_checking", !vk.use_explicit_memory_options && vk.memory_write_guard && vk.fault.compact);
    check("checking_translations_report_unwritten_samplers", translator.sampler_faults);
    start.capture_dir = "capture";
    start.capture_watch = "1920x1080:960,540:4";
    auto& d = start.diagnostics;
    d.fault_history = d.fault_checkpoints = d.sync_validation = d.log_probes = 1;
    d.first_frame = 2;
    d.frame_count = 9;
    d.busy_relative = 1;
    vk = config();
    check("startup_capture_keeps_watch", vk.capture_hotkey && vk.capture.frame_spec == "busy+2-10" &&
          vk.capture.watch_draws && vk.capture.watch_x == 960 && vk.capture.capture_images);
    check("one_radius_is_square", vk.capture.watch_rx == 4 && vk.capture.watch_ry == 4);
    // A rectangle over the bottom centre of a 4K interface plane, and the cap on each radius.
    start.capture_watch = "3840x2160:1920,1950:240,120";
    vk = config();
    check("watch_rectangle", vk.capture.watch_draws && vk.capture.watch_w == 3840 && vk.capture.watch_y == 1950 &&
          vk.capture.watch_rx == 240 && vk.capture.watch_ry == 120);
    start.capture_watch = "3840x2160:1920,1950:999,300";
    vk = config();
    check("watch_radii_capped", vk.capture.watch_rx == host::gfx::FrameCaptureConfig::kMaxWatchRadius &&
          vk.capture.watch_ry == host::gfx::FrameCaptureConfig::kMaxWatchRadius);
    start.capture_watch = "3840x2160:1920,1950";
    vk = config();
    check("watch_default_radius", vk.capture.watch_rx == 8 && vk.capture.watch_ry == 8);
    start.capture_watch = "3840x2160:3840,1950:4";
    vk = config();
    check("watch_outside_refused", !vk.capture.watch_draws && vk.capture.watch_w == 0);
    start.capture_watch = "1920x1080:960,540:4";
    vk = config();
    check("start_forwards_gpu_diagnostics", vk.fault.history && vk.fault.checkpoints && vk.log_probes &&
          vk.enable_sync_validation && vk.fault.compact);
    d.shader_count = 2;
    d.shader_hashes[0] = 123;
    d.shader_hashes[1] = 456;
    d.packet_limit = 2;
    vk = config();
    check("packet_filters_and_budget", vk.capture.dispatch_packet && vk.capture.packet_max_dispatches == 2 &&
          !vk.capture.watch_draws && !vk.capture.capture_images && vk.capture.matches_focus_hash(123) &&
          vk.capture.builds_graphics_packet({789, 456}) && !vk.capture.builds_graphics_packet({789}));
    start.struct_size = 216;
    vk = config();
    check("v028_preserves_f7_only", vk.capture_hotkey && vk.capture.watch_draws && vk.capture.frame_spec.empty() &&
          !vk.capture.dispatch_packet && !vk.fault.history && !vk.enable_sync_validation && !vk.log_probes);
    start.struct_size = sizeof(start);
    auto refused = [&] {
        host::gfx::VkBackendConfig invalid;
        return !vkx::apply_start_diagnostics(start, invalid, translator);
    };
    d.recording_flags = 0x800;
    check("reject_late_without_full_mask", refused());
    d.recording_flags = 0x80000000u;
    check("reject_unknown_recording_bit", refused());
    d.recording_flags = 0x10000000u;
    check("reject_bit_28", refused());
    d.recording_flags = 0;
    check("pool_sharing_by_default", !config().diag.rt_pool_no_alias && !config().continue_past_alias);
    d.recording_flags = 0x8000000u;
    check("bit_27_logs_pool_hazards_and_continues", config().continue_past_alias && !config().diag.rt_pool_no_alias);
    d.recording_flags = 0x4000000u;
    check("bit_26_stops_pool_sharing", config().diag.rt_pool_no_alias);
    start.rt_pool_isolate = 0xA0102011u;
    check("pool_isolate_word_forwarded", config().diag.rt_pool_isolate == 0xA0102011u);
    start.rt_pool_isolate = 0;
    d.recording_flags = 0;
    d.shader_count = 9;
    check("reject_oversize_focus", refused());
    d.shader_count = 2;
    d.shader_hashes[1] = 123;
    check("reject_duplicate_focus", refused());
    d.shader_hashes[1] = 0;
    check("reject_zero_focus", refused());
    d.shader_count = 1;
    start.capture_dir = nullptr;
    check("reject_packet_without_directory", refused());
    start.struct_size = offsetof(VkxStartConfig, checking);
    vk = config();
    check("old_start_ignores_diagnostic_tail", vk.diag.breadcrumb_mode == BreadcrumbMode::List &&
          !vk.memory_write_guard && !vk.fault.compact && !translator.sampler_faults);
}

void native_rt_pool_checks() {
    using namespace host::app;
    dlss_seam_reset_for_test();
    // Hooks bind before vkx_start, so the scale query cannot see the device yet.
    constexpr uint64_t required_bytes = 0x69c60000; // 4K native HDR commit, 192 resources
    const auto frames = dlss_seam_query_rt_pool_target_frames(3840, 2160);
    check("native_4k_pool_before_device", frames * 65536 >= required_bytes && frames % kRtPoolChunkFrames == 0);
    uint64_t* ids = nullptr;
    dlss_seam_set_rt_pool_target_for_test(&ids, frames);
    const auto allocated = dlss_alloc_rt_pool_frames();
    check("native_4k_pool_ids_cover_commit", allocated == frames && allocated >= required_bytes / 65536 && ids &&
          ids[allocated - 1] == (kSyntheticRtPoolFrameTag | (allocated - 1)));
    DlssSeamHooks hooks{};
    hooks.query_optimal = [](uint32_t w, uint32_t h, uint32_t& rw, uint32_t& rh, float&) {
        rw = w;
        rh = h;
        return true;
    };
    dlss_seam_set_hooks_for_test(hooks);
    check("native_4k_pool_after_query", dlss_seam_query_rt_pool_target_frames(3840, 2160) == frames);
    check("native_1440_pool_unchanged", dlss_seam_query_rt_pool_target_frames(2560, 1440) == 0x5400);
    dlss_seam_set_rt_pool_mb(2048);
    check("native_pool_honors_larger_capacity", dlss_seam_query_rt_pool_target_frames(3840, 2160) == 2048 * 16);
    dlss_seam_set_rt_pool_mb(0);
    dlss_seam_reset_for_test();
}

// graphics.rt-pool-grow (rules/graphics.rt-pool-grow.toml): the stub runs at grcRtPool_CommitGroup 0x142473e74 with
// rax = the group's peak bytes and rbp = the commit's frame. It stores rax at [rbp-0x20] as the covered instruction
// did and goes to `fits` or `trap`. The runner below gives it that entry state and reports where it went.
struct GrowRun {
    int went = 0;            // 1 fits, 2 trap
    uint64_t frame_slot = 0; // [rbp-0x20] after the stub
    uint64_t rbx = 0, rsi = 0, rdi = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0;
};
__attribute__((noinline)) GrowRun run_grow_stub(uint64_t asked, uint64_t* held) {
    alignas(16) uint64_t frame[16]{};
    GrowRun out{};
    uint64_t fits = 0, trap = 0;
    asm volatile("lea 1f(%%rip), %[f]\n"
                 "lea 2f(%%rip), %[t]\n"
                 : [f] "=r"(fits), [t] "=r"(trap));
    host::app::RtPoolHooksTestBindings b{};
    b.grow_held = reinterpret_cast<uint64_t>(held);
    b.grow_fits = fits;
    b.grow_trap = trap;
    host::app::rt_pool_hooks_bind_for_test(b);
    struct Args {
        uint64_t asked;
        uint64_t rbp;
        void* entry;
        GrowRun* out;
    } args{asked, reinterpret_cast<uint64_t>(&frame[8]), host::app::rt_pool_grow_entry(), &out};
    asm volatile("push %%rbp\n"
                 "push %%rbx\n"
                 "push %%r12\n"
                 "push %%r13\n"
                 "push %%r14\n"
                 "push %%r15\n"
                 "push %%rsi\n"
                 "push %%rdi\n"
                 "push %[a]\n"
                 "sub $8, %%rsp\n" // 16-byte aligned at the jump, as in the commit
                 "mov %[a], %%r10\n"
                 "mov $0x1111, %%rbx\n"
                 "mov $0x2222, %%rsi\n"
                 "mov $0x3333, %%rdi\n"
                 "mov $0x4444, %%r12\n"
                 "mov $0x5555, %%r13\n"
                 "mov $0x6666, %%r14\n"
                 "mov $0x7777, %%r15\n"
                 "mov 0(%%r10), %%rax\n"
                 "mov 8(%%r10), %%rbp\n"
                 "jmp *16(%%r10)\n"
                 "1:\n"
                 "mov $1, %%eax\n"
                 "jmp 3f\n"
                 "2:\n"
                 "mov $2, %%eax\n"
                 "3:\n"
                 "mov 8(%%rsp), %%r10\n"
                 "mov 24(%%r10), %%r10\n"
                 "mov %%eax, 0(%%r10)\n"
                 "mov %%rbx, 16(%%r10)\n"
                 "mov %%rsi, 24(%%r10)\n"
                 "mov %%rdi, 32(%%r10)\n"
                 "mov %%r12, 40(%%r10)\n"
                 "mov %%r13, 48(%%r10)\n"
                 "mov %%r14, 56(%%r10)\n"
                 "mov %%r15, 64(%%r10)\n"
                 "add $16, %%rsp\n"
                 "pop %%rdi\n"
                 "pop %%rsi\n"
                 "pop %%r15\n"
                 "pop %%r14\n"
                 "pop %%r13\n"
                 "pop %%r12\n"
                 "pop %%rbx\n"
                 "pop %%rbp\n"
                 :
                 : [a] "r"(&args)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    out.frame_slot = frame[8 - 4];
    return out;
}

void rt_pool_grow_checks() {
    using namespace host::app;
    dlss_seam_reset_for_test();
    // The 4K boot floor (28 chunks); the array behind it holds the whole reserve and never moves.
    const uint64_t floor = 28 * kRtPoolChunkFrames;
    uint64_t* ids = nullptr;
    dlss_seam_set_rt_pool_target_for_test(&ids, floor);
    uint64_t held = dlss_alloc_rt_pool_frames();
    const uint64_t* boot_ids = ids;
    check("rt_pool_grow_boot_count_is_the_floor", held == floor);
    check("rt_pool_grow_array_holds_the_reserve",
          ids && ids[kRtPoolReserveFrames - 1] == (kSyntheticRtPoolFrameTag | (kRtPoolReserveFrames - 1)));

    RtPoolGrowth g = dlss_rt_pool_grow(&held, floor << 16);
    check("rt_pool_grow_fits_within_the_count", g.fits && !g.grew && held == floor);
    // XeSS Native + ANR at 4K asked past the floor: one byte over grows by one 64 MiB chunk.
    g = dlss_rt_pool_grow(&held, (floor << 16) + 1);
    check("rt_pool_grow_rounds_up_to_a_chunk", g.fits && g.grew && g.held_before == floor &&
                                                   held == floor + kRtPoolChunkFrames && g.held_after == held);
    g = dlss_rt_pool_grow(&held, 0x9c400000ull); // 2,500 MiB
    check("rt_pool_grow_large_group", g.fits && g.grew && held == 40 * kRtPoolChunkFrames && ids == boot_ids);
    // Smaller groups never shrink it.
    g = dlss_rt_pool_grow(&held, 0x10000000ull);
    check("rt_pool_grow_never_shrinks", g.fits && !g.grew && held == 40 * kRtPoolChunkFrames);
    // Beyond the reserve: no fit, the count unchanged (the game's int3 follows).
    g = dlss_rt_pool_grow(&held, (kRtPoolReserveFrames << 16) + 1);
    check("rt_pool_grow_refuses_beyond_reserve", !g.fits && held == 40 * kRtPoolChunkFrames &&
                                                     g.reserve == kRtPoolReserveFrames);
    // Exactly the reserve fits.
    uint64_t held2 = floor;
    g = dlss_rt_pool_grow(&held2, kRtPoolReserveFrames << 16);
    check("rt_pool_grow_up_to_the_reserve", g.fits && held2 == kRtPoolReserveFrames);

    // The stub: covered store, decision, callee-saved registers kept.
    held = floor;
    GrowRun r = run_grow_stub(floor << 16, &held);
    check("rt_pool_grow_stub_fits", r.went == 1 && r.frame_slot == (floor << 16) && held == floor);
    r = run_grow_stub((floor + 5) << 16, &held);
    check("rt_pool_grow_stub_grows", r.went == 1 && r.frame_slot == ((floor + 5) << 16) &&
                                         held == floor + kRtPoolChunkFrames);
    r = run_grow_stub((kRtPoolReserveFrames + 1) << 16, &held);
    check("rt_pool_grow_stub_traps_beyond_reserve", r.went == 2 && held == floor + kRtPoolChunkFrames);
    check("rt_pool_grow_stub_keeps_registers", r.rbx == 0x1111 && r.rsi == 0x2222 && r.rdi == 0x3333 &&
                                                   r.r12 == 0x4444 && r.r13 == 0x5555 && r.r14 == 0x6666 &&
                                                   r.r15 == 0x7777);

    // Not vkx's array (the expand rules not placed): above the count is the game's int3.
    dlss_seam_reset_for_test();
    held = 0x2c60;
    r = run_grow_stub(0x2c61ull << 16, &held);
    check("rt_pool_grow_game_array_traps", r.went == 2 && held == 0x2c60);
    host::app::rt_pool_hooks_bind_for_test({});
    dlss_seam_reset_for_test();
}

} // namespace

int main() {
    native_rt_pool_checks();
    rt_pool_grow_checks();
    start_diagnostics_checks();
    host::app::guest_hook_configure();
    binder_checks();
    preset_fields_checks();
    interface_plane_checks();
    interface_budget_checks();
    swapchain_format_checks();
    release_small_slab();
    free_mip_block();
    std::printf("%s: %d failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
