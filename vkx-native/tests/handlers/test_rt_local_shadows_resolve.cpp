// Ported from the shared port's host/app/tests/test_rt_local_shadows_resolve.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline patch-binding and synthetic guest ABI test for `graphics.rt-local-shadows-unpack`
// and `graphics.rt-local-shadows-bind` (host/app/src/rt_local_shadows_resolve.{h,cpp},
// rt_local_shadows_resolve_stub.S).
#include "guest_hook.h"
#include "vkx_rules.h"
#include "player_hooks.h"
#include "rt_local_shadows_resolve.h"
#include "test_support/check.h"

namespace host::gfx {
class Image;
bool record_rt_local_shadow_unpack(void*, Image*, Image*, Image*, Image*, Image*) {
    return false;
}
} // namespace host::gfx

namespace host::app {
void player_hooks_set_cmd_ctx_begin_fn(uint64_t) noexcept {}
void* player_hooks_ensure_open_cmd_list(void*) noexcept {
    return nullptr;
}
host::gfx::Image* player_hooks_resolve_grc_rt_ptr_image(void*) noexcept {
    return nullptr;
}
} // namespace host::app

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void rt_local_shadows_unpack_stub();
void rt_local_shadows_bind_stub();

extern uint64_t rt_local_shadows_enabled_ptr;
extern uint64_t rt_local_shadows_trace_pairing_ptr;
extern uint64_t rt_local_shadows_secondary_pass_ptr;
extern uint64_t rt_local_shadows_denoise_format2a_ptr;
extern uint64_t rt_local_shadows_crt_tls_index_ptr;
extern uint64_t rt_local_shadows_bind_resume;

struct BindOut {
    uint64_t r8;
    uint64_t r14;
    uint64_t r15;
    uint64_t rax;
    uint64_t rbx;
};

struct UnpackOut {
    uint64_t rbx;
    uint64_t rbp;
    uint64_t rdi;
    uint64_t rsi;
    uint64_t r12;
    uint64_t r13;
    uint64_t r14;
    uint64_t r15;
};

__attribute__((ms_abi)) void rt_test_call_bind(void* trace_resolve_slot, void* banked_slot, void* fake_tls_array,
                                               uint32_t history_state, BindOut* out);
__attribute__((ms_abi)) void rt_test_call_unpack(uint8_t secondary_pass, void* fake_gfx_ctx, UnpackOut* out);
}

__asm__(".text\n"
        ".globl rt_test_call_bind\n"
        ".p2align 4\n"
        "rt_test_call_bind:\n"
        // MS-ABI: rcx=trace_resolve_slot (r8), rdx=banked_slot (rax), r8=fake_tls_array (rdx),
        //         r9d=history_state, [rsp+0x28]=BindOut* out.
        "  push %rbx\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        // After 4 pushes (32B), stack arg 5 is at [rsp + 0x28 + 32] = [rsp + 0x48].
        "  mov 0x48(%rsp), %r13\n"
        "  mov %rdx, %rax\n"
        "  mov %r8, %rdx\n"
        "  mov %rcx, %r8\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  movabs $0x5555000011110000, %r15\n"
        "  lea 1f(%rip), %r14\n"
        "  mov %r14, rt_local_shadows_bind_resume(%rip)\n"
        "  cmp $0, %r9d\n"
        "  jmp rt_local_shadows_bind_stub\n"
        "1:\n"
        "  mov %r8, 0(%r13)\n"
        "  mov %r14, 8(%r13)\n"
        "  mov %r15, 16(%r13)\n"
        "  mov %rax, 24(%r13)\n"
        "  mov %rbx, 32(%r13)\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %rbx\n"
        "  ret\n"
        ".globl rt_test_call_unpack\n"
        ".p2align 4\n"
        "rt_test_call_unpack:\n"
        // MS-ABI: cl=secondary_pass, rdx=fake_gfx_ctx, r8=UnpackOut* out.
        // Build the exact frame CShadowMask_Denoise has at 0x14142bf50 so rt_local_shadows_unpack_stub
        // pops the 8 callee-saved registers and returns directly to 2:.
        "  push %rbx\n"
        "  push %rbp\n"
        "  push %rdi\n"
        "  push %rsi\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  sub $8, %rsp\n"
        "  mov %r8, (%rsp)\n"
        // Now simulate `call CShadowMask_Denoise` pushing return address `2:`, then its prologue.
        "  lea 2f(%rip), %rax\n"
        "  push %rax\n"
        "  movabs $0x0101010101010101, %r15\n"
        "  movabs $0x0202020202020202, %r14\n"
        "  movabs $0x0303030303030303, %r13\n"
        "  movabs $0x0404040404040404, %r12\n"
        "  movabs $0x0505050505050505, %rsi\n"
        "  movabs $0x0606060606060606, %rdi\n"
        "  movabs $0x0707070707070707, %rbp\n"
        "  movabs $0x0808080808080808, %rbx\n"
        "  push %r15\n"
        "  push %r14\n"
        "  push %r13\n"
        "  push %r12\n"
        "  push %rsi\n"
        "  push %rdi\n"
        "  push %rbp\n"
        "  push %rbx\n"
        "  sub $0x78, %rsp\n"
        "  movzbl %cl, %ebp\n"
        "  mov %rdx, %rsi\n"
        "  jmp rt_local_shadows_unpack_stub\n"
        "2:\n"
        "  mov (%rsp), %rcx\n"
        "  mov %rbx, 0(%rcx)\n"
        "  mov %rbp, 8(%rcx)\n"
        "  mov %rdi, 16(%rcx)\n"
        "  mov %rsi, 24(%rcx)\n"
        "  mov %r12, 32(%rcx)\n"
        "  mov %r13, 40(%rcx)\n"
        "  mov %r14, 48(%rcx)\n"
        "  mov %r15, 56(%rcx)\n"
        "  add $8, %rsp\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rsi\n"
        "  pop %rdi\n"
        "  pop %rbp\n"
        "  pop %rbx\n"
        "  ret\n");

namespace {

uint32_t g_sink_calls = 0;
void* g_sink_last_ctx = nullptr;

void test_unpack_sink(void* gfx_ctx) noexcept {
    ++g_sink_calls;
    g_sink_last_ctx = gfx_ctx;
}

bool regs_intact(const UnpackOut& u) {
    return u.r15 == 0x0101010101010101ull && u.r14 == 0x0202020202020202ull && u.r13 == 0x0303030303030303ull &&
           u.r12 == 0x0404040404040404ull && u.rsi == 0x0505050505050505ull && u.rdi == 0x0606060606060606ull &&
           u.rbp == 0x0707070707070707ull && u.rbx == 0x0808080808080808ull;
}

} // namespace

int main() {
    uint8_t rt_enabled = 0;
    uint8_t trace_pairing = 0;
    uint8_t secondary_pass_en = 0;
    uint32_t tls_idx = 2;
    uint64_t fake_tls[4]{0xaaa0, 0xaaa1, 0xfeedfacecafe0002ull, 0xaaa3};
    uint64_t trace_resolve_rt = 0x1427000014270000ull;
    uint64_t banked_rt = 0x0488000004880000ull;
    uint64_t denoise_f2a_rt = 0xdeadbeef2a2a0000ull;
    constexpr uint64_t kOrigR15 = 0x5555000011110000ull;

    rt_local_shadows_enabled_ptr = reinterpret_cast<uint64_t>(&rt_enabled);
    rt_local_shadows_trace_pairing_ptr = reinterpret_cast<uint64_t>(&trace_pairing);
    rt_local_shadows_secondary_pass_ptr = reinterpret_cast<uint64_t>(&secondary_pass_en);
    rt_local_shadows_denoise_format2a_ptr = reinterpret_cast<uint64_t>(&denoise_f2a_rt);
    rt_local_shadows_crt_tls_index_ptr = reinterpret_cast<uint64_t>(&tls_idx);

    // 1. Bind stub: stock path when rt_enabled == 0 (ZF=1 -> trace_resolve, ZF=0 -> banked; r15 unchanged).
    {
        BindOut o0{}, o1{};
        rt_enabled = 0;
        trace_pairing = 0;
        secondary_pass_en = 1;
        rt_test_call_bind(&trace_resolve_rt, &banked_rt, fake_tls, 0u, &o0);
        rt_test_call_bind(&trace_resolve_rt, &banked_rt, fake_tls, 1u, &o1);
        const bool ok = o0.r8 == reinterpret_cast<uint64_t>(&trace_resolve_rt) && o0.r14 == trace_resolve_rt &&
                        o0.r15 == kOrigR15 && o0.rax == fake_tls[2] && o0.rbx == 0x1122334455667788ull &&
                        o1.r8 == reinterpret_cast<uint64_t>(&banked_rt) && o1.r14 == banked_rt && o1.r15 == kOrigR15 &&
                        o1.rax == fake_tls[2] && o1.rbx == 0x1122334455667788ull;
        host::test::report("rt_local_shadows_bind_stock_when_disabled", ok, "");
    }

    // 2. Bind stub: overrides to trace_resolve when rt_enabled == 1 && trace_pairing == 0; leaves r15 untouched when
    // secondary_pass_en == 0, and swaps r15 to *DenoiseFormat2ATarget when secondary_pass_en == 1.
    {
        BindOut o_no_sec{}, o_sec{};
        rt_enabled = 1;
        trace_pairing = 0;
        secondary_pass_en = 0;
        rt_test_call_bind(&trace_resolve_rt, &banked_rt, fake_tls, 2u, &o_no_sec);
        secondary_pass_en = 1;
        rt_test_call_bind(&trace_resolve_rt, &banked_rt, fake_tls, 2u, &o_sec);
        const bool ok_no_sec = o_no_sec.r8 == reinterpret_cast<uint64_t>(&trace_resolve_rt) &&
                               o_no_sec.r14 == trace_resolve_rt && o_no_sec.r15 == kOrigR15 &&
                               o_no_sec.rax == fake_tls[2] && o_no_sec.rbx == 0x1122334455667788ull;
        const bool ok_sec = o_sec.r8 == reinterpret_cast<uint64_t>(&trace_resolve_rt) &&
                            o_sec.r14 == trace_resolve_rt && o_sec.r15 == denoise_f2a_rt && o_sec.rax == fake_tls[2] &&
                            o_sec.rbx == 0x1122334455667788ull;
        host::test::report("rt_local_shadows_bind_routes_to_trace_resolve_when_rt_active", ok_no_sec, "");
        host::test::report("rt_local_shadows_bind_swaps_tilemap_r15_when_secondary_active", ok_sec, "");
    }

    // 3. Bind stub: stays on stock banked target and preserves r15 if trace_pairing == 1.
    {
        BindOut o{};
        rt_enabled = 1;
        trace_pairing = 1;
        secondary_pass_en = 1;
        rt_test_call_bind(&trace_resolve_rt, &banked_rt, fake_tls, 2u, &o);
        const bool ok = o.r8 == reinterpret_cast<uint64_t>(&banked_rt) && o.r14 == banked_rt && o.r15 == kOrigR15 &&
                        o.rax == fake_tls[2] && o.rbx == 0x1122334455667788ull;
        host::test::report("rt_local_shadows_bind_respects_trace_pairing_guard", ok, "");
    }

    // 4. Unpack stub: calls sink iff rt_enabled == 1 && trace_pairing == 0 && bpl == (secondary_pass_en & 1).
    host::app::rt_local_shadows_set_unpack_test_sink(&test_unpack_sink);
    void* fake_ctx = reinterpret_cast<void*>(0x123456789abcde00ull);
    {
        UnpackOut u{};
        g_sink_calls = 0;
        g_sink_last_ctx = nullptr;
        rt_enabled = 0;
        trace_pairing = 0;
        secondary_pass_en = 0;
        rt_test_call_unpack(0, fake_ctx, &u);
        host::test::report("rt_local_shadows_unpack_skips_when_rt_disabled", g_sink_calls == 0 && regs_intact(u), "");
    }
    {
        UnpackOut u{};
        g_sink_calls = 0;
        g_sink_last_ctx = nullptr;
        rt_enabled = 1;
        trace_pairing = 0;
        secondary_pass_en = 0;
        rt_test_call_unpack(1, fake_ctx, &u);
        host::test::report("rt_local_shadows_unpack_skips_secondary_when_secondary_disabled",
                           g_sink_calls == 0 && regs_intact(u), "");
    }
    {
        UnpackOut u{};
        g_sink_calls = 0;
        g_sink_last_ctx = nullptr;
        rt_enabled = 1;
        trace_pairing = 1;
        secondary_pass_en = 0;
        rt_test_call_unpack(0, fake_ctx, &u);
        host::test::report("rt_local_shadows_unpack_skips_when_trace_pairing", g_sink_calls == 0 && regs_intact(u), "");
    }
    {
        UnpackOut u{};
        g_sink_calls = 0;
        g_sink_last_ctx = nullptr;
        rt_enabled = 1;
        trace_pairing = 0;
        secondary_pass_en = 0;
        rt_test_call_unpack(0, fake_ctx, &u);
        host::test::report("rt_local_shadows_unpack_dispatches_on_primary_when_secondary_disabled",
                           g_sink_calls == 1 && g_sink_last_ctx == fake_ctx && regs_intact(u), "");
    }
    {
        UnpackOut u0{}, u1{};
        g_sink_calls = 0;
        g_sink_last_ctx = nullptr;
        rt_enabled = 1;
        trace_pairing = 0;
        secondary_pass_en = 1;
        rt_test_call_unpack(0, fake_ctx, &u0);
        const uint32_t after_primary = g_sink_calls;
        rt_test_call_unpack(1, fake_ctx, &u1);
        host::test::report("rt_local_shadows_unpack_defers_to_secondary_pass_when_secondary_enabled",
                           after_primary == 0 && g_sink_calls == 1 && g_sink_last_ctx == fake_ctx && regs_intact(u0) &&
                               regs_intact(u1),
                           "");
    }
    host::app::rt_local_shadows_set_unpack_test_sink(nullptr);

    // 5. SPIR-V /9 normalization fixup for CS_DenoiseShadowMaskPoissonDisc (#23577 / #23580).
    {
        auto make_sample_spirv = [](bool use_glsl_fma) {
            std::vector<uint32_t> w = {0x07230203u, 0x00010600u, 0u, 30u, 0u};
            auto emit = [&](uint16_t op, std::initializer_list<uint32_t> args) {
                w.push_back((static_cast<uint32_t>(args.size() + 1) << 16) | op);
                for (uint32_t a : args)
                    w.push_back(a);
            };
            // IDs: 1=float, 2=const63, 3=const0.5, 4=glsl, 5=prev, 6=cond, 7=a, 8=b, 9=sum9, 10=sel,
            //      11=entry_lbl, 12=blk_lbl, 13=phi, 14=sqrt, 15=fma
            emit(43, {1, 2, 0x427c0000u});     // OpConstant 63.0f
            emit(43, {1, 3, 0x3f000000u});     // OpConstant 0.5f
            emit(129, {1, 9, 7, 8});           // OpFAdd %9 = %7 + %8
            emit(169, {1, 10, 6, 9, 5});       // OpSelect %10 = %6 ? %9 : %5
            emit(245, {1, 13, 5, 11, 10, 12}); // OpPhi %13 = (%5, %11), (%10, %12)
            emit(12, {1, 14, 4, 31, 13});      // OpExtInst Sqrt %14 = sqrt(%13)
            if (use_glsl_fma)
                emit(12, {1, 15, 4, 50, 2, 14, 3}); // OpExtInst Fma %15 = fma(63, %14, 0.5)
            else
                emit(4427, {1, 15, 2, 14, 3}); // OpFmaKHR %15 = fma(63, %14, 0.5)
            return w;
        };

        auto w_other = make_sample_spirv(false);
        const auto w_orig = w_other;
        const bool noop =
            !host::app::patch_rt_local_shadow_denoise_div9_spirv(0x1111222233334444ull, w_other) && w_other == w_orig;
        host::test::report("rt_local_shadows_div9_ignores_unrelated_hash", noop, "");

        auto verify_patched = [&](uint64_t hash, bool glsl_fma) {
            auto w = make_sample_spirv(glsl_fma);
            const uint32_t orig_bound = w[3];
            const size_t orig_words = w.size();
            if (!host::app::patch_rt_local_shadow_denoise_div9_spirv(hash, w))
                return false;
            if (w[3] != orig_bound + 2u || w.size() != orig_words + 9u)
                return false;
            bool saw_const_one_ninth = false;
            bool saw_fmul = false;
            bool saw_rewired_select = false;
            for (size_t i = 5; i < w.size();) {
                const uint32_t wc = w[i] >> 16;
                const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
                if (op == 43 && wc == 4 && w[i + 1] == 1 && w[i + 2] == orig_bound && w[i + 3] == 0x3de38e39u)
                    saw_const_one_ninth = true;
                if (op == 133 && wc == 5 && w[i + 1] == 1 && w[i + 2] == orig_bound + 1u && w[i + 3] == 9 &&
                    w[i + 4] == orig_bound)
                    saw_fmul = true;
                if (op == 169 && wc == 6 && w[i + 2] == 10 && w[i + 4] == orig_bound + 1u && w[i + 5] == 5)
                    saw_rewired_select = true;
                i += wc;
            }
            return saw_const_one_ninth && saw_fmul && saw_rewired_select;
        };
        host::test::report("rt_local_shadows_div9_patches_23577_op_fma_khr",
                           verify_patched(0xdd786c3205aaefafull, false), "");
        host::test::report("rt_local_shadows_div9_patches_23580_glsl_fma", verify_patched(0x1fc87dde046a5a3bull, true),
                           "");
    }

    return host::test::failures() ? 1 : 0;
}
