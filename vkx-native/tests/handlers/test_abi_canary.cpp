// MS-x64 Guest-ABI Canary & High-32-Bit Poison Harness for every stub in game_events_stubs.S
// and MS-x64 callback in game_events.cpp.
//
// Invariants checked on every stub:
//  1. Distinct deterministic canaries in all MS-x64 callee-saved GPRs (rbx, rbp, rdi, rsi, r12-r15)
//     and all 10 callee-saved XMM registers (xmm6-xmm15, full 128-bit lanes), plus xmm0-xmm5 / ymm0-ymm5
//     for volatile-preserving stubs.
//  2. Adversarial SysV XMM0..15 clobber inside GameEventSink callbacks to force any missing ms_abi
//     attribute or broken XMM6..15 save/restore to fail immediately.
//  3. Upper-32-bit poison (0xdeadbeef00000000) on every 32-bit (and narrower) integer register argument.
//  4. Exact RSP restoration, 16-byte stack alignment at every callee/helper boundary, and functional correctness.

#include "test_support/check.h"

#include "game_events.h"
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/range_c_shadow.h"

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kPoisonHi32 = 0xdeadbeef00000000ull;
constexpr uint64_t poison32(uint32_t v) noexcept {
    return kPoisonHi32 | uint64_t(v);
}
constexpr uint64_t poison16(uint16_t v) noexcept {
    return 0xdeadbeefbeef0000ull | uint64_t(v);
}
constexpr uint64_t poison8(uint8_t v) noexcept {
    return 0xdeadbeefdeadbe00ull | uint64_t(v);
}

struct alignas(16) Xmm128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Xmm128&) const = default;
};

struct alignas(32) Ymm256 {
    uint64_t w[4]{};
    bool operator==(const Ymm256&) const = default;
};

struct alignas(32) AbiState {
    uint64_t rax = 0;
    uint64_t rbx = 0;
    uint64_t rcx = 0;
    uint64_t rdx = 0;
    uint64_t rsi = 0;
    uint64_t rdi = 0;
    uint64_t rbp = 0;
    uint64_t rsp = 0;
    uint64_t r8 = 0;
    uint64_t r9 = 0;
    uint64_t r10 = 0;
    uint64_t r11 = 0;
    uint64_t r12 = 0;
    uint64_t r13 = 0;
    uint64_t r14 = 0;
    uint64_t r15 = 0;
    uint64_t rflags = 0;
    uint64_t entry_rsp = 0;
    uint64_t ret_pc = 0;
    uint64_t extra0 = 0;
    uint64_t extra1 = 0;
    uint32_t entry_mxcsr = 0;
    uint16_t entry_x87_cw = 0;
    uint16_t pad_entry16 = 0;
    uint32_t mxcsr = 0;
    uint16_t x87_cw = 0;
    uint16_t pad_exit16 = 0;
    uint64_t pad = 0;
    Xmm128 xmm[16]{};
    Ymm256 ymm_vol[6]{};
};

static_assert(offsetof(AbiState, rax) == 0);
static_assert(offsetof(AbiState, rbx) == 8);
static_assert(offsetof(AbiState, rbp) == 48);
static_assert(offsetof(AbiState, rsp) == 56);
static_assert(offsetof(AbiState, r15) == 120);
static_assert(offsetof(AbiState, rflags) == 128);
static_assert(offsetof(AbiState, entry_rsp) == 136);
static_assert(offsetof(AbiState, ret_pc) == 144);
static_assert(offsetof(AbiState, extra0) == 152);
static_assert(offsetof(AbiState, extra1) == 160);
static_assert(offsetof(AbiState, entry_mxcsr) == 168);
static_assert(offsetof(AbiState, entry_x87_cw) == 172);
static_assert(offsetof(AbiState, mxcsr) == 176);
static_assert(offsetof(AbiState, x87_cw) == 180);
static_assert(offsetof(AbiState, xmm) == 192);
static_assert(offsetof(AbiState, ymm_vol) == 448);

// Bitmask of MS-x64 callee-saved GPRs to assert unchanged (for mid-function stubs whose replayed stock
// instructions intentionally modify specific callee-saved regs, exclude only those exact regs).
enum GprMask : uint32_t {
    kRbx = 1u << 0,
    kRbp = 1u << 1,
    kRdi = 1u << 2,
    kRsi = 1u << 3,
    kR12 = 1u << 4,
    kR13 = 1u << 5,
    kR14 = 1u << 6,
    kR15 = 1u << 7,
    kAllCalleeGprs = kRbx | kRbp | kRdi | kRsi | kR12 | kR13 | kR14 | kR15,
};

enum class XmmCheck {
    CalleeSaved6To15, // MS-x64 ABI: xmm6..xmm15 full 128-bit lanes preserved
    All0To15,         // GUEST_HOOK_ENTER_VOLATILE: xmm0..xmm15 full 128-bit lanes preserved
    Avx2Ymm0To5AndXmm6To15,
};

using host::test::report;

AbiState make_canaries() {
    AbiState s{};
    s.rax = 0x1010202030304040ull;
    s.rbx = 0x11c0ffee01234567ull;
    s.rcx = 0x2020303040405050ull;
    s.rdx = 0x3030404050506060ull;
    s.rsi = 0x44c0ffee3456789aull;
    s.rdi = 0x33c0ffee23456789ull;
    s.rbp = 0x22c0ffee12345678ull;
    s.r8 = 0x4040505060607070ull;
    s.r9 = 0x5050606070708080ull;
    s.r10 = 0x6060707080809090ull;
    s.r11 = 0x707080809090a0a0ull;
    s.r12 = 0x55c0ffee456789abull;
    s.r13 = 0x66c0ffee56789abcull;
    s.r14 = 0x77c0ffee6789abcdull;
    s.r15 = 0x88c0ffee789abcdeull;
    s.rflags = 0x8d5; // CF|PF|AF|SF|OF set, ZF clear, DF clear
    s.entry_mxcsr = 0x1F80u;
    s.mxcsr = 0x1F80u;
    s.entry_x87_cw = 0x037Fu;
    s.x87_cw = 0x037Fu;
    for (int i = 0; i < 16; ++i) {
        s.xmm[i] = {0xa000000000000001ull + uint64_t(i) * 0x0102030405060708ull,
                    0xb000000000000002ull + uint64_t(i) * 0x0807060504030201ull};
    }
    for (int i = 0; i < 6; ++i) {
        s.ymm_vol[i].w[0] = 0xc000000000000001ull + uint64_t(i) * 0x0111111111111111ull;
        s.ymm_vol[i].w[1] = 0xd000000000000002ull + uint64_t(i) * 0x0222222222222222ull;
        s.ymm_vol[i].w[2] = 0xe000000000000003ull + uint64_t(i) * 0x0333333333333333ull;
        s.ymm_vol[i].w[3] = 0xf000000000000004ull + uint64_t(i) * 0x0444444444444444ull;
    }
    return s;
}

bool verify_abi(const AbiState& in, const AbiState& out, uint32_t gpr_mask, XmmCheck xmm_mode,
                int64_t expected_rsp_delta, std::string& err) {
    auto chk = [&](uint32_t bit, const char* name, uint64_t exp, uint64_t got) -> bool {
        if ((gpr_mask & bit) && exp != got) {
            char b[128];
            std::snprintf(b, sizeof b, "%s clobbered: exp=0x%" PRIx64 " got=0x%" PRIx64, name, exp, got);
            err = b;
            return false;
        }
        return true;
    };
    if (!chk(kRbx, "rbx", in.rbx, out.rbx) || !chk(kRbp, "rbp", in.rbp, out.rbp) ||
        !chk(kRdi, "rdi", in.rdi, out.rdi) || !chk(kRsi, "rsi", in.rsi, out.rsi) ||
        !chk(kR12, "r12", in.r12, out.r12) || !chk(kR13, "r13", in.r13, out.r13) ||
        !chk(kR14, "r14", in.r14, out.r14) || !chk(kR15, "r15", in.r15, out.r15)) {
        return false;
    }
    const uint64_t exp_rsp = static_cast<uint64_t>(static_cast<int64_t>(out.entry_rsp) + expected_rsp_delta);
    if (out.rsp != exp_rsp) {
        char b[128];
        std::snprintf(b, sizeof b, "rsp mismatch: exp=0x%" PRIx64 " got=0x%" PRIx64, exp_rsp, out.rsp);
        err = b;
        return false;
    }
    constexpr uint64_t kRflagsDf = 1ull << 10;
    if ((out.rflags & kRflagsDf) != 0) {
        char b[128];
        std::snprintf(b, sizeof b, "DF (RFLAGS bit 10) left set: rflags=0x%" PRIx64, out.rflags);
        err = b;
        return false;
    }
    constexpr uint32_t kMxcsrCtrlMask = 0xFFC0u;
    if ((out.mxcsr & kMxcsrCtrlMask) != (out.entry_mxcsr & kMxcsrCtrlMask)) {
        char b[128];
        std::snprintf(b, sizeof b, "MXCSR control bits clobbered: exp=0x%04x got=0x%04x",
                      out.entry_mxcsr & kMxcsrCtrlMask, out.mxcsr & kMxcsrCtrlMask);
        err = b;
        return false;
    }
    if (out.x87_cw != out.entry_x87_cw) {
        char b[128];
        std::snprintf(b, sizeof b, "x87 CW clobbered: exp=0x%04x got=0x%04x", out.entry_x87_cw, out.x87_cw);
        err = b;
        return false;
    }
    const int xmm_first = (xmm_mode == XmmCheck::All0To15) ? 0 : 6;
    for (int i = xmm_first; i < 16; ++i) {
        if (!(in.xmm[i] == out.xmm[i])) {
            char b[160];
            std::snprintf(b, sizeof b,
                          "xmm%d clobbered: exp=(0x%" PRIx64 ",0x%" PRIx64 ") got=(0x%" PRIx64 ",0x%" PRIx64 ")", i,
                          in.xmm[i].lo, in.xmm[i].hi, out.xmm[i].lo, out.xmm[i].hi);
            err = b;
            return false;
        }
    }
    if (xmm_mode == XmmCheck::Avx2Ymm0To5AndXmm6To15) {
        for (int i = 0; i < 6; ++i) {
            if (!(in.ymm_vol[i] == out.ymm_vol[i])) {
                char b[160];
                std::snprintf(b, sizeof b, "ymm%d clobbered: lane0..3 mismatch", i);
                err = b;
                return false;
            }
        }
    }
    return true;
}

} // namespace

extern "C" {
__attribute__((sysv_abi)) void abi_canary_clobber_sysv_xmm();

__attribute__((sysv_abi)) void abi_canary_run_call(const AbiState* in, AbiState* out, void* target);
void abi_canary_resume_ret();
void abi_canary_resume_pool_free();

__attribute__((sysv_abi)) void abi_canary_run_jmp_aligned(const AbiState* in, AbiState* out, void* target);
void abi_canary_resume_jmp();
void abi_canary_resume_jmp_tag0();
void abi_canary_resume_jmp_tag1();
void abi_canary_resume_jmp_tag2();

__attribute__((sysv_abi)) void abi_canary_run_jmp_misaligned8(const AbiState* in, AbiState* out, void* target);
void abi_canary_resume_jmp_misaligned8();

__attribute__((sysv_abi)) void abi_canary_run_release_subpages(const AbiState* in, AbiState* out, void* target);
void abi_canary_resume_release_subpages();

__attribute__((sysv_abi)) void abi_canary_run_avx2_jmp(const AbiState* in, AbiState* out, void* target);
void abi_canary_resume_avx2_jmp();

__attribute__((sysv_abi)) void abi_canary_run_epilogue_8pop(const AbiState* in, AbiState* out, void* target,
                                                            uint64_t frame_sub, uint64_t inner_rsi, uint64_t inner_rax);
__attribute__((sysv_abi)) void abi_canary_run_epilogue_2pop(const AbiState* in, AbiState* out, void* target,
                                                            uint64_t inner_rsi, uint64_t inner_rax);

extern uint64_t g_abi_callee_entry_rsp_mod16;
void abi_wrap_mock_release_helper();
void abi_wrap_mock_memcpy();
void abi_wrap_mock_pool3_helper();
void abi_wrap_mock_sw_decode_callee();
void abi_canary_tamper_df();
void abi_canary_tamper_mxcsr_ctrl();
void abi_canary_tamper_mxcsr_sticky();
void abi_canary_tamper_x87_cw();

// Direct symbols from game_events_stubs.S / game_events.cpp not returned by *_entry() helpers.
__attribute__((ms_abi)) void host_ge_on_free_mip_block(uint64_t gpu_va, uint32_t bytes) noexcept;
__attribute__((ms_abi)) uint64_t host_ge_on_cpu_map_track(const uint8_t* rec, uint32_t ok, uint64_t return_pc,
                                                          uint64_t orig_rax) noexcept;

// Mock MS-x64 helpers called from inside stubs (verify 16-byte stack alignment and argument masking).
struct MockHelperLog {
    uint64_t calls = 0;
    uint64_t arg0 = 0;
    uint64_t arg1 = 0;
    uint64_t arg2 = 0;
    uint64_t rsp_mod16 = 99;
    uint64_t ret_val = 1;
    uint64_t advance_bytes = 0;
};
MockHelperLog g_mock{};

__attribute__((ms_abi)) uint8_t mock_release_helper(uint32_t ecx, uint32_t edx) noexcept {
    g_mock.rsp_mod16 = g_abi_callee_entry_rsp_mod16;
    ++g_mock.calls;
    g_mock.arg0 = ecx;
    g_mock.arg1 = edx;
    return static_cast<uint8_t>(g_mock.ret_val);
}

__attribute__((ms_abi)) void* mock_memcpy(void* dst, const void* src, uint64_t n) noexcept {
    g_mock.rsp_mod16 = g_abi_callee_entry_rsp_mod16;
    ++g_mock.calls;
    g_mock.arg0 = reinterpret_cast<uint64_t>(dst);
    g_mock.arg1 = reinterpret_cast<uint64_t>(src);
    g_mock.arg2 = n;
    if (dst && src && n <= 4096)
        std::memcpy(dst, src, static_cast<size_t>(n));
    return dst;
}

__attribute__((ms_abi)) void mock_pool3_helper(void* rcx, void* rdx, uint32_t r8d) noexcept {
    g_mock.rsp_mod16 = g_abi_callee_entry_rsp_mod16;
    ++g_mock.calls;
    g_mock.arg0 = reinterpret_cast<uint64_t>(rcx);
    g_mock.arg1 = reinterpret_cast<uint64_t>(rdx);
    g_mock.arg2 = r8d;
}

__attribute__((ms_abi)) uint64_t mock_sw_decode_callee(uint64_t arg1, uint8_t* ctx) noexcept {
    g_mock.rsp_mod16 = g_abi_callee_entry_rsp_mod16;
    ++g_mock.calls;
    g_mock.arg0 = arg1;
    g_mock.arg1 = reinterpret_cast<uint64_t>(ctx);
    if (ctx && g_mock.advance_bytes) {
        uint64_t cur = 0;
        std::memcpy(&cur, ctx + 0x18, 8);
        cur += g_mock.advance_bytes;
        std::memcpy(ctx + 0x18, &cur, 8);
    }
    // Deliberately return poisoned upper 56 bits with low byte = g_mock.ret_val & 0xff.
    return 0xdeadbeefcafe0000ull | (g_mock.ret_val & 0xffu);
}
} // extern "C"

namespace {

struct SinkRecord {
    uint64_t placed_calls = 0, placed_bytes = 0, placed_pc = 0;
    uint64_t retire_calls = 0, retire_va = 0, retire_bytes = 0;
    uint64_t release_gpu_calls = 0;
    uint64_t free_mip_calls = 0, free_mip_va = 0;
    uint32_t free_mip_bytes = 0;
    uint64_t pool_free_calls = 0, pool_free_va = 0, pool_free_bytes = 0;
    uint64_t mip_calls = 0, mip_res_va = 0, mip_bytes = 0;
    uint64_t wb_calls = 0, wb_va = 0, wb_bytes = 0, wb_pc = 0;
    uint64_t batch_calls = 0, batch_spans = 0, batch_bytes = 0, batch_pc = 0;
    uint64_t range_e_calls = 0, range_e_suffix = 0;
    size_t range_e_rings = 0;
};

host::app::GameEventSink make_adversarial_sink(SinkRecord& rec) {
    host::app::GameEventSink s{};
    s.ctx = &rec;
    s.publish_placed = [](void* c, const host::app::GameEventSpan* spans, size_t n, host::gfx::memory::EventTrackPolicy,
                          const char*, uint64_t pc, uint64_t) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->placed_calls;
        r->placed_pc = pc;
        for (size_t i = 0; i < n; ++i)
            r->placed_bytes += spans[i].bytes;
    };
    s.publish_virtual = [](void*, const host::app::GameEventSpan*, size_t, const char*, uint64_t, uint64_t) noexcept {
        abi_canary_clobber_sysv_xmm();
    };
    s.publish_writeback = [](void* c, uint64_t va, uint64_t bytes, uint64_t pc, uint64_t) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->wb_calls;
        r->wb_va = va;
        r->wb_bytes = bytes;
        r->wb_pc = pc;
    };
    s.commit_frame_arena_spans = [](void* c, const host::gfx::memory::FrameArenaSpan* spans, size_t n,
                                    uint64_t pc) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->batch_calls;
        r->batch_spans += n;
        r->batch_pc = pc;
        for (size_t i = 0; i < n; ++i)
            r->batch_bytes += spans[i].bytes;
    };
    s.retire_subpages = [](void* c, uint64_t va, uint64_t bytes, uint64_t) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->retire_calls;
        r->retire_va = va;
        r->retire_bytes = bytes;
    };
    s.observe_release_gpu = [](void* c, uint64_t, uint64_t, uint64_t, uint64_t) noexcept {
        abi_canary_clobber_sysv_xmm();
        ++static_cast<SinkRecord*>(c)->release_gpu_calls;
    };
    s.free_mip_block = [](void* c, uint64_t gpu_va, uint32_t bytes) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->free_mip_calls;
        r->free_mip_va = gpu_va;
        r->free_mip_bytes = bytes;
    };
    s.pool_free = [](void* c, uint64_t va, uint64_t bytes) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->pool_free_calls;
        r->pool_free_va = va;
        r->pool_free_bytes = bytes;
    };
    s.observe_mip_residency = [](void* c, uint64_t, uint64_t res_va, uint64_t bytes, uint8_t, uint8_t) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->mip_calls;
        r->mip_res_va = res_va;
        r->mip_bytes = bytes;
    };
    s.observe_range_e_layout = [](void* c, uint64_t suffix_va, const host::gfx::memory::Tier3SuffixRing*,
                                  size_t n_rings) noexcept {
        abi_canary_clobber_sysv_xmm();
        auto* r = static_cast<SinkRecord*>(c);
        ++r->range_e_calls;
        r->range_e_suffix = suffix_va;
        r->range_e_rings = n_rings;
    };
    return s;
}

} // namespace

int main() {
    using namespace host::app;

    // 0. Negative self-check of verify_abi + live assembly tamper detection for DF, MXCSR control bits, and x87 CW.
    {
        const AbiState base = make_canaries();
        AbiState bad = base;
        std::string err;
        bool ok = verify_abi(base, bad, kAllCalleeGprs, XmmCheck::Avx2Ymm0To5AndXmm6To15, 0, err);
        bad.r13 ^= 1;
        ok &= !verify_abi(base, bad, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err);
        bad = base;
        bad.xmm[15].hi ^= 1;
        ok &= !verify_abi(base, bad, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err);
        bad = base;
        bad.ymm_vol[2].w[3] ^= 1;
        ok &= !verify_abi(base, bad, kAllCalleeGprs, XmmCheck::Avx2Ymm0To5AndXmm6To15, 0, err);
        bad = base;
        bad.rsp = 8;
        ok &= !verify_abi(base, bad, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err);
        report("canary_verifier_negative_self_check", ok);

        // Live assembly tamper tests through abi_canary_run_call: prove DF, MXCSR control bits (0xFFC0), and x87 CW
        // mutations are caught, sticky MXCSR status flags (bits 0..5) are ignored, and host state stays clean after.
        uint32_t host_mxcsr0 = 0, host_mxcsr1 = 0;
        uint16_t host_cw0 = 0, host_cw1 = 0;
        uint64_t host_rflags1 = 0;
        asm volatile("stmxcsr %0; fnstcw %1" : "=m"(host_mxcsr0), "=m"(host_cw0));

        AbiState in = make_canaries(), out{};
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&abi_canary_tamper_df));
        std::string e_df, e_mx, e_st, e_cw;
        const bool df_caught = !verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_df);

        out = {};
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&abi_canary_tamper_mxcsr_ctrl));
        const bool mx_caught = !verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_mx);

        out = {};
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&abi_canary_tamper_mxcsr_sticky));
        const bool sticky_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_st);

        out = {};
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&abi_canary_tamper_x87_cw));
        const bool cw_caught = !verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_cw);

        asm volatile("stmxcsr %0; fnstcw %1; pushfq; pop %2" : "=m"(host_mxcsr1), "=m"(host_cw1), "=r"(host_rflags1));
        const bool host_clean = ((host_rflags1 & (1ull << 10)) == 0) &&
                                ((host_mxcsr1 & 0xFFC0u) == (host_mxcsr0 & 0xFFC0u)) && (host_cw1 == host_cw0);
        char det[160];
        std::snprintf(det, sizeof det, "df=%d mxcsr=%d sticky=%d x87=%d host_clean=%d", int(df_caught), int(mx_caught),
                      int(sticky_ok), int(cw_caught), int(host_clean));
        report("canary_df_mxcsr_x87_tamper_self_check", df_caught && mx_caught && sticky_ok && cw_caught && host_clean,
               det);
    }

    SinkRecord sink_rec{};
    game_events_configure({});
    game_events_reset_stats();
    game_events_set_sink(make_adversarial_sink(sink_rec));

    // 1. host_ge_placed_chunks_stub
    {
        sink_rec = {};
        uint64_t cpu_base = 0x10000000000ull, gpu_base = 0x20000000000ull;
        game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_ret), &cpu_base,
                                                &gpu_base);
        alignas(16) uint8_t map[0x10 + 2 * 24]{};
        map[0] = 1; // 1 virtual
        map[1] = 1; // 1 physical
        const uint64_t entries[6] = {0, 0x10000100000ull, 0x1000, 0, 0x10000200000ull, 0x4000};
        std::memcpy(map + 0x10, entries, sizeof entries);

        AbiState in = make_canaries(), out{};
        in.rcx = reinterpret_cast<uint64_t>(map);
        abi_canary_run_call(&in, &out, game_events_placed_chunks_entry());
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::All0To15, 0, err);
        const bool fn_ok = (out.rax == cpu_base) && ((out.rflags & 0x40) == 0) && (sink_rec.placed_calls == 1) &&
                           (sink_rec.placed_bytes == 0x4000) && (sink_rec.placed_pc == out.ret_pc);
        report("stub_01_host_ge_placed_chunks_stub", abi_ok && fn_ok, err);
    }

    // 2. host_ge_release_subpages_stub (poisoned upper 32 bits on esi page count!)
    {
        sink_rec = {};
        g_mock = {.ret_val = 1};
        game_events_bind_release_subpages_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_release_subpages),
                                                   reinterpret_cast<uint64_t>(&abi_wrap_mock_release_helper));
        AbiState in = make_canaries(), out{};
        in.r15 = 0x10000000000ull;
        in.rdi = 0x00000030000ull;
        in.rsi = poison32(5u); // 32-bit page count = 5 -> MUST mask upper 32 bits -> 0x5000 bytes!
        in.r14 = 0x00000012345000ull;
        abi_canary_run_release_subpages(&in, &out, game_events_release_subpages_entry());
        std::string err;
        // Stock continuation shifts r14 right by 12 (`shr $0xc, %r14`); all other 7 callee-saved GPRs & XMM6..15 must
        // be bit-exact (including poisoned upper 32 bits of rsi!). Helper is MS-ABI so XMM0..5 are volatile there.
        // Live RSP at resume is entry_rsp - 0x50 (call -8, 5 pushes -40, sub $0x20 -32).
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs & ~kR14, XmmCheck::CalleeSaved6To15, -0x50, err);
        const bool fn_ok = (out.r14 == 0x12345ull) && (g_mock.calls == 1) && (g_mock.arg0 == 0x12345u) &&
                           (g_mock.rsp_mod16 == 8) && ((out.rflags & 0x40) == 0) && (sink_rec.retire_calls == 1) &&
                           (sink_rec.retire_va == 0x10000030000ull) && (sink_rec.retire_bytes == 0x5000ull);
        report("stub_02_host_ge_release_subpages_stub_poison32", abi_ok && fn_ok, err);
    }

    // 3. host_ge_map_data_post_fixup_stub (poisoned upper 32 bits on esi!)
    {
        sink_rec = {};
        const uint64_t fake_ret = 0x1404659f2ull;
        game_events_bind_map_data_post_fixup_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp), fake_ret);
        // Prime a held MapDataStore placement on this thread so post-fixup flushes it through adversarial sink.
        alignas(16) uint8_t map[0x10 + 24]{};
        map[1] = 1;
        const uint64_t entry[3] = {0, 0x10000500000ull, 0x2000};
        std::memcpy(map + 0x10, entry, sizeof entry);
        {
            uint64_t b = 0x10000000000ull;
            game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_ret), &b, &b);
            AbiState tmp_in = make_canaries(), tmp_out{};
            tmp_in.rcx = reinterpret_cast<uint64_t>(map);
            abi_canary_run_call(&tmp_in, &tmp_out, game_events_placed_chunks_entry());
            game_events_bind_map_data_post_fixup_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp),
                                                          tmp_out.ret_pc);
            sink_rec = {};
            abi_canary_run_call(&tmp_in, &tmp_out, game_events_placed_chunks_entry()); // held!
        }

        alignas(16) uint32_t fake_obj[8]{};
        fake_obj[2] = 0x76543210u; // [rdi+8]
        AbiState in = make_canaries(), out{};
        in.rdi = reinterpret_cast<uint64_t>(fake_obj);
        in.rsi = poison32(0x42u); // stock replays `mov %esi, %r8d` -> r8 must be 0x42 (masked!)
        abi_canary_run_jmp_aligned(&in, &out, game_events_map_data_post_fixup_entry());
        std::string err;
        // Stock replays `lea 0x2c(%rsp), %rdi`; all other 7 callee-saved GPRs + all XMM0..15 + RFLAGS preserved!
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, err);
        const bool fn_ok = ((out.rflags & 0x8d5) == (in.rflags & 0x8d5)) && (out.rdi == out.entry_rsp + 0x2c) &&
                           (out.rdx == out.rdi) && (out.rcx == 0x76543210u) && (out.r8 == 0x42u) &&
                           (sink_rec.placed_calls == 1) && (sink_rec.placed_bytes == 0x2000);
        game_events_bind_map_data_post_fixup_for_test(0, 0);
        report("stub_03_host_ge_map_data_post_fixup_stub_poison32", abi_ok && fn_ok, err);
    }

    // 3b. host_ge_map_types_post_fixup_stub & host_ge_meta_data_post_fixup_stub (poisoned upper 32 bits on esi!)
    {
        auto test_post_fixup_stub = [&](const char* name, void* entry, uint64_t rsp_off,
                                        void (*bind_fn)(uint64_t, uint64_t)) {
            sink_rec = {};
            alignas(16) uint8_t map[0x10 + 24]{};
            map[1] = 1;
            const uint64_t map_entry[3] = {0, 0x10000500000ull, 0x2000};
            std::memcpy(map + 0x10, map_entry, sizeof map_entry);
            {
                uint64_t b = 0x10000000000ull;
                game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_ret), &b, &b);
                AbiState tmp_in = make_canaries(), tmp_out{};
                tmp_in.rcx = reinterpret_cast<uint64_t>(map);
                abi_canary_run_call(&tmp_in, &tmp_out, game_events_placed_chunks_entry());
                bind_fn(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp), tmp_out.ret_pc);
                sink_rec = {};
                abi_canary_run_call(&tmp_in, &tmp_out, game_events_placed_chunks_entry()); // held!
            }
            alignas(16) uint32_t fake_obj[8]{};
            fake_obj[2] = 0x76543210u; // [rdi+8]
            AbiState in = make_canaries(), out{};
            in.rdi = reinterpret_cast<uint64_t>(fake_obj);
            in.rsi = poison32(0x42u); // stock replays `mov %esi, %r8d` -> r8 must be 0x42 (masked!)
            abi_canary_run_jmp_aligned(&in, &out, entry);
            std::string err;
            const bool abi_ok = verify_abi(in, out, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, err);
            const bool fn_ok = ((out.rflags & 0x8d5) == (in.rflags & 0x8d5)) && (out.rdi == out.entry_rsp + rsp_off) &&
                               (out.rdx == out.rdi) && (out.rcx == 0x76543210u) && (out.r8 == 0x42u) &&
                               (sink_rec.placed_calls == 1) && (sink_rec.placed_bytes == 0x2000);
            bind_fn(0, 0);
            report(name, abi_ok && fn_ok, err);
        };
        test_post_fixup_stub("stub_03b_host_ge_map_types_post_fixup_stub_poison32",
                             game_events_map_types_post_fixup_entry(), 0x24,
                             game_events_bind_map_types_post_fixup_for_test);
        test_post_fixup_stub("stub_03c_host_ge_meta_data_post_fixup_stub_poison32",
                             game_events_meta_data_post_fixup_entry(), 0x38,
                             game_events_bind_meta_data_post_fixup_for_test);
    }

    // 4. host_ge_release_small_slab_stub (both physical r14>=rax and virtual r14<rax paths)
    {
        sink_rec = {};
        game_events_bind_release_small_slab_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp));
        std::vector<uint8_t> slab_obj(0xbd00, 0);
        AbiState in = make_canaries(), out_p{}, out_v{};
        in.rdi = reinterpret_cast<uint64_t>(slab_obj.data());
        in.rax = 4; // virtual count
        in.r14 = 5; // index >= rax (physical!)
        in.rcx = 0x10000900000ull;
        in.rdx = 0x111;
        in.r9 = 0x300; // slot bytes
        abi_canary_run_jmp_aligned(&in, &out_p, game_events_release_small_slab_entry());
        std::string e_p, e_v;
        uint64_t stored_p = 0;
        std::memcpy(&stored_p, slab_obj.data() + 0xbc20, 8);
        const bool ok_p = verify_abi(in, out_p, kAllCalleeGprs, XmmCheck::All0To15, 0, e_p) && (stored_p == 0x300) &&
                          (out_p.rdx == 0x300) && (sink_rec.retire_calls == 1) &&
                          (sink_rec.retire_va == 0x10000900000ull) && (sink_rec.retire_bytes == 0x300);

        in.r14 = 2; // index < rax (virtual -> skips host_ge_on_release_small_slab, keeps rdx=0x111)
        abi_canary_run_jmp_aligned(&in, &out_v, game_events_release_small_slab_entry());
        uint64_t stored_v = 0;
        std::memcpy(&stored_v, slab_obj.data() + 0xbc20, 8);
        const bool ok_v = verify_abi(in, out_v, kAllCalleeGprs, XmmCheck::All0To15, 0, e_v) && (stored_v == 0x111) &&
                          (out_v.rdx == 0x111) && (sink_rec.retire_calls == 1);
        report("stub_04_host_ge_release_small_slab_stub", ok_p && ok_v, e_p.empty() ? e_v : e_p);
    }

    // 5. host_ge_pool_free_stub
    {
        sink_rec = {};
        uint64_t cpu_base = 0x10000000000ull;
        game_events_bind_pool_free_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_pool_free), &cpu_base);
        AbiState in = make_canaries(), out{};
        in.rcx = 0x10000a00000ull;
        in.rdx = 0x10000ull;
        abi_canary_run_call(&in, &out, game_events_pool_free_entry());
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::All0To15, 0, err);
        const bool fn_ok = (out.rax == cpu_base) && (out.extra0 == out.entry_rsp - 0x40) &&
                           (sink_rec.pool_free_calls == 1) && (sink_rec.pool_free_va == 0x10000a00000ull) &&
                           (sink_rec.pool_free_bytes == 0x10000ull);
        report("stub_05_host_ge_pool_free_stub", abi_ok && fn_ok, err);
    }

    // 6. host_ge_free_mip_block_stub (poisoned upper 32 bits on ebx bucket size!)
    {
        sink_rec = {};
        std::string bind_err;
        PatchSite ps{};
        ps.resume = reinterpret_cast<uint64_t>(&abi_canary_resume_jmp);
        game_events_on_free_mip_block_applied(ps, bind_err);

        AbiState in = make_canaries(), out1{}, out2{};
        in.rdi = 0x20000b00000ull;
        in.rbx = poison32(0x18000u); // 32-bit ebx == 0x18000 -> ZF must be 0 (or al, cl == 1)
        abi_canary_run_jmp_aligned(&in, &out1, game_events_free_mip_block_entry());
        std::string err1, err2;
        const bool abi1 = verify_abi(in, out1, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err1);
        const bool fn1 = (sink_rec.free_mip_calls == 1) && (sink_rec.free_mip_va == 0x20000b00000ull) &&
                         (sink_rec.free_mip_bytes == 0x18000u) && ((out1.rflags & 0x40) == 0);

        in.rbx = poison32(0x20000u); // 32-bit ebx == 0x20000 -> ZF must be 1 (or al, cl == 0)
        abi_canary_run_jmp_aligned(&in, &out2, game_events_free_mip_block_entry());
        const bool abi2 = verify_abi(in, out2, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err2);
        const bool fn2 =
            (sink_rec.free_mip_calls == 2) && (sink_rec.free_mip_bytes == 0x20000u) && ((out2.rflags & 0x40) != 0);
        report("stub_06_host_ge_free_mip_block_stub_poison32", abi1 && fn1 && abi2 && fn2, err1.empty() ? err2 : err1);
    }

    // 7. host_ge_mip_residency_stub (misaligned rsp % 16 == 8!)
    {
        sink_rec = {};
        game_events_bind_mip_residency_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp_misaligned8));
        alignas(16) uint8_t handle[16]{}, work[24]{}, res[32]{}, entry[16]{};
        const uint32_t w0 = 0xdeadf123u; // low 12 bits = 0x123
        std::memcpy(handle, &w0, 4);
        const uint32_t cnt = 16;
        const uint16_t unit = 0x400;
        const uint64_t res_va = 0x20000c00000ull;
        std::memcpy(res + 8, &cnt, 4);
        std::memcpy(res + 0xc, &unit, 2);
        std::memcpy(res + 0x18, &res_va, 8);
        entry[0xc] = 3;
        entry[0xe] = 5;

        AbiState in = make_canaries(), out{};
        in.rcx = reinterpret_cast<uint64_t>(handle);
        in.rdx = reinterpret_cast<uint64_t>(work);
        in.r8 = reinterpret_cast<uint64_t>(res);
        in.rax = reinterpret_cast<uint64_t>(entry);
        abi_canary_run_jmp_misaligned8(&in, &out, game_events_mip_residency_entry());
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::All0To15, -8, err);
        const bool fn_ok = (out.r8 == 0x123u) && (out.r11 == 0x123ull * 0x38ull) && (sink_rec.mip_calls == 1) &&
                           (sink_rec.mip_res_va == res_va) && (sink_rec.mip_bytes == 16ull * 0x400ull);
        report("stub_07_host_ge_mip_residency_stub_rsp8", abi_ok && fn_ok, err);
    }

    // 8. host_ge_explicit_writeback_stub
    {
        sink_rec = {};
        game_events_bind_explicit_writeback_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_ret));
        AbiState in = make_canaries(), out{};
        in.rcx = 0x10000d00017ull;
        in.rdx = 0x100ull;
        abi_canary_run_call(&in, &out, game_events_explicit_writeback_entry());
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::All0To15, 0, err);
        const bool fn_ok = (out.rcx == 0x10000d00000ull) && (out.rax == 0x10000d00116ull) && (sink_rec.wb_calls == 1) &&
                           (sink_rec.wb_va == 0x10000d00017ull) && (sink_rec.wb_bytes == 0x100ull) &&
                           (sink_rec.wb_pc == out.ret_pc);
        report("stub_08_host_ge_explicit_writeback_stub", abi_ok && fn_ok, err);
    }

    // 9. host_ge_range_e_layout_stub (8-pop epilogue + tail-call ms_abi)
    {
        sink_rec = {};
        const uint64_t e_base = 0x80000000ull;
        const uint64_t rings[6] = {0x87900000ull, 0x87a00000ull, 0x87b00000ull,
                                   0x88000000ull, 0x88200000ull, 0x88400000ull};
        game_events_bind_range_e_layout_for_test(&e_base, rings, /*has_full_rings=*/true);
        AbiState in = make_canaries(), out{};
        abi_canary_run_epilogue_8pop(&in, &out, game_events_range_e_layout_entry(), 0x108, 0, 0);
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err);
        const bool fn_ok = (sink_rec.range_e_calls == 1) && (sink_rec.range_e_suffix == 0x87900000ull) &&
                           (sink_rec.range_e_rings == 2);
        report("stub_09_host_ge_range_e_layout_stub", abi_ok && fn_ok, err);
    }

    // 10. host_mem_subpage_alloc_enter_stub (poisoned dx & r8b/r8d!)
    {
        game_events_bind_subpage_virtual_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_jmp), 0, 0, 0, 0, 0, 0,
                                                  0);
        AbiState in = make_canaries(), out{};
        in.rcx = 0x123456789abcdef0ull;
        in.rdx = poison16(0x1234u); // movzx %dx, %r14d; add $0xfff, %r14d -> 0x2233
        in.r8 = poison8(0u);        // mov %r8b, 0x20(%rsp) -> 0; mov %r8d, %edx -> 0xdeadbe00
        abi_canary_run_jmp_aligned(&in, &out, game_events_subpage_virtual_alloc_enter_entry());
        std::string err;
        // Stock modifies r14 and rsi; all other 6 callee-saved GPRs + all XMM0..15 preserved!
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs & ~(kR14 | kRsi), XmmCheck::All0To15, 0, err);
        const bool fn_ok =
            (out.r14 == 0x2233ull) && (out.rsi == in.rcx) && (out.rdx == 0xdeadbe00ull) && (out.extra0 == 0u);
        report("stub_10_host_mem_subpage_alloc_enter_stub_poison16_8", abi_ok && fn_ok, err);
    }

    // 11. host_mem_subpage_alloc_op_stub (poisoned upper 32 bits on ebx!)
    {
        game_events_bind_subpage_virtual_for_test(0, reinterpret_cast<uint64_t>(&abi_canary_resume_jmp), 0, 0, 0, 0, 0,
                                                  0);
        AbiState in = make_canaries(), out0{}, out1{};
        in.rbx = poison32(7u); // mov %ebx, %edi; shl $0x10, %rdi -> 0x70000 (NOT poisoned!)
        in.extra0 = 0;         // is_phys == 0 -> edx == 1 (CPU-only op-1)
        abi_canary_run_jmp_aligned(&in, &out0, game_events_subpage_virtual_alloc_op_entry());
        std::string err0, err1;
        const bool abi0 = verify_abi(in, out0, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, err0);
        const bool fn0 =
            (out0.rdi == 0x70000ull) && (out0.rdx == 1ull) && (out0.r9 == 0x10000ull) && (out0.rcx == in.rsi);

        in.extra0 = 1; // is_phys == 1 -> edx == 0 (CPU+GPU op-0)
        abi_canary_run_jmp_aligned(&in, &out1, game_events_subpage_virtual_alloc_op_entry());
        const bool abi1 = verify_abi(in, out1, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, err1);
        const bool fn1 = (out1.rdi == 0x70000ull) && (out1.rdx == 0ull);
        report("stub_11_host_mem_subpage_alloc_op_stub_poison32", abi0 && fn0 && abi1 && fn1,
               err0.empty() ? err1 : err0);
    }

    // 12. host_mem_subpage_find_virtual_stub (head, unlinked, not-found paths; poisoned upper 32 on ecx!)
    {
        alignas(16) uint8_t pt_struct[0x100]{};
        auto set_bucket = [&](uint32_t b, uint32_t head) { std::memcpy(pt_struct + 0x74 + b * 4, &head, 4); };
        for (uint32_t b = 0; b < 16; ++b)
            set_bucket(b, 0x1fffffu);
        uint64_t pt_entries[8]{};
        // Path A (head): bucket 2 -> entry 3 (bit 63 == 0, CPU-only).
        pt_entries[3] = (0x1fffffull << 41);
        set_bucket(2, 3);
        // Path B (unlinked): bucket 4 -> entry 1 (bit 63 == 1, next=2) -> entry 2 (bit 63 == 0, next=0x1fffff).
        pt_entries[1] = (1ull << 63) | (2ull << 41);
        pt_entries[2] = (0x1fffffull << 41);
        set_bucket(4, 1);

        game_events_bind_subpage_virtual_for_test(0, 0, reinterpret_cast<uint64_t>(pt_struct),
                                                  reinterpret_cast<uint64_t>(&abi_canary_resume_jmp_tag0),
                                                  reinterpret_cast<uint64_t>(&abi_canary_resume_jmp_tag1),
                                                  reinterpret_cast<uint64_t>(&abi_canary_resume_jmp_tag2), 0, 0);

        auto run_find = [&](uint32_t start_bucket, uint64_t exp_tag, std::string& err) -> bool {
            AbiState in = make_canaries(), out{};
            in.rax = 0xffffffffull;
            in.rcx = poison32(start_bucket);
            in.r8 = start_bucket; // zero-extended by stock `mov r8d, ecx` before stub
            in.r9 = reinterpret_cast<uint64_t>(pt_entries);
            abi_canary_run_jmp_aligned(&in, &out, game_events_subpage_virtual_find_entry());
            // Stock loop modifies rdi, rsi, rbx; rbp & r12..r15 + XMM0..15 must be bit-exact!
            return verify_abi(in, out, kRbp | kR12 | kR13 | kR14 | kR15, XmmCheck::All0To15, 0, err) &&
                   out.extra1 == exp_tag;
        };
        std::string e0, e1, e2;
        const bool ok_head = run_find(2, 0, e0);
        const bool ok_unlink = run_find(4, 1, e1);
        const bool ok_none = run_find(8, 2, e2);
        report("stub_12_host_mem_subpage_find_virtual_stub", ok_head && ok_unlink && ok_none,
               !e0.empty() ? e0 : (!e1.empty() ? e1 : e2));
    }

    // 13. host_mem_subpage_free_op_stub (both op-1 CPU-only and op-0 CPU+GPU)
    {
        sink_rec = {};
        uint64_t pt_entries[8]{};
        pt_entries[2] = 0;            // bit 63 == 0 -> edx = 4
        pt_entries[3] = (1ull << 63); // bit 63 == 1 -> edx = 3
        const uint64_t* pt_ptr = pt_entries;
        game_events_bind_subpage_virtual_for_test(0, 0, 0, 0, 0, 0, reinterpret_cast<uint64_t>(&pt_ptr),
                                                  reinterpret_cast<uint64_t>(&abi_canary_resume_jmp));

        AbiState in = make_canaries(), out0{}, out1{};
        in.r15 = 0x10000000000ull;
        in.rdi = 0x00000023456ull; // masked to 0x20000 + r15 = 0x10000020000
        in.r14 = 2ull << 4;        // page index 2 -> bit 63 == 0 -> edx == 4
        abi_canary_run_jmp_aligned(&in, &out0, game_events_subpage_virtual_free_op_entry());
        std::string e0, e1;
        const bool abi0 = verify_abi(in, out0, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, e0);
        const bool fn0 = (out0.rdx == 4) && (out0.rdi == 0x10000020000ull) && (out0.r8 == 0x10000020000ull) &&
                         (out0.r9 == 0x10000) && (out0.rcx == in.rbx) && (sink_rec.pool_free_calls == 1) &&
                         (sink_rec.pool_free_va == 0x10000020000ull) && (sink_rec.pool_free_bytes == 0x10000);

        in.r14 = 3ull << 4; // page index 3 -> bit 63 == 1 -> edx == 3
        abi_canary_run_jmp_aligned(&in, &out1, game_events_subpage_virtual_free_op_entry());
        const bool abi1 = verify_abi(in, out1, kAllCalleeGprs & ~kRdi, XmmCheck::All0To15, 0, e1);
        const bool fn1 = (out1.rdx == 3) && (sink_rec.pool_free_calls == 2);
        report("stub_13_host_mem_subpage_free_op_stub", abi0 && fn0 && abi1 && fn1, e0.empty() ? e1 : e0);
    }

    // 14. memory.sub390_commit (host_ge_sub390_commit + host_orig_sub390_commit 16-byte prologue trampoline)
    {
        static uint32_t s_abi_s390_was_neg = 0;
        static uint8_t* s_abi_s390_elem = nullptr;
        static auto fake_commit_body = +[](uint8_t* owner) __attribute__((ms_abi)) -> uint32_t {
            if (s_abi_s390_elem) {
                const int32_t slot = 3;
                std::memcpy(s_abi_s390_elem + 0x14, &slot, sizeof slot);
                s_abi_s390_elem[0x18] &= static_cast<uint8_t>(~2u);
            }
            const uint64_t cleared = 0x42u;
            std::memcpy(owner + 0x10, &cleared, sizeof cleared);
            return 0x42u;
        };
        static uint64_t s_abi_s390_helper_fn = reinterpret_cast<uint64_t>(fake_commit_body);
        static void* resume_fn = nullptr;
        __asm__(".text\n"
                "lea 1f(%%rip), %0\n"
                "jmp 2f\n"
                ".p2align 4\n"
                "1:\n"
                "  movl $0, %1\n"
                "  jns 3f\n"
                "  movl $1, %1\n"
                "3:\n"
                "  call *%2\n"
                "  add $0x28, %%rsp\n"
                "  pop %%rbx\n"
                "  pop %%rdi\n"
                "  pop %%rsi\n"
                "  pop %%r14\n"
                "  ret\n"
                "2:\n"
                : "=r"(resume_fn)
                : "m"(s_abi_s390_was_neg), "m"(s_abi_s390_helper_fn)
                : "memory");

        alignas(16) uint8_t pool0_obj[0x30]{};
        const uint64_t pool0_base = 0x89000000ull;
        const uint32_t pool0_esz = 0x20u;
        std::memcpy(pool0_obj + 0x10, &pool0_base, sizeof pool0_base);
        std::memcpy(pool0_obj + 0x20, &pool0_esz, sizeof pool0_esz);
        alignas(16) uint8_t reg[0x40]{};
        const uint32_t reg_cnt = 1u;
        const uint8_t* p0_ptr = pool0_obj;
        std::memcpy(reg + 0x04, &reg_cnt, sizeof reg_cnt);
        std::memcpy(reg + 0x08, &p0_ptr, sizeof p0_ptr);

        alignas(16) uint8_t elem[0x40]{};
        elem[0x18] = 2u; // dirty
        const int32_t neg1 = -1;
        std::memcpy(elem + 0x14, &neg1, sizeof neg1);
        s_abi_s390_elem = elem;
        uint8_t* elem_list[1] = {elem};
        alignas(16) uint8_t owner[0x20]{};
        const uint32_t cnt = 1u;
        const uint8_t* const* list_ptr = elem_list;
        std::memcpy(owner + 0x04, &cnt, sizeof cnt);
        std::memcpy(owner + 0x08, &list_ptr, sizeof list_ptr);

        game_events_bind_sub390_commit_for_test(reinterpret_cast<uint64_t>(resume_fn), 0x144f3f640ull, reg, nullptr,
                                                nullptr, nullptr, nullptr, nullptr);

        // Clean fast path (state >= 0): returns slot & 0x3fffff without calling resume_fn or sink.
        sink_rec = {};
        s_abi_s390_was_neg = 99u;
        const uint64_t clean_state = 0x0000000000800123ull;
        std::memcpy(owner + 0x10, &clean_state, sizeof clean_state);
        AbiState in_c = make_canaries(), out_c{};
        in_c.rcx = reinterpret_cast<uint64_t>(owner);
        abi_canary_run_call(&in_c, &out_c, game_events_sub390_commit_entry());
        std::string err_c;
        const bool abi_c = verify_abi(in_c, out_c, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err_c);
        const bool fn_c = (out_c.rax == 0x123u) && (s_abi_s390_was_neg == 99u) && (sink_rec.batch_calls == 0);

        // Dirty path (state < 0): replays 16-byte prologue with SF=1, commits primary slot in 1 batch call.
        sink_rec = {};
        const uint64_t dirty_state = (1ull << 63) | 0x7u;
        std::memcpy(owner + 0x10, &dirty_state, sizeof dirty_state);
        AbiState in_d = make_canaries(), out_d{};
        in_d.rcx = reinterpret_cast<uint64_t>(owner);
        abi_canary_run_call(&in_d, &out_d, game_events_sub390_commit_entry());
        std::string err_d;
        const bool abi_d = verify_abi(in_d, out_d, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err_d);
        const bool fn_d = (out_d.rax == 0x42u) && (s_abi_s390_was_neg == 1u) && (sink_rec.batch_calls == 1) &&
                          (sink_rec.batch_spans == 1) && (sink_rec.batch_bytes == 0x20u) &&
                          (sink_rec.batch_pc == 0x144f3f640ull);
        s_abi_s390_elem = nullptr;
        report("stub_14_host_ge_sub390_commit_clean_and_dirty", abi_c && fn_c && abi_d && fn_d,
               err_c.empty() ? err_d : err_c);
    }

    // 20. host_ge_sub390_boot_publish_stub (8-pop epilogue + tail-call ms_abi)
    {
        sink_rec = {};
        const uint64_t s390_va = 0x88f00000ull, s390_sz = 0x00b7b000ull;
        game_events_bind_sub390_boot_publish_for_test(&s390_va, &s390_sz, 0x140cc1393ull);
        AbiState in = make_canaries(), out{};
        abi_canary_run_epilogue_8pop(&in, &out, game_events_sub390_boot_publish_entry(), 0x28, 0, 0);
        std::string err;
        const bool abi_ok = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err);
        const bool fn_ok = (sink_rec.wb_calls == 1) && (sink_rec.wb_va == s390_va) && (sink_rec.wb_bytes == s390_sz) &&
                           (sink_rec.wb_pc == 0x140cc1393ull);
        report("stub_20_host_ge_sub390_boot_publish_stub", abi_ok && fn_ok, err);
    }

    // 21 & 22. host_ge_sw_decode_multi_stub & host_ge_sw_decode_single_stub (poisoned upper 32 on eax!)
    {
        game_events_bind_sw_decode_for_test(reinterpret_cast<uint64_t>(&abi_wrap_mock_sw_decode_callee), 0x141330a9cull,
                                            reinterpret_cast<uint64_t>(&abi_wrap_mock_sw_decode_callee),
                                            0x141330ab7ull);

        // 21. sw_decode_multi
        sink_rec = {};
        g_mock = {.ret_val = 1, .advance_bytes = 0x400};
        alignas(16) uint8_t ctx[0x40]{};
        const uint64_t start_va = 0x10001000000ull;
        std::memcpy(ctx + 0x18, &start_va, 8);
        AbiState in = make_canaries(), out{};
        const uint64_t full64_arg = 0x123456789abcdef0ull;
        abi_canary_run_epilogue_2pop(&in, &out, game_events_sw_decode_multi_entry(), reinterpret_cast<uint64_t>(ctx),
                                     full64_arg);
        std::string err_m;
        const bool abi_m = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err_m);
        const bool fn_m = (g_mock.calls == 1) && (g_mock.arg0 == full64_arg) && (g_mock.rsp_mod16 == 8) &&
                          ((out.rax & 0xff) == 1) && (sink_rec.wb_calls == 1) && (sink_rec.wb_va == start_va) &&
                          (sink_rec.wb_bytes == 0x400) && (sink_rec.wb_pc == 0x141330a9cull);
        report("stub_21_host_ge_sw_decode_multi_stub", abi_m && fn_m, err_m);

        // 22. sw_decode_single (poisoned upper 32 bits on eax -> callee MUST receive zero-extended 0x7b!)
        sink_rec = {};
        g_mock = {.ret_val = 1, .advance_bytes = 0x300};
        std::memcpy(ctx + 0x18, &start_va, 8);
        out = {};
        abi_canary_run_epilogue_2pop(&in, &out, game_events_sw_decode_single_entry(), reinterpret_cast<uint64_t>(ctx),
                                     poison32(0x7bu));
        std::string err_s;
        const bool abi_s = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, err_s);
        const bool fn_s = (g_mock.calls == 1) && (g_mock.arg0 == 0x7bull) && (g_mock.rsp_mod16 == 8) &&
                          ((out.rax & 0xff) == 1) && (sink_rec.wb_calls == 1) && (sink_rec.wb_va == start_va) &&
                          (sink_rec.wb_bytes == 0x300) && (sink_rec.wb_pc == 0x141330ab7ull);
        report("stub_22_host_ge_sw_decode_single_stub_poison32", abi_s && fn_s, err_s);
    }

    // 23. host_ge_cpu_map_unmap_stub (both early-ret when rec[0x10]==0 and resume path when rec[0x10]!=0)
    {
        sink_rec = {};
        game_events_bind_cpu_map_unmap_for_test(reinterpret_cast<uint64_t>(&abi_canary_resume_ret), 0, 0, 0);
        alignas(16) uint8_t rec[0x40]{};
        const uint64_t base_va = 0x10002000000ull, wbeg = 0x100, wend = 0x500, res_ptr = 0xfeedface00000010ull;
        const uint32_t mapped_sz = 0x2000;
        std::memcpy(rec + 0x00, &base_va, 8);
        std::memcpy(rec + 0x18, &mapped_sz, 4);
        std::memcpy(rec + 0x20, &wbeg, 8);
        std::memcpy(rec + 0x28, &wend, 8);
        std::memcpy(rec + 0x30, &res_ptr, 8);
        rec[0x3c] = 2;

        // Path A: rec[0x10] == 0 -> early ret
        AbiState in = make_canaries(), out0{}, out1{};
        in.rcx = reinterpret_cast<uint64_t>(rec);
        abi_canary_run_call(&in, &out0, game_events_cpu_map_unmap_entry());
        std::string e0, e1;
        const bool abi0 = verify_abi(in, out0, kAllCalleeGprs, XmmCheck::All0To15, 0, e0);
        const bool fn0 = (out0.rcx == 0) && (out0.r8 == in.rcx) && (sink_rec.wb_calls == 1) &&
                         (sink_rec.wb_va == base_va + wbeg) && (sink_rec.wb_bytes == wend - wbeg) &&
                         (sink_rec.wb_pc == out0.ret_pc);

        // Path B: rec[0x10] != 0 -> jumps to resume with rcx=rec[0x10], rdx=rec[0x30], r8=rec
        const uint64_t com_ptr = 0x1122334455667788ull;
        std::memcpy(rec + 0x10, &com_ptr, 8);
        abi_canary_run_call(&in, &out1, game_events_cpu_map_unmap_entry());
        const bool abi1 = verify_abi(in, out1, kAllCalleeGprs, XmmCheck::All0To15, 0, e1);
        const bool fn1 =
            (out1.rcx == com_ptr) && (out1.rdx == res_ptr) && (out1.r8 == in.rcx) && (sink_rec.wb_calls == 2);
        report("stub_23_host_ge_cpu_map_unmap_stub", abi0 && fn0 && abi1 && fn1, e0.empty() ? e1 : e0);
    }

    // 24. host_ge_cpu_map_track_stub (8-pop epilogue + poisoned upper 56 bits on al ok flag!)
    {
        game_events_reset_stats();
        game_events_configure({.log = "0", .checking = true});
        game_events_bind_cpu_map_track_for_test(0, 0);
        game_events_on_frame(10);

        alignas(16) uint8_t rec_fail[0x40]{}, rec_ok[0x40]{};
        const uint64_t va_fail = 0x200010000ull, va_ok = 0x200020000ull;
        std::memcpy(rec_fail + 0x00, &va_fail, 8);
        std::memcpy(rec_ok + 0x00, &va_ok, 8);
        rec_fail[0x3c] = 2;
        rec_ok[0x3c] = 2;

        // Case A: al == 0 with poisoned upper 32 bits (0xdeadbeef00000000) -> MUST NOT track, MUST return orig_rax!
        AbiState in = make_canaries(), out0{}, out1{};
        abi_canary_run_epilogue_8pop(&in, &out0, game_events_cpu_map_track_entry(), 0x6f8,
                                     reinterpret_cast<uint64_t>(rec_fail), poison32(0u));
        std::string e0, e1;
        const bool abi0 = verify_abi(in, out0, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e0);
        const auto st0 = game_events_stats();
        const bool fn0 = (out0.rax == poison32(0u)) && (st0.cpu_map_outstanding_total == 0);

        // Case B: al == 1 with poisoned upper 32 bits (0xdeadbeef00000001) -> MUST track, MUST return orig_rax!
        abi_canary_run_epilogue_8pop(&in, &out1, game_events_cpu_map_track_entry(), 0x6f8,
                                     reinterpret_cast<uint64_t>(rec_ok), poison32(1u));
        const bool abi1 = verify_abi(in, out1, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e1);
        const auto st1 = game_events_stats();
        const bool fn1 = (out1.rax == poison32(1u)) && (st1.cpu_map_outstanding_total == 1) &&
                         !st1.cpu_map_outstanding.empty() && (st1.cpu_map_outstanding[0].caller_pc == out1.ret_pc);
        game_events_configure({});
        game_events_reset_stats();
        report("stub_24_host_ge_cpu_map_track_stub_poison32", abi0 && fn0 && abi1 && fn1, e0.empty() ? e1 : e0);
    }

    // 25 & 26. Direct single-pass C++ MS-ABI builders `host_ge_desc_table_build_{gfx,cmp}` (incl. lazy upload + AVX2
    // WC stream, zero replay trampoline!).
    {
        struct SyntheticView {
            uint8_t pad[0x18];
            const uint8_t* desc;
        };
        struct SyntheticCbv {
            uint8_t pad[0x38];
            const uint8_t* desc;
        };
        alignas(32) static uint8_t s_srv_desc[32];
        alignas(32) static uint8_t s_uav_desc[32];
        alignas(32) static uint8_t s_cbv_desc[32];
        alignas(32) static uint8_t s_null_srv_bytes[5][32];
        alignas(32) static uint8_t s_null_uav_bytes[5][32];
        alignas(32) static uint8_t s_null_cbv_bytes[32];
        std::memset(s_srv_desc, 0x40, 32);
        std::memset(s_uav_desc, 0x41, 32);
        std::memset(s_cbv_desc, 0x42, 32);
        for (int k = 0; k < 5; ++k) {
            std::memset(s_null_srv_bytes[k], 0x80 + k, 32);
            std::memset(s_null_uav_bytes[k], 0x90 + k, 32);
        }
        std::memset(s_null_cbv_bytes, 0xa0, 32);
        static SyntheticView s_srv_view{{}, s_srv_desc};
        static SyntheticView s_uav_view{{}, s_uav_desc};
        static SyntheticCbv s_cbv_buf{{}, s_cbv_desc};
        static const void* s_null_srv_tbl[5] = {s_null_srv_bytes[0], s_null_srv_bytes[1], s_null_srv_bytes[2],
                                                s_null_srv_bytes[3], s_null_srv_bytes[4]};
        static const void* s_null_uav_tbl[5] = {s_null_uav_bytes[0], s_null_uav_bytes[1], s_null_uav_bytes[2],
                                                s_null_uav_bytes[3], s_null_uav_bytes[4]};
        static const void* s_null_cbv_ptr = s_null_cbv_bytes;
        struct LazyMock {
            static __attribute__((ms_abi)) uint64_t srv(uint64_t cmd_ctx, uint64_t slot, uint64_t old_ptr,
                                                        uint64_t inline_bytes) noexcept {
                ++g_mock.calls;
                g_mock.arg0 = cmd_ctx;
                g_mock.arg1 = slot;
                g_mock.arg2 = inline_bytes;
                (void)old_ptr;
                return reinterpret_cast<uint64_t>(&s_srv_view);
            }
            static __attribute__((ms_abi)) uint64_t cbv(uint64_t cmd_ctx, uint64_t slot, uint64_t old_ptr,
                                                        uint64_t inline_bytes) noexcept {
                ++g_mock.calls;
                g_mock.arg0 = cmd_ctx;
                g_mock.arg1 = slot;
                g_mock.arg2 = inline_bytes;
                (void)old_ptr;
                return reinterpret_cast<uint64_t>(&s_cbv_buf);
            }
        };
        DescTableBuildTestBindings binds{};
        binds.null_srv = s_null_srv_tbl;
        binds.null_uav = s_null_uav_tbl;
        binds.null_cbv = &s_null_cbv_ptr;
        binds.gfx_srv_inline_thunk = reinterpret_cast<uint64_t>(&LazyMock::srv);
        binds.gfx_cbv_inline_thunk = reinterpret_cast<uint64_t>(&LazyMock::cbv);
        binds.cmp_srv_inline_thunk = reinterpret_cast<uint64_t>(&LazyMock::srv);
        binds.cmp_cbv_inline_thunk = reinterpret_cast<uint64_t>(&LazyMock::cbv);
        game_events_bind_desc_table_build_for_test(binds);

        std::vector<uint8_t> fake_ctx(0x13000, 0);
        const uint64_t cmd_ctx = reinterpret_cast<uint64_t>(fake_ctx.data());
        auto* srv_views = reinterpret_cast<uint64_t*>(fake_ctx.data() + 0x40);
        auto* uav_views = reinterpret_cast<uint64_t*>(fake_ctx.data() + 0x39c0);
        auto* cbv_bufs = reinterpret_cast<uint64_t*>(fake_ctx.data() + 0x5540);
        auto* srv_inl = reinterpret_cast<uint16_t*>(fake_ctx.data() + 0x6200);
        auto* cbv_inl = reinterpret_cast<uint16_t*>(fake_ctx.data() + 0x70c0);
        uav_views[2] = reinterpret_cast<uint64_t>(&s_uav_view);

        alignas(64) uint8_t fake_range_c[4096]{};
        host::gfx::memory::ScopedRangeCShadow scoped(reinterpret_cast<uint64_t>(fake_range_c), sizeof fake_range_c);

        alignas(16) uint8_t layout[128]{};
        // Sparse 6-slot layout (slots 0=SRV inline, 2=UAV bound, 5=CBV inline; slots 1,3,4 unwritten -> zeroed).
        const uint16_t n_slots = 6;
        std::memcpy(layout + 8, &n_slots, 2);
        layout[0xb] = 1; // 1 SRV (slot 1 -> dst 0)
        layout[0xd] = 1; // 1 UAV (slot 2 -> dst 2)
        layout[0xf] = 1; // 1 CBV (slot 3 -> dst 5)
        auto* ents = reinterpret_cast<uint32_t*>(layout + 0x18);
        ents[0] = (0u << 16) | 1u;
        ents[1] = (2u << 16) | 2u;
        ents[2] = (5u << 16) | 3u;

        auto test_desc_builder = [&](const char* name, void* builder_fn, uint64_t ctx_sub_off, uint64_t dst_off) {
            g_mock = {};
            srv_views[1] = 0;
            cbv_bufs[3] = 0;
            srv_inl[1] = 64u;
            cbv_inl[3] = 128u;
            const uint64_t wc_dst = reinterpret_cast<uint64_t>(fake_range_c + dst_off);
            std::memset(fake_range_c + dst_off, 0xaa, n_slots * 32);
            AbiState in = make_canaries(), out_wrap{};
            in.rcx = cmd_ctx + ctx_sub_off;
            in.rdx = reinterpret_cast<uint64_t>(layout);
            in.r8 = wc_dst;
            abi_canary_run_call(&in, &out_wrap, builder_fn);
            std::string e_wrap;
            const bool abi_wrap = verify_abi(in, out_wrap, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_wrap);
            const bool fn_wrap = (g_mock.calls == 2) && (g_mock.arg0 == cmd_ctx) && (srv_inl[1] == 0) &&
                                 (cbv_inl[3] == 0) && (fake_range_c[dst_off] == 0x40) &&
                                 (fake_range_c[dst_off + 32] == 0x00) && (fake_range_c[dst_off + 64] == 0x41) &&
                                 (fake_range_c[dst_off + 160] == 0x42);
            report(name, abi_wrap && fn_wrap, e_wrap);
        };

        test_desc_builder("stub_25_desc_table_build_gfx_single_pass_avx2", game_events_desc_table_build_gfx_entry(),
                          0x12780ull, 128);
        test_desc_builder("stub_26_desc_table_build_cmp_single_pass_avx2", game_events_desc_table_build_cmp_entry(),
                          0x12300ull, 512);
    }

    // 27. Direct MS-x64 callbacks with 32-bit integer parameters + poisoned upper 32 bits!
    {
        sink_rec = {};
        // 27a. host_ge_on_free_mip_block(uint64_t gpu_va, uint32_t bytes)
        AbiState in = make_canaries(), out{};
        in.rcx = 0x20000e00000ull;
        in.rdx = poison32(0x14000u);
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&host_ge_on_free_mip_block));
        std::string e_a, e_b;
        const bool ok_a = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_a) &&
                          (sink_rec.free_mip_calls == 1) && (sink_rec.free_mip_va == 0x20000e00000ull) &&
                          (sink_rec.free_mip_bytes == 0x14000u);

        // 27b. host_ge_on_cpu_map_track(rec, uint32_t ok, return_pc, orig_rax) with ok = 0xdeadbeef00000000 (false!)
        game_events_reset_stats();
        game_events_configure({.log = "0", .checking = true});
        game_events_bind_cpu_map_track_for_test(0, 0);
        alignas(16) uint8_t rec[0x40]{};
        const uint64_t va = 0x200030000ull;
        std::memcpy(rec, &va, 8);
        rec[0x3c] = 2;
        in = make_canaries();
        out = {};
        in.rcx = reinterpret_cast<uint64_t>(rec);
        in.rdx = poison32(0u); // 32-bit ok == 0 despite non-zero upper 32 bits!
        in.r8 = 0x145000000ull;
        in.r9 = 0xabcdef0100000000ull;
        abi_canary_run_call(&in, &out, reinterpret_cast<void*>(&host_ge_on_cpu_map_track));
        const auto st = game_events_stats();
        const bool ok_b = verify_abi(in, out, kAllCalleeGprs, XmmCheck::CalleeSaved6To15, 0, e_b) &&
                          (out.rax == in.r9) && (st.cpu_map_outstanding_total == 0);

        game_events_configure({});
        game_events_reset_stats();
        report("direct_ms_abi_32bit_arg_poison_callbacks", ok_a && ok_b, e_a.empty() ? e_b : e_a);
    }

    game_events_clear_sink();
    return host::test::failures() ? 1 : 0;
}
