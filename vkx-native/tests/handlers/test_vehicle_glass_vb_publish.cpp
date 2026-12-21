// Ported from the shared port's host/app/tests/test_vehicle_glass_vb_publish.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline patch-binding, MS x64 ABI, null-safety, and VRAM-publish unit tests for the 3
// CVehicleGlassComponent dynamic cracked-glass vertex buffer publish hooks
// (host/app/src/vehicle_glass_vb_publish.{h,cpp}, vehicle_glass_vb_publish_stub.S).

#include "game_events.h"
#include "guest_grc_layout.h"
#include "guest_hook.h"
#include "vkx_rules.h"
#include "test_support/check.h"
#include "vehicle_glass_vb_publish.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct InitialCheck {
    uint64_t out_rax = 0;     // +0: rax after replayed mov rax, [r15+0x28]
    uint64_t out_rcx = 0;     // +8: volatile rcx preserved
    uint64_t out_rdx = 0;     // +16: volatile rdx preserved
    uint64_t out_r8 = 0;      // +24: volatile r8 preserved
    uint64_t out_r9 = 0;      // +32: volatile r9 preserved
    uint64_t out_r10 = 0;     // +40: volatile r10 preserved
    uint64_t out_r11 = 0;     // +48: volatile r11 preserved
    uint64_t out_rbx = 0;     // +56: callee-saved rbx preserved
    uint64_t out_r12 = 0;     // +64: callee-saved r12 preserved
    uint64_t out_r15 = 0;     // +72: r15 (component*) preserved
    uint64_t out_flags = 0;   // +80: arithmetic flags preserved (CF/ZF/SF/OF)
    uint64_t out_xmm6_lo = 0; // +88: xmm6 low qword preserved
    uint64_t out_xmm6_hi = 0; // +96: xmm6 high qword preserved
};

struct EpilogueCheck {
    uint64_t ret_rbx = 0;     // +0
    uint64_t ret_rbp = 0;     // +8 (delta from expected rbp, should be 0)
    uint64_t ret_rdi = 0;     // +16
    uint64_t ret_rsi = 0;     // +24
    uint64_t ret_r12 = 0;     // +32
    uint64_t ret_r13 = 0;     // +40
    uint64_t ret_r14 = 0;     // +48
    uint64_t ret_r15 = 0;     // +56
    uint64_t ret_xmm6_lo = 0; // +64
    uint64_t ret_xmm6_hi = 0; // +72
};

static_assert(offsetof(InitialCheck, out_rax) == 0);
static_assert(offsetof(InitialCheck, out_rcx) == 8);
static_assert(offsetof(InitialCheck, out_rdx) == 16);
static_assert(offsetof(InitialCheck, out_r8) == 24);
static_assert(offsetof(InitialCheck, out_r9) == 32);
static_assert(offsetof(InitialCheck, out_r10) == 40);
static_assert(offsetof(InitialCheck, out_r11) == 48);
static_assert(offsetof(InitialCheck, out_rbx) == 56);
static_assert(offsetof(InitialCheck, out_r12) == 64);
static_assert(offsetof(InitialCheck, out_r15) == 72);
static_assert(offsetof(InitialCheck, out_flags) == 80);
static_assert(offsetof(InitialCheck, out_xmm6_lo) == 88);
static_assert(offsetof(InitialCheck, out_xmm6_hi) == 96);

static_assert(offsetof(EpilogueCheck, ret_rbx) == 0);
static_assert(offsetof(EpilogueCheck, ret_rbp) == 8);
static_assert(offsetof(EpilogueCheck, ret_rdi) == 16);
static_assert(offsetof(EpilogueCheck, ret_rsi) == 24);
static_assert(offsetof(EpilogueCheck, ret_r12) == 32);
static_assert(offsetof(EpilogueCheck, ret_r13) == 40);
static_assert(offsetof(EpilogueCheck, ret_r14) == 48);
static_assert(offsetof(EpilogueCheck, ret_r15) == 56);
static_assert(offsetof(EpilogueCheck, ret_xmm6_lo) == 64);
static_assert(offsetof(EpilogueCheck, ret_xmm6_hi) == 72);

extern "C" {
void vehicle_glass_vb_initial_stub();
void vehicle_glass_vb_rebuild_stub();
void vehicle_glass_vb_tracked_stub();

InitialCheck* vg_test_init_check = nullptr;

__attribute__((ms_abi)) void vg_test_call_initial(void* component, InitialCheck* out);
void vg_test_initial_resume();
__attribute__((ms_abi)) void vg_test_call_rebuild(void* component, EpilogueCheck* out);
__attribute__((ms_abi)) void vg_test_call_tracked(void* component, EpilogueCheck* out);
}

__asm__(".text\n"
        // 1. rcx = component*, rdx = InitialCheck*.
        //    Sets sentinel values in volatile + callee-saved GPRs, xmm6, and flags (ZF=1, CF=1),
        //    puts component* in r15, jumps into vehicle_glass_vb_initial_stub, and resumes at vg_test_initial_resume.
        ".globl vg_test_call_initial\n"
        ".p2align 4\n"
        "vg_test_call_initial:\n"
        "  push %rbx\n"
        "  push %rbp\n"
        "  push %rdi\n"
        "  push %rsi\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  sub $56, %rsp\n"
        "  vmovups %xmm6, 32(%rsp)\n"
        "  mov %rdx, vg_test_init_check(%rip)\n"
        "  mov %rcx, %r15\n"
        "  movabs $0x1111111111111111, %rax\n"
        "  movabs $0x2222222222222222, %rcx\n"
        "  movabs $0x3333333333333333, %rdx\n"
        "  movabs $0x4444444444444444, %r8\n"
        "  movabs $0x5555555555555555, %r9\n"
        "  movabs $0x6666666666666666, %r10\n"
        "  movabs $0x7777777777777777, %r11\n"
        "  movabs $0x8888888888888888, %rbx\n"
        "  movabs $0x9999999999999999, %r12\n"
        "  vmovq %rbx, %xmm6\n"
        "  vpinsrq $1, %r12, %xmm6, %xmm6\n"
        "  xor %esi, %esi\n" // ZF = 1, SF = 0, OF = 0
        "  stc\n"            // CF = 1
        "  jmp vehicle_glass_vb_initial_stub\n"

        ".globl vg_test_initial_resume\n"
        ".p2align 4\n"
        "vg_test_initial_resume:\n"
        "  pushfq\n"
        "  pop %rdi\n"
        "  mov vg_test_init_check(%rip), %rsi\n"
        "  mov %rax, 0(%rsi)\n"
        "  mov %rcx, 8(%rsi)\n"
        "  mov %rdx, 16(%rsi)\n"
        "  mov %r8,  24(%rsi)\n"
        "  mov %r9,  32(%rsi)\n"
        "  mov %r10, 40(%rsi)\n"
        "  mov %r11, 48(%rsi)\n"
        "  mov %rbx, 56(%rsi)\n"
        "  mov %r12, 64(%rsi)\n"
        "  mov %r15, 72(%rsi)\n"
        "  mov %rdi, 80(%rsi)\n"
        "  vmovq %xmm6, 88(%rsi)\n"
        "  vpextrq $1, %xmm6, 96(%rsi)\n"
        "  vmovups 32(%rsp), %xmm6\n"
        "  add $56, %rsp\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rsi\n"
        "  pop %rdi\n"
        "  pop %rbp\n"
        "  pop %rbx\n"
        "  ret\n"

        // 2. rcx = component*, rdx = EpilogueCheck*.
        //    Mirrors exact prologue/frame of 0x1409b1cc0 (push r15..rbx; sub $0x138, %rsp; mov rcx, 0x70(%rsp)).
        ".globl vg_test_call_rebuild\n"
        ".p2align 4\n"
        "vg_test_call_rebuild:\n"
        "  push %rbx\n"
        "  push %rbp\n"
        "  push %rdi\n"
        "  push %rsi\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  sub $56, %rsp\n"
        "  vmovups %xmm6, 32(%rsp)\n"
        "  mov %rdx, 16(%rsp)\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  movabs $0x2233445566778899, %rbp\n"
        "  movabs $0x33445566778899aa, %rdi\n"
        "  movabs $0x445566778899aabb, %rsi\n"
        "  movabs $0x5566778899aabbcc, %r12\n"
        "  movabs $0x66778899aabbccdd, %r13\n"
        "  movabs $0x778899aabbccddee, %r14\n"
        "  movabs $0x8899aabbccddeeff, %r15\n"
        "  vmovq %rbx, %xmm6\n"
        "  vpinsrq $1, %r12, %xmm6, %xmm6\n"
        "  call .Lvg_fake_rebuild\n"
        "  mov 16(%rsp), %rax\n"
        "  mov %rbx, 0(%rax)\n"
        "  mov %rbp, 8(%rax)\n"
        "  mov %rdi, 16(%rax)\n"
        "  mov %rsi, 24(%rax)\n"
        "  mov %r12, 32(%rax)\n"
        "  mov %r13, 40(%rax)\n"
        "  mov %r14, 48(%rax)\n"
        "  mov %r15, 56(%rax)\n"
        "  vmovq %xmm6, 64(%rax)\n"
        "  vpextrq $1, %xmm6, 72(%rax)\n"
        "  vmovups 32(%rsp), %xmm6\n"
        "  add $56, %rsp\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rsi\n"
        "  pop %rdi\n"
        "  pop %rbp\n"
        "  pop %rbx\n"
        "  ret\n"

        ".p2align 4\n"
        ".Lvg_fake_rebuild:\n"
        "  push %r15\n"
        "  push %r14\n"
        "  push %r13\n"
        "  push %r12\n"
        "  push %rsi\n"
        "  push %rdi\n"
        "  push %rbp\n"
        "  push %rbx\n"
        "  sub $0x138, %rsp\n"
        "  mov %rcx, 0x70(%rsp)\n"
        "  xor %rcx, %rcx\n" // clobber entry rcx so stub MUST read [rsp+0x70]
        "  jmp vehicle_glass_vb_rebuild_stub\n"

        // 3. rcx = component*, rdx = EpilogueCheck*.
        //    Mirrors exact prologue/frame of 0x143361680 (push r15..rbx; sub $0x188, %rsp; mov rcx, %rsi).
        ".globl vg_test_call_tracked\n"
        ".p2align 4\n"
        "vg_test_call_tracked:\n"
        "  push %rbx\n"
        "  push %rbp\n"
        "  push %rdi\n"
        "  push %rsi\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  sub $56, %rsp\n"
        "  vmovups %xmm6, 32(%rsp)\n"
        "  mov %rdx, 16(%rsp)\n"
        "  movabs $0x1122334455667788, %rbx\n"
        "  movabs $0x2233445566778899, %rbp\n"
        "  movabs $0x33445566778899aa, %rdi\n"
        "  movabs $0x445566778899aabb, %rsi\n"
        "  movabs $0x5566778899aabbcc, %r12\n"
        "  movabs $0x66778899aabbccdd, %r13\n"
        "  movabs $0x778899aabbccddee, %r14\n"
        "  movabs $0x8899aabbccddeeff, %r15\n"
        "  vmovq %rbx, %xmm6\n"
        "  vpinsrq $1, %r12, %xmm6, %xmm6\n"
        "  call .Lvg_fake_tracked\n"
        "  mov 16(%rsp), %rax\n"
        "  mov %rbx, 0(%rax)\n"
        "  mov %rbp, 8(%rax)\n"
        "  mov %rdi, 16(%rax)\n"
        "  mov %rsi, 24(%rax)\n"
        "  mov %r12, 32(%rax)\n"
        "  mov %r13, 40(%rax)\n"
        "  mov %r14, 48(%rax)\n"
        "  mov %r15, 56(%rax)\n"
        "  vmovq %xmm6, 64(%rax)\n"
        "  vpextrq $1, %xmm6, 72(%rax)\n"
        "  vmovups 32(%rsp), %xmm6\n"
        "  add $56, %rsp\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rsi\n"
        "  pop %rdi\n"
        "  pop %rbp\n"
        "  pop %rbx\n"
        "  ret\n"

        ".p2align 4\n"
        ".Lvg_fake_tracked:\n"
        "  push %r15\n"
        "  push %r14\n"
        "  push %r13\n"
        "  push %r12\n"
        "  push %rsi\n"
        "  push %rdi\n"
        "  push %rbp\n"
        "  push %rbx\n"
        "  sub $0x188, %rsp\n"
        "  mov %rcx, %rsi\n"
        "  xor %rcx, %rcx\n" // clobber entry rcx so stub MUST read rsi
        "  jmp vehicle_glass_vb_tracked_stub\n");

namespace {

struct PublishRec {
    uint64_t cpu_va = 0;
    uint64_t bytes = 0;
    uint64_t site = 0;
    uint64_t active_slot_during_cb = 0;
    uint64_t pending_slot_during_cb = 0;
};

struct FakeGrcBuffer {
    alignas(16) uint8_t raw[0x48]{};
    void set(uint64_t cpu_va, uint32_t element_count, uint16_t element_stride_packed) {
        std::memset(raw, 0, sizeof(raw));
        // Poison +0x10 (resource_flags) to ensure handler reads +0x18 (grcBuffer::memory), never +0x10.
        const uint64_t poison = 0xbad0000000000000ull;
        std::memcpy(raw + 0x10, &poison, sizeof(poison));
        std::memcpy(raw + host::app::guest_grc::kElementCountOff, &element_count, sizeof(element_count));
        std::memcpy(raw + host::app::guest_grc::kElementStrideOff, &element_stride_packed,
                    sizeof(element_stride_packed));
        std::memcpy(raw + host::app::guest_grc::kMemoryOff, &cpu_va, sizeof(cpu_va));
    }
};

struct FakeVbWrapper {
    alignas(16) uint8_t raw[0x30]{};
    void set(uint64_t cpu_data, FakeGrcBuffer* grc_buf) {
        std::memset(raw, 0, sizeof(raw));
        std::memcpy(raw + 0x18, &cpu_data, sizeof(cpu_data));
        const uint64_t buf_ptr = reinterpret_cast<uint64_t>(grc_buf);
        std::memcpy(raw + 0x20, &buf_ptr, sizeof(buf_ptr));
    }
};

struct FakeGlassComponent {
    alignas(16) uint8_t raw[0x40]{};
    uint64_t active_vb() const {
        uint64_t v = 0;
        std::memcpy(&v, raw + 0x20, sizeof(v));
        return v;
    }
    uint64_t pending_vb() const {
        uint64_t v = 0;
        std::memcpy(&v, raw + 0x28, sizeof(v));
        return v;
    }
    void set_active_vb(uint64_t p) { std::memcpy(raw + 0x20, &p, sizeof(p)); }
    void set_pending_vb(uint64_t p) { std::memcpy(raw + 0x28, &p, sizeof(p)); }
};

bool check_epilogue_regs(const EpilogueCheck& ec) {
    return ec.ret_rbx == 0x1122334455667788ull && ec.ret_rbp == 0x2233445566778899ull &&
           ec.ret_rdi == 0x33445566778899aaull && ec.ret_rsi == 0x445566778899aabbull &&
           ec.ret_r12 == 0x5566778899aabbccull && ec.ret_r13 == 0x66778899aabbccddull &&
           ec.ret_r14 == 0x778899aabbccddeeull && ec.ret_r15 == 0x8899aabbccddeeffull &&
           ec.ret_xmm6_lo == 0x1122334455667788ull && ec.ret_xmm6_hi == 0x5566778899aabbccull;
}

void test_all_three_stubs_and_null_safety() {
    host::app::guest_hook_configure();

    constexpr uint64_t kSite1 = 0x140f838beull;
    constexpr uint64_t kSite2 = 0x1409b2385ull;
    constexpr uint64_t kSite3 = 0x143361d2full;
    host::app::vehicle_glass_vb_bind_for_test(reinterpret_cast<uint64_t>(&vg_test_initial_resume), kSite1, kSite2,
                                              kSite3);

    alignas(64) uint8_t vb_backing[0x600]{};
    const uint64_t backing_va = reinterpret_cast<uint64_t>(vb_backing);

    FakeGrcBuffer grc_buf{};
    // 0x180 dwords * stride 4 = 0x600 bytes (including 0x80 vertex stream header); upper 4 bits of stride_packed set
    // to verify 0x0fff masking.
    grc_buf.set(backing_va, 0x180u, 0x5004u);

    FakeVbWrapper vb_wrapper{};
    vb_wrapper.set(backing_va, &grc_buf);
    const uint64_t wrapper_va = reinterpret_cast<uint64_t>(&vb_wrapper);

    FakeGlassComponent comp{};
    std::vector<PublishRec> seen;
    host::app::vehicle_glass_vb_set_publish_handler_for_test([&](uint64_t va, uint64_t bytes, uint64_t site) {
        seen.push_back({va, bytes, site, comp.active_vb(), comp.pending_vb()});
    });

    // 1. Site 1 (initial): publishes [comp+0x28] BEFORE moving to [comp+0x20], preserves all regs/flags/xmm6.
    comp.set_active_vb(0);
    comp.set_pending_vb(wrapper_va);
    InitialCheck ic{};
    vg_test_call_initial(&comp, &ic);
    constexpr uint64_t kArithFlagsMask = (1ull << 0) | (1ull << 6) | (1ull << 7) | (1ull << 11); // CF|ZF|SF|OF
    constexpr uint64_t kWantFlags = (1ull << 0) | (1ull << 6);                                   // CF=1, ZF=1
    const bool ok1_abi = ic.out_rax == wrapper_va && ic.out_rcx == 0x2222222222222222ull &&
                         ic.out_rdx == 0x3333333333333333ull && ic.out_r8 == 0x4444444444444444ull &&
                         ic.out_r9 == 0x5555555555555555ull && ic.out_r10 == 0x6666666666666666ull &&
                         ic.out_r11 == 0x7777777777777777ull && ic.out_rbx == 0x8888888888888888ull &&
                         ic.out_r12 == 0x9999999999999999ull && ic.out_r15 == reinterpret_cast<uint64_t>(&comp) &&
                         (ic.out_flags & kArithFlagsMask) == kWantFlags && ic.out_xmm6_lo == 0x8888888888888888ull &&
                         ic.out_xmm6_hi == 0x9999999999999999ull;
    const bool ok1_order = seen.size() == 1 && seen[0].cpu_va == backing_va && seen[0].bytes == 0x600u &&
                           seen[0].site == kSite1 && seen[0].active_slot_during_cb == 0 &&
                           seen[0].pending_slot_during_cb == wrapper_va && comp.active_vb() == wrapper_va &&
                           comp.pending_vb() == 0;
    seen.clear();

    // 2. Site 2 (rebuild): reads component* from [rsp+0x70], replays epilogue, publishes [comp+0x20].
    grc_buf.set(backing_va + 0x40, 0x80u, 0xa004u); // 0x200 bytes
    comp.set_active_vb(wrapper_va);
    comp.set_pending_vb(0);
    EpilogueCheck ec2{};
    vg_test_call_rebuild(&comp, &ec2);
    const bool ok2 = check_epilogue_regs(ec2) && seen.size() == 1 && seen[0].cpu_va == backing_va + 0x40 &&
                     seen[0].bytes == 0x200u && seen[0].site == kSite2;
    seen.clear();

    // 3. Site 3 (tracked): reads component* from rsi, replays epilogue, publishes [comp+0x20].
    grc_buf.set(backing_va + 0x80, 0x40u, 0xf004u); // 0x100 bytes
    comp.set_active_vb(wrapper_va);
    EpilogueCheck ec3{};
    vg_test_call_tracked(&comp, &ec3);
    const bool ok3 = check_epilogue_regs(ec3) && seen.size() == 1 && seen[0].cpu_va == backing_va + 0x80 &&
                     seen[0].bytes == 0x100u && seen[0].site == kSite3;
    seen.clear();

    // 4. Null / zero / invalid pointer safety across all failure/empty shapes.
    EpilogueCheck ec_null{};
    vg_test_call_rebuild(nullptr, &ec_null); // null component*
    const bool null_comp_ok = check_epilogue_regs(ec_null);
    vg_test_call_tracked(nullptr, &ec_null); // null component* on tracked path
    const bool null_comp3_ok = check_epilogue_regs(ec_null);

    comp.set_active_vb(0); // null vb_wrapper* (e.g. tracked failure/empty exit)
    vg_test_call_tracked(&comp, &ec_null);

    comp.set_pending_vb(0); // null vb_wrapper* on initial
    InitialCheck ic_null{};
    vg_test_call_initial(&comp, &ic_null);

    FakeVbWrapper null_buf_wrapper{};
    null_buf_wrapper.set(backing_va, nullptr); // null grcBuffer*
    comp.set_active_vb(reinterpret_cast<uint64_t>(&null_buf_wrapper));
    vg_test_call_rebuild(&comp, &ec_null);

    grc_buf.set(0, 0x100u, 4u); // null cpu_va
    comp.set_active_vb(wrapper_va);
    vg_test_call_rebuild(&comp, &ec_null);

    grc_buf.set(backing_va, 0u, 4u); // zero element_count
    vg_test_call_rebuild(&comp, &ec_null);

    grc_buf.set(backing_va, 0x100u, 0xf000u); // zero stride after & 0x0fff mask
    vg_test_call_rebuild(&comp, &ec_null);

    comp.set_active_vb(0xdeadbeef0000ull); // unmapped vb_wrapper* caught by safe_read_field
    vg_test_call_tracked(&comp, &ec_null);

    const bool null_safe_ok = null_comp_ok && null_comp3_ok && seen.empty();

    // 5. End-to-end routing through game_events_set_sink::publish_writeback when test handler is cleared.
    host::app::vehicle_glass_vb_set_publish_handler_for_test({});
    struct SinkCap {
        uint64_t va = 0, bytes = 0, caller = 0, seq = 0, count = 0;
    } cap{};
    host::app::GameEventSink sink{};
    sink.ctx = &cap;
    sink.publish_writeback = [](void* ctx, uint64_t va, uint64_t bytes, uint64_t caller, uint64_t seq) noexcept {
        auto* c = static_cast<SinkCap*>(ctx);
        c->va = va;
        c->bytes = bytes;
        c->caller = caller;
        c->seq = seq;
        ++c->count;
    };
    host::app::game_events_set_sink(sink);
    grc_buf.set(backing_va, 0x120u, 4u); // 0x480 bytes
    comp.set_active_vb(0);
    comp.set_pending_vb(wrapper_va);
    InitialCheck ic_sink{};
    vg_test_call_initial(&comp, &ic_sink);
    host::app::game_events_clear_sink();
    const bool sink_ok = cap.count == 1 && cap.va == backing_va && cap.bytes == 0x480u && cap.caller == kSite1 &&
                         cap.seq > 0 && comp.active_vb() == wrapper_va && comp.pending_vb() == 0;

    char buf[192];
    std::snprintf(buf, sizeof buf, "s1_abi=%d s1_ord=%d s2=%d s3=%d null=%d sink=%d", int(ok1_abi), int(ok1_order),
                  int(ok2), int(ok3), int(null_safe_ok), int(sink_ok));
    host::test::report("vehicle_glass_vb_publish_stubs_abi_null_and_sink",
                       ok1_abi && ok1_order && ok2 && ok3 && null_safe_ok && sink_ok, buf);
}

void test_patches_parse_and_bind(const char* patch_dir_arg, const char* exe_path_arg) {
    vkx_test::skipped("test_vehicle_glass_vb_publish: test_patches_parse_and_bind", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_all_three_stubs_and_null_safety();
    test_patches_parse_and_bind(argc >= 2 ? argv[1] : nullptr, argc >= 3 ? argv[2] : nullptr);
    return host::test::failures() == 0 ? 0 : 1;
}
