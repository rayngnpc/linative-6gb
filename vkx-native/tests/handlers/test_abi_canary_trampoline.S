// Assembly canary trampoline for MS-x64 guest-ABI verification of every stub in game_events_stubs.S.
//
// AbiState layout (offsets in bytes, checked by static_assert in test_abi_canary.cpp):
//   0..120:   rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp, r8..r15
//   128:      rflags
//   136:      entry_rsp
//   144:      ret_pc
//   152..160: extra0, extra1
//   168:      entry_mxcsr (u32), 172: entry_x87_cw (u16)
//   176:      mxcsr (u32),       180: x87_cw (u16)
//   192..447: xmm[0..15] (16 * 16 bytes)
//   448..639: ymm_vol[0..5] (6 * 32 bytes, used by AVX2 stub runner)

#include "os/asm.h"

    .bss
    .p2align 3
g_abi_target:
    .quad 0
g_abi_out:
    .quad 0
g_abi_saved_rsp:
    .quad 0
g_abi_aux0:
    .quad 0
g_abi_aux1:
    .quad 0
g_abi_aux2:
    .quad 0

    .text

// Save SysV callee-saved GPRs, establish a 16-byte-aligned 0x88-byte guest frame (shadow + scratch slots),
// record out->entry_rsp and optional out->ret_pc, load XMM0..15, RFLAGS (0x8d5), and all GPRs from *rdi (`in`).
// SysV entry: rdi = const AbiState* in, rsi = AbiState* out, rdx = void* target.
.macro ABI_HOST_ENTER ret_label=
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    sub $0x88, %rsp
    mov %rsi, g_abi_out(%rip)
    mov %rdx, g_abi_target(%rip)
    mov %rsp, g_abi_saved_rsp(%rip)
    mov %rsp, 136(%rsi)
    // Save caller's callee-preserved FP control state (MXCSR, x87 CW) and clear DF for MS-x64 entry.
    stmxcsr 168(%rsi)
    fnstcw 172(%rsi)
.ifnb \ret_label
    lea \ret_label(%rip), %rax
    mov %rax, 144(%rsi)
.endif
    // Pre-populate 0x20(%rsp) with low byte of in->extra0 (used by subpage_alloc_op_stub).
    mov 152(%rdi), %rax
    mov %al, 0x20(%rsp)
    // Load all 16 XMM sentinels (full 128-bit lanes).
    movups 192(%rdi), %xmm0
    movups 208(%rdi), %xmm1
    movups 224(%rdi), %xmm2
    movups 240(%rdi), %xmm3
    movups 256(%rdi), %xmm4
    movups 272(%rdi), %xmm5
    movups 288(%rdi), %xmm6
    movups 304(%rdi), %xmm7
    movups 320(%rdi), %xmm8
    movups 336(%rdi), %xmm9
    movups 352(%rdi), %xmm10
    movups 368(%rdi), %xmm11
    movups 384(%rdi), %xmm12
    movups 400(%rdi), %xmm13
    movups 416(%rdi), %xmm14
    movups 432(%rdi), %xmm15
    // Load RFLAGS arithmetic flags (CF, PF, AF, ZF, SF, OF = 0x8d5) and enforce DF = 0.
    mov 128(%rdi), %rax
    and $0x8d5, %rax
    pushfq
    pop %rcx
    and $-0x8d6, %rcx
    or %rax, %rcx
    push %rcx
    popfq
    cld
    // Load all GPRs from *in (rdi last).
    mov 0(%rdi),   %rax
    mov 8(%rdi),   %rbx
    mov 16(%rdi),  %rcx
    mov 24(%rdi),  %rdx
    mov 32(%rdi),  %rsi
    mov 48(%rdi),  %rbp
    mov 64(%rdi),  %r8
    mov 72(%rdi),  %r9
    mov 80(%rdi),  %r10
    mov 88(%rdi),  %r11
    mov 96(%rdi),  %r12
    mov 104(%rdi), %r13
    mov 112(%rdi), %r14
    mov 120(%rdi), %r15
    mov 40(%rdi),  %rdi
.endm

// Capture all GPRs, RFLAGS, RSP, MXCSR, x87 CW, and XMM0..15 into *g_abi_out, restore host control state/frame and return to C++.
.macro ABI_HOST_CAPTURE_AND_LEAVE
    pushfq
    push %rax
    mov g_abi_out(%rip), %rax
    stmxcsr 176(%rax)
    fnstcw 180(%rax)
    // Always restore clean host DF/MXCSR/x87 CW so tamper self-tests or failing stubs cannot poison the test process.
    cld
    ldmxcsr 168(%rax)
    fldcw 172(%rax)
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
    movups %xmm0,  192(%rax)
    movups %xmm1,  208(%rax)
    movups %xmm2,  224(%rax)
    movups %xmm3,  240(%rax)
    movups %xmm4,  256(%rax)
    movups %xmm5,  272(%rax)
    movups %xmm6,  288(%rax)
    movups %xmm7,  304(%rax)
    movups %xmm8,  320(%rax)
    movups %xmm9,  336(%rax)
    movups %xmm10, 352(%rax)
    movups %xmm11, 368(%rax)
    movups %xmm12, 384(%rax)
    movups %xmm13, 400(%rax)
    movups %xmm14, 416(%rax)
    movups %xmm15, 432(%rax)
    pop %rcx
    mov %rcx, 0(%rax)
    pop %rcx
    mov %rcx, 128(%rax)
    mov %rsp, 56(%rax)
    mov g_abi_saved_rsp(%rip), %rsp
    add $0x88, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.endm

// ---- Active adversarial SysV XMM clobber helper ----
// Overwrites ALL 16 XMM registers (xmm0..15, caller-saved under Linux SysV ABI) with distinct poison patterns.
// Invoked inside SysV GameEventSink callbacks so any missing ms_abi attribute or broken XMM6..15 preservation
// in game_events.cpp / game_events_stubs.S fails loudly.
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_clobber_sysv_xmm)
    movabs $0xbadc0de0badc0de0, %rax
    movq %rax, %xmm0
    punpcklqdq %xmm0, %xmm0
    movabs $0xbadc0de1badc0de1, %rax
    movq %rax, %xmm1
    punpcklqdq %xmm1, %xmm1
    movabs $0xbadc0de2badc0de2, %rax
    movq %rax, %xmm2
    punpcklqdq %xmm2, %xmm2
    movabs $0xbadc0de3badc0de3, %rax
    movq %rax, %xmm3
    punpcklqdq %xmm3, %xmm3
    movabs $0xbadc0de4badc0de4, %rax
    movq %rax, %xmm4
    punpcklqdq %xmm4, %xmm4
    movabs $0xbadc0de5badc0de5, %rax
    movq %rax, %xmm5
    punpcklqdq %xmm5, %xmm5
    movabs $0xbadc0de6badc0de6, %rax
    movq %rax, %xmm6
    punpcklqdq %xmm6, %xmm6
    movabs $0xbadc0de7badc0de7, %rax
    movq %rax, %xmm7
    punpcklqdq %xmm7, %xmm7
    movabs $0xbadc0de8badc0de8, %rax
    movq %rax, %xmm8
    punpcklqdq %xmm8, %xmm8
    movabs $0xbadc0de9badc0de9, %rax
    movq %rax, %xmm9
    punpcklqdq %xmm9, %xmm9
    movabs $0xbadc0deabadc0dea, %rax
    movq %rax, %xmm10
    punpcklqdq %xmm10, %xmm10
    movabs $0xbadc0debbadc0deb, %rax
    movq %rax, %xmm11
    punpcklqdq %xmm11, %xmm11
    movabs $0xbadc0decbadc0dec, %rax
    movq %rax, %xmm12
    punpcklqdq %xmm12, %xmm12
    movabs $0xbadc0dedbadc0ded, %rax
    movq %rax, %xmm13
    punpcklqdq %xmm13, %xmm13
    movabs $0xbadc0deebadc0dee, %rax
    movq %rax, %xmm14
    punpcklqdq %xmm14, %xmm14
    movabs $0xbadc0defbadc0def, %rax
    movq %rax, %xmm15
    punpcklqdq %xmm15, %xmm15
    ret
ASM_FUNC_END(abi_canary_clobber_sysv_xmm)

// ---- Runner 1: MS-x64 `call` entry (rsp % 16 == 8 at target entry) ----
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_call)
    ABI_HOST_ENTER .Lrun_call_ret
    call *g_abi_target(%rip)
.Lrun_call_ret:
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_run_call)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_ret)
    ret
ASM_FUNC_END(abi_canary_resume_ret)

// Resume target for host_ge_pool_free_stub: records the replayed prologue RSP into out->extra0,
// then undoes (sub $0x20, %rsp; push %rbx; push %rdi; push %rsi) and returns to caller.
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_pool_free)
    pushfq
    push %r11
    mov g_abi_out(%rip), %r11
    lea 16(%rsp), %r10
    mov %r10, 152(%r11)
    pop %r11
    popfq
    lea 0x20(%rsp), %rsp
    pop %rbx
    pop %rdi
    pop %rsi
    ret
ASM_FUNC_END(abi_canary_resume_pool_free)

// ---- Runner 2: Mid-function `jmp` entry with rsp % 16 == 0 ----
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_jmp_aligned)
    ABI_HOST_ENTER
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_jmp_aligned)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_jmp)
    pushfq
    push %rax
    push %r11
    mov g_abi_out(%rip), %r11
    // Read saved byte at caller's 0x20(%rsp), now at 0x20+24 = 0x38(%rsp).
    movzbl 0x38(%rsp), %eax
    mov %rax, 152(%r11)
    pop %r11
    pop %rax
    popfq
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_jmp)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_jmp_tag0)
    pushfq
    push %r11
    mov g_abi_out(%rip), %r11
    movq $0, 160(%r11)
    pop %r11
    popfq
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_jmp_tag0)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_jmp_tag1)
    pushfq
    push %r11
    mov g_abi_out(%rip), %r11
    movq $1, 160(%r11)
    pop %r11
    popfq
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_jmp_tag1)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_jmp_tag2)
    pushfq
    push %r11
    mov g_abi_out(%rip), %r11
    movq $2, 160(%r11)
    pop %r11
    popfq
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_jmp_tag2)

// ---- Runner 3: Mid-function `jmp` entry with rsp % 16 == 8 (stream.mip_residency) ----
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_jmp_misaligned8)
    ABI_HOST_ENTER
    sub $8, %rsp
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_jmp_misaligned8)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_jmp_misaligned8)
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_jmp_misaligned8)

// ---- Runner 4: Mid-function `memArena_FreeSubpage` frame (5 pushes + sub $0x20 = 0x48 below ret PC) ----
// Captures LIVE mid-function registers directly at resume (before epilogue pops) so any live register
// clobber is never masked by stack restoration.
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_release_subpages)
    ABI_HOST_ENTER .Lrel_ret_pc
    call .Lrel_inner
.Lrel_ret_pc:
    // Unreachable: abi_canary_resume_release_subpages leaves directly after capturing live state.
    ud2
.Lrel_inner:
    push %r15
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x20, %rsp
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_release_subpages)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_release_subpages)
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_release_subpages)

// ---- Runner 5: AVX2 mid-function `jmp` entry (loads/captures full 256-bit YMM0..5 + 128-bit XMM6..15) ----
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_avx2_jmp)
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    sub $0x88, %rsp
    mov %rsi, g_abi_out(%rip)
    mov %rdx, g_abi_target(%rip)
    mov %rsp, g_abi_saved_rsp(%rip)
    mov %rsp, 136(%rsi)
    stmxcsr 168(%rsi)
    fnstcw 172(%rsi)
    // Load full 256-bit YMM0..5 from in->ymm_vol[0..5] (offset 448) and 128-bit XMM6..15 (offset 288).
    vmovdqu 448(%rdi), %ymm0
    vmovdqu 480(%rdi), %ymm1
    vmovdqu 512(%rdi), %ymm2
    vmovdqu 544(%rdi), %ymm3
    vmovdqu 576(%rdi), %ymm4
    vmovdqu 608(%rdi), %ymm5
    vmovdqu 288(%rdi), %xmm6
    vmovdqu 304(%rdi), %xmm7
    vmovdqu 320(%rdi), %xmm8
    vmovdqu 336(%rdi), %xmm9
    vmovdqu 352(%rdi), %xmm10
    vmovdqu 368(%rdi), %xmm11
    vmovdqu 384(%rdi), %xmm12
    vmovdqu 400(%rdi), %xmm13
    vmovdqu 416(%rdi), %xmm14
    vmovdqu 432(%rdi), %xmm15
    mov 128(%rdi), %rax
    and $0x8d5, %rax
    pushfq
    pop %rcx
    and $-0x8d6, %rcx
    or %rax, %rcx
    push %rcx
    popfq
    cld
    mov 0(%rdi),   %rax
    mov 8(%rdi),   %rbx
    mov 16(%rdi),  %rcx
    mov 24(%rdi),  %rdx
    mov 32(%rdi),  %rsi
    mov 48(%rdi),  %rbp
    mov 64(%rdi),  %r8
    mov 72(%rdi),  %r9
    mov 80(%rdi),  %r10
    mov 88(%rdi),  %r11
    mov 96(%rdi),  %r12
    mov 104(%rdi), %r13
    mov 112(%rdi), %r14
    mov 120(%rdi), %r15
    mov 40(%rdi),  %rdi
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_avx2_jmp)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_resume_avx2_jmp)
    pushfq
    push %rax
    mov g_abi_out(%rip), %rax
    vmovdqu %ymm0, 448(%rax)
    vmovdqu %ymm1, 480(%rax)
    vmovdqu %ymm2, 512(%rax)
    vmovdqu %ymm3, 544(%rax)
    vmovdqu %ymm4, 576(%rax)
    vmovdqu %ymm5, 608(%rax)
    vzeroupper
    pop %rax
    popfq
    ABI_HOST_CAPTURE_AND_LEAVE
ASM_FUNC_END(abi_canary_resume_avx2_jmp)

// ---- Runner 6: 8-pop epilogue stubs (range_e_layout, sub390_boot_publish, cpu_map_track) ----
// SysV args: rdi=in, rsi=out, rdx=target, rcx=frame_sub, r8=inner_rsi, r9=inner_rax.
// Clobbers all 8 callee-saved GPRs inside the callee before jumping to the epilogue stub so any
// wrong pop order or missing restore is immediately caught by the caller's canary check.
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_epilogue_8pop)
    mov %rcx, g_abi_aux0(%rip)
    mov %r8,  g_abi_aux1(%rip)
    mov %r9,  g_abi_aux2(%rip)
    ABI_HOST_ENTER .Lep8_ret_pc
    call .Lep8_inner
.Lep8_ret_pc:
    ABI_HOST_CAPTURE_AND_LEAVE
.Lep8_inner:
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub g_abi_aux0(%rip), %rsp
    movabs $0xbaad0001baad0001, %rbx
    movabs $0xbaad0002baad0002, %rbp
    movabs $0xbaad0003baad0003, %rdi
    movabs $0xbaad0004baad0004, %r12
    movabs $0xbaad0005baad0005, %r13
    movabs $0xbaad0006baad0006, %r14
    movabs $0xbaad0007baad0007, %r15
    mov g_abi_aux1(%rip), %rsi
    mov g_abi_aux2(%rip), %rax
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_epilogue_8pop)

// ---- Runner 8: 2-pop epilogue + ret stubs (sw_decode_multi, sw_decode_single) ----
// SysV args: rdi=in, rsi=out, rdx=target, rcx=inner_rsi, r8=inner_rax.
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_run_epilogue_2pop)
    mov %rcx, g_abi_aux0(%rip)
    mov %r8,  g_abi_aux1(%rip)
    ABI_HOST_ENTER .Lep2_ret_pc
    call .Lep2_inner
.Lep2_ret_pc:
    ABI_HOST_CAPTURE_AND_LEAVE
.Lep2_inner:
    push %rsi
    push %rdi
    sub $0x28, %rsp
    movabs $0xbaad0009baad0009, %rdi
    mov g_abi_aux0(%rip), %rsi
    mov g_abi_aux1(%rip), %rax
    jmp *g_abi_target(%rip)
ASM_FUNC_END(abi_canary_run_epilogue_2pop)

// ---- Exact entry-RSP alignment wrappers for MS-x64 mock callees ----
// Records `(rsp & 15)` right at callee entry (MUST be 8 after a 16-byte-aligned `call`) into
// `g_abi_callee_entry_rsp_mod16` before tail-jumping to the C++ ms_abi mock. Immune to compiler frame choices.
    .bss
    .p2align 3
    .globl g_abi_callee_entry_rsp_mod16
g_abi_callee_entry_rsp_mod16:
    .quad 0

    .text
.macro ABI_CHECK_ENTRY_RSP name, target
    .p2align 4
ASM_FUNC_BEGIN(\name)
    mov %rsp, %r11
    and $15, %r11
    mov %r11, g_abi_callee_entry_rsp_mod16(%rip)
    jmp \target
ASM_FUNC_END(\name)
.endm

ABI_CHECK_ENTRY_RSP abi_wrap_mock_release_helper, mock_release_helper
ABI_CHECK_ENTRY_RSP abi_wrap_mock_memcpy, mock_memcpy
ABI_CHECK_ENTRY_RSP abi_wrap_mock_pool3_helper, mock_pool3_helper
ABI_CHECK_ENTRY_RSP abi_wrap_mock_sw_decode_callee, mock_sw_decode_callee

// ---- Deliberate tamper targets for DF / MXCSR / x87 CW positive self-tests ----
    .p2align 4
ASM_FUNC_BEGIN(abi_canary_tamper_df)
    std
    ret
ASM_FUNC_END(abi_canary_tamper_df)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_tamper_mxcsr_ctrl)
    sub $8, %rsp
    stmxcsr (%rsp)
    xorl $0x2000, (%rsp) // toggle rounding mode bit 13 (inside 0xFFC0 control mask)
    ldmxcsr (%rsp)
    add $8, %rsp
    ret
ASM_FUNC_END(abi_canary_tamper_mxcsr_ctrl)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_tamper_mxcsr_sticky)
    sub $8, %rsp
    stmxcsr (%rsp)
    orl $0x20, (%rsp) // set sticky PE status flag bit 5 (outside 0xFFC0 control mask)
    ldmxcsr (%rsp)
    add $8, %rsp
    ret
ASM_FUNC_END(abi_canary_tamper_mxcsr_sticky)

    .p2align 4
ASM_FUNC_BEGIN(abi_canary_tamper_x87_cw)
    sub $8, %rsp
    fnstcw (%rsp)
    xorw $0x0400, (%rsp) // toggle x87 rounding control bit 10
    fldcw (%rsp)
    add $8, %rsp
    ret
ASM_FUNC_END(abi_canary_tamper_x87_cw)

    ASM_NOTE_GNU_STACK
