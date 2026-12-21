// Saving the guest's state around a host call from inside a guest function (a named code patch's stub), for the
// assembly files that include it (#include "guest_hook.inc"). One of two disciplines:
//
// GUEST_HOOK_ENTER_ALL / GUEST_HOOK_LEAVE_ALL: the flags, the MS x64 volatile registers and the whole enabled
// x87/SSE/AVX/AVX-512 state (XSAVE64, MXCSR included; guest_hook_configure sizes it), since host code may use wider
// vector registers than the MS x64 ABI preserves. For sites where the guest may hold any vector state.
//     After ENTER: rbp = entry rsp - 16; 8(%rbp) the flags, 16(%rbp) the entry rsp's first slot; -8(%rbp) .. -56(%rbp)
//     the entry rax, rcx, rdx, r8, r9, r10, r11; rsp 64-byte aligned. A call needs its 32 bytes of shadow space.
//
// GUEST_HOOK_ENTER_VOLATILE / GUEST_HOOK_LEAVE_VOLATILE: the flags, the MS x64 volatile general registers and
// xmm0-5 (low 128 bits). For hot sites whose function holds no ymm/zmm state (checked with the toolkit for each
// site that uses it), calling an ms_abi host function, which preserves xmm6-15 itself.
//     After ENTER: rbp = entry rsp - 16 as above; 16(%rbp) the entry rsp's first slot; rsp 16-byte aligned with the
//     shadow space in place; every register still holds its entry value.

.macro GUEST_HOOK_ENTER_ALL
    pushfq
    push %rbp
    mov %rsp, %rbp
    push %rax
    push %rcx
    push %rdx
    push %r8
    push %r9
    push %r10
    push %r11
    sub guest_hook_xsave_size(%rip), %rsp
    and $-64, %rsp
    // XRSTOR requires zero reserved header fields. XSAVE writes XSTATE_BV and leaves the rest alone.
    .irp offset,512,520,528,536,544,552,560,568
        movq $0, \offset(%rsp)
    .endr
    mov guest_hook_xsave_mask(%rip), %eax
    xor %edx, %edx
    xsave64 (%rsp)
    cld
.endm

.macro GUEST_HOOK_LEAVE_ALL
    mov guest_hook_xsave_mask(%rip), %eax
    xor %edx, %edx
    xrstor64 (%rsp)
    lea -56(%rbp), %rsp
    pop %r11
    pop %r10
    pop %r9
    pop %r8
    pop %rdx
    pop %rcx
    pop %rax
    pop %rbp
    popfq
.endm

.macro GUEST_HOOK_ENTER_VOLATILE
    pushfq
    push %rbp
    mov %rsp, %rbp
    and $-16, %rsp
    sub $192, %rsp
    movups %xmm0, 32(%rsp)
    movups %xmm1, 48(%rsp)
    movups %xmm2, 64(%rsp)
    movups %xmm3, 80(%rsp)
    movups %xmm4, 96(%rsp)
    movups %xmm5, 112(%rsp)
    mov %rax, 128(%rsp)
    mov %rcx, 136(%rsp)
    mov %rdx, 144(%rsp)
    mov %r8,  152(%rsp)
    mov %r9,  160(%rsp)
    mov %r10, 168(%rsp)
    mov %r11, 176(%rsp)
.endm

.macro GUEST_HOOK_LEAVE_VOLATILE
    movups 32(%rsp), %xmm0
    movups 48(%rsp), %xmm1
    movups 64(%rsp), %xmm2
    movups 80(%rsp), %xmm3
    movups 96(%rsp), %xmm4
    movups 112(%rsp), %xmm5
    mov 128(%rsp), %rax
    mov 136(%rsp), %rcx
    mov 144(%rsp), %rdx
    mov 152(%rsp), %r8
    mov 160(%rsp), %r9
    mov 168(%rsp), %r10
    mov 176(%rsp), %r11
    mov %rbp, %rsp
    pop %rbp
    popfq
.endm
