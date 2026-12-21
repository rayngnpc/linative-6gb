// Blocking GPU-fence wait stubs for sysIpc_WaitValueMwaitx (0x144fb0ad0):
//  1) host_fence_wait_spin_stub (0x144fb0c22..0x144fb0c30):
//     Replaces `call sysIpc_Yield` (Sleep(0)) with a bounded futex wait woken by completion, then replays stock
//     `mov rcx, r15; call grcGpuHangWatchdog_Poll; jmp loop_head`.
//     At entry: rdi = FenceWord*, rsi = 56-bit target, r14 = cb_ctx, r12 = cb_fn,
//               rbp = grcGpuSubmit_FenceValueReached (0x14010a330), r15 = &watchdog;
//               rsp is 16-byte aligned with 32 bytes of shadow space in sysIpc_WaitValueMwaitx's frame.
//  2) host_fence_wait_sleep1_stub (0x144fb0d81..0x144fb0d92):
//     Replays stock `mov rcx, rbx; call grcGpuHangWatchdog_Poll`, replaces `mov ecx, 1; call j_Sleep` with the same
//     bounded futex wait, then resumes at 0x144fb0d93.
//     At entry: rdi = FenceWord*, rsi = 56-bit target, r14 = cb_ctx, r12 = cb_fn, rbx = &watchdog.
//
// Both stubs preserve ALL guest state (GPRs, flags, AVX/AVX-512/MXCSR) around the host call via GUEST_HOOK_ENTER_ALL.

#include "os/asm.h"
#include "guest_hook.inc"

    .text

    .p2align 4
ASM_STUB_BEGIN(host_fence_wait_spin_stub)
    GUEST_HOOK_ENTER_ALL
    // After ENTER_ALL: rsp is 64-byte aligned, original rbp is saved at 0(%rbp).
    // MS x64 ABI: rcx=word, rdx=target, r8=cb_ctx, r9=cb_fn; [rsp+32]=default_cb, [rsp+40]=from_spin.
    sub $48, %rsp
    mov %rdi, %rcx
    mov %rsi, %rdx
    mov %r14, %r8
    mov %r12, %r9
    mov 0(%rbp), %rax
    mov %rax, 32(%rsp)
    movl $1, 40(%rsp)
    call host_player_blocking_fence_wait_dispatch
    add $48, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov %r15, %rcx
    call *host_fence_wait_spin_watchdog(%rip)
    jmp *host_fence_wait_spin_loop_head(%rip)
ASM_STUB_END(host_fence_wait_spin_stub)

    .p2align 4
ASM_STUB_BEGIN(host_fence_wait_sleep1_stub)
    mov %rbx, %rcx
    call *host_fence_wait_sleep1_watchdog(%rip)
    GUEST_HOOK_ENTER_ALL
    sub $48, %rsp
    mov %rdi, %rcx
    mov %rsi, %rdx
    mov %r14, %r8
    mov %r12, %r9
    mov host_fence_wait_default_predicate(%rip), %rax
    mov %rax, 32(%rsp)
    movl $0, 40(%rsp)
    call host_player_blocking_fence_wait_dispatch
    add $48, %rsp
    GUEST_HOOK_LEAVE_ALL
    jmp *host_fence_wait_sleep1_resume(%rip)
ASM_STUB_END(host_fence_wait_sleep1_stub)

ASM_NOTE_GNU_STACK
