// Assembly trampolines for graphics.bink-register-scope (Bink_RegisterTexturePlanes 0x14442f760..0x14442f773) and
// graphics.bink-create-scope (Bink_CreatePlaneTextures 0x141bc2de0..0x141bc2df3).
// Each replays the exact 19-byte prologue and jumps into +0x13; called via normal MS-ABI `call` from the C++
// entry wrapper so the stock epilogue returns cleanly back to the wrapper to leave the TLS scope.
#include "os/asm.h"

.text

.p2align 4
ASM_STUB_BEGIN(video_events_bink_reg_invoke_stock)
    push %r15
    push %r14
    push %r12
    push %rsi
    push %rdi
    push %rbx
    sub $0x78, %rsp
    vmovaps %xmm6, 0x60(%rsp)
    jmp *video_events_bink_reg_resume(%rip)
ASM_STUB_END(video_events_bink_reg_invoke_stock)

.p2align 4
ASM_STUB_BEGIN(video_events_bink_create_invoke_stock)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x138, %rsp
    jmp *video_events_bink_create_resume(%rip)
ASM_STUB_END(video_events_bink_create_invoke_stock)

.p2align 4
ASM_STUB_BEGIN(video_events_bink_create_deferred_invoke_stock)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0xd8, %rsp
    jmp *video_events_bink_create_deferred_resume(%rip)
ASM_STUB_END(video_events_bink_create_deferred_invoke_stock)

.p2align 4
ASM_STUB_BEGIN(video_events_bink_create_streamed_invoke_stock)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0xd8, %rsp
    jmp *video_events_bink_create_streamed_resume(%rip)
ASM_STUB_END(video_events_bink_create_streamed_invoke_stock)
