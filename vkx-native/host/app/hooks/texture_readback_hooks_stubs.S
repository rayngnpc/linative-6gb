// Assembly stubs for RAGE raw-backing `gfxTextureReadback` GPU->cached-host readback handoff
// (texture_readback_hooks.h).
#include "os/asm.h"
#include "guest_hook.inc"

.text

// graphics.texture-readback-copy (gfxTextureReadback_Copy 0x140979650..0x14097965e).
// Entry: rcx = gfxContext*, rdx = gfxTextureReadback*.
// When rb->cpu_buffer (+0x50) is non-null, replays the 4 prologue instructions and jumps to the intact stock
// slot-62 branch at +0x16. When null (raw-backing branch), tail-calls texture_readback_on_raw_copy(ctx, rb).
.p2align 4
ASM_STUB_BEGIN(texture_readback_copy_stub)
    test %rdx, %rdx
    jz .Ltr_copy_ret
    cmpq $0, 0x50(%rdx)
    jne .Ltr_copy_stock
    jmp texture_readback_on_raw_copy
.Ltr_copy_ret:
    ret
.Ltr_copy_stock:
    push %rsi
    push %rdi
    push %rbx
    sub $0x30, %rsp
    jmp *texture_readback_copy_stock_resume(%rip)
ASM_STUB_END(texture_readback_copy_stub)

// graphics.texture-readback-detile (gfxTextureReadback_DetileInto 0x140979d80..0x140979d8e).
// Entry: rcx = gfxTextureReadback*, rdx = output, r8 = capacity.
.p2align 4
ASM_STUB_BEGIN(texture_readback_detile_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx
    sub $32, %rsp
    call texture_readback_on_wait_ready
    add $32, %rsp
    test %eax, %eax
    jz .Ltr_detile_fail
    GUEST_HOOK_LEAVE_ALL
    push %rsi
    push %rdi
    push %rbx
    sub $0x20, %rsp
    mov %rcx, %rsi
    mov 0x38(%rcx), %rcx
    jmp *texture_readback_detile_resume(%rip)
.Ltr_detile_fail:
    GUEST_HOOK_LEAVE_ALL
    xor %eax, %eax
    ret
ASM_STUB_END(texture_readback_detile_stub)

// graphics.texture-readback-jpeg (sub_14249c220 0x14249c220..0x14249c233).
// Entry: rcx = gfxTextureReadback* (grcImage*), rdx = fiStream*, r8 = pixel_reader.
.p2align 4
ASM_STUB_BEGIN(texture_readback_jpeg_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx
    sub $32, %rsp
    call texture_readback_on_wait_ready
    add $32, %rsp
    test %eax, %eax
    jz .Ltr_jpeg_fail
    GUEST_HOOK_LEAVE_ALL
    push %rbp
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbx
    sub $0x448, %rsp
    jmp *texture_readback_jpeg_resume(%rip)
.Ltr_jpeg_fail:
    GUEST_HOOK_LEAVE_ALL
    xor %eax, %eax
    ret
ASM_STUB_END(texture_readback_jpeg_stub)

// graphics.texture-readback-png (grcImage_WritePng 0x14249ab60..0x14249ab73).
// Entry: rcx = gfxTextureReadback* (grcImage*), rdx = fiStream*, r8 = pixel_reader.
.p2align 4
ASM_STUB_BEGIN(texture_readback_png_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx
    sub $32, %rsp
    call texture_readback_on_wait_ready
    add $32, %rsp
    test %eax, %eax
    jz .Ltr_png_fail
    GUEST_HOOK_LEAVE_ALL
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x288, %rsp
    jmp *texture_readback_png_resume(%rip)
.Ltr_png_fail:
    GUEST_HOOK_LEAVE_ALL
    xor %eax, %eax
    ret
ASM_STUB_END(texture_readback_png_stub)

// graphics.texture-readback-destroy (~gfxTextureReadback sub_1418ef6d0 0x1418ef6d0..0x1418ef6df).
// Entry: rcx = gfxTextureReadback*.
.p2align 4
ASM_STUB_BEGIN(texture_readback_destroy_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx
    sub $32, %rsp
    call texture_readback_on_destroy
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    push %rsi
    sub $0x20, %rsp
    mov texture_readback_destroy_vtable(%rip), %rax
    mov %rcx, %rsi
    jmp *texture_readback_destroy_resume(%rip)
ASM_STUB_END(texture_readback_destroy_stub)
