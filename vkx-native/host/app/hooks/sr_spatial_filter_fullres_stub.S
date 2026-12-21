// Glue stubs for graphics.sr-spatial-filter-fullres (CStochasticReflections_DenoiseSpatialFilter 0x143597a4a /
// 0x143597c0c) and graphics.sr-fullres-denoiser (gfxSr_PrepareOpaque 0x14358df90). Logic lives in
// sr_spatial_filter_fullres.cpp.
#include "os/asm.h"

.text
.p2align 4
ASM_STUB_BEGIN(sr_spatial_filter_tile_list_stub)
    push %rdx
    push %r9
    sub $0x20, %rsp
    mov %r12, %rcx
    mov %r14, %rdx
    call sr_spatial_filter_select_tile_srv
    add $0x20, %rsp
    pop %r9
    pop %rdx
    mov %edx, %r15d
    shr $2, %r15d
    jmp *sr_spatial_filter_tile_list_resume(%rip)
ASM_STUB_END(sr_spatial_filter_tile_list_stub)

.p2align 4
ASM_STUB_BEGIN(sr_spatial_filter_dispatch_offset_stub)
    push %rdx
    sub $0x28, %rsp
    mov %r14d, %ecx
    call sr_spatial_filter_compute_dispatch_offset
    add $0x28, %rsp
    pop %rdx
    mov %eax, %r14d
    mov %rsi, %rcx
    movb $1, 0x121a4(%rsi)
    mov %eax, %r8d
    jmp *sr_spatial_filter_dispatch_offset_resume(%rip)
ASM_STUB_END(sr_spatial_filter_dispatch_offset_stub)

.p2align 4
ASM_STUB_BEGIN(sr_fullres_denoiser_stub)
    push %r15
    push %r14
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x498, %rsp
    call sr_fullres_denoiser_sync
    jmp *sr_fullres_denoiser_resume(%rip)
ASM_STUB_END(sr_fullres_denoiser_stub)

ASM_NOTE_GNU_STACK
