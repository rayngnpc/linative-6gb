// Stubs for:
//   1. graphics.range_e_publish_gpu_flag (gfxRangeE_PublishGpuFlag 0x14044b6b0..0x14044b6c6, returns = "caller").
//   2. graphics.gpu_sync_alloc_cell (gfxGpuSync_AllocCell+0x52 0x1415de0c2..0x1415de0dd, returns = "caller").
#include "os/asm.h"
#include "guest_hook.inc"

.text
.p2align 4
ASM_STUB_BEGIN(range_e_publish_gpu_flag_stub)
    mov range_e_publish_gpu_flag_cell_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrange_e_publish_ret
    mov (%rax), %rax
    test %rax, %rax
    jz .Lrange_e_publish_ret
    mov range_e_publish_gpu_flag_gen_ptr(%rip), %rcx
    test %rcx, %rcx
    jz .Lrange_e_publish_ret
    mov (%rcx), %rcx
    mov %rcx, (%rax)
    GUEST_HOOK_ENTER_ALL
    mov -8(%rbp), %rcx      // entry rax (cell_va) -> MS ABI arg1
    mov -16(%rbp), %rdx     // entry rcx (generation) -> MS ABI arg2
    sub $32, %rsp
    call range_e_publish_gpu_flag_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
.Lrange_e_publish_ret:
    ret
ASM_STUB_END(range_e_publish_gpu_flag_stub)

// Entry at gfxGpuSync_AllocCell+0x52 (0x1415de0c2): rsi was pushed at function entry;
// rcx = gfxGpuSync*, r8d = name_hash, r9 = &name_hash_table (0x1475e7090), r11 = cell_idx (0..127).
.p2align 4
ASM_STUB_BEGIN(gpu_sync_alloc_cell_stub)
    mov gpu_sync_alloc_cell_table_ptr(%rip), %rax
    test %rax, %rax
    jz .Lgpu_sync_alloc_ret
    mov (%rax), %rax
    lea (%rax, %r11, 8), %rax
    mov %rax, 0x50(%rcx)
    mov %r8d, (%r9, %r11, 4)
    GUEST_HOOK_ENTER_ALL
    mov -56(%rbp), %rcx     // entry r11 (cell_idx) -> MS ABI arg1
    mov -8(%rbp), %rdx      // entry rax (cell_va)  -> MS ABI arg2
    sub $32, %rsp
    call gpu_sync_alloc_cell_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
.Lgpu_sync_alloc_ret:
    pop %rsi
    ret
ASM_STUB_END(gpu_sync_alloc_cell_stub)
ASM_NOTE_GNU_STACK
