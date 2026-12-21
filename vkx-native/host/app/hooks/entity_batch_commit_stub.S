// Assembly stubs for post-placement World-1 fwPropInstanceListDef commit hooks.
#include "os/asm.h"
#include "guest_hook.inc"

.text

// 1. memory.entity_batch_update_transform_commit (fwEntityBatch_UpdatePackedInstanceTransform+0x39, returns = "caller").
// Entry (immediately after call Matrix34_PackTranslationInW at 0x144fbbef4):
//   rcx = record_va (*(def + 0x90) + idx * 0x40), rsi = entity*, edi = instance_index.
//   Stack: [rsp+0x28] = saved rdi, [rsp+0x30] = saved rsi, [rsp+0x38] = caller return address.
// Matrix34_PackTranslationInW writes exactly 48 bytes (+0x00..+0x2f) without modifying rcx.
.p2align 4
ASM_STUB_BEGIN(entity_batch_update_transform_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx     // entry rcx = record_va
    mov $0x30, %edx         // 48 bytes (+0x00..+0x2f)
    mov entity_batch_update_transform_site(%rip), %r8
    sub $32, %rsp
    call entity_batch_commit_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov %rsi, %rcx          // replay 0x144fbbef9: mov rcx, rsi
    mov %edi, %edx          // replay 0x144fbbefc: mov edx, edi
    add $0x28, %rsp         // replay 0x144fbbefe: add rsp, 0x28
    pop %rdi                // replay 0x144fbbf02: pop rdi
    pop %rsi                // replay 0x144fbbf03: pop rsi
    jmp *entity_batch_mark_dirty_target(%rip) // replay 0x144fbbf04: jmp fwEntityBatch_MarkInstanceBoundsDirty
ASM_STUB_END(entity_batch_update_transform_stub)

// 2. memory.entity_batch_adjust_z_commit (fwEntityBatch_AdjustParentRecordTranslationZ+0x77, returns = "caller").
// Entry: rcx = record + 0x20, xmm0 = ±1700.0f.
.p2align 4
ASM_STUB_BEGIN(entity_batch_adjust_z_stub)
    vmovd 0xc(%rcx), %xmm1
.Leb_cas_loop:
    vmovd %xmm1, %eax
    vaddss %xmm0, %xmm1, %xmm1
    vmovd %xmm1, %edx
    lock cmpxchgl %edx, 0xc(%rcx)
    vmovd %eax, %xmm1
    jne .Leb_cas_loop
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx     // entry rcx = record + 0x20
    add $0xc, %rcx          // record + 0x2c
    mov $4, %edx
    mov entity_batch_adjust_z_site(%rip), %r8
    sub $32, %rsp
    call entity_batch_commit_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    ret
ASM_STUB_END(entity_batch_adjust_z_stub)

// 3. memory.entity_batch_copy_dist_commit (fwEntityBatch_CopyChildDistanceToParentRecord+0x3e, returns = "caller").
// Entry: rdx = *(def + 0x90), rax = instance_index (zero-extended), ecx = child +0x88 (u16).
.p2align 4
ASM_STUB_BEGIN(entity_batch_copy_dist_stub)
    shl $6, %rax
    vcvtsi2ssl %ecx, %xmm0, %xmm0
    vcvtps2ph $3, %xmm0, %xmm0
    vpextrw $0, %xmm0, 0x3c(%rdx, %rax, 1)
    GUEST_HOOK_ENTER_ALL
    mov -24(%rbp), %rcx     // rdx (data_base)
    add -8(%rbp), %rcx      // + rax (idx * 64)
    add $0x3c, %rcx         // + 0x3c
    mov $2, %edx
    mov entity_batch_copy_dist_site(%rip), %r8
    sub $32, %rsp
    call entity_batch_commit_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    ret
ASM_STUB_END(entity_batch_copy_dist_stub)

ASM_NOTE_GNU_STACK
