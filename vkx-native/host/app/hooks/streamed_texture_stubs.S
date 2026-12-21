// Assembly stubs and MS-ABI prologue replay trampolines for the 10 `stream.tex_*` observation patches
// (streamed_texture_hooks.h): 2 mid-function stubs (`stream.tex_create`, `stream.tex_commit_cap`) and
// 8 `returns = "caller"` prologue replay trampolines. Neither mid-function site holds live YMM/ZMM state,
// so GUEST_HOOK_ENTER_VOLATILE / _LEAVE_VOLATILE preserves all live guest state (flags, volatile GPRs,
// XMM0-5; MS-ABI host callees preserve callee-saved GPRs and XMM6-15).
#include "os/asm.h"
#include "guest_hook.inc"

    .text

    // 1. stream.tex_create (texStreamHandle_AddMipSlotRefs, 0x1400e9c65..0x1400e9c74, 15 B).
    // Entry: rax = new grcTexture*, rbx = handle, r12 = slot_idx << 4, r14 = &record.desc (&record + 8),
    //        r15 = g_texStreamMipSlots base.
    .p2align 4
ASM_STUB_BEGIN(host_tex_create_stub)
    GUEST_HOOK_ENTER_VOLATILE
    mov %rax, %rcx
    mov %rbx, %rdx
    mov %r12d, %r8d
    shr $4, %r8d
    lea -8(%r14), %r9
    call host_tex_on_create
    GUEST_HOOK_LEAVE_VOLATILE
    xor %edx, %edx
    mov %rax, (%r15, %r12, 1)
    mov %dl, 0xe(%r15, %r12, 1)
    movzwl 6(%rbx), %eax
    jmp *host_tex_create_resume(%rip)
    ASM_STUB_END(host_tex_create_stub)

    // 2. stream.tex_commit_cap (texStreamBatch_Commit, 0x1443c5238..0x1443c5247, 15 B).
    // Entry: rcx = &g_texStreamMipSlots[slot], dl = new mip_rank_cap, rdi = handle.
    .p2align 4
ASM_STUB_BEGIN(host_tex_commit_cap_stub)
    GUEST_HOOK_ENTER_VOLATILE
    movzbl %dl, %r8d
    mov (%rcx), %rcx
    movzwl 6(%rdi), %edx
    call host_tex_on_commit_cap
    GUEST_HOOK_LEAVE_VOLATILE
    mov %dl, 0xe(%rcx)
    mov (%rdi), %ecx
    and $0xfff, %ecx
    imul $0x38, %rcx, %r8
    jmp *host_tex_commit_cap_resume(%rip)
    ASM_STUB_END(host_tex_commit_cap_stub)

    // 3. stream.tex_update_residency replay trampoline (grcTextureStreamer_UpdateResidency, 0x140122ce0..0x140122cf3, 19 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_update_residency)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0xc8, %rsp
    jmp *host_tex_update_residency_resume(%rip)
    ASM_STUB_END(host_orig_tex_update_residency)

    // 4. stream.tex_read_into replay trampoline (fiDeviceDirectStorage_ReadInto, 0x1401941b0..0x1401941c5, 21 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_read_into)
    push %r15
    push %r14
    push %r12
    push %rsi
    push %rdi
    push %rbx
    sub $0x38, %rsp
    mov 0x90(%rsp), %rsi
    jmp *host_tex_read_into_resume(%rip)
    ASM_STUB_END(host_orig_tex_read_into)

    // 5. stream.tex_request replay trampoline (texStreamManager_EnqueueMipReads, 0x1443c4850..0x1443c4860, 16 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_request)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x58, %rsp
    jmp *host_tex_request_resume(%rip)
    ASM_STUB_END(host_orig_tex_request)

    // 6. stream.tex_publish replay trampoline (sub_144ecc510, 0x144ecc510..0x144ecc521, 17 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_publish)
    push %r14
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0xd0, %rsp
    mov 8(%rcx), %rdi
    jmp *host_tex_publish_resume(%rip)
    ASM_STUB_END(host_orig_tex_publish)

    // 7. stream.tex_evict replay trampoline (grcTextureStreamer_EvictMips, 0x1443c4d90..0x1443c4da0, 16 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_evict)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x28, %rsp
    jmp *host_tex_evict_resume(%rip)
    ASM_STUB_END(host_orig_tex_evict)

    // 8. stream.tex_retire replay trampoline (grcTextureStreamer_RetirePreviousBacking, 0x140121c70..0x140121c7f, 15 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_retire)
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x28, %rsp
    mov (%rdx), %rax
    mov %eax, %r9d
    jmp *host_tex_retire_resume(%rip)
    ASM_STUB_END(host_orig_tex_retire)

    // 9. stream.tex_detach replay trampoline (grcTextureStreamer_DetachSlotTexture, 0x14516b5d0..0x14516b5de, 14 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_detach)
    push %r15
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x30, %rsp
    mov (%rdx), %rsi
    jmp *host_tex_detach_resume(%rip)
    ASM_STUB_END(host_orig_tex_detach)

    // 10. stream.tex_load_pool replay trampoline (texStreamManager_LoadPool, 0x143bdd340..0x143bdd353, 19 B).
    .p2align 4
ASM_STUB_BEGIN(host_orig_tex_load_pool)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x288, %rsp
    jmp *host_tex_load_pool_resume(%rip)
    ASM_STUB_END(host_orig_tex_load_pool)

ASM_NOTE_GNU_STACK
