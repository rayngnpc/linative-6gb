// Observe-only stubs for RAGE's RT-pool lifecycle and active render-pass ID (rt_pool_hooks.h).
// Every stub saves full guest state (GPRs, flags, XSAVE vector state) around its host callback and replays the
// exact covered instructions.
#include "os/asm.h"
#include "guest_hook.inc"

.text

// graphics.rt-pool-register-texture (grcRtPool_RegisterTexture epilogue 0x141df023a, returns = "caller").
// Entry: rbx = grcTexture* (or 0 on invalid desc), rsp = function frame (+0x98 before 8 saved GPRs).
.p2align 4
ASM_STUB_BEGIN(rt_pool_register_texture_stub)
    GUEST_HOOK_ENTER_ALL
    mov %rbx, %rcx
    sub $32, %rsp
    call rt_pool_on_register_texture
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov %rbx, %rax
    add $0x98, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    ret
ASM_STUB_END(rt_pool_register_texture_stub)

// graphics.rt-pool-register-buffer (grcRtPool_RegisterBuffer epilogue 0x142496f60, returns = "caller").
// Entry: rdi = grcBuffer*, rsp = function frame (+0x48 before 8 saved GPRs).
.p2align 4
ASM_STUB_BEGIN(rt_pool_register_buffer_stub)
    GUEST_HOOK_ENTER_ALL
    mov %rdi, %rcx
    sub $32, %rsp
    call rt_pool_on_register_buffer
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov %rdi, %rax
    add $0x48, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    ret
ASM_STUB_END(rt_pool_register_buffer_stub)

// graphics.rt-pool-commit-group (gfxRtPools_CommitAllGroups 0x1424738f6..0x142473906).
// Entry: esi = pool_index, r12 = records, r14 = record_count; rsp already has 0x20 shadow space and is 16B aligned.
.p2align 4
ASM_STUB_BEGIN(rt_pool_commit_group_stub)
    GUEST_HOOK_ENTER_ALL
    mov %esi, %ecx
    mov %r12, %rdx
    mov %r14, %r8
    sub $32, %rsp
    call rt_pool_on_commit_begin
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov %esi, %ecx
    mov %r12, %rdx
    mov %r14, %r8
    call *rt_pool_commit_group_fn(%rip)
    GUEST_HOOK_ENTER_ALL
    mov %esi, %ecx
    mov %r12, %rdx
    mov %r14, %r8
    mov -8(%rbp), %r9                // entry rax (GUEST_HOOK_ENTER_ALL clobbers eax/edx for xsave64)
    sub $32, %rsp
    call rt_pool_on_commit_end
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    add $0x20, %rsp
    jmp *rt_pool_commit_group_resume(%rip)
ASM_STUB_END(rt_pool_commit_group_stub)

// graphics.rt-pool-create-resource (grcRtPool_CommitGroup 0x1424740c2..0x1424740d8).
// Entry: [rax] = grc_obj, r9 = guest_va, [rbp-0x80] = init; rsp is 16B aligned.
// Replays: mov rcx, [rax]; sub rsp, 0x20; lea rdx, [rbp-0x80]; mov r13, r9; call 0x14131a270; add rsp, 0x20.
.p2align 4
ASM_STUB_BEGIN(rt_pool_create_resource_stub)
    mov (%rax), %rcx
    lea -0x80(%rbp), %rdx
    mov %r9, %r13
    sub $0x30, %rsp                  // 0x20 shadow space + 0x10 scratch (keeps 16B alignment)
    mov %rcx, 0x20(%rsp)             // save guest_obj across the stock call
    GUEST_HOOK_ENTER_ALL
    mov %r13, %rdx                   // (rcx = guest_obj, rdx = expected_va)
    sub $32, %rsp
    call rt_pool_on_create_begin
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    call *rt_pool_create_resource_fn(%rip)
    GUEST_HOOK_ENTER_ALL
    mov 0x30(%rbp), %rcx             // entry rsp + 0x20 = 16(%rbp) + 0x20 = 0x30(%rbp) -> saved guest_obj
    sub $32, %rsp
    call rt_pool_on_create_end
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    add $0x30, %rsp
    jmp *rt_pool_create_resource_resume(%rip)
ASM_STUB_END(rt_pool_create_resource_stub)

// graphics.rt-pool-set-alias-list (grcResource_SetRtPoolAliases entry 0x14146f230..0x14146f240).
// Entry: rcx = grc_obj, edx = alias_count, r8 = aliases.
.p2align 4
ASM_STUB_BEGIN(rt_pool_set_alias_list_stub)
    GUEST_HOOK_ENTER_ALL
    mov -16(%rbp), %rcx              // entry rcx (grc_obj)
    mov -24(%rbp), %rdx              // entry rdx (alias_count; xsave64 clobbers edx)
    mov -32(%rbp), %r8               // entry r8  (aliases)
    sub $32, %rsp
    call rt_pool_on_set_alias_list
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    push %r15
    push %r14
    push %r12
    push %rsi
    push %rdi
    push %rbx
    sub $0x28, %rsp
    mov 0x30(%rcx), %r12
    jmp *rt_pool_set_alias_list_resume(%rip)
ASM_STUB_END(rt_pool_set_alias_list_stub)

// graphics.rt-pool-decommit (gfxRtPools_DecommitAll entry 0x142473690..0x1424736a0).
.p2align 4
ASM_STUB_BEGIN(rt_pool_decommit_stub)
    GUEST_HOOK_ENTER_ALL
    sub $32, %rsp
    call rt_pool_on_decommit_all
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x28, %rsp
    mov rt_pool_decommit_count_ptr(%rip), %rax
    cmpq $0, (%rax)
    jmp *rt_pool_decommit_resume(%rip)
ASM_STUB_END(rt_pool_decommit_stub)

// graphics.render-pass-id (gfxContext_SetRenderPassId entry 0x140369a50..0x140369a5f).
// Entry: rcx = gfxContext*, edx = pass_id.
// Function (0x140369a50..0x140369a78, read) holds zero XMM/YMM/ZMM state, so VOLATILE discipline is safe and avoids
// XSAVE64/XRSTOR64 on this hot per-pass site (126 call sites).
.p2align 4
ASM_STUB_BEGIN(rt_pool_render_pass_id_stub)
    push %rsi
    push %rdi
    sub $0x28, %rsp
    mov %edx, %esi
    mov %rcx, %rdi
    call *rt_pool_render_pass_flush_fn(%rip)
    GUEST_HOOK_ENTER_VOLATILE
    mov %rdi, %rcx
    mov %esi, %edx
    call rt_pool_on_set_render_pass_id
    GUEST_HOOK_LEAVE_VOLATILE
    jmp *rt_pool_render_pass_resume(%rip)
ASM_STUB_END(rt_pool_render_pass_id_stub)

// graphics.rt-pool-placed-alias-scope (sub_1414a6140 non-pooled branch 0x1414a61a2..0x1414a61b6).
// Entry: rcx = [r15], rdx = rsi, rax = [rsp+0x40] (const gfxResourceInit*), rdi = arg3, rbx = arg4, ebp = arg6;
// rsp is 16B aligned with outgoing stack slots at [rsp+0x20] and [rsp+0x28].
.p2align 4
ASM_STUB_BEGIN(rt_pool_placed_alias_scope_stub)
    mov %rdi, %r8
    mov %rbx, %r9
    mov %ebp, 0x28(%rsp)
    mov %rax, 0x20(%rsp)
    GUEST_HOOK_ENTER_ALL
    mov -8(%rbp), %rcx               // entry rax = const gfxResourceInit*
    sub $32, %rsp
    call rt_pool_on_placed_alias_scope_begin
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    call *rt_pool_placed_alias_fn(%rip)
    GUEST_HOOK_ENTER_ALL
    sub $32, %rsp
    call rt_pool_on_placed_alias_scope_end
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    jmp *rt_pool_placed_alias_resume(%rip)
ASM_STUB_END(rt_pool_placed_alias_scope_stub)

// graphics.rt-pool-grow (grcRtPool_CommitGroup 0x142473e74..0x142473e87; the int3 at 0x142473e88 stays).
// Entry: rax = the group's peak bytes, rbp = the commit's frame, rsp 16B aligned. Replays `mov [rbp-0x20], rax`
// (the covered `mov rcx, [count]; shl rcx, 16; cmp rax, rcx; jbe` is what rt_pool_grow_resume decides), then goes to
// the address it returns: the instruction after the int3, or the int3 itself. rax and rcx are dead at both (the
// commit's next instructions write them), so the target travels in rax.
.p2align 4
ASM_STUB_BEGIN(rt_pool_grow_stub)
    mov %rax, -0x20(%rbp)
    GUEST_HOOK_ENTER_ALL
    mov -8(%rbp), %rcx               // entry rax (the asked bytes)
    sub $32, %rsp
    call rt_pool_grow_resume
    add $32, %rsp
    mov %rax, -8(%rbp)               // LEAVE pops it into rax
    GUEST_HOOK_LEAVE_ALL
    jmp *%rax
ASM_STUB_END(rt_pool_grow_stub)

ASM_NOTE_GNU_STACK
