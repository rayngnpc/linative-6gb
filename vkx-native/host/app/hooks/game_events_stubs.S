// The stubs of the host's streaming and explicit-writeback observation patches (game_events.h). Each saves what the
// guest may hold live at its site (GUEST_HOOK_ENTER_VOLATILE, guest_hook.inc: none of these functions uses ymm/zmm
// state), calls its ms_abi observer, restores, and replays the guest instructions its jump covers.
#include "os/asm.h"
#include "guest_hook.inc"

    .text

    .p2align 4
ASM_STUB_BEGIN(host_ge_placed_chunks_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = map (already in rcx), arg2 rdx = caller return PC at *(orig_rsp) = 16(%rbp)
    mov 16(%rbp), %rdx
    call host_ge_on_placed_chunks
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x1450f75c0 (14 bytes):
    //   mov rax, qword ptr [mem_arena_cpu_base]
    //   cmp rax, qword ptr [mem_arena_gpu_base]
    //   -> resume at 0x1450f75ce (je 0x1450f75d1)
    push %r11
    mov host_ge_placed_cpu_base_ptr(%rip), %rax
    mov (%rax), %rax
    mov host_ge_placed_gpu_base_ptr(%rip), %r11
    cmp (%r11), %rax
    pop %r11
    jmp *host_ge_placed_resume(%rip)
    ASM_STUB_END(host_ge_placed_chunks_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_release_subpages_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = R15 + RDI (CPU VA), arg2 rdx = zero-extended ESI (4 KiB page count),
    // arg3 r8  = memArena_FreeSubpage's return PC at *(orig_rsp + 0x48) = 0x58(%rbp)
    lea (%r15, %rdi, 1), %rcx
    mov %esi, %edx
    mov 0x58(%rbp), %r8
    call host_ge_on_release_subpages
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x144f8efbb (14 bytes):
    //   shr r14, 0xc; mov ecx, r14d; call 0x144f8f040; test al, al
    //   -> resume at 0x144f8efc9 (jne 0x144f8efec)
    shr $0xc, %r14
    mov %r14d, %ecx
    call *host_ge_release_helper(%rip)
    test %al, %al
    jmp *host_ge_release_resume(%rip)
    ASM_STUB_END(host_ge_release_subpages_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_map_data_post_fixup_stub)
    GUEST_HOOK_ENTER_VOLATILE
    call host_ge_on_map_data_post_fixup
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x140465a39 (14 bytes), after sub_140465c20's fixups:
    //   mov ecx, [rdi+8]; lea rdi, [rsp+0x2c]; mov r8d, esi; mov rdx, rdi
    //   -> resume at 0x140465a47 (call 0x144d9edb0)
    mov 8(%rdi), %ecx
    lea 0x2c(%rsp), %rdi
    mov %esi, %r8d
    mov %rdi, %rdx
    jmp *host_ge_map_data_resume(%rip)
    ASM_STUB_END(host_ge_map_data_post_fixup_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_map_types_post_fixup_stub)
    GUEST_HOOK_ENTER_VOLATILE
    call host_ge_on_map_types_post_fixup
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x144e8b332 (14 bytes), after fwMapDataStore_ApplyFixups and the post-fixup loop:
    //   mov ecx, [rdi+8]; lea rdi, [rsp+0x24]; mov r8d, esi; mov rdx, rdi
    //   -> resume at 0x144e8b340 (call 0x144d9edb0)
    mov 8(%rdi), %ecx
    lea 0x24(%rsp), %rdi
    mov %esi, %r8d
    mov %rdi, %rdx
    jmp *host_ge_map_types_resume(%rip)
    ASM_STUB_END(host_ge_map_types_post_fixup_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_meta_data_post_fixup_stub)
    GUEST_HOOK_ENTER_VOLATILE
    call host_ge_on_meta_data_post_fixup
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x142221646 (14 bytes), after fwMapDataStore_ApplyFixups / skip-fixup convergence:
    //   mov ecx, [rdi+8]; lea rdi, [rsp+0x38]; mov r8d, esi; mov rdx, rdi
    //   -> resume at 0x142221654 (call 0x144d9edb0)
    mov 8(%rdi), %ecx
    lea 0x38(%rsp), %rdi
    mov %esi, %r8d
    mov %rdi, %rdx
    jmp *host_ge_meta_data_resume(%rip)
    ASM_STUB_END(host_ge_meta_data_post_fixup_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_release_small_slab_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // A physical entry (index R14 >= virtual count RAX): arg1 rcx = chunk address (already in rcx), arg2 rdx = its
    // slot bytes R9 = (bytes + 0xff) & 0x1f00.
    cmp %rax, %r14
    jb 1f
    mov %r9, %rdx
    call host_ge_on_release_small_slab
1:
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x144f8eae7 (14 bytes):
    //   cmp r14, rax; cmovae rdx, r9; mov [rdi+0xbc20], rdx
    //   -> resume at 0x144f8eaf5
    cmp %rax, %r14
    cmovae %r9, %rdx
    mov %rdx, 0xbc20(%rdi)
    jmp *host_ge_small_slab_resume(%rip)
    ASM_STUB_END(host_ge_release_small_slab_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_pool_free_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = the freed CPU-view VA, arg2 rdx = its bytes (sub_144f8f330's own arguments, still in place)
    call host_ge_on_pool_free
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock prologue at 0x144f8f330 (14 bytes):
    //   push rsi; push rdi; push rbx; sub rsp, 0x20; mov rax, qword ptr [mem_arena_cpu_base]
    //   -> resume at 0x144f8f33e (mov rdi, rdx)
    push %rsi
    push %rdi
    push %rbx
    sub $0x20, %rsp
    mov host_ge_pool_free_cpu_base_ptr(%rip), %rax
    mov (%rax), %rax
    jmp *host_ge_pool_free_resume(%rip)
    ASM_STUB_END(host_ge_pool_free_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_place_resource_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = pgResourceMap* (held in callee-saved rsi throughout memArena_PlaceResource)
    mov %rsi, %rcx
    call host_ge_on_place_resource
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x14014c7e5 (14 bytes):
    //   mov rax, qword ptr [mem_page_pool_used]
    //   cmp qword ptr [mem_page_pool_peak], rax
    //   -> resume at 0x14014c7f3 (jae 0x14014c7fc)
    mov host_ge_place_resource_used_ptr(%rip), %rax
    mov (%rax), %rax
    push %rcx
    mov host_ge_place_resource_peak_ptr(%rip), %rcx
    cmp %rax, (%rcx)
    pop %rcx
    jmp *host_ge_place_resource_resume(%rip)
    ASM_STUB_END(host_ge_place_resource_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_free_mip_block_stub)
    // The comparison after the lock-acquire call only set flags. The aligned stack and shadow space are in place;
    // replay both comparisons to reproduce the original branch flags. No volatile register is live here. The GPU VA (RDI) and bucket size (EBX) are callee-saved.
    mov %rdi, %rcx
    mov %ebx, %edx
    call host_ge_on_free_mip_block
    cmp $0x10000, %ebx
    setb %al
    cmp $0x18000, %ebx
    sete %cl
    or %al, %cl
    jmp *host_ge_free_mip_resume(%rip)
    ASM_STUB_END(host_ge_free_mip_block_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_mip_residency_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = handle (already in rcx), arg2 rdx = work (already in rdx),
    // arg3 r8  = live resource (already in r8), arg4 r9 = residency entry (in rax)
    mov %rax, %r9
    call host_ge_on_mip_residency
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x1443c4d1e (14 bytes):
    //   mov r8d, dword ptr [rcx]; and r8d, 0xfff; imul r11, r8, 0x38
    //   -> resume at 0x1443c4d2c
    mov (%rcx), %r8d
    and $0xfff, %r8d
    imul $0x38, %r8, %r11
    jmp *host_ge_mip_resume(%rip)
    ASM_STUB_END(host_ge_mip_residency_stub)

    .p2align 4
ASM_STUB_BEGIN(host_ge_explicit_writeback_stub)
    GUEST_HOOK_ENTER_VOLATILE
    // arg1 rcx = va (already in rcx), arg2 rdx = bytes (already in rdx),
    // arg3 r8  = caller return PC at *(orig_rsp) = 16(%rbp)
    mov 16(%rbp), %r8
    call host_ge_on_explicit_writeback
    GUEST_HOOK_LEAVE_VOLATILE
    // Stock continuation at 0x144e4b670 (14 bytes + 2-byte NOP tail):
    //   lea rax, [rdx + rcx - 1]; and rcx, -0x40
    //   -> resume at 0x144e4b680 (clwb [rcx] loop)
    lea -1(%rdx, %rcx, 1), %rax
    and $-0x40, %rcx
    jmp *host_ge_writeback_resume(%rip)
    ASM_STUB_END(host_ge_explicit_writeback_stub)

ASM_STUB_BEGIN(host_ge_range_e_layout_stub)
    // Replay stock epilogue of grcGpuHeap_LayoutRangesDE (0x140cc89a8..0x140cc89ba) and tail-call ms_abi hook.
    add $0x108, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    jmp host_ge_on_range_e_layout
    ASM_STUB_END(host_ge_range_e_layout_stub)

    // Direct Live ReBAR Range E suffix WB buffer redirect (memory.range_e_suffix_redirect,
    // grcGpuHeap_LayoutRangesDE 0x140cc85a3..0x140cc85b6, 20 B displaced).
    // Fast path skips the host call whenever r8 != 2; on r8 == 2 (start of Pool 2), saves volatile state,
    // invokes host_ge_on_range_e_suffix_redirect([orig_rsp+0x70], r14, [orig_rsp+0xb0]), writes the returned
    // adjusted base back to [orig_rsp+0x70], restores volatile state, then replays the 4 displaced instructions
    // (preserving cmp $3, %r8 flags for the subsequent cmove / cmovbe instructions at 0x140cc85c4..0x140cc85e2).
    .p2align 4
ASM_STUB_BEGIN(host_ge_range_e_suffix_redirect_stub)
    cmp $2, %r8
    jne .Lrange_e_suffix_redirect_replay
    GUEST_HOOK_ENTER_VOLATILE
    // After GUEST_HOOK_ENTER_VOLATILE: rbp = orig_rsp - 16, so [orig_rsp+0x70] = 0x80(%rbp)
    // and [orig_rsp+0xb0] = 0xc0(%rbp). r14 is callee-saved (p2_offset_in_range_e).
    mov 0x80(%rbp), %rcx
    mov %r14, %rdx
    mov 0xc0(%rbp), %r8
    call host_ge_on_range_e_suffix_redirect
    mov %rax, 0x80(%rbp)
    GUEST_HOOK_LEAVE_VOLATILE
.Lrange_e_suffix_redirect_replay:
    mov %r8, 0x38(%rsp)
    cmp $3, %r8
    mov $1, %r8d
    mov $0x30, %eax
    jmp *host_ge_range_e_suffix_redirect_resume(%rip)
    ASM_STUB_END(host_ge_range_e_suffix_redirect_stub)

    // Checking-only: memory.range_de_rotate_check (gfxRangePool_RotateRings epilogue, 0x1426785cc..0x1426785db, 16 B).
    // Leaf function: replays Pool 5 base load/store and vzeroupper, then tail-calls ms_abi observer with caller PC.
    .p2align 4
ASM_STUB_BEGIN(host_ge_range_de_rotate_check_stub)
    mov 0x78(%rcx, %rdx, 8), %rax
    mov host_ge_range_de_pool5_base_ptr(%rip), %r8
    mov %rax, (%r8)
    vzeroupper
    mov (%rsp), %rcx
    jmp host_ge_on_range_de_rotate_check
    ASM_STUB_END(host_ge_range_de_rotate_check_stub)

    // Checking-only: memory.sub390_retire_check (gfxSub390Pool6_RotateMeshArenaBanks tail, 0x1403d0df4..0x1403d0e05, 18 B).
    // Replays g_GfxSub390IndexArenaCursor = 0 and stock epilogue, then tail-calls ms_abi observer with caller PC.
    .p2align 4
ASM_STUB_BEGIN(host_ge_sub390_retire_check_stub)
    mov host_ge_sub390_ib_cursor_ptr(%rip), %rax
    movl $0, (%rax)
    add $0x20, %rsp
    pop %rbx
    pop %rdi
    pop %rsi
    mov (%rsp), %rcx
    jmp host_ge_on_sub390_retire_check
    ASM_STUB_END(host_ge_sub390_retire_check_stub)

    // Discrete-GPU streaming arena subpage separation (memory.subpage_virtual_{alloc,find,free}):
    // Virtual sub-chunks (<=60 KiB) allocate/reuse CPU-only op-1 pages (bit 63 == 0) and free with op=4,
    // eliminating 64 KiB page false sharing with physical op-0 GPU chunks.
    .p2align 4
ASM_STUB_BEGIN(host_mem_subpage_alloc_enter_stub)
    // Save is_phys (r8b) in the caller's unused 8-byte alignment slot above the 32-byte shadow space,
    // then replay 0x1452384c9..0x1452384da (17 bytes).
    mov %r8b, 0x20(%rsp)
    movzx %dx, %r14d
    mov %rcx, %rsi
    mov %r8d, %edx
    add $0xfff, %r14d
    jmp *host_mem_subpage_alloc_enter_resume(%rip)
    ASM_STUB_END(host_mem_subpage_alloc_enter_stub)

    .p2align 4
ASM_STUB_BEGIN(host_mem_subpage_alloc_op_stub)
    // Replay 0x14523855e..0x14523856f (17 bytes), setting edx = (is_phys == 0) ? 1 : 0 (op=1 CPU-only, op=0 CPU+GPU).
    mov %ebx, %edi
    mov $0x10000, %r9d
    mov %rsi, %rcx
    xor %edx, %edx
    cmpb $0, 0x20(%rsp)
    sete %dl
    shl $0x10, %rdi
    jmp *host_mem_subpage_alloc_op_resume(%rip)
    ASM_STUB_END(host_mem_subpage_alloc_op_stub)

    .p2align 4
ASM_STUB_BEGIN(host_mem_subpage_find_virtual_stub)
    // Symmetric mirror of sub_145238590's physical freelist loop (0x1452386cd..0x14523874a), matching only
    // CPU-only pages (mem_arena_page_table bit 63 == 0). Live inputs: eax=-1, ecx=count_4k, r8d=ecx, r9=page_table.
    mov host_mem_subpage_find_pt_addr(%rip), %r10
    mov $0x1fffff, %r11d
.Lvirt_bucket:
    mov 0x74(%r10, %r8, 4), %edi
    cmp $0x1fffff, %rdi
    je .Lvirt_next_bucket
    mov (%r9, %rdi, 8), %rdx
    test %rdx, %rdx
    jns .Lvirt_found_head
.Lvirt_walk:
    shr $0x29, %rdx
    mov %edi, %esi
    mov %edx, %edi
    and %r11d, %edi
    cmp %r11d, %edi
    je .Lvirt_next_bucket
    mov %edx, %ebx
    and $0x1fffff, %ebx
    mov %ebx, %edx
    mov (%r9, %rdx, 8), %rdx
    test %rdx, %rdx
    js .Lvirt_walk
    movabs $0x3ffffe0000000000, %r8
    movabs $0xc00001ffffffffff, %r10
    and %r8, %rdx
    mov %esi, %r8d
    and (%r9, %r8, 8), %r10
    or %rdx, %r10
    mov %r10, (%r9, %r8, 8)
    jmp *host_mem_subpage_find_unlinked(%rip)
.Lvirt_next_bucket:
    inc %r8
    cmp $0x10, %r8d
    jne .Lvirt_bucket
    jmp *host_mem_subpage_find_not_found(%rip)
.Lvirt_found_head:
    jmp *host_mem_subpage_find_head(%rip)
    ASM_STUB_END(host_mem_subpage_find_virtual_stub)

    .p2align 4
ASM_STUB_BEGIN(host_mem_subpage_free_op_stub)
    // Replay 0x144f8efec..0x144f8f00d (33 bytes), setting edx = 4 - gpu_mapped (3 for op-0, 4 for op-1).
    mov host_mem_subpage_free_pt_addr(%rip), %rax
    mov (%rax), %rax
    mov %r14, %rdx
    shr $4, %rdx
    mov (%rax, %rdx, 8), %rax
    shr $63, %rax
    mov $4, %edx
    sub %eax, %edx
    movabs $0xfffffff0000, %rax
    mov $0x10000, %r9d
    mov %rbx, %rcx
    and %rax, %rdi
    add %r15, %rdi
    mov %rdi, %r8
    // The page became empty and goes back to the page pool: publish it (stream.pool_free_provenance's observer).
    GUEST_HOOK_ENTER_VOLATILE
    mov %r8, %rcx
    mov $0x10000, %edx
    call host_ge_on_pool_free
    GUEST_HOOK_LEAVE_VOLATILE
    jmp *host_mem_subpage_free_op_resume(%rip)
    ASM_STUB_END(host_mem_subpage_free_op_stub)

    // -------------------------------------------------------------------------
    // Range E Sub390 & Range D index-record commit prologue trampoline:
    // memory.sub390_commit (gfxSub390_CommitIndexRecord, 0x144f3f640, 16 B displaced).
    // Replays push r14..rbx; sub rsp, 0x28; mov rax, [rcx+0x10]; test rax, rax
    // and jumps to resume (0x144f3f650: js 0x144f3f661) preserving RFLAGS.
    // -------------------------------------------------------------------------
    .p2align 4
ASM_STUB_BEGIN(host_orig_sub390_commit)
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x28, %rsp
    mov 0x10(%rcx), %rax
    test %rax, %rax
    jmp *host_ge_sub390_commit_resume(%rip)
    ASM_STUB_END(host_orig_sub390_commit)

    // memory.sub390_boot_publish (sub_140cc0f80 epilogue, 0x140cc1393..0x140cc13a3, 17 B).
    // Replays the stock epilogue after sub_145c57940 boot defaults + 24 pool-init callbacks finish, then tail-calls
    // ms_abi host_ge_on_sub390_boot_publish to publish [*0x1477ae390, +*0x1477ae398) once before any frame renders.
    .p2align 4
ASM_STUB_BEGIN(host_ge_sub390_boot_publish_stub)
    add $0x28, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    jmp host_ge_on_sub390_boot_publish
ASM_STUB_END(host_ge_sub390_boot_publish_stub)

    // -------------------------------------------------------------------------
    // Streaming arena op=0 producer stubs: software stream decoder + CPU unmap.
    // -------------------------------------------------------------------------

    // stream.sw_decode_multi (sub_141330a50, 0x141330a9c..0x141330aad, 17 B).
    // Entry: RSP % 16 == 0 (push rsi; push rdi; sub rsp, 0x28), rax = arg1 (64-bit), rsi = stream ctx.
    .p2align 4
ASM_STUB_BEGIN(host_ge_sw_decode_multi_stub)
    mov 0x18(%rsi), %r10
    push %r10
    sub $0x28, %rsp
    mov %rax, %rcx
    mov %rsi, %rdx
    call *host_ge_sw_decode_multi_callee(%rip)
    add $0x28, %rsp
    pop %r10
    test %al, %al
    je .Lsw_decode_multi_ret
    mov 0x18(%rsi), %rdx
    cmp %r10, %rdx
    jbe .Lsw_decode_multi_ret
    sub %r10, %rdx
    GUEST_HOOK_ENTER_VOLATILE
    mov %r10, %rcx
    mov host_ge_sw_decode_multi_site(%rip), %r8
    call host_ge_on_sw_decode
    GUEST_HOOK_LEAVE_VOLATILE
.Lsw_decode_multi_ret:
    add $0x28, %rsp
    pop %rdi
    pop %rsi
    ret
    ASM_STUB_END(host_ge_sw_decode_multi_stub)

    // stream.sw_decode_single (sub_141330a50, 0x141330ab7..0x141330ac7, 16 B).
    // Entry: RSP % 16 == 0 (push rsi; push rdi; sub rsp, 0x28), eax = arg1 (32-bit zero-extended), rsi = stream ctx.
    .p2align 4
ASM_STUB_BEGIN(host_ge_sw_decode_single_stub)
    mov 0x18(%rsi), %r10
    push %r10
    sub $0x28, %rsp
    mov %eax, %ecx
    mov %rsi, %rdx
    call *host_ge_sw_decode_single_callee(%rip)
    add $0x28, %rsp
    pop %r10
    test %al, %al
    je .Lsw_decode_single_ret
    mov 0x18(%rsi), %rdx
    cmp %r10, %rdx
    jbe .Lsw_decode_single_ret
    sub %r10, %rdx
    GUEST_HOOK_ENTER_VOLATILE
    mov %r10, %rcx
    mov host_ge_sw_decode_single_site(%rip), %r8
    call host_ge_on_sw_decode
    GUEST_HOOK_LEAVE_VOLATILE
.Lsw_decode_single_ret:
    add $0x28, %rsp
    pop %rdi
    pop %rsi
    ret
    ASM_STUB_END(host_ge_sw_decode_single_stub)

    // stream.cpu_map_unmap (sub_144e8abe0, 0x144e8abe0..0x144e8abf1, 17 B).
    // Leaf function entry: rcx = GfxCpuMapRecord*, [rsp] = caller return PC.
    .p2align 4
ASM_STUB_BEGIN(host_ge_cpu_map_unmap_stub)
    GUEST_HOOK_ENTER_VOLATILE
    mov 16(%rbp), %rdx
    call host_ge_on_cpu_map_unmap
    GUEST_HOOK_LEAVE_VOLATILE
    mov %rcx, %r8
    mov 0x10(%rcx), %rcx
    test %rcx, %rcx
    je .Lcpu_map_unmap_ret
    mov 0x30(%r8), %rdx
    jmp *host_ge_cpu_map_unmap_resume(%rip)
.Lcpu_map_unmap_ret:
    ret
    ASM_STUB_END(host_ge_cpu_map_unmap_stub)

    // stream.cpu_map_track (grcTexture_MapCpu epilogue, 0x14512172c..0x14512173f, 20 B; checking mode only).
    // Entry: rsi = GfxCpuMapRecord*, al = bool success (1=mapped, 0=failed), rax = full return value.
    // Replays add $0x6f8, %rsp; pop rbx..r15 so (%rsp) is the caller return PC, then tail-calls ms_abi
    // host_ge_on_cpu_map_track(rec=%rcx, ok=%edx, return_pc=%r8, orig_rax=%r9) which returns orig_rax to caller.
    .p2align 4
ASM_STUB_BEGIN(host_ge_cpu_map_track_stub)
    mov %rsi, %rcx
    movzbl %al, %edx
    mov %rax, %r9
    add $0x6f8, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    mov (%rsp), %r8
    jmp host_ge_on_cpu_map_track
ASM_STUB_END(host_ge_cpu_map_track_stub)

ASM_NOTE_GNU_STACK
