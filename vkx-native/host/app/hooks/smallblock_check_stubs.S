// Opt-in diagnostic trap stubs for sysMemSmallBlockAllocator::Free (0x14540abb0) and ::Allocate (0x144dac5d3).
// Fast paths execute inline ALU checks with zero host calls or XSAVE overhead; cold trap paths capture full
// guest register state into SmallBlockTrapArgs and call smallblock_on_trap.
#include "os/asm.h"
#include "guest_hook.inc"

.text

// memory.smallblock_free_check (0x14540abb0..0x14540abc0, 16 bytes covered).
// Entry: rcx = allocator*, rdx = ptr, [rsp] = guest caller return address.
// Fast path clobbers rax, r10, r11 (declared in clobbers; none are live at 0x14540abc0).
.p2align 4
ASM_STUB_BEGIN(smallblock_free_check_stub)
    mov %edx, %r10d
    and $0x3fff, %r10d
    cmp $0x30, %r10d
    jb .Lfree_trap_header
    mov %rdx, %r11
    and $-0x4000, %r11
    mov (%r11), %rax
    mov %rax, %r11
    shr $32, %r11
    test %r11w, %r11w
    jz .Lfree_ok
    cmp %eax, %r10d
    je .Lfree_trap_double_free
    cmp $0x30, %eax
    jb .Lfree_trap_corrupt_head
.Lfree_ok:
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x28, %rsp
    jmp *smallblock_free_resume(%rip)

.Lfree_trap_header:
    xor %eax, %eax
    mov $1, %r10d
    jmp .Lfree_trap_common
.Lfree_trap_double_free:
    mov $2, %r10d
    jmp .Lfree_trap_common
.Lfree_trap_corrupt_head:
    mov $3, %r10d
.Lfree_trap_common:
    GUEST_HOOK_ENTER_ALL
    sub $0xe0, %rsp
    lea 0x20(%rsp), %rcx
    mov -8(%rbp), %rax
    mov %rax, 0x00(%rcx)              // gpr[0] = rax
    mov %rax, 0x98(%rcx)              // hdr
    mov -16(%rbp), %rax
    mov %rax, 0x08(%rcx)              // gpr[1] = rcx
    mov %rax, 0x88(%rcx)              // allocator
    mov -24(%rbp), %rax
    mov %rax, 0x10(%rcx)              // gpr[2] = rdx
    mov %rax, 0x90(%rcx)              // ptr
    mov %rbx, 0x18(%rcx)              // gpr[3] = rbx
    lea 16(%rbp), %rax
    mov %rax, 0x20(%rcx)              // gpr[4] = entry rsp
    mov 0(%rbp), %rax
    mov %rax, 0x28(%rcx)              // gpr[5] = entry rbp
    mov %rsi, 0x30(%rcx)              // gpr[6] = rsi
    mov %rdi, 0x38(%rcx)              // gpr[7] = rdi
    mov -32(%rbp), %rax
    mov %rax, 0x40(%rcx)              // gpr[8] = r8
    mov -40(%rbp), %rax
    mov %rax, 0x48(%rcx)              // gpr[9] = r9
    mov -48(%rbp), %rax
    mov %rax, 0x50(%rcx)              // gpr[10] = r10 (reason)
    mov %eax, 0xa8(%rcx)              // reason
    mov -56(%rbp), %rax
    mov %rax, 0x58(%rcx)              // gpr[11] = r11
    mov %r12, 0x60(%rcx)              // gpr[12] = r12
    mov %r13, 0x68(%rcx)              // gpr[13] = r13
    mov %r14, 0x70(%rcx)              // gpr[14] = r14
    mov %r15, 0x78(%rcx)              // gpr[15] = r15
    mov smallblock_free_site(%rip), %rax
    mov %rax, 0x80(%rcx)              // rip = SmallBlock::Free entry
    movq $0, 0xa0(%rcx)               // new_hdr = 0
    movl $0, 0xac(%rcx)               // pad = 0
    call smallblock_on_trap
    add $0xe0, %rsp
    GUEST_HOOK_LEAVE_ALL
    jmp .Lfree_ok
ASM_STUB_END(smallblock_free_check_stub)

// memory.smallblock_alloc_check (0x144dac5d3..0x144dac5e3, 16 bytes covered).
// Replays: add r9, r13; lock cmpxchg [rbx], r9; cmp rcx, rax; mov rcx, rax; jne retry.
// After CAS commits: rbx = slab, edx = head_offset, rcx = old_hdr, r9 = new_hdr, rsi = allocator*,
// r15 = 0x0000ffff00000000. Preserves all GPRs on both retry and ok paths (clobbers = []).
.p2align 4
ASM_STUB_BEGIN(smallblock_alloc_check_stub)
    add %r13, %r9
    lock cmpxchg %r9, (%rbx)
    cmp %rax, %rcx
    mov %rax, %rcx
    jne .Lalloc_retry

    cmp $0x30, %edx
    jb .Lalloc_trap_header
    test %r15, %r9
    jz .Lalloc_ok
    cmp $0x30, %r9d
    jb .Lalloc_trap_zero_next
.Lalloc_ok:
    jmp *smallblock_alloc_resume(%rip)
.Lalloc_retry:
    jmp *smallblock_alloc_retry(%rip)

.Lalloc_trap_header:
    GUEST_HOOK_ENTER_ALL
    mov $4, %r10d
    jmp .Lalloc_trap_common
.Lalloc_trap_zero_next:
    GUEST_HOOK_ENTER_ALL
    mov $5, %r10d
.Lalloc_trap_common:
    sub $0xe0, %rsp
    lea 0x20(%rsp), %rcx
    mov -8(%rbp), %rax
    mov %rax, 0x00(%rcx)              // gpr[0] = rax
    mov -16(%rbp), %rax
    mov %rax, 0x08(%rcx)              // gpr[1] = rcx (old_hdr)
    mov %rax, 0x98(%rcx)              // hdr = old_hdr
    mov -24(%rbp), %rax
    mov %rax, 0x10(%rcx)              // gpr[2] = rdx (head_offset)
    mov %eax, %eax                    // zero-extend 32-bit head_offset
    add %rbx, %rax
    mov %rax, 0x90(%rcx)              // ptr = slab + head_offset
    mov %rbx, 0x18(%rcx)              // gpr[3] = rbx (slab)
    lea 16(%rbp), %rax
    mov %rax, 0x20(%rcx)              // gpr[4] = entry rsp
    mov 0(%rbp), %rax
    mov %rax, 0x28(%rcx)              // gpr[5] = entry rbp
    mov %rsi, 0x30(%rcx)              // gpr[6] = rsi (allocator)
    mov %rsi, 0x88(%rcx)              // allocator
    mov %rdi, 0x38(%rcx)              // gpr[7] = rdi
    mov -32(%rbp), %rax
    mov %rax, 0x40(%rcx)              // gpr[8] = r8
    mov -40(%rbp), %rax
    mov %rax, 0x48(%rcx)              // gpr[9] = r9 (new_hdr)
    mov %rax, 0xa0(%rcx)              // new_hdr
    mov -48(%rbp), %rax
    mov %rax, 0x50(%rcx)              // gpr[10] = r10
    mov -56(%rbp), %rax
    mov %rax, 0x58(%rcx)              // gpr[11] = r11
    mov %r12, 0x60(%rcx)              // gpr[12] = r12
    mov %r13, 0x68(%rcx)              // gpr[13] = r13
    mov %r14, 0x70(%rcx)              // gpr[14] = r14
    mov %r15, 0x78(%rcx)              // gpr[15] = r15
    mov smallblock_alloc_resume(%rip), %rax
    mov %rax, 0x80(%rcx)              // rip = SmallBlock::Allocate post-CAS
    mov %r10d, 0xa8(%rcx)             // reason
    movl $0, 0xac(%rcx)               // pad = 0
    call smallblock_on_trap
    add $0xe0, %rsp
    GUEST_HOOK_LEAVE_ALL
    jmp .Lalloc_ok
ASM_STUB_END(smallblock_alloc_check_stub)
