# call_checked(fn, device, info, key): fn(device, info, key) with known values in rbx, rbp and r12-r15; returns
# a mask of those that came back changed (bit 0 rbx, 1 r12, 2 r13, 3 r14, 4 r15, 5 rbp) and stores rbx in rbx_after.
    .text
    .globl call_checked
call_checked:
    push %rbp
    push %rbx
    push %r12
    push %r13
    push %r14
    push %r15
    sub $8, %rsp
    mov %rdi, %rax
    mov %rsi, %rdi
    mov %rdx, %rsi
    mov %rcx, %rdx
    movabs $0x1111111111111111, %rbx
    movabs $0x1212121212121212, %r12
    movabs $0x1313131313131313, %r13
    movabs $0x1414141414141414, %r14
    movabs $0x1515151515151515, %r15
    movabs $0x1616161616161616, %rbp
    call *%rax
    mov %rbx, rbx_after(%rip)
    xor %eax, %eax
    movabs $0x1111111111111111, %rcx
    cmp %rcx, %rbx
    je 1f
    or $1, %eax
1:  movabs $0x1212121212121212, %rcx
    cmp %rcx, %r12
    je 2f
    or $2, %eax
2:  movabs $0x1313131313131313, %rcx
    cmp %rcx, %r13
    je 3f
    or $4, %eax
3:  movabs $0x1414141414141414, %rcx
    cmp %rcx, %r14
    je 4f
    or $8, %eax
4:  movabs $0x1515151515151515, %rcx
    cmp %rcx, %r15
    je 5f
    or $16, %eax
5:  movabs $0x1616161616161616, %rcx
    cmp %rcx, %rbp
    je 6f
    or $32, %eax
6:  add $8, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbx
    pop %rbp
    ret
    .data
    .globl rbx_after
rbx_after: .quad 0
    .section .note.GNU-stack,"",@progbits
