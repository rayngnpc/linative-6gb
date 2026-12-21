// Assembly that builds for both object formats the host targets: ELF (Linux) and COFF (Windows,
// x86_64-pc-windows-msvc). The host's .S files are C-preprocessed; they include this and write
//
//     .text
//     .p2align 4
//     ASM_FUNC_BEGIN(name)          a global function: ELF type and size, COFF symbol definition
//     ...
//     ASM_FUNC_END(name)
//     ASM_NOTE_GNU_STACK            once, at the end: ELF's non-executable stack note (nothing on COFF)
//
// A function an exception or a stack walk may unwind through on Windows describes its frame instead (ntdll's
// unwinder reads it from .pdata/.xdata; ELF gets the same bytes as without the notes):
//
//     ASM_FRAME_BEGIN(name)
//     push %rbx
//     ASM_SEH_PUSHREG(%rbx)         after each instruction of the prologue that moves rsp or saves a register
//     sub $32, %rsp
//     ASM_SEH_STACKALLOC(32)
//     ASM_SEH_ENDPROLOGUE
//     ...
//     ASM_FRAME_END(name)
//
// Unwinding from a frame ends by popping its return address, so only a function reached by a `call` (or with the
// return address where a call would have left it) can describe a whole frame. A stub entered by a jump from inside a
// guest function (a named code patch's stub) is not: its caller is the guest function at the patch site, which no
// static unwind code names. Use ASM_STUB_BEGIN / ASM_STUB_END for jump-entered stubs: on Windows it attaches a
// .pdata/.xdata entry with `.seh_handler host_stub_seh_handler, @except` so any unhandled exception/fault escaping a
// stub-invoked C++ hook is captured with stop.txt + stop.dmp in Phase 1 before RtlDispatchException tries to unwind
// past the stub and aborts silently.
#pragma once

// Assembler directives, not C: clang-format would break them apart.
// clang-format off
#ifdef _WIN32

#define ASM_FUNC_BEGIN(name)                                                                                           \
    .globl name;                                                                                                       \
    .def name;                                                                                                         \
    .scl 2;                                                                                                            \
    .type 32;                                                                                                          \
    .endef;                                                                                                            \
    name:
#define ASM_FUNC_END(name)
#define ASM_STUB_BEGIN(name)                                                                                           \
    ASM_FUNC_BEGIN(name)                                                                                               \
    .seh_proc name;                                                                                                    \
    .seh_endprologue
#define ASM_STUB_END(name)                                                                                             \
    .seh_handler host_stub_seh_handler, @except;                                                                       \
    .seh_endproc
#define ASM_FRAME_BEGIN(name) ASM_FUNC_BEGIN(name) .seh_proc name
#define ASM_FRAME_END(name) .seh_endproc
#define ASM_SEH_PUSHREG(reg) .seh_pushreg reg
#define ASM_SEH_STACKALLOC(bytes) .seh_stackalloc bytes
#define ASM_SEH_SETFRAME(reg, offset) .seh_setframe reg, offset
#define ASM_SEH_ENDPROLOGUE .seh_endprologue
#define ASM_NOTE_GNU_STACK

#else

#define ASM_FUNC_BEGIN(name)                                                                                           \
    .globl name;                                                                                                       \
    .type name, @function;                                                                                             \
    name:
#define ASM_FUNC_END(name) .size name, . - name
#define ASM_STUB_BEGIN(name) ASM_FUNC_BEGIN(name)
#define ASM_STUB_END(name) ASM_FUNC_END(name)
#define ASM_FRAME_BEGIN(name) ASM_FUNC_BEGIN(name)
#define ASM_FRAME_END(name) ASM_FUNC_END(name)
#define ASM_SEH_PUSHREG(reg)
#define ASM_SEH_STACKALLOC(bytes)
#define ASM_SEH_SETFRAME(reg, offset)
#define ASM_SEH_ENDPROLOGUE
#define ASM_NOTE_GNU_STACK .section .note.GNU-stack, "", @progbits

#endif
// clang-format on
