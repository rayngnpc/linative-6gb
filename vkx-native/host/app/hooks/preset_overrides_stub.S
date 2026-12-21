// Post-deserialize hook for CSystemSettings_ApplyNamedPreset (0x141d706aa..0x141d706b8, 14 bytes):
//   0x141d706aa  e8 e1 8d 30 02        call parManager_DeserializeNode
//   0x141d706af  48 8b 7c 24 40        mov  rdi, [rsp + 0x40]
//   0x141d706b4  89 c6                 mov  esi, eax
//   0x141d706b6  eb 02                 jmp  0x141d706ba (after_jmp)
//
// Enters with guest RSP 16-byte aligned (same as at `call parManager_DeserializeNode`), rcx/rdx/r8/r9 and
// [rsp+0x20] holding the 5 MS x64 arguments, and rdi holding rage__fwSettings* (nonvolatile in MS x64).

#include "guest_hook.inc"
#include "os/asm.h"

.text
ASM_STUB_BEGIN(host_preset_overrides_stub)
    // Forward the 5th stack arg ([rsp+0x20]) into a fresh 0x30-byte call frame (preserves 16-byte RSP alignment).
    subq    $0x30, %rsp
    movb    0x50(%rsp), %al
    movb    %al, 0x20(%rsp)
    callq   *g_preset_overrides_deserialize_fn(%rip)
    addq    $0x30, %rsp

    // If parManager_DeserializeNode succeeded (al != 0), invoke host_preset_overrides_on_applied(rcx = rdi).
    testb   %al, %al
    jz      .Lpreset_skip
    GUEST_HOOK_ENTER_VOLATILE
    movq    %rdi, %rcx
    callq   host_preset_overrides_on_applied
    GUEST_HOOK_LEAVE_VOLATILE

.Lpreset_skip:
    movq    0x40(%rsp), %rdi
    movl    %eax, %esi
    jmpq    *g_preset_overrides_after_jmp(%rip)
ASM_STUB_END(host_preset_overrides_stub)
