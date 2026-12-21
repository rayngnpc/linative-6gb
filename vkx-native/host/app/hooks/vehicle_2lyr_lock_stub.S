// Assembly trampoline for graphics.vehicle-2lyr-slot-ensure-lock (gfxVehicle2LyrBatch_EnsureSlotAndAcquire
// 0x140bc0380..0x140bc038f, 15 bytes displaced). Replays the exact non-RIP-relative prologue and jumps into +15
// (`mov rsi, rcx`); called via normal MS-ABI `call` from vehicle_2lyr_slot_ensure_wrapper so both the direct
// return and the tail-call to gfxVehicle2LyrBatch_AcquireEntry return cleanly to the wrapper to unlock.
#include "os/asm.h"

.text

.p2align 4
ASM_STUB_BEGIN(vehicle_2lyr_slot_ensure_invoke_stock)
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x28, %rsp
    mov 4(%r8), %ebp
    mov %r8, %rdi
    jmp *vehicle_2lyr_slot_ensure_resume(%rip)
ASM_STUB_END(vehicle_2lyr_slot_ensure_invoke_stock)
