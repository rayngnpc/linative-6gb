// Stub for graphics.boot-pipeline-drain (gfxPipelineCache_LoadShaderGroupAndDrain 0x14374f36c..0x14374f385,
// returns = "caller"). Entry rsp is 16-byte aligned with 0x20 shadow space from the function's `sub rsp, 0xa8`.
// Replays stock gfxPipelineCache_Dispatch(4, NULL), runs host boot_pipeline_drain_wait() with full guest state
// saved while still inside sysWatchdog_EnterScope, then replays stock sysWatchdog_LeaveScope and `add rsp, 0xa8; ret`.
#include "os/asm.h"
#include "guest_hook.inc"

.text
.p2align 4
ASM_STUB_BEGIN(boot_pipeline_drain_stub)
    mov $4, %ecx
    xor %edx, %edx
    call *boot_pipeline_drain_dispatch_fn(%rip)
    GUEST_HOOK_ENTER_ALL
    sub $32, %rsp
    call boot_pipeline_drain_wait
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    call *boot_pipeline_drain_leave_scope_fn(%rip)
    add $0xa8, %rsp
    ret
ASM_STUB_END(boot_pipeline_drain_stub)
ASM_NOTE_GNU_STACK
