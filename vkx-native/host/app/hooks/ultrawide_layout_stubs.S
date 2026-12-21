// Minimal trampoline for graphics.ultrawide-startup-splash (CLoadingScreens_DrawStartupSplash 0x14225844c).
#include "os/asm.h"
#include "guest_hook.inc"

.text

// Entered at 0x14225844c, covering the final 14 bytes of the 3-vertex RECTLIST quad write right before
// `call gfxContext_ImmediateEnd` (0x14225845a):
//   0x14225844c: vmovups %xmm1, 0x28(%rdx)   (5 B)
//   0x142258451: mov     %r8,   0x38(%rdx)   (4 B)
//   0x142258455: vmovlps %xmm6, 0x40(%rdx)   (5 B)
// Replays those three stores, adjusts vertex NDC X floats at [rdx+0x00], [rdx+0x18], [rdx+0x30] via ms_abi
// ultrawide_adjust_splash_quad(rdx) while preserving all guest volatile registers and flags, then resumes at 0x14225845a.
.p2align 4
ASM_STUB_BEGIN(ultrawide_startup_splash_stub)
    vmovups %xmm1, 0x28(%rdx)
    mov     %r8, 0x38(%rdx)
    vmovlps %xmm6, 0x40(%rdx)
    GUEST_HOOK_ENTER_VOLATILE
    mov     %rdx, %rcx
    call    ultrawide_adjust_splash_quad
    GUEST_HOOK_LEAVE_VOLATILE
    jmp     *ultrawide_startup_splash_resume(%rip)
ASM_STUB_END(ultrawide_startup_splash_stub)
ASM_NOTE_GNU_STACK
