// Assembly stubs for CVehicleGlassComponent cracked-glass vertex buffer VRAM publish hooks.
#include "os/asm.h"
#include "guest_hook.inc"

.text

// 1. graphics.vehicle_glass_vb_initial (0x140f833e0+0x4de, 0x140f838be..0x140f838cd, 16 B displaced).
// Entry: r15 = CVehicleGlassComponent*, [r15+0x28] = newly built vb_wrapper*.
// Publishes [grcBuffer->memory, bytes) BEFORE storing vb_wrapper* into [r15+0x20],
// then replays the 3 displaced instructions and resumes at 0x140f838ce.
.p2align 4
ASM_STUB_BEGIN(vehicle_glass_vb_initial_stub)
    GUEST_HOOK_ENTER_ALL
    mov %r15, %rcx
    mov $0x28, %edx
    mov vehicle_glass_vb_initial_site(%rip), %r8
    sub $32, %rsp
    call vehicle_glass_vb_publish_host
    add $32, %rsp
    GUEST_HOOK_LEAVE_ALL
    mov 0x28(%r15), %rax
    mov %rax, 0x20(%r15)
    movq $0, 0x28(%r15)
    jmp *vehicle_glass_vb_initial_resume(%rip)
ASM_STUB_END(vehicle_glass_vb_initial_stub)

// 2. graphics.vehicle_glass_vb_rebuild (0x1409b1cc0+0x6c5, 0x1409b2385..0x1409b2398, 20 B epilogue, returns = "caller").
// Entry: [rsp+0x70] = CVehicleGlassComponent*, [component+0x20] = rebuilt vb_wrapper*.
// Reads component*, replays the 8-pop epilogue, and tail-calls ms_abi vehicle_glass_vb_publish_host.
.p2align 4
ASM_STUB_BEGIN(vehicle_glass_vb_rebuild_stub)
    mov 0x70(%rsp), %rcx
    add $0x138, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    mov $0x20, %edx
    mov vehicle_glass_vb_rebuild_site(%rip), %r8
    jmp vehicle_glass_vb_publish_host
ASM_STUB_END(vehicle_glass_vb_rebuild_stub)

// 3. graphics.vehicle_glass_vb_tracked (0x143361680+0x6af, 0x143361d2f..0x143361d42, 20 B epilogue, returns = "caller").
// Entry: rsi = CVehicleGlassComponent*, [rsi+0x20] = vb_wrapper* (or 0 on failure/empty exit), xmm6..15 already restored.
// Reads component*, replays the 8-pop epilogue, and tail-calls ms_abi vehicle_glass_vb_publish_host.
.p2align 4
ASM_STUB_BEGIN(vehicle_glass_vb_tracked_stub)
    mov %rsi, %rcx
    add $0x188, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    mov $0x20, %edx
    mov vehicle_glass_vb_tracked_site(%rip), %r8
    jmp vehicle_glass_vb_publish_host
ASM_STUB_END(vehicle_glass_vb_tracked_stub)

ASM_NOTE_GNU_STACK
