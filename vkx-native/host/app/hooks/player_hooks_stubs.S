// Player hook trampolines (formerly inline asm in player_hooks.cpp), using os/asm.h for ELF + COFF portability.
#include "guest_hook.inc"
#include "os/asm.h"

    .text

// 1. gfxFrameTrace_Mark (0x140a1c290) observer trampoline.
    .p2align 4
ASM_STUB_BEGIN(host_player_reflex_trace_stub)
    push %rsi
    push %rdi
    push %rbx
    sub $0x30, %rsp
    push %rcx
    push %rdx
    push %r8
    push %r9
    push %r10
    push %r11
    sub $0x20, %rsp
    movzbl %dl, %edx
    call host_player_reflex_trace_dispatch
    add $0x20, %rsp
    pop %r11
    pop %r10
    pop %r9
    pop %r8
    pop %rdx
    pop %rcx
    cmp $-1, %rcx
    setne %al
    jmp *host_player_reflex_trace_return(%rip)
ASM_STUB_END(host_player_reflex_trace_stub)

// 2. sub_143596520 (0x143596520, sr_denoising pass 0x4b entry) observer trampoline.
    .p2align 4
ASM_STUB_BEGIN(host_player_rr_capture_stub)
    push %r15
    push %r14
    push %r13
    push %r12
    push %rsi
    push %rdi
    push %rbp
    push %rbx
    sub $0x158, %rsp
    push %r8
    push %r9
    mov %gs:0x58, %rax
    test %rax, %rax
    jz .Lrr_capture_skip
    mov (%rax), %rax
    test %rax, %rax
    jz .Lrr_capture_skip
    cmpl $0, 0x9a0(%rax)
    jne .Lrr_capture_skip
    mov 0x12a8(%rax), %rcx
    test %rcx, %rcx
    jz .Lrr_capture_skip
    mov 0x12b8(%rax), %rdx
    sub $0x20, %rsp
    call host_player_rr_capture_dispatch
    add $0x20, %rsp
.Lrr_capture_skip:
    pop %r9
    pop %r8
    jmp *host_player_rr_capture_return(%rip)
ASM_STUB_END(host_player_rr_capture_stub)

// 4. sub_1432b5990 (0x1432b5990, sole HUD draw function) observer trampoline.
    .p2align 4
ASM_STUB_BEGIN(host_player_hudless_capture_stub)
    push %r15
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x20, %rsp
    mov %rcx, %rbx
    mov %rdx, %rsi
    push %r8
    push %r9
    mov %gs:0x58, %rax
    test %rax, %rax
    jz .Lhudless_skip
    mov (%rax), %rax
    test %rax, %rax
    jz .Lhudless_skip
    mov 0x12a8(%rax), %rcx
    test %rcx, %rcx
    jz .Lhudless_skip
    mov 0x10e8(%rax), %rdx
    sub $0x20, %rsp
    call host_player_hudless_capture_dispatch
    add $0x20, %rsp
.Lhudless_skip:
    pop %r9
    pop %r8
    xor %ecx, %ecx
    jmp *host_player_hudless_capture_return(%rip)
ASM_STUB_END(host_player_hudless_capture_stub)

// 5. CRenderPhaseDeferredLighting_LightsToGBuffer_Draw+0x21a3 (0x1415b6c53, after opaque deferred lighting and
// BEFORE optional additive coronas, pass-0x52 fire volumes, and particle light-atlas work) observer trampoline.
    .p2align 4
ASM_STUB_BEGIN(host_player_rr_pretransp_capture_stub)
    GUEST_HOOK_ENTER_VOLATILE
    mov (%r13), %rcx
    test %rcx, %rcx
    jz .Lpretransp_skip
    call host_player_rr_pretransp_capture_dispatch
.Lpretransp_skip:
    GUEST_HOOK_LEAVE_VOLATILE
    call *host_player_rr_pretransp_has_coronas(%rip)
    test %al, %al
    jz .Lpretransp_skip_coronas
    mov $4, %ecx
    jmp *host_player_rr_pretransp_capture_return(%rip)
.Lpretransp_skip_coronas:
    jmp *host_player_rr_pretransp_skip_coronas(%rip)
ASM_STUB_END(host_player_rr_pretransp_capture_stub)

// 6. CWaterSim_UpdateFixedInputStep+0x8c (0x140aa2a8c) 30 Hz ring-locked shallow-water PDE gate.
// Entered with rsp 16-byte aligned and 32-byte shadow space at [rsp+0x00..0x1f], rsi=CWaterSimulation*,
// rdi=gfxContextWrapper*, ebx=first_update, [rsp+0x2c]=1/30 s. Runs CWaterSim_DispatchAdaptiveSubsteps when the
// engine's 30 Hz grid_history.flags advanced (or reset/pending), else runs CWaterSim_DispatchHeightLookupResolve so
// CPU height queries never drop. Resumes at 0x140aa2a9f (CWaterSim_DispatchSurfaceWavePasses).
    .p2align 4
ASM_STUB_BEGIN(host_player_water_step_gate_stub)
    mov %rsi, %rcx
    movzbl %bl, %edx
    call host_player_water_should_run_grid_pde_dispatch
    test %al, %al
    jz .Lwater_grid_skip_pde
    lea 0x2c(%rsp), %r9
    mov %rsi, %rcx
    mov %rdi, %rdx
    mov %ebx, %r8d
    call *host_player_water_dispatch_adaptive_substeps(%rip)
    jmp *host_player_water_step_gate_return(%rip)
.Lwater_grid_skip_pde:
    mov %rsi, %rcx
    mov %rdi, %rdx
    call *host_player_water_dispatch_height_lookup(%rip)
    jmp *host_player_water_step_gate_return(%rip)
ASM_STUB_END(host_player_water_step_gate_stub)

// 7. CWaterSim_DispatchSurfaceWavePasses+0x7b (0x140aa3f0b) 30 Hz ring-locked surface-wave PDE gate.
// Entered with rsp 16-byte aligned and 32-byte shadow space at [rsp+0x00..0x1f], rdi=CWaterSimulation*,
// rsi=gfxContextWrapper*, rbx=field_0x2b1a0, r15=cur%3, r12=(cur+1)%3, r13=(cur+2)%3. Runs pass +0x29 when the
// engine's 30 Hz texture_cursor advanced (or reset/pending), else jumps straight to 0x140aa411b (filter passes
// +0x2a/+0x2b) so filter_targets[0..1] never strobe black and smoothly temporally interpolate at 60-144 fps.
    .p2align 4
ASM_STUB_BEGIN(host_player_water_wave_step_gate_stub)
    push %r8
    push %r9
    sub $0x60, %rsp
    vmovaps %xmm0, 0x20(%rsp)
    vmovaps %xmm1, 0x30(%rsp)
    vmovaps %xmm2, 0x40(%rsp)
    vmovaps %xmm3, 0x50(%rsp)
    mov %rdi, %rcx
    call host_player_water_should_run_wave_pde_dispatch
    vmovaps 0x20(%rsp), %xmm0
    vmovaps 0x30(%rsp), %xmm1
    vmovaps 0x40(%rsp), %xmm2
    vmovaps 0x50(%rsp), %xmm3
    add $0x60, %rsp
    pop %r9
    pop %r8
    test %al, %al
    jz .Lwater_wave_skip_pde
    mov %rbx, %rcx
    call *host_player_water_get_frame_index(%rip)
    mov 0x2b1a8(%rdi), %r14
    mov %eax, %eax
    mov (%rbx,%rax,8), %rbx
    jmp *host_player_water_wave_step_return(%rip)
.Lwater_wave_skip_pde:
    mov $0x90f, %r14d
    mov 0x2d1cc(%rdi), %ebx
    shr $4, %ebx
    mov 0x2d1d0(%rdi), %ebp
    shr $4, %ebp
    jmp *host_player_water_wave_filter_passes(%rip)
ASM_STUB_END(host_player_water_wave_step_gate_stub)

// 8. CWaterSim_DispatchGridScroll+0xe (0x14005a76e) per-buffer incremental cell scroll delta.
// Entered with rsp 16-byte aligned and 0x30 bytes of stack space, rcx=CWaterSimulation*, rdx=gfxContextWrapper*,
// r8=source_texture, r9=state_buffer. Computes incremental (dx, dy) for (sim, state_buffer) so single-buffered
// textures (+0xa8 river_flow, +0xb190 disturber trail) scroll once per actual origin move instead of 2x-4.8x per
// 30 Hz tick. Restores rdx/r8/r9/rsp, outputs r14d=dx and ebx=dy, and resumes at 0x14005a78b.
    .p2align 4
ASM_STUB_BEGIN(host_player_water_grid_scroll_delta_stub)
    push %rdx
    push %r8
    push %r9
    sub $0x68, %rsp
    vmovaps %xmm0, 0x20(%rsp)
    vmovaps %xmm1, 0x30(%rsp)
    vmovaps %xmm2, 0x40(%rsp)
    vmovaps %xmm3, 0x50(%rsp)
    mov %r9, %rdx
    call host_player_water_grid_scroll_delta_dispatch
    vmovaps 0x20(%rsp), %xmm0
    vmovaps 0x30(%rsp), %xmm1
    vmovaps 0x40(%rsp), %xmm2
    vmovaps 0x50(%rsp), %xmm3
    add $0x68, %rsp
    pop %r9
    pop %r8
    pop %rdx
    mov %eax, %r14d
    shr $32, %rax
    mov %eax, %ebx
    jmp *host_player_water_grid_scroll_return(%rip)
ASM_STUB_END(host_player_water_grid_scroll_delta_stub)

// 9. CRenderer_DrawSessionLoading mode-5 PostFX_Draw(-1) wrapper (0x144fd1ef2..0x144fd1f00).
// Entered with RSP 16-byte aligned + >=0x20 shadow space, r15=&TLS->gfx_ctx, ebp=session_mode (5).
// Replays PostFX_Draw(-1) to completion, then captures the finished display target as DLSS-FG HUD-less before
// jumping to loc_144fd1c67 (before loading UI draws).
    .p2align 4
ASM_STUB_BEGIN(host_player_session_loading_postfx_stub)
    movl $-1, %ecx
    call *host_player_session_loading_postfx_draw(%rip)
    movq (%r15), %rcx
    movl %ebp, %edx
    call host_player_session_loading_postfx_post
    jmp *host_player_session_loading_postfx_resume(%rip)
ASM_STUB_END(host_player_session_loading_postfx_stub)

// 10. CRenderer_UpdateLightingFrameState+0x36 (0x1402299e6..0x1402299f5) world-space GI probe cadence normalizer.
// Entered with RSP 16-byte aligned + 0x20 shadow space (caller prologue `sub rsp, 0x28`), replacing three
// consecutive 5-byte calls (CIndirectLightProbes/CIndirectDiffuseLighting/CStochasticReflections_UpdateFrameState).
// Runs CIndirectLightProbes_UpdateFrameState, normalizes primary & irradiance-cache probe budgets to unscaled
// frame time, replays the two adjacent lighting frame-state updates, and resumes at 0x1402299f5.
    .p2align 4
ASM_STUB_BEGIN(host_player_gi_probes_cadence_stub)
    call *host_player_gi_probes_update_frame_state(%rip)
    call host_player_gi_probes_cadence_dispatch
    call *host_player_gi_probes_update_indirect_diffuse(%rip)
    call *host_player_gi_probes_update_stochastic_reflections(%rip)
    jmp *host_player_gi_probes_cadence_return(%rip)
ASM_STUB_END(host_player_gi_probes_cadence_stub)

    ASM_NOTE_GNU_STACK
