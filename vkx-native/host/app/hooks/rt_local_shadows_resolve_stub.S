// Inline stubs for graphics.rt-local-shadows-unpack (CShadowMask_Denoise 0x14142bf50) and
// graphics.rt-local-shadows-bind (CShadowMask_BindGlobalResources 0x1450d09ad).
#include "guest_hook.inc"
#include "os/asm.h"

.text

// Epilogue hook at CShadowMask_Denoise+0x1b20 (0x14142bf50):
// Entered with bpl=secondary_pass (0=primary RT PoissonDisc pass, 1=secondary hair/non-BVH LDS pass), rsi=gfxContext*,
// rsp 16-byte aligned with 0x78 local frame + 8 callee-saved register pushes below.
// When *g_CRtShadows_Enabled != 0 && *g_CShadowMask_TracePairingEnabled == 0 and bpl matches
// (*g_CRtShadows_SecondaryPassEnabled & 1) (running once after CShadowMask_Denoise(1) when the secondary hair pass is
// enabled, or after CShadowMask_Denoise(0) otherwise), invokes host_rt_local_shadows_unpack_dispatch(rsi) to unpack
// Banked[idx] -> TraceResolve (and composite secondary hair/non-BVH shadows when enabled), then runs the exact
// original epilogue and ret.
.p2align 4
ASM_STUB_BEGIN(rt_local_shadows_unpack_stub)
    mov rt_local_shadows_enabled_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_unpack_epilogue
    cmpb $0, (%rax)
    je .Lrt_unpack_epilogue
    mov rt_local_shadows_trace_pairing_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_unpack_epilogue
    cmpb $0, (%rax)
    jne .Lrt_unpack_epilogue
    xor %eax, %eax
    mov rt_local_shadows_secondary_pass_ptr(%rip), %rcx
    test %rcx, %rcx
    jz .Lrt_unpack_cmp_pass
    movzbl (%rcx), %eax
    and $1, %eax
.Lrt_unpack_cmp_pass:
    cmp %al, %bpl
    jne .Lrt_unpack_epilogue
    GUEST_HOOK_ENTER_VOLATILE
    mov %rsi, %rcx
    call host_rt_local_shadows_unpack_dispatch
    GUEST_HOOK_LEAVE_VOLATILE
.Lrt_unpack_epilogue:
    add $0x78, %rsp
    pop %rbx
    pop %rbp
    pop %rdi
    pop %rsi
    pop %r12
    pop %r13
    pop %r14
    pop %r15
    ret
ASM_STUB_END(rt_local_shadows_unpack_stub)

// Bind hook at CShadowMask_BindGlobalResources+0x4d (0x1450d09ad):
// Entered with ZF from `cmp dword ptr [g_CShadowMask_DenoiseHistoryState], 0`,
// r8 = &g_CShadowMask_TraceResolveFormat3ETarget, rax = &g_CShadowMask_BankedFormat3ETargets[idx],
// r15 = g_CShadowMask_BankedFormat2ATargets[idx] (tile map for t231), rdx = gs:[0x58].
// Preserves incoming ZF into stock cmovne r8, rax; if RT local shadows are active
// (*g_CRtShadows_Enabled != 0 && *g_CShadowMask_TracePairingEnabled == 0), keeps r8 pointing to
// TraceResolveFormat3ETarget (t232), and when secondary hair shadows are active (*g_CRtShadows_SecondaryPassEnabled & 1),
// also points r15 at *g_CShadowMask_DenoiseFormat2ATarget (the composited tile map for t231).
// Replays `mov eax, [crt_tls_index]; mov r14, [r8]; mov rax, [rdx+rax*8]` and resumes at 0x1450d09be.
.p2align 4
ASM_STUB_BEGIN(rt_local_shadows_bind_stub)
    mov %r8, %r14
    cmovne %rax, %r8
    mov rt_local_shadows_enabled_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_bind_load
    cmpb $0, (%rax)
    je .Lrt_bind_load
    mov rt_local_shadows_trace_pairing_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_bind_load
    cmpb $0, (%rax)
    jne .Lrt_bind_load
    mov %r14, %r8
    mov rt_local_shadows_secondary_pass_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_bind_load
    testb $1, (%rax)
    jz .Lrt_bind_load
    mov rt_local_shadows_denoise_format2a_ptr(%rip), %rax
    test %rax, %rax
    jz .Lrt_bind_load
    mov (%rax), %rax
    test %rax, %rax
    jz .Lrt_bind_load
    mov %rax, %r15
.Lrt_bind_load:
    mov rt_local_shadows_crt_tls_index_ptr(%rip), %rax
    mov (%rax), %eax
    mov (%r8), %r14
    mov (%rdx, %rax, 8), %rax
    jmp *rt_local_shadows_bind_resume(%rip)
ASM_STUB_END(rt_local_shadows_bind_stub)
