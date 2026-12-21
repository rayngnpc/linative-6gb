// memory.slot2_pipeline_cache_cpu_only (P5): reached by a jump at 0x14248ee56 in gfxPipelineCache_Load+0xde6, in place
// of `mov edx, 0x100; vzeroupper; call 0x14221ad20 (grcGpuHeap_AllocPool2); mov [rsi + 0x50], rax`. `ecx` already holds
// the code-section size from [rsi + 0x5b4] and `rsp` is 16-byte aligned with shadow space below it.

#include "os/asm.h"

    .text

    .p2align 4
ASM_STUB_BEGIN(host_slot2_pipeline_cache_stub)
    mov $0x100, %edx
    vzeroupper
    call host_slot2_on_pipeline_cache_alloc
    mov %rax, 0x50(%rsi)
    jmp *host_slot2_pipeline_cache_resume(%rip)
    ASM_STUB_END(host_slot2_pipeline_cache_stub)

    .p2align 4
ASM_STUB_BEGIN(host_slot2_texture_tiled_stub)
    shr $3, %cl
    and $3, %dl
    and $3, %cl
    call host_slot2_on_texture_alloc
    jmp *host_slot2_texture_tiled_resume(%rip)
    ASM_STUB_END(host_slot2_texture_tiled_stub)

    .p2align 4
ASM_STUB_BEGIN(host_slot2_texture_placed_stub)
    shr $3, %cl
    and $3, %dl
    and $3, %cl
    call host_slot2_on_texture_alloc
    jmp *host_slot2_texture_placed_resume(%rip)
    ASM_STUB_END(host_slot2_texture_placed_stub)

    .p2align 4
ASM_STUB_BEGIN(host_slot2_shadow_alias_stub)
    lea -1(%r13, %rdx, 1), %eax
    and %eax, %ebp
    mov %rbp, %rcx
    call host_slot2_on_shadow_alias_alloc
    jmp *host_slot2_shadow_alias_resume(%rip)
    ASM_STUB_END(host_slot2_shadow_alias_stub)

    .p2align 4
ASM_STUB_BEGIN(host_slot2_shadow_alias_alt_stub)
    lea -1(%r13, %rdx, 1), %eax
    and %eax, %ebp
    mov %rbp, %rcx
    call host_slot2_on_shadow_alias_alloc
    jmp *host_slot2_shadow_alias_alt_resume(%rip)
    ASM_STUB_END(host_slot2_shadow_alias_alt_stub)

ASM_NOTE_GNU_STACK
