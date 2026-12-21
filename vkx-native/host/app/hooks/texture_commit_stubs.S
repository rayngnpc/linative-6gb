// Assembly stubs for the Phase-1 non-streamed texture commit observation patches
// (texture_commit_hooks.h):
//   H1: graphics.texture_place_commit   (grcTexture_PlaceFromResource, 0x14032514e..0x14032515f, 17 B)
//   H2: graphics.texture_create_commit  (grcTexture_Create, 0x14034c001..0x14034c013, 18 B)
//   H4: graphics.texture_release_commit (grcTexture_ReleaseBacking, 0x144fb0479..0x144fb0489, 16 B)
//
// None of the three sites hold live YMM/ZMM state (H1 and H2 are immediately after MS-ABI calls;
// H4 is in a non-SIMD function prologue), so GUEST_HOOK_ENTER_VOLATILE / _LEAVE_VOLATILE preserves
// all live guest state cleanly.
#include "os/asm.h"
#include "guest_hook.inc"

    .text

    // H1: graphics.texture_place_commit (grcTexture_PlaceFromResource, 0x14032514e..0x14032515f, 17 B).
    // Entry: rsi = grcTexture*.
    // Replays: mov rcx,[rsi+0x28]; call grcTextureView_PlaceFromResource; mov rax,[rsi+0x28]; movzx ecx,byte [rsi+0x3e].
    .p2align 4
ASM_STUB_BEGIN(host_tex_place_commit_stub)
    GUEST_HOOK_ENTER_VOLATILE
    mov %rsi, %rcx
    call host_tex_commit_on_place
    GUEST_HOOK_LEAVE_VOLATILE
    mov 0x28(%rsi), %rcx
    call *host_tex_place_view_fn(%rip)
    mov 0x28(%rsi), %rax
    movzbl 0x3e(%rsi), %ecx
    jmp *host_tex_place_commit_resume(%rip)
    ASM_STUB_END(host_tex_place_commit_stub)

    // H2: graphics.texture_create_commit (grcTexture_Create, 0x14034c001..0x14034c013, 18 B).
    // Entry: al = CreateWithMemory success, rsi = grcTexture*, r13 = gfxResourceInit*, ebp = bind_flags.
    // Replays: test al,al; je fail_target; test bpl,8; je no_srv_target.
    .p2align 4
ASM_STUB_BEGIN(host_tex_create_commit_stub)
    test %al, %al
    je 1f
    GUEST_HOOK_ENTER_VOLATILE
    mov %rsi, %rcx
    mov %r13, %rdx
    mov %ebp, %r8d
    call host_tex_commit_on_create
    GUEST_HOOK_LEAVE_VOLATILE
    test $8, %bpl
    je 2f
    jmp *host_tex_create_commit_resume(%rip)
1:
    jmp *host_tex_create_commit_fail(%rip)
2:
    jmp *host_tex_create_commit_no_srv(%rip)
    ASM_STUB_END(host_tex_create_commit_stub)

    // H4: graphics.texture_release_commit (grcTexture_ReleaseBacking, 0x144fb0479..0x144fb0489, 16 B).
    // Entry: rsi = grcTexture*.
    // Replays: mov rax,[rsi+0x20]; mov [rsp+0x28],rax; movzx ecx,word [rsi+0x10]; test cl,4.
    .p2align 4
ASM_STUB_BEGIN(host_tex_release_commit_stub)
    GUEST_HOOK_ENTER_VOLATILE
    mov %rsi, %rcx
    call host_tex_commit_on_release
    GUEST_HOOK_LEAVE_VOLATILE
    mov 0x20(%rsi), %rax
    mov %rax, 0x28(%rsp)
    movzwl 0x10(%rsi), %ecx
    test $4, %cl
    jmp *host_tex_release_commit_resume(%rip)
    ASM_STUB_END(host_tex_release_commit_stub)

ASM_NOTE_GNU_STACK
