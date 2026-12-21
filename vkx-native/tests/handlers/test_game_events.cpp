// Ported from the shared port's host/app/tests/test_game_events.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Bind the permanent streaming and explicit-writeback sites against stock image bytes.
// Synthetic MS-ABI routines exercise the continuations and check registers, flags, stack and observations.

#include "test_game_events_internal.h"

namespace fs = std::filesystem;
using game_events_test::init_sentinels;
using game_events_test::RangeESuffixSlots;
using game_events_test::read_file;
using game_events_test::RegState;
using game_events_test::xmm_equal;
using host::test::report;

// Synthetic guest runners (written in assembly so we control every single register, XMM, RFLAGS, and RSP exactly).
extern "C" {
void* g_test_adapter = nullptr;
RegState* g_test_out = nullptr;
uint64_t g_test_entry_rsp = 0;
uint64_t g_test_ret_pc = 0;

uint8_t g_test_helper_ret = 0;
uint32_t g_test_helper_calls = 0;
uint32_t g_test_helper_ecx = 0;
uint32_t g_test_helper_edx = 0;
__attribute__((ms_abi)) uint8_t test_release_helper_fn(uint32_t ecx, uint32_t edx) {
    ++g_test_helper_calls;
    g_test_helper_ecx = ecx;
    g_test_helper_edx = edx;
    return g_test_helper_ret;
}

uint64_t g_test_pool_free_va = 0, g_test_pool_free_bytes = 0;

uint64_t g_test_wb_lines = 0;
uint64_t g_test_wb_first_rcx = 0;
uint64_t g_test_wb_rax = 0;

RangeESuffixSlots* g_test_suffix_slots = nullptr;
}

asm(R"(
    .text

// System V test entry. Recreate the guest frame at 0x1403716c1, including the lock call's shadow space.
    .globl test_mip_block
test_mip_block:
    push %rbx
    sub $32, %rsp
    mov %esi, %ebx
    jmp *%rdx
    .globl test_block_resume
test_block_resume:
    setne %al
    movzbl %al, %eax
    add $32, %rsp
    pop %rbx
    ret

// Helper macro to save/restore host callee-saved registers around running a synthetic guest body.
// SysV ABI args: rdi = const RegState* in, rsi = RegState* out, rdx = void* adapter.
.macro HOST_PROLOGUE
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    sub $424, %rsp
    mov %rsi, g_test_out(%rip)
    mov %rdx, g_test_adapter(%rip)
    // Load all 16 XMM sentinels from in->xmm[0..15] (offset 152)
    movups 152(%rdi), %xmm0
    movups 168(%rdi), %xmm1
    movups 184(%rdi), %xmm2
    movups 200(%rdi), %xmm3
    movups 216(%rdi), %xmm4
    movups 232(%rdi), %xmm5
    movups 248(%rdi), %xmm6
    movups 264(%rdi), %xmm7
    movups 280(%rdi), %xmm8
    movups 296(%rdi), %xmm9
    movups 312(%rdi), %xmm10
    movups 328(%rdi), %xmm11
    movups 344(%rdi), %xmm12
    movups 360(%rdi), %xmm13
    movups 376(%rdi), %xmm14
    movups 392(%rdi), %xmm15
    // Load RFLAGS + all GPRs from *in (last: rdi)
    mov 128(%rdi), %rax
    and $0x8d5, %rax
    pushfq
    pop %rcx
    and $-0x8d6, %rcx
    or %rax, %rcx
    push %rcx
    popfq
    mov 0(%rdi), %rax
    mov 8(%rdi), %rbx
    mov 16(%rdi), %rcx
    mov 24(%rdi), %rdx
    mov 32(%rdi), %rsi
    mov 48(%rdi), %rbp
    mov 64(%rdi), %r8
    mov 72(%rdi), %r9
    mov 80(%rdi), %r10
    mov 88(%rdi), %r11
    mov 96(%rdi), %r12
    mov 104(%rdi), %r13
    mov 112(%rdi), %r14
    mov 120(%rdi), %r15
    mov 40(%rdi), %rdi
.endm

// Captures EVERY GPR, RFLAGS, and XMM0..15 into *g_test_out (preserving nothing of guest after), then returns to C++.
.macro CAPTURE_AND_EPILOGUE
    pushfq
    push %rax
    mov g_test_out(%rip), %rax
    mov %rbx, 8(%rax)
    mov %rcx, 16(%rax)
    mov %rdx, 24(%rax)
    mov %rsi, 32(%rax)
    mov %rdi, 40(%rax)
    mov %rbp, 48(%rax)
    mov %r8,  64(%rax)
    mov %r9,  72(%rax)
    mov %r10, 80(%rax)
    mov %r11, 88(%rax)
    mov %r12, 96(%rax)
    mov %r13, 104(%rax)
    mov %r14, 112(%rax)
    mov %r15, 120(%rax)
    movups %xmm0,  152(%rax)
    movups %xmm1,  168(%rax)
    movups %xmm2,  184(%rax)
    movups %xmm3,  200(%rax)
    movups %xmm4,  216(%rax)
    movups %xmm5,  232(%rax)
    movups %xmm6,  248(%rax)
    movups %xmm7,  264(%rax)
    movups %xmm8,  280(%rax)
    movups %xmm9,  296(%rax)
    movups %xmm10, 312(%rax)
    movups %xmm11, 328(%rax)
    movups %xmm12, 344(%rax)
    movups %xmm13, 360(%rax)
    movups %xmm14, 376(%rax)
    movups %xmm15, 392(%rax)
    pop %rcx                  // original rax
    mov %rcx, 0(%rax)
    pop %rcx                  // original rflags
    mov %rcx, 128(%rax)
    mov %rsp, 56(%rax)
    add $424, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.endm

// ---- 1. stream.placed_chunks
    .p2align 4
    .globl test_run_placed_chunks
test_run_placed_chunks:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    call *g_test_adapter(%rip)
    .globl test_placed_after_call
test_placed_after_call:
    CAPTURE_AND_EPILOGUE

    .p2align 4
    .globl test_placed_resume
test_placed_resume:
    // Stock continuation at 0x1450f75ce: je equal_branch; ret
    je 1f
    // Split-base path: record extra0=0 (not taken), preserve all regs/flags, return to caller!
    pushfq
    push %r11
    mov g_test_out(%rip), %r11
    movq $0, 136(%r11)
    pop %r11
    popfq
    ret
1:
    // Equal-base path: record extra0=1 (taken), preserve all regs/flags, return to caller!
    pushfq
    push %r11
    mov g_test_out(%rip), %r11
    movq $1, 136(%r11)
    pop %r11
    popfq
    ret

// ---- 5. stream.pool_free_provenance
    .p2align 4
    .globl test_run_pool_free
test_run_pool_free:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    call *g_test_adapter(%rip)
    .globl test_pool_free_after_call
test_pool_free_after_call:
    CAPTURE_AND_EPILOGUE

    .p2align 4
    .globl test_pool_free_resume
test_pool_free_resume:
    // At 0x144f8f33e: three pushes and 0x20 of locals below the return address. Record that frame (extra1), undo
    // it (restoring rbx, rdi, rsi from where the replay pushed them) and return to the caller.
    pushfq
    push %r11
    push %rax
    mov g_test_out(%rip), %r11
    lea 24(%rsp), %rax
    mov %rax, 144(%r11)
    pop %rax
    pop %r11
    popfq
    lea 0x20(%rsp), %rsp
    pop %rbx
    pop %rdi
    pop %rsi
    ret

// ---- 5b. stream.place_resource
    .p2align 4
    .globl test_run_place_resource
test_run_place_resource:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_place_resource_resume
test_place_resource_resume:
    CAPTURE_AND_EPILOGUE

// ---- 2. stream.release_subpages
    .p2align 4
    .globl test_run_release_subpages
test_run_release_subpages:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    call test_release_callee
    .globl test_release_after_call
test_release_after_call:
    CAPTURE_AND_EPILOGUE

    .p2align 4
test_release_callee:
    // Exact 0x48-byte prologue of memArena_FreeSubpage (0x144f8ef80..87):
    // 5 pushes (40 bytes) + sub $0x20, %rsp (32 bytes) = 0x48 bytes below return PC!
    push %r15
    push %r14
    push %rsi
    push %rdi
    push %rbx
    sub $0x20, %rsp
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_release_resume
test_release_resume:
    // Stock continuation at 0x144f8efc9: jne unmap_branch
    jne 1f
    pushfq
    push %r11
    mov g_test_out(%rip), %r11
    movq $0, 136(%r11)
    pop %r11
    popfq
    jmp 2f
1:
    pushfq
    push %r11
    mov g_test_out(%rip), %r11
    movq $1, 136(%r11)
    pop %r11
    popfq
2:
    // Capture live mid-function registers (before epilogue restores r14/etc.) in extra1=r14
    pushfq
    push %r11
    mov g_test_out(%rip), %r11
    mov %r14, 144(%r11)
    pop %r11
    popfq
    lea 0x20(%rsp), %rsp
    pop %rbx
    pop %rdi
    pop %rsi
    pop %r14
    pop %r15
    ret

// ---- 2b. stream.map_data_post_fixup and stream.release_small_slab (mid-function `jmp` sites)
    .p2align 4
    .globl test_run_jmp_site
test_run_jmp_site:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_jmp_site_resume
test_jmp_site_resume:
    CAPTURE_AND_EPILOGUE

// ---- 3. stream.mip_residency
    .p2align 4
    .globl test_run_mip_residency
test_run_mip_residency:
    HOST_PROLOGUE
    // Simulate 0x1443c4bf0..bf3: 4 pushes (rsp % 16 == 8 on entry to site 0x1443c4d1e)
    sub $8, %rsp
    mov %rsp, g_test_entry_rsp(%rip)
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_mip_resume
test_mip_resume:
    // Verify rsp equals g_test_entry_rsp (store delta in extra0), restore the 8-byte align pad, capture!
    push %r12
    mov %rsp, %r12
    add $8, %r12
    sub g_test_entry_rsp(%rip), %r12
    push %r13
    mov g_test_out(%rip), %r13
    mov %r12, 136(%r13)
    pop %r13
    pop %r12
    add $8, %rsp
    CAPTURE_AND_EPILOGUE

// ---- 4. graphics.explicit_writeback
    .p2align 4
    .globl test_run_explicit_writeback
test_run_explicit_writeback:
    HOST_PROLOGUE
    mov %rsp, g_test_entry_rsp(%rip)
    movq $0, g_test_wb_lines(%rip)
    call *g_test_adapter(%rip)
    .globl test_writeback_after_call
test_writeback_after_call:
    CAPTURE_AND_EPILOGUE

    .p2align 4
    .globl test_writeback_resume
test_writeback_resume:
    // Record entry rcx and rax before stock loop at 0x144e4b680 runs!
    mov %rcx, g_test_wb_first_rcx(%rip)
    mov %rax, g_test_wb_rax(%rip)
1:
    clwb (%rcx)
    incq g_test_wb_lines(%rip)
    add $0x40, %rcx
    cmp %rax, %rcx
    jbe 1b
    ret

// ---- 6. memory.range_e_suffix_redirect (mid-function `jmp` site at 0x140cc85a3)
    .p2align 4
    .globl test_run_range_e_suffix_redirect
test_run_range_e_suffix_redirect:
    mov %rcx, g_test_suffix_slots(%rip)
    HOST_PROLOGUE
    // Seed grcGpuHeap_LayoutRangesDE stack slots [rsp+0x38], [rsp+0x70] (range_e_base), [rsp+0xb0] (range_e_c_off).
    push %rax
    push %rcx
    mov g_test_suffix_slots(%rip), %rcx
    mov 0(%rcx), %rax
    mov %rax, 0x48(%rsp)
    mov 8(%rcx), %rax
    mov %rax, 0x80(%rsp)
    mov 16(%rcx), %rax
    mov %rax, 0xc0(%rsp)
    pop %rcx
    pop %rax
    mov %rsp, g_test_entry_rsp(%rip)
    jmp *g_test_adapter(%rip)

    .p2align 4
    .globl test_range_e_suffix_redirect_resume
test_range_e_suffix_redirect_resume:
    pushfq
    push %rax
    push %rcx
    mov g_test_suffix_slots(%rip), %rcx
    mov 0x50(%rsp), %rax
    mov %rax, 0(%rcx)
    mov 0x88(%rsp), %rax
    mov %rax, 8(%rcx)
    mov 0xc8(%rsp), %rax
    mov %rax, 16(%rcx)
    pop %rcx
    pop %rax
    popfq
    CAPTURE_AND_EPILOGUE
)");

namespace {

void run_core_adapter_checks(const fs::path& patch_dir, const fs::path& game_exe) {
    vkx_test::skipped("event_patches_read_and_bind_uniquely_on_game_image", "binds against the title's exe (vkx_check does)");

    {
        struct Seen {
            uint64_t va = 0;
            uint32_t bytes = 0, calls = 0;
        } seen;
        host::app::GameEventSink sink{};
        sink.ctx = &seen;
        sink.free_mip_block = [](void* ctx, uint64_t va, uint32_t bytes) noexcept {
            auto& record = *static_cast<Seen*>(ctx);
            record.va = va;
            record.bytes = bytes;
            ++record.calls;
        };
        host::app::game_events_set_sink(sink);
        {
            host::app::PatchSite site;
            site.resume = reinterpret_cast<uint64_t>(&test_block_resume);
            std::string unused;
            host::app::game_events_on_free_mip_block_applied(site, unused);
        }
        bool ok = true;
        for (uint32_t bytes : {0x2000u, 0x10000u, 0x18000u, 0x40000u}) {
            const uint64_t va = 0x14001234000ull + bytes;
            const uint32_t slab = test_mip_block(va, bytes, host::app::game_events_free_mip_block_entry());
            ok &= seen.va == va && seen.bytes == bytes && slab == unsigned(bytes < 0x10000 || bytes == 0x18000);
        }
        host::app::game_events_clear_sink();
        report("mip_block_release_observes_guest_address_and_replays_bucket_selection", ok && seen.calls == 4);
    }

    // ---- 2. stream.placed_chunks adapter: split-base & equal-base, registers/flags/stack + value copy
    {
        host::app::game_events_reset_stats();
        uint64_t cpu_base = 0x10000000000ull;
        uint64_t gpu_base = 0x14000000000ull;
        host::app::game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&test_placed_resume), &cpu_base,
                                                           &gpu_base);
        struct __attribute__((packed)) FakeMap {
            uint8_t v, p;
            uint8_t pad[14];
            struct {
                uint64_t src, dst, bytes;
            } e[4];
        } map{};
        map.v = 1;
        map.p = 2;
        map.e[0] = {0x50000000ull, 0x10001000000ull, 0x2000};
        map.e[1] = {0x60000000ull, 0x14002000000ull, 0x3800};
        map.e[2] = {0x60004000ull, 0x14002004000ull, 0x1200};

        RegState in{}, out_split{}, out_eq{};
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(&map);
        test_run_placed_chunks(&in, &out_split, host::app::game_events_placed_chunks_entry());
        const uint64_t split_rsp = g_test_entry_rsp;

        // Equal base: cpu_base == gpu_base
        gpu_base = cpu_base;
        test_run_placed_chunks(&in, &out_eq, host::app::game_events_placed_chunks_entry());
        const uint64_t eq_rsp = g_test_entry_rsp;

        // Clear the map immediately (as the game does) before inspecting stats.
        std::memset(&map, 0, sizeof map);
        const auto st = host::app::game_events_stats();
        int bad_xmm1 = -1, bad_xmm2 = -1;
        const bool regs_split =
            out_split.rax == cpu_base && out_split.extra0 == 0 && ((out_split.rflags & 0x40u) == 0) &&
            out_split.rbx == in.rbx && out_split.rcx == in.rcx && out_split.rdx == in.rdx && out_split.rsi == in.rsi &&
            out_split.rdi == in.rdi && out_split.rbp == in.rbp && out_split.rsp == split_rsp && out_split.r8 == in.r8 &&
            out_split.r9 == in.r9 && out_split.r10 == in.r10 && out_split.r11 == in.r11 && out_split.r12 == in.r12 &&
            out_split.r13 == in.r13 && out_split.r14 == in.r14 && out_split.r15 == in.r15 &&
            xmm_equal(in, out_split, bad_xmm1);
        const bool regs_eq = out_eq.rax == cpu_base && out_eq.extra0 == 1 && ((out_eq.rflags & 0x40u) != 0) &&
                             out_eq.rbx == in.rbx && out_eq.rcx == in.rcx && out_eq.rdx == in.rdx &&
                             out_eq.rsi == in.rsi && out_eq.rdi == in.rdi && out_eq.rbp == in.rbp &&
                             out_eq.rsp == eq_rsp && out_eq.r8 == in.r8 && out_eq.r9 == in.r9 && out_eq.r10 == in.r10 &&
                             out_eq.r11 == in.r11 && out_eq.r12 == in.r12 && out_eq.r13 == in.r13 &&
                             out_eq.r14 == in.r14 && out_eq.r15 == in.r15 && xmm_equal(in, out_eq, bad_xmm2);
        const uint64_t want_ret = reinterpret_cast<uint64_t>(&test_placed_after_call);
        const bool counts_ok = st.placed_calls == 2 && st.placed_calls_with_phys == 2 && st.placed_phys_spans == 4 &&
                               st.placed_phys_bytes == 2 * (0x3800ull + 0x1200ull) && st.placed_virt_spans == 2 &&
                               st.placed_virt_bytes == 2 * 0x2000ull && st.placed_callers.size() == 1 &&
                               st.placed_callers[0].pc == want_ret;
        char d[200];
        std::snprintf(d, sizeof d, "split=%d eq=%d counts=%d calls=%llu bytes=0x%llx xmm=%d/%d", int(regs_split),
                      int(regs_eq), int(counts_ok), static_cast<unsigned long long>(st.placed_calls),
                      static_cast<unsigned long long>(st.placed_phys_bytes), bad_xmm1, bad_xmm2);
        report("placed_chunks_adapter_preserves_regs_flags_stack_and_counts", regs_split && regs_eq && counts_ok, d);
    }

    // ---- 2b. stream.pool_free_provenance adapter: publishes (rcx, rdx) once, preserves every register, flag and xmm,
    //          replays the stock prologue (three pushes, 0x20 of locals, rax = *mem_arena_cpu_base).
    {
        host::app::game_events_reset_stats();
        uint64_t cpu_base = 0x10000000000ull;
        host::app::game_events_bind_pool_free_for_test(reinterpret_cast<uint64_t>(&test_pool_free_resume), &cpu_base);
        host::app::GameEventSink sink;
        sink.pool_free = [](void*, uint64_t va, uint64_t bytes) noexcept {
            g_test_pool_free_va = va;
            g_test_pool_free_bytes = bytes;
        };
        host::app::game_events_set_sink(sink);
        RegState in{}, out{};
        init_sentinels(in);
        in.rcx = cpu_base + 0x1230000ull;
        in.rdx = 0x30000ull;
        test_run_pool_free(&in, &out, host::app::game_events_pool_free_entry());
        host::app::game_events_clear_sink();
        const auto st = host::app::game_events_stats();
        int bad_xmm = -1;
        // The frame the replay built: the return address, three pushes and 0x20 below the caller's rsp.
        const uint64_t want_frame = g_test_entry_rsp - 8 - 24 - 0x20;
        const bool regs = out.rax == cpu_base && out.rbx == in.rbx && out.rcx == in.rcx && out.rdx == in.rdx &&
                          out.rsi == in.rsi && out.rdi == in.rdi && out.rbp == in.rbp && out.r8 == in.r8 &&
                          out.r9 == in.r9 && out.r10 == in.r10 && out.r11 == in.r11 && out.r12 == in.r12 &&
                          out.r13 == in.r13 && out.r14 == in.r14 && out.r15 == in.r15 && out.extra1 == want_frame &&
                          xmm_equal(in, out, bad_xmm); // flags: set by the replayed `sub rsp, 0x20`, as stock
        const bool published = st.pool_free_calls == 1 && st.pool_free_bytes == 0x30000ull &&
                               g_test_pool_free_va == in.rcx && g_test_pool_free_bytes == 0x30000ull;
        char d[160];
        std::snprintf(d, sizeof d, "regs=%d published=%d frame=0x%llx/0x%llx xmm=%d", int(regs), int(published),
                      static_cast<unsigned long long>(out.extra1), static_cast<unsigned long long>(want_frame),
                      bad_xmm);
        report("pool_free_provenance_adapter_publishes_range_and_replays_prologue", regs && published, d);
    }

    // ---- 2c. stream.place_resource adapter: publishes only physical pgResourceMap entries, preserves all regs + xmm,
    //          replays `mov rax, [used]; cmp [peak], rax` so `jae` sees the right carry flag.
    {
        uint64_t used = 0x500000ull;
        uint64_t peak = 0x400000ull; // peak < used => CF=1 so `jae` falls through to update peak
        host::app::game_events_bind_place_resource_for_test(reinterpret_cast<uint64_t>(&test_place_resource_resume),
                                                            &used, &peak);
        struct PlaceRec {
            std::vector<std::pair<uint64_t, uint64_t>> chunks;
        } rec;
        host::app::GameEventSink sink;
        sink.ctx = &rec;
        sink.place_arena_chunk = [](void* ctx, uint64_t va, uint64_t bytes) noexcept {
            static_cast<PlaceRec*>(ctx)->chunks.emplace_back(va, bytes);
        };
        host::app::game_events_set_sink(sink);
        alignas(16) uint8_t map[0x10 + 3 * 0x18]{};
        map[0] = 1; // 1 virtual chunk (must NOT be published)
        map[1] = 2; // 2 physical chunks (MUST be published)
        auto set_entry = [&](size_t idx, uint64_t va, uint64_t sz) {
            std::memcpy(map + 0x10 + idx * 0x18 + 0x08, &va, 8);
            std::memcpy(map + 0x10 + idx * 0x18 + 0x10, &sz, 8);
        };
        set_entry(0, 0x10000010000ull, 0x20000ull); // virtual
        set_entry(1, 0x10000100000ull, 0x18000ull); // physical ArenaChunk
        set_entry(2, 0x10000200000ull, 0x04000ull); // physical SubpagePage

        RegState in{}, out{};
        init_sentinels(in);
        in.rsi = reinterpret_cast<uint64_t>(map);
        test_run_place_resource(&in, &out, host::app::game_events_place_resource_entry());
        host::app::game_events_clear_sink();
        int bad_xmm = -1;
        const bool regs = out.rax == used && out.rbx == in.rbx && out.rcx == in.rcx && out.rdx == in.rdx &&
                          out.rsi == in.rsi && out.rdi == in.rdi && out.rbp == in.rbp && out.r8 == in.r8 &&
                          out.r9 == in.r9 && out.r10 == in.r10 && out.r11 == in.r11 && out.r12 == in.r12 &&
                          out.r13 == in.r13 && out.r14 == in.r14 && out.r15 == in.r15 && out.rsp == g_test_entry_rsp &&
                          ((out.rflags & 1ull) == 1ull) && xmm_equal(in, out, bad_xmm);
        const bool chunks_ok = rec.chunks.size() == 2 && rec.chunks[0].first == 0x10000100000ull &&
                               rec.chunks[0].second == 0x18000ull && rec.chunks[1].first == 0x10000200000ull &&
                               rec.chunks[1].second == 0x04000ull;
        report("place_resource_adapter_publishes_physical_chunks_and_replays_cmp", regs && chunks_ok);
    }

    // ---- 3. stream.release_subpages adapter: al==0 and al!=0, helper called once, regs/flags/stack preserved
    {
        host::app::game_events_reset_stats();
        host::app::game_events_bind_release_subpages_for_test(reinterpret_cast<uint64_t>(&test_release_resume),
                                                              reinterpret_cast<uint64_t>(&test_release_helper_fn));
        RegState in{}, out0{}, out1{};
        init_sentinels(in);
        in.r15 = 0x10000000000ull; // mem_arena_cpu_base
        in.rdi = 0x00012345000ull; // byte offset from r15 (page index = 0x12345)
        in.r14 = in.rdi;
        in.rsi = 3; // 3 * 4 KiB = 0x3000 bytes
        in.rdx = 3;

        g_test_helper_calls = 0;
        g_test_helper_ret = 0;
        test_run_release_subpages(&in, &out0, host::app::game_events_release_subpages_entry());
        const uint64_t rsp0 = g_test_entry_rsp;
        const bool call0_ok = g_test_helper_calls == 1 && g_test_helper_ecx == 0x12345u && g_test_helper_edx == 3u &&
                              out0.extra0 == 0 && out0.extra1 == 0x12345ull && ((out0.rflags & 0x40u) != 0);

        g_test_helper_ret = 1;
        test_run_release_subpages(&in, &out1, host::app::game_events_release_subpages_entry());
        const uint64_t rsp1 = g_test_entry_rsp;
        const bool call1_ok = g_test_helper_calls == 2 && g_test_helper_ecx == 0x12345u && g_test_helper_edx == 3u &&
                              out1.extra0 == 1 && out1.extra1 == 0x12345ull && ((out1.rflags & 0x40u) == 0);

        int bad_xmm0 = -1, bad_xmm1 = -1;
        // Callee-saved registers (rbx, rbp, rsi, rdi, r12..r15) and XMM6..15 & RSP must survive across callee.
        const bool regs_ok = out0.rbx == in.rbx && out0.rbp == in.rbp && out0.rsi == in.rsi && out0.rdi == in.rdi &&
                             out0.r12 == in.r12 && out0.r13 == in.r13 && out0.r14 == in.r14 && out0.r15 == in.r15 &&
                             out0.rsp == rsp0 && out1.rbx == in.rbx && out1.rbp == in.rbp && out1.rsi == in.rsi &&
                             out1.rdi == in.rdi && out1.r12 == in.r12 && out1.r13 == in.r13 && out1.r14 == in.r14 &&
                             out1.r15 == in.r15 && out1.rsp == rsp1 && xmm_equal(in, out0, bad_xmm0) &&
                             xmm_equal(in, out1, bad_xmm1);
        const auto st = host::app::game_events_stats();
        const uint64_t want_ret = reinterpret_cast<uint64_t>(&test_release_after_call);
        const bool counts_ok = st.release_calls == 2 && st.release_pages_4k == 6 && st.release_bytes == 0x6000ull &&
                               st.release_callers.size() == 1 && st.release_callers[0].pc == want_ret;
        char d[200];
        std::snprintf(d, sizeof d, "call0=%d call1=%d regs=%d counts=%d helper=%u xmm=%d/%d", int(call0_ok),
                      int(call1_ok), int(regs_ok), int(counts_ok), g_test_helper_calls, bad_xmm0, bad_xmm1);
        report("release_subpages_adapter_preserves_regs_flags_stack_and_helper",
               call0_ok && call1_ok && regs_ok && counts_ok, d);
    }

    // ---- 3b. stream.map_data_post_fixup: MapDataStore's physical spans wait for its fixups on the calling thread;
    // the adapter publishes them once with a newer seq and replays its four register moves; a placement whose fixups
    // site was not reached is published before the thread's next placement; other callers publish at once.
    {
        struct Pub {
            uint64_t va, bytes, pc, seq;
            size_t n;
        };
        static std::vector<Pub> pubs;
        pubs.clear();
        host::app::GameEventSink sink{};
        sink.publish_placed = [](void*, const host::app::GameEventSpan* sp, size_t n,
                                 host::gfx::memory::EventTrackPolicy, const char*, uint64_t pc,
                                 uint64_t seq) noexcept { pubs.push_back({sp[0].cpu_va, sp[0].bytes, pc, seq, n}); };
        host::app::game_events_set_sink(sink);
        host::app::game_events_reset_stats();
        constexpr uint64_t kStorePc = 0x1404659f2ull, kOtherPc = 0x14054bcdcull;
        host::app::game_events_bind_map_data_post_fixup_for_test(reinterpret_cast<uint64_t>(&test_jmp_site_resume),
                                                                 kStorePc);
        const bool getter_bound_ok = (host::app::game_events_map_data_placed_return() == kStorePc);
        struct __attribute__((packed)) FakeMap {
            uint8_t v, p;
            uint8_t pad[14];
            struct {
                uint64_t src, dst, bytes;
            } e[2];
        } map{};
        map.v = 0;
        map.p = 2;
        map.e[0] = {0x60000000ull, 0x10002000000ull, 0x1800};
        map.e[1] = {0x60004000ull, 0x10002004000ull, 0x300};

        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kStorePc);
        const bool held = pubs.empty();
        const uint64_t seq_before = host::gfx::memory::next_event_seq();
        std::memset(&map, 0, sizeof map); // 0x1404659f8 clears the map; the held values must not depend on it

        uint32_t word[4] = {0, 0, 0xc0ffee11u, 0};
        RegState in{}, out{};
        init_sentinels(in);
        in.rdi = reinterpret_cast<uint64_t>(word);
        in.rsi = 0xfeedface00000007ull;
        test_run_jmp_site(&in, &out, host::app::game_events_map_data_post_fixup_entry());
        const uint64_t rsp = g_test_entry_rsp;
        const bool flushed = pubs.size() == 1 && pubs[0].va == 0x10002000000ull && pubs[0].bytes == 0x1800 &&
                             pubs[0].n == 2 && pubs[0].pc == kStorePc && pubs[0].seq > seq_before;
        int bad_xmm = -1;
        const bool regs_ok = out.rcx == 0xc0ffee11ull && out.rdi == rsp + 0x2c && out.rdx == out.rdi && out.r8 == 7 &&
                             out.rsp == rsp && out.rax == in.rax && out.rbx == in.rbx && out.rsi == in.rsi &&
                             out.rbp == in.rbp && out.r9 == in.r9 && out.r10 == in.r10 && out.r11 == in.r11 &&
                             out.r12 == in.r12 && out.r13 == in.r13 && out.r14 == in.r14 && out.r15 == in.r15 &&
                             (out.rflags & 0x8d5u) == in.rflags && xmm_equal(in, out, bad_xmm);
        // Nothing held: the adapter publishes nothing.
        test_run_jmp_site(&in, &out, host::app::game_events_map_data_post_fixup_entry());
        const bool idle = pubs.size() == 1;

        // Fixups not reached: the held placement goes out first, then the next caller's at once.
        map.p = 2;
        map.e[0] = {0x60000000ull, 0x10003000000ull, 0x1000};
        map.e[1] = {0x60004000ull, 0x10003004000ull, 0x100};
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kStorePc);
        map.e[0].dst = 0x10004000000ull;
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kOtherPc);
        const bool late = pubs.size() == 3 && pubs[1].va == 0x10003000000ull && pubs[1].pc == kStorePc &&
                          pubs[2].va == 0x10004000000ull && pubs[2].pc == kOtherPc && pubs[1].seq < pubs[2].seq;
        const auto st = host::app::game_events_stats();
        const bool counts = st.map_data_held == 2 && st.map_data_late_flush == 1 && st.map_data_applied;

        // Unbound (patch not applied): nothing is held.
        host::app::game_events_bind_map_data_post_fixup_for_test(0, 0);
        const bool getter_unbound_ok = (host::app::game_events_map_data_placed_return() == 0);
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kStorePc);
        const bool unbound = pubs.size() == 4 && getter_bound_ok && getter_unbound_ok;
        host::app::game_events_clear_sink();
        char d[200];
        std::snprintf(d, sizeof d, "held=%d flushed=%d regs=%d idle=%d late=%d counts=%d unbound=%d pubs=%zu xmm=%d",
                      int(held), int(flushed), int(regs_ok), int(idle), int(late), int(counts), int(unbound),
                      pubs.size(), bad_xmm);
        report("map_data_post_fixup_holds_spans_until_fixups_and_preserves_state",
               held && flushed && regs_ok && idle && late && counts && unbound, d);
    }

    // ---- 3b'. stream.map_types_post_fixup (0x144e8b2b4 -> 0x144e8b332, lea rdi,[rsp+0x24]) and
    //           stream.meta_data_post_fixup (0x142221586 -> 0x142221646, lea rdi,[rsp+0x38]):
    //           sibling stores calling fwMapDataStore_ApplyFixups after WritebackPhysical hold physical spans
    //           until their respective post-fixup convergence sites, preserve guest state, and stay no-op when
    //           nothing is held (e.g. MetaDataStore raw-file parser path).
    {
        struct Pub {
            uint64_t va, bytes, pc, seq;
            size_t n;
        };
        static std::vector<Pub> pubs;
        pubs.clear();
        host::app::GameEventSink sink{};
        sink.publish_placed = [](void*, const host::app::GameEventSpan* sp, size_t n,
                                 host::gfx::memory::EventTrackPolicy, const char*, uint64_t pc,
                                 uint64_t seq) noexcept { pubs.push_back({sp[0].cpu_va, sp[0].bytes, pc, seq, n}); };
        host::app::game_events_set_sink(sink);
        host::app::game_events_reset_stats();

        constexpr uint64_t kMapTypesPc = 0x144e8b2b4ull;
        constexpr uint64_t kMetaDataPc = 0x142221586ull;
        host::app::game_events_bind_map_types_post_fixup_for_test(reinterpret_cast<uint64_t>(&test_jmp_site_resume),
                                                                  kMapTypesPc);
        host::app::game_events_bind_meta_data_post_fixup_for_test(reinterpret_cast<uint64_t>(&test_jmp_site_resume),
                                                                  kMetaDataPc);

        struct __attribute__((packed)) FakeMap {
            uint8_t v, p;
            uint8_t pad[14];
            struct {
                uint64_t src, dst, bytes;
            } e[1];
        } map{};
        uint32_t word[4] = {0, 0, 0x13572468u, 0};

        auto run_case = [&](uint64_t store_pc, uint64_t va, uint64_t bytes, void* entry, uint64_t rsp_off,
                            uint32_t esi_lo) -> bool {
            const size_t before_n = pubs.size();
            map.v = 0;
            map.p = 1;
            map.e[0] = {0x60000000ull, va, bytes};
            host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), store_pc);
            if (pubs.size() != before_n)
                return false; // must be held until post-fixup site
            const uint64_t seq_before = host::gfx::memory::next_event_seq();
            std::memset(&map, 0, sizeof map); // guest clears map header before fixups

            RegState in{}, out{};
            init_sentinels(in);
            in.rdi = reinterpret_cast<uint64_t>(word);
            in.rsi = 0xdeadbeef00000000ull | esi_lo;
            test_run_jmp_site(&in, &out, entry);
            const uint64_t rsp = g_test_entry_rsp;
            int bad_xmm = -1;
            const bool flushed = pubs.size() == before_n + 1 && pubs.back().va == va && pubs.back().bytes == bytes &&
                                 pubs.back().n == 1 && pubs.back().pc == store_pc && pubs.back().seq > seq_before;
            const bool regs_ok = out.rcx == 0x13572468ull && out.rdi == rsp + rsp_off && out.rdx == out.rdi &&
                                 out.r8 == esi_lo && out.rsp == rsp && out.rax == in.rax && out.rbx == in.rbx &&
                                 out.rsi == in.rsi && out.rbp == in.rbp && out.r9 == in.r9 && out.r10 == in.r10 &&
                                 out.r11 == in.r11 && out.r12 == in.r12 && out.r13 == in.r13 && out.r14 == in.r14 &&
                                 out.r15 == in.r15 && (out.rflags & 0x8d5u) == in.rflags && xmm_equal(in, out, bad_xmm);
            // Second hit with nothing held (e.g. raw-file branch): must publish nothing.
            test_run_jmp_site(&in, &out, entry);
            const bool idle_ok = pubs.size() == before_n + 1;
            return flushed && regs_ok && idle_ok;
        };

        const bool mt_ok = run_case(kMapTypesPc, 0x10006000000ull, 0x1400,
                                    host::app::game_events_map_types_post_fixup_entry(), 0x24, 0x19u);
        const bool md_ok = run_case(kMetaDataPc, 0x10007000000ull, 0x2800,
                                    host::app::game_events_meta_data_post_fixup_entry(), 0x38, 0x2au);

        // Cross-store isolation: MetaDataStore's raw-file post-fixup hit must NOT flush a held MapTypes span.
        map.v = 0;
        map.p = 1;
        map.e[0] = {0x60000000ull, 0x10007500000ull, 0x900};
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kMapTypesPc);
        RegState x_in{}, x_out{};
        init_sentinels(x_in);
        x_in.rdi = reinterpret_cast<uint64_t>(word);
        x_in.rsi = 0x11u;
        test_run_jmp_site(&x_in, &x_out, host::app::game_events_meta_data_post_fixup_entry());
        const bool mismatch_held_ok = pubs.size() == 2;
        test_run_jmp_site(&x_in, &x_out, host::app::game_events_map_types_post_fixup_entry());
        const bool mismatch_then_match_ok = pubs.size() == 3 && pubs.back().va == 0x10007500000ull;

        const auto st = host::app::game_events_stats();
        const bool stats_ok =
            st.map_types_applied && st.meta_data_applied && st.map_data_held == 3 && st.map_data_late_flush == 0;

        // Unbound: neither store holds spans.
        host::app::game_events_bind_map_types_post_fixup_for_test(0, 0);
        host::app::game_events_bind_meta_data_post_fixup_for_test(0, 0);
        map.p = 1;
        map.e[0] = {0x60000000ull, 0x10008000000ull, 0x800};
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kMapTypesPc);
        host_ge_on_placed_chunks(reinterpret_cast<const uint8_t*>(&map), kMetaDataPc);
        const bool unbound_ok = pubs.size() == 5;
        host::app::game_events_clear_sink();
        char d[160];
        std::snprintf(d, sizeof d, "map_types=%d meta_data=%d iso=%d/%d stats=%d unbound=%d pubs=%zu", int(mt_ok),
                      int(md_ok), int(mismatch_held_ok), int(mismatch_then_match_ok), int(stats_ok), int(unbound_ok),
                      pubs.size());
        report("map_types_and_meta_data_post_fixup_hold_spans_until_fixups_and_preserve_state",
               mt_ok && md_ok && mismatch_held_ok && mismatch_then_match_ok && stats_ok && unbound_ok, d);
    }

    // ---- 3c. stream.release_small_slab: physical entries (R14 >= RAX) retire [RCX, RCX + R9); virtual ones retire
    // nothing; the replayed cmov selects the size and stores it at rdi+0xbc20 with the stock flags.
    {
        struct Ret {
            uint64_t va, bytes, seq;
        };
        static std::vector<Ret> rets;
        rets.clear();
        host::app::GameEventSink sink{};
        sink.retire_subpages = [](void*, uint64_t va, uint64_t bytes, uint64_t seq) noexcept {
            rets.push_back({va, bytes, seq});
        };
        host::app::game_events_set_sink(sink);
        host::app::game_events_reset_stats();
        host::app::game_events_bind_release_small_slab_for_test(reinterpret_cast<uint64_t>(&test_jmp_site_resume));
        static uint64_t alloc_ctx[0xbc30 / 8];
        auto run = [&](uint64_t r14, uint64_t rax, RegState& in, RegState& out) {
            init_sentinels(in);
            in.rdi = reinterpret_cast<uint64_t>(alloc_ctx);
            in.r14 = r14;
            in.rax = rax;
            in.rcx = 0x10005000300ull;
            in.rdx = 0x2a0; // (0x291 + 0xf) & 0x1ff0
            in.r9 = 0x300;  // (0x291 + 0xff) & 0x1f00
            alloc_ctx[0xbc20 / 8] = 0;
            test_run_jmp_site(&in, &out, host::app::game_events_release_small_slab_entry());
        };
        RegState in_p{}, out_p{}, in_v{}, out_v{};
        run(5, 2, in_p, out_p);
        const uint64_t rsp_p = g_test_entry_rsp;
        const uint64_t stored_p = alloc_ctx[0xbc20 / 8];
        const bool phys_ok = rets.size() == 1 && rets[0].va == 0x10005000300ull && rets[0].bytes == 0x300 &&
                             out_p.rdx == 0x300 && stored_p == 0x300 && (out_p.rflags & 0x41u) == 0;
        run(1, 2, in_v, out_v);
        const uint64_t rsp_v = g_test_entry_rsp;
        const uint64_t stored_v = alloc_ctx[0xbc20 / 8];
        const bool virt_ok =
            rets.size() == 1 && out_v.rdx == 0x2a0 && stored_v == 0x2a0 && (out_v.rflags & 0x41u) == 0x1u;
        int bad0 = -1, bad1 = -1;
        auto same = [](const RegState& in, const RegState& out, uint64_t rsp) {
            return out.rax == in.rax && out.rbx == in.rbx && out.rcx == in.rcx && out.rsi == in.rsi &&
                   out.rdi == in.rdi && out.rbp == in.rbp && out.rsp == rsp && out.r8 == in.r8 && out.r9 == in.r9 &&
                   out.r10 == in.r10 && out.r11 == in.r11 && out.r12 == in.r12 && out.r13 == in.r13 &&
                   out.r14 == in.r14 && out.r15 == in.r15;
        };
        const bool regs_ok = same(in_p, out_p, rsp_p) && same(in_v, out_v, rsp_v) && xmm_equal(in_p, out_p, bad0) &&
                             xmm_equal(in_v, out_v, bad1);
        const auto st = host::app::game_events_stats();
        const bool counts = st.small_slab_calls == 1 && st.small_slab_bytes == 0x300 && st.small_slab_applied;
        host::app::game_events_clear_sink();
        char d[200];
        std::snprintf(d, sizeof d, "phys=%d virt=%d regs=%d counts=%d retires=%zu xmm=%d/%d", int(phys_ok),
                      int(virt_ok), int(regs_ok), int(counts), rets.size(), bad0, bad1);
        report("release_small_slab_retires_physical_chunks_and_replays_size_select",
               phys_ok && virt_ok && regs_ok && counts, d);
    }

    // ---- 4. stream.mip_residency adapter: status-only & backing-swap, replays r8/r11 math, preserves rest
    {
        host::app::game_events_reset_stats();
        host::app::game_events_bind_mip_residency_for_test(reinterpret_cast<uint64_t>(&test_mip_resume));
        alignas(16) uint8_t handle[16]{};
        const uint32_t h0 = 0xabcd0123u; // layout_idx = 0x123
        const uint16_t h6 = 42u;
        std::memcpy(handle, &h0, 4);
        std::memcpy(handle + 6, &h6, 2);

        alignas(16) uint8_t work[16]{};
        const uint64_t tag = (5ull << 61) | 2ull;
        uint64_t old_backing = 0x14009900000ull;
        std::memcpy(work, &tag, 8);
        std::memcpy(work + 8, &old_backing, 8);

        alignas(16) uint8_t resource[0x30]{};
        const uint32_t swap_kib = 64u;
        const uint16_t swap_unit = 0x5400u; // low 12 bits = 0x400 (1 KiB unit), high bits are flags
        const uint64_t res_va = 0x1400aa00000ull;
        std::memcpy(resource + 8, &swap_kib, 4);
        std::memcpy(resource + 0xc, &swap_unit, 2);
        std::memcpy(resource + 0x18, &res_va, 8);

        alignas(16) uint8_t entry[16]{};
        entry[0xc] = 5;
        entry[0xe] = 5;

        RegState in{}, out_swap{}, out_status{};
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(handle);
        in.rdx = reinterpret_cast<uint64_t>(work);
        in.r8 = reinterpret_cast<uint64_t>(resource);
        in.rax = reinterpret_cast<uint64_t>(entry);

        test_run_mip_residency(&in, &out_swap, host::app::game_events_mip_residency_entry());
        old_backing = 0;
        std::memcpy(work + 8, &old_backing, 8);
        // Status-only texture using 1-byte units (unit_word & 0xfff == 1): 8192 bytes, NOT 8192 KiB.
        const uint32_t status_bytes_raw = 8192u;
        const uint16_t status_unit = 0x9001u;
        std::memcpy(resource + 8, &status_bytes_raw, 4);
        std::memcpy(resource + 0xc, &status_unit, 2);
        test_run_mip_residency(&in, &out_status, host::app::game_events_mip_residency_entry());

        int bad_xmm0 = -1, bad_xmm1 = -1;
        auto check_out = [&](const RegState& o, int& bx) {
            return o.extra0 == 0 && o.r8 == 0x123ull && o.r11 == 0x123ull * 0x38ull && o.rax == in.rax &&
                   o.rbx == in.rbx && o.rcx == in.rcx && o.rdx == in.rdx && o.rsi == in.rsi && o.rdi == in.rdi &&
                   o.rbp == in.rbp && o.r9 == in.r9 && o.r10 == in.r10 && o.r12 == in.r12 && o.r13 == in.r13 &&
                   o.r14 == in.r14 && o.r15 == in.r15 && xmm_equal(in, o, bx);
        };
        const bool ok_swap = check_out(out_swap, bad_xmm0);
        const bool ok_status = check_out(out_status, bad_xmm1);
        const auto st = host::app::game_events_stats();
        const bool counts_ok = st.mip_calls == 2 && st.mip_backing_swaps == 1 && st.mip_status_only == 1 &&
                               st.mip_swap_bytes == (64ull << 10) && st.mip_status_bytes == 8192ull &&
                               st.mip_bytes == (64ull << 10) + 8192ull;
        char d[200];
        std::snprintf(d, sizeof d, "swap=%d status=%d counts=%d bytes=%llu/%llu xmm=%d/%d", int(ok_swap),
                      int(ok_status), int(counts_ok), static_cast<unsigned long long>(st.mip_swap_bytes),
                      static_cast<unsigned long long>(st.mip_status_bytes), bad_xmm0, bad_xmm1);
        report("mip_residency_adapter_preserves_regs_stack_and_replays_math", ok_swap && ok_status && counts_ok, d);
    }

    // ---- 5. graphics.explicit_writeback adapter: multi-line & zero-size, preserves regs/stack + stock clwb loop
    {
        host::app::game_events_reset_stats();
        host::app::game_events_bind_explicit_writeback_for_test(reinterpret_cast<uint64_t>(&test_writeback_resume));
        alignas(64) uint8_t buf[512]{};
        const uint64_t base = reinterpret_cast<uint64_t>(buf);

        RegState in{}, out_nz{}, out_z{};
        init_sentinels(in);
        // Unaligned 150-byte span starting at +17 -> inclusive end +166 -> covers lines +0, +64, +128 (3 clwb lines)
        in.rcx = base + 17;
        in.rdx = 150;
        test_run_explicit_writeback(&in, &out_nz, host::app::game_events_explicit_writeback_entry());
        const uint64_t rsp_nz = g_test_entry_rsp;
        const bool nz_ok = g_test_wb_first_rcx == base && g_test_wb_rax == base + 17 + 150 - 1 &&
                           g_test_wb_lines == 3 && out_nz.rax == g_test_wb_rax && out_nz.rcx == base + 192 &&
                           out_nz.rsp == rsp_nz;

        // Zero-size request (rcx = base + 64, rdx = 0): stock computes rax = base + 63, executes 1 clwb at base+64
        in.rcx = base + 64;
        in.rdx = 0;
        test_run_explicit_writeback(&in, &out_z, host::app::game_events_explicit_writeback_entry());
        const uint64_t rsp_z = g_test_entry_rsp;
        const bool z_ok = g_test_wb_first_rcx == base + 64 && g_test_wb_rax == base + 63 && g_test_wb_lines == 1 &&
                          out_z.rax == base + 63 && out_z.rcx == base + 128 && out_z.rsp == rsp_z;

        int bad_xmm0 = -1, bad_xmm1 = -1;
        auto check_untouched = [&](const RegState& o, int& bx) {
            return o.rbx == in.rbx && o.rsi == in.rsi && o.rdi == in.rdi && o.rbp == in.rbp && o.r8 == in.r8 &&
                   o.r9 == in.r9 && o.r10 == in.r10 && o.r11 == in.r11 && o.r12 == in.r12 && o.r13 == in.r13 &&
                   o.r14 == in.r14 && o.r15 == in.r15 && xmm_equal(in, o, bx);
        };
        const bool regs_ok = check_untouched(out_nz, bad_xmm0) && check_untouched(out_z, bad_xmm1);
        const auto st = host::app::game_events_stats();
        const uint64_t want_ret = reinterpret_cast<uint64_t>(&test_writeback_after_call);
        const bool counts_ok = st.writeback_calls == 2 && st.writeback_zero_size == 1 && st.writeback_bytes == 150 &&
                               st.writeback_callers.size() == 1 && st.writeback_callers[0].pc == want_ret;
        char d[200];
        std::snprintf(d, sizeof d, "nz=%d z=%d regs=%d counts=%d lines_z=%llu xmm=%d/%d", int(nz_ok), int(z_ok),
                      int(regs_ok), int(counts_ok), static_cast<unsigned long long>(g_test_wb_lines), bad_xmm0,
                      bad_xmm1);
        report("explicit_writeback_adapter_preserves_regs_stack_and_zero_size", nz_ok && z_ok && regs_ok && counts_ok,
               d);
    }
}

} // namespace

int main(int argc, char** argv) {
    const fs::path patch_dir = argc > 1 ? fs::path(argv[1]) : fs::path("native/host/patch/patches");
    const fs::path game_exe = argc > 2 ? fs::path(argv[2]) : fs::path();

    run_core_adapter_checks(patch_dir, game_exe);
    game_events_test::run_sink_and_arena_checks(patch_dir, game_exe);
    game_events_test::run_descriptor_and_streaming_checks(patch_dir);
    game_events_test::run_checking_and_suffix_checks(patch_dir, game_exe);
    game_events_test::run_slot2_demand_checks(patch_dir, game_exe);

    return host::test::failures() ? 1 : 0;
}
