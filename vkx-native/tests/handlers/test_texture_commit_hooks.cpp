// Ported from the shared port's host/app/tests/test_texture_commit_hooks.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Patch binding, assembly stub ABI, and Phase-1 TextureCommitTracker verification tests
// (graphics.texture_place_commit, graphics.texture_create_commit, graphics.texture_release_commit).

#include "test_support/check.h"

#include "gfx/textures/texture_commit_tracker.h"
#include "vkx_rules.h"
#include "texture_commit_hooks.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void host_tex_place_commit_stub();
void host_tex_create_commit_stub();
void host_tex_release_commit_stub();
extern uint64_t host_tex_place_commit_resume;
extern uint64_t host_tex_place_view_fn;
extern uint64_t host_tex_create_commit_resume;
extern uint64_t host_tex_create_commit_fail;
extern uint64_t host_tex_create_commit_no_srv;
extern uint64_t host_tex_release_commit_resume;
}

namespace {

using host::gfx::textures::CommitOrigin;
using host::gfx::textures::TextureCommitInput;
using host::gfx::textures::TextureCommitStats;
using host::gfx::textures::TextureCommitTracker;

void report(bool ok, const char* name, const std::string& detail = {}) {
    host::test::report(name, ok, detail);
}

struct alignas(16) FakeGrcTexture {
    uint8_t raw[0x50]{};
    void set_u32(size_t off, uint32_t v) { std::memcpy(raw + off, &v, 4); }
    void set_u16(size_t off, uint16_t v) { std::memcpy(raw + off, &v, 2); }
    void set_u64(size_t off, uint64_t v) { std::memcpy(raw + off, &v, 8); }
    void set_u8(size_t off, uint8_t v) { raw[off] = v; }
};

struct alignas(16) FakeResourceInit {
    uint64_t source_data = 0;         // +0x00
    uint64_t pad08 = 0;               // +0x08
    uint64_t backing_or_resource = 0; // +0x10
    uint64_t backing_size = 0;        // +0x18
};

struct StubProbe {
    uint32_t view_fn_calls = 0;
    uint64_t view_fn_rcx = 0;
    uint32_t branch_taken = 0; // 1=resume, 2=fail, 3=no_srv
    uint64_t out_rax = 0;
    uint64_t out_rcx = 0;
    uint64_t out_slot28 = 0;
    uint32_t out_zf = 0;
    uint64_t saved_rsp = 0;
} g_probe;

__attribute__((ms_abi)) void fake_view_place_fn(uint64_t view_ptr) {
    ++g_probe.view_fn_calls;
    g_probe.view_fn_rcx = view_ptr;
}

static uint64_t g_stub_in_tex = 0;
static uint64_t g_stub_in_init = 0;
static uint32_t g_stub_in_bind = 0;
static uint32_t g_stub_in_ok = 0;
static uint32_t g_stub_out_taken = 0;
static uint64_t g_stub_out_rax = 0;
static uint64_t g_stub_out_rcx = 0;
static uint64_t g_stub_out_slot28 = 0;
static uint8_t g_stub_out_zf = 0;

// Execute H1 stub with rsi = tex_ptr, verifying replayed mov/call/mov/movzx + resume.
void run_h1_stub(const FakeGrcTexture& tex) {
    g_probe = {};
    host_tex_place_view_fn = reinterpret_cast<uint64_t>(&fake_view_place_fn);
    g_stub_in_tex = reinterpret_cast<uint64_t>(&tex);
    asm volatile("push %%rsi\n\t"
                 "sub $0x28, %%rsp\n\t"
                 "lea 1f(%%rip), %%rax\n\t"
                 "mov %%rax, host_tex_place_commit_resume(%%rip)\n\t"
                 "mov %[in_tex], %%rsi\n\t"
                 "jmp host_tex_place_commit_stub\n\t"
                 "1:\n\t"
                 "mov %%rax, %[out_rax]\n\t"
                 "mov %%rcx, %[out_rcx]\n\t"
                 "add $0x28, %%rsp\n\t"
                 "pop %%rsi\n\t"
                 : [out_rax] "=m"(g_stub_out_rax), [out_rcx] "=m"(g_stub_out_rcx)
                 : [in_tex] "m"(g_stub_in_tex)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    g_probe.out_rax = g_stub_out_rax;
    g_probe.out_rcx = g_stub_out_rcx;
}

// Execute H2 stub with al = ok_flag, rsi = tex_ptr, r13 = init_ptr, ebp = bind_flags.
uint32_t run_h2_stub(uint8_t al_ok, const FakeGrcTexture& tex, const FakeResourceInit* init, uint32_t bind_flags) {
    g_stub_in_tex = reinterpret_cast<uint64_t>(&tex);
    g_stub_in_init = reinterpret_cast<uint64_t>(init);
    g_stub_in_bind = bind_flags;
    g_stub_in_ok = al_ok;
    g_stub_out_taken = 0;
    asm volatile("push %%rbp\n\t"
                 "push %%rsi\n\t"
                 "push %%r13\n\t"
                 "sub $0x20, %%rsp\n\t"
                 "lea 1f(%%rip), %%rax\n\t"
                 "mov %%rax, host_tex_create_commit_resume(%%rip)\n\t"
                 "lea 2f(%%rip), %%rax\n\t"
                 "mov %%rax, host_tex_create_commit_fail(%%rip)\n\t"
                 "lea 3f(%%rip), %%rax\n\t"
                 "mov %%rax, host_tex_create_commit_no_srv(%%rip)\n\t"
                 "mov %[in_tex], %%rsi\n\t"
                 "mov %[in_init], %%r13\n\t"
                 "mov %[in_bind], %%ebp\n\t"
                 "mov %[in_ok], %%eax\n\t"
                 "jmp host_tex_create_commit_stub\n\t"
                 "1:\n\t"
                 "movl $1, %[out_taken]\n\t"
                 "jmp 4f\n\t"
                 "2:\n\t"
                 "movl $2, %[out_taken]\n\t"
                 "jmp 4f\n\t"
                 "3:\n\t"
                 "movl $3, %[out_taken]\n\t"
                 "4:\n\t"
                 "add $0x20, %%rsp\n\t"
                 "pop %%r13\n\t"
                 "pop %%rsi\n\t"
                 "pop %%rbp\n\t"
                 : [out_taken] "=m"(g_stub_out_taken)
                 : [in_tex] "m"(g_stub_in_tex), [in_init] "m"(g_stub_in_init), [in_bind] "m"(g_stub_in_bind),
                   [in_ok] "m"(g_stub_in_ok)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return g_stub_out_taken;
}

// Execute H4 stub with rsi = tex_ptr, verifying replayed mov/store/movzx/test + ZF flag preservation.
void run_h4_stub(const FakeGrcTexture& tex) {
    g_probe = {};
    g_stub_in_tex = reinterpret_cast<uint64_t>(&tex);
    asm volatile("push %%rsi\n\t"
                 "sub $0x40, %%rsp\n\t"
                 "movq $0, 0x28(%%rsp)\n\t"
                 "lea 1f(%%rip), %%rax\n\t"
                 "mov %%rax, host_tex_release_commit_resume(%%rip)\n\t"
                 "mov %[in_tex], %%rsi\n\t"
                 "jmp host_tex_release_commit_stub\n\t"
                 "1:\n\t"
                 "sete %[out_zf]\n\t"
                 "mov %%rax, %[out_rax]\n\t"
                 "mov %%rcx, %[out_rcx]\n\t"
                 "mov 0x28(%%rsp), %%rax\n\t"
                 "mov %%rax, %[out_slot28]\n\t"
                 "add $0x40, %%rsp\n\t"
                 "pop %%rsi\n\t"
                 : [out_rax] "=m"(g_stub_out_rax), [out_rcx] "=m"(g_stub_out_rcx), [out_slot28] "=m"(g_stub_out_slot28),
                   [out_zf] "=m"(g_stub_out_zf)
                 : [in_tex] "m"(g_stub_in_tex)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    g_probe.out_rax = g_stub_out_rax;
    g_probe.out_rcx = g_stub_out_rcx;
    g_probe.out_slot28 = g_stub_out_slot28;
    g_probe.out_zf = g_stub_out_zf;
}

void test_stubs_and_abi() {
    auto& tr = TextureCommitTracker::instance();
    tr.reset();
    tr.set_active(true);
    tr.set_checking(true);

    // Prepare pixel buffers in readable RAM for H1 & H2.
    std::vector<uint8_t> op0_pixels(4096, 0x3Au);
    std::vector<uint8_t> create_pixels(2048, 0x7Bu);

    // 1. H1 stub: op-0 placed texture commit
    FakeGrcTexture tex_h1{};
    tex_h1.set_u32(0x08, 256);    // element_count
    tex_h1.set_u16(0x0c, 16);     // stride = 16 -> 4096 B
    tex_h1.set_u16(0x0e, 0x08);   // bind_flags = SRV
    tex_h1.set_u16(0x10, 0x0980); // resource_flags (texture)
    tex_h1.set_u64(0x18, reinterpret_cast<uint64_t>(op0_pixels.data()));
    tex_h1.set_u64(0x20, 0);                     // lazy (no d3d_resource)
    tex_h1.set_u64(0x28, 0xdeadbeef00001234ull); // default_srv ptr
    tex_h1.set_u16(0x38, 64);                    // desc.width
    tex_h1.set_u16(0x3a, 64);                    // desc.height
    tex_h1.set_u8(0x3e, 2);                      // desc.dimension = cube

    run_h1_stub(tex_h1);
    const TextureCommitStats st1 = tr.stats();
    const bool h1_ok = g_probe.view_fn_calls == 1 && g_probe.view_fn_rcx == 0xdeadbeef00001234ull &&
                       g_probe.out_rax == 0xdeadbeef00001234ull && g_probe.out_rcx == 2 && st1.h1_places == 1 &&
                       st1.live_registered == 1 && st1.commit_hashed == 1;
    report(h1_ok, "h1_place_stub_replays_call_and_registers_commit");

    // 2. H2 stub: fail (al=0), no-SRV (al=1, bpl=0), SRV (al=1, bpl=8)
    FakeGrcTexture tex_h2{};
    tex_h2.set_u32(0x08, 128);
    tex_h2.set_u16(0x0c, 16); // 2048 B
    tex_h2.set_u16(0x0e, 0x08);
    tex_h2.set_u16(0x10, 0x0984); // owns memory (bit 2)
    tex_h2.set_u64(0x18, reinterpret_cast<uint64_t>(create_pixels.data()));
    tex_h2.set_u64(0x20, 0);
    FakeResourceInit init_h2{};
    init_h2.source_data = 0x1111222233334444ull;
    init_h2.backing_size = 2048;

    const uint32_t t_fail = run_h2_stub(0, tex_h2, &init_h2, 8);
    const TextureCommitStats st_fail = tr.stats();
    const uint32_t t_nosrv = run_h2_stub(1, tex_h2, &init_h2, 0);
    const uint32_t t_srv = run_h2_stub(1, tex_h2, &init_h2, 8);
    const TextureCommitStats st2 = tr.stats();
    const bool h2_ok = t_fail == 2 && st_fail.h2_creates == 0 && t_nosrv == 3 && t_srv == 1 && st2.h2_creates == 2 &&
                       st2.h2_creates_with_pixels == 2 && st2.live_registered == 2 && st2.commit_hashed == 3;
    report(h2_ok, "h2_create_stub_handles_fail_nosrv_and_srv_paths");

    // 3. H4 stub: release tex_h1 (resource_flags bit 2 = 0 -> ZF=1) and tex_h2 (bit 2 = 1 -> ZF=0)
    tex_h1.set_u64(0x20, 0xabcdef0123456789ull);
    run_h4_stub(tex_h1);
    const bool h4_zf1 = g_probe.out_rax == 0xabcdef0123456789ull && g_probe.out_slot28 == 0xabcdef0123456789ull &&
                        g_probe.out_rcx == 0x0980 && g_probe.out_zf == 1;
    tex_h2.set_u64(0x20, 0x1122334455667788ull);
    run_h4_stub(tex_h2);
    const bool h4_zf0 = g_probe.out_rax == 0x1122334455667788ull && g_probe.out_slot28 == 0x1122334455667788ull &&
                        g_probe.out_rcx == 0x0984 && g_probe.out_zf == 0;
    const TextureCommitStats st4 = tr.stats();
    const bool h4_ok = h4_zf1 && h4_zf0 && st4.h4_releases == 2 && st4.h4_matched_releases == 2 &&
                       st4.h4_unmatched_releases == 0 && st4.live_registered == 0;
    report(h4_ok, "h4_release_stub_replays_test_flags_and_unregisters");

    // 4. Invalid/stale guest d3d_resource pointers (unmapped wild pointer + stack non-XsResource object) must NEVER
    // crash in H1/H2 and must fall back cleanly to memory_va / raw_bytes.
    {
        tr.reset();
        tr.set_active(true);
        tr.set_checking(true);
        FakeGrcTexture tex_wild{};
        tex_wild.set_u32(0x08, 64);
        tex_wild.set_u16(0x0c, 16); // 1024 B
        tex_wild.set_u16(0x0e, 0x08);
        tex_wild.set_u16(0x10, 0x0980);
        tex_wild.set_u64(0x18, reinterpret_cast<uint64_t>(op0_pixels.data()));
        tex_wild.set_u64(0x20, 0x0000000000000040ull); // unmapped low address (0xc0000005 if raw-dereferenced)
        tex_wild.set_u64(0x28, 0x12345678ull);
        run_h1_stub(tex_wild);

        uint64_t fake_obj[16]{};
        std::memset(fake_obj, 0xAA, sizeof fake_obj);
        FakeGrcTexture tex_non_xs{};
        tex_non_xs.set_u32(0x08, 128);
        tex_non_xs.set_u16(0x0c, 16); // 2048 B
        tex_non_xs.set_u16(0x0e, 0x08);
        tex_non_xs.set_u16(0x10, 0x0984);
        tex_non_xs.set_u64(0x18, reinterpret_cast<uint64_t>(create_pixels.data()));
        tex_non_xs.set_u64(0x20, reinterpret_cast<uint64_t>(fake_obj)); // readable non-XsResource pointer
        const uint32_t t_non_xs = run_h2_stub(1, tex_non_xs, &init_h2, 8);
        const TextureCommitStats st_inv = tr.stats();
        const bool inv_ok = t_non_xs == 1 && st_inv.h1_places == 1 && st_inv.h2_creates == 1 &&
                            st_inv.live_registered == 2 && st_inv.commit_hashed == 2;
        report(inv_ok, "invalid_d3d_resource_pointers_ignored_without_deref");
        tr.reset();
    }

    host::app::texture_commit_hooks_bind_for_test({});
}

void test_tracker_verification_logic() {
    auto& tr = TextureCommitTracker::instance();
    tr.reset();
    tr.set_active(true);
    tr.set_checking(true);

    std::vector<uint8_t> buf_a(4096, 0x11u);
    std::vector<uint8_t> buf_b(4096, 0x22u);
    std::vector<uint8_t> buf_c(4096, 0x33u);

    const uint64_t va_a = reinterpret_cast<uint64_t>(buf_a.data());
    const uint64_t va_b = reinterpret_cast<uint64_t>(buf_b.data());
    const uint64_t va_c = reinterpret_cast<uint64_t>(buf_c.data());

    // Case A: H1 fires BEFORE Slot-70 creation -> immediate match; bytes unchanged at first GPU use -> hash match.
    TextureCommitInput in_a{};
    in_a.tex_ptr = 0x1000;
    in_a.memory_va = va_a;
    in_a.gpu_va = va_a;
    in_a.cpu_va = va_a;
    in_a.bytes = buf_a.size();
    in_a.origin = CommitOrigin::Place;
    in_a.has_guest_pixels = true;
    tr.on_texture_commit(in_a);
    tr.on_host_image_created(101, va_a, buf_a.size(), /*is_slot70=*/true, /*is_arena=*/true, 64, 64, 71, 0x140000100);
    tr.on_first_gpu_use(101, va_a, buf_a.size());

    // Case B: Slot-133 created BEFORE H2 (inside grcTexture_CreateWithMemory) -> backfilled when H2 fires;
    // raw CPU mutation without Unmap -> caught by first_use_mismatch_h2!
    tr.on_host_image_created(102, va_b, buf_b.size(), /*is_slot70=*/false, /*is_arena=*/false, 32, 32, 28, 0x140000200);
    TextureCommitInput in_b{};
    in_b.tex_ptr = 0x2000;
    in_b.memory_va = va_b;
    in_b.gpu_va = va_b;
    in_b.cpu_va = va_b;
    in_b.bytes = buf_b.size();
    in_b.origin = CommitOrigin::Create;
    in_b.has_guest_pixels = true;
    tr.on_texture_commit(in_b);
    buf_b[128] ^= 0xffu; // raw CPU write outside Map/Unmap!
    tr.on_first_gpu_use(102, va_b, buf_b.size());

    // Case C: H2 + Slot-133 + legitimate Map/Unmap write -> skipped (not flagged as raw mismatch).
    TextureCommitInput in_c{};
    in_c.tex_ptr = 0x3000;
    in_c.memory_va = va_c;
    in_c.gpu_va = va_c;
    in_c.cpu_va = va_c;
    in_c.bytes = buf_c.size();
    in_c.origin = CommitOrigin::Create;
    in_c.has_guest_pixels = true;
    tr.on_texture_commit(in_c);
    tr.on_host_image_created(103, va_c, buf_c.size(), /*is_slot70=*/false, /*is_arena=*/false, 16, 16, 28, 0x140000300);
    buf_c[64] ^= 0x55u;
    tr.on_image_unmap_write(103, va_c);
    tr.on_unmap_redetile(0x1420a8f20);
    tr.on_unmap_redetile(0x1420a8f20);
    tr.on_first_gpu_use(103, va_c, buf_c.size());

    // Case D: Unmatched Slot-70 image (no H1/H2) -> counted as unmatched.
    tr.on_host_image_created(104, 0x99990000ull, 4096, /*is_slot70=*/true, /*is_arena=*/false, 8, 8, 28, 0x140000400);

    // Register a second live grcTexture* sharing va_a and verify matched/unmatched release accounting.
    TextureCommitInput in_a_dup = in_a;
    in_a_dup.tex_ptr = 0x1001;
    tr.on_texture_commit(in_a_dup);
    tr.on_texture_release(0xdeadbeefull);
    tr.on_texture_release(0x1001);
    tr.on_texture_release(0x1000);
    tr.note_commit_stale_marked(2);

    // Retire img 104 so retired-unmatched accounting is exercised too.
    tr.on_host_image_retired(104);

    const TextureCommitStats st = tr.stats();
    const std::string summary = TextureCommitTracker::format_stop_summary(st);
    const bool ok =
        st.h4_releases == 3 && st.h4_matched_releases == 2 && st.h4_unmatched_releases == 1 &&
        st.commit_stale_marked == 2 && st.host_images_slot70 == 2 && st.host_images_slot133 == 2 &&
        st.host_images_matched_h1 == 1 && st.host_images_matched_h2 == 2 && st.host_images_backfilled_slot133 == 1 &&
        st.host_images_unmatched_slot70 == 1 && st.host_images_unmatched_slot133 == 0 &&
        st.unmatched_samples.size() == 1 && st.first_use_checked == 2 && st.first_use_match == 1 &&
        st.first_use_mismatch_h1 == 0 && st.first_use_mismatch_h2 == 1 && st.first_use_skipped_unmap_written == 1 &&
        st.hash_mismatch_samples.size() == 1 && st.unmap_redetiles == 2 &&
        summary.find("texture commit:") != std::string::npos && summary.find("commit_stale=2") != std::string::npos;

    char detail[256];
    std::snprintf(
        detail, sizeof detail,
        "h4=(%llu/%llu/%llu) stale=%llu matched(h1=%llu h2=%llu bf=%llu) "
        "unm(s70=%llu s133=%llu) hash(chk=%llu ok=%llu mm2=%llu)",
        static_cast<unsigned long long>(st.h4_releases), static_cast<unsigned long long>(st.h4_matched_releases),
        static_cast<unsigned long long>(st.h4_unmatched_releases),
        static_cast<unsigned long long>(st.commit_stale_marked),
        static_cast<unsigned long long>(st.host_images_matched_h1),
        static_cast<unsigned long long>(st.host_images_matched_h2),
        static_cast<unsigned long long>(st.host_images_backfilled_slot133),
        static_cast<unsigned long long>(st.host_images_unmatched_slot70),
        static_cast<unsigned long long>(st.host_images_unmatched_slot133),
        static_cast<unsigned long long>(st.first_use_checked), static_cast<unsigned long long>(st.first_use_match),
        static_cast<unsigned long long>(st.first_use_mismatch_h2));
    report(ok, "tracker_identity_backfill_checking_hash_and_counters", detail);
    tr.reset();
    tr.set_active(false);
    tr.set_checking(false);
}

void test_patch_tomls_parse_and_bind(const char* patches_dir, const char* exe_path) {
    vkx_test::skipped("test_texture_commit_hooks: test_patch_tomls_parse_and_bind", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_stubs_and_abi();
    test_tracker_verification_logic();
    const char* patches_dir = argc > 1 ? argv[1] : HOST_PATCH_DIR;
    const char* exe_path = argc > 2 ? argv[2] : "";
    test_patch_tomls_parse_and_bind(patches_dir, exe_path);
    return host::test::failures() ? 1 : 0;
}
