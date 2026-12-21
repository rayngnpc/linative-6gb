// Ported from the shared port's host/app/tests/test_texture_readback_hooks.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Patch binding + assembly stub ABI tests for raw-backing `gfxTextureReadback` hooks (texture_readback_hooks.h).
// Drives all 5 assembly stubs in texture_readback_hooks_stubs.S against synthetic RAGE structs matching
// title.exe (gfxContext, gfxTextureReadback, grcTexture), verifies stock cpu_buffer != NULL bypass,
// lazy gfxCommandContext_Begin invocation, rb->sample_data redirection, register/flag preservation, and verifies
// all 5 TOML patches parse and bind uniquely against title.exe.

#include "test_support/check.h"

#include "diag/diag.h"
#include "vkx_rules.h"
#include "texture_readback_hooks.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

void report(bool ok, const char* name, const std::string& detail = {}) {
    host::test::report(name, ok, detail);
}

struct alignas(16) FakeGrcTexture {
    uint8_t raw[0x50]{};
    void set_u64(size_t off, uint64_t v) { std::memcpy(raw + off, &v, 8); }
};

struct alignas(16) FakeTextureReadback {
    uint8_t raw[0x60]{};
    void set_u64(size_t off, uint64_t v) { std::memcpy(raw + off, &v, 8); }
    void set_u32(size_t off, uint32_t v) { std::memcpy(raw + off, &v, 4); }
    uint64_t get_u64(size_t off) const {
        uint64_t v = 0;
        std::memcpy(&v, raw + off, 8);
        return v;
    }
};

// Minimal synthetic gfxContext with space for cmd_ctx (+0x12780) and cmd_list (+0x127c8).
struct FakeGfxContext {
    std::vector<uint8_t> buf;
    FakeGfxContext() : buf(0x12800, 0u) {}
    uint64_t addr() noexcept { return reinterpret_cast<uint64_t>(buf.data()); }
    void set_cmd_list(void* list) {
        const uint64_t v = reinterpret_cast<uint64_t>(list);
        std::memcpy(buf.data() + 0x127c8, &v, 8);
    }
    uint64_t get_cmd_list() const {
        uint64_t v = 0;
        std::memcpy(&v, buf.data() + 0x127c8, 8);
        return v;
    }
};

// Recorder state for test overrides.
struct FakeCalls {
    uint32_t record_calls = 0;
    void* last_list = nullptr;
    uint64_t last_rb = 0;
    void* last_res = nullptr;
    uint64_t last_va = 0;
    uint64_t last_bytes = 0;
    uint32_t last_mip = 0;
    void* return_buf = nullptr;

    uint32_t begin_calls = 0;
    uint64_t last_cmd_ctx = 0;
    void* list_to_install_on_begin = nullptr;

    uint32_t wait_calls = 0;
    uint64_t last_wait_rb = 0;
    bool wait_result = true;

    uint32_t release_calls = 0;
    uint64_t last_release_rb = 0;

    uint32_t stock_resume_hits = 0;
    uint64_t stock_rcx = 0;
    uint64_t stock_rdx = 0;
} g_calls;

void* fake_record(void* com_list, uint64_t guest_readback, void* com_resource, uint64_t src_va, uint64_t byte_size,
                  uint32_t mip, uint64_t /*caller*/) {
    ++g_calls.record_calls;
    g_calls.last_list = com_list;
    g_calls.last_rb = guest_readback;
    g_calls.last_res = com_resource;
    g_calls.last_va = src_va;
    g_calls.last_bytes = byte_size;
    g_calls.last_mip = mip;
    return g_calls.return_buf;
}

bool fake_wait(uint64_t guest_readback) {
    ++g_calls.wait_calls;
    g_calls.last_wait_rb = guest_readback;
    return g_calls.wait_result;
}

void fake_release(uint64_t guest_readback) {
    ++g_calls.release_calls;
    g_calls.last_release_rb = guest_readback;
}

extern "C" __attribute__((ms_abi)) void fake_cmd_ctx_begin(uint64_t cmd_ctx_addr) {
    ++g_calls.begin_calls;
    g_calls.last_cmd_ctx = cmd_ctx_addr;
    // cmd_list is at cmd_ctx + 0x48 (= gfx_ctx + 0x127c8 - 0x12780).
    const uint64_t v = reinterpret_cast<uint64_t>(g_calls.list_to_install_on_begin);
    std::memcpy(reinterpret_cast<void*>(cmd_ctx_addr + 0x48), &v, 8);
}

// Resume targets matching exact stack layout after each stub's replayed prologue!
extern "C" __attribute__((naked)) void fake_copy_stock_resume() {
    // Prologue replayed by stub: push rsi; push rdi; push rbx; sub $0x30, %rsp.
    __asm__ __volatile__(
        "mov %%rcx, %[rcx_out]\n\t"
        "mov %%rdx, %[rdx_out]\n\t"
        "incl %[hits]\n\t"
        "add $0x30, %%rsp\n\t"
        "pop %%rbx\n\t"
        "pop %%rdi\n\t"
        "pop %%rsi\n\t"
        "ret\n\t"
        : [rcx_out] "=m"(g_calls.stock_rcx), [rdx_out] "=m"(g_calls.stock_rdx), [hits] "+m"(g_calls.stock_resume_hits));
}

struct StubResumeProbe {
    uint64_t got_rcx = 0;
    uint64_t got_rdx = 0;
    uint64_t got_r8 = 0;
    uint64_t got_rsi = 0;
    uint64_t got_rax = 0;
} g_probe;

extern "C" __attribute__((naked)) void fake_detile_resume() {
    // Replayed by stub: push rsi; push rdi; push rbx; sub $0x20, %rsp; mov %rcx, %rsi; mov 0x38(%rcx), %rcx.
    __asm__ __volatile__("mov %%rcx, %[rcx_out]\n\t"
                         "mov %%rdx, %[rdx_out]\n\t"
                         "mov %%r8,  %[r8_out]\n\t"
                         "mov %%rsi, %[rsi_out]\n\t"
                         "mov $1, %%eax\n\t"
                         "add $0x20, %%rsp\n\t"
                         "pop %%rbx\n\t"
                         "pop %%rdi\n\t"
                         "pop %%rsi\n\t"
                         "ret\n\t"
                         : [rcx_out] "=m"(g_probe.got_rcx), [rdx_out] "=m"(g_probe.got_rdx),
                           [r8_out] "=m"(g_probe.got_r8), [rsi_out] "=m"(g_probe.got_rsi));
}

extern "C" __attribute__((naked)) void fake_jpeg_resume() {
    // Replayed: push rbp, r15..r12, rsi, rdi, rbx; sub $0x448, %rsp.
    __asm__ __volatile__(
        "mov %%rcx, %[rcx_out]\n\t"
        "mov %%rdx, %[rdx_out]\n\t"
        "mov %%r8,  %[r8_out]\n\t"
        "mov $0x1234, %%eax\n\t"
        "add $0x448, %%rsp\n\t"
        "pop %%rbx\n\t"
        "pop %%rdi\n\t"
        "pop %%rsi\n\t"
        "pop %%r12\n\t"
        "pop %%r13\n\t"
        "pop %%r14\n\t"
        "pop %%r15\n\t"
        "pop %%rbp\n\t"
        "ret\n\t"
        : [rcx_out] "=m"(g_probe.got_rcx), [rdx_out] "=m"(g_probe.got_rdx), [r8_out] "=m"(g_probe.got_r8));
}

extern "C" __attribute__((naked)) void fake_png_resume() {
    // Replayed: push r15..r12, rsi, rdi, rbp, rbx; sub $0x288, %rsp.
    __asm__ __volatile__(
        "mov %%rcx, %[rcx_out]\n\t"
        "mov %%rdx, %[rdx_out]\n\t"
        "mov %%r8,  %[r8_out]\n\t"
        "mov $0x5678, %%eax\n\t"
        "add $0x288, %%rsp\n\t"
        "pop %%rbx\n\t"
        "pop %%rbp\n\t"
        "pop %%rdi\n\t"
        "pop %%rsi\n\t"
        "pop %%r12\n\t"
        "pop %%r13\n\t"
        "pop %%r14\n\t"
        "pop %%r15\n\t"
        "ret\n\t"
        : [rcx_out] "=m"(g_probe.got_rcx), [rdx_out] "=m"(g_probe.got_rdx), [r8_out] "=m"(g_probe.got_r8));
}

extern "C" __attribute__((naked)) void fake_destroy_resume() {
    // Replayed: push rsi; sub $0x20, %rsp; mov base_vtable, %rax; mov %rcx, %rsi.
    __asm__ __volatile__(
        "mov %%rax, %[rax_out]\n\t"
        "mov %%rsi, %[rsi_out]\n\t"
        "mov %%rcx, %[rcx_out]\n\t"
        "add $0x20, %%rsp\n\t"
        "pop %%rsi\n\t"
        "ret\n\t"
        : [rax_out] "=m"(g_probe.got_rax), [rsi_out] "=m"(g_probe.got_rsi), [rcx_out] "=m"(g_probe.got_rcx));
}

void test_copy_detile_jpeg_png_destroy_stubs() {
    g_calls = {};
    uint8_t fake_cached_mem[256]{};
    void* fake_list_a = reinterpret_cast<void*>(0x60001000ull);
    void* fake_list_b = reinterpret_cast<void*>(0x60002000ull);
    void* fake_d3d_res = reinterpret_cast<void*>(0x70003000ull);
    constexpr uint64_t kFakeRawVa = 0x5000400000ull;
    constexpr uint64_t kFakeBaseVtable = 0x1461e04b8ull;

    host::app::TextureReadbackHooksTestBindings b{};
    b.copy_stock_resume = reinterpret_cast<uint64_t>(&fake_copy_stock_resume);
    b.cmd_ctx_begin_fn = reinterpret_cast<uint64_t>(&fake_cmd_ctx_begin);
    b.detile_resume = reinterpret_cast<uint64_t>(&fake_detile_resume);
    b.jpeg_resume = reinterpret_cast<uint64_t>(&fake_jpeg_resume);
    b.png_resume = reinterpret_cast<uint64_t>(&fake_png_resume);
    b.destroy_resume = reinterpret_cast<uint64_t>(&fake_destroy_resume);
    b.destroy_vtable = kFakeBaseVtable;
    b.record_fn = &fake_record;
    b.wait_fn = &fake_wait;
    b.release_fn = &fake_release;
    host::app::texture_readback_hooks_bind_for_test(b);

    FakeGfxContext ctx;
    FakeGrcTexture tex;
    tex.set_u64(0x18, kFakeRawVa);
    tex.set_u64(0x20, reinterpret_cast<uint64_t>(fake_d3d_res));

    FakeTextureReadback rb;
    rb.set_u64(0x18, kFakeRawVa); // initially raw RT backing VA
    rb.set_u32(0x24, 0x10000u);   // byte_size
    rb.set_u64(0x30, reinterpret_cast<uint64_t>(&tex));
    rb.set_u64(0x38, 0xfeedface00001234ull); // transfer*
    rb.set_u32(0x40, 2u);                    // mip = 2
    rb.set_u64(0x50, 0u);                    // cpu_buffer == NULL (raw-backing branch!)

    using CopyFn = void(__attribute__((ms_abi))*)(uint64_t, uint64_t);
    auto copy_stub = reinterpret_cast<CopyFn>(host::app::texture_readback_copy_entry());

    // 1. Raw-backing branch with open cmd_list: redirects rb->sample_data to cached host buffer.
    ctx.set_cmd_list(fake_list_a);
    g_calls.return_buf = fake_cached_mem;
    copy_stub(ctx.addr(), reinterpret_cast<uint64_t>(&rb));
    const bool raw_open_ok = g_calls.record_calls == 1 && g_calls.begin_calls == 0 && g_calls.stock_resume_hits == 0 &&
                             g_calls.last_list == fake_list_a && g_calls.last_rb == reinterpret_cast<uint64_t>(&rb) &&
                             g_calls.last_res == fake_d3d_res && g_calls.last_va == kFakeRawVa &&
                             g_calls.last_bytes == 0x10000u && g_calls.last_mip == 2u &&
                             rb.get_u64(0x18) == reinterpret_cast<uint64_t>(fake_cached_mem) && rb.get_u64(0x50) == 0u;
    report(raw_open_ok, "copy_stub_raw_backing_redirects_sample_data_to_cached_host");

    // 2. Raw-backing branch with NULL cmd_list: calls gfxCommandContext_Begin(&ctx->cmd_ctx) first.
    ctx.set_cmd_list(nullptr);
    rb.set_u64(0x18, kFakeRawVa);
    g_calls.list_to_install_on_begin = fake_list_b;
    copy_stub(ctx.addr(), reinterpret_cast<uint64_t>(&rb));
    const bool lazy_begin_ok = g_calls.begin_calls == 1 && g_calls.last_cmd_ctx == ctx.addr() + 0x12780u &&
                               g_calls.record_calls == 2 && g_calls.last_list == fake_list_b &&
                               rb.get_u64(0x18) == reinterpret_cast<uint64_t>(fake_cached_mem);
    report(lazy_begin_ok, "copy_stub_raw_backing_begins_cmd_ctx_when_list_null");

    // 3. Stock cpu_buffer != NULL branch: skips raw hook and takes stock_resume with exact rcx/rdx.
    uint8_t stock_staging[64]{};
    rb.set_u64(0x50, reinterpret_cast<uint64_t>(stock_staging));
    copy_stub(ctx.addr(), reinterpret_cast<uint64_t>(&rb));
    const bool stock_ok = g_calls.record_calls == 2 && g_calls.stock_resume_hits == 1 &&
                          g_calls.stock_rcx == ctx.addr() && g_calls.stock_rdx == reinterpret_cast<uint64_t>(&rb);
    report(stock_ok, "copy_stub_preserves_stock_cpu_buffer_path");

    // 4. DetileInto stub: waits on rb, preserves rdx/r8, loads rsi=rb and rcx=rb->transfer.
    using DetileFn = uint64_t(__attribute__((ms_abi))*)(uint64_t, uint64_t, uint64_t);
    auto detile_stub = reinterpret_cast<DetileFn>(host::app::texture_readback_detile_entry());
    g_probe = {};
    const uint64_t detile_ret = detile_stub(reinterpret_cast<uint64_t>(&rb), 0xaaaa1111ull, 0x10000ull);
    const bool detile_ok =
        detile_ret == 1 && g_calls.wait_calls == 1 && g_calls.last_wait_rb == reinterpret_cast<uint64_t>(&rb) &&
        g_probe.got_rsi == reinterpret_cast<uint64_t>(&rb) && g_probe.got_rcx == 0xfeedface00001234ull &&
        g_probe.got_rdx == 0xaaaa1111ull && g_probe.got_r8 == 0x10000ull;
    report(detile_ok, "detile_stub_waits_and_replays_prologue");

    // 5. JPEG and PNG wait stubs: wait on rb, preserve rcx/rdx/r8 and replay prologues.
    using EncFn = uint64_t(__attribute__((ms_abi))*)(uint64_t, uint64_t, uint64_t);
    auto jpeg_stub = reinterpret_cast<EncFn>(host::app::texture_readback_jpeg_entry());
    g_probe = {};
    const uint64_t jpeg_ret = jpeg_stub(reinterpret_cast<uint64_t>(&rb), 0xbbbb2222ull, 0xcccc3333ull);
    const bool jpeg_ok = jpeg_ret == 0x1234 && g_calls.wait_calls == 2 &&
                         g_calls.last_wait_rb == reinterpret_cast<uint64_t>(&rb) &&
                         g_probe.got_rcx == reinterpret_cast<uint64_t>(&rb) && g_probe.got_rdx == 0xbbbb2222ull &&
                         g_probe.got_r8 == 0xcccc3333ull;

    auto png_stub = reinterpret_cast<EncFn>(host::app::texture_readback_png_entry());
    g_probe = {};
    const uint64_t png_ret = png_stub(reinterpret_cast<uint64_t>(&rb), 0xdddd4444ull, 0xeeee5555ull);
    const bool png_ok = png_ret == 0x5678 && g_calls.wait_calls == 3 &&
                        g_calls.last_wait_rb == reinterpret_cast<uint64_t>(&rb) &&
                        g_probe.got_rcx == reinterpret_cast<uint64_t>(&rb) && g_probe.got_rdx == 0xdddd4444ull &&
                        g_probe.got_r8 == 0xeeee5555ull;
    report(jpeg_ok && png_ok, "jpeg_and_png_stubs_wait_and_replay_prologues");

    // 6. Failed wait aborts detile/jpeg/png cleanly (returns 0, skips stock resume, emits fallback event).
    g_calls.wait_result = false;
    g_probe = {};
    uint64_t fail_detile = 99, fail_jpeg = 99, fail_png = 99;
    const size_t wait_fail_evs = diag::count_events_for_test(
        [&]() {
            fail_detile = detile_stub(reinterpret_cast<uint64_t>(&rb), 0xaaaa1111ull, 0x10000ull);
            fail_jpeg = jpeg_stub(reinterpret_cast<uint64_t>(&rb), 0xbbbb2222ull, 0xcccc3333ull);
            fail_png = png_stub(reinterpret_cast<uint64_t>(&rb), 0xdddd4444ull, 0xeeee5555ull);
        },
        "gpu.texture_readback_fallback");
    const bool wait_fail_ok = fail_detile == 0 && fail_jpeg == 0 && fail_png == 0 && g_probe.got_rcx == 0 &&
                              g_probe.got_rdx == 0 && g_probe.got_r8 == 0 && wait_fail_evs == 3;
    report(wait_fail_ok, "failed_wait_returns_zero_without_resuming_consumers");

    // 7. Failed recording clears raw sample_data pointer, emits fallback event, and fails subsequent consumers.
    g_calls.wait_result = true;
    g_calls.return_buf = nullptr;
    rb.set_u64(0x18, kFakeRawVa);
    rb.set_u64(0x50, 0u);
    ctx.set_cmd_list(fake_list_a);
    const size_t rec_fail_evs = diag::count_events_for_test(
        [&]() { copy_stub(ctx.addr(), reinterpret_cast<uint64_t>(&rb)); }, "gpu.texture_readback_fallback");
    g_probe = {};
    const uint32_t waits_before = g_calls.wait_calls;
    const uint64_t rec_fail_detile = detile_stub(reinterpret_cast<uint64_t>(&rb), 0xaaaa1111ull, 0x10000ull);
    const uint64_t rec_fail_jpeg = jpeg_stub(reinterpret_cast<uint64_t>(&rb), 0xbbbb2222ull, 0xcccc3333ull);
    const uint64_t rec_fail_png = png_stub(reinterpret_cast<uint64_t>(&rb), 0xdddd4444ull, 0xeeee5555ull);
    const bool rec_fail_ok = rb.get_u64(0x18) == 0u && rec_fail_evs == 1 && rec_fail_detile == 0 &&
                             rec_fail_jpeg == 0 && rec_fail_png == 0 && g_calls.wait_calls == waits_before &&
                             g_probe.got_rcx == 0;
    report(rec_fail_ok, "failed_record_clears_raw_backing_and_blocks_consumers");

    // 8. Destroy stub: releases host entry, clears failed state, restores rax=base_vtable and rsi=rb.
    using DestroyFn = void(__attribute__((ms_abi))*)(uint64_t);
    auto destroy_stub = reinterpret_cast<DestroyFn>(host::app::texture_readback_destroy_entry());
    g_probe = {};
    destroy_stub(reinterpret_cast<uint64_t>(&rb));
    const bool destroy_ok = g_calls.release_calls == 1 && g_calls.last_release_rb == reinterpret_cast<uint64_t>(&rb) &&
                            g_probe.got_rax == kFakeBaseVtable && g_probe.got_rsi == reinterpret_cast<uint64_t>(&rb) &&
                            g_probe.got_rcx == reinterpret_cast<uint64_t>(&rb);
    report(destroy_ok, "destroy_stub_releases_entry_and_restores_vtable");

    host::app::texture_readback_hooks_bind_for_test({});
}

void test_patch_tomls_parse_and_bind(const char* patches_dir, const char* exe_path) {
    vkx_test::skipped("test_texture_readback_hooks: test_patch_tomls_parse_and_bind", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

int main(int argc, char** argv) {
    test_copy_detile_jpeg_png_destroy_stubs();
    const char* patches_dir = argc > 1 ? argv[1] : HOST_PATCH_DIR;
    const char* exe_path = argc > 2 ? argv[2] : "";
    test_patch_tomls_parse_and_bind(patches_dir, exe_path);
    return host::test::failures() ? 1 : 0;
}
