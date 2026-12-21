// Ported from the shared port's host/app/tests/test_streamed_texture_hooks.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Synthetic guest and real-exe binding tests for all 10 `stream.tex_*` observation patches
// (streamed_texture_hooks.h / streamed_texture_stubs.S) and their TextureRegistry + DirectStorage tag wiring.

#include "test_support/check.h"

#include "dstorage.h"
#include "gfx/textures/texture_registry.h"
#include "vkx_rules.h"
#include "streamed_texture_hooks.h"

#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace host::app;
using namespace host::gfx::textures;
using namespace host::storage;

namespace {

using host::test::report;

bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

struct Xmm {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Xmm& o) const noexcept = default;
};

struct RegState {
    uint64_t rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rflags;
    uint64_t pad0;
    Xmm xmm[16];
};
static_assert(offsetof(RegState, rax) == 0);
static_assert(offsetof(RegState, r15) == 120);
static_assert(offsetof(RegState, rflags) == 128);
static_assert(offsetof(RegState, xmm) == 144);

void init_sentinels(RegState& s) {
    s.rax = 0x1111222233334444ull;
    s.rbx = 0x2222333344445555ull;
    s.rcx = 0x3333444455556666ull;
    s.rdx = 0x4444555566667777ull;
    s.rsi = 0x5555666677778888ull;
    s.rdi = 0x6666777788889999ull;
    s.rbp = 0x777788889999aaaaull;
    s.rsp = 0;
    s.r8 = 0x88889999aaaabbbbull;
    s.r9 = 0x9999aaaabbbbccccull;
    s.r10 = 0xaaaabbbbccccddddull;
    s.r11 = 0xbbbbccccddddeeeeull;
    s.r12 = 0xccccddddeeeeffffull;
    s.r13 = 0xddddeeeeffff0001ull;
    s.r14 = 0xeeeeffff00010002ull;
    s.r15 = 0xffff000100020003ull;
    s.rflags = 0x8d5; // CF, PF, AF, SF, OF set; ZF clear
    s.pad0 = 0;
    for (int i = 0; i < 16; ++i) {
        s.xmm[i] = {0x1000000000000000ull + uint64_t(i) * 0x0101010101010101ull,
                    0xa000000000000000ull + uint64_t(i) * 0x0202020202020202ull};
    }
}

bool xmm_equal(const RegState& a, const RegState& b, int& bad_idx) {
    for (int i = 0; i < 16; ++i) {
        if (!(a.xmm[i] == b.xmm[i])) {
            bad_idx = i;
            return false;
        }
    }
    return true;
}

// Build a realistic 0x38-byte RAGE `gfxTexStreamRecord` matching the q24 1024x1024 BC7 texture (single-slice).
void write_q24_record(uint8_t* dst) {
    std::memset(dst, 0, 0x38);
    const uint32_t key_lo = 0x20000001u; // >= 0x10000000 => has_tail_rank = 1
    // rank_count = 3 (bits 0..2), floor_rank = 1 (bits 24..26), bit27 = 0 => max_rank = 4
    const uint32_t mip_flags = 3u | (1u << 24);
    std::memcpy(dst + 0x00, &key_lo, 4);
    std::memcpy(dst + 0x04, &mip_flags, 4);
    GameTextureDesc d{};
    d.width = 1024;
    d.height = 1024;
    d.depth_or_array_size = 1;
    d.dimension = 1;    // 2D
    d.format = 98;      // DXGI_FORMAT_BC7_UNORM
    d.swizzle_mode = 9; // 64KB_D
    d.sample_mode = 0;
    d.mip_count = 11;
    std::memcpy(dst + 0x08, &d, sizeof(d));
    const uint16_t total_tiles = 22;
    std::memcpy(dst + 0x16, &total_tiles, 2);
    const uint16_t starts[4] = {0, 256, 320, 336};
    const uint16_t counts[4] = {256, 64, 16, 16};
    std::memcpy(dst + 0x18, starts, sizeof(starts));
    std::memcpy(dst + 0x20, counts, sizeof(counts));
    const uint16_t slices = 1;
    const uint16_t pps = 352;
    const uint32_t total_bytes = 352u * 4096u;
    std::memcpy(dst + 0x28, &slices, 2);
    std::memcpy(dst + 0x2a, &pps, 2);
    std::memcpy(dst + 0x2c, &total_bytes, 4);
}

// Build a 2-slice array texture record (`slice_count = 2`, `floor_rank = 1`, `max_rank = 4`) for multi-slice tests.
void write_multi_slice_record(uint8_t* dst) {
    write_q24_record(dst);
    const uint16_t slices = 2;
    const uint16_t pps = 352;
    const uint32_t total_bytes = 2u * 352u * 4096u;
    std::memcpy(dst + 0x0c, &slices, 2); // desc.depth_or_array_size
    std::memcpy(dst + 0x28, &slices, 2);
    std::memcpy(dst + 0x2a, &pps, 2);
    std::memcpy(dst + 0x2c, &total_bytes, 4);
}

// Build a synthetic 0x58-byte guest `grcTexture` pointing `+0x28` at a real `grcTextureView` buffer.
void write_guest_texture(uint8_t* tex, uint64_t backing_va, uint32_t count, uint16_t unit, const void* view_ptr,
                         const GameTextureDesc& desc) {
    std::memset(tex, 0, 0x58);
    std::memcpy(tex + 0x08, &count, 4);
    std::memcpy(tex + 0x0c, &unit, 2);
    std::memcpy(tex + 0x18, &backing_va, 8);
    const uint64_t vp = reinterpret_cast<uint64_t>(view_ptr);
    std::memcpy(tex + 0x28, &vp, 8);
    std::memcpy(tex + 0x38, &desc, sizeof(desc));
}

// Build a synthetic 8-byte `texStreamHandle` (low 12 bits = layout_idx, +6 = slot_idx).
void write_guest_handle(uint8_t* handle, uint32_t layout_idx, uint16_t slot_idx) {
    std::memset(handle, 0, 16);
    std::memcpy(handle + 0, &layout_idx, 4);
    std::memcpy(handle + 6, &slot_idx, 2);
}

// Synthetic `texStreamBatch` + ring header matching UpdateResidency (0x140122ce0):
//   batch + 0x60 = ring_hdr* (ring_hdr + 0x00 = entries*, ring_hdr + 0x10 = capacity)
//   batch + 0x68 = start_idx, batch + 0x6c = end_idx
struct SyntheticBatch {
    alignas(16) uint8_t batch_mem[0x90]{};
    alignas(16) uint8_t ring_hdr[0x20]{};
    alignas(16) uint64_t entries[16]{}; // up to 8 x 16B entries

    void init(uint32_t cap, uint32_t start_idx, uint32_t end_idx) {
        std::memset(batch_mem, 0, sizeof(batch_mem));
        std::memset(ring_hdr, 0, sizeof(ring_hdr));
        std::memset(entries, 0, sizeof(entries));
        const uint64_t entries_addr = reinterpret_cast<uint64_t>(entries);
        const uint64_t hdr_addr = reinterpret_cast<uint64_t>(ring_hdr);
        std::memcpy(ring_hdr + 0x00, &entries_addr, 8);
        std::memcpy(ring_hdr + 0x10, &cap, 4);
        std::memcpy(batch_mem + 0x60, &hdr_addr, 8);
        std::memcpy(batch_mem + 0x68, &start_idx, 4);
        std::memcpy(batch_mem + 0x6c, &end_idx, 4);
    }

    void set_entry(uint32_t idx, uint64_t packed, uint64_t word1) {
        entries[idx * 2 + 0] = packed;
        entries[idx * 2 + 1] = word1;
    }
};

} // namespace

// Synthetic guest assembly runners + mock bodies.
extern "C" {

void* g_tex_test_adapter = nullptr;
RegState* g_tex_test_out = nullptr;
uint64_t* g_tex_test_stack = nullptr;
uint64_t g_tex_test_saved_rsp = 0;
uint64_t g_tex_test_entry_rsp = 0;

extern void tex_test_mid_resume();
__attribute__((sysv_abi)) void tex_test_run_mid_stub(const RegState* in, RegState* out, void* adapter,
                                                     uint64_t* stack16);

// Mock body callbacks for prologue wrappers (`returns = "caller"`).
static std::function<void(void*)> g_mock_update_residency_cb;
static std::function<void(void*, uint64_t, uint64_t, uint64_t, uint64_t)> g_mock_read_into_cb;
static std::function<void(uint32_t*, uint64_t*)> g_mock_request_cb;
static std::function<void(void*, int32_t, uint32_t, uint64_t)> g_mock_publish_cb;
static std::function<void(uint32_t*, uint64_t*, int32_t*)> g_mock_evict_cb;
static std::function<void(uint32_t*, uint64_t*, uint64_t, uint32_t)> g_mock_retire_cb;
static std::function<void*(uint32_t*, void*, uint64_t)> g_mock_detach_cb;
static std::function<uint32_t(const char*)> g_mock_load_pool_cb;

__attribute__((ms_abi)) void mock_update_residency_body_c(void* batch) {
    if (g_mock_update_residency_cb)
        g_mock_update_residency_cb(batch);
}
__attribute__((ms_abi)) void mock_read_into_body_c(void* pool_file, uint64_t file_offset, uint64_t backing_va,
                                                   uint64_t dest_offset, uint64_t read_bytes) {
    if (g_mock_read_into_cb)
        g_mock_read_into_cb(pool_file, file_offset, backing_va, dest_offset, read_bytes);
}
__attribute__((ms_abi)) void mock_request_body_c(uint32_t* h, uint64_t* req) {
    if (g_mock_request_cb)
        g_mock_request_cb(h, req);
}
__attribute__((ms_abi)) void mock_publish_body_c(void* view, int32_t min_mip, uint32_t srv_mode, uint64_t rdi_val) {
    if (g_mock_publish_cb)
        g_mock_publish_cb(view, min_mip, srv_mode, rdi_val);
}
__attribute__((ms_abi)) void mock_evict_body_c(uint32_t* h, uint64_t* req, int32_t* delta) {
    if (g_mock_evict_cb)
        g_mock_evict_cb(h, req, delta);
}
__attribute__((ms_abi)) void mock_retire_body_c(uint32_t* h, uint64_t* rec, uint64_t rax_val, uint32_t r9d_val) {
    if (g_mock_retire_cb)
        g_mock_retire_cb(h, rec, rax_val, r9d_val);
}
__attribute__((ms_abi)) void* mock_detach_body_c(uint32_t* h, void* slot, uint64_t rsi_val) {
    return g_mock_detach_cb ? g_mock_detach_cb(h, slot, rsi_val) : nullptr;
}
__attribute__((ms_abi)) uint32_t mock_load_pool_body_c(const char* path) {
    return g_mock_load_pool_cb ? g_mock_load_pool_cb(path) : 0u;
}

extern void tex_mock_update_residency_body();
extern void tex_mock_read_into_body();
extern void tex_mock_request_body();
extern void tex_mock_publish_body();
extern void tex_mock_evict_body();
extern void tex_mock_retire_body();
extern void tex_mock_detach_body();
extern void tex_mock_load_pool_body();

} // extern "C"

__asm__(".text\n"
        // SysV ABI: rdi=in, rsi=out, rdx=adapter, rcx=stack16 (16 qwords = 0x80 bytes)
        ".globl tex_test_run_mid_stub\n"
        ".p2align 4\n"
        "tex_test_run_mid_stub:\n"
        "  push %rbx\n"
        "  push %rbp\n"
        "  push %r12\n"
        "  push %r13\n"
        "  push %r14\n"
        "  push %r15\n"
        "  mov %rsi, g_tex_test_out(%rip)\n"
        "  mov %rdx, g_tex_test_adapter(%rip)\n"
        "  mov %rcx, g_tex_test_stack(%rip)\n"
        "  mov %rsp, g_tex_test_saved_rsp(%rip)\n"
        "  and $-16, %rsp\n"
        "  sub $0x80, %rsp\n"
        "  mov %rsp, g_tex_test_entry_rsp(%rip)\n"
        // Copy 16 qwords from stack16 (rcx) into (%rsp)..0x78(%rsp)
        "  xor %eax, %eax\n"
        "1:\n"
        "  mov (%rcx, %rax, 8), %r8\n"
        "  mov %r8, (%rsp, %rax, 8)\n"
        "  inc %eax\n"
        "  cmp $16, %eax\n"
        "  jb 1b\n"
        // Load XMM0..15 from in->xmm
        "  movups 144(%rdi), %xmm0\n"
        "  movups 160(%rdi), %xmm1\n"
        "  movups 176(%rdi), %xmm2\n"
        "  movups 192(%rdi), %xmm3\n"
        "  movups 208(%rdi), %xmm4\n"
        "  movups 224(%rdi), %xmm5\n"
        "  movups 240(%rdi), %xmm6\n"
        "  movups 256(%rdi), %xmm7\n"
        "  movups 272(%rdi), %xmm8\n"
        "  movups 288(%rdi), %xmm9\n"
        "  movups 304(%rdi), %xmm10\n"
        "  movups 320(%rdi), %xmm11\n"
        "  movups 336(%rdi), %xmm12\n"
        "  movups 352(%rdi), %xmm13\n"
        "  movups 368(%rdi), %xmm14\n"
        "  movups 384(%rdi), %xmm15\n"
        // Load RFLAGS from in->rflags (preserving system bits)
        "  pushfq\n"
        "  pop %rax\n"
        "  and $~0x8d5, %rax\n"
        "  mov 128(%rdi), %rcx\n"
        "  and $0x8d5, %rcx\n"
        "  or %rcx, %rax\n"
        "  push %rax\n"
        "  popfq\n"
        // Load GPRs from in
        "  mov 0(%rdi), %rax\n"
        "  mov 8(%rdi), %rbx\n"
        "  mov 16(%rdi), %rcx\n"
        "  mov 24(%rdi), %rdx\n"
        "  mov 32(%rdi), %rsi\n"
        "  mov 48(%rdi), %rbp\n"
        "  mov 64(%rdi), %r8\n"
        "  mov 72(%rdi), %r9\n"
        "  mov 80(%rdi), %r10\n"
        "  mov 88(%rdi), %r11\n"
        "  mov 96(%rdi), %r12\n"
        "  mov 104(%rdi), %r13\n"
        "  mov 112(%rdi), %r14\n"
        "  mov 120(%rdi), %r15\n"
        "  mov 40(%rdi), %rdi\n"
        "  jmp *g_tex_test_adapter(%rip)\n"

        ".globl tex_test_mid_resume\n"
        ".p2align 4\n"
        "tex_test_mid_resume:\n"
        "  pushfq\n"
        "  push %rax\n"
        "  mov g_tex_test_out(%rip), %rax\n"
        "  mov %rbx, 8(%rax)\n"
        "  mov %rcx, 16(%rax)\n"
        "  mov %rdx, 24(%rax)\n"
        "  mov %rsi, 32(%rax)\n"
        "  mov %rdi, 40(%rax)\n"
        "  mov %rbp, 48(%rax)\n"
        "  lea 16(%rsp), %rbx\n"
        "  mov %rbx, 56(%rax)\n"
        "  mov %r8, 64(%rax)\n"
        "  mov %r9, 72(%rax)\n"
        "  mov %r10, 80(%rax)\n"
        "  mov %r11, 88(%rax)\n"
        "  mov %r12, 96(%rax)\n"
        "  mov %r13, 104(%rax)\n"
        "  mov %r14, 112(%rax)\n"
        "  mov %r15, 120(%rax)\n"
        "  pop %rcx\n"
        "  mov %rcx, 0(%rax)\n"
        "  pop %rcx\n"
        "  mov %rcx, 128(%rax)\n"
        "  movups %xmm0, 144(%rax)\n"
        "  movups %xmm1, 160(%rax)\n"
        "  movups %xmm2, 176(%rax)\n"
        "  movups %xmm3, 192(%rax)\n"
        "  movups %xmm4, 208(%rax)\n"
        "  movups %xmm5, 224(%rax)\n"
        "  movups %xmm6, 240(%rax)\n"
        "  movups %xmm7, 256(%rax)\n"
        "  movups %xmm8, 272(%rax)\n"
        "  movups %xmm9, 288(%rax)\n"
        "  movups %xmm10, 304(%rax)\n"
        "  movups %xmm11, 320(%rax)\n"
        "  movups %xmm12, 336(%rax)\n"
        "  movups %xmm13, 352(%rax)\n"
        "  movups %xmm14, 368(%rax)\n"
        "  movups %xmm15, 384(%rax)\n"
        // Copy stack frame back to stack16
        "  mov g_tex_test_stack(%rip), %rcx\n"
        "  xor %eax, %eax\n"
        "2:\n"
        "  mov (%rsp, %rax, 8), %r8\n"
        "  mov %r8, (%rcx, %rax, 8)\n"
        "  inc %eax\n"
        "  cmp $16, %eax\n"
        "  jb 2b\n"
        "  mov g_tex_test_saved_rsp(%rip), %rsp\n"
        "  pop %r15\n"
        "  pop %r14\n"
        "  pop %r13\n"
        "  pop %r12\n"
        "  pop %rbp\n"
        "  pop %rbx\n"
        "  ret\n"

        // Mock bodies matching each prologue replay trampoline's exact frame!
        // 3. tex_update_residency: 8 pushes + sub $0xc8, %rsp (rsp is 16B-aligned)
        ".globl tex_mock_update_residency_body\n"
        ".p2align 4\n"
        "tex_mock_update_residency_body:\n"
        "  call mock_update_residency_body_c\n"
        "  add $0xc8, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r12\n"
        "  pop %r13\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n"

        // 4. tex_read_into: 6 pushes + sub $0x38, %rsp + mov 0x90(%rsp), %rsi (rsp is 16B-aligned; rsi = arg5)
        ".globl tex_mock_read_into_body\n"
        ".p2align 4\n"
        "tex_mock_read_into_body:\n"
        "  mov %rsi, 0x20(%rsp)\n"
        "  call mock_read_into_body_c\n"
        "  add $0x38, %rsp\n"
        "  pop %rbx\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r12\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n"

        // 5. tex_request: 8 pushes + sub $0x58, %rsp (rsp is 16B-aligned)
        ".globl tex_mock_request_body\n"
        ".p2align 4\n"
        "tex_mock_request_body:\n"
        "  call mock_request_body_c\n"
        "  add $0x58, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r12\n"
        "  pop %r13\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n"

        // 6. tex_publish: 5 pushes + sub $0xd0, %rsp + mov 8(%rcx), %rdi (rsp is 16B-aligned)
        ".globl tex_mock_publish_body\n"
        ".p2align 4\n"
        "tex_mock_publish_body:\n"
        "  mov %rdi, %r9\n"
        "  call mock_publish_body_c\n"
        "  add $0xd0, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r14\n"
        "  ret\n"

        // 7. tex_evict: 8 pushes + sub $0x28, %rsp (rsp is 16B-aligned)
        ".globl tex_mock_evict_body\n"
        ".p2align 4\n"
        "tex_mock_evict_body:\n"
        "  call mock_evict_body_c\n"
        "  add $0x28, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r12\n"
        "  pop %r13\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n"

        // 8. tex_retire: 4 pushes + sub $0x28, %rsp + mov (%rdx), %rax + mov %eax, %r9d (rsp is 16B-aligned)
        ".globl tex_mock_retire_body\n"
        ".p2align 4\n"
        "tex_mock_retire_body:\n"
        "  mov %rax, %r8\n"
        "  call mock_retire_body_c\n"
        "  add $0x28, %rsp\n"
        "  pop %rbx\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r14\n"
        "  ret\n"

        // 9. tex_detach: 5 pushes + sub $0x30, %rsp + mov (%rdx), %rsi (rsp is 16B-aligned)
        ".globl tex_mock_detach_body\n"
        ".p2align 4\n"
        "tex_mock_detach_body:\n"
        "  mov %rsi, %r8\n"
        "  call mock_detach_body_c\n"
        "  add $0x30, %rsp\n"
        "  pop %rbx\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n"

        // 10. tex_load_pool: 8 pushes + sub $0x288, %rsp (rsp is 16B-aligned)
        ".globl tex_mock_load_pool_body\n"
        ".p2align 4\n"
        "tex_mock_load_pool_body:\n"
        "  call mock_load_pool_body_c\n"
        "  add $0x288, %rsp\n"
        "  pop %rbx\n"
        "  pop %rbp\n"
        "  pop %rdi\n"
        "  pop %rsi\n"
        "  pop %r12\n"
        "  pop %r13\n"
        "  pop %r14\n"
        "  pop %r15\n"
        "  ret\n");

int main(int argc, char** argv) {
    const fs::path patch_dir = argc > 1 ? fs::path(argv[1]) : fs::path("native/host/patch/patches");
    const fs::path game_exe = argc > 2 ? fs::path(argv[2]) : fs::path{};

    vkx_test::skipped("all_10_stream_tex_patches_bind_uniquely_on_game_exe", "binds against the title's exe (vkx_check does)");

    // ---------------------------------------------------------------- Setup synthetic RAGE tables & bind all 10 hooks
    TextureRegistry::instance().reset();
    clear_thread_texture_request_tag();
    TextureRegistry::clear_active_view_context();

    alignas(16) uint8_t records_mem[16 * 0x38]{};
    const uint32_t kLayoutIdx = 3;
    const uint32_t kMultiLayoutIdx = 4;
    write_q24_record(records_mem + kLayoutIdx * 0x38);
    write_multi_slice_record(records_mem + kMultiLayoutIdx * 0x38);
    const GameStreamLayout q24 = GameStreamLayout::parse_raw(kLayoutIdx, records_mem + kLayoutIdx * 0x38);
    const GameStreamLayout multi = GameStreamLayout::parse_raw(kMultiLayoutIdx, records_mem + kMultiLayoutIdx * 0x38);

    alignas(16) uint8_t slots_mem[64 * 16]{};
    uint64_t slots_global = reinterpret_cast<uint64_t>(slots_mem);

    const uint64_t mid_resume_addr = reinterpret_cast<uint64_t>(&tex_test_mid_resume);
    StreamedTextureHooksTestBindings bindings{};
    bindings.create_resume = mid_resume_addr;
    bindings.commit_cap_resume = mid_resume_addr;
    bindings.update_residency_resume = reinterpret_cast<uint64_t>(&tex_mock_update_residency_body);
    bindings.read_into_resume = reinterpret_cast<uint64_t>(&tex_mock_read_into_body);
    bindings.request_resume = reinterpret_cast<uint64_t>(&tex_mock_request_body);
    bindings.publish_resume = reinterpret_cast<uint64_t>(&tex_mock_publish_body);
    bindings.evict_resume = reinterpret_cast<uint64_t>(&tex_mock_evict_body);
    bindings.retire_resume = reinterpret_cast<uint64_t>(&tex_mock_retire_body);
    bindings.detach_resume = reinterpret_cast<uint64_t>(&tex_mock_detach_body);
    bindings.load_pool_resume = reinterpret_cast<uint64_t>(&tex_mock_load_pool_body);
    bindings.slots_ptr = &slots_global;
    bindings.records_base = records_mem;
    streamed_texture_hooks_bind_for_test(bindings);

    auto fn_update_residency =
        reinterpret_cast<void(__attribute__((ms_abi))*)(void*)>(streamed_tex_update_residency_entry());
    auto fn_read_into = reinterpret_cast<void(__attribute__((ms_abi))*)(void*, uint64_t, uint64_t, uint64_t, uint64_t)>(
        streamed_tex_read_into_entry());
    auto fn_request =
        reinterpret_cast<void(__attribute__((ms_abi))*)(uint32_t*, uint64_t*)>(streamed_tex_request_entry());
    auto fn_publish =
        reinterpret_cast<void(__attribute__((ms_abi))*)(void*, int32_t, uint32_t)>(streamed_tex_publish_entry());
    auto fn_evict =
        reinterpret_cast<void(__attribute__((ms_abi))*)(uint32_t*, uint64_t*, int32_t*)>(streamed_tex_evict_entry());
    auto fn_retire =
        reinterpret_cast<void(__attribute__((ms_abi))*)(uint32_t*, uint64_t*)>(streamed_tex_retire_entry());
    auto fn_detach = reinterpret_cast<void*(__attribute__((ms_abi))*)(uint32_t*, void*)>(streamed_tex_detach_entry());
    auto fn_load_pool =
        reinterpret_cast<uint32_t(__attribute__((ms_abi))*)(const char*)>(streamed_tex_load_pool_entry());

    // Guest objects for texture A (created via AddMipSlotRefs, slot 7).
    const uint16_t kSlotA = 7;
    const uint64_t kDescHandleA = 0x50007000ull;
    const uint64_t kBackingVaA1 = 0x0000010010000000ull;
    const uint64_t kBackingVaA2 = 0x0000010020000000ull;
    const uint64_t kBackingVaB = 0x0000010030000000ull;
    alignas(16) uint8_t texA[0x58]{};
    alignas(16) uint8_t viewA_obj[0x28]{};
    alignas(16) uint8_t handleA[16]{};
    const uint64_t texA_ptr = reinterpret_cast<uint64_t>(texA);
    std::memcpy(viewA_obj + 0x08, &texA_ptr, 8);
    std::memcpy(viewA_obj + 0x18, &kDescHandleA, 8);
    write_guest_texture(texA, 0, 0, 0, viewA_obj, q24.desc);
    write_guest_handle(handleA, kLayoutIdx, kSlotA);
    const uint64_t handleA_ptr = reinterpret_cast<uint64_t>(handleA);

    // ---------------------------------------------------------------- 2. stream.tex_create
    {
        slots_mem[kSlotA * 16 + 0x0e] = 0x55; // must be cleared to 0 by replayed `mov [r15+r12+0xe], dl`
        RegState in{}, out{};
        init_sentinels(in);
        in.rax = texA_ptr;
        in.rbx = handleA_ptr;
        in.r12 = uint64_t(kSlotA) << 4;
        in.r14 = reinterpret_cast<uint64_t>(records_mem + kLayoutIdx * 0x38 + 8);
        in.r15 = reinterpret_cast<uint64_t>(slots_mem);
        uint64_t stack16[16]{};
        tex_test_run_mid_stub(&in, &out, streamed_tex_create_entry(), stack16);

        uint64_t stored_tex = 0;
        std::memcpy(&stored_tex, slots_mem + kSlotA * 16, 8);
        int bad_xmm = -1;
        StreamedTextureSnapshot snap{};
        const bool found = TextureRegistry::instance().lookup(texA_ptr, snap);
        const bool ok = found && stored_tex == texA_ptr && slots_mem[kSlotA * 16 + 0x0e] == 0 && out.rax == kSlotA &&
                        out.rdx == 0 && out.rbx == in.rbx && out.rcx == in.rcx && out.rsi == in.rsi &&
                        out.rdi == in.rdi && out.rbp == in.rbp && out.r8 == in.r8 && out.r9 == in.r9 &&
                        out.r10 == in.r10 && out.r11 == in.r11 && out.r12 == in.r12 && out.r13 == in.r13 &&
                        out.r14 == in.r14 && out.r15 == in.r15 && out.rsp == g_tex_test_entry_rsp &&
                        xmm_equal(in, out, bad_xmm) && snap.slot_index == kSlotA && snap.layout_index == kLayoutIdx &&
                        snap.persistent_desc_handle == kDescHandleA && snap.layout.desc == q24.desc;
        report("stub_tex_create_replays_and_registers_texture", ok,
               "found=" + std::to_string(found) + " eax=" + std::to_string(out.rax) +
                   " bad_xmm=" + std::to_string(bad_xmm));
    }

    // ---------------------------------------------------------------- 3. stream.tex_update_residency + nested publish
    // ActiveViewContext save/restore (EvictMips -> CopyNullSrv -> PublishStreamedSrv inside UpdateResidency).
    {
        SyntheticBatch batch{};
        batch.init(4, 0, 0);
        bool saw_stream_create_before = false;
        bool saw_publish_inside = false;
        bool saw_stream_create_restored = false;
        void* saw_batch = nullptr;

        g_mock_publish_cb = [&](void*, int32_t min_mip, uint32_t, uint64_t) {
            const auto& ctx = TextureRegistry::active_view_context();
            saw_publish_inside = (ctx.kind == ActiveViewContext::Kind::Publish && ctx.texture_ptr == texA_ptr &&
                                  ctx.min_mip == uint32_t(min_mip));
        };
        g_mock_update_residency_cb = [&](void* b) {
            saw_batch = b;
            saw_stream_create_before =
                (TextureRegistry::active_view_context().kind == ActiveViewContext::Kind::StreamCreate);
            // Nested Publish (matches min_mip_for_rank(0) = 10 -> 0 mismatches).
            fn_publish(viewA_obj, static_cast<int32_t>(q24.min_mip_for_rank(0)), 0);
            saw_stream_create_restored =
                (TextureRegistry::active_view_context().kind == ActiveViewContext::Kind::StreamCreate);
        };

        fn_update_residency(batch.batch_mem);
        g_mock_update_residency_cb = nullptr;
        g_mock_publish_cb = nullptr;

        const bool ok = saw_batch == batch.batch_mem && saw_stream_create_before && saw_publish_inside &&
                        saw_stream_create_restored &&
                        TextureRegistry::active_view_context().kind == ActiveViewContext::Kind::None &&
                        TextureRegistry::instance().stats().total_mismatches() == 0;
        report("wrap_tex_update_residency_scopes_stream_create_and_restores_across_nested_publish", ok);
    }

    // ---------------------------------------------------------------- 4. stream.tex_read_into fast path + all 3
    // EnqueueMipReads paths (block, single-slice, multi-slice loop + floor-crossing + null-handle TLS safety)
    {
        // (a) Fast-path outside streamer: forwards all 5 MS-ABI args (including stack arg5 read_bytes) untagged.
        bool fast_ok = false;
        g_mock_read_into_cb = [&](void* pf, uint64_t foff, uint64_t bva, uint64_t doff, uint64_t rbytes) {
            fast_ok = (pf == reinterpret_cast<void*>(0x1111ull) && foff == 0x2222ull && bva == 0x3333ull &&
                       doff == 0x4444ull && rbytes == 0x5555ull && !current_thread_texture_request_tag().valid());
        };
        fn_read_into(reinterpret_cast<void*>(0x1111ull), 0x2222ull, 0x3333ull, 0x4444ull, 0x5555ull);
        g_mock_read_into_cb = nullptr;

        // (b) Block path (target_rank = 1 <= floor_rank = 1).
        alignas(16) uint8_t tempTex[0x58]{};
        write_guest_texture(tempTex, kBackingVaA1, 352u * 4u, 0x400u, viewA_obj, q24.desc);
        StreamedTextureRequestTag tag_block{};
        bool block_cleared = false;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            tag_block = current_thread_texture_request_tag();
        };
        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            fn_read_into(reinterpret_cast<void*>(0x5555ull), 0x6666ull, kBackingVaA1, 0, 0x10000ull);
            block_cleared = !current_thread_texture_request_tag().valid();
        };
        uint64_t req_block[2] = {handleA_ptr | (1ull << 61), reinterpret_cast<uint64_t>(tempTex)};
        fn_request(reinterpret_cast<uint32_t*>(handleA), req_block);
        const bool block_ok = block_cleared && tag_block.valid() && tag_block.texture_ptr == texA_ptr &&
                              tag_block.slot_index == kSlotA && tag_block.is_block_path == 1 &&
                              tag_block.group_first == 3 && tag_block.group_last == 3 && tag_block.target_rank == 1 &&
                              tag_block.dest_offset == 0 && tag_block.read_bytes == 0x10000u;

        // (c) Single-slice above-floor path WITH floor crossing (cur_rank = 1 <= floor = 1 -> target_rank = 3 > floor):
        // EnqueueMipReads resets eff_cur_rank = 0 so start_grp = group_for_rank(1) = 3 and target_grp =
        // group_for_rank(3) = 1.
        StreamedTextureRequestTag tag_single{};
        bool single_cleared = false;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            tag_single = current_thread_texture_request_tag();
        };
        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            fn_read_into(reinterpret_cast<void*>(0x1111ull), 0x2222ull, kBackingVaA1, 0x100000ull, 0x60000ull);
            single_cleared = !current_thread_texture_request_tag().valid();
        };
        uint64_t req_single[2] = {handleA_ptr | 1ull | (3ull << 61), kBackingVaA1};
        fn_request(reinterpret_cast<uint32_t*>(handleA), req_single);
        const bool single_ok = single_cleared && tag_single.valid() && tag_single.texture_ptr == texA_ptr &&
                               tag_single.is_block_path == 0 && tag_single.slice_index == 0 &&
                               tag_single.group_first == 1 && tag_single.group_last == 3 &&
                               tag_single.target_rank == 3 && tag_single.dest_offset == 0x100000u &&
                               tag_single.read_bytes == 0x60000u;

        // (d) Multi-slice loop path (slice_count = 2, cur_rank = 1 -> target_rank = 3 across floor_rank = 1):
        // eff_cur_rank resets to 0, so outer loop runs rank = 1, 2, 3 (groups 3, 2, 1), inner loop slice = 0, 1 (6
        // reads).
        const uint16_t kSlotM = 11;
        const uint64_t kBackingVaM = 0x0000010040000000ull;
        alignas(16) uint8_t texM[0x58]{};
        alignas(16) uint8_t viewM_obj[0x28]{};
        alignas(16) uint8_t handleM[16]{};
        const uint64_t texM_ptr = reinterpret_cast<uint64_t>(texM);
        const uint64_t descHandleM = 0x5000b000ull;
        std::memcpy(viewM_obj + 0x08, &texM_ptr, 8);
        std::memcpy(viewM_obj + 0x18, &descHandleM, 8);
        write_guest_texture(texM, kBackingVaM, 704u * 4u, 0x400u, viewM_obj, multi.desc);
        write_guest_handle(handleM, kMultiLayoutIdx, kSlotM);
        std::memcpy(slots_mem + kSlotM * 16, &texM_ptr, 8);
        TextureRegistry::instance().on_create(texM_ptr, reinterpret_cast<uint64_t>(handleM), kSlotM, multi, descHandleM,
                                              kBackingVaM, multi.total_bytes, CreateSource::AddMipSlotRefs);

        std::vector<StreamedTextureRequestTag> loop_tags;
        bool loop_cleared_each = true;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            loop_tags.push_back(current_thread_texture_request_tag());
        };
        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            for (uint8_t r = 1; r <= 3; ++r) {
                const uint8_t grp = multi.group_for_rank(r);
                const uint64_t rbytes = uint64_t(multi.group_page_counts[grp]) << 12;
                for (uint16_t s = 0; s < multi.slice_count; ++s) {
                    const uint64_t doff = uint64_t(uint32_t(s) * multi.pages_per_slice + multi.group_start_pages[grp])
                                          << 12;
                    fn_read_into(reinterpret_cast<void*>(0x3333ull), 0x4444ull, kBackingVaM, doff, rbytes);
                    loop_cleared_each &= !current_thread_texture_request_tag().valid();
                }
            }
        };
        uint64_t req_multi[2] = {reinterpret_cast<uint64_t>(handleM) | 1ull | (3ull << 61), kBackingVaM};
        fn_request(reinterpret_cast<uint32_t*>(handleM), req_multi);

        bool multi_ok = loop_cleared_each && loop_tags.size() == 6;
        if (multi_ok) {
            size_t k = 0;
            for (uint8_t r = 1; r <= 3; ++r) {
                const uint8_t grp = multi.group_for_rank(r);
                for (uint16_t s = 0; s < multi.slice_count; ++s) {
                    const auto& t = loop_tags[k++];
                    multi_ok &= t.valid() && t.texture_ptr == texM_ptr && t.slot_index == kSlotM &&
                                t.group_first == grp && t.group_last == grp && t.slice_index == s &&
                                t.target_rank == r && t.is_block_path == 0;
                }
            }
        }
        // Clean up texM so later shutdown audit sees exact expected live set.
        TextureRegistry::instance().on_detach(texM_ptr, reinterpret_cast<uint64_t>(handleM), kSlotM);
        std::memset(slots_mem + kSlotM * 16, 0, 16);

        // (e) Null handle/request call to host_tex_request_wrap must not corrupt TLS.
        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            fn_read_into(reinterpret_cast<void*>(0x9999ull), 0, kBackingVaA1, 0, 0x1000ull);
        };
        bool null_req_untagged = false;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            null_req_untagged = !current_thread_texture_request_tag().valid();
        };
        fn_request(nullptr, nullptr);
        g_mock_request_cb = nullptr;
        g_mock_read_into_cb = nullptr;

        report("wrap_tex_read_into_fast_path_and_all_enqueue_paths_tag_and_clear",
               fast_ok && block_ok && single_ok && multi_ok && null_req_untagged);
    }

    // ---------------------------------------------------------------- 5. Path 1B create via stream.tex_request
    // (slot->texture == NULL)
    const uint16_t kSlotB = 9;
    alignas(16) uint8_t texB[0x58]{};
    alignas(16) uint8_t viewB_obj[0x28]{};
    alignas(16) uint8_t handleB[16]{};
    const uint64_t texB_ptr = reinterpret_cast<uint64_t>(texB);
    {
        const uint64_t descHandleB = 0x50009000ull;
        std::memcpy(viewB_obj + 0x08, &texB_ptr, 8);
        std::memcpy(viewB_obj + 0x18, &descHandleB, 8);
        write_guest_texture(texB, kBackingVaB, 352u * 4u, 0x400u, viewB_obj, q24.desc);
        write_guest_handle(handleB, kLayoutIdx, kSlotB);
        uint64_t reqB[2] = {reinterpret_cast<uint64_t>(handleB) | (3ull << 61), texB_ptr};

        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            // Simulate EnqueueMipReads storing slot->texture = texB_ptr.
            std::memcpy(slots_mem + kSlotB * 16, &texB_ptr, 8);
        };
        fn_request(reinterpret_cast<uint32_t*>(handleB), reqB);
        g_mock_request_cb = nullptr;

        StreamedTextureSnapshot snapB{};
        const bool found = TextureRegistry::instance().lookup(texB_ptr, snapB);
        const auto st = TextureRegistry::instance().stats();
        const bool ok = found && snapB.slot_index == kSlotB && snapB.requested_rank == 3 &&
                        snapB.backing_gpu_va == kBackingVaB && st.created_enqueue_reads == 1;
        report("stub_tex_request_path1b_registers_null_slot_texture", ok);
    }

    // ---------------------------------------------------------------- 6. UpdateResidency downgrade ring match
    // (including ring wraparound: cap=4, start=3, end=2 -> visits indices 3, 0, 1)
    {
        SyntheticBatch batch{};
        batch.init(/*cap=*/4, /*start_idx=*/3, /*end_idx=*/2);
        // idx 3: upgrade (cur=0 -> target=2), must be skipped by downgrade matcher.
        batch.set_entry(3, handleA_ptr | (2ull << 61), kBackingVaA1);
        // idx 0: downgrade A (cur=2 -> target=1 <= floor=1), word1 = kBackingVaA2.
        batch.set_entry(0, handleA_ptr | 2ull | (1ull << 61), kBackingVaA2);
        // idx 1: downgrade B (cur=3 -> target=1 <= floor=1), word1 = kBackingVaB + 0x10000.
        const uint64_t kBackingVaB2 = kBackingVaB + 0x10000ull;
        batch.set_entry(1, reinterpret_cast<uint64_t>(handleB) | 3ull | (1ull << 61), kBackingVaB2);

        std::vector<StreamedTextureRequestTag> down_tags;
        bool cleared_between = true;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            down_tags.push_back(current_thread_texture_request_tag());
        };
        g_mock_update_residency_cb = [&](void*) {
            // UpdateResidency Loop 2 processes idx 0 downgrade then idx 1 downgrade.
            fn_read_into(reinterpret_cast<void*>(0x7777ull), 0x8888ull, kBackingVaA2, 0, 0x10000ull);
            cleared_between &= !current_thread_texture_request_tag().valid();
            fn_read_into(reinterpret_cast<void*>(0x7778ull), 0x8899ull, kBackingVaB2, 0, 0x10000ull);
            cleared_between &= !current_thread_texture_request_tag().valid();
        };

        const uint64_t prev_down = TextureRegistry::instance().stats().requests_downgrade_read;
        fn_update_residency(batch.batch_mem);
        g_mock_update_residency_cb = nullptr;
        g_mock_read_into_cb = nullptr;

        const bool ok = cleared_between && down_tags.size() == 2 &&
                        TextureRegistry::instance().stats().requests_downgrade_read == prev_down + 2 &&
                        down_tags[0].valid() && down_tags[0].texture_ptr == texA_ptr &&
                        down_tags[0].backing_gpu_va == kBackingVaA2 && down_tags[0].target_rank == 1 &&
                        down_tags[0].is_block_path == 1 && down_tags[0].group_first == 3 &&
                        down_tags[0].group_last == 3 && down_tags[1].valid() && down_tags[1].texture_ptr == texB_ptr &&
                        down_tags[1].backing_gpu_va == kBackingVaB2 && down_tags[1].target_rank == 1 &&
                        down_tags[1].is_block_path == 1 && !current_thread_texture_request_tag().valid();
        report("wrap_tex_read_into_downgrade_ring_wraparound_tags_and_clears", ok);
    }

    // ---------------------------------------------------------------- 7. stream.tex_commit_cap
    {
        RegState in{}, out{};
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(slots_mem + kSlotA * 16);
        in.rdx = 2; // new cap_rank = 2
        in.rdi = handleA_ptr;
        uint64_t stack16[16]{};
        tex_test_run_mid_stub(&in, &out, streamed_tex_commit_cap_entry(), stack16);

        int bad_xmm = -1;
        StreamedTextureSnapshot snap{};
        TextureRegistry::instance().lookup(texA_ptr, snap);
        const bool ok = slots_mem[kSlotA * 16 + 0x0e] == 2 && out.rcx == kLayoutIdx &&
                        out.r8 == uint64_t(kLayoutIdx) * 0x38u && snap.cap_rank == 2 &&
                        out.rsp == g_tex_test_entry_rsp && xmm_equal(in, out, bad_xmm);
        report("stub_tex_commit_cap_replays_and_updates_cap_rank", ok);
    }

    // ---------------------------------------------------------------- 8. stream.tex_publish + slot-70 cross-check
    {
        // Simulate texA now pointing at kBackingVaA1 after ApplyMipResidency.
        write_guest_texture(texA, kBackingVaA1, 352u * 4u, 0x400u, viewA_obj, q24.desc);
        TextureRegistry::instance().on_mip_residency(texA_ptr, handleA_ptr, kSlotA, kLayoutIdx, 0, kBackingVaA1,
                                                     q24.total_bytes, 0, 2, 2, 2);

        alignas(16) uint8_t viewA[0x28]{};
        std::memcpy(viewA + 0x08, &texA_ptr, 8);
        std::memcpy(viewA + 0x18, &kDescHandleA, 8);

        bool saw_publish_ctx = false;
        uint64_t saw_rdi = 0;
        g_mock_publish_cb = [&](void*, int32_t min_mip, uint32_t, uint64_t rdi_val) {
            saw_rdi = rdi_val;
            const auto& ctx = TextureRegistry::active_view_context();
            saw_publish_ctx = (ctx.kind == ActiveViewContext::Kind::Publish && ctx.texture_ptr == texA_ptr &&
                               ctx.min_mip == uint32_t(min_mip) && ctx.desc_handle == kDescHandleA);
        };

        fn_publish(viewA, /*min_mip=*/2, /*srv_mode=*/0);
        g_mock_publish_cb = nullptr;

        const auto st = TextureRegistry::instance().stats();
        const bool ok = saw_publish_ctx && saw_rdi == texA_ptr &&
                        TextureRegistry::active_view_context().kind == ActiveViewContext::Kind::None &&
                        st.publish_views == 2 && st.total_mismatches() == 0;
        report("stub_tex_publish_scopes_ctx_and_matches_slot70_zero_mismatch", ok);
    }

    // ---------------------------------------------------------------- 9. stream.tex_retire (normal + concurrent-commit
    // race)
    {
        slots_mem[kSlotA * 16 + 0x0b] = 1;
        slots_mem[kSlotA * 16 + 0x0c] = 2;
        slots_mem[kSlotA * 16 + 0x0e] = 2;
        uint64_t rec[2] = {handleA_ptr | 2ull | (1ull << 61), kBackingVaA1};
        uint64_t saw_rax = 0;
        uint32_t saw_r9d = 0;
        g_mock_publish_cb = [&](void*, int32_t, uint32_t, uint64_t) {};
        g_mock_retire_cb = [&](uint32_t*, uint64_t*, uint64_t rax_v, uint32_t r9d_v) {
            saw_rax = rax_v;
            saw_r9d = r9d_v;
            slots_mem[kSlotA * 16 + 0x0c] = 1;
            slots_mem[kSlotA * 16 + 0x0e] = 1;
            slots_mem[kSlotA * 16 + 0x0b] = 0;
            fn_publish(viewA_obj, static_cast<int32_t>(q24.min_mip_for_rank(1)), 0);
        };

        fn_retire(reinterpret_cast<uint32_t*>(handleA), rec);

        StreamedTextureSnapshot snap1{};
        TextureRegistry::instance().lookup(texA_ptr, snap1);
        const bool normal_ok = saw_rax == rec[0] && saw_r9d == uint32_t(rec[0]) && snap1.completed_rank == 1 &&
                               snap1.cap_rank == 1 && TextureRegistry::instance().stats().total_mismatches() == 0;

        slots_mem[kSlotA * 16 + 0x0b] = 2;
        slots_mem[kSlotA * 16 + 0x0e] = 0;
        TextureRegistry::instance().on_commit_cap(texA_ptr, kSlotA, 0);
        g_mock_retire_cb = [&](uint32_t*, uint64_t*, uint64_t, uint32_t) {
            slots_mem[kSlotA * 16 + 0x0c] = 1;
            slots_mem[kSlotA * 16 + 0x0b] = 1;
        };
        fn_retire(reinterpret_cast<uint32_t*>(handleA), rec);
        g_mock_retire_cb = nullptr;
        g_mock_publish_cb = nullptr;

        StreamedTextureSnapshot snap2{};
        TextureRegistry::instance().lookup(texA_ptr, snap2);
        const bool race_ok = snap2.completed_rank == 1 && snap2.cap_rank == 0 &&
                             TextureRegistry::instance().stats().retires_total == 2 &&
                             TextureRegistry::instance().stats().total_mismatches() == 0;
        report("stub_tex_retire_replays_and_handles_concurrent_commit", normal_ok && race_ok);
    }

    // ---------------------------------------------------------------- 10. stream.tex_evict (partial cap-only +
    // downgrade + evict-destroy + ABA pointer-reuse guard)
    {
        int32_t delta = 0;

        // (a) Partial eviction at 0x1443c4f7f
        slots_mem[kSlotA * 16 + 0x0c] = 3;
        slots_mem[kSlotA * 16 + 0x0e] = 3;
        host::storage::StorageRequestCompletedInfo sinfo{};
        sinfo.tag.texture_ptr = texA_ptr;
        sinfo.tag.handle_ptr = handleA_ptr;
        sinfo.tag.layout_index = kLayoutIdx;
        sinfo.tag.slot_index = kSlotA;
        sinfo.tag.group_first = 0;
        sinfo.tag.group_last = 3;
        sinfo.tag.target_rank = 3;
        sinfo.dest_size = 65536;
        sinfo.hresult = 0;
        TextureRegistry::instance().on_storage_completed(sinfo);

        uint64_t req_partial[2] = {handleA_ptr | 3ull | (2ull << 61), 0};
        g_mock_evict_cb = [&](uint32_t*, uint64_t*, int32_t*) { slots_mem[kSlotA * 16 + 0x0e] = 2; };
        fn_evict(reinterpret_cast<uint32_t*>(handleA), req_partial, &delta);
        StreamedTextureSnapshot snapPartial{};
        const bool partial_live = TextureRegistry::instance().lookup(texA_ptr, snapPartial);
        const uint8_t keep_grp = q24.group_for_rank(2);
        const uint8_t expect_kept_mask = static_cast<uint8_t>(0x0fu & (0xffu << keep_grp));
        const bool partial_ok = partial_live && snapPartial.cap_rank == 2 && snapPartial.completed_rank == 3 &&
                                snapPartial.arrived_group_mask == expect_kept_mask;

        // (b) Downgrade (slot->texture stays live)
        uint64_t req_ev[2] = {handleA_ptr | 2ull | (1ull << 61), 0};
        g_mock_evict_cb = [&](uint32_t*, uint64_t*, int32_t*) {
            slots_mem[kSlotA * 16 + 0x0c] = 1;
            slots_mem[kSlotA * 16 + 0x0e] = 1;
        };
        fn_evict(reinterpret_cast<uint32_t*>(handleA), req_ev, &delta);

        StreamedTextureSnapshot snapA{};
        const bool still_live = TextureRegistry::instance().lookup(texA_ptr, snapA);

        // (c) Destroy via EvictMips on slot 9 (texB): mock body zeroes slot->texture
        uint64_t req_evB[2] = {reinterpret_cast<uint64_t>(handleB) | 3ull, 0}; // target_rank = 0
        g_mock_evict_cb = [&](uint32_t*, uint64_t*, int32_t*) { std::memset(slots_mem + kSlotB * 16, 0, 16); };
        fn_evict(reinterpret_cast<uint32_t*>(handleB), req_evB, &delta);
        g_mock_evict_cb = nullptr;

        StreamedTextureSnapshot snapB{};
        const bool b_gone = !TextureRegistry::instance().lookup(texB_ptr, snapB);
        const auto st = TextureRegistry::instance().stats();
        const bool ok = partial_ok && still_live && b_gone && st.destroyed_evict == 1 && st.evicts_total == 3 &&
                        st.total_mismatches() == 0;
        report("stub_tex_evict_handles_partial_cap_downgrade_and_destroy", ok);

        // (d) ABA pointer-reuse guard: register texC on slot 14; during host_orig_tex_evict, zero slot 14 AND
        // simulate concurrent AddMipSlotRefs reusing texC's exact address on slot 15. on_evict_complete MUST NOT
        // destroy the newly-created slot 15 entry!
        const uint16_t kSlotC1 = 14;
        const uint16_t kSlotC2 = 15;
        alignas(16) uint8_t texC[0x58]{};
        alignas(16) uint8_t viewC_obj[0x28]{};
        alignas(16) uint8_t handleC1[16]{};
        alignas(16) uint8_t handleC2[16]{};
        const uint64_t texC_ptr = reinterpret_cast<uint64_t>(texC);
        const uint64_t descHandleC = 0x5000c000ull;
        std::memcpy(viewC_obj + 0x08, &texC_ptr, 8);
        std::memcpy(viewC_obj + 0x18, &descHandleC, 8);
        write_guest_texture(texC, 0, 0, 0, viewC_obj, q24.desc);
        write_guest_handle(handleC1, kLayoutIdx, kSlotC1);
        write_guest_handle(handleC2, kLayoutIdx, kSlotC2);
        std::memcpy(slots_mem + kSlotC1 * 16, &texC_ptr, 8);
        TextureRegistry::instance().on_create(texC_ptr, reinterpret_cast<uint64_t>(handleC1), kSlotC1, q24, descHandleC,
                                              0, 0, CreateSource::AddMipSlotRefs);
        const uint32_t gen_before = TextureRegistry::instance().generation_of(texC_ptr);
        const uint64_t destroyed_evict_before = TextureRegistry::instance().stats().destroyed_evict;

        uint64_t req_aba[2] = {reinterpret_cast<uint64_t>(handleC1) | 2ull, 0};
        g_mock_evict_cb = [&](uint32_t*, uint64_t*, int32_t*) {
            // EvictMips releases texC and clears slot C1; concurrent thread immediately reuses texC on slot C2!
            std::memset(slots_mem + kSlotC1 * 16, 0, 16);
            std::memcpy(slots_mem + kSlotC2 * 16, &texC_ptr, 8);
            TextureRegistry::instance().on_create(texC_ptr, reinterpret_cast<uint64_t>(handleC2), kSlotC2, q24,
                                                  descHandleC + 0x20, 0, 0, CreateSource::AddMipSlotRefs);
        };
        fn_evict(reinterpret_cast<uint32_t*>(handleC1), req_aba, &delta);
        g_mock_evict_cb = nullptr;

        StreamedTextureSnapshot snapC{};
        const bool c_preserved = TextureRegistry::instance().lookup(texC_ptr, snapC);
        const bool aba_ok = c_preserved && snapC.slot_index == kSlotC2 &&
                            snapC.handle_ptr == reinterpret_cast<uint64_t>(handleC2) &&
                            snapC.generation == gen_before + 1u &&
                            TextureRegistry::instance().stats().destroyed_evict == destroyed_evict_before &&
                            TextureRegistry::instance().stats().total_mismatches() == 0;
        // Clean up texC so live_now returns to 1 (texA only) for detach/shutdown tests.
        TextureRegistry::instance().on_detach(texC_ptr, reinterpret_cast<uint64_t>(handleC2), kSlotC2);
        std::memset(slots_mem + kSlotC2 * 16, 0, 16);
        report("wrap_tex_evict_aba_guard_preserves_reused_texture_pointer", aba_ok);
    }

    // ---------------------------------------------------------------- 11. stream.tex_detach
    {
        uint64_t saw_rsi = 0;
        g_mock_detach_cb = [&](uint32_t*, void* slot, uint64_t rsi_v) -> void* {
            saw_rsi = rsi_v;
            std::memset(slot, 0, 8);
            return reinterpret_cast<void*>(rsi_v);
        };
        void* ret = fn_detach(reinterpret_cast<uint32_t*>(handleA), slots_mem + kSlotA * 16);
        g_mock_detach_cb = nullptr;

        StreamedTextureSnapshot snapA{};
        const bool a_gone = !TextureRegistry::instance().lookup(texA_ptr, snapA);
        const auto st = TextureRegistry::instance().stats();
        const bool ok = (reinterpret_cast<uint64_t>(ret) == texA_ptr) && saw_rsi == texA_ptr && a_gone &&
                        st.destroyed_detach == 3 && st.live_now == 0;
        report("stub_tex_detach_destroys_entry_and_returns_texture", ok);
    }

    // ---------------------------------------------------------------- 12. Shutdown audit (clean + leaked +
    // table_cleared)
    {
        streamed_texture_hooks_audit_shutdown();
        const bool clean_ok = TextureRegistry::instance().stats().mismatch(MismatchKind::LeakedAtShutdown) == 0 &&
                              !TextureRegistry::instance().stats().shutdown_audit_table_cleared;

        // Register a texture via tex_create, then wipe its slot behind the host's back -> audit must catch it!
        RegState in{}, out{};
        init_sentinels(in);
        in.rax = texA_ptr;
        in.rbx = handleA_ptr;
        in.r12 = uint64_t(kSlotA) << 4;
        in.r14 = reinterpret_cast<uint64_t>(records_mem + kLayoutIdx * 0x38 + 8);
        in.r15 = reinterpret_cast<uint64_t>(slots_mem);
        uint64_t stack16[16]{};
        tex_test_run_mid_stub(&in, &out, streamed_tex_create_entry(), stack16);
        std::memset(slots_mem + kSlotA * 16, 0, 8); // unhooked destroy
        streamed_texture_hooks_audit_shutdown();
        const auto st_leak = TextureRegistry::instance().stats();
        const bool caught_leak =
            st_leak.mismatch(MismatchKind::LeakedAtShutdown) == 1 && st_leak.checked_shutdown_slots == 1;

        // Simulate grcTextureStreamer_Shutdown (0x143bde3ef) zeroing g_texStreamMipSlots -> audit notes table_cleared!
        slots_global = 0;
        streamed_texture_hooks_audit_shutdown();
        const bool cleared_ok = TextureRegistry::instance().stats().shutdown_audit_table_cleared;
        report("shutdown_audit_clean_leaked_and_table_cleared", clean_ok && caught_leak && cleared_ok);
    }

    // ---------------------------------------------------------------- 13. stream.tex_load_pool -> FlushBlocking tag
    // isolation (catalog tag armed ONLY inside direct LoadPool ReadInto, never leaked into FlushBlocking!)
    {
        TextureRegistry::instance().reset();
        slots_global = reinterpret_cast<uint64_t>(slots_mem);
        std::memcpy(slots_mem + kSlotA * 16, &texA_ptr, 8);
        TextureRegistry::instance().on_create(texA_ptr, handleA_ptr, kSlotA, q24, kDescHandleA, kBackingVaA1,
                                              q24.total_bytes, CreateSource::AddMipSlotRefs);

        bool untagged_on_entry = false;
        bool untagged_during_flush_idle = false;
        StreamedTextureRequestTag tag_during_flush_upgrade{};
        StreamedTextureRequestTag tag_during_flush_downgrade{};
        StreamedTextureRequestTag tag_during_catalog_read{};
        bool cleared_after_catalog_read = false;
        const char* saw_path = nullptr;

        SyntheticBatch flush_batch{};
        flush_batch.init(/*cap=*/4, /*start_idx=*/0, /*end_idx=*/2);
        flush_batch.set_entry(0, handleA_ptr | (1ull << 61), kBackingVaA1);        // upgrade
        flush_batch.set_entry(1, handleA_ptr | 2ull | (1ull << 61), kBackingVaA2); // downgrade

        int read_phase = 0;
        g_mock_read_into_cb = [&](void*, uint64_t, uint64_t, uint64_t, uint64_t) {
            const auto t = current_thread_texture_request_tag();
            if (read_phase == 1)
                tag_during_flush_upgrade = t;
            else if (read_phase == 2)
                tag_during_flush_downgrade = t;
            else if (read_phase == 3)
                tag_during_catalog_read = t;
        };
        g_mock_request_cb = [&](uint32_t*, uint64_t*) {
            read_phase = 1;
            fn_read_into(reinterpret_cast<void*>(0x1001ull), 0, kBackingVaA1, 0, 0x10000ull);
        };
        g_mock_update_residency_cb = [&](void*) {
            // (1) Upgrade inside FlushBlocking -> UpdateResidency -> EnqueueMipReads -> ReadInto
            uint64_t req_up[2] = {handleA_ptr | (1ull << 61), 0};
            fn_request(reinterpret_cast<uint32_t*>(handleA), req_up);
            // (2) Idle between reads inside FlushBlocking -> MUST NOT carry is_catalog_read!
            untagged_during_flush_idle = !current_thread_texture_request_tag().valid();
            // (3) Downgrade inside FlushBlocking -> UpdateResidency -> ReadInto
            read_phase = 2;
            fn_read_into(reinterpret_cast<void*>(0x1002ull), 0, kBackingVaA2, 0, 0x10000ull);
        };
        g_mock_load_pool_cb = [&](const char* path) -> uint32_t {
            saw_path = path;
            // Entry to LoadPool must NOT arm is_catalog_read globally before ReadInto.
            untagged_on_entry = !current_thread_texture_request_tag().valid();
            // Simulate grcTextureStreamer_FlushBlocking running UpdateResidency on this thread.
            fn_update_residency(flush_batch.batch_mem);
            // Simulate direct LoadPool catalog ReadAt -> ReadInto (outside UpdateResidency / EnqueueMipReads).
            read_phase = 3;
            fn_read_into(reinterpret_cast<void*>(0x1003ull), 0, 0x7fff00001000ull, 0, 16);
            cleared_after_catalog_read = !current_thread_texture_request_tag().valid();
            return 0x19u;
        };

        const char* kPoolPath = "data:/ttdb/vehicles/ttdb_vehicles.ttpf";
        const uint32_t ret = fn_load_pool(kPoolPath);
        g_mock_load_pool_cb = nullptr;
        g_mock_update_residency_cb = nullptr;
        g_mock_request_cb = nullptr;
        g_mock_read_into_cb = nullptr;

        const bool cleared_after = !current_thread_texture_request_tag().valid();
        const bool ok =
            ret == 0x19u && saw_path == kPoolPath && untagged_on_entry && untagged_during_flush_idle &&
            tag_during_flush_upgrade.is_texel_upload() && tag_during_flush_upgrade.is_catalog_read == 0 &&
            tag_during_flush_upgrade.texture_ptr == texA_ptr && tag_during_flush_downgrade.is_texel_upload() &&
            tag_during_flush_downgrade.is_catalog_read == 0 && tag_during_flush_downgrade.texture_ptr == texA_ptr &&
            tag_during_catalog_read.valid() && tag_during_catalog_read.is_catalog_read == 1 &&
            tag_during_catalog_read.texture_ptr == 0 && cleared_after_catalog_read && cleared_after;
        report("wrap_tex_load_pool_isolates_catalog_tag_from_flush_blocking", ok);
    }

    return host::test::failures() ? 1 : 0;
}
