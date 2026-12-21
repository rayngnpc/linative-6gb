// Ported from the shared port's host/app/tests/test_rt_pool_hooks.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Patch, stub ABI, and end-to-end RAGE-layout tests for the observe-only RT-pool hooks (rt_pool_hooks.h).
// Drives all 7 assembly stubs in rt_pool_hooks_stubs.S against synthetic guest structs matching the exact RAGE
// memory layouts (grcTexture, grcBuffer, extra_data tagged chain, 0x18-byte CommitGroup records, gfxContext),
// verifies GPR/flags/YMM preservation and exact stock replay, and checks TOML patch definitions parse cleanly.

#include "test_support/check.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/rt_registry.h"
#include "vkx_rules.h"
#include "rt_pool_hooks.h"
#include "test_support/insn_count.h"

#include <array>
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

// Synthetic RAGE extra_data nodes (8-byte aligned).
struct alignas(16) FakeTag0Name {
    uint64_t link; // next | 0
    char text[32];
};
struct alignas(16) FakeTag5Key {
    uint64_t link; // next | 5
    uint64_t key;
};
struct alignas(16) FakeTag2PoolNode {
    uint64_t link;      // +0x00: next | 2
    uint32_t first;     // +0x08 (pool_node +0x20)
    uint32_t last;      // +0x0c (pool_node +0x24)
    uint8_t committed;  // +0x10
    uint8_t pool_idx;   // +0x11
    uint16_t node_idx;  // +0x12
    uint32_t alias_cnt; // +0x14
};

// Synthetic grcTexture (0x50 bytes, native/names/structs.toml).
struct alignas(16) FakeGrcTexture {
    uint8_t raw[0x50]{};
    void set_u16(size_t off, uint16_t v) { std::memcpy(raw + off, &v, 2); }
    void set_u8(size_t off, uint8_t v) { raw[off] = v; }
    void set_u64(size_t off, uint64_t v) { std::memcpy(raw + off, &v, 8); }
};

// Synthetic grcBuffer (0x40 bytes, native/names/structs.toml).
struct alignas(16) FakeGrcBuffer {
    uint8_t raw[0x40]{};
    void set_u32(size_t off, uint32_t v) { std::memcpy(raw + off, &v, 4); }
    void set_u16(size_t off, uint16_t v) { std::memcpy(raw + off, &v, 2); }
    void set_u64(size_t off, uint64_t v) { std::memcpy(raw + off, &v, 8); }
};

struct FakeCommitRecord {
    uint64_t node_plus_10; // points to uint64_t grc_obj
    uint32_t aligned_size;
    uint32_t pad;
    uint64_t guest_va;
};
static_assert(sizeof(FakeCommitRecord) == 0x18);

// Fake stock callees invoked by our wrapper stubs.
uint64_t g_fake_commit_called_pool = UINT64_MAX;
uint64_t g_fake_commit_called_count = 0;
uint64_t g_fake_pool_bases_arr[2] = {0x4000000000ull, 0};
uint64_t g_fake_pool_sizes_arr[2] = {0x200000ull, 0};
uint64_t* g_fake_pool_bases_ptr = g_fake_pool_bases_arr;
uint64_t* g_fake_pool_sizes_ptr = g_fake_pool_sizes_arr;

extern "C" __attribute__((ms_abi)) uint64_t fake_commit_group(uint32_t pool, void* records, uint64_t count) {
    g_fake_commit_called_pool = pool;
    g_fake_commit_called_count = count;
    auto* recs = static_cast<FakeCommitRecord*>(records);
    for (uint64_t i = 0; i < count; ++i)
        recs[i].guest_va = g_fake_pool_bases_arr[pool];
    return 0x80000ull; // peak bytes
}

uint64_t g_fake_create_called_obj = 0;
uint64_t g_fake_create_saw_va = 0;
extern "C" __attribute__((ms_abi)) void fake_create_pooled_resource(uint64_t obj, void* init) {
    g_fake_create_called_obj = obj;
    // init+0x10 is backing_or_resource (VA) in grcRtPool_CommitGroup [rbp-0x70].
    uint64_t va = 0;
    std::memcpy(&va, static_cast<const uint8_t*>(init) + 0x10, 8);
    g_fake_create_saw_va = va;
    // Store a non-null fake d3d_resource at obj+0x20.
    const uint64_t fake_d3d = 0xdead0000ull | (obj & 0xffffull);
    std::memcpy(reinterpret_cast<uint8_t*>(obj) + 0x20, &fake_d3d, 8);
}

uint64_t g_fake_flush_ctx = 0;
uint32_t g_fake_flush_pass = 0;
extern "C" __attribute__((ms_abi)) void fake_flush_ctx(uint64_t ctx, uint32_t pass_id) {
    g_fake_flush_ctx = ctx;
    g_fake_flush_pass = pass_id;
}

uint64_t g_fake_placed_alias_saw_va = 0;
uint64_t g_fake_placed_alias_saw_bytes = 0;
bool g_fake_placed_alias_saw_active = false;
uint64_t g_fake_placed_alias_args[6]{};
extern "C" __attribute__((ms_abi)) uint64_t fake_create_placed_alias_tex(uint64_t a1, uint64_t a2, uint64_t a3,
                                                                         uint64_t a4, uint64_t a5, uint32_t a6) {
    g_fake_placed_alias_args[0] = a1;
    g_fake_placed_alias_args[1] = a2;
    g_fake_placed_alias_args[2] = a3;
    g_fake_placed_alias_args[3] = a4;
    g_fake_placed_alias_args[4] = a5;
    g_fake_placed_alias_args[5] = a6;
    g_fake_placed_alias_saw_va = 0;
    g_fake_placed_alias_saw_bytes = 0;
    g_fake_placed_alias_saw_active =
        host::gfx::rt_registry().active_placed_alias_scope(g_fake_placed_alias_saw_va, g_fake_placed_alias_saw_bytes);
    return 0x123456789abcdef0ull;
}

// Inline-asm trampoline runners matching the exact entry state of each patched site.
// All inputs are passed through a single struct pointer in %r10 (loaded into target regs after saving callee-saved
// regs) so the compiler can never alias an input operand with a fixed guest register.
__attribute__((noinline)) uint64_t run_register_texture_stub(uint64_t grc_tex) {
    struct Args {
        uint64_t tex;
        void* entry;
    } args{grc_tex, host::app::rt_pool_register_texture_entry()};
    uint64_t ret = 0;
    asm volatile("mov %[a], %%r10\n"
                 "call 1f\n"
                 "jmp 2f\n"
                 "1:\n"
                 "push %%r15\n"
                 "push %%r14\n"
                 "push %%r13\n"
                 "push %%r12\n"
                 "push %%rsi\n"
                 "push %%rdi\n"
                 "push %%rbp\n"
                 "push %%rbx\n"
                 "sub $0x98, %%rsp\n"
                 "mov 0(%%r10), %%rbx\n"
                 "jmp *8(%%r10)\n"
                 "2:\n"
                 "mov %%rax, %[ret]\n"
                 : [ret] "=&r"(ret)
                 : [a] "r"(&args)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return ret;
}

__attribute__((noinline)) uint64_t run_register_buffer_stub(uint64_t grc_buf) {
    struct Args {
        uint64_t buf;
        void* entry;
    } args{grc_buf, host::app::rt_pool_register_buffer_entry()};
    uint64_t ret = 0;
    asm volatile("mov %[a], %%r10\n"
                 "call 1f\n"
                 "jmp 2f\n"
                 "1:\n"
                 "push %%r15\n"
                 "push %%r14\n"
                 "push %%r13\n"
                 "push %%r12\n"
                 "push %%rsi\n"
                 "push %%rdi\n"
                 "push %%rbp\n"
                 "push %%rbx\n"
                 "sub $0x48, %%rsp\n"
                 "mov 0(%%r10), %%rdi\n"
                 "jmp *8(%%r10)\n"
                 "2:\n"
                 "mov %%rax, %[ret]\n"
                 : [ret] "=&r"(ret)
                 : [a] "r"(&args)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return ret;
}

__attribute__((noinline)) uint64_t run_commit_group_stub(uint32_t pool, void* records, uint64_t count) {
    uint64_t ret = 0;
    uint64_t resume_addr = 0;
    asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
    host::app::RtPoolHooksTestBindings b{};
    b.commit_group_fn = reinterpret_cast<uint64_t>(&fake_commit_group);
    b.commit_group_resume = resume_addr;
    b.pool_bases_global = reinterpret_cast<uint64_t>(&g_fake_pool_bases_ptr);
    b.pool_sizes_global = reinterpret_cast<uint64_t>(&g_fake_pool_sizes_ptr);
    host::app::rt_pool_hooks_bind_for_test(b);

    struct Args {
        uint64_t pool;
        void* recs;
        uint64_t cnt;
        void* entry;
    } args{pool, records, count, host::app::rt_pool_commit_group_entry()};

    asm volatile("mov %[a], %%r10\n"
                 "push %%r12\n"
                 "push %%r14\n"
                 "push %%rsi\n"
                 "mov 0(%%r10), %%esi\n"
                 "mov 8(%%r10), %%r12\n"
                 "mov 16(%%r10), %%r14\n"
                 "sub $0x28, %%rsp\n"
                 "jmp *24(%%r10)\n"
                 "1:\n"
                 "add $0x08, %%rsp\n"
                 "pop %%rsi\n"
                 "pop %%r14\n"
                 "pop %%r12\n"
                 "mov %%rax, %[ret]\n"
                 : [ret] "=&r"(ret)
                 : [a] "r"(&args)
                 : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return ret;
}

__attribute__((noinline)) uint64_t run_create_resource_stub(uint64_t* obj_ptr, uint64_t va) {
    uint64_t out_r13 = 0;
    uint64_t resume_addr = 0;
    asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
    host::app::RtPoolHooksTestBindings b{};
    b.create_resource_fn = reinterpret_cast<uint64_t>(&fake_create_pooled_resource);
    b.create_resource_resume = resume_addr;
    host::app::rt_pool_hooks_bind_for_test(b);

    struct Args {
        uint64_t* objp;
        uint64_t va;
        void* entry;
    } args{obj_ptr, va, host::app::rt_pool_create_resource_entry()};

    asm volatile("mov %[a], %%r10\n"
                 "push %%rbp\n"
                 "push %%r13\n"
                 "sub $0xa8, %%rsp\n"
                 "lea 0x90(%%rsp), %%rbp\n"
                 "mov 8(%%r10), %%r9\n"
                 "mov %%r9, -0x70(%%rbp)\n"
                 "mov 0(%%r10), %%rax\n"
                 "jmp *16(%%r10)\n"
                 "1:\n"
                 "mov %%r13, %%rax\n"
                 "add $0xa8, %%rsp\n"
                 "pop %%r13\n"
                 "pop %%rbp\n"
                 : [out_r13] "=a"(out_r13)
                 : [a] "r"(&args)
                 : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return out_r13;
}

__attribute__((noinline)) uint64_t run_set_alias_list_stub(uint64_t obj, uint32_t count, const uint64_t* aliases) {
    uint64_t out_r12 = 0;
    uint64_t resume_addr = 0;
    asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
    host::app::RtPoolHooksTestBindings b{};
    b.set_alias_list_resume = resume_addr;
    host::app::rt_pool_hooks_bind_for_test(b);

    struct Args {
        uint64_t obj;
        uint64_t cnt;
        const uint64_t* al;
        void* entry;
    } args{obj, count, aliases, host::app::rt_pool_set_alias_list_entry()};

    asm volatile("mov %[a], %%r10\n"
                 "mov 0(%%r10), %%rcx\n"
                 "mov 8(%%r10), %%edx\n"
                 "mov 16(%%r10), %%r8\n"
                 "jmp *24(%%r10)\n"
                 "1:\n"
                 "mov %%r12, %%rax\n"
                 "add $0x28, %%rsp\n"
                 "pop %%rbx\n"
                 "pop %%rdi\n"
                 "pop %%rsi\n"
                 "pop %%r12\n"
                 "pop %%r14\n"
                 "pop %%r15\n"
                 : [out_r12] "=a"(out_r12)
                 : [a] "r"(&args)
                 : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return out_r12;
}

__attribute__((noinline)) uint8_t run_decommit_stub(uint64_t* count_ptr) {
    uint8_t zf = 0;
    uint64_t resume_addr = 0;
    void* entry = host::app::rt_pool_decommit_entry();
    asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
    host::app::RtPoolHooksTestBindings b{};
    b.decommit_count_ptr = reinterpret_cast<uint64_t>(count_ptr);
    b.decommit_resume = resume_addr;
    host::app::rt_pool_hooks_bind_for_test(b);

    asm volatile("jmp *%[entry]\n"
                 "1:\n"
                 "sete %%al\n"
                 "add $0x28, %%rsp\n"
                 "pop %%rbx\n"
                 "pop %%rdi\n"
                 "pop %%rsi\n"
                 "pop %%r14\n"
                 : [zf] "=a"(zf)
                 : [entry] "r"(entry)
                 : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return zf;
}

__attribute__((noinline)) uint32_t run_render_pass_id_stub(uint64_t ctx_addr, uint32_t pass_id, bool bind = true) {
    uint32_t seen_esi = 0;
    uint64_t resume_addr = 0;
    if (bind) {
        asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
        host::app::RtPoolHooksTestBindings b{};
        b.render_pass_flush_fn = reinterpret_cast<uint64_t>(&fake_flush_ctx);
        b.render_pass_resume = resume_addr;
        host::app::rt_pool_hooks_bind_for_test(b);
    }

    struct Args {
        uint64_t ctx;
        uint64_t pid;
        void* entry;
    } args{ctx_addr, pass_id, host::app::rt_pool_render_pass_id_entry()};

    asm volatile("mov %[a], %%r10\n"
                 "mov 0(%%r10), %%rcx\n"
                 "mov 8(%%r10), %%edx\n"
                 "sub $8, %%rsp\n"
                 "jmp *16(%%r10)\n"
                 "1:\n"
                 "mov %%esi, %%eax\n"
                 "add $0x28, %%rsp\n"
                 "pop %%rdi\n"
                 "pop %%rsi\n"
                 "add $8, %%rsp\n"
                 : [seen_esi] "=a"(seen_esi)
                 : [a] "r"(&args)
                 : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return seen_esi;
}

__attribute__((noinline)) uint64_t run_placed_alias_scope_stub(uint64_t init_ptr, uint64_t a1, uint64_t a2, uint64_t a3,
                                                               uint64_t a4, uint32_t a6) {
    uint64_t ret = 0;
    uint64_t resume_addr = 0;
    asm volatile("lea 1f(%%rip), %[res]" : [res] "=r"(resume_addr));
    host::app::RtPoolHooksTestBindings b{};
    b.placed_alias_fn = reinterpret_cast<uint64_t>(&fake_create_placed_alias_tex);
    b.placed_alias_resume = resume_addr;
    host::app::rt_pool_hooks_bind_for_test(b);

    struct Args {
        uint64_t init_ptr;
        uint64_t a1;
        uint64_t a2;
        uint64_t a3;
        uint64_t a4;
        uint64_t a6;
        void* entry;
    } args{init_ptr, a1, a2, a3, a4, a6, host::app::rt_pool_placed_alias_scope_entry()};

    asm volatile("mov %[a], %%r10\n"
                 "push %%rbx\n"
                 "push %%rbp\n"
                 "push %%rdi\n"
                 "sub $0x58, %%rsp\n"
                 "mov 0(%%r10), %%rax\n"
                 "mov 8(%%r10), %%rcx\n"
                 "mov 16(%%r10), %%rdx\n"
                 "mov 24(%%r10), %%rdi\n"
                 "mov 32(%%r10), %%rbx\n"
                 "mov 40(%%r10), %%ebp\n"
                 "jmp *48(%%r10)\n"
                 "1:\n"
                 "add $0x58, %%rsp\n"
                 "pop %%rdi\n"
                 "pop %%rbp\n"
                 "pop %%rbx\n"
                 : [ret] "=a"(ret)
                 : [a] "r"(&args)
                 : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
    return ret;
}

void test_all_seven_stubs() {
    host::app::rt_pool_hooks_bind_for_test({});
    auto& reg = host::gfx::rt_registry();
    reg.reset();

    // Build synthetic grcTexture with extra_data chain: tag2 -> tag5 -> tag0("gbuf_albedo").
    FakeTag0Name name_node{};
    name_node.link = 0; // next=0, tag=0
    std::strcpy(name_node.text, "gbuf_albedo");

    FakeTag5Key key_node{};
    key_node.link = reinterpret_cast<uint64_t>(&name_node) | 5ull;
    key_node.key = 0x1122334455667788ull;

    FakeTag2PoolNode tex_tag2{};
    tex_tag2.link = reinterpret_cast<uint64_t>(&key_node) | 2ull;
    tex_tag2.first = 0x3d;
    tex_tag2.last = 0x4d;
    tex_tag2.pool_idx = 0;
    tex_tag2.node_idx = 7;

    FakeGrcTexture tex{};
    tex.set_u16(0x0e, 0x01a8);                                // bind_flags
    tex.set_u16(0x10, 0x0980);                                // kind = texture (0x13 << 7)
    tex.set_u64(0x30, reinterpret_cast<uint64_t>(&tex_tag2)); // extra_data
    tex.set_u16(0x38, 2560);                                  // width
    tex.set_u16(0x3a, 1440);                                  // height
    tex.set_u16(0x3c, 1);                                     // depth_or_array
    tex.set_u8(0x3e, 1);                                      // 2D
    tex.set_u8(0x3f, 28);                                     // DXGI R8G8B8A8_UNORM
    tex.set_u8(0x41, 0);                                      // 1x
    tex.set_u8(0x42, 1);                                      // 1 mip
    tex.set_u16(0x4c, 2);                                     // usage_flags

    // 1. RegisterTexture stub
    const uint64_t tex_addr = reinterpret_cast<uint64_t>(&tex);
    const uint64_t ret_tex = run_register_texture_stub(tex_addr);
    auto snap = reg.snapshot_targets();
    report(ret_tex == tex_addr && snap.size() == 1 && snap[0].name == "gbuf_albedo" &&
               snap[0].metadata_key == 0x1122334455667788ull && snap[0].first_phase == 0x3d &&
               snap[0].last_phase == 0x4d && snap[0].width == 2560 && snap[0].height == 1440 &&
               snap[0].dxgi_format == 28 && snap[0].node_index == 7,
           "rt_pool_register_texture_stub_observes_and_returns");

    // 2. RegisterBuffer stub
    FakeTag2PoolNode buf_tag2{};
    buf_tag2.link = 2ull; // next=0, tag=2
    buf_tag2.first = 0x4e;
    buf_tag2.last = 0x60;
    buf_tag2.pool_idx = 0;
    buf_tag2.node_idx = 8;

    FakeGrcBuffer buf{};
    buf.set_u32(0x08, 0x4000); // element_count
    buf.set_u16(0x0c, 0x0010); // stride = 16
    buf.set_u16(0x0e, 0x0088); // bind_flags
    buf.set_u16(0x10, 0x1600); // buffer kind
    buf.set_u64(0x30, reinterpret_cast<uint64_t>(&buf_tag2));

    const uint64_t buf_addr = reinterpret_cast<uint64_t>(&buf);
    const uint64_t ret_buf = run_register_buffer_stub(buf_addr);
    snap = reg.snapshot_targets();
    report(ret_buf == buf_addr && snap.size() == 2 && snap[1].res_kind == host::gfx::RtResourceKind::Buffer &&
               snap[1].element_count == 0x4000 && snap[1].element_stride == 16 && snap[1].first_phase == 0x4e &&
               snap[1].last_phase == 0x60,
           "rt_pool_register_buffer_stub_observes_and_returns");

    // 3. CreateResource stub
    uint64_t obj_slot = tex_addr;
    const uint64_t out_r13 = run_create_resource_stub(&obj_slot, 0x4000000000ull);
    report(out_r13 == 0x4000000000ull && g_fake_create_called_obj == tex_addr &&
               g_fake_create_saw_va == 0x4000000000ull,
           "rt_pool_create_resource_stub_scopes_and_replays");

    // 4. SetAliasList stub
    const uint64_t alias_arr[] = {buf_addr};
    const uint64_t out_r12 = run_set_alias_list_stub(tex_addr, 1, alias_arr);
    const uint64_t alias_arr_rev[] = {tex_addr};
    run_set_alias_list_stub(buf_addr, 1, alias_arr_rev);
    snap = reg.snapshot_targets();
    report(out_r12 == reinterpret_cast<uint64_t>(&tex_tag2) && snap[0].alias_list_set &&
               snap[0].declared_aliases.size() == 1 && snap[0].declared_aliases[0] == buf_addr,
           "rt_pool_set_alias_list_stub_observes_and_replays_prologue");

    // 5. CommitGroup stub (both share the same VA in our mock commit, matching their declared alias).
    uint64_t node_obj_a = tex_addr;
    uint64_t node_obj_b = buf_addr;
    FakeCommitRecord recs[2] = {
        {reinterpret_cast<uint64_t>(&node_obj_a), 0x40000, 0, 0},
        {reinterpret_cast<uint64_t>(&node_obj_b), 0x40000, 0, 0},
    };
    const uint64_t peak = run_commit_group_stub(0, recs, 2);
    const auto st = reg.stats();
    report(peak == 0x80000ull && g_fake_commit_called_pool == 0 && g_fake_commit_called_count == 2 &&
               st.commit_count == 1 && st.console_peak_bytes == 0x80000ull && st.committed_targets == 2,
           "rt_pool_commit_group_stub_wraps_and_preserves_return");

    // 6. RenderPassId stub (uses zeroed ctx memory so cmd_list pointers are null/safe).
    std::vector<uint8_t> fake_ctx(0x13000, 0);
    const uint32_t seen_esi = run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), 0x4b);
    const auto st_pass = reg.stats();
    report(seen_esi == 0x4b && g_fake_flush_ctx == reinterpret_cast<uint64_t>(fake_ctx.data()) &&
               g_fake_flush_pass == 0x4b && st_pass.pass_id_changes == 1 && st_pass.last_pass_id == 0x4b,
           "rt_pool_render_pass_id_stub_flushes_and_records_pass");

    // 6a. Pass-0x3f observer runs immediately when entering pass 0x3f (0x1415b4b71, before gfxSr_PrepareOpaque
    //     0x1415b4b76 and CIndirectDiffuseLighting_PrepareFrame 0x1415b4b7b upload opaque SR/GI constants) and never
    //     on other passes.
    {
        static uint32_t pass3f_calls = 0;
        pass3f_calls = 0;
        host::app::rt_pool_set_pass3f_observer([]() noexcept { ++pass3f_calls; });
        (void)run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), 0x4bu, /*bind=*/false);
        const uint32_t after_4b = pass3f_calls;
        (void)run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), 0x3fu, /*bind=*/false);
        const uint32_t after_3f = pass3f_calls;
        (void)run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), 0x50u, /*bind=*/false);
        const uint32_t after_50 = pass3f_calls;
        host::app::rt_pool_set_pass3f_observer(nullptr);
        report(after_4b == 0 && after_3f == 1 && after_50 == 1,
               "rt_pool_render_pass_id_pass3f_observer_fires_only_on_pass_0x3f");
    }

    // 6b. Cost check: graphics.render-pass-id uses VOLATILE discipline (no XSAVE/XRSTOR) on this hot per-pass site.
    {
        host::test::InsnCounter ic;
        if (!ic.ok()) {
            std::printf("SKIP  rt_pool_render_pass_id_stub_cost (perf counters unavailable)\n");
        } else {
            constexpr int kWarmup = 64;
            constexpr int kIters = 20000;
            for (int i = 0; i < kWarmup; ++i)
                run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), static_cast<uint32_t>(i & 0x7f),
                                        /*bind=*/false);
            ic.start();
            for (int i = 0; i < kIters; ++i)
                run_render_pass_id_stub(reinterpret_cast<uint64_t>(fake_ctx.data()), static_cast<uint32_t>(i & 0x7f),
                                        /*bind=*/false);
            const uint64_t per_call = ic.stop() / kIters;
            // VOLATILE stub + ms_abi observer + test trampoline (measured ~142 insns/call; <= 160 pins VOLATILE vs
            // XSAVE64/XRSTOR64 + header zeroing in GUEST_HOOK_ENTER_ALL).
            report(per_call > 0 && per_call <= 160, "rt_pool_render_pass_id_stub_cost",
                   std::to_string(per_call) + " insns/call");
        }
    }

    // 6c. Command-list Reset pass-ID inheritance via allocator SetAllocatorCallbackX owner context:
    // Covers subrender jobs (SetRenderPassId runs while cmd_list==NULL), mid-pass rollovers, and paired compute
    // contexts (where sub_144e8a640 resets gfxContext+0x8 = -1 on new jobs without clearing gfxComputeContext+0x8).
    {
        std::vector<uint8_t> direct_ctx(0x13000, 0);
        std::vector<uint8_t> compute_ctx(0x13000, 0);
        void* fake_cb = reinterpret_cast<void*>(0x14555df10ull);
        const uint64_t direct_addr = reinterpret_cast<uint64_t>(direct_ctx.data());
        std::memcpy(compute_ctx.data() + 0x12188, &direct_addr, sizeof(direct_addr));

        // Direct ctx pass = 0x28 -> direct Reset inherits 0x28; paired compute Reset inherits 0x28.
        const uint32_t pass28 = 0x28u;
        std::memcpy(direct_ctx.data() + 0x08, &pass28, sizeof(pass28));
        std::memcpy(compute_ctx.data() + 0x08, &pass28, sizeof(pass28));
        const uint32_t got_direct = host::gfx::resolve_reset_render_pass_id_for_test(0u, fake_cb, direct_ctx.data());
        const uint32_t got_paired_cmp =
            host::gfx::resolve_reset_render_pass_id_for_test(2u, fake_cb, compute_ctx.data());

        // New subrender job resets direct_ctx+0x08 = 0xffffffff while compute_ctx+0x08 still holds stale 0x28 ->
        // both direct AND paired compute Reset must return UINT32_MAX (no stale pass leak!).
        const uint32_t unset = UINT32_MAX;
        std::memcpy(direct_ctx.data() + 0x08, &unset, sizeof(unset));
        const uint32_t got_direct_unset =
            host::gfx::resolve_reset_render_pass_id_for_test(0u, fake_cb, direct_ctx.data());
        const uint32_t got_cmp_no_stale =
            host::gfx::resolve_reset_render_pass_id_for_test(2u, fake_cb, compute_ctx.data());

        // Standalone compute context (paired == nullptr) falls back to compute_ctx+0x08.
        const uint64_t null_paired = 0;
        std::memcpy(compute_ctx.data() + 0x12188, &null_paired, sizeof(null_paired));
        const uint32_t got_cmp_standalone =
            host::gfx::resolve_reset_render_pass_id_for_test(2u, fake_cb, compute_ctx.data());

        // Copy list (type 3) or unowned allocator (callback == nullptr) returns UINT32_MAX.
        std::memcpy(direct_ctx.data() + 0x08, &pass28, sizeof(pass28));
        const uint32_t got_copy = host::gfx::resolve_reset_render_pass_id_for_test(3u, fake_cb, direct_ctx.data());
        const uint32_t got_unowned = host::gfx::resolve_reset_render_pass_id_for_test(0u, nullptr, direct_ctx.data());

        report(got_direct == 0x28u && got_paired_cmp == 0x28u && got_direct_unset == UINT32_MAX &&
                   got_cmp_no_stale == UINT32_MAX && got_cmp_standalone == 0x28u && got_copy == UINT32_MAX &&
                   got_unowned == UINT32_MAX,
               "rt_pool_list_reset_inherits_owner_ctx_pass_id_without_stale_compute_leak");
    }

    // 7. Decommit stub (verifies ZF=1 when *count == 0 and ZF=0 when *count != 0).
    uint64_t pool_count_zero = 0;
    uint64_t pool_count_one = 1;
    const uint8_t zf0 = run_decommit_stub(&pool_count_zero);
    const uint8_t zf1 = run_decommit_stub(&pool_count_one);
    report(zf0 == 1 && zf1 == 0 && reg.stats().decommit_count == 2,
           "rt_pool_decommit_stub_replays_cmp_flags_and_decommits");

    // 8. Placed-alias scope stub (reads gfxResourceInit +0x10 va / +0x18 backing_size / +0x20 use_existing,
    //    sets active_placed_alias_scope around sub_1414a61f0, preserves rax return and all 6 arguments).
    struct FakeGfxResourceInit {
        uint64_t source_data = 0;
        uint64_t source_size = 0;
        uint64_t backing_or_resource = 0x5000000000ull;
        uint64_t backing_size = 8ull << 20;
        uint32_t use_existing = 0;
        uint32_t pad = 0;
    } init{};
    const uint64_t pa_ret =
        run_placed_alias_scope_stub(reinterpret_cast<uint64_t>(&init), 0x11, 0x22, 0x33, 0x44, 0x66);
    const bool pa_first_ok = g_fake_placed_alias_saw_active && g_fake_placed_alias_saw_va == 0x5000000000ull &&
                             g_fake_placed_alias_saw_bytes == (8ull << 20);
    uint64_t after_va = 0, after_bytes = 0;
    const bool pa_cleared_after = !reg.active_placed_alias_scope(after_va, after_bytes);
    const bool pa_args_ok = g_fake_placed_alias_args[0] == 0x11 && g_fake_placed_alias_args[1] == 0x22 &&
                            g_fake_placed_alias_args[2] == 0x33 && g_fake_placed_alias_args[3] == 0x44 &&
                            g_fake_placed_alias_args[4] == reinterpret_cast<uint64_t>(&init) &&
                            g_fake_placed_alias_args[5] == 0x66;
    init.use_existing = 1;
    (void)run_placed_alias_scope_stub(reinterpret_cast<uint64_t>(&init), 1, 2, 3, 4, 5);
    const bool pa_existing_ignored = !g_fake_placed_alias_saw_active;
    report(pa_ret == 0x123456789abcdef0ull && pa_first_ok && pa_args_ok && pa_cleared_after && pa_existing_ignored,
           "rt_pool_placed_alias_scope_stub_scopes_and_preserves_return");
}

void test_patch_toml_files_parse_and_bind(const char* patches_dir, const char* exe_path) {
    vkx_test::skipped("test_rt_pool_hooks: test_patch_toml_files_parse_and_bind", "reads their rule files and binds against the title's exe (vkx_check does)");
}

extern "C" __attribute__((ms_abi)) void rt_pool_on_commit_end(uint32_t pool_index, uint64_t records_addr,
                                                              uint64_t record_count,
                                                              uint64_t console_peak_bytes) noexcept;

void test_commit_records_truncation_emits_mismatch() {
    auto& reg = host::gfx::rt_registry();
    reg.reset();
    FakeCommitRecord dummy{};
    const uint64_t ev0 = diag::total(diag::Ev::gpu_rt_registry_mismatch);
    // 1. Null records_addr with non-zero record_count -> mismatch emitted.
    rt_pool_on_commit_end(0, 0, 4, 0);
    const uint64_t ev1 = diag::total(diag::Ev::gpu_rt_registry_mismatch);
    // 2. record_count exceeding 65536 cap -> mismatch emitted.
    rt_pool_on_commit_end(0, reinterpret_cast<uint64_t>(&dummy), 70000, 0);
    const uint64_t ev2 = diag::total(diag::Ev::gpu_rt_registry_mismatch);
    // 3. Unmapped records_addr -> safe_read_bytes stops early -> mismatch emitted.
    rt_pool_on_commit_end(0, 0x1000ull, 2, 0);
    const uint64_t ev3 = diag::total(diag::Ev::gpu_rt_registry_mismatch);
    reg.reset();
    const bool ok = (ev1 == ev0 + 1) && (ev2 == ev1 + 1) && (ev3 == ev2 + 1);
    report(ok, "rt_pool_commit_end_reports_truncated_records_loudly",
           "deltas=" + std::to_string(ev1 - ev0) + "/" + std::to_string(ev2 - ev1) + "/" + std::to_string(ev3 - ev2));
}

} // namespace

int main(int argc, char** argv) {
    test_all_seven_stubs();
    test_commit_records_truncation_emits_mismatch();
    if (argc >= 2)
        test_patch_toml_files_parse_and_bind(argv[1], argc >= 3 ? argv[2] : nullptr);
    return host::test::failures() ? 1 : 0;
}
