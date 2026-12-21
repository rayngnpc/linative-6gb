// Ported from the shared port's host/app/tests/test_game_events_descriptors.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Streaming op=0 producer hooks, Range C descriptor table WB shadow, Range A freelist, and concurrent stress checks.

#include "test_game_events_internal.h"

namespace game_events_test {

using host::test::report;

void run_descriptor_and_streaming_checks(const fs::path& patch_dir) {
    // 14. Streaming arena op=0 producer hooks: stream.sw_decode_{multi,single} and stream.cpu_map_unmap.
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok = read_patch_ok("stream.sw_decode_multi.toml") &&
                             read_patch_ok("stream.sw_decode_single.toml") &&
                             read_patch_ok("stream.cpu_map_unmap.toml");

        struct PubRec {
            uint64_t va = 0, bytes = 0, pc = 0;
        };
        std::vector<PubRec> pubs;
        host::app::game_events_reset_stats();
        host::app::GameEventSink sink{};
        sink.ctx = &pubs;
        sink.publish_writeback = [](void* c, uint64_t va, uint64_t bytes, uint64_t pc, uint64_t) noexcept {
            static_cast<std::vector<PubRec>*>(c)->push_back({va, bytes, pc});
        };
        host::app::game_events_set_sink(sink);

        // 14a. stream.sw_decode_multi & stream.sw_decode_single.
        struct SwDecodeMock {
            uint64_t seen_arg1 = 0;
            uint64_t advance = 0;
            uint8_t ret_al = 0;
        };
        static SwDecodeMock sw_mock;
        static auto mock_sw_callee = +[](uint64_t arg1, uint8_t* ctx) __attribute__((ms_abi)) -> uint8_t {
            sw_mock.seen_arg1 = arg1;
            uint64_t cur = 0;
            std::memcpy(&cur, ctx + 0x18, 8);
            cur += sw_mock.advance;
            std::memcpy(ctx + 0x18, &cur, 8);
            return sw_mock.ret_al;
        };
        host::app::game_events_bind_sw_decode_for_test(reinterpret_cast<uint64_t>(mock_sw_callee), 0x141330a9cull,
                                                       reinterpret_cast<uint64_t>(mock_sw_callee), 0x141330ab7ull);

        auto run_sw = [](void* stub, uint64_t rax_in, uint8_t* ctx) -> uint8_t {
            uint64_t ret_rax = 0;
            asm volatile("mov %1, %%r10\n\t"
                         "mov %2, %%rax\n\t"
                         "mov %3, %%rcx\n\t"
                         "call 1f\n\t"
                         "jmp 2f\n\t"
                         "1:\n\t"
                         "push %%rsi\n\t"
                         "push %%rdi\n\t"
                         "sub $0x28, %%rsp\n\t"
                         "mov %%rcx, %%rsi\n\t"
                         "jmp *%%r10\n\t"
                         "2:\n\t"
                         : "=a"(ret_rax)
                         : "r"(stub), "m"(rax_in), "m"(ctx)
                         : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            return static_cast<uint8_t>(ret_rax & 0xffu);
        };

        alignas(16) uint8_t sw_ctx[0x40] = {};
        uint64_t dst0 = 0x10400100000ull;
        std::memcpy(sw_ctx + 0x18, &dst0, 8);

        // Multi success: advances dst by 0x3400, passes full 64-bit rax.
        sw_mock = {0, 0x3400, 1};
        const uint8_t r_m1 = run_sw(host::app::game_events_sw_decode_multi_entry(), 0x1122334455667788ull, sw_ctx);
        const bool m1_ok = (r_m1 == 1) && (sw_mock.seen_arg1 == 0x1122334455667788ull) && pubs.size() == 1 &&
                           pubs[0].va == dst0 && pubs[0].bytes == 0x3400 && pubs[0].pc == 0x141330a9cull;

        // Multi failure (al=0): must NOT publish even if cursor moved.
        sw_mock = {0, 0x1000, 0};
        const uint8_t r_m0 = run_sw(host::app::game_events_sw_decode_multi_entry(), 0x1234ull, sw_ctx);
        const bool m0_ok = (r_m0 == 0) && (pubs.size() == 1);

        // Multi zero delta (al=1, advance=0): must NOT publish.
        sw_mock = {0, 0, 1};
        const uint8_t r_mz = run_sw(host::app::game_events_sw_decode_multi_entry(), 0x1234ull, sw_ctx);
        const bool mz_ok = (r_mz == 1) && (pubs.size() == 1);

        // Single success: zero-extends 32-bit eax (high 32 bits discarded), publishes delta 0x1800.
        uint64_t dst_s = 0x10400200000ull;
        std::memcpy(sw_ctx + 0x18, &dst_s, 8);
        sw_mock = {0, 0x1800, 1};
        const uint8_t r_s1 = run_sw(host::app::game_events_sw_decode_single_entry(), 0xdeadbeef00000003ull, sw_ctx);
        const bool s1_ok = (r_s1 == 1) && (sw_mock.seen_arg1 == 0x3ull) && pubs.size() == 2 && pubs[1].va == dst_s &&
                           pubs[1].bytes == 0x1800 && pubs[1].pc == 0x141330ab7ull;

        // 14b. stream.cpu_map_unmap: tests res==NULL full-range, res!=NULL partial written range, mode==1 read-only
        // skip, Bink caller-range skip, and empty written range skip.
        struct UnmapOut {
            uint64_t resumed = 0, out_rcx = 0, out_r8 = 0, out_rdx = 0, call_ret_pc = 0;
        };
        auto run_unmap = [](uint8_t* rec, bool set_bink_to_self) -> UnmapOut {
            UnmapOut o{};
            void* stub = host::app::game_events_cpu_map_unmap_entry();
            host::app::game_events_bind_cpu_map_unmap_for_test(0, 0x14442f760ull, 0x14442f9d8ull);
            uint64_t args[3] = {reinterpret_cast<uint64_t>(stub), reinterpret_cast<uint64_t>(rec),
                                set_bink_to_self ? 1ull : 0ull};
            asm volatile("push %%r12\n\t"
                         "sub $8, %%rsp\n\t"
                         "mov %%rdi, %%r12\n\t"
                         "mov %%rsi, %%r11\n\t"
                         "lea 2f(%%rip), %%rax\n\t"
                         "mov %%rax, host_ge_cpu_map_unmap_resume(%%rip)\n\t"
                         "lea 1f(%%rip), %%rax\n\t"
                         "mov %%rax, 32(%%r12)\n\t"
                         "cmpq $0, 16(%%r11)\n\t"
                         "je 0f\n\t"
                         "lea -0x20(%%rax), %%rcx\n\t"
                         "lea 0x20(%%rax), %%rdx\n\t"
                         "mov %%rcx, host_ge_cpu_map_unmap_bink_start(%%rip)\n\t"
                         "mov %%rdx, host_ge_cpu_map_unmap_bink_end(%%rip)\n\t"
                         "0:\n\t"
                         "mov 0(%%r11), %%r10\n\t"
                         "mov 8(%%r11), %%rcx\n\t"
                         "call *%%r10\n\t"
                         "1:\n\t"
                         "movq $0, 0(%%r12)\n\t"
                         "jmp 3f\n\t"
                         "2:\n\t"
                         "movq $1, 0(%%r12)\n\t"
                         "mov %%rcx, 8(%%r12)\n\t"
                         "mov %%r8, 16(%%r12)\n\t"
                         "mov %%rdx, 24(%%r12)\n\t"
                         "add $8, %%rsp\n\t"
                         "3:\n\t"
                         "add $8, %%rsp\n\t"
                         "pop %%r12\n\t"
                         :
                         : "D"(&o), "S"(args)
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            return o;
        };

        auto fill_rec = [](uint8_t* rec, uint64_t va, uint64_t res, uint32_t sz, uint64_t wbeg, uint64_t wend,
                           uint64_t gfx_res, uint8_t mode) {
            std::memset(rec, 0, 0x40);
            std::memcpy(rec + 0x00, &va, 8);
            std::memcpy(rec + 0x10, &res, 8);
            std::memcpy(rec + 0x18, &sz, 4);
            std::memcpy(rec + 0x20, &wbeg, 8);
            std::memcpy(rec + 0x28, &wend, 8);
            std::memcpy(rec + 0x30, &gfx_res, 8);
            rec[0x3c] = mode;
        };

        alignas(16) uint8_t rec[0x40];
        // Case 1: res==NULL, mode=2, written_end=0 -> publishes (va, mapped_size), early returns (resumed==0).
        fill_rec(rec, 0x10400300000ull, 0, 0x4000u, 0, 0, 0x7777ull, 2);
        const UnmapOut u1 = run_unmap(rec, false);
        const bool u1_ok = (u1.resumed == 0) && pubs.size() == 3 && pubs[2].va == 0x10400300000ull &&
                           pubs[2].bytes == 0x4000u && pubs[2].pc == u1.call_ret_pc;

        // Case 2: res!=NULL, mode=2, written=[0x200..0x600) -> publishes (va+0x200, 0x400), resumes with rcx=res,
        // r8=rec, rdx=gfx_res.
        fill_rec(rec, 0x10400400000ull, 0xfeedfaceull, 0x8000u, 0x200, 0x600, 0xdeadbeefull, 2);
        const UnmapOut u2 = run_unmap(rec, false);
        const bool u2_ok = (u2.resumed == 1) && (u2.out_rcx == 0xfeedfaceull) &&
                           (u2.out_r8 == reinterpret_cast<uint64_t>(rec)) && (u2.out_rdx == 0xdeadbeefull) &&
                           pubs.size() == 4 && pubs[3].va == 0x10400400200ull && pubs[3].bytes == 0x400u;

        // Case 3: mode=1 (read-only) -> must NOT publish, resumes normally.
        fill_rec(rec, 0x10400500000ull, 0xfeedfaceull, 0x2000u, 0, 0, 0x1111ull, 1);
        const UnmapOut u3 = run_unmap(rec, false);
        const bool u3_ok = (u3.resumed == 1) && (pubs.size() == 4);

        // Case 4: Bink return PC -> must NOT publish, resumes normally.
        fill_rec(rec, 0x10400600000ull, 0xfeedfaceull, 0x2000u, 0, 0, 0x2222ull, 2);
        const UnmapOut u4 = run_unmap(rec, true);
        const bool u4_ok = (u4.resumed == 1) && (pubs.size() == 4);

        // Case 5: explicit empty written range (begin=0x100, end=0x100) -> must NOT publish.
        fill_rec(rec, 0x10400700000ull, 0, 0x2000u, 0x100, 0x100, 0, 2);
        const UnmapOut u5 = run_unmap(rec, false);
        const bool u5_ok = (u5.resumed == 0) && (pubs.size() == 4);

        // Case 6: written_end > mapped_size -> must fall back to full (base_va, mapped_size) without OOB offset.
        fill_rec(rec, 0x10400800000ull, 0, 0x2000u, 0x1000, 0x3000, 0, 2);
        const UnmapOut u6 = run_unmap(rec, false);
        const bool u6_ok =
            (u6.resumed == 0) && (pubs.size() == 5) && (pubs[4].va == 0x10400800000ull) && (pubs[4].bytes == 0x2000u);

        const auto st = host::app::game_events_stats();
        const bool stats_ok =
            (st.sw_decode_calls == 2 && st.sw_decode_bytes == (0x3400 + 0x1800) && st.cpu_map_unmap_calls == 3 &&
             st.cpu_map_unmap_bytes == (0x4000 + 0x400 + 0x2000) && st.cpu_map_unmap_full_fallback_calls == 1 &&
             st.cpu_map_unmap_full_fallback_bytes == 0x4000u && !st.cpu_map_unmap_callers.empty() &&
             st.cpu_map_unmap_callers[0].pc == u1.call_ret_pc && st.cpu_map_unmap_callers[0].full_fallback_calls == 1 &&
             st.cpu_map_unmap_callers[0].full_fallback_bytes == 0x4000u);

        // Bind a synthetic arena page table and ratio telemetry to verify stop-report formatting of live op=1 vs
        // GPU-mapped pages, cumulative placed_virt_cum_mib label, and cpu_map_unmap per-caller fallback attribution.
        alignas(16) uint8_t rep_pt_global[0x20]{};
        constexpr uint32_t kRepEntries = 8;
        uint64_t rep_pt_entries[kRepEntries] = {
            (1ull << 62) | (1ull << 63) | (1ull << 20),        // op=0 CPU+GPU
            (1ull << 63) | (2ull << 20),                       // op=2 GPU-only
            (1ull << 62) | (3ull << 20),                       // op=1 CPU-only
            (1ull << 62) | (4ull << 20),                       // op=1 CPU-only
            (1ull << 62) | (1ull << 63) | (0x1fffffull << 20), // buddy padding (unmapped)
            (0x1fffffull << 20),                               // free init (unmapped)
            0,                                                 // zero (unmapped)
            (1ull << 62) | (1ull << 63) | (5ull << 20),        // op=0 CPU+GPU
        };
        const uint64_t* rep_tbl_ptr = rep_pt_entries;
        std::memcpy(rep_pt_global + 0x00, &rep_tbl_ptr, sizeof rep_tbl_ptr);
        std::memcpy(rep_pt_global + 0x10, &kRepEntries, sizeof kRepEntries);
        host::gfx::memory::game_budgets_set_page_table_global(reinterpret_cast<uint64_t>(rep_pt_global));

        // 3 GPU-mapped pages = 196,608 B -> 212,337 / 196,608 = 1.08; 212,337 / 294,912 = 0.72.
        const auto rep_lines = host::app::game_events_format_report(
            1000000,
            [&](uint64_t pc) -> std::string { return pc == u1.call_ret_pc ? "gfxBvh_FillGeometryDescs+0x120" : ""; },
            /*streaming_vram_bytes=*/212337ull, /*guest_used_bytes=*/294912ull);
        host::gfx::memory::game_budgets_set_page_table_global(0);

        auto has_line = [&](const char* needle) {
            for (const auto& l : rep_lines)
                if (l.find(needle) != std::string::npos)
                    return true;
            return false;
        };
        const bool report_hdr_ok =
            !rep_lines.empty() && rep_lines[0].find("sub390_commit=") != std::string::npos &&
            has_line("placed_virt_cum_mib=") && has_line("arena.page_table (live): mapped=5 pages") &&
            has_line("gpu_mapped=3 pages") && has_line("op0=2 op2=1") && has_line("cpu_only_op1=2 pages") &&
            has_line("vram_per_guest_byte=0.72") && has_line("vram_per_gpu_mapped_byte=1.08") &&
            has_line("full_fallback(written_end=0): 1 calls") &&
            has_line("    cpu_map_unmap callers: gfxBvh_FillGeometryDescs+0x120 ") &&
            has_line("[full_fallback=1 (0.02 MiB)]");

        // Case 7 (Wave 2B): bvh_tlas_unmap_return with written_end == 0 is skipped ONLY when skip_sw_bvh_rehydrate
        // is ON; default OFF still publishes, and explicit written_end > 0 still publishes even when ON.
        bool u7_ok = false;
        {
            const size_t before = pubs.size();
            const uint64_t bvh_ret = 0x1400758e8ull;
            host::app::game_events_bind_cpu_map_unmap_for_test(0, 0x14442f760ull, 0x14442f9d8ull, bvh_ret);
            host::app::game_events_configure({});
            fill_rec(rec, 0x10400900000ull, 0, 0x4000u, 0, 0, 0, 2);
            host_ge_on_cpu_map_unmap(rec, bvh_ret);
            const bool off_pub = pubs.size() == before + 1 && pubs.back().bytes == 0x4000u;

            host::app::game_events_set_skip_sw_bvh_rehydrate(true);
            host_ge_on_cpu_map_unmap(rec, bvh_ret);
            const bool on_zero_skipped = pubs.size() == before + 1;

            fill_rec(rec, 0x10400900000ull, 0, 0x4000u, 0x40, 0x140, 0, 2);
            host_ge_on_cpu_map_unmap(rec, bvh_ret);
            const bool on_nonzero_pub = pubs.size() == before + 2 && pubs.back().bytes == 0x100u;

            // Simulating RtManager shutdown / init failure disabling skip_sw_bvh_rehydrate restores full fallback.
            host::app::game_events_set_skip_sw_bvh_rehydrate(false);
            fill_rec(rec, 0x10400900000ull, 0, 0x4000u, 0, 0, 0, 2);
            host_ge_on_cpu_map_unmap(rec, bvh_ret);
            const bool off_restored_pub = pubs.size() == before + 3 && pubs.back().bytes == 0x4000u;

            host::app::game_events_configure({});
            host::app::game_events_bind_cpu_map_unmap_for_test(0, 0x14442f760ull, 0x14442f9d8ull, 0);

            // Also verify game_events_translate_gpu_to_cpu_arena_va bounds & unbound safety.
            host::app::game_events_bind_placed_chunks_for_test(0, nullptr, nullptr);
            const bool tr_unbound =
                host::app::game_events_translate_gpu_to_cpu_arena_va(0x600010000ull, 0x600000000ull, 0x1000000ull) == 0;
            const uint64_t t_cbase = 0x200000000ull;
            const uint64_t t_gbase = 0x600000000ull;
            host::app::game_events_bind_placed_chunks_for_test(0, &t_cbase, &t_gbase);
            const bool tr_hit = host::app::game_events_translate_gpu_to_cpu_arena_va(0x600012340ull, t_gbase,
                                                                                     0x1000000ull) == 0x200012340ull;
            const bool tr_oob_lo =
                host::app::game_events_translate_gpu_to_cpu_arena_va(t_gbase - 0x1000ull, t_gbase, 0x1000000ull) == 0;
            const bool tr_oob_hi = host::app::game_events_translate_gpu_to_cpu_arena_va(t_gbase + 0x1000000ull, t_gbase,
                                                                                        0x1000000ull) == 0;
            const bool tr_wrong_base =
                host::app::game_events_translate_gpu_to_cpu_arena_va(0x700012340ull, 0x700000000ull, 0x1000000ull) == 0;
            const bool tr_zero_sz = host::app::game_events_translate_gpu_to_cpu_arena_va(t_gbase, t_gbase, 0ull) == 0;
            host::app::game_events_bind_placed_chunks_for_test(0, nullptr, nullptr);
            u7_ok = off_pub && on_zero_skipped && on_nonzero_pub && off_restored_pub && tr_unbound && tr_hit &&
                    tr_oob_lo && tr_oob_hi && tr_wrong_base && tr_zero_sz;
        }

        host::app::game_events_clear_sink();

        char d[220];
        std::snprintf(d, sizeof d, "toml=%d sw=(%d,%d,%d,%d) unmap=(%d,%d,%d,%d,%d,%d,%d) stats=%d hdr=%d",
                      int(toml_ok), int(m1_ok), int(m0_ok), int(mz_ok), int(s1_ok), int(u1_ok), int(u2_ok), int(u3_ok),
                      int(u4_ok), int(u5_ok), int(u6_ok), int(u7_ok), int(stats_ok), int(report_hdr_ok));
        report("streaming_op0_producers_sw_decode_and_cpu_map_unmap",
               toml_ok && m1_ok && m0_ok && mz_ok && s1_ok && u1_ok && u2_ok && u3_ok && u4_ok && u5_ok && u6_ok &&
                   u7_ok && stats_ok && report_hdr_ok,
               d);
    }

    // 15. Workstream A: Range C descriptor table build in WB shadow + sequential AVX2 stream to WC BAR1.
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok =
            read_patch_ok("graphics.desc_table_build_gfx.toml") && read_patch_ok("graphics.desc_table_build_cmp.toml");

        struct SyntheticView {
            uint8_t pad[0x18];
            const uint8_t* desc;
        };
        struct SyntheticCbv {
            uint8_t pad[0x38];
            const uint8_t* desc;
        };
        auto fill_pat = [](uint8_t out[32], uint8_t tag) {
            for (uint32_t b = 0; b < 32; ++b)
                out[b] = static_cast<uint8_t>(tag ^ (b * 7u));
        };
        alignas(32) uint8_t null_srv_bytes[5][32];
        alignas(32) uint8_t null_uav_bytes[5][32];
        alignas(32) uint8_t null_cbv_bytes[32];
        for (uint32_t k = 0; k < 5; ++k) {
            fill_pat(null_srv_bytes[k], static_cast<uint8_t>(0x10u + k));
            fill_pat(null_uav_bytes[k], static_cast<uint8_t>(0x20u + k));
        }
        fill_pat(null_cbv_bytes, 0x30u);
        const void* null_srv_tbl[5] = {null_srv_bytes[0], null_srv_bytes[1], null_srv_bytes[2], null_srv_bytes[3],
                                       null_srv_bytes[4]};
        const void* null_uav_tbl[5] = {null_uav_bytes[0], null_uav_bytes[1], null_uav_bytes[2], null_uav_bytes[3],
                                       null_uav_bytes[4]};
        const void* null_cbv_ptr = null_cbv_bytes;

        alignas(32) uint8_t srv_desc0[32], srv_desc1[32], uav_desc0[32], cbv_desc0[32];
        alignas(32) uint8_t lazy_srv_desc[32], lazy_cbv_desc[32];
        fill_pat(srv_desc0, 0x41u);
        fill_pat(srv_desc1, 0x42u);
        fill_pat(uav_desc0, 0x51u);
        fill_pat(cbv_desc0, 0x61u);
        fill_pat(lazy_srv_desc, 0x71u);
        fill_pat(lazy_cbv_desc, 0x72u);

        SyntheticView srv_v0{{}, srv_desc0}, srv_v1{{}, srv_desc1}, uav_v0{{}, uav_desc0};
        SyntheticCbv cbv_b0{{}, cbv_desc0};
        static SyntheticView s_lazy_srv_v{{}, nullptr};
        static SyntheticCbv s_lazy_cbv_b{{}, nullptr};
        s_lazy_srv_v.desc = lazy_srv_desc;
        s_lazy_cbv_b.desc = lazy_cbv_desc;

        struct LazyCallLog {
            uint32_t srv_calls = 0;
            uint32_t cbv_calls = 0;
            uint64_t last_cmd_ctx = 0;
            uint64_t last_slot = 0;
            uint64_t last_old_ptr = 0;
            uint64_t last_inline_bytes = 0;
            bool saw_zeroed_inline_before_call = true;
            bool return_null = false;
            uint64_t reenter_guard_va = 0;
        };
        static LazyCallLog s_gfx_log, s_cmp_log;
        struct LazyThunks {
            static __attribute__((ms_abi)) uint64_t run_srv(LazyCallLog& log, uint64_t cmd_ctx, uint64_t slot,
                                                            uint64_t old_ptr, uint64_t inline_bytes) noexcept {
                ++log.srv_calls;
                log.last_cmd_ctx = cmd_ctx;
                log.last_slot = slot;
                log.last_old_ptr = old_ptr;
                log.last_inline_bytes = inline_bytes;
                const auto* inl = reinterpret_cast<const uint16_t*>(cmd_ctx + 0x6200ull);
                log.saw_zeroed_inline_before_call &= (inl[slot] == 0u);
                if (log.reenter_guard_va) {
                    // Proves no DescriptorCheckingWriteGuard shard lock is held across lazy-upload callback.
                    host::gfx::memory::DescriptorCheckingWriteGuard nested(log.reenter_guard_va, 4096u);
                    (void)nested;
                }
                return log.return_null ? 0ull : reinterpret_cast<uint64_t>(&s_lazy_srv_v);
            }
            static __attribute__((ms_abi)) uint64_t run_cbv(LazyCallLog& log, uint64_t cmd_ctx, uint64_t slot,
                                                            uint64_t old_ptr, uint64_t inline_bytes) noexcept {
                ++log.cbv_calls;
                log.last_cmd_ctx = cmd_ctx;
                log.last_slot = slot;
                log.last_old_ptr = old_ptr;
                log.last_inline_bytes = inline_bytes;
                const auto* inl = reinterpret_cast<const uint16_t*>(cmd_ctx + 0x70c0ull);
                log.saw_zeroed_inline_before_call &= (inl[slot] == 0u);
                if (log.reenter_guard_va) {
                    host::gfx::memory::DescriptorCheckingWriteGuard nested(log.reenter_guard_va, 4096u);
                    (void)nested;
                }
                return log.return_null ? 0ull : reinterpret_cast<uint64_t>(&s_lazy_cbv_b);
            }
            static __attribute__((ms_abi)) uint64_t gfx_srv(uint64_t c, uint64_t s, uint64_t p, uint64_t b) noexcept {
                return run_srv(s_gfx_log, c, s, p, b);
            }
            static __attribute__((ms_abi)) uint64_t gfx_cbv(uint64_t c, uint64_t s, uint64_t p, uint64_t b) noexcept {
                return run_cbv(s_gfx_log, c, s, p, b);
            }
            static __attribute__((ms_abi)) uint64_t cmp_srv(uint64_t c, uint64_t s, uint64_t p, uint64_t b) noexcept {
                return run_srv(s_cmp_log, c, s, p, b);
            }
            static __attribute__((ms_abi)) uint64_t cmp_cbv(uint64_t c, uint64_t s, uint64_t p, uint64_t b) noexcept {
                return run_cbv(s_cmp_log, c, s, p, b);
            }
        };
        host::app::DescTableBuildTestBindings binds{};
        binds.null_srv = null_srv_tbl;
        binds.null_uav = null_uav_tbl;
        binds.null_cbv = &null_cbv_ptr;
        binds.gfx_srv_inline_thunk = reinterpret_cast<uint64_t>(&LazyThunks::gfx_srv);
        binds.gfx_cbv_inline_thunk = reinterpret_cast<uint64_t>(&LazyThunks::gfx_cbv);
        binds.cmp_srv_inline_thunk = reinterpret_cast<uint64_t>(&LazyThunks::cmp_srv);
        binds.cmp_cbv_inline_thunk = reinterpret_cast<uint64_t>(&LazyThunks::cmp_cbv);
        host::app::game_events_bind_desc_table_build_for_test(binds);

        std::vector<uint8_t> ctx_mem(0x13000, 0);
        const uint64_t cmd_ctx = reinterpret_cast<uint64_t>(ctx_mem.data());
        const uint64_t gfx_ctx_off = cmd_ctx + 0x12780ull;
        const uint64_t cmp_ctx_off = cmd_ctx + 0x12300ull;
        auto* srv_views = reinterpret_cast<uint64_t*>(ctx_mem.data() + 0x40);
        auto* uav_views = reinterpret_cast<uint64_t*>(ctx_mem.data() + 0x39c0);
        auto* cbv_bufs = reinterpret_cast<uint64_t*>(ctx_mem.data() + 0x5540);
        auto* srv_inl = reinterpret_cast<uint16_t*>(ctx_mem.data() + 0x6200);
        auto* cbv_inl = reinterpret_cast<uint16_t*>(ctx_mem.data() + 0x70c0);

        srv_views[1] = reinterpret_cast<uint64_t>(&srv_v0);
        srv_views[2] = reinterpret_cast<uint64_t>(&srv_v1);
        uav_views[3] = reinterpret_cast<uint64_t>(&uav_v0);
        cbv_bufs[4] = reinterpret_cast<uint64_t>(&cbv_b0);

        // Encoding helper matching gfxDescriptorTableLayout entry bits:
        //   [10:0]  = slot (0..2047)
        //   [13:12] = null_class (0..3); [15] = null_class == 4
        //   [25:16] = dst_slot (0..1023)
        auto enc_entry = [](uint32_t slot, uint32_t dst_slot, uint32_t null_cls = 0u) -> uint32_t {
            uint32_t cls_bits = (null_cls >= 4u) ? 0x8000u : ((null_cls & 3u) << 12);
            return (slot & 0x7ffu) | cls_bits | ((dst_slot & 0x3ffu) << 16);
        };
        auto make_layout = [](std::vector<uint8_t>& buf, uint16_t n_slots, uint8_t n_srv, uint8_t n_uav, uint8_t n_cbv,
                              const std::vector<uint32_t>& entries) {
            buf.assign(0x18 + entries.size() * 4u, 0);
            std::memcpy(buf.data() + 8, &n_slots, 2);
            buf[0xb] = n_srv;
            buf[0xd] = n_uav;
            buf[0xf] = n_cbv;
            if (!entries.empty())
                std::memcpy(buf.data() + 0x18, entries.data(), entries.size() * 4u);
        };

        std::vector<uint8_t> fake_range_c(32768, 0);
        alignas(64) uint8_t fake_range_ab[512];
        const uint64_t rc_base = reinterpret_cast<uint64_t>(fake_range_c.data());
        host::gfx::memory::ScopedRangeCShadow scoped_shadow(rc_base, fake_range_c.size());
        const uint8_t zero32[32] = {};
        std::vector<uint8_t> layout;

        // Case A (gfx, sparse SRV+UAV+CBV): slots {0=SRV1, 2=UAV3, 5=CBV4}; unwritten {1,3,4} zeroed inline.
        make_layout(layout, 6, 1, 1, 1, {enc_entry(1, 0), enc_entry(3, 2), enc_entry(4, 5)});
        const uint64_t dst_gfx = rc_base + 128;
        uint8_t* shadow_gfx = host::gfx::memory::range_c_shadow_write_ptr(dst_gfx, 6 * 32);
        std::memset(fake_range_c.data() + 128, 0x55, 6 * 32);
        if (shadow_gfx)
            std::memset(shadow_gfx, 0xAA, 6 * 32);
        host_ge_desc_table_build_gfx(gfx_ctx_off, layout.data(), dst_gfx);
        bool gfx_sparse_ok = shadow_gfx != nullptr && std::memcmp(fake_range_c.data() + 128, shadow_gfx, 6 * 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 0 * 32, srv_desc0, 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 1 * 32, zero32, 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 2 * 32, uav_desc0, 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 3 * 32, zero32, 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 4 * 32, zero32, 32) == 0 &&
                             std::memcmp(fake_range_c.data() + 128 + 5 * 32, cbv_desc0, 32) == 0;

        // Case B (cmp, all 5 null classes for SRV & UAV + null CBV): unbound slots 100..110.
        make_layout(layout, 11, 5, 5, 1,
                    {enc_entry(100, 0, 0), enc_entry(101, 1, 1), enc_entry(102, 2, 2), enc_entry(103, 3, 3),
                     enc_entry(104, 4, 4), enc_entry(105, 5, 0), enc_entry(106, 6, 1), enc_entry(107, 7, 2),
                     enc_entry(108, 8, 3), enc_entry(109, 9, 4), enc_entry(110, 10, 4)});
        const uint64_t dst_nulls = rc_base + 512;
        uint8_t* shadow_nulls = host::gfx::memory::range_c_shadow_write_ptr(dst_nulls, 11 * 32);
        std::memset(fake_range_c.data() + 512, 0xCC, 11 * 32);
        host_ge_desc_table_build_cmp(cmp_ctx_off, layout.data(), dst_nulls);
        bool null_classes_ok =
            shadow_nulls != nullptr && std::memcmp(fake_range_c.data() + 512, shadow_nulls, 11 * 32) == 0;
        for (uint32_t k = 0; k < 5 && null_classes_ok; ++k) {
            null_classes_ok &= std::memcmp(fake_range_c.data() + 512 + k * 32, null_srv_bytes[k], 32) == 0;
            null_classes_ok &= std::memcmp(fake_range_c.data() + 512 + (5 + k) * 32, null_uav_bytes[k], 32) == 0;
        }
        null_classes_ok &= std::memcmp(fake_range_c.data() + 512 + 10 * 32, null_cbv_bytes, 32) == 0;

        // Case C (n_slots=0 with zero counts is no-op; n_slots=0 with nonzero count writes directly).
        make_layout(layout, 0, 0, 0, 0, {});
        std::memset(fake_range_c.data() + 1024, 0xEE, 32);
        host_ge_desc_table_build_gfx(gfx_ctx_off, layout.data(), rc_base + 1024);
        bool zero_slots_ok = fake_range_c[1024] == 0xEE;
        make_layout(layout, 0, 1, 0, 0, {enc_entry(1, 0)});
        host_ge_desc_table_build_cmp(cmp_ctx_off, layout.data(), rc_base + 1024);
        zero_slots_ok &= std::memcmp(fake_range_c.data() + 1024, srv_desc0, 32) == 0;

        // Case D (outside Range C, simulating Range A/B or non-shadow destinations: writes directly, preserves
        // untouched slots, and descriptor_read_ptr passes through unchanged while Range C redirects to WB shadow).
        make_layout(layout, 3, 2, 0, 0, {enc_entry(1, 0), enc_entry(2, 2)});
        std::memset(fake_range_ab, 0x11, sizeof(fake_range_ab));
        const uint64_t ab_dst = reinterpret_cast<uint64_t>(fake_range_ab);
        host_ge_desc_table_build_gfx(gfx_ctx_off, layout.data(), ab_dst);
        const bool passthrough_ok = std::memcmp(fake_range_ab + 0, srv_desc0, 32) == 0 && fake_range_ab[32] == 0x11 &&
                                    std::memcmp(fake_range_ab + 64, srv_desc1, 32) == 0 &&
                                    host::gfx::memory::descriptor_read_ptr(fake_range_ab, 32) == fake_range_ab &&
                                    host::gfx::memory::descriptor_read_ptr(fake_range_c.data() + 128, 32) == shadow_gfx;

        // Case E (duplicate slot indices + large tables > 64 and > 256 slots):
        // n_slots=300, 150 SRVs + 149 UAVs + 1 CBV covering {0..298} with slot 5 duplicated -> slot 299 unwritten!
        std::vector<uint32_t> big_entries;
        big_entries.reserve(300);
        for (uint32_t i = 0; i < 150; ++i)
            big_entries.push_back(enc_entry(1, i));
        for (uint32_t i = 150; i < 299; ++i)
            big_entries.push_back(enc_entry(3, i));
        big_entries.push_back(enc_entry(4, 5)); // duplicate dst slot 5 (CBV overwrites SRV); slot 299 never written!
        make_layout(layout, 300, 150, 149, 1, big_entries);
        const uint64_t dst_big = rc_base + 4096;
        uint8_t* shadow_big = host::gfx::memory::range_c_shadow_write_ptr(dst_big, 300 * 32);
        std::memset(fake_range_c.data() + 4096, 0xEE, 300 * 32);
        if (shadow_big)
            std::memset(shadow_big, 0xBB, 300 * 32);
        host_ge_desc_table_build_cmp(cmp_ctx_off, layout.data(), dst_big);
        const bool big_ok = shadow_big != nullptr &&
                            std::memcmp(fake_range_c.data() + 4096, shadow_big, 300 * 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 4096 + 0 * 32, srv_desc0, 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 4096 + 5 * 32, cbv_desc0, 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 4096 + 200 * 32, uav_desc0, 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 4096 + 298 * 32, uav_desc0, 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 4096 + 299 * 32, zero32, 32) == 0 &&
                            std::memcmp(shadow_big + 299 * 32, zero32, 32) == 0;

        // Case F (lazy inline uploads for gfx & cmp + nullptr return fallback + --checking guard deadlock safety):
        s_gfx_log = {};
        s_cmp_log = {};
        srv_views[10] = 0x1234ull;
        cbv_bufs[11] = 0x5678ull;
        srv_inl[10] = 96u;
        cbv_inl[11] = 160u;
        s_gfx_log.reenter_guard_va = rc_base + 2048; // re-enters DescriptorCheckingWriteGuard across all 64 shards!
        host::gfx::memory::range_c_shadow_set_descriptor_checking(true);
        make_layout(layout, 4, 1, 0, 1, {enc_entry(10, 0, 2), enc_entry(11, 2)});
        const uint64_t dst_lazy_gfx = rc_base + 2048;
        uint8_t* shadow_lazy_gfx = host::gfx::memory::range_c_shadow_write_ptr(dst_lazy_gfx, 4 * 32);
        std::memset(fake_range_c.data() + 2048, 0xFF, 4 * 32);
        host_ge_desc_table_build_gfx(gfx_ctx_off, layout.data(), dst_lazy_gfx);
        bool lazy_checking_ok = shadow_lazy_gfx != nullptr && s_gfx_log.srv_calls == 1 && s_gfx_log.cbv_calls == 1 &&
                                s_gfx_log.last_cmd_ctx == cmd_ctx && s_gfx_log.last_slot == 11 &&
                                s_gfx_log.last_old_ptr == 0x5678ull && s_gfx_log.last_inline_bytes == 160u &&
                                s_gfx_log.saw_zeroed_inline_before_call && srv_inl[10] == 0 && cbv_inl[11] == 0 &&
                                srv_views[10] == reinterpret_cast<uint64_t>(&s_lazy_srv_v) &&
                                cbv_bufs[11] == reinterpret_cast<uint64_t>(&s_lazy_cbv_b) &&
                                std::memcmp(fake_range_c.data() + 2048, shadow_lazy_gfx, 4 * 32) == 0 &&
                                std::memcmp(fake_range_c.data() + 2048 + 0 * 32, lazy_srv_desc, 32) == 0 &&
                                std::memcmp(fake_range_c.data() + 2048 + 1 * 32, zero32, 32) == 0 &&
                                std::memcmp(fake_range_c.data() + 2048 + 2 * 32, lazy_cbv_desc, 32) == 0 &&
                                std::memcmp(fake_range_c.data() + 2048 + 3 * 32, zero32, 32) == 0;

        // Compute lazy upload returning nullptr -> must store nullptr and fall back to null descriptor class!
        s_cmp_log.return_null = true;
        s_cmp_log.reenter_guard_va = rc_base + 2304;
        srv_views[12] = 0xaaaaull;
        cbv_bufs[13] = 0xbbbbull;
        srv_inl[12] = 32u;
        cbv_inl[13] = 48u;
        make_layout(layout, 2, 1, 0, 1, {enc_entry(12, 0, 3), enc_entry(13, 1)});
        const uint64_t dst_lazy_cmp = rc_base + 2304;
        host_ge_desc_table_build_cmp(cmp_ctx_off, layout.data(), dst_lazy_cmp);
        lazy_checking_ok &= s_cmp_log.srv_calls == 1 && s_cmp_log.cbv_calls == 1 &&
                            s_cmp_log.saw_zeroed_inline_before_call && srv_views[12] == 0 && cbv_bufs[13] == 0 &&
                            std::memcmp(fake_range_c.data() + 2304 + 0 * 32, null_srv_bytes[3], 32) == 0 &&
                            std::memcmp(fake_range_c.data() + 2304 + 1 * 32, null_cbv_bytes, 32) == 0;
        host::gfx::memory::range_c_shadow_set_descriptor_checking(false);

        char d[220];
        std::snprintf(d, sizeof d, "toml=%d gfx_sparse=%d nulls=%d zero=%d passthrough=%d big300=%d lazy_chk=%d",
                      int(toml_ok), int(gfx_sparse_ok), int(null_classes_ok), int(zero_slots_ok), int(passthrough_ok),
                      int(big_ok), int(lazy_checking_ok));
        report("range_c_desc_table_build_single_pass_cpp_and_stream",
               toml_ok && gfx_sparse_ok && null_classes_ok && zero_slots_ok && passthrough_ok && big_ok &&
                   lazy_checking_ok,
               d);

        // 15b. Direct Live ReBAR Range A zero-WC-read check for desc_table_build_{gfx,cmp}:
        //      Place source descriptors inside a PROT_NONE simulated WC Range A page covered by Range A+B+C
        //      RangeCShadow (while is_immutable_range_c stays strictly on Range C). Any unredirected WC read from
        //      `src` would immediately fault; both shadowed and direct destinations must copy exact shadow bytes.
        {
            void* prot_none_a = host::os::reserve_inaccessible(0, 4096);
            bool range_a_read_ok = prot_none_a != nullptr;
            if (range_a_read_ok) {
                const uint64_t ra_va = reinterpret_cast<uint64_t>(prot_none_a);
                // Shadow spans [ra_va, ra_va + 4096) with immutable Range C scoped to [ra_va + 2048, ra_va + 4096).
                host::gfx::memory::ScopedRangeCShadow ra_shadow(ra_va, 4096, ra_va + 2048, 2048);
                range_a_read_ok &= ra_shadow.active && !host::gfx::memory::is_immutable_range_c(ra_va, 32) &&
                                   host::gfx::memory::is_immutable_range_c(ra_va + 2048, 32);
                uint8_t* sh_srv = host::gfx::memory::range_c_shadow_write_ptr(ra_va + 0 * 32, 32);
                uint8_t* sh_uav = host::gfx::memory::range_c_shadow_write_ptr(ra_va + 1 * 32, 32);
                uint8_t* sh_cbv = host::gfx::memory::range_c_shadow_write_ptr(ra_va + 2 * 32, 32);
                range_a_read_ok &= (sh_srv != nullptr && sh_uav != nullptr && sh_cbv != nullptr);
                if (range_a_read_ok) {
                    std::memcpy(sh_srv, srv_desc0, 32);
                    std::memcpy(sh_uav, uav_desc0, 32);
                    std::memcpy(sh_cbv, cbv_desc0, 32);
                    SyntheticView ra_srv_v{{}, reinterpret_cast<const uint8_t*>(ra_va + 0 * 32)};
                    SyntheticView ra_uav_v{{}, reinterpret_cast<const uint8_t*>(ra_va + 1 * 32)};
                    SyntheticCbv ra_cbv_b{{}, reinterpret_cast<const uint8_t*>(ra_va + 2 * 32)};
                    srv_views[20] = reinterpret_cast<uint64_t>(&ra_srv_v);
                    uav_views[21] = reinterpret_cast<uint64_t>(&ra_uav_v);
                    cbv_bufs[22] = reinterpret_cast<uint64_t>(&ra_cbv_b);
                    make_layout(layout, 4, 1, 1, 1, {enc_entry(20, 0), enc_entry(21, 1), enc_entry(22, 3)});

                    alignas(64) uint8_t direct_out[4 * 32];
                    std::memset(direct_out, 0x33, sizeof(direct_out));
                    host_ge_desc_table_build_gfx(gfx_ctx_off, layout.data(), reinterpret_cast<uint64_t>(direct_out));
                    range_a_read_ok &= std::memcmp(direct_out + 0 * 32, srv_desc0, 32) == 0 &&
                                       std::memcmp(direct_out + 1 * 32, uav_desc0, 32) == 0 &&
                                       direct_out[2 * 32] == 0x33 &&
                                       std::memcmp(direct_out + 3 * 32, cbv_desc0, 32) == 0;

                    std::memset(direct_out, 0x44, sizeof(direct_out));
                    host_ge_desc_table_build_cmp(cmp_ctx_off, layout.data(), reinterpret_cast<uint64_t>(direct_out));
                    range_a_read_ok &= std::memcmp(direct_out + 0 * 32, srv_desc0, 32) == 0 &&
                                       std::memcmp(direct_out + 1 * 32, uav_desc0, 32) == 0 &&
                                       direct_out[2 * 32] == 0x44 &&
                                       std::memcmp(direct_out + 3 * 32, cbv_desc0, 32) == 0;
                }
                host::os::unmap(prot_none_a, 4096);
            }
            report("desc_table_build_reads_range_a_from_wb_shadow_zero_wc_reads", range_a_read_ok);
        }

        // 15c. Range A persistent descriptor intrusive free list (`memory.range_a_freelist_{init,alloc,free}`):
        //      Verify all 3 TOML patches parse, init/alloc/free operate with zero WC BAR1 accesses on a PROT_NONE
        //      simulated Range A page via WB RangeCShadow, ABA generation tag increments on push and stays preserved
        //      on pop, empty list returns 0, fallback works without shadow, and multi-threaded stress is lossless.
        {
            const bool fl_toml_ok = read_patch_ok("memory.range_a_freelist_init.toml") &&
                                    read_patch_ok("memory.range_a_freelist_alloc.toml") &&
                                    read_patch_ok("memory.range_a_freelist_free.toml");
            struct FakeHeapObj {
                uint8_t pad[0x30];
                uint64_t stride;
            };
            struct FakeFreeList {
                void* heap;
                uint64_t base;
                std::atomic<uint64_t> head;
            };
            static uint64_t s_mock_alloc_base = 0;
            static uint64_t s_mock_alloc_count = 0;
            static uint32_t s_mock_alloc_align = 0;
            struct MockSuballoc {
                static __attribute__((ms_abi)) void alloc(void*, uint64_t* out_base, uint64_t count,
                                                          uint32_t align) noexcept {
                    s_mock_alloc_count = count;
                    s_mock_alloc_align = align;
                    *out_base = s_mock_alloc_base;
                }
            };

            FakeHeapObj heap_obj{{}, 32ull};
            void* main_heap_ptr = &heap_obj;
            FakeFreeList fl{};
            host::app::RangeAFreelistTestBindings fb{};
            fb.main_desc_heap = &main_heap_ptr;
            fb.suballoc_alloc = reinterpret_cast<uint64_t>(&MockSuballoc::alloc);
            fb.free_list = &fl;
            host::app::game_events_bind_range_a_freelist_for_test(fb);

            void* prot_none_a = host::os::reserve_inaccessible(0, 4096);
            bool shadow_fl_ok = prot_none_a != nullptr;
            bool aba_ok = false;
            bool mt_ok = false;
            if (shadow_fl_ok) {
                const uint64_t ra_va = reinterpret_cast<uint64_t>(prot_none_a);
                host::gfx::memory::ScopedRangeCShadow ra_shadow(ra_va, 4096);
                s_mock_alloc_base = ra_va;
                host_ge_range_a_freelist_init(16);
                shadow_fl_ok &= (s_mock_alloc_count == 16 && s_mock_alloc_align == 1 && fl.heap == &heap_obj &&
                                 fl.base == ra_va && fl.head.load() == 0ull);
                for (uint64_t i = 0; i < 16 && shadow_fl_ok; ++i) {
                    uint64_t got_slot = 0xdeadbeefull;
                    host_ge_range_a_freelist_alloc(&got_slot);
                    shadow_fl_ok &= (got_slot == ra_va + i * 32ull);
                }
                uint64_t empty_slot = 0xdeadbeefull;
                host_ge_range_a_freelist_alloc(&empty_slot);
                shadow_fl_ok &= (empty_slot == 0ull && (fl.head.load() & 0xffffffffull) == 0xffffffffull);

                // Push 5, 2, 9 -> ABA tag increments to 3; pop returns LIFO 9, 2, 5, then 0 preserving tag == 3.
                host_ge_range_a_freelist_free(ra_va + 5 * 32ull);
                host_ge_range_a_freelist_free(ra_va + 2 * 32ull);
                host_ge_range_a_freelist_free(ra_va + 9 * 32ull);
                const uint64_t head_after_free = fl.head.load();
                uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 1;
                host_ge_range_a_freelist_alloc(&p0);
                host_ge_range_a_freelist_alloc(&p1);
                host_ge_range_a_freelist_alloc(&p2);
                host_ge_range_a_freelist_alloc(&p3);
                const uint64_t head_after_pop = fl.head.load();
                aba_ok = ((head_after_free >> 32) == 3ull) && ((head_after_free & 0xffffffffull) == 9ull) &&
                         p0 == ra_va + 9 * 32ull && p1 == ra_va + 2 * 32ull && p2 == ra_va + 5 * 32ull && p3 == 0ull &&
                         ((head_after_pop >> 32) == 3ull) && ((head_after_pop & 0xffffffffull) == 0xffffffffull);

                // Multi-threaded ABA stress over 64 PROT_NONE slots in WB shadow.
                constexpr uint64_t kSlots = 64;
                host_ge_range_a_freelist_init(kSlots);
                std::atomic<uint64_t> in_use_mask{0};
                std::atomic<bool> dup_seen{false};
                std::vector<std::thread> workers;
                for (int t = 0; t < 4; ++t) {
                    workers.emplace_back([&] {
                        for (int it = 0; it < 500; ++it) {
                            uint64_t s = 0;
                            host_ge_range_a_freelist_alloc(&s);
                            if (!s)
                                continue;
                            const uint64_t idx = (s - ra_va) / 32ull;
                            if (idx >= kSlots || (in_use_mask.fetch_or(1ull << idx) & (1ull << idx)) != 0)
                                dup_seen.store(true, std::memory_order_relaxed);
                            in_use_mask.fetch_and(~(1ull << idx));
                            host_ge_range_a_freelist_free(s);
                        }
                    });
                }
                for (auto& w : workers)
                    w.join();
                uint64_t seen_mask = 0;
                bool drain_ok = true;
                for (uint64_t i = 0; i < kSlots; ++i) {
                    uint64_t s = 0;
                    host_ge_range_a_freelist_alloc(&s);
                    if (!s || ((s - ra_va) % 32ull) != 0) {
                        drain_ok = false;
                        break;
                    }
                    const uint64_t idx = (s - ra_va) / 32ull;
                    if (idx >= kSlots || (seen_mask & (1ull << idx)) != 0)
                        drain_ok = false;
                    seen_mask |= (1ull << idx);
                }
                uint64_t extra = 1;
                host_ge_range_a_freelist_alloc(&extra);
                mt_ok = !dup_seen.load() && drain_ok && seen_mask == ~0ull && extra == 0ull;
                host::os::unmap(prot_none_a, 4096);
            }

            // Checking mode: freelist init/free mirror next_index links to live BAR1 so RangeCShadow spot-checks
            // never false-alarm on unallocated or freed Range A slots.
            alignas(64) uint8_t chk_range_a[4 * 32]{};
            bool chk_mirror_ok = false;
            {
                const uint64_t chk_va = reinterpret_cast<uint64_t>(chk_range_a);
                host::gfx::memory::ScopedRangeCShadow chk_shadow(chk_va, sizeof(chk_range_a));
                host::gfx::memory::range_c_shadow_set_descriptor_checking(true);
                s_mock_alloc_base = chk_va;
                host_ge_range_a_freelist_init(4);
                uint32_t live0 = 0, live3 = 0;
                std::memcpy(&live0, chk_range_a + 0 * 32, sizeof(live0));
                std::memcpy(&live3, chk_range_a + 3 * 32, sizeof(live3));
                uint64_t popped = 0;
                host_ge_range_a_freelist_alloc(&popped);
                const uint32_t sentinel_w0 = 0x12345678u;
                std::memcpy(chk_range_a + 0 * 32, &sentinel_w0, sizeof(sentinel_w0));
                host_ge_range_a_freelist_free(popped);
                uint32_t live_after_free = 0;
                std::memcpy(&live_after_free, chk_range_a + 0 * 32, sizeof(live_after_free));
                host::gfx::memory::range_c_shadow_set_descriptor_checking(false);
                chk_mirror_ok = (live0 == 1u && live3 == 0xffffffffu && popped == chk_va && live_after_free == 1u);
            }

            // Fallback without RangeCShadow (plain RAM backing).
            alignas(64) uint8_t plain_range_a[8 * 32]{};
            s_mock_alloc_base = reinterpret_cast<uint64_t>(plain_range_a);
            host_ge_range_a_freelist_init(8);
            uint64_t f0 = 0, f1 = 0;
            host_ge_range_a_freelist_alloc(&f0);
            host_ge_range_a_freelist_free(f0);
            host_ge_range_a_freelist_alloc(&f1);
            const bool fallback_ok = (f0 == s_mock_alloc_base && f1 == s_mock_alloc_base);
            host::app::game_events_bind_range_a_freelist_for_test({});

            char fd[160];
            std::snprintf(fd, sizeof fd, "toml=%d shadow=%d aba=%d mt=%d chk=%d fallback=%d", int(fl_toml_ok),
                          int(shadow_fl_ok), int(aba_ok), int(mt_ok), int(chk_mirror_ok), int(fallback_ok));
            report("range_a_freelist_wb_shadow_zero_wc_reads_and_aba_lockfree",
                   fl_toml_ok && shadow_fl_ok && aba_ok && mt_ok && chk_mirror_ok && fallback_ok, fd);
        }

        // 15d. `graphics.pass_desc_update_raw_srv` (0x144e31b30): direct Range B slot-70 structured buffer SRV write
        //      (0x7fc bytes) bypassing the 6 shared Range A staging slots and slot-24 copy.
        {
            const bool toml_ok = read_patch_ok("graphics.pass_desc_update_raw_srv.toml");

            struct Slot70Call {
                void* dev = nullptr;
                uint32_t dim = 0;
                uint64_t width = 0;
                uint32_t height = 0;
                uint16_t depth = 0;
                uint16_t mips = 0;
                uint32_t res_fmt = 0;
                uint32_t sample_cnt = 0;
                uint32_t sample_qual = 0;
                uint32_t layout = 0;
                uint32_t res_flags = 0;
                uint32_t srv_fmt = 0;
                uint32_t srv_dim = 0;
                uint32_t mapping = 0;
                uint64_t first_elem = 0;
                uint32_t num_elems = 0;
                uint32_t stride = 0;
                uint32_t srv_flags = 0;
                uint64_t gpu_va = 0;
                uint32_t img_fmt = 0;
                uint64_t dest_va = 0;
                uint32_t calls = 0;
            };
            static Slot70Call s_call{};
            s_call = {};

            struct MockSlot70 {
                __attribute__((ms_abi)) static void fn(void* dev, const uint8_t* r, const uint8_t* s,
                                                       uint64_t dest) noexcept {
                    ++s_call.calls;
                    s_call.dev = dev;
                    std::memcpy(&s_call.dim, r + 0x00, 4);
                    std::memcpy(&s_call.width, r + 0x10, 8);
                    std::memcpy(&s_call.height, r + 0x18, 4);
                    std::memcpy(&s_call.depth, r + 0x1c, 2);
                    std::memcpy(&s_call.mips, r + 0x1e, 2);
                    std::memcpy(&s_call.res_fmt, r + 0x20, 4);
                    std::memcpy(&s_call.sample_cnt, r + 0x24, 4);
                    std::memcpy(&s_call.sample_qual, r + 0x28, 4);
                    std::memcpy(&s_call.layout, r + 0x2c, 4);
                    std::memcpy(&s_call.res_flags, r + 0x30, 4);
                    std::memcpy(&s_call.srv_fmt, s + 0x00, 4);
                    std::memcpy(&s_call.srv_dim, s + 0x04, 4);
                    std::memcpy(&s_call.mapping, s + 0x08, 4);
                    std::memcpy(&s_call.first_elem, s + 0x10, 8);
                    std::memcpy(&s_call.num_elems, s + 0x18, 4);
                    std::memcpy(&s_call.stride, s + 0x1c, 4);
                    std::memcpy(&s_call.srv_flags, s + 0x20, 4);
                    std::memcpy(&s_call.gpu_va, s + 0x28, 8);
                    std::memcpy(&s_call.img_fmt, s + 0x30, 4);
                    s_call.dest_va = dest;
                }
            };

            void* vtbl[72]{};
            vtbl[70] = reinterpret_cast<void*>(&MockSlot70::fn);
            struct MockDev {
                void** vtable;
            } mock_dev{vtbl};
            void* dev_ptr = &mock_dev;
            const uint32_t stride = 32u;
            const uint64_t arena_cpu = 0x100000000ull;
            const uint64_t arena_size = 0x40000000ull;
            const uint64_t arena_gpu = 0x200000000ull;

            host::app::PassDescUpdateRawSrvTestBindings pb{};
            pb.gfx_device = &dev_ptr;
            pb.desc_stride = &stride;
            pb.arena_cpu_base = &arena_cpu;
            pb.arena_size = &arena_size;
            pb.arena_gpu_base = &arena_gpu;
            host::app::game_events_bind_pass_desc_update_raw_srv_for_test(pb);

            // Layout: u8[+0xa]=2, u8[+0xb]=1 => 3 entries at +0x18.
            // Entry 0: handle 0x2a without bit 15 (must be skipped).
            // Entry 1: handle 0x2a WITH bit 15, slot 17 ((17 << 16) | 0x8000 | 0x2a).
            // Entry 2: handle 0x55 WITH bit 15, slot 41.
            alignas(8) uint8_t layout_buf[0x18 + 3 * 4]{};
            layout_buf[0x0a] = 2;
            layout_buf[0x0b] = 1;
            const uint32_t e0 = (5u << 16) | 0x2au;
            const uint32_t e1 = (17u << 16) | 0x8000u | 0x2au;
            const uint32_t e2 = (41u << 16) | 0x8000u | 0x55u;
            std::memcpy(layout_buf + 0x18 + 0, &e0, 4);
            std::memcpy(layout_buf + 0x18 + 4, &e1, 4);
            std::memcpy(layout_buf + 0x18 + 8, &e2, 4);

            alignas(8) uint8_t table_buf[0x20]{};
            const uint64_t tagged_layout = reinterpret_cast<uint64_t>(layout_buf) | 3ull;
            const uint64_t range_b_base = 0x7000000000ull;
            std::memcpy(table_buf + 0x08, &tagged_layout, 8);
            std::memcpy(table_buf + 0x10, &range_b_base, 8);

            // Case 1: Match entry 1 with garbage upper 16 bits in binding_handle and an arena CPU VA.
            const uint32_t handle_with_garbage_hi = 0xdead0000u | (0x2au << 2u) | 3u;
            host_ge_pass_desc_update_raw_srv(table_buf, handle_with_garbage_hi, arena_cpu + 0x12340ull);
            const bool arena_match_ok = s_call.calls == 1 && s_call.dev == &mock_dev && s_call.dim == 1 &&
                                        s_call.width == 0x7fcull && s_call.height == 1 && s_call.depth == 1 &&
                                        s_call.mips == 1 && s_call.res_fmt == 0 && s_call.sample_cnt == 1 &&
                                        s_call.sample_qual == 0 && s_call.layout == 1 && s_call.res_flags == 0 &&
                                        s_call.srv_fmt == 0 && s_call.srv_dim == 1 && s_call.mapping == 0x1688u &&
                                        s_call.first_elem == 0 && s_call.num_elems == 1 && s_call.stride == 0x7fcu &&
                                        s_call.srv_flags == 0 && s_call.gpu_va == arena_gpu + 0x12340ull &&
                                        s_call.img_fmt == 0 && s_call.dest_va == range_b_base + 17ull * 32ull;

            // Case 2: Non-arena VA passes through unchanged (Range E / dynamic GPU VA).
            const uint64_t range_e_va = 0x555500001000ull;
            host_ge_pass_desc_update_raw_srv(table_buf, 0x55u << 2u, range_e_va);
            const bool passthrough_ok =
                s_call.calls == 2 && s_call.gpu_va == range_e_va && s_call.dest_va == range_b_base + 41ull * 32ull;

            // Case 3: Missing handle is a clean no-op.
            host_ge_pass_desc_update_raw_srv(table_buf, 0x77u << 2u, range_e_va);
            const bool miss_noop_ok = s_call.calls == 2;

            host::app::game_events_bind_pass_desc_update_raw_srv_for_test({});
            char pd[160];
            std::snprintf(pd, sizeof pd, "toml=%d arena=%d pass=%d miss=%d", int(toml_ok), int(arena_match_ok),
                          int(passthrough_ok), int(miss_noop_ok));
            report("pass_desc_update_raw_srv_direct_slot70_no_staging_race",
                   toml_ok && arena_match_ok && passthrough_ok && miss_noop_ok, pd);
        }
    }

    // 16. RangeCShadow lock-free concurrent register/unregister stress test: proves 0 SIGSEGV (no use-after-munmap)
    //     and 0 torn (lo, size, delta) reads while readers continuously dereference `descriptor_read_ptr`.
    {
        constexpr size_t kPage = 4096;
        alignas(64) uint32_t buf_a[kPage / 4];
        alignas(64) uint32_t buf_b[kPage / 4];
        for (size_t i = 0; i < kPage / 4; ++i) {
            buf_a[i] = 0x11110000u | uint32_t(i);
            buf_b[i] = 0x22220000u | uint32_t(i);
        }
        const uint64_t va_a = reinterpret_cast<uint64_t>(buf_a);
        const uint64_t va_b = reinterpret_cast<uint64_t>(buf_b);
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> reads{0};
        std::atomic<uint64_t> bad{0};
        std::atomic<unsigned> readers_on_shadow{0};
        auto reader_fn = [&](uint32_t tid) {
            bool saw_shadow = false;
            uint64_t local_reads = 0;
            uint64_t local_bad = 0;
            size_t idx = tid * 13u;
            while (!stop.load(std::memory_order_acquire)) {
                const size_t w = idx & ((kPage / 4) - 1u);
                const auto* pa =
                    static_cast<const uint32_t*>(host::gfx::memory::descriptor_read_ptr(&buf_a[w], sizeof(uint32_t)));
                const uint32_t va_val = *pa;
                if (va_val != (0x11110000u | uint32_t(w)) && (va_val & 0xffff0000u) != 0xAAAA0000u)
                    ++local_bad;
                const auto* pb =
                    static_cast<const uint32_t*>(host::gfx::memory::descriptor_read_ptr(&buf_b[w], sizeof(uint32_t)));
                const uint32_t vb_val = *pb;
                if (vb_val != (0x22220000u | uint32_t(w)) && (vb_val & 0xffff0000u) != 0xBBBB0000u)
                    ++local_bad;
                if (!saw_shadow && pa != &buf_a[w]) {
                    saw_shadow = true;
                    readers_on_shadow.fetch_add(1);
                    readers_on_shadow.notify_one();
                }
                local_reads += 2;
                idx += 7;
            }
            reads.fetch_add(local_reads, std::memory_order_relaxed);
            bad.fetch_add(local_bad, std::memory_order_relaxed);
        };
        std::thread r0(reader_fn, 0);
        std::thread r1(reader_fn, 1);
        auto seed_fill = [](uint8_t* dst, uint64_t sz, void* ctx) {
            const uint32_t tag = *static_cast<const uint32_t*>(ctx);
            auto* out = reinterpret_cast<uint32_t*>(dst);
            for (size_t i = 0; i < sz / 4; ++i)
                out[i] = tag;
        };
        bool reg_ok = true;
        for (uint32_t iter = 0; iter < 128; ++iter) {
            uint32_t tag_a = 0xAAAA0000u | (iter & 0xffffu);
            uint32_t tag_b = 0xBBBB0000u | (iter & 0xffffu);
            reg_ok &= host::gfx::memory::range_c_shadow_register(va_a, kPage, seed_fill, &tag_a);
            // Both readers must have dereferenced a published view before it is retired.
            if (iter == 0 && reg_ok)
                for (unsigned n; (n = readers_on_shadow.load()) != 2;)
                    readers_on_shadow.wait(n);
            reg_ok &= host::gfx::memory::range_c_shadow_register(va_b, kPage, seed_fill, &tag_b);
            host::gfx::memory::range_c_shadow_unregister();
        }
        stop.store(true, std::memory_order_release);
        r0.join();
        r1.join();
        const uint64_t total_reads = reads.load(std::memory_order_relaxed);
        const uint64_t total_bad = bad.load(std::memory_order_relaxed);
        const bool ok = reg_ok && !host::gfx::memory::range_c_shadow_active() && total_reads > 0 && total_bad == 0;
        char d[140];
        std::snprintf(d, sizeof d, "reg=%d reads=%llu bad=%llu", int(reg_ok),
                      static_cast<unsigned long long>(total_reads), static_cast<unsigned long long>(total_bad));
        report("range_c_shadow_concurrent_register_unregister_stress", ok, d);
    }
}

} // namespace game_events_test
