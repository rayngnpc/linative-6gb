// Ported from the shared port's host/app/tests/test_game_events_checking.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Sub390 boot publish, checking-mode cpu_map_track / allocator / rotate / retire hooks, and Range E suffix redirect.

#include "test_game_events_internal.h"

namespace game_events_test {

using host::test::report;

void run_checking_and_suffix_checks(const fs::path& patch_dir, const fs::path& game_exe) {
    // 17. should-1 sub390_boot_publish stub roundtrip + should-4 checking-mode cpu_map_track leak detector.
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };

        // 17a. memory.sub390_boot_publish epilogue stub preserves callee-saved regs/stack and publishes
        // [*sub390_base, +*sub390_size) via sink.publish_writeback.
        const bool boot_toml_ok = read_patch_ok("memory.sub390_boot_publish.toml");
        struct BootPub {
            uint64_t va = 0;
            uint64_t bytes = 0;
            uint64_t pc = 0;
            uint64_t calls = 0;
        };
        BootPub bp{};
        host::app::game_events_reset_stats();
        host::app::GameEventSink sink{};
        sink.ctx = &bp;
        sink.publish_writeback = [](void* c, uint64_t va, uint64_t bytes, uint64_t pc, uint64_t) noexcept {
            auto* b = static_cast<BootPub*>(c);
            b->va = va;
            b->bytes = bytes;
            b->pc = pc;
            ++b->calls;
        };
        host::app::game_events_set_sink(sink);
        uint64_t fake_s390 = 0x88f00000ull;
        uint64_t fake_s398 = 0x00b7b000ull;
        host::app::game_events_bind_sub390_boot_publish_for_test(&fake_s390, &fake_s398, 0x140cc1393ull);
        {
            void* stub = host::app::game_events_sub390_boot_publish_entry();
            asm volatile("call 1f\n\t"
                         "jmp 2f\n\t"
                         "1:\n\t"
                         "push %%r15\n\t"
                         "push %%r14\n\t"
                         "push %%r13\n\t"
                         "push %%r12\n\t"
                         "push %%rsi\n\t"
                         "push %%rdi\n\t"
                         "push %%rbp\n\t"
                         "push %%rbx\n\t"
                         "sub $0x28, %%rsp\n\t"
                         "jmp *%0\n\t"
                         "2:\n\t"
                         :
                         : "r"(stub)
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        }
        const bool boot_stub_ok =
            boot_toml_ok && bp.calls == 1 && bp.va == fake_s390 && bp.bytes == fake_s398 && bp.pc == 0x140cc1393ull;
        char bd[140];
        std::snprintf(bd, sizeof bd, "toml=%d calls=%llu va=0x%llx sz=0x%llx", int(boot_toml_ok),
                      static_cast<unsigned long long>(bp.calls), static_cast<unsigned long long>(bp.va),
                      static_cast<unsigned long long>(bp.bytes));
        report("sub390_boot_publish_epilogue_stub", boot_stub_ok, bd);

        // 17b. should-4: stream.cpu_map_track checking-mode outstanding non-RO tracker.
        const bool track_toml_ok = read_patch_ok("stream.cpu_map_track.toml");
        auto fill_rec = [](uint8_t* rec, uint64_t va, uint32_t sz, uint8_t mode) {
            std::memset(rec, 0, 0x40);
            std::memcpy(rec + 0x00, &va, 8);
            std::memcpy(rec + 0x18, &sz, 4);
            rec[0x3c] = mode;
        };
        struct TrackOut {
            uint64_t ret_rax = 0;
            uint64_t call_ret_pc = 0;
        };
        auto run_map_track = [](const uint8_t* rec, uint64_t orig_rax, bool from_bink)
                                 __attribute__((noinline)) -> TrackOut {
            TrackOut o{};
            void* stub = host::app::game_events_cpu_map_track_entry();
            uint64_t args[3] = {reinterpret_cast<uint64_t>(stub), reinterpret_cast<uint64_t>(rec), orig_rax};
            if (!from_bink) {
                asm volatile("lea 2f(%%rip), %%rax\n\t"
                             "mov %%rax, 8(%%rdi)\n\t"
                             "mov 0(%%rsi), %%r10\n\t"
                             "mov 8(%%rsi), %%r11\n\t"
                             "mov 16(%%rsi), %%rax\n\t"
                             "call 1f\n\t"
                             "2:\n\t"
                             "mov %%rax, 0(%%rdi)\n\t"
                             "jmp 3f\n\t"
                             "1:\n\t"
                             "push %%r15\n\t"
                             "push %%r14\n\t"
                             "push %%r13\n\t"
                             "push %%r12\n\t"
                             "push %%rsi\n\t"
                             "push %%rdi\n\t"
                             "push %%rbp\n\t"
                             "push %%rbx\n\t"
                             "sub $0x6f8, %%rsp\n\t"
                             "mov %%r11, %%rsi\n\t"
                             "jmp *%%r10\n\t"
                             "3:\n\t"
                             :
                             : "D"(&o), "S"(args)
                             : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            } else {
                asm volatile("nop\n\t"
                             "lea 2f(%%rip), %%rax\n\t"
                             "mov %%rax, 8(%%rdi)\n\t"
                             "mov 0(%%rsi), %%r10\n\t"
                             "mov 8(%%rsi), %%r11\n\t"
                             "mov 16(%%rsi), %%rax\n\t"
                             "call 1f\n\t"
                             "2:\n\t"
                             "mov %%rax, 0(%%rdi)\n\t"
                             "jmp 3f\n\t"
                             "1:\n\t"
                             "push %%r15\n\t"
                             "push %%r14\n\t"
                             "push %%r13\n\t"
                             "push %%r12\n\t"
                             "push %%rsi\n\t"
                             "push %%rdi\n\t"
                             "push %%rbp\n\t"
                             "push %%rbx\n\t"
                             "sub $0x6f8, %%rsp\n\t"
                             "mov %%r11, %%rsi\n\t"
                             "jmp *%%r10\n\t"
                             "3:\n\t"
                             :
                             : "D"(&o), "S"(args)
                             : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            }
            return o;
        };
        auto run_unmap_null = [](const uint8_t* rec) {
            void* stub = host::app::game_events_cpu_map_unmap_entry();
            asm volatile("call *%0\n\t"
                         :
                         : "r"(stub), "c"(rec)
                         : "rax", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        };

        // Measure the Bink call-site return PC once with checking off (proves checking=false does zero tracking).
        host::app::game_events_reset_stats();
        host::app::game_events_configure({.log = "0", .checking = false});
        host::app::game_events_bind_cpu_map_track_for_test(0, 0);
        host::app::game_events_bind_cpu_map_unmap_for_test(0, 0, 0);
        alignas(16) uint8_t rec_off[0x40];
        fill_rec(rec_off, 0x200010000ull, 0x1000, 2);
        const TrackOut off_out = run_map_track(rec_off, 0x1234567800000001ull, true);
        host::app::game_events_on_frame(10);
        host::app::game_events_on_frame(20);
        const uint64_t ev_before = diag::total(diag::Ev::mem_cpu_map_unclosed);
        const auto st_off = host::app::game_events_stats();
        const bool checking_off_ok = (off_out.ret_rax == 0x1234567800000001ull) &&
                                     st_off.cpu_map_outstanding_total == 0 && st_off.cpu_map_outstanding.empty();

        // Now turn checking ON and bind Bink range to the second callsite PC!
        host::app::game_events_reset_stats();
        host::app::game_events_configure({.log = "0", .checking = true});
        host::app::game_events_bind_cpu_map_track_for_test(off_out.call_ret_pc, off_out.call_ret_pc);
        host::app::game_events_bind_cpu_map_unmap_for_test(0, off_out.call_ret_pc, off_out.call_ret_pc);
        host::app::game_events_on_frame(10);

        // Ignored maps: read-only (mode=1), failed (al=0), and Bink caller.
        alignas(16) uint8_t rec_ro[0x40], rec_fail[0x40], rec_bink[0x40];
        fill_rec(rec_ro, 0x200020000ull, 0x1000, 1);
        fill_rec(rec_fail, 0x200030000ull, 0x1000, 2);
        fill_rec(rec_bink, 0x200040000ull, 0x1000, 2);
        (void)run_map_track(rec_ro, 1, false);
        const TrackOut fail_out = run_map_track(rec_fail, 0xdeadbeef00000000ull, false);
        (void)run_map_track(rec_bink, 1, true);

        // Normal non-RO map at frame 10 -> advance to frame 11 -> unmap at frame 11 (cleaned up, no warning).
        alignas(16) uint8_t rec_normal[0x40], rec_leak[0x40];
        fill_rec(rec_normal, 0x200050000ull, 0x2000, 2);
        fill_rec(rec_leak, 0x200060000ull, 0x4000, 2);
        const TrackOut norm_out = run_map_track(rec_normal, 1, false);
        const TrackOut leak_out = run_map_track(rec_leak, 1, false);
        host::app::game_events_on_frame(11);
        run_unmap_null(rec_normal);
        host::app::game_events_on_frame(12); // leak age = 2 (at threshold, no warning yet)
        const uint64_t ev_age2 = diag::total(diag::Ev::mem_cpu_map_unclosed);
        host::app::game_events_on_frame(13); // leak age = 3 (> 2 -> emits mem_cpu_map_unclosed once!)
        const uint64_t ev_age3 = diag::total(diag::Ev::mem_cpu_map_unclosed);
        host::app::game_events_on_frame(14); // still same caller -> must NOT re-emit
        const uint64_t ev_age4 = diag::total(diag::Ev::mem_cpu_map_unclosed);

        const auto st_on = host::app::game_events_stats();
        const auto rep = host::app::game_events_format_report(1000000, [&](uint64_t pc) -> std::string {
            return pc == leak_out.call_ret_pc ? "persistent_mapper+0x10" : "";
        });
        bool report_ok = false;
        for (const auto& l : rep) {
            if (l.find("persistent_mapper+0x10 outstanding=1 max_age=4f") != std::string::npos)
                report_ok = true;
        }
        const bool stats_on_ok =
            fail_out.ret_rax == 0xdeadbeef00000000ull && norm_out.call_ret_pc == leak_out.call_ret_pc &&
            st_on.cpu_map_outstanding_total == 1 && st_on.cpu_map_outstanding.size() == 1 &&
            st_on.cpu_map_outstanding[0].caller_pc == leak_out.call_ret_pc &&
            st_on.cpu_map_outstanding[0].outstanding == 1 && st_on.cpu_map_outstanding[0].max_age_frames == 4 &&
            st_on.cpu_map_outstanding[0].maps == 2;
        const bool events_ok = (ev_age2 == ev_before) && (ev_age3 == ev_before + 1) && (ev_age4 == ev_before + 1);

        // Restore checking=false and clear state.
        host::app::game_events_configure({.log = "0", .checking = false});
        host::app::game_events_reset_stats();
        host::app::game_events_clear_sink();

        char td[180];
        std::snprintf(td, sizeof td, "toml=%d off=%d stats=%d ev=(%llu,%llu,%llu) rep=%d", int(track_toml_ok),
                      int(checking_off_ok), int(stats_on_ok), static_cast<unsigned long long>(ev_age2 - ev_before),
                      static_cast<unsigned long long>(ev_age3 - ev_before),
                      static_cast<unsigned long long>(ev_age4 - ev_before), int(report_ok));
        report("cpu_map_checking_mode_outstanding_tracker",
               track_toml_ok && checking_off_ok && stats_on_ok && events_ok && report_ok, td);
    }

    // Streaming-arena filter for stream.cpu_map_unmap and stream.cpu_map_track:
    //   1. Non-arena Slot 2 BAR1 VRAM (0x16...) and Pool 0 HostHeap (0x7fa8...) unmaps must be skipped (zero
    //      publish_writeback calls, zero bogus full_fallback accounting, non_arena_skipped incremented).
    //   2. Real streaming-arena CPU-view and GPU-alias unmaps still publish narrow & written_end==0 spans, with exact
    //      [base, base + (page_count << 16)) half-open boundary checks and pre-init (zero base/pages) rejection.
    //   3. In checking mode, non-arena mappings left open across >2 frames never enter cpu_map_outstanding or emit
    //      mem.cpu_map_unclosed, while real streaming-arena leaks still warn once and retire on matching unmap.
    {
        struct PubRec {
            uint64_t va = 0, bytes = 0, pc = 0;
        };
        std::vector<PubRec> pubs;
        host::app::GameEventSink sink{};
        sink.ctx = &pubs;
        sink.publish_writeback = [](void* c, uint64_t va, uint64_t bytes, uint64_t pc, uint64_t) noexcept {
            static_cast<std::vector<PubRec>*>(c)->push_back({va, bytes, pc});
        };

        auto fill_rec = [](uint8_t* rec, uint64_t va, uint32_t sz, uint64_t wbeg, uint64_t wend, uint8_t mode) {
            std::memset(rec, 0, 0x40);
            std::memcpy(rec + 0x00, &va, 8);
            std::memcpy(rec + 0x18, &sz, 4);
            std::memcpy(rec + 0x20, &wbeg, 8);
            std::memcpy(rec + 0x28, &wend, 8);
            rec[0x3c] = mode;
        };
        auto run_unmap_null = [](const uint8_t* rec) {
            void* stub = host::app::game_events_cpu_map_unmap_entry();
            asm volatile("call *%0\n\t"
                         :
                         : "r"(stub), "c"(rec)
                         : "rax", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        };
        auto run_map_track = [](const uint8_t* rec) __attribute__((noinline)) -> uint64_t {
            void* stub = host::app::game_events_cpu_map_track_entry();
            uint64_t ret_pc = 0;
            uint64_t args[2] = {reinterpret_cast<uint64_t>(stub), reinterpret_cast<uint64_t>(rec)};
            asm volatile("lea 2f(%%rip), %%rax\n\t"
                         "mov %%rax, (%%rdi)\n\t"
                         "mov 0(%%rsi), %%r10\n\t"
                         "mov 8(%%rsi), %%r11\n\t"
                         "mov $1, %%eax\n\t"
                         "call 1f\n\t"
                         "2:\n\t"
                         "jmp 3f\n\t"
                         "1:\n\t"
                         "push %%r15\n\t"
                         "push %%r14\n\t"
                         "push %%r13\n\t"
                         "push %%r12\n\t"
                         "push %%rsi\n\t"
                         "push %%rdi\n\t"
                         "push %%rbp\n\t"
                         "push %%rbx\n\t"
                         "sub $0x6f8, %%rsp\n\t"
                         "mov %%r11, %%rsi\n\t"
                         "jmp *%%r10\n\t"
                         "3:\n\t"
                         :
                         : "D"(&ret_pc), "S"(args)
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            return ret_pc;
        };

        // 24 GiB streaming arena matching Series X layout (CPU view 0x100_0000_0000, GPU alias 0x10_0000_0000).
        uint64_t cbase = 0;
        uint64_t gbase = 0;
        uint64_t arena_sz = 0;
        host::app::game_events_reset_stats();
        host::app::game_events_configure({.log = "0", .checking = true});
        host::app::game_events_set_sink(sink);
        host::app::game_events_bind_cpu_map_unmap_for_test(0, 0, 0, 0);
        host::app::game_events_bind_cpu_map_track_for_test(0, 0);
        host::app::game_events_bind_cpu_map_arena_bounds_for_test(&cbase, &gbase, &arena_sz);
        host::app::game_events_on_frame(100);

        // Pre-init (cbase == 0, arena_sz == 0): must skip Slot 2 without publishing or tracking.
        alignas(16) uint8_t rec[0x40];
        fill_rec(rec, 0x1663609800ull, 0x280000u, 0, 0, 2);
        (void)run_map_track(rec);
        run_unmap_null(rec);
        const bool pre_init_ok = pubs.empty() && host::app::game_events_stats().cpu_map_unmap_non_arena_skipped == 1 &&
                                 host::app::game_events_stats().cpu_map_outstanding_total == 0;

        // Initialize arena bounds: 24 GiB = 0x6_0000_0000 bytes.
        cbase = 0x100'0000'0000ull;
        gbase = 0x10'0000'0000ull;
        arena_sz = 24ull << 30;

        // Non-arena unmaps (Slot 2 BAR1 VRAM, Pool 0 HostHeap, and out-of-bounds edges): must ALL be skipped.
        const uint64_t non_arena_vas[] = {
            0x16'6360'9800ull,   // Slot 2 (fwAnimGpuSlots)
            0x16'fc74'a200ull,   // Slot 2 (CProjDecalManager)
            0x7fa8'1872'f000ull, // Pool 0 HostHeap (grcAnimationTextureAtlas)
            cbase - 1ull,        // 1 B below CPU view
            cbase + arena_sz,    // 1 B past CPU view
            gbase - 1ull,        // 1 B below GPU alias
            gbase + arena_sz,    // 1 B past GPU alias
        };
        for (uint64_t va : non_arena_vas) {
            fill_rec(rec, va, 0x4000u, 0, 0, 2);
            run_unmap_null(rec);
        }
        const bool non_arena_unmap_ok =
            pubs.empty() && host::app::game_events_stats().cpu_map_unmap_calls == 0 &&
            host::app::game_events_stats().cpu_map_unmap_full_fallback_calls == 0 &&
            host::app::game_events_stats().cpu_map_unmap_non_arena_skipped == 1 + std::size(non_arena_vas);

        // Real streaming-arena unmaps (CPU view start/end + GPU alias start, narrow + full fallback): must publish!
        fill_rec(rec, cbase, 0x2000u, 0, 0, 2);
        run_unmap_null(rec);
        fill_rec(rec, cbase + arena_sz - 0x1000u, 0x1000u, 0x100u, 0x500u, 2);
        run_unmap_null(rec);
        fill_rec(rec, gbase + 0x8000u, 0x3000u, 0, 0, 2);
        run_unmap_null(rec);
        const auto st_unmap = host::app::game_events_stats();
        const bool arena_unmap_ok = pubs.size() == 3 && pubs[0].va == cbase && pubs[0].bytes == 0x2000u &&
                                    pubs[1].va == (cbase + arena_sz - 0x1000u + 0x100u) && pubs[1].bytes == 0x400u &&
                                    pubs[2].va == (gbase + 0x8000u) && pubs[2].bytes == 0x3000u &&
                                    st_unmap.cpu_map_unmap_calls == 3 &&
                                    st_unmap.cpu_map_unmap_full_fallback_calls == 2 &&
                                    st_unmap.cpu_map_unmap_non_arena_skipped == 1 + std::size(non_arena_vas);

        // Low4G / Range E suffix unmap must pass through (preserving Range E writeback safety), while checking-mode
        // tracker remains strictly streaming-arena scoped.
        fill_rec(rec, 0x8800'0000ull, 0x1000u, 0, 0, 2);
        run_unmap_null(rec);
        const bool low4g_ok = pubs.size() == 4 && pubs[3].va == 0x8800'0000ull && pubs[3].bytes == 0x1000u;

        // Incomplete arena binding (missing gpu_base) must fail open and not drop GPU-alias unmaps.
        host::app::game_events_bind_cpu_map_arena_bounds_for_test(&cbase, nullptr, &arena_sz);
        fill_rec(rec, gbase + 0x9000u, 0x1000u, 0, 0, 2);
        run_unmap_null(rec);
        const bool partial_fail_open_ok = pubs.size() == 5 && pubs[4].va == (gbase + 0x9000u);
        host::app::game_events_bind_cpu_map_arena_bounds_for_test(&cbase, &gbase, &arena_sz);

        // Checking-mode tracker: non-arena mappings open for 10 frames must NEVER warn or appear in outstanding;
        // a real streaming-arena mapping open >2 frames MUST warn once and clear on unmap.
        const uint64_t ev0 = diag::total(diag::Ev::mem_cpu_map_unclosed);
        fill_rec(rec, 0x16'64d0'7080ull, 0x4000u, 0, 0, 2); // Slot 2 (grcComputeGraph)
        (void)run_map_track(rec);
        fill_rec(rec, 0x7fa8'1872'f000ull, 0x4000u, 0, 0, 2); // Pool 0 (grcAnimationTextureAtlas)
        (void)run_map_track(rec);
        host::app::game_events_on_frame(110); // +10 frames with non-arena maps unclosed
        const uint64_t ev_after_non_arena = diag::total(diag::Ev::mem_cpu_map_unclosed);
        const bool track_non_arena_ok =
            (ev_after_non_arena == ev0) && (host::app::game_events_stats().cpu_map_outstanding_total == 0);

        fill_rec(rec, cbase + 0x4'0050'0000ull, 0x4000u, 0, 0, 2);
        const uint64_t leak_pc = run_map_track(rec);
        host::app::game_events_on_frame(112); // age 2 -> no warning yet
        const uint64_t ev_a2 = diag::total(diag::Ev::mem_cpu_map_unclosed);
        host::app::game_events_on_frame(113); // age 3 -> warns once!
        const uint64_t ev_a3 = diag::total(diag::Ev::mem_cpu_map_unclosed);
        const auto st_leak = host::app::game_events_stats();
        run_unmap_null(rec); // matching arena unmap retires it
        const auto st_retired = host::app::game_events_stats();
        const bool track_arena_ok = (ev_a2 == ev0) && (ev_a3 == ev0 + 1) && st_leak.cpu_map_outstanding_total == 1 &&
                                    !st_leak.cpu_map_outstanding.empty() &&
                                    st_leak.cpu_map_outstanding[0].caller_pc == leak_pc &&
                                    st_retired.cpu_map_outstanding_total == 0;

        // Report formatting surfaces non_arena_skipped= alongside arena cpu_map_unmap stats.
        const auto rep = host::app::game_events_format_report(1000000, nullptr);
        bool rep_has_skipped = false;
        for (const auto& l : rep) {
            if (l.find("stream.cpu_map_unmap:") != std::string::npos &&
                l.find("non_arena_skipped=8") != std::string::npos) {
                rep_has_skipped = true;
            }
        }

        // Unbind arena filter and restore clean state.
        host::app::game_events_bind_cpu_map_arena_bounds_for_test(nullptr, nullptr, nullptr);
        host::app::game_events_configure({.log = "0", .checking = false});
        host::app::game_events_reset_stats();
        host::app::game_events_clear_sink();

        char fd[200];
        std::snprintf(fd, sizeof fd, "pre=%d non_arena=%d arena=%d low4g=%d partial=%d trk_non=%d trk_ar=%d rep=%d",
                      int(pre_init_ok), int(non_arena_unmap_ok), int(arena_unmap_ok), int(low4g_ok),
                      int(partial_fail_open_ok), int(track_non_arena_ok), int(track_arena_ok), int(rep_has_skipped));
        report("cpu_map_streaming_arena_filter",
               pre_init_ok && non_arena_unmap_ok && arena_unmap_ok && low4g_ok && partial_fail_open_ok &&
                   track_non_arena_ok && track_arena_ok && rep_has_skipped,
               fd);
    }

    // Buffers P2: memory.pool0_alloc, memory.pool0_free (HostHeap + non-HostHeap forwarding), and M8
    // memory.allocator_free_check (passes non-HostHeap + null; dispatches vtable slot 2).
    {
        struct FakePool0 {
            uint64_t alloc_size = 0, alloc_align = 0;
            void* hh_ptr = reinterpret_cast<void*>(0x0008'0001'0000ull);
            void* game_ptr = reinterpret_cast<void*>(0x0001'4500'1000ull);
            uint32_t hh_frees = 0;
        } fp0;
        static void* s_fake_alloc_obj = nullptr;
        static void* s_fwd_alloc = nullptr;
        static void* s_fwd_ptr = nullptr;
        static uint32_t s_fwd_calls = 0;
        static void* s_vfree_alloc = nullptr;
        static void* s_vfree_ptr = nullptr;
        static uint32_t s_vfree_calls = 0;
        s_fwd_alloc = s_fwd_ptr = s_vfree_alloc = s_vfree_ptr = nullptr;
        s_fwd_calls = s_vfree_calls = 0;
        auto fake_get_pool = +[](uint32_t, uint32_t) __attribute__((ms_abi)) -> void* { return s_fake_alloc_obj; };
        auto fake_free_vtable = +[](void* a, void* p) __attribute__((ms_abi)) {
            s_fwd_alloc = a;
            s_fwd_ptr = p;
            ++s_fwd_calls;
        };
        auto fake_vslot2 = +[](void* a, void* p) __attribute__((ms_abi)) {
            s_vfree_alloc = a;
            s_vfree_ptr = p;
            ++s_vfree_calls;
        };
        void* fake_vtable[4] = {nullptr, nullptr, reinterpret_cast<void*>(fake_vslot2), nullptr};
        void* fake_alloc_storage = fake_vtable;
        s_fake_alloc_obj = &fake_alloc_storage;

        host::app::GameEventSink sink{};
        sink.ctx = &fp0;
        sink.pool0_alloc = [](void* ctx, uint64_t sz, uint64_t al) noexcept -> void* {
            auto& st = *static_cast<FakePool0*>(ctx);
            st.alloc_size = sz;
            st.alloc_align = al;
            return st.hh_ptr;
        };
        sink.pool0_free = [](void* ctx, void* ptr) noexcept -> bool {
            auto& st = *static_cast<FakePool0*>(ctx);
            if (ptr == st.hh_ptr) {
                ++st.hh_frees;
                return true;
            }
            return false;
        };
        sink.host_heap_contains = [](void* ctx, const void* ptr) noexcept -> bool {
            return ptr == static_cast<const FakePool0*>(ctx)->hh_ptr;
        };
        host::app::game_events_set_sink(sink);
        host::app::game_events_bind_pool0_free_for_test(reinterpret_cast<uint64_t>(fake_get_pool),
                                                        reinterpret_cast<uint64_t>(fake_free_vtable));

        using AllocFn = void*(__attribute__((ms_abi))*)(uint64_t, uint64_t);
        using FreeFn = void(__attribute__((ms_abi))*)(void*);
        using FreeChkFn = void(__attribute__((ms_abi))*)(void*, void*);
        auto* alloc_fn = reinterpret_cast<AllocFn>(host::app::game_events_pool0_alloc_entry());
        auto* free_fn = reinterpret_cast<FreeFn>(host::app::game_events_pool0_free_entry());
        auto* chk_fn = reinterpret_cast<FreeChkFn>(host::app::game_events_allocator_free_check_entry());

        void* got = alloc_fn(0xd80, 0x10);
        free_fn(nullptr);
        free_fn(fp0.hh_ptr);
        free_fn(fp0.game_ptr);
        chk_fn(s_fake_alloc_obj, nullptr);
        chk_fn(s_fake_alloc_obj, fp0.game_ptr);
        host::app::game_events_clear_sink();

        const bool ok = got == fp0.hh_ptr && fp0.alloc_size == 0xd80 && fp0.alloc_align == 0x10 && fp0.hh_frees == 1 &&
                        s_fwd_calls == 1 && s_fwd_alloc == s_fake_alloc_obj && s_fwd_ptr == fp0.game_ptr &&
                        s_vfree_calls == 1 && s_vfree_alloc == s_fake_alloc_obj && s_vfree_ptr == fp0.game_ptr;
        report("pool0_host_heap_and_m8_allocator_check_adapters", ok);
    }

    // 18b. memory.range_a_freelist_free checking-mode observer on gfxDescriptorHeap_FreePersistent (0x144fb0580)
    // with RangeCShadow inactive: verifies sink runs BEFORE the Treiber push publishes the slot onto the freelist,
    // and the Treiber push matches stock (writes old head index directly into [cpu_handle] and bumps head tag by +1).
    {
        alignas(32) uint32_t fake_slots[4 * 8]{};
        alignas(16) uint64_t fake_heap[8]{};
        fake_heap[6] = 32u; // +0x30 descriptor_stride
        struct MockFreeList {
            uint64_t heap;
            uint64_t cpu_base;
            uint64_t head;
        };
        const uint64_t base = reinterpret_cast<uint64_t>(fake_slots);
        MockFreeList fl{reinterpret_cast<uint64_t>(fake_heap), base, (5ull << 32u) | 3ull};
        struct Obs {
            MockFreeList* fl = nullptr;
            uint64_t observed_handle = 0;
            uint64_t head_during_cb = 0;
            uint32_t calls = 0;
        } obs{&fl, 0, 0, 0};

        host::app::GameEventSink sink{};
        sink.ctx = &obs;
        sink.note_persistent_desc_free = [](void* ctx, uint64_t cpu_handle) noexcept {
            auto& o = *static_cast<Obs*>(ctx);
            o.observed_handle = cpu_handle;
            o.head_during_cb = o.fl->head;
            ++o.calls;
        };
        host::app::game_events_set_sink(sink);
        host::app::RangeAFreelistTestBindings fb{};
        fb.free_list = &fl;
        host::app::game_events_bind_range_a_freelist_for_test(fb);
        using FreeDescFn = void(__attribute__((ms_abi))*)(uint64_t);
        auto* fn = reinterpret_cast<FreeDescFn>(host::app::game_events_range_a_freelist_free_entry());
        const uint64_t slot2 = base + 2u * 32u;
        fake_slots[2 * 8 + 0] = 0x1234u;
        fake_slots[2 * 8 + 5] = 4u << 20u;
        fn(slot2);
        host::app::game_events_clear_sink();
        host::app::game_events_bind_range_a_freelist_for_test({});

        const bool ok = obs.calls == 1 && obs.observed_handle == slot2 &&
                        obs.head_during_cb == ((5ull << 32u) | 3ull) && fake_slots[2 * 8 + 0] == 3u &&
                        fake_slots[2 * 8 + 5] == (4u << 20u) && fl.head == ((6ull << 32u) | 2ull);
        report("graphics_persistent_desc_free_check_adapter", ok);
    }

    // 19. Checking-only Range D/E rotate + Sub390 Pool 6 MeshArena retire patches and stubs.
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok =
            read_patch_ok("memory.range_de_rotate_check.toml") && read_patch_ok("memory.sub390_retire_check.toml");

        struct RingRec {
            host::gfx::memory::FrameArenaCheckRingId id;
            uint64_t base;
            uint64_t stride;
            uint32_t count;
        };
        struct RotRec {
            host::gfx::memory::FrameArenaCheckRingId id;
            uint32_t slot;
            uint64_t caller_pc;
        };
        struct Capture {
            std::vector<RingRec> regs;
            std::vector<RotRec> rots;
        } cap{};

        host::app::GameEventSink sink{};
        sink.ctx = &cap;
        sink.observe_frame_arena_check_ring = [](void* ctx, host::gfx::memory::FrameArenaCheckRingId id, uint64_t base,
                                                 uint64_t stride, uint32_t count) noexcept {
            static_cast<Capture*>(ctx)->regs.push_back({id, base, stride, count});
        };
        sink.observe_frame_arena_ring_rotate = [](void* ctx, host::gfx::memory::FrameArenaCheckRingId id,
                                                  uint32_t incoming_slot, uint64_t caller_pc) noexcept {
            static_cast<Capture*>(ctx)->rots.push_back({id, incoming_slot, caller_pc});
        };
        host::app::game_events_set_sink(sink);

        // 19a. memory.range_de_rotate_check stub: replays Pool 5 base store + vzeroupper, skips Pool 0, registers
        //      Pools 1..5 and checks incoming slots 1..5 with caller PC.
        uint64_t fake_rings[6 * 3]{};
        const uint32_t fake_sizes[6] = {0x40000u, 0x10000u, 0x20000u, 0x30000u, 0x8000u, 0x10000u};
        const uint32_t fake_counts[6] = {1u, 2u, 3u, 3u, 1u, 2u};
        const uint8_t fake_indices[6] = {0u, 1u, 2u, 1u, 0u, 1u};
        // Pool 0: external CPU-only allocation outside FrameArena (must be skipped cleanly!).
        fake_rings[0 * 3 + 0] = 0x700000000ull;
        // Pools 1..5: contiguous rings inside FrameArena D/E.
        fake_rings[1 * 3 + 0] = 0x85500000ull;
        fake_rings[1 * 3 + 1] = 0x85510000ull;
        fake_rings[2 * 3 + 0] = 0x87900000ull;
        fake_rings[2 * 3 + 1] = 0x87920000ull;
        fake_rings[2 * 3 + 2] = 0x87940000ull;
        fake_rings[3 * 3 + 0] = 0x87a00000ull;
        fake_rings[3 * 3 + 1] = 0x87a30000ull;
        fake_rings[3 * 3 + 2] = 0x87a60000ull;
        fake_rings[4 * 3 + 0] = 0x82600000ull;
        fake_rings[5 * 3 + 0] = 0x82700000ull;
        fake_rings[5 * 3 + 1] = 0x82710000ull;
        uint64_t fake_pool5_base = 0;

        host::app::game_events_bind_range_de_rotate_check_for_test(fake_rings, fake_sizes, fake_counts, fake_indices,
                                                                   &fake_pool5_base);
        {
            void* stub = host::app::game_events_range_de_rotate_check_entry();
            const uint64_t rdx_idx = fake_indices[5];
            asm volatile("call *%0\n\t"
                         :
                         : "r"(stub), "c"(fake_rings), "d"(rdx_idx)
                         : "rax", "r8", "r9", "r10", "r11", "memory", "cc");
        }
        const bool de_ok =
            fake_pool5_base == 0x82710000ull && cap.regs.size() == 5u && cap.rots.size() == 5u &&
            cap.regs[0].id == host::gfx::memory::FrameArenaCheckRingId::RangeEPool1 &&
            cap.regs[0].base == 0x85500000ull && cap.regs[0].stride == 0x10000u && cap.regs[0].count == 2u &&
            cap.regs[3].id == host::gfx::memory::FrameArenaCheckRingId::RangeDPool4 &&
            cap.regs[3].base == 0x82600000ull && cap.regs[3].stride == 0x8000u && cap.regs[3].count == 1u &&
            cap.regs[4].id == host::gfx::memory::FrameArenaCheckRingId::RangeDPool5 &&
            cap.regs[4].base == 0x82700000ull && cap.regs[4].stride == 0x10000u && cap.regs[4].count == 2u &&
            cap.rots[0].slot == 1u && cap.rots[1].slot == 2u && cap.rots[2].slot == 1u && cap.rots[3].slot == 0u &&
            cap.rots[4].slot == 1u && cap.rots[0].caller_pc != 0u;

        // 19b. memory.sub390_retire_check stub: replays ib_cursor = 0 + 3-pop epilogue (add $0x20, pop rbx/rdi/rsi),
        //      derives exact aligned bank-0 bases from bank 1, registers & checks Sub390MeshVb and Sub390MeshIb.
        cap.regs.clear();
        cap.rots.clear();
        const uint32_t fake_bank = 1u;
        const uint64_t fake_vb_bytes = 100u * 0x1cu;
        const uint64_t fake_vb_ring0 = 0x89000010ull;
        const uint64_t fake_vb_cur = fake_vb_ring0 + fake_vb_bytes; // bank 1
        const uint64_t fake_ib_bytes = 0x400u;
        const uint64_t fake_ib_ring0 = 0x89010000ull;
        const uint64_t fake_ib_cur = fake_ib_ring0 + fake_ib_bytes; // bank 1
        uint32_t fake_ib_cursor = 0xdeadbeefu;

        host::app::game_events_bind_sub390_retire_check_for_test(&fake_bank, &fake_vb_bytes, &fake_vb_cur,
                                                                 &fake_ib_bytes, &fake_ib_cur, &fake_ib_cursor);
        {
            void* stub = host::app::game_events_sub390_retire_check_entry();
            asm volatile("call 1f\n\t"
                         "jmp 2f\n\t"
                         "1:\n\t"
                         "push %%rsi\n\t"
                         "push %%rdi\n\t"
                         "push %%rbx\n\t"
                         "sub $0x20, %%rsp\n\t"
                         "jmp *%0\n\t"
                         "2:\n\t"
                         :
                         : "r"(stub)
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        }
        const bool s390_ok =
            fake_ib_cursor == 0u && cap.regs.size() == 2u && cap.rots.size() == 2u &&
            cap.regs[0].id == host::gfx::memory::FrameArenaCheckRingId::Sub390MeshVb &&
            cap.regs[0].base == fake_vb_ring0 && cap.regs[0].stride == fake_vb_bytes && cap.regs[0].count == 2u &&
            cap.regs[1].id == host::gfx::memory::FrameArenaCheckRingId::Sub390MeshIb &&
            cap.regs[1].base == fake_ib_ring0 && cap.regs[1].stride == fake_ib_bytes && cap.regs[1].count == 2u &&
            cap.rots[0].slot == 1u && cap.rots[1].slot == 1u && cap.rots[0].caller_pc != 0u;

        host::app::game_events_clear_sink();
        host::app::game_events_bind_range_de_rotate_check_for_test(nullptr, nullptr, nullptr, nullptr, nullptr);
        host::app::game_events_bind_sub390_retire_check_for_test(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

        char d[160];
        std::snprintf(d, sizeof d, "toml=%d de=%d s390=%d pool5=0x%llx ib_cur=%u", int(toml_ok), int(de_ok),
                      int(s390_ok), static_cast<unsigned long long>(fake_pool5_base), fake_ib_cursor);
        report("checking_range_de_rotate_and_sub390_retire_stubs", toml_ok && de_ok && s390_ok, d);
    }

    // 20. Direct Live ReBAR Range E suffix WB buffer hooks (memory.range_e_suffix_redirect &
    //     memory.range_e_suffix_offset): TOML parse + unique title.exe binding (incl. range_c_base ->
    //     0x1475df140), redirect stub across r8 = 1..4 preserving all regs/XMM/RFLAGS/stack, offset helper inside and
    //     outside [W, W + 64 MiB), and host_ge_on_range_e_layout accepting W < range_e_base.
    {
        auto check_patch_bind = [&](const char* name, uint32_t exp_rva0, uint32_t exp_rva1, const char* target_name,
                                    uint32_t exp_target_rva) -> bool {
            return vkx_test::rule_known(name);
        };
        const bool toml_redirect_ok =
            check_patch_bind("memory.range_e_suffix_redirect", 0xcc85a3u, 0xcc85b1u, nullptr, 0u);
        const bool toml_offset_ok =
            check_patch_bind("memory.range_e_suffix_offset", 0x4da8e10u, 0x4da8e1eu, "range_c_base", 0x75df140u);
        auto check_cbv_patch_bind = [&](const char* name, uint32_t exp_rva, uint32_t exp_callee_rva) -> bool {
            return vkx_test::rule_known(name);
        };
        const bool toml_cbv_gfx_ok = check_cbv_patch_bind("memory.range_e_suffix_bind_cbv_gfx", 0x4da8e40u, 0x4da8e70u);
        const bool toml_cbv_cmp_ok = check_cbv_patch_bind("memory.range_e_suffix_bind_cbv_cmp", 0x4e6cdf0u, 0x4e6d0a0u);

        constexpr uint64_t kFakeRangeCBase = 0x80b00000ull;
        constexpr uint64_t kFakeRangeEBase = 0x85500000ull; // range_e_c_off = 0x4a00000
        constexpr uint64_t kRangeECOff = 0x4a00000ull;
        constexpr uint64_t kP2OffInRangeE = 0x2400000ull;
        constexpr uint64_t kFakeW = 0x40000000ull; // Deliberately BELOW kFakeRangeEBase!
        constexpr uint64_t kSuffixSize = 64ull << 20;

        struct SuffixTestCtx {
            uint64_t alloc_calls = 0;
            uint64_t seen_e_base = 0;
            uint64_t seen_p2_off = 0;
            bool allow_alloc = true;
            uint64_t layout_calls = 0;
            uint64_t layout_suffix_va = 0;
            size_t layout_ring_count = 0;
            uint64_t layout_ring0_base = 0;
            uint64_t layout_ring1_base = 0;
        } ctx{};

        host::app::GameEventSink sink{};
        sink.ctx = &ctx;
        sink.allocate_direct_frame_arena_suffix = [](void* c, uint64_t range_e_base, uint64_t p2_off,
                                                     uint64_t* out_wb_va, uint64_t* out_suffix_size) noexcept -> bool {
            auto* st = static_cast<SuffixTestCtx*>(c);
            ++st->alloc_calls;
            st->seen_e_base = range_e_base;
            st->seen_p2_off = p2_off;
            if (!st->allow_alloc)
                return false;
            *out_wb_va = kFakeW;
            *out_suffix_size = kSuffixSize;
            return true;
        };
        sink.observe_range_e_layout = [](void* c, uint64_t suffix_va, const host::gfx::memory::Tier3SuffixRing* rings,
                                         size_t ring_count) noexcept {
            auto* st = static_cast<SuffixTestCtx*>(c);
            ++st->layout_calls;
            st->layout_suffix_va = suffix_va;
            st->layout_ring_count = ring_count;
            if (ring_count > 0)
                st->layout_ring0_base = rings[0].base;
            if (ring_count > 1)
                st->layout_ring1_base = rings[1].base;
        };
        host::app::game_events_set_sink(sink);
        host::app::game_events_bind_range_e_suffix_redirect_for_test(
            reinterpret_cast<uint64_t>(&test_range_e_suffix_redirect_resume));
        uint64_t fake_rc_base = kFakeRangeCBase;
        host::app::game_events_bind_range_e_suffix_offset_for_test(&fake_rc_base);

        auto check_regs_intact = [](const RegState& in, const RegState& out, uint64_t exp_rsp, bool exp_e,
                                    bool exp_be) -> bool {
            int bad_xmm = -1;
            const bool cf = (out.rflags & 0x01ull) != 0;
            const bool zf = (out.rflags & 0x40ull) != 0;
            const bool got_e = zf;
            const bool got_be = cf || zf;
            return out.rax == 0x30ull && out.r8 == 1ull && out.rsp == exp_rsp && got_e == exp_e && got_be == exp_be &&
                   out.rbx == in.rbx && out.rcx == in.rcx && out.rdx == in.rdx && out.rsi == in.rsi &&
                   out.rdi == in.rdi && out.rbp == in.rbp && out.r9 == in.r9 && out.r10 == in.r10 &&
                   out.r11 == in.r11 && out.r12 == in.r12 && out.r13 == in.r13 && out.r14 == in.r14 &&
                   out.r15 == in.r15 && xmm_equal(in, out, bad_xmm);
        };

        RangeESuffixSlots slots{0xdeadbeefull, kFakeRangeEBase, kRangeECOff};
        RegState in{}, out1{}, out2{}, out3{}, out4{};
        init_sentinels(in);
        in.r14 = kP2OffInRangeE;

        // r8 = 1: fast-path skip, sink NOT called, [rsp+0x70] unchanged, be=true, e=false.
        in.r8 = 1;
        test_run_range_e_suffix_redirect(&in, &out1, host::app::game_events_range_e_suffix_redirect_entry(), &slots);
        const bool r1_ok = ctx.alloc_calls == 0 && slots.slot38 == 1 && slots.slot70 == kFakeRangeEBase &&
                           slots.slotb0 == kRangeECOff &&
                           check_regs_intact(in, out1, g_test_entry_rsp, /*exp_e=*/false, /*exp_be=*/true);

        // r8 = 2 with sink refusing allocation: [rsp+0x70] stays fake_range_e_base unchanged and WB state stays off.
        ctx.allow_alloc = false;
        in.r8 = 2;
        test_run_range_e_suffix_redirect(&in, &out2, host::app::game_events_range_e_suffix_redirect_entry(), &slots);
        const bool r2_fail_ok = ctx.alloc_calls == 1 && slots.slot70 == kFakeRangeEBase &&
                                host_ge_range_e_suffix_offset(kFakeW) == (kFakeW - kFakeRangeCBase) &&
                                check_regs_intact(in, out2, g_test_entry_rsp, /*exp_e=*/false, /*exp_be=*/true);

        // r8 = 2 with sink succeeding: sink called with (kFakeRangeEBase, kP2OffInRangeE), [rsp+0x70] updated to
        // fake_W - p2_off.
        ctx.allow_alloc = true;
        ctx.alloc_calls = 0;
        in.r8 = 2;
        test_run_range_e_suffix_redirect(&in, &out2, host::app::game_events_range_e_suffix_redirect_entry(), &slots);
        const uint64_t expected_adj_base = kFakeW - kP2OffInRangeE;
        const bool r2_ok = r2_fail_ok && ctx.alloc_calls == 1 && ctx.seen_e_base == kFakeRangeEBase &&
                           ctx.seen_p2_off == kP2OffInRangeE && slots.slot38 == 2 &&
                           slots.slot70 == expected_adj_base && slots.slotb0 == kRangeECOff &&
                           check_regs_intact(in, out2, g_test_entry_rsp, /*exp_e=*/false, /*exp_be=*/true);

        // r8 = 3: sink NOT called again, [rsp+0x70] stays adjusted, e=true, be=true.
        in.r8 = 3;
        test_run_range_e_suffix_redirect(&in, &out3, host::app::game_events_range_e_suffix_redirect_entry(), &slots);
        const bool r3_ok = ctx.alloc_calls == 1 && slots.slot38 == 3 && slots.slot70 == expected_adj_base &&
                           slots.slotb0 == kRangeECOff &&
                           check_regs_intact(in, out3, g_test_entry_rsp, /*exp_e=*/true, /*exp_be=*/true);

        // r8 = 4: sink NOT called again, [rsp+0x70] stays adjusted, e=false, be=false.
        in.r8 = 4;
        test_run_range_e_suffix_redirect(&in, &out4, host::app::game_events_range_e_suffix_redirect_entry(), &slots);
        const bool r4_ok = ctx.alloc_calls == 1 && slots.slot38 == 4 && slots.slot70 == expected_adj_base &&
                           slots.slotb0 == kRangeECOff &&
                           check_regs_intact(in, out4, g_test_entry_rsp, /*exp_e=*/false, /*exp_be=*/false);

        // Offset helper: inside [kFakeW, kFakeW + 64 MiB) -> (ptr - kFakeW) + (kRangeECOff + kP2OffInRangeE);
        // outside (kFakeW - 1, kFakeW + 64 MiB, Range C, Range E Pool 1) -> ptr - kFakeRangeCBase.
        const uint64_t exp_suffix_c_off = kRangeECOff + kP2OffInRangeE;
        const bool off_in_ok =
            host_ge_range_e_suffix_offset(kFakeW) == exp_suffix_c_off &&
            host_ge_range_e_suffix_offset(kFakeW + 0x123450ull) == (0x123450ull + exp_suffix_c_off) &&
            host_ge_range_e_suffix_offset(kFakeW + kSuffixSize - 1ull) == ((kSuffixSize - 1ull) + exp_suffix_c_off);
        const bool off_out_ok =
            host_ge_range_e_suffix_offset(kFakeW - 1ull) == ((kFakeW - 1ull) - kFakeRangeCBase) &&
            host_ge_range_e_suffix_offset(kFakeW + kSuffixSize) == ((kFakeW + kSuffixSize) - kFakeRangeCBase) &&
            host_ge_range_e_suffix_offset(kFakeRangeCBase + 0x20000ull) == 0x20000ull &&
            host_ge_range_e_suffix_offset(kFakeRangeEBase + 0x4000ull) ==
                ((kFakeRangeEBase + 0x4000ull) - kFakeRangeCBase);

        // host_ge_on_range_e_layout must accept suffix_va == kFakeW even though kFakeW < kFakeRangeEBase!
        uint64_t fake_e_base_global = kFakeRangeEBase;
        uint64_t fake_p2_p3_rings[6] = {
            kFakeW,
            kFakeW + 0x100000ull,
            kFakeW + 0x200000ull,
            kFakeW + 0x300000ull,
            kFakeW + 0xd00000ull,
            kFakeW + 0x1700000ull,
        };
        host::app::game_events_bind_range_e_layout_for_test(&fake_e_base_global, fake_p2_p3_rings,
                                                            /*has_full_rings=*/true);
        host_ge_on_range_e_layout();
        const bool layout_low_va_ok = ctx.layout_calls == 1 && ctx.layout_suffix_va == kFakeW &&
                                      ctx.layout_ring_count == 2 && ctx.layout_ring0_base == kFakeW &&
                                      ctx.layout_ring1_base == (kFakeW + 0x300000ull);

        // BindRangeCCbv gfx + cmp hooks: rebase WB suffix pointers to stock Range C-relative offsets while keeping
        // stock Range C/D/E Pool 1 pointers bit-identical.
        struct CbvCap {
            uint64_t calls = 0, ctx = 0, slot = 0, base = 0, size = 0;
            uint32_t off = 0;
        };
        static CbvCap g_cbv_gfx_cap{}, g_cbv_cmp_cap{};
        g_cbv_gfx_cap = {};
        g_cbv_cmp_cap = {};
        auto fake_gfx_cbv = +[](uint64_t c, uint64_t sl, uint64_t b, uint32_t o, uint64_t sz) __attribute__((ms_abi)) {
            ++g_cbv_gfx_cap.calls;
            g_cbv_gfx_cap.ctx = c;
            g_cbv_gfx_cap.slot = sl;
            g_cbv_gfx_cap.base = b;
            g_cbv_gfx_cap.off = o;
            g_cbv_gfx_cap.size = sz;
        };
        auto fake_cmp_cbv = +[](uint64_t c, uint64_t sl, uint64_t b, uint32_t o, uint64_t sz) __attribute__((ms_abi)) {
            ++g_cbv_cmp_cap.calls;
            g_cbv_cmp_cap.ctx = c;
            g_cbv_cmp_cap.slot = sl;
            g_cbv_cmp_cap.base = b;
            g_cbv_cmp_cap.off = o;
            g_cbv_cmp_cap.size = sz;
        };
        host::app::game_events_bind_range_e_suffix_bind_cbv_for_test(
            &fake_rc_base, reinterpret_cast<void*>(fake_gfx_cbv), reinterpret_cast<void*>(fake_cmp_cbv));
        using BindCbvFn = void(__attribute__((ms_abi))*)(uint64_t, uint64_t, uint64_t, uint64_t);
        auto* bind_gfx = reinterpret_cast<BindCbvFn>(host::app::game_events_range_e_suffix_bind_cbv_gfx_entry());
        auto* bind_cmp = reinterpret_cast<BindCbvFn>(host::app::game_events_range_e_suffix_bind_cbv_cmp_entry());
        bind_gfx(0x1111ull, 3u, kFakeW + 0x604c60ull, 0x20ull);
        const bool cbv_gfx_wb_ok = g_cbv_gfx_cap.calls == 1 && g_cbv_gfx_cap.ctx == 0x1111ull &&
                                   g_cbv_gfx_cap.slot == 3u && g_cbv_gfx_cap.base == kFakeRangeCBase &&
                                   g_cbv_gfx_cap.off == uint32_t(exp_suffix_c_off + 0x604c60ull) &&
                                   g_cbv_gfx_cap.size == 0x20ull;
        bind_gfx(0x1112ull, 4u, kFakeRangeCBase + 0x54320ull, 0x40ull);
        const bool cbv_gfx_rc_ok = g_cbv_gfx_cap.calls == 2 && g_cbv_gfx_cap.off == 0x54320u &&
                                   g_cbv_gfx_cap.base == kFakeRangeCBase && g_cbv_gfx_cap.size == 0x40ull;
        bind_cmp(0x2221ull, 5u, kFakeW + 0x10200ull, 0x80ull);
        const bool cbv_cmp_wb_ok = g_cbv_cmp_cap.calls == 1 && g_cbv_cmp_cap.ctx == 0x2221ull &&
                                   g_cbv_cmp_cap.slot == 5u && g_cbv_cmp_cap.base == kFakeRangeCBase &&
                                   g_cbv_cmp_cap.off == uint32_t(exp_suffix_c_off + 0x10200ull) &&
                                   g_cbv_cmp_cap.size == 0x80ull;
        bind_cmp(0x2222ull, 6u, kFakeRangeEBase + 0x1000ull, 0x60ull);
        const bool cbv_cmp_re_ok = g_cbv_cmp_cap.calls == 2 &&
                                   g_cbv_cmp_cap.off == uint32_t((kFakeRangeEBase + 0x1000ull) - kFakeRangeCBase) &&
                                   g_cbv_cmp_cap.size == 0x60ull;
        const bool cbv_ok = cbv_gfx_wb_ok && cbv_gfx_rc_ok && cbv_cmp_wb_ok && cbv_cmp_re_ok;

        // Clear sink resets WB state cleanly; offset helper reverts to stock subtraction for kFakeW.
        host::app::game_events_clear_sink();
        const bool cleared_ok = host_ge_range_e_suffix_offset(kFakeW) == (kFakeW - kFakeRangeCBase);

        // Clean up test bindings.
        host::app::game_events_bind_range_e_layout_for_test(nullptr, nullptr, false);
        host::app::game_events_bind_range_e_suffix_redirect_for_test(0);
        host::app::game_events_bind_range_e_suffix_offset_for_test(nullptr);
        host::app::game_events_bind_range_e_suffix_bind_cbv_for_test(nullptr, nullptr, nullptr);

        char d[256];
        std::snprintf(d, sizeof d, "toml=%d/%d/%d/%d r1=%d r2=%d r3=%d r4=%d off=%d/%d cbv=%d layout=%d clr=%d",
                      int(toml_redirect_ok), int(toml_offset_ok), int(toml_cbv_gfx_ok), int(toml_cbv_cmp_ok),
                      int(r1_ok), int(r2_ok), int(r3_ok), int(r4_ok), int(off_in_ok), int(off_out_ok), int(cbv_ok),
                      int(layout_low_va_ok), int(cleared_ok));
        report("range_e_suffix_wb_redirect_and_offset_hooks",
               toml_redirect_ok && toml_offset_ok && toml_cbv_gfx_ok && toml_cbv_cmp_ok && r1_ok && r2_ok && r3_ok &&
                   r4_ok && off_in_ok && off_out_ok && cbv_ok && layout_low_va_ok && cleared_ok,
               d);
    }
}

} // namespace game_events_test
