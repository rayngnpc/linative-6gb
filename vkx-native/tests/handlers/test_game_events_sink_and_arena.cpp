// Ported from the shared port's host/app/tests/test_game_events_sink_and_arena.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// GameEventSink, diagnostics, asset-offset tracing, Range E layout, subpage virtual op1, and sub390_commit checks.

#include "test_game_events_internal.h"
#include "vehicle_2lyr_lock.h"

extern "C" __attribute__((used)) void* v2l_test_state_ptr = nullptr;

namespace game_events_test {

using host::test::report;

void run_sink_and_arena_checks(const fs::path& patch_dir, const fs::path& game_exe) {
    // ---- 6. GameEventSink receives exact spans/retirements/writebacks with strictly increasing sequence numbers
    {
        struct SinkLog {
            uint64_t placed_seq = 0, placed_va = 0, placed_bytes = 0, placed_pc = 0;
            size_t placed_n = 0;
            uint64_t virt_seq = 0, virt_va = 0, virt_bytes = 0, virt_pc = 0;
            size_t virt_n = 0;
            uint64_t retire_seq = 0, retire_va = 0, retire_bytes = 0;
            uint64_t wb_seq = 0, wb_va = 0, wb_bytes = 0, wb_pc = 0;
        } slog;
        host::app::GameEventSink sink;
        sink.ctx = &slog;
        sink.publish_placed = [](void* ctx, const host::app::GameEventSpan* spans, size_t count,
                                 host::gfx::memory::EventTrackPolicy, const char*, uint64_t pc, uint64_t seq) noexcept {
            auto* l = static_cast<SinkLog*>(ctx);
            l->placed_seq = seq;
            l->placed_n = count;
            if (count) {
                l->placed_va = spans[0].cpu_va;
                l->placed_bytes = spans[0].bytes;
            }
            l->placed_pc = pc;
        };
        sink.publish_virtual = [](void* ctx, const host::app::GameEventSpan* spans, size_t count, const char*,
                                  uint64_t pc, uint64_t seq) noexcept {
            auto* l = static_cast<SinkLog*>(ctx);
            l->virt_seq = seq;
            l->virt_n = count;
            if (count) {
                l->virt_va = spans[0].cpu_va;
                l->virt_bytes = spans[0].bytes;
            }
            l->virt_pc = pc;
        };
        sink.retire_subpages = [](void* ctx, uint64_t va, uint64_t bytes, uint64_t seq) noexcept {
            auto* l = static_cast<SinkLog*>(ctx);
            l->retire_seq = seq;
            l->retire_va = va;
            l->retire_bytes = bytes;
        };
        sink.publish_writeback = [](void* ctx, uint64_t va, uint64_t bytes, uint64_t pc, uint64_t seq) noexcept {
            auto* l = static_cast<SinkLog*>(ctx);
            l->wb_seq = seq;
            l->wb_va = va;
            l->wb_bytes = bytes;
            l->wb_pc = pc;
        };
        host::app::game_events_set_sink(sink);

        // 1. placed_chunks (with both a virtual span and a physical span)
        uint64_t cpu_base = 0x10000000000ull, gpu_base = 0x14000000000ull;
        host::app::game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&test_placed_resume), &cpu_base,
                                                           &gpu_base);
        struct {
            uint8_t v = 1, p = 1, pad[14]{};
            struct {
                uint64_t src, dst, bytes;
            } e[2];
        } map;
        map.e[0] = {0x40000000ull, 0x10000100000ull, 0x3000};
        map.e[1] = {0x50000000ull, 0x10000123400ull, 0x280};
        RegState in{}, out{};
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(&map);
        test_run_placed_chunks(&in, &out, host::app::game_events_placed_chunks_entry());

        // 2. release_subpages
        host::app::game_events_bind_release_subpages_for_test(reinterpret_cast<uint64_t>(&test_release_resume),
                                                              reinterpret_cast<uint64_t>(&test_release_helper_fn));
        init_sentinels(in);
        in.r15 = 0x10000000000ull;
        in.rdi = 0x123000ull;
        in.r14 = in.rdi;
        in.rsi = 1;
        in.rdx = 1;
        g_test_helper_ret = 0;
        test_run_release_subpages(&in, &out, host::app::game_events_release_subpages_entry());

        // 3. explicit_writeback
        host::app::game_events_bind_explicit_writeback_for_test(reinterpret_cast<uint64_t>(&test_writeback_resume));
        alignas(64) uint8_t buf[128]{};
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(buf) + 16;
        in.rdx = 96;
        test_run_explicit_writeback(&in, &out, host::app::game_events_explicit_writeback_entry());

        // B02: Skew game_events history by 200 retirements and verify the shared memory sequence allocator stays
        // strictly ahead (so a later video edge using next_event_seq() is never rejected by an app-side retire_seq).
        const uint64_t retire_seq_first = slog.retire_seq;
        init_sentinels(in);
        in.r15 = 0x10000000000ull;
        in.rdi = 0x123000ull;
        in.r14 = in.rdi;
        in.rsi = 1;
        in.rdx = 1;
        g_test_helper_ret = 0;
        for (int i = 0; i < 200; ++i)
            test_run_release_subpages(&in, &out, host::app::game_events_release_subpages_entry());
        const uint64_t retire_seq_skewed = slog.retire_seq;
        const uint64_t video_seq_after = host::gfx::memory::next_event_seq();

        host::app::game_events_clear_sink();

        const bool ok = slog.placed_n == 1 && slog.placed_va == 0x10000123400ull && slog.placed_bytes == 0x280 &&
                        slog.placed_pc == reinterpret_cast<uint64_t>(&test_placed_after_call) && slog.virt_n == 1 &&
                        slog.virt_va == 0x10000100000ull && slog.virt_bytes == 0x3000 &&
                        slog.virt_pc == reinterpret_cast<uint64_t>(&test_placed_after_call) &&
                        slog.virt_seq == slog.placed_seq && slog.retire_va == 0x10000123000ull &&
                        slog.retire_bytes == 0x1000 && slog.wb_va == reinterpret_cast<uint64_t>(buf) + 16 &&
                        slog.wb_bytes == 96 && slog.wb_pc == reinterpret_cast<uint64_t>(&test_writeback_after_call) &&
                        slog.placed_seq > 0 && retire_seq_first > slog.placed_seq && slog.wb_seq > retire_seq_first &&
                        retire_seq_skewed >= slog.wb_seq + 200 && video_seq_after > retire_seq_skewed;
        char d[200];
        std::snprintf(
            d, sizeof d, "seqs=%llu<%llu<%llu video=%llu va=0x%llx/0x%llx bytes=0x%llx/0x%llx",
            static_cast<unsigned long long>(slog.placed_seq), static_cast<unsigned long long>(slog.wb_seq),
            static_cast<unsigned long long>(retire_seq_skewed), static_cast<unsigned long long>(video_seq_after),
            static_cast<unsigned long long>(slog.placed_va), static_cast<unsigned long long>(slog.retire_va),
            static_cast<unsigned long long>(slog.placed_bytes), static_cast<unsigned long long>(slog.retire_bytes));
        report("game_event_sink_delivers_exact_spans_and_monotonic_seq", ok, d);
    }

    // ---- 7. S03: release_subpages diagnostic logging must NOT invoke the logger inside the guest-lock callback
    {
        host::app::game_events_configure({.log = "64"});
        host::app::game_events_reset_stats();
        static std::thread::id s_cb_tid;
        static int s_cb_log_calls = 0;
        static int s_total_log_calls = 0;
        static std::string s_last_line;
        s_cb_log_calls = 0;
        s_total_log_calls = 0;
        s_last_line.clear();
        host::app::game_events_set_logger([](const char* line) {
            ++s_total_log_calls;
            if (std::this_thread::get_id() == s_cb_tid)
                ++s_cb_log_calls;
            s_last_line = line ? line : "";
        });
        host::app::game_events_bind_release_subpages_for_test(reinterpret_cast<uint64_t>(&test_release_resume),
                                                              reinterpret_cast<uint64_t>(&test_release_helper_fn));
        std::thread worker([&] {
            s_cb_tid = std::this_thread::get_id();
            RegState in{}, out{};
            init_sentinels(in);
            in.r15 = 0x10000000000ull;
            in.rdi = 0x222000ull;
            in.r14 = in.rdi;
            in.rsi = 2;
            in.rdx = 2;
            g_test_helper_ret = 0;
            test_run_release_subpages(&in, &out, host::app::game_events_release_subpages_entry());
        });
        worker.join();
        const int calls_during_cb = s_cb_log_calls;
        const int total_before_drain = s_total_log_calls;
        // Consumer drain happens on the report/consumer thread (here main thread).
        (void)host::app::game_events_format_report(1000000, {});
        host::app::game_events_set_logger(nullptr);
        host::app::game_events_configure({});
        host::app::game_events_reset_stats();
        const bool ok = calls_during_cb == 0 && total_before_drain == 0 && s_total_log_calls >= 1 &&
                        s_last_line.find("release_subpages") != std::string::npos &&
                        s_last_line.find("0x10000222000") != std::string::npos;
        char d[160];
        std::snprintf(d, sizeof d, "cb_calls=%d before_drain=%d total=%d line=%s", calls_during_cb, total_before_drain,
                      s_total_log_calls, s_last_line.c_str());
        report("release_subpages_diagnostics_defer_logging_to_consumer_thread", ok, d);
    }

    vkx_test::skipped("placed_chunks_caller_policy_on_game_text", "runs on a copy of the title's .text");

    // ---- 9. Piece 1 texture-model hooks: release_subpages translates CPU->GPU VA and mip_residency forwards swap
    {
        host::app::game_events_reset_stats();
        struct ObsLog {
            uint64_t retire_cpu = 0, retire_bytes = 0;
            uint64_t rel_gpu = 0, rel_cpu = 0, rel_bytes = 0, rel_pc = 0;
            uint64_t mip_old_gpu = 0, mip_res_gpu = 0, mip_bytes = 0;
            uint8_t mip_comp = 0, mip_cap = 0;
            int rel_calls = 0, mip_calls = 0;
        } obs;
        uint64_t cpu_base = 0x10000000000ull;
        uint64_t gpu_base = 0x20000000000ull;
        host::app::game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&test_placed_resume), &cpu_base,
                                                           &gpu_base);
        host::app::game_events_bind_release_subpages_for_test(reinterpret_cast<uint64_t>(&test_release_resume),
                                                              reinterpret_cast<uint64_t>(&test_release_helper_fn));
        host::app::game_events_bind_mip_residency_for_test(reinterpret_cast<uint64_t>(&test_mip_resume));

        host::app::GameEventSink sink;
        sink.ctx = &obs;
        sink.retire_subpages = [](void* ctx, uint64_t cpu_va, uint64_t bytes, uint64_t) noexcept {
            auto* l = static_cast<ObsLog*>(ctx);
            l->retire_cpu = cpu_va;
            l->retire_bytes = bytes;
        };
        sink.observe_release_gpu = [](void* ctx, uint64_t gpu_va, uint64_t cpu_va, uint64_t bytes,
                                      uint64_t caller_pc) noexcept {
            auto* l = static_cast<ObsLog*>(ctx);
            ++l->rel_calls;
            l->rel_gpu = gpu_va;
            l->rel_cpu = cpu_va;
            l->rel_bytes = bytes;
            l->rel_pc = caller_pc;
        };
        sink.observe_mip_residency = [](void* ctx, uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes,
                                        uint8_t completed_rank, uint8_t cap_rank) noexcept {
            auto* l = static_cast<ObsLog*>(ctx);
            ++l->mip_calls;
            l->mip_old_gpu = old_gpu_va;
            l->mip_res_gpu = res_gpu_va;
            l->mip_bytes = res_bytes;
            l->mip_comp = completed_rank;
            l->mip_cap = cap_rank;
        };
        host::app::game_events_set_sink(sink);

        RegState in{}, out{};
        init_sentinels(in);
        in.r15 = cpu_base;
        in.rdi = 0x123000ull;
        in.r14 = in.rdi;
        in.rsi = 4;
        in.rdx = 4;
        g_test_helper_ret = 0;
        test_run_release_subpages(&in, &out, host::app::game_events_release_subpages_entry());

        alignas(16) uint8_t handle[16]{};
        alignas(16) uint8_t work[16]{};
        alignas(16) uint8_t resource[32]{};
        alignas(16) uint8_t entry[16]{};
        const uint32_t w0 = 7u;
        const uint64_t old_cpu_va = cpu_base + 0x500000ull;
        const uint64_t res_gpu_va = gpu_base + 0x600000ull;
        const uint32_t count = 64u;
        const uint16_t unit = 0x400u;
        std::memcpy(handle, &w0, 4);
        std::memcpy(work + 8, &old_cpu_va, 8);
        std::memcpy(resource + 8, &count, 4);
        std::memcpy(resource + 0xc, &unit, 2);
        std::memcpy(resource + 0x18, &res_gpu_va, 8);
        entry[0xc] = 3;
        entry[0xe] = 5;
        init_sentinels(in);
        in.rcx = reinterpret_cast<uint64_t>(handle);
        in.rdx = reinterpret_cast<uint64_t>(work);
        in.r8 = reinterpret_cast<uint64_t>(resource);
        in.rax = reinterpret_cast<uint64_t>(entry);
        test_run_mip_residency(&in, &out, host::app::game_events_mip_residency_entry());

        host::app::game_events_clear_sink();

        const bool ok = obs.rel_calls == 1 && obs.retire_cpu == cpu_base + 0x123000ull && obs.retire_bytes == 0x4000 &&
                        obs.rel_cpu == cpu_base + 0x123000ull && obs.rel_gpu == gpu_base + 0x123000ull &&
                        obs.rel_bytes == 0x4000 && obs.rel_pc == reinterpret_cast<uint64_t>(&test_release_after_call) &&
                        obs.mip_calls == 1 && obs.mip_old_gpu == gpu_base + 0x500000ull &&
                        obs.mip_res_gpu == gpu_base + 0x600000ull && obs.mip_bytes == 0x10000 && obs.mip_comp == 3 &&
                        obs.mip_cap == 5;
        char d[200];
        std::snprintf(d, sizeof d, "rel_gpu=0x%llx mip_old=0x%llx mip_res=0x%llx bytes=0x%llx comp=%u cap=%u",
                      static_cast<unsigned long long>(obs.rel_gpu), static_cast<unsigned long long>(obs.mip_old_gpu),
                      static_cast<unsigned long long>(obs.mip_res_gpu), static_cast<unsigned long long>(obs.mip_bytes),
                      unsigned(obs.mip_comp), unsigned(obs.mip_cap));
        report("game_event_sink_translates_release_gpu_va_and_forwards_mip_residency", ok, d);
    }

    // ---- 10. Opt-in asset-offset tracing (VKX_TRACE_ASSET_OFFSETS) & placed_chunks timestamps
    {
        static std::vector<std::string> s_lines;
        s_lines.clear();
        host::app::game_events_set_logger([](const char* line) {
            if (line)
                s_lines.emplace_back(line);
        });

        uint64_t cpu_base = 0x10000000000ull;
        uint64_t gpu_base = 0x14000000000ull;
        host::app::game_events_bind_placed_chunks_for_test(reinterpret_cast<uint64_t>(&test_placed_resume), &cpu_base,
                                                           &gpu_base);

        struct __attribute__((packed)) FakeMap4 {
            uint8_t v, p;
            uint8_t pad[14];
            struct {
                uint64_t src, dst, bytes;
            } e[4];
        };

        auto run_placed = [&](const FakeMap4& m) {
            FakeMap4 local = m;
            RegState in{}, out{};
            init_sentinels(in);
            in.rcx = reinterpret_cast<uint64_t>(&local);
            test_run_placed_chunks(&in, &out, host::app::game_events_placed_chunks_entry());
            std::memset(&local, 0, sizeof local);
        };

        // Seed shared monotonic clock origin 10s in the past (mirrors runlog_init seeding g_t0_ns).
        {
            const uint64_t mono_ns = host::os::mono_ns();
            host::app::game_events_set_clock_t0_ns(mono_ns > 10'000'000'000ull ? mono_ns - 10'000'000'000ull : 1);
        }

        // 10a. No trace_asset_offsets produces zero trace lines (zero-overhead disabled path).
        host::app::game_events_configure({});
        host::app::game_events_reset_stats();
        const bool disabled_when_unset = !host::app::game_events_asset_trace_enabled();
        std::vector<uint8_t> virt_buf(0x4000, 0xaa);
        const uint64_t virt_va = reinterpret_cast<uint64_t>(virt_buf.data());
        host::app::game_events_observe_ds_enqueue(0x1, virt_va, virt_buf.size(), 0x377779010ull, UINT64_MAX);
        FakeMap4 map_unset{};
        map_unset.v = 1;
        map_unset.p = 0;
        map_unset.e[0] = {0, virt_va, virt_buf.size()};
        run_placed(map_unset);
        const bool unset_silent = disabled_when_unset && s_lines.empty();
        report("asset_trace_unset_env_produces_zero_lines", unset_silent,
               "enabled=" + std::to_string(int(!disabled_when_unset)) + " lines=" + std::to_string(s_lines.size()));

        // 10b. Regular placed_chunks logging (game_events_log=1) always includes monotonic +<us>us timestamp.
        s_lines.clear();
        host::app::game_events_configure({.log = "1"});
        host::app::game_events_reset_stats();
        run_placed(map_unset);
        bool ts_ok = false;
        if (s_lines.size() == 1) {
            const std::string& l = s_lines[0];
            ts_ok = l.rfind("[events] placed_chunks +", 0) == 0 && l.find("us ret=0x") != std::string::npos;
        }
        report("placed_chunks_event_log_includes_monotonic_timestamp", ts_ok, s_lines.empty() ? "none" : s_lines[0]);

        // 10c. Matching DS enqueue + placed_chunks (with game_events_log off!) logs exact offset, VA, dt_ms,
        // 16-byte chunk sample, and HD triangle witness sample, while non-matching offsets/VAs stay silent.
        s_lines.clear();
        host::app::game_events_configure({.asset_offsets = "377779010, 0x37778bb90+0x38033c, 38ab635f0"});
        host::app::game_events_reset_stats();
        const bool enabled_when_set = host::app::game_events_asset_trace_enabled();

        // Populate known 16-byte patterns at chunk starts and at the HD graphics triangle witness (+0x38033c).
        for (size_t i = 0; i < 16; ++i)
            virt_buf[i] = static_cast<uint8_t>(0x10 + i);
        std::vector<uint8_t> phys_buf(0x380400, 0x00);
        for (size_t i = 0; i < 16; ++i) {
            phys_buf[i] = static_cast<uint8_t>(0xa0 + i);
            phys_buf[0x38033c + i] = static_cast<uint8_t>(0x50 + i);
        }
        const uint64_t phys_va = reinterpret_cast<uint64_t>(phys_buf.data());

        // Non-matching offset and memory-source request must both be completely silent.
        host::app::game_events_observe_ds_enqueue(0x1, virt_va, virt_buf.size(), 0x111111110ull, UINT64_MAX);
        host::app::game_events_observe_ds_enqueue(0x1 | (1ull << 22), phys_va, phys_buf.size(), 0x37778bb90ull,
                                                  UINT64_MAX);
        const bool non_matching_ds_silent = s_lines.empty();

        // Enqueue watched virtual + physical chunks with explicit known timestamps.
        const uint64_t now_before = host::app::game_events_elapsed_us();
        const uint64_t enq_v_us = now_before >= 12'500 ? (now_before - 12'500) : 0;
        const uint64_t enq_p_us = now_before >= 25'000 ? (now_before - 25'000) : 0;
        host::app::game_events_observe_ds_enqueue(0x1, virt_va, virt_buf.size(), 0x377779010ull, enq_v_us);
        host::app::game_events_observe_ds_enqueue(0x1, phys_va, phys_buf.size(), 0x37778bb90ull, enq_p_us);
        const bool ds_enq_logged = s_lines.size() == 2 && s_lines[0].find("[asset-trace] +") == 0 &&
                                   s_lines[0].find("ds_enq off=0x377779010") != std::string::npos &&
                                   s_lines[1].find("ds_enq off=0x37778bb90") != std::string::npos;

        // placed_chunks with 2 virtual (1 match + 1 non-match) and 2 physical (1 match + 1 non-match).
        FakeMap4 map_match{};
        map_match.v = 2;
        map_match.p = 2;
        map_match.e[0] = {0, virt_va, virt_buf.size()};
        map_match.e[1] = {0, 0x10099990000ull, 0x2000}; // unmatched virtual VA
        map_match.e[2] = {0, phys_va, phys_buf.size()};
        map_match.e[3] = {0, 0x10088880000ull, 0x1000}; // unmatched physical VA
        run_placed(map_match);

        char want_va_v[64], want_va_p[64];
        std::snprintf(want_va_v, sizeof want_va_v, "va=0x%" PRIx64 "(+0x%" PRIx64 ")", virt_va,
                      uint64_t(virt_buf.size()));
        std::snprintf(want_va_p, sizeof want_va_p, "va=0x%" PRIx64 "(+0x%" PRIx64 ")", phys_va,
                      uint64_t(phys_buf.size()));
        auto correct_delay = [](const std::string& line, uint64_t enqueued) {
            uint64_t placed = 0;
            const size_t pos = line.find("dt_ms=");
            if (pos == std::string::npos || std::sscanf(line.c_str(), "[asset-trace] +%" SCNu64 "us", &placed) != 1 ||
                placed < enqueued)
                return false;
            return std::strtod(line.c_str() + pos + 6, nullptr) == double(placed - enqueued) / 1000.0;
        };
        const bool placed_matched_ok =
            s_lines.size() == 4 && s_lines[2].find("[asset-trace] +") == 0 &&
            s_lines[2].find("placed_chunks") != std::string::npos && s_lines[2].find("V=2 P=2") != std::string::npos &&
            s_lines[2].find("matched_off=0x377779010") != std::string::npos &&
            s_lines[2].find(want_va_v) != std::string::npos &&
            s_lines[2].find("sample=101112131415161718191a1b1c1d1e1f") != std::string::npos &&
            correct_delay(s_lines[2], enq_v_us) && s_lines[3].find("[asset-trace] +") == 0 &&
            s_lines[3].find("matched_off=0x37778bb90") != std::string::npos &&
            s_lines[3].find(want_va_p) != std::string::npos &&
            s_lines[3].find("sample=a0a1a2a3a4a5a6a7a8a9aaabacadaeaf") != std::string::npos &&
            s_lines[3].find("witness@+0x38033c=505152535455565758595a5b5c5d5e5f") != std::string::npos &&
            correct_delay(s_lines[3], enq_p_us);

        // Completely non-matching placed_chunks call produces zero additional lines.
        FakeMap4 map_nomatch{};
        map_nomatch.v = 1;
        map_nomatch.p = 1;
        map_nomatch.e[0] = {0, 0x10077770000ull, 0x1000};
        map_nomatch.e[1] = {0, 0x10066660000ull, 0x2000};
        run_placed(map_nomatch);
        const bool nomatch_placed_silent = s_lines.size() == 4;

        report("asset_trace_matches_ds_enqueue_and_placed_chunks_with_samples",
               enabled_when_set && non_matching_ds_silent && ds_enq_logged && placed_matched_ok &&
                   nomatch_placed_silent,
               "lines=" + std::to_string(s_lines.size()));

        // 10d. VA reuse matches the latest generation, and ring wraparound (>64 entries) stays bounded cleanly.
        s_lines.clear();
        host::app::game_events_reset_stats();
        std::vector<uint8_t> reuse_buf(0x4000, 0x33);
        const uint64_t reuse_va = reinterpret_cast<uint64_t>(reuse_buf.data());
        const uint64_t t_now = host::app::game_events_elapsed_us();
        const uint64_t t_old = t_now >= 500'000 ? (t_now - 500'000) : 0; // 500 ms ago (gen 1)
        const uint64_t t_new = t_now >= 5'000 ? (t_now - 5'000) : 0;     // 5 ms ago (gen 2)
        host::app::game_events_observe_ds_enqueue(0x1, reuse_va, reuse_buf.size(), 0x377779010ull, t_old);
        host::app::game_events_observe_ds_enqueue(0x1, reuse_va, reuse_buf.size(), 0x38ab635f0ull, t_new);
        s_lines.clear();
        FakeMap4 map_reuse{};
        map_reuse.v = 0;
        map_reuse.p = 1;
        map_reuse.e[0] = {0, reuse_va, reuse_buf.size()};
        run_placed(map_reuse);
        const bool reuse_latest_gen =
            s_lines.size() == 1 && s_lines[0].find("matched_off=0x38ab635f0") != std::string::npos &&
            s_lines[0].find("matched_off=0x377779010") == std::string::npos && correct_delay(s_lines[0], t_new);

        // Push 70 distinct watched enqueues to wrap the 64-entry ring and evict reuse_va.
        for (uint64_t i = 0; i < 70; ++i) {
            host::app::game_events_observe_ds_enqueue(0x1, 0x10200000000ull + i * 0x10000ull, 0x4000, 0x377779010ull,
                                                      UINT64_MAX);
        }
        s_lines.clear();
        // Evicted reuse_va must no longer match; newest ring entry (i=69) must match.
        run_placed(map_reuse);
        const bool evicted_silent = s_lines.empty();
        FakeMap4 map_newest{};
        map_newest.v = 0;
        map_newest.p = 1;
        map_newest.e[0] = {0, 0x10200000000ull + 69 * 0x10000ull, 0x4000};
        run_placed(map_newest);
        const bool newest_matched = s_lines.size() == 1 &&
                                    s_lines[0].find("matched_off=0x377779010") != std::string::npos &&
                                    s_lines[0].find("sample=unreadable") != std::string::npos;

        host::app::game_events_set_logger(nullptr);
        host::app::game_events_configure({});
        host::app::game_events_reset_stats();

        char d[160];
        std::snprintf(d, sizeof d, "reuse_latest=%d evicted=%d newest=%d", int(reuse_latest_gen), int(evicted_silent),
                      int(newest_matched));
        report("asset_trace_va_reuse_matches_latest_gen_and_ring_wraps",
               reuse_latest_gen && evicted_silent && newest_matched, d);
    }

    // 11. Range E layout hook (memory.range_e_layout) and CPU bitset redirect patches parse cleanly and stub
    // preserves callee-saved registers/stack while forwarding (suffix_va, sub390_va, sub390_sz) to sink.
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok = read_patch_ok("memory.range_e_layout.toml") &&
                             read_patch_ok("memory.range_e_cpu_bitset_2e0.toml") &&
                             read_patch_ok("memory.range_e_cpu_bitset_2f0.toml") &&
                             read_patch_ok("memory.range_e_batch_records_a.toml") &&
                             read_patch_ok("memory.range_e_batch_records_b.toml") &&
                             read_patch_ok("memory.range_e_batch_bitset_2f0.toml");

        uint64_t fake_base = 0x85500000ull;
        uint64_t fake_p2 = 0x87900000ull;
        host::app::game_events_bind_range_e_layout_for_test(&fake_base, &fake_p2);

        struct Obs {
            uint64_t suffix_va = 0;
            host::gfx::memory::Tier3SuffixRing rings[4]{};
            size_t ring_count = 0;
            int calls = 0;
        } obs;
        host::app::GameEventSink sink{};
        sink.ctx = &obs;
        sink.observe_range_e_layout = [](void* ctx, uint64_t sv, const host::gfx::memory::Tier3SuffixRing* r,
                                         size_t rn) noexcept {
            auto* o = static_cast<Obs*>(ctx);
            o->suffix_va = sv;
            o->ring_count = std::min<size_t>(rn, 4);
            for (size_t i = 0; i < o->ring_count; ++i)
                o->rings[i] = r[i];
            ++o->calls;
        };
        host::app::game_events_set_sink(sink);

        // Enter host_ge_range_e_layout_stub with the exact stack frame layout grcGpuHeap_LayoutRangesDE has at
        // 0x140cc89a8 (8 callee-saved pushes + sub rsp, 0x108), verify all callee-saved registers round-trip intact.
        uint64_t regs_ok = 0;
        void* stub = host::app::game_events_range_e_layout_entry();
        asm volatile("push %%rbx\n\t"
                     "push %%rbp\n\t"
                     "push %%rdi\n\t"
                     "push %%rsi\n\t"
                     "push %%r12\n\t"
                     "push %%r13\n\t"
                     "push %%r14\n\t"
                     "push %%r15\n\t"
                     "mov $0x1111222233334444, %%r12\n\t"
                     "mov $0x5555666677778888, %%r13\n\t"
                     "mov $0x9999aaaabbbbcccc, %%r14\n\t"
                     "mov $0xddddeeeeffff0001, %%r15\n\t"
                     "call 1f\n\t"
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
                     "sub $0x108, %%rsp\n\t"
                     "jmp *%%rax\n\t"
                     "2:\n\t"
                     "xor %%rax, %%rax\n\t"
                     "mov $0x1111222233334444, %%rcx\n\t"
                     "cmp %%rcx, %%r12\n\t"
                     "jne 3f\n\t"
                     "mov $0x5555666677778888, %%rcx\n\t"
                     "cmp %%rcx, %%r13\n\t"
                     "jne 3f\n\t"
                     "mov $0x9999aaaabbbbcccc, %%rcx\n\t"
                     "cmp %%rcx, %%r14\n\t"
                     "jne 3f\n\t"
                     "mov $0xddddeeeeffff0001, %%rcx\n\t"
                     "cmp %%rcx, %%r15\n\t"
                     "jne 3f\n\t"
                     "mov $1, %%rax\n\t"
                     "3:\n\t"
                     "pop %%r15\n\t"
                     "pop %%r14\n\t"
                     "pop %%r13\n\t"
                     "pop %%r12\n\t"
                     "pop %%rsi\n\t"
                     "pop %%rdi\n\t"
                     "pop %%rbp\n\t"
                     "pop %%rbx\n\t"
                     : "=a"(regs_ok)
                     : "a"(stub)
                     : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        host::app::game_events_clear_sink();

        const bool obs_ok = obs.calls == 1 && obs.suffix_va == fake_p2 && obs.ring_count == 0;
        // Also verify full 6-qword pool_rings extraction (Pool 2 [0..2] + Pool 3 [3..5]) and malformed-stride reject.
        uint64_t full_rings[6] = {
            0x87900000ull, 0x87b80000ull, 0x87e00000ull, // Pool 2: 3 slots x 2.5 MiB
            0x88080010ull, 0x88a80010ull, 0x89480010ull, // Pool 3: 3 slots x 10 MiB
        };
        obs = {};
        host::app::game_events_bind_range_e_layout_for_test(&fake_base, full_rings, /*has_full_rings=*/true);
        host::app::game_events_set_sink(sink);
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
                     "sub $0x108, %%rsp\n\t"
                     "jmp *%%rax\n\t"
                     "2:\n\t"
                     :
                     : "a"(stub)
                     : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        const bool rings_ok = obs.calls == 1 && obs.ring_count == 2 && obs.rings[0].base == 0x87900000ull &&
                              obs.rings[0].stride == 0x280000ull && obs.rings[0].count == 3 &&
                              obs.rings[1].base == 0x88080010ull && obs.rings[1].stride == 0xa00000ull &&
                              obs.rings[1].count == 3;
        // Non-uniform Pool 3 stride must be rejected while uniform Pool 2 ring still passes.
        full_rings[5] += 0x1000ull;
        obs = {};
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
                     "sub $0x108, %%rsp\n\t"
                     "jmp *%%rax\n\t"
                     "2:\n\t"
                     :
                     : "a"(stub)
                     : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
        host::app::game_events_clear_sink();
        const bool bad_ring_rejected = obs.calls == 1 && obs.ring_count == 1 && obs.rings[0].base == 0x87900000ull;

        char d[200];
        std::snprintf(d, sizeof d, "toml=%d regs=%llu obs=%d rings=%d bad_rej=%d (0x%llx rings=%zu)", int(toml_ok),
                      static_cast<unsigned long long>(regs_ok), int(obs_ok), int(rings_ok), int(bad_ring_rejected),
                      static_cast<unsigned long long>(obs.suffix_va), obs.ring_count);
        report("range_e_layout_patch_and_epilogue_stub_roundtrip",
               toml_ok && regs_ok == 1 && obs_ok && rings_ok && bad_ring_rejected, d);
    }

    // 12. Streaming arena virtual/physical subpage split patches (memory.subpage_virtual_{alloc,find,free}):
    // verify TOML parsing, alloc op selection (is_phys=0 -> op 1, is_phys=1 -> op 0), virtual freelist walk
    // (skips gpu_mapped bit63==1, unlinks both head and non-head CPU-only pages cleanly, returns not_found when
    // only gpu_mapped pages exist), and free op selection (bit63==0 -> op 4, bit63==1 -> op 3).
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok =
            read_patch_ok("memory.subpage_virtual_alloc.toml") && read_patch_ok("memory.subpage_virtual_find.toml") &&
            read_patch_ok("memory.subpage_virtual_free.toml") && read_patch_ok("memory.cpu_readback_pool0.toml") &&
            read_patch_ok("graphics.texture-map-write-range.toml") &&
            read_patch_ok("graphics.postfx-exposure-readback-pool0.toml") &&
            read_patch_ok("graphics.vfx-color-readback-pool0.toml") &&
            read_patch_ok("graphics.trailmap-readback-pool0.toml") &&
            read_patch_ok("graphics.water-scalar-readback-pool0.toml") &&
            read_patch_ok("graphics.water-sim-readback-pool0.toml") &&
            read_patch_ok("graphics.water-riverflow-readback-pool0.toml") &&
            read_patch_ok("graphics.rain-collision-height-ctor.toml") &&
            read_patch_ok("graphics.rain-collision-height-prepare.toml") &&
            read_patch_ok("graphics.rain-collision-height-read.toml") &&
            read_patch_ok("graphics.vehicle-2lyr-is-free-node-sentinel.toml") &&
            read_patch_ok("graphics.vehicle-2lyr-slot-ensure-lock.toml");

        // Synthetic page table + bucket heads block (mimicking 0x1471bfb08 + 0x74 + bucket*4).
        alignas(16) uint8_t pt_globals[0x100] = {};
        uint64_t pt_entries[16] = {};
        auto* pt_ptr_slot = reinterpret_cast<uint64_t*>(pt_globals);
        *pt_ptr_slot = reinterpret_cast<uint64_t>(pt_entries);
        auto* heads = reinterpret_cast<uint32_t*>(pt_globals + 0x74);
        for (int i = 0; i < 16; ++i)
            heads[i] = 0x1fffffu;

        auto make_entry = [](bool gpu_mapped, uint32_t next_idx) -> uint64_t {
            return (gpu_mapped ? (1ull << 63) : 0ull) | (uint64_t(next_idx & 0x1fffffu) << 41) | 0xc0000ull;
        };

        // Test alloc_enter + alloc_op round-trip for is_phys=0 (virtual -> op=1) and is_phys=1 (physical -> op=0).
        auto test_alloc = [&](uint8_t is_phys, uint32_t& out_op, uint64_t& out_rdi) {
            void* enter_stub = host::app::game_events_subpage_virtual_alloc_enter_entry();
            void* op_stub = host::app::game_events_subpage_virtual_alloc_op_entry();
            uint64_t op_val = 99, rdi_val = 0;
            const uint64_t phys_arg = is_phys;
            asm volatile("mov %2, %%r10\n\t"
                         "mov %3, %%r11\n\t"
                         "mov %4, %%r8\n\t"
                         "push %%rbx\n\t"
                         "push %%r14\n\t"
                         "lea 1f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_alloc_enter_resume(%%rip)\n\t"
                         "lea 2f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_alloc_op_resume(%%rip)\n\t"
                         "sub $0x28, %%rsp\n\t"
                         "mov $0x1234, %%rcx\n\t"
                         "mov $0x2000, %%dx\n\t"
                         "jmp *%%r10\n\t"
                         "1:\n\t"
                         "mov $7, %%ebx\n\t"
                         "jmp *%%r11\n\t"
                         "2:\n\t"
                         "mov %%rdx, %%rax\n\t"
                         "mov %%rdi, %%rdx\n\t"
                         "add $0x28, %%rsp\n\t"
                         "pop %%r14\n\t"
                         "pop %%rbx\n\t"
                         : "=&a"(op_val), "=&d"(rdi_val)
                         : "r"(enter_stub), "r"(op_stub), "r"(phys_arg)
                         : "rcx", "rsi", "rdi", "r8", "r9", "r10", "r11", "memory", "cc");
            out_op = static_cast<uint32_t>(op_val);
            out_rdi = rdi_val;
        };
        uint32_t op_virt = 99, op_phys = 99;
        uint64_t rdi_virt = 0, rdi_phys = 0;
        test_alloc(0, op_virt, rdi_virt);
        test_alloc(1, op_phys, rdi_phys);
        const bool alloc_ok = (op_virt == 1 && rdi_virt == 0x70000 && op_phys == 0 && rdi_phys == 0x70000);

        // Test virtual freelist search stub:
        // Case A: bucket 2 has [page 1 (gpu=1) -> page 3 (gpu=0) -> page 5 (gpu=1)] => finds non-head page 3 and
        // unlinks it so page 1's next becomes page 5.
        // Case B: bucket 2 has [page 4 (gpu=0) -> page 6 (gpu=1)] => finds head page 4; eax, ecx, r8 survive.
        // Case C: bucket 2 has [page 1 (gpu=1) -> sentinel] (buckets 3..15 empty) => returns not_found.
        // Case D: bucket 2 has only GPU pages [page 1 (gpu=1) -> page 2 (gpu=1)], bucket 3 has CPU page 7 (gpu=0) =>
        // advances r8 to bucket 3 and finds head page 7 with eax == 0xffffffff, ecx == 2, r8 == 3.
        struct FindOut {
            uint64_t kind = 0;
            uint64_t page = 0;
            uint64_t out_eax = 0;
            uint64_t out_ecx = 0;
            uint64_t out_r8 = 0;
        };
        auto run_find = [&](uint32_t bucket) -> FindOut {
            host_mem_subpage_find_pt_addr = reinterpret_cast<uint64_t>(pt_globals);
            void* find_stub = host::app::game_events_subpage_virtual_find_entry();
            FindOut out{};
            const uint64_t args[3] = {
                reinterpret_cast<uint64_t>(find_stub),
                reinterpret_cast<uint64_t>(pt_entries),
                static_cast<uint64_t>(bucket),
            };
            void* out_p = &out;
            const void* args_p = args;
            asm volatile("push %%rbx\n\t"
                         "push %%r12\n\t"
                         "mov %%rdi, %%r12\n\t"
                         "mov %%rsi, %%r10\n\t"
                         "mov 0(%%r10), %%r11\n\t"
                         "mov 8(%%r10), %%r9\n\t"
                         "mov 16(%%r10), %%rcx\n\t"
                         "lea 1f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_find_head(%%rip)\n\t"
                         "lea 2f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_find_unlinked(%%rip)\n\t"
                         "lea 3f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_find_not_found(%%rip)\n\t"
                         "mov $0xffffffff, %%eax\n\t"
                         "mov %%ecx, %%r8d\n\t"
                         "jmp *%%r11\n\t"
                         "1:\n\t"
                         "movq $1, 0(%%r12)\n\t"
                         "mov %%rdi, 8(%%r12)\n\t"
                         "mov %%rax, 16(%%r12)\n\t"
                         "mov %%rcx, 24(%%r12)\n\t"
                         "mov %%r8, 32(%%r12)\n\t"
                         "jmp 4f\n\t"
                         "2:\n\t"
                         "movq $2, 0(%%r12)\n\t"
                         "mov %%rbx, 8(%%r12)\n\t"
                         "jmp 4f\n\t"
                         "3:\n\t"
                         "movq $3, 0(%%r12)\n\t"
                         "mov %%rax, 8(%%r12)\n\t"
                         "4:\n\t"
                         "pop %%r12\n\t"
                         "pop %%rbx\n\t"
                         : "+D"(out_p), "+S"(args_p)
                         :
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            return out;
        };

        heads[2] = 1;
        pt_entries[1] = make_entry(true, 3);
        pt_entries[3] = make_entry(false, 5);
        pt_entries[5] = make_entry(true, 0x1fffffu);
        const FindOut res_a = run_find(2);
        const uint32_t page1_next_after_a = static_cast<uint32_t>((pt_entries[1] >> 41) & 0x1fffffu);

        heads[2] = 4;
        pt_entries[4] = make_entry(false, 6);
        pt_entries[6] = make_entry(true, 0x1fffffu);
        const FindOut res_b = run_find(2);

        heads[2] = 1;
        pt_entries[1] = make_entry(true, 0x1fffffu);
        const FindOut res_c = run_find(2);

        heads[2] = 1;
        heads[3] = 7;
        pt_entries[1] = make_entry(true, 2);
        pt_entries[2] = make_entry(true, 0x1fffffu);
        pt_entries[7] = make_entry(false, 0x1fffffu);
        const FindOut res_d = run_find(2);
        heads[3] = 0x1fffffu;

        const bool find_ok = (res_a.kind == 2 && res_a.page == 3 && page1_next_after_a == 5) &&
                             (res_b.kind == 1 && res_b.page == 4 && res_b.out_eax == 0xffffffffu &&
                              res_b.out_ecx == 2 && res_b.out_r8 == 2) &&
                             (res_c.kind == 3 && res_c.page == 0xffffffffu) &&
                             (res_d.kind == 1 && res_d.page == 7 && res_d.out_eax == 0xffffffffu &&
                              res_d.out_ecx == 2 && res_d.out_r8 == 3);

        // Test free_op stub: page 3 (gpu=0) -> op=4; page 5 (gpu=1) -> op=3; also verify rcx, r9, and restored flags
        // survive the GUEST_HOOK_ENTER_VOLATILE / LEAVE_VOLATILE call into pool_free.
        struct FreeOut {
            uint64_t op = 99;
            uint64_t va = 0;
            uint64_t out_rcx = 0;
            uint64_t out_r9 = 0;
            uint64_t out_flags = 0;
        };
        uint64_t pool_free_sink_calls = 0;
        host::app::GameEventSink pf_sink{};
        pf_sink.ctx = &pool_free_sink_calls;
        pf_sink.pool_free = [](void* ctx, uint64_t, uint64_t) noexcept {
            ++(*static_cast<uint64_t*>(ctx));
            // Deliberately clobber flags (set CF=1, ZF=1) inside the C++ callback so only popfq restores them.
            asm volatile("stc\n\t"
                         "xor %%eax, %%eax\n\t"
                         :
                         :
                         : "eax", "cc");
        };
        host::app::game_events_set_sink(pf_sink);
        auto run_free_op = [&](uint64_t subpage_idx) -> FreeOut {
            host_mem_subpage_free_pt_addr = reinterpret_cast<uint64_t>(pt_globals);
            void* free_stub = host::app::game_events_subpage_virtual_free_op_entry();
            FreeOut out{};
            const uint64_t cpu_base = 0x10400000000ull;
            const uint64_t off_in_arena = subpage_idx << 12;
            const uint64_t args[4] = {
                reinterpret_cast<uint64_t>(free_stub),
                subpage_idx,
                cpu_base,
                off_in_arena,
            };
            void* out_p = &out;
            const void* args_p = args;
            asm volatile("push %%rbx\n\t"
                         "push %%r12\n\t"
                         "push %%r14\n\t"
                         "push %%r15\n\t"
                         "mov %%rdi, %%r12\n\t"
                         "mov %%rsi, %%r11\n\t"
                         "mov 0(%%r11), %%r10\n\t"
                         "mov 8(%%r11), %%r14\n\t"
                         "mov 16(%%r11), %%r15\n\t"
                         "mov 24(%%r11), %%rdi\n\t"
                         "lea 1f(%%rip), %%rax\n\t"
                         "mov %%rax, host_mem_subpage_free_op_resume(%%rip)\n\t"
                         "mov $0x9999, %%rbx\n\t"
                         "jmp *%%r10\n\t"
                         "1:\n\t"
                         "pushfq\n\t"
                         "popq 32(%%r12)\n\t"
                         "mov %%rdx, 0(%%r12)\n\t"
                         "mov %%r8, 8(%%r12)\n\t"
                         "mov %%rcx, 16(%%r12)\n\t"
                         "mov %%r9, 24(%%r12)\n\t"
                         "pop %%r15\n\t"
                         "pop %%r14\n\t"
                         "pop %%r12\n\t"
                         "pop %%rbx\n\t"
                         : "+D"(out_p), "+S"(args_p)
                         :
                         : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "memory", "cc");
            return out;
        };
        // Expected arithmetic flags after `add $0x10400000000, $0x30000` (CF=0, PF=1, AF=0, ZF=0, SF=0, OF=0 -> 0x4).
        constexpr uint64_t kArithMask = 0x8d5ull;
        constexpr uint64_t kExpectFlags = 0x004ull; // PF=1 (low byte 0x00 has even parity), CF=ZF=SF=OF=AF=0
        host::app::game_events_reset_stats();
        const FreeOut fo_virt = run_free_op(3ull * 16 + 5); // page 3 (gpu=0), subpage 5
        const FreeOut fo_phys = run_free_op(5ull * 16 + 2); // page 5 (gpu=1), subpage 2
        host::app::game_events_clear_sink();
        // Each emptied page is also published as returned to the page pool (stream.pool_free_provenance's observer).
        const auto pool_free = host::app::game_events_stats();
        const bool free_ok =
            (fo_virt.op == 4 && fo_virt.va == 0x10400030000ull && fo_virt.out_rcx == 0x9999ull &&
             fo_virt.out_r9 == 0x10000ull && (fo_virt.out_flags & kArithMask) == kExpectFlags && fo_phys.op == 3 &&
             fo_phys.va == 0x10400050000ull && fo_phys.out_rcx == 0x9999ull && fo_phys.out_r9 == 0x10000ull &&
             (fo_phys.out_flags & kArithMask) == kExpectFlags && pool_free_sink_calls == 2 &&
             pool_free.pool_free_calls == 2 && pool_free.pool_free_bytes == 0x20000ull);

        char d[240];
        std::snprintf(d, sizeof d,
                      "toml=%d alloc=%d(v=%u p=%u) find=%d(a=%llu/%llu/%u b=%llu/%llu c=%llu d=%llu/%llu/r8=%llu) "
                      "free=%d(v=%llu p=%llu flags=0x%llx)",
                      int(toml_ok), int(alloc_ok), op_virt, op_phys, int(find_ok),
                      static_cast<unsigned long long>(res_a.kind), static_cast<unsigned long long>(res_a.page),
                      page1_next_after_a, static_cast<unsigned long long>(res_b.kind),
                      static_cast<unsigned long long>(res_b.page), static_cast<unsigned long long>(res_c.kind),
                      static_cast<unsigned long long>(res_d.kind), static_cast<unsigned long long>(res_d.page),
                      static_cast<unsigned long long>(res_d.out_r8), int(free_ok),
                      static_cast<unsigned long long>(fo_virt.op), static_cast<unsigned long long>(fo_phys.op),
                      static_cast<unsigned long long>(fo_virt.out_flags & kArithMask));
        report("subpage_virtual_op1_patches_and_stubs", toml_ok && alloc_ok && find_ok && free_ok, d);
    }

    // 13. Consolidated memory.sub390_commit C++ prologue wrapper (0x144f3f640):
    //     clean fast path, dirty primary elements + try-only failure, all 4 aux pools (Pool 3, Pool 6 IB/VB/both/skip,
    //     Pool 10 partial dirty bitmask + failure, Pool 18 dirty/clean), >32 element heap fallback, single batched
    //     commit call (no double-commit on 0x144f3fad0 + standalone boot).
    {
        auto read_patch_ok = [&](const char* rel_path) -> bool {
            return vkx_test::rule_known(rel_path);
        };
        const bool toml_ok = read_patch_ok("memory.sub390_commit.toml") &&
                             read_patch_ok("memory.sub390_boot_publish.toml") &&
                             read_patch_ok("memory.sub390_skip_full_clwb.toml");

        // Shared synthetic pool tables matching title.exe struct layouts.
        constexpr uint64_t kPoolBaseStep = 0x100000ull;
        constexpr uint64_t kPrimaryBase0 = 0x89000000ull;
        static constexpr uint32_t kPoolElemSizes[24] = {
            0x8,  0x8,   0x8, 0x8,  0x8,   0x60, 0x8,   0x40, 0x14, 0x20,  0x100, 0x8,
            0x18, 0x304, 0xc, 0x14, 0x390, 0xac, 0x1a0, 0x1c, 0x4c, 0x62c, 0x8,   0xc,
        };
        alignas(16) uint8_t primary_pool_objs[24][0x30]{};
        alignas(16) uint8_t registry[0x100]{};
        const uint32_t reg_cnt = 24u;
        std::memcpy(registry + 0x04, &reg_cnt, sizeof reg_cnt);
        for (uint32_t p = 0; p < 24u; ++p) {
            const uint64_t pbase = kPrimaryBase0 + uint64_t(p) * kPoolBaseStep;
            std::memcpy(primary_pool_objs[p] + 0x10, &pbase, sizeof pbase);
            std::memcpy(primary_pool_objs[p] + 0x20, &kPoolElemSizes[p], sizeof(uint32_t));
            const uint8_t* ptr = primary_pool_objs[p];
            std::memcpy(registry + 0x08 + size_t(p) * 8u, &ptr, sizeof ptr);
        }

        // Pool 3 aux buffer (*0x148fca1f8): +0x10 = base, +0x28 = stride (0x100)
        constexpr uint64_t kP3AuxBase = 0x8b000000ull;
        constexpr uint64_t kP3AuxStride = 0x100ull;
        alignas(16) uint8_t p3_pool_obj[0x30]{};
        std::memcpy(p3_pool_obj + 0x10, &kP3AuxBase, sizeof kP3AuxBase);
        std::memcpy(p3_pool_obj + 0x28, &kP3AuxStride, sizeof kP3AuxStride);
        const uint8_t* p3_pool_global = p3_pool_obj;

        // Pool 6 mesh arena bases (*0x148f05d90 VB, *0x148f05da8 IB)
        const uint64_t vb_base_global = 0x8b200000ull;
        const uint64_t ib_base_global = 0x8b400000ull;

        // Pool 10 transient SRV aux buffer (*0x148f05d20): +0x10 = base, +0x28 = stride (0x12c)
        constexpr uint64_t kP10AuxBase = 0x8b600000ull;
        constexpr uint64_t kP10AuxStride = 0x12cull;
        alignas(16) uint8_t p10_pool_obj[0x30]{};
        std::memcpy(p10_pool_obj + 0x10, &kP10AuxBase, sizeof kP10AuxBase);
        std::memcpy(p10_pool_obj + 0x28, &kP10AuxStride, sizeof kP10AuxStride);
        const uint8_t* p10_pool_global = p10_pool_obj;

        // Pool 18 blob500 aux buffer (*0x148fc3100): +0x10 = base, +0x28 = stride (0x500)
        constexpr uint64_t kP18AuxBase = 0x8b800000ull;
        constexpr uint64_t kP18AuxStride = 0x500ull;
        alignas(16) uint8_t p18_pool_obj[0x30]{};
        std::memcpy(p18_pool_obj + 0x10, &kP18AuxBase, sizeof kP18AuxBase);
        std::memcpy(p18_pool_obj + 0x28, &kP18AuxStride, sizeof kP18AuxStride);
        const uint8_t* p18_pool_global = p18_pool_obj;

        struct BatchSink {
            uint64_t calls = 0;
            uint64_t last_pc = 0;
            std::vector<host::gfx::memory::FrameArenaSpan> spans;
            void clear() {
                calls = 0;
                last_pc = 0;
                spans.clear();
            }
            bool has(uint64_t va, uint64_t bytes) const {
                for (const auto& sp : spans)
                    if (sp.va == va && sp.bytes == bytes)
                        return true;
                return false;
            }
        } bsink;

        // Synthetic stock `gfxSub390_CommitIndexRecord` body invoked via `host_orig_sub390_commit` trampoline.
        struct FakeBodyCtx {
            uint64_t calls = 0;
            uint32_t ret_slot = 0;
            std::function<void(uint8_t*)> mutate;
        };
        static FakeBodyCtx* s_body_ctx = nullptr;
        static auto fake_stock_commit = +[](uint8_t* owner) __attribute__((ms_abi)) -> uint32_t {
            ++s_body_ctx->calls;
            if (s_body_ctx->mutate)
                s_body_ctx->mutate(owner);
            const uint64_t new_state = s_body_ctx->ret_slot & 0x3fffffu;
            std::memcpy(owner + 0x10, &new_state, sizeof new_state);
            return s_body_ctx->ret_slot & 0x3fffffu;
        };
        static uint64_t s_fake_stock_fn = reinterpret_cast<uint64_t>(fake_stock_commit);
        static uint32_t s_tramp_saw_neg = 0;
        static void* commit_resume_fn = nullptr;
        __asm__(".text\n"
                "lea 1f(%%rip), %0\n"
                "jmp 2f\n"
                ".p2align 4\n"
                "1:\n"
                "  movl $0, %1\n"
                "  jns 3f\n"
                "  movl $1, %1\n"
                "3:\n"
                "  call *%2\n"
                "  add $0x28, %%rsp\n"
                "  pop %%rbx\n"
                "  pop %%rdi\n"
                "  pop %%rsi\n"
                "  pop %%r14\n"
                "  ret\n"
                "2:\n"
                : "=r"(commit_resume_fn)
                : "m"(s_tramp_saw_neg), "m"(s_fake_stock_fn)
                : "memory");

        host::app::game_events_bind_sub390_commit_for_test(reinterpret_cast<uint64_t>(commit_resume_fn), 0x144f3f640ull,
                                                           registry, &p3_pool_global, &vb_base_global, &ib_base_global,
                                                           &p10_pool_global, &p18_pool_global);

        host::app::GameEventSink sink{};
        sink.ctx = &bsink;
        sink.commit_frame_arena_spans = [](void* c, const host::gfx::memory::FrameArenaSpan* spans, size_t count,
                                           uint64_t pc) noexcept {
            auto* b = static_cast<BatchSink*>(c);
            ++b->calls;
            b->last_pc = pc;
            b->spans.insert(b->spans.end(), spans, spans + count);
        };
        host::app::game_events_set_sink(sink);

        using CommitFn = uint32_t(__attribute__((ms_abi))*)(uint8_t*);
        auto sub390_commit = reinterpret_cast<CommitFn>(host::app::game_events_sub390_commit_entry());

        auto set_u32 = [](uint8_t* p, size_t off, uint32_t v) { std::memcpy(p + off, &v, 4); };
        auto set_i32 = [](uint8_t* p, size_t off, int32_t v) { std::memcpy(p + off, &v, 4); };
        auto set_u64 = [](uint8_t* p, size_t off, uint64_t v) { std::memcpy(p + off, &v, 8); };

        // 13a. Clean fast path: null owner and state >= 0 return immediately with 0 stock calls and 0 commits.
        FakeBodyCtx body{};
        s_body_ctx = &body;
        alignas(16) uint8_t owner[0x20]{};
        set_u64(owner, 0x10, 0x00400000ull | 0x12345u); // bit 63 clear, bit 22 set -> must mask & 0x3fffff
        bsink.clear();
        const uint32_t null_ret = sub390_commit(nullptr);
        const uint32_t clean_ret = sub390_commit(owner);
        const bool clean_ok = (null_ret == 0u) && (clean_ret == 0x12345u) && (body.calls == 0) && (bsink.calls == 0);

        // 13b. Dirty primary elements (Pools 0, 5, 21) + try-only failure (slot=-1, flags&2!=0) + clean sibling.
        alignas(16) uint8_t e_p0[0x40]{}, e_p5_fail[0x40]{}, e_p21[0x40]{}, e_clean[0x40]{};
        set_u32(e_p0, 0x10, 0u);
        set_i32(e_p0, 0x14, -1);
        e_p0[0x18] = 2u; // dirty
        set_u32(e_p5_fail, 0x10, 5u);
        set_i32(e_p5_fail, 0x14, 12);
        e_p5_fail[0x18] = 3u; // try_only + dirty -> will fail!
        set_u32(e_p21, 0x10, 21u);
        set_i32(e_p21, 0x14, -1);
        e_p21[0x18] = 2u; // dirty
        set_u32(e_clean, 0x10, 7u);
        set_i32(e_clean, 0x14, 4);
        e_clean[0x18] = 0u; // NOT dirty
        uint8_t* list_13b[4] = {e_p0, e_p5_fail, e_p21, e_clean};
        set_u32(owner, 0x04, 4u);
        set_u64(owner, 0x08, reinterpret_cast<uint64_t>(list_13b));
        set_u64(owner, 0x10, (1ull << 63) | 9u);
        body = {};
        body.ret_slot = 0x55u;
        body.mutate = [&](uint8_t*) {
            set_i32(e_p0, 0x14, 7);
            e_p0[0x18] &= ~2u;
            // Try-only failure: stock sets slot = -1 and leaves dirty bit 1 SET.
            set_i32(e_p5_fail, 0x14, -1);
            set_i32(e_p21, 0x14, 2);
            e_p21[0x18] &= ~2u;
        };
        bsink.clear();
        const uint32_t ret_13b = sub390_commit(owner);
        const bool primary_ok =
            (ret_13b == 0x55u) && (s_tramp_saw_neg == 1u) && (bsink.calls == 1) && (bsink.last_pc == 0x144f3f640ull) &&
            (bsink.spans.size() == 2) &&
            bsink.has(kPrimaryBase0 + 0 * kPoolBaseStep + 7ull * kPoolElemSizes[0], kPoolElemSizes[0]) &&
            bsink.has(kPrimaryBase0 + 21 * kPoolBaseStep + 2ull * kPoolElemSizes[21], kPoolElemSizes[21]);

        // 13c. All 4 auxiliary pools in one batched CommitIndexRecord call:
        //   - Pool 3: (a) active publish_state=1 & source!=null -> slot 5 (raw 5<<4); (b) exhausted -> raw -1;
        //             (c) publish_state=0 -> skipped.
        //   - Pool 6: (a) IB only; (b) VB only; (c) both IB+VB; (d) both skipped (-1/-1).
        //   - Pool 10: 6 staging records (bits 0, 2, 5 dirty; bit 2 fails -> srv_idx=-1; bits 0 & 5 -> slots 4*3 &
        //   9*3).
        //   - Pool 18: (a) dirty blob (bit 1 set -> cleared, blob_slot=3 -> 0x500 B); (b) clean blob (skips aux).
        alignas(16) uint8_t e_p3_ok[0x40]{}, e_p3_fail[0x40]{}, e_p3_clean[0x40]{};
        set_u32(e_p3_ok, 0x10, 3u);
        e_p3_ok[0x18] = 2u;
        e_p3_ok[0x28] = 1u;
        set_u64(e_p3_ok, 0x30, 0xdeadbeefull);
        set_u32(e_p3_fail, 0x10, 3u);
        e_p3_fail[0x18] = 2u;
        e_p3_fail[0x28] = 1u;
        set_u64(e_p3_fail, 0x30, 0xdeadbeefull);
        set_u32(e_p3_clean, 0x10, 3u);
        e_p3_clean[0x18] = 2u;
        e_p3_clean[0x28] = 0u;
        set_u64(e_p3_clean, 0x30, 0xdeadbeefull);
        set_i32(e_p3_clean, 0x20, 10 << 4); // stale slot must NOT be re-committed since publish_state==0

        alignas(16) uint8_t e_p6_ib[0x80]{}, e_p6_vb[0x80]{}, e_p6_both[0x80]{}, e_p6_skip[0x80]{};
        for (uint8_t* p : {e_p6_ib, e_p6_vb, e_p6_both, e_p6_skip}) {
            set_u32(p, 0x10, 6u);
            p[0x18] = 2u;
        }
        set_u32(e_p6_ib, 0x3c, 12u);  // index_count = 12 -> 24 B
        set_u32(e_p6_vb, 0x2c, 5u);   // vertex_count = 5 -> 5*0x1c = 140 B
        set_u32(e_p6_both, 0x3c, 8u); // 16 B
        set_u32(e_p6_both, 0x2c, 3u); // 84 B
        set_u32(e_p6_skip, 0x3c, 10u);
        set_u32(e_p6_skip, 0x2c, 10u);

        std::vector<uint8_t> p10_staging(6 * 0x1f8u, 0);
        p10_staging[0 * 0x1f8u + 0x1f0u] = 1u; // dirty -> succeeds (slot 4 -> srv_idx = 12)
        p10_staging[2 * 0x1f8u + 0x1f0u] = 1u; // dirty -> fails (srv_idx = -1)
        p10_staging[5 * 0x1f8u + 0x1f0u] = 1u; // dirty -> succeeds (slot 9 -> srv_idx = 27)
        alignas(16) uint8_t e_p10[0x140]{};
        set_u32(e_p10, 0x10, 10u);
        e_p10[0x18] = 2u;
        set_u32(e_p10, 0x124, 6u);
        set_u64(e_p10, 0x128, reinterpret_cast<uint64_t>(p10_staging.data()));
        set_i32(e_p10, 0x20 + 1 * 4, 30); // clean record 1 has existing srv_idx: must NOT commit!

        alignas(16) uint8_t e_p18_dirty[0x240]{}, e_p18_clean[0x240]{};
        set_u32(e_p18_dirty, 0x10, 18u);
        e_p18_dirty[0x18] = 2u;
        e_p18_dirty[0x22c] = 2u; // blob dirty
        set_u32(e_p18_clean, 0x10, 18u);
        e_p18_clean[0x18] = 2u;
        e_p18_clean[0x22c] = 0u; // blob clean
        set_i32(e_p18_clean, 0xc0, 6);

        uint8_t* list_13c[10] = {e_p3_ok,   e_p3_fail, e_p3_clean, e_p6_ib,     e_p6_vb,
                                 e_p6_both, e_p6_skip, e_p10,      e_p18_dirty, e_p18_clean};
        set_u32(owner, 0x04, 10u);
        set_u64(owner, 0x08, reinterpret_cast<uint64_t>(list_13c));
        set_u64(owner, 0x10, (1ull << 63) | 1u);
        body = {};
        body.ret_slot = 0x77u;
        body.mutate = [&](uint8_t*) {
            // Primary commits for all 10 elements (slots 0..9 in their respective pools).
            for (int i = 0; i < 10; ++i) {
                set_i32(list_13c[i], 0x14, i);
                list_13c[i][0x18] &= ~2u;
            }
            // Pool 3 aux results
            set_i32(e_p3_ok, 0x20, 5 << 4);
            e_p3_ok[0x28] = 0u;
            set_i32(e_p3_fail, 0x20, -1);
            e_p3_fail[0x28] = 0u;
            // Pool 6 aux results
            set_i32(e_p6_ib, 0x24, 100);
            set_i32(e_p6_ib, 0x20, -1);
            set_i32(e_p6_vb, 0x24, -1);
            set_i32(e_p6_vb, 0x20, 40);
            set_i32(e_p6_both, 0x24, 200);
            set_i32(e_p6_both, 0x20, 50);
            set_i32(e_p6_skip, 0x24, -1);
            set_i32(e_p6_skip, 0x20, -1);
            // Pool 10 aux results
            set_i32(e_p10, 0x20 + 0 * 4, 4 * 3);
            set_i32(e_p10, 0x20 + 2 * 4, -1);
            set_i32(e_p10, 0x20 + 5 * 4, 9 * 3);
            p10_staging[0 * 0x1f8u + 0x1f0u] &= ~1u;
            p10_staging[2 * 0x1f8u + 0x1f0u] &= ~1u;
            p10_staging[5 * 0x1f8u + 0x1f0u] &= ~1u;
            // Pool 18 aux results
            set_i32(e_p18_dirty, 0xc0, 3);
            e_p18_dirty[0x22c] &= ~2u;
        };
        bsink.clear();
        (void)sub390_commit(owner);
        // Expected spans: 10 primary + 1 Pool 3 + 4 Pool 6 (IB + VB + both.IB + both.VB) + 2 Pool 10 + 1 Pool 18 = 18!
        const bool aux_ok = (bsink.calls == 1) && (bsink.spans.size() == 18) &&
                            bsink.has(kP3AuxBase + 5ull * kP3AuxStride, 0x100ull) &&
                            !bsink.has(kP3AuxBase + 10ull * kP3AuxStride, 0x100ull) &&
                            bsink.has(ib_base_global + 100ull * 2ull, 12ull * 2ull) &&
                            bsink.has(vb_base_global + 40ull * 0x1cull, 5ull * 0x1cull) &&
                            bsink.has(ib_base_global + 200ull * 2ull, 8ull * 2ull) &&
                            bsink.has(vb_base_global + 50ull * 0x1cull, 3ull * 0x1cull) &&
                            bsink.has(kP10AuxBase + 4ull * kP10AuxStride, 0x12cull) &&
                            bsink.has(kP10AuxBase + 9ull * kP10AuxStride, 0x12cull) &&
                            !bsink.has(kP10AuxBase + 10ull * kP10AuxStride, 0x12cull) &&
                            bsink.has(kP18AuxBase + 3ull * kP18AuxStride, 0x500ull) &&
                            !bsink.has(kP18AuxBase + 6ull * kP18AuxStride, 0x500ull);

        // 13d. Heap fallback (> 32 dirty elements, e.g. 40) commits all 40 in ONE batched call.
        std::vector<std::array<uint8_t, 0x40>> many_elems(40);
        std::vector<uint8_t*> many_ptrs(40);
        for (uint32_t i = 0; i < 40u; ++i) {
            many_elems[i].fill(0);
            set_u32(many_elems[i].data(), 0x10, 0u);
            many_elems[i][0x18] = 2u;
            many_ptrs[i] = many_elems[i].data();
        }
        set_u32(owner, 0x04, 40u);
        set_u64(owner, 0x08, reinterpret_cast<uint64_t>(many_ptrs.data()));
        set_u64(owner, 0x10, (1ull << 63) | 2u);
        body = {};
        body.ret_slot = 0x11u;
        body.mutate = [&](uint8_t*) {
            for (uint32_t i = 0; i < 40u; ++i) {
                set_i32(many_elems[i].data(), 0x14, static_cast<int32_t>(i));
                many_elems[i][0x18] &= ~2u;
            }
        };
        bsink.clear();
        (void)sub390_commit(owner);
        const bool overflow_ok = (bsink.calls == 1) && (bsink.spans.size() == 40) &&
                                 bsink.has(kPrimaryBase0 + 0ull * kPoolElemSizes[0], kPoolElemSizes[0]) &&
                                 bsink.has(kPrimaryBase0 + 39ull * kPoolElemSizes[0], kPoolElemSizes[0]);

        s_body_ctx = nullptr;
        host::app::game_events_clear_sink();

        char d[200];
        std::snprintf(d, sizeof d, "toml=%d clean=%d primary=%d aux=%d overflow=%d", int(toml_ok), int(clean_ok),
                      int(primary_ok), int(aux_ok), int(overflow_ok));
        report("sub390_commit_batched_wrapper", toml_ok && clean_ok && primary_ok && aux_ok && overflow_ok, d);
    }

    // ---- 12. vehicle_2lyr_slot_ensure_wrapper: acquires lock before replaying 15-byte prologue and unlocks on return
    {
        struct LockState {
            int depth = 0;
            int locks = 0;
            int unlocks = 0;
            int depth_in_body = -1;
            uint64_t seen_rcx = 0;
            uint32_t seen_edx = 0;
            uint32_t seen_ebp = 0;
            uint64_t seen_rdi = 0;
        };
        static LockState s_lock_state;
        s_lock_state = {};
        v2l_test_state_ptr = &s_lock_state;

        auto fake_lock = [](void* obj) __attribute__((ms_abi)) {
            auto* st = static_cast<LockState*>(obj);
            st->locks++;
            st->depth++;
        };
        auto fake_unlock = [](void* obj) __attribute__((ms_abi)) {
            auto* st = static_cast<LockState*>(obj);
            st->unlocks++;
            st->depth--;
        };
        // Synthetic resume target matching +15 of gfxVehicle2LyrBatch_EnsureSlotAndAcquire:
        // vehicle_2lyr_slot_ensure_invoke_stock has already pushed rsi/rdi/rbp/rbx, sub rsp 0x28,
        // loaded ebp = [r8+4], and set rdi = r8. Capture them and unwind the exact same epilogue.
        uint64_t resume_va = 0;
        asm volatile("lea 1f(%%rip), %0\n\t"
                     "jmp 2f\n\t"
                     "1:\n\t"
                     "mov v2l_test_state_ptr(%%rip), %%r10\n\t"
                     "mov (%%r10), %%eax\n\t"
                     "mov %%eax, 12(%%r10)\n\t"
                     "mov %%rcx, 16(%%r10)\n\t"
                     "mov %%edx, 24(%%r10)\n\t"
                     "mov %%ebp, 28(%%r10)\n\t"
                     "mov %%rdi, 32(%%r10)\n\t"
                     "mov $0x123456789abcdef0, %%rax\n\t"
                     "add $0x28, %%rsp\n\t"
                     "pop %%rbx\n\t"
                     "pop %%rbp\n\t"
                     "pop %%rdi\n\t"
                     "pop %%rsi\n\t"
                     "ret\n\t"
                     "2:\n\t"
                     : "=r"(resume_va)
                     :
                     : "memory");

        host::app::vehicle_2lyr_slot_ensure_set_targets_for_test(
            resume_va, reinterpret_cast<uint64_t>(&s_lock_state),
            reinterpret_cast<uint64_t>(static_cast<void(__attribute__((ms_abi))*)(void*)>(fake_lock)),
            reinterpret_cast<uint64_t>(static_cast<void(__attribute__((ms_abi))*)(void*)>(fake_unlock)));

        struct FakeSlot {
            uint32_t pad = 0;
            uint32_t handle = 0x4242u;
        } slot{};
        uint64_t fake_self = 0xfeedfaceu;

        using EnsureFn = uint64_t(__attribute__((ms_abi))*)(void*, uint32_t, void*);
        auto fn = reinterpret_cast<EnsureFn>(host::app::vehicle_2lyr_slot_ensure_entry());
        const uint64_t ret = fn(&fake_self, 0x1337u, &slot);

        const bool ok = (ret == 0x123456789abcdef0ull) && (s_lock_state.locks == 1) && (s_lock_state.unlocks == 1) &&
                        (s_lock_state.depth == 0) && (s_lock_state.depth_in_body == 1) &&
                        (s_lock_state.seen_rcx == reinterpret_cast<uint64_t>(&fake_self)) &&
                        (s_lock_state.seen_edx == 0x1337u) && (s_lock_state.seen_ebp == 0x4242u) &&
                        (s_lock_state.seen_rdi == reinterpret_cast<uint64_t>(&slot));
        char d[200];
        std::snprintf(d, sizeof d, "ret=0x%llx locks=%d unlocks=%d depth=%d body_depth=%d ebp=0x%x edx=0x%x",
                      static_cast<unsigned long long>(ret), s_lock_state.locks, s_lock_state.unlocks,
                      s_lock_state.depth, s_lock_state.depth_in_body, s_lock_state.seen_ebp, s_lock_state.seen_edx);
        report("vehicle_2lyr_slot_ensure_lock_wrapper", ok, d);
    }
}

} // namespace game_events_test
