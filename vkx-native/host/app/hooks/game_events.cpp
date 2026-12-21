// Core game_events lifecycle, configuration, asset tracing, placed-caller classification, stats & reporting.

#include "diag/diag.h"
#include "game_events_internal.h"
#include "gfx/memory/game_budgets.h"
#include "guest_read.h"
#include "os/clock.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace host::app {

namespace ge {

State g_state;
std::atomic<bool> g_checking_mode{false};
std::atomic<bool> g_skip_sw_bvh_rehydrate{false};

void CpuMapTracker::on_frame(uint64_t frame) noexcept {
    if (__builtin_expect(!enabled.load(std::memory_order_relaxed), 1))
        return;
    current_frame.store(frame, std::memory_order_release);
    if (active_count.load(std::memory_order_acquire) == 0)
        return;
    struct PendingWarn {
        uint64_t caller_pc = 0;
        uint64_t va = 0;
        uint64_t age = 0;
        uint64_t active_for_caller = 0;
    };
    std::vector<PendingWarn> warns;
    {
        std::lock_guard lk(mu);
        for (const auto& [va, entries] : active) {
            for (const ActiveEntry& e : entries) {
                const uint64_t age = frame > e.map_frame ? (frame - e.map_frame) : 0;
                CallerInfo& ci = callers[e.caller_pc];
                if (age > ci.max_age_frames)
                    ci.max_age_frames = age;
                if (age > kUnclosedWarnFrames && !ci.warned) {
                    ci.warned = true;
                    warns.push_back({e.caller_pc, va, age, ci.outstanding});
                }
            }
        }
    }
    for (const PendingWarn& w : warns) {
        DIAG(mem_cpu_map_unclosed, "caller=0x%" PRIx64 " va=0x%" PRIx64 " age_frames=%" PRIu64 " active=%" PRIu64,
             w.caller_pc, w.va, w.age, w.active_for_caller);
    }
}

void CpuMapTracker::reset() noexcept {
    std::lock_guard lk(mu);
    active.clear();
    callers.clear();
    active_count.store(0, std::memory_order_release);
    current_frame.store(0, std::memory_order_release);
}

std::vector<CpuMapOutstandingStat> CpuMapTracker::snapshot(uint64_t& out_total) const {
    out_total = 0;
    if (!enabled.load(std::memory_order_acquire) && active_count.load(std::memory_order_acquire) == 0)
        return {};
    const uint64_t frame = current_frame.load(std::memory_order_acquire);
    std::lock_guard lk(mu);
    std::unordered_map<uint64_t, uint64_t> live_max_age;
    for (const auto& [va, entries] : active) {
        (void)va;
        for (const ActiveEntry& e : entries) {
            const uint64_t age = frame > e.map_frame ? (frame - e.map_frame) : 0;
            uint64_t& m = live_max_age[e.caller_pc];
            if (age > m)
                m = age;
        }
    }
    std::vector<CpuMapOutstandingStat> out;
    for (const auto& [pc, ci] : callers) {
        uint64_t max_age = ci.max_age_frames;
        if (const auto lit = live_max_age.find(pc); lit != live_max_age.end() && lit->second > max_age)
            max_age = lit->second;
        out_total += ci.outstanding;
        if (ci.outstanding > 0 || max_age > 0)
            out.push_back({pc, ci.maps, ci.outstanding, max_age});
    }
    std::sort(out.begin(), out.end(), [](const CpuMapOutstandingStat& a, const CpuMapOutstandingStat& b) {
        if (a.outstanding != b.outstanding)
            return a.outstanding > b.outstanding;
        if (a.max_age_frames != b.max_age_frames)
            return a.max_age_frames > b.max_age_frames;
        return a.maps > b.maps;
    });
    return out;
}

} // namespace ge

using ge::g_checking_mode;
using ge::g_skip_sw_bvh_rehydrate;
using ge::g_state;
using ge::PlacedCaller;
using ge::ReleaseLogRing;
using ge::State;

namespace {

// game_events_configure's: read by the refresh functions below under their own locks.
std::mutex g_config_mu;
GameEventsConfig g_config;

uint64_t monotonic_now_ns() noexcept {
    return host::os::mono_ns();
}

bool parse_hex_u64_token(const char* start, const char* end, uint64_t& out) noexcept {
    while (start < end && std::isspace(static_cast<unsigned char>(*start)))
        ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(end[-1])))
        --end;
    if (end - start >= 2 && start[0] == '0' && (start[1] == 'x' || start[1] == 'X'))
        start += 2;
    const size_t len = static_cast<size_t>(end - start);
    if (len == 0 || len >= 32)
        return false;
    char tmp[32];
    std::memcpy(tmp, start, len);
    tmp[len] = '\0';
    char* endptr = nullptr;
    const uint64_t val = std::strtoull(tmp, &endptr, 16);
    if (!endptr || *endptr != '\0')
        return false;
    out = val;
    return true;
}

bool refresh_asset_trace_env() noexcept {
    std::string offsets;
    {
        std::lock_guard ck(g_config_mu);
        offsets = g_config.asset_offsets;
    }
    std::lock_guard lk(g_state.asset_trace_mu);
    // Quiesce lock-free readers before rewriting the offset table.
    g_state.asset_trace_state.store(1, std::memory_order_release);
    g_state.asset_watched_count.store(0, std::memory_order_release);
    g_state.asset_watch_seq.store(0, std::memory_order_release);
    for (auto& e : g_state.asset_watch_ring)
        e = {};

    size_t count = 0;
    if (!offsets.empty() && offsets != "0") {
        const char* p = offsets.c_str();
        while (*p && count < State::kMaxWatchedOffsets) {
            while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ','))
                ++p;
            if (!*p)
                break;
            const char* tok_start = p;
            while (*p && *p != ',')
                ++p;
            const char* tok_end = p;
            const char* plus = nullptr;
            for (const char* q = tok_start; q < tok_end; ++q) {
                if (*q == '+') {
                    plus = q;
                    break;
                }
            }
            uint64_t val = 0;
            uint64_t probe = 0;
            bool has_probe = false;
            if (plus) {
                if (!parse_hex_u64_token(tok_start, plus, val) || !parse_hex_u64_token(plus + 1, tok_end, probe))
                    continue;
                has_probe = true;
            } else {
                if (!parse_hex_u64_token(tok_start, tok_end, val))
                    continue;
            }
            bool dup = false;
            for (size_t i = 0; i < count; ++i) {
                if (g_state.asset_watched_offsets[i].file_offset == val) {
                    if (has_probe && !g_state.asset_watched_offsets[i].has_probe) {
                        g_state.asset_watched_offsets[i].probe_offset = probe;
                        g_state.asset_watched_offsets[i].has_probe = true;
                    }
                    dup = true;
                    break;
                }
            }
            if (!dup)
                g_state.asset_watched_offsets[count++] = {val, probe, has_probe};
        }
    }
    g_state.asset_watched_count.store(count, std::memory_order_release);
    g_state.asset_trace_state.store(count > 0 ? 2 : 1, std::memory_order_release);
    return count > 0;
}

bool format_hex_sample(uint64_t addr, size_t max_bytes, char* out, size_t out_cap) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t n = std::min<size_t>(max_bytes, 16);
    if (!addr || !n || out_cap < 2 * n + 1) {
        std::snprintf(out, out_cap, "unreadable");
        return false;
    }
    uint8_t bytes[16]{};
    if (!safe_read_bytes(addr, bytes, n)) {
        std::snprintf(out, out_cap, "unreadable");
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        out[2 * i] = kHex[bytes[i] >> 4];
        out[2 * i + 1] = kHex[bytes[i] & 0xf];
    }
    out[2 * n] = '\0';
    return true;
}

uint64_t refresh_log_limit() noexcept {
    std::string log;
    {
        std::lock_guard ck(g_config_mu);
        log = g_config.log;
    }
    uint64_t lim = 0;
    if (!log.empty() && log != "0") {
        if (log == "all") {
            lim = UINT64_MAX;
        } else {
            const uint64_t parsed = std::strtoull(log.c_str(), nullptr, 10);
            lim = parsed > 1 ? parsed : 256;
        }
    }
    g_state.log_limit.store(lim, std::memory_order_relaxed);
    g_state.log_env_read.store(true, std::memory_order_release);
    return lim;
}

// Step 5 / Gate 1 allowlist (S02): stream.placed_chunks caller RVAs verified in Gate 1
// (20261201-101736-9095ace-gate1-census-poison) + binary RE:
//   - map_data (sub_1404659b0+0x42, RVA 0x004659f2): UntrackCleared. Binary RE (sub_1400792d0
//     0x1400793c3..0x1400793f3, sub_144f13a50 0x144f1414a, read) proved the game copies MapDataStore InstanceList
//     into Range E Pool 2/3 every frame and flushes via sub_142678250; Gate 1 GPU-mirror 0xCD poison overwrote all
//     2,477 pages / 34,237 ranges / 60,587 B of post-event MapDataStore mutations (CPU memfd intact) with 0 GPU
//     faults, 0 NaN/magenta pixels, and visually pristine frames.
//   - drawable (0x0054bcdc), drawable_dict (0x050ea7f8), fragment (0x007946cc), tex_dict (0x023c55c8), particle
//     (0x010389c9), and the 4 unnamed stores below all measured 0 B changed-after-event in Gate 1 -> UntrackCleared.
//   - bvh (RVA 0x004b2199, sub_1404b2160+0x39): 3,555 B changed-after-event in Gate 1 -> stays KeepTracked here
//     (Wave 2B owns moving bvh host-only).
//   - Any unknown/unlisted caller returns {KeepTracked, nullptr}.
// The callers are clones of one wrapper (no pattern binds them apart), so each RVA counts only where the image holds
// the 12 bytes measured before it — through its `call` of stream.placed_chunks's function (0x1450f75c0), whose rel32
// pins the distance — as a patch's `expect` does: on another build a moved caller stays KeepTracked.
constexpr auto kUntrack = host::gfx::memory::EventTrackPolicy::UntrackCleared;
constexpr auto kKeep = host::gfx::memory::EventTrackPolicy::KeepTracked;
constexpr auto kHostOnly = host::gfx::memory::EventTrackPolicy::HostOnly;
constexpr PlacedCaller kPlacedCallers[] = {
    // fragment (sub_140794690+0x3c, Gate 1: 1,733.64 MiB, 0 B changed-after-event)
    {0x007946cc, {0x2c, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0f, 0xe8, 0xf4, 0x2e, 0x96, 0x04}, kUntrack, "fragment"},
    // tex_dict (fwTxdStore_PlaceResource+0x88, 0x1423c55c8): unconditionally HostOnly — relocates only a
    // pgDictionary<grcTexture> (0x140324f20 -> 0x140325060 -> grcTexture_PlaceFromResource 0x140325090), sampled
    // exclusively through VkImage views (slot70 / StreamedTextureManager) and never resolved via ArenaHeap BDA.
    // Frees full ArenaChunk twins immediately at commit and skips redundant ReBAR memcpy (Gate 1: 219.16 MiB).
    {0x023c55c8, {0x39, 0xc6, 0x72, 0xe4, 0x48, 0x8b, 0x0e, 0xe8, 0xf8, 0x1f, 0xd3, 0x02}, kHostOnly, "tex_dict"},
    // sub_142baec50+0x39 (Gate 1: 111.48 MiB, 0 B changed-after-event)
    {0x02baec89, {0xbf, 0x9f, 0xfa, 0xfd, 0x48, 0x8b, 0x0e, 0xe8, 0x37, 0x89, 0x54, 0x02}, kUntrack, nullptr},
    // sub_141621400+0x3c (Gate 1: 45.59 MiB, 0 B changed-after-event)
    {0x0162143c, {0x2c, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0e, 0xe8, 0x84, 0x61, 0xad, 0x03}, kUntrack, nullptr},
    // particle (sub_141038990+0x39, Gate 1: 21.89 MiB, 0 B changed-after-event)
    {0x010389c9, {0x2f, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0e, 0xe8, 0xf7, 0xeb, 0x0b, 0x04}, kUntrack, "particle"},
    // sub_140cdf750+0x3c (Gate 1: 12.33 MiB, 0 B changed-after-event)
    {0x00cdf78c, {0x2c, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0e, 0xe8, 0x34, 0x7e, 0x41, 0x04}, kUntrack, nullptr},
    // sub_14582ea80+0x40 (Gate 1: 0.12 MiB, 0 B changed-after-event)
    {0x0582eac0, {0x28, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0e, 0xe8, 0x00, 0x8b, 0x8c, 0xff}, kUntrack, nullptr},
    // drawable (sub_14054bca0+0x3c, Gate 1: 509.91 MiB, 0 B changed-after-event)
    {0x0054bcdc, {0x1c, 0x07, 0xdb, 0x04, 0x48, 0x8b, 0x0f, 0xe8, 0xe4, 0xb8, 0xba, 0x04}, kUntrack, "drawable"},
    // drawable_dict (sub_1450ea770+0x88, Gate 1: 875.86 MiB, 0 B changed-after-event)
    {0x050ea7f8, {0x39, 0xc6, 0x72, 0xe4, 0x48, 0x8b, 0x0f, 0xe8, 0xc8, 0xcd, 0x00, 0x00}, kUntrack, "drawable_dict"},
    // map_data (sub_1404659b0+0x42, Gate 1: 139.15 MiB; InstanceList copied to Range E Pool 2/3 each frame;
    // UntrackCleared once stream.map_data_post_fixup is applied)
    {0x004659f2,
     {0x86, 0x00, 0x00, 0x00, 0x49, 0x8b, 0x0e, 0xe8, 0xce, 0x1b, 0xc9, 0x04},
     kKeep,
     "map_data",
     /*require_map_data_fixup=*/true},
    // bvh (fwBvhStore_PlaceRoot+0x39, 0x1404b2199): unconditionally HostOnly — P4 ArenaHeap frees full BVH-store
    // ArenaChunk twins immediately at commit (RT reads meshlets from the CPU frame file, never resolves BVH stores).
    {0x004b2199,
     {0x2f, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x0e, 0xe8, 0x27, 0x54, 0xc4, 0x04},
     kHostOnly,
     "bvh",
     /*require_map_data_fixup=*/false,
     /*skip_bvh_rehydrate_host_only=*/true},
};
constexpr size_t kPlacedCallerCount = sizeof kPlacedCallers / sizeof kPlacedCallers[0];
// Each caller's return PC in memory where the image holds its bytes, else 0 (written once, before the jump is).
uint64_t g_placed_caller_pc[kPlacedCallerCount];

} // namespace

namespace ge {

uint64_t elapsed_us() noexcept {
    const uint64_t now = monotonic_now_ns();
    uint64_t t0 = g_state.clock_t0_ns.load(std::memory_order_acquire);
    if (__builtin_expect(t0 == 0, 0)) {
        uint64_t expected = 0;
        if (g_state.clock_t0_ns.compare_exchange_strong(expected, now, std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
            t0 = now;
        } else {
            t0 = expected;
        }
    }
    return now >= t0 ? (now - t0) / 1000 : 0;
}

uint64_t event_log_limit() noexcept {
    if (!g_state.log_env_read.load(std::memory_order_acquire))
        return refresh_log_limit();
    return g_state.log_limit.load(std::memory_order_relaxed);
}

size_t placed_caller_count() noexcept {
    return kPlacedCallerCount;
}

void trace_placed_chunks_asset_matches(const GameEventSpan* virt_spans, uint32_t n_virt,
                                       const GameEventSpan* phys_spans, uint32_t n_phys, uint64_t return_pc,
                                       uint32_t v_count, uint32_t p_count, uint64_t phys_bytes,
                                       uint64_t now_us) noexcept {
    if (g_state.asset_watch_seq.load(std::memory_order_acquire) == 0)
        return;

    struct MatchedSpan {
        uint64_t va = 0;
        uint64_t bytes = 0;
        bool is_phys = false;
        State::AssetWatchEntry watch{};
    };
    MatchedSpan matches[32];
    size_t n_matches = 0;

    {
        std::lock_guard lk(g_state.asset_trace_mu);
        const uint64_t total = g_state.asset_watch_seq.load(std::memory_order_relaxed);
        const size_t ring_n = static_cast<size_t>(std::min<uint64_t>(total, State::kAssetWatchCap));
        auto scan = [&](const GameEventSpan* spans, uint32_t n, bool is_phys) {
            for (uint32_t i = 0; i < n && n_matches < 32; ++i) {
                const uint64_t c_va = spans[i].cpu_va;
                const uint64_t c_sz = spans[i].bytes;
                if (!c_va || !c_sz)
                    continue;
                const uint64_t c_end = (c_va <= UINT64_MAX - c_sz) ? (c_va + c_sz) : UINT64_MAX;
                const State::AssetWatchEntry* best = nullptr;
                for (size_t k = 0; k < ring_n; ++k) {
                    const State::AssetWatchEntry& w = g_state.asset_watch_ring[k];
                    if (!w.gen || !w.dest_va || !w.dest_size)
                        continue;
                    const uint64_t w_end =
                        (w.dest_va <= UINT64_MAX - w.dest_size) ? (w.dest_va + w.dest_size) : UINT64_MAX;
                    if (c_va < w_end && w.dest_va < c_end) {
                        if (!best || w.gen > best->gen)
                            best = &w;
                    }
                }
                if (best)
                    matches[n_matches++] = {c_va, c_sz, is_phys, *best};
            }
        };
        scan(virt_spans, n_virt, false);
        scan(phys_spans, n_phys, true);
    }

    for (size_t i = 0; i < n_matches; ++i) {
        const MatchedSpan& m = matches[i];
        const double dt_ms = (now_us >= m.watch.enqueue_us) ? double(now_us - m.watch.enqueue_us) / 1000.0 : 0.0;
        char start_hex[40];
        format_hex_sample(m.va, m.bytes, start_hex, sizeof start_hex);

        char witness_buf[80];
        witness_buf[0] = '\0';
        if (m.watch.has_probe && m.watch.dest_va <= UINT64_MAX - m.watch.probe_offset) {
            const uint64_t woff = m.watch.probe_offset;
            const uint64_t w_addr = m.watch.dest_va + woff;
            const uint64_t c_end = (m.va <= UINT64_MAX - m.bytes) ? (m.va + m.bytes) : UINT64_MAX;
            if (w_addr >= m.va && w_addr <= c_end && c_end - w_addr >= 16) {
                char whex[40];
                if (format_hex_sample(w_addr, 16, whex, sizeof whex))
                    std::snprintf(witness_buf, sizeof witness_buf, " witness@+0x%" PRIx64 "=%s", woff, whex);
            }
        }

        char buf[448];
        std::snprintf(buf, sizeof buf,
                      "[asset-trace] +%" PRIu64 "us placed_chunks ret=0x%" PRIx64 " V=%u P=%u phys_bytes=0x%" PRIx64
                      " matched_off=0x%" PRIx64 " va=0x%" PRIx64 "(+0x%" PRIx64 ") dt_ms=%.3f kind=%c sample=%s%s",
                      now_us, return_pc, v_count, p_count, phys_bytes, m.watch.file_offset, m.va, m.bytes, dt_ms,
                      m.is_phys ? 'P' : 'V', start_hex, witness_buf);
        game_event_log(buf);
    }
}

} // namespace ge

void game_event_log(const char* line) noexcept {
    if (auto fn = g_state.logger.load(std::memory_order_acquire))
        fn(line);
    else {
        char q[512];
        DIAG(app_game_event_log, "text=%s", diag::quote(q, sizeof q, line ? line : ""));
    }
}

void game_events_configure(const GameEventsConfig& cfg) {
    {
        std::lock_guard ck(g_config_mu);
        g_config = cfg;
    }
    g_checking_mode.store(cfg.checking, std::memory_order_release);
    g_state.cpu_map_tracker.enabled.store(cfg.checking && g_state.cpu_map_track_applied.load(std::memory_order_acquire),
                                          std::memory_order_release);
    g_skip_sw_bvh_rehydrate.store(cfg.skip_sw_bvh_rehydrate, std::memory_order_release);
    (void)refresh_log_limit();
    (void)refresh_asset_trace_env();
}

void game_events_on_frame(uint64_t frame) noexcept {
    g_state.cpu_map_tracker.on_frame(frame);
}

void game_events_set_clock_t0_ns(uint64_t t0_ns) noexcept {
    g_state.clock_t0_ns.store(t0_ns, std::memory_order_release);
}

uint64_t game_events_elapsed_us() noexcept {
    return ge::elapsed_us();
}

bool game_events_asset_trace_enabled() noexcept {
    const int st = g_state.asset_trace_state.load(std::memory_order_acquire);
    if (__builtin_expect(st == 1, 1))
        return false;
    if (st == 0)
        return refresh_asset_trace_env();
    return true;
}

void game_events_observe_ds_enqueue(uint64_t options, uint64_t dest_va, uint64_t dest_size, uint64_t file_offset,
                                    uint64_t enqueue_us) noexcept {
    if (__builtin_expect(!game_events_asset_trace_enabled(), 1))
        return;
    // Ignore memory-source requests (bit 22): file_offset is not an archive offset.
    if (options & (1ull << 22))
        return;
    const size_t n = g_state.asset_watched_count.load(std::memory_order_acquire);
    State::WatchedAssetOffset matched_entry{};
    bool matched = false;
    for (size_t i = 0; i < n; ++i) {
        if (g_state.asset_watched_offsets[i].file_offset == file_offset) {
            matched_entry = g_state.asset_watched_offsets[i];
            matched = true;
            break;
        }
    }
    if (!matched)
        return;

    const uint64_t ts_us = (enqueue_us == UINT64_MAX) ? ge::elapsed_us() : enqueue_us;
    if (dest_va && dest_size && ((options >> 21) & 1) == 0) {
        std::lock_guard lk(g_state.asset_trace_mu);
        const uint64_t gen = g_state.asset_watch_seq.load(std::memory_order_relaxed) + 1;
        State::AssetWatchEntry& slot = g_state.asset_watch_ring[(gen - 1) & (State::kAssetWatchCap - 1)];
        slot.dest_va = dest_va;
        slot.dest_size = dest_size;
        slot.file_offset = file_offset;
        slot.probe_offset = matched_entry.probe_offset;
        slot.has_probe = matched_entry.has_probe;
        slot.enqueue_us = ts_us;
        slot.gen = gen;
        g_state.asset_watch_seq.store(gen, std::memory_order_release);
    }

    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "[asset-trace] +%" PRIu64 "us ds_enq off=0x%" PRIx64 " dest=0x%" PRIx64 " size=0x%" PRIx64
                  " opts=0x%" PRIx64,
                  ts_us, file_offset, dest_va, dest_size, options);
    game_event_log(buf);
}

size_t game_events_bind_placed_callers(uint64_t image_base) noexcept {
    size_t held = 0;
    for (size_t i = 0; i < kPlacedCallerCount; ++i) {
        const PlacedCaller& c = kPlacedCallers[i];
        const uint64_t pc = image_base + c.rva;
        uint8_t got[sizeof c.before];
        const bool same = image_base && safe_read_bytes(pc - sizeof got, got, sizeof got) &&
                          std::memcmp(got, c.before, sizeof got) == 0;
        g_placed_caller_pc[i] = same ? pc : 0;
        held += same;
    }
    return held;
}

PlacedCallerClass game_events_classify_placed_caller(uint64_t caller_pc) noexcept {
    for (size_t i = 0; i < kPlacedCallerCount; ++i) {
        if (caller_pc && g_placed_caller_pc[i] == caller_pc) {
            const PlacedCaller& c = kPlacedCallers[i];
            auto policy = c.policy;
            if (c.require_map_data_fixup && game_events_map_data_placed_return() != 0)
                policy = kUntrack;
            if (c.skip_bvh_rehydrate_host_only && g_skip_sw_bvh_rehydrate.load(std::memory_order_acquire))
                policy = kHostOnly;
            return {policy, c.family};
        }
    }
    return {kKeep, nullptr};
}

void game_events_drain_logs() {
    if (!g_state.release_logs.pending())
        return;
    std::lock_guard lk(g_state.release_log_drain_mu);
    auto& q = g_state.release_logs;
    uint64_t pos = q.head.load(std::memory_order_relaxed);
    const uint64_t tail = q.tail.load(std::memory_order_acquire);
    while (pos < tail) {
        auto& e = q.slots[pos & ReleaseLogRing::kMask];
        if (!e.ready.load(std::memory_order_acquire))
            break;
        const uint64_t caller_pc = e.caller_pc;
        const uint64_t cpu_va = e.cpu_va;
        const uint64_t pages_4k = e.pages_4k;
        e.ready.store(0, std::memory_order_release);
        ++pos;
        q.head.store(pos, std::memory_order_release);
        char buf[200];
        std::snprintf(buf, sizeof buf,
                      "[events] release_subpages ret=0x%" PRIx64 " va=0x%" PRIx64 " pages=%" PRIu64 " bytes=0x%" PRIx64,
                      caller_pc, cpu_va, pages_4k, pages_4k << 12);
        game_event_log(buf);
    }
}

bool game_events_skip_sw_bvh_rehydrate() noexcept {
    return g_skip_sw_bvh_rehydrate.load(std::memory_order_acquire);
}

void game_events_set_skip_sw_bvh_rehydrate(bool enable) noexcept {
    g_skip_sw_bvh_rehydrate.store(enable, std::memory_order_release);
}

void game_events_set_logger(GameEventLogFn fn) {
    (void)ge::event_log_limit();
    g_state.logger.store(fn, std::memory_order_release);
}

void game_events_set_sink(const GameEventSink& sink) {
    g_state.sink_ctx.store(sink.ctx, std::memory_order_relaxed);
    g_state.sink_placed.store(sink.publish_placed, std::memory_order_release);
    g_state.sink_virtual.store(sink.publish_virtual, std::memory_order_release);
    g_state.sink_writeback_needs_seq.store(sink.publish_writeback_needs_seq, std::memory_order_relaxed);
    g_state.sink_writeback.store(sink.publish_writeback, std::memory_order_release);
    g_state.sink_commit_frame_arena_spans.store(sink.commit_frame_arena_spans, std::memory_order_release);
    g_state.sink_retire.store(sink.retire_subpages, std::memory_order_release);
    g_state.sink_observe_release_gpu.store(sink.observe_release_gpu, std::memory_order_release);
    g_state.sink_free_mip_block.store(sink.free_mip_block, std::memory_order_release);
    g_state.sink_pool_free.store(sink.pool_free, std::memory_order_release);
    g_state.sink_place_arena_chunk.store(sink.place_arena_chunk, std::memory_order_release);
    g_state.sink_pool0_alloc.store(sink.pool0_alloc, std::memory_order_release);
    g_state.sink_pool0_free.store(sink.pool0_free, std::memory_order_release);
    g_state.sink_host_heap_contains.store(sink.host_heap_contains, std::memory_order_release);
    g_state.sink_observe_mip_residency.store(sink.observe_mip_residency, std::memory_order_release);
    g_state.sink_observe_mip_residency_tex.store(sink.observe_mip_residency_tex, std::memory_order_release);
    g_state.sink_observe_range_e_layout.store(sink.observe_range_e_layout, std::memory_order_release);
    g_state.sink_allocate_direct_frame_arena_suffix.store(sink.allocate_direct_frame_arena_suffix,
                                                          std::memory_order_release);
    g_state.sink_observe_sub390_layout.store(sink.observe_sub390_layout, std::memory_order_release);
    g_state.sink_observe_frame_arena_check_ring.store(sink.observe_frame_arena_check_ring, std::memory_order_release);
    g_state.sink_observe_frame_arena_ring_rotate.store(sink.observe_frame_arena_ring_rotate, std::memory_order_release);
    g_state.sink_note_persistent_desc_free.store(sink.note_persistent_desc_free, std::memory_order_release);
}

void game_events_clear_sink() {
    g_state.sink_placed.store(nullptr, std::memory_order_release);
    g_state.sink_virtual.store(nullptr, std::memory_order_release);
    g_state.sink_writeback.store(nullptr, std::memory_order_release);
    g_state.sink_writeback_needs_seq.store(true, std::memory_order_relaxed);
    g_state.sink_commit_frame_arena_spans.store(nullptr, std::memory_order_release);
    g_state.sink_retire.store(nullptr, std::memory_order_release);
    g_state.sink_observe_release_gpu.store(nullptr, std::memory_order_release);
    g_state.sink_free_mip_block.store(nullptr, std::memory_order_release);
    g_state.sink_pool_free.store(nullptr, std::memory_order_release);
    g_state.sink_place_arena_chunk.store(nullptr, std::memory_order_release);
    g_state.sink_pool0_alloc.store(nullptr, std::memory_order_release);
    g_state.sink_pool0_free.store(nullptr, std::memory_order_release);
    g_state.sink_host_heap_contains.store(nullptr, std::memory_order_release);
    g_state.sink_observe_mip_residency.store(nullptr, std::memory_order_release);
    g_state.sink_observe_mip_residency_tex.store(nullptr, std::memory_order_release);
    g_state.sink_observe_range_e_layout.store(nullptr, std::memory_order_release);
    g_state.sink_allocate_direct_frame_arena_suffix.store(nullptr, std::memory_order_release);
    ge::reset_direct_suffix_state();
    g_state.sink_observe_sub390_layout.store(nullptr, std::memory_order_release);
    g_state.sink_observe_frame_arena_check_ring.store(nullptr, std::memory_order_release);
    g_state.sink_observe_frame_arena_ring_rotate.store(nullptr, std::memory_order_release);
    g_state.sink_note_persistent_desc_free.store(nullptr, std::memory_order_release);
    g_state.sink_ctx.store(nullptr, std::memory_order_release);
}

void game_events_publish_arena_write(uint64_t cpu_va, uint64_t bytes, uint64_t caller_pc) noexcept {
    if (!cpu_va || !bytes)
        return;
    const auto fn = g_state.sink_writeback.load(std::memory_order_acquire);
    if (!fn)
        return;
    fn(g_state.sink_ctx.load(std::memory_order_relaxed), cpu_va, bytes, caller_pc, host::gfx::memory::next_event_seq());
}

void game_events_reset_stats() {
    g_state.placed_calls.store(0, std::memory_order_relaxed);
    g_state.placed_calls_with_phys.store(0, std::memory_order_relaxed);
    g_state.placed_phys_spans.store(0, std::memory_order_relaxed);
    g_state.placed_phys_bytes.store(0, std::memory_order_relaxed);
    g_state.placed_virt_spans.store(0, std::memory_order_relaxed);
    g_state.placed_virt_bytes.store(0, std::memory_order_relaxed);
    g_state.release_calls.store(0, std::memory_order_relaxed);
    g_state.pool_free_calls.store(0, std::memory_order_relaxed);
    g_state.pool_free_bytes.store(0, std::memory_order_relaxed);
    g_state.release_pages_4k.store(0, std::memory_order_relaxed);
    g_state.release_bytes.store(0, std::memory_order_relaxed);
    g_state.mip_calls.store(0, std::memory_order_relaxed);
    g_state.mip_backing_swaps.store(0, std::memory_order_relaxed);
    g_state.mip_status_only.store(0, std::memory_order_relaxed);
    g_state.mip_bytes.store(0, std::memory_order_relaxed);
    g_state.mip_swap_bytes.store(0, std::memory_order_relaxed);
    g_state.mip_status_bytes.store(0, std::memory_order_relaxed);
    ge::writeback_tls_reset_stats();
    g_state.sw_decode_calls.store(0, std::memory_order_relaxed);
    g_state.sw_decode_bytes.store(0, std::memory_order_relaxed);
    g_state.cpu_map_unmap_calls.store(0, std::memory_order_relaxed);
    g_state.cpu_map_unmap_bytes.store(0, std::memory_order_relaxed);
    g_state.cpu_map_unmap_full_fallback_calls.store(0, std::memory_order_relaxed);
    g_state.cpu_map_unmap_full_fallback_bytes.store(0, std::memory_order_relaxed);
    g_state.cpu_map_unmap_non_arena_skipped.store(0, std::memory_order_relaxed);
    g_state.map_data_held.store(0, std::memory_order_relaxed);
    g_state.map_data_late_flush.store(0, std::memory_order_relaxed);
    g_state.small_slab_calls.store(0, std::memory_order_relaxed);
    g_state.small_slab_bytes.store(0, std::memory_order_relaxed);
    g_state.placed_callers.reset();
    g_state.release_callers.reset();
    g_state.sw_decode_callers.reset();
    g_state.cpu_map_unmap_callers.reset();
    g_state.cpu_map_tracker.reset();
    g_state.log_count_placed.store(0, std::memory_order_relaxed);
    g_state.log_count_release.store(0, std::memory_order_relaxed);
    g_state.log_count_mip.store(0, std::memory_order_relaxed);
    g_state.log_count_writeback.store(0, std::memory_order_relaxed);
    g_state.log_count_sw_decode.store(0, std::memory_order_relaxed);
    g_state.log_count_cpu_map_unmap.store(0, std::memory_order_relaxed);
    g_state.release_logs.reset();
    (void)refresh_log_limit();
    (void)refresh_asset_trace_env();
}

GameEventStats game_events_stats() {
    GameEventStats s;
    s.placed_applied = g_state.placed_applied.load(std::memory_order_acquire);
    s.release_applied = g_state.release_applied.load(std::memory_order_acquire);
    s.mip_applied = g_state.mip_applied.load(std::memory_order_acquire);
    s.writeback_applied = g_state.writeback_applied.load(std::memory_order_acquire);
    s.sub390_commit_applied =
        (g_state.sub390_writers_mask.load(std::memory_order_acquire) == State::kSub390AllWritersMask);
    s.sw_decode_multi_applied = g_state.sw_decode_multi_applied.load(std::memory_order_acquire);
    s.sw_decode_single_applied = g_state.sw_decode_single_applied.load(std::memory_order_acquire);
    s.cpu_map_unmap_applied = g_state.cpu_map_unmap_applied.load(std::memory_order_acquire);
    s.cpu_map_track_applied = g_state.cpu_map_track_applied.load(std::memory_order_acquire);
    s.map_data_applied = g_state.map_data_applied.load(std::memory_order_acquire);
    s.map_types_applied = g_state.map_types_applied.load(std::memory_order_acquire);
    s.meta_data_applied = g_state.meta_data_applied.load(std::memory_order_acquire);
    s.small_slab_applied = g_state.small_slab_applied.load(std::memory_order_acquire);

    s.placed_calls = g_state.placed_calls.load(std::memory_order_relaxed);
    s.placed_calls_with_phys = g_state.placed_calls_with_phys.load(std::memory_order_relaxed);
    s.placed_phys_spans = g_state.placed_phys_spans.load(std::memory_order_relaxed);
    s.placed_phys_bytes = g_state.placed_phys_bytes.load(std::memory_order_relaxed);
    s.placed_virt_spans = g_state.placed_virt_spans.load(std::memory_order_relaxed);
    s.placed_virt_bytes = g_state.placed_virt_bytes.load(std::memory_order_relaxed);

    s.release_calls = g_state.release_calls.load(std::memory_order_relaxed);
    s.pool_free_calls = g_state.pool_free_calls.load(std::memory_order_relaxed);
    s.pool_free_bytes = g_state.pool_free_bytes.load(std::memory_order_relaxed);
    s.release_pages_4k = g_state.release_pages_4k.load(std::memory_order_relaxed);
    s.release_bytes = g_state.release_bytes.load(std::memory_order_relaxed);

    s.mip_calls = g_state.mip_calls.load(std::memory_order_relaxed);
    s.mip_backing_swaps = g_state.mip_backing_swaps.load(std::memory_order_relaxed);
    s.mip_status_only = g_state.mip_status_only.load(std::memory_order_relaxed);
    s.mip_bytes = g_state.mip_bytes.load(std::memory_order_relaxed);
    s.mip_swap_bytes = g_state.mip_swap_bytes.load(std::memory_order_relaxed);
    s.mip_status_bytes = g_state.mip_status_bytes.load(std::memory_order_relaxed);

    s.writeback_calls = g_state.writeback_calls.load(std::memory_order_relaxed);
    s.writeback_zero_size = g_state.writeback_zero_size.load(std::memory_order_relaxed);
    s.writeback_bytes = g_state.writeback_bytes.load(std::memory_order_relaxed);
    s.writeback_callers = g_state.writeback_callers.snapshot();
    ge::writeback_tls_merge_stats(s);

    s.sw_decode_calls = g_state.sw_decode_calls.load(std::memory_order_relaxed);
    s.sw_decode_bytes = g_state.sw_decode_bytes.load(std::memory_order_relaxed);

    s.cpu_map_unmap_calls = g_state.cpu_map_unmap_calls.load(std::memory_order_relaxed);
    s.cpu_map_unmap_bytes = g_state.cpu_map_unmap_bytes.load(std::memory_order_relaxed);
    s.cpu_map_unmap_full_fallback_calls = g_state.cpu_map_unmap_full_fallback_calls.load(std::memory_order_relaxed);
    s.cpu_map_unmap_full_fallback_bytes = g_state.cpu_map_unmap_full_fallback_bytes.load(std::memory_order_relaxed);
    s.cpu_map_unmap_non_arena_skipped = g_state.cpu_map_unmap_non_arena_skipped.load(std::memory_order_relaxed);

    s.map_data_held = g_state.map_data_held.load(std::memory_order_relaxed);
    s.map_data_late_flush = g_state.map_data_late_flush.load(std::memory_order_relaxed);
    s.small_slab_calls = g_state.small_slab_calls.load(std::memory_order_relaxed);
    s.small_slab_bytes = g_state.small_slab_bytes.load(std::memory_order_relaxed);

    s.placed_callers = g_state.placed_callers.snapshot();
    s.release_callers = g_state.release_callers.snapshot();
    s.sw_decode_callers = g_state.sw_decode_callers.snapshot();
    s.cpu_map_unmap_callers = g_state.cpu_map_unmap_callers.snapshot();
    s.cpu_map_outstanding = g_state.cpu_map_tracker.snapshot(s.cpu_map_outstanding_total);
    return s;
}

std::vector<std::string> game_events_format_report(uint64_t elapsed_us,
                                                   const std::function<std::string(uint64_t)>& describe_pc,
                                                   uint64_t streaming_vram_bytes, uint64_t guest_used_bytes) {
    game_events_drain_logs();
    const GameEventStats s = game_events_stats();
    const host::gfx::memory::ArenaPageTableStats pt = host::gfx::memory::game_budgets_sample_page_table();
    const bool any = s.placed_applied || s.release_applied || s.mip_applied || s.writeback_applied ||
                     s.sub390_commit_applied || s.sw_decode_multi_applied || s.sw_decode_single_applied ||
                     s.cpu_map_unmap_applied || s.cpu_map_track_applied || s.placed_calls || s.release_calls ||
                     s.mip_calls || s.writeback_calls || s.sw_decode_calls || s.cpu_map_unmap_calls ||
                     s.cpu_map_outstanding_total || !s.cpu_map_outstanding.empty() || pt.valid;
    if (!any)
        return {};
    DIAG(stream_observations, "placed=%" PRIu64 " release=%" PRIu64 " mip=%" PRIu64 " writeback=%" PRIu64,
         s.placed_calls, s.release_calls, s.mip_calls, s.writeback_calls);
    const double secs = elapsed_us > 0 ? double(elapsed_us) / 1e6 : 0.0;
    auto rate = [&](uint64_t n) { return secs > 0.0 ? double(n) / secs : 0.0; };
    auto mib = [](uint64_t b) { return double(b) / (1024.0 * 1024.0); };
    auto fmt_callers = [&](const char* label, const std::vector<GameEventCallerStat>& list) -> std::string {
        if (list.empty())
            return {};
        std::string out = std::string("    ") + label + ": ";
        const size_t limit = std::min<size_t>(list.size(), 10);
        for (size_t i = 0; i < limit; ++i) {
            const auto& c = list[i];
            if (i)
                out += "; ";
            std::string name = describe_pc ? describe_pc(c.pc) : "";
            char b[256];
            if (!name.empty()) {
                std::snprintf(b, sizeof b, "%s %" PRIu64 " (%.1f/s) %" PRIu64 " spans %.2f MiB", name.c_str(), c.calls,
                              rate(c.calls), c.spans, mib(c.bytes));
            } else {
                std::snprintf(b, sizeof b, "0x%" PRIx64 " %" PRIu64 " (%.1f/s) %" PRIu64 " spans %.2f MiB", c.pc,
                              c.calls, rate(c.calls), c.spans, mib(c.bytes));
            }
            out += b;
        }
        return out;
    };
    auto fmt_cpu_map_unmap_callers = [&](const std::vector<GameEventCallerStat>& list) -> std::string {
        if (list.empty())
            return {};
        std::string out = "    cpu_map_unmap callers: ";
        const size_t limit = std::min<size_t>(list.size(), 10);
        for (size_t i = 0; i < limit; ++i) {
            const auto& c = list[i];
            if (i)
                out += "; ";
            std::string name = describe_pc ? describe_pc(c.pc) : "";
            char b[384];
            if (!name.empty()) {
                std::snprintf(b, sizeof b, "%s %" PRIu64 " (%.1f/s) %.2f MiB [full_fallback=%" PRIu64 " (%.2f MiB)]",
                              name.c_str(), c.calls, rate(c.calls), mib(c.bytes), c.full_fallback_calls,
                              mib(c.full_fallback_bytes));
            } else {
                std::snprintf(
                    b, sizeof b, "0x%" PRIx64 " %" PRIu64 " (%.1f/s) %.2f MiB [full_fallback=%" PRIu64 " (%.2f MiB)]",
                    c.pc, c.calls, rate(c.calls), mib(c.bytes), c.full_fallback_calls, mib(c.full_fallback_bytes));
            }
            out += b;
        }
        return out;
    };

    std::vector<std::string> lines;
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "  game events (%.2f s, applied placed=%d release=%d mip=%d writeback=%d sub390_commit=%d):", secs,
                  int(s.placed_applied), int(s.release_applied), int(s.mip_applied), int(s.writeback_applied),
                  int(s.sub390_commit_applied));
    lines.emplace_back(buf);

    std::snprintf(buf, sizeof buf,
                  "    stream.placed_chunks: %" PRIu64 " calls (%.1f/s), %" PRIu64 " with phys, %" PRIu64
                  " phys spans (placed_phys_cum_mib=%.2f, %" PRIu64 " B), %" PRIu64
                  " virt spans (placed_virt_cum_mib=%.2f)",
                  s.placed_calls, rate(s.placed_calls), s.placed_calls_with_phys, s.placed_phys_spans,
                  mib(s.placed_phys_bytes), s.placed_phys_bytes, s.placed_virt_spans, mib(s.placed_virt_bytes));
    lines.emplace_back(buf);
    if (std::string c = fmt_callers("placed callers", s.placed_callers); !c.empty())
        lines.push_back(std::move(c));
    if (s.map_data_applied || s.map_types_applied || s.meta_data_applied || s.map_data_held) {
        std::snprintf(buf, sizeof buf,
                      "    stream.map_data_post_fixup: %" PRIu64 " placements held past their fixups, %" PRIu64
                      " flushed late",
                      s.map_data_held, s.map_data_late_flush);
        lines.emplace_back(buf);
    }

    if (pt.valid) {
        char ratio_buf[128];
        ratio_buf[0] = '\0';
        if (streaming_vram_bytes > 0) {
            const uint64_t eff_guest_bytes = guest_used_bytes ? guest_used_bytes : pt.total_mapped_bytes();
            const uint64_t gpu_mapped_bytes = pt.gpu_mapped_bytes();
            const bool has_guest = eff_guest_bytes > 0;
            const bool has_gpu = gpu_mapped_bytes > 0;
            if (has_guest && has_gpu) {
                std::snprintf(ratio_buf, sizeof ratio_buf, " vram_per_guest_byte=%.2f vram_per_gpu_mapped_byte=%.2f",
                              double(streaming_vram_bytes) / double(eff_guest_bytes),
                              double(streaming_vram_bytes) / double(gpu_mapped_bytes));
            } else if (has_gpu) {
                std::snprintf(ratio_buf, sizeof ratio_buf, " vram_per_gpu_mapped_byte=%.2f",
                              double(streaming_vram_bytes) / double(gpu_mapped_bytes));
            } else if (has_guest) {
                std::snprintf(ratio_buf, sizeof ratio_buf, " vram_per_guest_byte=%.2f",
                              double(streaming_vram_bytes) / double(eff_guest_bytes));
            }
        }
        std::snprintf(buf, sizeof buf,
                      "    arena.page_table (live): mapped=%" PRIu64 " pages (%.2f MiB), gpu_mapped=%" PRIu64
                      " pages (%.2f MiB; op0=%" PRIu64 " op2=%" PRIu64 "), cpu_only_op1=%" PRIu64 " pages (%.2f MiB)%s",
                      pt.total_mapped_pages, mib(pt.total_mapped_bytes()), pt.gpu_mapped_pages,
                      mib(pt.gpu_mapped_bytes()), pt.cpu_gpu_pages, pt.gpu_only_pages, pt.cpu_only_pages,
                      mib(pt.cpu_only_bytes()), ratio_buf);
        lines.emplace_back(buf);
    }

    std::snprintf(buf, sizeof buf,
                  "    stream.release_subpages: %" PRIu64 " calls (%.1f/s), %" PRIu64 " 4K pages (%.2f MiB, %" PRIu64
                  " B)",
                  s.release_calls, rate(s.release_calls), s.release_pages_4k, mib(s.release_bytes), s.release_bytes);
    lines.emplace_back(buf);
    if (std::string c = fmt_callers("release callers", s.release_callers); !c.empty())
        lines.push_back(std::move(c));
    if (s.small_slab_applied || s.small_slab_calls) {
        std::snprintf(buf, sizeof buf,
                      "    stream.release_small_slab: %" PRIu64 " calls (%.1f/s), %.2f MiB (%" PRIu64 " B)",
                      s.small_slab_calls, rate(s.small_slab_calls), mib(s.small_slab_bytes), s.small_slab_bytes);
        lines.emplace_back(buf);
    }

    std::snprintf(buf, sizeof buf,
                  "    stream.mip_residency: %" PRIu64 " calls (%.1f/s), %" PRIu64 " backing_swaps (%.2f MiB), %" PRIu64
                  " status_only (%.2f MiB), total %.2f MiB (%" PRIu64 " B)",
                  s.mip_calls, rate(s.mip_calls), s.mip_backing_swaps, mib(s.mip_swap_bytes), s.mip_status_only,
                  mib(s.mip_status_bytes), mib(s.mip_bytes), s.mip_bytes);
    lines.emplace_back(buf);

    std::snprintf(
        buf, sizeof buf,
        "    graphics.explicit_writeback: %" PRIu64 " calls (%.1f/s), %" PRIu64 " zero_size, %.2f MiB (%" PRIu64 " B)",
        s.writeback_calls, rate(s.writeback_calls), s.writeback_zero_size, mib(s.writeback_bytes), s.writeback_bytes);
    lines.emplace_back(buf);
    if (std::string c = fmt_callers("writeback callers", s.writeback_callers); !c.empty())
        lines.push_back(std::move(c));

    if (s.sw_decode_multi_applied || s.sw_decode_single_applied || s.sw_decode_calls) {
        std::snprintf(buf, sizeof buf, "    stream.sw_decode: %" PRIu64 " calls (%.1f/s), %.2f MiB (%" PRIu64 " B)",
                      s.sw_decode_calls, rate(s.sw_decode_calls), mib(s.sw_decode_bytes), s.sw_decode_bytes);
        lines.emplace_back(buf);
        if (std::string c = fmt_callers("sw_decode callers", s.sw_decode_callers); !c.empty())
            lines.push_back(std::move(c));
    }

    if (s.cpu_map_unmap_applied || s.cpu_map_unmap_calls || s.cpu_map_unmap_non_arena_skipped) {
        if (s.cpu_map_unmap_non_arena_skipped > 0) {
            std::snprintf(buf, sizeof buf,
                          "    stream.cpu_map_unmap: %" PRIu64 " calls (%.1f/s), %.2f MiB (%" PRIu64
                          " B), full_fallback(written_end=0): %" PRIu64 " calls (%.2f MiB), non_arena_skipped=%" PRIu64,
                          s.cpu_map_unmap_calls, rate(s.cpu_map_unmap_calls), mib(s.cpu_map_unmap_bytes),
                          s.cpu_map_unmap_bytes, s.cpu_map_unmap_full_fallback_calls,
                          mib(s.cpu_map_unmap_full_fallback_bytes), s.cpu_map_unmap_non_arena_skipped);
        } else {
            std::snprintf(buf, sizeof buf,
                          "    stream.cpu_map_unmap: %" PRIu64 " calls (%.1f/s), %.2f MiB (%" PRIu64
                          " B), full_fallback(written_end=0): %" PRIu64 " calls (%.2f MiB)",
                          s.cpu_map_unmap_calls, rate(s.cpu_map_unmap_calls), mib(s.cpu_map_unmap_bytes),
                          s.cpu_map_unmap_bytes, s.cpu_map_unmap_full_fallback_calls,
                          mib(s.cpu_map_unmap_full_fallback_bytes));
        }
        lines.emplace_back(buf);
        if (std::string c = fmt_cpu_map_unmap_callers(s.cpu_map_unmap_callers); !c.empty())
            lines.push_back(std::move(c));
    }

    if (s.cpu_map_track_applied && (s.cpu_map_outstanding_total > 0 || !s.cpu_map_outstanding.empty())) {
        std::snprintf(buf, sizeof buf,
                      "    stream.cpu_map_track (checking): %" PRIu64 " outstanding non-RO mappings across %zu callers",
                      s.cpu_map_outstanding_total, s.cpu_map_outstanding.size());
        lines.emplace_back(buf);
        std::string out = "    cpu_map outstanding callers: ";
        const size_t limit = std::min<size_t>(s.cpu_map_outstanding.size(), 10);
        for (size_t i = 0; i < limit; ++i) {
            const auto& c = s.cpu_map_outstanding[i];
            if (i)
                out += "; ";
            std::string name = describe_pc ? describe_pc(c.caller_pc) : "";
            char b[256];
            if (!name.empty()) {
                std::snprintf(b, sizeof b, "%s outstanding=%" PRIu64 " max_age=%" PRIu64 "f (maps=%" PRIu64 ")",
                              name.c_str(), c.outstanding, c.max_age_frames, c.maps);
            } else {
                std::snprintf(b, sizeof b,
                              "0x%" PRIx64 " outstanding=%" PRIu64 " max_age=%" PRIu64 "f (maps=%" PRIu64 ")",
                              c.caller_pc, c.outstanding, c.max_age_frames, c.maps);
            }
            out += b;
        }
        lines.push_back(std::move(out));
    }

    return lines;
}

} // namespace host::app
