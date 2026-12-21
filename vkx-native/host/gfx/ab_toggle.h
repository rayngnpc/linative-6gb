#pragma once
// In-run A/B toggle (perf-frametime): GFX_AB_TOGGLE=<frames> alternates phase A and phase B every <frames> frames
// (decided per recording from its frame number), so an experimental variant (split geometry today; any twin later)
// runs in phase B only and both phases see the same scene. Off (unset or 0): ab_phase_b() is always true, so a
// variant switched on by its own env runs everywhere as before. Each phase change is logged once:
//   "[gfx] ab toggle: phase B from frame N" / "phase A from frame N"
// so the analysis (bench/tools/g25ab.py) can assign GPU work to phases, leaving a margin around each switch.
#include <atomic>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace host::gfx {

inline uint32_t ab_toggle_frames() noexcept {
    static const uint32_t n = [] {
        const char* e = std::getenv("GFX_AB_TOGGLE");
        const long v = e ? std::strtol(e, nullptr, 10) : 0;
        return v > 0 && v < 1000000 ? uint32_t(v) : 0u;
    }();
    return n;
}

inline bool ab_phase_b(uint64_t frame) noexcept {
    const uint32_t n = ab_toggle_frames();
    if (!n)
        return true;
    const bool b = ((frame / n) & 1u) != 0;
    static std::atomic<int64_t> logged_period{-1};
    const int64_t period = int64_t(frame / n);
    int64_t prev = logged_period.load(std::memory_order_relaxed);
    if (period > prev && logged_period.compare_exchange_strong(prev, period, std::memory_order_relaxed))
        std::fprintf(stderr, "[gfx] ab toggle: phase %c from frame %llu\n", b ? 'B' : 'A',
                     static_cast<unsigned long long>(uint64_t(period) * n));
    return b;
}

// GFX_WAIT_AB=1 (perf-frametime gate 56): the A/B toggle applies to the async-wait narrowing (phase B narrowed,
// phase A vkx's own rules), split geometry runs in both phases, and its phase-A prologues carry the profile tag 0x5916
// so the analysis still finds phase B by its 0x5917 spans (tools/g25ab.py).
inline bool wait_ab() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_WAIT_AB");
        return e && *e == '1';
    }();
    return on;
}
// GFX_ARENA_AB=1 (perf-frametime gate 61): split geometry runs in both phases; phase A's zero-cut prologues take
// persistent slabs, phase B's the record arena; phase-A prologues are tagged 0x5916 as under GFX_WAIT_AB.
inline bool arena_ab() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_ARENA_AB");
        return e && *e == '1';
    }();
    return on;
}
// GFX_AUTO_AB=1 (perf-frametime gate 63): split geometry in both phases; automatic twins in phase B only.
inline bool auto_ab() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_AUTO_AB");
        return e && *e == '1';
    }();
    return on;
}
// GFX_NATPIX_AB=1 (perf-frametime gate 67, 5B): split geometry in both phases; split draws use their native pixel
// pairing (SplitTwin::native_copy) in phase B only. Without it the pairing (when built) is used in every frame.
inline bool natpix_ab() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_NATPIX_AB");
        return e && *e == '1';
    }();
    return on;
}
// Fail closed (gate 67, 5B stage 1): the native pairing's copy-mesh has no fallback body, so the first prologue that
// overflowed (an index run past its table, or groups past their pool) turns the pairing off for the rest of the run.
inline std::atomic<bool>& natpix_killed() noexcept {
    static std::atomic<bool> k{false};
    return k;
}
// Diagnostics (gate 68b): GFX_NATPIX_REST=0 skips the complement draw (groups without a record are then not drawn);
// GFX_NATPIX_ONLY=<mesh hash> builds the pairing for that mesh program's twins only.
inline bool natpix_rest() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_NATPIX_REST");
        return !(e && *e == '0');
    }();
    return on;
}
// GFX_NATPIX_V1LEAN=1 (gate 69 bisect): the pairing is the lean copy-mesh in v1 form (mode 2, word at 64) with the
// translated pixel shader: the split path without any native root form.
inline bool natpix_v1lean() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_NATPIX_V1LEAN");
        return e && *e == '1';
    }();
    return on;
}
inline uint64_t natpix_only() noexcept {
    static const uint64_t h = [] {
        const char* e = std::getenv("GFX_NATPIX_ONLY");
        return e && *e ? std::strtoull(e, nullptr, 16) : 0ull;
    }();
    return h;
}
inline uint64_t natpix_only_ps() noexcept { // GFX_NATPIX_ONLY_PS=<pixel hash> (gate 74 bisect): that pixel program only
    static const uint64_t h = [] {
        const char* e = std::getenv("GFX_NATPIX_ONLY_PS");
        return e && *e ? std::strtoull(e, nullptr, 16) : 0ull;
    }();
    return h;
}
inline std::atomic<uint64_t>& natpix_draws() noexcept { // split draws drawn through a native pairing
    static std::atomic<uint64_t> n{0};
    return n;
}
inline bool natpix_build_only() noexcept { // GFX_NATPIX_BUILD_ONLY=1 (gate 77): build the pairings, never draw with them
    static const bool on = [] {
        const char* e = std::getenv("GFX_NATPIX_BUILD_ONLY");
        return e && *e == '1';
    }();
    return on;
}
inline bool natpix_on(uint64_t frame) noexcept {
    return !natpix_build_only() && !natpix_killed().load(std::memory_order_relaxed) && (!natpix_ab() || ab_phase_b(frame));
}
// ---- M-b Phase 2a (perf-frametime gate 73): cross-list multi-queue segment offload ----
// GFX_MB=1: a compute-only pass the plan lists (GFX_MB_PLAN, lines "offload P [P...] join J") runs, inside its queue-0
// list, as its own compute-family segment forked onto the dedicated M-b compute queue; queue 0 joins it at the
// first segment of pass J (its first true consumer, from the access census), or at its batch's end. GFX_MB_AB=1:
// phase B only (GFX_AB_TOGGLE). Anything the plan does not list, or any non-dispatch work inside an offload pass,
// stays serial (fail closed).
struct MbPlan {
    bool loaded = false;
    uint8_t offload[65536 / 8] = {};
    uint8_t join[65536 / 8] = {};
    bool is_offload(uint16_t p) const noexcept { return (offload[p >> 3] >> (p & 7)) & 1u; }
    bool is_join(uint16_t p) const noexcept { return (join[p >> 3] >> (p & 7)) & 1u; }
};
inline const MbPlan& mb_plan() noexcept {
    static const MbPlan plan = [] {
        MbPlan p;
        const char* path = std::getenv("GFX_MB_PLAN");
        if (!path || !*path)
            return p;
        FILE* f = std::fopen(path, "r");
        if (!f)
            return p;
        char line[1024];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#')
                continue; // a comment line
            bool joins = false;
            for (char* tok = std::strtok(line, " \t\r\n"); tok; tok = std::strtok(nullptr, " \t\r\n")) {
                if (!std::strcmp(tok, "offload")) {
                    joins = false;
                    continue;
                }
                if (!std::strcmp(tok, "join")) {
                    joins = true;
                    continue;
                }
                char* end = nullptr;
                const long v = std::strtol(tok, &end, 10);
                if (end == tok || *end != '\0' || v < 0 || v > 0xFFFE)
                    continue; // only plain pass numbers
                uint8_t* bits = joins ? p.join : p.offload;
                bits[v >> 3] |= uint8_t(1u << (v & 7));
                p.loaded = true;
            }
        }
        std::fclose(f);
        return p;
    }();
    return plan;
}
inline bool mb_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_MB");
        return e && *e == '1' && mb_plan().loaded;
    }();
    return on;
}
inline bool mb_ab() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_MB_AB");
        return e && *e == '1';
    }();
    return on;
}
inline bool mb_on(uint64_t frame) noexcept { return mb_enabled() && (!mb_ab() || ab_phase_b(frame)); }
// ---- M-b Phase 3 (perf-frametime gate 77): GFX_MB_P3=1: the game's frame flag published from its own idle compute
// queue (not behind queue 0's previous frame), DLSS evaluated on the M-b compute queue (fork/join). GFX_MB_P3_AB=1:
// phase B only.
inline bool mb_p3_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_MB_P3");
        return e && *e == '1';
    }();
    return on;
}
inline bool mb_p3_on(uint64_t frame) noexcept {
    static const bool ab = [] {
        const char* e = std::getenv("GFX_MB_P3_AB");
        return e && *e == '1';
    }();
    return mb_p3_enabled() && (!ab || ab_phase_b(frame));
}
// gate 79 (GFX_P3_HOLE=1, with GFX_MB_P3=1): Full Phase 3. Frame N's DLSS joins queue 0 only when frame N's held tail
// is released; frame N+1's queue-0 work up to the list carrying pass GFX_P3_STOP (40) runs in the DLSS hole first.
inline bool p3_hole_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("GFX_P3_HOLE");
        return e && *e == '1';
    }();
    return on && mb_p3_enabled();
}
inline uint64_t p3_env_u64(const char* name, uint64_t dflt) noexcept {
    const char* e = std::getenv(name);
    return (e && *e) ? std::strtoull(e, nullptr, 0) : dflt;
}
inline uint32_t p3_stop_pass() noexcept {
    static const uint32_t v = uint32_t(p3_env_u64("GFX_P3_STOP", 0));
    return v;
}
inline uint32_t p3_max_items() noexcept {
    static const uint32_t v = uint32_t(p3_env_u64("GFX_P3_MAX_ITEMS", 24));
    return v;
}
inline uint64_t p3_hold_max_ns() noexcept {
    static const uint64_t v = p3_env_u64("GFX_P3_HOLD_US", 40000) * 1000ull;
    return v;
}
// Frame N's tail lists that may run ahead of the DLSS evaluate (census: no edge either way with the DLSS evaluate and
// the tail lists before them): GFX_P3_HOIST, comma-separated pass ids (default 156).
inline const uint64_t* p3_hoist_mask() noexcept {
    static const struct M {
        uint64_t m[4]{};
        M() {
            const char* e = std::getenv("GFX_P3_HOIST");
            std::string s = e ? e : "156";
            size_t i = 0;
            while (i < s.size()) {
                const size_t j = s.find(',', i);
                const std::string t = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
                if (!t.empty() && t.find_first_not_of("0123456789") == std::string::npos) {
                    const unsigned long p = std::strtoul(t.c_str(), nullptr, 10);
                    if (p < 256)
                        m[p >> 6] |= 1ull << (p & 63);
                }
                if (j == std::string::npos)
                    break;
                i = j + 1;
            }
        }
    } mask;
    return mask.m;
}
inline bool split_both_phases() noexcept {
    return wait_ab() || arena_ab() || auto_ab() || natpix_ab() || mb_ab() || std::getenv("GFX_MB_P3_AB");
}
inline bool auto_twins_on(uint64_t frame) noexcept { return !auto_ab() || ab_phase_b(frame); }
inline bool split_phase_on(uint64_t frame) noexcept { return ab_phase_b(frame) || split_both_phases(); }

} // namespace host::gfx
