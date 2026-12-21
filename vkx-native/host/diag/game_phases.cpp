// The game's frame phases: the host tags (game threads), the present table (submit thread) and the ring reader (the
// timeline writer's ledger hook). game_phases.h says what each is; areas/graphics/frame-trace-ring.md the game facts.
#include "diag/game_phases.h"
#include "os/thread.h"

#include "diag/diag.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace diag::phases {

namespace {

// ---------------------------------------------------------------- the game's addresses (preferred base 0x140000000)
constexpr uint64_t kRingVa = 0x1475de4b0;          // gfx_frame_trace_ring (read: 0x140a1c2ae)
constexpr uint64_t kTraceEnabledVa = 0x1475dedc0;  // gfx_frame_trace_enabled (read: 0x140a1c29e, set 0x145b3a086)
constexpr uint64_t kPresentFrameVa = 0x1475e0e20;  // gfx_present_record+0x48 (read: 0x1424824ce, phase 6's id)
constexpr uint64_t kQpcSyncStartRet = 0x1423cf6e0; // after `call [QueryPerformanceCounter]` at 0x1423cf6da (read)
constexpr uint64_t kPeekRenderRet = 0x1424847d8;   // after `call r14` (PeekMessageA) at 0x1424847d5 (read)
constexpr uint64_t kSleep0FenceRet = 0x144fb0c27;  // after `call 0x144fb0e90` (xor ecx,ecx; jmp [Sleep]) (read)

// Record qwords (read: gfxFrameTrace_Mark 0x140a1c2dd stores phase k at +0x28 + 8k; pacing 0x1409ef125/18d).
enum Q : unsigned { kId = 0, kToken = 1, kPhase0 = 5, kPacingStart = 16, kPacingEnd = 17 };
constexpr unsigned kQwords = kRecordBytes / 8;
// The qword at +0x20 holds two fields (read: begin_record 0x141df4e52 stores the dword pacing mode at +0x20,
// 0x141df4e57 the byte driver mode at +0x24): the driver mode is its byte 4, not its low byte (the pacing mode).
constexpr uint64_t kModesOffset = 0x20;
uint32_t pacing_mode(const uint64_t* r) {
    return uint32_t(r[kModesOffset / 8]);
}
uint8_t driver_mode(const uint64_t* r) {
    return uint8_t(r[kModesOffset / 8] >> 32);
}
constexpr unsigned phase(unsigned k) {
    return kPhase0 + k;
}

uint32_t tid() {
    static thread_local uint32_t t = 0;
    if (!t)
        t = host::os::thread_id();
    return t;
}

// ---------------------------------------------------------------- the tables (each one writer thread)
Sites g_sites;
std::atomic<uint32_t> g_main_tid{0}, g_render_tid{0}, g_submit_tid{0};
std::atomic<uint64_t> g_merge_ticks{0}; // tag runs closer than this merge (1 ms)

// The main thread's sync waits: one pair per call of renderThread_SyncFrame.
struct SyncPair {
    std::atomic<uint64_t> start{0}, end{0};
};
constexpr uint32_t kSyncPairs = 32;
SyncPair g_sync[kSyncPairs];
std::atomic<uint32_t> g_sync_head{0};

// The render thread's tags as runs of one kind (a PeekMessage loop, a fence loop's Sleep(0)s).
enum RunKind : uint32_t { kNone = 0, kPeek = 1, kWait = 2 };
struct Run {
    std::atomic<uint32_t> kind{kNone};
    std::atomic<uint32_t> n{0};
    std::atomic<uint64_t> first{0}, last{0};
};
constexpr uint32_t kRuns = 64;
Run g_runs[kRuns];
std::atomic<uint32_t> g_run_head{0};
thread_local bool t_render = false;

// PresentX per ledger frame, and the fence publishes the GPU path reports.
struct Present {
    std::atomic<uint64_t> frame{0}, token{0}, game{0}, entry{0};
};
constexpr uint32_t kPresents = 32;
Present g_presents[kPresents];
struct Fence {
    std::atomic<uint64_t> frame{0}, tsc{0};
};
Fence g_fences[kPresents];

// ---------------------------------------------------------------- the ledger's columns (design: reserved names)
struct Columns {
    uint32_t game_frame, ok, preupdate, sim, main_wait, handoff, render_start, render_record, render_submit,
        render_wait_gpu, submit_pickup, flip_wait, presentx, fence_resume;
};
Columns g_col{};

// ---------------------------------------------------------------- the reader's state (writer thread)
struct Counters {
#define DIAG_PHASE_ATOMIC(name) std::atomic<uint64_t> name{0};
    DIAG_PHASE_COUNTERS(DIAG_PHASE_ATOMIC)
#undef DIAG_PHASE_ATOMIC
};
Counters g_n;
uint64_t g_pending = 0; // the ledger frame whose record the next present's hook reads
bool g_said_off = false;

void bump(std::atomic<uint64_t>& c) {
    c.fetch_add(1, std::memory_order_relaxed);
}

int64_t us(uint64_t from, uint64_t to) {
    const int64_t d = int64_t(to - from);
    const int64_t hz = int64_t(tl::tsc_hz());
    return d >= 0 ? (d * 1000000 + hz / 2) / hz : -((-d * 1000000 + hz / 2) / hz);
}

uint64_t load_u64(uint64_t va) {
    return __atomic_load_n(reinterpret_cast<const uint64_t*>(va), __ATOMIC_RELAXED);
}

std::atomic<detail::Load> g_load{nullptr};

// Two equal copies of the record (the game may rewrite it while we read: begin_record clears it for id + 16).
bool read_record(uint64_t va, uint64_t* out) {
    const detail::Load test_load = g_load.load(std::memory_order_relaxed);
    auto ld = [test_load](uint64_t a) { return test_load ? test_load(a) : load_u64(a); };
    uint64_t again[kQwords];
    for (int attempt = 0; attempt < 4; ++attempt) {
        for (unsigned i = 0; i < kQwords; ++i)
            out[i] = ld(va + 8 * i);
        for (unsigned i = 0; i < kQwords; ++i)
            again[i] = ld(va + 8 * i);
        if (std::equal(out, out + kQwords, again))
            return true;
    }
    return false;
}

const Present* find_present(uint64_t ledger_frame) {
    const Present& p = g_presents[ledger_frame % kPresents];
    return p.frame.load(std::memory_order_acquire) == ledger_frame ? &p : nullptr;
}

// The fence publish of the present that showed game frame `game` (the render thread's retire wait of the next frame).
uint64_t fence_of_game_frame(uint64_t game) {
    for (const Present& p : g_presents) {
        const uint64_t f = p.frame.load(std::memory_order_acquire);
        if (!f || p.game.load(std::memory_order_relaxed) != game)
            continue;
        const Fence& x = g_fences[f % kPresents];
        if (x.frame.load(std::memory_order_acquire) == f)
            return x.tsc.load(std::memory_order_relaxed);
    }
    return 0;
}

struct Tags {
    uint64_t sync_start = 0, sync_end = 0; // main
    uint64_t peek_last = 0;                // render: recording done
    uint64_t wait_first = 0;               // render: the first fence-loop Sleep(0) after recording
    uint32_t waits = 0;
};

Tags find_tags(uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4) {
    Tags t;
    if (p1 && p2)
        for (const SyncPair& s : g_sync) {
            const uint64_t a = s.start.load(std::memory_order_relaxed), b = s.end.load(std::memory_order_relaxed);
            if (a > p1 && a <= b && b <= p2) {
                t.sync_start = a;
                t.sync_end = b;
                break;
            }
        }
    if (!p3 || !p4)
        return t;
    struct Copy {
        uint32_t kind, n;
        uint64_t first, last;
    } runs[kRuns];
    for (uint32_t i = 0; i < kRuns; ++i)
        runs[i] = {g_runs[i].kind.load(std::memory_order_acquire), g_runs[i].n.load(std::memory_order_relaxed),
                   g_runs[i].first.load(std::memory_order_relaxed), g_runs[i].last.load(std::memory_order_relaxed)};
    for (const Copy& r : runs)
        if (r.kind == kPeek && r.first >= p3 && r.last <= p4)
            t.peek_last = std::max(t.peek_last, r.last);
    if (!t.peek_last)
        return t;
    for (const Copy& r : runs)
        if (r.kind == kWait && r.first >= t.peek_last && r.last <= p4) {
            t.wait_first = t.wait_first ? std::min(t.wait_first, r.first) : r.first;
            t.waits += r.n;
        }
    return t;
}

// A zone on a game thread's track (zones need both ends, in order).
void zone(tl::Site& s, uint32_t on, uint64_t t0, uint64_t t1, uint64_t game) {
    if (t0 && t1 && t0 <= t1)
        tl::on_thread(s, on, t0, t1 == t0 ? t0 + 1 : t1, uint32_t(game));
}
#define PHASE_SITE(var, name) TL_SITE(var, game, name, none)

void emit_zones(const uint64_t* r, uint64_t game, bool main_driven, const Tags& t, const Present& p) {
    if (!tl::enabled(tl::Ch::game))
        return;
    const uint32_t main = g_main_tid.load(std::memory_order_relaxed),
                   render = g_render_tid.load(std::memory_order_relaxed),
                   submit = g_submit_tid.load(std::memory_order_relaxed);
    PHASE_SITE(pacing, "g.pacing");
    PHASE_SITE(input, "g.input_sample");
    PHASE_SITE(preupdate, "g.preupdate");
    PHASE_SITE(update, "g.update");
    PHASE_SITE(simulate, "g.simulate");
    PHASE_SITE(wait_render, "g.main_wait_render");
    PHASE_SITE(handoff, "g.handoff");
    PHASE_SITE(render_frame, "g.render");
    PHASE_SITE(record, "g.render_record");
    PHASE_SITE(submit_end, "g.render_submit");
    PHASE_SITE(wait_gpu, "g.render_wait_gpu");
    PHASE_SITE(flip, "g.flip_wait");
    PHASE_SITE(presentx, "g.presentx");
    const uint64_t p1 = r[phase(1)], p2 = r[phase(2)], p3 = r[phase(3)], p4 = r[phase(4)], p5 = r[phase(5)],
                   p6 = r[phase(6)], entry = p.entry.load(std::memory_order_relaxed);
    zone(pacing, main_driven ? main : render, r[kPacingStart], r[kPacingEnd], game);
    if (r[phase(0)])
        tl::on_thread(input, main, r[phase(0)], 0, uint32_t(game));
    if (main_driven) {
        zone(preupdate, main, r[kPacingEnd], p1, game);
        if (t.sync_start) {
            zone(simulate, main, p1, t.sync_start, game);
            zone(wait_render, main, t.sync_start, t.sync_end, game);
            zone(handoff, main, t.sync_end, p2, game);
        } else {
            zone(update, main, p1, p2, game);
        }
    }
    if (t.peek_last) {
        zone(record, render, p3, t.peek_last, game);
        zone(submit_end, render, t.peek_last, t.wait_first ? t.wait_first : p4, game);
        if (t.wait_first)
            zone(wait_gpu, render, t.wait_first, p4, game);
    } else {
        zone(render_frame, render, p3, p4, game);
    }
    zone(flip, submit, p5, entry, game);
    zone(presentx, submit, entry, p6, game);
}

// The order the reading of the ring expects (areas/graphics/frame-trace-ring.md): counted, the first ones reported.
void check_order(const uint64_t* r, uint64_t frame, uint64_t game, bool main_driven) {
    struct Pair {
        const char* why;
        uint64_t a, b;
        bool or_equal;
        bool a_optional; // the pacing stamps: absent is not an order
    };
    const uint64_t p88 = r[kPacingEnd];
    const Pair main_pairs[] = {{"p88<p30", p88, r[phase(1)], false, true},
                               {"p30<p38", r[phase(1)], r[phase(2)], false, false},
                               {"p38<=p40", r[phase(2)], r[phase(3)], true, false}};
    const Pair render_pairs[] = {{"p88<=p40", p88, r[phase(3)], true, true}};
    const Pair both[] = {{"p40<p48", r[phase(3)], r[phase(4)], false, false},
                         {"p50<p58", r[phase(5)], r[phase(6)], false, false}};
    auto test = [&](const Pair& c) {
        if (c.a_optional && !c.a)
            return;
        if (c.a && c.b && (c.or_equal ? c.a <= c.b : c.a < c.b))
            return;
        bump(g_n.order);
        DIAG(perf_phase_order, "why=%s frame=%llu game_frame=%llu a=%llu b=%llu b_minus_a_us=%lld", c.why,
             (unsigned long long)frame, (unsigned long long)game, (unsigned long long)c.a, (unsigned long long)c.b,
             (long long)(c.a && c.b ? us(c.a, c.b) : 0));
    };
    if (main_driven)
        for (const Pair& c : main_pairs)
            test(c);
    else
        for (const Pair& c : render_pairs)
            test(c);
    for (const Pair& c : both)
        test(c);
}

void set(uint64_t frame, uint32_t column, uint64_t from, uint64_t to) {
    if (from && to)
        tl::ledger_set(frame, column, us(from, to));
}

// Present `frame`'s record: validated, its columns set, its zones emitted.
void read_frame(uint64_t frame) {
    bump(g_n.frames);
    const Present* p = find_present(frame);
    if (!p) {
        bump(g_n.no_present);
        DIAG(perf_phase_record, "why=no_present frame=%llu", (unsigned long long)frame);
        tl::ledger_set(frame, g_col.ok, 0);
        return;
    }
    if (!g_sites.trace_enabled || *reinterpret_cast<const volatile uint8_t*>(g_sites.trace_enabled) == 0) {
        bump(g_n.off);
        if (!g_said_off) {
            g_said_off = true;
            DIAG(perf_phases_off, "frame=%llu", (unsigned long long)frame);
        }
        tl::ledger_set(frame, g_col.ok, 0);
        return;
    }
    const uint64_t game = p->game.load(std::memory_order_relaxed), token = p->token.load(std::memory_order_relaxed);
    if (game == ~0ull) { // a present of no traced frame (the record's id -1: 0x145b3a070 marks every record so)
        bump(g_n.unframed);
        tl::ledger_set(frame, g_col.ok, 0);
        return;
    }
    uint64_t r[kQwords];
    const char* why = nullptr;
    if (!read_record(g_sites.ring + (game % kRecords) * kRecordBytes, r)) {
        bump(g_n.torn);
        why = "torn";
    } else if (r[kId] != game) {
        bump(g_n.id_mismatch);
        why = "id_mismatch";
    } else if (r[kToken] != token && r[kToken] != 0) {
        bump(g_n.token_mismatch);
        why = "token_mismatch";
    } else if (driver_mode(r) > 1) {
        bump(g_n.bad_mode);
        why = "driver_mode";
    }
    if (why) {
        // Where the token is instead (a wrong frame id source shows here as another record holding it).
        uint64_t holder = ~0ull;
        for (uint64_t i = 0; token && i < kRecords; ++i)
            if (load_u64(g_sites.ring + i * kRecordBytes + 8) == token)
                holder = load_u64(g_sites.ring + i * kRecordBytes);
        DIAG(perf_phase_record,
             "why=%s frame=%llu game_frame=%llu record_id=%llu token=%llu record_token=%llu "
             "token_in_record=%lld driver_mode=%u pacing_mode=%u",
             why, (unsigned long long)frame, (unsigned long long)game, (unsigned long long)r[kId],
             (unsigned long long)token, (unsigned long long)r[kToken], (long long)holder, driver_mode(r),
             pacing_mode(r));
        tl::ledger_set(frame, g_col.ok, 0);
        return;
    }
    // A token of 0: the submit thread stored this frame's token in another record. One frame-begin record
    // (0x1475e0e28) carries the render id the submit thread stores the token under (0x142482464..0x142482487); when
    // BeginRender rewrites it for the next frame before the submit thread takes it, this frame's +0x08 stays 0
    // (inferred). The id still names the frame: accepted.
    if (r[kToken] == 0)
        bump(g_n.token_unset);
    const bool main_driven = driver_mode(r) == 1; // 1 main-driven (main begins records), 0 render-driven (loading)
    bump(main_driven ? g_n.ok : g_n.render_driven);
    if (r[phase(0)])
        bump(g_n.phase0);
    tl::ledger_set(frame, g_col.game_frame, int64_t(game));
    tl::ledger_set(frame, g_col.ok, main_driven ? 1 : 2);
    check_order(r, frame, game, main_driven);
    const uint64_t p1 = r[phase(1)], p2 = r[phase(2)], p3 = r[phase(3)], p4 = r[phase(4)], p5 = r[phase(5)],
                   p6 = r[phase(6)], entry = p->entry.load(std::memory_order_relaxed);
    const Tags t = find_tags(main_driven ? p1 : 0, main_driven ? p2 : 0, p3, p4);
    if (main_driven) {
        set(frame, g_col.preupdate, r[kPacingEnd], p1);
        set(frame, g_col.render_start, p2, p3);
        if (t.sync_start) {
            bump(g_n.sync_tagged);
            set(frame, g_col.sim, p1, t.sync_start);
            set(frame, g_col.main_wait, t.sync_start, t.sync_end);
            set(frame, g_col.handoff, t.sync_end, p2);
        }
    }
    if (t.peek_last) {
        bump(g_n.render_tagged);
        set(frame, g_col.render_record, p3, t.peek_last);
        set(frame, g_col.render_submit, t.peek_last, t.wait_first ? t.wait_first : p4);
        tl::ledger_set(frame, g_col.render_wait_gpu, t.wait_first ? us(t.wait_first, p4) : 0);
        set(frame, g_col.submit_pickup, t.peek_last, p5);
        if (t.wait_first)
            bump(g_n.fence_waits);
        // The fence of the previous game frame's present (the retire wait), published at `pub`.
        if (const uint64_t pub = fence_of_game_frame(game - 1); pub && pub <= p4) {
            bump(g_n.fence_joined);
            tl::ledger_set(frame, g_col.fence_resume, t.wait_first ? us(std::max(pub, t.wait_first), p4) : 0);
        }
    }
    set(frame, g_col.flip_wait, p5, entry);
    set(frame, g_col.presentx, entry, p6);
    emit_zones(r, game, main_driven, t, *p);
}

void ledger_hook(uint64_t frame, uint64_t, bool final) {
    if (final) {
        const Stats s = stats();
        char text[768];
        size_t at = 0;
#define DIAG_PHASE_TEXT(name)                                                                                          \
    if (at < sizeof text)                                                                                              \
        at += size_t(std::snprintf(text + at, sizeof text - at, "%s" #name "=%llu", at ? " " : "",                     \
                                   (unsigned long long)s.name));
        DIAG_PHASE_COUNTERS(DIAG_PHASE_TEXT)
#undef DIAG_PHASE_TEXT
        if (s.frames)
            DIAG(perf_phases, "%s", text);
        g_pending = 0;
        return;
    }
    if (g_pending && g_pending < frame)
        read_frame(g_pending);
    g_pending = frame;
}

} // namespace

Sites game_sites(uint64_t d) {
    Sites s;
    s.ring = kRingVa + d;
    s.trace_enabled = kTraceEnabledVa + d;
    s.present_frame = kPresentFrameVa + d;
    s.qpc_sync_start = kQpcSyncStartRet + d;
    s.peek_render = kPeekRenderRet + d;
    s.sleep0_fence = kSleep0FenceRet + d;
    return s;
}

void install(const Sites& s) {
    g_sites = s;
    g_merge_ticks.store(tl::tsc_hz() / 1000, std::memory_order_relaxed);
    g_col = {tl::ledger_column("game_frame"),
             tl::ledger_column("g_phase_ok", true),
             tl::ledger_column("g_preupdate_us"),
             tl::ledger_column("g_sim_us"),
             tl::ledger_column("g_main_wait_render_us"),
             tl::ledger_column("g_handoff_us"),
             tl::ledger_column("g_render_start_us"),
             tl::ledger_column("g_render_record_us"),
             tl::ledger_column("g_render_submit_us"),
             tl::ledger_column("g_render_wait_gpu_us"),
             tl::ledger_column("g_submit_pickup_us"),
             tl::ledger_column("g_flip_wait_us"),
             tl::ledger_column("g_presentx_us"),
             tl::ledger_column("h_fence_to_render_resume_us")};
    tl::add_ledger_hook(&ledger_hook);
    detail::g_qpc_site.store(s.qpc_sync_start ? s.qpc_sync_start : ~0ull, std::memory_order_relaxed);
    detail::g_peek_site.store(s.peek_render ? s.peek_render : ~0ull, std::memory_order_relaxed);
    detail::g_sleep0_site.store(s.sleep0_fence ? s.sleep0_fence : ~0ull, std::memory_order_relaxed);
}

void uninstall() {
    detail::g_qpc_site.store(~0ull);
    detail::g_peek_site.store(~0ull);
    detail::g_sleep0_site.store(~0ull);
    tl::remove_ledger_hook(&ledger_hook);
    g_sites = {};
    for (auto& x : g_sync)
        x.start = x.end = 0;
    for (auto& x : g_runs) {
        x.kind = kNone;
        x.n = 0;
        x.first = x.last = 0;
    }
    for (auto& x : g_presents)
        x.frame = 0;
    for (auto& x : g_fences)
        x.frame = 0;
    g_sync_head = 0;
    g_run_head = 0;
    g_main_tid = g_render_tid = g_submit_tid = 0;
    g_pending = 0;
    g_said_off = false;
#define DIAG_PHASE_RESET(name) g_n.name.store(0);
    DIAG_PHASE_COUNTERS(DIAG_PHASE_RESET)
#undef DIAG_PHASE_RESET
}

namespace detail {

void set_load(Load fn) {
    g_load.store(fn);
}

__attribute__((ms_abi)) void sync_qpc(uint64_t ret, uint64_t value) {
    const uint64_t start = g_qpc_site.load(std::memory_order_relaxed);
    const uint32_t h = g_sync_head.load(std::memory_order_relaxed);
    SyncPair& s = g_sync[h % kSyncPairs];
    bump(g_n.sync_hits); // joined to a frame or not: tells a tag that never fires from one that never joins
    if (ret == start) {
        s.end.store(0, std::memory_order_relaxed);
        s.start.store(value, std::memory_order_release);
        g_main_tid.store(tid(), std::memory_order_relaxed);
    } else if (ret == start + kSyncEndOffset && s.start.load(std::memory_order_relaxed)) {
        s.end.store(value, std::memory_order_release);
        g_sync_head.store(h + 1, std::memory_order_release);
    }
}

namespace {
void render_run(RunKind kind, uint64_t t) {
    const uint32_t h = g_run_head.load(std::memory_order_relaxed);
    Run& cur = g_runs[h % kRuns];
    if (cur.kind.load(std::memory_order_relaxed) == kind &&
        t - cur.last.load(std::memory_order_relaxed) < g_merge_ticks.load(std::memory_order_relaxed)) {
        cur.last.store(t, std::memory_order_relaxed);
        cur.n.store(cur.n.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        return;
    }
    Run& next = g_runs[(h + 1) % kRuns];
    next.kind.store(kNone, std::memory_order_relaxed);
    next.first.store(t, std::memory_order_relaxed);
    next.last.store(t, std::memory_order_relaxed);
    next.n.store(1, std::memory_order_relaxed);
    next.kind.store(kind, std::memory_order_release);
    g_run_head.store(h + 1, std::memory_order_release);
}
} // namespace

__attribute__((ms_abi)) void render_peek(uint64_t tsc) {
    if (!t_render) {
        t_render = true;
        g_render_tid.store(tid(), std::memory_order_relaxed);
    }
    bump(g_n.peek_hits);
    render_run(kPeek, tsc);
}

__attribute__((ms_abi)) void render_sleep0(uint64_t tsc) {
    if (!t_render) // the fence loop serves every thread's submission waits; the render thread's are the retire waits
        return;
    bump(g_n.wait_hits);
    render_run(kWait, tsc);
}

} // namespace detail

__attribute__((ms_abi)) int32_t qpc_tag(uint64_t ret, uint64_t value) {
    detail::sync_qpc(ret, value);
    return 1;
}

PresentMark capture_present() {
    PresentMark m{};
    if (!g_sites.present_frame)
        return m;
    m.game_frame = load_u64(g_sites.present_frame);
    m.submit_tid = tid();
    m.valid = true;
    return m;
}

void on_present(uint64_t ledger_frame, uint64_t token, uint64_t entry_tsc, const PresentMark& mark) {
    if (!ledger_frame || !mark.valid)
        return;
    Present& p = g_presents[ledger_frame % kPresents];
    p.frame.store(0, std::memory_order_relaxed);
    p.token.store(token, std::memory_order_relaxed);
    p.game.store(mark.game_frame, std::memory_order_relaxed);
    p.entry.store(entry_tsc, std::memory_order_relaxed);
    p.frame.store(ledger_frame, std::memory_order_release);
    g_submit_tid.store(mark.submit_tid, std::memory_order_relaxed);
}

void on_present(uint64_t ledger_frame, uint64_t token, uint64_t entry_tsc) {
    on_present(ledger_frame, token, entry_tsc, capture_present());
}

void fence_published(uint64_t ledger_frame, uint64_t tsc) {
    Fence& f = g_fences[ledger_frame % kPresents];
    f.frame.store(0, std::memory_order_relaxed);
    f.tsc.store(tsc, std::memory_order_relaxed);
    f.frame.store(ledger_frame, std::memory_order_release);
}

Stats stats() {
    Stats s{};
#define DIAG_PHASE_LOAD(name) s.name = g_n.name.load(std::memory_order_relaxed);
    DIAG_PHASE_COUNTERS(DIAG_PHASE_LOAD)
#undef DIAG_PHASE_LOAD
    return s;
}

} // namespace diag::phases
