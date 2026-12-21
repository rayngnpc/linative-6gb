#pragma once

// The game's frame phases in the per-present ledger and the timeline (README.md "Game frame phases"; the game facts:
// areas/graphics/frame-trace-ring.md).
//
// The game stamps its own frames: gfx_frame_trace_ring (16 records of 0x90 bytes, by game frame id & 15) holds a
// QueryPerformanceCounter value (= rdtscp = the timeline's clock) per phase: main update start, hand-off to render,
// BeginRender, render frame end, present start, PresentX returned, and the pacing wait before the update. Three
// host tags fill what the ring lacks, each a return-address compare at a Win32 import:
//   qpc_tag    QueryPerformanceCounter: the main thread's render sync wait (start and end, renderThread_SyncFrame)
//   on_peek    PeekMessageA in grcDevice_PreparePresent: marks the render thread; its last call ends recording
//   on_sleep0  Sleep(0) of the fence MWAITX loop on the render thread: it is waiting for the GPU to retire a frame
// and one gfx call, on_present (PresentX: the ledger's frame, the game's frame id and token, PresentX's entry).
//
// The ledger hook (writer thread) reads the record of present F-1 when present F's row is snapshotted: every stamp
// of F-1 is in by then (phase 6 follows PresentX's return, before the submit thread's next PresentX), and the record
// lives 16 game frames. It validates the record (id and token against PresentX's, a stable copy), checks the
// stamps' order, and sets the reserved columns and timeline zones on the game threads' tracks. No guest memory is
// read on a game thread but the present record's frame id (one load per PresentX).
#include "diag/timeline.h"

#include <atomic>
#include <cstdint>

namespace diag::phases {

// Where the game keeps what the reader reads, as mapped (exe delta added). Tests point these at their own memory.
struct Sites {
    uint64_t ring = 0;           // gfx_frame_trace_ring 0x1475de4b0: 16 x 0x90
    uint64_t trace_enabled = 0;  // gfx_frame_trace_enabled 0x1475dedc0 (u8)
    uint64_t present_frame = 0;  // gfx_present_record+0x48 0x1475e0e20: the frame id PresentX presents (u64)
    uint64_t qpc_sync_start = 0; // return of QPC at 0x1423cf6da (render sync wait start): 0x1423cf6e0
    uint64_t peek_render = 0;    // return of PeekMessageA at 0x1424847d5 (render thread, end of recording)
    uint64_t sleep0_fence = 0;   // return of the Sleep(0) at 0x144fb0c22 (fence MWAITX loop; tail jump 0x144fb0e92)
};
// The game's sites moved by the executable's load delta.
Sites game_sites(uint64_t exe_delta);
// The sync wait's end QPC returns this far after its start's: 0x1423cf76b - 0x1423cf6e0.
constexpr uint64_t kSyncEndOffset = 0x8b;
// Ring record layout (read: gfxFrameTrace_BeginRecord 0x141df4dc0, gfxFrameTrace_Mark 0x140a1c290).
constexpr uint64_t kRecords = 16, kRecordBytes = 0x90;

// Arms the tags and the reader, registers the ledger columns (before the first row: at start-up) and the ledger
// hook. Again: new sites. uninstall: tags off, the hook removed, the tables cleared (tests).
void install(const Sites& s);
void uninstall();

namespace detail {
inline constinit std::atomic<uint64_t> g_qpc_site{~0ull};
inline constinit std::atomic<uint64_t> g_peek_site{~0ull};
inline constinit std::atomic<uint64_t> g_sleep0_site{~0ull};
// ms_abi: the Win32 imports that call these are ms_abi, where a SysV call spills xmm6-15.
__attribute__((ms_abi)) void sync_qpc(uint64_t ret, uint64_t value);
// How the reader loads a record's qwords (tests: a record the game rewrites while it is read); nullptr: plain loads.
using Load = uint64_t (*)(uint64_t va);
void set_load(Load fn);
__attribute__((ms_abi)) void render_peek(uint64_t tsc);
__attribute__((ms_abi)) void render_sleep0(uint64_t tsc);
} // namespace detail

// w32_QueryPerformanceCounter, ret the game's return address: one of the two tagged calls? A load, a subtract, a
// compare and a branch. Then qpc_tag(ret, value) as a tail call (`return qpc_tag(...)`): a call that needs a frame
// there would cost every QPC a full ms_abi prologue (45 instructions instead of 13), taken or not.
inline bool qpc_tagged(uint64_t ret) {
    return __builtin_expect(ret - detail::g_qpc_site.load(std::memory_order_relaxed) <= kSyncEndOffset, 0);
}
// Records the tag; returns 1 (QueryPerformanceCounter's result).
__attribute__((ms_abi)) int32_t qpc_tag(uint64_t ret, uint64_t value);
// w32_PeekMessageA.
inline void on_peek(uint64_t ret) {
    if (__builtin_expect(ret == detail::g_peek_site.load(std::memory_order_relaxed), 0))
        detail::render_peek(tl::now());
}
// w32_Sleep(0).
inline void on_sleep0(uint64_t ret) {
    if (__builtin_expect(ret == detail::g_sleep0_site.load(std::memory_order_relaxed), 0))
        detail::render_sleep0(tl::now());
}
// Blocking GPU-fence wait hook (replacing the Sleep(0) at 0x144fb0c22 in sysIpc_WaitValueMwaitx): tags the render
// thread's retire wait so g_render_wait_gpu_us and h_fence_to_render_resume_us stay continuous across the hook.
inline void on_fence_wait() {
    if (__builtin_expect(detail::g_sleep0_site.load(std::memory_order_relaxed) != ~0ull, 0))
        detail::render_sleep0(tl::now());
}

// Enqueue-time snapshot of frame-N guest state read on the game's submit thread before PresentX returns.
struct PresentMark {
    uint64_t game_frame = 0;
    uint32_t submit_tid = 0;
    bool valid = false;
};
PresentMark capture_present();

// PresentX, after the present (submit thread): the ledger frame it got (0: none), the plane's token, PresentX's
// entry (tsc). The overload taking a captured PresentMark lets an async present worker publish the mark only once
// acquisition succeeds, using the game frame id and submit TID captured at enqueue.
void on_present(uint64_t ledger_frame, uint64_t token, uint64_t entry_tsc);
void on_present(uint64_t ledger_frame, uint64_t token, uint64_t entry_tsc, const PresentMark& mark);

// The fence word the render thread waits on for present ledger_frame (its retire wait in the next frame) was
// published at tsc. Owner: the GPU completion path (h_gpu_done_to_fence_us measures the same publish); the reader
// joins it to h_fence_to_render_resume_us.
void fence_published(uint64_t ledger_frame, uint64_t tsc);

// The reader's and the tags' counts (perf.phases at the end of the run, in this order).
#define DIAG_PHASE_COUNTERS(X)                                                                                         \
    X(frames)         /* records looked for (one per present after the first) */                                       \
    X(ok)             /* validated, main-driven (g_phase_ok 1) */                                                      \
    X(render_driven)  /* validated, render-driven: a loading screen (g_phase_ok 2) */                                  \
    X(no_present)     /* the present's tag was missing (the frame never reached on_present) */                         \
    X(id_mismatch)    /* record +0x00 was not the present record's frame id */                                         \
    X(token_mismatch) /* record +0x08 held another token than PresentX's */                                            \
    X(token_unset)    /* record +0x08 was 0 (the game lost it: one frame-begin record for two frames); accepted */     \
    X(bad_mode)       /* +0x24 neither 0 nor 1 */                                                                      \
    X(torn)           /* never two equal copies */                                                                     \
    X(order)          /* stamp order violations (perf.phase_order) */                                                  \
    X(sync_tagged)    /* main-driven frames whose sync wait was found in [p30, p38] */                                 \
    X(render_tagged)  /* frames whose render recording end was found in [p40, p48] */                                  \
    X(fence_waits)    /* frames whose render thread waited in the fence loop */                                        \
    X(fence_joined)   /* frames with h_fence_to_render_resume_us */                                                    \
    X(phase0)         /* records with the input-sample stamp (+0x28) */                                                \
    X(off)            /* presents while the ring was disabled (perf.phases_off) */                                     \
    X(unframed)       /* presents of frame id -1 (no traced frame) */                                                  \
    X(sync_hits)      /* QueryPerformanceCounter calls tagged (start and end), joined or not */                        \
    X(peek_hits)      /* PeekMessageA calls tagged on the render thread */                                             \
    X(wait_hits)      /* fence-loop Sleep(0) calls tagged on the render thread */
struct Stats {
#define DIAG_PHASE_FIELD(name) uint64_t name;
    DIAG_PHASE_COUNTERS(DIAG_PHASE_FIELD)
#undef DIAG_PHASE_FIELD
};
Stats stats();

} // namespace diag::phases
