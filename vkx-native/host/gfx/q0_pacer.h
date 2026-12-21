#pragma once

// vkx's own low-latency pacer for queue 0, the queue that carries all of the title's GPU work.
//
// Why: Mesa 26.3's VK_AMD_anti_lag (radv_anti_lag.c, vk_frame_pacer.c) times only the queues that call
// vkQueuePresentKHR. vkx presents from a compute-family queue, after one copy that waits on q0. RADV then times that
// copy from a stamp it puts before the wait: its frame time spans q0's frame, so INPUT holds about one frame, but its
// submit-to-start delay stays near zero however far q0 runs behind, and q0's backlog is never drained. Measured with
// a synthetic GPU-bound loop on an RX 9070 XT (12 ms of q0 work, 3 frames in flight): input to GPU done 36.0 ms with
// no Anti-Lag, 23.8 ms with RADV's when another queue presents, 16.5 ms with RADV's when q0 presents, 16.9 ms with
// this law on q0 while another queue presents; the frame period 12.0 ms in each.
// This pacer runs the same control law (q0_pacer_law.h) on what vkx's own submission brackets measure on q0
// (gpu_timeline.h, gpu_ledger.h), and sleeps the title's simulation thread at its pace wait (phase 0x0b,
// player_hooks.cpp), before the frame-rate cap's own sleep there.
//
// Threads: observe() on the completion thread (the GPU timeline's row observer, under its retire lock); input() on
// the title's simulation thread. Measuring without pacing (another pacer, or none, chosen on an AMD card) still logs
// q0's numbers, for an A/B against the same metrics line.
//
// Log: gfx.anti_lag once when the pacer is chosen (pacer=, why=), metrics.anti_lag every 5 s while frames come:
//   q0_busy_ms               mean per frame of q0's busy time (the union of its submissions' spans)
//   q0_submit_to_start_ms    mean per frame of the smallest wait from vkQueueSubmit2 to the GPU starting it
//   q0_submit_to_start_max_ms  the largest such per-frame smallest wait in the window
//   sleep_ms, sleep_max_ms   mean and largest sleep per simulation start (0 unless pacer=vkx)
//   law_*                    the law's state now (avg frame, queuing delay, deviation, wait)

#include <atomic>
#include <cstdint>
#include <mutex>

#include "gfx/gpu_ledger.h"
#include "gfx/q0_pacer_law.h"

namespace host::gfx {

class Q0Pacer {
  public:
    enum class Kind : uint8_t { None, Driver, Vkx };
    static const char* name(Kind k) noexcept;

    // At device creation: the pacer in use, and whether q0 is measured for the log.
    void configure(Kind kind, bool measure) noexcept;
    Kind kind() const noexcept { return kind_; }
    bool measuring() const noexcept { return measure_; }
    // Once the GPU timeline is up: false (and pacing stays off) when it cannot stamp.
    void start(bool timeline_on) noexcept;
    // Pacing now: the title thread sleeps in input().
    bool active() const noexcept { return active_.load(std::memory_order_acquire); }

    // A ledger row (one present interval on q0).
    void observe(const GpuLedger::Row& r) noexcept;
    // The simulation is about to start frame `game_frame_id`: sleeps as the law says. Once per frame id. `fallback`:
    // called from the simulation start for a frame whose pace wait the title skipped; ignored right after a pace wait
    // of the same or the previous id, so a frame id that steps between the two marks cannot sleep a frame twice.
    void input(uint64_t game_frame_id, bool fallback = false) noexcept;
    // At device teardown: a last metrics line.
    void finish() noexcept;

  private:
    struct Window {
        uint64_t start_ns = 0, frames = 0, busy_sum = 0, delay_frames = 0, delay_max = 0;
        int64_t delay_sum = 0;
        uint64_t inputs = 0, slept = 0, sleep_sum = 0, sleep_max = 0;
    };
    void report_locked(uint64_t now_ns, const char* when) noexcept;

    Kind kind_ = Kind::None;
    bool measure_ = false;
    std::atomic<bool> active_{false}, observing_{false};
    std::mutex mu_;
    Q0PacerLaw law_;
    uint64_t last_frame_id_ = ~0ull;
    bool last_from_pace_wait_ = false;
    Window w_;
};

} // namespace host::gfx
