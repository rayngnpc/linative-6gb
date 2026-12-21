#pragma once

// The control law of vkx's own low-latency pacer for queue 0 (q0_pacer.h), with no device and no clock of its own:
// the caller hands it each finished frame of q0 and asks it, at the simulation's start, when that start may run.
//
// Written from Mesa 26.3's MIT-licensed RADV Anti-Lag (src/amd/vulkan/radv_anti_lag.c, frame_time_cb and
// get_wait_time; src/vulkan/runtime/vk_frame_pacer.c, evaluate_frame), with the same constants. What differs:
//   - Frame time is q0's busy time, the union of its submissions' spans in the frame (gpu_ledger.h), not Mesa's span
//     from the first start to the last end, which counts the GPU's idle gaps between submissions as work.
//   - Mesa blocks at INPUT for an older frame to finish once three are in flight; here frames arrive from the
//     completion thread as they retire and INPUT never waits for the GPU.
//   - Frames stop coming (a loading screen with no presents, a stall): after kStaleNs without one the estimates are
//     dropped and nothing is held until frames come again.
//   - The delay is at most kFrameCapNs, as Mesa caps the frame time itself (10 FPS), so a queuing delay measured
//     across a stall cannot hold the simulation for long.
//
// Per finished frame (busy F, smallest submit-to-start delay D >= 0):
//   dev += (|(qd + avg) - (D + F)| - dev) / 8      mean absolute deviation of the frame's total, alpha 1/8
//   avg  = (avg + F) / 2                           frame time, alpha 1/2
//   qd   = -qd / 4 + D / 2                         queuing delay: half the new delay, minus a quarter of the last
// At INPUT (now):
//   wait     = max(avg + qd - min(dev, 1 ms), 0)   one frame, plus the queue's backlog, minus slack
//   deadline = prev + wait; prev = max(now, deadline); sleep until deadline
// With the GPU the bottleneck, inputs come no faster than the GPU drains frames plus the backlog, so the backlog (D)
// falls to zero and stays there: the simulation samples input as late as it can and the frame still finds the queue
// free. With the CPU the bottleneck, the time between inputs is already longer than the wait and nothing sleeps.

#include <cstdint>

namespace host::gfx {

// One finished frame of q0, as the GPU timeline measured it.
struct Q0PacerFrame {
    uint64_t busy_ns = 0;     // the union of q0's spans in the frame; 0: none measured (only the delay is used)
    int64_t min_delay_ns = 0; // the smallest submit-to-start delay of its submissions (negative is taken as 0)
};

class Q0PacerLaw {
  public:
    static constexpr int64_t kSlackCapNs = 1'000'000;    // radv_anti_lag.c: deviation counted as slack up to 1 ms
    static constexpr int64_t kFrameCapNs = 100'000'000;  // vk_frame_pacer.c: frame time at most 1/10 s
    static constexpr uint64_t kStaleNs = 1'000'000'000;  // no frame for this long: hold nothing, start over

    // A frame finished (completion thread, under the caller's lock).
    void frame(const Q0PacerFrame& f, uint64_t now_ns) noexcept;
    // The simulation is about to start (title thread, under the caller's lock): the time to sleep until (at or before
    // now_ns: none). Anchors the next frame's deadline.
    uint64_t input(uint64_t now_ns) noexcept;
    // The wait one frame gets after the last (before the anchor is added), as input() would use it now.
    int64_t wait_ns() const noexcept;

    int64_t avg_frame_ns() const noexcept { return avg_; }
    int64_t queuing_delay_ns() const noexcept { return qd_; }
    int64_t deviation_ns() const noexcept { return dev_; }
    uint64_t frames() const noexcept { return frames_; }
    uint64_t resets() const noexcept { return resets_; }

  private:
    void reset() noexcept;

    int64_t avg_ = 0, qd_ = 0, dev_ = 0;
    uint64_t prev_input_ = 0;   // 0: no input yet
    uint64_t last_frame_ = 0;   // when the last frame arrived (0: none since the last reset)
    uint64_t frames_ = 0, resets_ = 0;
};

} // namespace host::gfx
