#pragma once

// When each frame should reach the display (q79). FramePacingPolicy owns one; this has no lock and no clock.
//
// A fixed-refresh display shows a frame only at the start of a refresh. A rate whose interval is a whole number n of
// refreshes is even only if every frame lands exactly n refreshes after the one before, which a timer alone cannot
// promise: its phase drifts against the display's and the game's frames arrive with milliseconds of jitter, so a
// frame now and then catches the refresh before or after (measured: q79). So each frame gets a target refresh on the
// display's own grid, taken from the presentation engine's feedback, `lead` after the frame is authorised; the image
// is queued with "not before three quarters of a refresh earlier" and the engine holds it until then. The next frame is
// authorised from the previous frame's target, not from when it arrived, so lateness up to most of a refresh costs
// nothing. A rate that is not a whole number of refreshes cannot be even; its frames still go to the nearest refresh
// after their lead, which gives a regular pattern instead of a random one. A variable-refresh display shows a frame
// when it arrives: its target is simply `lead` after authorisation, below its fastest refresh. A display the driver
// calls fixed is found variable from the feedback when its frames land off the grid (Hyprland's fullscreen VRR).
// No target on a fixed display below two refreshes a frame, nor at a variable one's fastest refresh: at the refresh
// rate the frames queue (FIFO) on the timer alone, which was exact on both; faster (no limit), or between one and two
// refreshes on a fixed display, the swapchain shows the newest frame each refresh (MAILBOX) (q79).

#include <cstdint>

namespace host::gfx {

struct DisplayTiming {
    uint64_t refresh_ns = 0; // 0: unknown (no window, or no presentation timing): no targets, the timer alone
    bool variable = false;
    uint32_t surface_generation = 0; // changes when the swapchain's extent does (into or out of fullscreen)
};

struct PresentTarget {
    uint64_t scanout_ns = 0;    // the refresh this frame should start on (CLOCK_MONOTONIC); 0: at once
    uint64_t not_before_ns = 0; // what the swapchain is given: the engine shows it at the first refresh after this
};

class DisplaySchedule {
  public:
    void set_display(DisplayTiming t);
    DisplayTiming display() const { return timing_; }
    // When false (--vsync off), disable refresh-grid aiming/quantization and cadence locking so pacing runs on the
    // timer alone without snapping frames to integer display refresh multiples.
    void set_aim_enabled(bool enabled);
    bool aim_enabled() const { return aim_enabled_; }

    // The interval to pace at for a requested one: n refreshes when it is within 1/16 refresh of n of them on a fixed
    // display (the frames then never drift against it), else the request.
    uint64_t cadence(uint64_t interval_ns) const;
    // Whether frames should queue (FIFO) rather than replace each other (MAILBOX): when aimed, and at the refresh rate
    // itself (the timer alone); MAILBOX otherwise.
    bool queue_frames(uint64_t interval_ns) const;
    // Whether frames get a time to be shown at: on a fixed display at two refreshes a frame or more, on a variable one
    // below its fastest refresh.
    bool aim(uint64_t interval_ns) const;
    // The time the next present should be authorised at, or 0 to leave it to the timer: for a locked cadence, `lead`
    // before a point a quarter refresh into the slot n refreshes after the previous target.
    uint64_t next_deadline(uint64_t interval_ns) const;
    // The target for a frame authorised at `at_ns`.
    PresentTarget plan(uint64_t at_ns, uint64_t interval_ns);
    // Feedback: a frame aimed at `scanout_ns` started scanning out at `shown_ns`. Returns false when it was late.
    bool scanned_out(uint64_t scanout_ns, uint64_t shown_ns);

    // A display the driver calls fixed can be variable after all (Hyprland turns VRR on for a fullscreen window while
    // the driver still reports a fixed refresh, q79): when a quarter of the last 64 frames land off the refresh grid,
    // it is treated as variable (targets at arrival, no grid) until the surface changes size. Not back on frames that
    // land on the grid: at 72 fps a variable display shows them every two refreshes too, and aiming at the grid again
    // made it flip between the two.
    bool found_variable() const { return found_variable_; }
    uint64_t lead_ns() const { return lead_ns_; }
    uint64_t grid_origin_ns() const { return origin_ns_; }

  private:
    uint64_t locked_refreshes(uint64_t interval_ns) const; // n, or 0 when not locked
    uint64_t next_refresh_at_or_after(uint64_t t) const;

    DisplayTiming timing_{};
    uint64_t origin_ns_ = 0; // a refresh start; 0 until the first feedback
    uint32_t outliers_ = 0;  // consecutive feedback off the grid
    uint64_t lead_ns_ = 0;
    uint32_t on_time_ = 0; // consecutive frames on their target
    uint64_t last_target_ns_ = 0;
    uint64_t interval_ns_ = 0;    // the last plan's
    uint64_t failed_lead_ns_ = 0; // the longest lead a frame has been late with
    static constexpr uint32_t kGridWindow = 64;
    bool off_grid_[kGridWindow]{}; // the last frames' feedback, by count % kGridWindow
    uint32_t off_grid_count_ = 0, feedback_count_ = 0;
    bool found_variable_ = false;
    bool aim_enabled_ = true;
};

} // namespace host::gfx
