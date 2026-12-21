#pragma once

// Frame pacing for device slots 78-81 and the DXGI mode list (q27, q29).
//
// Two inputs: the game's slot-78 request and the host's configured limit (system.video.frameRateLimit; 0 = honour
// the game). The cadence is enforced where presentation is authorised: PresentX does not hand a frame to the
// display before the previous accepted present plus one interval, so consecutive presents are never closer than
// the interval, after a stall as much as in steady state (no catch-up bursts). A frame that arrives early is
// authorised at its deadline on a fixed grid, so the rate is exact whatever the sleep's wake latency. The interval is
// rounded up to the nanosecond (1/30 s is 33,333,334 ns, not 33,333 us). Slot-80 polls (zero timeout or flag 2) return
// at once; blocking waits use the same schedule; no lock is held while sleeping.
//
// With a window whose presentation engine reports timing (display_schedule.h), each frame also gets a target refresh
// on the display's grid, and the interval locks to a whole number of refreshes when the rate is within 1/16 refresh of
// one; the engine's feedback (scanned_out) keeps the grid and measures what reached the screen.
//
// Timestamps reported through slot 81 are Win32 QPC values (rdtsc on this host, the same clock and epoch the
// game's own QueryPerformanceCounter samples carry, so its frame-trace records compare like with like).

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "gfx/display_schedule.h"
#include "gfx/gfx_abi.h"

namespace host::gfx {

// Win32 WAIT_TIMEOUT (non-negative HRESULT) returned when WaitFrameEventX times out or a poll sees an unfinished event.
inline constexpr int32_t kWaitTimeout = 0x00000102;

// The clock the policy schedules with. Tests substitute a controllable one.
class PacingClock {
  public:
    virtual ~PacingClock() = default;
    virtual uint64_t now_ns() = 0;               // monotonic
    virtual void sleep_until_ns(uint64_t t) = 0; // returns at or after t
    virtual uint64_t qpc() = 0;                  // the value QueryPerformanceCounter would return now
};
PacingClock& system_pacing_clock();

struct PacingConfig {
    // 0: honour the game's slot-78 request. > 120: once the game requests its 120 Hz floor (<= 8,334 us), the host
    // paces at the configured limit itself.
    uint32_t configured_frame_rate_limit_hz = 0;
    // false: no sleeping at all (host CPU-cost measurements only).
    bool enforce = true;
    uint32_t display_width = 1920;
    uint32_t display_height = 1080;
    // true (default): advertise only display_width x display_height at 60/120 Hz (preserves 120 Hz row of 0x1461ece60).
    // false (legacy console mode): advertise 3840x2160 alongside display_width x display_height at 60/120 Hz.
    bool native_display_mode = true;
    // WaitFrameEventX(DISPLAY_FLIP) waits for the frame's GPU work before it returns (GFX_DISPLAY_FLIP_WAIT_GPU).
    bool wait_gpu_on_display_flip = true;
    // Extra frames generated per real frame by DLSS FG/MFG (0 when off, 1 for 2x, 2 for 3x, ...).
    // Scales configured_frame_rate_limit_hz interval by (1 + fg_multi_frame_count) so fps_limit caps display output
    // FPS.
    uint32_t fg_multi_frame_count = 0;
    // true (default, --vsync on/auto): aim presents at display refreshes when presentation timing is available.
    // false (--vsync off): pace smoothly by the configured timer alone without snapping deadlines to display refresh
    // multiples (prevents half-rate quantization when real frames slightly exceed a locked sub-refresh slot).
    bool aim_at_refreshes = true;
};

// What the presents of a window of time did: the measure of a frame's cost seen from the submit thread. `waited` is
// the time a frame arrived before its deadline (the headroom the game had at this rate); `late` frames arrived after
// it. `presenting` is from authorisation to PresentX's return (the host's submission and the queue's present).
struct PacingWindow {
    uint32_t requested_period_us = 0;
    uint64_t interval_ns = 0;
    uint64_t presents = 0;
    uint64_t span_ns = 0; // first to last authorised present of the window
    uint64_t max_gap_ns = 0;
    uint64_t hitches = 0; // gaps over 1.5 intervals
    uint64_t late = 0;
    uint64_t waited_sum_ns = 0, waited_min_ns = 0;
    uint64_t presenting_sum_ns = 0, presenting_max_ns = 0;
    // From the presentation engine's feedback: frames that started scanning out, those a refresh or more after their
    // target, and the longest time between consecutive frames on screen.
    uint64_t shown = 0, shown_late = 0, shown_max_gap_ns = 0;
    bool targets = false;        // frames given a time to be shown at (false: the timer alone)
    bool variable = false;       // the display shows frames when they come
    bool found_variable = false; // ... found from the feedback, not said by the driver
};
std::string describe(const PacingWindow& w);

struct PacingSnapshot {
    uint32_t requested_period_us = 0;
    uint64_t interval_ns = 0;
    uint64_t presents = 0;
    uint64_t last_token = 0;
    uint64_t unpaced_sim_origin_presents = 0;
};

class FramePacingPolicy {
  public:
    explicit FramePacingPolicy(PacingConfig config = {}, PacingClock* clock = nullptr);

    void reconfigure(const PacingConfig& config);
    PacingConfig config() const;
    void set_fg_multi_frame_count(uint32_t count);
    uint32_t fg_multi_frame_count() const;
    PacingSnapshot snapshot() const;
    void set_clock(PacingClock* clock); // tests

    // Device slot 78: SetFrameIntervalX(device, reserved, period_us, interval_count, flags)
    int32_t set_frame_interval(uint32_t period_us, uint32_t interval_count, uint32_t flags);
    // Device slot 79: ScheduleFrameEventX(device, type, offset_us, reserved, flags); type 0 origin, 2 present
    int32_t schedule_frame_event(uint32_t event_type, uint32_t offset_us, uint32_t flags);
    // Device slot 80: WaitFrameEventX(device, type, timeout_ms, reserved, flags, inout_token)
    int32_t wait_frame_event(uint32_t event_type, uint32_t timeout_ms, uint32_t flags, uint64_t* inout_token);
    // Device slot 81: GetFrameStatistics(device, token, event_mask, inout_count, entries)
    int32_t get_frame_statistics(uint64_t token, uint32_t event_mask, uint32_t* inout_count,
                                 D3D12XboxFrameStatisticsEntry* entries);

    // PresentX: blocks (no lock held) until this frame may be presented. `seq` numbers the authorised presents from 1
    // (the swapchain's present id); `target` is when it should reach the display (0: at once).
    struct PresentPlan {
        uint64_t seq = 0;
        uint64_t at_ns = 0;
        PresentTarget target{};
        uint64_t gap_ns = 0;     // since the previous authorised present (0 for the first)
        uint64_t cadence_ns = 0; // what the gap should have been
        bool hitch = false;      // gap over 1.5 cadences (PacingWindow::hitches)
    };
    PresentPlan authorize(uint64_t token, bool skip_sleep = false, bool expect_sim_origin_pace = false);
    uint64_t authorize_present(uint64_t token) { return authorize(token).at_ns; }
    // Records that a simulation-origin sleeper (Reflex vkLatencySleepNV at gfxFrameTrace_PaceWait phase 0x0b,
    // host clock sleep in pace_sim_origin(), or blocking WaitFrameEventX(0)) paced `game_frame_id`, so the matching
    // PresentX authorize() skips sleeping instead of double-sleeping. Deduplicates repeated calls for the same id.
    void note_sim_origin_paced(uint64_t game_frame_id = ~0ull);
    // Sleeps on the host pacing clock at simulation origin (phase 0x0b when Reflex is off) on the effective cadence
    // grid and records the sim-origin pace so neither submit nor display sleeps for the frame-rate cap.
    bool pace_sim_origin(uint64_t game_frame_id = ~0ull);
    // True once sim-origin pacing (phase 0x0b or Reflex) has run on this policy.
    bool sim_origin_active() const;
    // Effective pacing interval in microseconds (combining slot-78 period, configured fps_limit, and fixed-display
    // refresh lock; rounded up so Reflex minimumIntervalUs never runs faster than the cap; 0 when uncapped/unenforced).
    uint32_t sim_origin_interval_us() const;
    // The window's presentation engine: its refresh (0 without timing) and whether it is variable.
    void set_display(DisplayTiming t);
    // Whether frames should queue (FIFO) rather than replace each other (MAILBOX) at the current rate.
    bool queue_frames() const;
    // Feedback: present `seq` started scanning out at `shown_ns` (CLOCK_MONOTONIC).
    void scanned_out(uint64_t seq, uint64_t shown_ns);
    // Marks present `seq` as unaimed (e.g. hardware Flip Metering suppressed targetTime): keeps refresh-grid tracking
    // on scanout feedback while preventing lead-time drift against a target the swapchain never received.
    void mark_unaimed(uint64_t seq);
    // Waiter invoked by wait_frame_event(DISPLAY_FLIP) after releasing mutex_ to wait for that frame's q0 GPU serial.
    // Returns true once the GPU reached `gpu_serial` (or device lost), false on timeout; `timeout_ns == 0` polls,
    // `timeout_ns == UINT64_MAX` waits indefinitely.
    using GpuSerialWaiter = std::function<bool(uint64_t gpu_serial, uint64_t timeout_ns)>;
    void set_gpu_serial_waiter(GpuSerialWaiter waiter);
    // Cancels and drains all active WaitFrameEventX(DISPLAY_FLIP) waits (both CV and GPU waiter), clearing the waiter
    // callback so callers can safely tear down the underlying Vulkan device afterward.
    void shutdown();
    const std::atomic<bool>* shutdown_flag() const noexcept { return &shutting_down_; }
    void set_wait_gpu_on_display_flip(bool enabled);
    bool wait_gpu_on_display_flip() const;
    uint64_t present_gpu_serial(uint64_t token) const;

    // PresentX finished: `ok` false when the present failed (no statistics are published for it).
    // `gpu_serial` is the q0 timeline serial submitted for that present (0 when not submitted or failed).
    // `authorized_ns` (optional) is `PresentPlan::at_ns` from the matching authorize() call so async present
    // completions measure presenting duration accurately even if a subsequent frame has already authorized.
    void present_done(uint64_t token, bool ok, uint64_t gpu_serial = 0, uint64_t authorized_ns = 0,
                      bool coalesced_drop = false);

    // The window since the last one, once it spans at least `min_span_ns` of presents (else false, nothing taken).
    bool take_window(uint64_t min_span_ns, PacingWindow* out);

    std::vector<DxgiModeDesc> display_modes() const;
    // Tests: the last accepted time (ns) and the clock in use.
    uint64_t last_accepted_ns() const;
    PacingClock* clock() const;
    uint64_t interval_ns() const;

    // The interval for a slot-78 request and a configured limit (exposed for tests).
    static uint64_t interval_for(uint32_t period_us, uint32_t limit_hz, uint32_t fg_multi_frame_count = 0) noexcept;

  private:
    struct TokenRecord {
        uint64_t token = 0;
        uint64_t origin_qpc = 0;
        uint64_t present_qpc = 0;
        uint64_t present_gpu_serial = 0;
        uint64_t sim_origin_wake_ns = 0;
        bool has_sim_origin_pace = false;
        bool presented = false;
    };
    static constexpr size_t kHistory = 64;
    static constexpr uint32_t kSimOriginPendingCap = 4;
    static constexpr uint32_t kSimWorkHistorySize = 8;

    uint64_t interval_ns_locked() const noexcept;
    void note_sim_origin_paced_locked(uint64_t game_frame_id, uint64_t wake_ns = 0) noexcept;
    uint64_t pop_sim_origin_wake_locked() noexcept;
    void clear_token_sim_origin_pace_locked(TokenRecord& r) noexcept;
    void expire_older_bound_sim_origin_paces_locked(uint64_t token) noexcept;
    bool pop_oldest_bound_sim_origin_wake_locked(uint64_t& out_wake_ns) noexcept;
    void record_sim_work_locked(uint64_t work_ns) noexcept;
    uint64_t sim_work_estimate_ns_locked(uint64_t step_ns) const noexcept;
    TokenRecord* find_locked(uint64_t token);
    const TokenRecord* find_locked(uint64_t token) const;

    mutable std::mutex mutex_;
    std::condition_variable presented_cv_;
    std::condition_variable drain_cv_;
    std::atomic<bool> shutting_down_{false};
    uint32_t active_waits_ = 0;
    PacingConfig config_;
    PacingClock* clock_;

    uint32_t period_us_ = 0;
    uint32_t interval_count_ = 1;
    uint32_t interval_flags_ = 0;
    bool origin_scheduled_ = false;
    bool present_scheduled_ = false;
    uint32_t origin_offset_us_ = 0;
    uint32_t present_offset_us_ = 0;

    uint64_t next_token_ = 1;      // 0 means "no token" (q27)
    uint64_t origin_phase_ns_ = 0; // the next blocking origin event (offset applied once, when scheduled)
    uint64_t sim_origin_phase_ns_ = 0;
    uint64_t last_present_ns_ = 0; // when the previous present was authorised
    uint64_t last_sim_origin_frame_id_ = ~0ull;
    uint32_t sim_origin_pending_paces_ = 0;
    uint32_t bound_sim_origin_paces_ = 0;
    uint64_t sim_origin_wake_ns_[kSimOriginPendingCap]{};
    uint32_t sim_origin_wake_head_ = 0;
    uint64_t sim_work_history_ns_[kSimWorkHistorySize]{};
    uint32_t sim_work_count_ = 0;
    bool sim_origin_active_ = false;
    uint64_t unpaced_sim_origin_presents_ = 0;
    uint64_t presents_ = 0;
    TokenRecord history_[kHistory]{};
    DisplaySchedule display_;
    uint64_t seq_ = 0;
    uint64_t targets_[kHistory]{}; // by seq % kHistory: the scanout target of that present
    uint64_t last_shown_seq_ = 0, last_shown_ns_ = 0;
    PacingWindow window_{};
    uint64_t window_first_ns_ = 0;
    uint64_t window_last_ns_ = 0;
    GpuSerialWaiter gpu_waiter_;
    bool wait_gpu_on_display_flip_ = true;
};

} // namespace host::gfx
