#include "gfx/display_schedule.h"

#include <algorithm>

namespace host::gfx {

namespace {
constexpr uint32_t kOnTimeBeforeShorterLead = 120; // frames on target before the lead is cut by an eighth refresh
constexpr uint32_t kOutliersBeforeRegrid = 8;      // consecutive off-grid feedback before the grid is taken anew
} // namespace

void DisplaySchedule::set_display(DisplayTiming t) {
    // A new swapchain on the same display keeps what the feedback found (switching FIFO and MAILBOX makes one).
    // A new swapchain on the same surface keeps what the feedback found (switching FIFO and MAILBOX makes one); a
    // surface of another size (into or out of fullscreen) starts afresh.
    const bool keep_found = found_variable_ && !t.variable && t.refresh_ns == timing_.refresh_ns &&
                            t.surface_generation == timing_.surface_generation;
    const bool keep_aim = aim_enabled_;
    *this = {};
    aim_enabled_ = keep_aim;
    timing_ = t;
    if (keep_found)
        found_variable_ = timing_.variable = true;
    // Half a refresh: each frame is presented after the one before has been released (three quarters of a refresh
    // before its own refresh), so the driver never holds two; a whole refresh made vkQueuePresentKHR block and at
    // 144 Hz most frames then missed their slot (q79).
    lead_ns_ = t.refresh_ns / 2;
}

void DisplaySchedule::set_aim_enabled(bool enabled) {
    aim_enabled_ = enabled;
    if (!enabled)
        last_target_ns_ = 0;
}

uint64_t DisplaySchedule::locked_refreshes(uint64_t interval_ns) const {
    const uint64_t r = timing_.refresh_ns;
    if (!aim_enabled_ || r == 0 || timing_.variable)
        return 0;
    const uint64_t n = (interval_ns + r / 2) / r;
    if (n == 0)
        return 0;
    // Locked when n refreshes are the interval within a sixteenth of a refresh, but never shorter than the interval
    // beyond rounding (0.1%): the cap is the game's step floor, and a faster cadence runs its time fast (review S7).
    if (n * r + interval_ns / 1000 < interval_ns)
        return 0;
    const uint64_t off = n * r > interval_ns ? n * r - interval_ns : interval_ns - n * r;
    return off * 16 <= r ? n : 0;
}

uint64_t DisplaySchedule::cadence(uint64_t interval_ns) const {
    const uint64_t n = locked_refreshes(interval_ns);
    return n ? n * timing_.refresh_ns : interval_ns;
}

bool DisplaySchedule::aim(uint64_t interval_ns) const {
    // Fixed refresh: only when a frame spans two refreshes or more; below that a queued, targeted frame leaves the
    // swapchain no free image and acquire blocks (120 fps on 144 Hz fell to 96). Variable: below its fastest refresh;
    // at it, targets made 654 of 824 frames late (q79).
    const uint64_t r = timing_.refresh_ns;
    if (!aim_enabled_ || r == 0)
        return false;
    return timing_.variable ? interval_ns * 16 >= r * 17 : interval_ns * 16 >= 2 * r * 15;
}

bool DisplaySchedule::queue_frames(uint64_t interval_ns) const {
    // Aimed frames queue; so do frames at the refresh rate itself, with the timer alone: FIFO's queue absorbs the
    // hand-over's jitter and the display's clock decides (0 off at 144 on both panels), where MAILBOX depends on the
    // phase a run happens to start at (0 and 32 off in two runs). Otherwise (faster than the refresh, no limit, or
    // between one and two refreshes on a fixed display): MAILBOX.
    const uint64_t r = timing_.refresh_ns;
    if (!aim_enabled_ || r == 0)
        return false;
    return aim(interval_ns) || (interval_ns * 16 >= r * 15 && interval_ns * 16 <= r * 17);
}

uint64_t DisplaySchedule::next_deadline(uint64_t interval_ns) const {
    const uint64_t n = locked_refreshes(interval_ns);
    if (n == 0 || origin_ns_ == 0 || last_target_ns_ == 0)
        return 0;
    const uint64_t r = timing_.refresh_ns;
    const uint64_t point = last_target_ns_ + n * r - r + r / 4; // the next slot is the first refresh after this
    return point > lead_ns_ ? point - lead_ns_ : 1;
}

uint64_t DisplaySchedule::next_refresh_at_or_after(uint64_t t) const {
    const int64_t r = int64_t(timing_.refresh_ns);
    const int64_t d = int64_t(t) - int64_t(origin_ns_);
    const int64_t k = d >= 0 ? (d + r - 1) / r : -((-d) / r);
    return uint64_t(int64_t(origin_ns_) + k * r);
}

PresentTarget DisplaySchedule::plan(uint64_t at_ns, uint64_t interval_ns) {
    const uint64_t r = timing_.refresh_ns;
    interval_ns_ = interval_ns;
    if (!aim(interval_ns))
        return {};
    if (timing_.variable) {
        last_target_ns_ = at_ns + lead_ns_;
        return {last_target_ns_, last_target_ns_};
    }
    if (origin_ns_ == 0)
        return {};
    uint64_t slot = next_refresh_at_or_after(at_ns + lead_ns_);
    if (last_target_ns_ != 0) {
        // Locked sub-refresh rates (n >= 2 refreshes per frame, e.g. 72/48/36 FPS on 144 Hz) must keep consecutive
        // targets at least n refreshes apart even when Reflex sleeps at the simulation origin and render-duration
        // jitter delivers a frame early; subtracting r/2 absorbs small origin_ns_ feedback drift without skipping a
        // refresh. Unlocked rates still keep at least one refresh between targets.
        const uint64_t n = locked_refreshes(interval_ns);
        const uint64_t min_step = n ? n * r : r;
        const uint64_t min_slot = next_refresh_at_or_after(last_target_ns_ + min_step - r / 2);
        if (slot < min_slot)
            slot = min_slot;
    }
    last_target_ns_ = slot;
    // Released three quarters of a refresh before its own: on this desktop half a refresh was too late for the
    // compositor (18 of 430 frames a refresh late) and seven eighths too early (68 off); three quarters, 4 (q79).
    return {slot, slot - r + r / 4};
}

bool DisplaySchedule::scanned_out(uint64_t scanout_ns, uint64_t shown_ns) {
    const uint64_t r = timing_.refresh_ns;
    if (r == 0)
        return true;
    if (!timing_.variable) {
        if (origin_ns_ == 0) {
            origin_ns_ = shown_ns;
        } else {
            // Follow the display's clock: a small residue moves the grid a quarter of the way; a run of large ones
            // (the grid was wrong, or the display changed) takes the grid from this frame.
            int64_t res = (int64_t(shown_ns) - int64_t(origin_ns_)) % int64_t(r);
            if (res >= int64_t(r) / 2)
                res -= int64_t(r);
            else if (res < -int64_t(r) / 2)
                res += int64_t(r);
            const bool off = uint64_t(res < 0 ? -res : res) * 8 > r;
            bool& slot = off_grid_[feedback_count_++ % kGridWindow];
            off_grid_count_ += off;
            off_grid_count_ -= slot;
            slot = off;
            if (feedback_count_ >= kGridWindow && !found_variable_ && off_grid_count_ * 4 >= kGridWindow) {
                found_variable_ = timing_.variable = true;
                last_target_ns_ = 0;
            }
            if (!off) {
                origin_ns_ = uint64_t(int64_t(origin_ns_) + res / 4);
                outliers_ = 0;
            } else if (++outliers_ >= kOutliersBeforeRegrid) {
                origin_ns_ = shown_ns;
                outliers_ = 0;
            }
        }
    }
    if (scanout_ns == 0)
        return true;
    if (shown_ns > scanout_ns + r / 2) { // a refresh or more after its target: give frames more time
        // At most one frame interval less half a refresh: a longer lead keeps more frames waiting than the swapchain
        // has images, acquire blocks, frames are authorised late and skip their slot, and the lead never comes down
        // (seen at 144 Hz, q79).
        failed_lead_ns_ = std::max(failed_lead_ns_, lead_ns_);
        lead_ns_ = std::min(lead_ns_ + r / 2, std::max(r / 2, interval_ns_ > r / 2 ? interval_ns_ - r / 2 : 0));
        on_time_ = 0;
        return false;
    }
    if (++on_time_ >= kOnTimeBeforeShorterLead) {
        // Never back to a lead that has been too short: the frame that needed it would miss again.
        lead_ns_ = std::max(lead_ns_ - std::min(lead_ns_, r / 8), std::max(r / 2, failed_lead_ns_ + r / 8));
        on_time_ = 0;
    }
    return true;
}

} // namespace host::gfx
