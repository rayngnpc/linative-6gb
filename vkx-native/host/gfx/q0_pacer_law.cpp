#include "gfx/q0_pacer_law.h"

#include <algorithm>

namespace host::gfx {

void Q0PacerLaw::reset() noexcept {
    avg_ = qd_ = dev_ = 0;
    last_frame_ = 0;
    ++resets_;
}

void Q0PacerLaw::frame(const Q0PacerFrame& f, uint64_t now_ns) noexcept {
    const int64_t delay = std::clamp<int64_t>(f.min_delay_ns, 0, kFrameCapNs);
    if (f.busy_ns) {
        const int64_t ft = int64_t(std::min<uint64_t>(f.busy_ns, uint64_t(kFrameCapNs)));
        // The frame's total (queuing delay plus frame time) against what the last estimates expected.
        const int64_t expected = qd_ + avg_;
        const int64_t current = delay + ft;
        const int64_t off = expected - current;
        dev_ += ((off < 0 ? -off : off) - dev_) / 8;
        avg_ = (avg_ + ft) / 2;
    }
    // A longer frame shows up as queuing delay over several frames; once the next input is held for it, the delays
    // that follow are already accounted for, so the last estimate is discounted rather than added to.
    qd_ = -qd_ / 4 + delay / 2;
    last_frame_ = now_ns ? now_ns : 1;
    ++frames_;
}

int64_t Q0PacerLaw::wait_ns() const noexcept {
    return std::clamp<int64_t>(avg_ + qd_ - std::min(dev_, kSlackCapNs), 0, kFrameCapNs);
}

uint64_t Q0PacerLaw::input(uint64_t now_ns) noexcept {
    if (!last_frame_ || (now_ns > last_frame_ && now_ns - last_frame_ > kStaleNs)) {
        if (last_frame_)
            reset();
        prev_input_ = now_ns;
        return now_ns;
    }
    const uint64_t deadline = prev_input_ ? prev_input_ + uint64_t(wait_ns()) : now_ns;
    prev_input_ = std::max(now_ns, deadline);
    return deadline;
}

} // namespace host::gfx
