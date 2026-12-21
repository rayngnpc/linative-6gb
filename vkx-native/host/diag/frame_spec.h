#pragma once

// Which frames a tool looks at (VKX_TIMELINE_FRAMES, GFX_CAPTURE_FRAME): a list, separated by commas or
// blanks, of
//
//   N, A-B          frames counted from the first present (frame numbers as gfx counts them)
//   busy+N, busy+A-B  counted from the first busy frame (the world's first: gfx says which), so a run that reaches the
//                   world selects the same frames however long its start took
//   t+S, t+A-B      the frames presented from S to S + 1 (A to B) seconds after the tool started
//   all, *          every frame

#include <cstdint>
#include <vector>

namespace diag {

struct FrameSpec {
    static constexpr uint64_t kNoBusy = ~uint64_t{0}; // no busy frame yet

    struct Frames {
        uint64_t a, b;
    };
    struct Seconds {
        double a, b;
    };
    bool all = false;
    std::vector<Frames> frames, busy;
    std::vector<Seconds> seconds;

    // Replaces the list. False (keeping the entries read before it) at the first entry that does not parse.
    bool parse(const char* spec);
    bool empty() const { return !all && frames.empty() && busy.empty() && seconds.empty(); }
    // frame by number (all, N, A-B) or from the busy base (busy+...; kNoBusy: none selected yet).
    bool has_frame(uint64_t frame, uint64_t busy_base) const;
    // t seconds after the start inside a t+ entry; lead_s opens each entry that much earlier.
    bool has_second(double t, double lead_s = 0.0) const;
};

} // namespace diag
