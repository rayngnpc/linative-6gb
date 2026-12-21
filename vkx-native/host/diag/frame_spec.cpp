#include "diag/frame_spec.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace diag {

bool FrameSpec::parse(const char* spec) {
    *this = FrameSpec{};
    if (!spec)
        return true;
    if (std::strcmp(spec, "all") == 0 || std::strcmp(spec, "*") == 0) {
        all = true;
        return true;
    }
    const char* p = spec;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t')
            ++p;
        if (!*p)
            break;
        if (std::strncmp(p, "t+", 2) == 0) {
            char* end = nullptr;
            const double a = std::strtod(p + 2, &end);
            if (end == p + 2)
                return false;
            double b = a + 1.0;
            if (*end == '-') {
                const char* from = end + 1;
                b = std::strtod(from, &end);
                if (end == from)
                    return false;
            }
            seconds.push_back({a, std::max(a, b)});
            p = end;
            continue;
        }
        const bool from_busy = std::strncmp(p, "busy+", 5) == 0;
        if (from_busy)
            p += 5;
        if (*p < '0' || *p > '9')
            return false;
        char* end = nullptr;
        const uint64_t a = std::strtoull(p, &end, 10);
        uint64_t b = a;
        if (*end == '-') {
            const char* from = end + 1;
            if (*from < '0' || *from > '9')
                return false;
            b = std::strtoull(from, &end, 10);
        }
        (from_busy ? busy : frames).push_back({a, std::max(a, b)});
        p = end;
    }
    return true;
}

bool FrameSpec::has_frame(uint64_t frame, uint64_t busy_base) const {
    if (all)
        return true;
    for (const Frames& r : frames)
        if (frame >= r.a && frame <= r.b)
            return true;
    if (busy_base != kNoBusy && frame >= busy_base)
        for (const Frames& r : busy)
            if (frame - busy_base >= r.a && frame - busy_base <= r.b)
                return true;
    return false;
}

bool FrameSpec::has_second(double t, double lead_s) const {
    for (const Seconds& s : seconds)
        if (t >= std::max(0.0, s.a - lead_s) && t < s.b)
            return true;
    return false;
}

} // namespace diag
