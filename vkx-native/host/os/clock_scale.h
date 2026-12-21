// Division-free 64-bit rational scaling (`x * num / denom`) for high-frequency clock conversions.
#pragma once

#include <cstdint>

namespace host::os {

struct ClockScale {
    uint64_t mul = 1;
    uint32_t shift = 0;
    uint64_t exact_mul = 0;  // non-zero when num is an exact multiple of denom (e.g. 10 MHz QPC -> 100 ns/tick)
    bool div_by_100 = false; // true when denom == 100 * num (standard 10 MHz Windows QPC: ns -> ticks)

    static constexpr ClockScale make(uint64_t num, uint64_t denom) noexcept {
        ClockScale s{};
        if (denom == 0 || num == 0) {
            s.mul = 0;
            s.shift = 0;
            return s;
        }
        if (num % denom == 0) {
            s.exact_mul = num / denom;
            return s;
        }
        if (denom % num == 0 && (denom / num) == 100ull) {
            s.div_by_100 = true;
            return s;
        }
        uint32_t sh = 63;
        while (sh > 0) {
            const unsigned __int128 scaled = (static_cast<unsigned __int128>(num) << sh) / denom;
            if (scaled <= UINT64_MAX) {
                // Round to nearest to keep cumulative error <= 1 unit across decades of uptime while staying in u64.
                const unsigned __int128 rounded = ((static_cast<unsigned __int128>(num) << sh) + (denom >> 1)) / denom;
                if (rounded <= UINT64_MAX) {
                    s.mul = static_cast<uint64_t>(rounded);
                    s.shift = sh;
                    return s;
                }
            }
            --sh;
        }
        s.mul = static_cast<uint64_t>(num / denom);
        s.shift = 0;
        return s;
    }

    constexpr uint64_t apply(uint64_t x) const noexcept {
        if (exact_mul != 0)
            return x * exact_mul;
        if (div_by_100)
            return x / 100ull; // compile-time reciprocal multiply on x64 (10 MHz Windows QPC)
        return static_cast<uint64_t>((static_cast<unsigned __int128>(x) * mul) >> shift);
    }
};

} // namespace host::os
