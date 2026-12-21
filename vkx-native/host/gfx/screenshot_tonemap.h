#pragma once
// A photo of an HDR10 picture as an 8-bit sRGB PNG (the title's photo mode, F12). The swapchain holds PQ-encoded
// (SMPTE ST 2084) Rec.2020 values in 10 bits; a PNG viewer expects sRGB. Each value is decoded to nits, the
// primaries are converted to Rec.709, the result is scaled so the display's paper white is 1.0, and values above
// a knee at 0.8 roll off smoothly towards 1.0 on the brightest channel (the hue is kept). That is a plain
// tone curve, not the title's own: highlights above paper white are compressed, nothing is graded.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace host::gfx::screenshot_tonemap {

// ST 2084 EOTF: a PQ code value in 0..1 to nits (0..10000).
inline float pq_to_nits(float e) noexcept {
    constexpr float m1 = 2610.0f / 16384.0f, m2 = 2523.0f / 4096.0f * 128.0f;
    constexpr float c1 = 3424.0f / 4096.0f, c2 = 2413.0f / 4096.0f * 32.0f, c3 = 2392.0f / 4096.0f * 32.0f;
    const float p = std::pow(std::clamp(e, 0.0f, 1.0f), 1.0f / m2);
    const float num = std::max(p - c1, 0.0f);
    return 10000.0f * std::pow(num / (c2 - c3 * p), 1.0f / m1);
}

// Linear 0..1 to the sRGB transfer function, as an 8-bit value.
inline uint8_t linear_to_srgb8(float v) noexcept {
    v = std::clamp(v, 0.0f, 1.0f);
    const float s = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::lround(s * 255.0f));
}

// The roll-off: identity up to 0.8, then 0.8 + 0.2 * (1 - e^(-(x - 0.8) / 0.2)) (same slope at the knee, below 1).
inline float roll_off(float x) noexcept {
    constexpr float knee = 0.8f;
    return x <= knee ? x : knee + (1.0f - knee) * (1.0f - std::exp(-(x - knee) / (1.0f - knee)));
}

// Three 10-bit PQ Rec.2020 values (red, green, blue) to sRGB 8-bit, with `paper_white_nits` as 1.0 (203 if not
// positive).
inline void pq10_to_srgb8(uint32_t r10, uint32_t g10, uint32_t b10, float paper_white_nits, uint8_t& r, uint8_t& g,
                          uint8_t& b) noexcept {
    static const std::array<float, 1024> nits = [] {
        std::array<float, 1024> t{};
        for (uint32_t i = 0; i < 1024; ++i)
            t[i] = pq_to_nits(float(i) / 1023.0f);
        return t;
    }();
    const float white = paper_white_nits > 0.0f ? paper_white_nits : 203.0f;
    const float R = nits[r10 & 1023u] / white, G = nits[g10 & 1023u] / white, B = nits[b10 & 1023u] / white;
    // Rec.2020 to Rec.709 (linear light, BT.2087).
    float r7 = 1.6605f * R - 0.5876f * G - 0.0728f * B;
    float g7 = -0.1246f * R + 1.1329f * G - 0.0083f * B;
    float b7 = -0.0182f * R - 0.1006f * G + 1.1187f * B;
    r7 = std::max(r7, 0.0f);
    g7 = std::max(g7, 0.0f);
    b7 = std::max(b7, 0.0f);
    const float m = std::max({r7, g7, b7});
    if (m > 0.0f) {
        const float k = roll_off(m) / m;
        r7 *= k;
        g7 *= k;
        b7 *= k;
    }
    r = linear_to_srgb8(r7);
    g = linear_to_srgb8(g7);
    b = linear_to_srgb8(b7);
}

} // namespace host::gfx::screenshot_tonemap
