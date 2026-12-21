#pragma once

// The start-up probe's words (denormal_probe.comp) that more than denormal_probe.cpp reads: the device tests run the
// same SPIR-V and decode it the same way.

#include <cstdint>
#include <cstring>

namespace host::gfx::probe_words {

constexpr uint32_t kCount = 58;

// The push constants: the words' address, then the shift-add operands.
struct Push {
    uint64_t words;
    uint32_t sa, sb;
};

// IEEE single bit patterns. w[0..7]: 2^-63 * 2^-64; 1.5*2^-126 + -(2^-126); 2^-127 (denormal) * 2^100; FLT_MAX, -inf.
constexpr uint32_t kInputs[8] = {0x20000000, 0x1f800000, 0x00c00000, 0x80800000,
                                 0x00400000, 0x71800000, 0x7f7fffff, 0xff800000};
// w[12..21]: +qNaN, -qNaN, -1.5, +2^31, +2^32, -2^32, +inf, -denorm (-(2^-127)), +0.0, -0.0.
constexpr uint32_t kExtraInputs[10] = {0x7fc00000u, 0xffc00000u, 0xbfc00000u, 0x4f000000u, 0x4f800000u,
                                       0xcf800000u, 0x7f800000u, 0x80400000u, 0x00000000u, 0x80000000u};

// PackHalf2x16 of +/-(1 + 0.75 * 2^-10): rounded to nearest it is 0x3c01 in each half, toward zero 0x3c00. Vulkan
// leaves the rounding to the driver; RADV packs with v_cvt_pkrtz_f16_f32 (Mesa: has_pack_half_2x16_rtz).
constexpr uint32_t kPackHalfIn = 44, kPackHalfOut = 45;
constexpr uint32_t kPackHalfInput = 0x3f801800u;
constexpr uint32_t kPackHalfNearest = 0xbc013c01u, kPackHalfTowardZero = 0xbc003c00u;

// The scalar shift-add carry: push constants sa, sb (bytes 8 and 12), and for each shift k = 1..4 the low word and the
// high word (sb plus the carry) of (sa << k) + sb, then uaddCarry's sum and carry and a 64-bit add's two words, both for
// k = 4. With sa = 0xf0000000 and sb = 0 every carry is 0; ACO's s_lshlN_add_u32 fold (in Mesa 26.3.2) makes
// them 1.
constexpr uint32_t kShiftAddA = 0xf0000000u, kShiftAddB = 0u;
constexpr uint32_t kShiftAddFirst = 46, kShiftAddLast = 57;

// The words before the dispatch. The result words start as sentinels, which no answer accepts: a dispatch that wrote
// nothing cannot pass.
inline void fill(uint32_t (&words)[kCount]) noexcept {
    std::memcpy(words, kInputs, sizeof kInputs);
    words[8] = words[9] = words[10] = 0xffffffffu;
    words[11] = 0u;
    std::memcpy(words + 12, kExtraInputs, sizeof kExtraInputs);
    for (uint32_t i = 22; i < kCount; ++i)
        words[i] = 0xdeadbeefu;
    words[kPackHalfIn] = kPackHalfInput;
}

enum class PackHalf { nearest, toward_zero, other };

inline PackHalf pack_half_rounding(uint32_t got) noexcept {
    return got == kPackHalfNearest ? PackHalf::nearest
           : got == kPackHalfTowardZero ? PackHalf::toward_zero
                                        : PackHalf::other;
}

// The expected words of the shift-add case, and whether the device's match.
inline uint32_t shift_add_expected(uint32_t i) noexcept {
    const uint32_t k = i < 54 ? (i - kShiftAddFirst) / 2 + 1 : 4;
    const uint32_t lo = (kShiftAddA << k) + kShiftAddB;
    if (i < 54)
        return (i - kShiftAddFirst) % 2 ? kShiftAddB + (lo < (kShiftAddA << k)) : lo;
    if (i == 54 || i == 56)
        return lo;
    return i == 55 ? 0u : kShiftAddB; // the carry; the 64-bit high word
}

// A bit per shift-add word that differs from the exact answer (bit 0: word 46).
inline uint32_t shift_add_wrong(const uint32_t* words) noexcept {
    uint32_t wrong = 0;
    for (uint32_t i = kShiftAddFirst; i <= kShiftAddLast; ++i)
        if (words[i] != shift_add_expected(i))
            wrong |= 1u << (i - kShiftAddFirst);
    return wrong;
}

} // namespace host::gfx::probe_words
