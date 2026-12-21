// Shared 32-bit known-bits abstract domain for IR passes and SPIR-V emitters
// (spv_image_class.h, spv_mem_impl.h / spv_mem_origin.cpp, pass_lds.cpp).
//
// Invariant for non-contradictory values: (zero & one) == 0.
// Bit i set in `zero` proves bit i == 0; set in `one` proves bit i == 1.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>

namespace xlat::ir {

constexpr uint32_t pow2_align(uint32_t v) {
    if ((v & 15u) == 0u)
        return 16u;
    if ((v & 7u) == 0u)
        return 8u;
    if ((v & 3u) == 0u)
        return 4u;
    if ((v & 1u) == 0u)
        return 2u;
    return 1u;
}

struct KnownBits32 {
    uint32_t zero = 0;
    uint32_t one = 0;

    static constexpr KnownBits32 unknown() { return {0u, 0u}; }
    static constexpr KnownBits32 constant(uint32_t v) { return {~v, v}; }

    constexpr bool conflict() const { return (zero & one) != 0; }
    constexpr bool operator==(const KnownBits32& o) const { return zero == o.zero && one == o.one; }
    constexpr bool operator!=(const KnownBits32& o) const { return !(*this == o); }

    constexpr bool is_const() const { return (zero | one) == ~0u && !conflict(); }
    constexpr uint32_t value() const { return one; }

    constexpr bool is_constant(uint32_t& out) const {
        if (!is_const())
            return false;
        out = one;
        return true;
    }

    constexpr bool field_constant(uint32_t shift, uint32_t mask, uint32_t& out) const {
        if (conflict() || (((zero | one) >> shift) & mask) != mask)
            return false;
        out = (one >> shift) & mask;
        return true;
    }
    constexpr bool field_const(uint32_t shift, uint32_t mask, uint32_t& out) const {
        return field_constant(shift, mask, out);
    }

    // Largest power of 2 in {1, 2, 4, 8, 16} statically proven to divide the value.
    constexpr uint32_t align_bytes() const {
        if ((zero & 15u) == 15u)
            return 16u;
        if ((zero & 7u) == 7u)
            return 8u;
        if ((zero & 3u) == 3u)
            return 4u;
        if ((zero & 1u) == 1u)
            return 2u;
        return 1u;
    }

    static constexpr KnownBits32 join(KnownBits32 a, KnownBits32 b) { return {a.zero & b.zero, a.one & b.one}; }
    static constexpr KnownBits32 bit_not(KnownBits32 a) { return {a.one, a.zero}; }
    static constexpr KnownBits32 bit_and(KnownBits32 a, KnownBits32 b) { return {a.zero | b.zero, a.one & b.one}; }
    static constexpr KnownBits32 bit_or(KnownBits32 a, KnownBits32 b) { return {a.zero & b.zero, a.one | b.one}; }
    static constexpr KnownBits32 bit_andn2(KnownBits32 a, KnownBits32 b) { return {a.zero | b.one, a.one & b.zero}; }
    static constexpr KnownBits32 bit_orn2(KnownBits32 a, KnownBits32 b) { return {a.zero & b.one, a.one | b.zero}; }
    static constexpr KnownBits32 bit_xor(KnownBits32 a, KnownBits32 b) {
        return {(a.zero & b.zero) | (a.one & b.one), (a.zero & b.one) | (a.one & b.zero)};
    }
    static constexpr KnownBits32 bit_bfi(KnownBits32 m, KnownBits32 t, KnownBits32 f) {
        return {(m.one & t.zero) | (m.zero & f.zero) | (t.zero & f.zero),
                (m.one & t.one) | (m.zero & f.one) | (t.one & f.one)};
    }

    static constexpr KnownBits32 bitset0(KnownBits32 a, uint32_t bit) {
        const uint32_t m = 1u << (bit & 31u);
        return {a.zero | m, a.one & ~m};
    }

    static constexpr KnownBits32 bitset1(KnownBits32 a, uint32_t bit) {
        const uint32_t m = 1u << (bit & 31u);
        return {a.zero & ~m, a.one | m};
    }

    static constexpr KnownBits32 shl_const(KnownBits32 a, uint32_t s) {
        s &= 31u;
        if (s == 0)
            return a;
        return {(a.zero << s) | ((1u << s) - 1u), a.one << s};
    }

    static constexpr KnownBits32 lshr_const(KnownBits32 a, uint32_t s) {
        s &= 31u;
        if (s == 0)
            return a;
        return {(a.zero >> s) | (~0u << (32u - s)), a.one >> s};
    }

    static constexpr KnownBits32 ashr_const(KnownBits32 a, uint32_t s) {
        s &= 31u;
        if (s == 0)
            return a;
        const uint32_t hi = ~0u << (32u - s);
        return {(a.zero >> s) | ((a.zero & 0x80000000u) ? hi : 0u), (a.one >> s) | ((a.one & 0x80000000u) ? hi : 0u)};
    }

    static constexpr KnownBits32 bfe_const(KnownBits32 a, uint32_t off, uint32_t width, bool is_signed) {
        if (width == 0)
            return constant(0u);
        const uint32_t s = off & 31u;
        if (width >= 32u)
            return is_signed ? ashr_const(a, s) : lshr_const(a, s);
        const KnownBits32 sh = is_signed ? ashr_const(a, s) : lshr_const(a, s);
        const uint32_t keep = (1u << width) - 1u;
        const uint32_t hi = ~keep;
        if (!is_signed)
            return {(sh.zero & keep) | hi, sh.one & keep};
        const uint32_t sbit = 1u << (width - 1u);
        return {(sh.zero & keep) | ((sh.zero & sbit) ? hi : 0u), (sh.one & keep) | ((sh.one & sbit) ? hi : 0u)};
    }

    static constexpr KnownBits32 align_bit_const(KnownBits32 hi, KnownBits32 lo, uint32_t s) {
        s &= 31u;
        if (s == 0)
            return lo;
        return bit_or(lshr_const(lo, s), shl_const(hi, 32u - s));
    }

    static constexpr KnownBits32 bfrev(KnownBits32 a) {
        auto rev = [](uint32_t x) {
            uint32_t y = 0;
            for (int k = 0; k < 32; k++, x >>= 1)
                y = (y << 1) | (x & 1u);
            return y;
        };
        return {rev(a.zero), rev(a.one)};
    }

    static constexpr KnownBits32 add_carry(KnownBits32 a, KnownBits32 b, uint32_t carry_in) {
        const uint32_t min_a = a.one, max_a = ~a.zero;
        const uint32_t min_b = b.one, max_b = ~b.zero;
        const uint32_t min_sum = min_a + min_b + carry_in;
        const uint32_t max_sum = max_a + max_b + carry_in;
        const uint32_t min_c = min_sum ^ min_a ^ min_b;
        const uint32_t max_c = max_sum ^ max_a ^ max_b;
        return bit_xor(bit_xor(a, b), KnownBits32{~max_c, min_c});
    }

    static constexpr KnownBits32 add(KnownBits32 a, KnownBits32 b) { return add_carry(a, b, 0u); }
    static constexpr KnownBits32 sub(KnownBits32 a, KnownBits32 b) { return add_carry(a, bit_not(b), 1u); }

    static constexpr KnownBits32 mul(KnownBits32 a, KnownBits32 b) {
        if (a.is_const() && b.is_const())
            return constant(a.one * b.one);
        const KnownBits32 low = mul_low_bits(a, b);
        uint32_t z = low.zero;
        const uint64_t max_p = uint64_t(~a.zero) * uint64_t(~b.zero);
        if (max_p == 0ull)
            return constant(0u);
        if (max_p <= 0xffffffffull) {
            const uint32_t lz = uint32_t(std::countl_zero(uint32_t(max_p)));
            if (lz > 0u)
                z |= (~0u << (32u - lz));
        }
        return {z, low.one};
    }

    static constexpr KnownBits32 mul24u(KnownBits32 a, KnownBits32 b) {
        return mul(bit_and(a, constant(0xffffffu)), bit_and(b, constant(0xffffffu)));
    }

    static constexpr KnownBits32 mul24s(KnownBits32 a, KnownBits32 b) {
        return mul_low_bits(bfe_const(a, 0, 24, true), bfe_const(b, 0, 24, true));
    }

    // For a = a0 mod 2^p and b = b0 mod 2^q, each unknown term in
    // a*b - a0*b0 is divisible by 2^min(p + v2(b), q + v2(a)).
    static constexpr KnownBits32 mul_low_bits(KnownBits32 a, KnownBits32 b) {
        const int pa = std::countr_one(a.zero | a.one), pb = std::countr_one(b.zero | b.one);
        const int za = std::countr_one(a.zero), zb = std::countr_one(b.zero);
        const int bits = std::min(pa + zb, pb + za);
        const uint32_t mask = bits >= 32 ? ~0u : (1u << bits) - 1u;
        const uint32_t low = a.one * b.one;
        return {~low & mask, low & mask};
    }

    static constexpr KnownBits32 umin(KnownBits32 a, KnownBits32 b) {
        const uint32_t hi = std::min(~a.zero, ~b.zero);
        if (hi == 0u)
            return constant(0u);
        const uint32_t lz = uint32_t(std::countl_zero(hi));
        const uint32_t hi0 = lz ? (~0u << (32u - lz)) : 0u;
        return {(a.zero & b.zero) | hi0, a.one & b.one};
    }

    static constexpr KnownBits32 umax(KnownBits32 a, KnownBits32 b) {
        const uint32_t hi = std::max(~a.zero, ~b.zero);
        if (hi == 0u)
            return constant(0u);
        const uint32_t lz = uint32_t(std::countl_zero(hi));
        const uint32_t hi0 = lz ? (~0u << (32u - lz)) : 0u;
        return {(a.zero & b.zero) | hi0, a.one & b.one};
    }
};

} // namespace xlat::ir
