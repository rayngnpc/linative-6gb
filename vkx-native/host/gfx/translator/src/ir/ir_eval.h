// Evaluation of the integer operations of the form on constants, as the integer writer computes them
// (spv_int.cpp, ir.h's semantics): shared by the passes (pass_fold.cpp, pass_lds.cpp).
#pragma once

#include "ir.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace xlat::ir {

// is_snan32: ir.h.

inline uint32_t sext24(uint32_t x) {
    return uint32_t(int32_t(x << 8) >> 8);
}

// The value spv_int.cpp computes for an all-constant 32-bit integer operation (ir.h's semantics).
inline bool eval_u32(Op op, const uint32_t* a, uint32_t& r) {
    switch (op) {
    case Op::IAdd:
        r = a[0] + a[1];
        return true;
    case Op::ISub:
        r = a[0] - a[1];
        return true;
    case Op::IMul:
        r = a[0] * a[1];
        return true;
    case Op::UMulHi:
        r = uint32_t((uint64_t(a[0]) * a[1]) >> 32);
        return true;
    case Op::SMulHi:
        r = uint32_t(uint64_t(int64_t(int32_t(a[0])) * int32_t(a[1])) >> 32);
        return true;
    case Op::IMul24U:
        r = (a[0] & 0xffffffu) * (a[1] & 0xffffffu);
        return true;
    case Op::IMul24S:
        r = sext24(a[0]) * sext24(a[1]);
        return true;
    case Op::IMad24U:
        r = (a[0] & 0xffffffu) * (a[1] & 0xffffffu) + a[2];
        return true;
    case Op::IMad24S:
        r = sext24(a[0]) * sext24(a[1]) + a[2];
        return true;
    case Op::IAnd:
        r = a[0] & a[1];
        return true;
    case Op::IOr:
        r = a[0] | a[1];
        return true;
    case Op::IXor:
        r = a[0] ^ a[1];
        return true;
    case Op::IXnor:
        r = ~(a[0] ^ a[1]);
        return true;
    case Op::INot:
        r = ~a[0];
        return true;
    case Op::IAndN2:
        r = a[0] & ~a[1];
        return true;
    case Op::IOrN2:
        r = a[0] | ~a[1];
        return true;
    case Op::IShl:
        r = a[0] << (a[1] & 31);
        return true;
    case Op::ILShr:
        r = a[0] >> (a[1] & 31);
        return true;
    case Op::IAShr:
        r = uint32_t(int32_t(a[0]) >> (a[1] & 31));
        return true;
    case Op::IBitset0:
        r = a[0] & ~(1u << (a[1] & 31));
        return true;
    case Op::IBitset1:
        r = a[0] | (1u << (a[1] & 31));
        return true;
    case Op::IBfm:
        r = ((1u << (a[0] & 31)) - 1u) << (a[1] & 31);
        return true;
    case Op::IBfeU:
    case Op::IBfeS: {
        // The offset modulo 32; a width of 0 gives 0, a width of 32 or more the whole shifted value.
        const bool sx = op == Op::IBfeS;
        const uint32_t v = sx ? uint32_t(int32_t(a[0]) >> (a[1] & 31)) : a[0] >> (a[1] & 31);
        const uint32_t up = (32u - a[2]) & 31u;
        const uint32_t f = sx ? uint32_t(int32_t(v << up) >> up) : (v << up) >> up;
        r = a[2] == 0 ? 0u : a[2] >= 32 ? v : f;
        return true;
    }
    case Op::IBfi:
        r = (a[0] & a[1]) | (~a[0] & a[2]);
        return true;
    case Op::IBfRev: {
        uint32_t x = a[0], y = 0;
        for (int k = 0; k < 32; k++, x >>= 1)
            y = (y << 1) | (x & 1u);
        r = y;
        return true;
    }
    case Op::IBcnt:
        r = uint32_t(std::popcount(a[0])) + a[1];
        return true;
    case Op::IFF1:
        r = a[0] ? uint32_t(std::countr_zero(a[0])) : ~0u;
        return true;
    case Op::IFlbitU:
        r = a[0] ? uint32_t(std::countl_zero(a[0])) : ~0u;
        return true;
    case Op::IFlbitS: {
        const uint32_t x = int32_t(a[0]) < 0 ? ~a[0] : a[0];
        r = x ? uint32_t(std::countl_zero(x)) : ~0u;
        return true;
    }
    case Op::IAlignBit:
        r = uint32_t(((uint64_t(a[0]) << 32) | a[1]) >> (a[2] & 31));
        return true;
    case Op::IAlignByte:
        r = uint32_t(((uint64_t(a[0]) << 32) | a[1]) >> ((a[2] & 3) * 8));
        return true;
    case Op::IMinU:
        r = std::min(a[0], a[1]);
        return true;
    case Op::IMaxU:
        r = std::max(a[0], a[1]);
        return true;
    case Op::IMinS:
        r = uint32_t(std::min(int32_t(a[0]), int32_t(a[1])));
        return true;
    case Op::IMaxS:
        r = uint32_t(std::max(int32_t(a[0]), int32_t(a[1])));
        return true;
    case Op::IMin3U:
        r = std::min(std::min(a[0], a[1]), a[2]);
        return true;
    case Op::IMax3U:
        r = std::max(std::max(a[0], a[1]), a[2]);
        return true;
    case Op::IMed3U:
        r = std::max(std::min(a[0], a[1]), std::min(std::max(a[0], a[1]), a[2]));
        return true;
    case Op::IMed3S: {
        const int32_t x = int32_t(a[0]), y = int32_t(a[1]), z = int32_t(a[2]);
        r = uint32_t(std::max(std::min(x, y), std::min(std::max(x, y), z)));
        return true;
    }
    case Op::IAbsS:
        r = int32_t(a[0]) < 0 ? 0u - a[0] : a[0];
        return true;
    case Op::IAdd3:
        r = a[0] + a[1] + a[2];
        return true;
    case Op::ILshlAdd:
        r = (a[0] << (a[1] & 31)) + a[2];
        return true;
    case Op::IAddLshl:
        r = (a[0] + a[1]) << (a[2] & 31);
        return true;
    case Op::ILshlOr:
        r = (a[0] << (a[1] & 31)) | a[2];
        return true;
    case Op::IAndOr:
        r = (a[0] & a[1]) | a[2];
        return true;
    case Op::IOr3:
        r = a[0] | a[1] | a[2];
        return true;
    case Op::IXad:
        r = (a[0] ^ a[1]) + a[2];
        return true;
    default:
        return false;
    }
}

inline bool eval_icmp(uint8_t sub, uint64_t x, uint64_t y, bool wide) {
    const bool sig = (sub >> 4 & 1u) != 0;
    const int64_t sx = wide ? int64_t(x) : int64_t(int32_t(uint32_t(x)));
    const int64_t sy = wide ? int64_t(y) : int64_t(int32_t(uint32_t(y)));
    switch (CmpPred(sub & 0xfu)) {
    case CmpPred::F:
        return false;
    case CmpPred::LT:
        return sig ? sx < sy : x < y;
    case CmpPred::EQ:
        return x == y;
    case CmpPred::LE:
        return sig ? sx <= sy : x <= y;
    case CmpPred::GT:
        return sig ? sx > sy : x > y;
    case CmpPred::NE:
        return x != y;
    case CmpPred::GE:
        return sig ? sx >= sy : x >= y;
    default:
        return true; // T
    }
}

} // namespace xlat::ir
