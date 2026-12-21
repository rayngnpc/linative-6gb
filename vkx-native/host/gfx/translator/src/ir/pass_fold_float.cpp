// Float interval / non-NaN / non-zero abstract domain and predicate fact extraction for pass_fold.
#include "pass_fold_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace xlat::ir::fold_detail {

double fi_widen_lo(double v, double eps) {
    if (!std::isfinite(v))
        return -INFINITY;
    double w = v >= 0.0 ? v * (1.0 - eps) : v * (1.0 + eps);
    if (w > 0.0 && w < kFltMinNorm)
        w = 0.0;
    else if (w < 0.0 && w > -kFltMinNorm)
        w = -kFltMinNorm;
    return w < -kFltMax ? -INFINITY : w;
}

double fi_widen_hi(double v, double eps) {
    if (!std::isfinite(v))
        return +INFINITY;
    double w = v >= 0.0 ? v * (1.0 + eps) : v * (1.0 - eps);
    if (w < 0.0 && w > -kFltMinNorm)
        w = 0.0;
    else if (w > 0.0 && w < kFltMinNorm)
        w = kFltMinNorm;
    return w > kFltMax ? +INFINITY : w;
}

FloatInfo fi_make(uint8_t flags, double lo, double hi, double min_abs) {
    FloatInfo r;
    r.state = 1;
    r.flags = flags;
    r.lo = lo;
    r.hi = hi;
    r.min_abs = min_abs;
    r.normalize();
    return r;
}

FloatInfo fi_range(double lo, double hi, bool no_neg_zero, double eps) {
    const double wlo = eps > 0.0 ? fi_widen_lo(lo, eps) : lo;
    const double whi = eps > 0.0 ? fi_widen_hi(hi, eps) : hi;
    uint8_t fl = FI_NO_NAN | (no_neg_zero ? FI_NO_NEG_ZERO : 0);
    if (std::isfinite(wlo) && wlo >= -kFltMax)
        fl |= FI_NO_NEG_INF;
    if (std::isfinite(whi) && whi <= kFltMax)
        fl |= FI_NO_POS_INF;
    return fi_make(fl, wlo, whi);
}

FloatInfo fi_meet(const FloatInfo& a, const FloatInfo& b) {
    if (a.unvisited())
        return b;
    if (b.unvisited())
        return a;
    const uint8_t fl = uint8_t(a.flags & b.flags);
    const double lo = (fl & FI_NO_NEG_INF) ? std::min(a.lo, b.lo) : -INFINITY;
    const double hi = (fl & FI_NO_POS_INF) ? std::max(a.hi, b.hi) : +INFINITY;
    const double ma = (fl & FI_NONZERO) ? std::min(a.min_abs, b.min_abs) : 0.0;
    return fi_make(fl, lo, hi, ma);
}

FloatInfo fi_intersect(const FloatInfo& a, const FloatInfo& b) {
    if (a.unvisited())
        return b;
    if (b.unvisited())
        return a;
    const uint8_t fl = uint8_t(a.flags | b.flags);
    const double lo = std::max(a.lo, b.lo);
    const double hi = std::min(a.hi, b.hi);
    if ((fl & FI_NO_NEG_INF) && (fl & FI_NO_POS_INF) && lo > hi)
        return a; // contradictory/dead guard: keep original sound fact
    const double ma = (fl & FI_NONZERO) ? std::max(a.min_abs, b.min_abs) : 0.0;
    return fi_make(fl, lo, hi, ma);
}

FloatInfo fi_const32(uint32_t k) {
    const uint32_t e = (k >> 23) & 0xffu;
    const bool neg = (k >> 31) != 0;
    if (e == 0xffu) {
        if ((k & 0x7fffffu) != 0)
            return FloatInfo::bottom();                                                // NaN
        return fi_make(FI_NO_NAN | FI_NONZERO | FI_NO_NEG_ZERO, -INFINITY, +INFINITY); // +-Inf
    }
    if (e == 0)
        return fi_make(uint8_t(FI_NO_NAN | FI_NO_NEG_INF | FI_NO_POS_INF | (neg ? 0 : FI_NO_NEG_ZERO)), 0.0, 0.0);
    float fv = 0.0f;
    memcpy(&fv, &k, 4);
    const double v = double(fv);
    return fi_make(FI_NO_NAN | FI_NO_NEG_INF | FI_NO_POS_INF | FI_NONZERO | FI_NO_NEG_ZERO, v, v);
}

uint32_t f16_to_f32_bits_const(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    if (e == 0x1fu)
        return s | 0x7f800000u | (m ? (0x00400000u | (m << 13)) : 0u);
    if (e == 0) {
        if (m == 0)
            return s;
        int exp = -14;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            exp--;
        }
        m &= 0x3ffu;
        return s | (uint32_t(exp + 127) << 23) | (m << 13);
    }
    return s | ((e + 112u) << 23) | (m << 13);
}

FloatInfo fi_abs(const FloatInfo& a) {
    if (a.unvisited())
        return a;
    if (!a.no_nan()) {
        const uint8_t ns = uint8_t(a.flags & FI_NO_SUBNORM);
        return ns ? fi_make(uint8_t(ns | FI_NO_NEG_ZERO), -INFINITY, +INFINITY) : FloatInfo::bottom();
    }
    double lo = a.min_abs;
    if (a.no_neg_inf() && a.lo > 0.0)
        lo = std::max(lo, a.lo);
    else if (a.no_pos_inf() && a.hi < 0.0)
        lo = std::max(lo, -a.hi);
    double hi = +INFINITY;
    uint8_t fl = uint8_t(FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO | (a.flags & (FI_NONZERO | FI_NO_SUBNORM)));
    if (a.is_finite()) {
        hi = std::max(std::fabs(a.lo), std::fabs(a.hi));
        fl |= FI_NO_POS_INF;
    }
    return fi_make(fl, lo, hi, a.min_abs);
}

FloatInfo fi_neg(const FloatInfo& a) {
    if (a.unvisited())
        return a;
    uint8_t fl = uint8_t(a.flags & (FI_NO_NAN | FI_NONZERO | FI_NO_SUBNORM));
    if (a.no_pos_inf())
        fl |= FI_NO_NEG_INF;
    if (a.no_neg_inf())
        fl |= FI_NO_POS_INF;
    if (a.flags & FI_NONZERO)
        fl |= FI_NO_NEG_ZERO;
    return fi_make(fl, a.no_pos_inf() ? -a.hi : -INFINITY, a.no_neg_inf() ? -a.lo : +INFINITY, a.min_abs);
}

FloatInfo fi_add(const FloatInfo& a, const FloatInfo& b) {
    if (a.unvisited() || b.unvisited())
        return FloatInfo::top();
    if (!a.no_nan() || !b.no_nan())
        return FloatInfo::bottom();
    uint8_t fl = FI_NO_NAN;
    double lo = -INFINITY, hi = +INFINITY;
    if (a.no_neg_inf() && b.no_neg_inf()) {
        lo = fi_widen_lo(a.lo + b.lo, 1e-5);
        if (std::isfinite(lo))
            fl |= FI_NO_NEG_INF;
    }
    if (a.no_pos_inf() && b.no_pos_inf()) {
        hi = fi_widen_hi(a.hi + b.hi, 1e-5);
        if (std::isfinite(hi))
            fl |= FI_NO_POS_INF;
    }
    if ((!a.no_pos_inf() && !b.no_neg_inf()) || (!a.no_neg_inf() && !b.no_pos_inf()))
        return FloatInfo::bottom(); // (+Inf) + (-Inf) could be NaN.
    if (a.no_neg_inf() && b.no_neg_inf() && a.lo >= 0.0 && b.lo >= 0.0 && ((a.flags | b.flags) & FI_NO_NEG_ZERO))
        fl |= FI_NO_NEG_ZERO;
    return fi_make(fl, lo, hi);
}

FloatInfo fi_mul(const FloatInfo& a, const FloatInfo& b, bool same_operand, bool is_legacy) {
    if (same_operand) {
        if (a.unvisited())
            return FloatInfo::top();
        if (!a.no_nan())
            return FloatInfo::bottom();
        double min_abs = a.min_abs;
        if (a.no_neg_inf() && a.lo > 0.0)
            min_abs = std::max(min_abs, a.lo);
        else if (a.no_pos_inf() && a.hi < 0.0)
            min_abs = std::max(min_abs, -a.hi);
        const double lo = fi_widen_lo(min_abs * min_abs, 1e-5);
        uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO;
        double hi = +INFINITY;
        if (a.is_finite()) {
            const double m = std::max(std::fabs(a.lo), std::fabs(a.hi));
            hi = fi_widen_hi(m * m, 1e-5);
            if (std::isfinite(hi))
                fl |= FI_NO_POS_INF;
        }
        return fi_make(fl, std::max(0.0, lo), hi);
    }
    if (a.unvisited() || b.unvisited())
        return FloatInfo::top();
    if (!a.is_finite() || !b.is_finite()) {
        if (a.no_nan() && b.no_nan()) {
            if (a.no_neg_inf() && b.no_neg_inf() && a.lo >= kFltMinNorm && b.lo >= kFltMinNorm)
                return fi_make(FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO, fi_widen_lo(a.lo * b.lo, 1e-5), +INFINITY);
            if (a.no_pos_inf() && b.no_pos_inf() && a.hi <= -kFltMinNorm && b.hi <= -kFltMinNorm)
                return fi_make(FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO, fi_widen_lo(a.hi * b.hi, 1e-5), +INFINITY);
            if (a.no_neg_inf() && b.no_pos_inf() && a.lo >= kFltMinNorm && b.hi <= -kFltMinNorm)
                return fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, fi_widen_hi(a.lo * b.hi, 1e-5));
            if (b.no_neg_inf() && a.no_pos_inf() && b.lo >= kFltMinNorm && a.hi <= -kFltMinNorm)
                return fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, fi_widen_hi(b.lo * a.hi, 1e-5));
            // Half-bounded product: finite signed `s` times half-bounded `u` (e.g. k * log2(FClamp01(x)) -> [-Inf,
            // hi]). When `s` may be 0, only `is_legacy` avoids 0 * (+-Inf) == NaN (legacy gives +0.0).
            auto half_scale = [&](const FloatInfo& s, const FloatInfo& u) -> FloatInfo {
                if (!s.is_finite())
                    return FloatInfo::bottom();
                const bool ok_zero = is_legacy || ((s.flags & FI_NONZERO) != 0);
                if (!ok_zero)
                    return FloatInfo::bottom();
                if (s.lo >= 0.0) {
                    if (u.no_pos_inf()) {
                        const double p = u.hi >= 0.0 ? s.hi * u.hi : (is_legacy && s.lo == 0.0 ? 0.0 : s.lo * u.hi);
                        const double whi = fi_widen_hi(p, 1e-5);
                        if (std::isfinite(whi))
                            return fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, whi);
                    }
                    if (u.no_neg_inf()) {
                        const double p = u.lo >= 0.0 ? s.lo * u.lo : s.hi * u.lo;
                        const double wlo = fi_widen_lo(p, 1e-5);
                        if (std::isfinite(wlo))
                            return fi_make(uint8_t(FI_NO_NAN | FI_NO_NEG_INF | (wlo >= 0.0 ? FI_NO_NEG_ZERO : 0)), wlo,
                                           +INFINITY);
                    }
                } else if (s.hi <= 0.0) {
                    if (u.no_neg_inf()) {
                        const double p = u.lo >= 0.0 ? (is_legacy && s.hi == 0.0 ? 0.0 : s.hi * u.lo) : s.lo * u.lo;
                        const double whi = fi_widen_hi(p, 1e-5);
                        if (std::isfinite(whi))
                            return fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, whi);
                    }
                    if (u.no_pos_inf()) {
                        const double p = u.hi <= 0.0 ? s.hi * u.hi : s.lo * u.hi;
                        const double wlo = fi_widen_lo(p, 1e-5);
                        if (std::isfinite(wlo))
                            return fi_make(uint8_t(FI_NO_NAN | FI_NO_NEG_INF | (wlo >= 0.0 ? FI_NO_NEG_ZERO : 0)), wlo,
                                           +INFINITY);
                    }
                }
                return FloatInfo::bottom();
            };
            FloatInfo res = FloatInfo::bottom();
            FloatInfo hs = half_scale(a, b);
            if (hs.flags)
                res = hs;
            else {
                hs = half_scale(b, a);
                if (hs.flags)
                    res = hs;
            }
            if ((a.flags & FI_NONZERO) && (b.flags & FI_NONZERO)) {
                const double mp = fi_widen_lo(a.min_abs * b.min_abs, 1e-5);
                if (a.min_abs > 0.0 && b.min_abs > 0.0 && mp >= kFltMinNorm) {
                    const FloatInfo nz = fi_make(FI_NO_NAN | FI_NONZERO | FI_NO_NEG_ZERO, -INFINITY, +INFINITY, mp);
                    res = res.flags ? fi_intersect(res, nz) : nz;
                }
            }
            if (res.flags)
                return res;
            if (a.is_fnz() || b.is_fnz() || (is_legacy && (a.is_finite() || b.is_finite())))
                return fi_make(FI_NO_NAN, -INFINITY, +INFINITY);
        }
        return FloatInfo::bottom();
    }
    const double p0 = a.lo * b.lo, p1 = a.lo * b.hi, p2 = a.hi * b.lo, p3 = a.hi * b.hi;
    const double lo = std::min(std::min(p0, p1), std::min(p2, p3));
    const double hi = std::max(std::max(p0, p1), std::max(p2, p3));
    const bool nnz = (a.lo >= 0.0 && (a.flags & FI_NO_NEG_ZERO) && b.lo >= 0.0 && (b.flags & FI_NO_NEG_ZERO)) ||
                     (a.hi <= -kFltMinNorm && b.hi <= -kFltMinNorm);
    FloatInfo r = fi_range(lo, hi, nnz, 1e-5);
    if ((a.flags & FI_NONZERO) && (b.flags & FI_NONZERO)) {
        const double ma = a.min_abs;
        const double mb = b.min_abs;
        const double mp = fi_widen_lo(ma * mb, 1e-5);
        if (ma > 0.0 && mb > 0.0 && mp >= kFltMinNorm) {
            r.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
            r.min_abs = std::max(r.min_abs, mp);
        }
    }
    r.normalize();
    return r;
}

FloatInfo fi_fmin(const FloatInfo& a, const FloatInfo& b) {
    if (a.unvisited() || b.unvisited())
        return FloatInfo::top();
    uint8_t fl = 0;
    if (a.no_nan() || b.no_nan())
        fl |= FI_NO_NAN;
    double hi = +INFINITY;
    if (a.no_nan() && a.no_pos_inf()) {
        hi = std::min(hi, a.hi);
        fl |= FI_NO_POS_INF;
    }
    if (b.no_nan() && b.no_pos_inf()) {
        hi = std::min(hi, b.hi);
        fl |= FI_NO_POS_INF;
    }
    double lo = -INFINITY;
    if (a.no_neg_inf() && b.no_neg_inf()) {
        lo = std::min(a.lo, b.lo);
        fl |= FI_NO_NEG_INF;
    }
    double ma = 0.0;
    if ((a.flags & FI_NONZERO) && (b.flags & FI_NONZERO)) {
        fl |= FI_NONZERO;
        ma = std::min(a.min_abs, b.min_abs);
    }
    if ((a.flags & FI_NO_NEG_ZERO) && (b.flags & FI_NO_NEG_ZERO))
        fl |= FI_NO_NEG_ZERO;
    if ((a.flags & FI_NO_SUBNORM) && (b.flags & FI_NO_SUBNORM))
        fl |= FI_NO_SUBNORM;
    return fi_make(fl, lo, hi, ma);
}

FloatInfo fi_fmax(const FloatInfo& a, const FloatInfo& b) {
    if (a.unvisited() || b.unvisited())
        return FloatInfo::top();
    uint8_t fl = 0;
    if (a.no_nan() || b.no_nan())
        fl |= FI_NO_NAN;
    double lo = -INFINITY;
    if (a.no_nan() && a.no_neg_inf()) {
        lo = std::max(lo, a.lo);
        fl |= FI_NO_NEG_INF;
    }
    if (b.no_nan() && b.no_neg_inf()) {
        lo = std::max(lo, b.lo);
        fl |= FI_NO_NEG_INF;
    }
    double hi = +INFINITY;
    if (a.no_pos_inf() && b.no_pos_inf()) {
        hi = std::max(a.hi, b.hi);
        fl |= FI_NO_POS_INF;
    }
    double ma = 0.0;
    if ((a.flags & FI_NONZERO) && (b.flags & FI_NONZERO)) {
        fl |= FI_NONZERO;
        ma = std::min(a.min_abs, b.min_abs);
    }
    if ((a.no_nan() && a.no_neg_inf() && a.lo >= 0.0 && (a.flags & FI_NO_NEG_ZERO)) ||
        (b.no_nan() && b.no_neg_inf() && b.lo >= 0.0 && (b.flags & FI_NO_NEG_ZERO)) ||
        ((a.flags & FI_NO_NEG_ZERO) && (b.flags & FI_NO_NEG_ZERO)))
        fl |= FI_NO_NEG_ZERO;
    if ((a.flags & FI_NO_SUBNORM) && (b.flags & FI_NO_SUBNORM))
        fl |= FI_NO_SUBNORM;
    return fi_make(fl, lo, hi, ma);
}
ValueId strip_f32_copy_bc(const IrModule& m, ValueId v) {
    for (int d = 0; d < 8 && v && v < m.insts.size(); d++) {
        const IrInst& ins = m.insts[v];
        if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] &&
            (m.insts[ins.args[0]].ty == Ty::U32 || m.insts[ins.args[0]].ty == Ty::F32))
            v = ins.args[0];
        else
            break;
    }
    return v;
}
F32SignAbs peel_f32_sign_abs(const IrModule& m, ValueId v) {
    F32SignAbs r;
    for (int d = 0; d < 12 && v && v < m.insts.size(); d++) {
        v = strip_f32_copy_bc(m, v);
        const IrInst& ins = m.insts[v];
        uint32_t k = 0;
        ValueId src = 0;
        if (ins.op == Op::FNeg && ins.args[0]) {
            if (!r.has_abs)
                r.has_neg = !r.has_neg;
            v = ins.args[0];
            continue;
        } else if (ins.op == Op::FAbs && ins.args[0]) {
            r.has_abs = true;
            v = ins.args[0];
            continue;
        } else if (ins.op == Op::IXor) {
            if (m.is_const32(ins.args[1], k) && k == 0x80000000u)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x80000000u)
                src = ins.args[1];
            if (src) {
                if (!r.has_abs)
                    r.has_neg = !r.has_neg;
                v = src;
                continue;
            }
        } else if (ins.op == Op::IAnd) {
            if (m.is_const32(ins.args[1], k) && k == 0x7fffffffu)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x7fffffffu)
                src = ins.args[1];
            if (src) {
                r.has_abs = true;
                v = src;
                continue;
            }
        } else if (ins.op == Op::IOr) {
            if (m.is_const32(ins.args[1], k) && k == 0x80000000u)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x80000000u)
                src = ins.args[1];
            if (src) {
                if (!r.has_abs) {
                    r.has_abs = true;
                    r.has_neg = !r.has_neg;
                }
                v = src;
                continue;
            }
        }
        break;
    }
    r.base = strip_f32_copy_bc(m, v);
    return r;
}

FloatInfo fi_from_known_bits(KnownBits32 kb) {
    if (kb.conflict())
        return FloatInfo::bottom();
    if (kb.is_const())
        return fi_const32(kb.one);
    // At least one exponent bit guaranteed 0 -> exp != 0xff -> strictly finite (never Inf or NaN)!
    if ((kb.zero & 0x7f800000u) == 0u)
        return FloatInfo::bottom();
    const uint32_t max_mag_bits = (~kb.zero) & 0x7fffffffu;
    const uint32_t min_mag_bits = kb.one & 0x7fffffffu;
    float fmax = 0.0f, fmin = 0.0f;
    if (max_mag_bits >= 0x00800000u)
        memcpy(&fmax, &max_mag_bits, 4);
    if (min_mag_bits >= 0x00800000u)
        memcpy(&fmin, &min_mag_bits, 4);
    const double dmax = double(fmax), dmin = double(fmin);
    const bool nonneg = (kb.zero & 0x80000000u) != 0u;
    const bool neg = (kb.one & 0x80000000u) != 0u;
    const bool nz = (kb.one & 0x7f800000u) != 0u;
    const double lo = nonneg ? dmin : -dmax;
    const double hi = neg ? -dmin : dmax;
    uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_POS_INF;
    if (nonneg || nz)
        fl |= FI_NO_NEG_ZERO;
    if (nz)
        fl |= FI_NONZERO;
    return fi_make(fl, lo, hi, nz ? std::max(kFltMinNorm, dmin) : 0.0);
}
CorrelForm analyze_correl_form(const IrModule& m, ValueId v, const std::vector<FloatInfo>& fact) {
    CorrelForm out;
    if (!v || v >= m.insts.size())
        return out;
    const F32SignAbs sa = peel_f32_sign_abs(m, v);
    if (!sa.base || sa.base >= m.insts.size())
        return out;
    const IrInst& ins = m.insts[sa.base];

    auto make_linear = [&](ValueId base_v, double c_min, double c_max, double d_max) -> CorrelForm {
        CorrelForm r;
        if (!base_v || c_min < kFltMinNorm || !std::isfinite(c_max) || c_max > kFltMax || !std::isfinite(d_max) ||
            d_max > kFltMax)
            return r;
        r.base = base_v;
        r.hi_zero_abs = ((d_max + 2.0 * kFltMinNorm) / c_min) * (1.0 + 1e-4);
        const double num = kFltMax * 0.999 - d_max;
        r.lo_bad_abs = num > 0.0 ? (num / c_max) : 0.0;
        r.nan_can_be_zero = false;
        r.inf_can_be_zero = false;
        r.valid = true;
        return r;
    };

    auto make_quad = [&](ValueId base_v, double c_abs, double d_abs) -> CorrelForm {
        CorrelForm r;
        if (!base_v || c_abs < kFltMinNorm || !std::isfinite(c_abs) || c_abs > kFltMax || !std::isfinite(d_abs) ||
            d_abs > kFltMax)
            return r;
        r.base = base_v;
        r.hi_zero_abs = std::sqrt((d_abs + 2.0 * kFltMinNorm) / c_abs) * (1.0 + 1e-4);
        const double max_sq_c = (kFltMax * 0.999 - d_abs) / c_abs;
        const double max_sq = std::min(kFltMax * 0.999, max_sq_c);
        r.lo_bad_abs = max_sq > 0.0 ? std::sqrt(max_sq) : 0.0;
        r.nan_can_be_zero = false;
        r.inf_can_be_zero = false;
        r.valid = true;
        return r;
    };

    auto match_fnz_scale = [&](ValueId sv, double& c_min, double& c_max) -> bool {
        uint32_t k = 0;
        if (m.is_const32(sv, k)) {
            const FloatInfo fk = fi_const32(k);
            if (!fk.is_fnz())
                return false;
            c_min = c_max = std::fabs(fk.lo);
            return true;
        }
        if (sv && sv < fact.size() && fact[sv].is_fnz()) {
            const FloatInfo& ff = fact[sv];
            const double lo_a = ff.min_abs;
            const double hi_a = std::max(std::fabs(ff.lo), std::fabs(ff.hi));
            if (lo_a >= kFltMinNorm && std::isfinite(hi_a) && hi_a <= kFltMax) {
                c_min = lo_a;
                c_max = hi_a;
                return true;
            }
        }
        return false;
    };

    // Match `±(x * x)` (same base, same-abs) with exact sign `sq_sign` (+1 for +x^2, -1 for -x^2).
    auto match_square = [&](ValueId sqv, ValueId& xbase, double& sq_sign) -> bool {
        const F32SignAbs sq_sa = peel_f32_sign_abs(m, sqv);
        if (!sq_sa.base || sq_sa.base >= m.insts.size())
            return false;
        const IrInst& si = m.insts[sq_sa.base];
        if (si.op != Op::FMul && si.op != Op::FMulLegacy)
            return false;
        const F32SignAbs s0 = peel_f32_sign_abs(m, si.args[0]);
        const F32SignAbs s1 = peel_f32_sign_abs(m, si.args[1]);
        if (!s0.base || s0.base != s1.base || s0.has_abs != s1.has_abs)
            return false;
        xbase = s0.base;
        double sg = (s0.has_neg == s1.has_neg) ? 1.0 : -1.0;
        if (sq_sa.has_abs)
            sg = 1.0;
        if (sq_sa.has_neg)
            sg = -sg;
        sq_sign = sg;
        return true;
    };

    // Match `d + c * x^2` with constant finite `d` and constant finite non-zero `c`.
    auto match_quad_expr = [&](ValueId qv, ValueId& xbase, double& c_val, double& d_val) -> bool {
        const F32SignAbs qsa = peel_f32_sign_abs(m, qv);
        if (!qsa.base || qsa.base >= m.insts.size())
            return false;
        const IrInst& qi = m.insts[qsa.base];
        double sg_x2 = 0.0;
        if (match_square(qv, xbase, sg_x2)) {
            c_val = sg_x2;
            d_val = 0.0;
            return true;
        }
        if (qsa.has_abs)
            return false;
        const double outer_neg = qsa.has_neg ? -1.0 : 1.0;
        if (qi.op == Op::FFma || qi.op == Op::FMad || qi.op == Op::FMadLegacy) {
            uint32_t kd = 0;
            if (!m.is_const32(qi.args[2], kd))
                return false;
            const FloatInfo fd = fi_const32(kd);
            if (!fd.is_finite())
                return false;
            const F32SignAbs s0 = peel_f32_sign_abs(m, qi.args[0]);
            const F32SignAbs s1 = peel_f32_sign_abs(m, qi.args[1]);
            if (s0.base && s0.base == s1.base && s0.has_abs == s1.has_abs) {
                xbase = s0.base;
                c_val = outer_neg * ((s0.has_neg == s1.has_neg) ? 1.0 : -1.0);
                d_val = outer_neg * fd.lo;
                return true;
            }
            // Also `c * (x^2) + d`
            uint32_t kc = 0;
            ValueId sq_arg = 0;
            if (m.is_const32(qi.args[0], kc))
                sq_arg = qi.args[1];
            else if (m.is_const32(qi.args[1], kc))
                sq_arg = qi.args[0];
            if (sq_arg && match_square(sq_arg, xbase, sg_x2)) {
                const FloatInfo fc = fi_const32(kc);
                if (fc.is_fnz()) {
                    c_val = outer_neg * fc.lo * sg_x2;
                    d_val = outer_neg * fd.lo;
                    return true;
                }
            }
        } else if (qi.op == Op::FAdd || qi.op == Op::FSub) {
            const double sub_sg = (qi.op == Op::FSub) ? -1.0 : 1.0;
            uint32_t kd = 0;
            if (m.is_const32(qi.args[0], kd) && match_square(qi.args[1], xbase, sg_x2)) {
                const FloatInfo fd = fi_const32(kd);
                if (fd.is_finite()) {
                    c_val = outer_neg * sub_sg * sg_x2;
                    d_val = outer_neg * fd.lo;
                    return true;
                }
            }
            if (m.is_const32(qi.args[1], kd) && match_square(qi.args[0], xbase, sg_x2)) {
                const FloatInfo fd = fi_const32(kd);
                if (fd.is_finite()) {
                    c_val = outer_neg * sg_x2;
                    d_val = outer_neg * sub_sg * fd.lo;
                    return true;
                }
            }
        } else if (qi.op == Op::FMul || qi.op == Op::FMulLegacy) {
            uint32_t kc = 0;
            ValueId sq_arg = 0;
            if (m.is_const32(qi.args[0], kc))
                sq_arg = qi.args[1];
            else if (m.is_const32(qi.args[1], kc))
                sq_arg = qi.args[0];
            if (sq_arg && match_square(sq_arg, xbase, sg_x2)) {
                const FloatInfo fc = fi_const32(kc);
                if (fc.is_fnz()) {
                    c_val = outer_neg * fc.lo * sg_x2;
                    d_val = 0.0;
                    return true;
                }
            }
        }
        return false;
    };

    // 1. FSqrt(d - c * x^2) with c > 0, d > 0 (e.g. sqrt(2 - x^2) * x):
    if (ins.op == Op::FSqrt) {
        ValueId xbase = 0;
        double c_val = 0.0, d_val = 0.0;
        if (match_quad_expr(ins.args[0], xbase, c_val, d_val) && c_val <= -kFltMinNorm && d_val >= kFltMinNorm) {
            const double c_pos = -c_val;
            out.base = xbase;
            out.hi_zero_abs = std::sqrt((d_val + 2.0 * kFltMinNorm) / c_pos) * (1.0 + 1e-4);
            out.lo_bad_abs = std::sqrt(std::max(0.0, (d_val * 0.9999) / c_pos));
            out.nan_can_be_zero = false;
            out.inf_can_be_zero = false;
            out.valid = true;
            return out;
        }
    }

    // 2. Quadratic `c * x^2 + d` (e.g. `x^2`, `2.0 - x^2`):
    {
        ValueId xbase = 0;
        double c_val = 0.0, d_val = 0.0;
        if (match_quad_expr(v, xbase, c_val, d_val))
            return make_quad(xbase, std::fabs(c_val), std::fabs(d_val));
    }

    // 3. Linear `c * x + d`:
    if (ins.op == Op::FMul || ins.op == Op::FMulLegacy) {
        double c_min = 0.0, c_max = 0.0;
        if (match_fnz_scale(ins.args[0], c_min, c_max))
            return make_linear(peel_f32_sign_abs(m, ins.args[1]).base, c_min, c_max, 0.0);
        if (match_fnz_scale(ins.args[1], c_min, c_max))
            return make_linear(peel_f32_sign_abs(m, ins.args[0]).base, c_min, c_max, 0.0);
    } else if (ins.op == Op::FOutMod && (ins.sub >= 1 && ins.sub <= 3)) {
        const double sc = ins.sub == 1 ? 2.0 : (ins.sub == 2 ? 4.0 : 0.5);
        return make_linear(peel_f32_sign_abs(m, ins.args[0]).base, sc, sc, 0.0);
    } else if (ins.op == Op::FAdd || ins.op == Op::FSub) {
        uint32_t kd = 0;
        ValueId xarg = 0;
        if (m.is_const32(ins.args[1], kd))
            xarg = ins.args[0];
        else if (m.is_const32(ins.args[0], kd))
            xarg = ins.args[1];
        if (xarg) {
            const FloatInfo fd = fi_const32(kd);
            if (fd.is_finite())
                return make_linear(peel_f32_sign_abs(m, xarg).base, 1.0, 1.0, std::fabs(fd.lo));
        }
    } else if (ins.op == Op::FFma || ins.op == Op::FMad || ins.op == Op::FMadLegacy) {
        uint32_t kd = 0;
        if (m.is_const32(ins.args[2], kd)) {
            const FloatInfo fd = fi_const32(kd);
            if (fd.is_finite()) {
                double c_min = 0.0, c_max = 0.0;
                if (match_fnz_scale(ins.args[0], c_min, c_max))
                    return make_linear(peel_f32_sign_abs(m, ins.args[1]).base, c_min, c_max, std::fabs(fd.lo));
                if (match_fnz_scale(ins.args[1], c_min, c_max))
                    return make_linear(peel_f32_sign_abs(m, ins.args[0]).base, c_min, c_max, std::fabs(fd.lo));
            }
        }
    }

    // 4. Direct identity `±x` / `±|x|`:
    return make_linear(sa.base, 1.0, 1.0, 0.0);
}

bool same_source_fmul_safe(const IrModule& m, ValueId va, ValueId vb, const std::vector<FloatInfo>& fact) {
    const F32SignAbs pa = peel_f32_sign_abs(m, va), pb = peel_f32_sign_abs(m, vb);
    if (pa.base && pa.base == pb.base)
        return true; // |a| == |b| for all bit patterns -> 0*Inf and 0*NaN impossible
    const CorrelForm ea = analyze_correl_form(m, va, fact);
    const CorrelForm eb = analyze_correl_form(m, vb, fact);
    auto check_pair = [](const CorrelForm& x, const CorrelForm& y) {
        return x.valid && y.valid && x.base == y.base && !x.nan_can_be_zero && !y.nan_can_be_zero &&
               !x.inf_can_be_zero && !y.inf_can_be_zero && x.hi_zero_abs < y.lo_bad_abs && y.hi_zero_abs < x.lo_bad_abs;
    };
    if (check_pair(ea, eb))
        return true;
    // Also check if one operand is the direct base of the other (e.g. `sqrt(2 - x^2)` * `x` where `x` itself matched a
    // deeper sub-expression!).
    if (ea.valid && ea.base == pb.base) {
        CorrelForm id_b;
        id_b.base = pb.base;
        id_b.hi_zero_abs = 2.0 * kFltMinNorm * (1.0 + 1e-4);
        id_b.lo_bad_abs = kFltMax * 0.999;
        id_b.valid = true;
        if (check_pair(ea, id_b))
            return true;
    }
    if (eb.valid && eb.base == pa.base) {
        CorrelForm id_a;
        id_a.base = pa.base;
        id_a.hi_zero_abs = 2.0 * kFltMinNorm * (1.0 + 1e-4);
        id_a.lo_bad_abs = kFltMax * 0.999;
        id_a.valid = true;
        if (check_pair(id_a, eb))
            return true;
    }
    return false;
}

bool is_same_sign_square(const IrModule& m, ValueId va, ValueId vb) {
    const F32SignAbs pa = peel_f32_sign_abs(m, va), pb = peel_f32_sign_abs(m, vb);
    return pa.base && pa.base == pb.base && pa.has_abs == pb.has_abs && pa.has_neg == pb.has_neg;
}
F32SignAbs peel_f32_sign_abs_ctx(const PredCtx& pctx, ValueId v) {
    const IrModule& m = pctx.m;
    F32SignAbs r;
    for (int d = 0; d < 12 && v && v < m.insts.size(); d++) {
        v = pctx.strip_exec(v);
        const IrInst& ins = m.insts[v];
        uint32_t k = 0;
        ValueId src = 0;
        if (ins.op == Op::FNeg && ins.args[0]) {
            if (!r.has_abs)
                r.has_neg = !r.has_neg;
            v = ins.args[0];
            continue;
        } else if (ins.op == Op::FAbs && ins.args[0]) {
            r.has_abs = true;
            v = ins.args[0];
            continue;
        } else if (ins.op == Op::IXor) {
            if (m.is_const32(ins.args[1], k) && k == 0x80000000u)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x80000000u)
                src = ins.args[1];
            if (src) {
                if (!r.has_abs)
                    r.has_neg = !r.has_neg;
                v = src;
                continue;
            }
        } else if (ins.op == Op::IAnd) {
            if (m.is_const32(ins.args[1], k) && k == 0x7fffffffu)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x7fffffffu)
                src = ins.args[1];
            if (src) {
                r.has_abs = true;
                v = src;
                continue;
            }
        } else if (ins.op == Op::IOr) {
            if (m.is_const32(ins.args[1], k) && k == 0x80000000u)
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k) && k == 0x80000000u)
                src = ins.args[1];
            if (src) {
                if (!r.has_abs) {
                    r.has_abs = true;
                    r.has_neg = !r.has_neg;
                }
                v = src;
                continue;
            }
        }
        break;
    }
    r.base = pctx.strip_exec(v);
    return r;
}

void push_pred_fact(const PredCtx& pctx, ValueId target, const FloatInfo& ref, std::vector<PredFact>& out, int depth) {
    const IrModule& m = pctx.m;
    if (!target || target >= m.insts.size() || !ref.valid() || ref.flags == 0 || depth > 8)
        return;
    target = strip_f32_copy_bc(m, target);
    bool existed = false;
    for (PredFact& pf : out) {
        if (pf.val == target) {
            pf.refine = fi_intersect(pf.refine, ref);
            existed = true;
            break;
        }
    }
    if (!existed && out.size() < 24)
        out.push_back({target, ref});
    const ValueId peeled = pctx.strip_exec(target);
    if (peeled != target)
        push_pred_fact(pctx, peeled, ref, out, depth + 1);
    if (existed)
        return;
    // Propagate through fabs (FAbs / IAnd 0x7fffffff) and fneg (FNeg / IXor 0x80000000) to the underlying value!
    const IrInst& ti = m.insts[target];
    if (ti.op == Op::FNeg && ti.args[0]) {
        push_pred_fact(pctx, ti.args[0], fi_neg(ref), out, depth + 1);
    } else if (ti.op == Op::FAbs && ti.args[0]) {
        uint8_t fl = ref.flags & (FI_NO_NAN | FI_NONZERO);
        double lo = -INFINITY, hi = +INFINITY;
        if (ref.no_nan() && ref.no_pos_inf() && ref.hi >= 0.0) {
            fl |= FI_NO_NEG_INF | FI_NO_POS_INF;
            lo = -ref.hi;
            hi = ref.hi;
        }
        if (ref.no_nan() && ref.no_neg_inf() && ref.lo >= kFltMinNorm)
            fl |= FI_NONZERO;
        if (fl)
            push_pred_fact(pctx, ti.args[0], fi_make(fl, lo, hi), out, depth + 1);
    } else if (ti.op == Op::IXor) {
        uint32_t k = 0;
        ValueId src = 0;
        if (m.is_const32(ti.args[1], k) && k == 0x80000000u)
            src = ti.args[0];
        else if (m.is_const32(ti.args[0], k) && k == 0x80000000u)
            src = ti.args[1];
        if (src)
            push_pred_fact(pctx, src, fi_neg(ref), out, depth + 1);
    } else if (ti.op == Op::IAnd) {
        uint32_t k = 0;
        ValueId src = 0;
        if (m.is_const32(ti.args[1], k) && k == 0x7fffffffu)
            src = ti.args[0];
        else if (m.is_const32(ti.args[0], k) && k == 0x7fffffffu)
            src = ti.args[1];
        if (src) {
            uint8_t fl = ref.flags & (FI_NO_NAN | FI_NONZERO);
            double lo = -INFINITY, hi = +INFINITY;
            if (ref.no_nan() && ref.no_pos_inf() && ref.hi >= 0.0) {
                fl |= FI_NO_NEG_INF | FI_NO_POS_INF;
                lo = -ref.hi;
                hi = ref.hi;
            }
            if (ref.no_nan() && ref.no_neg_inf() && ref.lo >= kFltMinNorm)
                fl |= FI_NONZERO;
            if (fl)
                push_pred_fact(pctx, src, fi_make(fl, lo, hi), out, depth + 1);
        }
    }
}

void extract_pred_facts(const PredCtx& pctx, ValueId pred, bool truth, std::vector<PredFact>& out, int depth) {
    const IrModule& m = pctx.m;
    const std::vector<FloatInfo>* cur_facts = pctx.cur_facts;
    if (!pred || pred >= m.insts.size() || depth > 8 || out.size() >= 24)
        return;
    const IrInst& ins = m.insts[pred];
    if (ins.op == Op::Copy) {
        extract_pred_facts(pctx, ins.args[0], truth, out, depth + 1);
        return;
    }
    if (ins.op == Op::LNot) {
        extract_pred_facts(pctx, ins.args[0], !truth, out, depth + 1);
        return;
    }
    if (truth && ins.op == Op::LAnd) {
        extract_pred_facts(pctx, ins.args[0], true, out, depth + 1);
        extract_pred_facts(pctx, ins.args[1], true, out, depth + 1);
        return;
    }
    if (!truth && ins.op == Op::LAnd) {
        // Under known-true context: (A && B) == false and A == true  ==>  B == false.
        if (pctx.known_true(ins.args[0]))
            extract_pred_facts(pctx, ins.args[1], false, out, depth + 1);
        else if (pctx.known_true(ins.args[1]))
            extract_pred_facts(pctx, ins.args[0], false, out, depth + 1);
        return;
    }
    if (!truth && ins.op == Op::LOr) {
        extract_pred_facts(pctx, ins.args[0], false, out, depth + 1);
        extract_pred_facts(pctx, ins.args[1], false, out, depth + 1);
        return;
    }
    if (truth && ins.op == Op::LOr) {
        // Under known-false context: (A || B) == true and A == false  ==>  B == true.
        if (pctx.known_false(ins.args[0]))
            extract_pred_facts(pctx, ins.args[1], true, out, depth + 1);
        else if (pctx.known_false(ins.args[1]))
            extract_pred_facts(pctx, ins.args[0], true, out, depth + 1);
        return;
    }
    if (ins.op == Op::FCmp) {
        // RDNA2 VOPC 0..15: !(p) === (15 - p) exactly; ordered predicates are 1..7, unordered equivalents are 9..14.
        uint8_t p = uint8_t(ins.sub & 15u);
        if (!truth)
            p = uint8_t(15u - p);
        const ValueId a0 = ins.args[0], a1 = ins.args[1];
        if (p >= 9 && p <= 14 && (cur_facts || pctx.memo_facts)) {
            auto known_no_nan = [&](ValueId v) {
                uint32_t kv = 0;
                if (m.is_const32(v, kv))
                    return fi_const32(kv).no_nan();
                if (const FloatInfo* fv = pctx.fact_of(v); fv && fv->no_nan())
                    return true;
                const ValueId pv = pctx.strip_exec(v);
                if (pv != v) {
                    if (m.is_const32(pv, kv))
                        return fi_const32(kv).no_nan();
                    if (const FloatInfo* fv = pctx.fact_of(pv); fv && fv->no_nan())
                        return true;
                }
                return false;
            };
            if (known_no_nan(a0) && known_no_nan(a1))
                p = uint8_t(p - 8u);
        }
        if (p < 1 || p > 7)
            return;
        push_pred_fact(pctx, a0, fi_make(FI_NO_NAN, -INFINITY, +INFINITY), out);
        push_pred_fact(pctx, a1, fi_make(FI_NO_NAN, -INFINITY, +INFINITY), out);
        uint32_t k = 0;
        ValueId x = 0;
        static constexpr uint8_t kSwap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        if (m.is_const32(a1, k)) {
            x = a0;
        } else if (m.is_const32(a0, k)) {
            x = a1;
            p = kSwap[p];
        } else {
            if (cur_facts || pctx.memo_facts) {
                auto refine_against = [&](ValueId lhs, ValueId rhs, uint8_t op_p) {
                    const ValueId pr = pctx.strip_exec(rhs);
                    const FloatInfo* fp = pctx.fact_of(pr);
                    if (!fp)
                        fp = pctx.fact_of(rhs);
                    if (!fp || !fp->valid() || !fp->no_nan())
                        return;
                    const FloatInfo& fr = *fp;
                    switch (op_p) {
                    case 1: // lhs < rhs
                        if (fr.no_pos_inf()) {
                            const double hi = (fr.hi == 0.0) ? -kFltMinNorm : fr.hi;
                            uint8_t fl = FI_NO_NAN | FI_NO_POS_INF;
                            if (fr.hi <= 0.0)
                                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
                            push_pred_fact(pctx, lhs, fi_make(fl, -INFINITY, hi), out);
                        }
                        break;
                    case 2: // lhs == rhs
                        push_pred_fact(pctx, lhs, fr, out);
                        break;
                    case 3: // lhs <= rhs
                        if (fr.no_pos_inf())
                            push_pred_fact(pctx, lhs, fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, fr.hi), out);
                        break;
                    case 4: // lhs > rhs
                        if (fr.no_neg_inf()) {
                            const double lo = (fr.lo == 0.0) ? kFltMinNorm : fr.lo;
                            uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF;
                            if (fr.lo >= 0.0)
                                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
                            push_pred_fact(pctx, lhs, fi_make(fl, lo, +INFINITY), out);
                        }
                        break;
                    case 6: // lhs >= rhs
                        if (fr.no_neg_inf())
                            push_pred_fact(pctx, lhs, fi_make(FI_NO_NAN | FI_NO_NEG_INF, fr.lo, +INFINITY), out);
                        break;
                    default:
                        break;
                    }
                };
                refine_against(a0, a1, p);
                refine_against(a1, a0, kSwap[p]);
            }
            return;
        }
        const FloatInfo fk = fi_const32(k);
        if (!fk.is_finite())
            return;
        const double c = fk.lo;
        switch (p) {
        case 1: { // x < c (ordered)
            const double hi = (c == 0.0) ? -kFltMinNorm : c;
            uint8_t fl = FI_NO_NAN | FI_NO_POS_INF;
            if (c <= 0.0)
                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
            push_pred_fact(pctx, x, fi_make(fl, -INFINITY, hi), out);
            break;
        }
        case 2: { // x == c (ordered)
            uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_POS_INF;
            if (c != 0.0)
                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
            push_pred_fact(pctx, x, fi_make(fl, c, c), out);
            break;
        }
        case 3: // x <= c (ordered)
            push_pred_fact(pctx, x, fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, c), out);
            break;
        case 4: { // x > c (ordered)
            const double lo = (c == 0.0) ? kFltMinNorm : c;
            uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF;
            if (c >= 0.0)
                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
            push_pred_fact(pctx, x, fi_make(fl, lo, +INFINITY), out);
            break;
        }
        case 5: // x != c (ordered)
            if (c == 0.0)
                push_pred_fact(pctx, x, fi_make(FI_NO_NAN | FI_NONZERO | FI_NO_NEG_ZERO, -INFINITY, +INFINITY), out);
            break;
        case 6: // x >= c (ordered)
            push_pred_fact(pctx, x, fi_make(FI_NO_NAN | FI_NO_NEG_INF, c, +INFINITY), out);
            break;
        default:
            break;
        }
        return;
    }
    if (ins.op == Op::FClass) {
        uint32_t mask = 0;
        if (!m.is_const32(ins.args[1], mask))
            return;
        const uint32_t m10 = (truth ? mask : ~mask) & 0x3ffu;
        uint8_t fl = 0;
        double lo = -INFINITY, hi = +INFINITY;
        if ((m10 & 0x003u) == 0)
            fl |= FI_NO_NAN;
        if ((m10 & 0x004u) == 0) {
            fl |= FI_NO_NEG_INF;
            lo = -kFltMax;
        }
        if ((m10 & 0x200u) == 0) {
            fl |= FI_NO_POS_INF;
            hi = +kFltMax;
        }
        if ((m10 & 0x0f0u) == 0)
            fl |= FI_NONZERO;
        if ((m10 & 0x030u) == 0)
            fl |= FI_NO_NEG_ZERO;
        if ((m10 & 0x03cu) == 0) {
            fl |= FI_NO_NEG_INF;
            lo = (m10 & 0x0c0u) == 0 ? kFltMinNorm : 0.0;
        }
        if ((m10 & 0x3c0u) == 0) {
            fl |= FI_NO_POS_INF;
            hi = (m10 & 0x030u) == 0 ? -kFltMinNorm : 0.0;
        }
        if (fl)
            push_pred_fact(pctx, ins.args[0], fi_make(fl, lo, hi), out);
    }
}

} // namespace xlat::ir::fold_detail
