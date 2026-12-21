// Monotone interval + float-classification dataflow proving finite / finite-non-zero f32 values for FMulLegacy
// and CvtF16F32NoNaN upgrades (prove_fmul_fnz): seeding, known-bits, transfer rules, forward fixpoint, and
// on-demand observed-exec evaluation.
#include "pass_fold_fnz_internal.h"
#include "spv_mem_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

using namespace fold_detail;
using namespace fnz_detail;

namespace {

thread_local std::span<const RootBufferMetaFact> g_fold_root_buf_meta{};

bool is_stage5_fp_target(Op op) {
    switch (op) {
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FMad:
    case Op::FFloor:
    case Op::FCeil:
    case Op::FFract:
    case Op::CvtI32F32:
    case Op::CvtU32F32:
    case Op::CvtF32F16:
    case Op::CvtUByteF32:
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FMed3:
    case Op::FClamp01:
    case Op::FClampOrd:
    case Op::FOutMod:
    case Op::FLog2:
    case Op::FSin:
    case Op::FCos:
    case Op::FCmp:
    case Op::FClass:
        return true;
    default:
        return false;
    }
}

bool is_flushing_f32_op(Op op) {
    switch (op) {
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FMulLegacy:
    case Op::FFma:
    case Op::FMad:
    case Op::FMadLegacy:
    case Op::FFmaMixF32:
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FMed3:
    case Op::FClamp01:
    case Op::FClampOrd:
    case Op::FOutMod:
    case Op::FFloor:
    case Op::FCeil:
    case Op::FTrunc:
    case Op::FRndNE:
    case Op::FFract:
    case Op::FRcp:
    case Op::FRcpIflag:
    case Op::FRsq:
    case Op::FSqrt:
    case Op::FExp2:
    case Op::FLog2:
    case Op::FSin:
    case Op::FCos:
    case Op::FCubeId:
    case Op::FCubeMa:
    case Op::CvtF32I32:
    case Op::CvtF32U32:
    case Op::CvtUByteF32:
    case Op::CvtF32F16:
    case Op::CvtF32F64:
        return true;
    default:
        return false;
    }
}

FloatInfo tbuf_norm_info(uint32_t fmt) {
    if (fmt == 0u || fmt >= 78u)
        return FloatInfo::bottom();
    switch (mem::kBufFmt[fmt].kind) {
    case mem::FK_UNORM:
        return fi_range(0.0, 1.0, true); // FK_UNORM: [0, 1]
    case mem::FK_SNORM:
        return fi_range(-1.0, 1.0, false); // FK_SNORM: [-1, 1]
    default:
        return FloatInfo::bottom();
    }
}

template <typename ReadOp>
FloatInfo f16_operand_info(FnzProver& p, ValueId v, uint32_t opsel_hi_bit, bool ab, bool ng, const ReadOp& read_op,
                           int depth = 0) {
    const IrModule& m = p.m;
    const size_t ni = p.ni;
    if (!v || v >= ni || depth > 6)
        return FloatInfo::bottom();
    uint32_t k = 0;
    if (m.is_const32(v, k)) {
        uint16_t h = uint16_t(opsel_hi_bit ? (k >> 16) : (k & 0xffffu));
        if (ab)
            h &= 0x7fffu;
        if (ng)
            h ^= 0x8000u;
        return fi_const32(f16_to_f32_bits_const(h));
    }
    const ValueId sv = strip_f32_copy_bc(m, v);
    const IrInst& si = m.insts[sv];
    if (opsel_hi_bit == 0 && si.op == Op::ILShr && m.is_const32(si.args[1], k) && (k & 31u) == 16u)
        return f16_operand_info(p, si.args[0], 1u, ab, ng, read_op, depth + 1);
    if (opsel_hi_bit == 0 && si.op == Op::IAnd && m.is_const32(si.args[1], k) && k == 0xffffu)
        return f16_operand_info(p, si.args[0], 0u, ab, ng, read_op, depth + 1);
    if (si.op == Op::Select || si.op == Op::LaneSelect) {
        const FloatInfo ft = f16_operand_info(p, si.args[1], opsel_hi_bit, ab, ng, read_op, depth + 1);
        const FloatInfo ff = f16_operand_info(p, si.args[2], opsel_hi_bit, ab, ng, read_op, depth + 1);
        return fi_meet(ft, ff);
    }
    FloatInfo r = FloatInfo::bottom();
    if (si.op == Op::CvtF16F32NoNaN && opsel_hi_bit == 0) {
        r = fi_range(-65504.0, 65504.0, false);
    } else if (si.op == Op::CvtF16F32 && opsel_hi_bit == 0) {
        const FloatInfo src = read_op(si.args[0]);
        if (src.unvisited())
            return FloatInfo::top();
        if (src.is_finite() && src.lo >= -65504.0 && src.hi <= 65504.0)
            r = fi_range(src.lo, src.hi, src.lo >= 0.0 && (src.flags & FI_NO_NEG_ZERO), 1e-3);
    } else if (si.op == Op::CvtPkRtzF16F32) {
        const FloatInfo src = read_op(si.args[opsel_hi_bit ? 1 : 0]);
        if (src.unvisited())
            return FloatInfo::top();
        if (src.is_finite())
            r = fi_range(std::max(-65504.0, src.lo), std::min(65504.0, src.hi),
                         src.lo >= 0.0 && (src.flags & FI_NO_NEG_ZERO));
    } else if ((si.op == Op::PkF16Add || si.op == Op::PkF16Mul || si.op == Op::PkF16Fma || si.op == Op::PkF16Min ||
                si.op == Op::PkF16Max) &&
               pkf16_clamp(si.imm)) {
        r = fi_range(0.0, 1.0, true);
    } else if ((si.op >= Op::F16Add && si.op <= Op::F16Cos) && f16_clamp(si.imm) &&
               opsel_hi_bit == ((f16_opsel(si.imm) >> 3) & 1u)) {
        r = fi_range(0.0, 1.0, true);
    } else if (si.op == Op::Extract && si.args[0]) {
        r = p.buf_load_fmt_info(si.args[0], opsel_hi_bit, true);
    }
    if (r.valid()) {
        if (ab)
            r = fi_abs(r);
        if (ng)
            r = fi_neg(r);
    }
    return r;
}

template <typename ReadCondArm>
void refine_fmad_select(const FnzProver& p, const IrInst& ins, const F32SignAbs& sa, const F32SignAbs& sb, bool is_sq,
                        const ReadCondArm& read_cond_arm, const PredCtx& pctx, FloatInfo& r) {
    const IrModule& m = p.m;
    const size_t ni = p.ni;
    const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
    const ValueId sv = pctx.strip_exec(a2);
    if (!sv || sv >= ni || m.insts[sv].op != Op::Select)
        return;
    const IrInst& si = m.insts[sv];
    const ValueId cond = si.args[0];
    const ValueId pa0 = pctx.strip_exec(a0), pa1 = pctx.strip_exec(a1);
    auto eval_arm = [&](ValueId arm_v, bool tr) -> FloatInfo {
        const FloatInfo fa0 = read_cond_arm(a0, cond, tr);
        const FloatInfo fa1 = read_cond_arm(a1, cond, tr);
        const FloatInfo fa2 = read_cond_arm(arm_v, cond, tr);
        FloatInfo fp;
        if (is_sq) {
            const FloatInfo sq = fi_mul(read_cond_arm(sa.base, cond, tr), read_cond_arm(sa.base, cond, tr), true,
                                        ins.op == Op::FMadLegacy);
            fp = (sa.has_neg == sb.has_neg) ? sq : fi_neg(sq);
        } else {
            fp = fi_mul(fa0, fa1, false, ins.op == Op::FMadLegacy);
        }
        // If `cond` constrains an already-computed `FMul(a0, a1)` / `FMulLegacy(a0, a1)` directly
        // (e.g. `0 <= nz` where `nz = rsq * z` and `fma(rsq, z, sgn)`), transfer its sign bound
        // soundly to the exact FMA product `a0 * a1` (accounting for 1-min_norm FTZ rounding slack).
        if (fa0.is_finite() && fa1.is_finite() && fp.lo < kFltMinNorm && fp.hi > -kFltMinNorm) {
            std::vector<PredFact> arm_pfs;
            extract_pred_facts(pctx, cond, tr, arm_pfs);
            for (const PredFact& pf : arm_pfs) {
                const ValueId mv = pctx.strip_exec(pf.val);
                if (!mv || mv >= ni)
                    continue;
                const IrInst& mi = m.insts[mv];
                if (mi.op != Op::FMul && mi.op != Op::FMulLegacy)
                    continue;
                const ValueId m0 = pctx.strip_exec(mi.args[0]), m1 = pctx.strip_exec(mi.args[1]);
                if (!((m0 == pa0 && m1 == pa1) || (m0 == pa1 && m1 == pa0)))
                    continue;
                if (pf.refine.no_nan() && pf.refine.no_neg_inf() && pf.refine.lo >= 0.0) {
                    const double lb = pf.refine.lo >= kFltMinNorm ? pf.refine.lo : -kFltMinNorm;
                    fp = fi_intersect(fp, fi_make(FI_NO_NAN | FI_NO_NEG_INF, lb, +INFINITY));
                }
                if (pf.refine.no_nan() && pf.refine.no_pos_inf() && pf.refine.hi <= 0.0) {
                    const double ub = pf.refine.hi <= -kFltMinNorm ? pf.refine.hi : +kFltMinNorm;
                    fp = fi_intersect(fp, fi_make(FI_NO_NAN | FI_NO_POS_INF, -INFINITY, ub));
                }
            }
        }
        return fi_add(fp, fa2);
    };
    const FloatInfo dt = eval_arm(si.args[1], true);
    const FloatInfo df = eval_arm(si.args[2], false);
    const FloatInfo dm = fi_meet(dt, df);
    if (dm.valid())
        r = fi_intersect(r, dm);
}

void refine_fmad_int_lattice(const FnzProver& p, const IrInst& ins, const PredCtx& pctx, FloatInfo& r) {
    const IrModule& m = p.m;
    const size_t ni = p.ni;
    const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
    uint32_t kc = 0, kd = 0;
    ValueId cvt_v = 0;
    if (m.is_const32(a2, kd)) {
        if (m.is_const32(a0, kc))
            cvt_v = pctx.strip_exec(a1);
        else if (m.is_const32(a1, kc))
            cvt_v = pctx.strip_exec(a0);
    }
    if (!cvt_v || cvt_v >= ni)
        return;
    const FloatInfo fc_i = fi_const32(kc), fd_i = fi_const32(kd);
    uint32_t ilo = 0, ihi = 0;
    bool is_exact_int = false;
    const IrInst& ci = m.insts[cvt_v];
    if (ci.op == Op::CvtUByteF32) {
        const KnownBits32 bk = KnownBits32::bfe_const(p.kb_of(ci.args[0]), 8u * (ci.sub & 3u), 8u, false);
        if (!bk.conflict()) {
            ilo = bk.one & 0xffu;
            ihi = (~bk.zero) & 0xffu;
            is_exact_int = (ilo <= ihi);
        }
    } else if (ci.op == Op::CvtF32U32 && ci.args[0] < ni && p.umin[ci.args[0]] <= p.umax[ci.args[0]] &&
               p.umax[ci.args[0]] <= 16777216u) {
        ilo = p.umin[ci.args[0]];
        ihi = p.umax[ci.args[0]];
        is_exact_int = true;
    }
    if (!is_exact_int || !fc_i.is_fnz() || !fd_i.is_finite())
        return;
    float fc = 0.0f, fd = 0.0f;
    memcpy(&fc, &kc, 4);
    memcpy(&fd, &kd, 4);
    auto eval_pt = [&](uint32_t u) -> double {
        float v = (ins.op == Op::FFma) ? std::fmaf(fc, float(u), fd) : (fc * float(u) + fd);
        return std::fabs(double(v)) < kFltMinNorm ? 0.0 : std::fabs(double(v));
    };
    const double x0 = -double(fd) / double(fc);
    double mv = std::min(eval_pt(ilo), eval_pt(ihi));
    if (std::isfinite(x0) && x0 >= double(ilo) - 2.0 && x0 <= double(ihi) + 2.0) {
        const int64_t f0 = int64_t(std::floor(x0));
        for (int64_t u = std::max<int64_t>(ilo, f0 - 1); u <= std::min<int64_t>(ihi, f0 + 2); u++)
            mv = std::min(mv, eval_pt(uint32_t(u)));
    }
    const double wmv = fi_widen_lo(mv, 1e-4);
    if (wmv >= kFltMinNorm) {
        r.min_abs = std::max(r.min_abs, wmv);
        r.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
        r.normalize();
    }
}

template <typename ReadOp>
void refine_fmad_octahedral(const FnzProver& p, ValueId a2, ValueId first_base, const ReadOp& read_op,
                            const PredCtx& pctx, FloatInfo& r) {
    const IrModule& m = p.m;
    const size_t ni = p.ni;
    ValueId sq_terms[3] = {first_base, 0, 0};
    ValueId cur = pctx.strip_exec(a2);
    int nsq = 1;
    while (nsq < 3 && cur && cur < ni) {
        const IrInst& ci = m.insts[cur];
        if (ci.op == Op::FFma || ci.op == Op::FMad || ci.op == Op::FMadLegacy) {
            const F32SignAbs t0 = peel_f32_sign_abs_ctx(pctx, ci.args[0]);
            const F32SignAbs t1 = peel_f32_sign_abs_ctx(pctx, ci.args[1]);
            if (t0.base && t0.base == t1.base && t0.has_abs == t1.has_abs && t0.has_neg == t1.has_neg) {
                sq_terms[nsq++] = t0.base;
                cur = pctx.strip_exec(ci.args[2]);
                continue;
            }
        } else if (ci.op == Op::FMul || ci.op == Op::FMulLegacy) {
            const F32SignAbs t0 = peel_f32_sign_abs_ctx(pctx, ci.args[0]);
            const F32SignAbs t1 = peel_f32_sign_abs_ctx(pctx, ci.args[1]);
            if (t0.base && t0.base == t1.base && t0.has_abs == t1.has_abs && t0.has_neg == t1.has_neg)
                sq_terms[nsq++] = t0.base;
        }
        break;
    }
    if (nsq != 3)
        return;

    auto match_oct_z = [&](ValueId zv, double& c_out, ValueId& u_out, ValueId& v_out) -> bool {
        const IrInst& zi = m.insts[pctx.strip_exec(zv)];
        if (zi.op != Op::FSub)
            return false;
        const F32SignAbs vb = peel_f32_sign_abs_ctx(pctx, zi.args[1]);
        if (!vb.has_abs || vb.has_neg || !vb.base)
            return false;
        const IrInst& z0 = m.insts[pctx.strip_exec(zi.args[0])];
        if (z0.op != Op::FSub)
            return false;
        uint32_t kc = 0;
        if (!m.is_const32(z0.args[0], kc))
            return false;
        const FloatInfo fc = fi_const32(kc);
        if (!fc.is_finite() || fc.lo < 1e-18)
            return false;
        const F32SignAbs ub = peel_f32_sign_abs_ctx(pctx, z0.args[1]);
        if (!ub.has_abs || ub.has_neg || !ub.base)
            return false;
        if (!read_op(ub.base).is_finite() || !read_op(vb.base).is_finite())
            return false;
        c_out = fc.lo;
        u_out = ub.base;
        v_out = vb.base;
        return true;
    };
    auto is_neg_z_clamp = [&](ValueId tv, ValueId zv) -> bool {
        tv = pctx.strip_exec(tv);
        if (!tv || tv >= ni)
            return false;
        if (m.insts[tv].op == Op::FClamp01)
            tv = pctx.strip_exec(m.insts[tv].args[0]);
        if (!tv || tv >= ni)
            return false;
        auto is_neg_z = [&](ValueId w) {
            const F32SignAbs ws = peel_f32_sign_abs_ctx(pctx, w);
            return ws.base == zv && !ws.has_abs && ws.has_neg;
        };
        if (is_neg_z(tv))
            return true;
        const IrInst& ti = m.insts[tv];
        if (ti.op == Op::FMax || ti.op == Op::FMin) {
            if (is_neg_z(ti.args[0]) && is_neg_z(ti.args[1]))
                return true;
            uint32_t kz = 0;
            if (ti.op == Op::FMax) {
                if (m.is_const32(ti.args[0], kz) && (kz & 0x7f800000u) == 0 && is_neg_z(ti.args[1]))
                    return true;
                if (m.is_const32(ti.args[1], kz) && (kz & 0x7f800000u) == 0 && is_neg_z(ti.args[0]))
                    return true;
            }
        }
        return false;
    };
    auto matches_oct_xy = [&](ValueId xgv, ValueId base_u, ValueId zv) -> bool {
        if (peel_f32_sign_abs_ctx(pctx, xgv).base == base_u)
            return true;
        const IrInst& xi = m.insts[pctx.strip_exec(xgv)];
        if (xi.op != Op::FAdd && xi.op != Op::FSub)
            return false;
        ValueId d_arg = 0;
        if (peel_f32_sign_abs_ctx(pctx, xi.args[0]).base == base_u)
            d_arg = xi.args[1];
        else if (xi.op == Op::FAdd && peel_f32_sign_abs_ctx(pctx, xi.args[1]).base == base_u)
            d_arg = xi.args[0];
        if (!d_arg)
            return false;
        const ValueId ds = pctx.strip_exec(d_arg);
        if (is_neg_z_clamp(peel_f32_sign_abs_ctx(pctx, ds).base, zv))
            return true;
        const IrInst& di = m.insts[ds];
        if (di.op == Op::Select || di.op == Op::LaneSelect) {
            return is_neg_z_clamp(peel_f32_sign_abs_ctx(pctx, di.args[1]).base, zv) &&
                   is_neg_z_clamp(peel_f32_sign_abs_ctx(pctx, di.args[2]).base, zv);
        }
        return false;
    };
    for (int zi = 0; zi < 3; zi++) {
        double cv = 0.0;
        ValueId u_b = 0, v_b = 0;
        const ValueId zv = pctx.strip_exec(sq_terms[zi]);
        if (!match_oct_z(zv, cv, u_b, v_b))
            continue;
        const ValueId o0 = sq_terms[(zi + 1) % 3], o1 = sq_terms[(zi + 2) % 3];
        if ((matches_oct_xy(o0, u_b, zv) && matches_oct_xy(o1, v_b, zv)) ||
            (matches_oct_xy(o0, v_b, zv) && matches_oct_xy(o1, u_b, zv))) {
            const double lb = (cv * cv) / 100.0;
            if (lb >= kFltMinNorm) {
                r.lo = std::max(r.lo, lb);
                r.normalize();
            }
            break;
        }
    }
}

template <typename ReadOp, typename ReadCondArm>
FloatInfo transfer_fmad(const FnzProver& p, const IrInst& ins, const ReadOp& read_op, const ReadCondArm& read_cond_arm,
                        const PredCtx& pctx) {
    const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
    const F32SignAbs sa = peel_f32_sign_abs_ctx(pctx, a0), sb = peel_f32_sign_abs_ctx(pctx, a1);
    const bool is_sq = (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs);
    FloatInfo prod;
    if (is_sq) {
        const FloatInfo sq = fi_mul(read_op(sa.base), read_op(sa.base), true, ins.op == Op::FMadLegacy);
        prod = (sa.has_neg == sb.has_neg) ? sq : fi_neg(sq);
    } else {
        prod = fi_mul(read_op(a0), read_op(a1), false, ins.op == Op::FMadLegacy);
    }
    const FloatInfo addend = read_op(a2);
    FloatInfo r = fi_add(prod, addend);
    if (ins.op == Op::FFma && !r.is_finite() && addend.is_finite()) {
        const FloatInfo a = read_op(a0), b = read_op(a1);
        if (a.is_finite() && b.is_finite()) {
            // The fused product can exceed FLT_MAX and cancel with the addend
            // before the one rounding. A bilinear product reaches its extrema
            // at the corners of the operand intervals.
            const double lo = std::min({std::fma(a.lo, b.lo, addend.lo), std::fma(a.lo, b.hi, addend.lo),
                                        std::fma(a.hi, b.lo, addend.lo), std::fma(a.hi, b.hi, addend.lo)});
            const double hi = std::max({std::fma(a.lo, b.lo, addend.hi), std::fma(a.lo, b.hi, addend.hi),
                                        std::fma(a.hi, b.lo, addend.hi), std::fma(a.hi, b.hi, addend.hi)});
            r = fi_intersect(r, fi_range(lo, hi, false, 1e-5));
        }
    }
    // 0. Distributive Select refinement on addend `a2`: `a0 * a1 + Select(c, t, f)` ==
    //    `Select(c, a0 * a1 + t, a0 * a1 + f)` (proves fused Frisvad basis `fma(rsq, z, sgn(nz))`!).
    if (!(r.flags & FI_NONZERO))
        refine_fmad_select(p, ins, sa, sb, is_sq, read_cond_arm, pctx, r);
    // 1. Integer-lattice zero-exclusion: `fma(c, float(u), d)` where `u` is an exact small integer
    //    (e.g. UNORM->SNORM unpack `fma(2/255, byte, -1)` or `fma(2/4095, u12, -1)` can never equal 0!).
    if (r.is_finite() && !(r.flags & FI_NONZERO))
        refine_fmad_int_lattice(p, ins, pctx, r);
    // 2. Unit-simplex / octahedral sum-of-squares lower bound:
    //    If `s0^2 + s1^2 + s2^2` has finite `s_i` where `s_k = (c - |u|) - |v|` (const c >= 1e-18, finite u, v)
    //    and the other two are `u + dx`, `v + dy` with `|dx|, |dy| <= max(-s_k, 0)`, then:
    //      - |s_k| >= c/4  =>  s_k^2 >= c^2/16
    //      - |s_k| <  c/4  =>  max(|u|,|v|) >= 0.37*c and |dx|,|dy| < 0.25*c => nx^2+ny^2 >= c^2/100.
    //    Thus `s0^2 + s1^2 + s2^2 >= c^2 / 100 > 0` strictly (proves octahedral normal rsq finite non-zero!).
    if (r.no_nan() && r.no_neg_inf() && r.lo < kFltMinNorm && is_sq && sa.has_neg == sb.has_neg)
        refine_fmad_octahedral(p, a2, sa.base, read_op, pctx, r);
    return r;
}

FloatInfo transfer_rcp(const FloatInfo& fa) {
    if (fa.unvisited())
        return FloatInfo::top();
    if (!fa.no_nan())
        return FloatInfo::bottom();
    if (fa.no_neg_inf() && fa.lo >= kFltMinNorm) {
        const double lo = (fa.no_pos_inf() && fa.hi <= 0x1p125) ? fi_widen_lo(1.0 / fa.hi, 1e-4) : 0.0;
        const double hi = fi_widen_hi(1.0 / fa.lo, 1e-4);
        return fi_range(std::max(0.0, lo), hi, true);
    }
    if (fa.no_pos_inf() && fa.hi <= -kFltMinNorm) {
        const double lo = fi_widen_lo(1.0 / fa.hi, 1e-4);
        const double hi = (fa.no_neg_inf() && fa.lo >= -0x1p125) ? fi_widen_hi(1.0 / fa.lo, 1e-4) : 0.0;
        return fi_range(lo, std::min(0.0, hi), false);
    }
    if (fa.min_abs >= kFltMinNorm) {
        const double max_out = fi_widen_hi(1.0 / fa.min_abs, 1e-4);
        FloatInfo r = fi_range(-max_out, max_out, false);
        if (fa.is_finite()) {
            const double max_in = std::max(std::fabs(fa.lo), std::fabs(fa.hi));
            if (max_in <= 0x1p125) {
                const double min_out = fi_widen_lo(1.0 / max_in, 1e-4);
                if (min_out >= kFltMinNorm) {
                    r.min_abs = min_out;
                    r.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
                    r.normalize();
                }
            }
        }
        return r;
    }
    // Even when 0 is in a finite range (1/±0 == ±Inf), |1/x| >= 1/max(|lo|,|hi|) > 0 (never NaN, never 0)!
    if (fa.is_finite()) {
        const double max_in = std::max(std::fabs(fa.lo), std::fabs(fa.hi));
        if (max_in <= 0x1p125) {
            const double min_out = max_in > 0.0 ? fi_widen_lo(1.0 / max_in, 1e-4) : kFltMax;
            if (min_out >= kFltMinNorm) {
                if (fa.lo >= 0.0 && (fa.flags & FI_NO_NEG_ZERO))
                    return fi_make(FI_NO_NAN | FI_NO_NEG_INF | FI_NONZERO | FI_NO_NEG_ZERO, min_out, +INFINITY,
                                   min_out);
                return fi_make(FI_NO_NAN | FI_NONZERO | FI_NO_NEG_ZERO, -INFINITY, +INFINITY, min_out);
            }
        }
    }
    return FloatInfo::bottom();
}

FloatInfo transfer_fmed3(const FloatInfo& f0, const FloatInfo& f1, const FloatInfo& f2) {
    if (f0.unvisited() || f1.unvisited() || f2.unvisited())
        return FloatInfo::top();
    // If ANY two inputs are proven finite, RDNA2 med3 is guaranteed finite within [min(lo), max(hi)] of those
    // two (NaN returns min3, +-Inf returns max/min of the two finite bounds).
    auto pair_clamp = [](const FloatInfo& u, const FloatInfo& v) -> FloatInfo {
        const double lo = std::min(u.lo, v.lo), hi = std::max(u.hi, v.hi);
        // The third input may be -0, including when one bound is +0.
        const bool nnz = lo >= kFltMinNorm || hi <= -kFltMinNorm;
        return fi_range(lo, hi, nnz);
    };
    if (f0.is_finite() && f1.is_finite() && f2.is_finite()) {
        FloatInfo r = fi_range(std::min({f0.lo, f1.lo, f2.lo}), std::max({f0.hi, f1.hi, f2.hi}),
                               (f0.flags & f1.flags & f2.flags & FI_NO_NEG_ZERO) != 0);
        if ((f0.flags & f1.flags & f2.flags) & FI_NONZERO) {
            r.flags |= FI_NONZERO;
            r.min_abs = std::max(r.min_abs, std::min({f0.min_abs, f1.min_abs, f2.min_abs}));
        }
        r.normalize();
        return r;
    }
    if (f0.is_finite() && f1.is_finite())
        return pair_clamp(f0, f1);
    if (f0.is_finite() && f2.is_finite())
        return pair_clamp(f0, f2);
    if (f1.is_finite() && f2.is_finite())
        return pair_clamp(f1, f2);
    return FloatInfo::bottom();
}

template <typename ReadOp, typename ReadCondArm>
FloatInfo transfer_core(FnzProver& p, ValueId id, const ReadOp& read_op, const ReadCondArm& read_cond_arm,
                        const PredCtx& pctx) {
    const IrModule& m = p.m;
    const size_t ni = p.ni;
    const IrInst& ins = m.insts[id];
    if (ins.ty != Ty::U32 && ins.ty != Ty::F32)
        return FloatInfo::bottom();
    const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
    switch (ins.op) {
    case Op::Const32:
        return fi_const32(uint32_t(ins.imm));
    case Op::Undef:
        return fi_const32(0u);
    case Op::Entry:
        return entry_kind(ins.imm) == EntryKind::DriverZero ? fi_const32(0u) : FloatInfo::bottom();
    case Op::Copy:
    case Op::Bitcast:
        return (a0 && (m.insts[a0].ty == Ty::U32 || m.insts[a0].ty == Ty::F32)) ? read_op(a0) : FloatInfo::bottom();
    case Op::Phi: {
        FloatInfo acc = FloatInfo::top();
        for (size_t k = 0; k < ins.extra.size(); k += 2) {
            const ValueId v = ins.extra[k];
            if (v == id)
                continue;
            acc = fi_meet(acc, read_op(v));
        }
        return acc;
    }
    case Op::Select: {
        if (pctx.known_true(a0))
            return read_op(a1);
        if (pctx.known_false(a0))
            return read_op(a2);
        const FloatInfo ft = read_cond_arm(a1, a0, true);
        const FloatInfo ff = read_cond_arm(a2, a0, false);
        return fi_meet(ft, ff);
    }
    case Op::LaneSelect: {
        if (pctx.known_true(a0))
            return read_op(a1);
        if (pctx.known_false(a0))
            return read_op(a2);
        const FloatInfo ft = read_cond_arm(a1, a0, true);
        const FloatInfo ff = read_op(a2);
        return fi_meet(ft, ff);
    }
    case Op::FAbs:
        return fi_abs(read_op(a0));
    case Op::FNeg:
        return fi_neg(read_op(a0));
    case Op::IAnd: {
        uint32_t k = 0;
        ValueId src = 0;
        if (m.is_const32(a1, k))
            src = a0;
        else if (m.is_const32(a0, k))
            src = a1;
        FloatInfo r = fi_from_known_bits(p.kb[id]);
        if (src) {
            if (k == 0x7fffffffu)
                return fi_abs(read_op(src));
            // Clearing only mantissa/sign bits of a finite float preserves exponent (never overflows or NaNs).
            if ((k & 0x7f800000u) == 0x7f800000u) {
                const FloatInfo fs = read_op(src);
                if (fs.unvisited())
                    return FloatInfo::top();
                if (fs.is_finite()) {
                    const double mag = std::max(std::fabs(fs.lo), std::fabs(fs.hi));
                    const bool clr_sign = (k & 0x80000000u) == 0u;
                    const double lo = clr_sign ? 0.0 : (fs.lo >= 0.0 ? 0.0 : -mag);
                    const double hi = clr_sign ? mag : (fs.hi <= 0.0 ? 0.0 : mag);
                    const bool nnz = clr_sign || (fs.lo >= 0.0 && (fs.flags & FI_NO_NEG_ZERO));
                    FloatInfo rf = fi_range(lo, hi, nnz);
                    if (fs.flags & FI_NONZERO)
                        rf.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
                    rf.normalize();
                    r = fi_intersect(r, rf);
                }
            }
        }
        return r;
    }
    case Op::IOr: {
        uint32_t k = 0;
        ValueId src = 0;
        if (m.is_const32(a1, k) && k == 0x80000000u)
            src = a0;
        else if (m.is_const32(a0, k) && k == 0x80000000u)
            src = a1;
        if (src)
            return fi_neg(fi_abs(read_op(src)));
        return fi_from_known_bits(p.kb[id]);
    }
    case Op::IAndOr:
    case Op::IOr3:
    case Op::IBfi:
    case Op::ILShr:
    case Op::IShl:
    case Op::IAShr:
    case Op::ILshlOr:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::IAndN2:
    case Op::IOrN2:
    case Op::INot:
        return fi_from_known_bits(p.kb[id]);
    case Op::IXor: {
        uint32_t k = 0;
        ValueId src = 0;
        if (m.is_const32(a1, k) && k == 0x80000000u)
            src = a0;
        else if (m.is_const32(a0, k) && k == 0x80000000u)
            src = a1;
        if (src)
            return fi_neg(read_op(src));
        return fi_from_known_bits(p.kb[id]);
    }
    case Op::CvtF32I32: {
        if (a0 && a0 < ni) {
            if ((p.kb[a0].zero & 0x80000000u) != 0u) {
                const uint32_t lo = p.umin[a0];
                const uint32_t hi = std::min(p.umax[a0], 0x7fffffffu);
                if (lo <= hi)
                    return fi_range(double(float(lo)), double(float(hi)), true);
            } else if ((p.kb[a0].one & 0x80000000u) != 0u) {
                const int32_t slo = int32_t(p.umin[a0]);
                const int32_t shi = int32_t(p.umax[a0]);
                if (slo <= shi && shi < 0)
                    return fi_range(double(float(slo)), double(float(shi)), true);
            }
        }
        const ValueId src = strip_f32_copy_bc(m, a0);
        uint32_t width = 0;
        if (src && m.insts[src].op == Op::IBfeS && m.is_const32(m.insts[src].args[2], width) && width > 0 &&
            width < 32) {
            const int32_t half = int32_t(1u << (width - 1));
            return fi_range(-double(half), double(float(half - 1)), true);
        }
        return fi_range(-2147483648.0, 2147483648.0, true);
    }
    case Op::CvtF32U32: {
        if (a0 && a0 < ni && p.umin[a0] <= p.umax[a0])
            return fi_range(double(float(p.umin[a0])), double(float(p.umax[a0])), true);
        return fi_range(0.0, 4294967296.0, true);
    }
    case Op::CvtUByteF32: {
        if (a0 && a0 < ni) {
            const KnownBits32 bk = KnownBits32::bfe_const(p.kb[a0], 8u * (ins.sub & 3u), 8u, false);
            if (!bk.conflict())
                return fi_range(double(bk.one & 0xffu), double((~bk.zero) & 0xffu), true);
        }
        return fi_range(0.0, 255.0, true);
    }
    case Op::CvtF32F16:
        return f16_operand_info(p, a0, f16_opsel(ins.imm) & 1u, (f16_abs(ins.imm) & 1u) != 0,
                                (f16_neg(ins.imm) & 1u) != 0, read_op);
    case Op::FClamp01:
        return fi_range(0.0, 1.0, true);
    case Op::FClampOrd: {
        uint32_t lo = 0, hi = 0;
        if (!m.is_const32(a1, lo) || !m.is_const32(a2, hi))
            return FloatInfo::bottom();
        const FloatInfo flo = fi_const32(lo), fhi = fi_const32(hi);
        if (!flo.is_finite() || !fhi.is_finite())
            return FloatInfo::bottom();
        if (!(flo.lo <= fhi.hi))
            return FloatInfo::bottom();
        const bool nnz = (flo.lo > 0.0) || (flo.lo == 0.0 && (flo.flags & FI_NO_NEG_ZERO));
        return fi_range(flo.lo, fhi.hi, nnz);
    }
    case Op::FMax:
        return fi_fmax(read_op(a0), read_op(a1));
    case Op::FMin:
        return fi_fmin(read_op(a0), read_op(a1));
    case Op::FMax3:
        return fi_fmax(fi_fmax(read_op(a0), read_op(a1)), read_op(a2));
    case Op::FMin3:
        return fi_fmin(fi_fmin(read_op(a0), read_op(a1)), read_op(a2));
    case Op::FMed3:
        return transfer_fmed3(read_op(a0), read_op(a1), read_op(a2));
    case Op::FAdd:
    case Op::FSub: {
        const bool is_sub = (ins.op == Op::FSub);
        FloatInfo r = fi_add(read_op(a0), is_sub ? fi_neg(read_op(a1)) : read_op(a1));
        // Distributive Select refinement: `Select(c, t, f) ± x` == `Select(c, t ± x, f ± x)`
        // (proves e.g. `Select(0 <= nz, +1.0, -1.0) + nz` has |val| >= 1.0 -> FI_NONZERO!).
        auto try_dist_sel = [&](ValueId sel_v, ValueId other_v, bool sel_is_lhs) {
            const ValueId sv = pctx.strip_exec(sel_v);
            if (!sv || sv >= ni || m.insts[sv].op != Op::Select)
                return;
            const IrInst& si = m.insts[sv];
            const ValueId cond = si.args[0];
            auto eval_arm = [&](ValueId arm_v, bool tr) -> FloatInfo {
                const FloatInfo fa = read_cond_arm(arm_v, cond, tr);
                const FloatInfo fb = read_cond_arm(other_v, cond, tr);
                if (sel_is_lhs)
                    return fi_add(fa, is_sub ? fi_neg(fb) : fb);
                return fi_add(fb, is_sub ? fi_neg(fa) : fa);
            };
            const FloatInfo dt = eval_arm(si.args[1], true);
            const FloatInfo df = eval_arm(si.args[2], false);
            const FloatInfo dm = fi_meet(dt, df);
            if (dm.valid())
                r = fi_intersect(r, dm);
        };
        try_dist_sel(a0, a1, true);
        try_dist_sel(a1, a0, false);
        return r;
    }
    case Op::FMul:
    case Op::FMulLegacy: {
        const F32SignAbs sa = peel_f32_sign_abs_ctx(pctx, a0), sb = peel_f32_sign_abs_ctx(pctx, a1);
        if (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs) {
            const FloatInfo sq = fi_mul(read_op(sa.base), read_op(sa.base), true, ins.op == Op::FMulLegacy);
            return (sa.has_neg == sb.has_neg) ? sq : fi_neg(sq);
        }
        return fi_mul(read_op(a0), read_op(a1), false, ins.op == Op::FMulLegacy);
    }
    case Op::FFma:
    case Op::FMad:
    case Op::FMadLegacy:
        return transfer_fmad(p, ins, read_op, read_cond_arm, pctx);
    case Op::FFmaMixF32: {
        const uint32_t os = pkf16_opsel(ins.imm), osh = pkf16_opsel_hi(ins.imm);
        const uint32_t ng = pkf16_neg(ins.imm), ab = pkf16_abs_or_neg_hi(ins.imm);
        FloatInfo opnd[3];
        for (int k = 0; k < 3; k++) {
            const bool is_ab = ((ab >> k) & 1u) != 0, is_ng = ((ng >> k) & 1u) != 0;
            if ((osh >> k) & 1u) {
                opnd[k] = f16_operand_info(p, ins.args[k], (os >> k) & 1u, is_ab, is_ng, read_op);
            } else {
                opnd[k] = read_op(ins.args[k]);
                if (is_ab)
                    opnd[k] = fi_abs(opnd[k]);
                if (is_ng)
                    opnd[k] = fi_neg(opnd[k]);
            }
        }
        return fi_add(fi_mul(opnd[0], opnd[1], false), opnd[2]);
    }
    case Op::FSin:
    case Op::FCos: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        return fa.is_finite() ? fi_range(-1.0, 1.0, false) : FloatInfo::bottom();
    }
    case Op::FFract: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        return fa.is_finite() ? fi_range(0.0, 1.0, true) : FloatInfo::bottom();
    }
    case Op::FTrunc:
    case Op::FFloor:
    case Op::FCeil:
    case Op::FRndNE: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        if (!fa.no_nan())
            return FloatInfo::bottom();
        uint8_t fl = FI_NO_NAN | (fa.flags & FI_NO_NEG_ZERO);
        double lo = -INFINITY, hi = +INFINITY;
        if (fa.no_neg_inf()) {
            lo = std::floor(fa.lo);
            if (lo >= -kFltMax)
                fl |= FI_NO_NEG_INF;
        }
        if (fa.no_pos_inf()) {
            hi = std::ceil(fa.hi);
            if (hi <= kFltMax)
                fl |= FI_NO_POS_INF;
        }
        return fi_make(fl, lo, hi);
    }
    case Op::FSqrt: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        if (!fa.no_nan() || !fa.no_neg_inf() || fa.lo < 0.0)
            return FloatInfo::bottom();
        const double lo = fi_widen_lo(std::sqrt(fa.lo), 1e-5);
        const double hi = fa.no_pos_inf() ? fi_widen_hi(std::sqrt(fa.hi), 1e-5) : +INFINITY;
        uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | (fa.flags & FI_NO_NEG_ZERO);
        if (std::isfinite(hi))
            fl |= FI_NO_POS_INF;
        return fi_make(fl, std::max(0.0, lo), hi);
    }
    case Op::FExp2: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        // For any non-NaN x, exp2(x) is in [+0.0, +Inf] (never NaN, never negative, never -0.0).
        if (!fa.no_nan())
            return FloatInfo::bottom();
        const double lo = (fa.no_neg_inf() && fa.lo >= -125.0) ? fi_widen_lo(std::exp2(fa.lo), 1e-4) : 0.0;
        const double hi = (fa.no_pos_inf() && fa.hi <= 127.5) ? fi_widen_hi(std::exp2(fa.hi), 1e-4) : +INFINITY;
        uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO;
        if (std::isfinite(hi))
            fl |= FI_NO_POS_INF;
        return fi_make(fl, std::max(0.0, lo), hi);
    }
    case Op::FLog2: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        // For x >= 0 (including +-0, since log2(+-0) == -Inf on RDNA2/spv_float.cpp), result is never NaN,
        // and never +Inf when fa.hi is finite (unlocking exp2(k * log2(FClamp01(x))) -> finite!).
        if (!fa.no_nan() || !fa.no_neg_inf() || fa.lo < 0.0)
            return FloatInfo::bottom();
        uint8_t fl = FI_NO_NAN;
        double lo = -INFINITY, hi = +INFINITY;
        if (fa.lo >= kFltMinNorm) {
            lo = fi_widen_lo(std::log2(fa.lo), 1e-4);
            fl |= FI_NO_NEG_INF;
        }
        if (fa.no_pos_inf()) {
            hi = fa.hi >= kFltMinNorm ? fi_widen_hi(std::log2(fa.hi), 1e-4) : -126.0;
            fl |= FI_NO_POS_INF;
        }
        return fi_make(fl, lo, hi);
    }
    case Op::FRsq: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        // Even if x == +Inf, rsq(+Inf) == +0.0 (finite!).
        // When x >= +0.0 (excluding -0.0) and finite, rsq(x) in [1/sqrt(hi), +Inf] is non-NaN and strictly
        // non-zero (even at x == +0.0 where rsq(+0.0) == +Inf).
        if (!fa.no_nan() || !fa.no_neg_inf() || fa.lo < 0.0)
            return FloatInfo::bottom();
        if (fa.lo < kFltMinNorm && !(fa.flags & FI_NO_NEG_ZERO))
            return FloatInfo::bottom();
        const double lo = fa.no_pos_inf() ? fi_widen_lo(1.0 / std::sqrt(std::max(fa.hi, kFltMinNorm)), 1e-4) : 0.0;
        const double hi = (fa.lo >= kFltMinNorm) ? fi_widen_hi(1.0 / std::sqrt(fa.lo), 1e-4) : +INFINITY;
        uint8_t fl = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_NEG_ZERO;
        if (std::isfinite(hi))
            fl |= FI_NO_POS_INF;
        return fi_make(fl, std::max(0.0, lo), hi);
    }
    case Op::FRcp:
    case Op::FRcpIflag:
        return transfer_rcp(read_op(a0));
    case Op::FOutMod: {
        const FloatInfo fa = read_op(a0);
        if (fa.unvisited())
            return FloatInfo::top();
        if (!fa.no_nan())
            return FloatInfo::bottom();
        double scale = 0.0;
        if (ins.sub == 1)
            scale = 2.0;
        else if (ins.sub == 2)
            scale = 4.0;
        else if (ins.sub == 3)
            scale = 0.5;
        else
            return FloatInfo::bottom();
        const double lo = fa.no_neg_inf() ? fi_widen_lo(fa.lo * scale, 1e-5) : -INFINITY;
        const double hi = fa.no_pos_inf() ? fi_widen_hi(fa.hi * scale, 1e-5) : +INFINITY;
        uint8_t fl = FI_NO_NAN;
        if (std::isfinite(lo))
            fl |= FI_NO_NEG_INF;
        if (std::isfinite(hi))
            fl |= FI_NO_POS_INF;
        if (fa.no_neg_inf() && fa.lo >= 0.0 && (fa.flags & FI_NO_NEG_ZERO))
            fl |= FI_NO_NEG_ZERO;
        double ma = 0.0;
        if (fa.min_abs >= kFltMinNorm) {
            const double wma = fi_widen_lo(fa.min_abs * scale, 1e-5);
            if (wma >= kFltMinNorm) {
                ma = wma;
                fl |= FI_NONZERO | FI_NO_NEG_ZERO;
            }
        }
        return fi_make(fl, lo, hi, ma);
    }
    case Op::FCubeId:
        return fi_range(0.0, 5.0, true);
    case Op::FCubeMa: {
        const FloatInfo f0 = read_op(a0), f1 = read_op(a1), f2 = read_op(a2);
        if (f0.unvisited() || f1.unvisited() || f2.unvisited())
            return FloatInfo::top();
        if (!f0.is_finite() || !f1.is_finite() || !f2.is_finite())
            return FloatInfo::bottom();
        const double lo = 2.0 * std::min({f0.lo, f1.lo, f2.lo});
        const double hi = 2.0 * std::max({f0.hi, f1.hi, f2.hi});
        FloatInfo r = fi_range(lo, hi, true, 1e-5); // spv_float normalizes -0 -> +0
        if (r.is_finite() && ((f0.flags | f1.flags | f2.flags) & FI_NONZERO))
            r.flags |= FI_NONZERO;
        r.normalize();
        return r;
    }
    case Op::FCubeSc: {
        const FloatInfo f0 = read_op(a0), f2 = read_op(a2);
        if (f0.unvisited() || f2.unvisited())
            return FloatInfo::top();
        if (!f0.is_finite() || !f2.is_finite())
            return FloatInfo::bottom();
        const double mag = std::max({std::fabs(f0.lo), std::fabs(f0.hi), std::fabs(f2.lo), std::fabs(f2.hi)});
        FloatInfo r = fi_range(-mag, mag, false);
        if ((f0.flags & f2.flags) & FI_NONZERO)
            r.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
        r.normalize();
        return r;
    }
    case Op::FCubeTc: {
        const FloatInfo f1 = read_op(a1), f2 = read_op(a2);
        if (f1.unvisited() || f2.unvisited())
            return FloatInfo::top();
        if (!f1.is_finite() || !f2.is_finite())
            return FloatInfo::bottom();
        const double mag = std::max({std::fabs(f1.lo), std::fabs(f1.hi), std::fabs(f2.lo), std::fabs(f2.hi)});
        FloatInfo r = fi_range(-mag, mag, false);
        if ((f1.flags & f2.flags) & FI_NONZERO)
            r.flags |= FI_NONZERO | FI_NO_NEG_ZERO;
        r.normalize();
        return r;
    }
    case Op::Extract: {
        const IrInst& tuple = m.insts[a0];
        if (tuple.op == Op::RayQuery && tuple.sub <= 2 && ins.sub == 1 && tuple.extra.size() >= 8) {
            const FloatInfo tmin = read_op(tuple.extra[6]), tmax = read_op(tuple.extra[7]);
            if (tmin.unvisited() || tmax.unvisited())
                return FloatInfo::top();
            // Triangle hits must satisfy the Vulkan traversal interval. Every other path
            // returns the original tmax, including rejected rays and an inactive EXEC lane.
            // Keep both zero signs and leave raw barycentrics and transforms unconstrained.
            if (tmin.is_finite() && tmin.lo >= 0.0 && tmax.is_finite()) {
                for (size_t k = 0; k < 6; ++k) {
                    const FloatInfo component = read_op(tuple.extra[k]);
                    if (component.unvisited())
                        return FloatInfo::top();
                    if (!component.is_finite())
                        return FloatInfo::bottom();
                }
                return fi_range(-kFltMax, kFltMax, false);
            }
        }
        return p.buf_load_fmt_info(a0, 0u, false);
    }
    case Op::PermLaneX16: {
        // args[0] is old_dst, args[1] is src0; result may be src0 from another lane, old_dst, or 0.
        FloatInfo r = fi_meet(read_op(a0), read_op(a1));
        if (r.valid()) {
            FloatInfo z0 = fi_const32(0u);
            if (p.full_fp_proofs)
                z0.flags |= FI_NO_SUBNORM;
            r = fi_meet(r, z0);
        }
        return r;
    }
    case Op::ReadFirstLane:
    case Op::ReadLane:
    case Op::DsSwizzle:
    case Op::Dpp16:
    case Op::Dpp8: {
        FloatInfo r = read_op(a0);
        if (r.valid()) {
            FloatInfo z0 = fi_const32(0u);
            if (p.full_fp_proofs)
                z0.flags |= FI_NO_SUBNORM;
            r = fi_meet(r, z0);
        }
        return r;
    }
    default:
        return FloatInfo::bottom();
    }
}

template <typename ReadOp, typename ReadCondArm>
FloatInfo transfer_with(FnzProver& p, ValueId id, const ReadOp& read_op, const ReadCondArm& read_cond_arm,
                        const PredCtx& pctx) {
    FloatInfo r = transfer_core(p, id, read_op, read_cond_arm, pctx);
    if (p.full_fp_proofs && r.valid()) {
        const IrModule& m = p.m;
        const IrInst& ins = m.insts[id];
        // Exact IEEE-754 RNE non-negative-zero theorems (inputs FTZ):
        //  - FAdd/FSub: if either operand is finite with |x| >= 2^-102, the minimum nonzero normal difference is
        //    >= 2^-126 (cannot underflow to -denorm) and exact cancellation produces +0.0 (never -0.0).
        //  - FFma/FMad/FMadLegacy: if addend c is finite with |c| >= 2^-77, the 48-bit product a*b + c has minimum
        //    nonzero magnitude >= 2^-125 > 2^-126 and exact cancellation produces +0.0 (never -0.0).
        //  - FMulLegacy: zero*anything == +0.0, and same-sign non-NaN factors can never underflow negatively.
        if (ins.op == Op::FAdd || ins.op == Op::FSub) {
            const FloatInfo fa = read_op(ins.args[0]), fb = read_op(ins.args[1]);
            if ((fa.is_finite() && fa.min_abs >= 0x1p-102) || (fb.is_finite() && fb.min_abs >= 0x1p-102))
                r.flags |= FI_NO_NEG_ZERO;
        } else if (ins.op == Op::FFma || ins.op == Op::FMad || ins.op == Op::FMadLegacy) {
            const FloatInfo fc = read_op(ins.args[2]);
            if (fc.is_finite() && fc.min_abs >= 0x1p-77)
                r.flags |= FI_NO_NEG_ZERO;
        } else if (ins.op == Op::FMulLegacy) {
            const FloatInfo fa = read_op(ins.args[0]), fb = read_op(ins.args[1]);
            if (fa.no_nan() && fb.no_nan() &&
                ((fa.no_neg_inf() && fb.no_neg_inf() && fa.lo >= 0.0 && fb.lo >= 0.0) ||
                 (fa.no_pos_inf() && fb.no_pos_inf() && fa.hi <= 0.0 && fb.hi <= 0.0)))
                r.flags |= FI_NO_NEG_ZERO;
        }
        if ((r.flags & FI_NONZERO) || is_flushing_f32_op(ins.op)) {
            r.flags |= FI_NO_SUBNORM;
        } else if (ins.op == Op::Const32) {
            const uint32_t k = uint32_t(ins.imm);
            if ((k & 0x7f800000u) != 0u || (k & 0x7fffffffu) == 0u)
                r.flags |= FI_NO_SUBNORM;
        } else if (ins.op == Op::Undef || (ins.op == Op::Entry && entry_kind(ins.imm) == EntryKind::DriverZero)) {
            r.flags |= FI_NO_SUBNORM;
        } else if (ins.op == Op::Extract && r.is_finite()) {
            r.flags |= FI_NO_SUBNORM; // UNORM/SNORM fixed-point formats >= 2^-16 >> 2^-126
        } else if (id < p.ni && !p.kb[id].conflict() &&
                   ((p.kb[id].one & 0x7f800000u) != 0u || (p.kb[id].zero & 0x007fffffu) == 0x007fffffu)) {
            r.flags |= FI_NO_SUBNORM;
        } else if (ins.op == Op::IAnd) {
            uint32_t k = 0;
            ValueId src = 0;
            if (m.is_const32(ins.args[1], k))
                src = ins.args[0];
            else if (m.is_const32(ins.args[0], k))
                src = ins.args[1];
            if (src && (k & 0x7f800000u) == 0x7f800000u && read_op(src).no_subnorm())
                r.flags |= FI_NO_SUBNORM;
        }
    }
    return r;
}

bool scan_fnz_targets(const IrModule& m, bool full_fp_proofs, bool& has_obs_candidates) {
    const size_t nb = m.blocks.size();
    bool has_target = false;
    has_obs_candidates = false;
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        if (!m.blocks[b].phis.empty())
            has_obs_candidates = true;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::FMulLegacy || ins.op == Op::FMadLegacy || ins.op == Op::CvtF16F32 ||
                (full_fp_proofs && is_stage5_fp_target(ins.op)))
                has_target = true;
            if (ins.op == Op::FCmp || ins.op == Op::FClass || ins.op == Op::Select || ins.op == Op::LaneSelect)
                has_obs_candidates = true;
        }
    }
    return has_target;
}

} // namespace

namespace fnz_detail {

FnzProver::FnzProver(IrModule& mod, bool full_fp, std::span<const RootBufferMetaFact> root_buf_facts)
    : m(mod), full_fp_proofs(full_fp), ni(mod.insts.size()), nb(mod.blocks.size()), dom(mod),
      fact(ni, FloatInfo::top()), blk_facts(nb), blk_b1s(nb), buf_facts(root_buf_facts), kb(ni, KnownBits32::unknown()),
      umin(ni, 0u), umax(ni, ~0u) {}

FloatInfo FnzProver::apply_pfs(ValueId v, FloatInfo cur, const std::vector<PredFact>& pfs) const {
    if (pfs.empty() || !v || v >= ni)
        return cur;
    const ValueId sv = strip_f32_copy_bc(m, v);
    for (const PredFact& pf : pfs)
        if (pf.val == sv)
            cur = fi_intersect(cur, pf.refine);
    return cur;
}

FloatInfo FnzProver::buf_load_fmt_info(ValueId load_id, uint32_t opsel_hi_bit, bool want_d16) {
    if (!load_id || load_id >= ni)
        return FloatInfo::bottom();
    const IrInst& src = m.insts[load_id];
    if (src.op != Op::BufLoadFmt)
        return FloatInfo::bottom();
    const bool is_d16 = (src.flags & IF_D16) != 0;
    if (is_d16 != want_d16)
        return FloatInfo::bottom();
    // D16 1-channel loads preserve old_dst0 in the high 16 bits (spv_mem.cpp:1982).
    if (is_d16 && opsel_hi_bit != 0u && src.sub == 1u)
        return FloatInfo::bottom();
    if (buf_is_tbuf(src.imm))
        return tbuf_norm_info(buf_tbuf_format(src.imm));
    uint32_t fmt = 0;
    if (kb_of(src.args[3]).field_constant(12, 0x7fu, fmt))
        return tbuf_norm_info(fmt);
    if (buf_facts.empty())
        return FloatInfo::bottom();
    if (spec_fmt_state.empty()) {
        spec_fmt_state.assign(ni, 0);
        spec_fmt_val.assign(ni, FloatInfo::bottom());
    }
    if (!spec_fmt_state[load_id]) {
        spec_fmt_state[load_id] = 1;
        const mem::RootWord rw = mem::extract_spec_root_word(m, src.args[3]);
        uint16_t dw = RootBufferMetaFact::kAnyRootDword;
        if (mem::extract_unique_root_dword_u16(m, rw, dw) && rw.val >= 12u) {
            const uint32_t slot_off = rw.val - 12u;
            if ((slot_off & 3u) == 0u && slot_off + 16u <= 0x10000u &&
                mem::buf_slot_has_unique_root_dword_origin(m, uint8_t(rw.blk), uint16_t(rw.val), dw)) {
                const RootBufferMetaFact f = mem::lookup_root_buffer_meta(buf_facts, uint8_t(rw.blk), slot_off, dw);
                if (f.field_mask & kBufMetaFormat)
                    spec_fmt_val[load_id] = tbuf_norm_info(f.format);
            }
        }
    }
    return spec_fmt_val[load_id];
}

// Dominator-tree per-block FCmp/FClass facts and dominating branch conditions from single-pred CondBranches.
void FnzProver::build_dom_pred_facts() {
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead || b == m.rpo[0])
            continue;
        const int32_t idm = dom.idom[b];
        if (idm >= 0 && uint32_t(idm) != b) {
            blk_facts[b] = blk_facts[uint32_t(idm)];
            blk_b1s[b] = blk_b1s[uint32_t(idm)];
        }
        if (m.blocks[b].preds.size() == 1) {
            const BlockId p = m.blocks[b].preds[0];
            if (p < nb && !m.blocks[p].dead && m.blocks[p].term) {
                const IrInst& tm = m.insts[m.blocks[p].term];
                if (tm.op == Op::CondBranch && tm.args[0]) {
                    const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
                    if (t != f && (b == t || b == f)) {
                        const ValueId tc = strip_f32_copy_bc(m, tm.args[0]);
                        const IrInst& tci = m.insts[tc];
                        const bool is_mask_any =
                            tci.op == Op::MaskAny || (tci.op == Op::LNot && m.insts[tci.args[0]].op == Op::MaskAny);
                        if (!is_mask_any && blk_b1s[b].size() < 8)
                            blk_b1s[b].push_back({tm.args[0], b == t});
                        const PredCtx bpctx{m, nullptr, 0, blk_b1s[b].empty() ? nullptr : &blk_b1s[b]};
                        extract_pred_facts(bpctx, tm.args[0], b == t, blk_facts[b]);
                    }
                }
            }
        }
    }
}

void FnzProver::seed_hoisted_facts() {
    for (size_t v = 1; v < ni; v++) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Const32) {
            const uint32_t k = uint32_t(ins.imm);
            fact[v] = fi_const32(k);
            if (full_fp_proofs && ((k & 0x7f800000u) != 0u || (k & 0x7fffffffu) == 0u))
                fact[v].flags |= FI_NO_SUBNORM;
            kb[v] = KnownBits32::constant(k);
            umin[v] = umax[v] = k;
        } else if (ins.op == Op::Undef && (ins.ty == Ty::U32 || ins.ty == Ty::F32)) {
            // Native emitter lowers Op::Undef of U32/F32 to +0.0f (compute_shell uses Entry::ComputeTestVgpr).
            fact[v] = fi_const32(0u);
            if (full_fp_proofs)
                fact[v].flags |= FI_NO_SUBNORM;
            kb[v] = KnownBits32::constant(0u);
            umin[v] = umax[v] = 0u;
        } else if (ins.op == Op::Entry) {
            const EntryKind ek = entry_kind(ins.imm);
            if (ek == EntryKind::DriverZero) {
                fact[v] = fi_const32(0u);
                if (full_fp_proofs)
                    fact[v].flags |= FI_NO_SUBNORM;
                kb[v] = KnownBits32::constant(0u);
                umin[v] = umax[v] = 0u;
            } else {
                fact[v] = FloatInfo::bottom();
                if (ins.umax >= ins.umin && (ins.umin > 0u || ins.umax < ~0u)) {
                    umin[v] = ins.umin;
                    umax[v] = ins.umax;
                    const uint32_t hi_zero =
                        ins.umax == ~0u ? 0u : (~0u << (32u - uint32_t(std::countl_zero(ins.umax))));
                    kb[v].zero |= ins.umax == 0u ? ~0u : (std::countl_zero(ins.umax) ? hi_zero : 0u);
                } else if (ek == EntryKind::LaneId) {
                    umin[v] = 0u;
                    umax[v] = m.wave > 0 ? (m.wave - 1u) : 63u;
                }
            }
        } else if (hoisted(ins.op)) {
            fact[v] = FloatInfo::bottom();
        }
    }
}

// Single-pass O(N) KnownBits32 + unsigned [umin, umax] table for 32-bit values to tighten
// CvtF32U32/CvtF32I32/CvtUByteF32 and prove bit-constructed floats (e.g. `(u & 0x007fffff) | 0x3f800000` -> [1, 2)).
void FnzProver::compute_known_bits_rpo() {
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId v : B.phis) {
            const IrInst& ins = m.insts[v];
            if ((ins.flags & IF_Dead) || (ins.ty != Ty::U32 && ins.ty != Ty::F32))
                continue;
            if (!dom.is_loop_hdr[b] && !ins.extra.empty()) {
                KnownBits32 kacc = {~0u, ~0u};
                uint32_t lo = ~0u, hi = 0u;
                bool any = false;
                for (size_t k = 0; k < ins.extra.size(); k += 2) {
                    const ValueId av = ins.extra[k];
                    if (!av || av == v || av >= ni)
                        continue;
                    kacc = any ? KnownBits32::join(kacc, kb[av]) : kb[av];
                    lo = std::min(lo, umin[av]);
                    hi = std::max(hi, umax[av]);
                    any = true;
                }
                if (any) {
                    kb[v] = kacc;
                    umin[v] = lo;
                    umax[v] = hi;
                }
            }
            if (ins.umax >= ins.umin) {
                umin[v] = std::max(umin[v], ins.umin);
                umax[v] = std::min(umax[v], ins.umax);
            }
        }
        for (ValueId v : B.body) {
            const IrInst& ins = m.insts[v];
            if ((ins.flags & IF_Dead) || (ins.ty != Ty::U32 && ins.ty != Ty::F32))
                continue;
            const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
            KnownBits32 kv = KnownBits32::unknown();
            uint32_t lo = 0u, hi = ~0u;
            uint32_t ck = 0u, ck2 = 0u;
            switch (ins.op) {
            case Op::Const32:
                kv = KnownBits32::constant(uint32_t(ins.imm));
                lo = hi = uint32_t(ins.imm);
                break;
            case Op::Copy:
            case Op::Bitcast:
                if (a0 && a0 < ni && (m.insts[a0].ty == Ty::U32 || m.insts[a0].ty == Ty::F32)) {
                    kv = kb[a0];
                    lo = umin[a0];
                    hi = umax[a0];
                }
                break;
            case Op::Select:
            case Op::LaneSelect:
                if (a1 && a2 && a1 < ni && a2 < ni) {
                    kv = KnownBits32::join(kb[a1], kb[a2]);
                    lo = std::min(umin[a1], umin[a2]);
                    hi = std::max(umax[a1], umax[a2]);
                }
                break;
            case Op::IAnd:
                kv = KnownBits32::bit_and(kb_of(a0), kb_of(a1));
                if (a0 < ni && a1 < ni)
                    hi = std::min(umax[a0], umax[a1]);
                break;
            case Op::IOr:
                kv = KnownBits32::bit_or(kb_of(a0), kb_of(a1));
                if (a0 < ni && a1 < ni)
                    lo = std::max(umin[a0], umin[a1]);
                break;
            case Op::IAndOr:
                kv = KnownBits32::bit_or(KnownBits32::bit_and(kb_of(a0), kb_of(a1)), kb_of(a2));
                if (a2 < ni)
                    lo = umin[a2];
                break;
            case Op::IOr3:
                kv = KnownBits32::bit_or(KnownBits32::bit_or(kb_of(a0), kb_of(a1)), kb_of(a2));
                if (a0 < ni && a1 < ni && a2 < ni)
                    lo = std::max({umin[a0], umin[a1], umin[a2]});
                break;
            case Op::IXor:
                kv = KnownBits32::bit_xor(kb_of(a0), kb_of(a1));
                break;
            case Op::INot:
                kv = KnownBits32::bit_not(kb_of(a0));
                break;
            case Op::IAndN2:
                kv = KnownBits32::bit_andn2(kb_of(a0), kb_of(a1));
                if (a0 < ni)
                    hi = umax[a0];
                break;
            case Op::IOrN2:
                kv = KnownBits32::bit_orn2(kb_of(a0), kb_of(a1));
                if (a0 < ni)
                    lo = umin[a0];
                break;
            case Op::IBfi:
                kv = KnownBits32::bit_bfi(kb_of(a0), kb_of(a1), kb_of(a2));
                break;
            case Op::IShl:
                if (m.is_const32(a1, ck))
                    kv = KnownBits32::shl_const(kb_of(a0), ck);
                break;
            case Op::ILShr:
                if (m.is_const32(a1, ck)) {
                    const uint32_t s = ck & 31u;
                    kv = KnownBits32::lshr_const(kb_of(a0), s);
                    if (a0 < ni) {
                        lo = umin[a0] >> s;
                        hi = umax[a0] >> s;
                    }
                }
                break;
            case Op::IAShr:
                if (m.is_const32(a1, ck))
                    kv = KnownBits32::ashr_const(kb_of(a0), ck);
                break;
            case Op::ILshlOr:
                if (m.is_const32(a1, ck)) {
                    kv = KnownBits32::bit_or(KnownBits32::shl_const(kb_of(a0), ck), kb_of(a2));
                    if (a2 < ni)
                        lo = umin[a2];
                }
                break;
            case Op::IBfeU:
                if (m.is_const32(a1, ck) && m.is_const32(a2, ck2))
                    kv = KnownBits32::bfe_const(kb_of(a0), ck, ck2, false);
                break;
            case Op::IBfeS:
                if (m.is_const32(a1, ck) && m.is_const32(a2, ck2))
                    kv = KnownBits32::bfe_const(kb_of(a0), ck, ck2, true);
                break;
            case Op::IAdd:
                kv = KnownBits32::add(kb_of(a0), kb_of(a1));
                if (a0 < ni && a1 < ni && uint64_t(umax[a0]) + uint64_t(umax[a1]) <= 0xffffffffull) {
                    lo = umin[a0] + umin[a1];
                    hi = umax[a0] + umax[a1];
                }
                break;
            case Op::IMinU:
                if (a0 < ni && a1 < ni) {
                    lo = std::min(umin[a0], umin[a1]);
                    hi = std::min(umax[a0], umax[a1]);
                }
                break;
            case Op::IMaxU:
                if (a0 < ni && a1 < ni) {
                    lo = std::max(umin[a0], umin[a1]);
                    hi = std::max(umax[a0], umax[a1]);
                }
                break;
            case Op::IMin3U:
                if (a0 < ni && a1 < ni && a2 < ni) {
                    lo = std::min({umin[a0], umin[a1], umin[a2]});
                    hi = std::min({umax[a0], umax[a1], umax[a2]});
                }
                break;
            case Op::IMax3U:
                if (a0 < ni && a1 < ni && a2 < ni) {
                    lo = std::max({umin[a0], umin[a1], umin[a2]});
                    hi = std::max({umax[a0], umax[a1], umax[a2]});
                }
                break;
            default:
                break;
            }
            if (ins.umax >= ins.umin) {
                lo = std::max(lo, ins.umin);
                hi = std::min(hi, ins.umax);
            }
            if (!kv.conflict()) {
                lo = std::max(lo, kv.one);
                hi = std::min(hi, ~kv.zero);
                if (hi < ~0u && hi > 0u) {
                    const uint32_t lz = uint32_t(std::countl_zero(hi));
                    if (lz > 0u)
                        kv.zero |= (~0u << (32u - lz));
                } else if (hi == 0u) {
                    kv = KnownBits32::constant(0u);
                }
            }
            if (lo > hi) {
                lo = 0u;
                hi = ~0u;
                kv = KnownBits32::unknown();
            }
            kb[v] = kv;
            umin[v] = lo;
            umax[v] = hi;
        }
    }
}

// Optimistic fixed-point over `m.rpo` with bounded loop-header Phi widening so bounded/clamped/LaneSelect loop Phis
// converge cleanly to finite while unbounded loop accumulators (e.g. Phi(0, Phi + 1)) widen to +Inf and stay sound.
bool FnzProver::run_forward_fixpoint() {
    std::vector<uint8_t> phi_lo_steps(ni, 0), phi_hi_steps(ni, 0), phi_ma_steps(ni, 0);
    auto read_raw_fn = [this](ValueId v) -> FloatInfo { return read_raw(v); };
    for (int round = 0; round < 32; round++) {
        bool changed = false;
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            const IrBlock& B = m.blocks[b];
            const auto& bfs = blk_facts[b];
            const PredCtx bpctx{m, &fact, 0, nullptr};
            auto read_in_blk = [&](ValueId v) -> FloatInfo { return apply_pfs(v, read_raw(v), bfs); };
            auto read_cond_arm_fwd = [&](ValueId v, ValueId cond, bool truth) -> FloatInfo {
                FloatInfo base = read_in_blk(v);
                std::vector<PredFact> arm_pfs;
                extract_pred_facts(bpctx, cond, truth, arm_pfs);
                if (arm_pfs.empty())
                    return base;
                // Re-evaluate up to 2 steps inside this arm with the condition's predicate facts!
                auto read_arm1 = [&](ValueId x) -> FloatInfo { return apply_pfs(x, read_in_blk(x), arm_pfs); };
                auto read_arm0 = [&](ValueId x, ValueId, bool) -> FloatInfo { return read_arm1(x); };
                FloatInfo direct = apply_pfs(v, base, arm_pfs);
                const IrInst& vi = m.insts[v];
                if (vi.op != Op::Phi && vi.op != Op::ReadFirstLane && vi.op != Op::ReadLane && vi.op != Op::DsSwizzle &&
                    vi.op != Op::Dpp16 && vi.op != Op::Dpp8 && vi.op != Op::PermLaneX16 && vi.op != Op::Extract) {
                    FloatInfo re = transfer_with(*this, v, read_arm1, read_arm0, bpctx);
                    if (re.valid())
                        direct = fi_intersect(direct, re);
                }
                return direct;
            };
            for (ValueId v : B.phis) {
                if (m.insts[v].flags & IF_Dead)
                    continue;
                FloatInfo nf = transfer_with(*this, v, read_raw_fn, read_cond_arm_fwd, bpctx);
                if (dom.is_loop_hdr[b] && fact[v].valid() && nf.valid()) {
                    nf = fi_meet(fact[v], nf);
                    if (nf.no_neg_inf() && fact[v].no_neg_inf() && nf.lo < fact[v].lo) {
                        if (++phi_lo_steps[v] > 2) {
                            nf.flags &= uint8_t(~FI_NO_NEG_INF);
                            nf.lo = -INFINITY;
                        }
                    }
                    if (nf.no_pos_inf() && fact[v].no_pos_inf() && nf.hi > fact[v].hi) {
                        if (++phi_hi_steps[v] > 2) {
                            nf.flags &= uint8_t(~FI_NO_POS_INF);
                            nf.hi = +INFINITY;
                        }
                    }
                    if ((nf.flags & FI_NONZERO) && (fact[v].flags & FI_NONZERO) && nf.min_abs < fact[v].min_abs) {
                        if (++phi_ma_steps[v] > 2) {
                            nf.flags &= uint8_t(~FI_NONZERO);
                            nf.min_abs = 0.0;
                        }
                    }
                    nf.normalize();
                }
                if (fact[v] != nf) {
                    fact[v] = nf;
                    changed = true;
                }
            }
            for (ValueId v : B.body) {
                if (m.insts[v].flags & IF_Dead)
                    continue;
                FloatInfo nf = transfer_with(*this, v, read_in_blk, read_cond_arm_fwd, bpctx);
                if (fact[v] != nf) {
                    fact[v] = nf;
                    changed = true;
                }
            }
        }
        if (!changed)
            return true;
    }
    return false;
}

// Enrich dominator-tree per-block FCmp facts with converged non-constant finite operand bounds.
void FnzProver::enrich_dom_pred_facts() {
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead || b == m.rpo[0])
            continue;
        const PredCtx bpctx{m, &fact, 0, blk_b1s[b].empty() ? nullptr : &blk_b1s[b]};
        const int32_t idm = dom.idom[b];
        if (idm >= 0 && uint32_t(idm) != b) {
            for (const PredFact& pf : blk_facts[uint32_t(idm)])
                push_pred_fact(bpctx, pf.val, pf.refine, blk_facts[b]);
        }
        if (m.blocks[b].preds.size() == 1) {
            const BlockId p = m.blocks[b].preds[0];
            if (p < nb && !m.blocks[p].dead && m.blocks[p].term) {
                const IrInst& tm = m.insts[m.blocks[p].term];
                if (tm.op == Op::CondBranch && tm.args[0]) {
                    const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
                    if (t != f && (b == t || b == f))
                        extract_pred_facts(bpctx, tm.args[0], b == t, blk_facts[b]);
                }
            }
        }
    }
}

void FnzProver::warm_eval_cond(ValueId c, int wd, ValueId cur_v, int d, uint32_t g, const PredCtx& cur_pctx,
                               ValueId exec, const std::vector<PredFact>& pfs) {
    if (!c || c >= ni || wd > 5)
        return;
    const IrInst& ci = m.insts[c];
    if (ci.op == Op::Copy || ci.op == Op::LNot) {
        warm_eval_cond(ci.args[0], wd + 1, cur_v, d, g, cur_pctx, exec, pfs);
    } else if (ci.op == Op::LAnd || ci.op == Op::LOr) {
        warm_eval_cond(ci.args[0], wd + 1, cur_v, d, g, cur_pctx, exec, pfs);
        warm_eval_cond(ci.args[1], wd + 1, cur_v, d, g, cur_pctx, exec, pfs);
    } else if (ci.op == Op::FCmp) {
        uint32_t ck = 0;
        auto maybe_warm = [&](ValueId arg) {
            if (!arg || arg == cur_v || m.is_const32(arg, ck))
                return;
            const FloatInfo* fv = cur_pctx.fact_of(arg);
            if (fv && fv->no_nan())
                return;
            (void)eval_under_root_rec(arg, d + 2, g, cur_pctx, exec, pfs);
        };
        maybe_warm(ci.args[0]);
        maybe_warm(ci.args[1]);
    }
}

FloatInfo FnzProver::eval_under_root_rec(ValueId v, int d, uint32_t g, const PredCtx& base_pctx, ValueId exec,
                                         const std::vector<PredFact>& pfs) {
    PredCtx cur_pctx = base_pctx;
    cur_pctx.memo_facts = &memo_val;
    cur_pctx.memo_gen = &memo_gen;
    cur_pctx.gen = g;
    const FloatInfo base = apply_pfs(v, read_final(v), pfs);
    if (!v || v >= ni || d > 20)
        return base;
    if (memo_gen[v] == g)
        return memo_val[v];
    memo_gen[v] = g;
    memo_val[v] = base;
    const IrInst& ins = m.insts[v];
    FloatInfo res = base;
    if ((ins.op == Op::LaneSelect || ins.op == Op::Select) && cur_pctx.known_true(ins.args[0])) {
        res = fi_intersect(base, eval_under_root_rec(ins.args[1], d + 1, g, cur_pctx, exec, pfs));
    } else if ((ins.op == Op::LaneSelect || ins.op == Op::Select) && cur_pctx.known_false(ins.args[0])) {
        res = fi_intersect(base, eval_under_root_rec(ins.args[2], d + 1, g, cur_pctx, exec, pfs));
    } else if (ins.op == Op::Phi) {
        const BlockId pb = ins.block;
        const bool exec_dom = !exec || hoisted(m.insts[exec].op) ||
                              (dom.dom(m.insts[exec].block, pb) && (!dom.is_loop_hdr[pb] || m.insts[exec].block != pb));
        if (pb < dom.is_loop_hdr.size() && !dom.is_loop_hdr[pb] && exec_dom) {
            FloatInfo acc = FloatInfo::top();
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                const ValueId av = ins.extra[k];
                if (av == v)
                    continue;
                acc = fi_meet(acc, eval_under_root_rec(av, d + 1, g, cur_pctx, exec, pfs));
            }
            if (acc.valid())
                res = fi_intersect(base, acc);
        } else if (pb < dom.is_loop_hdr.size() && dom.is_loop_hdr[pb] && exec && exec_dom) {
            // Sound bounded multi-step inductive post-fixpoint check for loop-header Phis under a
            // loop-invariant `exec`: start from pre-header `init_fi` and iterate up to 3 steps
            // (`cand = fi_meet(cand, back_fi)`); accept iff `cand` converges to a finite post-fixpoint.
            // Only loop-invariant predicates (`exec` dominating `pb`) may be used on back-edges.
            const PredCtx loop_pctx{m, &fact, exec, nullptr};
            FloatInfo init_fi = FloatInfo::top();
            bool has_init = false, has_back = false;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId av = ins.extra[k];
                const BlockId pr = ins.extra[k + 1];
                if (av == v)
                    continue;
                if (pr < dom.rpo_pos.size() && dom.rpo_pos[pr] >= dom.rpo_pos[pb]) {
                    has_back = true;
                } else {
                    has_init = true;
                    init_fi = fi_meet(init_fi, eval_under_root_rec(av, d + 1, g, loop_pctx, exec, pfs));
                }
            }
            if (has_init && has_back && init_fi.is_finite()) {
                FloatInfo cand = init_fi;
                bool ok = false;
                for (int step = 0; step < 3 && cand.is_finite(); step++) {
                    if (cur_memo_gen == ~0u)
                        break;
                    const uint32_t sgen = ++cur_memo_gen;
                    memo_gen[v] = sgen;
                    memo_val[v] = cand;
                    FloatInfo back_fi = FloatInfo::top();
                    for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                        const ValueId av = ins.extra[k];
                        const BlockId pr = ins.extra[k + 1];
                        if (av == v)
                            continue;
                        if (pr < dom.rpo_pos.size() && dom.rpo_pos[pr] >= dom.rpo_pos[pb])
                            back_fi = fi_meet(back_fi, eval_under_root_rec(av, d + 1, sgen, loop_pctx, exec, pfs));
                    }
                    if (!back_fi.valid())
                        break;
                    const FloatInfo next = fi_meet(cand, back_fi);
                    if (next == cand) {
                        ok = true;
                        break;
                    }
                    cand = next;
                }
                if (ok && cand.is_finite())
                    res = fi_intersect(base, cand);
            }
        }
    } else if (ins.op != Op::ReadFirstLane && ins.op != Op::ReadLane && ins.op != Op::DsSwizzle &&
               ins.op != Op::Dpp16 && ins.op != Op::Dpp8 && ins.op != Op::PermLaneX16 && ins.op != Op::Extract) {
        auto rec = [&](ValueId a) -> FloatInfo { return eval_under_root_rec(a, d + 1, g, cur_pctx, exec, pfs); };
        auto rec_arm = [&](ValueId a, ValueId cond, bool truth) -> FloatInfo {
            if (truth && cur_pctx.known_true(cond))
                return eval_under_root_rec(a, d + 1, g, cur_pctx, exec, pfs);
            if (!truth && cur_pctx.known_false(cond))
                return eval_under_root_rec(a, d + 1, g, cur_pctx, exec, pfs);
            warm_eval_cond(cond, 0, v, d, g, cur_pctx, exec, pfs);
            std::vector<PredFact> apfs;
            extract_pred_facts(cur_pctx, cond, truth, apfs);
            FloatInfo cur = eval_under_root_rec(a, d + 1, g, cur_pctx, exec, pfs);
            if (apfs.empty())
                return cur;
            cur = apply_pfs(a, cur, apfs);
            const IrInst& ai = m.insts[a];
            if (ai.op != Op::Phi && ai.op != Op::ReadFirstLane && ai.op != Op::ReadLane && ai.op != Op::DsSwizzle &&
                ai.op != Op::Dpp16 && ai.op != Op::Dpp8 && ai.op != Op::PermLaneX16 && ai.op != Op::Extract) {
                auto ra = [&](ValueId x) -> FloatInfo {
                    return apply_pfs(x, eval_under_root_rec(x, d + 2, g, cur_pctx, exec, pfs), apfs);
                };
                auto ra0 = [&](ValueId x, ValueId, bool) -> FloatInfo { return ra(x); };
                FloatInfo re = transfer_with(*this, a, ra, ra0, cur_pctx);
                if (re.valid())
                    cur = fi_intersect(cur, re);
            }
            return cur;
        };
        FloatInfo re = transfer_with(*this, v, rec, rec_arm, cur_pctx);
        if (re.valid())
            res = fi_intersect(base, re);
    }
    res = apply_pfs(v, res, pfs);
    memo_gen[v] = g;
    memo_val[v] = res;
    return res;
}

FloatInfo FnzProver::eval_under_root(ValueId root, ValueId exec, BlockId use_blk) {
    if (!root || root >= ni)
        return FloatInfo::bottom();
    const std::vector<std::pair<ValueId, bool>>* ub1s = blk_b1s[use_blk].empty() ? nullptr : &blk_b1s[use_blk];
    const PredCtx pctx{m, &fact, exec, ub1s};
    const bool reuse = exec == last_memo_exec && use_blk == last_memo_blk && last_memo_root_gen != 0;
    if (!reuse) {
        cached_pfs = blk_facts[use_blk];
        if (exec)
            extract_pred_facts(pctx, exec, true, cached_pfs);
    }
    const std::vector<PredFact>& pfs = cached_pfs;
    if (!exec && pfs.empty())
        return read_final(root);
    if (memo_gen.size() < ni) {
        memo_val.assign(ni, FloatInfo::bottom());
        memo_gen.assign(ni, 0);
    }
    uint32_t root_gen = last_memo_root_gen;
    if (!reuse) {
        if (++cur_memo_gen == 0) {
            std::fill(memo_gen.begin(), memo_gen.end(), 0);
            cur_memo_gen = 1;
        }
        root_gen = cur_memo_gen;
        last_memo_exec = exec;
        last_memo_blk = use_blk;
        last_memo_root_gen = root_gen;
    }
    return eval_under_root_rec(root, 0, root_gen, pctx, exec, pfs);
}

} // namespace fnz_detail

std::span<const RootBufferMetaFact> swap_fold_root_buffer_meta(std::span<const RootBufferMetaFact> facts) {
    const std::span<const RootBufferMetaFact> prev = g_fold_root_buf_meta;
    g_fold_root_buf_meta = facts;
    return prev;
}

uint32_t prove_fmul_fnz_with_buf_meta(IrModule& m, std::span<const RootBufferMetaFact> facts) {
    const std::span<const RootBufferMetaFact> prev = swap_fold_root_buffer_meta(facts);
    const uint32_t n = prove_fmul_fnz(m);
    (void)swap_fold_root_buffer_meta(prev);
    return n;
}

// Monotone interval + float-classification dataflow proving finite / finite-non-zero f32 values to mark
// FMulLegacy / FMadLegacy with IF_FmulFnz (or upgrade to plain FMul / FMad when signed-zero matches identically),
// and upgrade CvtF16F32 -> CvtF16F32NoNaN when proven finite.
// Soundness:
//   - `fma(a, b, +0.0f)` with FTZ & NoContraction is bit-exact for RDNA2 `v_mul_legacy_f32(a, b)` whenever
//     (fnz(a) || fnz(b)) OR (finite(a) && finite(b)), because 0*Inf and 0*NaN are impossible and (+-0.0)+(+0.0)==+0.0.
//   - Plain `OpFMul(a, b)` is bit-exact for `v_mul_legacy_f32(a, b)` whenever (fnz(a) && fnz(b)) OR both operands are
//     finite, non-negative, and cannot be -0.0 (neither can trigger the legacy zero rule or produce -0.0 from zero).
uint32_t prove_fmul_fnz(IrModule& m, bool full_fp_proofs) {
    if (m.insts.size() <= 1 || m.blocks.empty() || m.rpo.empty())
        return 0;

    bool has_obs_candidates = false;
    if (!scan_fnz_targets(m, full_fp_proofs, has_obs_candidates))
        return 0;

    const std::span<const RootBufferMetaFact> buf_facts =
        m.compute_shell ? std::span<const RootBufferMetaFact>{} : g_fold_root_buf_meta;
    FnzProver prover(m, full_fp_proofs, buf_facts);
    prover.build_dom_pred_facts();
    prover.seed_hoisted_facts();
    prover.compute_known_bits_rpo();
    if (!prover.run_forward_fixpoint())
        return 0;

    prover.enrich_dom_pred_facts();
    if (has_obs_candidates)
        prover.compute_observed_exec();

    const uint32_t proved = prover.apply_fp_proofs();
    if (full_fp_proofs)
        prover.propagate_backward_fp_demand();
    return proved;
}

std::vector<uint8_t> find_clamped_legacy_muls(const IrModule& m) {
    constexpr uint8_t clamped = 1u, escapes = 2u;
    std::vector<uint8_t> uses(m.insts.size(), 0);
    auto use = [&](ValueId value, bool clamp) {
        if (value && value < m.insts.size() && m.insts[value].op == Op::FMulLegacy &&
            !(m.insts[value].flags & IF_FmulFnz))
            uses[value] |= clamp ? clamped : escapes;
    };
    for (const IrInst& ins : m.insts) {
        if (ins.flags & IF_Dead)
            continue;
        if (ins.op == Op::FClamp01) {
            use(ins.args[0], true);
            continue;
        }
        for (ValueId arg : ins.args)
            use(arg, false);
        const size_t stride = ins.op == Op::Phi ? 2 : 1;
        for (size_t i = 0; i < ins.extra.size(); i += stride)
            use(ins.extra[i], false);
    }
    for (const ShellReturnState& sr : m.shell_returns)
        for (const auto& [reg, v] : sr.regs)
            use(v, false);
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId v : fn.ret_vals)
            use(v, false);
    for (const LockstepRegion& region : m.regions)
        use(region.live_var, false);
    for (uint8_t& use : uses)
        use = use == clamped;
    return uses;
}

} // namespace xlat::ir
