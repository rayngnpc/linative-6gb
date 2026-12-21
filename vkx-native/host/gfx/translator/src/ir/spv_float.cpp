// Unit E2: Float32/64 ALU, transcendentals, half-precision, and conversions -> SPIR-V.
// Owned by writer E2; proven against tests/forms/{u3_valu_float,u4_trans,u5_half,u11_float_cmp_cvt}.py.
//
// The formulas are today's (src/lower/u3_valu_float.cpp, u4_trans.cpp, u5_half.cpp, u11_float_cmp_cvt.cpp and the
// shared helpers of src/emit/float.cpp), carried over unchanged: each odd-looking step was put there by a form that
// failed on real hardware. Values are handled as their 32-bit patterns (u32) and cast at the boundary.
#include "pass.h"
#include "pass_fold_internal.h"
#include "spv_emit.h"

#include <bit>
#include <cstdlib>
#include <unordered_map>

namespace xlat::ir {

namespace {

enum : uint32_t {
    G_RoundEven = 2,
    G_Trunc = 3,
    G_FAbs = 4,
    G_Floor = 8,
    G_Ceil = 9,
    G_Fract = 10,
    G_Sin = 13,
    G_Cos = 14,
    G_Exp2 = 29,
    G_Log2 = 30,
    G_Sqrt = 31,
    G_InverseSqrt = 32,
    G_UMin = 38,
    G_Fma = 50,
    G_PackHalf2x16 = 58,
    G_UnpackHalf2x16 = 62,
    G_NMin = 79,
    G_NMax = 80,
    G_NClamp = 81,
};
enum : uint16_t {
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpFConvert = 115,
    OpFDiv = 136,
    OpIsNan = 156,
    OpFOrdEqual = 180,
    OpFOrdLessThan = 184,
    OpFUnordLessThan = 185,
    OpFOrdGreaterThan = 186,
    OpFUnordGreaterThan = 187,
    OpFOrdLessThanEqual = 188,
    OpFUnordLessThanEqual = 189,
    OpFOrdGreaterThanEqual = 190,
    OpFUnordGreaterThanEqual = 191,
};

// CmpPred (RDNA2 VOPC 0..15) -> 0 false, 1 true, 2 ordered, 3 unordered, else the SPIR-V float compare.
constexpr uint16_t kFloatCmp[16] = {0, 184, 180, 188, 186, 182, 190, 2, 3, 185, 181, 189, 187, 183, 191, 1};

enum : uint8_t { K_zero = 1, K_one = 2 };

struct FloatEmit {
    SpvEmitCtx& x;
    spv::Module& m;
    const IrModule& ir;
    const IrInst& ins;
    const uint32_t u32, f32, b1;
    const bool ftz;          // the device flushes f32 denormals in arithmetic
    bool flush_here = false; // the instruction is a float identity: flushf flushes on any device

    FloatEmit(SpvEmitCtx& c, const IrInst& i)
        : x(c), m(c.m), ir(c.ir), ins(i), u32(c.t_u32), f32(c.t_f32), b1(c.t_bool),
          ftz(c.opts.device_flushes_denormals) {}

    // --- Primitives ---
    uint32_t c(uint32_t v) { return x.c32(v); }
    // One value, two views: a float and its bits. Each cast made (or found) here is remembered both ways, so a cast
    // back to where a value came from is that value again, not a new instruction (all within this instruction's block).
    std::unordered_map<uint32_t, uint32_t> f_of, u_of;  // bits -> float, float -> bits
    std::unordered_map<uint32_t, uint32_t> unpack_f16_; // u32 word -> v2f32 UnpackHalf2x16 result
    void pair(uint32_t u, uint32_t f) {
        f_of.emplace(u, f);
        u_of.emplace(f, u);
    }
    uint32_t to_f(uint32_t u) {
        if (const auto it = f_of.find(u); it != f_of.end())
            return it->second;
        const uint32_t f = m.op(spv::OpBitcast, f32, {u});
        pair(u, f);
        return f;
    }
    uint32_t to_u(uint32_t f) {
        if (const auto it = u_of.find(f); it != u_of.end())
            return it->second;
        const uint32_t u = m.op(spv::OpBitcast, u32, {f});
        pair(u, f);
        return u;
    }
    uint32_t bin(uint16_t o, uint32_t a, uint32_t b, uint32_t ty = 0) { return m.op(o, ty ? ty : u32, {a, b}); }
    uint32_t cmp(uint16_t o, uint32_t a, uint32_t b) { return m.op(o, b1, {a, b}); }
    uint32_t sel(uint32_t cnd, uint32_t a, uint32_t b) { return m.op(spv::OpSelect, u32, {cnd, a, b}); }
    uint32_t land(uint32_t a, uint32_t b) { return m.op(spv::OpLogicalAnd, b1, {a, b}); }
    uint32_t lor(uint32_t a, uint32_t b) { return m.op(spv::OpLogicalOr, b1, {a, b}); }
    uint32_t lnot(uint32_t a) { return m.op(spv::OpLogicalNot, b1, {a}); }
    uint32_t isnan(uint32_t f) { return m.op(OpIsNan, b1, {f}); }
    uint32_t fop(uint16_t o, uint32_t a, uint32_t b) { return x.no_contraction(m.op(o, f32, {a, b})); }
    uint32_t fop_arith(uint16_t o, uint32_t a, uint32_t b, bool non_nan_finite = false) {
        if (fast_math() >= 1 && x.opts.caps.float_controls2)
            return m.op(o, f32, {a, b}); // inherits entry-point FPFastMathDefault (0x7000f or 0x7)
        if (x.opts.caps.float_controls2) {
            uint32_t fm = 0;
            if (x.allow_fp_contraction)
                fm |= spv::FPFastMathAllowContract;
            if (non_nan_finite)
                fm |= spv::FPFastMathNotNaN | spv::FPFastMathNotInf;
            if (fm != 0)
                return x.fp_fast_math(m.op(o, f32, {a, b}), fm);
        }
        return x.allow_fp_contraction ? x.contractible(m.op(o, f32, {a, b})) : fop(o, a, b);
    }
    uint32_t fabs_(uint32_t f) { return x.glsl(G_FAbs, f32, {f}); }
    uint32_t t_v2f() { return m.t_vec(f32, 2); }

    uint8_t fast_math() const { return x.opts.fast_math; }
    bool native_pc_fp() const { return x.native_pc_fp(); }
    bool fast_fp_ftz() const { return ftz && (x.opts.fast_fp_ftz || fast_math() >= 1 || native_pc_fp()); }
    bool native_f16_arith() const {
        if (fast_math() >= 1)
            return x.opts.device_float16;
        return supports_native_float16_arith(x.opts.device_float16, x.opts.device_float16, x.opts.device_float16_szinp);
    }

    // GLSL.std.450 on f32. NVIDIA's FRND.RM/RP (Floor/Ceil) does not flush f32 denormal inputs even though arithmetic
    // ops do: Floor(-denorm) = -1.0, Ceil(+denorm) = +1.0. Flush only the affected denormal half-range on FTZ devices.
    uint32_t glsl(uint32_t op, std::initializer_list<uint32_t> args, bool skip_subnorm_guard = false) {
        const uint32_t r = x.glsl(op, f32, args);
        if (ftz && !fast_math() && !native_pc_fp() && !skip_subnorm_guard && (op == G_Floor || op == G_Ceil) &&
            args.size() == 1) {
            const uint32_t u = to_u(*args.begin());
            const uint32_t base = op == G_Floor ? 0x80000001u : 1u;
            const uint32_t den = cmp(spv::OpULessThan, bin(spv::OpISub, u, c(base)), c(0x007fffffu));
            return m.op(spv::OpSelect, f32, {den, m.c_f32(op == G_Floor ? -0.0f : 0.0f), r});
        }
        return r;
    }

    // Rounded once on every device that has SPV_KHR_fma (GLSL Fma rounds twice on RADV: q70, 23227 +0x2d00).
    uint32_t fma_dev(uint32_t a, uint32_t b, uint32_t cc, bool require_khr = false) {
        return x.fma_f32(a, b, cc, require_khr);
    }

    // --- Operands ---
    // An F32 value as the core made it; a Bitcast from U32 is paired with its source, so both views cost nothing.
    uint32_t fval(ValueId v) {
        const IrInst& i = ir.insts[v];
        if (i.ty != Ty::F32)
            return to_f(x.val(v));
        const uint32_t f = x.val(v);
        if (i.op == Op::Bitcast && ir.insts[i.args[0]].ty == Ty::U32)
            pair(x.val(i.args[0]), f);
        return f;
    }
    // The 32-bit pattern of an F32/U32 value.
    uint32_t bits(ValueId v) { return ir.insts[v].ty == Ty::F32 ? to_u(fval(v)) : x.val(v); }
    uint32_t A(int k) { return bits(ins.args[k]); }
    uint32_t F(int k) { return fval(ins.args[k]); }
    uint32_t bits64(ValueId v) {
        const IrInst& i = ir.insts[v];
        if (i.ty == Ty::F64) {
            if (i.op == Op::Bitcast && ir.insts[i.args[0]].ty == Ty::U64)
                return x.val(i.args[0]);
            return m.op(spv::OpBitcast, x.t_u64, {x.val(v)});
        }
        return x.val(v);
    }

    // The bits a value has when the device's compiler can see them as a constant (Undef is emitted as 0).
    bool const_bits(ValueId v, uint32_t& out, int depth = 0) const {
        if (!v || v >= ir.insts.size() || depth > 8)
            return false;
        const IrInst& i = ir.insts[v];
        switch (i.op) {
        case Op::Const32:
            out = uint32_t(i.imm);
            return true;
        case Op::Undef:
            out = 0;
            return i.ty == Ty::U32 || i.ty == Ty::F32;
        case Op::Bitcast:
        case Op::Copy:
            return (i.ty == Ty::U32 || i.ty == Ty::F32) && const_bits(i.args[0], out, depth + 1);
        case Op::FAbs:
            if (!const_bits(i.args[0], out, depth + 1))
                return false;
            out &= 0x7fffffffu;
            return true;
        case Op::FNeg:
            if (!const_bits(i.args[0], out, depth + 1))
                return false;
            out ^= 0x80000000u;
            return true;
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor: {
            uint32_t a, b;
            if (i.ty != Ty::U32 || !const_bits(i.args[0], a, depth + 1) || !const_bits(i.args[1], b, depth + 1))
                return false;
            out = i.op == Op::IAnd ? a & b : i.op == Op::IOr ? a | b : a ^ b;
            return true;
        }
        default:
            return false;
        }
    }
    uint8_t kclass(int k) const {
        uint32_t v;
        if (!ins.args[k] || !const_bits(ins.args[k], v))
            return 0;
        const uint32_t a = v & 0x7fffffffu;
        return a == 0 ? K_zero : a == 0x3f800000u ? K_one : 0;
    }

    // Rule 2 holds only where the device performs arithmetic. A float instruction with an operand of the right constant
    // value can compile to a move or a negation of another operand (Mesa folds x - 0.0 to x), which passes a denormal
    // through: such an instruction is a float identity, and its flushf calls flush on any device (src/emit/float.cpp
    // float_identity, measured by the directed forms of u3_valu_float.py). FCmp against +-0.0 is lowered directly
    // against +-2^-126 below without flushing, and v_sin_f32 reads its input's bits (u4_trans.py).
    bool float_identity() const {
        if (!ftz || fast_math() >= 1 || native_pc_fp())
            return false;
        const uint8_t k0 = kclass(0), k1 = kclass(1);
        const bool z = k0 == K_zero || k1 == K_zero, one = k0 == K_one || k1 == K_one;
        switch (ins.op) {
        case Op::FAdd:
        case Op::FSub:
            return z;
        case Op::FMul:
        case Op::FMulLegacy:
            return one;
        case Op::FFma:
        case Op::FMad:
            return z || (kclass(2) == K_zero && one);
        case Op::FMadLegacy:
            return z || one;
        case Op::FSin:
            return true;
        default:
            return false;
        }
    }

    // --- Shared float helpers (src/emit/float.cpp) ---
    uint32_t flushf(uint32_t v) { return x.flush_f32(v, flush_here); }
    uint32_t ff(uint32_t v) { return to_f(flushf(v)); }
    // The same flush on a float. Where the device flushes and the instruction is no identity, nothing to do. On a
    // device that keeps denormals, in float: |x| < 2^-126 gives x * 0.0, the zero of x's sign (exact there, and not
    // folded under SignedZeroInfNanPreserve; NaN fails the compare and passes as it is). An identity on a flushing
    // device keeps the integer form (a multiply might be what its compiler folds).
    uint32_t flush_f(uint32_t f) {
        if (fast_math() >= 1 || (ftz && !flush_here))
            return f;
        if (ftz)
            return to_f(flushf(to_u(f)));
        const uint32_t tiny = cmp(OpFOrdLessThan, fabs_(f), m.c_f32(0x1p-126f));
        return m.op(spv::OpSelect, f32, {tiny, fop(spv::OpFMul, f, m.c_f32(0.0f)), f});
    }
    uint32_t FF(int k) { return flush_f(F(k)); } // operand k as a flushed float

    // FTZ is monotone in the order -Inf ... -0 < +0 ... +Inf. On a target whose numeric
    // min/max respects that order, flushing the final extremum is equivalent to flushing
    // every operand before reducing. The FTZ consumer proof permits even that flush to be deferred.
    uint32_t finish_extremum(uint32_t numeric) {
        const uint32_t raw = to_u(numeric);
        const bool f32_extremum =
            ins.op == Op::FMin || ins.op == Op::FMax || ins.op == Op::FMin3 || ins.op == Op::FMax3;
        if (f32_extremum && (ins.fp_proof & (FP_FtzConsumed | FP_NoSubnorm)))
            return raw;
        return x.flush_f32(raw, true);
    }

    // V_MIN/MAX_F32 (sim/valu.py fmin, fmax): a NaN operand gives the other; -0 is below +0; inputs flushed.
    uint32_t fminmax(uint32_t a, uint32_t b, bool mx) {
        if (fast_math() >= 1 || fast_fp_ftz())
            return to_u(x.glsl(mx ? G_NMax : G_NMin, f32, {to_f(a), to_f(b)}));
        if (ftz) {
            const uint32_t numeric = x.glsl(mx ? G_NMax : G_NMin, f32, {to_f(a), to_f(b)});
            if (x.opts.caps.minmax_orders_zero)
                return finish_extremum(numeric);
            const uint32_t nm = to_u(numeric);
            const uint32_t exp_mask = c(0x7f800000u), sgn_mask = c(0x80000000u);
            const uint32_t a_or_b = bin(spv::OpBitwiseOr, a, b);
            const uint32_t z = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, nm, exp_mask), c(0));
            const uint32_t both_z = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, a_or_b, exp_mask), c(0));
            const uint32_t tie_src = mx ? bin(spv::OpBitwiseAnd, a, b) : a_or_b;
            const uint32_t tie = bin(spv::OpBitwiseAnd, tie_src, sgn_mask);
            const uint32_t zres = sel(both_z, tie, bin(spv::OpBitwiseAnd, nm, sgn_mask));
            return sel(z, zres, nm);
        }
        a = flushf(a);
        b = flushf(b);
        const uint32_t fa = to_f(a), fb = to_f(b);
        const uint32_t an = isnan(fa), bn = isnan(fb);
        const uint32_t less = cmp(mx ? OpFOrdGreaterThan : OpFOrdLessThan, fa, fb);
        const uint32_t eq = cmp(OpFOrdEqual, fa, fb);
        const uint32_t tie = bin(mx ? spv::OpBitwiseAnd : spv::OpBitwiseOr, a, b); // equal: zeros by sign
        uint32_t r = sel(less, a, b);
        r = sel(eq, tie, r);
        r = sel(bn, a, r);
        return sel(an, sel(bn, a, b), r);
    }

    // V_MIN3/MAX3_F32: direct 3-input NMin/NMax with a single zero/denormal sign tie on FTZ devices.
    uint32_t fminmax3(uint32_t a, uint32_t b, uint32_t cc, bool mx) {
        if (fast_math() >= 1 || fast_fp_ftz()) {
            const uint32_t op = mx ? G_NMax : G_NMin;
            return to_u(x.glsl(op, f32, {x.glsl(op, f32, {to_f(a), to_f(b)}), to_f(cc)}));
        }
        if (ftz) {
            const uint32_t op = mx ? G_NMax : G_NMin;
            const uint32_t numeric = x.glsl(op, f32, {x.glsl(op, f32, {to_f(a), to_f(b)}), to_f(cc)});
            if (x.opts.caps.minmax_orders_zero)
                return finish_extremum(numeric);
            const uint32_t nm = to_u(numeric);
            const uint32_t exp_mask = c(0x7f800000u), sgn_mask = c(0x80000000u);
            auto is_z = [&](uint32_t v) { return cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, v, exp_mask), c(0)); };
            const uint32_t z = is_z(nm);
            const uint32_t def = mx ? sgn_mask : c(0);
            const uint32_t sa = sel(is_z(a), a, def);
            const uint32_t sb = sel(is_z(b), b, def);
            const uint32_t sc = sel(is_z(cc), cc, def);
            const uint16_t comb = mx ? spv::OpBitwiseAnd : spv::OpBitwiseOr;
            const uint32_t zsgn = bin(spv::OpBitwiseAnd, bin(comb, bin(comb, sa, sb), sc), sgn_mask);
            return sel(z, zsgn, nm);
        }
        return fminmax(fminmax(a, b, mx), cc, mx);
    }

    // V_MED3_F32 (sim/valu.py med3): any NaN gives min3; else median with -0 < +0.
    // On FTZ devices, when the median of three non-NaN values is +/-0 (or denormal), its sign bit is the bitwise
    // majority of the three inputs' sign bits. When any input is NaN and min3 is +/-0 (or denormal), no non-NaN input
    // is negative normal, so a non-NaN input's sign bit is 1 iff -0/-denorm.
    uint32_t fmed3(uint32_t a, uint32_t b, uint32_t cc) {
        if (fast_math() >= 1) {
            const uint32_t fa = to_f(a), fb = to_f(b), fc = to_f(cc);
            const uint32_t lo = x.glsl(G_NMin, f32, {fa, fb});
            const uint32_t hi = x.glsl(G_NMax, f32, {fa, fb});
            return to_u(x.glsl(G_NMax, f32, {lo, x.glsl(G_NMin, f32, {hi, fc})}));
        }
        if (fast_fp_ftz()) {
            // Pairwise NMax + NMin3: exact median on finite inputs and min3 on every 1/2/3-NaN permutation
            // (all 6 permutations of (NaN, lo, hi)) in 5 FMNMX ops with zero OpIsNan/OpSelect.
            const uint32_t fa = to_f(a), fb = to_f(b), fc = to_f(cc);
            const uint32_t ab = x.glsl(G_NMax, f32, {fa, fb});
            const uint32_t bc = x.glsl(G_NMax, f32, {fb, fc});
            const uint32_t ca = x.glsl(G_NMax, f32, {fc, fa});
            return to_u(x.glsl(G_NMin, f32, {x.glsl(G_NMin, f32, {ab, bc}), ca}));
        }
        if (ftz) {
            const uint32_t fa = to_f(a), fb = to_f(b), fc = to_f(cc);
            const uint32_t lo = x.glsl(G_NMin, f32, {fa, fb});
            const uint32_t hi = x.glsl(G_NMax, f32, {fa, fb});
            const uint32_t m1 = x.glsl(G_NMax, f32, {lo, x.glsl(G_NMin, f32, {hi, fc})});
            const uint32_t m_nan = x.glsl(G_NMin, f32, {lo, fc});
            if (ins.op != Op::FMed3) {
                const uint32_t na = isnan(fa), nb = isnan(fb), nc = isnan(fc);
                const uint32_t anynan = lor(na, lor(nb, nc));
                const uint32_t nm = to_u(m.op(spv::OpSelect, f32, {anynan, m_nan, m1}));
                const uint32_t z = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, nm, c(0x7f800000u)), c(0));
                const uint32_t maj = bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, a, b),
                                         bin(spv::OpBitwiseAnd, bin(spv::OpBitwiseOr, a, b), cc));
                const uint32_t nsgn =
                    bin(spv::OpBitwiseOr, bin(spv::OpBitwiseOr, sel(na, c(0), a), sel(nb, c(0), b)), sel(nc, c(0), cc));
                const uint32_t zsgn = bin(spv::OpBitwiseAnd, sel(anynan, nsgn, maj), c(0x80000000u));
                return sel(z, zsgn, nm);
            }
            auto non_nan_arg = [&](int k) {
                if (ins.fp_proof & (FP_Arg0NoNaN << k))
                    return true;
                uint32_t kv = 0;
                return const_bits(ins.args[k], kv) && (kv & 0x7fffffffu) <= 0x7f800000u;
            };
            const uint32_t na = non_nan_arg(0) ? 0u : isnan(fa);
            const uint32_t nb = non_nan_arg(1) ? 0u : isnan(fb);
            const uint32_t nc = non_nan_arg(2) ? 0u : isnan(fc);
            uint32_t anynan = 0u;
            for (uint32_t ni : {na, nb, nc})
                if (ni)
                    anynan = anynan ? lor(anynan, ni) : ni;
            const uint32_t nm = to_u(anynan ? m.op(spv::OpSelect, f32, {anynan, m_nan, m1}) : m1);
            if ((ins.fp_proof & (FP_NoZeroSignObs | FP_FtzConsumed)) == (FP_NoZeroSignObs | FP_FtzConsumed))
                return nm;
            const uint32_t z = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, nm, c(0x7f800000u)), c(0));
            const uint32_t maj = bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, a, b),
                                     bin(spv::OpBitwiseAnd, bin(spv::OpBitwiseOr, a, b), cc));
            uint32_t zsgn;
            if (!anynan) {
                zsgn = bin(spv::OpBitwiseAnd, maj, c(0x80000000u));
            } else {
                const uint32_t sa = na ? sel(na, c(0), a) : a;
                const uint32_t sb = nb ? sel(nb, c(0), b) : b;
                const uint32_t sc = nc ? sel(nc, c(0), cc) : cc;
                const uint32_t nsgn = bin(spv::OpBitwiseOr, bin(spv::OpBitwiseOr, sa, sb), sc);
                const uint32_t sgn_src = sel(anynan, nsgn, maj);
                zsgn = bin(spv::OpBitwiseAnd, sgn_src, c(0x80000000u));
            }
            return sel(z, zsgn, nm);
        }
        a = flushf(a);
        b = flushf(b);
        cc = flushf(cc);
        const uint32_t lo = fminmax(a, b, false), hi = fminmax(a, b, true);
        const uint32_t r = fminmax(lo, fminmax(hi, cc, false), true);
        const uint32_t anynan = lor(isnan(to_f(a)), lor(isnan(to_f(b)), isnan(to_f(cc))));
        return sel(anynan, fminmax(lo, cc, false), r);
    }

    // DX10 clamp of f32 bits to [+0.0, hi] (hi a positive normal constant): NaN, <=0, and f32 denormals give +0.0.
    // Portable across FTZ and non-FTZ devices: FOrdGreaterThanEqual(v, 2^-126) is true iff v is a positive normal or
    // +Inf.
    uint32_t fclamp_hi(uint32_t v, uint32_t hi_bits) {
        const uint32_t fv = to_f(v);
        if (fast_math() >= 1 || native_pc_fp())
            return to_u(x.glsl(G_NClamp, f32, {fv, m.c_f32(0.0f), x.cf32(hi_bits)}));
        if (fast_fp_ftz())
            return to_u(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {fv, m.c_f32(0.0f)}), x.cf32(hi_bits)}));
        const uint32_t pos = cmp(OpFOrdGreaterThanEqual, fv, m.c_f32(0x1p-126f));
        const uint32_t clamped = to_u(x.glsl(G_NMin, f32, {fv, x.cf32(hi_bits)}));
        return sel(pos, clamped, c(0));
    }

    // Output modifier (VOP3 omod; src/emit/operands.cpp vout): NaN passes; a zero (or denormal) input gives +0.0;
    // non-zero underflow keeps its sign (hw oracle).
    uint32_t omod(uint32_t v, uint32_t om) {
        const uint32_t f = om == 1 ? 0x40000000u : om == 2 ? 0x40800000u : 0x3f000000u;
        if (fast_math() >= 1 || fast_fp_ftz())
            return to_u(fop_arith(spv::OpFMul, to_f(v), x.cf32(f)));
        const uint32_t vn = cmp(spv::OpUGreaterThan, bin(spv::OpBitwiseAnd, v, c(0x7fffffff)), c(0x7f800000));
        const uint32_t zv = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, v, c(0x7f800000)), c(0));
        const uint32_t r = sel(zv, c(0), flushf(to_u(fop_arith(spv::OpFMul, to_f(v), x.cf32(f)))));
        return sel(vn, v, r);
    }
    // Output modifier on a conversion's result (src/lower/u11_float_cmp_cvt.cpp apply_omod): any zero result is +0.
    uint32_t omod_cvt(uint32_t v, uint32_t om) {
        const uint32_t f = om == 1 ? 0x40000000u : om == 2 ? 0x40800000u : 0x3f000000u;
        if (fast_math() >= 1 || fast_fp_ftz())
            return to_u(fop_arith(spv::OpFMul, to_f(v), x.cf32(f)));
        const uint32_t vn = cmp(spv::OpUGreaterThan, bin(spv::OpBitwiseAnd, v, c(0x7fffffff)), c(0x7f800000));
        uint32_t r = flushf(to_u(fop_arith(spv::OpFMul, to_f(v), x.cf32(f))));
        r = sel(cmp(spv::OpIEqual, r, c(0x80000000u)), c(0), r);
        return sel(vn, v, r);
    }

    // Legacy multiply (v_mul_legacy_f32, v_mad_legacy_f32; design section 6 and q65): the zero rule (+0 when either
    // operand is zero or a denormal, even against infinity or NaN) and Rule 1 for NaN.
    //   - `plain_mul` (IF_NonNaNFinite: both FNZ, both non-negative finite without -0, or same-sign square): plain
    //     OpFMul with NoContraction is 100% bit-exact.
    //   - `fnz_fact` (IF_FmulFnz: either FNZ, both finite, or correlated same-source): Fma(a, b, +0.0) with
    //     NoContraction enforces +0 on zero inputs and preserves signed underflow in one op.
    //   - Otherwise: L1_fp_or (OpFOrdEqual(a,0) || OpFOrdEqual(b,0)) on FTZ devices, L2_fp_or_flush_fp portable
    //     (q65: 25% faster on SM120 than NMin(|a|,|b|) == 0 and eliminates FAbs + FMNMX).
    uint32_t fmul_legacy(ValueId va, ValueId vb, bool fnz_fact, bool plain_mul = false) {
        auto strip_bits = [&](ValueId v) {
            for (int d = 0; d < 8 && v && v < ir.insts.size(); d++) {
                const Op o = ir.insts[v].op;
                if (o != Op::Copy && o != Op::Bitcast)
                    break;
                const ValueId s = ir.insts[v].args[0];
                if (!s || (ir.insts[s].ty != Ty::U32 && ir.insts[s].ty != Ty::F32))
                    break;
                v = s;
            }
            return v;
        };
        struct SignAbs {
            ValueId base = 0;
            bool has_abs = false;
            bool has_neg = false;
        };
        auto peel_sa = [&](ValueId v) {
            SignAbs r;
            for (int d = 0; d < 12 && v && v < ir.insts.size(); d++) {
                v = strip_bits(v);
                const IrInst& ii = ir.insts[v];
                uint32_t k = 0;
                ValueId s = 0;
                if (ii.op == Op::IXor) {
                    if (const_bits(ii.args[1], k) && k == 0x80000000u)
                        s = ii.args[0];
                    else if (const_bits(ii.args[0], k) && k == 0x80000000u)
                        s = ii.args[1];
                    if (s) {
                        if (!r.has_abs)
                            r.has_neg = !r.has_neg;
                        v = s;
                        continue;
                    }
                } else if (ii.op == Op::IAnd) {
                    if (const_bits(ii.args[1], k) && k == 0x7fffffffu)
                        s = ii.args[0];
                    else if (const_bits(ii.args[0], k) && k == 0x7fffffffu)
                        s = ii.args[1];
                    if (s) {
                        r.has_abs = true;
                        v = s;
                        continue;
                    }
                } else if (ii.op == Op::IOr) {
                    if (const_bits(ii.args[1], k) && k == 0x80000000u)
                        s = ii.args[0];
                    else if (const_bits(ii.args[0], k) && k == 0x80000000u)
                        s = ii.args[1];
                    if (s) {
                        if (!r.has_abs) {
                            r.has_abs = true;
                            r.has_neg = !r.has_neg;
                        }
                        v = s;
                        continue;
                    }
                }
                break;
            }
            r.base = strip_bits(v);
            return r;
        };
        {
            uint32_t ka = 0, kb = 0;
            if ((const_bits(va, ka) && (ka & 0x7f800000u) == 0) || (const_bits(vb, kb) && (kb & 0x7f800000u) == 0))
                return c(0);
        }
        const SignAbs sa = peel_sa(va), sb = peel_sa(vb);
        if (va == vb || (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs && sa.has_neg == sb.has_neg)) {
            // Squaring an identical-sign operand never produces 0 * inf, 0 * NaN, or -0: plain IEEE multiply is exact.
            const uint32_t fa = flush_f(fval(va));
            return to_u(flush_f(fop_arith(spv::OpFMul, fa, fa)));
        }
        if (plain_mul) {
            const uint32_t fa = flush_f(fval(va)), fb = flush_f(fval(vb));
            return to_u(flush_f(fop_arith(spv::OpFMul, fa, fb)));
        }
        auto is_fnz = [&](ValueId v) {
            uint32_t k;
            if (!const_bits(v, k))
                return false;
            const uint32_t e = (k >> 23) & 0xffu;
            return e != 0 && e != 0xffu;
        };
        if (fnz_fact || (sa.base && sa.base == sb.base) || is_fnz(va) || is_fnz(vb)) {
            const uint32_t fa = flush_f(fval(va)), fb = flush_f(fval(vb));
            if (fast_math() >= 1)
                return to_u(m.op(spv::OpFMul, f32, {fa, fb}));
            if (x.opts.device_fma)
                return to_u(flush_f(fma_dev(fa, fb, m.c_f32(0.0f), true)));
            return to_u(flush_f(x.no_contraction(x.glsl(G_Fma, f32, {fa, fb, m.c_f32(0.0f)}))));
        }
        const uint32_t fa = fval(va), fb = fval(vb);
        const uint32_t check_arg = ins.fp_proof & (FP_LegacyCheckArg0 | FP_LegacyCheckArg1);
        const bool can_check_one = ftz && x.opts.device_fma && fast_math() == 0;
        if (check_arg && can_check_one) {
            // The untested operand either cannot be zero or its zero is safe
            // against a finite operand. The fused +0 also canonicalizes -0
            // from a zero input while preserving signed product underflow.
            const uint32_t zero = m.c_f32(0.0f);
            const uint32_t tested = check_arg == FP_LegacyCheckArg0 ? fa : fb;
            const uint32_t is_zero = cmp(OpFOrdEqual, tested, zero);
            const uint32_t product = fma_dev(fa, fb, zero, true);
            return to_u(m.op(spv::OpSelect, f32, {is_zero, zero, product}));
        }
        auto it_cnt = x.writer_cache.find("fp.gen_legacy_cnt");
        uint32_t gen_cnt = 0;
        if (it_cnt != x.writer_cache.end()) {
            gen_cnt = it_cnt->second;
        } else {
            for (const IrBlock& B : ir.blocks) {
                if (B.dead)
                    continue;
                for (ValueId vid : B.body) {
                    const IrInst& vi = ir.insts[vid];
                    if ((vi.flags & IF_Dead) || (vi.op != Op::FMulLegacy && vi.op != Op::FMadLegacy))
                        continue;
                    if (can_check_one && (vi.fp_proof & (FP_LegacyCheckArg0 | FP_LegacyCheckArg1)))
                        continue;
                    if ((vi.flags & (IF_FmulFnz | IF_NonNaNFinite)) || vi.args[0] == vi.args[1] || is_fnz(vi.args[0]) ||
                        is_fnz(vi.args[1]))
                        continue;
                    const SignAbs psa = peel_sa(vi.args[0]), psb = peel_sa(vi.args[1]);
                    if (psa.base && psa.base == psb.base)
                        continue;
                    gen_cnt++;
                }
            }
            x.writer_cache["fp.gen_legacy_cnt"] = gen_cnt;
        }
        const bool fm_guard = fast_math() >= 1;
        if (gen_cnt >= 8) {
            uint32_t& fn = x.writer_cache["fp.fn.mul_legacy"];
            if (!fn) {
                const uint32_t ret_ty = (fm_guard || ftz) ? f32 : u32;
                fn = x.build_helper(
                    ret_ty, {f32, f32},
                    [&](const uint32_t* p) {
                        const uint32_t a = p[0], b = p[1];
                        if (fm_guard) {
                            // Keep an integer zero/denormal exponent guard for unproved operands even under
                            // fast_math=1/2 so RDNA2 legacy 0 * Inf/NaN = +0.0f and -0.0f * Inf = +0.0f hold under
                            // FPFastMathDefault (NotNaN|NotInf).
                            uint32_t prod = m.op(spv::OpFMul, f32, {a, b});
                            if (x.opts.caps.float_controls2)
                                prod = x.fp_fast_math(prod, 0u);
                            const uint32_t ua = m.op(spv::OpBitcast, u32, {a});
                            const uint32_t ub = m.op(spv::OpBitcast, u32, {b});
                            const uint32_t za = m.op(
                                spv::OpIEqual, b1, {m.op(spv::OpBitwiseAnd, u32, {ua, x.c32(0x7f800000u)}), x.c32(0)});
                            const uint32_t zb = m.op(
                                spv::OpIEqual, b1, {m.op(spv::OpBitwiseAnd, u32, {ub, x.c32(0x7f800000u)}), x.c32(0)});
                            const uint32_t z = m.op(spv::OpLogicalOr, b1, {za, zb});
                            return m.op(spv::OpBitcast, f32,
                                        {m.op(spv::OpSelect, u32, {z, x.c32(0), m.op(spv::OpBitcast, u32, {prod})})});
                        }
                        const uint32_t prod = x.no_contraction(m.op(spv::OpFMul, f32, {a, b}));
                        if (ftz) {
                            const uint32_t zero = m.c_f32(0.0f);
                            const uint32_t za = m.op(OpFOrdEqual, b1, {a, zero});
                            const uint32_t zb = m.op(OpFOrdEqual, b1, {b, zero});
                            const uint32_t z = m.op(spv::OpLogicalOr, b1, {za, zb});
                            return m.op(spv::OpSelect, f32, {z, zero, prod});
                        }
                        const uint32_t min_norm = m.c_f32(0x1p-126f);
                        const uint32_t za = m.op(OpFOrdLessThan, b1, {x.glsl(G_FAbs, f32, {a}), min_norm});
                        const uint32_t zb = m.op(OpFOrdLessThan, b1, {x.glsl(G_FAbs, f32, {b}), min_norm});
                        const uint32_t z = m.op(spv::OpLogicalOr, b1, {za, zb});
                        uint32_t r = m.op(spv::OpBitcast, u32, {prod});
                        const uint32_t den = m.op(OpFOrdLessThan, b1, {x.glsl(G_FAbs, f32, {prod}), min_norm});
                        const uint32_t zsign = m.op(spv::OpBitwiseAnd, u32, {r, x.c32(0x80000000u)});
                        r = m.op(spv::OpSelect, u32, {den, zsign, r});
                        return m.op(spv::OpSelect, u32, {z, x.c32(0), r});
                    },
                    spv::FnCtrlInline);
                std::vector<uint32_t> nm = {fn};
                spv::Module::put_string(nm, "xlat.fp.mul_legacy");
                spv::Module::put(m.debug, spv::OpName, nm.data(), nm.size());
            }
            const uint32_t res = m.op(spv::OpFunctionCall, (fm_guard || ftz) ? f32 : u32, {fn, fa, fb});
            return (fm_guard || ftz) ? to_u(res) : res;
        }
        if (fm_guard) {
            const uint32_t ua = to_u(fa), ub = to_u(fb);
            uint32_t prod = m.op(spv::OpFMul, f32, {fa, fb});
            if (x.opts.caps.float_controls2)
                prod = x.fp_fast_math(prod, 0u);
            const uint32_t za = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, ua, c(0x7f800000u)), c(0));
            const uint32_t zb = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, ub, c(0x7f800000u)), c(0));
            return sel(lor(za, zb), c(0), to_u(prod));
        }
        const uint32_t p = fop(spv::OpFMul, fa, fb);
        if (ftz) {
            const uint32_t zero = m.c_f32(0.0f);
            const uint32_t z = lor(cmp(OpFOrdEqual, fa, zero), cmp(OpFOrdEqual, fb, zero));
            return to_u(m.op(spv::OpSelect, f32, {z, zero, p}));
        }
        const uint32_t min_norm = m.c_f32(0x1p-126f);
        const uint32_t z = lor(cmp(OpFOrdLessThan, fabs_(fa), min_norm), cmp(OpFOrdLessThan, fabs_(fb), min_norm));
        uint32_t r = to_u(p);
        const uint32_t den = cmp(OpFOrdLessThan, fabs_(p), min_norm);
        r = sel(den, bin(spv::OpBitwiseAnd, r, c(0x80000000u)), r);
        return sel(z, c(0), r);
    }

    // True when IR value `v` is already exactly representable in IEEE binary16 (zero, Inf, NaN, normal f16 constant, or
    // widened from f16 via CvtF32F16): PackHalf2x16 already produces the exact RTZ half with no step-down needed.
    bool is_exact_f16_src(ValueId v) const {
        for (int hop = 0; hop < 4 && v && v < x.ir.insts.size(); hop++) {
            const IrInst& d = x.ir.insts[v];
            if (d.op == Op::Copy || d.op == Op::Bitcast) {
                v = d.args[0];
                continue;
            }
            if (d.op == Op::CvtF32F16)
                return true;
            if (d.op == Op::Const32) {
                const uint32_t bits = uint32_t(d.imm);
                if ((bits & 0x7fffffffu) == 0u)
                    return true;
                const uint32_t exp = (bits >> 23) & 0xffu;
                const uint32_t man = bits & 0x7fffffu;
                if (exp == 0xffu)
                    return true; // Inf / NaN never step in pack_f16_rtz
                return exp >= 113u && exp <= 142u && (man & 0x1fffu) == 0u;
            }
            return false;
        }
        return false;
    }

    // Round toward zero from any rounding (q65 P1, design section 6): the device's half-pack is within one unit of the
    // exact value, so a half whose widened value is larger in magnitude than the input steps one unit toward zero.
    // Infinity, NaN and zero never step; an overflow to infinity steps to the largest finite half; f16 denormals are
    // kept; NaN follows Rule 1 (any f16 NaN). A device measured to pack toward zero (RADV) needs no step.
    // Widen each packed half via integer bit ops rather than UnpackHalf2x16(h): NVIDIA's SPIR-V compiler folds
    // UnpackHalf2x16(PackHalf2x16(v)) back to v, turning |back| > |x| into constant false and letting finite inputs
    // >= 65520 overflow to +Inf instead of clamping RTZ to 65504 (0x7bff).
    uint32_t pack_f16_rtz(uint32_t a, uint32_t b, bool exact_a = false, bool exact_b = false) {
        const uint32_t v2 = m.op(spv::OpCompositeConstruct, t_v2f(), {to_f(a), to_f(b)});
        const uint32_t h = x.glsl(G_PackHalf2x16, u32, {v2});
        if (fast_math() >= 1 || x.opts.device_pack_half_rtz || (exact_a && exact_b))
            return h;
        uint32_t r = h;
        for (uint32_t k = 0; k < 2; k++) {
            if (k ? exact_b : exact_a)
                continue;
            const uint32_t raw_h = k ? bin(spv::OpShiftRightLogical, h, c(16)) : h;
            const uint32_t mh = bin(spv::OpBitwiseAnd, raw_h, c(0x7fffu));
            const uint32_t my_norm = bin(spv::OpShiftLeftLogical, bin(spv::OpIAdd, mh, c(0x1c000u)), c(13));
            const uint32_t my_sub = to_u(fop(spv::OpFMul, m.op(spv::OpConvertUToF, f32, {mh}), m.c_f32(0x1p-24f)));
            uint32_t my = sel(cmp(spv::OpULessThan, mh, c(0x0400u)), my_sub, my_norm);
            my = sel(cmp(spv::OpIEqual, mh, c(0x7c00u)), c(0x7f800000u), my);
            const uint32_t ax = bin(spv::OpBitwiseAnd, k ? b : a, c(0x7fffffffu));
            const uint32_t over = land(cmp(spv::OpULessThanEqual, mh, c(0x7c00u)), cmp(spv::OpUGreaterThan, my, ax));
            r = sel(over, bin(spv::OpISub, r, c(k ? 0x10000u : 1u)), r);
        }
        return r;
    }

    // f32 to f16 and back, exact (RNE, NaN payloads kept): the context's shared helpers (spv_emit_core.cpp), the
    // formulas the four float families prove.
    uint32_t f32_to_f16_rne(uint32_t v) { return x.f32_to_f16_rne(v); }

    uint32_t f16_to_f32(uint32_t h) { return x.f16_to_f32(h); }

    // Fused a*b + c rounded to f32 with round-to-odd in the f16 finite range [2^-25, 65536), so a subsequent
    // f32_to_f16_rne conversion has zero double-rounding error on halfway ties (Boldo & Melquiond).
    // Uses Veltkamp-Dekker TwoProd + Knuth TwoSum (pure OpFMul/OpFAdd/OpFSub with NoContraction) so even RADV
    // (whose GLSL Fma rounds twice) produces true single-rounded f16 FMA results.
    uint32_t fma_for_f16(uint32_t fa, uint32_t fb, uint32_t fc, bool ab_f16) {
        const uint32_t fs_fma = x.glsl(G_Fma, f32, {fa, fb, fc});
        const uint32_t fp = fop(spv::OpFMul, fa, fb);
        const uint32_t abs_a = bin(spv::OpBitwiseAnd, to_u(fa), c(0x7fffffff));
        const uint32_t abs_b = bin(spv::OpBitwiseAnd, to_u(fb), c(0x7fffffff));
        const uint32_t abs_p = bin(spv::OpBitwiseAnd, to_u(fp), c(0x7fffffff));
        const uint32_t abs_c = bin(spv::OpBitwiseAnd, to_u(fc), c(0x7fffffff));
        uint32_t fep = to_f(c(0));
        uint32_t safe_ab = m.c_bool(true);
        if (!ab_f16) {
            // Exponent-balance extreme pairs (e.g. 2^120 * 2^-110) before Veltkamp split so 4097*x cannot overflow.
            const uint32_t hi_a =
                land(cmp(spv::OpUGreaterThan, abs_a, c(0x70000000)), cmp(spv::OpULessThan, abs_b, c(0x20000000)));
            const uint32_t hi_b =
                land(cmp(spv::OpUGreaterThan, abs_b, c(0x70000000)), cmp(spv::OpULessThan, abs_a, c(0x20000000)));
            const uint32_t s_down = to_f(c(0x2f800000)); // 2^-32
            const uint32_t s_up = to_f(c(0x4f800000));   // 2^+32
            const uint32_t da = to_f(
                sel(hi_a, to_u(fop(spv::OpFMul, fa, s_down)), sel(hi_b, to_u(fop(spv::OpFMul, fa, s_up)), to_u(fa))));
            const uint32_t db = to_f(
                sel(hi_a, to_u(fop(spv::OpFMul, fb, s_up)), sel(hi_b, to_u(fop(spv::OpFMul, fb, s_down)), to_u(fb))));
            const uint32_t abs_da = bin(spv::OpBitwiseAnd, to_u(da), c(0x7fffffff));
            const uint32_t abs_db = bin(spv::OpBitwiseAnd, to_u(db), c(0x7fffffff));
            safe_ab = land(cmp(spv::OpULessThan, abs_da, c(0x78000000)), cmp(spv::OpULessThan, abs_db, c(0x78000000)));
            const uint32_t k_split = to_f(c(0x45800800)); // 4097.0f = 2^12 + 1
            const uint32_t ta = fop(spv::OpFMul, k_split, da);
            const uint32_t ahi = fop(spv::OpFSub, ta, fop(spv::OpFSub, ta, da));
            const uint32_t alo = fop(spv::OpFSub, da, ahi);
            const uint32_t tb = fop(spv::OpFMul, k_split, db);
            const uint32_t bhi = fop(spv::OpFSub, tb, fop(spv::OpFSub, tb, db));
            const uint32_t blo = fop(spv::OpFSub, db, bhi);
            fep =
                fop(spv::OpFAdd,
                    fop(spv::OpFAdd,
                        fop(spv::OpFAdd, fop(spv::OpFSub, fop(spv::OpFMul, ahi, bhi), fp), fop(spv::OpFMul, ahi, blo)),
                        fop(spv::OpFMul, alo, bhi)),
                    fop(spv::OpFMul, alo, blo));
        }
        // TwoSum(fp, fc) -> (s0, es), then incorporate fep without disturbing signed zero when es + fep == 0.
        const uint32_t s0 = fop(spv::OpFAdd, fp, fc);
        const uint32_t bb0 = fop(spv::OpFSub, s0, fp);
        const uint32_t es =
            fop(spv::OpFAdd, fop(spv::OpFSub, fp, fop(spv::OpFSub, s0, bb0)), fop(spv::OpFSub, fc, bb0));
        const uint32_t emid = ab_f16 ? es : fop(spv::OpFAdd, es, fep);
        const uint32_t emid_nz = cmp(spv::OpINotEqual, bin(spv::OpBitwiseAnd, to_u(emid), c(0x7fffffff)), c(0));
        const uint32_t s1_raw = ab_f16 ? s0 : fop(spv::OpFAdd, s0, emid);
        const uint32_t fs1 = ab_f16 ? s0 : to_f(sel(emid_nz, to_u(s1_raw), to_u(s0)));
        uint32_t ferr = emid;
        if (!ab_f16) {
            const uint32_t bb1 = fop(spv::OpFSub, fs1, s0);
            const uint32_t e1 =
                fop(spv::OpFAdd, fop(spv::OpFSub, s0, fop(spv::OpFSub, fs1, bb1)), fop(spv::OpFSub, emid, bb1));
            ferr = to_f(sel(emid_nz, to_u(e1), c(0)));
        }
        const uint32_t safe_pc = land(
            safe_ab, land(cmp(spv::OpULessThan, abs_p, c(0x78000000)), cmp(spv::OpULessThan, abs_c, c(0x78000000))));
        const uint32_t sb = sel(safe_pc, to_u(fs1), to_u(fs_fma));
        const uint32_t eb = to_u(ferr);
        const uint32_t abs_s = bin(spv::OpBitwiseAnd, sb, c(0x7fffffff));
        const uint32_t abs_e = bin(spv::OpBitwiseAnd, eb, c(0x7fffffff));
        // If a*b underflows f32 to 0 (or an f32 subnormal) with finite normal inputs, the exact product is tiny and
        // nonzero with sign(a) ^ sign(b), which sets signed zero when c == 0 and breaks an exact f16 halfway tie on c.
        const uint32_t a_fin_nz =
            land(cmp(spv::OpUGreaterThanEqual, abs_a, c(0x00800000)), cmp(spv::OpULessThan, abs_a, c(0x7f800000)));
        const uint32_t b_fin_nz =
            land(cmp(spv::OpUGreaterThanEqual, abs_b, c(0x00800000)), cmp(spv::OpULessThan, abs_b, c(0x7f800000)));
        const uint32_t p_uf = land(cmp(spv::OpULessThan, abs_p, c(0x00800000)), land(a_fin_nz, b_fin_nz));
        const uint32_t p_sign = bin(spv::OpBitwiseXor, to_u(fa), to_u(fb));
        const uint32_t err_sign = sel(p_uf, p_sign, eb);
        const uint32_t in_rng =
            land(cmp(spv::OpUGreaterThanEqual, abs_s, c(0x33000000)), cmp(spv::OpULessThan, abs_s, c(0x47800000)));
        const uint32_t even = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, sb, c(1)), c(0));
        const uint32_t nz_err =
            lor(p_uf, land(cmp(spv::OpINotEqual, abs_e, c(0)), cmp(spv::OpULessThan, abs_e, c(0x7f800000))));
        const uint32_t fix = land(land(in_rng, safe_pc), land(even, nz_err));
        const uint32_t same_sign =
            cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, bin(spv::OpBitwiseXor, sb, err_sign), c(0x80000000u)), c(0));
        const uint32_t nudged = sel(same_sign, bin(spv::OpIAdd, sb, c(1)), bin(spv::OpISub, sb, c(1)));
        const uint32_t uf_zero = land(p_uf, cmp(spv::OpULessThan, abs_c, c(0x00800000)));
        // finite * finite + +-Inf == +-Inf (on RADV, unfused GLSL Fma turns overflowed finite*finite + -Inf into NaN).
        const uint32_t ab_fin_c_inf =
            land(land(cmp(spv::OpULessThan, abs_a, c(0x7f800000)), cmp(spv::OpULessThan, abs_b, c(0x7f800000))),
                 cmp(spv::OpIEqual, abs_c, c(0x7f800000)));
        const uint32_t res = sel(uf_zero, bin(spv::OpBitwiseAnd, p_sign, c(0x80000000u)), sel(fix, nudged, sb));
        return sel(ab_fin_c_inf, to_u(fc), res);
    }

    // Input in revolutions (f32 bits, already flushed): reduce to [-0.5, 0.5] via x - roundEven(x) (exact in f32 for
    // all finite x), fold to [-0.25, 0.25] so quarter/half turns hit 0 and +-1 cleanly, then GLSL Sin(2*pi*r).
    uint32_t sincos(uint32_t a, bool is_sin, bool skip_neg_zero = false) {
        const uint32_t fa = to_f(a);
        if (fast_math() >= 1) {
            // RDNA2 v_sin_f32 / v_cos_f32 take revolutions (turns): scale by 2*pi directly into GLSL Sin/Cos.
            const uint32_t rad = fop_arith(spv::OpFMul, fa, m.c_f32(6.2831854820251465f));
            return to_u(x.glsl(is_sin ? G_Sin : G_Cos, f32, {rad}));
        }
        const uint32_t t = fop(spv::OpFSub, fa, x.glsl(G_RoundEven, f32, {fa}));
        uint32_t r;
        if (is_sin) {
            const uint32_t gt = cmp(OpFOrdGreaterThan, t, m.c_f32(0.25f));
            const uint32_t lt = cmp(OpFOrdLessThan, t, m.c_f32(-0.25f));
            const uint32_t r1 = m.op(spv::OpSelect, f32, {lt, fop(spv::OpFSub, m.c_f32(-0.5f), t), t});
            r = m.op(spv::OpSelect, f32, {gt, fop(spv::OpFSub, m.c_f32(0.5f), t), r1});
        } else {
            r = fop(spv::OpFSub, m.c_f32(0.25f), fabs_(t));
        }
        const uint32_t rad = fop(spv::OpFMul, r, m.c_f32(6.2831854820251465f)); // 2*pi (0x40c90fdb)
        // For |r| < 2^-14, (2*pi*r)^2/6 < 2^-25 so sin(rad) == rad to < 0.5 ULP; bypasses fixed-point SFU
        // underflow/truncation (RTX 5080 MUFU.SIN loses precision on tiny inputs including f16 denormals).
        const uint32_t small = cmp(OpFOrdLessThan, fabs_(r), m.c_f32(6.103515625e-5f));
        const uint32_t s = m.op(spv::OpSelect, f32, {small, rad, x.glsl(G_Sin, f32, {rad})});
        if (native_pc_fp())
            return to_u(s);
        uint32_t res = flushf(to_u(s));
        if (is_sin && !skip_neg_zero) // sin(-0.0) = -0.0 (an output modifier then normalises the zero to +0.0)
            res = sel(cmp(spv::OpIEqual, a, c(0x80000000u)), c(0x80000000u), res);
        return res;
    }

    // --- 16-bit operands and results (imm normalised by the lifter: pack_f16_meta / pack_pkf16_meta) ---
    uint32_t half_of(ValueId w, bool hi, bool ab, bool ng) {
        const uint32_t v = bits(w);
        uint32_t h = hi ? bin(spv::OpShiftRightLogical, v, c(16)) : bin(spv::OpBitwiseAnd, v, c(0xffff));
        if (ab)
            h = bin(spv::OpBitwiseAnd, h, c(0x7fff));
        if (ng)
            h = bin(spv::OpBitwiseXor, h, c(0x8000));
        return h;
    }
    uint32_t half_to_f32(ValueId w, bool hi, bool ab, bool ng) {
        if (!x.opts.fast_f16_cvt && !fast_math() && !native_pc_fp())
            return f16_to_f32(half_of(w, hi, ab, ng));
        uint32_t u = x.f16_to_f32_half(bits(w), hi);
        if (ab)
            u = bin(spv::OpBitwiseAnd, u, c(0x7fffffffu));
        if (ng)
            u = bin(spv::OpBitwiseXor, u, c(0x80000000u));
        return u;
    }
    // Fast Rule-1 f16 -> f32 widening for FP arithmetic operands (FFmaMixF32, F16*, PkF16*) and proven-non-NaN
    // CvtF32F16: UnpackHalf2x16 is exact for all finite/subnormal/zero/Inf halfs and maps every f16 NaN to an f32 NaN
    // without the 10-op NaN-payload reconstruction wrapper. Caches UnpackHalf2x16 per word so lo+hi share one op.
    uint32_t half_to_f32_arith_f(ValueId w, bool hi, bool ab, bool ng) {
        uint32_t kv = 0;
        if (const_bits(w, kv)) {
            uint16_t h = uint16_t(hi ? (kv >> 16) : (kv & 0xffffu));
            if (ab)
                h &= 0x7fffu;
            if (ng)
                h ^= 0x8000u;
            const uint32_t fb = fold_detail::f16_to_f32_bits_const(h);
            return is_snan32(fb) ? to_f(c(fb)) : x.cf32(fb);
        }
        const uint32_t uw = bits(w);
        uint32_t& v2 = unpack_f16_[uw];
        if (!v2)
            v2 = x.glsl(G_UnpackHalf2x16, t_v2f(), {uw});
        uint32_t f = m.op(spv::OpCompositeExtract, f32, {v2, hi ? 1u : 0u});
        if (ab)
            f = fabs_(f);
        if (ng)
            f = m.op(spv::OpFNegate, f32, {f});
        return f;
    }
    uint32_t half_to_f32_arith(ValueId w, bool hi, bool ab, bool ng) {
        return to_u(half_to_f32_arith_f(w, hi, ab, ng));
    }
    // Fast Rule-1 f32 -> f16 RNE narrowing for arithmetic/clamped ops (no NaN-payload preservation needed).
    // PackHalf2x16 rounds as the driver likes: RADV's rounds toward zero, so there the conversion is OpFConvert.
    uint32_t f32_to_f16_arith(uint32_t r32) {
        const bool fconvert = fast_math() >= 1 ||
                              ((native_pc_fp() || x.opts.device_pack_half_rtz) && x.opts.device_float16_szinp);
        if (fconvert && x.opts.device_float16) {
            const uint32_t tf16 = f16_ty(), tu16 = x.t_u16_type();
            const uint32_t h = m.op(OpFConvert, tf16, {to_f(r32)});
            return m.op(spv::OpUConvert, u32, {m.op(spv::OpBitcast, tu16, {h})});
        }
        if (x.opts.device_float16 && x.opts.device_float16_szinp && !x.opts.device_pack_half_rtz) {
            const uint32_t v2 = m.op(spv::OpCompositeConstruct, t_v2f(), {to_f(r32), x.cf32(0)});
            return x.glsl(G_PackHalf2x16, u32, {v2});
        }
        return f32_to_f16_rne(r32);
    }
    // Scalar f16 operand k widened to f32 bits (f16 denormals kept, they are f32 normals).
    uint32_t vin_f16(int k) {
        const uint32_t os = f16_opsel(ins.imm), ng = f16_neg(ins.imm), ab = f16_abs(ins.imm);
        return half_to_f32_arith(ins.args[k], (os >> k) & 1, (ab >> k) & 1, (ng >> k) & 1);
    }
    // A 16-bit result (low half of h16) placed in the destination word: SDWA dst_sel/dst_unused, else op_sel[3]
    // with the other half kept from old_dst.
    uint32_t place16(uint32_t h16, ValueId old_dst) {
        const uint32_t ds = f16_sdwa_dst_sel(ins.imm), du = f16_sdwa_dst_unused(ins.imm);
        if (ds) {
            if (ds == 6) // DWORD: low 16 bits = h16, high 16 bits = 0 (hardware oracle)
                return h16;
            const uint32_t off = ds < 4 ? 8 * ds : 16 * (ds - 4), nb = ds < 4 ? 8 : 16;
            const uint32_t mask_lo = nb == 8 ? 0xffu : 0xffffu;
            const uint32_t kept = bin(spv::OpBitwiseAnd, h16, c(mask_lo));
            uint32_t out = off ? bin(spv::OpShiftLeftLogical, kept, c(off)) : kept;
            if (du == 2) { // UNUSED_PRESERVE
                out = bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, bits(old_dst), c(~(mask_lo << off))), out);
            } else if (du == 1 && off + nb < 32) { // UNUSED_SEXT
                const uint32_t sbit = bin(spv::OpBitwiseAnd, bin(spv::OpShiftRightLogical, kept, c(nb - 1)), c(1));
                out = sel(cmp(spv::OpINotEqual, sbit, c(0)), bin(spv::OpBitwiseOr, out, c(~0u << (off + nb))), out);
            }
            return out;
        }
        if (!f16_keep_hi(ins.imm))
            return h16;
        const uint32_t old = bits(old_dst);
        if ((f16_opsel(ins.imm) >> 3) & 1)
            return bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, old, c(0xffff)),
                       bin(spv::OpShiftLeftLogical, h16, c(16)));
        return bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, old, c(0xffff0000u)), h16);
    }
    // A scalar f16 result given as f32 bits: clamp, round to nearest even, place.
    uint32_t out_f16(uint32_t r32, ValueId old_dst) {
        if (f16_clamp(ins.imm))
            r32 = fclamp_hi(r32, 0x3f800000u);
        return place16(f32_to_f16_arith(r32), old_dst);
    }

    // Native SPIR-V %half / %v2half helpers (used when opts.device_float16 is enabled).
    uint32_t f16_ty() {
        const uint32_t ty = x.t_f16_type();
        x.preserve_f16_specials();
        return ty;
    }
    uint32_t t_v2h() { return m.t_vec(f16_ty(), 2); }
    uint32_t cf16(uint16_t bits) { return m.intern(spv::OpConstant, {f16_ty(), uint32_t(bits)}, true); }
    uint32_t cv2h(uint16_t b0, uint16_t b1) {
        return m.intern(spv::OpConstantComposite, {t_v2h(), cf16(b0), cf16(b1)}, true);
    }
    uint32_t u32_to_f16(uint32_t h_u32) {
        return m.op(spv::OpBitcast, f16_ty(), {m.op(spv::OpUConvert, x.t_u16_type(), {h_u32})});
    }
    uint32_t f16_to_u32(uint32_t h_f16) {
        return m.op(spv::OpUConvert, u32, {m.op(spv::OpBitcast, x.t_u16_type(), {h_f16})});
    }
    uint32_t vin_f16_native(int k) {
        const uint32_t os = f16_opsel(ins.imm), ng = f16_neg(ins.imm), ab = f16_abs(ins.imm);
        return u32_to_f16(half_of(ins.args[k], (os >> k) & 1, (ab >> k) & 1, (ng >> k) & 1));
    }
    uint32_t out_f16_native(uint32_t h_f16, ValueId old_dst) {
        if (f16_clamp(ins.imm)) {
            const uint32_t z = cf16(0x0000u), one = cf16(0x3c00u);
            if (fast_math() >= 1 || native_pc_fp()) {
                h_f16 = x.glsl(G_NClamp, f16_ty(), {h_f16, z, one});
            } else {
                const uint32_t gt0 = cmp(OpFOrdGreaterThan, h_f16, z);
                const uint32_t lt1 = cmp(OpFOrdLessThan, h_f16, one);
                const uint32_t hi = m.op(spv::OpSelect, f16_ty(), {lt1, h_f16, one});
                h_f16 = m.op(spv::OpSelect, f16_ty(), {gt0, hi, z});
            }
        }
        return place16(f16_to_u32(h_f16), old_dst);
    }
    uint32_t vin_v2h_native(int k) {
        const uint32_t lo_sel = (pkf16_opsel(ins.imm) >> k) & 1u;
        const uint32_t hi_sel = (pkf16_opsel_hi(ins.imm) >> k) & 1u;
        const uint32_t neg_lo = (pkf16_neg(ins.imm) >> k) & 1u;
        const uint32_t neg_hi = (pkf16_abs_or_neg_hi(ins.imm) >> k) & 1u;
        uint32_t v = m.op(spv::OpBitcast, t_v2h(), {A(k)});
        if (lo_sel != 0u || hi_sel != 1u)
            v = m.op(spv::OpVectorShuffle, t_v2h(), {v, v, lo_sel, hi_sel});
        if (neg_lo || neg_hi) {
            if ((fast_math() >= 1 || native_pc_fp()) && neg_lo && neg_hi) {
                v = m.op(spv::OpFNegate, t_v2h(), {v});
            } else {
                const uint32_t xmask = (neg_lo ? 0x00008000u : 0u) | (neg_hi ? 0x80000000u : 0u);
                v = m.op(spv::OpBitcast, t_v2h(), {bin(spv::OpBitwiseXor, m.op(spv::OpBitcast, u32, {v}), c(xmask))});
            }
        }
        return v;
    }
    uint32_t out_v2h_native(uint32_t r) {
        if (pkf16_clamp(ins.imm)) {
            const uint32_t z = cv2h(0x0000u, 0x0000u), one = cv2h(0x3c00u, 0x3c00u);
            if (fast_math() >= 1 || native_pc_fp()) {
                r = x.glsl(G_NClamp, t_v2h(), {r, z, one});
            } else {
                const uint32_t v2b = m.t_vec(b1, 2);
                const uint32_t gt0 = m.op(OpFOrdGreaterThan, v2b, {r, z});
                const uint32_t lt1 = m.op(OpFOrdLessThan, v2b, {r, one});
                const uint32_t hi = m.op(spv::OpSelect, t_v2h(), {lt1, r, one});
                r = m.op(spv::OpSelect, t_v2h(), {gt0, hi, z});
            }
        }
        return m.op(spv::OpBitcast, u32, {r});
    }

    uint32_t fcmp(uint8_t pred, uint32_t fa, uint32_t fb) {
        const uint16_t k = kFloatCmp[pred & 15];
        if (k <= 1)
            return m.c_bool(k == 1);
        if (k == 2 || k == 3) {
            const uint32_t un = lor(isnan(fa), isnan(fb));
            return k == 3 ? un : lnot(un);
        }
        return cmp(k, fa, fb);
    }

    // The producer of v, looking through bitcasts and copies.
    const IrInst& producer(ValueId v) const {
        while (ir.insts[v].op == Op::Bitcast || ir.insts[v].op == Op::Copy)
            v = ir.insts[v].args[0];
        return ir.insts[v];
    }

    bool emit(ValueId id);
};

bool FloatEmit::emit(ValueId id) {
    flush_here = float_identity();
    if (((ins.fp_proof & FP_NoSubnorm) || (ftz && (ins.fp_proof & FP_FtzConsumed))) &&
        (ins.op == Op::FAdd || ins.op == Op::FSub || ins.op == Op::FMul))
        flush_here = false;
    // Results are produced as 32-bit patterns and cast to the instruction's type here.
    auto put = [&](uint32_t v) { // a result's bits
        x.set_val(id, ins.ty == Ty::F32 ? to_f(v) : v);
        return true;
    };
    auto putf = [&](uint32_t f) { // a float result
        x.set_val(id, ins.ty == Ty::F32 ? f : to_u(f));
        return true;
    };
    const Op op = ins.op;
    switch (op) {
    // --- U3: vector float arithmetic ---
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul: {
        // inputs flushed here: a device that adds first and flushes the result gives -0 for -denormal + +0
        const uint16_t o = op == Op::FAdd ? spv::OpFAdd : op == Op::FMul ? spv::OpFMul : spv::OpFSub;
        return putf(fop_arith(o, FF(0), FF(1), (ins.flags & IF_NonNaNFinite) != 0 || (ins.fp_proof & FP_Finite) != 0));
    }
    case Op::FMulLegacy:
        if (fast_math() == 0) {
            if (x.clamped_legacy_muls.empty())
                x.clamped_legacy_muls = find_clamped_legacy_muls(ir);
            // Saturation maps both NaN and either zero sign to +0. Both products agree on all other inputs.
            if (x.clamped_legacy_muls[id])
                return putf(fop(spv::OpFMul, FF(0), FF(1)));
        }
        return put(
            fmul_legacy(ins.args[0], ins.args[1], (ins.flags & IF_FmulFnz) != 0, (ins.flags & IF_NonNaNFinite) != 0));
    case Op::FFma:
        return putf(fma_dev(FF(0), FF(1), FF(2)));
    case Op::FMad: { // RDNA1: not fused; the product rounded (and flushed), then the sum.
        // Under fast_fp_contraction / fast_math (Compute and non-FragDepth Pixel at level 1; all stages at level 2),
        // emit single fused OpFmaKHR/GLSL Fma.
        if (x.allow_fp_contraction)
            return putf(flush_f(fma_dev(FF(0), FF(1), FF(2))));
        // Never fuse Op::FMad into OpFmaKHR even under fast_fp_ftz: RDNA2 compilers emit unfused v_mad_f32/v_mac_f32
        // for HLSL `precise` / Z-prepass SV_Position invariance while a paired G-buffer shader emits separate
        // v_mul_f32 + v_add_f32 (both decorated NoContraction). Fusing diverges by +-1 ULP on SV_Position.z and
        // causes DepthCompareOp=EQUAL rejection (shredded black triangles).
        const uint32_t pf = flush_f(fop(spv::OpFMul, FF(0), FF(1)));
        if (fast_math() >= 1 || !x.opts.device_contracts_const_mul || (ins.fp_proof & FP_FmadNoEdge))
            return putf(fop(spv::OpFAdd, pf, FF(2)));
        const uint32_t p = to_u(pf);
        // The device's compiler fuses a multiply by a power-of-two constant into an fma in spite of NoContraction
        // (RADV: the product is exact there), which differs only where the rounded product is +-0 (flushed) or +-inf
        // (overflowed): there the sum is taken from the bits. Zero: x, or (x a zero or denormal) a zero signed as
        // both are. Infinity: NaN against the opposite infinity or a NaN, else the product (a NaN passes through).
        const uint32_t xa = flushf(A(2));
        const uint32_t sum = to_u(fop(spv::OpFAdd, to_f(p), to_f(xa)));
        const uint32_t pa = bin(spv::OpBitwiseAnd, p, c(0x7fffffff));
        const uint32_t edge = cmp(spv::OpUGreaterThanEqual, bin(spv::OpISub, pa, c(1)), c(0x7f7fffff));
        const uint32_t x_zero = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, xa, c(0x7f800000)), c(0));
        const uint32_t at_zero = sel(x_zero, bin(spv::OpBitwiseAnd, bin(spv::OpBitwiseAnd, p, xa), c(0x80000000)), xa);
        const uint32_t cancel = lor(isnan(to_f(xa)), cmp(spv::OpIEqual, xa, bin(spv::OpBitwiseXor, p, c(0x80000000))));
        const uint32_t at_inf = sel(cancel, c(0x7fc00000), p);
        const uint32_t at_edge = sel(cmp(spv::OpIEqual, pa, c(0)), at_zero, at_inf);
        return put(sel(edge, at_edge, sum));
    }
    case Op::FMadLegacy: { // RDNA1: legacy multiply (0*x=+0, flushed), then the sum
        if (fast_math() >= 1) {
            uint32_t ka = 0, kb = 0;
            if ((const_bits(ins.args[0], ka) && (ka & 0x7f800000u) == 0) ||
                (const_bits(ins.args[1], kb) && (kb & 0x7f800000u) == 0))
                return putf(fop_arith(spv::OpFAdd, m.c_f32(0.0f), FF(2)));
            auto is_fnz_k = [&](ValueId v) {
                uint32_t k;
                if (!const_bits(v, k))
                    return false;
                const uint32_t e = (k >> 23) & 0xffu;
                return e != 0 && e != 0xffu;
            };
            if ((ins.flags & (IF_FmulFnz | IF_NonNaNFinite)) || ins.args[0] == ins.args[1] || is_fnz_k(ins.args[0]) ||
                is_fnz_k(ins.args[1]))
                return putf(flush_f(fma_dev(FF(0), FF(1), FF(2))));
            const uint32_t p = fmul_legacy(ins.args[0], ins.args[1], false, false);
            return putf(fop_arith(spv::OpFAdd, to_f(p), FF(2)));
        }
        const uint32_t p = fmul_legacy(ins.args[0], ins.args[1], (ins.flags & IF_FmulFnz) != 0,
                                       (ins.flags & IF_NonNaNFinite) != 0 && !x.opts.device_contracts_const_mul);
        return putf(fop_arith(spv::OpFAdd, to_f(p), FF(2)));
    }
    case Op::FMin:
    case Op::FMax:
        if (fast_math() >= 1 || native_pc_fp())
            return putf(x.glsl(op == Op::FMax ? G_NMax : G_NMin, f32, {F(0), F(1)}));
        {
            const bool demand_direct = (ins.fp_proof & FP_NoZeroSignObs) &&
                                       ((ftz && (ins.fp_proof & FP_FtzConsumed)) || (ins.fp_proof & FP_NoSubnorm));
            if ((ins.fp_proof & FP_NoZeroTie) || demand_direct)
                return putf(x.glsl(op == Op::FMax ? G_NMax : G_NMin, f32, {F(0), F(1)}));
            // Same-operand FMax(x, x) / FMin(x, x) (including structurally identical sign/abs expressions):
            // no -0/+0 tie is possible; if proven non-subnormal emit single NMax/NMin, else flush_f32(x, true).
            const fold_detail::F32SignAbs sa = fold_detail::peel_f32_sign_abs(ir, ins.args[0]);
            const fold_detail::F32SignAbs sb = fold_detail::peel_f32_sign_abs(ir, ins.args[1]);
            if (ins.args[0] == ins.args[1] ||
                (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs && sa.has_neg == sb.has_neg)) {
                if (ins.fp_proof & FP_NoSubnorm)
                    return putf(x.glsl(op == Op::FMax ? G_NMax : G_NMin, f32, {F(0), F(0)}));
                return put(x.flush_f32(A(0), true));
            }
            // Bit-exact 2-op lowering for FMax(x, +0.0f) and FMin(x, -0.0f) across all 2^32 f32 patterns
            // (including NaN, -0/+0 tie, and denormal flushing) without the 10-op zero-tie wrapper.
            uint32_t k0 = 0, k1 = 0;
            const bool c0 = const_bits(ins.args[0], k0), c1 = const_bits(ins.args[1], k1);
            const bool no_sub = (ins.fp_proof & FP_NoSubnorm) != 0;
            if (op == Op::FMax && ((c0 && k0 == 0u) || (c1 && k1 == 0u))) {
                const uint32_t fx = (c1 && k1 == 0u) ? F(0) : F(1);
                const uint32_t pos = no_sub ? cmp(OpFOrdGreaterThan, fx, m.c_f32(0.0f))
                                            : cmp(OpFOrdGreaterThanEqual, fx, m.c_f32(0x1p-126f));
                return putf(m.op(spv::OpSelect, f32, {pos, fx, m.c_f32(0.0f)}));
            }
            if (op == Op::FMin && ((c0 && k0 == 0x80000000u) || (c1 && k1 == 0x80000000u))) {
                const uint32_t fx = (c1 && k1 == 0x80000000u) ? F(0) : F(1);
                const uint32_t neg =
                    no_sub ? cmp(OpFOrdLessThan, fx, m.c_f32(0.0f)) : cmp(OpFOrdLessThanEqual, fx, m.c_f32(-0x1p-126f));
                return putf(m.op(spv::OpSelect, f32, {neg, fx, m.c_f32(-0.0f)}));
            }
        }
        if (ftz) {
            // A positive normal constant in FMax (or negative normal in FMin) forces a non-zero normal result, so
            // neither -0/+0 ties nor denormal outputs can arise and NMax/NMin is bit-exact in one instruction.
            uint32_t k0 = 0, k1 = 0;
            const bool c0 = const_bits(ins.args[0], k0), c1 = const_bits(ins.args[1], k1);
            auto is_pos_norm = [](uint32_t k) { return k >= 0x00800000u && k < 0x7f800000u; };
            auto is_neg_norm = [](uint32_t k) { return k >= 0x80800000u && k < 0xff800000u; };
            if ((op == Op::FMax && ((c0 && is_pos_norm(k0)) || (c1 && is_pos_norm(k1)))) ||
                (op == Op::FMin && ((c0 && is_neg_norm(k0)) || (c1 && is_neg_norm(k1)))))
                return putf(x.glsl(op == Op::FMax ? G_NMax : G_NMin, f32, {F(0), F(1)}));
        }
        return put(fminmax(A(0), A(1), op == Op::FMax));
    case Op::FMin3:
    case Op::FMax3:
        if (fast_math() >= 1 || native_pc_fp()) {
            const uint32_t gop = op == Op::FMax3 ? G_NMax : G_NMin;
            return putf(x.glsl(gop, f32, {x.glsl(gop, f32, {F(0), F(1)}), F(2)}));
        }
        if ((ins.fp_proof & FP_NoZeroTie) ||
            (ftz && (ins.fp_proof & (FP_NoZeroSignObs | FP_FtzConsumed)) == (FP_NoZeroSignObs | FP_FtzConsumed))) {
            const uint32_t gop = op == Op::FMax3 ? G_NMax : G_NMin;
            return putf(x.glsl(gop, f32, {x.glsl(gop, f32, {F(0), F(1)}), F(2)}));
        }
        return put(fminmax3(A(0), A(1), A(2), op == Op::FMax3));
    case Op::FMed3: {
        if (fast_math() >= 1 || native_pc_fp()) {
            uint32_t k[3] = {};
            bool fin[3] = {};
            int nfin = 0;
            for (int i = 0; i < 3; i++) {
                if (const_bits(ins.args[i], k[i]) && (k[i] & 0x7f800000u) != 0x7f800000u) {
                    fin[i] = true;
                    nfin++;
                }
            }
            if (nfin == 2) {
                const int dyn = !fin[0] ? 0 : !fin[1] ? 1 : 2;
                uint32_t b0 = k[(dyn + 1) % 3], b1 = k[(dyn + 2) % 3];
                if ((b0 & 0x7f800000u) == 0u)
                    b0 = 0u;
                if ((b1 & 0x7f800000u) == 0u)
                    b1 = 0u;
                if (std::bit_cast<float>(b0) > std::bit_cast<float>(b1))
                    std::swap(b0, b1);
                return putf(x.glsl(G_NClamp, f32, {F(dyn), x.cf32(b0), x.cf32(b1)}));
            }
            const uint32_t fa = F(0), fb = F(1), fc = F(2);
            if (fast_math() >= 1 || (ins.fp_proof & FP_NoNan)) {
                const uint32_t lo = x.glsl(G_NMin, f32, {fa, fb});
                const uint32_t hi = x.glsl(G_NMax, f32, {fa, fb});
                return putf(x.glsl(G_NMax, f32, {lo, x.glsl(G_NMin, f32, {hi, fc})}));
            }
            // RDNA2 V_MED3_F32 returns min3 whenever any operand is NaN. NMin(NMax(a,b), NMax(b,c), NMax(c,a))
            // returns the exact median on finite inputs and min3 on every 1/2/3-NaN permutation in 5 FMNMX ops.
            const uint32_t ab = x.glsl(G_NMax, f32, {fa, fb});
            const uint32_t bc = x.glsl(G_NMax, f32, {fb, fc});
            const uint32_t ca = x.glsl(G_NMax, f32, {fc, fa});
            return putf(x.glsl(G_NMin, f32, {x.glsl(G_NMin, f32, {ab, bc}), ca}));
        }
        if (ins.fp_proof & FP_NoNan) {
            const uint32_t fa = F(0), fb = F(1), fc = F(2);
            const uint32_t lo = x.glsl(G_NMin, f32, {fa, fb});
            const uint32_t hi = x.glsl(G_NMax, f32, {fa, fb});
            const uint32_t med = x.glsl(G_NMax, f32, {lo, x.glsl(G_NMin, f32, {hi, fc})});
            if ((ins.fp_proof & FP_NoZeroTie) ||
                (ftz && (ins.fp_proof & (FP_NoZeroSignObs | FP_FtzConsumed)) == (FP_NoZeroSignObs | FP_FtzConsumed)))
                return putf(med);
            if (ftz) {
                const uint32_t a = A(0), b = A(1), cc = A(2), nm = to_u(med);
                const uint32_t z = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, nm, c(0x7f800000u)), c(0));
                const uint32_t maj = bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, a, b),
                                         bin(spv::OpBitwiseAnd, bin(spv::OpBitwiseOr, a, b), cc));
                return put(sel(z, bin(spv::OpBitwiseAnd, maj, c(0x80000000u)), nm));
            }
        }
        if (fast_fp_ftz()) {
            // Two finite constant bounds lo <= hi: NMin(NMax(x, lo), hi) takes 2 FMNMX ops (vs 4) and maps NaN -> lo.
            uint32_t k[3] = {};
            bool fin[3] = {};
            int nfin = 0;
            for (int i = 0; i < 3; i++) {
                if (const_bits(ins.args[i], k[i]) && (k[i] & 0x7f800000u) != 0x7f800000u) {
                    fin[i] = true;
                    nfin++;
                }
            }
            if (nfin == 2) {
                const int dyn = !fin[0] ? 0 : !fin[1] ? 1 : 2;
                uint32_t b0 = k[(dyn + 1) % 3], b1 = k[(dyn + 2) % 3];
                if ((b0 & 0x7f800000u) == 0u)
                    b0 &= 0x80000000u;
                if ((b1 & 0x7f800000u) == 0u)
                    b1 &= 0x80000000u;
                if (std::bit_cast<float>(b0) > std::bit_cast<float>(b1) || (b0 == 0u && b1 == 0x80000000u))
                    std::swap(b0, b1);
                return putf(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {F(dyn), x.cf32(b0)}), x.cf32(b1)}));
            }
        }
        return put(fmed3(A(0), A(1), A(2)));
    }
    case Op::FClampOrd: { // med3(x, lo, hi), lo <= hi finite: NaN gives lo, the console's zero order (-0 < +0)
        uint32_t lo = 0, hi = 0;
        if (fast_math() >= 1 || native_pc_fp()) {
            if (ir.is_const32(ins.args[1], lo) && ir.is_const32(ins.args[2], hi) && (lo & 0x7f800000u) != 0x7f800000u &&
                (hi & 0x7f800000u) != 0x7f800000u && std::bit_cast<float>(lo) <= std::bit_cast<float>(hi)) {
                if (lo == 0 && hi != 0x3f800000u && (ins.fp_proof & FP_NonNegClean))
                    return putf(x.glsl(G_NMin, f32, {F(0), x.cf32(hi)}));
                return putf(x.glsl(G_NClamp, f32, {F(0), x.cf32(lo), x.cf32(hi)}));
            }
            return putf(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {F(0), F(1)}), F(2)}));
        }
        if (ir.is_const32(ins.args[1], lo) && ir.is_const32(ins.args[2], hi)) {
            const uint32_t ehi = (hi >> 23) & 0xffu;
            // lo +0 and hi a positive normal: the DX10 clamp (NaN, <= 0, -0 and denormals give +0).
            if (lo == 0 && hi < 0x7f800000u && ehi != 0) {
                {
                    if (ins.fp_proof & FP_NonNegClean)
                        return putf(x.glsl(G_NMin, f32, {F(0), x.cf32(hi)}));
                    const bool demand_nmnx = (ins.fp_proof & FP_NoZeroSignObs) &&
                                             ((ins.fp_proof & FP_FtzConsumed) || (ins.fp_proof & FP_NoSubnorm));
                    if (ftz && (((ins.fp_proof & FP_NoSubnorm) && (ins.fp_proof & FP_NoNegZero)) || demand_nmnx))
                        return putf(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {F(0), m.c_f32(0.0f)}), x.cf32(hi)}));
                    if (ins.fp_proof & FP_NoSubnorm) {
                        const uint32_t fv = F(0);
                        const uint32_t pos = cmp(OpFOrdGreaterThan, fv, m.c_f32(0.0f));
                        const uint32_t clamped = x.glsl(G_NMin, f32, {fv, x.cf32(hi)});
                        return putf(m.op(spv::OpSelect, f32, {pos, clamped, m.c_f32(0.0f)}));
                    }
                }
                return put(fclamp_hi(A(0), hi));
            }
            // Neither bound a zero: no zero tie can arise, so NMax/NMin decide every case once x is flushed (a zero
            // result is x's own flushed zero, kept by its sign).
            if ((lo & 0x7fffffffu) && (hi & 0x7fffffffu)) {
                const uint32_t xf =
                    (fast_fp_ftz() || (ins.fp_proof & FP_NoSubnorm)) ? F(0) : to_f(x.flush_f32(A(0), true));
                return put(to_u(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {xf, x.cf32(lo)}), x.cf32(hi)})));
            }
        }
        return put(fminmax(fminmax(A(0), A(1), true), A(2), false));
    }
    case Op::FOutMod: {
        if (fast_math() >= 1 || native_pc_fp()) {
            const uint32_t f = ins.sub == 1 ? 0x40000000u : ins.sub == 2 ? 0x40800000u : 0x3f000000u;
            return putf(fop_arith(spv::OpFMul, F(0), x.cf32(f)));
        }
        if (ftz) {
            const uint32_t f = ins.sub == 1 ? 0x40000000u : ins.sub == 2 ? 0x40800000u : 0x3f000000u;
            if ((ins.fp_proof & FP_DirectOmod) ||
                (ins.fp_proof & (FP_NoNanPayloadObs | FP_NoZeroSignObs)) == (FP_NoNanPayloadObs | FP_NoZeroSignObs))
                return putf(fop_arith(spv::OpFMul, F(0), x.cf32(f)));
            if ((ins.fp_proof & FP_NoNanPayloadObs) && x.opts.device_fma && (ins.sub == 1 || ins.sub == 2))
                return putf(fma_dev(F(0), x.cf32(f), m.c_f32(0.0f), true));
        }
        const Op p = producer(ins.args[0]).op;
        const bool cvt = p == Op::CvtF32F16 || p == Op::CvtF32F64 || p == Op::CvtF32I32 || p == Op::CvtF32U32 ||
                         p == Op::CvtUByteF32;
        return put(cvt ? omod_cvt(A(0), ins.sub) : omod(A(0), ins.sub));
    }
    case Op::FClamp01: // to [0, 1]; NaN gives 0 (DX10_CLAMP)
        if (!x.clamped_legacy_muls.empty() && x.clamped_legacy_muls[ins.args[0]]) {
            // Use the general saturation when the product differs from legacy on exceptional inputs.
            const uint32_t f = F(0), zero = m.c_f32(0.0f), one = m.c_f32(1.0f);
            if (ftz && x.opts.caps.minmax_orders_zero)
                return putf(x.glsl(G_NClamp, f32, {f, zero, one}));
            const uint32_t pos = cmp(OpFOrdGreaterThanEqual, f, m.c_f32(0x1p-126f));
            return putf(m.op(spv::OpSelect, f32, {pos, x.glsl(G_NMin, f32, {f, one}), zero}));
        }
        if (fast_math() >= 1 || native_pc_fp())
            return putf(x.glsl(G_NClamp, f32, {F(0), m.c_f32(0.0f), m.c_f32(1.0f)}));
        {
            if (ins.fp_proof & FP_NonNegClean)
                return putf(x.glsl(G_NMin, f32, {F(0), m.c_f32(1.0f)}));
            const bool demand_nmnx =
                (ins.fp_proof & FP_NoZeroSignObs) && ((ins.fp_proof & FP_FtzConsumed) || (ins.fp_proof & FP_NoSubnorm));
            if (ftz && (((ins.fp_proof & FP_NoSubnorm) && (ins.fp_proof & FP_NoNegZero)) || demand_nmnx))
                return putf(x.glsl(G_NMin, f32, {x.glsl(G_NMax, f32, {F(0), m.c_f32(0.0f)}), m.c_f32(1.0f)}));
            if (ins.fp_proof & FP_NoSubnorm) {
                const uint32_t fv = F(0);
                const uint32_t pos = cmp(OpFOrdGreaterThan, fv, m.c_f32(0.0f));
                const uint32_t clamped = x.glsl(G_NMin, f32, {fv, m.c_f32(1.0f)});
                return putf(m.op(spv::OpSelect, f32, {pos, clamped, m.c_f32(0.0f)}));
            }
        }
        return put(fclamp_hi(A(0), 0x3f800000u));
    case Op::FAbs:
        return putf(fabs_(F(0)));
    case Op::FNeg:
        return putf(m.op(spv::OpFNegate, f32, {F(0)}));
    case Op::FCeil:
        return putf(glsl(G_Ceil, {FF(0)}, (ins.fp_proof & FP_NoSubnorm) != 0));
    case Op::FFloor:
        return putf(glsl(G_Floor, {FF(0)}, (ins.fp_proof & FP_NoSubnorm) != 0));
    case Op::FTrunc:
        return putf(x.glsl(G_Trunc, f32, {FF(0)}));
    case Op::FRndNE:
        return putf(x.glsl(G_RoundEven, f32, {FF(0)}));
    case Op::FFract: {
        if (fast_math() >= 1 || native_pc_fp()) {
            // RDNA2 V_FRACT_F32 strictly returns [0.0, 1.0) (<= 0x3f7fffff): tiny negative inputs like -1e-8f
            // round x - floor(x) up to 1.0f in f32 and must clamp below 1.0f. Under fast_math() or FP_Finite,
            // NMin is 1 FMNMX and preserves +-0; otherwise an ordered >= 1.0f select preserves NaN on +-Inf/NaN.
            const uint32_t fr = x.glsl(G_Fract, f32, {F(0)});
            const uint32_t max_lt1 = x.cf32(0x3f7fffffu);
            if (fast_math() >= 1 || (ins.fp_proof & FP_Finite))
                return putf(x.glsl(G_NMin, f32, {fr, max_lt1}));
            return putf(m.op(spv::OpSelect, f32, {cmp(OpFOrdGreaterThanEqual, fr, m.c_f32(1.0f)), max_lt1, fr}));
        }
        const bool no_sub = (ins.fp_proof & FP_NoSubnorm) != 0;
        const uint32_t a = no_sub ? A(0) : flushf(A(0)), fa = to_f(a);
        const uint32_t r = to_u(fop(spv::OpFSub, fa, glsl(G_Floor, {fa}, no_sub)));
        uint32_t v = x.glsl(G_UMin, u32, {r, c(0x3f7fffff)}); // below 1.0 (r is a non-negative float: bits order)
        if (ins.fp_proof & FP_Finite)
            return put(v);
        const uint32_t ab = bin(spv::OpBitwiseAnd, a, c(0x7fffffff));
        v = sel(cmp(spv::OpIEqual, ab, c(0x7f800000)), c(0xffc00000u), v);
        v = sel(cmp(spv::OpUGreaterThan, ab, c(0x7f800000)), bin(spv::OpBitwiseOr, a, c(0x400000)), v);
        return put(v);
    }
    case Op::FRcp:
    case Op::FRcpIflag:
        if (fast_math() >= 1 || native_pc_fp())
            return putf(fop_arith(OpFDiv, m.c_f32(1.0f), F(0)));
        return putf(flush_f(fop(OpFDiv, m.c_f32(1.0f), FF(0))));
    case Op::FRsq:
        return putf(flush_f(x.glsl(G_InverseSqrt, f32, {FF(0)})));
    case Op::FSqrt:
        return putf(flush_f(x.glsl(G_Sqrt, f32, {FF(0)})));
    case Op::FAdd64: {
        if (fast_math() >= 1) {
            const uint32_t t_f64 = x.t_f64_type();
            const uint32_t fa = m.op(spv::OpBitcast, t_f64, {bits64(ins.args[0])});
            const uint32_t fb = m.op(spv::OpBitcast, t_f64, {bits64(ins.args[1])});
            x.set_val(id, x.no_contraction(m.op(spv::OpFAdd, t_f64, {fa, fb})));
            return true;
        }
        // MODE=0xc0 keeps f64 denormals. RADV and RTX 5080 preserve them natively, while llvmpipe flushes f64
        // denormals (shaderDenormPreserveFloat64=false). When both operands have exp < 60, scale by 2^64 into normal
        // range, add, and unscale (adding 2^-958 for exact RNE denormal rounding; Sterbenz's lemma prevents double
        // rounding). When either operand has exp >= 60, any denormal other operand is < 2^-59 of it and rounds away.
        const uint32_t t_f64 = x.t_f64_type(), u64 = x.t_u64;
        auto c64 = [&](uint64_t v) { return x.c64(v); };
        auto to_f64 = [&](uint32_t u) { return m.op(spv::OpBitcast, t_f64, {u}); };
        auto to_u64 = [&](uint32_t f) { return m.op(spv::OpBitcast, u64, {f}); };
        auto f64op = [&](uint16_t o, uint32_t a, uint32_t b) { return x.no_contraction(m.op(o, t_f64, {a, b})); };
        auto op64 = [&](uint16_t o, uint32_t a, uint32_t b) { return bin(o, a, b, u64); };
        auto sel64 = [&](uint32_t cnd, uint32_t a, uint32_t b) { return m.op(spv::OpSelect, u64, {cnd, a, b}); };
        const uint32_t ua = bits64(ins.args[0]), ub = bits64(ins.args[1]);
        const uint32_t plain = to_u64(f64op(spv::OpFAdd, to_f64(ua), to_f64(ub)));
        const uint32_t exp_mask = c64(0x7ff0000000000000ull);
        const uint32_t sign_mask = c64(0x8000000000000000ull);
        const uint32_t abs_mask = c64(0x7fffffffffffffffull);
        const uint32_t mant_mask = c64(0x000fffffffffffffull);
        const uint32_t exp60 = c64(60ull << 52), exp64 = c64(64ull << 52), exp65 = c64(65ull << 52);
        const uint32_t ea = op64(spv::OpBitwiseAnd, ua, exp_mask);
        const uint32_t eb = op64(spv::OpBitwiseAnd, ub, exp_mask);
        const uint32_t both_small = land(cmp(spv::OpULessThan, ea, exp60), cmp(spv::OpULessThan, eb, exp60));
        auto scale64 = [&](uint32_t v, uint32_t ex) {
            const uint32_t sgn = op64(spv::OpBitwiseAnd, v, sign_mask);
            const uint32_t base = op64(spv::OpBitwiseOr, sgn, exp65);
            const uint32_t p = op64(spv::OpBitwiseOr, base, op64(spv::OpBitwiseAnd, v, mant_mask));
            const uint32_t den_nz = to_u64(f64op(spv::OpFSub, to_f64(p), to_f64(base)));
            const uint32_t is_zero = cmp(spv::OpIEqual, op64(spv::OpBitwiseAnd, v, abs_mask), c64(0));
            const uint32_t den = sel64(is_zero, v, den_nz);
            const uint32_t norm = op64(spv::OpIAdd, v, exp64);
            return sel64(cmp(spv::OpIEqual, ex, c64(0)), den, norm);
        };
        const uint32_t s = to_u64(f64op(spv::OpFAdd, to_f64(scale64(ua, ea)), to_f64(scale64(ub, eb))));
        const uint32_t s_abs = op64(spv::OpBitwiseAnd, s, abs_mask);
        const uint32_t s_sgn = op64(spv::OpBitwiseAnd, s, sign_mask);
        const uint32_t s_zero = cmp(spv::OpIEqual, s_abs, c64(0));
        const uint32_t s_norm = cmp(spv::OpUGreaterThanEqual, op64(spv::OpBitwiseAnd, s, exp_mask), exp65);
        const uint32_t t = to_u64(f64op(spv::OpFAdd, to_f64(s_abs), to_f64(exp65)));
        const uint32_t unscaled_den = op64(spv::OpBitwiseOr, s_sgn, op64(spv::OpISub, t, exp65));
        const uint32_t unscaled_norm = op64(spv::OpISub, s, exp64);
        const uint32_t small_res = sel64(s_zero, s, sel64(s_norm, unscaled_norm, unscaled_den));
        x.set_val(id, to_f64(sel64(both_small, small_res, plain)));
        return true;
    }

    // --- U4: transcendentals and cube operations ---
    case Op::FSin:
    case Op::FCos: {
        const bool no_sub = (ins.fp_proof & FP_NoSubnorm) != 0;
        const bool no_nz = (ins.fp_proof & (FP_NoNegZero | FP_NoZeroSignObs)) != 0;
        if (no_sub)
            flush_here = false;
        return put(sincos(no_sub ? A(0) : flushf(A(0)), op == Op::FSin, no_nz));
    }
    case Op::FExp2:
        return putf(flush_f(x.glsl(G_Exp2, f32, {FF(0)})));
    case Op::FLog2: {
        if (fast_math() >= 1 || (native_pc_fp() && x.opts.device_log2_edges_exact))
            return putf(x.glsl(G_Log2, f32, {F(0)}));
        // GLSL Log2, except that a power of two gives its exponent by construction: the RTX 5080's Log2 misses all
        // 126 normal powers below one (q70), and the contract makes them exact. GLSL Log2 is undefined for x <= 0:
        // guard +-0 -> -inf and negative/NaN -> qNaN explicitly unless proven positive normal / +Inf.
        {
            const bool no_pinf = (ins.fp_proof & FP_NoPosInf) != 0;
            if (ins.fp_proof & FP_PosNorm) {
                const uint32_t a = A(0), fa = to_f(a);
                const uint32_t m0 = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, a, c(0x7fffff)), c(0));
                const uint32_t pow2 =
                    ((ins.fp_proof & FP_Finite) || no_pinf) ? m0 : land(m0, cmp(spv::OpULessThan, a, c(0x7f800000)));
                const uint32_t exponent =
                    to_u(m.op(OpConvertSToF, f32, {bin(spv::OpISub, bin(spv::OpShiftRightLogical, a, c(23)), c(127))}));
                return put(sel(pow2, exponent, flushf(to_u(x.glsl(G_Log2, f32, {fa})))));
            }
            const uint32_t a = flushf(A(0)), fa = to_f(a);
            const uint32_t is_zero = cmp(OpFOrdEqual, fa, m.c_f32(0.0f));
            const uint32_t m0 = cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, a, c(0x7fffff)), c(0));
            const uint32_t pow2 = no_pinf ? m0 : land(m0, cmp(spv::OpULessThan, a, c(0x7f800000)));
            const uint32_t exponent =
                to_u(m.op(OpConvertSToF, f32, {bin(spv::OpISub, bin(spv::OpShiftRightLogical, a, c(23)), c(127))}));
            if (ins.fp_proof & FP_NonNeg) { // proven non-negative non-NaN (may be +-0 or +Inf)
                const uint32_t safe = to_f(sel(is_zero, c(0x3f800000), a));
                const uint32_t res = sel(pow2, exponent, flushf(to_u(x.glsl(G_Log2, f32, {safe}))));
                return put(sel(is_zero, c(0xff800000u), res));
            }
            const uint32_t neg_or_nan = cmp(OpFUnordLessThan, fa, m.c_f32(0.0f));
            const uint32_t bad_in = lor(is_zero, neg_or_nan);
            const uint32_t safe = to_f(sel(bad_in, c(0x3f800000), a));
            uint32_t res = sel(pow2, exponent, flushf(to_u(x.glsl(G_Log2, f32, {safe}))));
            res = sel(is_zero, c(0xff800000u), res);
            return put(sel(neg_or_nan, c(0xffc00000u), res));
        }
        const uint32_t a = flushf(A(0)), fa = to_f(a);
        const uint32_t is_zero = cmp(OpFOrdEqual, fa, m.c_f32(0.0f));
        const uint32_t neg_or_nan = lor(cmp(OpFOrdLessThan, fa, m.c_f32(0.0f)), isnan(fa));
        const uint32_t bad_in = lor(is_zero, neg_or_nan);
        const uint32_t safe = to_f(sel(bad_in, c(0x3f800000), a));
        const uint32_t pow2 = land(cmp(spv::OpIEqual, bin(spv::OpBitwiseAnd, a, c(0x7fffff)), c(0)), // not +inf
                                   cmp(spv::OpULessThan, a, c(0x7f800000)));
        const uint32_t exponent =
            to_u(m.op(OpConvertSToF, f32, {bin(spv::OpISub, bin(spv::OpShiftRightLogical, a, c(23)), c(127))}));
        uint32_t res = sel(pow2, exponent, flushf(to_u(x.glsl(G_Log2, f32, {safe}))));
        res = sel(is_zero, c(0xff800000u), res);
        return put(sel(neg_or_nan, c(0xffc00000u), res));
    }
    case Op::FCubeId:
    case Op::FCubeMa:
    case Op::FCubeSc:
    case Op::FCubeTc: {
        // Axis selected on denormal-flushed magnitudes with ordered compares (sim/valu.py _cube_axes, hw oracle):
        // z if |fz| >= |fx| && |fz| >= |fy|; else y if |fy| >= |fx|; else x. Sign tests use ordered `< 0.0`.
        // cubesc/cubetc return raw (unflushed) coordinate bits; cubema returns 2*major with -0 normalized to +0.
        if (fast_math() >= 1) {
            const uint32_t fx = F(0), fy = F(1), fz = F(2);
            const uint32_t ax = fabs_(fx), ay = fabs_(fy), az = fabs_(fz);
            const uint32_t is_z = land(cmp(OpFOrdGreaterThanEqual, az, ax), cmp(OpFOrdGreaterThanEqual, az, ay));
            const uint32_t is_y = land(lnot(is_z), cmp(OpFOrdGreaterThanEqual, ay, ax));
            const uint32_t zero = m.c_f32(0.0f);
            if (op == Op::FCubeMa) {
                const uint32_t maj = m.op(spv::OpSelect, f32, {is_z, fz, m.op(spv::OpSelect, f32, {is_y, fy, fx})});
                return putf(fop_arith(spv::OpFMul, maj, m.c_f32(2.0f)));
            }
            const uint32_t neg_x = cmp(OpFOrdLessThan, fx, zero);
            const uint32_t neg_y = cmp(OpFOrdLessThan, fy, zero);
            const uint32_t neg_z = cmp(OpFOrdLessThan, fz, zero);
            if (op == Op::FCubeId) {
                const uint32_t id_x = sel(neg_x, c(0x3f800000), c(0x00000000));
                const uint32_t id_y = sel(neg_y, c(0x40400000), c(0x40000000));
                const uint32_t id_z = sel(neg_z, c(0x40a00000), c(0x40800000));
                return put(sel(is_z, id_z, sel(is_y, id_y, id_x)));
            }
            auto fneg_f = [&](uint32_t v) { return m.op(spv::OpFNegate, f32, {v}); };
            if (op == Op::FCubeSc) {
                const uint32_t sx = m.op(spv::OpSelect, f32, {neg_x, fz, fneg_f(fz)});
                const uint32_t sz = m.op(spv::OpSelect, f32, {neg_z, fneg_f(fx), fx});
                return putf(m.op(spv::OpSelect, f32, {is_z, sz, m.op(spv::OpSelect, f32, {is_y, fx, sx})}));
            }
            return putf(
                m.op(spv::OpSelect, f32, {is_y, m.op(spv::OpSelect, f32, {neg_y, fneg_f(fz), fz}), fneg_f(fy)}));
        }
        const uint32_t vx = A(0), vy = A(1), vz = A(2);
        const uint32_t fx = flushf(vx), fy = flushf(vy), fz = flushf(vz);
        const uint32_t ax = to_f(bin(spv::OpBitwiseAnd, fx, c(0x7fffffff)));
        const uint32_t ay = to_f(bin(spv::OpBitwiseAnd, fy, c(0x7fffffff)));
        const uint32_t az = to_f(bin(spv::OpBitwiseAnd, fz, c(0x7fffffff)));
        const uint32_t is_z = land(cmp(OpFOrdGreaterThanEqual, az, ax), cmp(OpFOrdGreaterThanEqual, az, ay));
        const uint32_t is_y = land(lnot(is_z), cmp(OpFOrdGreaterThanEqual, ay, ax));
        const uint32_t zero = m.c_f32(0.0f);
        const uint32_t neg_x = cmp(OpFOrdLessThan, to_f(fx), zero);
        const uint32_t neg_y = cmp(OpFOrdLessThan, to_f(fy), zero);
        const uint32_t neg_z = cmp(OpFOrdLessThan, to_f(fz), zero);
        auto fneg = [&](uint32_t v) { return bin(spv::OpBitwiseXor, v, c(0x80000000u)); };
        if (op == Op::FCubeId) {
            const uint32_t id_x = sel(neg_x, c(0x3f800000), c(0x00000000)); // 1.0 : 0.0
            const uint32_t id_y = sel(neg_y, c(0x40400000), c(0x40000000)); // 3.0 : 2.0
            const uint32_t id_z = sel(neg_z, c(0x40a00000), c(0x40800000)); // 5.0 : 4.0
            return put(sel(is_z, id_z, sel(is_y, id_y, id_x)));
        }
        if (op == Op::FCubeMa) {
            const uint32_t maj = sel(is_z, fz, sel(is_y, fy, fx));
            const uint32_t r = to_u(fop(spv::OpFMul, to_f(maj), m.c_f32(2.0f)));
            return put(sel(cmp(OpFOrdEqual, to_f(r), zero), c(0), r));
        }
        if (op == Op::FCubeSc)
            return put(sel(is_z, sel(neg_z, fneg(vx), vx), sel(is_y, vx, sel(neg_x, vz, fneg(vz)))));
        return put(sel(is_y, sel(neg_y, fneg(vz), vz), fneg(vy)));
    }

    // --- U11: compares, classes, conversions ---
    case Op::FCmp: {
        uint8_t p = ins.sub & 15;
        if (kFloatCmp[p] <= 1)
            return put(m.c_bool(kFloatCmp[p] == 1));
        if (fast_math() >= 1 || native_pc_fp() || (ins.fp_proof & FP_NoSubnorm))
            return put(fcmp(p, F(0), F(1)));
        const uint8_t k0 = kclass(0), k1 = kclass(1);
        if (k0 == K_zero || k1 == K_zero) {
            // Comparing against +-0.0: thresholding at +-2^-126 folds denormal flushing directly into the float
            // compare (exact on both FTZ and non-FTZ devices, avoiding integer bitcasts and flush_f32).
            static constexpr uint8_t kSwap[16] = {0, 4, 2, 6, 1, 5, 3, 7, 8, 12, 10, 14, 9, 13, 11, 15};
            const uint32_t fx = F(k1 == K_zero ? 0 : 1);
            if (k1 != K_zero)
                p = kSwap[p];
            const uint32_t pmin = m.c_f32(0x1p-126f), nmin = m.c_f32(-0x1p-126f);
            switch (p) {
            case 1:
                return put(cmp(OpFOrdLessThanEqual, fx, nmin)); // LT:  flush(x) <  0
            case 2:
                return put(cmp(OpFOrdLessThan, fabs_(fx), pmin)); // EQ:  flush(x) == 0
            case 3:
                return put(cmp(OpFOrdLessThan, fx, pmin)); // LE:  flush(x) <= 0
            case 4:
                return put(cmp(OpFOrdGreaterThanEqual, fx, pmin)); // GT:  flush(x) >  0
            case 5:
                return put(cmp(OpFOrdGreaterThanEqual, fabs_(fx), pmin)); // LG:  flush(x) != 0
            case 6:
                return put(cmp(OpFOrdGreaterThan, fx, nmin)); // GE:  flush(x) >= 0
            case 7:
                return put(lnot(isnan(fx))); // O:   !isnan(x)
            case 8:
                return put(isnan(fx)); // U:   isnan(x)
            case 9:
                return put(cmp(OpFUnordLessThanEqual, fx, nmin)); // NGE: unord || flush(x) <  0
            case 10:
                return put(cmp(OpFUnordLessThan, fabs_(fx), pmin)); // NLG: unord || flush(x) == 0
            case 11:
                return put(cmp(OpFUnordLessThan, fx, pmin)); // NGT: unord || flush(x) <= 0
            case 12:
                return put(cmp(OpFUnordGreaterThanEqual, fx, pmin)); // NLE: unord || flush(x) >  0
            case 13:
                return put(cmp(OpFUnordGreaterThanEqual, fabs_(fx), pmin)); // NEQ: unord || flush(x) != 0
            case 14:
                return put(cmp(OpFUnordGreaterThan, fx, nmin)); // NLT: unord || flush(x) >= 0
            }
        }
        return put(fcmp(p, FF(0), FF(1)));
    }
    case Op::FClass: {
        // Classifies raw f32 bits (denormals are NOT flushed, proven on Radeon):
        // bit 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denorm, 5 -0, 6 +0, 7 +denorm, 8 +normal, 9 +inf.
        const uint32_t a = A(0);
        uint32_t kmask = 0;
        if (const_bits(ins.args[1], kmask)) {
            const uint32_t mk = kmask & 0x3ffu;
            if (mk == 0x000u)
                return put(m.c_bool(false));
            if (mk == 0x3ffu)
                return put(m.c_bool(true));
            auto abs_bits = [&] { return bin(spv::OpBitwiseAnd, a, c(0x7fffffffu)); };
            switch (mk) {
            case 0x003u: // sNaN | qNaN
                return put(cmp(spv::OpUGreaterThan, abs_bits(), c(0x7f800000u)));
            case 0x3fcu: // !NaN
                return put(cmp(spv::OpULessThanEqual, abs_bits(), c(0x7f800000u)));
            case 0x204u: // -Inf | +Inf
                return put(cmp(spv::OpIEqual, abs_bits(), c(0x7f800000u)));
            case 0x1fbu: // !Inf
                return put(cmp(spv::OpINotEqual, abs_bits(), c(0x7f800000u)));
            case 0x207u: // NaN | +-Inf
                return put(cmp(spv::OpUGreaterThanEqual, abs_bits(), c(0x7f800000u)));
            case 0x1f8u: // finite (not NaN, not +-Inf)
                return put(cmp(spv::OpULessThan, abs_bits(), c(0x7f800000u)));
            case 0x200u: // +Inf
                return put(cmp(spv::OpIEqual, a, c(0x7f800000u)));
            case 0x004u: // -Inf
                return put(cmp(spv::OpIEqual, a, c(0xff800000u)));
            case 0x060u: // +-0
                return put(cmp(spv::OpIEqual, abs_bits(), c(0u)));
            case 0x39fu: // !+-0
                return put(cmp(spv::OpINotEqual, abs_bits(), c(0u)));
            case 0x040u: // +0
                return put(cmp(spv::OpIEqual, a, c(0u)));
            case 0x020u: // -0
                return put(cmp(spv::OpIEqual, a, c(0x80000000u)));
            case 0x0f0u: // +-0 | +-denorm
                return put(cmp(spv::OpULessThan, abs_bits(), c(0x00800000u)));
            case 0x30fu: // !(+-0 | +-denorm)
                return put(cmp(spv::OpUGreaterThanEqual, abs_bits(), c(0x00800000u)));
            case 0x090u: // +-denorm
                return put(cmp(spv::OpULessThan, bin(spv::OpISub, abs_bits(), c(1u)), c(0x007fffffu)));
            case 0x108u: // +-normal
                return put(cmp(spv::OpULessThan, bin(spv::OpISub, abs_bits(), c(0x00800000u)), c(0x7f000000u)));
            case 0x3c0u: // +0 | +denorm | +normal | +Inf
                return put(cmp(spv::OpULessThanEqual, a, c(0x7f800000u)));
            case 0x1c0u: // +0 | +denorm | +normal
                return put(cmp(spv::OpULessThan, a, c(0x7f800000u)));
            case 0x03cu: // -Inf | -normal | -denorm | -0
                return put(cmp(spv::OpULessThanEqual, bin(spv::OpISub, a, c(0x80000000u)), c(0x7f800000u)));
            case 0x038u: // -normal | -denorm | -0
                return put(cmp(spv::OpULessThan, bin(spv::OpISub, a, c(0x80000000u)), c(0x7f800000u)));
            default:
                break;
            }
        }
        const uint32_t neg = cmp(spv::OpINotEqual, bin(spv::OpShiftRightLogical, a, c(31)), c(0));
        const uint32_t e = bin(spv::OpBitwiseAnd, bin(spv::OpShiftRightLogical, a, c(23)), c(0xff));
        const uint32_t mant = bin(spv::OpBitwiseAnd, a, c(0x7fffff));
        const uint32_t e_zero = cmp(spv::OpIEqual, e, c(0));
        const uint32_t e_max = cmp(spv::OpIEqual, e, c(0xff));
        const uint32_t m_zero = cmp(spv::OpIEqual, mant, c(0));
        const uint32_t quiet = cmp(spv::OpINotEqual, bin(spv::OpBitwiseAnd, mant, c(0x400000)), c(0));
        const uint32_t k_max = sel(m_zero, sel(neg, c(2), c(9)), sel(quiet, c(1), c(0)));
        const uint32_t k_zero = sel(m_zero, sel(neg, c(5), c(6)), sel(neg, c(4), c(7)));
        const uint32_t k_norm = sel(neg, c(3), c(8));
        const uint32_t k = sel(e_max, k_max, sel(e_zero, k_zero, k_norm));
        return put(cmp(spv::OpINotEqual, bin(spv::OpBitwiseAnd, bin(spv::OpShiftRightLogical, A(1), k), c(1)), c(0)));
    }
    case Op::CvtF32I32:
        return put(to_u(m.op(OpConvertSToF, f32, {A(0)})));
    case Op::CvtF32U32:
        return put(to_u(m.op(spv::OpConvertUToF, f32, {A(0)})));
    case Op::CvtUByteF32: {
        const uint32_t byte = ins.sub == 0
                                  ? ((ins.fp_proof & FP_ByteInput) ? A(0) : bin(spv::OpBitwiseAnd, A(0), c(0xff)))
                                  : m.op(spv::OpBitFieldUExtract, u32, {A(0), c(8u * (ins.sub & 3)), c(8)});
        return put(to_u(m.op(spv::OpConvertUToF, f32, {byte})));
    }
    case Op::CvtU32F32:
    case Op::CvtI32F32: { // toward zero, saturated, NaN 0 (sim/valu.py)
        if (fast_math() >= 1 || x.opts.device_f2i_saturates)
            return put(m.op(op == Op::CvtU32F32 ? OpConvertFToU : OpConvertFToS, u32, {F(0)}));
        {
            const uint32_t p = ins.fp_proof;
            if ((p & (FP_CvtLoOk | FP_CvtHiOk)) == (FP_CvtLoOk | FP_CvtHiOk))
                return put(m.op(op == Op::CvtU32F32 ? OpConvertFToU : OpConvertFToS, u32, {F(0)}));
            const uint32_t a = flushf(A(0)), fa = to_f(a);
            if (op == Op::CvtU32F32) {
                if (p & FP_CvtLoOk) { // proven no_nan && lo >= 0 && no_neg_zero -> drop lo & NaN checks
                    const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f800000));
                    const uint32_t safe = to_f(sel(hi, c(0), a));
                    return put(sel(hi, c(~0u), m.op(OpConvertFToU, u32, {safe})));
                }
                const uint32_t lo = cmp(OpFUnordLessThanEqual, fa, m.c_f32(0.0f)); // also catches NaN -> 0u!
                if (p & FP_CvtHiOk) { // proven hi <= 4294967040 -> drop hi check
                    const uint32_t safe = to_f(sel(lo, c(0), a));
                    return put(sel(lo, c(0), m.op(OpConvertFToU, u32, {safe})));
                }
                const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f800000));
                const uint32_t safe = to_f(sel(lor(lo, hi), c(0), a));
                return put(sel(hi, c(~0u), sel(lo, c(0), m.op(OpConvertFToU, u32, {safe}))));
            }
            if (p & FP_CvtLoOk) { // proven no_nan && lo >= -2^31 -> drop IsNan and lo clamp
                const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f000000));
                const uint32_t safe = to_f(sel(hi, c(0), a));
                return put(sel(hi, c(0x7fffffff), m.op(OpConvertFToS, u32, {safe})));
            }
            const bool skip_nan = (p & FP_NoNan) != 0;
            const uint32_t nan = skip_nan ? 0u : isnan(fa);
            const uint32_t lo = cmp(OpFOrdLessThanEqual, fa, x.cf32(0xcf000000));
            const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f000000));
            const uint32_t safe = to_f(sel(lor(lo, hi), c(0), a));
            const uint32_t r = sel(hi, c(0x7fffffff), sel(lo, c(0x80000000u), m.op(OpConvertFToS, u32, {safe})));
            return put(skip_nan ? r : sel(nan, c(0), r));
        }
        const uint32_t a = flushf(A(0)), fa = to_f(a);
        const uint32_t nan = isnan(fa);
        uint32_t r;
        if (op == Op::CvtU32F32) {
            const uint32_t lo = cmp(OpFOrdLessThanEqual, fa, m.c_f32(0.0f));
            const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f800000));
            const uint32_t safe = to_f(sel(lor(lo, hi), c(0), a));
            r = sel(hi, c(~0u), sel(lo, c(0), m.op(OpConvertFToU, u32, {safe})));
        } else {
            const uint32_t lo = cmp(OpFOrdLessThanEqual, fa, x.cf32(0xcf000000));
            const uint32_t hi = cmp(OpFOrdGreaterThanEqual, fa, x.cf32(0x4f000000));
            const uint32_t safe = to_f(sel(lor(lo, hi), c(0), a));
            r = sel(hi, c(0x7fffffff), sel(lo, c(0x80000000u), m.op(OpConvertFToS, u32, {safe})));
        }
        return put(sel(nan, c(0), r));
    }
    case Op::CvtF32F16: {
        // f16 sign bit is bit 15, so abs and neg apply on bit 15 rather than bit 31.
        const uint32_t os = f16_opsel(ins.imm), ng = f16_neg(ins.imm), ab = f16_abs(ins.imm);
        if (fast_math() >= 1 || native_pc_fp() || (ins.fp_proof & (FP_NoNan | FP_NoNanPayloadObs)))
            return putf(half_to_f32_arith_f(ins.args[0], os & 1, ab & 1, ng & 1));
        return put(half_to_f32(ins.args[0], os & 1, ab & 1, ng & 1));
    }
    case Op::CvtF16F32:
    case Op::CvtF16F32NoNaN: // a 16-bit result keeps the destination's high half (confirmed on Radeon)
        if (fast_math() >= 1 || (native_pc_fp() && x.opts.device_float16 && x.opts.device_float16_szinp))
            return put(place16(f32_to_f16_arith(A(0)), ins.args[1]));
        if (op == Op::CvtF16F32NoNaN && x.opts.device_float16) {
            const uint32_t tf16 = x.t_f16_type(), tu16 = x.t_u16_type();
            const uint32_t h = m.op(OpFConvert, tf16, {F(0)});
            return put(place16(m.op(spv::OpUConvert, u32, {m.op(spv::OpBitcast, tu16, {h})}), ins.args[1]));
        }
        if (op == Op::CvtF16F32 && x.opts.device_float16 && x.opts.device_float16_szinp &&
            (ins.fp_proof & FP_NoNanPayloadObs))
            return put(place16(f32_to_f16_arith(A(0)), ins.args[1]));
        return put(place16(f32_to_f16_rne(A(0)), ins.args[1]));
    case Op::CvtF32F64: {
        if (fast_math() >= 1 && x.t_f64_ != 0) {
            const uint32_t f64 = m.op(spv::OpBitcast, x.t_f64_, {bits64(ins.args[0])});
            return putf(m.op(OpFConvert, f32, {f64}));
        }
        // Exact IEEE f64 -> f32 (RNE) in 64-bit integer arithmetic (needs no shaderFloat64 capability).
        // Matches Radeon hardware: rounds the 24-bit normal significand first, then flushes e32 == 0 to signed zero;
        // NaN preserves sign and top 23 payload bits with quiet bit set.
        const uint32_t u64 = x.t_u64;
        const uint32_t v = bits64(ins.args[0]);
        const uint32_t hi = m.op(spv::OpUConvert, u32, {bin(spv::OpShiftRightLogical, v, c(32), u64)});
        const uint32_t sign = bin(spv::OpBitwiseAnd, hi, c(0x80000000u));
        const uint32_t e64 = bin(spv::OpBitwiseAnd, bin(spv::OpShiftRightLogical, hi, c(20)), c(0x7ff));
        const uint32_t m64 = bin(spv::OpBitwiseAnd, v, x.c64(0x000fffffffffffffull), u64);
        const uint32_t q = m.op(spv::OpUConvert, u32, {bin(spv::OpShiftRightLogical, m64, c(29), u64)});
        const uint32_t rem = m.op(spv::OpUConvert, u32, {bin(spv::OpBitwiseAnd, m64, x.c64(0x1fffffffull), u64)});
        const uint32_t up = lor(cmp(spv::OpUGreaterThan, rem, c(0x10000000u)),
                                land(cmp(spv::OpIEqual, rem, c(0x10000000u)),
                                     cmp(spv::OpINotEqual, bin(spv::OpBitwiseAnd, q, c(1)), c(0))));
        const uint32_t base =
            bin(spv::OpBitwiseOr, bin(spv::OpShiftLeftLogical, bin(spv::OpISub, e64, c(896)), c(23)), q);
        const uint32_t norm = bin(spv::OpIAdd, base, sel(up, c(1), c(0)));
        const uint32_t under = lor(cmp(spv::OpULessThan, e64, c(896)), cmp(spv::OpULessThan, norm, c(0x00800000u)));
        const uint32_t over = cmp(spv::OpUGreaterThanEqual, e64, c(1151));
        const uint32_t is_spec = cmp(spv::OpIEqual, e64, c(2047));
        const uint32_t m_nz = cmp(spv::OpINotEqual, m64, x.c64(0));
        const uint32_t spec = sel(m_nz, bin(spv::OpBitwiseOr, c(0x7fc00000u), q), c(0x7f800000u));
        uint32_t r = sel(under, c(0), norm);
        r = sel(over, c(0x7f800000u), r);
        r = sel(is_spec, spec, r);
        return put(bin(spv::OpBitwiseOr, sign, r));
    }
    case Op::CvtPkRtzF16F32:
        return put(pack_f16_rtz(A(0), A(1), is_exact_f16_src(ins.args[0]), is_exact_f16_src(ins.args[1])));
    case Op::CvtPkU8F32: {
        // RNE to [0, 255] with NaN -> 0 (fclamp_hi flushes denormals and maps NaN/<=0 to +0).
        const uint32_t clamped = fclamp_hi(A(0), 0x437f0000u);
        const uint32_t u8 = m.op(OpConvertFToU, u32, {x.glsl(G_RoundEven, f32, {to_f(clamped)})});
        const uint32_t sh = bin(spv::OpShiftLeftLogical, bin(spv::OpBitwiseAnd, A(1), c(3)), c(3));
        const uint32_t mask = bin(spv::OpShiftLeftLogical, c(0xff), sh);
        const uint32_t keep = bin(spv::OpBitwiseAnd, A(2), m.op(spv::OpNot, u32, {mask}));
        return put(bin(spv::OpBitwiseOr, keep, bin(spv::OpShiftLeftLogical, u8, sh)));
    }

    // --- U5: half precision ---
    case Op::F16Cmp: {
        const uint8_t p = ins.sub & 15;
        if (kFloatCmp[p] <= 1)
            return put(m.c_bool(kFloatCmp[p] == 1));
        if (native_f16_arith())
            return put(fcmp(p, vin_f16_native(0), vin_f16_native(1)));
        return put(fcmp(p, to_f(vin_f16(0)), to_f(vin_f16(1))));
    }
    case Op::FFmaMixF32:
    case Op::FFmaMixLoF16:
    case Op::FFmaMixHiF16: {
        const uint32_t os = pkf16_opsel(ins.imm), osh = pkf16_opsel_hi(ins.imm), ng = pkf16_neg(ins.imm),
                       ab = pkf16_abs_or_neg_hi(ins.imm);
        uint32_t a[3];
        for (int k = 0; k < 3; k++) {
            const bool is_ab = ((ab >> k) & 1) != 0, is_ng = ((ng >> k) & 1) != 0;
            if ((osh >> k) & 1) {
                a[k] = half_to_f32_arith_f(ins.args[k], (os >> k) & 1, is_ab, is_ng);
            } else {
                uint32_t kv = 0;
                if (const_bits(ins.args[k], kv)) {
                    if (is_ab)
                        kv &= 0x7fffffffu;
                    if (is_ng)
                        kv ^= 0x80000000u;
                    if ((kv & 0x7f800000u) == 0u)
                        kv &= 0x80000000u;
                    a[k] = is_snan32(kv) ? to_f(c(kv)) : x.cf32(kv);
                } else {
                    uint32_t f = F(k);
                    if (is_ab)
                        f = fabs_(f);
                    if (is_ng)
                        f = m.op(spv::OpFNegate, f32, {f});
                    a[k] = flush_f(f);
                }
            }
        }
        if (op == Op::FFmaMixF32) // the clamp is the lifter's FClamp01
            return putf(flush_f(fma_dev(a[0], a[1], a[2])));
        uint32_t r = (fast_math() >= 1 || (native_pc_fp() && x.opts.device_fma))
                         ? to_u(fma_dev(a[0], a[1], a[2]))
                         : fma_for_f16(a[0], a[1], a[2], (osh & 3) == 3);
        if (pkf16_clamp(ins.imm))
            r = fclamp_hi(r, 0x3f800000u);
        const uint32_t h16 = f32_to_f16_arith(r);
        const uint32_t old = A(3);
        return put(op == Op::FFmaMixHiF16 ? bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, old, c(0xffff)),
                                                bin(spv::OpShiftLeftLogical, h16, c(16)))
                                          : bin(spv::OpBitwiseOr, bin(spv::OpBitwiseAnd, old, c(0xffff0000u)), h16));
    }
    case Op::PackF16: {
        const uint32_t os = f16_opsel(ins.imm), ab = f16_abs(ins.imm), ng = f16_neg(ins.imm);
        const uint32_t lo = half_of(ins.args[0], os & 1, ab & 1, ng & 1);
        const uint32_t hi = half_of(ins.args[1], (os >> 1) & 1, (ab >> 1) & 1, (ng >> 1) & 1);
        return put(bin(spv::OpBitwiseOr, lo, bin(spv::OpShiftLeftLogical, hi, c(16))));
    }
    case Op::F16Add:
    case Op::F16Sub:
    case Op::F16Mul: {
        const uint16_t o = op == Op::F16Add ? spv::OpFAdd : op == Op::F16Mul ? spv::OpFMul : spv::OpFSub;
        if (native_f16_arith()) {
            const uint32_t raw = m.op(o, f16_ty(), {vin_f16_native(0), vin_f16_native(1)});
            const uint32_t r = x.allow_fp_contraction ? x.contractible(raw) : x.no_contraction(raw);
            return put(out_f16_native(r, ins.args[2]));
        }
        return put(out_f16(to_u(fop_arith(o, to_f(vin_f16(0)), to_f(vin_f16(1)))), ins.args[2]));
    }
    case Op::F16Fma:
        if (native_f16_arith() && x.opts.device_fma) {
            m.capability(spv::CapFMAKHR);
            m.extension("SPV_KHR_fma");
            x.require_extension(ext_shader_fma);
            const uint32_t r = m.op(spv::OpFmaKHR, f16_ty(), {vin_f16_native(0), vin_f16_native(1), vin_f16_native(2)});
            return put(out_f16_native(r, ins.args[3]));
        }
        if (fast_math() >= 1 || (native_pc_fp() && x.opts.device_fma))
            return put(out_f16(to_u(fma_dev(to_f(vin_f16(0)), to_f(vin_f16(1)), to_f(vin_f16(2)))), ins.args[3]));
        return put(out_f16(fma_for_f16(to_f(vin_f16(0)), to_f(vin_f16(1)), to_f(vin_f16(2)), true), ins.args[3]));
    case Op::F16Min:
    case Op::F16Max:
        if ((fast_math() >= 1 || native_pc_fp()) && native_f16_arith()) {
            const uint32_t r =
                x.glsl(op == Op::F16Max ? G_NMax : G_NMin, f16_ty(), {vin_f16_native(0), vin_f16_native(1)});
            return put(out_f16_native(r, ins.args[2]));
        }
        return put(out_f16(fminmax(vin_f16(0), vin_f16(1), op == Op::F16Max), ins.args[2]));
    case Op::F16Min3:
    case Op::F16Max3:
        if ((fast_math() >= 1 || native_pc_fp()) && native_f16_arith()) {
            const uint32_t gop = op == Op::F16Max3 ? G_NMax : G_NMin;
            const uint32_t r = x.glsl(
                gop, f16_ty(), {x.glsl(gop, f16_ty(), {vin_f16_native(0), vin_f16_native(1)}), vin_f16_native(2)});
            return put(out_f16_native(r, ins.args[3]));
        }
        return put(out_f16(fminmax3(vin_f16(0), vin_f16(1), vin_f16(2), op == Op::F16Max3), ins.args[3]));
    case Op::F16Med3: {
        if ((fast_math() >= 1 || native_pc_fp()) && native_f16_arith()) {
            const uint32_t os = f16_opsel(ins.imm), ng = f16_neg(ins.imm), ab = f16_abs(ins.imm);
            uint16_t hk[3] = {};
            bool fin[3] = {};
            int nfin = 0;
            for (int i = 0; i < 3; i++) {
                uint32_t kv = 0;
                if (const_bits(ins.args[i], kv)) {
                    uint16_t h = uint16_t(((os >> i) & 1u) ? (kv >> 16) : (kv & 0xffffu));
                    if ((ab >> i) & 1u)
                        h &= 0x7fffu;
                    if ((ng >> i) & 1u)
                        h ^= 0x8000u;
                    if ((h & 0x7c00u) != 0x7c00u) {
                        hk[i] = h;
                        fin[i] = true;
                        nfin++;
                    }
                }
            }
            if (nfin == 2) {
                const int dyn = !fin[0] ? 0 : !fin[1] ? 1 : 2;
                uint16_t h0 = hk[(dyn + 1) % 3], h1 = hk[(dyn + 2) % 3];
                const float f0 = std::bit_cast<float>(fold_detail::f16_to_f32_bits_const(h0));
                const float f1 = std::bit_cast<float>(fold_detail::f16_to_f32_bits_const(h1));
                if (f0 > f1 || (h0 == 0x0000u && h1 == 0x8000u))
                    std::swap(h0, h1);
                const uint32_t r = x.glsl(G_NClamp, f16_ty(), {vin_f16_native(dyn), cf16(h0), cf16(h1)});
                return put(out_f16_native(r, ins.args[3]));
            }
            const uint32_t a = vin_f16_native(0), b = vin_f16_native(1), cc = vin_f16_native(2);
            uint32_t r = 0;
            if (fast_math() >= 1 || (ins.fp_proof & FP_NoNan)) {
                const uint32_t lo = x.glsl(G_NMin, f16_ty(), {a, b});
                const uint32_t hi = x.glsl(G_NMax, f16_ty(), {a, b});
                r = x.glsl(G_NMax, f16_ty(), {lo, x.glsl(G_NMin, f16_ty(), {hi, cc})});
            } else {
                const uint32_t nab = x.glsl(G_NMax, f16_ty(), {a, b});
                const uint32_t nbc = x.glsl(G_NMax, f16_ty(), {b, cc});
                const uint32_t nca = x.glsl(G_NMax, f16_ty(), {cc, a});
                r = x.glsl(G_NMin, f16_ty(), {x.glsl(G_NMin, f16_ty(), {nab, nbc}), nca});
            }
            return put(out_f16_native(r, ins.args[3]));
        }
        return put(out_f16(fmed3(vin_f16(0), vin_f16(1), vin_f16(2)), ins.args[3]));
    }
    case Op::F16Trunc:
        return put(out_f16(to_u(x.glsl(G_Trunc, f32, {to_f(vin_f16(0))})), ins.args[1]));
    case Op::F16Rcp: {
        const uint32_t d = (fast_math() >= 1 || native_pc_fp()) ? fop_arith(OpFDiv, m.c_f32(1.0f), to_f(vin_f16(0)))
                                                                : fop(OpFDiv, m.c_f32(1.0f), to_f(vin_f16(0)));
        return put(out_f16(to_u(d), ins.args[1]));
    }
    case Op::F16Rsq:
        return put(out_f16(to_u(x.glsl(G_InverseSqrt, f32, {to_f(vin_f16(0))})), ins.args[1]));
    case Op::F16Sqrt:
        return put(out_f16(to_u(x.glsl(G_Sqrt, f32, {to_f(vin_f16(0))})), ins.args[1]));
    case Op::F16Exp2: // widened to f32, computed there, narrowed RNE
        return put(out_f16(flushf(to_u(x.glsl(G_Exp2, f32, {to_f(vin_f16(0))}))), ins.args[1]));
    case Op::F16Sin:
    case Op::F16Cos:
        return put(out_f16(sincos(vin_f16(0), op == Op::F16Sin), ins.args[1]));
    case Op::PkF16Add:
    case Op::PkF16Mul:
    case Op::PkF16Fma:
    case Op::PkF16Min:
    case Op::PkF16Max: {
        const bool f16_arith = native_f16_arith();
        if (f16_arith && (op == Op::PkF16Add || op == Op::PkF16Mul)) {
            const uint16_t o = op == Op::PkF16Add ? spv::OpFAdd : spv::OpFMul;
            const uint32_t raw = m.op(o, t_v2h(), {vin_v2h_native(0), vin_v2h_native(1)});
            const uint32_t r = x.allow_fp_contraction ? x.contractible(raw) : x.no_contraction(raw);
            return put(out_v2h_native(r));
        }
        if (f16_arith && x.opts.device_fma && op == Op::PkF16Fma) {
            m.capability(spv::CapFMAKHR);
            m.extension("SPV_KHR_fma");
            x.require_extension(ext_shader_fma);
            const uint32_t r = m.op(spv::OpFmaKHR, t_v2h(), {vin_v2h_native(0), vin_v2h_native(1), vin_v2h_native(2)});
            return put(out_v2h_native(r));
        }
        if ((fast_math() >= 1 || native_pc_fp()) && f16_arith && (op == Op::PkF16Min || op == Op::PkF16Max)) {
            const uint32_t r =
                x.glsl(op == Op::PkF16Max ? G_NMax : G_NMin, t_v2h(), {vin_v2h_native(0), vin_v2h_native(1)});
            return put(out_v2h_native(r));
        }
        const int nsrc = op == Op::PkF16Fma ? 3 : 2;
        uint32_t res[2];
        for (int lane = 0; lane < 2; lane++) {
            const uint32_t os = lane ? pkf16_opsel_hi(ins.imm) : pkf16_opsel(ins.imm);
            const uint32_t ng = lane ? pkf16_abs_or_neg_hi(ins.imm) : pkf16_neg(ins.imm);
            uint32_t a[3];
            for (int k = 0; k < nsrc; k++)
                a[k] = half_to_f32_arith(ins.args[k], (os >> k) & 1, false, (ng >> k) & 1);
            uint32_t r;
            if (op == Op::PkF16Add)
                r = to_u(fop_arith(spv::OpFAdd, to_f(a[0]), to_f(a[1])));
            else if (op == Op::PkF16Mul)
                r = to_u(fop_arith(spv::OpFMul, to_f(a[0]), to_f(a[1])));
            else if (op == Op::PkF16Fma)
                r = (fast_math() >= 1 || (native_pc_fp() && x.opts.device_fma))
                        ? to_u(fma_dev(to_f(a[0]), to_f(a[1]), to_f(a[2])))
                        : fma_for_f16(to_f(a[0]), to_f(a[1]), to_f(a[2]), true);
            else
                r = fminmax(a[0], a[1], op == Op::PkF16Max);
            if (pkf16_clamp(ins.imm))
                r = fclamp_hi(r, 0x3f800000u);
            res[lane] = f32_to_f16_arith(r);
        }
        return put(bin(spv::OpBitwiseOr, res[0], bin(spv::OpShiftLeftLogical, res[1], c(16))));
    }
    default:
        return x.unimplemented(ins);
    }
}

} // namespace

bool emit_float_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    FloatEmit e(ctx, ins);
    return e.emit(id);
}

} // namespace xlat::ir
