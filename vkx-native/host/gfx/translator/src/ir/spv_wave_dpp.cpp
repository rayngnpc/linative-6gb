// DPP/permlane/swizzle subgroup reduction recognition and lowering for spv_wave.
#include "spv_wave_internal.h"
#include "wave_dpp_match.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <unordered_set>

namespace xlat::ir::wave_detail {

int wave_dpp16_src(uint32_t ctrl, uint32_t l) {
    const int c = int(l & 15u), base = int(l & ~15u);
    int s;
    if (ctrl <= 0xffu)
        s = (c & ~3) | int((ctrl >> (2 * (c & 3))) & 3u);
    else if (ctrl >= 0x101u && ctrl <= 0x10fu)
        s = c + int(ctrl & 15u) < 16 ? c + int(ctrl & 15u) : -1;
    else if (ctrl >= 0x111u && ctrl <= 0x11fu)
        s = c - int(ctrl & 15u) >= 0 ? c - int(ctrl & 15u) : -1;
    else if (ctrl >= 0x121u && ctrl <= 0x12fu)
        s = (c - int(ctrl & 15u)) & 15;
    else if (ctrl == 0x140u)
        s = 15 - c;
    else if (ctrl == 0x141u)
        s = (c & 8) | (7 - (c & 7));
    else if (ctrl >= 0x150u && ctrl <= 0x15fu)
        s = int(ctrl & 15u);
    else if (ctrl >= 0x160u && ctrl <= 0x16fu)
        s = c ^ int(ctrl & 15u);
    else
        return -2;
    return s < 0 ? -1 : base + s;
}

uint32_t wave_dpp8_src(uint64_t imm, uint32_t l) {
    return (l & ~7u) | dpp8_sel(imm, int(l & 7u));
}

uint32_t wave_permlane_src(uint32_t sub, uint32_t slo, uint32_t shi, uint32_t l) {
    const uint32_t p = l & 15u, sel = p < 8u ? slo : shi;
    const uint32_t row_bit = (sub == 0) ? ((l & 16u) ^ 16u) : (l & 16u);
    return (l & ~31u) | row_bit | ((sel >> (4u * (p & 7u))) & 15u);
}

uint32_t wave_swizzle_src(uint32_t off, uint32_t l) {
    if (off & 0x8000u)
        return (l & ~3u) | ((off >> (2u * (l & 3u))) & 3u);
    const uint32_t c = l & 31u;
    return (l & ~31u) | ((((c & (off & 31u)) | ((off >> 5u) & 31u)) ^ ((off >> 10u) & 31u)) & 31u);
}

bool is_exact_dpp_reduce_op(const IrInst& ins, bool& is_float, bool& is_idempotent, bool& is_non_assoc) {
    if (ins.sub != 0)
        return false;
    if (ins.op == Op::F16Add) {
        if (ins.ty != Ty::U32 || ins.fp_mode != 0 || f16_opsel(ins.imm) || f16_neg(ins.imm) || f16_abs(ins.imm) ||
            f16_clamp(ins.imm) || f16_is_sdwa(ins.imm) || !f16_keep_hi(ins.imm))
            return false;
        is_float = false;
        is_idempotent = false;
        is_non_assoc = true;
        return true;
    }
    if (ins.imm != 0)
        return false;
    switch (ins.op) {
    case Op::IOr:
    case Op::IAnd:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
        is_float = false;
        is_idempotent = true;
        is_non_assoc = false;
        return ins.ty == Ty::U32;
    case Op::IXor:
    case Op::IAdd:
        is_float = false;
        is_idempotent = false;
        is_non_assoc = false;
        return ins.ty == Ty::U32;
    case Op::FMin:
    case Op::FMax:
        is_float = true;
        is_idempotent = true;
        is_non_assoc = false;
        return ins.ty == Ty::F32;
    case Op::FAdd:
        if (ins.fp_mode != 0)
            return false;
        is_float = true;
        is_idempotent = false;
        is_non_assoc = true;
        return ins.ty == Ty::F32;
    default:
        return false;
    }
}

bool is_hi16_known_zero(const IrModule& ir, ValueId v, int depth = 0) {
    if (!v || v >= ir.insts.size() || depth > 4)
        return false;
    const IrInst& ins = ir.insts[v];
    uint32_t k = 0;
    if (ir.is_const32(v, k))
        return (k >> 16) == 0u;
    switch (ins.op) {
    case Op::Copy:
        return is_hi16_known_zero(ir, ins.args[0], depth + 1);
    case Op::Select:
    case Op::LaneSelect:
        return is_hi16_known_zero(ir, ins.args[1], depth + 1) && is_hi16_known_zero(ir, ins.args[2], depth + 1);
    case Op::IAnd:
        return is_hi16_known_zero(ir, ins.args[0], depth + 1) || is_hi16_known_zero(ir, ins.args[1], depth + 1);
    case Op::ILShr:
        return ir.is_const32(ins.args[1], k) && (k & 31u) >= 16u;
    case Op::IBfeU:
        return ir.is_const32(ins.args[2], k) && (k & 31u) <= 16u;
    case Op::F16Add:
    case Op::F16Sub:
    case Op::F16Mul:
    case Op::F16Min:
    case Op::F16Max:
    case Op::F16Fma:
    case Op::F16Min3:
    case Op::F16Max3:
    case Op::F16Med3:
        if (f16_is_sdwa(ins.imm))
            return f16_sdwa_dst_unused(ins.imm) == 0u &&
                   (f16_sdwa_dst_sel(ins.imm) == 4u || f16_sdwa_dst_sel(ins.imm) == 6u);
        return !f16_keep_hi(ins.imm);
    default:
        return false;
    }
}

uint32_t emit_f16_add_lo16(SpvEmitCtx& ctx, uint32_t a_u32, uint32_t b_u32) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t f32 = ctx.t_f32;
    if (ctx.opts.device_float16 && ctx.opts.device_float16_szinp) {
        const uint32_t tf16 = ctx.t_f16_type();
        ctx.preserve_f16_specials();
        const uint32_t tu16 = ctx.t_u16_type();
        const uint32_t fa = ctx.m.op(spv::OpBitcast, tf16, {ctx.m.op(spv::OpUConvert, tu16, {a_u32})});
        const uint32_t fb = ctx.m.op(spv::OpBitcast, tf16, {ctx.m.op(spv::OpUConvert, tu16, {b_u32})});
        const uint32_t raw = ctx.bin_op(spv::OpFAdd, tf16, fa, fb);
        const uint32_t sum = ctx.allow_fp_contraction ? ctx.contractible(raw) : ctx.no_contraction(raw);
        return ctx.m.op(spv::OpUConvert, u32, {ctx.m.op(spv::OpBitcast, tu16, {sum})});
    }
    const uint32_t v2f = ctx.m.t_vec(f32, 2);
    const uint32_t fa = ctx.m.op(spv::OpCompositeExtract, f32, {ctx.glsl(G_UnpackHalf2x16, v2f, {a_u32}), 0});
    const uint32_t fb = ctx.m.op(spv::OpCompositeExtract, f32, {ctx.glsl(G_UnpackHalf2x16, v2f, {b_u32}), 0});
    const uint32_t raw = ctx.bin_op(spv::OpFAdd, f32, fa, fb);
    const uint32_t sum = ctx.allow_fp_contraction ? ctx.contractible(raw) : ctx.no_contraction(raw);
    if (ctx.opts.device_pack_half_rtz) // PackHalf2x16 rounds toward zero there
        return ctx.f32_to_f16_rne(ctx.bitcast(u32, sum));
    const uint32_t v2 = ctx.m.op(spv::OpCompositeConstruct, v2f, {sum, ctx.cf32(0u)});
    return ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.glsl(G_PackHalf2x16, u32, {v2}), ctx.c32(0xffffu));
}

bool is_aligned_pow2_block(uint32_t mask) {
    if (mask == 0u)
        return false;
    const uint32_t sz = uint32_t(__builtin_popcount(mask));
    if ((sz & (sz - 1u)) != 0u)
        return false;
    const uint32_t lo = uint32_t(__builtin_ctz(mask));
    if ((lo & (sz - 1u)) != 0u)
        return false;
    const uint32_t expect = (sz == 32u) ? ~0u : (((1u << sz) - 1u) << lo);
    return mask == expect;
}

uint32_t emit_subgroup_reduce_u32(SpvEmitCtx& ctx, Op red_op, uint32_t leaf_u32) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t i32 = ctx.t_i32;
    const uint32_t f32 = ctx.t_f32;
    const uint32_t b1 = ctx.t_bool;
    const uint32_t sc = ctx.c32(spv::ScopeSubgroup);
    ctx.m.capability(spv::CapGroupNonUniform);
    switch (red_op) {
    case Op::IOr:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformBitwiseOr, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IAnd:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformBitwiseAnd, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IXor:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformBitwiseXor, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IAdd:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformIAdd, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IMinU:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformUMin, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IMaxU:
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        return ctx.m.op(OpGroupNonUniformUMax, u32, {sc, GroupOpReduce, leaf_u32});
    case Op::IMinS: {
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        const uint32_t r = ctx.m.op(OpGroupNonUniformSMin, i32, {sc, GroupOpReduce, ctx.bitcast(i32, leaf_u32)});
        return ctx.bitcast(u32, r);
    }
    case Op::IMaxS: {
        ctx.m.capability(spv::CapGroupNonUniformArithmetic);
        const uint32_t r = ctx.m.op(OpGroupNonUniformSMax, i32, {sc, GroupOpReduce, ctx.bitcast(i32, leaf_u32)});
        return ctx.bitcast(u32, r);
    }
    case Op::FMin:
    case Op::FMax: {
        // Direct ShuffleXor butterfly + NMin/NMax (FMNMX) with a single subgroup-wide zero-sign tie:
        // avoids the divergent-subgroup slow path emitted by drivers for OpGroupNonUniformFMin/FMax (which lacks
        // hardware REDUX for f32 and otherwise inflates code size and register pressure).
        const bool mx = (red_op == Op::FMax);
        const uint32_t lf = ctx.flush_f32(leaf_u32, !ctx.opts.device_flushes_denormals);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const uint32_t lanes = (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::SubgroupConvergent) ? 64u : 32u;
        uint32_t acc = ctx.bitcast(f32, lf);
        for (uint32_t mask = 1u; mask < lanes; mask <<= 1u) {
            const uint32_t peer = ctx.m.op(spv::OpGroupNonUniformShuffleXor, f32, {sc, acc, ctx.c32(mask)});
            acc = ctx.glsl(mx ? G_NMax : G_NMin, f32, {acc, peer});
        }
        const uint32_t ru = ctx.bitcast(u32, acc);
        if (ctx.opts.caps.minmax_orders_zero || ctx.opts.fast_math >= 1)
            return ru;
        // Exact IEEE/RDNA2 zero-sign tie (-0.0 < +0.0): when the reduced result has exponent 0 (zero/denormal),
        // FMin returns -0.0 iff any lane holds a zero/denormal with sign bit 1; FMax returns +0.0 iff any lane holds
        // a zero/denormal with sign bit 0.
        ctx.m.capability(spv::CapGroupNonUniformVote);
        const uint32_t is_rz =
            ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ru, ctx.c32(0x7f800000u)), ctx.c32(0));
        const uint32_t lf_se = ctx.bin_op(spv::OpBitwiseAnd, u32, lf, ctx.c32(0xff800000u));
        const uint32_t want_z = ctx.bin_op(spv::OpIEqual, b1, lf_se, ctx.c32(mx ? 0u : 0x80000000u));
        const uint32_t any_z = ctx.m.op(spv::OpGroupNonUniformAny, b1, {sc, want_z});
        const uint32_t zres = ctx.sel(u32, any_z, ctx.c32(mx ? 0u : 0x80000000u), ctx.c32(mx ? 0x80000000u : 0u));
        return ctx.sel(u32, is_rz, zres, ru);
    }
    case Op::FAdd: {
        // Exact dyadic IEEE-754 ShuffleXor butterfly (proved tree-isomorphic to RDNA2 DPP8 + row_mirror + permlanex16):
        // preserves exact parenthesization (modulo strict IEEE-754 commutativity) and avoids divergent-subgroup
        // OpGroupNonUniformFAdd overhead on SM120.
        const bool flush = !ctx.opts.device_flushes_denormals;
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const uint32_t lanes = (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::SubgroupConvergent) ? 64u : 32u;
        uint32_t acc = ctx.bitcast(f32, ctx.flush_f32(leaf_u32, flush));
        for (uint32_t mask = 1u; mask < lanes; mask <<= 1u) {
            const uint32_t peer = ctx.m.op(spv::OpGroupNonUniformShuffleXor, f32, {sc, acc, ctx.c32(mask)});
            const uint32_t raw = ctx.bin_op(spv::OpFAdd, f32, acc, peer);
            const uint32_t sum = ctx.allow_fp_contraction ? ctx.contractible(raw) : ctx.no_contraction(raw);
            acc = flush ? ctx.bitcast(f32, ctx.flush_f32(ctx.bitcast(u32, sum), true)) : sum;
        }
        return ctx.bitcast(u32, acc);
    }
    case Op::F16Add: {
        // Exact dyadic IEEE-754 fp16 ShuffleXor butterfly over low 16 bits (returned zero-extended to u32; caller
        // restores lane 0's preserved upper 16 bits when not statically zero).
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const uint32_t lanes = (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::SubgroupConvergent) ? 64u : 32u;
        if (ctx.opts.device_float16 && ctx.opts.device_float16_szinp) {
            const uint32_t tf16 = ctx.t_f16_type();
            ctx.preserve_f16_specials();
            const uint32_t tu16 = ctx.t_u16_type();
            uint32_t acc = ctx.m.op(spv::OpBitcast, tf16, {ctx.m.op(spv::OpUConvert, tu16, {leaf_u32})});
            for (uint32_t mask = 1u; mask < lanes; mask <<= 1u) {
                const uint32_t acc_u32 = ctx.m.op(spv::OpUConvert, u32, {ctx.m.op(spv::OpBitcast, tu16, {acc})});
                const uint32_t peer_u32 = ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32, {sc, acc_u32, ctx.c32(mask)});
                const uint32_t peer = ctx.m.op(spv::OpBitcast, tf16, {ctx.m.op(spv::OpUConvert, tu16, {peer_u32})});
                const uint32_t raw = ctx.bin_op(spv::OpFAdd, tf16, acc, peer);
                acc = ctx.allow_fp_contraction ? ctx.contractible(raw) : ctx.no_contraction(raw);
            }
            return ctx.m.op(spv::OpUConvert, u32, {ctx.m.op(spv::OpBitcast, tu16, {acc})});
        }
        uint32_t acc = ctx.bin_op(spv::OpBitwiseAnd, u32, leaf_u32, ctx.c32(0xffffu));
        for (uint32_t mask = 1u; mask < lanes; mask <<= 1u) {
            const uint32_t peer = ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32, {sc, acc, ctx.c32(mask)});
            acc = emit_f16_add_lo16(ctx, acc, peer);
        }
        return acc;
    }
    default:
        return leaf_u32;
    }
}

uint32_t emit_scalar_reduce_combine_u32(SpvEmitCtx& ctx, Op red_op, uint32_t a, uint32_t b) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t i32 = ctx.t_i32;
    const uint32_t f32 = ctx.t_f32;
    const uint32_t b1 = ctx.t_bool;
    switch (red_op) {
    case Op::IOr:
        return ctx.bin_op(spv::OpBitwiseOr, u32, a, b);
    case Op::IAnd:
        return ctx.bin_op(spv::OpBitwiseAnd, u32, a, b);
    case Op::IXor:
        return ctx.bin_op(spv::OpBitwiseXor, u32, a, b);
    case Op::IAdd:
        return ctx.bin_op(spv::OpIAdd, u32, a, b);
    case Op::IMinU:
        return ctx.sel(u32, ctx.bin_op(spv::OpULessThan, b1, a, b), a, b);
    case Op::IMaxU:
        return ctx.sel(u32, ctx.bin_op(spv::OpUGreaterThan, b1, a, b), a, b);
    case Op::IMinS:
        return ctx.sel(u32, ctx.bin_op(OpSLessThan, b1, ctx.bitcast(i32, a), ctx.bitcast(i32, b)), a, b);
    case Op::IMaxS:
        return ctx.sel(u32, ctx.bin_op(OpSGreaterThan, b1, ctx.bitcast(i32, a), ctx.bitcast(i32, b)), a, b);
    case Op::FMin:
    case Op::FMax: {
        const bool mx = (red_op == Op::FMax);
        const uint32_t nm =
            ctx.bitcast(u32, ctx.glsl(mx ? G_NMax : G_NMin, f32, {ctx.bitcast(f32, a), ctx.bitcast(f32, b)}));
        if (ctx.opts.caps.minmax_orders_zero || ctx.opts.fast_math >= 1)
            return nm;
        const uint32_t exp_m = ctx.c32(0x7f800000u), sgn_m = ctx.c32(0x80000000u);
        const uint32_t ab = ctx.bin_op(spv::OpBitwiseOr, u32, a, b);
        const uint32_t z = ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, nm, exp_m), ctx.c32(0));
        const uint32_t both_z =
            ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ab, exp_m), ctx.c32(0));
        const uint32_t tie_src = mx ? ctx.bin_op(spv::OpBitwiseAnd, u32, a, b) : ab;
        const uint32_t tie = ctx.bin_op(spv::OpBitwiseAnd, u32, tie_src, sgn_m);
        const uint32_t zres = ctx.sel(u32, both_z, tie, ctx.bin_op(spv::OpBitwiseAnd, u32, nm, sgn_m));
        return ctx.sel(u32, z, zres, nm);
    }
    case Op::FAdd: {
        const bool flush = !ctx.opts.device_flushes_denormals;
        const uint32_t fa = ctx.bitcast(f32, ctx.flush_f32(a, flush));
        const uint32_t fb = ctx.bitcast(f32, ctx.flush_f32(b, flush));
        const uint32_t raw = ctx.bin_op(spv::OpFAdd, f32, fa, fb);
        const uint32_t sum = ctx.allow_fp_contraction ? ctx.contractible(raw) : ctx.no_contraction(raw);
        return flush ? ctx.flush_f32(ctx.bitcast(u32, sum), true) : ctx.bitcast(u32, sum);
    }
    case Op::F16Add:
        return emit_f16_add_lo16(ctx, a, b);
    default:
        return a;
    }
}

struct MatchedDppRed {
    Op red_op = Op::Invalid;
    ValueId first_dpp = 0;
    ValueId leaf = 0;        // U32 or F32 SSA value feeding the butterfly
    ValueId terminal_id = 0; // final ReadLane / ReadFirstLane producing the scalar result
    ValueId rl1_id = 0;      // wave64 cross-half ReadLane(final_vec, 32) if 64-lane reduction
    bool is_wave64_xchg = false;
    bool is_r6_per_half = false;
    std::vector<ValueId> skip_wave_ops; // intermediate Dpp8/Dpp16/PermLaneX16/DsSwizzle (+ rl1) to skip
};

// Shared backward-walk + exact 32-lane coverage/multiplicity/dyadic-tree verifier for a butterfly reduction
// rooted at `final_vec_raw` in block `blk` starting at/after `pos0` and including `dpp_id`.
bool verify_dpp_butterfly_32(const IrModule& ir, BlockId blk, uint32_t pos0, ValueId dpp_id, ValueId final_vec_raw,
                             Op red_op, bool is_idem, bool is_non_assoc, const std::vector<uint32_t>& body_pos,
                             const std::vector<uint32_t>& use_cnt, const std::vector<ValueId>& extra_internal,
                             ValueId rl1_id, ValueId term_id, ValueId& out_leaf,
                             std::unordered_set<ValueId>& out_visited, std::unordered_set<ValueId>& out_all_internal) {
    out_visited.clear();
    out_all_internal.clear();
    std::unordered_set<ValueId> leaves;
    std::vector<ValueId> stk{final_vec_raw};
    bool bad = false;
    while (!stk.empty() && !bad) {
        const ValueId cur = stk.back();
        stk.pop_back();
        if (!cur || !out_visited.insert(cur).second)
            continue;
        const IrInst& d = ir.insts[cur];
        if (d.block != blk || body_pos[cur] == UINT32_MAX || body_pos[cur] < pos0) {
            leaves.insert(cur);
            out_visited.erase(cur);
            continue;
        }
        bool df = false, di = false, dna = false;
        if (d.op == Op::Copy || d.op == Op::Bitcast) {
            if (d.ty != Ty::U32 && d.ty != Ty::F32) {
                bad = true;
                break;
            }
            stk.push_back(d.args[0]);
        } else if (d.op == red_op && is_exact_dpp_reduce_op(d, df, di, dna)) {
            if (red_op == Op::F16Add && d.args[2] != d.args[0] && d.args[2] != d.args[1]) {
                bad = true;
                break;
            }
            stk.push_back(d.args[0]);
            stk.push_back(d.args[1]);
        } else if (d.op == Op::Dpp8) {
            if (!dpp8_fi(d.imm) && !is_const_all_ones_mask(ir, d.args[1])) {
                bad = true;
                break;
            }
            stk.push_back(d.args[0]);
        } else if (d.op == Op::Extract && d.sub == 0 && d.args[0] && ir.insts[d.args[0]].op == Op::Dpp16) {
            const IrInst& d16 = ir.insts[d.args[0]];
            if (d16.block != blk || body_pos[d.args[0]] < pos0 || dpp16_row_mask(d16.imm) != 0xfu ||
                dpp16_bank_mask(d16.imm) != 0xfu || (!dpp16_fi(d16.imm) && !is_const_all_ones_mask(ir, d16.args[1]))) {
                bad = true;
                break;
            }
            out_visited.insert(d.args[0]);
            stk.push_back(d16.args[0]);
        } else if (d.op == Op::LaneSelect) {
            const ValueId cond = strip_bc(ir, d.args[0]);
            if (cond && ir.insts[cond].op == Op::Extract && ir.insts[cond].sub == 1 && ir.insts[cond].args[0] &&
                ir.insts[ir.insts[cond].args[0]].op == Op::Dpp16) {
                const ValueId d16_id = ir.insts[cond].args[0];
                const IrInst& d16 = ir.insts[d16_id];
                if (d16.block != blk || body_pos[d16_id] < pos0 || dpp16_row_mask(d16.imm) != 0xfu ||
                    dpp16_bank_mask(d16.imm) != 0xfu || !dpp16_bound_ctrl(d16.imm)) {
                    bad = true;
                    break;
                }
                out_visited.insert(cond);
                out_visited.insert(d16_id);
                stk.push_back(d.args[1]);
                stk.push_back(d.args[2]);
            } else {
                leaves.insert(cur);
                out_visited.erase(cur);
            }
        } else if (d.op == Op::PermLaneX16) {
            uint32_t slo = 0, shi = 0;
            const bool fi = (d.imm & 1u) != 0;
            const ValueId ev = !d.extra.empty() ? d.extra[0] : 0;
            if (!ir.is_const32(d.args[2], slo) || !ir.is_const32(d.args[3], shi) ||
                (!fi && !is_const_all_ones_mask(ir, ev))) {
                bad = true;
                break;
            }
            stk.push_back(d.args[1]);
        } else if (d.op == Op::DsSwizzle) {
            if (!is_const_all_ones_mask(ir, d.args[1])) {
                bad = true;
                break;
            }
            stk.push_back(d.args[0]);
        } else {
            leaves.insert(cur);
            out_visited.erase(cur);
        }
    }
    if (bad || !out_visited.count(dpp_id) || leaves.empty())
        return false;

    // All leaves must share the same underlying root (through Copy/Bitcast).
    ValueId leaf_root = 0, leaf_val = 0;
    for (ValueId lv : leaves) {
        const ValueId r = strip_bc(ir, lv);
        if (!leaf_root) {
            leaf_root = r;
            leaf_val = lv;
        } else if (r != leaf_root) {
            return false;
        }
    }
    if (!leaf_val)
        return false;
    if (leaf_root && (ir.insts[leaf_root].ty == Ty::U32 || ir.insts[leaf_root].ty == Ty::F32))
        leaf_val = leaf_root;

    // Check zero escaping uses for every internal node.
    out_all_internal = out_visited;
    for (ValueId ev : extra_internal)
        out_all_internal.insert(ev);
    if (rl1_id)
        out_all_internal.insert(rl1_id);
    std::unordered_map<ValueId, uint32_t> int_uses;
    auto add_int_uses = [&](ValueId uid) {
        const IrInst& ui = ir.insts[uid];
        for (ValueId a : ui.args)
            if (a && out_all_internal.count(a))
                int_uses[a]++;
        for (ValueId a : ui.extra)
            if (a && out_all_internal.count(a))
                int_uses[a]++;
    };
    for (ValueId iv : out_all_internal)
        add_int_uses(iv);
    add_int_uses(term_id);
    for (ValueId iv : out_all_internal)
        if (int_uses[iv] != use_cnt[iv])
            return false;

    // Exact 32-lane coverage + multiplicity + dyadic-tree simulation from `leaf_root` to `start_vec`.
    struct Sim32 {
        std::array<uint32_t, 32> cov{};
        std::array<uint8_t, 32> dup{};
        std::array<uint8_t, 32> dyadic{};
        std::array<uint8_t, 32> hi_own{};
    };
    std::unordered_map<ValueId, Sim32> sim;
    {
        Sim32 s0;
        for (uint32_t l = 0; l < 32u; l++) {
            s0.cov[l] = 1u << l;
            s0.dyadic[l] = 1u;
            s0.hi_own[l] = 1u;
        }
        sim[leaf_root] = s0;
        for (ValueId lv : leaves)
            sim[lv] = s0;
    }
    std::function<bool(ValueId, Sim32&)> eval_sim = [&](ValueId v, Sim32& res) -> bool {
        if (auto it = sim.find(v); it != sim.end()) {
            res = it->second;
            return true;
        }
        if (!out_visited.count(v))
            return false;
        const IrInst& d = ir.insts[v];
        if (d.op == Op::Copy || d.op == Op::Bitcast) {
            if (!eval_sim(d.args[0], res))
                return false;
        } else if (d.op == red_op) {
            Sim32 a, b;
            if (!eval_sim(d.args[0], a) || !eval_sim(d.args[1], b))
                return false;
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t ca = a.cov[l], cb = b.cov[l];
                const uint32_t comb = ca | cb;
                res.dup[l] = uint8_t(a.dup[l] || b.dup[l] || ((ca & cb) != 0u));
                res.cov[l] = comb;
                res.dyadic[l] =
                    uint8_t(a.dyadic[l] && b.dyadic[l] && ((ca & cb) == 0u) &&
                            (__builtin_popcount(ca) == __builtin_popcount(cb)) && is_aligned_pow2_block(comb));
                res.hi_own[l] = (red_op == Op::F16Add) ? ((d.args[2] == d.args[0]) ? a.hi_own[l] : b.hi_own[l]) : 1u;
            }
        } else if (d.op == Op::Dpp8) {
            Sim32 a;
            if (!eval_sim(d.args[0], a))
                return false;
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t sl = wave_dpp8_src(d.imm, l);
                res.cov[l] = a.cov[sl];
                res.dup[l] = a.dup[sl];
                res.dyadic[l] = a.dyadic[sl];
                res.hi_own[l] = (sl == l) ? a.hi_own[sl] : 0u;
            }
        } else if (d.op == Op::Extract && d.sub == 0 && d.args[0] && ir.insts[d.args[0]].op == Op::Dpp16) {
            const IrInst& d16 = ir.insts[d.args[0]];
            const uint32_t ctrl = dpp16_ctrl(d16.imm);
            Sim32 a;
            if (!eval_sim(d16.args[0], a))
                return false;
            for (uint32_t l = 0; l < 32u; l++) {
                const int sl = wave_dpp16_src(ctrl, l);
                if (sl < 0)
                    return false;
                res.cov[l] = a.cov[uint32_t(sl)];
                res.dup[l] = a.dup[uint32_t(sl)];
                res.dyadic[l] = a.dyadic[uint32_t(sl)];
                res.hi_own[l] = (uint32_t(sl) == l) ? a.hi_own[uint32_t(sl)] : 0u;
            }
        } else if (d.op == Op::LaneSelect) {
            if (!eval_sim(d.args[1], res))
                return false;
        } else if (d.op == Op::PermLaneX16) {
            uint32_t slo = 0, shi = 0;
            ir.is_const32(d.args[2], slo);
            ir.is_const32(d.args[3], shi);
            Sim32 a;
            if (!eval_sim(d.args[1], a))
                return false;
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t sl = wave_permlane_src(d.sub, slo, shi, l);
                res.cov[l] = a.cov[sl];
                res.dup[l] = a.dup[sl];
                res.dyadic[l] = a.dyadic[sl];
                res.hi_own[l] = (sl == l) ? a.hi_own[sl] : 0u;
            }
        } else if (d.op == Op::DsSwizzle) {
            Sim32 a;
            if (!eval_sim(d.args[0], a))
                return false;
            const uint32_t off = uint32_t(d.imm & 0xffffu);
            for (uint32_t l = 0; l < 32u; l++) {
                const uint32_t sl = wave_swizzle_src(off, l);
                res.cov[l] = a.cov[sl];
                res.dup[l] = a.dup[sl];
                res.dyadic[l] = a.dyadic[sl];
                res.hi_own[l] = (sl == l) ? a.hi_own[sl] : 0u;
            }
        } else {
            return false;
        }
        sim[v] = res;
        return true;
    };

    Sim32 fst;
    if (!eval_sim(strip_bc(ir, final_vec_raw), fst))
        return false;
    if (fst.cov[0] != 0xffffffffu)
        return false;
    if (!is_idem && fst.dup[0])
        return false;
    if (is_non_assoc && !fst.dyadic[0])
        return false;
    if (red_op == Op::F16Add && !fst.hi_own[0])
        return false;

    out_leaf = leaf_val;
    return true;
}

// Match a single exact 32-lane (or wave64 64-lane) same-block butterfly reduction starting at `dpp_id`.
bool match_dpp_reduction_at(SpvEmitCtx& ctx, ValueId dpp_id, MatchedDppRed& out) {
    ensure_wave_scan_meta(ctx);
    const auto& use_cnt = ctx.writer_vec_cache["wave_use_cnt"];
    const auto& body_pos = ctx.writer_vec_cache["wave_body_pos"];
    if (!dpp_id || dpp_id >= body_pos.size() || body_pos[dpp_id] == UINT32_MAX)
        return false;
    const IrInst& d0 = ctx.ir.insts[dpp_id];
    const BlockId blk = d0.block;
    if (blk >= ctx.ir.blocks.size())
        return false;
    const uint32_t pos0 = body_pos[dpp_id];
    const auto& body = ctx.ir.blocks[blk].body;
    const size_t scan_end = std::min(body.size(), size_t(pos0) + 48u);

    const bool w64_sg64 = (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::SubgroupConvergent);
    const bool w64_lockstep =
        (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::WorkgroupLockstep && !ctx.single_half_lockstep);

    for (size_t k = size_t(pos0) + 1u; k < scan_end; k++) {
        const ValueId cid = body[k];
        const IrInst& cins = ctx.ir.insts[cid];
        if (cins.flags & IF_Dead)
            continue;
        if (cins.op == Op::Barrier || cins.op == Op::WorkgroupAny || cins.op == Op::Return || cins.op == Op::Branch ||
            cins.op == Op::CondBranch || cins.op == Op::RayQuery || cins.op == Op::RayQueryInit ||
            cins.op == Op::RayQueryProceed || cins.op == Op::RayQueryConfirm)
            break;

        ValueId final_vec_raw = 0;
        ValueId term_id = 0;
        ValueId rl1_id = 0;
        ValueId comb_id = 0;
        std::vector<ValueId> extra_internal;
        bool is_w64_pair = false;
        bool is_r6_half = false;

        if (cins.op == Op::ReadLane) {
            uint32_t cl = 0;
            if (!ctx.ir.is_const32(cins.args[1], cl))
                continue;
            cl &= uint32_t(ctx.ir.wave - 1);
            if (cl == 0 && !w64_sg64 && (!w64_lockstep || ctx.is_half_local(cid))) {
                final_vec_raw = cins.args[0];
                term_id = cid;
            } else if ((w64_sg64 || w64_lockstep) && (cl == 32u || cl == 0u)) {
                // Check wave64 cross-half pair: rl1 = ReadLane(final_vec, 32/0) -> comb(final_vec, rl1) -> rl2 =
                // ReadLane(comb, 0/32)
                ValueId r2 = 0;
                if (!match_half_swap_pair(ctx, cid, r2, /*allow_f16_add=*/true))
                    continue;
                if (w64_lockstep) {
                    const bool hl1 = ctx.is_half_local(cid), hl2 = ctx.is_half_local(r2);
                    if (hl1 != hl2)
                        continue;
                    if (hl1)
                        is_r6_half = true;
                    else if (!is_one_wave_group(ctx.ir) && (ctx.ir.passes_run & Pass_Uniformity) &&
                             !ctx.ir.blocks[blk].group_uniform)
                        continue;
                }
                // Locate comb_id and any single-use Copy/Bitcast between cid, comb, and r2.
                const uint32_t r2_pos = body_pos[r2];
                if (r2_pos == UINT32_MAX)
                    continue;
                ValueId cur = cid;
                const ValueId x_root = strip_bc(ctx.ir, cins.args[0]);
                for (size_t j = k + 1u; j < r2_pos; j++) {
                    const ValueId jid = body[j];
                    const IrInst& ji = ctx.ir.insts[jid];
                    if (ji.flags & IF_Dead)
                        continue;
                    if ((ji.op == Op::Copy || ji.op == Op::Bitcast) && ji.args[0] == cur) {
                        extra_internal.push_back(jid);
                        cur = jid;
                    } else if (!comb_id && (ji.args[0] == cur || ji.args[1] == cur)) {
                        const ValueId other = (ji.args[0] == cur) ? ji.args[1] : ji.args[0];
                        if (strip_bc(ctx.ir, other) == x_root) {
                            comb_id = jid;
                            extra_internal.push_back(jid);
                            // Also track any single-use Copy/Bitcast on `other` between x_root and comb_id.
                            ValueId ov = other;
                            while (ov && ov != x_root &&
                                   (ctx.ir.insts[ov].op == Op::Copy || ctx.ir.insts[ov].op == Op::Bitcast)) {
                                extra_internal.push_back(ov);
                                ov = ctx.ir.insts[ov].args[0];
                            }
                            cur = jid;
                        }
                    }
                }
                if (!comb_id)
                    continue;
                final_vec_raw = cins.args[0];
                rl1_id = cid;
                term_id = r2;
                is_w64_pair = true;
            } else {
                continue;
            }
        } else if (cins.op == Op::ReadFirstLane && cins.sub == 0 && !w64_sg64 &&
                   (!w64_lockstep || ctx.is_half_local(cid)) && is_const_all_ones_mask(ctx.ir, cins.args[1])) {
            final_vec_raw = cins.args[0];
            term_id = cid;
        } else {
            continue;
        }

        const ValueId start_vec = strip_bc(ctx.ir, final_vec_raw);
        if (!start_vec || start_vec >= body_pos.size() || body_pos[start_vec] == UINT32_MAX ||
            ctx.ir.insts[start_vec].block != blk || body_pos[start_vec] < pos0)
            continue;

        bool is_float = false, is_idem = false, is_non_assoc = false;
        const IrInst& sv = ctx.ir.insts[start_vec];
        if (!is_exact_dpp_reduce_op(sv, is_float, is_idem, is_non_assoc))
            continue;
        const Op red_op = sv.op;
        if (comb_id) {
            bool cf = false, ci = false, cna = false;
            if (!is_exact_dpp_reduce_op(ctx.ir.insts[comb_id], cf, ci, cna) || ctx.ir.insts[comb_id].op != red_op)
                continue;
        }

        ValueId leaf_val = 0;
        std::unordered_set<ValueId> visited, all_internal;
        if (!verify_dpp_butterfly_32(ctx.ir, blk, pos0, dpp_id, final_vec_raw, red_op, is_idem, is_non_assoc, body_pos,
                                     use_cnt, extra_internal, rl1_id, term_id, leaf_val, visited, all_internal))
            continue;

        out.red_op = red_op;
        out.first_dpp = dpp_id;
        out.leaf = leaf_val;
        out.terminal_id = term_id;
        out.rl1_id = rl1_id;
        out.is_wave64_xchg = is_w64_pair && w64_lockstep && !is_r6_half;
        out.is_r6_per_half = is_r6_half;
        out.skip_wave_ops.clear();
        for (ValueId iv : visited) {
            const Op op = ctx.ir.insts[iv].op;
            if (op == Op::Dpp8 || op == Op::Dpp16 || op == Op::PermLaneX16 || op == Op::DsSwizzle)
                out.skip_wave_ops.push_back(iv);
        }
        return true;
    }
    return false;
}

// Lift exact 32-lane / 64-lane same-block DPP butterfly reductions to native OpGroupNonUniform* (REDUX.SYNC on SM120),
// batching consecutive wave64 WorkgroupLockstep reductions in the same block into a single Workgroup barrier.
bool try_emit_dpp_reduction(SpvEmitCtx& ctx, ValueId first_id, const IrInst& first_ins) {
    if (ctx.is_quad_model || ctx.wave_mode == WaveMode::Independent)
        return false;
    if (ctx.ir.stage == Stage::mesh && ctx.mesh_workgroup_size == 32 && ctx.v_wave_half)
        return false;

    MatchedDppRed r0;
    if (!match_dpp_reduction_at(ctx, first_id, r0))
        return false;

    const uint32_t u32 = ctx.t_u32;
    const uint32_t b1 = ctx.t_bool;

    auto leaf_to_u32 = [&](ValueId lv, uint32_t spv_lv) {
        return ctx.ir.insts[lv].ty == Ty::F32 ? ctx.bitcast(u32, spv_lv) : spv_lv;
    };
    auto mark_skipped = [&](const MatchedDppRed& r) {
        for (ValueId sid : r.skip_wave_ops)
            ctx.writer_cache["dpp_red_skip:" + std::to_string(sid)] = 1u;
        if (r.rl1_id)
            ctx.writer_cache["xpre:" + std::to_string(r.rl1_id)] = ctx.c32(0);
    };

    // Single-subgroup reduction (wave32, single_half_lockstep, wave64 sg64, or R-6 per-half wave64):
    // ONE native OpGroupNonUniform* instruction (or ShuffleXor butterfly for fp), zero barriers!
    if (!r0.is_wave64_xchg) {
        const uint32_t lv_u32 = leaf_to_u32(r0.leaf, ctx.val(r0.leaf));
        uint32_t reduced = emit_subgroup_reduce_u32(ctx, r0.red_op, lv_u32);
        if (r0.red_op == Op::F16Add && !is_hi16_known_zero(ctx.ir, r0.leaf)) {
            ctx.m.capability(spv::CapGroupNonUniformBallot);
            const uint32_t hi16 =
                ctx.m.op(spv::OpGroupNonUniformBroadcast, u32,
                         {ctx.c32(spv::ScopeSubgroup), ctx.bin_op(spv::OpBitwiseAnd, u32, lv_u32, ctx.c32(0xffff0000u)),
                          ctx.c32(0)});
            reduced = ctx.bin_op(spv::OpBitwiseOr, u32, hi16, reduced);
        }
        mark_skipped(r0);
        ctx.writer_cache["xpre:" + std::to_string(r0.terminal_id)] = reduced;
        if (first_ins.op == Op::Dpp16)
            ctx.set_tuple(first_id, {ctx.c32(0), ctx.cbool(true)});
        else
            ctx.set_val(first_id, ctx.c32(0));
        return true;
    }

    // Wave64 WorkgroupLockstep (2x32 halves): batch up to slot_cap/2 consecutive wave64 DPP reductions in the same
    // block into ONE single Workgroup barrier!
    const BlockId blk = first_ins.block;
    const auto& body = ctx.ir.blocks[blk].body;
    const auto& body_pos = ctx.writer_vec_cache["wave_body_pos"];
    const uint32_t pos0 = body_pos[first_id];
    const uint32_t max_items = (ctx.ir.lds_bytes > 28672u) ? 1u : (kBatchSlots / 2u);

    auto in_gap = [&](ValueId v) -> bool {
        return v && v < ctx.ir.insts.size() && ctx.ir.insts[v].block == blk && body_pos[v] != UINT32_MAX &&
               body_pos[v] >= pos0;
    };
    auto can_eval_leaf = [&](auto&& self, ValueId v, std::unordered_set<ValueId>& vis, int& budget) -> bool {
        if (!in_gap(v))
            return true;
        if (vis.count(v))
            return true;
        if (budget <= 0)
            return false;
        const IrInst& ci = ctx.ir.insts[v];
        if (ci.flags & IF_Dead)
            return false;
        switch (ci.op) {
        case Op::Copy:
        case Op::LNot:
        case Op::MaskLaneBit:
        case Op::MaskNot:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        case Op::Bitcast:
            if (ci.ty != Ty::U32 && ci.ty != Ty::F32)
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget);
        case Op::Select:
        case Op::LaneSelect:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget) &&
                   self(self, ci.args[2], vis, budget);
        default:
            return false;
        }
    };

    std::vector<MatchedDppRed> batch;
    std::unordered_set<ValueId> claimed;
    auto claim = [&](const MatchedDppRed& r) {
        for (ValueId sid : r.skip_wave_ops)
            claimed.insert(sid);
        if (r.rl1_id)
            claimed.insert(r.rl1_id);
        claimed.insert(r.terminal_id);
    };
    claim(r0);
    batch.push_back(std::move(r0));

    size_t scan_k = size_t(body_pos[batch[0].terminal_id]) + 1u;
    const size_t scan_lim = std::min(body.size(), size_t(pos0) + 220u);
    while (batch.size() < max_items && scan_k < scan_lim) {
        const ValueId cid = body[scan_k++];
        const IrInst& cins = ctx.ir.insts[cid];
        if (cins.flags & IF_Dead)
            continue;
        if (cins.op == Op::Barrier || cins.op == Op::WorkgroupAny || cins.op == Op::Return || cins.op == Op::Branch ||
            cins.op == Op::CondBranch || cins.op == Op::RayQuery || cins.op == Op::RayQueryInit ||
            cins.op == Op::RayQueryProceed || cins.op == Op::RayQueryConfirm)
            break;
        if (claimed.count(cid))
            continue;
        if (cins.op != Op::Dpp8 && cins.op != Op::Dpp16 && cins.op != Op::DsSwizzle)
            continue;
        MatchedDppRed cand;
        if (!match_dpp_reduction_at(ctx, cid, cand) || !cand.is_wave64_xchg)
            continue;
        std::unordered_set<ValueId> vis;
        int budget = 12;
        if (!can_eval_leaf(can_eval_leaf, cand.leaf, vis, budget))
            continue;
        const size_t next_k = size_t(body_pos[cand.terminal_id]) + 1u;
        claim(cand);
        batch.push_back(std::move(cand));
        if (next_k > scan_k)
            scan_k = next_k;
    }

    std::unordered_map<ValueId, uint32_t> local_vals;
    auto eval_leaf = [&](auto&& self, ValueId v) -> uint32_t {
        if (!in_gap(v))
            return ctx.val(v);
        if (auto it = local_vals.find(v); it != local_vals.end())
            return it->second;
        const IrInst& ci = ctx.ir.insts[v];
        uint32_t res = 0;
        switch (ci.op) {
        case Op::Copy:
            res = self(self, ci.args[0]);
            break;
        case Op::Bitcast:
            res = ctx.bitcast(ctx.spv_type(ci.ty), self(self, ci.args[0]));
            break;
        case Op::LNot:
            res = ctx.un_op(spv::OpLogicalNot, b1, self(self, ci.args[0]));
            break;
        case Op::LAnd:
            res = ctx.bin_op(spv::OpLogicalAnd, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::LOr:
            res = ctx.bin_op(spv::OpLogicalOr, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::LXor:
            res = ctx.bin_op(spv::OpLogicalNotEqual, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::MaskLaneBit:
            res =
                ctx.is_lane_only_mask(ci.args[0]) ? self(self, ci.args[0]) : ctx.mask_lane_bit(self(self, ci.args[0]));
            break;
        case Op::MaskNot:
            res = ctx.is_lane_only_mask(v) ? ctx.un_op(spv::OpLogicalNot, b1, self(self, ci.args[0]))
                                           : ctx.un_op(spv::OpNot, ctx.t_mask(), self(self, ci.args[0]));
            break;
        case Op::MaskAnd:
            res = ctx.is_lane_only_mask(v)
                      ? ctx.bin_op(spv::OpLogicalAnd, b1, self(self, ci.args[0]), self(self, ci.args[1]))
                      : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_mask(), self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::MaskOr:
            res = ctx.is_lane_only_mask(v)
                      ? ctx.bin_op(spv::OpLogicalOr, b1, self(self, ci.args[0]), self(self, ci.args[1]))
                      : ctx.bin_op(spv::OpBitwiseOr, ctx.t_mask(), self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::MaskXor:
            res = ctx.is_lane_only_mask(v)
                      ? ctx.bin_op(spv::OpLogicalNotEqual, b1, self(self, ci.args[0]), self(self, ci.args[1]))
                      : ctx.bin_op(spv::OpBitwiseXor, ctx.t_mask(), self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::MaskAndN2:
            if (ctx.is_lane_only_mask(v)) {
                res = ctx.bin_op(spv::OpLogicalAnd, b1, self(self, ci.args[0]),
                                 ctx.un_op(spv::OpLogicalNot, b1, self(self, ci.args[1])));
            } else {
                res = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_mask(), self(self, ci.args[0]),
                                 ctx.un_op(spv::OpNot, ctx.t_mask(), self(self, ci.args[1])));
            }
            break;
        case Op::Select:
        case Op::LaneSelect:
            res = ctx.sel(ctx.spv_type(ci.ty), self(self, ci.args[0]), self(self, ci.args[1]), self(self, ci.args[2]));
            break;
        default:
            break;
        }
        local_vals[v] = res;
        return res;
    };

    std::vector<uint32_t> half_vals;
    std::vector<uint32_t> f16_store_vals;
    std::vector<uint8_t> need_f16_hi;
    half_vals.reserve(batch.size());
    f16_store_vals.reserve(batch.size());
    need_f16_hi.reserve(batch.size());
    for (const MatchedDppRed& r : batch) {
        const uint32_t lv = eval_leaf(eval_leaf, r.leaf);
        const uint32_t lv_u32 = leaf_to_u32(r.leaf, lv);
        const uint32_t hv = emit_subgroup_reduce_u32(ctx, r.red_op, lv_u32);
        half_vals.push_back(hv);
        const bool keep_hi = (r.red_op == Op::F16Add) && !is_hi16_known_zero(ctx.ir, r.leaf);
        need_f16_hi.push_back(keep_hi ? 1u : 0u);
        if (keep_hi) {
            // Carry lane 0's preserved upper 16 bits in slot 0 (is_sg0 in half 0 == console lane 0).
            f16_store_vals.push_back(ctx.bin_op(spv::OpBitwiseOr, u32,
                                                ctx.bin_op(spv::OpBitwiseAnd, u32, lv_u32, ctx.c32(0xffff0000u)), hv));
        } else {
            f16_store_vals.push_back(hv);
        }
    }

    const uint32_t total_slots = uint32_t(batch.size() * 2u);
    uint32_t arr = 0, wbase = 0;
    if (total_slots <= 2u) {
        arr = ctx.ensure_xchg();
        wbase = ctx.xchg_bank_wbase();
    } else {
        wbase = xchg_batch_bank_wbase(ctx, arr);
    }
    const uint32_t p_wg_u32 = ctx.m.t_ptr(spv::Workgroup, u32);
    const uint32_t my_half = ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_half});
    const uint32_t other_half = ctx.bin_op(spv::OpBitwiseXor, u32, my_half, ctx.c32(1));
    const uint32_t is_sg0 =
        ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31)), ctx.c32(0));
    auto slot_ptr_dyn = [&](uint32_t off, uint32_t dyn) {
        const uint32_t base_off = off ? ctx.bin_op(spv::OpIAdd, u32, wbase, ctx.c32(off)) : wbase;
        return ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, ctx.bin_op(spv::OpIAdd, u32, base_off, dyn)});
    };

    {
        const uint32_t tl = ctx.m.id(), ml = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {ml, 0});
        ctx.m.op0(spv::OpBranchConditional, {is_sg0, tl, ml});
        ctx.m.label(tl);
        for (size_t i = 0; i < batch.size(); i++)
            ctx.wg_store_u32(slot_ptr_dyn(uint32_t(i * 2u), my_half), f16_store_vals[i]);
        ctx.m.op0(spv::OpBranch, {ml});
        ctx.m.label(ml);
    }
    ctx.emit_xchg_barrier();
    for (size_t i = 0; i < batch.size(); i++) {
        uint32_t combined = 0;
        if (need_f16_hi[i]) {
            const uint32_t lo = ctx.wg_load_u32(slot_ptr_dyn(uint32_t(i * 2u), ctx.c32(0)));
            const uint32_t hi = ctx.wg_load_u32(slot_ptr_dyn(uint32_t(i * 2u), ctx.c32(1)));
            const uint32_t sum16 = emit_f16_add_lo16(ctx, lo, hi);
            combined =
                ctx.bin_op(spv::OpBitwiseOr, u32, ctx.bin_op(spv::OpBitwiseAnd, u32, lo, ctx.c32(0xffff0000u)), sum16);
        } else {
            const uint32_t other_v = ctx.wg_load_u32(slot_ptr_dyn(uint32_t(i * 2u), other_half));
            combined = emit_scalar_reduce_combine_u32(ctx, batch[i].red_op, half_vals[i], other_v);
        }
        mark_skipped(batch[i]);
        ctx.writer_cache["xpre:" + std::to_string(batch[i].terminal_id)] = combined;
    }
    ctx.cur_gen++;
    if (first_ins.op == Op::Dpp16)
        ctx.set_tuple(first_id, {ctx.c32(0), ctx.cbool(true)});
    else
        ctx.set_val(first_id, ctx.c32(0));
    return true;
}

} // namespace xlat::ir::wave_detail

namespace xlat::ir {

std::vector<IrWaveReduction> find_ir_wave_reductions(const IrModule& ir) {
    using namespace wave_detail;
    std::vector<IrWaveReduction> out;
    const size_t ni = ir.insts.size();
    if (ni <= 1 || ir.blocks.empty())
        return out;

    // Count global live uses and per-block body positions across main RPO and outlined functions.
    std::vector<uint32_t> use_cnt(ni, 0u);
    std::vector<uint32_t> body_pos(ni, UINT32_MAX);
    std::vector<BlockId> live_blocks;
    auto bump = [&](ValueId v) {
        if (v && v < ni)
            use_cnt[v]++;
    };
    auto scan_block = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        live_blocks.push_back(b);
        const IrBlock& B = ir.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& ins = ir.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                bump(ins.extra[k]);
        }
        for (size_t i = 0; i < B.body.size(); i++) {
            const ValueId id = B.body[i];
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            body_pos[id] = uint32_t(i);
            for (ValueId a : ins.args)
                bump(a);
            for (ValueId a : ins.extra)
                bump(a);
        }
        if (B.term && !(ir.insts[B.term].flags & IF_Dead)) {
            const IrInst& tm = ir.insts[B.term];
            for (ValueId a : tm.args)
                bump(a);
            for (ValueId a : tm.extra)
                bump(a);
        }
    };
    for (BlockId b = 0; b < ir.blocks.size(); b++)
        if (!ir.blocks[b].dead)
            scan_block(b);
    for (const OutlinedFn& ofn : ir.outlined) {
        for (BlockId b : ofn.blocks)
            scan_block(b);
        for (ValueId rv : ofn.ret_vals)
            bump(rv);
    }
    for (const ShellReturnState& sr : ir.shell_returns) {
        bump(sr.exec);
        bump(sr.scc);
        for (const auto& [r, rv] : sr.regs)
            bump(rv);
    }

    auto match_w64_pair = [&](BlockId blk, ValueId r1_id, ValueId& out_comb, ValueId& out_r2,
                              std::vector<ValueId>& out_extra) -> bool {
        if (!r1_id || r1_id >= ni || use_cnt[r1_id] != 1)
            return false;
        const IrInst& r1 = ir.insts[r1_id];
        if (r1.op != Op::ReadLane || r1.block != blk)
            return false;
        uint32_t l1 = 0;
        if (!ir.is_const32(r1.args[1], l1))
            return false;
        l1 &= 63u;
        if (l1 != 32u && l1 != 0u)
            return false;
        const uint32_t pos = body_pos[r1_id];
        if (pos == UINT32_MAX)
            return false;
        const auto& body = ir.blocks[blk].body;
        const size_t limit = std::min(body.size(), size_t(pos) + 10u);
        const ValueId x_root = strip_bc(ir, r1.args[0]);
        ValueId cur = r1_id;
        ValueId comb_id = 0;
        out_extra.clear();
        size_t k = size_t(pos) + 1u;
        for (; k < limit; k++) {
            const ValueId id = body[k];
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] == cur) {
                if (use_cnt[id] != 1)
                    return false;
                out_extra.push_back(id);
                cur = id;
                continue;
            }
            bool cf = false, ci = false, cna = false;
            if (is_exact_dpp_reduce_op(ins, cf, ci, cna) && (ins.args[0] == cur || ins.args[1] == cur)) {
                const ValueId other = (ins.args[0] == cur) ? ins.args[1] : ins.args[0];
                if (ins.op == Op::F16Add && ins.args[2] != other)
                    return false;
                if (strip_bc(ir, other) != x_root || use_cnt[id] != 1)
                    return false;
                ValueId ov = other;
                while (ov && ov != x_root && (ir.insts[ov].op == Op::Copy || ir.insts[ov].op == Op::Bitcast)) {
                    out_extra.push_back(ov);
                    ov = ir.insts[ov].args[0];
                }
                out_extra.push_back(id);
                comb_id = id;
                cur = id;
                k++;
                break;
            }
        }
        if (!comb_id)
            return false;
        for (; k < limit; k++) {
            const ValueId id = body[k];
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] == cur) {
                if (use_cnt[id] != 1)
                    return false;
                out_extra.push_back(id);
                cur = id;
                continue;
            }
            if (ins.op == Op::ReadLane && ins.args[0] == cur) {
                uint32_t l2 = 0;
                if (ir.is_const32(ins.args[1], l2) && (l2 & 63u) == (l1 ^ 32u)) {
                    out_comb = comb_id;
                    out_r2 = id;
                    return true;
                }
                return false;
            }
        }
        return false;
    };

    std::vector<uint8_t> claimed(ni, 0);
    for (BlockId blk : live_blocks) {
        const auto& body = ir.blocks[blk].body;
        for (size_t pos0 = 0; pos0 < body.size(); pos0++) {
            const ValueId dpp_id = body[pos0];
            if (claimed[dpp_id])
                continue;
            const IrInst& d0 = ir.insts[dpp_id];
            if (d0.flags & IF_Dead)
                continue;
            if (d0.op != Op::Dpp8 && d0.op != Op::Dpp16 && d0.op != Op::DsSwizzle)
                continue;

            const size_t scan_end = std::min(body.size(), pos0 + 48u);
            for (size_t k = pos0 + 1u; k < scan_end; k++) {
                const ValueId cid = body[k];
                const IrInst& cins = ir.insts[cid];
                if (cins.flags & IF_Dead)
                    continue;
                if (cins.op == Op::Barrier || cins.op == Op::WorkgroupAny || cins.op == Op::Return ||
                    cins.op == Op::Branch || cins.op == Op::CondBranch || cins.op == Op::RayQuery ||
                    cins.op == Op::RayQueryInit || cins.op == Op::RayQueryProceed || cins.op == Op::RayQueryConfirm)
                    break;

                ValueId final_vec_raw = 0, term_id = 0, rl1_id = 0, comb_id = 0;
                std::vector<ValueId> extra_internal;
                bool is_w64 = false;

                if (cins.op == Op::ReadLane) {
                    uint32_t cl = 0;
                    if (!ir.is_const32(cins.args[1], cl))
                        continue;
                    cl &= uint32_t(ir.wave - 1);
                    if (ir.wave == 32 && cl == 0u) {
                        final_vec_raw = cins.args[0];
                        term_id = cid;
                    } else if (ir.wave == 64 && (cl == 32u || cl == 0u)) {
                        if (!match_w64_pair(blk, cid, comb_id, term_id, extra_internal))
                            continue;
                        final_vec_raw = cins.args[0];
                        rl1_id = cid;
                        is_w64 = true;
                    } else {
                        continue;
                    }
                } else if (ir.wave == 32 && cins.op == Op::ReadFirstLane && cins.sub == 0 &&
                           is_const_all_ones_mask(ir, cins.args[1])) {
                    final_vec_raw = cins.args[0];
                    term_id = cid;
                } else {
                    continue;
                }

                if (claimed[term_id])
                    continue;
                const ValueId start_vec = strip_bc(ir, final_vec_raw);
                if (!start_vec || start_vec >= ni || body_pos[start_vec] == UINT32_MAX ||
                    ir.insts[start_vec].block != blk || body_pos[start_vec] < pos0)
                    continue;

                bool is_float = false, is_idem = false, is_non_assoc = false;
                if (!is_exact_dpp_reduce_op(ir.insts[start_vec], is_float, is_idem, is_non_assoc))
                    continue;
                const Op red_op = ir.insts[start_vec].op;
                if (comb_id && ir.insts[comb_id].op != red_op)
                    continue;

                ValueId leaf_val = 0;
                std::unordered_set<ValueId> visited, all_internal;
                if (!verify_dpp_butterfly_32(ir, blk, uint32_t(pos0), dpp_id, final_vec_raw, red_op, is_idem,
                                             is_non_assoc, body_pos, use_cnt, extra_internal, rl1_id, term_id, leaf_val,
                                             visited, all_internal))
                    continue;

                IrWaveReduction rec;
                rec.red_op = red_op;
                rec.first_dpp = dpp_id;
                rec.leaf = leaf_val;
                rec.terminal_id = term_id;
                rec.is_wave64 = is_w64;
                rec.f16_hi_zero = (red_op == Op::F16Add) && is_hi16_known_zero(ir, leaf_val);
                rec.internal_ids.assign(all_internal.begin(), all_internal.end());
                for (ValueId iv : all_internal)
                    claimed[iv] = 1;
                claimed[term_id] = 1;
                out.push_back(std::move(rec));
                break;
            }
        }
    }
    return out;
}

} // namespace xlat::ir
