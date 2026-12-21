// Wave-mode selection, Ty::Mask algebra, cross-lane operations, quad-model pixel lowering,
// v_xchg cross-half exchange, and WorkgroupAny / LockstepRegion helpers.
// Split into its own compilation unit so wave/cross-lane/lockstep lowering stays cleanly separated from
// plain core ops and stage shells in spv_emit_core.cpp.
#include "spv_wave_internal.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <unordered_set>

namespace xlat::ir {

using namespace wave_detail;

bool emit_wave_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t u64 = ctx.t_u64;
    const uint32_t b1 = ctx.t_bool;

    switch (ins.op) {
    case Op::MaskFromLane:
        ensure_wave_scan_meta(ctx);
        if (ctx.is_lane_only_mask(id)) {
            ctx.set_val(id, ctx.val(ins.args[0]));
            return true;
        }
        if (id < ctx.fused_ballot_skip.size() && ctx.fused_ballot_skip[id])
            return true; // fused into same-block Op::MaskAny -> OpGroupNonUniformAny
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (auto it = ctx.writer_cache.find("xpre:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            const uint32_t spv_id = it->second;
            ctx.writer_cache.erase(it);
            ctx.set_val(id, spv_id);
            return true;
        }
        // Opt-in VK_NV/EXT_shader_subgroup_partitioned: lower active-subgroup key-match ballots
        // (`MaskFromLane(ICmp(EQ, key, ReadFirstLane(key, active_exec)))`) to OpGroupNonUniformPartitionNV +
        // OpGroupNonUniformBroadcastFirst (one hardware MATCH.ANY.SYNC + uniform broadcast).
        if (ctx.opts.caps.subgroup_partitioned && !ctx.is_quad_model &&
            (ctx.single_half_lockstep || (ctx.ir.wave == 32 && ctx.wave_mode != WaveMode::Independent) ||
             (!ctx.single_half_lockstep && ctx.is_half_local(id) && ctx.wave_mode == WaveMode::WorkgroupLockstep &&
              ctx.ir.wave == 64)) &&
            ins.args[0] && ins.args[0] < ctx.ir.insts.size()) {
            const IrInst& pred = ctx.ir.insts[ins.args[0]];
            if (pred.op == Op::ICmp && (pred.sub & 0xf) == uint8_t(CmpPred::EQ)) {
                auto match_rfl_key = [&](ValueId rfl_cand, ValueId key_cand) -> ValueId {
                    if (!rfl_cand || rfl_cand >= ctx.ir.insts.size() || !key_cand)
                        return 0;
                    const IrInst& ri = ctx.ir.insts[rfl_cand];
                    if (ri.op == Op::ReadFirstLane && ri.sub == 0 && ri.block == ins.block && ri.args[0] == key_cand &&
                        exec_equals_active_subgroup(ctx, ins.block, ri.args[1]))
                        return key_cand;
                    return 0;
                };
                ValueId key = match_rfl_key(pred.args[0], pred.args[1]);
                if (!key)
                    key = match_rfl_key(pred.args[1], pred.args[0]);
                if (key) {
                    ctx.m.capability(spv::CapGroupNonUniform);
                    ctx.m.capability(spv::CapGroupNonUniformBallot);
                    ctx.m.capability(spv::CapGroupNonUniformPartitionedNV);
                    ctx.m.extension("SPV_NV_shader_subgroup_partitioned");
                    const uint32_t v4 = ctx.m.t_vec(u32, 4);
                    const uint32_t part = ctx.m.op(spv::OpGroupNonUniformPartitionNV, v4, {ctx.val(key)});
                    const uint32_t w0 = ctx.m.op(spv::OpCompositeExtract, u32, {part, 0});
                    const uint32_t first_w0 =
                        ctx.m.op(spv::OpGroupNonUniformBroadcastFirst, u32, {ctx.c32(spv::ScopeSubgroup), w0});
                    if (ctx.ir.wave == 64) {
                        const uint32_t w64 = ctx.m.op(spv::OpUConvert, u64, {first_w0});
                        ctx.set_val(id, ctx.single_half_lockstep
                                            ? w64
                                            : ctx.bin_op(spv::OpBitwiseOr, u64, w64,
                                                         ctx.bin_op(spv::OpShiftLeftLogical, u64, w64, ctx.c32(32))));
                    } else {
                        ctx.set_val(id, first_w0);
                    }
                    return true;
                }
            }
        }
        if (!ctx.single_half_lockstep && ctx.is_half_local(id) &&
            (ctx.wave_mode == WaveMode::WorkgroupLockstep || ctx.split_wave_subgroups()) && !ctx.is_quad_model &&
            ctx.ir.wave == 64) {
            // Stage-rule-proven own-half ballot (wave_mode.h): intra-32-lane subgroup ballot replicated into both
            // 32-bit halves (bits[31:0] for half 0, bits[63:32] for half 1), zero v_xchg barriers.
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformBallot);
            const uint32_t v4 = ctx.m.t_vec(u32, 4);
            const uint32_t bal =
                ctx.m.op(spv::OpGroupNonUniformBallot, v4, {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[0])});
            uint32_t w0 = ctx.m.op(spv::OpCompositeExtract, u32, {bal, 0});
            w0 = ctx.m.op(spv::OpGroupNonUniformBroadcastFirst, u32, {ctx.c32(spv::ScopeSubgroup), w0});
            const uint32_t w64 = ctx.m.op(spv::OpUConvert, u64, {w0});
            ctx.set_val(
                id, ctx.bin_op(spv::OpBitwiseOr, u64, w64, ctx.bin_op(spv::OpShiftLeftLogical, u64, w64, ctx.c32(32))));
            return true;
        }
        if (!check_xchg_safe(ctx, ins))
            return false;
        if (!ctx.ir.compute_shell && !ctx.single_half_lockstep && !ctx.is_quad_model && ctx.ir.wave == 64 &&
            ctx.wave_mode == WaveMode::WorkgroupLockstep && is_wave_uniform_src(ctx, ins.args[0])) {
            ctx.set_val(id, ctx.sel(u64, ctx.val(ins.args[0]), ctx.c64(~0ull), ctx.c64(0ull)));
            return true;
        }
        if (try_emit_xchg_batch(ctx, id, ins))
            return true;
        ctx.set_val(id, ctx.mask_from_lane(ctx.val(ins.args[0])));
        return true;
    case Op::MaskFromBits:
        ctx.set_val(id, ctx.mask_from_bits(ctx.val(ins.args[0]), ins.args[1] ? ctx.val(ins.args[1]) : ctx.c32(0)));
        return true;
    case Op::MaskBfm: {
        // s_bfm_b64: ((1ull << (width & 63)) - 1ull) << (offset & 63)
        const uint32_t w32 = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.val(ins.args[0]), ctx.c32(63));
        const uint32_t o32 = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.val(ins.args[1]), ctx.c32(63));
        if (ctx.wave_mode == WaveMode::Independent) {
            if (!ctx.is_quad_model && !ctx.v_lane)
                return ctx.fail(Reason::unsupported_form, ins, "MaskBfm in Independent mode requires lane_id source");
            const uint32_t ln = ctx.is_quad_model ? quad_corner(ctx) : ctx.lane_id();
            const uint32_t ge = ctx.bin_op(spv::OpUGreaterThanEqual, b1, ln, o32);
            const uint32_t diff = ctx.bin_op(spv::OpISub, u32, ln, o32);
            const uint32_t lt = ctx.bin_op(spv::OpULessThan, b1, diff, w32);
            ctx.set_val(id, ctx.bin_op(spv::OpLogicalAnd, b1, ge, lt));
            return true;
        }
        const uint32_t w64 = ctx.m.op(spv::OpUConvert, u64, {w32});
        const uint32_t o64 = ctx.m.op(spv::OpUConvert, u64, {o32});
        const uint32_t ones =
            ctx.bin_op(spv::OpISub, u64, ctx.bin_op(spv::OpShiftLeftLogical, u64, ctx.c64(1), w64), ctx.c64(1));
        const uint32_t r64 = ctx.bin_op(spv::OpShiftLeftLogical, u64, ones, o64);
        ctx.set_val(id, ctx.ir.wave == 64 ? r64 : ctx.m.op(spv::OpUConvert, u32, {r64}));
        return true;
    }
    case Op::MaskWqm: {
        if (is_native_pixel_wqm_entry(ctx.ir, id)) {
            if (ctx.wave_mode == WaveMode::Independent)
                ctx.set_val(id, ctx.cbool(true));
            else
                ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0xf) : ctx.c32(0xf));
            return true;
        }
        if (ctx.wave_mode == WaveMode::Independent && pixel_quad_masks_enabled(ctx)) {
            if (const auto truth = wqm_on_quad_vote_edge(ctx.ir, ins)) {
                ctx.set_val(id, ctx.cbool(*truth));
                return true;
            }
        }
        const uint32_t mv = ctx.val(ins.args[0]);
        if (ctx.wave_mode == WaveMode::Independent) {
            ctx.set_val(id, ctx.is_quad_model ? quad_any_b1(ctx, mv) : mv);
            return true;
        }
        if (ctx.ir.wave == 32) {
            ctx.set_val(id, wqm32(ctx, mv));
        } else {
            const uint32_t lo = wqm32(ctx, ctx.mask_lo(mv));
            const uint32_t hi = wqm32(ctx, ctx.mask_hi(mv));
            ctx.set_val(id, ctx.bin_op(spv::OpBitwiseOr, u64, ctx.m.op(spv::OpUConvert, u64, {lo}),
                                       ctx.bin_op(spv::OpShiftLeftLogical, u64, ctx.m.op(spv::OpUConvert, u64, {hi}),
                                                  ctx.c32(32))));
        }
        return true;
    }
    case Op::MaskLaneBit:
        if (ctx.is_lane_only_mask(ins.args[0])) {
            ctx.set_val(id, ctx.val(ins.args[0]));
            return true;
        }
        if (is_native_pixel_wqm_entry(ctx.ir, ins.args[0]) ||
            (!ctx.ir.compute_shell && ctx.ir.stage == Stage::pixel && ins.args[0] == ctx.ir.v_exec_init &&
             !ctx.block_val[ins.args[0]] && !ctx.spill_var[ins.args[0]])) {
            ctx.set_val(id, ctx.cbool(true));
            return true;
        }
        ctx.set_val(id, ctx.mask_lane_bit(ctx.val(ins.args[0])));
        return true;
    case Op::MaskLo:
        ctx.set_val(id, ctx.mask_lo(ctx.val(ins.args[0])));
        return true;
    case Op::MaskHi:
        ctx.set_val(id, ctx.mask_hi(ctx.val(ins.args[0])));
        return true;
    case Op::MaskAny:
        ensure_wave_scan_meta(ctx);
        if (ctx.is_lane_only_mask(ins.args[0])) {
            const uint32_t bv = ctx.val(ins.args[0]);
            if (bv == ctx.cbool(true) || bv == ctx.cbool(false)) {
                ctx.set_val(id, bv);
            } else {
                ctx.m.capability(spv::CapGroupNonUniform);
                ctx.m.capability(spv::CapGroupNonUniformVote);
                const uint32_t sg_any = ctx.m.op(spv::OpGroupNonUniformAny, b1, {ctx.c32(spv::ScopeSubgroup), bv});
                const bool need_cross_half = ctx.wave_mode == WaveMode::WorkgroupLockstep &&
                                             !ctx.single_half_lockstep && !ctx.split_wave_subgroups() &&
                                             ctx.ir.wave == 64 && !ctx.is_quad_model && !(ins.flags & IF_HalfLocal) &&
                                             !ctx.is_half_local(id);
                if (need_cross_half) {
                    if (!check_xchg_safe(ctx, ins))
                        return false;
                    ctx.set_val(id, ctx.wave_any_from_half_bool(sg_any));
                } else {
                    ctx.set_val(id, sg_any);
                }
            }
            return true;
        }
        if (ins.args[0] < ctx.fused_ballot_skip.size() && ctx.fused_ballot_skip[ins.args[0]]) {
            const ValueId b1_src = ctx.ir.insts[ins.args[0]].args[0];
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformVote);
            ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformAny, b1, {ctx.c32(spv::ScopeSubgroup), ctx.val(b1_src)}));
            return true;
        }
        if (ctx.writer_vec_cache["wave_fused_any"][id]) {
            const auto& fused_skip = ctx.writer_vec_cache["wave_fused_skip"];
            const BlockId blk = ins.block;
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            std::function<uint32_t(ValueId)> emit_b1 = [&](ValueId v) -> uint32_t {
                const IrInst& vi = ctx.ir.insts[v];
                if (vi.op == Op::Copy && vi.block == blk && ctx.writer_vec_cache["wave_use_cnt"][v] == 1)
                    return emit_b1(vi.args[0]);
                if (fused_skip[v]) {
                    if (vi.op == Op::MaskFromLane)
                        return ctx.val(vi.args[0]);
                    if (vi.op == Op::MaskNot) {
                        const uint32_t a = emit_b1(vi.args[0]);
                        return a == ct ? cf : (a == cf ? ct : ctx.un_op(spv::OpLogicalNot, b1, a));
                    }
                    const uint32_t a = emit_b1(vi.args[0]);
                    const uint32_t c = emit_b1(vi.args[1]);
                    if (vi.op == Op::MaskAnd) {
                        if (a == cf || c == cf)
                            return cf;
                        if (a == ct)
                            return c;
                        if (c == ct || a == c)
                            return a;
                        return ctx.bin_op(spv::OpLogicalAnd, b1, a, c);
                    }
                    if (vi.op == Op::MaskOr) {
                        if (a == ct || c == ct)
                            return ct;
                        if (a == cf)
                            return c;
                        if (c == cf || a == c)
                            return a;
                        return ctx.bin_op(spv::OpLogicalOr, b1, a, c);
                    }
                    if (vi.op == Op::MaskXor) {
                        if (a == c)
                            return cf;
                        if (a == cf)
                            return c;
                        if (c == cf)
                            return a;
                        if (a == ct)
                            return ctx.un_op(spv::OpLogicalNot, b1, c);
                        if (c == ct)
                            return ctx.un_op(spv::OpLogicalNot, b1, a);
                        return ctx.bin_op(spv::OpLogicalNotEqual, b1, a, c);
                    }
                    if (vi.op == Op::MaskAndN2) {
                        if (a == cf || c == ct || a == c)
                            return cf;
                        if (c == cf)
                            return a;
                        const uint32_t nc = ctx.un_op(spv::OpLogicalNot, b1, c);
                        return a == ct ? nc : ctx.bin_op(spv::OpLogicalAnd, b1, a, nc);
                    }
                }
                if (ctx.is_lane_only_mask(v))
                    return ctx.val(v);
                bool all1 = false;
                if (ctx.ir.is_const_mask(v, all1))
                    return all1 ? ct : cf;
                if (vi.op == Op::MaskFromLane && vi.block == blk)
                    return ctx.val(vi.args[0]);
                return ctx.mask_lane_bit(ctx.val(v));
            };
            const uint32_t bv = emit_b1(ins.args[0]);
            if (bv == ct || bv == cf) {
                ctx.set_val(id, bv);
            } else {
                ctx.m.capability(spv::CapGroupNonUniform);
                ctx.m.capability(spv::CapGroupNonUniformVote);
                ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformAny, b1, {ctx.c32(spv::ScopeSubgroup), bv}));
            }
            return true;
        }
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_quad_model) {
            if (ins.flags & IF_QuadOutsideOne)
                ctx.set_val(id, ctx.cbool(true));
            else if (ins.flags & IF_QuadOutsideZero)
                ctx.set_val(id,
                            (ins.flags & IF_PerLane) ? ctx.val(ins.args[0]) : quad_any_b1(ctx, ctx.val(ins.args[0])));
            else
                ctx.set_val(id, ctx.mask_any(ctx.val(ins.args[0])));
            return true;
        }
        if (((ins.flags & IF_HalfLocal) || ctx.is_half_local(id)) &&
            (ctx.wave_mode == WaveMode::WorkgroupLockstep || ctx.split_wave_subgroups()) && !ctx.is_quad_model) {
            // Half-local MaskAny (proven by pass_lockstep Case 1 or stage rule): intra-32-lane subgroup vote, zero
            // v_xchg barriers.
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformVote);
            ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformAny, b1,
                                     {ctx.c32(spv::ScopeSubgroup), ctx.mask_lane_bit(ctx.val(ins.args[0]))}));
            return true;
        }
        ctx.set_val(id, ctx.mask_any(ctx.val(ins.args[0])));
        return true;
    case Op::MaskAnd: {
        ensure_wave_scan_meta(ctx);
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (ctx.is_lane_only_mask(id)) {
            const uint32_t a = ctx.val_as_lane_b1(ins.args[0]);
            const uint32_t b = ctx.val_as_lane_b1(ins.args[1]);
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            if (a == cf || b == cf)
                ctx.set_val(id, cf);
            else if (a == ct)
                ctx.set_val(id, b);
            else if (b == ct || a == b)
                ctx.set_val(id, a);
            else
                ctx.set_val(id, ctx.bin_op(spv::OpLogicalAnd, b1, a, b));
            return true;
        }
        const uint32_t mty = ctx.t_mask();
        const uint16_t sop = ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalAnd : spv::OpBitwiseAnd;
        ctx.set_val(id, ctx.bin_op(sop, mty, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    case Op::MaskOr: {
        ensure_wave_scan_meta(ctx);
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (ctx.is_lane_only_mask(id)) {
            const uint32_t a = ctx.val_as_lane_b1(ins.args[0]);
            const uint32_t b = ctx.val_as_lane_b1(ins.args[1]);
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            if (a == ct || b == ct)
                ctx.set_val(id, ct);
            else if (a == cf)
                ctx.set_val(id, b);
            else if (b == cf || a == b)
                ctx.set_val(id, a);
            else
                ctx.set_val(id, ctx.bin_op(spv::OpLogicalOr, b1, a, b));
            return true;
        }
        const uint32_t mty = ctx.t_mask();
        const uint16_t sop = ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalOr : spv::OpBitwiseOr;
        ctx.set_val(id, ctx.bin_op(sop, mty, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    case Op::MaskXor: {
        ensure_wave_scan_meta(ctx);
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (ctx.is_lane_only_mask(id)) {
            const uint32_t a = ctx.val_as_lane_b1(ins.args[0]);
            const uint32_t b = ctx.val_as_lane_b1(ins.args[1]);
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            if (a == b)
                ctx.set_val(id, cf);
            else if (a == cf)
                ctx.set_val(id, b);
            else if (b == cf)
                ctx.set_val(id, a);
            else if (a == ct)
                ctx.set_val(id, ctx.un_op(spv::OpLogicalNot, b1, b));
            else if (b == ct)
                ctx.set_val(id, ctx.un_op(spv::OpLogicalNot, b1, a));
            else
                ctx.set_val(id, ctx.bin_op(spv::OpLogicalNotEqual, b1, a, b));
            return true;
        }
        const uint32_t mty = ctx.t_mask();
        const uint16_t sop = ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalNotEqual : spv::OpBitwiseXor;
        ctx.set_val(id, ctx.bin_op(sop, mty, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    case Op::MaskNot: {
        ensure_wave_scan_meta(ctx);
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (ctx.is_lane_only_mask(id)) {
            const uint32_t a = ctx.val_as_lane_b1(ins.args[0]);
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            if (a == ct)
                ctx.set_val(id, cf);
            else if (a == cf)
                ctx.set_val(id, ct);
            else
                ctx.set_val(id, ctx.un_op(spv::OpLogicalNot, b1, a));
            return true;
        }
        const uint32_t mty = ctx.t_mask();
        const uint16_t sop = ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalNot : spv::OpNot;
        ctx.set_val(id, ctx.un_op(sop, mty, ctx.val(ins.args[0])));
        return true;
    }
    case Op::MaskAndN2: {
        ensure_wave_scan_meta(ctx);
        if (ctx.writer_vec_cache["wave_fused_skip"][id]) {
            ctx.set_val(id, ctx.ir.wave == 64 ? ctx.c64(0) : ctx.c32(0));
            return true;
        }
        if (ctx.is_lane_only_mask(id)) {
            const uint32_t a = ctx.val_as_lane_b1(ins.args[0]);
            const uint32_t b = ctx.val_as_lane_b1(ins.args[1]);
            const uint32_t ct = ctx.cbool(true), cf = ctx.cbool(false);
            if (a == cf || b == ct || a == b)
                ctx.set_val(id, cf);
            else if (b == cf)
                ctx.set_val(id, a);
            else {
                const uint32_t nb = ctx.un_op(spv::OpLogicalNot, b1, b);
                ctx.set_val(id, a == ct ? nb : ctx.bin_op(spv::OpLogicalAnd, b1, a, nb));
            }
            return true;
        }
        const uint32_t mty = ctx.t_mask();
        if (ctx.wave_mode == WaveMode::Independent) {
            const uint32_t nb = ctx.un_op(spv::OpLogicalNot, b1, ctx.val(ins.args[1]));
            ctx.set_val(id, ctx.bin_op(spv::OpLogicalAnd, b1, ctx.val(ins.args[0]), nb));
        } else {
            const uint32_t nb = ctx.un_op(spv::OpNot, mty, ctx.val(ins.args[1]));
            ctx.set_val(id, ctx.bin_op(spv::OpBitwiseAnd, mty, ctx.val(ins.args[0]), nb));
        }
        return true;
    }
    case Op::MaskSelect:
        if (ctx.is_lane_only_mask(id)) {
            ctx.set_val(id, ctx.sel(b1, ctx.val(ins.args[0]), ctx.val_as_lane_b1(ins.args[1]),
                                    ctx.val_as_lane_b1(ins.args[2])));
            return true;
        }
        ctx.set_val(id, ctx.sel(ctx.t_mask(), ctx.val(ins.args[0]), ctx.val(ins.args[1]), ctx.val(ins.args[2])));
        return true;
    case Op::MaskEq:
    case Op::MaskNe: {
        const uint16_t sop = ins.op == Op::MaskEq
                                 ? (ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalEqual : spv::OpIEqual)
                                 : (ctx.wave_mode == WaveMode::Independent ? spv::OpLogicalNotEqual : spv::OpINotEqual);
        ctx.set_val(id, ctx.bin_op(sop, b1, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    case Op::MaskPopCount: {
        const uint32_t mv = ctx.val(ins.args[0]);
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_quad_model &&
            (ins.flags & (IF_QuadOutsideZero | IF_QuadOutsideOne))) {
            // Over the quad (pass_quad knows the bits past it): its four bits, plus wave-4 when outside bits are 1.
            const uint32_t n = ctx.un_op(spv::OpBitCount, u32, quad_ballot_u32(ctx, mv));
            ctx.set_val(id, (ins.flags & IF_QuadOutsideOne)
                                ? ctx.bin_op(spv::OpIAdd, u32, n, ctx.c32(uint32_t(ctx.ir.wave) - 4))
                                : n);
        } else if (ctx.wave_mode == WaveMode::Independent) {
            ctx.set_val(id, ctx.sel(u32, mv, ctx.c32(1), ctx.c32(0)));
        } else if (ctx.ir.wave == 32) {
            ctx.set_val(id, ctx.un_op(spv::OpBitCount, u32, mv));
        } else {
            const uint32_t lo = ctx.un_op(spv::OpBitCount, u32, ctx.mask_lo(mv));
            const uint32_t hi = ctx.un_op(spv::OpBitCount, u32, ctx.mask_hi(mv));
            ctx.set_val(id, ctx.bin_op(spv::OpIAdd, u32, lo, hi));
        }
        return true;
    }
    case Op::MaskFirstOne: {
        const uint32_t mv = ctx.val(ins.args[0]);
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_quad_model &&
            (ins.flags & (IF_QuadOutsideZero | IF_QuadOutsideOne))) {
            // First set corner; when none: lane 4 if lanes past the quad are set, else -1 (quad.cpp).
            const uint32_t ballot = quad_ballot_u32(ctx, mv);
            const uint32_t none = ctx.c32((ins.flags & IF_QuadOutsideOne) ? 4u : ~0u);
            ctx.set_val(id, ctx.sel(u32, ctx.bin_op(spv::OpIEqual, b1, ballot, ctx.c32(0)), none,
                                    ctx.glsl(G_FindILsb, u32, {ballot})));
        } else if (ctx.wave_mode == WaveMode::Independent) {
            ctx.set_val(id, ctx.sel(u32, mv, ctx.c32(0), ctx.c32(~0u)));
        } else if (ctx.ir.wave == 32) {
            ctx.set_val(id, ctx.glsl(G_FindILsb, u32, {mv}));
        } else {
            const uint32_t lo = ctx.mask_lo(mv);
            const uint32_t hi = ctx.mask_hi(mv);
            const uint32_t lo_nz = ctx.bin_op(spv::OpINotEqual, b1, lo, ctx.c32(0));
            const uint32_t word = ctx.sel(u32, lo_nz, lo, hi);
            const uint32_t fl = ctx.glsl(G_FindILsb, u32, {word});
            if (is_mask_known_nonzero(ctx, ins.block, ins.args[0], /*half_only=*/false)) {
                ctx.set_val(id, ctx.sel(u32, lo_nz, fl, ctx.bin_op(spv::OpIAdd, u32, fl, ctx.c32(32))));
            } else {
                const uint32_t hi_pos = ctx.sel(u32, ctx.bin_op(spv::OpINotEqual, b1, hi, ctx.c32(0)),
                                                ctx.bin_op(spv::OpIAdd, u32, fl, ctx.c32(32)), ctx.c32(~0u));
                ctx.set_val(id, ctx.sel(u32, lo_nz, fl, hi_pos));
            }
        }
        return true;
    }
    case Op::MbcntLo:
    case Op::MbcntHi:
        ctx.set_val(id, emit_mbcnt(ctx, ins, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    case Op::ReadFirstLane: {
        if (auto it = ctx.writer_cache.find("xpre:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            const uint32_t spv_id = it->second;
            ctx.writer_cache.erase(it);
            ctx.set_val(id, spv_id);
            return true;
        }
        const uint32_t src = ctx.val(ins.args[0]);
        if (ins.sub == 1) {
            // ReadFirstLane.1(key, exec): bit-exact representative key of the LAST waterfall iteration over active
            // lanes of `exec` in wave32 (`max_{active i} min{j in exec : key[j] == key[i]}`), or lane 0 if exec == 0.
            if (ctx.wave_mode == WaveMode::Independent) {
                ctx.set_val(id, src);
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformBallot);
            ctx.m.capability(spv::CapGroupNonUniformArithmetic);
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            ctx.m.capability(spv::CapGroupNonUniformPartitionedNV);
            ctx.m.extension("SPV_NV_shader_subgroup_partitioned");
            const uint32_t v4 = ctx.m.t_vec(u32, 4);
            const uint32_t part = ctx.m.op(spv::OpGroupNonUniformPartitionNV, v4, {src});
            const uint32_t pw0 = ctx.m.op(spv::OpCompositeExtract, u32, {part, 0});
            const uint32_t exec_w = ctx.ir.wave == 64 ? ctx.mask_lo(ctx.val(ins.args[1])) : ctx.val(ins.args[1]);
            const uint32_t active_part = ctx.bin_op(spv::OpBitwiseAnd, u32, pw0, exec_w);
            const uint32_t nz = ctx.bin_op(spv::OpINotEqual, b1, active_part, ctx.c32(0));
            const uint32_t first_in_grp = ctx.sel(u32, nz, ctx.glsl(G_FindILsb, u32, {active_part}), ctx.c32(0));
            const uint32_t max_first =
                ctx.m.op(OpGroupNonUniformUMax, u32, {ctx.c32(spv::ScopeSubgroup), GroupOpReduce, first_in_grp});
            ctx.set_val(id,
                        ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, max_first}));
            return true;
        }
        if (ctx.is_quad_model) {
            if (is_native_pixel_wqm_entry(ctx.ir, ins.args[1])) {
                ctx.set_val(id, quad_bcast(ctx, src, 0));
                return true;
            }
            if (ctx.wave_mode == WaveMode::Independent) {
                // 4-swap (rank, value) reduction over the quad: active corners rank 0..3, inactive rank 4..7 so
                // horizontal then vertical min-reduction picks the lowest active corner, or corner 0 if empty (A-hot
                // H3).
                const uint32_t q = quad_corner(ctx);
                const uint32_t rank0 =
                    ctx.sel(u32, ctx.val(ins.args[1]), q, ctx.bin_op(spv::OpIAdd, u32, q, ctx.c32(4)));
                const uint32_t r1 = quad_swap(ctx, rank0, 0);
                const uint32_t v1 = quad_swap(ctx, src, 0);
                const uint32_t t1 = ctx.bin_op(spv::OpULessThan, b1, r1, rank0);
                const uint32_t rank1 = ctx.sel(u32, t1, r1, rank0);
                const uint32_t val1 = ctx.sel(u32, t1, v1, src);
                const uint32_t r2 = quad_swap(ctx, rank1, 1);
                const uint32_t v2 = quad_swap(ctx, val1, 1);
                const uint32_t t2 = ctx.bin_op(spv::OpULessThan, b1, r2, rank1);
                ctx.set_val(id, ctx.sel(u32, t2, v2, val1));
                return true;
            }
            const uint32_t ev = ctx.val(ins.args[1]);
            const uint32_t lo = ctx.ir.wave == 64 ? ctx.mask_lo(ev) : ev;
            const uint32_t ballot = ctx.bin_op(spv::OpBitwiseAnd, u32, lo, ctx.c32(0xf));
            const uint32_t first = ctx.sel(u32, ctx.bin_op(spv::OpIEqual, b1, ballot, ctx.c32(0)), ctx.c32(0),
                                           ctx.glsl(G_FindILsb, u32, {ballot}));
            ctx.set_val(id, quad_read_dyn(ctx, src, first));
            return true;
        }
        if (ctx.wave_mode == WaveMode::Independent) {
            ctx.set_val(id, src);
            return true;
        }
        if (ctx.single_half_lockstep) {
            if (exec_equals_active_subgroup(ctx, ins.block, ins.args[1])) {
                ctx.set_val(id, emit_broadcast_first_u32(ctx, src));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniform);
            if (is_const_all_ones_mask(ctx.ir, ins.args[1])) {
                ctx.m.capability(spv::CapGroupNonUniformBallot);
                ctx.set_val(
                    id, ctx.m.op(spv::OpGroupNonUniformBroadcast, u32, {ctx.c32(spv::ScopeSubgroup), src, ctx.c32(0)}));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t lo = ctx.mask_lo(ctx.val(ins.args[1]));
            uint32_t first = ctx.glsl(G_FindILsb, u32, {lo});
            if (!is_mask_known_nonzero(ctx, ins.block, ins.args[1], /*half_only=*/false)) {
                const uint32_t nz = ctx.bin_op(spv::OpINotEqual, b1, lo, ctx.c32(0));
                first = ctx.sel(u32, nz, first, ctx.c32(0));
            }
            ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, first}));
            return true;
        }
        if (!ctx.single_half_lockstep && ctx.is_half_local(id) &&
            (ctx.wave_mode == WaveMode::WorkgroupLockstep || ctx.split_wave_subgroups()) && !ctx.is_quad_model &&
            ctx.ir.wave == 64) {
            // Stage-rule-proven own-half first-lane read (wave_mode.h): broadcast-first when exec == active subgroup,
            // else shuffle from the lowest active lane in this 32-lane half (or lane 0 of this half when exec_half ==
            // 0), zero v_xchg barriers.
            if (exec_equals_active_subgroup(ctx, ins.block, ins.args[1])) {
                ctx.set_val(id, emit_broadcast_first_u32(ctx, src));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniform);
            if (is_const_all_ones_mask(ctx.ir, ins.args[1])) {
                ctx.m.capability(spv::CapGroupNonUniformBallot);
                ctx.set_val(
                    id, ctx.m.op(spv::OpGroupNonUniformBroadcast, u32, {ctx.c32(spv::ScopeSubgroup), src, ctx.c32(0)}));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t eh = exec_half_u32(ctx, ins.args[1]);
            uint32_t first_in_half = ctx.glsl(G_FindILsb, u32, {eh});
            if (!is_mask_known_nonzero(ctx, ins.block, ins.args[1], /*half_only=*/true)) {
                const uint32_t nz = ctx.bin_op(spv::OpINotEqual, b1, eh, ctx.c32(0));
                first_in_half = ctx.sel(u32, nz, first_in_half, ctx.c32(0));
            }
            ctx.set_val(
                id, ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, first_in_half}));
            return true;
        }
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep && !ctx.is_quad_model && ctx.ir.wave == 64 &&
            ctx.ir.stage == Stage::mesh && ctx.mesh_workgroup_size == 32 && ctx.v_wave_half) {
            // Packed LocalSize 32 mesh (shell_mesh.cpp): a non-loop, group-uniform ReadFirstLane whose exec has bit 0
            // statically set always reads console lane 0 (half 0, subgroup lane 0). Carry lane 0's value from half 0
            // (it=0,2 -> v_wave_half==0) to half 1 (it=1,3 -> v_wave_half==1) via a dedicated Private slot, with zero
            // v_xchg barriers or shared memory.
            bool bit0_set = false;
            if (ins.args[1] && ins.args[1] < ctx.ir.insts.size()) {
                const IrInst& em = ctx.ir.insts[ins.args[1]];
                bit0_set = em.op == Op::MaskEntry || (em.op == Op::MaskConst && (em.imm & 1ull) != 0);
            }
            if (!bit0_set)
                return ctx.fail(Reason::unsupported_construct, ins,
                                "LocalSize 32 mesh ReadFirstLane requires lane-0 active exec");
            uint32_t v0 = 0;
            if (subgroup_all_lanes_active(ctx, ins.block)) {
                v0 = emit_broadcast_first_u32(ctx, src);
            } else {
                ctx.m.capability(spv::CapGroupNonUniform);
                ctx.m.capability(spv::CapGroupNonUniformShuffle);
                v0 = ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, ctx.c32(0)});
            }
            const uint32_t slot = ctx.m.id();
            spv::Module::put(ctx.m.globals, spv::OpVariable,
                             {ctx.m.t_ptr(spv::Private, u32), slot, spv::Private, ctx.c32(0)});
            ctx.interface.push_back(slot);
            const uint32_t is_h0 =
                ctx.bin_op(spv::OpIEqual, b1, ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_half}), ctx.c32(0));
            const uint32_t prev = ctx.m.op(spv::OpLoad, u32, {slot});
            const uint32_t res = ctx.sel(u32, is_h0, v0, prev);
            ctx.m.op0(spv::OpStore, {slot, res});
            ctx.set_val(id, res);
            return true;
        }
        if (!check_xchg_safe(ctx, ins))
            return false;
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep && !ctx.is_quad_model && !ctx.single_half_lockstep &&
            ctx.ir.wave == 64 && is_wave_uniform_src(ctx, ins.args[0])) {
            ctx.set_val(id, src);
            return true;
        }
        if (try_emit_xchg_batch(ctx, id, ins))
            return true;
        if (ctx.wave_mode == WaveMode::SubgroupConvergent) {
            if (exec_equals_active_subgroup(ctx, ins.block, ins.args[1])) {
                ctx.set_val(id, emit_broadcast_first_u32(ctx, src));
                return true;
            }
            if (is_const_all_ones_mask(ctx.ir, ins.args[1])) {
                ctx.m.capability(spv::CapGroupNonUniform);
                ctx.m.capability(spv::CapGroupNonUniformBallot);
                ctx.set_val(
                    id, ctx.m.op(spv::OpGroupNonUniformBroadcast, u32, {ctx.c32(spv::ScopeSubgroup), src, ctx.c32(0)}));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t ev = ctx.val(ins.args[1]);
            uint32_t first = 0;
            if (ctx.ir.wave == 32) {
                first = ctx.glsl(G_FindILsb, u32, {ev});
                if (!is_mask_known_nonzero(ctx, ins.block, ins.args[1], /*half_only=*/false)) {
                    const uint32_t nz = ctx.bin_op(spv::OpINotEqual, b1, ev, ctx.c32(0));
                    first = ctx.sel(u32, nz, first, ctx.c32(0));
                }
            } else {
                uint32_t sub_lane = 0, want_hi = 0;
                emit_wave64_first_lane_parts(ctx, ins.block, ins.args[1], ev, sub_lane, want_hi);
                first = ctx.bin_op(spv::OpBitwiseOr, u32, sub_lane,
                                   ctx.bin_op(spv::OpShiftLeftLogical, u32, want_hi, ctx.c32(5)));
            }
            ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, first}));
            return true;
        }
        // WaveMode::WorkgroupLockstep (wave64 cross-half unbatched): single FindILsb + direct v_xchg (no pack/unpack).
        {
            ctx.m.capability(spv::CapGroupNonUniform);
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t ev = ctx.val(ins.args[1]);
            uint32_t sub_lane = 0, want_hi = 0;
            emit_wave64_first_lane_parts(ctx, ins.block, ins.args[1], ev, sub_lane, want_hi);
            const uint32_t shuf =
                ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src, sub_lane});
            ctx.set_val(id, emit_xchg_read_half_val(ctx, shuf, want_hi));
            return true;
        }
    }
    case Op::ReadLane: {
        if (auto it = ctx.writer_cache.find("xpre:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            const uint32_t spv_id = it->second;
            ctx.writer_cache.erase(it);
            ctx.set_val(id, spv_id);
            return true;
        }
        if (auto it = ctx.writer_cache.find("xhalf_bcast:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            ctx.writer_cache.erase(it);
            if (subgroup_all_lanes_active(ctx, ins.block)) {
                ctx.set_val(id, emit_broadcast_first_u32(ctx, ctx.val(ins.args[0])));
            } else {
                ctx.m.capability(spv::CapGroupNonUniform);
                ctx.m.capability(spv::CapGroupNonUniformBallot);
                ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformBroadcast, u32,
                                         {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[0]), ctx.c32(0)}));
            }
            return true;
        }
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_own_lane(id)) {
            ctx.set_val(id, ctx.val(ins.args[0]));
            return true;
        }
        if (ctx.is_quad_model && ins.args[1] && ctx.ir.insts[ins.args[1]].op == Op::Const32) {
            const uint32_t c_lane = uint32_t(ctx.ir.insts[ins.args[1]].imm) & uint32_t(ctx.ir.wave - 1);
            if (c_lane < 4)
                ctx.set_val(id, quad_bcast(ctx, ctx.val(ins.args[0]), c_lane));
            else if (ins.flags & IF_QuadWwmIdentity)
                ctx.set_val(id, quad_wwm_outside(ctx, id));
            else
                ctx.set_val(id, ctx.m.op(spv::OpLoad, u32, {quad_spill_var(ctx, ins.args[0], c_lane)}));
            return true;
        }
        if (!ctx.is_quad_model && is_wave_uniform_src(ctx, ins.args[0])) {
            ctx.set_val(id, ctx.val(ins.args[0]));
            return true;
        }
        if (!ctx.is_quad_model && (ctx.wave_mode == WaveMode::SubgroupConvergent || ctx.single_half_lockstep) &&
            subgroup_all_lanes_active(ctx, ins.block)) {
            uint32_t cl = 0;
            const uint32_t mask = ctx.single_half_lockstep ? 31u : uint32_t(ctx.ir.wave - 1);
            if (ctx.ir.is_const32(ins.args[1], cl) && (cl & mask) == 0u) {
                ctx.set_val(id, emit_broadcast_first_u32(ctx, ctx.val(ins.args[0])));
                return true;
            }
        }
        if (!ctx.single_half_lockstep && ctx.is_half_local(id) && ctx.wave_mode == WaveMode::WorkgroupLockstep &&
            !ctx.is_quad_model && ctx.ir.wave == 64) {
            ctx.m.capability(spv::CapGroupNonUniform);
            uint32_t cl = 0;
            if (ctx.ir.is_const32(ins.args[1], cl)) {
                if ((cl & 31u) == 0u && subgroup_all_lanes_active(ctx, ins.block)) {
                    ctx.set_val(id, emit_broadcast_first_u32(ctx, ctx.val(ins.args[0])));
                    return true;
                }
                ctx.m.capability(spv::CapGroupNonUniformBallot);
                ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformBroadcast, u32,
                                         {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[0]), ctx.c32(cl & 31u)}));
                return true;
            }
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t sub_lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.val(ins.args[1]), ctx.c32(31));
            ctx.set_val(id, ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                                     {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[0]), sub_lane}));
            return true;
        }
        if (!check_xchg_safe(ctx, ins))
            return false;
        if (try_emit_xchg_batch(ctx, id, ins))
            return true;
        ctx.set_val(id, emit_read_lane_val(ctx, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    case Op::WriteLane: {
        // Unconditional write to one lane of dst VGPR (ignores exec; all other lanes keep old_dst).
        const uint32_t old_v = ctx.val(ins.args[0]);
        const uint32_t scalar_v = ctx.val(ins.args[1]);
        if (ctx.is_quad_model && ins.args[2] && ctx.ir.insts[ins.args[2]].op == Op::Const32) {
            const uint32_t c_lane = uint32_t(ctx.ir.insts[ins.args[2]].imm) & uint32_t(ctx.ir.wave - 1);
            if (c_lane >= 4) {
                const uint32_t pvar = quad_spill_var(ctx, id, c_lane);
                ctx.m.op0(spv::OpStore, {pvar, scalar_v});
                ctx.set_val(id, old_v);
                return true;
            }
        }
        const uint32_t target =
            ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.val(ins.args[2]), ctx.c32(uint32_t(ctx.ir.wave - 1)));
        const uint32_t my_lane = ctx.is_quad_model ? quad_corner(ctx) : ctx.lane_id();
        const uint32_t is_me = ctx.bin_op(spv::OpIEqual, b1, my_lane, target);
        ctx.set_val(id, ctx.sel(u32, is_me, scalar_v, old_v));
        return true;
    }
    case Op::Dpp16: {
        if (auto it = ctx.writer_cache.find("dpp_red_skip:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            ctx.writer_cache.erase(it);
            ctx.set_tuple(id, {ctx.c32(0), ctx.cbool(true)});
            return true;
        }
        // Tuple(U32 value, B1 write_ok); args[0] = src0 U32, args[1] = exec Mask.
        const uint32_t v = ctx.val(ins.args[0]);
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_own_lane(id)) {
            ctx.set_tuple(id, {v, ctx.cbool(true)});
            return true;
        }
        if (try_emit_dpp_reduction(ctx, id, ins))
            return true;
        const uint32_t ctrl = dpp16_ctrl(ins.imm);
        const bool bound = dpp16_bound_ctrl(ins.imm);
        const bool fi = dpp16_fi(ins.imm);
        const uint32_t rm = dpp16_row_mask(ins.imm);
        const uint32_t bm = dpp16_bank_mask(ins.imm);

        if (ctx.is_quad_model) {
            int src[4];
            dpp16_quad_sources(ctrl, src);
            if (src[0] == -2)
                return ctx.fail(Reason::unsupported_form, ins, "DPP16 control unsupported on gfx10");
            // A four-corner XOR permutation with readable sources needs only one swap.
            if (pixel_quad_masks_enabled(ctx) &&
                (fi || is_const_all_ones_mask(ctx.ir, ins.args[1]) || is_native_pixel_wqm_entry(ctx.ir, ins.args[1])) &&
                src[0] >= 0 && src[0] < 4 && src[1] == (1 ^ src[0]) && src[2] == (2 ^ src[0]) &&
                src[3] == (3 ^ src[0])) {
                const uint32_t value = src[0] ? quad_swap(ctx, v, uint32_t(src[0] - 1)) : v;
                ctx.set_tuple(id, {value, ctx.cbool((rm & bm & 1u) != 0)});
                return true;
            }
            const uint32_t eb = ctx.mask_lane_bit(ctx.val(ins.args[1]));
            const uint32_t eu = ctx.sel(u32, eb, ctx.c32(1), ctx.c32(0));
            uint32_t val[4], ok[4], bv[4] = {}, be[4] = {};
            for (int k = 0; k < 4; k++) {
                const int s = src[k];
                if (s >= 0 && s < 4) {
                    if (!bv[s]) {
                        bv[s] = quad_bcast(ctx, v, uint32_t(s));
                        be[s] = fi ? ctx.c32(1) : quad_bcast(ctx, eu, uint32_t(s));
                    }
                    val[k] = bv[s];
                    ok[k] = be[s];
                } else if (s >= 4 && s < 16 && (ins.flags & IF_QuadWwmIdentity)) {
                    // Valid lane past the quad inside a reduction (pass_quad): holds the identity and is active.
                    val[k] = quad_wwm_outside(ctx, id);
                    ok[k] = ctx.c32(1);
                } else {
                    val[k] = ctx.c32(0);
                    ok[k] = ctx.c32(0);
                }
            }
            const uint32_t value = by_corner(ctx, val, u32);
            const uint32_t good = ctx.bin_op(spv::OpINotEqual, b1, by_corner(ctx, ok, u32), ctx.c32(0));
            const bool rows = ((rm & 1u) != 0) && ((bm & 1u) != 0);
            if (bound) {
                ctx.set_tuple(id, {ctx.sel(u32, good, value, ctx.c32(0)), ctx.cbool(rows)});
            } else {
                ctx.set_tuple(id, {value, rows ? good : ctx.cbool(false)});
            }
            return true;
        }

        // Convergent / WorkgroupLockstep (all RDNA2 DPP16 controls stay within a 16-lane row -> zero Workgroup
        // barriers!).
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const bool all_on = fi || is_const_all_ones_mask(ctx.ir, ins.args[1]);
        int xor_mask = -1;
        if (ctrl == 0x140u)
            xor_mask = 15;
        else if (ctrl == 0x141u)
            xor_mask = 7;
        else if (ctrl >= 0x160u && ctrl <= 0x16fu)
            xor_mask = int(ctrl & 15u);
        else if (ctrl <= 0xffu) {
            const uint32_t k = ctrl & 3u;
            bool is_xor = true;
            for (uint32_t c = 0; c < 4u; c++)
                if (((ctrl >> (2u * c)) & 3u) != (c ^ k))
                    is_xor = false;
            if (is_xor)
                xor_mask = int(k);
        }

        uint32_t full_lane = 0, lane = 0, src_lane = 0, valid = 0, shuf = 0;
        auto need_lane = [&]() {
            if (!full_lane) {
                full_lane = ctx.lane_id();
                lane = ctx.bin_op(spv::OpBitwiseAnd, u32, full_lane, ctx.c32(31));
            }
        };
        // Opt-in VK_KHR_shader_subgroup_rotate (Vulkan 1.4): lower Dpp16 row_ror (0x121..0x12f, cluster 16) and
        // quad-perm rotate (cluster 4) to a single OpGroupNonUniformRotateKHR.
        int rot_delta = -1;
        uint32_t rot_cluster = 0;
        if (ctx.opts.caps.subgroup_rotate && xor_mask < 0) {
            if (ctrl >= 0x121u && ctrl <= 0x12fu) {
                rot_delta = int((16u - (ctrl & 15u)) & 15u);
                rot_cluster = 16u;
            } else if (ctrl <= 0xffu) {
                const uint32_t k = ctrl & 3u;
                bool is_rot = k != 0;
                for (uint32_t c = 0; c < 4u; c++)
                    if (((ctrl >> (2u * c)) & 3u) != ((c + k) & 3u))
                        is_rot = false;
                if (is_rot) {
                    rot_delta = int(k);
                    rot_cluster = 4u;
                }
            }
        }
        if (xor_mask >= 0) {
            shuf = (xor_mask == 0) ? v
                                   : ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32,
                                              {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(uint32_t(xor_mask))});
            if (!all_on) {
                need_lane();
                src_lane =
                    (xor_mask == 0) ? lane : ctx.bin_op(spv::OpBitwiseXor, u32, lane, ctx.c32(uint32_t(xor_mask)));
            }
        } else if (rot_delta >= 0) {
            ctx.m.capability(spv::CapGroupNonUniformRotateKHR);
            ctx.m.extension("SPV_KHR_subgroup_rotate");
            shuf = ctx.m.op(spv::OpGroupNonUniformRotateKHR, u32,
                            {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(uint32_t(rot_delta)), ctx.c32(rot_cluster)});
            if (!all_on) {
                need_lane();
                const uint32_t mask = rot_cluster - 1u;
                const uint32_t base = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~mask));
                const uint32_t idx =
                    ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpIAdd, u32, lane, ctx.c32(uint32_t(rot_delta))),
                               ctx.c32(mask));
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, base, idx);
            }
        } else {
            need_lane();
            const uint32_t row_base = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~15u));
            const uint32_t in_row = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(15));
            if (ctrl <= 0xffu) {
                const uint32_t qbase = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~3u));
                const uint32_t qidx = ctx.bin_op(spv::OpShiftLeftLogical, u32,
                                                 ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(3)), ctx.c32(1));
                const uint32_t qsel = ctx.bin_op(
                    spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpShiftRightLogical, u32, ctx.c32(ctrl), qidx), ctx.c32(3));
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, qbase, qsel);
            } else if (ctrl >= 0x101u && ctrl <= 0x10fu) {
                const uint32_t n = ctrl & 15u;
                const uint32_t s = ctx.bin_op(spv::OpIAdd, u32, in_row, ctx.c32(n));
                valid = ctx.bin_op(spv::OpULessThan, b1, s, ctx.c32(16));
                src_lane =
                    ctx.bin_op(spv::OpBitwiseOr, u32, row_base, ctx.bin_op(spv::OpBitwiseAnd, u32, s, ctx.c32(15)));
            } else if (ctrl >= 0x111u && ctrl <= 0x11fu) {
                const uint32_t n = ctrl & 15u;
                valid = ctx.bin_op(spv::OpUGreaterThanEqual, b1, in_row, ctx.c32(n));
                src_lane = ctx.bin_op(
                    spv::OpBitwiseOr, u32, row_base,
                    ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpISub, u32, in_row, ctx.c32(n)), ctx.c32(15)));
            } else if (ctrl >= 0x121u && ctrl <= 0x12fu) {
                const uint32_t n = ctrl & 15u;
                src_lane = ctx.bin_op(
                    spv::OpBitwiseOr, u32, row_base,
                    ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpISub, u32, in_row, ctx.c32(n)), ctx.c32(15)));
            } else if (ctrl >= 0x150u && ctrl <= 0x15fu) {
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, row_base, ctx.c32(ctrl & 15u));
            } else {
                return ctx.fail(Reason::unsupported_form, ins, "DPP16 control unsupported on gfx10");
            }
            shuf = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                            {ctx.c32(spv::ScopeSubgroup), v, to_half_shuf_lane(ctx, src_lane)});
        }

        uint32_t ok = 0;
        if (all_on) {
            ok = valid;
        } else {
            const uint32_t act = lane_active_in_half(ctx, exec_half_u32(ctx, ins.args[1]), src_lane);
            ok = valid ? ctx.bin_op(spv::OpLogicalAnd, b1, valid, act) : act;
        }

        uint32_t rb_ok = 0;
        if (rm != 0xfu) {
            need_lane();
            const uint32_t row = ctx.bin_op(spv::OpShiftRightLogical, u32, full_lane, ctx.c32(4));
            rb_ok = ctx.bin_op(spv::OpINotEqual, b1,
                               ctx.bin_op(spv::OpBitwiseAnd, u32,
                                          ctx.bin_op(spv::OpShiftRightLogical, u32, ctx.c32(rm), row), ctx.c32(1)),
                               ctx.c32(0));
        }
        if (bm != 0xfu) {
            need_lane();
            const uint32_t bank = ctx.bin_op(spv::OpBitwiseAnd, u32,
                                             ctx.bin_op(spv::OpShiftRightLogical, u32, lane, ctx.c32(2)), ctx.c32(3));
            const uint32_t bok =
                ctx.bin_op(spv::OpINotEqual, b1,
                           ctx.bin_op(spv::OpBitwiseAnd, u32,
                                      ctx.bin_op(spv::OpShiftRightLogical, u32, ctx.c32(bm), bank), ctx.c32(1)),
                           ctx.c32(0));
            rb_ok = rb_ok ? ctx.bin_op(spv::OpLogicalAnd, b1, rb_ok, bok) : bok;
        }

        if (bound) {
            const uint32_t out_v = ok ? ctx.sel(u32, ok, shuf, ctx.c32(0)) : shuf;
            const uint32_t out_w = rb_ok ? rb_ok : ctx.cbool(true);
            ctx.set_tuple(id, {out_v, out_w});
        } else {
            uint32_t out_w = ctx.cbool(true);
            if (ok && rb_ok)
                out_w = ctx.bin_op(spv::OpLogicalAnd, b1, ok, rb_ok);
            else if (ok)
                out_w = ok;
            else if (rb_ok)
                out_w = rb_ok;
            ctx.set_tuple(id, {shuf, out_w});
        }
        return true;
    }
    case Op::Dpp8: {
        if (auto it = ctx.writer_cache.find("dpp_red_skip:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            ctx.writer_cache.erase(it);
            ctx.set_val(id, ctx.c32(0));
            return true;
        }
        const uint32_t v = ctx.val(ins.args[0]);
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_own_lane(id)) {
            ctx.set_val(id, v);
            return true;
        }
        if (try_emit_dpp_reduction(ctx, id, ins))
            return true;
        const bool fi = dpp8_fi(ins.imm);
        if (ctx.is_quad_model) {
            const uint32_t eb = ctx.mask_lane_bit(ctx.val(ins.args[1]));
            const uint32_t eu = ctx.sel(u32, eb, ctx.c32(1), ctx.c32(0));
            uint32_t val[4], ok[4], bv[4] = {}, be[4] = {};
            for (int k = 0; k < 4; k++) {
                const uint32_t s = dpp8_sel(ins.imm, k);
                if (s < 4) {
                    if (!bv[s]) {
                        bv[s] = quad_bcast(ctx, v, s);
                        be[s] = fi ? ctx.c32(1) : quad_bcast(ctx, eu, s);
                    }
                    val[k] = bv[s];
                    ok[k] = be[s];
                } else if (ins.flags & IF_QuadWwmIdentity) {
                    // Lane 4..7 past the quad inside a reduction (pass_quad): holds the identity and is active.
                    val[k] = quad_wwm_outside(ctx, id);
                    ok[k] = ctx.c32(1);
                } else {
                    val[k] = ctx.c32(0);
                    ok[k] = ctx.c32(0);
                }
            }
            const uint32_t value = by_corner(ctx, val, u32);
            const uint32_t good = ctx.bin_op(spv::OpINotEqual, b1, by_corner(ctx, ok, u32), ctx.c32(0));
            ctx.set_val(id, ctx.sel(u32, good, value, ctx.c32(0)));
            return true;
        }
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const bool all_on = fi || is_const_all_ones_mask(ctx.ir, ins.args[1]);
        // Detect pure XOR (`l ^ k`) or masked-XOR (`(l & ~m) ^ k`, e.g. [2,2,0,0,6,6,4,4], [4,4,4,4,0,0,0,0],
        // broadcast).
        const uint32_t s0 = dpp8_sel(ins.imm, 0);
        bool is_xor = true;
        for (uint32_t l = 0; l < 8u; l++)
            if (dpp8_sel(ins.imm, int(l)) != (l ^ s0))
                is_xor = false;
        uint32_t src_lane = 0, shuf = 0;
        if (is_xor) {
            shuf = (s0 == 0u)
                       ? v
                       : ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32, {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(s0)});
            if (!all_on) {
                const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
                src_lane = (s0 == 0u) ? lane : ctx.bin_op(spv::OpBitwiseXor, u32, lane, ctx.c32(s0));
            }
        } else {
            const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
            int match_m = -1;
            for (uint32_t m = 1u; m <= 7u; m++) {
                bool ok_m = true;
                for (uint32_t l = 0; l < 8u; l++)
                    if (dpp8_sel(ins.imm, int(l)) != ((l & ~m) ^ s0)) {
                        ok_m = false;
                        break;
                    }
                if (ok_m) {
                    match_m = int(m);
                    break;
                }
            }
            if (match_m >= 0) {
                const uint32_t base = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~uint32_t(match_m)));
                src_lane = (s0 == 0u) ? base : ctx.bin_op(spv::OpBitwiseXor, u32, base, ctx.c32(s0));
            } else {
                uint32_t pack = 0;
                for (int k = 0; k < 8; k++)
                    pack |= (dpp8_sel(ins.imm, k) & 7u) << (4 * k);
                const uint32_t sh = ctx.bin_op(spv::OpShiftLeftLogical, u32,
                                               ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(7)), ctx.c32(2));
                const uint32_t sel_l = ctx.bin_op(
                    spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpShiftRightLogical, u32, ctx.c32(pack), sh), ctx.c32(7));
                src_lane =
                    ctx.bin_op(spv::OpBitwiseOr, u32, ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~7u)), sel_l);
            }
            shuf = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                            {ctx.c32(spv::ScopeSubgroup), v, to_half_shuf_lane(ctx, src_lane)});
        }
        if (all_on) {
            ctx.set_val(id, shuf);
        } else {
            const uint32_t act = lane_active_in_half(ctx, exec_half_u32(ctx, ins.args[1]), src_lane);
            ctx.set_val(id, ctx.sel(u32, act, shuf, ctx.c32(0)));
        }
        return true;
    }
    case Op::PermLaneX16: {
        if (auto it = ctx.writer_cache.find("dpp_red_skip:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            ctx.writer_cache.erase(it);
            ctx.set_val(id, ctx.c32(0));
            return true;
        }
        // args[0]=old_dst, args[1]=src0, args[2]=sel_lo, args[3]=sel_hi, extra[0]=exec (optional);
        // sub: 0=permlanex16 (opposite 16-lane row), 1=permlane16 (same 16-lane row); imm: opsel (bit0=fi,
        // bit1=bound_ctrl).
        if (ctx.wave_mode == WaveMode::Independent && ctx.is_own_lane(id)) {
            ctx.set_val(id, ctx.val(ins.args[1]));
            return true;
        }
        const bool fi = (ins.imm & 1u) != 0;
        const bool bound = ((ins.imm >> 1) & 1u) != 0;
        const uint32_t old_v = ctx.val(ins.args[0]);
        if (ctx.is_quad_model && ins.sub == 0) {
            // Opposite 16-lane row is past the 4-lane quad (never launched / inactive).
            if (ins.flags & IF_QuadWwmIdentity)
                ctx.set_val(id, quad_wwm_outside(ctx, id));
            else
                ctx.set_val(id, bound ? ctx.c32(0) : old_v);
            return true;
        }
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const ValueId exec_vid = !ins.extra.empty() ? ins.extra[0] : 0;
        const bool all_on = fi || is_const_all_ones_mask(ctx.ir, exec_vid);
        uint32_t c_slo = 0, c_shi = 0;
        const bool const_sel = ctx.ir.is_const32(ins.args[2], c_slo) && ctx.ir.is_const32(ins.args[3], c_shi);
        uint32_t src_lane = 0, shuf = 0;
        if (const_sel && c_slo == 0x76543210u && c_shi == 0xfedcba98u) {
            shuf = (ins.sub == 0) ? ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32,
                                             {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[1]), ctx.c32(16)})
                                  : ctx.val(ins.args[1]);
            if (!all_on) {
                const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
                src_lane = (ins.sub == 0) ? ctx.bin_op(spv::OpBitwiseXor, u32, lane, ctx.c32(16)) : lane;
            }
        } else {
            const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
            const uint32_t row_bit =
                (ins.sub == 0) ? ctx.bin_op(spv::OpBitwiseXor, u32,
                                            ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(16)), ctx.c32(16))
                               : ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(16));
            if (const_sel && c_slo == 0u && c_shi == 0u) {
                src_lane = row_bit;
            } else {
                const uint32_t in_row = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(15));
                const uint32_t s1 = ctx.val(ins.args[2]);
                const uint32_t s2 = ctx.val(ins.args[3]);
                const uint32_t sel_w = ctx.sel(u32, ctx.bin_op(spv::OpULessThan, b1, in_row, ctx.c32(8)), s1, s2);
                const uint32_t sh = ctx.bin_op(spv::OpShiftLeftLogical, u32,
                                               ctx.bin_op(spv::OpBitwiseAnd, u32, in_row, ctx.c32(7)), ctx.c32(2));
                const uint32_t nib = ctx.bin_op(spv::OpBitwiseAnd, u32,
                                                ctx.bin_op(spv::OpShiftRightLogical, u32, sel_w, sh), ctx.c32(15));
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, row_bit, nib);
            }
            shuf = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                            {ctx.c32(spv::ScopeSubgroup), ctx.val(ins.args[1]), to_half_shuf_lane(ctx, src_lane)});
        }
        if (all_on) {
            ctx.set_val(id, shuf);
            return true;
        }
        const uint32_t act = lane_active_in_half(ctx, exec_half_u32(ctx, exec_vid), src_lane);
        ctx.set_val(id, ctx.sel(u32, act, shuf, bound ? ctx.c32(0) : old_v));
        return true;
    }
    case Op::DsSwizzle: {
        if (auto it = ctx.writer_cache.find("dpp_red_skip:" + std::to_string(id)); it != ctx.writer_cache.end()) {
            ctx.writer_cache.erase(it);
            ctx.set_val(id, ctx.c32(0));
            return true;
        }
        // RDNA2 ds_swizzle_b32 within a 32-lane half (args[0]=src, args[1]=exec optional, imm=offset16).
        const uint32_t off = uint32_t(ins.imm & 0xffffu);
        const uint32_t v = ctx.val(ins.args[0]);
        if (try_emit_dpp_reduction(ctx, id, ins))
            return true;
        if (ctx.is_quad_model) {
            int src[4];
            for (int c = 0; c < 4; c++) {
                if (off & 0x8000u)
                    src[c] = int((off >> (2 * c)) & 3u);
                else
                    src[c] = ((c & int(off & 31u)) | int((off >> 5) & 31u)) ^ int((off >> 10) & 31u);
            }
            // Select 0 for inactive source lanes before broadcasting (one broadcast per unique corner instead of two;
            // A-hot H1).
            const bool all_on = !ins.args[1] || is_native_pixel_wqm_entry(ctx.ir, ins.args[1]);
            const uint32_t mv = all_on ? v : ctx.sel(u32, ctx.mask_lane_bit(ctx.val(ins.args[1])), v, ctx.c32(0));
            uint32_t val[4], at[4] = {};
            for (int k = 0; k < 4; k++) {
                const int s = src[k];
                if (s < 4) {
                    if (!at[s])
                        at[s] = quad_bcast(ctx, mv, uint32_t(s));
                    val[k] = at[s];
                } else {
                    val[k] = (ins.flags & IF_QuadWwmIdentity) ? quad_wwm_outside(ctx, id) : ctx.c32(0);
                }
            }
            ctx.set_val(id, by_corner(ctx, val, u32));
            return true;
        }
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const bool all_on = is_const_all_ones_mask(ctx.ir, ins.args[1]);
        int xor_mask = -1;
        if (off & 0x8000u) {
            const uint32_t k = off & 3u;
            bool is_xor = true;
            for (uint32_t c = 0; c < 4u; c++)
                if (((off >> (2u * c)) & 3u) != (c ^ k))
                    is_xor = false;
            if (is_xor)
                xor_mask = int(k);
        } else if ((off & 0x1fu) == 0x1fu && ((off >> 5u) & 0x1fu) == 0u) {
            xor_mask = int((off >> 10u) & 0x1fu);
        }
        int rot_quad = -1;
        if (ctx.opts.caps.subgroup_rotate && xor_mask < 0 && (off & 0x8000u)) {
            const uint32_t k = off & 3u;
            bool is_rot = k != 0;
            for (uint32_t c = 0; c < 4u; c++)
                if (((off >> (2u * c)) & 3u) != ((c + k) & 3u))
                    is_rot = false;
            if (is_rot)
                rot_quad = int(k);
        }
        uint32_t src_lane = 0, shuf = 0;
        if (xor_mask >= 0) {
            shuf = (xor_mask == 0) ? v
                                   : ctx.m.op(spv::OpGroupNonUniformShuffleXor, u32,
                                              {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(uint32_t(xor_mask))});
            if (!all_on) {
                const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
                src_lane =
                    (xor_mask == 0) ? lane : ctx.bin_op(spv::OpBitwiseXor, u32, lane, ctx.c32(uint32_t(xor_mask)));
            }
        } else if (rot_quad >= 0) {
            ctx.m.capability(spv::CapGroupNonUniformRotateKHR);
            ctx.m.extension("SPV_KHR_subgroup_rotate");
            shuf = ctx.m.op(spv::OpGroupNonUniformRotateKHR, u32,
                            {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(uint32_t(rot_quad)), ctx.c32(4)});
            if (!all_on) {
                const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
                const uint32_t qbase = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~3u));
                const uint32_t qidx =
                    ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpIAdd, u32, lane, ctx.c32(uint32_t(rot_quad))),
                               ctx.c32(3));
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, qbase, qidx);
            }
        } else {
            const uint32_t lane = ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31));
            src_lane = lane;
            if (off & 0x8000u) {
                const uint32_t qbase = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(~3u));
                const uint32_t qidx = ctx.bin_op(spv::OpShiftLeftLogical, u32,
                                                 ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(3)), ctx.c32(1));
                const uint32_t qsel = ctx.bin_op(
                    spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpShiftRightLogical, u32, ctx.c32(off), qidx), ctx.c32(3));
                src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, qbase, qsel);
            } else {
                const uint32_t andm = off & 0x1fu;
                const uint32_t orm = (off >> 5) & 0x1fu;
                const uint32_t xorm = (off >> 10) & 0x1fu;
                if (andm != 0x1fu)
                    src_lane = ctx.bin_op(spv::OpBitwiseAnd, u32, src_lane, ctx.c32(andm));
                if (orm != 0)
                    src_lane = ctx.bin_op(spv::OpBitwiseOr, u32, src_lane, ctx.c32(orm));
                if (xorm != 0)
                    src_lane = ctx.bin_op(spv::OpBitwiseXor, u32, src_lane, ctx.c32(xorm));
            }
            shuf = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                            {ctx.c32(spv::ScopeSubgroup), v, to_half_shuf_lane(ctx, src_lane)});
        }
        if (all_on) {
            ctx.set_val(id, shuf);
        } else {
            const uint32_t act = lane_active_in_half(ctx, exec_half_u32(ctx, ins.args[1]), src_lane);
            ctx.set_val(id, ctx.sel(u32, act, shuf, ctx.c32(0)));
        }
        return true;
    }
    case Op::DsBpermute: {
        // RDNA2 ds_bpermute_b32 within a 32-lane half (args[0]=addr, args[1]=data, args[2]=exec optional,
        // imm=offset16).
        if (ctx.is_quad_model)
            return ctx.fail(Reason::unsupported_form, ins, "ds_bpermute unsupported in pixel quad model");
        const uint32_t addr = ctx.val(ins.args[0]);
        const uint32_t data = ctx.val(ins.args[1]);
        const uint32_t off = uint32_t(ins.imm & 0xffffu);
        const uint32_t sum = off ? ctx.bin_op(spv::OpIAdd, u32, addr, ctx.c32(off)) : addr;
        const uint32_t src_lane =
            ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpShiftRightLogical, u32, sum, ctx.c32(2)), ctx.c32(31));
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformShuffle);
        const uint32_t shuf = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                                       {ctx.c32(spv::ScopeSubgroup), data, to_half_shuf_lane(ctx, src_lane)});
        if (is_const_all_ones_mask(ctx.ir, ins.args[2])) {
            ctx.set_val(id, shuf);
        } else {
            const uint32_t act = lane_active_in_half(ctx, exec_half_u32(ctx, ins.args[2]), src_lane);
            ctx.set_val(id, ctx.sel(u32, act, shuf, ctx.c32(0)));
        }
        return true;
    }
    case Op::WorkgroupAny: {
        // S-5: WorkgroupAny synchronises subgroups across the workgroup; refuse in Independent mode or non-GU blocks.
        if (ctx.wave_mode == WaveMode::Independent)
            return ctx.fail(Reason::unsupported_construct, ins, "workgroup_any in independent wave mode");
        if (ins.block < ctx.ir.blocks.size() && !ctx.ir.blocks[ins.block].group_uniform)
            return ctx.fail(Reason::unsupported_construct, ins, "workgroup_any outside group-uniform control flow");
        // OR reduction across every invocation in the workgroup (lockstep loop latch / region vote).
        // Atomic-free double-buffered per-subgroup slots sh[(g & 1) * n_sg + sg_id] with a single
        // Workgroup barrier per vote (measured 4.0x faster than 3-barrier atomicOr on RTX 5080).
        const uint32_t cond = ctx.val(ins.args[0]);
        ctx.m.capability(spv::CapGroupNonUniform);
        ctx.m.capability(spv::CapGroupNonUniformVote);
        const uint32_t sg_any = ctx.m.op(spv::OpGroupNonUniformAny, b1, {ctx.c32(spv::ScopeSubgroup), cond});
        const uint32_t W = uint32_t(ctx.ir.wave);
        const uint32_t raw_thr = std::max(1u, ctx.ir.group[0] * ctx.ir.group[1] * ctx.ir.group[2]);
        const uint32_t local_thr =
            ctx.ir.compute_shell
                ? W
                : (ctx.ir.stage == Stage::mesh
                       ? ctx.mesh_workgroup_size
                       : (ctx.wave_mode != WaveMode::Independent ? ((raw_thr + W - 1u) / W) * W : raw_thr));
        const uint32_t sg_size = ctx.wave_mode == WaveMode::WorkgroupLockstep
                                     ? 32u
                                     : (ctx.wave_mode == WaveMode::SubgroupConvergent
                                            ? W
                                            : (ctx.opts.target_subgroup_size ? ctx.opts.target_subgroup_size : 32u));
        const uint32_t n_sg = std::max(1u, (local_thr + sg_size - 1u) / sg_size);
        if ((ctx.wave_mode == WaveMode::SubgroupConvergent && n_sg == 1u) || ctx.single_half_lockstep) {
            ctx.set_val(id, sg_any);
            return true;
        }
        if (!check_xchg_safe(ctx, ins))
            return false;

        // Dedicated double-buffered Workgroup scratch u32[2 * n_sg] (separate from v_xchg so dropping the
        // trailing barrier cannot race with a subsequent cross-half ballot/readlane on v_xchg).
        uint32_t arr = 0;
        if (auto it = ctx.writer_cache.find("wg_any_arr"); it != ctx.writer_cache.end()) {
            arr = it->second;
        } else {
            arr = ctx.add_workgroup_var(ctx.m.t_array_plain(u32, 2u * n_sg));
            ctx.writer_cache["wg_any_arr"] = arr;
            ctx.writer_cache["wg_any_bytes"] += 2u * n_sg * 4u;
        }
        // Per-invocation lockstep vote counter, initialized to 0 (Private without initializer is undef on NVIDIA).
        uint32_t g_var = 0;
        if (auto it = ctx.writer_cache.find("wg_any_gen"); it != ctx.writer_cache.end()) {
            g_var = it->second;
        } else {
            const uint32_t pty = ctx.m.t_ptr(spv::Private, u32);
            const uint32_t c0 = ctx.c32(0);
            g_var = ctx.m.id();
            spv::Module::put(ctx.m.globals, spv::OpVariable, {pty, g_var, spv::Private, c0});
            ctx.interface.push_back(g_var);
            ctx.writer_cache["wg_any_gen"] = g_var;
        }
        // Hardware SubgroupId built-in (0 .. n_sg - 1 under full_subgroups + required_subgroup_size).
        uint32_t sg_id_var = 0;
        if (auto it = ctx.writer_cache.find("wg_any_sg_id"); it != ctx.writer_cache.end()) {
            sg_id_var = it->second;
        } else {
            sg_id_var = ctx.m.variable(ctx.m.t_ptr(spv::Input, u32), spv::Input);
            ctx.m.decorate(sg_id_var, spv::DecBuiltIn, {spv::BuiltInSubgroupId});
            ctx.interface.push_back(sg_id_var);
            ctx.writer_cache["wg_any_sg_id"] = sg_id_var;
        }

        // Phase 1: pick bank (g & 1), advance counter, and have each subgroup's elected lane write 0 or 1
        // to its own slot sh[base + sg_id] (zero shared atomics).
        const uint32_t g = ctx.m.op(spv::OpLoad, u32, {g_var});
        const uint32_t bank = ctx.bin_op(spv::OpBitwiseAnd, u32, g, ctx.c32(1));
        ctx.m.op0(spv::OpStore, {g_var, ctx.bin_op(spv::OpIAdd, u32, g, ctx.c32(1))});
        const uint32_t base =
            ctx.sel(u32, ctx.bin_op(spv::OpINotEqual, b1, bank, ctx.c32(0)), ctx.c32(n_sg), ctx.c32(0));

        const uint32_t p_wg_u32 = ctx.m.t_ptr(spv::Workgroup, u32);
        const uint32_t elect = ctx.m.op(spv::OpGroupNonUniformElect, b1, {ctx.c32(spv::ScopeSubgroup)});
        const uint32_t sg_id = ctx.m.op(spv::OpLoad, u32, {sg_id_var});
        const uint32_t my_slot =
            ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, ctx.bin_op(spv::OpIAdd, u32, base, sg_id)});
        const uint32_t my_val = ctx.sel(u32, sg_any, ctx.c32(1), ctx.c32(0));
        {
            const uint32_t tl = ctx.m.id(), ml = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {ml, 0});
            ctx.m.op0(spv::OpBranchConditional, {elect, tl, ml});
            ctx.m.label(tl);
            ctx.wg_store_u32(my_slot, my_val);
            ctx.m.op0(spv::OpBranch, {ml});
            ctx.m.label(ml);
        }

        // Single Workgroup barrier: publishes bank (g & 1) and guarantees every earlier read of bank
        // ((g - 1) & 1) has completed before the next vote reuses that bank.
        ctx.emit_xchg_barrier();

        // Phase 2: atomic-free OR across all n_sg slots in bank `base`.
        // When n_sg <= sg_size (every workgroup up to 1024 threads at sg32 or 4096 at sg64), each lane loads ONE
        // slot sh[base + min(SubgroupLocalInvocationId, n_sg - 1)] and reduces across the subgroup via
        // OpGroupNonUniformAny (1 LDS load + 1 subgroup vote instead of n_sg loads or a loop).
        uint32_t res = 0;
        if (n_sg <= sg_size) {
            uint32_t sg_lane_var = 0;
            if (auto it = ctx.writer_cache.find("wg_any_sg_lane"); it != ctx.writer_cache.end()) {
                sg_lane_var = it->second;
            } else {
                sg_lane_var = ctx.m.variable(ctx.m.t_ptr(spv::Input, u32), spv::Input);
                ctx.m.decorate(sg_lane_var, spv::DecBuiltIn, {spv::BuiltInSubgroupLocalInvocationId});
                ctx.interface.push_back(sg_lane_var);
                ctx.writer_cache["wg_any_sg_lane"] = sg_lane_var;
            }
            const uint32_t sg_lane = ctx.m.op(spv::OpLoad, u32, {sg_lane_var});
            const uint32_t last = ctx.c32(n_sg - 1u);
            const uint32_t slot_off = ctx.sel(u32, ctx.bin_op(spv::OpULessThan, b1, sg_lane, last), sg_lane, last);
            const uint32_t idx = ctx.bin_op(spv::OpIAdd, u32, base, slot_off);
            const uint32_t w = ctx.wg_load_u32(ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, idx}));
            const uint32_t w_nz = ctx.bin_op(spv::OpINotEqual, b1, w, ctx.c32(0));
            res = ctx.m.op(spv::OpGroupNonUniformAny, b1, {ctx.c32(spv::ScopeSubgroup), w_nz});
        } else {
            uint32_t v_i = 0, v_acc = 0;
            if (auto it = ctx.writer_cache.find("wg_any_i"); it != ctx.writer_cache.end()) {
                v_i = it->second;
                v_acc = ctx.writer_cache["wg_any_acc"];
            } else {
                v_i = ctx.add_func_var(u32);
                v_acc = ctx.add_func_var(u32);
                ctx.writer_cache["wg_any_i"] = v_i;
                ctx.writer_cache["wg_any_acc"] = v_acc;
            }
            ctx.m.op0(spv::OpStore, {v_i, ctx.c32(0)});
            ctx.m.op0(spv::OpStore, {v_acc, ctx.c32(0)});
            const uint32_t hdr = ctx.m.id(), body = ctx.m.id(), cont = ctx.m.id(), merge = ctx.m.id();
            ctx.m.op0(spv::OpBranch, {hdr});
            ctx.m.label(hdr);
            const uint32_t cur_i = ctx.m.op(spv::OpLoad, u32, {v_i});
            const uint32_t more = ctx.bin_op(spv::OpULessThan, b1, cur_i, ctx.c32(n_sg));
            ctx.m.op0(spv::OpLoopMerge, {merge, cont, 0});
            ctx.m.op0(spv::OpBranchConditional, {more, body, merge});
            ctx.m.label(body);
            const uint32_t idx = ctx.bin_op(spv::OpIAdd, u32, base, cur_i);
            const uint32_t w = ctx.wg_load_u32(ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, idx}));
            const uint32_t prev_acc = ctx.m.op(spv::OpLoad, u32, {v_acc});
            ctx.m.op0(spv::OpStore, {v_acc, ctx.bin_op(spv::OpBitwiseOr, u32, prev_acc, w)});
            ctx.m.op0(spv::OpBranch, {cont});
            ctx.m.label(cont);
            ctx.m.op0(spv::OpStore, {v_i, ctx.bin_op(spv::OpIAdd, u32, cur_i, ctx.c32(1))});
            ctx.m.op0(spv::OpBranch, {hdr});
            ctx.m.label(merge);
            const uint32_t acc = ctx.m.op(spv::OpLoad, u32, {v_acc});
            res = ctx.bin_op(spv::OpINotEqual, b1, acc, ctx.c32(0));
        }
        ctx.cur_gen++;
        ctx.set_val(id, res);
        return true;
    }
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
