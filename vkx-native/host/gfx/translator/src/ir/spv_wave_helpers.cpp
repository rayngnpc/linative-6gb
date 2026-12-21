// Quad-model helpers, mask/exec predicates, and SpvEmitCtx wave/xchg utilities for spv_wave.
#include "spv_wave_internal.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <unordered_set>

namespace xlat::ir::wave_detail {

// MBCNT counts set bits in the selected 32-bit word below this invocation's console lane.
uint32_t emit_mbcnt(SpvEmitCtx& ctx, const IrInst& ins, uint32_t mask, uint32_t acc) {
    const bool hi = ins.op == Op::MbcntHi;
    if (hi && ctx.ir.wave == 32)
        return acc;
    const uint32_t u32 = ctx.t_u32, lane = ctx.lane_id();
    uint32_t word = 0, count;
    if (ctx.ir.is_const32(ins.args[0], word) && word == ~0u) {
        const uint32_t low_count = ctx.ir.wave == 32 ? lane : ctx.glsl(G_UMin, u32, {lane, ctx.c32(32)});
        count = hi ? ctx.bin_op(spv::OpISub, u32, lane, low_count) : low_count;
    } else {
        const uint32_t bit = ctx.bin_op(spv::OpBitwiseAnd, u32, lane, ctx.c32(31));
        const uint32_t one_hot = ctx.bin_op(spv::OpShiftLeftLogical, u32, ctx.c32(1), bit);
        uint32_t prefix = ctx.bin_op(spv::OpISub, u32, one_hot, ctx.c32(1));
        if (ctx.ir.wave == 64) {
            const uint32_t in_low_half = ctx.bin_op(spv::OpULessThan, ctx.t_bool, lane, ctx.c32(32));
            prefix =
                hi ? ctx.sel(u32, in_low_half, ctx.c32(0), prefix) : ctx.sel(u32, in_low_half, prefix, ctx.c32(~0u));
        }
        count = ctx.un_op(spv::OpBitCount, u32, ctx.bin_op(spv::OpBitwiseAnd, u32, mask, prefix));
    }
    return ctx.bin_op(spv::OpIAdd, u32, count, acc);
}

bool is_const_all_ones_mask(const IrModule& ir, ValueId v) {
    if (!v)
        return true;
    v = pred::strip_copy(ir, v);
    bool all1 = false;
    return v && ir.is_const_mask(v, all1) && all1;
}

bool is_mask_entry_val(const IrModule& ir, ValueId v) {
    v = pred::strip_copy(ir, v);
    return v && v < ir.insts.size() && ir.insts[v].op == Op::MaskEntry;
}

bool is_full_subgroup_stage(const SpvEmitCtx& ctx) {
    return !ctx.is_quad_model && ctx.wave_mode != WaveMode::Independent &&
           (ctx.ir.stage == Stage::compute || ctx.ir.stage == Stage::mesh || ctx.ir.compute_shell);
}

bool is_full_wave_mask_entry(const SpvEmitCtx& ctx, ValueId v) {
    if (ctx.ir.compute_shell || !is_mask_entry_val(ctx.ir, v))
        return false;
    if (ctx.ir.stage == Stage::mesh)
        return true;
    if (ctx.ir.stage == Stage::compute) {
        const uint32_t thr = ctx.ir.group[0] * ctx.ir.group[1] * ctx.ir.group[2];
        const uint32_t w = ctx.single_half_lockstep ? 32u : uint32_t(ctx.ir.wave);
        return thr > 0 && (thr % w) == 0;
    }
    return false;
}

// True iff MaskEntry is guaranteed to elect lane 0 of this subgroup (either bit 0 of this subgroup is set, or the
// entire subgroup half is 0 in half-local compute, where ReadFirstLane also elects lane 0 of the half).
bool is_lane0_mask_entry(const SpvEmitCtx& ctx, ValueId v) {
    if (ctx.ir.compute_shell || !is_mask_entry_val(ctx.ir, v))
        return false;
    return ctx.ir.stage == Stage::compute || ctx.ir.stage == Stage::mesh;
}

uint32_t emit_broadcast_first_u32(SpvEmitCtx& ctx, uint32_t src_u32) {
    ctx.m.capability(spv::CapGroupNonUniform);
    ctx.m.capability(spv::CapGroupNonUniformBallot);
    return ctx.m.op(spv::OpGroupNonUniformBroadcastFirst, ctx.t_u32, {ctx.c32(spv::ScopeSubgroup), src_u32});
}

// Quad-model helpers (Stage::pixel with ctx.is_quad_model == true: 4-lane quad waves via OpGroupNonUniformQuad*).
void quad_caps(SpvEmitCtx& ctx) {
    ctx.m.capability(spv::CapGroupNonUniform);
    ctx.m.capability(spv::CapGroupNonUniformQuad);
}

uint32_t quad_corner(SpvEmitCtx& ctx) {
    if (ctx.v_lane)
        return ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, ctx.lane_id(), ctx.c32(3));
    // Native pixel shell has no v_lane; use BuiltIn SubgroupLocalInvocationId & 3 (matches src/emit/quad.cpp).
    uint32_t sg_var = 0;
    if (auto it = ctx.writer_cache.find("sg_local_id"); it != ctx.writer_cache.end()) {
        sg_var = it->second;
    } else {
        ctx.m.capability(spv::CapGroupNonUniform);
        sg_var = ctx.m.variable(ctx.m.t_ptr(spv::Input, ctx.t_u32), spv::Input);
        ctx.m.decorate(sg_var, spv::DecBuiltIn, {41u /* SubgroupLocalInvocationId */});
        ctx.m.decorate(sg_var, spv::DecFlat);
        ctx.interface.push_back(sg_var);
        ctx.writer_cache["sg_local_id"] = sg_var;
    }
    const uint32_t sg_id = ctx.m.op(spv::OpLoad, ctx.t_u32, {sg_var});
    return ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, sg_id, ctx.c32(3));
}

uint32_t quad_wwm_outside(SpvEmitCtx& ctx, ValueId id) {
    if (auto it = ctx.ir.quad_outside_identity.find(id); it != ctx.ir.quad_outside_identity.end())
        return ctx.c32(it->second);
    return ctx.c32(0);
}

uint32_t quad_bcast(SpvEmitCtx& ctx, uint32_t v, uint32_t corner) {
    quad_caps(ctx);
    return ctx.m.op(spv::OpGroupNonUniformQuadBroadcast, ctx.t_u32, {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(corner)});
}

uint32_t quad_swap(SpvEmitCtx& ctx, uint32_t v, uint32_t dir) {
    quad_caps(ctx);
    return ctx.m.op(spv::OpGroupNonUniformQuadSwap, ctx.t_u32, {ctx.c32(spv::ScopeSubgroup), v, ctx.c32(dir)});
}

bool pixel_quad_masks_enabled(const SpvEmitCtx& ctx) {
    return ctx.is_quad_model && !ctx.ir.compute_shell;
}

// In Independent pixel mode each mask is one bit per lane. With zero bits outside
// the quad, MaskAny(M) equals this quad's WQM(M) on both edges of the vote.
std::optional<bool> wqm_on_quad_vote_edge(const IrModule& ir, const IrInst& wqm) {
    const IrBlock& block = ir.blocks[wqm.block];
    if (!wqm.block || block.dead || block.preds.size() != 1)
        return {};
    const BlockId pred_block = block.preds.front();
    const IrInst& term = ir.insts[ir.blocks[pred_block].term];
    if (ir.blocks[pred_block].dead || term.op != Op::CondBranch || (term.flags & IF_ExecBranchLifted))
        return {};
    const bool taken = cbranch_taken(term.imm) == wqm.block;
    if (taken == (cbranch_fall(term.imm) == wqm.block))
        return {};
    const ValueId cond = pred::strip_copy(ir, term.args[0]);
    const ValueId negated = pred::peel_b1_not(ir, cond);
    const IrInst& vote = ir.insts[negated ? negated : cond];
    if (vote.op != Op::MaskAny || vote.block != pred_block || !(vote.flags & IF_QuadOutsideZero) ||
        (vote.flags & (IF_PerLane | IF_QuadOutsideOne)) ||
        pred::strip_copy(ir, vote.args[0]) != pred::strip_copy(ir, wqm.args[0]))
        return {};
    return taken != bool(negated);
}

uint32_t quad_any_b1(SpvEmitCtx& ctx, uint32_t b) {
    if (pixel_quad_masks_enabled(ctx)) {
        quad_caps(ctx); // The pixel shell enables full quads and QuadControlKHR.
        return ctx.m.op(spv::OpGroupNonUniformQuadAnyKHR, ctx.t_bool, {b});
    }
    const uint32_t u = ctx.sel(ctx.t_u32, b, ctx.c32(1), ctx.c32(0));
    const uint32_t r =
        ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, u, quad_swap(ctx, u, 0)),
                   ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, quad_swap(ctx, u, 1), quad_swap(ctx, u, 2)));
    return ctx.bin_op(spv::OpINotEqual, ctx.t_bool, r, ctx.c32(0));
}

uint32_t by_corner(SpvEmitCtx& ctx, const uint32_t v[4], uint32_t ty) {
    if (v[0] == v[1] && v[1] == v[2] && v[2] == v[3])
        return v[0];
    const uint32_t q = quad_corner(ctx);
    const uint32_t lo = ctx.sel(ty, ctx.bin_op(spv::OpIEqual, ctx.t_bool, q, ctx.c32(0)), v[0], v[1]);
    const uint32_t hi = ctx.sel(ty, ctx.bin_op(spv::OpIEqual, ctx.t_bool, q, ctx.c32(2)), v[2], v[3]);
    return ctx.sel(ty, ctx.bin_op(spv::OpULessThan, ctx.t_bool, q, ctx.c32(2)), lo, hi);
}

uint32_t quad_ballot_u32(SpvEmitCtx& ctx, uint32_t b) {
    const uint32_t u = ctx.sel(ctx.t_u32, b, ctx.c32(1), ctx.c32(0));
    uint32_t r = quad_bcast(ctx, u, 0);
    for (uint32_t k = 1; k < 4; k++) {
        r = ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, r,
                       ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, quad_bcast(ctx, u, k), ctx.c32(k)));
    }
    return r;
}

uint32_t quad_read_dyn(SpvEmitCtx& ctx, uint32_t v, uint32_t lane_u32) {
    const uint32_t at = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, lane_u32, ctx.c32(3));
    uint32_t per[4];
    for (uint32_t k = 0; k < 4; k++)
        per[k] = quad_bcast(ctx, v, k);
    const uint32_t lo = ctx.sel(ctx.t_u32, ctx.bin_op(spv::OpIEqual, ctx.t_bool, at, ctx.c32(0)), per[0], per[1]);
    const uint32_t hi = ctx.sel(ctx.t_u32, ctx.bin_op(spv::OpIEqual, ctx.t_bool, at, ctx.c32(2)), per[2], per[3]);
    return ctx.sel(ctx.t_u32, ctx.bin_op(spv::OpULessThan, ctx.t_bool, at, ctx.c32(2)), lo, hi);
}

// Per-invocation Private spill variable for pixel quad-model WriteLane/ReadLane at constant lanes >= 4 (outside the
// 4-lane quad, used for SGPR spills; matches src/emit/quad.cpp spill_var). SSA versions of the same VGPR are linked
// via union-find across WriteLane(old_v), LaneSelect(old_v), Copy, and Phi so spills survive across VALU ops & CFG.
uint32_t quad_spill_var(SpvEmitCtx& ctx, ValueId vgpr_val, uint32_t lane) {
    auto& uf = ctx.writer_vec_cache["quad_spill_uf"];
    const size_t ni = ctx.ir.insts.size();
    if (uf.size() != ni) {
        uf.resize(ni);
        for (size_t i = 0; i < ni; i++)
            uf[i] = uint32_t(i);
        auto find = [&](uint32_t x) -> uint32_t {
            while (x < ni && uf[x] != x) {
                uf[x] = uf[uf[x]];
                x = uf[x];
            }
            return x;
        };
        auto unite = [&](ValueId a, ValueId b) {
            if (!a || !b || a >= ni || b >= ni)
                return;
            const uint32_t ra = find(a), rb = find(b);
            if (ra != rb)
                uf[std::max(ra, rb)] = std::min(ra, rb);
        };
        for (BlockId b : ctx.ir.rpo) {
            const IrBlock& B = ctx.ir.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                const IrInst& ins = ctx.ir.insts[pid];
                if ((ins.flags & IF_Dead) || ins.ty != Ty::U32)
                    continue;
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    unite(pid, ins.extra[k]);
            }
            for (ValueId id : B.body) {
                const IrInst& ins = ctx.ir.insts[id];
                if ((ins.flags & IF_Dead) || ins.ty != Ty::U32)
                    continue;
                if (ins.op == Op::WriteLane || ins.op == Op::Copy)
                    unite(id, ins.args[0]);
                else if (ins.op == Op::LaneSelect)
                    unite(id, ins.args[2]); // args[2] is old_v of the SAME VGPR (inactive lanes >= 4 untouched)
            }
        }
        for (size_t i = 0; i < ni; i++)
            uf[i] = find(uint32_t(i));
    }
    const uint32_t root = (vgpr_val < ni) ? uf[vgpr_val] : vgpr_val;
    const std::string key = "qs:" + std::to_string(root) + ":" + std::to_string(lane);
    if (auto it = ctx.writer_cache.find(key); it != ctx.writer_cache.end())
        return it->second;
    const uint32_t v = ctx.m.id();
    spv::Module::put(ctx.m.globals, spv::OpVariable,
                     {ctx.m.t_ptr(spv::Private, ctx.t_u32), v, spv::Private, ctx.c32(0)});
    ctx.interface.push_back(v);
    ctx.writer_cache[key] = v;
    return v;
}

// Compute the 32-bit exec mask for this lane's 32-lane half (for intra-32-lane ops: DPP16, DPP8, PermLaneX16,
// DsSwizzle, DsBpermute). If `exec_vid == 0`, assumes all 32 lanes in the half are active.
uint32_t exec_half_u32(SpvEmitCtx& ctx, ValueId exec_vid) {
    if (!exec_vid)
        return ctx.c32(~0u);
    const uint32_t ev = ctx.val(exec_vid);
    if (ctx.wave_mode == WaveMode::Independent)
        return ctx.sel(ctx.t_u32, ev, ctx.c32(~0u), ctx.c32(0));
    if (ctx.ir.wave == 32)
        return ev;
    const uint32_t lo = ctx.mask_lo(ev);
    if (ctx.single_half_lockstep)
        return lo;
    const uint32_t hi = ctx.mask_hi(ev);
    const uint32_t in_hi =
        (ctx.wave_mode == WaveMode::WorkgroupLockstep && ctx.v_wave_half)
            ? ctx.bin_op(spv::OpINotEqual, ctx.t_bool, ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_wave_half}), ctx.c32(0))
            : ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, ctx.lane_id(), ctx.c32(32));
    return ctx.sel(ctx.t_u32, in_hi, hi, lo);
}

// Map a 0..31 lane index within the current 32-lane half to the Vulkan subgroup shuffle index.
uint32_t to_half_shuf_lane(SpvEmitCtx& ctx, uint32_t sl_0_31) {
    if (ctx.ir.wave == 64 && ctx.wave_mode == WaveMode::SubgroupConvergent) {
        const uint32_t half_base = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, ctx.lane_id(), ctx.c32(~31u));
        return ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, half_base, sl_0_31);
    }
    return sl_0_31;
}

uint32_t lane_active_in_half(SpvEmitCtx& ctx, uint32_t exec_half, uint32_t sl_0_31) {
    const uint32_t bit = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                    ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, exec_half, sl_0_31), ctx.c32(1));
    return ctx.bin_op(spv::OpINotEqual, ctx.t_bool, bit, ctx.c32(0));
}

// Read `src_u32` from console lane `lane_u32 & (wave - 1)` across the active WaveMode.
uint32_t emit_read_lane_val(SpvEmitCtx& ctx, uint32_t src_u32, uint32_t lane_u32) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t b1 = ctx.t_bool;
    if (ctx.is_quad_model)
        return quad_read_dyn(ctx, src_u32, lane_u32);
    if (ctx.wave_mode == WaveMode::Independent)
        return src_u32;
    ctx.m.capability(spv::CapGroupNonUniform);
    ctx.m.capability(spv::CapGroupNonUniformShuffle);
    if (ctx.wave_mode == WaveMode::SubgroupConvergent || ctx.single_half_lockstep) {
        const uint32_t mask = ctx.single_half_lockstep ? 31u : uint32_t(ctx.ir.wave - 1);
        const uint32_t idx = ctx.bin_op(spv::OpBitwiseAnd, u32, lane_u32, ctx.c32(mask));
        return ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src_u32, idx});
    }
    // WaveMode::WorkgroupLockstep (wave64 on 2x32 subgroups): shuffle inside half, then exchange via v_xchg.
    const uint32_t sub_lane = ctx.bin_op(spv::OpBitwiseAnd, u32, lane_u32, ctx.c32(31));
    const uint32_t shuf =
        ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src_u32, sub_lane});
    const uint32_t want_hi =
        ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.bin_op(spv::OpShiftRightLogical, u32, lane_u32, ctx.c32(5)), ctx.c32(1));
    const uint32_t my_half = ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_half});
    const uint32_t is_sg0 =
        ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31)), ctx.c32(0));
    const uint32_t writer = ctx.bin_op(spv::OpLogicalAnd, b1, is_sg0, ctx.bin_op(spv::OpIEqual, b1, my_half, want_hi));
    const uint32_t arr = ctx.ensure_xchg();
    const uint32_t wbase = ctx.xchg_bank_wbase();
    const uint32_t slot = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Workgroup, u32), {arr, wbase});
    const uint32_t tlbl = ctx.m.id(), mlbl = ctx.m.id();
    ctx.m.op0(spv::OpSelectionMerge, {mlbl, 0});
    ctx.m.op0(spv::OpBranchConditional, {writer, tlbl, mlbl});
    ctx.m.label(tlbl);
    ctx.wg_store_u32(slot, shuf);
    ctx.m.op0(spv::OpBranch, {mlbl});
    ctx.m.label(mlbl);
    ctx.emit_xchg_barrier();
    const uint32_t res = ctx.wg_load_u32(slot);
    ctx.cur_gen++;
    return res;
}

// Whole-quad nibble broadcast over 32 bits: for each 4-bit nibble, if any bit is 1, set all 4 bits.
uint32_t wqm32(SpvEmitCtx& ctx, uint32_t x) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t t1 =
        ctx.bin_op(spv::OpBitwiseAnd, u32,
                   ctx.bin_op(spv::OpBitwiseOr, u32, x, ctx.bin_op(spv::OpShiftRightLogical, u32, x, ctx.c32(1))),
                   ctx.c32(0x55555555u));
    const uint32_t t2 =
        ctx.bin_op(spv::OpBitwiseAnd, u32,
                   ctx.bin_op(spv::OpBitwiseOr, u32, t1, ctx.bin_op(spv::OpShiftRightLogical, u32, t1, ctx.c32(2))),
                   ctx.c32(0x11111111u));
    return ctx.bin_op(spv::OpIMul, u32, t2, ctx.c32(15u));
}

// Quad-model DPP16 corner source mapping (-1 = out of row, -2 = unsupported control).
void dpp16_quad_sources(uint32_t ctrl, int src[4]) {
    for (int c = 0; c < 4; c++) {
        int s = -1;
        if (ctrl <= 0xffu)
            s = int((ctrl >> (2 * c)) & 3u);
        else if (ctrl >= 0x101u && ctrl <= 0x10fu)
            s = c + int(ctrl & 15u) < 16 ? c + int(ctrl & 15u) : -1;
        else if (ctrl >= 0x111u && ctrl <= 0x11fu)
            s = c - int(ctrl & 15u) >= 0 ? c - int(ctrl & 15u) : -1;
        else if (ctrl >= 0x121u && ctrl <= 0x12fu)
            s = (c - int(ctrl & 15u)) & 15;
        else if (ctrl == 0x140u)
            s = 15 - c;
        else if (ctrl == 0x141u)
            s = 7 - c;
        else if (ctrl >= 0x150u && ctrl <= 0x15fu)
            s = int(ctrl & 15u);
        else if (ctrl >= 0x160u && ctrl <= 0x16fu)
            s = c ^ int(ctrl & 15u);
        else
            s = -2;
        src[c] = s;
    }
}

// Per-module O(1) metadata for wave64 cross-half reduction & exchange batching:
//   - wave_use_cnt[v]: total live uses of v across the module
//   - wave_body_pos[v]: index of v in its block's body (or UINT32_MAX for Phis/entries/dead)

bool in_unlowered_region(const IrModule& ir, BlockId b) {
    if (ir.regions.empty())
        return false;
    if (b < ir.blocks.size() && ir.blocks[b].region_id >= 0)
        return true;
    for (const LockstepRegion& r : ir.regions)
        for (BlockId rb : r.blocks)
            if (rb == b)
                return true;
    return false;
}

bool check_xchg_safe(SpvEmitCtx& ctx, const IrInst& ins) {
    if (ctx.wave_mode != WaveMode::WorkgroupLockstep || ctx.is_quad_model || ctx.single_half_lockstep)
        return true;
    if (in_unlowered_region(ctx.ir, ins.block))
        return ctx.fail(Reason::unsupported_construct, ins, "workgroup-lockstep regions are not yet lowered");
    // Multi-wave WorkgroupLockstep: a v_xchg Workgroup barrier in a non-group-uniform block is undefined (barrier
    // aliasing / deadlock across waves). Single-wave compute groups (<= wave threads or compute_shell, C3) share one
    // console wave.
    const bool one_wave = is_one_wave_group(ctx.ir);
    if (!one_wave && (ctx.ir.passes_run & Pass_Uniformity) && ins.block < ctx.ir.blocks.size() &&
        !ctx.ir.blocks[ins.block].group_uniform)
        return ctx.fail(Reason::unsupported_construct, ins,
                        "workgroup-lockstep exchange barrier inside non-group-uniform control flow");
    return true;
}

} // namespace xlat::ir::wave_detail

namespace xlat::ir {

using namespace wave_detail;

// In the native pixel shell, Vulkan spawns a fragment quad only if at least one of its 4 pixels is covered, so
// MaskWqm(MaskEntry) is all-on across the quad (true per lane in Independent mode, 0xf in integer-mask mode; A-hot H2
// / B-hot H1). Never folded in compute_shell where tests may pass exec_init = 0.
bool is_native_pixel_wqm_entry(const IrModule& ir, ValueId v) {
    if (ir.compute_shell || ir.stage != Stage::pixel || !v)
        return false;
    while (v && ir.insts[v].op == Op::Copy)
        v = ir.insts[v].args[0];
    if (!v || ir.insts[v].op != Op::MaskWqm)
        return false;
    v = ir.insts[v].args[0];
    while (v && (ir.insts[v].op == Op::Copy || ir.insts[v].op == Op::MaskWqm))
        v = ir.insts[v].args[0];
    return v && ir.insts[v].op == Op::MaskEntry;
}

bool is_native_pixel_wqm_entry_b1(const IrModule& ir, ValueId v) {
    if (ir.compute_shell || ir.stage != Stage::pixel || !v)
        return false;
    while (v && ir.insts[v].op == Op::Copy)
        v = ir.insts[v].args[0];
    return v && ir.insts[v].op == Op::MaskLaneBit && is_native_pixel_wqm_entry(ir, ir.insts[v].args[0]);
}

uint32_t SpvEmitCtx::ensure_xchg() {
    if (!v_xchg) {
        xchg_waves_ = 1;
        if (!ir.compute_shell && wave_groups <= 1) {
            const uint32_t thr = ir.group[0] * ir.group[1] * ir.group[2];
            xchg_waves_ = std::max(1u, (thr + 63u) / 64u);
        }
        // Double-buffered Workgroup scratch u32[2 * 2 * xchg_waves_] (two ping-pong banks of 2 u32/wave) so each
        // cross-half exchange needs only a single Workgroup barrier (the next exchange writes the opposite bank, and
        // its barrier orders every prior load before the bank is reused — matching WorkgroupAny).
        v_xchg = add_workgroup_var(m.t_array_plain(t_u32, 4u * xchg_waves_));
    }
    if (!v_xchg_gen) {
        v_xchg_gen = m.id();
        spv::Module::put(m.globals, spv::OpVariable, {m.t_ptr(spv::Private, t_u32), v_xchg_gen, spv::Private, c32(0)});
        interface.push_back(v_xchg_gen);
    }
    return v_xchg;
}

uint32_t SpvEmitCtx::xchg_bank_wbase() {
    ensure_xchg();
    // v_xchg_gen alternates directly between 0 and 2 * xchg_waves_ (bank 0 and bank 1 base offsets).
    const uint32_t bank_off = m.op(spv::OpLoad, t_u32, {v_xchg_gen});
    m.op0(spv::OpStore, {v_xchg_gen, bin_op(spv::OpBitwiseXor, t_u32, bank_off, c32(2u * xchg_waves_))});
    if (v_wave_idx && xchg_waves_ > 1) {
        const uint32_t woff = bin_op(spv::OpShiftLeftLogical, t_u32, m.op(spv::OpLoad, t_u32, {v_wave_idx}), c32(1));
        return bin_op(spv::OpIAdd, t_u32, bank_off, woff);
    }
    return bank_off;
}

uint32_t SpvEmitCtx::emit_xchg_barrier() {
    uint32_t sem = spv::MemSemAcquireRelease | spv::MemSemWorkgroupMemory;
    if (vulkan_memory_model)
        sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
    m.op0(spv::OpControlBarrier, {c32(spv::ScopeWorkgroup), c32(spv::ScopeWorkgroup), c32(sem)});
    return 0;
}

uint32_t SpvEmitCtx::mask_lane_bit(uint32_t spv_mask) {
    if (wave_mode == WaveMode::Independent)
        return spv_mask;
    const uint32_t ln = is_quad_model ? quad_corner(*this) : lane_id();
    if (ir.wave == 64) {
        const uint32_t bit =
            bin_op(spv::OpBitwiseAnd, t_u64,
                   bin_op(spv::OpShiftRightLogical, t_u64, spv_mask, m.op(spv::OpUConvert, t_u64, {ln})), c64(1));
        return bin_op(spv::OpINotEqual, t_bool, bit, c64(0));
    }
    const uint32_t bit =
        bin_op(spv::OpBitwiseAnd, t_u32, bin_op(spv::OpShiftRightLogical, t_u32, spv_mask, ln), c32(1));
    return bin_op(spv::OpINotEqual, t_bool, bit, c32(0));
}

uint32_t SpvEmitCtx::mask_from_lane(uint32_t spv_b1) {
    if (wave_mode == WaveMode::Independent)
        return spv_b1;
    if (is_quad_model) {
        const uint32_t qb = quad_ballot_u32(*this, spv_b1);
        return ir.wave == 64 ? m.op(spv::OpUConvert, t_u64, {qb}) : qb;
    }
    m.capability(spv::CapGroupNonUniform);
    m.capability(spv::CapGroupNonUniformBallot);
    const uint32_t v4 = m.t_vec(t_u32, 4);
    const uint32_t bal = m.op(spv::OpGroupNonUniformBallot, v4, {c32(spv::ScopeSubgroup), spv_b1});
    uint32_t w0 = m.op(spv::OpCompositeExtract, t_u32, {bal, 0});
    if (ir.wave == 32 || single_half_lockstep)
        w0 = m.op(spv::OpGroupNonUniformBroadcastFirst, t_u32, {c32(spv::ScopeSubgroup), w0});
    if (ir.wave == 32)
        return w0;
    if (wave_mode == WaveMode::SubgroupConvergent) {
        const uint32_t w1 = m.op(spv::OpCompositeExtract, t_u32, {bal, 1});
        return bin_op(spv::OpBitwiseOr, t_u64, m.op(spv::OpUConvert, t_u64, {w0}),
                      bin_op(spv::OpShiftLeftLogical, t_u64, m.op(spv::OpUConvert, t_u64, {w1}), c32(32)));
    }
    if (single_half_lockstep)
        return m.op(spv::OpUConvert, t_u64, {w0});
    // WorkgroupLockstep (wave64 on 2x32 subgroups): exchange w0 across the two halves via double-buffered
    // v_xchg[bank * 2 * xchg_waves + 2 * wave_idx + half] with a single Workgroup barrier.
    const uint32_t arr = ensure_xchg();
    const uint32_t wbase = xchg_bank_wbase();
    const uint32_t half = m.op(spv::OpLoad, t_u32, {v_wave_half});
    const uint32_t slot_my = bin_op(spv::OpIAdd, t_u32, wbase, half);
    const uint32_t p_my = m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, slot_my});
    const uint32_t is_lane0 =
        bin_op(spv::OpIEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, lane_id(), c32(31)), c32(0));
    const uint32_t tlbl = m.id(), mlbl = m.id();
    m.op0(spv::OpSelectionMerge, {mlbl, 0});
    m.op0(spv::OpBranchConditional, {is_lane0, tlbl, mlbl});
    m.label(tlbl);
    wg_store_u32(p_my, w0);
    m.op0(spv::OpBranch, {mlbl});
    m.label(mlbl);
    emit_xchg_barrier();
    const uint32_t slot_hi = bin_op(spv::OpIAdd, t_u32, wbase, c32(1));
    const uint32_t lo = wg_load_u32(m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, wbase}));
    const uint32_t hi = wg_load_u32(m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, slot_hi}));
    cur_gen++;
    return bin_op(spv::OpBitwiseOr, t_u64, m.op(spv::OpUConvert, t_u64, {lo}),
                  bin_op(spv::OpShiftLeftLogical, t_u64, m.op(spv::OpUConvert, t_u64, {hi}), c32(32)));
}

uint32_t SpvEmitCtx::wave_any_from_half_bool(uint32_t spv_half_any) {
    // WorkgroupLockstep (wave64 on 2x32 subgroups): combine each 32-lane half's OpGroupNonUniformAny bool across
    // the two halves of this console wave via double-buffered v_xchg[bank * 2 * xchg_waves + 2 * wave_idx + half]
    // with a single Workgroup barrier (zero OpGroupNonUniformBallot, zero 64-bit mask storage).
    const uint32_t arr = ensure_xchg();
    const uint32_t wbase = xchg_bank_wbase();
    const uint32_t half = m.op(spv::OpLoad, t_u32, {v_wave_half});
    const uint32_t slot_my = bin_op(spv::OpIAdd, t_u32, wbase, half);
    const uint32_t p_my = m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, slot_my});
    const uint32_t my_word = sel(t_u32, spv_half_any, c32(1), c32(0));
    const uint32_t is_lane0 =
        bin_op(spv::OpIEqual, t_bool, bin_op(spv::OpBitwiseAnd, t_u32, lane_id(), c32(31)), c32(0));
    const uint32_t tlbl = m.id(), mlbl = m.id();
    m.op0(spv::OpSelectionMerge, {mlbl, 0});
    m.op0(spv::OpBranchConditional, {is_lane0, tlbl, mlbl});
    m.label(tlbl);
    wg_store_u32(p_my, my_word);
    m.op0(spv::OpBranch, {mlbl});
    m.label(mlbl);
    emit_xchg_barrier();
    const uint32_t slot_hi = bin_op(spv::OpIAdd, t_u32, wbase, c32(1));
    const uint32_t lo = wg_load_u32(m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, wbase}));
    const uint32_t hi = wg_load_u32(m.op(spv::OpAccessChain, m.t_ptr(spv::Workgroup, t_u32), {arr, slot_hi}));
    cur_gen++;
    return bin_op(spv::OpINotEqual, t_bool, bin_op(spv::OpBitwiseOr, t_u32, lo, hi), c32(0));
}

uint32_t SpvEmitCtx::mask_from_bits(uint32_t lo_u32, uint32_t hi_u32) {
    if (wave_mode == WaveMode::Independent) {
        // Native PixelShell sets v_lane = quad corner (0..3); ComputeTestShell sets v_lane = 0..wave-1 so
        // lanes 4..63 read their own bit from kInExecLo/kInExecHi. Only fall back to quad_corner if !v_lane.
        const uint32_t ln = (is_quad_model && !v_lane) ? quad_corner(*this) : lane_id();
        const uint32_t word =
            ir.wave == 64 ? sel(t_u32, bin_op(spv::OpULessThan, t_bool, ln, c32(32)), lo_u32, hi_u32) : lo_u32;
        const uint32_t bit = bin_op(
            spv::OpBitwiseAnd, t_u32,
            bin_op(spv::OpShiftRightLogical, t_u32, word, bin_op(spv::OpBitwiseAnd, t_u32, ln, c32(31))), c32(1));
        return bin_op(spv::OpINotEqual, t_bool, bit, c32(0));
    }
    if (ir.wave == 32)
        return lo_u32;
    return bin_op(spv::OpBitwiseOr, t_u64, m.op(spv::OpUConvert, t_u64, {lo_u32}),
                  bin_op(spv::OpShiftLeftLogical, t_u64, m.op(spv::OpUConvert, t_u64, {hi_u32}), c32(32)));
}

uint32_t SpvEmitCtx::mask_lo(uint32_t spv_mask) {
    if (wave_mode == WaveMode::Independent)
        return sel(t_u32, spv_mask, c32(~0u), c32(0));
    if (ir.wave == 32)
        return spv_mask;
    return m.op(spv::OpUConvert, t_u32, {spv_mask});
}

uint32_t SpvEmitCtx::mask_hi(uint32_t spv_mask) {
    if (wave_mode == WaveMode::Independent)
        return sel(t_u32, spv_mask, c32(~0u), c32(0));
    if (ir.wave == 32)
        return c32(0);
    return m.op(spv::OpUConvert, t_u32, {bin_op(spv::OpShiftRightLogical, t_u64, spv_mask, c32(32))});
}

uint32_t SpvEmitCtx::mask_any(uint32_t spv_mask) {
    if (wave_mode == WaveMode::Independent)
        return spv_mask;
    if (ir.wave == 64)
        return bin_op(spv::OpINotEqual, t_bool, spv_mask, c64(0));
    return bin_op(spv::OpINotEqual, t_bool, spv_mask, c32(0));
}

} // namespace xlat::ir
