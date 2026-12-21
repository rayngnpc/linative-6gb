// U8 image sampling, gather, and explicit quad/cube derivative lowering for spv_image.
#include "ir_eval.h"
#include "spv_image_internal.h"

namespace xlat::ir::image {

// --- U8: sampling and gather -------------------------------------------------------------------------------------

// Inverse-project RDNA2's pre-projected (s, t, face_id) cube coordinates (s, t in [1.0, 2.0]) to a 3D direction.
CubeProj inverse_cube(W& w, uint32_t s_f, uint32_t t_f, uint32_t face_f) {
    CubeProj p;
    const uint32_t u = w.fop(spv::OpFMul, w.fop(spv::OpFSub, s_f, w.cf(1.5f)), w.cf(2.0f));
    const uint32_t v = w.fop(spv::OpFMul, w.fop(spv::OpFSub, t_f, w.cf(1.5f)), w.cf(2.0f));
    const uint32_t neg_u = w.m.op(spv::OpFNegate, w.f32, {u});
    const uint32_t neg_v = w.m.op(spv::OpFNegate, w.f32, {v});
    const uint32_t face_r = w.g(G_Floor, w.f32, {w.fop(spv::OpFAdd, face_f, w.cf(0.5f))});
    const uint32_t face_u = w.m.op(OpConvertFToU, w.u32, {w.g(G_FMax, w.f32, {face_r, w.cf(0.0f)})});
    const uint32_t face = w.band(face_u, w.c(7));
    p.slice_f = w.m.op(spv::OpConvertUToF, w.f32, {w.shr(face_u, 3)});
    p.f0 = w.eq(face, w.c(0));
    p.f1 = w.eq(face, w.c(1));
    p.f2 = w.eq(face, w.c(2));
    p.f3 = w.eq(face, w.c(3));
    p.f4 = w.eq(face, w.c(4));
    auto fsel = [&](uint32_t cond, uint32_t a, uint32_t b) { return w.sel(cond, a, b, w.f32); };
    const uint32_t pos1 = w.cf(1.0f), neg1 = w.cf(-1.0f);
    // Face 0 (+X): (+1,-v,-u); 1 (-X): (-1,-v,+u); 2 (+Y): (+u,+1,+v);
    //      3 (-Y): (+u,-1,-v); 4 (+Z): (+u,-v,+1); 5 (-Z): (-u,-v,-1).
    p.dx = fsel(p.f0, pos1, fsel(p.f1, neg1, fsel(p.f2, u, fsel(p.f3, u, fsel(p.f4, u, neg_u)))));
    p.dy = fsel(p.f2, pos1, fsel(p.f3, neg1, neg_v));
    p.dz = fsel(p.f0, neg_u, fsel(p.f1, u, fsel(p.f2, v, fsel(p.f3, neg_v, fsel(p.f4, pos1, neg1)))));
    return p;
}

// Face-space cube gradients (ds, dt) to 3D direction derivatives on the selected face.
uint32_t cube_grad(W& w, const CubeProj& p, uint32_t ds, uint32_t dt) {
    auto fsel = [&](uint32_t cond, uint32_t a, uint32_t b) { return w.sel(cond, a, b, w.f32); };
    const uint32_t du = w.fop(spv::OpFMul, ds, w.cf(2.0f));
    const uint32_t dv = w.fop(spv::OpFMul, dt, w.cf(2.0f));
    const uint32_t neg_du = w.m.op(spv::OpFNegate, w.f32, {du});
    const uint32_t neg_dv = w.m.op(spv::OpFNegate, w.f32, {dv});
    const uint32_t z = w.cf(0.0f);
    const uint32_t gx = fsel(p.f0, z, fsel(p.f1, z, fsel(p.f2, du, fsel(p.f3, du, fsel(p.f4, du, neg_du)))));
    const uint32_t gy = fsel(p.f2, z, fsel(p.f3, z, neg_dv));
    const uint32_t gz = fsel(p.f0, neg_du, fsel(p.f1, du, fsel(p.f2, dv, fsel(p.f3, neg_dv, z))));
    return w.make(w.vec(w.f32, 3), {gx, gy, gz});
}

// Compute-stage implicit derivatives (design section 3): RDNA2 compute quads are four consecutive lanes, coarse
// differences (dx = corner 1 - corner 0, dy = corner 2 - corner 0; corner 3 never counts), inactive lanes contributing
// whatever their coordinate registers hold (measured in native/shader/hw/quad_edge.py). Every invocation of the quad
// arrives here together, and a quad lies inside one subgroup, so quad broadcasts read the corners. A bias scales the
// gradients by 2^bias.
void quad_grads(W& w, uint32_t dim, const uint32_t comp_f[4], uint32_t gdx[3], uint32_t gdy[3], uint32_t bias_f) {
    w.m.capability(spv::CapGroupNonUniform);
    w.m.capability(spv::CapGroupNonUniformQuad);
    static constexpr int kGrad[8] = {1, 2, 3, 2, 1, 2, 2, 2};
    const uint32_t scale = bias_f ? w.g(G_Exp2, w.f32, {bias_f}) : 0;
    for (int k = 0; k < kGrad[dim & 7]; k++) {
        uint32_t corner[3];
        for (uint32_t q = 0; q < 3; q++)
            corner[q] =
                w.m.op(spv::OpGroupNonUniformQuadBroadcast, w.f32, {w.c(spv::ScopeSubgroup), comp_f[k], w.c(q)});
        uint32_t dx = w.fop(spv::OpFSub, corner[1], corner[0]);
        uint32_t dy = w.fop(spv::OpFSub, corner[2], corner[0]);
        if (scale) {
            dx = w.fop(spv::OpFMul, dx, scale);
            dy = w.fop(spv::OpFMul, dy, scale);
        }
        gdx[k] = dx;
        gdy[k] = dy;
    }
}

// The level image_get_lod reports from quad gradients: (clamped, unclamped, 0, 0). In the compute test shell the
// sampler's bias and level range are not applied (the image's levels only); elsewhere S# LOD_BIAS (word 2 bits 13:0,
// signed 6.8) is added and the result clamped to S# [MIN_LOD, MAX_LOD] (word 1, 4.8 each) and the image's levels.
uint32_t quad_get_lod(W& w, uint32_t dim, bool arrayed, uint32_t img, const uint32_t gdx[3], const uint32_t gdy[3],
                      uint32_t samp_w1, uint32_t samp_w2) {
    static constexpr int kGrad[8] = {1, 2, 3, 2, 1, 2, 2, 2};
    w.m.capability(spv::CapImageQuery);
    const int ng = kGrad[dim & 7];
    // OpImageQuerySizeLod: uint for 1D, uvec2 for 2D/1D_ARRAY/CUBE, uvec3 for 3D/2D_ARRAY/CUBE_ARRAY
    const int qn = (dim == 0) ? 1 : (dim == 1 || dim == 4 || (dim == 3 && !arrayed)) ? 2 : 3;
    const uint32_t sz = w.m.op(spv::OpImageQuerySizeLod, qn == 1 ? w.u32 : w.vec(w.u32, uint32_t(qn)), {img, w.ci(0)});
    uint32_t tx[3] = {}, ty[3] = {};
    for (int k = 0; k < ng; k++) {
        const uint32_t s_f = w.m.op(spv::OpConvertUToF, w.f32, {qn == 1 ? sz : w.ext(w.u32, sz, uint32_t(k))});
        tx[k] = w.fop(spv::OpFMul, gdx[k], s_f);
        ty[k] = w.fop(spv::OpFMul, gdy[k], s_f);
    }
    uint32_t p = w.fop(spv::OpFMul, tx[0], tx[0]);
    uint32_t q = w.fop(spv::OpFMul, ty[0], ty[0]);
    for (int k = 1; k < ng; k++) {
        p = w.fop(spv::OpFAdd, p, w.fop(spv::OpFMul, tx[k], tx[k]));
        q = w.fop(spv::OpFAdd, q, w.fop(spv::OpFMul, ty[k], ty[k]));
    }
    uint32_t lam = 0;
    if (ng == 2) { // 2D / 2D_ARRAY / CUBE: the largest singular value squared of [dx dy]
        const uint32_t r = w.fop(spv::OpFAdd, w.fop(spv::OpFMul, tx[0], ty[0]), w.fop(spv::OpFMul, tx[1], ty[1]));
        const uint32_t d = w.fop(spv::OpFSub, p, q);
        const uint32_t disc =
            w.fop(spv::OpFAdd, w.fop(spv::OpFMul, d, d), w.fop(spv::OpFMul, w.cf(4.0f), w.fop(spv::OpFMul, r, r)));
        lam = w.fop(spv::OpFMul, w.cf(0.5f), w.fop(spv::OpFAdd, w.fop(spv::OpFAdd, p, q), w.g(G_Sqrt, w.f32, {disc})));
    } else { // 1D / 3D: max(|dx|^2, |dy|^2), as RDNA2
        lam = w.g(G_FMax, w.f32, {p, q});
    }
    // NaN or <= 0: the lowest level (-32.0, clamped below)
    const uint32_t pos = w.cmp(OpFOrdGreaterThan, lam, w.cf(0.0f));
    const uint32_t safe_lam = w.sel(pos, lam, w.cf(1.0f), w.f32);
    const uint32_t raw_lod =
        w.sel(pos, w.fop(spv::OpFMul, w.cf(0.5f), w.g(G_Log2, w.f32, {safe_lam})), w.cf(-32.0f), w.f32);
    const uint32_t levels = w.m.op(spv::OpImageQueryLevels, w.u32, {img});
    const uint32_t max_lv_u =
        w.sel(w.cmp(spv::OpUGreaterThan, levels, w.c(0)), w.op(spv::OpISub, levels, w.c(1)), w.c(0));
    const uint32_t max_img_f = w.m.op(spv::OpConvertUToF, w.f32, {max_lv_u});
    uint32_t unclamped = raw_lod, min_f = w.cf(0.0f), max_f = max_img_f;
    if (!w.ctx.ir.compute_shell) {
        const uint32_t b_sh = w.op(spv::OpShiftRightArithmetic, w.shl(samp_w2, 18), w.c(18));
        unclamped =
            w.fop(spv::OpFAdd, raw_lod, w.fop(spv::OpFMul, w.m.op(OpConvertSToF, w.f32, {b_sh}), w.cf(1.0f / 256.0f)));
        min_f =
            w.fop(spv::OpFMul, w.m.op(spv::OpConvertUToF, w.f32, {w.band(samp_w1, w.c(0xfff))}), w.cf(1.0f / 256.0f));
        const uint32_t s_max_f =
            w.fop(spv::OpFMul, w.m.op(spv::OpConvertUToF, w.f32, {w.bits(samp_w1, 12, 0xfff)}), w.cf(1.0f / 256.0f));
        max_f = w.g(G_FMin, w.f32, {s_max_f, max_img_f});
    }
    const uint32_t clamped = w.g(G_FMin, w.f32, {w.g(G_FMax, w.f32, {unclamped, min_f}), max_f});
    return w.make(w.vec(w.f32, 4), {clamped, unclamped, w.cf(0.0f), w.cf(0.0f)});
}

// True when a dominating CondBranch (s_cbranch_execz) already guarantees at least one lane of the quad has `eb` true
// on every path reaching `blk`, so an extra QuadAny(eb) skip around an implicit-LOD sample would be redundant.
bool already_quad_any_guarded(const WordScope& sc, BlockId blk, ValueId eb) {
    const IrModule& ir = sc.ir;
    const Cfg& g = sc.main;
    // Only pixel-stage MaskAny in the quad model is quad-scoped; compute MaskAny is wave-scoped (32/64 lanes) and
    // does not prove that this 2x2 quad has an active lane.
    if (ir.stage != Stage::pixel || blk >= g.blocks.size() || g.blocks[blk].rpo == ~0u)
        return false;
    auto strip = [&](ValueId v) {
        while (v && ir.insts[v].op == Op::Copy)
            v = ir.insts[v].args[0];
        return v;
    };
    eb = strip(eb);
    if (!eb)
        return false;
    auto mask_matches = [&](ValueId mk) {
        mk = strip(mk);
        if (!mk)
            return false;
        if (ir.insts[mk].op == Op::MaskFromLane && strip(ir.insts[mk].args[0]) == eb)
            return true;
        // In integer-mask mode a general mask can carry 1-bits past the quad; only trust MaskLaneBit(mk) when the
        // branch's MaskAny checked quad lanes alone (Independent mode).
        if (sc.independent && ir.insts[eb].op == Op::MaskLaneBit && strip(ir.insts[eb].args[0]) == mk)
            return true;
        return false;
    };
    for (BlockId d = blk; d < g.blocks.size() && g.blocks[d].idom != d && g.blocks[d].idom != ~0u;) {
        d = g.blocks[d].idom;
        if (d >= ir.blocks.size() || !ir.blocks[d].term)
            continue;
        const IrInst& br = ir.insts[ir.blocks[d].term];
        if (br.op != Op::CondBranch)
            continue;
        ValueId cond = strip(br.args[0]);
        bool neg = false;
        if (cond && ir.insts[cond].op == Op::LNot) {
            neg = true;
            cond = strip(ir.insts[cond].args[0]);
        }
        if (!cond || ir.insts[cond].op != Op::MaskAny)
            continue;
        const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
        if (any_s != none_s && any_s < ir.blocks.size() && ir.blocks[any_s].preds.size() == 1 &&
            g.dominates(any_s, blk) && mask_matches(ir.insts[cond].args[0]))
            return true;
    }
    return false;
}

// Structural per-lane boolean equivalence extended with co-inductive same-block Phi matching and associative
// conjunction flattening (LAnd/MaskAnd), used by already_wave_any_guarded to match pass_masks' parallel B1 exec
// trees against the dominating s_cbranch_execz MaskAny(mask) even across Phis and deep nesting.
bool same_lane_bit_wave_impl(const IrModule& ir, ValueId a, ValueId b, int depth,
                             std::unordered_map<uint64_t, uint8_t>& memo, std::vector<uint64_t>& active,
                             bool& used_cycle) {
    if (a == b)
        return true;
    if (!a || !b || depth > 48)
        return false;
    auto strip = [&](ValueId x) {
        for (int k = 0; k < 16 && x; k++) {
            const Op op = ir.insts[x].op;
            if (op == Op::Copy || op == Op::MaskFromLane || op == Op::MaskLaneBit)
                x = ir.insts[x].args[0];
            else
                break;
        }
        return x;
    };
    a = strip(a);
    b = strip(b);
    if (a == b)
        return true;
    bool ca = false, cb = false;
    if (const_bool_or_mask(ir, a, ca) && const_bool_or_mask(ir, b, cb))
        return ca == cb;
    if (a > b)
        std::swap(a, b);
    const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
    if (const auto it = memo.find(key); it != memo.end())
        return it->second == 2;
    for (uint64_t ak : active) {
        if (ak == key) {
            used_cycle = true;
            return true;
        }
    }
    const IrInst& ia = ir.insts[a];
    const IrInst& ib = ir.insts[b];
    auto is_not = [](Op op) { return op == Op::LNot || op == Op::MaskNot; };
    auto is_and = [](Op op) { return op == Op::LAnd || op == Op::MaskAnd; };
    auto is_or = [](Op op) { return op == Op::LOr || op == Op::MaskOr; };
    auto is_xor = [](Op op) { return op == Op::LXor || op == Op::MaskXor; };
    auto is_sel = [](Op op) { return op == Op::Select || op == Op::MaskSelect; };

    bool local_cycle = false;
    auto rec = [&](ValueId x, ValueId y) {
        return same_lane_bit_wave_impl(ir, x, y, depth + 1, memo, active, local_cycle);
    };
    bool res = false;
    if (ia.op == Op::Phi && ib.op == Op::Phi) {
        if (ia.block == ib.block && ia.extra.size() == ib.extra.size() && !ia.extra.empty()) {
            active.push_back(key);
            res = true;
            for (size_t k = 0; k + 1 < ia.extra.size() && res; k += 2) {
                const uint32_t pred = ia.extra[k + 1];
                ValueId bv = 0;
                if (ib.extra[k + 1] == pred) {
                    bv = ib.extra[k];
                } else {
                    for (size_t j = 0; j + 1 < ib.extra.size(); j += 2)
                        if (ib.extra[j + 1] == pred) {
                            bv = ib.extra[j];
                            break;
                        }
                }
                if (!bv || !rec(ia.extra[k], bv))
                    res = false;
            }
            active.pop_back();
        }
    } else if (is_not(ia.op) && is_not(ib.op)) {
        res = rec(ia.args[0], ib.args[0]);
    } else if (is_and(ia.op) && is_and(ib.op)) {
        res = (rec(ia.args[0], ib.args[0]) && rec(ia.args[1], ib.args[1])) ||
              (rec(ia.args[0], ib.args[1]) && rec(ia.args[1], ib.args[0]));
        if (!res) {
            // Associative conjunction flattening for reassociated (A & B) & C vs A & (B & C).
            std::vector<ValueId> la, lb;
            auto collect = [&](auto&& self, ValueId v, std::vector<ValueId>& out) -> void {
                v = strip(v);
                if (out.size() >= 12) {
                    out.push_back(v);
                    return;
                }
                const IrInst& iv = ir.insts[v];
                if (is_and(iv.op)) {
                    self(self, iv.args[0], out);
                    self(self, iv.args[1], out);
                } else {
                    out.push_back(v);
                }
            };
            collect(collect, a, la);
            collect(collect, b, lb);
            if (la.size() == lb.size() && la.size() <= 12) {
                std::vector<uint8_t> used(lb.size(), 0);
                res = true;
                for (ValueId xa : la) {
                    bool matched = false;
                    for (size_t j = 0; j < lb.size(); j++) {
                        if (!used[j] && rec(xa, lb[j])) {
                            used[j] = 1;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        res = false;
                        break;
                    }
                }
            }
        }
    } else if (is_or(ia.op) && is_or(ib.op)) {
        res = (rec(ia.args[0], ib.args[0]) && rec(ia.args[1], ib.args[1])) ||
              (rec(ia.args[0], ib.args[1]) && rec(ia.args[1], ib.args[0]));
    } else if (is_xor(ia.op) && is_xor(ib.op)) {
        res = (rec(ia.args[0], ib.args[0]) && rec(ia.args[1], ib.args[1])) ||
              (rec(ia.args[0], ib.args[1]) && rec(ia.args[1], ib.args[0]));
    } else if (ia.op == Op::MaskAndN2 && ib.op == Op::MaskAndN2) {
        res = rec(ia.args[0], ib.args[0]) && rec(ia.args[1], ib.args[1]);
    } else if ((ia.op == Op::MaskAndN2 && is_and(ib.op)) || (ib.op == Op::MaskAndN2 && is_and(ia.op))) {
        const IrInst& an2 = ia.op == Op::MaskAndN2 ? ia : ib;
        const IrInst& land = ia.op == Op::MaskAndN2 ? ib : ia;
        const ValueId l0 = strip(land.args[0]), l1 = strip(land.args[1]);
        if (is_not(ir.insts[l1].op) && rec(an2.args[0], l0) && rec(an2.args[1], ir.insts[l1].args[0]))
            res = true;
        else if (is_not(ir.insts[l0].op) && rec(an2.args[0], l1) && rec(an2.args[1], ir.insts[l0].args[0]))
            res = true;
    } else if (is_sel(ia.op) && is_sel(ib.op)) {
        res = rec(ia.args[0], ib.args[0]) && rec(ia.args[1], ib.args[1]) && rec(ia.args[2], ib.args[2]);
    }
    if (!local_cycle)
        memo[key] = res ? 2 : 1;
    else
        used_cycle = true;
    return res;
}

// True when per-lane `mk => eb` holds via structural equivalence or conjunction elimination: every conjunct of `eb`
// matches some conjunct of `mk` (handles duplicate idempotent factors like `(A & B) & B` and extra narrowing conjuncts
// from `s_and_saveexec`).
bool lane_bit_implies_wave(const IrModule& ir, ValueId mk, ValueId eb) {
    std::unordered_map<uint64_t, uint8_t> memo;
    std::vector<uint64_t> active;
    bool direct_cycle = false;
    if (same_lane_bit_wave_impl(ir, mk, eb, 0, memo, active, direct_cycle))
        return true;
    auto strip = [&](ValueId x) {
        for (int k = 0; k < 16 && x; k++) {
            const Op op = ir.insts[x].op;
            if (op == Op::Copy || op == Op::MaskFromLane || op == Op::MaskLaneBit)
                x = ir.insts[x].args[0];
            else
                break;
        }
        return x;
    };
    auto collect_and = [&](ValueId root, bool allow_andn2, std::vector<ValueId>& out) {
        std::vector<ValueId> stk{root};
        while (!stk.empty() && out.size() < 48) {
            const ValueId v = strip(stk.back());
            stk.pop_back();
            if (!v)
                continue;
            const IrInst& iv = ir.insts[v];
            if (iv.op == Op::LAnd || iv.op == Op::MaskAnd) {
                stk.push_back(iv.args[1]);
                stk.push_back(iv.args[0]);
            } else if (allow_andn2 && iv.op == Op::MaskAndN2) {
                out.push_back(v);
                stk.push_back(iv.args[0]);
            } else {
                out.push_back(v);
            }
        }
        return stk.empty();
    };
    std::vector<ValueId> lhs, rhs;
    if (!collect_and(mk, true, lhs) || !collect_and(eb, false, rhs) || rhs.empty())
        return false;
    for (ValueId y : rhs) {
        bool c = false;
        if (const_bool_or_mask(ir, y, c) && c)
            continue;
        bool found = false;
        for (ValueId x : lhs) {
            bool used_cycle = false;
            if (same_lane_bit_wave_impl(ir, x, y, 0, memo, active, used_cycle)) {
                found = true;
                break;
            }
        }
        if (!found)
            return false;
    }
    return true;
}

// True when at least one lane of the wave is guaranteed active on every path reaching `blk` with `eb` true
// (dominating s_cbranch_execz on a mask `mk` with `mk => eb`, or launch-entry exec in a native shell), so a
// wave-uniform read-only image sample/fetch (`!(IF_NonUniform)`) has valid descriptors across all lanes and can skip
// per-lane `under_exec` branching (the lifter's LaneSelect already discards inactive lanes' outputs).
bool already_wave_any_guarded(const WordScope& sc, BlockId blk, ValueId eb) {
    const IrModule& ir = sc.ir;
    const Cfg& g = sc.main;
    if (ir.compute_shell || blk >= g.blocks.size() || g.blocks[blk].rpo == ~0u)
        return false;
    auto strip = [&](ValueId v) {
        while (v && ir.insts[v].op == Op::Copy)
            v = ir.insts[v].args[0];
        return v;
    };
    eb = strip(eb);
    if (!eb)
        return false;
    if (ir.stage == Stage::pixel && pixel_implies_launch_exec(ir, eb))
        return true;
    if (ir.insts[eb].op == Op::MaskLaneBit && ir.insts[strip(ir.insts[eb].args[0])].op == Op::MaskEntry)
        return true;
    for (BlockId d = blk; d < g.blocks.size() && g.blocks[d].idom != d && g.blocks[d].idom != ~0u;) {
        d = g.blocks[d].idom;
        if (d >= ir.blocks.size() || !ir.blocks[d].term)
            continue;
        const IrInst& br = ir.insts[ir.blocks[d].term];
        if (br.op != Op::CondBranch)
            continue;
        ValueId cond = strip(br.args[0]);
        bool neg = false;
        if (cond && ir.insts[cond].op == Op::LNot) {
            neg = true;
            cond = strip(ir.insts[cond].args[0]);
        }
        if (!cond || ir.insts[cond].op != Op::MaskAny)
            continue;
        const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
        if (any_s != none_s && any_s < ir.blocks.size() && ir.blocks[any_s].preds.size() == 1 &&
            g.dominates(any_s, blk) && lane_bit_implies_wave(ir, ir.insts[cond].args[0], eb))
            return true;
    }
    return false;
}

bool uniform_read_elides_exec(const WordScope& sc, const IrInst& ins) {
    if (ins.flags & IF_NonUniform)
        return false;
    if (sc.ir.wave == 64 && sc.lockstep)
        return false;
    return already_wave_any_guarded(sc, ins.block, ins.args[0]);
}

// The execution modes and capabilities a pixel or compute program's implicit derivatives need (see lower_sample).
void quad_derivatives(SpvEmitCtx& ctx) {
    if (ctx.ir.stage == Stage::compute) {
        // VK_KHR_compute_shader_derivatives + VK_KHR_shader_quad_control + VK_KHR_shader_maximal_reconvergence.
        // DerivativeGroupLinearKHR defines 4-lane linear derivative groups {4q+0, 4q+1, 4q+2, 4q+3} matching RDNA2's
        // compute quad lane order; MaximallyReconvergesKHR guarantees quad reconvergence across structured control
        // flow, and CapQuadControlKHR enables OpGroupNonUniformQuadAnyKHR. Neither RequireFullQuadsKHR nor
        // QuadDerivativesKHR is emitted on GLCompute (Mesa/llvmpipe rejects QuadDerivativesKHR outside Fragment).
        ctx.m.capability(spv::CapComputeDerivativeGroupLinearKHR);
        ctx.m.extension("SPV_KHR_compute_shader_derivatives");
        ctx.add_exec_mode(spv::ModeDerivativeGroupLinearKHR);
        ctx.m.capability(spv::CapQuadControlKHR);
        ctx.m.extension("SPV_KHR_quad_control");
        ctx.m.extension("SPV_KHR_maximal_reconvergence");
        ctx.add_exec_mode(spv::ModeMaximallyReconvergesKHR);
        ctx.require_extension(ext_compute_shader_derivatives);
        ctx.require_extension(ext_quad_control);
        ctx.require_extension(ext_maximal_reconvergence);
        return;
    }
    if (ctx.ir.compute_shell) {
        ctx.m.capability(spv::CapComputeDerivativeGroupLinearKHR);
        ctx.m.extension("SPV_KHR_compute_shader_derivatives");
        ctx.add_exec_mode(spv::ModeDerivativeGroupLinearKHR);
        return;
    }
    ctx.m.capability(spv::CapQuadControlKHR);
    ctx.m.extension("SPV_KHR_quad_control");
    ctx.m.extension("SPV_KHR_maximal_reconvergence");
    ctx.add_exec_mode(spv::ModeRequireFullQuadsKHR);
    ctx.add_exec_mode(spv::ModeMaximallyReconvergesKHR);
    ctx.add_exec_mode(spv::ModeQuadDerivativesKHR);
    ctx.require_extension(ext_quad_control);
    ctx.require_extension(ext_maximal_reconvergence);
}

} // namespace xlat::ir::image
