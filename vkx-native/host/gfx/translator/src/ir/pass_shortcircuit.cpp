// ===================================================================================================================
// pass_shortcircuit.cpp — Acyclic Short-Circuit Decision-DAG Collapse via ROBDD Equivalence Proof
// ===================================================================================================================
//
// Some console shaders expand an ordered short-circuit search over K (typically 2..16) guarded buffer loads into an
// exponential decision tree of copied continuations (thousands of blocks, O(3^K) load sites), because each path tracks
// prior branch outcomes in control flow (scalar mode) or narrows EXEC masks down separate continuations (SIMT mode).
//
// This pass recovers the compact linear K-step short-circuit form by a general, mathematically sound proof:
//   1. Discover maximal loop-free, side-effect-free (no stores, atomics, LDS, images, barriers, calls, exports)
//      single-entry regions R with >= min_loads (default 64) BufLoadFmt / BufLoad sites.
//   2. Canonicalize buffer load descriptors and address expressions over Z/2^32Z ring polynomials (+ bitwise OR/AND
//      and read-only UBO words) and evaluate all boolean/mask control & data flow using a Reduced Ordered Binary
//      Decision Diagram (ROBDD) over canonical pre-region ICmp/bool atoms and per-load hit predicates h_0..h_{K-1}.
//      Every Phi in R is checked for exact pairwise agreement on overlapping edge-reachability bounds.
//   3. Topologically order the K canonical loads by observed per-lane/per-path precedence and verify by O(1) ROBDD
//      pointer equality:
//        (a) No lane/path executes the same canonical load twice, and precedence is strictly acyclic.
//        (b) For every k in topological order, with G_k = load_cond[k]|_{h=false}:
//              load_cond[k] == G_k & AND_{j < k} !(G_j & h_j).
//        (c) Every exit's reachability and every live-out Exit Phi agrees identically with the single summary
//            predicate any_hit = OR_k (G_k & h_k) vs no_hit = !any_hit (with zero other escaping uses from R).
//   4. Rewrite R into a compact K-step short-circuit chain (scalar guarded branch chain, or SIMT MaskAny-guarded
//      predicated chain with zero workgroup barriers), delete the dead blocks of R, and refresh Cfg.
//
// Zero program IDs, zero hardcoded bitmasks or grid formulas; any region that does not satisfy every proof condition
// is left completely untouched.
// ===================================================================================================================
#include "pass.h"
#include "pass_shortcircuit_internal.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::shortcircuit_detail {

bool RegionAnalyzer::dominates_entry(ValueId v) const {
    if (!v || v >= m.insts.size())
        return false;
    const IrInst& ins = m.insts[v];
    if (ins.flags & IF_Dead)
        return false;
    if (ins.op == Op::Const32 || ins.op == Op::Const64 || ins.op == Op::ConstBool || ins.op == Op::MaskConst ||
        ins.op == Op::MaskEntry || ins.op == Op::Entry || ins.op == Op::Undef)
        return true;
    if (ins.block < in_reg.size() && in_reg[ins.block])
        return false;
    return ins.block == entry_b || (ins.block < g.blocks.size() && g.dominates(ins.block, entry_b));
}

uint32_t RegionAnalyzer::get_atom_bdd(const AtomKey& k) {
    if (auto it = atom_map.find(k); it != atom_map.end())
        return bdd.var(it->second);
    if (atoms.size() >= kMaxAtoms) {
        failed = true;
        return 0;
    }
    const uint32_t id = uint32_t(atoms.size());
    atoms.push_back(k);
    atom_map.emplace(k, id);
    return bdd.var(id);
}

uint32_t RegionAnalyzer::get_or_add_load(const CanonLoadKey& lk, ValueId sample_vid) {
    if (auto it = load_map.find(lk); it != load_map.end())
        return it->second;
    if (canon_loads.size() >= kMaxCanonicalLoads) {
        failed = true;
        return 0;
    }
    const uint32_t id = uint32_t(canon_loads.size());
    canon_loads.push_back(lk);
    load_sample_vid.push_back(sample_vid);
    hit_specs.emplace_back();
    load_used_rfl.push_back(false);
    load_cond.push_back(0);
    prec_edges.emplace_back();
    load_map.emplace(lk, id);
    return id;
}

ValDist RegionAnalyzer::merge_dist(const ValDist& raw) {
    std::map<ExprId, uint32_t> acc;
    for (const auto& [e, cb] : raw) {
        if (cb == 0)
            continue;
        uint32_t& slot = acc[e];
        slot = bdd.bor(slot, cb);
    }
    ValDist out;
    out.reserve(acc.size());
    for (const auto& [e, cb] : acc)
        if (cb != 0)
            out.push_back({e, cb});
    return out;
}

// Check pairwise agreement across multiple incoming distributions on possibly overlapping masks!
bool RegionAnalyzer::merge_agreeing(const std::vector<ValDist>& parts, ValDist& out) {
    std::map<ExprId, uint32_t> acc;
    uint32_t covered = 0;
    for (const ValDist& part : parts) {
        for (const auto& [e, cb] : part) {
            if (cb == 0)
                continue;
            const uint32_t overlap = bdd.band(cb, covered);
            if (overlap != 0) {
                const uint32_t prev_e = acc.count(e) ? acc[e] : 0u;
                if (bdd.band(overlap, prev_e) != overlap)
                    return false; // Disagreement on overlapping active lanes!
            }
            acc[e] = bdd.bor(acc[e], cb);
            covered = bdd.bor(covered, cb);
            if (bdd.overflow)
                return false;
        }
    }
    out.clear();
    out.reserve(acc.size());
    for (const auto& [e, cb] : acc)
        if (cb != 0)
            out.push_back({e, cb});
    return true;
}

// Classify scalar vs SIMT mode before symbolic evaluation:
// Scalar mode iff:
//   - Every BufLoad/BufLoadFmt in reg has wave-uniform exec_b1 (ConstBool(true) or identical Scope >= ConsoleWave),
//   - Zero LaneSelects in reg, AND
//   - All CondBranches in E|reg are wave-uniform (not MaskAny of a per-lane mask).
// SIMT mode iff:
//   - Zero ReadFirstLane in reg, AND
//   - Every CondBranch in E|reg is MaskAny / LNot(MaskAny) or wave-uniform.
bool RegionAnalyzer::classify_mode() {
    bool any_rfl = false;
    bool any_lane_select = false;
    bool any_per_lane_load_exec = false;
    for (BlockId b : topo) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::ReadFirstLane)
                any_rfl = true;
            else if (ins.op == Op::LaneSelect)
                any_lane_select = true;
            else if (is_candidate_load_op(ins.op)) {
                if (ins.extra.size() < 4)
                    return false;
                // Reject D16 loads with old_dst0 (extra.size() > 4) and GLC coherent loads (S2: SIMT mode may
                // issue loads under widened active bounds).
                if ((ins.flags & (IF_D16 | IF_Glc)) || ins.extra.size() > 4)
                    return false;
                const ValueId exec_v = ins.extra[3];
                bool cb = false;
                // S1: scalar mode emits exec=true, so any non-constant-true exec pushes out of scalar mode.
                if (!m.is_const_bool(exec_v, cb) || !cb)
                    any_per_lane_load_exec = true;
            }
        }
    }
    if (any_rfl && (any_lane_select || any_per_lane_load_exec))
        return false; // Mixed cross-lane + divergent SIMT: decline!
    is_scalar_mode = !any_lane_select && !any_per_lane_load_exec;
    if (!is_scalar_mode && any_rfl)
        return false;
    return true;
}

// In scalar mode, mark which Ty::Mask and bitmask-u32 values are proven wave-uniform all-0 / all-~0!
void RegionAnalyzer::compute_uniform_masks_scalar() {
    auto mark_block = [&](BlockId b) {
        for (ValueId id : m.blocks[b].phis) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.ty == Ty::Mask || ins.ty == Ty::U32) {
                bool all_ok = !ins.extra.empty();
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId iv = ins.extra[k];
                    const BlockId ib = ins.extra[k + 1];
                    if ((in_reg[ib] || ib == entry_b) && !is_uniform_mask[iv]) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok)
                    is_uniform_mask[id] = 1;
            }
        }
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::MaskConst:
                is_uniform_mask[id] = 1;
                break;
            case Op::Copy:
                is_uniform_mask[id] = is_uniform_mask[ins.args[0]];
                break;
            case Op::MaskFromLane:
                if (m.insts[ins.args[0]].scope >= Scope::ConsoleWave)
                    is_uniform_mask[id] = 1;
                break;
            case Op::MaskSelect: {
                bool a0 = false, a1 = false;
                const bool ok0 = is_uniform_mask[ins.args[1]] || m.is_const_mask(ins.args[1], a0);
                const bool ok1 = is_uniform_mask[ins.args[2]] || m.is_const_mask(ins.args[2], a1);
                if (m.insts[ins.args[0]].scope >= Scope::ConsoleWave && ok0 && ok1)
                    is_uniform_mask[id] = 1;
                break;
            }
            case Op::MaskNot:
                is_uniform_mask[id] = is_uniform_mask[ins.args[0]];
                break;
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2: {
                bool c0 = false, c1 = false;
                const bool u0 = is_uniform_mask[ins.args[0]] || m.is_const_mask(ins.args[0], c0);
                const bool u1 = is_uniform_mask[ins.args[1]] || m.is_const_mask(ins.args[1], c1);
                if (u0 && u1)
                    is_uniform_mask[id] = 1;
                break;
            }
            case Op::MaskLo:
            case Op::MaskFromBits:
                if (m.wave == 32 && is_uniform_mask[ins.args[0]])
                    is_uniform_mask[id] = 1;
                break;
            case Op::IOr:
                if (is_uniform_mask[ins.args[0]] && is_uniform_mask[ins.args[1]])
                    is_uniform_mask[id] = 1;
                break;
            case Op::IAnd:
                if (is_uniform_mask[ins.args[0]] && is_uniform_mask[ins.args[1]])
                    is_uniform_mask[id] = 1;
                break;
            default:
                break;
            }
        }
    };
    for (ValueId id : m.entry_values) {
        if (m.insts[id].op == Op::MaskConst)
            is_uniform_mask[id] = 1;
    }
    mark_block(entry_b);
    for (BlockId b : topo)
        mark_block(b);
}

// Recognize wave-level MaskAny on a non-uniform pre-region Mask expression (e.g. mask_any(mask_andn2(%5, %2859))).
bool RegionAnalyzer::make_mask_any_atom(ValueId mask_v, uint32_t& out_bdd) {
    if (dominates_entry(mask_v)) {
        AtomKey k;
        k.kind = AtomKind::MaskAnyOp;
        k.sub = 0;
        k.a = mask_v;
        out_bdd = get_atom_bdd(k);
        return !failed;
    }
    const IrInst& ins = m.insts[mask_v];
    if (ins.op == Op::Copy)
        return make_mask_any_atom(ins.args[0], out_bdd);
    if (ins.op == Op::MaskNot && dominates_entry(ins.args[0])) {
        AtomKey k{AtomKind::MaskAnyOp, 1, ins.args[0], 0};
        out_bdd = get_atom_bdd(k);
        return !failed;
    }
    if ((ins.op == Op::MaskAndN2 || ins.op == Op::MaskAnd || ins.op == Op::MaskOr) && dominates_entry(ins.args[0]) &&
        dominates_entry(ins.args[1])) {
        uint8_t sub = (ins.op == Op::MaskAndN2) ? 2 : (ins.op == Op::MaskAnd ? 3 : 4);
        AtomKey k{AtomKind::MaskAnyOp, sub, ins.args[0], ins.args[1]};
        out_bdd = get_atom_bdd(k);
        return !failed;
    }
    return false;
}

uint32_t RegionAnalyzer::make_icmp_bdd(uint8_t sub, const ValDist& p0, const ValDist& p1) {
    uint32_t res = 0;
    auto dom_ok = [&](ValueId v) { return dominates_entry(v); };
    for (const auto& [e0, c0] : p0) {
        for (const auto& [e1, c1] : p1) {
            const uint32_t cc = bdd.band(c0, c1);
            if (cc == 0)
                continue;
            uint8_t csub = 0;
            ExprId ca = 0, cb = 0;
            bool neg = false, const_res = false;
            if (!canonicalize_icmp(sub, e0, e1, arena, csub, ca, cb, neg, const_res)) {
                if (const_res)
                    res = bdd.bor(res, cc);
                continue;
            }
            uint32_t lk0 = kNo, lk1 = kNo;
            const bool ok0 = arena.inspect(ca, dom_ok, lk0);
            const bool ok1 = arena.inspect(cb, dom_ok, lk1);
            if (!ok0 || !ok1) {
                failed = true;
                return 0;
            }
            uint32_t atom_b = 0;
            if (lk0 == kNo && lk1 == kNo) {
                // Pure pre-region ICmp atom!
                if (is_scalar_mode && (!arena.is_wave_uniform(ca, m) || !arena.is_wave_uniform(cb, m))) {
                    failed = true;
                    return 0;
                }
                AtomKey k{AtomKind::ICmp, csub, ca, cb};
                atom_b = get_atom_bdd(k);
                if (neg)
                    atom_b = bdd.neg(atom_b);
            } else {
                // Load-dependent ICmp: must reference exactly ONE canonical load!
                if (is_scalar_mode && (!arena.is_wave_uniform(ca, m) || !arena.is_wave_uniform(cb, m))) {
                    failed = true;
                    return 0;
                }
                uint32_t lk = kNo;
                if (lk0 != kNo && lk1 == kNo && lk0 != kNo - 1u)
                    lk = lk0;
                else if (lk1 != kNo && lk0 == kNo && lk1 != kNo - 1u)
                    lk = lk1;
                else {
                    failed = true;
                    return 0;
                }
                // Record or match canonical hit test for load `lk`:
                // Note: canonicalize_icmp normalized EQ/NE to EQ +/- neg, so EQ(load&mask, 0) and NE(load&mask, 0)
                // have identical (csub, ca, cb) and opposite `neg`!
                HitTestSpec& spec = hit_specs[lk];
                if (!spec.valid) {
                    spec.valid = true;
                    spec.icmp_sub = csub;
                    spec.lhs = ca;
                    spec.rhs = cb;
                    atom_b = bdd.var(kHitVarBase + lk);
                    if (neg)
                        atom_b = bdd.neg(atom_b);
                } else if (spec.icmp_sub == csub && spec.lhs == ca && spec.rhs == cb) {
                    atom_b = bdd.var(kHitVarBase + lk);
                    if (neg)
                        atom_b = bdd.neg(atom_b);
                } else {
                    // A second distinct test on the same load: assign an extra hit var (causes short-circuit proof
                    // to decline unless redundant).
                    if (next_extra_hit >= kExtraHitBase + 256u) {
                        failed = true;
                        return 0;
                    }
                    atom_b = bdd.var(next_extra_hit++);
                    if (neg)
                        atom_b = bdd.neg(atom_b);
                }
            }
            res = bdd.bor(res, bdd.band(cc, atom_b));
            if (bdd.overflow || failed)
                return 0;
        }
    }
    return res;
}

uint32_t RegionAnalyzer::get_bdd(ValueId v, uint32_t ctx_mask) {
    if (failed || bdd.overflow || ctx_mask == 0)
        return 0;
    if (!v || v >= m.insts.size()) {
        failed = true;
        return 0;
    }
    const uint64_t memo_key = (uint64_t(v) << 30) | uint64_t(ctx_mask);
    if (auto it = bdd_memo.find(memo_key); it != bdd_memo.end())
        return it->second;

    const IrInst& ins = m.insts[v];
    const bool in_scope = (ins.block < in_reg.size() && in_reg[ins.block]) || ins.block == entry_b;
    uint32_t r = 0;

    const bool is_pure_bool_logic = ins.op == Op::LNot || ins.op == Op::MaskNot || ins.op == Op::LAnd ||
                                    ins.op == Op::MaskAnd || ins.op == Op::LOr || ins.op == Op::MaskOr ||
                                    ins.op == Op::LXor || ins.op == Op::MaskXor || ins.op == Op::MaskAndN2 ||
                                    ins.op == Op::MaskSelect || ins.op == Op::Select || ins.op == Op::LaneSelect;

    if (ins.op == Op::ConstBool) {
        r = ins.imm ? 1u : 0u;
    } else if (ins.op == Op::MaskConst) {
        r = ins.imm ? 1u : 0u;
    } else if (ins.op == Op::MaskEntry) {
        r = 1u;
    } else if (ins.op == Op::Copy || (!is_scalar_mode && (ins.op == Op::MaskLaneBit || ins.op == Op::MaskFromLane))) {
        r = get_bdd(ins.args[0], ctx_mask);
    } else if (!in_scope && (is_scalar_mode || !is_pure_bool_logic)) {
        if (!dominates_entry(v)) {
            failed = true;
            return 0;
        }
        if (ins.ty != Ty::B1 && ins.ty != Ty::Mask) {
            failed = true;
            return 0;
        }
        if (is_scalar_mode && (ins.ty == Ty::Mask || ins.scope < Scope::ConsoleWave)) {
            failed = true; // Non-uniform pre-region Mask/B1 cannot be a scalar boolean atom!
            return 0;
        }
        AtomKey k{AtomKind::PreBool, 0, v, 0};
        r = get_atom_bdd(k);
    } else {
        switch (ins.op) {
        case Op::LNot:
        case Op::MaskNot:
            r = bdd.neg(get_bdd(ins.args[0], ctx_mask));
            break;
        case Op::LAnd:
        case Op::MaskAnd: {
            ValueId a0 = ins.args[0], a1 = ins.args[1];
            // Evaluate non-ICmp mask operand first so ICmp gets tightened ctx_mask (exact identity A&B == A&(B|A))!
            if (m.insts[a0].op == Op::ICmp && m.insts[a1].op != Op::ICmp)
                std::swap(a0, a1);
            const uint32_t b0 = get_bdd(a0, ctx_mask);
            const uint32_t b1 = get_bdd(a1, bdd.band(ctx_mask, b0));
            r = bdd.band(b0, b1);
            break;
        }
        case Op::LOr:
        case Op::MaskOr:
            r = bdd.bor(get_bdd(ins.args[0], ctx_mask), get_bdd(ins.args[1], ctx_mask));
            break;
        case Op::LXor:
        case Op::MaskXor:
            r = bdd.bxor(get_bdd(ins.args[0], ctx_mask), get_bdd(ins.args[1], ctx_mask));
            break;
        case Op::MaskAndN2: {
            const uint32_t b0 = get_bdd(ins.args[0], ctx_mask);
            const uint32_t b1 = get_bdd(ins.args[1], bdd.band(ctx_mask, b0));
            r = bdd.band(b0, bdd.neg(b1));
            break;
        }
        case Op::MaskSelect:
        case Op::Select:
        case Op::LaneSelect: {
            const uint32_t bc = get_bdd(ins.args[0], ctx_mask);
            const uint32_t bt = get_bdd(ins.args[1], bdd.band(ctx_mask, bc));
            const uint32_t bf = get_bdd(ins.args[2], bdd.band(ctx_mask, bdd.neg(bc)));
            r = bdd.ite(bc, bt, bf);
            break;
        }
        case Op::MaskFromLane:
        case Op::MaskLaneBit:
            r = get_bdd(ins.args[0], ctx_mask);
            break;
        case Op::MaskLo:
        case Op::MaskFromBits:
            if (m.wave != 32 || (is_scalar_mode && !is_uniform_mask[v])) {
                failed = true;
                return 0;
            }
            r = get_bdd(ins.args[0], ctx_mask);
            break;
        case Op::MaskAny:
            if (is_scalar_mode) {
                if (is_uniform_mask[ins.args[0]]) {
                    r = get_bdd(ins.args[0], ctx_mask);
                } else if (!make_mask_any_atom(ins.args[0], r)) {
                    failed = true;
                    return 0;
                }
            } else {
                // SIMT mode: MaskAny is wave-level, never a per-lane bit except in CondBranch handling!
                if (dominates_entry(v)) {
                    AtomKey k{AtomKind::PreBool, 0, v, 0};
                    r = get_atom_bdd(k);
                } else {
                    failed = true;
                    return 0;
                }
            }
            break;
        case Op::IOr:
            if (is_scalar_mode && is_uniform_mask[v]) {
                r = bdd.bor(get_bdd(ins.args[0], ctx_mask), get_bdd(ins.args[1], ctx_mask));
            } else {
                failed = true;
                return 0;
            }
            break;
        case Op::IAnd:
            if (is_scalar_mode && is_uniform_mask[v]) {
                r = bdd.band(get_bdd(ins.args[0], ctx_mask), get_bdd(ins.args[1], ctx_mask));
            } else {
                failed = true;
                return 0;
            }
            break;
        case Op::ICmp: {
            const ValDist p0 = eval_on(ins.args[0], ctx_mask);
            const ValDist p1 = eval_on(ins.args[1], ctx_mask);
            r = make_icmp_bdd(ins.sub, p0, p1);
            break;
        }
        case Op::Phi: {
            if (!in_reg[ins.block]) {
                if (ins.ty != Ty::B1 && ins.ty != Ty::Mask) {
                    failed = true;
                    return 0;
                }
                if (is_scalar_mode && (ins.ty == Ty::Mask || ins.scope < Scope::ConsoleWave)) {
                    failed = true;
                    return 0;
                }
                AtomKey k{AtomKind::PreBool, 0, v, 0};
                r = get_atom_bdd(k);
                break;
            }
            if (is_scalar_mode && ins.ty == Ty::U32 && !is_uniform_mask[v]) {
                failed = true;
                return 0;
            }
            // Unified exact Phi agreement check for boolean/mask Phis!
            uint32_t acc_t = 0, acc_f = 0;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId iv = ins.extra[k];
                const BlockId ib = ins.extra[k + 1];
                const uint64_t ek = (uint64_t(ib) << 32) | uint64_t(ins.block);
                const uint32_t eb = bdd.band(ctx_mask, edge_bound[ek]);
                if (eb == 0)
                    continue;
                const uint32_t vb = get_bdd(iv, eb);
                const uint32_t vt = bdd.band(eb, vb);
                const uint32_t vf = bdd.band(eb, bdd.neg(vb));
                if (bdd.band(vt, acc_f) != 0 || bdd.band(vf, acc_t) != 0) {
                    failed = true; // Disagreement on overlapping edge bounds!
                    return 0;
                }
                acc_t = bdd.bor(acc_t, vt);
                acc_f = bdd.bor(acc_f, vf);
            }
            r = acc_t;
            break;
        }
        default:
            if (ins.block == entry_b && ins.ty == Ty::B1 && (!is_scalar_mode || ins.scope >= Scope::ConsoleWave)) {
                AtomKey k{AtomKind::PreBool, 0, v, 0};
                r = get_atom_bdd(k);
            } else {
                failed = true;
                return 0;
            }
            break;
        }
    }

    bdd_memo.emplace(memo_key, r);
    return r;
}

ValDist RegionAnalyzer::eval_bin(Op op, ValueId a0, ValueId a1, uint32_t act) {
    const ValDist p0 = eval_on(a0, act);
    ValDist out;
    for (const auto& [e0, c0] : p0) {
        const ValDist p1 = eval_on(a1, c0);
        for (const auto& [e1, c1] : p1) {
            ExprId e = 0;
            if (op == Op::IAdd)
                e = arena.mk_add(e0, e1, 1u);
            else if (op == Op::ISub)
                e = arena.mk_add(e0, e1, 0xffffffffu);
            else if (op == Op::IMul)
                e = arena.mk_mul(e0, e1);
            else if (op == Op::IOr)
                e = arena.mk_bitor({e0, e1});
            else if (op == Op::IAnd)
                e = arena.mk_bitand({e0, e1});
            out.push_back({e, c1});
        }
    }
    return merge_dist(out);
}

ValDist RegionAnalyzer::eval_on(ValueId v, uint32_t act) {
    if (failed || bdd.overflow || act == 0)
        return {};
    if (!v || v >= m.insts.size()) {
        failed = true;
        return {};
    }
    const uint64_t key = (uint64_t(v) << 30) | uint64_t(act);
    if (auto it = eval_memo.find(key); it != eval_memo.end())
        return it->second;

    ValDist r;
    const IrInst& ins = m.insts[v];
    const bool in_scope = (ins.block < in_reg.size() && in_reg[ins.block]) || ins.block == entry_b;

    if (ins.op == Op::Const32) {
        r = {{arena.mk_const(uint32_t(ins.imm)), act}};
    } else if (ins.op == Op::Copy) {
        r = eval_on(ins.args[0], act);
    } else if (ins.op == Op::Extract) {
        const IrInst& src = m.insts[ins.args[0]];
        if (ins.sub == 0 && src.op == Op::IAddCarry &&
            ((src.block < in_reg.size() && in_reg[src.block]) || src.block == entry_b)) {
            r = eval_bin(Op::IAdd, src.args[0], src.args[1], act);
        } else if (ins.sub == 0 && src.op == Op::ISubBorrow &&
                   ((src.block < in_reg.size() && in_reg[src.block]) || src.block == entry_b)) {
            r = eval_bin(Op::ISub, src.args[0], src.args[1], act);
        } else if (auto it = load_vid_to_k.find(ins.args[0]); it != load_vid_to_k.end()) {
            r = {{arena.mk_load_res(it->second, ins.sub, false), act}};
        } else if (src.op == Op::UboLoad && dominates_entry(src.args[0])) {
            r = {{arena.mk_ubo(src.args[0], src.imm, ins.sub, src.nresults), act}};
        } else {
            r = {{arena.mk_leaf(v), act}};
        }
    } else if (!in_scope) {
        r = {{arena.mk_leaf(v), act}};
    } else {
        switch (ins.op) {
        case Op::LaneSelect:
        case Op::Select: {
            const uint32_t c = get_bdd(ins.args[0], act);
            const uint32_t at = bdd.band(act, c);
            const uint32_t af = bdd.band(act, bdd.neg(c));
            ValDist combined = eval_on(ins.args[1], at);
            ValDist fpart = eval_on(ins.args[2], af);
            combined.insert(combined.end(), fpart.begin(), fpart.end());
            r = merge_dist(combined);
            break;
        }
        case Op::Phi: {
            if (!in_reg[ins.block]) {
                r = {{arena.mk_leaf(v), act}};
                break;
            }
            std::vector<ValDist> parts;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId iv = ins.extra[k];
                const BlockId ib = ins.extra[k + 1];
                const uint64_t ek = (uint64_t(ib) << 32) | uint64_t(ins.block);
                const uint32_t eb = bdd.band(act, edge_bound[ek]);
                if (eb != 0)
                    parts.push_back(eval_on(iv, eb));
            }
            if (!merge_agreeing(parts, r)) {
                failed = true;
                return {};
            }
            break;
        }
        case Op::ReadFirstLane: {
            if (!in_reg[ins.block]) {
                r = {{arena.mk_leaf(v), act}};
                break;
            }
            if (!is_scalar_mode) {
                failed = true;
                return {};
            }
            // S3: prove the ReadFirstLane exec mask is wave-uniform all-ones on `act` so re-emitting
            // ReadFirstLane(..., cmask(true)) reads the exact same lane 0.
            const uint32_t rfl_mask_b = get_bdd(ins.args[1], act);
            if (failed || bdd.overflow || bdd.band(act, rfl_mask_b) != act) {
                failed = true;
                return {};
            }
            const ValDist inner = eval_on(ins.args[0], act);
            for (const auto& [e, cb] : inner) {
                const Expr& ex = arena.exprs[e];
                if (ex.kind == ExprKind::LoadRes) {
                    load_used_rfl[ex.load_k] = true;
                    r.push_back({arena.mk_load_res(ex.load_k, ex.sub, true), cb});
                } else if (arena.is_wave_uniform(e, m)) {
                    r.push_back({e, cb});
                } else {
                    failed = true;
                    return {};
                }
            }
            r = merge_dist(r);
            break;
        }
        case Op::IAdd:
        case Op::ISub:
        case Op::IMul:
        case Op::IOr:
        case Op::IAnd:
            r = eval_bin(ins.op, ins.args[0], ins.args[1], act);
            break;
        case Op::IAdd3:
        case Op::IOr3: {
            const ValDist p0 = eval_on(ins.args[0], act);
            ValDist out;
            for (const auto& [e0, c0] : p0) {
                const ValDist p1 = eval_on(ins.args[1], c0);
                for (const auto& [e1, c1] : p1) {
                    const ValDist p2 = eval_on(ins.args[2], c1);
                    for (const auto& [e2, c2] : p2) {
                        const ExprId e = (ins.op == Op::IAdd3) ? arena.mk_add(arena.mk_add(e0, e1), e2)
                                                               : arena.mk_bitor({e0, e1, e2});
                        out.push_back({e, c2});
                    }
                }
            }
            r = merge_dist(out);
            break;
        }
        default:
            r = {{arena.mk_leaf(v), act}};
            break;
        }
    }

    eval_memo.emplace(key, r);
    return r;
}

// Propagate exact edge_bound out of block `b` (either entry_b with rb=1, or a block in topo with rb=reach[b]).
void RegionAnalyzer::propagate_term(BlockId b, uint32_t rb, const std::vector<uint32_t>& cur_loaded,
                                    std::vector<std::vector<uint32_t>>& loaded_before) {
    const IrBlock& B = m.blocks[b];
    if (!B.term)
        return;
    const IrInst& tm = m.insts[B.term];
    auto push_edge = [&](BlockId s, uint32_t eb) {
        const uint64_t ek = (uint64_t(b) << 32) | uint64_t(s);
        edge_bound[ek] = bdd.bor(edge_bound[ek], eb);
        if (s < in_reg.size() && in_reg[s]) {
            auto& dst = loaded_before[s];
            if (dst.size() < cur_loaded.size())
                dst.resize(cur_loaded.size(), 0);
            for (size_t k = 0; k < cur_loaded.size(); k++) {
                if (cur_loaded[k] != 0)
                    dst[k] = bdd.bor(dst[k], bdd.band(cur_loaded[k], eb));
            }
        }
    };

    if (tm.op == Op::Branch) {
        push_edge(BlockId(tm.imm), rb);
        return;
    }
    if (tm.op != Op::CondBranch) {
        failed = true;
        return;
    }

    const BlockId t_blk = cbranch_taken(tm.imm);
    const BlockId f_blk = cbranch_fall(tm.imm);
    const ValueId cond_v = tm.args[0];

    if (is_scalar_mode) {
        const uint32_t cb = get_bdd(cond_v, rb);
        push_edge(t_blk, bdd.band(rb, cb));
        push_edge(f_blk, bdd.band(rb, bdd.neg(cb)));
        return;
    }

    // SIMT mode: check for MaskAny(m) or LNot(MaskAny(m))!
    ValueId cur = cond_v;
    bool inv = false;
    while (cur && cur < m.insts.size()) {
        const IrInst& ci = m.insts[cur];
        if (ci.op == Op::Copy) {
            cur = ci.args[0];
        } else if (ci.op == Op::LNot) {
            inv = !inv;
            cur = ci.args[0];
        } else {
            break;
        }
    }
    if (cur && cur < m.insts.size() && m.insts[cur].op == Op::MaskAny) {
        const ValueId mask_v = m.insts[cur].args[0];
        const uint32_t mb = get_bdd(mask_v, rb);
        // If !inv: taken = MaskAny(m) -> any lane (rb); fall = !MaskAny(m) -> ALL lanes have ~m (rb & ~mb)!
        // If inv:  taken = !MaskAny(m) -> ALL lanes have ~m (rb & ~mb); fall = MaskAny(m) -> any lane (rb)!
        if (!inv) {
            push_edge(t_blk, rb);
            push_edge(f_blk, bdd.band(rb, bdd.neg(mb)));
        } else {
            push_edge(t_blk, bdd.band(rb, bdd.neg(mb)));
            push_edge(f_blk, rb);
        }
    } else if (m.insts[cond_v].scope >= Scope::ConsoleWave) {
        const uint32_t cb = get_bdd(cond_v, rb);
        push_edge(t_blk, bdd.band(rb, cb));
        push_edge(f_blk, bdd.band(rb, bdd.neg(cb)));
    } else {
        push_edge(t_blk, rb);
        push_edge(f_blk, rb);
    }
}

bool RegionAnalyzer::prove(uint32_t min_loads) {
    if (!classify_mode())
        return false;
    if (is_scalar_mode)
        compute_uniform_masks_scalar();

    std::vector<std::vector<uint32_t>> loaded_before(m.blocks.size());
    std::vector<uint32_t> empty_loaded;
    reach[entry_b] = 1u;
    propagate_term(entry_b, 1u, empty_loaded, loaded_before);
    if (failed || bdd.overflow)
        return false;

    auto dom_ok = [&](ValueId v) { return dominates_entry(v); };

    for (BlockId b : topo) {
        uint32_t rb = 0;
        for (BlockId p : m.blocks[b].preds) {
            const uint64_t ek = (uint64_t(p) << 32) | uint64_t(b);
            rb = bdd.bor(rb, edge_bound[ek]);
        }
        reach[b] = rb;
        if (rb == 0)
            continue;

        std::vector<uint32_t> cur_loaded = loaded_before[b];
        bool blk_had_load = false;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (!is_candidate_load_op(ins.op)) {
                // Register hit tests that only feed a LaneSelect (e.g. the last corner in a SIMT tree)!
                if (!is_scalar_mode && blk_had_load && ins.op == Op::LaneSelect) {
                    (void)get_bdd(ins.args[0], rb);
                    if (failed || bdd.overflow)
                        return false;
                }
                continue;
            }

            uint32_t act = rb;
            if (is_scalar_mode) {
                bool cb = false;
                if (!m.is_const_bool(ins.extra[3], cb)) {
                    failed = true;
                    return false;
                }
                act = cb ? rb : 0u;
            } else {
                act = bdd.band(rb, get_bdd(ins.extra[3], rb));
            }
            if (failed || bdd.overflow)
                return false;
            if (act == 0)
                continue; // Provably unreachable/dead load site!
            blk_had_load = true;

            CanonLoadKey lk;
            lk.op = ins.op;
            lk.sub = ins.sub;
            lk.flags = ins.flags & 0xffffu;
            lk.imm = ins.imm;

            auto resolve_unique = [&](ValueId op_v, ExprId& out_e) -> bool {
                const ValDist dist = eval_on(op_v, act);
                if (failed || bdd.overflow || dist.size() != 1)
                    return false;
                out_e = dist[0].first;
                uint32_t ref_lk = kNo;
                if (!arena.inspect(out_e, dom_ok, ref_lk) || ref_lk != kNo)
                    return false;
                if (is_scalar_mode && !arena.is_wave_uniform(out_e, m))
                    return false;
                return true;
            };

            for (int d = 0; d < 4; d++)
                if (!resolve_unique(ins.args[d], lk.d[d]))
                    return false;
            if (!resolve_unique(ins.extra[0], lk.vidx) || !resolve_unique(ins.extra[1], lk.voff) ||
                !resolve_unique(ins.extra[2], lk.soff))
                return false;

            const uint32_t lidx = get_or_add_load(lk, id);
            if (failed || bdd.overflow)
                return false;
            total_load_sites++;

            if (bdd.band(load_cond[lidx], act) != 0)
                return false;
            load_cond[lidx] = bdd.bor(load_cond[lidx], act);

            if (cur_loaded.size() <= lidx)
                cur_loaded.resize(lidx + 1, 0);
            for (uint32_t prev_k = 0; prev_k < cur_loaded.size(); prev_k++) {
                if (prev_k != lidx && cur_loaded[prev_k] != 0 && bdd.band(cur_loaded[prev_k], act) != 0)
                    prec_edges[prev_k].insert(lidx);
            }
            cur_loaded[lidx] = bdd.bor(cur_loaded[lidx], act);
            load_vid_to_k.emplace(id, lidx);
        }

        propagate_term(b, rb, cur_loaded, loaded_before);
        if (failed || bdd.overflow)
            return false;
    }

    const uint32_t K = uint32_t(canon_loads.size());
    if (K == 0 || total_load_sites < min_loads || total_load_sites < 4u * K)
        return false;

    // Every canonical load must have a valid hit test (or no load-dependent hits at all -> not a short-circuit).
    for (uint32_t k = 0; k < K; k++)
        if (!hit_specs[k].valid)
            return false;

    // Topological sort of the K loads by precedence edges.
    std::vector<uint32_t> lindeg(K, 0);
    for (uint32_t u = 0; u < K; u++)
        for (uint32_t v : prec_edges[u])
            lindeg[v]++;
    std::queue<uint32_t> lq;
    for (uint32_t k = 0; k < K; k++)
        if (lindeg[k] == 0)
            lq.push(k);
    load_order.clear();
    while (!lq.empty()) {
        const uint32_t u = lq.front();
        lq.pop();
        load_order.push_back(u);
        for (uint32_t v : prec_edges[u])
            if (--lindeg[v] == 0)
                lq.push(v);
    }
    if (load_order.size() != K)
        return false;

    // Compute G[k] = load_cond[k]|_{h = false} and verify exact short-circuit formula!
    guard_bdd.assign(K, 0);
    uint32_t no_prior = 1u;
    for (uint32_t k : load_order) {
        const uint32_t gk = bdd.restrict_false_ge(load_cond[k], kHitVarBase);
        if (bdd.overflow || gk == 0 || bdd.count_nodes(gk, kMaxGuardBddNodes) > kMaxGuardBddNodes)
            return false;
        guard_bdd[k] = gk;
        const uint32_t expected = bdd.band(gk, no_prior);
        if (load_cond[k] != expected)
            return false;
        no_prior = bdd.band(no_prior, bdd.neg(bdd.band(gk, bdd.var(kHitVarBase + k))));
        if (bdd.overflow)
            return false;
    }
    no_hit_bdd = no_prior;
    any_hit_bdd = bdd.neg(no_prior);

    // Verify exit reachability & every live-out Exit Phi!
    const size_t nex = exits.size();
    exit_reach.assign(nex, 0);
    exit_hit_cond.assign(nex, 0);
    exit_miss_cond.assign(nex, 0);
    exit_phi_exprs.resize(nex);

    const uint32_t g_any = bdd.exists_ge(any_hit_bdd, kHitVarBase);
    uint32_t total_exit_reach = 0;

    for (size_t i = 0; i < nex; i++) {
        const BlockId x = exits[i];
        uint32_t rx = 0;
        for (BlockId p : m.blocks[x].preds) {
            if (in_reg[p] || p == entry_b) {
                const uint64_t ek = (uint64_t(p) << 32) | uint64_t(x);
                rx = bdd.bor(rx, edge_bound[ek]);
            }
        }
        if (is_scalar_mode && bdd.band(total_exit_reach, rx) != 0)
            return false;
        total_exit_reach = bdd.bor(total_exit_reach, rx);
        exit_reach[i] = rx;

        if (nex == 1) {
            if (rx != 1u)
                return false;
            exit_hit_cond[i] = 1u;
            exit_miss_cond[i] = 1u;
        } else {
            if (!is_scalar_mode)
                return false;
            const uint32_t bi = bdd.restrict_false_ge(rx, kHitVarBase);
            const uint32_t ai_raw = bdd.exists_ge(bdd.band(rx, any_hit_bdd), kHitVarBase);
            const uint32_t recon = bdd.bor(bdd.band(any_hit_bdd, ai_raw), bdd.band(no_hit_bdd, bi));
            if (bdd.overflow || recon != rx)
                return false;
            const uint32_t ai = bdd.cofactor_mod(ai_raw, g_any);
            if (bdd.overflow || bdd.band(ai, any_hit_bdd) != bdd.band(rx, any_hit_bdd))
                return false;
            if (bdd.count_nodes(ai, kMaxGuardBddNodes) > kMaxGuardBddNodes ||
                bdd.count_nodes(bi, kMaxGuardBddNodes) > kMaxGuardBddNodes)
                return false;
            exit_hit_cond[i] = ai;
            exit_miss_cond[i] = bi;
        }

        // Verify every live Phi in exit x!
        const uint32_t rx_hit = bdd.band(rx, any_hit_bdd);
        const uint32_t rx_miss = bdd.band(rx, no_hit_bdd);
        for (ValueId pid : m.blocks[x].phis) {
            const IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            if (pins.ty != Ty::U32)
                return false;

            std::vector<ValDist> hit_parts, miss_parts;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const ValueId iv = pins.extra[k];
                const BlockId ib = pins.extra[k + 1];
                if (!in_reg[ib] && ib != entry_b)
                    continue;
                const uint64_t ek = (uint64_t(ib) << 32) | uint64_t(x);
                const uint32_t eb = edge_bound[ek];
                const uint32_t eb_h = bdd.band(eb, any_hit_bdd);
                const uint32_t eb_m = bdd.band(eb, no_hit_bdd);
                if (eb_h != 0)
                    hit_parts.push_back(eval_on(iv, eb_h));
                if (eb_m != 0)
                    miss_parts.push_back(eval_on(iv, eb_m));
                if (failed || bdd.overflow)
                    return false;
            }
            ValDist vh_dist, vm_dist;
            if (!merge_agreeing(hit_parts, vh_dist) || !merge_agreeing(miss_parts, vm_dist))
                return false;

            ExprId vh = kNo, vm = kNo;
            if (rx_hit != 0) {
                if (vh_dist.size() != 1 || vh_dist[0].second != rx_hit)
                    return false;
                vh = vh_dist[0].first;
                uint32_t ref_lk = kNo;
                if (!arena.inspect(vh, dom_ok, ref_lk) || ref_lk != kNo)
                    return false;
            }
            if (rx_miss != 0) {
                if (vm_dist.size() != 1 || vm_dist[0].second != rx_miss)
                    return false;
                vm = vm_dist[0].first;
                uint32_t ref_lk = kNo;
                if (!arena.inspect(vm, dom_ok, ref_lk) || ref_lk != kNo)
                    return false;
            }
            exit_phi_exprs[i].push_back({vh, vm});
        }
    }

    if (total_exit_reach != 1u)
        return false;

    // Verify all hit-test expressions and all atoms in guards/exit conds are synthesizable!
    for (uint32_t k : load_order) {
        uint32_t lk0 = kNo, lk1 = kNo;
        if (!arena.inspect(hit_specs[k].lhs, dom_ok, lk0) || !arena.inspect(hit_specs[k].rhs, dom_ok, lk1))
            return false;
    }
    return !failed && !bdd.overflow;
}

// -------------------------------------------------------------------------------------------------------------------
// 7. Automatic Region Discovery
// -------------------------------------------------------------------------------------------------------------------
struct DiscoveredRegion {
    BlockId entry_b = 0;
    std::vector<BlockId> topo;
    std::vector<uint8_t> in_reg;
    std::vector<BlockId> exits;
    std::vector<uint8_t> is_exit;
};

std::vector<DiscoveredRegion> discover_regions(const IrModule& m, const Cfg& g, uint32_t min_loads) {
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<DiscoveredRegion> out;

    // 1. Compute enclosing loop-header set hash per block so we never cross loop boundaries.
    std::vector<uint64_t> loop_sig(nb, 0);
    std::vector<uint8_t> has_back(nb, 0);
    for (uint64_t e : g.back) {
        const uint32_t u = uint32_t(e >> 32), h = uint32_t(e);
        if (u >= nb || h >= nb)
            continue;
        has_back[u] = 1;
        const uint64_t hmix = (uint64_t(h) + 1ull) * 0x9e3779b97f4a7c15ull;
        std::vector<uint8_t> vis(nb, 0);
        std::queue<uint32_t> q;
        vis[h] = 1;
        loop_sig[h] ^= hmix;
        if (!vis[u]) {
            vis[u] = 1;
            loop_sig[u] ^= hmix;
            q.push(u);
        }
        while (!q.empty()) {
            const uint32_t x = q.front();
            q.pop();
            for (BlockId p : m.blocks[x].preds) {
                if (p < nb && !vis[p]) {
                    vis[p] = 1;
                    loop_sig[p] ^= hmix;
                    q.push(p);
                }
            }
        }
    }

    // 2. Classify clean blocks and load-containing blocks.
    std::vector<uint8_t> clean(nb, 0), has_load(nb, 0);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead || !B.term || g.blocks[b].header || has_back[b])
            continue;
        const Op top = m.insts[B.term].op;
        if (top != Op::Branch && top != Op::CondBranch)
            continue;
        bool ok = true;
        bool hl = false;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (is_disallowed_in_region(ins.op)) {
                ok = false;
                break;
            }
            if (is_candidate_load_op(ins.op))
                hl = true;
        }
        if (ok) {
            clean[b] = 1;
            has_load[b] = hl ? 1 : 0;
        }
    }

    // 3. Mark clean blocks that can reach a clean load block without leaving clean blocks at the same loop depth.
    std::vector<uint8_t> crl = has_load;
    for (auto it = m.rpo.rbegin(); it != m.rpo.rend(); ++it) {
        const BlockId b = *it;
        if (!clean[b] || crl[b])
            continue;
        for (BlockId s : m.blocks[b].succs) {
            if (s < nb && crl[s] && loop_sig[s] == loop_sig[b]) {
                crl[b] = 1;
                break;
            }
        }
    }

    // 4. Connected components of crl blocks at the same loop depth.
    std::vector<int32_t> comp_id(nb, -1);
    std::vector<std::vector<BlockId>> comps;
    for (BlockId b : m.rpo) {
        if (!crl[b] || comp_id[b] >= 0)
            continue;
        const int32_t cid = int32_t(comps.size());
        comps.emplace_back();
        std::queue<BlockId> q;
        comp_id[b] = cid;
        q.push(b);
        while (!q.empty()) {
            const BlockId u = q.front();
            q.pop();
            comps.back().push_back(u);
            auto try_add = [&](BlockId v) {
                if (v < nb && crl[v] && comp_id[v] < 0 && loop_sig[v] == loop_sig[u]) {
                    comp_id[v] = cid;
                    q.push(v);
                }
            };
            for (BlockId s : m.blocks[u].succs)
                try_add(s);
            for (BlockId p : m.blocks[u].preds)
                try_add(p);
        }
    }

    // Check which blocks have shell_returns (never delete a block with a ShellReturnState).
    std::vector<uint8_t> has_shell_ret(nb, 0);
    for (const ShellReturnState& sr : m.shell_returns)
        if (sr.block < nb)
            has_shell_ret[sr.block] = 1;

    // 5. For each component with >= min_loads load blocks, compute LCA entry E, strictly-dominated clean region R,
    //    verify acyclicity & zero escaping non-Phi uses.
    for (const auto& nodes : comps) {
        std::vector<BlockId> lblocks;
        for (BlockId u : nodes)
            if (has_load[u])
                lblocks.push_back(u);
        if (lblocks.size() < min_loads)
            continue;

        // Dominator-tree LCA of all load blocks in this component.
        BlockId lca = lblocks[0];
        for (size_t i = 1; i < lblocks.size(); i++) {
            uint32_t a = lca, c = lblocks[i];
            while (a != c) {
                while (g.blocks[a].rpo > g.blocks[c].rpo)
                    a = g.blocks[a].idom;
                while (g.blocks[c].rpo > g.blocks[a].rpo)
                    c = g.blocks[c].idom;
            }
            lca = a;
        }
        if (lca >= nb || m.blocks[lca].dead || g.blocks[lca].header || has_back[lca] ||
            loop_sig[lca] != loop_sig[lblocks[0]])
            continue;
        const Op lca_top = m.blocks[lca].term ? m.insts[m.blocks[lca].term].op : Op::Invalid;
        if (lca_top != Op::Branch && lca_top != Op::CondBranch)
            continue;

        // Collect reg = clean blocks strictly dominated by lca, same loop, reachable from lca via such blocks.
        std::vector<uint8_t> in_reg(nb, 0);
        std::queue<BlockId> q;
        std::vector<BlockId> reg_list;
        for (BlockId s : m.blocks[lca].succs) {
            if (s < nb && s != lca && !in_reg[s] && clean[s] && !has_shell_ret[s] && loop_sig[s] == loop_sig[lca] &&
                g.dominates(lca, s)) {
                in_reg[s] = 1;
                q.push(s);
                reg_list.push_back(s);
            }
        }
        while (!q.empty()) {
            const BlockId u = q.front();
            q.pop();
            for (BlockId s : m.blocks[u].succs) {
                if (s < nb && s != lca && !in_reg[s] && clean[s] && !has_shell_ret[s] && loop_sig[s] == loop_sig[lca] &&
                    g.dominates(lca, s)) {
                    in_reg[s] = 1;
                    q.push(s);
                    reg_list.push_back(s);
                }
            }
        }
        if (reg_list.size() < min_loads)
            continue;

        // Verify all predecessors of every block in reg are in reg | {lca}, and compute exits.
        bool single_entry_ok = true;
        std::vector<uint8_t> is_exit(nb, 0);
        std::vector<BlockId> exits;
        std::vector<uint32_t> indeg(nb, 0);
        for (BlockId u : reg_list) {
            for (BlockId p : m.blocks[u].preds) {
                if (p != lca && !in_reg[p]) {
                    single_entry_ok = false;
                    break;
                }
            }
            if (!single_entry_ok)
                break;
            for (BlockId s : m.blocks[u].succs) {
                if (in_reg[s]) {
                    indeg[s]++;
                } else if (!is_exit[s]) {
                    is_exit[s] = 1;
                    exits.push_back(s);
                }
            }
        }
        for (BlockId s : m.blocks[lca].succs) {
            if (!in_reg[s] && !is_exit[s]) {
                is_exit[s] = 1;
                exits.push_back(s);
            }
        }
        if (!single_entry_ok || exits.empty() || exits.size() > kMaxExits)
            continue;
        if (is_exit[lca])
            continue; // Cycle back to lca!

        // Topological sort of reg (proves acyclicity!).
        std::vector<BlockId> topo;
        topo.reserve(reg_list.size());
        std::queue<BlockId> tq;
        for (BlockId u : reg_list)
            if (indeg[u] == 0)
                tq.push(u);
        while (!tq.empty()) {
            const BlockId u = tq.front();
            tq.pop();
            topo.push_back(u);
            for (BlockId s : m.blocks[u].succs)
                if (in_reg[s] && --indeg[s] == 0)
                    tq.push(s);
        }
        if (topo.size() != reg_list.size())
            continue; // Cyclic!

        // Check zero escaping uses from reg outside Exit Phis!
        bool bad_escape = false;
        auto check_val_not_in_reg = [&](ValueId v) {
            if (v && v < m.insts.size()) {
                const BlockId def_b = m.insts[v].block;
                if (def_b < nb && in_reg[def_b])
                    bad_escape = true;
            }
        };
        for (BlockId b : m.rpo) {
            if (in_reg[b])
                continue;
            const IrBlock& B = m.blocks[b];
            for (ValueId id : B.phis) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId iv = ins.extra[k];
                    const BlockId ib = ins.extra[k + 1];
                    if (iv && iv < m.insts.size() && m.insts[iv].block < nb && in_reg[m.insts[iv].block]) {
                        if (!is_exit[b] || (!in_reg[ib] && ib != lca))
                            bad_escape = true;
                    }
                }
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (ValueId a : ins.args)
                    check_val_not_in_reg(a);
                for (ValueId a : ins.extra)
                    check_val_not_in_reg(a);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args)
                    check_val_not_in_reg(a);
            }
            if (bad_escape)
                break;
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            check_val_not_in_reg(sr.exec);
            check_val_not_in_reg(sr.scc);
            for (const auto& [r, v] : sr.regs)
                check_val_not_in_reg(v);
        }
        if (bad_escape)
            continue;

        out.push_back({lca, std::move(topo), std::move(in_reg), std::move(exits), std::move(is_exit)});
    }

    return out;
}

} // namespace xlat::ir::shortcircuit_detail

namespace xlat::ir {

using namespace shortcircuit_detail;

bool pass_shortcircuit(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    // S4: MaskEntry is treated as constant 1; sound for compute where no host invocation exists outside launch mask.
    if (m.stage != Stage::compute)
        return false;
    const uint32_t min_loads = opts.shortcircuit_min_loads ? opts.shortcircuit_min_loads : 64u;

    // Fast gate: count live candidate buffer loads across the module.
    uint32_t total_loads = 0;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && is_candidate_load_op(ins.op))
                total_loads++;
        }
    }
    if (total_loads < min_loads)
        return false;

    bool any_changed = false;

    // Iterate so multiple independent regions in the same shader (e.g. 22813 r1 & r2) are each collapsed cleanly
    // with a fresh Cfg between rewrites!
    for (uint32_t round = 0; round < 16; round++) {
        auto regions = discover_regions(m, g, min_loads);
        bool round_changed = false;
        for (auto& dr : regions) {
            const uint32_t reg_blocks = uint32_t(dr.topo.size());
            RegionAnalyzer analyzer(m, g, dr.entry_b, std::move(dr.topo), std::move(dr.in_reg), std::move(dr.exits),
                                    std::move(dr.is_exit));
            if (analyzer.prove(min_loads)) {
                synthesize_shortcircuit_region(analyzer);
                refresh_ir_cfg(m, g);
                any_changed = true;
                round_changed = true;
                if (st) {
                    st->shortcircuit_regions++;
                    st->shortcircuit_blocks_removed += reg_blocks;
                }
                break; // Re-discover on refreshed CFG for any remaining regions!
            }
        }
        if (!round_changed)
            break;
    }

    return any_changed;
}

} // namespace xlat::ir
