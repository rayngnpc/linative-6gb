// Parametric SESE region matching, prefix/suffix hoisting, and outlining for pass_outline.
#include "pass_outline_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_set>

namespace xlat::ir::outline_detail {

// ===================================================================================================================
// Parametric SESE Region Merging (for large CFG-topology-identical regions with >=60% shared blocks).
// Identical blocks are emitted once; differing blocks dispatch on a workgroup-uniform U32 variant_id Op::Param
// (Const32(j) at each call site C_j) and merge cross-block values via Phis at their join block.
// ===================================================================================================================

bool block_inst_exact_match(const IrModule& m, const RegionCand& A, const RegionCand& B, uint32_t bi, size_t k) {
    const ValueId ia = A.body[bi][k], ib = B.body[bi][k];
    const IrInst &xa = m.insts[ia], &xb = m.insts[ib];
    if (xa.op != xb.op || xa.ty != xb.ty || xa.sub != xb.sub || xa.fp_mode != xb.fp_mode ||
        xa.nresults != xb.nresults || (xa.flags & ~IF_Dead) != (xb.flags & ~IF_Dead) || xa.imm != xb.imm ||
        xa.extra.size() != xb.extra.size() || !mem_origin_eq(m, ia, ib))
        return false;
    auto check_opnd = [&](uint32_t slot, ValueId a0, ValueId a1) -> bool {
        if ((a0 == 0) != (a1 == 0))
            return false;
        if (!a0)
            return true;
        if (m.insts[a0].ty != m.insts[a1].ty)
            return false;
        const auto pa = A.body_pos.find(a0), pb = B.body_pos.find(a1);
        const bool same_blk_a = (pa != A.body_pos.end() && pa->second.first == bi);
        const bool same_blk_b = (pb != B.body_pos.end() && pb->second.first == bi);
        if (same_blk_a != same_blk_b)
            return false;
        if (same_blk_a)
            return pa->second.second == pb->second.second;
        // Cross-block or external operand: cannot be Tuple, and locked constants must match identically.
        if (m.insts[a0].ty == Ty::Tuple || m.insts[a0].ty == Ty::Void)
            return false;
        if (operand_must_lock_const(m, xa, slot, a0, a1))
            return a0 == a1 && is_module_const(m, a0);
        return true;
    };
    uint32_t start_s = 0;
    if (is_commutative_binop(xa) && xa.args[0] && xa.args[1]) {
        if ((check_opnd(0, xa.args[0], xb.args[0]) && check_opnd(1, xa.args[1], xb.args[1])) ||
            (check_opnd(0, xa.args[0], xb.args[1]) && check_opnd(1, xa.args[1], xb.args[0])))
            start_s = 2;
        else
            return false;
    }
    for (uint32_t s = start_s; s < 4; s++)
        if (!check_opnd(s, xa.args[s], xb.args[s]))
            return false;
    for (uint32_t s = 0; s < xa.extra.size(); s++)
        if (!check_opnd(4u + s, xa.extra[s], xb.extra[s]))
            return false;
    return true;
}

bool block_bodies_exact_match(const IrModule& m, const RegionCand& A, const RegionCand& B, uint32_t bi) {
    const auto &la = A.body[bi], &lb = B.body[bi];
    if (la.size() != lb.size())
        return false;
    for (size_t k = 0; k < la.size(); k++)
        if (!block_inst_exact_match(m, A, B, bi, k))
            return false;
    const IrInst &xta = m.insts[m.blocks[A.blocks[bi]].term], &xtb = m.insts[m.blocks[B.blocks[bi]].term];
    if (xta.op != xtb.op || xta.sub != xtb.sub || (xta.flags & ~IF_Dead) != (xtb.flags & ~IF_Dead))
        return false;
    if (xta.op == Op::CondBranch) {
        const ValueId a0 = xta.args[0], a1 = xtb.args[0];
        if (!a0 || !a1 || m.insts[a0].ty != Ty::B1 || m.insts[a1].ty != Ty::B1)
            return false;
        const auto pa = A.body_pos.find(a0), pb = B.body_pos.find(a1);
        const bool same_blk_a = (pa != A.body_pos.end() && pa->second.first == bi);
        const bool same_blk_b = (pb != B.body_pos.end() && pb->second.first == bi);
        if (same_blk_a != same_blk_b)
            return false;
        if (same_blk_a && pa->second.second != pb->second.second)
            return false;
    }
    return true;
}

// Compute the longest safe exact-matching instruction prefix across all K instances in variant block `bi`.
// Never splits a Ty::Tuple producer from any of its intra-block Op::Extract consumers.
uint32_t compute_common_prefix_len(const IrModule& m, const std::vector<RegionCand>& insts, uint32_t bi) {
    const uint32_t K = uint32_t(insts.size());
    size_t min_sz = insts[0].body[bi].size();
    for (uint32_t j = 1; j < K; j++)
        min_sz = std::min(min_sz, insts[j].body[bi].size());
    size_t pref = 0;
    while (pref < min_sz) {
        bool ok = true;
        for (uint32_t j = 1; j < K; j++) {
            if (!block_inst_exact_match(m, insts[0], insts[j], bi, pref)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            break;
        pref++;
    }
    if (pref == 0)
        return 0;
    // Ensure no Ty::Tuple defined at p < safe_pref has a consumer at index >= safe_pref in any instance j.
    std::vector<size_t> max_tuple_use(pref, 0);
    for (uint32_t j = 0; j < K; j++) {
        const auto& b = insts[j].body[bi];
        for (size_t u = 0; u < b.size(); u++) {
            const IrInst& ins = m.insts[b[u]];
            auto rec = [&](ValueId a) {
                if (!a || m.insts[a].ty != Ty::Tuple)
                    return;
                auto it = insts[j].body_pos.find(a);
                if (it != insts[j].body_pos.end() && it->second.first == bi && it->second.second < pref)
                    max_tuple_use[it->second.second] = std::max(max_tuple_use[it->second.second], u);
            };
            for (ValueId a : ins.args)
                rec(a);
            for (ValueId a : ins.extra)
                rec(a);
        }
    }
    size_t safe_pref = 0, open_until = 0;
    for (size_t k = 0; k < pref; k++) {
        if (m.insts[insts[0].body[bi][k]].ty == Ty::Tuple)
            open_until = std::max(open_until, max_tuple_use[k]);
        if (k >= open_until)
            safe_pref = k + 1;
    }
    return uint32_t(safe_pref);
}

// Compute the longest safe exact-matching instruction suffix (after `pref`) across all K instances in variant block
// `bi`, so identical trailing instructions execute ONCE in `exit_blk[bi]` instead of being cloned into every arm
// (eliminating arm bloat, join Phis, and downstream OpSelects for suffix-defined values).
uint32_t compute_common_suffix_len(const IrModule& m, const std::vector<RegionCand>& insts, uint32_t bi,
                                   uint32_t pref) {
    const uint32_t K = uint32_t(insts.size());
    size_t min_tail = SIZE_MAX;
    for (uint32_t j = 0; j < K; j++) {
        const size_t sz = insts[j].body[bi].size();
        min_tail = std::min(min_tail, sz > pref ? sz - pref : 0);
    }
    if (min_tail == 0)
        return 0;

    const RegionCand& R0 = insts[0];
    const size_t sz0 = R0.body[bi].size();
    // Walk backwards by distance-from-end `off = 1 .. min_tail`.
    // `max_allowed` shrinks if an operand at `off` differs in intra-block position (so that operand must stay BEFORE
    // the suffix). `must_include` grows if an intra-suffix Ty::Tuple operand requires its producer to also be in the
    // suffix.
    size_t max_allowed = min_tail;
    size_t must_include = 0;
    size_t safe_suf = 0;

    for (size_t off = 1; off <= max_allowed; off++) {
        const size_t k0 = sz0 - off;
        const ValueId i0 = R0.body[bi][k0];
        const IrInst& x0 = m.insts[i0];
        bool ok = true;
        size_t step_max = max_allowed;
        size_t step_must = must_include;

        for (uint32_t j = 1; j < K && ok; j++) {
            const RegionCand& Rj = insts[j];
            const size_t szj = Rj.body[bi].size();
            const size_t kj = szj - off;
            const ValueId ij = Rj.body[bi][kj];
            const IrInst& xj = m.insts[ij];
            if (x0.op != xj.op || x0.ty != xj.ty || x0.sub != xj.sub || x0.fp_mode != xj.fp_mode ||
                x0.nresults != xj.nresults || (x0.flags & ~IF_Dead) != (xj.flags & ~IF_Dead) || x0.imm != xj.imm ||
                x0.extra.size() != xj.extra.size() || !mem_origin_eq(m, i0, ij)) {
                ok = false;
                break;
            }
            auto check_opnd = [&](uint32_t slot, ValueId a0, ValueId a1, size_t& loc_max, size_t& loc_must) -> bool {
                if ((a0 == 0) != (a1 == 0))
                    return false;
                if (!a0)
                    return true;
                const Ty ty0 = m.insts[a0].ty;
                if (ty0 != m.insts[a1].ty)
                    return false;
                const auto p0 = R0.body_pos.find(a0), pj = Rj.body_pos.find(a1);
                const bool in0 = (p0 != R0.body_pos.end() && p0->second.first == bi);
                const bool inj = (pj != Rj.body_pos.end() && pj->second.first == bi);
                if (in0 && inj && (sz0 - p0->second.second) == (szj - pj->second.second)) {
                    const size_t d = sz0 - p0->second.second;
                    if (ty0 == Ty::Tuple) {
                        if (d > loc_max)
                            return false;
                        loc_must = std::max(loc_must, d);
                        return true;
                    }
                    if (ty0 == Ty::Void)
                        return false;
                    // If d > final_suf, operand crosses from middle/prefix into exit_blk[bi] -> check locked const.
                    if (operand_must_lock_const(m, x0, slot, a0, a1) && !(a0 == a1 && is_module_const(m, a0))) {
                        if (d > loc_max)
                            return false;
                        loc_must = std::max(loc_must, d);
                    }
                    return true;
                }
                // Different positions (or external): cannot be intra-suffix, so suffix must stop BEFORE either def!
                if (ty0 == Ty::Tuple || ty0 == Ty::Void)
                    return false;
                if (operand_must_lock_const(m, x0, slot, a0, a1) && !(a0 == a1 && is_module_const(m, a0)))
                    return false;
                if (in0) {
                    const size_t d0 = sz0 - p0->second.second;
                    if (d0 <= off)
                        return false;
                    loc_max = std::min(loc_max, d0 - 1);
                }
                if (inj) {
                    const size_t dj = szj - pj->second.second;
                    if (dj <= off)
                        return false;
                    loc_max = std::min(loc_max, dj - 1);
                }
                return true;
            };

            uint32_t start_s = 0;
            if (is_commutative_binop(x0) && x0.args[0] && x0.args[1]) {
                size_t m1 = step_max, u1 = step_must;
                if (check_opnd(0, x0.args[0], xj.args[0], m1, u1) && check_opnd(1, x0.args[1], xj.args[1], m1, u1)) {
                    step_max = m1;
                    step_must = u1;
                    start_s = 2;
                } else {
                    size_t m2 = step_max, u2 = step_must;
                    if (check_opnd(0, x0.args[0], xj.args[1], m2, u2) &&
                        check_opnd(1, x0.args[1], xj.args[0], m2, u2)) {
                        step_max = m2;
                        step_must = u2;
                        start_s = 2;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            for (uint32_t s = start_s; s < 4 && ok; s++)
                if (!check_opnd(s, x0.args[s], xj.args[s], step_max, step_must))
                    ok = false;
            for (uint32_t s = 0; s < x0.extra.size() && ok; s++)
                if (!check_opnd(4u + s, x0.extra[s], xj.extra[s], step_max, step_must))
                    ok = false;
        }
        if (!ok || off > step_max)
            break;
        max_allowed = step_max;
        must_include = step_must;
        if (off >= must_include)
            safe_suf = off;
    }
    return uint32_t(safe_suf);
}

bool regions_same_topology(const IrModule& m, const RegionCand& A, const RegionCand& B) {
    if (A.blocks.size() != B.blocks.size() || A.has_loop_back != B.has_loop_back ||
        A.exit_preds.size() != B.exit_preds.size())
        return false;
    for (size_t i = 0; i < A.exit_preds.size(); i++)
        if (A.loc.at(A.exit_preds[i]) != B.loc.at(B.exit_preds[i]))
            return false;
    for (size_t bi = 0; bi < A.blocks.size(); bi++) {
        const IrBlock &BA = m.blocks[A.blocks[bi]], &BB = m.blocks[B.blocks[bi]];
        if (BA.group_uniform != BB.group_uniform || BA.succs.size() != BB.succs.size())
            return false;
        for (size_t s = 0; s < BA.succs.size(); s++) {
            const uint32_t ta = BA.succs[s] == A.X ? kNo : A.loc.at(BA.succs[s]);
            const uint32_t tb = BB.succs[s] == B.X ? kNo : B.loc.at(BB.succs[s]);
            if (ta != tb)
                return false;
        }
        const IrInst &ta = m.insts[BA.term], &tb = m.insts[BB.term];
        if (ta.op != tb.op)
            return false;
        if (ta.op == Op::Branch) {
            const uint32_t s0a = BlockId(ta.imm & 0xffffffffu) == A.X ? kNo : A.loc.at(BlockId(ta.imm & 0xffffffffu));
            const uint32_t s0b = BlockId(tb.imm & 0xffffffffu) == B.X ? kNo : B.loc.at(BlockId(tb.imm & 0xffffffffu));
            if (s0a != s0b)
                return false;
        } else if (ta.op == Op::CondBranch) {
            const uint32_t t0a = cbranch_taken(ta.imm) == A.X ? kNo : A.loc.at(cbranch_taken(ta.imm));
            const uint32_t t0b = cbranch_taken(tb.imm) == B.X ? kNo : B.loc.at(cbranch_taken(tb.imm));
            const uint32_t t1a = cbranch_fall(ta.imm) == A.X ? kNo : A.loc.at(cbranch_fall(ta.imm));
            const uint32_t t1b = cbranch_fall(tb.imm) == B.X ? kNo : B.loc.at(cbranch_fall(tb.imm));
            if (t0a != t0b || t1a != t1b)
                return false;
        }
    }
    return true;
}

bool apply_parametric_outline_class(IrModule& m, const Cfg& orig_g, ParamOutlineClass& cls, PassStats* st,
                                    TraceLog log) {
    const uint32_t K = uint32_t(cls.insts.size());
    if (K < 2)
        return false;
    const RegionCand& R0 = cls.insts[0];
    const uint32_t N = uint32_t(R0.blocks.size());
    const uint32_t E = uint32_t(R0.exit_preds.size());

    std::unordered_set<BlockId> used_blocks;
    std::vector<std::unordered_set<BlockId>> in_r(K);
    for (uint32_t j = 0; j < K; j++) {
        for (BlockId b : cls.insts[j].blocks) {
            if (m.blocks[b].dead || used_blocks.count(b))
                return false;
            used_blocks.insert(b);
            in_r[j].insert(b);
        }
        if (m.blocks[cls.insts[j].X].dead)
            return false;
    }
    for (uint32_t j = 0; j < K; j++)
        if (used_blocks.count(cls.insts[j].X))
            return false;

    // Precompute safe common-prefix and common-suffix lengths for variant blocks so matching leading instructions
    // execute once in `entry_blk[bi]` and matching trailing instructions execute once in `exit_blk[bi]` (eliminating
    // duplicate arm insts, join Phis, and downstream OpSelects).
    std::vector<uint32_t> prefix_len(N, 0), suffix_len(N, 0);
    for (uint32_t bi = 0; bi < N; bi++) {
        if (!cls.shared[bi]) {
            prefix_len[bi] = compute_common_prefix_len(m, cls.insts, bi);
            suffix_len[bi] = compute_common_suffix_len(m, cls.insts, bi, prefix_len[bi]);
        }
    }
    auto is_in_suffix = [&](uint32_t j, uint32_t bi, uint32_t k) -> bool {
        return !cls.shared[bi] && suffix_len[bi] > 0 && k + suffix_len[bi] >= cls.insts[j].body[bi].size();
    };
    auto suffix_r0_val = [&](uint32_t j, uint32_t bi, uint32_t k) -> ValueId {
        const size_t off = cls.insts[j].body[bi].size() - k;
        return R0.body[bi][R0.body[bi].size() - off];
    };

    // Map each instance j's internal ValueIds -> defining block local index bi (and check no Tuple escapes).
    std::unordered_map<ValueId, std::pair<uint32_t, uint32_t>> owner_of; // v -> (j, def_bi)
    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        for (uint32_t bi = 0; bi < N; bi++) {
            for (ValueId id : Rj.body[bi])
                owner_of[id] = {j, bi};
            if (bi > 0 || Rj.has_loop_back) {
                for (ValueId pid : m.blocks[Rj.blocks[bi]].phis)
                    if (!(m.insts[pid].flags & IF_Dead))
                        owner_of[pid] = {j, bi};
            }
        }
    }

    // 1. Collect all escaping outside uses (non-X_j.phi) per instance j.
    //    Group escaping uses that come from the SAME (bi, k) in a shared block into ONE return slot across all K!
    //    Other escaping values (from variant blocks or Phis) get their own return slot (other instances return Undef).
    struct DirectRet {
        Ty ty = Ty::U32;
        std::vector<ValueId> per_j; // K entries (0 = unused by that j -> Undef)
    };
    std::vector<DirectRet> direct_rets;
    std::unordered_map<uint64_t, uint32_t> shared_ret_slot; // (bi << 32 | k) -> slot
    std::unordered_map<ValueId, uint32_t> val_to_ret_slot;  // orig ValueId in R_j -> slot
    bool escape_error = false;

    auto note_outside_use = [&](BlockId use_blk, ValueId v, bool is_phi, BlockId phi_pred) {
        if (escape_error || !v)
            return;
        auto it = owner_of.find(v);
        if (it == owner_of.end())
            return;
        const uint32_t j = it->second.first;
        const uint32_t bi = it->second.second;
        if (in_r[j].count(use_blk))
            return;
        if (is_phi && use_blk == cls.insts[j].X && in_r[j].count(phi_pred))
            return;
        const Ty vty = m.insts[v].ty;
        if (vty == Ty::Tuple || vty == Ty::Void) {
            escape_error = true;
            return;
        }
        if (val_to_ret_slot.count(v))
            return;
        if (auto bp = cls.insts[j].body_pos.find(v);
            bp != cls.insts[j].body_pos.end() &&
            (cls.shared[bi] || bp->second.second < prefix_len[bi] || is_in_suffix(j, bi, bp->second.second))) {
            const bool in_suf = is_in_suffix(j, bi, bp->second.second);
            const uint32_t idx_tag =
                in_suf ? (0x80000000u | uint32_t(cls.insts[j].body[bi].size() - bp->second.second)) : bp->second.second;
            const uint64_t key = (uint64_t(bi) << 32) | idx_tag;
            auto sit = shared_ret_slot.find(key);
            if (sit != shared_ret_slot.end()) {
                val_to_ret_slot[v] = sit->second;
                return;
            }
            const uint32_t slot = uint32_t(direct_rets.size());
            DirectRet dr;
            dr.ty = vty;
            dr.per_j.resize(K);
            for (uint32_t oj = 0; oj < K; oj++) {
                const size_t ok_idx =
                    in_suf ? (cls.insts[oj].body[bi].size() - (cls.insts[j].body[bi].size() - bp->second.second))
                           : bp->second.second;
                dr.per_j[oj] = cls.insts[oj].body[bi][ok_idx];
            }
            direct_rets.push_back(std::move(dr));
            shared_ret_slot[key] = slot;
            for (uint32_t oj = 0; oj < K; oj++)
                val_to_ret_slot[direct_rets[slot].per_j[oj]] = slot;
            return;
        }
        // Pack per-j non-shared escaping values into shared return slots by Ty across disjoint instances j!
        // Since only one instance j executes per call, j=0..K-1 can share the exact same return slots!
        for (uint32_t s = 0; s < direct_rets.size(); s++) {
            if (direct_rets[s].ty == vty && direct_rets[s].per_j[j] == 0) {
                direct_rets[s].per_j[j] = v;
                val_to_ret_slot[v] = s;
                return;
            }
        }
        const uint32_t slot = uint32_t(direct_rets.size());
        DirectRet dr;
        dr.ty = vty;
        dr.per_j.assign(K, 0);
        dr.per_j[j] = v;
        direct_rets.push_back(std::move(dr));
        val_to_ret_slot[v] = slot;
    };

    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            const IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                note_outside_use(b, pins.extra[k], true, BlockId(pins.extra[k + 1]));
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                note_outside_use(b, a, false, 0);
            for (ValueId a : ins.extra)
                note_outside_use(b, a, false, 0);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                note_outside_use(b, a, false, 0);
            for (ValueId a : tm.extra)
                note_outside_use(b, a, false, 0);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        note_outside_use(sr.block, sr.exec, false, 0);
        note_outside_use(sr.block, sr.scc, false, 0);
        for (const auto& [r, v] : sr.regs)
            note_outside_use(sr.block, v, false, 0);
    }
    if (escape_error)
        return false;

    // 2. Plan X_j.phis exit edges, packing non-passthrough X_j.phis across disjoint instances j by Ty!
    struct PXPhiPlan {
        uint32_t j = 0;
        ValueId xphi = 0;
        bool passthrough = false;
        ValueId passthrough_val = 0;
        std::vector<ValueId> vals; // E incoming values in R_j
        uint32_t ret_slot = kNo;
    };
    struct PackedXPhiRet {
        Ty ty = Ty::U32;
        std::vector<std::vector<ValueId>> vals_per_j; // K x E (empty inner vector if unused by j)
        std::vector<size_t> plan_indices;
    };
    std::vector<PXPhiPlan> xphi_plans;
    std::vector<PackedXPhiRet> packed_xphi_rets;
    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        for (ValueId px : m.blocks[Rj.X].phis) {
            const IrInst& pins = m.insts[px];
            if (pins.flags & IF_Dead)
                continue;
            PXPhiPlan pl;
            pl.j = j;
            pl.xphi = px;
            pl.vals.assign(E, 0);
            for (uint32_t e = 0; e < E; e++) {
                const BlockId u = Rj.exit_preds[e];
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    if (BlockId(pins.extra[k + 1]) == u) {
                        pl.vals[e] = pins.extra[k];
                        break;
                    }
                }
                if (!pl.vals[e] || m.insts[pl.vals[e]].ty == Ty::Tuple || m.insts[pl.vals[e]].ty == Ty::Void)
                    return false;
            }
            bool all_ext_same = !is_internal_val(m, Rj, pl.vals[0]);
            for (uint32_t e = 1; all_ext_same && e < E; e++)
                if (pl.vals[e] != pl.vals[0])
                    all_ext_same = false;
            const size_t pidx = xphi_plans.size();
            if (all_ext_same) {
                pl.passthrough = true;
                pl.passthrough_val = pl.vals[0];
            } else {
                const Ty pty = pins.ty;
                size_t chosen = packed_xphi_rets.size();
                for (size_t pi = 0; pi < packed_xphi_rets.size(); pi++) {
                    if (packed_xphi_rets[pi].ty == pty && packed_xphi_rets[pi].vals_per_j[j].empty()) {
                        chosen = pi;
                        break;
                    }
                }
                if (chosen == packed_xphi_rets.size()) {
                    PackedXPhiRet pr;
                    pr.ty = pty;
                    pr.vals_per_j.resize(K);
                    packed_xphi_rets.push_back(std::move(pr));
                }
                packed_xphi_rets[chosen].vals_per_j[j] = pl.vals;
                packed_xphi_rets[chosen].plan_indices.push_back(pidx);
            }
            xphi_plans.push_back(std::move(pl));
        }
    }
    if (direct_rets.size() + packed_xphi_rets.size() > kMaxReturns)
        return false;

    // Compute P_out[j] and check non-empty before committing.
    std::vector<std::vector<BlockId>> P_out(K);
    for (uint32_t j = 0; j < K; j++) {
        for (BlockId p : m.blocks[cls.insts[j].H].preds)
            if (!m.blocks[p].dead && !in_r[j].count(p))
                P_out[j].push_back(p);
        if (P_out[j].empty())
            return false;
    }

    // Dry-run reducibility on the base CFG topology (every variant block is an SESE diamond, which always preserves
    // reducibility if the base topology is reducible).
    {
        const BlockId kTmpPre = BlockId(m.blocks.size());
        const BlockId kTmpRet = BlockId(m.blocks.size() + (R0.has_loop_back ? 1u : 0u));
        std::vector<BlockId> tmp_blocks;
        std::vector<std::vector<BlockId>> tmp_succs;
        if (R0.has_loop_back) {
            tmp_blocks.push_back(kTmpPre);
            tmp_succs.push_back({R0.H});
        }
        for (BlockId b : R0.blocks) {
            tmp_blocks.push_back(b);
            std::vector<BlockId> sc = m.blocks[b].succs;
            for (BlockId& s : sc)
                if (s == R0.X)
                    s = kTmpRet;
            tmp_succs.push_back(std::move(sc));
        }
        tmp_blocks.push_back(kTmpRet);
        tmp_succs.push_back({});
        Cfg test_cfg;
        Structure test_st;
        if (!build_and_structure_outlined_cfg_impl(m, orig_g, tmp_blocks, tmp_succs, test_cfg, test_st, true))
            return false;
    }

    // 3. Commit phase: build C_0..C_{K-1}, H_pre (if loop), entry_blk[bi]/arm[bi][v]/exit_blk[bi], and X_ret.
    std::vector<BlockId> C_blk(K);
    for (uint32_t j = 0; j < K; j++) {
        const BlockId cid = BlockId(m.blocks.size());
        IrBlock cb;
        cb.id = cid;
        cb.preds = P_out[j];
        cb.succs = {cls.insts[j].X};
        cb.group_uniform = m.blocks[cls.insts[j].H].group_uniform;
        m.blocks.push_back(std::move(cb));
        C_blk[j] = cid;
    }

    // Record internal predecessors in local indices for every bi = 0..N-1 (deduplicated, deterministic order).
    std::vector<std::vector<uint32_t>> int_preds(N);
    for (uint32_t bi = 0; bi < N; bi++) {
        for (BlockId p : m.blocks[R0.blocks[bi]].preds) {
            auto it = R0.loc.find(p);
            if (it != R0.loc.end()) {
                if (std::find(int_preds[bi].begin(), int_preds[bi].end(), it->second) == int_preds[bi].end())
                    int_preds[bi].push_back(it->second);
            }
        }
    }

    // Save original Phis of every R_j block BEFORE mutating any block's phi list!
    std::vector<std::vector<std::vector<ValueId>>> orig_phis(K, std::vector<std::vector<ValueId>>(N));
    for (uint32_t j = 0; j < K; j++) {
        for (uint32_t bi = 0; bi < N; bi++) {
            for (ValueId pid : m.blocks[cls.insts[j].blocks[bi]].phis)
                if (!(m.insts[pid].flags & IF_Dead))
                    orig_phis[j][bi].push_back(pid);
        }
    }
    // Save original terminators of every R_j block (especially CondBranch condition ValueIds!).
    std::vector<std::vector<ValueId>> orig_cond(K, std::vector<ValueId>(N, 0));
    std::vector<std::vector<BlockId>> orig_succ_loc(N);
    for (uint32_t bi = 0; bi < N; bi++) {
        for (BlockId s : m.blocks[R0.blocks[bi]].succs)
            orig_succ_loc[bi].push_back(s == R0.X ? kNo : R0.loc.at(s));
        for (uint32_t j = 0; j < K; j++) {
            const IrInst& tm = m.insts[m.blocks[cls.insts[j].blocks[bi]].term];
            if (tm.op == Op::CondBranch)
                orig_cond[j][bi] = tm.args[0];
        }
    }

    OutlinedFn fn;
    std::vector<BlockId> entry_blk(N, kNo), exit_blk(N, kNo);
    std::vector<std::vector<BlockId>> arm_blks(N);
    std::vector<std::vector<uint32_t>> arm_of(N, std::vector<uint32_t>(K, 0));
    std::vector<std::vector<BlockId>> disp_blks(N);
    std::unordered_set<BlockId> kept_in_fn;

    auto new_blk = [&](bool gu) -> BlockId {
        const BlockId id = BlockId(m.blocks.size());
        IrBlock nb;
        nb.id = id;
        nb.group_uniform = gu;
        m.blocks.push_back(std::move(nb));
        return id;
    };

    BlockId H_pre = kNo;
    if (R0.has_loop_back)
        H_pre = new_blk(m.blocks[R0.H].group_uniform);
    const BlockId X_ret = new_blk(m.blocks[R0.X].group_uniform);

    for (uint32_t bi = 0; bi < N; bi++) {
        const bool gu = m.blocks[R0.blocks[bi]].group_uniform;
        if (cls.shared[bi]) {
            entry_blk[bi] = exit_blk[bi] = R0.blocks[bi];
            kept_in_fn.insert(R0.blocks[bi]);
        } else {
            const uint32_t V = uint32_t(cls.variants[bi].size());
            entry_blk[bi] = new_blk(gu);
            exit_blk[bi] = new_blk(gu);
            kept_in_fn.insert(entry_blk[bi]);
            kept_in_fn.insert(exit_blk[bi]);
            disp_blks[bi].push_back(entry_blk[bi]);
            for (uint32_t v = 1; v + 1 < V; v++) {
                const BlockId db = new_blk(gu);
                disp_blks[bi].push_back(db);
                kept_in_fn.insert(db);
            }
            arm_blks[bi].resize(V);
            for (uint32_t v = 0; v < V; v++) {
                const uint32_t rep_j = cls.variants[bi][v][0];
                const BlockId ab = cls.insts[rep_j].blocks[bi];
                arm_blks[bi][v] = ab;
                kept_in_fn.insert(ab);
                for (uint32_t j : cls.variants[bi][v])
                    arm_of[bi][j] = v;
            }
        }
    }

    const BlockId fn_entry = R0.has_loop_back ? H_pre : entry_blk[0];
    if (R0.has_loop_back) {
        kept_in_fn.insert(H_pre);
        m.blocks[H_pre].succs = {entry_blk[0]};
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = uint64_t(entry_blk[0]);
        m.add(H_pre, std::move(br));
    }
    kept_in_fn.insert(X_ret);
    {
        IrInst rt;
        rt.op = Op::Return;
        rt.ty = Ty::Void;
        m.add(X_ret, std::move(rt));
    }

    // Parameter 0 is workgroup-uniform `variant_id` (Const32(j) at caller C_j).
    // Parameters 1.. are coalesced by Ty across disjoint active subsets (0 = don't-care slot, filled with Undef at
    // the end!) so K=10 instances with partial/variant-only external inputs share ~1x params instead of Kx params!
    std::vector<std::vector<ValueId>> call_args(K);
    std::vector<Ty> param_tys;
    std::vector<std::vector<ValueId>> param_slots; // param_slots[pidx][j] = ValueId or 0 (don't-care)
    auto add_param_raw = [&](Ty ty, const std::vector<ValueId>& args_per_j) -> ValueId {
        const uint32_t pidx = uint32_t(fn.params.size());
        IrInst p;
        p.op = Op::Param;
        p.ty = ty;
        p.imm = pidx;
        p.block = fn_entry;
        p.scope = Scope::Thread;
        const ValueId pid = ValueId(m.insts.size());
        m.insts.push_back(std::move(p));
        fn.params.push_back(pid);
        param_tys.push_back(ty);
        param_slots.push_back(args_per_j);
        return pid;
    };
    std::vector<ValueId> var_args(K);
    for (uint32_t j = 0; j < K; j++)
        var_args[j] = m.c32(j);
    const ValueId p_var = add_param_raw(Ty::U32, var_args);
    m.insts[p_var].scope = Scope::Global;

    // `tup[j] == 0` means don't-care for instance j.
    auto get_or_add_param = [&](const std::vector<ValueId>& tup, Ty ty) -> ValueId {
        // Check if all non-zero entries are the exact same module-scoped constant -> keep inline!
        ValueId first_nz = 0;
        bool all_same_const = true;
        for (uint32_t j = 0; j < K; j++) {
            if (!tup[j])
                continue;
            if (!first_nz) {
                first_nz = tup[j];
                if (!is_module_const(m, first_nz)) {
                    all_same_const = false;
                    break;
                }
            } else if (tup[j] != first_nz) {
                all_same_const = false;
                break;
            }
        }
        if (first_nz && all_same_const)
            return first_nz;

        // First look for an exact/compatible existing parameter (starting at 1 to keep p_var dedicated).
        // Prefer an existing parameter that already has matching non-zero entries (maximizing reuse), else any
        // compatible parameter whose required slots are empty (0) or equal.
        uint32_t best_pidx = kNo;
        uint32_t best_matches = 0;
        for (uint32_t pi = 1; pi < param_slots.size(); pi++) {
            if (param_tys[pi] != ty)
                continue;
            bool compat = true;
            uint32_t matches = 0;
            for (uint32_t j = 0; j < K; j++) {
                if (!tup[j])
                    continue;
                if (param_slots[pi][j] == tup[j]) {
                    matches++;
                } else if (param_slots[pi][j] != 0) {
                    compat = false;
                    break;
                }
            }
            if (compat && (best_pidx == kNo || matches > best_matches)) {
                best_pidx = pi;
                best_matches = matches;
                if (best_matches == K)
                    break;
            }
        }
        if (best_pidx != kNo) {
            for (uint32_t j = 0; j < K; j++)
                if (tup[j])
                    param_slots[best_pidx][j] = tup[j];
            return fn.params[best_pidx];
        }
        return add_param_raw(ty, tup);
    };

    // Hoist `is_var[j] = ICmp(EQ, p_var, Const32(j))` and memoized subset-mask `LOr` predicates ONCE at `fn_entry`
    // so every dispatch tree and Select reuses them instead of emitting thousands of duplicate OpIEqual/OpLogicalOr!
    std::vector<ValueId> is_var(K, 0);
    std::vector<ValueId> hoisted_eqs;
    hoisted_eqs.reserve(K + 64);
    std::unordered_map<uint64_t, ValueId> subset_pred_cache;
    for (uint32_t j = 0; j < K; j++) {
        IrInst cmp;
        cmp.op = Op::ICmp;
        cmp.ty = Ty::B1;
        cmp.sub = uint8_t(CmpPred::EQ);
        cmp.args[0] = p_var;
        cmp.args[1] = m.c32(j);
        cmp.block = fn_entry;
        cmp.scope = Scope::Global;
        const ValueId eq = ValueId(m.insts.size());
        m.insts.push_back(std::move(cmp));
        is_var[j] = eq;
        hoisted_eqs.push_back(eq);
        if (j < 64)
            subset_pred_cache[1ull << j] = eq;
    }
    auto get_subset_pred = [&](const std::vector<uint32_t>& js) -> ValueId {
        if (js.size() == 1)
            return is_var[js[0]];
        if (K <= 64) {
            uint64_t mask = 0;
            for (uint32_t j : js)
                mask |= (1ull << j);
            if (auto it = subset_pred_cache.find(mask); it != subset_pred_cache.end())
                return it->second;
            // Build incrementally, memoizing prefixes so shared subsets reuse sub-expressions!
            uint64_t acc_mask = 0;
            ValueId cond = 0;
            for (uint32_t j : js) {
                acc_mask |= (1ull << j);
                if (auto it = subset_pred_cache.find(acc_mask); it != subset_pred_cache.end()) {
                    cond = it->second;
                    continue;
                }
                IrInst lor;
                lor.op = Op::LOr;
                lor.ty = Ty::B1;
                lor.args[0] = cond;
                lor.args[1] = is_var[j];
                lor.block = fn_entry;
                lor.scope = Scope::Global;
                const ValueId lid = ValueId(m.insts.size());
                m.insts.push_back(std::move(lor));
                hoisted_eqs.push_back(lid);
                subset_pred_cache[acc_mask] = lid;
                cond = lid;
            }
            return cond;
        }
        ValueId cond = is_var[js[0]];
        for (size_t idx = 1; idx < js.size(); idx++) {
            IrInst lor;
            lor.op = Op::LOr;
            lor.ty = Ty::B1;
            lor.args[0] = cond;
            lor.args[1] = is_var[js[idx]];
            lor.block = fn_entry;
            lor.scope = Scope::Global;
            const ValueId lid = ValueId(m.insts.size());
            m.insts.push_back(std::move(lor));
            hoisted_eqs.push_back(lid);
            cond = lid;
        }
        return cond;
    };

    // Emit dispatch trees in disp_blks[bi] for every variant block bi.
    for (uint32_t bi = 0; bi < N; bi++) {
        if (cls.shared[bi])
            continue;
        const uint32_t V = uint32_t(cls.variants[bi].size());
        for (uint32_t v = 0; v + 1 < V; v++) {
            const BlockId db = disp_blks[bi][v];
            const BlockId t_tgt = arm_blks[bi][v];
            const BlockId f_tgt = (v + 2 < V) ? disp_blks[bi][v + 1] : arm_blks[bi][v + 1];
            const ValueId cond = get_subset_pred(cls.variants[bi][v]);
            m.blocks[db].succs = {t_tgt, f_tgt};
            m.blocks[t_tgt].preds = {db};
            m.blocks[f_tgt].preds = {db};
            IrInst cbr;
            cbr.op = Op::CondBranch;
            cbr.ty = Ty::Void;
            cbr.args[0] = cond;
            cbr.imm = uint64_t(t_tgt) | (uint64_t(f_tgt) << 32);
            m.add(db, std::move(cbr));
        }
        // Arms branch to exit_blk[bi]
        m.blocks[exit_blk[bi]].preds = arm_blks[bi];
        for (uint32_t v = 0; v < V; v++) {
            const BlockId ab = arm_blks[bi][v];
            m.blocks[ab].succs = {exit_blk[bi]};
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = uint64_t(exit_blk[bi]);
            m.add(ab, std::move(br));
        }
    }

    // Wire entry_blk[bi].preds and exit_blk[bi].succs (and Branch terminators; CondBranch terminators wired below).
    for (uint32_t bi = 0; bi < N; bi++) {
        std::vector<BlockId> ep;
        if (bi == 0 && R0.has_loop_back)
            ep.push_back(H_pre);
        for (uint32_t pl : int_preds[bi])
            ep.push_back(exit_blk[pl]);
        m.blocks[entry_blk[bi]].preds = std::move(ep);

        std::vector<BlockId> exs;
        for (uint32_t sl : orig_succ_loc[bi])
            exs.push_back(sl == kNo ? X_ret : entry_blk[sl]);
        m.blocks[exit_blk[bi]].succs = exs;
    }
    {
        std::vector<BlockId> xrp;
        for (BlockId u : R0.exit_preds)
            xrp.push_back(exit_blk[R0.loc.at(u)]);
        m.blocks[X_ret].preds = std::move(xrp);
    }

    // Lazy SSA resolution tables:
    //  - new_phis[bi]: Phis to install in entry_blk[bi]
    //  - join_phis[bi]: Phis already added to exit_blk[bi]
    //  - phi_memo[{bi, G}]: merged Phi in entry_blk[bi] for K-tuple of original Phis G (0 = unused)
    //  - join_memo[{bi, arm_vals}]: Phi in exit_blk[bi] merging arm_vals[0..V-1]
    //  - hdr_init_cache[{j, orig_phi}]: materialized outside init in C_blk[j]
    std::vector<std::vector<ValueId>> new_phis(N);
    struct PendingPhi {
        uint32_t bi = 0;
        std::vector<ValueId> orig_g; // K entries (0 = unused)
        ValueId fn_phi = 0;
        Ty ty = Ty::U32;
    };
    std::vector<PendingPhi> phi_work;
    std::vector<std::vector<size_t>> bi_phi_slots(N);
    size_t phi_drain_pos = 0;
    // 1-to-1 Phi ownership: every original internal Op::Phi in any R_j belongs to AT MOST ONE merged fn_phi in
    // entry_blk[bi], preventing overlapping K-tuple combinations from duplicating the upstream Phi graph.
    std::unordered_map<ValueId, ValueId> orig_phi_to_fn_phi;
    std::unordered_map<uint64_t, ValueId> hdr_init_cache;

    auto get_hdr_init = [&](uint32_t j, ValueId orig_phi) -> ValueId {
        const uint64_t key = (uint64_t(j) << 32) | orig_phi;
        if (auto it = hdr_init_cache.find(key); it != hdr_init_cache.end())
            return it->second;
        const ValueId v = materialize_header_init(m, C_blk[j], P_out[j], orig_phi);
        hdr_init_cache[key] = v;
        return v;
    };

    auto assign_phi_group = [&](uint32_t bi, const std::vector<ValueId>& orig_g, Ty ty,
                                std::vector<ValueId>& out_resolved) {
        std::vector<uint32_t> unassigned;
        unassigned.reserve(K);
        for (uint32_t j = 0; j < K; j++) {
            if (!orig_g[j])
                continue;
            auto it = orig_phi_to_fn_phi.find(orig_g[j]);
            if (it != orig_phi_to_fn_phi.end())
                out_resolved[j] = it->second;
            else
                unassigned.push_back(j);
        }
        if (unassigned.empty())
            return;
        // Pack all unassigned j's into an existing not-yet-drained PendingPhi in entry_blk[bi] whose slots for
        // `unassigned` are empty, preferring the one that already holds the most assigned j's of this request.
        size_t best_idx = SIZE_MAX;
        uint32_t best_overlap = 0;
        for (size_t idx : bi_phi_slots[bi]) {
            if (idx < phi_drain_pos)
                continue;
            const PendingPhi& p = phi_work[idx];
            if (p.ty != ty)
                continue;
            bool compat = true;
            for (uint32_t j : unassigned) {
                if (p.orig_g[j] != 0) {
                    compat = false;
                    break;
                }
            }
            if (!compat)
                continue;
            uint32_t ov = 0;
            for (uint32_t j = 0; j < K; j++)
                if (orig_g[j] && p.orig_g[j] == orig_g[j])
                    ov++;
            if (best_idx == SIZE_MAX || ov > best_overlap) {
                best_idx = idx;
                best_overlap = ov;
            }
        }
        ValueId pid = 0;
        if (best_idx != SIZE_MAX) {
            PendingPhi& p = phi_work[best_idx];
            pid = p.fn_phi;
            for (uint32_t j : unassigned)
                p.orig_g[j] = orig_g[j];
        } else {
            std::vector<ValueId> new_g(K, 0);
            for (uint32_t j : unassigned)
                new_g[j] = orig_g[j];
            IrInst np;
            np.op = Op::Phi;
            np.ty = ty;
            np.block = entry_blk[bi];
            pid = ValueId(m.insts.size());
            m.insts.push_back(std::move(np));
            new_phis[bi].push_back(pid);
            bi_phi_slots[bi].push_back(phi_work.size());
            phi_work.push_back({bi, std::move(new_g), pid, ty});
        }
        for (uint32_t j : unassigned) {
            orig_phi_to_fn_phi[orig_g[j]] = pid;
            out_resolved[j] = pid;
        }
    };

    struct JoinPhiRec {
        std::vector<ValueId> arm_vals; // V entries (0 = don't-care, finalized to Undef at end)
        ValueId fn_phi = 0;
        Ty ty = Ty::U32;
    };
    std::vector<std::vector<JoinPhiRec>> bi_join_phis(N);
    // 1-to-1 join Phi ownership: each (bi, arm v, val) appears in AT MOST ONE join Phi in exit_blk[bi].
    std::vector<std::vector<std::unordered_map<ValueId, ValueId>>> arm_val_to_jphi(N);
    for (uint32_t bi = 0; bi < N; bi++)
        if (!cls.shared[bi])
            arm_val_to_jphi[bi].resize(arm_blks[bi].size());

    auto assign_join_phi_arms = [&](uint32_t bi, const std::vector<ValueId>& arm_vals, Ty ty,
                                    std::vector<ValueId>& arm_out) {
        const uint32_t V = uint32_t(arm_blks[bi].size());
        arm_out.assign(V, 0);
        std::vector<uint32_t> unassigned_v;
        unassigned_v.reserve(V);
        for (uint32_t v = 0; v < V; v++) {
            if (!arm_vals[v])
                continue;
            auto it = arm_val_to_jphi[bi][v].find(arm_vals[v]);
            if (it != arm_val_to_jphi[bi][v].end())
                arm_out[v] = it->second;
            else
                unassigned_v.push_back(v);
        }
        if (unassigned_v.empty())
            return;
        auto& jlist = bi_join_phis[bi];
        size_t best_idx = SIZE_MAX;
        uint32_t best_overlap = 0;
        for (size_t idx = 0; idx < jlist.size(); idx++) {
            const JoinPhiRec& jr = jlist[idx];
            if (jr.ty != ty)
                continue;
            bool compat = true;
            for (uint32_t v : unassigned_v) {
                if (jr.arm_vals[v] != 0) {
                    compat = false;
                    break;
                }
            }
            if (!compat)
                continue;
            uint32_t ov = 0;
            for (uint32_t v = 0; v < V; v++)
                if (arm_vals[v] && jr.arm_vals[v] == arm_vals[v])
                    ov++;
            if (best_idx == SIZE_MAX || ov > best_overlap) {
                best_idx = idx;
                best_overlap = ov;
            }
        }
        ValueId jpid = 0;
        if (best_idx != SIZE_MAX) {
            JoinPhiRec& jr = jlist[best_idx];
            jpid = jr.fn_phi;
            for (uint32_t v : unassigned_v) {
                jr.arm_vals[v] = arm_vals[v];
                m.insts[jpid].extra[v * 2] = arm_vals[v];
            }
        } else {
            std::vector<ValueId> new_av(V, 0);
            for (uint32_t v : unassigned_v)
                new_av[v] = arm_vals[v];
            IrInst jp;
            jp.op = Op::Phi;
            jp.ty = ty;
            jp.extra.reserve(V * 2);
            for (uint32_t v = 0; v < V; v++) {
                jp.extra.push_back(new_av[v]);
                jp.extra.push_back(arm_blks[bi][v]);
            }
            jpid = m.add(exit_blk[bi], std::move(jp));
            jlist.push_back({std::move(new_av), jpid, ty});
        }
        for (uint32_t v : unassigned_v) {
            arm_val_to_jphi[bi][v][arm_vals[v]] = jpid;
            arm_out[v] = jpid;
        }
    };

    auto get_or_create_join_phi = [&](uint32_t bi, const std::vector<ValueId>& arm_vals, Ty ty) -> ValueId {
        // Used for exit_blk[bi] CondBranch arm_conds (one B1 value per arm).
        const uint32_t V = uint32_t(arm_blks[bi].size());
        auto& jlist = bi_join_phis[bi];
        for (const JoinPhiRec& jr : jlist) {
            if (jr.ty != ty)
                continue;
            bool match = true;
            for (uint32_t v = 0; v < V; v++)
                if (arm_vals[v] && jr.arm_vals[v] != arm_vals[v]) {
                    match = false;
                    break;
                }
            if (match)
                return jr.fn_phi;
        }
        IrInst jp;
        jp.op = Op::Phi;
        jp.ty = ty;
        jp.extra.reserve(V * 2);
        for (uint32_t v = 0; v < V; v++) {
            jp.extra.push_back(arm_vals[v]);
            jp.extra.push_back(arm_blks[bi][v]);
        }
        const ValueId jpid = m.add(exit_blk[bi], std::move(jp));
        jlist.push_back({arm_vals, jpid, ty});
        return jpid;
    };

    // Emit a Select/MaskSelect chain selecting `val_of[j]` for active j's, reusing hoisted subset predicates.
    // When all inputs are module constants or Op::Params (defined at `fn_entry`), hoist the Select ONCE into
    // `hoisted_eqs` at `fn_entry` so every block reuses it; otherwise cache per `emit_blk`.
    std::map<std::pair<BlockId, std::vector<ValueId>>, ValueId> sel_cache;
    std::map<std::vector<ValueId>, ValueId> entry_sel_cache;
    auto emit_variant_select = [&](BlockId emit_blk, std::vector<ValueId>& emit_vec, Ty ty,
                                   const std::vector<uint32_t>& active, const std::vector<ValueId>& val_of) -> ValueId {
        ValueId cur = val_of[active.back()];
        bool all_eq = true;
        bool all_at_entry = true;
        for (uint32_t j : active) {
            const ValueId v = val_of[j];
            if (v != cur)
                all_eq = false;
            if (!is_module_const(m, v) && m.insts[v].op != Op::Param)
                all_at_entry = false;
        }
        if (all_eq)
            return cur;
        std::vector<ValueId> key_vals(K, 0);
        for (uint32_t j : active)
            key_vals[j] = val_of[j];
        if (all_at_entry) {
            if (auto cit = entry_sel_cache.find(key_vals); cit != entry_sel_cache.end())
                return cit->second;
        } else {
            auto ckey = std::make_pair(emit_blk, key_vals);
            if (auto cit = sel_cache.find(ckey); cit != sel_cache.end())
                return cit->second;
        }
        // Group active j's by identical val_of[j], keeping the largest group as the default `cur` to minimize Selects!
        std::map<ValueId, std::vector<uint32_t>> groups;
        for (uint32_t j : active)
            groups[val_of[j]].push_back(j);
        size_t best_sz = 0;
        for (const auto& [v, js] : groups) {
            if (js.size() > best_sz) {
                best_sz = js.size();
                cur = v;
            }
        }
        const BlockId dst_blk = all_at_entry ? fn_entry : emit_blk;
        std::vector<ValueId>& dst_vec = all_at_entry ? hoisted_eqs : emit_vec;
        for (const auto& [v, js] : groups) {
            if (v == cur)
                continue;
            const ValueId cond = get_subset_pred(js);
            IrInst sel;
            sel.op = (ty == Ty::Mask) ? Op::MaskSelect : Op::Select;
            sel.ty = ty;
            sel.args[0] = cond;
            sel.args[1] = v;
            sel.args[2] = cur;
            sel.block = dst_blk;
            const ValueId sid = ValueId(m.insts.size());
            m.insts.push_back(std::move(sel));
            dst_vec.push_back(sid);
            cur = sid;
        }
        if (all_at_entry)
            entry_sel_cache[std::move(key_vals)] = cur;
        else
            sel_cache[std::make_pair(emit_blk, std::move(key_vals))] = cur;
        return cur;
    };

    // Resolve a tuple of values `vals[j]` (for j in `active`, all of type `ty`) at `emit_blk` (appending any needed
    // Select/ICmp into `emit_vec`). `cur_bi` is the block index currently executing (kNo if outside, e.g. X_ret).
    auto resolve_tuple = [&](const std::vector<uint32_t>& active, const std::vector<ValueId>& vals, Ty ty,
                             uint32_t cur_bi, BlockId emit_blk, std::vector<ValueId>& emit_vec) -> ValueId {
        // Fast path 1: all active values are external to their R_j -> single coalesced Op::Param (or inline const).
        bool all_ext = true;
        for (uint32_t j : active)
            if (is_internal_val(m, cls.insts[j], vals[j])) {
                all_ext = false;
                break;
            }
        if (all_ext) {
            std::vector<ValueId> tup(K, 0);
            for (uint32_t j : active)
                tup[j] = vals[j];
            return get_or_add_param(tup, ty);
        }

        // Fast path 2: all active values are at the SAME (def_bi, k) in a SHARED block, hoisted prefix/suffix,
        // or the same cur_bi variant arm.
        {
            const uint32_t j0 = active[0];
            auto p0 = cls.insts[j0].body_pos.find(vals[j0]);
            if (p0 != cls.insts[j0].body_pos.end()) {
                const uint32_t def_bi = p0->second.first, def_k = p0->second.second;
                if (cls.shared[def_bi] || def_k < prefix_len[def_bi]) {
                    bool ok = true;
                    for (uint32_t j : active) {
                        auto pj = cls.insts[j].body_pos.find(vals[j]);
                        if (pj == cls.insts[j].body_pos.end() || pj->second.first != def_bi ||
                            pj->second.second != def_k) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        return R0.body[def_bi][def_k];
                } else if (is_in_suffix(j0, def_bi, def_k)) {
                    const size_t off0 = cls.insts[j0].body[def_bi].size() - def_k;
                    bool ok = true;
                    for (uint32_t j : active) {
                        auto pj = cls.insts[j].body_pos.find(vals[j]);
                        if (pj == cls.insts[j].body_pos.end() || pj->second.first != def_bi ||
                            !is_in_suffix(j, def_bi, pj->second.second) ||
                            (cls.insts[j].body[def_bi].size() - pj->second.second) != off0) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        return suffix_r0_val(j0, def_bi, def_k);
                } else if (def_bi == cur_bi && emit_blk != exit_blk[cur_bi] && emit_blk != entry_blk[cur_bi]) {
                    // Inside a variant arm `arm[v]` of `cur_bi`: all active j's share this exact arm!
                    const uint32_t v_arm = arm_of[cur_bi][j0];
                    const uint32_t rep_j = cls.variants[cur_bi][v_arm][0];
                    bool ok = true;
                    for (uint32_t j : active) {
                        auto pj = cls.insts[j].body_pos.find(vals[j]);
                        if (pj == cls.insts[j].body_pos.end() || pj->second.first != def_bi ||
                            pj->second.second != def_k || arm_of[cur_bi][j] != v_arm) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        return cls.insts[rep_j].body[def_bi][def_k];
                }
            }
        }

        // Fast path 3: all active values are internal Phis in the SAME block def_bi -> 1-to-1 merged Phi!
        {
            const uint32_t j0 = active[0];
            if (is_internal_val(m, cls.insts[j0], vals[j0]) && m.insts[vals[j0]].op == Op::Phi) {
                const uint32_t def_bi = cls.insts[j0].loc.at(m.insts[vals[j0]].block);
                bool ok = true;
                std::vector<ValueId> orig_g(K, 0);
                for (uint32_t j : active) {
                    if (!is_internal_val(m, cls.insts[j], vals[j]) || m.insts[vals[j]].op != Op::Phi ||
                        cls.insts[j].loc.at(m.insts[vals[j]].block) != def_bi) {
                        ok = false;
                        break;
                    }
                    orig_g[j] = vals[j];
                }
                if (ok) {
                    std::vector<ValueId> p_res(K, 0);
                    assign_phi_group(def_bi, orig_g, ty, p_res);
                    return emit_variant_select(emit_blk, emit_vec, ty, active, p_res);
                }
            }
        }

        // Fast path 4: all active values are body insts in the SAME variant block def_bi (!= cur_bi, or we are at
        // exit_blk[def_bi]!) AND within each arm v all active j's agree on body index k -> 1-to-1 join Phi!
        {
            const uint32_t j0 = active[0];
            auto p0 = cls.insts[j0].body_pos.find(vals[j0]);
            if (p0 != cls.insts[j0].body_pos.end() && !cls.shared[p0->second.first] &&
                p0->second.second >= prefix_len[p0->second.first] &&
                !is_in_suffix(j0, p0->second.first, p0->second.second)) {
                const uint32_t def_bi = p0->second.first;
                const uint32_t V = uint32_t(arm_blks[def_bi].size());
                std::vector<uint32_t> arm_k(V, kNo);
                bool ok = true;
                for (uint32_t j : active) {
                    auto pj = cls.insts[j].body_pos.find(vals[j]);
                    if (pj == cls.insts[j].body_pos.end() || pj->second.first != def_bi ||
                        pj->second.second < prefix_len[def_bi] || is_in_suffix(j, def_bi, pj->second.second)) {
                        ok = false;
                        break;
                    }
                    const uint32_t va = arm_of[def_bi][j];
                    if (arm_k[va] == kNo)
                        arm_k[va] = pj->second.second;
                    else if (arm_k[va] != pj->second.second) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    std::vector<ValueId> arm_vals(V, 0);
                    for (uint32_t v = 0; v < V; v++) {
                        if (arm_k[v] != kNo) {
                            const uint32_t rep_j = cls.variants[def_bi][v][0];
                            arm_vals[v] = cls.insts[rep_j].body[def_bi][arm_k[v]];
                        }
                    }
                    std::vector<ValueId> arm_out;
                    assign_join_phi_arms(def_bi, arm_vals, ty, arm_out);
                    std::vector<ValueId> j_res(K, 0);
                    for (uint32_t j : active)
                        j_res[j] = arm_out[arm_of[def_bi][j]];
                    return emit_variant_select(emit_blk, emit_vec, ty, active, j_res);
                }
            }
        }

        // General path: group active j's by origin (external, same-block Phi, same-variant-block join Phi) so
        // mixed-origin tuples create ONE param / ONE merged Phi / ONE join Phi per origin instead of K singletons!
        std::vector<ValueId> resolved(K, 0);
        std::vector<ValueId> ext_tup(K, 0);
        bool any_ext = false;
        std::map<uint32_t, std::vector<ValueId>> phi_groups;  // def_bi -> K-entry orig_g
        std::map<uint32_t, std::vector<uint32_t>> var_groups; // def_bi -> list of j's
        for (uint32_t j : active) {
            const ValueId v = vals[j];
            if (!is_internal_val(m, cls.insts[j], v)) {
                ext_tup[j] = v;
                any_ext = true;
            } else if (m.insts[v].op == Op::Phi) {
                const uint32_t def_bi = cls.insts[j].loc.at(m.insts[v].block);
                auto& gvec = phi_groups[def_bi];
                if (gvec.empty())
                    gvec.assign(K, 0);
                gvec[j] = v;
            } else {
                const auto [def_bi, def_k] = cls.insts[j].body_pos.at(v);
                if (cls.shared[def_bi] || def_k < prefix_len[def_bi]) {
                    resolved[j] = R0.body[def_bi][def_k];
                } else if (is_in_suffix(j, def_bi, def_k)) {
                    resolved[j] = suffix_r0_val(j, def_bi, def_k);
                } else if (def_bi == cur_bi && emit_blk != exit_blk[cur_bi] && emit_blk != entry_blk[cur_bi]) {
                    const uint32_t va = arm_of[def_bi][j];
                    const uint32_t rep_j = cls.variants[def_bi][va][0];
                    resolved[j] = cls.insts[rep_j].body[def_bi][def_k];
                } else {
                    var_groups[def_bi].push_back(j);
                }
            }
        }
        if (any_ext) {
            const ValueId pv = get_or_add_param(ext_tup, ty);
            for (uint32_t j : active)
                if (ext_tup[j])
                    resolved[j] = pv;
        }
        for (const auto& [def_bi, orig_g] : phi_groups)
            assign_phi_group(def_bi, orig_g, ty, resolved);
        for (const auto& [def_bi, js] : var_groups) {
            const uint32_t V = uint32_t(arm_blks[def_bi].size());
            // Try packing all js in this def_bi into 1-to-1 join Phis if each arm agrees on def_k!
            std::vector<uint32_t> arm_k(V, kNo);
            bool pack_ok = true;
            for (uint32_t j : js) {
                const uint32_t va = arm_of[def_bi][j];
                const uint32_t dk = cls.insts[j].body_pos.at(vals[j]).second;
                if (arm_k[va] == kNo)
                    arm_k[va] = dk;
                else if (arm_k[va] != dk) {
                    pack_ok = false;
                    break;
                }
            }
            if (pack_ok) {
                std::vector<ValueId> arm_vals(V, 0);
                for (uint32_t vv = 0; vv < V; vv++)
                    if (arm_k[vv] != kNo)
                        arm_vals[vv] = cls.insts[cls.variants[def_bi][vv][0]].body[def_bi][arm_k[vv]];
                std::vector<ValueId> arm_out;
                assign_join_phi_arms(def_bi, arm_vals, ty, arm_out);
                for (uint32_t j : js)
                    resolved[j] = arm_out[arm_of[def_bi][j]];
            } else {
                for (uint32_t j : js) {
                    const uint32_t va = arm_of[def_bi][j];
                    const uint32_t dk = cls.insts[j].body_pos.at(vals[j]).second;
                    const uint32_t rep_j = cls.variants[def_bi][va][0];
                    std::vector<ValueId> arm_vals(V, 0);
                    arm_vals[va] = cls.insts[rep_j].body[def_bi][dk];
                    std::vector<ValueId> arm_out;
                    assign_join_phi_arms(def_bi, arm_vals, ty, arm_out);
                    resolved[j] = arm_out[va];
                }
            }
        }
        return emit_variant_select(emit_blk, emit_vec, ty, active, resolved);
    };

    // 4. Rewrite body & terminator of every shared block (active = 0..K-1) and every variant arm (active = grp[v]).
    std::vector<uint32_t> all_js(K);
    for (uint32_t j = 0; j < K; j++)
        all_js[j] = j;

    auto rewrite_block_body = [&](uint32_t bi, BlockId target_blk, const std::vector<uint32_t>& active, size_t start_k,
                                  size_t end_k, bool prepend) {
        const uint32_t rep_j = active[0];
        const auto& rep_body = cls.insts[rep_j].body[bi];
        const uint32_t pref = prefix_len[bi];
        std::vector<ValueId> new_body;
        new_body.reserve((end_k > start_k ? end_k - start_k : 0) + 8);
        for (size_t k = start_k; k < end_k; k++) {
            const ValueId id = rep_body[k];
            // Snapshot original operand tuples before mutating m.insts[id]
            const bool comm = is_commutative_binop(m.insts[id]) && m.insts[id].args[0] && m.insts[id].args[1];
            const size_t n_ex = m.insts[id].extra.size();
            for (uint32_t s = 0; s < 4; s++) {
                const ValueId a_rep = m.insts[id].args[s];
                if (!a_rep)
                    continue;
                // Check if same-block intra-body def (remap hoisted prefix defs to R0's instruction in entry_blk[bi]).
                auto pr = cls.insts[rep_j].body_pos.find(a_rep);
                if (pr != cls.insts[rep_j].body_pos.end() && pr->second.first == bi) {
                    if (pr->second.second < pref && rep_j != 0)
                        m.insts[id].args[s] = R0.body[bi][pr->second.second];
                    continue;
                }
                std::vector<ValueId> vals(K, 0);
                for (uint32_t j : active) {
                    const IrInst& xj = m.insts[cls.insts[j].body[bi][k]];
                    ValueId aj = xj.args[s];
                    // If commutative and s<2, ensure we match non-local vs local slot cleanly
                    if (comm && s < 2) {
                        auto pj = cls.insts[j].body_pos.find(aj);
                        if (pj != cls.insts[j].body_pos.end() && pj->second.first == bi)
                            aj = xj.args[1 - s];
                    }
                    vals[j] = aj;
                }
                const ValueId nv = resolve_tuple(active, vals, m.insts[a_rep].ty, bi, target_blk, new_body);
                m.insts[id].args[s] = nv;
            }
            for (uint32_t s = 0; s < n_ex; s++) {
                const ValueId a_rep = m.insts[id].extra[s];
                if (!a_rep)
                    continue;
                auto pr = cls.insts[rep_j].body_pos.find(a_rep);
                if (pr != cls.insts[rep_j].body_pos.end() && pr->second.first == bi) {
                    if (pr->second.second < pref && rep_j != 0)
                        m.insts[id].extra[s] = R0.body[bi][pr->second.second];
                    continue;
                }
                std::vector<ValueId> vals(K, 0);
                for (uint32_t j : active)
                    vals[j] = m.insts[cls.insts[j].body[bi][k]].extra[s];
                const ValueId nv = resolve_tuple(active, vals, m.insts[a_rep].ty, bi, target_blk, new_body);
                m.insts[id].extra[s] = nv;
            }
            new_body.push_back(id);
        }
        if (prepend) {
            auto& tb = m.blocks[target_blk].body;
            tb.insert(tb.begin(), new_body.begin(), new_body.end());
        } else {
            m.blocks[target_blk].body = std::move(new_body);
        }
    };

    // Pass 1: rewrite all shared blocks and variant hoisted prefixes FIRST so full-K Phis are registered in
    // bi_phi_slots before variant arms ask for subset Phis (enabling exact subset coalescing).
    for (uint32_t bi = 0; bi < N; bi++) {
        if (!cls.shared[bi]) {
            if (prefix_len[bi] > 0)
                rewrite_block_body(bi, entry_blk[bi], all_js, 0, prefix_len[bi], /*prepend=*/true);
            continue;
        }
        const BlockId blk = entry_blk[bi];
        rewrite_block_body(bi, blk, all_js, 0, R0.body[bi].size(), /*prepend=*/false);
        // Rewrite terminator
        IrInst& tm = m.insts[m.blocks[blk].term];
        if (tm.op == Op::Branch) {
            const uint32_t sl = orig_succ_loc[bi][0];
            tm.imm = uint64_t(sl == kNo ? X_ret : entry_blk[sl]);
        } else if (tm.op == Op::CondBranch) {
            const ValueId c0 = orig_cond[0][bi];
            auto p0 = R0.body_pos.find(c0);
            if (p0 == R0.body_pos.end() || p0->second.first != bi) {
                std::vector<ValueId> cvals(K, 0);
                for (uint32_t j = 0; j < K; j++)
                    cvals[j] = orig_cond[j][bi];
                const ValueId nc = resolve_tuple(all_js, cvals, Ty::B1, bi, blk, m.blocks[blk].body);
                m.insts[m.blocks[blk].term].args[0] = nc;
            }
            const uint32_t t0 = orig_succ_loc[bi][0], t1 = orig_succ_loc[bi][1];
            m.insts[m.blocks[blk].term].imm =
                uint64_t(t0 == kNo ? X_ret : entry_blk[t0]) | (uint64_t(t1 == kNo ? X_ret : entry_blk[t1]) << 32);
        }
    }
    // Rewrite a hoisted common suffix [sz_0 - suffix_len[bi] .. sz_0) into `exit_blk[bi]` for all K instances.
    auto rewrite_suffix_body = [&](uint32_t bi) {
        const uint32_t suf = suffix_len[bi];
        if (suf == 0)
            return;
        const BlockId jb = exit_blk[bi];
        const size_t sz0 = R0.body[bi].size();
        const size_t start0 = sz0 - suf;
        std::vector<ValueId> new_body;
        new_body.reserve(suf + 8);
        for (size_t off = suf; off-- > 0;) {
            const size_t k0 = sz0 - 1 - off;
            const ValueId id = R0.body[bi][k0];
            const bool comm = is_commutative_binop(m.insts[id]) && m.insts[id].args[0] && m.insts[id].args[1];
            const size_t n_ex = m.insts[id].extra.size();
            for (uint32_t s = 0; s < 4; s++) {
                const ValueId a_rep = m.insts[id].args[s];
                if (!a_rep)
                    continue;
                auto pr = R0.body_pos.find(a_rep);
                if (pr != R0.body_pos.end() && pr->second.first == bi && pr->second.second >= start0)
                    continue; // intra-suffix def (already in exit_blk[bi])
                std::vector<ValueId> vals(K, 0);
                for (uint32_t j = 0; j < K; j++) {
                    const size_t kj = cls.insts[j].body[bi].size() - 1 - off;
                    const IrInst& xj = m.insts[cls.insts[j].body[bi][kj]];
                    ValueId aj = xj.args[s];
                    if (comm && s < 2) {
                        auto pj = cls.insts[j].body_pos.find(aj);
                        if (pj != cls.insts[j].body_pos.end() && pj->second.first == bi &&
                            is_in_suffix(j, bi, pj->second.second))
                            aj = xj.args[1 - s];
                    }
                    vals[j] = aj;
                }
                const ValueId nv = resolve_tuple(all_js, vals, m.insts[a_rep].ty, bi, jb, new_body);
                m.insts[id].args[s] = nv;
            }
            for (uint32_t s = 0; s < n_ex; s++) {
                const ValueId a_rep = m.insts[id].extra[s];
                if (!a_rep)
                    continue;
                auto pr = R0.body_pos.find(a_rep);
                if (pr != R0.body_pos.end() && pr->second.first == bi && pr->second.second >= start0)
                    continue;
                std::vector<ValueId> vals(K, 0);
                for (uint32_t j = 0; j < K; j++) {
                    const size_t kj = cls.insts[j].body[bi].size() - 1 - off;
                    vals[j] = m.insts[cls.insts[j].body[bi][kj]].extra[s];
                }
                const ValueId nv = resolve_tuple(all_js, vals, m.insts[a_rep].ty, bi, jb, new_body);
                m.insts[id].extra[s] = nv;
            }
            new_body.push_back(id);
        }
        auto& jb_body = m.blocks[jb].body;
        jb_body.insert(jb_body.end(), new_body.begin(), new_body.end());
    };

    // Pass 2: rewrite all variant block arms (emitting only the middle [prefix_len[bi]..sz-suffix_len[bi])) and
    // hoisted common suffixes into exit_blk[bi].
    for (uint32_t bi = 0; bi < N; bi++) {
        if (cls.shared[bi])
            continue;
        const uint32_t V = uint32_t(arm_blks[bi].size());
        const uint32_t pref = prefix_len[bi];
        const uint32_t suf = suffix_len[bi];
        std::vector<ValueId> arm_conds(V, 0);
        const bool is_cbr = orig_cond[0][bi] != 0;
        bool cond_in_suffix = is_cbr && suf > 0;
        for (uint32_t v = 0; v < V; v++) {
            const BlockId ab = arm_blks[bi][v];
            const auto& grp = cls.variants[bi][v];
            const uint32_t rep_j = grp[0];
            const size_t rep_sz = cls.insts[rep_j].body[bi].size();
            const size_t mid_end = rep_sz - suf;
            // Mark unused duplicate prefix/suffix instructions in non-R0 arms dead.
            if (rep_j != 0) {
                for (uint32_t pk = 0; pk < pref; pk++)
                    m.insts[cls.insts[rep_j].body[bi][pk]].flags |= IF_Dead;
                for (size_t sk = mid_end; sk < rep_sz; sk++)
                    m.insts[cls.insts[rep_j].body[bi][sk]].flags |= IF_Dead;
            }
            rewrite_block_body(bi, ab, grp, pref, mid_end, /*prepend=*/false);
            if (is_cbr) {
                const ValueId cr = orig_cond[rep_j][bi];
                auto pr = cls.insts[rep_j].body_pos.find(cr);
                if (pr != cls.insts[rep_j].body_pos.end() && pr->second.first == bi) {
                    if (pr->second.second < pref) {
                        arm_conds[v] = R0.body[bi][pr->second.second];
                        cond_in_suffix = false;
                    } else if (pr->second.second >= mid_end) {
                        arm_conds[v] = suffix_r0_val(rep_j, bi, pr->second.second);
                    } else {
                        arm_conds[v] = cr;
                        cond_in_suffix = false;
                    }
                } else {
                    cond_in_suffix = false;
                    std::vector<ValueId> cvals(K, 0);
                    for (uint32_t j : grp)
                        cvals[j] = orig_cond[j][bi];
                    arm_conds[v] = resolve_tuple(grp, cvals, Ty::B1, bi, ab, m.blocks[ab].body);
                }
            }
        }
        // Emit hoisted suffix into exit_blk[bi] before exit_blk[bi]'s terminator!
        rewrite_suffix_body(bi);
        // Emit terminator on exit_blk[bi]
        const BlockId jb = exit_blk[bi];
        if (!is_cbr) {
            const uint32_t sl = orig_succ_loc[bi][0];
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = uint64_t(sl == kNo ? X_ret : entry_blk[sl]);
            m.add(jb, std::move(br));
        } else {
            ValueId cval = 0;
            if (cond_in_suffix) {
                std::vector<ValueId> cvals(K, 0);
                for (uint32_t j = 0; j < K; j++)
                    cvals[j] = orig_cond[j][bi];
                cval = resolve_tuple(all_js, cvals, Ty::B1, bi, jb, m.blocks[jb].body);
            } else {
                bool all_same_c = true;
                for (uint32_t v = 1; v < V; v++)
                    if (arm_conds[v] != arm_conds[0])
                        all_same_c = false;
                cval = all_same_c ? arm_conds[0] : get_or_create_join_phi(bi, arm_conds, Ty::B1);
            }
            const uint32_t t0 = orig_succ_loc[bi][0], t1 = orig_succ_loc[bi][1];
            IrInst cbr;
            cbr.op = Op::CondBranch;
            cbr.ty = Ty::Void;
            cbr.args[0] = cval;
            cbr.imm = uint64_t(t0 == kNo ? X_ret : entry_blk[t0]) | (uint64_t(t1 == kNo ? X_ret : entry_blk[t1]) << 32);
            m.add(jb, std::move(cbr));
        }
    }

    // 5. Resolve direct return values and X_ret exit Phis (both may create new pending Phis!).
    for (const DirectRet& dr : direct_rets) {
        std::vector<uint32_t> act;
        for (uint32_t j = 0; j < K; j++)
            if (dr.per_j[j])
                act.push_back(j);
        const ValueId rv = resolve_tuple(act, dr.per_j, dr.ty, kNo, X_ret, m.blocks[X_ret].body);
        fn.ret_vals.push_back(rv);
    }
    std::map<std::vector<ValueId>, uint32_t> xret_phi_slot;
    for (const PackedXPhiRet& pr : packed_xphi_rets) {
        std::vector<uint32_t> act;
        for (uint32_t j = 0; j < K; j++)
            if (!pr.vals_per_j[j].empty())
                act.push_back(j);
        std::vector<ValueId> canon(E, 0);
        for (uint32_t e = 0; e < E; e++) {
            const uint32_t e_loc = R0.loc.at(R0.exit_preds[e]);
            const BlockId e_blk = exit_blk[e_loc];
            std::vector<ValueId> vals(K, 0);
            for (uint32_t j : act)
                vals[j] = pr.vals_per_j[j][e];
            canon[e] = resolve_tuple(act, vals, pr.ty, e_loc, e_blk, m.blocks[e_blk].body);
        }
        bool all_same = true;
        for (uint32_t e = 1; e < E; e++)
            if (canon[e] != canon[0])
                all_same = false;
        uint32_t slot = kNo;
        if (all_same) {
            slot = uint32_t(fn.ret_vals.size());
            fn.ret_vals.push_back(canon[0]);
        } else {
            auto xit = xret_phi_slot.find(canon);
            if (xit != xret_phi_slot.end()) {
                slot = xit->second;
            } else {
                IrInst rphi;
                rphi.op = Op::Phi;
                rphi.ty = pr.ty;
                rphi.extra.reserve(E * 2);
                for (uint32_t e = 0; e < E; e++) {
                    const uint32_t e_loc = R0.loc.at(R0.exit_preds[e]);
                    rphi.extra.push_back(canon[e]);
                    rphi.extra.push_back(exit_blk[e_loc]);
                }
                const ValueId rpid = m.add(X_ret, std::move(rphi));
                slot = uint32_t(fn.ret_vals.size());
                fn.ret_vals.push_back(rpid);
                xret_phi_slot[canon] = slot;
            }
        }
        for (size_t pi : pr.plan_indices)
            xphi_plans[pi].ret_slot = slot;
    }

    // 6. Drain phi_worklist (resolving every merged/variant Phi's incoming values on every predecessor edge!).
    for (size_t wi = 0; wi < phi_work.size(); wi++) {
        phi_drain_pos = wi + 1;
        const uint32_t bi = phi_work[wi].bi;
        const std::vector<ValueId> orig_g = phi_work[wi].orig_g;
        const ValueId fn_phi = phi_work[wi].fn_phi;
        const Ty ty = phi_work[wi].ty;

        std::vector<uint32_t> act;
        for (uint32_t j = 0; j < K; j++)
            if (orig_g[j])
                act.push_back(j);

        std::vector<ValueId> extra;
        if (bi == 0 && R0.has_loop_back) {
            std::vector<ValueId> inits(K, 0);
            for (uint32_t j = 0; j < K; j++)
                if (orig_g[j])
                    inits[j] = get_hdr_init(j, orig_g[j]);
            const ValueId pv = get_or_add_param(inits, ty);
            extra.push_back(pv);
            extra.push_back(H_pre);
        }
        for (uint32_t pl : int_preds[bi]) {
            const BlockId pred_exit = exit_blk[pl];
            std::vector<ValueId> vals(K, 0);
            for (uint32_t j : act) {
                const IrInst& pins = m.insts[orig_g[j]];
                const BlockId orig_pred = cls.insts[j].blocks[pl];
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    if (BlockId(pins.extra[k + 1]) == orig_pred) {
                        vals[j] = pins.extra[k];
                        break;
                    }
                }
            }
            const ValueId ev = resolve_tuple(act, vals, ty, pl, pred_exit, m.blocks[pred_exit].body);
            extra.push_back(ev);
            extra.push_back(pred_exit);
        }
        m.insts[fn_phi].extra = std::move(extra);
    }

    // Materialize Undef for any remaining don't-care (0) arm slots in coalesced join Phis.
    for (uint32_t bi = 0; bi < N; bi++) {
        for (const JoinPhiRec& jr : bi_join_phis[bi]) {
            ValueId u = 0;
            auto& ex = m.insts[jr.fn_phi].extra;
            for (size_t k = 0; k < ex.size(); k += 2) {
                if (ex[k] == 0)
                    ex[k] = u ? u : (u = make_undef(m, jr.ty));
            }
        }
    }

    // Finalize call_args[0..K-1] from coalesced param_slots (filling any remaining don't-care 0 slots with Undef).
    for (uint32_t j = 0; j < K; j++)
        call_args[j].reserve(param_slots.size());
    for (size_t pi = 0; pi < param_slots.size(); pi++) {
        ValueId u = 0;
        for (uint32_t j = 0; j < K; j++) {
            const ValueId v = param_slots[pi][j];
            call_args[j].push_back(v ? v : (u ? u : (u = make_undef(m, param_tys[pi]))));
        }
    }

    // Prepend hoisted `is_var[0..K-1]` comparisons to the start of `fn_entry.body` so they dominate the entire helper!
    {
        auto& eb = m.blocks[fn_entry].body;
        eb.insert(eb.begin(), hoisted_eqs.begin(), hoisted_eqs.end());
    }

    // Update block ownership of hoisted variant-block prefix/suffix instructions now that all is_internal_val()
    // queries are finished.
    for (uint32_t bi = 0; bi < N; bi++) {
        if (!cls.shared[bi]) {
            for (uint32_t pk = 0; pk < prefix_len[bi]; pk++)
                m.insts[R0.body[bi][pk]].block = entry_blk[bi];
            const size_t sz0 = R0.body[bi].size();
            for (size_t sk = sz0 - suffix_len[bi]; sk < sz0; sk++)
                m.insts[R0.body[bi][sk]].block = exit_blk[bi];
        }
    }

    // Install new_phis[bi] on entry_blk[bi] (and move H_j.phis to C_j.phis when !has_loop_back).
    if (!R0.has_loop_back) {
        for (uint32_t j = 0; j < K; j++) {
            for (ValueId pid : orig_phis[j][0]) {
                m.insts[pid].block = C_blk[j];
                m.blocks[C_blk[j]].phis.push_back(pid);
            }
            m.blocks[cls.insts[j].H].phis.clear();
        }
    }
    for (uint32_t bi = 0; bi < N; bi++) {
        // Mark old R0/arm Phis dead and install new_phis[bi] on entry_blk[bi].
        if (cls.shared[bi]) {
            for (ValueId pid : m.blocks[entry_blk[bi]].phis)
                m.insts[pid].flags |= IF_Dead;
        } else {
            for (BlockId ab : arm_blks[bi]) {
                for (ValueId pid : m.blocks[ab].phis)
                    m.insts[pid].flags |= IF_Dead;
                m.blocks[ab].phis.clear();
            }
        }
        m.blocks[entry_blk[bi]].phis = std::move(new_phis[bi]);
    }

    fn.ret_tys.reserve(fn.ret_vals.size());
    for (ValueId rv : fn.ret_vals)
        fn.ret_tys.push_back(m.insts[rv].ty);

    // Collect fn.blocks in deterministic order (entry first, X_ret last).
    if (R0.has_loop_back)
        fn.blocks.push_back(H_pre);
    for (uint32_t bi = 0; bi < N; bi++) {
        if (cls.shared[bi]) {
            fn.blocks.push_back(entry_blk[bi]);
        } else {
            for (BlockId db : disp_blks[bi])
                fn.blocks.push_back(db);
            for (BlockId ab : arm_blks[bi])
                fn.blocks.push_back(ab);
            fn.blocks.push_back(exit_blk[bi]);
        }
    }
    fn.blocks.push_back(X_ret);

    std::vector<std::vector<BlockId>> fn_succs;
    fn_succs.reserve(fn.blocks.size());
    for (BlockId b : fn.blocks)
        fn_succs.push_back(m.blocks[b].succs);

    fn.has_cross_lane = false;
    for (BlockId b : fn.blocks) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && inst_is_cross_lane(m, ins)) {
                fn.has_cross_lane = true;
                break;
            }
        }
        if (fn.has_cross_lane)
            break;
    }

    if (!build_and_structure_outlined_cfg(m, orig_g, fn.blocks, fn_succs, fn.cfg, fn.st))
        return false;

    if (log) {
        size_t n_jphis = 0;
        for (const auto& v : bi_join_phis)
            n_jphis += v.size();
        log.printf("[outline]   param detail: new_phis=%zu join_phis=%zu sel_cache=%zu entry_sels=%zu params=%zu "
                   "rets=%zu\n",
                   phi_work.size(), n_jphis, sel_cache.size(), entry_sel_cache.size(), fn.params.size(),
                   fn.ret_vals.size());
    }
    const uint32_t fi = uint32_t(m.outlined.size());
    m.outlined.push_back(std::move(fn));
    const OutlinedFn& stored_fn = m.outlined[fi];

    // 7. Splice C_0..C_{K-1} into main CFG.
    std::unordered_map<ValueId, ValueId> all_rep;
    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        const BlockId cid = C_blk[j];

        m.blocks[cid].preds = P_out[j];
        for (BlockId p : P_out[j])
            replace_block_in_term(m, p, Rj.H, cid);

        IrInst call;
        call.op = Op::Call;
        call.imm = fi;
        call.nresults = uint8_t(stored_fn.ret_tys.size());
        call.ty =
            stored_fn.ret_tys.empty() ? Ty::Void : (stored_fn.ret_tys.size() == 1 ? stored_fn.ret_tys[0] : Ty::Tuple);
        call.extra = call_args[j];
        const ValueId call_id = m.add(cid, std::move(call));

        std::vector<ValueId> slot_val(stored_fn.ret_tys.size(), 0);
        if (stored_fn.ret_tys.size() == 1) {
            slot_val[0] = call_id;
        } else if (stored_fn.ret_tys.size() > 1) {
            for (uint32_t s = 0; s < stored_fn.ret_tys.size(); s++) {
                IrInst ex;
                ex.op = Op::Extract;
                ex.ty = stored_fn.ret_tys[s];
                ex.sub = uint8_t(s);
                ex.args[0] = call_id;
                slot_val[s] = m.add(cid, std::move(ex));
            }
        }

        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = uint64_t(Rj.X);
        m.add(cid, std::move(br));

        // Update X_j.preds & X_j.phis
        IrBlock& Xj = m.blocks[Rj.X];
        std::vector<BlockId> new_xpreds;
        new_xpreds.reserve(Xj.preds.size());
        for (BlockId p : Xj.preds)
            if (!in_r[j].count(p))
                new_xpreds.push_back(p);
        new_xpreds.push_back(cid);
        Xj.preds = std::move(new_xpreds);

        for (const PXPhiPlan& xp : xphi_plans) {
            if (xp.j != j)
                continue;
            IrInst& pins = m.insts[xp.xphi];
            std::vector<ValueId> new_ex;
            new_ex.reserve(pins.extra.size());
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                if (!in_r[j].count(BlockId(pins.extra[k + 1]))) {
                    new_ex.push_back(pins.extra[k]);
                    new_ex.push_back(pins.extra[k + 1]);
                }
            }
            const ValueId new_v = xp.passthrough ? xp.passthrough_val : slot_val[xp.ret_slot];
            new_ex.push_back(new_v);
            new_ex.push_back(cid);
            pins.extra = std::move(new_ex);
        }

        for (uint32_t s = 0; s < direct_rets.size(); s++)
            if (direct_rets[s].per_j[j])
                all_rep[direct_rets[s].per_j[j]] = slot_val[s];

        for (BlockId b : Rj.blocks) {
            m.blocks[b].dead = true;
            if (!kept_in_fn.count(b)) {
                for (ValueId id : m.blocks[b].phis)
                    m.insts[id].flags |= IF_Dead;
                for (ValueId id : m.blocks[b].body)
                    m.insts[id].flags |= IF_Dead;
            }
        }
    }
    for (BlockId b : stored_fn.blocks)
        m.blocks[b].dead = true;

    apply_replacements_all(m, all_rep);

    if (st) {
        st->outlined_fns++;
        st->outlined_calls += K;
    }
    return true;
}

} // namespace xlat::ir::outline_detail
