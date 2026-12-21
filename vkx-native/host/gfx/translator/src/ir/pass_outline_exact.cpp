// Exact SESE region isomorphism matching and outlining for pass_outline.
#include "pass_outline_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_set>

namespace xlat::ir::outline_detail {

// Check exact structural + semantic isomorphism between A and B.
// If `sites_out` is non-null, records the deterministic ordered list of external sites in A; otherwise asserts the
// exact same sequence of sites as `expected_sites` is visited.
bool regions_isomorphic(const IrModule& m, const RegionCand& A, const RegionCand& B, IsoMatch& out,
                        const std::vector<std::vector<BlockId>>& phi_use_blks, std::vector<ExtSite>* sites_out,
                        const std::vector<ExtSite>* expected_sites) {
    if (A.hash != B.hash || A.blocks.size() != B.blocks.size() || A.has_loop_back != B.has_loop_back ||
        A.exit_preds.size() != B.exit_preds.size())
        return false;
    const uint32_t N = uint32_t(A.blocks.size());
    for (uint32_t i = 0; i < A.exit_preds.size(); i++)
        if (A.loc.at(A.exit_preds[i]) != B.loc.at(B.exit_preds[i]))
            return false;
    for (uint32_t bi = 0; bi < N; bi++) {
        const IrBlock &BA = m.blocks[A.blocks[bi]], &BB = m.blocks[B.blocks[bi]];
        if (BA.group_uniform != BB.group_uniform || BA.succs.size() != BB.succs.size() ||
            A.body[bi].size() != B.body[bi].size())
            return false;
        for (size_t s = 0; s < BA.succs.size(); s++) {
            const uint32_t ta = BA.succs[s] == A.X ? kNo : A.loc.at(BA.succs[s]);
            const uint32_t tb = BB.succs[s] == B.X ? kNo : B.loc.at(BB.succs[s]);
            if (ta != tb)
                return false;
        }
    }

    out = IsoMatch{};
    if (sites_out)
        sites_out->clear();
    std::vector<std::pair<ValueId, ValueId>> phi_work;

    auto match_operand = [&](const IrInst* owner_a, uint32_t op_slot, ValueId a0, ValueId a1, ExtSite::Kind sk,
                             ValueId site_inst, uint32_t site_slot) -> bool {
        if ((a0 == 0) != (a1 == 0))
            return false;
        if (a0 == 0)
            return true;
        const bool in_a = is_internal_val(m, A, a0);
        const bool in_b = is_internal_val(m, B, a1);
        if (in_a != in_b)
            return false;
        if (in_a) {
            const IrInst &da = m.insts[a0], &db = m.insts[a1];
            if (da.ty != db.ty)
                return false;
            if (da.op == Op::Phi) {
                if (db.op != Op::Phi)
                    return false;
                if (A.loc.at(da.block) != B.loc.at(db.block))
                    return false;
                if ((da.flags & ~IF_Dead) != (db.flags & ~IF_Dead))
                    return false;
                auto it = out.phi_a_to_b.find(a0);
                if (it != out.phi_a_to_b.end())
                    return it->second == a1;
                if (out.phi_b_to_a.count(a1))
                    return false;
                out.phi_a_to_b[a0] = a1;
                out.phi_b_to_a[a1] = a0;
                out.matched_phis.push_back({a0, a1});
                phi_work.push_back({a0, a1});
                return true;
            }
            if (db.op == Op::Phi)
                return false;
            auto pa = A.body_pos.find(a0), pb = B.body_pos.find(a1);
            if (pa == A.body_pos.end() || pb == B.body_pos.end())
                return false;
            return pa->second == pb->second;
        }
        // External operand
        const IrInst &da = m.insts[a0], &db = m.insts[a1];
        if (da.ty != db.ty || da.ty == Ty::Tuple || da.ty == Ty::Void)
            return false;
        bool locked = false;
        if (owner_a && operand_must_lock_const(m, *owner_a, op_slot, a0, a1)) {
            if (a0 != a1)
                return false;
            if (!is_module_const(m, a0))
                return false; // e.g. Phi/Select reaching Const32 sampler outside R
            locked = true;
        }
        if (sites_out)
            sites_out->push_back({sk, site_inst, site_slot, da.ty, locked});
        out.b_vals.push_back(a1);
        return true;
    };

    for (uint32_t bi = 0; bi < N; bi++) {
        const auto &la = A.body[bi], &lb = B.body[bi];
        for (size_t k = 0; k < la.size(); k++) {
            const ValueId ia = la[k], ib = lb[k];
            const IrInst &xa = m.insts[ia], &xb = m.insts[ib];
            if (xa.op != xb.op || xa.ty != xb.ty || xa.sub != xb.sub || xa.fp_mode != xb.fp_mode ||
                xa.nresults != xb.nresults || (xa.flags & ~IF_Dead) != (xb.flags & ~IF_Dead) || xa.imm != xb.imm ||
                xa.extra.size() != xb.extra.size() || !mem_origin_eq(m, ia, ib))
                return false;
            // Support commutative binary ops even when external operands tied in canonicalization order.
            uint32_t start_s = 0;
            if (is_commutative_binop(xa) && xa.args[0] && xa.args[1]) {
                const size_t save_b = out.b_vals.size();
                const size_t save_s = sites_out ? sites_out->size() : 0;
                const size_t save_p = out.matched_phis.size();
                const size_t save_w = phi_work.size();
                if (match_operand(&xa, 0, xa.args[0], xb.args[0], ExtSite::InstArg, ia, 0) &&
                    match_operand(&xa, 1, xa.args[1], xb.args[1], ExtSite::InstArg, ia, 1)) {
                    start_s = 2;
                } else {
                    // Roll back speculative phi matches and try swapped operands (a0<->b1, a1<->b0).
                    while (out.matched_phis.size() > save_p) {
                        const auto [pa, pb] = out.matched_phis.back();
                        out.matched_phis.pop_back();
                        out.phi_a_to_b.erase(pa);
                        out.phi_b_to_a.erase(pb);
                    }
                    phi_work.resize(save_w);
                    out.b_vals.resize(save_b);
                    if (sites_out)
                        sites_out->resize(save_s);
                    if (!match_operand(&xa, 0, xa.args[0], xb.args[1], ExtSite::InstArg, ia, 0) ||
                        !match_operand(&xa, 1, xa.args[1], xb.args[0], ExtSite::InstArg, ia, 1))
                        return false;
                    start_s = 2;
                }
            }
            for (uint32_t s = start_s; s < 4; s++)
                if (!match_operand(&xa, s, xa.args[s], xb.args[s], ExtSite::InstArg, ia, s))
                    return false;
            for (uint32_t s = 0; s < xa.extra.size(); s++)
                if (!match_operand(&xa, 4u + s, xa.extra[s], xb.extra[s], ExtSite::InstExtra, ia, s))
                    return false;
        }
        const ValueId ta = m.blocks[A.blocks[bi]].term, tb = m.blocks[B.blocks[bi]].term;
        const IrInst &xta = m.insts[ta], &xtb = m.insts[tb];
        if (xta.op != xtb.op || xta.sub != xtb.sub || (xta.flags & ~IF_Dead) != (xtb.flags & ~IF_Dead))
            return false;
        if (xta.op == Op::Branch) {
            const uint32_t s0a = BlockId(xta.imm & 0xffffffffu) == A.X ? kNo : A.loc.at(BlockId(xta.imm & 0xffffffffu));
            const uint32_t s0b = BlockId(xtb.imm & 0xffffffffu) == B.X ? kNo : B.loc.at(BlockId(xtb.imm & 0xffffffffu));
            if (s0a != s0b)
                return false;
        } else if (xta.op == Op::CondBranch) {
            const uint32_t t0a = cbranch_taken(xta.imm) == A.X ? kNo : A.loc.at(cbranch_taken(xta.imm));
            const uint32_t t0b = cbranch_taken(xtb.imm) == B.X ? kNo : B.loc.at(cbranch_taken(xtb.imm));
            const uint32_t t1a = cbranch_fall(xta.imm) == A.X ? kNo : A.loc.at(cbranch_fall(xta.imm));
            const uint32_t t1b = cbranch_fall(xtb.imm) == B.X ? kNo : B.loc.at(cbranch_fall(xtb.imm));
            if (t0a != t0b || t1a != t1b)
                return false;
            if (!match_operand(&xta, 0, xta.args[0], xtb.args[0], ExtSite::TermArg, ta, 0))
                return false;
        }
    }

    // Also include any loop-header Phis in A/B that are reachable from live-out uses? Wait: we process matched Phis
    size_t wi = 0;
    auto drain_phi_work = [&]() -> bool {
        while (wi < phi_work.size()) {
            const auto [pa, pb] = phi_work[wi++];
            const IrInst &ia = m.insts[pa], &ib = m.insts[pb];
            const uint32_t bi = A.loc.at(ia.block);
            std::unordered_map<uint32_t, ValueId> in_b;
            for (size_t k = 0; k + 1 < ib.extra.size(); k += 2) {
                auto it = B.loc.find(BlockId(ib.extra[k + 1]));
                if (it != B.loc.end())
                    in_b[it->second] = ib.extra[k];
            }
            uint32_t internal_count_a = 0;
            for (size_t k = 0; k + 1 < ia.extra.size(); k += 2) {
                auto it = A.loc.find(BlockId(ia.extra[k + 1]));
                if (it == A.loc.end())
                    continue;
                internal_count_a++;
                auto bit = in_b.find(it->second);
                if (bit == in_b.end())
                    return false;
                if (!match_operand(nullptr, 0, ia.extra[k], bit->second, ExtSite::PhiIn, pa, uint32_t(k)))
                    return false;
            }
            if (internal_count_a != in_b.size())
                return false;
            if (bi == 0 && A.has_loop_back) {
                if (sites_out)
                    sites_out->push_back({ExtSite::HeaderPhiInit, pa, 0, ia.ty, false});
                out.b_vals.push_back(pb);
            }
        }
        return true;
    };
    if (!drain_phi_work())
        return false;

    // Match remaining live-out internal Phis (for blocks bi > 0, or bi == 0 with loop back-edge) that were not yet
    // reached from body/term uses (e.g. a diamond join Phi whose value is only read outside R).
    // Dead internal Phis (unused both inside and outside R) are skipped; every live-out Phi in A MUST match a live
    // Phi in B (and every live-out Phi in B MUST be matched), so `sites` and `b_vals` stay strictly 1-to-1.
    auto is_phi_live_out = [&](const RegionCand& R, ValueId pid) -> bool {
        if (pid >= phi_use_blks.size())
            return false;
        for (BlockId ub : phi_use_blks[pid])
            if (!R.loc.count(ub))
                return true;
        return false;
    };
    for (uint32_t bi = 0; bi < N; bi++) {
        if (bi == 0 && !A.has_loop_back)
            continue;
        const IrBlock &BA = m.blocks[A.blocks[bi]], &BB = m.blocks[B.blocks[bi]];
        for (ValueId pa : BA.phis) {
            const IrInst& ia = m.insts[pa];
            if ((ia.flags & IF_Dead) || out.phi_a_to_b.count(pa) || !is_phi_live_out(A, pa))
                continue;
            // Try matching against each unmatched live Phi in BB with identical ty/flags and matching internal inputs.
            bool matched = false;
            for (ValueId pb : BB.phis) {
                const IrInst& ib = m.insts[pb];
                if ((ib.flags & IF_Dead) || out.phi_b_to_a.count(pb))
                    continue;
                if (ia.ty != ib.ty || (ia.flags & ~IF_Dead) != (ib.flags & ~IF_Dead))
                    continue;
                const size_t save_b = out.b_vals.size();
                const size_t save_s = sites_out ? sites_out->size() : 0;
                const size_t save_p = out.matched_phis.size();
                const size_t save_w = phi_work.size();
                const size_t save_wi = wi;
                out.phi_a_to_b[pa] = pb;
                out.phi_b_to_a[pb] = pa;
                out.matched_phis.push_back({pa, pb});
                phi_work.push_back({pa, pb});
                if (drain_phi_work()) {
                    matched = true;
                    break;
                }
                // Roll back failed tentative Phi match
                while (out.matched_phis.size() > save_p) {
                    const auto [ra, rb] = out.matched_phis.back();
                    out.matched_phis.pop_back();
                    out.phi_a_to_b.erase(ra);
                    out.phi_b_to_a.erase(rb);
                }
                phi_work.resize(save_w);
                wi = save_wi;
                out.b_vals.resize(save_b);
                if (sites_out)
                    sites_out->resize(save_s);
            }
            if (!matched)
                return false;
        }
    }
    for (uint32_t bi = 0; bi < N; bi++) {
        if (bi == 0 && !B.has_loop_back)
            continue;
        for (ValueId pb : m.blocks[B.blocks[bi]].phis) {
            const IrInst& ib = m.insts[pb];
            if ((ib.flags & IF_Dead) || out.phi_b_to_a.count(pb))
                continue;
            if (is_phi_live_out(B, pb))
                return false;
        }
    }
    if (expected_sites) {
        if (out.b_vals.size() != expected_sites->size())
            return false;
        for (size_t si = 0; si < expected_sites->size(); si++) {
            const ValueId bv = out.b_vals[si];
            const ExtSite& es = (*expected_sites)[si];
            if (!bv || bv >= m.insts.size() || m.insts[bv].ty != es.ty)
                return false;
            if (es.kind == ExtSite::HeaderPhiInit && m.insts[bv].op != Op::Phi)
                return false;
        }
    }
    return true;
}

// Try to outline one equivalence class `cls` into a new OutlinedFn and splice Call blocks into `m`.
// Returns true if outlined; false if aborted cleanly before mutating `m`.
bool apply_outline_class(IrModule& m, const Cfg& orig_g, OutlineClass& cls, bool enforce_profitability, PassStats* st,
                         uint32_t min_net_sav, bool standalone_cost, TraceLog log_dbg) {
    const uint32_t K = uint32_t(cls.insts.size());
    if (K < 2)
        return false;
    const RegionCand& R0 = cls.insts[0];
    const uint64_t per_call_base = standalone_cost ? 4u : 24u;
    if (enforce_profitability && uint64_t(K - 1) * uint64_t(R0.live_insts) <= uint64_t(K) * per_call_base + min_net_sav)
        return false;
    auto rej = [&](const char* why) {
        if (log_dbg)
            log_dbg.printf("[outline] exact REJ (K=%u N=%zu insts=%u H0=%u X0=%u): %s\n", K, R0.blocks.size(),
                           R0.live_insts, R0.H, R0.X, why);
        return false;
    };

    // Re-verify none of the blocks were touched by an earlier class in this round, and no instance's exit block X
    // lies inside another instance of this same class (adjacent chains outline cleanly across consecutive rounds).
    std::vector<uint32_t> blk_owner(m.blocks.size(), kNo);
    for (uint32_t j = 0; j < K; j++) {
        for (BlockId b : cls.insts[j].blocks) {
            if (m.blocks[b].dead || blk_owner[b] != kNo)
                return false;
            blk_owner[b] = j;
        }
        if (m.blocks[cls.insts[j].X].dead)
            return false;
    }
    for (uint32_t j = 0; j < K; j++)
        if (blk_owner[cls.insts[j].X] != kNo)
            return false;

    // 1. Scan outside uses across the entire live IR to determine which values defined in R_j escape R_j.
    //    Distinguish:
    //      (a) non-X_j.phi outside uses (dominate X_j -> direct return from fn)
    //      (b) X_j.phi uses along exit edges u in R_j -> X_j (may need a Phi in X_ret)
    //    Also reject if any internal Phi NOT in matched_phis is used outside R_j, or if any Ty::Tuple escapes.
    std::vector<std::unordered_set<BlockId>> in_r(K);
    for (uint32_t j = 0; j < K; j++)
        in_r[j].insert(cls.insts[j].blocks.begin(), cls.insts[j].blocks.end());

    // Helper: map a ValueId defined inside R_j to its canonical ValueId inside R0 (0 if unmatched Phi or not in R_j).
    auto to_r0_val = [&](uint32_t j, ValueId v) -> ValueId {
        if (j == 0) {
            if (R0.body_pos.count(v))
                return v;
            if (cls.matches[0].phi_a_to_b.count(v))
                return v;
            return 0;
        }
        const RegionCand& Rj = cls.insts[j];
        if (auto it = Rj.body_pos.find(v); it != Rj.body_pos.end())
            return R0.body[it->second.first][it->second.second];
        if (auto pit = cls.matches[j].phi_b_to_a.find(v); pit != cls.matches[j].phi_b_to_a.end())
            return pit->second;
        return 0;
    };

    // Map any internal ValueId v in any R_j -> (j, r0_val) using flat arrays for O(1) scan.
    std::vector<uint32_t> owner_j(m.insts.size(), kNo);
    std::vector<ValueId> owner_r0(m.insts.size(), 0);
    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        for (uint32_t bi = 0; bi < Rj.blocks.size(); bi++) {
            for (uint32_t k = 0; k < Rj.body[bi].size(); k++) {
                const ValueId v = Rj.body[bi][k];
                owner_j[v] = j;
                owner_r0[v] = R0.body[bi][k];
            }
            // Also register all live internal Phis so we detect any unmatched-Phi escape!
            const BlockId b = Rj.blocks[bi];
            if (bi > 0 || Rj.has_loop_back) {
                for (ValueId pid : m.blocks[b].phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    owner_j[pid] = j;
                    owner_r0[pid] = to_r0_val(j, pid); // 0 means unmatched internal Phi!
                }
            }
        }
    }

    std::vector<ValueId> direct_ret_r0;
    std::unordered_map<ValueId, uint32_t> direct_ret_slot;
    bool escape_error = false;

    auto note_outside_use = [&](BlockId use_blk, ValueId v, bool is_phi, BlockId phi_pred) {
        if (escape_error || !v || v >= owner_j.size())
            return;
        const uint32_t j = owner_j[v];
        if (j == kNo)
            return;
        if (blk_owner[use_blk] == j)
            return;
        // Skip X_j.phi edges coming from inside R_j (handled separately below).
        if (is_phi && use_blk == cls.insts[j].X && phi_pred < blk_owner.size() && blk_owner[phi_pred] == j)
            return;
        const ValueId r0v = owner_r0[v];
        if (!r0v || m.insts[r0v].ty == Ty::Tuple || m.insts[r0v].ty == Ty::Void) {
            escape_error = true;
            return;
        }
        if (!direct_ret_slot.count(r0v)) {
            direct_ret_slot[r0v] = uint32_t(direct_ret_r0.size());
            direct_ret_r0.push_back(r0v);
        }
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
        return rej("escape_error");
    // Verify every direct-return Phi in R0 is matched in every instance j = 1..K-1.
    for (ValueId r0v : direct_ret_r0) {
        if (R0.body_pos.count(r0v))
            continue;
        for (uint32_t j = 1; j < K; j++)
            if (!cls.matches[j].phi_a_to_b.count(r0v))
                return rej("unmatched_direct_ret_phi");
    }

    // 2. Inspect X_j.phis for exit edges u in R_j -> X_j.
    const uint32_t E = uint32_t(R0.exit_preds.size());
    struct XPhiPlan {
        uint32_t j = 0;
        ValueId xphi = 0;
        bool passthrough = false;
        ValueId passthrough_val = 0; // when all exit edges carry the same external value
        // Otherwise, each exit edge e=0..E-1 is either an internal R0 ValueId (is_ext=false) or an external ValueId
        // (is_ext=true, which is either a module constant or needs an extra param).
        std::vector<std::pair<bool, ValueId>> edges;
        uint32_t ret_slot = kNo;
    };
    std::vector<XPhiPlan> xphi_plans;
    // Extra params needed if an X_j.phi passes a non-constant external value along one exit edge.
    struct ExtraXParam {
        Ty ty = Ty::U32;
        std::vector<ValueId> per_j; // K entries (Undef for other j's)
        uint32_t site_idx = 0;      // filled after param interning
    };
    std::vector<ExtraXParam> extra_xparams;

    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        const IrBlock& Xj = m.blocks[Rj.X];
        for (ValueId px : Xj.phis) {
            const IrInst& pins = m.insts[px];
            if (pins.flags & IF_Dead)
                continue;
            std::vector<ValueId> vals(E, 0);
            for (uint32_t e = 0; e < E; e++) {
                const BlockId u = Rj.exit_preds[e];
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    if (BlockId(pins.extra[k + 1]) == u) {
                        vals[e] = pins.extra[k];
                        break;
                    }
                }
                if (!vals[e])
                    return rej("xphi_missing_exit_edge");
            }
            bool all_ext_same = !is_internal_val(m, Rj, vals[0]);
            for (uint32_t e = 1; all_ext_same && e < E; e++)
                if (vals[e] != vals[0])
                    all_ext_same = false;
            XPhiPlan plan;
            plan.j = j;
            plan.xphi = px;
            if (all_ext_same) {
                plan.passthrough = true;
                plan.passthrough_val = vals[0];
            } else {
                plan.edges.resize(E);
                for (uint32_t e = 0; e < E; e++) {
                    if (is_internal_val(m, Rj, vals[e])) {
                        const ValueId r0v = to_r0_val(j, vals[e]);
                        if (!r0v || m.insts[r0v].ty == Ty::Tuple || m.insts[r0v].ty == Ty::Void)
                            return rej("xphi_unmapped_internal_val");
                        plan.edges[e] = {false, r0v};
                    } else {
                        if (m.insts[vals[e]].ty == Ty::Tuple || m.insts[vals[e]].ty == Ty::Void)
                            return rej("xphi_bad_ext_ty");
                        plan.edges[e] = {true, vals[e]};
                    }
                }
            }
            xphi_plans.push_back(std::move(plan));
        }
    }

    // 3. Dry-run local CFG construction & structuring BEFORE mutating m!
    //    Construct tentative fn_blocks / fn_succs using placeholder IDs for H_pre and X_ret.
    const BlockId kTmpPre = BlockId(m.blocks.size());
    const BlockId kTmpRet = BlockId(m.blocks.size() + (R0.has_loop_back ? 1u : 0u));
    {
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
            return rej("dry_run_cfg_fail");
    }

    // 4. Pre-check parameter & return counts BEFORE mutating m.
    //    First compute P_out for every j (needed for HeaderPhiInit values).
    std::vector<std::vector<BlockId>> P_out(K);
    for (uint32_t j = 0; j < K; j++) {
        for (BlockId p : m.blocks[cls.insts[j].H].preds)
            if (!m.blocks[p].dead && !in_r[j].count(p))
                P_out[j].push_back(p);
        if (P_out[j].empty())
            return false;
    }

    // Check parameter count upper bound (exact interning happens after C_j pre-call Phis are materialized).
    if (cls.sites.size() + xphi_plans.size() * E > kMaxParams * 4) {
        // Quick sanity bound; we also check exact deduplicated count below before finishing.
    }

    // 5. Commit phase: create C_0..C_{K-1} blocks (note: C_j pre-call Phis live here), H_pre (if loop), X_ret.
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

    BlockId H_pre = kNo;
    if (R0.has_loop_back) {
        H_pre = BlockId(m.blocks.size());
        IrBlock pre;
        pre.id = H_pre;
        pre.succs = {R0.H};
        pre.group_uniform = m.blocks[R0.H].group_uniform;
        m.blocks.push_back(std::move(pre));
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = uint64_t(R0.H);
        m.add(H_pre, std::move(br));
    }

    const BlockId X_ret = BlockId(m.blocks.size());
    {
        IrBlock retb;
        retb.id = X_ret;
        retb.preds = R0.exit_preds;
        retb.group_uniform = m.blocks[R0.X].group_uniform;
        m.blocks.push_back(std::move(retb));
        IrInst rt;
        rt.op = Op::Return;
        rt.ty = Ty::Void;
        m.add(X_ret, std::move(rt));
    }

    // Build K-tuples for every ExtSite (materializing HeaderPhiInit Phis in C_j when needed).
    const size_t n_sites = cls.sites.size();
    std::vector<std::vector<ValueId>> site_tuples(n_sites, std::vector<ValueId>(K, 0));
    for (size_t si = 0; si < n_sites; si++) {
        const ExtSite& es = cls.sites[si];
        if (es.kind == ExtSite::HeaderPhiInit) {
            site_tuples[si][0] = materialize_header_init(m, C_blk[0], P_out[0], es.inst_id);
            for (uint32_t j = 1; j < K; j++)
                site_tuples[si][j] = materialize_header_init(m, C_blk[j], P_out[j], cls.matches[j].b_vals[si]);
        } else {
            ValueId v0 = 0;
            const IrInst& ins0 = m.insts[es.inst_id];
            if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg)
                v0 = ins0.args[es.slot];
            else
                v0 = ins0.extra[es.slot];
            site_tuples[si][0] = v0;
            for (uint32_t j = 1; j < K; j++)
                site_tuples[si][j] = cls.matches[j].b_vals[si];
        }
    }

    // Intern parameters by K-tuple (keeping module-scoped constants inline when identical across all K instances).
    OutlinedFn fn;
    const BlockId fn_entry = R0.has_loop_back ? H_pre : R0.H;
    std::map<std::vector<ValueId>, uint32_t> tuple_to_param;
    std::vector<std::vector<ValueId>> call_args(K);

    auto get_or_add_param = [&](const std::vector<ValueId>& tup, Ty ty, bool locked_const) -> ValueId {
        bool all_same = true;
        for (uint32_t j = 1; j < K; j++)
            if (tup[j] != tup[0])
                all_same = false;
        if (all_same && (locked_const || is_module_const(m, tup[0])))
            return tup[0];
        auto it = tuple_to_param.find(tup);
        if (it != tuple_to_param.end())
            return fn.params[it->second];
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
        tuple_to_param[tup] = pidx;
        for (uint32_t j = 0; j < K; j++)
            call_args[j].push_back(tup[j]);
        return pid;
    };

    // Rewrite R0 external operand sites to Op::Param (or keep inline constant) and record header Phi param values.
    std::unordered_map<ValueId, ValueId> header_phi_param;
    for (size_t si = 0; si < n_sites; si++) {
        const ExtSite& es = cls.sites[si];
        const ValueId pv = get_or_add_param(site_tuples[si], es.ty, es.locked_const);
        if (es.kind == ExtSite::HeaderPhiInit) {
            header_phi_param[es.inst_id] = pv;
        } else if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg) {
            m.insts[es.inst_id].args[es.slot] = pv;
        } else {
            m.insts[es.inst_id].extra[es.slot] = pv;
        }
    }

    // Finalize fn.ret_vals: first all direct live-out values, then X_ret exit-edge Phis.
    // Pack non-passthrough X_j.phis across instances j=0..K-1 by (ty, internal/external exit-edge pattern, dup) so K
    // isomorphic instances share O(1) Op::Params and O(1) X_ret return slots instead of O(K).
    fn.ret_vals = direct_ret_r0;
    struct XPhiSig {
        Ty ty = Ty::U32;
        uint32_t dup = 0;
        std::vector<std::pair<uint8_t, ValueId>> pat; // per exit edge: (0, r0v) internal, (1, 0) external
        bool operator<(const XPhiSig& o) const {
            if (ty != o.ty)
                return ty < o.ty;
            if (dup != o.dup)
                return dup < o.dup;
            return pat < o.pat;
        }
    };
    std::map<XPhiSig, std::vector<size_t>> xphi_groups;
    {
        std::vector<std::map<std::pair<Ty, std::vector<std::pair<uint8_t, ValueId>>>, uint32_t>> per_j_dup(K);
        for (size_t pi = 0; pi < xphi_plans.size(); pi++) {
            const XPhiPlan& xp = xphi_plans[pi];
            if (xp.passthrough)
                continue;
            const Ty pty = m.insts[xp.xphi].ty;
            std::vector<std::pair<uint8_t, ValueId>> pat(E);
            for (uint32_t e = 0; e < E; e++)
                pat[e] = xp.edges[e].first ? std::pair<uint8_t, ValueId>{1, 0}
                                           : std::pair<uint8_t, ValueId>{0, xp.edges[e].second};
            const uint32_t dup = per_j_dup[xp.j][{pty, pat}]++;
            xphi_groups[{pty, dup, std::move(pat)}].push_back(pi);
        }
    }
    std::map<std::vector<ValueId>, uint32_t> xret_phi_slot;
    for (const auto& [sig, plan_idxs] : xphi_groups) {
        const Ty pty = sig.ty;
        std::vector<ValueId> canon(E, 0);
        for (uint32_t e = 0; e < E; e++) {
            if (sig.pat[e].first == 0) {
                canon[e] = sig.pat[e].second; // internal R0 ValueId
            } else {
                ValueId first_ext = 0;
                bool all_present_same_const = true;
                for (size_t pi : plan_idxs) {
                    const ValueId ext_v = xphi_plans[pi].edges[e].second;
                    if (!first_ext)
                        first_ext = ext_v;
                    if (ext_v != first_ext || !is_module_const(m, ext_v))
                        all_present_same_const = false;
                }
                if (all_present_same_const && first_ext) {
                    canon[e] = first_ext;
                } else {
                    const ValueId fill = (plan_idxs.size() == K) ? 0 : make_undef(m, pty);
                    std::vector<ValueId> tup(K, fill);
                    for (size_t pi : plan_idxs)
                        tup[xphi_plans[pi].j] = xphi_plans[pi].edges[e].second;
                    canon[e] = get_or_add_param(tup, pty, false);
                }
            }
        }
        bool all_same = true;
        for (uint32_t e = 1; e < E; e++)
            if (canon[e] != canon[0])
                all_same = false;
        uint32_t slot = kNo;
        if (all_same) {
            auto dit = direct_ret_slot.find(canon[0]);
            if (dit != direct_ret_slot.end()) {
                slot = dit->second;
            } else {
                slot = uint32_t(fn.ret_vals.size());
                fn.ret_vals.push_back(canon[0]);
                direct_ret_slot[canon[0]] = slot;
            }
        } else {
            auto xit = xret_phi_slot.find(canon);
            if (xit != xret_phi_slot.end()) {
                slot = xit->second;
            } else {
                IrInst rphi;
                rphi.op = Op::Phi;
                rphi.ty = pty;
                rphi.extra.reserve(E * 2);
                for (uint32_t e = 0; e < E; e++) {
                    rphi.extra.push_back(canon[e]);
                    rphi.extra.push_back(R0.exit_preds[e]);
                }
                const ValueId rpid = m.add(X_ret, std::move(rphi));
                slot = uint32_t(fn.ret_vals.size());
                fn.ret_vals.push_back(rpid);
                xret_phi_slot[canon] = slot;
            }
        }
        for (size_t pi : plan_idxs)
            xphi_plans[pi].ret_slot = slot;
    }

    // Safety guard against excessive param/return counts and unprofitable tiny/high-boundary wrappers.
    const uint64_t boundary = fn.params.size() + fn.ret_vals.size();
    const uint64_t gross_sav = uint64_t(K - 1) * uint64_t(R0.live_insts);
    const uint64_t call_cost = standalone_cost ? uint64_t(K) * (boundary / 2u + 4u) : uint64_t(K) * (boundary + 24u);
    const bool bad_ratio = standalone_cost ? (boundary >= R0.live_insts) : (boundary * 2u >= R0.live_insts);
    const bool unprofitable = enforce_profitability && (bad_ratio || gross_sav <= call_cost + min_net_sav);
    if (fn.ret_vals.size() > kMaxReturns || fn.params.size() > kMaxParams || unprofitable) {
        // Note: if we hit this rare limit after creating C_blk/H_pre/X_ret, we still have not modified the live CFG,
        // so marking those new blocks dead rolls back cleanly!
        for (BlockId cid : C_blk)
            m.blocks[cid].dead = true;
        if (H_pre != kNo)
            m.blocks[H_pre].dead = true;
        m.blocks[X_ret].dead = true;
        // Restore rewritten R0 operands from site_tuples[si][0]
        for (size_t si = 0; si < n_sites; si++) {
            const ExtSite& es = cls.sites[si];
            if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg)
                m.insts[es.inst_id].args[es.slot] = site_tuples[si][0];
            else if (es.kind == ExtSite::InstExtra || es.kind == ExtSite::PhiIn)
                m.insts[es.inst_id].extra[es.slot] = site_tuples[si][0];
        }
        if (log_dbg)
            log_dbg.printf(
                "[outline] exact REJ (K=%u N=%zu insts=%u): params=%zu rets=%zu gross=%llu cost=%llu unprof=%d\n", K,
                R0.blocks.size(), R0.live_insts, fn.params.size(), fn.ret_vals.size(), (unsigned long long)gross_sav,
                (unsigned long long)call_cost, unprofitable ? 1 : 0);
        return false;
    }

    fn.ret_tys.reserve(fn.ret_vals.size());
    for (ValueId rv : fn.ret_vals)
        fn.ret_tys.push_back(m.insts[rv].ty);

    // 6. Finalize R0's blocks as `fn.blocks` (mark them dead in main CFG, keep R0 insts alive for spv_outline).
    if (R0.has_loop_back) {
        fn.blocks.push_back(H_pre);
        // Rewrite H_0.preds = [H_pre, internal_preds...] and rewrite matched H_0.phis.
        std::vector<BlockId> new_preds{H_pre};
        for (BlockId p : m.blocks[R0.H].preds)
            if (!m.blocks[p].dead && in_r[0].count(p))
                new_preds.push_back(p);
        m.blocks[R0.H].preds = std::move(new_preds);

        std::vector<ValueId> kept_phis;
        for (ValueId pid : m.blocks[R0.H].phis) {
            IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            auto hit = header_phi_param.find(pid);
            if (hit == header_phi_param.end()) {
                pins.flags |= IF_Dead;
                continue;
            }
            std::vector<ValueId> new_ex;
            new_ex.push_back(hit->second);
            new_ex.push_back(H_pre);
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const BlockId pr = BlockId(pins.extra[k + 1]);
                if (in_r[0].count(pr)) {
                    new_ex.push_back(pins.extra[k]);
                    new_ex.push_back(pr);
                }
            }
            pins.extra = std::move(new_ex);
            kept_phis.push_back(pid);
        }
        m.blocks[R0.H].phis = std::move(kept_phis);
    } else {
        // Move H_0.phis to C_0.phis (they only merge P_out[0]!) and clear H_0.preds.
        for (ValueId pid : m.blocks[R0.H].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            m.insts[pid].block = C_blk[0];
            m.blocks[C_blk[0]].phis.push_back(pid);
        }
        m.blocks[R0.H].phis.clear();
        m.blocks[R0.H].preds.clear();
    }

    // Also drop any unmatched (unused) internal Phis in blocks_0[1..N-1].
    for (uint32_t bi = 1; bi < R0.blocks.size(); bi++) {
        IrBlock& B = m.blocks[R0.blocks[bi]];
        std::vector<ValueId> kept;
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            if (!cls.matches[0].phi_a_to_b.count(pid)) {
                m.insts[pid].flags |= IF_Dead;
                continue;
            }
            kept.push_back(pid);
        }
        B.phis = std::move(kept);
    }

    // Redirect R0 exit edges -> X_ret and collect fn.blocks / fn_succs.
    for (BlockId b : R0.blocks)
        fn.blocks.push_back(b);
    fn.blocks.push_back(X_ret);

    for (BlockId u : R0.exit_preds)
        replace_block_in_term(m, u, R0.X, X_ret);

    std::vector<std::vector<BlockId>> fn_succs;
    fn_succs.reserve(fn.blocks.size());
    for (BlockId b : fn.blocks)
        fn_succs.push_back(m.blocks[b].succs);

    // Compute fn.has_cross_lane over all live insts in fn.blocks.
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

    // Build and structure fn.cfg + fn.st with global BlockId remapping.
    const bool built = build_and_structure_outlined_cfg(m, orig_g, fn.blocks, fn_succs, fn.cfg, fn.st);
    if (!built)
        return false; // shouldn't happen after dry run

    const uint32_t fi = uint32_t(m.outlined.size());
    m.outlined.push_back(std::move(fn));
    const OutlinedFn& stored_fn = m.outlined[fi];

    // 7. Splice C_0..C_{K-1} into the main CFG (in RPO order 0..K-1 so adjacent X_a == H_b updates cleanly!).
    std::unordered_map<ValueId, ValueId> all_rep;
    for (uint32_t j = 0; j < K; j++) {
        const RegionCand& Rj = cls.insts[j];
        const BlockId cid = C_blk[j];

        // If j > 0 and !has_loop_back, move H_j.phis into C_j.phis (H_0 was already moved above).
        if (j > 0 && !Rj.has_loop_back) {
            for (ValueId pid : m.blocks[Rj.H].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                m.insts[pid].block = cid;
                m.blocks[cid].phis.push_back(pid);
            }
            m.blocks[Rj.H].phis.clear();
        }

        // Refresh C_j.preds from current live external preds of H_j (for j==0, R0.H.preds was already rewritten for
        // fn.blocks above, so use P_out[0]; for j>0, read H_j.preds dynamically to pick up any adjacent X_a == H_j!).
        std::vector<BlockId> cur_pout;
        if (j == 0) {
            cur_pout = P_out[0];
        } else {
            for (BlockId p : m.blocks[Rj.H].preds)
                if (!m.blocks[p].dead && !in_r[j].count(p))
                    cur_pout.push_back(p);
        }
        m.blocks[cid].preds = cur_pout;
        for (BlockId p : cur_pout)
            replace_block_in_term(m, p, Rj.H, cid);

        // Emit Op::Call in C_j.body (rewriting any arg already replaced by an earlier instance in all_rep).
        IrInst call;
        call.op = Op::Call;
        call.imm = fi;
        call.nresults = uint8_t(stored_fn.ret_tys.size());
        call.ty =
            stored_fn.ret_tys.empty() ? Ty::Void : (stored_fn.ret_tys.size() == 1 ? stored_fn.ret_tys[0] : Ty::Tuple);
        call.extra = call_args[j];
        for (ValueId& a : call.extra) {
            for (uint32_t gd = 0; gd < 32; gd++) {
                auto rit = all_rep.find(a);
                if (rit == all_rep.end() || rit->second == a)
                    break;
                a = rit->second;
            }
        }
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

        // Update X_j.preds: erase exit_preds_j, add cid.
        IrBlock& Xj = m.blocks[Rj.X];
        std::vector<BlockId> new_xpreds;
        new_xpreds.reserve(Xj.preds.size());
        for (BlockId p : Xj.preds)
            if (!in_r[j].count(p))
                new_xpreds.push_back(p);
        new_xpreds.push_back(cid);
        Xj.preds = std::move(new_xpreds);

        // Update X_j.phis using xphi_plans for instance j.
        for (const XPhiPlan& xp : xphi_plans) {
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

        // Record replacements for direct live-out values of instance j.
        for (uint32_t s = 0; s < direct_ret_r0.size(); s++) {
            const ValueId r0v = direct_ret_r0[s];
            ValueId rjv = r0v;
            if (j > 0) {
                if (auto bp = R0.body_pos.find(r0v); bp != R0.body_pos.end())
                    rjv = Rj.body[bp->second.first][bp->second.second];
                else if (auto pit = cls.matches[j].phi_a_to_b.find(r0v); pit != cls.matches[j].phi_a_to_b.end())
                    rjv = pit->second;
            }
            all_rep[rjv] = slot_val[s];
        }

        // Mark blocks of R_j dead in main CFG; mark duplicate copies' (j >= 1) insts IF_Dead.
        for (BlockId b : Rj.blocks) {
            m.blocks[b].dead = true;
            if (j >= 1) {
                for (ValueId id : m.blocks[b].phis)
                    m.insts[id].flags |= IF_Dead;
                for (ValueId id : m.blocks[b].body)
                    m.insts[id].flags |= IF_Dead;
            }
        }
    }
    if (H_pre != kNo)
        m.blocks[H_pre].dead = true;
    m.blocks[X_ret].dead = true;

    apply_replacements_all(m, all_rep);

    if (st) {
        st->outlined_fns++;
        st->outlined_calls += K;
    }
    return true;
}

namespace {

// Compute natural-loop nesting depth for every block in `g` using `g.back` edges.
std::vector<uint32_t> compute_loop_depth(const IrModule& m, const Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<uint32_t> depth(nb, 0);
    // Group back-edges by loop header so multi-latch loops count once per loop.
    std::unordered_map<BlockId, std::vector<BlockId>> latches;
    for (uint64_t e : g.back)
        latches[BlockId(e & 0xffffffffu)].push_back(BlockId(e >> 32));

    std::vector<uint32_t> mark(nb, 0);
    uint32_t cur = 0;
    std::vector<BlockId> wl;
    for (const auto& [hdr, ls] : latches) {
        if (hdr >= nb || m.blocks[hdr].dead)
            continue;
        cur++;
        mark[hdr] = cur;
        depth[hdr]++;
        wl.clear();
        for (BlockId l : ls) {
            if (l < nb && !m.blocks[l].dead && mark[l] != cur) {
                mark[l] = cur;
                depth[l]++;
                wl.push_back(l);
            }
        }
        while (!wl.empty()) {
            const BlockId u = wl.back();
            wl.pop_back();
            for (BlockId p : m.blocks[u].preds) {
                if (p < nb && !m.blocks[p].dead && mark[p] != cur) {
                    mark[p] = cur;
                    depth[p]++;
                    wl.push_back(p);
                }
            }
        }
    }
    return depth;
}

struct SingleRegionMetrics {
    bool valid = false;
    uint32_t n_params = 0;
    uint32_t n_rets = 0;
    uint32_t n_mem = 0;
    uint32_t n_sync = 0;
    bool has_barrier = false;
    bool has_cross_lane = false;
    bool is_branch_arm = false;
    uint32_t loop_depth = 0;
};

// Analyze a single SESE region candidate R (K=1) for soundness and exact SSA boundary (params + returns),
// without mutating `m`. Rejects locked non-constant operands, Tuple/Void boundaries, barriers, and WorkgroupAny.
SingleRegionMetrics analyze_single_region(const IrModule& m, const RegionCand& R,
                                          const std::vector<uint32_t>& loop_depth,
                                          const std::vector<std::vector<BlockId>>& use_blks) {
    SingleRegionMetrics out;
    const uint32_t N = uint32_t(R.blocks.size());
    if (N == 0 || m.blocks[R.X].dead)
        return out;

    // Collect outside predecessors of H and check branch-arm coldness.
    std::vector<BlockId> p_out;
    for (BlockId p : m.blocks[R.H].preds)
        if (!m.blocks[p].dead && !R.loc.count(p))
            p_out.push_back(p);
    if (p_out.empty())
        return out;
    out.loop_depth = loop_depth[R.H];
    if (p_out.size() == 1) {
        const IrBlock& P = m.blocks[p_out[0]];
        if (P.term && m.insts[P.term].op == Op::CondBranch && P.succs.size() == 2)
            out.is_branch_arm = true;
    }

    // Check internal ops & collect unique external SSA params.
    std::unordered_set<ValueId> ext_params;
    auto check_ext = [&](const IrInst* owner, uint32_t slot, ValueId v) -> bool {
        if (!v || v >= m.insts.size())
            return true;
        if (is_internal_val(m, R, v))
            return true;
        const IrInst& def = m.insts[v];
        if (def.ty == Ty::Tuple || def.ty == Ty::Void)
            return false;
        if (owner && operand_must_lock_const(m, *owner, slot, v, v)) {
            if (!is_module_const(m, v))
                return false;
            return true; // locked module constant stays inline
        }
        if (is_module_const(m, v))
            return true; // module constants stay inline
        ext_params.insert(v);
        return true;
    };

    for (uint32_t bi = 0; bi < N; bi++) {
        const BlockId b = R.blocks[bi];
        const IrBlock& B = m.blocks[b];
        if (bi > 0 || R.has_loop_back) {
            for (ValueId pid : B.phis) {
                const IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                if (bi == 0 && R.has_loop_back) {
                    // Header Phi init: either 1 external value or materialized Phi in C_0 -> 1 param (unless all
                    // const).
                    ValueId first = 0;
                    bool all_same_const = true;
                    for (BlockId pr : p_out) {
                        ValueId iv = 0;
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            if (BlockId(pins.extra[k + 1]) == pr) {
                                iv = pins.extra[k];
                                break;
                            }
                        }
                        if (!iv || m.insts[iv].ty == Ty::Tuple || m.insts[iv].ty == Ty::Void)
                            return out;
                        if (!first)
                            first = iv;
                        if (iv != first || !is_module_const(m, iv))
                            all_same_const = false;
                    }
                    if (!all_same_const)
                        ext_params.insert(pid); // placeholder key for header init param
                }
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const BlockId pr = BlockId(pins.extra[k + 1]);
                    if (R.loc.count(pr)) {
                        if (!check_ext(nullptr, 0, pins.extra[k]))
                            return out;
                    }
                }
            }
        }
        for (ValueId id : R.body[bi]) {
            const IrInst& ins = m.insts[id];
            if (ins.op == Op::Barrier || ins.op == Op::WorkgroupAny) {
                out.has_barrier = true;
                return out;
            }
            if (inst_is_cross_lane(m, ins))
                out.has_cross_lane = true;
            const EffectKind ek = inst_effect_kind(ins);
            if (ek == EffectKind::Read)
                out.n_mem++;
            else if (ek == EffectKind::Sync)
                out.n_sync++;
            for (uint32_t s = 0; s < 4; s++)
                if (!check_ext(&ins, s, ins.args[s]))
                    return out;
            for (uint32_t s = 0; s < ins.extra.size(); s++)
                if (!check_ext(&ins, 4u + s, ins.extra[s]))
                    return out;
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            if (tm.op == Op::CondBranch && !check_ext(&tm, 0, tm.args[0]))
                return out;
        }
    }

    // Count direct escaping live-out values (using precomputed use_blks).
    std::unordered_set<ValueId> direct_rets;
    auto check_live_out = [&](ValueId v) -> bool {
        if (v >= use_blks.size())
            return true;
        for (BlockId ub : use_blks[v]) {
            if (!R.loc.count(ub)) {
                if (m.insts[v].ty == Ty::Tuple || m.insts[v].ty == Ty::Void)
                    return false;
                direct_rets.insert(v);
                break;
            }
        }
        return true;
    };
    for (uint32_t bi = 0; bi < N; bi++) {
        for (ValueId id : R.body[bi])
            if (!check_live_out(id))
                return out;
        if (bi > 0 || R.has_loop_back) {
            for (ValueId pid : m.blocks[R.blocks[bi]].phis)
                if (!(m.insts[pid].flags & IF_Dead) && !check_live_out(pid))
                    return out;
        }
    }

    // Count non-passthrough X.phis.
    uint32_t xphi_rets = 0;
    const uint32_t E = uint32_t(R.exit_preds.size());
    for (ValueId px : m.blocks[R.X].phis) {
        const IrInst& pins = m.insts[px];
        if (pins.flags & IF_Dead)
            continue;
        std::vector<ValueId> vals(E, 0);
        for (uint32_t e = 0; e < E; e++) {
            const BlockId u = R.exit_preds[e];
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                if (BlockId(pins.extra[k + 1]) == u) {
                    vals[e] = pins.extra[k];
                    break;
                }
            }
            if (!vals[e] || m.insts[vals[e]].ty == Ty::Tuple || m.insts[vals[e]].ty == Ty::Void)
                return out;
        }
        bool all_ext_same = !is_internal_val(m, R, vals[0]);
        for (uint32_t e = 1; all_ext_same && e < E; e++)
            if (vals[e] != vals[0])
                all_ext_same = false;
        if (!all_ext_same) {
            // Check if all edges resolve to the same already-returned direct value.
            bool all_same = true;
            for (uint32_t e = 1; e < E; e++)
                if (vals[e] != vals[0])
                    all_same = false;
            if (!(all_same && direct_rets.count(vals[0])))
                xphi_rets++;
            for (uint32_t e = 0; e < E; e++)
                if (!is_internal_val(m, R, vals[e]) && !is_module_const(m, vals[e]))
                    ext_params.insert(vals[e]);
        }
    }

    out.n_params = uint32_t(ext_params.size());
    out.n_rets = uint32_t(direct_rets.size()) + xphi_rets;
    out.valid = true;
    return out;
}

// Outline one verified K=1 SESE region R into a standalone OutlinedFn (pure SSA Op::Param / OpReturnValue, zero
// Private vars) and splice a single Op::Call block C_0 into `m`.
bool apply_outline_single(IrModule& m, const Cfg& orig_g, const RegionCand& R, const ColdOutlineConfig& cfg,
                          PassStats* st) {
    if (R.blocks.empty() || m.blocks[R.X].dead)
        return false;
    std::unordered_set<BlockId> in_r(R.blocks.begin(), R.blocks.end());
    for (BlockId b : R.blocks)
        if (m.blocks[b].dead)
            return false;
    if (in_r.count(R.X))
        return false;

    std::vector<BlockId> p_out;
    for (BlockId p : m.blocks[R.H].preds)
        if (!m.blocks[p].dead && !in_r.count(p))
            p_out.push_back(p);
    if (p_out.empty())
        return false;

    // 1. Scan outside uses across live IR (excluding X.phi incoming edges from inside R).
    std::vector<uint8_t> owned(m.insts.size(), 0);
    for (uint32_t bi = 0; bi < R.blocks.size(); bi++) {
        for (ValueId v : R.body[bi])
            owned[v] = 1;
        if (bi > 0 || R.has_loop_back) {
            for (ValueId pid : m.blocks[R.blocks[bi]].phis)
                if (!(m.insts[pid].flags & IF_Dead))
                    owned[pid] = 1;
        }
    }

    std::vector<ValueId> direct_ret;
    std::unordered_map<ValueId, uint32_t> direct_ret_slot;
    bool escape_err = false;
    auto note_use = [&](BlockId ub, ValueId v, bool is_phi, BlockId phi_pred) {
        if (escape_err || !v || v >= owned.size() || !owned[v])
            return;
        if (in_r.count(ub))
            return;
        if (is_phi && ub == R.X && in_r.count(phi_pred))
            return;
        if (m.insts[v].ty == Ty::Tuple || m.insts[v].ty == Ty::Void) {
            escape_err = true;
            return;
        }
        if (!direct_ret_slot.count(v)) {
            direct_ret_slot[v] = uint32_t(direct_ret.size());
            direct_ret.push_back(v);
        }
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
                note_use(b, pins.extra[k], true, BlockId(pins.extra[k + 1]));
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                note_use(b, a, false, 0);
            for (ValueId a : ins.extra)
                note_use(b, a, false, 0);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                note_use(b, a, false, 0);
            for (ValueId a : tm.extra)
                note_use(b, a, false, 0);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        note_use(sr.block, sr.exec, false, 0);
        note_use(sr.block, sr.scc, false, 0);
        for (const auto& [r, v] : sr.regs)
            note_use(sr.block, v, false, 0);
    }
    if (escape_err)
        return false;

    // 2. Plan X.phis.
    const uint32_t E = uint32_t(R.exit_preds.size());
    struct XPlan {
        ValueId xphi = 0;
        bool passthrough = false;
        ValueId passthrough_val = 0;
        std::vector<ValueId> vals;
        uint32_t ret_slot = kNo;
    };
    std::vector<XPlan> xplans;
    for (ValueId px : m.blocks[R.X].phis) {
        const IrInst& pins = m.insts[px];
        if (pins.flags & IF_Dead)
            continue;
        XPlan xp;
        xp.xphi = px;
        xp.vals.assign(E, 0);
        for (uint32_t e = 0; e < E; e++) {
            const BlockId u = R.exit_preds[e];
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                if (BlockId(pins.extra[k + 1]) == u) {
                    xp.vals[e] = pins.extra[k];
                    break;
                }
            }
            if (!xp.vals[e] || m.insts[xp.vals[e]].ty == Ty::Tuple || m.insts[xp.vals[e]].ty == Ty::Void)
                return false;
        }
        bool all_ext_same = !is_internal_val(m, R, xp.vals[0]);
        for (uint32_t e = 1; all_ext_same && e < E; e++)
            if (xp.vals[e] != xp.vals[0])
                all_ext_same = false;
        if (all_ext_same) {
            xp.passthrough = true;
            xp.passthrough_val = xp.vals[0];
        }
        xplans.push_back(std::move(xp));
    }

    // 3. Collect all external operand sites & verify locked constants before mutating m.
    std::vector<ExtSite> sites;
    auto rec_site = [&](const IrInst* owner, uint32_t op_slot, ValueId v, ExtSite::Kind sk, ValueId site_inst,
                        uint32_t site_slot) -> bool {
        if (!v || v >= m.insts.size() || is_internal_val(m, R, v))
            return true;
        const IrInst& def = m.insts[v];
        if (def.ty == Ty::Tuple || def.ty == Ty::Void)
            return false;
        bool locked = false;
        if (owner && operand_must_lock_const(m, *owner, op_slot, v, v)) {
            if (!is_module_const(m, v))
                return false;
            locked = true;
        }
        sites.push_back({sk, site_inst, site_slot, def.ty, locked});
        return true;
    };
    for (uint32_t bi = 0; bi < R.blocks.size(); bi++) {
        const BlockId b = R.blocks[bi];
        const IrBlock& B = m.blocks[b];
        if (bi > 0 || R.has_loop_back) {
            for (ValueId pid : B.phis) {
                const IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                if (bi == 0 && R.has_loop_back)
                    sites.push_back({ExtSite::HeaderPhiInit, pid, 0, pins.ty, false});
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    if (in_r.count(BlockId(pins.extra[k + 1])))
                        if (!rec_site(nullptr, 0, pins.extra[k], ExtSite::PhiIn, pid, uint32_t(k)))
                            return false;
                }
            }
        }
        for (ValueId id : R.body[bi]) {
            const IrInst& ins = m.insts[id];
            for (uint32_t s = 0; s < 4; s++)
                if (!rec_site(&ins, s, ins.args[s], ExtSite::InstArg, id, s))
                    return false;
            for (uint32_t s = 0; s < ins.extra.size(); s++)
                if (!rec_site(&ins, 4u + s, ins.extra[s], ExtSite::InstExtra, id, s))
                    return false;
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            if (tm.op == Op::CondBranch && !rec_site(&tm, 0, tm.args[0], ExtSite::TermArg, B.term, 0))
                return false;
        }
    }

    // 4. Dry-run CFG structuring before mutating m.
    {
        const BlockId kTmpPre = BlockId(m.blocks.size());
        const BlockId kTmpRet = BlockId(m.blocks.size() + (R.has_loop_back ? 1u : 0u));
        std::vector<BlockId> tmp_blocks;
        std::vector<std::vector<BlockId>> tmp_succs;
        if (R.has_loop_back) {
            tmp_blocks.push_back(kTmpPre);
            tmp_succs.push_back({R.H});
        }
        for (BlockId b : R.blocks) {
            tmp_blocks.push_back(b);
            std::vector<BlockId> sc = m.blocks[b].succs;
            for (BlockId& s : sc)
                if (s == R.X)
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

    // 5. Commit phase: create C_0, optional H_pre, X_ret.
    const BlockId C0 = BlockId(m.blocks.size());
    {
        IrBlock cb;
        cb.id = C0;
        cb.preds = p_out;
        cb.succs = {R.X};
        cb.group_uniform = m.blocks[R.H].group_uniform;
        m.blocks.push_back(std::move(cb));
    }
    BlockId H_pre = kNo;
    if (R.has_loop_back) {
        H_pre = BlockId(m.blocks.size());
        IrBlock pre;
        pre.id = H_pre;
        pre.succs = {R.H};
        pre.group_uniform = m.blocks[R.H].group_uniform;
        m.blocks.push_back(std::move(pre));
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = uint64_t(R.H);
        m.add(H_pre, std::move(br));
    }
    const BlockId X_ret = BlockId(m.blocks.size());
    {
        IrBlock retb;
        retb.id = X_ret;
        retb.preds = R.exit_preds;
        retb.group_uniform = m.blocks[R.X].group_uniform;
        m.blocks.push_back(std::move(retb));
        IrInst rt;
        rt.op = Op::Return;
        rt.ty = Ty::Void;
        m.add(X_ret, std::move(rt));
    }

    OutlinedFn fn;
    const BlockId fn_entry = R.has_loop_back ? H_pre : R.H;
    std::unordered_map<ValueId, ValueId> val_to_param;
    std::vector<ValueId> call_args;
    auto get_or_add_param = [&](ValueId ext_v, Ty ty, bool locked_const) -> ValueId {
        if (locked_const || is_module_const(m, ext_v))
            return ext_v;
        auto it = val_to_param.find(ext_v);
        if (it != val_to_param.end())
            return it->second;
        const uint32_t pidx = uint32_t(fn.params.size());
        IrInst p;
        p.op = Op::Param;
        p.ty = ty;
        p.imm = pidx;
        p.block = fn_entry;
        p.scope = m.insts[ext_v].scope;
        const ValueId pid = ValueId(m.insts.size());
        m.insts.push_back(std::move(p));
        fn.params.push_back(pid);
        val_to_param[ext_v] = pid;
        call_args.push_back(ext_v);
        return pid;
    };

    std::vector<ValueId> orig_site_val(sites.size(), 0);
    std::unordered_map<ValueId, ValueId> header_phi_param;
    for (size_t si = 0; si < sites.size(); si++) {
        const ExtSite& es = sites[si];
        ValueId ev = 0;
        if (es.kind == ExtSite::HeaderPhiInit) {
            ev = materialize_header_init(m, C0, p_out, es.inst_id);
        } else if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg) {
            ev = m.insts[es.inst_id].args[es.slot];
        } else {
            ev = m.insts[es.inst_id].extra[es.slot];
        }
        orig_site_val[si] = ev;
        const ValueId pv = get_or_add_param(ev, es.ty, es.locked_const);
        if (es.kind == ExtSite::HeaderPhiInit)
            header_phi_param[es.inst_id] = pv;
        else if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg)
            m.insts[es.inst_id].args[es.slot] = pv;
        else
            m.insts[es.inst_id].extra[es.slot] = pv;
    }

    fn.ret_vals = direct_ret;
    std::map<std::vector<ValueId>, uint32_t> xret_phi_slot;
    for (XPlan& xp : xplans) {
        if (xp.passthrough)
            continue;
        const Ty pty = m.insts[xp.xphi].ty;
        std::vector<ValueId> canon(E, 0);
        for (uint32_t e = 0; e < E; e++) {
            const ValueId v = xp.vals[e];
            if (is_internal_val(m, R, v) || is_module_const(m, v))
                canon[e] = v;
            else
                canon[e] = get_or_add_param(v, pty, false);
        }
        bool all_same = true;
        for (uint32_t e = 1; e < E; e++)
            if (canon[e] != canon[0])
                all_same = false;
        if (all_same) {
            auto dit = direct_ret_slot.find(canon[0]);
            if (dit != direct_ret_slot.end()) {
                xp.ret_slot = dit->second;
            } else {
                const uint32_t slot = uint32_t(fn.ret_vals.size());
                fn.ret_vals.push_back(canon[0]);
                direct_ret_slot[canon[0]] = slot;
                xp.ret_slot = slot;
            }
        } else {
            auto xit = xret_phi_slot.find(canon);
            if (xit != xret_phi_slot.end()) {
                xp.ret_slot = xit->second;
            } else {
                IrInst rphi;
                rphi.op = Op::Phi;
                rphi.ty = pty;
                rphi.extra.reserve(E * 2);
                for (uint32_t e = 0; e < E; e++) {
                    rphi.extra.push_back(canon[e]);
                    rphi.extra.push_back(R.exit_preds[e]);
                }
                const ValueId rpid = m.add(X_ret, std::move(rphi));
                const uint32_t slot = uint32_t(fn.ret_vals.size());
                fn.ret_vals.push_back(rpid);
                xret_phi_slot[canon] = slot;
                xp.ret_slot = slot;
            }
        }
    }

    // Enforce strict spill budget before mutating live CFG.
    if (fn.params.size() > cfg.max_params || fn.ret_vals.size() > cfg.max_returns ||
        fn.params.size() + fn.ret_vals.size() > cfg.max_boundary || fn.ret_vals.size() > kMaxReturns ||
        fn.params.size() > kMaxParams) {
        m.blocks[C0].dead = true;
        if (H_pre != kNo)
            m.blocks[H_pre].dead = true;
        m.blocks[X_ret].dead = true;
        for (size_t si = 0; si < sites.size(); si++) {
            const ExtSite& es = sites[si];
            if (es.kind == ExtSite::InstArg || es.kind == ExtSite::TermArg)
                m.insts[es.inst_id].args[es.slot] = orig_site_val[si];
            else if (es.kind == ExtSite::InstExtra || es.kind == ExtSite::PhiIn)
                m.insts[es.inst_id].extra[es.slot] = orig_site_val[si];
        }
        return false;
    }

    fn.ret_tys.reserve(fn.ret_vals.size());
    for (ValueId rv : fn.ret_vals)
        fn.ret_tys.push_back(m.insts[rv].ty);

    if (R.has_loop_back) {
        fn.blocks.push_back(H_pre);
        std::vector<BlockId> new_preds{H_pre};
        for (BlockId p : m.blocks[R.H].preds)
            if (!m.blocks[p].dead && in_r.count(p))
                new_preds.push_back(p);
        m.blocks[R.H].preds = std::move(new_preds);

        std::vector<ValueId> kept;
        for (ValueId pid : m.blocks[R.H].phis) {
            IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            auto hit = header_phi_param.find(pid);
            if (hit == header_phi_param.end()) {
                pins.flags |= IF_Dead;
                continue;
            }
            std::vector<ValueId> new_ex{hit->second, H_pre};
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const BlockId pr = BlockId(pins.extra[k + 1]);
                if (in_r.count(pr)) {
                    new_ex.push_back(pins.extra[k]);
                    new_ex.push_back(pr);
                }
            }
            pins.extra = std::move(new_ex);
            kept.push_back(pid);
        }
        m.blocks[R.H].phis = std::move(kept);
    } else {
        for (ValueId pid : m.blocks[R.H].phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            m.insts[pid].block = C0;
            m.blocks[C0].phis.push_back(pid);
        }
        m.blocks[R.H].phis.clear();
        m.blocks[R.H].preds.clear();
    }

    for (BlockId b : R.blocks)
        fn.blocks.push_back(b);
    fn.blocks.push_back(X_ret);
    for (BlockId u : R.exit_preds)
        replace_block_in_term(m, u, R.X, X_ret);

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

    const uint32_t fi = uint32_t(m.outlined.size());
    m.outlined.push_back(std::move(fn));
    const OutlinedFn& stored = m.outlined[fi];

    for (BlockId p : p_out)
        replace_block_in_term(m, p, R.H, C0);

    IrInst call;
    call.op = Op::Call;
    call.imm = fi;
    call.nresults = uint8_t(stored.ret_tys.size());
    call.ty = stored.ret_tys.empty() ? Ty::Void : (stored.ret_tys.size() == 1 ? stored.ret_tys[0] : Ty::Tuple);
    call.extra = call_args;
    const ValueId call_id = m.add(C0, std::move(call));

    std::vector<ValueId> slot_val(stored.ret_tys.size(), 0);
    if (stored.ret_tys.size() == 1) {
        slot_val[0] = call_id;
    } else if (stored.ret_tys.size() > 1) {
        for (uint32_t s = 0; s < stored.ret_tys.size(); s++) {
            IrInst ex;
            ex.op = Op::Extract;
            ex.ty = stored.ret_tys[s];
            ex.sub = uint8_t(s);
            ex.args[0] = call_id;
            slot_val[s] = m.add(C0, std::move(ex));
        }
    }

    IrInst br;
    br.op = Op::Branch;
    br.ty = Ty::Void;
    br.imm = uint64_t(R.X);
    m.add(C0, std::move(br));

    IrBlock& Xb = m.blocks[R.X];
    std::vector<BlockId> new_xpreds;
    for (BlockId p : Xb.preds)
        if (!in_r.count(p))
            new_xpreds.push_back(p);
    new_xpreds.push_back(C0);
    Xb.preds = std::move(new_xpreds);

    for (const XPlan& xp : xplans) {
        IrInst& pins = m.insts[xp.xphi];
        std::vector<ValueId> new_ex;
        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
            if (!in_r.count(BlockId(pins.extra[k + 1]))) {
                new_ex.push_back(pins.extra[k]);
                new_ex.push_back(pins.extra[k + 1]);
            }
        }
        new_ex.push_back(xp.passthrough ? xp.passthrough_val : slot_val[xp.ret_slot]);
        new_ex.push_back(C0);
        pins.extra = std::move(new_ex);
    }

    std::unordered_map<ValueId, ValueId> rep;
    for (uint32_t s = 0; s < direct_ret.size(); s++)
        rep[direct_ret[s]] = slot_val[s];
    for (BlockId b : R.blocks)
        m.blocks[b].dead = true;
    if (H_pre != kNo)
        m.blocks[H_pre].dead = true;
    m.blocks[X_ret].dead = true;
    apply_replacements_all(m, rep);

    if (st) {
        st->outlined_fns++;
        st->outlined_calls++;
    }
    return true;
}

} // namespace

uint32_t apply_cold_spill_budget_outlining(IrModule& m, Cfg& g, const ColdOutlineConfig& cfg, PassStats* st) {
    const uint32_t init_insts = count_live_insts(m);
    if (init_insts < cfg.min_module_insts)
        return 0;

    const TraceLog dbg = cfg.log;
    uint32_t outlined = 0;
    for (uint32_t round = 0; round < cfg.max_regions; round++) {
        const std::vector<uint32_t> ipdom = compute_ipdom(m);
        const std::vector<uint32_t> loop_depth = compute_loop_depth(m, g);
        const std::vector<BlockMeta> meta = build_block_meta(m);
        const uint32_t nb = uint32_t(m.blocks.size());
        DiscoverScratch sc(nb);

        // Build per-ValueId use-block index once per round.
        std::vector<std::vector<BlockId>> use_blks(m.insts.size());
        auto rec_use = [&](ValueId v, BlockId ub) {
            if (!v || v >= use_blks.size())
                return;
            auto& vec = use_blks[v];
            if (vec.empty() || vec.back() != ub)
                vec.push_back(ub);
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
                    rec_use(pins.extra[k], b);
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (ValueId a : ins.args)
                    rec_use(a, b);
                for (ValueId a : ins.extra)
                    rec_use(a, b);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args)
                    rec_use(a, b);
                for (ValueId a : tm.extra)
                    rec_use(a, b);
            }
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            rec_use(sr.exec, sr.block);
            rec_use(sr.scc, sr.block);
            for (const auto& [r, v] : sr.regs)
                rec_use(v, sr.block);
        }

        struct ScoredCand {
            CandProto proto;
            SingleRegionMetrics met;
            double score = 0.0;
        };
        auto is_branch_arm_hdr = [&](BlockId H) -> bool {
            uint32_t out_p = 0;
            BlockId only_p = kNo;
            for (BlockId p : m.blocks[H].preds) {
                if (p < nb && !m.blocks[p].dead && !g.dominates(H, p)) {
                    out_p++;
                    only_p = p;
                }
            }
            if (out_p != 1 || only_p == kNo)
                return false;
            const IrBlock& PB = m.blocks[only_p];
            return PB.term && m.insts[PB.term].op == Op::CondBranch;
        };

        std::vector<ScoredCand> cands;
        for (BlockId H : m.rpo) {
            if (H == 0 || meta[H].forbidden)
                continue;
            if (!cfg.audit_only) {
                if (H < loop_depth.size() && loop_depth[H] > cfg.max_loop_depth)
                    continue;
                if (cfg.require_branch_arm && !is_branch_arm_hdr(H))
                    continue;
            }
            uint32_t X = ipdom[H];
            for (uint32_t step = 0; step < kMaxPdomSteps && X < nb; step++) {
                CandProto proto;
                bool fatal_for_h = false;
                if (discover_region_proto(m, g, meta, H, X, cfg.min_region_insts, false, sc, proto, fatal_for_h)) {
                    // Reject whole-module spans (>= 75% of live insts).
                    if (proto.live_insts * 4u < init_insts * 3u) {
                        RegionCand rc = materialize_region_cand(m, proto, sc);
                        SingleRegionMetrics met = analyze_single_region(m, rc, loop_depth, use_blks);
                        if (met.valid) {
                            const uint32_t bnd = met.n_params + met.n_rets;
                            const double sc_val = double(proto.live_insts) / double(std::max(1u, bnd + 4u));
                            cands.push_back({proto, met, sc_val});
                        }
                    }
                } else if (fatal_for_h) {
                    break;
                }
                const uint32_t nx = ipdom[X];
                if (nx == X)
                    break;
                X = nx;
            }
        }

        std::sort(cands.begin(), cands.end(), [](const ScoredCand& a, const ScoredCand& b) {
            if (a.proto.live_insts != b.proto.live_insts)
                return a.proto.live_insts > b.proto.live_insts;
            return a.score > b.score;
        });

        if (dbg && round == 0) {
            dbg.printf("[cold_outline] init_insts=%u total_valid_cands=%zu (top 25 by live_insts):\n", init_insts,
                       cands.size());
            dbg.printf("  %5s %5s %5s %6s %4s %4s %4s %4s %4s %3s %3s %6s\n", "H", "X", "blks", "insts", "prm", "ret",
                       "bnd", "mem", "sync", "ld", "arm", "ratio");
            const size_t lim = std::min<size_t>(cands.size(), 25u);
            for (size_t i = 0; i < lim; i++) {
                const auto& c = cands[i];
                dbg.printf("  %5u %5u %5u %6u %4u %4u %4u %4u %4u %3u %3u %6.1f\n", c.proto.H, c.proto.X,
                           c.proto.nblocks, c.proto.live_insts, c.met.n_params, c.met.n_rets,
                           c.met.n_params + c.met.n_rets, c.met.n_mem, c.met.n_sync, c.met.loop_depth,
                           c.met.is_branch_arm ? 1u : 0u, c.score);
            }
        }
        if (cfg.audit_only)
            break;

        // Filter by strict spill budget & coldness, then rank by highest insts/boundary score.
        std::vector<ScoredCand> eligible;
        for (const auto& c : cands) {
            if (c.met.loop_depth > cfg.max_loop_depth)
                continue;
            if (cfg.require_branch_arm && !c.met.is_branch_arm)
                continue;
            if (c.met.n_params > cfg.max_params || c.met.n_rets > cfg.max_returns ||
                c.met.n_params + c.met.n_rets > cfg.max_boundary)
                continue;
            eligible.push_back(c);
        }
        std::sort(eligible.begin(), eligible.end(), [](const ScoredCand& a, const ScoredCand& b) {
            if (a.score != b.score)
                return a.score > b.score;
            return a.proto.live_insts > b.proto.live_insts;
        });

        bool applied = false;
        for (const auto& c : eligible) {
            RegionCand rc = materialize_region_cand(m, c.proto, sc);
            if (apply_outline_single(m, g, rc, cfg, st)) {
                if (dbg) {
                    const auto& fn = m.outlined.back();
                    dbg.printf("[cold_outline] round %u -> K=1 fn%zu: H=%u X=%u blks=%u insts=%u params=%zu rets=%zu "
                               "ld=%u arm=%u ratio=%.1f\n",
                               round, m.outlined.size() - 1, c.proto.H, c.proto.X, c.proto.nblocks, c.proto.live_insts,
                               fn.params.size(), fn.ret_vals.size(), c.met.loop_depth, c.met.is_branch_arm ? 1u : 0u,
                               c.score);
                }
                refresh_cfg_and_rpo(m, g);
                outlined++;
                applied = true;
                break;
            }
        }
        if (!applied)
            break;
    }
    return outlined;
}

} // namespace xlat::ir::outline_detail
