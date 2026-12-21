// Pure-ALU MaskAny chain fusion and disjoint lifted EXEC-diamond fusion (pass_exec_branch).
#include "pass_exec_branch_internal.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_branch_detail {

using namespace exec_rbw_detail;

// Fuses consecutive pure-ALU MaskAny early-out guards sharing the same skip target:
//   A: cbr(!MaskAny(m_A), skip, B)
//   B: <pure side-effect-free ALU/mask/select ops>; cbr(!MaskAny(m_B), skip, C)
// where B has unique pred A, m_B implies m_A (so m_A == 0 => m_B == 0), and every live Phi at `skip` agrees between
// A's edge and B's edge whenever m_A == 0. Eliminating A's MaskAny turns A into `br B`, collapsing multi-step
// short-circuit chains (e.g., 4-way fclass/RayQuery guards and shadow-mask early-outs) into a single VOTE.ANY /
// WARPSYNC (or BAR.SYNC in WorkgroupLockstep) and killing intermediate exec-mask live ranges.
bool fuse_pure_alu_mask_any_chains(IrModule& m, Cfg& g, const std::vector<uint8_t>* in_lockstep_region,
                                   bool ext_b1_pred) {
    if (m.stage != Stage::compute && m.stage != Stage::mesh)
        return false;
    if (g.irreducible_edges != 0)
        return false;

    auto extract_mask_any_cbr = [&](BlockId blk, ValueId& out_ma, ValueId& out_lnot, ValueId& out_mask,
                                    BlockId& out_skip, BlockId& out_next) -> bool {
        if (blk >= m.blocks.size() || m.blocks[blk].dead || !m.blocks[blk].term)
            return false;
        const IrInst& tm = m.insts[m.blocks[blk].term];
        if (tm.op != Op::CondBranch || !tm.args[0])
            return false;
        ValueId c = strip_copy(m, tm.args[0]);
        ValueId lnot_id = 0;
        bool inv = false;
        if (c && m.insts[c].op == Op::LNot) {
            lnot_id = c;
            inv = true;
            c = strip_copy(m, m.insts[c].args[0]);
        }
        if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
            return false;
        bool ca = false;
        if (m.is_const_mask(m.insts[c].args[0], ca))
            return false;
        const BlockId taken = cbranch_taken(tm.imm);
        const BlockId fall = cbranch_fall(tm.imm);
        out_ma = c;
        out_lnot = lnot_id;
        out_mask = strip_copy(m, m.insts[c].args[0]);
        out_skip = inv ? taken : fall;
        out_next = inv ? fall : taken;
        return out_skip < m.blocks.size() && out_next < m.blocks.size() && out_skip != out_next;
    };

    auto is_pure_chain_op = [&](const IrInst& u) -> bool {
        if (is_exec_branch_hard_barrier_op(u) || is_exec_branch_lds_op(u.op) || is_exec_branch_wqm_or_deriv(u) ||
            is_exec_branch_mem_op(u.op))
            return false;
        switch (u.op) {
        case Op::MaskFromLane:
        case Op::MaskAnd:
        case Op::MaskAndN2:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskNot:
        case Op::MaskSelect:
        case Op::MaskLaneBit:
        case Op::LaneSelect:
            return true;
        default:
            return is_pure_op(u.op) && !is_cross_lane_op(u);
        }
    };

    auto is_empty_trampoline = [&](BlockId x, BlockId expected_pred, const std::vector<uint8_t>& live,
                                   BlockId& out_target) -> bool {
        if (x >= m.blocks.size() || m.blocks[x].dead || m.blocks[x].preds.size() != 1 ||
            m.blocks[x].preds[0] != expected_pred || !m.blocks[x].term)
            return false;
        if (in_lockstep_region && x < in_lockstep_region->size() && (*in_lockstep_region)[x])
            return false;
        const IrInst& tm = m.insts[m.blocks[x].term];
        if (tm.op != Op::Branch)
            return false;
        for (ValueId pid : m.blocks[x].phis)
            if (!(m.insts[pid].flags & IF_Dead) && live[pid])
                return false;
        for (ValueId id : m.blocks[x].body)
            if (!(m.insts[id].flags & IF_Dead) && live[id])
                return false;
        out_target = BlockId(tm.imm);
        return out_target < m.blocks.size() && !m.blocks[out_target].dead;
    };

    bool ever_fused = false;
    for (int iter = 0; iter < 32; iter++) {
        const uint32_t nb = uint32_t(m.blocks.size());
        const std::vector<uint8_t> live = compute_live_insts(m);
        std::vector<std::vector<ValueId>> users;
        std::vector<uint8_t> escapes_shell;
        build_use_lists(m, users, escapes_shell, &live);

        bool round_fused = false;
        for (BlockId A : m.rpo) {
            if (A >= nb || m.blocks[A].dead)
                continue;
            if (in_lockstep_region && A < in_lockstep_region->size() && (*in_lockstep_region)[A])
                continue;
            ValueId ma_A = 0, lnot_A = 0, mask_A = 0;
            BlockId skip_A = 0, B = 0;
            if (!extract_mask_any_cbr(A, ma_A, lnot_A, mask_A, skip_A, B))
                continue;
            // Require single-use MaskAny(m_A) (through optional single-use LNot) so eliminating it drops a real vote.
            if (lnot_A && (users[lnot_A].size() != 1 || users[lnot_A][0] != m.blocks[A].term))
                continue;
            const ValueId expected_ma_user = lnot_A ? lnot_A : m.blocks[A].term;
            if (users[ma_A].size() != 1 || users[ma_A][0] != expected_ma_user)
                continue;
            if (B == A || B == skip_A || m.blocks[B].dead || m.blocks[B].preds.size() != 1 || m.blocks[B].preds[0] != A)
                continue;
            if (B < g.blocks.size() && g.blocks[B].header)
                continue;
            if (in_lockstep_region && B < in_lockstep_region->size() && (*in_lockstep_region)[B])
                continue;
            bool b_has_live_phi = false;
            for (ValueId pid : m.blocks[B].phis)
                if (!(m.insts[pid].flags & IF_Dead) && live[pid])
                    b_has_live_phi = true;
            if (b_has_live_phi)
                continue;

            ValueId ma_B = 0, lnot_B = 0, mask_B = 0;
            BlockId skip_B = 0, C = 0;
            if (!extract_mask_any_cbr(B, ma_B, lnot_B, mask_B, skip_B, C))
                continue;
            if (C == B || C == A)
                continue;

            // Match common skip target T directly or through a 1-pred empty trampoline block.
            BlockId T = nb, pred_A = nb, pred_B = nb;
            BlockId tramp_A = nb, tramp_B = nb;
            const bool has_tramp_A = is_empty_trampoline(skip_A, A, live, tramp_A);
            const bool has_tramp_B = is_empty_trampoline(skip_B, B, live, tramp_B);
            if (skip_A == skip_B) {
                T = skip_A;
                pred_A = A;
                pred_B = B;
            } else if (has_tramp_A && tramp_A == skip_B) {
                T = skip_B;
                pred_A = skip_A;
                pred_B = B;
            } else if (has_tramp_B && tramp_B == skip_A) {
                T = skip_A;
                pred_A = A;
                pred_B = skip_B;
            } else if (has_tramp_A && has_tramp_B && tramp_A == tramp_B) {
                T = tramp_A;
                pred_A = skip_A;
                pred_B = skip_B;
            } else {
                continue;
            }
            if (T == A || T == B || pred_A == pred_B)
                continue;
            if (in_lockstep_region && T < in_lockstep_region->size() && (*in_lockstep_region)[T])
                continue;

            // Soundness 1: m_B must imply m_A (m_A == 0 => m_B == 0).
            if (!pred::mask_implies_deep(m, mask_B, mask_A))
                continue;

            // Soundness 2: every live op in B (excluding its terminating MaskAny/LNot) is pure, cheap ALU/mask/select.
            bool b_pure = true;
            uint32_t b_live_cnt = 0;
            for (ValueId id : m.blocks[B].body) {
                if (id == ma_B || id == lnot_B)
                    continue;
                const IrInst& u = m.insts[id];
                if ((u.flags & IF_Dead) || !live[id])
                    continue;
                if (!is_pure_chain_op(u)) {
                    b_pure = false;
                    break;
                }
                b_live_cnt++;
            }
            if (!b_pure || b_live_cnt > 32u)
                continue;

            // Soundness 3: every live Phi in T agrees between pred_A and pred_B whenever m_A == 0.
            std::vector<uint8_t> in_B(nb, 0);
            in_B[B] = 1;
            bool phis_ok = true;
            for (ValueId pid : m.blocks[T].phis) {
                const IrInst& pi = m.insts[pid];
                if ((pi.flags & IF_Dead) || !live[pid])
                    continue;
                ValueId v_A = 0, v_B = 0;
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                    if (pi.extra[k + 1] == pred_A)
                        v_A = pi.extra[k];
                    else if (pi.extra[k + 1] == pred_B)
                        v_B = pi.extra[k];
                }
                if (!v_A || !v_B) {
                    phis_ok = false;
                    break;
                }
                if (strip_copy(m, v_A) == strip_copy(m, v_B))
                    continue;
                if (pi.ty == Ty::Mask) {
                    bool ca = false;
                    const bool va_zero_off =
                        (m.is_const_mask(v_A, ca) && !ca) || pred::mask_implies_deep(m, v_A, mask_A);
                    if (va_zero_off && pred::mask_implies_deep(m, v_B, mask_A))
                        continue;
                    phis_ok = false;
                    break;
                }
                if (!agrees_off_mask_local(m, g, v_B, v_A, mask_A, in_B, ext_b1_pred)) {
                    phis_ok = false;
                    break;
                }
            }
            if (!phis_ok)
                continue;

            // Commit fusion: A unconditionally branches to B; drop pred_A from T's Phis and kill A's dead MaskAny.
            IrInst& atm = m.insts[m.blocks[A].term];
            atm.op = Op::Branch;
            atm.args[0] = 0;
            atm.imm = B;
            atm.flags &= ~IF_ExecBranchLifted;
            m.blocks[A].succs = {B};
            m.insts[ma_A].flags |= IF_Dead;
            if (lnot_A)
                m.insts[lnot_A].flags |= IF_Dead;
            for (ValueId pid : m.blocks[T].phis) {
                IrInst& pi = m.insts[pid];
                if (pi.flags & IF_Dead)
                    continue;
                std::vector<ValueId> kept;
                kept.reserve(pi.extra.size());
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                    if (pi.extra[k + 1] != pred_A) {
                        kept.push_back(pi.extra[k]);
                        kept.push_back(pi.extra[k + 1]);
                    }
                }
                pi.extra.swap(kept);
            }

            refresh_ir_cfg(m, g);
            ever_fused = true;
            round_fused = true;
            break;
        }
        if (!round_fused)
            break;
    }
    return ever_fused;
}

// Fuses consecutive disjoint lifted SESE diamonds (`if (p) { A } -> J1; J1: if (q) { B } -> J2` where
// `b1_disjoint_deep(p, q)`) into a true two-arm `if (p) { A } else if (q) { B }` (or `if (p) { A } else { B }`
// when `b1_covers_deep(p, q)`), redirecting A's exits straight to J2 so J1 Phis collapse and pre-branch values
// die across both arms.
bool fuse_disjoint_exec_diamonds(IrModule& m, Cfg& g, PassStats* st, bool opt_neg) {
    bool ever_fused = false;
    for (int iter = 0; iter < 16; iter++) {
        const uint32_t nb = uint32_t(m.blocks.size());
        if (nb == 0 || m.rpo.empty() || g.irreducible_edges != 0)
            break;
        const std::vector<uint8_t> live = compute_live_insts(m);
        std::vector<std::vector<ValueId>> users;
        std::vector<uint8_t> escapes_shell;
        // Include ALL non-IF_Dead users (even !live) so fusion never leaves a dead-but-not-IF_Dead inst
        // referencing a removed J1 Phi (verify_ir forbids any non-IF_Dead inst using an IF_Dead operand).
        build_use_lists(m, users, escapes_shell, nullptr);
        const std::vector<uint32_t> ipdom = regions_detail::compute_ipdom(m);

        // Extract active predicate and (active, skip) targets of an IF_ExecBranchLifted SESE diamond at block `b`.
        auto match_lifted_diamond = [&](BlockId b, BlockId& active, BlockId& skip, ValueId& active_b1, bool& active_neg,
                                        std::vector<BlockId>& arm, std::vector<uint8_t>& in_arm) -> bool {
            if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
                return false;
            const IrInst& tm = m.insts[m.blocks[b].term];
            if (tm.op != Op::CondBranch || !(tm.flags & IF_ExecBranchLifted) || !tm.args[0])
                return false;
            const BlockId taken = cbranch_taken(tm.imm);
            const BlockId fall = cbranch_fall(tm.imm);
            const uint32_t J = b < ipdom.size() ? ipdom[b] : nb;
            if (J >= nb || taken == fall || (taken != J && fall != J))
                return false;
            const bool inv = (taken == J);
            active = inv ? fall : taken;
            skip = J;
            if (active >= nb || m.blocks[active].dead || m.blocks[active].preds.size() != 1)
                return false;
            active_neg = false;
            if (!inv) {
                active_b1 = strip_copy(m, tm.args[0]);
            } else if (ValueId peeled = pred::peel_b1_not(m, tm.args[0])) {
                active_b1 = peeled;
            } else if (opt_neg) {
                active_b1 = strip_copy(m, tm.args[0]);
                active_neg = true;
            } else {
                return false;
            }
            if (!active_b1)
                return false;
            arm.clear();
            in_arm.assign(nb, 0);
            std::vector<BlockId> stk{active};
            in_arm[active] = 1;
            while (!stk.empty()) {
                const BlockId x = stk.back();
                stk.pop_back();
                arm.push_back(x);
                if (x == b || m.blocks[x].succs.empty())
                    return false;
                for (BlockId s : m.blocks[x].succs) {
                    if (s == skip)
                        continue;
                    if (s >= nb || m.blocks[s].dead || s >= g.blocks.size() || !g.dominates(active, s))
                        return false;
                    if (!in_arm[s]) {
                        in_arm[s] = 1;
                        stk.push_back(s);
                    }
                }
            }
            for (BlockId x : arm) {
                for (BlockId pr : m.blocks[x].preds) {
                    if (x == active && pr == b)
                        continue;
                    if (pr >= nb || !in_arm[pr])
                        return false;
                }
            }
            return true;
        };

        auto lit_disjoint = [&](ValueId a, bool na, ValueId b, bool nb_neg) -> bool {
            if (!na && !nb_neg)
                return pred::b1_disjoint_deep(m, a, b);
            if (!na && nb_neg)
                return pred_implies(m, a, b) || pred::b1_implies_deep(m, a, b);
            if (na && !nb_neg)
                return pred_implies(m, b, a) || pred::b1_implies_deep(m, b, a);
            return pred::b1_covers_deep(m, a, b);
        };
        auto lit_covers = [&](ValueId a, bool na, ValueId b, bool nb_neg) -> bool {
            if (!na && !nb_neg)
                return pred::b1_covers_deep(m, a, b);
            if (!na && nb_neg)
                return pred_implies(m, b, a) || pred::b1_implies_deep(m, b, a);
            if (na && !nb_neg)
                return pred_implies(m, a, b) || pred::b1_implies_deep(m, a, b);
            return pred::b1_disjoint_deep(m, a, b);
        };

        bool fused_this_iter = false;
        // Walk reverse-RPO so chains `if (c1) A; else if (c2) B; else if (c3) C;` fuse cleanly bottom-up.
        for (size_t ri = m.rpo.size(); ri-- > 0;) {
            const BlockId b0 = m.rpo[ri];
            BlockId active_A = 0, J1 = 0;
            ValueId p_then = 0;
            bool then_neg = false;
            std::vector<BlockId> arm_A;
            std::vector<uint8_t> in_A;
            if (!match_lifted_diamond(b0, active_A, J1, p_then, then_neg, arm_A, in_A))
                continue;
            if (J1 >= g.blocks.size() || g.blocks[J1].header)
                continue;

            BlockId active_B = 0, J2 = 0;
            ValueId p_else = 0;
            bool else_neg = false;
            std::vector<BlockId> arm_B;
            std::vector<uint8_t> in_B;
            if (!match_lifted_diamond(J1, active_B, J2, p_else, else_neg, arm_B, in_B))
                continue;
            if (J2 >= g.blocks.size() || g.blocks[J2].header || J2 == b0 || J2 == J1 || in_A[J2] || in_B[b0] ||
                in_A[J1])
                continue;

            // Every predecessor of J1 must be b0 or inside arm_A.
            bool j1_preds_ok = true;
            std::vector<BlockId> A_exits;
            for (BlockId pr : m.blocks[J1].preds) {
                if (pr == b0)
                    continue;
                if (pr < nb && in_A[pr]) {
                    A_exits.push_back(pr);
                } else {
                    j1_preds_ok = false;
                    break;
                }
            }
            if (!j1_preds_ok || A_exits.empty())
                continue;

            // Every A_exit must cleanly redirect J1 -> J2 without duplicate/ambiguous successors.
            bool exits_ok = true;
            for (BlockId ax : A_exits) {
                const IrBlock& AX = m.blocks[ax];
                if (!AX.term) {
                    exits_ok = false;
                    break;
                }
                const IrInst& atm = m.insts[AX.term];
                if (atm.op != Op::Branch && atm.op != Op::CondBranch) {
                    exits_ok = false;
                    break;
                }
                if (atm.op == Op::CondBranch && cbranch_taken(atm.imm) == J1 && cbranch_fall(atm.imm) == J1) {
                    exits_ok = false;
                    break;
                }
                for (BlockId s : AX.succs) {
                    if (s == J2) {
                        exits_ok = false;
                        break;
                    }
                }
                if (!exits_ok)
                    break;
            }
            if (!exits_ok)
                continue;

            // Disjointness check: p_then => !p_else, and p_else must not depend on any J1 Phi whose arm_A value
            // differs from b0 (so p_else evaluates identically on the A_exit -> J1 path as on b0 -> J1).
            if (!lit_disjoint(p_then, then_neg, p_else, else_neg))
                continue;

            // Verify J1.body has no side effects, no escaping uses outside {J1} U arm_B, and doesn't feed p_else from
            // a changed J1 Phi.
            bool j1_ok = true;
            for (ValueId id : m.blocks[J1].body) {
                const IrInst& u = m.insts[id];
                if (u.flags & IF_Dead)
                    continue;
                if (live[id] && (!is_pure_op(u.op) || is_exec_branch_hard_barrier_op(u) ||
                                 is_exec_branch_lds_op(u.op) || is_exec_branch_wqm_or_deriv(u) || is_cross_lane_op(u) ||
                                 is_exec_branch_mem_op(u.op) || escapes_shell[id])) {
                    j1_ok = false;
                    break;
                }
                for (ValueId usr : users[id]) {
                    const BlockId ub = m.insts[usr].block;
                    if (ub != J1 && (ub >= nb || !in_B[ub])) {
                        j1_ok = false;
                        break;
                    }
                }
                if (!j1_ok)
                    break;
            }
            if (!j1_ok)
                continue;

            // Check that p_else (and its J1-body deps) do not read any J1 Phi that differs between b0 and A_exits.
            auto j1_phi_val_for = [&](ValueId pid, BlockId pr) -> ValueId {
                const IrInst& pi = m.insts[pid];
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                    if (pi.extra[k + 1] == pr)
                        return pi.extra[k];
                return 0;
            };
            std::unordered_set<ValueId> changed_j1_phis;
            for (ValueId pid : m.blocks[J1].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                if (escapes_shell[pid]) {
                    j1_ok = false;
                    break;
                }
                const ValueId v0 = j1_phi_val_for(pid, b0);
                if (!v0) {
                    j1_ok = false;
                    break;
                }
                for (BlockId ax : A_exits) {
                    const ValueId va = j1_phi_val_for(pid, ax);
                    if (!va) {
                        j1_ok = false;
                        break;
                    }
                    if (va != v0)
                        changed_j1_phis.insert(pid);
                }
                if (!j1_ok)
                    break;
            }
            if (!j1_ok)
                continue;

            {
                std::vector<ValueId> pstk{p_else};
                std::unordered_set<ValueId> pvis;
                while (!pstk.empty() && j1_ok) {
                    const ValueId v = pstk.back();
                    pstk.pop_back();
                    if (!v || !pvis.insert(v).second)
                        continue;
                    if (changed_j1_phis.count(v)) {
                        j1_ok = false;
                        break;
                    }
                    const IrInst& vi = m.insts[v];
                    if (vi.block == J1 && vi.op != Op::Phi) {
                        for (int k = 0; k < 4; k++)
                            if (vi.args[k])
                                pstk.push_back(vi.args[k]);
                        for (ValueId e : vi.extra)
                            if (e)
                                pstk.push_back(e);
                    }
                }
            }
            if (!j1_ok)
                continue;

            // Check whether any live J1 Phi is used outside {J1} U arm_B (other than as a J2 Phi's J1-edge operand).
            bool j1_dom_j2 = true;
            for (BlockId pr : m.blocks[J2].preds) {
                if (pr != J1 && (pr >= nb || !in_B[pr])) {
                    j1_dom_j2 = false;
                    break;
                }
            }
            std::vector<ValueId> escaping_j1_phis;
            for (ValueId pid : m.blocks[J1].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                bool esc = false;
                for (ValueId usr : users[pid]) {
                    const IrInst& ui = m.insts[usr];
                    if (ui.block == J1 || (ui.block < nb && in_B[ui.block]))
                        continue;
                    if (ui.block == J2 && ui.op == Op::Phi) {
                        bool only_j1_or_b = true;
                        for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                            const BlockId epr = ui.extra[k + 1];
                            if (ui.extra[k] == pid && epr != J1 && (epr >= nb || !in_B[epr])) {
                                only_j1_or_b = false;
                                break;
                            }
                        }
                        if (only_j1_or_b)
                            continue;
                    }
                    esc = true;
                    break;
                }
                if (esc) {
                    if (!j1_dom_j2) {
                        j1_ok = false;
                        break;
                    }
                    escaping_j1_phis.push_back(pid);
                }
            }
            if (!j1_ok)
                continue;

            // --- Perform the fusion rewrite: redirect every A_exit (J1 -> J2) ---
            const bool drop_j1_to_j2 = lit_covers(p_then, then_neg, p_else, else_neg);
            const std::vector<BlockId> orig_j2_preds = m.blocks[J2].preds;

            // 1. Update every existing J2 Phi: add incoming (v_A, ax) for each ax in A_exits, and replace J1-edge
            //    or arm_B-edge uses of J1 Phis with their b0 incoming value.
            std::unordered_map<ValueId, ValueId> j1_phi_v0;
            for (ValueId pid : m.blocks[J1].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                j1_phi_v0[pid] = j1_phi_val_for(pid, b0);
            }
            for (ValueId j2p : m.blocks[J2].phis) {
                IrInst& pi = m.insts[j2p];
                if (pi.flags & IF_Dead)
                    continue;
                ValueId v_from_j1 = 0;
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                    if (pi.extra[k + 1] == J1)
                        v_from_j1 = pi.extra[k];
                }
                if (!v_from_j1)
                    continue;
                const bool from_j1_phi = (m.insts[v_from_j1].op == Op::Phi && m.insts[v_from_j1].block == J1);
                for (BlockId ax : A_exits) {
                    const ValueId va = from_j1_phi ? j1_phi_val_for(v_from_j1, ax) : v_from_j1;
                    pi.extra.push_back(va);
                    pi.extra.push_back(ax);
                }
                // Rewrite any J1-edge or B-edge reference to a J1 Phi to its b0 value.
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                    const BlockId epr = pi.extra[k + 1];
                    if (epr == J1 || (epr < nb && in_B[epr])) {
                        if (auto it = j1_phi_v0.find(pi.extra[k]); it != j1_phi_v0.end())
                            pi.extra[k] = it->second;
                    }
                }
            }

            // 2. For any live J1 Phi used directly outside {J1} U arm_B, insert a matching Phi in J2.
            std::unordered_map<ValueId, ValueId> esc_to_j2_phi;
            for (ValueId pid : escaping_j1_phis) {
                const ValueId v0 = j1_phi_v0[pid];
                IrInst np;
                np.op = Op::Phi;
                np.ty = m.insts[pid].ty;
                np.orig_pc = m.insts[pid].orig_pc;
                for (BlockId pr : orig_j2_preds) {
                    np.extra.push_back(v0);
                    np.extra.push_back(pr);
                }
                for (BlockId ax : A_exits) {
                    np.extra.push_back(j1_phi_val_for(pid, ax));
                    np.extra.push_back(ax);
                }
                const ValueId new_id = m.add(J2, np);
                esc_to_j2_phi[pid] = new_id;
            }

            // 3. Rewrite all remaining uses of J1 Phis: inside {J1} U arm_B -> v0, outside -> new J2 Phi (or v0).
            for (BlockId blk : m.rpo) {
                if (m.blocks[blk].dead)
                    continue;
                const bool inside_j1_or_b = (blk == J1 || (blk < nb && in_B[blk]));
                auto fix_val = [&](ValueId& v) {
                    auto it0 = j1_phi_v0.find(v);
                    if (it0 == j1_phi_v0.end())
                        return;
                    if (inside_j1_or_b) {
                        v = it0->second;
                    } else if (auto it2 = esc_to_j2_phi.find(v); it2 != esc_to_j2_phi.end()) {
                        v = it2->second;
                    } else {
                        v = it0->second;
                    }
                };
                for (ValueId pid : m.blocks[blk].phis) {
                    if (blk == J1 || (m.insts[pid].flags & IF_Dead))
                        continue;
                    IrInst& pi = m.insts[pid];
                    for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                        if (blk == J2 && (pi.extra[k + 1] == J1 || (pi.extra[k + 1] < nb && in_B[pi.extra[k + 1]]))) {
                            if (auto it0 = j1_phi_v0.find(pi.extra[k]); it0 != j1_phi_v0.end())
                                pi.extra[k] = it0->second;
                        } else {
                            fix_val(pi.extra[k]);
                        }
                    }
                }
                for (ValueId id : m.blocks[blk].body) {
                    IrInst& ins = m.insts[id];
                    if (ins.flags & IF_Dead)
                        continue;
                    for (int k = 0; k < 4; k++)
                        fix_val(ins.args[k]);
                    for (ValueId& e : ins.extra)
                        fix_val(e);
                }
                if (m.blocks[blk].term) {
                    IrInst& tm = m.insts[m.blocks[blk].term];
                    for (int k = 0; k < 4; k++)
                        fix_val(tm.args[k]);
                    for (ValueId& e : tm.extra)
                        fix_val(e);
                }
            }
            for (ValueId pid : m.blocks[J1].phis)
                m.insts[pid].flags |= IF_Dead;
            m.blocks[J1].phis.clear();

            // 4. Redirect A_exits from J1 to J2.
            for (BlockId ax : A_exits) {
                IrBlock& AX = m.blocks[ax];
                IrInst& atm = m.insts[AX.term];
                if (atm.op == Op::Branch) {
                    atm.imm = J2;
                } else if (atm.op == Op::CondBranch) {
                    BlockId t = cbranch_taken(atm.imm), f = cbranch_fall(atm.imm);
                    if (t == J1)
                        t = J2;
                    if (f == J1)
                        f = J2;
                    atm.imm = uint64_t(t) | (uint64_t(f) << 32);
                }
                for (BlockId& s : AX.succs)
                    if (s == J1)
                        s = J2;
            }

            // 5. If `p_then || p_else` is tautological, J1 -> J2 is dead: make J1 unconditionally branch to active_B
            //    and drop (val, J1) from every J2 Phi (killing pre-branch old_v when both arms define a register!).
            if (drop_j1_to_j2) {
                IrInst& j1tm = m.insts[m.blocks[J1].term];
                j1tm.op = Op::Branch;
                j1tm.args[0] = 0;
                j1tm.imm = active_B;
                j1tm.flags &= ~IF_ExecBranchLifted;
                m.blocks[J1].succs = {active_B};
                for (ValueId j2p : m.blocks[J2].phis) {
                    IrInst& pi = m.insts[j2p];
                    if (pi.flags & IF_Dead)
                        continue;
                    std::vector<ValueId> kept;
                    kept.reserve(pi.extra.size());
                    for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                        if (pi.extra[k + 1] != J1) {
                            kept.push_back(pi.extra[k]);
                            kept.push_back(pi.extra[k + 1]);
                        }
                    }
                    pi.extra.swap(kept);
                }
            }

            refresh_ir_cfg(m, g);
            if (st)
                st->exec_branches_fused++;
            fused_this_iter = true;
            ever_fused = true;
            break; // Recompute ipdom/users cleanly after CFG mutation.
        }
        if (!fused_this_iter)
            break;
    }
    return ever_fused;
}

} // namespace xlat::ir::exec_branch_detail
