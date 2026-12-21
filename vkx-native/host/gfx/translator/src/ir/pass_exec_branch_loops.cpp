// Pure single-exit per-lane EXEC-narrowing natural loop lifting (pass_exec_branch).
#include "pass_exec_branch_internal.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_branch_detail {

using namespace exec_rbw_detail;

// Lifts pure single-exit per-lane EXEC-narrowing natural loops (`cbr MaskAny(M_next), latch, exit`) to per-lane
// loops (`cbr cont_b1, latch, exit`) when no cross-lane op, barrier, LDS, WQM/derivative, or non-preserved value
// escapes the loop. Eliminates in-loop ballots/MaskAny/Mask Phis and unlocks outer SESE exec-diamond lifting.
bool lift_pure_exec_loops(IrModule& m, const Cfg& g, PassStats* st, bool b1_opt,
                          const std::vector<uint8_t>* in_lockstep_region) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (nb == 0 || m.rpo.empty() || g.irreducible_edges != 0 || g.back.empty())
        return false;

    const std::vector<uint8_t> live = compute_live_insts(m);
    std::vector<std::vector<ValueId>> users;
    std::vector<uint8_t> escapes_shell;
    build_use_lists(m, users, escapes_shell, &live);

    std::vector<uint8_t> claimed(nb, 0);
    std::vector<ValueId> rep;
    bool changed = false;

    for (BlockId H : m.rpo) {
        if (H >= nb || H >= g.blocks.size() || m.blocks[H].dead || !g.blocks[H].header || claimed[H])
            continue;
        if (m.blocks[H].preds.size() != 2)
            continue;
        BlockId pre = nb, latch = nb;
        for (BlockId pr : m.blocks[H].preds) {
            if (g.is_back(pr, H))
                latch = pr;
            else
                pre = pr;
        }
        if (pre >= nb || latch >= nb || pre == latch || m.blocks[pre].dead || m.blocks[latch].dead)
            continue;
        if (g.dominates(H, pre) || !g.dominates(H, latch))
            continue;

        // Collect natural loop body and reject nested loops (innermost lift first across cascade rounds).
        std::vector<BlockId> body{H};
        std::vector<uint8_t> in_loop(nb, 0);
        in_loop[H] = 1;
        bool bad_loop = false;
        if (!in_loop[latch]) {
            in_loop[latch] = 1;
            body.push_back(latch);
        }
        for (size_t qi = 1; qi < body.size(); ++qi) {
            const BlockId x = body[qi];
            if (x >= g.blocks.size() || !g.dominates(H, x) || (x != H && g.blocks[x].header)) {
                bad_loop = true;
                break;
            }
            for (BlockId pr : m.blocks[x].preds) {
                if (pr >= nb || m.blocks[pr].dead) {
                    bad_loop = true;
                    break;
                }
                if (!in_loop[pr]) {
                    if (pr >= g.blocks.size() || !g.dominates(H, pr)) {
                        bad_loop = true;
                        break;
                    }
                    in_loop[pr] = 1;
                    body.push_back(pr);
                }
            }
            if (bad_loop)
                break;
        }
        if (bad_loop)
            continue;
        bool overlap = false;
        for (BlockId x : body) {
            if (claimed[x] || (in_lockstep_region && x < in_lockstep_region->size() && (*in_lockstep_region)[x])) {
                overlap = true;
                break;
            }
        }
        if (overlap)
            continue;

        // Require single exit edge `(exit_blk, exit_succ)` with `exit_blk` branching on `MaskAny(M_next)`.
        BlockId exit_blk = nb, exit_succ = nb;
        uint32_t exit_edges = 0;
        for (BlockId x : body) {
            if (m.blocks[x].succs.empty()) {
                bad_loop = true;
                break;
            }
            for (BlockId s : m.blocks[x].succs) {
                if (s >= nb || m.blocks[s].dead) {
                    bad_loop = true;
                    break;
                }
                if (!in_loop[s]) {
                    exit_blk = x;
                    exit_succ = s;
                    exit_edges++;
                }
            }
            if (bad_loop)
                break;
        }
        if (bad_loop || exit_edges != 1 || exit_blk >= nb || !m.blocks[exit_blk].term)
            continue;

        const IrInst& xtm = m.insts[m.blocks[exit_blk].term];
        if (xtm.op != Op::CondBranch || !xtm.args[0])
            continue;
        ValueId c = strip_copy(m, xtm.args[0]);
        ValueId lnot_id = 0;
        bool inv = false;
        if (c && m.insts[c].op == Op::LNot) {
            if (users[c].size() != 1 || users[c][0] != m.blocks[exit_blk].term)
                continue;
            lnot_id = c;
            inv = true;
            c = strip_copy(m, m.insts[c].args[0]);
        }
        if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
            continue;
        if (m.stage == Stage::pixel && (!(m.insts[c].flags & IF_QuadOutsideZero) ||
                                        (m.insts[c].flags & IF_QuadOutsideOne) || (m.insts[c].flags & IF_PerLane)))
            continue;
        bool all_const = false;
        if (m.is_const_mask(m.insts[c].args[0], all_const))
            continue;
        const ValueId expected_user = lnot_id ? lnot_id : m.blocks[exit_blk].term;
        if (users[c].size() != 1 || users[c][0] != expected_user)
            continue;

        const BlockId taken = cbranch_taken(xtm.imm);
        const BlockId fall = cbranch_fall(xtm.imm);
        const BlockId cont_succ = inv ? fall : taken;
        const BlockId exit_target = inv ? taken : fall;
        if (exit_target != exit_succ || cont_succ >= nb || !in_loop[cont_succ] ||
            m.blocks[cont_succ].preds.size() != 1 || m.blocks[cont_succ].preds[0] != exit_blk ||
            !g.dominates(cont_succ, latch))
            continue;

        // Collect `cont_region`: blocks in `body` dominated by `cont_succ` (only executed when `M_next` holds).
        std::vector<BlockId> cont_region;
        std::vector<uint8_t> in_cont(nb, 0);
        for (BlockId x : body) {
            if (g.dominates(cont_succ, x)) {
                in_cont[x] = 1;
                cont_region.push_back(x);
            }
        }
        const ValueId m_next = strip_copy(m, m.insts[c].args[0]);

        // Collect live Ty::Mask Phis at H and verify monotone narrowing + non-reactivation.
        struct MaskPhiInfo {
            ValueId phi = 0;
            ValueId init = 0;
            ValueId back = 0;
        };
        std::vector<MaskPhiInfo> mask_phis;
        for (ValueId pid : m.blocks[H].phis) {
            const IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || !live[pid] || pi.ty != Ty::Mask)
                continue;
            ValueId iv = 0, bv = 0;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                if (pi.extra[k + 1] == pre)
                    iv = strip_copy(m, pi.extra[k]);
                else if (pi.extra[k + 1] == latch)
                    bv = strip_copy(m, pi.extra[k]);
            }
            if (!iv || !bv) {
                bad_loop = true;
                break;
            }
            mask_phis.push_back({pid, iv, bv});
        }
        if (bad_loop || mask_phis.empty())
            continue;

        // Every Mask Phi `mp` must satisfy:
        //   (a) `M_back => M_next` (once `M_next == 0`, next iteration has `mp == 0`), AND
        //   (b) `M_back == M_next` or `M_back == MaskAnd(mp, M_next)` (so when `M_next == 1`, `mp` stays `1` == init).
        // And `M_next` must imply at least one `mp` (so once all `mp == 0`, `M_next == 0` forever).
        bool m_next_imp_mp = false;
        for (const MaskPhiInfo& mp : mask_phis) {
            const bool back_eq = (mp.back == m_next);
            const IrInst& bi = m.insts[mp.back];
            const bool back_and =
                bi.op == Op::MaskAnd && ((strip_copy(m, bi.args[0]) == mp.phi && strip_copy(m, bi.args[1]) == m_next) ||
                                         (strip_copy(m, bi.args[1]) == mp.phi && strip_copy(m, bi.args[0]) == m_next));
            if (!back_eq && !back_and) {
                bad_loop = true;
                break;
            }
            if (pred::mask_implies_deep(m, m_next, mp.phi))
                m_next_imp_mp = true;
        }
        if (bad_loop || !m_next_imp_mp)
            continue;

        // Verify loop body purity: no barriers, LDS, WQM/deriv, other cross-lane/MaskAny ops, or escaping masks.
        auto eb_imp_any_mp = [&](ValueId eb) -> bool {
            for (const MaskPhiInfo& mp : mask_phis)
                if (b1_imp_mask_local(m, g, eb, mp.phi, true))
                    return true;
            return false;
        };
        auto blk_masked_any_mp = [&](BlockId x) -> bool {
            for (const MaskPhiInfo& mp : mask_phis)
                if (block_masked_by_lifted_local(m, g, x, mp.phi, in_loop, true))
                    return true;
            return false;
        };

        for (BlockId x : body) {
            if (x != exit_blk && m.blocks[x].term) {
                const IrInst& tm = m.insts[m.blocks[x].term];
                if (tm.op == Op::CondBranch && tm.args[0]) {
                    ValueId xc = strip_copy(m, tm.args[0]);
                    if (xc && m.insts[xc].op == Op::LNot)
                        xc = strip_copy(m, m.insts[xc].args[0]);
                    if (xc && m.insts[xc].op == Op::MaskAny) {
                        bad_loop = true;
                        break;
                    }
                }
            }
            for (ValueId pid : m.blocks[x].phis) {
                const IrInst& pi = m.insts[pid];
                if ((pi.flags & IF_Dead) || !live[pid])
                    continue;
                if (escapes_shell[pid]) {
                    bad_loop = true;
                    break;
                }
                if (pi.ty == Ty::Mask) {
                    for (ValueId usr : users[pid])
                        if (m.insts[usr].block < nb && !in_loop[m.insts[usr].block])
                            bad_loop = true;
                }
            }
            if (bad_loop)
                break;
            for (ValueId id : m.blocks[x].body) {
                const IrInst& u = m.insts[id];
                if ((u.flags & IF_Dead) || !live[id])
                    continue;
                if (escapes_shell[id]) {
                    bad_loop = true;
                    break;
                }
                if (u.ty == Ty::Mask) {
                    for (ValueId usr : users[id])
                        if (m.insts[usr].block < nb && !in_loop[m.insts[usr].block])
                            bad_loop = true;
                    if (bad_loop)
                        break;
                }
                if (is_exec_branch_hard_barrier_op(u) || (m.stage == Stage::pixel && u.op == Op::Export) ||
                    is_exec_branch_lds_op(u.op) || is_exec_branch_wqm_or_deriv(u)) {
                    bad_loop = true;
                    break;
                }
                if (is_cross_lane_op(u)) {
                    if (id == c || u.op == Op::MaskFromLane)
                        continue;
                    bad_loop = true;
                    break;
                }
                if (is_exec_branch_mem_op(u.op)) {
                    if (is_predicated_effect_or_mem_op(u.op)) {
                        const ValueId ueb = op_exec_b1(u);
                        const bool ok = in_cont[x] ? (block_masked_by_lifted_local(m, g, x, m_next, in_loop, true) ||
                                                      (ueb && b1_imp_mask_local(m, g, ueb, m_next, true)))
                                                   : (blk_masked_any_mp(x) || (ueb && eb_imp_any_mp(ueb)) ||
                                                      (ueb && b1_imp_mask_local(m, g, ueb, m_next, true)));
                        if (!ok) {
                            bad_loop = true;
                            break;
                        }
                    } else if (u.op != Op::UboLoad && u.op != Op::SBufferLoad && u.op != Op::SLoad) {
                        bad_loop = true;
                        break;
                    }
                }
            }
            if (bad_loop)
                break;
        }
        if (bad_loop)
            continue;

        // Verify preservation of loop-carried Phis and escaping values on idle iterations (!M_next, then !mp).
        auto strip_bc_copy = [&](ValueId v) -> ValueId {
            for (int k = 0; k < 8 && v; ++k) {
                v = strip_copy(m, v);
                if (v && m.insts[v].op == Op::Bitcast && m.insts[v].args[0]) {
                    v = m.insts[v].args[0];
                    continue;
                }
                break;
            }
            return v;
        };
        auto eb_is_off_idle = [&](ValueId eb, BlockId blk) -> bool {
            if (!eb)
                return false;
            if (blk < nb && in_cont[blk])
                return b1_imp_mask_local(m, g, eb, m_next, true);
            return eb_imp_any_mp(eb) || b1_imp_mask_local(m, g, eb, m_next, true);
        };
        auto eval_off_to_phi = [&](ValueId v, ValueId target_phi) -> bool {
            const ValueId target_raw = strip_bc_copy(target_phi);
            std::vector<ValueId> work{v};
            std::unordered_set<ValueId> seen;
            while (!work.empty()) {
                ValueId cur = strip_bc_copy(work.back());
                work.pop_back();
                if (!cur)
                    return false;
                if (cur == target_raw)
                    continue;
                if (!seen.insert(cur).second)
                    continue;
                if (seen.size() > 64)
                    return false;
                const IrInst& ci = m.insts[cur];
                if ((ci.op == Op::LaneSelect || ci.op == Op::Select) && ci.args[0] &&
                    eb_is_off_idle(ci.args[0], ci.block)) {
                    work.push_back(ci.args[2]);
                    continue;
                }
                if (ci.op == Op::Phi && ci.block < nb && in_loop[ci.block] && ci.block != H && !ci.extra.empty()) {
                    const bool blk_off = in_cont[ci.block]
                                             ? block_masked_by_lifted_local(m, g, ci.block, m_next, in_loop, true)
                                             : blk_masked_any_mp(ci.block);
                    if (blk_off)
                        continue;
                    for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                        const BlockId pr = ci.extra[k + 1];
                        bool edge_off = edge_masked_by_lifted_local(m, g, pr, ci.block, m_next, in_loop, true);
                        if (!edge_off) {
                            for (const MaskPhiInfo& mp : mask_phis) {
                                if (edge_masked_by_lifted_local(m, g, pr, ci.block, mp.phi, in_loop, true)) {
                                    edge_off = true;
                                    break;
                                }
                            }
                        }
                        if (edge_off)
                            continue;
                        work.push_back(ci.extra[k]);
                    }
                    continue;
                }
                return false;
            }
            return true;
        };

        std::unordered_set<ValueId> preserved_vals;
        for (ValueId pid : m.blocks[H].phis) {
            const IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || !live[pid] || pi.ty == Ty::Mask)
                continue;
            ValueId bv = 0;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                if (pi.extra[k + 1] == latch)
                    bv = pi.extra[k];
            if (bv && eval_off_to_phi(bv, pid)) {
                preserved_vals.insert(strip_bc_copy(pid));
                preserved_vals.insert(strip_bc_copy(bv));
            }
        }

        // Check every live value defined in `body` that escapes `body`: must be a preserved H Phi or its back_v.
        auto check_escape = [&](ValueId id) -> bool {
            for (ValueId usr : users[id]) {
                const BlockId ub = m.insts[usr].block;
                if (ub < nb && !in_loop[ub]) {
                    const ValueId raw = strip_bc_copy(id);
                    if (m.insts[raw].block < nb && in_loop[m.insts[raw].block] && !preserved_vals.count(raw))
                        return false;
                    break;
                }
            }
            return true;
        };
        for (BlockId x : body) {
            for (ValueId pid : m.blocks[x].phis) {
                if ((m.insts[pid].flags & IF_Dead) || !live[pid])
                    continue;
                if (!check_escape(pid)) {
                    bad_loop = true;
                    break;
                }
            }
            if (bad_loop)
                break;
            for (ValueId id : m.blocks[x].body) {
                if ((m.insts[id].flags & IF_Dead) || !live[id])
                    continue;
                if (!check_escape(id)) {
                    bad_loop = true;
                    break;
                }
            }
            if (bad_loop)
                break;
        }
        if (bad_loop)
            continue;

        // Dry-run check that `m_next` can be materialized as a per-lane B1 without referencing any in-loop Ty::Mask.
        std::unordered_map<ValueId, ValueId> mp_init_mask;
        for (const MaskPhiInfo& mp : mask_phis)
            mp_init_mask[mp.phi] = mp.init;
        auto can_mat_b1 = [&](auto&& self, ValueId mv, int depth) -> bool {
            mv = strip_copy(m, mv);
            if (!mv || depth > 12)
                return false;
            bool ca = false;
            if (m.is_const_mask(mv, ca))
                return true;
            if (mp_init_mask.count(mv))
                return true;
            const IrInst& mi = m.insts[mv];
            if (mi.block >= nb || !in_loop[mi.block])
                return true; // defined outside loop -> materialize_lane_bit is safe
            switch (mi.op) {
            case Op::MaskFromLane:
                return mi.args[0] != 0;
            case Op::MaskAnd:
            case Op::MaskAndN2:
            case Op::MaskOr:
                return self(self, mi.args[0], depth + 1) && self(self, mi.args[1], depth + 1);
            case Op::MaskNot:
                return self(self, mi.args[0], depth + 1);
            case Op::MaskXor:
                if (m.is_const_mask(strip_copy(m, mi.args[0]), ca) && ca)
                    return self(self, mi.args[1], depth + 1);
                if (m.is_const_mask(strip_copy(m, mi.args[1]), ca) && ca)
                    return self(self, mi.args[0], depth + 1);
                return false;
            case Op::MaskSelect:
                return mi.args[0] != 0 && self(self, mi.args[1], depth + 1) && self(self, mi.args[2], depth + 1);
            default:
                return false;
            }
        };
        if (!can_mat_b1(can_mat_b1, m_next, 0))
            continue;

        // Commit lift! Claim all blocks in `body`.
        for (BlockId x : body)
            claimed[x] = 1;

        std::vector<ValueId> emitted;
        std::unordered_map<ValueId, ValueId> mp_init_b1;
        for (const MaskPhiInfo& mp : mask_phis) {
            // Materialize lane_bit(mp.init) in `pre` (dominates H and entire loop).
            mp_init_b1[mp.phi] = materialize_lane_bit(m, pre, mp.init, emitted, 0, b1_opt);
        }
        std::unordered_map<ValueId, ValueId> mat_cache;
        auto mat_b1 = [&](auto&& self, ValueId mv) -> ValueId {
            mv = strip_copy(m, mv);
            if (auto it = mat_cache.find(mv); it != mat_cache.end())
                return it->second;
            bool ca = false;
            if (m.is_const_mask(mv, ca))
                return mat_cache[mv] = m.cbool(ca);
            if (auto it = mp_init_b1.find(mv); it != mp_init_b1.end())
                return mat_cache[mv] = it->second;
            const IrInst mi = m.insts[mv];
            if (mi.block >= nb || !in_loop[mi.block])
                return mat_cache[mv] = materialize_lane_bit(m, exit_blk, mv, emitted, 0, b1_opt);
            ValueId res = 0;
            auto emit_bin = [&](Op op, ValueId a, ValueId b) -> ValueId {
                IrInst ni;
                ni.op = op;
                ni.ty = Ty::B1;
                ni.args[0] = a;
                ni.args[1] = b;
                ni.orig_pc = mi.orig_pc;
                return m.add(exit_blk, ni);
            };
            auto emit_not = [&](ValueId a) -> ValueId {
                if (const ValueId na = pred::peel_b1_not(m, a))
                    return na;
                IrInst ni;
                ni.op = Op::LNot;
                ni.ty = Ty::B1;
                ni.args[0] = a;
                ni.orig_pc = mi.orig_pc;
                return m.add(exit_blk, ni);
            };
            switch (mi.op) {
            case Op::MaskFromLane:
                res = strip_copy(m, mi.args[0]);
                break;
            case Op::MaskAnd:
                res = emit_bin(Op::LAnd, self(self, mi.args[0]), self(self, mi.args[1]));
                break;
            case Op::MaskAndN2:
                res = emit_bin(Op::LAnd, self(self, mi.args[0]), emit_not(self(self, mi.args[1])));
                break;
            case Op::MaskOr:
                res = emit_bin(Op::LOr, self(self, mi.args[0]), self(self, mi.args[1]));
                break;
            case Op::MaskNot:
                res = emit_not(self(self, mi.args[0]));
                break;
            case Op::MaskXor:
                if (m.is_const_mask(strip_copy(m, mi.args[0]), ca) && ca)
                    res = emit_not(self(self, mi.args[1]));
                else
                    res = emit_not(self(self, mi.args[0]));
                break;
            case Op::MaskSelect: {
                IrInst ni;
                ni.op = Op::Select;
                ni.ty = Ty::B1;
                ni.args[0] = mi.args[0];
                ni.args[1] = self(self, mi.args[1]);
                ni.args[2] = self(self, mi.args[2]);
                ni.orig_pc = mi.orig_pc;
                res = m.add(exit_blk, ni);
                break;
            }
            default:
                break;
            }
            return mat_cache[mv] = res;
        };

        const ValueId cont_b1 = mat_b1(mat_b1, m_next);
        ValueId br_cond = cont_b1;
        if (inv) {
            IrInst nl;
            nl.op = Op::LNot;
            nl.ty = Ty::B1;
            nl.args[0] = cont_b1;
            nl.orig_pc = m.insts[c].orig_pc;
            br_cond = m.add(exit_blk, nl);
        }
        IrInst& br_term = m.insts[m.blocks[exit_blk].term];
        br_term.args[0] = br_cond;
        br_term.flags |= IF_ExecBranchLifted;

        const ValueId ctrue = m.cbool(true);
        for (BlockId x : body) {
            m.blocks[x].group_uniform = false;
            // On every iteration of the lifted per-lane loop, lane_bit(mp.phi) == mp_init_b1[mp.phi] (on iter 0
            // it equals lane_bit(mp.init); on iter k>=1 the lane took cont_b1 so m_next==true => mp.back==true==init).
            // Rewriting MaskLaneBit(mp.phi) inside `body` severs any remaining uses of the loop's Ty::Mask Phis
            // (including those emitted by earlier inner-diamond lifts) so they sweep immediately and unlock outer
            // SESE exec-branch lifting.
            for (ValueId id : m.blocks[x].body) {
                IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::MaskLaneBit || !ins.args[0])
                    continue;
                const ValueId mv = strip_copy(m, ins.args[0]);
                if (auto it = mp_init_b1.find(mv); it != mp_init_b1.end()) {
                    if (rep.size() < m.insts.size())
                        rep.resize(m.insts.size(), 0);
                    rep[id] = it->second;
                    ins.flags |= IF_Dead;
                } else if (in_cont[x] && mv == m_next) {
                    if (rep.size() < m.insts.size())
                        rep.resize(m.insts.size(), 0);
                    rep[id] = ctrue;
                    ins.flags |= IF_Dead;
                }
            }
        }

        // Inside `cont_region`, `cont_b1` (and `m_next`) hold for every lane.
        for (BlockId x : cont_region) {
            for (ValueId id : m.blocks[x].body) {
                IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::LaneSelect) {
                    if (lane_active_implies_eb(m, g, cont_b1, m_next, ins.args[0], true)) {
                        if (rep.size() < m.insts.size())
                            rep.resize(m.insts.size(), 0);
                        rep[id] = ins.args[1];
                        ins.flags |= IF_Dead;
                        if (st)
                            st->exec_branch_ls_elided++;
                    }
                } else if (is_predicated_effect_or_mem_op(ins.op)) {
                    const ValueId eb = op_exec_b1(ins);
                    if (ins.op != Op::ImgSample && eb && eb != ctrue &&
                        lane_active_implies_eb(m, g, cont_b1, m_next, eb, true))
                        set_op_exec_b1(ins, ctrue);
                } else if (ins.op == Op::LAnd) {
                    if (lane_active_implies_eb(m, g, cont_b1, m_next, ins.args[0], true)) {
                        if (rep.size() < m.insts.size())
                            rep.resize(m.insts.size(), 0);
                        rep[id] = ins.args[1];
                        ins.flags |= IF_Dead;
                    } else if (lane_active_implies_eb(m, g, cont_b1, m_next, ins.args[1], true)) {
                        if (rep.size() < m.insts.size())
                            rep.resize(m.insts.size(), 0);
                        rep[id] = ins.args[0];
                        ins.flags |= IF_Dead;
                    }
                }
            }
        }

        // Collapse header B1 exec Phis `bp = phi [init_b, pre], [back_b, latch]` to `init_b` whenever
        // `m_next` implies both `back_b` and `init_b` (on iter 0 bp==init_b; on iter 1+, cont_b1==true =>
        // back_b==true==init_b).
        for (ValueId pid : m.blocks[H].phis) {
            IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || pi.ty != Ty::B1)
                continue;
            ValueId init_b = 0, back_b = 0;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                if (pi.extra[k + 1] == pre)
                    init_b = strip_copy(m, pi.extra[k]);
                else if (pi.extra[k + 1] == latch)
                    back_b = strip_copy(m, pi.extra[k]);
            }
            if (init_b && back_b && lane_active_implies_eb(m, g, cont_b1, m_next, back_b, true) &&
                lane_active_implies_eb(m, g, cont_b1, m_next, init_b, true)) {
                if (rep.size() < m.insts.size())
                    rep.resize(m.insts.size(), 0);
                rep[pid] = init_b;
                pi.flags |= IF_Dead;
            }
        }

        if (st)
            st->exec_branches_lifted++;
        changed = true;
    }

    if (!rep.empty())
        apply_replacements(m, rep);
    return changed;
}

} // namespace xlat::ir::exec_branch_detail
