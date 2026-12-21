// RerollRewriter Steps 8..9: loop latch/exits, post-chain rewrites, verification, and asymmetric dominance.
#include "pass_reroll_rewrite_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::reroll_detail {

// Step 8: Emit loop_latch, loop_exit, exit-target Phis, post-chain rewrites, and collapse invariant ustates.
bool RerollRewriter::emit_latch_and_exits() {
    std::vector<std::pair<uint32_t, BlockId>> latch_preds;
    if (!any_glue) {
        latch_preds.push_back({kNo, r_exit});
    } else {
        for (uint32_t j = 0; j + 1 < K; j++)
            for (BlockId gp : glue_exit_preds[j])
                latch_preds.push_back({j, gp});
    }

    for (size_t c = 0; c < carry_vals.size(); c++) {
        ValueId latch_v = carry_after_r[c];
        if (carry_from_glue[c]) {
            const uint32_t mj = carry_iter[c];
            ValueId gv = carry_vals[c];
            if (auto xit = xj_phi_at_rexit.find(gv); xit != xj_phi_at_rexit.end())
                gv = xit->second;
            else {
                for (BlockId gp : glue_exit_preds[mj])
                    if (!g.dominates(m.insts[gv].block, gp))
                        return fail("glue carry does not dominate glue exit pred");
            }
            if (latch_preds.size() == 1) {
                latch_v = gv;
            } else {
                const Ty gty = m.insts[gv].ty;
                IrInst phi;
                phi.op = Op::Phi;
                phi.ty = gty;
                phi.scope = Scope::Thread;
                for (const auto& [gj, gp] : latch_preds) {
                    phi.extra.push_back(gj == mj ? gv : carry_after_r[c]);
                    phi.extra.push_back(gp);
                }
                latch_v = m.add(loop_latch, std::move(phi));
            }
        }
        m.insts[carry_hdr_phi[c]].extra[2] = latch_v;
    }

    for (size_t uid = 0; uid < unified_states.size(); uid++) {
        const UnifiedState& us = unified_states[uid];
        if (!us.hdr_phi)
            continue;
        bool any_glue_upd = false;
        for (uint32_t mj = 0; mj + 1 < K; mj++)
            if (!ch.glue_blocks[mj].empty() && us.hj_phi[mj + 1])
                any_glue_upd = true;
        ValueId latch_v = ustate_after_r[uid];
        if (any_glue_upd) {
            IrInst phi;
            phi.op = Op::Phi;
            phi.ty = us.ty;
            phi.scope = Scope::Thread;
            for (const auto& [gj, gp] : latch_preds) {
                ValueId lv = ustate_after_r[uid];
                if (gj != kNo && !ch.glue_blocks[gj].empty() && us.hj_phi[gj + 1]) {
                    ValueId iv = 0;
                    const std::vector<ValueId>& ex = m.insts[us.hj_phi[gj + 1]].extra;
                    for (size_t k = 0; k + 1 < ex.size(); k += 2)
                        if (BlockId(ex[k + 1]) == gp) {
                            iv = ex[k];
                            break;
                        }
                    if (!iv)
                        return fail("ustate missing glue pred");
                    ValueId nv = 0;
                    if (!rewrite_glue_val_for(gj, iv, nv))
                        return fail("ustate glue rewrite failed");
                    lv = nv;
                }
                phi.extra.push_back(lv);
                phi.extra.push_back(gp);
            }
            bool all_eq = !phi.extra.empty();
            for (size_t k = 2; k + 1 < phi.extra.size(); k += 2)
                if (phi.extra[k] != phi.extra[0]) {
                    all_eq = false;
                    break;
                }
            latch_v = all_eq ? phi.extra[0] : m.add(loop_latch, std::move(phi));
        }
        m.insts[us.hdr_phi].extra[2] = latch_v;
        if (latch_v == us.hdr_phi || latch_v == us.init_v)
            inv_ustate_rep[us.hdr_phi] = us.init_v;
    }

    {
        const ValueId c1 = m.c32(1);
        IrInst add;
        add.op = Op::IAdd;
        add.ty = Ty::U32;
        add.args[0] = v_iter;
        add.args[1] = c1;
        add.scope = iter_scope;
        const ValueId v_iter_next = m.add(loop_latch, std::move(add));
        m.insts[v_iter].extra[2] = v_iter_next;

        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = loop_hdr;
        m.add(loop_latch, std::move(br));
        m.blocks[loop_latch].succs = {loop_hdr};
    }

    std::vector<ValueId> carry_at_exit(carry_vals.size(), 0);
    for (size_t c = 0; c < carry_vals.size(); c++) {
        if (!break_edges.empty() && carry_from_glue[c]) {
            const uint32_t mj = carry_iter[c];
            ValueId gv = carry_vals[c];
            const bool is_xj_phi = (xj_phi_at_rexit.find(gv) != xj_phi_at_rexit.end());
            if (is_xj_phi)
                gv = xj_phi_at_rexit.at(gv);
            const Ty gty = m.insts[gv].ty;
            const BlockId gblk = m.insts[gv].block;
            IrInst phi;
            phi.op = Op::Phi;
            phi.ty = gty;
            phi.scope = Scope::Thread;
            phi.extra.push_back(carry_after_r[c]);
            phi.extra.push_back(r_exit);
            for (const auto& be : break_edges) {
                ValueId bv = carry_after_r[c];
                if (be.glue_j == mj && (is_xj_phi || g.dominates(gblk, be.orig_gb)))
                    bv = gv;
                phi.extra.push_back(bv);
                phi.extra.push_back(be.pred_blk);
            }
            carry_at_exit[c] = m.add(loop_exit, std::move(phi));
        } else {
            carry_at_exit[c] = carry_after_r[c];
        }
    }

    const uint32_t n_exits = uint32_t(exit_targets.size());
    std::vector<BlockId> exit_arm(n_exits, loop_exit);
    if (n_exits == 1) {
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = XK;
        m.add(loop_exit, std::move(br));
        m.blocks[loop_exit].succs = {XK};
    } else {
        IrInst ekphi;
        ekphi.op = Op::Phi;
        ekphi.ty = Ty::U32;
        ekphi.scope = Scope::Thread;
        ekphi.umin = 0;
        ekphi.umax = n_exits - 1;
        ekphi.extra.push_back(m.c32(0));
        ekphi.extra.push_back(r_exit);
        for (const auto& be : break_edges) {
            ekphi.extra.push_back(m.c32(be.t_idx));
            ekphi.extra.push_back(be.pred_blk);
        }
        const ValueId v_ek = m.add(loop_exit, std::move(ekphi));

        for (uint32_t t = 0; t < n_exits; t++) {
            exit_arm[t] = new_block();
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = exit_targets[t];
            m.add(exit_arm[t], std::move(br));
            m.blocks[exit_arm[t]].succs = {exit_targets[t]};
        }
        BlockId cur_d = loop_exit;
        for (uint32_t t = 0; t + 1 < n_exits; t++) {
            const ValueId ct = m.c32(t);
            IrInst cmp;
            cmp.op = Op::ICmp;
            cmp.ty = Ty::B1;
            cmp.sub = uint8_t(CmpPred::EQ);
            cmp.args[0] = v_ek;
            cmp.args[1] = ct;
            cmp.scope = Scope::Thread;
            const ValueId cond = m.add(cur_d, std::move(cmp));
            const BlockId nxt = (t + 2 == n_exits) ? exit_arm[n_exits - 1] : new_block();
            IrInst cbr;
            cbr.op = Op::CondBranch;
            cbr.ty = Ty::Void;
            cbr.sub = BH_Scalar;
            cbr.args[0] = cond;
            cbr.imm = pack_cbr(exit_arm[t], nxt);
            m.add(cur_d, std::move(cbr));
            m.blocks[cur_d].succs = {exit_arm[t], nxt};
            cur_d = nxt;
        }
    }

    // Update Phis at every exit target (copy fields before any make_undef / m.add).
    std::unordered_map<ValueId, ValueId> post_rep;
    for (uint32_t t = 0; t < n_exits; t++) {
        const BlockId T = exit_targets[t];
        std::unordered_set<BlockId> brk_orig_gbs;
        for (const auto& be : break_edges)
            if (be.t_idx == t)
                brk_orig_gbs.insert(be.orig_gb);

        bool t_has_other_pred = false;
        for (BlockId p : m.blocks[T].preds) {
            if (t == 0 && p < orig_nb && owner_kind[p] == 1 && owner_idx[p] == K - 1)
                continue;
            if (brk_orig_gbs.count(p))
                continue;
            t_has_other_pred = true;
        }

        const std::vector<ValueId> t_phis = m.blocks[T].phis;
        for (ValueId pid : t_phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const Ty pty = m.insts[pid].ty;
            const std::vector<ValueId> orig_extra = m.insts[pid].extra;
            ValueId lp = 0;
            if (break_edges.empty()) {
                lp = xk_phi_from_rk.at(pid);
            } else {
                IrInst np;
                np.op = Op::Phi;
                np.ty = pty;
                np.scope = Scope::Thread;
                np.extra.push_back(t == 0 ? xk_phi_from_rk.at(pid) : make_undef(m, pty));
                np.extra.push_back(r_exit);
                for (const auto& be : break_edges) {
                    ValueId bv = 0;
                    if (be.t_idx == t) {
                        ValueId ov = 0;
                        for (size_t k = 0; k + 1 < orig_extra.size(); k += 2)
                            if (BlockId(orig_extra[k + 1]) == be.orig_gb) {
                                ov = orig_extra[k];
                                break;
                            }
                        if (!ov)
                            return fail("exit target phi missing break_edge pred");
                        ValueId nv = 0;
                        if (!rewrite_glue_val_for(be.glue_j, ov, nv))
                            return fail("exit target phi rewrite failed");
                        bv = nv;
                    } else {
                        bv = make_undef(m, pty);
                    }
                    np.extra.push_back(bv);
                    np.extra.push_back(be.pred_blk);
                }
                lp = m.add(loop_exit, std::move(np));
            }

            if (!t_has_other_pred) {
                post_rep[pid] = lp;
                m.insts[pid].flags |= IF_Dead;
            } else {
                std::vector<ValueId> ne;
                for (size_t k = 0; k + 1 < orig_extra.size(); k += 2) {
                    const BlockId pr = BlockId(orig_extra[k + 1]);
                    if (t == 0 && pr < orig_nb && owner_kind[pr] == 1 && owner_idx[pr] == K - 1)
                        continue;
                    if (brk_orig_gbs.count(pr))
                        continue;
                    ne.push_back(orig_extra[k]);
                    ne.push_back(pr);
                }
                ne.push_back(lp);
                ne.push_back(exit_arm[t]);
                m.insts[pid].extra = std::move(ne);
            }
        }
        if (!t_has_other_pred)
            m.blocks[T].phis.clear();
    }

    // Rewrite all post-chain uses of values defined inside the chain.
    auto rewrite_post_val = [&](ValueId& v) {
        if (!v || v >= m.insts.size() || is_module_const(m, v))
            return;
        if (auto it = post_rep.find(v); it != post_rep.end()) {
            v = it->second;
            return;
        }
        if (auto it = carry_idx.find(v); it != carry_idx.end()) {
            v = carry_at_exit[it->second];
            return;
        }
        if (auto it = xj_phi_at_rexit.find(v); it != xj_phi_at_rexit.end()) {
            v = it->second;
            return;
        }
        const BlockId db = m.insts[v].block;
        if (db < orig_nb && owner_kind[db] == 1 && owner_idx[db] == K - 1) {
            if (auto it = val_map[K - 1].find(v); it != val_map[K - 1].end())
                v = it->second;
        }
    };

    // Rewrite original outside blocks plus pre_hdr (which holds H_j outside/outer-loop-backedge Phis),
    // never loop_hdr/body/r_exit/loop_latch/loop_exit whose glue-break and carry operands are already wired.
    auto rewrite_block_post = [&](BlockId b) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            return;
        for (ValueId pid : B.phis) {
            IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                rewrite_post_val(pins.extra[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId& a : ins.args)
                rewrite_post_val(a);
            for (ValueId& a : ins.extra)
                rewrite_post_val(a);
        }
        if (B.term) {
            IrInst& tm = m.insts[B.term];
            for (ValueId& a : tm.args)
                rewrite_post_val(a);
            for (ValueId& a : tm.extra)
                rewrite_post_val(a);
        }
    };
    for (BlockId b = 0; b < orig_nb; b++) {
        if (owner_kind[b] != 0)
            continue;
        rewrite_block_post(b);
    }
    rewrite_block_post(pre_hdr);
    for (ShellReturnState& sr : m.shell_returns) {
        rewrite_post_val(sr.exec);
        rewrite_post_val(sr.scc);
        for (auto& [r, v] : sr.regs)
            rewrite_post_val(v);
    }

    // Collapse loop-invariant UnifiedState Phis.
    if (!inv_ustate_rep.empty()) {
        auto fix_inv = [&](ValueId& v) {
            if (auto it = inv_ustate_rep.find(v); it != inv_ustate_rep.end())
                v = it->second;
        };
        for (BlockId b = 0; b < m.blocks.size(); b++) {
            IrBlock& B = m.blocks[b];
            if (B.dead || (b < orig_nb && owner_kind[b] == 1))
                continue;
            for (ValueId pid : B.phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                    fix_inv(pins.extra[k]);
            }
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (ValueId& a : ins.args)
                    fix_inv(a);
                for (ValueId& a : ins.extra)
                    fix_inv(a);
            }
            if (B.term) {
                IrInst& tm = m.insts[B.term];
                for (ValueId& a : tm.args)
                    fix_inv(a);
                for (ValueId& a : tm.extra)
                    fix_inv(a);
            }
        }
        for (ShellReturnState& sr : m.shell_returns) {
            fix_inv(sr.exec);
            fix_inv(sr.scc);
            for (auto& [r, v] : sr.regs)
                fix_inv(v);
        }
        auto& hphis = m.blocks[loop_hdr].phis;
        hphis.erase(std::remove_if(hphis.begin(), hphis.end(),
                                   [&](ValueId pid) {
                                       if (inv_ustate_rep.count(pid)) {
                                           m.insts[pid].flags |= IF_Dead;
                                           return true;
                                       }
                                       return false;
                                   }),
                    hphis.end());
    }
    return true;
}

// Step 9: Remove original R_0..R_{K-1}, refresh CFG, lift asymmetric multi-exit SubRegion dominance, and
// unconditionally verify the resulting IR module.
bool RerollRewriter::finalize_and_verify() {
    uint32_t removed_blks = 0;
    for (uint32_t j = 0; j < K; j++) {
        for (BlockId b : ch.insts[j].blocks) {
            IrBlock& B = m.blocks[b];
            B.dead = true;
            for (ValueId id : B.phis)
                m.insts[id].flags |= IF_Dead;
            for (ValueId id : B.body)
                m.insts[id].flags |= IF_Dead;
            if (B.term)
                m.insts[B.term].flags |= IF_Dead;
            B.phis.clear();
            B.succs.clear();
            B.preds.clear();
            removed_blks++;
        }
    }
    refresh_ir_cfg(m, g);
    if (g.irreducible_edges != 0)
        return fail("introduced irreducible CFG");

    if (!multi_sub_blk_si.empty() && !lift_asymmetric_dominance())
        return false;

    std::string verr;
    if (!verify_ir(m, g, verr)) {
        if (dbg)
            dbg.printf("[reroll]   reject verify_ir: %s\n", verr.c_str());
        return false;
    }
    if (st) {
        st->reroll_loops++;
        st->reroll_blocks_removed += removed_blks;
    }
    return true;
}

// Two-pass dominance lift for values whose defining block loses dominance across an asymmetric multi-exit
// SubRegion edge from another copy: Pass 0 (top-down, non-strict) lifts upper SubRegion defs across their
// dominated subtree; Pass 1 (bottom-up, strict) lifts inner merges before outer loop headers and rejects any
// remaining unliftable dominance violation.
bool RerollRewriter::lift_asymmetric_dominance() {
    std::vector<uint32_t> lift_order;
    for (uint32_t si = 0; si < M; si++)
        if (!sub_to_node_preds[si].empty() && !m.blocks[entry_blk[si]].dead)
            lift_order.push_back(si);

    for (int lift_pass = 0; lift_pass < 2; lift_pass++) {
        const bool strict = (lift_pass == 1);
        std::sort(lift_order.begin(), lift_order.end(), [&](uint32_t a, uint32_t b) {
            return strict ? (g.blocks[entry_blk[a]].rpo > g.blocks[entry_blk[b]].rpo)
                          : (g.blocks[entry_blk[a]].rpo < g.blocks[entry_blk[b]].rpo);
        });
        for (uint32_t si : lift_order) {
            const BlockId eb = entry_blk[si];
            std::unordered_map<BlockId, uint32_t> sub_pred_iter;
            for (const auto& sep : sub_to_node_preds[si])
                sub_pred_iter[sep.clone_b] = sep.j;
            const std::vector<BlockId> eb_preds = m.blocks[eb].preds;
            std::unordered_map<ValueId, ValueId> lifted;

            // Takes `v` by value and returns the (possibly lifted) ValueId in `out_v`.
            auto maybe_lift = [&](ValueId v, BlockId use_dom_b, ValueId& out_v) -> bool {
                out_v = v;
                if (!v || v >= m.insts.size() || is_module_const(m, v))
                    return true;
                if (auto it = lifted.find(v); it != lifted.end()) {
                    out_v = it->second;
                    return true;
                }
                const BlockId db = m.insts[v].block;
                if (g.dominates(db, use_dom_b) || g.dominates(eb, db))
                    return true;
                const uint32_t def_j = sub_clone_iter.count(db) ? sub_clone_iter[db] : kNo;
                bool any_dom = false;
                for (BlockId p : eb_preds) {
                    if (g.dominates(db, p))
                        any_dom = true;
                    else if (g.dominates(eb, p))
                        continue;
                    else if (auto spit = sub_pred_iter.find(p);
                             spit != sub_pred_iter.end() && (def_j == kNo || spit->second != def_j))
                        continue;
                    else
                        return !strict;
                }
                if (!any_dom)
                    return !strict;
                const Ty ty = m.insts[v].ty;
                const Scope sc = m.insts[v].scope;
                IrInst np;
                np.op = Op::Phi;
                np.ty = ty;
                np.scope = sc;
                std::vector<size_t> self_slots;
                for (BlockId p : eb_preds) {
                    if (g.dominates(db, p)) {
                        np.extra.push_back(v);
                    } else if (g.dominates(eb, p)) {
                        self_slots.push_back(np.extra.size());
                        np.extra.push_back(0);
                    } else {
                        np.extra.push_back(make_undef(m, ty));
                    }
                    np.extra.push_back(p);
                }
                const ValueId lv = m.add(eb, std::move(np));
                for (size_t slot : self_slots)
                    m.insts[lv].extra[slot] = lv;
                lifted[v] = lv;
                out_v = lv;
                return true;
            };

            for (BlockId ub : m.rpo) {
                if (m.blocks[ub].dead)
                    continue;
                if (ub != eb) {
                    const std::vector<ValueId> ub_phis = m.blocks[ub].phis;
                    for (ValueId id : ub_phis) {
                        if (m.insts[id].flags & IF_Dead)
                            continue;
                        const size_t n_ex = m.insts[id].extra.size();
                        for (size_t k = 0; k + 1 < n_ex; k += 2) {
                            const BlockId pb = BlockId(m.insts[id].extra[k + 1]);
                            if (g.dominates(eb, pb)) {
                                ValueId nv = 0;
                                if (!maybe_lift(m.insts[id].extra[k], pb, nv))
                                    return fail("asymmetric multi-sub dominance lift failed (phi)");
                                m.insts[id].extra[k] = nv;
                            }
                        }
                    }
                }
                if (!g.dominates(eb, ub))
                    continue;
                const std::vector<ValueId> ub_body = m.blocks[ub].body;
                for (ValueId id : ub_body) {
                    if (m.insts[id].flags & IF_Dead)
                        continue;
                    for (int s = 0; s < 4; s++) {
                        ValueId nv = 0;
                        if (!maybe_lift(m.insts[id].args[s], ub, nv))
                            return fail("asymmetric multi-sub dominance lift failed");
                        m.insts[id].args[s] = nv;
                    }
                    const size_t n_ex = m.insts[id].extra.size();
                    for (size_t s = 0; s < n_ex; s++) {
                        ValueId nv = 0;
                        if (!maybe_lift(m.insts[id].extra[s], ub, nv))
                            return fail("asymmetric multi-sub dominance lift failed");
                        m.insts[id].extra[s] = nv;
                    }
                }
                const ValueId tid = m.blocks[ub].term;
                if (tid) {
                    for (int s = 0; s < 4; s++) {
                        ValueId nv = 0;
                        if (!maybe_lift(m.insts[tid].args[s], ub, nv))
                            return fail("asymmetric multi-sub dominance lift failed");
                        m.insts[tid].args[s] = nv;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace xlat::ir::reroll_detail
