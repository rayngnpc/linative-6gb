// RerollRewriter Steps 5..7: SuperNode emission, internal Phi population, and r_exit/glue rewriting.
#include "pass_reroll_rewrite_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::reroll_detail {

bool RerollRewriter::emit_shared_inst(BlockId dst_blk, const std::vector<uint32_t>& bis,
                                      const std::vector<uint32_t>& members, const std::vector<uint32_t>& ks) {
    const uint32_t j0 = members[0];
    const ValueId i0 = ch.insts[j0].body[bis[j0]][ks[0]];
    const IrInst x0 = m.insts[i0]; // copy by value before any m.add
    IrInst ni = x0;
    ni.block = dst_blk;
    ni.flags &= ~IF_Dead;

    std::vector<uint8_t> swapped(members.size(), 0);
    if (is_commutative_binop(x0) && x0.args[0] && x0.args[1]) {
        const ValueId r0a = resolve_in_r(j0, x0.args[0]);
        const ValueId r0b = resolve_in_r(j0, x0.args[1]);
        for (size_t mi = 1; mi < members.size(); mi++) {
            const uint32_t jm = members[mi];
            const ValueId mid = ch.insts[jm].body[bis[jm]][ks[mi]];
            const ValueId ma_o = m.insts[mid].args[0];
            const ValueId mb_o = m.insts[mid].args[1];
            const ValueId rma = resolve_in_r(jm, ma_o);
            const ValueId rmb = resolve_in_r(jm, mb_o);
            if (int(r0a == rmb) + int(r0b == rma) > int(r0a == rma) + int(r0b == rmb))
                swapped[mi] = 1;
        }
    }

    auto resolve_slot = [&](int slot, bool is_extra) -> ValueId {
        sel_items_buf.clear();
        std::vector<std::pair<uint32_t, ValueId>> orig_ops;
        orig_ops.reserve(members.size());
        ValueId common_ustate_hdr = 0;
        bool ustate_conflict = false;
        for (size_t mi = 0; mi < members.size(); mi++) {
            const uint32_t jm = members[mi];
            const ValueId mid = ch.insts[jm].body[bis[jm]][ks[mi]];
            ValueId ov = 0;
            if (is_extra)
                ov = m.insts[mid].extra[slot];
            else {
                int s = slot;
                if (swapped[mi] && (s == 0 || s == 1))
                    s = 1 - s;
                ov = m.insts[mid].args[s];
            }
            if (!ov)
                return 0;
            orig_ops.push_back({jm, ov});
            if (auto hit = hj_phi_to_ustate.find(ov); hit != hj_phi_to_ustate.end()) {
                const ValueId hp = unified_states[hit->second].hdr_phi;
                if (!common_ustate_hdr)
                    common_ustate_hdr = hp;
                else if (common_ustate_hdr != hp)
                    ustate_conflict = true;
            }
        }
        if (common_ustate_hdr && !ustate_conflict) {
            const UnifiedState& us = unified_states[hdr_phi_to_ustate.at(common_ustate_hdr)];
            bool all_match_us = true;
            for (const auto& [jm, ov] : orig_ops) {
                if ((jm > 0 && us.hj_phi[jm] == ov) || us.init_val[jm] == ov)
                    continue;
                all_match_us = false;
                break;
            }
            if (all_match_us)
                return common_ustate_hdr;
        }
        for (const auto& [jm, ov] : orig_ops) {
            const ValueId rv = resolve_in_r(jm, ov);
            if (!rv)
                return kNo;
            sel_items_buf.push_back({jm, rv});
        }
        return emit_select_items(dst_blk, sel_items_buf);
    };

    for (int s = 0; s < 4; s++) {
        if (x0.args[s]) {
            const ValueId rv = resolve_slot(s, false);
            if (rv == kNo)
                return false;
            ni.args[s] = rv;
        }
    }
    for (size_t s = 0; s < x0.extra.size(); s++) {
        const ValueId rv = resolve_slot(int(s), true);
        if (rv == kNo)
            return false;
        ni.extra[s] = rv;
    }
    const ValueId nid = m.add(dst_blk, std::move(ni));
    if (auto mo = m.mem_origins.find(i0); mo != m.mem_origins.end())
        m.mem_origins[nid] = mo->second;
    for (size_t mi = 0; mi < members.size(); mi++)
        val_map[members[mi]][ch.insts[members[mi]].body[bis[members[mi]]][ks[mi]]] = nid;
    return true;
}

// Step 5: Emit all M SuperNodes in RPO order.
bool RerollRewriter::emit_supernodes() {
    std::vector<uint32_t> all_members(K);
    for (uint32_t j = 0; j < K; j++)
        all_members[j] = j;

    for (uint32_t si = 0; si < M; si++) {
        if (!ch.skel[si].is_sub) {
            if (!emit_single_node(si, all_members))
                return false;
        } else {
            if (!emit_subregion_node(si))
                return false;
        }
    }
    return true;
}

bool RerollRewriter::emit_single_node(uint32_t si, const std::vector<uint32_t>& all_members) {
    const AlignedNode& an = ch.skel[si];
    const std::vector<uint32_t> bis = bis_of(si);

    if (ch.shared[si]) {
        const uint32_t sz = uint32_t(ch.insts[0].body[bis[0]].size());
        std::vector<uint32_t> ks(K);
        for (uint32_t k = 0; k < sz; k++) {
            std::fill(ks.begin(), ks.end(), k);
            if (!emit_shared_inst(entry_blk[si], bis, all_members, ks))
                return fail("emit shared single inst failed");
        }
    } else {
        BlockId cur_blk = entry_blk[si];
        std::vector<uint32_t> ks(K);
        for (const BlockSeg& seg : blk_segs[si]) {
            if (seg.is_shared) {
                const uint32_t len = seg.end[0] - seg.start[0];
                for (uint32_t off = 0; off < len; off++) {
                    for (uint32_t j = 0; j < K; j++)
                        ks[j] = seg.start[j] + off;
                    if (!emit_shared_inst(cur_blk, bis, all_members, ks))
                        return fail("emit shared seg inst failed");
                }
                continue;
            }

            // Group copies with identical instruction shapes in this variant segment.
            std::vector<std::vector<uint32_t>> seg_grps;
            for (uint32_t j = 0; j < K; j++) {
                const uint32_t len_j = seg.end[j] - seg.start[j];
                bool placed = false;
                for (auto& gv : seg_grps) {
                    const uint32_t j0 = gv[0];
                    if (len_j != seg.end[j0] - seg.start[j0])
                        continue;
                    if (len_j == 0) {
                        gv.push_back(j);
                        placed = true;
                        break;
                    }
                    bool eq = true;
                    for (uint32_t off = 0; off < len_j && eq; off++) {
                        if (!inst_segment_compat(m, ch.insts[j0], ch.insts[j], bis[j0], bis[j], seg.start[j0] + off,
                                                 seg.start[j] + off, seg.start[j0], seg.start[j],
                                                 /*allow_commute=*/false))
                            eq = false;
                    }
                    if (eq) {
                        gv.push_back(j);
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                    seg_grps.push_back({j});
            }

            const size_t V = seg_grps.size();
            if (V == 1) {
                const uint32_t len = seg.end[0] - seg.start[0];
                for (uint32_t off = 0; off < len; off++) {
                    for (uint32_t j = 0; j < K; j++)
                        ks[j] = seg.start[j] + off;
                    if (!emit_shared_inst(cur_blk, bis, all_members, ks))
                        return fail("emit unified seg inst failed");
                }
                continue;
            }

            // Speculate tiny pure-ALU variant segments inline to avoid control-flow splits.
            bool can_speculate = true;
            uint32_t total_spec_insts = 0;
            for (size_t v = 0; v < V && can_speculate; v++) {
                const uint32_t j0 = seg_grps[v][0];
                const uint32_t len_v = seg.end[j0] - seg.start[j0];
                if (len_v > 8u) {
                    can_speculate = false;
                    break;
                }
                total_spec_insts += len_v;
                for (uint32_t off = 0; off < len_v; off++) {
                    if (!is_pure_speculatable(m.insts[ch.insts[j0].body[bis[j0]][seg.start[j0] + off]])) {
                        can_speculate = false;
                        break;
                    }
                }
            }
            if (can_speculate && total_spec_insts <= 18u) {
                for (size_t v = 0; v < V; v++) {
                    const auto& gvec = seg_grps[v];
                    const uint32_t len_v = seg.end[gvec[0]] - seg.start[gvec[0]];
                    std::vector<uint32_t> gks(gvec.size());
                    for (uint32_t off = 0; off < len_v; off++) {
                        for (size_t mi = 0; mi < gvec.size(); mi++)
                            gks[mi] = seg.start[gvec[mi]] + off;
                        if (!emit_shared_inst(cur_blk, bis, gvec, gks))
                            return fail("emit speculated seg inst failed");
                    }
                }
                continue;
            }

            // Side-effecting or larger variant segment: dispatch on iter to per-group arms.
            std::vector<BlockId> seg_arms(V);
            for (size_t v = 0; v < V; v++)
                seg_arms[v] = new_block();
            const BlockId seg_exit = new_block();

            BlockId cur_disp = cur_blk;
            for (size_t v = 0; v + 1 < V; v++) {
                ValueId cond = v_iter_eq[seg_grps[v][0]];
                for (size_t m_i = 1; m_i < seg_grps[v].size(); m_i++) {
                    IrInst lor;
                    lor.op = Op::LOr;
                    lor.ty = Ty::B1;
                    lor.args[0] = cond;
                    lor.args[1] = v_iter_eq[seg_grps[v][m_i]];
                    lor.scope = iter_scope;
                    cond = m.add(cur_disp, std::move(lor));
                }
                const BlockId next_disp = (v + 2 == V) ? seg_arms[V - 1] : new_block();
                IrInst cbr;
                cbr.op = Op::CondBranch;
                cbr.ty = Ty::Void;
                cbr.sub = BH_Scalar;
                cbr.args[0] = cond;
                cbr.imm = pack_cbr(seg_arms[v], next_disp);
                m.add(cur_disp, std::move(cbr));
                m.blocks[cur_disp].succs = {seg_arms[v], next_disp};
                cur_disp = next_disp;
            }

            for (size_t v = 0; v < V; v++) {
                const auto& gvec = seg_grps[v];
                const uint32_t len_v = seg.end[gvec[0]] - seg.start[gvec[0]];
                std::vector<uint32_t> gks(gvec.size());
                std::vector<std::pair<uint32_t, ValueId>> deferred_joins;
                for (uint32_t off = 0; off < len_v; off++) {
                    for (size_t mi = 0; mi < gvec.size(); mi++)
                        gks[mi] = seg.start[gvec[mi]] + off;
                    if (!emit_shared_inst(seg_arms[v], bis, gvec, gks))
                        return fail("emit variant seg inst failed");
                    const ValueId emitted_id = val_map[gvec[0]][ch.insts[gvec[0]].body[bis[gvec[0]]][gks[0]]];
                    const Ty ty = m.insts[emitted_id].ty;
                    if (ty != Ty::Void && ty != Ty::Tuple) {
                        bool need_join = false;
                        for (size_t mi = 0; mi < gvec.size(); mi++) {
                            const uint32_t j = gvec[mi];
                            const ValueId orig_id = ch.insts[j].body[bis[j]][gks[mi]];
                            if (needed_cross_blk.count(orig_id)) {
                                need_join = true;
                                break;
                            }
                            const auto& jb = ch.insts[j].body[bis[j]];
                            for (size_t u = seg.end[j]; u < jb.size() && !need_join; u++) {
                                const IrInst& uins = m.insts[jb[u]];
                                for (ValueId a : uins.args)
                                    if (a == orig_id)
                                        need_join = true;
                                for (ValueId a : uins.extra)
                                    if (a == orig_id)
                                        need_join = true;
                            }
                            if (!need_join && m.blocks[an.blk[j]].term) {
                                for (ValueId a : m.insts[m.blocks[an.blk[j]].term].args)
                                    if (a == orig_id)
                                        need_join = true;
                            }
                        }
                        if (need_join) {
                            IrInst phi;
                            phi.op = Op::Phi;
                            phi.ty = ty;
                            phi.scope = Scope::Thread;
                            for (size_t ov = 0; ov < V; ov++) {
                                phi.extra.push_back(ov == v ? emitted_id : make_undef(m, ty));
                                phi.extra.push_back(seg_arms[ov]);
                            }
                            const ValueId jp = m.add(seg_exit, std::move(phi));
                            deferred_joins.push_back({off, jp});
                        }
                    }
                }
                for (const auto& [off, jp] : deferred_joins)
                    for (uint32_t j : gvec)
                        val_map[j][ch.insts[j].body[bis[j]][seg.start[j] + off]] = jp;

                IrInst br;
                br.op = Op::Branch;
                br.ty = Ty::Void;
                br.imm = seg_exit;
                m.add(seg_arms[v], std::move(br));
                m.blocks[seg_arms[v]].succs = {seg_exit};
            }
            cur_blk = seg_exit;
        }
        exit_blk[si] = cur_blk;
    }

    // Copy terminator by value before any resolve_in_r / m.add calls.
    const IrInst t0 = m.insts[m.blocks[an.blk[0]].term];
    IrInst nt = t0;
    nt.block = exit_blk[si];
    nt.flags &= ~IF_Dead;
    if (t0.op == Op::Branch) {
        const BlockId s0 = BlockId(t0.imm);
        const BlockId dst = (s0 == ch.insts[0].X) ? r_exit : entry_blk[blk_to_si[0].at(s0)];
        nt.imm = dst;
        m.add(exit_blk[si], std::move(nt));
        m.blocks[exit_blk[si]].succs = {dst};
    } else if (t0.op == Op::CondBranch) {
        bool same_sub = true;
        sel_items_buf.clear();
        for (uint32_t j = 0; j < K; j++) {
            const ValueId tid_j = m.blocks[an.blk[j]].term;
            const uint8_t tj_sub = m.insts[tid_j].sub;
            const ValueId c_orig = m.insts[tid_j].args[0];
            if (tj_sub != t0.sub || an.inv_cbr[j])
                same_sub = false;
            ValueId c_res = resolve_in_r(j, c_orig);
            if (!c_res)
                return fail("single cbr cond resolve failed");
            if (an.inv_cbr[j]) {
                const Scope csc = m.insts[c_res].scope;
                IrInst lnot;
                lnot.op = Op::LNot;
                lnot.ty = Ty::B1;
                lnot.args[0] = c_res;
                lnot.scope = csc;
                c_res = m.add(exit_blk[si], std::move(lnot));
            }
            sel_items_buf.push_back({j, c_res});
        }
        if (!same_sub)
            nt.sub = BH_Scalar;
        nt.args[0] = emit_select_items(exit_blk[si], sel_items_buf);
        const BlockId t0s = cbranch_taken(t0.imm), f0s = cbranch_fall(t0.imm);
        const BlockId td = (t0s == ch.insts[0].X) ? r_exit : entry_blk[blk_to_si[0].at(t0s)];
        const BlockId fd = (f0s == ch.insts[0].X) ? r_exit : entry_blk[blk_to_si[0].at(f0s)];
        nt.imm = pack_cbr(td, fd);
        m.add(exit_blk[si], std::move(nt));
        m.blocks[exit_blk[si]].succs = (td == fd) ? std::vector<BlockId>{td} : std::vector<BlockId>{td, fd};
    } else {
        return fail("unsupported single terminator");
    }
    return true;
}

bool RerollRewriter::emit_subregion_node(uint32_t si) {
    const AlignedNode& an = ch.skel[si];
    const BlockId sub_exit = an.single_exit ? new_block() : kNo;
    if (an.single_exit)
        exit_blk[si] = sub_exit;

    std::vector<BlockId> arm_entry(K);
    std::vector<std::unordered_map<BlockId, BlockId>> clone_maps(K);
    for (uint32_t j = 0; j < K; j++) {
        if (an.sub[j].empty()) {
            arm_entry[j] = new_block();
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = sub_exit;
            m.add(arm_entry[j], std::move(br));
            m.blocks[arm_entry[j]].succs = {sub_exit};
            single_exit_sub_preds[si].push_back({arm_entry[j], kNo, j});
        } else {
            for (BlockId b : an.sub[j]) {
                const BlockId cb = new_block();
                clone_maps[j][b] = cb;
                sub_clone_iter[cb] = j;
            }
            arm_entry[j] = clone_maps[j].at(an.sub[j][0]);
        }
    }

    BlockId cur_disp = entry_blk[si];
    for (uint32_t j = 0; j + 1 < K; j++) {
        const BlockId next_disp = (j + 2 == K) ? arm_entry[K - 1] : new_block();
        IrInst cbr;
        cbr.op = Op::CondBranch;
        cbr.ty = Ty::Void;
        cbr.sub = BH_Scalar;
        cbr.args[0] = v_iter_eq[j];
        cbr.imm = pack_cbr(arm_entry[j], next_disp);
        m.add(cur_disp, std::move(cbr));
        m.blocks[cur_disp].succs = {arm_entry[j], next_disp};
        cur_disp = next_disp;
    }

    for (uint32_t j = 0; j < K; j++) {
        if (an.sub[j].empty())
            continue;
        const auto& cmap = clone_maps[j];
        const BlockId sub_h = an.sub[j][0];

        // 1. Placeholders for internal Phis (sub_h's Phis live in entry_blk[si]).
        for (BlockId b : an.sub[j]) {
            if (b == sub_h)
                continue;
            const BlockId cb = cmap.at(b);
            const std::vector<ValueId> b_phis = m.blocks[b].phis;
            for (ValueId pid : b_phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                const Ty ty = m.insts[pid].ty;
                const uint32_t fl = m.insts[pid].flags & ~IF_Dead;
                IrInst np;
                np.op = Op::Phi;
                np.ty = ty;
                np.flags = fl;
                np.scope = Scope::Thread;
                val_map[j][pid] = m.add(cb, std::move(np));
            }
        }

        // 2. Clone body instructions and terminators in RPO order.
        for (BlockId b : an.sub[j]) {
            const BlockId cb = cmap.at(b);
            const std::vector<ValueId> b_body = m.blocks[b].body;
            for (ValueId id : b_body) {
                if (m.insts[id].flags & IF_Dead)
                    continue;
                IrInst ni = m.insts[id]; // copy by value before resolve_in_r / m.add
                ni.block = cb;
                ni.flags &= ~IF_Dead;
                for (int s = 0; s < 4; s++) {
                    if (ni.args[s]) {
                        const ValueId rv = resolve_in_r(j, ni.args[s]);
                        if (!rv)
                            return fail("subregion arg resolve failed");
                        ni.args[s] = rv;
                    }
                }
                for (size_t s = 0; s < ni.extra.size(); s++) {
                    const ValueId rv = resolve_in_r(j, ni.extra[s]);
                    if (!rv)
                        return fail("subregion extra resolve failed");
                    ni.extra[s] = rv;
                }
                const ValueId nid = m.add(cb, std::move(ni));
                if (auto mo = m.mem_origins.find(id); mo != m.mem_origins.end())
                    m.mem_origins[nid] = mo->second;
                val_map[j][id] = nid;
            }

            const IrInst tm = m.insts[m.blocks[b].term]; // copy by value before resolve_in_r / m.add
            IrInst nt = tm;
            nt.block = cb;
            nt.flags &= ~IF_Dead;
            if (nt.op == Op::CondBranch) {
                const ValueId cv = resolve_in_r(j, nt.args[0]);
                if (!cv)
                    return fail("subregion term cond resolve failed");
                nt.args[0] = cv;
            }
            auto map_sub_succ = [&](BlockId s) -> BlockId {
                if (auto it = cmap.find(s); it != cmap.end())
                    return it->second;
                if (an.single_exit) {
                    single_exit_sub_preds[si].push_back({cb, b, j});
                    return sub_exit;
                }
                if (s == ch.insts[j].X) {
                    sub_to_rexit_preds.push_back({cb, b, j});
                    return r_exit;
                }
                const uint32_t tsi = blk_to_si[j].at(s);
                sub_to_node_preds[tsi].push_back({cb, b, j});
                return entry_blk[tsi];
            };
            if (nt.op == Op::Branch) {
                const BlockId dst = map_sub_succ(BlockId(tm.imm));
                nt.imm = dst;
                m.add(cb, std::move(nt));
                m.blocks[cb].succs = {dst};
            } else if (nt.op == Op::CondBranch) {
                const BlockId orig_t = cbranch_taken(tm.imm), orig_f = cbranch_fall(tm.imm);
                const BlockId td = map_sub_succ(orig_t);
                const BlockId fd = map_sub_succ(orig_f);
                if (td == fd && !cmap.count(orig_t)) {
                    if (an.single_exit && !single_exit_sub_preds[si].empty())
                        single_exit_sub_preds[si].pop_back();
                }
                nt.imm = pack_cbr(td, fd);
                m.add(cb, std::move(nt));
                m.blocks[cb].succs = (td == fd) ? std::vector<BlockId>{td} : std::vector<BlockId>{td, fd};
            } else {
                return fail("unsupported subregion terminator");
            }
        }

        // 3. Populate internal Phis of cloned blocks.
        for (BlockId b : an.sub[j]) {
            if (b == sub_h)
                continue;
            const std::vector<ValueId> b_phis = m.blocks[b].phis;
            for (ValueId pid : b_phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                const std::vector<ValueId> orig_extra = m.insts[pid].extra;
                std::vector<ValueId> ne;
                ne.reserve(orig_extra.size());
                for (size_t k = 0; k + 1 < orig_extra.size(); k += 2) {
                    const ValueId rv = resolve_in_r(j, orig_extra[k]);
                    const BlockId pr = BlockId(orig_extra[k + 1]);
                    if (!rv || !cmap.count(pr))
                        return fail("subregion internal phi resolve failed");
                    ne.push_back(rv);
                    ne.push_back(cmap.at(pr));
                }
                m.insts[val_map[j].at(pid)].extra = std::move(ne);
            }
        }
    }

    // For single-exit SubRegions, join cross-block defs at sub_exit and branch to the successor node.
    if (an.single_exit) {
        const auto& eps = single_exit_sub_preds[si];
        for (uint32_t j = 0; j < K; j++) {
            const BlockId sx = an.sub_exit_blk[j];
            for (BlockId b : an.sub[j]) {
                if (!g.dominates(b, sx))
                    continue;
                auto join_val = [&](ValueId orig_id) {
                    if (!needed_cross_blk.count(orig_id))
                        return;
                    const Ty ty = m.insts[orig_id].ty;
                    if (ty == Ty::Void || ty == Ty::Tuple)
                        return;
                    auto vit = val_map[j].find(orig_id);
                    if (vit == val_map[j].end())
                        return;
                    const ValueId mv = vit->second;
                    IrInst phi;
                    phi.op = Op::Phi;
                    phi.ty = ty;
                    phi.scope = Scope::Thread;
                    for (const auto& ep : eps) {
                        phi.extra.push_back(ep.j == j ? mv : make_undef(m, ty));
                        phi.extra.push_back(ep.clone_b);
                    }
                    sub_pre_join_val[j][orig_id] = mv;
                    val_map[j][orig_id] = m.add(sub_exit, std::move(phi));
                };
                if (b != an.sub[j][0]) {
                    const std::vector<ValueId> b_phis = m.blocks[b].phis;
                    for (ValueId pid : b_phis)
                        if (!(m.insts[pid].flags & IF_Dead))
                            join_val(pid);
                }
                const std::vector<ValueId> b_body = m.blocks[b].body;
                for (ValueId id : b_body)
                    if (!(m.insts[id].flags & IF_Dead))
                        join_val(id);
            }
        }
        const BlockId dst = (an.single_exit_si == kNo) ? r_exit : entry_blk[an.single_exit_si];
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = dst;
        m.add(sub_exit, std::move(br));
        m.blocks[sub_exit].succs = {dst};
    }
    return true;
}

// Resolve copy j's incoming value for original Phi `opid` across node `p_si`.
ValueId RerollRewriter::resolve_phi_from_node(uint32_t p_si, uint32_t j, ValueId opid) {
    const Ty ty = m.insts[opid].ty;
    const std::vector<ValueId> orig_extra = m.insts[opid].extra;
    const AlignedNode& pan = ch.skel[p_si];
    if (!pan.is_sub) {
        const BlockId orig_pr = pan.blk[j];
        for (size_t k = 0; k + 1 < orig_extra.size(); k += 2)
            if (BlockId(orig_extra[k + 1]) == orig_pr)
                return resolve_in_r(j, orig_extra[k]);
        return 0;
    }
    if (pan.sub[j].empty())
        return make_undef(m, ty);
    const auto& eps = single_exit_sub_preds[p_si];
    IrInst np;
    np.op = Op::Phi;
    np.ty = ty;
    np.scope = Scope::Thread;
    for (const auto& ep : eps) {
        ValueId ev = 0;
        if (ep.j == j && ep.orig_b != kNo) {
            ValueId ov = 0;
            for (size_t k = 0; k + 1 < orig_extra.size(); k += 2) {
                if (BlockId(orig_extra[k + 1]) == ep.orig_b) {
                    ov = orig_extra[k];
                    break;
                }
            }
            if (!ov)
                return 0;
            if (auto pit = sub_pre_join_val[j].find(ov); pit != sub_pre_join_val[j].end())
                ev = pit->second;
            else
                ev = resolve_in_r(j, ov);
            if (!ev)
                return 0;
        } else {
            ev = make_undef(m, ty);
        }
        np.extra.push_back(ev);
        np.extra.push_back(ep.clone_b);
    }
    return m.add(exit_blk[p_si], std::move(np));
}

// Step 6: Compute SuperNode predecessor lists and populate every internal PhiGroup.
bool RerollRewriter::fill_internal_phis() {
    for (uint32_t p_si = 0; p_si < M; p_si++) {
        const AlignedNode& pan = ch.skel[p_si];
        auto add_edge = [&](uint32_t t_si) {
            if (t_si == kNo) {
                if (std::find(rexit_pred_sis.begin(), rexit_pred_sis.end(), p_si) == rexit_pred_sis.end())
                    rexit_pred_sis.push_back(p_si);
            } else {
                auto& v = si_in_preds[t_si];
                if (std::find(v.begin(), v.end(), p_si) == v.end())
                    v.push_back(p_si);
            }
        };
        if (!pan.is_sub) {
            const IrInst& tm = m.insts[m.blocks[pan.blk[0]].term];
            auto add_b = [&](BlockId s) { add_edge((s == ch.insts[0].X) ? kNo : blk_to_si[0].at(s)); };
            if (tm.op == Op::Branch)
                add_b(BlockId(tm.imm));
            else if (tm.op == Op::CondBranch) {
                add_b(cbranch_taken(tm.imm));
                add_b(cbranch_fall(tm.imm));
            }
        } else if (pan.single_exit) {
            add_edge(pan.single_exit_si);
        }
    }

    for (PhiGroup& pg : phi_groups) {
        if (!pg.merged_phi)
            continue;
        std::vector<ValueId> extra;
        for (uint32_t p_si : si_in_preds[pg.bi]) {
            sel_items_buf.clear();
            for (uint32_t j = 0; j < K; j++) {
                const ValueId opid = pg.orig[j];
                if (!opid)
                    continue;
                const ValueId rv = resolve_phi_from_node(p_si, j, opid);
                if (!rv)
                    return fail("phi_group resolve_phi_from_node failed");
                sel_items_buf.push_back({j, rv});
            }
            const ValueId edge_val =
                sel_items_buf.empty() ? make_undef(m, pg.ty) : emit_select_items(exit_blk[p_si], sel_items_buf);
            extra.push_back(edge_val);
            extra.push_back(exit_blk[p_si]);
        }
        for (const auto& sep : sub_to_node_preds[pg.bi]) {
            const ValueId opid = pg.orig[sep.j];
            ValueId ev = 0;
            if (opid) {
                ValueId ov = 0;
                const std::vector<ValueId>& ex = m.insts[opid].extra;
                for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                    if (BlockId(ex[k + 1]) == sep.orig_b) {
                        ov = ex[k];
                        break;
                    }
                }
                if (!ov)
                    return fail("phi_group missing multi-sub pred");
                ev = resolve_in_r(sep.j, ov);
                if (!ev)
                    return fail("phi_group multi-sub resolve failed");
            } else {
                ev = make_undef(m, pg.ty);
            }
            extra.push_back(ev);
            extra.push_back(sep.clone_b);
        }
        m.insts[pg.merged_phi].extra = std::move(extra);
    }
    return true;
}

// Materialize a Phi at r_exit for an original Phi `opid` at X_j.
ValueId RerollRewriter::emit_rexit_phi_for(uint32_t j, ValueId opid) {
    const Ty ty = m.insts[opid].ty;
    const std::vector<ValueId> orig_extra = m.insts[opid].extra;
    IrInst np;
    np.op = Op::Phi;
    np.ty = ty;
    np.scope = Scope::Thread;
    for (uint32_t p_si : rexit_pred_sis) {
        const ValueId rv = resolve_phi_from_node(p_si, j, opid);
        if (!rv)
            return 0;
        np.extra.push_back(rv);
        np.extra.push_back(exit_blk[p_si]);
    }
    for (const auto& sep : sub_to_rexit_preds) {
        ValueId ev = 0;
        if (sep.j == j) {
            ValueId ov = 0;
            for (size_t k = 0; k + 1 < orig_extra.size(); k += 2)
                if (BlockId(orig_extra[k + 1]) == sep.orig_b) {
                    ov = orig_extra[k];
                    break;
                }
            if (!ov)
                return 0;
            if (auto pit = sub_pre_join_val[j].find(ov); pit != sub_pre_join_val[j].end())
                ev = pit->second;
            else
                ev = resolve_in_r(j, ov);
            if (!ev)
                return 0;
        } else {
            ev = make_undef(m, ty);
        }
        np.extra.push_back(ev);
        np.extra.push_back(sep.clone_b);
    }
    if (!np.extra.empty()) {
        ValueId v0 = 0;
        bool all_eq = true;
        for (size_t k = 0; k + 1 < np.extra.size(); k += 2) {
            const ValueId av = np.extra[k];
            if (av < m.insts.size() && m.insts[av].op == Op::Undef)
                continue;
            if (!v0)
                v0 = av;
            else if (av != v0) {
                all_eq = false;
                break;
            }
        }
        if (all_eq && v0) {
            const BlockId vb = m.insts[v0].block;
            bool dom_prehdr = false;
            if (is_module_const(m, v0) || vb == loop_hdr || vb == pre_hdr) {
                dom_prehdr = true;
            } else if (vb < orig_nb && owner_kind[vb] == 0) {
                dom_prehdr = true;
                for (const auto& pe : pre_hdr_entries)
                    if (!g.dominates(vb, pe.orig_p)) {
                        dom_prehdr = false;
                        break;
                    }
            }
            if (dom_prehdr)
                return v0;
        }
    }
    return m.add(r_exit, std::move(np));
}

// Rewrite one operand inside glue G_j. Takes `v` by value and returns the replacement into `out_v`.
bool RerollRewriter::rewrite_glue_val_for(uint32_t j, ValueId v, ValueId& out_v) {
    out_v = v;
    if (!v || v >= m.insts.size() || is_module_const(m, v))
        return true;
    if (auto it = xj_phi_at_rexit.find(v); it != xj_phi_at_rexit.end()) {
        out_v = it->second;
        return true;
    }
    const BlockId db = m.insts[v].block;
    if (db >= orig_nb)
        return true;
    if (owner_kind[db] == 0) {
        if (auto vit = val_map[j].find(v); vit != val_map[j].end())
            out_v = vit->second;
        else
            out_v = lift_outside_val(v);
        return true;
    }
    if (owner_kind[db] == 2 && owner_idx[db] == j)
        return true;
    if (owner_kind[db] == 1 && owner_idx[db] == j) {
        if (!g.dominates(db, ch.insts[j].X))
            return false;
        const ValueId mv = resolve_in_r(j, v);
        if (!mv)
            return false;
        out_v = mv;
        return true;
    }
    if (auto it = carry_idx.find(v); it != carry_idx.end()) {
        out_v = carry_after_r[it->second];
        return true;
    }
    return false;
}

// Step 7: Emit r_exit Phis/selects and rewrite glue blocks + glue dispatch.
bool RerollRewriter::emit_rexit_and_glue() {
    for (uint32_t j = 0; j + 1 < K; j++) {
        if (ch.glue_blocks[j].empty())
            continue;
        const std::vector<ValueId> xj_phis = m.blocks[ch.insts[j].X].phis;
        for (ValueId pid : xj_phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const ValueId rp = emit_rexit_phi_for(j, pid);
            if (!rp)
                return false;
            xj_phi_at_rexit[pid] = rp;
        }
    }
    {
        const std::vector<ValueId> xk_phis = m.blocks[XK].phis;
        for (ValueId pid : xk_phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const ValueId rp = emit_rexit_phi_for(K - 1, pid);
            if (!rp)
                return false;
            xk_phi_from_rk[pid] = rp;
        }
    }

    ustate_after_r.assign(unified_states.size(), 0);
    for (size_t uid = 0; uid < unified_states.size(); uid++) {
        const UnifiedState& us = unified_states[uid];
        if (!us.hdr_phi)
            continue;
        std::vector<std::pair<uint32_t, ValueId>> updates;
        for (uint32_t mj = 0; mj + 1 < K; mj++) {
            if (!ch.glue_blocks[mj].empty() || !us.hj_phi[mj + 1])
                continue;
            const ValueId rp = emit_rexit_phi_for(mj, us.hj_phi[mj + 1]);
            if (!rp)
                return fail("ustate emit_rexit_phi_for failed");
            if (rp != us.hdr_phi)
                updates.push_back({mj, rp});
        }
        ValueId cur = us.hdr_phi;
        if (!updates.empty()) {
            bool all_empty_same = (updates.size() == K - 1);
            for (size_t i = 1; i < updates.size() && all_empty_same; i++)
                if (updates[i].second != updates[0].second)
                    all_empty_same = false;
            if (all_empty_same) {
                cur = updates[0].second;
            } else {
                for (size_t i = updates.size(); i-- > 0;)
                    cur = make_select(m, r_exit, v_iter_eq[updates[i].first], updates[i].second, cur);
            }
        }
        ustate_after_r[uid] = cur;
    }

    carry_after_r.assign(carry_vals.size(), 0);
    for (size_t c = 0; c < carry_vals.size(); c++) {
        if (carry_from_glue[c]) {
            carry_after_r[c] = carry_hdr_phi[c];
        } else {
            const ValueId orig_v = carry_vals[c];
            const uint32_t mj = carry_iter[c];
            if (!g.dominates(m.insts[orig_v].block, ch.insts[mj].X))
                return fail("carry orig_v does not dominate X_mj");
            const ValueId mv = resolve_in_r(mj, orig_v);
            if (!mv)
                return fail("carry resolve_in_r failed");
            carry_after_r[c] = make_select(m, r_exit, v_iter_eq[mj], mv, carry_hdr_phi[c]);
        }
    }

    glue_entry = loop_latch;
    if (any_glue) {
        for (uint32_t j = 0; j + 1 < K; j++) {
            if (ch.glue_blocks[j].empty())
                continue;
            const BlockId Xj = ch.insts[j].X;
            const BlockId Hnext = ch.insts[j + 1].H;

            for (ValueId pid : m.blocks[Xj].phis)
                m.insts[pid].flags |= IF_Dead;
            m.blocks[Xj].phis.clear();

            for (BlockId gb : ch.glue_blocks[j]) {
                const std::vector<ValueId> gb_phis = m.blocks[gb].phis;
                for (ValueId pid : gb_phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    const size_t n_ex = m.insts[pid].extra.size();
                    for (size_t k = 0; k + 1 < n_ex; k += 2) {
                        ValueId nv = 0;
                        if (!rewrite_glue_val_for(j, m.insts[pid].extra[k], nv))
                            return fail("rewrite glue phi failed");
                        m.insts[pid].extra[k] = nv;
                    }
                }
                const std::vector<ValueId> gb_body = m.blocks[gb].body;
                for (ValueId id : gb_body) {
                    if (m.insts[id].flags & IF_Dead)
                        continue;
                    for (int s = 0; s < 4; s++) {
                        ValueId nv = 0;
                        if (!rewrite_glue_val_for(j, m.insts[id].args[s], nv))
                            return fail("rewrite glue arg failed");
                        m.insts[id].args[s] = nv;
                    }
                    const size_t n_ex = m.insts[id].extra.size();
                    for (size_t s = 0; s < n_ex; s++) {
                        ValueId nv = 0;
                        if (!rewrite_glue_val_for(j, m.insts[id].extra[s], nv))
                            return fail("rewrite glue extra failed");
                        m.insts[id].extra[s] = nv;
                    }
                }
                const ValueId term_id = m.blocks[gb].term;
                if (!term_id)
                    continue;
                for (int s = 0; s < 4; s++) {
                    ValueId nv = 0;
                    if (!rewrite_glue_val_for(j, m.insts[term_id].args[s], nv))
                        return fail("rewrite glue term failed");
                    m.insts[term_id].args[s] = nv;
                }
                bool exits_g = false;
                auto is_break_tgt = [&](BlockId s) -> int {
                    if (s == Hnext || (s < orig_nb && owner_kind[s] == 2 && owner_idx[s] == j))
                        return -1;
                    for (uint32_t ti = 0; ti < exit_targets.size(); ti++)
                        if (exit_targets[ti] == s)
                            return int(ti);
                    return -1;
                };
                const Op top = m.insts[term_id].op;
                const uint64_t timm = m.insts[term_id].imm;
                if (top == Op::Branch) {
                    BlockId dst = BlockId(timm);
                    if (dst == Hnext) {
                        dst = loop_latch;
                        exits_g = true;
                    } else if (int ti = is_break_tgt(dst); ti >= 0) {
                        dst = loop_exit;
                        break_edges.push_back({gb, gb, uint32_t(ti), j});
                    }
                    m.insts[term_id].imm = dst;
                    m.blocks[gb].succs = {dst};
                } else if (top == Op::CondBranch) {
                    BlockId t = cbranch_taken(timm), f = cbranch_fall(timm);
                    const int ti_t = is_break_tgt(t), ti_f = is_break_tgt(f);
                    const bool both_brk = (ti_t >= 0 && ti_f >= 0);
                    auto emit_brk_tramp = [&](int ti) -> BlockId {
                        const BlockId bt = new_block();
                        IrInst br;
                        br.op = Op::Branch;
                        br.ty = Ty::Void;
                        br.imm = loop_exit;
                        m.add(bt, std::move(br));
                        m.blocks[bt].succs = {loop_exit};
                        break_edges.push_back({gb, bt, uint32_t(ti), j});
                        return bt;
                    };
                    if (t == Hnext) {
                        t = loop_latch;
                        exits_g = true;
                    } else if (ti_t >= 0) {
                        if (both_brk)
                            t = emit_brk_tramp(ti_t);
                        else {
                            t = loop_exit;
                            break_edges.push_back({gb, gb, uint32_t(ti_t), j});
                        }
                    }
                    if (f == Hnext) {
                        f = loop_latch;
                        exits_g = true;
                    } else if (ti_f >= 0) {
                        if (both_brk)
                            f = emit_brk_tramp(ti_f);
                        else {
                            f = loop_exit;
                            break_edges.push_back({gb, gb, uint32_t(ti_f), j});
                        }
                    }
                    // Re-index m.insts[term_id] and m.blocks[gb] fresh after any new_block/m.add calls.
                    m.insts[term_id].imm = pack_cbr(t, f);
                    m.blocks[gb].succs = (t == f) ? std::vector<BlockId>{t} : std::vector<BlockId>{t, f};
                }
                if (exits_g)
                    glue_exit_preds[j].push_back(gb);
            }
        }

        if (K == 2) {
            glue_entry = ch.glue_blocks[0].empty() ? loop_latch : ch.insts[0].X;
        } else {
            glue_entry = new_block();
            BlockId cur_d = glue_entry;
            for (uint32_t j = 0; j + 1 < K; j++) {
                BlockId tgt = ch.insts[j].X;
                if (ch.glue_blocks[j].empty()) {
                    tgt = new_block();
                    IrInst br;
                    br.op = Op::Branch;
                    br.ty = Ty::Void;
                    br.imm = loop_latch;
                    m.add(tgt, std::move(br));
                    m.blocks[tgt].succs = {loop_latch};
                    glue_exit_preds[j].push_back(tgt);
                }
                if (j + 2 == K) {
                    IrInst br;
                    br.op = Op::Branch;
                    br.ty = Ty::Void;
                    br.imm = tgt;
                    m.add(cur_d, std::move(br));
                    m.blocks[cur_d].succs = {tgt};
                } else {
                    const BlockId nxt = new_block();
                    IrInst cbr;
                    cbr.op = Op::CondBranch;
                    cbr.ty = Ty::Void;
                    cbr.sub = BH_Scalar;
                    cbr.args[0] = v_iter_eq[j];
                    cbr.imm = pack_cbr(tgt, nxt);
                    m.add(cur_d, std::move(cbr));
                    m.blocks[cur_d].succs = {tgt, nxt};
                    cur_d = nxt;
                }
            }
        }
    }

    IrInst cbr;
    cbr.op = Op::CondBranch;
    cbr.ty = Ty::Void;
    cbr.sub = BH_Scalar;
    cbr.args[0] = v_iter_eq[K - 1];
    cbr.imm = pack_cbr(loop_exit, glue_entry);
    m.add(r_exit, std::move(cbr));
    m.blocks[r_exit].succs = {loop_exit, glue_entry};
    return true;
}

} // namespace xlat::ir::reroll_detail
