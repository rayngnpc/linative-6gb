// ===================================================================================================================
// pass_reroll_rewrite.cpp — Loop re-rolling IR rewrite (decomposed into named stages; strict vector-growth safety).
// ===================================================================================================================
#include "pass_reroll_rewrite_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>

namespace xlat::ir::reroll_detail {

bool RerollRewriter::fail(const char* why) const {
    if (dbg)
        dbg.printf("[reroll]   reject: %s\n", why);
    return false;
}

BlockId RerollRewriter::new_block() {
    const BlockId id = BlockId(m.blocks.size());
    m.blocks.emplace_back();
    m.blocks[id].id = id;
    return id;
}

std::vector<uint32_t> RerollRewriter::bis_of(uint32_t si) const {
    std::vector<uint32_t> bis(K);
    for (uint32_t j = 0; j < K; j++)
        bis[j] = ch.insts[j].loc.at(ch.skel[si].blk[j]);
    return bis;
}

BlockId RerollRewriter::common_idom(BlockId a, BlockId b) const {
    while (a != b) {
        if (g.blocks[a].rpo > g.blocks[b].rpo)
            a = g.blocks[a].idom;
        else
            b = g.blocks[b].idom;
    }
    return a;
}

bool RerollRewriter::run() {
    if (!classify_and_validate())
        return false;
    allocate_structure();
    emit_preheader_and_header();
    if (!unify_phis_and_states())
        return false;
    if (!emit_supernodes())
        return false;
    if (!fill_internal_phis())
        return false;
    if (!emit_rexit_and_glue())
        return false;
    if (!emit_latch_and_exits())
        return false;
    return finalize_and_verify();
}

// Step 1: Classify blocks, check entry-bypass uniformity along controlling dominator paths, collect exit targets,
// scan cross-block/carry uses, and validate multi-exit SubRegion escapes.
bool RerollRewriter::classify_and_validate() {
    for (uint32_t si = 0; si < M; si++) {
        const AlignedNode& an = ch.skel[si];
        if (!an.is_sub) {
            for (uint32_t j = 0; j < K; j++)
                if (!blk_to_si[j].count(an.blk[j]))
                    blk_to_si[j][an.blk[j]] = si;
        } else {
            for (uint32_t j = 0; j < K; j++) {
                if (an.sub[j].empty()) {
                    if (an.single_exit && an.sub_exit_blk[j] != ch.insts[j].X &&
                        !blk_to_si[j].count(an.sub_exit_blk[j]))
                        blk_to_si[j][an.sub_exit_blk[j]] = si;
                } else {
                    for (BlockId b : an.sub[j]) {
                        blk_to_si[j][b] = si;
                        if (!an.single_exit)
                            multi_sub_blk_si[b] = si;
                    }
                }
            }
        }
    }

    for (uint32_t j = 0; j < K; j++) {
        for (BlockId b : ch.insts[j].blocks) {
            owner_kind[b] = 1;
            owner_idx[b] = j;
        }
    }
    for (uint32_t j = 0; j + 1 < K; j++) {
        for (BlockId b : ch.glue_blocks[j]) {
            owner_kind[b] = 2;
            owner_idx[b] = j;
        }
    }
    for (uint32_t i = 0; i < m.rpo.size(); i++)
        if (m.rpo[i] < orig_nb)
            rpo_idx[m.rpo[i]] = i;

    if (!check_bypass_uniformity())
        return false;

    for (uint32_t j = 0; j + 1 < K; j++) {
        if (ch.glue_blocks[j].empty())
            continue;
        const BlockId Xj = ch.insts[j].X;
        for (BlockId p : m.blocks[Xj].preds)
            if (!(owner_kind[p] == 1 && owner_idx[p] == j))
                return fail("Xj external pred");
    }

    // Collect all distinct loop exit targets: exit_targets[0] == XK, followed by early-break targets from glue.
    exit_targets = {XK};
    for (uint32_t j = 0; j + 1 < K; j++) {
        const BlockId Hnext = ch.insts[j + 1].H;
        for (BlockId gb : ch.glue_blocks[j]) {
            for (BlockId s : m.blocks[gb].succs) {
                if (s == Hnext || (s < orig_nb && owner_kind[s] == 2 && owner_idx[s] == j))
                    continue;
                if (s >= orig_nb || owner_kind[s] != 0 || rpo_idx[s] < rpo_idx[XK])
                    return fail("invalid glue early-break target");
                if (std::find(exit_targets.begin(), exit_targets.end(), s) == exit_targets.end())
                    exit_targets.push_back(s);
            }
        }
    }
    if (exit_targets.size() > 4)
        return fail("too many exit targets");

    if (!scan_uses_and_carries())
        return false;

    if (carry_vals.size() > 64u && ch.net_savings < carry_vals.size() * 60u)
        return fail("excessive carry register pressure");

    if (!check_multi_sub_escapes())
        return false;

    return true;
}

// Check uniformity of every controlling branch that can direct execution into an entry bypass p -> H_j (j > 0)
// instead of H_0. On wave64 shaders lowered onto subgroup32, cross-half wave/LDS ops also require Workgroup scope.
bool RerollRewriter::check_bypass_uniformity() {
    const bool wave64_split = (m.wave > 0 && uint32_t(m.wave) > opts.target_subgroup_size);
    bool has_wg_sync = false;
    auto is_wg_sync_op = [&](const IrInst& ins) -> bool {
        if (ins.flags & IF_Dead)
            return false;
        switch (ins.op) {
        case Op::Barrier:
        case Op::WorkgroupAny:
            return true;
        case Op::LdsRead:
        case Op::LdsWrite:
        case Op::LdsAtomic:
        case Op::MaskAny:
        case Op::MaskFromLane:
        case Op::ReadFirstLane:
        case Op::ReadLane:
        case Op::DsBpermute:
        case Op::DsSwizzle:
            return wave64_split;
        default:
            return (ins.flags & IF_LdsSyncWorkgroup) != 0;
        }
    };
    for (uint32_t j = 0; j < K && !has_wg_sync; j++) {
        for (BlockId b : ch.insts[j].blocks) {
            for (ValueId id : m.blocks[b].body)
                if (is_wg_sync_op(m.insts[id])) {
                    has_wg_sync = true;
                    break;
                }
            if (has_wg_sync)
                break;
        }
    }
    for (uint32_t j = 0; j + 1 < K && !has_wg_sync; j++) {
        for (BlockId b : ch.glue_blocks[j]) {
            for (ValueId id : m.blocks[b].body)
                if (is_wg_sync_op(m.insts[id])) {
                    has_wg_sync = true;
                    break;
                }
            if (has_wg_sync)
                break;
        }
    }
    const Scope min_bypass_scope = has_wg_sync ? Scope::Workgroup : Scope::Subgroup;

    Scope bypass_min_scope = Scope::Global;
    bool any_bypass_checked = false;

    for (uint32_t j = 0; j < K; j++) {
        const BlockId Hj = ch.insts[j].H;
        const bool g_empty = (j > 0) && ch.glue_blocks[j - 1].empty();
        for (BlockId p : m.blocks[Hj].preds) {
            if (owner_kind[p] == 1 && owner_idx[p] == j)
                continue;
            if (j > 0 && g_empty && owner_kind[p] == 1 && owner_idx[p] == j - 1)
                continue;
            if (j > 0 && !g_empty && owner_kind[p] == 2 && owner_idx[p] == j - 1)
                continue;
            if (owner_kind[p] != 0)
                return fail("Hj internal unexpected pred");
            if (j > 0) {
                if (rpo_idx[p] >= rpo_idx[H0] || g.dominates(H0, p))
                    return fail("Hj non-bypass external pred");

                // Walk backwards from p to lca = common_idom(H0, p) inside lca's dominance subtree.
                // Every CondBranch u in this region that is either p itself or has a successor outside the region
                // controls whether execution takes the bypass path into H_j.
                const BlockId lca = common_idom(H0, p);
                std::unordered_set<BlockId> can_reach_p;
                std::vector<BlockId> work{p};
                can_reach_p.insert(p);
                while (!work.empty()) {
                    const BlockId v = work.back();
                    work.pop_back();
                    if (v == lca)
                        continue;
                    for (BlockId pr : m.blocks[v].preds) {
                        if (pr >= orig_nb || m.blocks[pr].dead)
                            continue;
                        if (!g.dominates(lca, pr) || g.dominates(v, pr))
                            continue;
                        if (can_reach_p.insert(pr).second)
                            work.push_back(pr);
                    }
                }
                bool checked_p = false;
                for (BlockId u : can_reach_p) {
                    const ValueId tid = m.blocks[u].term;
                    if (!tid)
                        continue;
                    const IrInst& utm = m.insts[tid];
                    if (utm.op != Op::CondBranch)
                        continue;
                    bool controls_bypass = (u == p);
                    if (!controls_bypass) {
                        for (BlockId s : m.blocks[u].succs) {
                            if (!can_reach_p.count(s)) {
                                controls_bypass = true;
                                break;
                            }
                        }
                    }
                    if (!controls_bypass)
                        continue;
                    const Scope sc_b = m.insts[utm.args[0]].scope;
                    if (sc_b < min_bypass_scope)
                        return fail("entry bypass non-uniform controlling branch");
                    bypass_min_scope = std::min(bypass_min_scope, sc_b);
                    checked_p = true;
                }
                if (!checked_p)
                    return fail("entry bypass without controlling branch");
                any_bypass_checked = true;
                has_entry_bypass = true;
            }
            hj_out_preds[j].push_back(p);
        }
    }
    if (hj_out_preds[0].empty())
        return fail("h0_out_preds empty");
    iter_scope = (has_entry_bypass && any_bypass_checked) ? bypass_min_scope : Scope::Global;
    return true;
}

bool RerollRewriter::scan_uses_and_carries() {
    auto add_carry = [&](ValueId v, uint8_t from_glue, uint32_t iter_m) -> bool {
        const Ty ty = m.insts[v].ty;
        if (ty == Ty::Void || ty == Ty::Tuple)
            return false;
        if (carry_idx.count(v))
            return true;
        carry_idx[v] = uint32_t(carry_vals.size());
        carry_vals.push_back(v);
        carry_from_glue.push_back(from_glue);
        carry_iter.push_back(iter_m);
        return true;
    };

    auto record_use = [&](ValueId v, BlockId use_blk, bool is_phi_edge, BlockId phi_pred_blk) -> bool {
        if (!v || v >= m.insts.size() || is_module_const(m, v))
            return true;
        const BlockId db = m.insts[v].block;
        if (db >= orig_nb)
            return true;
        const uint8_t dk = owner_kind[db];
        if (dk == 0)
            return true;
        const uint32_t dj = owner_idx[db];
        const uint8_t uk = owner_kind[use_blk];
        const uint32_t uj = owner_idx[use_blk];

        if (m.insts[v].ty == Ty::Tuple)
            return db == use_blk;

        if (dk == 1) {
            if (uk == 1 && uj == dj) {
                if (db != use_blk || is_phi_edge)
                    needed_cross_blk.insert(v);
                return true;
            }
            needed_cross_blk.insert(v);
            needed_after_r.insert(v);
            if (uk == 2 && uj == dj)
                return true;
            if (uk == 0 && dj == K - 1)
                return true;
            // A Phi incoming operand at X_dj is materialized at r_exit rather than carried directly.
            if (is_phi_edge && use_blk == ch.insts[dj].X && owner_kind[phi_pred_blk] == 1 &&
                owner_idx[phi_pred_blk] == dj)
                return true;
            return add_carry(v, 0, dj);
        } else {
            if (uk == 2 && uj == dj)
                return true;
            if (is_phi_edge && owner_kind[phi_pred_blk] == 2 && owner_idx[phi_pred_blk] == dj) {
                if (use_blk == ch.insts[dj + 1].H)
                    return true;
                if (uk == 0 && std::find(exit_targets.begin(), exit_targets.end(), use_blk) != exit_targets.end())
                    return true;
            }
            return add_carry(v, 1, dj);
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
                if (!record_use(pins.extra[k], b, true, BlockId(pins.extra[k + 1])))
                    return false;
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                if (!record_use(a, b, false, b))
                    return false;
            for (ValueId a : ins.extra)
                if (!record_use(a, b, false, b))
                    return false;
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                if (!record_use(a, b, false, b))
                    return false;
            for (ValueId a : tm.extra)
                if (!record_use(a, b, false, b))
                    return false;
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        if (!record_use(sr.exec, sr.block, false, sr.block) || !record_use(sr.scc, sr.block, false, sr.block))
            return false;
        for (const auto& [r, v] : sr.regs)
            if (!record_use(v, sr.block, false, sr.block))
                return false;
    }
    return true;
}

bool RerollRewriter::check_multi_sub_escapes() const {
    if (multi_sub_blk_si.empty())
        return true;
    auto chk = [&](ValueId v, BlockId use_blk, bool is_phi_edge, BlockId phi_pred_blk) -> bool {
        if (!v || v >= m.insts.size() || is_module_const(m, v))
            return true;
        const BlockId db = m.insts[v].block;
        auto it = multi_sub_blk_si.find(db);
        if (it == multi_sub_blk_si.end())
            return true;
        const uint32_t sub_si = it->second;
        auto uit = multi_sub_blk_si.find(use_blk);
        if (uit != multi_sub_blk_si.end() && uit->second == sub_si)
            return true;
        if (is_phi_edge) {
            auto pit = multi_sub_blk_si.find(phi_pred_blk);
            if (pit != multi_sub_blk_si.end() && pit->second == sub_si)
                return true;
        }
        // Intra-copy uses after a multi-exit SubRegion are lifted by finalize_and_verify.
        return owner_kind[use_blk] == 1 && owner_idx[use_blk] == owner_idx[db];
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
                if (!chk(pins.extra[k], b, true, BlockId(pins.extra[k + 1])))
                    return fail("non-phi value escapes multi-exit SubRegion (phi)");
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                if (!chk(a, b, false, b))
                    return fail("non-phi value escapes multi-exit SubRegion");
            for (ValueId a : ins.extra)
                if (!chk(a, b, false, b))
                    return fail("non-phi value escapes multi-exit SubRegion");
        }
        if (B.term) {
            for (ValueId a : m.insts[B.term].args)
                if (!chk(a, b, false, b))
                    return fail("non-phi value escapes multi-exit SubRegion");
        }
    }
    return true;
}

// Step 2: Allocate structural blocks and per-node entry/exit blocks.
void RerollRewriter::allocate_structure() {
    pre_hdr = new_block();
    loop_hdr = new_block();
    r_exit = new_block();
    loop_exit = new_block();
    loop_latch = new_block();

    for (uint32_t j = 0; j + 1 < K; j++)
        if (!ch.glue_blocks[j].empty())
            any_glue = true;

    entry_blk.resize(M);
    exit_blk.resize(M);
    blk_segs.resize(M);
    for (uint32_t si = 0; si < M; si++) {
        entry_blk[si] = new_block();
        exit_blk[si] = entry_blk[si];
        if (!ch.skel[si].is_sub && !ch.shared[si])
            blk_segs[si] = align_block_segments(m, ch.insts, bis_of(si));
    }
}

// Lift an H_j Phi's outside-pred incoming values into pre_hdr (Undef on entries targeting != j).
ValueId RerollRewriter::lift_hj_out_phi_to_prehdr(uint32_t j, ValueId pid) {
    const Ty ty = m.insts[pid].ty;
    const Scope sc = m.insts[pid].scope;
    const std::vector<ValueId> orig_extra = m.insts[pid].extra;
    if (pre_hdr_entries.size() == 1) {
        if (pre_hdr_entries[0].target_j != j)
            return make_undef(m, ty);
        for (size_t k = 0; k + 1 < orig_extra.size(); k += 2)
            if (BlockId(orig_extra[k + 1]) == pre_hdr_entries[0].orig_p)
                return orig_extra[k];
        return make_undef(m, ty);
    }
    IrInst np;
    np.op = Op::Phi;
    np.ty = ty;
    np.scope = sc;
    for (const auto& pe : pre_hdr_entries) {
        ValueId iv = 0;
        if (pe.target_j == j) {
            for (size_t k = 0; k + 1 < orig_extra.size(); k += 2)
                if (BlockId(orig_extra[k + 1]) == pe.orig_p) {
                    iv = orig_extra[k];
                    break;
                }
        }
        if (!iv)
            iv = make_undef(m, ty);
        np.extra.push_back(iv);
        np.extra.push_back(pe.actual_p);
    }
    return m.add(pre_hdr, std::move(np));
}

// Step 3: Redirect outside predecessors into pre_hdr and build loop_hdr (iter Phi, carry Phis, iter == j flags).
void RerollRewriter::emit_preheader_and_header() {
    std::unordered_set<BlockId> pre_hdr_direct_preds;
    for (uint32_t j = 0; j < K; j++) {
        const BlockId Hj = ch.insts[j].H;
        for (BlockId p : hj_out_preds[j]) {
            BlockId dst = pre_hdr;
            if (!pre_hdr_direct_preds.insert(p).second) {
                dst = new_block();
                IrInst br;
                br.op = Op::Branch;
                br.ty = Ty::Void;
                br.imm = pre_hdr;
                m.add(dst, std::move(br));
                m.blocks[dst].succs = {pre_hdr};
                pre_hdr_direct_preds.insert(dst);
            }
            const ValueId tid = m.blocks[p].term;
            if (m.insts[tid].op == Op::Branch) {
                if (BlockId(m.insts[tid].imm) == Hj)
                    m.insts[tid].imm = dst;
            } else if (m.insts[tid].op == Op::CondBranch) {
                BlockId t = cbranch_taken(m.insts[tid].imm), f = cbranch_fall(m.insts[tid].imm);
                if (t == Hj)
                    t = dst;
                if (f == Hj)
                    f = dst;
                m.insts[tid].imm = pack_cbr(t, f);
            }
            for (BlockId& s : m.blocks[p].succs)
                if (s == Hj)
                    s = dst;
            pre_hdr_entries.push_back({p, (dst == pre_hdr) ? p : dst, j});
        }
    }

    ValueId v_init_iter = m.c32(0);
    if (has_entry_bypass) {
        IrInst iphi;
        iphi.op = Op::Phi;
        iphi.ty = Ty::U32;
        iphi.scope = iter_scope;
        iphi.umin = 0;
        iphi.umax = K - 1;
        for (const auto& pe : pre_hdr_entries) {
            iphi.extra.push_back(m.c32(pe.target_j));
            iphi.extra.push_back(pe.actual_p);
        }
        v_init_iter = m.add(pre_hdr, std::move(iphi));
    }

    const std::vector<ValueId> h0_phis = m.blocks[H0].phis;
    for (ValueId pid : h0_phis) {
        if (m.insts[pid].flags & IF_Dead)
            continue;
        h0_phi_init[pid] = lift_hj_out_phi_to_prehdr(0, pid);
    }

    {
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = loop_hdr;
        m.add(pre_hdr, std::move(br));
        m.blocks[pre_hdr].succs = {loop_hdr};
    }

    {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::U32;
        phi.scope = iter_scope;
        phi.umin = 0;
        phi.umax = K - 1;
        phi.extra = {v_init_iter, pre_hdr, 0, loop_latch};
        v_iter = m.add(loop_hdr, std::move(phi));
    }

    carry_hdr_phi.assign(carry_vals.size(), 0);
    for (size_t c = 0; c < carry_vals.size(); c++) {
        const Ty ty = m.insts[carry_vals[c]].ty;
        const ValueId u = make_undef(m, ty);
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = ty;
        phi.scope = Scope::Thread;
        phi.extra = {u, pre_hdr, 0, loop_latch};
        carry_hdr_phi[c] = m.add(loop_hdr, std::move(phi));
    }

    v_iter_eq.assign(K, 0);
    for (uint32_t j = 0; j < K; j++) {
        const ValueId cj = m.c32(j);
        IrInst cmp;
        cmp.op = Op::ICmp;
        cmp.ty = Ty::B1;
        cmp.sub = uint8_t(CmpPred::EQ);
        cmp.args[0] = v_iter;
        cmp.args[1] = cj;
        cmp.scope = iter_scope;
        v_iter_eq[j] = m.add(loop_hdr, std::move(cmp));
    }
    {
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = entry_blk[0];
        m.add(loop_hdr, std::move(br));
        m.blocks[loop_hdr].succs = {entry_blk[0]};
    }
}

ValueId RerollRewriter::emit_select_items(BlockId blk, const std::vector<std::pair<uint32_t, ValueId>>& items) {
    if (items.empty())
        return 0;
    const ValueId first = items[0].second;
    bool all_same = true;
    for (size_t i = 1; i < items.size(); i++)
        if (items[i].second != first) {
            all_same = false;
            break;
        }
    if (all_same)
        return first;
    SelKey sk{blk, items};
    if (auto it = sel_cache.find(sk); it != sel_cache.end())
        return it->second;
    ValueId cur = items.back().second;
    for (size_t i = items.size() - 1; i-- > 0;)
        cur = make_select(m, blk, v_iter_eq[items[i].first], items[i].second, cur);
    sel_cache[std::move(sk)] = cur;
    return cur;
}

// Lift an outside value whose defining block does not dominate every entry predecessor into pre_hdr.
ValueId RerollRewriter::lift_outside_val(ValueId v) {
    if (!has_entry_bypass || !v || v >= m.insts.size() || is_module_const(m, v))
        return v;
    if (auto it = prehdr_lift_map.find(v); it != prehdr_lift_map.end())
        return it->second;
    const BlockId db = m.insts[v].block;
    if (db >= orig_nb || owner_kind[db] != 0)
        return v;
    bool dom_all = true;
    for (const auto& pe : pre_hdr_entries) {
        if (!g.dominates(db, pe.orig_p)) {
            dom_all = false;
            break;
        }
    }
    if (dom_all) {
        prehdr_lift_map[v] = v;
        return v;
    }
    const Ty ty = m.insts[v].ty;
    const Scope sc = m.insts[v].scope;
    IrInst np;
    np.op = Op::Phi;
    np.ty = ty;
    np.scope = sc;
    for (const auto& pe : pre_hdr_entries) {
        np.extra.push_back(g.dominates(db, pe.orig_p) ? v : make_undef(m, ty));
        np.extra.push_back(pe.actual_p);
    }
    const ValueId lv = m.add(pre_hdr, std::move(np));
    prehdr_lift_map[v] = lv;
    return lv;
}

ValueId RerollRewriter::resolve_in_r(uint32_t j, ValueId v) {
    if (!v || v >= m.insts.size() || is_module_const(m, v))
        return v;
    if (auto it = val_map[j].find(v); it != val_map[j].end())
        return it->second;
    if (auto it = carry_idx.find(v); it != carry_idx.end())
        return carry_hdr_phi[it->second];
    const BlockId db = m.insts[v].block;
    if (db < orig_nb && owner_kind[db] == 0)
        return lift_outside_val(v);
    return 0;
}

// Step 4: Unify internal Phis across copies (PhiGroup) and unify inter-iteration H_j Phis (UnifiedState).
bool RerollRewriter::unify_phis_and_states() {
    auto ensure_phi_singleton = [&](uint32_t j, ValueId pid, uint32_t bi) -> uint32_t {
        if (auto it = phi_to_grp[j].find(pid); it != phi_to_grp[j].end())
            return it->second;
        const uint32_t gid = uint32_t(phi_groups.size());
        PhiGroup pg;
        pg.bi = bi;
        pg.ty = m.insts[pid].ty;
        pg.flags = m.insts[pid].flags & ~IF_Dead;
        pg.orig.assign(K, 0);
        pg.orig[j] = pid;
        phi_groups.push_back(std::move(pg));
        phi_to_grp[j][pid] = gid;
        return gid;
    };

    auto try_merge_phi_groups = [&](uint32_t g0, uint32_t g1) {
        if (g0 == g1)
            return;
        PhiGroup &A = phi_groups[g0], &B = phi_groups[g1];
        if (A.bi != B.bi || A.ty != B.ty || A.flags != B.flags)
            return;
        for (uint32_t j = 0; j < K; j++)
            if (A.orig[j] && B.orig[j])
                return;
        for (uint32_t j = 0; j < K; j++) {
            if (B.orig[j]) {
                A.orig[j] = B.orig[j];
                phi_to_grp[j][B.orig[j]] = g0;
                B.orig[j] = 0;
            }
        }
    };

    for (uint32_t si = 1; si < M; si++) {
        const AlignedNode& an = ch.skel[si];
        for (uint32_t j = 0; j < K; j++) {
            if (an.is_sub && an.sub[j].empty())
                continue;
            const BlockId entry_b = an.is_sub ? an.sub[j][0] : an.blk[j];
            for (ValueId pid : m.blocks[entry_b].phis)
                if (!(m.insts[pid].flags & IF_Dead))
                    ensure_phi_singleton(j, pid, si);
        }
    }

    auto unify_phi_tuple = [&](const std::vector<ValueId>& vals) {
        uint32_t base_g = kNo;
        for (uint32_t j = 0; j < K; j++) {
            const ValueId v = vals[j];
            if (!v)
                return;
            auto it = phi_to_grp[j].find(v);
            if (it == phi_to_grp[j].end())
                return;
            if (base_g == kNo)
                base_g = it->second;
            else
                try_merge_phi_groups(base_g, it->second);
        }
    };

    {
        std::vector<ValueId> tmp(K);
        auto scan_shared_inst = [&](const std::vector<uint32_t>& bis, const std::vector<uint32_t>& ks) {
            const size_t n_extra = m.insts[ch.insts[0].body[bis[0]][ks[0]]].extra.size();
            for (int s = 0; s < 4; s++) {
                for (uint32_t j = 0; j < K; j++)
                    tmp[j] = m.insts[ch.insts[j].body[bis[j]][ks[j]]].args[s];
                unify_phi_tuple(tmp);
            }
            for (size_t s = 0; s < n_extra; s++) {
                for (uint32_t j = 0; j < K; j++)
                    tmp[j] = m.insts[ch.insts[j].body[bis[j]][ks[j]]].extra[s];
                unify_phi_tuple(tmp);
            }
        };
        std::vector<uint32_t> ks(K);
        for (uint32_t si = 0; si < M; si++) {
            if (ch.skel[si].is_sub)
                continue;
            const std::vector<uint32_t> bis = bis_of(si);
            if (ch.shared[si]) {
                for (uint32_t k = 0; k < ch.insts[0].body[bis[0]].size(); k++) {
                    std::fill(ks.begin(), ks.end(), k);
                    scan_shared_inst(bis, ks);
                }
            } else {
                for (const BlockSeg& seg : blk_segs[si]) {
                    if (!seg.is_shared)
                        continue;
                    const uint32_t len = seg.end[0] - seg.start[0];
                    for (uint32_t off = 0; off < len; off++) {
                        for (uint32_t j = 0; j < K; j++)
                            ks[j] = seg.start[j] + off;
                        scan_shared_inst(bis, ks);
                    }
                }
            }
            if (m.insts[m.blocks[ch.skel[si].blk[0]].term].op == Op::CondBranch) {
                for (uint32_t j = 0; j < K; j++)
                    tmp[j] = m.insts[m.blocks[ch.skel[si].blk[j]].term].args[0];
                unify_phi_tuple(tmp);
            }
        }
        for (int pass = 0; pass < 3; pass++) {
            for (size_t gi = 0; gi < phi_groups.size(); gi++) {
                bool full = true;
                for (uint32_t j = 0; j < K; j++)
                    if (!phi_groups[gi].orig[j]) {
                        full = false;
                        break;
                    }
                if (!full)
                    continue;
                const IrInst& p0 = m.insts[phi_groups[gi].orig[0]];
                for (size_t k = 0; k + 1 < p0.extra.size(); k += 2) {
                    const BlockId pr0 = BlockId(p0.extra[k + 1]);
                    auto it0 = blk_to_si[0].find(pr0);
                    if (it0 == blk_to_si[0].end() || ch.skel[it0->second].is_sub)
                        continue;
                    const uint32_t pred_si = it0->second;
                    bool ok_all = true;
                    for (uint32_t j = 0; j < K; j++) {
                        const IrInst& pj = m.insts[phi_groups[gi].orig[j]];
                        const BlockId prj = ch.skel[pred_si].blk[j];
                        ValueId iv = 0;
                        for (size_t kk = 0; kk + 1 < pj.extra.size(); kk += 2)
                            if (BlockId(pj.extra[kk + 1]) == prj) {
                                iv = pj.extra[kk];
                                break;
                            }
                        if (!iv) {
                            ok_all = false;
                            break;
                        }
                        tmp[j] = iv;
                    }
                    if (ok_all)
                        unify_phi_tuple(tmp);
                }
            }
        }
    }

    for (PhiGroup& pg : phi_groups) {
        bool any_orig = false;
        for (ValueId v : pg.orig)
            if (v)
                any_orig = true;
        if (!any_orig)
            continue;
        IrInst np;
        np.op = Op::Phi;
        np.ty = pg.ty;
        np.flags = pg.flags;
        np.scope = Scope::Thread;
        pg.merged_phi = m.add(entry_blk[pg.bi], std::move(np));
        for (uint32_t j = 0; j < K; j++)
            if (pg.orig[j])
                val_map[j][pg.orig[j]] = pg.merged_phi;
    }

    return unify_inter_iter_states();
}

bool RerollRewriter::unify_inter_iter_states() {
    for (ValueId pid : m.blocks[H0].phis) {
        if (m.insts[pid].flags & IF_Dead)
            continue;
        if (auto it = h0_phi_init.find(pid); it != h0_phi_init.end())
            val_map[0][pid] = it->second;
    }

    std::unordered_map<ValueId, uint32_t> hj_phi_iter;
    for (uint32_t j = 1; j < K; j++) {
        const BlockId Hj = ch.insts[j].H;
        for (ValueId pid : m.blocks[Hj].phis) {
            const IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            if (pins.ty == Ty::Void || pins.ty == Ty::Tuple)
                return fail("unsupported Hj phi type");
            hj_phi_iter[pid] = j;
        }
    }

    auto is_valid_init_for = [&](uint32_t j, ValueId v, Ty ty) -> bool {
        if (!v || v >= m.insts.size() || m.insts[v].ty != ty)
            return false;
        if (is_module_const(m, v))
            return true;
        if (carry_idx.count(v))
            return false;
        const BlockId db = m.insts[v].block;
        if (j == 0 && db == H0 && m.insts[v].op == Op::Phi)
            return true;
        if (db >= orig_nb || owner_kind[db] != 0)
            return false;
        for (const auto& pe : pre_hdr_entries)
            if (pe.target_j == j && !g.dominates(db, pe.orig_p))
                return false;
        return true;
    };

    auto ensure_ustate = [&](ValueId pid, uint32_t j) -> uint32_t {
        if (auto it = hj_phi_to_ustate.find(pid); it != hj_phi_to_ustate.end())
            return it->second;
        const uint32_t uid = uint32_t(unified_states.size());
        UnifiedState us;
        us.ty = m.insts[pid].ty;
        us.init_val.assign(K, 0);
        us.init_conf.assign(K, 0);
        us.hj_phi.assign(K, 0);
        us.hj_phi[j] = pid;
        unified_states.push_back(std::move(us));
        hj_phi_to_ustate[pid] = uid;
        return uid;
    };

    auto record_init_for = [&](uint32_t uid, uint32_t j, ValueId v) {
        UnifiedState& U = unified_states[uid];
        if (U.hj_phi[j] || U.init_conf[j] || !is_valid_init_for(j, v, U.ty))
            return;
        if (!U.init_val[j])
            U.init_val[j] = v;
        else if (U.init_val[j] != v)
            U.init_conf[j] = 1;
    };

    auto merge_ustates = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a == b)
            return a;
        UnifiedState &A = unified_states[a], &B = unified_states[b];
        if (A.ty != B.ty)
            return a;
        for (uint32_t j = 1; j < K; j++)
            if (A.hj_phi[j] && B.hj_phi[j])
                return a;
        for (uint32_t j = 1; j < K; j++) {
            if (B.hj_phi[j]) {
                A.hj_phi[j] = B.hj_phi[j];
                hj_phi_to_ustate[B.hj_phi[j]] = a;
                B.hj_phi[j] = 0;
            }
        }
        for (uint32_t j = 0; j < K; j++) {
            if (B.init_conf[j])
                A.init_conf[j] = 1;
            else if (B.init_val[j] && !A.hj_phi[j]) {
                if (!A.init_val[j])
                    A.init_val[j] = B.init_val[j];
                else if (A.init_val[j] != B.init_val[j])
                    A.init_conf[j] = 1;
            }
        }
        return a;
    };

    auto observe_tuple = [&](const std::vector<ValueId>& tup) {
        uint32_t first_uid = kNo;
        for (uint32_t j = 1; j < K; j++) {
            auto it = hj_phi_iter.find(tup[j]);
            if (it == hj_phi_iter.end() || it->second != j || carry_idx.count(tup[j]))
                continue;
            if (first_uid == kNo)
                first_uid = ensure_ustate(tup[j], j);
            else
                first_uid = merge_ustates(first_uid, ensure_ustate(tup[j], j));
        }
        if (first_uid == kNo)
            return;
        for (uint32_t j = 0; j < K; j++)
            if (tup[j] && !unified_states[first_uid].hj_phi[j])
                record_init_for(first_uid, j, tup[j]);
    };

    // 1. Aligned shared instructions and terminators.
    std::vector<ValueId> tmp_u(K), inst_ids(K);
    auto scan_inst_tuple = [&](const std::vector<ValueId>& ids) {
        const IrInst& x0 = m.insts[ids[0]];
        for (int s = 0; s < 4; s++) {
            if (!x0.args[s])
                continue;
            for (uint32_t j = 0; j < K; j++)
                tmp_u[j] = m.insts[ids[j]].args[s];
            observe_tuple(tmp_u);
        }
        for (size_t s = 0; s < x0.extra.size(); s++) {
            for (uint32_t j = 0; j < K; j++)
                tmp_u[j] = m.insts[ids[j]].extra[s];
            observe_tuple(tmp_u);
        }
    };
    for (uint32_t si = 0; si < M; si++) {
        const AlignedNode& an = ch.skel[si];
        if (an.is_sub)
            continue;
        const std::vector<uint32_t> bis = bis_of(si);
        if (ch.shared[si]) {
            const uint32_t sz = uint32_t(ch.insts[0].body[bis[0]].size());
            for (uint32_t k = 0; k < sz; k++) {
                for (uint32_t j = 0; j < K; j++)
                    inst_ids[j] = ch.insts[j].body[bis[j]][k];
                scan_inst_tuple(inst_ids);
            }
        } else {
            for (const BlockSeg& seg : blk_segs[si]) {
                if (!seg.is_shared)
                    continue;
                const uint32_t len = seg.end[0] - seg.start[0];
                for (uint32_t off = 0; off < len; off++) {
                    for (uint32_t j = 0; j < K; j++)
                        inst_ids[j] = ch.insts[j].body[bis[j]][seg.start[j] + off];
                    scan_inst_tuple(inst_ids);
                }
            }
        }
        if (m.insts[m.blocks[an.blk[0]].term].op == Op::CondBranch) {
            for (uint32_t j = 0; j < K; j++)
                tmp_u[j] = m.insts[m.blocks[an.blk[j]].term].args[0];
            observe_tuple(tmp_u);
        }
    }

    // 2. Aligned PhiGroup incoming edges.
    for (const PhiGroup& pg : phi_groups) {
        bool full = true;
        for (uint32_t j = 0; j < K; j++)
            if (!pg.orig[j]) {
                full = false;
                break;
            }
        if (!full)
            continue;
        const IrInst& p0 = m.insts[pg.orig[0]];
        for (size_t k = 0; k + 1 < p0.extra.size(); k += 2) {
            const BlockId pr0 = BlockId(p0.extra[k + 1]);
            auto it0 = blk_to_si[0].find(pr0);
            if (it0 == blk_to_si[0].end() || ch.skel[it0->second].is_sub)
                continue;
            const uint32_t pred_si = it0->second;
            bool ok_all = true;
            for (uint32_t j = 0; j < K; j++) {
                const IrInst& pj = m.insts[pg.orig[j]];
                const BlockId prj = ch.skel[pred_si].blk[j];
                ValueId iv = 0;
                for (size_t kk = 0; kk + 1 < pj.extra.size(); kk += 2)
                    if (BlockId(pj.extra[kk + 1]) == prj) {
                        iv = pj.extra[kk];
                        break;
                    }
                if (!iv) {
                    ok_all = false;
                    break;
                }
                tmp_u[j] = iv;
            }
            if (ok_all)
                observe_tuple(tmp_u);
        }
    }

    // 3. Pass-through H_j -> H_{j+1} edges across empty or 1-block glue.
    for (uint32_t j = 1; j < K; j++) {
        const BlockId Hj = ch.insts[j].H;
        const bool g_empty = ch.glue_blocks[j - 1].empty();
        const bool g_one = (ch.glue_blocks[j - 1].size() == 1);
        if (!g_empty && !g_one)
            continue;
        for (ValueId pid : m.blocks[Hj].phis) {
            const IrInst& pins = m.insts[pid];
            if ((pins.flags & IF_Dead) || carry_idx.count(pid))
                continue;
            ValueId src_v = 0;
            bool single_src = true;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                const BlockId pr = BlockId(pins.extra[k + 1]);
                if ((g_empty && owner_kind[pr] == 1 && owner_idx[pr] == j - 1) ||
                    (g_one && pr == ch.glue_blocks[j - 1][0])) {
                    ValueId cand_v = pins.extra[k];
                    if (g_one && cand_v && m.insts[cand_v].block == ch.insts[j - 1].X &&
                        m.insts[cand_v].op == Op::Phi) {
                        const IrInst& xp = m.insts[cand_v];
                        ValueId inner_v = 0;
                        for (size_t kk = 0; kk + 1 < xp.extra.size(); kk += 2) {
                            if (!inner_v)
                                inner_v = xp.extra[kk];
                            else if (inner_v != xp.extra[kk]) {
                                inner_v = 0;
                                break;
                            }
                        }
                        if (inner_v)
                            cand_v = inner_v;
                    }
                    if (!src_v)
                        src_v = cand_v;
                    else if (src_v != cand_v) {
                        single_src = false;
                        break;
                    }
                }
            }
            if (!single_src || !src_v)
                continue;
            if (j >= 2) {
                auto it = hj_phi_iter.find(src_v);
                if (it != hj_phi_iter.end() && it->second == j - 1 && !carry_idx.count(src_v)) {
                    merge_ustates(ensure_ustate(src_v, j - 1), ensure_ustate(pid, j));
                } else if (is_valid_init_for(j - 1, src_v, pins.ty)) {
                    const uint32_t u2 = ensure_ustate(pid, j);
                    for (uint32_t pj = 0; pj < j; pj++)
                        record_init_for(u2, pj, src_v);
                }
            } else if (j == 1 && is_valid_init_for(0, src_v, pins.ty)) {
                record_init_for(ensure_ustate(pid, 1), 0, src_v);
            }
        }
    }

    // 4. Producer-signature matching across H_1..H_{K-1} when K >= 3.
    if (K >= 3) {
        std::vector<std::unordered_map<ValueId, uint64_t>> prod_key(K);
        for (uint32_t si = 0; si < M; si++) {
            if (ch.skel[si].is_sub)
                continue;
            const std::vector<uint32_t> bis = bis_of(si);
            if (ch.shared[si]) {
                const uint32_t sz = uint32_t(ch.insts[0].body[bis[0]].size());
                for (uint32_t k = 0; k < sz; k++) {
                    const uint64_t pk = (1ull << 60) | (uint64_t(si) << 24) | k;
                    for (uint32_t j = 0; j < K; j++)
                        prod_key[j][ch.insts[j].body[bis[j]][k]] = pk;
                }
            } else {
                for (size_t sgi = 0; sgi < blk_segs[si].size(); sgi++) {
                    const BlockSeg& seg = blk_segs[si][sgi];
                    if (!seg.is_shared)
                        continue;
                    const uint32_t len = seg.end[0] - seg.start[0];
                    for (uint32_t off = 0; off < len; off++) {
                        const uint64_t pk = (2ull << 60) | (uint64_t(si) << 28) | (uint64_t(sgi) << 14) | off;
                        for (uint32_t j = 0; j < K; j++)
                            prod_key[j][ch.insts[j].body[bis[j]][seg.start[j] + off]] = pk;
                    }
                }
            }
        }
        for (size_t gi = 0; gi < phi_groups.size(); gi++) {
            const uint64_t pk = (3ull << 60) | gi;
            for (uint32_t j = 0; j < K; j++)
                if (phi_groups[gi].orig[j])
                    prod_key[j][phi_groups[gi].orig[j]] = pk;
        }
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, ValueId>>> sig_buckets;
        for (uint32_t j = 1; j < K; j++) {
            const bool g_empty = ch.glue_blocks[j - 1].empty();
            const bool g_one = (ch.glue_blocks[j - 1].size() == 1);
            if (!g_empty && !g_one)
                continue;
            const BlockId Hj = ch.insts[j].H;
            const BlockId Xprev = ch.insts[j - 1].X;
            for (ValueId pid : m.blocks[Hj].phis) {
                const IrInst& pins = m.insts[pid];
                if ((pins.flags & IF_Dead) || carry_idx.count(pid))
                    continue;
                std::vector<std::pair<uint32_t, uint64_t>> pairs;
                auto collect_from_phi = [&](const IrInst& src_phi) {
                    for (size_t k = 0; k + 1 < src_phi.extra.size(); k += 2) {
                        const BlockId pr = BlockId(src_phi.extra[k + 1]);
                        auto sit = blk_to_si[j - 1].find(pr);
                        if (sit == blk_to_si[j - 1].end())
                            continue;
                        auto pit = prod_key[j - 1].find(src_phi.extra[k]);
                        if (pit != prod_key[j - 1].end())
                            pairs.push_back({sit->second, pit->second});
                    }
                };
                if (g_empty) {
                    collect_from_phi(pins);
                } else {
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        if (BlockId(pins.extra[k + 1]) != ch.glue_blocks[j - 1][0])
                            continue;
                        const ValueId cv = pins.extra[k];
                        if (cv && m.insts[cv].block == Xprev && m.insts[cv].op == Op::Phi)
                            collect_from_phi(m.insts[cv]);
                        else if (auto pit = prod_key[j - 1].find(cv); pit != prod_key[j - 1].end())
                            pairs.push_back({kNo, pit->second});
                    }
                }
                if (pairs.empty())
                    continue;
                std::sort(pairs.begin(), pairs.end());
                uint64_t sh = hash_mix(0x9e3779b97f4a7c15ull, uint64_t(pins.ty));
                for (const auto& [psi, pk] : pairs) {
                    sh = hash_mix(sh, psi);
                    sh = hash_mix(sh, pk);
                }
                sig_buckets[sh].push_back({j, pid});
            }
        }
        for (const auto& [sh, items] : sig_buckets) {
            (void)sh;
            if (items.size() < 2)
                continue;
            std::vector<ValueId> by_j(K, 0);
            bool ok = true;
            for (const auto& [j, pid] : items) {
                if (by_j[j]) {
                    ok = false;
                    break;
                }
                by_j[j] = pid;
            }
            if (!ok)
                continue;
            uint32_t base_u = kNo;
            for (uint32_t j = 1; j < K; j++) {
                if (!by_j[j])
                    continue;
                const uint32_t uj = ensure_ustate(by_j[j], j);
                base_u = (base_u == kNo) ? uj : merge_ustates(base_u, uj);
            }
        }
    }

    for (uint32_t j = 1; j < K; j++)
        for (ValueId pid : m.blocks[ch.insts[j].H].phis)
            if (!(m.insts[pid].flags & IF_Dead))
                ensure_ustate(pid, j);

    std::vector<std::unordered_map<ValueId, uint32_t>> init_refcnt(K);
    for (UnifiedState& us : unified_states) {
        bool any_hj = false;
        for (uint32_t j = 1; j < K; j++)
            if (us.hj_phi[j])
                any_hj = true;
        if (!any_hj)
            continue;
        for (uint32_t j = 0; j < K; j++) {
            if (us.hj_phi[j] || us.init_conf[j])
                us.init_val[j] = 0;
            if (us.init_val[j])
                init_refcnt[j][us.init_val[j]]++;
        }
    }

    // 5. Materialize one pre_hdr init and one loop_hdr Phi per active UnifiedState.
    for (uint32_t uid = 0; uid < unified_states.size(); uid++) {
        UnifiedState& us = unified_states[uid];
        bool any_hj = false;
        for (uint32_t j = 1; j < K; j++)
            if (us.hj_phi[j])
                any_hj = true;
        if (!any_hj)
            continue;

        std::vector<ValueId> pe_vals;
        pe_vals.reserve(pre_hdr_entries.size());
        for (const auto& pe : pre_hdr_entries) {
            ValueId iv = 0;
            const uint32_t tj = pe.target_j;
            if (tj > 0 && us.hj_phi[tj]) {
                const std::vector<ValueId>& ex = m.insts[us.hj_phi[tj]].extra;
                for (size_t k = 0; k + 1 < ex.size(); k += 2)
                    if (BlockId(ex[k + 1]) == pe.orig_p) {
                        iv = ex[k];
                        break;
                    }
            } else if (us.init_val[tj]) {
                const ValueId cand = us.init_val[tj];
                if (tj == 0 && !is_module_const(m, cand) && m.insts[cand].block == H0 && m.insts[cand].op == Op::Phi) {
                    const std::vector<ValueId>& ex = m.insts[cand].extra;
                    for (size_t k = 0; k + 1 < ex.size(); k += 2)
                        if (BlockId(ex[k + 1]) == pe.orig_p) {
                            iv = ex[k];
                            break;
                        }
                } else {
                    iv = cand;
                }
            }
            if (!iv)
                iv = make_undef(m, us.ty);
            pe_vals.push_back(iv);
        }
        bool all_same_pe = !pe_vals.empty();
        for (size_t i = 1; i < pe_vals.size(); i++)
            if (pe_vals[i] != pe_vals[0]) {
                all_same_pe = false;
                break;
            }
        if (all_same_pe) {
            us.init_v = pe_vals[0];
        } else {
            IrInst np;
            np.op = Op::Phi;
            np.ty = us.ty;
            np.scope = Scope::Thread;
            for (size_t i = 0; i < pre_hdr_entries.size(); i++) {
                np.extra.push_back(pe_vals[i]);
                np.extra.push_back(pre_hdr_entries[i].actual_p);
            }
            us.init_v = m.add(pre_hdr, std::move(np));
        }

        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = us.ty;
        phi.scope = Scope::Thread;
        phi.extra = {us.init_v, pre_hdr, 0, loop_latch};
        us.hdr_phi = m.add(loop_hdr, std::move(phi));
        hdr_phi_to_ustate[us.hdr_phi] = uid;
        for (uint32_t j = 1; j < K; j++)
            if (us.hj_phi[j])
                val_map[j][us.hj_phi[j]] = us.hdr_phi;
        for (uint32_t j = 0; j < K; j++)
            if (us.init_val[j] && !is_module_const(m, us.init_val[j]) && init_refcnt[j][us.init_val[j]] == 1)
                val_map[j][us.init_val[j]] = us.hdr_phi;
    }
    return true;
}

bool apply_reroll_chain(IrModule& m, Cfg& g, const PassOptions& opts, const RerollChain& ch, PassStats* st) {
    RerollRewriter rw(m, g, opts, ch, st);
    return rw.run();
}

} // namespace xlat::ir::reroll_detail
