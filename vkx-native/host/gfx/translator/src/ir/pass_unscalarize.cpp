// General AMD wave/quad un-scalarizer pass: dominance/mask tables, active-lane collapse, and pass driver.
#include "pass_unscalarize_internal.h"

namespace xlat::ir::unscalar_detail {

void Unscalarizer::rebuild_tables() {
    const size_t nb = m.blocks.size();
    const size_t ni = m.insts.size();
    users.assign(ni, {});
    inst_pos.assign(ni, 0);
    is_entry_val.assign(ni, 0);
    for (ValueId id : m.entry_values)
        if (id < ni)
            is_entry_val[id] = 1;

    mem_store_free = !module_has_memory_store(m, /*include_lds=*/false);
    img_store_free = true;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        auto add_uses = [&](ValueId id) {
            if (m.insts[id].flags & IF_Dead)
                return;
            for_each_operand(m.insts[id], [&](ValueId a) {
                if (a < ni)
                    users[a].push_back(id);
            });
        };
        for (ValueId id : B.phis) {
            inst_pos[id] = 0;
            add_uses(id);
        }
        uint32_t pos = 1;
        for (ValueId id : B.body) {
            inst_pos[id] = pos++;
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead)) {
                if (ins.op == Op::ImgStore || ins.op == Op::ImgAtomic)
                    img_store_free = false;
                add_uses(id);
            }
        }
        if (B.term) {
            inst_pos[B.term] = pos++;
            add_uses(B.term);
        }
    }

    dom_children.assign(nb, {});
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        if (b < g.blocks.size()) {
            const uint32_t p = g.blocks[b].idom;
            if (p < nb && p != b && !m.blocks[p].dead)
                dom_children[p].push_back(b);
        }
    }

    // Record masks guaranteed non-empty along single-predecessor MaskAny branch edges.
    dom_nonzero_masks.assign(nb, {});
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead || !B.term)
            continue;
        const IrInst& tm = m.insts[B.term];
        if (tm.op != Op::CondBranch)
            continue;
        ValueId c = strip_copy(m, tm.args[0]);
        bool inv = false;
        if (c && m.insts[c].op == Op::LNot) {
            inv = true;
            c = strip_copy(m, m.insts[c].args[0]);
        }
        if (!c || m.insts[c].op != Op::MaskAny)
            continue;
        const ValueId M = strip_copy(m, m.insts[c].args[0]);
        if (!M)
            continue;
        const BlockId nz_succ = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
        if (nz_succ < nb && !m.blocks[nz_succ].dead && m.blocks[nz_succ].preds.size() == 1 &&
            m.blocks[nz_succ].preds[0] == b) {
            dom_nonzero_masks[nz_succ].push_back(M);
        }
    }
}

bool Unscalarizer::value_dominates_block(ValueId v, BlockId b) const {
    if (!v || v >= m.insts.size())
        return false;
    if (is_entry_val[v])
        return true;
    const Op op = m.insts[v].op;
    if (op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst)
        return true;
    const BlockId db = m.insts[v].block;
    if (db >= g.blocks.size() || b >= g.blocks.size())
        return false;
    return g.dominates(db, b);
}

bool Unscalarizer::value_dominates_inst(ValueId v, ValueId use_id) const {
    if (!v || v >= m.insts.size() || !use_id || use_id >= m.insts.size())
        return false;
    if (is_entry_val[v])
        return true;
    const Op op = m.insts[v].op;
    if (op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst)
        return true;
    const BlockId db = m.insts[v].block;
    const BlockId ub = m.insts[use_id].block;
    if (db == ub)
        return inst_pos[v] < inst_pos[use_id];
    if (db >= g.blocks.size() || ub >= g.blocks.size())
        return false;
    return g.dominates(db, ub);
}

std::vector<ValueId> Unscalarizer::dominating_nonzero_masks(BlockId b) const {
    std::vector<ValueId> out;
    const size_t nb = m.blocks.size();
    uint32_t cur = b;
    uint32_t guard = 0;
    while (cur < nb && cur < g.blocks.size() && ++guard <= nb) {
        for (ValueId M : dom_nonzero_masks[cur])
            out.push_back(M);
        const uint32_t p = g.blocks[cur].idom;
        if (p == cur || p >= nb)
            break;
        cur = p;
    }
    if (!m.compute_shell && m.v_exec_init)
        out.push_back(m.v_exec_init);
    return out;
}

bool Unscalarizer::edge_cond_implies_nonzero(BlockId pred, BlockId dst, ValueId M) const {
    if (pred >= m.blocks.size() || m.blocks[pred].dead || !m.blocks[pred].term)
        return false;
    const IrInst& tm = m.insts[m.blocks[pred].term];
    if (tm.op != Op::CondBranch)
        return false;
    ValueId c = strip_copy(m, tm.args[0]);
    bool inv = false;
    if (const ValueId nc = peel_b1_not(m, c)) {
        inv = true;
        c = nc;
    }
    if (!c || m.insts[c].op != Op::MaskAny)
        return false;
    const ValueId cm = strip_copy(m, m.insts[c].args[0]);
    if (!cm)
        return false;
    const BlockId nz_succ = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
    return nz_succ == dst && mask_sub_mask(m, cm, M);
}

bool Unscalarizer::is_known_nonzero_impl(BlockId b, ValueId M, std::vector<ValueId>& vis_phi, int depth) const {
    if (!M || M >= m.insts.size() || depth > 8)
        return false;
    M = strip_copy(m, M);
    bool all_ones = false;
    if (m.is_const_mask(M, all_ones))
        return all_ones;
    if (!m.compute_shell && m.v_exec_init && mask_sub_mask(m, m.v_exec_init, M))
        return true;
    const size_t nb = m.blocks.size();
    uint32_t cur = b;
    uint32_t guard = 0;
    while (cur < nb && cur < g.blocks.size() && ++guard <= nb) {
        for (ValueId dm : dom_nonzero_masks[cur])
            if (mask_sub_mask(m, dm, M))
                return true;
        const uint32_t p = g.blocks[cur].idom;
        if (p == cur || p >= nb)
            break;
        cur = p;
    }
    // Co-inductive Phi(Mask) non-empty proof: if M is a Phi at block H dominating b and every incoming edge
    // (v_k, pred_k) guarantees v_k != 0 on edge pred_k -> H (with at least one non-back-edge base case), M != 0!
    const IrInst& mi = m.insts[M];
    if (mi.op == Op::Phi && !mi.extra.empty() && value_dominates_block(M, b)) {
        if (std::find(vis_phi.begin(), vis_phi.end(), M) != vis_phi.end())
            return true;
        const BlockId H = mi.block;
        bool has_non_back = false;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            if (!g.is_back(mi.extra[k + 1], H)) {
                has_non_back = true;
                break;
            }
        }
        if (!has_non_back)
            return false;
        vis_phi.push_back(M);
        bool all_ok = true;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            const ValueId vk = strip_copy(m, mi.extra[k]);
            const BlockId pred = mi.extra[k + 1];
            if (!vk || pred >= nb || m.blocks[pred].dead) {
                all_ok = false;
                break;
            }
            if (edge_cond_implies_nonzero(pred, H, vk))
                continue;
            if (is_known_nonzero_impl(pred, vk, vis_phi, depth + 1))
                continue;
            all_ok = false;
            break;
        }
        vis_phi.pop_back();
        if (all_ok)
            return true;
    }
    return false;
}

bool Unscalarizer::is_known_nonzero(BlockId b, ValueId M) const {
    std::vector<ValueId> vis_phi;
    return is_known_nonzero_impl(b, M, vis_phi, 0);
}

ValueId Unscalarizer::mask_to_b1(ValueId M) const {
    M = strip_copy(m, M);
    if (!M || M >= m.insts.size())
        return 0;
    if (m.insts[M].op == Op::MaskFromLane)
        return strip_copy(m, m.insts[M].args[0]);
    return 0;
}

bool Unscalarizer::b1_implies_pred_under_mask(ValueId mask_E, ValueId active_b1, ValueId pred) const {
    if (!pred)
        return false;
    return asked(0, mask_E, active_b1, pred, [&] {
        ImpState st;
        if (active_b1 && b1_imp_b1_impl(m, active_b1, pred, 0, st))
            return true;
        if (mask_E && mask_imp_b1_impl(m, mask_E, pred, 0, st))
            return true;
        return false;
    });
}

bool Unscalarizer::b1_implies_not_pred_under_mask(ValueId mask_E, ValueId active_b1, ValueId pred) const {
    if (!pred)
        return false;
    return asked(1, mask_E, active_b1, pred, [&] {
        ImpState st;
        const ValueId np = peel_b1_not(m, pred);
        if (np) {
            if (active_b1 && b1_imp_b1_impl(m, active_b1, np, 0, st))
                return true;
            if (mask_E && mask_imp_b1_impl(m, mask_E, np, 0, st))
                return true;
        }
        if (mask_E && mask_imp_not_b1_impl(m, mask_E, pred, 0, st))
            return true;
        return false;
    });
}

bool Unscalarizer::mask_sub_mask_asked(ValueId sub, ValueId sup) const {
    return asked(2, sub, sup, 0, [&] { return mask_sub_mask(m, sub, sup); });
}

ValueId Unscalarizer::eval_under_active(ValueId v, ValueId mask_E, ValueId active_b1, BlockId use_blk, ValueId use_id,
                                        std::vector<PendingOp>& pending, std::unordered_map<ValueId, ValueId>& memo,
                                        std::vector<std::pair<BlockId, IrInst>>& pending_phis, int depth) {
    if (!v || depth > kMaxDepth)
        return 0;
    v = strip_copy(m, v);
    if (auto it = memo.find(v); it != memo.end())
        return it->second;
    memo[v] = 0;

    const IrInst& ins = m.insts[v];
    if (ins.scope >= Scope::ConsoleWave) {
        if (value_dominates_inst(v, use_id))
            return memo[v] = v;
        return 0;
    }
    if (ins.ty == Ty::B1) {
        if (b1_implies_pred_under_mask(mask_E, active_b1, v))
            return memo[v] = m.cbool(true);
        if (b1_implies_not_pred_under_mask(mask_E, active_b1, v))
            return memo[v] = m.cbool(false);
    }

    auto make_pending = [&](IrInst ni) -> ValueId {
        const ValueId ph = ValueId(m.insts.size() + pending.size());
        ni.scope = Scope::ConsoleWave;
        pending.push_back({std::move(ni), ph});
        return ph;
    };

    if (ins.op == Op::Bitcast) {
        const ValueId u0 =
            eval_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo, pending_phis, depth + 1);
        if (!u0)
            return 0;
        const Ty u0_ty = u0 >= 0xffffff00u
                             ? pending_phis[u0 - 0xffffff00u].second.ty
                             : (u0 < m.insts.size() ? m.insts[u0].ty : pending[u0 - m.insts.size()].ins.ty);
        if (u0_ty == ins.ty)
            return memo[v] = u0;
        // Look through inverse Bitcast(u0_ty, x) of matching target type.
        if (u0 < m.insts.size() && m.insts[u0].op == Op::Bitcast && m.insts[m.insts[u0].args[0]].ty == ins.ty)
            return memo[v] = m.insts[u0].args[0];
        IrInst bc{};
        bc.op = Op::Bitcast;
        bc.ty = ins.ty;
        bc.args[0] = u0;
        bc.orig_pc = ins.orig_pc;
        return memo[v] = make_pending(bc);
    }

    if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
        if (b1_implies_pred_under_mask(mask_E, active_b1, ins.args[0])) {
            const ValueId r = eval_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                pending_phis, depth + 1);
            return memo[v] = r;
        }
        // Check if negated predicate is implied (e.g. LNot(p) where active_b1 => p, or disjoint MaskLaneBit).
        if (b1_implies_not_pred_under_mask(mask_E, active_b1, ins.args[0])) {
            const ValueId r = eval_under_active(ins.args[2], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                pending_phis, depth + 1);
            return memo[v] = r;
        }
        // Otherwise, if cond and both arms are active-lane uniform, materialize Select.
        const ValueId uc =
            eval_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo, pending_phis, depth + 1);
        const ValueId ut =
            eval_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo, pending_phis, depth + 1);
        const ValueId uf =
            eval_under_active(ins.args[2], mask_E, active_b1, use_blk, use_id, pending, memo, pending_phis, depth + 1);
        if (!uc || !ut || !uf)
            return 0;
        IrInst sel{};
        sel.op = Op::Select;
        sel.ty = ins.ty;
        sel.args[0] = uc;
        sel.args[1] = ut;
        sel.args[2] = uf;
        sel.orig_pc = ins.orig_pc;
        return memo[v] = make_pending(sel);
    }

    if (ins.op == Op::MaskLaneBit) {
        const ValueId r = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        return memo[v] = r;
    }

    // Loop-carrier Phi of `lane_select(active, W_val, old)` (e.g. wordIndex / rem_mask in 21022, 23435, 24623).
    // Sound when `mask_E` dominates `H` and every incoming value simplifies directly (without creating ops in
    // `use_blk`) to an existing wave-uniform value dominating the corresponding predecessor block!
    if (ins.op == Op::Phi && depth <= 2 && pending_phis.empty() && (ins.ty == Ty::U32 || ins.ty == Ty::F32)) {
        const BlockId H = ins.block;
        if (!g.dominates(H, use_blk))
            return 0;
        if (mask_E && !value_dominates_block(mask_E, H))
            return 0;
        if (active_b1 && !value_dominates_block(active_b1, H))
            return 0;
        if (ins.extra.empty())
            return 0;

        // Every incoming edge must simplify directly (through Copy/Bitcast/LaneSelect under mask_E) to an existing
        // wave-uniform value dominating that predecessor!
        std::vector<ValueId> in_vals;
        in_vals.reserve(ins.extra.size() / 2);
        bool all_u32_bitcast = (ins.ty == Ty::F32);
        std::vector<ValueId> in_u32;
        in_u32.reserve(ins.extra.size() / 2);

        bool ok = true;
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            ValueId iv = ins.extra[k];
            const BlockId pred = ins.extra[k + 1];
            int sdepth = 0;
            while (iv && ++sdepth <= 8) {
                iv = strip_copy(m, iv);
                const IrInst& ii = m.insts[iv];
                if (ii.scope >= Scope::ConsoleWave)
                    break;
                if ((ii.op == Op::LaneSelect || ii.op == Op::Select) &&
                    b1_implies_pred_under_mask(mask_E, active_b1, ii.args[0])) {
                    iv = ii.args[1];
                    continue;
                }
                break;
            }
            if (!iv || m.insts[iv].scope < Scope::ConsoleWave || !value_dominates_block(iv, pred) ||
                m.insts[iv].ty != ins.ty) {
                ok = false;
                break;
            }
            in_vals.push_back(iv);
            if (all_u32_bitcast) {
                const IrInst& ii = m.insts[iv];
                if (ii.op == Op::Bitcast && ii.args[0] && m.insts[ii.args[0]].ty == Ty::U32 &&
                    m.insts[ii.args[0]].scope >= Scope::ConsoleWave && value_dominates_block(ii.args[0], pred)) {
                    in_u32.push_back(ii.args[0]);
                } else {
                    all_u32_bitcast = false;
                }
            }
        }
        if (ok) {
            // Check that H's control-flow predecessors are not divergent: if H is a 2-pred loop header, verify its
            // back-edge branch is wave-uniform (or H itself is entered under wave-uniform control flow).
            // Conservatively require all predecessor terminators of H to have Scope >= ConsoleWave (always true for
            // scalar loops and uniform diamonds before un-scalarization!).
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const BlockId pred = ins.extra[k + 1];
                const ValueId pt = m.blocks[pred].term;
                if (pt && m.insts[pt].op == Op::CondBranch && m.insts[m.insts[pt].args[0]].scope < Scope::ConsoleWave) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            IrInst phi{};
            phi.op = Op::Phi;
            phi.ty = all_u32_bitcast ? Ty::U32 : ins.ty;
            phi.scope = Scope::ConsoleWave;
            phi.orig_pc = ins.orig_pc;
            phi.extra.reserve(ins.extra.size());
            for (size_t k = 0; k < in_vals.size(); k++) {
                phi.extra.push_back(all_u32_bitcast ? in_u32[k] : in_vals[k]);
                phi.extra.push_back(ins.extra[2 * k + 1]);
            }
            // Encode phi placeholder as a special sentinel (UINT32_MAX - idx).
            const ValueId ph = ValueId(0xffffff00u + pending_phis.size());
            pending_phis.push_back({H, std::move(phi)});
            if (all_u32_bitcast) {
                IrInst bc{};
                bc.op = Op::Bitcast;
                bc.ty = Ty::F32;
                bc.args[0] = ph;
                bc.orig_pc = ins.orig_pc;
                return memo[v] = make_pending(bc);
            }
            return memo[v] = ph;
        }
        return 0;
    }

    if (is_pure_alu_op(ins.op) && ins.extra.empty() && ins.ty != Ty::Tuple && ins.ty != Ty::Mask &&
        ins.ty != Ty::Void) {
        IrInst clone = ins;
        clone.flags &= ~(IF_Dead | IF_PerLane | IF_HalfLocal);
        bool any_arg = false;
        for (int k = 0; k < 4; k++) {
            if (!ins.args[k])
                continue;
            any_arg = true;
            const ValueId ua = eval_under_active(ins.args[k], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                 pending_phis, depth + 1);
            if (!ua)
                return 0;
            clone.args[k] = ua;
        }
        if (!any_arg)
            return 0;
        return memo[v] = make_pending(clone);
    }

    return 0;
}

ValueId Unscalarizer::eval_mask_bit_under_active(ValueId M, ValueId mask_E, ValueId active_b1, BlockId use_blk,
                                                 ValueId use_id, std::vector<PendingOp>& pending,
                                                 std::unordered_map<ValueId, ValueId>& memo,
                                                 std::vector<std::pair<BlockId, IrInst>>& pending_phis, int depth) {
    if (!M || depth > kMaxDepth)
        return 0;
    M = strip_copy(m, M);
    const ValueId mkey = M | 0x80000000u;
    if (auto it = memo.find(mkey); it != memo.end())
        return it->second;
    memo[mkey] = 0;
    if (mask_sub_mask_asked(mask_E, M))
        return memo[mkey] = m.cbool(true);
    bool cm = false;
    if (m.is_const_mask(M, cm))
        return memo[mkey] = m.cbool(cm);

    auto make_pending = [&](IrInst ni) -> ValueId {
        const ValueId ph = ValueId(m.insts.size() + pending.size());
        ni.scope = Scope::ConsoleWave;
        pending.push_back({std::move(ni), ph});
        return ph;
    };

    const IrInst& ins = m.insts[M];
    switch (ins.op) {
    case Op::MaskFromLane:
        return memo[mkey] = eval_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                              pending_phis, depth + 1);
    case Op::MaskAnd: {
        const ValueId a = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        const ValueId b = eval_mask_bit_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!a || !b)
            return 0;
        bool ca = false, cb = false;
        if (m.is_const_bool(a, ca))
            return memo[mkey] = ca ? b : m.cbool(false);
        if (m.is_const_bool(b, cb))
            return memo[mkey] = cb ? a : m.cbool(false);
        IrInst land{};
        land.op = Op::LAnd;
        land.ty = Ty::B1;
        land.args[0] = a;
        land.args[1] = b;
        land.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(land);
    }
    case Op::MaskOr: {
        const ValueId a = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        const ValueId b = eval_mask_bit_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!a || !b)
            return 0;
        bool ca = false, cb = false;
        if (m.is_const_bool(a, ca))
            return memo[mkey] = ca ? m.cbool(true) : b;
        if (m.is_const_bool(b, cb))
            return memo[mkey] = cb ? m.cbool(true) : a;
        IrInst lor{};
        lor.op = Op::LOr;
        lor.ty = Ty::B1;
        lor.args[0] = a;
        lor.args[1] = b;
        lor.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(lor);
    }
    case Op::MaskAndN2: {
        const ValueId a = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        const ValueId b = eval_mask_bit_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!a || !b)
            return 0;
        bool ca = false, cb = false;
        if (m.is_const_bool(a, ca) && !ca)
            return memo[mkey] = m.cbool(false);
        if (m.is_const_bool(b, cb))
            return memo[mkey] = cb ? m.cbool(false) : a;
        IrInst nb{};
        nb.op = Op::LNot;
        nb.ty = Ty::B1;
        nb.args[0] = b;
        nb.orig_pc = ins.orig_pc;
        const ValueId nb_id = make_pending(nb);
        if (m.is_const_bool(a, ca) && ca)
            return memo[mkey] = nb_id;
        IrInst land{};
        land.op = Op::LAnd;
        land.ty = Ty::B1;
        land.args[0] = a;
        land.args[1] = nb_id;
        land.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(land);
    }
    case Op::MaskXor: {
        const ValueId a = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        const ValueId b = eval_mask_bit_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!a || !b)
            return 0;
        bool ca = false, cb = false;
        if (m.is_const_bool(b, cb)) {
            if (!cb)
                return memo[mkey] = a;
            IrInst na{};
            na.op = Op::LNot;
            na.ty = Ty::B1;
            na.args[0] = a;
            na.orig_pc = ins.orig_pc;
            return memo[mkey] = make_pending(na);
        }
        if (m.is_const_bool(a, ca)) {
            if (!ca)
                return memo[mkey] = b;
            IrInst nb{};
            nb.op = Op::LNot;
            nb.ty = Ty::B1;
            nb.args[0] = b;
            nb.orig_pc = ins.orig_pc;
            return memo[mkey] = make_pending(nb);
        }
        IrInst lx{};
        lx.op = Op::LXor;
        lx.ty = Ty::B1;
        lx.args[0] = a;
        lx.args[1] = b;
        lx.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(lx);
    }
    case Op::MaskNot: {
        const ValueId a = eval_mask_bit_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!a)
            return 0;
        bool ca = false;
        if (m.is_const_bool(a, ca))
            return memo[mkey] = m.cbool(!ca);
        IrInst na{};
        na.op = Op::LNot;
        na.ty = Ty::B1;
        na.args[0] = a;
        na.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(na);
    }
    case Op::MaskSelect: {
        const ValueId c =
            eval_under_active(ins.args[0], mask_E, active_b1, use_blk, use_id, pending, memo, pending_phis, depth + 1);
        const ValueId t = eval_mask_bit_under_active(ins.args[1], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        const ValueId f = eval_mask_bit_under_active(ins.args[2], mask_E, active_b1, use_blk, use_id, pending, memo,
                                                     pending_phis, depth + 1);
        if (!c || !t || !f)
            return 0;
        bool ct = false, cf = false;
        if (m.is_const_bool(t, ct) && m.is_const_bool(f, cf)) {
            if (ct == cf)
                return memo[mkey] = m.cbool(ct);
            if (ct && !cf)
                return memo[mkey] = c;
            IrInst nc{};
            nc.op = Op::LNot;
            nc.ty = Ty::B1;
            nc.args[0] = c;
            nc.orig_pc = ins.orig_pc;
            return memo[mkey] = make_pending(nc);
        }
        IrInst sel{};
        sel.op = Op::Select;
        sel.ty = Ty::B1;
        sel.args[0] = c;
        sel.args[1] = t;
        sel.args[2] = f;
        sel.orig_pc = ins.orig_pc;
        return memo[mkey] = make_pending(sel);
    }
    default:
        return 0;
    }
}

ValueId Unscalarizer::commit_pending(BlockId blk, ValueId before_id, const std::vector<PendingOp>& pending,
                                     const std::vector<std::pair<BlockId, IrInst>>& pending_phis,
                                     ValueId root_placeholder) {
    const size_t base = m.insts.size();
    std::vector<ValueId> phi_ids;
    phi_ids.reserve(pending_phis.size());
    for (const auto& [hb, pins] : pending_phis) {
        IrInst copy = pins;
        copy.block = hb;
        const ValueId pid = ValueId(m.insts.size());
        m.insts.push_back(std::move(copy));
        m.blocks[hb].phis.push_back(pid);
        phi_ids.push_back(pid);
    }

    std::vector<ValueId> op_ids;
    op_ids.reserve(pending.size());
    auto resolve = [&](ValueId v) -> ValueId {
        if (v >= 0xffffff00u)
            return phi_ids[v - 0xffffff00u];
        if (v >= base && v < base + pending.size())
            return op_ids[v - base];
        return v;
    };

    for (size_t i = 0; i < pending.size(); i++) {
        IrInst ni = pending[i].ins;
        ni.block = blk;
        for (ValueId& a : ni.args)
            if (a)
                a = resolve(a);
        for (ValueId& a : ni.extra)
            if (a)
                a = resolve(a);
        const ValueId nid = ValueId(m.insts.size());
        m.insts.push_back(std::move(ni));
        op_ids.push_back(nid);
    }

    if (!op_ids.empty()) {
        auto& body = m.blocks[blk].body;
        auto it = std::find(body.begin(), body.end(), before_id);
        body.insert(it, op_ids.begin(), op_ids.end());
    }
    return resolve(root_placeholder);
}

// Recover the same incoming value on every edge when the lanes to be balloted missed a predicated write.
// Backedges can carry an older execution of the select. Its predicate and retained value must strictly
// dominate the join so their definitions still denote the same iteration at the comparison.
ValueId Unscalarizer::phi_value_on_lanes(ValueId v, ValueId active) const {
    const IrInst& phi = m.insts[v];
    if (phi.op != Op::Phi)
        return v;
    ValueId common = 0;
    for (size_t k = 0; k < phi.extra.size(); k += 2) {
        ValueId value = phi.extra[k];
        const IrInst& in = m.insts[value];
        if (in.op == Op::LaneSelect || in.op == Op::Select) {
            const ValueId cond = in.args[0];
            if (m.insts[cond].block != phi.block && value_dominates_block(cond, phi.block) &&
                pred::b1_disjoint(m, active, cond))
                value = in.args[2];
        }
        if ((common && common != value) || m.insts[value].block == phi.block ||
            !value_dominates_block(value, phi.block))
            return v;
        common = value;
    }
    return common ? common : v;
}

bool Unscalarizer::run_mask_and_popcnt_simplify(PassStats* st) {
    bool has_candidate = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::MaskFromLane || ins.op == Op::MaskXor || ins.op == Op::ReadLane ||
                ins.op == Op::MaskPopCount) {
                has_candidate = true;
                break;
            }
        }
        if (has_candidate)
            break;
    }
    if (!has_candidate)
        return false;

    bool any_changed = false;
    rebuild_tables();

    // 0A. Bit-exact mask algebraic simplification:
    //   MaskXor(MaskAnd(X, E), E) -> MaskAndN2(E, X)   (exact on all 64 bits: (X & E) ^ E === E & ~X).
    //   ReadLane(v, MaskFirstOne(E)) -> ReadFirstLane(v, E) when E is proven non-empty (and outside-zero in pixel).
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::MaskXor) {
                const ValueId a0 = strip_copy(m, ins.args[0]);
                const ValueId a1 = strip_copy(m, ins.args[1]);
                auto match_and_e = [&](ValueId cand_and, ValueId e) -> ValueId {
                    if (!cand_and || m.insts[cand_and].op != Op::MaskAnd)
                        return 0;
                    const ValueId p = strip_copy(m, m.insts[cand_and].args[0]);
                    const ValueId q = strip_copy(m, m.insts[cand_and].args[1]);
                    if (p == e)
                        return m.insts[cand_and].args[1];
                    if (q == e)
                        return m.insts[cand_and].args[0];
                    return 0;
                };
                if (const ValueId x = match_and_e(a0, a1)) {
                    ins.op = Op::MaskAndN2;
                    ins.args[0] = ins.args[1];
                    ins.args[1] = x;
                    any_changed = true;
                } else if (const ValueId x = match_and_e(a1, a0)) {
                    ins.op = Op::MaskAndN2;
                    ins.args[0] = ins.args[0];
                    ins.args[1] = x;
                    any_changed = true;
                }
            } else if (ins.op == Op::MaskFromLane && m.shell_returns.empty() && m.outlined.empty()) {
                // Only the masked comparison is observable. Shell writebacks and outlined returns are outside users[].
                const IrInst& lane = m.insts[ins.args[0]];
                if (lane.op != Op::LAnd)
                    continue;
                for (int arg = 0; arg < 2; ++arg) {
                    const ValueId cid = lane.args[arg];
                    IrInst& cmp = m.insts[cid];
                    if ((cmp.op != Op::ICmp && cmp.op != Op::FCmp) || users[cid].size() != 1 || cmp.block != lane.block)
                        continue;
                    for (int j = 0; j < 2; ++j) {
                        const ValueId prev = cmp.args[j];
                        const ValueId value = phi_value_on_lanes(prev, lane.args[1 - arg]);
                        if (value != prev) {
                            cmp.args[j] = value;
                            cmp.scope = Scope::Thread;
                            cmp.fp_proof = 0;
                            any_changed = true;
                        }
                    }
                }
            } else if (ins.op == Op::ReadLane) {
                const ValueId lane = strip_copy_bitcast(m, ins.args[1]);
                if (lane && m.insts[lane].op == Op::MaskFirstOne) {
                    const ValueId E = strip_copy(m, m.insts[lane].args[0]);
                    if (E && value_dominates_inst(E, id) && is_known_nonzero(b, E) &&
                        (m.stage != Stage::pixel || m.compute_shell)) {
                        ins.op = Op::ReadFirstLane;
                        ins.args[1] = E;
                        any_changed = true;
                    }
                }
            }
        }
    }

    // 0B. Dead-count MaskPopCount(M) compared against 0 -> MaskAny(M) / LNot(MaskAny(M)).
    // Exact for every 32-bit / 64-bit mask M (including pixel quad outside bits): popcnt(M) in [0, W] is non-zero
    // iff at least one bit of M is set. Unlocks LaneForm/half_form ShownBranches, lane_only_mask, and fused_ballot.
    {
        std::vector<ValueId> rep(m.insts.size(), 0);
        bool cmp_changed = false;
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            const std::vector<ValueId> body_snap = m.blocks[b].body;
            for (ValueId id : body_snap) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::ICmp)
                    continue;
                uint32_t c0 = 1;
                ValueId other = 0;
                bool pc_lhs = false;
                if (m.is_const32(ins.args[1], c0) && c0 == 0) {
                    other = ins.args[0];
                    pc_lhs = true;
                } else if (m.is_const32(ins.args[0], c0) && c0 == 0) {
                    other = ins.args[1];
                    pc_lhs = false;
                } else {
                    continue;
                }
                const ValueId pc = strip_copy_bitcast(m, other);
                if (!pc || m.insts[pc].op != Op::MaskPopCount)
                    continue;
                const ValueId M = strip_copy(m, m.insts[pc].args[0]);
                if (!M || !value_dominates_inst(M, id))
                    continue;
                const CmpPred pr = CmpPred(ins.sub & 0xfu);
                int want_nz = -1; // 1 = MaskAny(M), 0 = !MaskAny(M)
                if (pr == CmpPred::NE)
                    want_nz = 1;
                else if (pr == CmpPred::EQ)
                    want_nz = 0;
                else if (pr == CmpPred::GT && pc_lhs)
                    want_nz = 1;
                else if (pr == CmpPred::LT && !pc_lhs)
                    want_nz = 1;
                else if (pr == CmpPred::LE && pc_lhs)
                    want_nz = 0;
                else if (pr == CmpPred::GE && !pc_lhs)
                    want_nz = 0;
                else
                    continue;

                IrInst ma{};
                ma.op = Op::MaskAny;
                ma.ty = Ty::B1;
                ma.scope = Scope::ConsoleWave;
                ma.block = b;
                ma.args[0] = M;
                ma.orig_pc = ins.orig_pc;
                const ValueId ma_id = ValueId(m.insts.size());
                m.insts.push_back(ma);

                ValueId repl = ma_id;
                std::vector<ValueId> ins_ids{ma_id};
                if (want_nz == 0) {
                    IrInst ln{};
                    ln.op = Op::LNot;
                    ln.ty = Ty::B1;
                    ln.scope = Scope::ConsoleWave;
                    ln.block = b;
                    ln.args[0] = ma_id;
                    ln.orig_pc = ins.orig_pc;
                    const ValueId ln_id = ValueId(m.insts.size());
                    m.insts.push_back(ln);
                    ins_ids.push_back(ln_id);
                    repl = ln_id;
                }
                auto& bd = m.blocks[b].body;
                bd.insert(std::find(bd.begin(), bd.end(), id), ins_ids.begin(), ins_ids.end());
                rep.resize(m.insts.size(), 0);
                rep[id] = repl;
                m.insts[id].flags |= IF_Dead;
                cmp_changed = true;
                any_changed = true;
                if (st)
                    st->unscalarized_mask_any++;
                inst_pos.resize(m.insts.size(), 0);
                is_entry_val.resize(m.insts.size(), 0);
                uint32_t pos = 1;
                for (ValueId bid : bd)
                    inst_pos[bid] = pos++;
            }
        }
        if (cmp_changed)
            apply_replacements(rep);
    }

    return any_changed;
}

bool Unscalarizer::run_active_lane_collapse(PassStats* st) {
    bool any_changed = false;
    for (int round = 0; round < 4; round++) {
        rebuild_tables();
        std::vector<ValueId> rep(m.insts.size(), 0);
        bool round_changed = false;
        round_answers_.clear();
        round_open_ = true; // until this round's replacements: no instruction a question walks changes

        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            // Snapshot body IDs since commit_pending may insert instructions into m.blocks[b].body.
            const std::vector<ValueId> body_snap = m.blocks[b].body;
            const std::vector<ValueId> nz_masks = dominating_nonzero_masks(b);

            for (ValueId id : body_snap) {
                if (m.insts[id].flags & IF_Dead)
                    continue;
                const Op op = m.insts[id].op;

                // 1A. Active-lane-uniform ReadFirstLane(src, exec_mask)
                if (op == Op::ReadFirstLane) {
                    const ValueId src = m.insts[id].args[0];
                    const ValueId exec_m = m.insts[id].args[1];
                    if (!src || !exec_m || !is_known_nonzero(b, exec_m))
                        continue;
                    const ValueId active_b1 = mask_to_b1(exec_m);
                    std::vector<PendingOp> pending;
                    std::unordered_map<ValueId, ValueId> memo;
                    std::vector<std::pair<BlockId, IrInst>> pending_phis;
                    ValueId u = eval_under_active(src, exec_m, active_b1, b, id, pending, memo, pending_phis, 0);
                    if (!u)
                        continue;
                    const ValueId real_u = commit_pending(b, id, pending, pending_phis, u);
                    // Ensure result is U32 (ReadFirstLane always produces U32).
                    ValueId final_u = real_u;
                    if (m.insts[final_u].ty != Ty::U32) {
                        if (m.insts[final_u].op == Op::Bitcast && m.insts[m.insts[final_u].args[0]].ty == Ty::U32) {
                            final_u = m.insts[final_u].args[0];
                        } else {
                            IrInst bc{};
                            bc.op = Op::Bitcast;
                            bc.ty = Ty::U32;
                            bc.block = b;
                            bc.args[0] = final_u;
                            bc.scope = Scope::ConsoleWave;
                            bc.orig_pc = m.insts[id].orig_pc;
                            const ValueId bcid = ValueId(m.insts.size());
                            m.insts.push_back(bc);
                            auto& bd = m.blocks[b].body;
                            bd.insert(std::find(bd.begin(), bd.end(), id), bcid);
                            final_u = bcid;
                        }
                    }
                    rep.resize(m.insts.size(), 0);
                    rep[id] = final_u;
                    m.insts[id].flags |= IF_Dead;
                    round_changed = true;
                    any_changed = true;
                    if (st)
                        st->unscalarized_rfl++;
                    // Refresh inst_pos / is_entry_val for any newly added instructions in this block.
                    inst_pos.resize(m.insts.size(), 0);
                    is_entry_val.resize(m.insts.size(), 0);
                    uint32_t pos = 1;
                    for (ValueId bid : m.blocks[b].body)
                        inst_pos[bid] = pos++;
                    continue;
                }

                // 1B. Active-lane-uniform MaskAny(M)
                if (op == Op::MaskAny) {
                    const ValueId M = strip_copy(m, m.insts[id].args[0]);
                    bool cm = false;
                    if (!M || m.is_const_mask(M, cm))
                        continue;
                    ValueId found_u = 0;
                    std::vector<PendingOp> pending;
                    std::vector<std::pair<BlockId, IrInst>> pending_phis;

                    auto try_mask_base = [&](ValueId E) -> bool {
                        if (!E || !mask_sub_mask_asked(M, E))
                            return false;
                        if (m.stage == Stage::pixel && !mask_outside_zero(m, E))
                            return false;
                        pending.clear();
                        pending_phis.clear();
                        std::unordered_map<ValueId, ValueId> memo;
                        const ValueId eb1 = mask_to_b1(E);
                        const ValueId u = eval_mask_bit_under_active(M, E, eb1, b, id, pending, memo, pending_phis, 0);
                        if (u) {
                            found_u = u;
                            return true;
                        }
                        return false;
                    };
                    for (ValueId E : nz_masks) {
                        if (try_mask_base(E))
                            break;
                    }
                    // Also check non-empty outer masks extracted directly from M (e.g. MaskWqm(Entry) or Phi(Mask)).
                    if (!found_u) {
                        std::vector<ValueId> extra_E;
                        const IrInst& mi = m.insts[M];
                        if (mi.op == Op::MaskAnd) {
                            extra_E.push_back(mi.args[0]);
                            extra_E.push_back(mi.args[1]);
                        } else if (mi.op == Op::MaskAndN2) {
                            extra_E.push_back(mi.args[0]);
                        } else if (mi.op == Op::MaskFromLane) {
                            const ValueId lb = strip_copy(m, mi.args[0]);
                            if (lb && m.insts[lb].op == Op::LAnd) {
                                for (int k = 0; k < 2; k++) {
                                    const ValueId ak = strip_copy(m, m.insts[lb].args[k]);
                                    if (ak && m.insts[ak].op == Op::MaskLaneBit)
                                        extra_E.push_back(m.insts[ak].args[0]);
                                }
                            }
                        }
                        for (ValueId E : extra_E) {
                            if (E && is_known_nonzero(b, E) && try_mask_base(E))
                                break;
                        }
                    }
                    if (!found_u)
                        continue;
                    const ValueId real_u = commit_pending(b, id, pending, pending_phis, found_u);
                    rep.resize(m.insts.size(), 0);
                    rep[id] = real_u;
                    m.insts[id].flags |= IF_Dead;
                    round_changed = true;
                    any_changed = true;
                    if (st)
                        st->unscalarized_mask_any++;
                    inst_pos.resize(m.insts.size(), 0);
                    is_entry_val.resize(m.insts.size(), 0);
                    uint32_t pos = 1;
                    for (ValueId bid : m.blocks[b].body)
                        inst_pos[bid] = pos++;
                }
            }
        }

        round_open_ = false;
        if (!round_changed)
            break;
        apply_replacements(rep);
    }
    return any_changed;
}

// Recognize an idempotent wave/quad reduction rooted at `root_id` (ReadLane(..., 0) or ReadFirstLane(..., mask_all1)).

void Unscalarizer::apply_replacements(const std::vector<ValueId>& rep) {
    auto fix = [&](ValueId v) {
        for (uint32_t guard = 0; v && v < rep.size() && rep[v] && rep[v] != v && guard < 64; guard++)
            v = rep[v];
        return v;
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            a = fix(a);
        for (ValueId& a : ins.extra)
            a = fix(a);
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        if (B.term)
            fix_inst(B.term);
    }
    for (ShellReturnState& sr : m.shell_returns) {
        sr.exec = fix(sr.exec);
        sr.scc = fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            v = fix(v);
    }
}

bool Unscalarizer::run(PassStats* st) {
    bool changed = false;
    // 0. General bit-exact mask/popcount/ff1 canonicalization (MaskPopCount==0 -> MaskAny, non-empty
    //    ReadLane(v, MaskFirstOne(E)) -> ReadFirstLane(v, E), single-use MaskAny ballot-fusion).
    if (run_mask_and_popcnt_simplify(st))
        changed = true;
    // 1. Active-lane-uniform ReadFirstLane & MaskAny collapse (all stages).
    if (run_active_lane_collapse(st))
        changed = true;
    // 2. Pixel quad-uniform idempotent reduction elimination (Pattern 2B: min/max/or from quad-aligned FragCoord).
    if (run_pixel_quad_reduction_elim(st)) {
        changed = true;
        // Re-run active-lane collapse once in case new scalar Phis/conditions opened up.
        run_active_lane_collapse(st);
    }
    // 3. General wave/quad OR-reduction + bit-walk loop un-scalarization & invariant bit-test folding (Pattern 2A).
    if (run_bitwalk_unscalarize(st))
        changed = true;
    return changed;
}

} // namespace xlat::ir::unscalar_detail

namespace xlat::ir {

bool pass_unscalarize(IrModule& m, const Cfg& g, const PassOptions& /*opts*/, PassStats* st) {
    return unscalar_detail::Unscalarizer(m, g).run(st);
}

} // namespace xlat::ir
