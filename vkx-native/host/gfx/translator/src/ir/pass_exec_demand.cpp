// Global backward predicated demand least-fixpoint (Step 1c of pass_exec_rbw).
#include "pass_exec_rbw_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

bool run_exec_rbw_bwd_demand(IrModule& m, const Cfg& g, PassStats* st, bool protect_lockstep, bool has_lane_select,
                             bool has_phi, const std::vector<uint32_t>& inst_pos,
                             const std::vector<std::vector<ValueId>>& known_true,
                             const std::vector<std::vector<ValueId>>& merge_mask_any, bool exec_sload_lor_demand,
                             bool diet_opt, ExecBwdDemand* out_demand) {
    if (diet_opt)
        exec_sload_lor_demand = true;
    const uint8_t kMaxWidens = diet_opt ? 24u : 8u;
    const bool reducible = (g.irreducible_edges == 0);
    auto is_known_true = [&](BlockId b, ValueId v) -> bool { return is_known_true_in_block(m, known_true, b, v); };
    auto mask_known_nonzero = [&](BlockId b, ValueId mask) -> bool {
        return mask_known_nonzero_in_block(m, known_true, b, mask);
    };
    if ((!out_demand && !has_lane_select) || !has_phi || !reducible)
        return false;
    const size_t ni = m.insts.size();
    enum DemandKind : uint8_t { D_Dead = 0, D_Pred = 1, D_All = 2 };
    std::vector<uint8_t> dk(ni, D_Dead);
    std::vector<ValueId> dp(ni, 0);
    std::vector<uint8_t> prot_demand(ni, 0);
    std::vector<uint8_t> pred_widens(ni, 0);
    std::vector<uint8_t> in_q(ni, 0);
    std::vector<ValueId> work;
    work.reserve(ni / 4 + 64);

    // Map Ty::Mask ValueId -> dominating Ty::B1 MaskLaneBit(M) (prefer earliest in RPO) for zero-allocation
    // predicate extraction across MaskAndN2 / Ty::Mask Phi edges.
    std::unordered_map<ValueId, ValueId> mask_to_b1;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::MaskLaneBit && ins.args[0]) {
                const ValueId mv = strip_copy(m, ins.args[0]);
                mask_to_b1.try_emplace(mv, id);
            }
        }
    }
    auto is_mask_pred = [&](ValueId v) -> bool { return v && v < ni && m.insts[v].ty == Ty::Mask; };
    auto mask_as_b1 = [&](ValueId mv) -> ValueId {
        mv = strip_copy(m, mv);
        if (!mv || mv >= ni)
            return 0;
        bool cm = false;
        if (m.is_const_mask(mv, cm))
            return cm ? 0 : m.cbool(false);
        const IrInst& mi = m.insts[mv];
        if (mi.op == Op::MaskFromLane && mi.args[0])
            return strip_copy(m, mi.args[0]);
        if (auto it = mask_to_b1.find(mv); it != mask_to_b1.end())
            return it->second;
        // When no live MaskLaneBit wrapper exists (e.g. swept by an earlier pass), represent the demand directly by the
        // live Ty::Mask value (denoting its per-lane bit).
        return !(mi.flags & IF_Dead) ? mv : 0;
    };

    pred::ImpState deep_st;
    auto mask_imp_mask = [&](ValueId sub, ValueId sup) -> bool {
        if (mask_implies(m, sub, sup))
            return true;
        deep_st.budget = 2048;
        deep_st.active.clear();
        deep_st.min_dep = SIZE_MAX;
        return pred::mask_sub_mask_impl(m, sub, sup, 0, deep_st);
    };
    auto b1_imp_mask = [&](ValueId b, ValueId mv) -> bool {
        if (is_mask_pred(b))
            return mask_imp_mask(b, mv);
        int fb = 64;
        if (pred::b1_implies_mask_fast(m, b, mv, fb, 0))
            return true;
        deep_st.budget = 2048;
        deep_st.active.clear();
        deep_st.min_dep = SIZE_MAX;
        return pred::b1_imp_mask_impl(m, b, mv, 0, deep_st);
    };
    auto mask_bit_imp_b1 = [&](ValueId mv, ValueId b) -> bool {
        if (is_mask_pred(b))
            return mask_imp_mask(mv, b);
        if (mask_bit_implies_pred(m, mv, b))
            return true;
        deep_st.budget = 2048;
        deep_st.active.clear();
        deep_st.min_dep = SIZE_MAX;
        return pred::mask_imp_b1_impl(m, mv, b, 0, deep_st);
    };
    auto b1_imp = [&](ValueId a, ValueId b) -> bool {
        const bool am = is_mask_pred(a), bm = is_mask_pred(b);
        if (am && bm)
            return mask_imp_mask(a, b);
        if (am)
            return mask_bit_imp_b1(a, b);
        if (bm)
            return b1_imp_mask(a, b);
        if (pred_implies(m, a, b))
            return true;
        deep_st.budget = 2048;
        deep_st.active.clear();
        deep_st.min_dep = SIZE_MAX;
        return pred::b1_imp_b1_impl(m, a, b, 0, deep_st);
    };
    auto b1_disj_impl = [&](auto&& self, ValueId a, ValueId b, int d) -> bool {
        if (!a || !b || d > 6)
            return false;
        a = strip_copy(m, a);
        b = strip_copy(m, b);
        const bool am = is_mask_pred(a), bm = is_mask_pred(b);
        if (am && bm) {
            deep_st.budget = 2048;
            deep_st.active.clear();
            deep_st.min_dep = SIZE_MAX;
            return pred::mask_disjoint_mask_impl(m, a, b, 0, deep_st);
        }
        if (am) {
            deep_st.budget = 2048;
            deep_st.active.clear();
            deep_st.min_dep = SIZE_MAX;
            return pred::mask_imp_not_b1_impl(m, a, b, 0, deep_st);
        }
        if (bm) {
            deep_st.budget = 2048;
            deep_st.active.clear();
            deep_st.min_dep = SIZE_MAX;
            return pred::b1_imp_not_mask_impl(m, a, b, 0, deep_st);
        }
        bool cb = false;
        if ((m.is_const_bool(a, cb) && !cb) || (m.is_const_bool(b, cb) && !cb))
            return true;
        if (const ValueId na = pred::peel_b1_not(m, a); na && b1_imp(b, na))
            return true;
        if (const ValueId nb = pred::peel_b1_not(m, b); nb && b1_imp(a, nb))
            return true;
        const IrInst& ai = m.insts[a];
        const IrInst& bi = m.insts[b];
        if (ai.op == Op::MaskLaneBit) {
            deep_st.budget = 2048;
            deep_st.active.clear();
            deep_st.min_dep = SIZE_MAX;
            if (pred::b1_imp_not_mask_impl(m, b, ai.args[0], 0, deep_st))
                return true;
        }
        if (bi.op == Op::MaskLaneBit) {
            deep_st.budget = 2048;
            deep_st.active.clear();
            deep_st.min_dep = SIZE_MAX;
            if (pred::b1_imp_not_mask_impl(m, a, bi.args[0], 0, deep_st))
                return true;
        }
        if (ai.op == Op::LAnd && (self(self, ai.args[0], b, d + 1) || self(self, ai.args[1], b, d + 1)))
            return true;
        if (bi.op == Op::LAnd && (self(self, a, bi.args[0], d + 1) || self(self, a, bi.args[1], d + 1)))
            return true;
        return false;
    };
    auto b1_disj = [&](ValueId a, ValueId b) -> bool {
        if (!is_mask_pred(a) && !is_mask_pred(b) && pred::b1_disjoint(m, a, b))
            return true;
        return b1_disj_impl(b1_disj_impl, a, b, 0);
    };

    // Check whether predicate `p` is valid at `tgt`:
    //  - For non-Phi `tgt`: `p` must dominate `tgt` (or be `MaskLaneBit(M)` with `M` dominating `tgt`).
    //  - For Phi `tgt` at `pb`: `p` must strictly dominate `pb`, OR be a B1 Phi at `pb`, OR be
    //    MaskLaneBit(mp) where `mp` is a Mask Phi at `pb` (evaluated in lockstep on every edge into `pb`).
    auto is_valid_pred_for = [&](ValueId p, ValueId tgt) -> bool {
        if (!p || p >= ni || (m.insts[p].flags & IF_Dead))
            return false;
        const IrInst& ti = m.insts[tgt];
        if (ti.op == Op::Phi) {
            const BlockId tb = ti.block;
            if (val_dom_block(m, g, inst_pos, p, tb, /*strict=*/true))
                return true;
            const IrInst& pi = m.insts[p];
            if (pi.op == Op::Phi && (pi.ty == Ty::B1 || pi.ty == Ty::Mask) && pi.block == tb)
                return true;
            if (pi.op == Op::MaskLaneBit && pi.args[0]) {
                const ValueId mv = strip_copy(m, pi.args[0]);
                if (mv && m.insts[mv].op == Op::Phi && m.insts[mv].ty == Ty::Mask && m.insts[mv].block == tb)
                    return true;
            }
            return false;
        }
        if (val_dom_inst(m, g, inst_pos, p, tgt))
            return true;
        const IrInst& pi = m.insts[p];
        if (pi.op == Op::MaskLaneBit && pi.args[0]) {
            const ValueId mv = strip_copy(m, pi.args[0]);
            if (mv && val_dom_inst(m, g, inst_pos, mv, tgt))
                return true;
        }
        return false;
    };

    // Walk LAnd / (opt-in LOr / Select) / MaskAnd / MaskAndN2 / MaskFromLane / monotone Phi ancestors to find a
    // dominating superset predicate `p'` (`p => p'`). Under `exec_sload_lor_demand`, deduplicate with `walk_seen`
    // and track `exact` per entry so monotone-implication paths skip redundant `b1_imp` calls and preserve
    // multi-step Phi precision, calling `b1_imp` only for nodes reached through `LOr` / `Select`.
    std::vector<uint32_t> walk_seen(exec_sload_lor_demand ? ni : 0, 0);
    uint32_t walk_epoch = 0;

    // Project predicate `p` to a sound superset `p'` (`p => p'`) valid at `tgt`, or 0 (= D_All).
    auto project_pred = [&](ValueId p, ValueId tgt) -> ValueId {
        p = strip_copy(m, p);
        if (!p || p >= ni)
            return 0;
        bool cb = false;
        if (m.is_const_bool(p, cb))
            return cb ? 0 : p; // ConstBool(true) == D_All
        if (is_valid_pred_for(p, tgt))
            return p;
        const IrInst& ti = m.insts[tgt];
        if (ti.op == Op::LaneSelect && ti.args[0] && b1_imp(p, ti.args[0]) && is_valid_pred_for(ti.args[0], tgt))
            return strip_copy(m, ti.args[0]);
        if (!exec_sload_lor_demand) {
            ValueId stk[24];
            int sp = 0;
            stk[sp++] = p;
            int steps = 0;
            while (sp > 0 && ++steps <= 24) {
                const ValueId cur = strip_copy(m, stk[--sp]);
                if (!cur || cur >= ni)
                    continue;
                if (is_valid_pred_for(cur, tgt))
                    return cur;
                const IrInst& ci = m.insts[cur];
                if (ci.op == Op::LAnd) {
                    if (sp < 23 && ci.args[0])
                        stk[sp++] = ci.args[0];
                    if (sp < 23 && ci.args[1])
                        stk[sp++] = ci.args[1];
                } else if (ci.op == Op::Phi && ci.ty == Ty::B1 && !ci.extra.empty()) {
                    for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                        const ValueId arm = strip_copy(m, ci.extra[k]);
                        if (arm && arm != cur && val_dom_block(m, g, inst_pos, arm, ci.block, /*strict=*/true) &&
                            b1_imp(cur, arm) && sp < 23)
                            stk[sp++] = arm;
                    }
                } else if ((ci.op == Op::MaskLaneBit && ci.args[0]) || ci.ty == Ty::Mask) {
                    const ValueId mv = ci.ty == Ty::Mask ? cur : strip_copy(m, ci.args[0]);
                    const IrInst& mi = m.insts[mv];
                    if (mi.op == Op::MaskFromLane && mi.args[0] && sp < 23) {
                        stk[sp++] = mi.args[0];
                    } else if (mi.op == Op::MaskAnd) {
                        if (ValueId b0 = mask_as_b1(mi.args[0]); b0 && sp < 23)
                            stk[sp++] = b0;
                        if (ValueId b1 = mask_as_b1(mi.args[1]); b1 && sp < 23)
                            stk[sp++] = b1;
                    } else if (mi.op == Op::MaskAndN2) {
                        if (ValueId b0 = mask_as_b1(mi.args[0]); b0 && sp < 23)
                            stk[sp++] = b0;
                    } else if (mi.op == Op::Phi && mi.ty == Ty::Mask && !mi.extra.empty()) {
                        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
                            const ValueId ma = strip_copy(m, mi.extra[k]);
                            if (ma && ma != mv && val_dom_block(m, g, inst_pos, ma, mi.block, /*strict=*/true)) {
                                if (ValueId ba = mask_as_b1(ma); ba && b1_imp(cur, ba) && sp < 23)
                                    stk[sp++] = ba;
                            }
                        }
                    }
                }
            }
            return 0;
        }
        walk_epoch += 2u;
        if (walk_epoch < 2u) {
            std::fill(walk_seen.begin(), walk_seen.end(), 0);
            walk_epoch = 2u;
        }
        struct WalkItem {
            ValueId v;
            bool exact;
        };
        WalkItem stk[96];
        int sp = 0;
        auto push = [&](ValueId v, bool exact) {
            v = strip_copy(m, v);
            if (!v || v >= ni || sp >= 96)
                return;
            const uint32_t tag = walk_epoch | (exact ? 1u : 0u);
            if (walk_seen[v] >= tag)
                return;
            walk_seen[v] = tag;
            stk[sp++] = {v, exact};
        };
        push(p, true);
        int steps = 0;
        while (sp > 0 && ++steps <= 96) {
            const WalkItem it = stk[--sp];
            const ValueId cur = it.v;
            if (is_valid_pred_for(cur, tgt) && (it.exact || b1_imp(p, cur)))
                return cur;
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::LAnd) {
                push(ci.args[0], it.exact);
                push(ci.args[1], it.exact);
            } else if (ci.op == Op::LOr) {
                // Non-monotone step: both arms may imply a common dominating ancestor; b1_imp(p, cur) verifies.
                push(ci.args[0], false);
                push(ci.args[1], false);
            } else if (ci.op == Op::Select && ci.ty == Ty::B1) {
                push(ci.args[1], false);
                push(ci.args[2], false);
            } else if (ci.op == Op::Phi && ci.ty == Ty::B1 && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                    const ValueId arm = strip_copy(m, ci.extra[k]);
                    if (arm && arm != cur && val_dom_block(m, g, inst_pos, arm, ci.block, /*strict=*/true) &&
                        b1_imp(cur, arm))
                        push(arm, it.exact);
                }
            } else if ((ci.op == Op::MaskLaneBit && ci.args[0]) || ci.ty == Ty::Mask) {
                const ValueId mv = ci.ty == Ty::Mask ? cur : strip_copy(m, ci.args[0]);
                const IrInst& mi = m.insts[mv];
                if (mi.op == Op::MaskFromLane && mi.args[0]) {
                    push(mi.args[0], it.exact);
                } else if (mi.op == Op::MaskAnd) {
                    if (ValueId b0 = mask_as_b1(mi.args[0]))
                        push(b0, it.exact);
                    if (ValueId b1 = mask_as_b1(mi.args[1]))
                        push(b1, it.exact);
                } else if (mi.op == Op::MaskAndN2) {
                    if (ValueId b0 = mask_as_b1(mi.args[0]))
                        push(b0, it.exact);
                } else if (mi.op == Op::Phi && mi.ty == Ty::Mask && !mi.extra.empty()) {
                    for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
                        const ValueId ma = strip_copy(m, mi.extra[k]);
                        if (ma && ma != mv && val_dom_block(m, g, inst_pos, ma, mi.block, /*strict=*/true)) {
                            if (ValueId ba = mask_as_b1(ma); ba && b1_imp(cur, ba))
                                push(ba, it.exact);
                        }
                    }
                }
            }
        }
        return 0;
    };

    // Find a dominating superset `w` of both `p1` and `p2` valid at `v`, or 0 (= D_All).
    auto join_preds = [&](ValueId v, ValueId p1, ValueId p2) -> ValueId {
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::LaneSelect && vi.args[0] && b1_imp(p1, vi.args[0]) && b1_imp(p2, vi.args[0]) &&
            is_valid_pred_for(vi.args[0], v))
            return strip_copy(m, vi.args[0]);
        if (!exec_sload_lor_demand) {
            ValueId stk[24];
            int sp = 0;
            stk[sp++] = p1;
            int steps = 0;
            while (sp > 0 && ++steps <= 24) {
                const ValueId cur = strip_copy(m, stk[--sp]);
                if (!cur || cur >= ni)
                    continue;
                if (cur != p1 && is_valid_pred_for(cur, v) && b1_imp(p2, cur))
                    return cur;
                const IrInst& ci = m.insts[cur];
                if (ci.op == Op::LAnd) {
                    if (sp < 23 && ci.args[0])
                        stk[sp++] = ci.args[0];
                    if (sp < 23 && ci.args[1])
                        stk[sp++] = ci.args[1];
                } else if (ci.op == Op::Phi && ci.ty == Ty::B1 && !ci.extra.empty()) {
                    for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                        const ValueId arm = strip_copy(m, ci.extra[k]);
                        if (arm && arm != cur && val_dom_block(m, g, inst_pos, arm, ci.block, /*strict=*/true) &&
                            b1_imp(cur, arm) && sp < 23)
                            stk[sp++] = arm;
                    }
                } else if ((ci.op == Op::MaskLaneBit && ci.args[0]) || ci.ty == Ty::Mask) {
                    const ValueId mv = ci.ty == Ty::Mask ? cur : strip_copy(m, ci.args[0]);
                    const IrInst& mi = m.insts[mv];
                    if (mi.op == Op::MaskFromLane && mi.args[0] && sp < 23) {
                        stk[sp++] = mi.args[0];
                    } else if (mi.op == Op::MaskAnd) {
                        if (ValueId b0 = mask_as_b1(mi.args[0]); b0 && sp < 23)
                            stk[sp++] = b0;
                        if (ValueId b1 = mask_as_b1(mi.args[1]); b1 && sp < 23)
                            stk[sp++] = b1;
                    } else if (mi.op == Op::MaskAndN2) {
                        if (ValueId b0 = mask_as_b1(mi.args[0]); b0 && sp < 23)
                            stk[sp++] = b0;
                    } else if (mi.op == Op::Phi && mi.ty == Ty::Mask && !mi.extra.empty()) {
                        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
                            const ValueId ma = strip_copy(m, mi.extra[k]);
                            if (ma && ma != mv && val_dom_block(m, g, inst_pos, ma, mi.block, /*strict=*/true)) {
                                if (ValueId ba = mask_as_b1(ma); ba && b1_imp(cur, ba) && sp < 23)
                                    stk[sp++] = ba;
                            }
                        }
                    }
                }
            }
            return 0;
        }
        walk_epoch += 2u;
        if (walk_epoch < 2u) {
            std::fill(walk_seen.begin(), walk_seen.end(), 0);
            walk_epoch = 2u;
        }
        struct WalkItem {
            ValueId v;
            bool exact;
        };
        WalkItem stk[96];
        int sp = 0;
        auto push = [&](ValueId x, bool exact) {
            x = strip_copy(m, x);
            if (!x || x >= ni || sp >= 96)
                return;
            const uint32_t tag = walk_epoch | (exact ? 1u : 0u);
            if (walk_seen[x] >= tag)
                return;
            walk_seen[x] = tag;
            stk[sp++] = {x, exact};
        };
        push(p1, true);
        int steps = 0;
        while (sp > 0 && ++steps <= 96) {
            const WalkItem it = stk[--sp];
            const ValueId cur = it.v;
            if (cur != p1 && is_valid_pred_for(cur, v) && (it.exact || b1_imp(p1, cur)) && b1_imp(p2, cur))
                return cur;
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::LAnd) {
                push(ci.args[0], it.exact);
                push(ci.args[1], it.exact);
            } else if (ci.op == Op::LOr) {
                push(ci.args[0], false);
                push(ci.args[1], false);
            } else if (ci.op == Op::Select && ci.ty == Ty::B1) {
                push(ci.args[1], false);
                push(ci.args[2], false);
            } else if (ci.op == Op::Phi && ci.ty == Ty::B1 && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                    const ValueId arm = strip_copy(m, ci.extra[k]);
                    if (arm && arm != cur && val_dom_block(m, g, inst_pos, arm, ci.block, /*strict=*/true) &&
                        b1_imp(cur, arm))
                        push(arm, it.exact);
                }
            } else if ((ci.op == Op::MaskLaneBit && ci.args[0]) || ci.ty == Ty::Mask) {
                const ValueId mv = ci.ty == Ty::Mask ? cur : strip_copy(m, ci.args[0]);
                const IrInst& mi = m.insts[mv];
                if (mi.op == Op::MaskFromLane && mi.args[0]) {
                    push(mi.args[0], it.exact);
                } else if (mi.op == Op::MaskAnd) {
                    if (ValueId b0 = mask_as_b1(mi.args[0]))
                        push(b0, it.exact);
                    if (ValueId b1 = mask_as_b1(mi.args[1]))
                        push(b1, it.exact);
                } else if (mi.op == Op::MaskAndN2) {
                    if (ValueId b0 = mask_as_b1(mi.args[0]))
                        push(b0, it.exact);
                } else if (mi.op == Op::Phi && mi.ty == Ty::Mask && !mi.extra.empty()) {
                    for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
                        const ValueId ma = strip_copy(m, mi.extra[k]);
                        if (ma && ma != mv && val_dom_block(m, g, inst_pos, ma, mi.block, /*strict=*/true)) {
                            if (ValueId ba = mask_as_b1(ma); ba && b1_imp(cur, ba))
                                push(ba, it.exact);
                        }
                    }
                }
            }
        }
        return 0;
    };

    auto demand = [&](ValueId v, uint8_t kind, ValueId p) {
        if (!v || v >= ni || (m.insts[v].flags & IF_Dead) || kind == D_Dead || dk[v] == D_All)
            return;
        if (kind == D_Pred) {
            if (dk[v] == D_Pred && dp[v] == p)
                return;
            p = project_pred(p, v);
            if (!p) {
                kind = D_All;
            } else {
                bool cb = false;
                if (m.is_const_bool(p, cb)) {
                    if (!cb)
                        return; // ConstBool(false) -> D_Dead
                    kind = D_All;
                    p = 0;
                }
            }
        } else {
            p = 0;
        }
        bool changed = false;
        if (dk[v] == D_Dead) {
            dk[v] = kind;
            dp[v] = p;
            changed = true;
        } else if (kind == D_All) {
            dk[v] = D_All;
            dp[v] = 0;
            changed = true;
        } else if (dp[v] != p) {
            if (b1_imp(p, dp[v])) {
                return; // Already covered by dp[v]
            } else if (pred_widens[v] < kMaxWidens && b1_imp(dp[v], p)) {
                dp[v] = p;
                pred_widens[v]++;
                changed = true;
            } else if (pred_widens[v] < kMaxWidens) {
                if (ValueId w = join_preds(v, dp[v], p)) {
                    dp[v] = w;
                    pred_widens[v]++;
                    changed = true;
                } else {
                    dk[v] = D_All;
                    dp[v] = 0;
                    changed = true;
                }
            } else {
                dk[v] = D_All;
                dp[v] = 0;
                changed = true;
            }
        }
        if (changed && !in_q[v]) {
            in_q[v] = 1;
            work.push_back(v);
        }
    };
    auto demand_prot = [&](ValueId v) {
        if (!v || v >= ni || (m.insts[v].flags & IF_Dead))
            return;
        bool push = false;
        if (!prot_demand[v]) {
            prot_demand[v] = 1;
            push = true;
        }
        if (dk[v] != D_All) {
            dk[v] = D_All;
            dp[v] = 0;
            push = true;
        }
        if (push && !in_q[v]) {
            in_q[v] = 1;
            work.push_back(v);
        }
    };

    // Given demand (dku, dpu) on `LaneSelect(ueb, nv, ov)` or `Select(ueb, nv, ov)`, find a tighter predicate
    // `r` such that `(d && !ueb) => r` for `ov`, or return 0 to fall back to (dku, dpu).
    auto narrow_and_not = [&](uint8_t dku, ValueId dpu, ValueId ueb, ValueId ov) -> ValueId {
        ueb = strip_copy(m, ueb);
        if (!ueb || ueb >= ni)
            return 0;
        // 1. If ueb = LNot(x): (d && !(!x)) => x.
        if (ValueId x = pred::peel_b1_not(m, ueb))
            return x;
        // 2. If ueb = MaskLaneBit(MaskAndN2(A, B)) and (d => lane_bit(A)): (d && !(A && !B)) => B.
        const IrInst& ui = m.insts[ueb];
        if (ui.op == Op::MaskLaneBit && ui.args[0]) {
            const IrInst& mi = m.insts[strip_copy(m, ui.args[0])];
            if (mi.op == Op::MaskAndN2 && mi.args[0] && mi.args[1]) {
                bool all_a = false;
                const bool d_imp_a =
                    (dku == D_Pred && b1_imp_mask(dpu, mi.args[0])) || (m.is_const_mask(mi.args[0], all_a) && all_a);
                if (d_imp_a) {
                    if (ValueId eb_b = mask_as_b1(mi.args[1]))
                        return eb_b;
                }
            }
        }
        // 3. If ueb = LAnd(a, LNot(x)) (or symmetric) and (d => a): (d && !(a && !x)) => x.
        if (ui.op == Op::LAnd && dku == D_Pred) {
            if (ValueId x = pred::peel_b1_not(m, ui.args[1]); x && b1_imp(dpu, ui.args[0]))
                return x;
            if (ValueId x = pred::peel_b1_not(m, ui.args[0]); x && b1_imp(dpu, ui.args[1]))
                return x;
        }
        // 4. If ov is LaneSelect(eb1, ...) and d => (eb1 || ueb): ov is only observed on eb1.
        const IrInst& ovi = m.insts[strip_copy(m, ov)];
        if (ovi.op == Op::LaneSelect && ovi.args[0]) {
            bool all_true = false;
            ValueId w = try_widen_or(m, ovi.args[0], ueb, all_true);
            if (all_true || (dku == D_Pred && w && b1_imp(dpu, w)))
                return strip_copy(m, ovi.args[0]);
        }
        return 0;
    };

    auto demand_all_ops = [&](const IrInst& ins) {
        for (int k = 0; k < 4; k++)
            if (ins.args[k])
                demand(ins.args[k], D_All, 0);
        const size_t step = ins.op == Op::Phi ? 2 : 1;
        for (size_t k = 0; k < ins.extra.size(); k += step)
            if (ins.extra[k])
                demand(ins.extra[k], D_All, 0);
    };

    // Under diet_opt (post-wave-mode, !protect_lockstep): a pure per-lane SESE diamond (`cbr.1 cond`, 1- or 2-arm
    // merging at J with no side effects, cross-lane ops, barriers, or per-lane memory accesses inside its arms, and
    // no values escaping except via Phis at J) only observes `cond` on the lanes where at least one Phi at J is
    // demanded. Seeding its terminator with D_All would otherwise poison upstream outer-exec LaneSelects.
    std::vector<uint8_t> pure_perlane_term;
    std::unordered_map<ValueId, std::vector<ValueId>> phi_to_pure_conds;
    if (diet_opt && !protect_lockstep && m.shell_returns.empty() && m.regions.empty() && m.outlined.empty()) {
        constexpr BlockId kNoBlk = ~BlockId(0);
        const size_t nb = m.blocks.size();
        pure_perlane_term.assign(nb, 0);
        // Track whether each value is used outside its own block by anything other than a Phi at a specific block.
        std::vector<uint8_t> val_escapes_nonphi(ni, 0);
        std::vector<BlockId> val_phi_use_blk(ni, kNoBlk);
        auto note_use = [&](ValueId u, BlockId ub, bool is_phi) {
            if (!u || u >= ni)
                return;
            const BlockId db = m.insts[u].block;
            if (db == ub)
                return;
            if (!is_phi) {
                val_escapes_nonphi[u] = 1;
            } else if (val_phi_use_blk[u] == kNoBlk) {
                val_phi_use_blk[u] = ub;
            } else if (val_phi_use_blk[u] != ub) {
                val_escapes_nonphi[u] = 1;
            }
        };
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                const IrInst& pi = m.insts[pid];
                if (pi.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                    note_use(pi.extra[k], b, true);
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (int k = 0; k < 4; k++)
                    note_use(ins.args[k], b, false);
                for (ValueId v : ins.extra)
                    note_use(v, b, false);
            }
            if (B.term) {
                const IrInst& ti = m.insts[B.term];
                for (int k = 0; k < 4; k++)
                    note_use(ti.args[k], b, false);
                for (ValueId v : ti.extra)
                    note_use(v, b, false);
            }
        }
        auto arm_is_pure = [&](BlockId x, BlockId b, BlockId J) -> bool {
            if (x >= nb || m.blocks[x].dead || x == b || x == J)
                return false;
            const IrBlock& X = m.blocks[x];
            if (!X.phis.empty())
                return false;
            if (X.preds.size() != 1 || X.preds[0] != b)
                return false;
            if (X.succs.size() != 1 || X.succs[0] != J || g.is_back(x, J))
                return false;
            if (X.term && m.insts[X.term].op != Op::Branch)
                return false;
            for (ValueId id : X.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                const bool safe_unif_load =
                    ins.op == Op::UboLoad || (ins.op == Op::SBufferLoad && ins.scope != Scope::Thread);
                if (!is_pure_op(ins.op) && !safe_unif_load)
                    return false;
                if (is_cross_lane_op(ins))
                    return false;
                if (val_escapes_nonphi[id] || (val_phi_use_blk[id] != kNoBlk && val_phi_use_blk[id] != J))
                    return false;
            }
            return true;
        };
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead || !B.term || B.succs.size() != 2)
                continue;
            const IrInst& ti = m.insts[B.term];
            if (ti.op != Op::CondBranch || !(ti.flags & IF_PerLane) || !ti.args[0])
                continue;
            const BlockId s0 = B.succs[0], s1 = B.succs[1];
            if (s0 == s1 || g.is_back(b, s0) || g.is_back(b, s1))
                continue;
            BlockId J = kNoBlk;
            if (arm_is_pure(s0, b, s1))
                J = s1;
            else if (arm_is_pure(s1, b, s0))
                J = s0;
            else if (s0 < nb && s1 < nb && m.blocks[s0].succs.size() == 1 && m.blocks[s1].succs.size() == 1 &&
                     m.blocks[s0].succs[0] == m.blocks[s1].succs[0]) {
                const BlockId cand = m.blocks[s0].succs[0];
                if (arm_is_pure(s0, b, cand) && arm_is_pure(s1, b, cand))
                    J = cand;
            }
            if (J == kNoBlk || J >= nb || m.blocks[J].dead)
                continue;
            pure_perlane_term[b] = 1;
            for (ValueId pid : m.blocks[J].phis)
                if (!(m.insts[pid].flags & IF_Dead))
                    phi_to_pure_conds[pid].push_back(ti.args[0]);
        }
    }

    // Seed roots: terminators, side-effecting ops, shell_returns, regions, outlined.
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        if (B.term && (pure_perlane_term.empty() || !pure_perlane_term[b]))
            demand_all_ops(m.insts[B.term]);
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || is_pure_op(ins.op))
                continue;
            const bool pred_sload = exec_sload_lor_demand && ins.op == Op::SLoad && ins.args[3] != 0;
            if (is_cross_lane_op(ins) || ins.op == Op::SendMsg || (ins.op == Op::SLoad && !pred_sload) ||
                ins.op == Op::SBufferLoad || ins.op == Op::UboLoad || ins.op == Op::Barrier ||
                ins.op == Op::VertexFetch || ins.op == Op::SetRegMode || ins.op == Op::Call) {
                demand_all_ops(ins);
            } else if (ValueId ueb = pred_sload ? ins.args[3] : op_exec_b1(ins)) {
                // Predicated side effect / mem op: only active lanes (`ueb`) observe its operands.
                // Pure predicated loads remain non-pure roots (never deleted here); their operands are still only
                // observed on `ueb` lanes.
                demand(ueb, D_All, 0);
                for (int k = 0; k < 4; k++)
                    if (ins.args[k] && ins.args[k] != ueb)
                        demand(ins.args[k], D_Pred, ueb);
                for (ValueId v : ins.extra)
                    if (v && v != ueb)
                        demand(v, D_Pred, ueb);
            } else {
                demand_all_ops(ins);
            }
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        demand(sr.exec, D_All, 0);
        demand(sr.scc, D_All, 0);
        for (const auto& [r, v] : sr.regs)
            demand(v, D_All, 0);
    }
    for (const LockstepRegion& r : m.regions)
        demand(r.live_var, D_All, 0);
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            demand(rv, D_All, 0);

    // Fixpoint propagation.
    while (!work.empty()) {
        const ValueId u = work.back();
        work.pop_back();
        in_q[u] = 0;
        const IrInst& ui = m.insts[u];
        if ((ui.flags & IF_Dead) || is_hoisted_op(ui.op))
            continue;
        const uint8_t dku = dk[u];
        const ValueId dpu = dp[u];
        const bool is_prot = prot_demand[u] != 0;

        if (ui.op == Op::Phi) {
            if (!phi_to_pure_conds.empty()) {
                if (auto it = phi_to_pure_conds.find(u); it != phi_to_pure_conds.end()) {
                    for (ValueId bc : it->second)
                        demand(bc, dku, dpu);
                }
            }
            const BlockId pb = ui.block;
            // Before Pass_Lockstep / choose_wave_mode, protect all live Phi chains (including tail-merged
            // MaskAny joins and loop exits) so LaneForm (Independent) and HalfForm (WorkgroupLockstep) keep
            // intact agrees_off_mask / uniform_over proofs; dead Phi cycles (dk == D_Dead) are still broken.
            const bool prot =
                protect_lockstep || is_prot || (pb < merge_mask_any.size() && !merge_mask_any[pb].empty());
            if (prot) {
                for (size_t k = 0; k + 1 < ui.extra.size(); k += 2)
                    demand_prot(ui.extra[k]);
                continue;
            }
            // Check if dpu is a same-block B1 Phi or MaskLaneBit(same-block Mask Phi) at `pb`.
            ValueId same_b1_phi = 0;
            ValueId same_mask_phi = 0;
            if (dku == D_Pred && dpu) {
                const IrInst& dpi = m.insts[dpu];
                if (dpi.op == Op::Phi && dpi.ty == Ty::B1 && dpi.block == pb)
                    same_b1_phi = dpu;
                else if (dpi.op == Op::Phi && dpi.ty == Ty::Mask && dpi.block == pb)
                    same_mask_phi = dpu;
                else if (dpi.op == Op::MaskLaneBit && dpi.args[0]) {
                    const ValueId mv = strip_copy(m, dpi.args[0]);
                    if (mv && m.insts[mv].op == Op::Phi && m.insts[mv].ty == Ty::Mask && m.insts[mv].block == pb)
                        same_mask_phi = mv;
                }
            }
            auto phi_arm_for = [&](ValueId phi_id, BlockId pr) -> ValueId {
                const IrInst& pi = m.insts[phi_id];
                for (size_t j = 0; j + 1 < pi.extra.size(); j += 2)
                    if (pi.extra[j + 1] == pr)
                        return pi.extra[j];
                return 0;
            };
            for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                const ValueId arm = ui.extra[k];
                const BlockId pr = ui.extra[k + 1];
                uint8_t ek = dku;
                ValueId ep = dpu;
                if (same_b1_phi) {
                    ep = phi_arm_for(same_b1_phi, pr);
                    ek = ep ? D_Pred : D_All;
                } else if (same_mask_phi) {
                    const ValueId ma = phi_arm_for(same_mask_phi, pr);
                    bool cm = false;
                    if (ma && m.is_const_mask(ma, cm)) {
                        if (!cm && !protect_lockstep)
                            continue; // ConstMask(0) -> edge dead
                        ek = D_All;
                        ep = 0;
                    } else if (ValueId b1a = ma ? mask_as_b1(ma) : 0) {
                        ek = D_Pred;
                        ep = b1a;
                    } else if (ma && arm && m.insts[strip_copy(m, arm)].op == Op::LaneSelect &&
                               m.insts[strip_copy(m, arm)].args[0] &&
                               mask_bit_imp_b1(ma, m.insts[strip_copy(m, arm)].args[0])) {
                        ek = D_Pred;
                        ep = strip_copy(m, m.insts[strip_copy(m, arm)].args[0]);
                    } else {
                        ek = D_All;
                        ep = 0;
                    }
                }
                if (ValueId zm = edge_zero_mask(m, pr, pb)) {
                    if (!protect_lockstep && ek == D_Pred && b1_imp_mask(ep, zm))
                        continue; // On edge pr->pb, zm==0 so ep==false on every lane
                    const IrInst& zmi = m.insts[strip_copy(m, zm)];
                    if (zmi.op == Op::MaskAndN2 && zmi.args[0] && zmi.args[1]) {
                        bool all_a = false;
                        const bool imp_a = (ek == D_Pred && b1_imp_mask(ep, zmi.args[0])) ||
                                           (m.is_const_mask(zmi.args[0], all_a) && all_a);
                        if (imp_a) {
                            if (ValueId eb_b = mask_as_b1(zmi.args[1])) {
                                ek = D_Pred;
                                ep = eb_b;
                            }
                        }
                    }
                }
                demand(arm, ek, ep);
            }
            continue;
        }
        if (ui.op == Op::ReadFirstLane) {
            demand(ui.args[1], D_All, 0);
            if (ui.args[0] && ui.args[1] && mask_known_nonzero(ui.block, ui.args[1])) {
                const IrInst& ai = m.insts[strip_copy(m, ui.args[0])];
                if (ai.op == Op::LaneSelect && ai.args[0] && mask_bit_implies_pred(m, ui.args[1], ai.args[0])) {
                    demand(ui.args[0], D_Pred, ai.args[0]);
                    continue;
                }
                if (diet_opt && !protect_lockstep) {
                    if (ValueId eb = mask_as_b1(ui.args[1])) {
                        demand(ui.args[0], D_Pred, eb);
                        continue;
                    }
                }
            }
            demand(ui.args[0], D_All, 0);
            continue;
        }
        if (ui.op == Op::MaskFromLane) {
            // Before choose_wave_mode / Pass_Lockstep, keep MaskFromLane inputs D_All so LaneForm / HalfForm
            // wave-mode proofs observe exact ballot predicates.
            if (protect_lockstep)
                demand(ui.args[0], D_All, 0);
            else
                demand(ui.args[0], dku, dpu);
            continue;
        }
        if (ui.op == Op::MaskSelect) {
            // Scalar wave-uniform selector must stay D_All; mask arms propagate lane-wise.
            demand(ui.args[0], D_All, 0);
            demand(ui.args[1], dku, dpu);
            demand(ui.args[2], dku, dpu);
            continue;
        }
        if (is_prot && (ui.op == Op::Copy || ui.op == Op::Bitcast)) {
            demand_prot(ui.args[0]);
            continue;
        }
        if (!protect_lockstep && (ui.op == Op::MaskAnd || ui.op == Op::MaskAndN2)) {
            // Bit `i` of MaskAnd(A, B) / MaskAndN2(A, B) is zero whenever bit `i` of `A` is zero, so `B`
            // (e.g. `MaskFromLane(cond)` from v_cmpx) is only observed on lanes where `lane_bit(A)` holds.
            const ValueId a0 = ui.args[0], a1 = ui.args[1];
            if (a0 && a1 && a0 != a1) {
                if (val_dom_inst(m, g, inst_pos, a0, a1)) {
                    demand(a0, dku, dpu);
                    if (ValueId eb0 = mask_as_b1(a0)) {
                        const ValueId p1 = (dku == D_Pred && b1_imp(dpu, eb0)) ? dpu : eb0;
                        demand(a1, D_Pred, p1);
                    } else {
                        demand(a1, dku, dpu);
                    }
                    continue;
                }
                if (ui.op == Op::MaskAnd && val_dom_inst(m, g, inst_pos, a1, a0)) {
                    demand(a1, dku, dpu);
                    if (ValueId eb1 = mask_as_b1(a1)) {
                        const ValueId p0 = (dku == D_Pred && b1_imp(dpu, eb1)) ? dpu : eb1;
                        demand(a0, D_Pred, p0);
                    } else {
                        demand(a0, dku, dpu);
                    }
                    continue;
                }
            }
            demand(a0, dku, dpu);
            demand(a1, dku, dpu);
            continue;
        }
        if (ui.op == Op::MaskLaneBit) {
            demand(ui.args[0], dku, dpu);
            continue;
        }
        if (is_cross_lane_op(ui) || ui.op == Op::MovRelRead || ui.op == Op::MovRelWrite || ui.op == Op::SendMsg ||
            (ui.op == Op::SLoad && !ui.args[3]) || ui.op == Op::SBufferLoad || ui.op == Op::UboLoad ||
            ui.op == Op::Barrier || ui.op == Op::VertexFetch || ui.op == Op::SetRegMode || ui.op == Op::Call) {
            demand_all_ops(ui);
            continue;
        }
        if (ui.op == Op::LaneSelect) {
            const ValueId ueb = ui.args[0];
            const ValueId nv = ui.args[1];
            const ValueId ov = ui.args[2];
            if (is_prot) {
                demand(ueb, D_All, 0);
                demand(nv, D_Pred, ueb);
                demand_prot(ov);
                continue;
            }
            if (is_known_true(ui.block, ueb)) {
                demand(nv, dku, dpu);
                continue;
            }
            if (dku == D_Pred && b1_imp(dpu, ueb)) {
                demand(nv, D_Pred, dpu);
                continue;
            }
            if (dku == D_Pred && b1_disj(dpu, ueb)) {
                demand(ov, D_Pred, dpu);
                continue;
            }
            demand(ueb, D_All, 0);
            const ValueId ov_narrow = narrow_and_not(dku, dpu, ueb, ov);
            if (dku == D_All) {
                demand(nv, D_Pred, ueb);
                demand(ov, ov_narrow ? D_Pred : D_All, ov_narrow);
            } else {
                demand(nv, D_Pred, b1_imp(ueb, dpu) ? ueb : dpu);
                demand(ov, D_Pred, ov_narrow ? ov_narrow : dpu);
            }
            continue;
        }
        if (ui.op == Op::Select) {
            const ValueId cond = ui.args[0];
            const ValueId tv = ui.args[1];
            const ValueId fv = ui.args[2];
            if (is_prot || protect_lockstep) {
                demand(cond, D_All, 0);
                demand(tv, D_Pred, cond);
                if (is_prot)
                    demand_prot(fv);
                else
                    demand(fv, dku, dpu);
                continue;
            }
            if (dku == D_Pred && b1_imp(dpu, cond)) {
                demand(tv, D_Pred, dpu);
                continue;
            }
            if (dku == D_Pred && b1_disj(dpu, cond)) {
                demand(fv, D_Pred, dpu);
                continue;
            }
            demand(cond, dku, dpu);
            const ValueId fv_narrow = narrow_and_not(dku, dpu, cond, fv);
            if (dku == D_All) {
                demand(tv, D_Pred, cond);
                demand(fv, fv_narrow ? D_Pred : D_All, fv_narrow);
            } else {
                demand(tv, D_Pred, b1_imp(cond, dpu) ? cond : dpu);
                demand(fv, D_Pred, fv_narrow ? fv_narrow : dpu);
            }
            continue;
        }
        if (!protect_lockstep && ui.op == Op::LAnd) {
            const ValueId a0 = ui.args[0], a1 = ui.args[1];
            // Asymmetric dominance-ordered narrowing: the dominating operand `dom` gets (dku, dpu) so it is exact
            // on `d`, and the dominated operand `sub` is only observed when `dom` (and `d`) holds.
            if (a0 && a1 && a0 != a1) {
                if (val_dom_inst(m, g, inst_pos, a0, a1)) {
                    demand(a0, dku, dpu);
                    demand(a1, D_Pred, (dku == D_Pred && b1_imp(dpu, a0)) ? dpu : a0);
                    continue;
                }
                if (val_dom_inst(m, g, inst_pos, a1, a0)) {
                    demand(a1, dku, dpu);
                    demand(a0, D_Pred, (dku == D_Pred && b1_imp(dpu, a1)) ? dpu : a1);
                    continue;
                }
            }
        }
        const bool pred_sload = exec_sload_lor_demand && ui.op == Op::SLoad && ui.args[3] != 0;
        if (is_predicated_effect_or_mem_op(ui.op) || pred_sload) {
            if (ValueId ueb = pred_sload ? ui.args[3] : op_exec_b1(ui)) {
                // When m.uses_getpc is true, SLoad's own-code check (`in_code(ak)`) reads the address even when !on,
                // so only narrow value demand to `ueb` when consumers already restrict observation to `ueb`.
                const bool d_within_ueb =
                    (dku == D_Pred && (exec_sload_lor_demand ? b1_imp(dpu, ueb)
                                                             : (is_mask_pred(dpu) ? mask_bit_imp_b1(dpu, ueb)
                                                                                  : pred_implies(m, dpu, ueb))));
                if (pred_sload && m.uses_getpc && !d_within_ueb) {
                    demand_all_ops(ui);
                    continue;
                }
                demand(ueb, D_All, 0);
                const ValueId op_p = d_within_ueb ? dpu : ueb;
                for (int k = 0; k < 4; k++)
                    if (ui.args[k] && ui.args[k] != ueb)
                        demand(ui.args[k], D_Pred, op_p);
                for (ValueId v : ui.extra)
                    if (v && v != ueb)
                        demand(v, D_Pred, op_p);
                continue;
            }
            demand_all_ops(ui);
            continue;
        }
        // Pure lane-wise op: propagate (dku, dpu) to all operands.
        for (int k = 0; k < 4; k++)
            if (ui.args[k])
                demand(ui.args[k], dku, dpu);
        for (ValueId v : ui.extra)
            if (v)
                demand(v, dku, dpu);
    }

    if (out_demand) {
        out_demand->dk = std::move(dk);
        out_demand->dp = std::move(dp);
        return false;
    }

    // Apply elisions proved by the backward fixpoint.
    std::vector<ValueId> rep(ni, 0);
    uint32_t bwd_elided = 0;
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || prot_demand[id])
                continue;
            if (ins.op == Op::LaneSelect) {
                const ValueId eb = ins.args[0];
                if (dk[id] == D_Dead || is_known_true(b, eb) || (dk[id] == D_Pred && b1_imp(dp[id], eb))) {
                    rep[id] = ins.args[1];
                    ins.flags |= IF_Dead;
                    bwd_elided++;
                    if (st)
                        st->lane_selects_elided++;
                } else if (dk[id] == D_Pred && b1_disj(dp[id], eb)) {
                    rep[id] = ins.args[2];
                    ins.flags |= IF_Dead;
                    bwd_elided++;
                    if (st)
                        st->lane_selects_elided++;
                }
            } else if (!protect_lockstep && ins.op == Op::Select) {
                const ValueId cond = ins.args[0];
                if (dk[id] == D_Pred && b1_imp(dp[id], cond)) {
                    rep[id] = ins.args[1];
                    ins.flags |= IF_Dead;
                    bwd_elided++;
                } else if (dk[id] == D_Pred && b1_disj(dp[id], cond)) {
                    rep[id] = ins.args[2];
                    ins.flags |= IF_Dead;
                    bwd_elided++;
                }
            }
        }
    }
    if (bwd_elided) {
        apply_replacements(m, rep);
        // Sweep newly dead Phis and pure ops so broken loop-carried Phi cycles disappear immediately.
        const std::vector<uint8_t> live_post = compute_live_insts(m);
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            std::vector<ValueId> kept_phis;
            kept_phis.reserve(B.phis.size());
            for (ValueId pid : B.phis) {
                if ((m.insts[pid].flags & IF_Dead) || !live_post[pid]) {
                    m.insts[pid].flags |= IF_Dead;
                } else {
                    kept_phis.push_back(pid);
                }
            }
            B.phis.swap(kept_phis);
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && !live_post[id] && is_pure_op(ins.op) && !is_hoisted_op(ins.op))
                    ins.flags |= IF_Dead;
            }
        }
        return true;
    }
    return false;
}

} // namespace xlat::ir::exec_rbw_detail
