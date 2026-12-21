// Candidate-test region accumulator and post-loop guard proofs for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Check if `v` traces back through Bitcast/Copy/LaneSelect(args[1]) to `target`.
bool peels_to_val(const IrModule& m, ValueId v, ValueId target) {
    v = strip_cast(m, v);
    target = strip_cast(m, target);
    for (int d = 0; d < 6 && v && v < m.insts.size(); ++d) {
        if (v == target)
            return true;
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::LaneSelect) {
            v = strip_cast(m, ins.args[1]);
            continue;
        }
        break;
    }
    return false;
}

// Check if `hit_tri_esc != 0` on `entry_exec` lanes strictly implies `guard` (so `!guard` on `entry_exec` lanes
// guarantees `hit_tri_esc == 0`, i.e., a pure miss where `tmax` never shrank during traversal).
bool guard_covers_all_hits(const IrModule& m, ValueId guard, ValueId entry_exec, ValueId hit_tri_esc) {
    if (!guard || !hit_tri_esc || guard >= m.insts.size())
        return false;
    auto is_hit_ne_zero = [&](auto&& self, ValueId c, int d) -> bool {
        if (d > 6)
            return false;
        c = unwrap_exec_land(m, c);
        if (!c || c >= m.insts.size() || m.insts[c].op != Op::ICmp || (m.insts[c].sub & 7u) != uint32_t(CmpPred::NE))
            return false;
        for (int s = 0; s < 2; ++s) {
            uint32_t c0 = 1;
            if (get_const_u32(m, m.insts[c].args[s], c0) && c0 == 0u) {
                const ValueId other = peel_lane_select_new(m, m.insts[c].args[1 - s]);
                if (peels_to_val(m, other, hit_tri_esc))
                    return true;
                if (other && other < m.insts.size() && m.insts[other].op == Op::Select) {
                    // `select(hit_ne_zero, nonzero, 0)` (e.g. CommittedStatus() != 0 where nonzero is const != 0
                    // or `select(_, const_nz1, const_nz2)`).
                    auto is_const_nonzero = [&](auto&& nz_self, ValueId v, int nd) -> bool {
                        v = peel_lane_select_new(m, v);
                        if (!v || v >= m.insts.size() || nd > 4)
                            return false;
                        uint32_t cv = 0;
                        if (get_const_u32(m, v, cv))
                            return cv != 0u;
                        if (m.insts[v].op == Op::Select)
                            return nz_self(nz_self, m.insts[v].args[1], nd + 1) &&
                                   nz_self(nz_self, m.insts[v].args[2], nd + 1);
                        return false;
                    };
                    uint32_t c_f = 1;
                    if (is_const_nonzero(is_const_nonzero, m.insts[other].args[1], 0) &&
                        get_const_u32(m, m.insts[other].args[2], c_f) && c_f == 0u &&
                        self(self, m.insts[other].args[0], d + 1))
                        return true;
                }
                if (other && other < m.insts.size() && m.insts[other].op == Op::Phi) {
                    for (size_t k = 0; k + 1 < m.insts[other].extra.size(); k += 2) {
                        if (peels_to_val(m, m.insts[other].extra[k], hit_tri_esc))
                            return true;
                    }
                }
            }
        }
        return false;
    };
    // Unwrap `land(entry_exec, inner)` (or `guard` directly) and check if any LOr leaf is `hit_tri != 0`.
    ValueId inner = guard;
    if (m.insts[inner].op == Op::LAnd) {
        if (entry_exec && b1_implies(m, entry_exec, m.insts[inner].args[0]))
            inner = m.insts[inner].args[1];
        else if (entry_exec && b1_implies(m, entry_exec, m.insts[inner].args[1]))
            inner = m.insts[inner].args[0];
    }
    std::vector<ValueId> leaves;
    collect_lor_leaves(m, inner, leaves);
    for (ValueId lf : leaves) {
        if (is_hit_ne_zero(is_hit_ne_zero, lf, 0))
            return true;
    }
    return false;
}

// Verify that `phi_val` (a loop-escaping value for a proven `min_t` accumulator) is ONLY used on active hit lanes
// via comparisons `< final_tmax` (`fcmp.1`) or `<= final_tmax` (`fcmp.3`) (or `+ eps < final_tmax` with finite eps>=0),
// and optionally arbitrarily on pure-miss lanes (where `hit_tri == 0`, so `tmax` never shrank and `min_t` is exact).
bool verify_min_t_postloop_guarded(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId esc_val,
                                   ValueId final_tmax_esc, ValueId entry_exec,
                                   const std::unordered_set<BlockId>& loop_body, const std::vector<BlockId>& def_blk,
                                   const std::unordered_set<ValueId>& meta_dead,
                                   std::unordered_set<ValueId>& out_guard_cmps,
                                   const std::unordered_set<ValueId>* paired_safe_phis,
                                   const std::unordered_set<ValueId>* proven_rq_min_t_phis, ValueId exit_hit_tri) {
    auto matches_tmax = [&](ValueId v, ValueId cur_tmax, ValueId ov_guard = 0) -> bool {
        v = strip_cast(m, v);
        cur_tmax = strip_cast(m, cur_tmax);
        if (v == cur_tmax)
            return true;
        if (v && v < m.insts.size() && m.insts[v].op == Op::LaneSelect) {
            if (strip_cast(m, m.insts[v].args[1]) == cur_tmax)
                return true;
            if (strip_cast(m, m.insts[v].args[2]) == cur_tmax) {
                uint32_t c0 = 1;
                if (get_const_f32_bits(m, m.insts[v].args[1], c0) && c0 == 0u)
                    return true;
                if (ov_guard && b1_implies(m, m.insts[v].args[0], ov_guard))
                    return true;
            }
        }
        return false;
    };

    struct MinTState {
        ValueId cur;
        ValueId cur_tmax;
        bool partial_ov;  // true after stepping through a partial LaneSelect(p, new_v, cur) overwrite
        ValueId ov_guard; // B1 predicate on which `cur` was already overwritten (never equals min_t)
        bool operator<(const MinTState& o) const {
            if (cur != o.cur)
                return cur < o.cur;
            if (cur_tmax != o.cur_tmax)
                return cur_tmax < o.cur_tmax;
            if (partial_ov != o.partial_ov)
                return partial_ov < o.partial_ov;
            return ov_guard < o.ov_guard;
        }
    };
    std::vector<MinTState> work{{esc_val, final_tmax_esc, false, 0}};
    std::set<MinTState> vis;
    bool saw_downstream_rq_min_t = false;
    bool saw_miss_only_use = false;
    while (!work.empty()) {
        auto [cur, cur_tmax, partial_ov, ov_guard] = work.back();
        work.pop_back();
        if (!vis.insert({cur, cur_tmax, partial_ov, ov_guard}).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || meta_dead.count(u))
                continue;
            if (paired_safe_phis && paired_safe_phis->count(u))
                continue;
            if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                continue;
            const IrInst& ui = m.insts[u];
            if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                work.push_back({u, cur_tmax, partial_ov, ov_guard});
                continue;
            }
            if (ov_guard && (is_lane_local_pure_alu(ui.op) || ui.op == Op::Select || ui.op == Op::LAnd) &&
                inactive_lanes_unobserved(m, users, u, ov_guard, meta_dead)) {
                continue;
            }
            if (ui.op == Op::FMin && !partial_ov) {
                // `fmin(min_t, final_tmax)` is 100% traversal-order invariant: candidates with t < final_tmax are
                // visited in every traversal order, and candidates with t >= final_tmax are absorbed by `final_tmax`.
                const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                if (matches_tmax(other, cur_tmax)) {
                    saw_miss_only_use = true;
                    continue;
                }
                return false;
            }
            if (ui.op == Op::FAdd && !partial_ov) {
                // `min_t + eps` (with finite eps >= 0) compared `< final_tmax` or `<= final_tmax` is strictly
                // tighter than `min_t <= final_tmax`, so still traversal-order invariant!
                const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                uint32_t bits = 0;
                if (get_const_f32_bits(m, other, bits) && (bits & 0x80000000u) == 0u &&
                    (bits & 0x7f800000u) != 0x7f800000u) {
                    std::vector<ValueId> fw{u};
                    std::unordered_set<ValueId> fvis;
                    bool all_cmp_ok = true;
                    bool saw_cmp = false;
                    while (!fw.empty() && all_cmp_ok) {
                        const ValueId fc = fw.back();
                        fw.pop_back();
                        if (!fvis.insert(fc).second)
                            continue;
                        for (ValueId cu : users[fc]) {
                            if (cu >= m.insts.size() || (m.insts[cu].flags & IF_Dead) || meta_dead.count(cu))
                                continue;
                            const IrInst& cui = m.insts[cu];
                            if (cui.op == Op::Copy || cui.op == Op::Bitcast) {
                                fw.push_back(cu);
                                continue;
                            }
                            if (cui.op == Op::LaneSelect) {
                                if (cui.args[2] == fc && cui.args[1] != fc &&
                                    (b1_implies(m, entry_exec, cui.args[0]) ||
                                     inactive_lanes_unobserved(m, users, cu, cui.args[0], meta_dead) ||
                                     only_dead_vgpr_carryover(m, users, cu, entry_exec, meta_dead, nullptr, nullptr,
                                                              nullptr, cui.args[0])))
                                    continue;
                                if (cui.args[1] == fc) {
                                    fw.push_back(cu);
                                    continue;
                                }
                            }
                            if (cui.op == Op::Phi && only_dead_vgpr_carryover(m, users, cu, entry_exec, meta_dead,
                                                                              nullptr, nullptr, nullptr, ov_guard))
                                continue;
                            const bool ok =
                                cui.op == Op::FCmp &&
                                ((cui.args[0] == fc &&
                                  (cui.sub == uint32_t(CmpPred::FL_LT) || cui.sub == uint32_t(CmpPred::FL_LE)) &&
                                  matches_tmax(cui.args[1], cur_tmax)) ||
                                 (cui.args[1] == fc &&
                                  (cui.sub == uint32_t(CmpPred::FL_GT) || cui.sub == uint32_t(CmpPred::FL_GE)) &&
                                  matches_tmax(cui.args[0], cur_tmax)));
                            if (ok) {
                                saw_cmp = true;
                                out_guard_cmps.insert(cu);
                                for (ValueId gu : users[cu]) {
                                    if (gu < m.insts.size() && !(m.insts[gu].flags & IF_Dead) &&
                                        m.insts[gu].op == Op::LAnd)
                                        out_guard_cmps.insert(gu);
                                }
                            } else {
                                all_cmp_ok = false;
                                break;
                            }
                        }
                    }
                    if (all_cmp_ok && saw_cmp)
                        continue;
                }
                return false;
            }
            if (ui.op == Op::LaneSelect) {
                if (ui.args[2] == cur && ui.args[1] != cur) {
                    const ValueId comb_u = ov_guard ? complement_union_guard(m, ov_guard, ui.args[0]) : 0;
                    const ValueId eff_g = comb_u ? comb_u : ui.args[0];
                    if (b1_implies(m, entry_exec, eff_g) || inactive_lanes_unobserved(m, users, u, eff_g, meta_dead) ||
                        only_dead_vgpr_carryover(m, users, u, entry_exec, meta_dead, nullptr, nullptr, nullptr, eff_g))
                        continue;
                    if (exit_hit_tri && guard_covers_all_hits(m, eff_g, entry_exec, exit_hit_tri)) {
                        saw_miss_only_use = true;
                        continue;
                    }
                    // Downstream already-rewritten candidate RayQuery's `done_blk` select:
                    // `done_min_t = lane_select(far_exec, acc_rq_phi, cur)`.
                    if (!partial_ov && proven_rq_min_t_phis && proven_rq_min_t_phis->count(strip_cast(m, ui.args[1]))) {
                        saw_downstream_rq_min_t = true;
                        ValueId next_tmax = cur_tmax;
                        const BlockId db = def_blk[u];
                        if (db != UINT32_MAX) {
                            for (ValueId sid : m.blocks[db].body) {
                                const IrInst& si = m.insts[sid];
                                if (!(si.flags & IF_Dead) && si.op == Op::LaneSelect && si.args[0] == ui.args[0] &&
                                    matches_tmax(si.args[2], cur_tmax)) {
                                    next_tmax = sid;
                                    break;
                                }
                            }
                        }
                        work.push_back({u, next_tmax, false, 0});
                        continue;
                    }
                    // Partial overwrite on a sub-predicate (e.g. inside hit branch before final hit-wide overwrite):
                    // follow `u` with `partial_ov=true` to verify all remaining hit lanes are overwritten.
                    work.push_back({u, cur_tmax, true, eff_g});
                    continue;
                }
                if (ui.args[1] == cur) {
                    if (ov_guard && b1_implies(m, ui.args[0], ov_guard))
                        continue;
                    work.push_back({u, cur_tmax, partial_ov, ov_guard});
                    continue;
                }
                return false;
            }
            if (ui.op == Op::Phi) {
                if (!partial_ov && proven_rq_min_t_phis && proven_rq_min_t_phis->count(u)) {
                    saw_downstream_rq_min_t = true;
                    continue;
                }
                const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                const ValueId comb_ov = (dg && ov_guard) ? complement_union_guard(m, ov_guard, dg) : 0;
                const ValueId ng =
                    comb_ov ? comb_ov
                            : ((dg && ov_guard && b1_implies(m, dg, ov_guard)) ? ov_guard : (dg ? dg : ov_guard));
                if ((ng && entry_exec && b1_implies(m, entry_exec, ng)) ||
                    only_dead_vgpr_carryover(m, users, u, entry_exec, meta_dead, nullptr, nullptr, nullptr, ng))
                    continue;
                if (ng && exit_hit_tri && guard_covers_all_hits(m, ng, entry_exec, exit_hit_tri)) {
                    saw_miss_only_use = true;
                    continue;
                }
                // Check if `u` (e.g. a merge Phi before a miss-only block) is ONLY ever observed on pure-miss lanes
                // (`miss_g = land(entry_exec, lnot(H))` where `guard_covers_all_hits(H)` holds).
                if (exit_hit_tri) {
                    auto is_miss_guard = [&](ValueId g) -> bool {
                        if (!g || g >= m.insts.size() || m.insts[g].op != Op::LAnd)
                            return false;
                        for (int s = 0; s < 2; ++s) {
                            const ValueId neg = m.insts[g].args[s];
                            if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot &&
                                guard_covers_all_hits(m, m.insts[neg].args[0], entry_exec, exit_hit_tri))
                                return true;
                        }
                        return false;
                    };
                    // Collect candidate miss guards from direct/1-hop Select/LaneSelect/LAnd users of `u`.
                    ValueId found_miss_g = 0;
                    std::vector<ValueId> mw{u};
                    std::unordered_set<ValueId> mvis;
                    for (int st = 0; !mw.empty() && !found_miss_g && st < 32; ++st) {
                        const ValueId mc = mw.back();
                        mw.pop_back();
                        if (!mvis.insert(mc).second)
                            continue;
                        for (ValueId mu : users[mc]) {
                            if (mu >= m.insts.size() || (m.insts[mu].flags & IF_Dead) || meta_dead.count(mu))
                                continue;
                            const IrInst& mui = m.insts[mu];
                            if (mui.op == Op::LaneSelect && is_miss_guard(mui.args[0])) {
                                found_miss_g = mui.args[0];
                                break;
                            }
                            if (mui.op == Op::LAnd) {
                                if (is_miss_guard(mui.args[0])) {
                                    found_miss_g = mui.args[0];
                                    break;
                                }
                                if (is_miss_guard(mui.args[1])) {
                                    found_miss_g = mui.args[1];
                                    break;
                                }
                            }
                            if (mui.op == Op::Bitcast || mui.op == Op::Copy || mui.op == Op::FCmp ||
                                mui.op == Op::Select)
                                mw.push_back(mu);
                        }
                    }
                    if (found_miss_g && inactive_lanes_unobserved(m, users, u, found_miss_g, meta_dead)) {
                        saw_miss_only_use = true;
                        continue;
                    }
                }
                // Follow post-loop diamond/merge Phi paired with a sibling Phi for `cur_tmax` in the same block!
                const BlockId pb = def_blk[u];
                ValueId paired_tmax = 0;
                if (!partial_ov && pb != UINT32_MAX) {
                    for (size_t k = 0; k + 1 < ui.extra.size() && !paired_tmax; k += 2) {
                        if (ui.extra[k] != cur)
                            continue;
                        const BlockId arm_pred = BlockId(ui.extra[k + 1]);
                        for (ValueId sp : m.blocks[pb].phis) {
                            if (sp == u || (m.insts[sp].flags & IF_Dead))
                                continue;
                            if (matches_tmax(phi_incoming(m.insts[sp], arm_pred), cur_tmax)) {
                                paired_tmax = sp;
                                break;
                            }
                        }
                    }
                }
                if (paired_tmax) {
                    work.push_back({u, paired_tmax, false, 0});
                    continue;
                }
                if (partial_ov || exit_hit_tri) {
                    work.push_back({u, cur_tmax, true, ng});
                    continue;
                }
                return false;
            }
            if (ui.op == Op::FCmp && (!partial_ov || ov_guard != 0)) {
                const uint32_t p = ui.sub;
                ValueId cmp_other = 0;
                if (ui.args[0] == cur && (p == uint32_t(CmpPred::FL_LT) || p == uint32_t(CmpPred::FL_LE)))
                    cmp_other = ui.args[1];
                else if (ui.args[1] == cur && (p == uint32_t(CmpPred::FL_GT) || p == uint32_t(CmpPred::FL_GE)))
                    cmp_other = ui.args[0];
                if (cmp_other) {
                    if (matches_tmax(cmp_other, cur_tmax, ov_guard)) {
                        if (!partial_ov)
                            out_guard_cmps.insert(u);
                        for (ValueId cu : users[u]) {
                            if (cu < m.insts.size() && !(m.insts[cu].flags & IF_Dead) && m.insts[cu].op == Op::LAnd) {
                                if (!partial_ov) {
                                    out_guard_cmps.insert(cu);
                                } else {
                                    const ValueId other =
                                        (m.insts[cu].args[0] == u) ? m.insts[cu].args[1] : m.insts[cu].args[0];
                                    if (b1_disjoint(m, other, ov_guard) || b1_disjoint(m, ov_guard, other))
                                        out_guard_cmps.insert(cu);
                                }
                            }
                        }
                        continue;
                    }
                    // Also handle `cmp_other = LaneSelect(tmax_ov, _, cur_tmax)` where every live user of `u` is
                    // `LAnd(g, u)` with `g` disjoint from `tmax_ov` (and from `ov_guard` if `partial_ov`), so on every
                    // observed lane `cmp_other == cur_tmax` and `cur == min_t`!
                    const ValueId co_base = strip_cast(m, cmp_other);
                    if (co_base && co_base < m.insts.size() && m.insts[co_base].op == Op::LaneSelect &&
                        strip_cast(m, m.insts[co_base].args[2]) == strip_cast(m, cur_tmax)) {
                        const ValueId tmax_ov = m.insts[co_base].args[0];
                        bool all_disjoint_land = !users[u].empty();
                        std::vector<ValueId> good_lands;
                        for (ValueId cu : users[u]) {
                            if (cu >= m.insts.size() || (m.insts[cu].flags & IF_Dead) || meta_dead.count(cu))
                                continue;
                            if (m.insts[cu].op != Op::LAnd) {
                                all_disjoint_land = false;
                                break;
                            }
                            const ValueId g = (m.insts[cu].args[0] == u) ? m.insts[cu].args[1] : m.insts[cu].args[0];
                            if (!(b1_disjoint(m, g, tmax_ov) || b1_disjoint(m, tmax_ov, g)) ||
                                (partial_ov && !(b1_disjoint(m, g, ov_guard) || b1_disjoint(m, ov_guard, g)))) {
                                all_disjoint_land = false;
                                break;
                            }
                            good_lands.push_back(cu);
                        }
                        if (all_disjoint_land && !good_lands.empty()) {
                            for (ValueId cu : good_lands)
                                out_guard_cmps.insert(cu);
                            continue;
                        }
                    }
                }
            }
            return false;
        }
    }
    return !out_guard_cmps.empty() || saw_downstream_rq_min_t || saw_miss_only_use;
}

// Verify that `esc_val` (escaping value of an `argmin_t` companion payload) is ONLY used on active lanes when
// one of `guard_cmps` (`min_t < final_tmax` or `<= final_tmax`) is true.
bool verify_argmin_payload_postloop_guarded(
    const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId esc_val, ValueId entry_exec,
    const std::unordered_set<BlockId>& loop_body, const std::vector<BlockId>& def_blk,
    const std::unordered_set<ValueId>& meta_dead, const std::unordered_set<ValueId>& guard_cmps,
    const std::unordered_set<ValueId>* paired_safe_phis, const std::unordered_set<ValueId>* proven_rq_argmin_phis) {
    auto cond_guarded = [&](ValueId c) -> bool {
        for (ValueId g : guard_cmps)
            if (b1_implies(m, c, g))
                return true;
        return false;
    };
    std::vector<std::pair<ValueId, ValueId>> work{{esc_val, 0}}; // (cur, ov_guard)
    std::set<std::pair<ValueId, ValueId>> vis;
    while (!work.empty()) {
        auto [cur, ov_guard] = work.back();
        work.pop_back();
        if (!vis.insert({cur, ov_guard}).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || meta_dead.count(u))
                continue;
            if (paired_safe_phis && paired_safe_phis->count(u))
                continue;
            if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                continue;
            const IrInst& ui = m.insts[u];
            if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                work.push_back({u, ov_guard});
                continue;
            }
            if (ui.op == Op::Phi) {
                if (proven_rq_argmin_phis && proven_rq_argmin_phis->count(u))
                    continue;
                const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                const ValueId comb_ov = (dg && ov_guard) ? complement_union_guard(m, ov_guard, dg) : 0;
                const ValueId ng =
                    comb_ov ? comb_ov
                            : ((dg && ov_guard && b1_implies(m, dg, ov_guard)) ? ov_guard : (dg ? dg : ov_guard));
                if ((ng && entry_exec && b1_implies(m, entry_exec, ng)) ||
                    only_dead_vgpr_carryover(m, users, u, entry_exec, meta_dead, nullptr, nullptr, nullptr, ng))
                    continue;
                work.push_back({u, ng});
                continue;
            }
            if (ui.op == Op::LaneSelect) {
                if (ui.args[2] == cur && ui.args[1] != cur) {
                    const ValueId comb_u = ov_guard ? complement_union_guard(m, ov_guard, ui.args[0]) : 0;
                    const ValueId eff_g = comb_u ? comb_u : ui.args[0];
                    if (b1_implies(m, entry_exec, eff_g) || inactive_lanes_unobserved(m, users, u, eff_g, meta_dead) ||
                        only_dead_vgpr_carryover(m, users, u, entry_exec, meta_dead, nullptr, nullptr, nullptr,
                                                 eff_g) ||
                        (ov_guard && only_dead_vgpr_carryover(m, users, u, entry_exec, meta_dead, nullptr, nullptr,
                                                              nullptr, ov_guard)))
                        continue;
                    if (proven_rq_argmin_phis && proven_rq_argmin_phis->count(strip_cast(m, ui.args[1]))) {
                        work.push_back({u, 0});
                        continue;
                    }
                    // Partial overwrite (e.g. `lane_select(p, 0, payload)` before guarded select & `!p` overwrite):
                    // follow `u` while recording `eff_g` as overwritten guard.
                    work.push_back({u, eff_g});
                    continue;
                }
                if (ui.args[1] == cur && cond_guarded(ui.args[0]))
                    continue;
                if (ui.args[1] == cur) {
                    work.push_back({u, ov_guard});
                    continue;
                }
                return false;
            }
            if (ui.op == Op::Select && ui.args[1] == cur && cond_guarded(ui.args[0]))
                continue;
            if (ov_guard && (is_lane_local_pure_alu(ui.op) || ui.op == Op::Select || ui.op == Op::LAnd) &&
                inactive_lanes_unobserved(m, users, u, ov_guard, meta_dead))
                continue;
            if (is_lane_local_pure_alu(ui.op)) {
                work.push_back({u, ov_guard});
                continue;
            }
            return false;
        }
    }
    return true;
}

// Extract the B1 lane predicate guarded by a CondBranch `cbr lnot(mask_any(mask))` (or `cbr mask_any(mask)`).
// Returns `(pred_b1, active_succ, skip_succ)`.
bool extract_cbr_lane_guard(const IrModule& m, BlockId b, ValueId& out_b1, BlockId& out_active, BlockId& out_skip) {
    const IrBlock& B = m.blocks[b];
    if (!B.term || (m.insts[B.term].flags & IF_Dead) || m.insts[B.term].op != Op::CondBranch)
        return false;
    const IrInst& ti = m.insts[B.term];
    const BlockId t_blk = BlockId(ti.imm & 0xffffffffu);
    const BlockId f_blk = BlockId(ti.imm >> 32);
    ValueId cond = ti.args[0];
    bool inverted = false;
    if (cond && cond < m.insts.size() && m.insts[cond].op == Op::LNot) {
        inverted = true;
        cond = m.insts[cond].args[0];
    }
    if (!cond || cond >= m.insts.size() || m.insts[cond].op != Op::MaskAny)
        return false;
    const ValueId msk = m.insts[cond].args[0];
    if (!msk || msk >= m.insts.size())
        return false;
    // Trace `msk` to its B1 lane predicate (either direct MaskFromLane or parallel B1 from mask_and / mask_andn2).
    ValueId b1 = 0;
    if (m.insts[msk].op == Op::MaskFromLane) {
        b1 = m.insts[msk].args[0];
    } else {
        // Lifter emits a companion B1 lane predicate right after mask_and / mask_andn2 in the same block.
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.ty == Ty::B1 && ins.op == Op::LAnd)
                b1 = id; // last LAnd in block before cbr is the active-lane predicate
        }
        // If CSE folded away the redundant LAnd (because one MaskAnd operand already implies the other),
        // recover the tighter B1 directly from `mask_and(mask_from_lane(a), mask_from_lane(b))`.
        if (!b1 && m.insts[msk].op == Op::MaskAnd) {
            const ValueId m0 = m.insts[msk].args[0];
            const ValueId m1 = m.insts[msk].args[1];
            if (m0 && m1 && m0 < m.insts.size() && m1 < m.insts.size() && m.insts[m0].op == Op::MaskFromLane &&
                m.insts[m1].op == Op::MaskFromLane) {
                const ValueId a = m.insts[m0].args[0];
                const ValueId b_pred = m.insts[m1].args[0];
                if (b1_implies(m, a, b_pred))
                    b1 = a;
                else if (b1_implies(m, b_pred, a))
                    b1 = b_pred;
            }
        }
        // Also recover a matching B1 (`MaskLaneBit(msk)` or `LAnd` structurally equal to `msk`) from `b` or its
        // active successor chain (handles `s_andn2_b32 exec_lo` / `s_and_saveexec_b32` when the companion B1 lives
        // in the active branch block).
        if (!b1) {
            auto find_matching_b1 = [&](BlockId blk) -> ValueId {
                if (blk >= m.blocks.size() || m.blocks[blk].dead)
                    return 0;
                ValueId mlb = 0;
                for (ValueId id : m.blocks[blk].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.ty != Ty::B1)
                        continue;
                    if (ins.op == Op::LAnd && mask_eq_b1(m, msk, id))
                        return id;
                    if (!mlb && ins.op == Op::MaskLaneBit && ins.args[0] == msk)
                        mlb = id;
                }
                return mlb;
            };
            b1 = find_matching_b1(b);
            BlockId cur_act = inverted ? f_blk : t_blk;
            for (int hop = 0; !b1 && hop < 4 && cur_act < m.blocks.size(); ++hop) {
                b1 = find_matching_b1(cur_act);
                if (b1)
                    break;
                const IrBlock& CB = m.blocks[cur_act];
                if (CB.succs.size() == 1) {
                    cur_act = CB.succs[0];
                } else if (CB.term && m.insts[CB.term].op == Op::CondBranch) {
                    bool cc = false;
                    if (m.is_const_bool(m.insts[CB.term].args[0], cc))
                        cur_act = BlockId(cc ? (m.insts[CB.term].imm & 0xffffffffu) : (m.insts[CB.term].imm >> 32));
                    else
                        break;
                } else {
                    break;
                }
            }
        }
    }
    if (!b1)
        return false;
    out_b1 = b1;
    out_active = inverted ? f_blk : t_blk;
    out_skip = inverted ? t_blk : f_blk;
    return true;
}

// Compute the active-lane B1 predicate for every block in `region` (starting from `non_opaque_entry ->
// non_opaque_exec`) and record skip-branch guards (pred_blk -> active_guard_b1) so dead skip arms are ignored when
// analyzing diamond Phis.
void compute_region_exec(const IrModule& m, BlockId entry, ValueId entry_exec,
                         const std::unordered_set<BlockId>& region, std::unordered_map<BlockId, ValueId>& blk_exec,
                         std::unordered_map<BlockId, ValueId>& skip_edge_guard) {
    blk_exec[entry] = entry_exec;
    // Propagate in RPO order over `region`.
    for (BlockId b : m.rpo) {
        if (!region.count(b))
            continue;
        auto it = blk_exec.find(b);
        if (it == blk_exec.end()) {
            // Inherit from first predecessor in region with known exec (diamond merge inherits pre-branch exec).
            for (BlockId p : m.blocks[b].preds) {
                if (blk_exec.count(p)) {
                    blk_exec[b] = blk_exec[p];
                    break;
                }
            }
        }
        const ValueId cur_e = blk_exec.count(b) ? blk_exec[b] : entry_exec;
        ValueId guard_b1 = 0;
        BlockId act_s = UINT32_MAX, skip_s = UINT32_MAX;
        if (extract_cbr_lane_guard(m, b, guard_b1, act_s, skip_s)) {
            if (region.count(act_s))
                blk_exec[act_s] = guard_b1;
            if (region.count(skip_s)) {
                blk_exec[skip_s] = cur_e;
                skip_edge_guard[b] = guard_b1;
            }
        } else {
            for (BlockId s : m.blocks[b].succs) {
                if (region.count(s) && !blk_exec.count(s))
                    blk_exec[s] = cur_e;
            }
        }
    }
}

// Modus ponens on a skip edge `pred_b -> cb` whose skipped branch guard is `G`:
// if `req` holds and `!G` holds (since the skip edge was taken), and `G = land(outer, lnot(inner))`
// where `b1_implies(req, outer)`, then `inner` MUST hold on every active lane taking the skip edge!
ValueId narrow_req_on_skip_edge(const IrModule& m, ValueId req, ValueId skip_guard) {
    if (!req || !skip_guard || skip_guard >= m.insts.size())
        return req;
    const IrInst& gi = m.insts[skip_guard];
    if (gi.op == Op::LAnd) {
        for (int s = 0; s < 2; ++s) {
            const ValueId neg = gi.args[s];
            const ValueId outer = gi.args[1 - s];
            if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot && b1_implies(m, req, outer))
                return m.insts[neg].args[0];
        }
    }
    return req;
}

// Check if `hdr_phi` is ONLY updated inside `non_opaque_region` via monotone `min_t` with `cand_t_aliases`
// (either `lane_select(cond, cand_t, old)` where `cond` implies `cand_t < hdr_phi`, OR `fmin(hdr_phi, cand_t)`).
bool prove_in_region_min_t(const IrModule& m, ValueId hdr_phi, ValueId exit_arm,
                           const std::unordered_set<BlockId>& non_opaque_region, const std::vector<BlockId>& def_blk,
                           const std::unordered_set<ValueId>& cand_t_aliases,
                           const std::unordered_map<BlockId, ValueId>& blk_exec,
                           const std::unordered_map<BlockId, ValueId>& skip_edge_guard, ValueId& out_update_cond,
                           ValueId entry_exec) {
    // Walk backward from `(exit_arm, req_exec)` through Phi / LaneSelect / Copy / Bitcast inside `non_opaque_region`.
    // `req_exec` is the B1 predicate of lanes whose value of `cur` is actually live at the merge.
    auto is_cand_t = [&](ValueId v) -> bool {
        return cand_t_aliases.count(v) || cand_t_aliases.count(strip_cast(m, v));
    };
    auto is_self_alias = [&](ValueId v) -> bool {
        v = strip_cast(m, v);
        if (v == strip_cast(m, hdr_phi))
            return true;
        if (v && v < m.insts.size() && m.insts[v].op == Op::LaneSelect &&
            strip_cast(m, m.insts[v].args[1]) == strip_cast(m, hdr_phi))
            return true;
        return false;
    };
    auto cond_implies_lt_self = [&](ValueId cond) -> bool {
        std::vector<ValueId> cw{cond};
        std::unordered_set<ValueId> cv;
        std::vector<ValueId> mw;
        std::unordered_set<ValueId> mv;
        for (int s = 0; (!cw.empty() || !mw.empty()) && s < 64; ++s) {
            if (!mw.empty()) {
                const ValueId mk = mw.back();
                mw.pop_back();
                if (!mk || mk >= m.insts.size() || !mv.insert(mk).second)
                    continue;
                const IrInst& mi = m.insts[mk];
                if (mi.op == Op::Copy) {
                    mw.push_back(mi.args[0]);
                } else if (mi.op == Op::MaskFromLane) {
                    cw.push_back(mi.args[0]);
                } else if (mi.op == Op::MaskAnd) {
                    mw.push_back(mi.args[0]);
                    mw.push_back(mi.args[1]);
                } else if (mi.op == Op::MaskAndN2) {
                    mw.push_back(mi.args[0]);
                } else if (mi.op == Op::MaskSelect) {
                    const ValueId t = mi.args[1], f = mi.args[2];
                    const bool tz = t && t < m.insts.size() && m.insts[t].op == Op::MaskConst && m.insts[t].imm == 0ull;
                    const bool fz = f && f < m.insts.size() && m.insts[f].op == Op::MaskConst && m.insts[f].imm == 0ull;
                    if (fz && !tz)
                        mw.push_back(t);
                    else if (tz && !fz)
                        mw.push_back(f);
                }
                continue;
            }
            const ValueId c = cw.back();
            cw.pop_back();
            if (!c || c >= m.insts.size() || !cv.insert(c).second)
                continue;
            const IrInst& ci = m.insts[c];
            if (ci.op == Op::Copy) {
                cw.push_back(ci.args[0]);
                continue;
            }
            if (ci.op == Op::LAnd) {
                cw.push_back(ci.args[0]);
                cw.push_back(ci.args[1]);
                continue;
            }
            if (ci.op == Op::MaskLaneBit) {
                mw.push_back(ci.args[0]);
                continue;
            }
            if (ci.op == Op::FCmp) {
                if (ci.sub == uint32_t(CmpPred::FL_LT) && is_cand_t(ci.args[0]) && is_self_alias(ci.args[1]))
                    return true;
                if (ci.sub == uint32_t(CmpPred::FL_GT) && is_self_alias(ci.args[0]) && is_cand_t(ci.args[1]))
                    return true;
            }
        }
        return false;
    };

    const ValueId init_req = blk_exec.count(def_blk[exit_arm]) ? blk_exec.at(def_blk[exit_arm]) : 0;
    std::vector<std::pair<ValueId, ValueId>> work{{exit_arm, init_req}};
    std::set<std::pair<ValueId, ValueId>> vis;
    bool saw_update = false;

    while (!work.empty()) {
        auto [raw_cur, req] = work.back();
        work.pop_back();
        const ValueId cur = strip_cast(m, raw_cur);
        if (!cur || cur >= m.insts.size() || !vis.insert({cur, req}).second)
            continue;
        if (cur == strip_cast(m, hdr_phi))
            continue;
        const BlockId cb = def_blk[cur];
        if (cb == UINT32_MAX || !non_opaque_region.count(cb))
            return false;
        const IrInst& ins = m.insts[cur];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId arm_v = ins.extra[k];
                const BlockId pred_b = BlockId(ins.extra[k + 1]);
                // If `pred_b` is a skip branch that only skips when `!mask_any(G)`, and `req` implies `G`,
                // then NO lane satisfying `req` can ever take the skip edge `pred_b -> cb`!
                auto sit = skip_edge_guard.find(pred_b);
                ValueId arm_req = req;
                if (sit != skip_edge_guard.end() && req) {
                    if (b1_implies(m, req, sit->second))
                        continue;
                    arm_req = narrow_req_on_skip_edge(m, req, sit->second);
                }
                const ValueId pe = blk_exec.count(pred_b) ? blk_exec.at(pred_b) : arm_req;
                if (arm_req && pe && b1_implies(m, pe, arm_req))
                    arm_req = pe;
                work.push_back({arm_v, arm_req});
            }
            continue;
        }
        if (ins.op == Op::FMin) {
            const ValueId a0 = strip_cast(m, ins.args[0]);
            const ValueId a1 = strip_cast(m, ins.args[1]);
            // Prove `v <= c_f32` inductively on `cur_req && !excl` lanes through
            // Copy/Bitcast/LaneSelect/FMin/Select/Phi (for `fmin(min_t, select(c, C, cand_t))` where `min_t` starts at
            // `<= C`, e.g. chained near->far rays).
            auto val_le_const_f32 = [&](ValueId root, float c_val, ValueId init_req) -> bool {
                std::unordered_set<ValueId> active_phis;
                std::unordered_set<ValueId> proven_le;
                auto excl_contains = [&](const std::vector<ValueId>& excls, ValueId e) -> bool {
                    for (ValueId x : excls)
                        if (x && b1_implies(m, e, x))
                            return true;
                    return false;
                };
                auto req_and_not_excl_implies = [&](ValueId cur_req, const std::vector<ValueId>& excls,
                                                    ValueId g) -> bool {
                    if (cur_req && b1_implies(m, cur_req, g))
                        return true;
                    if (!cur_req || excls.empty() || !g || g >= m.insts.size())
                        return false;
                    // Check if `g == land(a, lnot(b))` where `cur_req => a` and `b => x` for some `x in excls`!
                    if (m.insts[g].op == Op::LAnd) {
                        for (int s = 0; s < 2; ++s) {
                            const ValueId neg = m.insts[g].args[s];
                            const ValueId pos = m.insts[g].args[1 - s];
                            if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot &&
                                b1_implies(m, cur_req, pos) && excl_contains(excls, m.insts[neg].args[0]))
                                return true;
                        }
                    }
                    return false;
                };
                auto rec = [&](auto&& self, ValueId v, ValueId cur_req, std::vector<ValueId> excls, int d) -> bool {
                    v = strip_cast(m, v);
                    if (!v || v >= m.insts.size() || d > 48)
                        return false;
                    if (proven_le.count(v) || active_phis.count(v))
                        return true; // already proven or inductive loop Phi cycle
                    uint32_t vb = 0;
                    if (get_const_u32(m, v, vb) || get_const_f32_bits(m, v, vb)) {
                        if ((vb & 0x7f800000u) == 0x7f800000u)
                            return false;
                        float vf = 0.0f;
                        std::memcpy(&vf, &vb, 4);
                        return vf <= c_val;
                    }
                    const IrInst& vi = m.insts[v];
                    if (vi.op == Op::FMin)
                        return self(self, vi.args[0], cur_req, excls, d + 1) ||
                               self(self, vi.args[1], cur_req, excls, d + 1);
                    if (vi.op == Op::Select)
                        return self(self, vi.args[1], cur_req, excls, d + 1) &&
                               self(self, vi.args[2], cur_req, excls, d + 1);
                    if (vi.op == Op::LaneSelect) {
                        const ValueId e = vi.args[0];
                        if (excl_contains(excls, e) ||
                            (cur_req && (b1_disjoint(m, cur_req, e) || b1_disjoint(m, e, cur_req))))
                            return self(self, vi.args[2], cur_req, excls, d + 1);
                        if (req_and_not_excl_implies(cur_req, excls, e))
                            return self(self, vi.args[1], cur_req, excls, d + 1);
                        if (!self(self, vi.args[1], e, excls, d + 1))
                            return false;
                        ValueId fv_req = cur_req;
                        std::vector<ValueId> fv_excls = excls;
                        if (e && e < m.insts.size() && m.insts[e].op == Op::LAnd) {
                            for (int s = 0; s < 2; ++s) {
                                const ValueId a = m.insts[e].args[s];
                                if (a && a < m.insts.size() && m.insts[a].op == Op::LNot) {
                                    const ValueId pos = m.insts[a].args[0];
                                    if (pos && cur_req && b1_implies(m, pos, cur_req))
                                        fv_req = pos;
                                }
                            }
                        }
                        if (fv_excls.size() < 6)
                            fv_excls.push_back(e);
                        return self(self, vi.args[2], fv_req, fv_excls, d + 1);
                    }
                    if (vi.op == Op::Phi && !vi.extra.empty()) {
                        active_phis.insert(v);
                        bool ok = true;
                        for (size_t k = 0; k + 1 < vi.extra.size(); k += 2) {
                            const ValueId arm_v = vi.extra[k];
                            const BlockId pred_b = BlockId(vi.extra[k + 1]);
                            ValueId arm_req = cur_req;
                            std::vector<ValueId> arm_excls = excls;
                            ValueId g = 0;
                            BlockId act_s = UINT32_MAX, skip_s = UINT32_MAX;
                            if (extract_cbr_lane_guard(m, pred_b, g, act_s, skip_s) && skip_s == vi.block) {
                                if (req_and_not_excl_implies(cur_req, excls, g))
                                    continue;
                                arm_req = narrow_req_on_skip_edge(m, cur_req, g);
                                if (arm_excls.size() < 6)
                                    arm_excls.push_back(g);
                            }
                            if (!self(self, arm_v, arm_req, arm_excls, d + 1)) {
                                ok = false;
                                break;
                            }
                        }
                        active_phis.erase(v);
                        if (ok && excls.empty())
                            proven_le.insert(v);
                        return ok;
                    }
                    return false;
                };
                return rec(rec, root, init_req, {}, 0);
            };
            auto is_cand_t_or_noop_sel = [&](ValueId v) -> bool {
                if (is_cand_t(v))
                    return true;
                if (v && v < m.insts.size() && m.insts[v].op == Op::Select) {
                    const ValueId t1 = strip_cast(m, m.insts[v].args[1]);
                    const ValueId t2 = strip_cast(m, m.insts[v].args[2]);
                    auto matches_upper_bound = [&](ValueId cv) -> bool {
                        uint32_t c_bits = 0;
                        if (!(get_const_u32(m, cv, c_bits) || get_const_f32_bits(m, cv, c_bits)) ||
                            (c_bits & 0x7f800000u) == 0x7f800000u)
                            return false;
                        float c_val = 0.0f;
                        std::memcpy(&c_val, &c_bits, 4);
                        const IrInst& hp = m.insts[hdr_phi];
                        for (size_t k = 0; k + 1 < hp.extra.size(); k += 2) {
                            const BlockId pb = BlockId(hp.extra[k + 1]);
                            if (def_blk[hdr_phi] != UINT32_MAX && !non_opaque_region.count(pb) &&
                                val_le_const_f32(hp.extra[k], c_val, entry_exec))
                                return true;
                        }
                        return false;
                    };
                    if ((is_cand_t(t1) && matches_upper_bound(t2)) || (is_cand_t(t2) && matches_upper_bound(t1)))
                        return true;
                }
                return false;
            };
            if ((is_cand_t_or_noop_sel(a0) && is_self_alias(a1)) || (is_cand_t_or_noop_sel(a1) && is_self_alias(a0))) {
                saw_update = true;
                continue;
            }
            return false;
        }
        if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
            const ValueId e = ins.args[0];
            const ValueId tv = strip_cast(m, ins.args[1]);
            const ValueId fv = strip_cast(m, ins.args[2]);
            // If `req` is disjoint from `e`, `tv` is completely dead on all `req` lanes!
            if (req && (b1_disjoint(m, req, e) || b1_disjoint(m, e, req))) {
                work.push_back({fv, req});
                continue;
            }
            if (is_cand_t(tv) && cond_implies_lt_self(e)) {
                saw_update = true;
                out_update_cond = e;
                if (!(req && b1_implies(m, req, e)))
                    work.push_back({fv, req});
                continue;
            }
            // If `req` implies `e`, `fv` is completely dead on all `req` lanes!
            if (req && b1_implies(m, req, e)) {
                work.push_back({tv, req});
                continue;
            }
            // If `tv` is self (or cand_t), check if `fv` is only for lanes `!e` (narrow req to `e` for `tv`).
            work.push_back({tv, e});
            // If `e == lnot(g)` or `land(outer, lnot(g))`, narrow `fv` req to `g` when `b1_implies(g, outer)`!
            ValueId fv_req = req;
            if (m.insts[e].op == Op::LAnd) {
                for (int s = 0; s < 2; ++s) {
                    const ValueId a = m.insts[e].args[s];
                    if (a && a < m.insts.size() && m.insts[a].op == Op::LNot) {
                        const ValueId pos = m.insts[a].args[0];
                        if (pos && req && b1_implies(m, pos, req))
                            fv_req = pos;
                    }
                }
            }
            work.push_back({fv, fv_req});
            continue;
        }
        return false;
    }
    return saw_update;
}

// Check if `hdr_phi` is ONLY updated inside `non_opaque_region` under `want_cond` (or a sub-predicate implying
// `want_cond`, the update condition of its companion `min_t` accumulator), optionally combined with monotone
// bitwise-OR flag accumulation (`ILshlOr` / `IOr` preserving existing bits).
bool prove_in_region_argmin_payload(const IrModule& m, ValueId hdr_phi, ValueId exit_arm, ValueId want_cond,
                                    const std::unordered_set<BlockId>& non_opaque_region,
                                    const std::vector<BlockId>& def_blk,
                                    const std::unordered_map<BlockId, ValueId>& blk_exec,
                                    const std::unordered_map<BlockId, ValueId>& skip_edge_guard) {
    if (!want_cond)
        return false;
    const ValueId init_req = blk_exec.count(def_blk[exit_arm]) ? blk_exec.at(def_blk[exit_arm]) : 0;
    std::vector<std::pair<ValueId, ValueId>> work{{exit_arm, init_req}};
    std::set<std::pair<ValueId, ValueId>> vis;
    bool saw_update = false;
    while (!work.empty()) {
        auto [raw_cur, req] = work.back();
        work.pop_back();
        const ValueId cur = strip_cast(m, raw_cur);
        if (!cur || cur >= m.insts.size() || !vis.insert({cur, req}).second)
            continue;
        if (cur == strip_cast(m, hdr_phi))
            continue;
        const BlockId cb = def_blk[cur];
        if (cb == UINT32_MAX || !non_opaque_region.count(cb))
            return false;
        const IrInst& ins = m.insts[cur];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId arm_v = ins.extra[k];
                const BlockId pred_b = BlockId(ins.extra[k + 1]);
                auto sit = skip_edge_guard.find(pred_b);
                ValueId arm_req = req;
                if (sit != skip_edge_guard.end() && req) {
                    if (b1_implies(m, req, sit->second))
                        continue;
                    arm_req = narrow_req_on_skip_edge(m, req, sit->second);
                }
                const ValueId pe = blk_exec.count(pred_b) ? blk_exec.at(pred_b) : arm_req;
                if (arm_req && pe && b1_implies(m, pe, arm_req))
                    arm_req = pe;
                work.push_back({arm_v, arm_req});
            }
            continue;
        }
        if (ins.op == Op::ILshlOr) {
            saw_update = true;
            work.push_back({ins.args[2], req});
            continue;
        }
        if (ins.op == Op::IOr) {
            const ValueId a0 = strip_cast(m, ins.args[0]);
            const ValueId a1 = strip_cast(m, ins.args[1]);
            if (a0 == strip_cast(m, hdr_phi)) {
                saw_update = true;
                continue;
            }
            if (a1 == strip_cast(m, hdr_phi)) {
                saw_update = true;
                continue;
            }
        }
        if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
            const ValueId e = ins.args[0];
            if (req && (b1_disjoint(m, req, e) || b1_disjoint(m, e, req))) {
                work.push_back({ins.args[2], req});
                continue;
            }
            if (e == want_cond || b1_implies(m, e, want_cond)) {
                saw_update = true;
                if (!(req && b1_implies(m, req, e)))
                    work.push_back({ins.args[2], req});
                continue;
            }
            if (req && b1_implies(m, req, e)) {
                work.push_back({ins.args[1], req});
                continue;
            }
            work.push_back({ins.args[1], e});
            ValueId fv_req = req;
            if (m.insts[e].op == Op::LAnd) {
                for (int s = 0; s < 2; ++s) {
                    const ValueId a = m.insts[e].args[s];
                    if (a && a < m.insts.size() && m.insts[a].op == Op::LNot) {
                        const ValueId pos = m.insts[a].args[0];
                        if (pos && req && b1_implies(m, pos, req))
                            fv_req = pos;
                    }
                }
            }
            work.push_back({ins.args[2], fv_req});
            continue;
        }
        return false;
    }
    return saw_update;
}

// Check if `hdr_phi` is ONLY updated inside `non_opaque_region` via additive counter increments (`iadd(inc, hdr_phi)`
// / selects / phis), e.g., a per-ray candidate-test budget counter carried across candidate queries.
bool prove_in_region_monotone_counter(const IrModule& m, ValueId hdr_phi, ValueId exit_arm,
                                      const std::unordered_set<BlockId>& non_opaque_region,
                                      const std::vector<BlockId>& def_blk,
                                      const std::unordered_map<BlockId, ValueId>& blk_exec,
                                      const std::unordered_map<BlockId, ValueId>& skip_edge_guard) {
    const ValueId init_req = blk_exec.count(def_blk[exit_arm]) ? blk_exec.at(def_blk[exit_arm]) : 0;
    std::vector<std::pair<ValueId, ValueId>> work{{exit_arm, init_req}};
    std::set<std::pair<ValueId, ValueId>> vis;
    bool saw_add = false;
    const ValueId base_phi = strip_cast(m, hdr_phi);
    while (!work.empty()) {
        auto [raw_cur, req] = work.back();
        work.pop_back();
        const ValueId cur = strip_cast(m, raw_cur);
        if (!cur || cur >= m.insts.size() || !vis.insert({cur, req}).second)
            continue;
        if (cur == base_phi)
            continue;
        const BlockId cb = def_blk[cur];
        if (cb == UINT32_MAX || !non_opaque_region.count(cb))
            return false;
        const IrInst& ins = m.insts[cur];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId arm_v = ins.extra[k];
                const BlockId pred_b = BlockId(ins.extra[k + 1]);
                auto sit = skip_edge_guard.find(pred_b);
                ValueId arm_req = req;
                if (sit != skip_edge_guard.end() && req) {
                    if (b1_implies(m, req, sit->second))
                        continue;
                    arm_req = narrow_req_on_skip_edge(m, req, sit->second);
                }
                const ValueId pe = blk_exec.count(pred_b) ? blk_exec.at(pred_b) : arm_req;
                if (arm_req && pe && b1_implies(m, pe, arm_req))
                    arm_req = pe;
                work.push_back({arm_v, arm_req});
            }
            continue;
        }
        if (ins.op == Op::IAdd) {
            const ValueId a0 = strip_cast(m, ins.args[0]);
            const ValueId a1 = strip_cast(m, ins.args[1]);
            if (a0 == base_phi || a1 == base_phi) {
                saw_add = true;
                continue;
            }
            return false;
        }
        if (ins.op == Op::Extract && ins.sub == 0 && ins.args[0] && ins.args[0] < m.insts.size()) {
            const IrInst& src = m.insts[ins.args[0]];
            if (src.op == Op::IAddCarry || src.op == Op::IAddCoCi) {
                const ValueId a0 = strip_cast(m, src.args[0]);
                const ValueId a1 = strip_cast(m, src.args[1]);
                if (a0 == base_phi || a1 == base_phi) {
                    saw_add = true;
                    continue;
                }
            }
            return false;
        }
        if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
            const ValueId e = ins.args[0];
            if (req && (b1_disjoint(m, req, e) || b1_disjoint(m, e, req))) {
                work.push_back({ins.args[2], req});
                continue;
            }
            if (req && b1_implies(m, req, e)) {
                work.push_back({ins.args[1], req});
                continue;
            }
            work.push_back({ins.args[1], e});
            ValueId fv_req = req;
            if (m.insts[e].op == Op::LAnd) {
                for (int s = 0; s < 2; ++s) {
                    const ValueId a = m.insts[e].args[s];
                    if (a && a < m.insts.size() && m.insts[a].op == Op::LNot) {
                        const ValueId pos = m.insts[a].args[0];
                        if (pos && req && b1_implies(m, pos, req))
                            fv_req = pos;
                    }
                }
            }
            work.push_back({ins.args[2], fv_req});
            continue;
        }
        return false;
    }
    return saw_add;
}

} // namespace xlat::ir::rq_detail
