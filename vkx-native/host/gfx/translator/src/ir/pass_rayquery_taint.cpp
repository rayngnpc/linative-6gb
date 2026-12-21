// Inactive-lane taint propagation and dead-VGPR carryover proofs for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Check if `root` (an escaping non-output value) is ONLY ever used outside `loop_body` (directly or through
// Phi/Copy/Bitcast chains) as the inactive-lane fallback (`args[2]`) of `LaneSelect(e, new_v, cur)`, where
// either `entry_exec => e` (exact on all lanes) OR `init_v` is `Op::Undef` (dead scratch VGPR carryover).
bool b1_disjoint(const IrModule& m, ValueId a, ValueId b);

// Maintain a small disjunctive set of B1 predicates `ov_guards` meaning `cur` has already been overwritten on
// every lane satisfying `OR_{g in ov_guards} g` (collapsing complementary pairs into their parent guard).
static void add_ov_guard(const IrModule& m, std::vector<ValueId>& ov, ValueId g) {
    if (!g)
        return;
    for (int iter = 0; iter < 8; ++iter) {
        bool merged = false;
        for (size_t i = 0; i < ov.size(); ++i) {
            if (ov[i] == g || b1_implies(m, g, ov[i]))
                return;
            if (b1_implies(m, ov[i], g)) {
                ov.erase(ov.begin() + ptrdiff_t(i));
                merged = true;
                break;
            }
            if (ValueId comb = complement_union_guard(m, ov[i], g)) {
                ov.erase(ov.begin() + ptrdiff_t(i));
                g = comb;
                merged = true;
                break;
            }
        }
        if (!merged)
            break;
    }
    if (ov.size() < 8) {
        ov.push_back(g);
        std::sort(ov.begin(), ov.end());
    }
}

static bool ov_covers_guard(const IrModule& m, const std::vector<ValueId>& ov, ValueId x) {
    if (!x)
        return false;
    for (ValueId g : ov)
        if (g == x || b1_implies(m, x, g))
            return true;
    if (ov.size() < 2)
        return false;
    // Propositional resolution on conjunctive atoms of `ov`: prove `x => OR_{g in ov} g` (handles arbitrary
    // N-way `if / else if / ... / else` chains without needing a single materialized intermediate ValueId).
    std::vector<std::vector<ValueId>> clauses;
    clauses.reserve(ov.size() * 2);
    for (ValueId g : ov) {
        std::vector<ValueId> atoms;
        std::vector<ValueId> w{g};
        std::unordered_set<ValueId> seen;
        for (int st = 0; !w.empty() && st < 24; ++st) {
            ValueId c = strip_cast(m, w.back());
            w.pop_back();
            if (!c || c >= m.insts.size() || !seen.insert(c).second)
                continue;
            if (m.insts[c].op == Op::LAnd) {
                w.push_back(m.insts[c].args[0]);
                w.push_back(m.insts[c].args[1]);
            } else if (!b1_implies(m, x, c)) {
                atoms.push_back(c);
            }
        }
        if (atoms.empty())
            return true;
        if (atoms.size() <= 6)
            clauses.push_back(std::move(atoms));
    }
    for (int iter = 0; iter < 8 && clauses.size() < 32; ++iter) {
        bool added = false;
        const size_t n = clauses.size();
        for (size_t i = 0; i < n && !added; ++i) {
            for (size_t j = i + 1; j < n && !added; ++j) {
                // Check if clauses[i] and clauses[j] have a single complementary pair and all other atoms in the
                // smaller/other clause are subsumed: `(A && p) || (A && !p) == A`, and `(p) || (!p && B) => B`.
                for (size_t ai = 0; ai < clauses[i].size(); ++ai) {
                    for (size_t aj = 0; aj < clauses[j].size(); ++aj) {
                        if (!b1_are_complements(m, clauses[i][ai], clauses[j][aj]))
                            continue;
                        std::vector<ValueId> res;
                        for (size_t k = 0; k < clauses[i].size(); ++k)
                            if (k != ai)
                                res.push_back(clauses[i][k]);
                        for (size_t k = 0; k < clauses[j].size(); ++k) {
                            if (k == aj)
                                continue;
                            const ValueId v = clauses[j][k];
                            if (std::find(res.begin(), res.end(), v) == res.end())
                                res.push_back(v);
                        }
                        if (res.empty())
                            return true;
                        if (res.size() < clauses[i].size() || res.size() < clauses[j].size()) {
                            std::sort(res.begin(), res.end());
                            if (std::find(clauses.begin(), clauses.end(), res) == clauses.end()) {
                                clauses.push_back(std::move(res));
                                added = true;
                                break;
                            }
                        }
                    }
                    if (added)
                        break;
                }
            }
        }
        if (!added)
            break;
    }
    return false;
}

static uint64_t hash_ov_guards(const std::vector<ValueId>& ov) {
    uint64_t h = 14695981039346656037ull;
    for (ValueId g : ov)
        h = (h ^ uint64_t(g)) * 1099511628211ull;
    return h;
}

static bool ov_subsumes(const IrModule& m, const std::vector<ValueId>& sup, const std::vector<ValueId>& sub) {
    for (ValueId g : sub)
        if (!ov_covers_guard(m, sup, g))
            return false;
    return true;
}

static std::vector<ValueId> intersect_ov_guards(const IrModule& m, const std::vector<ValueId>& a,
                                                const std::vector<ValueId>& b) {
    std::vector<ValueId> out;
    if (a.empty() || b.empty())
        return out;
    for (ValueId g : a)
        if (ov_covers_guard(m, b, g))
            add_ov_guard(m, out, g);
    for (ValueId g : b)
        if (ov_covers_guard(m, a, g))
            add_ov_guard(m, out, g);
    return out;
}

struct TaintNodeState {
    bool has_undef = false;
    std::vector<ValueId> ov_guards;
    uint64_t written_lanes = 0;
    BlockId unreach_blk = UINT32_MAX;
    uint8_t ov_shrinks = 0;
};

// Monotone meet of incoming taint state into `dst`. Returns true iff `dst` strictly weakened (needs re-propagation).
static bool merge_taint_state(const IrModule& m, TaintNodeState& dst, const TaintNodeState& in) {
    bool changed = false;
    if (dst.has_undef && !in.has_undef) {
        dst.has_undef = false;
        changed = true;
    }
    const uint64_t new_wl = dst.written_lanes & in.written_lanes;
    if (new_wl != dst.written_lanes) {
        dst.written_lanes = new_wl;
        changed = true;
    }
    const BlockId new_ub = (dst.unreach_blk == in.unreach_blk) ? dst.unreach_blk : UINT32_MAX;
    if (new_ub != dst.unreach_blk) {
        dst.unreach_blk = new_ub;
        changed = true;
    }
    if (!dst.ov_guards.empty() && dst.ov_guards != in.ov_guards) {
        if (in.ov_guards.empty()) {
            dst.ov_guards.clear();
            changed = true;
        } else if (!ov_subsumes(m, in.ov_guards, dst.ov_guards)) {
            std::vector<ValueId> inter = intersect_ov_guards(m, dst.ov_guards, in.ov_guards);
            if (!ov_subsumes(m, inter, dst.ov_guards)) {
                if (++dst.ov_shrinks > 4u)
                    inter.clear(); // widen to empty for guaranteed finite-height termination
                dst.ov_guards = std::move(inter);
                changed = true;
            }
        }
    }
    return changed;
}

// Prove that a guard `g` (which is an `Op::Phi` in block `B`) skips every tainted lane of `cur` by walking backward
// from `cur` through lane-local operations inside `B` to `Phi`s in `B` (or values dominating `B`), checking that every
// tainted predecessor arm's `ov_guards` covers the matching incoming arm of `g` (or `inc_g` is disjoint from
// `ls_exec`).
static bool coupled_phi_guard_skips(const IrModule& m, ValueId cur, ValueId g, ValueId ls_exec, ValueId root,
                                    const std::unordered_map<ValueId, TaintNodeState>& node_state) {
    if (!cur || !g || g >= m.insts.size() || m.insts[g].op != Op::Phi || m.insts[g].extra.empty())
        return false;
    const IrInst& gp = m.insts[g];
    const BlockId B = gp.block;
    if (B >= m.blocks.size())
        return false;
    auto arm_covered = [&](const TaintNodeState& st, ValueId inc_g) -> bool {
        if (!inc_g)
            return false;
        if (ov_covers_guard(m, st.ov_guards, inc_g))
            return true;
        if (ls_exec && (b1_disjoint(m, inc_g, ls_exec) || b1_disjoint(m, ls_exec, inc_g)))
            return true;
        return false;
    };
    std::vector<ValueId> work{cur};
    std::unordered_set<ValueId> vis;
    int steps = 0;
    while (!work.empty()) {
        if (++steps > 48)
            return false;
        const ValueId x = work.back();
        work.pop_back();
        if (!x || x >= m.insts.size() || !vis.insert(x).second)
            continue;
        auto sit = node_state.find(x);
        if (sit == node_state.end())
            continue; // untainted
        const IrInst& xi = m.insts[x];
        if (x != root && xi.op == Op::Phi && xi.block == B && !xi.extra.empty()) {
            bool any_tainted_arm = false;
            for (size_t k = 0; k + 1 < xi.extra.size(); k += 2) {
                const ValueId inc_v = xi.extra[k];
                const BlockId pred_b = BlockId(xi.extra[k + 1]);
                auto iit = node_state.find(inc_v);
                if (iit == node_state.end())
                    continue; // untainted predecessor arm
                any_tainted_arm = true;
                const ValueId inc_g = phi_incoming(gp, pred_b);
                if (!arm_covered(iit->second, inc_g))
                    return false;
            }
            if (!any_tainted_arm)
                return false;
            continue;
        }
        if (x != root && xi.block == B &&
            (xi.op == Op::Copy || xi.op == Op::Bitcast || xi.op == Op::Select || xi.op == Op::LaneSelect ||
             is_lane_local_pure_alu(xi.op))) {
            bool any_tainted_arg = false;
            for (ValueId a : xi.args) {
                if (a && node_state.count(a)) {
                    any_tainted_arg = true;
                    work.push_back(a);
                }
            }
            if (!any_tainted_arg)
                return false;
            continue;
        }
        // Dominating tainted value defined outside `B`: safe only if its `ov_guards` covers EVERY arm of `g`.
        for (size_t k = 0; k + 1 < gp.extra.size(); k += 2) {
            if (!arm_covered(sit->second, gp.extra[k]))
                return false;
        }
    }
    return true;
}

// Match a single-block waterfall loop that partitions `save_m` into disjoint per-iteration `iter_m` masks until
// `next_m == 0`, overwriting `cur` via `u = LaneSelect(step_e, new_v, cur)` on every `iter_m` lane where
// `mask_eq_b1(iter_m, step_e)`. When every external user of `u` (other than `cur` itself) lies outside `hdr_b`,
// 100% of lanes in `save_m` have been overwritten by loop exit; returns a B1 value equivalent to `save_m`.
static ValueId waterfall_overwrite_exec(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId cur,
                                        ValueId u, ValueId step_e) {
    if (!cur || !u || !step_e || cur >= m.insts.size() || u >= m.insts.size())
        return 0;
    const IrInst& cp = m.insts[cur];
    if (cp.op != Op::Phi || cp.extra.size() != 4)
        return 0;
    const BlockId hdr_b = cp.block;
    if (hdr_b >= m.blocks.size() || m.insts[u].block != hdr_b)
        return 0;
    BlockId pre_b = UINT32_MAX;
    for (int s = 0; s < 2; ++s) {
        if (cp.extra[s * 2] == u && BlockId(cp.extra[s * 2 + 1]) == hdr_b)
            pre_b = BlockId(cp.extra[(1 - s) * 2 + 1]);
    }
    if (pre_b == UINT32_MAX || pre_b == hdr_b)
        return 0;
    // Verify every live user of `u` other than `cur` itself is outside `hdr_b` (executes only after loop exit).
    for (ValueId uu : users[u]) {
        if (uu == cur || uu >= m.insts.size() || (m.insts[uu].flags & IF_Dead))
            continue;
        if (m.insts[uu].block == hdr_b)
            return 0;
    }
    // Verify `hdr_b` terminates with `CondBranch(MaskAny(next_m), hdr_b, exit_b)` where `exit_b != hdr_b`.
    const ValueId term_id = m.blocks[hdr_b].term;
    if (!term_id || term_id >= m.insts.size())
        return 0;
    const IrInst& tm = m.insts[term_id];
    if (tm.op != Op::CondBranch)
        return 0;
    const BlockId t0 = BlockId(tm.imm & 0xffffffffu);
    const BlockId t1 = BlockId(tm.imm >> 32);
    if (t0 != hdr_b || t1 == hdr_b)
        return 0;
    const ValueId cond = strip_cast(m, tm.args[0]);
    if (!cond || cond >= m.insts.size() || m.insts[cond].op != Op::MaskAny)
        return 0;
    const ValueId next_m = strip_cast(m, m.insts[cond].args[0]);
    if (!next_m || next_m >= m.insts.size())
        return 0;
    const IrInst& ni = m.insts[next_m];
    if (ni.op != Op::MaskAndN2 && ni.op != Op::MaskXor)
        return 0;
    const ValueId loop_m = strip_cast(m, ni.args[0]);
    const ValueId iter_m = strip_cast(m, ni.args[1]);
    if (!loop_m || !iter_m || loop_m >= m.insts.size() || m.insts[loop_m].op != Op::Phi ||
        m.insts[loop_m].block != hdr_b || m.insts[loop_m].extra.size() != 4)
        return 0;
    if (strip_cast(m, phi_incoming(m.insts[loop_m], hdr_b)) != next_m)
        return 0;
    const ValueId save_m = strip_cast(m, phi_incoming(m.insts[loop_m], pre_b));
    if (!save_m || save_m >= m.insts.size())
        return 0;
    if (!mask_eq_b1(m, iter_m, step_e) && !mask_implies_b1(m, iter_m, step_e))
        return 0;
    if (m.insts[save_m].op == Op::MaskFromLane)
        return m.insts[save_m].args[0];
    for (ValueId su : users[save_m]) {
        if (su < m.insts.size() && !(m.insts[su].flags & IF_Dead) && m.insts[su].op == Op::MaskLaneBit &&
            m.insts[su].args[0] == save_m)
            return su;
    }
    return 0;
}

// Compute a conservative 64-bit bitmask of possible lane indices for `lane_v` in `ReadLane(val, lane_v)`.
// Returns 0 if the possible lane set cannot be bounded within [0..63].
static uint64_t readlane_possible_mask(const IrModule& m, ValueId lane_v, int depth = 0) {
    if (!lane_v || lane_v >= m.insts.size() || depth > 6)
        return 0;
    lane_v = strip_cast(m, lane_v);
    uint32_t ck = 0;
    if (get_const_u32(m, lane_v, ck))
        return (ck < 64u) ? (1ull << ck) : 0ull;
    const IrInst& li = m.insts[lane_v];
    if (li.op == Op::IAnd) {
        for (int s = 0; s < 2; ++s) {
            uint32_t cm = 0;
            if (get_const_u32(m, li.args[s], cm) && cm < 64u) {
                uint64_t mask = 0;
                for (uint32_t v = 0; v < 64u; ++v)
                    if ((v & cm) == v)
                        mask |= (1ull << v);
                return mask;
            }
        }
    }
    if (li.op == Op::IBfeU) {
        uint32_t w = 0;
        if (get_const_u32(m, li.args[2], w) && w <= 5u)
            return (w == 0u) ? 1ull : ((1ull << (1u << w)) - 1ull);
    }
    if (li.op == Op::IAdd) {
        for (int s = 0; s < 2; ++s) {
            uint32_t off = 0;
            if (get_const_u32(m, li.args[s], off) && off < 64u) {
                const uint64_t base = readlane_possible_mask(m, li.args[1 - s], depth + 1);
                if (base && (base >> (64u - off)) == 0ull)
                    return base << off;
            }
        }
    }
    return 0;
}

// Check if `written_lanes` survives across Phi `phi_id` (true if every incoming arm other than `cur` either
// cycles back to `phi_id` solely through Copy/Bitcast/WriteLane(args[0])/Phi, or unconditionally applies WriteLane
// to all bits in `written_lanes`).
static bool phi_preserves_written_lanes(const IrModule& m, ValueId phi_id, ValueId cur, uint64_t written_lanes) {
    if (!written_lanes)
        return false;
    const IrInst& pi = m.insts[phi_id];
    if (pi.op != Op::Phi || pi.extra.empty())
        return false;
    for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
        ValueId a = pi.extra[k];
        if (a == cur)
            continue;
        uint64_t arm_wl = 0;
        std::unordered_set<ValueId> vis;
        std::vector<ValueId> w{a};
        bool arm_ok = true;
        for (int st = 0; !w.empty() && arm_ok && st < 32; ++st) {
            ValueId x = strip_cast(m, w.back());
            w.pop_back();
            if (x == phi_id || x == cur)
                continue;
            if (!x || x >= m.insts.size() || !vis.insert(x).second)
                continue;
            const IrInst& xi = m.insts[x];
            if (xi.op == Op::WriteLane && xi.args[0]) {
                uint32_t lk = 99;
                if (get_const_u32(m, xi.args[2], lk) && lk < 64u)
                    arm_wl |= (1ull << lk);
                if ((arm_wl & written_lanes) == written_lanes)
                    continue;
                w.push_back(xi.args[0]);
            } else if (xi.op == Op::Phi && !xi.extra.empty()) {
                for (size_t j = 0; j + 1 < xi.extra.size(); j += 2)
                    w.push_back(xi.extra[j]);
            } else {
                arm_ok = false;
            }
        }
        if (!arm_ok || !w.empty())
            return false;
    }
    return true;
}

static bool inactive_lanes_unobserved_rec(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                                          ValueId root, ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                                          const std::unordered_set<BlockId>* ignore_blocks,
                                          const std::vector<BlockId>* def_blk_ptr,
                                          const std::unordered_set<ValueId>* ignore_users, int depth,
                                          std::unordered_map<uint64_t, int>& memo, int& total_steps);

bool is_inactive_fallback_only(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                               ValueId init_v, ValueId entry_exec, const std::unordered_set<BlockId>& loop_body,
                               const std::vector<BlockId>& def_blk, const std::unordered_set<ValueId>* ignore_users,
                               TraceLog dbg) {
    const bool undef_ok = is_undef_init(m, init_v, entry_exec);
    const std::unordered_set<ValueId> empty_dead;
    const auto& dset = ignore_users ? *ignore_users : empty_dead;
    std::unordered_map<ValueId, TaintNodeState> node_state;
    std::unordered_set<ValueId> in_work;
    std::deque<ValueId> work;
    std::unordered_map<uint64_t, bool> skip_cache;
    std::unordered_map<uint64_t, bool> top_ilu_cache;
    int ilu_total_steps = 0;
    const int ilu_cap = (m.blocks.size() >= 1000) ? 16384 : 4096;
    const int step_cap = (m.blocks.size() >= 1000) ? 4096 : 1024;
    auto ilu_check = [&](ValueId r, ValueId g) -> bool {
        if (!g)
            return false;
        const uint64_t k = (uint64_t(r) << 32) | uint64_t(g);
        if (auto it = top_ilu_cache.find(k); it != top_ilu_cache.end())
            return it->second;
        if (ilu_total_steps >= ilu_cap)
            return false;
        std::unordered_map<uint64_t, int> memo;
        int call_steps = 0;
        const bool res =
            inactive_lanes_unobserved_rec(m, users, r, g, dset, nullptr, nullptr, nullptr, 0, memo, call_steps);
        ilu_total_steps += call_steps;
        top_ilu_cache[k] = res;
        return res;
    };
    auto enqueue = [&](ValueId v, TaintNodeState st) {
        auto it = node_state.find(v);
        if (it == node_state.end()) {
            node_state.emplace(v, std::move(st));
            if (in_work.insert(v).second)
                work.push_back(v);
        } else if (merge_taint_state(m, it->second, st)) {
            if (in_work.insert(v).second)
                work.push_back(v);
        }
    };
    struct DeferredCoupled {
        ValueId cur;
        ValueId user;
        ValueId guard;
    };
    std::vector<DeferredCoupled> deferred_coupled;
    std::unordered_set<uint64_t> un_deferred;
    TaintNodeState init_st;
    init_st.has_undef = undef_ok;
    enqueue(root, std::move(init_st));
    int steps = 0;
    for (;;) {
        while (!work.empty()) {
            if (++steps > step_cap)
                return false;
            const ValueId cur = work.front();
            work.pop_front();
            in_work.erase(cur);
            const TaintNodeState cur_st = node_state[cur];
            const bool has_undef = cur_st.has_undef;
            const std::vector<ValueId>& ov_guards = cur_st.ov_guards;
            const uint64_t written_lanes = cur_st.written_lanes;
            const uint64_t ov_h = hash_ov_guards(ov_guards);
            auto guard_skips_entry = [&](ValueId g, ValueId u_for_coupled = 0) -> bool {
                if (!g)
                    return false;
                const uint64_t skey = (uint64_t(g) << 32) ^ ov_h;
                bool res = false;
                if (auto sit = skip_cache.find(skey); sit != skip_cache.end()) {
                    res = sit->second;
                } else {
                    res = ov_covers_guard(m, ov_guards, g) || b1_disjoint(m, g, entry_exec) ||
                          b1_disjoint(m, entry_exec, g);
                    skip_cache[skey] = res;
                }
                if (res)
                    return true;
                if (u_for_coupled && g < m.insts.size() && m.insts[g].op == Op::Phi &&
                    m.insts[g].block == m.insts[cur].block) {
                    const uint64_t ckey = (uint64_t(cur) << 32) | uint64_t(u_for_coupled);
                    if (!un_deferred.count(ckey) && coupled_phi_guard_skips(m, cur, g, entry_exec, root, node_state)) {
                        deferred_coupled.push_back({cur, u_for_coupled, g});
                        return true;
                    }
                }
                return false;
            };
            auto mask_skips_entry = [&](ValueId mv) -> bool {
                if (!mv || mv >= m.insts.size())
                    return false;
                for (ValueId g : ov_guards)
                    if (mask_implies_b1(m, mv, g))
                        return true;
                if (m.insts[mv].op == Op::MaskFromLane && guard_skips_entry(m.insts[mv].args[0]))
                    return true;
                if (m.insts[mv].op == Op::MaskAndN2 && mask_eq_b1(m, m.insts[mv].args[1], entry_exec))
                    return true;
                return false;
            };
            for (ValueId u : users[cur]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                    continue;
                if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                    continue;
                if (ignore_users && ignore_users->count(u))
                    continue;
                const IrInst& uins = m.insts[u];
                if (uins.op == Op::Copy || uins.op == Op::Bitcast) {
                    enqueue(u, {has_undef, ov_guards, written_lanes, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::WriteLane && uins.args[0] == cur && uins.args[1] != cur && uins.args[2] != cur) {
                    uint64_t next_wl = written_lanes;
                    uint32_t lk = 99;
                    if (get_const_u32(m, uins.args[2], lk) && lk < 64u)
                        next_wl |= (1ull << lk);
                    enqueue(u, {has_undef, ov_guards, next_wl, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::ReadLane && uins.args[0] == cur && uins.args[1] != cur) {
                    if (written_lanes) {
                        const uint64_t rmask = readlane_possible_mask(m, uins.args[1]);
                        if (rmask && (rmask & ~written_lanes) == 0ull)
                            continue;
                    }
                    const ValueId lane_src = strip_cast(m, uins.args[1]);
                    if (lane_src && lane_src < m.insts.size() && m.insts[lane_src].op == Op::MaskFirstOne &&
                        mask_skips_entry(m.insts[lane_src].args[0]))
                        continue;
                }
                if (uins.op == Op::ReadFirstLane && uins.args[0] == cur && uins.args[1] &&
                    mask_skips_entry(uins.args[1]))
                    continue;
                if (uins.op == Op::MaskFromLane && uins.args[0] == cur) {
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::MaskLaneBit && uins.args[0] == cur) {
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::MaskAnd) {
                    const ValueId other = (uins.args[0] == cur) ? uins.args[1] : uins.args[0];
                    if (mask_skips_entry(other))
                        continue;
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::MaskAndN2 && uins.args[1] == cur && mask_skips_entry(uins.args[0]))
                    continue;
                if (uins.op == Op::LAnd) {
                    if ((uins.args[0] != cur && guard_skips_entry(uins.args[0], u)) ||
                        (uins.args[1] != cur && guard_skips_entry(uins.args[1], u)))
                        continue;
                    enqueue(u, {has_undef, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::Phi) {
                    const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                    std::vector<ValueId> next_ov = ov_guards;
                    if (dg)
                        add_ov_guard(m, next_ov, dg);
                    bool hu = has_undef;
                    if (!hu) {
                        for (size_t k = 0; k + 1 < uins.extra.size(); k += 2) {
                            if (is_undef_init(m, uins.extra[k], 0)) {
                                hu = true;
                                break;
                            }
                        }
                    }
                    if (!next_ov.empty()) {
                        bool done = (hu && dg) || ov_covers_guard(m, next_ov, entry_exec);
                        if (!done) {
                            for (ValueId g : next_ov) {
                                if (ilu_check(u, g)) {
                                    done = true;
                                    break;
                                }
                            }
                        }
                        if (done)
                            continue;
                    }
                    const uint64_t next_wl =
                        phi_preserves_written_lanes(m, u, cur, written_lanes) ? written_lanes : 0ull;
                    enqueue(u, {hu, std::move(next_ov), next_wl, UINT32_MAX, 0});
                    continue;
                }
                if (uins.op == Op::LaneSelect) {
                    if (uins.args[2] == cur && uins.args[1] != cur) {
                        if (b1_implies(m, entry_exec, uins.args[0]) || has_undef || ilu_check(u, uins.args[0]))
                            continue;
                        if (ov_guards.empty() && only_dead_vgpr_carryover(m, users, u, entry_exec, dset, nullptr,
                                                                          nullptr, nullptr, uins.args[0]))
                            continue;
                        std::vector<ValueId> next_ov = ov_guards;
                        add_ov_guard(m, next_ov, uins.args[0]);
                        const ValueId wf_e = waterfall_overwrite_exec(m, users, cur, u, uins.args[0]);
                        if (wf_e)
                            add_ov_guard(m, next_ov, wf_e);
                        bool done = ov_covers_guard(m, next_ov, entry_exec);
                        if (!done) {
                            for (ValueId g : next_ov) {
                                if (ilu_check(u, g)) {
                                    done = true;
                                    break;
                                }
                            }
                        }
                        if (done)
                            continue;
                        const ValueId e = uins.args[0];
                        if (e < m.insts.size() && m.insts[e].op == Op::Phi && m.insts[e].extra.size() == 4) {
                            const IrInst& ep = m.insts[e];
                            bool covered = false;
                            for (ValueId eu_phi : users[u]) {
                                if (eu_phi >= m.insts.size() || m.insts[eu_phi].op != Op::Phi ||
                                    m.insts[eu_phi].extra.size() != 4)
                                    continue;
                                const IrInst& xp = m.insts[eu_phi];
                                for (int s = 0; s < 2 && !covered; ++s) {
                                    if (xp.extra[s * 2] == u) {
                                        const BlockId latch_b = BlockId(xp.extra[s * 2 + 1]);
                                        const BlockId pre_b = BlockId(xp.extra[(1 - s) * 2 + 1]);
                                        const ValueId init_e = phi_incoming(ep, pre_b);
                                        if (init_e && phi_incoming(ep, latch_b) != 0) {
                                            add_ov_guard(m, next_ov, init_e);
                                            if (ov_covers_guard(m, next_ov, entry_exec) || ilu_check(u, init_e))
                                                covered = true;
                                        }
                                    }
                                }
                            }
                            if (covered)
                                continue;
                        }
                        enqueue(u, {has_undef, std::move(next_ov), 0ull, UINT32_MAX, 0});
                        continue;
                    }
                    if (uins.args[1] == cur && uins.args[2] != cur && guard_skips_entry(uins.args[0], u))
                        continue; // every active lane read by uins was overwritten or is disjoint from entry_exec
                    if (uins.args[1] == cur) {
                        enqueue(u, {has_undef, ov_guards, 0ull, UINT32_MAX, 0});
                        continue;
                    }
                    if (uins.args[0] == cur) {
                        enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                        continue;
                    }
                    if (dbg)
                        dbg.printf("[rayquery]     iifo fail(ls) cur=%%%u u=%%%u(%s@bb%u) ov=%%%u\n", cur, u,
                                   op_name(uins.op), def_blk[u], ov_guards.empty() ? 0u : ov_guards.front());
                    return false;
                }
                if (uins.op == Op::Select && uins.args[1] == cur && uins.args[2] != cur &&
                    guard_skips_entry(uins.args[0], u))
                    continue;
                if (((uins.op == Op::BufLoad || uins.op == Op::BufLoadFmt || uins.op == Op::BufStore ||
                      uins.op == Op::BufStoreFmt || uins.op == Op::BufAtomic) &&
                     uins.extra.size() >= 4 && guard_skips_entry(uins.extra[3], u)) ||
                    ((uins.op == Op::ImgSample || uins.op == Op::ImgLoad || uins.op == Op::ImgGetResinfo ||
                      uins.op == Op::ImgStore || uins.op == Op::ImgAtomic || uins.op == Op::BvhIntersect ||
                      uins.op == Op::RayQuery || uins.op == Op::RayQueryInit || uins.op == Op::RayQueryInfo) &&
                     uins.args[0] != cur && guard_skips_entry(uins.args[0], u)) ||
                    ((uins.op == Op::GlobalLoad || uins.op == Op::GlobalStore || uins.op == Op::GlobalAtomic) &&
                     uins.extra.size() >= 1 && guard_skips_entry(uins.extra[0], u)) ||
                    ((uins.op == Op::LdsWrite || uins.op == Op::LdsAtomic) && guard_skips_entry(uins.args[3], u)) ||
                    (uins.op == Op::LdsRead && guard_skips_entry(uins.args[1], u)))
                    continue;
                if (uins.op == Op::Select || is_lane_local_pure_alu(uins.op)) {
                    enqueue(u, {has_undef, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (dbg)
                    dbg.printf("[rayquery]     iifo fail cur=%%%u u=%%%u(%s@bb%u) ov=%%%u\n", cur, u, op_name(uins.op),
                               def_blk[u], ov_guards.empty() ? 0u : ov_guards.front());
                return false;
            }
        }
        // Global fixed-point verification of every coupled-Phi skipped edge against the converged `node_state`.
        bool any_requeued = false;
        std::vector<DeferredCoupled> still_ok;
        still_ok.reserve(deferred_coupled.size());
        for (const auto& dc : deferred_coupled) {
            const uint64_t ckey = (uint64_t(dc.cur) << 32) | uint64_t(dc.user);
            if (un_deferred.count(ckey))
                continue;
            if (coupled_phi_guard_skips(m, dc.cur, dc.guard, entry_exec, root, node_state)) {
                still_ok.push_back(dc);
            } else {
                un_deferred.insert(ckey);
                if (in_work.insert(dc.cur).second)
                    work.push_back(dc.cur);
                any_requeued = true;
            }
        }
        deferred_coupled = std::move(still_ok);
        if (!any_requeued)
            return true;
    }
}

// Match the DXC bvh64 TLAS descriptor base extraction:

static bool inactive_lanes_unobserved_rec(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                                          ValueId root, ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                                          const std::unordered_set<BlockId>* ignore_blocks,
                                          const std::vector<BlockId>* def_blk_ptr,
                                          const std::unordered_set<ValueId>* ignore_users, int depth,
                                          std::unordered_map<uint64_t, int>& memo, int& total_steps) {
    const int step_cap = (m.blocks.size() >= 1000) ? 1024 : 512;
    const int tot_cap = (m.blocks.size() >= 1000) ? 4096 : 2048;
    if (!ls_exec || depth > 12 || total_steps >= tot_cap)
        return false;
    const uint64_t mkey = (uint64_t(root) << 32) | uint64_t(ls_exec);
    auto mit = memo.find(mkey);
    if (mit != memo.end())
        return mit->second > 0;
    memo[mkey] = 1; // optimistic on cycle; updated to 0 if any branch fails
    std::unordered_set<ValueId> vis;
    std::vector<ValueId> work{root};
    int steps = 0;
    while (!work.empty()) {
        if (++steps > step_cap || ++total_steps > tot_cap) {
            memo[mkey] = 0;
            return false;
        }
        const ValueId cur = work.back();
        work.pop_back();
        if (!vis.insert(cur).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || dead.count(u))
                continue;
            if (ignore_users && ignore_users->count(u))
                continue;
            if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[u] != UINT32_MAX &&
                ignore_blocks->count((*def_blk_ptr)[u]))
                continue;
            const IrInst& ui = m.insts[u];
            // Predicated memory/image/LDS/BVH ops only read `cur` on lanes where their exec predicate holds.
            if ((ui.op == Op::BufLoad || ui.op == Op::BufLoadFmt || ui.op == Op::BufStore || ui.op == Op::BufStoreFmt ||
                 ui.op == Op::BufAtomic) &&
                ui.extra.size() >= 4 && b1_implies(m, ui.extra[3], ls_exec))
                continue;
            if ((ui.op == Op::ImgSample || ui.op == Op::ImgLoad || ui.op == Op::ImgGetResinfo ||
                 ui.op == Op::ImgStore || ui.op == Op::ImgAtomic || ui.op == Op::BvhIntersect ||
                 ui.op == Op::RayQuery || ui.op == Op::RayQueryInit || ui.op == Op::RayQueryInfo) &&
                ui.args[0] != cur && b1_implies(m, ui.args[0], ls_exec))
                continue;
            if ((ui.op == Op::GlobalLoad || ui.op == Op::GlobalStore || ui.op == Op::GlobalAtomic) &&
                ui.extra.size() >= 1 && b1_implies(m, ui.extra[0], ls_exec))
                continue;
            if (ui.op == Op::SLoad && ui.args[3] && b1_implies(m, ui.args[3], ls_exec))
                continue;
            if (ui.op == Op::LdsRead && ui.args[1] && b1_implies(m, ui.args[1], ls_exec))
                continue;
            if ((ui.op == Op::LdsWrite || ui.op == Op::LdsAtomic) && ui.args[3] && b1_implies(m, ui.args[3], ls_exec))
                continue;
            if (ui.op == Op::ReadFirstLane && ui.args[1] && mask_implies_b1(m, ui.args[1], ls_exec))
                continue;
            if (ui.op == Op::ReadLane && ui.args[0] == cur && ui.args[1] != cur) {
                const ValueId lane_src = strip_cast(m, ui.args[1]);
                if (lane_src && lane_src < m.insts.size() && m.insts[lane_src].op == Op::MaskFirstOne &&
                    mask_implies_b1(m, m.insts[lane_src].args[0], ls_exec))
                    continue;
            }
            if (ui.op == Op::MaskFromLane && ui.args[0] == cur) {
                work.push_back(u);
                continue;
            }
            if (ui.op == Op::MaskAnd) {
                const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                if (mask_implies_b1(m, other, ls_exec))
                    continue;
                work.push_back(u);
                continue;
            }
            if (ui.op == Op::MaskAndN2 && ui.args[1] == cur && mask_implies_b1(m, ui.args[0], ls_exec))
                continue;
            if (ui.op == Op::LAnd) {
                const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                if (b1_implies(m, other, ls_exec))
                    continue; // on !ls_exec, other is false, so LAnd is always false regardless of cur!
                work.push_back(u);
                continue;
            }
            if (ui.op == Op::LaneSelect && ui.args[1] == cur && b1_implies(m, ui.args[0], ls_exec))
                continue;
            if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                if (b1_implies(m, ls_exec, ui.args[0]) ||
                    inactive_lanes_unobserved_rec(m, users, u, ui.args[0], dead, ignore_blocks, def_blk_ptr,
                                                  ignore_users, depth + 1, memo, total_steps))
                    continue;
                if (ValueId comb = complement_union_guard(m, ls_exec, ui.args[0]);
                    comb && inactive_lanes_unobserved_rec(m, users, u, comb, dead, ignore_blocks, def_blk_ptr,
                                                          ignore_users, depth + 1, memo, total_steps))
                    continue;
                // Complementary if/else overwrite: u = lane_select(p, _, cur), and every live user of u is a
                // complement-overwrite merge Phi covering `outer` (p || (outer && !p) == outer) whose `!outer` lanes
                // are unobserved (or another complement `lane_select(land(outer, lnot(p)), _, u)`).
                {
                    bool all_comp = !users[u].empty();
                    for (ValueId uu : users[u]) {
                        if (uu >= m.insts.size() || (m.insts[uu].flags & IF_Dead) || dead.count(uu))
                            continue;
                        if (ignore_users && ignore_users->count(uu))
                            continue;
                        if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[uu] != UINT32_MAX &&
                            ignore_blocks->count((*def_blk_ptr)[uu]))
                            continue;
                        const IrInst& uui = m.insts[uu];
                        if (uui.op == Op::Phi) {
                            const ValueId outer = phi_complement_overwrite_guard(m, uu, u, ui.args[0]);
                            if (outer &&
                                (b1_implies(m, ls_exec, outer) ||
                                 inactive_lanes_unobserved_rec(m, users, uu, outer, dead, ignore_blocks, def_blk_ptr,
                                                               ignore_users, depth + 1, memo, total_steps)))
                                continue;
                        }
                        if (uui.op == Op::LaneSelect && uui.args[2] == u && uui.args[1] != u &&
                            uui.args[0] < m.insts.size() && m.insts[uui.args[0]].op == Op::LAnd) {
                            ValueId outer = 0;
                            for (int k = 0; k < 2; ++k) {
                                const ValueId neg = m.insts[uui.args[0]].args[k];
                                if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot &&
                                    m.insts[neg].args[0] == ui.args[0])
                                    outer = m.insts[uui.args[0]].args[1 - k];
                            }
                            if (outer &&
                                (b1_implies(m, ls_exec, outer) ||
                                 inactive_lanes_unobserved_rec(m, users, uu, outer, dead, ignore_blocks, def_blk_ptr,
                                                               ignore_users, depth + 1, memo, total_steps)))
                                continue;
                        }
                        all_comp = false;
                        break;
                    }
                    if (all_comp)
                        continue;
                }
                // Do-while loop overwrite: cur = Phi([x_in, pre], [u, latch]) and e = Phi([init_e, pre], [e_back,
                // latch]) in the same loop header => iteration 0 unconditionally overwrites all `init_e` lanes!
                const ValueId e = ui.args[0];
                if (ValueId wf_e = waterfall_overwrite_exec(m, users, cur, u, e)) {
                    if (b1_implies(m, ls_exec, wf_e) ||
                        inactive_lanes_unobserved_rec(m, users, u, wf_e, dead, ignore_blocks, def_blk_ptr, ignore_users,
                                                      depth + 1, memo, total_steps))
                        continue;
                }
                if (cur < m.insts.size() && m.insts[cur].op == Op::Phi && e < m.insts.size() &&
                    m.insts[e].op == Op::Phi && m.insts[cur].extra.size() == 4 && m.insts[e].extra.size() == 4) {
                    const IrInst& cp = m.insts[cur];
                    const IrInst& ep = m.insts[e];
                    for (int s = 0; s < 2; ++s) {
                        if (cp.extra[s * 2] == u) {
                            const BlockId latch_b = BlockId(cp.extra[s * 2 + 1]);
                            const BlockId pre_b = BlockId(cp.extra[(1 - s) * 2 + 1]);
                            const ValueId init_e = phi_incoming(ep, pre_b);
                            if (init_e && phi_incoming(ep, latch_b) != 0 &&
                                inactive_lanes_unobserved_rec(m, users, u, init_e, dead, ignore_blocks, def_blk_ptr,
                                                              ignore_users, depth + 1, memo, total_steps)) {
                                goto ls_covered;
                            }
                        }
                    }
                }
                work.push_back(u);
                continue;
            ls_covered:
                continue;
            }
            if (ui.op == Op::Select) {
                if (ui.args[1] == cur && ui.args[0] != cur && ui.args[2] != cur && b1_implies(m, ui.args[0], ls_exec))
                    continue;
                work.push_back(u);
                continue;
            }
            // Pure lane-local ALU / Copy / Bitcast / Phi: each lane only depends on its own lane's inputs.
            if (ui.op == Op::Phi) {
                const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                if (dg) {
                    const ValueId comb = complement_union_guard(m, ls_exec, dg);
                    if (comb && inactive_lanes_unobserved_rec(m, users, u, comb, dead, ignore_blocks, def_blk_ptr,
                                                              ignore_users, depth + 1, memo, total_steps))
                        continue;
                    if (inactive_lanes_unobserved_rec(m, users, u, dg, dead, ignore_blocks, def_blk_ptr, ignore_users,
                                                      depth + 1, memo, total_steps))
                        continue;
                }
                work.push_back(u);
                continue;
            }
            if (is_lane_local_pure_alu(ui.op)) {
                work.push_back(u);
                continue;
            }
            memo[mkey] = 0;
            return false;
        }
    }
    return true;
}

bool inactive_lanes_unobserved(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                               ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                               const std::unordered_set<BlockId>* ignore_blocks,
                               const std::vector<BlockId>* def_blk_ptr, const std::unordered_set<ValueId>* ignore_users,
                               int depth) {
    std::unordered_map<uint64_t, int> memo;
    int total_steps = 0;
    return inactive_lanes_unobserved_rec(m, users, root, ls_exec, dead, ignore_blocks, def_blk_ptr, ignore_users, depth,
                                         memo, total_steps);
}

bool only_dead_vgpr_carryover(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                              ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                              const std::unordered_set<BlockId>* ignore_blocks, const std::vector<BlockId>* def_blk_ptr,
                              const std::unordered_set<ValueId>* ignore_users, ValueId init_ov_guard) {
    std::unordered_map<uint64_t, bool> top_ilu_cache;
    int ilu_total_steps = 0;
    const int ilu_cap = (m.blocks.size() >= 1000) ? 16384 : 4096;
    const int step_cap = (m.blocks.size() >= 1000) ? 4096 : 1024;
    auto ilu_check = [&](ValueId r, ValueId g) -> bool {
        if (!g)
            return false;
        const uint64_t k = (uint64_t(r) << 32) | uint64_t(g);
        if (auto it = top_ilu_cache.find(k); it != top_ilu_cache.end())
            return it->second;
        if (ilu_total_steps >= ilu_cap)
            return false;
        std::unordered_map<uint64_t, int> memo;
        int call_steps = 0;
        const bool res = inactive_lanes_unobserved_rec(m, users, r, g, dead, ignore_blocks, def_blk_ptr, ignore_users,
                                                       0, memo, call_steps);
        ilu_total_steps += call_steps;
        top_ilu_cache[k] = res;
        return res;
    };
    if (init_ov_guard && ilu_check(root, init_ov_guard))
        return true;
    // Prove that `val` can never equal `k_val` on any lane satisfying `exec`.
    auto val_never_eq_const_on = [&](auto&& self, ValueId v, uint32_t k_val, ValueId exec, int d) -> bool {
        v = strip_cast(m, v);
        if (!v || v >= m.insts.size() || d > 8)
            return false;
        uint32_t cv = 0;
        if (get_const_u32(m, v, cv))
            return cv != k_val;
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::LaneSelect) {
            if (b1_implies(m, exec, vi.args[0]))
                return self(self, vi.args[1], k_val, exec, d + 1);
            if (b1_disjoint(m, exec, vi.args[0]) || b1_disjoint(m, vi.args[0], exec))
                return self(self, vi.args[2], k_val, exec, d + 1);
            return self(self, vi.args[1], k_val, exec, d + 1) && self(self, vi.args[2], k_val, exec, d + 1);
        }
        if (vi.op == Op::Select)
            return self(self, vi.args[1], k_val, exec, d + 1) && self(self, vi.args[2], k_val, exec, d + 1);
        return false;
    };
    // If block `B` branches to a single-block diamond arm `active_blk` under `guard_b1` where `guard_b1` requires
    // `flag_phi == k_val` for a Phi `flag_phi` in `B`, and on every predecessor `P` in `tainted_preds` `flag_phi` is
    // provably != `k_val` on `ls_exec`, then `active_blk` is unreachable on all `(ls_exec, tainted_preds)` lanes.
    auto find_unreachable_diamond_arm = [&](BlockId B, const std::vector<BlockId>& tainted_preds) -> BlockId {
        if (!ls_exec || B >= m.blocks.size() || tainted_preds.empty())
            return UINT32_MAX;
        const IrBlock& blk = m.blocks[B];
        if (!blk.term || (m.insts[blk.term].flags & IF_Dead) || m.insts[blk.term].op != Op::CondBranch ||
            blk.succs.size() != 2)
            return UINT32_MAX;
        // Fast O(1) structural pre-check: at least one successor must be a strict 1-block diamond arm to the other.
        auto is_1blk_arm = [&](BlockId arm, BlockId other) -> bool {
            return arm < m.blocks.size() && !m.blocks[arm].dead && m.blocks[arm].succs.size() == 1 &&
                   m.blocks[arm].succs[0] == other;
        };
        if (!is_1blk_arm(blk.succs[0], blk.succs[1]) && !is_1blk_arm(blk.succs[1], blk.succs[0]))
            return UINT32_MAX;
        ValueId guard_b1 = 0;
        BlockId active_blk = UINT32_MAX, skip_blk = UINT32_MAX;
        if (!extract_cbr_lane_guard(m, B, guard_b1, active_blk, skip_blk)) {
            const IrInst& ti = m.insts[blk.term];
            const BlockId t_blk = BlockId(ti.imm & 0xffffffffu);
            const BlockId f_blk = BlockId(ti.imm >> 32);
            ValueId cond = ti.args[0];
            bool inv = false;
            if (cond && cond < m.insts.size() && m.insts[cond].op == Op::LNot) {
                inv = true;
                cond = m.insts[cond].args[0];
            }
            if (!cond || cond >= m.insts.size() || m.insts[cond].ty != Ty::B1)
                return UINT32_MAX;
            guard_b1 = cond;
            active_blk = inv ? f_blk : t_blk;
            skip_blk = inv ? t_blk : f_blk;
        }
        if (active_blk >= m.blocks.size() || m.blocks[active_blk].dead)
            return UINT32_MAX;
        // Require `active_blk` to be a strict 1-block diamond arm (sole live pred `B`, sole live succ `skip_blk`).
        uint32_t live_preds = 0;
        for (BlockId p : m.blocks[active_blk].preds) {
            if (p < m.blocks.size() && !m.blocks[p].dead) {
                if (p != B)
                    return UINT32_MAX;
                ++live_preds;
            }
        }
        if (live_preds != 1 || m.blocks[active_blk].succs.size() != 1 || m.blocks[active_blk].succs[0] != skip_blk)
            return UINT32_MAX;
        // Collect LAnd leaves of `guard_b1` and look for `ICmp(EQ, flag_phi, const_k)` where `flag_phi` is in `B`.
        std::vector<ValueId> gw{guard_b1};
        std::unordered_set<ValueId> gvis;
        for (int s = 0; !gw.empty() && s < 16; ++s) {
            const ValueId g = gw.back();
            gw.pop_back();
            if (!g || g >= m.insts.size() || !gvis.insert(g).second)
                continue;
            const IrInst& gi = m.insts[g];
            if (gi.op == Op::Copy) {
                gw.push_back(gi.args[0]);
            } else if (gi.op == Op::LAnd) {
                gw.push_back(gi.args[0]);
                gw.push_back(gi.args[1]);
            } else if (gi.op == Op::ICmp && (gi.sub & 7u) == uint32_t(CmpPred::EQ)) {
                for (int side = 0; side < 2; ++side) {
                    uint32_t k_val = 0;
                    if (!get_const_u32(m, gi.args[side], k_val))
                        continue;
                    const ValueId fphi = strip_cast(m, gi.args[1 - side]);
                    if (!fphi || fphi >= m.insts.size() || m.insts[fphi].op != Op::Phi || m.insts[fphi].block != B)
                        continue;
                    bool all_never = true;
                    for (BlockId tp : tainted_preds) {
                        const ValueId inc = phi_incoming(m.insts[fphi], tp);
                        if (!inc || !val_never_eq_const_on(val_never_eq_const_on, inc, k_val, ls_exec, 0)) {
                            all_never = false;
                            break;
                        }
                    }
                    if (all_never)
                        return active_blk;
                }
            }
        }
        return UINT32_MAX;
    };
    // On-demand coupled predecessor overwrite check: compute the exact forward-reachable set from `root`
    // (bounded depth through Copy/Bitcast/Phi/LaneSelect/Select, stopping at `v_cur` and skipping `dead`/`skip_blk`),
    // then verify that on every reaching Phi-predecessor arm carrying a reachable value, the companion B1 Phi `e`
    // in the same block is implied by `ls_exec`.
    auto coupled_exec_implies = [&](ValueId v_cur, ValueId e_cur, BlockId skip_blk) -> bool {
        if (!ls_exec || !e_cur || e_cur >= m.insts.size() || m.insts[e_cur].op != Op::Phi)
            return false;
        if (b1_implies(m, ls_exec, e_cur))
            return true;
        // Forward BFS from `root` up to depth 8 over value-carrying ops, stopping expansion at `v_cur`.
        std::unordered_set<ValueId> fwd_reach;
        std::vector<std::pair<ValueId, int>> fw{{root, 0}};
        const ValueId v_stop = strip_cast(m, v_cur);
        for (size_t qi = 0; qi < fw.size(); ++qi) {
            const auto [x, d] = fw[qi];
            if (!fwd_reach.insert(x).second)
                continue;
            if (fwd_reach.size() > 512)
                return false; // conservative
            if (x == v_cur || x == v_stop || d >= 8)
                continue;
            for (ValueId u : users[x]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || dead.count(u))
                    continue;
                if (ignore_users && ignore_users->count(u))
                    continue;
                if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[u] != UINT32_MAX &&
                    ignore_blocks->count((*def_blk_ptr)[u]))
                    continue;
                if (skip_blk != UINT32_MAX && m.insts[u].block == skip_blk)
                    continue;
                const Op uop = m.insts[u].op;
                if (uop == Op::Copy || uop == Op::Bitcast || uop == Op::Phi || uop == Op::LaneSelect ||
                    uop == Op::Select)
                    fw.push_back({u, d + 1});
            }
        }
        auto rec = [&](auto&& self, ValueId vc, ValueId ec, int depth) -> bool {
            if (!ec || depth > 4)
                return false;
            if (b1_implies(m, ls_exec, ec))
                return true;
            ValueId v = strip_cast(m, vc);
            if (!v || v >= m.insts.size() || ec >= m.insts.size() || m.insts[ec].op != Op::Phi)
                return false;
            const BlockId eb = m.insts[ec].block;
            for (int d = 0; d < 4 && v && v < m.insts.size() && !(m.insts[v].op == Op::Phi && m.insts[v].block == eb);
                 ++d) {
                v = strip_cast(m, v);
                if (v < m.insts.size() && m.insts[v].op == Op::LaneSelect && m.insts[v].block == eb &&
                    m.insts[v].args[2])
                    v = m.insts[v].args[2];
                else
                    break;
            }
            if (!v || v >= m.insts.size() || m.insts[v].op != Op::Phi || m.insts[v].block != eb)
                return false;
            const IrInst& vp = m.insts[v];
            const IrInst& ep = m.insts[ec];
            bool saw_tainted = false;
            for (size_t k = 0; k + 1 < vp.extra.size(); k += 2) {
                const ValueId inc_v = vp.extra[k];
                const BlockId pred_b = BlockId(vp.extra[k + 1]);
                if (skip_blk != UINT32_MAX && pred_b == skip_blk)
                    continue;
                if (!fwd_reach.count(inc_v) && !fwd_reach.count(strip_cast(m, inc_v)))
                    continue;
                saw_tainted = true;
                const ValueId inc_e = phi_incoming(ep, pred_b);
                if (!inc_e)
                    return false;
                if (!self(self, inc_v, inc_e, depth + 1))
                    return false;
            }
            return saw_tainted;
        };
        return rec(rec, v_cur, e_cur, 0);
    };
    std::unordered_map<ValueId, TaintNodeState> node_state;
    std::unordered_set<ValueId> in_work;
    std::deque<ValueId> work;
    std::unordered_map<uint64_t, bool> skip_cache;
    auto enqueue = [&](ValueId v, TaintNodeState st) {
        auto it = node_state.find(v);
        if (it == node_state.end()) {
            node_state.emplace(v, std::move(st));
            if (in_work.insert(v).second)
                work.push_back(v);
        } else if (merge_taint_state(m, it->second, st)) {
            if (in_work.insert(v).second)
                work.push_back(v);
        }
    };
    struct DeferredCoupled {
        ValueId cur;
        ValueId user;
        ValueId guard;
    };
    std::vector<DeferredCoupled> deferred_coupled;
    std::unordered_set<uint64_t> un_deferred;
    TaintNodeState init_st;
    if (init_ov_guard)
        init_st.ov_guards.push_back(init_ov_guard);
    enqueue(root, std::move(init_st));
    int steps = 0;
    for (;;) {
        while (!work.empty()) {
            if (++steps > step_cap)
                return false;
            const ValueId cur = work.front();
            work.pop_front();
            in_work.erase(cur);
            const TaintNodeState cur_st = node_state[cur];
            const bool has_undef = cur_st.has_undef;
            const std::vector<ValueId>& ov_guards = cur_st.ov_guards;
            const uint64_t written_lanes = cur_st.written_lanes;
            const BlockId unreach_blk = cur_st.unreach_blk;
            const uint64_t ov_h = hash_ov_guards(ov_guards);
            auto guard_skips_tainted = [&](ValueId g, ValueId u_for_coupled = 0) -> bool {
                if (!g)
                    return false;
                if (g == ls_exec && ov_guards.empty())
                    return false;
                const uint64_t skey = (uint64_t(g) << 32) ^ ov_h;
                bool res = false;
                if (auto sit = skip_cache.find(skey); sit != skip_cache.end()) {
                    res = sit->second;
                } else {
                    res = ov_covers_guard(m, ov_guards, g) ||
                          (ls_exec && g != ls_exec && (b1_disjoint(m, g, ls_exec) || b1_disjoint(m, ls_exec, g)));
                    skip_cache[skey] = res;
                }
                if (res)
                    return true;
                if (u_for_coupled && g < m.insts.size() && m.insts[g].op == Op::Phi &&
                    m.insts[g].block == m.insts[cur].block) {
                    const uint64_t ckey = (uint64_t(cur) << 32) | uint64_t(u_for_coupled);
                    if (!un_deferred.count(ckey) && coupled_phi_guard_skips(m, cur, g, ls_exec, root, node_state)) {
                        deferred_coupled.push_back({cur, u_for_coupled, g});
                        return true;
                    }
                }
                return false;
            };
            auto mask_skips_tainted = [&](ValueId mv) -> bool {
                if (!mv || mv >= m.insts.size())
                    return false;
                for (ValueId g : ov_guards)
                    if (mask_implies_b1(m, mv, g))
                        return true;
                if (m.insts[mv].op == Op::MaskFromLane && guard_skips_tainted(m.insts[mv].args[0]))
                    return true;
                if (ls_exec && m.insts[mv].op == Op::MaskAndN2 && mask_eq_b1(m, m.insts[mv].args[1], ls_exec))
                    return true;
                return false;
            };
            for (ValueId u : users[cur]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || dead.count(u))
                    continue;
                if (ignore_users && ignore_users->count(u))
                    continue;
                if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[u] != UINT32_MAX &&
                    ignore_blocks->count((*def_blk_ptr)[u]))
                    continue;
                if (unreach_blk != UINT32_MAX && m.insts[u].block == unreach_blk)
                    continue;
                const IrInst& ui = m.insts[u];
                if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                    enqueue(u, {has_undef, ov_guards, written_lanes, unreach_blk, 0});
                    continue;
                }
                if (ui.op == Op::WriteLane && ui.args[0] == cur && ui.args[1] != cur && ui.args[2] != cur) {
                    uint64_t next_wl = written_lanes;
                    uint32_t lk = 99;
                    if (get_const_u32(m, ui.args[2], lk) && lk < 64u)
                        next_wl |= (1ull << lk);
                    enqueue(u, {has_undef, ov_guards, next_wl, UINT32_MAX, 0});
                    continue;
                }
                if (ui.op == Op::ReadLane && ui.args[0] == cur && ui.args[1] != cur) {
                    if (written_lanes) {
                        const uint64_t rmask = readlane_possible_mask(m, ui.args[1]);
                        if (rmask && (rmask & ~written_lanes) == 0ull)
                            continue;
                    }
                    const ValueId lane_src = strip_cast(m, ui.args[1]);
                    if (lane_src && lane_src < m.insts.size() && m.insts[lane_src].op == Op::MaskFirstOne &&
                        mask_skips_tainted(m.insts[lane_src].args[0]))
                        continue;
                }
                if (ui.op == Op::ReadFirstLane && ui.args[0] == cur && ui.args[1] && mask_skips_tainted(ui.args[1]))
                    continue;
                if (ui.op == Op::MaskFromLane && ui.args[0] == cur) {
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (ui.op == Op::MaskLaneBit && ui.args[0] == cur) {
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (ui.op == Op::MaskAnd) {
                    const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
                    if (mask_skips_tainted(other))
                        continue;
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                if (ui.op == Op::MaskAndN2 && ui.args[1] == cur && mask_skips_tainted(ui.args[0]))
                    continue;
                if (ui.op == Op::Phi) {
                    const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                    std::vector<ValueId> next_ov = ov_guards;
                    if (dg)
                        add_ov_guard(m, next_ov, dg);
                    if (!next_ov.empty()) {
                        bool done = (has_undef && dg) || (ls_exec && ov_covers_guard(m, next_ov, ls_exec));
                        if (!done) {
                            for (ValueId ng : next_ov) {
                                const ValueId comb = ls_exec ? complement_union_guard(m, ls_exec, ng) : 0;
                                if (ilu_check(u, comb ? comb : ng)) {
                                    done = true;
                                    break;
                                }
                            }
                        }
                        if (done)
                            continue;
                    }
                    bool hu = has_undef;
                    if (!hu) {
                        for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                            if (is_undef_init(m, ui.extra[k], 0)) {
                                hu = true;
                                break;
                            }
                        }
                    }
                    const uint64_t next_wl =
                        phi_preserves_written_lanes(m, u, cur, written_lanes) ? written_lanes : 0ull;
                    std::vector<BlockId> tainted_preds;
                    for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                        if (ui.extra[k] == cur)
                            tainted_preds.push_back(BlockId(ui.extra[k + 1]));
                    }
                    BlockId next_unreach = find_unreachable_diamond_arm(ui.block, tainted_preds);
                    if (next_unreach == UINT32_MAX && unreach_blk != UINT32_MAX) {
                        for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                            if (BlockId(ui.extra[k + 1]) == unreach_blk) {
                                next_unreach = unreach_blk;
                                break;
                            }
                        }
                    }
                    enqueue(u, {hu, std::move(next_ov), next_wl, next_unreach, 0});
                    continue;
                }
                if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                    const ValueId eff_ls_g = widen_guard_by_dom_skip(m, ui.block, ui.args[0]);
                    if (has_undef || (ls_exec && b1_implies(m, ls_exec, eff_ls_g)) ||
                        coupled_exec_implies(cur, ui.args[0], unreach_blk) || ilu_check(u, eff_ls_g))
                        continue;
                    std::vector<ValueId> next_ov = ov_guards;
                    add_ov_guard(m, next_ov, eff_ls_g);
                    const ValueId wf_e = waterfall_overwrite_exec(m, users, cur, u, ui.args[0]);
                    if (wf_e)
                        add_ov_guard(m, next_ov, wf_e);
                    bool done = (ls_exec && ov_covers_guard(m, next_ov, ls_exec));
                    if (!done) {
                        for (ValueId ng : next_ov) {
                            if (ilu_check(u, ng)) {
                                done = true;
                                break;
                            }
                        }
                    }
                    if (done)
                        continue;
                    {
                        bool all_comp = !users[u].empty();
                        for (ValueId uu : users[u]) {
                            if (uu >= m.insts.size() || (m.insts[uu].flags & IF_Dead) || dead.count(uu))
                                continue;
                            if (ignore_users && ignore_users->count(uu))
                                continue;
                            if (ignore_blocks && def_blk_ptr && (*def_blk_ptr)[uu] != UINT32_MAX &&
                                ignore_blocks->count((*def_blk_ptr)[uu]))
                                continue;
                            const IrInst& uui = m.insts[uu];
                            if (uui.op == Op::Phi) {
                                const ValueId outer = phi_complement_overwrite_guard(m, uu, u, ui.args[0]);
                                if (outer && ((ls_exec && b1_implies(m, ls_exec, outer)) || ilu_check(uu, outer)))
                                    continue;
                            }
                            if (uui.op == Op::LaneSelect && uui.args[2] == u && uui.args[1] != u &&
                                uui.args[0] < m.insts.size() && m.insts[uui.args[0]].op == Op::LAnd) {
                                ValueId outer = 0;
                                for (int k = 0; k < 2; ++k) {
                                    const ValueId neg = m.insts[uui.args[0]].args[k];
                                    if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot &&
                                        m.insts[neg].args[0] == ui.args[0])
                                        outer = m.insts[uui.args[0]].args[1 - k];
                                }
                                if (outer && ((ls_exec && b1_implies(m, ls_exec, outer)) || ilu_check(uu, outer)))
                                    continue;
                            }
                            all_comp = false;
                            break;
                        }
                        if (all_comp)
                            continue;
                    }
                    const ValueId e = ui.args[0];
                    if (cur < m.insts.size() && m.insts[cur].op == Op::Phi && e < m.insts.size() &&
                        m.insts[e].op == Op::Phi && m.insts[cur].extra.size() == 4 && m.insts[e].extra.size() == 4) {
                        const IrInst& cp = m.insts[cur];
                        const IrInst& ep = m.insts[e];
                        bool covered = false;
                        for (int s = 0; s < 2 && !covered; ++s) {
                            if (cp.extra[s * 2] == u) {
                                const BlockId latch_b = BlockId(cp.extra[s * 2 + 1]);
                                const BlockId pre_b = BlockId(cp.extra[(1 - s) * 2 + 1]);
                                const ValueId init_e = phi_incoming(ep, pre_b);
                                if (init_e && phi_incoming(ep, latch_b) != 0) {
                                    add_ov_guard(m, next_ov, init_e);
                                    if ((ls_exec && ov_covers_guard(m, next_ov, ls_exec)) || ilu_check(u, init_e))
                                        covered = true;
                                }
                            }
                        }
                        if (covered)
                            continue;
                    }
                    enqueue(u, {has_undef, std::move(next_ov), 0ull,
                                (ui.block == m.insts[cur].block) ? unreach_blk : UINT32_MAX, 0});
                    continue;
                }
                if (ui.op == Op::LAnd) {
                    if ((ui.args[0] != cur && guard_skips_tainted(ui.args[0], u)) ||
                        (ui.args[1] != cur && guard_skips_tainted(ui.args[1], u)))
                        continue;
                    if (ls_exec) {
                        enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                        continue;
                    }
                }
                if ((ui.op == Op::LaneSelect || ui.op == Op::Select) && ui.args[1] == cur && ui.args[2] != cur &&
                    guard_skips_tainted(ui.args[0], u))
                    continue;
                if (((ui.op == Op::BufLoad || ui.op == Op::BufLoadFmt || ui.op == Op::BufStore ||
                      ui.op == Op::BufStoreFmt || ui.op == Op::BufAtomic) &&
                     ui.extra.size() >= 4 && guard_skips_tainted(ui.extra[3], u)) ||
                    ((ui.op == Op::ImgSample || ui.op == Op::ImgLoad || ui.op == Op::ImgGetResinfo ||
                      ui.op == Op::ImgStore || ui.op == Op::ImgAtomic || ui.op == Op::BvhIntersect ||
                      ui.op == Op::RayQuery || ui.op == Op::RayQueryInit || ui.op == Op::RayQueryInfo) &&
                     ui.args[0] != cur && guard_skips_tainted(ui.args[0], u)) ||
                    ((ui.op == Op::GlobalLoad || ui.op == Op::GlobalStore || ui.op == Op::GlobalAtomic) &&
                     ui.extra.size() >= 1 && guard_skips_tainted(ui.extra[0], u)) ||
                    (ui.op == Op::SLoad && ui.args[3] && guard_skips_tainted(ui.args[3], u)) ||
                    ((ui.op == Op::LdsWrite || ui.op == Op::LdsAtomic) && guard_skips_tainted(ui.args[3], u)) ||
                    (ui.op == Op::LdsRead && guard_skips_tainted(ui.args[1], u)))
                    continue;
                if (ls_exec &&
                    (ui.op == Op::Select || (ui.op == Op::LaneSelect && (ui.args[1] == cur || ui.args[0] == cur)) ||
                     is_lane_local_pure_alu(ui.op))) {
                    enqueue(u, {false, ov_guards, 0ull, UINT32_MAX, 0});
                    continue;
                }
                return false;
            }
        }
        bool any_requeued = false;
        std::vector<DeferredCoupled> still_ok;
        still_ok.reserve(deferred_coupled.size());
        for (const auto& dc : deferred_coupled) {
            const uint64_t ckey = (uint64_t(dc.cur) << 32) | uint64_t(dc.user);
            if (un_deferred.count(ckey))
                continue;
            if (coupled_phi_guard_skips(m, dc.cur, dc.guard, ls_exec, root, node_state)) {
                still_ok.push_back(dc);
            } else {
                un_deferred.insert(ckey);
                if (in_work.insert(dc.cur).second)
                    work.push_back(dc.cur);
                any_requeued = true;
            }
        }
        deferred_coupled = std::move(still_ok);
        if (!any_requeued)
            return true;
    }
}

// Compute the exact set of instructions outside `loop_body` that will become dead once every
// `Bvh4MetaReplacement::old_val` has all its uses replaced. Also records `ls_bypass` pairs
// `(ls_id -> ls.args[2])` for dead metadata-address `LaneSelect`s whose only non-dead users
// are dead VGPR carryovers (e.g. `%3129 = lane_select(exec, inst_off_lo, hit_inst)`).

} // namespace xlat::ir::rq_detail
