// Overwrite-guard, zero-test, and iteration-timeout proofs for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Check if `v` (an escaping hit-node value) is ONLY ever consumed by zero-vs-nonzero tests
// (directly or through Phi/LaneSelect/Copy/Bitcast), never dereferenced or used for its node bits.
// Users in `ignore_users` (e.g., proven dead BVH4 metadata chains that will be replaced) are skipped.
// A `LaneSelect(e, new_v, cur)` (`args[2] == cur`) whose incoming Phi chain merges with `undef`
// (dead physical VGPR reuse after the ray-hit region) does not observe `cur`'s node bits.
bool only_zero_tested(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                      ValueId entry_exec, const std::unordered_set<BlockId>& loop_body,
                      const std::vector<BlockId>& def_blk, const std::unordered_set<ValueId>* ignore_users,
                      ValueId* fail_user) {
    // Track whether each visited value has passed through a Phi with an Undef arm (proving dead VGPR reuse),
    // plus an optional overwrite guard `ov_g` on which `cur` was already overwritten with an untainted value
    // (e.g. `cur = lane_select(ov_g, 0, hit_tri)` followed by `lane_select(e, cur, other)` with `e => ov_g`).
    struct OztState {
        ValueId v;
        bool has_undef;
        ValueId ov_g;
        bool operator<(const OztState& o) const {
            if (v != o.v)
                return v < o.v;
            if (has_undef != o.has_undef)
                return has_undef < o.has_undef;
            return ov_g < o.ov_g;
        }
    };
    const std::unordered_set<ValueId> empty_dead;
    const auto& dset = ignore_users ? *ignore_users : empty_dead;
    std::set<OztState> vis;
    std::vector<OztState> work{{root, false, 0}};
    while (!work.empty()) {
        const auto [cur, has_undef, ov_g] = work.back();
        work.pop_back();
        if (!vis.insert({cur, has_undef, ov_g}).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                continue;
            if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                continue; // intra-loop uses disappear with the loop
            if (ignore_users && ignore_users->count(u))
                continue; // dead after metadata replacement
            const IrInst& uins = m.insts[u];
            if (uins.op == Op::Copy || uins.op == Op::Bitcast) {
                work.push_back({u, has_undef, ov_g});
                continue;
            }
            if (uins.op == Op::Phi) {
                bool phi_has_undef = has_undef;
                if (!phi_has_undef) {
                    for (size_t k = 0; k + 1 < uins.extra.size(); k += 2) {
                        if (is_undef_init(m, uins.extra[k], 0)) {
                            phi_has_undef = true;
                            break;
                        }
                    }
                }
                const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                const ValueId next_ov =
                    (dg && ov_g) ? (complement_union_guard(m, ov_g, dg) ? complement_union_guard(m, ov_g, dg) : dg)
                                 : (dg ? dg : ov_g);
                if ((next_ov && entry_exec && b1_implies(m, entry_exec, next_ov)) ||
                    only_dead_vgpr_carryover(m, users, u, entry_exec, dset, nullptr, nullptr, nullptr, next_ov))
                    continue;
                work.push_back({u, phi_has_undef, next_ov});
                continue;
            }
            if (uins.op == Op::LaneSelect) {
                if (uins.args[0] == cur) {
                    if (fail_user)
                        *fail_user = u;
                    return false;
                }
                if (uins.args[1] == cur && uins.args[2] != cur && ov_g && b1_implies(m, uins.args[0], ov_g))
                    continue; // active lanes of `u` only read the untainted `ov_g` lanes of `cur`
                ValueId next_ov = ov_g;
                if (uins.args[2] == cur && uins.args[1] != cur) {
                    const ValueId comb_ov = ov_g ? complement_union_guard(m, ov_g, uins.args[0]) : 0;
                    next_ov = comb_ov ? comb_ov : uins.args[0];
                    if (has_undef || (entry_exec && b1_implies(m, entry_exec, next_ov)) ||
                        inactive_lanes_unobserved(m, users, u, next_ov, dset) ||
                        only_dead_vgpr_carryover(m, users, u, entry_exec, dset, nullptr, nullptr, nullptr, next_ov))
                        continue; // dead VGPR carryover into an unrelated redefinition
                }
                work.push_back({u, has_undef, next_ov});
                continue;
            }
            if (uins.op == Op::Select) {
                if (uins.args[0] == cur) {
                    if (fail_user)
                        *fail_user = u;
                    return false;
                }
                work.push_back({u, has_undef, ov_g});
                continue;
            }
            if (uins.op == Op::ICmp) {
                const uint32_t pred = uins.sub & 7u;
                // Only EQ (2) or NE (5) against constant 0 preserves exact boolean semantics.
                if (pred != uint32_t(CmpPred::EQ) && pred != uint32_t(CmpPred::NE)) {
                    if (fail_user)
                        *fail_user = u;
                    return false;
                }
                const ValueId other = (uins.args[0] == cur) ? uins.args[1] : uins.args[0];
                uint32_t cval = 1;
                if (!get_const_u32(m, other, cval) || cval != 0) {
                    if (fail_user)
                        *fail_user = u;
                    return false;
                }
                continue;
            }
            if (uins.op == Op::IAnd) {
                // Allow DXC CommittedStatus() triangle-vs-procedural check: `(hit_tri & 4) < 4` (or `== 0`), or
                // `(hit_tri & 7) < 4`, since `hit_flag` (0 or 1) satisfies `(hit_flag & 4) == 0` and `(hit_flag & 7) <
                // 4`
                // -> COMMITTED_TRIANGLE_HIT (1) on hit, 0 on miss.
                const ValueId other = (uins.args[0] == cur) ? uins.args[1] : uins.args[0];
                uint32_t cmask = 0;
                if (get_const_u32(m, other, cmask) && (cmask == 4u || cmask == 7u)) {
                    bool ok_status = true;
                    std::vector<ValueId> sw{u};
                    std::unordered_set<ValueId> svis;
                    while (!sw.empty() && ok_status) {
                        const ValueId sc = sw.back();
                        sw.pop_back();
                        if (!svis.insert(sc).second)
                            continue;
                        for (ValueId su : users[sc]) {
                            if (su >= m.insts.size() || (m.insts[su].flags & IF_Dead))
                                continue;
                            if (def_blk[su] != UINT32_MAX && loop_body.count(def_blk[su]))
                                continue;
                            if (ignore_users && ignore_users->count(su))
                                continue;
                            const IrInst& sui = m.insts[su];
                            if (sui.op == Op::Copy || sui.op == Op::Bitcast) {
                                sw.push_back(su);
                                continue;
                            }
                            if (sui.op == Op::Phi) {
                                const ValueId sdg = phi_diamond_overwrite_guard(m, su, sc);
                                if ((sdg && entry_exec && b1_implies(m, entry_exec, sdg)) ||
                                    only_dead_vgpr_carryover(m, users, su, entry_exec, dset, nullptr, nullptr, nullptr,
                                                             sdg))
                                    continue;
                                sw.push_back(su);
                                continue;
                            }
                            if (sui.op == Op::LaneSelect && sui.args[0] != sc) {
                                if (sui.args[2] == sc && sui.args[1] != sc) {
                                    if ((entry_exec && b1_implies(m, entry_exec, sui.args[0])) ||
                                        inactive_lanes_unobserved(m, users, su, sui.args[0], dset) ||
                                        only_dead_vgpr_carryover(m, users, su, entry_exec, dset, nullptr, nullptr,
                                                                 nullptr, sui.args[0]))
                                        continue;
                                }
                                sw.push_back(su);
                                continue;
                            }
                            if (sui.op == Op::ICmp && !(sui.sub & 16u)) {
                                const uint32_t sp = sui.sub & 7u;
                                uint32_t cv = 99;
                                if (sp == uint32_t(CmpPred::GT) && get_const_u32(m, sui.args[0], cv) && cv == 4u &&
                                    sui.args[1] == sc)
                                    continue;
                                if (sp == uint32_t(CmpPred::LT) && sui.args[0] == sc &&
                                    get_const_u32(m, sui.args[1], cv) && cv == 4u)
                                    continue;
                                if (cmask == 4u && (sp == uint32_t(CmpPred::EQ) || sp == uint32_t(CmpPred::NE)) &&
                                    get_const_u32(m, (sui.args[0] == sc) ? sui.args[1] : sui.args[0], cv) && cv == 0u)
                                    continue;
                            }
                            ok_status = false;
                            break;
                        }
                    }
                    if (ok_status)
                        continue;
                }
            }
            if (fail_user)
                *fail_user = u;
            return false;
        }
    }
    return true;
}

// Check if `init_v` (peeling Copy/Bitcast/LaneSelect(entry_exec, _, x)/Phi with Undef arm) is Op::Undef.
bool is_undef_init(const IrModule& m, ValueId v, ValueId entry_exec) {
    for (int d = 0; d < 8 && v && v < m.insts.size(); ++d) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Undef)
            return true;
        if (ins.op == Op::Copy || ins.op == Op::Bitcast) {
            v = ins.args[0];
            continue;
        }
        if (ins.op == Op::LaneSelect && (!entry_exec || ins.args[0] == entry_exec)) {
            v = ins.args[2];
            continue;
        }
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId a = strip_cast(m, ins.extra[k]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::Undef)
                    return true;
            }
        }
        break;
    }
    return false;
}

// Forward declaration of pure-op helper and lane-local pure ALU check.
bool is_lane_local_pure_alu(Op op) {
    if (!is_pure_for_dce(op))
        return false;
    switch (op) {
    // Exclude cross-lane / wave-reduction / memory-load / special ops (memory loads are handled explicitly above).
    case Op::ReadFirstLane:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskLaneBit:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskXor:
    case Op::MaskAny:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::WorkgroupAny:
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::LdsRead:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgGetResinfo:
    case Op::BvhIntersect:
    case Op::LaneSelect:
    case Op::Select:
    case Op::LAnd:
    case Op::MovRelRead:
    case Op::MovRelWrite:
        return false;
    default:
        return true;
    }
}

// Forward declarations of complement-overwrite helpers.
ValueId phi_complement_overwrite_guard(const IrModule& m, ValueId phi_id, ValueId v_then, ValueId p);
ValueId complement_union_guard(const IrModule& m, ValueId a, ValueId b);

// Check if `v` has overwritten `cur` on EVERY lane satisfying ALL predicates in `guards` (through LaneSelects,
// nested diamonds, loops, and complementary if/else merges).
bool val_overwritten_on_rec(const IrModule& m, ValueId v, ValueId cur, const std::vector<ValueId>& guards,
                            std::unordered_set<ValueId>& active, std::unordered_set<uint64_t>& proven,
                            std::unordered_set<uint64_t>& failed, int& budget, int depth, int nest_depth) {
    if (!v || guards.empty() || v >= m.insts.size() || depth > 96 || nest_depth > 4 || budget <= 0)
        return false;
    if (v == cur)
        return false;
    uint64_t ghash = 14695981039346656037ull;
    for (ValueId g : guards)
        ghash = (ghash ^ uint64_t(g)) * 1099511628211ull;
    const uint64_t pkey = (uint64_t(v) << 32) ^ ghash;
    if (proven.count(pkey))
        return true;
    if (failed.count(pkey))
        return false;
    if (!active.insert(v).second)
        return true; // back-edge cycle in a loop whose entry arm already overwrote `cur` on `guards`
    --budget;
    auto any_implies = [&](ValueId target) -> bool {
        if (!target)
            return false;
        for (ValueId g : guards)
            if (b1_implies(m, g, target))
                return true;
        return false;
    };
    auto finish = [&](bool ok) {
        active.erase(v);
        if (ok)
            proven.insert(pkey);
        else if (active.empty())
            failed.insert(pkey);
        return ok;
    };
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::Copy || ins.op == Op::Bitcast)
        return finish(
            val_overwritten_on_rec(m, ins.args[0], cur, guards, active, proven, failed, budget, depth + 1, nest_depth));
    if (ins.op == Op::LaneSelect) {
        if (ins.args[1] != cur && any_implies(ins.args[0]))
            return finish(true);
        std::vector<ValueId> rem_guards = guards;
        if (ins.args[1] != cur && ins.args[0] && ins.args[0] < m.insts.size() && rem_guards.size() < 8) {
            const IrInst& ci = m.insts[ins.args[0]];
            ValueId extra_g = 0;
            if (ci.op == Op::LNot) {
                extra_g = ci.args[0];
            } else if (ci.op == Op::LAnd) {
                for (int k = 0; k < 2; ++k) {
                    const ValueId neg = ci.args[k];
                    const ValueId outer = ci.args[1 - k];
                    if (neg && neg < m.insts.size() && m.insts[neg].op == Op::LNot && any_implies(outer)) {
                        extra_g = m.insts[neg].args[0];
                        break;
                    }
                }
            }
            if (extra_g && std::find(rem_guards.begin(), rem_guards.end(), extra_g) == rem_guards.end())
                rem_guards.push_back(extra_g);
        }
        return finish(val_overwritten_on_rec(m, ins.args[2], cur, rem_guards, active, proven, failed, budget, depth + 1,
                                             nest_depth));
    }
    if (ins.op == Op::Phi && ins.extra.size() >= 4) {
        if (nest_depth < 4) {
            const ValueId dg_self = phi_diamond_overwrite_guard(m, v, cur, nest_depth + 1);
            if (any_implies(dg_self))
                return finish(true);
        }
        if (ins.extra.size() == 4 && nest_depth < 4) {
            for (int s = 0; s < 2; ++s) {
                const ValueId vt = ins.extra[s * 2];
                if (vt && vt < m.insts.size() && m.insts[vt].op == Op::LaneSelect) {
                    const ValueId outer = phi_complement_overwrite_guard(m, v, vt, m.insts[vt].args[0]);
                    if (any_implies(outer))
                        return finish(true);
                }
            }
            for (int s = 0; s < 2; ++s) {
                const ValueId vs = ins.extra[s * 2];
                if (vs != cur && vs && vs < m.insts.size() && m.insts[vs].op == Op::Phi) {
                    const ValueId dg2 = phi_diamond_overwrite_guard(m, v, vs, nest_depth + 1);
                    if (dg2) {
                        const ValueId dg1 = phi_diamond_overwrite_guard(m, vs, cur, nest_depth + 1);
                        if (dg1) {
                            const ValueId comb = complement_union_guard(m, dg1, dg2);
                            if (any_implies(comb))
                                return finish(true);
                        }
                    }
                }
            }
        }
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            if (!val_overwritten_on_rec(m, ins.extra[k], cur, guards, active, proven, failed, budget, depth + 1,
                                        nest_depth))
                return finish(false);
        }
        return finish(true);
    }
    return finish(false);
}

bool val_overwritten_on(const IrModule& m, ValueId v, ValueId cur, ValueId guard, int nest_depth = 0) {
    if (!guard)
        return false;
    std::unordered_set<ValueId> active;
    std::unordered_set<uint64_t> proven;
    std::unordered_set<uint64_t> failed;
    int budget = 256;
    return val_overwritten_on_rec(m, v, cur, {guard}, active, proven, failed, budget, 0, nest_depth);
}

// Check if `v_act` is provably independent of `cur` (cannot observe `cur` on any lane):
// true if `v_act` is a constant/undef, or if `def_blk(cur)` cannot reach `def_blk(v_act)` in the CFG.
bool val_independent_of_cur(const IrModule& m, ValueId v_act, ValueId cur) {
    if (!v_act || v_act >= m.insts.size() || !cur || cur >= m.insts.size())
        return false;
    if (v_act == cur)
        return false;
    const Op op = m.insts[v_act].op;
    if (op == Op::Const32 || op == Op::Const64 || op == Op::Undef)
        return true;
    const BlockId b_cur = m.insts[cur].block;
    const BlockId b_act = m.insts[v_act].block;
    if (b_cur >= m.blocks.size() || b_act >= m.blocks.size())
        return false;
    if (b_cur == b_act)
        return false;
    return !cfg_can_reach_cached(m, b_cur, b_act);
}

// Walk up unique live CFG predecessors from `blk` (up to 12 hops). If any ancestor `bs` has a unique live predecessor
// `p` whose `CondBranch` skips to `bs` ONLY when `!MaskAny(gp)`, then `gp` is identically false on every lane whenever
// `blk` executes; widen `dg` by `gp` via `complement_union_guard` (e.g. `outer && !gp` -> `outer`).
ValueId widen_guard_by_dom_skip(const IrModule& m, BlockId blk, ValueId dg) {
    if (!dg || blk >= m.blocks.size())
        return dg;
    BlockId cur = blk;
    for (int hop = 0; hop < 12; ++hop) {
        BlockId uniq_pred = UINT32_MAX;
        for (BlockId p : m.blocks[cur].preds) {
            if (p < m.blocks.size() && !m.blocks[p].dead) {
                if (uniq_pred != UINT32_MAX && uniq_pred != p)
                    return dg;
                uniq_pred = p;
            }
        }
        if (uniq_pred == UINT32_MAX || uniq_pred == cur)
            return dg;
        ValueId gp = 0;
        BlockId act_p = UINT32_MAX, skip_p = UINT32_MAX;
        if (extract_cbr_lane_guard(m, uniq_pred, gp, act_p, skip_p) && skip_p == cur && act_p != cur) {
            if (const ValueId widened = complement_union_guard(m, dg, gp))
                dg = widened;
        }
        cur = uniq_pred;
    }
    return dg;
}

// Check if `phi_id` is a diamond merge with one skip arm `[cur, b_skip]` where `b_skip` skips the active region on
// `!mask_any(G)` (directly to `phi_id`'s block) AND EVERY other arm `v_act` either overwrote `cur` on EVERY lane
// satisfying `G` or is provably independent of `cur` (e.g. a sibling branch predating `cur`).
// Returns `G`: on EVERY lane where `G` holds, `phi_id` never observes `cur`.
static ValueId phi_diamond_overwrite_guard_impl(const IrModule& m, ValueId phi_id, ValueId cur, int depth) {
    if (!phi_id || phi_id >= m.insts.size() || m.insts[phi_id].op != Op::Phi || depth > 4)
        return 0;
    const IrInst& pi = m.insts[phi_id];
    if (pi.extra.size() < 4)
        return 0;
    const size_t n_arms = pi.extra.size() / 2;
    for (size_t s = 0; s < n_arms; ++s) {
        const ValueId v_skip = pi.extra[s * 2];
        const BlockId b_skip = BlockId(pi.extra[s * 2 + 1]);
        if (v_skip != cur)
            continue;
        auto verify_guard = [&](ValueId g, BlockId skip_s) -> bool {
            if (!g || skip_s >= m.blocks.size())
                return false;
            bool in_skip = false;
            for (ValueId pid : m.blocks[skip_s].phis)
                if (pid == phi_id) {
                    in_skip = true;
                    break;
                }
            if (!in_skip)
                return false;
            bool any_non_skip = false;
            for (size_t k = 0; k < n_arms; ++k) {
                if (k == s)
                    continue;
                const ValueId v_act = pi.extra[k * 2];
                const BlockId b_act = BlockId(pi.extra[k * 2 + 1]);
                if (v_act == cur) {
                    ValueId gk = 0;
                    BlockId a_k = UINT32_MAX, s_k = UINT32_MAX;
                    if (extract_cbr_lane_guard(m, b_act, gk, a_k, s_k) && s_k == skip_s && b1_implies(m, g, gk))
                        continue;
                    return false;
                }
                if (b_act != skip_s && val_overwritten_on(m, v_act, cur, g, depth + 1)) {
                    any_non_skip = true;
                    continue;
                }
                if (b_act != skip_s && val_independent_of_cur(m, v_act, cur))
                    continue;
                return false;
            }
            return any_non_skip;
        };

        // If `b_skip` dominates `pi.block`, any `!MaskAny(gp)` skip edge dominating `b_skip` makes `gp` identically
        // false at `pi.block`, widening `dg` via `complement_union_guard`.
        auto widen_by_skip_pred = [&](ValueId dg) -> ValueId {
            const ValueId widened = widen_guard_by_dom_skip(m, b_skip, dg);
            if (!widened || widened == dg)
                return dg;
            std::vector<BlockId> rw;
            std::unordered_set<BlockId> rvis{b_skip};
            for (BlockId pr : m.blocks[pi.block].preds)
                if (pr < m.blocks.size() && !m.blocks[pr].dead && rvis.insert(pr).second)
                    rw.push_back(pr);
            int rsteps = 0;
            while (!rw.empty()) {
                if (++rsteps > 32)
                    return dg;
                const BlockId cb = rw.back();
                rw.pop_back();
                if (cb == 0)
                    return dg;
                bool any_p = false;
                for (BlockId pr : m.blocks[cb].preds) {
                    if (pr >= m.blocks.size() || m.blocks[pr].dead)
                        continue;
                    any_p = true;
                    if (rvis.insert(pr).second)
                        rw.push_back(pr);
                }
                if (!any_p)
                    return dg;
            }
            return widened;
        };

        ValueId g = 0;
        BlockId act_s = UINT32_MAX, skip_s = UINT32_MAX;
        const bool had_cbr = extract_cbr_lane_guard(m, b_skip, g, act_s, skip_s);
        if (had_cbr && verify_guard(g, skip_s))
            return widen_by_skip_pred(g);

        // Fallback (when `!had_cbr` or `extract_cbr_lane_guard` picked an unrelated LAnd in `b_skip`):
        // inspect `b_skip`'s `CondBranch(!MaskAny(msk))` directly and verify candidate overwrite predicates from
        // the active arms against `msk`.
        const IrBlock& SB = m.blocks[b_skip];
        if (SB.term && !(m.insts[SB.term].flags & IF_Dead) && m.insts[SB.term].op == Op::CondBranch) {
            const IrInst& ti = m.insts[SB.term];
            const BlockId t_blk = BlockId(ti.imm & 0xffffffffu);
            const BlockId f_blk = BlockId(ti.imm >> 32);
            ValueId c = ti.args[0];
            bool inv = false;
            if (c && c < m.insts.size() && m.insts[c].op == Op::LNot) {
                inv = true;
                c = m.insts[c].args[0];
            }
            if (c && c < m.insts.size() && m.insts[c].op == Op::MaskAny) {
                const ValueId msk = m.insts[c].args[0];
                const BlockId sk = inv ? t_blk : f_blk;
                // If `msk` is already a direct `MaskFromLane`, `extract_cbr_lane_guard` already returned its exact B1.
                if (sk == pi.block && msk && msk < m.insts.size() &&
                    (!had_cbr || m.insts[msk].op != Op::MaskFromLane)) {
                    // Direct LaneSelect arm matching `msk`.
                    for (size_t k = 0; k < n_arms; ++k) {
                        if (k == s)
                            continue;
                        const ValueId va = strip_cast(m, pi.extra[k * 2]);
                        if (va && va < m.insts.size() && m.insts[va].op == Op::LaneSelect) {
                            const ValueId cg = m.insts[va].args[0];
                            if (cg != g && (mask_eq_b1(m, msk, cg) || (!had_cbr && mask_implies_b1(m, msk, cg))) &&
                                verify_guard(cg, sk))
                                return widen_by_skip_pred(cg);
                        }
                    }
                    // Multi-block active arm: walk Phi/LaneSelect arms for a guard strictly equal to `msk`.
                    std::vector<ValueId> cand_guards;
                    std::unordered_set<ValueId> seen_cg;
                    std::vector<ValueId> w;
                    std::unordered_set<ValueId> wvis;
                    for (size_t k = 0; k < n_arms; ++k) {
                        if (k == s)
                            continue;
                        const ValueId va = strip_cast(m, pi.extra[k * 2]);
                        if (va && va < m.insts.size() && m.insts[va].op == Op::Phi)
                            w.push_back(va);
                    }
                    for (int st = 0; !w.empty() && st < 24 && cand_guards.size() < 4; ++st) {
                        const ValueId v = strip_cast(m, w.back());
                        w.pop_back();
                        if (!v || v >= m.insts.size() || v == cur || !wvis.insert(v).second)
                            continue;
                        const IrInst& vi = m.insts[v];
                        if (vi.op == Op::LaneSelect) {
                            if (vi.args[0] && vi.args[0] < m.insts.size() && vi.args[0] != g &&
                                seen_cg.insert(vi.args[0]).second)
                                cand_guards.push_back(vi.args[0]);
                            if (vi.args[2] && vi.args[2] != cur)
                                w.push_back(vi.args[2]);
                        } else if (vi.op == Op::Phi) {
                            for (size_t pk = 0; pk + 1 < vi.extra.size(); pk += 2)
                                w.push_back(vi.extra[pk]);
                        }
                    }
                    for (ValueId cg : cand_guards) {
                        if (mask_eq_b1(m, msk, cg) && verify_guard(cg, sk))
                            return widen_by_skip_pred(cg);
                    }
                }
            }
        }
    }
    return 0;
}

ValueId phi_diamond_overwrite_guard(const IrModule& m, ValueId phi_id, ValueId cur, int depth) {
    if (!phi_id || phi_id >= m.insts.size() || m.insts[phi_id].op != Op::Phi || depth > 4)
        return 0;
    ValueId cached = 0;
    if (pred_cache_lookup_phi_dg(phi_id, cur, depth, cached))
        return cached;
    const ValueId res = phi_diamond_overwrite_guard_impl(m, phi_id, cur, depth);
    pred_cache_store_phi_dg(phi_id, cur, depth, res);
    return res;
}

// Check if `phi_id` is an if/else complementary overwrite merge:
//   arm_skip (from b_skip): v_then = lane_select(p, new1, cur)  (or cur itself if p == 0)
//   arm_act  (from b_act):  traces back through LaneSelects to `lane_select(q, new2, v_then)`
//   where `b_skip` skips `b_act` on `!mask_any(q)` AND `q = land(outer, lnot(p))` (with `b1_implies(p, outer)`).
// Returns `outer`: on EVERY lane where `outer` holds, `phi_id` has been overwritten (never observes `cur`).
ValueId phi_complement_overwrite_guard(const IrModule& m, ValueId phi_id, ValueId v_then, ValueId p) {
    if (!phi_id || phi_id >= m.insts.size() || m.insts[phi_id].op != Op::Phi || !p)
        return 0;
    const IrInst& pi = m.insts[phi_id];
    if (pi.extra.size() != 4)
        return 0;
    for (int s = 0; s < 2; ++s) {
        if (pi.extra[s * 2] != v_then)
            continue;
        const BlockId b_skip = BlockId(pi.extra[s * 2 + 1]);
        const ValueId v_act = pi.extra[(1 - s) * 2];
        const BlockId b_act = BlockId(pi.extra[(1 - s) * 2 + 1]);
        ValueId q = 0;
        BlockId act_s = UINT32_MAX, skip_s = UINT32_MAX;
        if (!extract_cbr_lane_guard(m, b_skip, q, act_s, skip_s) || skip_s != m.insts[phi_id].block || b_act == skip_s)
            continue;
        // Check `q == land(outer, !p)` OR `p == land(outer, c) && q == land(outer, !c)`.
        const ValueId outer = complement_union_guard(m, p, q);
        if (!outer)
            continue;
        // Verify `v_act` overwrote `v_then` on `q` AND every path back from `v_act` reaches `v_then` through
        // LaneSelect(args[2])/Phi (so on `p` lanes `v_act` either equals `v_then` or was overwritten again).
        std::vector<ValueId> pw{v_act};
        std::unordered_set<ValueId> pvis;
        bool saw_q = false, all_reach_then = true;
        while (!pw.empty() && all_reach_then) {
            const ValueId cur = pw.back();
            pw.pop_back();
            if (cur == v_then)
                continue;
            if (!cur || cur >= m.insts.size() || !pvis.insert(cur).second)
                continue;
            if (pvis.size() > 16) {
                all_reach_then = false;
                break;
            }
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::Copy || ci.op == Op::Bitcast) {
                pw.push_back(ci.args[0]);
            } else if (ci.op == Op::LaneSelect) {
                if (b1_implies(m, q, ci.args[0]))
                    saw_q = true;
                pw.push_back(ci.args[2]);
            } else if (ci.op == Op::Phi && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2)
                    pw.push_back(ci.extra[k]);
            } else {
                all_reach_then = false;
            }
        }
        if (saw_q && all_reach_then)
            return outer;
    }
    return 0;
}

//                  outside uses only test == -1 / != -1 / == 0 / != 0 (or dead VGPR carryovers).
//   Form 2 (counter): back_val = lane_select(exec, extract(iadd_carry(iter_phi, 1), 0), phi)
//                     in-loop compares against `max_iters`, outside uses only compare against the SAME `max_iters`
//                     via `max_iters <= iter` / `iter >= max_iters` (or dead VGPR carryovers).
bool is_iter_timeout_val(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId val, ValueId init_v,
                         ValueId entry_exec, BlockId hdr, const std::unordered_set<BlockId>& loop_body,
                         const std::vector<BlockId>& def_blk, const std::unordered_set<ValueId>* ignore_users) {
    const ValueId core = peel_lane_select_new(m, val);
    if (!core || core >= m.insts.size())
        return false;

    // Form 2: raw iteration counter `extract.0(iadd_carry(hdr_iter_phi, 1))`.
    if (m.insts[core].op == Op::Extract && m.insts[core].sub == 0) {
        const ValueId addc = m.insts[core].args[0];
        if (addc && addc < m.insts.size() && m.insts[addc].op == Op::IAddCarry) {
            uint32_t c1 = 0;
            const bool is_inc = (get_const_u32(m, m.insts[addc].args[1], c1) && c1 == 1u &&
                                 trace_to_hdr_phi(m, hdr, m.insts[addc].args[0]) != 0) ||
                                (get_const_u32(m, m.insts[addc].args[0], c1) && c1 == 1u &&
                                 trace_to_hdr_phi(m, hdr, m.insts[addc].args[1]) != 0);
            if (is_inc) {
                // Find `max_iters` compared against `core` inside `loop_body`.
                ValueId max_iters = 0;
                for (ValueId u : users[core]) {
                    if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                        continue;
                    if (def_blk[u] == UINT32_MAX || !loop_body.count(def_blk[u]))
                        continue;
                    const IrInst& ui = m.insts[u];
                    if (ui.op == Op::ICmp && !(ui.sub & 16u)) {
                        const uint32_t pred = ui.sub & 7u;
                        if ((pred == uint32_t(CmpPred::GT) || pred == uint32_t(CmpPred::LE)) && ui.args[1] == core) {
                            max_iters = strip_cast(m, ui.args[0]);
                            break;
                        }
                        if ((pred == uint32_t(CmpPred::LT) || pred == uint32_t(CmpPred::GE)) && ui.args[0] == core) {
                            max_iters = strip_cast(m, ui.args[1]);
                            break;
                        }
                    }
                }
                if (max_iters && (def_blk[max_iters] == UINT32_MAX || !loop_body.count(def_blk[max_iters]))) {
                    // Verify every outside use (through Copy/Bitcast/Phi) is either a compare against `max_iters`
                    // (including `c_post < cur` / `cur > c_post` when `c_post + 1 == c_max`) or a dead VGPR carryover.
                    uint32_t c_max = 0;
                    const bool has_c_max = get_const_u32(m, max_iters, c_max) && c_max >= 2u;
                    const std::unordered_set<ValueId> empty_dead;
                    const auto& dset = ignore_users ? *ignore_users : empty_dead;
                    std::vector<ValueId> uwork{val};
                    std::unordered_set<ValueId> uvis;
                    bool ok = true;
                    while (!uwork.empty() && ok) {
                        const ValueId cur = uwork.back();
                        uwork.pop_back();
                        if (!uvis.insert(cur).second)
                            continue;
                        for (ValueId u : users[cur]) {
                            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                                continue;
                            if (ignore_users && ignore_users->count(u))
                                continue;
                            const IrInst& ui = m.insts[u];
                            if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                                uwork.push_back(u);
                                continue;
                            }
                            if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                                continue;
                            if (ui.op == Op::Phi) {
                                const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                                if ((dg && entry_exec && b1_implies(m, entry_exec, dg)) ||
                                    only_dead_vgpr_carryover(m, users, u, entry_exec, dset, nullptr, nullptr, nullptr,
                                                             dg) ||
                                    is_inactive_fallback_only(m, users, u, init_v, entry_exec, loop_body, def_blk,
                                                              ignore_users))
                                    continue;
                                uwork.push_back(u);
                                continue;
                            }
                            if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                                if (b1_implies(m, entry_exec, ui.args[0]) ||
                                    inactive_lanes_unobserved(m, users, u, ui.args[0], dset) ||
                                    only_dead_vgpr_carryover(m, users, u, entry_exec, dset, nullptr, nullptr, nullptr,
                                                             ui.args[0]))
                                    continue;
                            }
                            if (ui.op == Op::ICmp && !(ui.sub & 16u)) {
                                const uint32_t pred = ui.sub & 7u;
                                if ((pred == uint32_t(CmpPred::LE) || pred == uint32_t(CmpPred::GT)) &&
                                    strip_cast(m, ui.args[0]) == max_iters && ui.args[1] == cur)
                                    continue;
                                if ((pred == uint32_t(CmpPred::GE) || pred == uint32_t(CmpPred::LT)) &&
                                    ui.args[0] == cur && strip_cast(m, ui.args[1]) == max_iters)
                                    continue;
                                uint32_t c_post = 0;
                                if (has_c_max && pred == uint32_t(CmpPred::LT) && ui.args[1] == cur &&
                                    get_const_u32(m, ui.args[0], c_post) && c_post + 1u == c_max)
                                    continue;
                                if (has_c_max && pred == uint32_t(CmpPred::GT) && ui.args[0] == cur &&
                                    get_const_u32(m, ui.args[1], c_post) && c_post + 1u == c_max)
                                    continue;
                            }
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        return true;
                }
            }
        }
    }

    // Form 1: timeout flag Select(..., 0xffffffff, 0).
    const ValueId sel = core;
    if (m.insts[sel].op != Op::Select)
        return false;
    uint32_t c_true = 0, c_false = 1;
    if (!get_const_u32(m, m.insts[sel].args[1], c_true) || !get_const_u32(m, m.insts[sel].args[2], c_false) ||
        c_true != 0xffffffffu || c_false != 0u)
        return false;
    // Trace condition back to an `iadd_carry(..., 1)` on a header Phi.
    std::vector<ValueId> work{m.insts[sel].args[0]};
    std::unordered_set<ValueId> vis;
    bool saw_iter_inc = false;
    for (int steps = 0; !work.empty() && steps < 32; ++steps) {
        const ValueId cur = work.back();
        work.pop_back();
        if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
            continue;
        const IrInst& ci = m.insts[cur];
        if (ci.op == Op::IAddCarry) {
            uint32_t c1 = 0;
            if ((get_const_u32(m, ci.args[1], c1) && c1 == 1u && trace_to_hdr_phi(m, hdr, ci.args[0]) != 0) ||
                (get_const_u32(m, ci.args[0], c1) && c1 == 1u && trace_to_hdr_phi(m, hdr, ci.args[1]) != 0)) {
                saw_iter_inc = true;
                break;
            }
        }
        if (ci.op == Op::LAnd || ci.op == Op::ICmp || ci.op == Op::IAnd || ci.op == Op::Select ||
            ci.op == Op::Extract || ci.op == Op::Copy || ci.op == Op::Bitcast) {
            for (ValueId a : ci.args)
                if (a && def_blk[a] != UINT32_MAX && loop_body.count(def_blk[a]))
                    work.push_back(a);
        }
    }
    if (!saw_iter_inc)
        return false;
    // Verify outside uses (peeling Copy/Bitcast) only compare against 0xffffffff or 0.
    std::vector<ValueId> uwork{val};
    std::unordered_set<ValueId> uvis;
    while (!uwork.empty()) {
        const ValueId cur = uwork.back();
        uwork.pop_back();
        if (!uvis.insert(cur).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                continue;
            if (ignore_users && ignore_users->count(u))
                continue;
            const IrInst& ui = m.insts[u];
            if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                uwork.push_back(u);
                continue;
            }
            if (def_blk[u] != UINT32_MAX && loop_body.count(def_blk[u]))
                continue;
            const std::unordered_set<ValueId> empty_dead;
            const auto& dset = ignore_users ? *ignore_users : empty_dead;
            if (ui.op == Op::Phi &&
                (is_inactive_fallback_only(m, users, u, init_v, entry_exec, loop_body, def_blk, ignore_users) ||
                 only_dead_vgpr_carryover(m, users, u, entry_exec, dset)))
                continue;
            if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                if (b1_implies(m, entry_exec, ui.args[0]) || inactive_lanes_unobserved(m, users, u, ui.args[0], dset) ||
                    only_dead_vgpr_carryover(m, users, u, entry_exec, dset) ||
                    is_inactive_fallback_only(m, users, u, init_v, entry_exec, loop_body, def_blk, ignore_users))
                    continue;
            }
            if (ui.op != Op::ICmp)
                return false;
            const uint32_t pred = ui.sub & 7u;
            if (pred != uint32_t(CmpPred::EQ) && pred != uint32_t(CmpPred::NE))
                return false;
            const ValueId other = (ui.args[0] == cur) ? ui.args[1] : ui.args[0];
            uint32_t cv = 42;
            if (!get_const_u32(m, other, cv) || (cv != 0xffffffffu && cv != 0u))
                return false;
        }
    }
    return true;
}

} // namespace xlat::ir::rq_detail
