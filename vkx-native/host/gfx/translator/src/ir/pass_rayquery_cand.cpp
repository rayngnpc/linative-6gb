// Side-effect-free candidate-test (non-opaque / alpha-test) region recognizer for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Collect all direct Bitcast/Copy aliases of `root` inside `scope_blocks`.
void collect_aliases(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                     const std::unordered_set<BlockId>& scope_blocks, const std::vector<BlockId>& def_blk,
                     std::unordered_set<ValueId>& out) {
    if (!root)
        return;
    std::vector<ValueId> work{root};
    while (!work.empty()) {
        const ValueId cur = work.back();
        work.pop_back();
        if (!out.insert(cur).second)
            continue;
        for (ValueId u : users[cur]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                continue;
            if (def_blk[u] != UINT32_MAX && !scope_blocks.count(def_blk[u]))
                continue;
            if (m.insts[u].op == Op::Bitcast || m.insts[u].op == Op::Copy)
                work.push_back(u);
        }
    }
}

bool match_cand_test_region(
    const IrModule& m, const std::unordered_set<BlockId>& loop_body, const std::vector<BlockId>& def_blk,
    const std::vector<std::vector<ValueId>>& users, BlockId hdr, BlockId pre, BlockId latch, ValueId entry_exec,
    ValueId bvh_id, ValueId phi_tmax, ValueId cur_node_root, ValueId tlas_d0, ValueId tlas_d1,
    const std::vector<std::pair<BlockId, ValueId>>& cand_only_ops, CandTestInfo& out, std::string& why,
    const std::unordered_set<ValueId>* extra_post_meta_dead, const std::unordered_set<ValueId>* paired_safe_phis,
    const std::unordered_set<ValueId>* proven_rq_min_t_phis, const std::unordered_set<ValueId>* proven_rq_argmin_phis,
    bool allow_pos_fetch, const std::unordered_set<ValueId>* proven_rq_counter_phis,
    const std::unordered_set<BlockId>* outer_loop_body, BlockId outer_hdr, BlockId blas_pre, ValueId outer_phi_tmax,
    BlockId outer_exit_blk, const std::unordered_set<BlockId>* outer_exit_preds,
    const std::vector<BlockId>* outer_latches, TraceLog dbg) {
    const bool nested_bvh32 = (outer_loop_body != nullptr && outer_hdr != UINT32_MAX && blas_pre != UINT32_MAX);
    const std::unordered_set<BlockId>& audit_loop_body = nested_bvh32 ? *outer_loop_body : loop_body;
    const BlockId eff_outer_hdr = nested_bvh32 ? outer_hdr : hdr;
    const ValueId eff_outer_tmax = nested_bvh32 ? outer_phi_tmax : phi_tmax;

    auto from_bvh_chan = [&](ValueId v, uint32_t chan) -> bool {
        std::vector<ValueId> w{v};
        std::unordered_set<ValueId> vis;
        for (int steps = 0; !w.empty() && steps < 32; ++steps) {
            ValueId cur = strip_cast(m, w.back());
            w.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const IrInst& ins = m.insts[cur];
            if (ins.op == Op::Extract && ins.args[0] == bvh_id && ins.sub == chan)
                return true;
            if (ins.op == Op::LaneSelect) {
                w.push_back(ins.args[1]);
                w.push_back(ins.args[2]);
            } else if (ins.op == Op::Phi && def_blk[cur] != UINT32_MAX && loop_body.count(def_blk[cur]) &&
                       def_blk[cur] != hdr) {
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    w.push_back(ins.extra[k]);
            }
        }
        return false;
    };

    // 1. Find tri_blk via `t_f32 = fmul_legacy(frcp(det), t_num)`.
    ValueId t_f32 = 0, rcp_det_core = 0;
    BlockId tri_blk = UINT32_MAX;
    for (BlockId b : loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::FMulLegacy && ins.op != Op::FMul))
                continue;
            for (int side = 0; side < 2; ++side) {
                const ValueId a = peel_lane_select_new(m, ins.args[side]);
                const ValueId c = peel_lane_select_new(m, ins.args[1 - side]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::FRcp && from_bvh_chan(m.insts[a].args[0], 1) &&
                    from_bvh_chan(c, 0)) {
                    t_f32 = id;
                    rcp_det_core = a;
                    tri_blk = b;
                    break;
                }
            }
            if (t_f32)
                break;
        }
        if (t_f32)
            break;
    }
    if (!t_f32 || m.blocks[tri_blk].succs.size() != 2) {
        why = "cand_no_branching_tri_blk";
        return false;
    }

    // 2. Find `cand_exec` in tri_blk and verify exact 3-clause triangle-hit acceptance predicate:
    //    - Form A (bvh64): `cand_exec = land(tri_exec, lnot/lxor(reject_cond))` with 3 LOr reject clauses
    //      (`t < tmin`, `t >= tmax`, `cull_prod < 0`), OR
    //    - Form B (nested bvh32): `cand_exec = land(tri_exec, accept_cond)` with 3 LAnd accept clauses
    //      (`t >= tmin`, `t < tmax`, `cull_prod > -1`).
    ValueId cand_exec = 0, reject_cond = 0;
    bool saw_tmin = false, saw_tmax = false, saw_cull = false;
    ValueId tmin_ssa = 0;

    for (ValueId id : m.blocks[tri_blk].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.ty != Ty::B1 || ins.op != Op::LAnd)
            continue;
        const ValueId rc = unwrap_accept_to_reject(m, id);
        if (!rc)
            continue;
        std::vector<ValueId> leaves;
        collect_lor_leaves(m, rc, leaves);
        if (leaves.size() == 3) {
            cand_exec = id;
            reject_cond = rc;
        }
    }
    if (cand_exec && reject_cond) {
        std::vector<ValueId> leaves;
        collect_lor_leaves(m, reject_cond, leaves);
        for (ValueId lf : leaves) {
            const ValueId c = unwrap_exec_land(m, lf);
            if (!c || c >= m.insts.size())
                continue;
            const IrInst& ci = m.insts[c];
            if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) &&
                peel_lane_select_new(m, ci.args[1]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[0]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_loop_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                       peel_lane_select_new(m, ci.args[0]) == t_f32) {
                uint32_t z = 1;
                if (get_const_f32_bits(m, ci.args[1], z) && z == 0u) {
                    saw_tmin = true;
                    tmin_ssa = 0;
                } else {
                    const ValueId tv = strip_cast(m, ci.args[1]);
                    if (tv && (def_blk[tv] == UINT32_MAX || !audit_loop_body.count(def_blk[tv]))) {
                        saw_tmin = true;
                        tmin_ssa = tv;
                    }
                }
            } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GE)) {
                if (peel_lane_select_new(m, ci.args[0]) == t_f32 && trace_to_hdr_phi(m, hdr, ci.args[1]) == phi_tmax)
                    saw_tmax = true;
            } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::GT))) {
                uint32_t z = 1;
                const ValueId prod = peel_lane_select_new(m, ci.args[1]);
                if (get_const_u32(m, ci.args[0], z) && z == 0u && prod && prod < m.insts.size() &&
                    m.insts[prod].op == Op::IMul24S) {
                    const ValueId p0 = strip_cast(m, m.insts[prod].args[0]);
                    if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS &&
                        from_bvh_chan(m.insts[p0].args[0], 1))
                        saw_cull = true;
                }
            }
        }
    } else {
        // Form B: direct LAnd acceptance predicate driving tri_blk's branch (`MaskFromLane(cand_exec)`).
        ValueId term_b1 = 0;
        BlockId active_s = UINT32_MAX, skip_s = UINT32_MAX;
        if (extract_cbr_lane_guard(m, tri_blk, term_b1, active_s, skip_s) && term_b1 && term_b1 < m.insts.size()) {
            std::vector<ValueId> w{term_b1};
            std::unordered_set<ValueId> vis;
            std::vector<ValueId> leaves;
            for (int st = 0; !w.empty() && st < 32; ++st) {
                const ValueId c = w.back();
                w.pop_back();
                if (!c || c >= m.insts.size() || !vis.insert(c).second)
                    continue;
                if (m.insts[c].op == Op::LAnd) {
                    w.push_back(m.insts[c].args[0]);
                    w.push_back(m.insts[c].args[1]);
                } else if (m.insts[c].op == Op::Copy) {
                    w.push_back(m.insts[c].args[0]);
                } else {
                    leaves.push_back(c);
                }
            }
            for (ValueId lf : leaves) {
                const IrInst& ci = m.insts[lf];
                if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LE) &&
                    peel_lane_select_new(m, ci.args[1]) == t_f32) {
                    uint32_t z = 1;
                    if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                        saw_tmin = true;
                        tmin_ssa = 0;
                    } else {
                        const ValueId tv = strip_cast(m, ci.args[0]);
                        if (tv && (def_blk[tv] == UINT32_MAX || !audit_loop_body.count(def_blk[tv]))) {
                            saw_tmin = true;
                            tmin_ssa = tv;
                        }
                    }
                } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GE) &&
                           peel_lane_select_new(m, ci.args[0]) == t_f32) {
                    uint32_t z = 1;
                    if (get_const_f32_bits(m, ci.args[1], z) && z == 0u) {
                        saw_tmin = true;
                        tmin_ssa = 0;
                    } else {
                        const ValueId tv = strip_cast(m, ci.args[1]);
                        if (tv && (def_blk[tv] == UINT32_MAX || !audit_loop_body.count(def_blk[tv]))) {
                            saw_tmin = true;
                            tmin_ssa = tv;
                        }
                    }
                } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                           peel_lane_select_new(m, ci.args[0]) == t_f32 &&
                           trace_to_hdr_phi(m, hdr, ci.args[1]) == phi_tmax) {
                    saw_tmax = true;
                } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) &&
                           peel_lane_select_new(m, ci.args[1]) == t_f32 &&
                           trace_to_hdr_phi(m, hdr, ci.args[0]) == phi_tmax) {
                    saw_tmax = true;
                } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::LT))) {
                    uint32_t m1 = 0;
                    const ValueId prod = peel_lane_select_new(m, ci.args[1]);
                    if (get_const_u32(m, ci.args[0], m1) && m1 == 0xffffffffu && prod && prod < m.insts.size() &&
                        m.insts[prod].op == Op::IMul24S) {
                        const ValueId p0 = strip_cast(m, m.insts[prod].args[0]);
                        if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS &&
                            from_bvh_chan(m.insts[p0].args[0], 1))
                            saw_cull = true;
                    }
                }
            }
            if (saw_tmin && saw_tmax && saw_cull)
                cand_exec = term_b1;
        }
    }
    if (!cand_exec) {
        why = "cand_no_reject_cond_in_tri_blk";
        return false;
    }
    if (!saw_tmin || !saw_tmax || !saw_cull) {
        why = "cand_reject_predicate_mismatch";
        return false;
    }

    // Find `cand_t` in tri_blk (the LaneSelect wrapping t_f32, or t_f32 itself).
    ValueId cand_t = t_f32;
    for (ValueId id : m.blocks[tri_blk].body) {
        const IrInst& ins = m.insts[id];
        if (!(ins.flags & IF_Dead) && ins.op == Op::LaneSelect && peel_lane_select_new(m, ins.args[1]) == t_f32) {
            cand_t = id;
            break;
        }
    }

    // 3. Identify `cand_hdr` among tri_blk's 2 successors: contains `non_opaque_exec = land(cand_exec, icmp.5(1,
    // iand_or(..., 1, ibfe_u(..., 4, 2))))`.
    BlockId cand_hdr = UINT32_MAX;
    ValueId non_opaque_exec = 0, non_opaque_mask = 0;
    for (BlockId s : m.blocks[tri_blk].succs) {
        if (!loop_body.count(s) || m.blocks[s].succs.size() != 2)
            continue;
        for (ValueId id : m.blocks[s].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::LAnd || ins.ty != Ty::B1)
                continue;
            ValueId cmp_id = 0;
            if (ins.args[0] == cand_exec)
                cmp_id = ins.args[1];
            else if (ins.args[1] == cand_exec)
                cmp_id = ins.args[0];
            if (!cmp_id || cmp_id >= m.insts.size())
                continue;
            bool neg_cmp = false;
            if (m.insts[cmp_id].op == Op::LNot) {
                cmp_id = strip_cast(m, m.insts[cmp_id].args[0]);
                neg_cmp = true;
            } else if (m.insts[cmp_id].op == Op::LXor) {
                bool ct = false;
                if (m.is_const_bool(m.insts[cmp_id].args[1], ct) && ct) {
                    cmp_id = strip_cast(m, m.insts[cmp_id].args[0]);
                    neg_cmp = true;
                } else if (m.is_const_bool(m.insts[cmp_id].args[0], ct) && ct) {
                    cmp_id = strip_cast(m, m.insts[cmp_id].args[1]);
                    neg_cmp = true;
                }
            }
            if (neg_cmp && cmp_id && cmp_id < m.insts.size() && m.insts[cmp_id].op == Op::LAnd) {
                if (b1_implies(m, cand_exec, m.insts[cmp_id].args[0]))
                    cmp_id = strip_cast(m, m.insts[cmp_id].args[1]);
                else if (b1_implies(m, cand_exec, m.insts[cmp_id].args[1]))
                    cmp_id = strip_cast(m, m.insts[cmp_id].args[0]);
            }
            const uint32_t want_pred = neg_cmp ? uint32_t(CmpPred::EQ) : uint32_t(CmpPred::NE);
            if (!cmp_id || cmp_id >= m.insts.size() || m.insts[cmp_id].op != Op::ICmp ||
                (m.insts[cmp_id].sub & 7u) != want_pred)
                continue;
            // icmp.5(1, flags_or) where flags_or peels to iand_or(tri_flags, 1, ibfe_u(inst_flags, 4, 2))
            ValueId flg = 0;
            uint32_t c1 = 0;
            if (get_const_u32(m, m.insts[cmp_id].args[0], c1) && c1 == 1u)
                flg = peel_lane_select_new(m, m.insts[cmp_id].args[1]);
            else if (get_const_u32(m, m.insts[cmp_id].args[1], c1) && c1 == 1u)
                flg = peel_lane_select_new(m, m.insts[cmp_id].args[0]);
            if (!flg || flg >= m.insts.size() || m.insts[flg].op != Op::IAndOr)
                continue;
            uint32_t c_and1 = 0;
            if (!get_const_u32(m, m.insts[flg].args[1], c_and1) || c_and1 != 1u)
                continue;
            const ValueId bfe = strip_cast(m, m.insts[flg].args[2]);
            if (!bfe || bfe >= m.insts.size() || m.insts[bfe].op != Op::IBfeU)
                continue;
            uint32_t off4 = 0, wid2 = 0;
            if (!get_const_u32(m, m.insts[bfe].args[1], off4) || off4 != 4u ||
                !get_const_u32(m, m.insts[bfe].args[2], wid2) || wid2 != 2u)
                continue;
            cand_hdr = s;
            non_opaque_exec = id;
            break;
        }
        if (cand_hdr != UINT32_MAX)
            break;
    }
    if (cand_hdr == UINT32_MAX) {
        why = "cand_no_non_opaque_hdr";
        return false;
    }
    for (ValueId id : m.blocks[cand_hdr].body) {
        const IrInst& ins = m.insts[id];
        if (!(ins.flags & IF_Dead) && ins.op == Op::MaskFromLane && ins.args[0] == non_opaque_exec) {
            non_opaque_mask = id;
            break;
        }
    }
    if (!non_opaque_mask && m.blocks[cand_hdr].term && m.insts[m.blocks[cand_hdr].term].op == Op::CondBranch) {
        ValueId cond = m.insts[m.blocks[cand_hdr].term].args[0];
        if (cond && cond < m.insts.size() && m.insts[cond].op == Op::LNot)
            cond = m.insts[cond].args[0];
        if (cond && cond < m.insts.size() && m.insts[cond].op == Op::MaskAny) {
            const ValueId msk = m.insts[cond].args[0];
            if (msk && msk < m.insts.size() && m.insts[msk].ty == Ty::Mask &&
                (def_blk[msk] == cand_hdr || mask_eq_b1(m, msk, non_opaque_exec)))
                non_opaque_mask = msk;
        }
    }

    // 4. Identify `commit_merge` and `non_opaque_entry` from `cand_hdr`'s 2 successors.
    //    `commit_merge` has 2 preds (cand_hdr and non_opaque_exit); `non_opaque_entry` has 1 pred (cand_hdr).
    BlockId non_opaque_entry = UINT32_MAX, commit_merge = UINT32_MAX;
    for (BlockId s : m.blocks[cand_hdr].succs) {
        if (!loop_body.count(s))
            continue;
        uint32_t live_preds = 0;
        for (BlockId p : m.blocks[s].preds)
            if (p < m.blocks.size() && !m.blocks[p].dead)
                live_preds++;
        if (live_preds == 1)
            non_opaque_entry = s;
        else if (live_preds == 2)
            commit_merge = s;
    }
    if (non_opaque_entry == UINT32_MAX || commit_merge == UINT32_MAX) {
        why = "cand_non_simple_merge";
        return false;
    }
    BlockId non_opaque_exit = UINT32_MAX;
    for (BlockId p : m.blocks[commit_merge].preds) {
        if (p < m.blocks.size() && !m.blocks[p].dead && p != cand_hdr)
            non_opaque_exit = p;
    }
    if (non_opaque_exit == UINT32_MAX || !loop_body.count(non_opaque_exit) ||
        m.blocks[non_opaque_exit].succs.size() != 1 || m.blocks[non_opaque_exit].succs[0] != commit_merge) {
        why = "cand_bad_non_opaque_exit";
        return false;
    }

    // 5. Collect `non_opaque_region` via forward BFS from `non_opaque_entry` stopping at `commit_merge`.
    std::unordered_set<BlockId> region;
    {
        std::vector<BlockId> q{non_opaque_entry};
        region.insert(non_opaque_entry);
        while (!q.empty()) {
            const BlockId cur = q.back();
            q.pop_back();
            for (BlockId s : m.blocks[cur].succs) {
                if (s == commit_merge)
                    continue;
                if (!loop_body.count(s) || s == hdr || s == tri_blk || s == cand_hdr) {
                    why = "cand_region_escapes_merge";
                    return false;
                }
                if (region.insert(s).second)
                    q.push_back(s);
            }
        }
    }
    if (!region.count(non_opaque_exit)) {
        why = "cand_exit_not_in_region";
        return false;
    }
    // Verify single-entry & single-exit of `region`.
    for (BlockId b : region) {
        for (BlockId p : m.blocks[b].preds) {
            if (p >= m.blocks.size() || m.blocks[p].dead)
                continue;
            if (!region.count(p) && !(b == non_opaque_entry && p == cand_hdr)) {
                why = "cand_region_multi_entry";
                return false;
            }
        }
        for (BlockId s : m.blocks[b].succs) {
            if (s >= m.blocks.size() || m.blocks[s].dead)
                continue;
            if (!region.count(s) && !(b == non_opaque_exit && s == commit_merge)) {
                why = "cand_region_multi_exit";
                return false;
            }
        }
    }

    // Verify every candidate-only op (BufLoad, ImgSample, ReadFirstLane, etc.) is strictly inside `region`!
    for (auto [ob, oid] : cand_only_ops) {
        (void)oid;
        if (!region.count(ob)) {
            why = "side_op_outside_cand_region";
            return false;
        }
    }

    // 6. Match `commit_cond` and committed-hit selects in `non_opaque_exit`.
    auto is_bary_mul = [&](ValueId v, uint32_t chan) -> bool {
        v = peel_lane_select_new(m, v);
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& ins = m.insts[v];
        if (ins.op != Op::FMulLegacy && ins.op != Op::FMul)
            return false;
        for (int s = 0; s < 2; ++s)
            if (peel_lane_select_new(m, ins.args[s]) == rcp_det_core && from_bvh_chan(ins.args[1 - s], chan))
                return true;
        return false;
    };
    auto is_front_word = [&](ValueId v) -> bool {
        v = peel_lane_select_new(m, v);
        if (!v || v >= m.insts.size())
            return false;
        ValueId sel = v;
        if (m.insts[v].op == Op::IXor) {
            sel = 0;
            for (int s = 0; s < 2; ++s) {
                const ValueId a = peel_lane_select_new(m, m.insts[v].args[s]);
                const ValueId b = peel_lane_select_new(m, m.insts[v].args[1 - s]);
                if (a && a < m.insts.size() && m.insts[a].op == Op::IBfeU) {
                    uint32_t o = 0, w = 0;
                    const ValueId wv = strip_cast(m, m.insts[a].args[2]);
                    const bool w1 = (get_const_u32(m, wv, w) && w == 1u) ||
                                    (wv && wv < m.insts.size() && m.insts[wv].op == Op::IAnd &&
                                     ((get_const_u32(m, m.insts[wv].args[0], w) && w == 1u) ||
                                      (get_const_u32(m, m.insts[wv].args[1], w) && w == 1u)));
                    if (get_const_u32(m, m.insts[a].args[1], o) && o == 1u && w1)
                        sel = b;
                }
            }
        }
        sel = peel_lane_select_new(m, sel);
        if (!sel || sel >= m.insts.size() || m.insts[sel].op != Op::Select)
            return false;
        uint32_t c_fe = 0, c_ff = 0;
        if (!get_const_u32(m, peel_lane_select_new(m, m.insts[sel].args[1]), c_fe) ||
            !get_const_u32(m, peel_lane_select_new(m, m.insts[sel].args[2]), c_ff))
            return false;
        if (c_fe != 0xfeu || c_ff != 0xffu)
            return false;
        const ValueId cmp = unwrap_exec_land(m, m.insts[sel].args[0]);
        if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::FCmp ||
            m.insts[cmp].sub != uint32_t(CmpPred::FL_LT))
            return false;
        uint32_t z = 1;
        return get_const_f32_bits(m, m.insts[cmp].args[0], z) && z == 0u &&
               peel_lane_select_new(m, m.insts[cmp].args[1]) == rcp_det_core;
    };

    ValueId commit_cond = 0;
    for (ValueId id : m.blocks[non_opaque_exit].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::Select)
            continue;
        if (peels_to_val(m, ins.args[1], t_f32) && trace_to_hdr_phi(m, hdr, ins.args[2]) == phi_tmax &&
            b1_implies(m, ins.args[0], non_opaque_exec)) {
            commit_cond = ins.args[0];
            break;
        }
    }
    if (!commit_cond) {
        why = "cand_no_commit_cond_in_exit";
        return false;
    }

    ValueId phi_bary_u = 0, phi_bary_v = 0, phi_front_word = 0;
    ValueId cand_bary_u = 0, cand_bary_v = 0, cand_front_word = 0;
    std::vector<std::pair<ValueId, ValueId>> hit_node_phis; // (hdr_phi, cand_val)
    std::unordered_set<ValueId> dead_commit;
    bool terminate_on_first = false;

    for (ValueId id : m.blocks[non_opaque_exit].body) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::Select || ins.args[0] != commit_cond)
            continue;
        // Match terminate-on-first state update (`Select(commit_cond, 0, non_zero)`), proving that the opaque
        // path (`cand_hdr -> commit_merge`) ALSO terminates (sets the same `commit_merge` Phi to 0).
        uint32_t c1 = 99, c2 = 99;
        if (get_const_u32(m, ins.args[1], c1) && get_const_u32(m, ins.args[2], c2) && (c1 == 0u || c2 == 0u)) {
            if (c1 != 0u || c2 == 0u) {
                why = "cand_terminate_on_first_polarity";
                return false;
            }
            bool opaque_also_terminates = false;
            for (ValueId cmp_phi : m.blocks[commit_merge].phis) {
                const IrInst& cpi = m.insts[cmp_phi];
                if (cpi.flags & IF_Dead)
                    continue;
                const ValueId from_exit = phi_incoming(cpi, non_opaque_exit);
                if (peel_lane_select_new(m, from_exit) != id)
                    continue;
                const ValueId from_opq = phi_incoming(cpi, cand_hdr);
                uint32_t opq_c = 99;
                if (get_const_u32(m, peel_lane_select_new(m, from_opq), opq_c) && opq_c == 0u) {
                    opaque_also_terminates = true;
                    break;
                }
            }
            if (!opaque_also_terminates) {
                why = "cand_terminate_on_first_opaque_mismatch";
                return false;
            }
            terminate_on_first = true;
            dead_commit.insert(id);
            for (ValueId u : users[id]) {
                if (u < m.insts.size() && def_blk[u] == non_opaque_exit && m.insts[u].op == Op::LaneSelect &&
                    m.insts[u].args[1] == id)
                    dead_commit.insert(u);
            }
            continue;
        }
        const ValueId ph = trace_to_hdr_phi(m, hdr, ins.args[2]);
        if (!ph)
            continue;
        dead_commit.insert(id);
        for (ValueId u : users[id]) {
            if (u < m.insts.size() && def_blk[u] == non_opaque_exit && m.insts[u].op == Op::LaneSelect &&
                m.insts[u].args[1] == id)
                dead_commit.insert(u);
        }
        if (ph == phi_tmax) {
            continue;
        }
        if (is_bary_mul(ins.args[1], 2)) {
            phi_bary_u = ph;
            cand_bary_u = ins.args[1];
        } else if (is_bary_mul(ins.args[1], 3)) {
            phi_bary_v = ph;
            cand_bary_v = ins.args[1];
        } else if (is_front_word(ins.args[1])) {
            phi_front_word = ph;
            cand_front_word = ins.args[1];
        } else {
            hit_node_phis.push_back({ph, ins.args[1]});
        }
    }

    ValueId phi_hit_tri = 0, phi_hit_inst = 0;
    ValueId cand_tri_node = 0, cand_inst_node = 0;
    if (nested_bvh32) {
        if (hit_node_phis.size() == 1) {
            const ValueId nv = peel_lane_select_new(m, hit_node_phis[0].second);
            if (nv < def_blk.size() && def_blk[nv] != UINT32_MAX && loop_body.count(def_blk[nv])) {
                phi_hit_tri = hit_node_phis[0].first;
                cand_tri_node = hit_node_phis[0].second;
                cand_inst_node = cur_node_root;
            }
        } else if (hit_node_phis.size() == 2) {
            for (auto [ph, nv] : hit_node_phis) {
                const ValueId pv = peel_lane_select_new(m, nv);
                const BlockId db = (pv < def_blk.size()) ? def_blk[pv] : UINT32_MAX;
                if (db != UINT32_MAX && loop_body.count(db)) {
                    phi_hit_tri = ph;
                    cand_tri_node = nv;
                } else if (db != UINT32_MAX && audit_loop_body.count(db)) {
                    phi_hit_inst = ph;
                    cand_inst_node = nv;
                }
            }
        }
    } else if (hit_node_phis.size() == 1) {
        phi_hit_tri = hit_node_phis[0].first;
        cand_tri_node = hit_node_phis[0].second;
        // Even when the shader does not commit `phi_hit_inst` out of the loop (only `phi_hit_tri`), the candidate
        // region may still read the current instance node to load instance metadata or the BLAS base.
        // Recover `cand_inst_node` by checking values in `loop_body \ region` used inside `region` that classify as +1.
        auto has_live_region_use = [&](ValueId v) -> bool {
            for (ValueId u : users[v]) {
                if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && !dead_commit.count(u) &&
                    def_blk[u] != UINT32_MAX && region.count(def_blk[u]))
                    return true;
            }
            return false;
        };
        const BlockId tri_def_b =
            (cand_tri_node < def_blk.size() && def_blk[cand_tri_node] != UINT32_MAX) ? def_blk[cand_tri_node] : hdr;
        auto scan_inst_cand = [&](BlockId b) {
            if (cand_inst_node || !loop_body.count(b) || region.count(b))
                return;
            for (ValueId pid : m.blocks[b].phis) {
                if ((m.insts[pid].flags & IF_Dead) || pid == cand_tri_node)
                    continue;
                if (has_live_region_use(pid) &&
                    classify_cand_node_kind(m, loop_body, def_blk, pid, cur_node_root) > 0) {
                    cand_inst_node = pid;
                    return;
                }
            }
            for (ValueId id : m.blocks[b].body) {
                if ((m.insts[id].flags & IF_Dead) || id == cand_tri_node)
                    continue;
                if (has_live_region_use(id) && classify_cand_node_kind(m, loop_body, def_blk, id, cur_node_root) > 0) {
                    cand_inst_node = id;
                    return;
                }
            }
        };
        scan_inst_cand(tri_def_b);
        if (!cand_inst_node) {
            for (BlockId b : loop_body) {
                scan_inst_cand(b);
                if (cand_inst_node)
                    break;
            }
        }
    } else if (hit_node_phis.size() == 2) {
        for (auto [ph, nv] : hit_node_phis) {
            const int k = classify_cand_node_kind(m, loop_body, def_blk, nv, cur_node_root);
            if (k < 0) {
                phi_hit_tri = ph;
                cand_tri_node = nv;
            } else if (k > 0) {
                phi_hit_inst = ph;
                cand_inst_node = nv;
            }
        }
    }
    if (!phi_hit_tri || (hit_node_phis.size() == 2 && (!phi_hit_inst || phi_hit_tri == phi_hit_inst))) {
        why = "cand_ambiguous_hit_node_phis";
        return false;
    }

    // Also find LaneSelect wrappers of cand_tri_node / cand_inst_node / cand_bary_u / cand_bary_v / cand_front_word in
    // cand_hdr.
    std::unordered_set<BlockId> tri_and_cand = region;
    tri_and_cand.insert(tri_blk);
    tri_and_cand.insert(cand_hdr);

    // Even when the shader does not commit barycentrics / front_word out of the loop (e.g. terminate-on-first
    // shadow rays), the non-opaque candidate region may still read them from `tri_blk` / `cand_hdr` for alpha-test.
    for (BlockId b : {tri_blk, cand_hdr}) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (!cand_bary_u && is_bary_mul(id, 2))
                cand_bary_u = id;
            if (!cand_bary_v && is_bary_mul(id, 3))
                cand_bary_v = id;
            if (!cand_front_word && is_front_word(id))
                cand_front_word = id;
        }
    }

    auto collect_cand_aliases = [&](ValueId root, std::unordered_set<ValueId>& dst) {
        if (!root)
            return;
        collect_aliases(m, users, root, audit_loop_body, def_blk, dst);
        for (BlockId b : {tri_blk, cand_hdr}) {
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::LaneSelect &&
                    (ins.args[0] == cand_exec || b1_implies(m, non_opaque_exec, ins.args[0])) &&
                    (dst.count(ins.args[1]) || strip_cast(m, ins.args[1]) == strip_cast(m, root)))
                    collect_aliases(m, users, id, audit_loop_body, def_blk, dst);
            }
        }
    };
    collect_cand_aliases(t_f32, out.cand_t_aliases);
    collect_cand_aliases(cand_t, out.cand_t_aliases);
    collect_cand_aliases(cand_bary_u, out.cand_u_aliases);
    collect_cand_aliases(cand_bary_v, out.cand_v_aliases);
    collect_cand_aliases(cand_front_word, out.cand_front_aliases);
    collect_cand_aliases(cand_tri_node, out.cand_tri_aliases);
    collect_cand_aliases(cand_inst_node, out.cand_inst_aliases);

    // 7. Match Xbox BVH4 metadata loads strictly inside `region`!
    std::vector<BlockId> region_vec(region.begin(), region.end());
    std::unordered_set<BlockId> outside_region;
    for (BlockId b : m.rpo)
        if (!m.blocks[b].dead && !region.count(b))
            outside_region.insert(b);
    match_bvh4_metadata_loads(m, users, region_vec, tlas_d0, tlas_d1, cand_inst_node, cand_tri_node, out.cand_meta_reps,
                              &dead_commit, &outside_region, &def_blk, /*allow_o2w=*/true,
                              /*allow_pos=*/allow_pos_fetch);
    out.cand_meta_dead = compute_meta_dead_set(m, users, out.cand_meta_reps, outside_region, def_blk,
                                               out.cand_meta_ls_bypass, true, &dead_commit);
    if (dbg) {
        dbg.printf("[rayquery]   cand(hdr=bb%u) meta_reps=%zu meta_dead=%zu ls_bypass=%zu\n", hdr,
                   out.cand_meta_reps.size(), out.cand_meta_dead.size(), out.cand_meta_ls_bypass.size());
    }

    // 8. Identify & prove ALL extra loop-carried accumulators touched inside `region`!
    std::unordered_set<ValueId> std_hit_phis{phi_tmax, phi_hit_tri};
    if (phi_hit_inst)
        std_hit_phis.insert(phi_hit_inst);
    if (phi_bary_u)
        std_hit_phis.insert(phi_bary_u);
    if (phi_bary_v)
        std_hit_phis.insert(phi_bary_v);
    if (phi_front_word)
        std_hit_phis.insert(phi_front_word);

    // Helper for nested bvh32: verify that `start_v` traces backward purely through Copy/Bitcast/Phi inside
    // `audit_loop_body \ region` exclusively into `allowed` roots (no arbitrary in-shell modifications).
    auto traces_purely_to = [&](ValueId start_v, const std::unordered_set<ValueId>& allowed) -> bool {
        if (!start_v || start_v >= m.insts.size())
            return false;
        std::vector<ValueId> w{start_v};
        std::unordered_set<ValueId> vis;
        for (int st = 0; !w.empty(); ++st) {
            if (st > 128)
                return false;
            const ValueId cur = strip_cast(m, w.back());
            w.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            if (allowed.count(cur))
                continue;
            const BlockId cb = def_blk[cur];
            if (cb == UINT32_MAX || !audit_loop_body.count(cb) || region.count(cb))
                return false;
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::Phi && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2)
                    w.push_back(ci.extra[k]);
            } else {
                return false;
            }
        }
        return true;
    };
    auto find_outer_exit_phi = [&](ValueId target_outer_p, ValueId inner_p = 0, ValueId cmp_phi = 0) -> ValueId {
        if (!nested_bvh32 || !target_outer_p || outer_exit_blk == UINT32_MAX || !outer_exit_preds ||
            outer_exit_preds->empty())
            return 0;
        const ValueId base_outer = strip_cast(m, target_outer_p);
        std::unordered_set<ValueId> allowed{base_outer};
        if (inner_p)
            allowed.insert(strip_cast(m, inner_p));
        if (cmp_phi)
            allowed.insert(strip_cast(m, cmp_phi));
        ValueId found = 0;
        for (ValueId epid : m.blocks[outer_exit_blk].phis) {
            const IrInst& epi = m.insts[epid];
            if (epi.flags & IF_Dead)
                continue;
            bool ok = true;
            bool any_arm = false;
            for (BlockId ep : *outer_exit_preds) {
                const ValueId arm = phi_incoming(epi, ep);
                if (!arm) {
                    ok = false;
                    break;
                }
                any_arm = true;
                if (inner_p || cmp_phi) {
                    if (!traces_purely_to(arm, allowed)) {
                        ok = false;
                        break;
                    }
                } else {
                    const ValueId bv = strip_cast(m, arm);
                    bool match = (bv == base_outer);
                    if (!match && outer_latches) {
                        for (BlockId lb : *outer_latches) {
                            if (strip_cast(m, phi_incoming(m.insts[target_outer_p], lb)) == bv) {
                                match = true;
                                break;
                            }
                        }
                    }
                    if (!match && trace_to_hdr_phi(m, eff_outer_hdr, bv) == target_outer_p)
                        match = true;
                    if (!match) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && any_arm) {
                if (found && found != epid)
                    return 0;
                found = epid;
            }
        }
        return found;
    };

    // Build map: hdr_phi -> commit_merge Phi whose cand_hdr arm == hdr_phi and non_opaque_exit arm != hdr_phi.
    const ValueId outer_hit_tri_phi =
        (nested_bvh32 && phi_hit_tri) ? trace_to_hdr_phi(m, eff_outer_hdr, phi_incoming(m.insts[phi_hit_tri], blas_pre))
                                      : 0;
    const ValueId outer_hit_inst_phi =
        (nested_bvh32 && phi_hit_inst)
            ? trace_to_hdr_phi(m, eff_outer_hdr, phi_incoming(m.insts[phi_hit_inst], blas_pre))
            : 0;
    const ValueId final_tmax_esc =
        nested_bvh32 ? find_outer_exit_phi(eff_outer_tmax) : phi_incoming(m.insts[phi_tmax], latch);
    const ValueId exit_hit_tri =
        nested_bvh32 ? find_outer_exit_phi(outer_hit_tri_phi) : phi_incoming(m.insts[phi_hit_tri], latch);
    const ValueId exit_hit_inst = nested_bvh32 ? (outer_hit_inst_phi ? find_outer_exit_phi(outer_hit_inst_phi) : 0)
                                               : (phi_hit_inst ? phi_incoming(m.insts[phi_hit_inst], latch) : 0);
    std::unordered_set<ValueId> post_meta_dead;
    if (exit_hit_tri) {
        std::vector<BlockId> outside_loop_vec;
        for (BlockId b : m.rpo)
            if (!m.blocks[b].dead && !audit_loop_body.count(b))
                outside_loop_vec.push_back(b);
        std::vector<Bvh4MetaReplacement> post_meta_tmp;
        match_bvh4_metadata_loads(m, users, outside_loop_vec, tlas_d0, tlas_d1, exit_hit_inst, exit_hit_tri,
                                  post_meta_tmp, nullptr, nullptr, nullptr, /*allow_o2w=*/true,
                                  /*allow_pos=*/allow_pos_fetch);
        std::vector<std::pair<ValueId, ValueId>> post_ls_tmp;
        post_meta_dead = compute_meta_dead_set(m, users, post_meta_tmp, audit_loop_body, def_blk, post_ls_tmp);
    }
    if (extra_post_meta_dead)
        post_meta_dead.insert(extra_post_meta_dead->begin(), extra_post_meta_dead->end());

    // Find every header Phi (outside std_hit_phis) that has a live use inside `region` (ignoring dead_commit /
    // meta_dead).
    std::unordered_map<ValueId, ExtraAccumInfo> accum_by_phi;
    for (ValueId pid : m.blocks[hdr].phis) {
        const IrInst& pins = m.insts[pid];
        if ((pins.flags & IF_Dead) || std_hit_phis.count(pid) || pins.ty == Ty::B1 || pins.ty == Ty::Mask)
            continue;
        bool used_in_region = false;
        for (ValueId u : users[pid]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || dead_commit.count(u) ||
                out.cand_meta_dead.count(u))
                continue;
            if (def_blk[u] != UINT32_MAX && region.count(def_blk[u])) {
                used_in_region = true;
                break;
            }
        }
        if (!used_in_region)
            continue;
        // Find the commit_merge Phi carrying `pid` out of `non_opaque_exit`.
        ValueId exit_arm = 0;
        ValueId cmp_phi_id = 0;
        for (ValueId cmp_phi : m.blocks[commit_merge].phis) {
            const IrInst& cpi = m.insts[cmp_phi];
            if (cpi.flags & IF_Dead)
                continue;
            const ValueId from_hdr = phi_incoming(cpi, cand_hdr);
            const ValueId from_exit = phi_incoming(cpi, non_opaque_exit);
            if (from_hdr == pid && from_exit && from_exit != pid) {
                exit_arm = from_exit;
                cmp_phi_id = cmp_phi;
                break;
            }
        }
        if (!exit_arm)
            continue; // Read-only or inactive carryover — checked in step 9.
        if (nested_bvh32) {
            const ValueId init_b = phi_incoming(pins, blas_pre);
            const ValueId outer_p = trace_to_hdr_phi(m, eff_outer_hdr, init_b);
            const ValueId outer_init = outer_p ? phi_incoming(m.insts[outer_p], pre) : 0;
            // Prove exact TLAS/BLAS shell-carry induction: non-candidate shell arms carry `outer_p`/`pid`/`cmp_phi_id`
            // unmodified across every BLAS and TLAS back-edge and every outer exit edge.
            bool shell_carry_ok = (outer_p && outer_init && cmp_phi_id && outer_latches && !outer_latches->empty());
            if (shell_carry_ok) {
                const std::unordered_set<ValueId> allowed{strip_cast(m, outer_p), strip_cast(m, pid),
                                                          strip_cast(m, cmp_phi_id)};
                if (!traces_purely_to(init_b, {strip_cast(m, outer_p)}))
                    shell_carry_ok = false;
                for (size_t k = 0; shell_carry_ok && k + 1 < pins.extra.size(); k += 2) {
                    if (BlockId(pins.extra[k + 1]) == blas_pre)
                        continue;
                    if (!traces_purely_to(pins.extra[k], allowed))
                        shell_carry_ok = false;
                }
                for (BlockId lb : *outer_latches) {
                    if (!shell_carry_ok)
                        break;
                    if (!traces_purely_to(phi_incoming(m.insts[outer_p], lb), allowed))
                        shell_carry_ok = false;
                }
            }
            const ValueId acc_exit_val = shell_carry_ok ? find_outer_exit_phi(outer_p, pid, cmp_phi_id) : 0;
            if (outer_init &&
                only_dead_vgpr_carryover(m, users, pid, non_opaque_exec, out.cand_meta_dead, &outside_region, &def_blk,
                                         &dead_commit) &&
                (!acc_exit_val || is_inactive_fallback_only(m, users, acc_exit_val, outer_init, entry_exec,
                                                            audit_loop_body, def_blk, &post_meta_dead))) {
                ExtraAccumInfo ai;
                ai.hdr_phi = pid;
                ai.outer_hdr_phi = outer_p;
                ai.init_val = outer_init;
                ai.exit_arm = exit_arm;
                ai.loop_exit_val = acc_exit_val;
                ai.dead_on_active = true;
                accum_by_phi[pid] = ai;
                continue;
            }
            if (!shell_carry_ok) {
                if (dbg) {
                    dbg.printf("[rayquery]     bvh32_extra_accum pid=%%%u exit_arm=%%%u(%s) init_b=%%%u(%s) "
                               "outer_p=%%%u shell_carry=0\n",
                               pid, exit_arm, op_name(m.insts[exit_arm].op), init_b,
                               init_b ? op_name(m.insts[init_b].op) : "0", outer_p);
                }
                why = "bvh32_cand_extra_accum_%" + std::to_string(pid);
                return false;
            }
            ExtraAccumInfo ai;
            ai.hdr_phi = pid;
            ai.outer_hdr_phi = outer_p;
            ai.init_val = outer_init;
            ai.exit_arm = exit_arm;
            ai.loop_exit_val = acc_exit_val;
            ai.dead_on_active = false; // Must still pass explicit min_t / argmin / monotone_counter proof below.
            accum_by_phi[pid] = ai;
            continue;
        }
        const ValueId loop_exit_val = phi_incoming(pins, latch);
        const ValueId init_val = phi_incoming(pins, pre);
        ExtraAccumInfo ai;
        ai.hdr_phi = pid;
        ai.init_val = init_val;
        ai.exit_arm = exit_arm;
        ai.loop_exit_val = loop_exit_val;
        ai.dead_on_active = is_inactive_fallback_only(m, users, loop_exit_val, init_val, entry_exec, loop_body, def_blk,
                                                      &post_meta_dead);
        accum_by_phi[pid] = ai;
    }
    if (terminate_on_first) {
        for (const auto& [pid, ai] : accum_by_phi) {
            (void)pid;
            if (!ai.dead_on_active) {
                why = "cand_terminate_with_extra_accums";
                return false;
            }
        }
    }

    // Compute active-lane exec predicates across `region` for exact diamond-merge dataflow proof.
    std::unordered_map<BlockId, ValueId> blk_exec, skip_edge_guard;
    compute_region_exec(m, non_opaque_entry, non_opaque_exec, region, blk_exec, skip_edge_guard);

    // Pass 1: prove min_t accumulators and collect their post-loop `<= final_tmax` guard predicates.
    std::unordered_map<ValueId, std::unordered_set<ValueId>> min_t_guards; // hdr_phi -> guard B1s
    for (auto& [pid, ai] : accum_by_phi) {
        if (ai.dead_on_active)
            continue;
        ValueId upd_cond = 0;
        if (prove_in_region_min_t(m, pid, ai.exit_arm, region, def_blk, out.cand_t_aliases, blk_exec, skip_edge_guard,
                                  upd_cond, entry_exec)) {
            std::unordered_set<ValueId> guards;
            if (!ai.loop_exit_val ||
                verify_min_t_postloop_guarded(m, users, ai.loop_exit_val, final_tmax_esc, entry_exec, audit_loop_body,
                                              def_blk, post_meta_dead, guards, paired_safe_phis, proven_rq_min_t_phis,
                                              exit_hit_tri)) {
                ai.is_min_t = true;
                ai.update_cond = upd_cond;
                min_t_guards[pid] = std::move(guards);
            }
        }
    }
    // Pass 2: prove companion argmin_t payload accumulators paired with a proven min_t accumulator.
    for (auto& [pid, ai] : accum_by_phi) {
        if (ai.dead_on_active || ai.is_min_t)
            continue;
        for (const auto& [mpid, mai] : accum_by_phi) {
            if (!mai.is_min_t || !mai.update_cond)
                continue;
            if (prove_in_region_argmin_payload(m, pid, ai.exit_arm, mai.update_cond, region, def_blk, blk_exec,
                                               skip_edge_guard) &&
                (!ai.loop_exit_val ||
                 verify_argmin_payload_postloop_guarded(m, users, ai.loop_exit_val, entry_exec, audit_loop_body,
                                                        def_blk, post_meta_dead, min_t_guards[mpid], paired_safe_phis,
                                                        proven_rq_argmin_phis))) {
                ai.is_argmin_payload = true;
                ai.paired_min_phi = mpid;
                break;
            }
        }
    }
    // Pass 3: prove monotone candidate budget counters (`iadd(inc, hdr_phi)` inside region, post-loop only flowing into
    // paired/downstream candidate queries or overwritten on active lanes).
    for (auto& [pid, ai] : accum_by_phi) {
        if (ai.dead_on_active || ai.is_min_t || ai.is_argmin_payload)
            continue;
        if (prove_in_region_monotone_counter(m, pid, ai.exit_arm, region, def_blk, blk_exec, skip_edge_guard)) {
            std::unordered_set<ValueId> cnt_ignore = post_meta_dead;
            if (paired_safe_phis)
                cnt_ignore.insert(paired_safe_phis->begin(), paired_safe_phis->end());
            if (proven_rq_counter_phis)
                cnt_ignore.insert(proven_rq_counter_phis->begin(), proven_rq_counter_phis->end());
            if (!ai.loop_exit_val || is_inactive_fallback_only(m, users, ai.loop_exit_val, ai.init_val, entry_exec,
                                                               audit_loop_body, def_blk, &cnt_ignore)) {
                ai.is_monotone_counter = true;
            }
        }
    }
    for (auto& [pid, ai] : accum_by_phi) {
        if (!ai.dead_on_active && !ai.is_min_t && !ai.is_argmin_payload && !ai.is_monotone_counter) {
            if (dbg) {
                ValueId tmp_c = 0;
                const bool in_min = prove_in_region_min_t(m, pid, ai.exit_arm, region, def_blk, out.cand_t_aliases,
                                                          blk_exec, skip_edge_guard, tmp_c, entry_exec);
                bool post_min = false;
                if (in_min) {
                    std::unordered_set<ValueId> tg;
                    post_min = !ai.loop_exit_val ||
                               verify_min_t_postloop_guarded(m, users, ai.loop_exit_val, final_tmax_esc, entry_exec,
                                                             audit_loop_body, def_blk, post_meta_dead, tg,
                                                             paired_safe_phis, proven_rq_min_t_phis, exit_hit_tri);
                }
                bool in_arg = false, post_arg = false;
                for (const auto& [mpid, mai] : accum_by_phi) {
                    if (mai.is_min_t && mai.update_cond) {
                        if (prove_in_region_argmin_payload(m, pid, ai.exit_arm, mai.update_cond, region, def_blk,
                                                           blk_exec, skip_edge_guard)) {
                            in_arg = true;
                            post_arg = !ai.loop_exit_val ||
                                       verify_argmin_payload_postloop_guarded(
                                           m, users, ai.loop_exit_val, entry_exec, audit_loop_body, def_blk,
                                           post_meta_dead, min_t_guards[mpid], paired_safe_phis, proven_rq_argmin_phis);
                        }
                    }
                }
                std::string line;
                appendf(line,
                        "[rayquery]     accum %%%u exit=%%%u: in_min=%d post_min=%d in_arg=%d post_arg=%d "
                        "(live_users_in_region:",
                        pid, ai.loop_exit_val, int(in_min), int(post_min), int(in_arg), int(post_arg));
                for (ValueId u : users[pid])
                    if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && !dead_commit.count(u) &&
                        !out.cand_meta_dead.count(u) && def_blk[u] != UINT32_MAX && region.count(def_blk[u]))
                        appendf(line, " %%%u(%s)", u, op_name(m.insts[u].op));
                line += ")\n";
                dbg.write(line);
            }
            why = "order_dependent_loop_accumulator_%" + std::to_string(pid) + "(exit=%" +
                  std::to_string(ai.loop_exit_val) + ")";
            return false;
        }
        out.extra_accums.push_back(ai);
    }

    // 9. Audit EVERY remaining shell input (defined in `loop_body \ region`) used by live instructions in `region`.
    std::unordered_set<ValueId> mapped_inputs;
    mapped_inputs.insert(non_opaque_exec);
    if (non_opaque_mask)
        mapped_inputs.insert(non_opaque_mask);
    for (ValueId v : out.cand_t_aliases)
        mapped_inputs.insert(v);
    for (ValueId v : out.cand_u_aliases)
        mapped_inputs.insert(v);
    for (ValueId v : out.cand_v_aliases)
        mapped_inputs.insert(v);
    for (ValueId v : out.cand_front_aliases)
        mapped_inputs.insert(v);
    for (const auto& ai : out.extra_accums)
        mapped_inputs.insert(ai.hdr_phi);

    auto is_only_inactive_or_zero_in_region = [&](ValueId v) -> int {
        // Returns: 1 = only zero-tested (cand_inst/tri node -> map to 1u), 2 = only inactive LaneSelect arm -> map to
        // 0, 0 = unsafe.
        const bool is_node = out.cand_inst_aliases.count(v) || out.cand_tri_aliases.count(v);
        bool all_zero_test = is_node;
        bool all_inactive_arm = true;
        for (ValueId u : users[v]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || dead_commit.count(u) ||
                out.cand_meta_dead.count(u))
                continue;
            if (def_blk[u] == UINT32_MAX || !region.count(def_blk[u]))
                continue;
            const IrInst& ui = m.insts[u];
            const bool is_inact =
                (ui.op == Op::LaneSelect && ui.args[2] == v && ui.args[1] != v &&
                 b1_implies(m, ui.args[0], non_opaque_exec)) ||
                (ui.op == Op::Phi && only_dead_vgpr_carryover(m, users, u, non_opaque_exec, out.cand_meta_dead,
                                                              &outside_region, &def_blk, &dead_commit));
            if (!is_inact)
                all_inactive_arm = false;
            if (all_zero_test) {
                bool zt = is_inact;
                if (ui.op == Op::ICmp &&
                    ((ui.sub & 7u) == uint32_t(CmpPred::EQ) || (ui.sub & 7u) == uint32_t(CmpPred::NE))) {
                    const ValueId other = (ui.args[0] == v) ? ui.args[1] : ui.args[0];
                    uint32_t c0 = 1;
                    if (get_const_u32(m, other, c0) && c0 == 0u)
                        zt = true;
                }
                if (!zt)
                    all_zero_test = false;
            }
        }
        if (all_zero_test)
            return 1;
        if (all_inactive_arm)
            return 2;
        return 0;
    };

    auto find_loop_invariant_source = [&](ValueId root) -> ValueId {
        // Prove `root` is loop-invariant across `audit_loop_body`: every path backward through Copy / Bitcast / Phi /
        // LaneSelect (whose predicate is disjoint from `non_opaque_exec`) reaches the SAME single value defined
        // outside `audit_loop_body` (ignoring self-cycles inside `audit_loop_body`).
        ValueId ext_leaf = 0;
        std::vector<ValueId> w{root};
        std::unordered_set<ValueId> vis;
        int steps = 0;
        while (!w.empty()) {
            if (++steps > 64)
                return 0;
            const ValueId cur = w.back();
            w.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const BlockId db = def_blk[cur];
            if (db == UINT32_MAX || !audit_loop_body.count(db)) {
                const ValueId sc = strip_cast(m, cur);
                if (!ext_leaf)
                    ext_leaf = sc;
                else if (ext_leaf != sc)
                    return 0;
                continue;
            }
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::Copy || ci.op == Op::Bitcast) {
                w.push_back(ci.args[0]);
            } else if (ci.op == Op::Phi && !ci.extra.empty()) {
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2)
                    w.push_back(ci.extra[k]);
            } else if (ci.op == Op::LaneSelect && ci.args[2] &&
                       (b1_disjoint(m, non_opaque_exec, ci.args[0]) || b1_disjoint(m, ci.args[0], non_opaque_exec))) {
                w.push_back(ci.args[2]);
            } else {
                return 0;
            }
        }
        return ext_leaf;
    };

    std::unordered_set<ValueId> inv_seen;
    for (BlockId b : region) {
        auto check_op = [&](ValueId op) -> bool {
            if (!op || op >= m.insts.size())
                return true;
            const BlockId db = def_blk[op];
            if (db == UINT32_MAX || !audit_loop_body.count(db) || region.count(db))
                return true;
            if (mapped_inputs.count(op))
                return true;
            // On a terminate-on-first ray, any lane executing `non_opaque_region` has not committed a hit yet
            // (because committing immediately terminates the ray), so committed hit-state Phis (`std_hit_phis`)
            // still hold their exact pre-loop initial value.
            if (terminate_on_first) {
                const ValueId core = strip_cast(m, op);
                if (std_hit_phis.count(core)) {
                    const ValueId outer_hp =
                        nested_bvh32 ? trace_to_hdr_phi(m, eff_outer_hdr, phi_incoming(m.insts[core], blas_pre)) : core;
                    const ValueId init_v = outer_hp ? phi_incoming(m.insts[outer_hp], pre) : 0;
                    if (init_v) {
                        if (inv_seen.insert(op).second)
                            out.invariant_inputs.push_back({op, init_v});
                        return true;
                    }
                }
            }
            if (ValueId ext = find_loop_invariant_source(op)) {
                if (inv_seen.insert(op).second)
                    out.invariant_inputs.push_back({op, ext});
                return true;
            }
            const int k = is_only_inactive_or_zero_in_region(op);
            if (k == 1)
                return true;
            if (k == 2) {
                out.inactive_zero_inputs.insert(op);
                return true;
            }
            if (dbg) {
                const IrInst& oi = m.insts[op];
                const ValueId a0 = oi.args[0];
                std::string line;
                appendf(line, "[rayquery]   unmapped %%%u (%s@bb%u a0=%%%u[%s@bb%u] a1=%%%u a2=%%%u is_node=%d", op,
                        op_name(oi.op), def_blk[op], a0, a0 ? op_name(m.insts[a0].op) : "0", a0 ? def_blk[a0] : 0,
                        oi.args[1], oi.args[2], int(out.cand_inst_aliases.count(op) || out.cand_tri_aliases.count(op)));
                if (oi.op == Op::Phi) {
                    line += " arms:";
                    for (size_t k = 0; k + 1 < oi.extra.size(); k += 2) {
                        const ValueId av = oi.extra[k];
                        appendf(line, " [%%%u(%s)@bb%u", av, av ? op_name(m.insts[av].op) : "0", oi.extra[k + 1]);
                        if (av && m.insts[av].op == Op::Phi) {
                            for (size_t j = 0; j + 1 < m.insts[av].extra.size(); j += 2)
                                appendf(line, "<-%%%u(%s@bb%u)", m.insts[av].extra[j],
                                        m.insts[av].extra[j] ? op_name(m.insts[m.insts[av].extra[j]].op) : "0",
                                        m.insts[av].extra[j + 1]);
                        }
                        line.push_back(']');
                    }
                } else if (a0 && m.insts[a0].op == Op::Phi) {
                    line += " a0_arms:";
                    for (size_t k = 0; k + 1 < m.insts[a0].extra.size(); k += 2)
                        appendf(line, " [%%%u(%s@bb%u)@bb%u]", m.insts[a0].extra[k],
                                m.insts[a0].extra[k] ? op_name(m.insts[m.insts[a0].extra[k]].op) : "0",
                                m.insts[a0].extra[k] ? def_blk[m.insts[a0].extra[k]] : 0, m.insts[a0].extra[k + 1]);
                }
                line += ") live users in region:";
                for (ValueId u : users[op]) {
                    if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && !dead_commit.count(u) &&
                        !out.cand_meta_dead.count(u) && def_blk[u] != UINT32_MAX && region.count(def_blk[u]))
                        appendf(line, " %%%u(%s@bb%u a0=%%%u a1=%%%u)", u, op_name(m.insts[u].op), def_blk[u],
                                m.insts[u].args[0], m.insts[u].args[1]);
                }
                line.push_back('\n');
                dbg.write(line);
            }
            why = "unmapped_shell_input_to_cand_%" + std::to_string(op);
            return false;
        };
        for (ValueId pid : m.blocks[b].phis) {
            const IrInst& ins = m.insts[pid];
            if ((ins.flags & IF_Dead) || out.cand_meta_dead.count(pid))
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                if (!check_op(ins.extra[k]))
                    return false;
            }
        }
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || dead_commit.count(id) || out.cand_meta_dead.count(id))
                continue;
            for (ValueId a : ins.args)
                if (!check_op(a))
                    return false;
            for (ValueId a : ins.extra)
                if (!check_op(a))
                    return false;
        }
        if (m.blocks[b].term && !(m.insts[m.blocks[b].term].flags & IF_Dead)) {
            const IrInst& ins = m.insts[m.blocks[b].term];
            for (ValueId a : ins.args)
                if (!check_op(a))
                    return false;
        }
    }

    auto lift_phi = [&](ValueId ph) -> ValueId {
        if (!ph || !nested_bvh32)
            return ph;
        return trace_to_hdr_phi(m, eff_outer_hdr, phi_incoming(m.insts[ph], blas_pre));
    };
    const ValueId out_phi_hit_tri = lift_phi(phi_hit_tri);
    const ValueId out_phi_hit_inst = lift_phi(phi_hit_inst);
    const ValueId out_phi_bary_u = lift_phi(phi_bary_u);
    const ValueId out_phi_bary_v = lift_phi(phi_bary_v);
    const ValueId out_phi_front = lift_phi(phi_front_word);
    if (!out_phi_hit_tri || (phi_hit_inst && !out_phi_hit_inst) || (phi_bary_u && !out_phi_bary_u) ||
        (phi_bary_v && !out_phi_bary_v) || (phi_front_word && !out_phi_front)) {
        why = "bvh32_cand_outer_phi_lift_failed";
        return false;
    }

    out.tri_blk = tri_blk;
    out.cand_hdr = cand_hdr;
    out.non_opaque_entry = non_opaque_entry;
    out.non_opaque_exit = non_opaque_exit;
    out.commit_merge = commit_merge;
    out.non_opaque_region = std::move(region);
    out.cand_exec = cand_exec;
    out.non_opaque_exec = non_opaque_exec;
    out.non_opaque_mask = non_opaque_mask;
    out.commit_cond = commit_cond;
    out.tmin_val = tmin_ssa;
    out.cand_t = cand_t;
    out.cand_bary_u = cand_bary_u;
    out.cand_bary_v = cand_bary_v;
    out.cand_front_word = cand_front_word;
    out.cand_tri_node = cand_tri_node;
    out.cand_inst_node = cand_inst_node;
    out.phi_hit_tri = out_phi_hit_tri;
    out.phi_hit_inst = out_phi_hit_inst;
    out.phi_tmax = eff_outer_tmax;
    out.phi_bary_u = out_phi_bary_u;
    out.phi_bary_v = out_phi_bary_v;
    out.phi_front_word = out_phi_front;
    out.terminate_on_first = terminate_on_first;
    out.dead_commit_insts = std::move(dead_commit);
    return true;
}

} // namespace xlat::ir::rq_detail
