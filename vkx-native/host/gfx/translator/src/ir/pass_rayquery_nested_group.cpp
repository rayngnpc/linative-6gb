// Multi-site nested bvh32 shared-consumer metadata group planner for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Side-effect-free multi-site nested bvh32 shared-consumer metadata planner.
// Discovers all reaching nested bvh32 producer queries feeding a shared post-loop metadata merge block M
// (across sequential cascades, retries, and skip edges), verifies correlated `(hit_tri, hit_inst, tlas)`
// provenance on every reaching path, matches shared BVH4 metadata loads, and re-verifies every member site.
bool plan_nested_bvh32_group(const IrModule& m, const Cfg& g, const std::vector<BlockId>& def_blk,
                             const std::vector<std::vector<ValueId>>& users, const AnalyzedSite& trigger_site,
                             const std::vector<std::pair<BlockId, ValueId>>& sites,
                             const std::unordered_set<ValueId>& consumed_sites, TraceLog dbg, bool allow_pos_fetch,
                             NestedBvh32GroupPlan& out_plan, const std::unordered_set<ValueId>* proven_rq_min_t_phis,
                             const std::unordered_set<ValueId>* proven_rq_argmin_phis,
                             const std::unordered_set<ValueId>* proven_rq_counter_phis) {
    out_plan = NestedBvh32GroupPlan{};
    if (!trigger_site.is_nested_bvh32 || !trigger_site.exit_hit_tri || !trigger_site.exit_hit_inst ||
        !trigger_site.tlas_shr8_lo || !trigger_site.tlas_shr8_hi) {
        if (dbg)
            dbg.printf("[rayquery]   bvh32 group bail0 hdr=bb%u exit=bb%u tri=%%%u inst=%%%u tlo=%%%u thi=%%%u\n",
                       trigger_site.hdr, trigger_site.exit_blk, trigger_site.exit_hit_tri, trigger_site.exit_hit_inst,
                       trigger_site.tlas_shr8_lo, trigger_site.tlas_shr8_hi);
        return false;
    }

    // 1. Locate candidate shared post-loop merge block M reachable from `trigger_site.exit_blk` via <= 2 single-succ
    //    hops, containing Phis `m_tri` and `m_inst` taking `trigger_site.exit_hit_tri` / `exit_hit_inst`.
    BlockId merge_blk = UINT32_MAX;
    BlockId trig_arm_pred = UINT32_MAX;
    {
        BlockId cur_b = trigger_site.exit_blk;
        for (int hop = 0; hop < 3 && cur_b < m.blocks.size() && !m.blocks[cur_b].dead; ++hop) {
            if (hop > 0 && m.blocks[cur_b].preds.size() >= 2) {
                merge_blk = cur_b;
                break;
            }
            if (m.blocks[cur_b].succs.size() == 1 && !trigger_site.loop_body.count(m.blocks[cur_b].succs[0])) {
                trig_arm_pred = cur_b;
                cur_b = m.blocks[cur_b].succs[0];
            } else {
                break;
            }
        }
    }
    if (merge_blk == UINT32_MAX || trig_arm_pred == UINT32_MAX || merge_blk >= m.blocks.size() ||
        m.blocks[merge_blk].dead)
        return false;

    ValueId m_tri = 0, m_inst = 0;
    for (ValueId pid : m.blocks[merge_blk].phis) {
        const IrInst& pi = m.insts[pid];
        if (pi.flags & IF_Dead)
            continue;
        const ValueId inc = phi_incoming(pi, trig_arm_pred);
        if (inc == trigger_site.exit_hit_tri)
            m_tri = pid;
        else if (inc == trigger_site.exit_hit_inst)
            m_inst = pid;
    }
    if (!m_tri || !m_inst)
        return false;

    auto same_tlas_word = [&](ValueId v, ValueId expected_shr8, ValueId d0, ValueId d1, bool want_hi,
                              ValueId exec) -> bool {
        ValueId pv = v;
        for (int d = 0; d < 8 && pv && pv < m.insts.size(); ++d) {
            pv = strip_cast(m, pv);
            if (pv < m.insts.size() && m.insts[pv].op == Op::LaneSelect &&
                (!exec || m.insts[pv].args[0] == exec || b1_implies(m, exec, m.insts[pv].args[0]))) {
                pv = m.insts[pv].args[1];
                continue;
            }
            break;
        }
        if (!pv || pv >= m.insts.size())
            return false;
        if (pv == expected_shr8)
            return true;
        if (pv == (want_hi ? strip_cast(m, d1) : strip_cast(m, d0)))
            return true;
        if (m.insts[pv].op == (want_hi ? Op::Hi32 : Op::Lo32)) {
            const ValueId sh = strip_cast(m, m.insts[pv].args[0]);
            uint32_t sh8 = 0;
            if (sh && sh < m.insts.size() && m.insts[sh].op == Op::ILShr64 &&
                get_const_u32(m, m.insts[sh].args[1], sh8) && sh8 == 8u) {
                const ValueId pk = strip_cast(m, m.insts[sh].args[0]);
                if (pk && pk < m.insts.size() && m.insts[pk].op == Op::Pack64 &&
                    strip_cast(m, m.insts[pk].args[0]) == strip_cast(m, d0) &&
                    strip_cast(m, m.insts[pk].args[1]) == strip_cast(m, d1))
                    return true;
            }
        }
        return false;
    };

    ValueId m_tlas_lo = 0, m_tlas_hi = 0;
    for (ValueId pid : m.blocks[merge_blk].phis) {
        const IrInst& pi = m.insts[pid];
        if (pi.flags & IF_Dead)
            continue;
        const ValueId inc = phi_incoming(pi, trig_arm_pred);
        if (!inc)
            continue;
        if (!m_tlas_lo && same_tlas_word(inc, trigger_site.tlas_shr8_lo, trigger_site.tlas_d0, trigger_site.tlas_d1,
                                         false, trigger_site.entry_exec))
            m_tlas_lo = pid;
        else if (!m_tlas_hi && same_tlas_word(inc, trigger_site.tlas_shr8_hi, trigger_site.tlas_d0,
                                              trigger_site.tlas_d1, true, trigger_site.entry_exec))
            m_tlas_hi = pid;
    }
    if (!m_tlas_lo || !m_tlas_hi) {
        // Fallback: all queries share the exact same constant TLAS (tlas_d0, tlas_d1).
        m_tlas_lo = trigger_site.tlas_d0;
        m_tlas_hi = trigger_site.tlas_d1;
    }

    // 2. Match shared post-loop BVH4 metadata loads from `(m_tlas_lo, m_tlas_hi, m_inst, m_tri)`.
    std::vector<BlockId> dom_M_blocks;
    for (BlockId b : m.rpo)
        if (!m.blocks[b].dead && g.dominates(merge_blk, b))
            dom_M_blocks.push_back(b);
    std::vector<Bvh4MetaReplacement> shared_reps;
    const bool allow_o2w = trigger_site.is_cand_mode;
    const bool allow_pos = trigger_site.is_cand_mode && allow_pos_fetch;
    match_bvh4_metadata_loads(m, users, dom_M_blocks, m_tlas_lo, m_tlas_hi, m_inst, m_tri, shared_reps, nullptr,
                              nullptr, nullptr, allow_o2w, allow_pos);
    if (shared_reps.empty()) {
        if (dbg)
            dbg.printf(
                "[rayquery]   bvh32 group bail_noreps hdr=bb%u M=bb%u m_tri=%%%u m_inst=%%%u m_tlo=%%%u m_thi=%%%u\n",
                trigger_site.hdr, merge_blk, m_tri, m_inst, m_tlas_lo, m_tlas_hi);
        return false;
    }

    // Collect every shared metadata load's exec guard so we can verify root query coverage.
    std::vector<ValueId> shared_gl_execs;
    {
        std::unordered_set<ValueId> seen_gl;
        for (const auto& mr : shared_reps) {
            if (!mr.gload_id || !seen_gl.insert(mr.gload_id).second)
                continue;
            const IrInst& gli = m.insts[mr.gload_id];
            if (gli.extra.empty() || !gli.extra[0])
                return false;
            shared_gl_execs.push_back(gli.extra[0]);
        }
    }
    if (shared_gl_execs.empty())
        return false;

    auto all_shared_loads_under = [&](ValueId exec) -> bool {
        if (!exec)
            return false;
        for (ValueId ge : shared_gl_execs)
            if (!b1_implies(m, ge, exec))
                return false;
        return true;
    };

    // Build RPO index map for fast nearby-site lookup and ordering.
    std::vector<uint32_t> rpo_idx(m.blocks.size(), UINT32_MAX);
    for (uint32_t i = 0; i < m.rpo.size(); ++i)
        rpo_idx[m.rpo[i]] = i;

    // Probe helper: lazily probe unconsumed nested bvh32 sites whose `exit_blk == B` to match `exit_hit_tri == v`.
    std::unordered_map<BlockId, std::vector<AnalyzedSite>> probed_by_exit_blk;
    std::unordered_set<ValueId> probed_bvh_ids;
    std::unordered_set<ValueId> group_min_t, group_argmin, group_counter, group_probe_dead;
    if (proven_rq_min_t_phis)
        group_min_t.insert(proven_rq_min_t_phis->begin(), proven_rq_min_t_phis->end());
    if (proven_rq_argmin_phis)
        group_argmin.insert(proven_rq_argmin_phis->begin(), proven_rq_argmin_phis->end());
    if (proven_rq_counter_phis)
        group_counter.insert(proven_rq_counter_phis->begin(), proven_rq_counter_phis->end());
    auto record_site_accums = [&](const AnalyzedSite& s, std::unordered_set<ValueId>& mt,
                                  std::unordered_set<ValueId>& am, std::unordered_set<ValueId>& cnt,
                                  std::unordered_set<ValueId>* probe_dead) {
        std::unordered_set<ValueId> live_acc_phis;
        if (s.is_cand_mode) {
            for (const auto& acc : s.cand_info.extra_accums) {
                auto add_vals = [&](std::unordered_set<ValueId>& dst) {
                    if (acc.hdr_phi)
                        dst.insert(acc.hdr_phi);
                    if (acc.outer_hdr_phi)
                        dst.insert(acc.outer_hdr_phi);
                    if (acc.loop_exit_val)
                        dst.insert(acc.loop_exit_val);
                };
                if (acc.is_min_t) {
                    add_vals(mt);
                    if (acc.hdr_phi)
                        live_acc_phis.insert(acc.hdr_phi);
                    if (acc.outer_hdr_phi)
                        live_acc_phis.insert(acc.outer_hdr_phi);
                } else if (acc.is_argmin_payload) {
                    add_vals(am);
                    if (acc.hdr_phi)
                        live_acc_phis.insert(acc.hdr_phi);
                    if (acc.outer_hdr_phi)
                        live_acc_phis.insert(acc.outer_hdr_phi);
                } else if (acc.is_monotone_counter) {
                    add_vals(cnt);
                    if (acc.hdr_phi)
                        live_acc_phis.insert(acc.hdr_phi);
                    if (acc.outer_hdr_phi)
                        live_acc_phis.insert(acc.outer_hdr_phi);
                } else if (acc.dead_on_active && probe_dead) {
                    add_vals(*probe_dead);
                }
            }
        }
        if (probe_dead) {
            for (BlockId b : s.loop_body) {
                if (s.is_cand_mode && s.cand_info.non_opaque_region.count(b))
                    continue;
                for (ValueId pid : m.blocks[b].phis)
                    if (!live_acc_phis.count(pid))
                        probe_dead->insert(pid);
                for (ValueId id : m.blocks[b].body)
                    probe_dead->insert(id);
            }
            for (BlockId b : s.exit_trampolines) {
                for (ValueId pid : m.blocks[b].phis)
                    probe_dead->insert(pid);
                for (ValueId id : m.blocks[b].body)
                    probe_dead->insert(id);
            }
            if (s.is_cand_mode) {
                probe_dead->insert(s.cand_info.dead_commit_insts.begin(), s.cand_info.dead_commit_insts.end());
                probe_dead->insert(s.cand_info.cand_meta_dead.begin(), s.cand_info.cand_meta_dead.end());
            }
            auto mark_dead_pre_wl = [&](BlockId pb) {
                if (pb >= m.blocks.size() || m.blocks[pb].dead || s.loop_body.count(pb))
                    return;
                for (ValueId id : m.blocks[pb].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::WriteLane)
                        continue;
                    bool all_dead_u = true;
                    for (ValueId u : users[id]) {
                        if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && !probe_dead->count(u)) {
                            all_dead_u = false;
                            break;
                        }
                    }
                    if (all_dead_u)
                        probe_dead->insert(id);
                }
            };
            mark_dead_pre_wl(s.pre);
            for (BlockId pp : m.blocks[s.pre].preds)
                mark_dead_pre_wl(pp);
        }
    };
    record_site_accums(trigger_site, group_min_t, group_argmin, group_counter, &group_probe_dead);
    probed_by_exit_blk[trigger_site.exit_blk].push_back(trigger_site);
    probed_bvh_ids.insert(trigger_site.bvh_id);
    if (trigger_site.blas_bvh_id)
        probed_bvh_ids.insert(trigger_site.blas_bvh_id);

    auto is_empty_trampoline_blk = [&](BlockId b) -> bool {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            return false;
        const IrBlock& B = m.blocks[b];
        if (!B.phis.empty() || B.succs.size() != 1)
            return false;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                return false;
        return B.term && !(m.insts[B.term].flags & IF_Dead) && m.insts[B.term].op == Op::Branch;
    };

    auto find_member_for_exit_tri = [&](ValueId tri_val) -> const AnalyzedSite* {
        if (!tri_val || tri_val >= def_blk.size() || def_blk[tri_val] == UINT32_MAX)
            return nullptr;
        const BlockId B = def_blk[tri_val];
        auto check_cached = [&]() -> const AnalyzedSite* {
            auto it = probed_by_exit_blk.find(B);
            if (it == probed_by_exit_blk.end())
                return nullptr;
            for (const auto& ps : it->second)
                if (ps.exit_hit_tri == tri_val)
                    return &ps;
            return nullptr;
        };
        if (const AnalyzedSite* hit = check_cached())
            return hit;
        // Collect all blocks that can exit into B directly or through <= 8 empty trampoline blocks.
        std::unordered_set<BlockId> exit_sources;
        {
            std::vector<std::pair<BlockId, int>> bw;
            for (BlockId p : m.blocks[B].preds)
                if (p < m.blocks.size() && !m.blocks[p].dead)
                    bw.push_back({p, 0});
            for (size_t head = 0; head < bw.size(); ++head) {
                const auto [cur, hops] = bw[head];
                if (!exit_sources.insert(cur).second)
                    continue;
                if (hops < 8 && is_empty_trampoline_blk(cur)) {
                    for (BlockId pp : m.blocks[cur].preds)
                        if (pp < m.blocks.size() && !m.blocks[pp].dead)
                            bw.push_back({pp, hops + 1});
                }
            }
        }
        const uint32_t b_rpo = rpo_idx[B];
        std::vector<std::pair<BlockId, std::unordered_set<BlockId>>> containing;
        for (const auto& [sblk, sid] : sites) {
            if (consumed_sites.count(sid) || probed_bvh_ids.count(sid) || m.blocks[sblk].dead ||
                (m.insts[sid].flags & IF_Dead) || m.insts[sid].sub != 0)
                continue;
            const uint32_t s_rpo = rpo_idx[sblk];
            if (s_rpo >= b_rpo || (b_rpo - s_rpo) > 1024u)
                continue;
            // Fast pre-filter: a site can only exit at B if one of its containing loops intersects `exit_sources`
            // without containing B itself.
            find_containing_loops(m, g, sblk, containing);
            bool can_exit_to_B = false;
            for (const auto& [lh, lbody] : containing) {
                (void)lh;
                if (lbody.count(B))
                    continue;
                for (BlockId es : exit_sources) {
                    if (lbody.count(es)) {
                        can_exit_to_B = true;
                        break;
                    }
                }
                if (can_exit_to_B)
                    break;
            }
            if (!can_exit_to_B)
                continue;
            AnalyzedSite ps;
            const CoreAnalysisResult pr =
                analyze_nested_bvh32_site(m, g, sblk, sid, def_blk, users, ps, TraceLog{}, allow_pos_fetch,
                                          group_probe_dead.empty() ? nullptr : &group_probe_dead, true, false,
                                          &group_min_t, &group_argmin, &group_counter);
            probed_bvh_ids.insert(sid);
            if (ps.bvh_id)
                probed_bvh_ids.insert(ps.bvh_id);
            if (ps.blas_bvh_id)
                probed_bvh_ids.insert(ps.blas_bvh_id);
            if (pr.ok() && ps.exit_blk != UINT32_MAX && ps.exit_hit_tri) {
                record_site_accums(ps, group_min_t, group_argmin, group_counter, &group_probe_dead);
                probed_by_exit_blk[ps.exit_blk].push_back(std::move(ps));
                if (const AnalyzedSite* hit = check_cached())
                    return hit;
            }
        }
        return check_cached();
    };

    auto peel_inactive_fb = [&](ValueId v, ValueId exec) -> ValueId {
        v = strip_cast(m, v);
        if (v && v < m.insts.size() && m.insts[v].op == Op::LaneSelect && m.insts[v].args[2] &&
            (m.insts[v].args[0] == exec || b1_implies(m, exec, m.insts[v].args[0])))
            return strip_cast(m, m.insts[v].args[2]);
        return v;
    };

    auto peel_tlas_inactive = [&](ValueId v, ValueId q_exec) -> ValueId {
        v = strip_cast(m, v);
        if (!v || v >= m.insts.size())
            return 0;
        if (m.insts[v].op == Op::LaneSelect && m.insts[v].args[2] &&
            (m.insts[v].args[0] == q_exec ||
             (b1_implies(m, q_exec, m.insts[v].args[0]) && b1_implies(m, m.insts[v].args[0], q_exec)))) {
            ValueId fb = strip_cast(m, m.insts[v].args[2]);
            if (fb && fb < m.insts.size() && m.insts[fb].op == Op::Phi && !m.insts[fb].extra.empty()) {
                ValueId common = 0;
                bool ok = true;
                for (size_t k = 0; k + 1 < m.insts[fb].extra.size(); k += 2) {
                    ValueId arm = strip_cast(m, m.insts[fb].extra[k]);
                    if (arm && arm < m.insts.size() && m.insts[arm].op == Op::LaneSelect && m.insts[arm].args[2] &&
                        (m.insts[arm].args[0] == q_exec || b1_implies(m, m.insts[arm].args[0], q_exec)))
                        arm = strip_cast(m, m.insts[arm].args[2]);
                    if (!common)
                        common = arm;
                    else if (common != arm) {
                        ok = false;
                        break;
                    }
                }
                if (ok && common)
                    return common;
            }
            return fb;
        }
        return v;
    };

    // 3. Walk backward in lockstep from `(m_tri, m_inst, m_tlas_lo, m_tlas_hi)` to build the verified SSA DAG of
    //    all reaching nested bvh32 producer queries and intermediate Phi merges.
    std::vector<AnalyzedSite> found_members;
    std::unordered_map<ValueId, size_t> tri_to_member_idx;
    std::vector<NestedBvh32GroupPlan::DagNode> dag_nodes;
    std::unordered_set<ValueId> visited_tri;
    std::unordered_set<ValueId> in_progress_tri;
    bool dag_ok = true;

    auto walk_dag = [&](auto&& self, ValueId v_tri, ValueId v_inst, ValueId v_tlo, ValueId v_thi, int depth) -> void {
        if (!dag_ok || depth > 16) {
            dag_ok = false;
            return;
        }
        v_tri = strip_cast(m, v_tri);
        v_inst = strip_cast(m, v_inst);
        uint32_t c0 = 1;
        if (!v_tri || (get_const_u32(m, v_tri, c0) && c0 == 0u))
            return; // pure miss / skip-edge leaf
        if (in_progress_tri.count(v_tri)) {
            dag_ok = false;
            return;
        }
        if (visited_tri.count(v_tri))
            return;
        in_progress_tri.insert(v_tri);

        if (const AnalyzedSite* ps = find_member_for_exit_tri(v_tri)) {
            if (found_members.size() >= 8 || ps->exit_hit_inst != v_inst || !ps->tlas_shr8_lo || !ps->tlas_shr8_hi) {
                if (dbg)
                    dbg.printf(
                        "[rayquery]   bvh32 dag fail member_match tri=%%%u inst=%%%u(ps=%%%u) tlo=%%%u thi=%%%u\n",
                        v_tri, v_inst, ps->exit_hit_inst, ps->tlas_shr8_lo, ps->tlas_shr8_hi);
                dag_ok = false;
                return;
            }
            if (!same_tlas_word(v_tlo, ps->tlas_shr8_lo, ps->tlas_d0, ps->tlas_d1, false, ps->entry_exec) ||
                !same_tlas_word(v_thi, ps->tlas_shr8_hi, ps->tlas_d0, ps->tlas_d1, true, ps->entry_exec)) {
                if (dbg)
                    dbg.printf("[rayquery]   bvh32 dag fail tlas hdr=bb%u v_tlo=%%%u(exp=%%%u) v_thi=%%%u(exp=%%%u) "
                               "exec=%%%u\n",
                               ps->hdr, v_tlo, ps->tlas_shr8_lo, v_thi, ps->tlas_shr8_hi, ps->entry_exec);
                dag_ok = false;
                return;
            }
            // Check whether this query's `entry_exec` already covers every shared metadata load (root query) or
            // whether inactive `!entry_exec` lanes carry an upstream hit that must also be verified.
            ValueId fb_tri = 0, fb_inst = 0;
            const bool is_root = all_shared_loads_under(ps->entry_exec);
            if (!is_root) {
                fb_tri = peel_inactive_fb(ps->pre_hit_tri, ps->entry_exec);
                fb_inst = peel_inactive_fb(ps->pre_hit_inst, ps->entry_exec);
                const ValueId fb_tlo = peel_tlas_inactive(v_tlo, ps->entry_exec);
                const ValueId fb_thi = peel_tlas_inactive(v_thi, ps->entry_exec);
                if (!fb_tri) {
                    if (dbg)
                        dbg.printf("[rayquery]   bvh32 dag fail no_fb hdr=bb%u pre_tri=%%%u\n", ps->hdr,
                                   ps->pre_hit_tri);
                    dag_ok = false;
                    return;
                }
                uint32_t fc0 = 1;
                if (get_const_u32(m, fb_tri, fc0) && fc0 == 0u) {
                    fb_tri = 0;
                } else {
                    self(self, fb_tri, fb_inst, fb_tlo, fb_thi, depth + 1);
                    if (!dag_ok)
                        return;
                }
            }
            // Verify any non-loop skip predecessor edges arriving directly at `ps->exit_blk` (e.g. null-TLAS skip).
            std::vector<std::pair<ValueId, BlockId>> skip_arms;
            const IrInst& exit_tri_ins = m.insts[ps->exit_hit_tri];
            for (size_t k = 0; k + 1 < exit_tri_ins.extra.size(); k += 2) {
                const BlockId pred_b = BlockId(exit_tri_ins.extra[k + 1]);
                if (ps->exit_arm_preds.count(pred_b))
                    continue;
                const ValueId sv = strip_cast(m, exit_tri_ins.extra[k]);
                uint32_t sc0 = 1;
                if (get_const_u32(m, sv, sc0) && sc0 == 0u) {
                    skip_arms.push_back({0, pred_b});
                    continue;
                }
                if (sv == fb_tri) {
                    skip_arms.push_back({fb_tri, pred_b});
                    continue;
                }
                if (sv && sv < m.insts.size() && m.insts[sv].op == Op::LaneSelect &&
                    (m.insts[sv].args[0] == ps->entry_exec || b1_implies(m, ps->entry_exec, m.insts[sv].args[0])) &&
                    get_const_u32(m, peel_lane_select_new(m, m.insts[sv].args[1], ps->entry_exec), sc0) && sc0 == 0u) {
                    const ValueId sfb = strip_cast(m, m.insts[sv].args[2]);
                    if (is_root || sfb == fb_tri) {
                        skip_arms.push_back({is_root ? 0 : fb_tri, pred_b});
                        continue;
                    }
                }
                if (dbg)
                    dbg.printf("[rayquery]   bvh32 group dag skip_arm fail @bb%u sv=%%%u fb=%%%u\n", pred_b, sv,
                               fb_tri);
                dag_ok = false;
                return;
            }
            const size_t midx = found_members.size();
            found_members.push_back(*ps);
            tri_to_member_idx[v_tri] = midx;
            NestedBvh32GroupPlan::DagNode node;
            node.is_member = true;
            node.member_idx = midx;
            node.tri_val = v_tri;
            node.blk = ps->exit_blk;
            node.member_pre_tri = fb_tri;
            node.skip_arms = std::move(skip_arms);
            dag_nodes.push_back(std::move(node));
            in_progress_tri.erase(v_tri);
            visited_tri.insert(v_tri);
            return;
        }

        const IrInst& ti = m.insts[v_tri];
        if (ti.op == Op::Phi && !ti.extra.empty()) {
            const BlockId B = ti.block;
            std::vector<std::pair<ValueId, BlockId>> arms;
            for (size_t k = 0; k + 1 < ti.extra.size(); k += 2) {
                const ValueId inc_tri = strip_cast(m, ti.extra[k]);
                const BlockId pred_b = BlockId(ti.extra[k + 1]);
                if (pred_b >= m.blocks.size() || m.blocks[pred_b].dead)
                    continue;
                ValueId inc_inst = v_inst;
                if (v_inst && v_inst < m.insts.size() && m.insts[v_inst].op == Op::Phi && m.insts[v_inst].block == B)
                    inc_inst = phi_incoming(m.insts[v_inst], pred_b);
                ValueId inc_tlo = v_tlo;
                if (v_tlo && v_tlo < m.insts.size() && m.insts[v_tlo].op == Op::Phi && m.insts[v_tlo].block == B)
                    inc_tlo = phi_incoming(m.insts[v_tlo], pred_b);
                ValueId inc_thi = v_thi;
                if (v_thi && v_thi < m.insts.size() && m.insts[v_thi].op == Op::Phi && m.insts[v_thi].block == B)
                    inc_thi = phi_incoming(m.insts[v_thi], pred_b);
                self(self, inc_tri, inc_inst, inc_tlo, inc_thi, depth + 1);
                if (!dag_ok)
                    return;
                uint32_t ic0 = 1;
                arms.push_back({(get_const_u32(m, inc_tri, ic0) && ic0 == 0u) ? 0 : inc_tri, pred_b});
            }
            NestedBvh32GroupPlan::DagNode node;
            node.is_member = false;
            node.tri_val = v_tri;
            node.blk = B;
            node.phi_arms = std::move(arms);
            dag_nodes.push_back(std::move(node));
            in_progress_tri.erase(v_tri);
            visited_tri.insert(v_tri);
            return;
        }

        if (dbg)
            dbg.printf("[rayquery]   bvh32 dag fail unrec tri=%%%u(%s@bb%u) inst=%%%u\n", v_tri, op_name(ti.op),
                       ti.block, v_inst);
        dag_ok = false;
    };

    walk_dag(walk_dag, m_tri, m_inst, m_tlas_lo, m_tlas_hi, 0);
    if (!dag_ok || found_members.size() < 2) {
        if (dbg)
            dbg.printf("[rayquery]   bvh32 group bail_dag hdr=bb%u M=bb%u ok=%d members=%zu\n", trigger_site.hdr,
                       merge_blk, int(dag_ok), found_members.size());
        return false;
    }

    // Order members in RPO order and remap `DagNode::member_idx`.
    std::vector<size_t> order(found_members.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return rpo_idx[found_members[a].hdr] < rpo_idx[found_members[b].hdr]; });
    std::vector<size_t> old_to_new(found_members.size(), 0);
    std::vector<AnalyzedSite> sorted_members;
    sorted_members.reserve(found_members.size());
    for (size_t ni = 0; ni < order.size(); ++ni) {
        old_to_new[order[ni]] = ni;
        sorted_members.push_back(std::move(found_members[order[ni]]));
    }
    for (auto& dn : dag_nodes)
        if (dn.is_member)
            dn.member_idx = old_to_new[dn.member_idx];

    // Verify all member loops are pairwise disjoint and unconsumed.
    std::unordered_set<BlockId> all_loops;
    for (const auto& mem : sorted_members) {
        if (consumed_sites.count(mem.bvh_id) || (mem.blas_bvh_id && consumed_sites.count(mem.blas_bvh_id)))
            return false;
        for (BlockId b : mem.loop_body)
            if (!all_loops.insert(b).second)
                return false;
        for (BlockId b : mem.exit_trampolines)
            all_loops.insert(b);
    }

    // 4. Compute `shared_dead` and `shared_ls_bypass` with `all_loops` skipped.
    std::vector<std::pair<ValueId, ValueId>> shared_ls_bypass;
    const std::unordered_set<ValueId> shared_dead =
        compute_meta_dead_set(m, users, shared_reps, all_loops, def_blk, shared_ls_bypass);
    if (dbg) {
        std::string line;
        appendf(line, "[rayquery]   bvh32 group merge bb%u (%zu members:", merge_blk, sorted_members.size());
        for (const auto& mem : sorted_members)
            appendf(line, " bb%u", mem.hdr);
        appendf(line, "): %zu shared meta (%zu dead, %zu bypass)\n", shared_reps.size(), shared_dead.size(),
                shared_ls_bypass.size());
        dbg.write(line);
    }

    // 5. Re-analyze and fully verify EVERY member site in reverse RPO order (downstream first) with `shared_dead` plus
    //    downstream members' killed loop ops and verified downstream `extra_accums` Phis (so upstream near rays can
    //    inductively rely on verified downstream far-ray min_t / argmin / counter accumulators).
    std::vector<AnalyzedSite> verified_members(sorted_members.size());
    std::unordered_set<ValueId> verified_min_t, verified_argmin, verified_counter;
    if (proven_rq_min_t_phis)
        verified_min_t.insert(proven_rq_min_t_phis->begin(), proven_rq_min_t_phis->end());
    if (proven_rq_argmin_phis)
        verified_argmin.insert(proven_rq_argmin_phis->begin(), proven_rq_argmin_phis->end());
    if (proven_rq_counter_phis)
        verified_counter.insert(proven_rq_counter_phis->begin(), proven_rq_counter_phis->end());
    for (int idx = int(sorted_members.size()) - 1; idx >= 0; --idx) {
        const size_t i = size_t(idx);
        std::unordered_set<ValueId> eff_extra = shared_dead;
        for (size_t j = i + 1; j < sorted_members.size(); ++j) {
            const auto& dm = verified_members[j];
            std::unordered_set<ValueId> dm_acc_phis;
            if (dm.is_cand_mode) {
                for (const auto& acc : dm.cand_info.extra_accums) {
                    if (acc.dead_on_active) {
                        if (acc.loop_exit_val)
                            eff_extra.insert(acc.loop_exit_val);
                        continue;
                    }
                    if (acc.hdr_phi)
                        dm_acc_phis.insert(acc.hdr_phi);
                    if (acc.outer_hdr_phi)
                        dm_acc_phis.insert(acc.outer_hdr_phi);
                }
            }
            for (BlockId b : dm.loop_body) {
                if (dm.is_cand_mode && dm.cand_info.non_opaque_region.count(b))
                    continue;
                for (ValueId pid : m.blocks[b].phis)
                    if (!dm_acc_phis.count(pid))
                        eff_extra.insert(pid);
                for (ValueId id : m.blocks[b].body)
                    eff_extra.insert(id);
            }
            for (BlockId b : dm.exit_trampolines) {
                for (ValueId pid : m.blocks[b].phis)
                    eff_extra.insert(pid);
                for (ValueId id : m.blocks[b].body)
                    eff_extra.insert(id);
            }
            if (dm.is_cand_mode) {
                eff_extra.insert(dm.cand_info.dead_commit_insts.begin(), dm.cand_info.dead_commit_insts.end());
                eff_extra.insert(dm.cand_info.cand_meta_dead.begin(), dm.cand_info.cand_meta_dead.end());
            }
            // Mark WriteLane setup ops in `dm.pre` (and its dominating preheader chain up to 2 preds) whose ONLY live
            // users are inside `eff_extra` (dead downstream loop register setup).
            auto mark_dead_pre_wl = [&](BlockId pb) {
                if (pb >= m.blocks.size() || m.blocks[pb].dead || all_loops.count(pb))
                    return;
                for (ValueId id : m.blocks[pb].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::WriteLane)
                        continue;
                    bool all_dead_u = true;
                    for (ValueId u : users[id]) {
                        if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && !eff_extra.count(u)) {
                            all_dead_u = false;
                            break;
                        }
                    }
                    if (all_dead_u)
                        eff_extra.insert(id);
                }
            };
            mark_dead_pre_wl(dm.pre);
            for (BlockId pp : m.blocks[dm.pre].preds)
                mark_dead_pre_wl(pp);
        }

        const CoreAnalysisResult vr = analyze_nested_bvh32_site(
            m, g, sorted_members[i].bvh_blk, sorted_members[i].bvh_id, def_blk, users, verified_members[i], dbg,
            allow_pos_fetch, &eff_extra, false, false, &verified_min_t, &verified_argmin, &verified_counter);
        if (!vr.ok()) {
            if (dbg) {
                dbg.printf("[rayquery]   bvh32 group member[%zu] hdr=bb%u REJECT: %s\n", i, sorted_members[i].hdr,
                           vr.detail.empty() ? rayquery_reject_name(vr.reason) : vr.detail.c_str());
            }
            return false;
        }
        verified_members[i].need_full_rq = true;
        record_site_accums(verified_members[i], verified_min_t, verified_argmin, verified_counter, nullptr);
    }

    out_plan.members = std::move(verified_members);
    out_plan.merge_blk = merge_blk;
    out_plan.m_tri = m_tri;
    out_plan.dag_nodes = std::move(dag_nodes);
    out_plan.shared_reps = std::move(shared_reps);
    out_plan.shared_ls_bypass = std::move(shared_ls_bypass);
    out_plan.shared_dead = std::move(shared_dead);
    out_plan.all_loops = std::move(all_loops);
    return true;
}

} // namespace xlat::ir::rq_detail
