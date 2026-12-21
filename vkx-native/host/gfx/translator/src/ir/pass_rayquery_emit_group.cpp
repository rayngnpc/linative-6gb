// Paired/grouped site CFG rewrites, slot coalescing, and post-emit cleanup for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

void emit_paired_site_plan(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk, const PairedSitePlan& plan,
                           uint32_t& next_rq_slot, std::unordered_set<BlockId>& dead_preheader_lds_check,
                           EmittedSite& out_emA, EmittedSite& out_emB, bool per_lane_rq,
                           std::vector<std::vector<ValueId>>* users) {
    out_emB = emit_analyzed_site(m, g, def_blk, plan.siteB, next_rq_slot, dead_preheader_lds_check, per_lane_rq, users);
    out_emA =
        emit_analyzed_site(m, g, def_blk, plan.siteA, next_rq_slot, dead_preheader_lds_check, per_lane_rq, nullptr);

    // Ensure both done_tuples cover any O2W / PositionFetch channels required by `plan.shared_reps`.
    {
        bool need_o2w = false, need_pos = false;
        for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
            if (mr.rq_chan == kMetaConstZero)
                continue;
            if (mr.rq_chan >= 10u && mr.rq_chan <= 21u)
                need_o2w = true;
            else if (mr.rq_chan >= 22u && mr.rq_chan <= 30u)
                need_pos = true;
        }
        auto upgrade_done = [&](ValueId tup_id) {
            if (!tup_id || tup_id >= m.insts.size())
                return;
            IrInst& ti = m.insts[tup_id];
            if (ti.op == Op::RayQueryInfo) {
                if (need_pos) {
                    if (ti.nresults < 31)
                        ti.nresults = 31;
                    ti.imm |= 4u;
                } else if (need_o2w) {
                    if (ti.nresults < 22)
                        ti.nresults = 22;
                }
                if (need_o2w)
                    ti.imm |= 2u;
            } else if (ti.op == Op::RayQuery && !plan.shared_reps.empty()) {
                if (ti.nresults < 10)
                    ti.nresults = 10;
            }
        };
        upgrade_done(out_emA.done_tuple);
        upgrade_done(out_emB.done_tuple);
    }

    const BlockId merge_blk = plan.merge_blk;
    const BlockId a_arm_pred_after = plan.a_exits_direct_to_M ? out_emA.done_blk : plan.a_arm_pred;
    const BlockId b_arm_pred_after = plan.b_exits_direct_to_M ? out_emB.done_blk : plan.b_arm_pred;
    (void)a_arm_pred_after;

    std::unordered_map<uint32_t, ValueId> m_meta_phi;
    for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
        if (mr.rq_chan == kMetaConstZero || m_meta_phi.count(mr.rq_chan))
            continue;
        IrInst exA;
        exA.op = Op::Extract;
        exA.ty = Ty::U32;
        exA.sub = mr.rq_chan;
        exA.scope = Scope::Thread;
        exA.args[0] = out_emA.done_tuple;
        const ValueId valA = m.add(out_emA.done_blk, std::move(exA));

        IrInst exB;
        exB.op = Op::Extract;
        exB.ty = Ty::U32;
        exB.sub = mr.rq_chan;
        exB.scope = Scope::Thread;
        exB.args[0] = out_emB.done_tuple;
        const ValueId rawB = m.add(out_emB.done_blk, std::move(exB));

        ValueId valB = rawB;
        if (!plan.is_disjoint_branch) {
            IrInst lsB;
            lsB.op = Op::LaneSelect;
            lsB.ty = Ty::U32;
            lsB.scope = Scope::Thread;
            lsB.args[0] = plan.siteB.entry_exec;
            lsB.args[1] = rawB;
            lsB.args[2] = valA;
            valB = m.add(out_emB.done_blk, std::move(lsB));
        }

        IrInst mp;
        mp.op = Op::Phi;
        mp.ty = Ty::U32;
        mp.scope = Scope::Thread;
        for (BlockId p : m.blocks[merge_blk].preds) {
            if (p >= m.blocks.size() || m.blocks[p].dead)
                continue;
            mp.extra.push_back(p == b_arm_pred_after ? valB : valA);
            mp.extra.push_back(p);
        }
        m_meta_phi[mr.rq_chan] = m.add(merge_blk, std::move(mp));
    }

    std::vector<std::pair<ValueId, ValueId>> paired_reps;
    paired_reps.reserve(plan.shared_reps.size() + plan.shared_ls_bypass.size());
    std::unordered_map<ValueId, ValueId> shared_rep_map;
    shared_rep_map.reserve(plan.shared_reps.size());
    for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
        ValueId rep =
            (mr.rq_chan == kMetaConstZero) ? make_const32(m, m.insts[mr.old_val].ty, 0u) : m_meta_phi[mr.rq_chan];
        if (mr.rq_chan != kMetaConstZero && m.insts[mr.old_val].ty != Ty::U32) {
            IrInst bc;
            bc.op = Op::Bitcast;
            bc.ty = m.insts[mr.old_val].ty;
            bc.scope = Scope::Thread;
            bc.args[0] = rep;
            rep = m.add(merge_blk, std::move(bc));
        }
        shared_rep_map[mr.old_val] = rep;
        paired_reps.push_back({mr.old_val, rep});
    }

    std::unordered_map<ValueId, ValueId> sh_bmap;
    sh_bmap.reserve(plan.shared_ls_bypass.size());
    for (auto [k, v] : plan.shared_ls_bypass) {
        // Use the live args[2] of `k` rather than pre-emit `v`, because emit_analyzed_site + refresh_ir_cfg on
        // siteA/siteB may have collapsed a trivial Phi in merge_blk and updated `m.insts[k].args[2]` in place.
        ValueId cur_fb =
            (k < m.insts.size() && m.insts[k].op == Op::LaneSelect && m.insts[k].args[2]) ? m.insts[k].args[2] : v;
        if (auto sit = shared_rep_map.find(cur_fb); sit != shared_rep_map.end())
            cur_fb = sit->second;
        sh_bmap[k] = cur_fb;
    }
    for (auto [ls_id, fb] : plan.shared_ls_bypass) {
        ValueId rep = sh_bmap[ls_id];
        for (int step = 0; step < 64; ++step) {
            auto it = sh_bmap.find(rep);
            if (it == sh_bmap.end() || it->second == rep)
                break;
            rep = it->second;
        }
        if (auto sit = shared_rep_map.find(rep); sit != shared_rep_map.end())
            rep = sit->second;
        if (!rep || rep >= m.insts.size() || (m.insts[rep].flags & IF_Dead) || plan.shared_dead.count(rep) ||
            (rep < def_blk.size() && def_blk[rep] != UINT32_MAX && plan.both_loops.count(def_blk[rep])))
            rep = make_const32(m, m.insts[ls_id].ty, 0u);
        paired_reps.push_back({ls_id, rep});
    }
    replace_uses_batch(m, paired_reps, &plan.both_loops);
    for (ValueId d : plan.shared_dead)
        m.insts[d].flags |= IF_Dead;

    refresh_ir_cfg(m, g);
    invalidate_rayquery_pred_cache();
    local_dce(m);
}

void emit_nested_bvh32_group(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk_in,
                             const NestedBvh32GroupPlan& plan, uint32_t& next_rq_slot,
                             std::unordered_set<BlockId>& dead_preheader_lds_check,
                             std::vector<EmittedSite>& out_emitted, bool per_lane_rq,
                             std::vector<std::vector<ValueId>>* users) {
    const size_t n = plan.members.size();
    out_emitted.assign(n, EmittedSite{});

    // Emit members in reverse RPO order (latest -> earliest) so upstream hit-flag replacements automatically
    // update downstream members' fallback operands while keeping all earlier preheader/merge values intact.
    std::vector<BlockId> cur_def_blk = def_blk_in;
    auto update_def_blk_inc = [&](size_t from_sz) {
        if (cur_def_blk.size() < m.insts.size())
            cur_def_blk.resize(m.insts.size(), UINT32_MAX);
        for (size_t id = from_sz; id < m.insts.size(); ++id) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.block < m.blocks.size() && !m.blocks[ins.block].dead)
                cur_def_blk[id] = ins.block;
        }
    };
    for (size_t ri = n; ri > 0; --ri) {
        const size_t i = ri - 1;
        const size_t prev_sz = m.insts.size();
        out_emitted[i] = emit_analyzed_site(m, g, cur_def_blk, plan.members[i], next_rq_slot, dead_preheader_lds_check,
                                            per_lane_rq, (ri == n) ? users : nullptr);
        update_def_blk_inc(prev_sz);
    }

    // Upgrade every member's `done_tuple` to cover any O2W / PositionFetch / metadata channels demanded by
    // `shared_reps`.
    {
        bool need_o2w = false, need_pos = false;
        for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
            if (mr.rq_chan == kMetaConstZero)
                continue;
            if (mr.rq_chan >= 10u && mr.rq_chan <= 21u)
                need_o2w = true;
            else if (mr.rq_chan >= 22u && mr.rq_chan <= 30u)
                need_pos = true;
        }
        for (size_t i = 0; i < n; ++i) {
            const ValueId tup_id = out_emitted[i].done_tuple;
            if (!tup_id || tup_id >= m.insts.size())
                continue;
            IrInst& ti = m.insts[tup_id];
            if (ti.op == Op::RayQueryInfo) {
                if (need_pos) {
                    if (ti.nresults < 31)
                        ti.nresults = 31;
                    ti.imm |= 4u;
                } else if (need_o2w) {
                    if (ti.nresults < 22)
                        ti.nresults = 22;
                }
                if (need_o2w)
                    ti.imm |= 2u;
            } else if (ti.op == Op::RayQuery && !plan.shared_reps.empty()) {
                if (ti.nresults < 10)
                    ti.nresults = 10;
            }
        }
    }

    // Thread each demanded scalar metadata channel through the exact topological SSA DAG of `m_tri`.
    // Every member extracts its scalar channel immediately inside `out_emitted[i].done_blk` so rayQueryEXT
    // lifetimes never overlap across members.
    std::unordered_map<uint32_t, ValueId> m_meta_val;
    for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
        if (mr.rq_chan == kMetaConstZero || m_meta_val.count(mr.rq_chan))
            continue;
        std::unordered_map<ValueId, ValueId> ch_val;
        auto get_ch = [&](ValueId tri_v) -> ValueId {
            if (!tri_v)
                return make_const32(m, Ty::U32, 0u);
            auto it = ch_val.find(tri_v);
            return it != ch_val.end() ? it->second : make_const32(m, Ty::U32, 0u);
        };

        for (const auto& dn : plan.dag_nodes) {
            if (dn.is_member) {
                const size_t i = dn.member_idx;
                const BlockId done_blk = out_emitted[i].done_blk;
                IrInst ex;
                ex.op = Op::Extract;
                ex.ty = Ty::U32;
                ex.sub = mr.rq_chan;
                ex.scope = Scope::Thread;
                ex.args[0] = out_emitted[i].done_tuple;
                const ValueId raw_v = m.add(done_blk, std::move(ex));

                ValueId done_v = raw_v;
                if (dn.member_pre_tri) {
                    IrInst ls;
                    ls.op = Op::LaneSelect;
                    ls.ty = Ty::U32;
                    ls.scope = Scope::Thread;
                    ls.args[0] = plan.members[i].entry_exec;
                    ls.args[1] = raw_v;
                    ls.args[2] = get_ch(dn.member_pre_tri);
                    done_v = m.add(done_blk, std::move(ls));
                }

                // If `exit_blk` has >1 live predecessors (e.g. a null-TLAS skip edge alongside `done_blk`),
                // insert a matching scalar Phi in `exit_blk`; otherwise `done_blk` strictly dominates `exit_blk`.
                std::vector<BlockId> live_preds;
                for (BlockId p : m.blocks[dn.blk].preds)
                    if (p < m.blocks.size() && !m.blocks[p].dead)
                        live_preds.push_back(p);
                if (live_preds.size() <= 1) {
                    ch_val[dn.tri_val] = done_v;
                } else {
                    IrInst ep;
                    ep.op = Op::Phi;
                    ep.ty = Ty::U32;
                    ep.scope = Scope::Thread;
                    for (BlockId p : live_preds) {
                        ValueId arm_v = done_v;
                        if (p != done_blk) {
                            arm_v = make_const32(m, Ty::U32, 0u);
                            for (auto [sv, sp] : dn.skip_arms) {
                                if (sp == p) {
                                    arm_v = get_ch(sv);
                                    break;
                                }
                            }
                        }
                        ep.extra.push_back(arm_v);
                        ep.extra.push_back(p);
                    }
                    ch_val[dn.tri_val] = m.add(dn.blk, std::move(ep));
                }
            } else {
                IrInst mp;
                mp.op = Op::Phi;
                mp.ty = Ty::U32;
                mp.scope = Scope::Thread;
                for (BlockId p : m.blocks[dn.blk].preds) {
                    if (p >= m.blocks.size() || m.blocks[p].dead)
                        continue;
                    ValueId arm_v = make_const32(m, Ty::U32, 0u);
                    bool matched = false;
                    for (auto [inc_tri, pred_b] : dn.phi_arms) {
                        if (pred_b == p) {
                            arm_v = get_ch(inc_tri);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        // Edge may have been rewritten from a member's `exit_arm_preds` to `done_blk`.
                        for (size_t i = 0; i < n; ++i) {
                            if (dn.blk == plan.members[i].exit_blk && p == out_emitted[i].done_blk) {
                                arm_v = get_ch(plan.members[i].exit_hit_tri);
                                break;
                            }
                        }
                    }
                    mp.extra.push_back(arm_v);
                    mp.extra.push_back(p);
                }
                ch_val[dn.tri_val] = m.add(dn.blk, std::move(mp));
            }
        }
        m_meta_val[mr.rq_chan] = get_ch(plan.m_tri);
    }

    const BlockId merge_blk = plan.merge_blk;
    std::vector<std::pair<ValueId, ValueId>> group_reps;
    group_reps.reserve(plan.shared_reps.size() + plan.shared_ls_bypass.size());
    std::unordered_map<ValueId, ValueId> shared_rep_map;
    shared_rep_map.reserve(plan.shared_reps.size());
    for (const Bvh4MetaReplacement& mr : plan.shared_reps) {
        ValueId rep =
            (mr.rq_chan == kMetaConstZero) ? make_const32(m, m.insts[mr.old_val].ty, 0u) : m_meta_val[mr.rq_chan];
        if (mr.rq_chan != kMetaConstZero && m.insts[mr.old_val].ty != Ty::U32) {
            IrInst bc;
            bc.op = Op::Bitcast;
            bc.ty = m.insts[mr.old_val].ty;
            bc.scope = Scope::Thread;
            bc.args[0] = rep;
            rep = m.add(merge_blk, std::move(bc));
        }
        shared_rep_map[mr.old_val] = rep;
        group_reps.push_back({mr.old_val, rep});
    }

    std::unordered_map<ValueId, ValueId> sh_bmap;
    sh_bmap.reserve(plan.shared_ls_bypass.size());
    for (auto [k, v] : plan.shared_ls_bypass) {
        ValueId cur_fb =
            (k < m.insts.size() && m.insts[k].op == Op::LaneSelect && m.insts[k].args[2]) ? m.insts[k].args[2] : v;
        if (auto sit = shared_rep_map.find(cur_fb); sit != shared_rep_map.end())
            cur_fb = sit->second;
        sh_bmap[k] = cur_fb;
    }
    update_def_blk_inc(cur_def_blk.size());
    for (auto [ls_id, fb] : plan.shared_ls_bypass) {
        ValueId rep = sh_bmap[ls_id];
        for (int step = 0; step < 64; ++step) {
            auto it = sh_bmap.find(rep);
            if (it == sh_bmap.end() || it->second == rep)
                break;
            rep = it->second;
        }
        if (auto sit = shared_rep_map.find(rep); sit != shared_rep_map.end())
            rep = sit->second;
        if (!rep || rep >= m.insts.size() || (m.insts[rep].flags & IF_Dead) || plan.shared_dead.count(rep) ||
            (rep < cur_def_blk.size() && cur_def_blk[rep] != UINT32_MAX && plan.all_loops.count(cur_def_blk[rep])))
            rep = make_const32(m, m.insts[ls_id].ty, 0u);
        group_reps.push_back({ls_id, rep});
    }
    replace_uses_batch(m, group_reps, &plan.all_loops);
    for (ValueId d : plan.shared_dead)
        m.insts[d].flags |= IF_Dead;

    refresh_ir_cfg(m, g);
    invalidate_rayquery_pred_cache();
    local_dce(m);
}

void cleanup_dead_preheader_lds(IrModule& m, const std::unordered_set<BlockId>& dead_preheader_lds_check) {
    bool any_lds_reader = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::LdsRead || ins.op == Op::LdsAtomic) {
                any_lds_reader = true;
                break;
            }
        }
        if (any_lds_reader)
            break;
    }
    if (any_lds_reader)
        return;

    for (BlockId pre : dead_preheader_lds_check) {
        if (pre >= m.blocks.size() || m.blocks[pre].dead)
            continue;
        for (ValueId id : m.blocks[pre].body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::LdsWrite)
                continue;
            uint32_t wval = 0;
            if (get_const_u32(m, peel_lane_select_new(m, ins.args[1]), wval) && wval == 0xffffffffu)
                ins.flags |= IF_Dead;
        }
    }
    local_dce(m);

    bool any_lds = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) &&
                (ins.op == Op::LdsRead || ins.op == Op::LdsWrite || ins.op == Op::LdsAtomic)) {
                any_lds = true;
                break;
            }
        }
        if (any_lds)
            break;
    }
    if (!any_lds) {
        m.lds_bytes = 0;
        m.uses_lds = false;
    }
}

void cleanup_dead_uses_getpc(IrModule& m, Cfg& g, const PassOptions& opts, TraceLog dbg) {
    if (!m.uses_getpc)
        return;
    local_dce(m);
    auto has_live_getpc = [&]() -> bool {
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::GetPc64 && ins.sub == 0)
                    return true;
            }
        }
        return false;
    };
    if (!has_live_getpc()) {
        m.uses_getpc = false;
        if (dbg)
            dbg.printf("[rayquery] cleared dead uses_getpc\n");
        return;
    }
    // Replacing BVH metadata loads with constants (e.g. kMetaConstZero for leaf-compression flags) can leave
    // guarded comparisons `LAnd(guard, ICmp(a, b))` (where `a`/`b` simplify to constants under `guard` through
    // `LaneSelect(q, const_v, old)` with `guard => q`) and `MaskFromLane(false)` that pass_fold skips while any
    // residual BvhIntersect keeps preserve_lane_select active. Fold those exact guarded-constant predicates, then
    // run uniformity + fold + const-branch prune so newly unreachable s_getpc blocks are reclaimed before deciding
    // whether any live GetPc64 survives.
    auto eval_icmp = [](uint32_t sub, uint32_t a, uint32_t b) -> bool {
        const bool sgn = (sub & 16u) != 0;
        const int32_t sa = int32_t(a), sb = int32_t(b);
        switch (sub & 7u) {
        case uint32_t(CmpPred::F):
            return false;
        case uint32_t(CmpPred::LT):
            return sgn ? (sa < sb) : (a < b);
        case uint32_t(CmpPred::EQ):
            return a == b;
        case uint32_t(CmpPred::LE):
            return sgn ? (sa <= sb) : (a <= b);
        case uint32_t(CmpPred::GT):
            return sgn ? (sa > sb) : (a > b);
        case uint32_t(CmpPred::NE):
            return a != b;
        case uint32_t(CmpPred::GE):
            return sgn ? (sa >= sb) : (a >= b);
        case uint32_t(CmpPred::T):
            return true;
        default:
            return false;
        }
    };
    auto const_under_guard = [&](auto&& self, ValueId v, ValueId guard, uint32_t& out, int depth) -> bool {
        if (!v || v >= m.insts.size() || depth > 6)
            return false;
        if (get_const_u32(m, v, out))
            return true;
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::Copy || vi.op == Op::Bitcast)
            return self(self, vi.args[0], guard, out, depth + 1);
        if (vi.op == Op::LaneSelect && b1_implies(m, guard, vi.args[0]))
            return self(self, vi.args[1], guard, out, depth + 1);
        if (vi.op == Op::IBfeU) {
            uint32_t src = 0, off = 0, wid = 0;
            if (self(self, vi.args[0], guard, src, depth + 1) && get_const_u32(m, vi.args[1], off) &&
                get_const_u32(m, vi.args[2], wid)) {
                const uint32_t o = off & 31u, w = wid & 31u;
                out = (w == 0u) ? 0u : ((w >= 32u) ? (src >> o) : ((src >> o) & ((1u << w) - 1u)));
                return true;
            }
        }
        return false;
    };
    auto fold_guarded_const_icmps = [&]() -> bool {
        bool any = false;
        const ValueId c_false = m.cbool(false);
        const ValueId c_mask0 = m.cmask(0ull);
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::MaskFromLane) {
                    bool bv = true;
                    if (m.is_const_bool(ins.args[0], bv) && !bv) {
                        replace_uses(m, id, c_mask0);
                        m.insts[id].flags |= IF_Dead;
                        any = true;
                    }
                    continue;
                }
                if (ins.op != Op::LAnd)
                    continue;
                ValueId rep = 0;
                for (int s = 0; s < 2 && !rep; ++s) {
                    const ValueId guard = ins.args[s];
                    const ValueId cmp = ins.args[1 - s];
                    if (!guard || !cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::ICmp)
                        continue;
                    const IrInst& ci = m.insts[cmp];
                    uint32_t ca = 0, cb = 0;
                    if (const_under_guard(const_under_guard, ci.args[0], guard, ca, 0) &&
                        const_under_guard(const_under_guard, ci.args[1], guard, cb, 0)) {
                        rep = eval_icmp(ci.sub, ca, cb) ? guard : c_false;
                    }
                }
                if (rep && rep != id) {
                    replace_uses(m, id, rep);
                    m.insts[id].flags |= IF_Dead;
                    any = true;
                }
            }
        }
        return any;
    };

    for (int iter = 0; iter < 3; ++iter) {
        const bool gfolded = fold_guarded_const_icmps();
        PassStats tmp;
        pass_uniformity(m, g, opts, &tmp);
        pass_fold(m, g, opts, &tmp);
        const bool pruned = prune_const_branches(m, g, &tmp);
        if (!has_live_getpc()) {
            m.uses_getpc = false;
            if (dbg)
                dbg.printf("[rayquery] cleared dead uses_getpc after %d fold/prune iter(s)\n", iter + 1);
            return;
        }
        if (!gfolded && tmp.folded_insts == 0 && tmp.dce_removed == 0 && !pruned)
            break;
    }
}

void coalesce_rayquery_slots(IrModule& m, uint32_t min_slots_to_coalesce, TraceLog dbg) {
    auto is_rq_slot_op = [](Op op) noexcept {
        return op == Op::RayQueryInit || op == Op::RayQueryProceed || op == Op::RayQueryConfirm ||
               op == Op::RayQueryInfo;
    };

    uint32_t max_slot = 0;
    uint32_t seen_ops = 0;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !is_rq_slot_op(ins.op))
                continue;
            max_slot = std::max(max_slot, uint32_t(ins.sub));
            ++seen_ops;
        }
    }
    const uint32_t num_slots = seen_ops ? (max_slot + 1u) : 0u;
    if (num_slots <= 1u || num_slots <= min_slots_to_coalesce)
        return;

    const size_t nblocks = m.blocks.size();
    const size_t nwords = (num_slots + 63u) / 64u;
    auto set_bit = [&](std::vector<uint64_t>& bits, size_t row, uint32_t s) {
        bits[row * nwords + (s >> 6)] |= (1ull << (s & 63u));
    };
    auto has_bit = [&](const std::vector<uint64_t>& bits, size_t row, uint32_t s) -> bool {
        return (bits[row * nwords + (s >> 6)] & (1ull << (s & 63u))) != 0ull;
    };

    // Count RayQueryInit occurrences per slot: only a uniquely-initialized slot is killed at its Init
    // (and if its Init is predicated and inside a cycle where the slot is live-out, it is a partial write
    // across iterations and must not kill the slot).
    std::vector<uint32_t> init_cnt(num_slots, 0);
    std::vector<BlockId> init_blk(num_slots, UINT32_MAX);
    std::vector<bool> init_uncond(num_slots, false);
    std::vector<uint64_t> use_bits(nblocks * nwords, 0ull);
    std::vector<uint64_t> def_bits(nblocks * nwords, 0ull);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !is_rq_slot_op(ins.op))
                continue;
            if (ins.op == Op::RayQueryInit) {
                ++init_cnt[ins.sub];
                init_blk[ins.sub] = b;
                bool bv = false;
                init_uncond[ins.sub] = m.is_const_bool(ins.args[0], bv) && bv;
            }
        }
    }
    auto block_in_cycle = [&](BlockId start) -> bool {
        if (start >= nblocks || m.blocks[start].dead)
            return false;
        std::vector<uint8_t> vis(nblocks, 0);
        std::vector<BlockId> stk;
        for (BlockId succ : m.blocks[start].succs) {
            if (succ == start)
                return true;
            if (succ < nblocks && !m.blocks[succ].dead && !vis[succ]) {
                vis[succ] = 1;
                stk.push_back(succ);
            }
        }
        while (!stk.empty()) {
            const BlockId cur = stk.back();
            stk.pop_back();
            for (BlockId succ : m.blocks[cur].succs) {
                if (succ == start)
                    return true;
                if (succ < nblocks && !m.blocks[succ].dead && !vis[succ]) {
                    vis[succ] = 1;
                    stk.push_back(succ);
                }
            }
        }
        return false;
    };
    std::vector<uint8_t> can_kill(num_slots, 0);
    for (uint32_t s = 0; s < num_slots; ++s) {
        can_kill[s] = (init_cnt[s] == 1u) ? 1u : 0u;
    }
    auto build_use_def_and_liveness = [&](std::vector<uint64_t>& live_in, std::vector<uint64_t>& live_out) {
        std::fill(use_bits.begin(), use_bits.end(), 0ull);
        std::fill(def_bits.begin(), def_bits.end(), 0ull);
        std::fill(live_in.begin(), live_in.end(), 0ull);
        std::fill(live_out.begin(), live_out.end(), 0ull);
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || !is_rq_slot_op(ins.op))
                    continue;
                const uint32_t s = ins.sub;
                if (ins.op == Op::RayQueryInit) {
                    if (can_kill[s])
                        set_bit(def_bits, b, s);
                } else {
                    if (!has_bit(def_bits, b, s))
                        set_bit(use_bits, b, s);
                }
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (auto it = m.rpo.rbegin(); it != m.rpo.rend(); ++it) {
                const BlockId b = *it;
                if (m.blocks[b].dead)
                    continue;
                for (size_t w = 0; w < nwords; ++w) {
                    uint64_t out_w = 0ull;
                    for (BlockId succ : m.blocks[b].succs) {
                        if (succ < nblocks && !m.blocks[succ].dead)
                            out_w |= live_in[succ * nwords + w];
                    }
                    const uint64_t in_w = use_bits[b * nwords + w] | (out_w & ~def_bits[b * nwords + w]);
                    if (out_w != live_out[b * nwords + w] || in_w != live_in[b * nwords + w]) {
                        live_out[b * nwords + w] = out_w;
                        live_in[b * nwords + w] = in_w;
                        changed = true;
                    }
                }
            }
        }
    };

    // Standard backward dataflow liveness over the CFG.
    std::vector<uint64_t> live_in(nblocks * nwords, 0ull);
    std::vector<uint64_t> live_out(nblocks * nwords, 0ull);
    build_use_def_and_liveness(live_in, live_out);

    // If a predicated RayQueryInit is inside a cycle and its slot is live-out of that block, lanes inactive on a
    // later iteration preserve the prior iteration's query state, so this Init is a partial def (cannot kill).
    bool downgraded = false;
    for (uint32_t s = 0; s < num_slots; ++s) {
        if (!can_kill[s] || init_uncond[s] || init_blk[s] >= nblocks)
            continue;
        if (has_bit(live_out, init_blk[s], s) && block_in_cycle(init_blk[s])) {
            can_kill[s] = 0;
            downgraded = true;
        }
    }
    if (downgraded)
        build_use_def_and_liveness(live_in, live_out);

    // Build symmetric slot interference graph by walking each block backward from live_out[b].
    std::vector<uint64_t> interf(num_slots * nwords, 0ull);
    auto add_interf_with_live = [&](uint32_t s, const std::vector<uint64_t>& live) {
        for (size_t w = 0; w < nwords; ++w) {
            uint64_t bits = live[w];
            if (w == (s >> 6))
                bits &= ~(1ull << (s & 63u));
            if (!bits)
                continue;
            interf[s * nwords + w] |= bits;
            while (bits) {
                const uint32_t t = uint32_t(w * 64u) + uint32_t(__builtin_ctzll(bits));
                interf[t * nwords + (s >> 6)] |= (1ull << (s & 63u));
                bits &= bits - 1ull;
            }
        }
    };

    std::vector<uint64_t> live(nwords, 0ull);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (size_t w = 0; w < nwords; ++w)
            live[w] = live_out[b * nwords + w];
        // Any two slots simultaneously live across a block boundary interfere.
        for (size_t w = 0; w < nwords; ++w) {
            uint64_t bits = live[w];
            while (bits) {
                const uint32_t s = uint32_t(w * 64u) + uint32_t(__builtin_ctzll(bits));
                add_interf_with_live(s, live);
                bits &= bits - 1ull;
            }
        }
        const auto& body = m.blocks[b].body;
        for (auto it = body.rbegin(); it != body.rend(); ++it) {
            const IrInst& ins = m.insts[*it];
            if ((ins.flags & IF_Dead) || !is_rq_slot_op(ins.op))
                continue;
            const uint32_t s = ins.sub;
            if (ins.op == Op::RayQueryInit) {
                add_interf_with_live(s, live);
                if (can_kill[s])
                    live[s >> 6] &= ~(1ull << (s & 63u));
            } else {
                live[s >> 6] |= (1ull << (s & 63u));
                add_interf_with_live(s, live);
            }
        }
    }

    // Greedy graph coloring in ascending slot order.
    std::vector<uint32_t> color(num_slots, UINT32_MAX);
    uint32_t max_color = 0;
    for (uint32_t s = 0; s < num_slots; ++s) {
        std::vector<uint8_t> used(num_slots, 0);
        for (size_t w = 0; w < nwords; ++w) {
            uint64_t bits = interf[s * nwords + w];
            while (bits) {
                const uint32_t t = uint32_t(w * 64u) + uint32_t(__builtin_ctzll(bits));
                if (t < num_slots && color[t] != UINT32_MAX)
                    used[color[t]] = 1;
                bits &= bits - 1ull;
            }
        }
        uint32_t c = 0;
        while (c < num_slots && used[c])
            ++c;
        color[s] = c;
        max_color = std::max(max_color, c);
    }

    if (max_color + 1u >= num_slots)
        return;

    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !is_rq_slot_op(ins.op))
                continue;
            ins.sub = uint8_t(color[ins.sub]);
        }
    }
    if (dbg) {
        dbg.printf("[rayquery] coalesced %u ray_query slots -> %u\n", num_slots, max_color + 1u);
    }
}

void eliminate_rewritten_tlas_root_loads(IrModule& m, const std::vector<RewrittenTlasRoot>& roots, TraceLog dbg) {
    if (roots.empty())
        return;
    local_dce(m);

    const auto def_blk = build_def_block(m);
    auto users = build_users(m);
    const size_t orig_inst_count = m.insts.size();
    const std::unordered_set<ValueId> empty_dead;
    std::unordered_set<ValueId> seen_loads;
    bool any_eliminated = false;

    for (const RewrittenTlasRoot& r : roots) {
        const ValueId load_id = r.load_id;
        if (!load_id || load_id >= m.insts.size() || !seen_loads.insert(load_id).second)
            continue;
        const IrInst& lins = m.insts[load_id];
        if ((lins.flags & IF_Dead) || (lins.op != Op::SLoad && lins.op != Op::GlobalLoad) || lins.sub != 1)
            continue;
        const BlockId load_blk = def_blk[load_id];
        if (load_blk == UINT32_MAX || m.blocks[load_blk].dead)
            continue;
        const ValueId gload_exec = (lins.op == Op::GlobalLoad && !lins.extra.empty()) ? lins.extra[0] : 0;

        // Collect all live users of `load_id`; every live user must be `Extract(..., 0)`.
        std::vector<ValueId> extracts;
        bool bad_load_user = false;
        for (ValueId u : users[load_id]) {
            if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                continue;
            if (m.insts[u].op == Op::Extract && m.insts[u].sub == 0)
                extracts.push_back(u);
            else {
                bad_load_user = true;
                break;
            }
        }
        if (bad_load_user)
            continue;
        if (extracts.empty()) {
            m.insts[load_id].flags |= IF_Dead;
            any_eliminated = true;
            if (dbg)
                dbg.printf("[rayquery] eliminated dead TLAS+0x30 load %%%u\n", load_id);
            continue;
        }

        // Audit every live user of `extracts` through Copy/Bitcast:
        //   - Dead VGPR carryover (LaneSelect / Phi): bypass or ignore.
        //   - Empty-TLAS guard comparison (ICmp against 0, 1, or -1): replace with native Op::RayQuery(sub=3).
        bool safe = true;
        bool need_cmp = false;
        bool need_zero_invalid = false;
        bool need_neg1_invalid = false;
        std::vector<std::pair<ValueId, ValueId>> bypass_ls;
        std::unordered_set<ValueId> vis;
        std::vector<ValueId> work(extracts.begin(), extracts.end());
        while (!work.empty() && safe) {
            const ValueId cur = work.back();
            work.pop_back();
            if (!vis.insert(cur).second)
                continue;
            for (ValueId u : users[cur]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                    continue;
                const IrInst& ui = m.insts[u];
                if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                    work.push_back(u);
                    continue;
                }
                if (ui.op == Op::LaneSelect) {
                    if (ui.args[1] == cur && ui.args[2] &&
                        only_dead_vgpr_carryover(m, users, u, ui.args[0], empty_dead)) {
                        bypass_ls.push_back({u, ui.args[2]});
                        continue;
                    }
                    if (ui.args[2] == cur && ui.args[1] != cur &&
                        (inactive_lanes_unobserved(m, users, u, ui.args[0], empty_dead) ||
                         only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead, nullptr, nullptr, nullptr,
                                                  ui.args[0]))) {
                        continue;
                    }
                    safe = false;
                    break;
                }
                if (ui.op == Op::Phi) {
                    if (only_dead_vgpr_carryover(m, users, u, gload_exec, empty_dead))
                        continue;
                    safe = false;
                    break;
                }
                if (ui.op == Op::ICmp && (ui.args[0] == cur || ui.args[1] == cur)) {
                    const bool is_signed = (ui.sub & 16u) != 0;
                    const uint32_t pred = ui.sub & 7u;
                    const bool cur_lhs = (ui.args[0] == cur);
                    const ValueId other = cur_lhs ? ui.args[1] : ui.args[0];
                    uint32_t cv = 0;
                    if (!get_const_u32(m, other, cv)) {
                        safe = false;
                        break;
                    }
                    // Signed empty-TLAS tests (`root > 0`, `root >= 1`, `root <= 0`, `root < 1`) agree for BOTH
                    // invalid=0 and invalid=-1 vs valid=1.
                    const bool sgt0 = is_signed && ((cur_lhs && pred == uint32_t(CmpPred::GT) && cv == 0u) ||
                                                    (!cur_lhs && pred == uint32_t(CmpPred::LT) && cv == 0u) ||
                                                    (cur_lhs && pred == uint32_t(CmpPred::GE) && cv == 1u) ||
                                                    (!cur_lhs && pred == uint32_t(CmpPred::LE) && cv == 1u) ||
                                                    (cur_lhs && pred == uint32_t(CmpPred::LE) && cv == 0u) ||
                                                    (!cur_lhs && pred == uint32_t(CmpPred::GE) && cv == 0u) ||
                                                    (cur_lhs && pred == uint32_t(CmpPred::LT) && cv == 1u) ||
                                                    (!cur_lhs && pred == uint32_t(CmpPred::GT) && cv == 1u));
                    const bool eq_ne_0 = (pred == uint32_t(CmpPred::EQ) || pred == uint32_t(CmpPred::NE)) && cv == 0u;
                    const bool neg1_cmp =
                        ((pred == uint32_t(CmpPred::EQ) || pred == uint32_t(CmpPred::NE)) && cv == 0xffffffffu) ||
                        (is_signed && ((cur_lhs && pred == uint32_t(CmpPred::LT) && cv == 0u) ||
                                       (!cur_lhs && pred == uint32_t(CmpPred::GT) && cv == 0u) ||
                                       (cur_lhs && pred == uint32_t(CmpPred::GE) && cv == 0u) ||
                                       (!cur_lhs && pred == uint32_t(CmpPred::LE) && cv == 0u)));
                    if (sgt0) {
                        need_cmp = true;
                        continue;
                    }
                    if (eq_ne_0) {
                        need_cmp = true;
                        need_zero_invalid = true;
                        continue;
                    }
                    if (neg1_cmp) {
                        need_cmp = true;
                        need_neg1_invalid = true;
                        continue;
                    }
                    safe = false;
                    break;
                }
                safe = false;
                break;
            }
        }
        if (!safe || (need_zero_invalid && need_neg1_invalid))
            continue;

        for (auto [ls_id, fb] : bypass_ls)
            replace_uses_with_users(m, users, orig_inst_count, ls_id, fb);
        if (!bypass_ls.empty())
            invalidate_rayquery_pred_cache();

        if (!need_cmp) {
            for (ValueId ex : extracts) {
                replace_uses_with_users(m, users, orig_inst_count, ex, make_const32(m, m.insts[ex].ty, 0u));
                m.insts[ex].flags |= IF_Dead;
            }
            m.insts[load_id].flags |= IF_Dead;
            if (!extracts.empty())
                invalidate_rayquery_pred_cache();
            any_eliminated = true;
            if (dbg)
                dbg.printf("[rayquery] eliminated carryover-only TLAS+0x30 load %%%u\n", load_id);
            continue;
        }

        if (!r.tlas_d0 || !r.tlas_d1 || r.tlas_d0 >= m.insts.size() || r.tlas_d1 >= m.insts.size() ||
            (m.insts[r.tlas_d0].flags & IF_Dead) || (m.insts[r.tlas_d1].flags & IF_Dead))
            continue;

        // Insert native Op::RayQuery(sub=3) TLAS presence check at `load_id`'s exact position in `load_blk.body`
        // to preserve SSA dominance for comparisons in the same block.
        const ValueId c_zero_u = make_const32(m, Ty::U32, 0u);
        const ValueId c_zero_f = make_const32(m, Ty::F32, 0u);
        const ValueId c_true = m.cbool(true);

        auto alloc_inst = [&](IrInst&& ni) -> ValueId {
            ni.block = load_blk;
            const ValueId nid = ValueId(m.insts.size());
            m.insts.push_back(std::move(ni));
            return nid;
        };

        // SRV words 0..1 carry the canonical 48-bit native TLAS slot BDA (8-byte aligned; spv_rayquery sign-extends bit
        // 47).
        const ValueId tlas_lo = r.tlas_d0;
        const ValueId tlas_hi = r.tlas_d1;

        IrInst rqv;
        rqv.op = Op::RayQuery;
        rqv.ty = Ty::Tuple;
        rqv.nresults = 2;
        rqv.sub = 3u;
        rqv.imm = need_neg1_invalid ? 1u : 0u;
        rqv.scope = Scope::Subgroup;
        rqv.orig_pc = lins.orig_pc;
        rqv.args[0] = c_true;
        rqv.args[1] = tlas_lo;
        rqv.args[2] = tlas_hi;
        rqv.args[3] = c_zero_u;
        rqv.extra = {c_zero_f, c_zero_f, c_zero_f, c_zero_f, c_zero_f, c_zero_f, c_zero_f, c_zero_f};
        const ValueId rqv_id = alloc_inst(std::move(rqv));

        IrInst ex_v;
        ex_v.op = Op::Extract;
        ex_v.ty = Ty::U32;
        ex_v.sub = 0;
        ex_v.scope = Scope::Subgroup;
        ex_v.args[0] = rqv_id;
        const ValueId valid_id = alloc_inst(std::move(ex_v));

        auto& body = m.blocks[load_blk].body;
        auto it = std::find(body.begin(), body.end(), load_id);
        if (it == body.end())
            continue;
        body.insert(it, {rqv_id, valid_id});

        for (ValueId ex : extracts) {
            ValueId rep = valid_id;
            if (m.insts[ex].ty != Ty::U32) {
                IrInst bc;
                bc.op = Op::Bitcast;
                bc.ty = m.insts[ex].ty;
                bc.scope = Scope::Subgroup;
                bc.args[0] = valid_id;
                rep = alloc_inst(std::move(bc));
                auto ex_it = std::find(body.begin(), body.end(), ex);
                if (ex_it != body.end())
                    body.insert(ex_it, rep);
                else
                    body.insert(std::find(body.begin(), body.end(), load_id), rep);
            }
            replace_uses_with_users(m, users, orig_inst_count, ex, rep);
            m.insts[ex].flags |= IF_Dead;
        }
        m.insts[load_id].flags |= IF_Dead;
        invalidate_rayquery_pred_cache();
        any_eliminated = true;
        if (dbg)
            dbg.printf("[rayquery] replaced TLAS+0x30 guard load %%%u with native TLAS presence %%%u\n", load_id,
                       rqv_id);
    }

    if (any_eliminated)
        local_dce(m);

    std::unordered_set<ValueId> recorded_surviving(m.sw_tlas_header_loads.begin(), m.sw_tlas_header_loads.end());
    for (const RewrittenTlasRoot& r : roots) {
        const ValueId load_id = r.load_id;
        if (!load_id || load_id >= m.insts.size())
            continue;
        const IrInst& lins = m.insts[load_id];
        if ((lins.flags & IF_Dead) || (lins.op != Op::SLoad && lins.op != Op::GlobalLoad) || lins.sub != 1)
            continue;
        const BlockId load_blk = load_id < def_blk.size() ? def_blk[load_id] : UINT32_MAX;
        if (load_blk != UINT32_MAX && !m.blocks[load_blk].dead && recorded_surviving.insert(load_id).second)
            m.sw_tlas_header_loads.push_back(load_id);
    }
}

} // namespace xlat::ir::rq_detail
