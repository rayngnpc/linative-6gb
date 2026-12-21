// Native ray-query region recognition & rewrite pass orchestration (Op::BvhIntersect bvh64 loop -> Op::RayQuery).
#include "pass_rayquery.h"
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir {

const char* rayquery_mode_name(RayQueryMode mode) noexcept {
    switch (mode) {
    case RayQueryMode::None:
        return "none";
    case RayQueryMode::Plain:
        return "ok";
    case RayQueryMode::Full:
        return "ok_full";
    case RayQueryMode::Cand:
        return "ok_cand";
    case RayQueryMode::LeakPlugMinT:
        return "ok_leak_plug";
    case RayQueryMode::PairedPlain:
        return "ok_paired";
    case RayQueryMode::PairedCand:
        return "ok_cand_paired";
    case RayQueryMode::NestedBvh32:
        return "ok_nested_bvh32";
    case RayQueryMode::NestedBvh32Cand:
        return "ok_nested_bvh32_cand";
    }
    return "none";
}

const char* rayquery_reject_name(RayQueryRejectReason reason) noexcept {
    switch (reason) {
    case RayQueryRejectReason::Ok:
        return "ok";
    case RayQueryRejectReason::Bvh32NotBvh64:
        return "bvh32_not_bvh64";
    case RayQueryRejectReason::UnexpectedBvh64Operands:
        return "unexpected_bvh64_operands";
    case RayQueryRejectReason::NotInNaturalLoop:
        return "not_in_natural_loop";
    case RayQueryRejectReason::NonSimpleHeaderPreds:
        return "non_simple_header_preds";
    case RayQueryRejectReason::MultipleLoopEntries:
        return "multiple_loop_entries";
    case RayQueryRejectReason::MultipleLoopExits:
        return "multiple_loop_exits";
    case RayQueryRejectReason::ExternalStoreInLoop:
        return "external_store_in_loop";
    case RayQueryRejectReason::BarrierOrIoInLoop:
        return "barrier_or_io_in_loop";
    case RayQueryRejectReason::CrossLaneOpInLoop:
        return "cross_lane_op_in_loop";
    case RayQueryRejectReason::NonSwapLdsAtomicInLoop:
        return "non_swap_lds_atomic_in_loop";
    case RayQueryRejectReason::MultipleGlobalLoad4InLoop:
        return "multiple_global_load4_in_loop";
    case RayQueryRejectReason::MultipleBvhInLoop:
        return "multiple_bvh_in_loop";
    case RayQueryRejectReason::NoInstanceGlobalLoad4:
        return "no_instance_global_load4";
    case RayQueryRejectReason::NoHeaderExecPhi:
        return "no_header_exec_phi";
    case RayQueryRejectReason::MissingRayHeaderPhis:
        return "missing_ray_header_phis";
    case RayQueryRejectReason::MissingBvhBasePhi:
        return "missing_bvh_base_phi";
    case RayQueryRejectReason::UnrecognizedTlasBaseExpr:
        return "unrecognized_tlas_base_expr";
    case RayQueryRejectReason::NoPreheaderTlasRootLoad:
        return "no_preheader_tlas_root_load";
    case RayQueryRejectReason::UnrecognizedInstanceMask:
        return "unrecognized_instance_mask";
    case RayQueryRejectReason::UnrecognizedCullFactor:
        return "unrecognized_cull_factor";
    case RayQueryRejectReason::UnmatchedTriOrCandRegion:
        return "unmatched_tri_or_cand_region";
    case RayQueryRejectReason::HitPhiNotZeroInit:
        return "hit_phi_not_zero_init";
    case RayQueryRejectReason::HitNodeBitsObservedOutsideLoop:
        return "hit_node_bits_observed_outside_loop";
    case RayQueryRejectReason::UnprovenEscapingLiveOut:
        return "unproven_escaping_live_out";
    }
    return "unknown";
}

bool pass_rayquery(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st, std::vector<RayQuerySiteAudit>* audit) {
    using namespace rq_detail;
    if (m.compute_shell)
        return false; // compute test shell inspects raw VGPRs/LDS

    // Bail out without mutating IR if no live Op::BvhIntersect exists in this module.
    bool has_live_bvh = false;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::BvhIntersect) {
                has_live_bvh = true;
                break;
            }
        }
        if (has_live_bvh)
            break;
    }
    if (!has_live_bvh)
        return false;

    // Run local DCE before site collection so dead exit-Phi chains left by prior passes do not block recognition.
    bool early_dce_changed = local_dce(m);

    // Collect all live Op::BvhIntersect sites in reverse RPO order (downstream loops rewrite first so DCE removes
    // dead register-setup LaneSelects between sequential Near/Far traces).
    std::vector<std::pair<BlockId, ValueId>> sites;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::BvhIntersect)
                sites.push_back({b, id});
        }
    }
    if (sites.empty())
        return early_dce_changed;
    std::reverse(sites.begin(), sites.end());

    bool any_rewritten = false;
    uint32_t next_rq_slot = 0;
    std::unordered_set<BlockId> dead_preheader_lds_check;
    std::unordered_set<ValueId> consumed_sites;
    std::unordered_set<ValueId> proven_rq_min_t_phis;
    std::unordered_set<ValueId> proven_rq_argmin_phis;
    std::unordered_set<ValueId> proven_rq_counter_phis;
    std::vector<RewrittenTlasRoot> rewritten_tlas_roots;

    const TraceLog dbg(opts.debug.rayquery_log, opts.debug.trace);

    std::vector<BlockId> def_blk;
    std::vector<std::vector<ValueId>> users;
    bool ir_dirty = true;
    bool checked_loop_seeds = false;
    const bool per_lane_rq = opts.native_ray_query && !m.compute_shell;
    {
        PredCacheScope pred_cache(true);
        std::unordered_map<ValueId, std::pair<BlockId, CoreAnalysisResult>> rejected_bvh32_partners;

        for (size_t next_site = 0; next_site < sites.size();) {
            const size_t si = next_site++;
            const auto [bvh_blk, bvh_id] = sites[si];
            if (consumed_sites.count(bvh_id) || m.blocks[bvh_blk].dead || (m.insts[bvh_id].flags & IF_Dead))
                continue;

            RayQuerySiteAudit rec;
            rec.bvh_inst = bvh_id;

            auto reject = [&](RayQueryRejectReason why, const std::string& detail = {}) {
                rec.rewritten = false;
                rec.mode = RayQueryMode::None;
                rec.reject_reason = why;
                rec.reason = detail.empty() ? rayquery_reject_name(why) : detail;
                if (dbg)
                    dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u REJECT: %s\n", bvh_id, rec.header,
                               rec.reason.c_str());
                if (audit)
                    audit->push_back(std::move(rec));
            };

            if (ir_dirty) {
                def_blk = build_def_block(m);
                users = build_users(m);
                pred_cache.clear();
                rejected_bvh32_partners.clear();
                ir_dirty = false;
            }

            // Two-level nested bvh32 (TLAS + inner BLAS) traversal loop -> single native Op::RayQuery / RayQueryInit
            // loop.
            if (m.insts[bvh_id].sub == 0) {
                if (auto rpit = rejected_bvh32_partners.find(bvh_id); rpit != rejected_bvh32_partners.end()) {
                    rec.header = rpit->second.first;
                    reject(rpit->second.second.reason, rpit->second.second.detail);
                    continue;
                }
                AnalyzedSite nsite;
                const CoreAnalysisResult ncore = analyze_nested_bvh32_site(
                    m, g, bvh_blk, bvh_id, def_blk, users, nsite, dbg, opts.device_ray_tracing_position_fetch, nullptr,
                    false, opts.native_ray_query_canonical_leak_plug, &proven_rq_min_t_phis, &proven_rq_argmin_phis,
                    &proven_rq_counter_phis);
                if (ncore.ok()) {
                    if (nsite.tlas_root_load)
                        rewritten_tlas_roots.push_back({nsite.tlas_root_load, nsite.tlas_d0, nsite.tlas_d1});
                    const EmittedSite em = emit_analyzed_site(m, g, def_blk, nsite, next_rq_slot,
                                                              dead_preheader_lds_check, per_lane_rq, &users);
                    local_dce(m);
                    ir_dirty = true;
                    proven_rq_min_t_phis.insert(em.min_t_rq_phis.begin(), em.min_t_rq_phis.end());
                    proven_rq_argmin_phis.insert(em.argmin_rq_phis.begin(), em.argmin_rq_phis.end());
                    proven_rq_counter_phis.insert(em.counter_rq_phis.begin(), em.counter_rq_phis.end());
                    const ValueId partner = (bvh_id == nsite.bvh_id) ? nsite.blas_bvh_id : nsite.bvh_id;
                    consumed_sites.insert(partner);
                    any_rewritten = true;
                    if (st)
                        st->rayquery_regions += 2;
                    const RayQueryMode nmode =
                        nsite.is_leak_plug_mode
                            ? RayQueryMode::LeakPlugMinT
                            : (nsite.is_cand_mode ? RayQueryMode::NestedBvh32Cand : RayQueryMode::NestedBvh32);
                    if (dbg) {
                        dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u + inner bvh=%%%u hdr=bb%u "
                                   "REWRITTEN(%s) flags=0x%x mask=0x%x dyn=%d\n",
                                   nsite.bvh_id, nsite.hdr, nsite.blas_bvh_id, nsite.blas_hdr,
                                   nsite.is_leak_plug_mode
                                       ? "nested_bvh32_leak_plug"
                                       : (nsite.is_cand_mode ? "nested_bvh32_cand" : "nested_bvh32"),
                                   nsite.ray_flags, nsite.const_mask, nsite.dynamic_mask ? 1 : 0);
                    }
                    if (audit) {
                        auto push_rec = [&](ValueId bid, BlockId hdr_b) {
                            RayQuerySiteAudit r;
                            r.bvh_inst = bid;
                            r.header = hdr_b;
                            r.rewritten = true;
                            r.mode = nmode;
                            r.reject_reason = RayQueryRejectReason::Ok;
                            r.ray_flags = nsite.ray_flags;
                            r.cull_mask = nsite.const_mask;
                            r.dynamic_mask = nsite.dynamic_mask;
                            r.reason = rayquery_mode_name(r.mode);
                            audit->push_back(std::move(r));
                        };
                        push_rec(bvh_id, bvh_id == nsite.bvh_id ? nsite.hdr : nsite.blas_hdr);
                        push_rec(partner, partner == nsite.bvh_id ? nsite.hdr : nsite.blas_hdr);
                    }
                    continue;
                }
                if (ncore.reason == RayQueryRejectReason::HitNodeBitsObservedOutsideLoop) {
                    if (!checked_loop_seeds) {
                        checked_loop_seeds = true;
                        if (clear_overwritten_loop_seeds(m, g, users)) {
                            // Severing a dead preheader operand can remove a whole chain of post-traversal Phis.
                            local_dce(m);
                            early_dce_changed = true;
                            ir_dirty = true;
                            next_site = si;
                            continue;
                        }
                    }
                    NestedBvh32GroupPlan gplan;
                    if (plan_nested_bvh32_group(m, g, def_blk, users, nsite, sites, consumed_sites, dbg,
                                                opts.device_ray_tracing_position_fetch, gplan, &proven_rq_min_t_phis,
                                                &proven_rq_argmin_phis, &proven_rq_counter_phis)) {
                        for (const auto& mem : gplan.members) {
                            if (mem.tlas_root_load)
                                rewritten_tlas_roots.push_back({mem.tlas_root_load, mem.tlas_d0, mem.tlas_d1});
                        }
                        std::vector<EmittedSite> emitted;
                        emit_nested_bvh32_group(m, g, def_blk, gplan, next_rq_slot, dead_preheader_lds_check, emitted,
                                                per_lane_rq, &users);
                        ir_dirty = true;
                        any_rewritten = true;
                        for (const auto& em : emitted) {
                            proven_rq_min_t_phis.insert(em.min_t_rq_phis.begin(), em.min_t_rq_phis.end());
                            proven_rq_argmin_phis.insert(em.argmin_rq_phis.begin(), em.argmin_rq_phis.end());
                            proven_rq_counter_phis.insert(em.counter_rq_phis.begin(), em.counter_rq_phis.end());
                        }
                        if (st)
                            st->rayquery_regions += uint32_t(gplan.members.size() * 2);
                        for (size_t mi = 0; mi < gplan.members.size(); ++mi) {
                            const auto& mem = gplan.members[mi];
                            consumed_sites.insert(mem.bvh_id);
                            if (mem.blas_bvh_id)
                                consumed_sites.insert(mem.blas_bvh_id);
                            const RayQueryMode mmode =
                                mem.is_cand_mode ? RayQueryMode::NestedBvh32Cand : RayQueryMode::NestedBvh32;
                            if (dbg) {
                                dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u + inner bvh=%%%u hdr=bb%u "
                                           "REWRITTEN(nested_bvh32_group[%zu/%zu] slot=%u) flags=0x%x mask=0x%x dyn=%d "
                                           "shared_meta=%zu\n",
                                           mem.bvh_id, mem.hdr, mem.blas_bvh_id, mem.blas_hdr, mi, gplan.members.size(),
                                           emitted[mi].rq_slot, mem.ray_flags, mem.const_mask, mem.dynamic_mask ? 1 : 0,
                                           gplan.shared_reps.size());
                            }
                            if (audit) {
                                auto push_rec = [&](ValueId bid, BlockId hdr_b) {
                                    RayQuerySiteAudit r;
                                    r.bvh_inst = bid;
                                    r.header = hdr_b;
                                    r.rewritten = true;
                                    r.mode = mmode;
                                    r.reject_reason = RayQueryRejectReason::Ok;
                                    r.ray_flags = mem.ray_flags;
                                    r.cull_mask = mem.const_mask;
                                    r.dynamic_mask = mem.dynamic_mask;
                                    r.reason = rayquery_mode_name(r.mode);
                                    audit->push_back(std::move(r));
                                };
                                push_rec(mem.bvh_id, mem.hdr);
                                if (mem.blas_bvh_id && mem.blas_bvh_id != mem.bvh_id)
                                    push_rec(mem.blas_bvh_id, mem.blas_hdr);
                            }
                        }
                        continue;
                    }
                }
                rec.header = nsite.hdr;
                const ValueId partner = (bvh_id == nsite.bvh_id) ? nsite.blas_bvh_id : nsite.bvh_id;
                if (partner && partner != bvh_id)
                    rejected_bvh32_partners[partner] = {nsite.hdr, ncore};
                reject(ncore.reason, ncore.detail);
                continue;
            }

            AnalyzedSite site;
            const CoreAnalysisResult core = analyze_site_core(
                m, g, bvh_blk, bvh_id, def_blk, users, site, nullptr, nullptr,
                opts.native_ray_query_canonical_leak_plug, &proven_rq_min_t_phis, &proven_rq_argmin_phis,
                opts.device_ray_tracing_position_fetch, &proven_rq_counter_phis, dbg);
            rec.header = site.hdr;
            if (!core.ok()) {
                reject(core.reason, core.detail);
                continue;
            }

            // Match post-loop Xbox BVH4 metadata loads for this site alone.
            std::vector<BlockId> outside_blocks;
            for (BlockId b : m.rpo)
                if (!m.blocks[b].dead && !site.loop_body.count(b))
                    outside_blocks.push_back(b);
            const bool allow_o2w = site.is_cand_mode;
            const bool allow_pos = site.is_cand_mode && opts.device_ray_tracing_position_fetch;
            match_bvh4_metadata_loads(m, users, outside_blocks, site.tlas_d0, site.tlas_d1, site.exit_hit_inst,
                                      site.exit_hit_tri, site.meta_reps, nullptr, nullptr, nullptr, allow_o2w,
                                      allow_pos);
            site.meta_dead =
                compute_meta_dead_set(m, users, site.meta_reps, site.loop_body, def_blk, site.meta_ls_bypass);
            if (dbg && !site.meta_reps.empty()) {
                dbg.printf("[rayquery]   matched %zu post-loop metadata loads (%zu dead, %zu ls_bypass)\n",
                           site.meta_reps.size(), site.meta_dead.size(), site.meta_ls_bypass.size());
            }

            // Prove all escaping live-outs of site.loop_body.
            const RayQueryRejectReason esc = verify_site_escapes(m, def_blk, users, site, site.meta_dead, dbg);
            if (esc != RayQueryRejectReason::Ok) {
                // Typed paired-site fallback: only when Site B failed solely because its hit_tri/hit_inst escape into a
                // post-loop merge M shared with an upstream Site A.
                if (esc == RayQueryRejectReason::HitNodeBitsObservedOutsideLoop) {
                    PairedSitePlan plan;
                    if (plan_paired_site(m, g, def_blk, users, site, sites, si, consumed_sites, dbg, plan,
                                         &proven_rq_min_t_phis, &proven_rq_argmin_phis,
                                         opts.device_ray_tracing_position_fetch, &proven_rq_counter_phis)) {
                        if (plan.siteA.tlas_root_load)
                            rewritten_tlas_roots.push_back(
                                {plan.siteA.tlas_root_load, plan.siteA.tlas_d0, plan.siteA.tlas_d1});
                        if (plan.siteB.tlas_root_load)
                            rewritten_tlas_roots.push_back(
                                {plan.siteB.tlas_root_load, plan.siteB.tlas_d0, plan.siteB.tlas_d1});
                        EmittedSite emA, emB;
                        emit_paired_site_plan(m, g, def_blk, plan, next_rq_slot, dead_preheader_lds_check, emA, emB,
                                              per_lane_rq, &users);
                        ir_dirty = true;
                        proven_rq_min_t_phis.insert(emA.min_t_rq_phis.begin(), emA.min_t_rq_phis.end());
                        proven_rq_argmin_phis.insert(emA.argmin_rq_phis.begin(), emA.argmin_rq_phis.end());
                        proven_rq_counter_phis.insert(emA.counter_rq_phis.begin(), emA.counter_rq_phis.end());
                        proven_rq_min_t_phis.insert(emB.min_t_rq_phis.begin(), emB.min_t_rq_phis.end());
                        proven_rq_argmin_phis.insert(emB.argmin_rq_phis.begin(), emB.argmin_rq_phis.end());
                        proven_rq_counter_phis.insert(emB.counter_rq_phis.begin(), emB.counter_rq_phis.end());

                        consumed_sites.insert(plan.siteA.bvh_id);
                        any_rewritten = true;
                        if (st)
                            st->rayquery_regions += 2;
                        rec.rewritten = true;
                        rec.mode = plan.siteB.is_cand_mode ? RayQueryMode::PairedCand : RayQueryMode::PairedPlain;
                        rec.reject_reason = RayQueryRejectReason::Ok;
                        rec.ray_flags = plan.siteB.ray_flags;
                        rec.cull_mask = plan.siteB.const_mask;
                        rec.dynamic_mask = plan.siteB.dynamic_mask;
                        rec.reason = rayquery_mode_name(rec.mode);
                        if (dbg) {
                            dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u REWRITTEN(paired_B slot=%u) + "
                                       "site bvh=%%%u hdr=bb%u REWRITTEN(paired_A slot=%u) shared_meta=%zu\n",
                                       plan.siteB.bvh_id, plan.siteB.hdr, emB.rq_slot, plan.siteA.bvh_id,
                                       plan.siteA.hdr, emA.rq_slot, plan.shared_reps.size());
                        }
                        if (audit) {
                            audit->push_back(std::move(rec));
                            RayQuerySiteAudit recA;
                            recA.bvh_inst = plan.siteA.bvh_id;
                            recA.header = plan.siteA.hdr;
                            recA.rewritten = true;
                            recA.mode = plan.siteA.is_cand_mode ? RayQueryMode::PairedCand : RayQueryMode::PairedPlain;
                            recA.reject_reason = RayQueryRejectReason::Ok;
                            recA.ray_flags = plan.siteA.ray_flags;
                            recA.cull_mask = plan.siteA.const_mask;
                            recA.dynamic_mask = plan.siteA.dynamic_mask;
                            recA.reason = rayquery_mode_name(recA.mode);
                            audit->push_back(std::move(recA));
                        }
                        continue;
                    }
                }
                reject(esc);
                continue;
            }

            // Single-site emit consuming the verified AnalyzedSite.
            if (site.tlas_root_load)
                rewritten_tlas_roots.push_back({site.tlas_root_load, site.tlas_d0, site.tlas_d1});
            const EmittedSite em =
                emit_analyzed_site(m, g, def_blk, site, next_rq_slot, dead_preheader_lds_check, per_lane_rq, &users);
            ir_dirty = true;
            proven_rq_min_t_phis.insert(em.min_t_rq_phis.begin(), em.min_t_rq_phis.end());
            proven_rq_argmin_phis.insert(em.argmin_rq_phis.begin(), em.argmin_rq_phis.end());
            proven_rq_counter_phis.insert(em.counter_rq_phis.begin(), em.counter_rq_phis.end());
            local_dce(m);

            any_rewritten = true;
            if (st)
                st->rayquery_regions++;
            rec.rewritten = true;
            rec.mode = site.is_leak_plug_mode
                           ? RayQueryMode::LeakPlugMinT
                           : (site.is_cand_mode ? RayQueryMode::Cand
                                                : (site.need_full_rq ? RayQueryMode::Full : RayQueryMode::Plain));
            rec.reject_reason = RayQueryRejectReason::Ok;
            rec.ray_flags = site.ray_flags;
            rec.cull_mask = site.const_mask;
            rec.dynamic_mask = site.dynamic_mask;
            rec.reason = rayquery_mode_name(rec.mode);
            if (dbg) {
                if (site.is_cand_mode)
                    dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u REWRITTEN(cand slot=%u acc=%zu meta=%zu) flags=0x%x "
                               "mask=0x%x dyn=%d\n",
                               bvh_id, site.hdr, em.rq_slot, site.cand_info.extra_accums.size(),
                               site.cand_info.cand_meta_reps.size(), site.ray_flags, site.const_mask,
                               site.dynamic_mask ? 1 : 0);
                else if (site.is_leak_plug_mode)
                    dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u REWRITTEN(leak_plug min_front=%d phi_min=%%%u) "
                               "mask=0x%x dyn=%d\n",
                               bvh_id, site.hdr, site.leak_plug_min_t_on_front ? 1 : 0, site.leak_plug_phi_min_t,
                               site.const_mask, site.dynamic_mask ? 1 : 0);
                else
                    dbg.printf("[rayquery] site bvh=%%%u hdr=bb%u REWRITTEN flags=0x%x mask=0x%x dyn=%d\n", bvh_id,
                               site.hdr, site.ray_flags, site.const_mask, site.dynamic_mask ? 1 : 0);
            }
            if (audit)
                audit->push_back(std::move(rec));
        }

        if (any_rewritten) {
            if (ir_dirty)
                pred_cache.clear();
            eliminate_rewritten_tlas_root_loads(m, rewritten_tlas_roots, dbg);
            cleanup_dead_preheader_lds(m, dead_preheader_lds_check);
        }
    }

    if (any_rewritten) {
        m.passes_run |= Pass_RayQuery;
        cleanup_dead_uses_getpc(m, g, opts, dbg);
        // By default, only coalesce high-slot-count modules (>8 candidate query objects): on SM120 NVuc, <=8
        // short-lived Function-scope rayQuery objects stay compact with independent live ranges, whereas 9-12 separate
        // objects blow NVuc's local-memory budget. Opt-in reuse_ray_query (XLAT_REUSE_RAY_QUERY=1) pools all >=2
        // non-overlapping slots via CFG liveness coloring.
        coalesce_rayquery_slots(m, opts.reuse_ray_query ? 1u : 8u, dbg);
    }
    (void)opts;
    return any_rewritten || early_dce_changed;
}

} // namespace xlat::ir
