// Single-site BVH64 analysis, escape verification, and paired-site planning for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Find which header Phi corresponds to an exit-block Phi `exit_phi` (back-edge value in `latch` -> `hdr`).
ValueId hdr_phi_for_exit_val(const IrModule& m, BlockId hdr, BlockId latch, ValueId exit_val) {
    for (ValueId pid : m.blocks[hdr].phis) {
        const IrInst& pins = m.insts[pid];
        if (pins.flags & IF_Dead)
            continue;
        if (phi_incoming(pins, latch) == exit_val)
            return pid;
    }
    return 0;
}

// Find the (lo32, hi32) pair of `ilshr64(..., 8)` from `phi_bvh_base`'s preheader incoming value.
bool find_tlas_shr8_pair(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId pre_init,
                         ValueId entry_exec, ValueId& out_lo, ValueId& out_hi) {
    const ValueId lo = peel_lane_select_new(m, pre_init, entry_exec);
    if (!lo || lo >= m.insts.size() || m.insts[lo].op != Op::Lo32)
        return false;
    const ValueId sh = strip_cast(m, m.insts[lo].args[0]);
    if (!sh || sh >= m.insts.size() || m.insts[sh].op != Op::ILShr64)
        return false;
    ValueId hi = 0;
    for (ValueId u : users[sh]) {
        if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && m.insts[u].op == Op::Hi32) {
            hi = u;
            break;
        }
    }
    if (!hi)
        return false;
    out_lo = lo;
    out_hi = hi;
    return true;
}

// Analyze Steps 1-5 (everything up to post-loop metadata + escaping-use verification).
CoreAnalysisResult analyze_site_core(const IrModule& m, const Cfg& g, BlockId bvh_blk, ValueId bvh_id,
                                     const std::vector<BlockId>& def_blk,
                                     const std::vector<std::vector<ValueId>>& users, AnalyzedSite& out,
                                     const std::unordered_set<ValueId>* extra_post_meta_dead,
                                     const std::unordered_set<ValueId>* paired_safe_phis,
                                     bool allow_canonical_leak_plug,
                                     const std::unordered_set<ValueId>* proven_rq_min_t_phis,
                                     const std::unordered_set<ValueId>* proven_rq_argmin_phis, bool allow_pos_fetch,
                                     const std::unordered_set<ValueId>* proven_rq_counter_phis, TraceLog dbg) {
    out = AnalyzedSite{};
    out.bvh_blk = bvh_blk;
    out.bvh_id = bvh_id;

    const IrInst& bvh_ins = m.insts[bvh_id];
    if (bvh_ins.sub != 1) {
        return {RayQueryRejectReason::Bvh32NotBvh64, {}};
    }
    if (bvh_ins.extra.size() != 16) {
        return {RayQueryRejectReason::UnexpectedBvh64Operands, {}};
    }

    // 1. Find innermost natural loop containing bvh_blk.
    if (!find_innermost_loop(m, g, bvh_blk, out.hdr, out.loop_body)) {
        return {RayQueryRejectReason::NotInNaturalLoop, {}};
    }

    uint32_t n_pre = 0, n_latch = 0;
    for (BlockId p : m.blocks[out.hdr].preds) {
        if (p >= m.blocks.size() || m.blocks[p].dead)
            continue;
        if (out.loop_body.count(p)) {
            out.latch = p;
            n_latch++;
        } else {
            out.pre = p;
            n_pre++;
        }
    }
    if (n_pre != 1 || n_latch != 1) {
        return {RayQueryRejectReason::NonSimpleHeaderPreds, {}};
    }

    uint32_t n_exits = 0;
    bool bad_entry = false;
    for (BlockId b : out.loop_body) {
        if (b != out.hdr) {
            for (BlockId p : m.blocks[b].preds) {
                if (p < m.blocks.size() && !m.blocks[p].dead && !out.loop_body.count(p))
                    bad_entry = true;
            }
        }
        for (BlockId s : m.blocks[b].succs) {
            if (s < m.blocks.size() && !m.blocks[s].dead && !out.loop_body.count(s)) {
                out.exit_src = b;
                out.exit_blk = s;
                n_exits++;
            }
        }
    }
    if (bad_entry) {
        return {RayQueryRejectReason::MultipleLoopEntries, {}};
    }
    if (n_exits != 1) {
        return {RayQueryRejectReason::MultipleLoopExits, {}};
    }

    // 2. Side-effect purity & single-bvh check across every block in loop_body.
    uint32_t bvh_count = 0;
    ValueId inst_gload = 0;
    std::vector<std::pair<BlockId, ValueId>> cand_only_ops;
    for (BlockId b : out.loop_body) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::BvhIntersect:
                bvh_count++;
                break;
            case Op::BufStore:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
            case Op::GlobalStore:
            case Op::GlobalAtomic:
            case Op::ImgStore:
            case Op::ImgAtomic:
                return {RayQueryRejectReason::ExternalStoreInLoop, {}};
            case Op::ImgSample:
            case Op::ImgLoad:
            case Op::ImgGetResinfo:
            case Op::BufLoad:
            case Op::BufLoadFmt:
            case Op::SBufferLoad:
            case Op::UboLoad:
            case Op::SLoad:
            case Op::ReadFirstLane:
            case Op::WorkgroupAny:
                cand_only_ops.push_back({b, id});
                break;
            case Op::Barrier:
            case Op::Export:
            case Op::SendMsg:
            case Op::Call:
            case Op::Return:
                return {RayQueryRejectReason::BarrierOrIoInLoop, {}};
            case Op::ReadLane:
            case Op::WriteLane:
            case Op::Dpp16:
            case Op::Dpp8:
            case Op::PermLaneX16:
            case Op::DsSwizzle:
            case Op::DsBpermute:
                return {RayQueryRejectReason::CrossLaneOpInLoop, {}};
            case Op::LdsAtomic:
                if (ins.sub != uint32_t(AtomicOp::Swap)) {
                    return {RayQueryRejectReason::NonSwapLdsAtomicInLoop, {}};
                }
                break;
            case Op::GlobalLoad:
                if (ins.sub == 4) {
                    if (inst_gload) {
                        return {RayQueryRejectReason::MultipleGlobalLoad4InLoop, {}};
                    }
                    inst_gload = id;
                }
                break;
            default:
                break;
            }
        }
    }
    if (bvh_count != 1) {
        return {RayQueryRejectReason::MultipleBvhInLoop, {}};
    }
    if (!inst_gload) {
        return {RayQueryRejectReason::NoInstanceGlobalLoad4, {}};
    }

    // 3. Find loop entry active-lane predicate `entry_exec`.
    ValueId hdr_exec_phi = 0;
    for (ValueId pid : m.blocks[out.hdr].phis) {
        const IrInst& pins = m.insts[pid];
        if ((pins.flags & IF_Dead) || pins.ty != Ty::B1)
            continue;
        if (b1_implies(m, bvh_ins.args[0], pid)) {
            hdr_exec_phi = pid;
            out.entry_exec = phi_incoming(pins, out.pre);
            break;
        }
    }
    if (!hdr_exec_phi || !out.entry_exec) {
        return {RayQueryRejectReason::NoHeaderExecPhi, {}};
    }

    // 4. Recover ray live-ins from bvh_ins.extra[0..8].
    out.phi_tmax = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[2]);
    out.phi_ox = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[3]);
    out.phi_oy = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[4]);
    out.phi_oz = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[5]);
    out.phi_dx = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[6]);
    out.phi_dy = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[7]);
    out.phi_dz = trace_to_hdr_phi(m, out.hdr, bvh_ins.extra[8]);
    if (!out.phi_tmax || !out.phi_ox || !out.phi_oy || !out.phi_oz || !out.phi_dx || !out.phi_dy || !out.phi_dz) {
        return {RayQueryRejectReason::MissingRayHeaderPhis, {}};
    }

    ValueId phi_bvh_base = 0, cur_node_root = 0;
    {
        const ValueId bvh_exec = bvh_ins.args[0];
        const ValueId raw_nlo = strip_cast(m, bvh_ins.extra[0]);
        const ValueId nlo = peel_lane_select_new(m, bvh_ins.extra[0], bvh_exec);
        const bool peeled_nlo_ls = (nlo != raw_nlo);
        if (nlo && nlo < m.insts.size() && m.insts[nlo].op == Op::Extract && m.insts[nlo].sub == 0) {
            const ValueId addc = m.insts[nlo].args[0];
            if (addc && addc < m.insts.size() && m.insts[addc].op == Op::IAddCarry) {
                // Verify low/high 64-bit address carry consistency against bvh_ins.extra[1] on active lanes.
                auto carry_matches_addc = [&](ValueId carry_v) -> bool {
                    carry_v = strip_cast(m, carry_v);
                    if (!carry_v || carry_v >= m.insts.size())
                        return false;
                    const IrInst& ci = m.insts[carry_v];
                    if (ci.op == Op::Extract && ci.sub == 1 && ci.args[0] == addc)
                        return true;
                    if (ci.op == Op::LAnd) {
                        for (int s = 0; s < 2; ++s) {
                            const ValueId ex = strip_cast(m, ci.args[s]);
                            const ValueId gd = ci.args[1 - s];
                            if (ex && ex < m.insts.size() && m.insts[ex].op == Op::Extract && m.insts[ex].sub == 1 &&
                                m.insts[ex].args[0] == addc && b1_implies(m, bvh_exec, gd))
                                return true;
                        }
                    }
                    return false;
                };
                const ValueId nhi = peel_lane_select_new(m, bvh_ins.extra[1], bvh_exec);
                bool hi_carry_ok = !peeled_nlo_ls;
                ValueId matched_coci = 0;
                if (nhi && nhi < m.insts.size() && m.insts[nhi].op == Op::Extract && m.insts[nhi].sub == 0) {
                    const ValueId coci = m.insts[nhi].args[0];
                    if (coci && coci < m.insts.size() && m.insts[coci].op == Op::IAddCoCi) {
                        matched_coci = coci;
                        hi_carry_ok = carry_matches_addc(m.insts[coci].args[2]);
                    }
                }
                if (hi_carry_ok) {
                    for (int k = 0; k < 2 && !phi_bvh_base; ++k) {
                        const ValueId term = peel_lane_select_new(m, m.insts[addc].args[k], bvh_exec);
                        if (term && term < m.insts.size() && m.insts[term].op == Op::Lo32) {
                            const ValueId shl5 = strip_cast(m, m.insts[term].args[0]);
                            if (shl5 && shl5 < m.insts.size() && m.insts[shl5].op == Op::IShl64) {
                                if (peeled_nlo_ls) {
                                    // Confirm high word sums Hi32(shl5) with 0 + carry from addc.
                                    bool hi_shl5_ok = false;
                                    if (matched_coci) {
                                        for (int s = 0; s < 2; ++s) {
                                            const ValueId hterm =
                                                peel_lane_select_new(m, m.insts[matched_coci].args[s], bvh_exec);
                                            const ValueId zterm =
                                                peel_lane_select_new(m, m.insts[matched_coci].args[1 - s], bvh_exec);
                                            if (hterm && hterm < m.insts.size() && m.insts[hterm].op == Op::Hi32 &&
                                                strip_cast(m, m.insts[hterm].args[0]) == shl5 &&
                                                is_const_zero_peeled(m, zterm))
                                                hi_shl5_ok = true;
                                        }
                                    }
                                    if (!hi_shl5_ok)
                                        continue;
                                }
                                const ValueId pk = strip_cast(m, m.insts[shl5].args[0]);
                                if (pk && pk < m.insts.size() && m.insts[pk].op == Op::Pack64) {
                                    phi_bvh_base = trace_to_hdr_phi(m, out.hdr, m.insts[pk].args[0]);
                                    cur_node_root = strip_cast(m, m.insts[addc].args[1 - k]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (!phi_bvh_base) {
        return {RayQueryRejectReason::MissingBvhBasePhi, {}};
    }
    const ValueId bvh_base_init = phi_incoming(m.insts[phi_bvh_base], out.pre);
    if (!match_tlas_base_shr8(m, bvh_base_init, out.entry_exec, out.tlas_d0, out.tlas_d1)) {
        return {RayQueryRejectReason::UnrecognizedTlasBaseExpr, {}};
    }
    find_tlas_shr8_pair(m, users, bvh_base_init, out.entry_exec, out.tlas_shr8_lo, out.tlas_shr8_hi);

    // Cross-check TLAS rootNodePtr load.
    bool saw_root_load = false;
    auto scan_root_load = [&](BlockId blk) {
        for (ValueId id : m.blocks[blk].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::GlobalLoad || ins.sub != 1)
                continue;
            const ValueId lo = peel_lane_select_new(m, ins.args[0]);
            const ValueId hi = peel_lane_select_new(m, ins.args[1]);
            if (lo && lo < m.insts.size() && m.insts[lo].op == Op::IOr && hi && hi < m.insts.size() &&
                m.insts[hi].op == Op::IAnd) {
                uint32_t off48 = 0, hi_mask = 0;
                const bool ok48 = (get_const_u32(m, m.insts[lo].args[1], off48) && off48 == 48u) ||
                                  (get_const_u32(m, m.insts[lo].args[0], off48) && off48 == 48u);
                const bool okhi = (get_const_u32(m, m.insts[hi].args[1], hi_mask) && hi_mask == 0xffu &&
                                   strip_cast(m, m.insts[hi].args[0]) == out.tlas_d1) ||
                                  (get_const_u32(m, m.insts[hi].args[0], hi_mask) && hi_mask == 0xffu &&
                                   strip_cast(m, m.insts[hi].args[1]) == out.tlas_d1);
                if (ok48 && okhi) {
                    saw_root_load = true;
                    out.tlas_root_load = id;
                }
            }
        }
    };
    scan_root_load(out.pre);
    if (!saw_root_load) {
        // Keep the deepest (closest) dominating TLAS+0x30 load in RPO rather than breaking on the first.
        for (BlockId b : m.rpo) {
            if (b != out.pre && !m.blocks[b].dead && g.dominates(b, out.pre))
                scan_root_load(b);
        }
    }
    if (!saw_root_load) {
        return {RayQueryRejectReason::NoPreheaderTlasRootLoad, {}};
    }

    // 5. Prove instance mask, face-cull factor, and triangle hit acceptance semantics.
    if (!find_instance_mask(m, out.loop_body, def_blk, inst_gload, out.mask_ssa, out.const_mask, out.dynamic_mask)) {
        return {RayQueryRejectReason::UnrecognizedInstanceMask, {}};
    }
    if (!find_cull_factor(m, out.loop_body, def_blk, inst_gload, out.cull_factor)) {
        return {RayQueryRejectReason::UnrecognizedCullFactor, {}};
    }

    std::string tri_err;
    if (cand_only_ops.empty() && match_tri_hit_block(m, out.loop_body, def_blk, out.hdr, bvh_id, out.phi_tmax,
                                                     cur_node_root, out.tri_info, tri_err)) {
        out.is_cand_mode = false;
    } else if (allow_canonical_leak_plug && cand_only_ops.empty() && out.cull_factor == 0 &&
               match_leak_plug_tri_region(m, out.loop_body, def_blk, out.hdr, bvh_id, out.phi_tmax, cur_node_root,
                                          out.tri_info, out.leak_plug_min_t_on_front, out.leak_plug_phi_min_t,
                                          tri_err)) {
        out.is_cand_mode = false;
        out.is_leak_plug_mode = true;
    } else {
        std::string cand_err;
        if (match_cand_test_region(m, out.loop_body, def_blk, users, out.hdr, out.pre, out.latch, out.entry_exec,
                                   bvh_id, out.phi_tmax, cur_node_root, out.tlas_d0, out.tlas_d1, cand_only_ops,
                                   out.cand_info, cand_err, extra_post_meta_dead, paired_safe_phis,
                                   proven_rq_min_t_phis, proven_rq_argmin_phis, allow_pos_fetch, proven_rq_counter_phis,
                                   nullptr, UINT32_MAX, UINT32_MAX, 0, UINT32_MAX, nullptr, nullptr, dbg)) {
            out.is_cand_mode = true;
            out.tri_info.tri_blk = out.cand_info.tri_blk;
            out.tri_info.phi_hit_tri = out.cand_info.phi_hit_tri;
            out.tri_info.phi_hit_inst = out.cand_info.phi_hit_inst;
            out.tri_info.phi_tmax = out.cand_info.phi_tmax;
            out.tri_info.tmin_val = out.cand_info.tmin_val;
            out.tri_info.phi_bary_u = out.cand_info.phi_bary_u;
            out.tri_info.phi_bary_v = out.cand_info.phi_bary_v;
            out.tri_info.phi_front_word = out.cand_info.phi_front_word;
            out.tri_info.terminate_on_first = out.cand_info.terminate_on_first;
        } else {
            return {RayQueryRejectReason::UnmatchedTriOrCandRegion,
                    cand_only_ops.empty() ? (tri_err + "/" + cand_err) : cand_err};
        }
    }

    for (ValueId hphi : {out.tri_info.phi_hit_tri, out.tri_info.phi_hit_inst}) {
        if (!hphi)
            continue;
        const ValueId hit_init = phi_incoming(m.insts[hphi], out.pre);
        uint32_t h0 = 1;
        const ValueId h_active = peel_lane_select_new(m, hit_init, out.entry_exec);
        if (!get_const_u32(m, h_active, h0) || h0 != 0u) {
            return {RayQueryRejectReason::HitPhiNotZeroInit, {}};
        }
    }

    out.exit_hit_tri = phi_incoming(m.insts[out.tri_info.phi_hit_tri], out.latch);
    out.exit_hit_inst = out.tri_info.phi_hit_inst ? phi_incoming(m.insts[out.tri_info.phi_hit_inst], out.latch) : 0;

    out.ray_flags = out.is_cand_mode ? 0u : kRayFlagOpaque;
    if (out.tri_info.terminate_on_first)
        out.ray_flags |= kRayFlagTerminateOnFirstHit;
    if (out.cull_factor < 0)
        out.ray_flags |= kRayFlagCullFrontFacing;
    else if (out.cull_factor > 0)
        out.ray_flags |= kRayFlagCullBackFacing;
    return {RayQueryRejectReason::Ok, {}};
}

// Verify Step 6 (ALL escaping live-outs of `site.loop_body`), given `meta_dead` (plus optional `extra_dead`).
RayQueryRejectReason verify_site_escapes(const IrModule& m, const std::vector<BlockId>& def_blk,
                                         const std::vector<std::vector<ValueId>>& users, AnalyzedSite& site,
                                         const std::unordered_set<ValueId>& combined_dead, TraceLog dbg) {
    site.escapes.clear();
    RayQueryRejectReason esc_err = RayQueryRejectReason::Ok;
    site.need_full_rq = site.need_full_rq || !site.meta_reps.empty();

    std::unordered_map<ValueId, size_t> accum_exit_map;
    if (site.is_cand_mode) {
        for (size_t ai = 0; ai < site.cand_info.extra_accums.size(); ++ai) {
            accum_exit_map[site.cand_info.extra_accums[ai].loop_exit_val] = ai;
            accum_exit_map[strip_cast(m, site.cand_info.extra_accums[ai].loop_exit_val)] = ai;
        }
    }

    for (BlockId b : site.loop_body) {
        auto check_def = [&](ValueId id) {
            if (id >= m.insts.size() || (m.insts[id].flags & IF_Dead))
                return;
            bool has_out_use = false;
            for (ValueId u : users[id]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                    continue;
                if (def_blk[u] == UINT32_MAX || !site.loop_body.count(def_blk[u])) {
                    if (!combined_dead.count(u)) {
                        has_out_use = true;
                        break;
                    }
                }
            }
            if (!has_out_use) {
                bool has_meta_use = false;
                for (ValueId u : users[id])
                    if (combined_dead.count(u))
                        has_meta_use = true;
                if (!has_meta_use)
                    return;
            }

            const ValueId base_id = strip_cast(m, id);
            const ValueId hphi = hdr_phi_for_exit_val(m, site.hdr, site.latch, base_id);
            if (hphi && (hphi == site.tri_info.phi_hit_tri || hphi == site.tri_info.phi_hit_inst)) {
                ValueId fail_u = 0;
                if (!only_zero_tested(m, users, id, site.entry_exec, site.loop_body, def_blk, &combined_dead,
                                      &fail_u)) {
                    if (dbg)
                        dbg.printf("[rayquery]   hit_node %%%u failed only_zero_tested at %%%u(%s@bb%u)\n", id, fail_u,
                                   fail_u ? op_name(m.insts[fail_u].op) : "none", fail_u ? def_blk[fail_u] : 0u);
                    esc_err = RayQueryRejectReason::HitNodeBitsObservedOutsideLoop;
                    return;
                }
                site.escapes.push_back({id, EscapingUse::Kind::HitFlag, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (hphi && hphi == site.tri_info.phi_tmax) {
                site.escapes.push_back({id, EscapingUse::Kind::HitT, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (hphi && hphi == site.tri_info.phi_bary_u) {
                site.need_full_rq = true;
                site.escapes.push_back({id, EscapingUse::Kind::BaryU, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (hphi && hphi == site.tri_info.phi_bary_v) {
                site.need_full_rq = true;
                site.escapes.push_back({id, EscapingUse::Kind::BaryV, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (hphi && hphi == site.tri_info.phi_front_word) {
                site.need_full_rq = true;
                site.escapes.push_back({id, EscapingUse::Kind::FrontWord, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (site.is_leak_plug_mode && hphi && hphi == site.leak_plug_phi_min_t) {
                site.escapes.push_back({id, EscapingUse::Kind::LeakPlugMinT, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (hphi && is_iter_timeout_val(m, users, base_id, phi_incoming(m.insts[hphi], site.pre), site.entry_exec,
                                            site.hdr, site.loop_body, def_blk, &combined_dead)) {
                site.escapes.push_back({id, EscapingUse::Kind::IterTimeoutZero, phi_incoming(m.insts[hphi], site.pre)});
                return;
            }
            if (site.is_cand_mode) {
                auto ait = accum_exit_map.find(id);
                if (ait == accum_exit_map.end())
                    ait = accum_exit_map.find(base_id);
                if (ait != accum_exit_map.end()) {
                    const auto& acc = site.cand_info.extra_accums[ait->second];
                    if (acc.dead_on_active) {
                        site.escapes.push_back({id, EscapingUse::Kind::InactiveFallback, acc.init_val, ait->second});
                    } else {
                        site.escapes.push_back({id, EscapingUse::Kind::ExtraAccum, acc.init_val, ait->second});
                    }
                    return;
                }
            }
            if (hphi) {
                const ValueId init_v = phi_incoming(m.insts[hphi], site.pre);
                if (init_v && is_inactive_fallback_only(m, users, id, init_v, site.entry_exec, site.loop_body, def_blk,
                                                        &combined_dead, dbg)) {
                    site.escapes.push_back({id, EscapingUse::Kind::InactiveFallback, init_v});
                    return;
                }
            }
            if (dbg) {
                std::string line;
                appendf(line, "[rayquery]   escaping %%%u (hphi=%%%u) users:", id, hphi);
                for (ValueId u : users[id]) {
                    if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) &&
                        (def_blk[u] == UINT32_MAX || !site.loop_body.count(def_blk[u])))
                        appendf(line, " %%%u(%s@bb%u%s)", u, op_name(m.insts[u].op), def_blk[u],
                                combined_dead.count(u) ? ",mdead" : "");
                }
                line.push_back('\n');
                dbg.write(line);
            }
            esc_err = RayQueryRejectReason::UnprovenEscapingLiveOut;
        };
        for (ValueId pid : m.blocks[b].phis) {
            check_def(pid);
            if (esc_err != RayQueryRejectReason::Ok)
                return esc_err;
        }
        for (ValueId id : m.blocks[b].body) {
            check_def(id);
            if (esc_err != RayQueryRejectReason::Ok)
                return esc_err;
        }
    }
    if (site.is_leak_plug_mode && site.need_full_rq)
        return RayQueryRejectReason::UnprovenEscapingLiveOut;
    return RayQueryRejectReason::Ok;
}

// Side-effect-free paired-site analysis: discovers and proves an upstream Site A + downstream Site B
// sharing a post-loop metadata merge block M, returning an immutable PairedSitePlan without mutating IR.
bool plan_paired_site(const IrModule& m, const Cfg& g, const std::vector<BlockId>& def_blk,
                      const std::vector<std::vector<ValueId>>& users, const AnalyzedSite& siteB_in,
                      const std::vector<std::pair<BlockId, ValueId>>& sites, size_t si,
                      const std::unordered_set<ValueId>& consumed_sites, TraceLog dbg, PairedSitePlan& out_plan,
                      const std::unordered_set<ValueId>* proven_rq_min_t_phis,
                      const std::unordered_set<ValueId>* proven_rq_argmin_phis, bool allow_pos_fetch,
                      const std::unordered_set<ValueId>* proven_rq_counter_phis) {
    if (!siteB_in.exit_hit_inst)
        return false;

    BlockId merge_blk = UINT32_MAX;
    BlockId b_arm_pred = UINT32_MAX;
    if (m.blocks[siteB_in.exit_blk].succs.size() == 1 &&
        !siteB_in.loop_body.count(m.blocks[siteB_in.exit_blk].succs[0])) {
        merge_blk = m.blocks[siteB_in.exit_blk].succs[0];
        b_arm_pred = siteB_in.exit_blk;
    } else {
        merge_blk = siteB_in.exit_blk;
        b_arm_pred = siteB_in.exit_src;
    }

    auto find_merge_phi = [&](ValueId b_val, ValueId& out_other) -> ValueId {
        for (ValueId pid : m.blocks[merge_blk].phis) {
            const IrInst& pi = m.insts[pid];
            if (pi.flags & IF_Dead)
                continue;
            if (phi_incoming(pi, b_arm_pred) != b_val)
                continue;
            ValueId other = 0;
            bool same = true;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                if (BlockId(pi.extra[k + 1]) == b_arm_pred)
                    continue;
                if (!other)
                    other = pi.extra[k];
                else if (other != pi.extra[k]) {
                    same = false;
                    break;
                }
            }
            if (same && other && other != b_val) {
                out_other = other;
                return pid;
            }
        }
        return 0;
    };

    ValueId a_hit_tri = 0, a_hit_inst = 0;
    const bool seq_merge_ok =
        (siteB_in.tlas_shr8_lo != 0 && siteB_in.tlas_shr8_hi != 0 && merge_blk != UINT32_MAX &&
         merge_blk < m.blocks.size() && !m.blocks[merge_blk].dead && m.blocks[merge_blk].preds.size() >= 2);
    const ValueId m_tri = seq_merge_ok ? find_merge_phi(siteB_in.exit_hit_tri, a_hit_tri) : 0;
    const ValueId m_inst = seq_merge_ok ? find_merge_phi(siteB_in.exit_hit_inst, a_hit_inst) : 0;

    if (m_tri && m_inst && b1_implies_eq_zero(m, siteB_in.entry_exec, a_hit_tri))
        for (size_t ai = si + 1; ai < sites.size(); ++ai) {
            const auto [a_blk, a_id] = sites[ai];
            if (consumed_sites.count(a_id) || m.blocks[a_blk].dead || (m.insts[a_id].flags & IF_Dead))
                continue;
            BlockId a_hdr = UINT32_MAX;
            std::unordered_set<BlockId> a_loop;
            if (!find_innermost_loop(m, g, a_blk, a_hdr, a_loop))
                continue;
            if (a_hit_tri >= def_blk.size() || !a_loop.count(def_blk[a_hit_tri]))
                continue;

            ValueId m_tlas_lo = 0, m_tlas_hi = 0;
            for (ValueId pid : m.blocks[merge_blk].phis) {
                const IrInst& pi = m.insts[pid];
                if (pi.flags & IF_Dead)
                    continue;
                const ValueId bv = peel_lane_select_new(m, phi_incoming(pi, b_arm_pred));
                if (bv == siteB_in.tlas_shr8_lo)
                    m_tlas_lo = pid;
                else if (bv == siteB_in.tlas_shr8_hi)
                    m_tlas_hi = pid;
            }
            if (!m_tlas_lo || !m_tlas_hi)
                break;

            std::unordered_set<BlockId> both_loops = siteB_in.loop_body;
            both_loops.insert(a_loop.begin(), a_loop.end());
            std::vector<BlockId> outside_both;
            for (BlockId b : m.rpo)
                if (!m.blocks[b].dead && !both_loops.count(b))
                    outside_both.push_back(b);
            std::vector<Bvh4MetaReplacement> shared_reps;
            const bool allow_o2w = siteB_in.is_cand_mode;
            const bool allow_pos = siteB_in.is_cand_mode && allow_pos_fetch;
            match_bvh4_metadata_loads(m, users, outside_both, m_tlas_lo, m_tlas_hi, m_inst, m_tri, shared_reps, nullptr,
                                      nullptr, nullptr, allow_o2w, allow_pos);
            if (shared_reps.empty())
                break;
            std::vector<std::pair<ValueId, ValueId>> shared_ls_bypass;
            const std::unordered_set<ValueId> shared_dead =
                compute_meta_dead_set(m, users, shared_reps, both_loops, def_blk, shared_ls_bypass);
            if (dbg) {
                dbg.printf("[rayquery]   paired merge bb%u (B=bb%u, A=bb%u): %zu shared meta (%zu dead, %zu bypass)\n",
                           merge_blk, siteB_in.hdr, a_hdr, shared_reps.size(), shared_dead.size(),
                           shared_ls_bypass.size());
            }

            AnalyzedSite siteB = siteB_in;
            std::unordered_set<ValueId> b_dead = siteB.meta_dead;
            b_dead.insert(shared_dead.begin(), shared_dead.end());
            if (verify_site_escapes(m, def_blk, users, siteB, b_dead, dbg) != RayQueryRejectReason::Ok)
                break;

            std::unordered_set<ValueId> paired_safe_phis;
            if (siteB.is_cand_mode) {
                for (const auto& acc : siteB.cand_info.extra_accums)
                    paired_safe_phis.insert(acc.hdr_phi);
            }
            std::unordered_set<ValueId> a_ignore_dead = shared_dead;
            for (BlockId kb : siteB.loop_body) {
                if (siteB.is_cand_mode && siteB.cand_info.non_opaque_region.count(kb))
                    continue;
                for (ValueId pid : m.blocks[kb].phis)
                    if (!paired_safe_phis.count(pid))
                        a_ignore_dead.insert(pid);
                for (ValueId id : m.blocks[kb].body)
                    a_ignore_dead.insert(id);
            }
            if (siteB.is_cand_mode) {
                a_ignore_dead.insert(siteB.cand_info.dead_commit_insts.begin(),
                                     siteB.cand_info.dead_commit_insts.end());
                a_ignore_dead.insert(siteB.cand_info.cand_meta_dead.begin(), siteB.cand_info.cand_meta_dead.end());
            }

            AnalyzedSite siteA;
            const CoreAnalysisResult a_core = analyze_site_core(
                m, g, a_blk, a_id, def_blk, users, siteA, &a_ignore_dead, &paired_safe_phis, false,
                proven_rq_min_t_phis, proven_rq_argmin_phis, allow_pos_fetch, proven_rq_counter_phis, dbg);
            if (!a_core.ok()) {
                if (dbg)
                    dbg.printf("[rayquery]   paired Site A hdr=bb%u core reject: %s\n", a_hdr,
                               a_core.detail.empty() ? rayquery_reject_name(a_core.reason) : a_core.detail.c_str());
                break;
            }
            if (siteA.exit_hit_tri != a_hit_tri || siteA.exit_hit_inst != a_hit_inst)
                break;

            bool dom_ok = g.dominates(siteA.exit_blk, siteB.pre);
            for (BlockId p : m.blocks[merge_blk].preds) {
                if (p < m.blocks.size() && !m.blocks[p].dead && p != b_arm_pred && !g.dominates(siteA.exit_blk, p))
                    dom_ok = false;
            }
            if (!dom_ok)
                break;

            bool tlas_a_ok = (siteA.tlas_shr8_lo != 0 && siteA.tlas_shr8_hi != 0);
            if (tlas_a_ok) {
                for (size_t k = 0; k + 1 < m.insts[m_tlas_lo].extra.size(); k += 2) {
                    if (BlockId(m.insts[m_tlas_lo].extra[k + 1]) == b_arm_pred)
                        continue;
                    if (peel_lane_select_new(m, m.insts[m_tlas_lo].extra[k]) != siteA.tlas_shr8_lo)
                        tlas_a_ok = false;
                }
                for (size_t k = 0; k + 1 < m.insts[m_tlas_hi].extra.size(); k += 2) {
                    if (BlockId(m.insts[m_tlas_hi].extra[k + 1]) == b_arm_pred)
                        continue;
                    if (peel_lane_select_new(m, m.insts[m_tlas_hi].extra[k]) != siteA.tlas_shr8_hi)
                        tlas_a_ok = false;
                }
            }
            if (!tlas_a_ok)
                break;

            const RayQueryRejectReason a_esc = verify_site_escapes(m, def_blk, users, siteA, a_ignore_dead, dbg);
            if (a_esc != RayQueryRejectReason::Ok) {
                if (dbg)
                    dbg.printf("[rayquery]   paired Site A hdr=bb%u esc reject: %s\n", a_hdr,
                               rayquery_reject_name(a_esc));
                break;
            }

            siteB.need_full_rq = true;
            siteA.need_full_rq = true;
            out_plan.b_exits_direct_to_M = (siteB.exit_blk == merge_blk);
            out_plan.siteA = std::move(siteA);
            out_plan.siteB = std::move(siteB);
            out_plan.merge_blk = merge_blk;
            out_plan.b_arm_pred = b_arm_pred;
            out_plan.shared_reps = std::move(shared_reps);
            out_plan.shared_ls_bypass = std::move(shared_ls_bypass);
            out_plan.shared_dead = std::move(shared_dead);
            out_plan.both_loops = std::move(both_loops);
            return true;
        }

    // Disjoint-branch pairing fallback: Site A and Site B are mutually exclusive branches merging at a 2-predecessor
    // block M where M merges `(hit_tri, inst_addr_lo, inst_addr_hi)` (or `(hit_tri, hit_inst, tlas_lo, tlas_hi)`)
    // into shared post-loop BVH4 metadata loads (e.g. shared PrimitiveIndex load after per-branch metadata).
    if (siteB_in.exit_hit_tri && siteB_in.exit_hit_inst) {
        std::unordered_set<BlockId> cand_merges;
        for (ValueId u : users[siteB_in.exit_hit_tri]) {
            if (u < m.insts.size() && !(m.insts[u].flags & IF_Dead) && m.insts[u].op == Op::Phi &&
                m.insts[u].extra.size() == 4 && def_blk[u] != UINT32_MAX && !siteB_in.loop_body.count(def_blk[u])) {
                cand_merges.insert(def_blk[u]);
            }
        }
        if (dbg && !cand_merges.empty())
            dbg.printf("[rayquery]   disjoint-branch cand_merges=%zu for B=bb%u(exit=bb%u,tri=%%%u)\n",
                       cand_merges.size(), siteB_in.hdr, siteB_in.exit_blk, siteB_in.exit_hit_tri);
        for (BlockId M : cand_merges) {
            if (M >= m.blocks.size() || m.blocks[M].dead || m.blocks[M].preds.size() != 2)
                continue;
            // Find `m_tri` Phi in M with one arm == siteB_in.exit_hit_tri.
            ValueId dj_m_tri = 0, dj_a_tri = 0;
            BlockId dj_b_pred = UINT32_MAX, dj_a_pred = UINT32_MAX;
            for (ValueId pid : m.blocks[M].phis) {
                const IrInst& pi = m.insts[pid];
                if ((pi.flags & IF_Dead) || pi.extra.size() != 4)
                    continue;
                if (pi.extra[0] == siteB_in.exit_hit_tri && pi.extra[2] != siteB_in.exit_hit_tri) {
                    dj_m_tri = pid;
                    dj_b_pred = BlockId(pi.extra[1]);
                    dj_a_tri = pi.extra[2];
                    dj_a_pred = BlockId(pi.extra[3]);
                    break;
                }
                if (pi.extra[2] == siteB_in.exit_hit_tri && pi.extra[0] != siteB_in.exit_hit_tri) {
                    dj_m_tri = pid;
                    dj_b_pred = BlockId(pi.extra[3]);
                    dj_a_tri = pi.extra[0];
                    dj_a_pred = BlockId(pi.extra[1]);
                    break;
                }
            }
            if (!dj_m_tri || !dj_a_tri || dj_b_pred == UINT32_MAX || dj_a_pred == UINT32_MAX)
                continue;
            if (!g.dominates(siteB_in.exit_blk, dj_b_pred))
                continue;

            for (size_t ai = si + 1; ai < sites.size(); ++ai) {
                const auto [a_blk, a_id] = sites[ai];
                if (consumed_sites.count(a_id) || m.blocks[a_blk].dead || (m.insts[a_id].flags & IF_Dead) ||
                    m.insts[a_id].sub != 1)
                    continue;
                BlockId a_hdr = UINT32_MAX;
                std::unordered_set<BlockId> a_loop;
                if (!find_innermost_loop(m, g, a_blk, a_hdr, a_loop))
                    continue;
                if (dj_a_tri >= def_blk.size() || !a_loop.count(def_blk[dj_a_tri]))
                    continue;
                if (g.dominates(a_hdr, siteB_in.pre) || g.dominates(siteB_in.hdr, a_hdr))
                    continue;

                AnalyzedSite siteA;
                const CoreAnalysisResult a_core = analyze_site_core(
                    m, g, a_blk, a_id, def_blk, users, siteA, nullptr, nullptr, false, proven_rq_min_t_phis,
                    proven_rq_argmin_phis, allow_pos_fetch, proven_rq_counter_phis, dbg);
                if (!a_core.ok() || siteA.exit_hit_tri != dj_a_tri || !siteA.exit_hit_inst)
                    continue;
                if (!g.dominates(siteA.exit_blk, dj_a_pred))
                    continue;
                if (g.dominates(siteA.exit_blk, siteB_in.pre) || g.dominates(siteB_in.exit_blk, siteA.pre))
                    continue;

                // Match sibling `(m_inst_lo, m_inst_hi)` Phis in M whose B-arm is `inst_addr(siteB)` (off==0) and
                // whose A-arm is `inst_addr(siteA)` (off==0).
                ValueId m_inst_lo = 0, m_inst_hi = 0;
                for (ValueId lo_p : m.blocks[M].phis) {
                    if (m.insts[lo_p].flags & IF_Dead)
                        continue;
                    const ValueId b_lo = phi_incoming(m.insts[lo_p], dj_b_pred);
                    const ValueId a_lo = phi_incoming(m.insts[lo_p], dj_a_pred);
                    if (!b_lo || !a_lo)
                        continue;
                    for (ValueId hi_p : m.blocks[M].phis) {
                        if (hi_p == lo_p || (m.insts[hi_p].flags & IF_Dead))
                            continue;
                        const ValueId b_hi = phi_incoming(m.insts[hi_p], dj_b_pred);
                        const ValueId a_hi = phi_incoming(m.insts[hi_p], dj_a_pred);
                        if (!b_hi || !a_hi)
                            continue;
                        uint32_t off_b = 99, off_a = 99;
                        if (match_inst_addr(m, b_lo, b_hi, siteB_in.tlas_d0, siteB_in.tlas_d1, siteB_in.exit_hit_inst,
                                            off_b, 0) &&
                            off_b == 0u &&
                            match_inst_addr(m, a_lo, a_hi, siteA.tlas_d0, siteA.tlas_d1, siteA.exit_hit_inst, off_a,
                                            0) &&
                            off_a == 0u) {
                            m_inst_lo = lo_p;
                            m_inst_hi = hi_p;
                            break;
                        }
                    }
                    if (m_inst_lo)
                        break;
                }
                if (!m_inst_lo || !m_inst_hi)
                    continue;

                std::unordered_set<BlockId> both_loops = siteB_in.loop_body;
                both_loops.insert(a_loop.begin(), a_loop.end());
                std::vector<BlockId> outside_both;
                for (BlockId b : m.rpo)
                    if (!m.blocks[b].dead && !both_loops.count(b))
                        outside_both.push_back(b);

                std::vector<Bvh4MetaReplacement> shared_reps;
                const bool allow_o2w = siteB_in.is_cand_mode && siteA.is_cand_mode;
                const bool allow_pos = allow_o2w && allow_pos_fetch;
                match_bvh4_metadata_loads(m, users, outside_both, 0, 0, 0, dj_m_tri, shared_reps, nullptr, nullptr,
                                          nullptr, allow_o2w, allow_pos, m_inst_lo, m_inst_hi);
                if (shared_reps.empty())
                    continue;
                std::vector<std::pair<ValueId, ValueId>> shared_ls_bypass;
                const std::unordered_set<ValueId> shared_dead =
                    compute_meta_dead_set(m, users, shared_reps, both_loops, def_blk, shared_ls_bypass);
                if (dbg) {
                    dbg.printf("[rayquery]   disjoint-branch merge bb%u (B=bb%u@pred=bb%u, A=bb%u@pred=bb%u): "
                               "%zu shared meta (%zu dead, %zu bypass)\n",
                               M, siteB_in.hdr, dj_b_pred, a_hdr, dj_a_pred, shared_reps.size(), shared_dead.size(),
                               shared_ls_bypass.size());
                }

                // Recompute per-branch meta_dead with `shared_dead` ignored so branch inst_addr LaneSelects die too.
                AnalyzedSite siteB = siteB_in;
                siteB.meta_ls_bypass.clear();
                siteB.meta_dead = compute_meta_dead_set(m, users, siteB.meta_reps, siteB.loop_body, def_blk,
                                                        siteB.meta_ls_bypass, false, &shared_dead);
                std::unordered_set<ValueId> b_dead = siteB.meta_dead;
                b_dead.insert(shared_dead.begin(), shared_dead.end());
                if (verify_site_escapes(m, def_blk, users, siteB, b_dead, dbg) != RayQueryRejectReason::Ok)
                    continue;

                std::vector<BlockId> outside_a;
                for (BlockId b : m.rpo)
                    if (!m.blocks[b].dead && !siteA.loop_body.count(b))
                        outside_a.push_back(b);
                match_bvh4_metadata_loads(m, users, outside_a, siteA.tlas_d0, siteA.tlas_d1, siteA.exit_hit_inst,
                                          siteA.exit_hit_tri, siteA.meta_reps, nullptr, nullptr, nullptr,
                                          siteA.is_cand_mode, siteA.is_cand_mode && allow_pos_fetch);
                siteA.meta_dead = compute_meta_dead_set(m, users, siteA.meta_reps, siteA.loop_body, def_blk,
                                                        siteA.meta_ls_bypass, false, &shared_dead);
                std::unordered_set<ValueId> a_dead = siteA.meta_dead;
                a_dead.insert(shared_dead.begin(), shared_dead.end());
                if (verify_site_escapes(m, def_blk, users, siteA, a_dead, dbg) != RayQueryRejectReason::Ok)
                    continue;

                siteB.need_full_rq = true;
                siteA.need_full_rq = true;
                out_plan.is_disjoint_branch = true;
                out_plan.a_exits_direct_to_M = (siteA.exit_blk == M);
                out_plan.b_exits_direct_to_M = (siteB.exit_blk == M);
                out_plan.a_arm_pred = dj_a_pred;
                out_plan.b_arm_pred = dj_b_pred;
                out_plan.siteA = std::move(siteA);
                out_plan.siteB = std::move(siteB);
                out_plan.merge_blk = M;
                out_plan.shared_reps = std::move(shared_reps);
                out_plan.shared_ls_bypass = std::move(shared_ls_bypass);
                out_plan.shared_dead = std::move(shared_dead);
                out_plan.both_loops = std::move(both_loops);
                return true;
            }
        }
    }
    return false;
}

} // namespace xlat::ir::rq_detail
