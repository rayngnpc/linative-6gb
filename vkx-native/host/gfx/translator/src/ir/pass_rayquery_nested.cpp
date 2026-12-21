// Two-level nested bvh32 (TLAS + inner BLAS) traversal analyzer for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Two-level nested bvh32 (image_bvh_intersect_ray, sub==0) TLAS + inner BLAS traversal recognizer.
// Matches DXC/AMD wave-coherent TLAS outer loop + strictly nested per-lane BLAS inner loop with opaque
// or non-opaque candidate-test triangle intersection, multi-exit trampolines to a unique post-loop merge block,
// optional post-loop BVH4 metadata loads, and pure escaping outputs.
CoreAnalysisResult analyze_nested_bvh32_site(
    const IrModule& m, const Cfg& g, BlockId bvh_blk, ValueId bvh_id, const std::vector<BlockId>& def_blk,
    const std::vector<std::vector<ValueId>>& users, AnalyzedSite& out, TraceLog dbg, bool allow_pos_fetch,
    const std::unordered_set<ValueId>* extra_post_meta_dead, bool probe_only, bool allow_canonical_leak_plug,
    const std::unordered_set<ValueId>* proven_rq_min_t_phis, const std::unordered_set<ValueId>* proven_rq_argmin_phis,
    const std::unordered_set<ValueId>* proven_rq_counter_phis) {
    (void)allow_canonical_leak_plug;
    out = AnalyzedSite{};
    const IrInst& init_bvh = m.insts[bvh_id];
    if (init_bvh.sub != 0 || init_bvh.extra.size() != 15)
        return {RayQueryRejectReason::Bvh32NotBvh64, {}};

    // 1. Collect all natural loops containing `bvh_blk`, sorted innermost -> outermost.
    std::vector<std::pair<BlockId, std::unordered_set<BlockId>>> containing;
    find_containing_loops(m, g, bvh_blk, containing);
    if (containing.empty())
        return {RayQueryRejectReason::Bvh32NotBvh64, {}};

    // Locate outer TLAS loop `L_tlas` and inner BLAS loop `L_blas` containing the two bvh32 ops.
    BlockId tlas_hdr = UINT32_MAX, blas_hdr = UINT32_MAX;
    std::unordered_set<BlockId> L_tlas, L_blas;
    BlockId tlas_bvh_blk = UINT32_MAX, blas_bvh_blk = UINT32_MAX;
    ValueId tlas_bvh_id = 0, blas_bvh_id = 0;

    auto find_nested_pair_in_outer = [&](BlockId oh, const std::unordered_set<BlockId>& obody) -> bool {
        std::vector<std::pair<BlockId, ValueId>> bvhs;
        for (BlockId b : obody) {
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::BvhIntersect) {
                    if (ins.sub != 0 || ins.extra.size() != 15)
                        return false;
                    bvhs.push_back({b, id});
                }
            }
        }
        if (bvhs.size() != 2)
            return false;
        // Exactly one must reside in a strictly nested inner loop `L_blas`, and the other in `obody \ L_blas`.
        for (int k = 0; k < 2; ++k) {
            BlockId ih = UINT32_MAX;
            std::unordered_set<BlockId> ibody;
            if (!find_innermost_loop(m, g, bvhs[k].first, ih, ibody))
                continue;
            if (ih == oh || ibody.size() >= obody.size())
                continue;
            bool subset = true;
            for (BlockId ib : ibody)
                if (!obody.count(ib)) {
                    subset = false;
                    break;
                }
            if (!subset || ibody.count(bvhs[1 - k].first))
                continue;
            tlas_hdr = oh;
            L_tlas = obody;
            tlas_bvh_blk = bvhs[1 - k].first;
            tlas_bvh_id = bvhs[1 - k].second;
            blas_hdr = ih;
            L_blas = std::move(ibody);
            blas_bvh_blk = bvhs[k].first;
            blas_bvh_id = bvhs[k].second;
            return true;
        }
        return false;
    };

    for (const auto& [lh, lbody] : containing) {
        if (find_nested_pair_in_outer(lh, lbody))
            break;
    }
    if (!tlas_bvh_id || !blas_bvh_id)
        return {RayQueryRejectReason::Bvh32NotBvh64, {}};

    out.is_nested_bvh32 = true;
    out.bvh_blk = tlas_bvh_blk;
    out.bvh_id = tlas_bvh_id;
    out.blas_bvh_id = blas_bvh_id;
    out.hdr = tlas_hdr;
    out.blas_hdr = blas_hdr;
    out.loop_body = L_tlas;

    // 2. Verify single preheader / single entry of L_tlas and L_blas, and collect unique post-loop merge `exit_blk`.
    uint32_t n_pre = 0;
    std::vector<BlockId> tlas_latches;
    for (BlockId p : m.blocks[tlas_hdr].preds) {
        if (p >= m.blocks.size() || m.blocks[p].dead)
            continue;
        if (L_tlas.count(p)) {
            tlas_latches.push_back(p);
        } else {
            out.pre = p;
            n_pre++;
        }
    }
    if (n_pre != 1 || tlas_latches.empty())
        return {RayQueryRejectReason::NonSimpleHeaderPreds, "bvh32_non_simple_tlas_preds"};

    for (BlockId b : L_tlas) {
        if (b == tlas_hdr)
            continue;
        for (BlockId p : m.blocks[b].preds) {
            if (p < m.blocks.size() && !m.blocks[p].dead && !L_tlas.count(p))
                return {RayQueryRejectReason::MultipleLoopEntries, "bvh32_multi_entry"};
        }
    }

    BlockId blas_pre = UINT32_MAX;
    uint32_t n_blas_pre = 0;
    for (BlockId p : m.blocks[blas_hdr].preds) {
        if (p >= m.blocks.size() || m.blocks[p].dead)
            continue;
        if (!L_blas.count(p)) {
            blas_pre = p;
            n_blas_pre++;
        }
    }
    if (n_blas_pre != 1 || blas_pre == UINT32_MAX || !L_tlas.count(blas_pre))
        return {RayQueryRejectReason::NonSimpleHeaderPreds, "bvh32_non_simple_blas_preds"};

    // Follow exit edges through pure empty trampoline blocks to a unique post-loop merge `exit_blk`.
    auto is_empty_trampoline = [&](BlockId b) -> bool {
        if (b >= m.blocks.size() || m.blocks[b].dead || L_tlas.count(b))
            return false;
        const IrBlock& B = m.blocks[b];
        if (!B.phis.empty() || B.succs.size() != 1)
            return false;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                return false;
        return B.term && !(m.insts[B.term].flags & IF_Dead) && m.insts[B.term].op == Op::Branch;
    };
    BlockId exit_blk = UINT32_MAX;
    for (BlockId b : L_tlas) {
        for (BlockId s : m.blocks[b].succs) {
            if (s >= m.blocks.size() || m.blocks[s].dead || L_tlas.count(s))
                continue;
            BlockId prev = b;
            BlockId cur = s;
            std::vector<BlockId> chain;
            for (int hop = 0; hop < 8 && is_empty_trampoline(cur); ++hop) {
                chain.push_back(cur);
                prev = cur;
                cur = m.blocks[cur].succs[0];
            }
            if (cur >= m.blocks.size() || m.blocks[cur].dead || L_tlas.count(cur))
                return {RayQueryRejectReason::MultipleLoopExits, "bvh32_bad_exit_target"};
            if (exit_blk == UINT32_MAX)
                exit_blk = cur;
            else if (exit_blk != cur)
                return {RayQueryRejectReason::MultipleLoopExits, "bvh32_multiple_exit_merges"};
            out.exit_arm_preds.insert(prev);
            for (BlockId tb : chain)
                out.exit_trampolines.insert(tb);
        }
    }
    if (exit_blk == UINT32_MAX || out.exit_arm_preds.empty())
        return {RayQueryRejectReason::MultipleLoopExits, "bvh32_no_exit"};
    // Verify no trampoline block has a non-loop, non-trampoline live predecessor.
    for (BlockId tb : out.exit_trampolines) {
        for (BlockId p : m.blocks[tb].preds) {
            if (p < m.blocks.size() && !m.blocks[p].dead && !L_tlas.count(p) && !out.exit_trampolines.count(p))
                return {RayQueryRejectReason::MultipleLoopExits, "bvh32_trampoline_ext_pred"};
        }
    }
    out.exit_blk = exit_blk;

    // 3. Purity check on L_tlas (no external stores or hard barriers/calls; read-only I/O ops are collected and
    //    must reside strictly inside a proven single-entry/single-exit non-opaque candidate-test region in L_blas).
    std::vector<ValueId> tlas_sloads4;
    std::vector<std::pair<BlockId, ValueId>> cand_only_ops;
    for (BlockId b : L_tlas) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::BufStore:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
            case Op::GlobalStore:
            case Op::GlobalAtomic:
            case Op::ImgStore:
            case Op::ImgAtomic:
            case Op::Export:
                return {RayQueryRejectReason::ExternalStoreInLoop, "bvh32_store_in_loop"};
            case Op::Barrier:
            case Op::SendMsg:
            case Op::Call:
            case Op::Return:
                return {RayQueryRejectReason::BarrierOrIoInLoop, "bvh32_barrier_in_loop"};
            case Op::ImgSample:
            case Op::ImgLoad:
            case Op::ImgGetResinfo:
            case Op::BufLoad:
            case Op::BufLoadFmt:
            case Op::SBufferLoad:
            case Op::UboLoad:
            case Op::WorkgroupAny:
                cand_only_ops.push_back({b, id});
                break;
            case Op::LdsAtomic:
                if (ins.sub != 10)
                    return {RayQueryRejectReason::NonSwapLdsAtomicInLoop, "bvh32_lds_atomic"};
                break;
            case Op::SLoad:
                if (ins.sub == 4 && !L_blas.count(b))
                    tlas_sloads4.push_back(id);
                break;
            default:
                break;
            }
        }
    }
    if (tlas_sloads4.empty())
        return {RayQueryRejectReason::NoInstanceGlobalLoad4, "bvh32_no_inst_sload4"};

    // 4. Recover `entry_exec` (unique loop-invariant B1 leaf of `bvh_tlas.args[0]` dominating `tlas_hdr`).
    const IrInst& tlas_bvh = m.insts[tlas_bvh_id];
    {
        std::vector<ValueId> work{tlas_bvh.args[0]};
        std::unordered_set<ValueId> vis;
        std::unordered_set<ValueId> ext_leaves;
        for (int steps = 0; !work.empty() && steps < 32; ++steps) {
            const ValueId cur = work.back();
            work.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const BlockId db = def_blk[cur];
            if (db != UINT32_MAX && !L_tlas.count(db) && g.dominates(db, tlas_hdr)) {
                bool cb = false;
                if (!m.is_const_bool(cur, cb))
                    ext_leaves.insert(cur);
                continue;
            }
            const IrInst& ci = m.insts[cur];
            if (ci.op == Op::Copy) {
                work.push_back(ci.args[0]);
            } else if (ci.op == Op::LAnd) {
                work.push_back(ci.args[0]);
                work.push_back(ci.args[1]);
            } else if (ci.op == Op::Select) {
                bool cb = false;
                if (m.is_const_bool(ci.args[2], cb) && !cb)
                    work.push_back(ci.args[1]);
                else if (m.is_const_bool(ci.args[1], cb) && !cb)
                    work.push_back(ci.args[2]);
            }
        }
        if (ext_leaves.size() == 1)
            out.entry_exec = *ext_leaves.begin();
    }
    if (!out.entry_exec)
        return {RayQueryRejectReason::NoHeaderExecPhi, "bvh32_no_entry_exec"};

    // 5. Recover TLAS VA (d0, d1) from `bvh_tlas.extra[11]` and verify preheader/dom `sload.1(tlas_va | 0x30)`.
    auto peel_to_tlas_shr8 = [&](ValueId v) -> ValueId {
        for (int d = 0; d < 12 && v && v < m.insts.size(); ++d) {
            v = strip_cast(m, v);
            const IrInst& vi = m.insts[v];
            if (vi.op == Op::Lo32)
                return v;
            if (vi.op == Op::Phi && def_blk[v] == tlas_hdr) {
                v = phi_incoming(vi, out.pre);
                continue;
            }
            if (vi.op == Op::ReadLane || vi.op == Op::ReadFirstLane) {
                v = vi.args[0];
                continue;
            }
            if (vi.op == Op::LaneSelect && vi.args[0] == out.entry_exec) {
                v = vi.args[1];
                continue;
            }
            break;
        }
        return 0;
    };
    const ValueId tlas_shr8 = peel_to_tlas_shr8(tlas_bvh.extra[11]);
    if (!tlas_shr8 || !match_tlas_base_shr8(m, tlas_shr8, out.entry_exec, out.tlas_d0, out.tlas_d1))
        return {RayQueryRejectReason::UnrecognizedTlasBaseExpr, "bvh32_bad_tlas_va"};
    find_tlas_shr8_pair(m, users, tlas_shr8, out.entry_exec, out.tlas_shr8_lo, out.tlas_shr8_hi);

    // Pick the closest (deepest in RPO) dominating SLoad.1(tlas_va | 0x30) for out.pre: when an earlier
    // trace on the same TLAS dominates out.pre, breaking on the first dominator would alias onto the
    // earlier trace's guard load and leave this trace's own TLAS+0x30 load uneliminated.
    bool saw_root_load = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead || !g.dominates(b, out.pre))
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::SLoad || ins.sub != 1)
                continue;
            const ValueId lo = strip_cast(m, ins.args[0]);
            if (!lo || lo >= m.insts.size() || m.insts[lo].op != Op::IOr)
                continue;
            uint32_t off48 = 0;
            ValueId base_lo = 0;
            if (get_const_u32(m, m.insts[lo].args[1], off48) && off48 == 48u)
                base_lo = strip_cast(m, m.insts[lo].args[0]);
            else if (get_const_u32(m, m.insts[lo].args[0], off48) && off48 == 48u)
                base_lo = strip_cast(m, m.insts[lo].args[1]);
            if (!base_lo || base_lo >= m.insts.size() || m.insts[base_lo].op != Op::Lo32)
                continue;
            const ValueId shl8 = strip_cast(m, m.insts[base_lo].args[0]);
            uint32_t sh = 0;
            if (!shl8 || shl8 >= m.insts.size() || m.insts[shl8].op != Op::IShl64 ||
                !get_const_u32(m, m.insts[shl8].args[1], sh) || sh != 8u)
                continue;
            const ValueId pk = strip_cast(m, m.insts[shl8].args[0]);
            if (!pk || pk >= m.insts.size() || m.insts[pk].op != Op::Pack64)
                continue;
            if (peel_to_tlas_shr8(m.insts[pk].args[0]) == tlas_shr8) {
                saw_root_load = true;
                out.tlas_root_load = id;
            }
        }
    }
    if (!saw_root_load)
        return {RayQueryRejectReason::NoPreheaderTlasRootLoad, "bvh32_no_tlas_root_sload"};

    // 6. Recover ray origin, direction, and initial tmax from `bvh_tlas.extra[1..7]`.
    auto resolve_ray_in = [&](ValueId v, ValueId* out_phi = nullptr) -> ValueId {
        v = strip_cast(m, v);
        if (!v || v >= m.insts.size())
            return 0;
        const BlockId db = def_blk[v];
        if (db != UINT32_MAX && L_tlas.count(db)) {
            const ValueId hp = trace_to_hdr_phi(m, tlas_hdr, v);
            if (!hp)
                return 0;
            if (out_phi)
                *out_phi = hp;
            return peel_lane_select_new(m, phi_incoming(m.insts[hp], out.pre), out.entry_exec);
        }
        if (db == UINT32_MAX || g.dominates(db, out.pre))
            return peel_lane_select_new(m, v, out.entry_exec);
        return 0;
    };
    out.ray_tmax = resolve_ray_in(tlas_bvh.extra[1], &out.phi_tmax);
    out.ray_ox = resolve_ray_in(tlas_bvh.extra[2]);
    out.ray_oy = resolve_ray_in(tlas_bvh.extra[3]);
    out.ray_oz = resolve_ray_in(tlas_bvh.extra[4]);
    out.ray_dx = resolve_ray_in(tlas_bvh.extra[5]);
    out.ray_dy = resolve_ray_in(tlas_bvh.extra[6]);
    out.ray_dz = resolve_ray_in(tlas_bvh.extra[7]);
    if (!out.phi_tmax || !out.ray_tmax || !out.ray_ox || !out.ray_oy || !out.ray_oz || !out.ray_dx || !out.ray_dy ||
        !out.ray_dz)
        return {RayQueryRejectReason::MissingRayHeaderPhis, "bvh32_missing_ray_inputs"};

    // 7. Match instance mask and face-cull factor on TLAS instance `sload.4`(s).
    //    Large shaders may reload the same TLAS instance node address across SGPR spills (`sl_mask` and `sl_cull`
    //    having identical base address operands `(args[0], args[1])`), so match across same-address pairs as well.
    bool matched_inst = false;
    auto same_sload_addr = [&](ValueId a, ValueId b) -> bool {
        if (a == b)
            return true;
        const IrInst& ia = m.insts[a];
        const IrInst& ib = m.insts[b];
        return strip_cast(m, ia.args[0]) == strip_cast(m, ib.args[0]) &&
               strip_cast(m, ia.args[1]) == strip_cast(m, ib.args[1]) && ia.imm == ib.imm;
    };
    for (ValueId sl_m : tlas_sloads4) {
        ValueId mssa = 0;
        uint32_t cm = 0;
        bool dyn = false;
        if (!find_instance_mask(m, L_tlas, def_blk, sl_m, mssa, cm, dyn))
            continue;
        for (ValueId sl_c : tlas_sloads4) {
            if (!same_sload_addr(sl_m, sl_c))
                continue;
            int32_t cf = 0;
            ValueId drf = 0;
            if (find_cull_factor(m, L_tlas, def_blk, sl_c, cf, &drf, &g, out.pre, tlas_hdr, out.entry_exec)) {
                out.mask_ssa = mssa;
                out.const_mask = cm;
                out.dynamic_mask = dyn;
                out.cull_factor = cf;
                out.dyn_ray_flags = drf;
                matched_inst = true;
                break;
            }
        }
        if (matched_inst)
            break;
    }
    if (!matched_inst) {
        if (dbg) {
            std::string line;
            appendf(line, "[rayquery]   bvh32_no_mask_or_cull hdr=bb%u sloads4=%zu:", tlas_hdr, tlas_sloads4.size());
            for (ValueId sl : tlas_sloads4) {
                ValueId mssa = 0;
                uint32_t cm = 0;
                bool dyn = false;
                int32_t cf = 0;
                const bool hm = find_instance_mask(m, L_tlas, def_blk, sl, mssa, cm, dyn);
                const bool hc = find_cull_factor(m, L_tlas, def_blk, sl, cf);
                appendf(line, " [%%%u@bb%u a0=%%%u a1=%%%u imm=%llu mask=%d(0x%x) cull=%d(%d)]", sl, def_blk[sl],
                        m.insts[sl].args[0], m.insts[sl].args[1], (unsigned long long)m.insts[sl].imm, int(hm), cm,
                        int(hc), cf);
            }
            line.push_back('\n');
            dbg.write(line);
        }
        return {RayQueryRejectReason::UnrecognizedInstanceMask, "bvh32_no_mask_or_cull"};
    }

    // 8. Match inner BLAS triangle hit acceptance block:
    //    - Path A (opaque-only, `cand_only_ops.empty()`): non-branching `tri_blk` with `Select` or `LaneSelect`
    //      updates for `tmax`, `hit_tri`, optional `hit_inst`, `bary_u`, `bary_v`, `front_word`, and terminate flag.
    //    - Path B (non-opaque candidate test): branching `tri_blk -> cand_hdr -> non_opaque_region -> commit_merge`
    //      matched via shared `match_cand_test_region` on `L_blas` inside `L_tlas`.
    const IrInst& blas_bvh = m.insts[blas_bvh_id];
    const ValueId phi_tmax_blas = trace_to_hdr_phi(m, blas_hdr, blas_bvh.extra[1]);
    if (!phi_tmax_blas || trace_to_hdr_phi(m, tlas_hdr, phi_incoming(m.insts[phi_tmax_blas], blas_pre)) != out.phi_tmax)
        return {RayQueryRejectReason::UnmatchedTriOrCandRegion, "bvh32_blas_tmax_mismatch"};

    auto from_blas_chan = [&](ValueId v, uint32_t chan) -> bool {
        std::vector<ValueId> w{v};
        std::unordered_set<ValueId> vis;
        for (int steps = 0; !w.empty() && steps < 32; ++steps) {
            ValueId cur = strip_cast(m, w.back());
            w.pop_back();
            if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
                continue;
            const IrInst& ins = m.insts[cur];
            if (ins.op == Op::Extract && ins.args[0] == blas_bvh_id && ins.sub == chan)
                return true;
            if (ins.op == Op::LaneSelect) {
                w.push_back(ins.args[1]);
                w.push_back(ins.args[2]);
            } else if (ins.op == Op::Phi && def_blk[cur] != UINT32_MAX && L_blas.count(def_blk[cur]) &&
                       def_blk[cur] != blas_hdr) {
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    w.push_back(ins.extra[k]);
            }
        }
        return false;
    };

    ValueId phi_hit_tri_tlas = 0, phi_hit_inst_tlas = 0;
    ValueId phi_bary_u_tlas = 0, phi_bary_v_tlas = 0, phi_front_word_tlas = 0;
    ValueId tmin_ssa = 0;
    bool terminate_on_first = false;
    bool matched_opaque = false;
    std::string opq_err;

    if (cand_only_ops.empty()) {
        ValueId t_f32 = 0, rcp_det_core = 0;
        BlockId tri_blk = UINT32_MAX;
        for (BlockId b : L_blas) {
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || (ins.op != Op::FMulLegacy && ins.op != Op::FMul))
                    continue;
                for (int side = 0; side < 2; ++side) {
                    const ValueId a = peel_lane_select_new(m, ins.args[side]);
                    const ValueId c = peel_lane_select_new(m, ins.args[1 - side]);
                    if (a && a < m.insts.size() && m.insts[a].op == Op::FRcp && from_blas_chan(m.insts[a].args[0], 1) &&
                        from_blas_chan(c, 0)) {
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
        if (t_f32 && tri_blk != UINT32_MAX && m.blocks[tri_blk].succs.size() == 1) {
            ValueId accept_cond = 0;
            bool accept_is_ls = false;
            for (ValueId id : m.blocks[tri_blk].body) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || (ins.op != Op::Select && ins.op != Op::LaneSelect))
                    continue;
                if (peel_lane_select_new(m, ins.args[1]) == t_f32 &&
                    trace_to_hdr_phi(m, blas_hdr, ins.args[2]) == phi_tmax_blas) {
                    accept_cond = ins.args[0];
                    accept_is_ls = (ins.op == Op::LaneSelect);
                    break;
                }
            }
            if (accept_cond) {
                std::vector<ValueId> leaves;
                {
                    std::vector<ValueId> w{accept_cond};
                    std::unordered_set<ValueId> v;
                    for (int s = 0; !w.empty() && s < 24; ++s) {
                        const ValueId c = w.back();
                        w.pop_back();
                        if (!c || c >= m.insts.size() || !v.insert(c).second)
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
                }
                bool saw_tmin = false, saw_tmax = false, saw_cull = false;
                for (ValueId lf : leaves) {
                    if (!lf || lf >= m.insts.size())
                        continue;
                    const IrInst& ci = m.insts[lf];
                    if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LE) &&
                        peel_lane_select_new(m, ci.args[1]) == t_f32) {
                        uint32_t z = 1;
                        if (get_const_f32_bits(m, ci.args[0], z) && z == 0u) {
                            saw_tmin = true;
                            tmin_ssa = 0;
                        } else {
                            const ValueId tv = strip_cast(m, ci.args[0]);
                            if (tv && (def_blk[tv] == UINT32_MAX ||
                                       (!L_tlas.count(def_blk[tv]) && g.dominates(def_blk[tv], out.pre)))) {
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
                            if (tv && (def_blk[tv] == UINT32_MAX ||
                                       (!L_tlas.count(def_blk[tv]) && g.dominates(def_blk[tv], out.pre)))) {
                                saw_tmin = true;
                                tmin_ssa = tv;
                            }
                        }
                    } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_LT) &&
                               peel_lane_select_new(m, ci.args[0]) == t_f32 &&
                               trace_to_hdr_phi(m, blas_hdr, ci.args[1]) == phi_tmax_blas) {
                        saw_tmax = true;
                    } else if (ci.op == Op::FCmp && ci.sub == uint32_t(CmpPred::FL_GT) &&
                               peel_lane_select_new(m, ci.args[1]) == t_f32 &&
                               trace_to_hdr_phi(m, blas_hdr, ci.args[0]) == phi_tmax_blas) {
                        saw_tmax = true;
                    } else if (ci.op == Op::ICmp && ci.sub == (16u | uint32_t(CmpPred::LT))) {
                        uint32_t m1 = 0;
                        const ValueId prod = peel_lane_select_new(m, ci.args[1]);
                        if (get_const_u32(m, ci.args[0], m1) && m1 == 0xffffffffu && prod && prod < m.insts.size() &&
                            m.insts[prod].op == Op::IMul24S) {
                            const ValueId p0 = strip_cast(m, m.insts[prod].args[0]);
                            if (p0 && p0 < m.insts.size() && m.insts[p0].op == Op::IBfeS &&
                                from_blas_chan(m.insts[p0].args[0], 1))
                                saw_cull = true;
                        }
                    }
                }
                if (saw_tmin && saw_tmax && saw_cull) {
                    auto is_bary_mul = [&](ValueId v, uint32_t chan) -> bool {
                        v = peel_lane_select_new(m, v);
                        if (!v || v >= m.insts.size())
                            return false;
                        const IrInst& ins = m.insts[v];
                        if (ins.op != Op::FMulLegacy && ins.op != Op::FMul)
                            return false;
                        for (int s = 0; s < 2; ++s)
                            if (peel_lane_select_new(m, ins.args[s]) == rcp_det_core &&
                                from_blas_chan(ins.args[1 - s], chan))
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
                            !get_const_u32(m, peel_lane_select_new(m, m.insts[sel].args[2]), c_ff) || c_fe != 0xfeu ||
                            c_ff != 0xffu)
                            return false;
                        const ValueId cmp = unwrap_exec_land(m, m.insts[sel].args[0]);
                        if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::FCmp ||
                            m.insts[cmp].sub != uint32_t(CmpPred::FL_LT))
                            return false;
                        uint32_t z = 1;
                        return get_const_f32_bits(m, m.insts[cmp].args[0], z) && z == 0u &&
                               peel_lane_select_new(m, m.insts[cmp].args[1]) == rcp_det_core;
                    };

                    bool ok_phis = true;
                    std::vector<std::pair<ValueId, ValueId>> hit_node_phis;
                    for (ValueId id : m.blocks[tri_blk].body) {
                        const IrInst& ins = m.insts[id];
                        if ((ins.flags & IF_Dead) || ins.args[0] != accept_cond)
                            continue;
                        if (accept_is_ls ? (ins.op != Op::LaneSelect) : (ins.op != Op::Select))
                            continue;
                        if (trace_to_hdr_phi(m, blas_hdr, ins.args[2]) == phi_tmax_blas)
                            continue;
                        uint32_t c1 = 99, c2 = 99;
                        const bool c1_ok = get_const_u32(m, ins.args[1], c1) || get_const_f32_bits(m, ins.args[1], c1);
                        const bool c2_ok = get_const_u32(m, ins.args[2], c2) || get_const_f32_bits(m, ins.args[2], c2);
                        if (c1_ok && c2_ok && c1 == 0u && c2 != 0u) {
                            terminate_on_first = true;
                            continue;
                        }
                        const ValueId ph_blas = trace_to_hdr_phi(m, blas_hdr, ins.args[2]);
                        if (!ph_blas)
                            continue;
                        const ValueId ph_tlas = trace_to_hdr_phi(m, tlas_hdr, phi_incoming(m.insts[ph_blas], blas_pre));
                        if (!ph_tlas)
                            continue;
                        if (is_bary_mul(ins.args[1], 2)) {
                            phi_bary_u_tlas = ph_tlas;
                        } else if (is_bary_mul(ins.args[1], 3)) {
                            phi_bary_v_tlas = ph_tlas;
                        } else if (is_front_word(ins.args[1])) {
                            phi_front_word_tlas = ph_tlas;
                        } else {
                            hit_node_phis.push_back({ph_tlas, ins.args[1]});
                        }
                    }
                    if (hit_node_phis.size() == 1) {
                        phi_hit_tri_tlas = hit_node_phis[0].first;
                    } else if (hit_node_phis.size() == 2) {
                        for (auto [ph_t, nv] : hit_node_phis) {
                            const ValueId pv = peel_lane_select_new(m, nv);
                            const BlockId db = (pv < def_blk.size()) ? def_blk[pv] : UINT32_MAX;
                            if (db != UINT32_MAX && L_blas.count(db))
                                phi_hit_tri_tlas = ph_t;
                            else if (db != UINT32_MAX && L_tlas.count(db))
                                phi_hit_inst_tlas = ph_t;
                        }
                        if (!phi_hit_tri_tlas || !phi_hit_inst_tlas || phi_hit_tri_tlas == phi_hit_inst_tlas)
                            ok_phis = false;
                    } else {
                        ok_phis = false;
                    }
                    if (ok_phis && phi_hit_tri_tlas) {
                        matched_opaque = true;
                        out.is_cand_mode = false;
                        out.tri_info.tri_blk = tri_blk;
                        out.tri_info.phi_hit_tri = phi_hit_tri_tlas;
                        out.tri_info.phi_hit_inst = phi_hit_inst_tlas;
                        out.tri_info.phi_tmax = out.phi_tmax;
                        out.tri_info.tmin_val = tmin_ssa;
                        out.tri_info.phi_bary_u = phi_bary_u_tlas;
                        out.tri_info.phi_bary_v = phi_bary_v_tlas;
                        out.tri_info.phi_front_word = phi_front_word_tlas;
                        out.tri_info.terminate_on_first = terminate_on_first;
                    } else {
                        opq_err = "bvh32_no_hit_tri_phi";
                    }
                } else {
                    opq_err = "bvh32_accept_pred_mismatch";
                }
            } else {
                opq_err = "bvh32_no_accept_select";
            }
        } else {
            opq_err = "bvh32_no_tri_blk";
        }
    }

    if (!matched_opaque) {
        std::string cand_err;
        if (match_cand_test_region(m, L_blas, def_blk, users, blas_hdr, out.pre, UINT32_MAX, out.entry_exec,
                                   blas_bvh_id, phi_tmax_blas, tlas_bvh.extra[0], out.tlas_d0, out.tlas_d1,
                                   cand_only_ops, out.cand_info, cand_err, extra_post_meta_dead, nullptr,
                                   proven_rq_min_t_phis, proven_rq_argmin_phis, allow_pos_fetch, proven_rq_counter_phis,
                                   &L_tlas, tlas_hdr, blas_pre, out.phi_tmax, exit_blk, &out.exit_arm_preds,
                                   &tlas_latches, dbg)) {
            out.is_cand_mode = true;
            phi_hit_tri_tlas = out.cand_info.phi_hit_tri;
            phi_hit_inst_tlas = out.cand_info.phi_hit_inst;
            phi_bary_u_tlas = out.cand_info.phi_bary_u;
            phi_bary_v_tlas = out.cand_info.phi_bary_v;
            phi_front_word_tlas = out.cand_info.phi_front_word;
            terminate_on_first = out.cand_info.terminate_on_first;
            out.tri_info.tri_blk = out.cand_info.tri_blk;
            out.tri_info.phi_hit_tri = phi_hit_tri_tlas;
            out.tri_info.phi_hit_inst = phi_hit_inst_tlas;
            out.tri_info.phi_tmax = out.phi_tmax;
            out.tri_info.tmin_val = out.cand_info.tmin_val;
            out.tri_info.phi_bary_u = phi_bary_u_tlas;
            out.tri_info.phi_bary_v = phi_bary_v_tlas;
            out.tri_info.phi_front_word = phi_front_word_tlas;
            out.tri_info.terminate_on_first = terminate_on_first;
        } else if (allow_canonical_leak_plug && cand_only_ops.empty() && out.cull_factor == 0) {
            TriHitInfo lp_tri;
            bool lp_min_on_front = false;
            ValueId lp_phi_min_blas = 0;
            std::string lp_err;
            if (!match_leak_plug_tri_region(m, L_blas, def_blk, blas_hdr, blas_bvh_id, phi_tmax_blas, tlas_bvh.extra[0],
                                            lp_tri, lp_min_on_front, lp_phi_min_blas, lp_err, &L_tlas)) {
                return {RayQueryRejectReason::UnmatchedTriOrCandRegion, opq_err + "/" + cand_err + "/" + lp_err};
            }
            auto lift_blas_phi = [&](ValueId p_blas) -> ValueId {
                if (!p_blas)
                    return 0;
                return trace_to_hdr_phi(m, tlas_hdr, phi_incoming(m.insts[p_blas], blas_pre));
            };
            phi_hit_tri_tlas = lift_blas_phi(lp_tri.phi_hit_tri);
            phi_hit_inst_tlas = lift_blas_phi(lp_tri.phi_hit_inst);
            const ValueId phi_min_t_tlas = lift_blas_phi(lp_phi_min_blas);
            if (!phi_hit_tri_tlas || !phi_min_t_tlas || phi_min_t_tlas == out.phi_tmax ||
                phi_min_t_tlas == phi_hit_tri_tlas || phi_min_t_tlas == phi_hit_inst_tlas) {
                return {RayQueryRejectReason::UnmatchedTriOrCandRegion, "bvh32_lp_lift_phi_failed"};
            }
            out.is_cand_mode = false;
            out.is_leak_plug_mode = true;
            out.leak_plug_min_t_on_front = lp_min_on_front;
            out.leak_plug_phi_min_t = phi_min_t_tlas;
            terminate_on_first = false;
            out.tri_info.tri_blk = lp_tri.tri_blk;
            out.tri_info.phi_hit_tri = phi_hit_tri_tlas;
            out.tri_info.phi_hit_inst = phi_hit_inst_tlas;
            out.tri_info.phi_tmax = out.phi_tmax;
            out.tri_info.tmin_val = lp_tri.tmin_val;
            out.tri_info.phi_bary_u = 0;
            out.tri_info.phi_bary_v = 0;
            out.tri_info.phi_front_word = 0;
            out.tri_info.terminate_on_first = false;
        } else {
            return {RayQueryRejectReason::UnmatchedTriOrCandRegion,
                    cand_only_ops.empty() ? (opq_err + "/" + cand_err) : ("bvh32_" + cand_err)};
        }
    }

    for (ValueId hphi : {phi_hit_tri_tlas, phi_hit_inst_tlas}) {
        if (!hphi)
            continue;
        const ValueId hit_init = phi_incoming(m.insts[hphi], out.pre);
        uint32_t h0 = 1;
        const ValueId h_act = peel_lane_select_new(m, hit_init, out.entry_exec);
        if (!get_const_u32(m, h_act, h0) && !get_const_f32_bits(m, h_act, h0))
            return {RayQueryRejectReason::HitPhiNotZeroInit, "bvh32_hit_not_const_init"};
        if (h0 != 0u)
            return {RayQueryRejectReason::HitPhiNotZeroInit, "bvh32_hit_not_zero_init"};
    }

    // 9. Verify EVERY escaping live-out of L_tlas flows ONLY through `exit_blk` Phis and classify each Phi.
    for (BlockId b : L_tlas) {
        auto check_no_direct_escape = [&](ValueId id) -> bool {
            if (id >= m.insts.size() || (m.insts[id].flags & IF_Dead))
                return true;
            for (ValueId u : users[id]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                    continue;
                const BlockId ub = def_blk[u];
                if (ub != UINT32_MAX && L_tlas.count(ub))
                    continue;
                if (ub == exit_blk && m.insts[u].op == Op::Phi)
                    continue;
                if (dbg)
                    dbg.printf("[rayquery]   bvh32 direct escape %%%u -> %%%u(%s@bb%u)\n", id, u,
                               op_name(m.insts[u].op), ub);
                return false;
            }
            return true;
        };
        for (ValueId pid : m.blocks[b].phis)
            if (!check_no_direct_escape(pid))
                return {RayQueryRejectReason::UnprovenEscapingLiveOut, "bvh32_direct_escape"};
        for (ValueId id : m.blocks[b].body)
            if (!check_no_direct_escape(id))
                return {RayQueryRejectReason::UnprovenEscapingLiveOut, "bvh32_direct_escape"};
    }

    auto find_tlas_hdr_phi_for_arm = [&](ValueId v) -> ValueId {
        const ValueId bv = strip_cast(m, v);
        if (!bv || bv >= m.insts.size())
            return 0;
        if (def_blk[bv] == tlas_hdr && m.insts[bv].op == Op::Phi)
            return bv;
        for (ValueId pid : m.blocks[tlas_hdr].phis) {
            const IrInst& pi = m.insts[pid];
            if (pi.flags & IF_Dead)
                continue;
            for (BlockId lb : tlas_latches) {
                if (strip_cast(m, phi_incoming(pi, lb)) == bv)
                    return pid;
            }
        }
        return trace_to_hdr_phi(m, tlas_hdr, bv);
    };

    auto is_bvh32_iter_timeout_phi = [&](ValueId exit_phi, ValueId hphi,
                                         const std::unordered_set<ValueId>& eff_dead) -> bool {
        const ValueId init_v = phi_incoming(m.insts[hphi], out.pre);
        uint32_t z = 1;
        const ValueId init_act = peel_lane_select_new(m, init_v, out.entry_exec);
        if (!(get_const_u32(m, init_act, z) || get_const_f32_bits(m, init_act, z)) || z != 0u)
            return false;
        // Verify `hphi` is incremented by 1 inside L_tlas (peeling Copy/Bitcast/Phi/LaneSelect) and collect any
        // in-loop `max_iters` bound compared against the incremented counter.
        bool saw_inc = false;
        std::unordered_set<ValueId> in_loop_bounds;
        std::unordered_set<uint32_t> in_loop_const_bounds;
        {
            std::vector<ValueId> iw{hphi};
            std::unordered_set<ValueId> iv;
            for (int st = 0; !iw.empty() && st < 64; ++st) {
                const ValueId cur = iw.back();
                iw.pop_back();
                if (!iv.insert(cur).second)
                    continue;
                for (ValueId u : users[cur]) {
                    if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead))
                        continue;
                    if (def_blk[u] == UINT32_MAX || !L_tlas.count(def_blk[u]))
                        continue;
                    const IrInst& ui = m.insts[u];
                    if (ui.op == Op::Copy || ui.op == Op::Bitcast || ui.op == Op::Phi ||
                        (ui.op == Op::LaneSelect && (ui.args[1] == cur || ui.args[2] == cur))) {
                        iw.push_back(u);
                        continue;
                    }
                    if (ui.op == Op::IAdd) {
                        uint32_t c1 = 0;
                        if ((get_const_u32(m, ui.args[0], c1) && c1 == 1u) ||
                            (get_const_u32(m, ui.args[1], c1) && c1 == 1u)) {
                            saw_inc = true;
                            iw.push_back(u);
                        }
                    } else if (ui.op == Op::ICmp && !(ui.sub & 16u)) {
                        const ValueId raw_other = strip_cast(m, ui.args[0] == cur ? ui.args[1] : ui.args[0]);
                        const ValueId other = resolve_ray_in(raw_other);
                        for (ValueId cand_b : {raw_other, other}) {
                            if (cand_b && (def_blk[cand_b] == UINT32_MAX || !L_tlas.count(def_blk[cand_b]))) {
                                in_loop_bounds.insert(cand_b);
                                uint32_t cv = 0;
                                if (get_const_u32(m, cand_b, cv) && cv >= 16u) {
                                    in_loop_const_bounds.insert(cv);
                                    in_loop_const_bounds.insert(cv - 1u);
                                    in_loop_const_bounds.insert(cv + 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!saw_inc)
            return false;
        // Verify EVERY outside user of `exit_phi` (through Copy/Bitcast/Phi/zero-reset LaneSelect) is an unsigned
        // timeout threshold compare or a dead VGPR carryover.
        std::vector<std::pair<ValueId, ValueId>> uw{{exit_phi, 0}}; // (cur, ov_guard where cur is const 0)
        std::unordered_set<uint64_t> uv;
        bool saw_cmp = false;
        while (!uw.empty()) {
            const auto [cur, ov_g] = uw.back();
            uw.pop_back();
            if (!uv.insert((uint64_t(cur) << 32) | uint64_t(ov_g)).second)
                continue;
            for (ValueId u : users[cur]) {
                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || eff_dead.count(u))
                    continue;
                const IrInst& ui = m.insts[u];
                if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                    uw.push_back({u, ov_g});
                    continue;
                }
                if (ui.op == Op::ICmp && !(ui.sub & 16u)) {
                    const uint32_t pred = ui.sub & 7u;
                    if (pred == uint32_t(CmpPred::LT) || pred == uint32_t(CmpPred::LE) ||
                        pred == uint32_t(CmpPred::GT) || pred == uint32_t(CmpPred::GE)) {
                        const ValueId other = strip_cast(m, ui.args[0] == cur ? ui.args[1] : ui.args[0]);
                        uint32_t cv = 0;
                        const bool has_c = get_const_u32(m, other, cv);
                        if ((has_c && (cv >= 0xfff0u || in_loop_const_bounds.count(cv))) ||
                            in_loop_bounds.count(other)) {
                            saw_cmp = true;
                            continue;
                        }
                    }
                }
                if (ui.op == Op::LaneSelect && ui.args[1] == cur && ui.args[2] != cur && ov_g &&
                    (ui.args[0] == ov_g || b1_implies(m, ui.args[0], ov_g))) {
                    // On `ui.args[0]` lanes, `cur` was already overwritten with const 0 (never observes `exit_phi`).
                    continue;
                }
                if (ui.op == Op::LaneSelect && ui.args[2] == cur && ui.args[1] != cur) {
                    if (b1_implies(m, out.entry_exec, ui.args[0]) ||
                        inactive_lanes_unobserved(m, users, u, ui.args[0], eff_dead) ||
                        only_dead_vgpr_carryover(m, users, u, out.entry_exec, eff_dead, nullptr, nullptr, nullptr,
                                                 ui.args[0]))
                        continue;
                    uint32_t c0 = 1;
                    if (get_const_u32(m, peel_lane_select_new(m, ui.args[1], ui.args[0]), c0) && c0 == 0u) {
                        uw.push_back({u, ui.args[0]});
                        continue;
                    }
                }
                if (ui.op == Op::Phi) {
                    const ValueId dg = phi_diamond_overwrite_guard(m, u, cur);
                    if ((dg && b1_implies(m, out.entry_exec, dg)) ||
                        only_dead_vgpr_carryover(m, users, u, out.entry_exec, eff_dead, nullptr, nullptr, nullptr, dg))
                        continue;
                    uw.push_back({u, 0});
                    continue;
                }
                if (is_inactive_fallback_only(m, users, u, init_v, out.entry_exec, L_tlas, def_blk, &eff_dead) ||
                    only_dead_vgpr_carryover(m, users, u, out.entry_exec, eff_dead))
                    continue;
                return false;
            }
        }
        return saw_cmp;
    };

    // Pre-scan exit_blk Phis to locate `exit_hit_tri_phi` and `exit_hit_inst_phi`, then match post-loop BVH4
    // metadata loads (e.g. SbtOffset + GeometryIndex + CustomIndex + PrimitiveIndex + O2W + PositionFetch).
    ValueId exit_hit_tri_phi = 0, exit_hit_inst_phi = 0;
    for (ValueId pid : m.blocks[exit_blk].phis) {
        const IrInst& pi = m.insts[pid];
        if (pi.flags & IF_Dead)
            continue;
        ValueId common_hphi = 0;
        bool same_hphi = true, saw_arm = false;
        for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
            if (!out.exit_arm_preds.count(BlockId(pi.extra[k + 1])))
                continue;
            saw_arm = true;
            const ValueId hp = find_tlas_hdr_phi_for_arm(pi.extra[k]);
            if (!hp || (common_hphi && common_hphi != hp)) {
                same_hphi = false;
                break;
            }
            common_hphi = hp;
        }
        if (saw_arm && same_hphi) {
            if (common_hphi == phi_hit_tri_tlas)
                exit_hit_tri_phi = pid;
            else if (phi_hit_inst_tlas && common_hphi == phi_hit_inst_tlas)
                exit_hit_inst_phi = pid;
        }
    }
    if (exit_hit_tri_phi || exit_hit_inst_phi) {
        out.exit_hit_tri = exit_hit_tri_phi;
        out.exit_hit_inst = exit_hit_inst_phi;
        out.pre_hit_tri = phi_hit_tri_tlas ? phi_incoming(m.insts[phi_hit_tri_tlas], out.pre) : 0;
        out.pre_hit_inst = phi_hit_inst_tlas ? phi_incoming(m.insts[phi_hit_inst_tlas], out.pre) : 0;
        if (probe_only)
            return {RayQueryRejectReason::Ok, {}};
        std::vector<BlockId> outside_blocks;
        for (BlockId b : m.rpo)
            if (!m.blocks[b].dead && !L_tlas.count(b) && !out.exit_trampolines.count(b))
                outside_blocks.push_back(b);
        const bool allow_o2w = out.is_cand_mode;
        const bool allow_pos = out.is_cand_mode && allow_pos_fetch;
        match_bvh4_metadata_loads(m, users, outside_blocks, out.tlas_d0, out.tlas_d1, exit_hit_inst_phi,
                                  exit_hit_tri_phi, out.meta_reps, extra_post_meta_dead, nullptr, nullptr, allow_o2w,
                                  allow_pos);
        out.meta_dead = compute_meta_dead_set(m, users, out.meta_reps, L_tlas, def_blk, out.meta_ls_bypass, false,
                                              extra_post_meta_dead);
        if (dbg && !out.meta_reps.empty()) {
            dbg.printf("[rayquery]   bvh32 matched %zu post-loop metadata loads (%zu dead, %zu ls_bypass)\n",
                       out.meta_reps.size(), out.meta_dead.size(), out.meta_ls_bypass.size());
        }
    } else if (probe_only) {
        return {RayQueryRejectReason::Ok, {}};
    }
    std::unordered_set<ValueId> eff_meta_dead = out.meta_dead;
    if (extra_post_meta_dead)
        eff_meta_dead.insert(extra_post_meta_dead->begin(), extra_post_meta_dead->end());

    for (ValueId pid : m.blocks[exit_blk].phis) {
        const IrInst& pi = m.insts[pid];
        if (pi.flags & IF_Dead)
            continue;
        std::vector<ValueId> loop_arms;
        for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
            if (out.exit_arm_preds.count(BlockId(pi.extra[k + 1])))
                loop_arms.push_back(pi.extra[k]);
        }
        if (loop_arms.empty())
            continue;

        // Case A: all loop arms are the exact same value defined outside L_tlas (dominating `pre`).
        bool all_same_ext = true;
        const ValueId first_arm = loop_arms[0];
        if (first_arm >= def_blk.size() || (def_blk[first_arm] != UINT32_MAX && L_tlas.count(def_blk[first_arm])))
            all_same_ext = false;
        for (ValueId a : loop_arms)
            if (a != first_arm)
                all_same_ext = false;
        if (all_same_ext) {
            out.exit_phi_plans.push_back({pid, EscapingUse::Kind::InactiveFallback, first_arm, 0});
            continue;
        }

        // Case B: all loop arms map to the same header Phi of `tlas_hdr`.
        ValueId common_hphi = 0;
        bool same_hphi = true;
        for (ValueId a : loop_arms) {
            const ValueId hp = find_tlas_hdr_phi_for_arm(a);
            if (!hp) {
                same_hphi = false;
                break;
            }
            if (!common_hphi)
                common_hphi = hp;
            else if (common_hphi != hp) {
                same_hphi = false;
                break;
            }
        }
        if (same_hphi && common_hphi) {
            const ValueId init_v = phi_incoming(m.insts[common_hphi], out.pre);
            if (common_hphi == phi_hit_tri_tlas || (phi_hit_inst_tlas && common_hphi == phi_hit_inst_tlas)) {
                ValueId fail_u = 0;
                if (!only_zero_tested(m, users, pid, out.entry_exec, L_tlas, def_blk, &eff_meta_dead, &fail_u)) {
                    if (init_v && is_inactive_fallback_only(m, users, pid, init_v, out.entry_exec, L_tlas, def_blk,
                                                            &eff_meta_dead, dbg)) {
                        out.exit_phi_plans.push_back({pid, EscapingUse::Kind::InactiveFallback, init_v, 0});
                        continue;
                    }
                    if (dbg) {
                        std::string line;
                        appendf(line, "[rayquery]   bvh32 hit_phi %%%u failed only_zero_tested at %%%u(%s@bb%u):", pid,
                                fail_u, fail_u ? op_name(m.insts[fail_u].op) : "0", fail_u ? def_blk[fail_u] : 0);
                        std::vector<ValueId> fw{fail_u};
                        std::unordered_set<ValueId> fvis;
                        for (int s = 0; !fw.empty() && s < 24; ++s) {
                            const ValueId cur = fw.back();
                            fw.pop_back();
                            if (!cur || !fvis.insert(cur).second)
                                continue;
                            for (ValueId u : users[cur]) {
                                if (u >= m.insts.size() || (m.insts[u].flags & IF_Dead) || eff_meta_dead.count(u))
                                    continue;
                                if (m.insts[u].op == Op::GlobalLoad || m.insts[u].op == Op::SLoad ||
                                    m.insts[u].op == Op::BufLoad || m.insts[u].op == Op::Phi) {
                                    appendf(line, " ->%%%u(%s.%u@bb%u", u, op_name(m.insts[u].op), m.insts[u].sub,
                                            def_blk[u]);
                                    if (m.insts[u].op == Op::Phi) {
                                        line += " u:";
                                        for (ValueId pu : users[u])
                                            if (pu < m.insts.size() && !(m.insts[pu].flags & IF_Dead) &&
                                                !eff_meta_dead.count(pu))
                                                appendf(line, "%%%u(%s@bb%u),", pu, op_name(m.insts[pu].op),
                                                        def_blk[pu]);
                                    }
                                    line.push_back(')');
                                } else
                                    fw.push_back(u);
                            }
                        }
                        line.push_back('\n');
                        dbg.write(line);
                    }
                    return {RayQueryRejectReason::HitNodeBitsObservedOutsideLoop, "bvh32_hit_bits_observed"};
                }
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::HitFlag, init_v, 0});
                continue;
            }
            if (common_hphi == out.phi_tmax) {
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::HitT, init_v, 0});
                continue;
            }
            if (out.is_leak_plug_mode && common_hphi == out.leak_plug_phi_min_t) {
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::LeakPlugMinT, init_v, 0});
                continue;
            }
            if (phi_bary_u_tlas && common_hphi == phi_bary_u_tlas) {
                out.need_full_rq = true;
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::BaryU, init_v, 0});
                continue;
            }
            if (phi_bary_v_tlas && common_hphi == phi_bary_v_tlas) {
                out.need_full_rq = true;
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::BaryV, init_v, 0});
                continue;
            }
            if (phi_front_word_tlas && common_hphi == phi_front_word_tlas) {
                out.need_full_rq = true;
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::FrontWord, init_v, 0});
                continue;
            }
            if (is_bvh32_iter_timeout_phi(pid, common_hphi, eff_meta_dead)) {
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::IterTimeoutZero, init_v, 0});
                continue;
            }
            if (out.is_cand_mode) {
                bool matched_accum = false;
                for (size_t ai = 0; ai < out.cand_info.extra_accums.size(); ++ai) {
                    const auto& acc = out.cand_info.extra_accums[ai];
                    if (acc.outer_hdr_phi == common_hphi) {
                        if (acc.dead_on_active) {
                            out.exit_phi_plans.push_back({pid, EscapingUse::Kind::InactiveFallback, init_v, ai});
                        } else {
                            out.exit_phi_plans.push_back({pid, EscapingUse::Kind::ExtraAccum, init_v, ai});
                        }
                        matched_accum = true;
                        break;
                    }
                }
                if (matched_accum)
                    continue;
            }
            if (init_v && is_inactive_fallback_only(m, users, pid, init_v, out.entry_exec, L_tlas, def_blk,
                                                    &eff_meta_dead, dbg)) {
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::InactiveFallback, init_v, 0});
                continue;
            }
        } else {
            // Even when `loop_arms` do not share a `tlas_hdr` Phi (e.g. a scratch VGPR written only inside L_tlas),
            // if every arm traces back through LaneSelect.args[2] / Phi to the same pre-loop value `ext_init` AND
            // active lanes never observe `pid` outside L_tlas, preserve `ext_init` on inactive lanes.
            ValueId ext_init = 0;
            bool ext_ok = true;
            std::vector<ValueId> ew(loop_arms.begin(), loop_arms.end());
            std::unordered_set<ValueId> ev;
            for (int st = 0; !ew.empty() && ext_ok && st < 64; ++st) {
                const ValueId cur = ew.back();
                ew.pop_back();
                if (!cur || cur >= m.insts.size() || !ev.insert(cur).second)
                    continue;
                const BlockId db = def_blk[cur];
                if (db == UINT32_MAX || !L_tlas.count(db)) {
                    if (!ext_init)
                        ext_init = cur;
                    else if (ext_init != cur)
                        ext_ok = false;
                    continue;
                }
                const IrInst& ci = m.insts[cur];
                if (ci.op == Op::Copy || ci.op == Op::Bitcast)
                    ew.push_back(ci.args[0]);
                else if (ci.op == Op::LaneSelect && ci.args[2])
                    ew.push_back(ci.args[2]);
                else if (ci.op == Op::Phi && !ci.extra.empty()) {
                    for (size_t k = 0; k + 1 < ci.extra.size(); k += 2)
                        ew.push_back(ci.extra[k]);
                } else {
                    ext_ok = false;
                }
            }
            if (ext_ok && ew.empty() && ext_init &&
                is_inactive_fallback_only(m, users, pid, ext_init, out.entry_exec, L_tlas, def_blk, &eff_meta_dead,
                                          dbg)) {
                out.exit_phi_plans.push_back({pid, EscapingUse::Kind::InactiveFallback, ext_init, 0});
                continue;
            }
        }
        if (dbg) {
            std::string line;
            appendf(line,
                    "[rayquery]   bvh32 unproven exit_phi %%%u (common_hphi=%%%u hit_tri=%%%u hit_inst=%%%u "
                    "tmax=%%%u bu=%%%u bv=%%%u fr=%%%u) arms:",
                    pid, common_hphi, phi_hit_tri_tlas, phi_hit_inst_tlas, out.phi_tmax, phi_bary_u_tlas,
                    phi_bary_v_tlas, phi_front_word_tlas);
            for (ValueId a : loop_arms)
                appendf(line, " %%%u(%s@bb%u)", a, a ? op_name(m.insts[a].op) : "0", a ? def_blk[a] : 0);
            line += " users:";
            for (ValueId u : users[pid])
                if (!(m.insts[u].flags & IF_Dead))
                    appendf(line, " %%%u(%s@bb%u)", u, op_name(m.insts[u].op), def_blk[u]);
            line.push_back('\n');
            dbg.write(line);
        }
        return {RayQueryRejectReason::UnprovenEscapingLiveOut, "bvh32_unproven_exit_phi"};
    }

    if (!out.meta_reps.empty())
        out.need_full_rq = true;
    if (out.is_leak_plug_mode && out.need_full_rq)
        return {RayQueryRejectReason::UnprovenEscapingLiveOut, "bvh32_leak_plug_need_full_rq"};
    if (out.is_leak_plug_mode) {
        out.ray_flags = kRayFlagForceNonOpaque;
    } else if (out.dyn_ray_flags) {
        // Dynamic DXR RayFlags (bits [9:0]) already carry ForceOpaque/ForceNonOpaque/CullBack/CullFront/
        // CullOpaque/CullNonOpaque/SkipAABBs dynamically; avoid statically OR'ing kRayFlagOpaque when
        // dynamic ForceNonOpaque could be set.
        if (!out.is_cand_mode) {
            // Prove that `out.dyn_ray_flags` evaluates to a small finite set of supported DXR flag values, and
            // verify the guest BLAS opacity-cull truth table matches Vulkan's CullOpaque/CullNoOpaque semantics.
            auto collect_feasible_u32 = [&](auto&& self, ValueId v, std::vector<uint32_t>& vals, int depth) -> bool {
                vals.clear();
                if (!v || v >= m.insts.size() || depth > 8)
                    return false;
                uint32_t c = 0;
                if (get_const_u32(m, v, c)) {
                    vals.push_back(c);
                    return true;
                }
                const IrInst& ins = m.insts[v];
                if (ins.op == Op::Copy || ins.op == Op::Bitcast)
                    return self(self, ins.args[0], vals, depth + 1);
                if (ins.op == Op::LaneSelect) {
                    if (out.entry_exec && b1_implies(m, out.entry_exec, ins.args[0]))
                        return self(self, ins.args[1], vals, depth + 1);
                    std::vector<uint32_t> a, b;
                    if (!self(self, ins.args[1], a, depth + 1) || !self(self, ins.args[2], b, depth + 1))
                        return false;
                    vals = std::move(a);
                    for (uint32_t x : b)
                        if (std::find(vals.begin(), vals.end(), x) == vals.end())
                            vals.push_back(x);
                    return vals.size() <= 8u;
                }
                if (ins.op == Op::Select) {
                    std::vector<uint32_t> a, b;
                    if (!self(self, ins.args[1], a, depth + 1) || !self(self, ins.args[2], b, depth + 1))
                        return false;
                    vals = std::move(a);
                    for (uint32_t x : b)
                        if (std::find(vals.begin(), vals.end(), x) == vals.end())
                            vals.push_back(x);
                    return vals.size() <= 8u;
                }
                if (ins.op == Op::IOr || ins.op == Op::IAnd || ins.op == Op::IXor) {
                    std::vector<uint32_t> a, b;
                    if (!self(self, ins.args[0], a, depth + 1) || !self(self, ins.args[1], b, depth + 1))
                        return false;
                    for (uint32_t xa : a) {
                        for (uint32_t xb : b) {
                            const uint32_t r = (ins.op == Op::IOr)    ? (xa | xb)
                                               : (ins.op == Op::IAnd) ? (xa & xb)
                                                                      : (xa ^ xb);
                            if (std::find(vals.begin(), vals.end(), r) == vals.end())
                                vals.push_back(r);
                            if (vals.size() > 8u)
                                return false;
                        }
                    }
                    return !vals.empty();
                }
                return false;
            };
            std::vector<uint32_t> feasible;
            bool dyn_ok =
                collect_feasible_u32(collect_feasible_u32, out.dyn_ray_flags, feasible, 0) && !feasible.empty();
            uint32_t all_or = 0u;
            bool any_cull_op = false, any_cull_nonop = false;
            for (uint32_t f : feasible) {
                all_or |= f;
                // Only known DXR RayFlags [9:0], no SkipTriangles (0x100), no dynamic ForceOpaque/ForceNonOpaque (0x3)
                // without explicit override proof, and consistent TerminateOnFirstHit (0x4).
                if ((f & ~0x3ffu) != 0u || (f & 0x103u) != 0u || (((f & 0x004u) != 0u) != terminate_on_first))
                    dyn_ok = false;
                if (f & 0x040u)
                    any_cull_op = true;
                if (f & 0x080u)
                    any_cull_nonop = true;
            }
            // Verify guest BLAS opacity-cull guard when CullOpaque (0x40) or CullNoOpaque (0x80) can be set.
            if (dyn_ok && (any_cull_op || any_cull_nonop)) {
                dyn_ok = false;
                const BlockId tb = out.tri_info.tri_blk;
                BlockId op_blk = UINT32_MAX;
                if (tb < m.blocks.size()) {
                    for (BlockId p : m.blocks[tb].preds) {
                        if (p < m.blocks.size() && !m.blocks[p].dead) {
                            if (op_blk != UINT32_MAX && op_blk != p) {
                                op_blk = UINT32_MAX;
                                break;
                            }
                            op_blk = p;
                        }
                    }
                }
                // Identify the packed instance-flags word verified by `tri_blk`'s cull-factor `IBfeS(..., 2, 2)`.
                ValueId tri_inst_packed = 0;
                if (tb < m.blocks.size()) {
                    for (ValueId id : m.blocks[tb].body) {
                        const IrInst& ins = m.insts[id];
                        if ((ins.flags & IF_Dead) || ins.op != Op::IMul24S)
                            continue;
                        for (int k = 0; k < 2; ++k) {
                            const ValueId p1 = strip_cast(m, ins.args[k]);
                            uint32_t off = 99, wid = 99;
                            if (p1 && p1 < m.insts.size() && m.insts[p1].op == Op::IBfeS &&
                                get_const_u32(m, m.insts[p1].args[1], off) &&
                                get_const_u32(m, m.insts[p1].args[2], wid) && off == 2u && wid == 2u) {
                                tri_inst_packed = strip_cast(m, m.insts[p1].args[0]);
                                break;
                            }
                        }
                        if (tri_inst_packed)
                            break;
                    }
                }
                const uint32_t cull_mask_bits = (any_cull_op ? 0x40u : 0u) | (any_cull_nonop ? 0x80u : 0u);
                auto matches_dyn_flags_on = [&](ValueId fv) -> bool {
                    fv = peel_lane_select_new(m, fv);
                    const ValueId drf = peel_lane_select_new(m, out.dyn_ray_flags);
                    if (!fv || !drf)
                        return false;
                    if (fv == drf)
                        return true;
                    if (drf < m.insts.size() && m.insts[drf].op == Op::IOr) {
                        for (int s = 0; s < 2; ++s) {
                            uint32_t kc = 0;
                            if (get_const_u32(m, m.insts[drf].args[s], kc) && (kc & cull_mask_bits) == 0u &&
                                peel_lane_select_new(m, m.insts[drf].args[1 - s]) == fv)
                                return true;
                        }
                    }
                    return false;
                };
                if (op_blk != UINT32_MAX && L_blas.count(op_blk) && tri_inst_packed) {
                    ValueId g_tri = 0;
                    BlockId act_s = UINT32_MAX, skip_s = UINT32_MAX;
                    if (extract_cbr_lane_guard(m, op_blk, g_tri, act_s, skip_s) && act_s == tb) {
                        std::vector<ValueId> gw{g_tri};
                        std::unordered_set<ValueId> gvis;
                        for (int gs = 0; !gw.empty() && gs < 24 && !dyn_ok; ++gs) {
                            const ValueId gc = gw.back();
                            gw.pop_back();
                            if (!gc || gc >= m.insts.size() || !gvis.insert(gc).second)
                                continue;
                            const IrInst& gci = m.insts[gc];
                            if (gci.op == Op::LAnd) {
                                gw.push_back(gci.args[0]);
                                gw.push_back(gci.args[1]);
                                continue;
                            }
                            if (gci.op == Op::Copy) {
                                gw.push_back(gci.args[0]);
                                continue;
                            }
                            if (gci.op != Op::ICmp || (gci.sub & 7u) != uint32_t(CmpPred::EQ))
                                continue;
                            ValueId cw = 0;
                            uint32_t z = 1;
                            if (get_const_u32(m, gci.args[0], z) && z == 0u)
                                cw = gci.args[1];
                            else if (get_const_u32(m, gci.args[1], z) && z == 0u)
                                cw = gci.args[0];
                            cw = peel_lane_select_new(m, cw);
                            if (!cw || cw >= m.insts.size() || m.insts[cw].op != Op::IAnd)
                                continue;
                            for (int side = 0; side < 2 && !dyn_ok; ++side) {
                                if (!matches_dyn_flags_on(m.insts[cw].args[side]))
                                    continue;
                                const ValueId sb = peel_lane_select_new(m, m.insts[cw].args[1 - side]);
                                if (!sb || sb >= m.insts.size() || m.insts[sb].op != Op::Select)
                                    continue;
                                uint32_t c_t = 0, c_f = 0;
                                if (!get_const_u32(m, m.insts[sb].args[1], c_t) ||
                                    !get_const_u32(m, m.insts[sb].args[2], c_f))
                                    continue;
                                // Extract `eff_op == 1` (or `!= 1`) from `sb.args[0]`.
                                std::vector<ValueId> ew{m.insts[sb].args[0]};
                                std::unordered_set<ValueId> evis;
                                for (int es = 0; !ew.empty() && es < 16 && !dyn_ok; ++es) {
                                    const ValueId ec = ew.back();
                                    ew.pop_back();
                                    if (!ec || ec >= m.insts.size() || !evis.insert(ec).second)
                                        continue;
                                    const IrInst& eci = m.insts[ec];
                                    if (eci.op == Op::LAnd) {
                                        ew.push_back(eci.args[0]);
                                        ew.push_back(eci.args[1]);
                                        continue;
                                    }
                                    if (eci.op == Op::Copy) {
                                        ew.push_back(eci.args[0]);
                                        continue;
                                    }
                                    if (eci.op != Op::ICmp)
                                        continue;
                                    const uint32_t pred = eci.sub & 7u;
                                    if (pred != uint32_t(CmpPred::EQ) && pred != uint32_t(CmpPred::NE))
                                        continue;
                                    uint32_t one = 0;
                                    ValueId eo = 0;
                                    if (get_const_u32(m, eci.args[0], one) && one == 1u)
                                        eo = eci.args[1];
                                    else if (get_const_u32(m, eci.args[1], one) && one == 1u)
                                        eo = eci.args[0];
                                    eo = peel_lane_select_new(m, eo);
                                    if (!eo || eo >= m.insts.size())
                                        continue;
                                    const uint32_t c_op = (pred == uint32_t(CmpPred::EQ)) ? c_t : c_f;
                                    const uint32_t c_nonop = (pred == uint32_t(CmpPred::EQ)) ? c_f : c_t;
                                    if ((c_op & all_or) != (any_cull_op ? 0x40u : 0u) ||
                                        (c_nonop & all_or) != (any_cull_nonop ? 0x80u : 0u))
                                        continue;
                                    // Verify `eo == (leaf_flags & 1) | IBfeU(tri_inst_packed, 4, 2)`.
                                    ValueId leaf_v = 0, inst_ov = 0;
                                    const IrInst& eoi = m.insts[eo];
                                    if (eoi.op == Op::IAndOr) {
                                        uint32_t m1 = 0;
                                        if (get_const_u32(m, eoi.args[1], m1) && m1 == 1u) {
                                            leaf_v = eoi.args[0];
                                            inst_ov = eoi.args[2];
                                        }
                                    } else if (eoi.op == Op::IOr) {
                                        for (int ks = 0; ks < 2; ++ks) {
                                            const ValueId a0 = peel_lane_select_new(m, eoi.args[ks]);
                                            if (a0 && a0 < m.insts.size() && m.insts[a0].op == Op::IAnd) {
                                                uint32_t m1 = 0;
                                                if (get_const_u32(m, m.insts[a0].args[0], m1) && m1 == 1u) {
                                                    leaf_v = m.insts[a0].args[1];
                                                    inst_ov = eoi.args[1 - ks];
                                                } else if (get_const_u32(m, m.insts[a0].args[1], m1) && m1 == 1u) {
                                                    leaf_v = m.insts[a0].args[0];
                                                    inst_ov = eoi.args[1 - ks];
                                                }
                                            }
                                        }
                                    }
                                    inst_ov = peel_lane_select_new(m, inst_ov);
                                    uint32_t ioff = 99, iwid = 99;
                                    const bool inst_ok =
                                        inst_ov && inst_ov < m.insts.size() && m.insts[inst_ov].op == Op::IBfeU &&
                                        strip_cast(m, m.insts[inst_ov].args[0]) == tri_inst_packed &&
                                        get_const_u32(m, m.insts[inst_ov].args[1], ioff) &&
                                        get_const_u32(m, m.insts[inst_ov].args[2], iwid) && ioff == 4u && iwid == 2u;
                                    leaf_v = peel_lane_select_new(m, leaf_v);
                                    const bool leaf_ok = leaf_v && leaf_v < m.insts.size() &&
                                                         m.insts[leaf_v].op == Op::Extract &&
                                                         m.insts[leaf_v].args[0] < m.insts.size() &&
                                                         m.insts[m.insts[leaf_v].args[0]].op == Op::GlobalLoad &&
                                                         def_blk[m.insts[leaf_v].args[0]] != UINT32_MAX &&
                                                         L_blas.count(def_blk[m.insts[leaf_v].args[0]]);
                                    if (inst_ok && leaf_ok)
                                        dyn_ok = true;
                                }
                            }
                        }
                    }
                }
            }
            if (!dyn_ok)
                return {RayQueryRejectReason::UnrecognizedInstanceMask, "bvh32_dyn_flags_non_cand"};
            out.ray_flags = 0u; // `out.dyn_ray_flags` carries exact proved DXR bits; helper confirms non-opaque tris.
        } else {
            out.ray_flags = terminate_on_first ? kRayFlagTerminateOnFirstHit : 0u;
        }
    } else {
        out.ray_flags = out.is_cand_mode ? 0u : kRayFlagOpaque;
        if (terminate_on_first)
            out.ray_flags |= kRayFlagTerminateOnFirstHit;
        if (out.cull_factor < 0)
            out.ray_flags |= kRayFlagCullFrontFacing;
        else if (out.cull_factor > 0)
            out.ray_flags |= kRayFlagCullBackFacing;
    }
    return {RayQueryRejectReason::Ok, {}};
}

} // namespace xlat::ir::rq_detail
