// Core SPIR-V emitter: lane-only Ty::Mask lowering planner (`ctx.lane_only_mask`) and
// 1-hop same-block MaskFromLane -> MaskAny ballot-fusion planner (`ctx.fused_ballot_skip`).
#include "spv_emit_internal.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

void plan_lane_only_masks(SpvEmitCtx& ctx) {
    const IrModule& ir = ctx.ir;
    const Cfg& g = ctx.g;

    // Non-quad SubgroupConvergent (required_subgroup_size == wave) and WorkgroupLockstep (half-local MaskAny):
    // 1. General WorkgroupLockstep lane-only Ty::Mask lowering (`ctx.lane_only_mask`): any MaskFromLane-fed Ty::Mask
    //    DAG/Phi whose only consumers are MaskLaneBit, half-local MaskAny, or other lane-only masks is represented
    //    directly as SPIR-V OpTypeBool, eliminating ballots, 64-bit mask replication/shifts, and wide mask Phis.
    // 2. 1-hop same-block MaskFromLane -> MaskAny fusion (`ctx.fused_ballot_skip`) for SubgroupConvergent and any
    //    remaining same-block pair.
    const bool fuse_sg_conv = ctx.wave_mode == WaveMode::SubgroupConvergent && !ctx.split_wave_subgroups() &&
                              !ctx.is_quad_model &&
                              (ir.compute_shell || ir.stage == Stage::compute || ir.stage == Stage::mesh);
    const uint64_t wg_thr = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
    // SubgroupConvergent lane_only_mask lowering requires full-wave compute workgroups (`wg_thr % wave == 0`)
    // so complement mask ops (MaskNot/MaskXor/MaskAndN2) never drop non-existent lanes.
    const bool lane_only_sg_conv = fuse_sg_conv && !ir.compute_shell && ir.stage == Stage::compute && wg_thr > 0 &&
                                   (wg_thr % uint64_t(ir.wave)) == 0;
    const bool fuse_lockstep_half =
        (ctx.wave_mode == WaveMode::WorkgroupLockstep || ctx.split_wave_subgroups()) && !ctx.is_quad_model;
    // In 2-half WorkgroupLockstep (wave64 on 32-lane subgroups, full-wave workgroups), a wave-wide (non-half-local)
    // MaskAny at a lockstep-convergent block can also consume a per-lane `OpTypeBool` mask chain (`lane_only_mask`)
    // via `OpGroupNonUniformAny` + a 1-bit cross-half `v_xchg` OR, eliminating `OpGroupNonUniformBallot`, 64-bit
    // mask shifts/ORs, and live 64-bit mask VGPRs/Phis without inflating barrier counts.
    const bool lockstep_ww_any = fuse_lockstep_half && ctx.wave_mode == WaveMode::WorkgroupLockstep &&
                                 !ctx.single_half_lockstep && !ctx.split_wave_subgroups() && ir.wave == 64 &&
                                 (ir.compute_shell || (wg_thr > 0 && (wg_thr % 64) == 0));
    if (!fuse_sg_conv && !fuse_lockstep_half)
        return;

    const size_t ni = ir.insts.size();
    const size_t nb = ir.blocks.size();
    const bool enable_lane_only = (lane_only_sg_conv || fuse_lockstep_half) && ir.outlined.empty();

    if (enable_lane_only && nb > 0 && !ir.rpo.empty()) {
        std::vector<uint8_t> in_main(nb, 0);
        std::vector<int32_t> rpo_idx(nb, -1);
        for (size_t ri = 0; ri < ir.rpo.size(); ri++) {
            const BlockId b = ir.rpo[ri];
            if (b < nb && !ir.blocks[b].dead) {
                in_main[b] = 1;
                rpo_idx[b] = int32_t(ri);
            }
        }

        // Compute subgroup lane-divergence flags (`sg_lane_div[b] == 0` iff all subgroup lanes are guaranteed
        // active in `b`; under `lockstep_ww_any`, passing `&ctx.half_local` also requires both 32-lane halves
        // to reach `b` in lockstep) and deduplicated per-header loop depth.
        std::vector<uint32_t> sg_lane_div;
        std::vector<uint32_t> loop_depth((lane_only_sg_conv || lockstep_ww_any) ? nb : 0, 0);
        if (lane_only_sg_conv)
            compute_subgroup_lane_div(ir, in_main, sg_lane_div);
        else if (lockstep_ww_any)
            compute_subgroup_lane_div(ir, in_main, sg_lane_div, nullptr, nullptr, nullptr, &ctx.half_local);
        if ((lane_only_sg_conv || lockstep_ww_any) && !g.back.empty()) {
            std::vector<std::vector<BlockId>> latches(nb);
            for (uint64_t e : g.back) {
                const BlockId src = BlockId(e >> 32), hdr = BlockId(e & 0xffffffffu);
                if (src < nb && hdr < nb && in_main[src] && in_main[hdr])
                    latches[hdr].push_back(src);
            }
            std::vector<uint8_t> in_loop(nb, 0);
            std::vector<BlockId> lwl;
            for (BlockId h = 0; h < nb; h++) {
                if (latches[h].empty())
                    continue;
                std::fill(in_loop.begin(), in_loop.end(), 0);
                in_loop[h] = 1;
                lwl.clear();
                for (BlockId src : latches[h]) {
                    if (!in_loop[src]) {
                        in_loop[src] = 1;
                        lwl.push_back(src);
                    }
                }
                while (!lwl.empty()) {
                    const BlockId u = lwl.back();
                    lwl.pop_back();
                    for (BlockId p : ir.blocks[u].preds) {
                        if (p < nb && in_main[p] && !in_loop[p]) {
                            in_loop[p] = 1;
                            lwl.push_back(p);
                        }
                    }
                }
                for (BlockId b : ir.rpo)
                    if (in_main[b] && in_loop[b])
                        loop_depth[b]++;
            }
        }

        auto is_lane_mask_op = [&](const IrInst& ins) -> bool {
            if (ins.ty != Ty::Mask)
                return false;
            switch (ins.op) {
            case Op::MaskFromLane:
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskNot:
            case Op::MaskAndN2:
            case Op::MaskSelect:
            case Op::Select:
            case Op::LaneSelect:
            case Op::Copy:
                return true;
            case Op::Phi:
                // In WorkgroupLockstep (wave64), 64-bit mask Phis cost 2 VGPRs + shift replication;
                // in SubgroupConvergent (wave32), keeping Mask Phis as uniform 32-bit masks avoids
                // long-range predicate-register (P0..P6) spills across big loops while eliminating all
                // acyclic ballots and mask algebra.
                return fuse_lockstep_half;
            default:
                return false;
            }
        };

        std::vector<uint8_t> eligible_any(ni, 0);
        constexpr int32_t kMaxSgConvLaneMaskRpoSpan = 32;
        const bool relax_sg_conv_masks = lane_only_sg_conv;
        // In SubgroupConvergent, track whether >= 2 distinct Op::MaskAny ops transitively depend on a
        // lane-mask op (0 = none, any_id = unique MaskAny, UINT32_MAX = 2+ distinct MaskAny ops). Keeping
        // multi-vote masks as uniform 32-bit bitmasks prevents turning 1 Ballot into 2+ GroupNonUniformAny
        // votes and avoids turning outer live-across-blocks exec masks into per-lane predicate booleans.
        // Also require `sg_lane_div[b] == 0` (all subgroup lanes guaranteed active, outside every
        // IF_ExecBranchLifted / non-subgroup-uniform branch arm), plus same loop depth and bounded RPO span
        // between the mask def and its MaskAny vote so we never sink a vote into a deeper loop or stretch a
        // vote's per-lane inputs across huge spans. Under opt-in uniform_ballot_masks, lift the RPO-span,
        // loop-depth, and multi-MaskAny caps (still requiring sg_lane_div[b] == 0) so duplicate bool + ballot
        // pairs collapse to a single per-lane bool.
        constexpr uint32_t kMultiAny = ~0u;
        std::vector<uint32_t> any_owner((lane_only_sg_conv || lockstep_ww_any) ? ni : 0, 0);
        std::vector<ValueId> any_wl;
        auto mark_any_owner = [&](ValueId v, uint32_t owner) {
            if (!v || v >= ni || ir.insts[v].ty != Ty::Mask || !is_lane_mask_op(ir.insts[v]))
                return;
            const uint32_t cur = any_owner[v];
            if (cur == kMultiAny || cur == owner)
                return;
            any_owner[v] = (cur == 0) ? owner : kMultiAny;
            any_wl.push_back(v);
        };
        // Under relax_sg_conv_masks / lockstep_ww_any, verify every transitive mask-chain producer (not just
        // MaskAny's direct arg) lives in an sg_lane_div == 0 block so a MaskAnd/MaskOr/Phi fed by a divergent
        // loop header or half-split branch stays bitmask.
        std::vector<uint8_t> chain_conv((relax_sg_conv_masks || lockstep_ww_any) ? ni : 0, 0);
        auto mask_chain_sg_convergent = [&](auto&& self, ValueId v) -> bool {
            if (!v || v >= ni)
                return false;
            if (chain_conv[v] == 2)
                return true;
            if (chain_conv[v] == 3)
                return false;
            if (chain_conv[v] == 1)
                return true; // cycle through Phi already checked on header block
            const IrInst& vi = ir.insts[v];
            if (vi.ty != Ty::Mask)
                return true;
            if (vi.block >= nb || !in_main[vi.block] || vi.block >= sg_lane_div.size() || sg_lane_div[vi.block] != 0u) {
                chain_conv[v] = 3;
                return false;
            }
            if (!is_lane_mask_op(vi)) {
                chain_conv[v] = 2;
                return true;
            }
            chain_conv[v] = 1;
            bool ok = true;
            if (vi.op == Op::Phi) {
                for (size_t k = 0; k < vi.extra.size(); k += 2) {
                    if (!self(self, vi.extra[k])) {
                        ok = false;
                        break;
                    }
                }
            } else {
                for (ValueId a : vi.args) {
                    if (a && a < ni && ir.insts[a].ty == Ty::Mask && !self(self, a)) {
                        ok = false;
                        break;
                    }
                }
            }
            chain_conv[v] = ok ? 2 : 3;
            return ok;
        };
        std::vector<uint8_t> in_region_blk(lockstep_ww_any ? nb : 0, 0);
        if (lockstep_ww_any) {
            for (const LockstepRegion& r : ir.regions)
                for (BlockId rb : r.blocks)
                    if (rb < nb)
                        in_region_blk[rb] = 1;
        }
        const bool one_wave_group =
            ir.compute_shell || ir.wave_groups > 1 || (wg_thr > 0 && wg_thr <= uint64_t(ir.wave));
        // For lockstep_ww_any, track outer-loop MaskFromLane ops that must stay bitmasks so a wave-wide MaskAny
        // inside an inner loop never pushes a barrier from outer loop depth into an inner loop.
        std::vector<uint8_t> ww_outer_mfl_pin(lockstep_ww_any ? ni : 0, 0);
        auto ww_has_same_or_deeper_nonunif_mfl = [&](ValueId root, uint32_t any_ld) -> bool {
            std::vector<ValueId> st{root};
            std::unordered_set<ValueId> vis;
            bool found = false;
            while (!st.empty()) {
                const ValueId v = st.back();
                st.pop_back();
                if (!v || v >= ni || !vis.insert(v).second)
                    continue;
                const IrInst& vi = ir.insts[v];
                if (vi.ty != Ty::Mask || !is_lane_mask_op(vi) || vi.block >= nb || !in_main[vi.block])
                    continue;
                if (vi.op == Op::MaskFromLane) {
                    if (loop_depth[vi.block] < any_ld) {
                        ww_outer_mfl_pin[v] = 1;
                        continue;
                    }
                    const bool uni_src = !ir.compute_shell && (ir.passes_run & Pass_Uniformity) && vi.args[0] &&
                                         vi.args[0] < ni && ir.insts[vi.args[0]].scope >= Scope::ConsoleWave;
                    if (!uni_src && !ctx.is_half_local(v))
                        found = true;
                    continue;
                }
                if (vi.op == Op::Phi) {
                    for (size_t k = 0; k < vi.extra.size(); k += 2)
                        st.push_back(vi.extra[k]);
                } else {
                    for (ValueId a : vi.args)
                        if (a && a < ni && ir.insts[a].ty == Ty::Mask)
                            st.push_back(a);
                }
            }
            return found;
        };
        for (BlockId b : ir.rpo) {
            if (!in_main[b])
                continue;
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::MaskAny)
                    continue;
                if (lane_only_sg_conv) {
                    const ValueId mv = ins.args[0];
                    if (b < sg_lane_div.size() && sg_lane_div[b] == 0u && mv && mv < ni) {
                        const BlockId db = ir.insts[mv].block;
                        if (db < nb && in_main[db] && db < sg_lane_div.size() && sg_lane_div[db] == 0u &&
                            (relax_sg_conv_masks ? mask_chain_sg_convergent(mask_chain_sg_convergent, mv)
                                                 : (loop_depth[b] == loop_depth[db] &&
                                                    (rpo_idx[b] - rpo_idx[db]) <= kMaxSgConvLaneMaskRpoSpan))) {
                            eligible_any[id] = 1;
                            if (!relax_sg_conv_masks)
                                mark_any_owner(mv, id);
                        }
                    }
                } else if ((ins.flags & IF_HalfLocal) || ctx.is_half_local(id)) {
                    eligible_any[id] = 1;
                } else if (lockstep_ww_any) {
                    const ValueId mv = ins.args[0];
                    if (!in_region_blk[b] &&
                        (one_wave_group || !(ir.passes_run & Pass_Uniformity) || ir.blocks[b].group_uniform) &&
                        b < sg_lane_div.size() && sg_lane_div[b] == 0u && mv && mv < ni &&
                        mask_chain_sg_convergent(mask_chain_sg_convergent, mv) &&
                        ww_has_same_or_deeper_nonunif_mfl(mv, loop_depth[b])) {
                        eligible_any[id] = 1;
                        mark_any_owner(mv, id);
                    }
                }
            }
        }
        while (!any_wl.empty()) {
            const ValueId v = any_wl.back();
            any_wl.pop_back();
            const uint32_t owner = any_owner[v];
            const IrInst& ins = ir.insts[v];
            if (ins.op == Op::Phi) {
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    mark_any_owner(ins.extra[k], owner);
            } else {
                for (ValueId a : ins.args)
                    mark_any_owner(a, owner);
            }
        }

        const uint64_t full_mask = ir.wave == 64 ? ~0ull : 0xffffffffull;
        auto is_partial_const_mask = [&](ValueId v) -> bool {
            if (!v || v >= ni)
                return false;
            const IrInst& vi = ir.insts[v];
            if (vi.op != Op::MaskConst)
                return false;
            const uint64_t bits = vi.imm & full_mask;
            return bits != 0 && bits != full_mask;
        };

        std::vector<uint8_t> needs_bitmask(ni, 0);
        std::vector<ValueId> wl;
        auto require_mask = [&](ValueId v) {
            if (v && v < ni && ir.insts[v].ty == Ty::Mask && !needs_bitmask[v]) {
                needs_bitmask[v] = 1;
                wl.push_back(v);
            }
        };
        for (size_t id = 1; id < ni; id++) {
            const IrInst& ins = ir.insts[id];
            if (ins.ty != Ty::Mask)
                continue;
            if (!is_lane_mask_op(ins) || ins.block >= nb || !in_main[ins.block] ||
                ((lane_only_sg_conv || lockstep_ww_any) && any_owner[id] == kMultiAny) ||
                (lockstep_ww_any && ww_outer_mfl_pin[id])) {
                require_mask(ValueId(id));
                continue;
            }
            if (ins.op == Op::Phi) {
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    if (is_partial_const_mask(ins.extra[k]))
                        require_mask(ValueId(id));
            } else {
                for (ValueId a : ins.args)
                    if (is_partial_const_mask(a))
                        require_mask(ValueId(id));
            }
        }
        for (const LockstepRegion& r : ir.regions) {
            require_mask(r.live_var);
            for (BlockId rb : r.blocks) {
                if (rb >= nb)
                    continue;
                for (ValueId pid : ir.blocks[rb].phis)
                    require_mask(pid);
                for (ValueId id : ir.blocks[rb].body)
                    require_mask(id);
            }
        }
        for (const ShellReturnState& sr : ir.shell_returns) {
            require_mask(sr.exec);
            require_mask(sr.scc);
            for (const auto& [r, v] : sr.regs)
                require_mask(v);
        }
        for (const OutlinedFn& fn : ir.outlined) {
            for (ValueId rv : fn.ret_vals)
                require_mask(rv);
            for (BlockId ob : fn.blocks) {
                if (ob >= nb)
                    continue;
                for (ValueId pid : ir.blocks[ob].phis) {
                    require_mask(pid);
                    const auto& ex = ir.insts[pid].extra;
                    for (size_t k = 0; k < ex.size(); k += 2)
                        require_mask(ex[k]);
                }
                for (ValueId id : ir.blocks[ob].body) {
                    require_mask(id);
                    for (ValueId a : ir.insts[id].args)
                        require_mask(a);
                    for (ValueId a : ir.insts[id].extra)
                        require_mask(a);
                }
                if (ir.blocks[ob].term) {
                    const IrInst& tm = ir.insts[ir.blocks[ob].term];
                    for (ValueId a : tm.args)
                        require_mask(a);
                    for (ValueId a : tm.extra)
                        require_mask(a);
                }
            }
        }
        for (BlockId b : ir.rpo) {
            if (!in_main[b])
                continue;
            const IrBlock& B = ir.blocks[b];
            for (ValueId id : B.body) {
                const IrInst& ins = ir.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::MaskLaneBit || eligible_any[id] || is_lane_mask_op(ins))
                    continue;
                for (ValueId a : ins.args)
                    require_mask(a);
                for (ValueId a : ins.extra)
                    require_mask(a);
            }
            if (B.term) {
                const IrInst& tm = ir.insts[B.term];
                for (ValueId a : tm.args)
                    require_mask(a);
                for (ValueId a : tm.extra)
                    require_mask(a);
            }
        }
        while (!wl.empty()) {
            const ValueId v = wl.back();
            wl.pop_back();
            const IrInst& ins = ir.insts[v];
            if (ins.op == Op::Phi) {
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    require_mask(ins.extra[k]);
            } else if (is_lane_mask_op(ins)) {
                for (ValueId a : ins.args)
                    require_mask(a);
            }
        }

        // Require each lowered chain to eliminate at least one Op::MaskFromLane ballot (`has_mfl_src`), so we
        // never duplicate MaskLaneBit shifts on non-ballot bitmasks that remain live as u32/u64. For a
        // `lockstep_ww_any` chain feeding a wave-wide `MaskAny`, also require that the eliminated `MaskFromLane`
        // was non-uniform and non-half-local so `wave_any_from_half_bool` strictly replaces >= 1 `v_xchg` barrier.
        std::vector<uint8_t> has_mfl_src(ni, 0);
        for (size_t id = 1; id < ni; id++) {
            const IrInst& ins = ir.insts[id];
            if (!(ins.flags & IF_Dead) && !needs_bitmask[id] && ins.op == Op::MaskFromLane) {
                if (lockstep_ww_any && any_owner[id] != 0) {
                    const bool uni_src = !ir.compute_shell && (ir.passes_run & Pass_Uniformity) && ins.args[0] &&
                                         ins.args[0] < ni && ir.insts[ins.args[0]].scope >= Scope::ConsoleWave;
                    if (uni_src || ctx.is_half_local(ValueId(id)))
                        continue;
                }
                has_mfl_src[id] = 1;
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t id = 1; id < ni; id++) {
                if (has_mfl_src[id] || needs_bitmask[id])
                    continue;
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || !is_lane_mask_op(ins))
                    continue;
                bool any_src = false;
                if (ins.op == Op::Phi) {
                    for (size_t k = 0; k < ins.extra.size(); k += 2)
                        if (ins.extra[k] < ni && has_mfl_src[ins.extra[k]])
                            any_src = true;
                } else {
                    for (ValueId a : ins.args)
                        if (a < ni && has_mfl_src[a])
                            any_src = true;
                }
                if (any_src) {
                    has_mfl_src[id] = 1;
                    changed = true;
                }
            }
        }

        bool any_lane_only = false;
        for (size_t id = 1; id < ni; id++) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !is_lane_mask_op(ins) || needs_bitmask[id] || !has_mfl_src[id])
                continue;
            if (!any_lane_only) {
                ctx.lane_only_mask.assign(ni, 0);
                any_lane_only = true;
            }
            ctx.lane_only_mask[id] = 1;
        }
    }

    std::vector<uint32_t> use_cnt(ni, 0);
    for (const IrBlock& B : ir.blocks) {
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if (ir.insts[pid].flags & IF_Dead)
                continue;
            const auto& ex = ir.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                if (ex[k] && ex[k] < ni)
                    use_cnt[ex[k]]++;
        }
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                if (a && a < ni)
                    use_cnt[a]++;
            for (ValueId a : ins.extra)
                if (a && a < ni)
                    use_cnt[a]++;
        }
        if (B.term) {
            const IrInst& tm = ir.insts[B.term];
            for (ValueId a : tm.args)
                if (a && a < ni)
                    use_cnt[a]++;
            for (ValueId a : tm.extra)
                if (a && a < ni)
                    use_cnt[a]++;
        }
    }
    for (const ShellReturnState& sr : ir.shell_returns) {
        if (sr.exec < ni)
            use_cnt[sr.exec]++;
        if (sr.scc < ni)
            use_cnt[sr.scc]++;
        for (const auto& [r, v] : sr.regs)
            if (v < ni)
                use_cnt[v]++;
    }
    for (const OutlinedFn& fn : ir.outlined)
        for (ValueId rv : fn.ret_vals)
            if (rv < ni)
                use_cnt[rv]++;
    for (BlockId b = 0; b < ir.blocks.size(); b++) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::MaskAny)
                continue;
            if (fuse_lockstep_half && !((ins.flags & IF_HalfLocal) || ctx.is_half_local(id)))
                continue;
            const ValueId mv = ins.args[0];
            if (mv && mv < ni && use_cnt[mv] == 1 && !ctx.is_lane_only_mask(mv)) {
                const IrInst& mi = ir.insts[mv];
                if (!(mi.flags & IF_Dead) && mi.op == Op::MaskFromLane && mi.block == b && mi.args[0]) {
                    if (ctx.fused_ballot_skip.empty())
                        ctx.fused_ballot_skip.assign(ni, 0);
                    ctx.fused_ballot_skip[mv] = 1;
                }
            }
        }
    }
}

} // namespace xlat::ir
