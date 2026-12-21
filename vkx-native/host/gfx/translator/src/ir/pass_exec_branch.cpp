// EXEC-guarded diamond branch lifting and disjoint if-else fusion (pass_exec_branch).
#include "pass_exec_branch_internal.h"
#include "wave_mode.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

using namespace exec_rbw_detail;
using namespace exec_branch_detail;

ExecBranchCensus census_exec_branch(const IrModule& m, const Cfg& g) {
    ExecBranchCensus cen{};
    analyze_exec_branch_candidates(m, g, cen, nullptr, 0);
    return cen;
}

bool pass_exec_branch(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    if (m.compute_shell || m.builder || g.irreducible_edges != 0)
        return false;
    if (m.stage != Stage::compute && m.stage != Stage::pixel && m.stage != Stage::mesh)
        return false;
    const uint32_t mode = opts.exec_branch_mode;
    if (mode == 0)
        return false;

    EmitOptions eo;
    eo.target_subgroup_size = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    WaveModeDecision wm = choose_wave_mode(m, eo);
    if (!wm.ok)
        return false;
    // Both Wave64 lowerings use the same mask and exec syntax for the half-form proof.
    if (m.stage == Stage::compute && m.wave == 64 && eo.target_subgroup_size == 32 &&
        wm.mode == WaveMode::SubgroupConvergent)
        wm.mode = WaveMode::WorkgroupLockstep;

    // Never rewrite Ty::Mask / LaneSelect syntax in WorkgroupLockstep (Wave64-on-32) where emit_ir_to_spirv
    // re-runs half_form::build_half_local to prove non-GU MaskFromLane ops stay half-local, nor in
    // Stage::pixel SubgroupConvergent where quad_screen re-checks outside-quad bits after passes.
    const bool is_pixel_indep = m.stage == Stage::pixel && wm.mode == WaveMode::Independent && m.quad_sound;
    if (m.stage == Stage::pixel && !is_pixel_indep)
        return false;
    const bool b1_opt = wm.mode == WaveMode::SubgroupConvergent || is_pixel_indep;

    bool pre_changed = false;
    if (b1_opt) {
        if (!is_pixel_indep && cse_b1_and_masks(m, g))
            pre_changed = true;
        if (!is_pixel_indep && collapse_subsumed_lane_selects(m, g, st))
            pre_changed = true;
        if (fold_dominated_mask_any(m, g)) {
            prune_const_branches(m, g, st);
            if (!is_pixel_indep) {
                cse_b1_and_masks(m, g);
                collapse_subsumed_lane_selects(m, g, st);
            }
            pre_changed = true;
        }
    }

    std::vector<uint8_t> half_local_mask;
    std::vector<uint8_t> in_lockstep_region;
    const std::vector<uint8_t>* hl_ptr = nullptr;
    const std::vector<uint8_t>* reg_ptr = nullptr;
    ExecBwdDemand bwd_demand;
    const ExecBwdDemand* bwd_demand_ptr = nullptr;

    if (wm.mode == WaveMode::SubgroupConvergent || is_pixel_indep) {
        if (m.stage == Stage::compute) {
            if (m.wave != 32)
                return pre_changed;
        } else if (m.stage == Stage::pixel) {
            if (mode < 2)
                return pre_changed;
        } else {
            return pre_changed;
        }
        // Run unrestricted backward predicated demand BEFORE lifting SESE branches so
        // dead inactive-lane LaneSelects and stale old-value live ranges are stripped while outer MaskAny guards are
        // intact, then snapshot read-only `bwd_demand` so demand-masked Thread-scoped join Phis (whose LaneSelects
        // were stripped or never existed) STILL lift cleanly AND zero their unobserved skip-edge inputs.
        exec_rbw_impl(m, g, st, /*protect_lockstep=*/false, /*exec_sload_lor_demand=*/true, /*diet_opt=*/true);
        pre_changed = true;
        exec_rbw_impl(m, g, nullptr, /*protect_lockstep=*/false, /*exec_sload_lor_demand=*/true, /*diet_opt=*/true,
                      &bwd_demand);
        bwd_demand_ptr = &bwd_demand;
    } else if (wm.mode == WaveMode::WorkgroupLockstep) {
        if (mode < 3 || (m.stage != Stage::compute && m.stage != Stage::mesh) || wm.half_local.empty())
            return pre_changed;
        half_local_mask.assign(m.insts.size(), 0);
        for (ValueId v : wm.half_local)
            if (v < half_local_mask.size())
                half_local_mask[v] = 1;
        in_lockstep_region.assign(m.blocks.size(), 0);
        for (const LockstepRegion& r : m.regions) {
            for (BlockId rb : r.blocks)
                if (rb < in_lockstep_region.size())
                    in_lockstep_region[rb] = 1;
        }
        // Also exclude blocks inside any lane-dependent natural loop (a loop with a live Ty::Mask Phi at its header
        // OR any MaskAny loop exit) in WorkgroupLockstep: LaneForm(half_mode=1)::loop_exit relies on LaneSelect
        // syntax inside lane-dependent loops to keep half_local valid on re-analysis in emit_ir_to_spirv.
        const std::vector<uint8_t> live0 = compute_live_insts(m);
        std::vector<uint8_t> in_cur_loop(m.blocks.size(), 0);
        for (uint64_t be : g.back) {
            const BlockId latch = BlockId(be >> 32);
            const BlockId hdr = BlockId(be & 0xffffffffu);
            if (hdr >= m.blocks.size() || latch >= m.blocks.size())
                continue;
            std::vector<BlockId> lbody{hdr};
            in_cur_loop[hdr] = 1;
            if (!in_cur_loop[latch]) {
                in_cur_loop[latch] = 1;
                lbody.push_back(latch);
            }
            for (size_t qi = 1; qi < lbody.size(); qi++) {
                for (BlockId pr : m.blocks[lbody[qi]].preds) {
                    if (pr < in_cur_loop.size() && !in_cur_loop[pr] && g.dominates(hdr, pr)) {
                        in_cur_loop[pr] = 1;
                        lbody.push_back(pr);
                    }
                }
            }
            bool lane_dep_loop = false;
            for (ValueId pid : m.blocks[hdr].phis) {
                const IrInst& pi = m.insts[pid];
                if (!(pi.flags & IF_Dead) && live0[pid] && pi.ty == Ty::Mask) {
                    lane_dep_loop = true;
                    break;
                }
            }
            if (!lane_dep_loop) {
                for (BlockId lb : lbody) {
                    bool exits_loop = false;
                    for (BlockId s : m.blocks[lb].succs) {
                        if (s >= in_cur_loop.size() || !in_cur_loop[s]) {
                            exits_loop = true;
                            break;
                        }
                    }
                    if (!exits_loop || !m.blocks[lb].term)
                        continue;
                    const IrInst& tm = m.insts[m.blocks[lb].term];
                    if (tm.op != Op::CondBranch || !tm.args[0])
                        continue;
                    ValueId vc = strip_copy(m, tm.args[0]);
                    if (vc && m.insts[vc].op == Op::LNot && m.insts[vc].args[0])
                        vc = strip_copy(m, m.insts[vc].args[0]);
                    if (vc && m.insts[vc].op == Op::MaskAny) {
                        lane_dep_loop = true;
                        break;
                    }
                }
            }
            for (BlockId lb : lbody) {
                in_cur_loop[lb] = 0;
                if (lane_dep_loop)
                    in_lockstep_region[lb] = 1;
            }
        }
        hl_ptr = &half_local_mask;
        reg_ptr = &in_lockstep_region;
    } else {
        return pre_changed;
    }

    // In cost-guided mode (mode == 3), skip diamonds nested inside enclosing natural loops (except under b1_opt in
    // SubgroupConvergent or pixel WaveMode::Independent, or in WorkgroupLockstep where `in_lockstep_region` already
    // excludes LockstepRegions and lane-dependent loops, and `lockstep_loop_ptr` guards nested non-lifted branches).
    std::vector<uint8_t> enclosing_loop_blocks;
    const std::vector<uint8_t>* skip_ptr = nullptr;
    const std::vector<uint8_t>* lockstep_loop_ptr = nullptr;
    if (mode == 3 && !((wm.mode == WaveMode::SubgroupConvergent || is_pixel_indep) && b1_opt) && !g.back.empty()) {
        enclosing_loop_blocks.assign(m.blocks.size(), 0);
        for (uint64_t be : g.back) {
            const BlockId latch = BlockId(be >> 32);
            const BlockId hdr = BlockId(be & 0xffffffffu);
            if (hdr >= m.blocks.size() || latch >= m.blocks.size())
                continue;
            std::vector<BlockId> lbody{hdr};
            enclosing_loop_blocks[hdr] = 1;
            if (!enclosing_loop_blocks[latch]) {
                enclosing_loop_blocks[latch] = 1;
                lbody.push_back(latch);
            }
            for (size_t qi = 1; qi < lbody.size(); qi++) {
                for (BlockId pr : m.blocks[lbody[qi]].preds) {
                    if (pr < enclosing_loop_blocks.size() && !enclosing_loop_blocks[pr] && g.dominates(hdr, pr)) {
                        enclosing_loop_blocks[pr] = 1;
                        lbody.push_back(pr);
                    }
                }
            }
        }
        if (wm.mode == WaveMode::WorkgroupLockstep)
            lockstep_loop_ptr = &enclosing_loop_blocks;
        else
            skip_ptr = &enclosing_loop_blocks;
    }

    constexpr int kMaxCascadeRounds = 64;
    bool ever_changed = false;
    if (collapse_const_exec_cascades(m, g)) {
        prune_const_branches(m, g, st);
        ever_changed = true;
    }
    for (int round = 0; round < kMaxCascadeRounds; round++) {
        ExecBranchCensus cen{};
        std::vector<ExecBranchCand> cands;
        analyze_exec_branch_candidates(m, g, cen, &cands, mode, hl_ptr, reg_ptr, skip_ptr, b1_opt, bwd_demand_ptr,
                                       lockstep_loop_ptr);
        bool round_changed = false;
        if (cands.empty()) {
            if (mode >= 3 && b1_opt && (wm.mode == WaveMode::SubgroupConvergent || is_pixel_indep))
                round_changed = lift_pure_exec_loops(m, g, st, b1_opt, reg_ptr);
            if (!round_changed)
                break;
            ever_changed = true;
        }

        // Avoid overlapping arm mutations within one round: take disjoint candidates.
        std::vector<uint8_t> claimed(m.blocks.size(), 0);
        std::vector<ValueId> rep;

        for (const ExecBranchCand& cand : cands) {
            bool overlap = claimed[cand.br_blk] != 0;
            for (BlockId x : cand.arm)
                overlap |= claimed[x] != 0;
            if (overlap)
                continue;
            claimed[cand.br_blk] = 1;
            for (BlockId x : cand.arm)
                claimed[x] = 1;

            // 1. Materialize per-lane predicate in br_blk and rewrite CondBranch.
            std::vector<ValueId> emitted;
            const ValueId cond_b1 = materialize_lane_bit(m, cand.br_blk, cand.mask_id, emitted, 0, b1_opt);
            ValueId br_cond = cond_b1;
            if (cand.inv) {
                IrInst nl;
                nl.op = Op::LNot;
                nl.ty = Ty::B1;
                nl.args[0] = cond_b1;
                nl.orig_pc = m.insts[cand.cnd_id].orig_pc;
                br_cond = m.add(cand.br_blk, nl);
            }
            IrInst& br_term = m.insts[m.blocks[cand.br_blk].term];
            br_term.args[0] = br_cond;
            br_term.flags |= IF_ExecBranchLifted;

            // 2. Mark arm blocks non-group-uniform and elide redundant LaneSelects / predicated exec_b1 /
            //    known-true MaskLaneBit / LAnd ops defined strictly inside the lifted arm.
            const ValueId ctrue = m.cbool(true);
            for (BlockId x : cand.arm) {
                m.blocks[x].group_uniform = false;
                for (ValueId id : m.blocks[x].body) {
                    IrInst& ins = m.insts[id];
                    if (ins.flags & IF_Dead)
                        continue;
                    if (ins.op == Op::LaneSelect) {
                        if (lane_active_implies_eb(m, g, cond_b1, cand.mask_id, ins.args[0], b1_opt)) {
                            if (rep.size() < m.insts.size())
                                rep.resize(m.insts.size(), 0);
                            rep[id] = ins.args[1];
                            ins.flags |= IF_Dead;
                            if (st)
                                st->exec_branch_ls_elided++;
                        }
                    } else if (is_predicated_effect_or_mem_op(ins.op)) {
                        const ValueId eb = op_exec_b1(ins);
                        // Keep ImgSample's exec_b1 intact so spv_image::build_init_need retains full sampler
                        // provenance.
                        if (ins.op != Op::ImgSample && eb && eb != ctrue &&
                            lane_active_implies_eb(m, g, cond_b1, cand.mask_id, eb, b1_opt))
                            set_op_exec_b1(ins, ctrue);
                    } else if (ins.op == Op::MaskLaneBit &&
                               lane_active_implies_eb(m, g, cond_b1, cand.mask_id, id, b1_opt)) {
                        if (rep.size() < m.insts.size())
                            rep.resize(m.insts.size(), 0);
                        rep[id] = ctrue;
                        ins.flags |= IF_Dead;
                    } else if (ins.op == Op::LAnd) {
                        if (lane_active_implies_eb(m, g, cond_b1, cand.mask_id, ins.args[0], b1_opt)) {
                            if (rep.size() < m.insts.size())
                                rep.resize(m.insts.size(), 0);
                            rep[id] = ins.args[1];
                            ins.flags |= IF_Dead;
                        } else if (lane_active_implies_eb(m, g, cond_b1, cand.mask_id, ins.args[1], b1_opt)) {
                            if (rep.size() < m.insts.size())
                                rep.resize(m.insts.size(), 0);
                            rep[id] = ins.args[0];
                            ins.flags |= IF_Dead;
                        }
                    }
                }
            }
            // 2b. For demand-masked Thread-scoped join Phis at cand.skip, zero the unobserved skip-edge incoming
            //     value so stale pre-branch VGPRs die instead of crossing the lifted branch live.
            for (ValueId pid : cand.demand_masked_phis) {
                if (pid >= m.insts.size() || (m.insts[pid].flags & IF_Dead) || m.insts[pid].op != Op::Phi)
                    continue;
                const Ty pty = m.insts[pid].ty;
                ValueId z = 0;
                if (pty == Ty::U32 || pty == Ty::F32)
                    z = m.c32(0, pty);
                else if (pty == Ty::U64 || pty == Ty::F64)
                    z = m.c64(0, pty);
                else if (pty == Ty::B1)
                    z = m.cbool(false);
                if (!z)
                    continue;
                auto& ex = m.insts[pid].extra;
                for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                    if (ex[k + 1] == cand.br_blk)
                        ex[k] = z;
                }
            }
            if (st)
                st->exec_branches_lifted++;
            round_changed = true;
            ever_changed = true;
        }

        if (!round_changed)
            break;
        if (!rep.empty())
            apply_replacements(m, rep);

        // 3. Sweep dead mask / ballot ops with zero non-IF_Dead uses (iterated to fixpoint so parent diamonds become
        //    ballot-free while preserving verify_ir across all non-IF_Dead instructions).
        for (int sweep = 0; sweep < 8; sweep++) {
            const size_t ni = m.insts.size();
            std::vector<uint32_t> ucnt(ni, 0);
            for (BlockId b : m.rpo) {
                const IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId pid : B.phis) {
                    if (m.insts[pid].flags & IF_Dead)
                        continue;
                    for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2)
                        if (m.insts[pid].extra[k] < ni)
                            ucnt[m.insts[pid].extra[k]]++;
                }
                for (ValueId id : B.body) {
                    const IrInst& ins = m.insts[id];
                    if (ins.flags & IF_Dead)
                        continue;
                    for (int k = 0; k < 4; k++)
                        if (ins.args[k] && ins.args[k] < ni)
                            ucnt[ins.args[k]]++;
                    for (ValueId v : ins.extra)
                        if (v && v < ni)
                            ucnt[v]++;
                }
                if (B.term) {
                    const IrInst& tm = m.insts[B.term];
                    for (int k = 0; k < 4; k++)
                        if (tm.args[k] && tm.args[k] < ni)
                            ucnt[tm.args[k]]++;
                    for (ValueId v : tm.extra)
                        if (v && v < ni)
                            ucnt[v]++;
                }
            }
            for (const ShellReturnState& sr : m.shell_returns) {
                if (sr.exec < ni)
                    ucnt[sr.exec]++;
                if (sr.scc < ni)
                    ucnt[sr.scc]++;
                for (const auto& [r, v] : sr.regs)
                    if (v < ni)
                        ucnt[v]++;
            }
            for (const LockstepRegion& r : m.regions)
                if (r.live_var < ni)
                    ucnt[r.live_var]++;
            for (const OutlinedFn& fn : m.outlined)
                for (ValueId rv : fn.ret_vals)
                    if (rv < ni)
                        ucnt[rv]++;
            bool swept = false;
            const std::vector<uint8_t> live_post = compute_live_insts(m);
            for (BlockId b : m.rpo) {
                if (m.blocks[b].dead)
                    continue;
                std::vector<ValueId> kept_phis;
                kept_phis.reserve(m.blocks[b].phis.size());
                for (ValueId pid : m.blocks[b].phis) {
                    IrInst& pi = m.insts[pid];
                    if (pi.flags & IF_Dead)
                        continue;
                    if (!live_post[pid]) {
                        pi.flags |= IF_Dead;
                        swept = true;
                    } else {
                        kept_phis.push_back(pid);
                    }
                }
                if (kept_phis.size() != m.blocks[b].phis.size())
                    m.blocks[b].phis.swap(kept_phis);
                for (ValueId id : m.blocks[b].body) {
                    IrInst& ins = m.insts[id];
                    if (ins.flags & IF_Dead)
                        continue;
                    if (ucnt[id] == 0 &&
                        (is_exec_branch_dead_mask_op(ins.op) ||
                         (!live_post[id] && is_pure_op(ins.op) && ins.op != Op::Phi && !is_hoisted_op(ins.op)))) {
                        ins.flags |= IF_Dead;
                        swept = true;
                    }
                }
            }
            if (!swept)
                break;
        }
        // Also sweep dead ops with non-zero ucnt only inside dead cycles (e.g. dead Mask Phi <-> MaskAnd cycles).
        {
            const std::vector<uint8_t> live_post = compute_live_insts(m);
            for (BlockId b : m.rpo) {
                if (m.blocks[b].dead)
                    continue;
                for (ValueId id : m.blocks[b].body) {
                    IrInst& ins = m.insts[id];
                    if (!(ins.flags & IF_Dead) && !live_post[id] && is_pure_op(ins.op) && ins.op != Op::Phi &&
                        !is_hoisted_op(ins.op))
                        ins.flags |= IF_Dead;
                }
            }
        }
        if (b1_opt && !is_pixel_indep)
            cse_b1_and_masks(m, g);
    }

    // 4. Two-arm if-else fusion for consecutive disjoint lifted diamonds (mode >= 3).
    if (ever_changed && mode >= 3) {
        if (fuse_disjoint_exec_diamonds(m, g, st, b1_opt))
            ever_changed = true;
    }

    // 4b. Fuse remaining consecutive pure-ALU MaskAny early-out chains sharing the same skip target
    //     (e.g., multi-step fclass/RayQuery guards and shadow-mask short-circuit checks).
    if (mode >= 3 && (wm.mode == WaveMode::SubgroupConvergent || wm.mode == WaveMode::WorkgroupLockstep)) {
        if (fuse_pure_alu_mask_any_chains(m, g, reg_ptr, b1_opt))
            ever_changed = true;
    }

    // 5. Post-lifting dead-inactive-lane cleanup for SubgroupConvergent and pixel WaveMode::Independent: wave mode is
    //    already settled (never WorkgroupLockstep), so run unrestricted exec_rbw_impl, fold newly exposed
    //    masks/identities (when already enabled in the pipeline), and sweep any cascading dead Phi/LaneSelect webs.
    if (wm.mode == WaveMode::SubgroupConvergent || is_pixel_indep) {
        exec_rbw_impl(m, g, st, /*protect_lockstep=*/false, /*exec_sload_lor_demand=*/true, /*diet_opt=*/true);
        if (m.passes_run & Pass_Fold) {
            if (!is_pixel_indep && (m.passes_run & Pass_Masks))
                pass_masks_inverse_ballot(m, g, st, /*full_opt=*/false);
            pass_fold(m, g, opts, st);
            if (b1_opt) {
                if (!is_pixel_indep && cse_b1_and_masks(m, g))
                    ever_changed = true;
                if (collapse_subsumed_lane_selects(m, g, st))
                    ever_changed = true;
            }
            exec_rbw_impl(m, g, st, /*protect_lockstep=*/false, /*exec_sload_lor_demand=*/true, /*diet_opt=*/true);
        }
    }

    return pre_changed || ever_changed;
}

} // namespace xlat::ir
