// Wave scan metadata, active-subgroup proofs, and cross-half v_xchg batch lowering for spv_wave.
#include "spv_wave_internal.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>
#include <unordered_set>

namespace xlat::ir::wave_detail {

bool is_wave_uniform_src(const SpvEmitCtx& ctx, ValueId v) {
    return (ctx.ir.passes_run & Pass_Uniformity) && v && v < ctx.ir.insts.size() &&
           ctx.ir.insts[v].scope >= Scope::ConsoleWave;
}

void ensure_wave_scan_meta(SpvEmitCtx& ctx) {
    const size_t ni = ctx.ir.insts.size();
    auto& use_cnt = ctx.writer_vec_cache["wave_use_cnt"];
    if (use_cnt.size() == ni)
        return;
    use_cnt.assign(ni, 0u);
    auto& body_pos = ctx.writer_vec_cache["wave_body_pos"];
    body_pos.assign(ni, UINT32_MAX);
    auto bump = [&](ValueId v) {
        if (v && v < ni)
            use_cnt[v]++;
    };
    bool need_wave_cfg_meta = false;
    for (BlockId b : ctx.ir.rpo) {
        const IrBlock& B = ctx.ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            const IrInst& ins = ctx.ir.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                bump(ins.extra[k]);
        }
        for (size_t i = 0; i < B.body.size(); i++) {
            const ValueId id = B.body[i];
            const IrInst& ins = ctx.ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            body_pos[id] = uint32_t(i);
            if (ins.op == Op::ReadFirstLane || ins.op == Op::ReadLane || ins.op == Op::MaskFirstOne)
                need_wave_cfg_meta = true;
            for (ValueId a : ins.args)
                bump(a);
            for (ValueId a : ins.extra)
                bump(a);
        }
        if (B.term && !(ctx.ir.insts[B.term].flags & IF_Dead)) {
            const IrInst& tm = ctx.ir.insts[B.term];
            for (ValueId a : tm.args)
                bump(a);
            for (ValueId a : tm.extra)
                bump(a);
        }
    }
    for (const ShellReturnState& sr : ctx.ir.shell_returns) {
        bump(sr.exec);
        bump(sr.scc);
        for (const auto& [r, rv] : sr.regs)
            bump(rv);
    }

    // Pre-scan single-use same-block MaskAny(bitwise-tree-with-MaskFromLane) ballot-fusion sites.
    // Sound in SubgroupConvergent (subgroup == full wave, non-pixel or compute_shell) and for half-local
    // WorkgroupLockstep MaskAny (which already evaluates OpGroupNonUniformAny over the current 32-lane half).
    auto& fused_skip = ctx.writer_vec_cache["wave_fused_skip"];
    auto& fused_any = ctx.writer_vec_cache["wave_fused_any"];
    fused_skip.assign(ni, 0);
    fused_any.assign(ni, 0);
    if (!ctx.is_quad_model && ctx.wave_mode != WaveMode::Independent &&
        (ctx.ir.stage != Stage::pixel || ctx.ir.compute_shell)) {
        const bool is_sg_conv = (ctx.wave_mode == WaveMode::SubgroupConvergent);
        const bool is_wg_lock = (ctx.wave_mode == WaveMode::WorkgroupLockstep && !ctx.single_half_lockstep);
        if (is_sg_conv || is_wg_lock) {
            for (BlockId b : ctx.ir.rpo) {
                const IrBlock& B = ctx.ir.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId id : B.body) {
                    const IrInst& ins = ctx.ir.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::MaskAny)
                        continue;
                    if (is_wg_lock && !((ins.flags & IF_HalfLocal) || ctx.is_half_local(id)))
                        continue;
                    const ValueId M = ins.args[0];
                    if (!M || M >= ni || ctx.is_lane_only_mask(M))
                        continue;
                    if (M < ctx.fused_ballot_skip.size() && ctx.fused_ballot_skip[M])
                        continue;
                    const IrInst& mi = ctx.ir.insts[M];
                    if (mi.op == Op::MaskConst || mi.op == Op::MaskEntry ||
                        (mi.op == Op::MaskFromLane && mi.block == b))
                        continue;

                    std::vector<ValueId> to_skip;
                    std::unordered_set<ValueId> seen;
                    bool has_mfl_leaf = false;
                    std::function<bool(ValueId, int)> can_fuse = [&](ValueId v, int depth) -> bool {
                        if (!v || v >= ni || depth > 5)
                            return false;
                        const IrInst& vi = ctx.ir.insts[v];
                        const bool one_same = (vi.block == b && use_cnt[v] == 1 &&
                                               !(v < ctx.spill_var.size() && ctx.spill_var[v]) && !fused_skip[v]);
                        if (vi.op == Op::Copy) {
                            if (one_same && seen.insert(v).second)
                                return can_fuse(vi.args[0], depth + 1);
                            return depth > 0;
                        }
                        if (vi.op == Op::MaskFromLane) {
                            if (one_same && !(v < ctx.fused_ballot_skip.size() && ctx.fused_ballot_skip[v]) &&
                                (!is_wg_lock || ctx.is_half_local(v) || is_wave_uniform_src(ctx, vi.args[0])) &&
                                seen.insert(v).second) {
                                has_mfl_leaf = true;
                                to_skip.push_back(v);
                                return true;
                            }
                            return depth > 0;
                        }
                        const bool is_bw = vi.op == Op::MaskAnd || vi.op == Op::MaskOr || vi.op == Op::MaskXor ||
                                           vi.op == Op::MaskAndN2 || vi.op == Op::MaskNot;
                        if (is_bw && one_same && !ctx.is_lane_only_mask(v) && seen.insert(v).second) {
                            to_skip.push_back(v);
                            if (vi.op == Op::MaskNot)
                                return can_fuse(vi.args[0], depth + 1);
                            return can_fuse(vi.args[0], depth + 1) && can_fuse(vi.args[1], depth + 1);
                        }
                        return depth > 0;
                    };
                    if (can_fuse(M, 0) && has_mfl_leaf) {
                        fused_any[id] = 1;
                        for (ValueId sv : to_skip)
                            fused_skip[sv] = 1;
                    }
                }
            }
        }
    }

    // Per-block subgroup-convergence & dominating non-zero MaskAny facts (for BroadcastFirst and non-zero
    // ReadFirstLane tightening). Skipped for quad-model / Independent where wave ops do not use subgroup shuffles.
    const size_t nb = ctx.ir.blocks.size();
    auto& blk_lane_div = ctx.writer_vec_cache["wave_blk_lane_div"];
    auto& blk_lifted_off = ctx.writer_vec_cache["wave_blk_lifted_off"];
    auto& blk_lifted_len = ctx.writer_vec_cache["wave_blk_lifted_len"];
    auto& blk_lifted_data = ctx.writer_vec_cache["wave_blk_lifted_data"];
    auto& blk_nz_mask = ctx.writer_vec_cache["wave_blk_nz_mask"];
    auto& blk_nz_hl = ctx.writer_vec_cache["wave_blk_nz_hl"];
    blk_lane_div.assign(nb, 1u);
    blk_lifted_off.assign(nb, 0u);
    blk_lifted_len.assign(nb, 0u);
    blk_lifted_data.clear();
    blk_nz_mask.assign(nb, 0u);
    blk_nz_hl.assign(nb, 0u);
    if (need_wave_cfg_meta && !ctx.is_quad_model && ctx.wave_mode != WaveMode::Independent && nb > 0 &&
        !ctx.ir.rpo.empty()) {
        std::vector<uint8_t> in_main(nb, 0);
        for (BlockId b : ctx.ir.rpo)
            if (b < nb && !ctx.ir.blocks[b].dead) {
                in_main[b] = 1;
                blk_lane_div[b] = 0u;
            }

        // 1. Dominating single-pred MaskAny / LNot(MaskAny) edges (for is_mask_known_nonzero).
        for (BlockId b : ctx.ir.rpo) {
            if (b >= nb || !in_main[b] || !ctx.ir.blocks[b].term)
                continue;
            const IrInst& tm = ctx.ir.insts[ctx.ir.blocks[b].term];
            if (tm.op != Op::CondBranch || (tm.flags & IF_ExecBranchLifted))
                continue;
            ValueId c = pred::strip_copy(ctx.ir, tm.args[0]);
            bool inv = false;
            if (const ValueId nc = pred::peel_b1_not(ctx.ir, c)) {
                inv = true;
                c = nc;
            }
            if (!c || c >= ni || ctx.ir.insts[c].op != Op::MaskAny)
                continue;
            const ValueId M = pred::strip_copy(ctx.ir, ctx.ir.insts[c].args[0]);
            if (!M)
                continue;
            const BlockId nz_succ = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
            if (nz_succ < nb && in_main[nz_succ] && ctx.ir.blocks[nz_succ].preds.size() == 1 &&
                ctx.ir.blocks[nz_succ].preds[0] == b) {
                blk_nz_mask[nz_succ] = M;
                const bool is_hl = ((ctx.ir.insts[c].flags & IF_HalfLocal) != 0) || ctx.is_half_local(c);
                blk_nz_hl[nz_succ] = is_hl ? 1u : 0u;
            }
        }

        // 2. Identify any non-subgroup-uniform CondBranch in main RPO and mark enclosed arm blocks.
        compute_subgroup_lane_div(ctx.ir, in_main, blk_lane_div, &blk_lifted_off, &blk_lifted_len, &blk_lifted_data);
    }
}

} // namespace xlat::ir::wave_detail

namespace xlat::ir {

void compute_subgroup_lane_div(const IrModule& ir, const std::vector<uint8_t>& in_main,
                               std::vector<uint32_t>& blk_lane_div, std::vector<uint32_t>* blk_lifted_off,
                               std::vector<uint32_t>* blk_lifted_len, std::vector<uint32_t>* blk_lifted_data,
                               const std::vector<uint8_t>* half_local_ops) {
    const size_t ni = ir.insts.size();
    const size_t nb = ir.blocks.size();
    blk_lane_div.assign(nb, 1u);
    if (blk_lifted_off)
        blk_lifted_off->assign(nb, 0u);
    if (blk_lifted_len)
        blk_lifted_len->assign(nb, 0u);
    if (blk_lifted_data)
        blk_lifted_data->clear();
    if (!nb || ir.rpo.empty())
        return;
    for (BlockId b : ir.rpo)
        if (b < nb && in_main[b])
            blk_lane_div[b] = 0u;

    auto is_hl_op = [&](ValueId v, const IrInst& u) -> bool {
        if (!half_local_ops)
            return false;
        return (u.flags & IF_HalfLocal) != 0 || (v < half_local_ops->size() && (*half_local_ops)[v] != 0);
    };
    // When checking 2-half lockstep convergence (`half_local_ops != nullptr`), a ConsoleWave-scoped value is identical
    // across both 32-lane halves iff it is not transitively fed by any half-local op (`hl_tainted`) and not a Phi
    // merging across half-split paths.
    std::vector<uint8_t> hl_tainted(half_local_ops ? ni : 0, 0);
    if (half_local_ops) {
        std::vector<std::vector<ValueId>> users(ni);
        std::vector<ValueId> wl;
        for (BlockId b : ir.rpo) {
            if (b >= nb || !in_main[b])
                continue;
            for (ValueId pid : ir.blocks[b].phis) {
                const IrInst& pi = ir.insts[pid];
                if (pi.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                    if (pi.extra[k] && pi.extra[k] < ni)
                        users[pi.extra[k]].push_back(pid);
            }
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& u = ir.insts[id];
                if (u.flags & IF_Dead)
                    continue;
                if (is_hl_op(id, u) && !hl_tainted[id]) {
                    hl_tainted[id] = 1;
                    wl.push_back(id);
                }
                for (ValueId a : u.args)
                    if (a && a < ni)
                        users[a].push_back(id);
                for (ValueId a : u.extra)
                    if (a && a < ni)
                        users[a].push_back(id);
            }
        }
        while (!wl.empty()) {
            const ValueId v = wl.back();
            wl.pop_back();
            for (ValueId usr : users[v]) {
                if (usr < ni && !hl_tainted[usr]) {
                    hl_tainted[usr] = 1;
                    wl.push_back(usr);
                }
            }
        }
    }
    auto is_sg_unif = [&](auto&& self, ValueId v, int depth) -> bool {
        if (!v || v >= ni || depth > 8)
            return false;
        v = pred::strip_copy(ir, v);
        const IrInst& u = ir.insts[v];
        if (u.op == Op::ConstBool || u.op == Op::Const32 || u.op == Op::Const64 || u.op == Op::MaskConst ||
            u.op == Op::MaskEntry)
            return true;
        if (half_local_ops) {
            if (hl_tainted[v])
                return false;
            if ((ir.passes_run & Pass_Uniformity) && u.scope >= Scope::Workgroup)
                return true;
            if ((ir.passes_run & Pass_Uniformity) && u.scope >= Scope::ConsoleWave && u.op != Op::Phi)
                return true;
        } else {
            if ((ir.passes_run & Pass_Uniformity) && u.scope >= Scope::ConsoleWave)
                return true;
        }
        if (u.op == Op::MaskAny || u.op == Op::WorkgroupAny)
            return true;
        if (u.op == Op::ReadFirstLane)
            return !u.args[1] || self(self, u.args[1], depth + 1);
        if (u.op == Op::LNot || u.op == Op::MaskNot || u.op == Op::MaskPopCount || u.op == Op::MaskFirstOne ||
            u.op == Op::MaskLo || u.op == Op::MaskHi || u.op == Op::Bitcast)
            return self(self, u.args[0], depth + 1);
        if (u.op == Op::LAnd || u.op == Op::LOr || u.op == Op::LXor || u.op == Op::ICmp || u.op == Op::ICmp64 ||
            u.op == Op::MaskEq || u.op == Op::MaskNe || u.op == Op::MaskAnd || u.op == Op::MaskOr ||
            u.op == Op::MaskXor || u.op == Op::MaskAndN2)
            return self(self, u.args[0], depth + 1) && self(self, u.args[1], depth + 1);
        if (u.op == Op::Select || u.op == Op::MaskSelect)
            return self(self, u.args[0], depth + 1) && self(self, u.args[1], depth + 1) &&
                   self(self, u.args[2], depth + 1);
        return false;
    };

    std::vector<BlockId> div_branches;
    for (BlockId b : ir.rpo) {
        if (b >= nb || !in_main[b] || !ir.blocks[b].term)
            continue;
        const IrInst& tm = ir.insts[ir.blocks[b].term];
        if (tm.op != Op::CondBranch || ir.blocks[b].succs.size() < 2)
            continue;
        if ((tm.flags & IF_ExecBranchLifted) || !is_sg_unif(is_sg_unif, tm.args[0], 0))
            div_branches.push_back(b);
    }

    if (div_branches.empty())
        return;

    // Cooper-Harvey-Kennedy immediate post-dominators over main RPO (virtual exit = nb).
    const uint32_t kExit = uint32_t(nb);
    const uint32_t kNo = 0xffffffffu;
    std::vector<std::vector<uint32_t>> rsucc(nb + 1);
    for (BlockId b : ir.rpo) {
        if (b >= nb || !in_main[b])
            continue;
        bool has_in = false;
        for (BlockId s : ir.blocks[b].succs) {
            if (s < nb && in_main[s]) {
                rsucc[s].push_back(b);
                has_in = true;
            }
        }
        if (!has_in)
            rsucc[kExit].push_back(b);
    }
    std::vector<uint8_t> rvis(nb + 1, 0);
    std::vector<uint32_t> rrpo;
    rrpo.reserve(nb + 1);
    std::vector<std::pair<uint32_t, size_t>> stk{{kExit, 0}};
    rvis[kExit] = 1;
    while (!stk.empty()) {
        auto& [u, idx] = stk.back();
        if (idx < rsucc[u].size()) {
            const uint32_t nx = rsucc[u][idx++];
            if (!rvis[nx]) {
                rvis[nx] = 1;
                stk.push_back({nx, 0});
            }
        } else {
            rrpo.push_back(u);
            stk.pop_back();
        }
    }
    std::reverse(rrpo.begin(), rrpo.end());
    std::vector<uint32_t> rpos(nb + 1, kNo);
    for (uint32_t i = 0; i < rrpo.size(); i++)
        rpos[rrpo[i]] = i;

    std::vector<uint32_t> ipdom(nb + 1, kNo);
    ipdom[kExit] = kExit;
    auto inter = [&](uint32_t a, uint32_t b) {
        while (a != b) {
            if (a == kNo || b == kNo || rpos[a] == kNo || rpos[b] == kNo)
                return kExit;
            while (rpos[a] > rpos[b]) {
                a = ipdom[a];
                if (a == kNo || rpos[a] == kNo)
                    return kExit;
            }
            while (rpos[b] > rpos[a]) {
                b = ipdom[b];
                if (b == kNo || rpos[b] == kNo)
                    return kExit;
            }
        }
        return a;
    };
    for (bool ch = true; ch;) {
        ch = false;
        for (uint32_t i = 1; i < rrpo.size(); i++) {
            const uint32_t u = rrpo[i];
            uint32_t nw = kNo;
            bool has_in = false;
            for (BlockId s : ir.blocks[u].succs) {
                if (s < nb && in_main[s]) {
                    has_in = true;
                    if (ipdom[s] != kNo)
                        nw = (nw == kNo) ? s : inter(s, nw);
                }
            }
            if (!has_in)
                nw = kExit;
            if (nw != kNo && ipdom[u] != nw) {
                ipdom[u] = nw;
                ch = true;
            }
        }
    }

    const bool want_preds = blk_lifted_off && blk_lifted_len && blk_lifted_data;
    std::vector<uint8_t> bad_div(want_preds ? nb : 0, 0);
    std::vector<std::vector<uint32_t>> lifted_preds(want_preds ? nb : 0);
    std::vector<uint8_t> side_mark(nb, 0);
    std::vector<BlockId> touched;
    std::vector<BlockId> wl;
    auto encode_pred = [&](ValueId raw_c, bool want_t) -> uint32_t {
        ValueId c = pred::strip_copy(ir, raw_c);
        for (int d = 0; d < 8; d++) {
            if (const ValueId nc = pred::peel_b1_not(ir, c)) {
                c = nc;
                want_t = !want_t;
                continue;
            }
            break;
        }
        return (c << 1) | (want_t ? 1u : 0u);
    };
    for (BlockId br : div_branches) {
        const IrInst& tm = ir.insts[ir.blocks[br].term];
        const bool is_lifted = (tm.flags & IF_ExecBranchLifted) != 0;
        const uint32_t J = ipdom[br];
        const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
        touched.clear();
        for (int k = 0; k < 2; k++) {
            const uint8_t bit = uint8_t(1u << k);
            const BlockId start = (k == 0) ? tk : fl;
            if (start >= nb || !in_main[start] || start == J)
                continue;
            wl.clear();
            wl.push_back(start);
            while (!wl.empty()) {
                const BlockId x = wl.back();
                wl.pop_back();
                if (x == J || x >= nb || !in_main[x] || (side_mark[x] & bit))
                    continue;
                if (!side_mark[x])
                    touched.push_back(x);
                side_mark[x] |= bit;
                for (BlockId s : ir.blocks[x].succs)
                    if (s != J && s < nb && in_main[s] && !(side_mark[s] & bit))
                        wl.push_back(s);
            }
        }
        for (BlockId x : touched) {
            blk_lane_div[x] = 1u;
            if (want_preds) {
                if (!is_lifted || J >= nb || side_mark[x] == 3u) {
                    bad_div[x] = 1u;
                } else if (!bad_div[x]) {
                    const bool on_taken = (side_mark[x] == 1u);
                    lifted_preds[x].push_back(encode_pred(tm.args[0], on_taken));
                }
            }
            side_mark[x] = 0;
        }
    }
    if (want_preds) {
        for (BlockId b : ir.rpo) {
            if (b >= nb || !in_main[b] || bad_div[b] || lifted_preds[b].empty())
                continue;
            (*blk_lifted_off)[b] = uint32_t(blk_lifted_data->size());
            (*blk_lifted_len)[b] = uint32_t(lifted_preds[b].size());
            blk_lifted_data->insert(blk_lifted_data->end(), lifted_preds[b].begin(), lifted_preds[b].end());
        }
    }
}

} // namespace xlat::ir

namespace xlat::ir::wave_detail {

bool subgroup_all_lanes_active(SpvEmitCtx& ctx, BlockId blk) {
    if (!is_full_subgroup_stage(ctx))
        return false;
    ensure_wave_scan_meta(ctx);
    const auto& lane_div = ctx.writer_vec_cache["wave_blk_lane_div"];
    return blk < lane_div.size() && lane_div[blk] == 0u;
}

// True iff `exec_vid` is provably bit-identical to the set of active Vulkan subgroup invocations in `blk`
// (both `exec ⊆ active` and `active ⊆ exec`), making `OpGroupNonUniformBroadcastFirst(Subgroup, src)` 100% exact.
bool exec_equals_active_subgroup(SpvEmitCtx& ctx, BlockId blk, ValueId exec_vid) {
    if (!is_full_subgroup_stage(ctx))
        return false;
    ensure_wave_scan_meta(ctx);
    const auto& lane_div = ctx.writer_vec_cache["wave_blk_lane_div"];
    if (blk >= lane_div.size())
        return false;
    if (lane_div[blk] == 0u)
        return is_const_all_ones_mask(ctx.ir, exec_vid) || is_lane0_mask_entry(ctx, exec_vid);

    // Inside one or more IF_ExecBranchLifted arms (with zero non-lifted divergent branches).
    const auto& loff = ctx.writer_vec_cache["wave_blk_lifted_off"];
    const auto& llen = ctx.writer_vec_cache["wave_blk_lifted_len"];
    const auto& ldata = ctx.writer_vec_cache["wave_blk_lifted_data"];
    if (blk >= llen.size() || llen[blk] == 0u || !exec_vid)
        return false;
    const uint32_t off = loff[blk], len = llen[blk];
    const ValueId E = pred::strip_copy(ctx.ir, exec_vid);
    if (!E)
        return false;

    // 1. Prove `exec ⊆ active`: for every enclosing lifted predicate `(p_i, want_true)`, `E => (p_i == want_true)`.
    for (uint32_t i = 0; i < len; i++) {
        const ValueId p = ValueId(ldata[off + i] >> 1);
        const bool want_t = (ldata[off + i] & 1u) != 0;
        pred::ImpState st;
        const bool ok =
            want_t ? pred::mask_imp_b1_impl(ctx.ir, E, p, 0, st) : pred::mask_imp_not_b1_impl(ctx.ir, E, p, 0, st);
        if (!ok)
            return false;
    }

    // 2. Prove `active ⊆ exec`: every conjunct of `E` must be implied by at least one enclosing lifted predicate
    //    (or be an all-ones mask / full-wave MaskEntry).
    auto pred_implies_mask = [&](auto&& self, ValueId m, int depth) -> bool {
        if (!m || depth > 8)
            return false;
        m = pred::strip_copy(ctx.ir, m);
        if (is_const_all_ones_mask(ctx.ir, m) || is_full_wave_mask_entry(ctx, m))
            return true;
        const IrInst& mi = ctx.ir.insts[m];
        if (mi.op == Op::MaskAnd)
            return self(self, mi.args[0], depth + 1) && self(self, mi.args[1], depth + 1);
        if (mi.op == Op::MaskFromLane) {
            const ValueId lb = pred::strip_copy(ctx.ir, mi.args[0]);
            auto pred_implies_b1 = [&](auto&& bself, ValueId b, int bdepth) -> bool {
                if (!b || bdepth > 8)
                    return false;
                b = pred::strip_copy(ctx.ir, b);
                bool cb = false;
                if (ctx.ir.is_const_bool(b, cb))
                    return cb;
                if (ctx.ir.insts[b].op == Op::LAnd)
                    return bself(bself, ctx.ir.insts[b].args[0], bdepth + 1) &&
                           bself(bself, ctx.ir.insts[b].args[1], bdepth + 1);
                if (ctx.ir.insts[b].op == Op::MaskLaneBit)
                    return self(self, ctx.ir.insts[b].args[0], depth + 1);
                for (uint32_t i = 0; i < len; i++) {
                    const ValueId p = ValueId(ldata[off + i] >> 1);
                    const bool want_t = (ldata[off + i] & 1u) != 0;
                    if (want_t) {
                        pred::ImpState st;
                        if (pred::b1_imp_b1_impl(ctx.ir, p, b, 0, st))
                            return true;
                    } else if (const ValueId nb = pred::peel_b1_not(ctx.ir, b)) {
                        pred::ImpState st;
                        if (pred::b1_imp_b1_impl(ctx.ir, nb, p, 0, st))
                            return true;
                    }
                }
                return false;
            };
            return pred_implies_b1(pred_implies_b1, lb, 0);
        }
        for (uint32_t i = 0; i < len; i++) {
            const ValueId p = ValueId(ldata[off + i] >> 1);
            const bool want_t = (ldata[off + i] & 1u) != 0;
            if (want_t) {
                pred::ImpState st;
                if (pred::b1_imp_mask_impl(ctx.ir, p, m, 0, st))
                    return true;
            } else {
                if (const ValueId nm = pred::peel_mask_not(ctx.ir, m)) {
                    pred::ImpState st;
                    if (pred::mask_imp_b1_impl(ctx.ir, nm, p, 0, st))
                        return true;
                }
            }
        }
        return false;
    };
    return pred_implies_mask(pred_implies_mask, E, 0);
}

// True iff mask `M` is guaranteed non-zero on entry to `blk` (wave-wide when `!half_only`, or within the current
// 32-lane half when `half_only == true`).
bool is_mask_known_nonzero_impl(SpvEmitCtx& ctx, BlockId blk, ValueId M, bool half_only, std::vector<ValueId>& vis_phi,
                                int depth) {
    if (!M || M >= ctx.ir.insts.size() || depth > 8)
        return false;
    M = pred::strip_copy(ctx.ir, M);
    if (is_const_all_ones_mask(ctx.ir, M))
        return true;
    if (!ctx.ir.compute_shell && ctx.ir.v_exec_init) {
        const bool entry_ok =
            !half_only || ctx.ir.stage == Stage::mesh ||
            (ctx.ir.stage == Stage::compute && (ctx.ir.group[0] * ctx.ir.group[1] * ctx.ir.group[2]) >= 64u &&
             ((ctx.ir.group[0] * ctx.ir.group[1] * ctx.ir.group[2]) % 64u) == 0u);
        if (entry_ok) {
            pred::ImpState st;
            if (pred::mask_sub_mask_impl(ctx.ir, ctx.ir.v_exec_init, M, 0, st))
                return true;
        }
    }
    ensure_wave_scan_meta(ctx);
    const auto& nz_mask = ctx.writer_vec_cache["wave_blk_nz_mask"];
    const auto& nz_hl = ctx.writer_vec_cache["wave_blk_nz_hl"];
    const size_t nb = ctx.ir.blocks.size();
    uint32_t cur = blk;
    uint32_t guard = 0;
    while (cur < nb && cur < ctx.g.blocks.size() && ++guard <= nb) {
        if (cur < nz_mask.size() && nz_mask[cur] && (!half_only || nz_hl[cur])) {
            pred::ImpState st;
            if (pred::mask_sub_mask_impl(ctx.ir, nz_mask[cur], M, 0, st))
                return true;
        }
        const uint32_t p = ctx.g.blocks[cur].idom;
        if (p == cur || p >= nb)
            break;
        cur = p;
    }
    const IrInst& mi = ctx.ir.insts[M];
    if (mi.op == Op::Phi && !mi.extra.empty() && mi.block < ctx.g.blocks.size() && blk < ctx.g.blocks.size() &&
        ctx.g.dominates(mi.block, blk)) {
        if (std::find(vis_phi.begin(), vis_phi.end(), M) != vis_phi.end())
            return true;
        const BlockId H = mi.block;
        bool has_non_back = false;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            if (!ctx.g.is_back(mi.extra[k + 1], H)) {
                has_non_back = true;
                break;
            }
        }
        if (!has_non_back)
            return false;
        vis_phi.push_back(M);
        bool all_ok = true;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            const ValueId vk = pred::strip_copy(ctx.ir, mi.extra[k]);
            const BlockId pr = mi.extra[k + 1];
            if (!vk || pr >= nb || ctx.ir.blocks[pr].dead) {
                all_ok = false;
                break;
            }
            bool edge_ok = false;
            if (ctx.ir.blocks[pr].term) {
                const IrInst& tm = ctx.ir.insts[ctx.ir.blocks[pr].term];
                if (tm.op == Op::CondBranch && !(tm.flags & IF_ExecBranchLifted)) {
                    ValueId c = pred::strip_copy(ctx.ir, tm.args[0]);
                    bool inv = false;
                    if (const ValueId nc = pred::peel_b1_not(ctx.ir, c)) {
                        inv = true;
                        c = nc;
                    }
                    if (c && ctx.ir.insts[c].op == Op::MaskAny) {
                        const bool is_hl = ((ctx.ir.insts[c].flags & IF_HalfLocal) != 0) || ctx.is_half_local(c);
                        const BlockId nz_s = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
                        if (nz_s == H && (!half_only || is_hl)) {
                            pred::ImpState st;
                            if (pred::mask_sub_mask_impl(ctx.ir, ctx.ir.insts[c].args[0], vk, 0, st))
                                edge_ok = true;
                        }
                    }
                }
            }
            if (!edge_ok && !is_mask_known_nonzero_impl(ctx, pr, vk, half_only, vis_phi, depth + 1)) {
                all_ok = false;
                break;
            }
        }
        vis_phi.pop_back();
        if (all_ok)
            return true;
    }
    return false;
}

bool is_mask_known_nonzero(SpvEmitCtx& ctx, BlockId blk, ValueId M, bool half_only) {
    std::vector<ValueId> vis_phi;
    return is_mask_known_nonzero_impl(ctx, blk, M, half_only, vis_phi, 0);
}

// Compute `(sub_lane_0_31, want_hi_0_1)` for a wave64 mask `ev` with a SINGLE FindILsb (picking lo if lo != 0 else
// hi), eliding the empty-mask fallback Select when `exec_vid` is proven non-zero at `blk`.
void emit_wave64_first_lane_parts(SpvEmitCtx& ctx, BlockId blk, ValueId exec_vid, uint32_t ev, uint32_t& sub_lane_out,
                                  uint32_t& want_hi_out) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t b1 = ctx.t_bool;
    const uint32_t lo = ctx.mask_lo(ev), hi = ctx.mask_hi(ev);
    const uint32_t lo_nz = ctx.bin_op(spv::OpINotEqual, b1, lo, ctx.c32(0));
    const uint32_t word = ctx.sel(u32, lo_nz, lo, hi);
    const uint32_t fl = ctx.glsl(G_FindILsb, u32, {word});
    if (is_mask_known_nonzero(ctx, blk, exec_vid, /*half_only=*/false)) {
        sub_lane_out = fl;
        want_hi_out = ctx.sel(u32, lo_nz, ctx.c32(0), ctx.c32(1));
    } else {
        const uint32_t word_nz = ctx.bin_op(spv::OpINotEqual, b1, word, ctx.c32(0));
        sub_lane_out = ctx.sel(u32, word_nz, fl, ctx.c32(0));
        want_hi_out = ctx.sel(u32, lo_nz, ctx.c32(0), ctx.sel(u32, word_nz, ctx.c32(1), ctx.c32(0)));
    }
}

uint32_t emit_xchg_read_half_val(SpvEmitCtx& ctx, uint32_t shuf_u32, uint32_t want_hi) {
    const uint32_t u32 = ctx.t_u32;
    const uint32_t b1 = ctx.t_bool;
    const uint32_t my_half = ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_half});
    const uint32_t is_sg0 =
        ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31)), ctx.c32(0));
    const uint32_t writer = ctx.bin_op(spv::OpLogicalAnd, b1, is_sg0, ctx.bin_op(spv::OpIEqual, b1, my_half, want_hi));
    const uint32_t arr = ctx.ensure_xchg();
    const uint32_t wbase = ctx.xchg_bank_wbase();
    const uint32_t slot = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Workgroup, u32), {arr, wbase});
    const uint32_t tlbl = ctx.m.id(), mlbl = ctx.m.id();
    ctx.m.op0(spv::OpSelectionMerge, {mlbl, 0});
    ctx.m.op0(spv::OpBranchConditional, {writer, tlbl, mlbl});
    ctx.m.label(tlbl);
    ctx.wg_store_u32(slot, shuf_u32);
    ctx.m.op0(spv::OpBranch, {mlbl});
    ctx.m.label(mlbl);
    ctx.emit_xchg_barrier();
    const uint32_t res = ctx.wg_load_u32(slot);
    ctx.cur_gen++;
    return res;
}

ValueId strip_bc(const IrModule& ir, ValueId v) {
    for (int d = 0; d < 8 && v && v < ir.insts.size(); d++) {
        const Op op = ir.insts[v].op;
        if (op == Op::Copy || op == Op::Bitcast)
            v = ir.insts[v].args[0];
        else
            break;
    }
    return v;
}

bool is_commutative_half_reduce(const IrInst& ins) {
    if (ins.imm != 0 || ins.sub != 0)
        return false;
    switch (ins.op) {
    case Op::IOr:
    case Op::IAnd:
    case Op::IXor:
    case Op::IAdd:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
    case Op::FAdd:
    case Op::FMin:
    case Op::FMax:
        return true;
    default:
        return false;
    }
}

// Match the standard RDNA2 wave64 cross-half reduction idiom inside one basic block:
//   r1 = ReadLane(x, 32)  (or 0)
//   c  = CommutativeOp(x, r1)        (through optional single-use Bitcast/Copy)
//   r2 = ReadLane(c, 0)   (or 32)
// where r1, c, and any intermediate Bitcast/Copy each have use_count == 1 in the entire module.
// Half-swap exchanges x[0] <-> x[32] in ONE Workgroup barrier so both halves compute the identical
// combined result in subgroup lane 0, turning r2 into a zero-barrier intra-subgroup shuffle(c, 0)!
bool match_half_swap_pair(SpvEmitCtx& ctx, ValueId r1_id, ValueId& out_r2_id, bool allow_f16_add) {
    ensure_wave_scan_meta(ctx);
    const auto& use_cnt = ctx.writer_vec_cache["wave_use_cnt"];
    const auto& body_pos = ctx.writer_vec_cache["wave_body_pos"];
    if (!r1_id || r1_id >= ctx.ir.insts.size() || use_cnt[r1_id] != 1)
        return false;
    const IrInst& r1 = ctx.ir.insts[r1_id];
    if (r1.op != Op::ReadLane || r1.block >= ctx.ir.blocks.size())
        return false;
    uint32_t l1 = 0;
    if (!ctx.ir.is_const32(r1.args[1], l1))
        return false;
    l1 &= 63u;
    if (l1 != 32u && l1 != 0u)
        return false;
    const uint32_t pos = body_pos[r1_id];
    if (pos == UINT32_MAX)
        return false;
    const auto& body = ctx.ir.blocks[r1.block].body;
    const size_t limit = std::min(body.size(), size_t(pos) + 10u);
    const ValueId x_root = strip_bc(ctx.ir, r1.args[0]);
    ValueId cur = r1_id;
    ValueId comb_id = 0;
    size_t k = size_t(pos) + 1u;
    for (; k < limit; k++) {
        const ValueId id = body[k];
        const IrInst& ins = ctx.ir.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] == cur) {
            if (use_cnt[id] != 1)
                return false;
            cur = id;
            continue;
        }
        const bool plain_f16_add = allow_f16_add && ins.op == Op::F16Add && ins.ty == Ty::U32 && ins.sub == 0 &&
                                   ins.fp_mode == 0 && !f16_opsel(ins.imm) && !f16_neg(ins.imm) && !f16_abs(ins.imm) &&
                                   !f16_clamp(ins.imm) && !f16_is_sdwa(ins.imm) && f16_keep_hi(ins.imm);
        if ((is_commutative_half_reduce(ins) || plain_f16_add) && (ins.args[0] == cur || ins.args[1] == cur)) {
            const ValueId other = (ins.args[0] == cur) ? ins.args[1] : ins.args[0];
            if (plain_f16_add && ins.args[2] != other)
                return false;
            if (strip_bc(ctx.ir, other) != x_root || use_cnt[id] != 1)
                return false;
            comb_id = id;
            cur = id;
            k++;
            break;
        }
    }
    if (!comb_id)
        return false;
    for (; k < limit; k++) {
        const ValueId id = body[k];
        const IrInst& ins = ctx.ir.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] == cur) {
            if (use_cnt[id] != 1)
                return false;
            cur = id;
            continue;
        }
        if (ins.op == Op::ReadLane && ins.args[0] == cur) {
            uint32_t l2 = 0;
            if (ctx.ir.is_const32(ins.args[1], l2) && (l2 & 63u) == (l1 ^ 32u)) {
                out_r2_id = id;
                return true;
            }
            return false;
        }
    }
    return false;
}

uint16_t wave_icmp_opcode(CmpPred p, bool sig) {
    switch (p) {
    case CmpPred::EQ:
        return spv::OpIEqual;
    case CmpPred::NE:
        return spv::OpINotEqual;
    case CmpPred::LT:
        return sig ? uint16_t(OpSLessThan) : uint16_t(spv::OpULessThan);
    case CmpPred::LE:
        return sig ? uint16_t(OpSLessThanEqual) : uint16_t(spv::OpULessThanEqual);
    case CmpPred::GT:
        return sig ? uint16_t(OpSGreaterThan) : uint16_t(spv::OpUGreaterThan);
    case CmpPred::GE:
        return sig ? uint16_t(OpSGreaterThanEqual) : uint16_t(spv::OpUGreaterThanEqual);
    default:
        return 0;
    }
}

// Lazily allocate a double-buffered Workgroup scratch u32[2 * kBatchSlots * xchg_waves_] for multi-op
// cross-half batches needing 3..8 u32 slots per wave, reporting its exact bytes via wg_any_bytes.

uint32_t xchg_batch_bank_wbase(SpvEmitCtx& ctx, uint32_t& out_arr) {
    ctx.ensure_xchg();
    const uint32_t u32 = ctx.t_u32;
    const uint32_t nwaves = std::max(1u, ctx.xchg_waves_);
    uint32_t arr = 0;
    if (auto it = ctx.writer_cache.find("xchg_batch_arr"); it != ctx.writer_cache.end()) {
        arr = it->second;
    } else {
        arr = ctx.add_workgroup_var(ctx.m.t_array_plain(u32, 2u * kBatchSlots * nwaves));
        ctx.writer_cache["xchg_batch_arr"] = arr;
        ctx.writer_cache["wg_any_bytes"] += 2u * kBatchSlots * nwaves * 4u;
    }
    uint32_t gen = 0;
    if (auto it = ctx.writer_cache.find("xchg_batch_gen"); it != ctx.writer_cache.end()) {
        gen = it->second;
    } else {
        gen = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpVariable,
                         {ctx.m.t_ptr(spv::Private, u32), gen, spv::Private, ctx.c32(0)});
        ctx.interface.push_back(gen);
        ctx.writer_cache["xchg_batch_gen"] = gen;
    }
    out_arr = arr;
    const uint32_t bank_off = ctx.m.op(spv::OpLoad, u32, {gen});
    ctx.m.op0(spv::OpStore, {gen, ctx.bin_op(spv::OpBitwiseXor, u32, bank_off, ctx.c32(kBatchSlots * nwaves))});
    if (ctx.v_wave_idx && nwaves > 1) {
        const uint32_t woff =
            ctx.bin_op(spv::OpShiftLeftLogical, u32, ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_idx}), ctx.c32(3));
        return ctx.bin_op(spv::OpIAdd, u32, bank_off, woff);
    }
    return bank_off;
}

// Same-block cross-half batching & half-swap lowering for WorkgroupLockstep (wave64 on 2x32 subgroups).
// Coalesces independent MaskFromLane / ReadFirstLane / ReadLane / HalfSwap ops within one basic block
// into a SINGLE Workgroup barrier, and lowers ReadLane(x, 32) -> comb(x, r1) -> ReadLane(c, 0) to a
// single-barrier half-swap + zero-barrier intra-subgroup shuffle.
bool try_emit_xchg_batch(SpvEmitCtx& ctx, ValueId first_id, const IrInst& first_ins) {
    if (ctx.wave_mode != WaveMode::WorkgroupLockstep || ctx.is_quad_model || ctx.single_half_lockstep ||
        ctx.ir.wave != 64)
        return false;
    if (ctx.ir.stage == Stage::mesh && ctx.mesh_workgroup_size == 32 && ctx.v_wave_half)
        return false;
    ensure_wave_scan_meta(ctx);
    const auto& body_pos = ctx.writer_vec_cache["wave_body_pos"];
    if (first_id >= body_pos.size() || body_pos[first_id] == UINT32_MAX || first_ins.block >= ctx.ir.blocks.size())
        return false;

    const BlockId blk = first_ins.block;
    const uint32_t pos = body_pos[first_id];
    const auto& body = ctx.ir.blocks[blk].body;
    const uint32_t slot_cap = (ctx.ir.lds_bytes > 28672u) ? 2u : kBatchSlots;

    enum class BKind : uint8_t { MaskFromLane, ReadFirstLane, ReadLane, HalfSwap };
    struct BItem {
        ValueId id = 0;
        BKind kind = BKind::ReadLane;
        ValueId arg0 = 0;
        ValueId arg1 = 0;
        ValueId r2_id = 0; // HalfSwap partner ReadLane
        uint32_t slot_off = 0;
        uint32_t slots = 1;
        uint32_t pre_val = 0;
        uint32_t want_hi = 0; // for ReadFirstLane/ReadLane
    };

    auto in_gap = [&](ValueId v) -> bool {
        return v && v < ctx.ir.insts.size() && ctx.ir.insts[v].block == blk && body_pos[v] != UINT32_MAX &&
               body_pos[v] >= pos;
    };

    // Check if value `v` is already available before `pos` or can be purely computed from pre-`pos` values
    // using register-only integer/bool/select/mask ops (never mutating ctx.block_val or reading memory).
    auto can_eval_pure = [&](auto&& self, ValueId v, std::unordered_set<ValueId>& vis, int& budget) -> bool {
        if (!in_gap(v))
            return true;
        if (vis.count(v))
            return true;
        if (budget <= 0)
            return false;
        const IrInst& ci = ctx.ir.insts[v];
        if (ci.flags & IF_Dead)
            return false;
        switch (ci.op) {
        case Op::Copy:
        case Op::LNot:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        case Op::Bitcast:
            if (ci.ty != Ty::U32 && ci.ty != Ty::F32)
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::MbcntLo:
        case Op::MbcntHi:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget);
        case Op::ICmp: {
            if (ci.args[0] >= ctx.ir.insts.size() || ctx.ir.insts[ci.args[0]].ty != Ty::U32)
                return false;
            const CmpPred p = CmpPred(ci.sub & 0xfu);
            if (p != CmpPred::F && p != CmpPred::T && !wave_icmp_opcode(p, ((ci.sub >> 4) & 1u) != 0))
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget);
        }
        case Op::INot:
            if (ci.ty != Ty::U32)
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        case Op::IAdd:
        case Op::ISub:
        case Op::IMul:
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor:
        case Op::IAndN2:
        case Op::IOrN2:
        case Op::IShl:
        case Op::ILShr:
        case Op::IAShr:
            if (ci.ty != Ty::U32)
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget);
        case Op::IAndOr:
            if (ci.ty != Ty::U32)
                return false;
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget) &&
                   self(self, ci.args[2], vis, budget);
        case Op::Select:
        case Op::LaneSelect:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget) && self(self, ci.args[1], vis, budget) &&
                   self(self, ci.args[2], vis, budget);
        case Op::MaskFirstOne:
            budget--;
            vis.insert(v);
            return self(self, ci.args[0], vis, budget);
        default:
            return false;
        }
    };

    std::vector<BItem> items;
    std::unordered_set<ValueId> skip_r2;
    uint32_t total_slots = 0;

    auto classify_op = [&](ValueId id, const IrInst& ins, BItem& out) -> bool {
        if (ins.op == Op::MaskFromLane) {
            if ((id < ctx.fused_ballot_skip.size() && ctx.fused_ballot_skip[id]) || ctx.is_lane_only_mask(id))
                return false;
            if (ctx.is_half_local(id))
                return false;
            if (!ctx.ir.compute_shell && is_wave_uniform_src(ctx, ins.args[0]))
                return false;
            out.id = id;
            out.kind = BKind::MaskFromLane;
            out.arg0 = ins.args[0];
            out.slots = 2;
            return true;
        }
        if (ins.op == Op::ReadFirstLane) {
            if (ctx.is_half_local(id) || is_wave_uniform_src(ctx, ins.args[0]))
                return false;
            out.id = id;
            out.kind = BKind::ReadFirstLane;
            out.arg0 = ins.args[0];
            out.arg1 = ins.args[1];
            out.slots = 1;
            return true;
        }
        if (ins.op == Op::ReadLane) {
            if (ctx.is_half_local(id) || is_wave_uniform_src(ctx, ins.args[0]))
                return false;
            if (skip_r2.count(id))
                return false;
            out.id = id;
            out.arg0 = ins.args[0];
            out.arg1 = ins.args[1];
            ValueId r2 = 0;
            if (match_half_swap_pair(ctx, id, r2)) {
                out.kind = BKind::HalfSwap;
                out.r2_id = r2;
                out.slots = 2;
            } else {
                out.kind = BKind::ReadLane;
                out.slots = 1;
            }
            return true;
        }
        return false;
    };

    BItem item0;
    if (!classify_op(first_id, first_ins, item0))
        return false;
    item0.slot_off = 0;
    total_slots = item0.slots;
    if (item0.r2_id)
        skip_r2.insert(item0.r2_id);
    items.push_back(item0);

    const size_t scan_end = std::min(body.size(), size_t(pos) + 33u);
    for (size_t k = size_t(pos) + 1u; k < scan_end && total_slots < slot_cap; k++) {
        const ValueId cid = body[k];
        const IrInst& cins = ctx.ir.insts[cid];
        if (cins.flags & IF_Dead)
            continue;
        if (cins.op == Op::Barrier || cins.op == Op::WorkgroupAny || cins.op == Op::Return || cins.op == Op::Branch ||
            cins.op == Op::CondBranch || cins.op == Op::RayQuery || cins.op == Op::RayQueryInit ||
            cins.op == Op::RayQueryProceed || cins.op == Op::RayQueryConfirm)
            break;
        if (cins.op != Op::MaskFromLane && cins.op != Op::ReadFirstLane && cins.op != Op::ReadLane)
            continue;
        if (ctx.writer_cache.count("xpre:" + std::to_string(cid)) ||
            ctx.writer_cache.count("xhalf_bcast:" + std::to_string(cid)))
            continue;
        BItem cand;
        if (!classify_op(cid, cins, cand) || cand.kind != item0.kind)
            continue;
        if (total_slots + cand.slots > slot_cap)
            continue;
        std::unordered_set<ValueId> vis;
        int budget = 16;
        bool ok = can_eval_pure(can_eval_pure, cand.arg0, vis, budget);
        if (ok && cand.arg1)
            ok = can_eval_pure(can_eval_pure, cand.arg1, vis, budget);
        if (!ok)
            continue;
        cand.slot_off = total_slots;
        total_slots += cand.slots;
        if (cand.r2_id)
            skip_r2.insert(cand.r2_id);
        items.push_back(cand);
    }

    if (items.size() == 1 && items[0].kind != BKind::HalfSwap)
        return false;

    const uint32_t u32 = ctx.t_u32;
    const uint32_t u64 = ctx.t_u64;
    const uint32_t b1 = ctx.t_bool;

    // Local pure evaluator for gap dependencies (never mutates ctx.block_val / ctx.spill_var).
    std::unordered_map<ValueId, uint32_t> local_vals;
    auto eval_val = [&](auto&& self, ValueId v) -> uint32_t {
        if (!in_gap(v))
            return ctx.val(v);
        if (auto it = local_vals.find(v); it != local_vals.end())
            return it->second;
        const IrInst& ci = ctx.ir.insts[v];
        uint32_t res = 0;
        auto sh_mod31 = [&](ValueId sv) {
            uint32_t cv = 0;
            if (ctx.ir.is_const32(sv, cv) && cv <= 31u)
                return self(self, sv);
            return ctx.bin_op(spv::OpBitwiseAnd, u32, self(self, sv), ctx.c32(31));
        };
        switch (ci.op) {
        case Op::Copy:
            res = self(self, ci.args[0]);
            break;
        case Op::Bitcast:
            res = ctx.bitcast(ctx.spv_type(ci.ty), self(self, ci.args[0]));
            break;
        case Op::LNot:
            res = ctx.un_op(spv::OpLogicalNot, b1, self(self, ci.args[0]));
            break;
        case Op::LAnd:
            res = ctx.bin_op(spv::OpLogicalAnd, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::LOr:
            res = ctx.bin_op(spv::OpLogicalOr, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::LXor:
            res = ctx.bin_op(spv::OpLogicalNotEqual, b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::ICmp: {
            const CmpPred p = CmpPred(ci.sub & 0xfu);
            const bool sig = ((ci.sub >> 4) & 1u) != 0;
            if (p == CmpPred::F || p == CmpPred::T)
                res = ctx.cbool(p == CmpPred::T);
            else
                res = ctx.bin_op(wave_icmp_opcode(p, sig), b1, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        }
        case Op::INot:
            res = ctx.un_op(spv::OpNot, u32, self(self, ci.args[0]));
            break;
        case Op::IAdd:
            res = ctx.bin_op(spv::OpIAdd, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::ISub:
            res = ctx.bin_op(spv::OpISub, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::IMul:
            res = ctx.bin_op(spv::OpIMul, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::IAnd:
            res = ctx.bin_op(spv::OpBitwiseAnd, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::IOr:
            res = ctx.bin_op(spv::OpBitwiseOr, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::IXor:
            res = ctx.bin_op(spv::OpBitwiseXor, u32, self(self, ci.args[0]), self(self, ci.args[1]));
            break;
        case Op::IAndN2:
            res = ctx.bin_op(spv::OpBitwiseAnd, u32, self(self, ci.args[0]),
                             ctx.un_op(spv::OpNot, u32, self(self, ci.args[1])));
            break;
        case Op::IOrN2:
            res = ctx.bin_op(spv::OpBitwiseOr, u32, self(self, ci.args[0]),
                             ctx.un_op(spv::OpNot, u32, self(self, ci.args[1])));
            break;
        case Op::IAndOr:
            res = ctx.bin_op(spv::OpBitwiseOr, u32,
                             ctx.bin_op(spv::OpBitwiseAnd, u32, self(self, ci.args[0]), self(self, ci.args[1])),
                             self(self, ci.args[2]));
            break;
        case Op::IShl:
            res = ctx.bin_op(spv::OpShiftLeftLogical, u32, self(self, ci.args[0]), sh_mod31(ci.args[1]));
            break;
        case Op::ILShr:
            res = ctx.bin_op(spv::OpShiftRightLogical, u32, self(self, ci.args[0]), sh_mod31(ci.args[1]));
            break;
        case Op::IAShr:
            res = ctx.bin_op(spv::OpShiftRightArithmetic, u32, self(self, ci.args[0]), sh_mod31(ci.args[1]));
            break;
        case Op::Select:
        case Op::LaneSelect:
            res = ctx.sel(ctx.spv_type(ci.ty), self(self, ci.args[0]), self(self, ci.args[1]), self(self, ci.args[2]));
            break;
        case Op::MaskFirstOne: {
            const uint32_t mv = self(self, ci.args[0]);
            const uint32_t lo = ctx.mask_lo(mv), hi = ctx.mask_hi(mv);
            const uint32_t lo_nz = ctx.bin_op(spv::OpINotEqual, b1, lo, ctx.c32(0));
            const uint32_t word = ctx.sel(u32, lo_nz, lo, hi);
            const uint32_t fl = ctx.glsl(G_FindILsb, u32, {word});
            if (is_mask_known_nonzero(ctx, blk, ci.args[0], /*half_only=*/false)) {
                res = ctx.sel(u32, lo_nz, fl, ctx.bin_op(spv::OpIAdd, u32, fl, ctx.c32(32)));
            } else {
                const uint32_t hi_pos = ctx.sel(u32, ctx.bin_op(spv::OpINotEqual, b1, hi, ctx.c32(0)),
                                                ctx.bin_op(spv::OpIAdd, u32, fl, ctx.c32(32)), ctx.c32(~0u));
                res = ctx.sel(u32, lo_nz, fl, hi_pos);
            }
            break;
        }
        case Op::MbcntLo:
        case Op::MbcntHi: {
            const uint32_t mask = self(self, ci.args[0]), acc = self(self, ci.args[1]);
            res = emit_mbcnt(ctx, ci, mask, acc);
            break;
        }
        default:
            break;
        }
        local_vals[v] = res;
        return res;
    };

    ctx.m.capability(spv::CapGroupNonUniform);
    std::unordered_map<ValueId, std::pair<uint32_t, uint32_t>> rfl_first_cache; // exec_vid -> (sub_lane, want_hi)
    for (BItem& it : items) {
        if (it.kind == BKind::MaskFromLane) {
            ctx.m.capability(spv::CapGroupNonUniformBallot);
            const uint32_t v4 = ctx.m.t_vec(u32, 4);
            const uint32_t bal =
                ctx.m.op(spv::OpGroupNonUniformBallot, v4, {ctx.c32(spv::ScopeSubgroup), eval_val(eval_val, it.arg0)});
            it.pre_val = ctx.m.op(spv::OpCompositeExtract, u32, {bal, 0});
        } else if (it.kind == BKind::HalfSwap) {
            const uint32_t src_v = eval_val(eval_val, it.arg0);
            if (subgroup_all_lanes_active(ctx, blk)) {
                it.pre_val = emit_broadcast_first_u32(ctx, src_v);
            } else {
                ctx.m.capability(spv::CapGroupNonUniformShuffle);
                it.pre_val =
                    ctx.m.op(spv::OpGroupNonUniformShuffle, u32, {ctx.c32(spv::ScopeSubgroup), src_v, ctx.c32(0)});
            }
            ctx.writer_cache["xhalf_bcast:" + std::to_string(it.r2_id)] = 1u;
        } else if (it.kind == BKind::ReadFirstLane) {
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            uint32_t sub_lane = 0, want_hi = 0;
            if (auto cit = rfl_first_cache.find(it.arg1); cit != rfl_first_cache.end()) {
                sub_lane = cit->second.first;
                want_hi = cit->second.second;
            } else {
                const uint32_t ev = eval_val(eval_val, it.arg1);
                emit_wave64_first_lane_parts(ctx, blk, it.arg1, ev, sub_lane, want_hi);
                rfl_first_cache[it.arg1] = {sub_lane, want_hi};
            }
            it.pre_val = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                                  {ctx.c32(spv::ScopeSubgroup), eval_val(eval_val, it.arg0), sub_lane});
            it.want_hi = want_hi;
        } else { // ReadLane
            ctx.m.capability(spv::CapGroupNonUniformShuffle);
            const uint32_t lane_u32 = eval_val(eval_val, it.arg1);
            const uint32_t sub_lane = ctx.bin_op(spv::OpBitwiseAnd, u32, lane_u32, ctx.c32(31));
            it.want_hi = ctx.bin_op(spv::OpBitwiseAnd, u32,
                                    ctx.bin_op(spv::OpShiftRightLogical, u32, lane_u32, ctx.c32(5)), ctx.c32(1));
            it.pre_val = ctx.m.op(spv::OpGroupNonUniformShuffle, u32,
                                  {ctx.c32(spv::ScopeSubgroup), eval_val(eval_val, it.arg0), sub_lane});
        }
    }

    uint32_t arr = 0;
    uint32_t wbase = 0;
    if (total_slots <= 2u) {
        arr = ctx.ensure_xchg();
        wbase = ctx.xchg_bank_wbase();
    } else {
        wbase = xchg_batch_bank_wbase(ctx, arr);
    }

    const uint32_t p_wg_u32 = ctx.m.t_ptr(spv::Workgroup, u32);
    const uint32_t my_half = ctx.m.op(spv::OpLoad, u32, {ctx.v_wave_half});
    const uint32_t is_sg0 =
        ctx.bin_op(spv::OpIEqual, b1, ctx.bin_op(spv::OpBitwiseAnd, u32, ctx.lane_id(), ctx.c32(31)), ctx.c32(0));
    auto slot_ptr = [&](uint32_t off) {
        const uint32_t idx = off ? ctx.bin_op(spv::OpIAdd, u32, wbase, ctx.c32(off)) : wbase;
        return ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, idx});
    };
    auto slot_ptr_dyn = [&](uint32_t off, uint32_t dyn) {
        const uint32_t base_off = off ? ctx.bin_op(spv::OpIAdd, u32, wbase, ctx.c32(off)) : wbase;
        return ctx.m.op(spv::OpAccessChain, p_wg_u32, {arr, ctx.bin_op(spv::OpIAdd, u32, base_off, dyn)});
    };

    // Single guarded write region for all items in the batch.
    {
        const uint32_t tl = ctx.m.id(), ml = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {ml, 0});
        ctx.m.op0(spv::OpBranchConditional, {is_sg0, tl, ml});
        ctx.m.label(tl);
        for (const BItem& it : items) {
            if (it.kind == BKind::MaskFromLane || it.kind == BKind::HalfSwap) {
                ctx.wg_store_u32(slot_ptr_dyn(it.slot_off, my_half), it.pre_val);
            } else {
                const uint32_t wcond = ctx.bin_op(spv::OpIEqual, b1, my_half, it.want_hi);
                const uint32_t wl = ctx.m.id(), wm = ctx.m.id();
                ctx.m.op0(spv::OpSelectionMerge, {wm, 0});
                ctx.m.op0(spv::OpBranchConditional, {wcond, wl, wm});
                ctx.m.label(wl);
                ctx.wg_store_u32(slot_ptr(it.slot_off), it.pre_val);
                ctx.m.op0(spv::OpBranch, {wm});
                ctx.m.label(wm);
            }
        }
        ctx.m.op0(spv::OpBranch, {ml});
        ctx.m.label(ml);
    }

    // ONE Workgroup barrier for the entire batch!
    ctx.emit_xchg_barrier();

    uint32_t other_half = 0;
    for (size_t i = 0; i < items.size(); i++) {
        const BItem& it = items[i];
        uint32_t res = 0;
        if (it.kind == BKind::MaskFromLane) {
            const uint32_t lo = ctx.wg_load_u32(slot_ptr(it.slot_off));
            const uint32_t hi = ctx.wg_load_u32(slot_ptr(it.slot_off + 1u));
            res =
                ctx.bin_op(spv::OpBitwiseOr, u64, ctx.m.op(spv::OpUConvert, u64, {lo}),
                           ctx.bin_op(spv::OpShiftLeftLogical, u64, ctx.m.op(spv::OpUConvert, u64, {hi}), ctx.c32(32)));
        } else if (it.kind == BKind::HalfSwap) {
            if (!other_half)
                other_half = ctx.bin_op(spv::OpBitwiseXor, u32, my_half, ctx.c32(1));
            res = ctx.wg_load_u32(slot_ptr_dyn(it.slot_off, other_half));
        } else {
            res = ctx.wg_load_u32(slot_ptr(it.slot_off));
        }
        if (i == 0)
            ctx.set_val(it.id, res);
        else
            ctx.writer_cache["xpre:" + std::to_string(it.id)] = res;
    }
    ctx.cur_gen++;
    return true;
}

// Exact intra-32-lane source mappings for butterfly reduction verification (matching Dpp16/Dpp8/PermLaneX16/DsSwizzle).

} // namespace xlat::ir::wave_detail
