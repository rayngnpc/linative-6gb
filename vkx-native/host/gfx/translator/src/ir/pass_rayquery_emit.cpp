// Single-site CFG rewrite and local DCE consuming verified AnalyzedSite objects.
#include "ir_pred.h"
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Replace all uses of `from` with `to` across the module (optionally only outside `skip_blocks`).
void replace_uses(IrModule& m, ValueId from, ValueId to, const std::unordered_set<BlockId>* skip_blocks) {
    if (from == to)
        return;
    auto fix = [&](ValueId& v) {
        if (v == from)
            v = to;
    };
    for (BlockId b : m.rpo) {
        if (skip_blocks && skip_blocks->count(b))
            continue;
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                fix(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            IrInst& ins = m.insts[B.term];
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        fix(sr.exec);
        fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            fix(v);
    }
}

void replace_uses_with_users(IrModule& m, std::vector<std::vector<ValueId>>& users, size_t orig_inst_count,
                             ValueId from, ValueId to, const std::unordered_set<BlockId>* skip_blocks) {
    if (from == to)
        return;
    const size_t rpo_blk_limit = m.blocks.size();
    auto fix_inst = [&](ValueId id, bool record_to, BlockId max_blk) {
        if (!id || id >= m.insts.size())
            return;
        IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            return;
        const BlockId b = ins.block;
        if (b >= max_blk || b >= m.blocks.size() || m.blocks[b].dead || (skip_blocks && skip_blocks->count(b)))
            return;
        bool changed = false;
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                if (ins.extra[k] == from) {
                    ins.extra[k] = to;
                    changed = true;
                }
            }
        } else {
            for (ValueId& a : ins.args) {
                if (a == from) {
                    a = to;
                    changed = true;
                }
            }
            for (ValueId& a : ins.extra) {
                if (a == from) {
                    a = to;
                    changed = true;
                }
            }
        }
        if (changed && record_to && to) {
            if (to >= users.size())
                users.resize(size_t(to) + 1);
            users[to].push_back(id);
        }
    };
    if (from < users.size()) {
        const std::vector<ValueId> us = users[from];
        for (ValueId id : us)
            fix_inst(id, true, BlockId(rpo_blk_limit));
    }
    for (size_t id = orig_inst_count; id < m.insts.size(); ++id)
        fix_inst(ValueId(id), false, BlockId(rpo_blk_limit));
    for (ShellReturnState& sr : m.shell_returns) {
        if (sr.exec == from)
            sr.exec = to;
        if (sr.scc == from)
            sr.scc = to;
        for (auto& [r, v] : sr.regs)
            if (v == from)
                v = to;
    }
}

void replace_uses_batch(IrModule& m, const std::vector<std::pair<ValueId, ValueId>>& reps,
                        const std::unordered_set<BlockId>* skip_blocks) {
    if (reps.empty())
        return;
    if (reps.size() == 1) {
        replace_uses(m, reps[0].first, reps[0].second, skip_blocks);
        return;
    }
    std::unordered_map<ValueId, ValueId> map;
    map.reserve(reps.size() * 2);
    for (auto [from, to] : reps) {
        if (from == to)
            continue;
        for (auto& [k, v] : map)
            if (v == from)
                v = to;
        map[from] = to;
    }
    if (map.empty())
        return;
    auto fix = [&](ValueId& v) {
        if (auto it = map.find(v); it != map.end())
            v = it->second;
    };
    for (BlockId b : m.rpo) {
        if (skip_blocks && skip_blocks->count(b))
            continue;
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                fix(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            IrInst& ins = m.insts[B.term];
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        fix(sr.exec);
        fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            fix(v);
    }
}

// Is an instruction pure (safe to DCE when unused)?
bool is_pure_for_dce(Op op) {
    switch (op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::Export:
    case Op::Barrier:
    case Op::SendMsg:
    case Op::SetRegMode:
    case Op::Branch:
    case Op::CondBranch:
    case Op::Return:
    case Op::Call:
    case Op::Entry:
    case Op::Param:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        return false;
    default:
        return true;
    }
}

// Local backward worklist DCE so dead setup instructions and dead exit-Phi chains don't keep dead live-outs
// alive. Returns true if any instruction or Phi was newly marked IF_Dead.
bool local_dce(IrModule& m) {
    const size_t n = m.insts.size();
    std::vector<uint32_t> use_cnt(n, 0);
    std::vector<uint8_t> dce_kind(n, 0); // 1 = body pure inst, 2 = phi
    auto inc = [&](ValueId v) {
        if (v && v < n)
            use_cnt[v]++;
    };
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            dce_kind[id] = 2;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                inc(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (is_pure_for_dce(ins.op))
                dce_kind[id] = 1;
            for (ValueId a : ins.args)
                inc(a);
            for (ValueId a : ins.extra)
                inc(a);
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            const IrInst& ins = m.insts[B.term];
            for (ValueId a : ins.args)
                inc(a);
            for (ValueId a : ins.extra)
                inc(a);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        inc(sr.exec);
        inc(sr.scc);
        for (const auto& [r, v] : sr.regs)
            inc(v);
    }

    std::vector<ValueId> work;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            if (dce_kind[id] == 1 && use_cnt[id] == 0)
                work.push_back(id);
        }
        for (ValueId pid : B.phis) {
            if (dce_kind[pid] == 2 && use_cnt[pid] == 0)
                work.push_back(pid);
        }
    }

    bool any_changed = false;
    auto dec = [&](ValueId v) {
        if (!v || v >= n || use_cnt[v] == 0)
            return;
        if (--use_cnt[v] == 0 && dce_kind[v] != 0 && !(m.insts[v].flags & IF_Dead))
            work.push_back(v);
    };
    while (!work.empty()) {
        const ValueId id = work.back();
        work.pop_back();
        IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || dce_kind[id] == 0 || use_cnt[id] != 0)
            continue;
        ins.flags |= IF_Dead;
        any_changed = true;
        if (dce_kind[id] == 2) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                dec(ins.extra[k]);
        } else {
            for (ValueId a : ins.args)
                dec(a);
            for (ValueId a : ins.extra)
                dec(a);
        }
    }

    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        std::vector<ValueId> kept;
        kept.reserve(B.phis.size());
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            kept.push_back(pid);
        }
        if (kept.size() != B.phis.size())
            B.phis.swap(kept);
    }
    return any_changed;
}

// Create and append a constant U32 / F32 to m.entry_values.
ValueId make_const32(IrModule& m, Ty ty, uint32_t bits) {
    return m.c32(bits, ty);
}

// Ensure `v` has type F32 by emitting a Bitcast in `blk` if needed.
ValueId ensure_f32(IrModule& m, BlockId blk, ValueId v) {
    if (m.insts[v].ty == Ty::F32)
        return v;
    IrInst bc;
    bc.op = Op::Bitcast;
    bc.ty = Ty::F32;
    bc.scope = m.insts[v].scope;
    bc.args[0] = v;
    return m.add(blk, std::move(bc));
}

// Replace uses of `from` with `to` ONLY inside `only_blocks`.
void replace_uses_in_blocks(IrModule& m, ValueId from, ValueId to, const std::unordered_set<BlockId>& only_blocks) {
    auto fix = [&](ValueId& v) {
        if (v == from)
            v = to;
    };
    for (BlockId b : only_blocks) {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            continue;
        IrBlock& B = m.blocks[b];
        for (ValueId id : B.phis) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                fix(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            IrInst& ins = m.insts[B.term];
            for (ValueId& a : ins.args)
                fix(a);
            for (ValueId& a : ins.extra)
                fix(a);
        }
    }
}

namespace {

bool is_cand_region_per_lane_safe(const IrModule& m, const std::vector<BlockId>& def_blk,
                                  const CandTestInfo& cand_info) {
    if (m.stage != Stage::compute || m.wave != 32 || m.compute_shell || m.builder)
        return false;
    auto is_interior_mask = [&](ValueId v) -> bool {
        if (!v)
            return true;
        if (v == cand_info.non_opaque_mask)
            return true;
        bool cm = false;
        if (m.is_const_mask(v, cm) && !cm)
            return true;
        return v < def_blk.size() && def_blk[v] != UINT32_MAX && cand_info.non_opaque_region.count(def_blk[v]) != 0;
    };
    for (BlockId b : cand_info.non_opaque_region) {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            return false;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || cand_info.dead_commit_insts.count(pid) || cand_info.cand_meta_dead.count(pid))
                continue;
            if (pi.ty == Ty::Mask)
                return false;
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || cand_info.dead_commit_insts.count(id) || cand_info.cand_meta_dead.count(id))
                continue;
            if (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup | IF_Glc | IF_Dlc))
                return false;
            switch (ins.op) {
            case Op::Barrier:
            case Op::SendMsg:
            case Op::SetRegMode:
            case Op::Call:
            case Op::MovRelRead:
            case Op::MovRelWrite:
            case Op::VertexFetch:
            case Op::Export:
            case Op::LdsRead:
            case Op::LdsWrite:
            case Op::LdsAtomic:
            case Op::ReadFirstLane:
            case Op::ReadLane:
            case Op::WriteLane:
            case Op::Dpp16:
            case Op::Dpp8:
            case Op::PermLaneX16:
            case Op::DsSwizzle:
            case Op::DsBpermute:
            case Op::MbcntLo:
            case Op::MbcntHi:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskLo:
            case Op::MaskHi:
            case Op::MaskEq:
            case Op::MaskNe:
            case Op::MaskWqm:
            case Op::WorkgroupAny:
            case Op::MaskNot:
            case Op::MaskXor:
            case Op::SBufferLoad:
                return false;
            case Op::SLoad:
                if (ins.args[3] == 0)
                    return false;
                break;
            case Op::ImgSample: {
                const ImgSampleKind k = ImgSampleKind(ins.sub);
                if (k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
                    k == ImgSampleKind::GetLod)
                    return false;
                break;
            }
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskAndN2:
            case Op::MaskSelect:
            case Op::MaskAny:
                for (int k = 0; k < 4; ++k) {
                    const ValueId a = ins.args[k];
                    if (a && m.insts[a].ty == Ty::Mask && !is_interior_mask(a))
                        return false;
                }
                break;
            default:
                break;
            }
        }
    }
    return true;
}

} // namespace

EmittedSite emit_analyzed_site(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk, const AnalyzedSite& site,
                               uint32_t& next_rq_slot, std::unordered_set<BlockId>& dead_preheader_lds_check,
                               bool per_lane_rq, std::vector<std::vector<ValueId>>* users) {
    EmittedSite res;
    const size_t orig_inst_count = m.insts.size();
    const BlockId orig_blk_count = BlockId(m.blocks.size());
    std::vector<std::pair<ValueId, ValueId>> pending_reps;
    auto apply_pending_reps = [&]() {
        if (pending_reps.empty())
            return;
        if (users) {
            // Only touch blocks in pre-existing CFG (newly added rq_* blocks are not in m.rpo yet).
            std::unordered_set<BlockId> skip = site.loop_body;
            for (BlockId nb = orig_blk_count; nb < BlockId(m.blocks.size()); ++nb)
                skip.insert(nb);
            for (auto [from, to] : pending_reps)
                replace_uses_with_users(m, *users, orig_inst_count, from, to, &skip);
        } else {
            replace_uses_batch(m, pending_reps, &site.loop_body);
        }
        pending_reps.clear();
    };
    const IrInst bvh_ins = m.insts[site.bvh_id];
    const BlockId pre = site.pre;
    const BlockId hdr = site.hdr;
    const BlockId exit_src = site.exit_src;
    const BlockId exit_blk = site.exit_blk;
    const ValueId entry_exec = site.entry_exec;

    const ValueId tmin_f =
        site.tri_info.tmin_val ? ensure_f32(m, pre, site.tri_info.tmin_val) : make_const32(m, Ty::F32, 0u);
    const ValueId v_mask = site.dynamic_mask ? site.mask_ssa : make_const32(m, Ty::U32, site.const_mask);

    // SRV words 0..1 carry the canonical 48-bit native TLAS slot BDA (8-byte aligned; spv_rayquery sign-extends bit
    // 47).
    const ValueId tlas_lo = site.tlas_d0;
    const ValueId tlas_hi = site.tlas_d1;

    const ValueId ox_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_ox
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_ox], pre), entry_exec));
    const ValueId oy_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_oy
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_oy], pre), entry_exec));
    const ValueId oz_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_oz
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_oz], pre), entry_exec));
    const ValueId dx_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_dx
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_dx], pre), entry_exec));
    const ValueId dy_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_dy
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_dy], pre), entry_exec));
    const ValueId dz_f =
        ensure_f32(m, pre,
                   site.is_nested_bvh32 ? site.ray_dz
                                        : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_dz], pre), entry_exec));
    const ValueId tmax_f = ensure_f32(
        m, pre,
        site.is_nested_bvh32 ? site.ray_tmax
                             : peel_lane_select_new(m, phi_incoming(m.insts[site.phi_tmax], pre), entry_exec));

    auto emit_ex = [&](BlockId blk, ValueId tup, uint32_t ch, Ty ty) -> ValueId {
        IrInst ex;
        ex.op = Op::Extract;
        ex.ty = Ty::U32;
        ex.sub = ch;
        ex.scope = Scope::Thread;
        ex.args[0] = tup;
        ValueId rv = m.add(blk, std::move(ex));
        if (ty == Ty::F32) {
            IrInst bc;
            bc.op = Op::Bitcast;
            bc.ty = Ty::F32;
            bc.scope = Scope::Thread;
            bc.args[0] = rv;
            rv = m.add(blk, std::move(bc));
        }
        return rv;
    };

    auto cast_to = [&](BlockId blk, ValueId v, Ty want_ty) -> ValueId {
        if (m.insts[v].ty == want_ty)
            return v;
        IrInst bc;
        bc.op = Op::Bitcast;
        bc.ty = want_ty;
        bc.scope = m.insts[v].scope;
        bc.args[0] = v;
        return m.add(blk, std::move(bc));
    };

    auto pack_mask_and_dyn_flags = [&](BlockId blk, ValueId raw_mask, uint64_t base_flags, ValueId& out_arg3,
                                       uint64_t& out_imm) {
        if (!site.dyn_ray_flags) {
            out_arg3 = raw_mask;
            out_imm = base_flags;
            return;
        }
        const ValueId m_u32 = cast_to(blk, raw_mask, Ty::U32);
        const ValueId f_u32 = cast_to(blk, site.dyn_ray_flags, Ty::U32);
        IrInst am;
        am.op = Op::IAnd;
        am.ty = Ty::U32;
        am.scope = m.insts[m_u32].scope;
        am.args[0] = m_u32;
        am.args[1] = make_const32(m, Ty::U32, 0xffu);
        const ValueId m8 = m.add(blk, std::move(am));

        IrInst af;
        af.op = Op::IAnd;
        af.ty = Ty::U32;
        af.scope = m.insts[f_u32].scope;
        af.args[0] = f_u32;
        af.args[1] = make_const32(m, Ty::U32, 0x3ffu);
        const ValueId f10 = m.add(blk, std::move(af));

        IrInst sf;
        sf.op = Op::IShl;
        sf.ty = Ty::U32;
        sf.scope = m.insts[f10].scope;
        sf.args[0] = f10;
        sf.args[1] = make_const32(m, Ty::U32, 8u);
        const ValueId fsh = m.add(blk, std::move(sf));

        IrInst pk;
        pk.op = Op::IOr;
        pk.ty = Ty::U32;
        pk.scope = (m.insts[m8].scope == Scope::Thread || m.insts[fsh].scope == Scope::Thread) ? Scope::Thread
                                                                                               : Scope::Subgroup;
        pk.args[0] = m8;
        pk.args[1] = fsh;
        out_arg3 = m.add(blk, std::move(pk));
        out_imm = (base_flags & 0x7fffffffu) | kRayQueryDynFlagsBit;
    };

    if (site.is_cand_mode) {
        const auto& cand_info = site.cand_info;
        const uint32_t rq_slot = next_rq_slot++;
        res.rq_slot = rq_slot;

        ValueId rq_arg3 = 0;
        uint64_t rq_imm = 0;
        pack_mask_and_dyn_flags(pre, v_mask, uint64_t(site.ray_flags), rq_arg3, rq_imm);

        IrInst rqi;
        rqi.op = Op::RayQueryInit;
        rqi.ty = Ty::B1;
        rqi.sub = rq_slot;
        rqi.scope = Scope::Thread;
        rqi.orig_pc = bvh_ins.orig_pc;
        rqi.args[0] = entry_exec;
        rqi.args[1] = tlas_lo;
        rqi.args[2] = tlas_hi;
        rqi.args[3] = rq_arg3;
        rqi.extra = {ox_f, oy_f, oz_f, dx_f, dy_f, dz_f, tmin_f, tmax_f};
        rqi.imm = rq_imm;
        const ValueId rq_init = m.add(pre, std::move(rqi));

        auto make_new_block = [&]() -> BlockId {
            const BlockId bid = BlockId(m.blocks.size());
            IrBlock nb;
            nb.id = bid;
            m.blocks.push_back(std::move(nb));
            return bid;
        };
        const bool use_per_lane = per_lane_rq && is_cand_region_per_lane_safe(m, def_blk, cand_info);
        const ValueId ctrue = per_lane_rq ? m.cbool(true) : 0;

        const BlockId rq_hdr = make_new_block();
        const BlockId rq_cand = make_new_block();
        const BlockId rq_done = make_new_block();
        const BlockId entry_target = rq_hdr;

        // Per-lane mode keeps `rq_hdr` as the sole entry (no `rq_guard -> rq_done` bypass edge) so `acc.init_val`
        // dies immediately at `rq_hdr` instead of staying live across the entire candidate loop:
        //   rq_live = Phi(rq_init from pre, true or !confirmed from non_opaque_exit)
        //   rq_next = RayQueryProceed(rq_live, rq_init)
        //   CondBranch(rq_next, rq_cand, rq_done)  [IF_ExecBranchLifted: zero ballot/vote!]
        IrInst live_phi;
        live_phi.op = Op::Phi;
        live_phi.ty = Ty::B1;
        live_phi.scope = Scope::Thread;
        live_phi.extra = {rq_init, pre, use_per_lane ? ctrue : 0, cand_info.non_opaque_exit};
        const ValueId rq_live = m.add(rq_hdr, std::move(live_phi));

        std::vector<ValueId> acc_rq_phis(cand_info.extra_accums.size(), 0);
        std::vector<ValueId> acc_done_vals(cand_info.extra_accums.size(), 0);
        for (size_t ai = 0; ai < cand_info.extra_accums.size(); ++ai) {
            const auto& acc = cand_info.extra_accums[ai];
            IrInst ap;
            ap.op = Op::Phi;
            ap.ty = m.insts[acc.hdr_phi].ty;
            ap.scope = Scope::Thread;
            ap.extra = {acc.init_val, pre, acc.exit_arm, cand_info.non_opaque_exit};
            acc_rq_phis[ai] = m.add(rq_hdr, std::move(ap));
            acc_done_vals[ai] = acc_rq_phis[ai];
            if (acc.is_min_t)
                res.min_t_rq_phis.push_back(acc_done_vals[ai]);
            else if (acc.is_argmin_payload)
                res.argmin_rq_phis.push_back(acc_done_vals[ai]);
            else if (acc.is_monotone_counter || acc.dead_on_active)
                res.counter_rq_phis.push_back(acc_done_vals[ai]);
        }

        IrInst rqp;
        rqp.op = Op::RayQueryProceed;
        rqp.ty = Ty::B1;
        rqp.sub = rq_slot;
        rqp.scope = Scope::Thread;
        rqp.orig_pc = bvh_ins.orig_pc;
        rqp.args[0] = rq_live;
        rqp.args[1] = rq_init;
        const ValueId rq_next = m.add(rq_hdr, std::move(rqp));
        if (!use_per_lane)
            m.insts[rq_live].extra[2] = rq_next;

        ValueId rq_mask = 0;
        if (use_per_lane) {
            IrInst cbr;
            cbr.op = Op::CondBranch;
            cbr.ty = Ty::Void;
            cbr.scope = Scope::Thread;
            cbr.flags = IF_ExecBranchLifted;
            cbr.args[0] = rq_next;
            cbr.imm = uint64_t(rq_cand) | (uint64_t(rq_done) << 32);
            m.add(rq_hdr, std::move(cbr));
            m.blocks[rq_hdr].succs = {rq_cand, rq_done};
            if (cand_info.non_opaque_mask) {
                // In per-lane mode, replace any `MaskLaneBit(non_opaque_mask)` in the candidate region with `true`
                // directly, and only materialize `MaskFromLane(true)` if another live mask use remains.
                bool need_mask = false;
                for (BlockId nb : cand_info.non_opaque_region) {
                    if (nb >= m.blocks.size() || m.blocks[nb].dead)
                        continue;
                    const IrBlock& NB = m.blocks[nb];
                    for (ValueId id : NB.body) {
                        IrInst& ins = m.insts[id];
                        if ((ins.flags & IF_Dead) || cand_info.dead_commit_insts.count(id) ||
                            cand_info.cand_meta_dead.count(id))
                            continue;
                        if (ins.op == Op::MaskLaneBit && ins.args[0] == cand_info.non_opaque_mask) {
                            replace_uses_in_blocks(m, id, ctrue, cand_info.non_opaque_region);
                            ins.flags |= IF_Dead;
                            continue;
                        }
                        for (ValueId a : ins.args)
                            if (a == cand_info.non_opaque_mask)
                                need_mask = true;
                        for (ValueId a : ins.extra)
                            if (a == cand_info.non_opaque_mask)
                                need_mask = true;
                    }
                    for (ValueId pid : NB.phis) {
                        const IrInst& pi = m.insts[pid];
                        if ((pi.flags & IF_Dead) || cand_info.dead_commit_insts.count(pid) ||
                            cand_info.cand_meta_dead.count(pid))
                            continue;
                        for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                            if (pi.extra[k] == cand_info.non_opaque_mask)
                                need_mask = true;
                    }
                    if (NB.term && !(m.insts[NB.term].flags & IF_Dead)) {
                        const IrInst& tm = m.insts[NB.term];
                        for (ValueId a : tm.args)
                            if (a == cand_info.non_opaque_mask)
                                need_mask = true;
                    }
                }
                if (need_mask) {
                    IrInst mfl;
                    mfl.op = Op::MaskFromLane;
                    mfl.ty = Ty::Mask;
                    mfl.scope = Scope::Subgroup;
                    mfl.args[0] = ctrue;
                    rq_mask = m.add(rq_cand, std::move(mfl));
                }
            }
        } else {
            IrInst mfl;
            mfl.op = Op::MaskFromLane;
            mfl.ty = Ty::Mask;
            mfl.scope = Scope::Subgroup;
            mfl.args[0] = rq_next;
            rq_mask = m.add(rq_hdr, std::move(mfl));

            IrInst many;
            many.op = Op::MaskAny;
            many.ty = Ty::B1;
            many.scope = Scope::Subgroup;
            many.args[0] = rq_mask;
            const ValueId rq_any = m.add(rq_hdr, std::move(many));

            IrInst cbr;
            cbr.op = Op::CondBranch;
            cbr.ty = Ty::Void;
            cbr.scope = Scope::Subgroup;
            cbr.args[0] = rq_any;
            cbr.imm = uint64_t(rq_cand) | (uint64_t(rq_done) << 32);
            m.add(rq_hdr, std::move(cbr));
            m.blocks[rq_hdr].succs = {rq_cand, rq_done};
        }

        auto meta_needs = [](const std::vector<Bvh4MetaReplacement>& reps, bool& want_o2w, bool& want_pos) {
            want_o2w = false;
            want_pos = false;
            for (const Bvh4MetaReplacement& mr : reps) {
                if (mr.rq_chan == kMetaConstZero)
                    continue;
                if (mr.rq_chan >= 10u && mr.rq_chan <= 21u)
                    want_o2w = true;
                else if (mr.rq_chan >= 22u && mr.rq_chan <= 30u)
                    want_pos = true;
            }
        };

        bool cand_o2w = false, cand_pos = false;
        meta_needs(cand_info.cand_meta_reps, cand_o2w, cand_pos);
        IrInst rqc;
        rqc.op = Op::RayQueryInfo;
        rqc.ty = Ty::Tuple;
        rqc.nresults = cand_pos ? 31 : (cand_o2w ? 22 : 10);
        rqc.sub = rq_slot;
        rqc.imm = (cand_o2w ? 2u : 0u) | (cand_pos ? 4u : 0u);
        rqc.scope = Scope::Thread;
        rqc.orig_pc = bvh_ins.orig_pc;
        rqc.args[0] = use_per_lane ? ctrue : rq_next;
        rqc.args[1] = per_lane_rq ? ctrue : rq_init;
        rqc.args[2] = tmax_f;
        const ValueId cand_tuple = m.add(rq_cand, std::move(rqc));

        const ValueId c_t_u32 = emit_ex(rq_cand, cand_tuple, 1, Ty::U32);
        const ValueId c_t_f32 = emit_ex(rq_cand, cand_tuple, 1, Ty::F32);
        const ValueId c_u_u32 = emit_ex(rq_cand, cand_tuple, 2, Ty::U32);
        const ValueId c_u_f32 = emit_ex(rq_cand, cand_tuple, 2, Ty::F32);
        const ValueId c_v_u32 = emit_ex(rq_cand, cand_tuple, 3, Ty::U32);
        const ValueId c_v_f32 = emit_ex(rq_cand, cand_tuple, 3, Ty::F32);
        const ValueId c_fr_u32 = emit_ex(rq_cand, cand_tuple, 4, Ty::U32);

        for (const Bvh4MetaReplacement& mr : cand_info.cand_meta_reps) {
            const ValueId rep = (mr.rq_chan == kMetaConstZero)
                                    ? make_const32(m, m.insts[mr.old_val].ty, 0u)
                                    : emit_ex(rq_cand, cand_tuple, mr.rq_chan, m.insts[mr.old_val].ty);
            replace_uses_in_blocks(m, mr.old_val, rep, cand_info.non_opaque_region);
        }
        std::unordered_map<ValueId, ValueId> cand_bmap;
        cand_bmap.reserve(cand_info.cand_meta_ls_bypass.size());
        for (auto [k, v] : cand_info.cand_meta_ls_bypass)
            cand_bmap[k] = v;
        std::unordered_set<ValueId> cand_remapped;
        for (const auto& acc : cand_info.extra_accums)
            cand_remapped.insert(acc.hdr_phi);
        for (ValueId v : cand_info.cand_t_aliases)
            cand_remapped.insert(v);
        for (ValueId v : cand_info.cand_u_aliases)
            cand_remapped.insert(v);
        for (ValueId v : cand_info.cand_v_aliases)
            cand_remapped.insert(v);
        for (ValueId v : cand_info.cand_front_aliases)
            cand_remapped.insert(v);
        for (ValueId v : cand_info.cand_inst_aliases)
            cand_remapped.insert(v);
        for (ValueId v : cand_info.cand_tri_aliases)
            cand_remapped.insert(v);
        for (auto [ls_id, fb] : cand_info.cand_meta_ls_bypass) {
            ValueId rep = fb;
            for (int step = 0; step < 64; ++step) {
                auto it = cand_bmap.find(rep);
                if (it == cand_bmap.end() || it->second == rep)
                    break;
                rep = it->second;
            }
            if (!cand_remapped.count(rep) &&
                (cand_info.cand_meta_dead.count(rep) ||
                 (rep < def_blk.size() && def_blk[rep] != UINT32_MAX && site.loop_body.count(def_blk[rep]) &&
                  !cand_info.non_opaque_region.count(def_blk[rep])))) {
                rep = make_const32(m, m.insts[ls_id].ty, 0u);
            } else if (!cand_remapped.count(rep)) {
                rep = cast_to(rq_cand, rep, m.insts[ls_id].ty);
            }
            replace_uses_in_blocks(m, ls_id, rep, cand_info.non_opaque_region);
        }

        replace_uses_in_blocks(m, cand_info.non_opaque_exec, use_per_lane ? ctrue : rq_next,
                               cand_info.non_opaque_region);
        if (cand_info.non_opaque_mask && rq_mask)
            replace_uses_in_blocks(m, cand_info.non_opaque_mask, rq_mask, cand_info.non_opaque_region);
        for (ValueId v : cand_info.cand_t_aliases)
            replace_uses_in_blocks(m, v, m.insts[v].ty == Ty::F32 ? c_t_f32 : c_t_u32, cand_info.non_opaque_region);
        for (ValueId v : cand_info.cand_u_aliases)
            replace_uses_in_blocks(m, v, m.insts[v].ty == Ty::F32 ? c_u_f32 : c_u_u32, cand_info.non_opaque_region);
        for (ValueId v : cand_info.cand_v_aliases)
            replace_uses_in_blocks(m, v, m.insts[v].ty == Ty::F32 ? c_v_f32 : c_v_u32, cand_info.non_opaque_region);
        for (ValueId v : cand_info.cand_front_aliases)
            replace_uses_in_blocks(m, v, c_fr_u32, cand_info.non_opaque_region);
        const ValueId c1_u32 = make_const32(m, Ty::U32, 1u);
        const ValueId c1_f32 = make_const32(m, Ty::F32, 1u);
        for (ValueId v : cand_info.cand_inst_aliases)
            replace_uses_in_blocks(m, v, m.insts[v].ty == Ty::F32 ? c1_f32 : c1_u32, cand_info.non_opaque_region);
        for (ValueId v : cand_info.cand_tri_aliases)
            replace_uses_in_blocks(m, v, m.insts[v].ty == Ty::F32 ? c1_f32 : c1_u32, cand_info.non_opaque_region);
        for (size_t ai = 0; ai < cand_info.extra_accums.size(); ++ai) {
            replace_uses_in_blocks(m, cand_info.extra_accums[ai].hdr_phi, acc_rq_phis[ai], cand_info.non_opaque_region);
            if (cand_info.extra_accums[ai].outer_hdr_phi &&
                cand_info.extra_accums[ai].outer_hdr_phi != cand_info.extra_accums[ai].hdr_phi)
                replace_uses_in_blocks(m, cand_info.extra_accums[ai].outer_hdr_phi, acc_rq_phis[ai],
                                       cand_info.non_opaque_region);
        }
        for (ValueId v : cand_info.inactive_zero_inputs) {
            const ValueId cz = make_const32(m, m.insts[v].ty == Ty::F32 ? Ty::F32 : Ty::U32, 0u);
            replace_uses_in_blocks(m, v, cz, cand_info.non_opaque_region);
        }
        for (auto [in_v, ext_v] : cand_info.invariant_inputs) {
            const ValueId rv = cast_to(rq_cand, ext_v, m.insts[in_v].ty);
            replace_uses_in_blocks(m, in_v, rv, cand_info.non_opaque_region);
        }

        for (ValueId d : cand_info.dead_commit_insts)
            m.insts[d].flags |= IF_Dead;
        for (ValueId d : cand_info.cand_meta_dead)
            m.insts[d].flags |= IF_Dead;

        IrInst br_cand;
        br_cand.op = Op::Branch;
        br_cand.ty = Ty::Void;
        br_cand.scope = Scope::Subgroup;
        br_cand.imm = cand_info.non_opaque_entry;
        m.add(rq_cand, std::move(br_cand));
        m.blocks[rq_cand].succs = {cand_info.non_opaque_entry};

        for (ValueId pid : m.blocks[cand_info.non_opaque_entry].phis) {
            IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                if (pins.extra[k + 1] == cand_info.cand_hdr)
                    pins.extra[k + 1] = rq_cand;
        }

        {
            IrInst rqc_cf;
            rqc_cf.op = Op::RayQueryConfirm;
            rqc_cf.ty = Ty::Void;
            rqc_cf.sub = rq_slot;
            rqc_cf.imm = site.tri_info.terminate_on_first && !(rq_imm & kRayFlagTerminateOnFirstHit);
            rqc_cf.scope = Scope::Thread;
            rqc_cf.orig_pc = bvh_ins.orig_pc;
            const bool cc_implies_rq_next = cand_info.commit_cond == cand_info.non_opaque_exec ||
                                            (per_lane_rq && pred::b1_implies_deep(m, cand_info.commit_cond, rq_next));
            rqc_cf.args[0] =
                (use_per_lane && cand_info.commit_cond == cand_info.non_opaque_exec) ? ctrue : cand_info.commit_cond;
            rqc_cf.args[1] = (use_per_lane || (per_lane_rq && cc_implies_rq_next)) ? ctrue : rq_init;
            if (site.tri_info.terminate_on_first) {
                // A confirmed lane cannot produce another candidate. Keep it out of the next
                // Proceed while other lanes finish the same wave-synchronous candidate loop.
                IrInst rejected;
                rejected.op = Op::LNot;
                rejected.ty = Ty::B1;
                rejected.scope = Scope::Thread;
                rejected.args[0] = rqc_cf.args[0];
                ValueId retry = m.add(cand_info.non_opaque_exit, std::move(rejected));
                if (!use_per_lane) {
                    IrInst pending;
                    pending.op = Op::LAnd;
                    pending.ty = Ty::B1;
                    pending.scope = Scope::Thread;
                    pending.args[0] = rq_next;
                    pending.args[1] = retry;
                    retry = m.add(cand_info.non_opaque_exit, std::move(pending));
                }
                m.insts[rq_live].extra[2] = retry;
            }
            m.add(cand_info.non_opaque_exit, std::move(rqc_cf));

            IrBlock& E = m.blocks[cand_info.non_opaque_exit];
            E.succs = {rq_hdr};
            if (E.term && !(m.insts[E.term].flags & IF_Dead))
                m.insts[E.term].imm = rq_hdr;
        }

        bool done_o2w = false, done_pos = false;
        meta_needs(site.meta_reps, done_o2w, done_pos);
        IrInst rqd;
        rqd.op = Op::RayQueryInfo;
        rqd.ty = Ty::Tuple;
        rqd.nresults = done_pos ? 31 : (done_o2w ? 22 : 10);
        rqd.sub = rq_slot;
        rqd.imm = 1u | (done_o2w ? 2u : 0u) | (done_pos ? 4u : 0u);
        rqd.scope = Scope::Thread;
        rqd.orig_pc = bvh_ins.orig_pc;
        // Keep `entry_exec` on `args[0]` so downstream `pass_rayquery_taint` (`iifo`) retains the exact site exec
        // guard; `spv_rayquery.cpp` elides the redundant `entry_exec && rq_init` OpLogicalAnd at SPIR-V emission time.
        rqd.args[0] = entry_exec;
        rqd.args[1] = rq_init;
        rqd.args[2] = tmax_f;
        const ValueId done_tuple = m.add(rq_done, std::move(rqd));
        res.done_blk = rq_done;
        res.done_tuple = done_tuple;

        auto emit_done_sel = [&](uint32_t idx, Ty out_ty, ValueId init_v) -> ValueId {
            const ValueId rv = emit_ex(rq_done, done_tuple, idx, out_ty);
            if (per_lane_rq) {
                // `RayQueryInfo` already returns exact miss defaults (`0`, `tmax_f`, `0`, `0`, `0xff`) whenever
                // `rq_init` is false (which includes every `!entry_exec` lane), so a LaneSelect with the same
                // fallback is an identity that only extends `entry_exec` / `init_v` live ranges across the loop.
                uint32_t c = 0;
                bool same_as_miss = false;
                if (idx == 1u) {
                    same_as_miss = strip_cast(m, init_v) == strip_cast(m, tmax_f);
                } else if (idx == 4u) {
                    same_as_miss = (get_const_u32(m, init_v, c) || get_const_f32_bits(m, init_v, c)) && c == 0xffu;
                } else if (idx == 0u || idx == 2u || idx == 3u) {
                    same_as_miss = (get_const_u32(m, init_v, c) || get_const_f32_bits(m, init_v, c)) && c == 0u;
                }
                if (same_as_miss)
                    return rv;
            }
            const ValueId iv = cast_to(rq_done, init_v, out_ty);
            IrInst ls;
            ls.op = Op::LaneSelect;
            ls.ty = out_ty;
            ls.scope = Scope::Thread;
            ls.args[0] = entry_exec;
            ls.args[1] = rv;
            ls.args[2] = iv;
            return m.add(rq_done, std::move(ls));
        };

        std::unordered_set<ValueId> esc_vals;
        for (const EscapingUse& eu : site.escapes)
            esc_vals.insert(eu.val);
        std::unordered_map<ValueId, ValueId> post_bmap;
        post_bmap.reserve(site.meta_ls_bypass.size());
        for (auto [k, v] : site.meta_ls_bypass)
            post_bmap[k] = v;
        auto wrap_meta_rep = [&](ValueId rep, BlockId done_src) -> ValueId {
            if (!site.is_nested_bvh32)
                return rep;
            std::vector<BlockId> skip_preds;
            for (BlockId p : m.blocks[exit_blk].preds) {
                if (p < m.blocks.size() && !m.blocks[p].dead && !site.exit_arm_preds.count(p) &&
                    std::find(skip_preds.begin(), skip_preds.end(), p) == skip_preds.end())
                    skip_preds.push_back(p);
            }
            if (skip_preds.empty())
                return rep;
            const Ty ty = m.insts[rep].ty;
            const ValueId cz = make_const32(m, ty, 0u);
            IrInst ep;
            ep.op = Op::Phi;
            ep.ty = ty;
            ep.scope = Scope::Thread;
            ep.extra.push_back(rep);
            ep.extra.push_back(done_src);
            for (BlockId sp : skip_preds) {
                ep.extra.push_back(cz);
                ep.extra.push_back(sp);
            }
            return m.add(exit_blk, std::move(ep));
        };

        for (const Bvh4MetaReplacement& mr : site.meta_reps) {
            const ValueId raw_rep = (mr.rq_chan == kMetaConstZero)
                                        ? make_const32(m, m.insts[mr.old_val].ty, 0u)
                                        : emit_ex(rq_done, done_tuple, mr.rq_chan, m.insts[mr.old_val].ty);
            const ValueId rep = (mr.rq_chan == kMetaConstZero) ? raw_rep : wrap_meta_rep(raw_rep, rq_done);
            pending_reps.push_back({mr.old_val, rep});
        }
        for (auto [ls_id, fb] : site.meta_ls_bypass) {
            ValueId rep = fb;
            for (int step = 0; step < 64; ++step) {
                auto it = post_bmap.find(rep);
                if (it == post_bmap.end() || it->second == rep)
                    break;
                rep = it->second;
            }
            if (!esc_vals.count(rep) &&
                (site.meta_dead.count(rep) ||
                 (rep < def_blk.size() && def_blk[rep] != UINT32_MAX && site.loop_body.count(def_blk[rep]))))
                rep = make_const32(m, m.insts[ls_id].ty, 0u);
            pending_reps.push_back({ls_id, rep});
        }
        for (ValueId d : site.meta_dead)
            m.insts[d].flags |= IF_Dead;

        for (const EscapingUse& eu : site.escapes) {
            const Ty want_ty = m.insts[eu.val].ty;
            if (eu.kind == EscapingUse::Kind::HitFlag) {
                pending_reps.push_back({eu.val, emit_done_sel(0, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::HitT) {
                pending_reps.push_back({eu.val, emit_done_sel(1, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::BaryU) {
                pending_reps.push_back({eu.val, emit_done_sel(2, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::BaryV) {
                pending_reps.push_back({eu.val, emit_done_sel(3, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::FrontWord) {
                pending_reps.push_back({eu.val, emit_done_sel(4, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::IterTimeoutZero) {
                const ValueId c0 = make_const32(m, want_ty, 0u);
                const ValueId fb = cast_to(rq_done, eu.fallback_init, want_ty);
                IrInst ls;
                ls.op = Op::LaneSelect;
                ls.ty = want_ty;
                ls.scope = Scope::Thread;
                ls.args[0] = entry_exec;
                ls.args[1] = c0;
                ls.args[2] = fb;
                pending_reps.push_back({eu.val, m.add(rq_done, std::move(ls))});
            } else if (eu.kind == EscapingUse::Kind::ExtraAccum) {
                const ValueId av = cast_to(rq_done, acc_done_vals[eu.accum_idx], want_ty);
                // In per-lane mode, any `!entry_exec` lane has `rq_init == false` and exits `rq_hdr -> rq_done` on
                // iteration 0 without ever entering `rq_cand`, so `acc_done_vals[accum_idx]` ALREADY holds
                // `acc.init_val`. Skipping the redundant LaneSelect lets `acc.init_val` die at `rq_hdr` instead of
                // occupying a live VGPR across the entire candidate loop.
                if (use_per_lane && eu.accum_idx < cand_info.extra_accums.size() &&
                    strip_cast(m, eu.fallback_init) == strip_cast(m, cand_info.extra_accums[eu.accum_idx].init_val)) {
                    pending_reps.push_back({eu.val, av});
                } else {
                    const ValueId fb = cast_to(rq_done, eu.fallback_init, want_ty);
                    IrInst ls;
                    ls.op = Op::LaneSelect;
                    ls.ty = want_ty;
                    ls.scope = Scope::Thread;
                    ls.args[0] = entry_exec;
                    ls.args[1] = av;
                    ls.args[2] = fb;
                    pending_reps.push_back({eu.val, m.add(rq_done, std::move(ls))});
                }
            } else {
                pending_reps.push_back({eu.val, cast_to(rq_done, eu.fallback_init, want_ty)});
            }
        }
        apply_pending_reps();

        if (site.is_nested_bvh32) {
            std::unordered_map<ValueId, ValueId> exit_phi_rep;
            for (const auto& ep : site.exit_phi_plans) {
                const Ty want_ty = m.insts[ep.exit_phi].ty;
                ValueId rep = 0;
                if (ep.kind == EscapingUse::Kind::HitFlag) {
                    rep = emit_done_sel(0, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::HitT) {
                    rep = emit_done_sel(1, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::BaryU) {
                    rep = emit_done_sel(2, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::BaryV) {
                    rep = emit_done_sel(3, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::FrontWord) {
                    rep = emit_done_sel(4, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::IterTimeoutZero) {
                    const ValueId c0 = make_const32(m, want_ty, 0u);
                    const ValueId fb = cast_to(rq_done, ep.fallback_init, want_ty);
                    IrInst ls;
                    ls.op = Op::LaneSelect;
                    ls.ty = want_ty;
                    ls.scope = Scope::Thread;
                    ls.args[0] = entry_exec;
                    ls.args[1] = c0;
                    ls.args[2] = fb;
                    rep = m.add(rq_done, std::move(ls));
                } else if (ep.kind == EscapingUse::Kind::ExtraAccum) {
                    const ValueId av = cast_to(rq_done, acc_done_vals[ep.accum_idx], want_ty);
                    if (use_per_lane && ep.accum_idx < cand_info.extra_accums.size() &&
                        strip_cast(m, ep.fallback_init) ==
                            strip_cast(m, cand_info.extra_accums[ep.accum_idx].init_val)) {
                        rep = av;
                    } else {
                        const ValueId fb = cast_to(rq_done, ep.fallback_init, want_ty);
                        IrInst ls;
                        ls.op = Op::LaneSelect;
                        ls.ty = want_ty;
                        ls.scope = Scope::Thread;
                        ls.args[0] = entry_exec;
                        ls.args[1] = av;
                        ls.args[2] = fb;
                        rep = m.add(rq_done, std::move(ls));
                    }
                } else {
                    rep = cast_to(rq_done, ep.fallback_init, want_ty);
                }
                exit_phi_rep[ep.exit_phi] = rep;
            }
            for (ValueId pid : m.blocks[exit_blk].phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                std::vector<ValueId> new_extra;
                new_extra.reserve(pins.extra.size());
                bool had_loop_arm = false;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const BlockId pred_b = BlockId(pins.extra[k + 1]);
                    if (site.exit_arm_preds.count(pred_b)) {
                        had_loop_arm = true;
                        continue;
                    }
                    new_extra.push_back(pins.extra[k]);
                    new_extra.push_back(pins.extra[k + 1]);
                }
                if (had_loop_arm) {
                    auto it = exit_phi_rep.find(pid);
                    new_extra.push_back(it != exit_phi_rep.end() ? it->second : make_const32(m, pins.ty, 0u));
                    new_extra.push_back(rq_done);
                    pins.extra.swap(new_extra);
                }
            }
        } else {
            for (ValueId pid : m.blocks[exit_blk].phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                    if (pins.extra[k + 1] == exit_src)
                        pins.extra[k + 1] = rq_done;
            }
        }

        IrInst br_done;
        br_done.op = Op::Branch;
        br_done.ty = Ty::Void;
        br_done.scope = Scope::Subgroup;
        br_done.imm = exit_blk;
        m.add(rq_done, std::move(br_done));
        m.blocks[rq_done].succs = {exit_blk};

        {
            IrBlock& P = m.blocks[pre];
            for (BlockId& s : P.succs)
                if (s == hdr)
                    s = entry_target;
            if (P.term && !(m.insts[P.term].flags & IF_Dead)) {
                IrInst& ti = m.insts[P.term];
                if (ti.op == Op::Branch) {
                    ti.imm = entry_target;
                } else if (ti.op == Op::CondBranch) {
                    uint32_t t = uint32_t(ti.imm & 0xffffffffu);
                    uint32_t f = uint32_t(ti.imm >> 32);
                    if (t == hdr)
                        t = entry_target;
                    if (f == hdr)
                        f = entry_target;
                    ti.imm = uint64_t(t) | (uint64_t(f) << 32);
                }
            }
        }

        auto kill_cand_blk = [&](BlockId b) {
            IrBlock& B = m.blocks[b];
            B.dead = true;
            for (ValueId pid : B.phis)
                m.insts[pid].flags |= IF_Dead;
            for (ValueId id : B.body)
                m.insts[id].flags |= IF_Dead;
            if (B.term)
                m.insts[B.term].flags |= IF_Dead;
            B.phis.clear();
            B.succs.clear();
            B.preds.clear();
        };
        for (BlockId b : site.loop_body) {
            if (cand_info.non_opaque_region.count(b))
                continue;
            kill_cand_blk(b);
        }
        for (BlockId b : site.exit_trampolines)
            kill_cand_blk(b);
    } else {
        ValueId rq_arg3 = 0;
        uint64_t rq_imm = 0;
        const uint64_t base_f = site.is_leak_plug_mode ? uint64_t(kRayFlagForceNonOpaque) : uint64_t(site.ray_flags);
        pack_mask_and_dyn_flags(pre, v_mask, base_f, rq_arg3, rq_imm);

        IrInst rq;
        rq.op = Op::RayQuery;
        rq.ty = Ty::Tuple;
        rq.nresults = site.need_full_rq ? 10 : 2;
        rq.sub = site.is_leak_plug_mode ? (site.leak_plug_min_t_on_front ? 2u : 1u) : 0u;
        rq.scope = Scope::Thread;
        rq.orig_pc = bvh_ins.orig_pc;
        rq.args[0] = entry_exec;
        rq.args[1] = tlas_lo;
        rq.args[2] = tlas_hi;
        rq.args[3] = rq_arg3;
        rq.extra = {ox_f, oy_f, oz_f, dx_f, dy_f, dz_f, tmin_f, tmax_f};
        rq.imm = rq_imm;
        const ValueId rq_id = m.add(pre, std::move(rq));
        res.done_blk = pre;
        res.done_tuple = rq_id;

        ValueId rq_min_id = 0;
        if (site.is_leak_plug_mode) {
            IrInst rq2;
            rq2.op = Op::RayQuery;
            rq2.ty = Ty::Tuple;
            rq2.nresults = 2;
            rq2.sub = site.leak_plug_min_t_on_front ? 1u : 2u;
            rq2.scope = Scope::Thread;
            rq2.orig_pc = bvh_ins.orig_pc;
            rq2.args[0] = entry_exec;
            rq2.args[1] = tlas_lo;
            rq2.args[2] = tlas_hi;
            rq2.args[3] = v_mask;
            rq2.extra = {ox_f, oy_f, oz_f, dx_f, dy_f, dz_f, tmin_f, tmax_f};
            rq2.imm = uint64_t(kRayFlagForceNonOpaque);
            rq_min_id = m.add(pre, std::move(rq2));
        }

        auto emit_extract_and_select = [&](uint32_t idx, Ty out_ty, ValueId init_v) -> ValueId {
            const ValueId rv = emit_ex(pre, rq_id, idx, out_ty);
            const ValueId iv = cast_to(pre, init_v, out_ty);
            IrInst ls;
            ls.op = Op::LaneSelect;
            ls.ty = out_ty;
            ls.scope = Scope::Thread;
            ls.args[0] = entry_exec;
            ls.args[1] = rv;
            ls.args[2] = iv;
            return m.add(pre, std::move(ls));
        };

        std::unordered_set<ValueId> esc_vals;
        for (const EscapingUse& eu : site.escapes)
            esc_vals.insert(eu.val);
        std::unordered_map<ValueId, ValueId> post_bmap;
        post_bmap.reserve(site.meta_ls_bypass.size());
        for (auto [k, v] : site.meta_ls_bypass)
            post_bmap[k] = v;
        auto wrap_meta_rep_noncand = [&](ValueId rep) -> ValueId {
            if (!site.is_nested_bvh32)
                return rep;
            std::vector<BlockId> skip_preds;
            for (BlockId p : m.blocks[exit_blk].preds) {
                if (p < m.blocks.size() && !m.blocks[p].dead && !site.exit_arm_preds.count(p) &&
                    std::find(skip_preds.begin(), skip_preds.end(), p) == skip_preds.end())
                    skip_preds.push_back(p);
            }
            if (skip_preds.empty())
                return rep;
            const Ty ty = m.insts[rep].ty;
            const ValueId cz = make_const32(m, ty, 0u);
            IrInst ep;
            ep.op = Op::Phi;
            ep.ty = ty;
            ep.scope = Scope::Thread;
            ep.extra.push_back(rep);
            ep.extra.push_back(pre);
            for (BlockId sp : skip_preds) {
                ep.extra.push_back(cz);
                ep.extra.push_back(sp);
            }
            return m.add(exit_blk, std::move(ep));
        };

        for (const Bvh4MetaReplacement& mr : site.meta_reps) {
            const ValueId raw_rep = emit_ex(pre, rq_id, mr.rq_chan, m.insts[mr.old_val].ty);
            pending_reps.push_back({mr.old_val, wrap_meta_rep_noncand(raw_rep)});
        }
        for (auto [ls_id, fb] : site.meta_ls_bypass) {
            ValueId rep = fb;
            for (int step = 0; step < 64; ++step) {
                auto it = post_bmap.find(rep);
                if (it == post_bmap.end() || it->second == rep)
                    break;
                rep = it->second;
            }
            if (!esc_vals.count(rep) &&
                (site.meta_dead.count(rep) ||
                 (rep < def_blk.size() && def_blk[rep] != UINT32_MAX && site.loop_body.count(def_blk[rep]))))
                rep = make_const32(m, m.insts[ls_id].ty, 0u);
            pending_reps.push_back({ls_id, rep});
        }
        for (ValueId d : site.meta_dead)
            m.insts[d].flags |= IF_Dead;

        for (const EscapingUse& eu : site.escapes) {
            const Ty want_ty = m.insts[eu.val].ty;
            if (eu.kind == EscapingUse::Kind::HitFlag) {
                pending_reps.push_back({eu.val, emit_extract_and_select(0, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::HitT) {
                pending_reps.push_back({eu.val, emit_extract_and_select(1, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::BaryU) {
                pending_reps.push_back({eu.val, emit_extract_and_select(2, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::BaryV) {
                pending_reps.push_back({eu.val, emit_extract_and_select(3, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::FrontWord) {
                pending_reps.push_back({eu.val, emit_extract_and_select(4, want_ty, eu.fallback_init)});
            } else if (eu.kind == EscapingUse::Kind::LeakPlugMinT) {
                const ValueId q2_hit = emit_ex(pre, rq_min_id, 0, Ty::U32);
                const ValueId q2_t_f = emit_ex(pre, rq_min_id, 1, Ty::F32);
                const ValueId init_act = peel_lane_select_new(m, eu.fallback_init, entry_exec);
                const ValueId init_f = ensure_f32(m, pre, init_act);
                IrInst fm;
                fm.op = Op::FMin;
                fm.ty = Ty::F32;
                fm.scope = Scope::Thread;
                fm.args[0] = init_f;
                fm.args[1] = q2_t_f;
                const ValueId fm_id = m.add(pre, std::move(fm));
                IrInst cmp;
                cmp.op = Op::ICmp;
                cmp.ty = Ty::B1;
                cmp.sub = uint32_t(CmpPred::NE);
                cmp.scope = Scope::Thread;
                cmp.args[0] = q2_hit;
                cmp.args[1] = make_const32(m, Ty::U32, 0u);
                const ValueId has_q2 = m.add(pre, std::move(cmp));
                IrInst sel;
                sel.op = Op::Select;
                sel.ty = want_ty;
                sel.scope = Scope::Thread;
                sel.args[0] = has_q2;
                sel.args[1] = cast_to(pre, fm_id, want_ty);
                sel.args[2] = cast_to(pre, init_f, want_ty);
                const ValueId upd = m.add(pre, std::move(sel));
                IrInst ls;
                ls.op = Op::LaneSelect;
                ls.ty = want_ty;
                ls.scope = Scope::Thread;
                ls.args[0] = entry_exec;
                ls.args[1] = upd;
                ls.args[2] = cast_to(pre, eu.fallback_init, want_ty);
                pending_reps.push_back({eu.val, m.add(pre, std::move(ls))});
            } else if (eu.kind == EscapingUse::Kind::IterTimeoutZero) {
                const ValueId c0 = make_const32(m, want_ty, 0u);
                const ValueId fb = cast_to(pre, eu.fallback_init, want_ty);
                IrInst ls;
                ls.op = Op::LaneSelect;
                ls.ty = want_ty;
                ls.scope = Scope::Thread;
                ls.args[0] = entry_exec;
                ls.args[1] = c0;
                ls.args[2] = fb;
                pending_reps.push_back({eu.val, m.add(pre, std::move(ls))});
            } else {
                pending_reps.push_back({eu.val, cast_to(pre, eu.fallback_init, want_ty)});
            }
        }
        apply_pending_reps();

        if (site.is_nested_bvh32) {
            std::unordered_map<ValueId, ValueId> exit_phi_rep;
            for (const auto& ep : site.exit_phi_plans) {
                const Ty want_ty = m.insts[ep.exit_phi].ty;
                ValueId rep = 0;
                if (ep.kind == EscapingUse::Kind::HitFlag) {
                    rep = emit_extract_and_select(0, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::HitT) {
                    rep = emit_extract_and_select(1, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::BaryU) {
                    rep = emit_extract_and_select(2, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::BaryV) {
                    rep = emit_extract_and_select(3, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::FrontWord) {
                    rep = emit_extract_and_select(4, want_ty, ep.fallback_init);
                } else if (ep.kind == EscapingUse::Kind::LeakPlugMinT) {
                    const ValueId q2_hit = emit_ex(pre, rq_min_id, 0, Ty::U32);
                    const ValueId q2_t_f = emit_ex(pre, rq_min_id, 1, Ty::F32);
                    const ValueId init_act = peel_lane_select_new(m, ep.fallback_init, entry_exec);
                    const ValueId init_f = ensure_f32(m, pre, init_act);
                    IrInst fm;
                    fm.op = Op::FMin;
                    fm.ty = Ty::F32;
                    fm.scope = Scope::Thread;
                    fm.args[0] = init_f;
                    fm.args[1] = q2_t_f;
                    const ValueId fm_id = m.add(pre, std::move(fm));
                    IrInst cmp;
                    cmp.op = Op::ICmp;
                    cmp.ty = Ty::B1;
                    cmp.sub = uint32_t(CmpPred::NE);
                    cmp.scope = Scope::Thread;
                    cmp.args[0] = q2_hit;
                    cmp.args[1] = make_const32(m, Ty::U32, 0u);
                    const ValueId has_q2 = m.add(pre, std::move(cmp));
                    IrInst sel;
                    sel.op = Op::Select;
                    sel.ty = want_ty;
                    sel.scope = Scope::Thread;
                    sel.args[0] = has_q2;
                    sel.args[1] = cast_to(pre, fm_id, want_ty);
                    sel.args[2] = cast_to(pre, init_f, want_ty);
                    const ValueId upd = m.add(pre, std::move(sel));
                    IrInst ls;
                    ls.op = Op::LaneSelect;
                    ls.ty = want_ty;
                    ls.scope = Scope::Thread;
                    ls.args[0] = entry_exec;
                    ls.args[1] = upd;
                    ls.args[2] = cast_to(pre, ep.fallback_init, want_ty);
                    rep = m.add(pre, std::move(ls));
                } else if (ep.kind == EscapingUse::Kind::IterTimeoutZero) {
                    const ValueId c0 = make_const32(m, want_ty, 0u);
                    const ValueId fb = cast_to(pre, ep.fallback_init, want_ty);
                    IrInst ls;
                    ls.op = Op::LaneSelect;
                    ls.ty = want_ty;
                    ls.scope = Scope::Thread;
                    ls.args[0] = entry_exec;
                    ls.args[1] = c0;
                    ls.args[2] = fb;
                    rep = m.add(pre, std::move(ls));
                } else {
                    rep = cast_to(pre, ep.fallback_init, want_ty);
                }
                exit_phi_rep[ep.exit_phi] = rep;
            }
            for (ValueId pid : m.blocks[exit_blk].phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                std::vector<ValueId> new_extra;
                new_extra.reserve(pins.extra.size());
                bool had_loop_arm = false;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const BlockId pred_b = BlockId(pins.extra[k + 1]);
                    if (site.exit_arm_preds.count(pred_b)) {
                        had_loop_arm = true;
                        continue;
                    }
                    new_extra.push_back(pins.extra[k]);
                    new_extra.push_back(pins.extra[k + 1]);
                }
                if (had_loop_arm) {
                    auto it = exit_phi_rep.find(pid);
                    new_extra.push_back(it != exit_phi_rep.end() ? it->second : make_const32(m, pins.ty, 0u));
                    new_extra.push_back(pre);
                    pins.extra.swap(new_extra);
                }
            }
        } else {
            for (ValueId pid : m.blocks[exit_blk].phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                    if (pins.extra[k + 1] == exit_src)
                        pins.extra[k + 1] = pre;
            }
        }

        {
            IrBlock& P = m.blocks[pre];
            for (BlockId& s : P.succs)
                if (s == hdr)
                    s = exit_blk;
            if (P.term && !(m.insts[P.term].flags & IF_Dead)) {
                IrInst& ti = m.insts[P.term];
                if (ti.op == Op::Branch) {
                    ti.imm = exit_blk;
                } else if (ti.op == Op::CondBranch) {
                    uint32_t t = uint32_t(ti.imm & 0xffffffffu);
                    uint32_t f = uint32_t(ti.imm >> 32);
                    if (t == hdr)
                        t = exit_blk;
                    if (f == hdr)
                        f = exit_blk;
                    ti.imm = uint64_t(t) | (uint64_t(f) << 32);
                }
            }
        }

        auto kill_blk = [&](BlockId b) {
            IrBlock& B = m.blocks[b];
            B.dead = true;
            for (ValueId pid : B.phis)
                m.insts[pid].flags |= IF_Dead;
            for (ValueId id : B.body)
                m.insts[id].flags |= IF_Dead;
            if (B.term)
                m.insts[B.term].flags |= IF_Dead;
            B.phis.clear();
            B.succs.clear();
            B.preds.clear();
        };
        for (BlockId b : site.loop_body)
            kill_blk(b);
        for (BlockId b : site.exit_trampolines)
            kill_blk(b);
    }

    dead_preheader_lds_check.insert(pre);
    for (ValueId id : m.blocks[pre].body) {
        IrInst& ins = m.insts[id];
        if ((ins.flags & IF_Dead) || ins.op != Op::LdsWrite)
            continue;
        const ValueId wv = ins.args[1];
        if (wv && wv < m.insts.size() && m.insts[wv].op == Op::LaneSelect && m.insts[wv].args[0] == ins.args[3])
            ins.args[1] = m.insts[wv].args[1];
    }
    refresh_ir_cfg(m, g);
    invalidate_rayquery_pred_cache();
    return res;
}

} // namespace xlat::ir::rq_detail
