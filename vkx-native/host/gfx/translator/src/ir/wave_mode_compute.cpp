// The compute stage's wave-mode rule (owner: ir-lds). wave_mode.cpp holds the dispatcher and the shared helpers.
#include "half_form.h"
#include "lane_active.h"
#include "mem_slots.h"
#include "wave_mode.h"

#include <algorithm>
#include <functional>

namespace xlat::ir {

// Owner: ir-lds (Stage::compute, paired with pass_lds & one-wave-group rule). Carried over from today's
// convergent_pass (src/emit/convergent.cpp:252-301) and its shared-memory barrier (src/lower/u10_lds.cpp:167):
//  C1 A program with a local data share is sound only with pass_lds's hazard barriers (IF_LdsSync*) and its verdict
//     m.lds_wave_independent: without Pass_Lds it is refused by name (tests/ir_lds.py: every DROP line).
//  C2 A hazard barrier the independent mode cannot carry (a subgroup barrier, or a workgroup barrier in a block not
//     group-uniform: !lds_wave_independent) needs a convergent mode, whichever the general rule gave: there every
//     branch is on a wave-wide value (ir.h 3B), so the lanes of a wave reach each block together
//     (tests/ir_lds.py "neighbour in a branch, 32 lanes").
//  C3 In a group of one console wave that also makes every block group-uniform on the host: the workgroup is the
//     wave. Today's convergent_pass counts it so (block_gu stays 1 when no exchange between waves is needed), and
//     the writer accepts a workgroup barrier in any block of such a group in a convergent mode
//     (tests/ir_lds.py "neighbour in a branch, 64 lanes"). A group of several waves keeps the block's own
//     group-uniformity, and a workgroup barrier outside it stays refused, as today's translator refuses it.
//  C4 A 64-lane wave on a narrower subgroup runs the convergent form as workgroup lockstep (its halves are two
//     subgroups), as the general rule has it: subgroup-convergent would ask the device for 64-lane subgroups
//     (22362 on the RTX 5080, which then cannot run it).
//     A program whose live wave operations all pass the half-form proof can use two native 32-lane subgroups.
//  C5 A program with a share that branches on a vote over a mask takes a convergent mode unless C6 shows it: in the
//     independent form the vote is each lane's own bit, so a scalar set behind it is per-lane on the host, where
//     pass_lds took it as one value in the wave (the second reading's C-3); in a convergent mode the vote is the
//     wave's (tests/ir_unit/lds_exec_branch.cpp).
//  C6 Where the general rule wants a wave form, the one-lane form is kept when lane_form shows it (every invocation
//     computes what its console lane does: first-lane reads of a value the same over their exec's lanes, votes read
//     only by branches, lane-dependent branches skipped to their join) and nothing that acts for the whole group sits
//     in flow the group does not take together (a barrier, a hazard barrier of pass_lds, a message). Today's
//     translator keeps such programs independent (24852: a first-lane read of a scalar taken through float ops under
//     a narrowed exec, tests/ir_unit/lane_compute.cpp). It holds before C2 and C5: a shown program computes the
//     console's value in every lane, so a scalar behind a vote is the console's too.
//  C7 A 64-lane wave in workgroup lockstep (C4) lets each half do for itself what lane_form's half_form shows
//     (WaveModeDecision::half_local), when no barrier or message sits in the flow the halves may take apart: one half
//     would reach it without the other.
//  C8 A multi-block compute program with an implicit-derivative Op::ImgSample computes gradients by quad broadcasts
//     across the wave (spv_image.cpp S4), so it cannot use the independent mode (lanes of a quad could diverge at a
//     branch); it takes a convergent mode (C4 -> workgroup lockstep at w64/sg<64, where each 4-lane quad stays inside
//     one 32-lane half under SubgroupUniformControlFlowKHR, so C7 half_local remains sound).
//  C9 Decided per-half early-out vote (BOARD.md: tiled shadows on 32-lane subgroups): in compute WorkgroupLockstep
//     (wave 64, sg < 64), when lane_form::half_form fails only on pure side-effect-free skip-to-join early-out branches
//     in apart(b) driven by MaskAny(m) or ICmp(NE/EQ, MaskPopCount(sym_half_m), 0) (count dead, mask built only from
//     half-local ballots and 0/~0 constants so BitCount(lo)+BitCount(hi) == 2*popcount(w0)), each 32-lane half takes
//     that early-out vote for itself. Any store/atomic/LDS/barrier/sync/exchange in the arm, escaping popcount, or
//     asymmetric mask is refused.
//  Otherwise the general rule.
static bool has_multiblock_implicit_deriv(const IrModule& ir) {
    uint32_t live_blocks = 0;
    for (const IrBlock& b : ir.blocks)
        live_blocks += !b.dead;
    if (live_blocks <= 1)
        return false;
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::ImgSample)
                continue;
            switch (ImgSampleKind(ins.sub)) {
            case ImgSampleKind::Sample:
            case ImgSampleKind::SampleB:
            case ImgSampleKind::SampleO:
            case ImgSampleKind::GetLod:
                return true;
            default:
                break;
            }
        }
    }
    return false;
}

// C5: a live branch on a vote over a non-constant mask (each lane's own bit in the independent form).
static bool branches_on_a_vote(const IrModule& ir) {
    for (BlockId b : ir.rpo) {
        const ValueId t = ir.blocks[b].dead ? 0 : ir.blocks[b].term;
        if (!t || ir.insts[t].op != Op::CondBranch)
            continue;
        ValueId c = ir.insts[t].args[0];
        if (ir.insts[c].op == Op::LNot)
            c = ir.insts[c].args[0];
        bool all = false;
        if (ir.insts[c].op == Op::MaskAny && !ir.is_const_mask(ir.insts[c].args[0], all))
            return true;
    }
    return false;
}

// What lane_form shows for the compute stage: the one-lane form (C6), or the half-local operations of the two-halves
// form (C7, empty `half_why`: shown), with nothing acting for the whole group in flow some invocations do not take.
struct ComputeLanes {
    bool one_lane = false;
    bool half_subgroups = false;
    bool used_origins = false;
    bool one_wave_non_wu_whole = false;
    uint32_t subgroup_early_outs = 0;
    std::string half_why;
    std::vector<ValueId> half_local;
};
struct ComputeForm final : LaneForm {
    mutable bool used_origins = false;
    explicit ComputeForm(const IrModule& m) : LaneForm(m) {}
    bool load_unchanged(ValueId load) const override {
        if (!load_reads_readonly_slot(ir, load))
            return false;
        if (ir.passes_run & Pass_Origins)
            used_origins = true;
        return true;
    }
};
// C9: decided per-half early-out vote (BOARD.md: tiled shadows on 32-lane subgroups). Called only when L.half_form()
// failed on Stage::compute (w64, sg < 64). Returns empty string and populates half_local iff every apart() failure is
// an approved pure skip-to-join early-out branch and every ballot/op in apart() stays half-local.
static std::string early_out_half_local(ComputeForm& L, std::vector<ValueId>& half_local, uint32_t& eo_count) {
    eo_count = 0;
    const IrModule& ir = L.ir;
    auto I = [&](ValueId v) -> const IrInst& { return ir.insts[v]; };
    auto apart = [&](BlockId b) { return half_apart(L, b); };
    auto is_intra_half = is_intra_half_op;
    auto is_mask_query = is_mask_query_op;
    std::vector<std::vector<ValueId>> users(ir.insts.size());
    L.each_live([&](ValueId id) { LaneForm::operands(I(id), [&](ValueId a, size_t) { users[a].push_back(id); }); });

    // 0. Mark half-local votes for ShownBranches (mirroring half_form), and check presence safety.
    auto sole_branch_vote = [&](ValueId vote, ValueId term) {
        if (users[vote].size() != 1)
            return false;
        const ValueId u = users[vote][0];
        if (u == term)
            return true;
        return I(u).op == Op::LNot && users[u].size() == 1 && users[u][0] == term;
    };
    auto arm_has_sync = [&](const std::vector<BlockId>& arm) {
        for (BlockId x : arm)
            for (ValueId id : ir.blocks[x].body) {
                if (!L.live[id] || (I(id).flags & IF_Dead))
                    continue;
                const IrInst& u = I(id);
                if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                    return true;
                if (u.op == Op::Barrier || u.op == Op::SendMsg)
                    return true;
            }
        return false;
    };
    auto arm_uses_presence = [&](const std::vector<BlockId>& arm) {
        for (BlockId x : arm) {
            if (L.shown_uniform.count(x))
                return true;
            for (ValueId id : ir.blocks[x].body)
                if (L.live[id] && !(I(id).flags & IF_Dead) && L.presence_reads.count(id))
                    return true;
        }
        return false;
    };
    std::vector<uint8_t> local(ir.insts.size(), 0);
    for (const LaneForm::ShownBranch& sb : L.shown_branches) {
        if (!arm_has_sync(sb.arm) && sole_branch_vote(sb.vote, ir.blocks[sb.b].term))
            local[sb.vote] = 1;
        else if (arm_uses_presence(sb.arm))
            return "an empty half may enter a branch whose body relies on presence";
    }

    // Helper: exact singleton-lane mask (at most one lane in the wave has its bit set: lane_id == K, K wave-uniform).
    auto is_lane_id = [&](ValueId v) -> bool {
        if (!v)
            return false;
        const IrInst& x = I(v);
        if (x.op == Op::Entry && EntryKind(x.imm & 0xffu) == EntryKind::LaneId)
            return true;
        if (x.op == Op::MbcntHi) {
            uint32_t c_hi = 0, c_lo = 0, c_z = 1;
            const IrInst& lo = I(x.args[1]);
            if (ir.is_const32(x.args[0], c_hi) && c_hi == ~0u && lo.op == Op::MbcntLo &&
                ir.is_const32(lo.args[0], c_lo) && c_lo == ~0u && ir.is_const32(lo.args[1], c_z) && c_z == 0)
                return true;
        }
        return false;
    };
    auto is_singleton_mask = [&](ValueId m) -> bool {
        if (!m || I(m).op != Op::MaskFromLane)
            return false;
        const IrInst& c = I(I(m).args[0]);
        if (c.op != Op::ICmp || CmpPred(c.sub & 0xfu) != CmpPred::EQ)
            return false;
        return (is_lane_id(c.args[0]) && L.cls[c.args[1]] <= LaneForm::C_W) ||
               (is_lane_id(c.args[1]) && L.cls[c.args[0]] <= LaneForm::C_W);
    };
    // A ReadFirstLane(v, m) in apart(b) is exact as half-local when m has at most one set bit (singleton lane K)
    // and a half-local ShownBranch guarding b has its branch mask within m AND strictly dominates b along its
    // taken/active arm (no bypass edge from outside sb.arm can reach b without taking sb's guard).
    auto singleton_rfl_ok = [&](ValueId rfl_id, BlockId b) -> bool {
        const IrInst& u = I(rfl_id);
        if (u.op != Op::ReadFirstLane)
            return false;
        const ValueId m = u.args[1];
        if (!is_singleton_mask(m))
            return false;
        for (const LaneForm::ShownBranch& sb : L.shown_branches) {
            if (!local[sb.vote] || !L.dominates(sb.b, b))
                continue;
            const IrInst& br = I(ir.blocks[sb.b].term);
            const bool neg = I(br.args[0]).op == Op::LNot;
            const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
            if (!L.dominates(any_s, b))
                continue;
            bool any_s_bypass = false;
            for (BlockId pr : ir.blocks[any_s].preds) {
                if (pr == sb.b)
                    continue;
                if (std::find(sb.arm.begin(), sb.arm.end(), pr) == sb.arm.end()) {
                    any_s_bypass = true;
                    break;
                }
            }
            if (any_s_bypass)
                continue;
            const ValueId sb_m = I(sb.vote).args[0];
            if (!L.within(sb_m, m))
                continue;
            for (BlockId x : sb.arm)
                if (x == b)
                    return true;
        }
        return false;
    };

    // 1. Identify pure side-effect-free skip-to-join early-out branches in apart(b):
    //    - MaskAny(m) with none_s == ipdom[b], !in_r[b]
    //    - ICmp(EQ/NE, MaskPopCount(m), 0) (count dead, ICmp feeds only B.term) with none_s == ipdom[b], !in_r[b]
    std::vector<uint8_t> eo_block(L.nb(), 0);
    std::vector<uint8_t> eo_popcnt(ir.insts.size(), 0);
    std::vector<ValueId> eo_popcnt_masks;
    auto arm_pure = [&](const std::vector<BlockId>& r) {
        for (BlockId x : r)
            for (ValueId id : ir.blocks[x].body) {
                if (!L.live[id] || (I(id).flags & IF_Dead))
                    continue;
                const IrInst& u = I(id);
                if (u.op == Op::Barrier || u.op == Op::SendMsg ||
                    (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)) || lane::has_effect(u) ||
                    u.op == Op::ReadLane || u.op == Op::WriteLane || u.op == Op::WorkgroupAny)
                    return false;
            }
        return true;
    };
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead || !B.term || I(B.term).op != Op::CondBranch || !apart(b))
            continue;
        const uint32_t J = L.ipdom[b];
        if (J >= L.nb())
            continue;
        const IrInst& br = I(B.term);
        ValueId c = br.args[0];
        bool neg = false;
        if (I(c).op == Op::LNot) {
            if (users[c].size() != 1 || users[c][0] != B.term)
                continue;
            neg = true;
            c = I(c).args[0];
        }
        ValueId pop_id = 0, pop_mask = 0;
        if (I(c).op == Op::MaskAny) {
            // none_s is when MaskAny == false
        } else if (I(c).op == Op::ICmp) {
            const CmpPred pr = CmpPred(I(c).sub & 0xf);
            if (pr != CmpPred::NE && pr != CmpPred::EQ)
                continue;
            if (users[c].size() != 1)
                continue;
            uint32_t z = 1;
            ValueId lhs = 0;
            if (ir.is_const32(I(c).args[1], z) && z == 0)
                lhs = I(c).args[0];
            else if (ir.is_const32(I(c).args[0], z) && z == 0)
                lhs = I(c).args[1];
            else
                continue;
            if (I(lhs).op != Op::MaskPopCount || users[lhs].size() != 1 || users[lhs][0] != c)
                continue;
            if (pr == CmpPred::EQ)
                neg = !neg; // EQ 0 means none_s when true
            pop_id = lhs;
            pop_mask = I(lhs).args[0];
        } else {
            continue;
        }
        const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
        if (none_s != J)
            continue;
        const std::vector<BlockId> r = L.region(any_s, J);
        bool in_r_b = false;
        for (BlockId x : r)
            if (x == b)
                in_r_b = true;
        if (in_r_b || !arm_pure(r))
            continue;
        eo_block[b] = 1;
        if (pop_id) {
            eo_popcnt[pop_id] = 1;
            eo_popcnt_masks.push_back(pop_mask);
        }
    }

    // 2. Every apart() failure must be excused by a proven pure early-out branch, singleton-lane ReadFirstLane, or
    //    intra-half shuffle.
    for (const LaneForm::Failure& f : L.failures) {
        if (!apart(f.in))
            continue;
        if (is_intra_half(I(f.at).op) && f.why.rfind("a cross-lane operation", 0) == 0)
            continue;
        if (eo_popcnt[f.at] && f.why.rfind("a cross-lane operation", 0) == 0)
            continue;
        if (f.why == "a first-lane read of a value that differs between lanes" && singleton_rfl_ok(f.at, f.in))
            continue;
        if (eo_block[f.in]) {
            if (f.at == ir.blocks[f.in].term && f.why == "a branch on a value that differs between lanes")
                continue;
            if (f.why == "a write in a lane-dependent branch under an exec wider than the branch's" ||
                f.why == "a value changed where some lanes skipped it, read after")
                continue;
        }
        if (f.at < ir.insts.size() && (I(f.at).flags & IF_ExecBranchLifted) &&
            f.why == "a branch on a value that differs between lanes")
            continue;
        return f.why + ", in flow the group does not take together";
    }

    // 3. Collect half-local ops in apart() and ensure no unexcused cross-half exchange or sync sits in apart().
    std::string why;
    L.each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (!why.empty() || !apart(u.block))
            return;
        if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
            why = "a shared-memory sync in flow the group does not take together";
        else if (u.op == Op::MaskAny || u.op == Op::ReadFirstLane)
            local[id] = 1;
        else if (u.op == Op::ReadLane || u.op == Op::WorkgroupAny || u.op == Op::WriteLane ||
                 (is_mask_query(u.op) && !eo_popcnt[id]))
            why = std::string("an operation that exchanges between the halves (") + op_name(u.op) +
                  "), in flow the group does not take together";
    });
    if (!why.empty())
        return why;

    // 4. Mirror half_form's own_bits check for ballots in apart() (allowing eo_popcnt[u] as an own-half consumer).
    const std::vector<uint8_t> ob = compute_own_bits(L, local, &eo_popcnt);
    L.each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (!why.empty() || !apart(u.block) || u.op != Op::MaskFromLane)
            return;
        if (ob[id])
            local[id] = 1;
        else
            why = "a ballot whose other half is read, in flow the group does not take together";
    });
    if (!why.empty())
        return why;

    // 5. Verify every eo_popcnt mask is symmetric across halves (built only from half-local MaskFromLane and 0/~0
    //    MaskConst), so spv_wave's BitCount(lo) + BitCount(hi) == 2 * popcount(w0) and != 0 <=> subgroupAny(w0).
    std::unordered_map<ValueId, uint8_t> sym_memo;
    std::function<bool(ValueId)> symmetric_half = [&](ValueId v) -> bool {
        if (!v)
            return false;
        uint8_t& st = sym_memo[v];
        if (st)
            return st == LaneForm::W_YES;
        st = LaneForm::W_NO;
        const IrInst& x = I(v);
        bool r = false;
        switch (x.op) {
        case Op::MaskConst: {
            bool all = false;
            r = ir.is_const_mask(v, all); // only 0 or ~0 (symmetric halves)
            break;
        }
        case Op::MaskFromLane:
            r = local[v] != 0;
            break;
        case Op::Copy:
        case Op::MaskNot:
            r = symmetric_half(x.args[0]);
            break;
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            r = symmetric_half(x.args[0]) && symmetric_half(x.args[1]);
            break;
        default:
            break;
        }
        sym_memo[v] = r ? LaneForm::W_YES : LaneForm::W_NO;
        return r;
    };
    for (ValueId pm : eo_popcnt_masks)
        if (!symmetric_half(pm))
            return "a popcount early-out over an asymmetric mask";

    for (BlockId b = 0; b < L.nb(); b++)
        eo_count += eo_block[b] != 0;
    half_local.clear();
    for (ValueId v = 1; v < local.size(); v++)
        if (local[v])
            half_local.push_back(v);
    return {};
}

// A full wave that has no workgroup obligations can use two native subgroups if all its votes and
// first-lane reads are subsequently proved local. DS swizzles always read within a 32-lane half.
static bool permits_half_subgroups(const IrModule& ir, std::vector<ValueId>& wave_ops) {
    if (ir.compute_shell || ir.builder || ir.uses_lds || ir.wave_groups > 1 ||
        uint64_t(ir.group[0]) * ir.group[1] * ir.group[2] != 64)
        return false;
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::MaskAny || ins.op == Op::MaskFromLane || ins.op == Op::ReadFirstLane)
                wave_ops.push_back(id);
            else if ((lane::is_cross_lane(ins.op) && ins.op != Op::DsSwizzle) || ins.op == Op::MbcntLo ||
                     ins.op == Op::MbcntHi || ins.op == Op::Barrier || ins.op == Op::WorkgroupAny ||
                     ins.op == Op::SendMsg || ins.op == Op::Call ||
                     (ins.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)))
                return false;
        }
    }
    return true;
}

static ComputeLanes compute_lanes(const IrModule& ir, bool halves, bool allow_one_lane) {
    ComputeLanes out;
    ComputeForm L(ir);
    active_lane_pairs_into(L);
    drop_active_lane_reads(L); // A1, A2
    out.used_origins |= L.used_origins;
    // LA-4: match half_form's apart(b) so C6 and C7 check the same non-uniform block set.
    auto find_whole_at = [&](LaneForm& F, bool use_half_apart) -> ValueId {
        ValueId found = 0;
        F.each_live([&](ValueId id) {
            const IrInst& i = ir.insts[id];
            const bool whole =
                i.op == Op::Barrier || i.op == Op::SendMsg || (i.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup));
            const bool is_apart =
                use_half_apart
                    ? half_apart(F, i.block)
                    : (F.non_gu[i.block] || ((ir.passes_run & Pass_Uniformity) && !ir.blocks[i.block].group_uniform));
            if (whole && is_apart && !found)
                found = id;
        });
        return found;
    };
    ValueId one_lane_whole_at = find_whole_at(L, false);
    out.one_lane = allow_one_lane && L.failures.empty() && !one_lane_whole_at;
    if (!halves || out.one_lane)
        return out;
    ValueId whole_at = find_whole_at(L, true);
    if (is_single_wave_compute(ir) && whole_at)
        out.one_wave_non_wu_whole = true;
    ValueId at = 0;
    out.half_why = half_form(L, out.half_local, at, &out.subgroup_early_outs);
    std::vector<ValueId> wave_ops;
    const bool permits_subgroups = permits_half_subgroups(ir, wave_ops);
    const auto all_half_local = [&](const std::vector<ValueId>& local) {
        return std::all_of(wave_ops.begin(), wave_ops.end(),
                           [&](ValueId id) { return std::binary_search(local.begin(), local.end(), id); });
    };
    const bool has_unpromoted_wave_op = [&]() {
        std::vector<uint8_t> hl_mark(ir.insts.size(), 0);
        for (ValueId v : out.half_local)
            if (v < hl_mark.size())
                hl_mark[v] = 1;
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead)
                continue;
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if ((ins.op == Op::MaskAny || ins.op == Op::MaskFromLane || ins.op == Op::ReadFirstLane) &&
                    !hl_mark[id])
                    return true;
            }
        }
        return false;
    }();
    LaneForm* used_form = &L;
    ComputeForm H(ir);
    if (!out.half_why.empty() || (!out.subgroup_early_outs && has_unpromoted_wave_op)) {
        // S-4: retry two-halves proof in half_mode (C_H half-uniform class & skip-guard presence) whenever L failed
        // OR left unpromoted MaskAny/MaskFromLane/ReadFirstLane ops that half_mode's C_H/skip-guard proof can
        // promote to half-local (eliminating v_xchg BAR.SYNC barriers in WorkgroupLockstep as well as enabling
        // split-subgroup mode when permits_subgroups holds).
        H.half_mode = true;
        active_lane_pairs_into(H);
        drop_active_lane_reads(H);
        std::vector<ValueId> h_hl;
        ValueId h_at = 0;
        uint32_t h_eo = 0;
        if (half_form(H, h_hl, h_at, &h_eo).empty() &&
            (!out.half_why.empty() ||
             (!h_eo && ((permits_subgroups && all_half_local(h_hl)) || h_hl.size() > out.half_local.size())))) {
            out.used_origins |= H.used_origins;
            out.half_why.clear();
            out.half_local = std::move(h_hl);
            out.subgroup_early_outs = h_eo;
            used_form = &H;
            whole_at = find_whole_at(H, true);
        } else if (H.used_origins) {
            out.used_origins = true;
        }
    }
    if (!out.half_why.empty() && ir.stage == Stage::compute) {
        std::vector<ValueId> eo_hl;
        uint32_t eo_n = 0;
        if (early_out_half_local(L, eo_hl, eo_n).empty()) {
            out.half_why.clear();
            out.half_local = std::move(eo_hl);
            out.subgroup_early_outs = eo_n;
        }
    }
    if (out.half_why.empty() && whole_at) {
        // C7b (D-C7b): in a single-wave workgroup (group_size <= ir.wave), wave-uniform branches are group-uniform,
        // so halves can diverge only inside non_wu flow or the arms/loops of a half_local MaskAny branch. In a
        // multi-wave group, a barrier/sync/message in apart(b) can still be reached by one wave alone.
        const bool one_wave = is_single_wave_compute(ir);
        bool blocked = !one_wave;
        if (one_wave) {
            std::vector<uint8_t> hl_set(ir.insts.size(), 0);
            for (ValueId v : out.half_local)
                if (v < hl_set.size())
                    hl_set[v] = 1;
            std::vector<uint8_t> split_blk(used_form->nb(), 0);
            for (BlockId b = 0; b < used_form->nb(); b++)
                if (b < used_form->non_wu.size() && used_form->non_wu[b])
                    split_blk[b] = 1;
            for (BlockId b : ir.rpo) {
                const IrBlock& B = ir.blocks[b];
                if (B.dead || !B.term || ir.insts[B.term].op != Op::CondBranch || B.succs.size() != 2)
                    continue;
                ValueId c = ir.insts[B.term].args[0];
                if (ir.insts[c].op == Op::LNot)
                    c = ir.insts[c].args[0];
                if (ir.insts[c].op != Op::MaskAny || !hl_set[c])
                    continue;
                const uint32_t J = used_form->ipdom[b];
                for (int k = 0; k < 2; k++)
                    for (BlockId x : used_form->region(B.succs[k], J))
                        split_blk[x] = 1;
            }
            used_form->each_live([&](ValueId id) {
                const IrInst& i = ir.insts[id];
                const bool whole = i.op == Op::Barrier || i.op == Op::SendMsg ||
                                   (i.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup));
                if (whole && split_blk[i.block])
                    blocked = true;
            });
        }
        if (blocked) {
            out.half_why = "a barrier or message in flow the group or halves may take apart";
            out.half_local.clear();
        }
    }
    out.half_subgroups =
        permits_subgroups && out.half_why.empty() && !out.subgroup_early_outs && all_half_local(out.half_local);
    return out;
}

WaveModeDecision choose_wave_mode_compute(const IrModule& ir, const EmitOptions& opts) {
    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    if (!ir.outlined.empty() && ir.pre_outline_valid && ir.pre_outline_sg == sg && !ir.compute_shell && !ir.builder) {
        WaveModeDecision out;
        out.ok = true;
        out.mode = ir.pre_outline_mode;
        out.subgroup_early_outs = ir.pre_outline_eo;
        out.required_passes = ir.pre_outline_req_passes;
        if (out.mode != WaveMode::Independent) {
            for (ValueId id = 1; id < ir.insts.size(); id++) {
                const IrInst& ins = ir.insts[id];
                if (!(ins.flags & IF_Dead) && (ins.flags & IF_OutlineHalfLocal))
                    out.half_local.push_back(id);
            }
        }
        return out;
    }
    WaveModeDecision out = choose_wave_mode_default(ir, opts);
    auto c4 = [&] {
        if (out.mode == WaveMode::SubgroupConvergent && ir.wave == 64 && sg < 64)
            out.mode = WaveMode::WorkgroupLockstep;
    };
    const bool vote = ir.uses_lds && branches_on_a_vote(ir);
    const bool imp = has_multiblock_implicit_deriv(ir);
    ComputeLanes lanes;
    const bool lds_needs_wave = ir.uses_lds && !ir.lds_wave_independent;
    if (out.mode != WaveMode::Independent || vote || imp || lds_needs_wave)
        lanes = compute_lanes(ir, ir.wave == 64 && sg < 64, !imp && !lds_needs_wave);
    if (lanes.used_origins)
        out.required_passes |= Pass_Origins;
    const bool c6 = !imp && lanes.one_lane;
    if (c6)
        out.mode = WaveMode::Independent;
    if (imp && out.mode == WaveMode::Independent) // C8
        out.mode = (ir.wave == 32 || sg >= 64) ? WaveMode::SubgroupConvergent : WaveMode::WorkgroupLockstep;
    auto c7 = [&] {
        if (out.mode == WaveMode::WorkgroupLockstep && lanes.one_wave_non_wu_whole) {
            out.ok = false;
            out.refusal_reason = Reason::unsupported_construct;
            out.refusal_detail = "a barrier, message, or LDS sync in non-wave-uniform flow of a single-wave group";
            out.half_local.clear();
            return;
        }
        if (out.mode == WaveMode::WorkgroupLockstep && lanes.half_why.empty()) {
            out.half_local = lanes.half_local;
            out.subgroup_early_outs = lanes.subgroup_early_outs;
            if (sg == 32 && lanes.half_subgroups)
                out.mode = WaveMode::SubgroupConvergent;
        }
    };
    if (!ir.uses_lds) {
        c4();
        c7();
        return out;
    }
    out.required_passes |= Pass_Lds;
    if (!(ir.passes_run & Pass_Lds)) { // C1
        out.ok = false;
        out.refusal_reason = Reason::unsupported_construct;
        out.refusal_detail = "a local data share whose hazards no pass checked (pass_lds did not run)";
        return out;
    }
    const bool c5 = vote && !c6;
    if ((!ir.lds_wave_independent || c5) && out.mode == WaveMode::Independent) // C2, C5
        out.mode = (ir.wave == 32 || sg >= 64) ? WaveMode::SubgroupConvergent : WaveMode::WorkgroupLockstep;
    c4();
    c7();
    return out;
}

} // namespace xlat::ir
