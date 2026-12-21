// The two-halves form (half_form.h).
#include "half_form.h"

#include <algorithm>
#include <functional>
#include <unordered_map>

namespace xlat::ir {

namespace {
using lane::is_cross_lane;
constexpr uint8_t C_U = LaneForm::C_U, C_W = LaneForm::C_W, C_H = LaneForm::C_H;
constexpr uint8_t W_BUSY = LaneForm::W_BUSY, W_YES = LaneForm::W_YES, W_NO = LaneForm::W_NO;
template <class F> void operands(const IrInst& u, F&& f) {
    LaneForm::operands(u, f);
}

enum class HalfFailKind : uint8_t {
    None,
    ArmUsesPresence,
    PresenceRelied,
    R6EmptyHalf,
    HalfDivCrossRead,
    Other,
};

// Shared two-halves analysis state (users, whole-mask memo, zero-exchange check, ballot own-bits walk),
// used by both `half_form` and `half_form_unshown`.
struct HalfCheckCtx {
    LaneForm& L;
    const IrModule& ir;
    const std::vector<std::vector<ValueId>>& users;
    std::unordered_map<ValueId, uint8_t> whole_memo;
    std::vector<ValueId> whole_prov;
    int whole_depth = 0;

    explicit HalfCheckCtx(LaneForm& form)
        : L(form), ir(form.ir), users((form.ensure_live_users(), form.live_users_cache)) {}

    const IrInst& I(ValueId v) const { return L.I(v); }
    bool apart(BlockId b) const { return half_apart(L, b); }

    // A vote (or its negation) in flow the halves may take apart: each half's own.
    bool half_vote(ValueId v) const {
        const IrInst& x = I(v);
        const ValueId a = x.op == Op::LNot ? x.args[0] : v;
        return I(a).op == Op::MaskAny && apart(I(a).block);
    }

    // L4b: a mask is whole (identical full 64-bit console mask in both halves) when every ballot it rests on sits in
    // !apart and every MaskSelect/Phi along the way is wave-uniform.
    bool whole_mask(ValueId v) {
        if (!v)
            return false;
        const IrInst& x = I(v);
        if (x.ty != Ty::Mask)
            return false;
        switch (x.op) {
        case Op::MaskConst:
        case Op::MaskEntry:
            return true;
        case Op::MaskFromLane:
            return !apart(x.block);
        case Op::MaskBfm:
        case Op::MaskFromBits: // words the same in every lane of the group, so in both halves (D-L4b)
            return L.cls[x.args[0]] == C_U && (!x.args[1] || L.cls[x.args[1]] == C_U);
        default:
            break;
        }
        uint8_t& st = whole_memo[v];
        if (st == W_BUSY)
            return true;
        if (st)
            return st == W_YES;
        st = W_BUSY;
        const size_t mark = whole_prov.size();
        whole_depth++;
        bool r = false;
        switch (x.op) {
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            r = whole_mask(x.args[0]) && whole_mask(x.args[1]);
            break;
        case Op::MaskNot:
        case Op::MaskWqm:
        case Op::Copy:
            r = whole_mask(x.args[0]);
            break;
        case Op::MaskSelect: // a condition the same in every lane of the wave, not a vote the halves take apart (D-L4b)
            r = L.cls[x.args[0]] <= C_W && !half_vote(x.args[0]) && whole_mask(x.args[1]) && whole_mask(x.args[2]);
            break;
        case Op::Phi: // where no branch the group does not take together meets (so no half-split one; D-L4b)
            if (!x.extra.empty() && L.sync[x.block] == C_U && L.floor[x.block] == C_U) {
                r = true;
                for (size_t k = 0; r && k < x.extra.size(); k += 2)
                    r = whole_mask(x.extra[k]);
            }
            break;
        default:
            break;
        }
        uint8_t& done = whole_memo[v];
        if (r) {
            done = W_YES;
            if (whole_depth > 1)
                whole_prov.push_back(v);
        } else {
            for (size_t k = mark; k < whole_prov.size(); k++)
                whole_memo.erase(whole_prov[k]);
            whole_prov.resize(mark);
            done = W_NO;
        }
        if (--whole_depth == 0)
            whole_prov.clear();
        return r;
    }

    bool zero_xchg_ok(ValueId id) {
        const IrInst& u = I(id);
        if (is_intra_half_op(u.op))
            return true; // L4a: strictly intra-32-lane shuffle (zero v_xchg in spv_wave.cpp)
        if (is_mask_query_op(u.op)) {
            if (u.op == Op::MaskEq || u.op == Op::MaskNe)
                return whole_mask(u.args[0]) && whole_mask(u.args[1]);
            return whole_mask(u.args[0]);
        }
        return false;
    }
};

std::string run_half_form(LaneForm& L, HalfCheckCtx& ctx, std::vector<ValueId>& half_local, ValueId& at,
                          uint32_t* subgroup_early_outs, HalfFailKind* fail_kind = nullptr,
                          std::vector<ValueId>* zero_xchg = nullptr) {
    // the one-lane form's results this reads
    const IrModule& ir = L.ir;
    const auto &cls = L.cls, &live = L.live;
    const bool lds = L.lds, stores = L.stores;
    const auto& failures = L.failures;
    const auto &presence_reads = L.presence_reads, &shown_uniform = L.shown_uniform;
    const auto& shown_branches = L.shown_branches;
    const auto& presence_relied = L.presence_relied;
    const auto& users_ = ctx.users;
    auto I = [&](ValueId v) -> const IrInst& { return L.I(v); };
    auto each_live = [&](auto&& f) { L.each_live(f); };
    auto apart = [&](BlockId b) { return ctx.apart(b); };
    auto is_mask_query = is_mask_query_op;
    auto zero_xchg_ok = [&](ValueId id) { return ctx.zero_xchg_ok(id); };
    auto fail = [&](HalfFailKind k, ValueId v, std::string msg) {
        at = v;
        if (fail_kind)
            *fail_kind = k;
        return msg;
    };
    half_local.clear();
    at = 0;
    if (subgroup_early_outs)
        *subgroup_early_outs = 0;
    if (fail_kind)
        *fail_kind = HalfFailKind::None;
    auto sole_branch_vote = [&](ValueId vote, ValueId term) {
        if (users_[vote].size() != 1)
            return false;
        const ValueId u = users_[vote][0];
        if (u == term)
            return true;
        return I(u).op == Op::LNot && users_[u].size() == 1 && users_[u][0] == term;
    };
    auto arm_has_sync = [&](const std::vector<BlockId>& arm) {
        const bool mesh_drops_barriers = ir.stage == Stage::mesh && !lds && !stores;
        for (BlockId x : arm)
            for (ValueId id : ir.blocks[x].body) {
                if (!live[id] || (I(id).flags & IF_Dead))
                    continue;
                const IrInst& u = I(id);
                if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                    return true;
                if (u.op == Op::Barrier && !mesh_drops_barriers)
                    return true;
                if (u.op == Op::SendMsg && ir.stage != Stage::mesh)
                    return true;
            }
        return false;
    };
    // R-6 (decided for Stage::mesh, mirroring C9 in compute): a wave-wide vote read only by a branch in apart() is
    // taken per 32-lane half when:
    //  - the vote reaches only the branch (MaskAny or dead-count MaskPopCount ==/!= 0);
    //  - neither arm holds a cross-half exchange, a barrier (unless mesh drops it), a message, or a group-wide write;
    //  - a half with no active lane skips both arms (either skip-to-join MaskAny, or enclosed by a half-local presence
    //    guard so an empty half never reaches the branch).
    std::vector<uint8_t> r6_popcnt(ir.insts.size(), 0);
    std::vector<uint8_t> r6_rfl(ir.insts.size(), 0);
    std::vector<uint8_t> r6_readlane(ir.insts.size(), 0);
    std::vector<uint8_t> r6_branch(L.nb(), 0);
    std::vector<uint8_t> r6_in_region(L.nb(), 0);
    std::vector<ValueId> r6_popcnt_masks;
    std::vector<std::pair<ValueId, ValueId>> r6_presence_req; // (presence_by vote, branch term)
    if (ir.stage == Stage::mesh) {
        // R-6 associative, idempotent wave reductions (min/max/and/or — never sum/count/prefix):
        //   rl_hi = ReadLane(v_half, k_hi)   (k_hi >= 32, sole user is comb)
        //   comb  = red_op(rl_hi, v_half)    (sole user is rl_lo)
        //   rl_lo = ReadLane(comb, k_lo)     (k_lo == k_hi - 32)
        // Marking both ReadLanes half-local lowers each to OpGroupNonUniformShuffle(lane & 31) so each 32-lane half
        // computes its own 32-lane reduction with zero v_xchg barriers.
        auto is_idem_reduce = [](Op op) {
            return op == Op::IMinS || op == Op::IMinU || op == Op::IMaxS || op == Op::IMaxU || op == Op::FMin ||
                   op == Op::FMax || op == Op::IAnd || op == Op::IOr;
        };
        each_live([&](ValueId id) {
            const IrInst& lo = I(id);
            if (lo.op != Op::ReadLane || !apart(lo.block))
                return;
            uint32_t k_lo = 0;
            if (!ir.is_const32(lo.args[1], k_lo) || k_lo >= 32)
                return;
            const ValueId comb_id = lo.args[0];
            const IrInst& comb = I(comb_id);
            if (!is_idem_reduce(comb.op) || comb.block != lo.block)
                return;
            ValueId hi_id = 0, v_half = 0;
            if (I(comb.args[0]).op == Op::ReadLane) {
                hi_id = comb.args[0];
                v_half = comb.args[1];
            } else if (I(comb.args[1]).op == Op::ReadLane) {
                hi_id = comb.args[1];
                v_half = comb.args[0];
            } else {
                return;
            }
            const IrInst& hi = I(hi_id);
            uint32_t k_hi = 0;
            if (hi.block != lo.block || hi.args[0] != v_half || !ir.is_const32(hi.args[1], k_hi) || k_hi != k_lo + 32 ||
                users_[hi_id].size() != 1 || users_[hi_id][0] != comb_id)
                return;
            if (!L.presence[lo.block] || !L.presence_by[lo.block])
                return;
            r6_readlane[hi_id] = 1;
            r6_readlane[id] = 1;
            r6_presence_req.push_back({L.presence_by[lo.block], id});
        });
        auto arm_r6_forbidden = [&](BlockId b_br, const std::vector<BlockId>& arm) {
            const bool mesh_drops_barriers = !lds && !stores;
            for (BlockId x : arm) {
                if (!L.dominates(b_br, x) && shown_uniform.count(x))
                    return true;
                for (ValueId id : ir.blocks[x].body) {
                    if (!live[id] || (I(id).flags & IF_Dead))
                        continue;
                    if (!L.dominates(b_br, x) && presence_reads.count(id))
                        return true;
                    const IrInst& u = I(id);
                    if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                        return true;
                    if (u.op == Op::Barrier && !mesh_drops_barriers)
                        return true;
                    if (u.op == Op::SendMsg || (u.op == Op::ReadLane && !r6_readlane[id]) || u.op == Op::WriteLane ||
                        u.op == Op::WorkgroupAny)
                        return true;
                    if (u.op == Op::LdsWrite || u.op == Op::LdsAtomic || lane::is_store(u.op))
                        return true;
                }
            }
            return false;
        };
        // Identify R-6 wave-vote branches in apart(b):
        //  V1: CondBranch on MaskAny(m) (or !MaskAny(m)) whose vote reaches only the branch.
        //  V2: CondBranch on ICmp(EQ/NE, MaskPopCount(m), 0) (or !ICmp) whose count and icmp reach only the branch.
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead || !B.term || I(B.term).op != Op::CondBranch || !apart(b) || B.succs.size() != 2)
                continue;
            const uint32_t J = L.ipdom[b];
            if (J >= L.nb())
                continue;
            const IrInst& br = I(B.term);
            ValueId c = br.args[0];
            bool neg = false;
            if (I(c).op == Op::LNot) {
                if (users_[c].size() != 1 || users_[c][0] != B.term)
                    continue;
                neg = true;
                c = I(c).args[0];
            }
            ValueId pop_id = 0, pop_mask = 0;
            if (I(c).op == Op::MaskAny) {
                if (!sole_branch_vote(c, B.term))
                    continue;
            } else if (I(c).op == Op::ICmp) {
                const CmpPred pr = CmpPred(I(c).sub & 0xf);
                if ((pr != CmpPred::NE && pr != CmpPred::EQ) || users_[c].size() != 1)
                    continue;
                uint32_t z = 1;
                ValueId lhs = 0;
                if (ir.is_const32(I(c).args[1], z) && z == 0)
                    lhs = I(c).args[0];
                else if (ir.is_const32(I(c).args[0], z) && z == 0)
                    lhs = I(c).args[1];
                else
                    continue;
                if (I(lhs).op != Op::MaskPopCount || users_[lhs].size() != 1 || users_[lhs][0] != c)
                    continue;
                if (pr == CmpPred::EQ)
                    neg = !neg; // EQ 0: taken is all-zero (equal), fall is non-zero
                pop_id = lhs;
                pop_mask = I(lhs).args[0];
            } else {
                continue;
            }
            const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
            const std::vector<BlockId> r0 = L.region(B.succs[0], J);
            const std::vector<BlockId> r1 = L.region(B.succs[1], J);
            if (arm_r6_forbidden(b, r0) || arm_r6_forbidden(b, r1))
                continue;
            // Empty half must skip both arms: require an enclosing half-local presence guard (presence[b] != 0,
            // presence_by[b] verified half-local below) so no half with zero active lanes reaches b.
            if (!L.presence[b] || !L.presence_by[b])
                continue;
            r6_presence_req.push_back({L.presence_by[b], B.term});
            r6_branch[b] = 1;
            for (BlockId x : r0)
                r6_in_region[x] = 1;
            for (BlockId x : r1)
                r6_in_region[x] = 1;
            if (pop_id) {
                r6_popcnt[pop_id] = 1;
                r6_popcnt_masks.push_back(pop_mask);
                // Check all-equal pattern: pop_mask = MaskXor(ballot, exec_m) or MaskAndN2(exec_m, ballot) where
                // ballot = MaskFromLane(eq) or MaskFromLane(LAnd(exec_b, eq)), eq = ICmp(EQ, rfl, v), rfl =
                // ReadFirstLane(v, exec_m). If every other use of rfl lies in blocks dominated by the all-equal edge
                // `none_s`, rfl is exact per 32-lane half.
                const IrInst& pm = I(pop_mask);
                ValueId bal = 0, exec_m = 0;
                if (pm.op == Op::MaskXor) {
                    if (I(pm.args[0]).op == Op::MaskFromLane) {
                        bal = pm.args[0];
                        exec_m = pm.args[1];
                    } else if (I(pm.args[1]).op == Op::MaskFromLane) {
                        bal = pm.args[1];
                        exec_m = pm.args[0];
                    }
                } else if (pm.op == Op::MaskAndN2 && I(pm.args[1]).op == Op::MaskFromLane) {
                    exec_m = pm.args[0];
                    bal = pm.args[1];
                }
                if (bal && exec_m) {
                    ValueId eq_v = I(bal).args[0];
                    if (I(eq_v).op == Op::LAnd) {
                        if (I(I(eq_v).args[1]).op == Op::ICmp &&
                            (L.bit_equal(I(eq_v).args[0], exec_m) || L.within(I(eq_v).args[0], exec_m)))
                            eq_v = I(eq_v).args[1];
                        else if (I(I(eq_v).args[0]).op == Op::ICmp &&
                                 (L.bit_equal(I(eq_v).args[1], exec_m) || L.within(I(eq_v).args[1], exec_m)))
                            eq_v = I(eq_v).args[0];
                    }
                    const IrInst& eqi = I(eq_v);
                    if (eqi.op == Op::ICmp && CmpPred(eqi.sub & 0xf) == CmpPred::EQ) {
                        ValueId rfl = 0, src = 0;
                        if (I(eqi.args[0]).op == Op::ReadFirstLane) {
                            rfl = eqi.args[0];
                            src = eqi.args[1];
                        } else if (I(eqi.args[1]).op == Op::ReadFirstLane) {
                            rfl = eqi.args[1];
                            src = eqi.args[0];
                        }
                        if (rfl && I(rfl).args[0] == src && L.same(I(rfl).args[1], exec_m) && L.presence[b] &&
                            L.within(L.presence[b], exec_m)) {
                            bool ok_uses = ir.blocks[none_s].preds.size() == 1;
                            for (ValueId u : users_[rfl]) {
                                if (!ok_uses)
                                    break;
                                if (u == eq_v)
                                    continue;
                                ok_uses = L.dominates(none_s, I(u).block);
                            }
                            if (ok_uses)
                                r6_rfl[rfl] = 1;
                        }
                    }
                }
            }
        }
    }
    // Check whether a branch condition inside an R-6 region (e.g. a multi-exit early-out loop whose floor was raised
    // to C_V by LaneForm) is subgroup-uniform (derived only from scalar/wave ops and half-local votes/reads, never a
    // per-lane VGPR value).
    std::unordered_map<ValueId, uint8_t> hu_memo;
    std::function<bool(ValueId)> is_half_uniform = [&](ValueId v) -> bool {
        if (!v)
            return true;
        if (cls[v] <= C_W)
            return true;
        const IrInst& x = I(v);
        switch (x.op) {
        case Op::Const32:
        case Op::Const64:
        case Op::ConstBool:
        case Op::MaskConst:
        case Op::MaskEntry:
        case Op::Undef:
            return true;
        case Op::Entry:
            return x.scope >= Scope::ConsoleWave;
        case Op::MaskAny:
            return true; // every MaskAny in apart() is half-local (subgroup-uniform)
        case Op::MaskPopCount:
            return r6_popcnt[v] || zero_xchg_ok(v);
        case Op::ReadFirstLane:
            return r6_rfl[v] || cls[x.args[0]] <= C_W;
        case Op::ReadLane:
            return r6_readlane[v] != 0;
        case Op::LaneSelect:
        case Op::MbcntLo:
        case Op::MbcntHi:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad:
        case Op::ImgSample:
        case Op::ImgGetResinfo:
        case Op::LdsRead:
        case Op::LdsAtomic:
        case Op::BufAtomic:
        case Op::GlobalAtomic:
        case Op::ImgAtomic:
        case Op::BvhIntersect:
        case Op::MaskFromLane:
        case Op::MaskFromBits:
        case Op::MaskBfm:
            return false;
        default:
            if (is_cross_lane(x.op))
                return false;
            break;
        }
        uint8_t& st = hu_memo[v];
        if (st == W_BUSY)
            return true;
        if (st)
            return st == W_YES;
        st = W_BUSY;
        bool r = true;
        operands(x, [&](ValueId a, size_t) { r = r && is_half_uniform(a); });
        hu_memo[v] = r ? W_YES : W_NO;
        return r;
    };
    std::unordered_set<BlockId> r6_used_branches;
    std::unordered_set<ValueId> r6_used_ops;
    std::vector<std::pair<ValueId, ValueId>> wave_wide_vote_reads; // (vote, reader)
    auto reader_of_wave_wide_vote = [&](ValueId reader, std::vector<ValueId>* out_votes) -> bool {
        if (!reader || reader >= ir.insts.size())
            return false;
        const IrInst& u = I(reader);
        bool any = false, ok = true;
        operands(u, [&](ValueId a, size_t) {
            if (!a || a >= ir.insts.size())
                return;
            ValueId vr = 0;
            if (I(a).op == Op::MaskAny)
                vr = a;
            else if (I(a).op == Op::LNot && I(a).args[0] && I(I(a).args[0]).op == Op::MaskAny)
                vr = I(a).args[0];
            if (!vr)
                return;
            any = true;
            if (apart(I(vr).block)) {
                ok = false;
                return;
            }
            if (out_votes)
                out_votes->push_back(vr);
        });
        return any && ok;
    };
    for (const LaneForm::Failure& f : failures)
        if (apart(f.in)) {
            if (is_cross_lane(I(f.at).op) && f.why.rfind("a cross-lane operation", 0) == 0 && zero_xchg_ok(f.at))
                continue;
            if (is_cross_lane(I(f.at).op) && f.why.rfind("a cross-lane operation", 0) == 0 &&
                (r6_popcnt[f.at] || r6_readlane[f.at])) {
                if (r6_popcnt[f.at])
                    r6_used_branches.insert(f.in);
                else
                    r6_used_ops.insert(f.at);
                continue;
            }
            if (r6_rfl[f.at] && f.why == "a first-lane read of a value that differs between lanes") {
                r6_used_branches.insert(f.in);
                continue;
            }
            if (r6_branch[f.in]) {
                if (f.at == ir.blocks[f.in].term &&
                    (f.why == "a lane-dependent branch whose skip side is not its join" ||
                     f.why == "a branch on a value that differs between lanes" ||
                     f.why == "a loop whose exit is lane-dependent, left another way too" ||
                     f.why == "a loop whose exit is lane-dependent, its exit not shown within the loop's exec")) {
                    r6_used_branches.insert(f.in);
                    continue;
                }
                if (f.why == "a write in a lane-dependent branch under an exec wider than the branch's" ||
                    f.why == "a value changed where some lanes skipped it, read after" ||
                    f.why == "a write in a loop whose exit is lane-dependent, under an exec wider than the loop's" ||
                    f.why == "a value a loop whose exit is lane-dependent leaves behind, its last iteration's on the "
                             "console") {
                    r6_used_branches.insert(f.in);
                    continue;
                }
            }
            if (r6_in_region[f.in] && f.at == ir.blocks[f.in].term &&
                f.why == "a branch on a value that differs between lanes" && is_half_uniform(I(f.at).args[0])) {
                r6_used_branches.insert(f.in);
                continue;
            }
            if (f.at < ir.insts.size() && (I(f.at).flags & IF_ExecBranchLifted) &&
                f.why == "a branch on a value that differs between lanes")
                continue;
            if (f.why == "a vote (any lane of a mask that differs between lanes) read as a value" &&
                f.at < ir.insts.size() && f.in == I(f.at).block) {
                std::vector<ValueId> vrs;
                if (reader_of_wave_wide_vote(f.at, &vrs)) {
                    for (ValueId vr : vrs)
                        wave_wide_vote_reads.push_back({vr, f.at});
                    continue;
                }
            }
            at = f.at;
            return f.why + ", in flow the group does not take together";
        }
    std::vector<uint8_t> local(ir.insts.size(), 0);
    std::string why;
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (!why.empty() || !apart(u.block))
            return;
        if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)) {
            why = "a shared-memory sync in flow the group does not take together";
            at = id;
        } else if (is_single_wave_compute(ir) && (u.op == Op::Barrier || u.op == Op::SendMsg)) {
            why = "a barrier or message in flow the halves may take apart";
            at = id;
        } else if (u.op == Op::MaskAny || u.op == Op::ReadFirstLane || (u.op == Op::ReadLane && r6_readlane[id])) {
            local[id] = 1; // shown above (every failure of the one-lane proof is outside this flow)
        } else if (u.op == Op::ReadLane || u.op == Op::WorkgroupAny || u.op == Op::WriteLane ||
                   (is_mask_query(u.op) && !zero_xchg_ok(id) && !r6_popcnt[id])) {
            why = std::string("an operation that exchanges between the halves (") + op_name(u.op) +
                  "), in flow the group does not take together";
            at = id;
        }
    });
    if (!why.empty())
        return why;
    // A shown lane-dependent branch whose vote sits in a group-uniform block must also be half-local when its arm
    // relies on presence[] (a present-uniform branch or presence-proved first-lane read), so an empty half skips the
    // arm instead of evaluating it with no active lane; marking it half-local is sound when the vote feeds only this
    // branch and the arm contains no barrier, shared-memory sync, or non-mesh message (K-3).
    auto arm_uses_presence = [&](const std::vector<BlockId>& arm) {
        for (BlockId x : arm) {
            if (!apart(x))
                continue;
            if (shown_uniform.count(x))
                return true;
            for (ValueId id : ir.blocks[x].body)
                if (live[id] && !(I(id).flags & IF_Dead) && presence_reads.count(id))
                    return true;
        }
        return false;
    };
    struct OptVote {
        std::vector<ValueId> votes;
        std::vector<BlockId> arms;
        ValueId req_local = 0; // must stay half-local for these votes to remain half-local (e.g. presence_by)
    };
    std::vector<OptVote> opt_votes;
    // S-4 (half_mode only): a GU MaskAny vote feeding sync-free skip guards (directly or through LAnd/LOr/LNot/Phi),
    // WorkgroupAny, or predicated effects under masked_exec is sound per 32-lane half ONLY when every live Phi at
    // every guarded join is masked_to its pre-branch value under sg.mask (so an empty half skipping the arm sees the
    // exact same value in every lane as the console wave64 entering the arm; never a divergent scalar live-out).
    // Must run BEFORE shown_branches's sole_branch_vote early-return so compound guards LAnd(p, vote) get marked first.
    // A second skip test can hide a changed live-out from an empty half. Both tests must use
    // the same mask and remain half-local, and every use must be behind the second active edge.
    auto repeated_guard = [&](BlockId join, ValueId mask) -> std::pair<ValueId, BlockId> {
        if (ir.stage != Stage::compute || ir.compute_shell || ir.builder)
            return {};
        const ValueId term = ir.blocks[join].term;
        if (I(term).op != Op::CondBranch)
            return {};
        ValueId vote = I(term).args[0];
        const bool negated = I(vote).op == Op::LNot;
        if (negated)
            vote = I(vote).args[0];
        if (I(vote).op != Op::MaskAny || !sole_branch_vote(vote, term))
            return {};
        const ValueId other = I(vote).args[0];
        if (mask != other && (I(mask).op != Op::MaskAnd || I(other).op != Op::MaskAnd ||
                              I(mask).args[0] != I(other).args[0] || I(mask).args[1] != I(other).args[1]))
            return {};
        const BlockId active = negated ? cbranch_fall(I(term).imm) : cbranch_taken(I(term).imm);
        const BlockId skip = negated ? cbranch_taken(I(term).imm) : cbranch_fall(I(term).imm);
        if (active == skip || ir.blocks[active].preds.size() != 1 || ir.blocks[active].preds[0] != join)
            return {};
        return {vote, active};
    };
    auto uses_inside = [&](ValueId value, BlockId active) {
        std::vector<ValueId> pending{value};
        std::unordered_set<ValueId> seen{value};
        while (!pending.empty()) {
            const ValueId v = pending.back();
            pending.pop_back();
            for (ValueId u : users_[v]) {
                const IrInst& ins = I(u);
                if (L.dominates(active, ins.block))
                    continue;
                if (ins.op != Op::Copy && ins.op != Op::Bitcast)
                    return false;
                if (seen.insert(u).second)
                    pending.push_back(u);
            }
        }
        return true;
    };
    auto join_phis_masked = [&](BlockId br_blk, uint32_t join_blk, const std::vector<BlockId>& arm, ValueId mask,
                                ValueId* required_vote = nullptr) -> bool {
        if (join_blk >= L.nb())
            return true;
        std::vector<uint8_t> in_r(L.nb(), 0);
        for (BlockId x : arm)
            in_r[x] = 1;
        L.masked_memo.clear();
        L.region_only = &in_r;
        L.region_from = br_blk;
        const auto [repeat, active] = required_vote ? repeated_guard(join_blk, mask) : std::pair<ValueId, BlockId>{};
        bool ok = true;
        for (ValueId pid : ir.blocks[join_blk].phis) {
            if (!live[pid] || (I(pid).flags & IF_Dead))
                continue;
            const IrInst& ph = I(pid);
            ValueId vb = 0;
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                if (ph.extra[k + 1] == br_blk)
                    vb = ph.extra[k];
            if (!vb) {
                ok = false;
                break;
            }
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                const BlockId from = BlockId(ph.extra[k + 1]);
                if (from < L.nb() && in_r[from] && !L.edge_masked_by_lifted(from, BlockId(join_blk), mask, in_r) &&
                    !L.masked_to(ph.extra[k], vb, mask, in_r)) {
                    if (repeat && uses_inside(pid, active)) {
                        *required_vote = repeat;
                        break;
                    }
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
        }
        L.region_only = nullptr;
        return ok;
    };
    if (L.half_mode) {
        std::vector<uint32_t> rpo_pos(L.nb(), ~0u);
        for (uint32_t k = 0; k < ir.rpo.size(); k++)
            if (ir.rpo[k] < rpo_pos.size())
                rpo_pos[ir.rpo[k]] = k;
        for (const LaneForm::SkipGuard& sg : L.skip_guards) {
            if (!sg.vote || local[sg.vote] || arm_has_sync(sg.arm))
                continue;
            const BlockId vote_blk = I(sg.vote).block;
            // 1. Verify every transitive predicate consumer of sg.vote is sound per-half.
            bool vote_ok = true;
            std::vector<BlockId> sg_all_arms = sg.arm;
            std::vector<ValueId> stk{sg.vote};
            std::unordered_set<ValueId> vis{sg.vote};
            while (!stk.empty() && vote_ok) {
                const ValueId cur = stk.back();
                stk.pop_back();
                for (ValueId u : users_[cur]) {
                    const IrInst& ui = I(u);
                    if (ui.op == Op::WorkgroupAny)
                        continue; // WorkgroupAny ORs across all subgroups (half-local == wave-wide)
                    if (ui.op == Op::Phi) {
                        // G-2: never let a half-local vote cross a back/retreating edge into a later loop iteration
                        // (where sg.mask holds the new round's mask while the Phi holds the previous round's vote).
                        bool crosses_loop = !L.dominates(vote_blk, ui.block);
                        for (size_t k = 0; !crosses_loop && k + 1 < ui.extra.size(); k += 2) {
                            if (ui.extra[k] == cur) {
                                const BlockId pred = BlockId(ui.extra[k + 1]);
                                if (pred < rpo_pos.size() && ui.block < rpo_pos.size() &&
                                    (L.dominates(ui.block, pred) || rpo_pos[pred] >= rpo_pos[ui.block]))
                                    crosses_loop = true;
                            }
                        }
                        if (crosses_loop) {
                            vote_ok = false;
                            break;
                        }
                        if (vis.insert(u).second)
                            stk.push_back(u);
                        continue;
                    }
                    if (ui.op == Op::LNot || ui.op == Op::LOr || ui.op == Op::Copy) {
                        if (vis.insert(u).second)
                            stk.push_back(u);
                        continue;
                    }
                    if (ui.op == Op::LAnd) {
                        const ValueId other = ui.args[0] == cur ? ui.args[1] : ui.args[0];
                        bool all_effect_masked = !users_[u].empty();
                        for (ValueId eu : users_[u]) {
                            const IrInst& eui = I(eu);
                            const bool is_eff = lane::has_effect(eui) || (eui.flags & IF_LdsSyncWorkgroup);
                            if (!is_eff || !L.masked_exec(other, sg.mask)) {
                                all_effect_masked = false;
                                break;
                            }
                        }
                        if (all_effect_masked)
                            continue;
                        if (vis.insert(u).second)
                            stk.push_back(u);
                        continue;
                    }
                    if (ui.op == Op::CondBranch) {
                        const BlockId bb = ui.block;
                        const uint32_t J = L.ipdom[bb];
                        if (J >= L.nb()) {
                            vote_ok = false;
                            break;
                        }
                        for (BlockId s : ir.blocks[bb].succs) {
                            if (s == J)
                                continue;
                            const std::vector<BlockId> sub_arm = L.region(s, J);
                            if (arm_has_sync(sub_arm)) {
                                vote_ok = false;
                                break;
                            }
                            if (bb != sg.b) {
                                sg_all_arms.insert(sg_all_arms.end(), sub_arm.begin(), sub_arm.end());
                                // Every write/effect in a secondary branch driven by sg.vote AND every live Phi at its
                                // join J must also be masked to sg.mask, otherwise a half with no lanes in sg.mask
                                // diverges from the console wave64.
                                std::vector<uint8_t> in_sub(L.nb(), 0);
                                for (BlockId x : sub_arm)
                                    in_sub[x] = 1;
                                L.region_only = &in_sub;
                                L.region_from = bb;
                                for (BlockId x : sub_arm) {
                                    for (ValueId id : ir.blocks[x].body) {
                                        if (!live[id] || (I(id).flags & IF_Dead))
                                            continue;
                                        const IrInst& ins = I(id);
                                        ValueId e = 0;
                                        if (ins.op == Op::LaneSelect)
                                            e = ins.args[0];
                                        else if (lane::has_effect(ins))
                                            e = lane::effect_exec(ins);
                                        else
                                            continue;
                                        if (!L.block_masked_by_lifted(x, sg.mask, in_sub) &&
                                            (!e || !L.masked_exec(e, sg.mask))) {
                                            vote_ok = false;
                                            break;
                                        }
                                    }
                                    if (!vote_ok)
                                        break;
                                }
                                L.region_only = nullptr;
                                if (!vote_ok || !join_phis_masked(bb, J, sub_arm, sg.mask)) {
                                    vote_ok = false;
                                    break;
                                }
                            }
                        }
                        continue;
                    }
                    if (ui.op == Op::Select || ui.op == Op::MaskSelect) {
                        // A vote feeding Select/MaskSelect changes scalar/merged values across halves unless both
                        // halves agree; keep the GU vote wave-wide (non-local) instead of promoting to half-local.
                        vote_ok = false;
                        break;
                    }
                    vote_ok = false;
                    break;
                }
            }
            if (!vote_ok)
                continue;
            // 2. Verify every live Phi at sg.join is masked_to its pre-branch value under sg.mask (F-2: regardless of
            // what reads the Phi — stores, branches, addresses, or exchanges).
            ValueId required_vote = 0;
            if (!join_phis_masked(sg.b, sg.join, sg.arm, sg.mask, &required_vote))
                vote_ok = false;
            if (vote_ok) {
                local[sg.vote] = 1;
                opt_votes.push_back({{sg.vote}, std::move(sg_all_arms), required_vote});
            }
        }
    }
    for (const LaneForm::ShownBranch& sb : shown_branches) {
        if (local[sb.vote])
            continue;
        if (!arm_has_sync(sb.arm) && sole_branch_vote(sb.vote, ir.blocks[sb.b].term)) {
            local[sb.vote] = 1;
            opt_votes.push_back({{sb.vote}, sb.arm});
        }
    }
    // Proven lane-dependent loops (shown_loop_infos): when the loop body is sync-free and every exit's MaskAny vote
    // feeds only its exit terminator (and no !apart block in the body relies on presence), each 32-lane half can run
    // the loop independently without v_xchg barriers (pruned back to wave-wide below if any blocking exchange remains).
    for (const LaneForm::ShownLoop& sl : L.shown_loop_infos) {
        if (sl.exit_votes.empty() || arm_has_sync(sl.body))
            continue;
        bool ok = true;
        bool any_new = false;
        for (size_t k = 0; k < sl.exit_votes.size(); k++) {
            const ValueId v = sl.exit_votes[k];
            const BlockId eb = sl.exit_blks[k];
            if (!v || !sole_branch_vote(v, ir.blocks[eb].term)) {
                ok = false;
                break;
            }
            if (!local[v])
                any_new = true;
        }
        if (!ok || !any_new)
            continue;
        for (BlockId x : sl.body) {
            if (!apart(x) && shown_uniform.count(x)) {
                ok = false;
                break;
            }
        }
        if (!ok)
            continue;
        std::vector<ValueId> newly_local;
        for (ValueId v : sl.exit_votes) {
            if (!local[v]) {
                local[v] = 1;
                newly_local.push_back(v);
            }
        }
        opt_votes.push_back({std::move(newly_local), sl.body});
    }
    // Only a proven ShownBranch whose non-empty arm entry (`any_s`) dominates `blk` guarantees that every half
    // reaching `blk` holds >= 1 active lane in `presence[blk]` whenever `pb` stays half-local. A ShownLoop exit vote
    // (tested only at the back-edge, so iteration 0 can still be entered by an empty half) or a failed branch must
    // never authorize half-local promotion of inner !apart shown_uniform branches or presence_reads.
    std::vector<BlockId> sb_any_arm;
    if (!L.half_mode) {
        sb_any_arm.assign(ir.insts.size(), ~0u);
        for (const LaneForm::ShownBranch& sb : shown_branches) {
            if (!sb.vote || sb.vote >= sb_any_arm.size() || sb.b >= L.nb())
                continue;
            const ValueId term = ir.blocks[sb.b].term;
            if (!term || I(term).op != Op::CondBranch)
                continue;
            const IrInst& br = I(term);
            ValueId vc = br.args[0];
            bool neg = false;
            if (I(vc).op == Op::LNot) {
                neg = true;
                vc = I(vc).args[0];
            }
            if (vc != sb.vote)
                continue;
            sb_any_arm[sb.vote] = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        }
    }
    auto presence_branch_guards = [&](ValueId pb, BlockId blk) -> bool {
        if (!pb || pb >= local.size() || !local[pb] || pb >= sb_any_arm.size())
            return false;
        const BlockId any_s = sb_any_arm[pb];
        return any_s < L.nb() && L.dominates(any_s, blk);
    };
    // Present-uniform MaskAny branches in !apart (when !L.half_mode, so LaneForm proved <= C_W across all 64 lanes in
    // presence[b], never C_H): when presence_by[b] (`pb`) is a half-local ShownBranch dominating b through its
    // non-empty arm, every half reaching b has >= 1 active lane in p = presence[b], and within(m, p) &&
    // uniform_over(m, p) guarantees MaskAny_half(m) == MaskAny_wave(m). Adding these to opt_votes with req_local = pb
    // prevents unnecessary cascade demotion of enclosing ShownBranches; if pb is later pruned back to wave-wide,
    // req_local prunes the inner vote too.
    if (!L.half_mode) {
        std::vector<uint8_t> su_seen(L.nb(), 0);
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead || apart(b) || !shown_uniform.count(b) || !B.term || I(B.term).op != Op::CondBranch ||
                B.succs.size() != 2)
                continue;
            const ValueId pb = b < L.presence_by.size() ? L.presence_by[b] : 0;
            if (!presence_branch_guards(pb, b))
                continue;
            const uint32_t J = b < L.ipdom.size() ? L.ipdom[b] : ~0u;
            if (J >= L.nb())
                continue;
            ValueId c = I(B.term).args[0];
            bool neg = false;
            if (I(c).op == Op::LNot) {
                neg = true;
                c = I(c).args[0];
            }
            if (I(c).op != Op::MaskAny || local[c] || !sole_branch_vote(c, B.term))
                continue;
            const BlockId cb = I(c).block;
            if (cb != b && (cb >= L.presence_by.size() || L.presence_by[cb] != pb || !presence_branch_guards(pb, cb)))
                continue;
            std::vector<BlockId> arms;
            bool acyclic = true;
            for (BlockId s : B.succs) {
                for (BlockId x : L.region(s, J)) {
                    if (x == b) {
                        acyclic = false;
                        break;
                    }
                    if (!su_seen[x]) {
                        su_seen[x] = 1;
                        arms.push_back(x);
                    }
                }
                if (!acyclic)
                    break;
            }
            for (BlockId x : arms)
                su_seen[x] = 0;
            if (!acyclic || arm_has_sync(arms))
                continue;
            local[c] = 1;
            if (c < sb_any_arm.size())
                sb_any_arm[c] = neg ? cbranch_fall(I(B.term).imm) : cbranch_taken(I(B.term).imm);
            opt_votes.push_back({{c}, std::move(arms), pb});
        }
    }
    // R-6: a GU non-loop skip-to-join MaskAny branch in mesh whose arm is free of syncs/stores/messages/exchanges
    // and whose only LaneForm failures are wider-exec WWM writes inside an approved R-6 region (e.g. 610's bb30
    // WaveActiveMin under exec=-1, with no escaping Phi violation at its join) can also be taken per 32-lane half.
    if (ir.stage == Stage::mesh) {
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead || !B.term || I(B.term).op != Op::CondBranch || apart(b) || B.succs.size() != 2)
                continue;
            const IrInst& br = I(B.term);
            ValueId c = br.args[0];
            bool neg = false;
            if (I(c).op == Op::LNot) {
                neg = true;
                c = I(c).args[0];
            }
            if (I(c).op != Op::MaskAny || local[c] || !sole_branch_vote(c, B.term))
                continue;
            const uint32_t J = L.ipdom[b];
            const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
            const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
            if (J >= L.nb() || none_s != J)
                continue;
            const std::vector<BlockId> r = L.region(any_s, J);
            if (std::find(r.begin(), r.end(), b) != r.end() || arm_has_sync(r))
                continue;
            bool ok = true;
            for (const LaneForm::Failure& f : failures) {
                if (f.in != b)
                    continue;
                // Only branch-owned failures of b matter here (unrelated GU ReadFirstLane/cross-lane ops in block b
                // execute wave-wide before b's terminator).
                const bool is_br_fail =
                    f.why == "a write in a lane-dependent branch under an exec wider than the branch's" ||
                    f.why == "a value changed where some lanes skipped it, read after" ||
                    f.why == "a lane-dependent branch with no join" ||
                    f.why == "a lane-dependent branch whose skip side is not its join";
                if (!is_br_fail)
                    continue;
                if (f.why == "a write in a lane-dependent branch under an exec wider than the branch's" &&
                    I(f.at).block < L.nb() && r6_in_region[I(f.at).block])
                    continue;
                ok = false;
                break;
            }
            if (ok) {
                local[c] = 1;
                opt_votes.push_back({{c}, r});
            }
        }
    }
    // ballots: every reader takes only own bits, transitively through the mask algebra and Phis (greatest fixed point
    // via compute_own_bits, linear and order-independent).
    // Sound both inside apart() (required) and outside apart() on compute and mesh (optional barrier-free
    // OpGroupNonUniformBallot when no consumer — nor shell_returns — observes the opposite half's 32 bits; on mesh
    // this also enables LocalSize 32 packing when no other cross-half exchange remains).
    // Greatest fixed point with optional half-local votes: if an optional vote's arm contains a !apart() block with
    // any remaining non-local cross-half exchange or barrier/sync, demote that vote back to wave-wide and recompute
    // own_bits until settled, so no half-split arm can ever reach a workgroup barrier or v_xchg.
    const bool promote_gu_ballots = (ir.stage == Stage::compute || ir.stage == Stage::mesh);
    if (promote_gu_ballots) {
        // A wave-uniform ReadFirstLane or ReadLane (cls[src] <= C_W, never C_H) holds the same value in every lane of
        // both halves, so it requires zero v_xchg barrier and never blocks enclosing opt_votes.
        // Likewise, when !L.half_mode, a !apart presence-proved ReadFirstLane (presence[b] <= exec and
        // under(src, exec) <= C_W) is exact per-half whenever its presence_by vote stays half-local.
        each_live([&](ValueId id) {
            const IrInst& u = I(id);
            if (local[id])
                return;
            if (u.op == Op::ReadLane) {
                if (u.args[0] < cls.size() && cls[u.args[0]] <= C_W)
                    local[id] = 1;
                return;
            }
            if (u.op != Op::ReadFirstLane)
                return;
            if (u.args[0] < cls.size() && cls[u.args[0]] <= C_W) {
                local[id] = 1;
            } else if (!L.half_mode && !apart(u.block) && presence_reads.count(id)) {
                const ValueId pb = u.block < L.presence_by.size() ? L.presence_by[u.block] : 0;
                if (presence_branch_guards(pb, u.block)) {
                    local[id] = 1;
                    opt_votes.push_back({{id}, {}, pb});
                }
            }
        });
    }
    std::vector<ValueId> ballots;
    each_live([&](ValueId id) {
        if (I(id).op == Op::MaskFromLane)
            ballots.push_back(id);
    });
    const bool mesh_drops_barriers = ir.stage == Stage::mesh && !lds && !stores;
    auto arm_has_blocking_xchg = [&](const std::vector<BlockId>& arms) -> bool {
        for (BlockId x : arms) {
            if (apart(x))
                continue;
            for (ValueId id : ir.blocks[x].body) {
                if (!live[id] || (I(id).flags & IF_Dead))
                    continue;
                const IrInst& u = I(id);
                if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
                    return true;
                if (u.op == Op::Barrier && !mesh_drops_barriers)
                    return true;
                if (u.op == Op::SendMsg && ir.stage != Stage::mesh)
                    return true;
                if (u.op == Op::WorkgroupAny || u.op == Op::WriteLane || u.op == Op::MovRelWrite ||
                    u.op == Op::SetRegMode)
                    return true;
                if ((u.op == Op::ReadLane || u.op == Op::ReadFirstLane) && !local[id])
                    return true;
                if (u.op == Op::MaskFromLane && !local[id]) {
                    const bool uni_mfl = !ir.compute_shell && (ir.passes_run & Pass_Uniformity) && u.args[0] &&
                                         u.args[0] < ir.insts.size() && ir.insts[u.args[0]].scope >= Scope::ConsoleWave;
                    if (!uni_mfl)
                        return true;
                }
                if (u.op == Op::MaskAny && !local[id] && !ctx.whole_mask(u.args[0]))
                    return true;
                if (lane::is_cross_lane(u.op) && !zero_xchg_ok(id) && !local[id] && !r6_popcnt[id])
                    return true;
                if (is_mask_query_op(u.op) && !zero_xchg_ok(id) && !r6_popcnt[id])
                    return true;
            }
        }
        return false;
    };
    std::vector<uint8_t> ob;
    for (;;) {
        ob = compute_own_bits(L, local, &r6_popcnt);
        for (ValueId id : ballots)
            if (apart(I(id).block) || promote_gu_ballots)
                local[id] = ob[id] ? 1 : 0;
        bool pruned = false;
        for (const OptVote& ov : opt_votes) {
            bool any_local = false;
            for (ValueId v : ov.votes)
                if (local[v])
                    any_local = true;
            if (any_local && ((ov.req_local && !local[ov.req_local]) || arm_has_blocking_xchg(ov.arms))) {
                for (ValueId v : ov.votes)
                    local[v] = 0;
                pruned = true;
            }
        }
        if (!pruned)
            break;
    }
    // R6 empty-half skip guards: independently verify every IF_HalfLocal-marked GU MaskAny that is not already proven
    // half-local (runs AFTER opt_votes pruning so a pruned IF_HalfLocal vote is always verified and refused if unsafe):
    // strict SESE arm, zero sync/exchange/cross-lane/MovRelWrite/SetRegMode ops, every side effect masked under its
    // mask, and every join Phi masked_to under its mask.
    each_live([&](ValueId id) {
        if (!why.empty())
            return;
        const IrInst& u = I(id);
        if (u.op != Op::MaskAny || !(u.flags & IF_HalfLocal) || local[id])
            return;
        if (apart(u.block)) {
            why = fail(HalfFailKind::ArmUsesPresence, id, "IF_HalfLocal MaskAny in non-group-uniform flow");
            return;
        }
        const BlockId b = u.block;
        const ValueId term = ir.blocks[b].term;
        bool ok = false;
        if (term && I(term).op == Op::CondBranch && ir.blocks[b].succs.size() == 2) {
            bool feeds_term_only = false;
            if (users_[id].size() == 1) {
                const ValueId u0 = users_[id][0];
                if (u0 == term)
                    feeds_term_only = true;
                else if (I(u0).op == Op::LAnd && I(u0).block == b && users_[u0].size() == 1 && users_[u0][0] == term)
                    feeds_term_only = true;
            }
            const uint32_t J = b < L.ipdom.size() ? L.ipdom[b] : ~0u;
            const BlockId tk = cbranch_taken(I(term).imm), fl = cbranch_fall(I(term).imm);
            if (feeds_term_only && J < L.nb() && fl == J && tk != J) {
                const std::vector<BlockId> arm = L.region(tk, J);
                if (!arm.empty() && std::find(arm.begin(), arm.end(), b) == arm.end() && !arm_has_sync(arm)) {
                    std::vector<uint8_t> in_arm(L.nb(), 0);
                    for (BlockId x : arm)
                        if (x < L.nb())
                            in_arm[x] = 1;
                    bool arm_ok = true;
                    L.masked_memo.clear();
                    L.region_only = &in_arm;
                    L.region_from = b;
                    for (BlockId x : arm) {
                        for (BlockId p : ir.blocks[x].preds)
                            if (p >= L.nb() || (!in_arm[p] && !(x == tk && p == b)))
                                arm_ok = false;
                        if (ir.blocks[x].succs.empty())
                            arm_ok = false;
                        for (BlockId s : ir.blocks[x].succs)
                            if (s >= L.nb() || (!in_arm[s] && s != J))
                                arm_ok = false;
                        for (ValueId vid : ir.blocks[x].body) {
                            if (!arm_ok)
                                break;
                            if (!L.live[vid] || (I(vid).flags & IF_Dead))
                                continue;
                            const IrInst& vi = I(vid);
                            if ((vi.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup)) || vi.op == Op::Barrier ||
                                vi.op == Op::SendMsg || vi.op == Op::WorkgroupAny || vi.op == Op::ReadLane ||
                                vi.op == Op::WriteLane || vi.op == Op::ReadFirstLane || vi.op == Op::MaskFromLane ||
                                lane::is_cross_lane(vi.op) || vi.op == Op::MovRelWrite || vi.op == Op::SetRegMode) {
                                arm_ok = false;
                                break;
                            }
                            if (lane::has_effect(vi)) {
                                const ValueId ex = lane::effect_exec(vi);
                                if (!L.block_masked_by_lifted(x, u.args[0], in_arm) &&
                                    (!ex || !L.masked_exec(ex, u.args[0]))) {
                                    arm_ok = false;
                                    break;
                                }
                            }
                        }
                        if (!arm_ok)
                            break;
                    }
                    L.region_only = nullptr;
                    if (arm_ok && join_phis_masked(b, J, arm, u.args[0]))
                        ok = true;
                }
            }
        }
        if (ok)
            local[id] = 1;
        else
            why = fail(HalfFailKind::ArmUsesPresence, id, "IF_HalfLocal MaskAny failed independent half-form check");
    });
    if (!why.empty())
        return why;
    for (const LaneForm::ShownBranch& sb : shown_branches)
        if (!local[sb.vote] && arm_uses_presence(sb.arm))
            return fail(HalfFailKind::ArmUsesPresence, sb.vote,
                        "an empty half may enter a branch whose body relies on presence");
    for (ValueId id : ballots)
        if (!local[id] && apart(I(id).block)) {
            at = id;
            return "a ballot whose other half is read, in flow the group does not take together";
        }
    // For R-6 MaskPopCount branches: verify every popcount mask is symmetric across halves (built only from half-local
    // MaskFromLane, MaskEntry, and 0/~0 MaskConst).
    if (!r6_popcnt_masks.empty()) {
        std::vector<uint8_t> sym_vis(ir.insts.size(), 0);
        std::function<void(ValueId)> promote_leaf = [&](ValueId v) {
            if (!v || sym_vis[v])
                return;
            sym_vis[v] = 1;
            const IrInst& x = I(v);
            if (x.op == Op::MaskFromLane) {
                if (!local[v] && ob[v])
                    local[v] = 1;
                return;
            }
            if (x.op == Op::Copy || x.op == Op::MaskNot)
                promote_leaf(x.args[0]);
            else if (x.op == Op::MaskAnd || x.op == Op::MaskOr || x.op == Op::MaskXor || x.op == Op::MaskAndN2) {
                promote_leaf(x.args[0]);
                promote_leaf(x.args[1]);
            } else if (x.op == Op::MaskSelect) {
                promote_leaf(x.args[1]);
                promote_leaf(x.args[2]);
            } else if (x.op == Op::Phi) {
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2)
                    promote_leaf(x.extra[k]);
            }
        };
        for (ValueId pm : r6_popcnt_masks)
            promote_leaf(pm);
        std::unordered_map<ValueId, uint8_t> sym_memo;
        std::function<bool(ValueId)> symmetric_half = [&](ValueId v) -> bool {
            if (!v)
                return false;
            const IrInst& x = I(v);
            if (x.op == Op::MaskEntry)
                return true;
            if (x.op == Op::MaskConst) {
                bool all = false;
                return ir.is_const_mask(v, all); // only 0 or ~0
            }
            if (x.op == Op::MaskFromLane)
                return local[v] != 0;
            uint8_t& st = sym_memo[v];
            if (st == W_BUSY)
                return true;
            if (st)
                return st == W_YES;
            st = W_BUSY;
            bool r = false;
            if (x.op == Op::Copy || x.op == Op::MaskNot)
                r = symmetric_half(x.args[0]);
            else if (x.op == Op::MaskAnd || x.op == Op::MaskOr || x.op == Op::MaskXor || x.op == Op::MaskAndN2)
                r = symmetric_half(x.args[0]) && symmetric_half(x.args[1]);
            else if (x.op == Op::MaskSelect)
                r = is_half_uniform(x.args[0]) && symmetric_half(x.args[1]) && symmetric_half(x.args[2]);
            else if (x.op == Op::Phi && !x.extra.empty()) {
                r = true;
                for (size_t k = 0; r && k + 1 < x.extra.size(); k += 2)
                    r = symmetric_half(x.extra[k]);
            }
            sym_memo[v] = r ? W_YES : W_NO;
            return r;
        };
        for (ValueId pm : r6_popcnt_masks)
            if (!symmetric_half(pm)) {
                at = pm;
                return "a popcount branch over an asymmetric mask, in flow the group does not take together";
            }
    }
    // In half_mode, verify no cross-half exchange observes a value that actually depends on a half-local (local[v]==1)
    // MaskAny/ReadFirstLane or a live-out Phi of a half-local skip guard (non-local GU MaskAny emits a full 64-lane
    // wave-wide vote and is identical across halves).
    if (L.half_mode) {
        std::vector<uint8_t> sg_join_hl(L.nb(), 0);
        for (const LaneForm::SkipGuard& sg : L.skip_guards)
            if (sg.vote && local[sg.vote] && sg.join < L.nb())
                sg_join_hl[sg.join] = 1;
        std::unordered_map<ValueId, uint8_t> hd_memo;
        std::function<bool(ValueId)> is_half_div = [&](ValueId v) -> bool {
            if (!v || v >= cls.size() || cls[v] != C_H)
                return false;
            const IrInst& x = I(v);
            if (x.op == Op::MaskAny || x.op == Op::ReadFirstLane)
                return local[v] != 0;
            if (x.op == Op::Phi && x.block < L.nb() && sg_join_hl[x.block])
                return true;
            uint8_t& st = hd_memo[v];
            if (st)
                return st == W_YES;
            st = W_BUSY;
            bool r = false;
            operands(x, [&](ValueId a, size_t) {
                if (!r && is_half_div(a))
                    r = true;
            });
            hd_memo[v] = r ? W_YES : W_NO;
            return r;
        };
        std::string ch_why;
        each_live([&](ValueId id) {
            if (!ch_why.empty())
                return;
            const IrInst& u = I(id);
            const bool is_cross = (u.op == Op::ReadLane && !r6_readlane[id]) || u.op == Op::WriteLane ||
                                  (u.op == Op::ReadFirstLane && !local[id]) ||
                                  (u.op == Op::MaskFromLane && !local[id]) ||
                                  (is_mask_query(u.op) && !zero_xchg_ok(id) && !r6_popcnt[id]);
            if (!is_cross)
                return;
            operands(u, [&](ValueId a, size_t) {
                if (ch_why.empty() && is_half_div(a)) {
                    at = id;
                    ch_why = "a cross-half exchange reads a half-uniform value that may differ between halves";
                }
            });
        });
        if (!ch_why.empty())
            return fail(HalfFailKind::HalfDivCrossRead, at, ch_why);
    }
    // What the one-lane proof showed by presence (a first-lane read, a present-uniform branch, a loop's) holds of a
    // half only if the half decided the branch that set the presence for itself: that vote half-local (above, where it
    // is shown, its vote read by that branch alone and its arm free of syncs). Only applies when `by` itself sits in
    // apart() flow (executed per-half); outside apart(), both halves execute `by` together wave-wide. Else refused
    // (HF-2).
    for (const auto& [vr, reader] : wave_wide_vote_reads)
        if (vr < local.size() && local[vr])
            return fail(HalfFailKind::Other, reader,
                        "a vote (any lane of a mask that differs between lanes) read as a value, in flow the group "
                        "does not take together");
    for (const auto& [v, by] : presence_relied)
        if (v && !local[v] && apart(I(by).block))
            return fail(HalfFailKind::PresenceRelied, by,
                        std::string(I(by).op == Op::ReadFirstLane ? "a first-lane read" : "a branch") +
                            " shown by the presence of a branch the halves do not decide apart");
    for (const auto& [v, by] : r6_presence_req)
        if ((!v || !local[v]) && apart(I(by).block))
            return fail(HalfFailKind::R6EmptyHalf, by, "a per-half wave-vote branch reachable by an empty half");
    for (ValueId v = 1; v < local.size(); v++)
        if (local[v])
            half_local.push_back(v);
    if (zero_xchg) {
        zero_xchg->clear();
        each_live([&](ValueId id) {
            const IrInst& u = I(id);
            if ((u.op == Op::ReadLane && r6_readlane[id]) ||
                (is_mask_query(u.op) && (zero_xchg_ok(id) || r6_popcnt[id])))
                zero_xchg->push_back(id);
        });
    }
    if (subgroup_early_outs)
        *subgroup_early_outs = uint32_t(r6_used_branches.size() + (r6_used_ops.size() + 1) / 2);
    return {};
}

} // namespace

std::vector<uint8_t> compute_own_bits(LaneForm& L, const std::vector<uint8_t>& local,
                                      const std::vector<uint8_t>* r6_popcnt) {
    const IrModule& ir = L.ir;
    std::vector<uint8_t> ok(ir.insts.size(), 1);
    std::vector<ValueId> wl;
    auto taint = [&](ValueId v) {
        if (v && v < ok.size() && ok[v] && ir.insts[v].ty == Ty::Mask) {
            ok[v] = 0;
            wl.push_back(v);
        }
    };
    for (const auto& sr : ir.shell_returns) {
        taint(sr.exec);
        taint(sr.scc);
        for (const auto& [r, rv] : sr.regs)
            taint(rv);
    }
    L.each_live([&](ValueId u) {
        const IrInst& x = ir.insts[u];
        switch (x.op) {
        case Op::MaskLaneBit:
        case Op::SendMsg: // its exec operand: the message ignores exec
            break;
        case Op::Dpp16:
        case Op::Dpp8:
        case Op::DsSwizzle:
            taint(x.args[0]); // exec operand (args[1]) reads only own half (exec_half_u32)
            break;
        case Op::DsBpermute:
            taint(x.args[0]);
            taint(x.args[1]); // exec operand (args[2]) reads only own half
            break;
        case Op::PermLaneX16:
            for (int k = 0; k < 4; k++)
                taint(x.args[k]); // exec in extra[0] reads only own half
            break;
        case Op::MaskAny:
            if (!local[u])
                taint(x.args[0]);
            break;
        case Op::MaskPopCount:
            if (!r6_popcnt || !(*r6_popcnt)[u])
                taint(x.args[0]);
            break;
        case Op::ReadFirstLane:
            taint(x.args[0]);
            if (!local[u])
                taint(x.args[1]);
            break;
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::Phi:
            break; // pass-through: propagated backwards below if `u` is tainted
        case Op::MaskSelect:
            taint(x.args[0]); // condition cannot be a mask; args[1..2] pass through
            break;
        default:
            operands(x, [&](ValueId a, size_t) { taint(a); });
            break;
        }
    });
    while (!wl.empty()) {
        const ValueId cur = wl.back();
        wl.pop_back();
        const IrInst& x = ir.insts[cur];
        switch (x.op) {
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            taint(x.args[0]);
            taint(x.args[1]);
            break;
        case Op::MaskNot:
            taint(x.args[0]);
            break;
        case Op::MaskSelect:
            taint(x.args[1]);
            taint(x.args[2]);
            break;
        case Op::Phi:
            for (size_t k = 0; k + 1 < x.extra.size(); k += 2)
                taint(x.extra[k]);
            break;
        default:
            break;
        }
    }
    return ok;
}

std::string half_form(LaneForm& L, std::vector<ValueId>& half_local, ValueId& at, uint32_t* subgroup_early_outs,
                      std::vector<ValueId>* zero_xchg) {
    HalfCheckCtx ctx(L);
    return run_half_form(L, ctx, half_local, at, subgroup_early_outs, nullptr, zero_xchg);
}

std::vector<HalfSeed> half_form_unshown(LaneForm& L, const std::vector<ValueId>& dropped_barriers) {
    const IrModule& ir = L.ir;
    const auto& cls = L.cls;
    auto I = [&](ValueId v) -> const IrInst& { return L.I(v); };
    auto each_live = [&](auto&& f) { L.each_live(f); };
    HalfCheckCtx ctx(L);
    std::unordered_set<ValueId> drop_set(dropped_barriers.begin(), dropped_barriers.end());
    const bool mesh_drops_barriers = ir.stage == Stage::mesh && !L.lds && !L.stores;

    std::vector<HalfSeed> out;
    std::unordered_set<uint64_t> seen;
    auto push = [&](ValueId at_v, BlockId in_b, bool is_bar, const std::string& w) {
        const uint64_t key = (uint64_t(at_v) << 32) | in_b;
        if (seen.insert(key).second)
            out.push_back({at_v, in_b, is_bar, w});
    };

    // 1. All non-GU barriers and shared-memory syncs (excluding dropped mesh barriers), plus single-wave SendMsg.
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (!ctx.apart(u.block))
            return;
        if (u.op == Op::Barrier) {
            if (!drop_set.count(id) && !mesh_drops_barriers)
                push(id, u.block, true, "barrier in non-GU flow");
            return;
        }
        if (is_single_wave_compute(ir) && u.op == Op::SendMsg) {
            push(id, u.block, true, "message in non-GU flow");
            return;
        }
        if (u.flags & (IF_LdsSyncSubgroup | IF_LdsSyncWorkgroup))
            push(id, u.block, true, "shared-memory sync in non-GU flow");
    });

    // If wave == 32 (or sg >= 64), only barriers/syncs need regions (no cross-half exchanges exist).
    if (ir.wave < 64)
        return out;

    // 2. All LaneForm failures in apart() (excluding intra-half / zero-xchg mask queries).
    for (const LaneForm::Failure& f : L.failures) {
        if (!ctx.apart(f.in))
            continue;
        if (is_cross_lane(I(f.at).op) && f.why.rfind("a cross-lane operation", 0) == 0 && ctx.zero_xchg_ok(f.at))
            continue;
        if (f.at < ir.insts.size() && (I(f.at).flags & IF_ExecBranchLifted) &&
            f.why == "a branch on a value that differs between lanes")
            continue;
        if (f.why == "a vote (any lane of a mask that differs between lanes) read as a value" &&
            f.at < ir.insts.size() && f.in == I(f.at).block) {
            bool any_v = false, all_non_apart = true;
            operands(I(f.at), [&](ValueId a, size_t) {
                if (!a || a >= ir.insts.size())
                    return;
                ValueId vr = 0;
                if (I(a).op == Op::MaskAny)
                    vr = a;
                else if (I(a).op == Op::LNot && I(a).args[0] && I(I(a).args[0]).op == Op::MaskAny)
                    vr = I(a).args[0];
                if (!vr)
                    return;
                any_v = true;
                if (ctx.apart(I(vr).block))
                    all_non_apart = false;
            });
            if (any_v && all_non_apart)
                continue;
        }
        push(f.at, f.in, false, f.why);
    }

    // 3. All unshown cross-half operations in apart() and non-own-bits ballots in apart().
    std::vector<uint8_t> local(ir.insts.size(), 0);
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (!ctx.apart(u.block))
            return;
        if (u.op == Op::MaskAny || u.op == Op::ReadFirstLane)
            local[id] = 1;
        else if (u.op == Op::ReadLane || u.op == Op::WorkgroupAny || u.op == Op::WriteLane ||
                 (is_mask_query_op(u.op) && !ctx.zero_xchg_ok(id)))
            push(id, u.block, false, std::string("cross-half op (") + op_name(u.op) + ")");
    });

    const std::vector<uint8_t> ob = compute_own_bits(L, local, nullptr);
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (ctx.apart(u.block) && u.op == Op::MaskFromLane && !ob[id])
            push(id, u.block, false, "ballot whose other half is read");
    });

    // 4. Catch any remaining half_form refusal via typed HalfFailKind so half_form_unshown never returns empty
    // while half_form still refuses.
    {
        std::vector<ValueId> check_hl;
        ValueId check_at = 0;
        uint32_t check_eo = 0;
        HalfFailKind kind = HalfFailKind::None;
        const std::string check_why = run_half_form(L, ctx, check_hl, check_at, &check_eo, &kind);
        if (!check_why.empty()) {
            std::vector<uint8_t> hl_set(ir.insts.size(), 0);
            for (ValueId v : check_hl)
                if (v < hl_set.size())
                    hl_set[v] = 1;
            const size_t before = out.size();
            switch (kind) {
            case HalfFailKind::PresenceRelied:
                for (const auto& [v, by] : L.presence_relied)
                    if (v && (v >= hl_set.size() || !hl_set[v]))
                        push(by, I(by).block, false, check_why);
                break;
            case HalfFailKind::ArmUsesPresence:
                for (const LaneForm::ShownBranch& sb : L.shown_branches) {
                    if (sb.vote != check_at)
                        continue;
                    for (BlockId x : sb.arm) {
                        if (L.shown_uniform.count(x) && ir.blocks[x].term)
                            push(ir.blocks[x].term, x, false, check_why);
                        for (ValueId id : ir.blocks[x].body)
                            if (L.live[id] && !(I(id).flags & IF_Dead) && L.presence_reads.count(id))
                                push(id, x, false, check_why);
                    }
                }
                break;
            case HalfFailKind::R6EmptyHalf:
                for (BlockId b : ir.rpo) {
                    if (ir.blocks[b].dead || !ctx.apart(b) || !ir.blocks[b].term)
                        continue;
                    const ValueId pb = b < L.presence_by.size() ? L.presence_by[b] : 0;
                    if (pb && (pb >= hl_set.size() || !hl_set[pb]) && I(ir.blocks[b].term).op == Op::CondBranch)
                        push(ir.blocks[b].term, b, false, check_why);
                }
                break;
            case HalfFailKind::HalfDivCrossRead:
                if (check_at && check_at < ir.insts.size()) {
                    std::vector<ValueId> stk;
                    std::unordered_set<ValueId> vis;
                    operands(I(check_at), [&](ValueId a, size_t) {
                        if (a && a < cls.size() && cls[a] == C_H && vis.insert(a).second)
                            stk.push_back(a);
                    });
                    while (!stk.empty()) {
                        const ValueId cur = stk.back();
                        stk.pop_back();
                        const IrInst& ci = I(cur);
                        if ((ci.op == Op::MaskAny || ci.op == Op::ReadFirstLane) && ctx.apart(ci.block)) {
                            push(cur, ci.block, false, check_why);
                            continue;
                        }
                        operands(ci, [&](ValueId a, size_t) {
                            if (a && a < cls.size() && cls[a] == C_H && vis.insert(a).second)
                                stk.push_back(a);
                        });
                    }
                }
                break;
            default:
                break;
            }
            if (out.size() == before && check_at && check_at < ir.insts.size())
                push(check_at, I(check_at).block, false, check_why);
        }
    }

    return out;
}

bool is_single_half_compute_safe(const IrModule& ir) {
    if (ir.stage != Stage::compute || ir.compute_shell || ir.builder || ir.wave != 64 || !ir.outlined.empty() ||
        !ir.regions.empty() || !ir.shell_returns.empty())
        return false;
    const uint64_t thr = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
    if (thr == 0 || thr > 32)
        return false;

    const size_t ni = ir.insts.size();
    std::vector<ValueId> live_ids;
    live_ids.reserve(ni);
    std::vector<uint8_t> is_live(ni, 0);
    auto mark_live = [&](ValueId id) {
        if (!id || id >= ni || (ir.insts[id].flags & IF_Dead) || is_live[id])
            return;
        is_live[id] = 1;
        live_ids.push_back(id);
    };
    for (ValueId id : ir.entry_values)
        mark_live(id);
    for (BlockId b : ir.rpo) {
        if (b >= ir.blocks.size() || ir.blocks[b].dead)
            continue;
        const IrBlock& B = ir.blocks[b];
        for (ValueId pid : B.phis)
            mark_live(pid);
        for (ValueId id : B.body)
            mark_live(id);
        if (B.term)
            mark_live(B.term);
    }

    // Pass 1: Forward greatest fixed point `hz[v]` (bits 32..63 == 0 on console for Ty::Mask; false on console lanes
    // 32..63 for Ty::B1).
    std::vector<uint8_t> hz(ni, 0);
    for (ValueId id : live_ids) {
        const Ty ty = ir.insts[id].ty;
        if (ty == Ty::Mask || ty == Ty::B1)
            hz[id] = 1;
    }
    auto hz_at = [&](ValueId v) -> bool { return v < ni && hz[v] != 0; };
    for (bool changed = true; changed;) {
        changed = false;
        for (ValueId id : live_ids) {
            if (!hz[id])
                continue;
            const IrInst& u = ir.insts[id];
            bool keep = false;
            uint32_t k0 = 0, k1 = 0;
            switch (u.op) {
            case Op::MaskEntry:
                keep = true; // thr <= 32 => launch exec has bits 32..63 clear on console
                break;
            case Op::MaskConst:
                keep = u.imm == 0; // non-zero MaskConst emits ~0ull (bits 32..63 all 1)
                break;
            case Op::ConstBool:
                keep = u.imm == 0;
                break;
            case Op::MaskFromBits:
                keep = !u.args[1] || (ir.is_const32(u.args[1], k1) && k1 == 0);
                break;
            case Op::MaskBfm:
                keep = ir.is_const32(u.args[0], k0) && ir.is_const32(u.args[1], k1) &&
                       ((k0 & 63u) == 0u || (k0 & 63u) + (k1 & 63u) <= 32u);
                break;
            case Op::MaskLaneBit:
            case Op::MaskFromLane:
            case Op::MaskWqm:
            case Op::Copy:
                keep = hz_at(u.args[0]);
                break;
            case Op::MaskAnd:
            case Op::LAnd:
                keep = hz_at(u.args[0]) || hz_at(u.args[1]);
                break;
            case Op::MaskAndN2:
                keep = hz_at(u.args[0]);
                break;
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::LOr:
            case Op::LXor:
                keep = hz_at(u.args[0]) && hz_at(u.args[1]);
                break;
            case Op::MaskSelect:
            case Op::Select:
            case Op::LaneSelect:
                keep = hz_at(u.args[1]) && hz_at(u.args[2]);
                break;
            case Op::Phi:
                keep = !u.extra.empty();
                for (size_t k = 0; keep && k < u.extra.size(); k += 2)
                    keep = hz_at(u.extra[k]);
                break;
            default:
                keep = false;
                break;
            }
            if (!keep) {
                hz[id] = 0;
                changed = true;
            }
        }
    }

    // Pass 2: Backward greatest fixed point `ig_hi[v]` (no transitive consumer of Ty::Mask `v` observes bits 32..63).
    std::vector<uint8_t> ig_hi(ni, 0);
    for (ValueId id : live_ids)
        if (ir.insts[id].ty == Ty::Mask)
            ig_hi[id] = 1;
    for (bool changed = true; changed;) {
        changed = false;
        for (ValueId id : live_ids) {
            const IrInst& u = ir.insts[id];
            operands(u, [&](ValueId a, size_t pos) {
                if (!a || a >= ni || !ig_hi[a])
                    return;
                bool ok = false;
                switch (u.op) {
                case Op::MaskLaneBit:
                case Op::MaskLo:
                    ok = true;
                    break;
                case Op::Dpp16:
                case Op::Dpp8:
                case Op::DsSwizzle:
                    ok = (pos == 1);
                    break;
                case Op::DsBpermute:
                    ok = (pos == 2);
                    break;
                case Op::PermLaneX16:
                    ok = (pos == 4);
                    break;
                case Op::MaskAnd:
                    ok = (pos == 0 && hz_at(u.args[1])) || (pos == 1 && hz_at(u.args[0])) || ig_hi[id] != 0;
                    break;
                case Op::MaskAndN2:
                    ok = (pos == 1 && hz_at(u.args[0])) || ig_hi[id] != 0;
                    break;
                case Op::MaskOr:
                case Op::MaskXor:
                case Op::MaskNot:
                case Op::MaskWqm:
                case Op::Copy:
                case Op::Phi:
                    ok = ig_hi[id] != 0;
                    break;
                case Op::MaskSelect:
                    ok = (pos == 1 || pos == 2) && ig_hi[id] != 0;
                    break;
                default:
                    ok = false;
                    break;
                }
                if (!ok) {
                    ig_hi[a] = 0;
                    changed = true;
                }
            });
        }
    }

    // Pass 3: Verify every live instruction is bit-exact on lanes 0..31 alone.
    for (ValueId id : live_ids) {
        const IrInst& u = ir.insts[id];
        switch (u.op) {
        case Op::WriteLane:
        case Op::SendMsg:
        case Op::Call:
            return false;
        case Op::ReadLane: {
            uint32_t k = 0;
            if (!ir.is_const32(u.args[1], k) || (k & 63u) >= 32u)
                return false;
            break;
        }
        case Op::ReadFirstLane:
            if (!hz_at(u.args[1]))
                return false;
            break;
        case Op::MaskFromLane:
            if (!hz[id] && !ig_hi[id])
                return false;
            break;
        case Op::WorkgroupAny: {
            const ValueId b = u.args[0];
            const bool mask_any_hz = b && b < ni && ir.insts[b].op == Op::MaskAny && hz_at(ir.insts[b].args[0]);
            if (!hz_at(b) && !mask_any_hz)
                return false;
            break;
        }
        default:
            break;
        }
        if (lane::has_effect(u)) {
            const ValueId ex = lane::effect_exec(u);
            if (!hz_at(ex))
                return false;
        }
    }
    return true;
}

} // namespace xlat::ir
