// Unit 2 — Lockstep fact-recording pass (pass.h invariant 5):
//   Records Case-1 branch proofs (`IF_PerLane`, `IF_HalfLocal` on `MaskAny`), non-GU barrier/exchange facts
//   (`lockstep_has_non_gu_barrier`, `lockstep_non_gu_xchg_blocks`, `lockstep_region_reason`), and candidate
//   `LockstepRegion`s. NEVER sets `IrModule::wave_mode` and NEVER refuses; stage rules (`choose_wave_mode_<stage>`)
//   own the final WaveMode decision and refusals.
//
// Soundness conditions (checked directly by code below):
//   1. E-1 Case 1 (`s_cbranch_execz/execnz/vccz/vccnz` -> `IF_PerLane` / `IF_HalfLocal` on `MaskAny`):
//      A `MaskAny(M)` consumed solely by a single-entry diamond `CondBranch` at `b` is proven safe when ALL of
//      (a)-(f) hold:
//        (a) `cnd` is `MaskAny(M)` with single live use by `CondBranch(BH_ExecZ/NZ/VccZ/NZ)` (or via single-use LNot).
//        (b) Case 1 (standard active arm): `nz_entry` runs when `MaskAny(M) != 0`, has `preds.size() == 1`, and is
//            dominated by `b`; `guard_mask = M`.
//        (c) Every CFG exit from `arm_set = {x : active_entry dom x}` targets `skip_target` (or `Return` iff
//            `!m.compute_shell && m.shell_returns.empty()` and `skip_target` is an empty `Return` block; K-2).
//        (d) EVERY side-effecting op inside `arm_set` is strictly predicated on `op_exec => guard_mask` (rejects
//            `Barrier`, `MovRelWrite`, `SetRegMode`, `SendMsg` [K-7], `IF_LdsSyncWorkgroup`, `IF_LdsSyncSubgroup`,
//            and any store/atomic/export whose `exec_b1` does not structurally imply `guard_mask`).
//        (e) EVERY Phi outside `arm_set` receiving `v_arm` from `p in arm_set` agrees bit-for-bit with `v_skip`
//            (from `b -> skip_target`) on every lane where `!guard_mask` (verified structurally via `agrees_off_mask`,
//            and `v_arm == v_skip` for `Ty::Mask`).
//        (f) Fixed-point:
//            - `IF_PerLane` (K-10, valid in `Independent` where `MaskFromLane` is per-lane): `arm_set` contains NO
//              wave op, `Barrier`, `IF_LdsSync*`, `SendMsg`, unverified LDS, or disqualified `MaskAny`.
//            - `IF_HalfLocal` (K-3, valid as intra-32-lane `OpGroupNonUniformAny` in convergent/lockstep): `arm_set`
//              contains NO cross-half op, `Barrier`, `IF_LdsSync*`, `SendMsg`, unverified LDS, disqualified `MaskAny`,
//              or (at `wave == 64 && sg < 64`) live `MaskFromLane`.
//      Accepted `IF_HalfLocal` arms have `group_uniform` cleared on every block in `arm_blks` (K-3).
//   2. One-wave compute groups (`compute_shell`, `Stage::compute` with `threads <= wave`, or per-wave host workgroups
//      `wave_groups > 1`, C3): no `LockstepRegion`s
//      are recorded (the workgroup is one console wave).
//   3. Multi-wave `wave == 64 && sg < 64`: non-GU cross-half ops, `MaskFromLane`, `Op::Barrier` (including
//      `Barrier_Subgroup` at `w64 && sg < 64`, K-9), and `IF_LdsSyncWorkgroup` are recorded in
//      `lockstep_non_gu_xchg_blocks` and enveloped in `m.regions` for the stage rule / writer to inspect.
#include "half_form.h"
#include "ir_pred.h"
#include "pass.h"
#include "wave_mode.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

namespace {

bool is_side_effect_op(Op op) {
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
    case Op::MovRelWrite:
    case Op::Export:
    case Op::Barrier:
    case Op::SendMsg:
    case Op::SetRegMode:
        return true;
    default:
        return false;
    }
}

ValueId side_effect_exec_b1(const IrInst& ins) {
    switch (ins.op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
        return ins.extra.size() >= 4 ? ins.extra[3] : 0;
    case Op::GlobalStore:
    case Op::GlobalAtomic:
        return !ins.extra.empty() ? ins.extra[0] : 0;
    case Op::LdsWrite:
    case Op::LdsAtomic:
        return ins.args[3];
    case Op::ImgStore:
    case Op::ImgAtomic:
        return ins.args[0];
    case Op::Export:
        return !ins.extra.empty() ? ins.extra[0] : 0;
    default:
        return 0;
    }
}

using pred::peel_b1_not;
using pred::peel_mask_not;

bool b1_implies_mask(const IrModule& m, ValueId b, ValueId M, pred::ImpState& st) {
    st.reset_budget();
    return pred::b1_imp_mask_impl(m, b, M, 0, st);
}

bool mask_subset(const IrModule& m, ValueId sub, ValueId sup, pred::ImpState& st) {
    st.reset_budget();
    return pred::mask_sub_mask_impl(m, sub, sup, 0, st);
}

// Strip Copy, Bitcast, or LaneSelect/Select predicated on `eb => M` (on lanes where !M, value equals args[2]).
ValueId strip_off_mask(const IrModule& m, ValueId v, ValueId M, pred::ImpState& st) {
    uint32_t guard = 0;
    while (v && ++guard < 32) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Copy || ins.op == Op::Bitcast)
            v = ins.args[0];
        else if ((ins.op == Op::LaneSelect || ins.op == Op::Select) && b1_implies_mask(m, ins.args[0], M, st))
            v = ins.args[2];
        else
            break;
    }
    return v;
}

bool agrees_off_mask(const IrModule& m, ValueId v, ValueId v_skip, ValueId M, const std::vector<uint32_t>& arm_stamp,
                     uint32_t stamp, std::vector<ValueId>& vis, pred::ImpState& st, int depth = 0) {
    if (depth > 32 || vis.size() > 256)
        return false;
    const ValueId rv = strip_off_mask(m, v, M, st);
    const ValueId rs = strip_off_mask(m, v_skip, M, st);
    if (rv == rs)
        return true;
    if (rv && rs && m.insts[rv].op == Op::Const32 && m.insts[rs].op == Op::Const32 &&
        m.insts[rv].imm == m.insts[rs].imm)
        return true;
    // Two B1 values that both imply M are both `false` on every lane where !M, so they agree off M!
    if (rv && rs && m.insts[rv].ty == Ty::B1 && m.insts[rs].ty == Ty::B1 && b1_implies_mask(m, rv, M, st) &&
        b1_implies_mask(m, rs, M, st))
        return true;
    // Recurse into internal Phis defined inside arm_set: if every incoming edge agrees with v_skip off M, so does Phi!
    if (rv && m.insts[rv].op == Op::Phi && arm_stamp[m.insts[rv].block] == stamp) {
        if (std::find(vis.begin(), vis.end(), rv) != vis.end())
            return true; // back-edge within arm_set (inductive step)
        vis.push_back(rv);
        const IrInst& pi = m.insts[rv];
        for (size_t k = 0; k < pi.extra.size(); k += 2) {
            if (!agrees_off_mask(m, pi.extra[k], rs, M, arm_stamp, stamp, vis, st, depth + 1))
                return false;
        }
        return true;
    }
    return false;
}

// Ops that require cross-half v_xchg Workgroup barrier synchronization on wave64 at sg=32.
bool needs_cross_half_xchg(const IrModule& m, ValueId id, const IrInst& ins, const std::vector<uint8_t>& used_in_body,
                           const std::vector<uint8_t>& local_branch_mask_any) {
    switch (ins.op) {
    case Op::ReadFirstLane:
        if (m.compute_shell && !(m.passes_run & Pass_Uniformity) && m.blocks.size() == 1 && m.blocks[0].phis.empty())
            return false;
        return true;
    case Op::MaskLo:
    case Op::MaskHi:
        if (m.compute_shell && (id >= used_in_body.size() || !used_in_body[id]))
            return false;
        return true;
    case Op::ReadLane:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::WorkgroupAny:
        return true;
    case Op::MaskFromLane:
        return true;
    case Op::MaskAny: {
        bool c = false;
        if (m.is_const_mask(ins.args[0], c))
            return false;
        if (id < local_branch_mask_any.size() && local_branch_mask_any[id])
            return false;
        return true;
    }
    default:
        return false;
    }
}

void collect_loop_blocks(const IrModule& m, const Cfg& g, BlockId H, std::vector<uint32_t>& mark, uint32_t stamp,
                         std::vector<BlockId>& out) {
    out.clear();
    mark[H] = stamp;
    out.push_back(H);
    std::vector<BlockId> stk;
    for (BlockId p : m.blocks[H].preds) {
        if (!m.blocks[p].dead && g.is_back(p, H) && mark[p] != stamp) {
            mark[p] = stamp;
            out.push_back(p);
            stk.push_back(p);
        }
    }
    while (!stk.empty()) {
        BlockId u = stk.back();
        stk.pop_back();
        for (BlockId p : m.blocks[u].preds) {
            if (!m.blocks[p].dead && mark[p] != stamp) {
                mark[p] = stamp;
                out.push_back(p);
                stk.push_back(p);
            }
        }
    }
}

bool is_pure_alu_peelable(Op op) {
    switch (op) {
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::ICmp:
    case Op::FCmp:
    case Op::Select:
    case Op::IAdd:
    case Op::ISub:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::INot:
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FMulLegacy:
    case Op::FFma:
    case Op::FMin:
    case Op::FMax:
    case Op::FClamp01:
    case Op::CvtU32F32:
    case Op::CvtI32F32:
    case Op::CvtF32U32:
    case Op::CvtF32I32:
    case Op::CvtF32F16:
    case Op::CvtUByteF32:
        return true;
    default:
        return false;
    }
}

// Opt-in Wave Q-XLAT (`pixel_per_lane_exec`): before Case-1 branch analysis on Stage::pixel, fold:
//   (A) Uniform-factored `MaskAny(M)` (with `IF_QuadOutsideZero && !IF_QuadOutsideOne`) where `M === (U ? E : 0)` for
//       a quad/wave-uniform `Ty::B1` expression `U` (including peeling `LaneSelect(g, new_v, old_v)` under `E => g`
//       inside pure ALU) and `MaskAny(E)` is proven true by a dominating non-zero `MaskAny(E')` with `E' <= E`.
//       Then `MaskAny(M) === U` identically on every lane (active, inactive, helper, or per-lane).
//   (B) Quad-uniform `MaskAny(M)` (native pixel only, `IF_QuadOutsideZero && !IF_QuadOutsideOne`) where all 4 bits of
//       `M` within every 2x2 quad are proven identical (`MaskWqm`, `MaskConst`, `MaskFromLane(u_quad)`, boolean ops,
//       quad-uniform Phis). Then `MaskAny(M) === MaskLaneBit(M)` with zero quad vote and zero divergence.
void fold_pixel_uniform_mask_any(IrModule& m, const Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const size_t orig_ni = m.insts.size();
    if (nb == 0 || orig_ni <= 1)
        return;

    const Scope min_unif = m.compute_shell ? Scope::ConsoleWave : Scope::Quad;
    auto is_unif_b1 = [&](ValueId v) -> bool {
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& ins = m.insts[v];
        return !(ins.flags & IF_Dead) && ins.ty == Ty::B1 && ins.scope >= min_unif && ins.op != Op::MaskAny;
    };
    auto is_unif_val = [&](ValueId v) -> bool {
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& ins = m.insts[v];
        return !(ins.flags & IF_Dead) && ins.ty != Ty::Mask && ins.scope >= min_unif && ins.op != Op::MaskAny;
    };

    const std::vector<uint8_t> live = compute_live_values(m);

    // 1. Collect dominating non-zero `MaskAny(E')` guards (strictly `IF_QuadOutsideZero && !IF_QuadOutsideOne`).
    std::vector<std::vector<ValueId>> dom_nz_masks(nb);
    auto add_nz = [](std::vector<ValueId>& dst, ValueId em) {
        if (em && std::find(dst.begin(), dst.end(), em) == dst.end())
            dst.push_back(em);
    };
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        if (b < g.blocks.size()) {
            const uint32_t idom = g.blocks[b].idom;
            if (idom < nb && idom != b && !m.blocks[idom].dead) {
                for (ValueId em : dom_nz_masks[idom])
                    add_nz(dom_nz_masks[b], em);
            }
        }
        if (m.blocks[b].preds.size() == 1) {
            const BlockId p = m.blocks[b].preds[0];
            if (p < nb && !m.blocks[p].dead && m.blocks[p].term) {
                const IrInst& tm = m.insts[m.blocks[p].term];
                if (tm.op == Op::CondBranch && tm.args[0]) {
                    const BlockId t_blk = cbranch_taken(tm.imm);
                    const BlockId f_blk = cbranch_fall(tm.imm);
                    if (t_blk != f_blk) {
                        ValueId cnd = tm.args[0];
                        while (cnd && m.insts[cnd].op == Op::Copy)
                            cnd = m.insts[cnd].args[0];
                        bool inv = false;
                        if (const ValueId nc = peel_b1_not(m, cnd)) {
                            cnd = nc;
                            while (cnd && m.insts[cnd].op == Op::Copy)
                                cnd = m.insts[cnd].args[0];
                            inv = true;
                        }
                        if (cnd && m.insts[cnd].op == Op::MaskAny) {
                            const IrInst& ma = m.insts[cnd];
                            if ((ma.flags & IF_QuadOutsideZero) && !(ma.flags & IF_QuadOutsideOne)) {
                                const BlockId nz_blk = inv ? f_blk : t_blk;
                                if (b == nz_blk && ma.args[0])
                                    add_nz(dom_nz_masks[b], ma.args[0]);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Greatest-fixed-point quad-uniformity for Ty::Mask (native pixel only: all 4 quad bits identical).
    std::vector<uint8_t> qu_mask(orig_ni, 0);
    if (!m.compute_shell) {
        for (size_t i = 1; i < orig_ni; i++) {
            const IrInst& d = m.insts[i];
            if ((d.flags & IF_Dead) || d.ty != Ty::Mask || d.scope < Scope::Quad)
                continue;
            switch (d.op) {
            case Op::MaskConst:
            case Op::MaskWqm:
            case Op::Copy:
            case Op::MaskNot:
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
            case Op::MaskSelect:
            case Op::MaskFromLane:
            case Op::Phi:
                qu_mask[i] = 1;
                break;
            default:
                break;
            }
        }
        auto eval_qu_mask = [&](ValueId id) -> bool {
            const IrInst& d = m.insts[id];
            switch (d.op) {
            case Op::MaskConst:
            case Op::MaskWqm:
                return d.scope >= Scope::Quad;
            case Op::Copy:
            case Op::MaskNot:
                return d.args[0] < orig_ni && qu_mask[d.args[0]] != 0;
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
                return d.args[0] < orig_ni && d.args[1] < orig_ni && qu_mask[d.args[0]] && qu_mask[d.args[1]];
            case Op::MaskSelect:
                return is_unif_b1(d.args[0]) && d.args[1] < orig_ni && d.args[2] < orig_ni && qu_mask[d.args[1]] &&
                       qu_mask[d.args[2]];
            case Op::MaskFromLane:
                return is_unif_b1(d.args[0]);
            case Op::Phi:
                if (d.scope < Scope::Quad || d.extra.empty())
                    return false;
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    if (d.extra[k] >= orig_ni || !qu_mask[d.extra[k]])
                        return false;
                return true;
            default:
                return false;
            }
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 1; i < orig_ni; i++) {
                if (qu_mask[i] && !eval_qu_mask(ValueId(i))) {
                    qu_mask[i] = 0;
                    changed = true;
                }
            }
        }
    }

    // 3. Symbolic uniform-expression arena & recursive uniform-factor decomposition.
    constexpr uint32_t kFail = ~0u;
    struct UNode {
        enum Kind : uint8_t { True, False, Leaf, Not, And, Or, CloneOp } kind = True;
        ValueId val = 0;
        uint32_t c[4] = {};
        uint8_t nc = 0;
    };
    std::vector<UNode> arena;
    auto reset_arena = [&]() {
        arena.clear();
        arena.push_back(UNode{UNode::True});  // 0 = True
        arena.push_back(UNode{UNode::False}); // 1 = False
    };
    auto mk_leaf = [&](ValueId v) -> uint32_t {
        bool cb = false;
        if (m.is_const_bool(v, cb))
            return cb ? 0u : 1u;
        arena.push_back(UNode{UNode::Leaf, v});
        return uint32_t(arena.size() - 1);
    };
    auto mk_not = [&](uint32_t a) -> uint32_t {
        if (a == 0u)
            return 1u;
        if (a == 1u)
            return 0u;
        if (arena[a].kind == UNode::Not)
            return arena[a].c[0];
        UNode n;
        n.kind = UNode::Not;
        n.c[0] = a;
        arena.push_back(n);
        return uint32_t(arena.size() - 1);
    };
    auto mk_and = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a == 1u || b == 1u)
            return 1u;
        if (a == 0u)
            return b;
        if (b == 0u || a == b)
            return a;
        UNode n;
        n.kind = UNode::And;
        n.c[0] = a;
        n.c[1] = b;
        arena.push_back(n);
        return uint32_t(arena.size() - 1);
    };
    auto mk_or = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a == 0u || b == 0u)
            return 0u;
        if (a == 1u)
            return b;
        if (b == 1u || a == b)
            return a;
        UNode n;
        n.kind = UNode::Or;
        n.c[0] = a;
        n.c[1] = b;
        arena.push_back(n);
        return uint32_t(arena.size() - 1);
    };

    pred::ImpState icache;

    auto b1_imp_b1 = [&](ValueId a, ValueId b) -> bool {
        icache.reset_budget();
        return pred::b1_imp_b1_impl(m, a, b, 0, icache);
    };
    auto m_sub = [&](ValueId a, ValueId b) -> bool {
        icache.reset_budget();
        return pred::mask_sub_mask_impl(m, a, b, 0, icache);
    };
    auto m_imp_b1 = [&](ValueId a, ValueId b) -> bool {
        icache.reset_budget();
        return pred::mask_imp_b1_impl(m, a, b, 0, icache);
    };
    auto b1_imp_m = [&](ValueId a, ValueId b) -> bool {
        icache.reset_budget();
        return pred::b1_imp_mask_impl(m, a, b, 0, icache);
    };

    // Rule 1A: peel pure ALU & active-lane LaneSelect(g, new_v, old_v) (where active_b1s => g) to a uniform UNode.
    auto peel_unif = [&](auto&& self, ValueId v, const std::vector<ValueId>& active_b1s, int depth) -> uint32_t {
        if (!v || v >= orig_ni || depth > 6 || arena.size() > 64)
            return kFail;
        while (v && v < orig_ni && m.insts[v].op == Op::Copy)
            v = m.insts[v].args[0];
        if (!v || v >= orig_ni)
            return kFail;
        if (is_unif_val(v))
            return mk_leaf(v);
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Bitcast) {
            const uint32_t sub = self(self, ins.args[0], active_b1s, depth + 1);
            if (sub == kFail)
                return kFail;
            if (arena[sub].kind == UNode::Leaf && m.insts[arena[sub].val].ty == ins.ty)
                return sub;
            // Cancel Bitcast(Bitcast(x)) when inner CloneOp is also Bitcast with matching source type.
            if (arena[sub].kind == UNode::CloneOp && m.insts[arena[sub].val].op == Op::Bitcast) {
                const uint32_t inner = arena[sub].c[0];
                if (arena[inner].kind == UNode::Leaf && m.insts[arena[inner].val].ty == ins.ty)
                    return inner;
            }
            UNode n;
            n.kind = UNode::CloneOp;
            n.val = v;
            n.c[0] = sub;
            n.nc = 1;
            arena.push_back(n);
            return uint32_t(arena.size() - 1);
        }
        if (ins.op == Op::LaneSelect) {
            for (ValueId eb : active_b1s) {
                if (b1_imp_b1(eb, ins.args[0]))
                    return self(self, ins.args[1], active_b1s, depth + 1);
            }
            return kFail;
        }
        if (is_pure_alu_peelable(ins.op) && ins.extra.empty()) {
            UNode n;
            n.kind = UNode::CloneOp;
            n.val = v;
            n.nc = 0;
            for (int k = 0; k < 4; k++) {
                if (!ins.args[k])
                    break;
                const uint32_t ck = self(self, ins.args[k], active_b1s, depth + 1);
                if (ck == kFail)
                    return kFail;
                n.c[k] = ck;
                n.nc = uint8_t(k + 1);
            }
            if (n.nc == 0)
                return kFail;
            arena.push_back(n);
            return uint32_t(arena.size() - 1);
        }
        return kFail;
    };

    struct MaskFactor {
        bool is_zero = false;
        ValueId base_mask = 0;         // if non-zero: base is this Ty::Mask
        std::vector<ValueId> base_b1s; // if base_mask == 0: base is conjunction of these Ty::B1s (empty => all-ones)
        uint32_t unif = 0;             // UNode index (0 == True)
    };
    auto is_all_ones_base = [](const MaskFactor& f) { return f.base_mask == 0 && f.base_b1s.empty(); };
    auto base_subset = [&](const MaskFactor& a, const MaskFactor& b) -> bool {
        if (is_all_ones_base(b))
            return true;
        if (is_all_ones_base(a))
            return false;
        if (a.base_mask && b.base_mask)
            return m_sub(a.base_mask, b.base_mask);
        if (a.base_mask && !b.base_b1s.empty()) {
            for (ValueId tb : b.base_b1s)
                if (!m_imp_b1(a.base_mask, tb))
                    return false;
            return true;
        }
        if (!a.base_b1s.empty() && b.base_mask) {
            for (ValueId ta : a.base_b1s)
                if (b1_imp_m(ta, b.base_mask))
                    return true;
            return false;
        }
        for (ValueId tb : b.base_b1s) {
            bool ok = false;
            for (ValueId ta : a.base_b1s)
                if (b1_imp_b1(ta, tb)) {
                    ok = true;
                    break;
                }
            if (!ok)
                return false;
        }
        return true;
    };
    auto base_eq = [&](const MaskFactor& a, const MaskFactor& b) -> bool {
        return base_subset(a, b) && base_subset(b, a);
    };

    // Forward declaration via recursive lambda wrapper for MaskAnd / MaskAndN2 mutual recursion.
    auto decompose = [&](auto&& self, ValueId M, int depth) -> MaskFactor {
        MaskFactor res;
        if (!M || M >= orig_ni || depth > 10 || arena.size() > 64) {
            res.base_mask = M;
            return res;
        }
        while (M && M < orig_ni && m.insts[M].op == Op::Copy)
            M = m.insts[M].args[0];
        bool cm = false;
        if (m.is_const_mask(M, cm)) {
            if (!cm)
                res.is_zero = true;
            return res;
        }
        const IrInst& ins = m.insts[M];
        if (ins.op == Op::MaskSelect && is_unif_b1(ins.args[0])) {
            bool c1 = false, c2 = false;
            if (m.is_const_mask(ins.args[2], c2) && !c2) {
                MaskFactor fa = self(self, ins.args[1], depth + 1);
                if (fa.is_zero)
                    return fa;
                fa.unif = mk_and(fa.unif, mk_leaf(ins.args[0]));
                return fa;
            }
            if (m.is_const_mask(ins.args[1], c1) && !c1) {
                MaskFactor fb = self(self, ins.args[2], depth + 1);
                if (fb.is_zero)
                    return fb;
                fb.unif = mk_and(fb.unif, mk_not(mk_leaf(ins.args[0])));
                return fb;
            }
        }
        if (ins.op == Op::MaskFromLane && ins.args[0]) {
            ValueId x = ins.args[0];
            while (x && x < orig_ni && m.insts[x].op == Op::Copy)
                x = m.insts[x].args[0];
            if (is_unif_b1(x)) {
                res.unif = mk_leaf(x);
                if (res.unif == 1u)
                    res.is_zero = true;
                return res;
            }
            if (x && x < orig_ni && m.insts[x].op == Op::LAnd) {
                const ValueId a = m.insts[x].args[0];
                const ValueId b = m.insts[x].args[1];
                auto finish_split = [&](ValueId lane_part, uint32_t u_node) -> MaskFactor {
                    MaskFactor f;
                    if (u_node == 1u) {
                        f.is_zero = true;
                        return f;
                    }
                    ValueId lp = lane_part;
                    while (lp && lp < orig_ni && m.insts[lp].op == Op::Copy)
                        lp = m.insts[lp].args[0];
                    if (lp && lp < orig_ni && m.insts[lp].op == Op::MaskLaneBit)
                        f.base_mask = m.insts[lp].args[0];
                    else if (lp)
                        f.base_b1s.push_back(lp);
                    f.unif = u_node;
                    return f;
                };
                if (is_unif_b1(a))
                    return finish_split(b, mk_leaf(a));
                if (is_unif_b1(b))
                    return finish_split(a, mk_leaf(b));
                if (const uint32_t pb = peel_unif(peel_unif, b, {a}, 0); pb != kFail)
                    return finish_split(a, pb);
                if (const uint32_t pa = peel_unif(peel_unif, a, {b}, 0); pa != kFail)
                    return finish_split(b, pa);
            }
            res.base_mask = M;
            return res;
        }
        auto do_andn2 = [&](ValueId a, ValueId b) -> MaskFactor {
            if (const ValueId nb = peel_mask_not(m, b)) {
                // a & ~(~nb) = a & nb
                MaskFactor fa = self(self, a, depth + 1);
                MaskFactor fb = self(self, nb, depth + 1);
                if (fa.is_zero || fb.is_zero) {
                    MaskFactor z;
                    z.is_zero = true;
                    return z;
                }
                if (base_subset(fa, fb)) {
                    fa.unif = mk_and(fa.unif, fb.unif);
                    return fa;
                }
                if (base_subset(fb, fa)) {
                    fb.unif = mk_and(fa.unif, fb.unif);
                    return fb;
                }
                MaskFactor d;
                d.base_mask = M;
                return d;
            }
            MaskFactor fa = self(self, a, depth + 1);
            MaskFactor fb = self(self, b, depth + 1);
            if (fa.is_zero)
                return fa;
            if (fb.is_zero)
                return fa;
            if (fb.unif != 0u && base_subset(fa, fb)) {
                fa.unif = mk_and(fa.unif, mk_not(fb.unif));
                if (fa.unif == 1u)
                    fa.is_zero = true;
                return fa;
            }
            MaskFactor d;
            d.base_mask = M;
            return d;
        };
        if (ins.op == Op::MaskAndN2)
            return do_andn2(ins.args[0], ins.args[1]);
        if (ins.op == Op::MaskAnd) {
            if (const ValueId nb = peel_mask_not(m, ins.args[1]))
                return do_andn2(ins.args[0], nb);
            if (const ValueId na = peel_mask_not(m, ins.args[0]))
                return do_andn2(ins.args[1], na);
            // Distribute MaskAnd(a, MaskOr(x, y)) -> MaskOr(MaskAnd(a, x), MaskAnd(a, y)) when bases match.
            auto try_dist_or = [&](ValueId a, ValueId or_v) -> std::pair<bool, MaskFactor> {
                if (!or_v || or_v >= orig_ni || m.insts[or_v].op != Op::MaskOr)
                    return {false, {}};
                const ValueId x = m.insts[or_v].args[0], y = m.insts[or_v].args[1];
                auto eval_and = [&](ValueId lhs, ValueId rhs) -> MaskFactor {
                    if (const ValueId nr = peel_mask_not(m, rhs))
                        return do_andn2(lhs, nr);
                    MaskFactor fl = self(self, lhs, depth + 2);
                    MaskFactor fr = self(self, rhs, depth + 2);
                    if (fl.is_zero || fr.is_zero) {
                        MaskFactor z;
                        z.is_zero = true;
                        return z;
                    }
                    if (base_subset(fl, fr)) {
                        fl.unif = mk_and(fl.unif, fr.unif);
                        return fl;
                    }
                    if (base_subset(fr, fl)) {
                        fr.unif = mk_and(fl.unif, fr.unif);
                        return fr;
                    }
                    MaskFactor d;
                    d.base_mask = M;
                    return d;
                };
                MaskFactor fx = eval_and(a, x);
                MaskFactor fy = eval_and(a, y);
                if (fx.is_zero)
                    return {true, fy};
                if (fy.is_zero)
                    return {true, fx};
                if (base_eq(fx, fy) && (fx.unif != 0u || fy.unif != 0u)) {
                    fx.unif = mk_or(fx.unif, fy.unif);
                    return {true, fx};
                }
                return {false, {}};
            };
            if (auto [ok, f] = try_dist_or(ins.args[0], ins.args[1]); ok)
                return f;
            if (auto [ok, f] = try_dist_or(ins.args[1], ins.args[0]); ok)
                return f;
            MaskFactor fa = self(self, ins.args[0], depth + 1);
            MaskFactor fb = self(self, ins.args[1], depth + 1);
            if (fa.is_zero || fb.is_zero) {
                res.is_zero = true;
                return res;
            }
            if (base_subset(fa, fb)) {
                fa.unif = mk_and(fa.unif, fb.unif);
                if (fa.unif == 1u)
                    fa.is_zero = true;
                return fa;
            }
            if (base_subset(fb, fa)) {
                fb.unif = mk_and(fa.unif, fb.unif);
                if (fb.unif == 1u)
                    fb.is_zero = true;
                return fb;
            }
            res.base_mask = M;
            return res;
        }
        if (ins.op == Op::MaskOr) {
            MaskFactor fa = self(self, ins.args[0], depth + 1);
            MaskFactor fb = self(self, ins.args[1], depth + 1);
            if (fa.is_zero)
                return fb;
            if (fb.is_zero)
                return fa;
            if (base_eq(fa, fb) && (fa.unif != 0u || fb.unif != 0u)) {
                fa.unif = mk_or(fa.unif, fb.unif);
                return fa;
            }
            res.base_mask = M;
            return res;
        }
        res.base_mask = M;
        return res;
    };

    auto base_dom_nz = [&](const MaskFactor& f, const std::vector<ValueId>& nz_list) -> bool {
        if (is_all_ones_base(f))
            return !m.compute_shell;
        for (ValueId ep : nz_list) {
            if (f.base_mask) {
                if (m_sub(ep, f.base_mask))
                    return true;
            } else {
                bool all_ok = true;
                for (ValueId tb : f.base_b1s) {
                    if (!m_imp_b1(ep, tb)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok)
                    return true;
            }
        }
        return false;
    };

    auto count_unode_cost = [&](auto&& self, uint32_t idx, std::vector<uint8_t>& seen) -> uint32_t {
        if (idx >= arena.size() || seen[idx])
            return 0;
        seen[idx] = 1;
        const UNode& n = arena[idx];
        if (n.kind == UNode::True || n.kind == UNode::False || n.kind == UNode::Leaf)
            return 0;
        if (n.kind == UNode::Not)
            return 1 + self(self, n.c[0], seen);
        if (n.kind == UNode::And || n.kind == UNode::Or)
            return 1 + self(self, n.c[0], seen) + self(self, n.c[1], seen);
        uint32_t s = 1;
        for (uint8_t k = 0; k < n.nc; k++)
            s += self(self, n.c[k], seen);
        return s;
    };

    // 4. Scan blocks in RPO and fold qualifying MaskAny ops, inserting materialized insts immediately before MaskAny.
    std::vector<ValueId> rep(orig_ni, 0);
    bool any_folded = false;
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        std::vector<ValueId> new_body;
        bool blk_edited = false;
        const size_t body_n = m.blocks[b].body.size();
        for (size_t bi_idx = 0; bi_idx < body_n; bi_idx++) {
            const ValueId id = m.blocks[b].body[bi_idx];
            const IrInst& ins0 = m.insts[id];
            if ((ins0.flags & IF_Dead) || !live[id] || ins0.op != Op::MaskAny || !ins0.args[0] ||
                !(ins0.flags & IF_QuadOutsideZero) || (ins0.flags & IF_QuadOutsideOne)) {
                if (blk_edited)
                    new_body.push_back(id);
                continue;
            }
            const ValueId M = ins0.args[0];
            const uint32_t orig_pc = ins0.orig_pc;
            ValueId folded_val = 0;
            std::vector<ValueId> pre_insts;

            auto make_inst = [&](IrInst ni_inst) -> ValueId {
                ni_inst.block = b;
                const ValueId nid = ValueId(m.insts.size());
                m.insts.push_back(std::move(ni_inst));
                pre_insts.push_back(nid);
                return nid;
            };

            // Case A: Uniform-factored MaskAny under dominating non-zero MaskAny guard.
            reset_arena();
            const MaskFactor f = decompose(decompose, M, 0);
            if (f.is_zero) {
                folded_val = m.cbool(false);
            } else if (f.unif != 0u && base_dom_nz(f, dom_nz_masks[b])) {
                std::vector<uint8_t> seen(arena.size(), 0);
                if (count_unode_cost(count_unode_cost, f.unif, seen) <= 12u) {
                    std::vector<ValueId> memo(arena.size(), 0);
                    auto emit_u = [&](auto&& self, uint32_t idx) -> ValueId {
                        if (memo[idx])
                            return memo[idx];
                        const UNode& n = arena[idx];
                        ValueId out = 0;
                        if (n.kind == UNode::True) {
                            out = m.cbool(true);
                        } else if (n.kind == UNode::False) {
                            out = m.cbool(false);
                        } else if (n.kind == UNode::Leaf) {
                            out = n.val;
                        } else if (n.kind == UNode::Not) {
                            const ValueId a = self(self, n.c[0]);
                            IrInst ni_inst;
                            ni_inst.op = Op::LNot;
                            ni_inst.ty = Ty::B1;
                            ni_inst.args[0] = a;
                            ni_inst.orig_pc = orig_pc;
                            ni_inst.scope = m.insts[a].scope;
                            out = make_inst(std::move(ni_inst));
                        } else if (n.kind == UNode::And || n.kind == UNode::Or) {
                            const ValueId a = self(self, n.c[0]);
                            const ValueId b2 = self(self, n.c[1]);
                            IrInst ni_inst;
                            ni_inst.op = (n.kind == UNode::And) ? Op::LAnd : Op::LOr;
                            ni_inst.ty = Ty::B1;
                            ni_inst.args[0] = a;
                            ni_inst.args[1] = b2;
                            ni_inst.orig_pc = orig_pc;
                            ni_inst.scope = uint8_t(m.insts[a].scope) < uint8_t(m.insts[b2].scope) ? m.insts[a].scope
                                                                                                   : m.insts[b2].scope;
                            out = make_inst(std::move(ni_inst));
                        } else if (n.kind == UNode::CloneOp) {
                            ValueId cvals[4] = {};
                            for (uint8_t k = 0; k < n.nc; k++)
                                cvals[k] = self(self, n.c[k]);
                            const IrInst tpl = m.insts[n.val];
                            IrInst ni_inst;
                            ni_inst.op = tpl.op;
                            ni_inst.ty = tpl.ty;
                            ni_inst.sub = tpl.sub;
                            ni_inst.imm = tpl.imm;
                            ni_inst.flags = tpl.flags & ~(IF_Dead | IF_PerLane | IF_HalfLocal);
                            ni_inst.orig_pc = orig_pc;
                            Scope sc = Scope::Global;
                            for (uint8_t k = 0; k < n.nc; k++) {
                                ni_inst.args[k] = cvals[k];
                                if (uint8_t(m.insts[cvals[k]].scope) < uint8_t(sc))
                                    sc = m.insts[cvals[k]].scope;
                            }
                            ni_inst.scope = sc;
                            out = make_inst(std::move(ni_inst));
                        }
                        memo[idx] = out;
                        return out;
                    };
                    folded_val = emit_u(emit_u, f.unif);
                }
            }

            // Case B: Native pixel quad-uniform MaskAny(M) -> MaskLaneBit(M) (zero quad vote, zero divergence).
            if (!folded_val && !m.compute_shell && M < qu_mask.size() && qu_mask[M]) {
                IrInst lb;
                lb.op = Op::MaskLaneBit;
                lb.ty = Ty::B1;
                lb.args[0] = M;
                lb.orig_pc = orig_pc;
                lb.scope = std::min(m.insts[M].scope, Scope::Quad);
                folded_val = make_inst(std::move(lb));
            }

            if (folded_val) {
                if (!blk_edited) {
                    new_body.reserve(body_n + 8);
                    new_body.insert(new_body.end(), m.blocks[b].body.begin(),
                                    m.blocks[b].body.begin() + ptrdiff_t(bi_idx));
                    blk_edited = true;
                }
                for (ValueId pid : pre_insts)
                    new_body.push_back(pid);
                new_body.push_back(id);
                if (id >= rep.size())
                    rep.resize(m.insts.size(), 0);
                rep[id] = folded_val;
                m.insts[id].flags |= IF_Dead;
                any_folded = true;
            } else if (blk_edited) {
                new_body.push_back(id);
            }
        }
        if (blk_edited)
            m.blocks[b].body.swap(new_body);
    }

    if (!any_folded)
        return;

    auto fix = [&](ValueId v) -> ValueId {
        for (uint32_t guard = 0; v && v < rep.size() && rep[v] && rep[v] != v && guard < 32; guard++)
            v = rep[v];
        return v;
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            a = fix(a);
        for (ValueId& a : ins.extra)
            a = fix(a);
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead))
                fix_inst(pid);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        if (B.term)
            fix_inst(B.term);
    }
    for (ShellReturnState& sr : m.shell_returns) {
        sr.exec = fix(sr.exec);
        sr.scc = fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            v = fix(v);
    }
    for (OutlinedFn& fn : m.outlined)
        for (ValueId& rv : fn.ret_vals)
            rv = fix(rv);
}

} // namespace

bool pass_lockstep(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st) {
    m.regions.clear();
    m.lockstep_non_gu_xchg_blocks.clear();
    m.lockstep_region_reason.clear();
    m.lockstep_has_non_gu_barrier = false;
    for (IrBlock& B : m.blocks)
        B.region_id = -1;
    // Clear stale IF_HalfLocal / IF_PerLane flags for idempotency (never touch m.wave_mode or m.pass_refusal).
    for (IrInst& ins : m.insts)
        ins.flags &= ~(IF_HalfLocal | IF_PerLane);

    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    const uint32_t nb = uint32_t(m.blocks.size());
    const bool lds_checked = (m.passes_run & Pass_Lds) != 0;
    const bool lds_indep = !m.uses_lds || (lds_checked && m.lds_wave_independent);

    // 0. Drop export/geometry ring barriers (ordering is in the stage interface, matching spv_emit_core.cpp:682).
    //    L1-1 / K-8: never delete mesh barriers here after pass_lds has counted them as ordering.
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::Barrier || ins.sub != Barrier_Workgroup)
                continue;
            if (m.stage == Stage::export_vertex || m.stage == Stage::geometry)
                ins.flags |= IF_Dead;
        }
    }

    // 0b. Fold quad-uniform and dominating-guard uniform-factored MaskAny ops on Stage::pixel before liveness,
    //     use counts, and Case-1 candidate discovery.
    if (m.stage == Stage::pixel && (m.passes_run & Pass_Uniformity) && (m.passes_run & Pass_Quad))
        fold_pixel_uniform_mask_any(m, g);

    const size_t ni = m.insts.size();

    // Liveness & body-use tables so dead pure ops and compute_shell writeback-only MaskLo/MaskHi never force wave mode.
    const std::vector<uint8_t> live = compute_live_values(m);
    std::vector<uint8_t> used_in_body(ni, 0);
    std::vector<uint32_t> use_cnt(ni, 0);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if ((m.insts[pid].flags & IF_Dead) || !live[pid])
                continue;
            for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                if (m.insts[pid].extra[k] < ni) {
                    used_in_body[m.insts[pid].extra[k]] = 1;
                    use_cnt[m.insts[pid].extra[k]]++;
                }
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k] && ins.args[k] < ni) {
                    used_in_body[ins.args[k]] = 1;
                    use_cnt[ins.args[k]]++;
                }
            for (ValueId v : ins.extra)
                if (v && v < ni) {
                    used_in_body[v] = 1;
                    use_cnt[v]++;
                }
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                if (tm.args[k] && tm.args[k] < ni) {
                    used_in_body[tm.args[k]] = 1;
                    use_cnt[tm.args[k]]++;
                }
            for (ValueId v : tm.extra)
                if (v && v < ni) {
                    used_in_body[v] = 1;
                    use_cnt[v]++;
                }
        }
    }

    // Precompute RPO index and dominator-tree children once (O(B)) so every arm/envelope query walks only its subtree.
    std::vector<uint32_t> rpo_pos(nb, ~0u);
    std::vector<std::vector<BlockId>> dom_children(nb);
    for (size_t k = 0; k < m.rpo.size(); k++) {
        const BlockId b = m.rpo[k];
        if (b >= nb || m.blocks[b].dead)
            continue;
        rpo_pos[b] = uint32_t(k);
        if (b < g.blocks.size()) {
            const uint32_t p = g.blocks[b].idom;
            if (p < nb && p != b && !m.blocks[p].dead)
                dom_children[p].push_back(b);
        }
    }

    // 1. E-1 half-local branch proof (`local_branch_mask_any` -> `IF_HalfLocal`).
    std::vector<uint8_t> local_branch_mask_any(ni, 0);
    {
        auto is_empty_return_block = [&](BlockId blk) -> bool {
            const IrBlock& B = m.blocks[blk];
            if (!B.term || m.insts[B.term].op != Op::Return || !B.phis.empty())
                return false;
            for (ValueId id : B.body)
                if (!(m.insts[id].flags & IF_Dead) && live[id])
                    return false;
            return true;
        };

        struct CandBranch {
            BlockId br_blk;
            ValueId cnd_id;
            std::vector<BlockId> arm_blks;
            bool ok = true;
            bool per_lane_only = false; // Case 2 natural loop: IF_PerLane only (not IF_HalfLocal)
        };
        std::vector<CandBranch> cands;
        std::vector<uint8_t> is_cand_mask_any(ni, 0);
        std::vector<uint32_t> arm_stamp(nb, 0);
        uint32_t cur_stamp = 0;
        std::vector<BlockId> dom_stk;
        std::vector<ValueId> vis;
        pred::ImpState imp_cache;

        // Build per-value user lists for O(defs) loop-escape checks in Case 2.
        std::vector<std::vector<ValueId>> val_users(ni);
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            auto reg_uses = [&](ValueId uid) {
                const IrInst& u = m.insts[uid];
                if (u.op == Op::Phi) {
                    for (size_t k = 0; k < u.extra.size(); k += 2)
                        if (u.extra[k] && u.extra[k] < ni)
                            val_users[u.extra[k]].push_back(uid);
                } else {
                    for (ValueId a : u.args)
                        if (a && a < ni)
                            val_users[a].push_back(uid);
                    for (ValueId a : u.extra)
                        if (a && a < ni)
                            val_users[a].push_back(uid);
                }
            };
            for (ValueId pid : B.phis)
                if (!(m.insts[pid].flags & IF_Dead) && live[pid])
                    reg_uses(pid);
            for (ValueId id : B.body)
                if (!(m.insts[id].flags & IF_Dead) && live[id])
                    reg_uses(id);
            if (B.term && !(m.insts[B.term].flags & IF_Dead))
                reg_uses(B.term);
        }

        auto strip_cb = [&](ValueId v) -> ValueId {
            for (int d = 0; d < 16 && v && v < ni; d++) {
                const Op op = m.insts[v].op;
                if (op != Op::Copy && op != Op::Bitcast)
                    return v;
                v = m.insts[v].args[0];
            }
            return v;
        };

        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead || !B.term)
                continue;
            const IrInst& tm = m.insts[B.term];
            if (tm.op != Op::CondBranch)
                continue;
            ValueId cnd = tm.args[0];
            bool inv = false;
            if (cnd && m.insts[cnd].op == Op::LNot && use_cnt[cnd] == 1) {
                cnd = m.insts[cnd].args[0];
                inv = true;
            }
            if (!cnd || m.insts[cnd].op != Op::MaskAny || use_cnt[cnd] != 1)
                continue;
            const ValueId M = m.insts[cnd].args[0];
            const BlockId t_blk = cbranch_taken(tm.imm);
            const BlockId f_blk = cbranch_fall(tm.imm);
            if (t_blk == f_blk)
                continue;

            const BlockId nz_entry = inv ? f_blk : t_blk;
            const BlockId z_entry = inv ? t_blk : f_blk;

            const bool is_loop_trampoline = nz_entry < nb && !m.blocks[nz_entry].dead &&
                                            m.blocks[nz_entry].preds.size() == 1 && m.blocks[nz_entry].preds[0] == b &&
                                            m.blocks[nz_entry].succs.size() == 1 && m.blocks[nz_entry].phis.empty() &&
                                            g.is_back(nz_entry, m.blocks[nz_entry].succs[0]);

            // (b1) Case 1: single-entry active arm predicated on M (`preds.size() == 1` so a 2-pred merge block
            // dominated by `b` is never mistaken for the `if` body).
            if (g.is_back(b, nz_entry) || is_loop_trampoline || m.blocks[nz_entry].preds.size() != 1 ||
                !g.dominates(b, nz_entry)) {
                // (b2) Case 2: single-entry, single-exit monotone-exec natural loop (e.g. `s_andn2 exec, exec, brk;
                // s_cbranch_scc1/execnz hdr`). Each lane exits as soon as its own bit in M becomes 0; sound when
                // M <= M_hdr, every side effect in the loop implies M_hdr, every loop-header Phi agrees off M_hdr,
                // and every loop-escaping value is a verified back-edge value (or M itself).
                BlockId H = ~0u, L_back = ~0u;
                if (g.is_back(b, nz_entry)) {
                    H = nz_entry;
                    L_back = b;
                } else if (is_loop_trampoline) {
                    H = m.blocks[nz_entry].succs[0];
                    L_back = nz_entry;
                }
                if (H == ~0u || !g.blocks[H].header || m.blocks[H].preds.size() != 2)
                    continue;
                CandBranch cb;
                cb.br_blk = b;
                cb.cnd_id = cnd;
                cb.per_lane_only = true;
                const uint32_t stamp = ++cur_stamp;
                collect_loop_blocks(m, g, H, arm_stamp, stamp, cb.arm_blks);
                if (arm_stamp[b] != stamp || arm_stamp[L_back] != stamp || arm_stamp[z_entry] == stamp)
                    continue;
                // Verify single-entry at H and single-exit (b -> z_entry).
                bool shape_ok = true;
                for (BlockId x : cb.arm_blks) {
                    if (x != H) {
                        for (BlockId p : m.blocks[x].preds)
                            if (!m.blocks[p].dead && arm_stamp[p] != stamp)
                                shape_ok = false;
                    }
                    if (m.blocks[x].succs.empty())
                        shape_ok = false;
                    for (BlockId s : m.blocks[x].succs)
                        if (!m.blocks[s].dead && arm_stamp[s] != stamp && !(x == b && s == z_entry))
                            shape_ok = false;
                    if (!shape_ok)
                        break;
                }
                if (!shape_ok)
                    continue;
                // Find loop-header Phi(Mask) M_hdr whose back-edge value from L_back is M, with M <= M_hdr.
                ValueId M_hdr = 0;
                for (ValueId pid : m.blocks[H].phis) {
                    const IrInst& pins = m.insts[pid];
                    if ((pins.flags & IF_Dead) || pins.ty != Ty::Mask)
                        continue;
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        if (pins.extra[k + 1] == L_back && strip_cb(pins.extra[k]) == strip_cb(M)) {
                            M_hdr = pid;
                            break;
                        }
                    }
                    if (M_hdr)
                        break;
                }
                if (!M_hdr || !mask_subset(m, M, M_hdr, imp_cache))
                    continue;
                // Verify all side effects inside L_blks imply M_hdr.
                for (BlockId x : cb.arm_blks) {
                    for (ValueId id : m.blocks[x].body) {
                        const IrInst& ins = m.insts[id];
                        if ((ins.flags & IF_Dead) || !live[id])
                            continue;
                        if (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)) {
                            cb.ok = false;
                            break;
                        }
                        if (!is_side_effect_op(ins.op))
                            continue;
                        if (ins.op == Op::Barrier || ins.op == Op::MovRelWrite || ins.op == Op::SetRegMode ||
                            ins.op == Op::SendMsg ||
                            (m.stage == Stage::pixel && ins.op == Op::Export && exp_done(ins.imm))) {
                            cb.ok = false;
                            break;
                        }
                        const ValueId eb = side_effect_exec_b1(ins);
                        if (!eb || !b1_implies_mask(m, eb, M_hdr, imp_cache)) {
                            cb.ok = false;
                            break;
                        }
                    }
                    if (!cb.ok)
                        break;
                }
                if (!cb.ok)
                    continue;
                // Verify every live loop-header Phi at H agrees with its back-edge value off M_hdr, and record
                // verified exit-safe values (`v_back`, unchanged `P`, and `M`).
                std::unordered_set<ValueId> ok_exit;
                ok_exit.insert(strip_cb(M));
                for (ValueId pid : m.blocks[H].phis) {
                    const IrInst& pins = m.insts[pid];
                    if ((pins.flags & IF_Dead) || !live[pid])
                        continue;
                    ValueId v_back = 0;
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
                        if (pins.extra[k + 1] == L_back)
                            v_back = pins.extra[k];
                    if (!v_back) {
                        cb.ok = false;
                        break;
                    }
                    if (pins.ty == Ty::Mask) {
                        if (pid != M_hdr && v_back != pid &&
                            !(mask_subset(m, v_back, M_hdr, imp_cache) && mask_subset(m, pid, M_hdr, imp_cache))) {
                            cb.ok = false;
                            break;
                        }
                    } else {
                        vis.clear();
                        if (!agrees_off_mask(m, v_back, pid, M_hdr, arm_stamp, stamp, vis, imp_cache)) {
                            cb.ok = false;
                            break;
                        }
                    }
                    ok_exit.insert(strip_cb(v_back));
                    if (strip_cb(v_back) == pid) {
                        ok_exit.insert(pid);
                    } else if (pins.ty != Ty::Mask) {
                        vis.clear();
                        if (agrees_off_mask(m, v_back, pid, M, arm_stamp, stamp, vis, imp_cache))
                            ok_exit.insert(pid);
                    }
                }
                if (!cb.ok)
                    continue;
                // Verify every live value defined in L_blks and used outside L_blks is exit-safe (invariant across
                // extra zero-exec lockstep iterations!).
                for (BlockId x : cb.arm_blks) {
                    auto check_def = [&](ValueId def_id) {
                        if ((m.insts[def_id].flags & IF_Dead) || !live[def_id])
                            return;
                        bool used_out = false;
                        for (ValueId uid : val_users[def_id]) {
                            const BlockId ub = m.insts[uid].block;
                            if (ub < nb && arm_stamp[ub] != stamp) {
                                used_out = true;
                                break;
                            }
                        }
                        if (!used_out)
                            return;
                        if (!ok_exit.count(strip_cb(def_id)))
                            cb.ok = false;
                    };
                    for (ValueId pid : m.blocks[x].phis)
                        check_def(pid);
                    for (ValueId id : m.blocks[x].body)
                        check_def(id);
                    if (!cb.ok)
                        break;
                }
                if (cb.ok) {
                    is_cand_mask_any[cnd] = 1;
                    cands.push_back(std::move(cb));
                }
                continue;
            }
            const BlockId active_entry = nz_entry;
            const BlockId skip_target = z_entry;
            const ValueId guard_mask = M;

            CandBranch cb;
            cb.br_blk = b;
            cb.cnd_id = cnd;
            const uint32_t stamp = ++cur_stamp;
            dom_stk.clear();
            if (active_entry < nb && !m.blocks[active_entry].dead && active_entry != b)
                dom_stk.push_back(active_entry);
            while (!dom_stk.empty()) {
                const BlockId x = dom_stk.back();
                dom_stk.pop_back();
                if (x == b || m.blocks[x].dead || arm_stamp[x] == stamp)
                    continue;
                arm_stamp[x] = stamp;
                cb.arm_blks.push_back(x);
                for (BlockId ch : dom_children[x])
                    dom_stk.push_back(ch);
            }
            if (cb.arm_blks.empty())
                continue;

            // (c) Verify every exit from arm_set targets skip_target (or Return iff no shell_returns and skip_target
            // is an empty Return; K-2).
            const bool skip_is_ret = !m.compute_shell && m.shell_returns.empty() && is_empty_return_block(skip_target);
            for (BlockId x : cb.arm_blks) {
                const IrBlock& XB = m.blocks[x];
                if (XB.succs.empty()) {
                    if (!skip_is_ret) {
                        cb.ok = false;
                        break;
                    }
                } else {
                    for (BlockId s : XB.succs) {
                        if (arm_stamp[s] != stamp && s != skip_target) {
                            cb.ok = false;
                            break;
                        }
                    }
                }
                if (!cb.ok)
                    break;
            }
            if (!cb.ok)
                continue;

            // (d) E-1: verify EVERY side effect inside arm_blks is strictly predicated on `op_exec => guard_mask`.
            for (BlockId x : cb.arm_blks) {
                for (ValueId id : m.blocks[x].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || !live[id])
                        continue;
                    if (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)) {
                        cb.ok = false;
                        break;
                    }
                    if (!is_side_effect_op(ins.op))
                        continue;
                    if (ins.op == Op::Barrier || ins.op == Op::MovRelWrite || ins.op == Op::SetRegMode ||
                        ins.op == Op::SendMsg ||
                        (m.stage == Stage::pixel && ins.op == Op::Export && exp_done(ins.imm))) {
                        cb.ok = false;
                        break;
                    }
                    const ValueId eb = side_effect_exec_b1(ins);
                    if (!eb || !b1_implies_mask(m, eb, guard_mask, imp_cache)) {
                        cb.ok = false;
                        break;
                    }
                }
                if (!cb.ok)
                    break;
            }
            if (!cb.ok)
                continue;

            // (e) E-1: verify EVERY live Phi outside arm_set receiving a value from arm_set agrees off guard_mask.
            // Step (c) proved every edge leaving arm_set targets skip_target, so only skip_target can have a Phi
            // receiving a value from arm_set.
            if (skip_target < nb && !m.blocks[skip_target].dead && arm_stamp[skip_target] != stamp) {
                for (ValueId pid : m.blocks[skip_target].phis) {
                    const IrInst& pins = m.insts[pid];
                    if ((pins.flags & IF_Dead) || !live[pid])
                        continue;
                    bool has_arm_in = false;
                    ValueId v_skip = 0;
                    for (size_t k = 0; k < pins.extra.size(); k += 2) {
                        const BlockId pr = pins.extra[k + 1];
                        if (arm_stamp[pr] == stamp)
                            has_arm_in = true;
                        else if (pr == b)
                            v_skip = pins.extra[k];
                    }
                    if (!has_arm_in)
                        continue;
                    if (!v_skip) {
                        cb.ok = false;
                        break;
                    }
                    for (size_t k = 0; k < pins.extra.size(); k += 2) {
                        const BlockId pr = pins.extra[k + 1];
                        if (arm_stamp[pr] != stamp)
                            continue;
                        const ValueId v_arm = pins.extra[k];
                        if (pins.ty == Ty::Mask) {
                            if (v_arm != v_skip) {
                                cb.ok = false;
                                break;
                            }
                        } else {
                            vis.clear();
                            if (!agrees_off_mask(m, v_arm, v_skip, guard_mask, arm_stamp, stamp, vis, imp_cache)) {
                                cb.ok = false;
                                break;
                            }
                        }
                    }
                    if (!cb.ok)
                        break;
                }
            }
            if (cb.ok) {
                is_cand_mask_any[cnd] = 1;
                cands.push_back(std::move(cb));
            }
        }

        // Reverse map: block -> candidate indices whose arm contains that block (for O(sum |arm|) fixpoint).
        std::vector<std::vector<uint32_t>> blk_to_cands(nb);
        for (size_t i = 0; i < cands.size(); i++)
            for (BlockId x : cands[i].arm_blks)
                blk_to_cands[x].push_back(uint32_t(i));

        // (f) Fixed-point elimination against sync blocks.
        //   - IF_PerLane: valid in Independent mode where MaskFromLane is per-lane (zero barriers), while every
        //     intra-wave op / cross-half op / barrier / IF_LdsSync* / SendMsg / unverified LDS disqualifies the arm.
        //   - IF_HalfLocal: valid as intra-32-lane OpGroupNonUniformAny in convergent/lockstep modes; at
        //     wave == 64 && sg < 64, live MaskFromLane emits v_xchg Workgroup barriers and disqualifies the arm (K-3).
        auto solve_f = [&](bool block_mask_from_lane, bool block_intra_wave_ops, std::vector<uint8_t>& out_local,
                           std::vector<uint8_t>& out_ok) {
            out_local.assign(ni, 0);
            out_ok.assign(cands.size(), 1);
            std::vector<uint8_t> blk_sync(nb, 0);
            std::vector<BlockId> work;
            if (!block_intra_wave_ops) {
                // IF_HalfLocal pass: Case-2 per-lane-only loops stay excluded.
                for (size_t i = 0; i < cands.size(); i++) {
                    if (cands[i].per_lane_only) {
                        out_ok[i] = 0;
                        const BlockId br = cands[i].br_blk;
                        if (!blk_sync[br]) {
                            blk_sync[br] = 1;
                            work.push_back(br);
                        }
                    }
                }
            }
            for (BlockId b : m.rpo) {
                const IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId id : B.body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || !live[id])
                        continue;
                    bool sync = (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)) != 0;
                    switch (ins.op) {
                    case Op::Barrier:
                    case Op::ReadFirstLane:
                    case Op::ReadLane:
                    case Op::MaskPopCount:
                    case Op::MaskFirstOne:
                    case Op::MaskEq:
                    case Op::MaskNe:
                    case Op::WorkgroupAny:
                    case Op::SendMsg:
                        sync = true;
                        break;
                    case Op::WriteLane:
                    case Op::Dpp16:
                    case Op::Dpp8:
                    case Op::PermLaneX16:
                    case Op::DsSwizzle:
                    case Op::DsBpermute:
                    case Op::MaskWqm:
                        if (block_intra_wave_ops)
                            sync = true;
                        break;
                    case Op::ImgSample: {
                        const auto sk = ImgSampleKind(ins.sub);
                        if (block_intra_wave_ops && (sk == ImgSampleKind::Sample || sk == ImgSampleKind::SampleB ||
                                                     sk == ImgSampleKind::SampleO || sk == ImgSampleKind::GetLod))
                            sync = true;
                        break;
                    }
                    case Op::MaskBfm:
                        if (block_intra_wave_ops && !m.compute_shell && m.stage != Stage::pixel)
                            sync = true;
                        break;
                    case Op::MaskFromLane:
                        if (block_mask_from_lane)
                            sync = true;
                        break;
                    case Op::MaskLo:
                    case Op::MaskHi:
                        if (!m.compute_shell || (id < used_in_body.size() && used_in_body[id]))
                            sync = true;
                        break;
                    case Op::LdsRead:
                    case Op::LdsWrite:
                    case Op::LdsAtomic:
                        if (!lds_checked && !lds_indep)
                            sync = true;
                        break;
                    case Op::MaskAny: {
                        bool c = false;
                        if (!m.is_const_mask(ins.args[0], c) && !is_cand_mask_any[id])
                            sync = true;
                        break;
                    }
                    default:
                        break;
                    }
                    if (sync) {
                        blk_sync[b] = 1;
                        work.push_back(b);
                        break;
                    }
                }
            }

            while (!work.empty()) {
                const BlockId x = work.back();
                work.pop_back();
                for (uint32_t ci : blk_to_cands[x]) {
                    if (!out_ok[ci])
                        continue;
                    out_ok[ci] = 0;
                    const BlockId br = cands[ci].br_blk;
                    if (!blk_sync[br]) {
                        blk_sync[br] = 1;
                        work.push_back(br);
                    }
                }
            }
            for (size_t i = 0; i < cands.size(); i++)
                if (out_ok[i])
                    out_local[cands[i].cnd_id] = 1;
        };

        // 1A. Record IF_PerLane (Case-1 branches sound per lane in Independent mode).
        std::vector<uint8_t> per_lane_local;
        std::vector<uint8_t> per_lane_ok;
        solve_f(/*block_mask_from_lane=*/false, /*block_intra_wave_ops=*/true, per_lane_local, per_lane_ok);
        for (size_t i = 0; i < cands.size(); i++)
            if (per_lane_ok[i])
                m.insts[cands[i].cnd_id].flags |= IF_PerLane;

        // 1B. Record IF_HalfLocal (Case-1 branches sound as intra-32-lane OpGroupNonUniformAny in convergent/lockstep;
        // not used in pixel's quad model).
        if (m.stage != Stage::pixel) {
            std::vector<uint8_t> half_ok;
            solve_f(/*block_mask_from_lane=*/(m.wave == 64 && sg < 64), /*block_intra_wave_ops=*/false,
                    local_branch_mask_any, half_ok);
            for (size_t i = 0; i < cands.size(); i++) {
                if (!half_ok[i])
                    continue;
                m.insts[cands[i].cnd_id].flags |= IF_HalfLocal;
                // K-3: a half-local split falsifies group_uniform on every block inside the arm.
                for (BlockId x : cands[i].arm_blks)
                    m.blocks[x].group_uniform = false;
            }
        }
    }

    // 2. Record non-GU barrier and cross-half sync facts (stage rules read these; pass_lockstep never sets wave_mode
    //    or refuses).
    const bool sub_is_wg = (m.wave == 64 && sg < 64);
    auto is_wg_barrier = [&](const IrInst& ins) {
        return ins.op == Op::Barrier && (ins.sub == Barrier_Workgroup || (sub_is_wg && ins.sub == Barrier_Subgroup));
    };
    const bool supports_wg_sync = (m.stage == Stage::compute || m.stage == Stage::mesh || m.compute_shell);
    const bool one_wave_group = is_one_wave_group(m);

    std::vector<uint8_t> in_xchg(nb, 0);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        bool blk_xchg = false;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            if (m.wave == 64 && sg < 64 && !B.group_uniform &&
                needs_cross_half_xchg(m, id, ins, used_in_body, local_branch_mask_any))
                blk_xchg = true;
            if ((is_wg_barrier(ins) || (ins.flags & IF_LdsSyncWorkgroup)) && !B.group_uniform) {
                m.lockstep_has_non_gu_barrier = true;
                if (supports_wg_sync)
                    blk_xchg = true;
            }
        }
        if (blk_xchg && supports_wg_sync && m.wave == 64 && sg < 64 && !one_wave_group) {
            m.lockstep_non_gu_xchg_blocks.push_back(b);
            in_xchg[b] = 1;
        }
    }

    // Conservative fallback when pass_lds has not run on a multi-wave wave64-on-32 LDS program.
    if (supports_wg_sync && m.wave == 64 && sg < 64 && !one_wave_group && !lds_indep && !lds_checked) {
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead || m.blocks[b].group_uniform || in_xchg[b])
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::LdsRead || ins.op == Op::LdsWrite || ins.op == Op::LdsAtomic) {
                    in_xchg[b] = 1;
                    m.lockstep_non_gu_xchg_blocks.push_back(b);
                    break;
                }
            }
        }
    }

    // C3 / K-5 / non-workgroup stages: no LockstepRegions built for one-wave compute groups, sg >= wave, or
    // non-workgroup stages; stage rules inspect lockstep_has_non_gu_barrier directly.
    if (!supports_wg_sync || m.wave == 32 || sg >= 64 || one_wave_group || m.lockstep_non_gu_xchg_blocks.empty()) {
        m.passes_run |= Pass_Lockstep;
        return true;
    }

    // 3. Build nested LockstepRegion tree around non-GU cross-half sync & barrier blocks (S1).
    const std::vector<BlockId>& non_gu_xchg_blocks = m.lockstep_non_gu_xchg_blocks;

    struct NatLoop {
        BlockId header;
        std::vector<BlockId> blocks; // sorted in m.rpo order
    };
    std::vector<NatLoop> nat_loops;
    std::vector<std::vector<uint32_t>> blk_loops(nb);
    std::vector<uint32_t> loop_mark(nb, 0);
    uint32_t loop_stamp = 0;
    for (BlockId h : m.rpo) {
        if (!m.blocks[h].dead && g.blocks[h].header) {
            const uint32_t li = uint32_t(nat_loops.size());
            NatLoop nl;
            nl.header = h;
            collect_loop_blocks(m, g, h, loop_mark, ++loop_stamp, nl.blocks);
            std::sort(nl.blocks.begin(), nl.blocks.end(),
                      [&](BlockId a, BlockId b) { return rpo_pos[a] < rpo_pos[b]; });
            for (BlockId b : nl.blocks)
                blk_loops[b].push_back(li);
            nat_loops.push_back(std::move(nl));
        }
    }
    auto loop_contains = [&](uint32_t li, BlockId b) -> bool {
        if (b >= nb)
            return false;
        const auto& ls = blk_loops[b];
        return std::find(ls.begin(), ls.end(), li) != ls.end();
    };

    std::unordered_map<BlockId, int32_t> env_by_entry;
    std::unordered_map<BlockId, int32_t> loop_by_header;
    std::vector<BlockId> env_stk;

    auto ensure_envelope = [&](BlockId gu_entry) -> int32_t {
        if (auto it = env_by_entry.find(gu_entry); it != env_by_entry.end())
            return it->second;
        LockstepRegion reg;
        reg.kind = RegionKind::ConvergentEnvelope;
        reg.parent = -1;
        reg.entry = gu_entry;
        // Walk dominator-tree subtree of gu_entry, stopping whenever a child is group_uniform: exact set of non-GU
        // blocks dominated by gu_entry with no intervening group_uniform dominator.
        env_stk.clear();
        for (BlockId ch : dom_children[gu_entry])
            env_stk.push_back(ch);
        while (!env_stk.empty()) {
            const BlockId b = env_stk.back();
            env_stk.pop_back();
            if (b == gu_entry || m.blocks[b].dead || m.blocks[b].group_uniform)
                continue;
            reg.blocks.push_back(b);
            for (BlockId ch : dom_children[b])
                env_stk.push_back(ch);
        }
        std::sort(reg.blocks.begin(), reg.blocks.end(), [&](BlockId a, BlockId b) { return rpo_pos[a] < rpo_pos[b]; });
        const int32_t rid = int32_t(m.regions.size());
        m.regions.push_back(std::move(reg));
        env_by_entry[gu_entry] = rid;
        if (st)
            st->lockstep_envelopes++;
        return rid;
    };

    for (BlockId x : non_gu_xchg_blocks) {
        BlockId gu_entry = 0;
        {
            uint32_t d = g.blocks[x].idom;
            uint32_t guard = 0;
            while (d < nb && ++guard <= nb) {
                if (m.blocks[d].group_uniform) {
                    gu_entry = d;
                    break;
                }
                if (d == g.blocks[d].idom)
                    break;
                d = g.blocks[d].idom;
            }
        }

        std::vector<uint32_t> enc_loops;
        for (uint32_t li : blk_loops[x]) {
            if (!m.blocks[nat_loops[li].header].group_uniform)
                enc_loops.push_back(li);
        }
        std::sort(enc_loops.begin(), enc_loops.end(),
                  [&](uint32_t a, uint32_t b) { return nat_loops[a].blocks.size() > nat_loops[b].blocks.size(); });

        int32_t parent_rid = -1;
        if (enc_loops.empty() || !loop_contains(enc_loops[0], g.blocks[nat_loops[enc_loops[0]].header].idom)) {
            parent_rid = ensure_envelope(gu_entry);
        }

        for (uint32_t li : enc_loops) {
            const NatLoop& nl = nat_loops[li];
            auto it = loop_by_header.find(nl.header);
            int32_t lrid = -1;
            if (it != loop_by_header.end()) {
                lrid = it->second;
            } else {
                LockstepRegion lreg;
                lreg.kind = RegionKind::WorkgroupLockstepLoop;
                lreg.parent = parent_rid;
                lreg.entry = nl.header;
                lreg.blocks = nl.blocks;
                lrid = int32_t(m.regions.size());
                m.regions.push_back(std::move(lreg));
                loop_by_header[nl.header] = lrid;
                if (st)
                    st->lockstep_loops++;
            }
            parent_rid = lrid;
        }
    }

    for (int32_t rid = 0; rid < int32_t(m.regions.size()); rid++) {
        for (BlockId b : m.regions[size_t(rid)].blocks) {
            if (m.blocks[b].region_id < 0 || m.regions[size_t(rid)].kind == RegionKind::WorkgroupLockstepLoop)
                m.blocks[b].region_id = rid;
        }
    }

    // 4. L-3 Audit: verify EVERY live Op::Barrier and IF_LdsSyncWorkgroup in a non-GU block is covered by
    // LockstepRegion.
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead || m.blocks[b].group_uniform)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (!(is_wg_barrier(ins) || (ins.flags & IF_LdsSyncWorkgroup)))
                continue;
            bool covered = (m.blocks[b].region_id >= 0);
            if (covered) {
                for (uint32_t li : blk_loops[b]) {
                    const BlockId hdr = nat_loops[li].header;
                    if (!m.blocks[hdr].group_uniform && !loop_by_header.count(hdr)) {
                        covered = false;
                        break;
                    }
                }
            }
            if (!covered && m.lockstep_region_reason.empty()) {
                m.lockstep_region_reason = std::string(op_name(ins.op)) + " at +" + std::to_string(ins.orig_pc) +
                                           " in non-GU block bb" + std::to_string(b) + " not covered by LockstepRegion";
            }
        }
    }
    if (m.lockstep_region_reason.empty() && (!m.regions.empty() || !m.lockstep_non_gu_xchg_blocks.empty())) {
        m.lockstep_region_reason =
            "workgroup-lockstep regions are not yet lowered (" + std::to_string(m.regions.size()) + " regions)";
    }
    m.passes_run |= Pass_Lockstep;
    return true;
}

} // namespace xlat::ir
