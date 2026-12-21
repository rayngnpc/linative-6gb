// Unit 2 — SSA exec scoping (known_true_b1), LaneSelect elimination, and Bitcast/F32-typing cleanup (R5, R-1).
//
// 1. Dominator-tree `known_true_b1`: tracks immutable B1 ValueIds proven true on every path reaching block B
//    (ConstBool(true), single-pred CondBranch taken edges, and CondBranch(LNot(x)) fallthrough edges).
// 2. Exact algebraic old-value collapse:
//      LaneSelect(eb, nv, ov) -> LaneSelect(eb, nv, R) whenever `ov === R` bit-for-bit on every lane with `!eb`
//      (stepping through dominated `LaneSelect(eb2 => eb)` and `Op::Phi` with loop-invariant `eb`, respecting
//      `MaskAny` diamond skip-arm Phis before `Pass_Lockstep`).
// 3. Global backward predicated demand least-fixpoint (`D_Dead < D_Pred(p) < D_All`) followed by iterative bottom-up
//    `LaneSelect(eb, new_v, old_v) -> new_v` (or `old_v` when demand is disjoint from `eb`) elision ONLY when:
//      (a) `!live_inst[ls]` (no live side-effect / terminator / escape root observes `ls`), OR
//      (b) `new_v == old_v`, OR
//      (c) `eb` is ConstBool(true) or in `known_true_b1[b]`, OR
//      (d) backward predicated demand or edge-sensitive `inactive_lanes_dead(ls, eb)` proves NO inactive lane (`!eb`)
//          can observe `ls` directly or transitively through pure ops, `LaneSelect`/`Select` (widening `valid` on
//          old-value overwrites `V || ueb`, and narrowing backward across `MaskAnd`/`MaskAndN2`/`LAnd`/`LaneSelect`
//          complements), and `Op::Phi` joins (including breaking dead loop-carried `Phi <-> LaneSelect.old_v` cycles,
//          using dominating / co-inductive preheader predicates, `MaskAny(M)==0` skip-edge widening, or parallel
//          `Ty::B1`/`Ty::Mask` `Phi` predicates at the join block).
//          Rejects `shell_returns`/region/outlined escapes, cross-lane ops (except `ReadFirstLane(v, m)` with
//          provably non-zero `m => valid`), `CondBranch`, `SendMsg`, `SLoad`, `SBufferLoad`, `UboLoad`, `MovRel*`,
//          `Barrier`, `VertexFetch`, `SetRegMode`, `Call`, scalar mask reductions, and unpredicated effects/loads.
//          Before `Pass_Lockstep` (and in `WorkgroupLockstep`), preserves peelable `LaneSelect` chains reaching
//          Case-1 `MaskAny` diamond merges and Case-2 `MaskAny` loop headers.
// 4. Bitcast & F32 typing cleanup (bit-exact):
//      (a) Fold Bitcast(F32, Const32(U32)) / Bitcast(U32, Const32(F32)) and round-trip Bitcast(T, Bitcast(U, x)) -> x.
//      (b) Retype float-valued U32 LaneSelect/Select/Phi clusters to Ty::F32 when every operand is Bitcast(U32, F32),
//          Const32, Undef, or in the cluster, and every user is Bitcast(F32, *) or in the cluster (not shell_returns).
//      (c) Dominator-safe CSE of remaining Bitcast(ty, src) and dead Bitcast sweep.
// 5. Note on RBW / Op::Undef (R-1): this pass does NOT prove Op::Undef-tainted paths infeasible. Op::Undef lowers
//    as 0; writer contract (ir.h section 1) requires any Op::Undef-derived address to be predicated under exec or
//    routed through the straight-line safe address (design 5.2).
#include "pass_exec_rbw_helpers.h"
#include "pass_exec_rbw_internal.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

bool is_pure_op(Op op) {
    switch (op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::Undef:
    case Op::Entry:
    case Op::Phi:
    case Op::Copy:
    case Op::Bitcast:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::GetPc64:
    case Op::MaskConst:
    case Op::MaskEntry:
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskBfm:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskWqm:
    case Op::MaskLaneBit:
    case Op::MaskAny:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::LaneSelect:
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
    case Op::WorkgroupAny:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::Select:
    case Op::MovRelRead:
    case Op::MovRelWrite:
    case Op::InterpP1:
    case Op::InterpP2:
    case Op::InterpMov:
    case Op::InterpP1llF16:
    case Op::InterpP2F16:
    case Op::InterpAttr:
        return true;
    default:
        return op >= Op::IAdd && op <= Op::CvtPkU8F32;
    }
}

bool is_hoisted_op(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Entry ||
           op == Op::MaskEntry || op == Op::Undef;
}

using pred::is_predicated_effect_or_mem_op;
using pred::op_exec_b1;
using pred::set_op_exec_b1;
using pred::strip_copy;

bool is_cross_lane_op(const IrInst& ins) {
    switch (ins.op) {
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
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskBfm:
    case Op::MaskAny:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskWqm:
    case Op::WorkgroupAny:
        return true;
    case Op::ImgSample: {
        // Implicit-LOD samples compute quad derivatives across 2x2 neighbors (observing inactive/helper lanes!).
        const ImgSampleKind k = ImgSampleKind(ins.sub);
        return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
               k == ImgSampleKind::GetLod;
    }
    default:
        return false;
    }
}

bool is_sensitive_sink(Op op) {
    switch (op) {
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
        return true;
    default:
        return false;
    }
}

bool mask_implies(const IrModule& m, ValueId sub, ValueId sup) {
    return pred::mask_implies(m, sub, sup);
}
bool pred_implies(const IrModule& m, ValueId eb2, ValueId eb) {
    return pred::b1_implies(m, eb2, eb);
}
bool mask_bit_implies_pred(const IrModule& m, ValueId mask, ValueId eb) {
    return pred::mask_bit_implies_b1(m, mask, eb);
}

// Find a dominating predicate `w` (composed of existing ValueIds in `a` or `b`) such that `w => (a || b)`.
// Sets `widened_to_true = true` if `a || b` is tautologically true. Returns 0 if no strict widening over `a` is found.
ValueId try_widen_or(const IrModule& m, ValueId a, ValueId b, bool& widened_to_true) {
    widened_to_true = false;
    a = strip_copy(m, a);
    b = strip_copy(m, b);
    if (!a || !b)
        return 0;
    bool ca = false, cb = false;
    if ((m.is_const_bool(a, ca) && ca) || (m.is_const_bool(b, cb) && cb)) {
        widened_to_true = true;
        return 0;
    }
    if (pred_implies(m, b, a))
        return 0;
    if (pred_implies(m, a, b))
        return b;
    auto is_not = [&](ValueId p, ValueId& q) -> bool {
        p = strip_copy(m, p);
        if (p && m.insts[p].op == Op::LNot && m.insts[p].args[0]) {
            q = strip_copy(m, m.insts[p].args[0]);
            return true;
        }
        return false;
    };
    // Tautology check: `a || !y` with `y => a`, or `!y || b` with `y => b`.
    ValueId ny = 0;
    if (is_not(b, ny) && pred_implies(m, ny, a)) {
        widened_to_true = true;
        return 0;
    }
    if (is_not(a, ny) && pred_implies(m, ny, b)) {
        widened_to_true = true;
        return 0;
    }
    // Complement check: if one side is `LAnd(p, LNot(y))` and `(p && y) => other`, then `p => (other || LAnd(p, !y))`.
    auto check_complement = [&](ValueId p, ValueId neg_part, ValueId other) -> ValueId {
        ValueId y = 0;
        if (!is_not(neg_part, y))
            return 0;
        auto py_implies = [&](auto&& self, ValueId tgt, int d) -> bool {
            if (!tgt || d > 6)
                return false;
            tgt = strip_copy(m, tgt);
            if (pred_implies(m, p, tgt) || pred_implies(m, y, tgt))
                return true;
            if (m.insts[tgt].op == Op::LAnd)
                return self(self, m.insts[tgt].args[0], d + 1) && self(self, m.insts[tgt].args[1], d + 1);
            return false;
        };
        return py_implies(py_implies, other, 0) ? strip_copy(m, p) : 0;
    };
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (bi.op == Op::LAnd) {
        if (ValueId w = check_complement(bi.args[0], bi.args[1], a))
            return w;
        if (ValueId w = check_complement(bi.args[1], bi.args[0], a))
            return w;
    }
    if (ai.op == Op::LAnd) {
        if (ValueId w = check_complement(ai.args[0], ai.args[1], b))
            return w;
        if (ValueId w = check_complement(ai.args[1], ai.args[0], b))
            return w;
    }
    // `LAnd(p, q) || LNot(y)` with `y => q` -> `p => (a || b)` (and symmetric).
    if (ai.op == Op::LAnd && is_not(b, ny)) {
        if (pred_implies(m, ny, ai.args[1]))
            return strip_copy(m, ai.args[0]);
        if (pred_implies(m, ny, ai.args[0]))
            return strip_copy(m, ai.args[1]);
    }
    if (bi.op == Op::LAnd && is_not(a, ny)) {
        if (pred_implies(m, ny, bi.args[1]))
            return strip_copy(m, bi.args[0]);
        if (pred_implies(m, ny, bi.args[0]))
            return strip_copy(m, bi.args[1]);
    }
    return 0;
}

// Returns the Ty::Mask proven all-zero across every executing lane on CFG edge (pred -> succ), or 0.
ValueId edge_zero_mask(const IrModule& m, BlockId pred, BlockId succ) {
    const ValueId tid = m.blocks[pred].term;
    if (!tid)
        return 0;
    const IrInst& tm = m.insts[tid];
    if (tm.op != Op::CondBranch || !tm.args[0])
        return 0;
    const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
    if (t == f)
        return 0;
    ValueId c = strip_copy(m, tm.args[0]);
    if (succ == t) {
        if (m.insts[c].op == Op::LNot && m.insts[c].args[0]) {
            ValueId inner = strip_copy(m, m.insts[c].args[0]);
            if (m.insts[inner].op == Op::MaskAny && m.insts[inner].args[0])
                return strip_copy(m, m.insts[inner].args[0]);
        }
    } else if (succ == f) {
        if (m.insts[c].op == Op::MaskAny && m.insts[c].args[0])
            return strip_copy(m, m.insts[c].args[0]);
    }
    return 0;
}

// Widen valid predicate `v` using the fact that `lane_bit(zero_mask) == false` on every lane taking this edge.
ValueId try_widen_with_zero_mask(const IrModule& m, ValueId v, ValueId zero_mask, bool& widened_to_true) {
    widened_to_true = false;
    if (!v || !zero_mask)
        return 0;
    zero_mask = strip_copy(m, zero_mask);
    const IrInst& mi = m.insts[zero_mask];
    if (mi.op == Op::MaskFromLane && mi.args[0])
        return try_widen_or(m, v, mi.args[0], widened_to_true);
    if (mi.op == Op::MaskAndN2 && mi.args[0] && mi.args[1]) {
        // lane_bit(A) && !lane_bit(B) == false => lane_bit(A) => lane_bit(B).
        ValueId va = strip_copy(m, v);
        if (m.insts[va].op == Op::LAnd) {
            ValueId a0 = strip_copy(m, m.insts[va].args[0]);
            ValueId a1 = strip_copy(m, m.insts[va].args[1]);
            auto res = [&](ValueId x) { return strip_copy(m, x); };
            if (mask_bit_implies_pred(m, mi.args[1], va)) {
                if (b1_implies_mask_bit(m, a0, mi.args[0], res))
                    return a0;
                if (b1_implies_mask_bit(m, a1, mi.args[0], res))
                    return a1;
            }
            if (mask_bit_implies_pred(m, mi.args[1], a1) && b1_implies_mask_bit(m, a0, mi.args[0], res))
                return a0;
            if (mask_bit_implies_pred(m, mi.args[1], a0) && b1_implies_mask_bit(m, a1, mi.args[0], res))
                return a1;
        }
    }
    return 0;
}

void apply_replacements(IrModule& m, const std::vector<ValueId>& rep) {
    auto fix = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < rep.size())
            v = rep[v];
        return v;
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                ex[k] = fix(ex[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k])
                    ins.args[k] = fix(ins.args[k]);
            for (ValueId& v : ins.extra)
                if (v)
                    v = fix(v);
        }
        if (B.term) {
            IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                if (tm.args[k])
                    tm.args[k] = fix(tm.args[k]);
            for (ValueId& v : tm.extra)
                if (v)
                    v = fix(v);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        if (sr.exec)
            sr.exec = fix(sr.exec);
        if (sr.scc)
            sr.scc = fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            if (v)
                v = fix(v);
    }
    for (LockstepRegion& r : m.regions)
        if (r.live_var)
            r.live_var = fix(r.live_var);
    for (OutlinedFn& fn : m.outlined)
        for (ValueId& rv : fn.ret_vals)
            if (rv)
                rv = fix(rv);
}

std::vector<uint8_t> compute_live_insts(const IrModule& m) {
    const size_t ni = m.insts.size();
    std::vector<uint8_t> live(ni, 0);
    std::vector<ValueId> work;
    auto mark = [&](ValueId v) {
        if (v && v < ni && !live[v] && !(m.insts[v].flags & IF_Dead)) {
            live[v] = 1;
            work.push_back(v);
        }
    };
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        if (B.term)
            mark(B.term);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead) && !is_pure_op(m.insts[id].op))
                mark(id);
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        mark(sr.exec);
        mark(sr.scc);
        for (const auto& [r, v] : sr.regs)
            mark(v);
    }
    for (const LockstepRegion& r : m.regions)
        mark(r.live_var);
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            mark(rv);
    while (!work.empty()) {
        const IrInst& ins = m.insts[work.back()];
        work.pop_back();
        for (ValueId a : ins.args)
            mark(a);
        const size_t step = ins.op == Op::Phi ? 2 : 1;
        for (size_t k = 0; k < ins.extra.size(); k += step)
            mark(ins.extra[k]);
    }
    return live;
}

void build_use_lists(const IrModule& m, std::vector<std::vector<ValueId>>& users, std::vector<uint8_t>& escapes_shell,
                     const std::vector<uint8_t>* live_filter) {
    const size_t ni = m.insts.size();
    users.assign(ni, {});
    escapes_shell.assign(ni, 0);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if ((m.insts[pid].flags & IF_Dead) || (live_filter && !(*live_filter)[pid]))
                continue;
            const auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                if (ex[k] && ex[k] < ni)
                    users[ex[k]].push_back(pid);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (live_filter && !(*live_filter)[id]))
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k] && ins.args[k] < ni)
                    users[ins.args[k]].push_back(id);
            for (ValueId v : ins.extra)
                if (v && v < ni)
                    users[v].push_back(id);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                if (tm.args[k] && tm.args[k] < ni)
                    users[tm.args[k]].push_back(B.term);
            for (ValueId v : tm.extra)
                if (v && v < ni)
                    users[v].push_back(B.term);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        if (sr.exec < ni)
            escapes_shell[sr.exec] = 1;
        if (sr.scc < ni)
            escapes_shell[sr.scc] = 1;
        for (const auto& [r, v] : sr.regs)
            if (v < ni)
                escapes_shell[v] = 1;
    }
    for (const LockstepRegion& r : m.regions)
        if (r.live_var < ni)
            escapes_shell[r.live_var] = 1;
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            if (rv < ni)
                escapes_shell[rv] = 1;
}

bool val_dom_block(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& pos, ValueId v, BlockId b,
                   bool strict) {
    const IrInst& ins = m.insts[v];
    if (is_hoisted_op(ins.op) && v < pos.size() && pos[v] == 0)
        return true;
    if (strict && ins.block == b)
        return false;
    return ins.block < g.blocks.size() && b < g.blocks.size() && g.dominates(ins.block, b);
}

bool val_dom_inst(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& pos, ValueId def, ValueId use) {
    const IrInst& di = m.insts[def];
    if (is_hoisted_op(di.op) && def < pos.size() && pos[def] == 0)
        return true;
    const IrInst& ui = m.insts[use];
    if (di.block != ui.block)
        return di.block < g.blocks.size() && ui.block < g.blocks.size() && g.dominates(di.block, ui.block);
    if (di.op == Op::Phi)
        return ui.op != Op::Phi;
    return def < pos.size() && use < pos.size() && pos[def] < pos[use];
}

// Materializes a per-lane B1 expression equivalent to `MaskLaneBit(mask_id)` in block `ins_blk`,
// pushing down through MaskFromLane / MaskAnd / MaskAndN2 / MaskOr / MaskNot / MaskConst so dead
// ballots can be eliminated cleanly (folding trivial ConstBool identities on the fly).
ValueId materialize_lane_bit(IrModule& m, BlockId ins_blk, ValueId mask_id, std::vector<ValueId>& emitted, int depth,
                             bool opt_absorb) {
    mask_id = strip_copy(m, mask_id);
    bool all = false;
    if (m.is_const_mask(mask_id, all))
        return m.cbool(all);
    auto make_not = [&](ValueId x, uint32_t pc) -> ValueId {
        x = strip_copy(m, x);
        bool cx = false;
        if (m.is_const_bool(x, cx))
            return m.cbool(!cx);
        if (const ValueId nx = pred::peel_b1_not(m, x))
            return nx;
        IrInst ni;
        ni.op = Op::LNot;
        ni.ty = Ty::B1;
        ni.args[0] = x;
        ni.orig_pc = pc;
        const ValueId id = m.add(ins_blk, ni);
        emitted.push_back(id);
        return id;
    };
    auto make_and = [&](ValueId a, ValueId b, uint32_t pc) -> ValueId {
        a = strip_copy(m, a);
        b = strip_copy(m, b);
        bool ca = false, cb = false;
        if (m.is_const_bool(a, ca))
            return ca ? b : m.cbool(false);
        if (m.is_const_bool(b, cb))
            return cb ? a : m.cbool(false);
        if (a == b)
            return a;
        if (opt_absorb) {
            if (pred_implies(m, a, b) || pred::b1_implies_deep(m, a, b))
                return a;
            if (pred_implies(m, b, a) || pred::b1_implies_deep(m, b, a))
                return b;
            if (pred::peel_b1_not(m, a) == b || pred::peel_b1_not(m, b) == a)
                return m.cbool(false);
        }
        IrInst ni;
        ni.op = Op::LAnd;
        ni.ty = Ty::B1;
        ni.args[0] = a;
        ni.args[1] = b;
        ni.orig_pc = pc;
        const ValueId id = m.add(ins_blk, ni);
        emitted.push_back(id);
        return id;
    };
    auto make_or = [&](ValueId a, ValueId b, uint32_t pc) -> ValueId {
        a = strip_copy(m, a);
        b = strip_copy(m, b);
        bool ca = false, cb = false;
        if (m.is_const_bool(a, ca))
            return ca ? m.cbool(true) : b;
        if (m.is_const_bool(b, cb))
            return cb ? m.cbool(true) : a;
        if (a == b)
            return a;
        if (opt_absorb) {
            if (pred_implies(m, a, b) || pred::b1_implies_deep(m, a, b))
                return b;
            if (pred_implies(m, b, a) || pred::b1_implies_deep(m, b, a))
                return a;
            if (pred::peel_b1_not(m, a) == b || pred::peel_b1_not(m, b) == a)
                return m.cbool(true);
        }
        IrInst ni;
        ni.op = Op::LOr;
        ni.ty = Ty::B1;
        ni.args[0] = a;
        ni.args[1] = b;
        ni.orig_pc = pc;
        const ValueId id = m.add(ins_blk, ni);
        emitted.push_back(id);
        return id;
    };
    if (depth < 8) {
        const IrInst mi = m.insts[mask_id]; // copy: m.add may reallocate m.insts!
        if (mi.op == Op::MaskFromLane && mi.args[0])
            return mi.args[0];
        if (mi.op == Op::MaskAnd && mi.args[0] && mi.args[1]) {
            const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[0], emitted, depth + 1, opt_absorb);
            const ValueId b = materialize_lane_bit(m, ins_blk, mi.args[1], emitted, depth + 1, opt_absorb);
            return make_and(a, b, mi.orig_pc);
        }
        if (mi.op == Op::MaskAndN2 && mi.args[0] && mi.args[1]) {
            const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[0], emitted, depth + 1, opt_absorb);
            const ValueId b = materialize_lane_bit(m, ins_blk, mi.args[1], emitted, depth + 1, opt_absorb);
            return make_and(a, make_not(b, mi.orig_pc), mi.orig_pc);
        }
        if (mi.op == Op::MaskOr && mi.args[0] && mi.args[1]) {
            const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[0], emitted, depth + 1, opt_absorb);
            const ValueId b = materialize_lane_bit(m, ins_blk, mi.args[1], emitted, depth + 1, opt_absorb);
            return make_or(a, b, mi.orig_pc);
        }
        if (mi.op == Op::MaskNot && mi.args[0]) {
            const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[0], emitted, depth + 1, opt_absorb);
            return make_not(a, mi.orig_pc);
        }
        if (opt_absorb && mi.op == Op::MaskXor && mi.args[0] && mi.args[1]) {
            bool c0 = false, c1 = false;
            if (m.is_const_mask(strip_copy(m, mi.args[0]), c0) && c0) {
                const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[1], emitted, depth + 1, opt_absorb);
                return make_not(a, mi.orig_pc);
            }
            if (m.is_const_mask(strip_copy(m, mi.args[1]), c1) && c1) {
                const ValueId a = materialize_lane_bit(m, ins_blk, mi.args[0], emitted, depth + 1, opt_absorb);
                return make_not(a, mi.orig_pc);
            }
        }
    }
    IrInst mb;
    mb.op = Op::MaskLaneBit;
    mb.ty = Ty::B1;
    mb.args[0] = mask_id;
    mb.orig_pc = m.insts[mask_id].orig_pc;
    const ValueId id = m.add(ins_blk, mb);
    emitted.push_back(id);
    return id;
}

// Bit-exact constant Bitcast folding & round-trip Bitcast(T, Bitcast(U, x)) -> x.
bool simplify_bitcasts(IrModule& m) {
    std::vector<ValueId> rep;
    auto fix = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
            v = rep[v];
        return v;
    };
    bool any = false;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::Bitcast)
                continue;
            const ValueId src = fix(ins.args[0]);
            if (!src || src >= m.insts.size())
                continue;
            const IrInst si = m.insts[src]; // copy: m.c32 may reallocate m.insts!
            ValueId r = 0;
            if (si.ty == ins.ty) {
                r = src;
            } else if (si.op == Op::Bitcast && si.args[0] && si.args[0] < m.insts.size()) {
                const ValueId inner = fix(si.args[0]);
                if (inner && m.insts[inner].ty == ins.ty)
                    r = inner;
            } else if (si.op == Op::Const32 &&
                       ((ins.ty == Ty::F32 && si.ty == Ty::U32 && !is_snan32(uint32_t(si.imm))) ||
                        (ins.ty == Ty::U32 && si.ty == Ty::F32))) {
                // Exact 32-bit pattern preserved via OpConstant %f32/%u32 (sNaN never folded to Const32(F32):
                // NVIDIA quiets signalling-NaN OpConstant %float; keep as Bitcast(F32, Const32(U32))).
                r = m.c32(uint32_t(si.imm), ins.ty);
            }
            if (r) {
                if (rep.size() < m.insts.size())
                    rep.resize(m.insts.size(), 0);
                rep[id] = r;
                m.insts[id].flags |= IF_Dead;
                any = true;
            }
        }
    }
    if (any)
        apply_replacements(m, rep);
    return any;
}

bool is_known_true_in_block(const IrModule& m, const std::vector<std::vector<ValueId>>& known_true, BlockId b,
                            ValueId v) {
    bool c = false;
    if (m.is_const_bool(v, c) && c)
        return true;
    if (b >= known_true.size())
        return false;
    for (ValueId kt : known_true[b])
        if (pred_implies(m, kt, v))
            return true;
    return false;
}

bool mask_known_nonzero_in_block(const IrModule& m, const std::vector<std::vector<ValueId>>& known_true, BlockId b,
                                 ValueId mask) {
    bool all = false;
    if (m.is_const_mask(mask, all) && all)
        return true;
    if (b >= known_true.size())
        return false;
    for (ValueId kt : known_true[b]) {
        const IrInst& ki = m.insts[kt];
        if (ki.op == Op::MaskAny && ki.args[0] && mask_implies(m, ki.args[0], mask))
            return true;
    }
    return false;
}

namespace {

// Exact algebraic old-value resolution under `!eb`:
// Returns a dominating ValueId `R` (distinct from `start`) such that `start === R` bit-for-bit on every lane where
// `!eb` holds, by stepping through `LaneSelect(eb2 => eb)` and `Op::Phi` (with loop-invariant `eb`).
struct OldResolveScratch {
    std::vector<uint32_t> vis_gen;
    uint32_t gen = 0;
    std::vector<ValueId> work;

    void reset(size_t ni) {
        if (vis_gen.size() < ni)
            vis_gen.assign(ni, 0);
        if (++gen == 0) {
            std::fill(vis_gen.begin(), vis_gen.end(), 0);
            gen = 1;
        }
        work.clear();
    }
    bool visit(ValueId v) {
        if (v >= vis_gen.size() || vis_gen[v] == gen)
            return false;
        vis_gen[v] = gen;
        return true;
    }
};

ValueId resolve_old_under_not_eb(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& pos, ValueId ls_id,
                                 ValueId start, ValueId eb, Ty want_ty,
                                 const std::unordered_map<ValueId, std::vector<ValueId>>& skip_arm_masks,
                                 const std::vector<std::vector<ValueId>>& users, OldResolveScratch& sc,
                                 bool exec_sload_lor_demand) {
    if (!start || start >= m.insts.size())
        return 0;
    const IrInst& si = m.insts[strip_copy(m, start)];
    if (si.op != Op::LaneSelect && si.op != Op::Phi)
        return 0;
    sc.reset(m.insts.size());
    ValueId found = 0;
    bool crossed_loop_hdr = false;
    bool any_multi_use = false;
    sc.visit(start);
    sc.work.push_back(start);
    uint32_t steps = 0;
    auto res = [&](ValueId x) { return strip_copy(m, x); };
    while (!sc.work.empty()) {
        if (++steps > 128)
            return 0;
        const ValueId cur = strip_copy(m, sc.work.back());
        sc.work.pop_back();
        if (!cur || cur >= m.insts.size())
            return 0;
        const IrInst& ci = m.insts[cur];
        if (ci.flags & IF_Dead)
            return 0;
        if (ci.op == Op::LaneSelect && ci.ty == want_ty && pred_implies(m, ci.args[0], eb) &&
            val_dom_inst(m, g, pos, eb, cur)) {
            if (cur < users.size() && users[cur].size() > 1)
                any_multi_use = true;
            const ValueId ov = ci.args[2];
            if (sc.visit(ov))
                sc.work.push_back(ov);
            continue;
        }
        if (ci.op == Op::Phi && ci.ty == want_ty && !ci.extra.empty() && ci.block < g.blocks.size() &&
            val_dom_block(m, g, pos, eb, ci.block, /*strict=*/g.blocks[ci.block].header)) {
            // Do not bypass a skip-arm Phi that `pass_lockstep::agrees_off_mask` compares directly as `v_skip`.
            bool protected_skip = false;
            if (!skip_arm_masks.empty()) {
                if (auto it = skip_arm_masks.find(cur); it != skip_arm_masks.end()) {
                    for (ValueId mm : it->second) {
                        if (b1_implies_mask_bit(m, eb, mm, res)) {
                            protected_skip = true;
                            break;
                        }
                    }
                }
            }
            if (!protected_skip) {
                if (g.blocks[ci.block].header)
                    crossed_loop_hdr = true;
                if (cur < users.size() && users[cur].size() > 1)
                    any_multi_use = true;
                for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                    const ValueId arm = ci.extra[k];
                    if (sc.visit(arm))
                        sc.work.push_back(arm);
                }
                continue;
            }
        }
        if (!found) {
            if (ci.ty != want_ty || !val_dom_inst(m, g, pos, cur, ls_id))
                return 0;
            found = cur;
        } else if (found != cur) {
            return 0;
        }
    }
    if (!found || found == start)
        return 0;
    // Never stretch a non-constant live range across a loop header or still-live multi-use intermediate Phi/LaneSelect;
    // constants, Undef, and immediate-elision matches (`found == nv`) have zero live-range cost.
    const Op rop = m.insts[found].op;
    if (rop == Op::Const32 || rop == Op::Const64 || rop == Op::ConstBool || rop == Op::Undef) {
        ValueId nv = strip_copy(m, m.insts[ls_id].args[1]);
        for (int d = 0; d < 6 && nv && nv < m.insts.size(); d++) {
            const IrInst& nvi = m.insts[nv];
            if (nvi.op == Op::GlobalLoad || nvi.op == Op::BufLoad || nvi.op == Op::BufLoadFmt || nvi.op == Op::SLoad ||
                nvi.op == Op::SBufferLoad) {
                const ValueId nvi_eb = (exec_sload_lor_demand && nvi.op == Op::SLoad) ? nvi.args[3] : op_exec_b1(nvi);
                if (strip_copy(m, nvi_eb) != strip_copy(m, eb))
                    return 0;
                break;
            }
            if (nvi.op == Op::Copy || nvi.op == Op::Bitcast || nvi.op == Op::Extract)
                nv = strip_copy(m, nvi.args[0]);
            else if (nvi.op == Op::LaneSelect)
                nv = strip_copy(m, nvi.args[1]);
            else
                break;
        }
    }
    if (rop == Op::Undef && m.insts[strip_copy(m, m.insts[ls_id].args[1])].op == Op::Bitcast)
        return 0;
    const bool zero_cost = (found == m.insts[ls_id].args[1] || rop == Op::Const32 || rop == Op::Const64 ||
                            rop == Op::ConstBool || rop == Op::Undef);
    if (!zero_cost && (crossed_loop_hdr || any_multi_use))
        return 0;
    return found;
}

struct ExecRbwCtx {
    IrModule& m;
    const Cfg& g;
    PassStats* st;
    bool protect_lockstep;
    bool exec_sload_lor_demand;
    bool diet_opt;
    uint32_t nb;
    bool reducible;
    bool has_lane_select = false;
    bool has_phi = false;

    std::vector<std::vector<ValueId>> known_true;
    std::vector<std::vector<ValueId>> merge_mask_any;
    std::unordered_map<ValueId, std::vector<ValueId>> skip_arm_masks;
    std::vector<uint32_t> inst_pos;
    OldResolveScratch old_scratch;

    std::vector<std::vector<ValueId>> users;
    std::vector<uint8_t> escapes_shell;
    std::vector<uint32_t> seen_gen;
    std::vector<ValueId> seen_pred;
    std::vector<uint8_t> seen_chain;
    std::vector<ValueId> walk_work;
    uint32_t cur_gen = 0;

    ExecRbwCtx(IrModule& mod, const Cfg& cfg, PassStats* stats, bool prot_lockstep, bool sload_lor, bool diet)
        : m(mod), g(cfg), st(stats), protect_lockstep(prot_lockstep), exec_sload_lor_demand(sload_lor), diet_opt(diet),
          nb(uint32_t(mod.blocks.size())), reducible(cfg.irreducible_edges == 0) {}

    void scan_module_flags() {
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            if (!has_phi) {
                for (ValueId pid : B.phis) {
                    if (!(m.insts[pid].flags & IF_Dead)) {
                        has_phi = true;
                        break;
                    }
                }
            }
            if (!has_lane_select) {
                for (ValueId id : B.body) {
                    const IrInst& ins = m.insts[id];
                    if (!(ins.flags & IF_Dead) && ins.op == Op::LaneSelect) {
                        has_lane_select = true;
                        break;
                    }
                }
            }
            if (has_lane_select && has_phi)
                break;
        }
    }

    // 1. Compute known_true_b1[b] along the dominator tree (RPO guarantees idom[b] visited before b).
    void compute_known_true_b1() {
        if (!has_lane_select || nb <= 1)
            return;
        auto add_kt = [&](auto&& self, std::vector<ValueId>& kv, ValueId v, int d) -> void {
            if (!v || v >= m.insts.size() || d > 6)
                return;
            if (std::find(kv.begin(), kv.end(), v) == kv.end())
                kv.push_back(v);
            const IrInst& vi = m.insts[v];
            if (vi.op == Op::Copy)
                self(self, kv, vi.args[0], d + 1);
            else if (vi.op == Op::LAnd) {
                self(self, kv, vi.args[0], d + 1);
                self(self, kv, vi.args[1], d + 1);
            }
        };
        known_true.resize(nb);
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead || b == 0)
                continue;
            const uint32_t idom = g.blocks[b].idom;
            if (idom < nb && idom != b)
                known_true[b] = known_true[idom];
            if (m.blocks[b].preds.size() == 1) {
                const BlockId p = m.blocks[b].preds[0];
                if (m.blocks[p].term) {
                    const IrInst& tm = m.insts[m.blocks[p].term];
                    if (tm.op == Op::CondBranch) {
                        const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
                        if (b == t && t != f && tm.args[0]) {
                            add_kt(add_kt, known_true[b], tm.args[0], 0);
                        } else if (b == f && t != f && tm.args[0]) {
                            // Fallthrough of CondBranch(LNot(x), taken, fall) proves x true (e.g. s_cbranch_execz ->
                            // MaskAny).
                            const IrInst& ci = m.insts[tm.args[0]];
                            if (ci.op == Op::LNot && ci.args[0])
                                add_kt(add_kt, known_true[b], ci.args[0], 0);
                        }
                    }
                }
            }
        }
    }

    // Record Case-1 `MaskAny(M)` diamond merges AND Case-2 `MaskAny(M)` loop headers before `Pass_Lockstep` runs so we
    // never collapse a `LaneSelect` or bypass a `Phi` that `pass_lockstep` or `pass_unscalarize` needs via
    // `agrees_off_mask` to prove `IF_PerLane` / `IF_HalfLocal` or wave un-scalarization.
    void collect_lockstep_protected_merges() {
        if (!has_lane_select || !has_phi || !protect_lockstep)
            return;
        merge_mask_any.resize(nb);
        auto protect_loop_header = [&](BlockId hdr, ValueId mm) {
            if (hdr >= nb || m.blocks[hdr].dead)
                return;
            merge_mask_any[hdr].push_back(mm);
            std::vector<ValueId> hdr_masks = {mm};
            for (ValueId pid : m.blocks[hdr].phis) {
                const IrInst& pi = m.insts[pid];
                if (!(pi.flags & IF_Dead) && pi.ty == Ty::Mask) {
                    merge_mask_any[hdr].push_back(pid);
                    hdr_masks.push_back(pid);
                }
            }
            for (ValueId pid : m.blocks[hdr].phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                auto& dst = skip_arm_masks[pid];
                dst.insert(dst.end(), hdr_masks.begin(), hdr_masks.end());
            }
        };
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
                continue;
            const IrInst& tm = m.insts[m.blocks[b].term];
            if (tm.op != Op::CondBranch || !tm.args[0])
                continue;
            ValueId c = strip_copy(m, tm.args[0]);
            bool inv = false;
            if (c && m.insts[c].op == Op::LNot) {
                inv = true;
                c = strip_copy(m, m.insts[c].args[0]);
            }
            if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
                continue;
            const ValueId mm = m.insts[c].args[0];
            const BlockId skip = inv ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
            const BlockId nz = inv ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
            if (skip < nb && !m.blocks[skip].dead && m.blocks[skip].preds.size() >= 2) {
                merge_mask_any[skip].push_back(mm);
                for (ValueId pid : m.blocks[skip].phis) {
                    const IrInst& pi = m.insts[pid];
                    if (pi.flags & IF_Dead)
                        continue;
                    for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                        if (pi.extra[k + 1] == b) {
                            const ValueId sv = strip_copy(m, pi.extra[k]);
                            if (sv && m.insts[sv].op == Op::Phi)
                                skip_arm_masks[sv].push_back(mm);
                        }
                    }
                }
            }
            if (b < g.blocks.size() && g.blocks[b].header)
                protect_loop_header(b, mm);
            if (nz < g.blocks.size() && g.blocks[nz].header)
                protect_loop_header(nz, mm);
        }
    }

    // 1b. Exact algebraic old-value collapse:
    //     LaneSelect(eb, nv, ov) -> LaneSelect(eb, nv, R) whenever `ov === R` bit-for-bit on every lane with `!eb`.
    bool collapse_old_chains() {
        bool changed = false;
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::LaneSelect)
                    continue;
                const ValueId eb = ins.args[0];
                const ValueId init_ov = ins.args[2];
                ValueId ov = init_ov;
                uint32_t guard = 0;
                while (ov && ov < m.insts.size() && ++guard < 64) {
                    const IrInst& ovi = m.insts[ov];
                    if ((ovi.flags & IF_Dead) || ovi.op != Op::LaneSelect || ovi.ty != ins.ty)
                        break;
                    if (!pred_implies(m, ovi.args[0], eb))
                        break;
                    ov = ovi.args[2];
                }
                ins.args[2] = ov;
                if (has_phi && reducible) {
                    if (ValueId r = resolve_old_under_not_eb(m, g, inst_pos, id, ins.args[2], eb, ins.ty,
                                                             skip_arm_masks, users, old_scratch, exec_sload_lor_demand))
                        ins.args[2] = r;
                }
                if (ins.args[2] != init_ov)
                    changed = true;
            }
        }
        return changed;
    }

    bool push_walk_val(size_t ni, uint32_t gen, uint32_t& visited_cnt, ValueId v, ValueId vp, uint8_t on_chain) {
        if (!vp || v >= ni)
            return false;
        if (seen_gen[v] != gen) {
            if (++visited_cnt > 512)
                return false;
            seen_gen[v] = gen;
            seen_pred[v] = vp;
            seen_chain[v] = on_chain;
            walk_work.push_back(v);
            return true;
        }
        bool changed = false;
        if (on_chain && !seen_chain[v]) {
            seen_chain[v] = 1;
            changed = true;
        }
        if (seen_pred[v] != vp && !pred_implies(m, seen_pred[v], vp)) {
            if (pred_implies(m, vp, seen_pred[v])) {
                seen_pred[v] = vp;
                changed = true;
            } else {
                return false;
            }
        }
        if (changed)
            walk_work.push_back(v);
        return true;
    }

    bool step_phi_inactive_dead(size_t ni, uint32_t gen, uint32_t& visited_cnt, ValueId cur, ValueId cur_v,
                                uint8_t cur_chain, ValueId u, const IrInst& ui) {
        if (!reducible)
            return false;
        const BlockId pb = ui.block;
        if (cur_chain && pb < merge_mask_any.size() && !merge_mask_any[pb].empty())
            return false;
        const bool is_hdr = pb < g.blocks.size() && g.blocks[pb].header;
        ValueId edge_v = 0;
        bool all_edges_true = true;
        for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
            if (ui.extra[k] != cur)
                continue;
            const BlockId pr = ui.extra[k + 1];
            ValueId ev = cur_v;
            bool edge_true = false;
            if (ValueId zm = edge_zero_mask(m, pr, pb)) {
                if (ValueId w = try_widen_with_zero_mask(m, ev, zm, edge_true))
                    ev = w;
            }
            if (edge_true)
                continue;
            all_edges_true = false;
            if (!edge_v) {
                edge_v = ev;
            } else if (edge_v == ev || pred_implies(m, edge_v, ev)) {
            } else if (pred_implies(m, ev, edge_v)) {
                edge_v = ev;
            } else {
                return false;
            }
        }
        if (all_edges_true)
            return true; // every incoming edge carrying `cur` proved all lanes valid!

        auto check_b1_phi = [&](ValueId ep) -> bool {
            if (ep == u)
                return false;
            const IrInst& epi = m.insts[ep];
            if ((epi.flags & IF_Dead) || epi.ty != Ty::B1 || epi.extra.size() != ui.extra.size())
                return false;
            for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                const ValueId arm = ui.extra[k];
                if (arm >= ni || seen_gen[arm] != gen)
                    continue;
                const BlockId pr = ui.extra[k + 1];
                ValueId ev = seen_pred[arm];
                bool edge_true = false;
                if (ValueId zm = edge_zero_mask(m, pr, pb)) {
                    if (ValueId w = try_widen_with_zero_mask(m, ev, zm, edge_true))
                        ev = w;
                }
                if (edge_true)
                    continue;
                ValueId ep_arm = 0;
                for (size_t j = 0; j + 1 < epi.extra.size(); j += 2)
                    if (epi.extra[j + 1] == pr) {
                        ep_arm = epi.extra[j];
                        break;
                    }
                if (!ep_arm || !pred_implies(m, ep_arm, ev))
                    return false;
            }
            return true;
        };

        ValueId phi_v = 0;
        const bool has_existing = (u < ni && seen_gen[u] == gen);
        if (has_existing && m.insts[seen_pred[u]].op == Op::Phi && m.insts[seen_pred[u]].block == pb) {
            if (!check_b1_phi(seen_pred[u]))
                return false;
            phi_v = seen_pred[u];
        } else if (val_dom_block(m, g, inst_pos, edge_v, pb, /*strict=*/is_hdr)) {
            phi_v = edge_v;
        } else if (!has_existing) {
            for (ValueId ep : m.blocks[pb].phis) {
                if (check_b1_phi(ep)) {
                    phi_v = ep;
                    break;
                }
            }
        }
        if (!phi_v)
            return false;
        return push_walk_val(ni, gen, visited_cnt, u, phi_v, cur_chain);
    }

    // Edge-sensitive inactive-lane deadness proof for `ls_id = LaneSelect(eb, nv, ov)`:
    // Tracks per-value `(valid_pred, on_chain)` via generation-stamped flat arrays where `valid_pred` dominates
    // `v`'s block and every lane satisfying `valid_pred` is guaranteed bit-for-bit unchanged if `ls_id` -> `nv`.
    bool inactive_lanes_dead(ValueId ls_id, ValueId eb, size_t ni, const std::vector<uint8_t>& elided_now) {
        if (escapes_shell[ls_id])
            return false;
        if (seen_gen.size() < ni) {
            seen_gen.assign(ni, 0);
            seen_pred.assign(ni, 0);
            seen_chain.assign(ni, 0);
            walk_work.reserve(64);
        }
        if (++cur_gen == 0) {
            std::fill(seen_gen.begin(), seen_gen.end(), 0);
            cur_gen = 1;
        }
        const uint32_t gen = cur_gen;
        uint32_t visited_cnt = 0;
        walk_work.clear();
        if (!push_walk_val(ni, gen, visited_cnt, ls_id, eb, 1u))
            return false;
        uint32_t steps = 0;
        while (!walk_work.empty()) {
            if (++steps > 2048)
                return false;
            const ValueId cur = walk_work.back();
            walk_work.pop_back();
            if (escapes_shell[cur])
                return false;
            const ValueId cur_v = seen_pred[cur];
            const uint8_t cur_chain = seen_chain[cur];
            for (ValueId u : users[cur]) {
                const IrInst& ui = m.insts[u];
                if (elided_now[u]) {
                    // Already elided in this round to `Copy(ui.args[1])`:
                    // `args[0]` and `args[2]` are no longer read; `args[1]` flows directly to `u`'s users.
                    if (ui.args[1] == cur) {
                        if (!push_walk_val(ni, gen, visited_cnt, u, cur_v, cur_chain))
                            return false;
                    }
                    continue;
                }
                if (ui.flags & IF_Dead)
                    continue;
                if (ui.op == Op::ReadFirstLane && ui.args[0] == cur && ui.args[1] != cur && ui.args[1] &&
                    mask_known_nonzero_in_block(m, known_true, ui.block, ui.args[1]) &&
                    mask_bit_implies_pred(m, ui.args[1], cur_v))
                    continue; // terminal: mask != 0 and mask => cur_v, so ReadFirstLane reads only an active lane!
                if (ui.op == Op::Phi) {
                    if (!step_phi_inactive_dead(ni, gen, visited_cnt, cur, cur_v, cur_chain, u, ui))
                        return false;
                    continue;
                }
                const bool pred_sload = exec_sload_lor_demand && ui.op == Op::SLoad && ui.args[3] != 0;
                if (is_cross_lane_op(ui) || ui.op == Op::CondBranch || ui.op == Op::SendMsg ||
                    (ui.op == Op::SLoad && !pred_sload) || ui.op == Op::SBufferLoad || ui.op == Op::UboLoad ||
                    ui.op == Op::MovRelRead || ui.op == Op::MovRelWrite || ui.op == Op::Barrier ||
                    ui.op == Op::VertexFetch || ui.op == Op::SetRegMode || ui.op == Op::Call)
                    return false;
                uint8_t next_chain = 0;
                if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                    next_chain = cur_chain;
                } else if (ValueId ueb = pred_sload ? ui.args[3] : op_exec_b1(ui)) {
                    if (ueb == cur)
                        return false;
                    if (ui.op == Op::LaneSelect) {
                        const bool in_new = (ui.args[1] == cur);
                        const bool in_old = (ui.args[2] == cur);
                        if (in_new && !in_old) {
                            if (pred_implies(m, ueb, cur_v))
                                continue; // terminal: !cur_v => !ueb, old value selected!
                            if (!push_walk_val(ni, gen, visited_cnt, u, cur_v, 0u))
                                return false;
                            continue;
                        }
                        if (in_old && !in_new) {
                            bool all_true = false;
                            ValueId next_v = cur_v;
                            if (ValueId w = try_widen_or(m, cur_v, ueb, all_true))
                                next_v = w;
                            if (all_true)
                                continue; // terminal: cur_v || ueb === true, every lane overwritten or valid!
                            if (!push_walk_val(ni, gen, visited_cnt, u, next_v, cur_chain))
                                return false;
                            continue;
                        }
                        if (!push_walk_val(ni, gen, visited_cnt, u, cur_v, cur_chain))
                            return false;
                        continue;
                    }
                    if (!pred_implies(m, ueb, cur_v))
                        return false;
                    if (ui.ty == Ty::Void)
                        continue; // terminal: !cur_v => !ueb, side effect skipped!
                    // Non-Void predicated load / atomic-rtn / explicit-LOD image: continue walking result's users!
                } else if (is_predicated_effect_or_mem_op(ui.op) || ui.ty == Ty::Void) {
                    // X2-5: Never walk a side-effecting or memory/image/LDS/export op whose exec_b1 is missing (0).
                    return false;
                } else if (ui.op == Op::LAnd) {
                    const ValueId other = (ui.args[0] == cur) ? ui.args[1] : (ui.args[1] == cur) ? ui.args[0] : 0;
                    if (other && other != cur && pred_implies(m, other, cur_v))
                        continue; // !cur_v => other==false => LAnd yields false regardless of cur!
                } else if (ui.op == Op::LOr) {
                    const ValueId other = (ui.args[0] == cur) ? ui.args[1] : (ui.args[1] == cur) ? ui.args[0] : 0;
                    bool all_true = false;
                    if (other && other != cur) {
                        (void)try_widen_or(m, cur_v, other, all_true);
                        if (all_true)
                            continue; // !cur_v => other==true => LOr yields true regardless of cur!
                    }
                } else if (ui.op == Op::Select && ui.args[0] != cur) {
                    const bool in_t = (ui.args[1] == cur);
                    const bool in_f = (ui.args[2] == cur);
                    if (in_t && !in_f && pred_implies(m, ui.args[0], cur_v))
                        continue; // !cur_v => cond==false => Select yields args[2] regardless of cur!
                    if (in_f && !in_t) {
                        bool all_true = false;
                        ValueId next_v = cur_v;
                        if (ValueId w = try_widen_or(m, cur_v, ui.args[0], all_true))
                            next_v = w;
                        if (all_true)
                            continue;
                        if (!push_walk_val(ni, gen, visited_cnt, u, next_v, cur_chain))
                            return false;
                        continue;
                    }
                    if (in_f)
                        next_chain = cur_chain;
                }
                if (!push_walk_val(ni, gen, visited_cnt, u, cur_v, next_chain))
                    return false;
            }
        }
        return true;
    }

    // 2. Iterative bottom-up def-use walk and edge-sensitive LaneSelect elision.
    void run_elision_rounds() {
        for (int round = 0; has_lane_select && round < (has_phi ? 6 : 2); round++) {
            std::vector<uint8_t> live_inst;
            if (has_phi) {
                live_inst = compute_live_insts(m);
                build_use_lists(m, users, escapes_shell, &live_inst);
                if (collapse_old_chains()) {
                    live_inst = compute_live_insts(m);
                    build_use_lists(m, users, escapes_shell, &live_inst);
                }
            } else {
                collapse_old_chains();
                build_use_lists(m, users, escapes_shell);
            }

            const size_t ni = m.insts.size();
            std::vector<ValueId> rep(ni, 0);
            std::vector<uint8_t> elided_now(ni, 0);
            auto fix = [&](ValueId v) -> ValueId {
                uint32_t guard = 0;
                while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < rep.size())
                    v = rep[v];
                return v;
            };

            uint32_t round_elided = 0;
            uint32_t remaining_ls = 0;
            for (int bi = int(m.rpo.size()) - 1; bi >= 0; bi--) {
                const BlockId b = m.rpo[bi];
                const IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                for (int ii = int(B.body.size()) - 1; ii >= 0; ii--) {
                    const ValueId id = B.body[ii];
                    IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::LaneSelect)
                        continue;
                    const ValueId eb = fix(ins.args[0]);
                    const ValueId nv = fix(ins.args[1]);
                    const ValueId ov = fix(ins.args[2]);
                    if ((!live_inst.empty() && !live_inst[id]) || nv == ov ||
                        is_known_true_in_block(m, known_true, b, eb) || inactive_lanes_dead(id, eb, ni, elided_now)) {
                        rep[id] = nv;
                        elided_now[id] = 1;
                        ins.flags |= IF_Dead;
                        round_elided++;
                        if (st)
                            st->lane_selects_elided++;
                    } else {
                        remaining_ls++;
                    }
                }
            }
            if (round_elided == 0)
                break;
            apply_replacements(m, rep);
            if (remaining_ls == 0 || !has_phi)
                break;

            // Collapse newly trivial Phis (all non-self arms identical and dominating) so subsequent rounds simplify
            // cleanly.
            collapse_trivial_phis(m, g, inst_pos);
        }
    }

    // 4. Count direct Op::Undef operands at sensitive sinks (note: transitive Op::Undef taint is NOT eliminated here;
    //    see R-1 in ir.h section 1 — writers protect inactive/OOB addresses via exec predication or design 5.2 safe
    //    addr).
    void count_undef_sinks() const {
        if (!st)
            return;
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || !is_sensitive_sink(ins.op))
                    continue;
                bool has_undef = false;
                for (int k = 0; k < 4; k++)
                    if (ins.args[k] && m.insts[ins.args[k]].op == Op::Undef)
                        has_undef = true;
                for (ValueId v : ins.extra)
                    if (v && m.insts[v].op == Op::Undef)
                        has_undef = true;
                if (has_undef)
                    st->undef_sinks_guarded++;
            }
        }
    }
};

} // namespace

void exec_rbw_impl(IrModule& m, const Cfg& g, PassStats* st, bool protect_lockstep, bool exec_sload_lor_demand,
                   bool diet_opt, ExecBwdDemand* query_only) {
    ExecRbwCtx ctx(m, g, st, protect_lockstep, exec_sload_lor_demand, diet_opt);
    ctx.scan_module_flags();
    ctx.compute_known_true_b1();
    ctx.collect_lockstep_protected_merges();

    if (ctx.has_lane_select)
        simplify_bitcasts(m);
    if (ctx.has_lane_select && ctx.has_phi)
        simplify_bitcasts(m);

    if (ctx.has_lane_select && ctx.has_phi)
        ctx.inst_pos = build_exec_inst_pos(m);

    if (query_only) {
        run_exec_rbw_bwd_demand(m, g, nullptr, protect_lockstep, ctx.has_lane_select, ctx.has_phi, ctx.inst_pos,
                                ctx.known_true, ctx.merge_mask_any, exec_sload_lor_demand, diet_opt, query_only);
        return;
    }

    auto run_bwd_demand = [&]() -> bool {
        return run_exec_rbw_bwd_demand(m, g, st, protect_lockstep, ctx.has_lane_select, ctx.has_phi, ctx.inst_pos,
                                       ctx.known_true, ctx.merge_mask_any, exec_sload_lor_demand, diet_opt);
    };
    run_bwd_demand();
    ctx.run_elision_rounds();

    if (!protect_lockstep && ctx.has_lane_select && ctx.has_phi && ctx.reducible) {
        // One follow-up backward pass after step 2's trivial-Phi collapsing and old-value chain resolution catches
        // newly exposed dead loop-carried Phis / LAnd / Select webs without needing an extra pass_fold round.
        if (run_bwd_demand())
            collapse_trivial_phis(m, g, ctx.inst_pos);
    }

    // 3a. Bit-exact constant Bitcast folding & round-trip Bitcast(T, Bitcast(U, x)) -> x.
    simplify_bitcasts(m);

    // 3a2. Pure constant-valued EXEC narrowing cascade collapse (runs BEFORE float-cluster retyping &
    // pass_exec_branch).
    collapse_const_exec_cascades(m, g);

    retype_float_clusters_and_cse_bitcasts(m, g, ctx.users, ctx.escapes_shell);
    ctx.count_undef_sinks();
    m.passes_run |= Pass_Exec;
}

} // namespace xlat::ir::exec_rbw_detail

namespace xlat::ir {

void pass_exec_rbw(IrModule& m, const Cfg& g, PassStats* st) {
    exec_rbw_detail::exec_rbw_impl(m, g, st, !(m.passes_run & Pass_Lockstep), false);
}

} // namespace xlat::ir
