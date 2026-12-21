// Unit 2 — Inverse-ballot cancellation & Ty::Mask algebraic simplification (shadPS4-style pushdown).
//
// Pushes Op::MaskLaneBit(m) UP through:
//   MaskConst, MaskFromLane (exact cancellation!), MaskAnd, MaskOr, MaskXor, MaskAndN2, MaskNot, MaskSelect,
//   and Phi(Mask) (via cycle-safe memoized B1 Phi clones in the same block!).
// Also folds constant-identity Mask algebra (MaskAnd with all-1/0, MaskOr with all-1/0, MaskNot(MaskNot), etc.)
// and collapses MaskFromLane(MaskLaneBit(m)) -> m only when m is already a Mask.
//
// Preserves verify_ir() 100%: every newly created B1 instruction is placed in the SAME block as the Mask op
// it lowers (or hoisted to entry_values for ConstBool), so dominance is guaranteed by construction.
// Companion unit: pass_masks_eval.cpp (wave-sound path evaluator & dead MaskLo/MaskHi elimination).
#include "pass.h"
#include "pass_masks_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

void rewrite_mask_uses(IrModule& m, const std::vector<ValueId>& rep) {
    auto fix = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
            v = rep[v];
        return v;
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            IrInst& ins = m.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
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
}

namespace {

// Insert a new instruction into block `b` right AFTER `after_id` (or at top of body if `after_id` is a Phi/entry).
// To avoid O(N^2) vector inserts inside large blocks, we record pending insertions per block and splice once.
struct BlockInserter {
    IrModule& m;
    // Key: ValueId after which to insert (0 = start of block `b`, encoded separately).
    std::vector<std::vector<ValueId>> head_ins;
    std::unordered_map<ValueId, std::vector<ValueId>> after_ins;

    explicit BlockInserter(IrModule& mod) : m(mod), head_ins(mod.blocks.size()) {}

    ValueId make_in(BlockId b, ValueId after_id, IrInst ins) {
        ins.block = b;
        const ValueId id = ValueId(m.insts.size());
        m.insts.push_back(std::move(ins));
        if (m.insts[id].op == Op::Phi) {
            m.blocks[b].phis.push_back(id);
        } else if (after_id == 0 || m.insts[after_id].op == Op::Phi) {
            head_ins[b].push_back(id);
        } else {
            after_ins[after_id].push_back(id);
        }
        return id;
    }

    void commit() {
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            if (head_ins[b].empty() && after_ins.empty())
                continue;
            bool need = !head_ins[b].empty();
            if (!need) {
                for (ValueId id : B.body)
                    if (after_ins.count(id)) {
                        need = true;
                        break;
                    }
            }
            if (!need)
                continue;
            std::vector<ValueId> nb;
            nb.reserve(B.body.size() + head_ins[b].size() + 16);
            for (ValueId x : head_ins[b])
                nb.push_back(x);
            for (ValueId id : B.body) {
                nb.push_back(id);
                if (auto it = after_ins.find(id); it != after_ins.end()) {
                    for (ValueId x : it->second)
                        nb.push_back(x);
                }
            }
            B.body.swap(nb);
        }
    }
};

// True iff `v` is syntactically guaranteed wave-uniform across all lanes of a console wave (independent of exec and
// lane id), so `ReadLane(WriteLane(old, v, c), c)` equals `v` in every lane.
// Iterative greatest-fixed-point backward slice over `m.insts` (no depth cap, cycle-safe for Op::Phi): every CFG
// branch in RDNA2 IR is wave-wide, so all lanes of a wave enter a block from the same predecessor and select the same
// Phi arm; by induction on dynamic execution order, `v` is wave-uniform iff every instruction reachable backward from
// `v` through uniform-preserving ops is a uniform leaf, a uniform-preserving op, or a non-empty Phi.
bool is_wave_uniform_scalar(const IrModule& m, ValueId root) {
    if (!root || root >= m.insts.size())
        return false;
    std::vector<ValueId> work{root};
    std::unordered_set<ValueId> seen{root};
    auto push = [&](ValueId a) {
        if (!a || a >= m.insts.size())
            return false;
        if (seen.insert(a).second)
            work.push_back(a);
        return true;
    };
    while (!work.empty()) {
        const ValueId v = work.back();
        work.pop_back();
        const IrInst& ins = m.insts[v];
        switch (ins.op) {
        case Op::Const32:
        case Op::Const64:
        case Op::ConstBool:
        case Op::MaskConst:
        case Op::GetPc64:
        case Op::MaskLo:
        case Op::MaskHi:
        case Op::MaskPopCount:
        case Op::MaskFirstOne:
        case Op::MaskAny:
        case Op::MaskEq:
        case Op::MaskNe:
        case Op::ReadFirstLane:
        case Op::ReadLane:
        case Op::WorkgroupAny:
            break;
        case Op::Entry:
            switch (entry_kind(ins.imm)) {
            case EntryKind::RootArg:
            case EntryKind::DriverZero:
            case EntryKind::ResBase:
            case EntryKind::SmpBase:
            case EntryKind::SafeAddr:
            case EntryKind::RootTableAddrLo:
            case EntryKind::RootTableAddrHi:
            case EntryKind::GroupId:
            case EntryKind::WaveId:
            case EntryKind::MeshGroupId:
            case EntryKind::MeshStateReg:
            case EntryKind::ExportStateReg:
            case EntryKind::GsOutBase:
            case EntryKind::GsStateReg:
            case EntryKind::GsDriverRecLo:
            case EntryKind::GsDriverRecHi:
            case EntryKind::PrimMask:
            case EntryKind::PopsOverlap:
            case EntryKind::ComputeTestSgpr:
            case EntryKind::ComputeTestScc:
                break;
            default:
                return false;
            }
            break;
        case Op::Copy:
        case Op::Bitcast:
        case Op::Extract:
        case Op::Lo32:
        case Op::Hi32:
            if (!push(ins.args[0]))
                return false;
            break;
        case Op::Phi:
            if (ins.extra.empty())
                return false;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                if (!push(ins.extra[k]))
                    return false;
            break;
        case Op::SLoad:
        case Op::SBufferLoad:
            // U2-2c / U2-3 (ir.h §2): non-IF_Glc scalar loads read memory no wave of the dispatch writes; IF_Glc may
            // race.
            if (ins.flags & (IF_Glc | IF_Dlc))
                return false;
            [[fallthrough]];
        case Op::UboLoad:
        case Op::Pack64:
        case Op::Addr48SignExt:
        case Op::Select:
        case Op::LNot:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
            for (int k = 0; k < 4; k++)
                if (ins.args[k] && !push(ins.args[k]))
                    return false;
            for (ValueId ev : ins.extra)
                if (ev && !push(ev))
                    return false;
            break;
        default:
            // Every pure integer ALU/bit/compare op (ir.h Op::IAdd..Op::ICmp16) preserves wave uniformity.
            if (ins.op >= Op::IAdd && ins.op <= Op::ICmp16) {
                for (int k = 0; k < 4; k++)
                    if (ins.args[k] && !push(ins.args[k]))
                        return false;
                for (ValueId ev : ins.extra)
                    if (ev && !push(ev))
                        return false;
                break;
            }
            return false;
        }
    }
    return true;
}

} // namespace

void pass_masks_inverse_ballot(IrModule& m, const Cfg& g, PassStats* st, bool full_opt) {
    const size_t orig_n = m.insts.size();
    std::vector<ValueId> rep(orig_n, 0);
    auto resolve = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
            v = rep[v];
        return v;
    };
    auto strip_copy = [&](ValueId v) -> ValueId {
        v = resolve(v);
        for (int depth = 0; v && v < m.insts.size() && depth < 16; depth++) {
            if (m.insts[v].op == Op::Copy)
                v = resolve(m.insts[v].args[0]);
            else
                break;
        }
        return v;
    };

    // Phase 1: Constant-lane scalar spill forwarding (`ReadLane(WriteLane(..., s, c), c) -> s`,
    // `MaskFromBits(MaskLo(m), MaskHi(m)) -> m`), uniform-Phi collapse, and algebraic simplification of pure Mask ops
    // in RPO order (iterated to a small fixed point so restored mask halves across a join collapse cleanly).
    // Note: full-wave compute/mesh launch exec is already folded to MaskConst(true) by ir_lift.cpp (X2-4).
    const uint32_t lane_mask = uint32_t(m.wave - 1);
    for (int round = 0; round < 32; round++) {
        bool any_fold = false;
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            // Collapse trivial uniform Phis (e.g. a spilled mask restored before a branch join).
            for (ValueId pid : B.phis) {
                IrInst& ins = m.insts[pid];
                if (ins.flags & IF_Dead)
                    continue;
                ValueId same = 0;
                bool ok = !ins.extra.empty();
                for (size_t k = 0; k < ins.extra.size(); k += 2) {
                    const ValueId v = resolve(ins.extra[k]);
                    ins.extra[k] = v;
                    if (v == pid)
                        continue;
                    if (!same)
                        same = v;
                    else if (v != same) {
                        ok = false;
                        break;
                    }
                }
                if (ok && same) {
                    rep[pid] = same;
                    ins.flags |= IF_Dead;
                    any_fold = true;
                }
            }
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (int k = 0; k < 4; k++)
                    if (ins.args[k])
                        ins.args[k] = resolve(ins.args[k]);
                bool ca = false, cb = false;
                ValueId r = 0;
                switch (ins.op) {
                case Op::Lo32: {
                    const ValueId p = strip_copy(ins.args[0]);
                    if (p && p < m.insts.size() && m.insts[p].op == Op::Pack64)
                        r = resolve(m.insts[p].args[0]);
                    break;
                }
                case Op::Hi32: {
                    const ValueId p = strip_copy(ins.args[0]);
                    if (p && p < m.insts.size() && m.insts[p].op == Op::Pack64)
                        r = resolve(m.insts[p].args[1]);
                    break;
                }
                case Op::ReadLane: {
                    // Forward `ReadLane(WriteLane(..., s, c), c) -> s` (including across chains > 64 and Op::Phi joins)
                    // when:
                    //   (1) both lane indices are compile-time constants matching mod wave;
                    //   (2) every backward path from `args[0]` through WriteLane(other const lane) and Op::Phi ends at
                    //       a WriteLane to `target` with the exact same SSA value `cand` (never crossing LaneSelect,
                    //       dynamic WriteLane, or vector writes; cycles through Phi skipped);
                    //   (3) `cand` is syntactically wave-uniform. Because every path from entry to `id` executes a
                    //       WriteLane using `cand`, `cand`'s unique SSA def strictly dominates `id`.
                    uint32_t rl_lane = 0;
                    if (!m.is_const32(ins.args[1], rl_lane))
                        break;
                    const uint32_t target = rl_lane & lane_mask;
                    ValueId cand = 0;
                    bool ok = true;
                    const ValueId start = strip_copy(ins.args[0]);
                    std::vector<ValueId> work{start};
                    std::unordered_set<ValueId> seen{start};
                    while (!work.empty() && ok) {
                        const ValueId cur = work.back();
                        work.pop_back();
                        if (!cur || cur >= m.insts.size()) {
                            ok = false;
                            break;
                        }
                        const IrInst& wi = m.insts[cur];
                        if (wi.op == Op::WriteLane) {
                            uint32_t wl_lane = 0;
                            if (!m.is_const32(resolve(wi.args[2]), wl_lane)) {
                                ok = false;
                                break;
                            }
                            if ((wl_lane & lane_mask) == target) {
                                const ValueId v = resolve(wi.args[1]);
                                if (!v || (cand && cand != v)) {
                                    ok = false;
                                    break;
                                }
                                cand = v;
                            } else {
                                const ValueId prev = strip_copy(wi.args[0]);
                                if (seen.insert(prev).second)
                                    work.push_back(prev);
                            }
                        } else if (wi.op == Op::Phi) {
                            if (wi.extra.empty()) {
                                ok = false;
                                break;
                            }
                            for (size_t k = 0; k + 1 < wi.extra.size(); k += 2) {
                                const ValueId arm = strip_copy(resolve(wi.extra[k]));
                                if (seen.insert(arm).second)
                                    work.push_back(arm);
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if (ok && cand && is_wave_uniform_scalar(m, cand))
                        r = cand;
                    break;
                }
                case Op::MaskFromBits: {
                    const ValueId lo = strip_copy(ins.args[0]);
                    if (lo && lo < m.insts.size() && m.insts[lo].op == Op::MaskLo) {
                        const ValueId m_lo = resolve(m.insts[lo].args[0]);
                        if (m.wave == 32) {
                            r = m_lo;
                        } else {
                            const ValueId hi = strip_copy(ins.args[1]);
                            if (hi && hi < m.insts.size() && m.insts[hi].op == Op::MaskHi &&
                                resolve(m.insts[hi].args[0]) == m_lo)
                                r = m_lo;
                        }
                    }
                    break;
                }
                case Op::MaskAnd:
                    if (ins.args[0] == ins.args[1])
                        r = ins.args[0];
                    else if (m.is_const_mask(ins.args[0], ca))
                        r = ca ? ins.args[1] : m.cmask(false);
                    else if (m.is_const_mask(ins.args[1], cb))
                        r = cb ? ins.args[0] : m.cmask(false);
                    else if (full_opt) {
                        const ValueId a0 = ins.args[0], a1 = ins.args[1];
                        const IrInst& i0 = m.insts[a0];
                        const IrInst& i1 = m.insts[a1];
                        if (i0.op == Op::MaskNot && i0.args[0]) {
                            ins.op = Op::MaskAndN2;
                            ins.args[0] = a1;
                            ins.args[1] = resolve(i0.args[0]);
                            any_fold = true;
                        } else if (i1.op == Op::MaskNot && i1.args[0]) {
                            ins.op = Op::MaskAndN2;
                            ins.args[1] = resolve(i1.args[0]);
                            any_fold = true;
                        } else if (i0.op == Op::MaskAnd && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1)) {
                            r = a0;
                        } else if (i1.op == Op::MaskAnd && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                            r = a1;
                        } else if (i0.op == Op::MaskAndN2 && resolve(i0.args[0]) == a1) {
                            r = a0;
                        } else if (i1.op == Op::MaskAndN2 && resolve(i1.args[0]) == a0) {
                            r = a1;
                        } else if (i0.op == Op::MaskAndN2 && resolve(i0.args[1]) == a1) {
                            r = m.cmask(false);
                        } else if (i1.op == Op::MaskAndN2 && resolve(i1.args[1]) == a0) {
                            r = m.cmask(false);
                        } else if (i0.op == Op::MaskOr && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1)) {
                            r = a1;
                        } else if (i1.op == Op::MaskOr && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                            r = a0;
                        }
                    }
                    break;
                case Op::MaskOr:
                    if (ins.args[0] == ins.args[1])
                        r = ins.args[0];
                    else if (m.is_const_mask(ins.args[0], ca))
                        r = ca ? m.cmask(true) : ins.args[1];
                    else if (m.is_const_mask(ins.args[1], cb))
                        r = cb ? m.cmask(true) : ins.args[0];
                    else if (full_opt) {
                        const ValueId a0 = ins.args[0], a1 = ins.args[1];
                        const IrInst& i0 = m.insts[a0];
                        const IrInst& i1 = m.insts[a1];
                        if ((i0.op == Op::MaskNot && resolve(i0.args[0]) == a1) ||
                            (i1.op == Op::MaskNot && resolve(i1.args[0]) == a0)) {
                            r = m.cmask(true);
                        } else if (i0.op == Op::MaskAnd && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1)) {
                            r = a1;
                        } else if (i1.op == Op::MaskAnd && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                            r = a0;
                        } else if (i0.op == Op::MaskAndN2 && resolve(i0.args[0]) == a1) {
                            r = a1;
                        } else if (i1.op == Op::MaskAndN2 && resolve(i1.args[0]) == a0) {
                            r = a0;
                        } else if (i0.op == Op::MaskAnd && i1.op == Op::MaskAndN2) {
                            const ValueId e = resolve(i1.args[0]), c = resolve(i1.args[1]);
                            const ValueId x0 = resolve(i0.args[0]), x1 = resolve(i0.args[1]);
                            if ((x0 == e && x1 == c) || (x1 == e && x0 == c))
                                r = e;
                        } else if (i1.op == Op::MaskAnd && i0.op == Op::MaskAndN2) {
                            const ValueId e = resolve(i0.args[0]), c = resolve(i0.args[1]);
                            const ValueId x0 = resolve(i1.args[0]), x1 = resolve(i1.args[1]);
                            if ((x0 == e && x1 == c) || (x1 == e && x0 == c))
                                r = e;
                        }
                    }
                    break;
                case Op::MaskXor:
                    if (ins.args[0] == ins.args[1])
                        r = m.cmask(false);
                    else if (m.is_const_mask(ins.args[0], ca) && !ca)
                        r = ins.args[1];
                    else if (m.is_const_mask(ins.args[1], cb) && !cb)
                        r = ins.args[0];
                    else if (full_opt) {
                        const ValueId a0 = ins.args[0], a1 = ins.args[1];
                        {
                            const IrInst& i0 = m.insts[a0];
                            const IrInst& i1 = m.insts[a1];
                            if (i0.op == Op::MaskAnd && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1)) {
                                ins.op = Op::MaskAndN2;
                                ins.args[0] = a1;
                                ins.args[1] = resolve(i0.args[0]) == a1 ? resolve(i0.args[1]) : resolve(i0.args[0]);
                                any_fold = true;
                            } else if (i1.op == Op::MaskAnd &&
                                       (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                                ins.op = Op::MaskAndN2;
                                ins.args[0] = a0;
                                ins.args[1] = resolve(i1.args[0]) == a0 ? resolve(i1.args[1]) : resolve(i1.args[0]);
                                any_fold = true;
                            } else if (i0.op == Op::MaskAndN2 && resolve(i0.args[0]) == a1) {
                                ins.op = Op::MaskAnd;
                                ins.args[0] = a1;
                                ins.args[1] = resolve(i0.args[1]);
                                any_fold = true;
                            } else if (i1.op == Op::MaskAndN2 && resolve(i1.args[0]) == a0) {
                                ins.op = Op::MaskAnd;
                                ins.args[0] = a0;
                                ins.args[1] = resolve(i1.args[1]);
                                any_fold = true;
                            } else if (i0.op == Op::MaskNot && i1.op == Op::MaskNot && i0.args[0] && i1.args[0]) {
                                ins.args[0] = resolve(i0.args[0]);
                                ins.args[1] = resolve(i1.args[0]);
                                any_fold = true;
                            }
                        }
                    }
                    break;
                case Op::MaskAndN2:
                    if (ins.args[0] == ins.args[1])
                        r = m.cmask(false);
                    else if (m.is_const_mask(ins.args[0], ca) && !ca)
                        r = m.cmask(false);
                    else if (m.is_const_mask(ins.args[1], cb))
                        r = cb ? m.cmask(false) : ins.args[0];
                    else if (full_opt) {
                        const ValueId a0 = ins.args[0], a1 = ins.args[1];
                        const IrInst& i0 = m.insts[a0];
                        const IrInst& i1 = m.insts[a1];
                        if (m.is_const_mask(a0, ca) && ca) {
                            ins.op = Op::MaskNot;
                            ins.args[0] = a1;
                            ins.args[1] = 0;
                            any_fold = true;
                        } else if (i1.op == Op::MaskNot && i1.args[0]) {
                            ins.op = Op::MaskAnd;
                            ins.args[1] = resolve(i1.args[0]);
                            any_fold = true;
                        } else if (i1.op == Op::MaskAnd && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                            ins.args[1] = resolve(i1.args[0]) == a0 ? resolve(i1.args[1]) : resolve(i1.args[0]);
                            any_fold = true;
                        } else if (i1.op == Op::MaskAndN2 && resolve(i1.args[0]) == a0) {
                            ins.op = Op::MaskAnd;
                            ins.args[1] = resolve(i1.args[1]);
                            any_fold = true;
                        } else if (i0.op == Op::MaskAnd && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1)) {
                            r = m.cmask(false);
                        } else if (i0.op == Op::MaskAndN2 && resolve(i0.args[1]) == a1) {
                            r = a0;
                        } else if (i1.op == Op::MaskOr && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0)) {
                            r = m.cmask(false);
                        }
                    }
                    break;
                case Op::MaskNot:
                    if (m.is_const_mask(ins.args[0], ca))
                        r = m.cmask(!ca);
                    else if (m.insts[ins.args[0]].op == Op::MaskNot)
                        r = resolve(m.insts[ins.args[0]].args[0]);
                    else if (full_opt && m.insts[ins.args[0]].op == Op::MaskSelect) {
                        const IrInst& si = m.insts[ins.args[0]];
                        const ValueId st = resolve(si.args[1]), sf = resolve(si.args[2]);
                        if (m.is_const_mask(st, ca) && m.is_const_mask(sf, cb) && ca != cb) {
                            ins.op = Op::MaskSelect;
                            ins.args[0] = resolve(si.args[0]);
                            ins.args[1] = sf;
                            ins.args[2] = st;
                            any_fold = true;
                        }
                    }
                    break;
                case Op::MaskSelect: {
                    bool cc = false;
                    if (ins.args[1] == ins.args[2])
                        r = ins.args[1];
                    else if (m.is_const_bool(ins.args[0], cc))
                        r = cc ? ins.args[1] : ins.args[2];
                    else if (full_opt && ins.args[0] && m.insts[ins.args[0]].op == Op::LNot &&
                             m.insts[ins.args[0]].args[0]) {
                        ins.args[0] = resolve(m.insts[ins.args[0]].args[0]);
                        std::swap(ins.args[1], ins.args[2]);
                        any_fold = true;
                    }
                    break;
                }
                case Op::MaskAny:
                    if (m.is_const_mask(ins.args[0], ca))
                        r = m.cbool(ca);
                    else if (full_opt && ins.args[0]) {
                        const ValueId a0 = ins.args[0];
                        const IrInst& i0 = m.insts[a0];
                        auto is_uniform_sel = [&](ValueId v, ValueId& cond_out, bool& inv_out) -> bool {
                            if (!v || v >= m.insts.size())
                                return false;
                            const IrInst& si = m.insts[v];
                            if (si.op != Op::MaskSelect || !si.args[0])
                                return false;
                            const ValueId t = resolve(si.args[1]), f = resolve(si.args[2]);
                            bool ct = false, cf = false;
                            const bool t_nz =
                                (m.is_const_mask(t, ct) && ct) ||
                                (!m.compute_shell && t == m.v_exec_init && m.insts[t].op == Op::MaskEntry);
                            const bool f_nz =
                                (m.is_const_mask(f, cf) && cf) ||
                                (!m.compute_shell && f == m.v_exec_init && m.insts[f].op == Op::MaskEntry);
                            const bool t_z = m.is_const_mask(t, ct) && !ct;
                            const bool f_z = m.is_const_mask(f, cf) && !cf;
                            if (t_nz && f_z) {
                                cond_out = resolve(si.args[0]);
                                inv_out = false;
                                return true;
                            }
                            if (t_z && f_nz) {
                                cond_out = resolve(si.args[0]);
                                inv_out = true;
                                return true;
                            }
                            return false;
                        };
                        ValueId c0 = 0, c1 = 0;
                        bool inv0 = false, inv1 = false;
                        if (i0.op == Op::MaskEntry && a0 == m.v_exec_init && !m.compute_shell) {
                            r = m.cbool(true);
                        } else if (is_uniform_sel(a0, c0, inv0)) {
                            if (!inv0) {
                                r = c0;
                            } else {
                                ins.op = Op::LNot;
                                ins.args[0] = c0;
                                ins.args[1] = 0;
                                any_fold = true;
                            }
                        } else if ((i0.op == Op::MaskOr || i0.op == Op::MaskAnd) &&
                                   is_uniform_sel(resolve(i0.args[0]), c0, inv0) &&
                                   is_uniform_sel(resolve(i0.args[1]), c1, inv1) && !inv0 && !inv1) {
                            ins.op = (i0.op == Op::MaskOr) ? Op::LOr : Op::LAnd;
                            ins.args[0] = c0;
                            ins.args[1] = c1;
                            any_fold = true;
                        }
                    }
                    break;
                case Op::MaskWqm:
                    if (m.is_const_mask(ins.args[0], ca))
                        r = m.cmask(ca);
                    break;
                case Op::MaskLo:
                    if (full_opt && m.is_const_mask(ins.args[0], ca))
                        r = m.c32(ca ? ~0u : 0u);
                    break;
                case Op::MaskHi:
                    if (full_opt && m.is_const_mask(ins.args[0], ca))
                        r = m.c32((ca && m.wave == 64) ? ~0u : 0u);
                    break;
                default:
                    break;
                }
                if (r) {
                    rep[id] = r;
                    ins.flags |= IF_Dead;
                    any_fold = true;
                }
            }
        }
        if (!any_fold)
            break;
        rewrite_mask_uses(m, rep);
        std::fill(rep.begin(), rep.end(), 0);
    }

    // Phase 1.5: Recursive MaskFromBits lifting over bitwise/Select/Phi DAGs of MaskLo/MaskHi and 0/~0 constants.
    // Exact bitwise identity in every wave mode and stage: lifts idioms like
    //   MaskFromBits(IXor(MaskLo(m), 0xffffffff)) -> MaskNot(m)   (Tiled Lighting PS, ped skinning)
    //   MaskFromBits(IOr(MaskLo(a), MaskLo(b)))   -> MaskOr(a, b) (compute wave32)
    // so dead MaskLo/MaskHi words are eliminated and programs stay in WaveMode::Independent.
    std::unordered_set<ValueId> lifted_mfb_nodes;
    {
        std::vector<uint32_t> body_pos(m.insts.size(), 0);
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            const auto& body = m.blocks[b].body;
            for (size_t i = 0; i < body.size(); i++)
                if (body[i] < body_pos.size())
                    body_pos[body[i]] = uint32_t(i + 1);
        }
        auto mfb_key = [](ValueId lo, ValueId hi) -> uint64_t { return (uint64_t(lo) << 32) | uint64_t(hi); };
        auto is_const_0_or_all1 = [&](ValueId v, bool& is_all1) -> bool {
            uint32_t c = 0;
            if (!m.is_const32(v, c))
                return false;
            if (c == 0u) {
                is_all1 = false;
                return true;
            }
            if (c == ~0u) {
                is_all1 = true;
                return true;
            }
            return false;
        };
        auto place_pair = [&](ValueId lo, ValueId hi, BlockId& out_blk, ValueId& out_after) -> bool {
            if (m.wave == 32) {
                out_blk = m.insts[lo].block;
                out_after = lo;
                return true;
            }
            const BlockId bl = m.insts[lo].block, bh = m.insts[hi].block;
            if (bl == bh) {
                out_blk = bl;
                out_after = (lo < body_pos.size() && hi < body_pos.size() && body_pos[lo] >= body_pos[hi]) ? lo : hi;
                return true;
            }
            if (g.dominates(bl, bh)) {
                out_blk = bh;
                out_after = hi;
                return true;
            }
            if (g.dominates(bh, bl)) {
                out_blk = bl;
                out_after = lo;
                return true;
            }
            return false;
        };

        auto can_lift_mfb = [&](auto&& self, ValueId lo, ValueId hi, std::unordered_map<uint64_t, uint8_t>& vis,
                                int depth) -> bool {
            if (depth > 32)
                return false;
            lo = strip_copy(lo);
            hi = (m.wave == 32) ? 0 : strip_copy(hi);
            if (!lo || lo >= m.insts.size() || (m.wave == 64 && (!hi || hi >= m.insts.size())))
                return false;
            const uint64_t key = mfb_key(lo, hi);
            if (auto it = vis.find(key); it != vis.end())
                return it->second != 0; // active cycle (1) or proven (2)
            bool c_lo = false, c_hi = false;
            if (is_const_0_or_all1(lo, c_lo)) {
                const bool ok = (m.wave == 32) || (is_const_0_or_all1(hi, c_hi) && c_lo == c_hi);
                vis[key] = ok ? 2 : 0;
                return ok;
            }
            const IrInst& ilo = m.insts[lo];
            if (ilo.op == Op::MaskLo) {
                if (m.wave == 32) {
                    vis[key] = 2;
                    return true;
                }
                const IrInst& ihi = m.insts[hi];
                const bool ok = (ihi.op == Op::MaskHi && resolve(ilo.args[0]) == resolve(ihi.args[0]));
                vis[key] = ok ? 2 : 0;
                return ok;
            }
            if (m.wave == 64) {
                const IrInst& ihi = m.insts[hi];
                if (ilo.op != ihi.op) {
                    vis[key] = 0;
                    return false;
                }
                BlockId pb = 0;
                ValueId pa = 0;
                if (ilo.op != Op::Phi && !place_pair(lo, hi, pb, pa)) {
                    vis[key] = 0;
                    return false;
                }
            }
            vis[key] = 1;
            bool ok = false;
            switch (ilo.op) {
            case Op::INot:
                ok = self(self, ilo.args[0], m.wave == 32 ? 0 : m.insts[hi].args[0], vis, depth + 1);
                break;
            case Op::IAnd:
            case Op::IOr:
            case Op::IXor:
                ok = self(self, ilo.args[0], m.wave == 32 ? 0 : m.insts[hi].args[0], vis, depth + 1) &&
                     self(self, ilo.args[1], m.wave == 32 ? 0 : m.insts[hi].args[1], vis, depth + 1);
                break;
            case Op::Select:
                if (ilo.args[0] && m.insts[resolve(ilo.args[0])].ty == Ty::B1 &&
                    (m.wave == 32 || resolve(ilo.args[0]) == resolve(m.insts[hi].args[0])))
                    ok = self(self, ilo.args[1], m.wave == 32 ? 0 : m.insts[hi].args[1], vis, depth + 1) &&
                         self(self, ilo.args[2], m.wave == 32 ? 0 : m.insts[hi].args[2], vis, depth + 1);
                break;
            case Op::Phi: {
                if (!ilo.extra.empty()) {
                    if (m.wave == 32) {
                        ok = true;
                        for (size_t k = 0; ok && k + 1 < ilo.extra.size(); k += 2)
                            ok = self(self, ilo.extra[k], 0, vis, depth + 1);
                    } else {
                        const IrInst& ihi = m.insts[hi];
                        if (ilo.block == ihi.block && ilo.extra.size() == ihi.extra.size()) {
                            ok = true;
                            for (size_t k = 0; ok && k + 1 < ilo.extra.size(); k += 2) {
                                if (ilo.extra[k + 1] != ihi.extra[k + 1]) {
                                    ok = false;
                                    break;
                                }
                                ok = self(self, ilo.extra[k], ihi.extra[k], vis, depth + 1);
                            }
                        }
                    }
                }
                break;
            }
            default:
                break;
            }
            vis[key] = ok ? 2 : 0;
            return ok;
        };

        BlockInserter mfb_bi(m);
        std::unordered_map<uint64_t, ValueId> mfb_memo;
        auto lift_mfb = [&](auto&& self, ValueId lo, ValueId hi) -> ValueId {
            lo = strip_copy(lo);
            hi = (m.wave == 32) ? 0 : strip_copy(hi);
            const uint64_t key = mfb_key(lo, hi);
            if (auto it = mfb_memo.find(key); it != mfb_memo.end())
                return it->second;
            bool c_lo = false;
            if (is_const_0_or_all1(lo, c_lo)) {
                const ValueId r = m.cmask(c_lo);
                mfb_memo[key] = r;
                return r;
            }
            const IrInst ilo = m.insts[lo]; // copy: make_in may reallocate m.insts!
            const IrInst ihi = (m.wave == 64) ? m.insts[hi] : IrInst{};
            if (ilo.op == Op::MaskLo) {
                const ValueId r = resolve(ilo.args[0]);
                mfb_memo[key] = r;
                return r;
            }
            lifted_mfb_nodes.insert(lo);
            if (m.wave == 64)
                lifted_mfb_nodes.insert(hi);
            if (ilo.op == Op::Phi) {
                IrInst np;
                np.op = Op::Phi;
                np.ty = Ty::Mask;
                np.orig_pc = ilo.orig_pc;
                const ValueId pid = mfb_bi.make_in(ilo.block, 0, std::move(np));
                mfb_memo[key] = pid;
                std::vector<ValueId> ex;
                ex.reserve(ilo.extra.size());
                for (size_t k = 0; k + 1 < ilo.extra.size(); k += 2) {
                    const ValueId mv = self(self, ilo.extra[k], m.wave == 32 ? 0 : ihi.extra[k]);
                    ex.push_back(mv);
                    ex.push_back(ilo.extra[k + 1]);
                }
                m.insts[pid].extra = std::move(ex);
                return pid;
            }
            BlockId pb = 0;
            ValueId pa = 0;
            place_pair(lo, hi, pb, pa);
            if (ilo.op == Op::INot) {
                const ValueId a = self(self, ilo.args[0], m.wave == 32 ? 0 : ihi.args[0]);
                IrInst ni;
                ni.op = Op::MaskNot;
                ni.ty = Ty::Mask;
                ni.args[0] = a;
                ni.orig_pc = ilo.orig_pc;
                const ValueId r = mfb_bi.make_in(pb, pa, std::move(ni));
                mfb_memo[key] = r;
                return r;
            }
            if (ilo.op == Op::Select) {
                const ValueId t = self(self, ilo.args[1], m.wave == 32 ? 0 : ihi.args[1]);
                const ValueId f = self(self, ilo.args[2], m.wave == 32 ? 0 : ihi.args[2]);
                IrInst ns;
                ns.op = Op::MaskSelect;
                ns.ty = Ty::Mask;
                ns.args[0] = resolve(ilo.args[0]);
                ns.args[1] = t;
                ns.args[2] = f;
                ns.orig_pc = ilo.orig_pc;
                const ValueId r = mfb_bi.make_in(pb, pa, std::move(ns));
                mfb_memo[key] = r;
                return r;
            }
            const ValueId a = self(self, ilo.args[0], m.wave == 32 ? 0 : ihi.args[0]);
            const ValueId b = self(self, ilo.args[1], m.wave == 32 ? 0 : ihi.args[1]);
            bool ca = false, cb = false;
            ValueId r = 0;
            if (ilo.op == Op::IXor && m.is_const_mask(b, cb) && cb) {
                IrInst ni;
                ni.op = Op::MaskNot;
                ni.ty = Ty::Mask;
                ni.args[0] = a;
                ni.orig_pc = ilo.orig_pc;
                r = mfb_bi.make_in(pb, pa, std::move(ni));
            } else if (ilo.op == Op::IXor && m.is_const_mask(a, ca) && ca) {
                IrInst ni;
                ni.op = Op::MaskNot;
                ni.ty = Ty::Mask;
                ni.args[0] = b;
                ni.orig_pc = ilo.orig_pc;
                r = mfb_bi.make_in(pb, pa, std::move(ni));
            } else {
                IrInst nb;
                nb.op = (ilo.op == Op::IAnd) ? Op::MaskAnd : (ilo.op == Op::IOr) ? Op::MaskOr : Op::MaskXor;
                nb.ty = Ty::Mask;
                nb.args[0] = a;
                nb.args[1] = b;
                nb.orig_pc = ilo.orig_pc;
                r = mfb_bi.make_in(pb, pa, std::move(nb));
            }
            mfb_memo[key] = r;
            return r;
        };

        bool any_mfb = false;
        std::unordered_map<uint64_t, uint8_t> vis_mfb;
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            const auto body = m.blocks[b].body;
            for (ValueId id : body) {
                if (m.insts[id].flags & IF_Dead)
                    continue;
                if (m.insts[id].op != Op::MaskFromBits)
                    continue;
                const ValueId lo = m.insts[id].args[0];
                const ValueId hi = m.wave == 32 ? 0 : m.insts[id].args[1];
                vis_mfb.clear();
                if (!can_lift_mfb(can_lift_mfb, lo, hi, vis_mfb, 0))
                    continue;
                const ValueId r = lift_mfb(lift_mfb, lo, hi);
                if (r && r != id) {
                    if (id >= rep.size())
                        rep.resize(m.insts.size(), 0);
                    rep[id] = r;
                    m.insts[id].flags |= IF_Dead;
                    any_mfb = true;
                }
            }
        }
        if (any_mfb) {
            mfb_bi.commit();
            if (rep.size() < m.insts.size())
                rep.resize(m.insts.size(), 0);
            rewrite_mask_uses(m, rep);
            std::fill(rep.begin(), rep.end(), 0);
        }
    }

    // Phase 2: Push Op::MaskLaneBit(mv) UP through Mask ops & Phi(Mask) via memoized per-mask B1 lowering.
    // Only push through a Mask node if it can simplify (i.e. reaches MaskFromLane / MaskConst /
    // MaskAnd/Or/Xor/AndN2/Not/Select/Phi). Check reachability of a simplifiable leaf (MaskFromLane or MaskConst) or
    // push universally through algebra so chained MaskAnd(MaskFromLane(a), MaskFromLane(b)) cancels completely without
    // creating extra MaskLaneBits on MaskEntry!
    BlockInserter bi(m);
    std::unordered_map<ValueId, ValueId> lane_bit_of; // Mask ValueId -> B1 ValueId

    auto can_push = [&](auto&& self, ValueId mv, std::unordered_map<ValueId, uint8_t>& vis) -> bool {
        mv = resolve(mv);
        if (!mv || mv >= m.insts.size())
            return false;
        if (auto it = vis.find(mv); it != vis.end())
            return it->second == 2; // cycle in Phi: allow if other arms push
        const IrInst& ins = m.insts[mv];
        switch (ins.op) {
        case Op::MaskConst:
        case Op::MaskFromLane:
            vis[mv] = 2;
            return true;
        case Op::MaskNot:
            vis[mv] = 1;
            {
                bool ok = self(self, ins.args[0], vis);
                vis[mv] = ok ? 2 : 0;
                return ok;
            }
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            vis[mv] = 1;
            {
                bool a = self(self, ins.args[0], vis);
                bool x = self(self, ins.args[1], vis);
                // Push if EITHER side cancels a MaskFromLane/MaskConst!
                bool ok = a || x;
                vis[mv] = ok ? 2 : 0;
                return ok;
            }
        case Op::MaskSelect:
            vis[mv] = 1;
            {
                bool t = self(self, ins.args[1], vis);
                bool f = self(self, ins.args[2], vis);
                bool ok = t || f;
                vis[mv] = ok ? 2 : 0;
                return ok;
            }
        case Op::Phi: {
            vis[mv] = 2; // optimistic for back-edge cycle
            bool any_ok = false;
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                ValueId iv = resolve(ins.extra[k]);
                if (iv == mv)
                    continue;
                if (self(self, iv, vis))
                    any_ok = true;
            }
            vis[mv] = any_ok ? 2 : 0;
            return any_ok;
        }
        default:
            vis[mv] = 0;
            return false;
        }
    };

    auto lower_lane_bit = [&](auto&& self, ValueId mv, BlockId fallback_blk, ValueId fallback_after) -> ValueId {
        mv = resolve(mv);
        if (auto it = lane_bit_of.find(mv); it != lane_bit_of.end())
            return it->second;
        const IrInst ins = m.insts[mv]; // copy: bi.make_in may reallocate m.insts!
        switch (ins.op) {
        case Op::MaskConst: {
            ValueId r = m.cbool(ins.imm != 0);
            lane_bit_of[mv] = r;
            return r;
        }
        case Op::MaskFromLane: {
            ValueId r = resolve(ins.args[0]);
            lane_bit_of[mv] = r;
            return r;
        }
        case Op::MaskNot: {
            ValueId a = self(self, ins.args[0], ins.block, mv);
            IrInst ni;
            ni.op = Op::LNot;
            ni.ty = Ty::B1;
            ni.args[0] = a;
            ni.orig_pc = ins.orig_pc;
            ValueId r = bi.make_in(ins.block, mv, std::move(ni));
            lane_bit_of[mv] = r;
            return r;
        }
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2: {
            ValueId a = self(self, ins.args[0], ins.block, mv);
            ValueId x = self(self, ins.args[1], ins.block, mv);
            ValueId r = 0;
            if (ins.op == Op::MaskAndN2) {
                IrInst nx;
                nx.op = Op::LNot;
                nx.ty = Ty::B1;
                nx.args[0] = x;
                nx.orig_pc = ins.orig_pc;
                ValueId notx = bi.make_in(ins.block, mv, std::move(nx));
                IrInst na;
                na.op = Op::LAnd;
                na.ty = Ty::B1;
                na.args[0] = a;
                na.args[1] = notx;
                na.orig_pc = ins.orig_pc;
                r = bi.make_in(ins.block, mv, std::move(na));
            } else {
                IrInst nb;
                nb.op = ins.op == Op::MaskAnd ? Op::LAnd : ins.op == Op::MaskOr ? Op::LOr : Op::LXor;
                nb.ty = Ty::B1;
                nb.args[0] = a;
                nb.args[1] = x;
                nb.orig_pc = ins.orig_pc;
                r = bi.make_in(ins.block, mv, std::move(nb));
            }
            lane_bit_of[mv] = r;
            return r;
        }
        case Op::MaskSelect: {
            ValueId t = self(self, ins.args[1], ins.block, mv);
            ValueId f = self(self, ins.args[2], ins.block, mv);
            IrInst ns;
            ns.op = Op::Select;
            ns.ty = Ty::B1;
            ns.args[0] = resolve(ins.args[0]);
            ns.args[1] = t;
            ns.args[2] = f;
            ns.orig_pc = ins.orig_pc;
            ValueId r = bi.make_in(ins.block, mv, std::move(ns));
            lane_bit_of[mv] = r;
            return r;
        }
        case Op::Phi: {
            // Create B1 Phi placeholder in ins.block FIRST so back-edge cycles memoize cleanly!
            IrInst np;
            np.op = Op::Phi;
            np.ty = Ty::B1;
            np.orig_pc = ins.orig_pc;
            ValueId pid = bi.make_in(ins.block, 0, std::move(np));
            lane_bit_of[mv] = pid;
            std::vector<ValueId> ex;
            ex.reserve(ins.extra.size());
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                const BlockId pr = ins.extra[k + 1];
                const ValueId last_in_pr = m.blocks[pr].body.empty() ? 0 : m.blocks[pr].body.back();
                ValueId bv = self(self, ins.extra[k], pr, last_in_pr);
                ex.push_back(bv);
                ex.push_back(pr);
            }
            m.insts[pid].extra = std::move(ex);
            return pid;
        }
        default: {
            // Base case (e.g. MaskEntry, MaskFromBits, MaskWqm, MaskBfm): emit ONE canonical MaskLaneBit at def site.
            // Soundness: MaskLaneBit(mv) is a pure per-lane bit test of immutable SSA value `mv` at constant LaneId
            // (zero barriers, zero side effects). Placing it immediately after `mv` (or at bb0 head for entry_values,
            // or at mv.block head for Phi) dominates every use of `mv` and CSEs all duplicate MaskLaneBit(mv) ops
            // (crucial in pixel shaders so pass_exec_rbw sees identical exec ValueIds!).
            const bool is_entry =
                (ins.op == Op::MaskEntry || ins.op == Op::Undef || ins.op == Op::Entry || ins.op == Op::MaskConst ||
                 ins.op == Op::Const32 || ins.op == Op::Const64 || ins.op == Op::ConstBool);
            const BlockId def_blk = is_entry ? 0 : ins.block;
            const ValueId after = (is_entry || ins.op == Op::Phi) ? 0 : mv;
            (void)fallback_blk;
            (void)fallback_after;
            IrInst lb;
            lb.op = Op::MaskLaneBit;
            lb.ty = Ty::B1;
            lb.args[0] = mv;
            lb.orig_pc = ins.orig_pc;
            ValueId r = bi.make_in(def_blk, after, std::move(lb));
            lane_bit_of[mv] = r;
            return r;
        }
        }
    };

    std::unordered_map<ValueId, uint8_t> vis;
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (size_t idx = 0; idx < B.body.size(); idx++) {
            const ValueId id = B.body[idx];
            if (m.insts[id].flags & IF_Dead)
                continue;
            if (m.insts[id].op != Op::MaskLaneBit)
                continue;
            const ValueId mv = resolve(m.insts[id].args[0]);
            vis.clear();
            const bool pushed = can_push(can_push, mv, vis);
            // If pushable, push up through Mask algebra/Phi; if not pushable (e.g. MaskWqm/MaskEntry in pixel),
            // still CSE through lane_bit_of[mv] at mv's def site so all LaneSelects share one B1 ValueId!
            const ValueId bv = lower_lane_bit(lower_lane_bit, mv, b, id);
            if (bv != id) {
                if (id >= rep.size())
                    rep.resize(m.insts.size(), 0);
                rep[id] = bv;
                m.insts[id].flags |= IF_Dead;
                if (st && pushed)
                    st->inverse_ballots_cancelled++;
            }
        }
    }

    bi.commit();
    if (rep.size() < m.insts.size())
        rep.resize(m.insts.size(), 0);
    rewrite_mask_uses(m, rep);

    // Quick local boolean folding on newly produced LAnd/LOr/LNot (e.g. LAnd(true, x) -> x, LNot(LNot(x)) -> x,
    // and exact universal tautology LAnd(MaskAny(M), b) -> b whenever b => lane_bit(M)).
    std::fill(rep.begin(), rep.end(), 0);
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k])
                    ins.args[k] = resolve(ins.args[k]);
            bool ca = false, cb = false;
            ValueId r = 0;
            if (ins.op == Op::LNot) {
                if (m.is_const_bool(ins.args[0], ca))
                    r = m.cbool(!ca);
                else if (m.insts[ins.args[0]].op == Op::LNot)
                    r = resolve(m.insts[ins.args[0]].args[0]);
            } else if (ins.op == Op::LAnd) {
                if (ins.args[0] == ins.args[1])
                    r = ins.args[0];
                else if (m.is_const_bool(ins.args[0], ca))
                    r = ca ? ins.args[1] : m.cbool(false);
                else if (m.is_const_bool(ins.args[1], cb))
                    r = cb ? ins.args[0] : m.cbool(false);
                else if (m.insts[ins.args[0]].op == Op::MaskAny &&
                         b1_implies_mask_bit(m, ins.args[1], m.insts[ins.args[0]].args[0], resolve))
                    r = ins.args[1];
                else if (m.insts[ins.args[1]].op == Op::MaskAny &&
                         b1_implies_mask_bit(m, ins.args[0], m.insts[ins.args[1]].args[0], resolve))
                    r = ins.args[0];
                else if (full_opt) {
                    const ValueId a0 = ins.args[0], a1 = ins.args[1];
                    const IrInst& i0 = m.insts[a0];
                    const IrInst& i1 = m.insts[a1];
                    if ((i0.op == Op::LNot && resolve(i0.args[0]) == a1) ||
                        (i1.op == Op::LNot && resolve(i1.args[0]) == a0))
                        r = m.cbool(false);
                    else if (i0.op == Op::LAnd && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1))
                        r = a0;
                    else if (i1.op == Op::LAnd && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0))
                        r = a1;
                }
            } else if (ins.op == Op::LOr) {
                if (ins.args[0] == ins.args[1])
                    r = ins.args[0];
                else if (m.is_const_bool(ins.args[0], ca))
                    r = ca ? m.cbool(true) : ins.args[1];
                else if (m.is_const_bool(ins.args[1], cb))
                    r = cb ? m.cbool(true) : ins.args[0];
                else if (full_opt) {
                    const ValueId a0 = ins.args[0], a1 = ins.args[1];
                    const IrInst& i0 = m.insts[a0];
                    const IrInst& i1 = m.insts[a1];
                    if ((i0.op == Op::LNot && resolve(i0.args[0]) == a1) ||
                        (i1.op == Op::LNot && resolve(i1.args[0]) == a0))
                        r = m.cbool(true);
                    else if (i0.op == Op::LOr && (resolve(i0.args[0]) == a1 || resolve(i0.args[1]) == a1))
                        r = a0;
                    else if (i1.op == Op::LOr && (resolve(i1.args[0]) == a0 || resolve(i1.args[1]) == a0))
                        r = a1;
                }
            } else if (ins.op == Op::LXor) {
                if (ins.args[0] == ins.args[1])
                    r = m.cbool(false);
                else if (m.is_const_bool(ins.args[0], ca) && !ca)
                    r = ins.args[1];
                else if (m.is_const_bool(ins.args[1], cb) && !cb)
                    r = ins.args[0];
            }
            if (r) {
                rep[id] = r;
                ins.flags |= IF_Dead;
            }
        }
    }
    rewrite_mask_uses(m, rep);

    // Strip dead Mask ops whose uses are now 0 (so WaveMode sees that cancelled MaskFromLane/MaskAnd are gone!).
    std::vector<uint32_t> use_cnt(m.insts.size(), 0);
    auto count_uses = [&]() {
        std::fill(use_cnt.begin(), use_cnt.end(), 0);
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                const auto& ex = m.insts[pid].extra;
                for (size_t k = 0; k < ex.size(); k += 2)
                    if (ex[k] < use_cnt.size())
                        use_cnt[ex[k]]++;
            }
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (int k = 0; k < 4; k++)
                    if (ins.args[k] && ins.args[k] < use_cnt.size())
                        use_cnt[ins.args[k]]++;
                for (ValueId v : ins.extra)
                    if (v && v < use_cnt.size())
                        use_cnt[v]++;
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (int k = 0; k < 4; k++)
                    if (tm.args[k] && tm.args[k] < use_cnt.size())
                        use_cnt[tm.args[k]]++;
                for (ValueId v : tm.extra)
                    if (v && v < use_cnt.size())
                        use_cnt[v]++;
            }
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            if (sr.exec < use_cnt.size())
                use_cnt[sr.exec]++;
            if (sr.scc < use_cnt.size())
                use_cnt[sr.scc]++;
            for (const auto& [r, v] : sr.regs)
                if (v < use_cnt.size())
                    use_cnt[v]++;
        }
    };
    auto is_pure_mask_op = [](Op op) {
        return op == Op::MaskFromLane || op == Op::MaskFromBits || op == Op::MaskBfm || op == Op::MaskAnd ||
               op == Op::MaskOr || op == Op::MaskXor || op == Op::MaskAndN2 || op == Op::MaskNot ||
               op == Op::MaskSelect || op == Op::MaskWqm || op == Op::MaskLaneBit || op == Op::MaskAny ||
               op == Op::MaskLo || op == Op::MaskHi || op == Op::MaskPopCount || op == Op::MaskFirstOne ||
               op == Op::MaskEq || op == Op::MaskNe || op == Op::LNot || op == Op::LAnd || op == Op::LOr ||
               op == Op::LXor || op == Op::WriteLane || op == Op::ReadLane || op == Op::Pack64 || op == Op::Lo32 ||
               op == Op::Hi32 || op == Op::Phi;
    };
    auto run_dce = [&]() {
        for (int iter = 0; iter < 8; iter++) {
            count_uses();
            bool any = false;
            for (BlockId b : m.rpo) {
                IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId pid : B.phis) {
                    IrInst& ins = m.insts[pid];
                    if (!(ins.flags & IF_Dead) && use_cnt[pid] == 0) {
                        ins.flags |= IF_Dead;
                        any = true;
                    }
                }
                for (ValueId id : B.body) {
                    IrInst& ins = m.insts[id];
                    if (!(ins.flags & IF_Dead) && use_cnt[id] == 0 &&
                        (is_pure_mask_op(ins.op) || lifted_mfb_nodes.count(id))) {
                        ins.flags |= IF_Dead;
                        any = true;
                    }
                }
            }
            if (!any)
                break;
        }
    };
    run_dce();

    // Phase 3.5: Same-block ballot CSE & binary ballot fusion.
    //   1. Two MaskFromLane(b) ops in the same block share the exact same hardware active mask -> CSE the second.
    //   2. Binary MaskAnd / MaskOr / MaskXor / MaskAndN2 of two single-use MaskFromLane(a), MaskFromLane(x) in the
    //      same block -> MaskFromLane(LAnd/LOr/LXor/LAndN2(a, x)) in-place. Reduces 2 ballots (or 2 WorkgroupLockstep
    //      v_xchg barriers on 32-lane hardware) to 1. Sound in every stage & subgroup size because all 4 ops satisfy
    //      (0 op 0 == 0) on unlaunched/outside-quad lanes (MaskNot is intentionally NOT fused: ~0 == 1 outside).
    //   Skipped in vertex/export_vertex/geometry native shells (always WaveMode::Independent, where MaskFromLane is
    //   already a no-op and wave_mode_vertex matches MaskAnd(MaskFromLane, ...) structurally).
    if (m.compute_shell ||
        (m.stage != Stage::vertex && m.stage != Stage::export_vertex && m.stage != Stage::geometry)) {
        if (full_opt) {
            // Extended dominator-tree ballot CSE + cross-block cost-aware ballot fusion (iterated to fixed point).
            // Fuses MaskAnd/MaskOr/MaskXor/MaskAndN2(MaskFromLane(a), MaskFromLane(x)) across dominating blocks
            // whenever at least one MaskFromLane lives in the current block with use_cnt == 1 (never sinks a
            // ballot into a block that didn't already execute one). Unifies the fused B1 predicate with Phase 2's
            // `lane_bit_of[id]` so `lane_form` / `pass_exec_branch` see the exact same B1 SSA ValueId for both
            // `MaskFromLane(comb)` and every `lane_select`/`cbr` predicate.
            // Also folds MaskAnd/MaskAndN2 with uniform MaskSelect(c, all1, all0), and folds full-wave uniform
            // MaskFromLane(c) -> MaskSelect(c, all1, all0) (zero VOTE.BALLOT).
            bool full_wave_init = false;
            const bool is_full_wave =
                !m.compute_shell && m.is_const_mask(m.v_exec_init, full_wave_init) && full_wave_init;
            // Resolve Phase 2's lane_bit_of map through Phase 2's final `rep` once before Phase 3.5.
            for (auto& [mk, bv] : lane_bit_of)
                bv = resolve(bv);
            for (int fround = 0; fround < 8; fround++) {
                use_cnt.resize(m.insts.size(), 0);
                count_uses();
                std::vector<ValueId> fuse_rep(m.insts.size(), 0);
                auto resolve_f = [&](ValueId v) -> ValueId {
                    uint32_t guard = 0;
                    while (v && v < fuse_rep.size() && fuse_rep[v] && fuse_rep[v] != v && ++guard < 64)
                        v = fuse_rep[v];
                    return v;
                };
                std::unordered_map<ValueId, std::vector<ValueId>> mfl_dom;
                bool any_fused = false;
                for (BlockId b : m.rpo) {
                    IrBlock& B = m.blocks[b];
                    if (B.dead)
                        continue;
                    std::unordered_map<ValueId, uint32_t> pos_in_blk;
                    bool pos_built = false;
                    std::vector<ValueId> new_body;
                    new_body.reserve(B.body.size() + 8);
                    for (uint32_t idx = 0; idx < uint32_t(B.body.size()); idx++) {
                        const ValueId id = B.body[idx];
                        if (m.insts[id].flags & IF_Dead) {
                            new_body.push_back(id);
                            continue;
                        }
                        for (int k = 0; k < 4; k++) {
                            const ValueId a = m.insts[id].args[k];
                            if (a)
                                m.insts[id].args[k] = resolve_f(a);
                        }
                        for (ValueId& a : m.insts[id].extra) {
                            if (a)
                                a = resolve_f(a);
                        }
                        if (m.insts[id].op == Op::MaskFromLane && m.insts[id].args[0]) {
                            const ValueId b1_arg = m.insts[id].args[0];
                            if (is_full_wave && is_wave_uniform_scalar(m, b1_arg)) {
                                const ValueId mt = m.cmask(true);
                                const ValueId mf = m.cmask(false);
                                m.insts[id].op = Op::MaskSelect;
                                m.insts[id].args[0] = b1_arg;
                                m.insts[id].args[1] = mt;
                                m.insts[id].args[2] = mf;
                                any_fused = true;
                                new_body.push_back(id);
                                continue;
                            }
                            auto& cands = mfl_dom[b1_arg];
                            ValueId dom_hit = 0;
                            for (ValueId prev : cands) {
                                if (!(m.insts[prev].flags & IF_Dead) && g.dominates(m.insts[prev].block, b)) {
                                    dom_hit = prev;
                                    break;
                                }
                            }
                            if (dom_hit) {
                                fuse_rep[id] = dom_hit;
                                use_cnt[dom_hit] += (use_cnt[id] ? use_cnt[id] : 1u);
                                use_cnt[id] = 0;
                                m.insts[id].flags |= IF_Dead;
                                any_fused = true;
                            } else if (cands.size() < 8) {
                                cands.push_back(id);
                            }
                            new_body.push_back(id);
                            continue;
                        }
                        const Op orig_op = m.insts[id].op;
                        if (orig_op == Op::MaskAnd || orig_op == Op::MaskOr || orig_op == Op::MaskXor ||
                            orig_op == Op::MaskAndN2) {
                            const ValueId m1 = m.insts[id].args[0], m2 = m.insts[id].args[1];
                            auto is_mfl = [&](ValueId mv) {
                                return mv && mv < m.insts.size() && !(m.insts[mv].flags & IF_Dead) &&
                                       m.insts[mv].op == Op::MaskFromLane && m.insts[mv].args[0] != 0;
                            };
                            auto is_unif_sel_tf = [&](ValueId mv, ValueId& cond_out) -> bool {
                                if (!mv || mv >= m.insts.size() || (m.insts[mv].flags & IF_Dead) ||
                                    m.insts[mv].op != Op::MaskSelect || !m.insts[mv].args[0])
                                    return false;
                                bool ct = false, cf = false;
                                if (m.is_const_mask(m.insts[mv].args[1], ct) && ct &&
                                    m.is_const_mask(m.insts[mv].args[2], cf) && !cf) {
                                    cond_out = m.insts[mv].args[0];
                                    return true;
                                }
                                return false;
                            };
                            auto emit_b1 = [&](Op lop, ValueId lhs, ValueId rhs, uint32_t pc) -> ValueId {
                                // Immediate B1 simplification keeps downstream b1_implies_fast trees flat.
                                if (lop == Op::LNot && lhs < m.insts.size() && m.insts[lhs].op == Op::LNot &&
                                    m.insts[lhs].args[0])
                                    return resolve_f(m.insts[lhs].args[0]);
                                if (lop == Op::LAnd) {
                                    if (lhs == rhs)
                                        return lhs;
                                    if (lhs < m.insts.size() && m.insts[lhs].op == Op::LAnd &&
                                        (resolve_f(m.insts[lhs].args[0]) == rhs ||
                                         resolve_f(m.insts[lhs].args[1]) == rhs))
                                        return lhs;
                                    if (rhs < m.insts.size() && m.insts[rhs].op == Op::LAnd &&
                                        (resolve_f(m.insts[rhs].args[0]) == lhs ||
                                         resolve_f(m.insts[rhs].args[1]) == lhs))
                                        return rhs;
                                } else if (lop == Op::LOr) {
                                    if (lhs == rhs)
                                        return lhs;
                                    if (lhs < m.insts.size() && m.insts[lhs].op == Op::LOr &&
                                        (resolve_f(m.insts[lhs].args[0]) == rhs ||
                                         resolve_f(m.insts[lhs].args[1]) == rhs))
                                        return lhs;
                                    if (rhs < m.insts.size() && m.insts[rhs].op == Op::LOr &&
                                        (resolve_f(m.insts[rhs].args[0]) == lhs ||
                                         resolve_f(m.insts[rhs].args[1]) == lhs))
                                        return rhs;
                                }
                                IrInst bi_ins;
                                bi_ins.op = lop;
                                bi_ins.ty = Ty::B1;
                                bi_ins.block = b;
                                bi_ins.orig_pc = pc;
                                bi_ins.args[0] = lhs;
                                bi_ins.args[1] = rhs;
                                const ValueId nid = ValueId(m.insts.size());
                                m.insts.push_back(std::move(bi_ins));
                                new_body.push_back(nid);
                                return nid;
                            };
                            // Check if Phase 2 already lowered MaskLaneBit(id) to a live B1 value `lb`:
                            //   - If `lb` already dominates `id`, reuse `lb` directly without emitting duplicate B1
                            //   ops.
                            //   - If `lb` lives strictly after `id` in block `b`, unify `fuse_rep[lb] = comb` so
                            //     `MaskFromLane(comb)` and every downstream `lane_select`/`cbr` share one ValueId.
                            auto find_dom_lb = [&](ValueId mask_id, ValueId& after_lb_out) -> ValueId {
                                after_lb_out = 0;
                                auto it = lane_bit_of.find(mask_id);
                                if (it == lane_bit_of.end())
                                    return 0;
                                const ValueId lb = resolve_f(it->second);
                                if (!lb || lb >= m.insts.size() || (m.insts[lb].flags & IF_Dead) ||
                                    m.insts[lb].ty != Ty::B1)
                                    return 0;
                                const BlockId lb_blk = m.insts[lb].block;
                                if (lb_blk >= m.blocks.size())
                                    return lb;
                                if (lb_blk != b)
                                    return g.dominates(lb_blk, b) ? lb : 0;
                                if (m.insts[lb].op == Op::Phi)
                                    return lb;
                                if (!pos_built) {
                                    pos_in_blk.reserve(B.body.size() * 2);
                                    for (uint32_t pi = 0; pi < uint32_t(B.body.size()); pi++)
                                        pos_in_blk[B.body[pi]] = pi;
                                    pos_built = true;
                                }
                                auto pit = pos_in_blk.find(lb);
                                if (pit == pos_in_blk.end())
                                    return 0;
                                if (pit->second < idx)
                                    return lb;
                                if (pit->second > idx)
                                    after_lb_out = lb;
                                return 0;
                            };
                            auto finish_fuse = [&](ValueId comb, ValueId after_lb) {
                                if (after_lb && after_lb != comb) {
                                    if (fuse_rep.size() <= after_lb)
                                        fuse_rep.resize(m.insts.size(), 0);
                                    fuse_rep[after_lb] = comb;
                                    m.insts[after_lb].flags |= IF_Dead;
                                }
                                lane_bit_of[id] = comb;
                                m.insts[id].op = Op::MaskFromLane;
                                m.insts[id].args[0] = comb;
                                m.insts[id].args[1] = 0;
                                mfl_dom[comb].push_back(id);
                                any_fused = true;
                            };
                            const uint32_t pc = m.insts[id].orig_pc;
                            ValueId uc = 0;
                            // Never sink a cross-lane MaskFromLane into a block `b` that didn't already have one
                            // (sinking into a divergent/non-GU block breaks pass_regions & pass_exec_branch!).
                            // Also never erase a cross-block MaskAndN2(outer_exec, clear_mask): lane_form_branches
                            // structurally matches MaskAndN2 for exec-mask loop exits & else-arm splits.
                            const bool m1_here_dead =
                                is_mfl(m1) && m.insts[m1].block == b && m1 < use_cnt.size() && use_cnt[m1] == 1;
                            const bool m2_here_dead =
                                is_mfl(m2) && m.insts[m2].block == b && m2 < use_cnt.size() && use_cnt[m2] == 1;
                            // Never erase a cross-block MaskXor(ballot, exec_m) or MaskAndN2(exec_m, rfl_eq_ballot):
                            // half_form.cpp structurally matches these patterns for per-half ReadFirstLane early-outs.
                            auto is_rfl_eq_mfl = [&](ValueId mv) -> bool {
                                if (!is_mfl(mv))
                                    return false;
                                ValueId bv = m.insts[mv].args[0];
                                auto is_rfl_eq = [&](ValueId cv) -> bool {
                                    if (!cv || cv >= m.insts.size())
                                        return false;
                                    const IrInst& ci = m.insts[cv];
                                    if (ci.op != Op::ICmp || CmpPred(ci.sub & 0xf) != CmpPred::EQ)
                                        return false;
                                    return (ci.args[0] && m.insts[ci.args[0]].op == Op::ReadFirstLane) ||
                                           (ci.args[1] && m.insts[ci.args[1]].op == Op::ReadFirstLane);
                                };
                                if (is_rfl_eq(bv))
                                    return true;
                                if (bv && bv < m.insts.size() && m.insts[bv].op == Op::LAnd)
                                    return is_rfl_eq(m.insts[bv].args[0]) || is_rfl_eq(m.insts[bv].args[1]);
                                return false;
                            };
                            // On wave32, cross-block ballot fusion (MaskAnd/MaskOr/MaskAndN2 when one MaskFromLane
                            // lives here with use_cnt == 1) cascades through nested exec chains without widening
                            // wave64 WorkgroupLockstep/half_form live ranges or breaking half_form ReadFirstLane
                            // early-outs.
                            const bool allow_cross = m.wave == 32 && (orig_op == Op::MaskAnd || orig_op == Op::MaskOr ||
                                                                      (orig_op == Op::MaskAndN2 && !is_rfl_eq_mfl(m2)));
                            if (m1 != m2 && is_mfl(m1) && is_mfl(m2) &&
                                ((m1_here_dead && m2_here_dead) || (allow_cross && (m1_here_dead || m2_here_dead)))) {
                                ValueId after_lb = 0;
                                ValueId comb = find_dom_lb(id, after_lb);
                                if (!comb) {
                                    const ValueId a = m.insts[m1].args[0], x = m.insts[m2].args[0];
                                    if (orig_op == Op::MaskAnd)
                                        comb = emit_b1(Op::LAnd, a, x, pc);
                                    else if (orig_op == Op::MaskOr)
                                        comb = emit_b1(Op::LOr, a, x, pc);
                                    else if (orig_op == Op::MaskXor)
                                        comb = emit_b1(Op::LXor, a, x, pc);
                                    else {
                                        const ValueId nx = emit_b1(Op::LNot, x, 0, pc);
                                        comb = emit_b1(Op::LAnd, a, nx, pc);
                                    }
                                }
                                if (m1 < use_cnt.size() && use_cnt[m1] > 0 && --use_cnt[m1] == 0)
                                    m.insts[m1].flags |= IF_Dead;
                                if (m2 < use_cnt.size() && use_cnt[m2] > 0 && --use_cnt[m2] == 0)
                                    m.insts[m2].flags |= IF_Dead;
                                finish_fuse(comb, after_lb);
                            } else if ((orig_op == Op::MaskAnd || orig_op == Op::MaskAndN2) && m1_here_dead &&
                                       is_unif_sel_tf(m2, uc)) {
                                ValueId after_lb = 0;
                                ValueId comb = find_dom_lb(id, after_lb);
                                if (!comb) {
                                    const ValueId a = m.insts[m1].args[0];
                                    const ValueId rhs = (orig_op == Op::MaskAndN2) ? emit_b1(Op::LNot, uc, 0, pc) : uc;
                                    comb = emit_b1(Op::LAnd, a, rhs, pc);
                                }
                                use_cnt[m1] = 0;
                                m.insts[m1].flags |= IF_Dead;
                                finish_fuse(comb, after_lb);
                            } else if (orig_op == Op::MaskAnd && m2_here_dead && is_unif_sel_tf(m1, uc)) {
                                ValueId after_lb = 0;
                                ValueId comb = find_dom_lb(id, after_lb);
                                if (!comb) {
                                    const ValueId a = m.insts[m2].args[0];
                                    comb = emit_b1(Op::LAnd, a, uc, pc);
                                }
                                use_cnt[m2] = 0;
                                m.insts[m2].flags |= IF_Dead;
                                finish_fuse(comb, after_lb);
                            }
                        }
                        new_body.push_back(id);
                    }
                    if (new_body.size() != B.body.size())
                        B.body = std::move(new_body);
                }
                if (!any_fused)
                    break;
                if (fuse_rep.size() < m.insts.size())
                    fuse_rep.resize(m.insts.size(), 0);
                rewrite_mask_uses(m, fuse_rep);
                for (auto& [mk, bv] : lane_bit_of)
                    bv = resolve_f(bv);
                use_cnt.resize(m.insts.size(), 0);
                run_dce();
            }
            // Post-fusion cleanup: fold MaskAny(MaskSelect(c, true, false)) -> c exposed by full-wave uniform collapse.
            std::vector<ValueId> post_rep(m.insts.size(), 0);
            bool any_post = false;
            for (BlockId b : m.rpo) {
                IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId id : B.body) {
                    IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::MaskAny || !ins.args[0])
                        continue;
                    const IrInst& si = m.insts[ins.args[0]];
                    if (si.op == Op::MaskSelect && si.args[0]) {
                        bool ct = false, cf = false;
                        if (m.is_const_mask(si.args[1], ct) && ct && m.is_const_mask(si.args[2], cf) && !cf) {
                            post_rep[id] = si.args[0];
                            ins.flags |= IF_Dead;
                            any_post = true;
                        }
                    }
                }
            }
            if (any_post) {
                rewrite_mask_uses(m, post_rep);
                use_cnt.resize(m.insts.size(), 0);
                run_dce();
            }
        } else {
            count_uses();
            std::vector<ValueId> fuse_rep(m.insts.size(), 0);
            bool any_fused = false;
            for (BlockId b : m.rpo) {
                IrBlock& B = m.blocks[b];
                if (B.dead)
                    continue;
                std::unordered_map<ValueId, ValueId> mfl_by_b1;
                std::vector<ValueId> new_body;
                new_body.reserve(B.body.size() + 8);
                for (ValueId id : B.body) {
                    IrInst& ins = m.insts[id];
                    if (ins.flags & IF_Dead) {
                        new_body.push_back(id);
                        continue;
                    }
                    for (int k = 0; k < 4; k++) {
                        ValueId a = ins.args[k];
                        if (a && a < fuse_rep.size() && fuse_rep[a])
                            ins.args[k] = fuse_rep[a];
                    }
                    for (ValueId& a : ins.extra) {
                        if (a && a < fuse_rep.size() && fuse_rep[a])
                            a = fuse_rep[a];
                    }
                    if (ins.op == Op::MaskFromLane && ins.args[0]) {
                        auto [it, inserted] = mfl_by_b1.emplace(ins.args[0], id);
                        if (!inserted) {
                            fuse_rep[id] = it->second;
                            use_cnt[it->second] += (use_cnt[id] ? use_cnt[id] : 1u);
                            use_cnt[id] = 0;
                            ins.flags |= IF_Dead;
                            any_fused = true;
                        }
                        new_body.push_back(id);
                        continue;
                    }
                    if (ins.op == Op::MaskAnd || ins.op == Op::MaskOr || ins.op == Op::MaskXor ||
                        ins.op == Op::MaskAndN2) {
                        const ValueId m1 = ins.args[0], m2 = ins.args[1];
                        if (m1 && m2 && m1 != m2 && m1 < use_cnt.size() && m2 < use_cnt.size() && use_cnt[m1] == 1 &&
                            use_cnt[m2] == 1) {
                            const IrInst& i1 = m.insts[m1];
                            const IrInst& i2 = m.insts[m2];
                            if (!(i1.flags & IF_Dead) && !(i2.flags & IF_Dead) && i1.op == Op::MaskFromLane &&
                                i2.op == Op::MaskFromLane && i1.block == b && i2.block == b && i1.args[0] &&
                                i2.args[0]) {
                                const ValueId a = i1.args[0], x = i2.args[0];
                                const uint32_t pc = ins.orig_pc;
                                const Op orig_op = ins.op;
                                auto emit_b1 = [&](Op lop, ValueId lhs, ValueId rhs) -> ValueId {
                                    IrInst bi_ins;
                                    bi_ins.op = lop;
                                    bi_ins.ty = Ty::B1;
                                    bi_ins.block = b;
                                    bi_ins.orig_pc = pc;
                                    bi_ins.args[0] = lhs;
                                    bi_ins.args[1] = rhs;
                                    const ValueId nid = ValueId(m.insts.size());
                                    m.insts.push_back(std::move(bi_ins));
                                    new_body.push_back(nid);
                                    return nid;
                                };
                                ValueId comb = 0;
                                if (orig_op == Op::MaskAnd)
                                    comb = emit_b1(Op::LAnd, a, x);
                                else if (orig_op == Op::MaskOr)
                                    comb = emit_b1(Op::LOr, a, x);
                                else if (orig_op == Op::MaskXor)
                                    comb = emit_b1(Op::LXor, a, x);
                                else {
                                    const ValueId nx = emit_b1(Op::LNot, x, 0);
                                    comb = emit_b1(Op::LAnd, a, nx);
                                }
                                if (auto it = mfl_by_b1.find(a); it != mfl_by_b1.end() && it->second == m1)
                                    mfl_by_b1.erase(it);
                                if (auto it = mfl_by_b1.find(x); it != mfl_by_b1.end() && it->second == m2)
                                    mfl_by_b1.erase(it);
                                m.insts[m1].flags |= IF_Dead;
                                m.insts[m2].flags |= IF_Dead;
                                use_cnt[m1] = 0;
                                use_cnt[m2] = 0;
                                m.insts[id].op = Op::MaskFromLane;
                                m.insts[id].args[0] = comb;
                                m.insts[id].args[1] = 0;
                                mfl_by_b1.emplace(comb, id);
                                any_fused = true;
                            }
                        }
                    }
                    new_body.push_back(id);
                }
                if (new_body.size() != B.body.size())
                    B.body = std::move(new_body);
            }
            if (any_fused) {
                if (fuse_rep.size() < m.insts.size())
                    fuse_rep.resize(m.insts.size(), 0);
                rewrite_mask_uses(m, fuse_rep);
                use_cnt.resize(m.insts.size(), 0);
                run_dce();
            }
        }
    }

    if (eliminate_dead_mask_words(m, g, full_opt)) {
        use_cnt.resize(m.insts.size(), 0);
        run_dce();
    }

    for (BlockId b : m.rpo) {
        auto& phis = m.blocks[b].phis;
        phis.erase(
            std::remove_if(phis.begin(), phis.end(), [&](ValueId id) { return (m.insts[id].flags & IF_Dead) != 0; }),
            phis.end());
    }
    m.passes_run |= Pass_Masks;
}

bool pass_fold_bitwise_float_sign(IrModule& m) {
    const size_t ni = m.insts.size();
    if (ni == 0)
        return false;

    auto is_f32_arith_consumer = [](Op op) -> bool {
        switch (op) {
        case Op::FAdd:
        case Op::FSub:
        case Op::FMul:
        case Op::FMulLegacy:
        case Op::FFma:
        case Op::FMadLegacy:
        case Op::FMin:
        case Op::FMax:
        case Op::FMin3:
        case Op::FMax3:
        case Op::FMed3:
        case Op::FClamp01:
        case Op::FClampOrd:
        case Op::FOutMod:
        case Op::FCmp:
        case Op::FRcp:
        case Op::FSqrt:
        case Op::FRsq:
        case Op::FLog2:
        case Op::FExp2:
        case Op::FSin:
        case Op::FCos:
        case Op::FFloor:
        case Op::FCeil:
        case Op::FTrunc:
        case Op::FRndNE:
        case Op::FFract:
        case Op::FAbs:
        case Op::FNeg:
        case Op::CvtI32F32:
        case Op::CvtU32F32:
            return true;
        default:
            return false;
        }
    };

    // Quick scan for candidates before allocating use lists.
    std::vector<ValueId> cands;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.ty != Ty::U32)
                continue;
            uint32_t c0 = 0, c1 = 0;
            if (ins.op == Op::IAnd && ((m.is_const32(ins.args[0], c0) && c0 == 0x7fffffffu) ||
                                       (m.is_const32(ins.args[1], c1) && c1 == 0x7fffffffu))) {
                cands.push_back(id);
            } else if (ins.op == Op::IXor && ((m.is_const32(ins.args[0], c0) && c0 == 0x80000000u) ||
                                              (m.is_const32(ins.args[1], c1) && c1 == 0x80000000u))) {
                cands.push_back(id);
            }
        }
    }
    if (cands.empty())
        return false;

    std::vector<std::vector<ValueId>> users(ni);
    std::vector<uint8_t> in_shell_ret(ni, 0);
    for (const ShellReturnState& sr : m.shell_returns) {
        if (sr.exec && sr.exec < ni)
            in_shell_ret[sr.exec] = 1;
        if (sr.scc && sr.scc < ni)
            in_shell_ret[sr.scc] = 1;
        for (const auto& [reg, v] : sr.regs)
            if (v && v < ni)
                in_shell_ret[v] = 1;
    }
    auto add_uses = [&](ValueId uid, const IrInst& u) {
        if (u.op == Op::Phi) {
            for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                if (u.extra[k] && u.extra[k] < ni)
                    users[u.extra[k]].push_back(uid);
            return;
        }
        for (ValueId a : u.args)
            if (a && a < ni)
                users[a].push_back(uid);
        for (ValueId a : u.extra)
            if (a && a < ni)
                users[a].push_back(uid);
    };
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead))
                add_uses(pid, m.insts[pid]);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                add_uses(id, m.insts[id]);
        if (B.term && !(m.insts[B.term].flags & IF_Dead))
            add_uses(B.term, m.insts[B.term]);
    }

    auto only_f32_arith = [&](ValueId root) -> bool {
        std::unordered_set<ValueId> vis;
        std::vector<ValueId> stk{root};
        bool has_f32 = false;
        while (!stk.empty()) {
            const ValueId cur = stk.back();
            stk.pop_back();
            if (!vis.insert(cur).second)
                continue;
            if (cur >= ni || in_shell_ret[cur] || users[cur].empty())
                return false;
            const Ty cur_ty = m.insts[cur].ty;
            for (ValueId u : users[cur]) {
                const IrInst& ui = m.insts[u];
                if (is_f32_arith_consumer(ui.op)) {
                    has_f32 = true;
                } else if (ui.op == Op::Bitcast && ui.ty == Ty::F32 && cur_ty == Ty::U32) {
                    stk.push_back(u);
                } else if ((ui.op == Op::Select || ui.op == Op::LaneSelect) && (ui.ty == Ty::F32 || ui.ty == Ty::U32)) {
                    if (ui.args[0] == cur)
                        return false;
                    stk.push_back(u);
                } else if ((ui.op == Op::Phi || ui.op == Op::Copy) && (ui.ty == Ty::F32 || ui.ty == Ty::U32)) {
                    stk.push_back(u);
                } else {
                    return false;
                }
            }
        }
        return has_f32;
    };

    std::vector<uint8_t> convert(ni, 0);
    bool any = false;
    for (ValueId id : cands) {
        if (only_f32_arith(id)) {
            convert[id] = 1;
            any = true;
        }
    }
    if (!any)
        return false;

    std::vector<ValueId> rep(ni, 0);
    auto resolve_r = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
            v = rep[v];
        return v;
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        bool blk_changed = false;
        for (ValueId id : B.body)
            if (id < ni && convert[id]) {
                blk_changed = true;
                break;
            }
        if (!blk_changed)
            continue;
        std::vector<ValueId> new_body;
        new_body.reserve(B.body.size() + 8);
        for (ValueId id : B.body) {
            if (id >= ni || !convert[id]) {
                new_body.push_back(id);
                continue;
            }
            const IrInst orig = m.insts[id];
            const bool is_abs = (orig.op == Op::IAnd);
            uint32_t c0 = 0;
            const ValueId src = resolve_r((m.is_const32(orig.args[0], c0) && c0 == (is_abs ? 0x7fffffffu : 0x80000000u))
                                              ? orig.args[1]
                                              : orig.args[0]);

            // Obtain F32 view `fx` of `src` (reuse directly if `src` is Bitcast(U32, f32)).
            ValueId fx = 0;
            if (src < m.insts.size() && m.insts[src].op == Op::Bitcast && m.insts[src].args[0]) {
                const ValueId cand_fx = resolve_r(m.insts[src].args[0]);
                if (cand_fx < m.insts.size() && !(m.insts[cand_fx].flags & IF_Dead) && m.insts[cand_fx].ty == Ty::F32)
                    fx = cand_fx;
            }
            if (!fx) {
                IrInst bc;
                bc.op = Op::Bitcast;
                bc.ty = Ty::F32;
                bc.scope = orig.scope;
                bc.block = b;
                bc.orig_pc = orig.orig_pc;
                bc.args[0] = src;
                fx = ValueId(m.insts.size());
                m.insts.push_back(std::move(bc));
                new_body.push_back(fx);
            }

            // Build FAbs/FNeg `fv` with immediate double-neg/abs collapse.
            ValueId fv = 0;
            if (is_abs && fx < m.insts.size() && m.insts[fx].op == Op::FAbs) {
                fv = fx;
            } else if (is_abs && fx < m.insts.size() && m.insts[fx].op == Op::FNeg && m.insts[fx].args[0]) {
                IrInst fa;
                fa.op = Op::FAbs;
                fa.ty = Ty::F32;
                fa.scope = orig.scope;
                fa.block = b;
                fa.orig_pc = orig.orig_pc;
                fa.args[0] = m.insts[fx].args[0];
                fv = ValueId(m.insts.size());
                m.insts.push_back(std::move(fa));
                new_body.push_back(fv);
            } else if (!is_abs && fx < m.insts.size() && m.insts[fx].op == Op::FNeg && m.insts[fx].args[0]) {
                fv = m.insts[fx].args[0];
            } else {
                IrInst fn;
                fn.op = is_abs ? Op::FAbs : Op::FNeg;
                fn.ty = Ty::F32;
                fn.scope = orig.scope;
                fn.block = b;
                fn.orig_pc = orig.orig_pc;
                fn.args[0] = fx;
                fv = ValueId(m.insts.size());
                m.insts.push_back(std::move(fn));
                new_body.push_back(fv);
            }

            // Rewrite `id` in-place to Bitcast(U32, fv) so U32 Select/LaneSelect/Phi users stay well-typed,
            // and bypass every direct Bitcast(F32, id) user directly to `fv`.
            bool all_users_bc = true;
            for (ValueId u : users[id]) {
                if (m.insts[u].op == Op::Bitcast && m.insts[u].ty == Ty::F32) {
                    rep[u] = fv;
                    m.insts[u].flags |= IF_Dead;
                } else {
                    all_users_bc = false;
                }
            }
            m.insts[id].op = Op::Bitcast;
            m.insts[id].ty = Ty::U32;
            m.insts[id].args[0] = fv;
            m.insts[id].args[1] = 0;
            if (all_users_bc)
                m.insts[id].flags |= IF_Dead;
            new_body.push_back(id);
        }
        B.body = std::move(new_body);
    }

    if (rep.size() < m.insts.size())
        rep.resize(m.insts.size(), 0);
    rewrite_mask_uses(m, rep);
    return true;
}

} // namespace xlat::ir
