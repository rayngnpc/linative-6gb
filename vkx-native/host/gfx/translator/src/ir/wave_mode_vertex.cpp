// The wave-mode rule of the vertex-launched stages (vertex, export-vertex, geometry): owner e-int. The dispatcher,
// liveness and the general rule are wave_mode.cpp's (ir).
#include "ir_eval.h"
#include "lane_form.h"
#include "mem_slots.h"
#include "trace.h"
#include "wave_mode.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>

namespace xlat::ir {

namespace {

// Whether a value is the same in every lane of the console wave whose bit of the launch exec is set (every lane of a
// vertex-launched draw: each invocation is a launched lane). Shown, in code, for:
// - constants, launch values the lifter scopes to the wave or wider, a scalar (a scalar load's words, a first-lane
//   read);
// - pure arithmetic and logic of such values, and the words of a pure multi-result op (an add with carry);
// - a write under the launch exec (LaneSelect on its own bit): in a launched lane, the new value; under an exec whose
//   own bit is shown, the same side in every lane;
// - a lane mask's own bit, followed through the mask algebra: the launch exec's own bit is set in every such lane;
//   and "any lane on" of such a mask, which is that bit (the invocation is itself a launched lane);
// - a vector load's words when its address, descriptor and offsets are such values and the program stores nothing
//   (every lane reads the same unchanged words);
// - a Phi of such values whose block is reached only through branches on such conditions: every branch from the
//   block's immediate dominator to it (no lane takes another way).
// Anything else is not shown.
// A load no store of the program changes: a buffer load through a root SRV, or a buffer or image load through one SRV
// or CBV slot of a table (mem_slots.h; the slot by the origins pass's facts, so only when it ran). D3D12's resource
// states keep a resource bound readable out of every unordered-access binding of the draw.
bool load_unchanged(const IrModule& ir, ValueId load) {
    return load_reads_readonly_slot(ir, load);
}

struct LaunchUniform {
    const IrModule& ir;
    std::vector<int8_t> memo;
    std::vector<BlockId> idom;
    int stores = -1;

    explicit LaunchUniform(const IrModule& m) : ir(m), memo(m.insts.size(), -1) {}

    bool store_free() {
        if (stores < 0) {
            stores = 0;
            for (size_t v = 1; v < ir.insts.size() && !stores; v++)
                switch (ir.insts[v].op) {
                case Op::BufStore:
                case Op::BufStoreFmt:
                case Op::BufAtomic:
                case Op::GlobalStore:
                case Op::GlobalAtomic:
                case Op::ImgStore:
                case Op::ImgAtomic:
                case Op::LdsWrite:
                case Op::LdsAtomic:
                    stores = (ir.insts[v].flags & IF_Dead) ? 0 : 1;
                    break;
                default:
                    break;
                }
        }
        return stores == 0;
    }

    // Immediate dominators (Cooper, Harvey and Kennedy) over the reverse post-order.
    void dominators() {
        const size_t nb = ir.blocks.size();
        idom.assign(nb, BlockId(~0u));
        std::vector<uint32_t> order(nb, ~0u);
        for (size_t k = 0; k < ir.rpo.size(); k++)
            order[ir.rpo[k]] = uint32_t(k);
        if (ir.rpo.empty())
            return;
        idom[ir.rpo[0]] = ir.rpo[0];
        auto meet = [&](BlockId a, BlockId b) {
            while (a != b) {
                while (order[a] > order[b])
                    a = idom[a];
                while (order[b] > order[a])
                    b = idom[b];
            }
            return a;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t k = 1; k < ir.rpo.size(); k++) {
                const BlockId b = ir.rpo[k];
                BlockId d = BlockId(~0u);
                for (BlockId p : ir.blocks[b].preds)
                    if (p < nb && idom[p] != BlockId(~0u) && order[p] != ~0u)
                        d = d == BlockId(~0u) ? p : meet(p, d);
                if (d != idom[b]) {
                    idom[b] = d;
                    changed = true;
                }
            }
        }
    }

    // Every conditional branch between block b's immediate dominator and b decides on a shown value.
    bool reached_uniformly(BlockId b, int depth) {
        if (idom.empty())
            dominators();
        const BlockId d = idom[b];
        if (d == BlockId(~0u))
            return false;
        std::vector<uint8_t> seen(ir.blocks.size(), 0);
        std::vector<BlockId> work(ir.blocks[b].preds.begin(), ir.blocks[b].preds.end());
        while (!work.empty()) {
            const BlockId x = work.back();
            work.pop_back();
            if (x >= seen.size() || seen[x])
                continue;
            seen[x] = 1;
            const IrInst& t = ir.insts[ir.blocks[x].term];
            if (t.op == Op::CondBranch && !shown(t.args[0], depth + 1))
                return false;
            if (x != d)
                for (BlockId p : ir.blocks[x].preds)
                    work.push_back(p);
        }
        return true;
    }

    // The same in every launched lane whose own bit of exec `e` is set: a write under `e` carries its new value there,
    // and a vector load under `e` reads the same words in every lane that loads; else shown() for all lanes.
    std::vector<int8_t> memo_e;
    ValueId memo_e_for = 0;
    bool shown_under(ValueId v, ValueId e, int depth = 0) {
        if (!v || v >= ir.insts.size() || depth > 96)
            return false;
        if (shown(v))
            return true;
        if (memo_e_for != e) {
            memo_e.assign(ir.insts.size(), -1);
            memo_e_for = e;
        }
        if (memo_e[v] >= 0)
            return memo_e[v] != 0;
        memo_e[v] = 0;
        const IrInst& i = ir.insts[v];
        auto bit_of_e = [&](ValueId c) { return true_under(c, e); };
        bool u = false;
        switch (i.op) {
        case Op::LaneSelect:
            u = bit_of_e(i.args[0])
                    ? shown_under(i.args[1], e, depth + 1)
                    : shown(i.args[0]) && shown_under(i.args[1], e, depth + 1) && shown_under(i.args[2], e, depth + 1);
            break;
        case Op::Extract: {
            const IrInst& t = ir.insts[i.args[0]];
            if (t.op == Op::BufLoad || t.op == Op::BufLoadFmt || t.op == Op::GlobalLoad || t.op == Op::ImgLoad) {
                // The old destination word (BufLoadFmt's extra[4], ImgLoad's last) reaches a lane only where it does
                // not load, or where a 16-bit format keeps half of it: not read when the load's exec is true in every
                // lane of e and the format is not d16.
                const ValueId exec_op = t.op == Op::ImgLoad      ? t.args[0]
                                        : t.op == Op::GlobalLoad ? (t.extra.empty() ? 0 : t.extra[0])
                                                                 : (t.extra.size() > 3 ? t.extra[3] : 0);
                const bool loads_in_e = exec_op && bit_of_e(exec_op) && !(t.flags & IF_D16);
                const ValueId old = t.op == Op::BufLoadFmt ? (t.extra.size() > 4 ? t.extra[4] : 0)
                                    : t.op == Op::ImgLoad  ? (t.extra.empty() ? 0 : t.extra.back())
                                                           : 0;
                u = store_free() || load_unchanged(ir, i.args[0]);
                for (ValueId a : t.args) // V-1.1: an operand written under e (an index moved from a scalar) too
                    u = u && (!a || bit_of_e(a) || shown_under(a, e, depth + 1));
                for (ValueId a : t.extra)
                    u = u && ((loads_in_e && a == old) || bit_of_e(a) || shown_under(a, e, depth + 1));
            } else {
                u = shown_under(i.args[0], e, depth + 1) &&
                    (t.op == Op::IAddCarry || t.op == Op::ISubBorrow || t.op == Op::IAddCoCi || t.op == Op::ISubCoCi ||
                     t.op == Op::IMad64U32);
            }
            break;
        }
        case Op::IAddCarry:
        case Op::ISubBorrow:
        case Op::IAddCoCi:
        case Op::ISubCoCi:
        case Op::IMad64U32:
            u = true;
            for (ValueId a : i.args)
                u = u && (!a || shown_under(a, e, depth + 1));
            break;
        // V-1.2: a lane mask's own bit, the same in every lane of e
        case Op::MaskLaneBit:
            u = mask_under(i.args[0], e, depth + 1);
            break;
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::LNot:
            u = true;
            for (ValueId a : i.args)
                u = u && (!a || bit_of_e(a) || shown_under(a, e, depth + 1));
            break;
        default: {
            const bool pure = (i.op >= Op::IAdd && i.op <= Op::ICmp16) ||
                              (i.op >= Op::FAdd && i.op <= Op::CvtPkU8F32) || i.op == Op::Copy || i.op == Op::Bitcast ||
                              i.op == Op::Select || i.op == Op::Pack64 || i.op == Op::Lo32 || i.op == Op::Hi32;
            u = pure && i.extra.empty();
            for (ValueId a : i.args) // a boolean true in every lane of e is the same in every lane of it
                u = u && (!a || (ir.insts[a].ty == Ty::B1 && bit_of_e(a)) || shown_under(a, e, depth + 1));
            break;
        }
        }
        memo_e[v] = u ? 1 : 0;
        return u;
    }

    // Lanes of mask m lie within mask `sup` (every lane with m's bit has sup's): m is sup, or made from it by and,
    // and-not, a ballot of a boolean that implies sup's bit, or a select of two such.
    bool subset(ValueId m, ValueId sup, int depth = 0) {
        if (!m || depth > 64)
            return false;
        if (m == sup)
            return true;
        const IrInst& i = ir.insts[m];
        switch (i.op) {
        case Op::MaskAnd:
            return subset(i.args[0], sup, depth + 1) || subset(i.args[1], sup, depth + 1);
        case Op::MaskAndN2:
            return subset(i.args[0], sup, depth + 1);
        case Op::MaskSelect:
            return subset(i.args[1], sup, depth + 1) && subset(i.args[2], sup, depth + 1);
        case Op::MaskFromLane:
            return implies(i.args[0], sup, depth + 1);
        case Op::MaskConst:
            return i.imm == 0;
        default:
            return false;
        }
    }
    // Boolean c true implies sup's bit in the lane.
    bool implies(ValueId c, ValueId sup, int depth = 0) {
        if (!c || depth > 64)
            return false;
        const IrInst& i = ir.insts[c];
        const IrInst& s = ir.insts[sup];
        if (s.op == Op::MaskFromLane && s.args[0] == c)
            return true;
        if (i.op == Op::MaskLaneBit)
            return subset(i.args[0], sup, depth + 1);
        if (i.op == Op::LAnd)
            return implies(i.args[0], sup, depth + 1) || implies(i.args[1], sup, depth + 1);
        if (i.op == Op::ConstBool)
            return i.imm == 0;
        return false;
    }
    // Boolean c is true in every lane of mask e (the lane's bit of e implies c): c is the bit of a mask e lies within,
    // or a conjunct of the boolean e was balloted from (V-1.3: a write under e1 read under e2 within e1).
    bool true_under(ValueId c, ValueId e, int depth = 0) {
        if (!c || depth > 64)
            return false;
        const IrInst& i = ir.insts[c];
        if (i.op == Op::MaskLaneBit && subset(e, i.args[0]))
            return true;
        if (i.op == Op::ConstBool)
            return i.imm != 0;
        const IrInst& ei = ir.insts[e];
        if (ei.op == Op::MaskFromLane) {
            std::vector<ValueId> conj{ei.args[0]};
            while (!conj.empty()) {
                const ValueId b = conj.back();
                conj.pop_back();
                if (b == c)
                    return true;
                if (b && ir.insts[b].op == Op::LAnd) {
                    conj.push_back(ir.insts[b].args[0]);
                    conj.push_back(ir.insts[b].args[1]);
                }
            }
        }
        // the masks pass's forms (pass.h): a boolean built in parallel to e's mask algebra, or to a conjunct of it
        if (implied_by_mask(c, e, depth + 1))
            return true;
        if (i.op == Op::LAnd)
            return true_under(i.args[0], e, depth + 1) && true_under(i.args[1], e, depth + 1);
        if (i.op == Op::LOr)
            return true_under(i.args[0], e, depth + 1) || true_under(i.args[1], e, depth + 1);
        return false;
    }
    // c equals the own bit of mask m, structurally: m's lane bit, the boolean m was balloted from, or the same algebra
    // on both sides (and/land, or/lor, xor/lxor, not/lnot, constants, the launch exec's bit being true).
    bool bit_equal(ValueId c, ValueId m, int depth = 0) {
        if (!c || !m || depth > 48)
            return false;
        const IrInst& b = ir.insts[c];
        const IrInst& k = ir.insts[m];
        if (b.op == Op::MaskLaneBit && b.args[0] == m)
            return true;
        if (k.op == Op::MaskFromLane && k.args[0] == c)
            return true;
        if (b.op == Op::ConstBool)
            return (k.op == Op::MaskConst && (k.imm != 0) == (b.imm != 0)) || (b.imm && m == ir.v_exec_init);
        auto pair = [&](Op bo, Op mo) {
            if (b.op != bo || k.op != mo)
                return false;
            return (bit_equal(b.args[0], k.args[0], depth + 1) && bit_equal(b.args[1], k.args[1], depth + 1)) ||
                   (bit_equal(b.args[0], k.args[1], depth + 1) && bit_equal(b.args[1], k.args[0], depth + 1));
        };
        if (pair(Op::LAnd, Op::MaskAnd) || pair(Op::LOr, Op::MaskOr) || pair(Op::LXor, Op::MaskXor))
            return true;
        if (b.op == Op::LNot && k.op == Op::MaskNot)
            return bit_equal(b.args[0], k.args[0], depth + 1);
        if (b.op == Op::Select && k.op == Op::MaskSelect)
            return b.args[0] == k.args[0] && bit_equal(b.args[1], k.args[1], depth + 1) &&
                   bit_equal(b.args[2], k.args[2], depth + 1);
        if (b.op == Op::Phi && k.op == Op::Phi && b.block == k.block && b.extra.size() == k.extra.size()) {
            // the masks pass's clone of a mask Phi (pass.h): the same incoming edges, each value the other's bit
            for (size_t j = 0; j + 1 < b.extra.size(); j += 2)
                if (b.extra[j + 1] != k.extra[j + 1] || !bit_equal(b.extra[j], k.extra[j], depth + 1))
                    return false;
            return true;
        }
        return false;
    }
    // e's own bit implies c: c is the bit of e or of a conjunct of e (and, and-not's first operand).
    bool implied_by_mask(ValueId c, ValueId m, int depth = 0) {
        if (!m || depth > 48)
            return false;
        if (bit_equal(c, m))
            return true;
        const IrInst& k = ir.insts[m];
        if (k.op == Op::MaskAnd)
            return implied_by_mask(c, k.args[0], depth + 1) || implied_by_mask(c, k.args[1], depth + 1);
        if (k.op == Op::MaskAndN2)
            return implied_by_mask(c, k.args[0], depth + 1);
        return false;
    }
    // A lane mask's own bit is the same in every lane of e: a mask e lies within (its bit is 1 there), and what a
    // select on a value shown under e, and, or and and-not make of such masks; else one shown for all lanes.
    bool mask_under(ValueId m, ValueId e, int depth) {
        if (!m || depth > 96)
            return false;
        if (subset(e, m) || shown(m))
            return true;
        const IrInst& i = ir.insts[m];
        switch (i.op) {
        case Op::MaskConst:
            return true;
        case Op::MaskSelect:
            return (true_under(i.args[0], e) || shown_under(i.args[0], e, depth + 1)) &&
                   mask_under(i.args[1], e, depth + 1) && mask_under(i.args[2], e, depth + 1);
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
            return mask_under(i.args[0], e, depth + 1) && mask_under(i.args[1], e, depth + 1);
        case Op::MaskFromLane:
            return true_under(i.args[0], e) || shown_under(i.args[0], e, depth + 1);
        default:
            return false;
        }
    }

    // An invocation reaches block b only with its own bit of exec `e` set: a dominator of b branches on "any lane of
    // e is on" (the one-invocation form takes it on its own bit), and b lies on that branch's true side.
    bool reached_only_with(BlockId b, ValueId e) {
        if (idom.empty())
            dominators();
        auto dominates = [&](BlockId a, BlockId x) {
            for (int n = 0; n < 4096 && x != BlockId(~0u); n++) {
                if (x == a)
                    return true;
                if (idom[x] == x)
                    return false;
                x = idom[x];
            }
            return false;
        };
        for (BlockId d = idom[b]; d != BlockId(~0u); d = idom[d]) {
            const IrInst& t = ir.insts[ir.blocks[d].term];
            if (t.op == Op::CondBranch) {
                const IrInst* c = &ir.insts[t.args[0]];
                bool negated = false;
                if (c->op == Op::LNot) {
                    negated = true;
                    c = &ir.insts[c->args[0]];
                }
                // the invocation's own bit of e, in each of its forms: any lane of e (the one-invocation form takes
                // it on its own bit), e's lane bit, or the boolean e was balloted from (after the masks pass cancels)
                const IrInst& ei = ir.insts[e];
                const bool own_bit = (c->op == Op::MaskAny && c->args[0] == e) ||
                                     bit_equal(ValueId(c - ir.insts.data()), e) ||
                                     (c->op == Op::MaskLaneBit && c->args[0] == e) ||
                                     (ei.op == Op::MaskFromLane && ei.args[0] == ValueId(c - ir.insts.data()));
                if (own_bit) {
                    const BlockId on = negated ? cbranch_fall(t.imm) : cbranch_taken(t.imm);
                    const BlockId off = negated ? cbranch_taken(t.imm) : cbranch_fall(t.imm);
                    if (on != off && ir.blocks[on].preds.size() == 1 &&
                        dominates(on, b)) // V-2: the edge is the only way in
                        return true;
                }
            }
            if (idom[d] == d)
                break;
        }
        return false;
    }

    // A mask with no bit in a lane the draw did not launch: the launch exec, a compare's ballot under it (a compare
    // writes 0 in a lane off), and what and, and-not, or and select make of such masks. Not a complement (V-6).
    bool within_launch(ValueId m, int depth = 0) {
        if (!m || m >= ir.insts.size() || depth > 64)
            return false;
        const IrInst& i = ir.insts[m];
        auto b1_within = [&](ValueId c, auto& self, int d) -> bool { // a boolean false in every lane off
            if (!c || d > 64)
                return false;
            const IrInst& x = ir.insts[c];
            if (x.op == Op::MaskLaneBit)
                return within_launch(x.args[0], d + 1);
            if (x.op == Op::LAnd)
                return self(x.args[0], self, d + 1) || self(x.args[1], self, d + 1);
            if (x.op == Op::ConstBool)
                return x.imm == 0;
            return false;
        };
        switch (i.op) {
        case Op::MaskEntry:
            return m == ir.v_exec_init;
        case Op::MaskConst:
            return i.imm == 0;
        case Op::MaskAnd:
            return within_launch(i.args[0], depth + 1) || within_launch(i.args[1], depth + 1);
        case Op::MaskAndN2:
            return within_launch(i.args[0], depth + 1);
        case Op::MaskOr:
        case Op::MaskXor:
            return within_launch(i.args[0], depth + 1) && within_launch(i.args[1], depth + 1);
        case Op::MaskSelect:
            return within_launch(i.args[1], depth + 1) && within_launch(i.args[2], depth + 1);
        case Op::MaskFromLane:
            return b1_within(i.args[0], b1_within, depth + 1);
        default:
            return false;
        }
    }

    bool shown(ValueId v, int depth = 0) {
        if (!v || v >= ir.insts.size())
            return false;
        if (memo[v] >= 0)
            return memo[v] != 0;
        if (depth > 96)
            return false;
        memo[v] = 0; // a cycle through a Phi is not shown by itself
        const IrInst& i = ir.insts[v];
        bool u = false;
        auto all = [&](std::initializer_list<ValueId> xs) {
            for (ValueId a : xs)
                if (a && !shown(a, depth + 1))
                    return false;
            return true;
        };
        auto args = [&] { return all({i.args[0], i.args[1], i.args[2], i.args[3]}); };
        switch (i.op) {
        case Op::Const32:
        case Op::Const64:
        case Op::ConstBool:
        case Op::MaskConst:
            u = true;
            break;
        case Op::Entry:
            u = i.scope >= Scope::ConsoleWave;
            break;
        case Op::MaskEntry: // its own bit is set in every launched lane
            u = v == ir.v_exec_init;
            break;
        case Op::ReadFirstLane:
            u = true; // a scalar: the wave's
            break;
        case Op::Extract: {
            const IrInst& t = ir.insts[i.args[0]];
            switch (t.op) {
            case Op::SLoad:
            case Op::SBufferLoad:
            case Op::UboLoad: // a scalar load's words are the wave's
                u = true;
                break;
            case Op::IAddCarry:
            case Op::ISubBorrow:
            case Op::IAddCoCi:
            case Op::ISubCoCi:
            case Op::IMad64U32:
                u = shown(i.args[0], depth + 1);
                break;
            case Op::BufLoad:
            case Op::BufLoadFmt:
            case Op::GlobalLoad:
            case Op::ImgLoad: {
                // the same unchanged words in every lane: the operands shown, the exec operand aside
                u = (store_free() || load_unchanged(ir, i.args[0])) && shown(i.args[0], depth + 1);
                break;
            }
            default:
                break;
            }
            break;
        }
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad: {
            u = args(); // the exec operand too: the lanes all load or none does
            for (size_t k = 0; u && k < i.extra.size(); k++)
                u = shown(i.extra[k], depth + 1);
            break;
        }
        case Op::IAddCarry:
        case Op::ISubBorrow:
        case Op::IAddCoCi:
        case Op::ISubCoCi:
        case Op::IMad64U32:
            u = args();
            break;
        case Op::LaneSelect: { // a write under the launch exec: in a launched lane, the new value; under an exec whose
                               // own bit is shown, every lane takes the same side
            const IrInst& e = ir.insts[i.args[0]];
            if ((e.op == Op::MaskLaneBit && e.args[0] == ir.v_exec_init) || (e.op == Op::ConstBool && e.imm))
                u = shown(i.args[1], depth + 1);
            else
                u = args();
            break;
        }
        // a lane mask's own bit, through the mask algebra
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::MaskSelect:
            u = args();
            break;
        case Op::Phi: {
            u = !i.extra.empty();
            for (size_t k = 0; u && k < i.extra.size(); k += 2)
                u = shown(i.extra[k], depth + 1);
            u = u && reached_uniformly(i.block, depth);
            break;
        }
        case Op::MaskAny: // a mask whose own bit is the same in every launched lane, and that has no bit in a lane
                          // never launched (V-6): any lane on is that bit
            u = shown(i.args[0], depth + 1) && within_launch(i.args[0]);
            break;
        case Op::Undef:
            break;
        default: {
            // pure arithmetic and logic of the wave's values (no memory, no lane, no launch per lane)
            const bool pure = (i.op >= Op::IAdd && i.op <= Op::ICmp16) ||
                              (i.op >= Op::FAdd && i.op <= Op::CvtPkU8F32) || i.op == Op::Copy || i.op == Op::Bitcast ||
                              i.op == Op::Select || i.op == Op::LNot || i.op == Op::LAnd || i.op == Op::LOr ||
                              i.op == Op::LXor || i.op == Op::Pack64 || i.op == Op::Lo32 || i.op == Op::Hi32;
            u = pure && i.extra.empty() && args();
            break;
        }
        }
        memo[v] = u ? 1 : 0;
        return u;
    }

    // --- A lane mask read as data that no invocation can reach (today's mask_read_ruled_out, register_pass.cpp) ---
    //
    // The compiler's dead-mask join: one arm of a branch leaves an old lane mask in a register while the other writes
    // data, and a guard register records which (0 on the mask arm); after the join, a branch on the guard skips every
    // read of the register when the guard is 0. In the form: a Phi takes the mask's MaskLo/MaskHi on an edge, and the
    // join block's own branch, evaluated with the join's Phis taking that edge's values, is known in this invocation
    // and steers away from every block that reads the Phi. Evaluated per invocation, as the one-invocation form
    // branches: on its own bit of a mask, the launch exec's own bit being set (every invocation is a launched lane).
    // Today's concluded "no path reaches the read with a mask" from a scan of the machine code that took a nonzero
    // exec for a lane-wide branch; here the branch is the invocation's own and its value is computed, not assumed.

    // The value of v in an invocation that reaches block `join` from `pred`, when it is known: 32-bit words, and 0/1
    // for booleans and for a lane mask's own bit. The join's Phis take the edge's values; anything else not computable
    // is unknown.
    using PhiEnv = std::unordered_map<ValueId, ValueId>; // a Phi met on the path: the value it took on its edge
    // A world of the walk: booleans (or a mask's own bit) it has split on, each 0 or 1 for the whole invocation.
    const std::unordered_map<ValueId, uint32_t>* fixed_ = nullptr;
    bool edge_eval(ValueId v, const PhiEnv& env, uint32_t& r, int depth = 0) {
        if (!v || v >= ir.insts.size() || depth > 64)
            return false;
        if (fixed_) {
            const auto f = fixed_->find(v);
            if (f != fixed_->end())
                return r = f->second, true;
        }
        const IrInst& i = ir.insts[v];
        auto ev = [&](ValueId a, uint32_t& x) { return edge_eval(a, env, x, depth + 1); };
        uint32_t a = 0, b = 0, c = 0;
        switch (i.op) {
        case Op::Const32:
        case Op::ConstBool:
            r = uint32_t(i.imm);
            return true;
        case Op::MaskConst:
            r = i.imm ? 1u : 0u;
            return true;
        case Op::MaskEntry:
            if (v != ir.v_exec_init)
                return false;
            r = 1; // its own bit: every invocation is a launched lane
            return true;
        case Op::Phi: {
            const auto it = env.find(v);
            return it != env.end() && ev(it->second, r);
        }
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::MaskAny:
        case Op::Copy:
            return ev(i.args[0], r); // a mask's own bit; any lane on is the invocation's own bit in this form
        case Op::Bitcast:            // a 32-bit word's bits, whatever its type
            return (i.ty == Ty::U32 || i.ty == Ty::F32) && ev(i.args[0], r);
        case Op::LNot:
        case Op::MaskNot:
            if (!ev(i.args[0], a))
                return false;
            r = a ? 0u : 1u;
            return true;
        case Op::LAnd:
        case Op::MaskAnd:
            if (ev(i.args[0], a) && !a)
                return r = 0, true;
            if (ev(i.args[1], b) && !b)
                return r = 0, true;
            if (!ev(i.args[0], a) || !ev(i.args[1], b))
                return false;
            return r = 1, true;
        case Op::LOr:
        case Op::MaskOr:
            if (ev(i.args[0], a) && a)
                return r = 1, true;
            if (ev(i.args[1], b) && b)
                return r = 1, true;
            if (!ev(i.args[0], a) || !ev(i.args[1], b))
                return false;
            return r = 0, true;
        case Op::LXor:
        case Op::MaskXor:
            if (!ev(i.args[0], a) || !ev(i.args[1], b))
                return false;
            return r = (a != 0) != (b != 0), true;
        case Op::MaskAndN2:
            if (ev(i.args[0], a) && !a)
                return r = 0, true;
            if (ev(i.args[1], b) && b)
                return r = 0, true;
            if (!ev(i.args[0], a) || !ev(i.args[1], b))
                return false;
            return r = 1, true;
        case Op::Select:
        case Op::MaskSelect:
        case Op::LaneSelect:
            if (!ev(i.args[0], c))
                return false;
            return ev(c ? i.args[1] : i.args[2], r);
        case Op::ICmp:
            if (!ev(i.args[0], a) || !ev(i.args[1], b))
                return false;
            return r = eval_icmp(i.sub, a, b, false) ? 1u : 0u, true;
        default: {
            if (i.ty != Ty::U32 || !i.extra.empty())
                return false;
            uint32_t x[4] = {};
            for (int k = 0; k < 4; k++)
                if (i.args[k] && !ev(i.args[k], x[k]))
                    return false;
            return eval_u32(i.op, x, r);
        }
        }
    }

    // Whether no invocation reads the mask word `m` (a MaskLo/MaskHi), by following an invocation's path from m's
    // block: the Phis it meets take their incoming edge's values (a value holding m makes the Phi hold it), every
    // branch is evaluated with those values (both sides followed where it is not known), and no instruction on the path
    // but a Phi reads a value holding m. A block met twice on a path, or a walk past its budget, is not shown. The
    // compiler's dead-mask join (2270: one join, the guard a Phi of the join) and its form across two joins (10890,
    // 10894: the word and its guard carried through a second join first) both fall out.
    bool mask_read_ruled_out(ValueId m) {
        const IrInst& def = ir.insts[m];
        const size_t nb = ir.blocks.size();
        // users, and the blocks each block reaches, to stop a path once nothing holding m can be read on it
        std::vector<std::vector<ValueId>> users(ir.insts.size());
        for (size_t v = 1; v < ir.insts.size(); v++) {
            const IrInst& u = ir.insts[v];
            if (u.flags & IF_Dead)
                continue;
            auto add = [&](ValueId a) {
                if (a && a < users.size())
                    users[a].push_back(ValueId(v));
            };
            if (u.op == Op::Phi)
                for (size_t k = 0; k < u.extra.size(); k += 2)
                    add(u.extra[k]);
            else {
                for (ValueId a : u.args)
                    add(a);
                for (ValueId a : u.extra)
                    add(a);
            }
        }
        for (ValueId u : users[m]) // read in its own block, after it
            if (ir.insts[u].op != Op::Phi && ir.insts[u].block == def.block)
                return false;
        std::vector<std::vector<uint8_t>> reach(nb, std::vector<uint8_t>(nb, 0));
        for (size_t b = 0; b < nb; b++) {
            std::vector<BlockId> work{BlockId(b)};
            while (!work.empty()) {
                const BlockId x = work.back();
                work.pop_back();
                for (BlockId s : ir.blocks[x].succs)
                    if (s < nb && !reach[b][s]) {
                        reach[b][s] = 1;
                        work.push_back(s);
                    }
            }
        }
        struct Path {
            BlockId at, from;
            PhiEnv env;
            std::vector<ValueId> holds;                  // the values holding m, or made from a read of it
            std::vector<uint8_t> visited;                // the blocks on this path
            std::unordered_map<ValueId, uint32_t> fixed; // the world: booleans split on
            BlockId join = BlockId(~0u);                 // inside a branch on a value made from the read: its join
            std::vector<uint8_t> region;                 // and the blocks from the branch to it
        };
        int budget = 20000;
        std::vector<Path> work;
        Path p0{def.block, def.block, {}, {m}, std::vector<uint8_t>(nb, 0), {}, BlockId(~0u), {}};
        // Immediate post-dominators (a branch's join), by the sets of blocks each block's paths all pass.
        std::vector<std::vector<uint8_t>> pdom(nb, std::vector<uint8_t>(nb, 1));
        for (size_t b = 0; b < nb; b++)
            if (ir.blocks[b].succs.empty()) {
                pdom[b].assign(nb, 0);
                pdom[b][b] = 1;
            }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t k = ir.rpo.size(); k-- > 0;) {
                const BlockId b = ir.rpo[k];
                if (ir.blocks[b].succs.empty())
                    continue;
                std::vector<uint8_t> n(nb, 1);
                for (BlockId s : ir.blocks[b].succs)
                    for (size_t x = 0; x < nb; x++)
                        n[x] &= pdom[s][x];
                n[b] = 1;
                if (n != pdom[b]) {
                    pdom[b].swap(n);
                    changed = true;
                }
            }
        }
        auto ipdom = [&](BlockId b) { // the post-dominator of b nearest it: post-dominated by every other one
            BlockId best = BlockId(~0u);
            for (size_t x = 0; x < nb; x++)
                if (x != b && pdom[b][x] && (best == BlockId(~0u) || pdom[x][best]))
                    best = BlockId(x);
            return best;
        };
        p0.visited[def.block] = 1;
        for (BlockId s : ir.blocks[def.block].succs) {
            Path p = p0;
            p.at = s;
            work.push_back(std::move(p));
        }
        // A boolean (or mask) the condition rests on that is not known in this world and is not made by the boolean
        // and mask algebra: the walk splits on it (it is one SSA value, the same for the whole invocation).
        std::function<ValueId(ValueId, const Path&, int)> atom = [&](ValueId v, const Path& p, int depth) -> ValueId {
            uint32_t r = 0;
            if (!v || depth > 32 || edge_eval(v, p.env, r))
                return 0;
            const IrInst& x = ir.insts[v];
            switch (x.op) {
            case Op::Phi: {
                const auto it = p.env.find(v);
                return it == p.env.end() ? (x.ty == Ty::B1 || x.ty == Ty::Mask ? v : 0)
                                         : atom(it->second, p, depth + 1);
            }
            case Op::LAnd:
            case Op::LOr:
            case Op::LXor:
            case Op::LNot:
            case Op::Select:
            case Op::MaskSelect:
            case Op::LaneSelect:
            case Op::MaskLaneBit:
            case Op::MaskFromLane:
            case Op::MaskAny:
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
            case Op::MaskNot:
            case Op::Copy:
                for (ValueId a : x.args)
                    if (const ValueId t = atom(a, p, depth + 1))
                        return t;
                return 0;
            default:
                return x.ty == Ty::B1 || x.ty == Ty::Mask ? v : 0;
            }
        };
        // the branch at the end of `b` in this world, and the paths it takes (splitting the world where it is not
        // known)
        std::function<void(Path&, BlockId, int)> next = [&](Path& p, BlockId b, int splits) {
            const IrBlock& B = ir.blocks[b];
            if (!B.term)
                return;
            const IrInst& t = ir.insts[B.term];
            std::vector<BlockId> succ = B.succs;
            uint32_t go = 0;
            fixed_ = &p.fixed;
            const bool known = t.op == Op::CondBranch && edge_eval(t.args[0], p.env, go);
            if (t.op == Op::CondBranch && !known && splits < 4 && p.fixed.size() < 8)
                if (const ValueId a = atom(t.args[0], p, 0)) {
                    for (uint32_t val = 0; val < 2; val++) {
                        Path q = p;
                        q.fixed[a] = val;
                        next(q, b, splits + 1);
                    }
                    fixed_ = nullptr;
                    return;
                }
            fixed_ = nullptr;
            if (known) {
                const BlockId only = go ? cbranch_taken(t.imm) : cbranch_fall(t.imm);
                succ.assign(1, only);
            }
            for (BlockId s : succ) {
                Path q = p;
                q.from = b;
                q.at = s;
                work.push_back(std::move(q));
            }
        };
        bool seen_any = false;
        while (!work.empty()) {
            if (--budget < 0)
                return false;
            Path p = std::move(work.back());
            work.pop_back();
            const BlockId b = p.at;
            if (b >= nb || ir.blocks[b].dead)
                continue;
            // can anything holding m still be read past here?
            bool live_on = false;
            for (ValueId h : p.holds)
                for (ValueId u : users[h])
                    live_on |= ir.insts[u].block == b || reach[b][ir.insts[u].block];
            if (!live_on && p.join == BlockId(~0u)) // inside a branch on the read, its effects are still to be seen
                continue;
            if (p.visited[b])
                return false; // a loop on the path
            p.visited[b] = 1;
            const IrBlock& B = ir.blocks[b];
            std::vector<ValueId> new_holds;
            const bool at_join = p.join == b;
            fixed_ = &p.fixed;
            // a value through the selects whose condition this world knows
            auto base = [&](ValueId v) {
                for (int n = 0; n < 64 && v; n++) {
                    const IrInst& x = ir.insts[v];
                    uint32_t c = 0;
                    if (x.op == Op::Copy)
                        v = x.args[0];
                    else if ((x.op == Op::Select || x.op == Op::LaneSelect || x.op == Op::MaskSelect) &&
                             edge_eval(x.args[0], p.env, c))
                        v = c ? x.args[1] : x.args[2];
                    else
                        break;
                }
                return v;
            };
            for (ValueId ph : B.phis) { // all at once, on the edge from p.from
                const IrInst& x = ir.insts[ph];
                if (x.flags & IF_Dead)
                    continue;
                ValueId same = 0;
                bool differ = false;
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                    const BlockId pred = BlockId(x.extra[k + 1]);
                    if (x.extra[k + 1] == p.from) {
                        p.env[ph] = x.extra[k];
                        if (std::find(p.holds.begin(), p.holds.end(), x.extra[k]) != p.holds.end())
                            new_holds.push_back(ph);
                    }
                    if (at_join && pred < nb && p.region[pred]) { // every edge from the branch's two sides alike
                        const ValueId v = base(x.extra[k]);
                        differ |= same && v != same;
                        same = v;
                    }
                }
                if (differ)
                    new_holds.push_back(ph); // the side the branch took on the read decides it
            }
            fixed_ = nullptr;
            if (at_join) {
                p.join = BlockId(~0u);
                p.region.clear();
            }
            for (ValueId h : new_holds)
                p.holds.push_back(h);
            seen_any = true;
            auto reads = [&](ValueId v) {
                const IrInst& x = ir.insts[v];
                if (x.flags & IF_Dead)
                    return false;
                bool r = false;
                for (ValueId a : x.args)
                    r |= a && std::find(p.holds.begin(), p.holds.end(), a) != p.holds.end();
                for (ValueId a : x.extra)
                    r |= a && std::find(p.holds.begin(), p.holds.end(), a) != p.holds.end();
                return r;
            };
            // A read of what holds m: its value is the invocation's own, not the wave's, so what is made from it is
            // followed too, and may reach nothing the lane keeps: not an export's, a store's or a ring write's data or
            // exec (unless that exec is known off in this world), not a branch. A select whose condition is known in
            // this world passes on only the side it takes.
            fixed_ = &p.fixed;
            auto holds = [&](ValueId a) { return a && std::find(p.holds.begin(), p.holds.end(), a) != p.holds.end(); };
            auto off = [&](ValueId e) {
                uint32_t r = 1;
                return e && edge_eval(e, p.env, r) && r == 0;
            };
            bool kept = false;
            for (ValueId v : B.body) {
                const IrInst& x = ir.insts[v];
                if (p.join != BlockId(~0u) && !(x.flags & IF_Dead) &&
                    (lane::has_effect(x) || x.op == Op::SendMsg || x.op == Op::LdsAtomic)) {
                    // done or not by the read's side of the branch: only where its exec is off in this world
                    const ValueId e = x.op == Op::Export ? (x.extra.empty() ? 0 : x.extra[0]) : lane::effect_exec(x);
                    if (holds(e) || !off(e))
                        kept = true;
                }
                if (!reads(v))
                    continue;
                if (x.op == Op::Select || x.op == Op::LaneSelect || x.op == Op::MaskSelect) {
                    uint32_t c = 0;
                    const bool held = holds(x.args[0]) || !edge_eval(x.args[0], p.env, c)
                                          ? holds(x.args[0]) || holds(x.args[1]) || holds(x.args[2])
                                          : holds(c ? x.args[1] : x.args[2]);
                    if (held)
                        p.holds.push_back(v);
                    continue;
                }
                if (x.ty == Ty::Void || lane::has_effect(x) || x.op == Op::SendMsg || x.op == Op::MovRelWrite ||
                    x.op == Op::LdsRead || x.op == Op::LdsAtomic) {
                    const ValueId e = x.op == Op::Export ? (x.extra.empty() ? 0 : x.extra[0]) : lane::effect_exec(x);
                    if (holds(e) || !off(e))
                        kept = true;
                    continue;
                }
                p.holds.push_back(v); // a value made from it
            }
            fixed_ = nullptr;
            if (kept)
                return false;
            if (B.term && reads(B.term)) { // a branch on it: both sides, to its join, where they must agree
                const BlockId j = ipdom(b);
                if (p.join != BlockId(~0u) || j == BlockId(~0u) || ir.insts[B.term].op != Op::CondBranch)
                    return false;
                p.join = j;
                p.region.assign(nb, 0);
                std::vector<BlockId> w2{b};
                while (!w2.empty()) {
                    const BlockId x = w2.back();
                    w2.pop_back();
                    if (x == j || p.region[x])
                        continue;
                    p.region[x] = 1;
                    for (BlockId s2 : ir.blocks[x].succs)
                        w2.push_back(s2);
                }
                for (BlockId s2 : B.succs) {
                    Path q = p;
                    q.from = b;
                    q.at = s2;
                    work.push_back(std::move(q));
                }
                continue;
            }
            next(p, b, 0);
        }
        return seen_any || users[m].empty();
    }
};

// V-5: what the export and geometry shells invent to place an invocation in the ring (shell_geometry.cpp: the state
// register, the output base, the driver record, the input vertices' offsets, and the lane index, 0) must reach nothing
// but shared-memory addresses, the message registers and (the record) the record's scalar load. A comparison made of
// them is taken as a constant only when, evaluated exactly for every console wave of n launched lanes (n 1..64: the
// stage's count field of the state register; every other bit of it unknown) and every launched lane L < n (the lane
// index of v_mbcnt from a known mask), it equals what it is in the shell (one launched lane, the shell's state). An
// export's or a store's data, a branch, any other read: refused by name.
struct RingInvariance {
    const IrModule& ir;
    const std::vector<uint8_t>& live;
    struct V {
        uint64_t v = 0, k = 0; // value and which bits are known
        ValueId sym = 0;       // a boolean not known: equal to this value the shell does not invent (negated: neg)
        bool neg = false;
    };
    static V bsym(ValueId s, bool neg) { return {0, 0, s, neg}; }
    static bool bknown(const V& x) { return x.k & 1; }
    using Lanes = std::array<V, 64>;
    std::vector<uint8_t> cone;     // depends on an invented value
    std::vector<int8_t> invariant; // per cone value: 1 the same constant in every case and in the shell
    std::vector<uint8_t> taint;    // 1: from the record pointer only; 2: from any other invented value

    RingInvariance(const IrModule& m, const std::vector<uint8_t>& l) : ir(m), live(l) {}

    static bool is_rec(const IrInst& x) {
        return x.op == Op::Entry &&
               (entry_kind(x.imm) == EntryKind::GsDriverRecLo || entry_kind(x.imm) == EntryKind::GsDriverRecHi);
    }
    static bool invented(const IrInst& x) {
        if (x.op == Op::MbcntLo || x.op == Op::MbcntHi)
            return true;
        if (x.op != Op::Entry)
            return false;
        switch (entry_kind(x.imm)) {
        case EntryKind::ExportStateReg:
        case EntryKind::GsStateReg:
        case EntryKind::GsOutBase:
        case EntryKind::GsDriverRecLo:
        case EntryKind::GsDriverRecHi:
        case EntryKind::GsVertOff01:
        case EntryKind::GsVertOff2:
            return true;
        default:
            return false;
        }
    }
    // Every value, entries first, then the blocks' Phis and bodies in reverse post-order.
    template <class F> void each(F&& f) const {
        for (ValueId v : ir.entry_values)
            f(v);
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead)
                continue;
            for (ValueId v : B.phis)
                f(v);
            for (ValueId v : B.body)
                f(v);
        }
    }
    template <class F> static void operands(const IrInst& x, F&& f) {
        if (x.op == Op::Phi) {
            for (size_t k = 0; k < x.extra.size(); k += 2)
                f(x.extra[k]);
            return;
        }
        for (ValueId a : x.args)
            if (a)
                f(a);
        for (ValueId a : x.extra)
            if (a)
                f(a);
    }
    // A shared-memory read's or write's result is the ring's data, not what placed it.
    static bool passes_on(Op op) {
        return op != Op::LdsRead && op != Op::LdsAtomic && op != Op::LdsWrite && op != Op::SendMsg;
    }

    // The value of an expression of 32-bit constants.
    bool constant(ValueId v, uint32_t& r, int depth = 0) const {
        const IrInst& x = ir.insts[v];
        if (x.op == Op::Const32) {
            r = uint32_t(x.imm);
            return true;
        }
        if (depth > 8 || x.ty != Ty::U32 || !x.extra.empty() || x.op == Op::Entry || x.op == Op::Phi)
            return false;
        uint32_t a[4] = {};
        for (int k = 0; k < 4; k++)
            if (x.args[k] && !constant(x.args[k], a[k], depth + 1))
                return false;
        return eval_u32(x.op, a, r);
    }

    static V lnot(const V& p) { return bknown(p) ? V{~p.v & 1, 1} : p.sym ? bsym(p.sym, !p.neg) : V{}; }
    static V land_or(bool is_and, const V& p, const V& q) {
        const uint64_t absorb = is_and ? 0 : 1; // and: a known 0 decides; or: a known 1
        if ((bknown(p) && (p.v & 1) == absorb) || (bknown(q) && (q.v & 1) == absorb))
            return {absorb, 1};
        if (bknown(p) && bknown(q))
            return {1 - absorb, 1};
        if (bknown(p)) // the other decides
            return q;
        if (bknown(q))
            return p;
        if (p.sym && p.sym == q.sym && p.neg == q.neg)
            return p;
        return {};
    }
    static V lxor(const V& p, const V& q) {
        if (bknown(p) && bknown(q))
            return {(p.v ^ q.v) & 1, 1};
        if (bknown(p))
            return (p.v & 1) ? lnot(q) : q;
        if (bknown(q))
            return (q.v & 1) ? lnot(p) : p;
        return {};
    }
    static V sel(const V& c, const V& t, const V& f) {
        if (bknown(c))
            return (c.v & 1) ? t : f;
        return {t.v, t.k & f.k & ~(t.v ^ f.v)}; // the bits both sides agree on
    }
    static V bsel(const V& c, const V& t, const V& f) {
        if (bknown(c))
            return (c.v & 1) ? t : f;
        if (bknown(t) && bknown(f)) {
            if ((t.v & 1) == (f.v & 1))
                return t;
            return c.sym ? bsym(c.sym, (t.v & 1) ? c.neg : !c.neg) : V{};
        }
        return {};
    }
    // A boolean outside the cone: a constant, else the same value in the console's lane and here.
    V boolean_leaf(ValueId b) const {
        const IrInst& x = ir.insts[b];
        if (x.op == Op::ConstBool)
            return {x.imm ? 1ull : 0ull, 1};
        return bsym(b, false);
    }
    // A lane's bit of mask m, through the mask's form (select, and, or, not, a ballot) where its bits are not known.
    V lane_bit(ValueId m, uint32_t L, const std::vector<Lanes>& out, const std::vector<uint8_t>& varying,
               uint64_t launch, int depth) const {
        const IrInst& x = ir.insts[m];
        if (cone[m]) {
            const V& mv = out[m][varying[m] ? L : 0];
            if (mv.k >> L & 1)
                return {mv.v >> L & 1, 1};
        } else {
            if (x.op == Op::MaskConst)
                return {x.imm >> L & 1, 1};
            if (m == ir.v_exec_init)
                return {launch >> L & 1, 1};
        }
        if (depth > 32)
            return {};
        auto lb = [&](int k) { return lane_bit(x.args[k], L, out, varying, launch, depth + 1); };
        switch (x.op) {
        case Op::MaskSelect:
            return bsel(cone[x.args[0]] ? out[x.args[0]][varying[x.args[0]] ? L : 0] : boolean_leaf(x.args[0]), lb(1),
                        lb(2));
        case Op::MaskAnd:
            return land_or(true, lb(0), lb(1));
        case Op::MaskOr:
            return land_or(false, lb(0), lb(1));
        case Op::MaskAndN2:
            return land_or(true, lb(0), lnot(lb(1)));
        case Op::MaskNot:
            return lnot(lb(0));
        case Op::MaskXor:
            return lxor(lb(0), lb(1));
        case Op::MaskFromLane: // this lane's boolean
            return cone[x.args[0]] ? out[x.args[0]][varying[x.args[0]] ? L : 0] : boolean_leaf(x.args[0]);
        default:
            return {};
        }
    }

    // One case: a wave of n launched lanes (console), or the shell's (n 1, its state fully known).
    void eval(uint32_t n, bool shell, const std::vector<ValueId>& cone_order, const std::vector<V>& non_cone,
              std::vector<Lanes>& out, std::vector<uint8_t>& varying, std::vector<uint8_t>& done) const {
        // a merged export-geometry wave enters with exec lane 0 only (q77); the program makes its own 0..n-1 from s3
        const uint64_t launch = 1;
        (void)n;
        auto known = [](const V& x, uint64_t bits) { return (x.k & bits) == bits; };
        auto get = [&](ValueId a, uint32_t L) -> V { return cone[a] ? out[a][varying[a] ? L : 0] : non_cone[a]; };
        for (ValueId v : cone_order) {
            done[v] = 0;
            varying[v] = 0;
        }
        const uint64_t all32 = 0xffffffffull;
        for (ValueId v : cone_order) {
            const IrInst& x = ir.insts[v];
            if (x.op == Op::MaskFromLane) { // every lane's boolean (uniform mask across all L)
                const ValueId a0 = x.args[0];
                if (cone[a0] && varying[a0]) {
                    uint64_t val = 0, kn = 0;
                    for (uint32_t j = 0; j < 64; j++) {
                        const V b = out[a0][j];
                        if (b.k & 1) {
                            kn |= 1ull << j;
                            val |= (b.v & 1) << j;
                        }
                    }
                    out[v][0] = {val, kn};
                } else {
                    const V b = get(a0, 0);
                    out[v][0] = (b.k & 1) ? V{(b.v & 1) ? ~0ull : 0ull, ~0ull} : V{};
                }
                done[v] = 1;
                continue;
            }
            bool is_var = (x.op == Op::MbcntLo || x.op == Op::MbcntHi || x.op == Op::MaskLaneBit);
            if (!is_var) {
                if (x.op == Op::Phi) {
                    for (size_t k = 0; k < x.extra.size(); k += 2) {
                        const ValueId in = x.extra[k];
                        if (cone[in] && done[in] && varying[in]) {
                            is_var = true;
                            break;
                        }
                    }
                } else {
                    for (ValueId a : x.args)
                        if (a && cone[a] && varying[a]) {
                            is_var = true;
                            break;
                        }
                }
            }
            varying[v] = is_var ? 1 : 0;
            const uint32_t nlanes = is_var ? 64u : 1u;
            for (uint32_t L = 0; L < nlanes; L++) {
                V r{};
                auto a = [&](int k) { return get(x.args[k], L); };
                switch (x.op) {
                case Op::Entry:
                    if (entry_kind(x.imm) == EntryKind::ExportStateReg)
                        r = shell ? V{1u | 1u << 8, all32} : V{n, 0xffull};
                    else if (entry_kind(x.imm) == EntryKind::GsStateReg)
                        r = shell ? V{1u << 8, all32} : V{uint64_t(n) << 8, 0xff00ull};
                    break; // the other inventions: unknown (they may only be addresses)
                case Op::MbcntLo:
                case Op::MbcntHi: {
                    const V m = a(0), c = a(1);
                    if (known(m, all32) && known(c, all32)) {
                        const uint64_t below = (1ull << L) - 1; // L < 64
                        const uint64_t part = x.op == Op::MbcntLo ? (m.v & below & all32) : ((m.v << 32) & below);
                        r = {(uint64_t(__builtin_popcountll(part)) + c.v) & all32, all32};
                    }
                    break;
                }
                case Op::Copy:
                case Op::Bitcast:
                    r = a(0);
                    break;
                case Op::IBfeU:
                case Op::IBfeS: { // exact when the field's bits (and its sign bit) are known
                    const V src = a(0), o = a(1), w = a(2);
                    if (known(o, all32) && known(w, all32)) {
                        const uint32_t off = uint32_t(o.v) & 31, wid = uint32_t(w.v);
                        const uint32_t top = wid == 0 ? off : std::min(32u, off + std::min(wid, 32u));
                        const uint64_t need = top > off ? ((1ull << top) - 1) & ~((1ull << off) - 1) : 0;
                        if (known(src, need)) {
                            const uint32_t args[3] = {uint32_t(src.v & need), uint32_t(o.v), uint32_t(w.v)};
                            uint32_t res = 0;
                            if (eval_u32(x.op, args, res))
                                r = {res, all32};
                        }
                    }
                    break;
                }
                case Op::ICmp: {
                    const V p = a(0), q = a(1);
                    if (known(p, all32) && known(q, all32))
                        r = {eval_icmp(x.sub, p.v, q.v, false) ? 1ull : 0ull, 1};
                    break;
                }
                case Op::LAnd:
                case Op::LOr:
                case Op::LXor:
                case Op::LNot:
                    r = x.op == Op::LNot   ? lnot(a(0))
                        : x.op == Op::LXor ? lxor(a(0), a(1))
                                           : land_or(x.op == Op::LAnd, a(0), a(1));
                    break;
                case Op::Select:
                case Op::LaneSelect:
                case Op::MaskSelect:
                    r = x.ty == Ty::B1 ? bsel(a(0), a(1), a(2)) : sel(a(0), a(1), a(2));
                    break;
                case Op::MaskBfm: {
                    const V w = a(0), o = a(1);
                    if (known(w, all32) && known(o, all32)) {
                        const uint32_t wid = uint32_t(w.v) & 63, off = uint32_t(o.v) & 63;
                        r = {(wid ? ((wid >= 64 ? ~0ull : (1ull << wid) - 1)) : 0ull) << off, ~0ull};
                    }
                    break;
                }
                case Op::MaskAnd: {
                    const V p = a(0), q = a(1);
                    const uint64_t z = (p.k & ~p.v) | (q.k & ~q.v); // known zeros
                    r = {p.v & q.v, (p.k & q.k) | z};
                    break;
                }
                case Op::MaskOr: {
                    const V p = a(0), q = a(1);
                    const uint64_t o = (p.k & p.v) | (q.k & q.v); // known ones
                    r = {p.v | q.v, (p.k & q.k) | o};
                    break;
                }
                case Op::MaskXor: {
                    const V p = a(0), q = a(1);
                    r = {p.v ^ q.v, p.k & q.k};
                    break;
                }
                case Op::MaskAndN2: {
                    const V p = a(0), q = a(1);
                    const uint64_t z = (p.k & ~p.v) | (q.k & q.v);
                    r = {p.v & ~q.v, (p.k & q.k) | z};
                    break;
                }
                case Op::MaskNot: {
                    const V p = a(0);
                    r = {~p.v, p.k};
                    break;
                }
                case Op::MaskLaneBit:
                    r = lane_bit(x.args[0], L, out, varying, launch, 0);
                    break;
                case Op::MaskAny: {
                    const V m = a(0);
                    r = (m.k & m.v) ? V{1, 1} : m.k == ~0ull ? V{0, 1} : V{};
                    break;
                }
                case Op::Phi: { // the same value on every edge (a back edge's, not yet made: unknown)
                    bool first = true;
                    for (size_t k = 0; k < x.extra.size(); k += 2) {
                        const ValueId in = x.extra[k];
                        const V y = (cone[in] && !done[in]) ? V{} : get(in, L);
                        r = first ? y : V{r.v, r.k & y.k & ~(r.v ^ y.v)};
                        first = false;
                    }
                    break;
                }
                default: {
                    uint32_t args[4] = {};
                    bool ok = x.ty == Ty::U32 && x.extra.empty();
                    for (int k = 0; ok && k < 4; k++) {
                        const V y = a(k);
                        ok = known(y, all32);
                        args[k] = uint32_t(y.v);
                    }
                    uint32_t res = 0;
                    if (ok && eval_u32(x.op, args, res))
                        r = {res, all32};
                    break;
                }
                }
                out[v][L] = r;
            }
            done[v] = 1;
        }
    }

    // The cone, each B1 and U32 in it tested over every case, then the taint and its sinks; "" when none is reached.
    std::string check(ValueId& at) {
        const size_t N = ir.insts.size();
        cone.assign(N, 0);
        bool any = false;
        for (bool changed = true; changed;) {
            changed = false;
            each([&](ValueId v) {
                if (cone[v])
                    return;
                const IrInst& x = ir.insts[v];
                bool c = invented(x);
                if (!c && passes_on(x.op))
                    operands(x, [&](ValueId a) { c = c || cone[a]; });
                if (c) {
                    cone[v] = 1;
                    changed = any = true;
                }
            });
        }
        if (!any)
            return {};
        // Precompute non-cone operand values and cone evaluation order once across all 65 eval() cases.
        std::vector<ValueId> cone_order;
        std::vector<uint8_t> need_non_cone(N, 0);
        each([&](ValueId v) {
            if (!cone[v])
                return;
            cone_order.push_back(v);
            operands(ir.insts[v], [&](ValueId a) {
                if (a && !cone[a])
                    need_non_cone[a] = 1;
            });
        });
        const uint64_t launch = 1;
        const V unknown{};
        std::vector<V> non_cone(N);
        non_cone[0] = {0, ~0ull};
        for (ValueId a = 1; a < N; a++) {
            if (!need_non_cone[a])
                continue;
            const IrInst& x = ir.insts[a];
            switch (x.op) {
            case Op::Const32:
            case Op::Const64:
            case Op::MaskConst:
                non_cone[a] = {x.imm, ~0ull};
                break;
            case Op::ConstBool:
                non_cone[a] = {x.imm ? 1ull : 0ull, ~0ull};
                break;
            case Op::MaskEntry:
                non_cone[a] = a == ir.v_exec_init ? V{launch, ~0ull} : unknown;
                break;
            default: {
                uint32_t c = 0; // an expression of constants (the lifter's s_bfe fields without the fold pass)
                if (constant(a, c))
                    non_cone[a] = V{c, 0xffffffffull};
                else
                    non_cone[a] = x.ty == Ty::B1 ? bsym(a, false) : unknown;
                break;
            }
            }
        }
        std::vector<Lanes> shell_v(N), con_v(N);
        std::vector<uint8_t> shell_var(N, 0), con_var(N, 0), done(N, 0);
        eval(1, true, cone_order, non_cone, shell_v, shell_var, done);
        invariant.assign(N, 1);
        for (uint32_t n = 1; n <= 64; n++) {
            eval(n, false, cone_order, non_cone, con_v, con_var, done);
            for (ValueId v : cone_order) {
                if (!invariant[v])
                    continue;
                const Ty ty = ir.insts[v].ty;
                const uint64_t bits = ty == Ty::B1 ? 1 : ty == Ty::U32 ? 0xffffffffull : 0;
                const V sh = shell_v[v][0];
                // the same constant, or (a boolean) the same value the shell does not invent, in every case
                const bool by_sym = ty == Ty::B1 && !bknown(sh) && sh.sym;
                bool same = bits && ((sh.k & bits) == bits || by_sym);
                const uint32_t lim = con_var[v] ? n : 1u;
                for (uint32_t L = 0; same && L < lim; L++) {
                    const V c = con_v[v][L];
                    same = by_sym ? (!bknown(c) && c.sym == sh.sym && c.neg == sh.neg)
                                  : (c.k & bits) == bits && ((c.v ^ sh.v) & bits) == 0;
                }
                invariant[v] = same;
            }
        }
        // The taint: an invariant value is a constant; a select on an invariant condition passes on only its side.
        taint.assign(N, 0);
        for (bool changed = true; changed;) {
            changed = false;
            each([&](ValueId v) {
                const IrInst& x = ir.insts[v];
                uint8_t t = 0;
                if (cone[v] && invariant[v])
                    t = 0;
                else if (invented(x))
                    t = is_rec(x) ? 1 : 2;
                else if (x.op == Op::SLoad)
                    t = (taint[x.args[0]] | taint[x.args[1]]) ? 2 : 0; // the record's word: invented too
                else if (!passes_on(x.op))
                    t = 0;
                else if ((x.op == Op::Select || x.op == Op::LaneSelect || x.op == Op::MaskSelect) && cone[x.args[0]] &&
                         invariant[x.args[0]] && bknown(shell_v[x.args[0]][0]))
                    t = taint[x.args[shell_v[x.args[0]][0].v & 1 ? 1 : 2]]; // a constant condition: its side only
                else
                    operands(x, [&](ValueId a) { t |= taint[a]; });
                if (t != taint[v]) {
                    taint[v] = t;
                    changed = true;
                }
            });
        }
        // The sinks.
        std::string why;
        each([&](ValueId v) {
            const IrInst& x = ir.insts[v];
            if (!why.empty() || !live[v] || (x.flags & IF_Dead))
                return;
            auto bad = [&](ValueId a, const char* w) {
                if (why.empty() && a && taint[a]) {
                    why = w;
                    at = v;
                }
            };
            switch (x.op) {
            case Op::LdsRead:
                bad(x.args[1], "the ring's exec made of what the shell invents");
                bad(x.args[2], "a value the shell invents kept beside a ring read");
                return;
            case Op::LdsWrite:
            case Op::LdsAtomic:
                bad(x.args[1], "a value the shell invents written to the ring as data");
                bad(x.args[2], "a value the shell invents written to the ring as data");
                bad(x.args[3], "the ring's exec made of what the shell invents");
                return;
            case Op::SendMsg:
                return;
            case Op::SLoad:
                if ((taint[x.args[0]] | taint[x.args[1]]) & 2)
                    bad(x.args[0] && (taint[x.args[0]] & 2) ? x.args[0] : x.args[1],
                        "a scalar load from an address the shell invents (not the driver record)");
                bad(x.args[2], "a scalar load at an offset the shell invents");
                return;
            default:
                break;
            }
            const bool sink = x.ty == Ty::Void || x.op == Op::CondBranch || lane::is_store(x.op) ||
                              x.op == Op::BufLoad || x.op == Op::BufLoadFmt || x.op == Op::GlobalLoad ||
                              x.op == Op::ImgLoad || x.op == Op::ImgSample || x.op == Op::SBufferLoad ||
                              x.op == Op::UboLoad || x.op == Op::ReadFirstLane || x.op == Op::ReadLane ||
                              x.op == Op::MovRelRead || x.op == Op::MovRelWrite || lane::is_cross_lane(x.op);
            if (sink)
                operands(x, [&](ValueId a) {
                    bad(a, "a value the shell invents to place a lane in the ring, read as data");
                });
        });
        return why;
    }
};

// A reduction across a vertex wave's launched lanes (11208: WaveActiveMin/Max/BitOr by dpp8, row_mirror, permlanex16
// and v_readlane 32 and 0). Which vertices share a console wave is the hardware's packing; a wave of one vertex is a
// real launch (q77), so the form taken is that one: the lane's own value. Shown here, narrowly: a seed select(a boolean
// that implies the lane is launched, x, the identity of an idempotent min, max, or or and), steps op(fetch(prev), prev)
// with the same op whose fetch is a dpp8, a dpp16, a permlanex16 or a v_readlane of prev (a write under an exec whose
// own bit is set, or a select between two such steps: on a dpp16's ok bit, both sides the chain's), and a final
// v_readlane of lane 0. A permlanex16's old value is read only for a lane whose source lane is off, so under an exec on
// in every lane a fetch may also be one (through Phis). Every value of the chain is
// then the seed's value y both in the invocation (each fetch giving its own operand) and in lane 0 of a wave of one
// (the other lanes hold y or the identity, and op(y, identity) = op(y, y) = y). A read of any other particular lane, or
// a fetch used outside its chain, is not this.
struct WaveReduction {
    const IrModule& ir;
    LaunchUniform& memo;
    std::vector<ValueId> fetches, nodes; // the cross-lane reads taken (their form: the own operand), the chain's values
    WaveReduction(const IrModule& m, LaunchUniform& u) : ir(m), memo(u) {}

    static bool idempotent(Op op) {
        return op == Op::IMinU || op == Op::IMaxU || op == Op::IMinS || op == Op::IMaxS || op == Op::IOr ||
               op == Op::IAnd;
    }
    static uint32_t identity(Op op) {
        return op == Op::IMinU || op == Op::IAnd  ? 0xffffffffu
               : op == Op::IMaxU || op == Op::IOr ? 0u
               : op == Op::IMinS                  ? 0x7fffffffu
                                                  : 0x80000000u;
    }
    // the own bit of mask or boolean c is set in every invocation: all lanes on, or or-ed with all lanes
    bool always(ValueId c) const {
        const IrInst& x = ir.insts[c];
        if (x.op == Op::MaskLaneBit)
            return always(x.args[0]);
        if (x.op == Op::MaskConst || x.op == Op::ConstBool)
            return x.imm != 0;
        if (x.op == Op::MaskOr)
            return always(x.args[0]) || always(x.args[1]);
        return false;
    }
    // v is a fetch of prev (and prev a chain value)
    bool fetch(ValueId v, Op op, int depth) {
        const IrInst& x = ir.insts[v];
        ValueId src = 0, f = v;
        switch (x.op) {
        case Op::Dpp8:
        case Op::ReadLane:
            src = x.args[0];
            break;
        case Op::Extract:
            if (x.sub != 0 || ir.insts[x.args[0]].op != Op::Dpp16)
                return false;
            f = x.args[0];
            src = ir.insts[f].args[0];
            break;
        case Op::PermLaneX16:
            src = x.args[1];
            break;
        case Op::LaneSelect: // a permlanex16's write under an exec on in every invocation (its old value unused)
            if (!always(x.args[0]) || ir.insts[x.args[1]].op != Op::PermLaneX16)
                return false;
            f = x.args[1];
            src = ir.insts[f].args[1];
            nodes.push_back(v);
            break;
        default:
            return false;
        }
        if (!chain(src, op, depth + 1))
            return false;
        if (x.op == Op::Extract)
            nodes.push_back(v); // the write's value, read only by the chain (below)
        fetches.push_back(f);
        return true;
    }
    bool chain(ValueId v, Op op, int depth) {
        if (!v || depth > 256)
            return false;
        const IrInst& x = ir.insts[v];
        bool r = false;
        uint32_t c = 0;
        if (x.op == Op::Select && x.ty == Ty::U32) { // the seed
            r = memo.implies(x.args[0], ir.v_exec_init) && ir.is_const32(x.args[2], c) && c == identity(op);
        } else if (x.op == Op::LaneSelect) // either side, or the new value under an exec on in every invocation
            r = always(x.args[0]) ? chain(x.args[1], op, depth + 1)
                                  : chain(x.args[1], op, depth + 1) && chain(x.args[2], op, depth + 1);
        else if (x.op == op && x.ty == Ty::U32)
            r = (chain(x.args[1], op, depth + 1) && fetch(x.args[0], op, depth)) ||
                (chain(x.args[0], op, depth + 1) && fetch(x.args[1], op, depth));
        if (r)
            nodes.push_back(v);
        return r;
    }
    // A permlanex16's old value is read only for a lane whose source lane is off: never under an exec on in every
    // lane.
    bool old_unread(const IrInst& u) const { return u.op == Op::PermLaneX16 && !u.extra.empty() && always(u.extra[0]); }
    // Phi p is read only as such an old value (through Phis).
    bool old_only(ValueId p, int depth) const {
        if (depth > 8)
            return false;
        for (size_t w = 1; w < ir.insts.size(); w++) {
            const IrInst& z = ir.insts[w];
            if (z.flags & IF_Dead)
                continue;
            for (size_t k = 0; k < 4; k++)
                if (z.args[k] == p && !(k == 0 && old_unread(z)))
                    return false;
            for (ValueId a : z.extra)
                if (a == p && (z.op != Op::Phi || !old_only(ValueId(w), depth + 1)))
                    return false;
        }
        return true;
    }
    // Every final v_readlane of lane 0 over such a chain; then every fetch used only by the chains.
    void find(const std::vector<uint8_t>& live) {
        for (size_t v = 1; v < ir.insts.size(); v++) {
            const IrInst& x = ir.insts[v];
            uint32_t lane = 1;
            if (!live[v] || (x.flags & IF_Dead) || x.op != Op::ReadLane || !ir.is_const32(x.args[1], lane) || lane)
                continue;
            for (Op op : {Op::IMinU, Op::IMaxU, Op::IMinS, Op::IMaxS, Op::IOr, Op::IAnd}) {
                const size_t nf = fetches.size(), nn = nodes.size();
                if (chain(x.args[0], op, 0)) {
                    fetches.push_back(ValueId(v)); // its form: the own value, lane 0 of a wave of one
                    break;
                }
                fetches.resize(nf);
                nodes.resize(nn);
            }
        }
        // a fetch read by anything but the chains is not taken (its own operand is not what that reader saw)
        std::vector<uint8_t> in(ir.insts.size(), 0), ok(ir.insts.size(), 1);
        for (ValueId n : nodes)
            in[n] = 1;
        for (ValueId f : fetches)
            in[f] = 1;
        for (size_t v = 1; v < ir.insts.size(); v++) {
            const IrInst& u = ir.insts[v];
            if (!live[v] || (u.flags & IF_Dead) || in[v])
                continue;
            auto bad = [&](ValueId a) {
                if (!a || !in[a] || ir.insts[a].ty == Ty::Void)
                    return;
                const Op op = ir.insts[a].op;
                if (op == Op::Dpp8 || op == Op::Dpp16 || op == Op::PermLaneX16)
                    ok[a] = 0;
            };
            const bool ok_bit = u.op == Op::Extract && u.sub == 1 && ir.insts[u.args[0]].op == Op::Dpp16;
            if (u.op == Op::Phi && old_only(ValueId(v), 0))
                continue; // a value read only where nothing reads it
            for (size_t k = 0; k < 4; k++)
                if (!ok_bit && !(k == 0 && old_unread(u))) // the write's ok bit: its readers are checked below
                    bad(u.args[k]);
            for (ValueId a : u.extra)
                bad(a);
            if (u.op == Op::Extract && ir.insts[u.args[0]].op == Op::Dpp16 && u.sub == 1) {
                // the write's ok bit: read only as part of a chain step's condition
                for (size_t w = 1; w < ir.insts.size(); w++) {
                    const IrInst& z = ir.insts[w];
                    bool reads = false;
                    for (ValueId a : z.args)
                        reads |= a == v;
                    // or, the exec folded away (pass_masks), the condition of a chain's select: both its sides
                    // are chain values, the seed's value in a wave of one, so the bit picks between equals
                    const bool chain_select =
                        z.op == Op::LaneSelect && in[w] && z.args[0] == v && z.args[1] != v && z.args[2] != v;
                    if (reads && live[w] && !(z.op == Op::LAnd) && !chain_select)
                        ok[u.args[0]] = 0;
                }
            }
        }
        std::vector<ValueId> kept;
        for (ValueId f : fetches)
            if (ok[f])
                kept.push_back(f);
        fetches.swap(kept);
    }
    bool taken(ValueId v) const { return std::find(fetches.begin(), fetches.end(), v) != fetches.end(); }
    // v is a select of a taken chain on a dpp16's ok bit: both its sides the seed's value in a wave of one
    bool chain_select(ValueId v) const {
        const IrInst& x = ir.insts[v];
        if (x.op != Op::LaneSelect || std::find(nodes.begin(), nodes.end(), v) == nodes.end())
            return false;
        const IrInst& c = ir.insts[x.args[0]];
        return c.op == Op::Extract && c.sub == 1 && taken(c.args[0]);
    }
};

// V-3: lane_form's branch-and-join analysis (shared with the mesh rule) over a vertex-launched program: a branch whose
// condition differs between lanes, the writes inside it, and the values its join reads. The first-lane reads and
// cross-lane operations stay this rule's (above, by proof over the launch, the dead-mask join among them); lane_form's
// own findings on those are not used.
struct VertexForm final : LaneForm {
    explicit VertexForm(const IrModule& m) : LaneForm(m) {}
    bool load_unchanged(ValueId load) const override { return ir::load_unchanged(ir, load); }
};

} // namespace

// The vertex, export-vertex and geometry stages run one invocation a launched lane, independent, as today's
// translator does (register_pass.cpp; stage_geometry.cpp's screen). What a live operation needs of the wave:
// - v_readfirstlane: today's takes the invocation's own value, on a census of 30 programs, not on a proof (README,
//   "the translator's own channel analysis is not built"). Here only where it is exact, shown in code: the read's
//   exec is the launch mask (every invocation's own bit is set: it was launched), or an exec whose own bit is the same
//   in every launched lane (all read, or none and lane 0 is read), and its source is the same in every launched lane
//   (LaunchUniform); or the read is reached only by an invocation whose own bit of its exec is set (a dominating branch
//   on "any lane on", which the one-invocation form takes on its own bit) and its source is the same in every lane with
//   that bit (a write or load under that exec of shown values: the active lanes' value, which is the first one's); or
//   the uniformity pass shows it the same for the wave (and collapses it).
//   Any other first-lane read takes the lane's own value (out.own_lane): its value in a wave of one vertex, a real
//   launch (q77); such a program's proof is the neighbours check, not this rule's.
// - a vote (a branch on any lane of a mask) the one-lane form cannot show the same for the lanes present, and a branch
//   on a console scalar made from what they hold: the invocation's own bit, the form of a wave of one (as the
//   first-lane reads), only where what it gates is the lane's registers and exports; counted per program
//   (DebugOptions::vertex_own_lane).
// - a lane mask built from counts (s_bfm_b64 exec): the export and geometry shells make each invocation lane 0 of
//   its own wave (s3 says one vertex, one primitive), so it is that lane's bit; a vertex's lane is not known.
// - every other cross-lane operation and lane mask read as data: refused by name, as today's S3/S4 refusals.
WaveModeDecision choose_wave_mode_vertex(const IrModule& ir, const EmitOptions& opts) {
    WaveModeDecision out;
    // The compute test shell's write-back of the state (MaskLo/MaskHi of exec among it) is the shell's, not a read of
    // the program's: a value only it reads does not make the rule refuse.
    const std::vector<uint8_t> live = compute_live_values(ir, !ir.compute_shell);
    const bool ring = ir.stage == Stage::export_vertex || ir.stage == Stage::geometry;
    if (const std::string& dir = opts.debug.vertex_dump_dir;
        !dir.empty()) { // the IR first (the findings follow if the rule gets there)
        const std::string path = dir + "/" + std::to_string(opts.program_id) + ".ir";
        if (FILE* f = fopen(path.c_str(), "w")) {
            for (BlockId b : ir.rpo) // each value's offset, for the refusals' "at +0x..."
                for (ValueId id : ir.blocks[b].body)
                    if (ir.insts[id].orig_pc)
                        fprintf(f, "; pc %%%u +0x%x\n", id, ir.insts[id].orig_pc);
            fputs(print_ir(ir).c_str(), f);
            fclose(f);
        }
    }
    LaunchUniform memo(ir);
    WaveReduction reduction(ir, memo);
    if (!ring)
        reduction.find(live);
    auto refuse = [&](const IrInst& ins, const std::string& why) {
        char at[16];
        snprintf(at, sizeof at, "+0x%x", ins.orig_pc);
        out.ok = false;
        out.mode = WaveMode::SubgroupConvergent;
        out.refusal_reason = Reason::unsupported_construct;
        out.refusal_detail = why + " (" + op_name(ins.op) + " at " + at + ")";
        return out;
    };
    for (BlockId b : ir.rpo) {
        if (ir.blocks[b].dead)
            continue;
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !live[id])
                continue;
            switch (ins.op) {
            case Op::ReadFirstLane:
                if ((ins.args[1] == ir.v_exec_init || memo.shown(ins.args[1])) && memo.shown(ins.args[0]))
                    break;
                if (memo.reached_only_with(ins.block, ins.args[1]) && memo.shown_under(ins.args[0], ins.args[1]))
                    break; // read only by an invocation whose own bit is on: its own value is the active lanes'
                if ((ir.passes_run & Pass_Uniformity) && ir.insts[ins.args[0]].scope >= Scope::ConsoleWave) {
                    out.required_passes |= Pass_Uniformity;
                    break;
                }
                // not shown the same across the launched lanes: the lane's own value, its value in a wave of one
                // vertex (a real launch, lane 0 launched: q77), exec narrowed or empty, in a loop or not (the
                // coordinator's decision of this landing; which vertices share a wave is the hardware's packing).
                // Listed: each such program's proof class is the neighbours check (the same vertices in one wave and
                // as waves of one).
                out.own_lane.push_back(id);
                break;
            case Op::MaskBfm:
            case Op::MaskFromBits: // V-4: a mask of data, and a count of the lanes below, need the lane
            case Op::MbcntLo:
            case Op::MbcntHi:
                if (!ring) // the ring shells make each invocation lane 0 of its own wave
                    return refuse(ins, "a lane mask of counts or data, or a count of the lanes below, in a vertex "
                                       "program (its lane is not known)");
                break;
            case Op::MaskLo:
            case Op::MaskHi:
                if (memo.mask_read_ruled_out(id))
                    break; // a word no invocation reads (the dead-mask join)
                return refuse(ins, "a lane mask read as data in a vertex-launched program");
            case Op::ReadLane:
            case Op::Dpp16:
            case Op::Dpp8:
            case Op::PermLaneX16:
                if (reduction.taken(id)) { // a reduction across a wave of one: the writer gives its own operand
                    out.own_lane.push_back(id);
                    break;
                }
                return refuse(ins, "a cross-lane operation or a lane mask read as data in a vertex-launched program");
            case Op::WriteLane:
            case Op::DsSwizzle:
            case Op::DsBpermute:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskWqm:
            case Op::MaskEq:
            case Op::MaskNe:
            case Op::WorkgroupAny:
                return refuse(ins, "a cross-lane operation or a lane mask read as data in a vertex-launched program");
            default:
                break;
            }
        }
    }
    if (ring) {
        // A merged export-geometry wave enters with exec = lane 0 only, its counts in s3 (q77): the launch exec's own
        // bit is set in console lane 0 alone, not in every invocation, so a read of it is not this form's.
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead)
                continue;
            auto reads_exec = [&](ValueId id) {
                const IrInst& x = ir.insts[id];
                bool r = false;
                if (x.op == Op::Phi)
                    for (size_t k = 0; k < x.extra.size(); k += 2)
                        r |= x.extra[k] == ir.v_exec_init;
                else {
                    for (ValueId a : x.args)
                        r |= a == ir.v_exec_init;
                    for (ValueId a : x.extra)
                        r |= a == ir.v_exec_init;
                }
                return r && live[id] && !(x.flags & IF_Dead);
            };
            for (ValueId id : ir.blocks[b].phis)
                if (reads_exec(id))
                    return refuse(ir.insts[id], "the launch exec of a merged export-geometry wave read (lane 0 only)");
            for (ValueId id : ir.blocks[b].body)
                if (reads_exec(id))
                    return refuse(ir.insts[id], "the launch exec of a merged export-geometry wave read (lane 0 only)");
            if (ir.blocks[b].term && reads_exec(ir.blocks[b].term))
                return refuse(ir.insts[ir.blocks[b].term],
                              "the launch exec of a merged export-geometry wave read (lane 0 only)");
        }
        RingInvariance inv(ir, live);
        ValueId at = 0;
        const std::string why = inv.check(at);
        if (!why.empty())
            return refuse(ir.insts[at], why);
    }
    VertexForm form(ir);
    form.shell_returns_live = !ir.compute_shell; // as this rule's own liveness (above)
    form.run_form();
    if (const std::string& dir = opts.debug.vertex_dump_dir;
        !dir.empty()) { // the rule's view, for its author: <dir>/<id>.ir (the IR and
                        // the one-lane form's findings)
        const std::string path = dir + "/" + std::to_string(opts.program_id) + ".ir";
        if (FILE* f = fopen(path.c_str(), "a")) {
            for (const LaneForm::Failure& x : form.failures)
                fprintf(f, "; failure %%%u bb%u +0x%x: %s\n", x.at, x.in, ir.insts[x.at].orig_pc, x.why.c_str());
            fclose(f);
        }
    }
    // a single-block loop holding a first-lane read taken as the lane's own value (a waterfall the pass keeps): in a
    // wave of one the lane's own bit leaves on the first round, so what the loop leaves behind is that round's
    auto own_lane_waterfall = [&](BlockId b) {
        const IrBlock& B = ir.blocks[b];
        if (std::find(B.succs.begin(), B.succs.end(), b) == B.succs.end())
            return false;
        for (ValueId v : out.own_lane)
            if (ir.insts[v].op == Op::ReadFirstLane && ir.insts[v].block == b)
                return true;
        return false;
    };
    // A vote the one-lane form cannot show the same across the lanes present (a lane-dependent branch whose skip side
    // is not its join: the wave takes its none side only when no lane present has the bit) takes the wave-of-one
    // form, the invocation's own bit, as the first-lane reads (the coordinator's decision; translator.md section 3,
    // "Vote: branch on a per-lane mask. Vertex: the bit"). Only where what it gates, the blocks either side reaches
    // before its join, is the lane's own registers and exports: a store, an atomic, local data, a message or a barrier
    // there is something another invocation sees, and the wave-of-one argument does not cover it.
    size_t own_votes = 0, own_scalar_branches = 0;
    auto gates_only_own = [&](BlockId b, std::string& why) {
        const uint32_t J = form.ipdom[b];
        if (J >= ir.blocks.size()) {
            why = "a vote taken as the lane's own bit with no join";
            return false;
        }
        for (BlockId s0 : ir.blocks[b].succs)
            for (BlockId x : form.region(s0, J))
                for (ValueId id : ir.blocks[x].body) {
                    const IrInst& u = ir.insts[id];
                    if (!live[id] || (u.flags & IF_Dead))
                        continue;
                    if (lane::is_store(u.op) || u.op == Op::LdsWrite || u.op == Op::LdsAtomic || u.op == Op::SendMsg ||
                        u.op == Op::Barrier) {
                        why = std::string("a vote taken as the lane's own bit gates what another invocation sees (") +
                              op_name(u.op) + ")";
                        return false;
                    }
                }
        return true;
    };
    for (const LaneForm::Failure& f : form.failures) {
        const IrInst& at = ir.insts[f.at];
        if (f.why == "a lane-dependent branch whose skip side is not its join" && at.op == Op::CondBranch) {
            std::string why;
            if (!gates_only_own(at.block, why))
                return refuse(at, why);
            own_votes++;
            out.own_lane_votes.push_back(f.at);
            continue;
        }
        // a branch on a console scalar (one value for the wave there) the one-lane form finds differs between lanes:
        // made from what the lanes sharing the wave hold, it is the lane's own in a wave of one (the same decision)
        if (f.why == "a branch on a value that differs between lanes" && at.op == Op::CondBranch &&
            ir.insts[at.args[0]].scope >= Scope::ConsoleWave) {
            std::string why;
            if (!gates_only_own(at.block, why))
                return refuse(at, why);
            own_scalar_branches++;
            out.own_lane_votes.push_back(f.at);
            continue;
        }
        const bool read_kind = f.why.rfind("a first-lane read", 0) == 0 ||
                               f.why.rfind("a cross-lane operation", 0) == 0 || f.why.rfind("a vote", 0) == 0;
        if ((at.op == Op::ReadFirstLane || lane::is_cross_lane(at.op)) && read_kind)
            continue; // decided above (what the read is; what a loop leaves behind of it is not)
        if (reduction.chain_select(f.at))
            continue; // a reduction's step (the own-lane form: both sides equal)
        if (f.why.rfind("a value a loop whose exit is lane-dependent leaves behind", 0) == 0 &&
            f.in < ir.blocks.size() && own_lane_waterfall(f.in))
            continue;
        return refuse(at, f.why);
    }
    if (ir.passes_run & Pass_Origins) // a load through a read-only table slot may have been taken as unchanged
        out.required_passes |= Pass_Origins;
    out.mode = WaveMode::Independent;
    const TraceLog own_log(opts.debug.vertex_own_lane, opts.debug.trace);
    if (own_log && (!out.own_lane.empty() || own_votes || own_scalar_branches)) { // in a wave of one
        size_t rfl = 0;
        for (ValueId v : out.own_lane)
            rfl += ir.insts[v].op == Op::ReadFirstLane;
        own_log.printf("own lane %u: %zu first-lane reads, %zu reduction reads, %zu votes, %zu scalar branches\n",
                       opts.program_id, rfl, out.own_lane.size() - rfl, own_votes, own_scalar_branches);
    }
    return out;
}

} // namespace xlat::ir
