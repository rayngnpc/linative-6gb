// Structural, SSA dominance, Phi-alignment, LDS-width, and type verifier for xlat::ir::IrModule.
#include "ir.h"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <vector>

namespace xlat::ir {

namespace {

bool is_terminator_op(Op op) {
    return op == Op::Branch || op == Op::CondBranch || op == Op::Return;
}

bool is_hoisted_op(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Entry ||
           op == Op::MaskEntry || op == Op::Undef;
}

} // namespace

bool verify_ir(const IrModule& m, const Cfg& g, std::string& err) {
    auto fail = [&](const std::string& msg) {
        err = msg;
        return false;
    };

    if (m.insts.empty())
        return fail("insts[0] sentinel missing");
    if (m.blocks.empty())
        return fail("module has no blocks");

    const size_t ni = m.insts.size();
    const size_t nb = m.blocks.size();

    // Map each instruction to its position within its block (0 for entry_values, 1.. for phis/body/term)
    std::vector<uint32_t> pos(ni, ~0u);
    std::vector<uint8_t> in_rpo(nb, 0);
    for (BlockId b : m.rpo) {
        if (b >= nb)
            return fail("rpo contains out-of-range block " + std::to_string(b));
        in_rpo[b] = 1;
    }

    for (ValueId id : m.entry_values) {
        if (!id || id >= ni)
            return fail("entry_values contains invalid id " + std::to_string(id));
        if (m.insts[id].op == Op::Invalid)
            return fail("entry_values contains Op::Invalid at %" + std::to_string(id));
        pos[id] = 0;
    }

    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        uint32_t ord = 1;
        for (ValueId id : B.phis) {
            if (!id || id >= ni)
                return fail("block " + std::to_string(b) + " has invalid phi id");
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op != Op::Phi)
                return fail("block " + std::to_string(b) + " phi list contains non-Phi %" + std::to_string(id));
            if (ins.block != b)
                return fail("phi %" + std::to_string(id) + " block mismatch");
            pos[id] = ord++;
        }
        for (ValueId id : B.body) {
            if (!id || id >= ni)
                return fail("block " + std::to_string(b) + " has invalid body id");
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Invalid)
                return fail("block " + std::to_string(b) + " contains Op::Invalid at %" + std::to_string(id));
            if (is_terminator_op(ins.op))
                return fail("block " + std::to_string(b) + " body contains terminator %" + std::to_string(id));
            if (ins.block != b)
                return fail("inst %" + std::to_string(id) + " block mismatch");
            pos[id] = ord++;
        }
        if (!B.term || B.term >= ni)
            return fail("block " + std::to_string(b) + " missing terminator");
        const IrInst& tm = m.insts[B.term];
        if (!is_terminator_op(tm.op))
            return fail("block " + std::to_string(b) + " term %" + std::to_string(B.term) + " is not a terminator");
        pos[B.term] = ord++;
    }

    auto check_use = [&](BlockId use_b, uint32_t use_ord, ValueId v, ValueId user_id, bool is_phi,
                         BlockId phi_pred) -> bool {
        if (!v || v >= ni)
            return fail("inst %" + std::to_string(user_id) + " uses out-of-range %" + std::to_string(v));
        const IrInst& def = m.insts[v];
        if (def.op == Op::Invalid)
            return fail("inst %" + std::to_string(user_id) + " uses Op::Invalid %" + std::to_string(v));
        if (def.flags & IF_Dead)
            return fail("inst %" + std::to_string(user_id) + " uses dead %" + std::to_string(v));
        if (pos[v] == ~0u)
            return fail("inst %" + std::to_string(user_id) + " uses unplaced %" + std::to_string(v));
        if (is_hoisted_op(def.op) && pos[v] == 0)
            return true;
        const BlockId check_b = is_phi ? phi_pred : use_b;
        if (!is_phi && def.block == use_b) {
            if (pos[v] >= use_ord)
                return fail("inst %" + std::to_string(user_id) + " uses %" + std::to_string(v) +
                            " before definition in block " + std::to_string(use_b));
            return true;
        }
        if (def.block == check_b)
            return true;
        if (def.block < g.blocks.size() && check_b < g.blocks.size() && !g.dominates(def.block, check_b))
            return fail("def %" + std::to_string(v) + " (blk " + std::to_string(def.block) +
                        ") does not dominate use in %" + std::to_string(user_id) + " (blk " + std::to_string(check_b) +
                        ")");
        return true;
    };

    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        // Verify Phis
        for (ValueId id : B.phis) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                return fail("phi %" + std::to_string(id) + " has invalid type " + std::string(ty_name(ins.ty)));
            if (ins.extra.size() != B.preds.size() * 2)
                return fail("phi %" + std::to_string(id) + " in blk " + std::to_string(b) +
                            " operand count mismatch (" + std::to_string(ins.extra.size() / 2) + " vs " +
                            std::to_string(B.preds.size()) + " preds)");
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                const ValueId v = ins.extra[k];
                const BlockId pr = ins.extra[k + 1];
                if (pr >= nb || !in_rpo[pr])
                    return fail("phi %" + std::to_string(id) + " references non-RPO pred " + std::to_string(pr));
                if (!check_use(b, pos[id], v, id, true, pr))
                    return false;
                if (m.insts[v].ty != ins.ty)
                    return fail("phi %" + std::to_string(id) + " type mismatch: phi is " +
                                std::string(ty_name(ins.ty)) + " but incoming %" + std::to_string(v) + " is " +
                                std::string(ty_name(m.insts[v].ty)));
            }
        }
        // Verify body instructions
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k] && !check_use(b, pos[id], ins.args[k], id, false, 0))
                    return false;
            for (ValueId v : ins.extra)
                if (v && !check_use(b, pos[id], v, id, false, 0))
                    return false;

            // Key type & width invariants
            switch (ins.op) {
            case Op::Extract:
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::Tuple)
                    return fail("Extract %" + std::to_string(id) + " operand is not Tuple");
                if (ins.sub >= m.insts[ins.args[0]].nresults)
                    return fail("Extract %" + std::to_string(id) + " index out of bounds");
                break;
            case Op::MaskLaneBit:
            case Op::MaskAny:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskLo:
            case Op::MaskHi:
            case Op::MaskNot:
            case Op::MaskWqm:
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::Mask)
                    return fail(std::string(op_name(ins.op)) + " %" + std::to_string(id) + " expects Mask operand");
                break;
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
            case Op::MaskEq:
            case Op::MaskNe:
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::Mask || !ins.args[1] ||
                    m.insts[ins.args[1]].ty != Ty::Mask)
                    return fail(std::string(op_name(ins.op)) + " %" + std::to_string(id) +
                                " expects two Mask operands");
                break;
            case Op::MaskFromLane:
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1)
                    return fail("MaskFromLane %" + std::to_string(id) + " expects B1 operand");
                break;
            case Op::LaneSelect:
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1)
                    return fail("LaneSelect %" + std::to_string(id) + " expects B1 predicate");
                if (!ins.args[1] || !ins.args[2] || m.insts[ins.args[1]].ty != ins.ty ||
                    m.insts[ins.args[2]].ty != ins.ty)
                    return fail("LaneSelect %" + std::to_string(id) + " value type mismatch");
                break;
            case Op::LdsRead:
            case Op::LdsWrite:
                if (ins.sub != 1 && ins.sub != 2 && ins.sub != 4 && ins.sub != 8)
                    return fail("LDS op %" + std::to_string(id) + " has invalid byte width " + std::to_string(ins.sub));
                [[fallthrough]];
            case Op::LdsAtomic:
                if (m.low_families & Low_Lds)
                    return fail("LDS op %" + std::to_string(id) + " is live after its family was lowered");
                break;
            case Op::GlobalLoad:
            case Op::GlobalStore:
            case Op::GlobalAtomic:
                if (m.low_families & Low_Buf)
                    return fail("global access %" + std::to_string(id) + " is live after its family was lowered");
                break;
            case Op::SBufferLoad:
            case Op::BufLoad:
            case Op::BufStore:
            case Op::BufLoadFmt:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
                if (m.low_families & Low_Buf)
                    return fail("buffer access %" + std::to_string(id) + " is live after its family was lowered");
                break;
            case Op::UboLoad: // the test shell's reads the heap, and one past the four blocks is the writer's to refuse
                if ((m.low_families & Low_Buf) && !m.compute_shell && (ins.imm >> 32) <= 3)
                    return fail("uniform block load %" + std::to_string(id) + " is live after its family was lowered");
                break;
            case Op::ImgSample:
            case Op::ImgLoad:
            case Op::ImgStore:
            case Op::ImgGetResinfo:
            case Op::ImgAtomic:
                if (m.low_families & Low_Img)
                    return fail("image access %" + std::to_string(id) + " (" + op_name(ins.op) +
                                ") is live after its family was lowered");
                break;
            // The Low dialect: an op only of a lowered family, in the shape spv_serialize.cpp spells.
            case Op::LowTuple:
                if (!m.low_families || ins.ty != Ty::Tuple || ins.nresults < 1 || ins.nresults > 4)
                    return fail("LowTuple %" + std::to_string(id) + " is not a tuple of 1..4 lowered values");
                for (uint32_t k = 0; k < ins.nresults; k++)
                    if (!ins.args[k] || m.insts[ins.args[k]].ty == Ty::Void || m.insts[ins.args[k]].ty == Ty::Tuple)
                        return fail("LowTuple %" + std::to_string(id) + " element " + std::to_string(k) +
                                    " is not a value");
                break;
            case Op::LowAssume:
                if (!m.low_families || ins.ty != Ty::Void || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1)
                    return fail("LowAssume %" + std::to_string(id) + " expects one B1");
                break;
            case Op::LowLdsInside:
            case Op::LowLdsLoad:
            case Op::LowLdsStore:
            case Op::LowLdsAtomic: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Lds))
                    return fail(what + " in a module whose LDS family is not lowered");
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::U32)
                    return fail(what + " address is not U32");
                const bool wide = ins.sub == 8, sized = ins.sub == 2 || ins.sub == 4 || wide;
                const ValueId pred = ins.args[3];
                if (pred && m.insts[pred].ty != Ty::B1)
                    return fail(what + " pred is not B1");
                if (ins.op == Op::LowLdsInside && (ins.ty != Ty::B1 || !sized))
                    return fail(what + " expects a width of 2, 4 or 8 and a B1 result");
                if (ins.op == Op::LowLdsLoad &&
                    (!sized || pred || (wide ? ins.ty != Ty::Tuple || ins.nresults != 2 : ins.ty != Ty::U32)))
                    return fail(what + " expects a width of 2 or 4 (U32) or 8 (Tuple of 2) and no pred");
                if (ins.op == Op::LowLdsStore &&
                    (ins.ty != Ty::Void || !sized || !ins.args[1] || (ins.args[2] != 0) != wide))
                    return fail(what + " expects Void, a width of 2, 4 or 8, and a second dword only at 8");
                if (ins.op == Op::LowLdsAtomic) {
                    const AtomicOp a = AtomicOp(ins.sub);
                    if ((ins.ty != Ty::U32 && ins.ty != Ty::Void) || !ins.args[1] || a > AtomicOp::CmpSwap ||
                        a == AtomicOp::FMin || a == AtomicOp::FMax || (ins.args[2] != 0) != (a == AtomicOp::CmpSwap))
                        return fail(what + " expects an integer AtomicOp, with a second operand only for CmpSwap");
                }
                break;
            }
            case Op::LowAddr48: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::U64)
                    return fail(what + " address is not U64");
                if (ins.ty != Ty::U64)
                    return fail(what + " expects a U64 result");
                break;
            }
            case Op::LowDescDecode: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool words = ins.ty == Ty::Tuple && ins.nresults == 4;
                for (int k = 0; k < 3; k++)
                    words = words && ins.args[k] && m.insts[ins.args[k]].ty == Ty::U32;
                if (!words)
                    return fail(what + " is not a Tuple of 4 from three descriptor words");
                break;
            }
            case Op::LowHeapBase:
                if (!(m.low_families & Low_Buf) || ins.ty != Ty::U64 || ins.sub > 1)
                    return fail("low_heap_base %" + std::to_string(id) +
                                " is not one of the two heaps, in a module whose buffer family is lowered");
                break;
            case Op::LowGuardedLoad: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                const uint64_t align = ins.imm >> kLowGuardedAlignShift & 0xff;
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                if (ins.ty != Ty::Tuple || ins.sub < 2 || ins.sub > 16 || ins.nresults != ins.sub ||
                    !is(ins.args[0], Ty::U64) || !is(ins.args[1], Ty::B1) ||
                    (ins.args[2] && !is(ins.args[2], Ty::B1)) || ins.extra.size() != 2 || !is(ins.extra[0], Ty::U32) ||
                    !is(ins.extra[1], Ty::U32) || (align != 4 && align != 8 && align != 16) || (ins.imm & 3))
                    return fail(what +
                                " is not 2..16 dwords at a base under a guard, with the descriptor's words 1 and 2");
                break;
            }
            case Op::LowBufAddr:
            case Op::LowBufLoad: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool shape = ins.ty == Ty::Tuple;
                if (ins.op == Op::LowBufAddr) {
                    const size_t counted = (ins.imm & kLowBufAddrCounted) ? 1u : 0u; // the last operand
                    const size_t own = ins.extra.size() - ((ins.sub & kLowBufOkDyn) ? 1u : 0u) - counted;
                    shape = shape && ins.nresults == 3 && own == 5u && (!counted || is(ins.extra.back(), Ty::U32)) &&
                            (!(ins.sub & kLowBufOkDyn) || is(ins.extra[ins.extra.size() - 1 - counted], Ty::U32));
                    for (int k = 0; k < 4 && shape; k++)
                        shape = is(ins.args[k], Ty::U32);
                    shape = shape && is(ins.extra[0], Ty::U32) && is(ins.extra[1], Ty::U32) &&
                            is(ins.extra[2], Ty::U32) && is(ins.extra[3], Ty::B1) && is(ins.extra[4], Ty::U64);
                } else {
                    shape = shape && ins.sub >= 1 && ins.sub <= 4 && ins.nresults == ins.sub &&
                            is(ins.args[0], Ty::U64) && (!ins.args[1] || is(ins.args[1], Ty::U32)) &&
                            (!ins.args[2] || is(ins.args[2], Ty::B1)) && is(ins.args[3], Ty::B1) &&
                            ins.extra.size() == 1u && is(ins.extra[0], Ty::U32);
                }
                if (!shape)
                    return fail(what + " is not a buffer address with its bounds, or a load of 1..4 dwords at one");
                break;
            }
            case Op::LowFmtField:
                if (!(m.low_families & Low_Buf) || ins.ty != Ty::U32 || !ins.args[0] ||
                    m.insts[ins.args[0]].ty != Ty::U64)
                    return fail("low_fmt_field %" + std::to_string(id) + " is not a U32 field of a format record");
                break;
            case Op::LowBufLoadFmt: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool shape = ins.ty == Ty::Tuple && ins.sub >= 1 && ins.sub <= 4 && is(ins.args[0], Ty::U64) &&
                             (!ins.args[1] || is(ins.args[1], Ty::B1)) && is(ins.args[3], Ty::B1) &&
                             ins.extra.size() == 3u && is(ins.extra[0], Ty::U32) && is(ins.extra[1], Ty::U32) &&
                             ((ins.imm & kLowBufFmtKnown) ? !ins.args[2]
                                                          : is(ins.args[2], Ty::U64) && is(ins.extra[2], Ty::U32));
                if (!shape)
                    return fail(what + " is not a formatted load at a buffer address, of a known format or a record's");
                break;
            }
            case Op::LowBufStore:
            case Op::LowBufAtomic: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                const bool pred = (ins.imm & kLowBufAccPred) != 0;
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool shape = is(ins.args[0], Ty::U64);
                if (ins.op == Op::LowBufStore) {
                    shape = shape && ins.ty == Ty::Void && ins.sub >= 1 && ins.sub <= 4 &&
                            (!ins.args[1] || is(ins.args[1], Ty::U32)) && (!ins.args[2] || is(ins.args[2], Ty::B1)) &&
                            ins.extra.size() == 1u + ins.sub && is(ins.extra[0], Ty::U32) &&
                            pred == is(ins.args[3], Ty::B1);
                } else {
                    shape = shape && (ins.ty == Ty::Tuple || ins.ty == Ty::Void) &&
                            AtomicOp(ins.sub) <= AtomicOp::CmpSwap && is(ins.args[1], Ty::B1) &&
                            is(ins.args[2], Ty::U32) && ins.extra.size() == (pred ? 1u : 0u) &&
                            (!pred || is(ins.extra.back(), Ty::B1));
                }
                if (!shape)
                    return fail(what + " is not a store of 1..4 dwords, or an atomic, at a buffer address");
                break;
            }
            case Op::LowLimitLoad: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool shape = ins.ty == Ty::Tuple && ins.sub >= 1 && ins.sub <= 16 && ins.nresults == ins.sub &&
                             is(ins.args[0], Ty::U64) && is(ins.args[1], Ty::U32) && is(ins.args[2], Ty::U32) &&
                             ins.extra.size() == 5u && is(ins.extra[0], Ty::U32) && is(ins.extra[1], Ty::U32) &&
                             is(ins.extra[2], Ty::B1) && (!ins.extra[3] || is(ins.extra[3], Ty::B1)) && ins.extra[4] &&
                             m.insts[ins.extra[4]].op == Op::Const32;
                uint32_t c = 0;
                if (shape && (ins.imm & kLowLimitConst))
                    shape = m.is_const32(ins.extra[0], c) && m.is_const32(ins.extra[1], c);
                if (!shape)
                    return fail(what + " is not 1..16 dwords at a base and an offset with the limit's words");
                break;
            }
            case Op::LowBlockLoad: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Buf) || m.compute_shell)
                    return fail(what + " outside a native shell whose buffer family is lowered");
                if (ins.ty != Ty::Tuple || ins.sub < 1 || ins.sub > 16 || ins.nresults != ins.sub ||
                    (ins.imm >> 32) > 3)
                    return fail(what + " is not 1..16 words of one of the four uniform blocks");
                break;
            }
            case Op::LowIf:
            case Op::LowElse:
            case Op::LowEndIf:
            case Op::LowMerge: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & (Low_Buf | Low_Img)))
                    return fail(what + " in a module with neither buffer nor image family lowered");
                bool shape = false;
                switch (ins.op) {
                case Op::LowIf:
                    if (ins.imm & kLowIfSwitch3) {
                        shape =
                            ins.ty == Ty::Void && is(ins.args[0], Ty::U32) && !(ins.imm & (kLowIfExec | kLowIfOneArm));
                    } else if (ins.imm & kLowIfExec) {
                        shape = ins.ty == Ty::Void && (!ins.args[0] || is(ins.args[0], Ty::B1)) &&
                                (!ins.sub || (ins.imm & kLowIfOneArm));
                    } else {
                        shape = ins.ty == Ty::Void && is(ins.args[0], Ty::B1);
                    }
                    break;
                case Op::LowElse:
                case Op::LowEndIf:
                    shape = ins.ty == Ty::Void;
                    break;
                default: { // LowMerge
                    const auto ok_arm = [&](ValueId v) {
                        return ins.ty == Ty::Tuple ? (is(v, Ty::Tuple) && m.insts[v].nresults == ins.sub)
                                                   : is(v, ins.ty);
                    };
                    if (ins.ty == Ty::Void)
                        break;
                    if (ins.ty == Ty::Tuple && (ins.sub < 1 || ins.nresults != ins.sub))
                        break;
                    if (!ok_arm(ins.args[0]))
                        break;
                    if (ins.args[1])
                        shape = ok_arm(ins.args[1]) && (!ins.args[2] || ok_arm(ins.args[2]));
                    else
                        shape = !ins.args[2]; // 1-arm LowMerge (args[1] == 0 means zero on false path)
                    break;
                }
                }
                if (!shape)
                    return fail(what + " has not the operands its op takes");
                break;
            }
            case Op::LowWitUse:
            case Op::LowSlotLoad:
            case Op::LowSlotStore: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf) || m.compute_shell)
                    return fail(what + " outside a native shell whose buffer family is lowered");
                bool shape = false;
                switch (ins.op) {
                case Op::LowWitUse:
                    shape = ins.ty == Ty::Tuple && ins.nresults == 3 && ins.sub >= 1 && ins.sub <= 4 &&
                            is(ins.args[0], Ty::U32) && is(ins.args[1], Ty::U32) && is(ins.args[2], Ty::B1) &&
                            is(ins.args[3], Ty::U32) && ins.extra.size() == 2 && is(ins.extra[0], Ty::B1) &&
                            is(ins.extra[1], Ty::B1);
                    break;
                case Op::LowSlotLoad:
                    shape = ins.ty == Ty::Tuple && ins.sub >= 1 && ins.nresults == ins.sub &&
                            is(ins.args[0], Ty::U32) && is(ins.args[1], Ty::U32) &&
                            ((ins.imm & kLowSlotRecords)
                                 ? ins.sub <= 4 && is(ins.args[2], Ty::B1) && is(ins.args[3], Ty::U64) &&
                                       ins.extra.size() == 4 && ins.extra[0] && is(ins.extra[1], Ty::U32) &&
                                       is(ins.extra[2], Ty::U32) && (!ins.extra[3] || is(ins.extra[3], Ty::B1))
                                 : ins.sub <= 16 && is(ins.args[2], Ty::U32) && ins.extra.empty());
                    break;
                default: // LowSlotStore
                    shape = ins.ty == Ty::Void && ins.sub >= 1 && ins.sub <= 4 && is(ins.args[0], Ty::U32) &&
                            is(ins.args[1], Ty::B1) && is(ins.args[2], Ty::U64) && ins.extra.size() == 3u + ins.sub &&
                            is(ins.extra[1], Ty::U32) && is(ins.extra[2], Ty::U32) && (ins.imm & kLowSlotRecords);
                    for (size_t k = 3; k < ins.extra.size() && shape; k++)
                        shape = ins.extra[k] != 0;
                    break;
                }
                if (!shape)
                    return fail(what + " has not the operands its op takes");
                break;
            }
            case Op::LowWitness: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Buf) || m.compute_shell)
                    return fail(what + " outside a native shell whose buffer family is lowered");
                using native_buf::ViewKind;
                const bool texel = ins.imm == uint64_t(ViewKind::UniformTexelBuffer) ||
                                   ins.imm == uint64_t(ViewKind::StorageTexelBuffer);
                bool shape = ins.ty == Ty::Tuple &&
                             (texel ? ins.nresults == 5
                                    : ins.nresults == 6 && (ins.imm == uint64_t(ViewKind::StorageBufferReadOnly) ||
                                                            ins.imm == uint64_t(ViewKind::StorageBufferReadWrite)));
                for (int k = 0; k < 4 && shape; k++)
                    shape = ins.args[k] && m.insts[ins.args[k]].ty == Ty::U32;
                if (!shape)
                    return fail(what + " is not the witness of a descriptor's four words as a native binding");
                break;
            }
            case Op::LowFmtLoadFn:
            case Op::LowFmtStoreFn:
            case Op::LowFmtLoadConst:
            case Op::LowFmtStoreConst:
            case Op::LowTexelLoad:
            case Op::LowTexelStore: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                bool shape = false;
                if (ins.op == Op::LowTexelLoad) {
                    shape = ins.ty == Ty::Tuple && ins.sub >= 1 && ins.sub <= 4 && ins.nresults == ins.sub &&
                            is(ins.args[0], Ty::U32) && is(ins.args[1], Ty::U32) && is(ins.args[2], Ty::U32) &&
                            is(ins.args[3], Ty::U32) && ins.extra.size() == 2 &&
                            (!ins.extra[0] || is(ins.extra[0], Ty::B1)) && ins.extra[1] &&
                            m.insts[ins.extra[1]].op == Op::LowWitness && m.insts[ins.extra[1]].nresults == 5;
                } else if (ins.op == Op::LowTexelStore) {
                    shape = ins.ty == Ty::Void && is(ins.args[0], Ty::U32) && is(ins.args[1], Ty::U32) &&
                            is(ins.args[2], Ty::U32) && ins.extra.size() == 4;
                    for (size_t k = 0; k < ins.extra.size() && shape; k++)
                        shape = ins.extra[k] != 0;
                } else {
                    const bool store = ins.op == Op::LowFmtStoreFn || ins.op == Op::LowFmtStoreConst;
                    const bool fn = ins.op == Op::LowFmtLoadFn || ins.op == Op::LowFmtStoreFn;
                    // five (a function's: index, two offsets, record, exec; a known format's: the access's four
                    // and the base), then a store's channels, a load's old destination, the range, the counted
                    // record count
                    const size_t own = 5u + (store ? 4u : 0u) + ((ins.imm & kLowFmtOld) ? 1u : 0u) +
                                       ((!fn && (ins.imm & kLowBufAddrCounted)) ? 1u : 0u);
                    // (16-bit channels come packed two a dword: fewer results than channels)
                    shape = (store ? ins.ty == Ty::Void
                                   : ins.ty == Ty::Tuple && ins.sub >= 1 && ins.sub <= 4 && ins.nresults >= 1 &&
                                         ins.nresults <= ins.sub) &&
                            ins.extra.size() == own && !((ins.imm & kLowFmtOld) && store);
                    for (int k = 0; k < 4 && shape; k++)
                        shape = is(ins.args[k], Ty::U32);
                    for (size_t k = 0; k < 3 && shape; k++)
                        shape = is(ins.extra[k], Ty::U32);
                    if (shape)
                        shape = fn ? (!ins.extra[3] || is(ins.extra[3], Ty::U64)) &&
                                         (!ins.extra[4] || is(ins.extra[4], Ty::B1))
                                   : (!ins.extra[3] || is(ins.extra[3], Ty::B1)) &&
                                         (!ins.extra[4] || is(ins.extra[4], Ty::U64));
                }
                if (!shape)
                    return fail(what + " has not the operands its op takes");
                break;
            }
            case Op::LowCbvLoad:
            case Op::LowSsboLoad:
            case Op::LowSsboStore: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf) || m.compute_shell)
                    return fail(what + " outside a native shell whose buffer family is lowered");
                const bool store = ins.op == Op::LowSsboStore;
                const bool records = store || (ins.op == Op::LowSsboLoad && (ins.imm & kLowSsboRecords));
                bool shape = (ins.flags & (IF_Glc | IF_Dlc | IF_Short16)) == 0 && ins.sub >= 1 &&
                             ins.sub <= (records ? 4 : 16) &&
                             (store ? ins.ty == Ty::Void : ins.ty == Ty::Tuple && ins.nresults == ins.sub) &&
                             ins.extra.size() == (store     ? 4u + ins.sub
                                                  : records ? 4u
                                                            : 1u);
                for (int k = 0; k < 4 && shape; k++)
                    shape = is(ins.args[k], Ty::U32);
                for (size_t k = 0; k < ins.extra.size() && shape; k++)
                    shape = records && k == 3 ? (!ins.extra[k] || is(ins.extra[k], Ty::B1)) : ins.extra[k] != 0;
                if (shape && ins.op == Op::LowCbvLoad)
                    shape = uint32_t(ins.imm) != 0 && !(ins.imm >> (kLowNativeSlotShift + 8));
                if (shape && store)
                    shape = !(ins.imm & (kLowSsboReadOnly | kLowSsboRecords));
                if (!shape)
                    return fail(what + " is not an access of its dwords through a native binding");
                break;
            }
            case Op::LowDescFmt: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                if (ins.ty != Ty::U64 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::U32)
                    return fail(what + " is not a U64 from a descriptor's word 3");
                break;
            }
            case Op::LowImgClass:
                if (!(m.low_families & Low_Img) || ins.ty != Ty::U32 || !ins.args[0] ||
                    m.insts[ins.args[0]].ty != Ty::U32)
                    return fail("low_img_class %" + std::to_string(id) +
                                " is not the class of a word in a module whose image family is lowered");
                break;
            case Op::LowImgClassIs: // imm[4:2]: the form, of which 5 is the full class compared (no test of its own)
                if (!(m.low_families & Low_Img) || ins.ty != Ty::B1 || !ins.args[0] ||
                    m.insts[ins.args[0]].ty != Ty::U32 || (ins.imm & 3u) == 3u || ((ins.imm >> 2) & 7u) >= 5u)
                    return fail("low_img_class_is %" + std::to_string(id) +
                                " is not a test of a word's class in a module whose image family is lowered");
                break;
            case Op::LowImgCoord:
            case Op::LowImgLoad:
            case Op::LowImgUnpack4:
            case Op::LowImgStore:
            case Op::LowImgAtomic:
            case Op::LowImgResinfo:
            case Op::LowImgSampler:
            case Op::LowImgSamplePrep:
            case Op::LowImgQuadAny:
            case Op::LowImgQuadActive:
            case Op::LowImgSample:
            case Op::LowImgGather: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Img))
                    return fail(what + " in a module whose image family is not lowered");
                bool shape = false;
                switch (ins.op) {
                case Op::LowImgCoord:
                    shape = ins.ty == Ty::Tuple && ins.nresults == 3 && ins.sub >= 1 && ins.sub <= 4;
                    for (uint8_t k = 0; k < ins.sub && shape; k++)
                        shape = is(ins.args[k], Ty::U32);
                    break;
                case Op::LowImgLoad: {
                    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
                    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
                    const bool d16 = (ins.imm & kLowImgLoadD16) != 0;
                    const int ncomp = std::popcount(dmask);
                    const bool keep_odd = d16 && (ncomp & 1);
                    const bool v4 = !d16 && ncomp == 4;
                    shape = dmask != 0 && cls < 3u && ins.args[0] && m.insts[ins.args[0]].op == Op::LowImgCoord &&
                            is(ins.args[1], Ty::U32) && (keep_odd ? is(ins.args[2], Ty::U32) : !ins.args[2]) &&
                            (v4 ? ins.ty == Ty::U32x4 : (ins.ty == Ty::Tuple && ins.nresults >= 1));
                    break;
                }
                case Op::LowImgUnpack4:
                    shape = ins.ty == Ty::Tuple && ins.nresults >= 4 && is(ins.args[0], Ty::U32x4);
                    break;
                case Op::LowImgStore: {
                    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
                    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
                    shape = ins.ty == Ty::Void && dmask != 0 && cls < 3u && ins.args[0] &&
                            m.insts[ins.args[0]].op == Op::LowImgCoord && is(ins.args[1], Ty::U32) &&
                            ins.extra.size() == size_t(std::popcount(dmask));
                    for (ValueId v : ins.extra)
                        shape = shape && is(v, Ty::U32);
                    break;
                }
                case Op::LowImgAtomic: {
                    const AtomicOp aop = AtomicOp(ins.sub);
                    const bool is_cmp = aop == AtomicOp::CmpSwap;
                    const bool wide = (ins.imm & kLowImgAtomicWide) != 0;
                    shape = (ins.ty == Ty::Void || (ins.ty == Ty::Tuple && ins.nresults >= (wide ? 2 : 1))) &&
                            ins.args[0] && m.insts[ins.args[0]].op == Op::LowImgCoord && is(ins.args[1], Ty::U32) &&
                            is(ins.args[2], Ty::U32) && ((is_cmp || wide) ? is(ins.args[3], Ty::U32) : !ins.args[3]);
                    break;
                }
                case Op::LowImgResinfo: {
                    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
                    const size_t ncomp = size_t(std::popcount(dmask));
                    shape = ins.ty == Ty::Tuple && dmask != 0 && ins.nresults >= ncomp && is(ins.args[0], Ty::U32) &&
                            is(ins.args[1], Ty::U32) && is(ins.args[2], Ty::U32) && is(ins.args[3], Ty::U32) &&
                            ins.extra.size() == 2u + ncomp;
                    for (ValueId v : ins.extra)
                        shape = shape && is(v, Ty::U32);
                    break;
                }
                case Op::LowImgSampler:
                    shape = ins.ty == Ty::U32 && ins.imm < m.low_samplers.size() && ins.extra.size() <= 1u &&
                            (ins.extra.empty() || is(ins.extra[0], Ty::B1));
                    break;
                case Op::LowImgSamplePrep:
                    shape = ins.ty == Ty::Tuple && ins.nresults == 1 && !ins.extra.empty();
                    for (ValueId v : ins.extra)
                        shape = shape && is(v, Ty::U32);
                    break;
                case Op::LowImgQuadAny:
                    shape = ins.ty == Ty::B1 && is(ins.args[0], Ty::B1);
                    break;
                case Op::LowImgQuadActive:
                    shape = ins.ty == Ty::U32 && is(ins.args[0], Ty::B1) && is(ins.args[1], Ty::U32);
                    break;
                case Op::LowImgSample: {
                    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
                    const bool d16 = (ins.imm & kLowImgSampleD16) != 0;
                    const bool keep_odd = d16 && (std::popcount(dmask) & 1);
                    shape = ins.ty == Ty::Tuple && dmask != 0 && ins.nresults >= 1 && ins.args[0] &&
                            m.insts[ins.args[0]].op == Op::LowImgSamplePrep && is(ins.args[1], Ty::U32) &&
                            is(ins.args[2], Ty::U32) && (keep_odd ? is(ins.args[3], Ty::U32) : !ins.args[3]) &&
                            (ins.extra.empty() ||
                             (ins.extra.size() == 2u && is(ins.extra[0], Ty::U32) && is(ins.extra[1], Ty::U32)));
                    break;
                }
                default: { // LowImgGather
                    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
                    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
                    const bool d16 = (ins.imm & kLowImgGatherD16) != 0;
                    const ImgSampleKind sk = ImgSampleKind(ins.sub);
                    const bool has_lod = sk == ImgSampleKind::Gather4L || sk == ImgSampleKind::Gather4LO;
                    const bool v4 = !has_lod && !d16;
                    shape = std::popcount(dmask) == 1 && cls < 3u && ins.args[0] &&
                            m.insts[ins.args[0]].op == Op::LowImgSamplePrep && is(ins.args[1], Ty::U32) &&
                            is(ins.args[2], Ty::U32) && (has_lod ? is(ins.args[3], Ty::U32) : !ins.args[3]) &&
                            (v4 ? ins.ty == Ty::U32x4 : (ins.ty == Ty::Tuple && ins.nresults >= 1));
                    break;
                }
                }
                if (!shape)
                    return fail(what + " has not the operands its op takes");
                break;
            }
            case Op::LowRootWord:
            case Op::LowDescExtent: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (!(m.low_families & (ins.op == Op::LowRootWord ? Low_Buf | Low_Img : uint32_t(Low_Buf))))
                    return fail(what + " in a module whose buffer family is not lowered");
                if (ins.op == Op::LowRootWord
                        ? ins.ty != Ty::U32 || (ins.imm & 0xff) > 3
                        : ins.ty != Ty::B1 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::U32 ||
                              (ins.args[1] != 0) == ((ins.imm >> 32) != 0))
                    return fail(what + " is not a root word, or an extent test with one source of the stride");
                break;
            }
            case Op::LowAddrAdd:
            case Op::LowCodeLoad:
            case Op::LowMemLoad:
            case Op::LowMemStore:
            case Op::LowMemAtomic: {
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                const auto is = [&](ValueId v, Ty ty) { return v && m.insts[v].ty == ty; };
                if (!(m.low_families & Low_Buf))
                    return fail(what + " in a module whose buffer family is not lowered");
                if (!is(ins.args[0], Ty::U64))
                    return fail(what + " address is not U64");
                if (ins.op == Op::LowAddrAdd && (ins.ty != Ty::U64 || (ins.args[1] && !is(ins.args[1], Ty::U32))))
                    return fail(what + " expects a U64 and a U32 or none, and gives a U64");
                if (ins.op != Op::LowAddrAdd && ins.op != Op::LowCodeLoad && !is(ins.args[1], Ty::B1))
                    return fail(what + " pred is not B1");
                const bool wide = (ins.op == Op::LowMemLoad && (ins.imm & (kLowMemInPlace | kLowMemScalar))) ||
                                  (ins.op == Op::LowCodeLoad && (ins.imm & kLowMemScalar));
                const bool words = ins.sub >= 1 && ins.sub <= (wide ? 16 : 4);
                if ((ins.op == Op::LowCodeLoad || ins.op == Op::LowMemLoad) &&
                    (ins.ty != Ty::Tuple || !words || ins.nresults != ins.sub))
                    return fail(what + " expects 1..4 words (to 16 in place or scalar) and a Tuple of as many");
                if (ins.op == Op::LowMemLoad && ((ins.imm & kLowMemCode) != 0) != is(ins.args[2], Ty::U64))
                    return fail(what + " names a game address exactly when it may read the program's own words");
                if (ins.op == Op::LowMemStore && (ins.ty != Ty::Void || !words || ins.extra.size() != ins.sub))
                    return fail(what + " expects 1..4 words to store");
                if (ins.op == Op::LowMemAtomic &&
                    ((ins.ty != Ty::Tuple && ins.ty != Ty::Void) || AtomicOp(ins.sub) > AtomicOp::CmpSwap))
                    return fail(what + " expects an AtomicOp and a Tuple or Void result");
                break;
            }
            case Op::Dpp16:
                if (ins.ty != Ty::Tuple || ins.nresults != 2)
                    return fail("Dpp16 %" + std::to_string(id) + " must return Tuple(U32, B1)");
                if (!ins.args[1] || m.insts[ins.args[1]].ty != Ty::Mask)
                    return fail("Dpp16 %" + std::to_string(id) + " args[1] must be exec Mask");
                break;
            case Op::Dpp8:
                if (!ins.args[1] || m.insts[ins.args[1]].ty != Ty::Mask)
                    return fail("Dpp8 %" + std::to_string(id) + " args[1] must be exec Mask");
                break;
            case Op::FOutMod:
                if (ins.ty != Ty::F32 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::F32 || ins.sub < 1 ||
                    ins.sub > 3)
                    return fail("FOutMod %" + std::to_string(id) + " invalid type or sub");
                break;
            case Op::FClamp01:
                if (ins.ty != Ty::F32 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::F32)
                    return fail("FClamp01 %" + std::to_string(id) + " expects F32 -> F32");
                break;
            case Op::FAbs:
            case Op::FNeg:
                if (ins.ty != Ty::F32 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::F32)
                    return fail(std::string(op_name(ins.op)) + " %" + std::to_string(id) + " expects F32 -> F32");
                break;
            case Op::RayQuery:
                if (ins.ty != Ty::Tuple || (ins.nresults != 2 && ins.nresults != 10))
                    return fail("RayQuery %" + std::to_string(id) + " must return Tuple(2 or 10 U32)");
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1)
                    return fail("RayQuery %" + std::to_string(id) + " args[0] must be exec B1");
                if (ins.extra.size() != 8)
                    return fail("RayQuery %" + std::to_string(id) + " must have 8 ray F32 extra operands");
                for (ValueId ev : ins.extra)
                    if (!ev || m.insts[ev].ty != Ty::F32)
                        return fail("RayQuery %" + std::to_string(id) + " extra operands must be F32");
                break;
            case Op::RayQueryInit:
                if (ins.ty != Ty::B1)
                    return fail("RayQueryInit %" + std::to_string(id) + " must return B1");
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1)
                    return fail("RayQueryInit %" + std::to_string(id) + " args[0] must be exec B1");
                if (ins.extra.size() != 8)
                    return fail("RayQueryInit %" + std::to_string(id) + " must have 8 ray F32 extra operands");
                for (ValueId ev : ins.extra)
                    if (!ev || m.insts[ev].ty != Ty::F32)
                        return fail("RayQueryInit %" + std::to_string(id) + " extra operands must be F32");
                break;
            case Op::RayQueryProceed:
                if (ins.ty != Ty::B1 || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1 || !ins.args[1] ||
                    m.insts[ins.args[1]].ty != Ty::B1)
                    return fail("RayQueryProceed %" + std::to_string(id) + " invalid types");
                break;
            case Op::RayQueryConfirm:
                if (ins.ty != Ty::Void || !ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1 || !ins.args[1] ||
                    m.insts[ins.args[1]].ty != Ty::B1)
                    return fail("RayQueryConfirm %" + std::to_string(id) + " invalid types");
                break;
            case Op::RayQueryInfo:
                if (ins.ty != Ty::Tuple || (ins.nresults != 10 && ins.nresults != 22 && ins.nresults != 31))
                    return fail("RayQueryInfo %" + std::to_string(id) + " must return Tuple(10, 22, or 31 U32)");
                if (!ins.args[0] || m.insts[ins.args[0]].ty != Ty::B1 || !ins.args[1] ||
                    m.insts[ins.args[1]].ty != Ty::B1 || !ins.args[2] || m.insts[ins.args[2]].ty != Ty::F32)
                    return fail("RayQueryInfo %" + std::to_string(id) + " invalid operands");
                break;
            default:
                break;
            }
        }
        // Verify terminator
        const IrInst& tm = m.insts[B.term];
        if (tm.op == Op::CondBranch) {
            if (!tm.args[0] || !check_use(b, pos[B.term], tm.args[0], B.term, false, 0))
                return false;
            if (m.insts[tm.args[0]].ty != Ty::B1)
                return fail("CondBranch %" + std::to_string(B.term) + " condition is not B1");
            const BlockId t0 = BlockId(tm.imm & 0xffffffffu);
            const BlockId t1 = BlockId(tm.imm >> 32);
            if (t0 >= nb || t1 >= nb)
                return fail("CondBranch %" + std::to_string(B.term) + " target out of range");
        } else if (tm.op == Op::Branch) {
            const BlockId t0 = BlockId(tm.imm & 0xffffffffu);
            if (t0 >= nb)
                return fail("Branch %" + std::to_string(B.term) + " target out of range");
        }
    }
    // Selections inside a block (LowIf .. LowElse .. LowEndIf): each closed in the block it opens in, a LowElse for
    // every one that is not a guard/1-arm (two LowElse for kLowIfSwitch3), LowMerges right after the LowEndIf of one
    // that merges. A value made in an arm is read in that arm (or one inside it) only, but for the LowMerge that names
    // it as its arm's.
    {
        std::vector<uint32_t> arm_of(ni, 0), inside{0}; // an arm's number (0: no arm), and the arm it is inside
        struct Open {
            uint32_t arms[3] = {};
            uint32_t num_arms = 0;
            bool one_arm = false, switch3 = false, merges = false;
        };
        const auto reads = [&](ValueId v, uint32_t from) {
            if (!v || v >= ni || !arm_of[v])
                return true;
            for (uint32_t a = from; a; a = inside[a])
                if (a == arm_of[v])
                    return true;
            return false;
        };
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            std::vector<Open> open;
            Open closed;
            bool after_close = false;
            uint32_t cur = 0;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                const std::string what = std::string(op_name(ins.op)) + " %" + std::to_string(id);
                if (ins.op == Op::LowMerge) {
                    bool ok = after_close && closed.merges && ins.args[0] && arm_of[ins.args[0]] == closed.arms[0];
                    if (closed.one_arm)
                        ok = ok && !ins.args[1] && !ins.args[2];
                    else if (closed.switch3)
                        ok = ok && ins.args[1] && arm_of[ins.args[1]] == closed.arms[1] && ins.args[2] &&
                             arm_of[ins.args[2]] == closed.arms[2];
                    else
                        ok = ok && ins.args[1] && arm_of[ins.args[1]] == closed.arms[1] && !ins.args[2];
                    if (!ok)
                        return fail(what + " does not name a value of each arm of the selection before it");
                    arm_of[id] = cur;
                    continue;
                }
                after_close = false;
                for (int k = 0; k < 4; k++)
                    if (!reads(ins.args[k], cur))
                        return fail(what + " reads a value made in an arm it is not in");
                for (ValueId v : ins.extra)
                    if (!reads(v, cur))
                        return fail(what + " reads a value made in an arm it is not in");
                if (ins.op == Op::LowIf) {
                    inside.push_back(cur);
                    cur = uint32_t(inside.size() - 1);
                    const bool one = (ins.imm & (kLowIfExec | kLowIfOneArm)) != 0;
                    const bool sw3 = (ins.imm & kLowIfSwitch3) != 0;
                    open.push_back({{cur, 0, 0}, 1, one, sw3, ins.sub != 0});
                } else if (ins.op == Op::LowElse) {
                    const uint32_t max_arms = (!open.empty() && open.back().switch3) ? 3u : 2u;
                    if (open.empty() || open.back().one_arm || open.back().num_arms >= max_arms)
                        return fail(what + " outside a selection that takes one");
                    inside.push_back(inside[open.back().arms[0]]);
                    cur = uint32_t(inside.size() - 1);
                    open.back().arms[open.back().num_arms++] = cur;
                } else if (ins.op == Op::LowEndIf) {
                    const uint32_t want_arms = open.empty()          ? 0u
                                               : open.back().one_arm ? 1u
                                               : open.back().switch3 ? 3u
                                                                     : 2u;
                    if (open.empty() || open.back().num_arms != want_arms)
                        return fail(what + " closes no selection, or one with wrong number of LowElse arms");
                    closed = open.back();
                    open.pop_back();
                    cur = inside[closed.arms[0]];
                    after_close = true;
                } else {
                    arm_of[id] = cur;
                }
            }
            if (!open.empty())
                return fail("a selection left open at the end of blk " + std::to_string(b));
        }
        // Ensure no High image accesses survive in outlined functions either when Low_Img is set.
        if (m.low_families & Low_Img) {
            for (const OutlinedFn& fn : m.outlined) {
                for (BlockId b : fn.blocks) {
                    if (b >= nb)
                        continue;
                    for (ValueId id : m.blocks[b].body) {
                        const IrInst& ins = m.insts[id];
                        if (ins.flags & IF_Dead)
                            continue;
                        if (ins.op == Op::ImgSample || ins.op == Op::ImgLoad || ins.op == Op::ImgStore ||
                            ins.op == Op::ImgGetResinfo || ins.op == Op::ImgAtomic)
                            return fail("image access %" + std::to_string(id) + " (" + op_name(ins.op) +
                                        ") is live in outlined function after its family was lowered");
                    }
                }
            }
        }
        for (BlockId b : m.rpo) { // what stands outside every arm
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis)
                for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                    if (!reads(m.insts[pid].extra[k], 0))
                        return fail("Phi %" + std::to_string(pid) + " reads a value made in an arm");
            if (B.term) {
                for (int k = 0; k < 4; k++)
                    if (!reads(m.insts[B.term].args[k], 0))
                        return fail("the terminator of blk " + std::to_string(b) + " reads a value made in an arm");
                for (ValueId v : m.insts[B.term].extra)
                    if (!reads(v, 0))
                        return fail("the terminator of blk " + std::to_string(b) + " reads a value made in an arm");
            }
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        if (sr.block >= nb || !in_rpo[sr.block])
            return fail("shell_returns references invalid block " + std::to_string(sr.block));
        const ValueId term_id = m.blocks[sr.block].term;
        const uint32_t use_ord = pos[term_id];
        if (!sr.exec || !check_use(sr.block, use_ord, sr.exec, term_id, false, 0) || m.insts[sr.exec].ty != Ty::Mask)
            return fail("shell_returns exec invalid in blk " + std::to_string(sr.block));
        if (sr.scc && (!check_use(sr.block, use_ord, sr.scc, term_id, false, 0) || m.insts[sr.scc].ty != Ty::B1))
            return fail("shell_returns scc invalid in blk " + std::to_string(sr.block));
        for (const auto& [r, v] : sr.regs) {
            if (!check_use(sr.block, use_ord, v, term_id, false, 0) || m.insts[v].ty != Ty::U32)
                return fail("shell_returns reg " + std::to_string(r) + " invalid in blk " + std::to_string(sr.block));
        }
    }
    return true;
}

} // namespace xlat::ir
