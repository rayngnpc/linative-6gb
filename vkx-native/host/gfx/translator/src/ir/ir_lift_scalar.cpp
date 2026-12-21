// The lifter (ir_lift.cpp): scalar instructions: masks and lanes, SALU, scalar memory.
#include "ir_lift_impl.h"

namespace xlat::ir::lift {

using namespace xlat::isa;

// Masks & Lanes: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_masks(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_s_mov_b64: {
        if (i.dst == kExec) {
            write_exec(b, src_mask(b, i, i.src[0]));
        } else if (i.src[0] == kExec || i.dst == kVcc || i.src[0] == kVcc || is_live_mask_pair(b, i.src[0])) {
            write_mask(b, i.dst, src_mask(b, i, i.src[0])); // vcc stays a lane mask
        } else {
            uint64_t c64v = 0;
            if (inline_const64(i.src[0], c64v, false) && (c64v == 0 || c64v == ~0ull)) {
                write_mask(b, i.dst, m.cmask(c64v != 0));
            } else {
                ValueId v = src64(b, i, i.src[0]);
                write_u32(b, i.dst, un(b, Op::Lo32, Ty::U32, v, i.off));
                write_u32(b, i.dst + 1, un(b, Op::Hi32, Ty::U32, v, i.off));
            }
        }
        return true;
    }
    case I_s_and_b64:
    case I_s_or_b64:
    case I_s_xor_b64:
    case I_s_andn2_b64: {
        Op mop = op == I_s_and_b64   ? Op::MaskAnd
                 : op == I_s_or_b64  ? Op::MaskOr
                 : op == I_s_xor_b64 ? Op::MaskXor
                                     : Op::MaskAndN2;
        ValueId r = bin(b, mop, Ty::Mask, src_mask(b, i, i.src[0]), src_mask(b, i, i.src[1]), i.off);
        write_mask(b, i.dst, r);
        set_scc_mask_any(b, r, i.off);
        return true;
    }
    case I_s_not_b64: {
        ValueId r = un(b, Op::MaskNot, Ty::Mask, src_mask(b, i, i.src[0]), i.off);
        write_mask(b, i.dst, r);
        set_scc_mask_any(b, r, i.off);
        return true;
    }
    case I_s_bfm_b64: {
        m.uses_lane_id = true;
        ValueId r = bin(b, Op::MaskBfm, Ty::Mask, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off);
        write_mask(b, i.dst, r);
        return true;
    }
    case I_s_cselect_b64: {
        ValueId scc = read_scc(b);
        if (i.dst == kExec || is_live_mask_pair(b, i.src[0]) || is_live_mask_pair(b, i.src[1])) {
            ValueId r =
                tri(b, Op::MaskSelect, Ty::Mask, scc, src_mask(b, i, i.src[0]), src_mask(b, i, i.src[1]), i.off);
            write_mask(b, i.dst, r);
        } else {
            ValueId v0 = src64(b, i, i.src[0]), v1 = src64(b, i, i.src[1]);
            ValueId r = tri(b, Op::Select, Ty::U64, scc, v0, v1, i.off);
            write_u32(b, i.dst, un(b, Op::Lo32, Ty::U32, r, i.off));
            write_u32(b, i.dst + 1, un(b, Op::Hi32, Ty::U32, r, i.off));
        }
        return true;
    }
    case I_s_and_saveexec_b32:
    case I_s_and_saveexec_b64:
    case I_s_or_saveexec_b32:
    case I_s_or_saveexec_b64: {
        ValueId old_e = read_exec(b);
        ValueId s0 = src_mask(b, i, i.src[0]);
        const Op mop = (op == I_s_or_saveexec_b32 || op == I_s_or_saveexec_b64) ? Op::MaskOr : Op::MaskAnd;
        ValueId ne = bin(b, mop, Ty::Mask, old_e, s0, i.off);
        write_mask(b, i.dst, old_e);
        write_exec(b, ne);
        set_scc_mask_any(b, ne, i.off);
        return true;
    }
    case I_s_andn2_wrexec_b32:
    case I_s_andn2_wrexec_b64: {
        ValueId old_e = read_exec(b);
        ValueId s0 = src_mask(b, i, i.src[0]);
        ValueId ne = bin(b, Op::MaskAndN2, Ty::Mask, s0, old_e, i.off);
        write_mask(b, i.dst, ne);
        write_exec(b, ne);
        set_scc_mask_any(b, ne, i.off);
        return true;
    }
    case I_s_cmp_eq_u64:
    case I_s_cmp_lg_u64: {
        if (!cur_scc_live) {
            note_scc_write();
            return true;
        }
        if (is_live_mask_pair(b, i.src[0]) || is_live_mask_pair(b, i.src[1]) || i.src[0] == kExec ||
            i.src[1] == kExec || i.src[0] == kVcc || i.src[1] == kVcc) {
            ValueId a = src_mask(b, i, i.src[0]), c = src_mask(b, i, i.src[1]);
            write_scc(b, bin(b, op == I_s_cmp_eq_u64 ? Op::MaskEq : Op::MaskNe, Ty::B1, a, c, i.off));
        } else {
            ValueId a = src64(b, i, i.src[0]), c = src64(b, i, i.src[1]);
            write_scc(
                b, bin(b, Op::ICmp64, Ty::B1, a, c, i.off, uint8_t(op == I_s_cmp_eq_u64 ? CmpPred::EQ : CmpPred::NE)));
        }
        return true;
    }
    case I_s_wqm_b32:
    case I_s_wqm_b64: {
        ValueId r = un(b, Op::MaskWqm, Ty::Mask, src_mask(b, i, i.src[0]), i.off);
        write_mask(b, i.dst, r);
        set_scc_mask_any(b, r, i.off);
        return true;
    }
    case I_s_bcnt1_i32_b64: {
        ValueId r = un(b, Op::MaskPopCount, Ty::U32, src_mask(b, i, i.src[0]), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_ff1_i32_b64: {
        ValueId r = un(b, Op::MaskFirstOne, Ty::U32, src_mask(b, i, i.src[0]), i.off);
        write_u32(b, i.dst, r);
        return true;
    }
    case I_v_readfirstlane_b32: {
        ValueId r = bin(b, Op::ReadFirstLane, Ty::U32, src32(b, i, i.src[0]), read_exec(b), i.off);
        write_u32(b, i.dst, r);
        return true;
    }
    case I_v_readlane_b32: {
        ValueId r = bin(b, Op::ReadLane, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off);
        write_u32(b, i.dst, r);
        return true;
    }
    case I_v_writelane_b32: {
        // Unconditional write to one lane of dst VGPR (ignores exec!)
        ValueId oldv = read_u32(b, i.dst);
        ValueId r = tri(b, Op::WriteLane, Ty::U32, oldv, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off);
        write_u32(b, i.dst, r);
        return true;
    }
    case I_v_permlanex16_b32: {
        IrInst pm;
        pm.op = Op::PermLaneX16;
        pm.ty = Ty::U32;
        pm.args[0] = read_u32(b, i.dst);
        pm.args[1] = src32(b, i, i.src[0]);
        pm.args[2] = src32(b, i, i.src[1]);
        pm.args[3] = src32(b, i, i.src[2]);
        pm.imm = uint64_t(i.opsel()); // fi / bound_ctrl bits live in VOP3 opsel field
        pm.extra = {read_exec(b)};
        vout(b, i, emit(b, std::move(pm), i.off), false);
        return true;
    }
    case I_ds_swizzle_b32: {
        if (i.ds_gds())
            return fail(Reason::unsupported_form, &i, "GDS");
        ValueId r = bin(b, Op::DsSwizzle, Ty::U32, src32(b, i, i.src[0]), read_exec(b), i.off, 0, i.ds_offset16());
        vout(b, i, r, false);
        return true;
    }
    case I_ds_bpermute_b32: {
        if (i.ds_gds())
            return fail(Reason::unsupported_form, &i, "GDS");
        ValueId r = tri(b, Op::DsBpermute, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), read_exec(b), i.off,
                        0, i.ds_offset16());
        vout(b, i, r, false);
        return true;
    }
    case I_v_mbcnt_lo_u32_b32:
        m.uses_lane_id = true;
        vout(b, i, bin(b, Op::MbcntLo, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mbcnt_hi_u32_b32:
        m.uses_lane_id = true;
        vout(b, i, bin(b, Op::MbcntHi, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;

    default:
        return -1;
    }
}

// U1 SALU (all 56 ops): 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_salu(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    const auto is_cross_mask = [&](uint16_t r) -> bool {
        if (is_live_mask_pair(b, r))
            return true;
        return in.wave == 32 && r < kNumMaskSlots && r != kNull && is_live_mask_pair_rec(b, mask_base(r), 0);
    };
    const auto is_cross_mask_compat = [&](uint16_t r) -> bool {
        if (r == kExec || (in.compute_shell && r == kVcc))
            return true;
        uint32_t cv = 0;
        if (inline_const32(r, cv) && (cv == 0 || cv == ~0u))
            return true;
        return is_cross_mask(r);
    };
    switch (op) {
    case I_s_mov_b32: {
        auto is_bad_mask_imm = [](uint16_t r) {
            uint32_t cv = 0;
            return r == kLiteral || (inline_const32(r, cv) && cv != 0 && cv != ~0u);
        };
        const bool mask_src = i.src[0] == kExec || is_cross_mask(i.src[0]) || (in.compute_shell && i.src[0] == kVcc);
        const bool mask_dst = i.dst == kExec || (in.compute_shell && i.dst == kVcc);
        if (in.wave == 32 && (mask_src || mask_dst) && !is_bad_mask_imm(i.src[0]))
            write_mask(b, i.dst, src_mask(b, i, i.src[0]));
        else
            write_u32(b, i.dst, src32(b, i, i.src[0]));
        return true;
    }
    case I_s_movk_i32:
        write_u32(b, i.dst, m.c32(uint32_t(int32_t(int16_t(i.simm16())))));
        return true;
    case I_s_and_b32:
    case I_s_or_b32:
    case I_s_xor_b32:
    case I_s_andn2_b32:
    case I_s_orn2_b32: {
        auto is_bad_mask_imm = [](uint16_t r) {
            uint32_t cv = 0;
            return r == kLiteral || (inline_const32(r, cv) && cv != 0 && cv != ~0u);
        };
        auto is_w32_mask = [&](uint16_t r) {
            return r == kExec || is_live_mask_pair(b, r) || (in.compute_shell && r == kVcc);
        };
        // Cross-block mask promotion only fires when BOTH operands are mask-compatible (live mask or 0/~0),
        // so we never drag a U32 SGPR (e.g. sload/readlane) into MaskFromBits + Mask Phis.
        const bool cross_both = (is_cross_mask(i.src[0]) || is_cross_mask(i.src[1])) &&
                                is_cross_mask_compat(i.src[0]) && is_cross_mask_compat(i.src[1]);
        if (in.wave == 32 &&
            (i.dst == kExec || (in.compute_shell && i.dst == kVcc) || is_w32_mask(i.src[0]) || is_w32_mask(i.src[1]) ||
             cross_both) &&
            !is_bad_mask_imm(i.src[0]) && !is_bad_mask_imm(i.src[1])) {
            ValueId s0 = src_mask(b, i, i.src[0]), s1 = src_mask(b, i, i.src[1]);
            ValueId r = 0;
            if (op == I_s_orn2_b32)
                r = bin(b, Op::MaskOr, Ty::Mask, s0, un(b, Op::MaskNot, Ty::Mask, s1, i.off), i.off);
            else {
                Op mop = op == I_s_and_b32   ? Op::MaskAnd
                         : op == I_s_or_b32  ? Op::MaskOr
                         : op == I_s_xor_b32 ? Op::MaskXor
                                             : Op::MaskAndN2;
                r = bin(b, mop, Ty::Mask, s0, s1, i.off);
            }
            write_mask(b, i.dst, r);
            set_scc_mask_any(b, r, i.off);
            return true;
        }
        Op iop = op == I_s_and_b32     ? Op::IAnd
                 : op == I_s_or_b32    ? Op::IOr
                 : op == I_s_xor_b32   ? Op::IXor
                 : op == I_s_andn2_b32 ? Op::IAndN2
                                       : Op::IOrN2;
        ValueId r = bin(b, iop, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_not_b32: {
        auto is_bad_mask_imm = [](uint16_t r) {
            uint32_t cv = 0;
            return r == kLiteral || (inline_const32(r, cv) && cv != 0 && cv != ~0u);
        };
        const bool mask_src = i.src[0] == kExec || is_cross_mask(i.src[0]) || (in.compute_shell && i.src[0] == kVcc);
        const bool mask_dst = i.dst == kExec || (in.compute_shell && i.dst == kVcc);
        if (in.wave == 32 && (mask_src || mask_dst) && !is_bad_mask_imm(i.src[0])) {
            ValueId r = un(b, Op::MaskNot, Ty::Mask, src_mask(b, i, i.src[0]), i.off);
            write_mask(b, i.dst, r);
            set_scc_mask_any(b, r, i.off);
            return true;
        }
        ValueId r = un(b, Op::INot, Ty::U32, src32(b, i, i.src[0]), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_cselect_b32: {
        auto is_bad_mask_imm = [](uint16_t r) {
            uint32_t cv = 0;
            return r == kLiteral || (inline_const32(r, cv) && cv != 0 && cv != ~0u);
        };
        auto is_w32_mask = [&](uint16_t r) {
            return r == kExec || is_live_mask_pair(b, r) || (in.compute_shell && r == kVcc);
        };
        const bool cross_both = (is_cross_mask(i.src[0]) || is_cross_mask(i.src[1])) &&
                                is_cross_mask_compat(i.src[0]) && is_cross_mask_compat(i.src[1]);
        if (in.wave == 32 &&
            (i.dst == kExec || (in.compute_shell && i.dst == kVcc) || is_w32_mask(i.src[0]) || is_w32_mask(i.src[1]) ||
             cross_both) &&
            !is_bad_mask_imm(i.src[0]) && !is_bad_mask_imm(i.src[1]))
            write_mask(b, i.dst,
                       tri(b, Op::MaskSelect, Ty::Mask, read_scc(b), src_mask(b, i, i.src[0]), src_mask(b, i, i.src[1]),
                           i.off));
        else
            write_u32(b, i.dst,
                      tri(b, Op::Select, Ty::U32, read_scc(b), src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off));
        return true;
    }
    case I_s_add_u32:
    case I_s_add_i32: {
        IrInst ins;
        ins.op = Op::IAddCarry;
        ins.ty = Ty::Tuple;
        ins.nresults = 2;
        ins.sub = (op == I_s_add_i32) ? 1u : 0u;
        ins.args[0] = src32(b, i, i.src[0]);
        ins.args[1] = src32(b, i, i.src[1]);
        ValueId t = emit(b, std::move(ins), i.off);
        write_u32(b, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0));
        if (!cur_scc_live)
            note_scc_write();
        else
            write_scc(b, un(b, Op::Extract, Ty::B1, t, i.off, 1));
        return true;
    }
    case I_s_addk_i32: {
        IrInst ins;
        ins.op = Op::IAddCarry;
        ins.ty = Ty::Tuple;
        ins.nresults = 2;
        ins.sub = 1u;
        ins.args[0] = src32(b, i, i.dst);
        ins.args[1] = m.c32(uint32_t(int32_t(int16_t(i.simm16()))));
        ValueId t = emit(b, std::move(ins), i.off);
        write_u32(b, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0));
        if (!cur_scc_live)
            note_scc_write();
        else
            write_scc(b, un(b, Op::Extract, Ty::B1, t, i.off, 1));
        return true;
    }
    case I_s_addc_u32: {
        IrInst ins;
        ins.op = Op::IAddCoCi;
        ins.ty = Ty::Tuple;
        ins.nresults = 2;
        ins.args[0] = src32(b, i, i.src[0]);
        ins.args[1] = src32(b, i, i.src[1]);
        ins.args[2] = read_scc(b);
        ValueId t = emit(b, std::move(ins), i.off);
        write_u32(b, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0));
        if (!cur_scc_live)
            note_scc_write();
        else
            write_scc(b, un(b, Op::Extract, Ty::B1, t, i.off, 1));
        return true;
    }
    case I_s_sub_u32:
    case I_s_sub_i32: {
        IrInst ins;
        ins.op = Op::ISubBorrow;
        ins.ty = Ty::Tuple;
        ins.nresults = 2;
        ins.sub = (op == I_s_sub_i32) ? 1u : 0u;
        ins.args[0] = src32(b, i, i.src[0]);
        ins.args[1] = src32(b, i, i.src[1]);
        ValueId t = emit(b, std::move(ins), i.off);
        write_u32(b, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0));
        if (!cur_scc_live)
            note_scc_write();
        else
            write_scc(b, un(b, Op::Extract, Ty::B1, t, i.off, 1));
        return true;
    }
    case I_s_subb_u32: {
        IrInst ins;
        ins.op = Op::ISubCoCi;
        ins.ty = Ty::Tuple;
        ins.nresults = 2;
        ins.args[0] = src32(b, i, i.src[0]);
        ins.args[1] = src32(b, i, i.src[1]);
        ins.args[2] = read_scc(b);
        ValueId t = emit(b, std::move(ins), i.off);
        write_u32(b, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0));
        if (!cur_scc_live)
            note_scc_write();
        else
            write_scc(b, un(b, Op::Extract, Ty::B1, t, i.off, 1));
        return true;
    }
    case I_s_mul_i32:
        write_u32(b, i.dst, bin(b, Op::IMul, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off));
        return true;
    case I_s_mulk_i32:
        write_u32(b, i.dst,
                  bin(b, Op::IMul, Ty::U32, src32(b, i, i.dst), m.c32(uint32_t(int32_t(int16_t(i.simm16())))), i.off));
        return true;
    case I_s_mul_hi_u32:
        write_u32(b, i.dst, bin(b, Op::UMulHi, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off));
        return true;
    case I_s_lshl_b32:
    case I_s_lshr_b32:
    case I_s_ashr_i32: {
        Op sop = op == I_s_lshl_b32 ? Op::IShl : op == I_s_lshr_b32 ? Op::ILShr : Op::IAShr;
        ValueId r = bin(b, sop, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_lshl_b64:
    case I_s_lshr_b64: {
        ValueId v = src64(b, i, i.src[0]);
        ValueId r = bin(b, op == I_s_lshl_b64 ? Op::IShl64 : Op::ILShr64, Ty::U64, v, src32(b, i, i.src[1]), i.off);
        write_u32(b, i.dst, un(b, Op::Lo32, Ty::U32, r, i.off));
        write_u32(b, i.dst + 1, un(b, Op::Hi32, Ty::U32, r, i.off));
        set_scc_nz64(b, r, i.off);
        return true;
    }
    case I_s_min_u32:
    case I_s_max_u32:
    case I_s_min_i32:
    case I_s_max_i32: {
        ValueId a = src32(b, i, i.src[0]), x = src32(b, i, i.src[1]);
        const bool is_min = (op == I_s_min_u32 || op == I_s_min_i32);
        const bool is_sgn = (op == I_s_min_i32 || op == I_s_max_i32);
        Op mop = is_min ? (is_sgn ? Op::IMinS : Op::IMinU) : (is_sgn ? Op::IMaxS : Op::IMaxU);
        ValueId r = bin(b, mop, Ty::U32, a, x, i.off);
        write_u32(b, i.dst, r);
        // SALU s_min/s_max sets SCC = (src0 < src1) for min, (src0 > src1) for max!
        if (!cur_scc_live) {
            note_scc_write();
        } else {
            const uint8_t pred = uint8_t(is_min ? CmpPred::LT : CmpPred::GT) | (is_sgn ? 16u : 0u);
            write_scc(b, bin(b, Op::ICmp, Ty::B1, a, x, i.off, pred));
        }
        return true;
    }
    case I_s_abs_i32: {
        ValueId r = un(b, Op::IAbsS, Ty::U32, src32(b, i, i.src[0]), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_bfm_b32:
        write_u32(b, i.dst, bin(b, Op::IBfm, Ty::U32, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off));
        return true;
    case I_s_bfe_u32:
    case I_s_bfe_i32: {
        ValueId s1 = src32(b, i, i.src[1]);
        ValueId off = 0, w = 0;
        uint32_t c1 = 0;
        if (m.is_const32(s1, c1)) {
            off = m.c32(c1 & 31u);
            w = m.c32((c1 >> 16) & 0x7fu);
        } else {
            off = bin(b, Op::IAnd, Ty::U32, s1, m.c32(31), i.off);
            w = bin(b, Op::IAnd, Ty::U32, bin(b, Op::ILShr, Ty::U32, s1, m.c32(16), i.off), m.c32(0x7f), i.off);
        }
        ValueId r = tri(b, op == I_s_bfe_u32 ? Op::IBfeU : Op::IBfeS, Ty::U32, src32(b, i, i.src[0]), off, w, i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_bitset0_b32:
        write_u32(b, i.dst, bin(b, Op::IBitset0, Ty::U32, src32(b, i, i.dst), src32(b, i, i.src[0]), i.off));
        return true;
    case I_s_bitset1_b32:
        write_u32(b, i.dst, bin(b, Op::IBitset1, Ty::U32, src32(b, i, i.dst), src32(b, i, i.src[0]), i.off));
        return true;
    case I_s_brev_b32:
        write_u32(b, i.dst, un(b, Op::IBfRev, Ty::U32, src32(b, i, i.src[0]), i.off));
        return true;
    case I_s_bcnt1_i32_b32: {
        ValueId r = (in.wave == 32 && (i.src[0] == kExec || is_cross_mask(i.src[0])))
                        ? un(b, Op::MaskPopCount, Ty::U32, src_mask(b, i, i.src[0]), i.off)
                        : bin(b, Op::IBcnt, Ty::U32, src32(b, i, i.src[0]), m.c32(0), i.off);
        write_u32(b, i.dst, r);
        set_scc_nz(b, r, i.off);
        return true;
    }
    case I_s_ff1_i32_b32: {
        ValueId r = (in.wave == 32 && (i.src[0] == kExec || is_cross_mask(i.src[0])))
                        ? un(b, Op::MaskFirstOne, Ty::U32, src_mask(b, i, i.src[0]), i.off)
                        : un(b, Op::IFF1, Ty::U32, src32(b, i, i.src[0]), i.off);
        write_u32(b, i.dst, r);
        return true;
    }
    case I_s_flbit_i32_b32:
        write_u32(b, i.dst, un(b, Op::IFlbitU, Ty::U32, src32(b, i, i.src[0]), i.off));
        return true;
    case I_s_cmp_eq_u32:
    case I_s_cmp_lg_u32:
    case I_s_cmp_lt_u32:
    case I_s_cmp_le_u32:
    case I_s_cmp_gt_u32:
    case I_s_cmp_ge_u32:
    case I_s_cmp_eq_i32:
    case I_s_cmp_lg_i32:
    case I_s_cmp_lt_i32:
    case I_s_cmp_le_i32:
    case I_s_cmp_gt_i32:
    case I_s_cmp_ge_i32: {
        if (!cur_scc_live) {
            note_scc_write();
            return true;
        }
        const bool sgn = op == I_s_cmp_eq_i32 || op == I_s_cmp_lg_i32 || op == I_s_cmp_lt_i32 || op == I_s_cmp_le_i32 ||
                         op == I_s_cmp_gt_i32 || op == I_s_cmp_ge_i32;
        CmpPred pr = (op == I_s_cmp_eq_u32 || op == I_s_cmp_eq_i32)   ? CmpPred::EQ
                     : (op == I_s_cmp_lg_u32 || op == I_s_cmp_lg_i32) ? CmpPred::NE
                     : (op == I_s_cmp_lt_u32 || op == I_s_cmp_lt_i32) ? CmpPred::LT
                     : (op == I_s_cmp_le_u32 || op == I_s_cmp_le_i32) ? CmpPred::LE
                     : (op == I_s_cmp_gt_u32 || op == I_s_cmp_gt_i32) ? CmpPred::GT
                                                                      : CmpPred::GE;
        write_scc(b, bin(b, Op::ICmp, Ty::B1, src32(b, i, i.src[0]), src32(b, i, i.src[1]), i.off,
                         uint8_t(pr) | (sgn ? 16u : 0u)));
        return true;
    }
    case I_s_cmpk_eq_i32:
    case I_s_cmpk_lg_i32:
    case I_s_cmpk_gt_i32:
    case I_s_cmpk_ge_i32:
    case I_s_cmpk_lt_i32:
    case I_s_cmpk_le_i32:
    case I_s_cmpk_eq_u32:
    case I_s_cmpk_lg_u32:
    case I_s_cmpk_gt_u32:
    case I_s_cmpk_ge_u32:
    case I_s_cmpk_lt_u32:
    case I_s_cmpk_le_u32: {
        if (!cur_scc_live) {
            note_scc_write();
            return true;
        }
        const bool sgn = op == I_s_cmpk_eq_i32 || op == I_s_cmpk_lg_i32 || op == I_s_cmpk_gt_i32 ||
                         op == I_s_cmpk_ge_i32 || op == I_s_cmpk_lt_i32 || op == I_s_cmpk_le_i32;
        const uint32_t imm = sgn ? uint32_t(int32_t(int16_t(i.simm16()))) : uint32_t(i.simm16());
        CmpPred pr = (op == I_s_cmpk_eq_i32 || op == I_s_cmpk_eq_u32)   ? CmpPred::EQ
                     : (op == I_s_cmpk_lg_i32 || op == I_s_cmpk_lg_u32) ? CmpPred::NE
                     : (op == I_s_cmpk_lt_i32 || op == I_s_cmpk_lt_u32) ? CmpPred::LT
                     : (op == I_s_cmpk_le_i32 || op == I_s_cmpk_le_u32) ? CmpPred::LE
                     : (op == I_s_cmpk_gt_i32 || op == I_s_cmpk_gt_u32) ? CmpPred::GT
                                                                        : CmpPred::GE;
        write_scc(b, bin(b, Op::ICmp, Ty::B1, src32(b, i, i.dst), m.c32(imm), i.off, uint8_t(pr) | (sgn ? 16u : 0u)));
        return true;
    }

    default:
        return -1;
    }
}

// SMEM: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_smem(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_s_load_dword:
    case I_s_load_dwordx2:
    case I_s_load_dwordx4:
    case I_s_load_dwordx8:
    case I_s_load_dwordx16:
    case I_s_buffer_load_dword:
    case I_s_buffer_load_dwordx2:
    case I_s_buffer_load_dwordx4:
    case I_s_buffer_load_dwordx8:
    case I_s_buffer_load_dwordx16: {
        m.uses_psb = true;
        const bool is_buf =
            (op == I_s_buffer_load_dword || op == I_s_buffer_load_dwordx2 || op == I_s_buffer_load_dwordx4 ||
             op == I_s_buffer_load_dwordx8 || op == I_s_buffer_load_dwordx16);
        const int n = (op == I_s_load_dword || op == I_s_buffer_load_dword)       ? 1
                      : (op == I_s_load_dwordx2 || op == I_s_buffer_load_dwordx2) ? 2
                      : (op == I_s_load_dwordx4 || op == I_s_buffer_load_dwordx4) ? 4
                      : (op == I_s_load_dwordx8 || op == I_s_buffer_load_dwordx8) ? 8
                                                                                  : 16;
        const uint32_t imm_off = i.smem_offset() & 0xfffffu;
        ValueId soff = src32(b, i, i.src[1]);
        ValueId off = 0;
        uint32_t sc = 0;
        if (m.is_const32(soff, sc))
            off = m.c32(imm_off + sc);
        else if (imm_off == 0)
            off = soff;
        else
            off = bin(b, Op::IAdd, Ty::U32, m.c32(imm_off), soff, i.off);
        IrInst ld;
        ld.op = is_buf ? Op::SBufferLoad : Op::SLoad;
        ld.ty = Ty::Tuple;
        ld.sub = uint8_t(n);
        ld.nresults = uint8_t(n);
        ld.flags = uint16_t((i.smem_glc() ? IF_Glc : 0) | (i.smem_dlc() ? IF_Dlc : 0));
        if (is_buf) {
            for (int k = 0; k < 4; k++)
                ld.args[k] = src32(b, i, uint16_t(i.src[0] + k));
            ld.extra.push_back(off);
        } else {
            ld.args[0] = src32(b, i, i.src[0]);
            ld.args[1] = src32(b, i, uint16_t(i.src[0] + 1));
            ld.args[2] = off;
        }
        ValueId tid = emit(b, std::move(ld), i.off);
        for (int k = 0; k < n; k++)
            write_u32(b, i.dst + k, un(b, Op::Extract, Ty::U32, tid, i.off, uint8_t(k)));
        return true;
    }

    default:
        return -1;
    }
}

} // namespace xlat::ir::lift
