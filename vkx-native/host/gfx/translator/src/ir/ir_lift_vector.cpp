// The lifter (ir_lift.cpp): vector ALU: integer, float and transcendentals, half precision and conversions,
// MovRel, vector compares.
#include "ir_lift_impl.h"

namespace xlat::ir::lift {

using namespace xlat::isa;

// U2 VALU Integer: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_valu_int(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_v_mov_b32:
        vout(b, i, vin(b, i, 0, false), false);
        return true;
    case I_v_swap_b32: {
        ValueId a = read_u32(b, i.dst), x = read_u32(b, i.src[0]);
        vout(b, i, i.dst, x, false);
        vout(b, i, i.src[0], a, false);
        return true;
    }
    case I_v_add_nc_u32:
        vout(b, i, bin(b, Op::IAdd, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_sub_nc_u32:
        vout(b, i, bin(b, Op::ISub, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_subrev_nc_u32:
        vout(b, i, bin(b, Op::ISub, Ty::U32, vin(b, i, 1, false), vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_add_co_u32:
    case I_v_add_co_ci_u32:
    case I_v_sub_co_u32:
    case I_v_sub_co_ci_u32:
    case I_v_subrev_co_u32:
    case I_v_subrev_co_ci_u32: {
        const bool is_sub = (op != I_v_add_co_u32 && op != I_v_add_co_ci_u32);
        const bool is_rev = (op == I_v_subrev_co_u32 || op == I_v_subrev_co_ci_u32);
        const bool has_ci = (op == I_v_add_co_ci_u32 || op == I_v_sub_co_ci_u32 || op == I_v_subrev_co_ci_u32);
        ValueId a = vin(b, i, is_rev ? 1 : 0, false);
        ValueId x = vin(b, i, is_rev ? 0 : 1, false);
        ValueId t = 0;
        if (has_ci) {
            const uint16_t creg = (i.fmt == Fmt::VOP3) ? i.src[2] : kVcc;
            ValueId cin = un(b, Op::MaskLaneBit, Ty::B1, src_mask(b, i, creg), i.off);
            IrInst ins;
            ins.op = is_sub ? Op::ISubCoCi : Op::IAddCoCi;
            ins.ty = Ty::Tuple;
            ins.nresults = 2;
            ins.args[0] = a;
            ins.args[1] = x;
            ins.args[2] = cin;
            t = emit(b, std::move(ins), i.off);
        } else {
            IrInst ins;
            ins.op = is_sub ? Op::ISubBorrow : Op::IAddCarry;
            ins.ty = Ty::Tuple;
            ins.nresults = 2;
            ins.args[0] = a;
            ins.args[1] = x;
            t = emit(b, std::move(ins), i.off);
        }
        vout(b, i, un(b, Op::Extract, Ty::U32, t, i.off, 0), false);
        ValueId cout_b =
            bin(b, Op::LAnd, Ty::B1, exec_lane_bit(b, i.off), un(b, Op::Extract, Ty::B1, t, i.off, 1), i.off);
        const uint16_t sdst = (i.fmt == Fmt::VOP3 || i.var == Var::sdwa) ? i.sdst : kVcc;
        write_mask(b, sdst, un(b, Op::MaskFromLane, Ty::Mask, cout_b, i.off));
        return true;
    }
    case I_v_add_nc_u16: {
        if (i.var != Var::plain || i.abs() || i.neg() || i.clamp() || i.omod())
            return fail(Reason::unsupported_form, &i, "16-bit integer VOP3/SDWA modifiers");
        const uint64_t imm = norm_f16_imm(i, false, true, false);
        ValueId r = tri(b, Op::IAddU16, Ty::U32, vin16(b, i, 0, false), vin16(b, i, 1, false), read_u32(b, i.dst),
                        i.off, 0, imm);
        vout(b, i, r, false, true);
        return true;
    }
    case I_v_lshrrev_b16: {
        if (i.var != Var::plain || i.abs() || i.neg() || i.clamp() || i.omod())
            return fail(Reason::unsupported_form, &i, "16-bit integer VOP3/SDWA modifiers");
        const uint64_t imm = norm_f16_imm(i, false, true, false);
        ValueId r = tri(b, Op::ILShr16, Ty::U32, vin16(b, i, 0, false), vin16(b, i, 1, false), read_u32(b, i.dst),
                        i.off, 0, imm);
        vout(b, i, r, false, true);
        return true;
    }
    case I_v_pk_lshlrev_b16:
    case I_v_pk_lshrrev_b16: {
        const uint64_t imm = uint64_t(i.opsel()) | (uint64_t(i.opsel_hi()) << 8);
        ValueId r = bin(b, op == I_v_pk_lshlrev_b16 ? Op::PkLShl16 : Op::PkLShr16, Ty::U32, src32(b, i, i.src[0]),
                        src32(b, i, i.src[1]), i.off, 0, imm);
        vout(b, i, r, false);
        return true;
    }
    case I_v_mul_lo_u32:
        vout(b, i, bin(b, Op::IMul, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mul_hi_u32:
        vout(b, i, bin(b, Op::UMulHi, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mul_hi_i32:
        vout(b, i, bin(b, Op::SMulHi, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mul_u32_u24:
        vout(b, i, bin(b, Op::IMul24U, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mul_i32_i24:
        vout(b, i, bin(b, Op::IMul24S, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_mad_u32_u24:
        vout(b, i, tri(b, Op::IMad24U, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_mad_i32_i24:
        vout(b, i, tri(b, Op::IMad24S, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_mad_u64_u32: {
        IrInst ins;
        ins.op = Op::IMad64U32;
        ins.ty = Ty::Tuple;
        ins.nresults = 3;
        ins.args[0] = src32(b, i, i.src[0]);
        ins.args[1] = src32(b, i, i.src[1]);
        ValueId c64v = src64(b, i, i.src[2]);
        ins.args[2] = un(b, Op::Lo32, Ty::U32, c64v, i.off);
        ins.args[3] = un(b, Op::Hi32, Ty::U32, c64v, i.off);
        ValueId t = emit(b, std::move(ins), i.off);
        vout(b, i, i.dst, un(b, Op::Extract, Ty::U32, t, i.off, 0), false);
        vout(b, i, uint16_t(i.dst + 1), un(b, Op::Extract, Ty::U32, t, i.off, 1), false);
        ValueId cout_b =
            bin(b, Op::LAnd, Ty::B1, exec_lane_bit(b, i.off), un(b, Op::Extract, Ty::B1, t, i.off, 2), i.off);
        write_mask(b, i.sdst, un(b, Op::MaskFromLane, Ty::Mask, cout_b, i.off));
        return true;
    }
    case I_v_and_b32:
        vout(b, i, bin(b, Op::IAnd, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_or_b32:
        vout(b, i, bin(b, Op::IOr, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_xor_b32:
        vout(b, i, bin(b, Op::IXor, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_xnor_b32:
        vout(b, i, bin(b, Op::IXnor, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_not_b32:
        vout(b, i, un(b, Op::INot, Ty::U32, vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_lshlrev_b32:
    case I_v_lshrrev_b32:
    case I_v_ashrrev_i32: {
        Op sop = op == I_v_lshlrev_b32 ? Op::IShl : op == I_v_lshrrev_b32 ? Op::ILShr : Op::IAShr;
        vout(b, i, bin(b, sop, Ty::U32, vin(b, i, 1, false), vin(b, i, 0, false), i.off), false);
        return true;
    }
    case I_v_lshlrev_b64:
    case I_v_lshrrev_b64: {
        ValueId v = src64(b, i, i.src[1]);
        ValueId r = bin(b, op == I_v_lshlrev_b64 ? Op::IShl64 : Op::ILShr64, Ty::U64, v, src32(b, i, i.src[0]), i.off);
        vout(b, i, i.dst, un(b, Op::Lo32, Ty::U32, r, i.off), false);
        vout(b, i, uint16_t(i.dst + 1), un(b, Op::Hi32, Ty::U32, r, i.off), false);
        return true;
    }
    case I_v_min_u32:
        vout(b, i, bin(b, Op::IMinU, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_max_u32:
        vout(b, i, bin(b, Op::IMaxU, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_min_i32:
        vout(b, i, bin(b, Op::IMinS, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_max_i32:
        vout(b, i, bin(b, Op::IMaxS, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_min3_u32:
        vout(b, i, tri(b, Op::IMin3U, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_max3_u32:
        vout(b, i, tri(b, Op::IMax3U, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_med3_u32:
        vout(b, i, tri(b, Op::IMed3U, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_med3_i32:
        vout(b, i, tri(b, Op::IMed3S, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_bfm_b32:
        vout(b, i, bin(b, Op::IBfm, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_bfe_u32: {
        ValueId w_in = vin(b, i, 2, false);
        uint32_t wc = 0;
        ValueId w = m.is_const32(w_in, wc) ? m.c32(wc & 31u) : bin(b, Op::IAnd, Ty::U32, w_in, m.c32(31), i.off);
        vout(b, i, tri(b, Op::IBfeU, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), w, i.off), false);
        return true;
    }
    case I_v_bfe_i32: {
        ValueId w_in = vin(b, i, 2, false);
        uint32_t wc = 0;
        ValueId w = m.is_const32(w_in, wc) ? m.c32(wc & 31u) : bin(b, Op::IAnd, Ty::U32, w_in, m.c32(31), i.off);
        vout(b, i, tri(b, Op::IBfeS, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), w, i.off), false);
        return true;
    }
    case I_v_bfi_b32:
        vout(b, i, tri(b, Op::IBfi, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_bfrev_b32:
        vout(b, i, un(b, Op::IBfRev, Ty::U32, vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_bcnt_u32_b32:
        vout(b, i, bin(b, Op::IBcnt, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), i.off), false);
        return true;
    case I_v_ffbl_b32:
        vout(b, i, un(b, Op::IFF1, Ty::U32, vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_ffbh_u32:
        vout(b, i, un(b, Op::IFlbitU, Ty::U32, vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_ffbh_i32:
        vout(b, i, un(b, Op::IFlbitS, Ty::U32, vin(b, i, 0, false), i.off), false);
        return true;
    case I_v_alignbit_b32:
        vout(b, i, tri(b, Op::IAlignBit, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_alignbyte_b32:
        vout(b, i,
             tri(b, Op::IAlignByte, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_perm_b32: {
        ValueId hi = vin(b, i, 0, false);
        ValueId lo = vin(b, i, 1, false);
        ValueId sel = vin(b, i, 2, false);
        uint32_t sel_k = 0;
        {
            ValueId sel_eff = sel;
            if (sel_eff && sel_eff < m.insts.size() && m.insts[sel_eff].op == Op::LaneSelect &&
                m.insts[sel_eff].args[0] == exec_lane_bit(b, i.off))
                sel_eff = m.insts[sel_eff].args[1];
            if (m.is_const32(sel_eff, sel_k)) {
                uint32_t run_mask[2][7] = {}; // [is_hi][delta + 3], delta = dst_byte - src_byte in [-3, +3]
                uint32_t sign_mask[4] = {};   // 0:lo.b1, 1:lo.b3, 2:hi.b1, 3:hi.b3
                uint32_t const_or = 0;
                for (int k = 0; k < 4; k++) {
                    const uint32_t s = (sel_k >> (8 * k)) & 0xffu;
                    const uint32_t bm = 0xffu << (8 * k);
                    if (s < 8u) {
                        const int is_hi = (s >= 4u) ? 1 : 0;
                        const int delta = k - int(s & 3u);
                        run_mask[is_hi][delta + 3] |= bm;
                    } else if (s < 12u) {
                        sign_mask[s - 8u] |= bm;
                    } else if (s >= 13u) {
                        const_or |= bm;
                    }
                }
                ValueId res = 0;
                auto accum = [&](ValueId term) { res = res ? bin(b, Op::IOr, Ty::U32, res, term, i.off) : term; };
                for (int is_hi = 0; is_hi < 2; is_hi++) {
                    const ValueId src = is_hi ? hi : lo;
                    for (int d = -3; d <= 3; d++) {
                        const uint32_t mask = run_mask[is_hi][d + 3];
                        if (!mask)
                            continue;
                        ValueId v = src;
                        uint32_t valid = 0xffffffffu;
                        if (d > 0) {
                            const uint32_t sh = uint32_t(d * 8);
                            v = bin(b, Op::IShl, Ty::U32, v, m.c32(sh), i.off);
                            valid = 0xffffffffu << sh;
                        } else if (d < 0) {
                            const uint32_t sh = uint32_t(-d * 8);
                            v = bin(b, Op::ILShr, Ty::U32, v, m.c32(sh), i.off);
                            valid = 0xffffffffu >> sh;
                        }
                        if ((mask & valid) != valid)
                            v = bin(b, Op::IAnd, Ty::U32, v, m.c32(mask), i.off);
                        accum(v);
                    }
                }
                for (int g = 0; g < 4; g++) {
                    if (!sign_mask[g])
                        continue;
                    const ValueId src = (g >= 2) ? hi : lo;
                    ValueId sgn = (g & 1) ? bin(b, Op::IAShr, Ty::U32, src, m.c32(31), i.off)
                                          : bin(b, Op::IAShr, Ty::U32, bin(b, Op::IShl, Ty::U32, src, m.c32(16), i.off),
                                                m.c32(31), i.off);
                    if (sign_mask[g] != 0xffffffffu)
                        sgn = bin(b, Op::IAnd, Ty::U32, sgn, m.c32(sign_mask[g]), i.off);
                    accum(sgn);
                }
                if (const_or)
                    accum(m.c32(const_or));
                if (!res)
                    res = m.c32(0);
                vout(b, i, res, false);
                return true;
            }
        }
        vout(b, i, tri(b, Op::IPerm, Ty::U32, hi, lo, sel, i.off), false);
        return true;
    }
    case I_v_add3_u32:
        vout(b, i, tri(b, Op::IAdd3, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_lshl_add_u32:
        vout(b, i, tri(b, Op::ILshlAdd, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_add_lshl_u32:
        vout(b, i, tri(b, Op::IAddLshl, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_lshl_or_b32:
        vout(b, i, tri(b, Op::ILshlOr, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_and_or_b32:
        vout(b, i, tri(b, Op::IAndOr, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_or3_b32:
        vout(b, i, tri(b, Op::IOr3, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_xad_u32:
        vout(b, i, tri(b, Op::IXad, Ty::U32, vin(b, i, 0, false), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;
    case I_v_cndmask_b32: {
        const uint16_t mreg = (i.fmt == Fmt::VOP3) ? i.src[2] : kVcc;
        ValueId cond = un(b, Op::MaskLaneBit, Ty::B1, src_mask(b, i, mreg), i.off);
        vout(b, i, tri(b, Op::Select, Ty::U32, cond, vin(b, i, 1, true), vin(b, i, 0, true), i.off), false);
        return true;
    }

    default:
        return -1;
    }
}

// U3 VALU Float & U4 Transcendentals: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_valu_float(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_v_add_f32:
    case I_v_sub_f32:
    case I_v_subrev_f32:
    case I_v_mul_f32:
    case I_v_mul_legacy_f32:
    case I_v_min_f32:
    case I_v_max_f32: {
        ValueId a = vin_f32(b, i, 0), x = vin_f32(b, i, 1);
        if (op == I_v_subrev_f32)
            std::swap(a, x);
        Op fop = op == I_v_add_f32                             ? Op::FAdd
                 : (op == I_v_sub_f32 || op == I_v_subrev_f32) ? Op::FSub
                 : op == I_v_mul_f32                           ? Op::FMul
                 : op == I_v_mul_legacy_f32                    ? Op::FMulLegacy
                 : op == I_v_min_f32                           ? Op::FMin
                                                               : Op::FMax;
        vout(b, i, to_u32(b, bin(b, fop, Ty::F32, a, x, i.off), i.off), true);
        return true;
    }
    case I_v_fma_f32:
    case I_v_fmac_f32:
    case I_v_fmaak_f32:
    case I_v_mad_f32:
    case I_v_mac_f32:
    case I_v_madak_f32:
    case I_v_mad_legacy_f32:
    case I_v_min3_f32:
    case I_v_max3_f32:
    case I_v_med3_f32:
    case I_v_cubeid_f32:
    case I_v_cubema_f32:
    case I_v_cubesc_f32:
    case I_v_cubetc_f32: {
        ValueId a = vin_f32(b, i, 0);
        ValueId x = vin_f32(b, i, 1);
        ValueId y = (op == I_v_fmac_f32 || op == I_v_mac_f32)      ? to_f32(b, src32(b, i, i.dst), i.off)
                    : (op == I_v_fmaak_f32 || op == I_v_madak_f32) ? m.c32(i.lit, Ty::F32)
                                                                   : vin_f32(b, i, 2);
        Op fop = (op == I_v_fma_f32 || op == I_v_fmac_f32 || op == I_v_fmaak_f32)  ? Op::FFma
                 : (op == I_v_mad_f32 || op == I_v_mac_f32 || op == I_v_madak_f32) ? Op::FMad
                 : op == I_v_mad_legacy_f32                                        ? Op::FMadLegacy
                 : op == I_v_min3_f32                                              ? Op::FMin3
                 : op == I_v_max3_f32                                              ? Op::FMax3
                 : op == I_v_med3_f32                                              ? Op::FMed3
                 : op == I_v_cubeid_f32                                            ? Op::FCubeId
                 : op == I_v_cubema_f32                                            ? Op::FCubeMa
                 : op == I_v_cubesc_f32                                            ? Op::FCubeSc
                                                                                   : Op::FCubeTc;
        vout(b, i, to_u32(b, tri(b, fop, Ty::F32, a, x, y, i.off), i.off), true);
        return true;
    }
    case I_v_ceil_f32:
    case I_v_floor_f32:
    case I_v_trunc_f32:
    case I_v_rndne_f32:
    case I_v_fract_f32:
    case I_v_rcp_f32:
    case I_v_rcp_iflag_f32:
    case I_v_rsq_f32:
    case I_v_sqrt_f32:
    case I_v_sin_f32:
    case I_v_cos_f32:
    case I_v_exp_f32:
    case I_v_log_f32: {
        Op fop = op == I_v_ceil_f32        ? Op::FCeil
                 : op == I_v_floor_f32     ? Op::FFloor
                 : op == I_v_trunc_f32     ? Op::FTrunc
                 : op == I_v_rndne_f32     ? Op::FRndNE
                 : op == I_v_fract_f32     ? Op::FFract
                 : op == I_v_rcp_f32       ? Op::FRcp
                 : op == I_v_rcp_iflag_f32 ? Op::FRcpIflag
                 : op == I_v_rsq_f32       ? Op::FRsq
                 : op == I_v_sqrt_f32      ? Op::FSqrt
                 : op == I_v_sin_f32       ? Op::FSin
                 : op == I_v_cos_f32       ? Op::FCos
                 : op == I_v_exp_f32       ? Op::FExp2
                                           : Op::FLog2;
        vout(b, i, to_u32(b, un(b, fop, Ty::F32, vin_f32(b, i, 0), i.off), i.off), true);
        return true;
    }
    case I_v_add_f64: {
        auto f64_in = [&](int k) {
            ValueId u = src64(b, i, i.src[k], true);
            if (i.fmt == Fmt::VOP3) {
                if (i.abs() >> k & 1)
                    u = un(b, Op::Bitcast, Ty::F64,
                           bin(b, Op::IAnd, Ty::U64, un(b, Op::Bitcast, Ty::U64, u, i.off),
                               m.c64(0x7fffffffffffffffull), i.off),
                           i.off);
                if (i.neg() >> k & 1)
                    u = un(b, Op::Bitcast, Ty::F64,
                           bin(b, Op::IXor, Ty::U64, un(b, Op::Bitcast, Ty::U64, u, i.off),
                               m.c64(0x8000000000000000ull), i.off),
                           i.off);
            }
            return u;
        };
        ValueId r64 = un(b, Op::Bitcast, Ty::U64, bin(b, Op::FAdd64, Ty::F64, f64_in(0), f64_in(1), i.off), i.off);
        vout(b, i, i.dst, un(b, Op::Lo32, Ty::U32, r64, i.off), false);
        vout(b, i, uint16_t(i.dst + 1), un(b, Op::Hi32, Ty::U32, r64, i.off), false);
        return true;
    }

    default:
        return -1;
    }
}

// U5 Half-Precision & U11 Float Conversions: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_half_cvt(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_v_fma_mix_f32: {
        const uint32_t osh = i.opsel_hi();
        const uint64_t imm = pack_pkf16_meta(i.opsel(), osh, i.neg(), i.neg_hi(), false);
        ValueId a0 = src16(b, i, i.src[0], (osh & 1u) != 0);
        ValueId a1 = src16(b, i, i.src[1], (osh & 2u) != 0);
        ValueId a2 = src16(b, i, i.src[2], (osh & 4u) != 0);
        ValueId r = tri(b, Op::FFmaMixF32, Ty::F32, a0, a1, a2, i.off, 0, imm);
        vout(b, i, to_u32(b, r, i.off), true); // B3: VOP3P clamp emitted as Op::FClamp01 by vout
        return true;
    }
    case I_v_fma_mixlo_f16:
    case I_v_fma_mixhi_f16: {
        const uint32_t osh = i.opsel_hi();
        IrInst ins;
        ins.op = (op == I_v_fma_mixlo_f16) ? Op::FFmaMixLoF16 : Op::FFmaMixHiF16;
        ins.ty = Ty::U32;
        ins.args[0] = src16(b, i, i.src[0], (osh & 1u) != 0);
        ins.args[1] = src16(b, i, i.src[1], (osh & 2u) != 0);
        ins.args[2] = src16(b, i, i.src[2], (osh & 4u) != 0);
        ins.args[3] = read_u32(b, i.dst);
        ins.imm = pack_pkf16_meta(i.opsel(), osh, i.neg(), i.neg_hi(), i.clamp() != 0);
        vout(b, i, emit(b, std::move(ins), i.off), false, true);
        return true;
    }
    case I_v_pack_b32_f16: {
        const uint64_t imm = norm_f16_imm(i, false, false);
        vout(b, i,
             bin(b, Op::PackF16, Ty::U32, src16(b, i, i.src[0], true), src16(b, i, i.src[1], true), i.off, 0, imm),
             false, true);
        return true;
    }
    case I_v_add_f16:
    case I_v_sub_f16:
    case I_v_mul_f16:
    case I_v_min_f16:
    case I_v_max_f16: {
        if ((i.fmt == Fmt::VOP3 && i.omod()) || (i.var == Var::sdwa && i.sdwa_omod()))
            return fail(Reason::unsupported_form, &i, "output modifier (omod) on 16-bit float operation");
        const bool keep_hi = (i.var != Var::sdwa);
        const uint64_t imm = norm_f16_imm(i, true, keep_hi);
        Op hop = op == I_v_add_f16   ? Op::F16Add
                 : op == I_v_sub_f16 ? Op::F16Sub
                 : op == I_v_mul_f16 ? Op::F16Mul
                 : op == I_v_min_f16 ? Op::F16Min
                                     : Op::F16Max;
        ValueId r = tri(b, hop, Ty::U32, vin16(b, i, 0, true), vin16(b, i, 1, true), read_u32(b, i.dst), i.off, 0, imm);
        vout(b, i, r, false, true);
        return true;
    }
    case I_v_fma_f16:
    case I_v_fmac_f16:
    case I_v_min3_f16:
    case I_v_max3_f16:
    case I_v_med3_f16: {
        if ((i.fmt == Fmt::VOP3 && i.omod()) || (i.var == Var::sdwa && i.sdwa_omod()))
            return fail(Reason::unsupported_form, &i, "output modifier (omod) on 16-bit float operation");
        const bool keep_hi = (i.var != Var::sdwa);
        IrInst ins;
        ins.op = (op == I_v_fma_f16 || op == I_v_fmac_f16) ? Op::F16Fma
                 : op == I_v_min3_f16                      ? Op::F16Min3
                 : op == I_v_max3_f16                      ? Op::F16Max3
                                                           : Op::F16Med3;
        ins.ty = Ty::U32;
        ins.args[0] = vin16(b, i, 0, true);
        ins.args[1] = vin16(b, i, 1, true);
        ins.args[2] = (op == I_v_fmac_f16) ? read_u32(b, i.dst) : vin16(b, i, 2, true);
        ins.args[3] = read_u32(b, i.dst);
        uint64_t imm = norm_f16_imm(i, true, keep_hi);
        if (op == I_v_fmac_f16 && i.fmt == Fmt::VOP3) {
            // Normalize VOP3 v_fmac_f16 accumulator half (opsel bit 3) into bit 2 with neg/abs bit 2 cleared.
            uint32_t os = (f16_opsel(imm) & ~4u) | (((f16_opsel(imm) >> 3) & 1u) << 2);
            uint32_t ng = f16_neg(imm) & ~4u;
            uint32_t ab = f16_abs(imm) & ~4u;
            imm = pack_f16_meta(os, ng, ab, f16_clamp(imm), f16_keep_hi(imm), f16_sdwa_dst_sel(imm),
                                f16_sdwa_dst_unused(imm), f16_is_sdwa(imm));
        }
        ins.imm = imm;
        vout(b, i, emit(b, std::move(ins), i.off), false, true);
        return true;
    }
    case I_v_trunc_f16:
    case I_v_rcp_f16:
    case I_v_rsq_f16:
    case I_v_sqrt_f16:
    case I_v_exp_f16:
    case I_v_sin_f16:
    case I_v_cos_f16: {
        if ((i.fmt == Fmt::VOP3 && i.omod()) || (i.var == Var::sdwa && i.sdwa_omod()))
            return fail(Reason::unsupported_form, &i, "output modifier (omod) on 16-bit float operation");
        const bool keep_hi = (i.var != Var::sdwa);
        const uint64_t imm = norm_f16_imm(i, true, keep_hi);
        Op hop = op == I_v_trunc_f16  ? Op::F16Trunc
                 : op == I_v_rcp_f16  ? Op::F16Rcp
                 : op == I_v_rsq_f16  ? Op::F16Rsq
                 : op == I_v_sqrt_f16 ? Op::F16Sqrt
                 : op == I_v_exp_f16  ? Op::F16Exp2
                 : op == I_v_sin_f16  ? Op::F16Sin
                                      : Op::F16Cos;
        vout(b, i, bin(b, hop, Ty::U32, vin16(b, i, 0, true), read_u32(b, i.dst), i.off, 0, imm), false, true);
        return true;
    }
    case I_v_pk_add_f16:
    case I_v_pk_mul_f16:
    case I_v_pk_min_f16:
    case I_v_pk_max_f16: {
        const uint64_t imm = pack_pkf16_meta(i.opsel(), i.opsel_hi(), i.neg(), i.neg_hi(), i.clamp() != 0);
        Op pop = op == I_v_pk_add_f16   ? Op::PkF16Add
                 : op == I_v_pk_mul_f16 ? Op::PkF16Mul
                 : op == I_v_pk_min_f16 ? Op::PkF16Min
                                        : Op::PkF16Max;
        vout(b, i, bin(b, pop, Ty::U32, src16(b, i, i.src[0], true), src16(b, i, i.src[1], true), i.off, 0, imm), false,
             true);
        return true;
    }
    case I_v_pk_fma_f16: {
        const uint64_t imm = pack_pkf16_meta(i.opsel(), i.opsel_hi(), i.neg(), i.neg_hi(), i.clamp() != 0);
        vout(b, i,
             tri(b, Op::PkF16Fma, Ty::U32, src16(b, i, i.src[0], true), src16(b, i, i.src[1], true),
                 src16(b, i, i.src[2], true), i.off, 0, imm),
             false, true);
        return true;
    }
    case I_v_cvt_f32_i32:
        vout(b, i, to_u32(b, un(b, Op::CvtF32I32, Ty::F32, vin(b, i, 0, false), i.off), i.off), true);
        return true;
    case I_v_cvt_f32_u32:
        vout(b, i, to_u32(b, un(b, Op::CvtF32U32, Ty::F32, vin(b, i, 0, false), i.off), i.off), true);
        return true;
    case I_v_cvt_u32_f32:
        vout(b, i, un(b, Op::CvtU32F32, Ty::U32, vin_f32(b, i, 0), i.off), false);
        return true;
    case I_v_cvt_i32_f32:
        vout(b, i, un(b, Op::CvtI32F32, Ty::U32, vin_f32(b, i, 0), i.off), false);
        return true;
    case I_v_cvt_f32_f16: {
        const uint64_t imm = norm_f16_imm(i, false, false);
        vout(b, i, to_u32(b, un(b, Op::CvtF32F16, Ty::F32, vin16(b, i, 0, true), i.off, 0, imm), i.off), true);
        return true;
    }
    case I_v_cvt_f16_f32: {
        if (i.fmt == Fmt::VOP3 && (i.clamp() || i.omod()))
            return fail(Reason::unsupported_form, &i, "VOP3 clamp or omod on v_cvt_f16_f32");
        const bool keep_hi = (i.var != Var::sdwa);
        const bool need_old = keep_hi || (i.var == Var::sdwa && i.sdwa_dst_unused() == 2 /* PRESERVE */);
        const uint64_t imm = norm_f16_imm(i, false, keep_hi, false);
        ValueId oldv = need_old ? read_u32(b, i.dst) : m.c32(0);
        ValueId r = bin(b, Op::CvtF16F32, Ty::U32, vin_f32(b, i, 0), oldv, i.off, 0, imm);
        vout(b, i, r, false, true);
        return true;
    }
    case I_v_cvt_f32_f64: {
        ValueId x = src64(b, i, i.src[0], true);
        if (i.fmt == Fmt::VOP3) {
            if (i.abs() & 1)
                x = un(b, Op::Bitcast, Ty::F64,
                       bin(b, Op::IAnd, Ty::U64, un(b, Op::Bitcast, Ty::U64, x, i.off), m.c64(0x7fffffffffffffffull),
                           i.off),
                       i.off);
            if (i.neg() & 1)
                x = un(b, Op::Bitcast, Ty::F64,
                       bin(b, Op::IXor, Ty::U64, un(b, Op::Bitcast, Ty::U64, x, i.off), m.c64(0x8000000000000000ull),
                           i.off),
                       i.off);
        }
        vout(b, i, to_u32(b, un(b, Op::CvtF32F64, Ty::F32, x, i.off), i.off), true);
        return true;
    }
    case I_v_cvt_f32_ubyte0:
    case I_v_cvt_f32_ubyte1:
    case I_v_cvt_f32_ubyte2:
    case I_v_cvt_f32_ubyte3: {
        const uint8_t lane = uint8_t(op - I_v_cvt_f32_ubyte0);
        vout(b, i, to_u32(b, un(b, Op::CvtUByteF32, Ty::F32, vin(b, i, 0, false), i.off, lane), i.off), true);
        return true;
    }
    case I_v_cvt_pkrtz_f16_f32:
        vout(b, i, bin(b, Op::CvtPkRtzF16F32, Ty::U32, vin_f32(b, i, 0), vin_f32(b, i, 1), i.off), false);
        return true;
    case I_v_cvt_pk_u8_f32:
        vout(b, i, tri(b, Op::CvtPkU8F32, Ty::U32, vin_f32(b, i, 0), vin(b, i, 1, false), vin(b, i, 2, false), i.off),
             false);
        return true;

    default:
        return -1;
    }
}

// MovRel: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_movrel(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_v_movrels_b32: {
        const uint32_t base = i.src[0] - kVgpr0;
        IrInst mr;
        mr.op = Op::MovRelRead;
        mr.ty = Ty::U32;
        mr.args[0] = read_u32(b, kM0);
        mr.args[1] = read_u32(b, kVgpr0);
        mr.imm = uint64_t(base) | (uint64_t(vgpr_alloc) << 16);
        for (uint32_t r = base; r < vgpr_count; r++)
            mr.extra.push_back(read_u32(b, int(kVgpr0 + r)));
        vout(b, i, emit(b, std::move(mr), i.off), false);
        return true;
    }
    case I_v_movreld_b32: {
        const uint32_t base = i.dst - kVgpr0;
        const uint32_t n = vgpr_count > base ? vgpr_count - base : 0;
        IrInst mw;
        mw.op = Op::MovRelWrite;
        mw.ty = n ? Ty::Tuple : Ty::Void;
        mw.nresults = uint8_t(std::min(n, 255u));
        mw.args[0] = read_u32(b, kM0);
        mw.args[1] = vin(b, i, 0, false);
        mw.args[2] = exec_lane_bit(b, i.off);
        mw.imm = uint64_t(base) | (uint64_t(vgpr_alloc) << 16);
        for (uint32_t r = base; r < vgpr_count; r++)
            mw.extra.push_back(read_u32(b, int(kVgpr0 + r)));
        ValueId tid = emit(b, std::move(mw), i.off);
        for (uint32_t k = 0; k < n; k++)
            write_u32(b, int(kVgpr0 + base + k), un(b, Op::Extract, Ty::U32, tid, i.off, uint8_t(k)));
        return true;
    }

    default:
        return -1;
    }
}

// Vector compares: v_cmp_* and v_cmpx_* (f32, f16, i32, u32, u64, u16, class_f32): 1 lifted, 0 refused, -1 not one.
int Lifter::lift_vcmp(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    (void)op;

    const std::string_view nm = i.name();
    if (nm.starts_with("v_cmp_") || nm.starts_with("v_cmpx_")) {
        const bool is_x = nm[5] == 'x';
        const std::string_view rest = nm.substr(is_x ? 7 : 6);
        ValueId res = 0;
        if (rest == "class_f32") {
            res = bin(b, Op::FClass, Ty::B1, to_f32(b, vin(b, i, 0, true), i.off), vin(b, i, 1, false), i.off);
        } else if (rest.ends_with("_f32") || rest.ends_with("_f16")) {
            const bool is16 = rest.ends_with("_f16");
            const std::string_view pred = rest.substr(0, rest.size() - 4);
            CmpPred p = pred == "f"     ? CmpPred::FL_F
                        : pred == "lt"  ? CmpPred::FL_LT
                        : pred == "eq"  ? CmpPred::FL_EQ
                        : pred == "le"  ? CmpPred::FL_LE
                        : pred == "gt"  ? CmpPred::FL_GT
                        : pred == "lg"  ? CmpPred::FL_LG
                        : pred == "ge"  ? CmpPred::FL_GE
                        : pred == "o"   ? CmpPred::FL_O
                        : pred == "u"   ? CmpPred::FL_U
                        : pred == "nge" ? CmpPred::FL_NGE
                        : pred == "nlg" ? CmpPred::FL_NLG
                        : pred == "ngt" ? CmpPred::FL_NGT
                        : pred == "nle" ? CmpPred::FL_NLE
                        : pred == "neq" ? CmpPred::FL_NEQ
                        : pred == "nlt" ? CmpPred::FL_NLT
                                        : CmpPred::FL_TRU;
            if (is16) {
                const uint64_t imm = norm_f16_imm(i, false, false, true);
                res = bin(b, Op::F16Cmp, Ty::B1, vin16(b, i, 0, true), vin16(b, i, 1, true), i.off, uint8_t(p), imm);
            } else {
                res = bin(b, Op::FCmp, Ty::B1, vin_f32(b, i, 0), vin_f32(b, i, 1), i.off, uint8_t(p));
            }
        } else if (rest.ends_with("_u64") || rest.ends_with("_i64")) {
            const bool sgn = rest.ends_with("_i64");
            const std::string_view pred = rest.substr(0, rest.size() - 4);
            CmpPred p = pred == "f"    ? CmpPred::F
                        : pred == "lt" ? CmpPred::LT
                        : pred == "eq" ? CmpPred::EQ
                        : pred == "le" ? CmpPred::LE
                        : pred == "gt" ? CmpPred::GT
                        : pred == "ne" ? CmpPred::NE
                        : pred == "ge" ? CmpPred::GE
                                       : CmpPred::T;
            res = bin(b, Op::ICmp64, Ty::B1, src64(b, i, i.src[0]), src64(b, i, i.src[1]), i.off,
                      uint8_t(p) | (sgn ? 16u : 0u));
        } else if (rest.ends_with("_u16") || rest.ends_with("_i16")) {
            if (i.var == Var::sdwa && (i.sdwa_sel(0) < 4 || i.sdwa_sel(1) < 4 || i.sdwa_sext(0) || i.sdwa_sext(1)))
                return fail(Reason::unsupported_form, &i, "16-bit integer compare SDWA byte/sext selector");
            const bool sgn = rest.ends_with("_i16");
            const std::string_view pred = rest.substr(0, rest.size() - 4);
            CmpPred p = pred == "f"    ? CmpPred::F
                        : pred == "lt" ? CmpPred::LT
                        : pred == "eq" ? CmpPred::EQ
                        : pred == "le" ? CmpPred::LE
                        : pred == "gt" ? CmpPred::GT
                        : pred == "ne" ? CmpPred::NE
                        : pred == "ge" ? CmpPred::GE
                                       : CmpPred::T;
            const uint64_t imm = norm_f16_imm(i, false, false, false);
            res = bin(b, Op::ICmp16, Ty::B1, vin16(b, i, 0, false), vin16(b, i, 1, false), i.off,
                      uint8_t(p) | (sgn ? 16u : 0u), imm);
        } else if (rest.ends_with("_u32") || rest.ends_with("_i32")) {
            const bool sgn = rest.ends_with("_i32");
            const std::string_view pred = rest.substr(0, rest.size() - 4);
            CmpPred p = pred == "f"    ? CmpPred::F
                        : pred == "lt" ? CmpPred::LT
                        : pred == "eq" ? CmpPred::EQ
                        : pred == "le" ? CmpPred::LE
                        : pred == "gt" ? CmpPred::GT
                        : pred == "ne" ? CmpPred::NE
                        : pred == "ge" ? CmpPred::GE
                                       : CmpPred::T;
            res = bin(b, Op::ICmp, Ty::B1, vin(b, i, 0, false), vin(b, i, 1, false), i.off,
                      uint8_t(p) | (sgn ? 16u : 0u));
        } else {
            return fail(Reason::unsupported_operation, &i, std::string("unlifted compare ") + i.name());
        }
        ValueId masked = bin(b, Op::LAnd, Ty::B1, exec_lane_bit(b, i.off), res, i.off);
        ValueId mv = un(b, Op::MaskFromLane, Ty::Mask, masked, i.off);
        if (is_x) {
            write_exec(b, mv);
        } else {
            const uint16_t md = (i.fmt == Fmt::VOP3) ? i.dst : (i.var == Var::sdwa ? i.sdst : kVcc);
            write_mask(b, md, mv);
        }
        return true;
    }

    return -1;
}

} // namespace xlat::ir::lift
