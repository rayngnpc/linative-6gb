// Complete RDNA2 -> xlat::ir SSA lifter (Braun et al. 2013 on-the-fly SSA construction over reducible Cfg).
//
// Design properties:
//   1. Faithful: NEVER mutates CFG or erases waterfalls (waterfalls are erased by a dedicated IR pass with strict
//      preconditions). Every decoded instruction in the corpus lifts to a typed SSA instruction with all modifiers,
//      rounding modes, memory widths, and explicit `exec` predicates preserved.
//   2. Dual-namespace Braun SSA for SGPRs:
//        - `kExec` lives in a dedicated `Ty::Mask` slot (always `Ty::Mask` Phis).
//        - `kScc` lives in a dedicated `Ty::B1` slot (always `Ty::B1` Phis).
//        - SGPRs `0..124` (including `vcc` 106/107) maintain both a 32-bit `Ty::U32` namespace AND a lazy `Ty::Mask`
//          pair namespace: writing a mask (`v_cmp`, `s_and_b64`, `s_and_saveexec`, ...) updates the `Mask` namespace
//          and marks the `U32` halves lazy (`MaskLo`/`MaskHi` emitted ONLY if read as `U32` data); writing a `U32`
//          marks the enclosing `Mask` slot lazy (`MaskFromBits` emitted ONLY if read as a `Mask`). Pure mask loops
//          get pure `Ty::Mask` Phis; pure scalar loops get pure `Ty::U32` Phis; mixed SGPR reuse stays 100% type-safe.
//   3. All 6 stages supported: compute (PRIV + builder), vertex, pixel, mesh, export_vertex, geometry, plus
//      compute_shell test mode.
#include "ir_lift_impl.h"

namespace xlat::ir::lift {

using namespace xlat::isa;

void Lifter::write_scc(BlockId b, ValueId bv) {
    scc_cur[b] = resolve(bv);
    if (tracking_writes)
        wrote_scc = true;
}

void Lifter::write_u32(BlockId b, int r, ValueId v) {
    if (r < 0 || r >= kNumU32Regs || r == kNull)
        return;
    if (r == kExec || r == kExec + 1) {
        // Partial 32-bit write to exec_lo / exec_hi!
        ValueId old_e = read_exec(b);
        ValueId lo = (r == kExec) ? resolve(v) : un(b, Op::MaskLo, Ty::U32, old_e, cur_pc);
        ValueId hi =
            (in.wave == 64) ? ((r == kExec + 1) ? resolve(v) : un(b, Op::MaskHi, Ty::U32, old_e, cur_pc)) : m.c32(0);
        write_exec(b, bin(b, Op::MaskFromBits, Ty::Mask, lo, hi, cur_pc));
        return;
    }
    v = resolve(v);
    if (tracking_writes)
        wrote_reg[r] = 1;
    if (r < kNumMaskSlots) {
        const uint16_t base = mask_base(uint16_t(r));
        // Preserve the untouched sibling half in wave64 before invalidating mask_cur[b][base].
        if (in.wave == 64 && base + 1 < kNumMaskSlots && mask_cur[b][base] && mask_cur[b][base] != kLazyFromOther) {
            const int other = (r == int(base)) ? int(base + 1) : int(base);
            if (u32_cur[b][other] == kLazyFromOther) {
                const ValueId mv = resolve(mask_cur[b][base]);
                const Op lop = (other == int(base + 1)) ? Op::MaskHi : Op::MaskLo;
                u32_cur[b][other] = emit_before_term(
                    b, IrInst{.op = lop, .ty = Ty::U32, .nresults = 0, .block = b, .args = {mv}}, cur_pc);
            }
        }
        mask_cur[b][base] = kLazyFromOther;
    }
    u32_cur[b][r] = v;
}

void Lifter::write_mask(BlockId b, uint16_t r, ValueId mv) {
    mv = resolve(mv);
    if (r == kNull)
        return;
    if (r == kExec) {
        write_exec(b, mv);
        return;
    }
    if (r >= kNumMaskSlots)
        return;
    const uint16_t base = mask_base(r);
    if (tracking_writes) {
        wrote_reg[base] = 1;
        if (in.wave == 64 && base + 1 < kNumMaskSlots)
            wrote_reg[base + 1] = 1;
    }
    mask_cur[b][base] = mv;
    u32_cur[b][base] = kLazyFromOther;
    if (in.wave == 64 && base + 1 < kNumMaskSlots)
        u32_cur[b][base + 1] = kLazyFromOther;
}

ValueId Lifter::try_remove_trivial_phi(ValueId phi_id, Ty ty) {
    ValueId same = 0;
    const auto& ex = m.insts[phi_id].extra;
    for (size_t k = 0; k < ex.size(); k += 2) {
        const ValueId v = resolve(ex[k]);
        if (v == same || v == phi_id)
            continue;
        if (same != 0)
            return phi_id;
        same = v;
    }
    if (same == 0) {
        same = (ty == Ty::B1) ? m.cbool(false) : (ty == Ty::Mask) ? m.cmask(false) : m.c32(0);
    }
    m.insts[phi_id].op = Op::Copy;
    m.insts[phi_id].args[0] = same;
    m.insts[phi_id].extra.clear();
    m.insts[phi_id].flags |= IF_Dead;
    return same;
}

ValueId Lifter::read_exec(BlockId b) {
    if (exec_cur[b])
        return resolve(exec_cur[b]);
    const auto& preds = m.blocks[b].preds;
    ValueId val = 0;
    if (!sealed[b]) {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::Mask;
        val = m.add(b, std::move(phi));
        incomplete[b].push_back({2, kExec, val});
    } else if (preds.empty()) {
        val = m.v_exec_init;
    } else if (preds.size() == 1) {
        val = read_exec(preds[0]);
    } else {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::Mask;
        val = m.add(b, std::move(phi));
        exec_cur[b] = val;
        val = fill_phi(b, 2, kExec, val, Ty::Mask);
    }
    exec_cur[b] = val;
    return resolve(val);
}

ValueId Lifter::read_scc(BlockId b) {
    if (scc_cur[b])
        return resolve(scc_cur[b]);
    const auto& preds = m.blocks[b].preds;
    ValueId val = 0;
    if (!sealed[b]) {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::B1;
        val = m.add(b, std::move(phi));
        incomplete[b].push_back({3, 253, val});
    } else if (preds.empty()) {
        val = get_undef_scc();
    } else if (preds.size() == 1) {
        val = read_scc(preds[0]);
    } else {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::B1;
        val = m.add(b, std::move(phi));
        scc_cur[b] = val;
        val = fill_phi(b, 3, 253, val, Ty::B1);
    }
    scc_cur[b] = val;
    return resolve(val);
}

ValueId Lifter::read_u32(BlockId b, int r) {
    if (r < 0 || r >= kNumU32Regs)
        return m.c32(0);
    if (r == kNull)
        return m.c32(0);
    if (r == kExec)
        return emit_before_term(
            b, IrInst{.op = Op::MaskLo, .ty = Ty::U32, .nresults = 0, .block = b, .args = {read_exec(b)}}, cur_pc);
    if (r == kExec + 1)
        return emit_before_term(
            b, IrInst{.op = Op::MaskHi, .ty = Ty::U32, .nresults = 0, .block = b, .args = {read_exec(b)}}, cur_pc);
    if (u32_cur[b][r] == kLazyFromOther) {
        // Lazily materialize MaskLo / MaskHi from mask_cur[b][base]
        const uint16_t base = mask_base(uint16_t(r));
        const ValueId mv = resolve(mask_cur[b][base]);
        const Op lop = (in.wave == 64 && r == int(base + 1)) ? Op::MaskHi : Op::MaskLo;
        ValueId v =
            emit_before_term(b, IrInst{.op = lop, .ty = Ty::U32, .nresults = 0, .block = b, .args = {mv}}, cur_pc);
        u32_cur[b][r] = v;
        return v;
    }
    if (u32_cur[b][r])
        return resolve(u32_cur[b][r]);
    const auto& preds = m.blocks[b].preds;
    ValueId val = 0;
    if (!sealed[b]) {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::U32;
        val = m.add(b, std::move(phi));
        incomplete[b].push_back({0, uint16_t(r), val});
    } else if (preds.empty()) {
        val = get_undef_u32(uint16_t(r));
    } else if (preds.size() == 1) {
        val = read_u32(preds[0], r);
    } else {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::U32;
        val = m.add(b, std::move(phi));
        u32_cur[b][r] = val;
        val = fill_phi(b, 0, uint16_t(r), val, Ty::U32);
    }
    u32_cur[b][r] = val;
    return resolve(val);
}

ValueId Lifter::read_mask_reg(BlockId b, uint16_t r) {
    if (r == kExec)
        return read_exec(b);
    if (r == kNull)
        return m.cmask(false);
    uint32_t cv = 0;
    if (inline_const32(r, cv)) {
        if (cv == 0)
            return m.cmask(false);
        if (cv == ~0u)
            return m.cmask(true);
        return bin(b, Op::MaskFromBits, Ty::Mask, m.c32(cv),
                   in.wave == 64 ? m.c32(int32_t(cv) < 0 ? ~0u : 0u) : m.c32(0), 0);
    }
    if (r >= kNumMaskSlots)
        return m.cmask(false);
    const uint16_t base = mask_base(r);
    if (mask_cur[b][base] == kLazyFromOther) {
        ValueId lo = read_u32(b, base);
        ValueId hi = (in.wave == 64 && base + 1 < kNumMaskSlots) ? read_u32(b, base + 1) : m.c32(0);
        uint32_t clo = 0, chi = 0;
        ValueId mv = 0;
        if (m.is_const32(lo, clo) && m.is_const32(hi, chi)) {
            if (clo == 0 && (in.wave == 32 || chi == 0))
                mv = m.cmask(false);
            else if (clo == ~0u && (in.wave == 32 || chi == ~0u))
                mv = m.cmask(true);
        }
        if (!mv)
            mv = emit_before_term(
                b, IrInst{.op = Op::MaskFromBits, .ty = Ty::Mask, .nresults = 0, .block = b, .args = {lo, hi}}, 0);
        mask_cur[b][base] = mv;
        return mv;
    }
    if (mask_cur[b][base])
        return resolve(mask_cur[b][base]);
    const auto& preds = m.blocks[b].preds;
    ValueId val = 0;
    if (!sealed[b]) {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::Mask;
        val = m.add(b, std::move(phi));
        incomplete[b].push_back({1, base, val});
    } else if (preds.empty()) {
        // If entry initialized u32_cur[0][base] (e.g. compute_shell or driver block zero), promote lazily!
        if (u32_cur[0][base] && u32_cur[0][base] != kLazyFromOther) {
            ValueId lo = read_u32(0, base);
            ValueId hi = (in.wave == 64 && base + 1 < kNumMaskSlots) ? read_u32(0, base + 1) : m.c32(0);
            uint32_t clo = 0, chi = 0;
            if (m.is_const32(lo, clo) && m.is_const32(hi, chi) && clo == 0 && (in.wave == 32 || chi == 0))
                val = m.cmask(false);
            else if (m.is_const32(lo, clo) && m.is_const32(hi, chi) && clo == ~0u && (in.wave == 32 || chi == ~0u))
                val = m.cmask(true);
            else
                val = emit_before_term(
                    0, IrInst{.op = Op::MaskFromBits, .ty = Ty::Mask, .nresults = 0, .block = 0, .args = {lo, hi}}, 0);
        } else {
            val = get_undef_mask(base);
        }
    } else if (preds.size() == 1) {
        val = read_mask_reg(preds[0], base);
    } else {
        IrInst phi;
        phi.op = Op::Phi;
        phi.ty = Ty::Mask;
        val = m.add(b, std::move(phi));
        mask_cur[b][base] = val;
        val = fill_phi(b, 1, base, val, Ty::Mask);
    }
    mask_cur[b][base] = val;
    return resolve(val);
}

ValueId Lifter::fill_phi(BlockId b, uint8_t kind, uint16_t reg, ValueId phi_id, Ty ty) {
    std::vector<ValueId> ops;
    ops.reserve(m.blocks[b].preds.size() * 2);
    for (BlockId pr : m.blocks[b].preds) {
        ValueId v = (kind == 0)   ? read_u32(pr, reg)
                    : (kind == 1) ? read_mask_reg(pr, reg)
                    : (kind == 2) ? read_exec(pr)
                                  : read_scc(pr);
        ops.push_back(resolve(v));
        ops.push_back(pr);
    }
    m.insts[phi_id].extra = std::move(ops);
    return try_remove_trivial_phi(phi_id, ty);
}

void Lifter::seal_block(BlockId b) {
    if (sealed[b])
        return;
    auto inc = std::move(incomplete[b]);
    incomplete[b].clear();
    for (const IncPhi& ip : inc) {
        Ty ty = ip.kind == 0 ? Ty::U32 : ip.kind == 3 ? Ty::B1 : Ty::Mask;
        ValueId res = fill_phi(b, ip.kind, ip.reg, ip.phi, ty);
        if (res != ip.phi) {
            if (ip.kind == 0 && u32_cur[b][ip.reg] == ip.phi)
                u32_cur[b][ip.reg] = res;
            else if (ip.kind == 1 && mask_cur[b][ip.reg] == ip.phi)
                mask_cur[b][ip.reg] = res;
            else if (ip.kind == 2 && exec_cur[b] == ip.phi)
                exec_cur[b] = res;
            else if (ip.kind == 3 && scc_cur[b] == ip.phi)
                scc_cur[b] = res;
        }
    }
    sealed[b] = 1;
}

bool Lifter::is_live_mask_pair_rec(BlockId b, uint16_t base, int depth) const {
    if (mask_cur[b][base] != 0)
        return mask_cur[b][base] != kLazyFromOther;
    if (u32_cur[b][base] != 0 || (in.wave == 64 && base + 1 < kNumMaskSlots && u32_cur[b][base + 1] != 0))
        return false;
    if (depth >= 16)
        return false;
    const auto& preds = m.blocks[b].preds;
    if (preds.empty())
        return false;
    const uint32_t brpo = g.blocks[b].rpo;
    if (preds.size() == 1) {
        const BlockId pr = preds[0];
        return g.blocks[pr].rpo < brpo && is_live_mask_pair_rec(pr, base, depth + 1);
    }
    if (!sealed[b])
        return false;
    bool any = false;
    for (BlockId pr : preds) {
        if (g.blocks[pr].rpo >= brpo)
            return false;
        if (!is_live_mask_pair_rec(pr, base, depth + 1))
            return false;
        any = true;
    }
    return any;
}

bool Lifter::is_live_mask_pair(BlockId b, uint16_t r) const {
    if (r == kExec)
        return true;
    if (r >= kNumMaskSlots || r == kNull)
        return false;
    const uint16_t base = mask_base(r);
    return mask_cur[b][base] != 0 && mask_cur[b][base] != kLazyFromOther;
}

namespace {

bool inst_reads_scc(const Inst& i) {
    switch (i.op) {
    case I_s_cbranch_scc0:
    case I_s_cbranch_scc1:
    case I_s_cselect_b32:
    case I_s_cselect_b64:
    case I_s_addc_u32:
    case I_s_subb_u32:
        return true;
    default:
        break;
    }
    return i.src[0] == 253 || i.src[1] == 253 || i.src[2] == 253 || i.dst == 253;
}

bool inst_writes_scc(const Inst& i) {
    switch (i.op) {
    case I_s_and_b64:
    case I_s_or_b64:
    case I_s_xor_b64:
    case I_s_andn2_b64:
    case I_s_not_b64:
    case I_s_and_saveexec_b32:
    case I_s_and_saveexec_b64:
    case I_s_or_saveexec_b32:
    case I_s_or_saveexec_b64:
    case I_s_andn2_wrexec_b32:
    case I_s_andn2_wrexec_b64:
    case I_s_cmp_eq_u64:
    case I_s_cmp_lg_u64:
    case I_s_wqm_b32:
    case I_s_wqm_b64:
    case I_s_bcnt1_i32_b64:
    case I_s_and_b32:
    case I_s_or_b32:
    case I_s_xor_b32:
    case I_s_andn2_b32:
    case I_s_orn2_b32:
    case I_s_not_b32:
    case I_s_add_u32:
    case I_s_add_i32:
    case I_s_addk_i32:
    case I_s_addc_u32:
    case I_s_sub_u32:
    case I_s_sub_i32:
    case I_s_subb_u32:
    case I_s_lshl_b32:
    case I_s_lshr_b32:
    case I_s_ashr_i32:
    case I_s_lshl_b64:
    case I_s_lshr_b64:
    case I_s_min_u32:
    case I_s_max_u32:
    case I_s_min_i32:
    case I_s_max_i32:
    case I_s_abs_i32:
    case I_s_bfe_u32:
    case I_s_bfe_i32:
    case I_s_bcnt1_i32_b32:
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
    case I_s_cmp_ge_i32:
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
    case I_s_cmpk_le_u32:
        return true;
    default:
        return false;
    }
}

} // namespace

void Lifter::compute_scc_liveness() {
    const size_t nb = g.blocks.size();
    std::vector<uint8_t> use(nb, 0), def(nb, 0), live_in(nb, 0);
    scc_live_out.assign(nb, 0);
    for (BlockId b : g.order) {
        const Cfg::Block& B = g.blocks[b];
        for (uint32_t k = B.first; k <= B.last; k++) {
            const Inst& ins = d.insts[k];
            if (!def[b] && inst_reads_scc(ins))
                use[b] = 1;
            if (inst_writes_scc(ins))
                def[b] = 1;
        }
        if (in.compute_shell && B.nsucc == 0)
            scc_live_out[b] = 1;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = g.order.rbegin(); it != g.order.rend(); ++it) {
            const BlockId b = *it;
            const Cfg::Block& B = g.blocks[b];
            uint8_t out = (in.compute_shell && B.nsucc == 0) ? 1 : 0;
            for (uint32_t q = 0; q < B.nsucc; q++)
                out |= live_in[g.succ[B.succ_at + q]];
            const uint8_t lin = use[b] | (out & uint8_t(!def[b]));
            if (out != scc_live_out[b] || lin != live_in[b]) {
                scc_live_out[b] = out;
                live_in[b] = lin;
                changed = true;
            }
        }
    }
}

// --- Operand readers ---
ValueId Lifter::src32(BlockId b, const Inst& i, uint16_t r) {
    uint32_t cv = 0;
    if (inline_const32(r, cv))
        return m.c32(cv);
    if (r == kLiteral)
        return m.c32(i.lit);
    if (r == kNull)
        return m.c32(0);
    if (r == kPopsExiting && in.pops)
        return m.c32(kPopsExitingWave);
    if (r == 253 /* scc */)
        return tri(b, Op::Select, Ty::U32, read_scc(b), m.c32(1), m.c32(0), i.off);
    if (r == 251 /* vccz */)
        return tri(b, Op::Select, Ty::U32,
                   un(b, Op::LNot, Ty::B1, un(b, Op::MaskAny, Ty::B1, read_mask_reg(b, kVcc), i.off), i.off), m.c32(1),
                   m.c32(0), i.off);
    if (r == 252 /* execz */)
        return tri(b, Op::Select, Ty::U32,
                   un(b, Op::LNot, Ty::B1, un(b, Op::MaskAny, Ty::B1, read_exec(b), i.off), i.off), m.c32(1), m.c32(0),
                   i.off);
    return read_u32(b, r);
}

ValueId Lifter::src64(BlockId b, const Inst& i, uint16_t r, bool as_f64) {
    uint64_t cv = 0;
    if (inline_const64(r, cv, as_f64))
        return m.c64(cv, as_f64 ? Ty::F64 : Ty::U64);
    if (r == kLiteral) {
        // N2: RDNA2 sign-extends 32-bit integer literals to 64 bits (f64 literals occupy high 32 bits).
        uint64_t lit64 = as_f64 ? (uint64_t(i.lit) << 32) : uint64_t(int64_t(int32_t(i.lit)));
        return m.c64(lit64, as_f64 ? Ty::F64 : Ty::U64);
    }
    if (r == kNull)
        return m.c64(0, as_f64 ? Ty::F64 : Ty::U64);
    ValueId lo = src32(b, i, r);
    ValueId hi = src32(b, i, uint16_t(r + 1));
    ValueId p = bin(b, Op::Pack64, Ty::U64, lo, hi, i.off);
    return as_f64 ? un(b, Op::Bitcast, Ty::F64, p, i.off) : p;
}

// B2: 16-bit operand reader (raw register word; inline float constants 240..248 arrive in binary16).
ValueId Lifter::src16(BlockId b, const Inst& i, uint16_t r, bool fl_inline) {
    if (fl_inline && r >= 240 && r <= 248)
        return m.c32(uint32_t(kF16Inline[r - 240]));
    return src32(b, i, r);
}

// B1 + B2: Apply DPP16 / DPP8 lane movement on src0 (recording B1 write_ok in cur_dpp_write_ok).
ValueId Lifter::apply_dpp_src0(BlockId b, const Inst& i, ValueId v) {
    if (i.var == Var::dpp16) {
        IrInst dpp;
        dpp.op = Op::Dpp16;
        dpp.ty = Ty::Tuple;
        dpp.nresults = 2;
        dpp.args[0] = v;
        dpp.args[1] = read_exec(b);
        dpp.imm = pack_dpp16_meta(i.dpp_ctrl(), i.dpp_bound_ctrl() != 0, i.dpp_fi() != 0, i.dpp_row_mask(),
                                  i.dpp_bank_mask());
        ValueId tid = emit(b, std::move(dpp), i.off);
        cur_dpp_write_ok = un(b, Op::Extract, Ty::B1, tid, i.off, 1);
        return un(b, Op::Extract, Ty::U32, tid, i.off, 0);
    }
    if (i.var == Var::dpp8) {
        const uint64_t imm = (uint64_t(i.w[1] >> 8) & 0xffffffull) | (uint64_t(i.dpp8_fi) << 24);
        return bin(b, Op::Dpp8, Ty::U32, v, read_exec(b), i.off, 0, imm);
    }
    return v;
}

// B2: 16-bit VALU operand reader (applies binary16 inline constants and DPP16/DPP8; leaves SDWA WORD_0/WORD_1
// and neg/abs normalized in pack_f16_meta for the 16-bit op).
ValueId Lifter::vin16(BlockId b, const Inst& i, int k, bool fl_inline) {
    ValueId v = src16(b, i, i.src[k], fl_inline);
    if (k == 0 && (i.var == Var::dpp16 || i.var == Var::dpp8))
        v = apply_dpp_src0(b, i, v);
    return v;
}

// B2: Normalized imm for scalar 16-bit ops (F16*, F16Cmp, PackF16, CvtF32F16, IAddU16, ILShr16, ICmp16).
uint64_t Lifter::norm_f16_imm(const Inst& i, bool allow_clamp, bool keep_hi, bool allow_neg_abs) const {
    uint32_t os = 0, ng = 0, ab = 0, sds = 0, sdu = 0;
    bool cl = false;
    if (i.fmt == Fmt::VOP3) {
        os = i.opsel();
        if (allow_neg_abs) {
            ng = i.neg();
            ab = i.abs();
        }
        if (allow_clamp)
            cl = i.clamp() != 0;
    } else if (i.var == Var::sdwa) {
        if (i.sdwa_sel(0) == 5)
            os |= 1u;
        if (i.sdwa_sel(1) == 5)
            os |= 2u;
        if (i.sdwa_dst_sel() == 5)
            os |= 8u;
        if (allow_neg_abs) {
            if (i.sdwa_neg(0))
                ng |= 1u;
            if (i.sdwa_neg(1))
                ng |= 2u;
            if (i.sdwa_abs(0))
                ab |= 1u;
            if (i.sdwa_abs(1))
                ab |= 2u;
        }
        if (allow_clamp)
            cl = i.sdwa_clamp() != 0;
        sds = i.sdwa_dst_sel();
        sdu = i.sdwa_dst_unused();
    } else if (i.var == Var::dpp16 && allow_neg_abs) {
        if (i.dpp_neg(0))
            ng |= 1u;
        if (i.dpp_neg(1))
            ng |= 2u;
        if (i.dpp_abs(0))
            ab |= 1u;
        if (i.dpp_abs(1))
            ab |= 2u;
    }
    return pack_f16_meta(os, ng, ab, cl, keep_hi, sds, sdu, i.var == Var::sdwa);
}

ValueId Lifter::src_mask(BlockId b, const Inst& i, uint16_t r) {
    if (r == kLiteral) {
        if (i.lit == 0)
            return m.cmask(false);
        if (i.lit == ~0u)
            return m.cmask(true);
        return bin(b, Op::MaskFromBits, Ty::Mask, m.c32(i.lit),
                   in.wave == 64 ? m.c32(int32_t(i.lit) < 0 ? ~0u : 0u) : m.c32(0), i.off);
    }
    return read_mask_reg(b, r);
}

ValueId Lifter::exec_lane_bit(BlockId b, uint32_t pc) {
    ValueId e = read_exec(b);
    bool all = false;
    if (m.is_const_mask(e, all))
        return m.cbool(all);
    if (cached_exec_blk == b && cached_exec_mask == e && cached_exec_bit)
        return cached_exec_bit;
    ValueId bit = un(b, Op::MaskLaneBit, Ty::B1, e, pc);
    cached_exec_blk = b;
    cached_exec_mask = e;
    cached_exec_bit = bit;
    return bit;
}

// VALU source reader with SDWA, DPP16, DPP8, and VOP3 abs/neg modifiers!
ValueId Lifter::vin(BlockId b, const Inst& i, int k, bool fl) {
    ValueId v = src32(b, i, i.src[k]);
    if (i.var == Var::sdwa) {
        const uint32_t sel = i.sdwa_sel(k), sx = i.sdwa_sext(k);
        if (sel < 6) {
            const uint32_t off = sel < 4 ? 8u * sel : 16u * (sel - 4u);
            const uint32_t w = sel < 4 ? 8u : 16u;
            v = tri(b, sx ? Op::IBfeS : Op::IBfeU, Ty::U32, v, m.c32(off), m.c32(w), i.off);
        }
        if (fl && i.sdwa_abs(k))
            v = bin(b, Op::IAnd, Ty::U32, v, m.c32(0x7fffffffu), i.off);
        if (fl && i.sdwa_neg(k))
            v = bin(b, Op::IXor, Ty::U32, v, m.c32(0x80000000u), i.off);
        return v;
    }
    if (i.var == Var::dpp16) {
        if (k == 0)
            v = apply_dpp_src0(b, i, v);
        if (fl && i.dpp_abs(k))
            v = bin(b, Op::IAnd, Ty::U32, v, m.c32(0x7fffffffu), i.off);
        if (fl && i.dpp_neg(k))
            v = bin(b, Op::IXor, Ty::U32, v, m.c32(0x80000000u), i.off);
        return v;
    }
    if (i.var == Var::dpp8 && k == 0) {
        return apply_dpp_src0(b, i, v);
    }
    if (i.fmt == Fmt::VOP3 && fl) {
        if (i.abs() >> k & 1)
            v = bin(b, Op::IAnd, Ty::U32, v, m.c32(0x7fffffffu), i.off);
        if (i.neg() >> k & 1)
            v = bin(b, Op::IXor, Ty::U32, v, m.c32(0x80000000u), i.off);
    }
    return v;
}

ValueId Lifter::vin_f32(BlockId b, const Inst& i, int k) {
    ValueId v = src32(b, i, i.src[k]);
    bool has_abs = false, has_neg = false;
    if (i.var == Var::sdwa) {
        const uint32_t sel = i.sdwa_sel(k), sx = i.sdwa_sext(k);
        if (sel < 6) {
            const uint32_t off = sel < 4 ? 8u * sel : 16u * (sel - 4u);
            const uint32_t w = sel < 4 ? 8u : 16u;
            v = tri(b, sx ? Op::IBfeS : Op::IBfeU, Ty::U32, v, m.c32(off), m.c32(w), i.off);
        }
        has_abs = i.sdwa_abs(k) != 0;
        has_neg = i.sdwa_neg(k) != 0;
    } else if (i.var == Var::dpp16) {
        if (k == 0)
            v = apply_dpp_src0(b, i, v);
        has_abs = i.dpp_abs(k) != 0;
        has_neg = i.dpp_neg(k) != 0;
    } else if (i.var == Var::dpp8) {
        if (k == 0)
            v = apply_dpp_src0(b, i, v);
    } else if (i.fmt == Fmt::VOP3) {
        has_abs = (i.abs() >> k & 1) != 0;
        has_neg = (i.neg() >> k & 1) != 0;
    }
    v = to_f32(b, v, i.off);
    if (has_abs) {
        uint32_t c = 0;
        if (m.is_const32(v, c))
            v = m.c32(c & 0x7fffffffu, Ty::F32);
        else if (m.insts[v].op == Op::FAbs)
            ;
        else if (m.insts[v].op == Op::FNeg && m.insts[v].args[0])
            v = un(b, Op::FAbs, Ty::F32, m.insts[v].args[0], i.off);
        else
            v = un(b, Op::FAbs, Ty::F32, v, i.off);
    }
    if (has_neg) {
        uint32_t c = 0;
        if (m.is_const32(v, c))
            v = m.c32(c ^ 0x80000000u, Ty::F32);
        else if (m.insts[v].op == Op::FNeg && m.insts[v].args[0])
            v = resolve(m.insts[v].args[0]);
        else
            v = un(b, Op::FNeg, Ty::F32, v, i.off);
    }
    return v;
}

// VALU destination writer with exact FOutMod/FClamp01 (B3), SDWA dst_sel/dst_unused, DPP16 write_ok (B1), and exec
// LaneSelect!
void Lifter::vout(BlockId b, const Inst& i, uint16_t dst_reg, ValueId v, bool fl, bool raw16_dst) {
    if (dst_reg == kNull || dst_reg == kNone)
        return;
    v = resolve(v);
    const bool is_f32_op = fl && (i.fmt == Fmt::VOP3 || i.fmt == Fmt::VOP3P || i.var == Var::sdwa);
    if (is_f32_op) {
        const uint32_t om = (i.var == Var::sdwa) ? i.sdwa_omod() : (i.fmt == Fmt::VOP3 ? i.omod() : 0u);
        const uint32_t cl = (i.var == Var::sdwa) ? i.sdwa_clamp() : i.clamp();
        if (om)
            v = to_u32(b, un(b, Op::FOutMod, Ty::F32, to_f32(b, v, i.off), i.off, uint8_t(om)), i.off);
        if (cl)
            v = to_u32(b, un(b, Op::FClamp01, Ty::F32, to_f32(b, v, i.off), i.off), i.off);
    }
    if (!raw16_dst && i.var == Var::sdwa && i.sdwa_dst_sel() < 6) {
        const uint32_t dsel = i.sdwa_dst_sel(), unused = i.sdwa_dst_unused();
        const uint32_t off = dsel < 4 ? 8u * dsel : 16u * (dsel - 4u);
        const uint32_t mask = dsel < 4 ? 0xffu : 0xffffu;
        ValueId field = bin(b, Op::IAnd, Ty::U32, v, m.c32(mask), i.off);
        if (off)
            field = bin(b, Op::IShl, Ty::U32, field, m.c32(off), i.off);
        if (unused == 2 /* PRESERVE */) {
            ValueId oldv = read_u32(b, dst_reg);
            ValueId keep = bin(b, Op::IAnd, Ty::U32, oldv, m.c32(~(mask << off)), i.off);
            v = bin(b, Op::IOr, Ty::U32, keep, field, i.off);
        } else if (unused == 1 /* SEXT */) {
            const uint32_t w = dsel < 4 ? 8u : 16u;
            ValueId sx = tri(b, Op::IBfeS, Ty::U32, v, m.c32(0), m.c32(w), i.off);
            v = off ? bin(b, Op::IShl, Ty::U32, sx, m.c32(off), i.off) : sx;
        } else {
            v = field;
        }
    }
    if (dst_reg < kVgpr0) {
        write_u32(b, dst_reg, v);
        return;
    }
    ValueId eb = exec_lane_bit(b, i.off);
    if (cur_dpp_write_ok) {
        bool eb_c = false;
        eb = (m.is_const_bool(eb, eb_c) && eb_c) ? cur_dpp_write_ok
                                                 : bin(b, Op::LAnd, Ty::B1, eb, cur_dpp_write_ok, i.off);
    }
    bool eb_c = false;
    if (m.is_const_bool(eb, eb_c) && eb_c) {
        write_u32(b, dst_reg, v);
    } else {
        ValueId oldv = read_u32(b, dst_reg);
        write_u32(b, dst_reg, tri(b, Op::LaneSelect, Ty::U32, eb, v, oldv, i.off));
    }
}

void Lifter::vout(BlockId b, const Inst& i, ValueId v, bool fl, bool raw16_dst) {
    vout(b, i, i.dst, v, fl, raw16_dst);
}

void Lifter::set_scc_nz(BlockId b, ValueId v, uint32_t pc) {
    if (!cur_scc_live) {
        note_scc_write();
        return;
    }
    write_scc(b, bin(b, Op::ICmp, Ty::B1, v, m.c32(0), pc, uint8_t(CmpPred::NE)));
}

void Lifter::set_scc_nz64(BlockId b, ValueId v64, uint32_t pc) {
    if (!cur_scc_live) {
        note_scc_write();
        return;
    }
    write_scc(b, bin(b, Op::ICmp64, Ty::B1, v64, m.c64(0), pc, uint8_t(CmpPred::NE)));
}

void Lifter::set_scc_mask_any(BlockId b, ValueId mv, uint32_t pc) {
    if (!cur_scc_live) {
        note_scc_write();
        return;
    }
    write_scc(b, un(b, Op::MaskAny, Ty::B1, mv, pc));
}

// --- Launch register initialization (all 6 stages + compute_shell) ---
void Lifter::init_launch() {
    m.v_res_base = make_entry(EntryKind::ResBase, 0, Ty::U64);
    m.v_smp_base = make_entry(EntryKind::SmpBase, 0, Ty::U64);
    m.v_safe_addr = make_entry(EntryKind::SafeAddr, 0, Ty::U64);

    // Launch exec mask
    {
        IrInst me;
        me.op = Op::MaskEntry;
        me.ty = Ty::Mask;
        me.scope = launch_entry_scope(m, me);
        m.v_exec_init = m.add_entry(me);
        if (!in.compute_shell && !in.builder && (in.stage == Stage::compute || in.stage == Stage::mesh)) {
            const uint32_t threads = in.group[0] * in.group[1] * in.group[2];
            if (threads > 0 && threads % uint32_t(in.wave) == 0)
                m.v_exec_init = m.cmask(true);
        }
        // Not for vertex, export-vertex or geometry: a draw's last wave can be partial, so their launch mask is the
        // shell's to give (each invocation's own lane in the independent form; a mask read as data must be refused
        // as today's translator does, S3/S4, unless the shell knows the launched count).
        write_exec(0, m.v_exec_init);
    }

    const uint32_t arg_base =
        in.stage == Stage::compute                                                                     ? 4u
        : (in.stage == Stage::mesh || in.stage == Stage::geometry || in.stage == Stage::export_vertex) ? 16u
                                                                                                       : 8u;
    if (in.compute_shell) {
        for (int r = 0; r < 126; r++)
            write_u32(0, r, make_entry(EntryKind::ComputeTestSgpr, uint32_t(r), Ty::U32));
        write_scc(0, make_entry(EntryKind::ComputeTestScc, 0, Ty::B1));
        // A program body with its root signature (gfx_whole.py, compute.py): the root arguments keep their kinds
        // (design 5.2 places a pointer by them), their values from the job's registers.
        if (in.rs) {
            m.arg_base = arg_base;
            for (uint32_t k = 0; k < in.rs->dwords.size() && arg_base + k < 126; k++) {
                ValueId v = make_entry(EntryKind::RootArg, k, Ty::U32, 0, ~0u, uint8_t(in.rs->dwords[k]));
                m.v_root_args.push_back(v);
                write_u32(0, int(arg_base + k), v);
            }
        }
        return;
    }

    if (in.builder) {
        write_u32(0, 0, make_entry(EntryKind::RootTableAddrLo, 0, Ty::U32));
        write_u32(0, 1, make_entry(EntryKind::RootTableAddrHi, 0, Ty::U32));
        write_u32(0, 2, m.c32(0));
        write_u32(0, 3, m.c32(0));
        m.v_gid[0] = make_entry(EntryKind::GroupId, 0, Ty::U32);
        write_u32(0, 4, m.v_gid[0]);
        const uint32_t lim = in.group[0] ? in.group[0] - 1u : 0u;
        m.v_tid[0] = make_entry(EntryKind::ThreadId, 0, Ty::U32, 0, lim);
        write_u32(0, kVgpr0, m.v_tid[0]);
        return;
    }

    // PRIV root-signature stages
    m.arg_base = arg_base;
    for (uint32_t r = 0; r < arg_base; r++)
        write_u32(0, int(r), m.c32(0));
    if (in.rs) {
        m.v_root_args.reserve(in.rs->dwords.size());
        for (uint32_t k = 0; k < in.rs->dwords.size(); k++) {
            ValueId v = make_entry(EntryKind::RootArg, k, Ty::U32, 0, ~0u, uint8_t(in.rs->dwords[k]));
            m.v_root_args.push_back(v);
            write_u32(0, int(arg_base + k), v);
        }
    }
    const uint32_t n_args = in.rs ? uint32_t(in.rs->dwords.size()) : 0u;

    switch (in.stage) {
    case Stage::compute: {
        const uint32_t user_sgprs = (in.rsrc2 >> 1) & 31u;
        const uint32_t tgid_en = (in.rsrc2 >> 7) & 7u;
        uint32_t r = user_sgprs;
        for (int ax = 0; ax < 3; ax++) {
            if (tgid_en >> ax & 1) {
                m.v_gid[ax] = make_entry(EntryKind::GroupId, uint32_t(ax), Ty::U32);
                write_u32(0, int(r++), m.v_gid[ax]);
            }
        }
        const uint32_t ntids = ((in.rsrc2 >> 11) & 3u) + 1u;
        for (uint32_t ax = 0; ax < ntids && ax < 3; ax++) {
            const uint32_t lim = in.group[ax] ? in.group[ax] - 1u : 0u;
            m.v_tid[ax] = make_entry(EntryKind::ThreadId, ax, Ty::U32, 0, lim);
            write_u32(0, int(kVgpr0 + ax), m.v_tid[ax]);
        }
        break;
    }
    case Stage::mesh: {
        write_u32(0, 3, make_entry(EntryKind::MeshStateReg, 0, Ty::U32));
        write_u32(0, kVgpr0 + 5, make_entry(EntryKind::MeshGroupId, 0, Ty::U32));
        for (int v = 0; v < 5; v++)
            write_u32(0, kVgpr0 + v, m.c32(0));
        break;
    }
    case Stage::vertex: {
        write_u32(0, kVgpr0 + 0, make_entry(EntryKind::VertexId, 0, Ty::U32));
        if (in.isg) {
            for (const SigElement& e : *in.isg)
                if (e.system_value == 8) {
                    write_u32(0, kVgpr0 + 3, make_entry(EntryKind::InstanceId, 0, Ty::U32));
                    break;
                }
        }
        break;
    }
    case Stage::pixel: {
        write_u32(0, int(arg_base + n_args), make_entry(EntryKind::PrimMask, 0, Ty::U32));
        if (in.pops)
            write_u32(0, int(arg_base + n_args + 1), make_entry(EntryKind::PopsOverlap, 0, Ty::U32));
        write_u32(0, kVgpr0 + 0, make_entry(EntryKind::InterpI, 0, Ty::U32));
        write_u32(0, kVgpr0 + 1, make_entry(EntryKind::InterpJ, 0, Ty::U32));
        uint32_t pos = 0, face = 0;
        if (in.isg)
            for (const SigElement& e : *in.isg) {
                if (e.system_value == 1)
                    pos |= e.rw_mask;
                if (e.system_value == 9)
                    face |= e.rw_mask;
            }
        if (in.osg)
            for (const SigElement& e : *in.osg)
                if (e.system_value == 67 || e.system_value == 68)
                    pos |= 4;
        int next = kVgpr0 + 2;
        for (uint32_t k = 0; k < 4; k++)
            if (pos >> k & 1)
                write_u32(0, next++, make_entry(EntryKind::FragCoord, k, Ty::U32));
        if (face)
            write_u32(0, next, make_entry(EntryKind::FrontFacing, 0, Ty::U32));
        break;
    }
    case Stage::export_vertex: {
        write_u32(0, 3, make_entry(EntryKind::ExportStateReg, 0, Ty::U32));
        for (int r = 0; r < 5; r++)
            write_u32(0, kVgpr0 + r, m.c32(0));
        write_u32(0, kVgpr0 + 5, make_entry(EntryKind::VertexId, 0, Ty::U32));
        break;
    }
    case Stage::geometry: {
        write_u32(0, 2, make_entry(EntryKind::GsOutBase, 0, Ty::U32));
        write_u32(0, 3, make_entry(EntryKind::GsStateReg, 0, Ty::U32));
        write_u32(0, 8, make_entry(EntryKind::GsDriverRecLo, 0, Ty::U32));
        write_u32(0, 9, make_entry(EntryKind::GsDriverRecHi, 0, Ty::U32));
        write_u32(0, kVgpr0 + 0, make_entry(EntryKind::GsVertOff01, 0, Ty::U32));
        write_u32(0, kVgpr0 + 1, make_entry(EntryKind::GsVertOff2, 0, Ty::U32));
        write_u32(0, kVgpr0 + 2, make_entry(EntryKind::GsPrimId, 0, Ty::U32));
        write_u32(0, kVgpr0 + 3, m.c32(0));
        write_u32(0, kVgpr0 + 4, m.c32(0));
        break;
    }
    }
}

bool Lifter::run() {
    const uint32_t nb = uint32_t(g.blocks.size());
    m.stage = in.stage;
    m.wave = in.wave;
    m.compute_shell = in.compute_shell;
    m.builder = in.builder;
    m.pops = in.pops;
    m.rsrc2 = in.rsrc2;
    for (int k = 0; k < 3; k++)
        m.group[k] = in.group[k];
    m.lds_bytes = in.lds_bytes;
    m.vgprs = vgpr_count;
    m.gs_max_vertices = in.gs_max_vertices;
    m.mesh_max_vertices = in.mesh_max_vertices;
    m.mesh_max_primitives = in.mesh_max_primitives;
    // read-xlat finding 4: all 26,759 corpus programs have initial MODE = 0xC0 (f32 denormals flushed, f16/f64 kept,
    // round to nearest), which the writers hard-code. Refuse any other non-zero header MODE by name rather than
    // translating it silently (0 is the default for raw-code unit tests without a container header).
    if (in.init_fp_mode != 0 && in.init_fp_mode != 0xC0u) {
        ref = {Reason::unsupported_form, 0, {}, "initial MODE register != 0xC0"};
        return false;
    }
    m.init_mode_raw = in.init_fp_mode;
    m.init_fp_mode = (in.init_fp_mode >> 2) & 3u;
    if (in.rs)
        m.rs = *in.rs;
    if (in.isg)
        m.isg = *in.isg;
    if (in.osg)
        m.osg = *in.osg;
    if (in.slots)
        m.slots = *in.slots;
    m.code = in.code;
    m.code_words = in.code_words;
    m.code_end_words = in.code_end_words;

    // Mirror Cfg blocks & edges 1-to-1 (only reachable blocks in g.order get preds/succs)
    m.blocks.resize(nb);
    m.set_rpo(g.order);
    std::vector<uint8_t> reachable(nb, 0);
    for (BlockId b : g.order)
        reachable[b] = 1;
    for (BlockId b = 0; b < nb; b++) {
        m.blocks[b].id = b;
        m.blocks[b].dead = !reachable[b];
        if (!reachable[b])
            continue;
        const Cfg::Block& B = g.blocks[b];
        for (uint32_t q = 0; q < B.nsucc; q++) {
            const BlockId s = g.succ[B.succ_at + q];
            m.blocks[b].succs.push_back(s);
            m.blocks[s].preds.push_back(b);
        }
    }

    init_launch();
    tracking_writes = true;
    compute_scc_liveness();

    std::vector<uint32_t> remaining_preds(nb, 0);
    for (BlockId b : g.order)
        for (BlockId pr : m.blocks[b].preds)
            if (!g.is_back(pr, b))
                remaining_preds[b]++;

    for (BlockId b : g.order) {
        if (remaining_preds[b] == 0 && !g.blocks[b].header)
            seal_block(b);
        const Cfg::Block& B = g.blocks[b];
        const uint32_t len = B.last - B.first + 1;
        cur_blk_scc_live.resize(len);
        uint8_t live = scc_live_out[b];
        for (uint32_t k = B.last + 1; k-- > B.first;) {
            cur_blk_scc_live[k - B.first] = live;
            if (inst_writes_scc(d.insts[k]))
                live = 0;
            if (inst_reads_scc(d.insts[k]))
                live = 1;
        }
        for (uint32_t k = B.first; k <= B.last; k++) {
            cur_scc_live = cur_blk_scc_live[k - B.first] != 0;
            if (!lift_inst(b, d.insts[k]))
                return false;
        }
        if (!m.blocks[b].term) {
            if (m.blocks[b].succs.size() == 1) {
                IrInst br;
                br.op = Op::Branch;
                br.ty = Ty::Void;
                br.imm = m.blocks[b].succs[0];
                emit(b, std::move(br), d.insts[B.last].off);
            } else {
                IrInst rt;
                rt.op = Op::Return;
                rt.ty = Ty::Void;
                emit(b, std::move(rt), d.insts[B.last].off);
            }
        }
        for (BlockId s : m.blocks[b].succs) {
            if (!g.is_back(b, s) && remaining_preds[s] > 0) {
                if (--remaining_preds[s] == 0 && !g.blocks[s].header)
                    seal_block(s);
            }
        }
    }
    for (BlockId b : g.order)
        seal_block(b);

    // Propagate MODE[3:2] (f16/f64 rounding) across CFG edges whenever the program sets MODE (at most ~23 corpus
    // programs). Refuses paths with differing rounding at an f16/f64 op, and any f16/f64 rounding op other than
    // v_interp_p2_f16 under toward-zero rounding (MODE[3:2] == 3).
    if (saw_setreg_mode) {
        const uint8_t init_rm = (in.init_fp_mode >> 2) & 3u;
        std::vector<uint8_t> m_in(nb, 0xffu), m_out(nb, 0xffu);
        if (!g.order.empty())
            m_in[g.order[0]] = init_rm;
        auto join_rm = [](uint8_t a, uint8_t b) -> uint8_t {
            if (a == 0xffu)
                return b;
            if (b == 0xffu || a == b)
                return a;
            return 4u; // differs between paths
        };
        auto mode_of_setreg = [](uint64_t imm) -> uint8_t {
            const uint32_t simm16 = uint32_t(imm & 0xffffu);
            const uint32_t lit = uint32_t(imm >> 16);
            const uint32_t off = (simm16 >> 6) & 0x1fu;
            return uint8_t(((uint64_t(lit) << off) >> 2) & 3u);
        };
        bool changed = true;
        while (changed) {
            changed = false;
            for (BlockId b : g.order) {
                uint8_t rm = (b == g.order[0]) ? init_rm : 0xffu;
                for (BlockId pr : m.blocks[b].preds)
                    rm = join_rm(rm, m_out[pr]);
                if (rm != m_in[b]) {
                    m_in[b] = rm;
                    changed = true;
                }
                uint8_t cur = rm;
                for (ValueId id : m.blocks[b].body)
                    if (m.insts[id].op == Op::SetRegMode)
                        cur = mode_of_setreg(m.insts[id].imm);
                if (cur != m_out[b]) {
                    m_out[b] = cur;
                    changed = true;
                }
            }
        }
        auto is_other_f16_f64_round = [](Op op) {
            switch (op) {
            case Op::FAdd64:
            case Op::FFmaMixLoF16:
            case Op::FFmaMixHiF16:
            case Op::F16Add:
            case Op::F16Sub:
            case Op::F16Mul:
            case Op::F16Fma:
            case Op::F16Rcp:
            case Op::F16Rsq:
            case Op::F16Sqrt:
            case Op::F16Exp2:
            case Op::F16Sin:
            case Op::F16Cos:
            case Op::PkF16Add:
            case Op::PkF16Mul:
            case Op::PkF16Fma:
            case Op::CvtF16F32:
            case Op::CvtF16F32NoNaN:
            case Op::CvtF32F64:
                return true;
            default:
                return false;
            }
        };
        for (BlockId b : g.order) {
            uint8_t cur = m_in[b];
            for (ValueId id : m.blocks[b].body) {
                IrInst& ins = m.insts[id];
                if (ins.op == Op::SetRegMode) {
                    cur = mode_of_setreg(ins.imm);
                    ins.fp_mode = cur;
                    continue;
                }
                ins.fp_mode = cur;
                if (ins.op == Op::InterpP2F16) {
                    if (cur == 4u) {
                        ref = {Reason::unsupported_form,
                               ins.orig_pc,
                               {},
                               "MODE[3:2] (f16 and f64 rounding) differs between paths"};
                        return false;
                    }
                } else if (is_other_f16_f64_round(ins.op)) {
                    if (cur == 4u) {
                        ref = {Reason::unsupported_form,
                               ins.orig_pc,
                               {},
                               "MODE[3:2] (f16 and f64 rounding) differs between paths"};
                        return false;
                    }
                    if (cur == 3u) {
                        ref = {Reason::unsupported_form,
                               ins.orig_pc,
                               {},
                               "an f16 or f64 result under MODE[3:2] toward-zero rounding"};
                        return false;
                    }
                }
            }
        }
    }

    // Snapshot compute_shell live-outs at every Op::Return block (after all blocks are sealed).
    if (in.compute_shell) {
        m.shell_written = wrote_reg;
        m.shell_wrote_scc = wrote_scc;
        for (BlockId b : g.order) {
            if (!m.blocks[b].term || m.insts[m.blocks[b].term].op != Op::Return)
                continue;
            ShellReturnState sr;
            sr.block = b;
            sr.exec = read_exec(b);
            sr.scc = wrote_scc ? read_scc(b) : 0;
            for (uint16_t r = 0; r < kNumU32Regs; r++) {
                if (r == kExec || r == kExec + 1 || !wrote_reg[r])
                    continue;
                sr.regs.push_back({r, read_u32(b, r)});
            }
            m.shell_returns.push_back(std::move(sr));
        }
    }

    // Cascade trivial-phi elimination to a fixed point, then rewrite every operand through Copy chains
    // and strip dead Phis from block phi lists so the lifted module is clean SSA for verify_ir and passes.
    bool changed = true;
    while (changed) {
        changed = false;
        for (BlockId b : g.order) {
            for (ValueId id : m.blocks[b].phis) {
                IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::Phi)
                    continue;
                ValueId rep = try_remove_trivial_phi(id, ins.ty);
                if (rep != id)
                    changed = true;
            }
        }
    }
    for (BlockId b : g.order) {
        IrBlock& B = m.blocks[b];
        auto& phis = B.phis;
        phis.erase(
            std::remove_if(phis.begin(), phis.end(), [&](ValueId id) { return (m.insts[id].flags & IF_Dead) != 0; }),
            phis.end());
        for (ValueId id : phis) {
            auto& ex = m.insts[id].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                ex[k] = resolve(ex[k]);
        }
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                if (ins.args[k])
                    ins.args[k] = resolve(ins.args[k]);
            for (ValueId& v : ins.extra)
                if (v)
                    v = resolve(v);
        }
        if (B.term) {
            IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                if (tm.args[k])
                    tm.args[k] = resolve(tm.args[k]);
            for (ValueId& v : tm.extra)
                if (v)
                    v = resolve(v);
        }
    }
    for (ShellReturnState& sr : m.shell_returns) {
        if (sr.exec)
            sr.exec = resolve(sr.exec);
        if (sr.scc)
            sr.scc = resolve(sr.scc);
        for (auto& [r, v] : sr.regs)
            if (v)
                v = resolve(v);
    }
    return true;
}

// --- Lift one instruction ---
bool Lifter::lift_inst(BlockId b, const Inst& i) {
    cur_dpp_write_ok = 0;
    cur_pc = i.off;

    for (auto f : {&Lifter::lift_control, &Lifter::lift_masks, &Lifter::lift_salu, &Lifter::lift_valu_int,
                   &Lifter::lift_valu_float, &Lifter::lift_half_cvt, &Lifter::lift_movrel, &Lifter::lift_smem,
                   &Lifter::lift_buffer, &Lifter::lift_atomic, &Lifter::lift_lds, &Lifter::lift_image,
                   &Lifter::lift_interp_export, &Lifter::lift_vcmp})
        if (const int r = (this->*f)(b, i); r >= 0)
            return r != 0;
    return fail(Reason::unsupported_operation, &i, std::string("unlifted instruction ") + i.name());
}

// Control & No-ops: 1 lifted, 0 refused, -1 not this family's.
int Lifter::lift_control(BlockId b, const Inst& i) {
    const uint16_t op = i.op;
    const Cfg::Block& B = g.blocks[b];
    (void)B;
    switch (op) {
    case I_s_nop:
    case I_v_nop:
    case I_s_waitcnt:
    case I_s_waitcnt_vscnt:
    case I_s_inst_prefetch:
    case I_s_sleep:
        return true;
    case I_s_setreg_b32: {
        const uint32_t hwreg = i.simm16() & 0x3fu;
        if (hwreg == 25 && in.pops)
            return true; // HW_REG_POPS_PACKER
        return fail(Reason::unsupported_form, &i, "s_setreg_b32 of hardware register " + std::to_string(hwreg));
    }
    case I_s_setreg_imm32_b32: {
        const uint32_t hwreg = i.simm16() & 0x3fu;
        const uint32_t off = (i.simm16() >> 6) & 0x1fu;
        const uint32_t sz = ((i.simm16() >> 11) & 0x1fu) + 1u;
        if (hwreg == 20 || hwreg == 21) // HW_REG_FLAT_SCR_LO / HI
            return true;
        if (hwreg == 1) { // MODE
            const uint32_t field = uint32_t(((1ull << sz) - 1) << off);
            const uint32_t v = uint32_t(uint64_t(i.lit) << off) & field;
            if ((v ^ in.init_fp_mode) & field & ~0xcu)
                return fail(Reason::unsupported_form, &i,
                            "a MODE field other than [3:2] set to a value other than the one it holds");
            if ((field & 0xcu) && ((field & 0xcu) != 0xcu || ((v >> 2) & 3u) == 1u || ((v >> 2) & 3u) == 2u))
                return fail(Reason::unsupported_form, &i,
                            "MODE[3:2] set to a rounding other than nearest even or toward zero");
            if (field & 0xcu) {
                saw_setreg_mode = true;
                cur_fp_mode = uint8_t((v >> 2) & 3u);
                IrInst sr;
                sr.op = Op::SetRegMode;
                sr.ty = Ty::Void;
                sr.imm = uint64_t(i.simm16()) | (uint64_t(i.lit) << 16);
                emit(b, std::move(sr), i.off);
            }
            return true;
        }
        return fail(Reason::unsupported_form, &i, "s_setreg of hardware register " + std::to_string(hwreg));
    }
    case I_s_endpgm: {
        IrInst rt;
        rt.op = Op::Return;
        rt.ty = Ty::Void;
        emit(b, std::move(rt), i.off);
        return true;
    }
    case I_s_branch: {
        IrInst br;
        br.op = Op::Branch;
        br.ty = Ty::Void;
        br.imm = B.nsucc ? g.succ[B.succ_at] : 0;
        emit(b, std::move(br), i.off);
        return true;
    }
    case I_s_setpc_b64: {
        // Long jump or return: Cfg has resolved successor edge (or 0 succs for return).
        if (B.nsucc == 1) {
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = g.succ[B.succ_at];
            emit(b, std::move(br), i.off);
        } else {
            IrInst rt;
            rt.op = Op::Return;
            rt.ty = Ty::Void;
            emit(b, std::move(rt), i.off);
        }
        return true;
    }
    case I_s_swappc_b64: {
        // Vertex fetch at offset 0 of a vertex program (or resolved call): element `reg` of the input signature
        // into v(base + 4 reg) .. +3, every channel (base 4 in a vertex program, 9 in an export-vertex one,
        // today's fetch_base()). In the compute test shell the fetched registers are launch values: no fetch.
        const uint32_t fetch_base = in.stage == Stage::export_vertex ? 9u : 4u;
        uint32_t nf = 0;
        if (in.isg)
            for (const SigElement& e : *in.isg)
                if (e.system_value == 0)
                    nf = std::max(nf, 4u * (e.reg + 1u));
        if (!in.compute_shell)
            m.uses_fetch = true;
        IrInst vf;
        vf.op = Op::VertexFetch;
        vf.ty = nf ? Ty::Tuple : Ty::Void;
        vf.nresults = uint8_t(std::min(nf, 255u));
        vf.args[0] = read_u32(b, kVgpr0 + 0);
        vf.args[1] = read_u32(b, kVgpr0 + 3);
        vf.imm = nf;
        if (!in.compute_shell) {
            ValueId vid = emit(b, std::move(vf), i.off);
            for (const SigElement& e : in.isg ? *in.isg : std::vector<SigElement>{}) {
                if (e.system_value != 0)
                    continue;
                for (uint32_t c = 0; c < 4; c++) {
                    const uint32_t idx = 4u * e.reg + c;
                    if (idx < nf)
                        write_u32(b, int(kVgpr0 + fetch_base + idx),
                                  un(b, Op::Extract, Ty::U32, vid, i.off, uint8_t(idx)));
                }
            }
        }
        // Write return PC pair to dst if not null
        ValueId pc = un(b, Op::GetPc64, Ty::U64, 0, i.off, 0, uint64_t(i.off) + 4u);
        write_u32(b, i.dst, un(b, Op::Lo32, Ty::U32, pc, i.off));
        write_u32(b, i.dst + 1, un(b, Op::Hi32, Ty::U32, pc, i.off));
        return true;
    }
    case I_s_getpc_b64: {
        // a long jump's s_getpc (its s_setpc 16 bytes on, program.cpp) reads no code; mark sub=1 so code_base_word
        // ignores it even if its destination SGPR survives in a dead/join Phi.
        const bool is_long_jump = d.long_jump_at(i.off + 16);
        m.uses_getpc |= !is_long_jump;
        IrInst gp;
        gp.op = Op::GetPc64;
        gp.ty = Ty::U64;
        gp.sub = is_long_jump ? 1 : 0;
        gp.imm = uint64_t(i.off) + 4u;
        ValueId pc = emit(b, std::move(gp), i.off);
        write_u32(b, i.dst, un(b, Op::Lo32, Ty::U32, pc, i.off));
        write_u32(b, i.dst + 1, un(b, Op::Hi32, Ty::U32, pc, i.off));
        return true;
    }
    case I_s_barrier: {
        IrInst bar;
        bar.op = Op::Barrier;
        bar.ty = Ty::Void;
        emit(b, std::move(bar), i.off);
        return true;
    }
    case I_s_sendmsg: {
        IrInst sm;
        sm.op = Op::SendMsg;
        sm.ty = Ty::Void;
        sm.args[0] = read_u32(b, kM0);
        sm.args[1] = read_exec(b);
        sm.imm = i.simm16();
        emit(b, std::move(sm), i.off);
        return true;
    }
    case I_s_cbranch_scc0:
    case I_s_cbranch_scc1:
    case I_s_cbranch_execz:
    case I_s_cbranch_execnz:
    case I_s_cbranch_vccz:
    case I_s_cbranch_vccnz: {
        ValueId cond = 0;
        BranchHint hint = BH_Scalar;
        if (op == I_s_cbranch_scc0 || op == I_s_cbranch_scc1) {
            cond = read_scc(b);
            if (op == I_s_cbranch_scc0)
                cond = un(b, Op::LNot, Ty::B1, cond, i.off);
        } else if (op == I_s_cbranch_execz || op == I_s_cbranch_execnz) {
            cond = un(b, Op::MaskAny, Ty::B1, read_exec(b), i.off);
            if (op == I_s_cbranch_execz) {
                cond = un(b, Op::LNot, Ty::B1, cond, i.off);
                hint = BH_ExecZ;
            } else
                hint = BH_ExecNZ;
        } else {
            cond = un(b, Op::MaskAny, Ty::B1, read_mask_reg(b, kVcc), i.off);
            if (op == I_s_cbranch_vccz) {
                cond = un(b, Op::LNot, Ty::B1, cond, i.off);
                hint = BH_VccZ;
            } else
                hint = BH_VccNZ;
        }
        if (B.nsucc == 1) {
            IrInst br;
            br.op = Op::Branch;
            br.ty = Ty::Void;
            br.imm = g.succ[B.succ_at];
            emit(b, std::move(br), i.off);
        } else if (B.nsucc >= 2) {
            IrInst cb;
            cb.op = Op::CondBranch;
            cb.ty = Ty::Void;
            cb.sub = hint;
            cb.args[0] = cond;
            cb.imm = uint64_t(g.succ[B.succ_at]) | (uint64_t(g.succ[B.succ_at + 1]) << 32);
            emit(b, std::move(cb), i.off);
        }
        return true;
    }

    default:
        return -1;
    }
}

} // namespace xlat::ir::lift

namespace xlat::ir {

bool lift_to_ir(const LiftInput& in, IrModule& out, Refusal& ref) {
    if (!in.d || !in.g) {
        ref = {Reason::bad_container, 0, {}, "lift_to_ir: null Decoded or Cfg"};
        return false;
    }
    lift::Lifter l(in, out, ref);
    return l.run();
}

} // namespace xlat::ir
