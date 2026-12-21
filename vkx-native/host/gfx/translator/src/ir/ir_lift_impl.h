// Complete RDNA2 -> xlat::ir SSA lifter (Braun et al. 2013 on-the-fly SSA construction over reducible Cfg).
// The lifter's inside (ir_lift*.cpp): the Lifter, its state and helpers, and what each part defines.
#pragma once

#include "ir_lift.h"

#include "print.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <string_view>

namespace xlat::ir::lift {

using namespace xlat::isa;

constexpr int kNumU32Regs = 512; // 0..127 SGPRs, 256..511 VGPRs
constexpr int kNumMaskSlots = 128;
constexpr ValueId kLazyFromOther = 0xffffffffu; // sentinel: convert lazily from the other namespace
constexpr uint32_t kPopsExitingWave = 0x10u;

// Binary16 encoding of RDNA2 inline float constants (operand codes 240..248).
constexpr uint16_t kF16Inline[9] = {
    0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118,
};

inline bool inline_const32(uint16_t r, uint32_t& v) {
    if (r >= 128 && r <= 192) {
        v = uint32_t(r - 128);
        return true;
    }
    if (r >= 193 && r <= 208) {
        v = uint32_t(-int(r - 192));
        return true;
    }
    static constexpr uint32_t kF[9] = {0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x40000000u,
                                       0xc0000000u, 0x40800000u, 0xc0800000u, 0x3e22f983u};
    if (r >= 240 && r <= 248) {
        v = kF[r - 240];
        return true;
    }
    return false;
}

inline bool inline_const64(uint16_t r, uint64_t& v, bool as_f64) {
    if (r >= 128 && r <= 192) {
        v = uint64_t(r - 128);
        return true;
    }
    if (r >= 193 && r <= 208) {
        v = uint64_t(int64_t(-int(r - 192)));
        return true;
    }
    if (r >= 240 && r <= 248) {
        static constexpr uint64_t kD[9] = {0x3fe0000000000000ull, 0xbfe0000000000000ull, 0x3ff0000000000000ull,
                                           0xbff0000000000000ull, 0x4000000000000000ull, 0xc000000000000000ull,
                                           0x4010000000000000ull, 0xc010000000000000ull, 0x3fc45f306dc9c883ull};
        if (as_f64) {
            v = kD[r - 240];
            return true;
        }
        uint32_t f32;
        inline_const32(r, f32);
        v = uint64_t(f32);
        return true;
    }
    return false;
}

// Data registers of an image instruction: dmask's components (four for gather and intersection), halved by d16; an
// atomic's one dword or two (cmpswap, or the 64-bit dmask 0x3).
inline int mimg_data_regs(const Inst& i) {
    const bool bvh = i.op == I_image_bvh_intersect_ray || i.op == I_image_bvh64_intersect_ray;
    if (bvh)
        return 4;
    if (i.op == I_image_atomic_add || i.op == I_image_atomic_or || i.op == I_image_atomic_umin ||
        i.op == I_image_atomic_umax || i.op == I_image_atomic_cmpswap)
        return (i.op == I_image_atomic_cmpswap || i.mimg_dmask() == 0x3) ? 2 : 1;
    const bool gather = i.op == I_image_gather4_lz || i.op == I_image_gather4_lz_o || i.op == I_image_gather4_l ||
                        i.op == I_image_gather4_l_o;
    const int ncomp = gather ? 4 : __builtin_popcount(i.mimg_dmask());
    return std::max(1, i.mimg_d16() ? (ncomp + 1) / 2 : ncomp);
}

// The vector registers a program addresses (one past the highest), when the container does not say: each operand at
// the width the instruction uses, not the encoding's widest (a buffer address of one register or none, an image's
// data from dmask). Only the compute test shell's raw instructions take it, for the movrel allocation.
inline uint32_t compute_vgpr_count(const LiftInput& in) {
    uint32_t n = in.vgprs;
    if (n)
        return std::min(256u, n);
    auto bump = [&](uint16_t r, uint32_t regs = 1u) {
        if (r >= kVgpr0 && r < 512)
            n = std::max(n, uint32_t(r - kVgpr0) + regs);
    };
    for (const Inst& i : in.d->insts) {
        if (i.op == I_exp) {
            const uint32_t en = i.exp_en();
            if (i.exp_compr()) {
                if (en & 3u)
                    bump(i.exp_src(0));
                if (en & 12u)
                    bump(i.exp_src(1));
            } else {
                for (int k = 0; k < 4; k++)
                    if (en >> k & 1u)
                        bump(i.exp_src(k));
            }
            continue;
        }
        if (i.fmt == Fmt::MIMG) {
            const int na = std::max(1, mimg_addr_dwords(i));
            if (i.mimg_nsa())
                for (int k = 0; k < na; k++)
                    bump(i.mimg_addr(k));
            else
                bump(i.src[0], uint32_t(na));
            bump(i.dst, uint32_t(mimg_data_regs(i)));
            continue;
        }
        const bool buf = i.fmt == Fmt::MUBUF || i.fmt == Fmt::MTBUF;
        const EncInfo& en = i.info();
        for (uint8_t k = 0; k < en.nops; k++) {
            const OpSpec& sp = en.ops[k];
            uint16_t r = kNone;
            uint32_t regs = std::max(1u, (sp.bits + 31u) / 32u);
            if (sp.role == Role::vdst || sp.role == Role::vdata) {
                r = i.dst;
            } else if (sp.role == Role::src0 || sp.role == Role::vsrc0 || sp.role == Role::vaddr ||
                       sp.role == Role::addr) {
                r = i.src[0];
                if (buf && sp.role == Role::vaddr)
                    regs = uint32_t(i.buf_idxen() != 0) + uint32_t(i.buf_offen() != 0);
                else if (i.fmt == Fmt::GLOBAL && sp.role == Role::vaddr && i.src[2] != kNone && i.src[2] != kNull &&
                         i.src[2] < 126)
                    regs = 1; // a 32-bit offset from saddr
            } else if (sp.role == Role::src1 || sp.role == Role::vsrc1 || sp.role == Role::data0) {
                r = i.src[1];
            } else if (sp.role == Role::src2 || sp.role == Role::vsrc2 || sp.role == Role::data1) {
                r = i.src[2];
            }
            if (regs)
                bump(r, regs);
        }
        bump(i.dst);
        if (!buf || i.buf_idxen() || i.buf_offen())
            bump(i.src[0]);
        bump(i.src[1]);
        bump(i.src[2]);
    }
    return std::min(256u, n);
}

struct Lifter {
    const LiftInput& in;
    const Decoded& d;
    const Cfg& g;
    IrModule& m;
    Refusal& ref;

    // Dual-namespace Braun SSA state per block:
    //   u32_cur[b][0..511] : ValueId of Ty::U32 (or kLazyFromOther if defined by mask_cur)
    //   mask_cur[b][0..127]: ValueId of Ty::Mask (or kLazyFromOther if defined by u32_cur)
    //   exec_cur[b]        : ValueId of Ty::Mask (exec)
    //   scc_cur[b]         : ValueId of Ty::B1   (scc)
    std::vector<std::array<ValueId, kNumU32Regs>> u32_cur;
    std::vector<std::array<ValueId, kNumMaskSlots>> mask_cur;
    std::vector<ValueId> exec_cur;
    std::vector<ValueId> scc_cur;
    std::vector<uint8_t> sealed;

    // Incomplete Phis for unsealed loop headers: kind 0=u32, 1=mask, 2=exec, 3=scc
    struct IncPhi {
        uint8_t kind;
        uint16_t reg;
        ValueId phi;
    };
    std::vector<std::vector<IncPhi>> incomplete;

    // Cached Undef per (kind, reg) at entry so multiple reads of the same unwritten reg share one Undef!
    std::array<ValueId, kNumU32Regs> undef_u32{};
    std::array<ValueId, kNumMaskSlots> undef_mask{};
    ValueId undef_scc = 0;

    uint8_t cur_fp_mode = 0;
    bool saw_setreg_mode = false;
    uint32_t cur_pc =
        0; // the instruction being lifted: what a value it makes lazily on the way (a mask's half) carries
    uint32_t vgpr_count = 0;
    uint32_t vgpr_alloc = 0;
    bool failed = false;
    bool tracking_writes = false;
    std::array<uint8_t, kNumU32Regs> wrote_reg{};
    bool wrote_scc = false;
    ValueId cur_dpp_write_ok = 0; // B1: per-instruction DPP16 write-enable predicate (ANDed into LaneSelect)
    // Exact backward SCC liveness + per-block exec_lane_bit cache.
    std::vector<uint8_t> scc_live_out;
    std::vector<uint8_t> cur_blk_scc_live;
    bool cur_scc_live = true;
    BlockId cached_exec_blk = ~0u;
    ValueId cached_exec_mask = 0;
    ValueId cached_exec_bit = 0;

    Lifter(const LiftInput& in_, IrModule& m_, Refusal& ref_) : in(in_), d(*in_.d), g(*in_.g), m(m_), ref(ref_) {
        const size_t nb = g.blocks.size();
        u32_cur.resize(nb);
        mask_cur.resize(nb);
        for (auto& a : u32_cur)
            a.fill(0);
        for (auto& a : mask_cur)
            a.fill(0);
        exec_cur.assign(nb, 0);
        scc_cur.assign(nb, 0);
        sealed.assign(nb, 0);
        incomplete.resize(nb);
        cur_fp_mode = (in.init_fp_mode >> 2) & 3u; // N3: MODE[3:2] is f16/f64 rounding
        vgpr_count = compute_vgpr_count(in);
        const uint32_t gran = in.wave == 64 ? 4u : 8u;
        vgpr_alloc = std::min(256u, (vgpr_count + gran - 1u) / gran * gran);
    }

    // --- Braun SSA reads & writes ---
    uint16_t mask_base(uint16_t r) const { return (in.wave == 64 && r < 126) ? uint16_t(r & ~1u) : r; }

    void write_exec(BlockId b, ValueId mv) { exec_cur[b] = resolve(mv); }

    bool fail(Reason r, const Inst* i, const std::string& detail) {
        if (!failed) {
            failed = true;
            ref.reason = r;
            ref.offset = i ? i->off : 0;
            ref.text = i ? print(*i, in.wave) : "";
            ref.detail = detail;
        }
        return false;
    }
    // --- Value construction helpers ---
    ValueId resolve(ValueId v) const {
        while (v && v != kLazyFromOther && v < m.insts.size() && m.insts[v].op == Op::Copy && m.insts[v].args[0])
            v = m.insts[v].args[0];
        return v;
    }
    ValueId emit(BlockId b, IrInst ins, uint32_t pc) {
        ins.orig_pc = pc;
        ins.fp_mode = cur_fp_mode;
        return m.add(b, std::move(ins));
    }
    ValueId emit_before_term(BlockId b, IrInst ins, uint32_t pc) {
        // Note: IrModule::add() always appends non-terminators to blocks[b].body (which is BEFORE term!).
        return emit(b, std::move(ins), pc);
    }
    // A launch input; its scope is the one table's (launch_entry_scope, pass_uniformity.cpp: U2-6).
    ValueId make_entry(EntryKind ek, uint32_t idx, Ty ty, uint32_t umin = 0, uint32_t umax = ~0u,
                       uint8_t arg_kind = 0) {
        IrInst e;
        e.op = Op::Entry;
        e.ty = ty;
        e.imm = uint64_t(ek) | (uint64_t(idx) << 8) | (uint64_t(arg_kind) << 24);
        e.scope = launch_entry_scope(m, e);
        e.umin = umin;
        e.umax = umax;
        return m.add_entry(std::move(e));
    }
    // A register read before the program writes it. In the compute test shell every vector register is a launch
    // input (the job gives each lane's), whatever the instruction tables say an operand's width is.
    ValueId get_undef_u32(uint16_t r) {
        if (r < kNumU32Regs && undef_u32[r])
            return undef_u32[r];
        ValueId id = 0;
        if (in.compute_shell && r >= kVgpr0 && r < kVgpr0 + 256u) {
            id = make_entry(EntryKind::ComputeTestVgpr, uint32_t(r - kVgpr0), Ty::U32);
        } else {
            IrInst u;
            u.op = Op::Undef;
            u.ty = Ty::U32;
            u.imm = r;
            u.scope = launch_entry_scope(m, u);
            id = m.add_entry(u);
        }
        if (r < kNumU32Regs)
            undef_u32[r] = id;
        return id;
    }
    ValueId get_undef_mask(uint16_t r) {
        if (r < kNumMaskSlots && undef_mask[r])
            return undef_mask[r];
        IrInst u;
        u.op = Op::Undef;
        u.ty = Ty::Mask;
        u.imm = r;
        u.scope = launch_entry_scope(m, u);
        ValueId id = m.add_entry(u);
        if (r < kNumMaskSlots)
            undef_mask[r] = id;
        return id;
    }
    ValueId get_undef_scc() {
        if (undef_scc)
            return undef_scc;
        IrInst u;
        u.op = Op::Undef;
        u.ty = Ty::B1;
        u.imm = 253;
        u.scope = launch_entry_scope(m, u);
        undef_scc = m.add_entry(u);
        return undef_scc;
    }
    ValueId un(BlockId b, Op op, Ty ty, ValueId a, uint32_t pc, uint8_t sub = 0, uint64_t imm = 0) {
        IrInst ins;
        ins.op = op;
        ins.ty = ty;
        ins.sub = sub;
        ins.args[0] = resolve(a);
        ins.imm = imm;
        return emit(b, std::move(ins), pc);
    }
    ValueId bin(BlockId b, Op op, Ty ty, ValueId a, ValueId x, uint32_t pc, uint8_t sub = 0, uint64_t imm = 0) {
        IrInst ins;
        ins.op = op;
        ins.ty = ty;
        ins.sub = sub;
        ins.args[0] = resolve(a);
        ins.args[1] = resolve(x);
        ins.imm = imm;
        return emit(b, std::move(ins), pc);
    }
    ValueId tri(BlockId b, Op op, Ty ty, ValueId a, ValueId x, ValueId y, uint32_t pc, uint8_t sub = 0,
                uint64_t imm = 0) {
        IrInst ins;
        ins.op = op;
        ins.ty = ty;
        ins.sub = sub;
        ins.args[0] = resolve(a);
        ins.args[1] = resolve(x);
        ins.args[2] = resolve(y);
        ins.imm = imm;
        return emit(b, std::move(ins), pc);
    }
    ValueId to_f32(BlockId b, ValueId v, uint32_t pc) {
        v = resolve(v);
        if (m.insts[v].ty == Ty::F32)
            return v;
        if (m.insts[v].op == Op::Const32)
            return m.c32(uint32_t(m.insts[v].imm), Ty::F32);
        if (m.insts[v].op == Op::Bitcast && m.insts[v].args[0] && m.insts[m.insts[v].args[0]].ty == Ty::F32)
            return resolve(m.insts[v].args[0]);
        return un(b, Op::Bitcast, Ty::F32, v, pc);
    }
    ValueId to_u32(BlockId b, ValueId v, uint32_t pc) {
        v = resolve(v);
        if (m.insts[v].ty == Ty::U32)
            return v;
        if (m.insts[v].op == Op::Const32)
            return m.c32(uint32_t(m.insts[v].imm), Ty::U32);
        if (m.insts[v].op == Op::Bitcast && m.insts[v].args[0] && m.insts[m.insts[v].args[0]].ty == Ty::U32)
            return resolve(m.insts[v].args[0]);
        return un(b, Op::Bitcast, Ty::U32, v, pc);
    }
    void note_scc_write() {
        if (tracking_writes)
            wrote_scc = true;
    }
    void write_scc(BlockId b, ValueId bv);
    void write_u32(BlockId b, int r, ValueId v);
    void write_mask(BlockId b, uint16_t r, ValueId mv);
    ValueId try_remove_trivial_phi(ValueId phi_id, Ty ty);
    ValueId read_exec(BlockId b);
    ValueId read_scc(BlockId b);
    ValueId read_u32(BlockId b, int r);
    ValueId read_mask_reg(BlockId b, uint16_t r);
    ValueId fill_phi(BlockId b, uint8_t kind, uint16_t reg, ValueId phi_id, Ty ty);
    void seal_block(BlockId b);
    bool is_live_mask_pair(BlockId b, uint16_t r) const;
    bool is_live_mask_pair_rec(BlockId b, uint16_t base, int depth) const;
    void compute_scc_liveness();
    // --- Operand readers ---
    ValueId src32(BlockId b, const Inst& i, uint16_t r);
    ValueId src64(BlockId b, const Inst& i, uint16_t r, bool as_f64 = false);
    // B2: 16-bit operand reader (raw register word; inline float constants 240..248 arrive in binary16).
    ValueId src16(BlockId b, const Inst& i, uint16_t r, bool fl_inline);
    // B1 + B2: Apply DPP16 / DPP8 lane movement on src0 (recording B1 write_ok in cur_dpp_write_ok).
    ValueId apply_dpp_src0(BlockId b, const Inst& i, ValueId v);
    // B2: 16-bit VALU operand reader (applies binary16 inline constants and DPP16/DPP8; leaves SDWA WORD_0/WORD_1
    // and neg/abs normalized in pack_f16_meta for the 16-bit op).
    ValueId vin16(BlockId b, const Inst& i, int k, bool fl_inline);
    // B2: Normalized imm for scalar 16-bit ops (F16*, F16Cmp, PackF16, CvtF32F16, IAddU16, ILShr16, ICmp16).
    uint64_t norm_f16_imm(const Inst& i, bool allow_clamp, bool keep_hi, bool allow_neg_abs = true) const;
    ValueId src_mask(BlockId b, const Inst& i, uint16_t r);
    ValueId exec_lane_bit(BlockId b, uint32_t pc);
    // VALU source reader with SDWA, DPP16, DPP8, and VOP3 abs/neg modifiers!
    ValueId vin(BlockId b, const Inst& i, int k, bool fl);
    // F32 arithmetic VALU source reader: emits native Op::FAbs/Op::FNeg (Ty::F32) instead of
    // bitwise IAnd/IXor so Blackwell NVuc folds them into free |Rx|/-Rx source modifiers.
    ValueId vin_f32(BlockId b, const Inst& i, int k);
    // VALU destination writer with exact FOutMod/FClamp01 (B3), SDWA dst_sel/dst_unused, DPP16 write_ok (B1), and exec
    // LaneSelect!
    void vout(BlockId b, const Inst& i, uint16_t dst_reg, ValueId v, bool fl, bool raw16_dst = false);
    void vout(BlockId b, const Inst& i, ValueId v, bool fl, bool raw16_dst = false);
    void set_scc_nz(BlockId b, ValueId v, uint32_t pc);
    void set_scc_nz64(BlockId b, ValueId v64, uint32_t pc);
    void set_scc_mask_any(BlockId b, ValueId mv, uint32_t pc);
    // --- Launch register initialization (all 6 stages + compute_shell) ---
    void init_launch();
    // --- Lift one instruction ---
    bool lift_inst(BlockId b, const Inst& i);
    bool run();

    // The families of lift_inst (ir_lift_scalar.cpp, ir_lift_vector.cpp, ir_lift_memory.cpp; control here).
    int lift_control(BlockId b, const Inst& i);
    int lift_masks(BlockId b, const Inst& i);
    int lift_salu(BlockId b, const Inst& i);
    int lift_valu_int(BlockId b, const Inst& i);
    int lift_valu_float(BlockId b, const Inst& i);
    int lift_half_cvt(BlockId b, const Inst& i);
    int lift_movrel(BlockId b, const Inst& i);
    int lift_smem(BlockId b, const Inst& i);
    int lift_buffer(BlockId b, const Inst& i);
    int lift_atomic(BlockId b, const Inst& i);
    int lift_lds(BlockId b, const Inst& i);
    int lift_image(BlockId b, const Inst& i);
    int lift_interp_export(BlockId b, const Inst& i);
    int lift_vcmp(BlockId b, const Inst& i);
};

} // namespace xlat::ir::lift
