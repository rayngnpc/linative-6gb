// An instruction as text, in the syntax LLVM's AMDGPU printer uses (gfx1013), so that the decoder's every field can be
// compared with LLVM's over the corpus. Used by that test and by refusal messages; never on a translation's hot path.
#include "print.h"

#include <bit>
#include <cstdio>
#include <cstring>

namespace xlat {

using namespace isa;

namespace {

struct Out {
    std::string s;
    bool first_operand = true;
    void raw(const char* t) { s += t; }
    void raw(const std::string& t) { s += t; }
    void fmt(const char* f, auto... a) {
        char b[96];
        snprintf(b, sizeof b, f, a...);
        s += b;
    }
    void sep() { // before an operand
        s += first_operand ? " " : ", ";
        first_operand = false;
    }
    void mod(const char* t) { // a trailing modifier
        s += ' ';
        s += t;
    }
};

int width_of_type(Type t, uint16_t bits, int wave) {
    if (t == Type::t_m64)
        return wave == 64 ? 2 : 1;
    return bits <= 32 ? 1 : bits / 32;
}

bool is16(Type t) {
    return t == Type::t_f16 || t == Type::t_i16 || t == Type::t_u16 || t == Type::t_b16;
}

// A register or a range in the operand space; for scalar ranges the index is aligned down as LLVM decodes them.
void reg(Out& o, uint16_t r, int dwords) {
    if (r >= kVgpr0) {
        int v = r - kVgpr0;
        if (dwords == 1)
            o.fmt("v%d", v);
        else
            o.fmt("v[%d:%d]", v, v + dwords - 1);
        return;
    }
    if (dwords > 1) {
        int align = dwords >= 4 ? 4 : 2;
        if (r <= 105) {
            int a = r / align * align;
            o.fmt("s[%d:%d]", a, a + dwords - 1);
            return;
        }
        if (r >= 108 && r <= 123) {
            int a = (r - 108) / align * align;
            o.fmt("ttmp[%d:%d]", a, a + dwords - 1);
            return;
        }
        if (r == 106 || r == 107) {
            o.raw("vcc");
            return;
        }
        if (r == 126 || r == 127) {
            o.raw("exec");
            return;
        }
    }
    if (r <= 105)
        o.fmt("s%d", r);
    else if (r == 106)
        o.raw("vcc_lo");
    else if (r == 107)
        o.raw("vcc_hi");
    else if (r <= 123)
        o.fmt("ttmp%d", r - 108);
    else if (r == 124)
        o.raw("m0");
    else if (r == 125)
        o.raw("null");
    else if (r == 126)
        o.raw("exec_lo");
    else if (r == 127)
        o.raw("exec_hi");
    else
        o.fmt("<reg %d>", r);
}

// LLVM prints an immediate by value: an inline-constant value in its inline form whatever the encoding.
void imm32(Out& o, uint32_t v, Type t) {
    int32_t s = int32_t(v);
    if (s >= -16 && s <= 64) {
        o.fmt("%d", s);
        return;
    }
    (void)t;
    switch (v) {
    case 0x3f000000:
        o.raw("0.5");
        return;
    case 0xbf000000:
        o.raw("-0.5");
        return;
    case 0x3f800000:
        o.raw("1.0");
        return;
    case 0xbf800000:
        o.raw("-1.0");
        return;
    case 0x40000000:
        o.raw("2.0");
        return;
    case 0xc0000000:
        o.raw("-2.0");
        return;
    case 0x40800000:
        o.raw("4.0");
        return;
    case 0xc0800000:
        o.raw("-4.0");
        return;
    case 0x3e22f983:
        o.raw("0.15915494");
        return;
    }
    o.fmt("0x%x", v);
}

void imm16(Out& o, uint32_t v) {
    int16_t s = int16_t(v & 0xffff);
    if (s >= -16 && s <= 64) {
        o.fmt("%d", s);
        return;
    }
    switch (v & 0xffff) {
    case 0x3800:
        o.raw("0.5");
        return;
    case 0xb800:
        o.raw("-0.5");
        return;
    case 0x3c00:
        o.raw("1.0");
        return;
    case 0xbc00:
        o.raw("-1.0");
        return;
    case 0x4000:
        o.raw("2.0");
        return;
    case 0xc000:
        o.raw("-2.0");
        return;
    case 0x4400:
        o.raw("4.0");
        return;
    case 0xc400:
        o.raw("-4.0");
        return;
    case 0x3118:
        o.raw("0.15915494");
        return;
    }
    o.fmt("0x%x", v & 0xffff);
}

void imm64(Out& o, uint64_t v, bool fp) {
    int64_t s = int64_t(v);
    if (s >= -16 && s <= 64) {
        o.fmt("%lld", (long long)s);
        return;
    }
    if (fp) {
        switch (v) {
        case 0x3fe0000000000000:
            o.raw("0.5");
            return;
        case 0xbfe0000000000000:
            o.raw("-0.5");
            return;
        case 0x3ff0000000000000:
            o.raw("1.0");
            return;
        case 0xbff0000000000000:
            o.raw("-1.0");
            return;
        case 0x4000000000000000:
            o.raw("2.0");
            return;
        case 0xc000000000000000:
            o.raw("-2.0");
            return;
        case 0x4010000000000000:
            o.raw("4.0");
            return;
        case 0xc010000000000000:
            o.raw("-4.0");
            return;
        case 0x3fc45f306dc9c882:
            o.raw("0.15915494309189532");
            return;
        }
    }
    o.fmt("0x%llx", (unsigned long long)v);
}

// The value an inline constant field stands for, as the operand's width reads it.
uint32_t inline_bits32(uint16_t r) {
    static const uint32_t f[] = {0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000,
                                 0xc0000000, 0x40800000, 0xc0800000, 0x3e22f983};
    if (r >= 128 && r <= 192)
        return r - 128;
    if (r >= 193 && r <= 208)
        return uint32_t(192 - int(r));
    return f[r - 240];
}

bool is_inline(uint16_t r) {
    return (r >= 128 && r <= 208) || (r >= 240 && r <= 248);
}

void special(Out& o, uint16_t r) {
    switch (r) {
    case 235:
        o.raw("src_shared_base");
        return;
    case 236:
        o.raw("src_shared_limit");
        return;
    case 237:
        o.raw("src_private_base");
        return;
    case 238:
        o.raw("src_private_limit");
        return;
    case 239:
        o.raw("src_pops_exiting_wave_id");
        return;
    case 251:
        o.raw("src_vccz");
        return;
    case 252:
        o.raw("src_execz");
        return;
    case 253:
        o.raw("src_scc");
        return;
    case 254:
        o.raw("src_lds_direct");
        return;
    }
    o.fmt("<src %d>", r);
}

// One source operand: register, inline constant or literal, as an operand of the given type and width.
void source(Out& o, const Inst& in, uint16_t r, Type t, int dwords) {
    bool fp = t == Type::t_f16 || t == Type::t_f32 || t == Type::t_f64;
    if (r == kLiteral) {
        if (dwords == 2)
            imm64(o, fp ? uint64_t(in.lit) << 32 : uint64_t(int64_t(int32_t(in.lit))), fp);
        else if (is16(t))
            imm16(o, in.lit);
        else
            imm32(o, in.lit, t);
        return;
    }
    if (is_inline(r)) {
        if (r >= 240 && dwords == 2) {
            static const uint64_t f[] = {0x3fe0000000000000, 0xbfe0000000000000, 0x3ff0000000000000,
                                         0xbff0000000000000, 0x4000000000000000, 0xc000000000000000,
                                         0x4010000000000000, 0xc010000000000000, 0x3fc45f306dc9c882};
            imm64(o, f[r - 240], true);
        } else if (r >= 240 && is16(t)) {
            static const uint16_t h[] = {0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118};
            imm16(o, h[r - 240]);
        } else {
            imm32(o, inline_bits32(r), t);
        }
        return;
    }
    if (r >= 235 && r < 256 && r != kLiteral) {
        special(o, r);
        return;
    }
    reg(o, r, dwords);
}

// LLVM writes neg(...) instead of '-' around an immediate without abs: -1 is not neg(1).
void fp_mods(Out& o, bool neg, bool abs, bool immediate, auto body) {
    const bool mnemo = neg && !abs && immediate;
    if (neg)
        o.raw(mnemo ? "neg(" : "-");
    if (abs)
        o.raw("|");
    body();
    if (abs)
        o.raw("|");
    if (mnemo)
        o.raw(")");
}

bool is_immediate(uint16_t r) {
    return r == kLiteral || (r >= 128 && r <= 208) || (r >= 240 && r <= 248);
}

const char* kSel[] = {"BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "<sel 7>"};
const char* kUnused[] = {"UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "<unused 3>"};

void dpp_ctrl(Out& o, uint32_t c) {
    if (c <= 0xff)
        o.fmt(" quad_perm:[%u,%u,%u,%u]", c & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3);
    else if (c >= 0x101 && c <= 0x10f)
        o.fmt(" row_shl:%u", c & 0xf);
    else if (c >= 0x111 && c <= 0x11f)
        o.fmt(" row_shr:%u", c & 0xf);
    else if (c >= 0x121 && c <= 0x12f)
        o.fmt(" row_ror:%u", c & 0xf);
    else if (c == 0x140)
        o.raw(" row_mirror");
    else if (c == 0x141)
        o.raw(" row_half_mirror");
    else if (c >= 0x150 && c <= 0x15f)
        o.fmt(" row_share:%u", c & 0xf);
    else if (c >= 0x160 && c <= 0x16f)
        o.fmt(" row_xmask:%u", c & 0xf);
    else
        o.fmt(" <dpp_ctrl 0x%x>", c);
}

const OpSpec* find(const EncInfo& e, Role r) {
    for (int k = 0; k < e.nops; k++)
        if (e.ops[k].role == r)
            return &e.ops[k];
    return nullptr;
}

bool has_vop3_and_short(uint16_t op) { // the instruction has both a 32-bit (VOP1/2/C, VINTRP) and a VOP3 form
    bool shortf = false, longf = false;
    for (int k = 1; k < kEncCount; k++) {
        if (kEncs[k].inst != op)
            continue;
        Fmt f = kEncs[k].fmt;
        shortf |= f == Fmt::VOP1 || f == Fmt::VOP2 || f == Fmt::VOPC || f == Fmt::VINTRP;
        longf |= f == Fmt::VOP3;
    }
    return shortf && longf;
}

// --------------------------------------------------------------------------------------------- vector ALU
void print_valu(Out& o, const Inst& in, int wave) {
    const EncInfo& e = in.info();
    const bool vop3 = in.fmt == Fmt::VOP3, vop3p = in.fmt == Fmt::VOP3P;
    const bool sdwa = in.var == Var::sdwa, dpp = in.var == Var::dpp16 || in.var == Var::dpp8;
    o.raw(in.name());
    if (sdwa)
        o.raw("_sdwa");
    else if (dpp)
        o.raw("_dpp");
    else if (has_vop3_and_short(in.op) && in.op != I_v_nop && in.op != I_v_readfirstlane_b32)
        o.raw(vop3 ? "_e64" : "_e32");

    const bool interp3 = vop3 && find(e, Role::src0) && find(e, Role::src0)->kind == Kind::attr;
    int si = 0; // which source (0..2) the next src operand is, for modifiers
    for (int k = 0; k < e.nops; k++) {
        const OpSpec& s = e.ops[k];
        const int dw = width_of_type(s.type, s.bits, wave);
        switch (s.role) {
        case Role::vdst:
            if (s.kind == Kind::exec)
                break; // v_cmpx: the destination is exec, not printed
            o.sep();
            reg(o, in.dst, dw);
            break;
        case Role::sdst:
            o.sep();
            reg(o, in.sdst, dw);
            break;
        case Role::imp_vcc:
            if (vop3)
                break;
            o.sep();
            if (sdwa && in.fmt == Fmt::VOPC)
                reg(o, in.sdst, wave == 64 ? 2 : 1);
            else
                reg(o, kVcc, wave == 64 ? 2 : 1);
            break;
        case Role::literal: // v_madmk / v_madak: the constant word
            o.sep();
            if (is16(s.type))
                imm16(o, in.lit);
            else
                imm32(o, in.lit, s.type);
            break;
        case Role::src0:
        case Role::src1:
        case Role::src2:
        case Role::vsrc1:
        case Role::vsrc: {
            int idx = s.role == Role::src0 ? 0 : s.role == Role::src2 ? 2 : 1;
            if (in.fmt == Fmt::VINTRP)
                idx = 0;
            uint16_t r = in.src[idx];
            o.sep();
            if (s.kind == Kind::attr && interp3) {
                o.fmt("attr%u.%c", r & 0x3f, "xyzw"[(r >> 6) & 3]);
                break;
            }
            if (in.fmt == Fmt::VINTRP && s.kind == Kind::param) {
                static const char* p[] = {"p10", "p20", "p0", "<param 3>"};
                o.raw(p[in.w[0] & 3]);
                break;
            }
            bool neg = false, abs = false, sext = false;
            if (vop3)
                neg = in.neg() >> idx & 1, abs = in.abs() >> idx & 1;
            else if (sdwa && idx < 2) {
                neg = in.sdwa_neg(idx), abs = in.sdwa_abs(idx);
                bool fp = s.type == Type::t_f16 || s.type == Type::t_f32;
                if (!fp)
                    sext = in.sdwa_sext(idx), neg = abs = false;
            } else if (in.var == Var::dpp16 && idx < 2)
                neg = in.dpp_neg(idx), abs = in.dpp_abs(idx);
            if (vop3p) {
                const bool mix = in.op == I_v_fma_mix_f32 || in.op == I_v_fma_mixlo_f16 || in.op == I_v_fma_mixhi_f16;
                if (mix) // the mixed-precision forms take neg and abs (neg_hi) as float modifiers
                    fp_mods(o, in.neg() >> idx & 1, in.neg_hi() >> idx & 1, is_immediate(r),
                            [&] { source(o, in, r, s.type, dw); });
                else
                    source(o, in, r, s.type, dw);
                break;
            }
            if (sext)
                o.raw("sext(");
            fp_mods(o, neg, abs, is_immediate(r), [&] { source(o, in, r, s.type, dw); });
            if (sext)
                o.raw(")");
            si++;
            break;
        }
        default:
            break;
        }
    }
    if (in.fmt == Fmt::VINTRP) {
        o.sep();
        o.fmt("attr%u.%c", in.interp_attr(), "xyzw"[in.interp_chan()]);
    }
    (void)si;
    if (vop3) {
        if (interp3 && (in.src[0] >> 8) & 1)
            o.mod("high");
        if (in.clamp())
            o.mod("clamp");
        static const char* om[] = {"", "mul:2", "mul:4", "div:2"};
        if (in.omod())
            o.mod(om[in.omod()]);
        // op_sel for the 16-bit operations that have it
        bool has_opsel = false;
        int nsrc = 0;
        for (int k = 0; k < e.nops; k++) {
            const OpSpec& s = e.ops[k];
            if (s.role == Role::src0 || s.role == Role::src1 || s.role == Role::src2)
                nsrc++;
            if ((s.role == Role::src0 || s.role == Role::src1 || s.role == Role::src2 || s.role == Role::vdst) &&
                is16(s.type))
                has_opsel = true;
        }
        if ((in.op == I_v_permlane16_b32 || in.op == I_v_permlanex16_b32) && (in.opsel() & 3))
            o.fmt(" op_sel:[%u,%u]", in.opsel() & 1, in.opsel() >> 1 & 1); // fetch-inactive, bound_ctrl
        if (has_opsel && in.opsel() && !interp3) {
            uint32_t m = in.opsel();
            o.s += " op_sel:[";
            for (int k = 0; k < nsrc; k++)
                o.fmt("%u,", m >> k & 1);
            o.fmt("%u]", m >> 3 & 1);
        }
    }
    if (vop3p) {
        int nsrc = 0;
        for (int k = 0; k < e.nops; k++)
            if (e.ops[k].role == Role::src0 || e.ops[k].role == Role::src1 || e.ops[k].role == Role::src2)
                nsrc++;
        bool mix = in.op == I_v_fma_mix_f32 || in.op == I_v_fma_mixlo_f16 || in.op == I_v_fma_mixhi_f16;
        auto list = [&](const char* name, uint32_t m, uint32_t dflt) {
            uint32_t full = (1u << nsrc) - 1;
            if ((m & full) == (dflt & full))
                return;
            o.fmt(" %s:[", name);
            for (int k = 0; k < nsrc; k++)
                o.fmt(k ? ",%u" : "%u", m >> k & 1);
            o.raw("]");
        };
        list("op_sel", in.opsel(), 0);
        list("op_sel_hi", in.opsel_hi(), mix ? 0 : 7);
        if (!mix) {
            list("neg_lo", in.neg(), 0);
            list("neg_hi", in.neg_hi(), 0);
        }
        if (in.clamp())
            o.mod("clamp");
    }
    const bool sdwa_sdst = in.fmt == Fmt::VOPC || (e.flags & F_sdst);
    if (sdwa && sdwa_sdst) {
        o.fmt(" src0_sel:%s", kSel[in.sdwa_sel(0)]);
        o.fmt(" src1_sel:%s", kSel[in.sdwa_sel(1)]);
    } else if (sdwa) {
        if (in.sdwa_clamp())
            o.mod("clamp");
        static const char* om[] = {"", "mul:2", "mul:4", "div:2"};
        if (in.sdwa_omod())
            o.mod(om[in.sdwa_omod()]);
        if (in.fmt != Fmt::VOPC) {
            o.fmt(" dst_sel:%s", kSel[in.sdwa_dst_sel()]);
            o.fmt(" dst_unused:%s", kUnused[in.sdwa_dst_unused()]);
        }
        o.fmt(" src0_sel:%s", kSel[in.sdwa_sel(0)]);
        if (in.fmt != Fmt::VOP1)
            o.fmt(" src1_sel:%s", kSel[in.sdwa_sel(1)]);
    }
    if (in.var == Var::dpp16) {
        dpp_ctrl(o, in.dpp_ctrl());
        o.fmt(" row_mask:0x%x bank_mask:0x%x", in.dpp_row_mask(), in.dpp_bank_mask());
        if (in.dpp_bound_ctrl())
            o.raw(" bound_ctrl:1");
        if (in.dpp_fi())
            o.raw(" fi:1");
    }
    if (in.var == Var::dpp8) {
        o.raw(" dpp8:[");
        for (int k = 0; k < 8; k++)
            o.fmt(k ? ",%u" : "%u", in.dpp8_sel(k));
        o.raw("]");
        if (in.dpp8_fi)
            o.raw(" fi:1");
    }
}

// --------------------------------------------------------------------------------------------- scalar
const char* hwreg_name(uint32_t id) {
    switch (id) {
    case 1:
        return "HW_REG_MODE";
    case 2:
        return "HW_REG_STATUS";
    case 3:
        return "HW_REG_TRAPSTS";
    case 4:
        return "HW_REG_HW_ID";
    case 5:
        return "HW_REG_GPR_ALLOC";
    case 6:
        return "HW_REG_LDS_ALLOC";
    case 7:
        return "HW_REG_IB_STS";
    case 15:
        return "HW_REG_SH_MEM_BASES";
    case 16:
        return "HW_REG_TBA_LO";
    case 17:
        return "HW_REG_TBA_HI";
    case 18:
        return "HW_REG_TMA_LO";
    case 19:
        return "HW_REG_TMA_HI";
    case 20:
        return "HW_REG_FLAT_SCR_LO";
    case 21:
        return "HW_REG_FLAT_SCR_HI";
    case 22:
        return "HW_REG_XNACK_MASK";
    case 23:
        return "HW_REG_HW_ID1";
    case 24:
        return "HW_REG_HW_ID2";
    case 25:
        return "HW_REG_POPS_PACKER";
    }
    return nullptr;
}

void hwreg(Out& o, uint32_t v) {
    uint32_t id = v & 0x3f, off = (v >> 6) & 0x1f, size = ((v >> 11) & 0x1f) + 1;
    const char* n = hwreg_name(id);
    if (n)
        o.fmt("hwreg(%s", n);
    else
        o.fmt("hwreg(%u", id);
    if (off != 0 || size != 32)
        o.fmt(", %u, %u", off, size);
    o.raw(")");
}

void print_scalar(Out& o, const Inst& in, int wave) {
    const EncInfo& e = in.info();
    o.raw(in.name());
    if (in.fmt == Fmt::SOPP) {
        uint32_t v = in.simm16();
        switch (in.op) {
        case I_s_waitcnt: {
            uint32_t vm = (v & 0xf) | ((v >> 14) & 3) << 4, exp = (v >> 4) & 7, lgkm = (v >> 8) & 0x3f;
            bool dv = vm == 63, de = exp == 7, dl = lgkm == 63, all = dv && de && dl;
            const char* sp = " ";
            if (!dv || all)
                o.fmt("%svmcnt(%u)", sp, vm), sp = " ";
            if (!de || all)
                o.fmt("%sexpcnt(%u)", sp, exp);
            if (!dl || all)
                o.fmt("%slgkmcnt(%u)", sp, lgkm);
            return;
        }
        case I_s_sendmsg:
        case I_s_sendmsghalt: {
            uint32_t id = v & 0xff, op = (v >> 4) & 7, stream = (v >> 8) & 3;
            id = v & 0xf;
            static const char* names[16] = {nullptr,
                                            "MSG_INTERRUPT",
                                            "MSG_GS",
                                            "MSG_GS_DONE",
                                            "MSG_SAVEWAVE",
                                            "MSG_STALL_WAVE_GEN",
                                            "MSG_HALT_WAVES",
                                            "MSG_ORDERED_PS_DONE",
                                            "MSG_EARLY_PRIM_DEALLOC",
                                            "MSG_GS_ALLOC_REQ",
                                            "MSG_GET_DOORBELL",
                                            "MSG_GET_DDID",
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            "MSG_SYSMSG"};
            o.raw(" sendmsg(");
            if (names[id])
                o.raw(names[id]);
            else
                o.fmt("%u", id);
            if (id == 2 || id == 3) {
                static const char* gs[] = {"GS_OP_NOP", "GS_OP_CUT", "GS_OP_EMIT", "GS_OP_EMIT_CUT"};
                o.fmt(", %s", gs[op & 3]);
                if ((op & 3) != 0)
                    o.fmt(", %u", stream);
            }
            o.raw(")");
            return;
        }
        case I_s_inst_prefetch:
            o.fmt(" 0x%x", v);
            return;
        default:
            break;
        }
        const OpSpec* s = find(e, Role::simm16);
        if (!s)
            return;
        if (s->kind == Kind::label)
            o.fmt(" %u", v);
        else if (in.op == I_s_nop)
            o.fmt(" %u", v);
        else
            o.fmt(" 0x%x", v);
        return;
    }
    if (in.fmt == Fmt::SOPK) {
        const OpSpec* d = find(e, Role::sdst);
        const OpSpec* s = find(e, Role::simm16);
        if (s && s->kind == Kind::hwreg) {
            if (in.op == I_s_getreg_b32) {
                o.sep();
                reg(o, in.dst, 1);
                o.sep();
                hwreg(o, in.simm16());
            } else {
                o.sep();
                hwreg(o, in.simm16());
                o.sep();
                if (in.op == I_s_setreg_imm32_b32)
                    imm32(o, in.lit, Type::t_b32);
                else
                    reg(o, in.dst, 1);
            }
            return;
        }
        if (d) {
            o.sep();
            reg(o, in.dst, width_of_type(d->type, d->bits, wave));
        }
        if (s) {
            o.sep();
            if (s->kind == Kind::label)
                o.fmt("%u", in.simm16());
            else
                o.fmt("0x%x", in.simm16());
        }
        return;
    }
    // SOP1, SOP2, SOPC
    for (int k = 0; k < e.nops; k++) {
        const OpSpec& s = e.ops[k];
        const int dw = width_of_type(s.type, s.bits, wave);
        switch (s.role) {
        case Role::sdst:
            o.sep();
            reg(o, in.dst, dw);
            break;
        case Role::ssrc0:
        case Role::ssrc1:
            o.sep();
            source(o, in, in.src[s.role == Role::ssrc0 ? 0 : 1], s.type, dw);
            break;
        default:
            break;
        }
    }
}

void print_smem(Out& o, const Inst& in, int wave) {
    const EncInfo& e = in.info();
    o.raw(in.name());
    const OpSpec* d = find(e, Role::sdata);
    const OpSpec* b = find(e, Role::sbase);
    if (d) {
        o.sep();
        reg(o, in.dst, width_of_type(d->type, d->bits, wave));
    }
    if (b) {
        o.sep();
        reg(o, in.src[0], b->bits / 32);
    }
    if (find(e, Role::soffset)) {
        o.sep();
        uint32_t off = in.smem_offset();
        if (in.src[1] != kNull) {
            reg(o, in.src[1], 1);
            if (off)
                o.fmt(" offset:0x%x", off);
        } else if (off) {
            o.fmt("0x%x", off);
        } else {
            o.raw("null");
        }
    }
    if (in.smem_glc())
        o.mod("glc");
    if (in.smem_dlc())
        o.mod("dlc");
}

// --------------------------------------------------------------------------------------------- memory
int name_dwords(const char* n) { // data width from the name: dwordx4, format_xyz, ...
    if (strstr(n, "x16"))
        return 16;
    if (strstr(n, "x8"))
        return 8;
    if (strstr(n, "x4") || strstr(n, "xyzw") || strstr(n, "b128"))
        return 4;
    if (strstr(n, "x3") || strstr(n, "xyz") || strstr(n, "b96"))
        return 3;
    if (strstr(n, "x2") || strstr(n, "xy") || strstr(n, "b64") || strstr(n, "_x2") || strstr(n, "64"))
        return 2;
    return 1;
}

void print_ds(Out& o, const Inst& in) {
    const EncInfo& e = in.info();
    const char* n = in.name();
    o.raw(n);
    int dw = 1;
    const OpSpec* vd = find(e, Role::vdst);
    const OpSpec* d0 = find(e, Role::data0);
    for (int k = 0; k < e.nops; k++) {
        const OpSpec& s = e.ops[k];
        switch (s.role) {
        case Role::vdst:
            dw = s.bits / 32 ? s.bits / 32 : 1;
            o.sep();
            reg(o, in.dst, dw);
            break;
        case Role::addr:
            o.sep();
            reg(o, in.src[0], 1);
            break;
        case Role::data0:
            o.sep();
            reg(o, in.src[1], s.bits > 32 ? s.bits / 32 : 1);
            break;
        case Role::data1:
            o.sep();
            reg(o, in.src[2], s.bits > 32 ? s.bits / 32 : 1);
            break;
        default:
            break;
        }
    }
    (void)vd;
    (void)d0;
    bool two = strstr(n, "2_") || strstr(n, "2st64");
    if (two) {
        if (in.ds_offset0())
            o.fmt(" offset0:%u", in.ds_offset0());
        if (in.ds_offset1())
            o.fmt(" offset1:%u", in.ds_offset1());
    } else if (in.op == I_ds_swizzle_b32) {
        uint32_t v = in.ds_offset16();
        if (v) {
            o.raw(" offset:swizzle(");
            if (v & 0x8000) {
                o.fmt("QUAD_PERM,%u,%u,%u,%u", v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3);
            } else {
                uint32_t a = v & 0x1f, orm = (v >> 5) & 0x1f, x = (v >> 10) & 0x1f;
                if (a == 0x1f && orm == 0 && std::popcount(x) == 1)
                    o.fmt("SWAP,%u", x);
                else if (a == 0x1f && orm == 0 && x > 0 && std::has_single_bit(x + 1))
                    o.fmt("REVERSE,%u", x + 1);
                else {
                    uint32_t g = 0x1f - a + 1;
                    if (g > 1 && std::has_single_bit(g) && orm < g && x == 0)
                        o.fmt("BROADCAST,%u,%u", g, orm);
                    else {
                        o.raw("BITMASK_PERM,\"");
                        for (int i = 0; i < 5; i++) {
                            uint32_t m = 1u << (4 - i);
                            if (a & m)
                                o.raw((x & m) ? "i" : "p");
                            else
                                o.raw((orm & m) ? "1" : "0");
                        }
                        o.raw("\"");
                    }
                }
            }
            o.raw(")");
        }
    } else if (in.ds_offset16()) {
        o.fmt(" offset:%u", in.ds_offset16());
    }
    if (in.ds_gds())
        o.mod("gds");
}

const char* buf_fmt_name(uint32_t f) {
    static const char* n[] = {"BUF_FMT_INVALID",
                              "BUF_FMT_8_UNORM",
                              "BUF_FMT_8_SNORM",
                              "BUF_FMT_8_USCALED",
                              "BUF_FMT_8_SSCALED",
                              "BUF_FMT_8_UINT",
                              "BUF_FMT_8_SINT",
                              "BUF_FMT_16_UNORM",
                              "BUF_FMT_16_SNORM",
                              "BUF_FMT_16_USCALED",
                              "BUF_FMT_16_SSCALED",
                              "BUF_FMT_16_UINT",
                              "BUF_FMT_16_SINT",
                              "BUF_FMT_16_FLOAT",
                              "BUF_FMT_8_8_UNORM",
                              "BUF_FMT_8_8_SNORM",
                              "BUF_FMT_8_8_USCALED",
                              "BUF_FMT_8_8_SSCALED",
                              "BUF_FMT_8_8_UINT",
                              "BUF_FMT_8_8_SINT",
                              "BUF_FMT_32_UINT",
                              "BUF_FMT_32_SINT",
                              "BUF_FMT_32_FLOAT",
                              "BUF_FMT_16_16_UNORM",
                              "BUF_FMT_16_16_SNORM",
                              "BUF_FMT_16_16_USCALED",
                              "BUF_FMT_16_16_SSCALED",
                              "BUF_FMT_16_16_UINT",
                              "BUF_FMT_16_16_SINT",
                              "BUF_FMT_16_16_FLOAT",
                              "BUF_FMT_10_11_11_UNORM",
                              "BUF_FMT_10_11_11_SNORM",
                              "BUF_FMT_10_11_11_USCALED",
                              "BUF_FMT_10_11_11_SSCALED",
                              "BUF_FMT_10_11_11_UINT",
                              "BUF_FMT_10_11_11_SINT",
                              "BUF_FMT_10_11_11_FLOAT",
                              "BUF_FMT_11_11_10_UNORM",
                              "BUF_FMT_11_11_10_SNORM",
                              "BUF_FMT_11_11_10_USCALED",
                              "BUF_FMT_11_11_10_SSCALED",
                              "BUF_FMT_11_11_10_UINT",
                              "BUF_FMT_11_11_10_SINT",
                              "BUF_FMT_11_11_10_FLOAT",
                              "BUF_FMT_10_10_10_2_UNORM",
                              "BUF_FMT_10_10_10_2_SNORM",
                              "BUF_FMT_10_10_10_2_USCALED",
                              "BUF_FMT_10_10_10_2_SSCALED",
                              "BUF_FMT_10_10_10_2_UINT",
                              "BUF_FMT_10_10_10_2_SINT",
                              "BUF_FMT_2_10_10_10_UNORM",
                              "BUF_FMT_2_10_10_10_SNORM",
                              "BUF_FMT_2_10_10_10_USCALED",
                              "BUF_FMT_2_10_10_10_SSCALED",
                              "BUF_FMT_2_10_10_10_UINT",
                              "BUF_FMT_2_10_10_10_SINT",
                              "BUF_FMT_8_8_8_8_UNORM",
                              "BUF_FMT_8_8_8_8_SNORM",
                              "BUF_FMT_8_8_8_8_USCALED",
                              "BUF_FMT_8_8_8_8_SSCALED",
                              "BUF_FMT_8_8_8_8_UINT",
                              "BUF_FMT_8_8_8_8_SINT",
                              "BUF_FMT_32_32_UINT",
                              "BUF_FMT_32_32_SINT",
                              "BUF_FMT_32_32_FLOAT",
                              "BUF_FMT_16_16_16_16_UNORM",
                              "BUF_FMT_16_16_16_16_SNORM",
                              "BUF_FMT_16_16_16_16_USCALED",
                              "BUF_FMT_16_16_16_16_SSCALED",
                              "BUF_FMT_16_16_16_16_UINT",
                              "BUF_FMT_16_16_16_16_SINT",
                              "BUF_FMT_16_16_16_16_FLOAT",
                              "BUF_FMT_32_32_32_UINT",
                              "BUF_FMT_32_32_32_SINT",
                              "BUF_FMT_32_32_32_FLOAT",
                              "BUF_FMT_32_32_32_32_UINT",
                              "BUF_FMT_32_32_32_32_SINT",
                              "BUF_FMT_32_32_32_32_FLOAT"};
    return f < sizeof n / sizeof *n ? n[f] : nullptr;
}

void print_buf(Out& o, const Inst& in) {
    const char* n = in.name();
    o.raw(n);
    const bool d16 = strstr(n, "d16") != nullptr;
    int dw = name_dwords(n);
    if (strstr(n, "cmpswap"))
        dw *= 2;
    if (d16 && strstr(n, "format"))
        dw = (dw + 1) / 2;
    if (strstr(n, "byte") || strstr(n, "short"))
        dw = 1;
    dw += in.buf_tfe();
    if (!in.buf_lds()) {
        o.sep();
        reg(o, in.dst, dw);
    }
    o.sep();
    if (in.buf_offen() && in.buf_idxen())
        reg(o, in.src[0], 2);
    else if (in.buf_offen() || in.buf_idxen())
        reg(o, in.src[0], 1);
    else
        o.raw("off");
    o.sep();
    reg(o, in.src[1], 4);
    o.sep();
    source(o, in, in.src[2], Type::t_b32, 1);
    if (in.fmt == Fmt::MTBUF) {
        uint32_t f = in.tbuf_format();
        if (f != 1) {
            const char* fn = buf_fmt_name(f);
            if (fn)
                o.fmt(" format:[%s]", fn);
            else
                o.fmt(" format:%u", f);
        }
    }
    if (in.buf_idxen())
        o.mod("idxen");
    if (in.buf_offen())
        o.mod("offen");
    if (in.buf_offset())
        o.fmt(" offset:%u", in.buf_offset());
    if (in.buf_glc())
        o.mod("glc");
    if (in.buf_slc())
        o.mod("slc");
    if (in.buf_dlc())
        o.mod("dlc");
    if (in.buf_lds())
        o.mod("lds");
    if (in.buf_tfe())
        o.mod("tfe");
}

} // namespace

// The number of address dwords of an image instruction, as LLVM computes it (getAddrSizeMIMGOp).
int mimg_addr_dwords(const Inst& in) {
    const char* n = in.name();
    static const int coords[] = {1, 2, 3, 3, 2, 3, 3, 4};
    static const int grads[] = {2, 4, 6, 4, 2, 4, 4, 4};
    const int dim = in.mimg_dim();
    const bool a16 = in.mimg_a16();
    if (in.op == I_image_bvh_intersect_ray)
        return a16 ? 8 : 11;
    if (in.op == I_image_bvh64_intersect_ray)
        return a16 ? 9 : 12;
    if (in.op == I_image_get_resinfo)
        return 1;
    std::string s(n);
    auto suffix = s.substr(s.find('_', 6) == std::string::npos ? s.size() : 0);
    bool sample =
        s.rfind("image_sample", 0) == 0 || s.rfind("image_gather4", 0) == 0 || s.rfind("image_get_lod", 0) == 0;
    int extra = 0, comps = coords[dim];
    bool gradients = false;
    if (sample) {
        // the parts after the base name: _c, _d, _cd, _b, _cl, _l, _lz, _o
        std::string tail = s.substr(s.rfind("image_sample", 0) == 0 ? 12 : s.rfind("image_gather4", 0) == 0 ? 13 : 13);
        auto has = [&](const char* t) {
            std::string pat = std::string("_") + t;
            size_t p = 0;
            while ((p = tail.find(pat, p)) != std::string::npos) {
                size_t e = p + pat.size();
                if (e == tail.size() || tail[e] == '_')
                    return true;
                p = e;
            }
            return false;
        };
        if (has("o"))
            extra++;
        if (has("b"))
            extra++;
        if (has("c") || has("c_cd") || tail.find("_c_") != std::string::npos)
            extra++;
        if (has("d") || has("cd"))
            gradients = true;
        if (has("cl") || has("l"))
            comps++;
        if (in.op == I_image_get_lod)
            extra = 0, comps = coords[dim];
    } else {
        if (strstr(n, "_mip"))
            comps++;
    }
    int words = extra + (a16 ? (comps + 1) / 2 : comps);
    if (gradients)
        words += a16 ? ((grads[dim] / 2 + 1) / 2) * 2 : grads[dim];
    (void)suffix;
    return words;
}

namespace {

void print_mimg(Out& o, const Inst& in) {
    const char* n = in.name();
    o.raw(n);
    const bool bvh = in.op == I_image_bvh_intersect_ray || in.op == I_image_bvh64_intersect_ray;
    int dw = bvh ? 4 : std::popcount(in.mimg_dmask());
    if (strstr(n, "gather4"))
        dw = 4;
    if (dw == 0)
        dw = 1;
    if (in.mimg_d16())
        dw = (dw + 1) / 2;
    dw += in.mimg_tfe() | in.mimg_lwe();
    o.sep();
    reg(o, in.dst, dw);
    int na = mimg_addr_dwords(in);
    o.sep();
    if (in.mimg_nsa()) {
        o.raw("[");
        for (int k = 0; k < na; k++) {
            if (k)
                o.raw(", ");
            reg(o, in.mimg_addr(k), 1);
        }
        o.raw("]");
    } else {
        int r = na;
        if (r > 4 && r <= 8 && r != 5 && r != 6 && r != 7)
            r = 8;
        reg(o, in.src[0], r);
    }
    o.sep();
    reg(o, in.src[1], bvh || in.mimg_r128() ? 4 : 8);
    const OpSpec* sam = find(in.info(), Role::ssamp);
    if (sam) {
        o.sep();
        reg(o, in.src[2], 4);
    }
    if (!bvh) {
        o.fmt(" dmask:0x%x", in.mimg_dmask());
        static const char* dims[] = {"SQ_RSRC_IMG_1D",      "SQ_RSRC_IMG_2D",           "SQ_RSRC_IMG_3D",
                                     "SQ_RSRC_IMG_CUBE",    "SQ_RSRC_IMG_1D_ARRAY",     "SQ_RSRC_IMG_2D_ARRAY",
                                     "SQ_RSRC_IMG_2D_MSAA", "SQ_RSRC_IMG_2D_MSAA_ARRAY"};
        o.fmt(" dim:%s", dims[in.mimg_dim()]);
    }
    if (in.mimg_unorm() && !bvh)
        o.mod("unorm");
    if (in.mimg_glc())
        o.mod("glc");
    if (in.mimg_slc())
        o.mod("slc");
    if (in.mimg_dlc())
        o.mod("dlc");
    if (in.mimg_r128() && !bvh)
        o.mod("r128");
    if (in.mimg_a16())
        o.mod("a16");
    if (in.mimg_tfe())
        o.mod("tfe");
    if (in.mimg_lwe())
        o.mod("lwe");
    if (in.mimg_d16())
        o.mod("d16");
}

void print_exp(Out& o, const Inst& in) {
    o.raw("exp");
    uint32_t t = in.exp_tgt();
    o.sep();
    if (t <= 7)
        o.fmt("mrt%u", t);
    else if (t == 8)
        o.raw("mrtz");
    else if (t == 9)
        o.raw("null");
    else if (t >= 12 && t <= 16)
        o.fmt("pos%u", t - 12);
    else if (t == 20)
        o.raw("prim");
    else if (t >= 32 && t <= 63)
        o.fmt("param%u", t - 32);
    else
        o.fmt("invalid_target_%u", t);
    for (int k = 0; k < 4; k++) {
        o.raw(", ");
        int src = in.exp_compr() ? (k < 2 ? 0 : 1) : k;
        bool on = in.exp_compr() ? (in.exp_en() >> (k < 2 ? 0 : 2) & 3) != 0 : (in.exp_en() >> k & 1);
        if (in.exp_compr())
            on = in.exp_en() >> k & 1;
        if (on)
            reg(o, in.exp_src(src), 1);
        else
            o.raw("off");
    }
    if (in.exp_done())
        o.mod("done");
    if (in.exp_compr())
        o.mod("compr");
    if (in.exp_vm())
        o.mod("vm");
}

void print_flat(Out& o, const Inst& in) {
    const EncInfo& e = in.info();
    const char* n = in.name();
    o.raw(n);
    const bool saddr = in.src[2] != 0x7d && in.fmt != Fmt::FLAT;
    int dw = name_dwords(n);
    if (strstr(n, "byte") || strstr(n, "short"))
        dw = 1;
    for (int k = 0; k < e.nops; k++) {
        const OpSpec& s = e.ops[k];
        switch (s.role) {
        case Role::vdst:
            if (strstr(n, "atomic") && !in.flat_glc())
                break; // an atomic without glc returns nothing
            o.sep();
            reg(o, in.dst, s.bits > 32 ? s.bits / 32 : 1);
            break;
        case Role::addr:
            o.sep();
            if (in.fmt == Fmt::SCRATCH)
                reg(o, in.src[0], 1);
            else
                reg(o, in.src[0], saddr ? 1 : 2);
            break;
        case Role::data:
            o.sep();
            reg(o, in.src[1], s.bits > 32 ? s.bits / 32 : 1);
            break;
        case Role::saddr:
            o.sep();
            if (saddr)
                reg(o, in.src[2], in.fmt == Fmt::SCRATCH ? 1 : 2);
            else
                o.raw("off");
            break;
        default:
            break;
        }
    }
    (void)dw;
    if (in.flat_offset())
        o.fmt(" offset:%d", in.flat_offset());
    if (in.flat_glc())
        o.mod("glc");
    if (in.flat_slc())
        o.mod("slc");
    if (in.flat_dlc())
        o.mod("dlc");
    if (in.flat_lds())
        o.mod("lds");
}

} // namespace

std::string print(const Inst& in, int wave) {
    Out o;
    if (!in.enc) {
        o.fmt("<unknown word 0x%08x>", in.w[0]);
        return o.s;
    }
    switch (in.fmt) {
    case Fmt::SOP1:
    case Fmt::SOP2:
    case Fmt::SOPC:
    case Fmt::SOPK:
    case Fmt::SOPP:
        print_scalar(o, in, wave);
        break;
    case Fmt::SMEM:
        print_smem(o, in, wave);
        break;
    case Fmt::VOP1:
    case Fmt::VOP2:
    case Fmt::VOPC:
    case Fmt::VOP3:
    case Fmt::VOP3P:
    case Fmt::VINTRP:
        print_valu(o, in, wave);
        break;
    case Fmt::DS:
        print_ds(o, in);
        break;
    case Fmt::MUBUF:
    case Fmt::MTBUF:
        print_buf(o, in);
        break;
    case Fmt::MIMG:
        print_mimg(o, in);
        break;
    case Fmt::EXP:
        print_exp(o, in);
        break;
    case Fmt::FLAT:
    case Fmt::GLOBAL:
    case Fmt::SCRATCH:
        print_flat(o, in);
        break;
    default:
        o.raw(in.name());
        break;
    }
    return o.s;
}

} // namespace xlat
