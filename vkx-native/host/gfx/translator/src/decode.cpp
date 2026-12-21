#include "decode.h"

namespace xlat {

using namespace isa;

namespace {

inline uint16_t lookup(Fmt f, uint32_t op) {
    return op < kIndexSize[int(f)] ? kIndex[int(f)][op] : 0;
}

// The destination field names a scalar register for compares, lane reads and the like, a vector one otherwise.
inline bool dst_is_scalar(uint16_t enc) {
    return kEncFlags[enc] & F_sdst_dst;
}

} // namespace

uint32_t decode(const uint32_t* p, uint32_t avail, uint32_t off, Inst& r) {
    const uint32_t w = p[0];
    r.off = off;
    r.w[0] = w;
    r.w[1] = 0;
    r.var = Var::plain;
    r.dpp8_fi = 0;
    r.words = 1;
    r.lit = 0;
    r.dst = r.sdst = kNone;
    r.src[0] = r.src[1] = r.src[2] = kNone;
    uint16_t enc = 0;
    uint32_t words = 1;

    if (!(w >> 31)) { // VOP1, VOPC, VOP2
        const uint32_t o = (w >> 25) & 0x3f;
        uint32_t s0 = w & 0x1ff;
        if (o == 0x3f) {
            r.fmt = Fmt::VOP1;
            enc = lookup(Fmt::VOP1, (w >> 9) & 0xff);
            r.dst = uint16_t((w >> 17) & 0xff);
            if (!dst_is_scalar(enc))
                r.dst += kVgpr0;
        } else if (o == 0x3e) {
            r.fmt = Fmt::VOPC;
            enc = lookup(Fmt::VOPC, (w >> 17) & 0xff);
            r.src[1] = uint16_t(kVgpr0 + ((w >> 9) & 0xff));
        } else {
            r.fmt = Fmt::VOP2;
            enc = lookup(Fmt::VOP2, o);
            r.dst = uint16_t(kVgpr0 + ((w >> 17) & 0xff));
            r.src[1] = uint16_t(kVgpr0 + ((w >> 9) & 0xff));
            if (kEncFlags[enc] & F_k)
                words = 2; // v_madmk/madak/fmamk/fmaak: a constant word, which a literal source shares
        }
        r.src[0] = uint16_t(s0);
        if (s0 == kLiteral) {
            words = 2;
        } else if (s0 == kSdwa || s0 == kDpp16 || s0 == kDpp8 || s0 == kDpp8Fi) {
            words = 2;
            if (avail < 2)
                goto short_;
            const uint32_t w1 = p[1];
            r.w[1] = w1;
            if (s0 == kSdwa) {
                r.var = Var::sdwa;
                r.src[0] = uint16_t((w1 >> 23) & 1 ? (w1 & 0xff) : kVgpr0 + (w1 & 0xff));
                if (r.fmt != Fmt::VOP1 && (w1 >> 31) & 1)
                    r.src[1] = uint16_t((w >> 9) & 0xff);
                if (r.fmt == Fmt::VOPC || (r.fmt == Fmt::VOP2 && (kEncFlags[enc] & F_sdst)))
                    r.sdst = (w1 >> 15) & 1 ? uint16_t((w1 >> 8) & 0x7f) : kVcc;
            } else {
                r.var = s0 == kDpp16 ? Var::dpp16 : Var::dpp8;
                r.dpp8_fi = s0 == kDpp8Fi;
                r.src[0] = uint16_t(kVgpr0 + (w1 & 0xff));
            }
            if (!(kEncFlags[enc] & (r.var == Var::sdwa ? F_sdwa : F_dpp)))
                enc = 0;
        }
    } else if (!((w >> 30) & 1)) { // scalar formats
        const uint32_t o7 = (w >> 23) & 0x7f;
        if (o7 == 0x7d) {
            r.fmt = Fmt::SOP1;
            enc = lookup(Fmt::SOP1, (w >> 8) & 0xff);
            r.dst = uint16_t((w >> 16) & 0x7f);
            r.src[0] = uint16_t(w & 0xff);
            words += r.src[0] == kLiteral;
        } else if (o7 == 0x7e) {
            r.fmt = Fmt::SOPC;
            enc = lookup(Fmt::SOPC, (w >> 16) & 0x7f);
            r.src[0] = uint16_t(w & 0xff);
            r.src[1] = uint16_t((w >> 8) & 0xff);
            words += r.src[0] == kLiteral || r.src[1] == kLiteral;
        } else if (o7 == 0x7f) {
            r.fmt = Fmt::SOPP;
            enc = lookup(Fmt::SOPP, (w >> 16) & 0x7f);
        } else if (o7 >= 0x60) {
            r.fmt = Fmt::SOPK;
            enc = lookup(Fmt::SOPK, (w >> 23) & 0x1f);
            r.dst = uint16_t((w >> 16) & 0x7f);
            if (kEncFlags[enc] & F_k)
                words = 2; // s_setreg_imm32_b32
        } else {
            r.fmt = Fmt::SOP2;
            enc = lookup(Fmt::SOP2, o7);
            r.dst = uint16_t((w >> 16) & 0x7f);
            r.src[0] = uint16_t(w & 0xff);
            r.src[1] = uint16_t((w >> 8) & 0xff);
            words += r.src[0] == kLiteral || r.src[1] == kLiteral;
        }
    } else if ((w >> 26) == 0x32) { // VINTRP: one word
        r.fmt = Fmt::VINTRP;
        enc = lookup(Fmt::VINTRP, (w >> 16) & 3);
        r.dst = uint16_t(kVgpr0 + ((w >> 18) & 0xff));
        r.src[0] = uint16_t(kVgpr0 + (w & 0xff)); // for v_interp_mov_f32 the field is P10/P20/P0, read raw
    } else {
        words = 2;
        if (avail < 2)
            goto short_;
        const uint32_t w1 = p[1];
        r.w[1] = w1;
        switch (w >> 26) {
        case 0x35: { // VOP3 (VOP3A, VOP3B)
            r.fmt = Fmt::VOP3;
            enc = lookup(Fmt::VOP3, (w >> 16) & 0x3ff);
            r.dst = uint16_t(w & 0xff);
            if (!dst_is_scalar(enc))
                r.dst += kVgpr0;
            if (kEncFlags[enc] & F_sdst)
                r.sdst = uint16_t((w >> 8) & 0x7f);
            r.src[0] = uint16_t(w1 & 0x1ff);
            r.src[1] = uint16_t((w1 >> 9) & 0x1ff);
            r.src[2] = uint16_t((w1 >> 18) & 0x1ff);
            words += r.has_literal();
            break;
        }
        case 0x33: // VOP3P
            r.fmt = Fmt::VOP3P;
            enc = lookup(Fmt::VOP3P, (w >> 16) & 0x7f);
            r.dst = uint16_t(kVgpr0 + (w & 0xff));
            r.src[0] = uint16_t(w1 & 0x1ff);
            r.src[1] = uint16_t((w1 >> 9) & 0x1ff);
            r.src[2] = uint16_t((w1 >> 18) & 0x1ff);
            words += r.has_literal();
            break;
        case 0x36: // DS
            r.fmt = Fmt::DS;
            enc = lookup(Fmt::DS, (w >> 18) & 0xff);
            r.dst = uint16_t(kVgpr0 + (w1 >> 24));
            r.src[0] = uint16_t(kVgpr0 + (w1 & 0xff));
            r.src[1] = uint16_t(kVgpr0 + ((w1 >> 8) & 0xff));
            r.src[2] = uint16_t(kVgpr0 + ((w1 >> 16) & 0xff));
            break;
        case 0x37: { // FLAT, GLOBAL, SCRATCH by the segment field
            const uint32_t seg = (w >> 14) & 3;
            r.fmt = seg == 0 ? Fmt::FLAT : seg == 1 ? Fmt::SCRATCH : Fmt::GLOBAL;
            enc = seg == 3 ? 0 : lookup(r.fmt, (w >> 18) & 0x7f);
            r.dst = uint16_t(kVgpr0 + (w1 >> 24));
            r.src[0] = uint16_t(kVgpr0 + (w1 & 0xff));
            r.src[1] = uint16_t(kVgpr0 + ((w1 >> 8) & 0xff));
            r.src[2] = uint16_t((w1 >> 16) & 0x7f);
            break;
        }
        case 0x38:
        case 0x39: // MUBUF: an eight-bit opcode (the 16-bit forms are 128 and up)
            r.fmt = Fmt::MUBUF;
            enc = lookup(Fmt::MUBUF, (w >> 18) & 0xff);
            goto buffer;
        case 0x3a: // MTBUF: opcode bits 2:0 at 18, bit 3 at 53
            r.fmt = Fmt::MTBUF;
            enc = lookup(Fmt::MTBUF, ((w >> 16) & 7) | ((w1 >> 21) & 1) << 3);
        buffer:
            r.dst = uint16_t(kVgpr0 + ((w1 >> 8) & 0xff));
            r.src[0] = uint16_t(kVgpr0 + (w1 & 0xff));
            r.src[1] = uint16_t(((w1 >> 16) & 0x1f) * 4);
            r.src[2] = uint16_t(w1 >> 24);
            break;
        case 0x3c: // MIMG, with 1 to 3 more address words in the NSA form
            r.fmt = Fmt::MIMG;
            enc = lookup(Fmt::MIMG, ((w >> 18) & 0x7f) | (w & 1) << 7);
            words += (w >> 1) & 3;
            r.dst = uint16_t(kVgpr0 + ((w1 >> 8) & 0xff));
            r.src[0] = uint16_t(kVgpr0 + (w1 & 0xff));
            r.src[1] = uint16_t(((w1 >> 16) & 0x1f) * 4);
            r.src[2] = uint16_t(((w1 >> 21) & 0x1f) * 4);
            break;
        case 0x3d: // SMEM
            r.fmt = Fmt::SMEM;
            enc = lookup(Fmt::SMEM, (w >> 18) & 0xff);
            r.dst = uint16_t((w >> 6) & 0x7f);
            r.src[0] = uint16_t((w & 0x3f) * 2);
            r.src[1] = uint16_t(w1 >> 25);
            break;
        case 0x3e: // EXP
            r.fmt = Fmt::EXP;
            enc = lookup(Fmt::EXP, 0);
            break;
        default:
            r.fmt = Fmt::SOP2;
            enc = 0;
            break;
        }
    }
    if (words > avail)
        goto short_;
    for (uint32_t k = 1; k < words && k < 5; k++)
        r.w[k] = p[k];
    if (words > 1 && (r.has_literal() || (kEncFlags[enc] & F_k)) && r.var == Var::plain)
        r.lit = p[words - 1];
    r.words = uint8_t(words);
    r.enc = enc;
    r.op = kEncInst[enc];
    return enc ? words : 0;
short_:
    r.words = 1;
    r.enc = 0;
    r.op = 0;
    return 0;
}

} // namespace xlat
