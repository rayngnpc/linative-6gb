// The decoder: machine words to fixed-size instruction records, table-driven (isa/isa.tsv through gen_isa.py).
//
// One operand space for every register and constant, the hardware's own 9-bit source encoding: 0..105 s0..s105,
// 106/107 vcc_lo/hi, 108..123 ttmp0..15, 124 m0, 125 null, 126/127 exec_lo/hi, 128..208 the integer constants
// 0..64 and -1..-16, 235..239 the aperture and POPS registers, 240..248 the float constants, 251..253 vccz, execz,
// scc, 254 lds_direct, 255 the literal, and 256 + n for v<n>. Fields narrower than 9 bits are widened into the same
// space, so that one number names one register wherever it appears.
#pragma once

#include "isa_gen.h"

#include <cstdint>

namespace xlat {

using isa::Fmt;

inline constexpr uint16_t kNone = 0xffff;
inline constexpr uint16_t kVgpr0 = 256;
inline constexpr uint16_t kVcc = 106, kM0 = 124, kNull = 125, kExec = 126, kPopsExiting = 239, kLiteral = 255;
inline constexpr uint16_t kSdwa = 249, kDpp16 = 250, kDpp8 = 233, kDpp8Fi = 234;

// The VOP1/VOP2/VOPC variants, told by the first source field (249 SDWA, 250 DPP16, 233/234 DPP8).
enum class Var : uint8_t { plain, sdwa, dpp16, dpp8 };

struct Inst {        // trivially constructible: decode() sets every field (w[] up to `words`, at most 5)
    uint32_t off;    // byte offset in the program
    uint16_t enc;    // row of isa::kEncs; 0: no table entry (an unknown word)
    uint16_t op;     // the operation, isa::kInsts index (I_ constants)
    Fmt fmt;         // encoding format
    Var var;         // SDWA, DPP16, DPP8 forms of VOP1/VOP2/VOPC
    uint8_t words;   // size in dwords, literal and NSA words included
    uint8_t dpp8_fi; // DPP8 with fetch-inactive (source field 234)
    uint32_t w[5];   // the instruction's words (w[0], w[1], NSA address words, literal)
    uint32_t lit;    // the literal or constant word, when there is one
    uint16_t dst;    // destination in the operand space (vdst, sdst, sdata, vdata); kNone if none
    uint16_t sdst;   // second (scalar) destination: VOP3B carry, VOPC/SDWA mask destination
    uint16_t src[3]; // sources in the operand space; kNone if none

    const isa::EncInfo& info() const { return isa::kEncs[enc]; }
    const char* name() const { return isa::kInsts[op].name; }
    bool has_literal() const { return src[0] == kLiteral || src[1] == kLiteral || src[2] == kLiteral; }
    uint32_t bits(int lo, int n) const { // field of the 64-bit (w[0], w[1]) pair
        uint64_t q = uint64_t(w[1]) << 32 | w[0];
        return uint32_t(q >> lo) & ((n == 32) ? 0xffffffffu : ((1u << n) - 1));
    }
    uint32_t bit(int lo) const { return bits(lo, 1); }

    // Format-specific fields (bit positions from AMD's encoding tables, isa/isa_from_amd.py).
    uint16_t simm16() const { return w[0] & 0xffff; }                                       // SOPK, SOPP
    int32_t branch_target() const { return int32_t(off) + 4 + int16_t(w[0] & 0xffff) * 4; } // SOPP branches
    // VOP3 / VOP3P modifiers
    uint32_t abs() const {
        return fmt == Fmt::VOP3 && !(info().flags & isa::F_sdst) ? bits(8, 3) : 0;
    } // VOP3B: sdst there
    uint32_t neg() const { return bits(61, 3); }
    uint32_t clamp() const { return bit(15); }
    uint32_t omod() const { return bits(59, 2); }
    uint32_t opsel() const { return fmt == Fmt::VOP3 ? (info().flags & isa::F_sdst ? 0 : bits(11, 4)) : bits(11, 3); }
    uint32_t opsel_hi() const { return bits(59, 2) | bit(14) << 2; } // VOP3P
    uint32_t neg_hi() const { return bits(8, 3); }                   // VOP3P
    // SDWA (second word)
    uint32_t sdwa_dst_sel() const { return (w[1] >> 8) & 7; }
    uint32_t sdwa_dst_unused() const { return (w[1] >> 11) & 3; }
    uint32_t sdwa_clamp() const { return (w[1] >> 13) & 1; }
    uint32_t sdwa_omod() const { return (w[1] >> 14) & 3; }
    uint32_t sdwa_sd() const { return (w[1] >> 15) & 1; }
    uint32_t sdwa_sel(int k) const { return (w[1] >> (16 + 8 * k)) & 7; }
    uint32_t sdwa_sext(int k) const { return (w[1] >> (19 + 8 * k)) & 1; }
    uint32_t sdwa_neg(int k) const { return (w[1] >> (20 + 8 * k)) & 1; }
    uint32_t sdwa_abs(int k) const { return (w[1] >> (21 + 8 * k)) & 1; }
    // DPP16 (second word)
    uint32_t dpp_ctrl() const { return (w[1] >> 8) & 0x1ff; }
    uint32_t dpp_fi() const { return (w[1] >> 18) & 1; }
    uint32_t dpp_bound_ctrl() const { return (w[1] >> 19) & 1; }
    uint32_t dpp_neg(int k) const { return (w[1] >> (20 + 2 * k)) & 1; }
    uint32_t dpp_abs(int k) const { return (w[1] >> (21 + 2 * k)) & 1; }
    uint32_t dpp_bank_mask() const { return (w[1] >> 24) & 0xf; }
    uint32_t dpp_row_mask() const { return (w[1] >> 28) & 0xf; }
    uint32_t dpp8_sel(int lane) const { return (w[1] >> (8 + 3 * lane)) & 7; }
    // SMEM
    uint32_t smem_offset() const { return bits(32, 21); }
    uint32_t smem_glc() const { return bit(16); }
    uint32_t smem_dlc() const { return bit(14); }
    // VINTRP (also the VOP3 interpolation forms through their source fields)
    uint32_t interp_attr() const { return (w[0] >> 10) & 0x3f; }
    uint32_t interp_chan() const { return (w[0] >> 8) & 3; }
    // DS
    uint32_t ds_offset0() const { return w[0] & 0xff; }
    uint32_t ds_offset1() const { return (w[0] >> 8) & 0xff; }
    uint32_t ds_offset16() const { return w[0] & 0xffff; }
    uint32_t ds_gds() const { return bit(17); }
    // MUBUF / MTBUF
    uint32_t buf_offset() const { return w[0] & 0xfff; }
    uint32_t buf_offen() const { return bit(12); }
    uint32_t buf_idxen() const { return bit(13); }
    uint32_t buf_glc() const { return bit(14); }
    uint32_t buf_dlc() const { return bit(15); }
    uint32_t buf_lds() const { return fmt == Fmt::MUBUF ? bit(16) : 0; }
    uint32_t buf_slc() const { return bit(54); }
    uint32_t buf_tfe() const { return bit(55); }
    uint32_t tbuf_format() const { return bits(19, 7); }
    // MIMG
    uint32_t mimg_dim() const { return bits(3, 3); }
    uint32_t mimg_dlc() const { return bit(7); }
    uint32_t mimg_dmask() const { return bits(8, 4); }
    uint32_t mimg_unorm() const { return bit(12); }
    uint32_t mimg_glc() const { return bit(13); }
    uint32_t mimg_r128() const { return bit(15); }
    uint32_t mimg_tfe() const { return bit(16); }
    uint32_t mimg_lwe() const { return bit(17); }
    uint32_t mimg_slc() const { return bit(25); }
    uint32_t mimg_a16() const { return bit(62); }
    uint32_t mimg_d16() const { return bit(63); }
    uint32_t mimg_nsa() const { return bits(1, 2); }
    uint16_t mimg_addr(int k) const { // NSA: the k-th address register; k = 0 is VADDR
        return k == 0 ? src[0] : uint16_t(kVgpr0 + ((w[2 + (k - 1) / 4] >> (8 * ((k - 1) % 4))) & 0xff));
    }
    // EXP
    uint32_t exp_en() const { return w[0] & 0xf; }
    uint32_t exp_tgt() const { return (w[0] >> 4) & 0x3f; }
    uint32_t exp_compr() const { return bit(10); }
    uint32_t exp_done() const { return bit(11); }
    uint32_t exp_vm() const { return bit(12); }
    uint16_t exp_src(int k) const { return uint16_t(kVgpr0 + ((w[1] >> (8 * k)) & 0xff)); }
    // FLAT / GLOBAL / SCRATCH
    int32_t flat_offset() const { return int32_t(w[0] << 20) >> 20; } // 12-bit signed on gfx10
    uint32_t flat_dlc() const { return bit(12); }
    uint32_t flat_lds() const { return bit(13); }
    uint32_t flat_glc() const { return bit(16); }
    uint32_t flat_slc() const { return bit(17); }
};

// Decodes the instruction at p (avail words readable). Returns its size in words, 0 when the words are not an
// instruction of the table (the record then has enc == 0 and words the size its format would have had, at least 1).
uint32_t decode(const uint32_t* p, uint32_t avail, uint32_t off, Inst& r);

} // namespace xlat
