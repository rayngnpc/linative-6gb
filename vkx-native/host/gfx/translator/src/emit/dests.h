// The registers an instruction writes (the register pass's default rule, from the instruction table's operand
// lists): shared by the compute shell's screens (stage_compute.cpp) and the loop guard's bound (loop_bound.cpp).
#pragma once

#include "decode.h"

#include <algorithm>
#include <string_view>

namespace xlat {

using namespace isa;

inline constexpr int kSccB = 513;

inline bool inline_const(uint16_t r, uint32_t& v) {
    if (r >= 128 && r <= 192) {
        v = r - 128;
        return true;
    }
    if (r >= 193 && r <= 208) {
        v = uint32_t(-int32_t(r - 192));
        return true;
    }
    static const uint32_t f[9] = {0x3f000000, 0xbf000000, 0x3f800000, 0xbf800000, 0x40000000,
                                  0xc0000000, 0x40800000, 0xc0800000, 0x3e22f983};
    if (r >= 240 && r <= 248) {
        v = f[r - 240];
        return true;
    }
    return false;
}

// The instructions that read SCC as a value (their SCC operand is a source, not a destination).
inline bool reads_scc(uint16_t op) {
    switch (op) {
    case I_s_cselect_b32:
    case I_s_cselect_b64:
    case I_s_addc_u32:
    case I_s_subb_u32:
    case I_s_cmov_b32:
    case I_s_cmov_b64:
    case I_s_cmovk_i32:
        return true;
    default:
        return false;
    }
}

// The registers an operand spans: a lane mask is one per 32 lanes, else its width in dwords.
inline int regs_of(const isa::OpSpec& sp, int wave) {
    if (sp.type == isa::Type::t_m64)
        return wave == 64 ? 2 : 1;
    return std::max(1, int(sp.bits + 31) / 32);
}

// Each register an instruction writes, with whether it is written as a lane mask: `fn(reg, n, mask)`; exec as
// kExec. Destinations as the register pass's default rule finds them, plus the implicit vcc of 32-bit compares and
// carries and the implicit exec of v_cmpx.
template <class F> inline void for_dests(const Inst& i, int wave, F fn) {
    const isa::EncInfo& e = i.info();
    const bool valu =
        i.fmt == Fmt::VOP1 || i.fmt == Fmt::VOP2 || i.fmt == Fmt::VOPC || i.fmt == Fmt::VOP3 || i.fmt == Fmt::VOP3P;
    const std::string_view name = i.name();
    const bool store = name.find("store") != std::string_view::npos;
    for (uint8_t k = 0; k < e.nops; k++) {
        const auto& sp = e.ops[k];
        if (sp.role == isa::Role::vdst || sp.role == isa::Role::sdst ||
            ((sp.role == isa::Role::vdata || sp.role == isa::Role::sdata) && !store)) {
            const uint16_t reg = (sp.role == isa::Role::sdst && i.fmt == Fmt::VOP3) ? i.sdst : i.dst;
            if (sp.kind == isa::Kind::exec)
                fn(uint16_t(kExec), wave == 64 ? 2 : 1, true);
            else if (reg != kNone && reg != kNull)
                fn(reg, regs_of(sp, wave), sp.type == isa::Type::t_m64);
        } else if (sp.role == isa::Role::imp_vcc && valu &&
                   (i.fmt == Fmt::VOPC || name.find("_co") != std::string_view::npos)) {
            fn(uint16_t(kVcc), wave == 64 ? 2 : 1, true);
        } else if (sp.role == isa::Role::imp_exec && i.fmt == Fmt::VOPC) {
            fn(uint16_t(kExec), wave == 64 ? 2 : 1, true);
        } else if (sp.role == isa::Role::imp_scc && !reads_scc(i.op)) {
            fn(uint16_t(kSccB), 1, false);
        }
    }
    if ((i.fmt == Fmt::VOPC || i.fmt == Fmt::VOP2) && i.var == Var::sdwa && i.sdst != kNone && i.sdst != kVcc)
        fn(i.sdst, wave == 64 ? 2 : 1, true);
}

} // namespace xlat
