// Integer arithmetic/bitwise and wave-mask folding for pass_fold (Folder::fold_int, Folder::fold_mask).
#include "ir_eval.h"
#include "known_bits.h"
#include "pass_fold_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace xlat::ir::fold_detail {

bool Folder::fold_int(ValueId id) {
    const IrInst ins = m.insts[id];
    const Op op = ins.op;
    if (ins.ty == Ty::U64) { // IAnd/IOr/IXor/INot/IShl64/ILShr64 of constants & algebraic identities
        uint64_t a = 0, b = 0;
        uint32_t s = 0;
        const bool c0 = k64(ins.args[0], a);
        if (op == Op::IShl64 || op == Op::ILShr64) {
            if (k32(ins.args[1], s) && (s & 63) == 0)
                return replace(id, ins.args[0], K_int_ident);
            if (c0 && k32(ins.args[1], s))
                return replace(id, m.c64(op == Op::IShl64 ? a << (s & 63) : a >> (s & 63)), K_int);
            return false;
        }
        if (op == Op::INot) {
            if (c0)
                return replace(id, m.c64(~a), K_int);
            if (m.insts[ins.args[0]].op == Op::INot && m.insts[ins.args[0]].ty == Ty::U64)
                return replace(id, m.insts[ins.args[0]].args[0], K_int_ident);
            return false;
        }
        if (op == Op::IAnd || op == Op::IOr || op == Op::IXor) {
            const bool c1 = k64(ins.args[1], b);
            if (c0 && c1) {
                const uint64_t r = op == Op::IAnd ? a & b : op == Op::IOr ? a | b : a ^ b;
                return replace(id, m.c64(r), K_int);
            }
            if (ins.args[0] == ins.args[1])
                return op == Op::IXor ? replace(id, m.c64(0), K_int) : replace(id, ins.args[0], K_int_ident);
            if (c0 || c1) {
                const uint64_t k2 = c0 ? a : b;
                const ValueId v = c0 ? ins.args[1] : ins.args[0];
                if (op == Op::IAnd) {
                    if (k2 == 0ull)
                        return replace(id, m.c64(0), K_int);
                    if (k2 == ~0ull)
                        return replace(id, v, K_int_ident);
                } else if (op == Op::IOr) {
                    if (k2 == 0ull)
                        return replace(id, v, K_int_ident);
                    if (k2 == ~0ull)
                        return replace(id, m.c64(~0ull), K_int);
                } else if (k2 == 0ull) {
                    return replace(id, v, K_int_ident);
                }
                const IrInst in = m.insts[v];
                uint64_t k1 = 0;
                if (in.op == op && in.ty == Ty::U64 && (k64(in.args[1], k1) || k64(in.args[0], k1))) {
                    const ValueId inner_v = k64(in.args[1], k1) ? in.args[0] : in.args[1];
                    const uint64_t k = op == Op::IAnd ? (k1 & k2) : op == Op::IOr ? (k1 | k2) : (k1 ^ k2);
                    if ((op == Op::IXor && k == 0) || (op == Op::IAnd && k == ~0ull) || (op == Op::IOr && k == 0))
                        return replace(id, inner_v, K_int_ident);
                    if (op == Op::IAnd && k == 0)
                        return replace(id, m.c64(0), K_int);
                    if (op == Op::IOr && k == ~0ull)
                        return replace(id, m.c64(~0ull), K_int);
                    const ValueId kc = m.c64(k);
                    IrInst& w = m.insts[id];
                    w.args[0] = inner_v;
                    w.args[1] = kc;
                    counts[K_int_ident]++;
                    return true;
                }
            }
        }
        return false;
    }
    if (ins.ty != Ty::U32)
        return false;
    uint32_t a[4] = {};
    int nargs = 0, nconst = 0;
    for (int k = 0; k < 4 && ins.args[k]; k++, nargs++)
        nconst += k32(ins.args[k], a[k]) ? 1 : 0;
    uint32_t r = 0;
    if (nargs && nconst == nargs && eval_u32(op, a, r))
        return replace(id, m.c32(r), K_int);
    // Identities: the operation returns one operand unchanged.
    const ValueId x = ins.args[0], y = ins.args[1];
    auto ident = [&](ValueId v) { return replace(id, v, K_int_ident); };
    // Tile coordinates often pack a group index and a local index into disjoint bits.
    // A field wholly above the local index reads only the group index. Limit its
    // width to the bits that survived the original 32-bit left shift, even on wrap.
    if ((op == Op::ILShr || op == Op::IBfeU) && entry_ranges_valid && (m.passes_run & Pass_Uniformity)) {
        const IrInst& packed = m.insts[x];
        uint32_t left, offset, width = 32;
        if ((packed.op == Op::ILshlAdd || packed.op == Op::ILshlOr) && k32(packed.args[1], left) && k32(y, offset) &&
            (op == Op::ILShr || k32(ins.args[2], width))) {
            left &= 31;
            offset &= 31;
            const IrInst& low = m.insts[packed.args[2]];
            if (left && offset >= left && low.umin <= low.umax && low.umax < (1u << left)) {
                const ValueId base = packed.args[0];
                const ValueId off = m.c32(offset - left);
                const ValueId bits = m.c32(std::min(width, 32u - offset));
                IrInst& field = m.insts[id];
                field.op = Op::IBfeU;
                field.args[0] = base;
                field.args[1] = off;
                field.args[2] = bits;
                counts[K_int_ident]++;
                return true;
            }
        }
    }
    switch (op) {
    case Op::IAdd:
    case Op::IOr:
    case Op::IXor:
        if (is_c32(y, 0))
            return ident(x);
        if (is_c32(x, 0))
            return ident(y);
        if (op == Op::IOr && x == y)
            return ident(x);
        if (op == Op::IXor && x == y)
            return replace(id, m.c32(0), K_int);
        break;
    case Op::ISub:
        if (is_c32(y, 0))
            return ident(x);
        if (x == y)
            return replace(id, m.c32(0), K_int);
        break;
    case Op::IAnd:
        if (is_c32(y, ~0u))
            return ident(x);
        if (is_c32(x, ~0u) || x == y)
            return ident(y);
        if (is_c32(x, 0) || is_c32(y, 0))
            return replace(id, m.c32(0), K_int);
        break;
    case Op::IMul:
        if (is_c32(y, 1))
            return ident(x);
        if (is_c32(x, 1))
            return ident(y);
        if (is_c32(x, 0) || is_c32(y, 0))
            return replace(id, m.c32(0), K_int);
        break;
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr: {
        uint32_t s = 0;
        if (k32(y, s)) {
            const uint32_t s2 = s & 31u;
            if (s2 == 0)
                return ident(x);
            if (op == Op::IShl || op == Op::ILShr) {
                const IrInst in = m.insts[x];
                uint32_t s1_raw = 0;
                if (in.op == op && in.ty == Ty::U32 && k32(in.args[1], s1_raw)) {
                    const uint32_t sum = (s1_raw & 31u) + s2;
                    if (sum >= 32u)
                        return replace(id, m.c32(0), K_int);
                    const ValueId sc = m.c32(sum);
                    IrInst& w = m.insts[id];
                    w.args[0] = in.args[0];
                    w.args[1] = sc;
                    counts[K_int_ident]++;
                    return true;
                }
            }
        }
        break;
    }
    case Op::INot:
        if (m.insts[x].op == Op::INot && m.insts[x].ty == Ty::U32)
            return ident(m.insts[x].args[0]);
        break;
    default:
        break;
    }
    {
        const ValueId z = ins.args[2];
        switch (op) {
        case Op::IAndOr: // (x & y) | z
            if (is_c32(x, 0) || is_c32(y, 0) || x == z || y == z)
                return ident(z);
            if (is_c32(z, ~0u))
                return replace(id, m.c32(~0u), K_int);
            if (is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IAnd;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(x, ~0u) || is_c32(y, ~0u) || x == y) {
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[0] = is_c32(x, ~0u) ? y : x;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        case Op::IOr3: // x | y | z
            if (is_c32(x, ~0u) || is_c32(y, ~0u) || is_c32(z, ~0u))
                return replace(id, m.c32(~0u), K_int);
            if (is_c32(x, 0) || x == y || x == z) {
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[0] = y;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(y, 0) || y == z) {
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[0] = x;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        case Op::ILshlAdd: { // (x << (y & 31)) + z
            uint32_t s = 0;
            if (is_c32(x, 0))
                return ident(z);
            if (k32(y, s) && (s & 31u) == 0u) {
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IShl;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::IAddLshl: { // (x + y) << (z & 31)
            uint32_t s = 0;
            if (k32(z, s) && (s & 31u) == 0u) {
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(x, 0) || is_c32(y, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IShl;
                w.args[0] = is_c32(x, 0) ? y : x;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::ILshlOr: { // (x << (y & 31)) | z
            uint32_t s = 0;
            if (is_c32(z, ~0u))
                return replace(id, m.c32(~0u), K_int);
            if (is_c32(x, 0))
                return ident(z);
            if (k32(y, s) && (s & 31u) == 0u) {
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IShl;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::IAndN2: { // x & ~y
            uint32_t ky = 0;
            if (is_c32(x, 0) || is_c32(y, ~0u) || x == y)
                return replace(id, m.c32(0), K_int);
            if (is_c32(y, 0))
                return ident(x);
            if (is_c32(x, ~0u)) {
                IrInst& w = m.insts[id];
                w.op = Op::INot;
                w.args[0] = y;
                w.args[1] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (k32(y, ky)) {
                const ValueId kc = m.c32(~ky);
                IrInst& w = m.insts[id];
                w.op = Op::IAnd;
                w.args[1] = kc;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::IOrN2: { // x | ~y
            uint32_t ky = 0;
            if (is_c32(x, ~0u) || is_c32(y, 0) || x == y)
                return replace(id, m.c32(~0u), K_int);
            if (is_c32(y, ~0u))
                return ident(x);
            if (is_c32(x, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::INot;
                w.args[0] = y;
                w.args[1] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (k32(y, ky)) {
                const ValueId kc = m.c32(~ky);
                IrInst& w = m.insts[id];
                w.op = Op::IOr;
                w.args[1] = kc;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::IBfi: { // (x & y) | (~x & z)
            if (is_c32(x, 0))
                return ident(z);
            if (is_c32(x, ~0u) || y == z)
                return ident(y);
            uint32_t km = 0, kv = 0;
            if (k32(x, km)) {
                if (k32(y, kv) && (km & kv) == 0u) {
                    const ValueId kc = m.c32(~km);
                    IrInst& w = m.insts[id];
                    w.op = Op::IAnd;
                    w.args[0] = z;
                    w.args[1] = kc;
                    w.args[2] = 0;
                    counts[K_int_ident]++;
                    return true;
                }
                if (k32(z, kv) && (~km & kv) == 0u) {
                    const ValueId kc = m.c32(km);
                    IrInst& w = m.insts[id];
                    w.op = Op::IAnd;
                    w.args[0] = y;
                    w.args[1] = kc;
                    w.args[2] = 0;
                    counts[K_int_ident]++;
                    return true;
                }
            }
            break;
        }
        case Op::IBfeU:
        case Op::IBfeS: {
            uint32_t off = 0, width = 0;
            if (k32(y, off) && k32(z, width)) {
                const uint32_t s = off & 31u;
                if (width == 0u)
                    return replace(id, m.c32(0), K_int);
                if (width >= 32u || (op == Op::IBfeU && s + width >= 32u)) {
                    if (s == 0u)
                        return ident(x);
                    const ValueId sc = m.c32(s);
                    IrInst& w = m.insts[id];
                    w.op = op == Op::IBfeU ? Op::ILShr : Op::IAShr;
                    w.args[1] = sc;
                    w.args[2] = 0;
                    counts[K_int_ident]++;
                    return true;
                }
                if (op == Op::IBfeU && s == 0u) {
                    const uint32_t mask = (1u << width) - 1u;
                    const KnownBits32 kbx = eval_known_bits(x);
                    if (!kbx.conflict() && (kbx.zero | mask) == ~0u)
                        return ident(x);
                    const ValueId mc = m.c32(mask);
                    IrInst& w = m.insts[id];
                    w.op = Op::IAnd;
                    w.args[1] = mc;
                    w.args[2] = 0;
                    counts[K_int_ident]++;
                    return true;
                }
                if (op == Op::IBfeU) {
                    const IrInst& src = m.insts[x];
                    uint32_t s1 = 0;
                    if (src.op == Op::ILShr && k32(src.args[1], s1)) {
                        const uint32_t tot = (s1 & 31u) + s;
                        if (tot >= 32u)
                            return replace(id, m.c32(0), K_int);
                        const ValueId sc = m.c32(tot);
                        IrInst& w = m.insts[id];
                        w.args[0] = src.args[0];
                        w.args[1] = sc;
                        counts[K_int_ident]++;
                        return true;
                    }
                    const KnownBits32 kr = KnownBits32::bfe_const(eval_known_bits(x), s, width, false);
                    if (kr.is_const())
                        return replace(id, m.c32(kr.value()), K_int);
                }
            }
            break;
        }
        case Op::IAdd3: {
            if (is_c32(x, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = y;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(y, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            uint32_t k0 = 0, k1 = 0;
            if (k32(x, k0) && k32(y, k1)) {
                const uint32_t s = k0 + k1;
                if (s == 0u)
                    return ident(z);
                const ValueId sc = m.c32(s);
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = z;
                w.args[1] = sc;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (k32(x, k0) && k32(z, k1)) {
                const uint32_t s = k0 + k1;
                if (s == 0u)
                    return ident(y);
                const ValueId sc = m.c32(s);
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = y;
                w.args[1] = sc;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (k32(y, k0) && k32(z, k1)) {
                const uint32_t s = k0 + k1;
                if (s == 0u)
                    return ident(x);
                const ValueId sc = m.c32(s);
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = x;
                w.args[1] = sc;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        case Op::IMul24U:
        case Op::IMad24U: {
            const bool is_mad = (op == Op::IMad24U);
            uint32_t kx = 0, ky = 0;
            const bool cx = k32(x, kx), cy = k32(y, ky);
            if ((cx && (kx & 0xffffffu) == 0u) || (cy && (ky & 0xffffffu) == 0u))
                return is_mad ? ident(z) : replace(id, m.c32(0), K_int);
            if (is_mad && is_c32(z, 0)) {
                IrInst& w = m.insts[id];
                w.op = Op::IMul24U;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            const KnownBits32 kbx = eval_known_bits(x), kby = eval_known_bits(y);
            const bool x24 = !kbx.conflict() && (kbx.zero & 0xff000000u) == 0xff000000u;
            const bool y24 = !kby.conflict() && (kby.zero & 0xff000000u) == 0xff000000u;
            if (cx && (kx & 0xffffffu) == 1u && y24) {
                if (!is_mad)
                    return ident(y);
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = y;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (cy && (ky & 0xffffffu) == 1u && x24) {
                if (!is_mad)
                    return ident(x);
                IrInst& w = m.insts[id];
                w.op = Op::IAdd;
                w.args[0] = x;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (x24 && y24) {
                uint32_t powk = 0;
                ValueId var = 0;
                if (cx && std::has_single_bit(kx & 0xffffffu)) {
                    powk = kx & 0xffffffu;
                    var = y;
                } else if (cy && std::has_single_bit(ky & 0xffffffu)) {
                    powk = ky & 0xffffffu;
                    var = x;
                }
                if (powk > 1u && var) {
                    const ValueId sc = m.c32(uint32_t(std::countr_zero(powk)));
                    IrInst& w = m.insts[id];
                    w.op = is_mad ? Op::ILshlAdd : Op::IShl;
                    w.args[0] = var;
                    w.args[1] = sc;
                    w.args[2] = is_mad ? z : 0;
                    counts[K_int_ident]++;
                    return true;
                }
                if (!is_mad) {
                    IrInst& w = m.insts[id];
                    w.op = Op::IMul;
                    counts[K_int_ident]++;
                    return true;
                }
            }
            break;
        }
        case Op::IMinU:
        case Op::IMaxU: {
            const bool mx = (op == Op::IMaxU);
            if (x == y)
                return ident(x);
            if (is_c32(x, mx ? ~0u : 0u) || is_c32(y, mx ? ~0u : 0u))
                return replace(id, m.c32(mx ? ~0u : 0u), K_int);
            if (is_c32(x, mx ? 0u : ~0u))
                return ident(y);
            if (is_c32(y, mx ? 0u : ~0u))
                return ident(x);
            const KnownBits32 kbx = eval_known_bits(x), kby = eval_known_bits(y);
            if (!kbx.conflict() && !kby.conflict()) {
                uint32_t lx = kbx.one, hx = ~kbx.zero, ly = kby.one, hy = ~kby.zero;
                if (m.passes_run & Pass_Uniformity) {
                    if (m.insts[x].umin <= m.insts[x].umax) {
                        lx = std::max(lx, m.insts[x].umin);
                        hx = std::min(hx, m.insts[x].umax);
                    }
                    if (m.insts[y].umin <= m.insts[y].umax) {
                        ly = std::max(ly, m.insts[y].umin);
                        hy = std::min(hy, m.insts[y].umax);
                    }
                }
                if (hx <= ly)
                    return ident(mx ? y : x);
                if (hy <= lx)
                    return ident(mx ? x : y);
            }
            break;
        }
        case Op::IMinS:
        case Op::IMaxS: {
            const bool mx = (op == Op::IMaxS);
            if (x == y)
                return ident(x);
            const uint32_t abs_k = mx ? 0x7fffffffu : 0x80000000u;
            const uint32_t id_k = mx ? 0x80000000u : 0x7fffffffu;
            if (is_c32(x, abs_k) || is_c32(y, abs_k))
                return replace(id, m.c32(abs_k), K_int);
            if (is_c32(x, id_k))
                return ident(y);
            if (is_c32(y, id_k))
                return ident(x);
            break;
        }
        case Op::IMin3U:
        case Op::IMax3U: {
            const bool mx = (op == Op::IMax3U);
            const uint32_t abs_k = mx ? ~0u : 0u;
            const uint32_t id_k = mx ? 0u : ~0u;
            const Op op2 = mx ? Op::IMaxU : Op::IMinU;
            if (is_c32(x, abs_k) || is_c32(y, abs_k) || is_c32(z, abs_k))
                return replace(id, m.c32(abs_k), K_int);
            if (is_c32(x, id_k) || x == y || x == z) {
                IrInst& w = m.insts[id];
                w.op = op2;
                w.args[0] = y;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(y, id_k) || y == z) {
                IrInst& w = m.insts[id];
                w.op = op2;
                w.args[1] = z;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            if (is_c32(z, id_k)) {
                IrInst& w = m.insts[id];
                w.op = op2;
                w.args[2] = 0;
                counts[K_int_ident]++;
                return true;
            }
            break;
        }
        default:
            break;
        }
        // Known-bits simplifications on bitwise ops (IAnd / IOr / IXor).
        if (op == Op::IAnd || op == Op::IOr || op == Op::IXor) {
            const KnownBits32 kbx = eval_known_bits(x), kby = eval_known_bits(y);
            if (!kbx.conflict() && !kby.conflict()) {
                if (op == Op::IAnd) {
                    const KnownBits32 kr = KnownBits32::bit_and(kbx, kby);
                    if (kr.is_const())
                        return replace(id, m.c32(kr.value()), K_int);
                    if ((kbx.zero | kby.one) == ~0u)
                        return ident(x);
                    if ((kby.zero | kbx.one) == ~0u)
                        return ident(y);
                } else if (op == Op::IOr) {
                    const KnownBits32 kr = KnownBits32::bit_or(kbx, kby);
                    if (kr.is_const())
                        return replace(id, m.c32(kr.value()), K_int);
                    if ((kbx.one | kby.zero) == ~0u)
                        return ident(x);
                    if ((kby.one | kbx.zero) == ~0u)
                        return ident(y);
                } else {
                    const KnownBits32 kr = KnownBits32::bit_xor(kbx, kby);
                    if (kr.is_const())
                        return replace(id, m.c32(kr.value()), K_int);
                }
            }
        }
    }
    if (!m.specialized_known_bits.empty()) {
        const KnownBits32 kr = eval_known_bits(id);
        if (kr.is_const())
            return replace(id, m.c32(kr.value()), K_int);
    }
    // Reassociate constants across IAdd/ISub (exact mod 2^32): (v +- k1) +- k2 -> v +- (k1 +- k2).
    if (op == Op::IAdd || op == Op::ISub) {
        uint32_t k2 = 0;
        ValueId base_id = 0;
        bool sub_outer = false;
        if (op == Op::IAdd) {
            if (k32(y, k2))
                base_id = x;
            else if (k32(x, k2))
                base_id = y;
        } else if (k32(y, k2)) {
            base_id = x;
            sub_outer = true;
        }
        if (base_id) {
            const IrInst in = m.insts[base_id];
            if (in.ty == Ty::U32 && (in.op == Op::IAdd || in.op == Op::ISub)) {
                uint32_t k1 = 0;
                ValueId v = 0;
                bool sub_inner = false;
                if (in.op == Op::IAdd) {
                    if (k32(in.args[1], k1))
                        v = in.args[0];
                    else if (k32(in.args[0], k1))
                        v = in.args[1];
                } else if (k32(in.args[1], k1)) {
                    v = in.args[0];
                    sub_inner = true;
                }
                if (v) {
                    const uint32_t d1 = sub_inner ? uint32_t(0u - k1) : k1;
                    const uint32_t d2 = sub_outer ? uint32_t(0u - k2) : k2;
                    const uint32_t net = d1 + d2;
                    if (net == 0u)
                        return ident(v);
                    const ValueId kc = m.c32(net);
                    IrInst& w = m.insts[id];
                    w.op = Op::IAdd;
                    w.args[0] = v;
                    w.args[1] = kc;
                    counts[K_int_ident]++;
                    return true;
                }
            }
        }
    }
    // Reassociate a constant into a constant (both operand orders): (v op k1) op k2 -> v op (k1 op k2), plus
    // shift-mask and (x | k1) & k2 simplifications.
    if (op == Op::IAnd || op == Op::IOr || op == Op::IXor) {
        uint32_t k2 = 0;
        ValueId v_id = 0;
        if (k32(y, k2))
            v_id = x;
        else if (k32(x, k2))
            v_id = y;
        if (v_id) {
            const IrInst in = m.insts[v_id];
            if (in.ty == Ty::U32) {
                uint32_t k1 = 0;
                if (in.op == op && (k32(in.args[1], k1) || k32(in.args[0], k1))) {
                    const ValueId v = k32(in.args[1], k1) ? in.args[0] : in.args[1];
                    const uint32_t k = op == Op::IAnd ? k1 & k2 : op == Op::IOr ? k1 | k2 : k1 ^ k2;
                    if ((op == Op::IXor && k == 0) || (op == Op::IAnd && k == ~0u) || (op == Op::IOr && k == 0))
                        return ident(v);
                    if (op == Op::IAnd && k == 0)
                        return replace(id, m.c32(0), K_int);
                    if (op == Op::IOr && k == ~0u)
                        return replace(id, m.c32(~0u), K_int);
                    const ValueId kc = m.c32(k); // before any reference into m.insts: making a constant can grow it
                    IrInst& w = m.insts[id];
                    w.args[0] = v;
                    w.args[1] = kc;
                    counts[K_int_ident]++;
                    return true;
                }
                if (op == Op::IAnd) {
                    if (in.op == Op::ILShr && k32(in.args[1], k1)) {
                        const uint32_t top = ~0u >> (k1 & 31u);
                        if ((k2 & top) == top)
                            return ident(v_id);
                        if ((k2 & top) == 0u)
                            return replace(id, m.c32(0), K_int);
                    } else if (in.op == Op::IShl && k32(in.args[1], k1)) {
                        const uint32_t hi = ~0u << (k1 & 31u);
                        if ((k2 & hi) == hi)
                            return ident(v_id);
                        if ((k2 & hi) == 0u)
                            return replace(id, m.c32(0), K_int);
                    } else if (in.op == Op::IOr && (k32(in.args[1], k1) || k32(in.args[0], k1))) {
                        const ValueId inner_v = k32(in.args[1], k1) ? in.args[0] : in.args[1];
                        if ((k1 & k2) == 0u) {
                            const ValueId kc = m.c32(k2);
                            IrInst& w = m.insts[id];
                            w.args[0] = inner_v;
                            w.args[1] = kc;
                            counts[K_int_ident]++;
                            return true;
                        }
                        if ((k1 & k2) == k2)
                            return replace(id, m.c32(k2), K_int);
                    }
                }
            }
        }
    }
    if (stats && nargs && nconst == nargs)
        left[op_name(op)]++;
    return false;
}

bool Folder::fold_mask(ValueId id) {
    const IrInst ins = m.insts[id];
    const ValueId x = ins.args[0], y = ins.args[1];
    bool ax = false, ay = false, b = false;
    const bool cx = km(x, ax), cy = km(y, ay);
    switch (ins.op) {
    case Op::MaskAnd:
    case Op::MaskOr: {
        const bool is_and = ins.op == Op::MaskAnd;
        if (x == y)
            return replace(id, x, K_mask);
        if (cx) // all & y = y, 0 & y = 0; all | y = all, 0 | y = y
            return replace(id, ax == is_and ? y : x, K_mask);
        if (cy)
            return replace(id, ay == is_and ? x : y, K_mask);
        const Op other_op = is_and ? Op::MaskOr : Op::MaskAnd;
        for (int k = 0; k < 2; k++) {
            const ValueId ak = ins.args[k], other = ins.args[1 - k];
            const IrInst& ik = m.insts[ak];
            if (ik.op == Op::MaskNot && ik.args[0] == other)
                return replace(id, m.cmask(!is_and), K_mask);
            if (ik.op == other_op && (ik.args[0] == other || ik.args[1] == other))
                return replace(id, other, K_mask);
            if (ik.op == ins.op && (ik.args[0] == other || ik.args[1] == other))
                return replace(id, ak, K_mask);
        }
        return false;
    }
    case Op::MaskXor:
        if (x == y)
            return replace(id, m.cmask(false), K_mask);
        if (cx && !ax)
            return replace(id, y, K_mask);
        if (cy && !ay)
            return replace(id, x, K_mask);
        if (cx && cy)
            return replace(id, m.cmask(ax != ay), K_mask);
        return false;
    case Op::MaskAndN2: // x & ~y
        if (x == y || (cx && !ax) || (cy && ay))
            return replace(id, m.cmask(false), K_mask);
        if (cy && !ay)
            return replace(id, x, K_mask);
        if (m.insts[y].op == Op::MaskNot) {
            IrInst& w = m.insts[id];
            w.op = Op::MaskAnd;
            w.args[1] = m.insts[y].args[0];
            counts[K_mask]++;
            return true;
        }
        return false;
    case Op::MaskNot:
        if (cx)
            return replace(id, m.cmask(!ax), K_mask);
        if (m.insts[x].op == Op::MaskNot)
            return replace(id, m.insts[x].args[0], K_mask);
        return false;
    case Op::MaskSelect: {
        if (kb(x, b))
            return replace(id, b ? y : ins.args[2], K_mask);
        if (y == ins.args[2])
            return replace(id, y, K_mask);
        if (m.insts[x].op == Op::LNot) {
            IrInst& w = m.insts[id];
            w.args[0] = m.insts[x].args[0];
            w.args[1] = ins.args[2];
            w.args[2] = y;
            counts[K_mask]++;
            return true;
        }
        if (m.insts[y].op == Op::MaskSelect && b1_implies(x, m.insts[y].args[0])) {
            m.insts[id].args[1] = m.insts[y].args[1];
            counts[K_mask]++;
            return true;
        }
        if (m.insts[ins.args[2]].op == Op::MaskSelect && b1_implies(m.insts[ins.args[2]].args[0], x)) {
            m.insts[id].args[2] = m.insts[ins.args[2]].args[2];
            counts[K_mask]++;
            return true;
        }
        return false;
    }
    case Op::MaskLaneBit:
        return cx && replace(id, m.cbool(ax), K_mask);
    case Op::MaskAny:
        if (cx)
            return replace(id, m.cbool(ax), K_mask);
        if (entry_ranges_valid && m.stage == Stage::compute && x && m.insts[x].op == Op::MaskFromLane) {
            const ValueId cond = m.insts[x].args[0];
            if (cond && m.insts[cond].op == Op::ICmp && CmpPred(m.insts[cond].sub & 0xfu) == CmpPred::EQ) {
                const IrInst& ci = m.insts[cond];
                uint32_t kv = 0;
                ValueId ev = 0;
                if (k32(ci.args[0], kv))
                    ev = ci.args[1];
                else if (k32(ci.args[1], kv))
                    ev = ci.args[0];
                if (ev && m.insts[ev].op == Op::Entry) {
                    const EntryKind ek = entry_kind(m.insts[ev].imm);
                    const uint32_t idx = entry_index(m.insts[ev].imm);
                    const uint64_t thr = uint64_t(m.group[0]) * m.group[1] * m.group[2];
                    if (ek == EntryKind::LaneId && kv < uint32_t(m.wave))
                        return replace(id, m.cbool(true), K_mask);
                    if (ek == EntryKind::ThreadId && idx < 3 && thr <= uint64_t(m.wave) && kv < m.group[idx])
                        return replace(id, m.cbool(true), K_mask);
                }
            }
        }
        return false;
    case Op::MaskEq:
    case Op::MaskNe:
        if (x == y || (cx && cy))
            return replace(id, m.cbool((x == y || ax == ay) == (ins.op == Op::MaskEq)), K_mask);
        return false;
    case Op::MaskPopCount:
        return cx && replace(id, m.c32(ax ? uint32_t(m.wave) : 0u), K_mask);
    case Op::MaskFirstOne:
        return cx && replace(id, m.c32(ax ? 0u : ~0u), K_mask);
    case Op::MaskLo:
        return cx && replace(id, m.c32(ax ? ~0u : 0u), K_mask);
    case Op::MaskHi:
        return cx && m.wave == 64 && replace(id, m.c32(ax ? ~0u : 0u), K_mask);
    default:
        return false;
    }
}

} // namespace xlat::ir::fold_detail
