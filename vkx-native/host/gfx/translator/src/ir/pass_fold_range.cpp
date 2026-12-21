// Known-bits, entry-value range analysis, ICmp range folding, and dead-backedge folding for pass_fold.
#include "known_bits.h"
#include "pass_fold_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace xlat::ir::fold_detail {

KnownBits32 Folder::eval_known_bits_rec(ValueId v, int depth, uint8_t& out_lo_d, uint8_t& out_hi_d) const {
    if (depth > 8) {
        out_lo_d = 9;
        out_hi_d = 9;
        return KnownBits32::unknown();
    }
    if (!v || v >= m.insts.size()) {
        out_lo_d = 0;
        out_hi_d = 8;
        return KnownBits32::unknown();
    }
    uint32_t c = 0, c2 = 0;
    if (k32(v, c)) {
        out_lo_d = 0;
        out_hi_d = 8;
        return KnownBits32::constant(c);
    }
    const IrInst& ins = m.insts[v];
    if (ins.ty != Ty::U32 && ins.ty != Ty::F32) {
        out_lo_d = 0;
        out_hi_d = 8;
        return KnownBits32::unknown();
    }
    if (v < kb_cache.size()) {
        const KbCacheEntry& e = kb_cache[v];
        if (e.gen == kb_gen && depth >= e.lo_d && depth <= e.hi_d) {
            out_lo_d = e.lo_d;
            out_hi_d = e.hi_d;
            return e.val;
        }
    }
    uint8_t lo_d = 0;
    uint8_t hi_d = 8;
    auto child = [&](ValueId cv) -> KnownBits32 {
        uint8_t clo = 0, chi = 8;
        const KnownBits32 cr = eval_known_bits_rec(cv, depth + 1, clo, chi);
        const uint8_t plo = clo > 0 ? uint8_t(clo - 1) : 0;
        const uint8_t phi = chi > 0 ? uint8_t(chi - 1) : 0;
        if (plo > lo_d)
            lo_d = plo;
        if (phi < hi_d)
            hi_d = phi;
        return cr;
    };
    KnownBits32 r = KnownBits32::unknown();
    switch (ins.op) {
    case Op::Undef:
        r = KnownBits32::constant(0u);
        break;
    case Op::Entry: {
        const EntryKind ek = entry_kind(ins.imm);
        if (ek == EntryKind::DriverZero) {
            r = KnownBits32::constant(0u);
        } else if (entry_ranges_valid) {
            uint32_t lo = 0, hi = ~0u;
            eval_entry_range(v, lo, hi);
            if (hi < ~0u) {
                const uint32_t lz = hi ? uint32_t(std::countl_zero(hi)) : 32u;
                r.zero = lz == 32u ? ~0u : (lz ? (~0u << (32u - lz)) : 0u);
            }
        }
        break;
    }
    case Op::Copy:
    case Op::Bitcast:
        r = child(ins.args[0]);
        break;
    case Op::Phi:
        if (!ins.extra.empty() && ins.extra.size() <= 8) {
            if (depth > 4) {
                lo_d = 5;
            } else {
                hi_d = 4;
                KnownBits32 acc = {~0u, ~0u};
                bool any = false;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId av = ins.extra[k];
                    const KnownBits32 kv = (av == v) ? KnownBits32::unknown() : child(av);
                    acc = any ? KnownBits32::join(acc, kv) : kv;
                    any = true;
                    if (acc.zero == 0u && acc.one == 0u)
                        break;
                }
                if (any)
                    r = acc;
            }
        }
        break;
    case Op::Select:
    case Op::LaneSelect:
        r = KnownBits32::join(child(ins.args[1]), child(ins.args[2]));
        break;
    case Op::IAnd:
        r = KnownBits32::bit_and(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IOr:
        r = KnownBits32::bit_or(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IXor:
        r = KnownBits32::bit_xor(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::INot:
        r = KnownBits32::bit_not(child(ins.args[0]));
        break;
    case Op::IAndN2:
        r = KnownBits32::bit_andn2(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IOrN2:
        r = KnownBits32::bit_orn2(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IAndOr:
        r = KnownBits32::bit_or(KnownBits32::bit_and(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::IOr3:
        r = KnownBits32::bit_or(KnownBits32::bit_or(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::IBfi:
        r = KnownBits32::bit_bfi(child(ins.args[0]), child(ins.args[1]), child(ins.args[2]));
        break;
    case Op::IShl:
        if (k32(ins.args[1], c))
            r = KnownBits32::shl_const(child(ins.args[0]), c);
        break;
    case Op::ILShr:
        if (k32(ins.args[1], c))
            r = KnownBits32::lshr_const(child(ins.args[0]), c);
        break;
    case Op::IAShr:
        if (k32(ins.args[1], c))
            r = KnownBits32::ashr_const(child(ins.args[0]), c);
        break;
    case Op::ILshlOr:
        if (k32(ins.args[1], c))
            r = KnownBits32::bit_or(KnownBits32::shl_const(child(ins.args[0]), c), child(ins.args[2]));
        break;
    case Op::ILshlAdd:
        if (k32(ins.args[1], c))
            r = KnownBits32::add(KnownBits32::shl_const(child(ins.args[0]), c), child(ins.args[2]));
        break;
    case Op::IAddLshl:
        if (k32(ins.args[2], c))
            r = KnownBits32::shl_const(KnownBits32::add(child(ins.args[0]), child(ins.args[1])), c);
        break;
    case Op::IBfeU:
        if (k32(ins.args[1], c) && k32(ins.args[2], c2))
            r = KnownBits32::bfe_const(child(ins.args[0]), c, c2, false);
        break;
    case Op::IBfeS:
        if (k32(ins.args[1], c) && k32(ins.args[2], c2))
            r = KnownBits32::bfe_const(child(ins.args[0]), c, c2, true);
        break;
    case Op::IAdd:
        r = KnownBits32::add(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IAdd3:
        r = KnownBits32::add(KnownBits32::add(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::ISub:
        r = KnownBits32::sub(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IMul:
        r = KnownBits32::mul(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IMul24U:
        r = KnownBits32::mul24u(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IMad24U:
        r = KnownBits32::add(KnownBits32::mul24u(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::IMinU:
        r = KnownBits32::umin(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IMaxU:
        r = KnownBits32::umax(child(ins.args[0]), child(ins.args[1]));
        break;
    case Op::IMin3U:
        r = KnownBits32::umin(KnownBits32::umin(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::IMax3U:
        r = KnownBits32::umax(KnownBits32::umax(child(ins.args[0]), child(ins.args[1])), child(ins.args[2]));
        break;
    case Op::IBitset0:
        if (k32(ins.args[1], c))
            r = KnownBits32::bitset0(child(ins.args[0]), c);
        break;
    case Op::IBitset1:
        if (k32(ins.args[1], c))
            r = KnownBits32::bitset1(child(ins.args[0]), c);
        break;
    case Op::IAlignBit:
        if (k32(ins.args[2], c))
            r = KnownBits32::align_bit_const(child(ins.args[0]), child(ins.args[1]), c);
        break;
    case Op::IBfRev:
        r = KnownBits32::bfrev(child(ins.args[0]));
        break;
    case Op::Extract:
        if (!m.specialized_known_bits.empty() && ins.sub == 0 && ins.args[0] && ins.args[0] < m.insts.size()) {
            const IrInst& t = m.insts[ins.args[0]];
            if (t.op == Op::IAddCarry)
                r = KnownBits32::add(child(t.args[0]), child(t.args[1]));
            else if (t.op == Op::ISubBorrow)
                r = KnownBits32::sub(child(t.args[0]), child(t.args[1]));
        }
        break;
    default:
        break;
    }
    if (!m.specialized_known_bits.empty()) {
        if (const auto it = m.specialized_known_bits.find(v); it != m.specialized_known_bits.end()) {
            const KnownBits32& sk = it->second;
            const uint32_t conflict = (r.zero & sk.one) | (r.one & sk.zero);
            r.zero = (r.zero | sk.zero) & ~conflict;
            r.one = (r.one | sk.one) & ~conflict;
        }
    }
    if ((m.passes_run & Pass_Uniformity) && ins.umax < ~0u) {
        const uint32_t lz = ins.umax ? uint32_t(std::countl_zero(ins.umax)) : 32u;
        const uint32_t hi0 = lz == 32u ? ~0u : (lz ? (~0u << (32u - lz)) : 0u);
        r.zero |= (hi0 & ~r.one);
    }
    if (kb_cache.size() < m.insts.size())
        kb_cache.resize(m.insts.size());
    KbCacheEntry& e = kb_cache[v];
    if (e.gen != kb_gen || (hi_d - lo_d) >= (e.hi_d - e.lo_d)) {
        e.val = r;
        e.gen = kb_gen;
        e.lo_d = lo_d;
        e.hi_d = hi_d;
    }
    out_lo_d = lo_d;
    out_hi_d = hi_d;
    return r;
}

KnownBits32 Folder::eval_known_bits(ValueId v, int depth) const {
    uint8_t lo_d = 0, hi_d = 8;
    return eval_known_bits_rec(v, depth, lo_d, hi_d);
}

void Folder::eval_entry_range_cached(ValueId v, uint32_t& lo, uint32_t& hi, int depth, uint8_t& out_lo_d,
                                     uint8_t& out_hi_d) const {
    lo = 0;
    hi = ~0u;
    if (depth > 16) {
        out_lo_d = 17;
        out_hi_d = 17;
        return;
    }
    if (!v || v >= m.insts.size()) {
        out_lo_d = 0;
        out_hi_d = 16;
        return;
    }
    uint32_t c = 0;
    if (m.is_const32(v, c)) {
        lo = hi = c;
        out_lo_d = 0;
        out_hi_d = 16;
        return;
    }
    const IrInst& ins = m.insts[v];
    if (ins.ty != Ty::U32) {
        out_lo_d = 0;
        out_hi_d = 16;
        return;
    }
    if (v < er_cache.size()) {
        const ErCacheEntry& e = er_cache[v];
        if (e.gen == er_gen && depth >= e.lo_d && depth <= e.hi_d) {
            lo = e.lo;
            hi = e.hi;
            out_lo_d = e.lo_d;
            out_hi_d = e.hi_d;
            return;
        }
    }
    uint8_t lo_d = 0;
    uint8_t hi_d = 16;
    auto child = [&](ValueId cv, uint32_t& clo_v, uint32_t& chi_v) {
        uint8_t clo = 0, chi = 16;
        eval_entry_range_cached(cv, clo_v, chi_v, depth + 1, clo, chi);
        const uint8_t plo = clo > 0 ? uint8_t(clo - 1) : 0;
        const uint8_t phi = chi > 0 ? uint8_t(chi - 1) : 0;
        if (plo > lo_d)
            lo_d = plo;
        if (phi < hi_d)
            hi_d = phi;
    };
    switch (ins.op) {
    case Op::Entry: {
        const EntryKind ek = entry_kind(ins.imm);
        const uint32_t idx = entry_index(ins.imm);
        if (ek == EntryKind::ThreadId && idx < 3 && m.group[idx] > 0) {
            lo = 0;
            hi = m.group[idx] - 1u;
        } else if (ek == EntryKind::LaneId) {
            lo = 0;
            hi = uint32_t(m.wave - 1);
        } else if (ek == EntryKind::WaveId) {
            const uint32_t thr = std::max(1u, m.group[0] * m.group[1] * m.group[2]);
            lo = 0;
            hi = (thr - 1u) / uint32_t(m.wave);
        }
        break;
    }
    case Op::Copy:
    case Op::Bitcast:
        child(ins.args[0], lo, hi);
        break;
    case Op::Phi:
        break;
    case Op::Select:
    case Op::LaneSelect: {
        uint32_t a0, a1, b0, b1;
        child(ins.args[1], a0, a1);
        child(ins.args[2], b0, b1);
        lo = std::min(a0, b0);
        hi = std::max(a1, b1);
        break;
    }
    case Op::IAnd: {
        uint32_t a0, a1, b0, b1;
        child(ins.args[0], a0, a1);
        child(ins.args[1], b0, b1);
        lo = 0;
        hi = std::min(a1, b1);
        break;
    }
    case Op::ILShr: {
        uint32_t a0, a1, sh = 0;
        child(ins.args[0], a0, a1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            lo = a0 >> sh;
            hi = a1 >> sh;
        } else {
            lo = 0;
            hi = a1;
        }
        break;
    }
    case Op::IShl: {
        uint32_t a0, a1, sh = 0;
        child(ins.args[0], a0, a1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            if ((uint64_t(a1) << sh) <= 0xffffffffull) {
                lo = a0 << sh;
                hi = a1 << sh;
            }
        }
        break;
    }
    case Op::IAdd: {
        uint32_t a0, a1, b0, b1;
        child(ins.args[0], a0, a1);
        child(ins.args[1], b0, b1);
        if (uint64_t(a1) + uint64_t(b1) <= 0xffffffffull) {
            lo = a0 + b0;
            hi = a1 + b1;
        }
        break;
    }
    case Op::ILshlAdd: {
        uint32_t a0, a1, c0, c1, sh = 0;
        child(ins.args[0], a0, a1);
        child(ins.args[2], c0, c1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            const uint64_t mx = (uint64_t(a1) << sh) + uint64_t(c1);
            if (mx <= 0xffffffffull) {
                lo = (a0 << sh) + c0;
                hi = uint32_t(mx);
            }
        }
        break;
    }
    case Op::IAddLshl: {
        uint32_t a0, a1, b0, b1, sh = 0;
        child(ins.args[0], a0, a1);
        child(ins.args[1], b0, b1);
        if (m.is_const32(ins.args[2], sh)) {
            sh &= 31u;
            const uint64_t s = uint64_t(a1) + uint64_t(b1);
            if (s <= 0xffffffffull && (s << sh) <= 0xffffffffull) {
                lo = (a0 + b0) << sh;
                hi = uint32_t(s << sh);
            }
        }
        break;
    }
    case Op::IAndOr: {
        uint32_t a0, a1, b0, b1, c0, c1;
        child(ins.args[0], a0, a1);
        child(ins.args[1], b0, b1);
        child(ins.args[2], c0, c1);
        const uint32_t ah = std::min(a1, b1);
        if (uint64_t(ah) + uint64_t(c1) <= 0xffffffffull) {
            lo = c0;
            hi = ah + c1;
        }
        break;
    }
    default:
        break;
    }
    if (er_cache.size() < m.insts.size())
        er_cache.resize(m.insts.size());
    ErCacheEntry& e = er_cache[v];
    if (e.gen != er_gen || (hi_d - lo_d) >= (e.hi_d - e.lo_d)) {
        e.lo = lo;
        e.hi = hi;
        e.gen = er_gen;
        e.lo_d = lo_d;
        e.hi_d = hi_d;
    }
    out_lo_d = lo_d;
    out_hi_d = hi_d;
}

void Folder::eval_entry_range(ValueId v, uint32_t& lo, uint32_t& hi, BlockId subst_hdr, BlockId subst_pre,
                              int depth) const {
    if (subst_hdr == ~0u) {
        uint8_t lo_d = 0, hi_d = 16;
        eval_entry_range_cached(v, lo, hi, depth, lo_d, hi_d);
        return;
    }
    lo = 0;
    hi = ~0u;
    if (!v || v >= m.insts.size() || depth > 16)
        return;
    uint32_t c = 0;
    if (m.is_const32(v, c)) {
        lo = hi = c;
        return;
    }
    const IrInst& ins = m.insts[v];
    if (ins.ty != Ty::U32)
        return;
    switch (ins.op) {
    case Op::Entry: {
        const EntryKind ek = entry_kind(ins.imm);
        const uint32_t idx = entry_index(ins.imm);
        if (ek == EntryKind::ThreadId && idx < 3 && m.group[idx] > 0) {
            lo = 0;
            hi = m.group[idx] - 1u;
        } else if (ek == EntryKind::LaneId) {
            lo = 0;
            hi = uint32_t(m.wave - 1);
        } else if (ek == EntryKind::WaveId) {
            const uint32_t thr = std::max(1u, m.group[0] * m.group[1] * m.group[2]);
            lo = 0;
            hi = (thr - 1u) / uint32_t(m.wave);
        }
        return;
    }
    case Op::Copy:
    case Op::Bitcast:
        eval_entry_range(ins.args[0], lo, hi, subst_hdr, subst_pre, depth + 1);
        return;
    case Op::Phi:
        if (ins.block == subst_hdr) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                if (ins.extra[k + 1] == subst_pre) {
                    eval_entry_range(ins.extra[k], lo, hi, ~0u, ~0u, depth + 1);
                    return;
                }
            }
        }
        return;
    case Op::Select:
    case Op::LaneSelect: {
        uint32_t a0, a1, b0, b1;
        eval_entry_range(ins.args[1], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[2], b0, b1, subst_hdr, subst_pre, depth + 1);
        lo = std::min(a0, b0);
        hi = std::max(a1, b1);
        return;
    }
    case Op::IAnd: {
        uint32_t a0, a1, b0, b1;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[1], b0, b1, subst_hdr, subst_pre, depth + 1);
        lo = 0;
        hi = std::min(a1, b1);
        return;
    }
    case Op::ILShr: {
        uint32_t a0, a1, sh = 0;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            lo = a0 >> sh;
            hi = a1 >> sh;
        } else {
            lo = 0;
            hi = a1;
        }
        return;
    }
    case Op::IShl: {
        uint32_t a0, a1, sh = 0;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            if ((uint64_t(a1) << sh) <= 0xffffffffull) {
                lo = a0 << sh;
                hi = a1 << sh;
            }
        }
        return;
    }
    case Op::IAdd: {
        uint32_t a0, a1, b0, b1;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[1], b0, b1, subst_hdr, subst_pre, depth + 1);
        if (uint64_t(a1) + uint64_t(b1) <= 0xffffffffull) {
            lo = a0 + b0;
            hi = a1 + b1;
        }
        return;
    }
    case Op::ILshlAdd: {
        uint32_t a0, a1, c0, c1, sh = 0;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[2], c0, c1, subst_hdr, subst_pre, depth + 1);
        if (m.is_const32(ins.args[1], sh)) {
            sh &= 31u;
            const uint64_t mx = (uint64_t(a1) << sh) + uint64_t(c1);
            if (mx <= 0xffffffffull) {
                lo = (a0 << sh) + c0;
                hi = uint32_t(mx);
            }
        }
        return;
    }
    case Op::IAddLshl: {
        uint32_t a0, a1, b0, b1, sh = 0;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[1], b0, b1, subst_hdr, subst_pre, depth + 1);
        if (m.is_const32(ins.args[2], sh)) {
            sh &= 31u;
            const uint64_t s = uint64_t(a1) + uint64_t(b1);
            if (s <= 0xffffffffull && (s << sh) <= 0xffffffffull) {
                lo = (a0 + b0) << sh;
                hi = uint32_t(s << sh);
            }
        }
        return;
    }
    case Op::IAndOr: {
        uint32_t a0, a1, b0, b1, c0, c1;
        eval_entry_range(ins.args[0], a0, a1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[1], b0, b1, subst_hdr, subst_pre, depth + 1);
        eval_entry_range(ins.args[2], c0, c1, subst_hdr, subst_pre, depth + 1);
        const uint32_t ah = std::min(a1, b1);
        if (uint64_t(ah) + uint64_t(c1) <= 0xffffffffull) {
            lo = c0;
            hi = ah + c1;
        }
        return;
    }
    default:
        return;
    }
}

bool Folder::fold_icmp_range(uint32_t sub, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, bool& res) {
    if (a0 > a1 || b0 > b1)
        return false;
    const bool sgn = (sub & 0x10u) != 0;
    if (sgn && (a1 > 0x7fffffffu || b1 > 0x7fffffffu))
        return false;
    switch (CmpPred(sub & 0xfu)) {
    case CmpPred::LT:
        if (a1 < b0) {
            res = true;
            return true;
        }
        if (a0 >= b1) {
            res = false;
            return true;
        }
        return false;
    case CmpPred::LE:
        if (a1 <= b0) {
            res = true;
            return true;
        }
        if (a0 > b1) {
            res = false;
            return true;
        }
        return false;
    case CmpPred::GT:
        if (a0 > b1) {
            res = true;
            return true;
        }
        if (a1 <= b0) {
            res = false;
            return true;
        }
        return false;
    case CmpPred::GE:
        if (a0 >= b1) {
            res = true;
            return true;
        }
        if (a1 < b0) {
            res = false;
            return true;
        }
        return false;
    case CmpPred::EQ:
        if (a1 < b0 || b1 < a0) {
            res = false;
            return true;
        }
        return false;
    case CmpPred::NE:
        if (a1 < b0 || b1 < a0) {
            res = true;
            return true;
        }
        return false;
    default:
        return false;
    }
}

bool Folder::fold_dead_backedges(const Cfg& g) {
    if (!entry_ranges_valid)
        return false;
    bool changed = false;
    const size_t nb = m.blocks.size();
    auto strip_copy = [&](ValueId v) -> ValueId {
        for (int d = 0; d < 8 && v && v < m.insts.size() && m.insts[v].op == Op::Copy; d++)
            v = m.insts[v].args[0];
        return v;
    };
    auto phi_in = [&](ValueId pid, BlockId pred) -> ValueId {
        if (!pid || pid >= m.insts.size() || m.insts[pid].op != Op::Phi)
            return 0;
        const auto& ex = m.insts[pid].extra;
        for (size_t k = 0; k + 1 < ex.size(); k += 2)
            if (ex[k + 1] == pred)
                return strip_copy(ex[k]);
        return 0;
    };
    for (BlockId H : m.rpo) {
        if (H >= nb || H >= g.blocks.size() || m.blocks[H].dead || !g.blocks[H].header)
            continue;
        BlockId pre = ~0u, latch = ~0u;
        uint32_t n_pre = 0, n_back = 0;
        for (BlockId pr : m.blocks[H].preds) {
            if (pr >= nb || m.blocks[pr].dead)
                continue;
            if (g.is_back(pr, H)) {
                latch = pr;
                n_back++;
            } else {
                pre = pr;
                n_pre++;
            }
        }
        if (n_pre != 1 || n_back != 1)
            continue;
        BlockId b_br = ~0u;
        BlockId back_target = ~0u;
        const IrBlock& LB = m.blocks[latch];
        if (LB.term && m.insts[LB.term].op == Op::CondBranch &&
            (cbranch_taken(m.insts[LB.term].imm) == H || cbranch_fall(m.insts[LB.term].imm) == H)) {
            b_br = latch;
            back_target = H;
        } else if (LB.preds.size() == 1 && LB.succs.size() == 1 && LB.succs[0] == H && LB.phis.empty()) {
            const BlockId p = LB.preds[0];
            if (p < nb && !m.blocks[p].dead && m.blocks[p].term && m.insts[m.blocks[p].term].op == Op::CondBranch) {
                b_br = p;
                back_target = latch;
            }
        }
        if (b_br == ~0u || !g.dominates(H, b_br))
            continue;
        IrInst& tm = m.insts[m.blocks[b_br].term];
        const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
        bool back_on_true = false;
        if (tk == back_target && fl != back_target)
            back_on_true = true;
        else if (fl == back_target && tk != back_target)
            back_on_true = false;
        else
            continue;
        ValueId cnd = strip_copy(tm.args[0]);
        bool inv = false;
        if (cnd && m.insts[cnd].op == Op::LNot) {
            cnd = strip_copy(m.insts[cnd].args[0]);
            inv = true;
        }
        // Must take back-edge iff MaskAny(M_next) != 0.
        if (!cnd || m.insts[cnd].op != Op::MaskAny || (back_on_true == inv))
            continue;
        const ValueId m_next = strip_copy(m.insts[cnd].args[0]);
        if (!m_next || m.insts[m_next].op != Op::MaskAndN2)
            continue;
        const ValueId m_hdr = strip_copy(m.insts[m_next].args[0]);
        const ValueId clr_m = strip_copy(m.insts[m_next].args[1]);
        if (!m_hdr || m.insts[m_hdr].op != Op::Phi || m.insts[m_hdr].block != H)
            continue;
        if (phi_in(m_hdr, latch) != m_next)
            continue;
        const ValueId m_pre = phi_in(m_hdr, pre);
        if (!m_pre || !clr_m || m.insts[clr_m].op != Op::MaskFromLane)
            continue;
        const ValueId clr_b1 = strip_copy(m.insts[clr_m].args[0]);
        auto eval_exit_icmp = [&](ValueId cmp_id) -> bool {
            cmp_id = strip_copy(cmp_id);
            if (!cmp_id || m.insts[cmp_id].op != Op::ICmp)
                return false;
            const IrInst& ci = m.insts[cmp_id];
            uint32_t l0 = 0, h0 = ~0u, l1 = 0, h1 = ~0u;
            eval_entry_range(ci.args[0], l0, h0, H, pre);
            eval_entry_range(ci.args[1], l1, h1, H, pre);
            bool res = false;
            return fold_icmp_range(ci.sub, l0, h0, l1, h1, res) && res;
        };
        auto exec_covers_m_pre = [&](ValueId eb) -> bool {
            eb = strip_copy(eb);
            bool cb = false;
            if (m.is_const_bool(eb, cb) && cb)
                return true;
            if (eb && m.insts[eb].op == Op::Phi && m.insts[eb].block == H)
                eb = phi_in(eb, pre);
            if (m.is_const_bool(eb, cb) && cb)
                return true;
            if (m.insts[m_pre].op == Op::MaskFromLane && strip_copy(m.insts[m_pre].args[0]) == eb)
                return true;
            if (m.insts[eb].op == Op::MaskLaneBit && strip_copy(m.insts[eb].args[0]) == m_pre)
                return true;
            return false;
        };
        bool dead_back = eval_exit_icmp(clr_b1);
        if (!dead_back && clr_b1 && m.insts[clr_b1].op == Op::LAnd) {
            const ValueId x0 = m.insts[clr_b1].args[0], x1 = m.insts[clr_b1].args[1];
            dead_back = (exec_covers_m_pre(x0) && eval_exit_icmp(x1)) || (exec_covers_m_pre(x1) && eval_exit_icmp(x0));
        }
        if (!dead_back)
            continue;
        tm.args[0] = m.cbool(back_on_true ? false : true);
        counts[K_mask]++;
        changed = true;
    }
    return changed;
}

} // namespace xlat::ir::fold_detail
