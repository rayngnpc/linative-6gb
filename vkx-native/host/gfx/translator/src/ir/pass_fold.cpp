// Unit P1: constant folding, algebraic simplification and dead-code removal over the lifted form (src/ir/pass.h).
//
// Every fold is made only when its condition holds in the form itself; what cannot be proven is left as it is, the
// slow form being always correct. A folded value is the value the writer would compute for the same operands
// (spv_int.cpp, spv_float.cpp, spv_emit_core.cpp), so folding never changes a result's bits. Folds replace a pure
// value by another value of the same type (or rewrite a pure instruction in place); instructions with side effects
// keep their place and their exec operands, and only have their operands canonicalised.
//
// The pass keeps ValueIds stable (replaced and unused instructions are marked IF_Dead) and folds to a fixed point in
// at most 16 rounds: over the corpus a second run changes nothing (idempotent there); a form that needed more rounds
// would be left correct and less folded.
// DebugOptions::fold_stats (1) emits one line per program via DebugOptions::trace: the folds made, by kind, and the
// operations left with all-constant operands (what a further fold could take).
#include "ir_eval.h"
#include "ir_pred.h"
#include "known_bits.h"
#include "pass_fold_internal.h"
#include "pass_origins.h"
#include "spv_mem_impl.h"
#include "trace.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <unordered_set>

namespace xlat::ir {

using namespace fold_detail;

namespace fold_detail {

bool Folder::fold(ValueId id) {
    const IrInst ins = m.insts[id]; // a copy: constants appended below may move the vector
    const Op op = ins.op;
    const ValueId a0 = ins.args[0], a1 = ins.args[1], a2 = ins.args[2];
    uint32_t x = 0, y = 0;
    uint64_t x64 = 0, y64 = 0;
    bool b = false, all = false;
    switch (op) {
    case Op::Phi: { // every incoming value the same (or the Phi itself): that value, which dominates every pred
        ValueId same = 0;
        for (size_t k = 0; k < ins.extra.size(); k += 2) {
            const ValueId v = ins.extra[k];
            if (v == id || v == same)
                continue;
            if (same)
                return false;
            same = v;
        }
        return same && replace(id, same, K_phi);
    }
    case Op::Copy:
        return replace(id, a0, K_copy);
    case Op::Bitcast: {
        const IrInst& s = m.insts[a0];
        if (s.ty == ins.ty)
            return replace(id, a0, K_bitcast);
        if (s.op == Op::Bitcast) { // Bitcast(Bitcast(v)): one cast from v
            const ValueId v = s.args[0];
            if (m.insts[v].ty == ins.ty)
                return replace(id, v, K_bitcast);
            m.insts[id].args[0] = v;
            counts[K_bitcast]++;
            return true;
        }
        // Not a signalling NaN as an F32 constant: the RTX 5080 quiets one held in a float OpConstant, while it keeps
        // the bits of an OpBitcast of an integer constant (tests/vk_float_bits.cpp).
        if (k32(a0, x) && (ins.ty == Ty::U32 || (ins.ty == Ty::F32 && !is_snan32(x))))
            return replace(id, m.c32(x, ins.ty), K_bitcast);
        if (ins.ty == Ty::U64 && k64(a0, x64))
            return replace(id, m.c64(x64, Ty::U64), K_bitcast);
        return false;
    }
    case Op::Lo32:
    case Op::Hi32:
        if (m.insts[a0].op == Op::Pack64)
            return replace(id, m.insts[a0].args[op == Op::Lo32 ? 0 : 1], K_pack);
        if (k64(a0, x64))
            return replace(id, m.c32(uint32_t(op == Op::Lo32 ? x64 : x64 >> 32)), K_pack);
        return false;
    case Op::Pack64: {
        if (k32(a0, x) && k32(a1, y))
            return replace(id, m.c64(uint64_t(x) | uint64_t(y) << 32), K_pack);
        const IrInst& lo = m.insts[a0];
        const IrInst& hi = m.insts[a1];
        if (lo.op == Op::Lo32 && hi.op == Op::Hi32 && lo.args[0] == hi.args[0] && m.insts[lo.args[0]].ty == Ty::U64)
            return replace(id, lo.args[0], K_pack);
        return false;
    }
    case Op::Addr48SignExt:
        if (k32(a0, x) && k32(a1, y))
            return replace(id, m.c64(uint64_t(int64_t((uint64_t(x) | uint64_t(y) << 32) << 16) >> 16)), K_pack);
        return false;
    case Op::Select:
    case Op::LaneSelect: {
        if (kb(a0, b))
            return replace(id, b ? a1 : a2, K_select);
        if (a1 == a2)
            return replace(id, a1, K_select);
        // Normalize Select(LNot(c), a, b) -> Select(c, b, a) (kept off LaneSelect so downstream passes
        // that match LaneSelect(exec, new_val, old_val) keep the active-lane predicate on args[0]).
        if (op == Op::Select && m.insts[a0].op == Op::LNot) {
            IrInst& w = m.insts[id];
            w.args[0] = m.insts[a0].args[0];
            w.args[1] = a2;
            w.args[2] = a1;
            counts[K_select]++;
            return true;
        }
        // Nested Select / LaneSelect simplification (pure mux algebra; exact for all types and bit patterns).
        // Keep off Op::LaneSelect (and LaneSelect-inside-Select) while live Op::BvhIntersect awaits pass_rayquery.
        if (op == Op::Select || !preserve_lane_select) {
            const bool allow_ls = !preserve_lane_select;
            const IrInst& t = m.insts[a1];
            if (t.op == Op::Select || (allow_ls && t.op == Op::LaneSelect)) {
                if (b1_implies(a0, t.args[0])) {
                    m.insts[id].args[1] = t.args[1];
                    counts[K_select]++;
                    return true;
                }
                if (allow_ls ? b1_disjoint_fold(m, a0, t.args[0])
                             : (m.insts[t.args[0]].op == Op::LNot && b1_implies(a0, m.insts[t.args[0]].args[0]))) {
                    m.insts[id].args[1] = t.args[2];
                    counts[K_select]++;
                    return true;
                }
                if (t.args[2] == a2 && b1_implies(t.args[0], a0) &&
                    (op == Op::Select || (t.op == Op::LaneSelect && t.block == ins.block)))
                    return replace(id, a1, K_select);
                if (t.args[1] == a2 && b1_covers_fold(m, a0, t.args[0]) &&
                    (op == Op::Select || (t.op == Op::LaneSelect && t.block == ins.block)))
                    return replace(id, a1, K_select);
            }
            const IrInst& f = m.insts[a2];
            if (f.op == Op::Select || (allow_ls && f.op == Op::LaneSelect)) {
                // For Op::LaneSelect, never skip past `a2` across blocks, through an Op::Select, or via a
                // covering-predicate drop of `f.args[2]`: LaneForm::masked_to / pass_lockstep peel
                // LaneSelect.args[2] structurally to match a join Phi's pre-branch value `vb`.
                const bool same_blk_ls = (op == Op::LaneSelect && f.op == Op::LaneSelect && f.block == ins.block);
                if ((op == Op::Select || same_blk_ls) && b1_implies(f.args[0], a0)) {
                    m.insts[id].args[2] = f.args[2];
                    counts[K_select]++;
                    return true;
                }
                if (f.args[1] == a1 && b1_implies(a0, f.args[0]) && (op == Op::Select || same_blk_ls))
                    return replace(id, a2, K_select);
                if (f.args[2] == a1 && b1_disjoint_fold(m, a0, f.args[0]) && (op == Op::Select || same_blk_ls))
                    return replace(id, a2, K_select);
                if (op == Op::Select &&
                    (allow_ls ? b1_covers_fold(m, a0, f.args[0])
                              : (m.insts[f.args[0]].op == Op::LNot && b1_implies(m.insts[f.args[0]].args[0], a0)))) {
                    m.insts[id].args[2] = f.args[1];
                    counts[K_select]++;
                    return true;
                }
            }
        }
        if (ins.ty == Ty::B1) {
            bool t = false, f = false;
            if (kb(a1, t) && kb(a2, f)) { // t != f here
                if (t)
                    return replace(id, a0, K_select);
                IrInst& w = m.insts[id];
                w.op = Op::LNot, w.args[1] = w.args[2] = 0;
                counts[K_select]++;
                return true;
            }
        }
        return false;
    }
    case Op::LNot: {
        if (kb(a0, b))
            return replace(id, m.cbool(!b), K_logic);
        const IrInst s = m.insts[a0];
        if (s.op == Op::LNot)
            return replace(id, s.args[0], K_logic);
        return false;
    }
    case Op::LAnd:
    case Op::LOr: {
        const bool is_and = op == Op::LAnd;
        if (a0 == a1)
            return replace(id, a0, K_logic);
        for (int k = 0; k < 2; k++)
            if (kb(ins.args[k], b))
                return replace(id, b == is_and ? ins.args[1 - k] : ins.args[k], K_logic);
        // Complement, absorption, and idempotent chain laws:
        //   x & !x = 0, x | !x = 1; x & (x | y) = x, x | (x & y) = x; x & (x & y) = x & y.
        const Op other_op = is_and ? Op::LOr : Op::LAnd;
        for (int k = 0; k < 2; k++) {
            const ValueId ak = ins.args[k], other = ins.args[1 - k];
            const IrInst& ik = m.insts[ak];
            if (ik.op == Op::LNot && ik.args[0] == other)
                return replace(id, m.cbool(!is_and), K_logic);
            if (ik.op == other_op && (ik.args[0] == other || ik.args[1] == other))
                return replace(id, other, K_logic);
            if (ik.op == op && (ik.args[0] == other || ik.args[1] == other))
                return replace(id, ak, K_logic);
            if (ik.op == op && ((m.insts[ik.args[0]].op == Op::LNot && m.insts[ik.args[0]].args[0] == other) ||
                                (m.insts[ik.args[1]].op == Op::LNot && m.insts[ik.args[1]].args[0] == other)))
                return replace(id, m.cbool(!is_and), K_logic);
        }
        if (is_and) {
            // Exact universal tautology in every wave mode: LAnd(MaskAny(M), b) === b whenever b => lane_bit(M)
            // (if b is true on this lane, this lane's bit of M is 1, so MaskAny(M) is necessarily true).
            auto id_resolve = [](ValueId v) { return v; };
            for (int k = 0; k < 2; k++) {
                const ValueId ak = ins.args[k], other = ins.args[1 - k];
                if (m.insts[ak].op == Op::MaskAny && b1_implies_mask_bit(m, other, m.insts[ak].args[0], id_resolve))
                    return replace(id, other, K_logic);
            }
        }
        return false;
    }
    case Op::LXor:
        if (a0 == a1)
            return replace(id, m.cbool(false), K_logic);
        for (int k = 0; k < 2; k++)
            if (kb(ins.args[k], b) && !b)
                return replace(id, ins.args[1 - k], K_logic);
        if (kb(a0, b) && kb(a1, all))
            return replace(id, m.cbool(b != all), K_logic);
        return false;
    case Op::Extract: {
        // An integer carry tuple of constants (the writer's tuple elements, spv_int.cpp)
        const IrInst& t = m.insts[a0];
        uint32_t p = 0, q = 0, c = 0;
        if (!k32(t.args[0], p) || !k32(t.args[1], q))
            return false;
        uint32_t r = 0;
        bool flag = false;
        if (t.op == Op::IAddCarry) {
            r = p + q;
            flag = t.sub == 0 ? r < p : ((r ^ p) & (r ^ q) & 0x80000000u) != 0;
        } else if (t.op == Op::ISubBorrow) {
            r = p - q;
            flag = t.sub == 0 ? p < q : ((p ^ q) & (p ^ r) & 0x80000000u) != 0;
        } else if ((t.op == Op::IAddCoCi || t.op == Op::ISubCoCi) && kb(t.args[2], b)) {
            c = b ? 1u : 0u;
            if (t.op == Op::IAddCoCi) {
                const uint32_t s1 = p + q;
                r = s1 + c;
                flag = s1 < p || r < s1;
            } else {
                const uint32_t d1 = p - q;
                r = d1 - c;
                flag = p < q || d1 < c;
            }
        } else {
            return false;
        }
        if (ins.sub == 0 && ins.ty == Ty::U32)
            return replace(id, m.c32(r), K_int);
        if (ins.sub == 1 && ins.ty == Ty::B1)
            return replace(id, m.cbool(flag), K_int);
        return false;
    }
    case Op::ICmp: {
        if (k32(a0, x) && k32(a1, y))
            return replace(id, m.cbool(eval_icmp(ins.sub, x, y, false)), K_int);
        const CmpPred p = CmpPred(ins.sub & 0xfu);
        if (a0 == a1 && p != CmpPred::F && p != CmpPred::T)
            return replace(id, m.cbool((uint8_t(p) & uint8_t(CmpPred::EQ)) != 0), K_int);
        if (entry_ranges_valid) {
            uint32_t l0 = 0, h0 = ~0u, l1 = 0, h1 = ~0u;
            eval_entry_range(a0, l0, h0);
            eval_entry_range(a1, l1, h1);
            bool res = false;
            if (fold_icmp_range(ins.sub, l0, h0, l1, h1, res))
                return replace(id, m.cbool(res), K_int);
        }
        {
            const KnownBits32 kb0 = eval_known_bits(a0);
            const KnownBits32 kb1 = eval_known_bits(a1);
            if (!kb0.conflict() && !kb1.conflict()) {
                if ((p == CmpPred::EQ || p == CmpPred::NE) && ((kb0.one & kb1.zero) || (kb0.zero & kb1.one)))
                    return replace(id, m.cbool(p == CmpPred::NE), K_int);
                uint32_t l0 = kb0.one, h0 = ~kb0.zero, l1 = kb1.one, h1 = ~kb1.zero;
                if (m.passes_run & Pass_Uniformity) {
                    if (m.insts[a0].umin <= m.insts[a0].umax) {
                        l0 = std::max(l0, m.insts[a0].umin);
                        h0 = std::min(h0, m.insts[a0].umax);
                    }
                    if (m.insts[a1].umin <= m.insts[a1].umax) {
                        l1 = std::max(l1, m.insts[a1].umin);
                        h1 = std::min(h1, m.insts[a1].umax);
                    }
                }
                bool res = false;
                if (fold_icmp_range(ins.sub, l0, h0, l1, h1, res))
                    return replace(id, m.cbool(res), K_int);
                // Exact two's-complement signed comparison bounds from KnownBits32 (e.g. sign-bit `(int)x < 0`).
                if (!m.specialized_known_bits.empty() && (ins.sub & 0x10u) != 0u) {
                    auto smin = [](KnownBits32 kb) -> int32_t {
                        return int32_t(((kb.zero & 0x80000000u) ? 0u : 0x80000000u) | (kb.one & 0x7fffffffu));
                    };
                    auto smax = [](KnownBits32 kb) -> int32_t {
                        return int32_t((kb.one & 0x80000000u) | (~kb.zero & 0x7fffffffu));
                    };
                    const int32_t s0_lo = smin(kb0), s0_hi = smax(kb0);
                    const int32_t s1_lo = smin(kb1), s1_hi = smax(kb1);
                    if (p == CmpPred::LT) {
                        if (s0_hi < s1_lo)
                            return replace(id, m.cbool(true), K_int);
                        if (s0_lo >= s1_hi)
                            return replace(id, m.cbool(false), K_int);
                    } else if (p == CmpPred::LE) {
                        if (s0_hi <= s1_lo)
                            return replace(id, m.cbool(true), K_int);
                        if (s0_lo > s1_hi)
                            return replace(id, m.cbool(false), K_int);
                    } else if (p == CmpPred::GT) {
                        if (s0_lo > s1_hi)
                            return replace(id, m.cbool(true), K_int);
                        if (s0_hi <= s1_lo)
                            return replace(id, m.cbool(false), K_int);
                    } else if (p == CmpPred::GE) {
                        if (s0_lo >= s1_hi)
                            return replace(id, m.cbool(true), K_int);
                        if (s0_hi < s1_lo)
                            return replace(id, m.cbool(false), K_int);
                    }
                }
            }
        }
        {
            // ICmp(Select(c, k1, k2), k3) -> ConstBool / c / LNot(c).
            auto try_sel_cmp = [&](ValueId sv, ValueId kv, bool sel_on_lhs) -> bool {
                uint32_t k3 = 0, k1 = 0, k2 = 0;
                if (!k32(kv, k3))
                    return false;
                const IrInst s = m.insts[sv];
                if (s.op != Op::Select || !s.args[0] || !k32(s.args[1], k1) || !k32(s.args[2], k2))
                    return false;
                const bool rt = sel_on_lhs ? eval_icmp(ins.sub, k1, k3, false) : eval_icmp(ins.sub, k3, k1, false);
                const bool rf = sel_on_lhs ? eval_icmp(ins.sub, k2, k3, false) : eval_icmp(ins.sub, k3, k2, false);
                if (rt == rf)
                    return replace(id, m.cbool(rt), K_int);
                if (rt)
                    return replace(id, s.args[0], K_int);
                IrInst& w = m.insts[id];
                w.op = Op::LNot;
                w.args[0] = s.args[0];
                w.args[1] = w.args[2] = w.args[3] = 0;
                w.sub = 0;
                counts[K_int]++;
                return true;
            };
            if (try_sel_cmp(a0, a1, true) || try_sel_cmp(a1, a0, false))
                return true;
        }
        return false;
    }
    case Op::FMulLegacy:
    case Op::FMadLegacy: {
        // Exact RDNA2 legacy zero rule: 0/denorm * anything == +0.0f (even against Inf or NaN).
        uint32_t ka = 0, kb = 0;
        const bool za = k32(a0, ka) && (ka & 0x7f800000u) == 0;
        const bool zb = k32(a1, kb) && (kb & 0x7f800000u) == 0;
        if (za || zb) {
            const ValueId pz = m.c32(0u, ins.ty);
            if (op == Op::FMulLegacy)
                return replace(id, pz, K_med3);
            IrInst& w = m.insts[id];
            w.op = Op::FAdd;
            w.args[0] = pz;
            w.args[1] = a2;
            w.args[2] = 0;
            counts[K_med3]++;
            return true;
        }
        return false;
    }
    case Op::FMed3: {
        // med3(x, k1, k2) with k1, k2 constants that are zero or normal (finite, not denormal): FClampOrd(x, lo, hi),
        // lo <= hi in the console's order (-0 < +0). A NaN x gives min3 = lo on both sides; otherwise the median of
        // three is the clamp, ties included, inputs flushed on both sides (sim/valu.py med3; spv_float.cpp).
        auto bound = [&](ValueId v, uint32_t& k) {
            if (!k32(v, k))
                return false;
            const uint32_t ex = (k >> 23) & 0xffu;
            return (k & 0x7fffffffu) == 0 || (ex != 0 && ex != 0xffu);
        };
        auto key = [](uint32_t k) { // a total order on non-NaN floats with -0 < +0
            return int64_t(k & 0x80000000u ? -int64_t(k & 0x7fffffffu) - 1 : int64_t(k));
        };
        for (int xi = 0; xi < 3; xi++) {
            const ValueId p = ins.args[(xi + 1) % 3], q = ins.args[(xi + 2) % 3];
            uint32_t kp = 0, kq = 0;
            if (!bound(p, kp) || !bound(q, kq))
                continue;
            IrInst& w = m.insts[id];
            w.op = Op::FClampOrd;
            w.args[0] = ins.args[xi];
            w.args[1] = key(kp) <= key(kq) ? p : q;
            w.args[2] = key(kp) <= key(kq) ? q : p;
            counts[K_med3]++;
            return true;
        }
        return false;
    }
    case Op::PermLaneX16: {
        // Under full MaskConst(-1) exec, every lane is active and overwritten; args[0] (old_dst) is never read.
        // Clearing args[0] to 0 breaks dead register-reuse cycles that would otherwise keep eliminated reductions
        // alive.
        bool all1 = false;
        if (!ins.extra.empty() && m.is_const_mask(ins.extra[0], all1) && all1 && !is_c32(ins.args[0], 0)) {
            const ValueId z = m.c32(0);
            m.insts[id].args[0] = z;
            counts[K_int_ident]++;
            return true;
        }
        return false;
    }
    case Op::ICmp64: {
        if (k64(a0, x64) && k64(a1, y64))
            return replace(id, m.cbool(eval_icmp(ins.sub, x64, y64, true)), K_int);
        const CmpPred p = CmpPred(ins.sub & 0xfu);
        if (a0 == a1 && p != CmpPred::F && p != CmpPred::T)
            return replace(id, m.cbool((uint8_t(p) & uint8_t(CmpPred::EQ)) != 0), K_int);
        return false;
    }
    case Op::FClass: {
        // Exact IEEE 754 bit classification (spv_float.cpp: denormals are NOT flushed).
        uint32_t a = 0, mask = 0;
        if (k32(ins.args[0], a) && k32(ins.args[1], mask)) {
            const uint32_t neg = a >> 31;
            const uint32_t e = (a >> 23) & 0xffu;
            const uint32_t mant = a & 0x7fffffu;
            uint32_t k = 0;
            if (e == 0xffu)
                k = mant == 0 ? (neg ? 2u : 9u) : ((mant & 0x400000u) ? 1u : 0u);
            else if (e == 0)
                k = mant == 0 ? (neg ? 5u : 6u) : (neg ? 4u : 7u);
            else
                k = neg ? 3u : 8u;
            return replace(id, m.cbool(((mask >> k) & 1u) != 0), K_int);
        }
        return false;
    }
    case Op::CvtF32F16: {
        uint32_t k = 0;
        if (k32(a0, k)) {
            uint16_t h = uint16_t((f16_opsel(ins.imm) & 1u) ? (k >> 16) : (k & 0xffffu));
            if (f16_abs(ins.imm) & 1u)
                h &= 0x7fffu;
            if (f16_neg(ins.imm) & 1u)
                h ^= 0x8000u;
            if ((h & 0x7fffu) <= 0x7c00u)
                return replace(id, m.c32(f16_to_f32_bits_const(h), ins.ty), K_med3);
        }
        return false;
    }
    case Op::FAbs: {
        uint32_t k = 0;
        if (k32(a0, k))
            return replace(id, m.c32(k & 0x7fffffffu, ins.ty), K_med3);
        if (a0 && a0 < m.insts.size()) {
            const IrInst& s = m.insts[a0];
            if (s.op == Op::FAbs)
                return replace(id, a0, K_med3);
            if (s.op == Op::FNeg && s.args[0]) {
                m.insts[id].args[0] = s.args[0];
                return true;
            }
        }
        return false;
    }
    case Op::FNeg: {
        uint32_t k = 0;
        if (k32(a0, k))
            return replace(id, m.c32(k ^ 0x80000000u, ins.ty), K_med3);
        if (a0 && a0 < m.insts.size() && m.insts[a0].op == Op::FNeg && m.insts[a0].args[0])
            return replace(id, m.insts[a0].args[0], K_med3);
        return false;
    }
    case Op::FClamp01: {
        // FClamp01(FMax(x, +0.0f)) === FClamp01(x), and FClamp01(FMax(x, x)) === FClamp01(FMin(x, x)) === FClamp01(x)
        // (including structurally identical sign/abs expressions like `-y` lifted twice), bit-exact for all 2^32 f32
        // patterns because FClamp01 already flushes denormals and maps NaN to +0.0f.
        const ValueId src = strip_f32_copy_bc(m, a0);
        if (src && src < m.insts.size() && (m.insts[src].op == Op::FMax || m.insts[src].op == Op::FMin)) {
            const IrInst& mx = m.insts[src];
            ValueId x_arg = 0;
            if (mx.op == Op::FMax && is_c32(mx.args[1], 0u))
                x_arg = mx.args[0];
            else if (mx.op == Op::FMax && is_c32(mx.args[0], 0u))
                x_arg = mx.args[1];
            else if (mx.args[0] == mx.args[1])
                x_arg = mx.args[0];
            else {
                const F32SignAbs sa = peel_f32_sign_abs(m, mx.args[0]), sb = peel_f32_sign_abs(m, mx.args[1]);
                if (sa.base && sa.base == sb.base && sa.has_abs == sb.has_abs && sa.has_neg == sb.has_neg)
                    x_arg = mx.args[0];
            }
            if (x_arg && m.insts[x_arg].ty == m.insts[a0].ty) {
                m.insts[id].args[0] = x_arg;
                counts[K_med3]++;
                return true;
            }
        }
        return false;
    }
    case Op::CvtUByteF32: {
        if (ins.sub != 0)
            return false;
        const IrInst& src = m.insts[a0];
        uint32_t k0 = 0, k1 = 0;
        if (src.op == Op::IAnd) {
            ValueId v = 0;
            if (k32(src.args[1], k0) && k0 == 0xffu)
                v = src.args[0];
            else if (k32(src.args[0], k0) && k0 == 0xffu)
                v = src.args[1];
            if (v && m.insts[v].ty == Ty::U32) {
                m.insts[id].args[0] = v;
                counts[K_int_ident]++;
                return true;
            }
        } else if (src.op == Op::ILShr && k32(src.args[1], k0)) {
            const uint32_t s = k0 & 31u;
            if ((s == 8u || s == 16u || s == 24u) && m.insts[src.args[0]].ty == Ty::U32) {
                m.insts[id].args[0] = src.args[0];
                m.insts[id].sub = uint8_t(s >> 3);
                counts[K_int_ident]++;
                return true;
            }
        } else if (src.op == Op::IBfeU && k32(src.args[1], k0) && k32(src.args[2], k1) && k1 == 8u) {
            const uint32_t s = k0 & 31u;
            if ((s == 0u || s == 8u || s == 16u || s == 24u) && m.insts[src.args[0]].ty == Ty::U32) {
                m.insts[id].args[0] = src.args[0];
                m.insts[id].sub = uint8_t(s >> 3);
                counts[K_int_ident]++;
                return true;
            }
        }
        return false;
    }
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FClampOrd: {
        // Exact RDNA2 min/max/clamp of all-constant non-NaN operands (spv_float.cpp: inputs denormal-flushed, -0 < +0).
        auto flush_f32 = [](uint32_t u) -> uint32_t { return (u & 0x7f800000u) == 0 ? (u & 0x80000000u) : u; };
        auto is_nan = [](uint32_t u) -> bool { return (u & 0x7fffffffu) > 0x7f800000u; };
        auto fmm = [&](uint32_t a, uint32_t b, bool mx) -> uint32_t {
            a = flush_f32(a);
            b = flush_f32(b);
            if (is_nan(a))
                return is_nan(b) ? a : b;
            if (is_nan(b))
                return a;
            const float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
            if (fa == fb)
                return mx ? (a & b) : (a | b);
            return (mx ? (fa > fb) : (fa < fb)) ? a : b;
        };
        uint32_t a = 0, b = 0, c = 0;
        if (op == Op::FMin || op == Op::FMax) {
            if (k32(ins.args[0], a) && k32(ins.args[1], b) && (!is_nan(a) || !is_nan(b)))
                return replace(id, m.c32(fmm(a, b, op == Op::FMax), ins.ty), K_med3);
        } else if (k32(ins.args[0], a) && k32(ins.args[1], b) && k32(ins.args[2], c)) {
            if (op == Op::FClampOrd) {
                if (!is_nan(b) && !is_nan(c))
                    return replace(id, m.c32(fmm(fmm(a, b, true), c, false), ins.ty), K_med3);
            } else if (!is_nan(a) && !is_nan(b) && !is_nan(c)) {
                const bool mx = op == Op::FMax3;
                return replace(id, m.c32(fmm(fmm(a, b, mx), c, mx), ins.ty), K_med3);
            }
        }
        return false;
    }
    case Op::LdsWrite:
    case Op::LdsAtomic: {
        // Predicated LDS writes/atomics only read addr/data on lanes where exec (args[3]) is true; peeling
        // Select/LaneSelect (looking through 32-bit Bitcast/Copy) guarded by an implied (or disjoint) predicate
        // exposes the exact active address/data to pass_uniformity and pass_lds. Never peel LdsRead.
        if (ins.args[3]) {
            const ValueId ex = ins.args[3];
            bool any = false;
            for (int k = 0; k < 3; k++) {
                const ValueId v = m.insts[id].args[k];
                if (!v)
                    continue;
                const Ty want_ty = m.insts[v].ty;
                ValueId cur = v;
                for (int d = 0; d < 6 && cur && cur < m.insts.size(); d++) {
                    const IrInst& ci = m.insts[cur];
                    if ((ci.op == Op::Copy || ci.op == Op::Bitcast) && ci.args[0] &&
                        (m.insts[ci.args[0]].ty == Ty::U32 || m.insts[ci.args[0]].ty == Ty::F32))
                        cur = ci.args[0];
                    else
                        break;
                }
                const IrInst& vi = m.insts[cur];
                if (vi.op != Op::Select && vi.op != Op::LaneSelect)
                    continue;
                ValueId repl = 0;
                if (vi.args[0] == ex || b1_imp_fold(m, ex, vi.args[0]))
                    repl = vi.args[1];
                else if (b1_disjoint_fold(m, ex, vi.args[0]))
                    repl = vi.args[2];
                for (int d = 0; d < 6 && repl && repl < m.insts.size() && m.insts[repl].ty != want_ty; d++) {
                    const IrInst& ri = m.insts[repl];
                    if ((ri.op == Op::Copy || ri.op == Op::Bitcast) && ri.args[0] &&
                        (m.insts[ri.args[0]].ty == Ty::U32 || m.insts[ri.args[0]].ty == Ty::F32))
                        repl = ri.args[0];
                    else
                        break;
                }
                if (repl && repl != v && m.insts[repl].ty == want_ty) {
                    m.insts[id].args[k] = repl;
                    counts[K_select]++;
                    any = true;
                }
            }
            if (any)
                return true;
        }
        return false;
    }
    default:
        break;
    }
    if (op >= Op::MaskConst && op <= Op::MaskHi)
        return fold_mask(id);
    if (op >= Op::IAdd && op <= Op::IXad)
        return fold_int(id);
    if (stats && op >= Op::FAdd && op <= Op::CvtPkU8F32) { // float folds left out: what they would take
        int nargs = 0, nconst = 0;
        for (int k = 0; k < 4 && ins.args[k]; k++, nargs++)
            nconst += m.insts[ins.args[k]].op == Op::Const32 ? 1 : 0;
        if (nargs && nconst == nargs)
            left[op_name(op)]++;
    }
    return false;
}

// Marks unused pure instructions dead: live from terminators, side effects, the lockstep regions' predicates and
// the compute shell's returned registers. Hoisted constants and launch values are left (the core materialises only
// the used ones).
uint32_t Folder::dce() {
    const size_t n = m.insts.size();
    std::vector<uint8_t> live(n, 0);
    std::vector<ValueId> work;
    auto mark = [&](ValueId v) {
        if (v && v < n && !live[v]) {
            live[v] = 1;
            work.push_back(v);
        }
    };
    uint32_t removed = 0;
    for (int iter = 0; iter < 8; iter++) {
        std::fill(live.begin(), live.end(), 0);
        work.clear();
        for (const IrBlock& B : m.blocks) {
            if (B.dead)
                continue;
            mark(B.term);
            for (ValueId v : B.body)
                if (!(m.insts[v].flags & IF_Dead) && !pure(m.insts[v].op))
                    mark(v);
        }
        for (const ShellReturnState& sr : m.shell_returns) {
            mark(sr.exec);
            mark(sr.scc);
            for (const auto& [r, v] : sr.regs)
                mark(v);
        }
        for (const LockstepRegion& r : m.regions)
            mark(r.live_var);
        while (!work.empty()) {
            const IrInst& ins = m.insts[work.back()];
            work.pop_back();
            for (ValueId a : ins.args)
                mark(a);
            const size_t step = ins.op == Op::Phi ? 2 : 1;
            for (size_t k = 0; k < ins.extra.size(); k += step)
                mark(ins.extra[k]);
        }
        for (const IrBlock& B : m.blocks) {
            if (B.dead)
                continue;
            auto sweep = [&](ValueId v) {
                IrInst& ins = m.insts[v];
                if (!live[v] && !(ins.flags & IF_Dead) && pure(ins.op)) {
                    ins.flags |= IF_Dead;
                    removed++;
                }
            };
            for (ValueId v : B.phis)
                sweep(v);
            for (ValueId v : B.body)
                sweep(v);
        }
        const uint32_t killed_sbuf = narrow_dead_sbuf_loads(m);
        removed += killed_sbuf;
        if (killed_sbuf == 0)
            break;
    }
    return removed;
}

void Folder::run(const Cfg& g, PassStats* st) {
    (void)g;
    const uint32_t live_before = stats ? live_count() : 0;
    rep.assign(m.insts.size(), 0);
    reps_dirty = false;
    bool dce_dirty = true;
    std::string origin_stats;
    uint32_t origins = 0;
    auto fold_fixpoint = [&]() -> bool {
        invalidate_eval_caches();
        bool any_changed = false;
        for (int round = 0; round < 16; round++) {
            bool changed = false;
            for (BlockId b : m.rpo) {
                if (b >= m.blocks.size() || m.blocks[b].dead)
                    continue;
                auto visit = [&](ValueId v) {
                    if (m.insts[v].flags & IF_Dead)
                        return;
                    canon(v);
                    const Op vop = m.insts[v].op;
                    if ((pure(vop) && !hoisted(vop)) || vop == Op::LdsWrite || vop == Op::LdsAtomic) {
                        while (!(v < rep.size() && rep[v]) && fold(v)) {
                            changed = true;
                            if (!(v < rep.size() && rep[v]))
                                invalidate_for_inst(m.insts[v], true);
                        }
                    }
                };
                // Indices: constants appended by a fold do not invalidate them.
                for (size_t k = 0; k < m.blocks[b].phis.size(); k++)
                    visit(m.blocks[b].phis[k]);
                for (size_t k = 0; k < m.blocks[b].body.size(); k++)
                    visit(m.blocks[b].body[k]);
                if (m.blocks[b].term)
                    canon(m.blocks[b].term);
            }
            if (!changed)
                break;
            any_changed = true;
        }
        if (any_changed)
            dce_dirty = true;
        return any_changed;
    };
    auto apply_all_reps = [&]() {
        if (!reps_dirty)
            return;
        for (size_t v = 1; v < m.insts.size(); v++)
            canon(ValueId(v));
        for (ShellReturnState& sr : m.shell_returns) {
            sr.exec = find(sr.exec);
            sr.scc = find(sr.scc);
            for (auto& [r, v] : sr.regs)
                v = find(v);
        }
        for (LockstepRegion& r : m.regions)
            r.live_var = find(r.live_var);
        for (OutlinedFn& fn : m.outlined)
            for (ValueId& rv : fn.ret_vals)
                rv = find(rv);
        for (size_t v = 1; v < rep.size(); v++)
            if (rep[v])
                m.insts[v].flags |= IF_Dead;
        reps_dirty = false;
        dce_dirty = true;
    };
    auto run_dce = [&]() -> uint32_t {
        if (!dce_dirty)
            return 0;
        dce_dirty = false;
        return dce();
    };
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) { // descriptor and address origins over the folded form, then the folds they enable; dead code
                         // first, so the origins pass counts only live users (the geometry record's mask)
            apply_all_reps();
            run_dce();
            origins = find_origins(m, opts, stats ? &origin_stats : nullptr);
            if (origins > 0)
                dce_dirty = true;
        }
        fold_fixpoint();
        if (pass == 0 && fold_dead_backedges(g)) {
            dce_dirty = true;
            fold_fixpoint();
        }
    }
    // Collapse dead inactive-lane LaneSelect/Select (iterated with folding + DCE to clean up dead old-value trees).
    uint32_t lane_collapsed = 0;
    if (m.insts.size() > 1 && !m.blocks.empty() && !m.rpo.empty()) {
        const DomInfo dom(m);
        if (g.irreducible_edges == 0) {
            for (int r = 0; r < 6; r++) {
                apply_all_reps();
                run_dce();
                const uint32_t n = fold_correlated_select_phis(dom);
                if (!n)
                    break;
                dce_dirty = true;
                apply_all_reps();
                fold_fixpoint();
            }
            apply_all_reps();
            run_dce();
            std::unordered_set<ValueId> folded_sbufs;
            if (fold_select_ladder_over_sbuf_loads(dom, folded_sbufs) > 0) {
                dce_dirty = true;
                apply_all_reps();
                fold_fixpoint();
                apply_all_reps();
                run_dce();
                // Sweep any folded non-GLC SBufferLoad whose Extracts are all dead (dce() treats loads as roots).
                std::unordered_set<ValueId> still_used;
                auto note_s = [&](ValueId v) {
                    if (folded_sbufs.count(v))
                        still_used.insert(v);
                };
                for (BlockId b : m.rpo) {
                    if (b >= m.blocks.size() || m.blocks[b].dead)
                        continue;
                    const IrBlock& B = m.blocks[b];
                    for (ValueId id : B.phis)
                        if (!(m.insts[id].flags & IF_Dead))
                            for (size_t k = 0; k + 1 < m.insts[id].extra.size(); k += 2)
                                note_s(m.insts[id].extra[k]);
                    for (ValueId id : B.body)
                        if (!(m.insts[id].flags & IF_Dead)) {
                            for (ValueId a : m.insts[id].args)
                                note_s(a);
                            for (ValueId a : m.insts[id].extra)
                                note_s(a);
                        }
                    if (B.term) {
                        for (ValueId a : m.insts[B.term].args)
                            note_s(a);
                        for (ValueId a : m.insts[B.term].extra)
                            note_s(a);
                    }
                }
                bool swept_sbuf = false;
                for (ValueId sid : folded_sbufs) {
                    if (!still_used.count(sid) && !(m.insts[sid].flags & IF_Dead)) {
                        m.insts[sid].flags |= IF_Dead;
                        swept_sbuf = true;
                    }
                }
                if (swept_sbuf) {
                    dce_dirty = true;
                    run_dce();
                }
            }
        }
        if (!preserve_lane_select) {
            for (int cround = 0; cround < 8; cround++) {
                apply_all_reps();
                run_dce();
                const uint32_t n = collapse_dead_lane_selects(dom);
                if (!n)
                    break;
                lane_collapsed += n;
                dce_dirty = true;
                apply_all_reps();
                fold_fixpoint();
            }
        }
    }
    apply_all_reps();
    const uint32_t removed = run_dce();

    uint32_t folded = 0;
    for (uint32_t c : counts)
        folded += c;
    if (st) {
        st->folded_insts += folded;
        st->dce_removed += removed;
        st->mem_origins_found += origins;
        st->lane_selects_elided += lane_collapsed;
    }
    if (stats) {
        std::string line = "fold";
        for (int k = 0; k < K_count; k++)
            line += " " + std::string(kKindName[k]) + "=" + std::to_string(counts[k]);
        line += origin_stats;
        line += " dce=" + std::to_string(removed) + " live_before=" + std::to_string(live_before) +
                " live_after=" + std::to_string(live_count());
        for (const auto& [name, c] : left)
            line += " left:" + name + "=" + std::to_string(c);
        if (opts.debug.fold_stats >= 2) { // the live operations after the pass, by name
            std::map<std::string, uint32_t> ops;
            for (const IrBlock& B : m.blocks)
                if (!B.dead) {
                    for (ValueId v : B.phis)
                        if (!(m.insts[v].flags & IF_Dead))
                            ops[op_name(m.insts[v].op)]++;
                    for (ValueId v : B.body)
                        if (!(m.insts[v].flags & IF_Dead))
                            ops[op_name(m.insts[v].op)]++;
                }
            for (const auto& [name, c] : ops)
                line += " op:" + name + "=" + std::to_string(c);
            // The legacy multiplies by producer of their operands (what a finite-non-zero proof would have to cover).
            std::map<std::string, uint32_t> fml;
            for (size_t v = 1; v < m.insts.size(); v++) {
                const IrInst& i = m.insts[v];
                if ((i.flags & IF_Dead) || (i.op != Op::FMulLegacy && i.op != Op::FMadLegacy))
                    continue;
                auto src = [&](ValueId a) {
                    while (m.insts[a].op == Op::Bitcast || m.insts[a].op == Op::IXor || m.insts[a].op == Op::IAnd)
                        a = m.insts[a].args[0];
                    uint32_t k;
                    if (m.is_const32(a, k))
                        return std::string(((k >> 23) & 0xff) && ((k >> 23) & 0xff) != 0xff ? "kfnz" : "kother");
                    return std::string(op_name(m.insts[a].op));
                };
                std::string x = src(i.args[0]), y = src(i.args[1]);
                if (y < x)
                    std::swap(x, y);
                fml[x + "*" + y]++;
            }
            for (const auto& [name, c] : fml)
                line += " fml:" + name + "=" + std::to_string(c);
            std::map<std::string, uint32_t> idi; // idiom census
            auto strip = [&](ValueId a) {
                while (m.insts[a].op == Op::Bitcast || m.insts[a].op == Op::LaneSelect)
                    a = m.insts[a].args[m.insts[a].op == Op::LaneSelect ? 1 : 0];
                return a;
            };
            for (size_t v = 1; v < m.insts.size(); v++) {
                const IrInst& i = m.insts[v];
                if (i.flags & IF_Dead)
                    continue;
                if (i.op == Op::FMed3) {
                    int nk = 0;
                    uint32_t k;
                    std::string ks;
                    for (int a = 0; a < 3; a++)
                        if (m.is_const32(strip(i.args[a]), k)) {
                            nk++;
                            ks += (k == 0 ? "z" : k == 0x3f800000 ? "1" : (k & 0x7fffffff) == 0 ? "nz" : "k");
                        }
                    idi["med3_k" + std::to_string(nk) + ks]++;
                }
                if (i.op == Op::CvtF16F32 || i.op == Op::CvtPkRtzF16F32)
                    idi[std::string(op_name(i.op)) + "<" + op_name(m.insts[strip(i.args[0])].op)]++;
                if (i.op == Op::FClamp01)
                    idi[std::string("clamp01<") + op_name(m.insts[strip(i.args[0])].op)]++;
            }
            for (const auto& [name, c] : idi)
                line += " idi:" + name + "=" + std::to_string(c);
        }
        line.push_back('\n');
        TraceLog(true, opts.debug.trace).write(line);
    }
}

} // namespace fold_detail

uint32_t narrow_dead_sbuf_loads(IrModule& m) {
    const size_t n = m.insts.size();
    std::vector<ValueId> candidates;
    for (const IrBlock& B : m.blocks) {
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::SBufferLoad && !(ins.flags & (IF_Glc | IF_Dlc)) &&
                ins.ty == Ty::Tuple && ins.sub >= 1 && ins.sub <= 16 && ins.nresults == ins.sub)
                candidates.push_back(id);
        }
    }
    if (candidates.empty())
        return 0;

    // -2: not a candidate; -1: candidate with no live uses yet; 0..15: max live Extract lane;
    // 16: candidate has a non-Extract live use (leave untouched).
    std::vector<int8_t> state(n, -2);
    for (ValueId id : candidates)
        state[id] = -1;

    auto mark_other = [&](ValueId v) {
        if (v && v < n && state[v] >= -1)
            state[v] = 16;
    };
    for (const IrBlock& B : m.blocks) {
        if (B.dead)
            continue;
        for (ValueId id : B.phis) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                mark_other(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Extract) {
                const ValueId src = ins.args[0];
                if (src && src < n && state[src] >= -1 && state[src] < 16) {
                    if (ins.sub < 16)
                        state[src] = std::max(state[src], int8_t(ins.sub));
                    else
                        state[src] = 16;
                }
                for (int k = 1; k < 4; k++)
                    mark_other(ins.args[k]);
                for (ValueId a : ins.extra)
                    mark_other(a);
            } else {
                for (ValueId a : ins.args)
                    mark_other(a);
                for (ValueId a : ins.extra)
                    mark_other(a);
            }
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                mark_other(a);
            for (ValueId a : tm.extra)
                mark_other(a);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        mark_other(sr.exec);
        mark_other(sr.scc);
        for (const auto& [r, v] : sr.regs)
            mark_other(v);
    }
    for (const LockstepRegion& r : m.regions)
        mark_other(r.live_var);
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            mark_other(rv);

    uint32_t killed = 0;
    for (ValueId id : candidates) {
        const int8_t st = state[id];
        if (st == 16)
            continue;
        IrInst& ins = m.insts[id];
        if (st < 0) {
            ins.flags |= IF_Dead;
            killed++;
        } else {
            const uint8_t new_n = uint8_t(st + 1);
            if (new_n < ins.sub) {
                ins.sub = new_n;
                ins.nresults = new_n;
            }
        }
    }
    return killed;
}

void pass_fold(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st) {
    Folder f(m, opts);
    f.run(g, st);
    const uint32_t proved = prove_fmul_fnz(m);
    if (proved) {
        // Propagate any Copy/Bitcast rewrites introduced by stage5 FP constant/identity folds (FCmp, FClass, FClamp01)
        // and clean up newly dead trees without re-running origin discovery.
        Folder f2(m, opts);
        f2.rep.assign(m.insts.size(), 0);
        for (int round = 0; round < 8; round++) {
            bool changed = false;
            for (BlockId b : m.rpo) {
                if (b >= m.blocks.size() || m.blocks[b].dead)
                    continue;
                auto visit = [&](ValueId v) {
                    if (m.insts[v].flags & IF_Dead)
                        return;
                    f2.canon(v);
                    if (pure(m.insts[v].op) && !hoisted(m.insts[v].op))
                        while (!(v < f2.rep.size() && f2.rep[v]) && f2.fold(v)) {
                            changed = true;
                            if (!(v < f2.rep.size() && f2.rep[v]))
                                f2.invalidate_for_inst(m.insts[v], true);
                        }
                };
                for (size_t k = 0; k < m.blocks[b].phis.size(); k++)
                    visit(m.blocks[b].phis[k]);
                for (size_t k = 0; k < m.blocks[b].body.size(); k++)
                    visit(m.blocks[b].body[k]);
                if (m.blocks[b].term)
                    f2.canon(m.blocks[b].term);
            }
            if (!changed)
                break;
        }
        for (size_t v = 1; v < m.insts.size(); v++)
            f2.canon(ValueId(v));
        for (ShellReturnState& sr : m.shell_returns) {
            sr.exec = f2.find(sr.exec);
            sr.scc = f2.find(sr.scc);
            for (auto& [r, v] : sr.regs)
                v = f2.find(v);
        }
        for (LockstepRegion& r : m.regions)
            r.live_var = f2.find(r.live_var);
        for (OutlinedFn& fn : m.outlined)
            for (ValueId& rv : fn.ret_vals)
                rv = f2.find(rv);
        for (size_t v = 1; v < f2.rep.size(); v++)
            if (f2.rep[v])
                m.insts[v].flags |= IF_Dead;
        const uint32_t rem = f2.dce();
        if (st) {
            for (uint32_t c : f2.counts)
                st->folded_insts += c;
            st->dce_removed += rem;
        }
    }
}

} // namespace xlat::ir
