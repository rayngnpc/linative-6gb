// pass_lds: the local data share. Which accesses lie inside the share, and where the host needs a barrier the
// console does without (R4, S4; the second reading's L-1..L-3).
//
// The console runs the lanes of a wave in step, so a lane sees what another lane of its wave wrote at an earlier
// instruction, with nothing between. The host does not: two invocations, in one subgroup or in two, are ordered only
// by a barrier. So the pass finds every pair of accesses the console orders and the host would not, and asks for a
// barrier before the later one (IF_LdsSync*), as today's translator does (src/emit/convergent_lds.cpp, the barrier
// at src/lower/u10_lds.cpp:167). Each condition below is what the code beside it tests; tests/ir_lds.py and
// tests/ir_unit/lds_*.cpp hold a counter-example for each, which fails if the condition is weakened.
//
//  H1 A hazard is an ordered pair (P, Q) of shared-memory accesses such that
//     (a) Q can follow P with no barrier between: a path from P to Q (Q may be P, round a cycle) that crosses no live
//         Op::Barrier and no access already marked IF_LdsSync*. One operation with itself is not a pair on a path
//         that does not go round a cycle: no barrier orders the lanes of one instruction, so if two active lanes of one
//         wave are proven to write different data to a common byte in the same Op::LdsWrite, the pass records
//         m.pass_refusal (on the console the highest active lane wins, which Vulkan leaves undefined; 0 sites in the
//         corpus today); writes of equal data or unprovable collisions are left to the host. The two writes of one
//         ds_write2 are a pair: the console writes element 0 in every lane before element 1 (measured), which a barrier
//         between them gives;
//     (b) they conflict: not both reads, and not both non-returning atomics of one commutative operation;
//     (c) two different lanes of one console wave may touch a common byte with them (H2).
//     This holds for every wave and subgroup size: no two invocations are ordered on the host without a barrier.
//  H2 Two accesses are disjoint across lanes only when that is shown exactly. Each address is a per-thread table (its
//     value in every thread of the group, computed from the thread ids, the lane index and constants with the IR's
//     integer semantics) plus at most one shared term: a value the same in every lane of the wave (Scope >=
//     ConsoleWave) times a constant. The two must have the same shared term, read at one instance: it is defined at
//     launch, or no barrier-free path from the first access to the second enters its block (which would run it again).
//     Their bytes are the writer's (spv_lds_io.cpp): the dword at a >> 2, its half at a & 2 for two bytes, and the
//     dword at (a + 4) >> 2 too for eight, with a = shared + table + offset modulo 2^32. They are compared for every
//     two different lanes of every wave, for every value of the shared term modulo 4 that its known alignment allows.
//     Anything else is a hazard.
//  H4 Only the threads an access may be made in take part (so two accesses made by at most one lane of each wave
//     between them never conflict) (its exec condition evaluated per thread where it can be:
//     lanes_where): a thread whose exec is off there makes no access.
//  H5 Two accesses with different shared terms (or one without) are apart only when their whole byte ranges are,
//     over the threads that may make them, with the shared value inside pass_uniformity's bounds.
//  H6 A shared value that is a loop Phi never rising round its back edges (a right shift, a minimum or an and of
//     itself) is at most the largest value it enters with; when that is small, the pair is checked for each value
//     (its addresses and active lanes evaluated again), read at one instance as in H2.
//  H7 Value-independent disjointness (holds for every lane A at P and every lane B at Q, across waves and iterations,
//     independent of one_instance; counter-examples in tests/ir_unit/lds_exec_branch.cpp):
//     (a) known bits from a greatest fixed point over IrModule (48-round cap -> all-unknown fallback; Op::Undef is 0
//         per spv_emit_ctx.cpp:247-256 and spv_outline.cpp:84) with active-lane LaneSelect peeling (implies(exec,
//         cond)) differ in a dword-invariant bit (~3u for w<=4, ~7u for 8-byte-aligned w==8);
//     (b) non-overlapping unsigned byte intervals from pass_uniformity's [umin, umax] (tightened with peeled known
//         bits, guarded by aumin <= aumax and no 32-bit wrap);
//     (c) exact no-wrap K*X + bias (K % 4 == 0, 4 <= K <= 256, w <= 4, no 32-bit wrap including offset) with distinct
//         dword residues mod K/4.
//  H3 The barrier goes before Q. Its scope is the narrowest that holds the console's wave and keeps the mode free:
//     Workgroup when the wave is wider than the host's subgroup, or when the group is one wave and Q's block is
//     group-uniform (then the two barriers are the same, and no lanes need be in step); otherwise Subgroup.
//     m.lds_wave_independent is true only when every barrier asked for is a workgroup barrier in a group-uniform
//     block, which every invocation of the group reaches the same number of times in every mode (ir.h's definition of
//     group_uniform; the second reading's L3-1: tests/ir_unit/lds_exec_branch.cpp).
//  B1 IF_LdsInBounds: every lane's whole access lies inside the share (the program's allocation; the compute test
//     shell's 16 KiB): the address's upper bound (pass_uniformity's umax) plus offset plus width, or the largest end
//     over the per-thread table, at most the share's bytes. A read is made in every lane, so the bound is every lane's.
#include "ir_eval.h"
#include "known_bits.h"
#include "pass.h"
#include "pass_lds_internal.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::lds_detail {

void LdsPass::collect_sites() {
    std::vector<uint32_t> kb0, kb1;
    compute_known_bits(m, kb0, kb1);
    kb0_all = kb0;
    events.assign(m.blocks.size(), {});
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        const auto& body = m.blocks[b].body;
        for (uint32_t k = 0; k < body.size(); k++) {
            const ValueId id = body[k];
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::Barrier)
                events[b].push_back({k, kBarrierEvent});
            if ((ins.flags & IF_Dead) || (ins.op != Op::LdsRead && ins.op != Op::LdsWrite && ins.op != Op::LdsAtomic))
                continue;
            event_pos.push_back(uint32_t(events[b].size()));
            events[b].push_back({k, uint32_t(sites.size())});
            Site s;
            s.id = id;
            s.b = b;
            s.at = k;
            s.pc = ins.orig_pc;
            s.kind = ins.op == Op::LdsRead ? 1 : ins.op == Op::LdsWrite ? 2 : 3;
            s.off = lds_offset(ins.imm);
            if (s.kind == 3) {
                s.rtn = lds_atomic_rtn(ins.imm);
                s.aop = AtomicOp(ins.sub);
                s.w = uint32_t((ins.imm >> 40) & 0xffu);
                if (!s.w)
                    s.w = 4;
            } else {
                s.w = ins.sub;
            }
            s.v = address(ins, true);
            s.active = lanes_of(ins);
            if (!s.v.known)
                s.const_phi = find_const_phi(ins.args[0]);
            if (b < blk_loop.size() && blk_loop[b] >= 0) {
                s.loop_idx = blk_loop[b];
                const BoundedLoop& L = bounded_loops[size_t(s.loop_idx)];
                const uint32_t site_iters = (L.header_tested && b != L.hdr) ? (L.iters - 1u) : L.iters;
                const bool use_ctx_addr = !(L.header_tested && s.kind == 1);
                s.iter_addrs.resize(site_iters);
                s.iter_acts.resize(site_iters, ~0u);
                s.iter_exact_acts.resize(site_iters, ~0u);
                const ValueId ex_v = ins.op == Op::LdsRead ? ins.args[1] : ins.args[3];
                for (uint32_t it = 0; it < site_iters; it++) {
                    loop_u32_subst = &L.phi_u32[it];
                    loop_b1_subst = &L.phi_b1[it];
                    loop_mask_subst = &L.phi_mask[it];
                    memo_subst.clear();
                    s.iter_addrs[it] = address(ins, use_ctx_addr);
                    s.iter_acts[it] = lanes_of(ins);
                    ctx = ex_v;
                    s.iter_exact_acts[it] = lanes_where(ex_v);
                    ctx = 0;
                }
                loop_u32_subst = nullptr;
                loop_b1_subst = nullptr;
                loop_mask_subst = nullptr;
                memo_subst.clear();
            }
            // H7: precompute value-independent known-bits, fold interval, and no-wrap stride facts on args[0] + s.off,
            // peeling active-lane LaneSelects (implies(site_exec, cond)) so dead-lane old register values do not smear.
            const ValueId aid = ins.args[0];
            const ValueId s_exec = ins.op == Op::LdsRead ? ins.args[1] : ins.args[3];
            if (aid && aid < m.insts.size()) {
                auto peel_active = [&](ValueId id) -> ValueId {
                    for (int d = 0; d < 12 && id && id < m.insts.size(); d++) {
                        const IrInst& x = m.insts[id];
                        if (x.op == Op::Copy || x.op == Op::Bitcast)
                            id = x.args[0];
                        else if (x.op == Op::LaneSelect && s_exec && implies(s_exec, x.args[0]))
                            id = x.args[1];
                        else
                            break;
                    }
                    return id;
                };
                std::function<void(ValueId, uint32_t&, uint32_t&, int)> kb_ctx = [&](ValueId id, uint32_t& out0,
                                                                                     uint32_t& out1, int d) {
                    id = peel_active(id);
                    if (!id || id >= m.insts.size()) {
                        out0 = out1 = 0;
                        return;
                    }
                    out0 = kb0[id];
                    out1 = kb1[id];
                    if (d > 8)
                        return;
                    const IrInst& x = m.insts[id];
                    uint32_t a0 = 0, a1 = 0, b0 = 0, b1 = 0, c0 = 0, k0 = 0, k1 = 0;
                    switch (x.op) {
                    case Op::IShl:
                        if (m.is_const32(x.args[1], c0)) {
                            c0 &= 31u;
                            kb_ctx(x.args[0], a0, a1, d + 1);
                            k0 = (a0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                            k1 = a1 << c0;
                        }
                        break;
                    case Op::ILShr:
                        if (m.is_const32(x.args[1], c0)) {
                            c0 &= 31u;
                            kb_ctx(x.args[0], a0, a1, d + 1);
                            k0 = (a0 >> c0) | (c0 ? (~0u << (32u - c0)) : 0u);
                            k1 = a1 >> c0;
                        }
                        break;
                    case Op::IAnd:
                        kb_ctx(x.args[0], a0, a1, d + 1);
                        kb_ctx(x.args[1], b0, b1, d + 1);
                        k0 = a0 | b0;
                        k1 = a1 & b1;
                        break;
                    case Op::IOr:
                        kb_ctx(x.args[0], a0, a1, d + 1);
                        kb_ctx(x.args[1], b0, b1, d + 1);
                        k0 = a0 & b0;
                        k1 = a1 | b1;
                        break;
                    case Op::IXor:
                        kb_ctx(x.args[0], a0, a1, d + 1);
                        kb_ctx(x.args[1], b0, b1, d + 1);
                        k0 = (a0 & b0) | (a1 & b1);
                        k1 = (a0 & b1) | (a1 & b0);
                        break;
                    case Op::IAdd:
                        kb_ctx(x.args[0], a0, a1, d + 1);
                        kb_ctx(x.args[1], b0, b1, d + 1);
                        add_known_bits(a0, a1, b0, b1, k0, k1);
                        break;
                    case Op::ILshlAdd:
                        if (m.is_const32(x.args[1], c0)) {
                            c0 &= 31u;
                            kb_ctx(x.args[0], a0, a1, d + 1);
                            const uint32_t s0 = (a0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                            const uint32_t s1 = a1 << c0;
                            kb_ctx(x.args[2], b0, b1, d + 1);
                            add_known_bits(s0, s1, b0, b1, k0, k1);
                        }
                        break;
                    case Op::IAddLshl:
                        if (m.is_const32(x.args[2], c0)) {
                            c0 &= 31u;
                            kb_ctx(x.args[0], a0, a1, d + 1);
                            kb_ctx(x.args[1], b0, b1, d + 1);
                            uint32_t s0 = 0, s1 = 0;
                            add_known_bits(a0, a1, b0, b1, s0, s1);
                            k0 = (s0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                            k1 = s1 << c0;
                        }
                        break;
                    case Op::IMul: {
                        kb_ctx(x.args[0], a0, a1, d + 1);
                        kb_ctx(x.args[1], b0, b1, d + 1);
                        const uint32_t tz =
                            std::min<uint32_t>(32u, uint32_t(std::countr_zero(~a0)) + uint32_t(std::countr_zero(~b0)));
                        k0 = tz >= 32u ? ~0u : (tz ? ((1u << tz) - 1u) : 0u);
                        break;
                    }
                    default: {
                        auto get_kb = [&](ValueId v) {
                            uint32_t z = 0, o = 0;
                            kb_ctx(v, z, o, d + 1);
                            return KnownBits32{z & ~o, o};
                        };
                        KnownBits32 r = KnownBits32::unknown();
                        uint32_t c1 = 0;
                        switch (x.op) {
                        case Op::INot:
                            r = KnownBits32::bit_not(get_kb(x.args[0]));
                            break;
                        case Op::IAShr:
                            if (m.is_const32(x.args[1], c0))
                                r = KnownBits32::ashr_const(get_kb(x.args[0]), c0);
                            break;
                        case Op::ISub:
                            r = KnownBits32::sub(get_kb(x.args[0]), get_kb(x.args[1]));
                            break;
                        case Op::IAndN2:
                            r = KnownBits32::bit_andn2(get_kb(x.args[0]), get_kb(x.args[1]));
                            break;
                        case Op::IOrN2:
                            r = KnownBits32::bit_orn2(get_kb(x.args[0]), get_kb(x.args[1]));
                            break;
                        case Op::IAndOr:
                            r = KnownBits32::bit_or(KnownBits32::bit_and(get_kb(x.args[0]), get_kb(x.args[1])),
                                                    get_kb(x.args[2]));
                            break;
                        case Op::IOr3:
                            r = KnownBits32::bit_or(KnownBits32::bit_or(get_kb(x.args[0]), get_kb(x.args[1])),
                                                    get_kb(x.args[2]));
                            break;
                        case Op::ILshlOr:
                            if (m.is_const32(x.args[1], c0))
                                r = KnownBits32::bit_or(KnownBits32::shl_const(get_kb(x.args[0]), c0),
                                                        get_kb(x.args[2]));
                            break;
                        case Op::IBfeU:
                            if (m.is_const32(x.args[1], c0) && m.is_const32(x.args[2], c1))
                                r = KnownBits32::bfe_const(get_kb(x.args[0]), c0, c1, false);
                            break;
                        case Op::IBfeS:
                            if (m.is_const32(x.args[1], c0) && m.is_const32(x.args[2], c1))
                                r = KnownBits32::bfe_const(get_kb(x.args[0]), c0, c1, true);
                            break;
                        case Op::IBfi:
                            r = KnownBits32::bit_bfi(get_kb(x.args[0]), get_kb(x.args[1]), get_kb(x.args[2]));
                            break;
                        case Op::IBitset0:
                            if (m.is_const32(x.args[1], c0))
                                r = KnownBits32::bitset0(get_kb(x.args[0]), c0);
                            break;
                        case Op::IBitset1:
                            if (m.is_const32(x.args[1], c0))
                                r = KnownBits32::bitset1(get_kb(x.args[0]), c0);
                            break;
                        case Op::IAlignBit:
                            if (m.is_const32(x.args[2], c0))
                                r = KnownBits32::align_bit_const(get_kb(x.args[0]), get_kb(x.args[1]), c0);
                            break;
                        case Op::IBfRev:
                            r = KnownBits32::bfrev(get_kb(x.args[0]));
                            break;
                        default:
                            return;
                        }
                        k0 = r.zero;
                        k1 = r.one;
                        break;
                    }
                        return;
                    }
                    out0 = (out0 | k0) & ~(out1 | k1);
                    out1 |= k1;
                };
                const ValueId paid = peel_active(aid);
                uint32_t kc = 0;
                uint32_t ak0 = 0, ak1 = 0;
                kb_ctx(paid, ak0, ak1, 0);
                uint32_t aumin = 0, aumax = ~0u;
                if (m.is_const32(paid, kc)) {
                    aumin = aumax = kc;
                } else if (m.passes_run & Pass_Uniformity) {
                    const IrInst& ai = m.insts[paid];
                    aumin = ai.umin;
                    aumax = ai.umax;
                }
                aumin = std::max(aumin, ak1);
                aumax = std::min(aumax, ~ak0);
                add_const_known(ak0, ak1, s.off, s.k0, s.k1);
                if (s.w <= 4)
                    s.align_mask = ~3u;
                else if (s.w == 8 && (s.k0 & 7u) == 7u)
                    s.align_mask = ~7u;
                const uint64_t end = uint64_t(aumax) + s.off + std::max<uint32_t>(s.w, 4);
                if (aumin <= aumax && end <= 0xffffffffull) {
                    s.has_f_range = true;
                    s.f_lo = (uint64_t(aumin) + s.off) & ~3ull;
                    s.f_hi = end;
                }
                // H7c: detect exact no-wrap K*X + bias (K divisible by 4, 4 <= K <= 256) for 1-dword accesses.
                if (s.w <= 4 && (m.passes_run & Pass_Uniformity) && aumin <= aumax && end <= 0xffffffffull) {
                    auto unwrap = [&](ValueId id) -> ValueId { return peel_active(id); };
                    auto umax_of = [&](ValueId id) -> uint32_t {
                        id = peel_active(id);
                        uint32_t k0 = 0, k1 = 0;
                        kb_ctx(id, k0, k1, 0);
                        return std::min(m.insts[id].umax, ~k0);
                    };
                    // Extract exact no-wrap linear multiple (k, bias) where val == k*base + bias without 32-bit wrap.
                    auto extract_lin = [&](ValueId id, uint32_t& out_k, uint32_t& out_bias) -> bool {
                        id = unwrap(id);
                        if (!id)
                            return false;
                        const IrInst& x = m.insts[id];
                        uint32_t c0 = 0, c1 = 0;
                        if (x.op == Op::IMul) {
                            ValueId var = 0;
                            if (m.is_const32(x.args[1], c0))
                                var = x.args[0];
                            else if (m.is_const32(x.args[0], c0))
                                var = x.args[1];
                            if (var && c0 >= 4 && (c0 & 3u) == 0 && c0 <= 256 &&
                                uint64_t(umax_of(var)) * c0 + s.off <= 0xffffffffull) {
                                out_k = c0;
                                out_bias = 0;
                                return true;
                            }
                        } else if (x.op == Op::IAddLshl && m.is_const32(x.args[2], c0) && c0 >= 2 && c0 <= 6) {
                            const ValueId a = unwrap(x.args[0]), b = unwrap(x.args[1]);
                            auto match_shl = [&](ValueId s_id, ValueId base_id) -> uint32_t {
                                const IrInst& si = m.insts[s_id];
                                uint32_t sh = 0;
                                if (si.op == Op::IShl && unwrap(si.args[0]) == base_id &&
                                    m.is_const32(si.args[1], sh) && sh >= 1 && sh <= 5) {
                                    const uint32_t mult = ((1u << sh) + 1u) << c0;
                                    if (mult <= 256 && uint64_t(umax_of(base_id)) * mult + s.off <= 0xffffffffull)
                                        return mult;
                                }
                                return 0;
                            };
                            if (uint32_t m0 = match_shl(a, b)) {
                                out_k = m0;
                                out_bias = 0;
                                return true;
                            }
                            if (uint32_t m1 = match_shl(b, a)) {
                                out_k = m1;
                                out_bias = 0;
                                return true;
                            }
                        } else if ((x.op == Op::IShl || x.op == Op::ILshlAdd) && m.is_const32(x.args[1], c0) &&
                                   c0 >= 2 && c0 <= 6 && (x.op == Op::IShl || m.is_const32(x.args[2], c1))) {
                            const ValueId a = unwrap(x.args[0]);
                            const IrInst& ai = m.insts[a];
                            if (ai.op == Op::IAdd) {
                                const ValueId aa = unwrap(ai.args[0]), ab = unwrap(ai.args[1]);
                                auto match_shl = [&](ValueId s_id, ValueId base_id) -> uint32_t {
                                    const IrInst& si = m.insts[s_id];
                                    uint32_t sh = 0;
                                    if (si.op == Op::IShl && unwrap(si.args[0]) == base_id &&
                                        m.is_const32(si.args[1], sh) && sh >= 1 && sh <= 5) {
                                        const uint32_t mult = ((1u << sh) + 1u) << c0;
                                        if (mult <= 256 &&
                                            uint64_t(umax_of(base_id)) * mult + uint64_t(c1) + s.off <= 0xffffffffull)
                                            return mult;
                                    }
                                    return 0;
                                };
                                if (uint32_t m0 = match_shl(aa, ab)) {
                                    out_k = m0;
                                    out_bias = c1;
                                    return true;
                                }
                                if (uint32_t m1 = match_shl(ab, aa)) {
                                    out_k = m1;
                                    out_bias = c1;
                                    return true;
                                }
                            }
                        }
                        return false;
                    };
                    uint32_t sk = 0, sb = 0;
                    if (extract_lin(paid, sk, sb) && ((sb + s.off) & 3u) == 0) {
                        s.stride_k = sk;
                        s.stride_rem = ((sb + s.off) >> 2) % (sk >> 2);
                    }
                }
                // H7d & loop-guarded active-lane bounds: recognize tiled per-thread loop induction
                // `iv = phi([init, pre], [iv + C, latch])` addressing `(iv << 2) + byte_bias + s.off`.
                {
                    auto strip_bc = [&](ValueId v) -> ValueId {
                        for (int d = 0; d < 8 && v && v < m.insts.size(); d++) {
                            if (m.insts[v].op == Op::Copy || m.insts[v].op == Op::Bitcast)
                                v = m.insts[v].args[0];
                            else
                                break;
                        }
                        return v;
                    };
                    auto unwrap_addr = [&](ValueId v, ValueId& out_iv, uint32_t& out_bias) -> bool {
                        v = (s.kind == 1) ? strip_bc(v) : peel_active(v);
                        out_bias = 0;
                        for (int step = 0; step < 3 && v && v < m.insts.size(); step++) {
                            const IrInst& x = m.insts[v];
                            uint32_t k0 = 0;
                            if (x.op == Op::IAdd) {
                                if (m.is_const32(x.args[1], k0)) {
                                    out_bias += k0;
                                    v = (s.kind == 1) ? strip_bc(x.args[0]) : peel_active(x.args[0]);
                                    continue;
                                }
                                if (m.is_const32(x.args[0], k0)) {
                                    out_bias += k0;
                                    v = (s.kind == 1) ? strip_bc(x.args[1]) : peel_active(x.args[1]);
                                    continue;
                                }
                            } else if (x.op == Op::ILshlAdd && m.is_const32(x.args[1], k0) && (k0 & 31u) == 2u) {
                                uint32_t k2 = 0;
                                if (m.is_const32(x.args[2], k2)) {
                                    out_bias += k2;
                                    out_iv = (s.kind == 1) ? strip_bc(x.args[0]) : peel_active(x.args[0]);
                                    return out_iv != 0;
                                }
                            } else if (x.op == Op::IShl && m.is_const32(x.args[1], k0) && (k0 & 31u) == 2u) {
                                out_iv = (s.kind == 1) ? strip_bc(x.args[0]) : peel_active(x.args[0]);
                                return out_iv != 0;
                            } else if (x.op == Op::IMul) {
                                if (m.is_const32(x.args[1], k0) && k0 == 4u) {
                                    out_iv = (s.kind == 1) ? strip_bc(x.args[0]) : peel_active(x.args[0]);
                                    return out_iv != 0;
                                }
                                if (m.is_const32(x.args[0], k0) && k0 == 4u) {
                                    out_iv = (s.kind == 1) ? strip_bc(x.args[1]) : peel_active(x.args[1]);
                                    return out_iv != 0;
                                }
                            }
                            break;
                        }
                        return false;
                    };
                    ValueId iv = 0;
                    uint32_t byte_bias = 0;
                    if (unwrap_addr(aid, iv, byte_bias) && iv < m.insts.size() && m.insts[iv].op == Op::Phi) {
                        const IrInst& iphi = m.insts[iv];
                        const BlockId H = iphi.block;
                        ValueId init_v = 0, step_v = 0;
                        BlockId pre_b = ~0u, latch_b = ~0u;
                        int live_arms = 0;
                        for (size_t e = 0; e + 1 < iphi.extra.size(); e += 2) {
                            const BlockId pb = iphi.extra[e + 1];
                            if (pb >= m.blocks.size() || m.blocks[pb].dead)
                                continue;
                            live_arms++;
                            if (g.dominates(H, pb)) {
                                latch_b = pb;
                                step_v = iphi.extra[e];
                            } else {
                                pre_b = pb;
                                init_v = iphi.extra[e];
                            }
                        }
                        if (live_arms == 2 && pre_b != ~0u && latch_b != ~0u && init_v && step_v) {
                            // Extract step_v == iv + C (allowing LaneSelect(p, iv + C, iv)).
                            ValueId sv = strip_bc(step_v);
                            ValueId step_cond = 0;
                            if (m.insts[sv].op == Op::LaneSelect && strip_bc(m.insts[sv].args[2]) == iv) {
                                step_cond = m.insts[sv].args[0];
                                sv = strip_bc(m.insts[sv].args[1]);
                            }
                            uint32_t step_c = 0;
                            bool step_ok = false;
                            if (m.insts[sv].op == Op::IAdd) {
                                const ValueId a0 = strip_bc(m.insts[sv].args[0]);
                                const ValueId a1 = strip_bc(m.insts[sv].args[1]);
                                if (a0 == iv && m.is_const32(a1, step_c))
                                    step_ok = true;
                                else if (a1 == iv && m.is_const32(a0, step_c))
                                    step_ok = true;
                            }
                            // Match loop-header active-lane predicate Phi `s_exec = phi([init_pred, pre], [next_pred,
                            // latch])`.
                            ValueId init_pred = 0, next_pred = 0;
                            bool exec_monotone = false;
                            if (s_exec && s_exec < m.insts.size() && m.insts[s_exec].op == Op::Phi &&
                                m.insts[s_exec].block == H) {
                                const IrInst& ephi = m.insts[s_exec];
                                for (size_t e = 0; e + 1 < ephi.extra.size(); e += 2) {
                                    if (ephi.extra[e + 1] == pre_b)
                                        init_pred = ephi.extra[e];
                                    else if (ephi.extra[e + 1] == latch_b)
                                        next_pred = ephi.extra[e];
                                }
                                if (init_pred && next_pred && implies(next_pred, s_exec))
                                    exec_monotone = true;
                            }
                            // H7d: lane-private modulo-threads dword stride (hazards evaluate active lanes only,
                            // matching pass_lds's s.v = address(ins, true) / peel_active).
                            if (step_ok && threads > 0 && std::has_single_bit(threads) && s.w == 4 &&
                                ((byte_bias + s.off) & 3u) == 0u && (step_c % threads) == 0u) {
                                ValueId iv0 = strip_bc(init_v);
                                if (exec_monotone && m.insts[iv0].op == Op::LaneSelect &&
                                    implies(init_pred, m.insts[iv0].args[0]))
                                    iv0 = strip_bc(m.insts[iv0].args[1]);
                                ctx = 0;
                                const LaneVal lv = eval(iv0);
                                if (lv.known && !lv.shared) {
                                    const auto& tv = tabs[lv.tab];
                                    const uint32_t base_off = tv[0] % threads;
                                    bool priv = true;
                                    for (uint32_t t = 1; t < threads; t++) {
                                        if ((tv[t] % threads) != ((t + base_off) % threads)) {
                                            priv = false;
                                            break;
                                        }
                                    }
                                    if (priv) {
                                        s.lane_priv_mod = threads;
                                        s.lane_priv_off = (base_off + ((byte_bias + s.off) >> 2)) % threads;
                                    }
                                }
                            }
                            // Loop-guarded active-lane upper bound for predicated writes/atomics:
                            // init_pred => (init_raw < bound) && next_pred => !(step_v >= bound) with bound <= B.
                            if (step_ok && step_c > 0u && step_c < 0x80000000u && s.kind != 1 && exec_monotone &&
                                (!step_cond || implies(s_exec, step_cond))) {
                                ValueId init_raw = strip_bc(init_v);
                                if (m.insts[init_raw].op == Op::LaneSelect &&
                                    implies(init_pred, m.insts[init_raw].args[0]))
                                    init_raw = strip_bc(m.insts[init_raw].args[1]);
                                auto find_lt_bound = [&](ValueId pred, ValueId want_lhs) -> ValueId {
                                    std::vector<ValueId> stk = {pred};
                                    for (int n = 0; !stk.empty() && n < 16; n++) {
                                        const ValueId cur = stk.back();
                                        stk.pop_back();
                                        if (!cur || cur >= m.insts.size())
                                            continue;
                                        const IrInst& ci = m.insts[cur];
                                        if (ci.op == Op::Copy) {
                                            stk.push_back(ci.args[0]);
                                        } else if (ci.op == Op::LAnd) {
                                            stk.push_back(ci.args[0]);
                                            stk.push_back(ci.args[1]);
                                        } else if (ci.op == Op::ICmp && (ci.sub & 0x10u) == 0u) {
                                            const CmpPred cp = CmpPred(ci.sub & 0xfu);
                                            const ValueId c0 = strip_bc(ci.args[0]), c1 = strip_bc(ci.args[1]);
                                            if (cp == CmpPred::LT && c0 == want_lhs)
                                                return c1;
                                            if (cp == CmpPred::GT && c1 == want_lhs)
                                                return c0;
                                        }
                                    }
                                    return 0;
                                };
                                auto is_ge_bound = [&](ValueId cmp_id, ValueId want_lhs, ValueId bnd) -> bool {
                                    if (!cmp_id || cmp_id >= m.insts.size())
                                        return false;
                                    const IrInst& ci = m.insts[cmp_id];
                                    if (ci.op != Op::ICmp || (ci.sub & 0x10u) != 0u)
                                        return false;
                                    const CmpPred cp = CmpPred(ci.sub & 0xfu);
                                    const ValueId c0 = strip_bc(ci.args[0]), c1 = strip_bc(ci.args[1]);
                                    return (cp == CmpPred::GE && c0 == want_lhs && c1 == bnd) ||
                                           (cp == CmpPred::LE && c0 == bnd && c1 == want_lhs);
                                };
                                auto proves_exit_lt = [&](ValueId np, ValueId bnd) -> bool {
                                    std::vector<ValueId> stk = {np};
                                    for (int n = 0; !stk.empty() && n < 24; n++) {
                                        const ValueId cur = stk.back();
                                        stk.pop_back();
                                        if (!cur || cur >= m.insts.size())
                                            continue;
                                        const IrInst& ci = m.insts[cur];
                                        if (ci.op == Op::Copy) {
                                            stk.push_back(ci.args[0]);
                                        } else if (ci.op == Op::LAnd) {
                                            stk.push_back(ci.args[0]);
                                            stk.push_back(ci.args[1]);
                                        } else if (ci.op == Op::LNot && ci.args[0] < m.insts.size()) {
                                            const ValueId ex_v = ci.args[0];
                                            if (is_ge_bound(ex_v, strip_bc(step_v), bnd) || is_ge_bound(ex_v, sv, bnd))
                                                return true;
                                            const IrInst& exi = m.insts[ex_v];
                                            if (exi.op == Op::LAnd) {
                                                if (implies(s_exec, exi.args[0]) &&
                                                    (is_ge_bound(exi.args[1], strip_bc(step_v), bnd) ||
                                                     is_ge_bound(exi.args[1], sv, bnd)))
                                                    return true;
                                                if (implies(s_exec, exi.args[1]) &&
                                                    (is_ge_bound(exi.args[0], strip_bc(step_v), bnd) ||
                                                     is_ge_bound(exi.args[0], sv, bnd)))
                                                    return true;
                                            }
                                        }
                                    }
                                    return false;
                                };
                                const ValueId bnd = find_lt_bound(init_pred, init_raw);
                                if (bnd && bnd < m.insts.size() &&
                                    (is_entry[bnd] || g.dominates(m.insts[bnd].block, H)) &&
                                    proves_exit_lt(next_pred, bnd)) {
                                    uint32_t bmax = ~0u;
                                    uint32_t bk = 0;
                                    if (m.is_const32(bnd, bk)) {
                                        bmax = bk;
                                    } else {
                                        if (m.passes_run & Pass_Uniformity)
                                            bmax = std::min(bmax, m.insts[bnd].umax);
                                        if (bnd < kb0.size())
                                            bmax = std::min(bmax, ~kb0[bnd]);
                                    }
                                    if (bmax > 0u && uint64_t(bmax) + step_c <= 0xffffffffull) {
                                        const uint64_t max_end =
                                            uint64_t(bmax - 1u) * 4ull + byte_bias + s.off + std::max<uint32_t>(s.w, 4);
                                        if (max_end <= 0xffffffffull && (!s.has_f_range || max_end < s.f_hi)) {
                                            s.has_f_range = true;
                                            s.f_lo = 0;
                                            s.f_hi = max_end;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            sites.push_back(s);
        }
    }
}

// H1: the sites that are Q of a hazard, given the barriers asked for so far.
// Uses Tarjan SCC + reverse-topological bitset DP over interesting blocks (blocks with LDS/barrier events or
// shared-term definitions) so all barrier-free reachability and `one_instance` queries are O(1) bit tests.
std::vector<uint8_t> LdsPass::hazard_targets(bool stop_at_first, std::vector<std::vector<uint32_t>>* p_targets) {
    std::vector<uint8_t> hit(sites.size(), 0);
    if (p_targets)
        p_targets->assign(sites.size(), {});
    if (sites.empty() || interesting_blks.empty())
        return hit;

    const uint32_t nb = uint32_t(m.blocks.size());
    const size_t nint = interesting_blks.size();
    const size_t words = (nint + 63u) / 64u;

    // For each block: whether a walk entering at index 0 passes through to its successors, and the prefix of
    // events[b] reached before any barrier, synced site, or post-barrier (synced_after).
    std::vector<uint8_t> passes(nb, 0);
    std::vector<uint32_t> head_end(nb, 0);
    for (uint32_t b = 0; b < nb; b++) {
        if (m.blocks[b].dead)
            continue;
        const auto& ev = events[b];
        uint32_t e = 0;
        bool blocked = false;
        while (e < ev.size()) {
            const uint32_t si = ev[e].second;
            if (si == kBarrierEvent || synced[si]) {
                blocked = true;
                break;
            }
            e++;
            if (synced_after[si]) {
                blocked = true;
                break;
            }
        }
        head_end[b] = e;
        passes[b] = blocked ? 0 : 1;
    }

    // Iterative Tarjan SCC on the passing-block graph (u -> v iff passes[u] and v is a live successor of u).
    // Emits SCCs in reverse topological order (every cross-SCC edge u -> v has scc[v] < scc[u]).
    std::vector<uint32_t> dfn(nb, 0), low(nb, 0), scc(nb, ~0u);
    std::vector<uint8_t> on_stk(nb, 0);
    std::vector<BlockId> tstk;
    tstk.reserve(nb);
    std::vector<std::vector<BlockId>> scc_nodes;
    std::vector<std::pair<BlockId, size_t>> call_stk;
    call_stk.reserve(nb);
    uint32_t timer = 0;
    for (uint32_t start = 0; start < nb; start++) {
        if (m.blocks[start].dead || dfn[start])
            continue;
        dfn[start] = low[start] = ++timer;
        tstk.push_back(start);
        on_stk[start] = 1;
        call_stk.push_back({start, 0});
        while (!call_stk.empty()) {
            const BlockId u = call_stk.back().first;
            size_t& ei = call_stk.back().second;
            if (passes[u] && ei < m.blocks[u].succs.size()) {
                const BlockId v = m.blocks[u].succs[ei++];
                if (v >= nb || m.blocks[v].dead)
                    continue;
                if (!dfn[v]) {
                    dfn[v] = low[v] = ++timer;
                    tstk.push_back(v);
                    on_stk[v] = 1;
                    call_stk.push_back({v, 0});
                } else if (on_stk[v]) {
                    low[u] = std::min(low[u], dfn[v]);
                }
            } else {
                call_stk.pop_back();
                if (!call_stk.empty()) {
                    const BlockId parent = call_stk.back().first;
                    low[parent] = std::min(low[parent], low[u]);
                }
                if (low[u] == dfn[u]) {
                    const uint32_t cid = uint32_t(scc_nodes.size());
                    scc_nodes.emplace_back();
                    for (;;) {
                        const BlockId x = tstk.back();
                        tstk.pop_back();
                        on_stk[x] = 0;
                        scc[x] = cid;
                        scc_nodes[cid].push_back(x);
                        if (x == u)
                            break;
                    }
                }
            }
        }
    }

    const size_t nscc = scc_nodes.size();
    std::vector<uint64_t> scc_bits(nscc * words, 0ull);
    for (size_t cid = 0; cid < nscc; cid++) {
        uint64_t* dst = &scc_bits[cid * words];
        for (BlockId u : scc_nodes[cid]) {
            const uint32_t ui = interesting_idx[u];
            if (ui != ~0u)
                dst[ui >> 6] |= 1ull << (ui & 63);
            if (!passes[u])
                continue;
            for (BlockId v : m.blocks[u].succs) {
                if (v >= nb || m.blocks[v].dead)
                    continue;
                const uint32_t vc = scc[v];
                if (vc == cid)
                    continue;
                const uint64_t* src = &scc_bits[vc * words];
                for (size_t w = 0; w < words; w++)
                    dst[w] |= src[w];
            }
        }
    }

    auto bit_test = [](const uint64_t* bits, uint32_t idx) -> bool {
        return ((bits[idx >> 6] >> (idx & 63)) & 1ull) != 0;
    };

    // Cached union of scc_bits over live successors of block b (the interesting blocks entered by a walk leaving b).
    std::vector<uint8_t> end_ready(nb, 0);
    std::vector<uint64_t> end_bits_all(size_t(nb) * words, 0ull);
    auto get_end_bits = [&](BlockId b) -> const uint64_t* {
        uint64_t* dst = &end_bits_all[size_t(b) * words];
        if (!end_ready[b]) {
            end_ready[b] = 1;
            for (BlockId s : m.blocks[b].succs) {
                if (s >= nb || m.blocks[s].dead)
                    continue;
                const uint64_t* src = &scc_bits[size_t(scc[s]) * words];
                for (size_t w = 0; w < words; w++)
                    dst[w] |= src[w];
            }
        }
        return dst;
    };

    uint32_t best_qi = uint32_t(sites.size());
    for (uint32_t pi = 0; pi < sites.size(); pi++) {
        if (synced_after[pi])
            continue; // post-barrier immediately after pi orders pi against every later access (including cycles)
        const Site& p = sites[pi];
        const auto& ev = events[p.b];
        uint32_t p_end = event_pos[pi] + 1;
        bool p_blocked = false;
        while (p_end < ev.size()) {
            const uint32_t si = ev[p_end].second;
            if (si == kBarrierEvent || synced[si]) {
                p_blocked = true;
                break;
            }
            p_end++;
            if (synced_after[si]) {
                p_blocked = true;
                break;
            }
        }
        const bool reaches_end = !p_blocked;
        const uint64_t* entered_bits = reaches_end ? get_end_bits(p.b) : nullptr;

        auto check_pair = [&](uint32_t qi, bool first) {
            if (!p_targets && (hit[qi] || (stop_at_first && qi >= best_qi)))
                return;
            const Site& q = sites[qi];
            // the other element of p's own ds_*2 instruction: the console writes element 0 in every lane before element
            // 1 (measured: local/native/ir-lds/probe/same_address.py), so two writes are a pair; two reads never are
            if ((first && q.pc == p.pc && !(p.kind == 2 && q.kind == 2)) || !conflict(p, q))
                return; // first && same pc: the other half of p's own instruction
            // H2: the shared term is read at one instance unless a path from p to q runs its definition again
            auto one_instance = [&](ValueId u) {
                if (!u || is_entry[u] || !entered_bits)
                    return true;
                const BlockId ub = m.insts[u].block;
                if (ub >= nb || m.blocks[ub].dead)
                    return true;
                const uint32_t ui = interesting_idx[ub];
                if (ui == ~0u || !bit_test(entered_bits, ui))
                    return true;
                // reaches_from_start(ub, qi): q.b reachable from ub along passing blocks AND qi precedes any barrier/
                // synced site in q.b.
                const uint32_t qbi = interesting_idx[q.b];
                const bool reaches_q =
                    event_pos[qi] < head_end[q.b] && bit_test(&scc_bits[size_t(scc[ub]) * words], qbi);
                return !reaches_q;
            };
            bool apart = always_disjoint(p, q);
            if (!apart && (p.loop_idx >= 0 || q.loop_idx >= 0))
                apart = disjoint_bounded_loop(p, q);
            if (!apart) {
                bool disj = false;
                if (site_disjoint_n) {
                    uint8_t& sd = site_disjoint[size_t(pi) * site_disjoint_n + qi];
                    if (!sd)
                        sd = disjoint(p, q) ? 1 : 2;
                    disj = (sd == 1);
                } else {
                    disj = disjoint(p, q);
                }
                apart = disj && one_instance(p.v.shared);
            }
            // H6: else, a bounded shared Phi of either, tried value by value
            for (ValueId u : {p.v.shared, q.v.shared}) {
                uint32_t hi = 0;
                if (!apart && u && one_instance(u) && phi_bound(u, hi) && hi <= kMaxValues)
                    apart = apart_for_every_value(p, q, u, hi);
            }
            if (!apart) {
                std::vector<uint32_t> cvals;
                for (ValueId u : {p.const_phi, q.const_phi}) {
                    if (!apart && u && one_instance(u) && const_phi_values(u, cvals))
                        apart = apart_for_const_phi(p, q, u, cvals);
                }
            }
            if (!apart) {
                hit[qi] = 1;
                if (p_targets)
                    (*p_targets)[pi].push_back(qi);
                if (qi < best_qi)
                    best_qi = qi;
            }
        };

        for (uint32_t idx = event_pos[pi] + 1; idx < p_end; idx++)
            check_pair(ev[idx].second, true);

        if (entered_bits) {
            for (size_t w = 0; w < words; w++) {
                uint64_t bits = entered_bits[w];
                while (bits) {
                    const uint32_t bit = uint32_t(std::countr_zero(bits));
                    bits &= bits - 1;
                    const BlockId b = interesting_blks[w * 64 + bit];
                    const uint32_t he = head_end[b];
                    const auto& bev = events[b];
                    for (uint32_t e = 0; e < he; e++)
                        check_pair(bev[e].second, false);
                }
            }
        }
    }
    return hit;
}

void LdsPass::mark_bounds(uint32_t& in_bounds) {
    const uint64_t size = m.compute_shell ? uint64_t(kShellLdsWords) * 4 : uint64_t(m.lds_bytes);
    for (const Site& s : sites) {
        IrInst& ins = m.insts[s.id];
        bool inside = false;
        if (size) {
            const ValueId addr = ins.args[0];
            uint32_t eff_max = m.insts[addr].umax;
            if (addr < kb0_all.size())
                eff_max = std::min(eff_max, ~kb0_all[addr]);
            inside = uint64_t(eff_max) + s.off + s.w <= size;
            if (!inside && s.kind != 1 && s.has_f_range && s.f_hi <= size)
                inside = true;
            // a read is made in every lane, in the convergent form also in the lanes that round the group up to whole
            // waves, whose thread ids lie past the group: no bound then (the second reading's LB-1)
            const uint64_t group = uint64_t(m.group[0]) * m.group[1] * m.group[2];
            if (s.kind == 1 && !m.compute_shell && group % W != 0)
                continue;
            const LaneVal v = s.kind == 1 ? address(ins, false) : s.v;
            if (!inside && v.known && !v.shared) {
                inside = true;
                for (uint32_t a : tabs[v.tab])
                    inside = inside && uint64_t(uint32_t(a + s.off)) + s.w <= size;
            }
            if (!inside && s.const_phi) {
                std::vector<uint32_t> cvals;
                if (const_phi_values(s.const_phi, cvals)) {
                    bool ok_all = true;
                    for (uint32_t val : cvals) {
                        subst = s.const_phi;
                        subst_val = val;
                        memo_subst.clear();
                        const LaneVal cv = address(ins, s.kind != 1);
                        const uint32_t act = s.kind == 1 ? ~0u : lanes_of(ins);
                        if (!cv.known || cv.shared) {
                            ok_all = false;
                            break;
                        }
                        const auto& tv = tabs[cv.tab];
                        for (uint32_t t = 0; t < threads; t++) {
                            if (act != ~0u && !tabs[act][t])
                                continue;
                            if (uint64_t(uint32_t(tv[t] + s.off)) + s.w > size) {
                                ok_all = false;
                                break;
                            }
                        }
                        if (!ok_all)
                            break;
                    }
                    subst = 0;
                    memo_subst.clear();
                    inside = ok_all;
                }
            }
            if (!inside && s.loop_idx >= 0 && !s.iter_addrs.empty()) {
                bool ok_all = true;
                for (size_t k = 0; k < s.iter_addrs.size() && ok_all; k++) {
                    const LaneVal& iv = s.iter_addrs[k];
                    if (!iv.known || iv.shared) {
                        ok_all = false;
                        break;
                    }
                    const uint32_t act = s.kind == 1 ? ~0u : s.iter_acts[k];
                    const auto& tv = tabs[iv.tab];
                    for (uint32_t t = 0; t < threads; t++) {
                        if (act != ~0u && !tabs[act][t])
                            continue;
                        if (uint64_t(uint32_t(tv[t] + s.off)) + s.w > size) {
                            ok_all = false;
                            break;
                        }
                    }
                }
                if (ok_all)
                    inside = true;
            }
        }
        if (inside) {
            ins.flags |= IF_LdsInBounds;
            in_bounds++;
        }
    }
}

// H1 (a): refuse a single Op::LdsWrite when two active lanes of one console wave are proven to write different values
// to a common byte (the console's highest-lane-wins rule has no barrier-free Vulkan equivalent). Recorded in
// m.pass_refusal for choose_wave_mode to return (pass.h invariant 5).
bool LdsPass::check_colliding_writes() {
    if (m.pass_refusal.reason != Reason::none || threads == 0)
        return false;
    const uint64_t size = m.compute_shell ? uint64_t(kShellLdsWords) * 4 : uint64_t(m.lds_bytes);
    auto differs = [&](const LaneVal& a, uint32_t ta, const LaneVal& b, uint32_t tb, uint32_t w, bool hi) {
        if (!a.known || !b.known || a.shared != b.shared || a.mult != b.mult)
            return false;
        const uint32_t xa = tabs[a.tab][ta], xb = tabs[b.tab][tb];
        if (w == 2) {
            if (hi)
                return !a.shared && ((xa >> 16) != (xb >> 16));
            return (xa & 0xffffu) != (xb & 0xffffu);
        }
        return xa != xb;
    };
    for (const Site& s : sites) {
        if (s.kind != 2 || !s.v.known)
            continue;
        const IrInst& ins = m.insts[s.id];
        ctx = ins.args[3];
        const uint32_t exact_active = lanes_where(ctx);
        if (exact_active == ~0u) {
            ctx = 0;
            continue;
        }
        const LaneVal d0 = eval(ins.args[1]);
        const LaneVal d1 = s.w == 8 ? eval(ins.args[2]) : LaneVal{};
        ctx = 0;
        if (!d0.known && !d1.known)
            continue;
        const bool d16_hi = s.w == 2 && lds_d16_hi(ins.imm);
        const uint32_t step = s.v.shared ? 1u << s.v.align : 4u;
        const std::vector<uint32_t>& addr_t = tabs[s.v.tab];
        const std::vector<uint32_t>& act_t = tabs[exact_active];
        for (uint32_t w0 = 0; w0 < threads; w0 += W) {
            const uint32_t w1 = std::min(threads, w0 + W);
            // Collect lanes active in this wave that write in-bounds (when bounds are known).
            std::vector<uint32_t> active;
            for (uint32_t t = w0; t < w1; t++)
                if (act_t[t])
                    active.push_back(t);
            if (active.size() < 2)
                continue;
            // Require a colliding pair with differing data to hold for every residue allowed by s.v.align.
            for (size_t i = 0; i < active.size(); i++) {
                const uint32_t t1 = active[i];
                for (size_t j = i + 1; j < active.size(); j++) {
                    const uint32_t t2 = active[j];
                    bool all_r_collide = true;
                    for (uint32_t r = 0; r < 4 && all_r_collide; r += step) {
                        uint32_t dw1[2], dw2[2];
                        uint8_t mk1[2], mk2[2];
                        const uint32_t a1 = r + addr_t[t1] + s.off;
                        const uint32_t a2 = r + addr_t[t2] + s.off;
                        const int k1 = footprint(a1, s.w, dw1, mk1);
                        const int k2 = footprint(a2, s.w, dw2, mk2);
                        bool hit = false;
                        for (int e1 = 0; e1 < k1 && !hit; e1++) {
                            if (!s.v.shared && size && uint64_t(uint32_t(a1 + 4u * e1)) + (s.w == 2 ? 2u : 4u) > size)
                                continue;
                            for (int e2 = 0; e2 < k2 && !hit; e2++) {
                                if (!s.v.shared && size &&
                                    uint64_t(uint32_t(a2 + 4u * e2)) + (s.w == 2 ? 2u : 4u) > size)
                                    continue;
                                if (dw1[e1] == dw2[e2] && (mk1[e1] & mk2[e2])) {
                                    const LaneVal& v1 = e1 ? d1 : d0;
                                    const LaneVal& v2 = e2 ? d1 : d0;
                                    if (differs(v1, t1, v2, t2, s.w, d16_hi))
                                        hit = true;
                                }
                            }
                        }
                        if (!hit)
                            all_r_collide = false;
                    }
                    if (all_r_collide) {
                        m.pass_refusal.reason = Reason::unsupported_construct;
                        m.pass_refusal.offset = s.pc;
                        m.pass_refusal.detail = "a shared-memory write whose lanes collide with different data";
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Z1: Share written-before-read analysis (ported from src/emit/lds_range.cpp lds_zero_pass).
// Computes m.lds_zero_ranges: up to 8 [start_word, end_word) ranges of LDS words that some read or atomic may take
// before every invocation of the group writes them prior to a dominating workgroup barrier.
void LdsPass::compute_lds_zero() {
    m.lds_zero_ranges.clear();
    m.lds_zero_computed = false;
    if (m.stage != Stage::compute || m.compute_shell || m.builder || !m.lds_bytes || !threads || threads > kMaxThreads)
        return;
    const uint32_t nw = (m.lds_bytes + 3u) / 4u;
    if (!nw || threads % W != 0)
        return;
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<uint32_t> rpo_idx(nb, ~0u);
    for (uint32_t i = 0; i < m.rpo.size(); i++)
        rpo_idx[m.rpo[i]] = i;

    // Identify bounded pre-barrier entry loops (no reads/atomics/barriers inside) so compute_lds_zero() can step
    // through strided tile-preload loops like `for (i = tid; i < 100; i += 64) lds[i] = ...`.
    std::vector<uint8_t> entry_zero_loop(bounded_loops.size(), 0);
    std::vector<uint8_t> is_entry_zero_hdr(nb, 0);
    if (!bounded_loops.empty()) {
        for (size_t li = 0; li < bounded_loops.size(); li++) {
            const BoundedLoop& L = bounded_loops[li];
            bool ok = true;
            for (BlockId x : L.blocks) {
                for (auto [at, si] : events[x]) {
                    if (si == kBarrierEvent) {
                        ok = false;
                        break;
                    }
                    if (sites[si].kind != 2 || (m.insts[sites[si].id].flags & IF_LdsSyncWorkgroup)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    break;
            }
            if (ok) {
                entry_zero_loop[li] = 1;
                is_entry_zero_hdr[L.hdr] = 1;
            }
        }
    }

    uint32_t first_header = ~0u;
    for (BlockId b : m.rpo)
        if (!m.blocks[b].dead && b < g.blocks.size() && g.blocks[b].header && !is_entry_zero_hdr[b])
            first_header = std::min(first_header, rpo_idx[b]);

    // Classify an execz skip branch: CondBranch(c, taken, fall) where one side is MaskAny(mk) == false.
    auto execz_skip = [&](BlockId b, BlockId& any_s, BlockId& none_s, ValueId& mk) -> bool {
        const IrBlock& B = m.blocks[b];
        if (B.dead || !B.term || m.insts[B.term].op != Op::CondBranch || B.succs.size() != 2)
            return false;
        const IrInst& tm = m.insts[B.term];
        ValueId c = tm.args[0];
        bool neg = false;
        if (m.insts[c].op == Op::LNot) {
            neg = true;
            c = m.insts[c].args[0];
        }
        if (m.insts[c].op != Op::MaskAny)
            return false;
        mk = m.insts[c].args[0];
        any_s = neg ? cbranch_fall(tm.imm) : cbranch_taken(tm.imm);
        none_s = neg ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
        return true;
    };

    // Build two pre-loop chains:
    //  - real_chain: blocks every real CFG path from 0 to any exit or loop header passes through (for barrier commits).
    //  - exec_chain: blocks every path passes when skipping the empty-exec edge of MaskAny branches, together with the
    //    set of MaskAny masks whose non-empty edge must be taken to reach each block.
    auto build_chain = [&](bool drop_execz) {
        std::vector<BlockId> ch;
        std::vector<uint8_t> seen(nb);
        std::vector<BlockId> stk;
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead || rpo_idx[b] >= first_header)
                continue;
            bool escapes = false;
            if (b != 0) {
                std::fill(seen.begin(), seen.end(), 0);
                stk.assign(1, 0);
                seen[0] = 1;
                while (!stk.empty() && !escapes) {
                    const BlockId x = stk.back();
                    stk.pop_back();
                    if (m.blocks[x].succs.empty() || rpo_idx[x] >= first_header) {
                        escapes = true;
                        break;
                    }
                    BlockId any_s = 0, none_s = 0;
                    ValueId mk = 0;
                    const bool skip = drop_execz && execz_skip(x, any_s, none_s, mk);
                    for (BlockId y : m.blocks[x].succs) {
                        if (skip && y == none_s)
                            continue;
                        if (y < nb && is_entry_zero_hdr[y] && g.is_back(x, y))
                            continue;
                        if (y != b && !m.blocks[y].dead && !seen[y]) {
                            seen[y] = 1;
                            stk.push_back(y);
                        }
                    }
                }
            }
            if (!escapes)
                ch.push_back(b);
        }
        return ch;
    };

    const std::vector<BlockId> real_chain = build_chain(false);
    const std::vector<BlockId> exec_chain = build_chain(true);
    std::vector<uint8_t> in_real(nb, 0);
    for (BlockId b : real_chain)
        in_real[b] = 1;

    // For each block b on exec_chain, collect the masks of every execz branch strictly dominating b in the exec-chain
    // graph whose none_s edge was dropped (so b is guaranteed to run for any thread whose exec implies all those
    // masks).
    std::vector<std::vector<ValueId>> req_masks(nb);
    for (size_t i = 0; i < exec_chain.size(); i++) {
        const BlockId x = exec_chain[i];
        BlockId any_s = 0, none_s = 0;
        ValueId mk = 0;
        if (!execz_skip(x, any_s, none_s, mk))
            continue;
        // Any block b after x on exec_chain that is NOT on real_chain (or reachable from none_s only after b):
        // specifically, if a real path from none_s can reach an exit/loop without passing b, b relies on taking any_s.
        for (size_t j = i + 1; j < exec_chain.size(); j++) {
            const BlockId b = exec_chain[j];
            if (in_real[b])
                continue;
            // Check whether none_s can bypass b in the real CFG.
            std::vector<uint8_t> vis(nb, 0);
            std::vector<BlockId> st;
            if (none_s < nb && !m.blocks[none_s].dead && none_s != b) {
                vis[none_s] = 1;
                st.push_back(none_s);
            }
            bool bypass = false;
            while (!st.empty() && !bypass) {
                const BlockId u = st.back();
                st.pop_back();
                if (m.blocks[u].succs.empty() || rpo_idx[u] >= first_header) {
                    bypass = true;
                    break;
                }
                for (BlockId y : m.blocks[u].succs)
                    if (y != b && !m.blocks[y].dead && !vis[y]) {
                        vis[y] = 1;
                        st.push_back(y);
                    }
            }
            if (bypass)
                req_masks[b].push_back(mk);
        }
    }

    // Extract a B1 exec's conjunction of signed SSA literals (+id / -id) for complementary if/else resolution.
    std::function<bool(ValueId, std::vector<int64_t>&, int)> collect_lits = [&](ValueId v, std::vector<int64_t>& out,
                                                                                int depth) -> bool {
        if (!v || depth > kMaxDepth)
            return false;
        bool on = false;
        if (m.is_const_bool(v, on))
            return on;
        const IrInst& ins = m.insts[v];
        switch (ins.op) {
        case Op::Copy:
            return collect_lits(ins.args[0], out, depth + 1);
        case Op::LAnd:
            return collect_lits(ins.args[0], out, depth + 1) && collect_lits(ins.args[1], out, depth + 1);
        case Op::LNot: {
            ValueId inner = ins.args[0];
            while (m.insts[inner].op == Op::Copy)
                inner = m.insts[inner].args[0];
            if (m.insts[inner].op == Op::LNot)
                return collect_lits(m.insts[inner].args[0], out, depth + 1);
            out.push_back(-int64_t(inner));
            return true;
        }
        case Op::MaskLaneBit: {
            ValueId mk = ins.args[0];
            while (m.insts[mk].op == Op::Copy)
                mk = m.insts[mk].args[0];
            std::function<bool(ValueId, int)> walk_mk = [&](ValueId x, int d) -> bool {
                if (!x || d > kMaxDepth)
                    return false;
                bool a = false;
                if (m.is_const_mask(x, a))
                    return a;
                const IrInst& xi = m.insts[x];
                if (xi.op == Op::Copy)
                    return walk_mk(xi.args[0], d + 1);
                if (xi.op == Op::MaskEntry)
                    return true;
                if (xi.op == Op::MaskFromLane)
                    return collect_lits(xi.args[0], out, d + 1);
                if (xi.op == Op::MaskAnd)
                    return walk_mk(xi.args[0], d + 1) && walk_mk(xi.args[1], d + 1);
                if (xi.op == Op::MaskAndN2) {
                    if (!walk_mk(xi.args[0], d + 1))
                        return false;
                    const IrInst& neg = m.insts[xi.args[1]];
                    if (neg.op == Op::MaskFromLane) {
                        ValueId c = neg.args[0];
                        while (m.insts[c].op == Op::Copy)
                            c = m.insts[c].args[0];
                        out.push_back(-int64_t(c));
                        return true;
                    }
                    out.push_back(-int64_t(xi.args[1]));
                    return true;
                }
                out.push_back(int64_t(x));
                return true;
            };
            return walk_mk(mk, depth + 1);
        }
        default:
            out.push_back(int64_t(v));
            return true;
        }
    };

    struct Rec {
        std::vector<uint32_t> words; // per thread: word index, or ~0u if unaligned / out of bounds
        std::vector<int64_t> guard;  // sorted unique literals; empty = unconditional
        uint32_t exact_act = ~0u;    // tabs index if lanes_where(exec) is known
    };
    struct Snap {
        BlockId b;
        uint32_t at;
        std::vector<uint8_t> words;
    };
    std::vector<Rec> recs;
    std::vector<uint8_t> pending(nw, 0), covered(nw, 0);
    std::vector<Snap> snaps;

    auto settle_recs = [&](const std::vector<Rec>& cur_recs, std::vector<uint8_t>& cur_pending) {
        for (const Rec& r : cur_recs) {
            if (r.exact_act != ~0u) {
                for (uint32_t t = 0; t < threads; t++)
                    if (tabs[r.exact_act][t] && r.words[t] < nw)
                        cur_pending[r.words[t]] = 1;
            } else if (r.guard.empty()) {
                for (uint32_t w : r.words)
                    if (w < nw)
                        cur_pending[w] = 1;
            }
        }
        // Complementary guard resolution (x and -x with the rest equal -> drop x).
        std::vector<uint8_t> done(cur_recs.size(), 0);
        for (size_t a = 0; a < cur_recs.size(); a++) {
            if (done[a] || cur_recs[a].guard.empty())
                continue;
            std::set<std::vector<int64_t>> G;
            for (size_t b2 = a; b2 < cur_recs.size(); b2++)
                if (!done[b2] && cur_recs[b2].words == cur_recs[a].words) {
                    G.insert(cur_recs[b2].guard);
                    done[b2] = 1;
                }
            for (bool grew = true; grew && !G.count({});) {
                grew = false;
                const std::vector<std::vector<int64_t>> now(G.begin(), G.end());
                for (const auto& g1 : now)
                    for (int64_t x : g1) {
                        auto g2 = g1;
                        *std::find(g2.begin(), g2.end(), x) = -x;
                        std::sort(g2.begin(), g2.end());
                        if (G.count(g2)) {
                            auto r = g1;
                            r.erase(std::find(r.begin(), r.end(), x));
                            grew |= G.insert(r).second;
                            continue;
                        }
                        // De Morgan resolution: (C & !X) | (C & A & B) == C when X == LAnd(A, B).
                        if (x < 0) {
                            const ValueId nv = ValueId(-x);
                            if (nv < m.insts.size() && m.insts[nv].op == Op::LAnd) {
                                std::vector<int64_t> sub;
                                if (collect_lits(nv, sub, 0)) {
                                    auto g3 = g1;
                                    g3.erase(std::find(g3.begin(), g3.end(), x));
                                    g3.insert(g3.end(), sub.begin(), sub.end());
                                    std::sort(g3.begin(), g3.end());
                                    g3.erase(std::unique(g3.begin(), g3.end()), g3.end());
                                    if (G.count(g3)) {
                                        auto r = g1;
                                        r.erase(std::find(r.begin(), r.end(), x));
                                        grew |= G.insert(r).second;
                                    }
                                }
                            }
                        }
                    }
            }
            if (G.count({}))
                for (uint32_t w : cur_recs[a].words)
                    if (w < nw)
                        cur_pending[w] = 1;
        }
    };
    auto settle = [&] { settle_recs(recs, pending); };

    auto record_write = [&](const Site& s, std::vector<Rec>& dst_recs) {
        const IrInst& ins = m.insts[s.id];
        const ValueId ex = ins.args[3];
        ctx = ex;
        const uint32_t exact_act = lanes_where(ex);
        ctx = 0;
        std::vector<int64_t> guard;
        const bool guard_ok = collect_lits(ex, guard, 0);
        if (!guard_ok && exact_act == ~0u)
            return;
        if (guard_ok) {
            // Simplify a & !(a & b) -> a & !b inside guard so nested if/else trees resolve cleanly.
            std::unordered_set<int64_t> pos(guard.begin(), guard.end());
            for (int64_t& lit : guard) {
                if (lit >= 0)
                    continue;
                const ValueId nv = ValueId(-lit);
                if (nv < m.insts.size() && m.insts[nv].op == Op::LAnd) {
                    const ValueId x0 = m.insts[nv].args[0], x1 = m.insts[nv].args[1];
                    if (pos.count(int64_t(x0)))
                        lit = -int64_t(x1);
                    else if (pos.count(int64_t(x1)))
                        lit = -int64_t(x0);
                }
            }
        }
        std::sort(guard.begin(), guard.end());
        guard.erase(std::unique(guard.begin(), guard.end()), guard.end());
        for (int64_t x : guard)
            if (std::binary_search(guard.begin(), guard.end(), -x))
                return;
        const uint32_t ndw = s.w / 4u;
        const std::vector<uint32_t>& addr_t = tabs[s.v.tab];
        for (uint32_t q = 0; q < ndw; q++) {
            Rec rec;
            rec.words.assign(threads, ~0u);
            rec.guard = guard_ok ? guard : std::vector<int64_t>{};
            rec.exact_act = exact_act;
            for (uint32_t t = 0; t < threads; t++) {
                const uint64_t byte = uint64_t(addr_t[t]) + s.off + 4u * q;
                if (byte % 4 == 0 && byte + 4 <= uint64_t(nw) * 4)
                    rec.words[t] = uint32_t(byte / 4);
            }
            dst_recs.push_back(std::move(rec));
        }
    };

    for (BlockId b : exec_chain) {
        for (auto [at, si] : events[b]) {
            if (si == kBarrierEvent) {
                if (!in_real[b])
                    continue;
                const IrInst& bi = m.insts[m.blocks[b].body[at]];
                if (bi.sub != Barrier_Workgroup)
                    continue;
                settle();
                for (uint32_t w = 0; w < nw; w++)
                    covered[w] |= pending[w];
                snaps.push_back({b, at * 2u + 1u, covered});
                continue;
            }
            const Site& s = sites[si];
            // A pass-inserted IF_LdsSyncWorkgroup emits a workgroup OpControlBarrier immediately BEFORE this site.
            if (in_real[b] && (m.insts[s.id].flags & IF_LdsSyncWorkgroup)) {
                settle();
                for (uint32_t w = 0; w < nw; w++)
                    covered[w] |= pending[w];
                snaps.push_back({b, at * 2u, covered});
            }
            if (s.kind != 2 || (s.w != 4 && s.w != 8))
                continue;
            const bool is_ez_loop_site =
                s.loop_idx >= 0 && entry_zero_loop[size_t(s.loop_idx)] && !s.iter_addrs.empty();
            if (!is_ez_loop_site && (!s.v.known || s.v.shared))
                continue;
            const IrInst& ins = m.insts[s.id];
            const ValueId ex = ins.args[3];
            // Verify every dropped execz skip branch reaching b is implied by ex.
            std::function<bool(ValueId, ValueId, int)> b1_imp_mk = [&](ValueId e, ValueId mk, int d) -> bool {
                if (!e || !mk || d > 12)
                    return false;
                if (m.insts[e].op == Op::MaskLaneBit && within(m.insts[e].args[0], mk))
                    return true;
                const IrInst& mi = m.insts[mk];
                if (mi.op == Op::Copy)
                    return b1_imp_mk(e, mi.args[0], d + 1);
                if (mi.op == Op::MaskEntry)
                    return true;
                if (mi.op == Op::MaskFromLane)
                    return implies(e, mi.args[0]);
                if (mi.op == Op::MaskAnd)
                    return b1_imp_mk(e, mi.args[0], d + 1) && b1_imp_mk(e, mi.args[1], d + 1);
                return false;
            };
            bool req_ok = true;
            for (ValueId mk : req_masks[b]) {
                if (!b1_imp_mk(ex, mk, 0)) {
                    req_ok = false;
                    break;
                }
            }
            if (!req_ok)
                continue;
            if (is_ez_loop_site) {
                const uint32_t ndw = s.w / 4u;
                for (size_t it = 0; it < s.iter_addrs.size(); it++) {
                    if (!s.iter_addrs[it].known || s.iter_addrs[it].shared || it >= s.iter_exact_acts.size() ||
                        s.iter_exact_acts[it] == ~0u)
                        continue;
                    const std::vector<uint32_t>& addr_t = tabs[s.iter_addrs[it].tab];
                    for (uint32_t q = 0; q < ndw; q++) {
                        Rec rec;
                        rec.words.assign(threads, ~0u);
                        rec.exact_act = s.iter_exact_acts[it];
                        for (uint32_t t = 0; t < threads; t++) {
                            const uint64_t byte = uint64_t(addr_t[t]) + s.off + 4u * q;
                            if (byte % 4 == 0 && byte + 4 <= uint64_t(nw) * 4)
                                rec.words[t] = uint32_t(byte / 4);
                        }
                        recs.push_back(std::move(rec));
                    }
                }
                continue;
            }
            record_write(s, recs);
        }
    }

    // Intra-block write+barrier coverage for group-uniform blocks at/after the first loop header: every invocation of
    // the workgroup enters a group-uniform block together, so writes settled at a workgroup barrier inside `b` are
    // guaranteed written before any read/atomic dominated by `(b, snap_at)`.
    {
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead || rpo_idx[b] < first_header || !m.blocks[b].group_uniform || events[b].empty())
                continue;
            bool has_write = false, has_bar = false;
            for (auto [at, si] : events[b]) {
                if (si == kBarrierEvent) {
                    if (m.insts[m.blocks[b].body[at]].sub == Barrier_Workgroup)
                        has_bar = true;
                } else {
                    const Site& s = sites[si];
                    if (m.insts[s.id].flags & IF_LdsSyncWorkgroup)
                        has_bar = true;
                    if (s.kind == 2 && (s.w == 4 || s.w == 8) && s.v.known && !s.v.shared)
                        has_write = true;
                }
            }
            if (!has_write || !has_bar)
                continue;
            std::vector<Rec> blk_recs;
            std::vector<uint8_t> blk_pending(nw, 0), blk_covered(nw, 0);
            for (auto [at, si] : events[b]) {
                if (si == kBarrierEvent) {
                    if (m.insts[m.blocks[b].body[at]].sub != Barrier_Workgroup)
                        continue;
                    settle_recs(blk_recs, blk_pending);
                    for (uint32_t w = 0; w < nw; w++)
                        blk_covered[w] |= blk_pending[w];
                    snaps.push_back({b, at * 2u + 1u, blk_covered});
                    continue;
                }
                const Site& s = sites[si];
                if (m.insts[s.id].flags & IF_LdsSyncWorkgroup) {
                    settle_recs(blk_recs, blk_pending);
                    for (uint32_t w = 0; w < nw; w++)
                        blk_covered[w] |= blk_pending[w];
                    snaps.push_back({b, at * 2u, blk_covered});
                }
                if (s.kind == 2 && (s.w == 4 || s.w == 8) && s.v.known && !s.v.shared)
                    record_write(s, blk_recs);
            }
        }
    }

    // Mark every word that any Op::LdsRead or Op::LdsAtomic may touch without a dominating barrier covering it.
    std::vector<uint8_t> zero(nw, 0);
    std::vector<const Snap*> dom_snaps;
    for (const Site& s : sites) {
        if (s.kind != 1 && s.kind != 3)
            continue;
        dom_snaps.clear();
        for (const Snap& sn : snaps)
            if ((sn.b == s.b && sn.at < s.at * 2u + 1u) || (sn.b != s.b && g.dominates(sn.b, s.b)))
                dom_snaps.push_back(&sn);
        auto word_covered = [&](uint32_t w) -> bool {
            for (const Snap* sn : dom_snaps)
                if (sn->words[w])
                    return true;
            return false;
        };
        if (s.v.known && !s.v.shared) {
            const std::vector<uint32_t>& addr_t = tabs[s.v.tab];
            for (uint32_t t = 0; t < threads; t++) {
                if (s.active != ~0u && !tabs[s.active][t])
                    continue;
                uint32_t dw[2];
                uint8_t mk[2];
                const int k = footprint(addr_t[t] + s.off, s.w, dw, mk);
                for (int e = 0; e < k; e++)
                    if (dw[e] < nw && !word_covered(dw[e]))
                        zero[dw[e]] = 1;
            }
            continue;
        }
        if (s.loop_idx >= 0 && !s.iter_addrs.empty()) {
            bool all_ok = true;
            for (const LaneVal& iv : s.iter_addrs)
                if (!iv.known || iv.shared) {
                    all_ok = false;
                    break;
                }
            if (all_ok) {
                for (size_t it = 0; it < s.iter_addrs.size(); it++) {
                    const std::vector<uint32_t>& addr_t = tabs[s.iter_addrs[it].tab];
                    const uint32_t act = s.kind == 1 ? ~0u : s.iter_acts[it];
                    for (uint32_t t = 0; t < threads; t++) {
                        if (act != ~0u && !tabs[act][t])
                            continue;
                        uint32_t dw[2];
                        uint8_t mk[2];
                        const int k = footprint(addr_t[t] + s.off, s.w, dw, mk);
                        for (int e = 0; e < k; e++)
                            if (dw[e] < nw && !word_covered(dw[e]))
                                zero[dw[e]] = 1;
                    }
                }
                continue;
            }
        }
        uint64_t lo = 0, hi = uint64_t(nw) * 4;
        if (s.v.known && range_of(s, lo, hi)) {
            const uint32_t w0 = uint32_t(std::min<uint64_t>(nw, lo / 4));
            const uint32_t w1 = uint32_t(std::min<uint64_t>(nw, (hi + 3) / 4));
            for (uint32_t w = w0; w < w1; w++)
                if (!word_covered(w))
                    zero[w] = 1;
            continue;
        }
        const ValueId addr = m.insts[s.id].args[0];
        const uint64_t umax = m.insts[addr].umax;
        const uint32_t end = umax < 0xffffffffull ? uint32_t(std::min<uint64_t>(nw, (umax + s.off + s.w + 3) / 4)) : nw;
        for (uint32_t w = 0; w < end; w++)
            if (!word_covered(w))
                zero[w] = 1;
    }

    for (uint32_t w = 0; w < nw;) {
        if (!zero[w]) {
            w++;
            continue;
        }
        uint32_t e = w;
        while (e < nw && zero[e])
            e++;
        m.lds_zero_ranges.push_back({w, e});
        w = e;
    }
    while (m.lds_zero_ranges.size() > 8) {
        size_t best = 0;
        for (size_t j = 1; j + 1 < m.lds_zero_ranges.size(); j++)
            if (m.lds_zero_ranges[j + 1].first - m.lds_zero_ranges[j].second <
                m.lds_zero_ranges[best + 1].first - m.lds_zero_ranges[best].second)
                best = j;
        m.lds_zero_ranges[best].second = m.lds_zero_ranges[best + 1].second;
        m.lds_zero_ranges.erase(m.lds_zero_ranges.begin() + long(best) + 1);
    }
    m.lds_zero_computed = true;
}

// Repair single-lane constant LDS reduction initializers guarded by a data-dependent outer EXEC mask
// (`exec = outer_exec && single_lane_pred`, e.g., `if (is_water) { if (tid == 0) { lds[0] = 0; lds[1] = -1; } ...
// atomicMin/Max }`). When the designated single lane is culled by `outer_exec` while other lanes in the single-wave
// group remain active, no invocation initializes the LDS word, leaving stale or zero-initialized memory (breaking e.g.
// `UMin` whose identity is `0xFFFFFFFF`, or a second pass reusing the same LDS slots). Rewriting the store guard to
// `LaneId == MaskFirstOne(MaskFromLane(outer_exec))` keeps exactly one dynamic writer (zero data race), stays
// bit-exact whenever the original lane is active, and guarantees initialization whenever any lane in `outer_exec` runs.
void LdsPass::repair_culled_identity_inits() {
    if (m.stage != Stage::compute || m.compute_shell || m.builder || !m.lds_bytes || !threads || threads > W)
        return;
    const uint32_t nw = (m.lds_bytes + 3u) / 4u;
    if (!nw || sites.empty())
        return;

    // Identify blocks inside any natural loop so we never re-initialize an accumulator across loop iterations.
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<uint8_t> in_any_loop(nb, 0);
    for (uint64_t edge : g.back) {
        const BlockId from = BlockId(edge >> 32), to = BlockId(edge & 0xffffffffu);
        if (from >= nb || to >= nb || m.blocks[from].dead || m.blocks[to].dead)
            continue;
        std::vector<BlockId> stk = {from};
        in_any_loop[to] = 1;
        if (!in_any_loop[from]) {
            in_any_loop[from] = 1;
            while (!stk.empty()) {
                const BlockId x = stk.back();
                stk.pop_back();
                if (x == to)
                    continue;
                for (BlockId p : m.blocks[x].preds) {
                    if (p < nb && !m.blocks[p].dead && !in_any_loop[p] && g.dominates(to, p)) {
                        in_any_loop[p] = 1;
                        stk.push_back(p);
                    }
                }
            }
        }
    }

    auto const_dword_of = [&](const Site& s, uint32_t& dw) -> bool {
        if (s.w != 4 || !s.v.known || s.v.shared)
            return false;
        const auto& tv = tabs[s.v.tab];
        const uint32_t a0 = tv[0] + s.off;
        if ((a0 & 3u) != 0u)
            return false;
        for (uint32_t t = 1; t < threads; t++)
            if (tv[t] + s.off != a0)
                return false;
        dw = a0 >> 2;
        return dw < nw;
    };

    auto atomic_identity_matches = [](AtomicOp op, uint32_t c) -> bool {
        switch (op) {
        case AtomicOp::UMin:
        case AtomicOp::And:
            return c == 0xffffffffu;
        case AtomicOp::UMax:
        case AtomicOp::Or:
        case AtomicOp::Add:
            return c == 0u;
        case AtomicOp::SMin:
            return c == 0x7fffffffu;
        case AtomicOp::SMax:
            return c == 0x80000000u;
        default:
            return false;
        }
    };

    auto dominates_site = [&](const Site& a, const Site& b) -> bool {
        return (a.b == b.b && a.at < b.at) || (a.b != b.b && g.dominates(a.b, b.b));
    };

    auto site_may_touch_dw = [&](const Site& q, uint32_t dw) -> bool {
        if (!q.v.known || q.v.shared)
            return true;
        const auto& tv = tabs[q.v.tab];
        for (uint32_t t = 0; t < threads; t++) {
            if (q.active != ~0u && !tabs[q.active][t])
                continue;
            uint32_t dws[2];
            uint8_t mks[2];
            const int k = footprint(tv[t] + q.off, q.w, dws, mks);
            for (int e = 0; e < k; e++)
                if (dws[e] == dw)
                    return true;
        }
        return false;
    };

    auto is_single_thread_pred = [&](ValueId v) -> bool {
        ctx = 0;
        const uint32_t tab = lanes_where(v);
        if (tab == ~0u)
            return false;
        uint32_t count = 0;
        for (uint32_t t = 0; t < threads; t++)
            count += tabs[tab][t] != 0;
        return count == 1;
    };

    struct Candidate {
        uint32_t si;
        BlockId b;
        ValueId outer_exec;
    };
    std::vector<Candidate> cands;

    for (uint32_t si = 0; si < sites.size(); si++) {
        const Site& s = sites[si];
        if (s.kind != 2 || in_any_loop[s.b])
            continue;
        uint32_t dw = 0;
        if (!const_dword_of(s, dw))
            continue;
        const IrInst& ins = m.insts[s.id];
        uint32_t c = 0;
        if (!m.is_const32(ins.args[1], c))
            continue;
        const ValueId exec = ins.args[3];
        if (!exec || exec >= m.insts.size() || m.insts[exec].op != Op::LAnd)
            continue;
        const ValueId a = m.insts[exec].args[0], b = m.insts[exec].args[1];
        ValueId outer_exec = 0;
        if (is_single_thread_pred(a)) {
            ctx = 0;
            if (lanes_where(b) == ~0u)
                outer_exec = b;
        } else if (is_single_thread_pred(b)) {
            ctx = 0;
            if (lanes_where(a) == ~0u)
                outer_exec = a;
        }
        bool cb = false;
        if (!outer_exec || m.is_const_bool(outer_exec, cb))
            continue;

        // Verify this store initializes `dw` to the exact identity of a dominated atomic reduction under `outer_exec`,
        // with no conflicting atomic op on `dw` before any later dominating non-atomic overwrite.
        bool found_matching_atomic = false;
        bool conflict_found = false;
        for (uint32_t qi = 0; qi < sites.size(); qi++) {
            if (qi == si)
                continue;
            const Site& q = sites[qi];
            if (!dominates_site(s, q) || !site_may_touch_dw(q, dw))
                continue;
            // Skip sites strictly after another dominating non-atomic overwrite of `dw`.
            bool overwritten = false;
            for (uint32_t wi = 0; wi < sites.size(); wi++) {
                if (wi == si || wi == qi || sites[wi].kind != 2)
                    continue;
                uint32_t wdw = 0;
                if (const_dword_of(sites[wi], wdw) && wdw == dw && dominates_site(s, sites[wi]) &&
                    dominates_site(sites[wi], q)) {
                    overwritten = true;
                    break;
                }
            }
            if (overwritten)
                continue;
            if (q.kind == 3) {
                uint32_t qdw = 0;
                const ValueId q_exec = m.insts[q.id].args[3];
                if (!const_dword_of(q, qdw) || qdw != dw || !atomic_identity_matches(q.aop, c) ||
                    (q_exec && !implies(q_exec, outer_exec))) {
                    conflict_found = true;
                    break;
                }
                found_matching_atomic = true;
            }
        }
        if (found_matching_atomic && !conflict_found)
            cands.push_back({si, s.b, outer_exec});
    }
    if (cands.empty())
        return;

    // Find or materialize EntryKind::LaneId (0..W-1; equals linear thread id in a single-wave group).
    ValueId lane_id = 0;
    for (ValueId ev : m.entry_values) {
        if (ev < m.insts.size() && m.insts[ev].op == Op::Entry &&
            EntryKind(m.insts[ev].imm & 0xffu) == EntryKind::LaneId) {
            lane_id = ev;
            break;
        }
    }
    if (!lane_id) {
        IrInst lid;
        lid.op = Op::Entry;
        lid.ty = Ty::U32;
        lid.imm = uint64_t(EntryKind::LaneId);
        lid.scope = Scope::Thread;
        lid.block = 0;
        lid.umin = 0;
        lid.umax = W - 1;
        lane_id = ValueId(m.insts.size());
        m.insts.push_back(lid);
        m.entry_values.push_back(lane_id);
        is_entry.push_back(1);
    }

    // Group candidates by (block, outer_exec) so multiple identity stores (e.g. LDS[0]=0, LDS[4]=-1) share one
    // MaskFromLane + MaskFirstOne + ICmp sequence inserted right before the earliest store in the block.
    struct Group {
        BlockId b;
        ValueId outer_exec;
        uint32_t first_at;
        std::vector<uint32_t> site_indices;
    };
    std::vector<Group> groups;
    for (const Candidate& cand : cands) {
        Group* grp = nullptr;
        for (Group& g_item : groups) {
            if (g_item.b == cand.b && g_item.outer_exec == cand.outer_exec) {
                grp = &g_item;
                break;
            }
        }
        if (!grp) {
            groups.push_back({cand.b, cand.outer_exec, sites[cand.si].at, {cand.si}});
        } else {
            grp->first_at = std::min(grp->first_at, sites[cand.si].at);
            grp->site_indices.push_back(cand.si);
        }
    }
    // Insert back-to-front per block so body indices stay valid during insertion.
    std::sort(groups.begin(), groups.end(), [](const Group& x, const Group& y) {
        if (x.b != y.b)
            return x.b < y.b;
        return x.first_at > y.first_at;
    });

    for (const Group& grp : groups) {
        const uint32_t pc = sites[grp.site_indices[0]].pc;
        IrInst mfl;
        mfl.op = Op::MaskFromLane;
        mfl.ty = Ty::Mask;
        mfl.args[0] = grp.outer_exec;
        mfl.block = grp.b;
        mfl.orig_pc = pc;
        mfl.scope = Scope::ConsoleWave;
        const ValueId mfl_id = ValueId(m.insts.size());
        m.insts.push_back(mfl);

        IrInst ff1;
        ff1.op = Op::MaskFirstOne;
        ff1.ty = Ty::U32;
        ff1.args[0] = mfl_id;
        ff1.block = grp.b;
        ff1.orig_pc = pc;
        ff1.scope = Scope::ConsoleWave;
        ff1.umin = 0;
        ff1.umax = 0xffffffffu;
        const ValueId ff1_id = ValueId(m.insts.size());
        m.insts.push_back(ff1);

        IrInst cmp;
        cmp.op = Op::ICmp;
        cmp.ty = Ty::B1;
        cmp.sub = uint8_t(CmpPred::EQ);
        cmp.args[0] = lane_id;
        cmp.args[1] = ff1_id;
        cmp.block = grp.b;
        cmp.orig_pc = pc;
        cmp.scope = Scope::Thread;
        const ValueId cmp_id = ValueId(m.insts.size());
        m.insts.push_back(cmp);

        auto& body = m.blocks[grp.b].body;
        body.insert(body.begin() + ptrdiff_t(grp.first_at), {mfl_id, ff1_id, cmp_id});

        for (uint32_t si : grp.site_indices) {
            m.insts[sites[si].id].args[3] = cmp_id;
            sites[si].active = ~0u;
        }
    }
    is_entry.resize(m.insts.size(), 0);

    // Refresh body indices and events[] for subsequent hazard/zero analysis.
    std::unordered_map<ValueId, uint32_t> site_by_id;
    site_by_id.reserve(sites.size());
    for (uint32_t k = 0; k < sites.size(); k++)
        site_by_id[sites[k].id] = k;
    events.assign(m.blocks.size(), {});
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        const auto& body = m.blocks[b].body;
        for (uint32_t pos = 0; pos < body.size(); pos++) {
            const ValueId id = body[pos];
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::Barrier) {
                events[b].push_back({pos, kBarrierEvent});
                continue;
            }
            auto it = site_by_id.find(id);
            if (it != site_by_id.end()) {
                sites[it->second].at = pos;
                events[b].push_back({pos, it->second});
            }
        }
    }
}

void LdsPass::run(PassStats* st) {
    W = uint32_t(m.wave);
    const uint64_t g3 = uint64_t(std::max(1u, m.group[0])) * std::max(1u, m.group[1]) * std::max(1u, m.group[2]);
    threads = m.compute_shell ? W : g3 <= kMaxThreads ? uint32_t(g3) : 0u;
    is_entry.assign(m.insts.size(), 0);
    for (ValueId id : m.entry_values)
        is_entry[id] = 1;
    detect_bounded_loops();
    collect_sites();
    repair_culled_identity_inits();
    check_colliding_writes();
    synced.assign(sites.size(), 0);
    synced_after.assign(sites.size(), 0);
    if (sites.size() <= 4096) {
        site_disjoint_n = sites.size();
        site_disjoint.assign(site_disjoint_n * site_disjoint_n, 0);
    }
    interesting_idx.assign(m.blocks.size(), ~0u);
    interesting_blks.clear();
    auto mark_interesting = [&](BlockId b) {
        if (b < m.blocks.size() && !m.blocks[b].dead && interesting_idx[b] == ~0u) {
            interesting_idx[b] = uint32_t(interesting_blks.size());
            interesting_blks.push_back(b);
        }
    };
    for (uint32_t b = 0; b < m.blocks.size(); b++)
        if (!events[b].empty())
            mark_interesting(b);
    for (const Site& s : sites)
        if (s.v.shared && !is_entry[s.v.shared])
            mark_interesting(m.insts[s.v.shared].block);

    const uint32_t sg = opts.target_subgroup_size ? opts.target_subgroup_size : 32u;
    const bool one_wave = (m.compute_shell ? W : g3) <= W;

    // H3: ask for a barrier per round until every hazard is ordered. Prefer a single post-access barrier after P when
    // P fans out to hazards in >= 2 distinct blocks (cutting k downstream branch barriers to 1, and keeping those
    // branches sync-free for half_form) or when P is group-uniform while a hazard target Q is not (promoting the
    // barrier to group-uniform); never place a non-GU post-barrier in a multi-wave group or when any Q is GU.
    if (!sites.empty()) {
        std::vector<std::vector<uint32_t>> p_targets;
        for (uint32_t round = 0;; round++) {
            const bool greedy = round < kMaxRounds;
            const std::vector<uint8_t> hit = hazard_targets(!greedy, greedy ? &p_targets : nullptr);
            const auto first = std::find(hit.begin(), hit.end(), 1);
            if (first == hit.end())
                break;
            if (!greedy) {
                for (size_t k = 0; k < hit.size(); k++)
                    synced[k] |= hit[k];
                break;
            }
            // Check if a post-access barrier on some P strictly improves barrier count or promotes a non-GU barrier to
            // group-uniform without inflating multi-source writes into multiple barriers.
            // Within a block, always prefer the LAST hazardous site (max sites[pi].at) so a single post-barrier covers
            // all preceding writes in the same block at once.
            std::vector<uint32_t> q_in_blks(sites.size(), 0);
            {
                std::vector<std::vector<BlockId>> q_src_blks(sites.size());
                for (uint32_t pi = 0; pi < sites.size(); pi++) {
                    const BlockId pb = sites[pi].b;
                    for (uint32_t qi : p_targets[pi]) {
                        auto& v = q_src_blks[qi];
                        if (std::find(v.begin(), v.end(), pb) == v.end())
                            v.push_back(pb);
                    }
                }
                for (uint32_t qi = 0; qi < sites.size(); qi++)
                    q_in_blks[qi] = uint32_t(q_src_blks[qi].size());
            }
            uint32_t best_pi = ~0u;
            size_t best_blks = 0;
            bool best_lifted_gu = false;
            for (uint32_t pi = 0; pi < sites.size(); pi++) {
                const auto& qs = p_targets[pi];
                if (qs.empty())
                    continue;
                const bool gu_p = m.blocks[sites[pi].b].group_uniform;
                if (!gu_p && !one_wave)
                    continue;
                std::vector<BlockId> qblks, sole_qblks, sole_ngblks;
                qblks.reserve(qs.size());
                for (uint32_t qi : qs) {
                    const BlockId qb = sites[qi].b;
                    if (std::find(qblks.begin(), qblks.end(), qb) == qblks.end())
                        qblks.push_back(qb);
                    if (q_in_blks[qi] == 1) {
                        if (std::find(sole_qblks.begin(), sole_qblks.end(), qb) == sole_qblks.end())
                            sole_qblks.push_back(qb);
                        if (!m.blocks[qb].group_uniform &&
                            std::find(sole_ngblks.begin(), sole_ngblks.end(), qb) == sole_ngblks.end())
                            sole_ngblks.push_back(qb);
                    }
                }
                // Only lift a non-GU hazard to GU when its sole hazard source sits in this GU block (never turn
                // N writes in N different blocks into N barriers). Similarly for fan-out, require >= 2 sole-source
                // target blocks so 1 post-barrier strictly cuts >= 2 downstream branch barriers.
                const bool lifted_gu = gu_p && !sole_ngblks.empty();
                const bool fanout = (gu_p && sole_qblks.size() >= 2) || (!gu_p && one_wave && sole_ngblks.size() >= 2);
                if (!lifted_gu && !fanout)
                    continue;
                const size_t score_blks = gu_p ? sole_qblks.size() : sole_ngblks.size();
                const bool better =
                    best_pi == ~0u || (lifted_gu && !best_lifted_gu) ||
                    (lifted_gu == best_lifted_gu &&
                     (score_blks > best_blks || (score_blks == best_blks && sites[pi].b == sites[best_pi].b &&
                                                 sites[pi].at > sites[best_pi].at)));
                if (better) {
                    best_pi = pi;
                    best_blks = score_blks;
                    best_lifted_gu = lifted_gu;
                }
            }
            if (best_pi != ~0u) {
                // If multiple hazardous sites in best_pi's block share the hazard, place the post-barrier after the
                // LAST hazardous site in that block so one barrier orders all of them together.
                uint32_t last_in_blk = best_pi;
                const BlockId pb = sites[best_pi].b;
                for (uint32_t pi = 0; pi < sites.size(); pi++) {
                    if (sites[pi].b == pb && !p_targets[pi].empty() && sites[pi].at > sites[last_in_blk].at)
                        last_in_blk = pi;
                }
                synced_after[last_in_blk] = 1;
            } else {
                synced[size_t(first - hit.begin())] = 1;
            }
        }
    }

    bool independent = true;
    for (size_t k = 0; k < sites.size(); k++) {
        if (!synced[k])
            continue;
        const bool gu = m.blocks[sites[k].b].group_uniform;
        const bool workgroup = W > sg || (one_wave && gu);
        m.insts[sites[k].id].flags |= workgroup ? IF_LdsSyncWorkgroup : IF_LdsSyncSubgroup;
        independent = independent && workgroup && gu;
    }
    bool inserted_after = false;
    // Insert post-access Op::Barrier instructions back-to-front per block so body indices remain exact.
    std::vector<uint32_t> after_sites;
    for (uint32_t k = 0; k < sites.size(); k++)
        if (synced_after[k])
            after_sites.push_back(k);
    std::sort(after_sites.begin(), after_sites.end(), [&](uint32_t a, uint32_t b) {
        if (sites[a].b != sites[b].b)
            return sites[a].b < sites[b].b;
        return sites[a].at > sites[b].at;
    });
    std::unordered_set<BlockId> exit_bar_placed;
    for (uint32_t k : after_sites) {
        const Site& s = sites[k];
        // If every hazard of this loop-body site is outside its BoundedLoop and L.exit_blk is group-uniform (with
        // only predecessors inside L), hoist the post-access barrier out of the loop to the start of L.exit_blk.
        // This runs the barrier once instead of K times, keeps the loop sync-free, and lets compute_lds_zero commit
        // all K iterations at L.exit_blk.
        BlockId target_blk = s.b;
        bool at_block_start = false;
        if (s.loop_idx >= 0) {
            const BoundedLoop& L = bounded_loops[size_t(s.loop_idx)];
            bool all_out = true;
            for (const Site& q : sites) {
                if (q.loop_idx == s.loop_idx && conflict(s, q) && !always_disjoint(s, q) &&
                    !disjoint_bounded_loop(s, q)) {
                    all_out = false;
                    break;
                }
            }
            bool exit_only_from_loop = L.exit_blk < m.blocks.size() && !m.blocks[L.exit_blk].dead &&
                                       m.blocks[L.exit_blk].group_uniform && !m.blocks[L.exit_blk].preds.empty();
            if (exit_only_from_loop) {
                for (BlockId pr : m.blocks[L.exit_blk].preds)
                    if (pr >= L.in_loop.size() || !L.in_loop[pr])
                        exit_only_from_loop = false;
            }
            if (all_out && exit_only_from_loop) {
                target_blk = L.exit_blk;
                at_block_start = true;
            }
        }
        if (at_block_start && !exit_bar_placed.insert(target_blk).second)
            continue;
        const bool gu = m.blocks[target_blk].group_uniform;
        const bool workgroup = W > sg || (one_wave && gu);
        independent = independent && workgroup && gu;
        IrInst bar;
        bar.op = Op::Barrier;
        bar.ty = Ty::Void;
        bar.block = target_blk;
        bar.orig_pc = s.pc;
        bar.sub = workgroup ? Barrier_Workgroup : Barrier_Subgroup;
        bar.flags = workgroup ? IF_LdsSyncWorkgroup : IF_LdsSyncSubgroup;
        const ValueId bid = ValueId(m.insts.size());
        m.insts.push_back(bar);
        auto& body = m.blocks[target_blk].body;
        if (at_block_start)
            body.insert(body.begin(), bid);
        else
            body.insert(body.begin() + ptrdiff_t(s.at + 1), bid);
        inserted_after = true;
    }
    if (inserted_after) {
        // Refresh body indices and events[] for compute_lds_zero().
        std::unordered_map<ValueId, uint32_t> site_by_id;
        site_by_id.reserve(sites.size());
        for (uint32_t k = 0; k < sites.size(); k++)
            site_by_id[sites[k].id] = k;
        events.assign(m.blocks.size(), {});
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            const auto& body = m.blocks[b].body;
            for (uint32_t pos = 0; pos < body.size(); pos++) {
                const ValueId id = body[pos];
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::Barrier) {
                    events[b].push_back({pos, kBarrierEvent});
                    continue;
                }
                auto it = site_by_id.find(id);
                if (it != site_by_id.end()) {
                    sites[it->second].at = pos;
                    events[b].push_back({pos, it->second});
                }
            }
        }
    }
    m.lds_wave_independent = independent;

    uint32_t in_bounds = 0;
    mark_bounds(in_bounds);
    compute_lds_zero();
    if (st) {
        st->lds_total = uint32_t(sites.size());
        st->lds_in_bounds = in_bounds;
        st->lds_wave_independent = independent;
    }
}

} // namespace xlat::ir::lds_detail

namespace xlat::ir {

void pass_lds(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st) {
    m.passes_run |= Pass_Lds;
    m.lds_wave_independent = !m.uses_lds;
    if (!m.uses_lds) {
        if (st)
            st->lds_wave_independent = true;
        return;
    }
    lds_detail::LdsPass(m, g, opts).run(st);
}

} // namespace xlat::ir
