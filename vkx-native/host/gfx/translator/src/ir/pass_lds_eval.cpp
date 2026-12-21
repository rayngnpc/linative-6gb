// Symbolic lane-address evaluation, known-bits, and site disjointness for pass_lds.
#include "ir_eval.h"
#include "known_bits.h"
#include "pass_lds_internal.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace xlat::ir::lds_detail {

void add_known_bits(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, uint32_t& out0, uint32_t& out1) {
    const KnownBits32 r = KnownBits32::add({a0 & ~a1, a1}, {b0 & ~b1, b1});
    out0 = r.zero;
    out1 = r.one;
}

void add_const_known(uint32_t a0, uint32_t a1, uint32_t c, uint32_t& out0, uint32_t& out1) {
    add_known_bits(a0, a1, ~c, c, out0, out1);
}

// Greatest fixed-point known-0 / known-1 bit masks for all 32-bit IR values (handles Phi cycles & LaneSelects;
// sound on host because the writer lowers Op::Undef to 0 at spv_emit_ctx.cpp:247-256 and spv_outline.cpp:84, and every
// known bit holds across all lanes, waves, and iterations).
void compute_known_bits(const IrModule& m, std::vector<uint32_t>& out_k0, std::vector<uint32_t>& out_k1) {
    const size_t n = m.insts.size();
    const bool has_ranges = (m.passes_run & Pass_Uniformity) != 0;
    out_k0.assign(n, 0);
    out_k1.assign(n, 0);
    std::vector<uint8_t> seen(n, 0);
    auto set_init = [&](ValueId id, uint32_t k0, uint32_t k1) {
        out_k0[id] = k0 & ~k1;
        out_k1[id] = k1;
        seen[id] = 1;
    };
    for (ValueId id = 1; id < n; id++) {
        const IrInst& x = m.insts[id];
        if (x.flags & IF_Dead)
            continue;
        uint32_t kc = 0;
        if (m.is_const32(id, kc)) {
            set_init(id, ~kc, kc);
        } else if (x.op == Op::Undef) {
            // Host writer guarantees Op::Undef -> constant 0 (spv_emit_ctx.cpp:247-256, spv_outline.cpp:84).
            set_init(id, ~0u, 0u);
        } else if (x.op == Op::Entry) {
            uint32_t k0 = 0;
            if (has_ranges && x.umax < 0xffffffffu) {
                const uint32_t lz = x.umax ? uint32_t(std::countl_zero(x.umax)) : 32u;
                k0 = lz == 32u ? ~0u : (lz ? (~0u << (32u - lz)) : 0u);
            }
            set_init(id, k0, 0u);
        }
    }
    for (ValueId id : m.entry_values)
        if (id && id < n && !(m.insts[id].flags & IF_Dead) && !seen[id])
            set_init(id, 0u, 0u);
    auto get = [&](ValueId id, uint32_t& a0, uint32_t& a1) -> bool {
        if (!id || id >= n || !seen[id]) {
            a0 = a1 = 0;
            return false;
        }
        a0 = out_k0[id];
        a1 = out_k1[id];
        return true;
    };
    bool converged = false;
    for (int round = 0; round < 48; round++) {
        bool changed = false;
        auto eval_one = [&](ValueId id) {
            const IrInst& x = m.insts[id];
            if ((x.flags & IF_Dead) || x.op == Op::Const32 || x.op == Op::Undef || x.op == Op::Entry)
                return;
            uint32_t k0 = 0, k1 = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0, c0 = 0;
            bool ok = true;
            switch (x.op) {
            case Op::Copy:
            case Op::Bitcast:
                ok = get(x.args[0], k0, k1);
                break;
            case Op::Phi: {
                if (x.extra.empty()) {
                    k0 = k1 = 0;
                    break;
                }
                k0 = ~0u;
                k1 = ~0u;
                bool any = false;
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                    if (x.extra[k + 1] < m.blocks.size() && m.blocks[x.extra[k + 1]].dead)
                        continue;
                    if (get(x.extra[k], a0, a1)) {
                        k0 &= a0;
                        k1 &= a1;
                        any = true;
                    }
                }
                if (!any) {
                    k0 = k1 = 0;
                    ok = false;
                }
                break;
            }
            case Op::Select:
            case Op::LaneSelect: {
                const bool ok1 = get(x.args[1], a0, a1);
                const bool ok2 = get(x.args[2], b0, b1);
                if (ok1 && ok2) {
                    k0 = a0 & b0;
                    k1 = a1 & b1;
                } else {
                    ok = false;
                }
                break;
            }
            case Op::IShl:
                if (m.is_const32(x.args[1], c0)) {
                    c0 &= 31u;
                    get(x.args[0], a0, a1);
                    k0 = (a0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                    k1 = a1 << c0;
                }
                break;
            case Op::ILShr:
                if (m.is_const32(x.args[1], c0)) {
                    c0 &= 31u;
                    get(x.args[0], a0, a1);
                    k0 = (a0 >> c0) | (c0 ? (~0u << (32u - c0)) : 0u);
                    k1 = a1 >> c0;
                }
                break;
            case Op::IAnd:
                get(x.args[0], a0, a1);
                get(x.args[1], b0, b1);
                k0 = a0 | b0;
                k1 = a1 & b1;
                break;
            case Op::IOr:
                get(x.args[0], a0, a1);
                get(x.args[1], b0, b1);
                k0 = a0 & b0;
                k1 = a1 | b1;
                break;
            case Op::IXor:
                get(x.args[0], a0, a1);
                get(x.args[1], b0, b1);
                k0 = (a0 & b0) | (a1 & b1);
                k1 = (a0 & b1) | (a1 & b0);
                break;
            case Op::IAdd:
                get(x.args[0], a0, a1);
                get(x.args[1], b0, b1);
                add_known_bits(a0, a1, b0, b1, k0, k1);
                break;
            case Op::ILshlAdd:
                if (m.is_const32(x.args[1], c0)) {
                    c0 &= 31u;
                    get(x.args[0], a0, a1);
                    const uint32_t s0 = (a0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                    const uint32_t s1 = a1 << c0;
                    get(x.args[2], b0, b1);
                    add_known_bits(s0, s1, b0, b1, k0, k1);
                }
                break;
            case Op::IAddLshl:
                if (m.is_const32(x.args[2], c0)) {
                    c0 &= 31u;
                    get(x.args[0], a0, a1);
                    get(x.args[1], b0, b1);
                    uint32_t s0 = 0, s1 = 0;
                    add_known_bits(a0, a1, b0, b1, s0, s1);
                    k0 = (s0 << c0) | (c0 ? ((1u << c0) - 1u) : 0u);
                    k1 = s1 << c0;
                }
                break;
            case Op::IMul: {
                get(x.args[0], a0, a1);
                get(x.args[1], b0, b1);
                const uint32_t tz =
                    std::min<uint32_t>(32u, uint32_t(std::countr_zero(~a0)) + uint32_t(std::countr_zero(~b0)));
                k0 = tz >= 32u ? ~0u : (tz ? ((1u << tz) - 1u) : 0u);
                break;
            }
            default: {
                auto get_kb = [&](ValueId v) {
                    uint32_t z = 0, o = 0;
                    get(v, z, o);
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
                        r = KnownBits32::bit_or(KnownBits32::shl_const(get_kb(x.args[0]), c0), get_kb(x.args[2]));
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
                    break;
                }
                k0 = r.zero;
                k1 = r.one;
            } break;
            }
            if (has_ranges && x.umax < 0xffffffffu) {
                const uint32_t lz = x.umax ? uint32_t(std::countl_zero(x.umax)) : 32u;
                k0 |= (lz == 32u ? ~0u : (lz ? (~0u << (32u - lz)) : 0u));
            }
            k0 &= ~k1;
            if (!ok) {
                if (seen[id] && (out_k0[id] != 0 || out_k1[id] != 0)) {
                    out_k0[id] = out_k1[id] = 0;
                    changed = true;
                }
                return;
            }
            if (!seen[id] || out_k0[id] != k0 || out_k1[id] != k1) {
                out_k0[id] = k0;
                out_k1[id] = k1;
                seen[id] = 1;
                changed = true;
            }
        };
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId pid : m.blocks[b].phis)
                eval_one(pid);
            for (ValueId id : m.blocks[b].body)
                eval_one(id);
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    // S1: if convergence stopped early or any live Phi still skipped an unseen live-pred edge, take all-unknown.
    if (converged) {
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId pid : m.blocks[b].phis) {
                const IrInst& ph = m.insts[pid];
                if (ph.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                    if (ph.extra[k + 1] < m.blocks.size() && m.blocks[ph.extra[k + 1]].dead)
                        continue;
                    const ValueId in = ph.extra[k];
                    if (!in || in >= n || !seen[in]) {
                        converged = false;
                        break;
                    }
                }
                if (!converged)
                    break;
            }
            if (!converged)
                break;
        }
    }
    if (!converged) {
        out_k0.assign(n, 0);
        out_k1.assign(n, 0);
        return;
    }
    for (ValueId id = 1; id < n; id++)
        if (!seen[id])
            out_k0[id] = out_k1[id] = 0;
}

// Value-independent disjointness (H7): holds for every possible runtime value of both sites' addresses
// across all lanes, waves, and loop iterations (independent of one_instance).
bool always_disjoint(const Site& p, const Site& q) {
    // H7a: known-bits differ in a dword-invariant bit (bit >= 2 for w!=8, bit >= 3 for 8B-aligned w==8).
    const uint32_t cm = p.align_mask & q.align_mask;
    if (cm && (((p.k0 & q.k1) | (p.k1 & q.k0)) & cm))
        return true;
    // H7b: pass_uniformity unsigned byte intervals do not overlap.
    if (p.has_f_range && q.has_f_range && (p.f_hi <= q.f_lo || q.f_hi <= p.f_lo))
        return true;
    // H7c: exact no-wrap constant stride (e.g. 12*idx + {20,24,28}) with distinct dword residues mod stride_k/4.
    if (p.stride_k && p.stride_k == q.stride_k && p.stride_rem != q.stride_rem)
        return true;
    // H7d: lane-private modulo-M dword stride (M a power of 2 >= threads, 4*M | 2^32): distinct threads never collide.
    if (p.lane_priv_mod && p.lane_priv_mod == q.lane_priv_mod && p.lane_priv_off == q.lane_priv_off)
        return true;
    return false;
}

bool commutative(AtomicOp op) {
    switch (op) {
    case AtomicOp::Add:
    case AtomicOp::And:
    case AtomicOp::Or:
    case AtomicOp::UMin:
    case AtomicOp::UMax:
    case AtomicOp::SMin:
    case AtomicOp::SMax:
        return true;
    default:
        return false;
    }
}

// H1 (b)
bool conflict(const Site& p, const Site& q) {
    if (p.kind == 1 && q.kind == 1)
        return false;
    if (p.kind == 3 && q.kind == 3 && !p.rtn && !q.rtn && p.aop == q.aop && commutative(p.aop))
        return false;
    return true;
}

uint32_t LdsPass::intern(std::vector<uint32_t> t) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t x : t)
        h = (h ^ x) * 1099511628211ull;
    auto& bucket = tab_by_hash[h];
    for (uint32_t k : bucket)
        if (tabs[k] == t)
            return k;
    bucket.push_back(uint32_t(tabs.size()));
    tabs.push_back(std::move(t));
    return uint32_t(tabs.size() - 1);
}

uint8_t LdsPass::align_of(ValueId id, int depth) {
    if (!id || id >= m.insts.size() || depth > kMaxDepth)
        return 0;
    const IrInst& ins = m.insts[id];
    uint32_t k = 0;
    auto cz = [](uint32_t x) { return uint8_t(std::min(2, x ? std::countr_zero(x) : 32)); };
    switch (ins.op) {
    case Op::Const32:
        return cz(uint32_t(ins.imm));
    case Op::Copy:
        return align_of(ins.args[0], depth + 1);
    case Op::IShl:
        return m.is_const32(ins.args[1], k) ? uint8_t(std::min(2u, (k & 31) + align_of(ins.args[0], depth + 1))) : 0;
    case Op::IMul:
    case Op::IMul24U:
        if (m.is_const32(ins.args[1], k))
            return uint8_t(std::min(2, cz(k) + align_of(ins.args[0], depth + 1)));
        if (m.is_const32(ins.args[0], k))
            return uint8_t(std::min(2, cz(k) + align_of(ins.args[1], depth + 1)));
        return 0;
    case Op::IAnd:
        return std::max(align_of(ins.args[0], depth + 1), align_of(ins.args[1], depth + 1));
    case Op::IAdd:
    case Op::ISub:
    case Op::IOr:
        return std::min(align_of(ins.args[0], depth + 1), align_of(ins.args[1], depth + 1));
    case Op::IAdd3:
        return std::min(
            {align_of(ins.args[0], depth + 1), align_of(ins.args[1], depth + 1), align_of(ins.args[2], depth + 1)});
    case Op::ILshlAdd:
        if (!m.is_const32(ins.args[1], k))
            return 0;
        return std::min(uint8_t(std::min(2u, (k & 31) + align_of(ins.args[0], depth + 1))),
                        align_of(ins.args[2], depth + 1));
    default:
        return 0;
    }
}

// H2: a value the same in every lane of the wave (that both accesses read one instance of it is hazard_targets').
LaneVal LdsPass::shared_term(ValueId id, int depth) {
    const IrInst& ins = m.insts[id];
    if (ins.scope < Scope::ConsoleWave || ins.ty != Ty::U32)
        return {};
    return {true, id, align_of(id, depth), intern(std::vector<uint32_t>(threads, 0u))};
}

LaneVal LdsPass::eval(ValueId id, int depth) {
    if (!id || id >= m.insts.size() || depth > kMaxDepth || threads == 0)
        return {};
    const uint64_t key = (uint64_t(ctx) << 32) | id;
    const bool using_subst = subst != 0 || loop_u32_subst != nullptr;
    auto& mm = using_subst ? memo_subst : memo;
    if (auto it = mm.find(key); it != mm.end())
        return it->second.first == 2 ? it->second.second : LaneVal{}; // in progress: a cycle of values, unknown
    mm[key] = {1, {}};
    LaneVal r;
    if (subst && id == subst) {
        r = table(std::vector<uint32_t>(threads, subst_val));
    } else if (loop_u32_subst) {
        if (auto it = loop_u32_subst->find(id); it != loop_u32_subst->end())
            r = {true, 0, 0, it->second, 1};
        else
            r = compute(id, depth);
    } else {
        r = compute(id, depth);
    }
    mm[key] = {2, r};
    return r;
}

LaneVal LdsPass::compute(ValueId id, int depth) {
    const IrInst& ins = m.insts[id];
    // a 32-bit word: an integer, or one that only moves bits (pass_exec_rbw types some register merges f32)
    const bool moves = ins.op == Op::Bitcast || ins.op == Op::LaneSelect || ins.op == Op::Select || ins.op == Op::Phi ||
                       ins.op == Op::Copy || ins.op == Op::Const32;
    if (ins.ty != Ty::U32 && !(ins.ty == Ty::F32 && moves))
        return {};
    switch (ins.op) {
    case Op::Const32:
        return table(std::vector<uint32_t>(threads, uint32_t(ins.imm)));
    case Op::Entry: {
        const EntryKind ek = entry_kind(ins.imm);
        const uint32_t ax = entry_index(ins.imm);
        if (ek == EntryKind::ThreadId && ax < 3 && !m.compute_shell) {
            std::vector<uint32_t> t(threads);
            const uint32_t gx = std::max(1u, m.group[0]), gy = std::max(1u, m.group[1]);
            for (uint32_t i = 0; i < threads; i++)
                t[i] = ax == 0 ? i % gx : ax == 1 ? (i / gx) % gy : i / (gx * gy);
            return table(std::move(t));
        }
        if (ek == EntryKind::LaneId) {
            std::vector<uint32_t> t(threads);
            for (uint32_t i = 0; i < threads; i++)
                t[i] = i % W;
            return table(std::move(t));
        }
        if (ek == EntryKind::MeshStateReg && m.stage == Stage::mesh && !m.compute_shell) {
            std::vector<uint32_t> t(threads);
            for (uint32_t i = 0; i < threads; i++)
                t[i] = (i / W) << 24;
            return table(std::move(t));
        }
        return shared_term(id, depth);
    }
    case Op::Copy:
        return eval(ins.args[0], depth + 1);
    case Op::Bitcast: // the same 32 bits (pass_exec_rbw leaves one where it drops a lane select)
        return m.insts[ins.args[0]].ty == Ty::U32 || m.insts[ins.args[0]].ty == Ty::F32 ? eval(ins.args[0], depth + 1)
                                                                                        : shared_term(id, depth);
    case Op::Extract:
        if (ins.sub == 0 && ins.ty == Ty::U32 && ins.args[0] && ins.args[0] < m.insts.size()) {
            const IrInst& src = m.insts[ins.args[0]];
            if (src.op == Op::IAddCarry || src.op == Op::ISubBorrow) {
                const LaneVal a0 = eval(src.args[0], depth + 1), a1 = eval(src.args[1], depth + 1);
                if (a0.known && a1.known && (!a0.shared || !a1.shared || a0.shared == a1.shared)) {
                    const bool is_sub = src.op == Op::ISubBorrow;
                    std::vector<uint32_t> t(threads);
                    for (uint32_t i = 0; i < threads; i++)
                        t[i] = is_sub ? (tabs[a0.tab][i] - tabs[a1.tab][i]) : (tabs[a0.tab][i] + tabs[a1.tab][i]);
                    LaneVal r = table(std::move(t));
                    const ValueId u = a0.shared ? a0.shared : a1.shared;
                    if (u) {
                        const uint32_t m0 = a0.shared ? a0.mult : 0u;
                        const uint32_t m1 = a1.shared ? a1.mult : 0u;
                        const uint32_t mult = is_sub ? (m0 - m1) : (m0 + m1);
                        if (mult) {
                            const uint8_t zeros = uint8_t(std::countr_zero(mult));
                            r.shared = u;
                            r.mult = mult;
                            r.align = uint8_t(std::min<int>(2, align_of(u, depth) + zeros));
                        }
                    }
                    return r;
                }
            }
        }
        return shared_term(id, depth);
    case Op::Phi: {
        LaneVal r;
        bool any = false;
        for (size_t k = 0; k < ins.extra.size(); k += 2) {
            const BlockId pred = BlockId(ins.extra[k + 1]);
            if (ins.extra[k] == id || m.blocks[pred].dead)
                continue;
            if (ctx && phi_edge_contradicts_ctx(ins.block, pred))
                continue;
            const LaneVal v = eval(ins.extra[k], depth + 1);
            if (!v.known || (any && !(v == r)))
                return shared_term(id, depth);
            r = v, any = true;
        }
        return any ? r : shared_term(id, depth);
    }
    case Op::LaneSelect:
    case Op::Select: {
        if (holds(ins.args[0]))
            return eval(ins.args[1], depth + 1);
        if (ctx && contradicts(ctx, ins.args[0]))
            return eval(ins.args[2], depth + 1);
        const LaneVal a = eval(ins.args[1], depth + 1), b = eval(ins.args[2], depth + 1);
        if (a.known && a == b)
            return a;
        if (a.known && !a.shared && b.known && !b.shared) {
            const uint32_t c_tab = lanes_where(ins.args[0], depth + 1);
            if (c_tab != ~0u) {
                std::vector<uint32_t> t(threads);
                for (uint32_t i = 0; i < threads; i++)
                    t[i] = tabs[c_tab][i] ? tabs[a.tab][i] : tabs[b.tab][i];
                return table(std::move(t));
            }
        }
        return shared_term(id, depth);
    }
    case Op::MbcntLo:
    case Op::MbcntHi: {
        // popcount of the mask's bits below this lane (of lanes 0..31 or 32..63) plus the accumulator
        const LaneVal mk = eval(ins.args[0], depth + 1), acc = eval(ins.args[1], depth + 1);
        if (!mk.known || mk.shared || !acc.known || acc.shared)
            return shared_term(id, depth);
        std::vector<uint32_t> t(threads);
        for (uint32_t i = 0; i < threads; i++) {
            const uint32_t lane = i % W;
            const uint32_t below = ins.op == Op::MbcntLo ? std::min(lane, 32u) : (lane > 32 ? lane - 32 : 0u);
            const uint32_t bits = below >= 32 ? ~0u : (1u << below) - 1u;
            t[i] = uint32_t(std::popcount(tabs[mk.tab][i] & bits)) + tabs[acc.tab][i];
        }
        return table(std::move(t));
    }
    default:
        break;
    }
    const int n = nargs_of(ins);
    uint32_t probe[4] = {};
    uint32_t dummy = 0;
    if (n == 0 || !eval_u32(ins.op, probe, dummy))
        return shared_term(id, depth);
    LaneVal a[4];
    ValueId u = 0; // the shared value of the operands that carry one (one value only)
    bool sh[4] = {};
    for (int k = 0; k < n; k++) {
        a[k] = eval(ins.args[k], depth + 1);
        if (!a[k].known || (a[k].shared && u && a[k].shared != u))
            return shared_term(id, depth);
        if (a[k].shared)
            u = a[k].shared, sh[k] = true;
    }
    // A shared term u * m passes through an operation linear in the operands carrying it, whose other operands in a
    // shift or scale position are constants: IAdd, IAdd3, ISub, IShl and ILshlAdd's shifted and added operands,
    // IAddLshl's summands, IMul by a constant, IMad24U's addend. Its multiplier is the operation on the carrying
    // operands' multipliers (scale operands as they are, added ones 0), less the operation on zeros there.
    uint32_t mult = 1;
    uint8_t ualign = 0;
    if (u) {
        auto constant = [&](int k) {
            const std::vector<uint32_t>& t = tabs[a[k].tab];
            return !sh[k] && std::all_of(t.begin(), t.end(), [&](uint32_t x) { return x == t[0]; });
        };
        const Op op = ins.op;
        bool scale[4] = {};
        bool ok = false;
        switch (op) {
        case Op::IAdd:
        case Op::IAdd3:
        case Op::ISub:
            ok = true;
            break;
        case Op::IShl:
        case Op::ILshlAdd:
            ok = constant(1), scale[1] = true;
            break;
        case Op::IAddLshl:
            ok = constant(2), scale[2] = true;
            break;
        case Op::IMul:
            ok = (sh[0] && constant(1)) || (sh[1] && constant(0));
            scale[0] = !sh[0], scale[1] = !sh[1];
            break;
        case Op::IMad24U:
            ok = !sh[0] && !sh[1];
            break;
        default:
            break;
        }
        if (!ok)
            return shared_term(id, depth);
        uint32_t mv[4] = {}, zv[4] = {}, r1 = 0, r0 = 0;
        for (int k = 0; k < n; k++) {
            const uint32_t c = scale[k] ? tabs[a[k].tab][0] : 0u;
            mv[k] = sh[k] ? a[k].mult : c;
            zv[k] = c;
        }
        eval_u32(op, mv, r1);
        eval_u32(op, zv, r0);
        mult = r1 - r0;
        ualign = align_of(u, depth);
    }
    std::vector<uint32_t> t(threads);
    uint32_t x[4] = {};
    for (uint32_t i = 0; i < threads; i++) {
        for (int k = 0; k < n; k++)
            x[k] = tabs[a[k].tab][i];
        eval_u32(ins.op, x, t[i]);
    }
    LaneVal r = table(std::move(t));
    if (u) {
        const uint8_t zeros = uint8_t(mult ? std::countr_zero(mult) : 32);
        r.shared = u, r.mult = mult;
        r.align = uint8_t(std::min(2, ualign + zeros));
    }
    return r;
}

// Mask `inner`'s lanes are among `outer`'s: the same mask, all lanes, or `inner` narrowed from it (an and, a ballot of
// a condition including outer's lane bit, an or or a Phi of such masks).
bool LdsPass::within(ValueId inner, ValueId outer, int depth) const {
    bool all = false;
    if (inner == outer || (m.is_const_mask(outer, all) && all))
        return true;
    if (!inner || depth > kMaxDepth)
        return false;
    const IrInst& i = m.insts[inner];
    if (i.op == Op::MaskAnd)
        return within(i.args[0], outer, depth + 1) || within(i.args[1], outer, depth + 1);
    if (i.op == Op::MaskAndN2)
        return within(i.args[0], outer, depth + 1);
    if (i.op == Op::MaskOr)
        return within(i.args[0], outer, depth + 1) && within(i.args[1], outer, depth + 1);
    if (i.op == Op::MaskFromLane) // a ballot of a condition one of whose conjuncts is outer's lane bit
        return ballot_within(i.args[0], outer, depth + 1);
    // A Phi of masks within outer, a launch value: its entry values are, and so is each value round a back edge given
    // that the Phi is (induction on its instances; outer has one).
    if (i.op == Op::Phi && outer < is_entry.size() && is_entry[outer]) {
        if (std::find(assumed.begin(), assumed.end(), inner) != assumed.end())
            return true;
        assumed.push_back(inner);
        bool ok = true;
        for (size_t k = 0; k + 1 < i.extra.size() && ok; k += 2)
            ok = within(i.extra[k], outer, depth + 1);
        assumed.pop_back();
        return ok;
    }
    return false;
}

bool LdsPass::ballot_within(ValueId b, ValueId outer, int depth) const {
    if (!b || depth > kMaxDepth)
        return false;
    const IrInst& i = m.insts[b];
    if (i.op == Op::LAnd)
        return ballot_within(i.args[0], outer, depth + 1) || ballot_within(i.args[1], outer, depth + 1);
    return i.op == Op::MaskLaneBit && within(i.args[0], outer, depth + 1);
}

// Lane condition a implies lane condition c (H2's addresses are those of the lanes the access is made in: a lane
// select on a condition its exec implies is its new value there; the two read one instance, since the select's
// definition lies between them on every path, ir.h's dominance): c is a, a conjunct of a, the bit of a mask a's mask
// was narrowed from, or true; a ballot read back is its condition (inverse ballot, valid in every mode).
bool LdsPass::implies(ValueId a, ValueId c, int depth) const {
    bool on = false;
    if (m.is_const_bool(c, on))
        return on;
    if (!a || !c || depth > kMaxDepth)
        return false;
    if (a == c)
        return true;
    const IrInst &ai = m.insts[a], &ci = m.insts[c];
    if (ci.op == Op::MaskLaneBit) {
        bool all = false;
        if ((m.is_const_mask(ci.args[0], all) && all) || (ai.op == Op::MaskLaneBit && within(ai.args[0], ci.args[0])))
            return true;
        if (m.insts[ci.args[0]].op == Op::MaskFromLane && implies(a, m.insts[ci.args[0]].args[0], depth + 1))
            return true;
    }
    if (ci.op == Op::LAnd)
        return implies(a, ci.args[0], depth + 1) && implies(a, ci.args[1], depth + 1);
    if (ai.op == Op::LAnd)
        return implies(ai.args[0], c, depth + 1) || implies(ai.args[1], c, depth + 1);
    if (ai.op == Op::MaskLaneBit && m.insts[ai.args[0]].op == Op::MaskFromLane)
        return implies(m.insts[ai.args[0]].args[0], c, depth + 1);
    return false;
}

bool LdsPass::contradicts(ValueId a, ValueId c, int depth) const {
    if (!a || !c || depth > kMaxDepth)
        return false;
    bool on = false;
    if (m.is_const_bool(c, on))
        return !on;
    const IrInst &ai = m.insts[a], &ci = m.insts[c];
    if (ai.op == Op::Copy)
        return contradicts(ai.args[0], c, depth + 1);
    if (ci.op == Op::Copy)
        return contradicts(a, ci.args[0], depth + 1);
    if (ai.op == Op::LNot && implies(c, ai.args[0], depth + 1))
        return true;
    if (ci.op == Op::LNot && implies(a, ci.args[0], depth + 1))
        return true;
    if (ci.op == Op::LAnd)
        return contradicts(a, ci.args[0], depth + 1) || contradicts(a, ci.args[1], depth + 1);
    if (ai.op == Op::LAnd)
        return contradicts(ai.args[0], c, depth + 1) || contradicts(ai.args[1], c, depth + 1);
    return false;
}

// An access's address in the lanes it is made in (active_lanes: a write or an atomic; or a read's, whose hazards
// only its active lanes see) or in every lane (a read's bound: the host makes it in every lane).
LaneVal LdsPass::address(const IrInst& ins, bool active_lanes) {
    ctx = 0;
    if (active_lanes) {
        ctx = ins.op == Op::LdsRead ? ins.args[1] : ins.args[3];
    }
    const LaneVal v = eval(ins.args[0]);
    ctx = 0;
    return v;
}

// H4: the threads an access may be made in. Its exec condition is evaluated per thread (ballots read back, and, or,
// not, integer compares of per-thread values), in the lanes the access is made in (ctx): exact in every lane whose
// exec holds, so a thread it finds false makes no access (a read is made there on the host, but its value is
// discarded and it changes nothing). ~0u: not shown, every thread.
uint32_t LdsPass::lanes_of(const IrInst& ins) {
    ctx = ins.op == Op::LdsRead ? ins.args[1] : ins.args[3];
    const uint32_t r = lanes_may(ctx);
    ctx = 0;
    return r;
}

// The threads where cond may hold (an upper bound: an and is bounded by each side it shows; ~0u: every thread).
uint32_t LdsPass::lanes_may(ValueId c, int depth) {
    if (!c || depth > kMaxDepth || threads == 0)
        return ~0u;
    const IrInst& i = m.insts[c];
    auto meet = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a == ~0u || b == ~0u)
            return a == ~0u ? b : a;
        std::vector<uint32_t> t(threads);
        for (uint32_t k = 0; k < threads; k++)
            t[k] = tabs[a][k] & tabs[b][k];
        return intern(std::move(t));
    };
    if (i.op == Op::LAnd)
        return meet(lanes_may(i.args[0], depth + 1), lanes_may(i.args[1], depth + 1));
    {
        auto join = [&](uint32_t a, uint32_t b) -> uint32_t {
            if (a == ~0u || b == ~0u)
                return ~0u;
            std::vector<uint32_t> t(threads);
            for (uint32_t k = 0; k < threads; k++)
                t[k] = tabs[a][k] | tabs[b][k];
            return intern(std::move(t));
        };
        if (i.op == Op::Copy)
            return lanes_may(i.args[0], depth + 1);
        if (i.op == Op::Select || i.op == Op::LaneSelect) {
            if (holds(i.args[0]))
                return lanes_may(i.args[1], depth + 1);
            if (ctx && contradicts(ctx, i.args[0]))
                return lanes_may(i.args[2], depth + 1);
            return join(lanes_may(i.args[1], depth + 1), lanes_may(i.args[2], depth + 1));
        }
        if (i.op == Op::Phi) {
            if (loop_b1_subst) {
                if (auto it = loop_b1_subst->find(c); it != loop_b1_subst->end())
                    return it->second;
            }
            uint32_t acc = ~0u;
            bool any = false;
            for (size_t k = 0; k + 1 < i.extra.size(); k += 2) {
                const BlockId pred = BlockId(i.extra[k + 1]);
                if (i.extra[k] == c || m.blocks[pred].dead)
                    continue;
                if (ctx && phi_edge_contradicts_ctx(i.block, pred))
                    continue;
                const uint32_t arm = lanes_may(i.extra[k], depth + 1);
                if (arm == ~0u)
                    return ~0u;
                acc = any ? join(acc, arm) : arm;
                any = true;
            }
            return any ? acc : ~0u;
        }
    }
    if (i.op == Op::MaskLaneBit) {
        const IrInst& mk = m.insts[i.args[0]];
        if (mk.op == Op::MaskFromLane)
            return lanes_may(mk.args[0], depth + 1);
        if (mk.op == Op::MaskAnd) { // a lane bit of an and is the and of the lane bits: through masks of no lane bit
            const ValueId a = mk.args[0], b = mk.args[1];
            auto bit = [&](ValueId x) -> uint32_t {
                const IrInst& xi = m.insts[x];
                return xi.op == Op::MaskFromLane ? lanes_may(xi.args[0], depth + 1) : ~0u;
            };
            return meet(bit(a), bit(b));
        }
    }
    return lanes_where(c, depth);
}

uint32_t LdsPass::mask_where(ValueId mk, int depth) {
    if (!mk || depth > kMaxDepth || threads == 0)
        return ~0u;
    bool all = false;
    if (m.is_const_mask(mk, all))
        return intern(std::vector<uint32_t>(threads, all ? 1u : 0u));
    const IrInst& i = m.insts[mk];
    auto both = [&](uint32_t a, uint32_t b, auto f) -> uint32_t {
        if (a == ~0u || b == ~0u)
            return ~0u;
        std::vector<uint32_t> t(threads);
        for (uint32_t k = 0; k < threads; k++)
            t[k] = f(tabs[a][k], tabs[b][k]);
        return intern(std::move(t));
    };
    switch (i.op) {
    case Op::Copy:
        return mask_where(i.args[0], depth + 1);
    case Op::Phi:
        if (loop_mask_subst) {
            if (auto it = loop_mask_subst->find(mk); it != loop_mask_subst->end())
                return it->second;
        }
        return ~0u;
    case Op::MaskEntry:
        // In native compute, every thread 0..threads-1 has its launch exec bit set; in compute_shell, exec_mask varies.
        return !m.compute_shell ? intern(std::vector<uint32_t>(threads, 1u)) : ~0u;
    case Op::MaskFromLane:
        return lanes_where(i.args[0], depth + 1);
    case Op::MaskAnd:
        return both(mask_where(i.args[0], depth + 1), mask_where(i.args[1], depth + 1),
                    [](uint32_t x, uint32_t y) { return x & y; });
    case Op::MaskOr:
        return both(mask_where(i.args[0], depth + 1), mask_where(i.args[1], depth + 1),
                    [](uint32_t x, uint32_t y) { return x | y; });
    case Op::MaskAndN2:
        return both(mask_where(i.args[0], depth + 1), mask_where(i.args[1], depth + 1),
                    [](uint32_t x, uint32_t y) { return x & (y ^ 1u); });
    case Op::MaskNot: {
        const uint32_t a = mask_where(i.args[0], depth + 1);
        return both(a, a, [](uint32_t x, uint32_t) { return x ^ 1u; });
    }
    default:
        return ~0u;
    }
}

uint32_t LdsPass::lanes_where(ValueId c, int depth) {
    if (!c || depth > kMaxDepth || threads == 0)
        return ~0u;
    const IrInst& i = m.insts[c];
    bool on = false;
    if (m.is_const_bool(c, on))
        return intern(std::vector<uint32_t>(threads, on ? 1u : 0u));
    auto both = [&](uint32_t a, uint32_t b, auto f) -> uint32_t {
        if (a == ~0u || b == ~0u)
            return ~0u;
        std::vector<uint32_t> t(threads);
        for (uint32_t k = 0; k < threads; k++)
            t[k] = f(tabs[a][k], tabs[b][k]);
        return intern(std::move(t));
    };
    switch (i.op) {
    case Op::Copy:
        return lanes_where(i.args[0], depth + 1);
    case Op::Phi:
        if (loop_b1_subst) {
            if (auto it = loop_b1_subst->find(c); it != loop_b1_subst->end())
                return it->second;
        }
        return ~0u;
    case Op::LAnd:
        return both(lanes_where(i.args[0], depth + 1), lanes_where(i.args[1], depth + 1),
                    [](uint32_t x, uint32_t y) { return x & y; });
    case Op::LOr:
        return both(lanes_where(i.args[0], depth + 1), lanes_where(i.args[1], depth + 1),
                    [](uint32_t x, uint32_t y) { return x | y; });
    case Op::LNot: {
        const uint32_t a = lanes_where(i.args[0], depth + 1);
        return both(a, a, [](uint32_t x, uint32_t) { return x ^ 1u; });
    }
    case Op::MaskLaneBit:
        return mask_where(i.args[0], depth + 1);
    case Op::Extract:
        if (i.sub == 1 && i.ty == Ty::B1 && i.args[0] && i.args[0] < m.insts.size()) {
            const IrInst& src = m.insts[i.args[0]];
            if (src.op == Op::IAddCarry || src.op == Op::ISubBorrow) {
                const LaneVal a = eval(src.args[0]), b = eval(src.args[1]);
                if (!a.known || !b.known || a.shared || b.shared)
                    return ~0u;
                const bool is_sub = src.op == Op::ISubBorrow;
                const bool is_sgn = src.sub != 0;
                return both(a.tab, b.tab, [&](uint32_t x, uint32_t y) -> uint32_t {
                    if (!is_sub) {
                        const uint32_t r = x + y;
                        return is_sgn ? (((r ^ x) & (r ^ y) & 0x80000000u) != 0) : (r < x);
                    }
                    const uint32_t r = x - y;
                    return is_sgn ? (((x ^ y) & (x ^ r) & 0x80000000u) != 0) : (x < y);
                });
            }
        }
        return ~0u;
    case Op::ICmp: {
        const LaneVal a = eval(i.args[0]), b = eval(i.args[1]);
        if (!a.known || !b.known || a.shared || b.shared)
            return ~0u;
        const bool sgn = (i.sub & 0x10) != 0;
        const CmpPred pr = CmpPred(i.sub & 0xf);
        return both(a.tab, b.tab, [&](uint32_t x, uint32_t y) -> uint32_t {
            const bool lt = sgn ? int32_t(x) < int32_t(y) : x < y, gt = sgn ? int32_t(x) > int32_t(y) : x > y;
            switch (pr) {
            case CmpPred::F:
                return 0;
            case CmpPred::LT:
                return lt;
            case CmpPred::EQ:
                return x == y;
            case CmpPred::LE:
                return !gt;
            case CmpPred::GT:
                return gt;
            case CmpPred::NE:
                return x != y;
            case CmpPred::GE:
                return !lt;
            default:
                return 1;
            }
        });
    }
    default:
        return ~0u;
    }
}

// H5: the bytes [lo, hi) an access may touch in any thread that may make it: its table over those threads, plus the
// shared value's bounds (pass_uniformity's umin/umax) times its multiplier; false where that could leave 2^32 or a
// dword (the footprint names the dword below a misaligned address).
bool LdsPass::range_of(const Site& s, uint64_t& lo, uint64_t& hi) {
    const uint64_t rkey = (uint64_t(s.v.tab) << 32) | s.active;
    uint64_t tlo = ~0ull, thi = 0;
    if (auto it = tab_minmax_memo.find(rkey); it != tab_minmax_memo.end()) {
        tlo = it->second.first;
        thi = it->second.second;
    } else {
        const auto& tv = tabs[s.v.tab];
        if (s.active == ~0u) {
            for (uint32_t t = 0; t < threads; t++) {
                const uint64_t a = tv[t];
                tlo = std::min(tlo, a);
                thi = std::max(thi, a);
            }
        } else {
            const auto& av = tabs[s.active];
            for (uint32_t t = 0; t < threads; t++) {
                if (!av[t])
                    continue;
                const uint64_t a = tv[t];
                tlo = std::min(tlo, a);
                thi = std::max(thi, a);
            }
        }
        tab_minmax_memo.emplace(rkey, std::make_pair(tlo, thi));
    }
    if (tlo > thi) { // no thread makes it
        lo = hi = 0;
        return true;
    }
    uint64_t ulo = 0, uhi = 0;
    if (s.v.shared) {
        const IrInst& u = m.insts[s.v.shared];
        ulo = uint64_t(u.umin) * s.v.mult, uhi = uint64_t(u.umax) * s.v.mult;
    }
    lo = ulo + tlo + s.off;
    hi = uhi + thi + s.off + std::max<uint32_t>(s.w, 4);
    if (hi > 0xffffffffull)
        return false;
    lo &= ~3ull; // the dword below
    return true;
}

// H6: v is no greater (unsigned) than u: u itself, a right shift of it, a minimum or an and with it.
bool LdsPass::non_increasing(ValueId v, ValueId u, int depth) const {
    if (v == u)
        return true;
    if (!v || depth > kMaxDepth)
        return false;
    const IrInst& i = m.insts[v];
    switch (i.op) {
    case Op::Copy:
    case Op::ILShr:
        return non_increasing(i.args[0], u, depth + 1);
    case Op::IMinU:
    case Op::IAnd:
        return non_increasing(i.args[0], u, depth + 1) || non_increasing(i.args[1], u, depth + 1);
    default:
        return false;
    }
}

// H6: a Phi whose every value round a back edge is no greater than the Phi is never above the largest value it
// enters with (by induction on its instances): a constant's, or pass_uniformity's umax.
bool LdsPass::phi_bound(ValueId u, uint32_t& hi) const {
    const IrInst& ph = m.insts[u];
    if (ph.op != Op::Phi)
        return false;
    hi = 0;
    bool entered = false;
    for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
        const ValueId v = ph.extra[k];
        const BlockId from = BlockId(ph.extra[k + 1]);
        if (g.is_back(from, ph.block)) {
            if (!non_increasing(v, u))
                return false;
            continue;
        }
        uint32_t c = 0;
        hi = std::max(hi, m.is_const32(v, c) ? c : m.insts[v].umax);
        entered = true;
    }
    return entered;
}

// H6: p and q apart with the shared value u taken as each of 0..hi in turn (addresses and the lanes that make each
// access evaluated again).
bool LdsPass::apart_for_every_value(const Site& p, const Site& q, ValueId u, uint32_t hi) {
    const std::array<uint32_t, 4> hkey = {p.id, q.id, u, hi};
    if (auto it = h6_memo.find(hkey); it != h6_memo.end())
        return it->second;
    bool ok = true;
    for (uint32_t val = 0; val <= hi && ok; val++) {
        subst = u, subst_val = val;
        memo_subst.clear();
        Site a = p, b = q;
        a.v = address(m.insts[p.id], true), a.active = lanes_of(m.insts[p.id]);
        b.v = address(m.insts[q.id], true), b.active = lanes_of(m.insts[q.id]);
        ok = disjoint(a, b);
    }
    subst = 0;
    memo_subst.clear();
    h6_memo.emplace(hkey, ok);
    return ok;
}

bool LdsPass::phi_edge_contradicts_ctx(BlockId phi_blk, BlockId pred) const {
    if (!ctx || phi_blk >= m.blocks.size() || pred >= m.blocks.size() || phi_blk >= g.blocks.size() ||
        pred >= g.blocks.size())
        return false;
    // Walk strict dominators D of phi_blk (only outside loops so CondBranch c has a single dynamic instance).
    if (g.loops != 0)
        return false;
    for (BlockId d = g.blocks[phi_blk].idom; d != ~0u && d < g.blocks.size() && d < m.blocks.size();
         d = g.blocks[d].idom) {
        const ValueId tid = m.blocks[d].term;
        if (tid && m.insts[tid].op == Op::CondBranch) {
            const IrInst& br = m.insts[tid];
            const ValueId c = br.args[0];
            const BlockId tk = cbranch_taken(br.imm), fl = cbranch_fall(br.imm);
            if (tk != fl) {
                if (tk < m.blocks.size() && m.blocks[tk].preds.size() == 1 && g.dominates(tk, pred) &&
                    !g.dominates(tk, phi_blk) && contradicts(ctx, c))
                    return true;
                if (fl < m.blocks.size() && m.blocks[fl].preds.size() == 1 && g.dominates(fl, pred) &&
                    !g.dominates(fl, phi_blk) && implies(ctx, c))
                    return true;
            }
        }
        if (g.blocks[d].idom == d)
            break;
    }
    return false;
}

bool LdsPass::const_phi_values(ValueId u, std::vector<uint32_t>& vals) const {
    vals.clear();
    if (!u || u >= m.insts.size())
        return false;
    const IrInst& ph = m.insts[u];
    if (ph.op != Op::Phi || ph.ty != Ty::U32 || ph.scope < Scope::ConsoleWave)
        return false;
    if (ph.block < g.blocks.size() && g.blocks[ph.block].header)
        return false;
    for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
        const BlockId pred = BlockId(ph.extra[k + 1]);
        if (pred >= m.blocks.size() || m.blocks[pred].dead)
            continue;
        if (g.is_back(pred, ph.block))
            return false;
        uint32_t c = 0;
        if (!m.is_const32(ph.extra[k], c))
            return false;
        if (std::find(vals.begin(), vals.end(), c) == vals.end()) {
            vals.push_back(c);
            if (vals.size() > 8)
                return false;
        }
    }
    return vals.size() >= 2;
}

ValueId LdsPass::find_const_phi(ValueId root) const {
    if (!root || root >= m.insts.size())
        return 0;
    std::vector<ValueId> wl = {root};
    std::unordered_map<ValueId, uint8_t> vis;
    std::vector<uint32_t> tmp;
    uint32_t budget = 128;
    while (!wl.empty() && budget--) {
        const ValueId cur = wl.back();
        wl.pop_back();
        if (!cur || cur >= m.insts.size() || !vis.emplace(cur, 1).second)
            continue;
        const IrInst& x = m.insts[cur];
        if (x.op == Op::Phi) {
            if (const_phi_values(cur, tmp))
                return cur;
            for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                const BlockId pred = BlockId(x.extra[k + 1]);
                if (pred < m.blocks.size() && !m.blocks[pred].dead && !g.is_back(pred, x.block))
                    wl.push_back(x.extra[k]);
            }
            continue;
        }
        for (int k = 0; k < 4; k++)
            if (x.args[k])
                wl.push_back(x.args[k]);
    }
    return 0;
}

bool LdsPass::apart_for_const_phi(const Site& p, const Site& q, ValueId u, const std::vector<uint32_t>& vals) {
    const std::array<uint32_t, 4> hkey = {p.id, q.id, u, 0x80000000u | uint32_t(vals.size())};
    if (auto it = h6_memo.find(hkey); it != h6_memo.end())
        return it->second;
    bool ok = true;
    for (uint32_t val : vals) {
        subst = u, subst_val = val;
        memo_subst.clear();
        Site a = p, b = q;
        a.v = address(m.insts[p.id], true), a.active = lanes_of(m.insts[p.id]);
        b.v = address(m.insts[q.id], true), b.active = lanes_of(m.insts[q.id]);
        if (!disjoint(a, b)) {
            ok = false;
            break;
        }
    }
    subst = 0;
    memo_subst.clear();
    h6_memo.emplace(hkey, ok);
    return ok;
}

// H2: no two different lanes of one wave touch a common byte with p and q.
bool LdsPass::disjoint(const Site& p, const Site& q) {
    if (!p.v.known || !q.v.known)
        return false;
    if (p.v.shared != q.v.shared || p.v.mult != q.v.mult) // H4/H5: one_lane or whole byte ranges apart
        return one_lane(p, q) || ranges_apart(p, q);
    const std::array<uint64_t, 6> key = {(uint64_t(p.v.tab) << 32) | q.v.tab,   (uint64_t(p.off) << 32) | q.off,
                                         (uint64_t(p.w) << 32) | q.w,           (uint64_t(p.v.shared) << 32) | p.v.mult,
                                         (uint64_t(p.active) << 32) | q.active, (uint64_t(p.v.align) << 8) | q.v.align};
    if (auto it = pair_memo.find(key); it != pair_memo.end())
        return it->second;
    if (one_lane(p, q)) { // H4: no two different lanes of a wave make them
        pair_memo.emplace(key, true);
        return true;
    }
    // The shared term's residue modulo 4 moves every address of both accesses alike; its known zero bits fix it.
    const uint32_t step = p.v.shared ? 1u << std::min(p.v.align, q.v.align) : 4u;
    auto& ts = touch_scratch;
    const std::vector<uint32_t>&tp = tabs[p.v.tab], &tq = tabs[q.v.tab];
    bool ok = true;
    for (uint32_t r = 0; r < 4 && ok; r += step) {
        for (uint32_t w0 = 0; w0 < threads && ok; w0 += W) {
            const uint32_t w1 = std::min(threads, w0 + W);
            ts.clear();
            for (uint32_t t = w0; t < w1; t++) {
                uint32_t dw[2];
                uint8_t mk[2];
                for (int s = 0; s < 2; s++) {
                    const Site& x = s ? q : p;
                    if (x.active != ~0u && !tabs[x.active][t])
                        continue; // H4: this thread makes no access
                    const uint32_t a = r + (s ? tq : tp)[t] + x.off;
                    const int k = footprint(a, x.w, dw, mk);
                    for (int e = 0; e < k; e++)
                        ts.push_back({dw[e], mk[e], uint8_t(t - w0), uint8_t(s)});
                }
            }
            std::sort(ts.begin(), ts.end(), [](const Touch& x, const Touch& y) { return x.dw < y.dw; });
            for (size_t i = 0; i < ts.size() && ok;) {
                size_t j = i;
                // Linear-time per-byte lane summary over touches sharing dword ts[i].dw:
                // -1 = untouched, 0..63 = unique touching lane, 64 = >=2 distinct touching lanes.
                int8_t p_lane[4] = {-1, -1, -1, -1};
                int8_t q_lane[4] = {-1, -1, -1, -1};
                const uint32_t cur_dw = ts[i].dw;
                while (j < ts.size() && ts[j].dw == cur_dw) {
                    const uint8_t mk = ts[j].mask;
                    const int8_t ln = int8_t(ts[j].lane);
                    int8_t* arr = ts[j].side == 0 ? p_lane : q_lane;
                    for (int b = 0; b < 4; b++) {
                        if (mk & (1u << b)) {
                            if (arr[b] < 0)
                                arr[b] = ln;
                            else if (arr[b] != ln)
                                arr[b] = 64;
                        }
                    }
                    j++;
                }
                for (int b = 0; b < 4; b++) {
                    if (p_lane[b] >= 0 && q_lane[b] >= 0 &&
                        (p_lane[b] == 64 || q_lane[b] == 64 || p_lane[b] != q_lane[b])) {
                        ok = false;
                        break;
                    }
                }
                i = j;
            }
        }
    }
    pair_memo.emplace(key, ok);
    return ok;
}

void LdsPass::detect_bounded_loops() {
    bounded_loops.clear();
    const uint32_t nb = uint32_t(m.blocks.size());
    blk_loop.assign(nb, -1);
    if (m.compute_shell || m.builder || !threads || (threads % W) != 0)
        return;

    auto strip_copy = [&](ValueId v) -> ValueId {
        for (int d = 0; d < 8 && v && v < m.insts.size() && m.insts[v].op == Op::Copy; d++)
            v = m.insts[v].args[0];
        return v;
    };
    auto phi_in = [&](const IrInst& pins, BlockId pred) -> ValueId {
        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
            if (pins.extra[k + 1] == pred)
                return strip_copy(pins.extra[k]);
        return 0;
    };

    for (BlockId H : m.rpo) {
        if (H >= nb || H >= g.blocks.size() || m.blocks[H].dead || !g.blocks[H].header)
            continue;
        if (blk_loop[H] >= 0)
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

        // Collect natural loop body (backward BFS from latch stopping at H).
        std::vector<uint8_t> in_loop(nb, 0);
        in_loop[H] = 1;
        std::vector<BlockId> stk;
        if (!in_loop[latch]) {
            in_loop[latch] = 1;
            stk.push_back(latch);
        }
        bool shape_ok = true;
        while (!stk.empty() && shape_ok) {
            const BlockId x = stk.back();
            stk.pop_back();
            if (!g.dominates(H, x)) {
                shape_ok = false;
                break;
            }
            for (BlockId p : m.blocks[x].preds) {
                if (p >= nb || m.blocks[p].dead)
                    continue;
                if (!in_loop[p]) {
                    in_loop[p] = 1;
                    stk.push_back(p);
                }
            }
        }
        if (!shape_ok)
            continue;

        // Require strictly one CFG exit edge leaving the loop (no early breaks) and no nested loops inside.
        BlockId exit_blk = ~0u;
        uint32_t num_exit_edges = 0;
        std::vector<BlockId> loop_blks;
        for (BlockId b : m.rpo) {
            if (b >= nb || !in_loop[b])
                continue;
            if (blk_loop[b] >= 0 || (b != H && b < g.blocks.size() && g.blocks[b].header)) {
                shape_ok = false;
                break;
            }
            loop_blks.push_back(b);
            if (m.blocks[b].succs.empty()) {
                shape_ok = false;
                break;
            }
            for (BlockId s : m.blocks[b].succs) {
                if (s >= nb || m.blocks[s].dead)
                    continue;
                if (!in_loop[s]) {
                    num_exit_edges++;
                    if (exit_blk == ~0u)
                        exit_blk = s;
                    else if (exit_blk != s) {
                        shape_ok = false;
                        break;
                    }
                }
            }
            if (!shape_ok)
                break;
        }
        if (!shape_ok || exit_blk == ~0u || num_exit_edges != 1)
            continue;

        // Find the loop exit branch: either latch-tested MaskAny(MaskAndN2), or (under stage5_opt) a uniform
        // scalar-counted header-tested or latch-tested CondBranch.
        BlockId b_br = ~0u, back_target = ~0u;
        bool header_tested = false;
        const IrBlock& LB = m.blocks[latch];
        if (LB.term && m.insts[LB.term].op == Op::CondBranch &&
            (cbranch_taken(m.insts[LB.term].imm) == H || cbranch_fall(m.insts[LB.term].imm) == H)) {
            b_br = latch;
            back_target = H;
        } else if (LB.preds.size() == 1 && LB.succs.size() == 1 && LB.succs[0] == H && LB.phis.empty()) {
            const BlockId p = LB.preds[0];
            if (p < nb && in_loop[p] && m.blocks[p].term && m.insts[m.blocks[p].term].op == Op::CondBranch) {
                b_br = p;
                back_target = latch;
            }
        } else if (m.blocks[H].term && m.insts[m.blocks[H].term].op == Op::CondBranch) {
            const IrInst& htm = m.insts[m.blocks[H].term];
            const BlockId htk = cbranch_taken(htm.imm), hfl = cbranch_fall(htm.imm);
            if ((htk == exit_blk && hfl < nb && in_loop[hfl]) || (hfl == exit_blk && htk < nb && in_loop[htk])) {
                b_br = H;
                back_target = (htk == exit_blk) ? hfl : htk;
                header_tested = true;
            }
        }
        if (b_br == ~0u)
            continue;
        const IrInst& tm = m.insts[m.blocks[b_br].term];
        const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
        bool back_on_true = false;
        if (tk == back_target && fl == exit_blk)
            back_on_true = true;
        else if (fl == back_target && tk == exit_blk)
            back_on_true = false;
        else
            continue;

        ValueId cnd = strip_copy(tm.args[0]);
        bool inv = false;
        if (cnd && m.insts[cnd].op == Op::LNot) {
            cnd = strip_copy(m.insts[cnd].args[0]);
            inv = true;
        }
        bool is_mask_loop = false;
        ValueId m_next = 0, m_hdr = 0;
        if (!header_tested && cnd && m.insts[cnd].op == Op::MaskAny && (back_on_true != inv)) {
            const ValueId mn = strip_copy(m.insts[cnd].args[0]);
            if (mn && m.insts[mn].op == Op::MaskAndN2) {
                const ValueId mh = strip_copy(m.insts[mn].args[0]);
                if (mh && m.insts[mh].op == Op::Phi && m.insts[mh].block == H && phi_in(m.insts[mh], latch) == mn) {
                    is_mask_loop = true;
                    m_next = mn;
                    m_hdr = mh;
                }
            }
        }
        if (!is_mask_loop && b_br == H)
            header_tested = true;

        // Seed iteration 0 from preheader incoming values of every evaluable header Phi.
        BoundedLoop L;
        L.hdr = H;
        L.pre = pre;
        L.latch = latch;
        L.exit_blk = exit_blk;
        L.in_loop = std::move(in_loop);
        L.blocks = std::move(loop_blks);

        std::unordered_map<ValueId, uint32_t> u32_0, b1_0, mk_0;
        std::vector<std::pair<ValueId, ValueId>> track_u32, track_b1, track_mk;
        ctx = 0;
        for (ValueId pid : m.blocks[H].phis) {
            const IrInst& pins = m.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            const ValueId pv = phi_in(pins, pre);
            const ValueId bv = phi_in(pins, latch);
            if (!pv || !bv)
                continue;
            if (pins.ty == Ty::U32) {
                const LaneVal lv = eval(pv);
                if (lv.known && !lv.shared) {
                    u32_0[pid] = lv.tab;
                    track_u32.push_back({pid, bv});
                }
            } else if (pins.ty == Ty::B1) {
                const uint32_t bt = lanes_where(pv);
                if (bt != ~0u) {
                    b1_0[pid] = bt;
                    track_b1.push_back({pid, bv});
                }
            } else if (pins.ty == Ty::Mask) {
                const uint32_t mt = mask_where(pv);
                if (mt != ~0u) {
                    mk_0[pid] = mt;
                    track_mk.push_back({pid, bv});
                }
            }
        }
        if (is_mask_loop && !mk_0.count(m_hdr))
            continue;
        if (!is_mask_loop && u32_0.empty() && b1_0.empty() && mk_0.empty())
            continue;

        // Simulate iterations k = 0..15 until the exit condition is statically taken for all threads.
        constexpr uint32_t kMaxBoundedIters = 16;
        L.phi_u32.push_back(std::move(u32_0));
        L.phi_b1.push_back(std::move(b1_0));
        L.phi_mask.push_back(std::move(mk_0));

        bool terminated = false;
        const uint32_t max_steps = header_tested ? (kMaxBoundedIters + 1u) : kMaxBoundedIters;
        for (uint32_t k = 0; k < max_steps; k++) {
            loop_u32_subst = &L.phi_u32[k];
            loop_b1_subst = &L.phi_b1[k];
            loop_mask_subst = &L.phi_mask[k];
            memo_subst.clear();
            bool cont = false;
            if (is_mask_loop) {
                const uint32_t next_mt = mask_where(m_next);
                if (next_mt == ~0u)
                    break;
                for (uint32_t t = 0; t < threads; t++)
                    if (tabs[next_mt][t]) {
                        cont = true;
                        break;
                    }
            } else {
                const uint32_t ct = lanes_where(tm.args[0]);
                if (ct == ~0u)
                    break;
                const uint32_t v0 = tabs[ct][0] ? 1u : 0u;
                bool uniform = true;
                for (uint32_t t = 1; t < threads; t++)
                    if ((tabs[ct][t] ? 1u : 0u) != v0) {
                        uniform = false;
                        break;
                    }
                if (!uniform)
                    break;
                cont = (v0 != 0u) == back_on_true;
            }
            if (!cont) {
                if (header_tested && k == 0)
                    break;
                L.header_tested = header_tested;
                L.iters = k + 1;
                terminated = true;
                break;
            }
            if (k + 1 == max_steps)
                break;
            std::unordered_map<ValueId, uint32_t> u32_n, b1_n, mk_n;
            for (auto [pid, bv] : track_u32) {
                const LaneVal lv = eval(bv);
                if (lv.known && !lv.shared)
                    u32_n[pid] = lv.tab;
            }
            for (auto [pid, bv] : track_b1) {
                const uint32_t bt = lanes_where(bv);
                if (bt != ~0u)
                    b1_n[pid] = bt;
            }
            for (auto [pid, bv] : track_mk) {
                const uint32_t mt = mask_where(bv);
                if (mt != ~0u)
                    mk_n[pid] = mt;
            }
            if (is_mask_loop && !mk_n.count(m_hdr))
                break;
            L.phi_u32.push_back(std::move(u32_n));
            L.phi_b1.push_back(std::move(b1_n));
            L.phi_mask.push_back(std::move(mk_n));
        }
        loop_u32_subst = nullptr;
        loop_b1_subst = nullptr;
        loop_mask_subst = nullptr;
        memo_subst.clear();
        if (!terminated)
            continue;

        const int32_t lidx = int32_t(bounded_loops.size());
        for (BlockId x : L.blocks)
            blk_loop[x] = lidx;
        bounded_loops.push_back(std::move(L));
    }
}

bool LdsPass::disjoint_bounded_loop(const Site& p, const Site& q) {
    if (p.loop_idx < 0 && q.loop_idx < 0)
        return false;
    auto site_ok = [](const Site& s) -> bool {
        if (s.loop_idx < 0)
            return s.v.known && !s.v.shared;
        if (s.iter_addrs.empty())
            return false;
        for (const LaneVal& lv : s.iter_addrs)
            if (!lv.known || lv.shared)
                return false;
        return true;
    };
    if (!site_ok(p) || !site_ok(q))
        return false;

    const uint32_t np = p.loop_idx >= 0 ? uint32_t(p.iter_addrs.size()) : 1u;
    const uint32_t nq = q.loop_idx >= 0 ? uint32_t(q.iter_addrs.size()) : 1u;
    auto& ts = touch_scratch;
    for (uint32_t w0 = 0; w0 < threads; w0 += W) {
        const uint32_t w1 = std::min(threads, w0 + W);
        ts.clear();
        auto emit_side = [&](const Site& x, uint32_t nk, uint8_t side) {
            for (uint32_t k = 0; k < nk; k++) {
                const uint32_t atab = x.loop_idx >= 0 ? x.iter_addrs[k].tab : x.v.tab;
                const uint32_t act = x.loop_idx >= 0 ? x.iter_acts[k] : x.active;
                const std::vector<uint32_t>& av = tabs[atab];
                for (uint32_t t = w0; t < w1; t++) {
                    if (act != ~0u && !tabs[act][t])
                        continue;
                    uint32_t dw[2];
                    uint8_t mk[2];
                    const int nf = footprint(av[t] + x.off, x.w, dw, mk);
                    for (int e = 0; e < nf; e++)
                        ts.push_back({dw[e], mk[e], uint8_t(t - w0), side});
                }
            }
        };
        emit_side(p, np, 0);
        emit_side(q, nq, 1);
        std::sort(ts.begin(), ts.end(), [](const Touch& x, const Touch& y) { return x.dw < y.dw; });
        for (size_t i = 0; i < ts.size();) {
            size_t j = i;
            int8_t p_lane[4] = {-1, -1, -1, -1};
            int8_t q_lane[4] = {-1, -1, -1, -1};
            const uint32_t cur_dw = ts[i].dw;
            while (j < ts.size() && ts[j].dw == cur_dw) {
                const uint8_t mk = ts[j].mask;
                const int8_t ln = int8_t(ts[j].lane);
                int8_t* arr = ts[j].side == 0 ? p_lane : q_lane;
                for (int b = 0; b < 4; b++) {
                    if (mk & (1u << b)) {
                        if (arr[b] < 0)
                            arr[b] = ln;
                        else if (arr[b] != ln)
                            arr[b] = 64;
                    }
                }
                j++;
            }
            for (int b = 0; b < 4; b++) {
                if (p_lane[b] >= 0 && q_lane[b] >= 0 && (p_lane[b] == 64 || q_lane[b] == 64 || p_lane[b] != q_lane[b]))
                    return false;
            }
            i = j;
        }
    }
    return true;
}

} // namespace xlat::ir::lds_detail
