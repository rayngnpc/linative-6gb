// Unit 2 — Unified 6-level uniformity/divergence lattice + unsigned integer interval bounds.
//
// Lattice: Thread (0) < Quad (1) < Subgroup (2) < ConsoleWave (3) < Workgroup (4) < Global (5).
// Computed to a fixed point over SSA dataflow AND exact reverse-dominance-frontier control dependence
// (Cooper-Harvey-Kennedy post-dominators + forward dominance frontiers).
//
// Also computes sound unsigned integer interval bounds [umin, umax] for every U32 SSA value (used by
// pass_lds for R4 byte-width bounds checking) and collapses ReadFirstLane(x, exec) -> x when x has
// Scope >= ConsoleWave (eliminating unnecessary cross-half ReadFirstLane ops on 32-lane hardware!).
#include "pass.h"

#include <algorithm>
#include <vector>

namespace xlat::ir {

namespace {

Scope smin(Scope a, Scope b) {
    return uint8_t(a) < uint8_t(b) ? a : b;
}

// Cooper-Harvey-Kennedy post-dominator tree on reachable blocks + virtual exit node `exit_node = nb`.
void compute_postdoms(const IrModule& m, std::vector<uint32_t>& ipdom) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const uint32_t exit_node = nb;
    const uint32_t N = nb + 1;

    // Reverse CFG adjacency (predecessors in reverse CFG = successors in forward CFG).
    std::vector<std::vector<uint32_t>> rsucc(N), rpred(N);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        if (m.blocks[b].succs.empty()) {
            rsucc[exit_node].push_back(b);
            rpred[b].push_back(exit_node);
        } else {
            for (BlockId s : m.blocks[b].succs) {
                if (m.blocks[s].dead)
                    continue;
                rsucc[s].push_back(b);
                rpred[b].push_back(s);
            }
        }
    }

    // Reverse post-order of reverse CFG starting from exit_node.
    std::vector<uint8_t> vis(N, 0);
    std::vector<uint32_t> po;
    po.reserve(N);
    struct Frame {
        uint32_t u;
        size_t i;
    };
    std::vector<Frame> stk;
    auto dfs = [&](uint32_t start) {
        if (vis[start])
            return;
        vis[start] = 1;
        stk.push_back({start, 0});
        while (!stk.empty()) {
            auto& f = stk.back();
            if (f.i < rsucc[f.u].size()) {
                uint32_t v = rsucc[f.u][f.i++];
                if (!vis[v]) {
                    vis[v] = 1;
                    stk.push_back({v, 0});
                }
            } else {
                po.push_back(f.u);
                stk.pop_back();
            }
        }
    };
    dfs(exit_node);
    // Attach any infinite-loop blocks not reaching exit_node directly to exit_node, then recompute RPO
    // so exit_node is ALWAYS at rpo_idx == 0 (required by Cooper-Harvey-Kennedy intersect!).
    bool added_exit = false;
    for (BlockId b : m.rpo) {
        if (!m.blocks[b].dead && !vis[b]) {
            rsucc[exit_node].push_back(b);
            rpred[b].push_back(exit_node);
            added_exit = true;
            dfs(b);
        }
    }
    if (added_exit) {
        po.clear();
        vis.assign(N, 0);
        dfs(exit_node);
    }
    std::reverse(po.begin(), po.end());
    std::vector<uint32_t> rpo_idx(N, ~0u);
    for (uint32_t k = 0; k < po.size(); k++)
        rpo_idx[po[k]] = k;

    ipdom.assign(N, ~0u);
    ipdom[exit_node] = exit_node;
    auto intersect = [&](uint32_t a, uint32_t b) {
        while (a != b) {
            while (rpo_idx[a] > rpo_idx[b])
                a = ipdom[a];
            while (rpo_idx[b] > rpo_idx[a])
                b = ipdom[b];
        }
        return a;
    };
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t u : po) {
            if (u == exit_node)
                continue;
            uint32_t new_idom = ~0u;
            for (uint32_t p : rpred[u]) {
                if (ipdom[p] == ~0u)
                    continue;
                new_idom = (new_idom == ~0u) ? p : intersect(p, new_idom);
            }
            if (new_idom != ~0u && ipdom[u] != new_idom) {
                ipdom[u] = new_idom;
                changed = true;
            }
        }
    }
}

// Forward dominance frontier DF[b] using Cfg::idom.
void compute_df(const IrModule& m, const Cfg& g, std::vector<std::vector<BlockId>>& df) {
    const uint32_t nb = uint32_t(m.blocks.size());
    df.assign(nb, {});
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        if (m.blocks[b].preds.size() < 2)
            continue;
        const uint32_t idom_b = g.blocks[b].idom;
        for (BlockId p : m.blocks[b].preds) {
            uint32_t runner = p;
            uint32_t guard = 0;
            while (runner != idom_b && runner < nb && ++guard <= nb) {
                auto& v = df[runner];
                if (std::find(v.begin(), v.end(), b) == v.end())
                    v.push_back(b);
                if (runner == g.blocks[runner].idom)
                    break;
                runner = g.blocks[runner].idom;
            }
        }
    }
}

Scope entry_scope(const IrModule& m, const IrInst& ins) {
    return launch_entry_scope(m, ins);
}

void compute_intervals(IrModule& m, const Cfg& g) {
    // U2-4: reset interval bounds on every non-entry, non-constant U32 instruction before IV recognition & sweeps so
    // re-running pass_uniformity never reads stale tight bounds from an earlier run.
    for (size_t id = 1; id < m.insts.size(); id++) {
        IrInst& ins = m.insts[id];
        if (ins.op != Op::Entry && ins.op != Op::Const32) {
            ins.umin = 0;
            ins.umax = ~0u;
        }
    }
    // 0. Recognize sound bounded loop induction variables:
    //    H has 2 preds (pre, back-edge L), L ends in CondBranch back to H on (next_i < limit) or (next_i != limit),
    //    phi = Phi([c0, pre], [next_i, L]), next_i = phi + step (IAdd or Extract.0(IAddCarry)).
    std::vector<uint8_t> is_iv_phi(m.insts.size(), 0);
    auto match_add_const = [&](ValueId v, ValueId phi, uint32_t& step) -> bool {
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& ins = m.insts[v];
        ValueId a = 0, b = 0;
        if (ins.op == Op::IAdd) {
            a = ins.args[0];
            b = ins.args[1];
        } else if (ins.op == Op::Extract && ins.sub == 0 && ins.args[0] && m.insts[ins.args[0]].op == Op::IAddCarry) {
            const IrInst& ac = m.insts[ins.args[0]];
            a = ac.args[0];
            b = ac.args[1];
        } else {
            return false;
        }
        if (a == phi && m.is_const32(b, step) && step > 0 && step < (1u << 24))
            return true;
        if (b == phi && m.is_const32(a, step) && step > 0 && step < (1u << 24))
            return true;
        return false;
    };
    for (BlockId H : m.rpo) {
        const IrBlock& HB = m.blocks[H];
        if (HB.dead || !g.blocks[H].header || HB.preds.size() != 2)
            continue;
        BlockId pre = ~0u, L = ~0u;
        for (BlockId p : HB.preds) {
            if (g.is_back(p, H))
                L = p;
            else
                pre = p;
        }
        if (pre == ~0u || L == ~0u || !m.blocks[L].term)
            continue;
        const IrInst& tm = m.insts[m.blocks[L].term];
        if (tm.op != Op::CondBranch)
            continue;
        const BlockId t_blk = cbranch_taken(tm.imm), f_blk = cbranch_fall(tm.imm);
        bool back_on_true = false;
        if (t_blk == H && f_blk != H)
            back_on_true = true;
        else if (f_blk == H && t_blk != H)
            back_on_true = false;
        else
            continue;
        ValueId cnd = tm.args[0];
        if (cnd && m.insts[cnd].op == Op::LNot) {
            back_on_true = !back_on_true;
            cnd = m.insts[cnd].args[0];
        }
        if (!cnd || m.insts[cnd].op != Op::ICmp)
            continue;
        const IrInst& cmp = m.insts[cnd];
        const CmpPred raw_p = CmpPred(cmp.sub & 0xfu);
        const bool is_signed = (cmp.sub & 0x10u) != 0;
        // Effective predicate that takes the back-edge to H:
        auto invert_pred = [](CmpPred p) -> CmpPred {
            switch (p) {
            case CmpPred::EQ:
                return CmpPred::NE;
            case CmpPred::NE:
                return CmpPred::EQ;
            case CmpPred::LT:
                return CmpPred::GE;
            case CmpPred::LE:
                return CmpPred::GT;
            case CmpPred::GT:
                return CmpPred::LE;
            case CmpPred::GE:
                return CmpPred::LT;
            default:
                return p;
            }
        };
        const CmpPred back_p = back_on_true ? raw_p : invert_pred(raw_p);

        for (ValueId pid : HB.phis) {
            IrInst& pins = m.insts[pid];
            if ((pins.flags & IF_Dead) || pins.ty != Ty::U32)
                continue;
            ValueId init_v = 0, back_v = 0;
            for (size_t k = 0; k < pins.extra.size(); k += 2) {
                if (pins.extra[k + 1] == pre)
                    init_v = pins.extra[k];
                else if (pins.extra[k + 1] == L)
                    back_v = pins.extra[k];
            }
            uint32_t c0 = 0, step = 0;
            if (!m.is_const32(init_v, c0) || !match_add_const(back_v, pid, step))
                continue;
            // Match cmp(back_v, limit) or cmp(limit, back_v):
            uint32_t limit = 0;
            CmpPred eff = back_p;
            if (cmp.args[0] == back_v && m.is_const32(cmp.args[1], limit)) {
                // eff as-is: back_v <eff> limit
            } else if (cmp.args[1] == back_v && m.is_const32(cmp.args[0], limit)) {
                // swap: limit <eff> back_v  ==>  back_v <swapped> limit
                if (eff == CmpPred::LT)
                    eff = CmpPred::GT;
                else if (eff == CmpPred::LE)
                    eff = CmpPred::GE;
                else if (eff == CmpPred::GT)
                    eff = CmpPred::LT;
                else if (eff == CmpPred::GE)
                    eff = CmpPred::LE;
            } else {
                continue;
            }
            if (is_signed && (c0 >= 0x80000000u || limit >= 0x80000000u))
                continue;
            if (eff == CmpPred::LT && c0 < limit && uint64_t(limit) + step <= 0x7fffffffull) {
                // Soundness (U-3): back-edge taken while back_v = phi + step < limit, so every iteration has
                // phi = c0 + k*step <= limit - 1; exact max is c0 + ((limit - 1 - c0) / step) * step (e.g. c0=0,
                // step=4, limit=10 -> hi=8, NOT limit-step=6). No u32/s32 wrap because limit + step <= 0x7fffffff.
                const uint32_t hi = c0 + ((limit - 1u - c0) / step) * step;
                pins.umin = c0;
                pins.umax = hi;
                is_iv_phi[pid] = 1;
            } else if (eff == CmpPred::LE && c0 <= limit && uint64_t(limit) + step <= 0x7fffffffull) {
                const uint32_t hi = c0 + ((limit - c0) / step) * step;
                pins.umin = c0;
                pins.umax = hi;
                is_iv_phi[pid] = 1;
            } else if (eff == CmpPred::NE && c0 < limit && ((limit - c0) % step) == 0 &&
                       uint64_t(limit) + step <= 0x7fffffffull) {
                pins.umin = c0;
                pins.umax = limit - step;
                is_iv_phi[pid] = 1;
            }
        }
    }

    for (ValueId id : m.entry_values) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Const32 && ins.ty == Ty::U32) {
            ins.umin = ins.umax = uint32_t(ins.imm);
        } else if (ins.op == Op::Entry) {
            const EntryKind ek = entry_kind(ins.imm);
            const uint32_t idx = entry_index(ins.imm);
            if (ek == EntryKind::ThreadId && idx < 3 && m.group[idx] > 0) {
                ins.umin = 0;
                ins.umax = m.group[idx] - 1u;
            } else if (ek == EntryKind::LaneId) {
                ins.umin = 0;
                ins.umax = uint32_t(m.wave - 1);
            } else if (ek == EntryKind::WaveId) {
                const uint32_t thr = std::max(1u, m.group[0] * m.group[1] * m.group[2]);
                ins.umin = 0;
                ins.umax = (thr - 1u) / uint32_t(m.wave);
            }
        }
    }

    auto transfer = [&](ValueId vid) -> bool {
        IrInst& ins = m.insts[vid];
        if (ins.ty != Ty::U32)
            return false;
        uint32_t lo = 0, hi = ~0u;
        auto get = [&](ValueId v, uint32_t& a, uint32_t& b) {
            if (v && v < m.insts.size()) {
                a = m.insts[v].umin;
                b = m.insts[v].umax;
            } else {
                a = 0;
                b = ~0u;
            }
        };
        uint32_t a0 = 0, a1 = ~0u, b0 = 0, b1 = ~0u;
        switch (ins.op) {
        case Op::Copy:
            get(ins.args[0], lo, hi);
            break;
        case Op::Phi:
            if (vid < is_iv_phi.size() && is_iv_phi[vid])
                return false;
            lo = ~0u;
            hi = 0;
            for (size_t k = 0; k < ins.extra.size(); k += 2) {
                uint32_t p0, p1;
                get(ins.extra[k], p0, p1);
                lo = std::min(lo, p0);
                hi = std::max(hi, p1);
            }
            if (lo > hi) {
                lo = 0;
                hi = ~0u;
            }
            break;
        case Op::Extract:
            if (ins.sub == 0 && ins.args[0] && m.insts[ins.args[0]].op == Op::IAddCarry) {
                const IrInst& ac = m.insts[ins.args[0]];
                get(ac.args[0], a0, a1);
                get(ac.args[1], b0, b1);
                if (uint64_t(a1) + uint64_t(b1) <= 0xffffffffull) {
                    lo = a0 + b0;
                    hi = a1 + b1;
                }
            }
            break;
        case Op::IAnd:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            lo = 0;
            hi = std::min(a1, b1);
            break;
        case Op::ILShr: {
            get(ins.args[0], a0, a1);
            uint32_t sh = 0;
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
            get(ins.args[0], a0, a1);
            uint32_t sh = 0;
            if (m.is_const32(ins.args[1], sh)) {
                sh &= 31u;
                if ((uint64_t(a1) << sh) <= 0xffffffffull) {
                    lo = a0 << sh;
                    hi = a1 << sh;
                }
            }
            break;
        }
        case Op::IAdd:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            if (uint64_t(a1) + uint64_t(b1) <= 0xffffffffull) {
                lo = a0 + b0;
                hi = a1 + b1;
            }
            break;
        case Op::IAdd3: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            if (uint64_t(a1) + uint64_t(b1) + uint64_t(c1) <= 0xffffffffull) {
                lo = a0 + b0 + c0;
                hi = a1 + b1 + c1;
            }
            break;
        }
        case Op::ILshlAdd: {
            uint32_t sh = 0, c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[2], c0, c1);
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
            uint32_t sh = 0;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            if (m.is_const32(ins.args[2], sh)) {
                sh &= 31u;
                const uint64_t sum_hi = uint64_t(a1) + uint64_t(b1);
                if (sum_hi <= 0xffffffffull && (sum_hi << sh) <= 0xffffffffull) {
                    lo = (a0 + b0) << sh;
                    hi = uint32_t(sum_hi << sh);
                }
            }
            break;
        }
        case Op::IAndOr: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            const uint32_t and_hi = std::min(a1, b1);
            if (uint64_t(and_hi) + uint64_t(c1) <= 0xffffffffull) {
                lo = c0;
                hi = and_hi + c1;
            }
            break;
        }
        case Op::ILshlOr: {
            uint32_t sh = 0, c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[2], c0, c1);
            if (m.is_const32(ins.args[1], sh)) {
                sh &= 31u;
                const uint64_t mx = (uint64_t(a1) << sh) + uint64_t(c1);
                if (mx <= 0xffffffffull) {
                    lo = 0;
                    hi = uint32_t(mx);
                }
            }
            break;
        }
        case Op::IOr:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            if (uint64_t(a1) + uint64_t(b1) <= 0xffffffffull) {
                lo = std::max(a0, b0);
                hi = a1 + b1;
            }
            break;
        case Op::IMul:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            if (uint64_t(a1) * uint64_t(b1) <= 0xffffffffull) {
                lo = a0 * b0;
                hi = a1 * b1;
            }
            break;
        case Op::IMul24U:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            if (uint64_t(a1) * uint64_t(b1) <= 0xffffffffull) {
                // U2-5: operands are masked to 24 bits, so a0*b0 is a sound lower bound only when a1,b1 < 2^24.
                lo = (a1 < (1u << 24) && b1 < (1u << 24)) ? (a0 * b0) : 0u;
                hi = a1 * b1;
            }
            break;
        case Op::IMad24U: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            const uint64_t mx = uint64_t(a1) * uint64_t(b1) + uint64_t(c1);
            if (mx <= 0xffffffffull) {
                lo = (a1 < (1u << 24) && b1 < (1u << 24)) ? (a0 * b0 + c0) : c0;
                hi = uint32_t(mx);
            }
            break;
        }
        case Op::IMinU:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            lo = std::min(a0, b0);
            hi = std::min(a1, b1);
            break;
        case Op::IMaxU:
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            lo = std::max(a0, b0);
            hi = std::max(a1, b1);
            break;
        case Op::IMin3U: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            lo = std::min({a0, b0, c0});
            hi = std::min({a1, b1, c1});
            break;
        }
        case Op::IMax3U: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            lo = std::max({a0, b0, c0});
            hi = std::max({a1, b1, c1});
            break;
        }
        case Op::IMed3U: {
            uint32_t c0 = 0, c1 = ~0u;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            get(ins.args[2], c0, c1);
            auto med3u = [](uint32_t x, uint32_t y, uint32_t z) {
                return std::max(std::min(x, y), std::min(std::max(x, y), z));
            };
            lo = med3u(a0, b0, c0);
            hi = med3u(a1, b1, c1);
            break;
        }
        case Op::IMinS:
        case Op::IMaxS:
        case Op::IMed3S: {
            auto to_srange = [](uint32_t u0, uint32_t u1, int32_t& s0, int32_t& s1) {
                if (u1 <= 0x7fffffffu || u0 >= 0x80000000u) {
                    s0 = int32_t(u0);
                    s1 = int32_t(u1);
                } else {
                    s0 = INT32_MIN;
                    s1 = INT32_MAX;
                }
            };
            int32_t sa0 = INT32_MIN, sa1 = INT32_MAX, sb0 = INT32_MIN, sb1 = INT32_MAX;
            get(ins.args[0], a0, a1);
            get(ins.args[1], b0, b1);
            to_srange(a0, a1, sa0, sa1);
            to_srange(b0, b1, sb0, sb1);
            int32_t slo = INT32_MIN, shi = INT32_MAX;
            if (ins.op == Op::IMinS) {
                slo = std::min(sa0, sb0);
                shi = std::min(sa1, sb1);
            } else if (ins.op == Op::IMaxS) {
                slo = std::max(sa0, sb0);
                shi = std::max(sa1, sb1);
            } else {
                uint32_t c0 = 0, c1 = ~0u;
                int32_t sc0 = INT32_MIN, sc1 = INT32_MAX;
                get(ins.args[2], c0, c1);
                to_srange(c0, c1, sc0, sc1);
                auto med3s = [](int32_t x, int32_t y, int32_t z) {
                    return std::max(std::min(x, y), std::min(std::max(x, y), z));
                };
                slo = med3s(sa0, sb0, sc0);
                shi = med3s(sa1, sb1, sc1);
            }
            if (slo >= 0 || shi < 0) {
                lo = uint32_t(slo);
                hi = uint32_t(shi);
            }
            break;
        }
        case Op::IBfeU: {
            uint32_t w = 0;
            if (m.is_const32(ins.args[2], w)) {
                // Soundness (U-4): ir.h defines IBfeU with width 0 -> 0 and width >= 32 -> whole shifted value
                // (s_bfe_u32 passes a 7-bit width; NEVER mask w & 31!).
                lo = 0;
                if (w == 0) {
                    hi = 0u;
                } else if (w < 32u) {
                    hi = (1u << w) - 1u;
                } else {
                    get(ins.args[0], a0, a1);
                    uint32_t off = 0;
                    hi = m.is_const32(ins.args[1], off) ? (a1 >> (off & 31u)) : a1;
                }
            }
            break;
        }
        case Op::Select:
        case Op::LaneSelect:
            get(ins.args[1], a0, a1);
            get(ins.args[2], b0, b1);
            lo = std::min(a0, b0);
            hi = std::max(a1, b1);
            break;
        case Op::ReadFirstLane:
            get(ins.args[0], lo, hi);
            break;
        case Op::MaskPopCount:
            lo = 0;
            hi = uint32_t(m.wave);
            break;
        default:
            break;
        }
        // Only widen/tighten monotonically on first pass; on subsequent passes widen Phis conservatively.
        if (lo != ins.umin || hi != ins.umax) {
            ins.umin = lo;
            ins.umax = hi;
            return true;
        }
        return false;
    };

    // Two RPO sweeps: sweep 1 computes acyclic bounds (treating unvisited back-edge Phis as [0, ~0u]),
    // sweep 2 propagates loop-invariant bounds while staying 100% sound for cyclic Phis.
    for (int iter = 0; iter < 2; iter++) {
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                if (m.insts[pid].flags & IF_Dead)
                    continue;
                transfer(pid);
            }
            for (ValueId id : B.body) {
                if (m.insts[id].flags & IF_Dead)
                    continue;
                transfer(id);
            }
        }
    }
}

} // namespace

Scope launch_entry_scope(const IrModule& m, const IrInst& ins) {
    if (ins.op == Op::MaskEntry) {
        if (m.compute_shell)
            return Scope::ConsoleWave;
        if (!m.builder && (m.stage == Stage::compute || m.stage == Stage::mesh)) {
            const uint32_t thr = m.group[0] * m.group[1] * m.group[2];
            if (thr > 0 && thr % uint32_t(m.wave) == 0)
                return Scope::Workgroup;
            return Scope::ConsoleWave;
        }
        // Vertex/export_vertex/geometry draws can have partial trailing waves, so launch exec varies per wave.
        return Scope::ConsoleWave;
    }
    if (ins.op == Op::Undef)
        return Scope::Thread;
    if (ins.op != Op::Entry)
        return Scope::Global;
    const EntryKind ek = entry_kind(ins.imm);
    switch (ek) {
    case EntryKind::RootArg:
    case EntryKind::DriverZero:
    case EntryKind::ResBase:
    case EntryKind::SmpBase:
    case EntryKind::SafeAddr:
    case EntryKind::RootTableAddrLo:
    case EntryKind::RootTableAddrHi:
        return Scope::Global;
    case EntryKind::GroupId:
    case EntryKind::MeshGroupId: // Q76: hardware broadcasts 128 * group to every lane of both waves
    case EntryKind::GsOutBase:
    case EntryKind::GsDriverRecLo:
    case EntryKind::GsDriverRecHi:
        return Scope::Workgroup;
    case EntryKind::WaveId:
    case EntryKind::MeshStateReg:
    case EntryKind::ExportStateReg:
    case EntryKind::GsStateReg:
    case EntryKind::ComputeTestSgpr:
    case EntryKind::ComputeTestScc:
    case EntryKind::PrimMask:
        return Scope::ConsoleWave;
    case EntryKind::FrontFacing:
    case EntryKind::PopsOverlap:
        return (!m.compute_shell && m.stage == Stage::pixel) ? Scope::Quad : Scope::Thread;
    case EntryKind::ThreadId: {
        const uint32_t ax = entry_index(ins.imm);
        if (ax < 3 && m.group[ax] <= 1)
            return Scope::Workgroup;
        return Scope::Thread;
    }
    default:
        return Scope::Thread;
    }
}

void pass_uniformity(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st) {
    const uint32_t nb = uint32_t(m.blocks.size());
    const uint32_t exit_node = nb;

    // 1. Precompute post-dominators (control dependence) and forward dominance frontiers (Phi merge control).
    std::vector<uint32_t> ipdom;
    compute_postdoms(m, ipdom);
    std::vector<std::vector<BlockId>> df;
    compute_df(m, g, df);

    // Precompute CD children: for each CondBranch block P, which blocks W are control-dependent on P.
    std::vector<std::vector<BlockId>> cd_blocks(nb);
    std::vector<std::vector<BlockId>> cd_phi_blocks(nb);
    for (BlockId p : m.rpo) {
        if (m.blocks[p].dead || m.blocks[p].succs.size() < 2)
            continue;
        const uint32_t ip = ipdom[p];
        for (BlockId s : m.blocks[p].succs) {
            if (m.blocks[s].dead)
                continue;
            uint32_t cur = s;
            uint32_t guard = 0;
            while (cur != ip && cur < nb && ++guard <= nb) {
                auto& cv = cd_blocks[p];
                if (std::find(cv.begin(), cv.end(), cur) == cv.end())
                    cv.push_back(cur);
                for (BlockId mblk : df[cur]) {
                    auto& pv = cd_phi_blocks[p];
                    if (std::find(pv.begin(), pv.end(), mblk) == pv.end())
                        pv.push_back(mblk);
                }
                if (ipdom[cur] == cur || ipdom[cur] == exit_node)
                    break;
                cur = ipdom[cur];
            }
        }
        if (ip < nb) {
            auto& pv = cd_phi_blocks[p];
            if (std::find(pv.begin(), pv.end(), ip) == pv.end())
                pv.push_back(ip);
        }
    }

    // 1b. U2-2c: whole-program store-free checks (excluding LDS, since LdsRead is unconditionally Scope::Thread).
    //     Vector/buffer/global/BVH loads can be raised above Thread ONLY when the entire program contains no buffer,
    //     global, or image store or atomic. Explicit-level sampled-image reads (Op::ImgSample) cannot alias buffer or
    //     global stores, so they only require no image store or image atomic in the module.
    const bool mem_store_free = !module_has_memory_store(m, /*include_lds=*/false);
    bool img_store_free = true;
    auto check_img_store_blk = [&](BlockId b) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && (ins.op == Op::ImgStore || ins.op == Op::ImgAtomic)) {
                img_store_free = false;
                return;
            }
        }
    };
    for (BlockId b : m.rpo)
        if (!m.blocks[b].dead && img_store_free)
            check_img_store_blk(b);
    for (const OutlinedFn& fn : m.outlined)
        for (BlockId b : fn.blocks)
            if (img_store_free)
                check_img_store_blk(b);
    const size_t ni = m.insts.size();

    // 2. Initialize all scopes optimistically to Global, except known entry/hoisted ops.
    for (size_t id = 1; id < ni; id++)
        m.insts[id].scope = Scope::Global;
    for (ValueId id : m.entry_values)
        m.insts[id].scope = entry_scope(m, m.insts[id]);

    std::vector<Scope> blk_exec_scope(nb, Scope::Global);
    std::vector<Scope> blk_phi_ctrl(nb, Scope::Global);

    auto op_scope = [&](ValueId id, const IrInst& ins, Scope b_exec) -> Scope {
        Scope s = Scope::Global;
        auto arg_sc = [&](ValueId v) {
            if (v && v < m.insts.size())
                s = smin(s, m.insts[v].scope);
        };
        for (int k = 0; k < 4; k++)
            arg_sc(ins.args[k]);
        for (ValueId v : ins.extra)
            arg_sc(v);

        switch (ins.op) {
        case Op::Const32:
        case Op::Const64:
        case Op::ConstBool:
        case Op::MaskConst:
        case Op::GetPc64:
            return Scope::Global;
        case Op::Undef:
            // ir.h section 1: Op::Undef denotes a per-lane unwritten value, NOT a wave/group-uniform value.
            return Scope::Thread;
        case Op::Entry:
        case Op::MaskEntry:
            return entry_scope(m, ins);
        case Op::WorkgroupAny:
            return smin(Scope::Workgroup, b_exec);
        case Op::ReadFirstLane: {
            const Scope ss = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::Thread;
            return smin(ss >= Scope::ConsoleWave ? ss : Scope::ConsoleWave, b_exec);
        }
        case Op::ReadLane: {
            const Scope ss = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::Thread;
            const Scope ls = ins.args[1] ? m.insts[ins.args[1]].scope : Scope::Thread;
            if (ss >= Scope::ConsoleWave)
                return smin(ss, b_exec);
            if (ls >= Scope::ConsoleWave)
                return smin(Scope::ConsoleWave, b_exec);
            return Scope::Thread;
        }
        case Op::MaskAny:
        case Op::MaskPopCount:
        case Op::MaskFirstOne:
        case Op::MaskLo:
        case Op::MaskHi: {
            // If the mask is already Workgroup/Global uniform across waves (e.g. MaskConst(-1)), preserve that scope!
            const Scope ms = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::ConsoleWave;
            return smin(ms >= Scope::Workgroup ? ms : Scope::ConsoleWave, b_exec);
        }
        case Op::MaskEq:
        case Op::MaskNe: {
            const Scope s0 = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::ConsoleWave;
            const Scope s1 = ins.args[1] ? m.insts[ins.args[1]].scope : Scope::ConsoleWave;
            const Scope ms = smin(s0, s1);
            return smin(ms >= Scope::Workgroup ? ms : Scope::ConsoleWave, b_exec);
        }
        case Op::MaskFromLane: {
            // If per-lane B1 is Workgroup/Global uniform AND entry exec is Workgroup/Global uniform, ballot is
            // Workgroup-uniform!
            const Scope bs = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::Thread;
            const Scope es = m.v_exec_init ? m.insts[m.v_exec_init].scope : Scope::ConsoleWave;
            if (bs >= Scope::Workgroup && es >= Scope::Workgroup)
                return smin(smin(bs, es), b_exec);
            return smin(Scope::ConsoleWave, b_exec);
        }
        case Op::MaskFromBits:
        case Op::MaskBfm:
            // L3-1: a lane mask constructed from scalar words or bit-field counts can differ across lanes of a wave
            // (e.g. 0x000fffff = lanes 0..19). Capping it at ConsoleWave guarantees by induction that any Ty::Mask
            // with Scope >= Workgroup holds the same bit in every lane of the workgroup (all-0 or all-1), so
            // IrBlock::group_uniform holds in Independent mode as well as convergent modes.
            return smin(smin(s, Scope::ConsoleWave), b_exec);
        case Op::MaskWqm: {
            const Scope ms = ins.args[0] ? m.insts[ins.args[0]].scope : Scope::ConsoleWave;
            return smin(ms >= Scope::Workgroup ? ms : Scope::ConsoleWave, b_exec);
        }
        case Op::MaskLaneBit: {
            // Soundness (U-1): a lane's bit of a wave mask varies per lane UNLESS every lane has the exact same bit
            // (MaskConst all-0/all-1, full-wave launch MaskEntry on compute/mesh when group threads % wave == 0, or
            // MaskWqm in a native pixel quad where all 4 quad lanes share the same WQM bit).
            bool all_ones = false;
            if (ins.args[0] && m.is_const_mask(ins.args[0], all_ones))
                return Scope::Global;
            if (ins.args[0] && m.insts[ins.args[0]].op == Op::MaskEntry && !m.compute_shell && !m.builder &&
                (m.stage == Stage::compute || m.stage == Stage::mesh)) {
                const uint32_t thr = m.group[0] * m.group[1] * m.group[2];
                if (thr > 0 && (thr % uint32_t(m.wave)) == 0)
                    return Scope::Workgroup;
            }
            if (!m.compute_shell && m.stage == Stage::pixel && ins.args[0] && m.insts[ins.args[0]].op == Op::MaskWqm)
                return smin(Scope::Quad, b_exec);
            return Scope::Thread;
        }
        case Op::InterpMov:
            // Flat / per-primitive interpolation is identical across all 4 lanes of a pixel quad (pass_quad.cpp).
            return (!m.compute_shell && m.stage == Stage::pixel) ? smin(Scope::Quad, b_exec) : Scope::Thread;
        case Op::CvtU32F32:
        case Op::CvtI32F32: {
            // Pixel FragCoord.xy * 2^-k (1 <= k <= 23) truncated to int/uint is identical across all 4 quad lanes.
            if (!m.compute_shell && m.stage == Stage::pixel && ins.args[0]) {
                auto strip_cb = [&](ValueId v) {
                    for (int d = 0; d < 8 && v && v < m.insts.size(); d++) {
                        if (m.insts[v].op != Op::Copy && m.insts[v].op != Op::Bitcast)
                            return v;
                        v = m.insts[v].args[0];
                    }
                    return v;
                };
                auto is_fc_xy = [&](ValueId v) {
                    v = strip_cb(v);
                    if (!v || m.insts[v].op != Op::Entry)
                        return false;
                    return entry_kind(m.insts[v].imm) == EntryKind::FragCoord && entry_index(m.insts[v].imm) < 2u;
                };
                auto is_inv_pow2 = [](uint32_t bits) {
                    if ((bits & 0x807fffffu) != 0)
                        return false;
                    const uint32_t exp = (bits >> 23) & 0xffu;
                    return exp >= 104u && exp <= 126u;
                };
                const ValueId src = strip_cb(ins.args[0]);
                const IrInst& si = m.insts[src];
                if (si.op == Op::FMul || si.op == Op::FMulLegacy) {
                    uint32_t kbits = 0;
                    if ((is_fc_xy(si.args[0]) && m.is_const32(strip_cb(si.args[1]), kbits) && is_inv_pow2(kbits)) ||
                        (is_fc_xy(si.args[1]) && m.is_const32(strip_cb(si.args[0]), kbits) && is_inv_pow2(kbits)))
                        return smin(Scope::Quad, b_exec);
                }
            }
            return s;
        }
        case Op::ILShr:
        case Op::IAShr:
        case Op::IAnd:
        case Op::IBfeU: {
            // Integer pixel tile coordinate from int(FragCoord.xy) >> k (k >= 1) or & ~1 is identical across a quad.
            if (!m.compute_shell && m.stage == Stage::pixel && ins.args[0]) {
                auto strip_cb = [&](ValueId v) {
                    for (int d = 0; d < 8 && v && v < m.insts.size(); d++) {
                        if (m.insts[v].op != Op::Copy && m.insts[v].op != Op::Bitcast)
                            return v;
                        v = m.insts[v].args[0];
                    }
                    return v;
                };
                auto is_int_fc_xy = [&](ValueId v) {
                    v = strip_cb(v);
                    if (!v || (m.insts[v].op != Op::CvtU32F32 && m.insts[v].op != Op::CvtI32F32))
                        return false;
                    const ValueId fc = strip_cb(m.insts[v].args[0]);
                    return fc && m.insts[fc].op == Op::Entry && entry_kind(m.insts[fc].imm) == EntryKind::FragCoord &&
                           entry_index(m.insts[fc].imm) < 2u;
                };
                uint32_t c0 = 0, c1 = 0;
                if ((ins.op == Op::ILShr || ins.op == Op::IAShr) && is_int_fc_xy(ins.args[0]) &&
                    m.is_const32(ins.args[1], c0) && (c0 & 31u) >= 1u)
                    return smin(Scope::Quad, b_exec);
                if (ins.op == Op::IAnd &&
                    ((is_int_fc_xy(ins.args[0]) && m.is_const32(ins.args[1], c0) && (c0 & 1u) == 0u) ||
                     (is_int_fc_xy(ins.args[1]) && m.is_const32(ins.args[0], c0) && (c0 & 1u) == 0u)))
                    return smin(Scope::Quad, b_exec);
                if (ins.op == Op::IBfeU && is_int_fc_xy(ins.args[0]) && m.is_const32(ins.args[1], c0) &&
                    m.is_const32(ins.args[2], c1) && (c0 & 31u) >= 1u)
                    return smin(Scope::Quad, b_exec);
            }
            return s;
        }
        case Op::Dpp16:
        case Op::Dpp8:
        case Op::PermLaneX16:
        case Op::DsSwizzle:
        case Op::DsBpermute:
        case Op::WriteLane:
        case Op::MbcntLo:
        case Op::MbcntHi:
        case Op::MovRelRead:
        case Op::MovRelWrite:
        case Op::InterpP1:
        case Op::InterpP2:
        case Op::InterpAttr:
        case Op::InterpP1llF16:
        case Op::InterpP2F16:
        case Op::VertexFetch:
        case Op::BufAtomic:
        case Op::GlobalAtomic:
        case Op::LdsAtomic:
        case Op::ImgAtomic:
            return Scope::Thread;
        case Op::UboLoad:
            return smin(s, Scope::Workgroup);
        case Op::SLoad:
        case Op::SBufferLoad:
            // U2-3: IF_Glc/IF_Dlc marks a coherent/volatile scalar load that may observe concurrent writes across
            // invocations (each host invocation loads separately), so it is Scope::Thread.
            if (ins.flags & (IF_Glc | IF_Dlc))
                return Scope::Thread;
            // Assumption (U2-2c, ir.h §2): a non-glc scalar load reads memory that no wave of the same dispatch
            // writes (on RDNA2 scalar loads are unordered against vector stores, so the compiler only emits them for
            // constant/read-only data).
            return smin(s, Scope::Workgroup);
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad:
        case Op::BvhIntersect:
        case Op::RayQuery:
            // Soundness (U2-2c): vector/image/BVH loads are Scope::Thread whenever any live memory store or atomic
            // exists anywhere in the module (excluding LDS) OR the load carries IF_Glc/IF_Dlc.
            if (!mem_store_free || (ins.flags & (IF_Glc | IF_Dlc)))
                return Scope::Thread;
            return smin(s, b_exec);
        case Op::RayQueryInit:
        case Op::RayQueryProceed:
        case Op::RayQueryConfirm:
        case Op::RayQueryInfo:
            return Scope::Thread;
        case Op::ImgSample: {
            // Explicit-level samples and gathers read sampled images (SRVs) that cannot alias buffer/global stores;
            // implicit-LOD samples depend on neighboring quad lanes so they stay Scope::Thread.
            const ImgSampleKind sk = ImgSampleKind(ins.sub);
            const bool implicit = sk == ImgSampleKind::Sample || sk == ImgSampleKind::SampleB ||
                                  sk == ImgSampleKind::SampleO || sk == ImgSampleKind::GetLod;
            if (implicit || !img_store_free || (ins.flags & (IF_Glc | IF_Dlc)))
                return Scope::Thread;
            return smin(s, b_exec);
        }
        case Op::LdsRead:
            // Soundness (U-2, carry-over from convergent_uniform.cpp): LDS is workgroup-mutable shared memory;
            // waves can observe different values across races/loops, so LdsRead is never assumed Workgroup-uniform.
            return Scope::Thread;
        case Op::Extract:
            return (ins.args[0] && ins.args[0] < m.insts.size()) ? m.insts[ins.args[0]].scope : Scope::Thread;
        default:
            return s;
        }
    };

    // 3. Monotone greatest-fixed-point iteration (decreases Scope down the finite 6-level lattice; always terminates).
    bool changed = true;
    while (changed) {
        changed = false;
        // Propagate branch divergence into control-dependent blocks & merge Phis.
        for (BlockId p : m.rpo) {
            const IrBlock& P = m.blocks[p];
            if (P.dead || !P.term)
                continue;
            const IrInst& tm = m.insts[P.term];
            if (tm.op != Op::CondBranch)
                continue;
            const Scope br_sc = smin(blk_exec_scope[p], m.insts[tm.args[0]].scope);
            for (BlockId w : cd_blocks[p]) {
                const Scope ns = smin(blk_exec_scope[w], br_sc);
                if (ns != blk_exec_scope[w]) {
                    blk_exec_scope[w] = ns;
                    changed = true;
                }
            }
            for (BlockId mb : cd_phi_blocks[p]) {
                const Scope ns = smin(blk_phi_ctrl[mb], br_sc);
                if (ns != blk_phi_ctrl[mb]) {
                    blk_phi_ctrl[mb] = ns;
                    changed = true;
                }
            }
        }
        // Update instruction scopes in RPO order.
        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            const Scope b_exec = blk_exec_scope[b];
            const Scope phi_c = blk_phi_ctrl[b];
            for (ValueId pid : B.phis) {
                IrInst& ins = m.insts[pid];
                if (ins.flags & IF_Dead)
                    continue;
                Scope ns = smin(ins.scope, phi_c);
                for (size_t k = 0; k < ins.extra.size(); k += 2) {
                    const ValueId v = ins.extra[k];
                    if (v && v < m.insts.size())
                        ns = smin(ns, m.insts[v].scope);
                }
                if (ns != ins.scope) {
                    ins.scope = ns;
                    changed = true;
                }
            }
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                const Scope ns = smin(ins.scope, op_scope(id, ins, b_exec));
                if (ns != ins.scope) {
                    ins.scope = ns;
                    changed = true;
                }
            }
        }
    }

    for (BlockId b : m.rpo) {
        if (!m.blocks[b].dead)
            m.blocks[b].group_uniform = (blk_exec_scope[b] >= Scope::Workgroup);
    }

    // 4. Collapse ReadFirstLane(x, exec) -> x when x is ALREADY Scope >= ConsoleWave!
    std::vector<ValueId> rep(m.insts.size(), 0);
    bool any_rfl = false;
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::ReadFirstLane && ins.op != Op::ReadLane))
                continue;
            const ValueId src = ins.args[0];
            // In native pixel shaders (4-lane quad model), ReadFirstLane only broadcasts within the 2x2 quad, so any
            // Quad-uniform source already holds the identical value on all 4 lanes. ReadLane still requires
            // ConsoleWave because ReadLane(..., lane >= 4) may read a per-invocation VGPR spill lane.
            const bool can_collapse = src && (m.insts[src].scope >= Scope::ConsoleWave ||
                                              (ins.op == Op::ReadFirstLane && !m.compute_shell &&
                                               m.stage == Stage::pixel && m.insts[src].scope >= Scope::Quad));
            if (can_collapse) {
                rep[id] = src;
                ins.flags |= IF_Dead;
                any_rfl = true;
                if (st)
                    st->rfl_collapsed++;
            }
        }
    }
    if (any_rfl) {
        auto fix = [&](ValueId v) {
            uint32_t guard = 0;
            while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
                v = rep[v];
            return v;
        };
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                auto& ex = m.insts[pid].extra;
                for (size_t k = 0; k < ex.size(); k += 2)
                    ex[k] = fix(ex[k]);
            }
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                for (int k = 0; k < 4; k++)
                    if (ins.args[k])
                        ins.args[k] = fix(ins.args[k]);
                for (ValueId& v : ins.extra)
                    if (v)
                        v = fix(v);
            }
            if (B.term) {
                IrInst& tm = m.insts[B.term];
                for (int k = 0; k < 4; k++)
                    if (tm.args[k])
                        tm.args[k] = fix(tm.args[k]);
                for (ValueId& v : tm.extra)
                    if (v)
                        v = fix(v);
            }
        }
        for (ShellReturnState& sr : m.shell_returns) {
            if (sr.exec)
                sr.exec = fix(sr.exec);
            if (sr.scc)
                sr.scc = fix(sr.scc);
            for (auto& [r, v] : sr.regs)
                if (v)
                    v = fix(v);
        }
    }

    // 5. Compute sound unsigned integer interval bounds [umin, umax] for R4 LDS bounds.
    compute_intervals(m, g);
    m.passes_run |= Pass_Uniformity;
}

} // namespace xlat::ir
