// CFG refresh and post-dominator computation for pass_regions (owner: ir-lds).
#include "pass_regions_internal.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace xlat::ir::regions_detail {

void refresh_cfg_and_ir(IrModule& m, Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (g.blocks.size() < nb)
        g.blocks.resize(nb);

    g.succ.clear();
    for (uint32_t b = 0; b < nb; b++) {
        g.blocks[b].succ_at = uint32_t(g.succ.size());
        if (!m.blocks[b].dead) {
            for (BlockId s : m.blocks[b].succs) {
                bool dup = false;
                for (uint32_t q = g.blocks[b].succ_at; q < g.succ.size(); q++)
                    dup |= g.succ[q] == s;
                if (!dup)
                    g.succ.push_back(s);
            }
        }
        g.blocks[b].nsucc = uint32_t(g.succ.size()) - g.blocks[b].succ_at;
    }

    std::vector<uint32_t> state(nb, 0);
    std::vector<uint64_t> retreating;
    std::vector<std::pair<uint32_t, uint32_t>> stack;
    g.order.clear();
    if (nb > 0 && !m.blocks[0].dead) {
        stack.push_back({0, 0});
        state[0] = 1;
    }
    while (!stack.empty()) {
        auto [b, i] = stack.back();
        stack.pop_back();
        const Cfg::Block& B = g.blocks[b];
        if (i < B.nsucc) {
            stack.push_back({b, i + 1});
            const uint32_t t = g.succ[B.succ_at + i];
            if (state[t] == 0) {
                state[t] = 1;
                stack.push_back({t, 0});
            } else if (state[t] == 1) {
                retreating.push_back(uint64_t(b) << 32 | t);
            }
        } else {
            state[b] = 2;
            g.order.push_back(b);
        }
    }
    std::reverse(g.order.begin(), g.order.end());
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].rpo = kNo;
    for (uint32_t i = 0; i < g.order.size(); i++)
        g.blocks[g.order[i]].rpo = i;

    std::vector<uint32_t> cnt(nb + 1, 0);
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++)
            cnt[g.succ[g.blocks[b].succ_at + q]]++;
    g.pred.assign(g.succ.size(), 0);
    uint32_t at = 0;
    for (uint32_t b = 0; b < nb; b++) {
        g.blocks[b].pred_at = at;
        g.blocks[b].npred = 0;
        at += cnt[b];
    }
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++) {
            Cfg::Block& T = g.blocks[g.succ[g.blocks[b].succ_at + q]];
            g.pred[T.pred_at + T.npred++] = b;
        }

    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].idom = kNo;
    if (!g.order.empty())
        g.blocks[g.order[0]].idom = g.order[0];
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = 1; i < g.order.size(); i++) {
            const uint32_t b = g.order[i];
            uint32_t nw = kNo;
            const Cfg::Block& B = g.blocks[b];
            for (uint32_t q = 0; q < B.npred; q++) {
                const uint32_t p = g.pred[B.pred_at + q];
                if (g.blocks[p].idom == kNo)
                    continue;
                if (nw == kNo) {
                    nw = p;
                    continue;
                }
                uint32_t a = p, c = nw;
                while (a != c) {
                    while (g.blocks[a].rpo > g.blocks[c].rpo)
                        a = g.blocks[a].idom;
                    while (g.blocks[c].rpo > g.blocks[a].rpo)
                        c = g.blocks[c].idom;
                }
                nw = a;
            }
            if (g.blocks[b].idom != nw) {
                g.blocks[b].idom = nw;
                changed = true;
            }
        }
    }

    g.back.clear();
    g.irreducible_edges = 0;
    for (uint64_t e : retreating) {
        const uint32_t u = uint32_t(e >> 32), v = uint32_t(e);
        if (g.dominates(v, u))
            g.back.push_back(e);
        else
            g.irreducible_edges++;
    }
    std::sort(g.back.begin(), g.back.end());
    g.loops = 0;
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].header = g.blocks[b].merge = false;
    for (uint64_t e : g.back)
        if (!g.blocks[uint32_t(e)].header) {
            g.blocks[uint32_t(e)].header = true;
            g.loops++;
        }
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint32_t b : g.order)
        for (uint32_t q = 0; q < g.blocks[b].nsucc; q++) {
            const uint32_t t = g.succ[g.blocks[b].succ_at + q];
            if (!g.is_back(b, t))
                cnt[t]++;
        }
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].merge = cnt[b] >= 2;

    std::vector<uint8_t> live_blk(nb, 0);
    for (uint32_t b : g.order)
        live_blk[b] = 1;
    m.set_rpo(g.order);
    for (uint32_t b = 0; b < nb; b++) {
        IrBlock& B = m.blocks[b];
        if (!live_blk[b]) {
            B.dead = true;
            for (ValueId id : B.phis)
                m.insts[id].flags |= IF_Dead;
            for (ValueId id : B.body)
                m.insts[id].flags |= IF_Dead;
            if (B.term)
                m.insts[B.term].flags |= IF_Dead;
            B.phis.clear();
            B.succs.clear();
            B.preds.clear();
        } else {
            B.preds.clear();
            const Cfg::Block& GB = g.blocks[b];
            B.preds.reserve(GB.npred);
            for (uint32_t q = 0; q < GB.npred; q++)
                B.preds.push_back(g.pred[GB.pred_at + q]);
        }
    }
}

std::vector<uint32_t> compute_ipdom_subset(const IrModule& m, const std::vector<BlockId>& nodes,
                                           const std::function<bool(BlockId, BlockId)>& is_local_succ) {
    const uint32_t nb = uint32_t(m.blocks.size()), V = nb;
    std::vector<std::vector<uint32_t>> rsucc(nb + 1);
    for (BlockId b : nodes) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        bool any_in = false, any_out = false;
        for (BlockId s : m.blocks[b].succs) {
            if (is_local_succ(b, s)) {
                rsucc[s].push_back(b);
                any_in = true;
            } else {
                any_out = true;
            }
        }
        if (!any_in || any_out)
            rsucc[V].push_back(b);
    }
    std::vector<uint32_t> po(nb + 1, kNo), order;
    std::vector<uint8_t> seen(nb + 1, 0);
    std::vector<std::pair<uint32_t, size_t>> stk{{V, 0}};
    seen[V] = 1;
    while (!stk.empty()) {
        auto& [u, k] = stk.back();
        if (k < rsucc[u].size()) {
            const uint32_t v = rsucc[u][k++];
            if (!seen[v]) {
                seen[v] = 1;
                stk.push_back({v, 0});
            }
        } else {
            po[u] = uint32_t(order.size());
            order.push_back(u);
            stk.pop_back();
        }
    }
    std::vector<uint32_t> ip(nb + 1, kNo);
    ip[V] = V;
    for (bool ch = true; ch;) {
        ch = false;
        for (size_t k = order.size(); k-- > 0;) {
            const uint32_t u = order[k];
            if (u == V)
                continue;
            uint32_t d = kNo;
            if (m.blocks[u].succs.empty()) {
                d = V;
            } else {
                for (BlockId s : m.blocks[u].succs) {
                    const uint32_t t = is_local_succ(u, s) ? s : V;
                    if (t > V || ip[t] == kNo)
                        continue;
                    if (d == kNo) {
                        d = t;
                        continue;
                    }
                    uint32_t a = t, b2 = d;
                    while (a != b2) {
                        while (po[a] < po[b2])
                            a = ip[a];
                        while (po[b2] < po[a])
                            b2 = ip[b2];
                    }
                    d = a;
                }
            }
            if (d != ip[u]) {
                ip[u] = d;
                ch = true;
            }
        }
    }
    return ip;
}

std::vector<uint32_t> compute_ipdom(const IrModule& m) {
    const uint32_t nb = uint32_t(m.blocks.size());
    return compute_ipdom_subset(m, m.rpo, [&](BlockId, BlockId s) { return s < nb && !m.blocks[s].dead; });
}

} // namespace xlat::ir::regions_detail
