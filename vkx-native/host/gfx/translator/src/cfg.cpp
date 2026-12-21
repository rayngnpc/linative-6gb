#include "cfg.h"

#include <algorithm>

namespace xlat {

using namespace isa;

bool Cfg::is_back(uint32_t from, uint32_t to) const {
    return std::binary_search(back.begin(), back.end(), uint64_t(from) << 32 | to);
}

bool Cfg::dominates(uint32_t a, uint32_t b) const {
    while (blocks[b].rpo > blocks[a].rpo)
        b = blocks[b].idom;
    return a == b;
}

std::vector<uint32_t> Cfg::loop_depths(size_t nb) const {
    std::vector<uint32_t> loop_depth(nb, 0);
    if (loops == 0)
        return loop_depth;
    std::vector<uint32_t> mark(nb, 0), wl;
    uint32_t stamp = 0;
    for (uint32_t h : order) {
        if (h >= nb || !blocks[h].header)
            continue;
        ++stamp;
        mark[h] = stamp;
        wl.clear();
        for (uint64_t e : back) {
            if (uint32_t(e) == h) {
                const uint32_t u = uint32_t(e >> 32);
                if (u < nb && mark[u] != stamp) {
                    mark[u] = stamp;
                    wl.push_back(u);
                }
            }
        }
        loop_depth[h]++;
        while (!wl.empty()) {
            const uint32_t x = wl.back();
            wl.pop_back();
            loop_depth[x]++;
            const Cfg::Block& GB = blocks[x];
            for (uint32_t q = 0; q < GB.npred; q++) {
                const uint32_t pr = pred[GB.pred_at + q];
                if (pr < nb && mark[pr] != stamp) {
                    mark[pr] = stamp;
                    wl.push_back(pr);
                }
            }
        }
    }
    return loop_depth;
}

namespace {

bool is_cbranch(uint16_t op) {
    return op == I_s_cbranch_scc0 || op == I_s_cbranch_scc1 || op == I_s_cbranch_vccz || op == I_s_cbranch_vccnz ||
           op == I_s_cbranch_execz || op == I_s_cbranch_execnz;
}

constexpr uint32_t kNo = 0xffffffffu;

// Reverse post-order, predecessors, dominators, back edges, loops and merge nodes, from the blocks and edges.
void analyse(Cfg& g) {
    const uint32_t nb = uint32_t(g.blocks.size());
    // Reverse post-order by the census's depth-first walk (successors in order), retreating edges on the way.
    std::vector<uint32_t> state(nb, 0);
    std::vector<uint64_t> retreating;
    std::vector<std::pair<uint32_t, uint32_t>> stack;
    g.order.clear();
    stack.push_back({0, 0});
    state[0] = 1;
    while (!stack.empty()) {
        auto [b, i] = stack.back();
        stack.pop_back();
        const Cfg::Block& B = g.blocks[b];
        if (i < B.nsucc) {
            stack.push_back({b, i + 1});
            uint32_t t = g.succ[B.succ_at + i];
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
    for (uint32_t i = 0; i < nb; i++)
        g.blocks[i].rpo = kNo;
    for (uint32_t i = 0; i < g.order.size(); i++)
        g.blocks[g.order[i]].rpo = i;
    // Predecessors, in reverse post-order of the source.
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
    // Dominators (Cooper, Harvey, Kennedy).
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].idom = kNo;
    g.blocks[0].idom = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t i = 1; i < g.order.size(); i++) {
            uint32_t b = g.order[i];
            uint32_t nw = kNo;
            const Cfg::Block& B = g.blocks[b];
            for (uint32_t q = 0; q < B.npred; q++) {
                uint32_t p = g.pred[B.pred_at + q];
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
    // Back edges, loops, merge nodes.
    g.back.clear();
    g.irreducible_edges = 0;
    for (uint64_t e : retreating) {
        uint32_t u = uint32_t(e >> 32), v = uint32_t(e);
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
            uint32_t t = g.succ[g.blocks[b].succ_at + q];
            if (!g.is_back(b, t))
                cnt[t]++;
        }
    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].merge = cnt[b] >= 2;
}

// Node splitting (design section 2, piece S8). A strongly connected region entered at two or more blocks gets one
// header h, a block of the region; every entry e other than h is copied together with the region's blocks it
// reaches without passing h, and the edges from outside the region into e go to the copy. A copy leaves only to h or
// out of the region, so the region then has the one entry h. h is the block that makes the copies smallest in
// instructions: in the corpus either one of two entries (the other, the compiler's duplicated loop guard, is
// copied) or the block where two entries join (the blocks between the entries and the join are copied, never the
// loop). Repeated until the graph is reducible; the copies together are bounded by the program's own instruction
// count, past which the graph is left irreducible and refused.

// A strongly connected region with two or more entries; empty when there is none. Tarjan's components of the whole
// graph, then of each single-entry region without its entry (the loops inside it).
std::vector<uint32_t> multi_entry_region(const Cfg& g) {
    const uint32_t nb = uint32_t(g.blocks.size());
    std::vector<uint32_t> region(nb, 0), index(nb), low(nb), in_scc(nb, 0), stk, scc;
    std::vector<uint8_t> on(nb, 0);
    std::vector<std::pair<uint32_t, uint32_t>> call;
    std::vector<std::vector<uint32_t>> work{g.order};
    uint32_t regions = 0, stamp = 0;
    while (!work.empty()) {
        const std::vector<uint32_t> nodes = std::move(work.back());
        work.pop_back();
        const uint32_t r = ++regions;
        for (uint32_t b : nodes) {
            region[b] = r;
            index[b] = kNo;
        }
        uint32_t counter = 0;
        for (uint32_t root : nodes) {
            if (index[root] != kNo)
                continue;
            index[root] = low[root] = counter++;
            stk.push_back(root);
            on[root] = 1;
            call.push_back({root, 0});
            while (!call.empty()) {
                const uint32_t v = call.back().first, i = call.back().second;
                const Cfg::Block& B = g.blocks[v];
                if (i < B.nsucc) {
                    call.back().second++;
                    const uint32_t w = g.succ[B.succ_at + i];
                    if (region[w] != r)
                        continue;
                    if (index[w] == kNo) {
                        index[w] = low[w] = counter++;
                        stk.push_back(w);
                        on[w] = 1;
                        call.push_back({w, 0});
                    } else if (on[w]) {
                        low[v] = std::min(low[v], index[w]);
                    }
                    continue;
                }
                call.pop_back();
                if (!call.empty())
                    low[call.back().first] = std::min(low[call.back().first], low[v]);
                if (low[v] != index[v])
                    continue;
                scc.clear();
                for (uint32_t w = kNo; w != v;) {
                    w = stk.back();
                    stk.pop_back();
                    on[w] = 0;
                    scc.push_back(w);
                }
                bool cyclic = scc.size() > 1;
                for (uint32_t q = 0; q < B.nsucc; q++)
                    cyclic |= g.succ[B.succ_at + q] == v;
                if (!cyclic)
                    continue;
                ++stamp;
                for (uint32_t b : scc)
                    in_scc[b] = stamp;
                std::vector<uint32_t> inner;
                uint32_t entries = 0;
                for (uint32_t b : scc) {
                    bool entry = b == 0;
                    const Cfg::Block& E = g.blocks[b];
                    for (uint32_t q = 0; q < E.npred; q++)
                        entry |= in_scc[g.pred[E.pred_at + q]] != stamp;
                    entries += entry;
                    if (!entry)
                        inner.push_back(b);
                }
                if (entries > 1)
                    return scc;
                if (!inner.empty())
                    work.push_back(std::move(inner));
            }
        }
    }
    return {};
}

// The region's blocks reached from `e` without passing `h` (e first), and their instruction count.
uint32_t reach(const Cfg& g, const std::vector<uint8_t>& in, uint32_t e, uint32_t h, std::vector<uint32_t>& out) {
    out.assign(1, e);
    std::vector<uint8_t> seen(g.blocks.size(), 0);
    seen[e] = 1;
    uint32_t size = 0;
    for (size_t k = 0; k < out.size(); k++) {
        const Cfg::Block& B = g.blocks[out[k]];
        size += B.last - B.first + 1;
        for (uint32_t q = 0; q < B.nsucc; q++) {
            const uint32_t t = g.succ[B.succ_at + q];
            if (in[t] && t != h && !seen[t]) {
                seen[t] = 1;
                out.push_back(t);
            }
        }
    }
    return size;
}

// Copies, for every entry but `h`, the part of the region it reaches, and moves the edges from outside to the copy.
void split_at(Cfg& g, const std::vector<uint8_t>& in, const std::vector<uint32_t>& entries, uint32_t h) {
    const uint32_t nb = uint32_t(in.size());
    std::vector<uint32_t> part, copy_of(nb, kNo);
    for (uint32_t e : entries) {
        if (e == h)
            continue;
        g.split_instructions += reach(g, in, e, h, part);
        for (uint32_t k = 0; k < part.size(); k++)
            copy_of[part[k]] = uint32_t(g.blocks.size()) + k;
        for (uint32_t b : part) {
            Cfg::Block c = g.blocks[b];
            c.succ_at = uint32_t(g.succ.size());
            for (uint32_t q = 0; q < c.nsucc; q++) {
                const uint32_t t = g.succ[g.blocks[b].succ_at + q];
                g.succ.push_back(copy_of[t] != kNo ? copy_of[t] : t);
            }
            g.blocks.push_back(c);
        }
        for (uint32_t p = 0; p < nb; p++)
            if (!in[p])
                for (uint32_t q = 0; q < g.blocks[p].nsucc; q++)
                    if (g.succ[g.blocks[p].succ_at + q] == e)
                        g.succ[g.blocks[p].succ_at + q] = copy_of[e];
        for (uint32_t b : part)
            copy_of[b] = kNo;
    }
    analyse(g);
}

// Splits until the graph is reducible or the copies would pass `budget` instructions.
void split_nodes(Cfg& g, uint32_t budget) {
    while (g.irreducible_edges) {
        const std::vector<uint32_t> scc = multi_entry_region(g);
        if (scc.empty())
            return;
        std::vector<uint8_t> in(g.blocks.size(), 0);
        for (uint32_t b : scc)
            in[b] = 1;
        std::vector<uint32_t> entries, part;
        for (uint32_t b : scc) {
            bool entry = b == 0;
            const Cfg::Block& E = g.blocks[b];
            for (uint32_t q = 0; q < E.npred; q++)
                entry |= !in[g.pred[E.pred_at + q]];
            if (entry)
                entries.push_back(b);
        }
        // Every block of the region is a candidate header, the first in reverse post-order on a tie; the program's
        // entry, having no edge to move, must be it.
        std::vector<uint32_t> candidates = in[0] ? std::vector<uint32_t>{0} : scc;
        std::sort(candidates.begin(), candidates.end(),
                  [&](uint32_t a, uint32_t b) { return g.blocks[a].rpo < g.blocks[b].rpo; });
        uint32_t header = kNo, cost = kNo;
        for (uint32_t h : candidates) {
            uint32_t c = 0;
            for (uint32_t e : entries)
                if (e != h)
                    c += reach(g, in, e, h, part);
            if (c < cost)
                header = h, cost = c;
        }
        if (g.split_instructions + cost > budget)
            return;
        split_at(g, in, entries, header);
    }
}

} // namespace

void build_cfg(const Decoded& d, Cfg& g, bool split) {
    const uint32_t n = uint32_t(d.insts.size());
    auto index_at = [&](uint32_t byte_off) -> uint32_t { // instruction index at a byte offset, kNo if none
        uint32_t w = byte_off / 4;
        if (w >= d.words)
            return kNo;
        uint32_t a = d.at[w];
        return a && a != Decoded::kInterior ? a - 1 : kNo;
    };
    // Instruction-level successors (census cfg): at most two each, except s_setpc (every return site).
    std::vector<uint32_t>& ret = g.tmp2;
    ret.clear();
    for (uint64_t c : d.calls) {
        const Inst& call = d.insts[index_at(uint32_t(c >> 32))];
        uint32_t r = index_at(call.off + call.words * 4);
        if (r != kNo)
            ret.push_back(r);
    }
    // succ_of(k) fills up to the return-site count; for speed the common cases are computed inline below.
    auto next_of = [&](uint32_t k) { return index_at(d.insts[k].off + d.insts[k].words * 4); };
    auto succ_of = [&](uint32_t k, uint32_t* out) -> uint32_t {
        const Inst& in = d.insts[k];
        const uint16_t op = in.op;
        if (op == I_s_endpgm || op == I_s_code_end)
            return 0;
        if (op == I_s_branch) {
            out[0] = index_at(uint32_t(in.branch_target()));
            return 1;
        }
        if (is_cbranch(op)) {
            out[0] = index_at(uint32_t(in.branch_target()));
            uint32_t nx = next_of(k);
            if (nx == kNo)
                return 1;
            out[1] = nx;
            return 2;
        }
        if (op == I_s_swappc_b64) {
            for (uint64_t c : d.calls)
                if (uint32_t(c >> 32) == in.off) {
                    out[0] = index_at(uint32_t(c));
                    return 1;
                }
        }
        if (op == I_s_setpc_b64) {
            for (uint64_t j : d.jumps)
                if (uint32_t(j >> 32) == in.off) {
                    out[0] = index_at(uint32_t(j));
                    return 1;
                }
            return kNo; // the return sites
        }
        uint32_t nx = next_of(k);
        if (nx == kNo)
            return 0;
        out[0] = nx;
        return 1;
    };
    auto succs = [&](uint32_t k, uint32_t* buf, const uint32_t*& p) -> uint32_t {
        uint32_t c = succ_of(k, buf);
        if (c == kNo) {
            p = ret.data();
            return uint32_t(ret.size());
        }
        p = buf;
        return c;
    };

    // Leaders (census blocks_of).
    std::vector<uint32_t>& preds = g.tmp;
    preds.assign(n + 1, 0);
    uint32_t buf[2];
    const uint32_t* sp;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t c = succs(k, buf, sp);
        for (uint32_t j = 0; j < c; j++)
            preds[sp[j]]++;
    }
    std::vector<uint32_t>& lead = g.leader; // per instruction: block index + 1 when it leads one
    lead.assign(n, 0);
    lead[0] = 1;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t c = succs(k, buf, sp);
        uint32_t nx = next_of(k);
        if (c != 1 || sp[0] != nx) {
            for (uint32_t j = 0; j < c; j++)
                lead[sp[j]] = 1;
            if (nx != kNo)
                lead[nx] = 1;
        } else if (nx != kNo && preds[nx] > 1) {
            lead[nx] = 1;
        }
    }
    g.blocks.clear();
    for (uint32_t k = 0; k < n; k++)
        if (lead[k]) {
            lead[k] = uint32_t(g.blocks.size()) + 1;
            Cfg::Block b{};
            b.first = k;
            g.blocks.push_back(b);
        }
    const uint32_t nb = uint32_t(g.blocks.size());
    g.succ.clear();
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t k = g.blocks[b].first;
        for (;;) {
            uint32_t c = succs(k, buf, sp);
            uint32_t nx = next_of(k);
            if (nx != kNo && !lead[nx] && c == 1 && sp[0] == nx)
                k = nx;
            else
                break;
        }
        g.blocks[b].last = k;
        g.blocks[b].succ_at = uint32_t(g.succ.size());
        uint32_t c = succs(k, buf, sp);
        for (uint32_t j = 0; j < c; j++) {
            if (!lead[sp[j]])
                continue;
            uint32_t t = lead[sp[j]] - 1;
            bool dup = false;
            for (uint32_t q = g.blocks[b].succ_at; q < g.succ.size(); q++)
                dup |= g.succ[q] == t;
            if (!dup)
                g.succ.push_back(t);
        }
        g.blocks[b].nsucc = uint32_t(g.succ.size()) - g.blocks[b].succ_at;
    }

    for (uint32_t b = 0; b < nb; b++)
        g.blocks[b].orig = b;
    g.split_instructions = 0;
    analyse(g);
    if (split && g.irreducible_edges)
        split_nodes(g, n);
}

// census cfg_stats: do_tree, node_within, do_branch, with an explicit task stack, plus natural-loop exit lifting:
// any block dominated by a block inside a natural loop L that is itself outside L is lifted out of L as an
// open_block right before open_loop(H_out), preventing small loops from swallowing the rest of the program.
bool structure(const Cfg& g, Structure& s) {
    s.events.clear();
    s.direct = s.breaks = s.ladder = s.ladder_loop = s.cont_outer = s.maxdepth = s.blocks_wrapped = 0;
    if (g.irreducible_edges)
        return false;
    const uint32_t nb = uint32_t(g.blocks.size());

    // Natural loop membership: innermost enclosing loop header for each block, and parent loop for each header.
    std::vector<uint32_t> inner_loop(nb, kNo), loop_parent(nb, kNo);
    if (g.loops > 0) {
        std::vector<uint32_t> mark(nb, 0), wl;
        uint32_t stamp = 0;
        for (uint32_t h : g.order) {
            if (!g.blocks[h].header)
                continue;
            loop_parent[h] = inner_loop[h];
            ++stamp;
            mark[h] = stamp;
            wl.clear();
            for (uint64_t e : g.back) {
                if (uint32_t(e) == h) {
                    const uint32_t u = uint32_t(e >> 32);
                    if (mark[u] != stamp) {
                        mark[u] = stamp;
                        wl.push_back(u);
                    }
                }
            }
            inner_loop[h] = h;
            while (!wl.empty()) {
                const uint32_t x = wl.back();
                wl.pop_back();
                inner_loop[x] = h;
                const Cfg::Block& B = g.blocks[x];
                for (uint32_t q = 0; q < B.npred; q++) {
                    const uint32_t p = g.pred[B.pred_at + q];
                    if (mark[p] != stamp) {
                        mark[p] = stamp;
                        wl.push_back(p);
                    }
                }
            }
        }
    }

    // Classify dominator-tree children: blocks whose idom is inside a natural loop L that does not contain the block
    // itself are lifted to the outermost such loop header (`exits_at`/`exits`, emitted before `open_loop`); other
    // merge children stay attached to their idom (`children_at`/`children`). Both lists are in decreasing RPO.
    std::vector<uint8_t> lifted(nb, 0);
    std::vector<uint32_t> lift_to(nb, kNo);
    std::vector<uint32_t> exits_at(nb + 1, 0);
    s.children_at.assign(nb + 1, 0);
    for (uint32_t i = 1; i < g.order.size(); i++) {
        const uint32_t b = g.order[i];
        const uint32_t lb = g.blocks[b].header ? loop_parent[b] : inner_loop[b];
        const uint32_t li = inner_loop[g.blocks[b].idom];
        if (li != lb) {
            uint32_t h = li;
            while (h != kNo && loop_parent[h] != lb)
                h = loop_parent[h];
            if (h != kNo) {
                lifted[b] = 1;
                lift_to[b] = h;
                exits_at[h + 1]++;
                continue;
            }
        }
        if (g.blocks[b].merge)
            s.children_at[g.blocks[b].idom + 1]++;
    }
    for (uint32_t b = 0; b < nb; b++) {
        s.children_at[b + 1] += s.children_at[b];
        exits_at[b + 1] += exits_at[b];
    }
    s.children.assign(s.children_at[nb], 0);
    std::vector<uint32_t> exits(exits_at[nb], 0);
    {
        std::vector<uint32_t> fill_c(s.children_at.begin(), s.children_at.end() - 1);
        std::vector<uint32_t> fill_e(exits_at.begin(), exits_at.end() - 1);
        for (uint32_t i = uint32_t(g.order.size()); i-- > 1;) { // decreasing reverse post-order
            const uint32_t b = g.order[i];
            if (lifted[b])
                exits[fill_e[lift_to[b]]++] = b;
            else if (g.blocks[b].merge)
                s.children[fill_c[g.blocks[b].idom]++] = b;
        }
    }
    s.frames.clear();
    s.tasks.clear();
    enum : uint8_t { T_TREE, T_LOOP_EXITS, T_WITHIN, T_EMIT, T_BRANCH };
    auto push_frame = [&](uint8_t kind, uint32_t node, int32_t parent) {
        s.frames.push_back({kind, node, parent});
        return int32_t(s.frames.size()) - 1;
    };
    auto emit = [&](Event::Kind k, uint32_t a, uint32_t b = 0, uint32_t c = 0) { s.events.push_back({k, a, b, c}); };
    // Task kinds: TREE(x, ctx); LOOP_EXITS(x, i, ctx); WITHIN(x, i = next merge child index, ctx);
    // EMIT(event kind in i, a = x); BRANCH(src x, target i, ctx).
    s.tasks.push_back({T_TREE, 0, 0, -1});
    while (!s.tasks.empty()) {
        Structure::Task t = s.tasks.back();
        s.tasks.pop_back();
        switch (t.kind) {
        case T_EMIT:
            emit(Event::Kind(t.i), t.x);
            break;
        case T_TREE: {
            uint32_t x = t.x;
            int32_t ctx = t.ctx;
            if (g.blocks[x].header)
                s.tasks.push_back({T_LOOP_EXITS, x, exits_at[x], ctx});
            else
                s.tasks.push_back({T_WITHIN, x, s.children_at[x], ctx});
            break;
        }
        case T_LOOP_EXITS: {
            uint32_t x = t.x;
            if (t.i < exits_at[x + 1]) {
                uint32_t y = exits[t.i];
                s.blocks_wrapped++;
                emit(Event::open_block, y);
                s.tasks.push_back({T_TREE, y, 0, t.ctx});
                s.tasks.push_back({T_EMIT, y, Event::close_block, -1});
                s.tasks.push_back({T_LOOP_EXITS, x, t.i + 1, push_frame(1, y, t.ctx)});
                break;
            }
            int32_t lctx = push_frame(2, x, t.ctx);
            emit(Event::open_loop, x);
            s.tasks.push_back({T_EMIT, x, Event::close_loop, -1});
            s.tasks.push_back({T_WITHIN, x, s.children_at[x], lctx});
            break;
        }
        case T_WITHIN: {
            uint32_t x = t.x;
            if (t.i < s.children_at[x + 1]) {
                uint32_t y = s.children[t.i];
                s.blocks_wrapped++;
                emit(Event::open_block, y);
                // after the inner part: close the block, then y's own tree in the outer context
                s.tasks.push_back({T_TREE, y, 0, t.ctx});
                s.tasks.push_back({T_EMIT, y, Event::close_block, -1});
                s.tasks.push_back({T_WITHIN, x, t.i + 1, push_frame(1, y, t.ctx)});
                break;
            }
            uint32_t depth = 0;
            for (int32_t f = t.ctx; f >= 0; f = s.frames[f].parent)
                depth++;
            s.maxdepth = std::max(s.maxdepth, depth);
            emit(Event::node, x);
            const Cfg::Block& B = g.blocks[x];
            if (B.nsucc == 0) {
                emit(Event::go_return, x);
            } else if (B.nsucc == 1) {
                s.tasks.push_back({T_BRANCH, x, g.succ[B.succ_at], t.ctx});
            } else {
                emit(Event::branch_if, x);
                // pushed in reverse: taken side, else, fall-through side, end
                s.tasks.push_back({T_EMIT, x, Event::branch_end, -1});
                for (uint32_t q = B.nsucc; q-- > 0;) {
                    s.tasks.push_back({T_BRANCH, x, g.succ[B.succ_at + q], push_frame(0, 0, t.ctx)});
                    if (q)
                        s.tasks.push_back({T_EMIT, x, Event::branch_else, -1});
                }
            }
            break;
        }
        case T_BRANCH: {
            uint32_t src = t.x, tgt = t.i;
            if (g.is_back(src, tgt)) {
                uint32_t crossed = 0;
                for (int32_t f = t.ctx; f >= 0; f = s.frames[f].parent) {
                    if (s.frames[f].kind == 2 && s.frames[f].node == tgt)
                        break;
                    if (s.frames[f].kind == 2)
                        crossed++;
                }
                if (crossed)
                    s.cont_outer++;
                emit(Event::go_continue, src, tgt, crossed);
                break;
            }
            if (g.blocks[tgt].merge || lifted[tgt]) {
                uint32_t blocks = 0, loops = 0;
                for (int32_t f = t.ctx; f >= 0; f = s.frames[f].parent) {
                    if (s.frames[f].kind == 1 && s.frames[f].node == tgt)
                        break;
                    if (s.frames[f].kind == 1)
                        blocks++;
                    else if (s.frames[f].kind == 2)
                        loops++;
                }
                if (blocks == 0 && loops == 0)
                    s.direct++;
                else if (blocks == 0 && loops == 1)
                    s.breaks++;
                else if (loops)
                    s.ladder_loop++;
                else
                    s.ladder++;
                emit(Event::go_break, src, tgt, blocks << 16 | loops);
                break;
            }
            s.tasks.push_back({T_TREE, tgt, 0, t.ctx});
            break;
        }
        }
    }
    return true;
}

} // namespace xlat
