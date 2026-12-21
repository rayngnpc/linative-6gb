// IR query, loop discovery, and predicate/mask implication helpers for pass_rayquery.
#include "pass_rayquery_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir::rq_detail {

// Strip transparent Copy / Bitcast wrappers.
ValueId strip_cast(const IrModule& m, ValueId v) {
    for (int d = 0; d < 16 && v && v < m.insts.size(); ++d) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Copy || ins.op == Op::Bitcast) {
            v = ins.args[0];
            continue;
        }
        break;
    }
    return v;
}

bool get_const_u32(const IrModule& m, ValueId v, uint32_t& out) {
    v = strip_cast(m, v);
    if (!v || v >= m.insts.size())
        return false;
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::Const32) {
        out = uint32_t(ins.imm);
        return true;
    }
    if (ins.op == Op::IBfRev) {
        uint32_t x = 0;
        if (get_const_u32(m, ins.args[0], x)) {
            uint32_t r = 0;
            for (int b = 0; b < 32; ++b)
                r = (r << 1) | ((x >> b) & 1u);
            out = r;
            return true;
        }
    }
    return false;
}

bool get_const_f32_bits(const IrModule& m, ValueId v, uint32_t& out) {
    return get_const_u32(m, v, out);
}

// Peel Copy / Bitcast / LaneSelect(cond, new_v, old_v) -> new_v when cond matches or is active.
ValueId peel_lane_select_new(const IrModule& m, ValueId v, ValueId expected_cond) {
    for (int d = 0; d < 8 && v && v < m.insts.size(); ++d) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Copy || ins.op == Op::Bitcast) {
            v = ins.args[0];
            continue;
        }
        if (ins.op == Op::LaneSelect && (!expected_cond || ins.args[0] == expected_cond)) {
            v = ins.args[1];
            continue;
        }
        break;
    }
    return v;
}

// Compute the natural loop body for a given back-edge (latch -> hdr).
std::unordered_set<BlockId> compute_natural_loop(const IrModule& m, const Cfg& g, BlockId hdr, BlockId latch) {
    std::unordered_set<BlockId> body;
    body.insert(hdr);
    if (latch == hdr)
        return body;
    std::vector<BlockId> work{latch};
    body.insert(latch);
    while (!work.empty()) {
        const BlockId b = work.back();
        work.pop_back();
        for (BlockId p : m.blocks[b].preds) {
            if (p >= m.blocks.size() || m.blocks[p].dead)
                continue;
            if (!g.dominates(hdr, p))
                continue;
            if (body.insert(p).second)
                work.push_back(p);
        }
    }
    return body;
}

// Forward declaration of per-epoch natural-loop cache helper (defined below with PredCache).
static bool find_innermost_loop_cached(const IrModule& m, const Cfg& g, BlockId blk, BlockId& out_hdr,
                                       std::unordered_set<BlockId>& out_body);

// Find the innermost natural loop containing `blk` (smallest block count).
bool find_innermost_loop(const IrModule& m, const Cfg& g, BlockId blk, BlockId& out_hdr,
                         std::unordered_set<BlockId>& out_body) {
    return find_innermost_loop_cached(m, g, blk, out_hdr, out_body);
}

// Build def-block map for all live instructions.
std::vector<BlockId> build_def_block(const IrModule& m) {
    std::vector<BlockId> def_blk(m.insts.size(), UINT32_MAX);
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                def_blk[id] = b;
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                def_blk[id] = b;
        if (B.term && !(m.insts[B.term].flags & IF_Dead))
            def_blk[B.term] = b;
    }
    return def_blk;
}

// Build use list (instruction -> users) for all live instructions.
std::vector<std::vector<ValueId>> build_users(const IrModule& m) {
    std::vector<std::vector<ValueId>> users(m.insts.size());
    auto add_u = [&](ValueId user, ValueId used) {
        if (used && used < users.size())
            users[used].push_back(user);
    };
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                add_u(id, ins.extra[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                add_u(id, a);
            for (ValueId a : ins.extra)
                add_u(id, a);
        }
        if (B.term && !(m.insts[B.term].flags & IF_Dead)) {
            const IrInst& ins = m.insts[B.term];
            for (ValueId a : ins.args)
                add_u(B.term, a);
            for (ValueId a : ins.extra)
                add_u(B.term, a);
        }
    }
    return users;
}

// Get incoming value of a Phi from predecessor `pred`.
ValueId phi_incoming(const IrInst& pins, BlockId pred) {
    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2)
        if (pins.extra[k + 1] == pred)
            return pins.extra[k];
    return 0;
}

// Return the modulo-2^32 offset from a loop counter through additions of constants.
static bool counter_offset(const IrModule& m, ValueId v, ValueId counter, uint32_t& offset) {
    offset = 0;
    for (int depth = 0; depth < 8; ++depth) {
        if (v == counter)
            return true;
        const IrInst* add = &m.insts[v];
        if (add->op == Op::Extract && add->sub == 0 && m.insts[add->args[0]].op == Op::IAddCarry)
            add = &m.insts[add->args[0]];
        else if (add->op != Op::IAdd)
            return false;
        uint32_t c;
        if (m.is_const32(add->args[1], c))
            v = add->args[0];
        else if (m.is_const32(add->args[0], c))
            v = add->args[1];
        else
            return false;
        offset += c;
    }
    return false;
}

// Return the selected operand when the induction variable determines an equality test.
static unsigned counted_select_arm(const IrModule& m, ValueId cond, ValueId counter, uint32_t index) {
    const auto& cmp = m.insts[cond];
    if (cmp.op != Op::ICmp || (cmp.sub != uint32_t(CmpPred::EQ) && cmp.sub != uint32_t(CmpPred::NE)))
        return 0;
    for (unsigned side = 0; side < 2; ++side) {
        uint32_t c, off;
        if (m.is_const32(cmp.args[side], c) && counter_offset(m, cmp.args[1 - side], counter, off))
            return ((index + off == c) == (cmp.sub == uint32_t(CmpPred::EQ))) ? 1 : 2;
    }
    return 0;
}

// Trace just the incoming value of one Phi through a bounded loop. A use outside the loop can
// see only the final iteration, because the latch has the only exit. Inside an iteration take
// both arms of every diamond and unknown select. Every non-forwarding use is an observation.
static bool seed_overwritten(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                             const std::unordered_set<BlockId>& body, BlockId hdr, BlockId latch, ValueId seed_phi,
                             ValueId counter, uint32_t start, uint32_t step, unsigned trips) {
    std::vector<ValueId> carry{seed_phi};
    for (unsigned iter = 0; iter < trips && !carry.empty(); ++iter) {
        std::vector<ValueId> work;
        work.swap(carry);
        std::unordered_set<ValueId> seen;
        while (!work.empty()) {
            const ValueId cur = work.back();
            work.pop_back();
            if (!seen.insert(cur).second)
                continue;
            for (ValueId u : users[cur]) {
                const auto& use = m.insts[u];
                if (!body.count(use.block)) {
                    if (iter + 1 == trips)
                        return false;
                    continue;
                }
                if (use.op == Op::Phi && use.block == hdr) {
                    if (phi_incoming(use, latch) == cur)
                        carry.push_back(u);
                    continue;
                }
                if (use.op == Op::Select || use.op == Op::LaneSelect) {
                    if (cur == use.args[0])
                        return false;
                    const auto arm = counted_select_arm(m, use.args[0], counter, start + iter * step);
                    if (arm && cur != use.args[arm])
                        continue;
                } else if (use.op != Op::Phi && use.op != Op::Copy && use.op != Op::Bitcast) {
                    return false;
                }
                work.push_back(u);
            }
        }
    }
    return true;
}

// A register used as a BVH node can later become a scalarized array element. Sever the preheader
// operand only if every path overwrites it before use, including on the final trip out of the loop.
bool clear_overwritten_loop_seeds(IrModule& m, const Cfg& g, const std::vector<std::vector<ValueId>>& users) {
    bool changed = false;
    for (uint64_t edge : g.back) {
        const BlockId hdr = uint32_t(edge), latch = uint32_t(edge >> 32);
        const auto& header = m.blocks[hdr];
        const auto& tail = m.blocks[latch];
        if (header.dead || tail.dead || header.preds.size() != 2 || tail.succs.size() != 2)
            continue;
        const auto& term = m.insts[tail.term];
        if (term.op != Op::CondBranch)
            continue;
        ValueId cond = term.args[0];
        bool repeat_on_true = BlockId(term.imm) == hdr;
        if (!repeat_on_true && BlockId(term.imm >> 32) != hdr)
            continue;
        if (m.insts[cond].op == Op::LNot) {
            cond = m.insts[cond].args[0];
            repeat_on_true = !repeat_on_true;
        }
        const auto& cmp = m.insts[cond];
        if (cmp.op != Op::ICmp || cmp.sub != uint32_t(repeat_on_true ? CmpPred::NE : CmpPred::EQ))
            continue;
        uint32_t limit;
        const unsigned side = m.insts[cmp.args[1]].op == Op::Const32 ? 1 : 0;
        if (!m.is_const32(cmp.args[side], limit))
            continue;
        const ValueId next = cmp.args[1 - side];
        const BlockId pre = header.preds[header.preds[0] == latch ? 1 : 0];
        for (ValueId ctr : header.phis) {
            const auto& phi = m.insts[ctr];
            uint32_t start, step;
            if ((phi.flags & IF_Dead) || phi.ty != Ty::U32 || phi_incoming(phi, latch) != next ||
                !m.is_const32(phi_incoming(phi, pre), start) || !counter_offset(m, next, ctr, step) || !step)
                continue;
            unsigned trips = 1;
            while (trips <= 32 && start + trips * step != limit)
                ++trips;
            if (trips > 32)
                break;
            const auto body = compute_natural_loop(m, g, hdr, latch);
            // In one iteration, all interior edges must go forward in RPO. An early exit
            // could expose a slot before its indexed write; an inner cycle would mix iterations.
            const BlockId exit = tail.succs[tail.succs[0] == hdr ? 1 : 0];
            bool simple = !body.count(pre) && !body.count(exit);
            for (BlockId b : body) {
                for (BlockId p : m.blocks[b].preds)
                    if (b != hdr && !body.count(p))
                        simple = false;
                for (BlockId s : m.blocks[b].succs) {
                    if (b == latch && (s == hdr || s == exit))
                        continue;
                    if (!body.count(s) || g.blocks[s].rpo <= g.blocks[b].rpo)
                        simple = false;
                }
            }
            if (!simple)
                break;
            for (ValueId pid : header.phis) {
                const auto& p = m.insts[pid];
                if ((p.flags & IF_Dead) || (p.ty != Ty::U32 && p.ty != Ty::F32))
                    continue;
                const ValueId init = phi_incoming(p, pre);
                if (!init || m.insts[init].op != Op::Phi ||
                    !seed_overwritten(m, users, body, hdr, latch, pid, ctr, start, step, trips))
                    continue;
                const ValueId zero = m.c32(0, p.ty);
                for (size_t i = 0; i < m.insts[pid].extra.size(); i += 2)
                    if (m.insts[pid].extra[i + 1] == pre)
                        m.insts[pid].extra[i] = zero;
                changed = true;
            }
            break;
        }
    }
    return changed;
}

// Trace a value inside the loop (possibly wrapped in Bitcast / Copy / LaneSelect / Select reset)
// back to its loop-header Phi.
ValueId trace_to_hdr_phi(const IrModule& m, BlockId hdr, ValueId v, int depth) {
    if (!v || v >= m.insts.size() || depth > 12)
        return 0;
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::Phi) {
        for (ValueId p : m.blocks[hdr].phis)
            if (p == v)
                return v;
        return 0;
    }
    if (ins.op == Op::Copy || ins.op == Op::Bitcast)
        return trace_to_hdr_phi(m, hdr, ins.args[0], depth + 1);
    if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
        if (ValueId r = trace_to_hdr_phi(m, hdr, ins.args[2], depth + 1))
            return r;
        return trace_to_hdr_phi(m, hdr, ins.args[1], depth + 1);
    }
    return 0;
}

// Check if `a` provably implies `b`:
//   - a == b
//   - a == Copy(x) => b
//   - a == LAnd(x, y) and (x => b || y => b)
//   - b == LAnd(x, y) and (a => x && a => y)
//   - a == Phi where every incoming arm is either `=> b` or a monotone back-edge `=> a`
//   - a == ICmp.EQ(c1, x) and b == ICmp.NE(c2, x) with c1 != c2
bool mask_implies_b1(const IrModule& m, ValueId mask_val, ValueId want_b1);

// Shared per-top-level-query step budget across mutually recursive B1/Mask predicate provers
// (b1_implies, mask_implies_b1, b1_implies_mask_rec, mask_subset_rec, mask_eq_b1) so cross-calls
// never reset budgets or blow up exponentially on deep MaskAnd/MaskLaneBit/Phi graphs.
namespace {
thread_local int g_pred_depth = 0;
thread_local int g_pred_budget = 0;
struct PredBudgetScope {
    PredBudgetScope(int init_budget = 2560) {
        if (g_pred_depth == 0)
            g_pred_budget = init_budget;
        ++g_pred_depth;
    }
    ~PredBudgetScope() { --g_pred_depth; }
};

struct PredCache {
    static constexpr size_t kSize = 65536;
    static constexpr size_t kMask = kSize - 1;
    struct Entry {
        uint64_t key = 0;
        uint32_t gen = 0;
        uint8_t val = 0;
    };
    std::vector<Entry> tbl;
    uint32_t gen = 1;
    PredCache() : tbl(kSize) {}
    struct LoopEntry {
        BlockId hdr = UINT32_MAX;
        std::unordered_set<BlockId> body;
    };
    bool loops_built = false;
    std::vector<LoopEntry> cached_loops;
    std::vector<std::vector<uint32_t>> blk_loops;
    bool sccs_built = false;
    std::vector<uint32_t> scc_id;
    std::vector<uint32_t> reach_epoch;
    uint32_t cur_reach_epoch = 0;
    std::vector<BlockId> reach_work;
    std::unordered_map<uint64_t, ValueId> phi_dg_cache;

    void clear_loops() {
        loops_built = false;
        cached_loops.clear();
        blk_loops.clear();
        sccs_built = false;
        scc_id.clear();
    }

    void ensure_sccs(const IrModule& m) {
        if (sccs_built)
            return;
        sccs_built = true;
        const size_t nb = m.blocks.size();
        scc_id.assign(nb, UINT32_MAX);
        std::vector<uint32_t> idx(nb, 0), low(nb, 0);
        std::vector<uint8_t> on_stk(nb, 0);
        std::vector<BlockId> tstk;
        tstk.reserve(nb);
        struct Frame {
            BlockId u;
            uint32_t si;
        };
        std::vector<Frame> cstk;
        cstk.reserve(nb);
        uint32_t cur_idx = 0;
        uint32_t cur_scc = 0;
        for (BlockId start : m.rpo) {
            if (start >= nb || m.blocks[start].dead || idx[start])
                continue;
            idx[start] = low[start] = ++cur_idx;
            on_stk[start] = 1;
            tstk.push_back(start);
            cstk.push_back({start, 0});
            while (!cstk.empty()) {
                Frame& f = cstk.back();
                const BlockId u = f.u;
                const auto& succs = m.blocks[u].succs;
                bool descended = false;
                while (f.si < succs.size()) {
                    const BlockId s = succs[f.si++];
                    if (s >= nb || m.blocks[s].dead)
                        continue;
                    if (!idx[s]) {
                        idx[s] = low[s] = ++cur_idx;
                        on_stk[s] = 1;
                        tstk.push_back(s);
                        cstk.push_back({s, 0});
                        descended = true;
                        break;
                    }
                    if (on_stk[s])
                        low[u] = std::min(low[u], idx[s]);
                }
                if (descended)
                    continue;
                if (low[u] == idx[u]) {
                    while (!tstk.empty()) {
                        const BlockId w = tstk.back();
                        tstk.pop_back();
                        on_stk[w] = 0;
                        scc_id[w] = cur_scc;
                        if (w == u)
                            break;
                    }
                    ++cur_scc;
                }
                const uint32_t u_low = low[u];
                cstk.pop_back();
                if (!cstk.empty()) {
                    const BlockId p = cstk.back().u;
                    low[p] = std::min(low[p], u_low);
                }
            }
        }
    }

    void ensure_loops(const IrModule& m, const Cfg& g) {
        if (loops_built)
            return;
        loops_built = true;
        cached_loops.clear();
        blk_loops.assign(m.blocks.size(), {});
        std::unordered_map<BlockId, std::vector<BlockId>> hdr_latches;
        for (uint64_t e : g.back) {
            const BlockId u = uint32_t(e >> 32);
            const BlockId v = uint32_t(e);
            if (v < m.blocks.size() && !m.blocks[v].dead && u < m.blocks.size() && !m.blocks[u].dead)
                hdr_latches[v].push_back(u);
        }
        cached_loops.reserve(hdr_latches.size());
        for (const auto& [hdr, latches] : hdr_latches) {
            std::unordered_set<BlockId> body;
            body.insert(hdr);
            for (BlockId latch : latches) {
                auto part = compute_natural_loop(m, g, hdr, latch);
                body.insert(part.begin(), part.end());
            }
            cached_loops.push_back({hdr, std::move(body)});
        }
        std::sort(cached_loops.begin(), cached_loops.end(), [](const LoopEntry& a, const LoopEntry& b) {
            if (a.body.size() != b.body.size())
                return a.body.size() < b.body.size();
            return a.hdr < b.hdr;
        });
        for (uint32_t li = 0; li < cached_loops.size(); ++li) {
            for (BlockId b : cached_loops[li].body) {
                if (b < blk_loops.size())
                    blk_loops[b].push_back(li);
            }
        }
    }

    void clear() {
        clear_loops();
        phi_dg_cache.clear();
        if (++gen == 0) {
            for (auto& e : tbl)
                e.gen = 0;
            gen = 1;
        }
    }
    static uint64_t make_key(uint64_t tag, ValueId a, ValueId b) noexcept {
        return (tag << 60) | (uint64_t(a & 0x3fffffffu) << 30) | uint64_t(b & 0x3fffffffu);
    }
    static size_t slot(uint64_t k) noexcept { return size_t((k * 0x9e3779b97f4a7c15ull) >> 48) & kMask; }
    bool lookup(uint64_t tag, ValueId a, ValueId b, bool& out) const noexcept {
        if ((a | b) >= 0x40000000u)
            return false;
        const uint64_t k = make_key(tag, a, b);
        const Entry& e = tbl[slot(k)];
        if (e.gen == gen && e.key == k) {
            out = (e.val != 0);
            return true;
        }
        return false;
    }
    void store(uint64_t tag, ValueId a, ValueId b, bool v) noexcept {
        if ((a | b) >= 0x40000000u)
            return;
        const uint64_t k = make_key(tag, a, b);
        Entry& e = tbl[slot(k)];
        e.key = k;
        e.gen = gen;
        e.val = v ? 1u : 0u;
    }
    bool stage5_match = false;
};
thread_local PredCache* g_pred_cache = nullptr;
thread_local PredCache* g_pred_cache_prev = nullptr;
} // namespace

PredCacheScope::PredCacheScope(bool stage5_match) {
    g_pred_cache_prev = g_pred_cache;
    g_pred_cache = new PredCache();
    g_pred_cache->stage5_match = stage5_match;
}
PredCacheScope::~PredCacheScope() {
    delete g_pred_cache;
    g_pred_cache = g_pred_cache_prev;
    g_pred_cache_prev = nullptr;
}
void PredCacheScope::clear() {
    if (g_pred_cache)
        g_pred_cache->clear();
}
void invalidate_rayquery_pred_cache() {
    if (g_pred_cache)
        g_pred_cache->clear();
}
bool cfg_can_reach_cached(const IrModule& m, BlockId src, BlockId dst) {
    if (src == dst)
        return true;
    const size_t nb = m.blocks.size();
    if (src >= nb || dst >= nb || m.blocks[src].dead || m.blocks[dst].dead)
        return false;
    if (g_pred_cache) {
        g_pred_cache->ensure_sccs(m);
        const uint32_t s_src = g_pred_cache->scc_id[src];
        const uint32_t s_dst = g_pred_cache->scc_id[dst];
        if (s_src != UINT32_MAX && s_dst != UINT32_MAX) {
            if (s_src == s_dst)
                return true;
            if (s_src < s_dst)
                return false;
            auto& seen = g_pred_cache->reach_epoch;
            if (seen.size() < nb)
                seen.resize(nb, 0);
            if (++g_pred_cache->cur_reach_epoch == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                g_pred_cache->cur_reach_epoch = 1;
            }
            const uint32_t ep = g_pred_cache->cur_reach_epoch;
            auto& work = g_pred_cache->reach_work;
            work.clear();
            work.push_back(src);
            seen[src] = ep;
            while (!work.empty()) {
                const BlockId b = work.back();
                work.pop_back();
                for (BlockId s : m.blocks[b].succs) {
                    if (s >= nb || m.blocks[s].dead)
                        continue;
                    if (s == dst)
                        return true;
                    const uint32_t ss = g_pred_cache->scc_id[s];
                    if (ss != UINT32_MAX && ss < s_dst)
                        continue;
                    if (ss == s_dst)
                        return true;
                    if (seen[s] != ep) {
                        seen[s] = ep;
                        work.push_back(s);
                    }
                }
            }
            return false;
        }
    }
    thread_local std::vector<uint32_t> fb_seen;
    thread_local uint32_t fb_epoch = 0;
    thread_local std::vector<BlockId> fb_work;
    if (fb_seen.size() < nb)
        fb_seen.resize(nb, 0);
    if (++fb_epoch == 0) {
        std::fill(fb_seen.begin(), fb_seen.end(), 0);
        fb_epoch = 1;
    }
    fb_work.clear();
    fb_work.push_back(src);
    fb_seen[src] = fb_epoch;
    while (!fb_work.empty()) {
        const BlockId b = fb_work.back();
        fb_work.pop_back();
        for (BlockId s : m.blocks[b].succs) {
            if (s >= nb || m.blocks[s].dead)
                continue;
            if (s == dst)
                return true;
            if (fb_seen[s] != fb_epoch) {
                fb_seen[s] = fb_epoch;
                fb_work.push_back(s);
            }
        }
    }
    return false;
}
bool pred_cache_lookup_phi_dg(ValueId phi_id, ValueId cur, int depth, ValueId& out) {
    if (!g_pred_cache || (phi_id | cur) >= 0x40000000u || depth < 0 || depth > 4)
        return false;
    const uint64_t k = (uint64_t(depth & 7) << 60) | (uint64_t(phi_id) << 30) | uint64_t(cur);
    auto it = g_pred_cache->phi_dg_cache.find(k);
    if (it == g_pred_cache->phi_dg_cache.end())
        return false;
    out = it->second;
    return true;
}
void pred_cache_store_phi_dg(ValueId phi_id, ValueId cur, int depth, ValueId val) {
    if (!g_pred_cache || (phi_id | cur) >= 0x40000000u || depth < 0 || depth > 4)
        return;
    const uint64_t k = (uint64_t(depth & 7) << 60) | (uint64_t(phi_id) << 30) | uint64_t(cur);
    g_pred_cache->phi_dg_cache[k] = val;
}
bool stage5_match_enabled() {
    return g_pred_cache && g_pred_cache->stage5_match;
}

static bool find_innermost_loop_cached(const IrModule& m, const Cfg& g, BlockId blk, BlockId& out_hdr,
                                       std::unordered_set<BlockId>& out_body) {
    if (g_pred_cache) {
        g_pred_cache->ensure_loops(m, g);
        if (blk >= g_pred_cache->blk_loops.size() || g_pred_cache->blk_loops[blk].empty())
            return false;
        const auto& le = g_pred_cache->cached_loops[g_pred_cache->blk_loops[blk][0]];
        out_hdr = le.hdr;
        out_body = le.body;
        return true;
    }
    bool found = false;
    size_t best_sz = SIZE_MAX;
    std::unordered_map<BlockId, std::vector<BlockId>> hdr_latches;
    for (uint64_t e : g.back) {
        const BlockId u = uint32_t(e >> 32);
        const BlockId v = uint32_t(e);
        if (v < m.blocks.size() && !m.blocks[v].dead && u < m.blocks.size() && !m.blocks[u].dead)
            hdr_latches[v].push_back(u);
    }
    for (const auto& [hdr, latches] : hdr_latches) {
        if (!g.dominates(hdr, blk))
            continue;
        std::unordered_set<BlockId> body;
        body.insert(hdr);
        for (BlockId latch : latches) {
            auto part = compute_natural_loop(m, g, hdr, latch);
            body.insert(part.begin(), part.end());
        }
        if (body.count(blk) && body.size() < best_sz) {
            best_sz = body.size();
            out_hdr = hdr;
            out_body = std::move(body);
            found = true;
        }
    }
    return found;
}

void find_containing_loops(const IrModule& m, const Cfg& g, BlockId blk,
                           std::vector<std::pair<BlockId, std::unordered_set<BlockId>>>& out) {
    out.clear();
    if (g_pred_cache) {
        g_pred_cache->ensure_loops(m, g);
        if (blk >= g_pred_cache->blk_loops.size())
            return;
        out.reserve(g_pred_cache->blk_loops[blk].size());
        for (uint32_t li : g_pred_cache->blk_loops[blk]) {
            const auto& le = g_pred_cache->cached_loops[li];
            out.emplace_back(le.hdr, le.body);
        }
        return;
    }
    std::unordered_map<BlockId, std::vector<BlockId>> hdr_latches;
    for (uint64_t e : g.back) {
        const BlockId u = uint32_t(e >> 32);
        const BlockId v = uint32_t(e);
        if (v < m.blocks.size() && !m.blocks[v].dead && u < m.blocks.size() && !m.blocks[u].dead)
            hdr_latches[v].push_back(u);
    }
    for (const auto& [lh, latches] : hdr_latches) {
        if (!g.dominates(lh, blk))
            continue;
        std::unordered_set<BlockId> body;
        body.insert(lh);
        for (BlockId lb : latches) {
            auto part = compute_natural_loop(m, g, lh, lb);
            body.insert(part.begin(), part.end());
        }
        if (body.count(blk))
            out.emplace_back(lh, std::move(body));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a.second.size() != b.second.size())
            return a.second.size() < b.second.size();
        return a.first < b.first;
    });
}

static bool mask_subset_rec(const IrModule& m, ValueId sub_m, ValueId sup_m, int depth, int& budget) {
    if (!sub_m || !sup_m || sub_m >= m.insts.size() || sup_m >= m.insts.size() || depth > 8 || budget <= 0 ||
        g_pred_budget <= 0)
        return false;
    if (sub_m == sup_m)
        return true;
    --budget;
    --g_pred_budget;
    const IrInst& si = m.insts[sub_m];
    const IrInst& di = m.insts[sup_m];
    if (si.op == Op::Copy)
        return mask_subset_rec(m, si.args[0], sup_m, depth + 1, budget);
    if (di.op == Op::Copy)
        return mask_subset_rec(m, sub_m, di.args[0], depth + 1, budget);
    if (si.op == Op::MaskAnd)
        return mask_subset_rec(m, si.args[0], sup_m, depth + 1, budget) ||
               mask_subset_rec(m, si.args[1], sup_m, depth + 1, budget);
    if (si.op == Op::MaskAndN2)
        return mask_subset_rec(m, si.args[0], sup_m, depth + 1, budget);
    if (si.op == Op::MaskSelect) {
        const ValueId t = strip_cast(m, si.args[1]), f = strip_cast(m, si.args[2]);
        const bool tz = t && t < m.insts.size() && m.insts[t].op == Op::MaskConst && m.insts[t].imm == 0ull;
        const bool fz = f && f < m.insts.size() && m.insts[f].op == Op::MaskConst && m.insts[f].imm == 0ull;
        if (fz)
            return mask_subset_rec(m, t, sup_m, depth + 1, budget);
        if (tz)
            return mask_subset_rec(m, f, sup_m, depth + 1, budget);
        return mask_subset_rec(m, t, sup_m, depth + 1, budget) && mask_subset_rec(m, f, sup_m, depth + 1, budget);
    }
    if (di.op == Op::MaskAnd)
        return mask_subset_rec(m, sub_m, di.args[0], depth + 1, budget) &&
               mask_subset_rec(m, sub_m, di.args[1], depth + 1, budget);
    if (di.op == Op::MaskOr)
        return mask_subset_rec(m, sub_m, di.args[0], depth + 1, budget) ||
               mask_subset_rec(m, sub_m, di.args[1], depth + 1, budget);
    if (si.op == Op::MaskFromLane && di.op == Op::MaskFromLane)
        return b1_implies(m, si.args[0], di.args[0], depth + 1);
    return false;
}

static bool b1_implies_mask_rec(const IrModule& m, ValueId b1_val, ValueId mask_val, int depth, int& budget) {
    if (!b1_val || !mask_val || b1_val >= m.insts.size() || mask_val >= m.insts.size() || depth > 8 || budget <= 0 ||
        g_pred_budget <= 0)
        return false;
    --budget;
    --g_pred_budget;
    if (depth == 0 && mask_eq_b1(m, mask_val, b1_val))
        return true;
    const IrInst& mi = m.insts[mask_val];
    if (mi.op == Op::Copy)
        return b1_implies_mask_rec(m, b1_val, mi.args[0], depth + 1, budget);
    if (mi.op == Op::MaskFromLane)
        return b1_implies(m, b1_val, mi.args[0], depth + 1);
    if (mi.op == Op::MaskAnd)
        return b1_implies_mask_rec(m, b1_val, mi.args[0], depth + 1, budget) &&
               b1_implies_mask_rec(m, b1_val, mi.args[1], depth + 1, budget);
    if (mi.op == Op::MaskOr)
        return b1_implies_mask_rec(m, b1_val, mi.args[0], depth + 1, budget) ||
               b1_implies_mask_rec(m, b1_val, mi.args[1], depth + 1, budget);
    const IrInst& bi = m.insts[b1_val];
    if (bi.op == Op::Copy)
        return b1_implies_mask_rec(m, bi.args[0], mask_val, depth + 1, budget);
    if (bi.op == Op::LAnd)
        return b1_implies_mask_rec(m, bi.args[0], mask_val, depth + 1, budget) ||
               b1_implies_mask_rec(m, bi.args[1], mask_val, depth + 1, budget);
    if (bi.op == Op::MaskLaneBit)
        return mask_subset_rec(m, bi.args[0], mask_val, depth + 1, budget);
    return false;
}

bool b1_implies_rec(const IrModule& m, ValueId a, ValueId b, std::unordered_set<ValueId>& active_phis,
                    std::unordered_set<uint64_t>& failed, int depth, int& budget) {
    if (!a || !b || depth > 16 || budget <= 0 || g_pred_budget <= 0)
        return false;
    if (a == b)
        return true;
    {
        bool b_const = false;
        if (m.is_const_bool(b, b_const) && b_const)
            return true;
        const IrInst& b_chk = m.insts[b];
        // Op::Dpp16 write_ok (Extract.1) with bound_ctrl=1 and full row/bank masks (0xf/0xf) is unconditionally true
        // for every lane across all wave lowering modes.
        if (b_chk.op == Op::Extract && b_chk.sub == 1 && b_chk.args[0] < m.insts.size() &&
            m.insts[b_chk.args[0]].op == Op::Dpp16) {
            const uint64_t dimm = m.insts[b_chk.args[0]].imm;
            if (dpp16_bound_ctrl(dimm) && dpp16_row_mask(dimm) == 0xfu && dpp16_bank_mask(dimm) == 0xfu)
                return true;
        }
    }
    const uint64_t mkey = (uint64_t(a) << 32) | uint64_t(b);
    if (failed.count(mkey))
        return false;
    --budget;
    --g_pred_budget;
    const IrInst& ins = m.insts[a];
    if (ins.op == Op::Copy && b1_implies_rec(m, ins.args[0], b, active_phis, failed, depth + 1, budget))
        return true;
    if (ins.op == Op::MaskLaneBit && depth < 6 && g_pred_budget > 16) {
        static thread_local int mask_b1_guard = 0;
        if (mask_b1_guard < 2) {
            ++mask_b1_guard;
            const int saved = g_pred_budget;
            const int cap = std::min(saved, 64);
            g_pred_budget = cap;
            const bool ok = mask_implies_b1(m, ins.args[0], b);
            g_pred_budget = saved - (cap - g_pred_budget);
            --mask_b1_guard;
            if (ok)
                return true;
        }
    }
    if (ins.op == Op::RayQueryInit && b1_implies_rec(m, ins.args[0], b, active_phis, failed, depth + 1, budget))
        return true;
    if (ins.op == Op::RayQueryProceed && b1_implies_rec(m, ins.args[1], b, active_phis, failed, depth + 1, budget))
        return true;
    if (ins.op == Op::LAnd) {
        if (b1_implies_rec(m, ins.args[0], b, active_phis, failed, depth + 1, budget) ||
            b1_implies_rec(m, ins.args[1], b, active_phis, failed, depth + 1, budget))
            return true;
        // Flag-equals-K under guard: if `a == land(outer, (v == K))` and `v` can NEVER equal `K` on any lane
        // satisfying `outer && !b` (e.g. initialized to 0 on `outer`, only set to -1 under `b`), then `a => b`.
        if (depth == 0) {
            for (int s = 0; s < 2; ++s) {
                const ValueId cmp = ins.args[s];
                const ValueId outer = ins.args[1 - s];
                if (!cmp || cmp >= m.insts.size() || m.insts[cmp].op != Op::ICmp ||
                    (m.insts[cmp].sub & 7u) != uint32_t(CmpPred::EQ))
                    continue;
                uint32_t k_val = 0;
                ValueId v_root = 0;
                if (get_const_u32(m, m.insts[cmp].args[0], k_val))
                    v_root = strip_cast(m, m.insts[cmp].args[1]);
                else if (get_const_u32(m, m.insts[cmp].args[1], k_val))
                    v_root = strip_cast(m, m.insts[cmp].args[0]);
                if (!v_root)
                    continue;
                std::unordered_set<ValueId> vis;
                auto never_k_when_not_b = [&](auto&& self, ValueId x, int d) -> bool {
                    x = strip_cast(m, x);
                    if (!x || x >= m.insts.size() || d > 12)
                        return false;
                    uint32_t cv = 0;
                    if (get_const_u32(m, x, cv))
                        return cv != k_val;
                    if (!vis.insert(x).second)
                        return true;
                    const IrInst& xi = m.insts[x];
                    if (xi.op == Op::LaneSelect) {
                        std::unordered_set<ValueId> sub1, sub2;
                        if (b1_implies_rec(m, xi.args[0], b, sub1, failed, depth + 1, budget))
                            return self(self, xi.args[2], d + 1);
                        if (b1_implies_rec(m, outer, xi.args[0], sub2, failed, depth + 1, budget))
                            return self(self, xi.args[1], d + 1);
                        return self(self, xi.args[1], d + 1) && self(self, xi.args[2], d + 1);
                    }
                    if (xi.op == Op::Phi && !xi.extra.empty()) {
                        for (size_t k = 0; k + 1 < xi.extra.size(); k += 2)
                            if (!self(self, xi.extra[k], d + 1))
                                return false;
                        return true;
                    }
                    return false;
                };
                if (never_k_when_not_b(never_k_when_not_b, v_root, 0))
                    return true;
            }
        }
    }
    if (ins.op == Op::Phi && active_phis.insert(a).second) {
        // Monotone-shrinking loop exec Phi: every incoming arm must either imply `b` or imply `a` (back-edge).
        bool all_ok = !ins.extra.empty();
        bool any_base = false;
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            const ValueId arm = ins.extra[k];
            if (b1_implies_rec(m, arm, b, active_phis, failed, depth + 1, budget)) {
                any_base = true;
                continue;
            }
            std::unordered_set<ValueId> sub;
            if (b1_implies_rec(m, arm, a, sub, failed, depth + 1, budget))
                continue;
            all_ok = false;
            break;
        }
        active_phis.erase(a);
        if (all_ok && any_base)
            return true;
    }
    if (depth <= 4 && ins.op == Op::LOr && b1_implies_rec(m, ins.args[0], b, active_phis, failed, depth + 1, budget) &&
        b1_implies_rec(m, ins.args[1], b, active_phis, failed, depth + 1, budget))
        return true;
    const IrInst& bi = m.insts[b];
    if (bi.op == Op::Copy && b1_implies_rec(m, a, bi.args[0], active_phis, failed, depth + 1, budget))
        return true;
    if (bi.op == Op::MaskLaneBit && depth < 6 && g_pred_budget > 16) {
        static thread_local int b1_mask_guard = 0;
        if (b1_mask_guard < 2) {
            ++b1_mask_guard;
            const int saved = g_pred_budget;
            const int cap = std::min(saved, 48);
            g_pred_budget = cap;
            int mbudget = cap;
            const bool ok = b1_implies_mask_rec(m, a, bi.args[0], 0, mbudget);
            g_pred_budget = saved - (cap - g_pred_budget);
            --b1_mask_guard;
            if (ok)
                return true;
        }
    }
    if (bi.op == Op::LAnd && b1_implies_rec(m, a, bi.args[0], active_phis, failed, depth + 1, budget) &&
        b1_implies_rec(m, a, bi.args[1], active_phis, failed, depth + 1, budget))
        return true;
    if (depth <= 4 && bi.op == Op::LOr &&
        (b1_implies_rec(m, a, bi.args[0], active_phis, failed, depth + 1, budget) ||
         b1_implies_rec(m, a, bi.args[1], active_phis, failed, depth + 1, budget)))
        return true;
    // Contrapositive: (!X => !Y) iff (Y => X), handling both LNot(X) and LXor(X, true).
    if (depth <= 3) {
        auto unwrap_neg = [&](ValueId v) -> ValueId {
            if (!v || v >= m.insts.size())
                return 0;
            const IrInst& vi = m.insts[v];
            if (vi.op == Op::LNot)
                return vi.args[0];
            if (vi.op == Op::LXor) {
                bool ct = false;
                if (m.is_const_bool(vi.args[1], ct) && ct)
                    return vi.args[0];
                if (m.is_const_bool(vi.args[0], ct) && ct)
                    return vi.args[1];
            }
            return 0;
        };
        if (const ValueId na = unwrap_neg(a), nb = unwrap_neg(b); na && nb) {
            if (b1_implies_rec(m, nb, na, active_phis, failed, depth + 1, budget))
                return true;
        }
    }
    if (ins.op == Op::ICmp && bi.op == Op::ICmp && (ins.sub & 7u) == uint32_t(CmpPred::EQ) &&
        (bi.sub & 7u) == uint32_t(CmpPred::NE)) {
        // (x == c1) => (x != c2) whenever c1 != c2.
        for (int sa = 0; sa < 2; ++sa) {
            uint32_t c1 = 0;
            if (!get_const_u32(m, ins.args[sa], c1))
                continue;
            const ValueId xa = strip_cast(m, ins.args[1 - sa]);
            for (int sb = 0; sb < 2; ++sb) {
                uint32_t c2 = 0;
                if (!get_const_u32(m, bi.args[sb], c2))
                    continue;
                if (c1 != c2 && strip_cast(m, bi.args[1 - sb]) == xa)
                    return true;
            }
        }
    }
    if (ins.op == Op::Phi && bi.op == Op::Phi && ins.block == bi.block && !ins.extra.empty() &&
        active_phis.insert(a).second) {
        bool all_ok = true;
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            const ValueId ba = phi_incoming(bi, BlockId(ins.extra[k + 1]));
            if (!ba || !b1_implies_rec(m, ins.extra[k], ba, active_phis, failed, depth + 1, budget)) {
                all_ok = false;
                break;
            }
        }
        active_phis.erase(a);
        if (all_ok)
            return true;
    }
    if (active_phis.empty())
        failed.insert(mkey);
    return false;
}

bool b1_implies(const IrModule& m, ValueId a, ValueId b, int depth) {
    if (!a || !b || depth > 16)
        return false;
    if (a == b)
        return true;
    bool cached = false;
    if (depth == 0 && g_pred_cache && g_pred_cache->lookup(1ull, a, b, cached))
        return cached;
    PredBudgetScope pbs(2560);
    if (g_pred_budget <= 0)
        return false;
    std::unordered_set<ValueId> active_phis;
    std::unordered_set<uint64_t> failed;
    int budget = std::min(512, g_pred_budget);
    const bool res = b1_implies_rec(m, a, b, active_phis, failed, depth, budget);
    if (depth == 0 && g_pred_cache && (res || (budget > 0 && g_pred_budget > 0)))
        g_pred_cache->store(1ull, a, b, res);
    return res;
}

// Check if two B1 predicates `x` and `y` are logical complements (`y == !x` via LNot, LXor(_, true), or
// complementary ICmp EQ/NE on the same operands).
bool b1_are_complements(const IrModule& m, ValueId x, ValueId y) {
    x = strip_cast(m, x);
    y = strip_cast(m, y);
    if (!x || !y || x >= m.insts.size() || y >= m.insts.size())
        return false;
    auto unwrap_not = [&](ValueId v) -> ValueId {
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::LNot)
            return strip_cast(m, vi.args[0]);
        if (vi.op == Op::LXor) {
            bool ct = false;
            if (m.is_const_bool(vi.args[1], ct) && ct)
                return strip_cast(m, vi.args[0]);
            if (m.is_const_bool(vi.args[0], ct) && ct)
                return strip_cast(m, vi.args[1]);
        }
        return 0;
    };
    if (unwrap_not(x) == y || unwrap_not(y) == x)
        return true;
    const IrInst& xi = m.insts[x];
    const IrInst& yi = m.insts[y];
    if (xi.op == Op::ICmp && yi.op == Op::ICmp) {
        const uint32_t px = xi.sub & 7u, py = yi.sub & 7u;
        const bool same_sign = ((xi.sub & 16u) == (yi.sub & 16u));
        const ValueId x0 = strip_cast(m, xi.args[0]), x1 = strip_cast(m, xi.args[1]);
        const ValueId y0 = strip_cast(m, yi.args[0]), y1 = strip_cast(m, yi.args[1]);
        const bool same_ord = (x0 == y0 && x1 == y1);
        const bool swap_ord = (x0 == y1 && x1 == y0);
        if ((same_ord || swap_ord) && ((px == uint32_t(CmpPred::EQ) && py == uint32_t(CmpPred::NE)) ||
                                       (px == uint32_t(CmpPred::NE) && py == uint32_t(CmpPred::EQ))))
            return true;
        if (same_sign && same_ord) {
            if ((px == uint32_t(CmpPred::LT) && py == uint32_t(CmpPred::GE)) ||
                (px == uint32_t(CmpPred::GE) && py == uint32_t(CmpPred::LT)) ||
                (px == uint32_t(CmpPred::LE) && py == uint32_t(CmpPred::GT)) ||
                (px == uint32_t(CmpPred::GT) && py == uint32_t(CmpPred::LE)))
                return true;
        }
        if (same_sign && swap_ord) {
            if ((px == uint32_t(CmpPred::LT) && py == uint32_t(CmpPred::LE)) ||
                (px == uint32_t(CmpPred::LE) && py == uint32_t(CmpPred::LT)) ||
                (px == uint32_t(CmpPred::GT) && py == uint32_t(CmpPred::GE)) ||
                (px == uint32_t(CmpPred::GE) && py == uint32_t(CmpPred::GT)))
                return true;
        }
    }
    return false;
}

// Check if `a` and `b` are complementary parts of `outer`:
//   - `b == land(outer, !a)` (or swapped), OR
//   - `a == land(outer, c)` and `b == land(outer, !c)`.
ValueId complement_union_guard(const IrModule& m, ValueId a, ValueId b) {
    if (!a || !b || a >= m.insts.size() || b >= m.insts.size())
        return 0;
    auto check_one = [&](ValueId p, ValueId q) -> ValueId {
        if (m.insts[q].op != Op::LAnd)
            return 0;
        for (int k = 0; k < 2; ++k) {
            const ValueId neg = m.insts[q].args[k];
            const ValueId outer = m.insts[q].args[1 - k];
            if (b1_are_complements(m, neg, p))
                return outer;
        }
        return 0;
    };
    if (ValueId o = check_one(a, b))
        return o;
    if (ValueId o = check_one(b, a))
        return o;
    if (m.insts[a].op == Op::LAnd && m.insts[b].op == Op::LAnd) {
        for (int ka = 0; ka < 2; ++ka) {
            for (int kb = 0; kb < 2; ++kb) {
                if (m.insts[a].args[ka] == m.insts[b].args[kb] &&
                    b1_are_complements(m, m.insts[a].args[1 - ka], m.insts[b].args[1 - kb]))
                    return m.insts[a].args[ka];
            }
        }
    }
    return 0;
}

// Helper: collect all leaves of an LOr tree.
void collect_lor_leaves(const IrModule& m, ValueId v, std::vector<ValueId>& out, int depth) {
    if (!v || v >= m.insts.size() || depth > 8)
        return;
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::LOr) {
        collect_lor_leaves(m, ins.args[0], out, depth + 1);
        collect_lor_leaves(m, ins.args[1], out, depth + 1);
        return;
    }
    out.push_back(v);
}

// Unwrap `land(exec, cmp)` -> `cmp`.
ValueId unwrap_exec_land(const IrModule& m, ValueId v) {
    if (!v || v >= m.insts.size())
        return v;
    if (m.insts[v].op == Op::LAnd) {
        const ValueId a = m.insts[v].args[0], b = m.insts[v].args[1];
        if (b && b < m.insts.size() && (m.insts[b].op == Op::FCmp || m.insts[b].op == Op::ICmp))
            return b;
        if (a && a < m.insts.size() && (m.insts[a].op == Op::FCmp || m.insts[a].op == Op::ICmp))
            return a;
    }
    return v;
}

// Unwrap accept_cond = land(tri_exec, lxor(reject_cond, 1)) or land(tri_exec, lnot(reject_cond)) -> reject_cond.
ValueId unwrap_accept_to_reject(const IrModule& m, ValueId accept_cond) {
    if (!accept_cond || accept_cond >= m.insts.size())
        return 0;
    const IrInst& ins = m.insts[accept_cond];
    if (ins.op == Op::LAnd) {
        for (int s = 0; s < 2; ++s) {
            const ValueId a = ins.args[s];
            if (!a || a >= m.insts.size())
                continue;
            const IrInst& ai = m.insts[a];
            if (ai.op == Op::LNot)
                return ai.args[0];
            if (ai.op == Op::LXor) {
                bool b = false;
                if (m.is_const_bool(ai.args[1], b) && b)
                    return ai.args[0];
                if (m.is_const_bool(ai.args[0], b) && b)
                    return ai.args[1];
            }
        }
    }
    if (ins.op == Op::LNot)
        return ins.args[0];
    if (ins.op == Op::LXor) {
        bool b = false;
        if (m.is_const_bool(ins.args[1], b) && b)
            return ins.args[0];
        if (m.is_const_bool(ins.args[0], b) && b)
            return ins.args[1];
    }
    return 0;
}

// Trace a candidate hit-node value inside `loop_body` to bb34's `Select(icmp.2(6, node_type), a1, a2)`.

// Check if `a` and `b` are provably disjoint B1 predicates (i.e. `a` implies `lnot(x)` where `b` implies `x`).
// Also steps through monotone-shrinking loop-exec Phis (every arm either implies the Phi or is disjoint from `b`).
bool b1_disjoint_rec(const IrModule& m, ValueId a, ValueId b, std::unordered_set<ValueId>& active_phis,
                     std::unordered_set<ValueId>& failed, int depth) {
    if (!a || !b || a == b || depth > 4 || failed.count(a))
        return false;
    std::vector<ValueId> work{a};
    std::unordered_set<ValueId> vis;
    for (int steps = 0; !work.empty() && steps < 24; ++steps) {
        const ValueId cur = work.back();
        work.pop_back();
        if (!cur || cur >= m.insts.size() || !vis.insert(cur).second || failed.count(cur))
            continue;
        const IrInst& ci = m.insts[cur];
        if (ci.op == Op::Copy || ci.op == Op::RayQueryInit) {
            work.push_back(ci.args[0]);
        } else if (ci.op == Op::RayQueryProceed) {
            work.push_back(ci.args[1]);
        } else if (ci.op == Op::LAnd) {
            work.push_back(ci.args[0]);
            work.push_back(ci.args[1]);
        } else if (ci.op == Op::LNot && b1_implies(m, b, ci.args[0], 1)) {
            return true;
        } else if (ci.op == Op::LXor) {
            bool ct = false;
            if (m.is_const_bool(ci.args[1], ct) && ct && b1_implies(m, b, ci.args[0], 1))
                return true;
            if (m.is_const_bool(ci.args[0], ct) && ct && b1_implies(m, b, ci.args[1], 1))
                return true;
        } else if (ci.op == Op::Phi && !ci.extra.empty() && ci.extra.size() <= 8 && active_phis.insert(cur).second) {
            bool all_ok = true;
            bool any_base = false;
            for (size_t k = 0; k + 1 < ci.extra.size(); k += 2) {
                const ValueId arm = ci.extra[k];
                if (b1_disjoint_rec(m, arm, b, active_phis, failed, depth + 1)) {
                    any_base = true;
                    continue;
                }
                if (b1_implies(m, arm, cur, 1))
                    continue;
                all_ok = false;
                break;
            }
            active_phis.erase(cur);
            if (all_ok && any_base)
                return true;
            failed.insert(cur);
        }
    }
    if (active_phis.empty())
        failed.insert(a);
    return false;
}

bool b1_disjoint(const IrModule& m, ValueId a, ValueId b) {
    bool cached = false;
    if (g_pred_cache && g_pred_cache->lookup(2ull, a, b, cached))
        return cached;
    PredBudgetScope pbs(2560);
    if (g_pred_budget <= 0)
        return false;
    std::unordered_set<ValueId> active_phis;
    std::unordered_set<ValueId> failed;
    const bool res = b1_disjoint_rec(m, a, b, active_phis, failed, 0);
    if (g_pred_cache && (res || g_pred_budget > 0))
        g_pred_cache->store(2ull, a, b, res);
    return res;
}

// If `v` (read under `exec`) is a LaneSelect with predicate disjoint from `exec` (so `v == args[2]` on all `exec`
// lanes), or a Phi merging `v_base` with a chain of LaneSelect/Phi writes whose predicates are ALL provably disjoint

// MaskOr, MaskNot / MaskXor(all-ones) against LAnd, LOr, LNot / LXor(true)).
static bool mask_eq_b1_rec(const IrModule& m, ValueId mask_val, ValueId b1_val, int depth, int& budget,
                           std::unordered_set<uint64_t>& active_pairs) {
    if (!mask_val || !b1_val || mask_val >= m.insts.size() || b1_val >= m.insts.size() || depth > 10 || budget <= 0 ||
        g_pred_budget <= 0)
        return false;
    --budget;
    --g_pred_budget;
    const IrInst& mi = m.insts[mask_val];
    const IrInst& bi = m.insts[b1_val];
    if (mi.op == Op::Copy)
        return mask_eq_b1_rec(m, mi.args[0], b1_val, depth + 1, budget, active_pairs);
    if (bi.op == Op::Copy)
        return mask_eq_b1_rec(m, mask_val, bi.args[0], depth + 1, budget, active_pairs);
    if (mi.op == Op::MaskFromLane)
        return mi.args[0] == b1_val || (b1_implies(m, mi.args[0], b1_val) && b1_implies(m, b1_val, mi.args[0]));
    // Full-wave uniform MaskSelect(c, ~0, 0) / MaskSelect(c, 0, ~0) has lane bit == c / !c on every lane
    // (produced by s_cselect_b32(-1, 0, scc) and pass_masks uniform MaskFromLane folding).
    if (mi.op == Op::MaskSelect) {
        bool ct = false, cf = false;
        if (m.is_const_mask(strip_cast(m, mi.args[1]), ct) && m.is_const_mask(strip_cast(m, mi.args[2]), cf) &&
            ct != cf) {
            if (ct &&
                (mi.args[0] == b1_val || (b1_implies(m, mi.args[0], b1_val) && b1_implies(m, b1_val, mi.args[0]))))
                return true;
            if (cf && b1_are_complements(m, mi.args[0], b1_val))
                return true;
        }
    }
    if (bi.op == Op::MaskLaneBit) {
        if (mask_val == bi.args[0])
            return true;
        int sb1 = 32, sb2 = 32;
        return mask_subset_rec(m, mask_val, bi.args[0], 0, sb1) && mask_subset_rec(m, bi.args[0], mask_val, 0, sb2);
    }
    if (mi.op == Op::MaskAnd && bi.op == Op::LAnd) {
        if ((mask_eq_b1_rec(m, mi.args[0], bi.args[0], depth + 1, budget, active_pairs) &&
             mask_eq_b1_rec(m, mi.args[1], bi.args[1], depth + 1, budget, active_pairs)) ||
            (mask_eq_b1_rec(m, mi.args[0], bi.args[1], depth + 1, budget, active_pairs) &&
             mask_eq_b1_rec(m, mi.args[1], bi.args[0], depth + 1, budget, active_pairs)))
            return true;
        // Absorption: `M & (A & B) == A & B` whenever `M == A` or `M == B` (common with RDNA2 `s_and_b32(exec, cond)`
        // where `cond` already carries `exec` as a conjunct).
        for (int ms = 0; ms < 2; ++ms) {
            if (mask_eq_b1_rec(m, mi.args[ms], b1_val, depth + 1, budget, active_pairs) &&
                (mask_eq_b1_rec(m, mi.args[1 - ms], bi.args[0], depth + 1, budget, active_pairs) ||
                 mask_eq_b1_rec(m, mi.args[1 - ms], bi.args[1], depth + 1, budget, active_pairs)))
                return true;
        }
        return false;
    }
    if (mi.op == Op::MaskOr && bi.op == Op::LOr)
        return (mask_eq_b1_rec(m, mi.args[0], bi.args[0], depth + 1, budget, active_pairs) &&
                mask_eq_b1_rec(m, mi.args[1], bi.args[1], depth + 1, budget, active_pairs)) ||
               (mask_eq_b1_rec(m, mi.args[0], bi.args[1], depth + 1, budget, active_pairs) &&
                mask_eq_b1_rec(m, mi.args[1], bi.args[0], depth + 1, budget, active_pairs));
    auto unwrap_mask_not = [&](ValueId v) -> ValueId {
        if (!v || v >= m.insts.size())
            return 0;
        if (m.insts[v].op == Op::MaskNot)
            return m.insts[v].args[0];
        if (m.insts[v].op == Op::MaskXor) {
            auto is_all_ones = [&](ValueId c) -> bool {
                if (!c || c >= m.insts.size())
                    return false;
                if (m.insts[c].op == Op::MaskConst)
                    return m.insts[c].imm == ~0ull || m.insts[c].imm == 0xffffffffull;
                if (m.insts[c].op == Op::Const64)
                    return m.insts[c].imm == ~0ull;
                if (m.insts[c].op == Op::Const32)
                    return uint32_t(m.insts[c].imm) == ~0u;
                return false;
            };
            if (is_all_ones(m.insts[v].args[1]))
                return m.insts[v].args[0];
            if (is_all_ones(m.insts[v].args[0]))
                return m.insts[v].args[1];
        }
        return 0;
    };
    auto unwrap_b1_not = [&](ValueId v) -> ValueId {
        if (!v || v >= m.insts.size())
            return 0;
        if (m.insts[v].op == Op::LNot)
            return m.insts[v].args[0];
        if (m.insts[v].op == Op::LXor) {
            bool b = false;
            if (m.is_const_bool(m.insts[v].args[1], b) && b)
                return m.insts[v].args[0];
            if (m.is_const_bool(m.insts[v].args[0], b) && b)
                return m.insts[v].args[1];
        }
        return 0;
    };
    if (const ValueId mn = unwrap_mask_not(mask_val)) {
        if (const ValueId bn = unwrap_b1_not(b1_val))
            return mask_eq_b1_rec(m, mn, bn, depth + 1, budget, active_pairs);
    }
    if (mi.op == Op::MaskAndN2 && bi.op == Op::LAnd) {
        const ValueId bn0 = unwrap_b1_not(bi.args[0]);
        const ValueId bn1 = unwrap_b1_not(bi.args[1]);
        auto matches_sub = [&](ValueId a_b1, ValueId bn) -> bool {
            if (!bn || !mask_eq_b1_rec(m, mi.args[0], a_b1, depth + 1, budget, active_pairs))
                return false;
            if (mask_eq_b1_rec(m, mi.args[1], bn, depth + 1, budget, active_pairs))
                return true;
            // RDNA2 s_andn2_b32(save, MaskAnd(save, cond)) == save & ~cond.
            const ValueId m1 = strip_cast(m, mi.args[1]);
            if (m1 && m1 < m.insts.size() && m.insts[m1].op == Op::MaskAnd) {
                const ValueId s0 = strip_cast(m, m.insts[m1].args[0]);
                const ValueId s1 = strip_cast(m, m.insts[m1].args[1]);
                const ValueId a0 = strip_cast(m, mi.args[0]);
                if ((s0 == a0 && mask_eq_b1_rec(m, s1, bn, depth + 1, budget, active_pairs)) ||
                    (s1 == a0 && mask_eq_b1_rec(m, s0, bn, depth + 1, budget, active_pairs)))
                    return true;
            }
            return false;
        };
        if (matches_sub(bi.args[0], bn1) || matches_sub(bi.args[1], bn0))
            return true;
    }
    if (mi.op == Op::MaskSelect && bi.op == Op::LAnd) {
        const ValueId f = strip_cast(m, mi.args[2]);
        if (f && f < m.insts.size() && m.insts[f].op == Op::MaskConst && m.insts[f].imm == 0ull) {
            if ((mi.args[0] == bi.args[0] &&
                 mask_eq_b1_rec(m, mi.args[1], bi.args[1], depth + 1, budget, active_pairs)) ||
                (mi.args[0] == bi.args[1] &&
                 mask_eq_b1_rec(m, mi.args[1], bi.args[0], depth + 1, budget, active_pairs)))
                return true;
        }
    }
    if (mi.op == Op::Phi && bi.op == Op::Phi && mi.extra.size() == bi.extra.size() && !mi.extra.empty()) {
        const uint64_t pkey = (uint64_t(mask_val) << 32) | uint64_t(b1_val);
        if (!active_pairs.insert(pkey).second)
            return true;
        bool all_eq = true;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            const ValueId ba = phi_incoming(bi, BlockId(mi.extra[k + 1]));
            if (!ba || !mask_eq_b1_rec(m, mi.extra[k], ba, depth + 1, budget, active_pairs)) {
                all_eq = false;
                break;
            }
        }
        active_pairs.erase(pkey);
        if (all_eq)
            return true;
    }
    return false;
}

bool mask_eq_b1(const IrModule& m, ValueId mask_val, ValueId b1_val, int depth) {
    bool cached = false;
    if (depth == 0 && g_pred_cache && g_pred_cache->lookup(3ull, mask_val, b1_val, cached))
        return cached;
    PredBudgetScope pbs(2560);
    if (g_pred_budget <= 0)
        return false;
    int budget = std::min(128, g_pred_budget);
    std::unordered_set<uint64_t> active_pairs;
    const bool res = mask_eq_b1_rec(m, mask_val, b1_val, depth, budget, active_pairs);
    if (depth == 0 && g_pred_cache && (res || (budget > 0 && g_pred_budget > 0)))
        g_pred_cache->store(3ull, mask_val, b1_val, res);
    return res;
}

// Check if every set bit in Ty::Mask `mask_val` is guaranteed to satisfy `want_b1`
// (traces through Copy / MaskFromLane / MaskAnd / MaskAndN2 / MaskNot / MaskXor(-1) / waterfall Phi).
bool mask_implies_b1_rec(const IrModule& m, ValueId mask_val, ValueId want_b1, std::unordered_set<ValueId>& vis,
                         int depth, int& budget, std::unordered_map<uint64_t, bool>* memo = nullptr) {
    if (!mask_val || !want_b1 || mask_val >= m.insts.size() || want_b1 >= m.insts.size() || depth > 24 || budget <= 0 ||
        g_pred_budget <= 0)
        return false;
    const uint64_t mkey = (uint64_t(mask_val) << 32) | uint64_t(want_b1);
    if (memo && vis.empty()) {
        if (auto it = memo->find(mkey); it != memo->end())
            return it->second;
    }
    --budget;
    --g_pred_budget;
    const IrInst& ins = m.insts[mask_val];
    if (ins.op == Op::Copy)
        return mask_implies_b1_rec(m, ins.args[0], want_b1, vis, depth + 1, budget, memo);
    if (ins.op == Op::MaskFromLane) {
        const bool ok = b1_implies(m, ins.args[0], want_b1);
        if (memo && vis.empty())
            (*memo)[mkey] = ok;
        return ok;
    }
    if (m.insts[want_b1].op != Op::LAnd) {
        int eq_b = std::min(budget, 48);
        const int eq_before = eq_b;
        std::unordered_set<uint64_t> ap;
        const bool eq = mask_eq_b1_rec(m, mask_val, want_b1, 0, eq_b, ap);
        budget -= (eq_before - eq_b);
        if (eq) {
            if (memo && vis.empty())
                (*memo)[mkey] = true;
            return true;
        }
    }
    if (m.insts[want_b1].op == Op::MaskLaneBit) {
        int sb = std::min(budget, 48);
        const bool sub = mask_subset_rec(m, mask_val, m.insts[want_b1].args[0], 0, sb);
        budget -= (std::min(budget, 48) - sb);
        if (sub) {
            if (memo && vis.empty())
                (*memo)[mkey] = true;
            return true;
        }
    }
    if (m.insts[want_b1].op == Op::LAnd) {
        std::unordered_set<ValueId> v0, v1;
        const bool ok = mask_implies_b1_rec(m, mask_val, m.insts[want_b1].args[0], v0, depth + 1, budget, memo) &&
                        mask_implies_b1_rec(m, mask_val, m.insts[want_b1].args[1], v1, depth + 1, budget, memo);
        if (memo && vis.empty())
            (*memo)[mkey] = ok;
        return ok;
    }
    if (m.insts[want_b1].op == Op::LOr && depth < 12) {
        std::unordered_set<ValueId> v0, v1;
        if (mask_implies_b1_rec(m, mask_val, m.insts[want_b1].args[0], v0, depth + 1, budget, memo) ||
            mask_implies_b1_rec(m, mask_val, m.insts[want_b1].args[1], v1, depth + 1, budget, memo)) {
            if (memo && vis.empty())
                (*memo)[mkey] = true;
            return true;
        }
    }
    if (!vis.insert(mask_val).second)
        return true; // back-edge cycle in shrinking waterfall Phi
    if (ins.op == Op::MaskAnd) {
        auto arm_prio = [&](ValueId a) -> int {
            if (!a || a >= m.insts.size())
                return 9;
            switch (m.insts[a].op) {
            case Op::MaskFromLane:
            case Op::MaskNot:
            case Op::MaskAndN2:
                return 0;
            case Op::MaskAnd:
                return 1;
            case Op::Phi:
                return 3;
            default:
                return 2;
            }
        };
        auto try_arm = [&](ValueId arm) -> bool {
            std::unordered_set<ValueId> av = vis;
            int ab = std::min(budget, 128);
            const int before = ab;
            const bool ok = mask_implies_b1_rec(m, arm, want_b1, av, depth + 1, ab, memo);
            budget -= (before - ab);
            return ok;
        };
        const int first = (arm_prio(ins.args[1]) < arm_prio(ins.args[0])) ? 1 : 0;
        if (try_arm(ins.args[first]))
            return true;
        if (budget <= 0)
            budget = 48;
        return try_arm(ins.args[1 - first]);
    }
    if (ins.op == Op::MaskOr) {
        std::unordered_set<ValueId> v0 = vis, v1 = vis;
        return mask_implies_b1_rec(m, ins.args[0], want_b1, v0, depth + 1, budget, memo) &&
               mask_implies_b1_rec(m, ins.args[1], want_b1, v1, depth + 1, budget, memo);
    }
    if (ins.op == Op::MaskNot && m.insts[want_b1].op == Op::LNot) {
        int eq_b = std::min(budget, 64);
        std::unordered_set<uint64_t> ap;
        return mask_eq_b1_rec(m, ins.args[0], m.insts[want_b1].args[0], 0, eq_b, ap);
    }
    if (ins.op == Op::MaskAndN2) {
        if (mask_implies_b1_rec(m, ins.args[0], want_b1, vis, depth + 1, budget, memo))
            return true;
        if (m.insts[want_b1].op == Op::LNot) {
            int eq_b = std::min(budget, 64);
            std::unordered_set<uint64_t> ap;
            if (mask_eq_b1_rec(m, ins.args[1], m.insts[want_b1].args[0], 0, eq_b, ap))
                return true;
        }
        return false;
    }
    if (ins.op == Op::MaskSelect) {
        const auto is_zero_mask = [&](ValueId mv) -> bool {
            mv = strip_cast(m, mv);
            return mv && mv < m.insts.size() && m.insts[mv].op == Op::MaskConst && m.insts[mv].imm == 0ull;
        };
        if (is_zero_mask(ins.args[2])) {
            if (b1_implies(m, ins.args[0], want_b1) ||
                mask_implies_b1_rec(m, ins.args[1], want_b1, vis, depth + 1, budget, memo))
                return true;
        } else if (is_zero_mask(ins.args[1])) {
            if (mask_implies_b1_rec(m, ins.args[2], want_b1, vis, depth + 1, budget, memo))
                return true;
        } else if (mask_implies_b1_rec(m, ins.args[1], want_b1, vis, depth + 1, budget, memo) &&
                   mask_implies_b1_rec(m, ins.args[2], want_b1, vis, depth + 1, budget, memo)) {
            return true;
        }
        return false;
    }
    if (ins.op == Op::Phi && !ins.extra.empty()) {
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            if (!mask_implies_b1_rec(m, ins.extra[k], want_b1, vis, depth + 1, budget, memo))
                return false;
        }
        return true;
    }
    return false;
}

bool mask_implies_b1(const IrModule& m, ValueId mask_val, ValueId want_b1) {
    PredBudgetScope pbs(4096);
    if (g_pred_budget <= 0)
        return false;
    std::unordered_set<ValueId> vis;
    std::unordered_map<uint64_t, bool> memo;
    int budget = std::min(512, g_pred_budget);
    return mask_implies_b1_rec(m, mask_val, want_b1, vis, 0, budget, &memo);
}

// Check if B1 `cond` implies `target == 0` (through LAnd / Copy conjuncts).
bool b1_implies_eq_zero(const IrModule& m, ValueId cond, ValueId target) {
    if (!cond || !target)
        return false;
    target = strip_cast(m, target);
    std::vector<ValueId> work{cond};
    std::unordered_set<ValueId> vis;
    for (int steps = 0; !work.empty() && steps < 24; ++steps) {
        const ValueId cur = work.back();
        work.pop_back();
        if (!cur || cur >= m.insts.size() || !vis.insert(cur).second)
            continue;
        const IrInst& ci = m.insts[cur];
        if (ci.op == Op::Copy || ci.op == Op::RayQueryInit) {
            work.push_back(ci.args[0]);
        } else if (ci.op == Op::RayQueryProceed) {
            work.push_back(ci.args[1]);
        } else if (ci.op == Op::LAnd) {
            work.push_back(ci.args[0]);
            work.push_back(ci.args[1]);
        } else if (ci.op == Op::ICmp && (ci.sub & 7u) == uint32_t(CmpPred::EQ)) {
            uint32_t c0 = 1;
            if ((get_const_u32(m, ci.args[0], c0) && c0 == 0u && strip_cast(m, ci.args[1]) == target) ||
                (get_const_u32(m, ci.args[1], c0) && c0 == 0u && strip_cast(m, ci.args[0]) == target))
                return true;
        }
    }
    return false;
}

} // namespace xlat::ir::rq_detail
