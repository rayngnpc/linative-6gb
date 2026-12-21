// Predicate implication, lifted-edge masking, and SESE EXEC-branch candidate analysis (pass_exec_branch).
#include "pass_exec_branch_internal.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::exec_branch_detail {

using namespace exec_rbw_detail;

namespace {

ValueId lifted_edge_cond_local(const IrModule& m, BlockId from, BlockId to) {
    if (from >= m.blocks.size() || !m.blocks[from].term)
        return 0;
    const IrInst& tm = m.insts[m.blocks[from].term];
    if (tm.op != Op::CondBranch || !(tm.flags & IF_ExecBranchLifted) || !tm.args[0])
        return 0;
    const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
    if (tk == fl)
        return 0;
    const ValueId c = strip_copy(m, tm.args[0]);
    if (to == tk)
        return c;
    if (to == fl && c && m.insts[c].op == Op::LNot)
        return m.insts[c].args[0];
    return 0;
}

// Whether lane bit `b` implies lane bit of `mask_id`, by structure: b is the mask's own lane bit or the bit it was
// balloted from, some conjunct of b implies the mask, or b implies both sides of a mask conjunction. Searched to a
// depth of 16.
//
// The search asks the same (b, mask) pair along many paths: a conjunction of n terms against a conjunction of k masks
// has n * k pairs and exponentially many paths to them. Each pair's answer is kept for the query. An answer depends
// on the depth it was asked at only through the cut-off, and only one way (what is proved with less depth left is
// proved with more), so a pair keeps the deepest depth it was proved at and the shallowest it failed at, and is
// searched again only between the two: the answers are those of the search without the memory, exactly.
struct ImpMaskMemo {
    struct Seen {
        int8_t proved_at = -1;  // true at this depth and every shallower one
        int8_t failed_at = 127; // false at this depth and every deeper one
    };
    std::unordered_map<uint64_t, Seen> pairs;
    std::unordered_map<uint64_t, int> active_depth; // key -> phi_depth on entry (co-induction across loop back-edges)
};

static uint64_t imp_pair_key(bool m2b, ValueId a, ValueId b) {
    // ValueIds are < 2^31 in practice; encode direction in bit 63.
    return (m2b ? (uint64_t(1) << 63) : 0ULL) | ((uint64_t(a) & 0x7fffffffULL) << 32) | uint64_t(b);
}

ValueId peel_b1_not_ext(const IrModule& m, ValueId v) {
    v = strip_copy(m, v);
    if (!v)
        return 0;
    const IrInst& vi = m.insts[v];
    if (vi.op == Op::LNot && vi.args[0])
        return strip_copy(m, vi.args[0]);
    if (vi.op == Op::LXor && vi.args[0] && vi.args[1]) {
        bool c = false;
        if (m.is_const_bool(strip_copy(m, vi.args[1]), c) && c)
            return strip_copy(m, vi.args[0]);
        if (m.is_const_bool(strip_copy(m, vi.args[0]), c) && c)
            return strip_copy(m, vi.args[1]);
    }
    return 0;
}

ValueId peel_mask_not_ext(const IrModule& m, ValueId v) {
    v = strip_copy(m, v);
    if (!v)
        return 0;
    const IrInst& vi = m.insts[v];
    if (vi.op == Op::MaskNot && vi.args[0])
        return strip_copy(m, vi.args[0]);
    if (vi.op == Op::MaskXor && vi.args[0] && vi.args[1]) {
        bool all = false;
        if (m.is_const_mask(strip_copy(m, vi.args[1]), all) && all)
            return strip_copy(m, vi.args[0]);
        if (m.is_const_mask(strip_copy(m, vi.args[0]), all) && all)
            return strip_copy(m, vi.args[1]);
    }
    return 0;
}

bool mask_imp_b1_search(const IrModule& m, const Cfg& g, ValueId mask_id, ValueId b, int d, int phi_depth,
                        ImpMaskMemo& memo, bool ext);

bool b1_imp_mask_search(const IrModule& m, const Cfg& g, ValueId b, ValueId mask_id, int d, int phi_depth,
                        ImpMaskMemo& memo, bool ext = false) {
    const int max_d = ext ? 28 : 16;
    if (!b || !mask_id || d > max_d)
        return false;
    b = strip_copy(m, b);
    mask_id = strip_copy(m, mask_id);
    bool cb = false;
    if (ext && m.is_const_bool(b, cb) && !cb)
        return true;
    const IrInst& bi = m.insts[b];
    if (bi.op == Op::MaskLaneBit && strip_copy(m, bi.args[0]) == mask_id)
        return true;
    const IrInst& mi = m.insts[mask_id];
    if (mi.op == Op::MaskFromLane && mi.args[0]) {
        const ValueId mb = strip_copy(m, mi.args[0]);
        if (b == mb || (ext && pred::b1_implies_deep(m, b, mb)))
            return true;
    }
    if (ext) {
        bool cm = false;
        if (m.is_const_mask(mask_id, cm) && cm)
            return true;
    }

    const uint64_t key = imp_pair_key(false, b, mask_id);
    if (const auto it = memo.active_depth.find(key); it != memo.active_depth.end())
        return phi_depth > it->second;
    if (phi_depth == 0) {
        if (const auto it = memo.pairs.find(key); it != memo.pairs.end()) {
            if (d <= it->second.proved_at)
                return true;
            if (d >= it->second.failed_at)
                return false;
        }
    }

    memo.active_depth[key] = phi_depth;
    bool proved = false;
    if (ext) {
        // RayQueryInit(eb, ...) returns false whenever !eb; RayQueryProceed(live, rq_init) returns false whenever
        // !rq_init (which in turn implies !eb).
        if (!proved && bi.op == Op::RayQueryInit && bi.args[0])
            proved = b1_imp_mask_search(m, g, bi.args[0], mask_id, d + 1, phi_depth, memo, ext);
        if (!proved && bi.op == Op::RayQueryProceed && bi.args[1])
            proved = b1_imp_mask_search(m, g, bi.args[1], mask_id, d + 1, phi_depth, memo, ext);
        if (!proved) {
            if (const ValueId nb = peel_b1_not_ext(m, b)) {
                if (const ValueId nm = peel_mask_not_ext(m, mask_id)) {
                    // !nb => !nm  <==>  nm => nb
                    proved = mask_imp_b1_search(m, g, nm, nb, d + 1, phi_depth, memo, ext);
                }
            }
        }
    }
    const bool b_and = bi.op == Op::LAnd && bi.args[0] && bi.args[1];
    const bool m_and = mi.op == Op::MaskAnd && mi.args[0] && mi.args[1];
    const bool b_or = ext && bi.op == Op::LOr && bi.args[0] && bi.args[1];
    const bool m_or = ext && mi.op == Op::MaskOr && mi.args[0] && mi.args[1];
    const bool m_andn2 = ext && mi.op == Op::MaskAndN2 && mi.args[0] && mi.args[1];
    const bool sel_match =
        ext && bi.op == Op::Select && mi.op == Op::MaskSelect && strip_copy(m, bi.args[0]) == strip_copy(m, mi.args[0]);
    const bool b_sel = ext && bi.op == Op::Select && bi.args[1] && bi.args[2];
    const bool par_phi = ext && bi.op == Op::Phi && mi.op == Op::Phi && bi.block == mi.block &&
                         bi.extra.size() == mi.extra.size() && !bi.extra.empty();

    if (!proved && b_and &&
        (b1_imp_mask_search(m, g, bi.args[0], mask_id, d + 1, phi_depth, memo, ext) ||
         b1_imp_mask_search(m, g, bi.args[1], mask_id, d + 1, phi_depth, memo, ext))) {
        proved = true;
    }
    if (!proved && m_and && b1_imp_mask_search(m, g, b, mi.args[0], d + 1, phi_depth, memo, ext) &&
        b1_imp_mask_search(m, g, b, mi.args[1], d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && b_or && b1_imp_mask_search(m, g, bi.args[0], mask_id, d + 1, phi_depth, memo, ext) &&
        b1_imp_mask_search(m, g, bi.args[1], mask_id, d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && sel_match && b1_imp_mask_search(m, g, bi.args[1], mi.args[1], d + 1, phi_depth, memo, ext) &&
        b1_imp_mask_search(m, g, bi.args[2], mi.args[2], d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && m_or &&
        (b1_imp_mask_search(m, g, b, mi.args[0], d + 1, phi_depth, memo, ext) ||
         b1_imp_mask_search(m, g, b, mi.args[1], d + 1, phi_depth, memo, ext))) {
        proved = true;
    }
    if (!proved && b_sel && b1_imp_mask_search(m, g, bi.args[1], mask_id, d + 1, phi_depth, memo, ext) &&
        b1_imp_mask_search(m, g, bi.args[2], mask_id, d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && m_andn2 && b1_imp_mask_search(m, g, b, mi.args[0], d + 1, phi_depth, memo, ext)) {
        // b => (a & ~c) when b => a and some conjunct of b is !x where lane_bit(c) => x.
        const ValueId cmask = strip_copy(m, mi.args[1]);
        std::vector<ValueId> bstk{b};
        for (int st = 0; !bstk.empty() && st < 24; ++st) {
            const ValueId cur = strip_copy(m, bstk.back());
            bstk.pop_back();
            if (const ValueId nx = peel_b1_not_ext(m, cur)) {
                if (mask_imp_b1_search(m, g, cmask, nx, d + 1, phi_depth, memo, ext)) {
                    proved = true;
                    break;
                }
            }
            if (m.insts[cur].op == Op::LAnd) {
                bstk.push_back(m.insts[cur].args[0]);
                bstk.push_back(m.insts[cur].args[1]);
            }
        }
    }
    if (!proved && par_phi && phi_depth < 6) {
        bool all_arms = true;
        for (size_t k = 0; k + 1 < bi.extra.size(); k += 2) {
            const BlockId pr = bi.extra[k + 1];
            ValueId m_arm = 0;
            for (size_t j = 0; j + 1 < mi.extra.size(); j += 2)
                if (mi.extra[j + 1] == pr) {
                    m_arm = mi.extra[j];
                    break;
                }
            const int next_pd = g.is_back(pr, bi.block) ? (phi_depth + 1) : phi_depth;
            if (!m_arm || !b1_imp_mask_search(m, g, bi.extra[k], m_arm, d + 1, next_pd, memo, ext)) {
                all_arms = false;
                break;
            }
        }
        proved = all_arms;
    }
    memo.active_depth.erase(key);
    if (phi_depth == 0) {
        ImpMaskMemo::Seen& seen = memo.pairs[key];
        if (proved)
            seen.proved_at = std::max(seen.proved_at, int8_t(d));
        else
            seen.failed_at = std::min(seen.failed_at, int8_t(d));
    }
    return proved;
}

bool mask_imp_b1_search(const IrModule& m, const Cfg& g, ValueId mask_id, ValueId b, int d, int phi_depth,
                        ImpMaskMemo& memo, bool ext) {
    const int max_d = ext ? 28 : 16;
    if (!mask_id || !b || d > max_d)
        return false;
    mask_id = strip_copy(m, mask_id);
    b = strip_copy(m, b);
    bool cm = false, cb = false;
    if ((m.is_const_mask(mask_id, cm) && !cm) || (m.is_const_bool(b, cb) && cb))
        return true;
    const IrInst& mi = m.insts[mask_id];
    const IrInst& bi = m.insts[b];
    if (bi.op == Op::MaskLaneBit && bi.args[0]) {
        const ValueId bm = strip_copy(m, bi.args[0]);
        if (mask_id == bm || (ext && pred::mask_implies_deep(m, mask_id, bm)))
            return true;
    }
    if (mi.op == Op::MaskFromLane && mi.args[0]) {
        const ValueId mb = strip_copy(m, mi.args[0]);
        if (mb == b || (ext && pred::b1_implies_deep(m, mb, b)))
            return true;
    }

    const uint64_t key = imp_pair_key(true, mask_id, b);
    if (const auto it = memo.active_depth.find(key); it != memo.active_depth.end())
        return phi_depth > it->second;
    if (phi_depth == 0) {
        if (const auto it = memo.pairs.find(key); it != memo.pairs.end()) {
            if (d <= it->second.proved_at)
                return true;
            if (d >= it->second.failed_at)
                return false;
        }
    }

    memo.active_depth[key] = phi_depth;
    bool proved = false;
    if (const ValueId nm = peel_mask_not_ext(m, mask_id)) {
        if (const ValueId nb = peel_b1_not_ext(m, b)) {
            proved = b1_imp_mask_search(m, g, nb, nm, d + 1, phi_depth, memo, ext);
        }
    }
    const bool m_and = mi.op == Op::MaskAnd && mi.args[0] && mi.args[1];
    const bool m_andn2 = mi.op == Op::MaskAndN2 && mi.args[0] && mi.args[1];
    const bool m_or = mi.op == Op::MaskOr && mi.args[0] && mi.args[1];
    const bool b_and = bi.op == Op::LAnd && bi.args[0] && bi.args[1];
    const bool b_or = bi.op == Op::LOr && bi.args[0] && bi.args[1];
    const bool sel_match =
        mi.op == Op::MaskSelect && bi.op == Op::Select && strip_copy(m, mi.args[0]) == strip_copy(m, bi.args[0]);
    const bool m_sel = mi.op == Op::MaskSelect && mi.args[1] && mi.args[2];
    const bool par_phi = mi.op == Op::Phi && bi.op == Op::Phi && mi.block == bi.block &&
                         mi.extra.size() == bi.extra.size() && !mi.extra.empty();

    if (!proved && b_and && mask_imp_b1_search(m, g, mask_id, bi.args[0], d + 1, phi_depth, memo, ext) &&
        mask_imp_b1_search(m, g, mask_id, bi.args[1], d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && m_or && mask_imp_b1_search(m, g, mi.args[0], b, d + 1, phi_depth, memo, ext) &&
        mask_imp_b1_search(m, g, mi.args[1], b, d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && sel_match && mask_imp_b1_search(m, g, mi.args[1], bi.args[1], d + 1, phi_depth, memo, ext) &&
        mask_imp_b1_search(m, g, mi.args[2], bi.args[2], d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && m_and &&
        (mask_imp_b1_search(m, g, mi.args[0], b, d + 1, phi_depth, memo, ext) ||
         mask_imp_b1_search(m, g, mi.args[1], b, d + 1, phi_depth, memo, ext))) {
        proved = true;
    }
    if (!proved && m_andn2) {
        if (mask_imp_b1_search(m, g, mi.args[0], b, d + 1, phi_depth, memo, ext)) {
            proved = true;
        } else if (const ValueId nb = peel_b1_not_ext(m, b)) {
            // (a & ~c) => !nb  <==>  nb => c
            if (b1_imp_mask_search(m, g, nb, mi.args[1], d + 1, phi_depth, memo, ext))
                proved = true;
        }
    }
    if (!proved && b_or &&
        (mask_imp_b1_search(m, g, mask_id, bi.args[0], d + 1, phi_depth, memo, ext) ||
         mask_imp_b1_search(m, g, mask_id, bi.args[1], d + 1, phi_depth, memo, ext))) {
        proved = true;
    }
    if (!proved && m_sel && mask_imp_b1_search(m, g, mi.args[1], b, d + 1, phi_depth, memo, ext) &&
        mask_imp_b1_search(m, g, mi.args[2], b, d + 1, phi_depth, memo, ext)) {
        proved = true;
    }
    if (!proved && par_phi && phi_depth < 6) {
        bool all_arms = true;
        for (size_t k = 0; k + 1 < mi.extra.size(); k += 2) {
            const BlockId pr = mi.extra[k + 1];
            ValueId b_arm = 0;
            for (size_t j = 0; j + 1 < bi.extra.size(); j += 2)
                if (bi.extra[j + 1] == pr) {
                    b_arm = bi.extra[j];
                    break;
                }
            const int next_pd = g.is_back(pr, mi.block) ? (phi_depth + 1) : phi_depth;
            if (!b_arm || !mask_imp_b1_search(m, g, mi.extra[k], b_arm, d + 1, next_pd, memo, ext)) {
                all_arms = false;
                break;
            }
        }
        proved = all_arms;
    }
    memo.active_depth.erase(key);
    if (phi_depth == 0) {
        ImpMaskMemo::Seen& seen = memo.pairs[key];
        if (proved)
            seen.proved_at = std::max(seen.proved_at, int8_t(d));
        else
            seen.failed_at = std::min(seen.failed_at, int8_t(d));
    }
    return proved;
}

} // namespace

bool b1_imp_mask_local(const IrModule& m, const Cfg& g, ValueId b, ValueId mask_id, bool ext) {
    if (!b || !mask_id)
        return false;
    ImpMaskMemo memo;
    return b1_imp_mask_search(m, g, b, mask_id, 0, 0, memo, ext) ||
           pred::b1_implies_mask_deep(m, strip_copy(m, b), strip_copy(m, mask_id));
}

bool mask_imp_b1_local(const IrModule& m, const Cfg& g, ValueId mask_id, ValueId b, bool ext) {
    if (!mask_id || !b)
        return false;
    ImpMaskMemo memo;
    return mask_imp_b1_search(m, g, mask_id, b, 0, 0, memo, ext);
}

bool block_masked_by_lifted_local(const IrModule& m, const Cfg& g, BlockId x, ValueId mask_id,
                                  const std::vector<uint8_t>& in_arm, bool ext) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (x >= nb || !mask_id)
        return false;
    BlockId cur = x;
    for (uint32_t step = 0; step < nb && cur < nb; step++) {
        if (cur >= in_arm.size() || !in_arm[cur])
            break;
        if (m.blocks[cur].preds.size() == 1) {
            const BlockId p = m.blocks[cur].preds[0];
            if (p < in_arm.size() && in_arm[p]) {
                if (const ValueId ec = lifted_edge_cond_local(m, p, cur);
                    ec && b1_imp_mask_local(m, g, ec, mask_id, ext))
                    return true;
            }
        }
        if (cur >= g.blocks.size() || g.blocks[cur].idom == cur)
            break;
        cur = g.blocks[cur].idom;
    }
    return false;
}

bool edge_masked_by_lifted_local(const IrModule& m, const Cfg& g, BlockId from, BlockId to, ValueId mask_id,
                                 const std::vector<uint8_t>& in_arm, bool ext) {
    if (block_masked_by_lifted_local(m, g, from, mask_id, in_arm, ext))
        return true;
    if (from < in_arm.size() && in_arm[from]) {
        if (const ValueId ec = lifted_edge_cond_local(m, from, to); ec && b1_imp_mask_local(m, g, ec, mask_id, ext))
            return true;
    }
    return false;
}

bool agrees_off_mask_local(const IrModule& m, const Cfg& g, ValueId v_arm, ValueId v_skip, ValueId mask_id,
                           const std::vector<uint8_t>& in_arm, bool ext) {
    auto peel_bc_copy = [&](ValueId v) -> ValueId {
        for (int k = 0; k < 8 && v; k++) {
            v = strip_copy(m, v);
            if (v && m.insts[v].op == Op::Bitcast && m.insts[v].args[0]) {
                const ValueId a0 = strip_copy(m, m.insts[v].args[0]);
                if (a0 && m.insts[a0].op == Op::Bitcast && m.insts[a0].args[0] &&
                    m.insts[m.insts[a0].args[0]].ty == m.insts[v].ty) {
                    v = m.insts[a0].args[0];
                    continue;
                }
            }
            break;
        }
        return v;
    };
    std::vector<std::pair<ValueId, ValueId>> work{{v_arm, v_skip}};
    std::unordered_set<uint64_t> seen;
    while (!work.empty()) {
        auto [va, vs] = work.back();
        work.pop_back();
        va = peel_bc_copy(va);
        vs = peel_bc_copy(vs);
        if (va == vs)
            continue;
        if (!va || !vs)
            return false;
        const uint64_t key = (uint64_t(va) << 32) | uint64_t(vs);
        if (!seen.insert(key).second)
            continue; // Co-inductive loop/Phi invariant inside in_arm.
        if (seen.size() > 256)
            return false;
        const IrInst& vi = m.insts[va];
        const IrInst& si = m.insts[vs];
        if (vi.op == Op::Bitcast && si.op == Op::Bitcast && vi.args[0] && si.args[0] &&
            m.insts[vi.args[0]].ty == m.insts[si.args[0]].ty) {
            work.push_back({vi.args[0], si.args[0]});
            continue;
        }
        if ((vi.op == Op::LaneSelect || vi.op == Op::Select) && vi.args[0] &&
            (ext ? b1_imp_mask_local(m, g, vi.args[0], mask_id, true)
                 : pred::b1_implies_mask_deep(m, vi.args[0], mask_id))) {
            work.push_back({vi.args[2], vs});
            continue;
        }
        if (vi.op == Op::Phi && vi.block < in_arm.size() && in_arm[vi.block] && !vi.extra.empty()) {
            if (block_masked_by_lifted_local(m, g, vi.block, mask_id, in_arm, ext))
                continue;
            for (size_t k = 0; k + 1 < vi.extra.size(); k += 2) {
                const BlockId pr = vi.extra[k + 1];
                if (edge_masked_by_lifted_local(m, g, pr, vi.block, mask_id, in_arm, ext))
                    continue;
                work.push_back({vi.extra[k], vs});
            }
            continue;
        }
        if (ext) {
            auto strip_any_bc = [&](ValueId v) -> ValueId {
                for (int k = 0; k < 8 && v; ++k) {
                    v = strip_copy(m, v);
                    if (v && m.insts[v].op == Op::Bitcast && m.insts[v].args[0]) {
                        v = m.insts[v].args[0];
                        continue;
                    }
                    break;
                }
                return v;
            };
            const ValueId va_raw = strip_any_bc(va);
            if (va_raw && m.insts[va_raw].op == Op::Extract && m.insts[va_raw].args[0]) {
                const IrInst& ex = m.insts[va_raw];
                const IrInst& src = m.insts[ex.args[0]];
                if (src.op == Op::RayQueryInfo &&
                    ((src.args[0] && b1_imp_mask_local(m, g, src.args[0], mask_id, true)) ||
                     (src.args[1] && b1_imp_mask_local(m, g, src.args[1], mask_id, true)))) {
                    // Inactive lanes of RayQueryInfo return miss defaults: 0 (sub 0,2,3,5..), tmax (sub 1), 0xff (sub
                    // 4).
                    const ValueId vs_raw = strip_any_bc(vs);
                    uint32_t cbits = 0;
                    const bool vs_const = vs_raw && m.insts[vs_raw].op == Op::Const32;
                    if (vs_const)
                        cbits = uint32_t(m.insts[vs_raw].imm);
                    if ((ex.sub == 1u && src.args[2] && vs_raw == strip_any_bc(src.args[2])) ||
                        (ex.sub == 4u && vs_const && cbits == 0xffu) ||
                        (ex.sub != 1u && ex.sub != 4u && vs_const && cbits == 0u))
                        continue;
                }
            }
        }
        return false;
    }
    return true;
}

void analyze_exec_branch_candidates(const IrModule& m, const Cfg& g, ExecBranchCensus& cen,
                                    std::vector<ExecBranchCand>* out_cands, uint32_t want_mode,
                                    const std::vector<uint8_t>* half_local_mask,
                                    const std::vector<uint8_t>* in_lockstep_region,
                                    const std::vector<uint8_t>* skip_blocks, bool ext_b1_pred,
                                    const ExecBwdDemand* bwd_demand, const std::vector<uint8_t>* lockstep_loop_blocks) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (nb == 0 || m.rpo.empty() || g.irreducible_edges != 0)
        return;

    const std::vector<uint8_t> live = compute_live_insts(m);
    std::vector<std::vector<ValueId>> users;
    std::vector<uint8_t> escapes_shell;
    build_use_lists(m, users, escapes_shell, &live);
    const std::vector<uint32_t> ipdom = regions_detail::compute_ipdom(m);

    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
            continue;
        const IrInst& tm = m.insts[m.blocks[b].term];
        if (tm.op != Op::CondBranch || !tm.args[0])
            continue;
        ValueId c = strip_copy(m, tm.args[0]);
        ValueId lnot_id = 0;
        bool inv = false;
        if (c && m.insts[c].op == Op::LNot) {
            if (users[c].size() != 1 || users[c][0] != m.blocks[b].term)
                continue;
            lnot_id = c;
            inv = true;
            c = strip_copy(m, m.insts[c].args[0]);
        }
        if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
            continue;
        if (m.stage == Stage::pixel && (!(m.insts[c].flags & IF_QuadOutsideZero) ||
                                        (m.insts[c].flags & IF_QuadOutsideOne) || (m.insts[c].flags & IF_PerLane)))
            continue;
        bool all = false;
        if (m.is_const_mask(m.insts[c].args[0], all))
            continue;
        cen.total_maskany++;

        if (half_local_mask && (c >= half_local_mask->size() || !(*half_local_mask)[c])) {
            cen.rej_cross_lane_ballot++;
            continue;
        }
        if (in_lockstep_region && b < in_lockstep_region->size() && (*in_lockstep_region)[b]) {
            cen.rej_barrier_sync++;
            continue;
        }
        if (skip_blocks && b < skip_blocks->size() && (*skip_blocks)[b]) {
            cen.rej_loop++;
            continue;
        }

        const ValueId expected_user = lnot_id ? lnot_id : m.blocks[b].term;
        if (users[c].size() != 1 || users[c][0] != expected_user) {
            cen.rej_not_sese++;
            continue;
        }

        const BlockId taken = cbranch_taken(tm.imm);
        const BlockId fall = cbranch_fall(tm.imm);
        const BlockId active = inv ? fall : taken;
        const BlockId skip = inv ? taken : fall;
        const uint32_t J = b < ipdom.size() ? ipdom[b] : nb;
        if (skip != J || J >= nb || active == J || active >= nb || m.blocks[active].dead ||
            m.blocks[active].preds.size() != 1) {
            cen.rej_not_sese++;
            continue;
        }

        std::vector<BlockId> arm;
        std::vector<uint8_t> in_arm(nb, 0);
        std::vector<BlockId> stk{active};
        in_arm[active] = 1;
        bool bad_sese = false;
        bool has_loop = false;
        while (!stk.empty()) {
            const BlockId x = stk.back();
            stk.pop_back();
            arm.push_back(x);
            if (x == b) {
                has_loop = true;
                break;
            }
            if (m.blocks[x].succs.empty()) {
                bad_sese = true; // Return / exit inside arm
                break;
            }
            for (BlockId s : m.blocks[x].succs) {
                if (s == J)
                    continue;
                if (s >= nb || m.blocks[s].dead) {
                    bad_sese = true;
                    continue;
                }
                if (g.is_back(x, s)) {
                    if (s == b || s >= g.blocks.size() || !g.dominates(active, s)) {
                        has_loop = true;
                        break;
                    }
                    // Strictly enclosed inner natural loop header `s` inside arm (validated below).
                }
                if (s >= g.blocks.size() || !g.dominates(active, s)) {
                    bad_sese = true;
                    continue;
                }
                if (!in_arm[s]) {
                    in_arm[s] = 1;
                    stk.push_back(s);
                }
            }
            if (has_loop)
                break;
        }
        // Strictly enclosed inner loops are allowed ONLY if they carry NO live Ty::Mask Phi (rejects waterfall loops,
        // EXEC-narrowing break loops, and any loop-carried EXEC state) and the enclosing arm is bounded in size:
        // lifting a giant (>64-block) outer loop-bearing region to a per-lane branch replaces a single outer
        // VOTE.ANY while making hundreds of blocks divergent in NVuc, demoting uniform UR registers to R registers.
        if (!has_loop && !bad_sese) {
            bool has_inner_loop = false;
            for (BlockId x : arm) {
                if (x < g.blocks.size() && g.blocks[x].header) {
                    has_inner_loop = true;
                    for (ValueId pid : m.blocks[x].phis) {
                        const IrInst& pi = m.insts[pid];
                        if (!(pi.flags & IF_Dead) && live[pid] && pi.ty == Ty::Mask) {
                            has_loop = true;
                            break;
                        }
                    }
                }
                if (has_loop)
                    break;
            }
            if (!has_loop && has_inner_loop && arm.size() > 32)
                has_loop = true;
        }
        if (has_loop) {
            cen.rej_loop++;
            continue;
        }
        if (!bad_sese) {
            for (BlockId x : arm) {
                for (BlockId pr : m.blocks[x].preds) {
                    if (x == active && pr == b)
                        continue;
                    if (pr >= nb || !in_arm[pr]) {
                        bad_sese = true;
                        break;
                    }
                }
                if (bad_sese)
                    break;
            }
        }
        if (bad_sese) {
            cen.rej_not_sese++;
            continue;
        }
        cen.sese_diamonds++;

        const ValueId mask_id = m.insts[c].args[0];

        bool has_bar = false, has_wqm = false, has_xlane = false, has_lds = false, has_mem = false;
        bool has_salu_esc = false, has_bad_phi = false, has_unpred_mem = false;
        uint32_t alu_cnt = 0, ls_cnt = 0;

        for (BlockId x : arm) {
            if (in_lockstep_region && x < in_lockstep_region->size() && (*in_lockstep_region)[x])
                has_bar = true;
            // Reject if any terminator inside arm branches on a wave-wide MaskAny (even one defined outside arm!),
            // or for an in-loop WorkgroupLockstep diamond on a nested non-lifted CondBranch (whose block becoming
            // `non_wu`/`half_apart` inside a loop can break `half_form` re-analysis if LaneForm cannot prove its
            // loop-carried scalar condition <= C_H).
            if (m.blocks[x].term) {
                const IrInst& xtm = m.insts[m.blocks[x].term];
                if (xtm.op == Op::CondBranch && xtm.args[0]) {
                    if (half_local_mask && lockstep_loop_blocks && b < lockstep_loop_blocks->size() &&
                        (*lockstep_loop_blocks)[b] && !(xtm.flags & IF_ExecBranchLifted))
                        has_bar = true;
                    ValueId xc = strip_copy(m, xtm.args[0]);
                    if (xc && m.insts[xc].op == Op::LNot)
                        xc = strip_copy(m, m.insts[xc].args[0]);
                    if (xc && m.insts[xc].op == Op::MaskAny)
                        has_xlane = true;
                }
            }
            for (ValueId pid : m.blocks[x].phis) {
                if ((m.insts[pid].flags & IF_Dead) || !live[pid])
                    continue;
                if (escapes_shell[pid])
                    has_salu_esc = true;
                for (ValueId usr : users[pid]) {
                    const IrInst& ui = m.insts[usr];
                    if (ui.block < nb && !in_arm[ui.block] && !(ui.block == J && ui.op == Op::Phi))
                        has_salu_esc = true;
                }
            }
            for (ValueId id : m.blocks[x].body) {
                const IrInst& u = m.insts[id];
                if ((u.flags & IF_Dead) || !live[id])
                    continue;
                if (escapes_shell[id])
                    has_salu_esc = true;
                for (ValueId usr : users[id]) {
                    const IrInst& ui = m.insts[usr];
                    if (ui.block < nb && !in_arm[ui.block] && !(ui.block == J && ui.op == Op::Phi))
                        has_salu_esc = true;
                }
                if (is_exec_branch_hard_barrier_op(u) || (m.stage == Stage::pixel && u.op == Op::Export)) {
                    has_bar = true;
                } else if (is_exec_branch_lds_op(u.op)) {
                    has_lds = true;
                } else if (is_exec_branch_wqm_or_deriv(u)) {
                    has_wqm = true;
                } else if (is_cross_lane_op(u)) {
                    has_xlane = true;
                } else if (is_exec_branch_mem_op(u.op)) {
                    has_mem = true;
                    if (is_predicated_effect_or_mem_op(u.op) &&
                        !block_masked_by_lifted_local(m, g, x, mask_id, in_arm, ext_b1_pred)) {
                        const ValueId ueb = op_exec_b1(u);
                        bool pred_ok = ueb && (ext_b1_pred ? b1_imp_mask_local(m, g, ueb, mask_id, true)
                                                           : pred::b1_implies_mask_deep(m, ueb, mask_id));
                        if (!pred_ok && ext_b1_pred &&
                            (u.op == Op::RayQueryProceed || u.op == Op::RayQueryConfirm || u.op == Op::RayQueryInfo) &&
                            u.args[1] && b1_imp_mask_local(m, g, u.args[1], mask_id, true))
                            pred_ok = true;
                        if (!pred_ok)
                            has_unpred_mem = true;
                    }
                } else if (u.op == Op::LaneSelect) {
                    ls_cnt++;
                } else if (is_pure_op(u.op)) {
                    alu_cnt++;
                }
            }
        }

        // Check EVERY live join Phi at J:
        //  - Ty::Mask Phis must restore identically (`v_arm == v_skip`).
        //  - All other Phis must satisfy `agrees_off_mask_local(v_arm, v_skip, mask_id)` so inactive lanes keep exact
        //    pre-branch values (this automatically rejects any modified SALU/scalar live-out!).
        std::vector<ValueId> demand_masked_phis;
        for (ValueId pid : m.blocks[J].phis) {
            const IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || !live[pid])
                continue;
            // Under rt_resolve_diet_opt (SubgroupConvergent, pre-lift bwd_demand): a Thread-scoped non-Mask join Phi
            // whose consumers only observe it on lanes where `mask_id` holds has an unobserved skip-edge value, so
            // lifting the branch to per-lane preserves exact semantics for every active lane (and never demotes
            // wave/workgroup descriptor Phis).
            auto demand_imp_mask = [&](ValueId dp) -> bool {
                if (!dp)
                    return false;
                if (m.insts[dp].ty == Ty::Mask)
                    return pred::mask_implies_deep(m, dp, mask_id);
                return b1_imp_mask_local(m, g, dp, mask_id, ext_b1_pred);
            };
            const bool demand_masked =
                bwd_demand && pi.ty != Ty::Mask && pi.scope == Scope::Thread && pid < bwd_demand->dk.size() &&
                (bwd_demand->dk[pid] == 0u || (bwd_demand->dk[pid] == 1u && demand_imp_mask(bwd_demand->dp[pid])));
            ValueId v_skip = 0;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                if (pi.extra[k + 1] == b)
                    v_skip = pi.extra[k];
            bool non_triv = false;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                const BlockId pr = pi.extra[k + 1];
                if (pr < nb && in_arm[pr] && pi.extra[k] != v_skip) {
                    non_triv = true;
                    if (!demand_masked &&
                        (pi.ty == Ty::Mask ||
                         (!edge_masked_by_lifted_local(m, g, pr, J, mask_id, in_arm, ext_b1_pred) &&
                          !agrees_off_mask_local(m, g, pi.extra[k], v_skip, mask_id, in_arm, ext_b1_pred))))
                        has_bad_phi = true;
                }
            }
            if (demand_masked && non_triv)
                demand_masked_phis.push_back(pid);
        }

        if (has_bar) {
            cen.rej_barrier_sync++;
        } else if (has_lds) {
            cen.rej_lds++;
        } else if (has_wqm) {
            cen.rej_wqm_deriv++;
        } else if (has_xlane) {
            cen.rej_cross_lane_ballot++;
        } else if (has_salu_esc) {
            cen.rej_salu_escape++;
        } else if (has_bad_phi) {
            cen.rej_liveout_phi++;
        } else if (has_unpred_mem) {
            cen.rej_not_per_lane++;
        } else {
            if (!has_mem) {
                cen.eligible_alu_only++;
                cen.eligible_alu_insts += alu_cnt;
                cen.eligible_ls += ls_cnt;
            } else {
                cen.rej_mem++;
                cen.eligible_with_mem++;
            }
            if (out_cands && ((want_mode == 1 && !has_mem) || want_mode >= 2)) {
                ExecBranchCand cand;
                cand.br_blk = b;
                cand.active = active;
                cand.skip = skip;
                cand.cnd_id = c;
                cand.lnot_id = lnot_id;
                cand.mask_id = mask_id;
                cand.inv = inv;
                cand.alu_only = !has_mem;
                cand.alu_insts = alu_cnt;
                cand.ls_count = ls_cnt;
                cand.arm = std::move(arm);
                cand.demand_masked_phis = std::move(demand_masked_phis);
                out_cands->push_back(std::move(cand));
            }
        }
    }
}

bool lane_active_implies_eb(const IrModule& m, const Cfg& g, ValueId cond_b1, ValueId mask_id, ValueId eb, bool ext) {
    eb = strip_copy(m, eb);
    if (!eb)
        return false;
    bool c = false;
    if (m.is_const_bool(eb, c) && c)
        return true;
    if (pred_implies(m, cond_b1, eb) || mask_bit_implies_pred(m, mask_id, eb))
        return true;
    if (pred::b1_implies_deep(m, cond_b1, eb) || pred::mask_bit_implies_b1_deep(m, mask_id, eb))
        return true;
    if (ext && mask_imp_b1_local(m, g, mask_id, eb, true))
        return true;
    return false;
}

} // namespace xlat::ir::exec_branch_detail
