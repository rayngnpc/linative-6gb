// Select/Phi-focused Folder passes split from pass_fold.cpp:
// collapse_dead_lane_selects, fold_correlated_select_phis, and fold_select_ladder_over_sbuf_loads.
#include "pass_fold_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::fold_detail {

// Collapses dead inactive-lane `LaneSelect(p, active, old)` / `Select(p, active, old)` -> `active` whenever either:
//   (a) `p` is proven true at the definition block by dominating `CondBranch`es, OR
//   (b) NO lane with `!p` can observe the result (transitively across pure ops, dominating/loop-invariant Phis,
//       and predicated ops whose `exec_b1` implies `p`).
// Strictly preserves WQM/helper lane reads (implicit-LOD ImgSample), ReadLane/ReadFirstLane/DPP/PermLaneX16/shuffles,
// unpredicated/unimplied exports/stores/loads, CondBranch, MovRel, Call, and compute_shell returns.
uint32_t Folder::collapse_dead_lane_selects(const DomInfo& dom) {
    const size_t ni = m.insts.size();
    const size_t nb = m.blocks.size();
    if (ni <= 1 || nb == 0 || m.rpo.empty() || preserve_lane_select)
        return 0;

    // Record MaskAny(M) masks guarding Case-1 diamond merges (before pass_lockstep runs) so we never collapse a
    // LaneSelect that pass_lockstep::agrees_off_mask needs to peel at the merge Phi to prove IF_PerLane / IF_HalfLocal.
    std::vector<std::vector<ValueId>> merge_mask_any(nb);
    if (!(m.passes_run & Pass_Lockstep)) {
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
                continue;
            const IrInst& tm = m.insts[m.blocks[b].term];
            if (tm.op != Op::CondBranch || !tm.args[0])
                continue;
            ValueId c = tm.args[0];
            bool inv = false;
            while (c && m.insts[c].op == Op::Copy)
                c = m.insts[c].args[0];
            if (c && m.insts[c].op == Op::LNot) {
                inv = true;
                c = m.insts[c].args[0];
                while (c && m.insts[c].op == Op::Copy)
                    c = m.insts[c].args[0];
            }
            if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
                continue;
            const BlockId skip = inv ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
            if (skip < nb && !m.blocks[skip].dead && m.blocks[skip].preds.size() >= 2 && !dom.is_loop_hdr[skip])
                merge_mask_any[skip].push_back(m.insts[c].args[0]);
        }
    }

    // 1. Dominator-tree known_true B1 facts from single-predecessor CondBranch edges (decomposing LAnd).
    std::vector<std::vector<ValueId>> known_true(nb);
    auto add_kt = [&](auto&& self, std::vector<ValueId>& kv, ValueId v, int d) -> void {
        if (!v || v >= ni || d > 6)
            return;
        if (std::find(kv.begin(), kv.end(), v) == kv.end())
            kv.push_back(v);
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::Copy)
            self(self, kv, vi.args[0], d + 1);
        else if (vi.op == Op::LAnd) {
            self(self, kv, vi.args[0], d + 1);
            self(self, kv, vi.args[1], d + 1);
        }
    };
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead || b == m.rpo[0])
            continue;
        const int32_t idm = dom.idom[b];
        if (idm >= 0 && uint32_t(idm) != b)
            known_true[b] = known_true[uint32_t(idm)];
        if (m.blocks[b].preds.size() == 1) {
            const BlockId p = m.blocks[b].preds[0];
            if (p < nb && !m.blocks[p].dead && m.blocks[p].term) {
                const IrInst& tm = m.insts[m.blocks[p].term];
                if (tm.op == Op::CondBranch && tm.args[0]) {
                    const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
                    if (t != f) {
                        if (b == t)
                            add_kt(add_kt, known_true[b], tm.args[0], 0);
                        else if (b == f && m.insts[tm.args[0]].op == Op::LNot)
                            add_kt(add_kt, known_true[b], m.insts[tm.args[0]].args[0], 0);
                    }
                }
            }
        }
    }
    pred::ImpMemo kt_memo;
    auto memo_call = [&](uint64_t tag, ValueId a, ValueId b, auto&& fn) -> bool {
        const uint64_t k = pred::ImpState::key(tag, a, b);
        if (const uint8_t* hit = pred_memo.find(k))
            return *hit == 255;
        const bool r = fn();
        pred_memo.set(k, r ? 255 : 1);
        return r;
    };
    auto kt_memo_call = [&](uint64_t tag, ValueId a, ValueId b, auto&& fn) -> bool {
        const uint64_t k = pred::ImpState::key(tag, a, b);
        if (const uint8_t* hit = kt_memo.find(k))
            return *hit == 255;
        const bool r = fn();
        kt_memo.set(k, r ? 255 : 1);
        return r;
    };
    auto b1_imp_cached = [&](ValueId sub, ValueId sup) -> bool {
        if (sub && sub == sup)
            return true;
        return memo_call(1, sub, sup, [&] { return b1_imp_fold(m, sub, sup); });
    };
    auto b1_disjoint_cached = [&](ValueId a, ValueId b) -> bool {
        return memo_call(2, a, b, [&] { return b1_disjoint_fold(m, a, b); });
    };
    auto b1_covers_cached = [&](ValueId a, ValueId b) -> bool {
        return memo_call(3, a, b, [&] { return b1_covers_fold(m, a, b); });
    };
    auto mask_sub_cached = [&](ValueId sub, ValueId sup) -> bool {
        if (sub && sub == sup)
            return true;
        return memo_call(4, sub, sup, [&] { return mask_sub_fold(m, sub, sup); });
    };
    auto mask_imp_b1_cached = [&](ValueId mask, ValueId b) -> bool {
        return memo_call(5, mask, b, [&] { return mask_imp_b1_fold(m, mask, b); });
    };
    auto b1_imp_mask_bit_cached = [&](ValueId pred, ValueId mm) -> bool {
        return memo_call(8, pred, mm, [&] {
            auto id_res = [](ValueId v) { return v; };
            return b1_implies_mask_bit(m, pred, mm, id_res);
        });
    };
    auto is_known_true_at = [&](BlockId b, ValueId p) -> bool {
        bool c = false;
        if (m.is_const_bool(p, c) && c)
            return true;
        if (known_true[b].empty())
            return false;
        return kt_memo_call(6, b, p, [&] {
            for (ValueId kt : known_true[b])
                if (b1_imp_cached(kt, p))
                    return true;
            return false;
        });
    };
    auto mask_known_nonzero = [&](BlockId b, ValueId mask) -> bool {
        bool all = false;
        if (m.is_const_mask(mask, all) && all)
            return true;
        if (known_true[b].empty())
            return false;
        return kt_memo_call(7, b, mask, [&] {
            for (ValueId kt : known_true[b]) {
                const IrInst& ki = m.insts[kt];
                if (ki.op == Op::MaskAny && ki.args[0] && mask_sub_cached(ki.args[0], mask))
                    return true;
            }
            return false;
        });
    };

    // 2. Build live def-use lists and escape flags.
    std::vector<std::vector<ValueId>> users(ni);
    auto add_user = [&](ValueId v, ValueId u) {
        if (!v || v >= ni)
            return;
        auto& ul = users[v];
        if (ul.empty() || ul.back() != u)
            ul.push_back(u);
    };
    std::vector<uint8_t> escapes(ni, 0);
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& ins = m.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                add_user(ins.extra[k], pid);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                add_user(a, id);
            for (ValueId a : ins.extra)
                add_user(a, id);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                add_user(a, B.term);
            for (ValueId a : tm.extra)
                add_user(a, B.term);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        if (sr.exec < ni)
            escapes[sr.exec] = 1;
        if (sr.scc < ni)
            escapes[sr.scc] = 1;
        for (const auto& [r, v] : sr.regs)
            if (v < ni)
                escapes[v] = 1;
    }
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            if (rv < ni)
                escapes[rv] = 1;
    for (const LockstepRegion& r : m.regions)
        if (r.live_var < ni)
            escapes[r.live_var] = 1;

    // 3. Forward use-graph reachability check: returns true iff no lane with `!pred` (or `pred` when `negate_pred`
    //    is true) can observe `sel_id` directly or transitively.
    //    Tracks `agrees_chain` (bit 0 of seen_state) so any Select/LaneSelect reachable via Copy/Bitcast/args[2]/Phi
    //    into a lockstep MaskAny merge/loop-header Phi is preserved before Pass_Lockstep runs.
    std::vector<uint32_t> seen_gen(ni, 0);
    std::vector<uint8_t> seen_mask(ni, 0);
    uint32_t cur_gen = 0;
    std::vector<std::pair<ValueId, uint8_t>> work;
    work.reserve(64);
    auto inactive_lanes_dead = [&](ValueId sel_id, ValueId pred, bool negate_pred) -> bool {
        if (escapes[sel_id])
            return false;
        const bool pred_hoisted = hoisted(m.insts[pred].op);
        const BlockId pred_blk = m.insts[pred].block;
        auto guard_covers = [&](ValueId q) -> bool {
            return negate_pred ? b1_disjoint_cached(q, pred) : b1_imp_cached(q, pred);
        };
        auto guard_covers_false = [&](ValueId q) -> bool {
            // True iff `!q` implies the observed side (`pred` when !negate_pred, `!pred` when negate_pred).
            return negate_pred ? b1_imp_cached(pred, q) : b1_covers_cached(pred, q);
        };

        if (++cur_gen == 0) {
            std::fill(seen_gen.begin(), seen_gen.end(), 0);
            cur_gen = 1;
        }
        const uint32_t gen = cur_gen;
        uint32_t visited = 1;
        work.clear();
        seen_gen[sel_id] = gen;
        seen_mask[sel_id] = 2u; // bit 1 = on agrees_off_mask peel chain, bit 0 = off chain
        work.push_back({sel_id, 1u});
        auto enqueue = [&](ValueId u, uint8_t on_chain) -> bool {
            const uint8_t bit = on_chain ? 2u : 1u;
            if (seen_gen[u] != gen) {
                if (++visited > 512)
                    return false;
                seen_gen[u] = gen;
                seen_mask[u] = bit;
                work.push_back({u, on_chain});
                return true;
            }
            if ((seen_mask[u] & bit) == 0) {
                seen_mask[u] |= bit;
                work.push_back({u, on_chain});
            }
            return true;
        };
        while (!work.empty()) {
            const auto [cur, on_chain] = work.back();
            work.pop_back();
            if (escapes[cur])
                return false;
            for (ValueId u : users[cur]) {
                const IrInst& ui = m.insts[u];
                if (ui.flags & IF_Dead)
                    continue;
                if (ui.op == Op::Phi) {
                    const BlockId hb = ui.block;
                    if (!pred_hoisted) {
                        if (!dom.dom(pred_blk, hb))
                            return false;
                        if (hb < dom.is_loop_hdr.size() && dom.is_loop_hdr[hb] && pred_blk == hb)
                            return false;
                    }
                    if (!negate_pred && on_chain && hb < merge_mask_any.size() && !merge_mask_any[hb].empty()) {
                        for (ValueId mm : merge_mask_any[hb])
                            if (b1_imp_mask_bit_cached(pred, mm))
                                return false;
                    }
                    if (!enqueue(u, on_chain))
                        return false;
                    continue;
                }
                if (!negate_pred && ui.op == Op::ReadFirstLane && ui.args[0] == cur && ui.args[1] != cur &&
                    ui.args[1] && mask_known_nonzero(ui.block, ui.args[1]) && mask_imp_b1_cached(ui.args[1], pred))
                    continue;
                if (is_cross_lane_obs_op(ui) || ui.op == Op::CondBranch || ui.op == Op::SendMsg || ui.op == Op::SLoad ||
                    ui.op == Op::SBufferLoad || ui.op == Op::UboLoad || ui.op == Op::MovRelRead ||
                    ui.op == Op::MovRelWrite || ui.op == Op::Barrier || ui.op == Op::VertexFetch ||
                    ui.op == Op::SetRegMode || ui.op == Op::Call || ui.op == Op::MaskAny || ui.op == Op::MaskEq ||
                    ui.op == Op::MaskNe || ui.op == Op::MaskPopCount || ui.op == Op::MaskFirstOne ||
                    ui.op == Op::MaskLo || ui.op == Op::MaskHi || ui.op == Op::MaskWqm)
                    return false;
                uint8_t next_chain = 0;
                if (ui.op == Op::Copy || ui.op == Op::Bitcast) {
                    next_chain = on_chain;
                } else if (ui.op == Op::LaneSelect) {
                    if (ui.args[0] == cur)
                        return false;
                    const bool in_t = (ui.args[1] == cur);
                    const bool in_f = (ui.args[2] == cur);
                    if (in_t && !in_f && guard_covers(ui.args[0]))
                        continue; // terminal: on unobserved lanes args[0] is false so args[1] is discarded
                    if (in_f && !in_t && guard_covers_false(ui.args[0]))
                        continue; // terminal: on unobserved lanes args[0] is true so args[2] is discarded
                    if (in_f)
                        next_chain = on_chain;
                } else if (ValueId ueb = op_exec_b1(ui)) {
                    if (ueb == cur)
                        return false;
                    if (!guard_covers(ueb))
                        return false;
                    if (ui.ty == Ty::Void)
                        continue; // terminal: side effect skipped on unobserved lanes
                    // Non-Void predicated load / atomic-rtn / explicit-LOD image: continue walking result's users!
                } else if (is_predicated_effect_or_mem_op(ui.op) || ui.ty == Ty::Void) {
                    return false;
                } else if (ui.op == Op::LAnd) {
                    const ValueId other = (ui.args[0] == cur) ? ui.args[1] : (ui.args[1] == cur) ? ui.args[0] : 0;
                    if (other && other != cur && guard_covers(other))
                        continue;
                } else if (ui.op == Op::LOr) {
                    const ValueId other = (ui.args[0] == cur) ? ui.args[1] : (ui.args[1] == cur) ? ui.args[0] : 0;
                    if (other && other != cur && guard_covers_false(other))
                        continue;
                } else if (ui.op == Op::Select && ui.args[0] != cur) {
                    if (ui.args[1] == cur && ui.args[2] != cur && guard_covers(ui.args[0]))
                        continue;
                    if (ui.args[2] == cur && ui.args[1] != cur && guard_covers_false(ui.args[0]))
                        continue;
                    if (ui.args[2] == cur)
                        next_chain = on_chain;
                }
                if (!enqueue(u, next_chain))
                    return false;
            }
        }
        return true;
    };

    auto is_lane_pure_eq_op = [](Op op) -> bool {
        switch (op) {
        case Op::IAdd:
        case Op::ISub:
        case Op::IMul:
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor:
        case Op::INot:
        case Op::IShl:
        case Op::ILShr:
        case Op::IAShr:
        case Op::ILshlOr:
        case Op::ILshlAdd:
        case Op::Bitcast:
        case Op::ICmp:
        case Op::Select:
        case Op::LaneSelect:
        case Op::LNot:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::FAdd:
        case Op::FSub:
        case Op::FMul:
        case Op::FMulLegacy:
        case Op::FFma:
        case Op::FMin:
        case Op::FMax:
        case Op::FClamp01:
        case Op::FCmp:
            return true;
        default:
            return false;
        }
    };
    auto is_comm_binary = [](Op op) -> bool {
        switch (op) {
        case Op::IAdd:
        case Op::IMul:
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::FAdd:
        case Op::FMul:
        case Op::FMulLegacy:
            return true;
        default:
            return false;
        }
    };
    auto peel_under = [&](ValueId v, ValueId q) -> ValueId {
        for (int step = 0; step < 8 && v && v < ni; ++step) {
            v = find(v);
            const IrInst& vi = m.insts[v];
            if (vi.op == Op::Copy && vi.args[0]) {
                v = vi.args[0];
                continue;
            }
            if ((vi.op == Op::LaneSelect || vi.op == Op::Select) && vi.args[0] && vi.args[1] && vi.args[2]) {
                const ValueId vp = find(vi.args[0]);
                if (b1_imp_cached(q, vp)) {
                    v = vi.args[1];
                    continue;
                }
                if (b1_disjoint_cached(q, vp)) {
                    v = vi.args[2];
                    continue;
                }
            }
            break;
        }
        return find(v);
    };
    auto agrees_under = [&](auto&& self, ValueId a, ValueId b, ValueId q, int depth) -> bool {
        a = peel_under(a, q);
        b = peel_under(b, q);
        if (!a || !b)
            return false;
        if (a == b)
            return true;
        const IrInst& ai = m.insts[a];
        const IrInst& bi = m.insts[b];
        if (ai.op == Op::Const32 && bi.op == Op::Const32 && ai.ty == bi.ty && ai.imm == bi.imm)
            return true;
        if (ai.op == Op::Const64 && bi.op == Op::Const64 && ai.ty == bi.ty && ai.imm == bi.imm)
            return true;
        if (ai.op == Op::ConstBool && bi.op == Op::ConstBool && ai.ty == bi.ty && ai.imm == bi.imm)
            return true;
        if (depth >= 4 || ai.op != bi.op || ai.ty != bi.ty || ai.sub != bi.sub || ai.fp_mode != bi.fp_mode ||
            ai.imm != bi.imm || (ai.flags & (IF_Clamp | IF_Signed)) != (bi.flags & (IF_Clamp | IF_Signed)) ||
            !ai.extra.empty() || !bi.extra.empty() || !is_lane_pure_eq_op(ai.op))
            return false;
        bool same_order = true;
        for (int k = 0; k < 4; ++k) {
            if ((ai.args[k] == 0) != (bi.args[k] == 0)) {
                same_order = false;
                break;
            }
            if (ai.args[k] && !self(self, ai.args[k], bi.args[k], q, depth + 1)) {
                same_order = false;
                break;
            }
        }
        if (same_order)
            return true;
        if (is_comm_binary(ai.op) && ai.args[0] && ai.args[1] && !ai.args[2] && !ai.args[3] && bi.args[0] &&
            bi.args[1] && !bi.args[2] && !bi.args[3]) {
            return self(self, ai.args[0], bi.args[1], q, depth + 1) && self(self, ai.args[1], bi.args[0], q, depth + 1);
        }
        return false;
    };

    uint32_t collapsed = 0;
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::LaneSelect && ins.op != Op::Select))
                continue;
            if (preserve_lane_select && ins.op == Op::LaneSelect)
                continue;
            if (id < rep.size() && rep[id])
                continue;
            const ValueId p = find(ins.args[0]);
            const ValueId tv = find(ins.args[1]);
            const ValueId fv = find(ins.args[2]);
            if (!p || !tv || !fv)
                continue;
            if (is_known_true_at(b, p) || inactive_lanes_dead(id, p, false)) {
                if (replace(id, tv, K_select)) {
                    m.insts[id].flags |= IF_Dead;
                    collapsed++;
                }
            } else if (ins.op == Op::Select && inactive_lanes_dead(id, p, true)) {
                if (replace(id, fv, K_select)) {
                    m.insts[id].flags |= IF_Dead;
                    collapsed++;
                }
            } else if (ins.op == Op::Select) {
                // Redundant Select(c, tv, fv) whose arms agree bit-for-bit on all lanes where an inner
                // LaneSelect/Select predicate `q` holds (e.g. rerolled loop merging a live-out LaneSelect arm with
                // a collapsed active-only arm), and no `!q` lane can observe `id`. Prefer the arm that is not itself
                // a `q`-guarded LaneSelect so the outer Select and redundant LaneSelect both vanish cleanly.
                ValueId cands[2] = {0, 0};
                int nc = 0;
                const IrInst& ti = m.insts[tv];
                const IrInst& fi = m.insts[fv];
                if ((ti.op == Op::LaneSelect || ti.op == Op::Select) && ti.args[0])
                    cands[nc++] = find(ti.args[0]);
                if ((fi.op == Op::LaneSelect || fi.op == Op::Select) && fi.args[0]) {
                    const ValueId fq = find(fi.args[0]);
                    if (nc == 0 || fq != cands[0])
                        cands[nc++] = fq;
                }
                for (int ci = 0; ci < nc; ++ci) {
                    const ValueId q = cands[ci];
                    if (!q || q >= ni || m.insts[q].ty != Ty::B1)
                        continue;
                    if (!hoisted(m.insts[q].op) && !dom.dom(m.insts[q].block, b))
                        continue;
                    if (!agrees_under(agrees_under, tv, fv, q, 0))
                        continue;
                    if (!is_known_true_at(b, q) && !inactive_lanes_dead(id, q, false))
                        continue;
                    const bool tv_ls = (ti.op == Op::LaneSelect || ti.op == Op::Select) && ti.args[0] &&
                                       b1_imp_cached(q, find(ti.args[0]));
                    const bool fv_ls = (fi.op == Op::LaneSelect || fi.op == Op::Select) && fi.args[0] &&
                                       b1_imp_cached(q, find(fi.args[0]));
                    const ValueId chosen = (tv_ls && !fv_ls) ? fv : tv;
                    if (replace(id, chosen, K_select)) {
                        m.insts[id].flags |= IF_Dead;
                        collapsed++;
                    }
                    break;
                }
            }
        }
    }
    return collapsed;
}

uint32_t Folder::fold_correlated_select_phis(const DomInfo& dom) {
    const size_t nb = m.blocks.size();
    if (nb == 0 || m.rpo.empty())
        return 0;

    auto peel_cond = [&](ValueId c, bool& inv) -> ValueId {
        inv = false;
        c = find(c);
        for (int d = 0; d < 8 && c && c < m.insts.size(); d++) {
            const IrInst& ci = m.insts[c];
            if (ci.op == Op::Copy && ci.args[0]) {
                c = find(ci.args[0]);
            } else if (ci.op == Op::LNot && ci.args[0]) {
                inv = !inv;
                c = find(ci.args[0]);
            } else {
                break;
            }
        }
        return c;
    };

    auto live_single_pred = [&](BlockId b, BlockId expect) -> bool {
        if (b >= nb || m.blocks[b].dead)
            return false;
        uint32_t cnt = 0;
        for (BlockId p : m.blocks[b].preds) {
            if (p >= nb || m.blocks[p].dead)
                continue;
            if (p != expect || ++cnt > 1)
                return false;
        }
        return cnt == 1;
    };

    uint32_t changed = 0;

    // 0. Dominator CSE for ReadFirstLane.1 (W5 erased waterfall last-group keys) while control flow is wave-uniform
    //    (pre-Pass_Lockstep): consecutive erased waterfalls over the same (key, exec) collapse to a single PartitionNV
    //    + UMax + Shuffle, exposing redundant scalar descriptor loads to GVN.
    if (!(m.passes_run & Pass_Lockstep)) {
        std::unordered_map<uint64_t, std::vector<ValueId>> rfl1_seen;
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || (id < rep.size() && rep[id]))
                    continue;
                if (ins.op != Op::ReadFirstLane || ins.sub != 1 || !ins.args[0] || !ins.args[1])
                    continue;
                const ValueId k0 = find(ins.args[0]), k1 = find(ins.args[1]);
                const uint64_t key = (uint64_t(k0) << 32) | uint64_t(k1);
                auto& prevs = rfl1_seen[key];
                ValueId dom_prev = 0;
                for (ValueId pv : prevs) {
                    if (dom.dom(m.insts[pv].block, b)) {
                        dom_prev = pv;
                        break;
                    }
                }
                if (dom_prev) {
                    if (replace(id, dom_prev, K_copy)) {
                        m.insts[id].flags |= IF_Dead;
                        changed++;
                    }
                } else {
                    prevs.push_back(id);
                }
            }
        }
    }

    // 1. Collect single-pred branch roots where a condition `c` is statically known true/false.
    std::unordered_map<ValueId, std::vector<std::pair<BlockId, bool>>> cond_roots;
    for (BlockId d : m.rpo) {
        if (d >= nb || m.blocks[d].dead || !m.blocks[d].term)
            continue;
        const IrInst& tm = m.insts[m.blocks[d].term];
        if (tm.op != Op::CondBranch || !tm.args[0])
            continue;
        const BlockId t = cbranch_taken(tm.imm);
        const BlockId f = cbranch_fall(tm.imm);
        if (t == f)
            continue;
        bool inv = false;
        const ValueId c = peel_cond(tm.args[0], inv);
        if (!c || c >= m.insts.size())
            continue;
        if (live_single_pred(t, d))
            cond_roots[c].push_back({t, !inv});
        if (live_single_pred(f, d))
            cond_roots[c].push_back({f, inv});
    }
    if (cond_roots.empty())
        return changed;

    auto known_truth_at = [&](BlockId b, ValueId c, bool& out_truth) -> bool {
        auto it = cond_roots.find(c);
        if (it == cond_roots.end())
            return false;
        for (const auto& [root, tr] : it->second) {
            if (dom.dom(root, b)) {
                out_truth = tr;
                return true;
            }
        }
        return false;
    };

    // 2. Identify non-loop-header merge blocks `M` whose live predecessors partition cleanly across `D = idom(M)`'s
    //    `CondBranch(c, T, F)` (with `live_preds(T) == {D}` and `live_preds(F) == {D}`).
    struct DiamondInfo {
        bool valid = false;
        ValueId cond = 0;
        std::unordered_map<BlockId, bool> pred_is_true;
    };
    std::vector<DiamondInfo> diamonds(nb);
    bool any_diamond = false;
    for (BlockId M : m.rpo) {
        if (M >= nb || m.blocks[M].dead || dom.is_loop_hdr[M] || m.blocks[M].phis.empty())
            continue;
        const int32_t d_id = dom.idom[M];
        if (d_id < 0 || BlockId(d_id) == M || BlockId(d_id) >= nb)
            continue;
        const BlockId D = BlockId(d_id);
        if (m.blocks[D].dead || !m.blocks[D].term)
            continue;
        const IrInst& tm = m.insts[m.blocks[D].term];
        if (tm.op != Op::CondBranch || !tm.args[0])
            continue;
        const BlockId T = cbranch_taken(tm.imm);
        const BlockId F = cbranch_fall(tm.imm);
        if (T == F || !live_single_pred(T, D) || !live_single_pred(F, D))
            continue;
        bool inv = false;
        const ValueId c = peel_cond(tm.args[0], inv);
        if (!c || c >= m.insts.size())
            continue;
        DiamondInfo info;
        info.cond = c;
        bool ok = true;
        bool has_t = false, has_f = false;
        for (BlockId p : m.blocks[M].preds) {
            if (p >= nb || m.blocks[p].dead)
                continue;
            const bool on_t = dom.dom(T, p);
            const bool on_f = dom.dom(F, p);
            if (on_t == on_f) {
                ok = false;
                break;
            }
            const bool is_true = inv ? on_f : on_t;
            info.pred_is_true[p] = is_true;
            has_t |= is_true;
            has_f |= !is_true;
        }
        if (ok && has_t && has_f) {
            info.valid = true;
            diamonds[M] = std::move(info);
            any_diamond = true;
        }
    }

    auto strictly_dom_block = [&](ValueId v, BlockId M) -> bool {
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& vi = m.insts[v];
        if (hoisted(vi.op))
            return true;
        return vi.block != M && dom.dom(vi.block, M);
    };

    auto phi_arm = [&](ValueId pid, BlockId pr) -> ValueId {
        const auto& ex = m.insts[pid].extra;
        for (size_t k = 0; k + 1 < ex.size(); k += 2)
            if (ex[k + 1] == pr)
                return find(ex[k]);
        return 0;
    };

    // Precompute whether a diamond Phi `P` is used ONLY by correlated Select(c, ...) instructions (and does not
    // escape), so Transform 1 avoids hoisting a brand-new Phi from a distant block B != M when neither arm Phi would
    // die.
    const size_t ni_pre = m.insts.size();
    std::vector<uint8_t> phi_only_corr_sel;
    if (any_diamond) {
        phi_only_corr_sel.assign(ni_pre, 1);
        auto mark_other = [&](ValueId v) {
            v = find(v);
            if (v && v < ni_pre)
                phi_only_corr_sel[v] = 0;
        };
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            const IrBlock& B = m.blocks[b];
            for (ValueId pid : B.phis) {
                if ((m.insts[pid].flags & IF_Dead) || (pid < rep.size() && rep[pid]))
                    continue;
                for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2) {
                    const BlockId pr = m.insts[pid].extra[k + 1];
                    if (pr < nb && !m.blocks[pr].dead)
                        mark_other(m.insts[pid].extra[k]);
                }
            }
            for (ValueId id : B.body) {
                if ((m.insts[id].flags & IF_Dead) || (id < rep.size() && rep[id]))
                    continue;
                const IrInst& ins = m.insts[id];
                if (ins.op == Op::Select && ins.args[0]) {
                    bool sinv = false;
                    const ValueId sc = peel_cond(ins.args[0], sinv);
                    mark_other(ins.args[0]);
                    for (int k = 1; k <= 2; k++) {
                        const ValueId opnd = find(ins.args[k]);
                        if (!opnd || opnd >= ni_pre)
                            continue;
                        const IrInst& oi = m.insts[opnd];
                        if (!(oi.op == Op::Phi && oi.block < nb && diamonds[oi.block].valid &&
                              diamonds[oi.block].cond == sc))
                            phi_only_corr_sel[opnd] = 0;
                    }
                    continue;
                }
                for (ValueId a : ins.args)
                    mark_other(a);
                for (ValueId a : ins.extra)
                    mark_other(a);
            }
            if (B.term) {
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
    }

    // 3. Transform 1: Fold Select(c, a, b) when `c` is statically known at `B`, OR fuse Select(c, a, b) dominated
    //    by a `c`-diamond `M` (where at least one of a, b is a Phi at `M` and the other is a Phi at `M` or strictly
    //    dominates `M`) into a single (CSE'd) Phi at `M` (without hoisting new Phis from distant B != M unless an
    //    existing Phi is reused or at least one operand Phi becomes dead).
    for (BlockId B : m.rpo) {
        if (B >= nb || m.blocks[B].dead)
            continue;
        for (size_t idx = 0; idx < m.blocks[B].body.size(); idx++) {
            const ValueId id = m.blocks[B].body[idx];
            if (m.insts[id].flags & IF_Dead)
                continue;
            if (id < rep.size() && rep[id])
                continue;
            const IrInst ins = m.insts[id];
            if (ins.op != Op::Select || !ins.args[0] || !ins.args[1] || !ins.args[2])
                continue;
            bool inv = false;
            const ValueId c = peel_cond(ins.args[0], inv);
            const ValueId a = find(inv ? ins.args[2] : ins.args[1]);
            const ValueId b = find(inv ? ins.args[1] : ins.args[2]);
            if (!c || !a || !b)
                continue;
            bool truth = false;
            if (known_truth_at(B, c, truth)) {
                if (replace(id, truth ? a : b, K_select)) {
                    m.insts[id].flags |= IF_Dead;
                    changed++;
                }
                continue;
            }
            if (!any_diamond)
                continue;
            int32_t cur = int32_t(B);
            while (cur >= 0 && BlockId(cur) < nb) {
                const BlockId M = BlockId(cur);
                if (diamonds[M].valid && diamonds[M].cond == c) {
                    const bool a_phi = (m.insts[a].op == Op::Phi && m.insts[a].block == M);
                    const bool b_phi = (m.insts[b].op == Op::Phi && m.insts[b].block == M);
                    if ((a_phi || b_phi) && (a_phi || strictly_dom_block(a, M)) &&
                        (b_phi || strictly_dom_block(b, M))) {
                        const ValueId ref_phi = a_phi ? a : b;
                        std::vector<ValueId> extra;
                        extra.reserve(m.insts[ref_phi].extra.size());
                        bool arms_ok = true;
                        Scope min_scope = Scope::Global;
                        for (size_t k = 0; k + 1 < m.insts[ref_phi].extra.size(); k += 2) {
                            const BlockId pr = m.insts[ref_phi].extra[k + 1];
                            ValueId av = 0;
                            auto pit = diamonds[M].pred_is_true.find(pr);
                            if (pit == diamonds[M].pred_is_true.end()) {
                                av = find(m.insts[ref_phi].extra[k]);
                            } else if (pit->second) {
                                av = a_phi ? phi_arm(a, pr) : a;
                            } else {
                                av = b_phi ? phi_arm(b, pr) : b;
                            }
                            if (!av || m.insts[av].ty != ins.ty) {
                                arms_ok = false;
                                break;
                            }
                            if (m.insts[av].scope < min_scope)
                                min_scope = m.insts[av].scope;
                            extra.push_back(av);
                            extra.push_back(pr);
                        }
                        if (arms_ok && !extra.empty()) {
                            // Reuse an existing live Phi at M with identical live incoming arms.
                            ValueId reuse = 0;
                            for (ValueId q : m.blocks[M].phis) {
                                if ((m.insts[q].flags & IF_Dead) || (q < rep.size() && rep[q]))
                                    continue;
                                if (m.insts[q].ty != ins.ty)
                                    continue;
                                bool match = true;
                                for (size_t k = 0; k + 1 < extra.size(); k += 2) {
                                    const BlockId pr = extra[k + 1];
                                    if (pr >= nb || m.blocks[pr].dead)
                                        continue;
                                    if (phi_arm(q, pr) != extra[k]) {
                                        match = false;
                                        break;
                                    }
                                }
                                if (match) {
                                    reuse = q;
                                    break;
                                }
                            }
                            const bool kills_phi = (a_phi && a < ni_pre && phi_only_corr_sel[a]) ||
                                                   (b_phi && b < ni_pre && phi_only_corr_sel[b]);
                            if (!reuse && B != M && !kills_phi)
                                break;
                            if (!reuse) {
                                IrInst phi;
                                phi.op = Op::Phi;
                                phi.ty = ins.ty;
                                phi.scope = std::min(min_scope, m.insts[c].scope);
                                phi.extra = std::move(extra);
                                reuse = m.add(M, std::move(phi));
                                if (rep.size() < m.insts.size())
                                    rep.resize(m.insts.size(), 0);
                            }
                            if (replace(id, reuse, K_select)) {
                                m.insts[id].flags |= IF_Dead;
                                changed++;
                            }
                        }
                        break;
                    }
                }
                const int32_t nxt = dom.idom[M];
                if (nxt == cur)
                    break;
                cur = nxt;
            }
        }
    }

    // 4. Transform 2: Correlated half-observed Phi deduplication at each diamond merge `M`.
    //    If every live use of Phi `P` at `M` only observes `P` when `cond == side`, and another live Phi `Q` at `M`
    //    has identical arms on all `side`-predecessors of `M` (and strictly fewer Undefs on `!side`, or lower id),
    //    replace `P` with `Q`.
    if (any_diamond) {
        const size_t ni = m.insts.size();
        std::vector<std::vector<ValueId>> users(ni);
        std::vector<uint8_t> escaped(ni, 0);
        auto add_use = [&](ValueId opnd, ValueId u) {
            opnd = find(opnd);
            if (opnd && opnd < ni)
                users[opnd].push_back(u);
        };
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            const IrBlock& B = m.blocks[b];
            for (ValueId pid : B.phis) {
                if ((m.insts[pid].flags & IF_Dead) || (pid < rep.size() && rep[pid]))
                    continue;
                for (size_t k = 0; k + 1 < m.insts[pid].extra.size(); k += 2) {
                    const BlockId pr = m.insts[pid].extra[k + 1];
                    if (pr < nb && !m.blocks[pr].dead)
                        add_use(m.insts[pid].extra[k], pid);
                }
            }
            for (ValueId id : B.body) {
                if ((m.insts[id].flags & IF_Dead) || (id < rep.size() && rep[id]))
                    continue;
                const IrInst& ins = m.insts[id];
                for (ValueId a : ins.args)
                    add_use(a, id);
                for (ValueId a : ins.extra)
                    add_use(a, id);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args)
                    add_use(a, B.term);
                for (ValueId a : tm.extra)
                    add_use(a, B.term);
            }
        }
        auto mark_esc = [&](ValueId v) {
            v = find(v);
            if (v && v < ni)
                escaped[v] = 1;
        };
        for (const ShellReturnState& sr : m.shell_returns) {
            mark_esc(sr.exec);
            mark_esc(sr.scc);
            for (const auto& [r, v] : sr.regs)
                mark_esc(v);
        }
        for (const LockstepRegion& r : m.regions)
            mark_esc(r.live_var);
        for (const OutlinedFn& fn : m.outlined)
            for (ValueId rv : fn.ret_vals)
                mark_esc(rv);

        for (BlockId M : m.rpo) {
            if (M >= nb || m.blocks[M].dead || !diamonds[M].valid)
                continue;
            const ValueId c = diamonds[M].cond;
            const auto& pred_side = diamonds[M].pred_is_true;
            for (ValueId p : m.blocks[M].phis) {
                if ((m.insts[p].flags & IF_Dead) || (p < rep.size() && rep[p]) || escaped[p])
                    continue;
                if (users[p].empty())
                    continue;
                bool all_true = true, all_false = true;
                for (ValueId u : users[p]) {
                    if ((m.insts[u].flags & IF_Dead) || (u < rep.size() && rep[u]))
                        continue;
                    const IrInst& ui = m.insts[u];
                    if (ui.op == Op::Phi) {
                        for (size_t k = 0; k + 1 < ui.extra.size(); k += 2) {
                            const BlockId pr = ui.extra[k + 1];
                            if (pr >= nb || m.blocks[pr].dead)
                                continue;
                            if (find(ui.extra[k]) != p)
                                continue;
                            bool tr = false;
                            if (!known_truth_at(pr, c, tr)) {
                                all_true = all_false = false;
                                break;
                            }
                            if (tr)
                                all_false = false;
                            else
                                all_true = false;
                        }
                    } else {
                        bool tr = false;
                        if (known_truth_at(ui.block, c, tr)) {
                            if (tr)
                                all_false = false;
                            else
                                all_true = false;
                        } else if (ui.op == Op::Select && ui.args[0]) {
                            bool uinv = false;
                            const ValueId uc = peel_cond(ui.args[0], uinv);
                            const ValueId ut = find(uinv ? ui.args[2] : ui.args[1]);
                            const ValueId uf = find(uinv ? ui.args[1] : ui.args[2]);
                            if (uc == c && find(ui.args[0]) != p) {
                                if (ut == p && uf != p)
                                    all_false = false;
                                else if (uf == p && ut != p)
                                    all_true = false;
                                else
                                    all_true = all_false = false;
                            } else {
                                all_true = all_false = false;
                            }
                        } else {
                            all_true = all_false = false;
                        }
                    }
                    if (!all_true && !all_false)
                        break;
                }
                if (!all_true && !all_false)
                    continue;
                const bool want_side = all_true;
                auto count_other_undefs = [&](ValueId pid) -> uint32_t {
                    uint32_t ucnt = 0;
                    for (const auto& [pr, side] : pred_side) {
                        if (side != want_side) {
                            const ValueId av = phi_arm(pid, pr);
                            if (av && m.insts[av].op == Op::Undef)
                                ucnt++;
                        }
                    }
                    return ucnt;
                };
                const uint32_t p_undefs = count_other_undefs(p);
                ValueId best_q = 0;
                uint32_t best_undefs = p_undefs;
                for (ValueId q : m.blocks[M].phis) {
                    if (q == p || (m.insts[q].flags & IF_Dead) || (q < rep.size() && rep[q]))
                        continue;
                    if (m.insts[q].ty != m.insts[p].ty)
                        continue;
                    bool same_on_side = true;
                    for (const auto& [pr, side] : pred_side) {
                        if (side == want_side && phi_arm(q, pr) != phi_arm(p, pr)) {
                            same_on_side = false;
                            break;
                        }
                    }
                    if (!same_on_side)
                        continue;
                    const uint32_t qu = count_other_undefs(q);
                    if (qu > p_undefs || (qu == p_undefs && q > p))
                        continue;
                    if (!best_q || qu < best_undefs || (qu == best_undefs && q < best_q)) {
                        best_q = q;
                        best_undefs = qu;
                    }
                }
                if (best_q && replace(p, best_q, K_phi)) {
                    m.insts[p].flags |= IF_Dead;
                    changed++;
                }
            }
        }
    }

    return changed;
}

uint32_t Folder::fold_select_ladder_over_sbuf_loads(const DomInfo& dom, std::unordered_set<ValueId>& folded_sbufs) {
    // Collapse synchronized multi-lane Op::Select ladders over pre-loaded multi-dword Op::SBufferLoads from the same
    // read-only descriptor into one offset Op::Select ladder + one Op::SBufferLoad in B. On RDNA2 (106 SGPRs) the
    // compiler often hoists 7-8 scalar dwordx4 loads (28-32 live words) above a loop and muxes them inside the loop;
    // on Blackwell SM120 (63 URs) those 32 live words overflow URs directly into VGPRs.
    if ((m.passes_run & Pass_Lockstep) || (m.low_families & Low_Buf))
        return 0;
    const size_t nb = m.blocks.size();
    if (nb == 0 || m.rpo.empty())
        return 0;

    auto is_mem_hazard = [](Op op) -> bool {
        switch (op) {
        case Op::BufStore:
        case Op::BufStoreFmt:
        case Op::BufAtomic:
        case Op::GlobalStore:
        case Op::GlobalAtomic:
        case Op::ImgStore:
        case Op::ImgAtomic:
        case Op::Barrier:
        case Op::SendMsg:
        case Op::Call:
            return true;
        default:
            return false;
        }
    };

    // Per-block hazard flags and module-wide live use counts (excluding dead/replaced ops).
    std::vector<uint8_t> blk_has_hazard(nb, 0);
    const size_t ni_init = m.insts.size();
    std::vector<uint32_t> total_uses(ni_init, 0);
    auto bump_use = [&](ValueId v) {
        v = find(v);
        if (v && v < ni_init)
            total_uses[v]++;
    };
    for (BlockId b : m.rpo) {
        if (b >= nb || m.blocks[b].dead)
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId id : B.phis) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (id < rep.size() && rep[id]))
                continue;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                bump_use(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (id < rep.size() && rep[id]))
                continue;
            if (is_mem_hazard(ins.op))
                blk_has_hazard[b] = 1;
            for (ValueId a : ins.args)
                bump_use(a);
            for (ValueId a : ins.extra)
                bump_use(a);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                bump_use(a);
            for (ValueId a : tm.extra)
                bump_use(a);
        }
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        bump_use(sr.exec);
        bump_use(sr.scc);
        for (const auto& [r, v] : sr.regs)
            bump_use(v);
    }
    for (const LockstepRegion& r : m.regions)
        bump_use(r.live_var);
    for (const OutlinedFn& fn : m.outlined)
        for (ValueId rv : fn.ret_vals)
            bump_use(rv);

    struct SbufDescKey {
        bool is_ubo = false;
        ValueId ubo_arg = 0;
        uint64_t ubo_imm = 0;
        ValueId w[4] = {};
        uint8_t sub = 0;
        uint64_t imm = 0;
        uint16_t flags_mask = 0;
        bool operator==(const SbufDescKey& o) const = default;
    };

    auto make_desc_key = [&](ValueId sid, SbufDescKey& out) -> bool {
        if (!sid || sid >= m.insts.size())
            return false;
        const IrInst& si = m.insts[sid];
        if ((si.flags & IF_Dead) || si.op != Op::SBufferLoad || si.sub < 2 || si.sub > 4 || si.extra.size() != 1)
            return false;
        if ((si.flags & IF_Glc) || (si.imm & 1ull) != 0)
            return false;
        out = SbufDescKey{};
        out.sub = si.sub;
        out.imm = si.imm;
        out.flags_mask = uint16_t(si.flags & (IF_RangeDirect | IF_StorageSlot | IF_Glc));
        ValueId ws[4];
        for (int k = 0; k < 4; k++)
            ws[k] = find(si.args[k]);
        // Match either identical descriptor ValueIds or identical UboLoad(root_arg, imm) origins.
        ValueId ubo_id = 0;
        bool all_ubo_ext = true;
        for (int k = 0; k < 4; k++) {
            const ValueId wk = ws[k];
            if (!wk || wk >= m.insts.size() || m.insts[wk].op != Op::Extract || m.insts[wk].sub != uint8_t(k)) {
                all_ubo_ext = false;
                break;
            }
            const ValueId src = find(m.insts[wk].args[0]);
            if (!src || src >= m.insts.size() || m.insts[src].op != Op::UboLoad || m.insts[src].sub < 4) {
                all_ubo_ext = false;
                break;
            }
            if (k == 0)
                ubo_id = src;
            else if (src != ubo_id) {
                all_ubo_ext = false;
                break;
            }
        }
        if (all_ubo_ext && ubo_id) {
            out.is_ubo = true;
            out.ubo_arg = find(m.insts[ubo_id].args[0]);
            out.ubo_imm = m.insts[ubo_id].imm;
        } else {
            for (int k = 0; k < 4; k++)
                out.w[k] = ws[k];
        }
        return true;
    };

    auto match_sbuf_extract = [&](ValueId v, BlockId B, ValueId& out_sbuf, uint8_t& out_lane,
                                  SbufDescKey& out_key) -> bool {
        v = find(v);
        if (!v || v >= m.insts.size())
            return false;
        const IrInst& vi = m.insts[v];
        if ((vi.flags & IF_Dead) || vi.op != Op::Extract || vi.ty != Ty::U32 || !vi.args[0])
            return false;
        const ValueId s = find(vi.args[0]);
        if (!make_desc_key(s, out_key))
            return false;
        const BlockId sb = m.insts[s].block;
        if (sb >= nb || sb == B || !dom.dom(sb, B))
            return false;
        if (vi.sub >= out_key.sub)
            return false;
        out_sbuf = s;
        out_lane = vi.sub;
        return true;
    };

    auto hazard_free_to = [&](ValueId sid, BlockId B, size_t insert_pos) -> bool {
        const BlockId sb = m.insts[sid].block;
        // 1. No hazard in sb after sid.
        if (blk_has_hazard[sb]) {
            const auto& sbody = m.blocks[sb].body;
            bool past = false;
            for (ValueId id : sbody) {
                if (id == sid) {
                    past = true;
                    continue;
                }
                if (past && !(m.insts[id].flags & IF_Dead) && is_mem_hazard(m.insts[id].op))
                    return false;
            }
        }
        // 2. No hazard in B before insert_pos.
        if (blk_has_hazard[B]) {
            const auto& bbody = m.blocks[B].body;
            for (size_t i = 0; i < insert_pos && i < bbody.size(); i++) {
                const ValueId id = bbody[i];
                if (!(m.insts[id].flags & IF_Dead) && is_mem_hazard(m.insts[id].op))
                    return false;
            }
        }
        // 3. Backward BFS from B.preds stopping at sb: any visited intermediate block (including B itself if B is in
        //    a loop!) must have no memory hazard.
        std::vector<uint8_t> vis(nb, 0);
        std::vector<BlockId> wl;
        for (BlockId p : m.blocks[B].preds) {
            if (p < nb && !m.blocks[p].dead && p != sb && !vis[p]) {
                vis[p] = 1;
                wl.push_back(p);
            }
        }
        for (size_t qi = 0; qi < wl.size(); qi++) {
            const BlockId x = wl[qi];
            if (blk_has_hazard[x])
                return false;
            for (BlockId p : m.blocks[x].preds) {
                if (p < nb && !m.blocks[p].dead && p != sb && !vis[p]) {
                    vis[p] = 1;
                    wl.push_back(p);
                }
            }
        }
        return true;
    };

    struct Step {
        ValueId cond = 0;
        bool true_is_step = false;
        ValueId s_step = 0;
        bool operator==(const Step& o) const = default;
    };
    struct LaneLadder {
        ValueId root = 0;
        size_t root_pos = 0;
        uint8_t lane = 0;
        SbufDescKey key;
        ValueId s_base = 0;
        std::vector<Step> steps; // innermost -> outermost
    };

    auto decompose_off = [&](ValueId off, ValueId& base, uint32_t& k, uint8_t& kind) -> bool {
        // kind: 1 = IOr, 2 = IAdd (or Extract.0(IAddCarry))
        off = find(off);
        if (!off || off >= m.insts.size())
            return false;
        const IrInst& oi = m.insts[off];
        if (oi.op == Op::IOr || oi.op == Op::IAdd) {
            uint32_t c = 0;
            if (k32(find(oi.args[1]), c)) {
                base = find(oi.args[0]);
                k = c;
                kind = (oi.op == Op::IOr) ? 1u : 2u;
                return true;
            }
            if (k32(find(oi.args[0]), c)) {
                base = find(oi.args[1]);
                k = c;
                kind = (oi.op == Op::IOr) ? 1u : 2u;
                return true;
            }
        } else if (oi.op == Op::Extract && oi.sub == 0 && oi.args[0]) {
            const ValueId src = find(oi.args[0]);
            if (src && src < m.insts.size() && m.insts[src].op == Op::IAddCarry) {
                const IrInst& ac = m.insts[src];
                uint32_t c = 0;
                if (k32(find(ac.args[1]), c)) {
                    base = find(ac.args[0]);
                    k = c;
                    kind = 2u;
                    return true;
                }
                if (k32(find(ac.args[0]), c)) {
                    base = find(ac.args[1]);
                    k = c;
                    kind = 2u;
                    return true;
                }
            }
        }
        return false;
    };

    uint32_t folded_groups = 0;
    for (BlockId B : m.rpo) {
        if (B >= nb || m.blocks[B].dead)
            continue;
        const size_t body_sz = m.blocks[B].body.size();
        if (body_sz < 6)
            continue;

        // Map body ValueId -> position in B.body and count in-block Select value-operand uses.
        std::unordered_map<ValueId, size_t> pos_in_b;
        pos_in_b.reserve(body_sz * 2);
        std::unordered_map<ValueId, uint32_t> sel_in_b_uses;
        for (size_t idx = 0; idx < body_sz; idx++) {
            const ValueId id = m.blocks[B].body[idx];
            pos_in_b[id] = idx;
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || (id < rep.size() && rep[id]))
                continue;
            if (ins.op == Op::Select && ins.ty == Ty::U32) {
                sel_in_b_uses[find(ins.args[1])]++;
                sel_in_b_uses[find(ins.args[2])]++;
            }
        }

        // Extract every candidate single-lane ladder ending at a root Select in B.
        std::vector<LaneLadder> ladders;
        for (size_t idx = 0; idx < body_sz; idx++) {
            const ValueId rid = m.blocks[B].body[idx];
            const IrInst& rins = m.insts[rid];
            if ((rins.flags & IF_Dead) || (rid < rep.size() && rep[rid]))
                continue;
            if (rins.op != Op::Select || rins.ty != Ty::U32 || !rins.args[0])
                continue;
            if (sel_in_b_uses[rid] != 0)
                continue;

            LaneLadder lad;
            lad.root = rid;
            lad.root_pos = idx;
            ValueId cur = rid;
            bool ok = false;
            bool have_lane = false;
            for (int depth = 0; depth < 32; depth++) {
                const IrInst& ci = m.insts[cur];
                if ((ci.flags & IF_Dead) || ci.op != Op::Select || ci.ty != Ty::U32 || !ci.args[0])
                    break;
                const ValueId cond = find(ci.args[0]);
                const ValueId t = find(ci.args[1]);
                const ValueId f = find(ci.args[2]);

                ValueId st = 0, sf = 0;
                uint8_t lt = 0, lf = 0;
                SbufDescKey kt, kf;
                const bool t_is_sbuf = match_sbuf_extract(t, B, st, lt, kt);
                const bool f_is_sbuf = match_sbuf_extract(f, B, sf, lf, kf);

                if (t_is_sbuf && f_is_sbuf) {
                    if (lt != lf || !(kt == kf))
                        break;
                    if (have_lane && (lt != lad.lane || !(kt == lad.key)))
                        break;
                    lad.lane = lt;
                    lad.key = kt;
                    lad.s_base = sf;
                    lad.steps.push_back({cond, true, st});
                    ok = true;
                    break;
                }
                if (t_is_sbuf && !f_is_sbuf) {
                    if (have_lane && (lt != lad.lane || !(kt == lad.key)))
                        break;
                    if (f >= ni_init || total_uses[f] != 1 || m.insts[f].block != B || m.insts[f].op != Op::Select)
                        break;
                    if (!have_lane) {
                        lad.lane = lt;
                        lad.key = kt;
                        have_lane = true;
                    }
                    lad.steps.push_back({cond, true, st});
                    cur = f;
                    continue;
                }
                if (f_is_sbuf && !t_is_sbuf) {
                    if (have_lane && (lf != lad.lane || !(kf == lad.key)))
                        break;
                    if (t >= ni_init || total_uses[t] != 1 || m.insts[t].block != B || m.insts[t].op != Op::Select)
                        break;
                    if (!have_lane) {
                        lad.lane = lf;
                        lad.key = kf;
                        have_lane = true;
                    }
                    lad.steps.push_back({cond, false, sf});
                    cur = t;
                    continue;
                }
                break;
            }
            if (!ok || lad.steps.size() < 2)
                continue;
            std::reverse(lad.steps.begin(), lad.steps.end());
            ladders.push_back(std::move(lad));
        }
        if (ladders.size() < 2)
            continue;

        // Group synchronized lane ladders (exact same key, s_base, and step sequence) with >= 2 distinct lanes.
        std::vector<uint8_t> grouped(ladders.size(), 0);
        struct Insertion {
            size_t pos = 0;
            std::vector<ValueId> ops;
        };
        std::vector<Insertion> insertions;

        for (size_t i = 0; i < ladders.size(); i++) {
            if (grouped[i])
                continue;
            std::vector<size_t> grp = {i};
            uint32_t lane_mask = 1u << ladders[i].lane;
            size_t min_root_pos = ladders[i].root_pos;
            for (size_t j = i + 1; j < ladders.size(); j++) {
                if (grouped[j])
                    continue;
                if (ladders[j].key == ladders[i].key && ladders[j].s_base == ladders[i].s_base &&
                    ladders[j].steps == ladders[i].steps) {
                    grouped[j] = 1;
                    grp.push_back(j);
                    lane_mask |= 1u << ladders[j].lane;
                    if (ladders[j].root_pos < min_root_pos)
                        min_root_pos = ladders[j].root_pos;
                }
            }
            grouped[i] = 1;
            if (std::popcount(lane_mask) < 2)
                continue;

            const LaneLadder& ref = ladders[i];

            // Verify all in-block step conditions precede min_root_pos.
            bool cond_order_ok = true;
            for (const Step& st : ref.steps) {
                if (m.insts[st.cond].block == B) {
                    auto it = pos_in_b.find(st.cond);
                    if (it == pos_in_b.end() || it->second >= min_root_pos) {
                        cond_order_ok = false;
                        break;
                    }
                }
            }
            if (!cond_order_ok)
                continue;

            // Verify zero memory hazards between every contributing SBufferLoad and min_root_pos in B.
            bool safe = hazard_free_to(ref.s_base, B, min_root_pos);
            if (safe) {
                std::unordered_set<ValueId> checked = {ref.s_base};
                for (const Step& st : ref.steps) {
                    if (checked.insert(st.s_step).second && !hazard_free_to(st.s_step, B, min_root_pos)) {
                        safe = false;
                        break;
                    }
                }
            }
            if (!safe)
                continue;

            // Collect offsets and attempt exact common-base factoring (IOr / IAdd / zero-carry mixed IOr+IAdd).
            const size_t nsteps = ref.steps.size();
            std::vector<ValueId> offs(nsteps + 1);
            offs[0] = find(m.insts[ref.s_base].extra[0]);
            for (size_t s = 0; s < nsteps; s++)
                offs[s + 1] = find(m.insts[ref.steps[s].s_step].extra[0]);

            ValueId factor_base = 0;
            Op factor_op = Op::Nop;
            std::vector<uint32_t> factor_ks(nsteps + 1, 0);
            {
                ValueId cand_base = 0;
                bool any_or = false, any_add = false;
                bool all_match = true;
                for (size_t k = 0; k < offs.size(); k++) {
                    ValueId b0 = 0;
                    uint32_t ck = 0;
                    uint8_t kd = 0;
                    if (decompose_off(offs[k], b0, ck, kd)) {
                        if (!cand_base)
                            cand_base = b0;
                        else if (cand_base != b0) {
                            all_match = false;
                            break;
                        }
                        factor_ks[k] = ck;
                        if (kd == 1u)
                            any_or = true;
                        else
                            any_add = true;
                    } else {
                        // Allow offs[k] == cand_base (constant offset 0) once cand_base is known.
                        all_match = false;
                        break;
                    }
                }
                // Retry allowing exact base (offset 0) if the first pass found a candidate base.
                if (!all_match && cand_base) {
                    all_match = true;
                    any_or = any_add = false;
                    for (size_t k = 0; k < offs.size(); k++) {
                        if (offs[k] == cand_base) {
                            factor_ks[k] = 0;
                            continue;
                        }
                        ValueId b0 = 0;
                        uint32_t ck = 0;
                        uint8_t kd = 0;
                        if (decompose_off(offs[k], b0, ck, kd) && b0 == cand_base) {
                            factor_ks[k] = ck;
                            if (kd == 1u)
                                any_or = true;
                            else
                                any_add = true;
                        } else {
                            all_match = false;
                            break;
                        }
                    }
                }
                if (all_match && cand_base && cand_base < m.insts.size() &&
                    (m.insts[cand_base].block == 0 || dom.dom(m.insts[cand_base].block, B))) {
                    if (any_or && !any_add) {
                        factor_base = cand_base;
                        factor_op = Op::IOr;
                    } else if (any_add && !any_or) {
                        factor_base = cand_base;
                        factor_op = Op::IAdd;
                    } else if (any_or && any_add) {
                        const KnownBits32 kb = eval_known_bits(cand_base);
                        bool no_carry = true;
                        for (uint32_t ck : factor_ks) {
                            if ((kb.zero & ck) != ck) {
                                no_carry = false;
                                break;
                            }
                        }
                        if (no_carry) {
                            factor_base = cand_base;
                            factor_op = Op::IOr;
                        }
                    }
                }
            }

            // Emit the offset Select ladder + optional base recombine + one SBufferLoad + Extracts.
            const uint32_t orig_pc = m.insts[ref.root].orig_pc;
            const Scope root_scope = m.insts[ref.root].scope;
            auto meet = [&](Scope a, Scope b) -> Scope { return uint8_t(a) < uint8_t(b) ? a : b; };
            auto push_b = [&](IrInst ins) -> ValueId {
                ins.block = B;
                ins.orig_pc = orig_pc;
                const ValueId nid = ValueId(m.insts.size());
                m.insts.push_back(std::move(ins));
                return nid;
            };

            std::vector<ValueId> new_ops;
            new_ops.reserve(nsteps + 6);

            ValueId cur_off = factor_base ? m.c32(factor_ks[0], Ty::U32) : offs[0];
            for (size_t s = 0; s < nsteps; s++) {
                const ValueId step_v = factor_base ? m.c32(factor_ks[s + 1], Ty::U32) : offs[s + 1];
                const ValueId cnd = ref.steps[s].cond;
                const ValueId tv = ref.steps[s].true_is_step ? step_v : cur_off;
                const ValueId fv = ref.steps[s].true_is_step ? cur_off : step_v;
                IrInst sel;
                sel.op = Op::Select;
                sel.ty = Ty::U32;
                sel.args[0] = cnd;
                sel.args[1] = tv;
                sel.args[2] = fv;
                sel.scope = meet(m.insts[cnd].scope, meet(m.insts[tv].scope, m.insts[fv].scope));
                cur_off = push_b(std::move(sel));
                new_ops.push_back(cur_off);
            }
            if (factor_base) {
                IrInst comb;
                comb.op = factor_op;
                comb.ty = Ty::U32;
                comb.args[0] = factor_base;
                comb.args[1] = cur_off;
                comb.scope = meet(m.insts[factor_base].scope, m.insts[cur_off].scope);
                cur_off = push_b(std::move(comb));
                new_ops.push_back(cur_off);
            }

            // Copy descriptor, flags, sub, nresults, imm, and mem_origins from ref.s_base.
            const IrInst base_copy = m.insts[ref.s_base];
            IrInst ld;
            ld.op = Op::SBufferLoad;
            ld.ty = Ty::Tuple;
            ld.sub = base_copy.sub;
            ld.nresults = base_copy.nresults;
            ld.flags = uint16_t(base_copy.flags & ~IF_Dead);
            ld.imm = base_copy.imm;
            Scope ld_sc = m.insts[cur_off].scope;
            for (int k = 0; k < 4; k++) {
                ld.args[k] = find(base_copy.args[k]);
                ld_sc = meet(ld_sc, m.insts[ld.args[k]].scope);
            }
            ld.scope = (m.passes_run & Pass_Uniformity) ? meet(ld_sc, root_scope) : ld_sc;
            ld.extra = {cur_off};
            const ValueId ld_id = push_b(std::move(ld));
            if (auto mo = m.mem_origins.find(ref.s_base); mo != m.mem_origins.end())
                m.mem_origins[ld_id] = mo->second;
            new_ops.push_back(ld_id);

            ValueId lane_ext[4] = {};
            for (size_t gi : grp) {
                const uint8_t ln = ladders[gi].lane;
                if (!lane_ext[ln]) {
                    IrInst ex;
                    ex.op = Op::Extract;
                    ex.ty = Ty::U32;
                    ex.sub = ln;
                    ex.args[0] = ld_id;
                    ex.scope = m.insts[ld_id].scope;
                    lane_ext[ln] = push_b(std::move(ex));
                    new_ops.push_back(lane_ext[ln]);
                }
                replace(ladders[gi].root, lane_ext[ln], K_select);
                m.insts[ladders[gi].root].flags |= IF_Dead;
            }

            insertions.push_back({min_root_pos, std::move(new_ops)});
            folded_sbufs.insert(ref.s_base);
            for (const Step& st : ref.steps)
                folded_sbufs.insert(st.s_step);
            folded_groups++;
        }

        if (!insertions.empty()) {
            std::sort(insertions.begin(), insertions.end(),
                      [](const Insertion& a, const Insertion& b) { return a.pos < b.pos; });
            std::vector<ValueId> rebuilt;
            rebuilt.reserve(body_sz + insertions.size() * 12);
            size_t ins_i = 0;
            for (size_t idx = 0; idx < body_sz; idx++) {
                while (ins_i < insertions.size() && insertions[ins_i].pos == idx) {
                    rebuilt.insert(rebuilt.end(), insertions[ins_i].ops.begin(), insertions[ins_i].ops.end());
                    ins_i++;
                }
                rebuilt.push_back(m.blocks[B].body[idx]);
            }
            while (ins_i < insertions.size()) {
                rebuilt.insert(rebuilt.end(), insertions[ins_i].ops.begin(), insertions[ins_i].ops.end());
                ins_i++;
            }
            m.blocks[B].body = std::move(rebuilt);
        }
    }
    return folded_groups;
}

} // namespace xlat::ir::fold_detail
