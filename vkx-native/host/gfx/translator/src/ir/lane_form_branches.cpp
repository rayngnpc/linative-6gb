// Branch, loop-exit, and lifted-EXEC region checks for LaneForm (lane_form.h).
#include "ir_eval.h"
#include "lane_form.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>

namespace xlat::ir {

using lane::effect_exec;
using lane::has_effect;

bool LaneForm::block_masked_by_lifted(BlockId x, ValueId m, const std::vector<uint8_t>& in_r, BlockId exec_at) {
    if (x >= nb() || !m)
        return false;
    auto edge_cond = [&](BlockId p, BlockId dst) -> ValueId {
        if (p >= nb() || !ir.blocks[p].term)
            return 0;
        const IrInst& tm = I(ir.blocks[p].term);
        if (tm.op != Op::CondBranch || !(tm.flags & IF_ExecBranchLifted) || !tm.args[0])
            return 0;
        const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
        if (tk == fl)
            return 0;
        ValueId c = tm.args[0];
        while (c && I(c).op == Op::Copy)
            c = I(c).args[0];
        if (dst == tk)
            return c;
        if (dst == fl && c && I(c).op == Op::LNot)
            return I(c).args[0];
        return 0;
    };
    const BlockId at = exec_at != BlockId(~0u) ? exec_at : (masked_in_loop ? x : BlockId(~0u));
    BlockId cur = x;
    for (uint32_t step = 0; step < nb() && cur < nb(); step++) {
        if (cur >= in_r.size() || !in_r[cur])
            break;
        if (ir.blocks[cur].preds.size() == 1) {
            const BlockId p = ir.blocks[cur].preds[0];
            if (p < in_r.size() && in_r[p]) {
                if (const ValueId ec = edge_cond(p, cur); ec && masked_exec(ec, m, at))
                    return true;
            }
        }
        if (cur >= idom.size() || idom[cur] == ~0u || idom[cur] == cur)
            break;
        cur = idom[cur];
    }
    return false;
}

bool LaneForm::edge_masked_by_lifted(BlockId from, BlockId to, ValueId m, const std::vector<uint8_t>& in_r,
                                     BlockId exec_at) {
    if (from >= nb() || !m)
        return false;
    const BlockId at = exec_at != BlockId(~0u) ? exec_at : (masked_in_loop ? from : BlockId(~0u));
    if (block_masked_by_lifted(from, m, in_r, at))
        return true;
    if (from < in_r.size() && in_r[from] && ir.blocks[from].term) {
        const IrInst& tm = I(ir.blocks[from].term);
        if (tm.op == Op::CondBranch && (tm.flags & IF_ExecBranchLifted) && tm.args[0]) {
            const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
            if (tk != fl) {
                ValueId c = tm.args[0];
                while (c && I(c).op == Op::Copy)
                    c = I(c).args[0];
                ValueId ec = 0;
                if (to == tk)
                    ec = c;
                else if (to == fl && c && I(c).op == Op::LNot)
                    ec = I(c).args[0];
                if (ec && masked_exec(ec, m, at))
                    return true;
            }
        }
    }
    return false;
}

bool LaneForm::masked_to(ValueId v, ValueId vb, ValueId m, const std::vector<uint8_t>& in_r) {
    while (v && I(v).op == Op::Copy)
        v = I(v).args[0];
    while (vb && I(vb).op == Op::Copy)
        vb = I(vb).args[0];
    if (v == vb)
        return true;
    const IrInst& x = I(v);
    if (x.op == Op::Bitcast && vb) {
        if (I(vb).op == Op::Bitcast && I(x.args[0]).ty == I(I(vb).args[0]).ty)
            return masked_to(x.args[0], I(vb).args[0], m, in_r);
        if (I(x.args[0]).op == Op::Bitcast && I(I(x.args[0]).args[0]).ty == I(vb).ty)
            return masked_to(I(x.args[0]).args[0], vb, m, in_r);
    }
    if (x.op == Op::MaskLaneBit && vb && I(vb).op == Op::MaskLaneBit)
        return masked_to(x.args[0], I(vb).args[0], m, in_r);
    const BlockId exec_at = masked_in_loop ? x.block : BlockId(~0u);
    if (x.op == Op::MaskAndN2)
        return masked_exec(x.args[1], m, exec_at) && masked_to(x.args[0], vb, m, in_r);
    if (x.op == Op::MaskOr || x.op == Op::LOr) {
        if (masked_exec(x.args[1], m, exec_at) && masked_to(x.args[0], vb, m, in_r))
            return true;
        if (masked_exec(x.args[0], m, exec_at) && masked_to(x.args[1], vb, m, in_r))
            return true;
        return false;
    }
    if (x.op == Op::LAnd) {
        if (I(x.args[1]).op == Op::LNot && masked_exec(I(x.args[1]).args[0], m, exec_at) &&
            masked_to(x.args[0], vb, m, in_r))
            return true;
        if (I(x.args[0]).op == Op::LNot && masked_exec(I(x.args[0]).args[0], m, exec_at) &&
            masked_to(x.args[1], vb, m, in_r))
            return true;
        return false;
    }
    if (x.op != Op::LaneSelect && !(x.op == Op::Phi && in_r[x.block]))
        return false;
    const uint64_t key = uint64_t(v) << 32 | vb;
    uint8_t& st = masked_memo[key];
    if (st == W_BUSY)
        return true; // a cycle: taken as holding while in progress (provisional below)
    if (st)
        return st == W_YES;
    st = W_BUSY;
    const size_t mark = provisional.size();
    depth_++;
    bool r;
    if (x.op == Op::LaneSelect)
        r = masked_exec(x.args[0], m, masked_in_loop ? x.block : BlockId(~0u)) && masked_to(x.args[2], vb, m, in_r);
    else {
        bool any = false;
        r = true;
        for (size_t k = 0; r && k + 1 < x.extra.size(); k += 2) {
            const BlockId from = BlockId(x.extra[k + 1]);
            if (!from_region(from, in_r))
                continue; // an edge no path from the branch takes before its join
            any = true;
            if (edge_masked_by_lifted(from, x.block, m, in_r))
                continue; // no lane with !m can traverse this lifted edge
            r = masked_to(x.extra[k], vb, m, in_r);
        }
        r = r && any;
    }
    uint8_t& done = masked_memo[key];
    if (r) {
        done = W_YES;
        if (depth_ > 1) // nested in a query still in progress: holds only if that one does
            provisional.push_back({&masked_memo, key});
    } else { // false whatever was assumed; what was derived since this one started may rest on it
        for (size_t k = mark; k < provisional.size(); k++)
            provisional[k].first->erase(provisional[k].second);
        provisional.resize(mark);
        done = W_NO;
    }
    if (--depth_ == 0)
        provisional.clear(); // every query done: what holds holds
    return r;
}

// The branches whose condition differs between lanes, outermost first.
void LaneForm::branches() {
    presence.assign(nb(), 0);
    presence_by.assign(nb(), 0);
    presence_relied.clear();
    skip_guards.clear();
    // In half_mode, also recognize skip guards `CondBranch(pred, arm, join)` where every factor has cls <= C_H
    // and some positive MaskAny(m) is guaranteed true whenever `pred` is true (through LAnd union, LOr intersection,
    // and Phi intersection — S-4). Sentinel `{0}` represents TOP ("never true" / cycle induction hypothesis), the
    // identity element for LOr / Phi intersection.
    auto extract_conjunct_vote = [&](ValueId root) -> ValueId {
        if (!root || cls[root] > C_H)
            return 0;
        auto is_top = [](const std::vector<ValueId>& s) { return s.size() == 1 && s[0] == 0; };
        auto intersect = [&](const std::vector<ValueId>& a, const std::vector<ValueId>& b) -> std::vector<ValueId> {
            if (is_top(a))
                return b;
            if (is_top(b))
                return a;
            std::vector<ValueId> inter;
            for (ValueId av : a)
                if (std::find(b.begin(), b.end(), av) != b.end())
                    inter.push_back(av);
            return inter;
        };
        std::unordered_map<ValueId, std::vector<ValueId>> memo;
        std::unordered_set<ValueId> active_vis;
        std::function<std::vector<ValueId>(ValueId, int)> must_votes = [&](ValueId v,
                                                                           int depth) -> std::vector<ValueId> {
            if (!v || depth > 32 || cls[v] > C_H)
                return {};
            if (auto it = memo.find(v); it != memo.end())
                return it->second;
            if (!active_vis.insert(v).second)
                return {0}; // cycle induction hypothesis (identity for LOr/Phi intersection)
            const IrInst& x = I(v);
            std::vector<ValueId> out;
            if (x.op == Op::ConstBool && x.imm == 0) {
                out = {0}; // false is never true -> identity for LOr/Phi intersection
            } else if (x.op == Op::MaskAny && cls[x.args[0]] == C_V) {
                out.push_back(v);
            } else if (x.op == Op::LAnd) {
                auto a = must_votes(x.args[0], depth + 1);
                auto b = must_votes(x.args[1], depth + 1);
                if (is_top(a) || is_top(b)) {
                    out = {0};
                } else {
                    out = std::move(a);
                    for (ValueId bv : b)
                        if (std::find(out.begin(), out.end(), bv) == out.end())
                            out.push_back(bv);
                }
            } else if (x.op == Op::LOr) {
                out = intersect(must_votes(x.args[0], depth + 1), must_votes(x.args[1], depth + 1));
            } else if (x.op == Op::Phi && !x.extra.empty()) {
                out = {0};
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                    out = intersect(out, must_votes(x.extra[k], depth + 1));
                    if (out.empty())
                        break;
                }
            }
            active_vis.erase(v);
            // Do not cache provisional TOP results derived inside an active cycle.
            if (active_vis.empty() || !is_top(out))
                memo[v] = out;
            return out;
        };
        const auto vs = must_votes(root, 0);
        if (vs.empty() || is_top(vs))
            return 0;
        std::vector<uint32_t> rpo_idx(nb(), 0);
        for (uint32_t k = 0; k < ir.rpo.size(); k++)
            rpo_idx[ir.rpo[k]] = k;
        ValueId best = vs[0];
        for (size_t k = 1; k < vs.size(); k++)
            if (rpo_idx[I(vs[k]).block] >= rpo_idx[I(best).block])
                best = vs[k];
        return best;
    };
    // Order branches outer-to-inner: schedule each single-header lane-dependent loop exit at its header (before any
    // acyclic branch in that header, outer loops before inner loops) so the loop's narrowed presence[x] is visible to
    // branches inside the loop (e.g. a wave-uniform skip branch at the loop header).
    std::vector<uint32_t> rpo_pos(nb(), ~0u);
    for (uint32_t i = 0; i < ir.rpo.size(); i++)
        rpo_pos[ir.rpo[i]] = i;
    struct SchedBr {
        uint32_t hdr_pos;
        uint8_t is_acyclic;
        int32_t neg_rsize;
        uint32_t br_pos;
        BlockId b;
    };
    std::vector<SchedBr> sched;
    sched.reserve(ir.rpo.size());
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead || !B.term || I(B.term).op != Op::CondBranch)
            continue;
        const IrInst& br = I(B.term);
        if (!half_mode) {
            if (cls[br.args[0]] != C_V)
                continue;
        } else {
            if (cls[br.args[0]] < C_H)
                continue;
        }
        uint32_t hdr_pos = rpo_pos[b];
        uint8_t is_acyclic = 1;
        int32_t neg_rsize = 0;
        ValueId c = br.args[0];
        bool neg = false;
        if (I(c).op == Op::LNot) {
            neg = true;
            c = I(c).args[0];
        }
        if (I(c).op == Op::MaskAny) {
            const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
            const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
            uint32_t J = ipdom[b];
            if (J >= nb() && bare_return(none_s))
                J = none_s;
            if (J < nb() && none_s == J) {
                const std::vector<BlockId> r = region(any_s, J);
                std::vector<uint8_t> in_r(nb(), 0);
                for (BlockId x : r)
                    in_r[x] = 1;
                if (in_r[b]) {
                    BlockId header = BlockId(~0u);
                    int headers = 0;
                    for (BlockId x : r)
                        for (BlockId p : ir.blocks[x].preds)
                            if (p < nb() && !in_r[p] && x != header) {
                                header = x;
                                headers++;
                                break;
                            }
                    if (headers == 1 && header < nb() && rpo_pos[header] != ~0u) {
                        hdr_pos = rpo_pos[header];
                        is_acyclic = 0;
                        neg_rsize = -int32_t(r.size());
                    }
                }
            }
        }
        sched.push_back({hdr_pos, is_acyclic, neg_rsize, rpo_pos[b], b});
    }
    std::stable_sort(sched.begin(), sched.end(), [](const SchedBr& a, const SchedBr& b) {
        if (a.hdr_pos != b.hdr_pos)
            return a.hdr_pos < b.hdr_pos;
        if (a.is_acyclic != b.is_acyclic)
            return a.is_acyclic < b.is_acyclic;
        if (a.neg_rsize != b.neg_rsize)
            return a.neg_rsize < b.neg_rsize;
        return a.br_pos < b.br_pos;
    });
    std::vector<uint8_t> loop_exit_done(nb(), 0);
    for (const SchedBr& sb : sched) {
        const BlockId b = sb.b;
        if (loop_exit_done[b])
            continue;
        const IrBlock& B = ir.blocks[b];
        const IrInst& br = I(B.term);
        ValueId c = br.args[0];
        bool neg = false;
        bool compound = false;
        if (I(c).op == Op::LNot) {
            neg = true;
            c = I(c).args[0];
        }
        if (I(c).op != Op::MaskAny) {
            if (half_mode && !neg &&
                (I(br.args[0]).op == Op::LAnd || I(br.args[0]).op == Op::LOr || I(br.args[0]).op == Op::Phi)) {
                const ValueId cv = extract_conjunct_vote(br.args[0]);
                if (cv) {
                    c = cv;
                    compound = true;
                }
            }
            if (I(c).op != Op::MaskAny) {
                // In half_mode, a branch on a pure C_H value (same in all 32 lanes of a half) is half-uniform, and an
                // IF_ExecBranchLifted branch was already proven half-local and barrier/xchg/escape-free by
                // pass_exec_branch: classes() already marked its arms non_gu, and it sets no presence[].
                if (!half_mode || (cls[br.args[0]] == C_V && !(br.flags & IF_ExecBranchLifted)))
                    not_independent(B.term, "a branch on a value that differs between lanes");
                continue;
            }
        }
        const ValueId m = I(c).args[0];
        const ValueId p = presence[b];
        if (p && !compound) {
            if (within(m, p) && uniform_over(m, p)) {
                shown_uniform.insert(b);
                presence_relied.push_back({presence_by[b], B.term}); // in the two-halves form: half_form (HF-2)
                continue;                                            // the invocations present take it together
            }
        }
        // Tail-merged join presence: when presence[b] is 0 or coarser than an acyclic mask Phi E dominating b
        // (e.g. exec_phi = Phi(b1: m1, b2: m2) where every pred has presence[pred] or a MaskAny edge guard within its
        // incoming arm), every lane arriving at E's block (from whichever pred) has E's bit set, and on the console
        // every wave arriving at E's block has E nonzero. Record every relied vote in presence_relied for HF-2.
        if (!compound) {
            auto phi_ok_for_presence = [&](ValueId v) -> bool {
                if (half_mode)
                    return phi_by_wave(v);
                const IrInst& x = I(v);
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2)
                    if (dominates(x.block, BlockId(x.extra[k + 1])))
                        return false;
                return true;
            };
            auto edge_guard_vote = [&](BlockId pred, BlockId dst, ValueId& out_mask) -> ValueId {
                if (pred >= nb() || !ir.blocks[pred].term)
                    return 0;
                const IrInst& pbr = I(ir.blocks[pred].term);
                if (pbr.op != Op::CondBranch)
                    return 0;
                ValueId pc = pbr.args[0];
                bool pneg = false;
                if (I(pc).op == Op::LNot) {
                    pneg = true;
                    pc = I(pc).args[0];
                }
                if (I(pc).op != Op::MaskAny)
                    return 0;
                const BlockId p_any = pneg ? cbranch_fall(pbr.imm) : cbranch_taken(pbr.imm);
                const BlockId p_none = pneg ? cbranch_taken(pbr.imm) : cbranch_fall(pbr.imm);
                if (p_any != dst || p_any == p_none)
                    return 0;
                out_mask = I(pc).args[0];
                return pc;
            };
            auto present_at = [&](auto&& self, BlockId at, ValueId E, std::vector<ValueId>& relied, int depth) -> bool {
                if (!E || at >= nb() || depth > 4)
                    return false;
                if (presence[at] && within(presence[at], E)) {
                    relied.push_back(presence_by[at]);
                    return true;
                }
                const IrInst& ei = I(E);
                if (ei.op == Op::Copy)
                    return self(self, at, ei.args[0], relied, depth + 1);
                if (ei.op == Op::Phi && ei.ty == Ty::Mask && !ei.extra.empty() && dominates(ei.block, at) &&
                    phi_ok_for_presence(E)) {
                    for (size_t k = 0; k + 1 < ei.extra.size(); k += 2) {
                        const BlockId pred = BlockId(ei.extra[k + 1]);
                        const ValueId arm_v = ei.extra[k];
                        ValueId em = 0;
                        if (const ValueId ev = edge_guard_vote(pred, ei.block, em); ev && within(em, arm_v)) {
                            relied.push_back(ev);
                            continue;
                        }
                        if (!self(self, pred, arm_v, relied, depth + 1))
                            return false;
                    }
                    return true;
                }
                return false;
            };
            std::vector<ValueId> cand_phis;
            std::function<void(ValueId, int)> collect_phis = [&](ValueId v, int depth) {
                if (!v || depth > 6)
                    return;
                const IrInst& vi = I(v);
                if (vi.op == Op::Copy || vi.op == Op::MaskAndN2) {
                    collect_phis(vi.args[0], depth + 1);
                } else if (vi.op == Op::MaskAnd) {
                    collect_phis(vi.args[0], depth + 1);
                    collect_phis(vi.args[1], depth + 1);
                } else if (vi.op == Op::Phi && vi.ty == Ty::Mask && !vi.extra.empty() && dominates(vi.block, b) &&
                           phi_ok_for_presence(v)) {
                    if (std::find(cand_phis.begin(), cand_phis.end(), v) == cand_phis.end())
                        cand_phis.push_back(v);
                }
            };
            collect_phis(m, 0);
            bool matched_phi_pres = false;
            for (ValueId E : cand_phis) {
                std::vector<ValueId> relied;
                if (present_at(present_at, b, E, relied, 0) && within(m, E) && uniform_over(m, E)) {
                    shown_uniform.insert(b);
                    for (ValueId by : relied)
                        presence_relied.push_back({by, B.term});
                    matched_phi_pres = true;
                    break;
                }
            }
            if (matched_phi_pres)
                continue;
        }
        const BlockId any_s = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
        const BlockId none_s = neg ? cbranch_taken(br.imm) : cbranch_fall(br.imm);
        uint32_t J = ipdom[b];
        if (J >= nb() && bare_return(none_s))
            J = none_s; // if (!any(m)) return: the region is all the any side reaches, the lanes off it do nothing more
        if (J >= nb()) {
            if (!compound)
                not_independent(B.term, "a lane-dependent branch with no join");
            continue;
        }
        uint32_t eff_J = J;
        std::vector<BlockId> r;
        if (none_s != J) {
            // Allow an `if (m) { ... if (break) break; }` inside a proven lane-dependent loop: every path from any_s
            // either rejoins at none_s or exits to J through a proven shown_loops MaskAny(MaskAndN2(prev, clear)) exit
            // that only clears lanes within m (so any active lane skipping `b` cannot be exited by it on the console).
            bool early_exit_if = !compound && none_s < nb() && !ir.blocks[none_s].dead;
            std::vector<uint8_t> vis(nb(), 0);
            if (early_exit_if) {
                std::vector<BlockId> stk{any_s};
                while (!stk.empty() && early_exit_if) {
                    const BlockId x = stk.back();
                    stk.pop_back();
                    if (x == none_s || x == J)
                        continue;
                    if (x == b || x >= nb() || ir.blocks[x].dead) {
                        early_exit_if = false;
                        break;
                    }
                    if (vis[x])
                        continue;
                    vis[x] = 1;
                    r.push_back(x);
                    const IrBlock& X = ir.blocks[x];
                    if (X.succs.empty()) {
                        early_exit_if = false;
                        break;
                    }
                    for (BlockId s : X.succs) {
                        if (s == J) {
                            if (!shown_loops.count(x) || !X.term || I(X.term).op != Op::CondBranch) {
                                early_exit_if = false;
                                break;
                            }
                            ValueId xc = I(X.term).args[0];
                            if (I(xc).op == Op::LNot)
                                xc = I(xc).args[0];
                            if (I(xc).op != Op::MaskAny) {
                                early_exit_if = false;
                                break;
                            }
                            const ValueId xm = I(xc).args[0];
                            if (I(xm).op != Op::MaskAndN2 || !within(I(xm).args[1], m)) {
                                early_exit_if = false;
                                break;
                            }
                        } else if (s != none_s) {
                            stk.push_back(s);
                        }
                    }
                }
            }
            if (!early_exit_if || r.empty()) {
                if (!compound)
                    not_independent(B.term, "a lane-dependent branch whose skip side is not its join");
                continue;
            }
            eff_J = none_s;
        } else {
            r = region(any_s, J);
        }
        std::vector<uint8_t> in_r(nb(), 0);
        masked_memo.clear();
        for (BlockId x : r)
            in_r[x] = 1;
        if (eff_J == J && in_r[b]) {
            if (!compound)
                loop_exit(b, m, J, r, in_r, loop_exit_done);
            continue;
        }
        const size_t failures_before = failures.size();
        region_only = &in_r; // paths from b before eff_J: the edges into the region from it (from_region)
        region_from = b;
        for (BlockId x : r) {
            if (dominates(b, x)) { // a tail the region shares with a path not through b is entered without m's bit too
                presence[x] = m;
                presence_by[x] = c;
            }
            for (ValueId id : ir.blocks[x].body) {
                if (!live[id] || (I(id).flags & IF_Dead))
                    continue;
                const IrInst& i = I(id);
                ValueId e = 0;
                if (i.op == Op::LaneSelect)
                    e = i.args[0];
                else if (has_effect(i))
                    e = effect_exec(i);
                else
                    continue;
                if (!block_masked_by_lifted(x, m, in_r) && (!e || !masked_exec(e, m)))
                    not_independent(id, "a write in a lane-dependent branch under an exec wider than the branch's", b);
            }
        }
        const size_t failures_after_writes = failures.size();
        ValueId vb_pred = b;
        for (ValueId pid : ir.blocks[eff_J].phis) {
            if (!live[pid] || (I(pid).flags & IF_Dead))
                continue;
            const IrInst& ph = I(pid);
            ValueId vb = 0;
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                if (ph.extra[k + 1] == vb_pred)
                    vb = ph.extra[k];
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                const BlockId from = BlockId(ph.extra[k + 1]);
                if (from >= nb() || !in_r[from])
                    continue;
                if (edge_masked_by_lifted(from, BlockId(eff_J), m, in_r))
                    continue;
                if (!vb || !masked_to(ph.extra[k], vb, m, in_r))
                    not_independent(pid, "a value changed where some lanes skipped it, read after", b);
            }
        }
        region_only = nullptr;
        if (failures.size() == failures_before)
            shown_branches.push_back({b, c, r});
        if (half_mode && eff_J == J && failures_after_writes == failures_before)
            skip_guards.push_back({b, c, m, r, J});
    }
}

// A write's exec keeps a lane whose bit of m is clear masked: within m (or what m is in a wave that takes the branch),
// or within the exec a loop carries round while its exit is m.
// An edge into a block of a lane-dependent branch's region that a path from the branch may take before its join: from
// the region, or from the branch (every edge, outside such a branch's checks).
bool LaneForm::from_region(BlockId from, const std::vector<uint8_t>& in_r) const {
    return !region_only || (from < in_r.size() && in_r[from]) || from == region_from;
}

bool LaneForm::masked_exec(ValueId e, ValueId m, BlockId at, int depth) {
    if (within_branch(e, m))
        return true;
    // Unwrap narrowing ops and Phis inside region_only (edge-filtered to edges from the region).
    if (region_only && depth < 16 && e) {
        const IrInst& x = I(e);
        if (x.op == Op::Copy || x.op == Op::MaskLaneBit || x.op == Op::MaskFromLane || x.op == Op::MaskAndN2) {
            if (masked_exec(x.args[0], m, at, depth + 1))
                return true;
        } else if (x.op == Op::MaskAnd || x.op == Op::LAnd) {
            if (masked_exec(x.args[0], m, at, depth + 1) || masked_exec(x.args[1], m, at, depth + 1))
                return true;
        } else if (x.op == Op::Phi && (*region_only)[x.block]) {
            bool any = false;
            bool ok = true;
            for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                if (!from_region(BlockId(x.extra[k + 1]), *region_only))
                    continue;
                if (!masked_exec(x.extra[k], m, at, depth + 1)) {
                    ok = false;
                    break;
                }
                any = true;
            }
            if (any && ok)
                return true;
        }
    }
    // the loop's exec, only for a write before the exit test in its round (a block no path from the test's stay side
    // reaches before the loop's header): after the test a lane that leaves this round still has the loop's bit (LF-3)
    if (!masked_loop_any_q && (at == BlockId(~0u) || at >= loop_after_exit.size() || loop_after_exit[at]))
        return false;
    for (ValueId q : loop_execs)
        if (within(e, q))
            return true;
    return false;
}

// A loop whose exit (block b, "any lane of m" staying in) differs between lanes: a lane leaves on the first iteration
// its bit of m is clear, where its console lane rides along masked until the wave leaves. Exact when
// - every exit edge from the loop to its join J is a lane-dependent "any lane of m_e" exit (none side == J, stay side
//   in the loop); when there are several exits to J, the loop has a single header and every exit narrows the loop's
//   exec monotonically (LF-2);
// - the loop has an exec: a Phi of the loop whose every value from inside the loop is within every exit's mask m_e
//   reachable along that back-edge, and every m_e lies within the loop's exec (LF-2: so a lane whose bit is clear at
//   any exit stays clear);
// - every write and lane-local effect in the loop is under an exec within the loop's exec (before exits) and within
//   every exit mask m_e whose stay side reaches that block before the loop's header (LF-3);
// - every value the loop leaves to what follows (direct out-values and Phis at J) is, round each iteration, a masked
//   write over a single Phi of the loop that every back-edge feeds with that value (or a masked write over it under
//   m_e), and for multi-exit loops every later exit reachable in the same round carries a value masked over the earlier
//   exit's value under m_e: a lane that left at any exit keeps its exit iteration's value while the wave goes round.
// Inside the loop a lane present computes what its console lane does (it has gone round as often), so the loop's values
// keep their classes (shown_loops).
void LaneForm::loop_exit(BlockId b, ValueId m, uint32_t J, const std::vector<BlockId>& r,
                         const std::vector<uint8_t>& in_r, std::vector<uint8_t>& loop_exit_done) {
    const size_t failures_before = failures.size();
    auto fail = [&](ValueId at, const char* why) { not_independent(at, why, b); };
    const ValueId cond = I(ir.blocks[b].term).args[0];
    const ValueId vote = I(cond).op == Op::LNot ? I(cond).args[0] : cond; // the exit's any lane on
    struct ExitInfo {
        BlockId blk;
        BlockId cond_blk; // == blk for direct CondBranch exits, or unique predecessor for exit-edge trampolines
        ValueId mask;
        ValueId vote;
        BlockId stay;
        bool is_uniform = false;
        std::vector<uint8_t> after;
    };
    BlockId header = BlockId(~0u);
    int headers = 0;
    for (BlockId x : r)
        for (BlockId p : ir.blocks[x].preds)
            if (p < nb() && !in_r[p] && p != b && x != header) {
                header = x;
                headers++;
                break;
            }
    auto extract_exit = [&](BlockId p, ExitInfo& out) -> bool {
        const IrBlock& P = ir.blocks[p];
        if (P.dead || !P.term)
            return false;
        // Support a direct CondBranch exit at p, or a single-predecessor exit-edge trampoline (pred -> p -> J where
        // p ends in an unconditional Branch to J, e.g. loop-counter fallthrough setting a post-loop copy before J).
        BlockId cb = p;
        BlockId exit_target = J;
        if (I(P.term).op == Op::Branch) {
            if (P.succs.size() != 1 || P.succs[0] != J || P.preds.size() != 1)
                return false;
            const BlockId pred = P.preds[0];
            if (pred >= nb() || !in_r[pred] || ir.blocks[pred].dead || !ir.blocks[pred].term ||
                I(ir.blocks[pred].term).op != Op::CondBranch)
                return false;
            cb = pred;
            exit_target = p;
        } else if (I(P.term).op != Op::CondBranch) {
            return false;
        }
        const IrInst& br = I(ir.blocks[cb].term);
        ValueId c = br.args[0];
        bool neg = false;
        if (I(c).op == Op::LNot) {
            neg = true;
            c = I(c).args[0];
        }
        uint32_t pj = ipdom[cb];
        const BlockId tk = cbranch_taken(br.imm), fl = cbranch_fall(br.imm);
        if (cb == p && I(c).op == Op::MaskAny) {
            const BlockId stay = neg ? fl : tk;
            const BlockId none = neg ? tk : fl;
            if (none != J || stay >= nb() || !in_r[stay])
                return false;
            if (pj >= nb() && bare_return(none))
                pj = none;
            if (pj != J)
                return false;
            out.blk = p;
            out.cond_blk = cb;
            out.mask = I(c).args[0];
            out.vote = c;
            out.stay = stay;
            out.is_uniform = false;
            return true;
        }
        // Wave-uniform exit (e.g. loop counter limit alongside lane-dependent MaskAny break exits):
        // every lane remaining in the loop on iteration k evaluates an iteration-uniform condition identically.
        // Note: on the first classify() pass, floor[x] inside the loop is raised to C_V before b enters shown_loops,
        // so we prove iteration-uniformity structurally (outside-loop cls <= C_W, pure ALU, and single-backedge
        // header Phis — never MaskAny/ReadFirstLane/LaneSelect/non-header Phis).
        auto is_iter_uniform = [&](ValueId root) -> bool {
            std::unordered_map<ValueId, uint8_t> memo; // 1 = visiting, 2 = yes, 3 = no
            std::function<bool(ValueId, int)> go = [&](ValueId v, int depth) -> bool {
                if (!v || depth > 24)
                    return false;
                const IrInst& x = I(v);
                if (x.block >= nb() || !in_r[x.block])
                    return v < cls.size() && cls[v] <= C_W;
                if (auto it = memo.find(v); it != memo.end())
                    return it->second != 3;
                memo[v] = 1;
                bool ok = false;
                switch (x.op) {
                case Op::Const32:
                case Op::Const64:
                case Op::ConstBool:
                case Op::MaskConst:
                case Op::Undef:
                case Op::MaskEntry:
                    ok = true;
                    break;
                case Op::Entry:
                    ok = entry_class(x) <= C_W;
                    break;
                case Op::Phi: {
                    if (x.block != header || x.extra.empty())
                        break;
                    ValueId back_v = 0;
                    bool bad = false;
                    for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                        const BlockId from = BlockId(x.extra[k + 1]);
                        if (from >= nb()) {
                            bad = true;
                            break;
                        }
                        if (!in_r[from]) {
                            if (x.extra[k] >= cls.size() || cls[x.extra[k]] > C_W) {
                                bad = true;
                                break;
                            }
                        } else {
                            if (back_v && back_v != x.extra[k]) {
                                bad = true;
                                break;
                            }
                            back_v = x.extra[k];
                        }
                    }
                    ok = !bad && back_v && go(back_v, depth + 1);
                    break;
                }
                case Op::Copy:
                case Op::Bitcast:
                case Op::Extract:
                    ok = go(x.args[0], depth + 1);
                    break;
                default: {
                    const bool pure_alu = (x.op >= Op::IAdd && x.op <= Op::ICmp16) ||
                                          (x.op >= Op::FAdd && x.op <= Op::CvtPkU8F32) ||
                                          (x.op >= Op::LNot && x.op <= Op::Select);
                    if (pure_alu) {
                        ok = true;
                        operands(x, [&](ValueId a, size_t) {
                            if (ok && !go(a, depth + 1))
                                ok = false;
                        });
                    }
                    break;
                }
                }
                memo[v] = ok ? 2 : 3;
                return ok;
            };
            return go(root, 0);
        };
        if (headers == 1 && is_iter_uniform(br.args[0])) {
            BlockId stay = BlockId(~0u);
            if (tk == exit_target && fl < nb() && in_r[fl]) {
                stay = fl;
            } else if (fl == exit_target && tk < nb() && in_r[tk]) {
                stay = tk;
            } else {
                return false;
            }
            if (pj >= nb() && bare_return(J))
                pj = J;
            if (pj != J)
                return false;
            // Prove no path inside r from header to a back-edge into header avoids cb.
            std::vector<uint8_t> vis(nb(), 0);
            std::vector<BlockId> stk;
            if (header != cb) {
                vis[header] = 1;
                stk.push_back(header);
            }
            while (!stk.empty()) {
                const BlockId x = stk.back();
                stk.pop_back();
                for (BlockId s : ir.blocks[x].succs) {
                    if (s == header)
                        return false; // back-edge bypasses cb
                    if (s == cb || s >= nb() || !in_r[s] || vis[s] || ir.blocks[s].dead)
                        continue;
                    vis[s] = 1;
                    stk.push_back(s);
                }
            }
            out.blk = p;
            out.cond_blk = cb;
            out.mask = 0;
            out.vote = 0;
            out.stay = stay;
            out.is_uniform = true;
            return true;
        }
        return false;
    };
    std::vector<ExitInfo> exits;
    bool all_exits_valid = true;
    {
        std::vector<uint8_t> seen_p(nb(), 0);
        for (BlockId p : ir.blocks[J].preds) {
            if (p >= nb() || !in_r[p] || seen_p[p])
                continue;
            seen_p[p] = 1;
            ExitInfo ei;
            if (extract_exit(p, ei))
                exits.push_back(std::move(ei));
            else
                all_exits_valid = false;
        }
    }
    // For each valid non-uniform exit, compute blocks in r reachable from e.stay without crossing header.
    auto compute_after = [&](const ExitInfo& ei, std::vector<uint8_t>& after) {
        after.assign(nb(), 0);
        if (ei.is_uniform || headers != 1 || ei.stay == header)
            return;
        std::vector<BlockId> stk{ei.stay};
        while (!stk.empty()) {
            const BlockId x = stk.back();
            stk.pop_back();
            if (x == header || x >= nb() || !in_r[x] || after[x] || ir.blocks[x].dead)
                continue;
            after[x] = 1;
            for (BlockId s : ir.blocks[x].succs)
                stk.push_back(s);
        }
    };
    for (ExitInfo& ei : exits)
        compute_after(ei, ei.after);
    // Verify every wave-uniform exit is strictly ordered with every other exit (either preceded by ej.after or
    // dominating ej.blk), so no lane-dependent branch can execute a uniform exit in one arm and another exit in the
    // other arm.
    for (size_t i = 0; all_exits_valid && i < exits.size(); i++) {
        if (!exits[i].is_uniform)
            continue;
        for (size_t j = 0; j < exits.size(); j++) {
            if (j == i)
                continue;
            const bool ordered = (!exits[j].is_uniform && exits[j].after[exits[i].cond_blk]) ||
                                 dominates(exits[i].cond_blk, exits[j].cond_blk) ||
                                 (exits[j].is_uniform && dominates(exits[j].cond_blk, exits[i].cond_blk));
            if (!ordered) {
                all_exits_valid = false;
                break;
            }
        }
    }
    const bool multi_exit = exits.size() > 1 && all_exits_valid && headers == 1;
    if (!all_exits_valid || (exits.size() > 1 && headers != 1))
        fail(ir.blocks[b].term, "a loop whose exit is lane-dependent, left another way too");
    if (multi_exit) {
        for (const ExitInfo& ei : exits) {
            loop_exit_done[ei.blk] = 1;
            loop_exit_done[ei.cond_blk] = 1;
        }
    }

    // Helper: v lies within target_mask along paths staying inside after_e (from exit_blk).
    auto within_after = [&](ValueId v, ValueId target_mask, const std::vector<uint8_t>& after_e, BlockId exit_blk) {
        const std::vector<uint8_t>* saved_ro = region_only;
        const BlockId saved_rf = region_from;
        region_only = &after_e;
        region_from = exit_blk;
        std::function<bool(ValueId, int)> go = [&](ValueId x, int depth) -> bool {
            if (within(x, target_mask))
                return true;
            if (depth >= 8 || !x)
                return false;
            const IrInst& xi = I(x);
            if (xi.op == Op::Copy || xi.op == Op::MaskLaneBit || xi.op == Op::MaskFromLane)
                return go(xi.args[0], depth + 1);
            if (xi.op == Op::MaskAnd || xi.op == Op::LAnd)
                return go(xi.args[0], depth + 1) || go(xi.args[1], depth + 1);
            if (xi.op == Op::MaskAndN2)
                return go(xi.args[0], depth + 1);
            if (xi.op == Op::Phi && xi.block < after_e.size() && after_e[xi.block]) {
                bool any = false;
                for (size_t k = 0; k + 1 < xi.extra.size(); k += 2) {
                    const BlockId pr = BlockId(xi.extra[k + 1]);
                    if (!from_region(pr, after_e))
                        continue;
                    if (!go(xi.extra[k], depth + 1))
                        return false;
                    any = true;
                }
                return any;
            }
            return false;
        };
        const bool ok = go(v, 0);
        region_only = saved_ro;
        region_from = saved_rf;
        return ok;
    };

    // the loop's execs
    loop_execs.clear();
    for (BlockId x : r)
        for (ValueId pid : ir.blocks[x].phis) {
            const IrInst& ph = I(pid);
            if (ph.ty != Ty::Mask && ph.ty != Ty::B1)
                continue;
            bool narrows = true, entered = false;
            for (size_t k = 0; narrows && k + 1 < ph.extra.size(); k += 2) {
                const BlockId from = BlockId(ph.extra[k + 1]);
                if (!in_r[from]) {
                    entered = true;
                    continue;
                }
                if (ph.extra[k] == pid) {
                    narrows = false;
                    break;
                }
                if (!multi_exit) {
                    narrows = within(ph.extra[k], m);
                } else {
                    bool any_exit_reaches = false;
                    for (const ExitInfo& ei : exits) {
                        if (ei.is_uniform)
                            continue;
                        if (ei.after[from] || from == ei.blk) {
                            any_exit_reaches = true;
                            if (!within_after(ph.extra[k], ei.mask, ei.after, ei.blk)) {
                                narrows = false;
                                break;
                            }
                        }
                    }
                    if (!any_exit_reaches)
                        narrows = false;
                }
            }
            // and every exit's mask within it (LF-2): then each round's exit mask lies within the loop's exec, which
            // lies within last round's exit mask, so a lane whose bit is clear stays clear
            bool exits_within = true;
            if (!multi_exit) {
                exits_within = within(m, pid);
            } else {
                for (const ExitInfo& ei : exits) {
                    if (ei.is_uniform)
                        continue;
                    if (!within(ei.mask, pid)) {
                        exits_within = false;
                        break;
                    }
                }
            }
            if (narrows && entered && exits_within)
                loop_execs.push_back(pid);
        }
    if (loop_execs.empty())
        fail(ir.blocks[b].term, "a loop whose exit is lane-dependent, its exit not shown within the loop's exec");
    masked_memo.clear();
    loop_exit_at = b;
    // the blocks of a round after its exit test: from the stay side to the header (the block entered from outside),
    // every block when the header is not one block
    loop_after_exit.assign(nb(), 1);
    if (headers == 1) {
        for (BlockId x : r)
            loop_after_exit[x] = 0;
        if (!multi_exit) {
            const IrInst& br = I(ir.blocks[b].term);
            const bool neg = I(br.args[0]).op == Op::LNot;
            const BlockId stay = neg ? cbranch_fall(br.imm) : cbranch_taken(br.imm);
            if (stay != header)
                for (BlockId x : region(stay, header))
                    loop_after_exit[x] = 1;
        } else {
            for (const ExitInfo& ei : exits)
                for (BlockId x : r)
                    if (ei.after[x])
                        loop_after_exit[x] = 1;
        }
    }
    // A lane present in the loop has the loop's exec bit where every invocation entering has it (the value entering
    // contains the presence outside, or is the launch mask) and the value from inside contains the exit mask (LF-4);
    // tighten an enclosing outer branch's presence, while keeping any inner branch's presence.
    // Check all candidates in loop_execs (pass_masks often clones a Mask Phi into a B1 Phi, or exec + saved mask both
    // track the loop's remaining lanes): any candidate passing LF-4 holds 1 for every lane present in the loop.
    ValueId q_present = 0;
    ValueId q_vote = vote;
    if (all_exits_valid) {
        auto try_q = [&](ValueId cand) -> bool {
            const IrInst& ph = I(cand);
            ValueId cand_vote = vote;
            for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                const BlockId from = BlockId(ph.extra[k + 1]);
                const ValueId v = ph.extra[k];
                if (in_r[from]) {
                    if (!multi_exit) {
                        if (v != cand && !within(m, v))
                            return false;
                    } else {
                        bool ok_back = (v == cand);
                        for (const ExitInfo& ei : exits) {
                            if (ei.is_uniform)
                                continue;
                            if (!ok_back && (from == ei.blk || dominates(ei.stay, from)) && within(ei.mask, v)) {
                                ok_back = true;
                                cand_vote = ei.vote;
                            }
                        }
                        if (!ok_back)
                            return false;
                    }
                } else if (!full_launch_mask(v) && !(presence[from] && within(presence[from], v)) &&
                           !(presence[ph.block] && within(presence[ph.block], v))) {
                    return false;
                }
            }
            q_present = cand;
            q_vote = cand_vote;
            return true;
        };
        for (int pass = 0; pass < 2 && !q_present; pass++) {
            for (ValueId cand : loop_execs) {
                if ((pass == 0) != (I(cand).ty == Ty::Mask))
                    continue;
                if (try_q(cand))
                    break;
            }
        }
    }
    auto write_ok_multi = [&](ValueId e, BlockId x) -> bool {
        if (!loop_after_exit[x]) {
            for (ValueId q : loop_execs)
                if (within(e, q) || block_masked_by_lifted(x, q, in_r, x))
                    return true;
            return false;
        }
        bool any_e = false;
        for (const ExitInfo& ei : exits) {
            if (ei.is_uniform || !ei.after[x])
                continue;
            any_e = true;
            const std::vector<uint8_t>* saved_ro = region_only;
            const BlockId saved_rf = region_from;
            region_only = &ei.after;
            region_from = ei.blk;
            const bool ok = block_masked_by_lifted(x, ei.mask, ei.after, BlockId(~0u)) ||
                            (e && masked_exec(e, ei.mask, BlockId(~0u)));
            region_only = saved_ro;
            region_from = saved_rf;
            if (!ok)
                return false;
        }
        if (!any_e)
            return false;
        return true;
    };
    for (BlockId x : r) {
        for (ValueId id : ir.blocks[x].body) {
            if (!live[id] || (I(id).flags & IF_Dead))
                continue;
            const IrInst& i = I(id);
            const ValueId e = i.op == Op::LaneSelect ? i.args[0] : has_effect(i) ? effect_exec(i) : 0;
            if (i.op == Op::LaneSelect || has_effect(i)) {
                const bool ok = multi_exit ? write_ok_multi(e, x)
                                           : (block_masked_by_lifted(x, m, in_r, x) || (e && masked_exec(e, m, x)));
                if (!ok)
                    fail(id, "a write in a loop whose exit is lane-dependent, under an exec wider than the loop's");
            }
        }
    }
    // what the loop leaves behind: each value defined in it and read outside it
    ensure_live_users();
    if (!multi_exit) {
        std::vector<ValueId> out_vals;
        auto check_def = [&](ValueId id) {
            if (!id || id >= live_users_cache.size() || live_users_cache[id].empty())
                return;
            const Op id_op = I(id).op;
            const bool skip_non_phi = (id_op == Op::Const32 || id_op == Op::Entry);
            for (ValueId uid : live_users_cache[id]) {
                const IrInst& u = I(uid);
                if (in_r[u.block])
                    continue;
                if (u.op == Op::Phi) {
                    for (size_t k = 0; k + 1 < u.extra.size(); k += 2) {
                        if (u.extra[k] == id && in_r[BlockId(u.extra[k + 1])]) {
                            out_vals.push_back(id);
                            return;
                        }
                    }
                } else if (!skip_non_phi) {
                    out_vals.push_back(id);
                    return;
                }
            }
        };
        for (BlockId x : r) {
            const IrBlock& B = ir.blocks[x];
            for (ValueId id : B.phis)
                check_def(id);
            for (ValueId id : B.body)
                check_def(id);
        }
        if (!in_r.empty() && in_r[0]) {
            for (ValueId id : ir.entry_values)
                if (I(id).block == 0)
                    check_def(id);
        }
        std::sort(out_vals.begin(), out_vals.end());
        out_vals.erase(std::unique(out_vals.begin(), out_vals.end()), out_vals.end());
        for (ValueId v : out_vals) {
            bool kept = false;
            for (BlockId x : r)
                for (ValueId pid : ir.blocks[x].phis) {
                    const IrInst& ph = I(pid);
                    ValueId back = 0;
                    for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                        if (in_r[BlockId(ph.extra[k + 1])])
                            back = back && back != ph.extra[k] ? ValueId(~0u) : ph.extra[k];
                    if (!kept && back && back != ValueId(~0u)) {
                        masked_in_loop = true;
                        const bool over = masked_to(v, pid, m, in_r);
                        masked_in_loop = false; // the back edge's chain: its round's exit mask only (LF-3)
                        masked_memo.clear();
                        kept = over && masked_to(back, v, m, in_r);
                        masked_memo.clear();
                    }
                }
            if (!kept)
                fail(v,
                     "a value a loop whose exit is lane-dependent leaves behind, its last iteration's on the console");
        }
    } else {
        // Multi-exit: check (1) every live Phi at J jointly across all exit edges, and (2) every direct out-value
        // defined in r and read outside r (excluding J's Phis already checked in (1)).
        auto masked_to_q = [&](ValueId v, ValueId lp) {
            masked_memo.clear();
            masked_loop_any_q = true;
            const bool ok = masked_to(v, lp, m, in_r);
            masked_loop_any_q = false;
            masked_memo.clear();
            return ok;
        };
        auto masked_to_exit = [&](ValueId v, ValueId base, const ExitInfo& ei) {
            masked_memo.clear();
            const std::vector<uint8_t>* saved_ro = region_only;
            const BlockId saved_rf = region_from;
            region_only = &ei.after;
            region_from = ei.blk;
            const bool ok = masked_to(v, base, ei.mask, ei.after);
            region_only = saved_ro;
            region_from = saved_rf;
            masked_memo.clear();
            return ok;
        };
        auto check_exit_tuple = [&](ValueId report_at, const std::vector<ValueId>& v_per_exit) {
            // If every exit carries the exact same value defined outside r, it is invariant across all exits.
            bool all_same_outside = !v_per_exit.empty() && v_per_exit[0] != 0 && !in_r[I(v_per_exit[0]).block];
            for (size_t i = 1; all_same_outside && i < v_per_exit.size(); i++)
                if (v_per_exit[i] != v_per_exit[0])
                    all_same_outside = false;
            if (all_same_outside)
                return;
            bool kept = false;
            for (BlockId x : r) {
                for (ValueId pid : ir.blocks[x].phis) {
                    if (kept)
                        break;
                    const IrInst& ph = I(pid);
                    std::vector<std::pair<ValueId, BlockId>> backs;
                    for (size_t k = 0; k + 1 < ph.extra.size(); k += 2) {
                        const BlockId from = BlockId(ph.extra[k + 1]);
                        if (in_r[from])
                            backs.push_back({ph.extra[k], from});
                    }
                    if (backs.empty())
                        continue;
                    bool ok = true;
                    for (size_t ei = 0; ok && ei < exits.size(); ei++) {
                        const ValueId ve = v_per_exit[ei];
                        if (!ve || !masked_to_q(ve, pid)) {
                            ok = false;
                            break;
                        }
                        if (exits[ei].is_uniform)
                            continue;
                        for (const auto& [bk, from] : backs) {
                            if (exits[ei].after[from] || from == exits[ei].blk) {
                                if (!masked_to_exit(bk, ve, exits[ei])) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        for (size_t ej = 0; ok && ej < exits.size(); ej++) {
                            if (ej != ei && exits[ei].after[exits[ej].blk]) {
                                if (!masked_to_exit(v_per_exit[ej], ve, exits[ei])) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (ok)
                        kept = true;
                }
            }
            if (!kept)
                fail(report_at,
                     "a value a loop whose exit is lane-dependent leaves behind, its last iteration's on the console");
        };
        // (1) Live Phis at J
        for (ValueId jpid : ir.blocks[J].phis) {
            if (!live[jpid] || (I(jpid).flags & IF_Dead))
                continue;
            const IrInst& ph = I(jpid);
            std::vector<ValueId> v_per_exit(exits.size(), 0);
            bool any_from_r = false;
            for (size_t ei = 0; ei < exits.size(); ei++) {
                for (size_t k = 0; k + 1 < ph.extra.size(); k += 2)
                    if (BlockId(ph.extra[k + 1]) == exits[ei].blk) {
                        v_per_exit[ei] = ph.extra[k];
                        any_from_r = true;
                    }
            }
            if (any_from_r)
                check_exit_tuple(jpid, v_per_exit);
        }
        // (2) Direct uses outside r (excluding J's Phis)
        std::vector<ValueId> out_vals;
        auto check_def = [&](ValueId id) {
            if (!id || id >= live_users_cache.size() || live_users_cache[id].empty())
                return;
            const Op id_op = I(id).op;
            const bool skip_non_phi = (id_op == Op::Const32 || id_op == Op::Entry);
            for (ValueId uid : live_users_cache[id]) {
                const IrInst& u = I(uid);
                if (in_r[u.block])
                    continue;
                if (u.op == Op::Phi) {
                    if (u.block == J)
                        continue; // checked jointly in (1)
                    for (size_t k = 0; k + 1 < u.extra.size(); k += 2) {
                        if (u.extra[k] == id && in_r[BlockId(u.extra[k + 1])]) {
                            out_vals.push_back(id);
                            return;
                        }
                    }
                } else if (!skip_non_phi) {
                    out_vals.push_back(id);
                    return;
                }
            }
        };
        for (BlockId x : r) {
            const IrBlock& B = ir.blocks[x];
            for (ValueId id : B.phis)
                check_def(id);
            for (ValueId id : B.body)
                check_def(id);
        }
        if (!in_r.empty() && in_r[0]) {
            for (ValueId id : ir.entry_values)
                if (I(id).block == 0)
                    check_def(id);
        }
        std::sort(out_vals.begin(), out_vals.end());
        out_vals.erase(std::unique(out_vals.begin(), out_vals.end()), out_vals.end());
        for (ValueId v : out_vals)
            check_exit_tuple(v, std::vector<ValueId>(exits.size(), v));
    }
    loop_execs.clear();
    loop_after_exit.clear();
    if (failures.size() == failures_before) {
        for (BlockId x : r) {
            if (q_present) {
                if (!presence[x] || presence_by[x] == q_vote || (presence_by[x] && !in_r[I(presence_by[x]).block])) {
                    presence[x] = q_present;
                    presence_by[x] = q_vote;
                }
            } else if (!presence[x] || presence_by[x] == vote) {
                presence[x] = 0;
                presence_by[x] = 0;
            }
        }
        shown_loops.insert(b);
        ShownLoop sl;
        sl.body = r;
        if (multi_exit) {
            for (const ExitInfo& ei : exits) {
                shown_loops.insert(ei.blk);
                shown_loops.insert(ei.cond_blk);
                if (!ei.is_uniform) {
                    sl.exit_blks.push_back(ei.blk);
                    sl.exit_votes.push_back(ei.vote);
                }
            }
        } else {
            sl.exit_blks.push_back(b);
            sl.exit_votes.push_back(vote);
        }
        shown_loop_infos.push_back(std::move(sl));
    }
}

// A stage shows v the same in every lane whose bit of uniform_on[v] is set (ir-lds's active-lane analysis), and the
// lanes asked about (those of p) lie within that mask.
bool LaneForm::given_on(ValueId v, ValueId p) {
    if (uniform_on.empty())
        return false;
    const auto it = uniform_on.find(v);
    return it != uniform_on.end() && within(p, it->second);
}

// What a stage's pairs (uniform_on) buy, for the census: the failures all of them remove, and for each pair the ones it
// alone removes (run again without it). `run` makes the stage's form with the given pairs and returns its failures.
std::string
lane_pair_census(const std::unordered_map<ValueId, ValueId>& pairs,
                 const std::function<std::vector<LaneForm::Failure>(const std::unordered_map<ValueId, ValueId>&)>& run,
                 const IrModule& ir) {
    auto key = [](const LaneForm::Failure& f) { return std::to_string(f.at) + ":" + f.why; };
    auto keys = [&](const std::vector<LaneForm::Failure>& fs) {
        std::unordered_set<std::string> s;
        for (const auto& f : fs)
            s.insert(key(f));
        return s;
    };
    const auto all = keys(run(pairs));
    const std::vector<LaneForm::Failure> none = run({});
    std::string out;
    char at[64];
    for (const auto& f : none)
        if (!all.count(key(f))) {
            snprintf(at, sizeof at, " +0x%x", ir.insts[f.at].orig_pc);
            out += "  removed:" + std::string(at) + " " + f.why + "\n";
        }
    for (const auto& [v, e] : pairs) {
        auto fewer = pairs;
        fewer.erase(v);
        size_t n = 0;
        for (const auto& k : keys(run(fewer)))
            n += !all.count(k);
        snprintf(at, sizeof at, "  pair %%%u (+0x%x) over %%%u: ", v, ir.insts[v].orig_pc, e);
        out += at + std::to_string(n) + " failures it alone removes\n";
    }
    return out;
}

} // namespace xlat::ir
