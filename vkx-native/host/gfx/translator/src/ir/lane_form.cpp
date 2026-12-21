// The one-lane form's dataflow (lane_form.h).
#include "lane_form.h"
#include "half_form.h"
#include "ir_eval.h"
#include "wave_mode.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>

namespace xlat::ir {

namespace lane {

bool is_store(Op op) {
    switch (op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
        return true;
    default:
        return false;
    }
}

bool is_cross_lane(Op op) {
    switch (op) {
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskWqm:
        return true;
    default:
        return false;
    }
}

bool has_effect(const IrInst& i) {
    return is_store(i.op) || i.op == Op::Export || i.op == Op::LdsWrite || i.op == Op::LdsAtomic ||
           i.op == Op::MovRelWrite;
}

// The exec operand (B1) of an operation with a lane-local effect; 0: none.
ValueId effect_exec(const IrInst& i) {
    switch (i.op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
        return i.extra.size() > 3 ? i.extra[3] : 0;
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::Export:
        return i.extra.empty() ? 0 : i.extra[0];
    case Op::LdsWrite:
    case Op::LdsAtomic:
        return i.args[3];
    case Op::ImgStore:
    case Op::ImgAtomic:
        return i.args[0];
    case Op::MovRelWrite:
        return i.args[2];
    default:
        return 0;
    }
}

} // namespace lane

namespace {

using lane::effect_exec;
using lane::has_effect;
using lane::is_cross_lane;
using lane::is_store;

uint8_t cjoin(uint8_t a, uint8_t b) {
    using L = LaneForm;
    if (a == L::C_NONE)
        return b;
    if (b == L::C_NONE || a == b)
        return a;
    return std::max<uint8_t>(std::max(a, b), L::C_W);
}

bool is_load(Op op) {
    return op == Op::BufLoad || op == Op::BufLoadFmt || op == Op::GlobalLoad || op == Op::ImgLoad ||
           op == Op::ImgSample || op == Op::ImgGetResinfo || op == Op::BvhIntersect || op == Op::RayQuery ||
           op == Op::RayQueryInit || op == Op::RayQueryProceed || op == Op::RayQueryInfo || op == Op::SLoad ||
           op == Op::SBufferLoad || op == Op::UboLoad;
}

// Immediate post-dominators over the live blocks (Cooper, Harvey and Kennedy on the reverse graph), the virtual exit
// numbered nb; ~0u for a block that reaches no exit.
std::vector<uint32_t> post_dominators(const IrModule& ir) {
    const uint32_t nb = uint32_t(ir.blocks.size()), X = nb;
    auto rsucc = [&](uint32_t u, std::vector<uint32_t>& out) { // the reverse graph's successors: forward preds
        out.clear();
        if (u == X) {
            for (uint32_t b = 0; b < nb; b++)
                if (!ir.blocks[b].dead && ir.blocks[b].succs.empty())
                    out.push_back(b);
        } else {
            for (BlockId p : ir.blocks[u].preds)
                if (p < nb && !ir.blocks[p].dead)
                    out.push_back(p);
        }
    };
    std::vector<uint32_t> po(nb + 1, ~0u), order;
    std::vector<std::pair<uint32_t, uint32_t>> stack{{X, 0}};
    std::vector<std::vector<uint32_t>> kids(nb + 1);
    std::vector<uint8_t> seen(nb + 1, 0);
    seen[X] = 1;
    rsucc(X, kids[X]);
    while (!stack.empty()) {
        auto& [u, k] = stack.back();
        if (k < kids[u].size()) {
            const uint32_t v = kids[u][k++];
            if (!seen[v]) {
                seen[v] = 1;
                rsucc(v, kids[v]);
                stack.push_back({v, 0});
            }
        } else {
            po[u] = uint32_t(order.size());
            order.push_back(u);
            stack.pop_back();
        }
    }
    std::vector<uint32_t> ipdom(nb + 1, ~0u);
    ipdom[X] = X;
    auto fwd = [&](uint32_t u, std::vector<uint32_t>& out) { // the reverse graph's predecessors
        out.clear();
        for (BlockId s : ir.blocks[u].succs)
            out.push_back(s);
        if (out.empty())
            out.push_back(X);
    };
    std::vector<uint32_t> ps;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = order.size(); k-- > 0;) {
            const uint32_t u = order[k];
            if (u == X)
                continue;
            fwd(u, ps);
            uint32_t d = ~0u;
            for (uint32_t p : ps) {
                if (ipdom[p] == ~0u)
                    continue;
                if (d == ~0u) {
                    d = p;
                    continue;
                }
                uint32_t a = p, b = d;
                while (a != b) {
                    while (po[a] < po[b])
                        a = ipdom[a];
                    while (po[b] < po[a])
                        b = ipdom[b];
                }
                d = a;
            }
            if (d != ipdom[u]) {
                ipdom[u] = d;
                changed = true;
            }
        }
    }
    return ipdom;
}

// Immediate dominators over the reverse post-order (Cooper, Harvey and Kennedy); ~0u for an unreached block.
std::vector<uint32_t> dominators(const IrModule& ir) {
    const size_t nb = ir.blocks.size();
    std::vector<uint32_t> idom(nb, ~0u), order(nb, ~0u);
    for (size_t k = 0; k < ir.rpo.size(); k++)
        order[ir.rpo[k]] = uint32_t(k);
    if (ir.rpo.empty())
        return idom;
    idom[ir.rpo[0]] = ir.rpo[0];
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = 1; k < ir.rpo.size(); k++) {
            const BlockId b = ir.rpo[k];
            uint32_t d = ~0u;
            for (BlockId p : ir.blocks[b].preds) {
                if (p >= nb || idom[p] == ~0u)
                    continue;
                if (d == ~0u) {
                    d = p;
                    continue;
                }
                uint32_t a = p, c = d;
                while (a != c) {
                    while (order[a] > order[c])
                        a = idom[a];
                    while (order[c] > order[a])
                        c = idom[c];
                }
                d = a;
            }
            if (d != idom[b]) {
                idom[b] = d;
                changed = true;
            }
        }
    }
    return idom;
}

} // namespace

void LaneForm::ensure_live_users() {
    if (!live_users_cache.empty())
        return;
    live_users_cache.resize(ir.insts.size());
    each_live([&](ValueId id) { operands(I(id), [&](ValueId a, size_t) { live_users_cache[a].push_back(id); }); });
}

void LaneForm::run_form() {
    if (live.empty()) {
        live = compute_live_values(ir, shell_returns_live);
        non_branch_user.assign(ir.insts.size(), 0);
        live_users_cache.clear();
        each_live([&](ValueId id) {
            if (I(id).op != Op::CondBranch)
                operands(I(id), [&](ValueId a, size_t) { non_branch_user[a] = 1; });
        });
        ipdom = post_dominators(ir);
        idom = dominators(ir);
        // Build dominator-tree Euler tour (dom_in, dom_out) for O(1) dominates(a, b).
        const uint32_t nblk = nb();
        dom_in.assign(nblk, 0);
        dom_out.assign(nblk, 0);
        if (!ir.rpo.empty()) {
            std::vector<std::vector<BlockId>> dkids(nblk);
            for (BlockId b : ir.rpo) {
                if (b < nblk && idom[b] < nblk && idom[b] != b)
                    dkids[idom[b]].push_back(b);
            }
            const BlockId root = ir.rpo[0];
            if (root < nblk && idom[root] == root) {
                uint32_t clk = 0;
                std::vector<std::pair<BlockId, size_t>> stk{{root, 0}};
                dom_in[root] = ++clk;
                while (!stk.empty()) {
                    const BlockId u = stk.back().first;
                    size_t& ci = stk.back().second;
                    if (ci < dkids[u].size()) {
                        const BlockId v = dkids[u][ci++];
                        dom_in[v] = ++clk;
                        stk.push_back({v, 0});
                    } else {
                        dom_out[u] = clk;
                        stk.pop_back();
                    }
                }
            }
        }
        stores = false;
        lds = false;
        for (size_t v = 1; v < ir.insts.size(); v++) {
            const IrInst& i = ir.insts[v];
            if (!live[v] || (i.flags & IF_Dead))
                continue;
            stores |= is_store(i.op);
            lds |= i.op == Op::LdsRead || i.op == Op::LdsWrite || i.op == Op::LdsAtomic;
        }
    }
    non_gu.assign(nb(), 0);
    // Compute non_wu: blocks reachable only after a branch whose condition can differ between the two 32-lane halves
    // of a single 64-lane console wave in WorkgroupLockstep (e.g. IF_HalfLocal MaskAny, ThreadId/LaneId, MaskLaneBit,
    // coherent SLoad/SBufferLoad, LDS/vector loads). Wave-wide scalar/vote branches (s_cbranch_*) keep wave_unif = 1,
    // and Op::Undef is emitted as constant 0 in spv_core, so it does not poison wave-uniform branches.
    non_wu.assign(nb(), 0);
    {
        std::vector<uint8_t> wave_unif(ir.insts.size(), 1);
        std::vector<uint8_t> wu_phi(nb(), 0);
        std::vector<uint8_t> br_done_wu(nb(), 0);
        std::vector<uint8_t> side(nb(), 0);
        std::vector<BlockId> work, touched;
        const uint64_t thr = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
        const bool full_wave_launch = !ir.compute_shell && !ir.builder &&
                                      (ir.stage == Stage::compute || ir.stage == Stage::mesh) && ir.wave > 0 &&
                                      thr > 0 && (thr % uint64_t(ir.wave)) == 0;
        for (ValueId v : ir.entry_values)
            if (v < wave_unif.size() && I(v).op == Op::Entry && entry_class(I(v)) > C_W)
                wave_unif[v] = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            for (BlockId b : ir.rpo) {
                const IrBlock& B = ir.blocks[b];
                if (B.dead)
                    continue;
                for (ValueId pid : B.phis) {
                    if (!live[pid] || (I(pid).flags & IF_Dead) || !wave_unif[pid])
                        continue;
                    bool ok = !wu_phi[b];
                    const IrInst& ph = I(pid);
                    for (size_t k = 0; ok && k + 1 < ph.extra.size(); k += 2) {
                        const ValueId v = ph.extra[k];
                        const BlockId pred = BlockId(ph.extra[k + 1]);
                        if ((v && v < wave_unif.size() && !wave_unif[v]) || (pred < nb() && non_wu[pred]))
                            ok = false;
                    }
                    if (!ok) {
                        wave_unif[pid] = 0;
                        changed = true;
                    }
                }
                for (ValueId id : B.body) {
                    if (!live[id] || (I(id).flags & IF_Dead) || !wave_unif[id])
                        continue;
                    const IrInst& i = I(id);
                    bool ok = true;
                    switch (i.op) {
                    case Op::Const32:
                    case Op::Const64:
                    case Op::ConstBool:
                    case Op::MaskConst:
                    case Op::MaskEntry:
                    case Op::GetPc64:
                    case Op::Undef:
                    case Op::WorkgroupAny:
                        break;
                    case Op::Entry:
                        ok = entry_class(i) <= C_W;
                        break;
                    case Op::MaskAny:
                        ok = !(i.flags & IF_HalfLocal) && !non_wu[b] && (!i.args[0] || wave_unif[i.args[0]]);
                        break;
                    case Op::MaskFromLane:
                    case Op::ReadFirstLane:
                        ok = !non_wu[b];
                        break;
                    case Op::ReadLane:
                        ok = !non_wu[b] && (!i.args[1] || wave_unif[i.args[1]]);
                        break;
                    case Op::MaskLaneBit: {
                        bool all_ones = false;
                        ok = (i.args[0] && ir.is_const_mask(i.args[0], all_ones)) ||
                             (full_wave_launch && i.args[0] && I(i.args[0]).op == Op::MaskEntry);
                        break;
                    }
                    case Op::SLoad:
                    case Op::SBufferLoad:
                        if (i.flags & (IF_Glc | IF_Dlc)) {
                            ok = false;
                        } else {
                            operands(i, [&](ValueId a, size_t) {
                                if (a < wave_unif.size() && !wave_unif[a])
                                    ok = false;
                            });
                        }
                        break;
                    case Op::BufLoad:
                    case Op::BufLoadFmt:
                    case Op::GlobalLoad:
                    case Op::ImgLoad:
                    case Op::ImgSample:
                    case Op::ImgGetResinfo:
                    case Op::BvhIntersect:
                    case Op::LdsRead:
                    case Op::BufAtomic:
                    case Op::GlobalAtomic:
                    case Op::LdsAtomic:
                    case Op::ImgAtomic:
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
                    case Op::InterpMov:
                    case Op::InterpP1llF16:
                    case Op::InterpP2F16:
                    case Op::VertexFetch:
                    case Op::Call:
                    case Op::Param:
                        ok = false;
                        break;
                    default:
                        operands(i, [&](ValueId a, size_t) {
                            if (a < wave_unif.size() && !wave_unif[a])
                                ok = false;
                        });
                        break;
                    }
                    if (!ok) {
                        wave_unif[id] = 0;
                        changed = true;
                    }
                }
            }
            for (BlockId b : ir.rpo) {
                const IrBlock& B = ir.blocks[b];
                if (B.dead || br_done_wu[b] || !B.term || I(B.term).op != Op::CondBranch || B.succs.size() != 2)
                    continue;
                const ValueId cond = I(B.term).args[0];
                if (cond < wave_unif.size() && wave_unif[cond])
                    continue;
                br_done_wu[b] = 1;
                const uint32_t J = ipdom[b];
                touched.clear();
                for (int k = 0; k < 2; k++) {
                    const uint8_t bit = uint8_t(1u << k);
                    work.clear();
                    work.push_back(B.succs[k]);
                    while (!work.empty()) {
                        const BlockId x = work.back();
                        work.pop_back();
                        if (x == J || x >= nb() || (side[x] & bit) || ir.blocks[x].dead)
                            continue;
                        if (!side[x])
                            touched.push_back(x);
                        side[x] |= bit;
                        if (!non_wu[x]) {
                            non_wu[x] = 1;
                            changed = true;
                        }
                        for (BlockId s : ir.blocks[x].succs)
                            work.push_back(s);
                    }
                }
                for (BlockId x : touched) {
                    if (side[x] == 3 && !wu_phi[x]) {
                        wu_phi[x] = 1;
                        changed = true;
                    }
                    side[x] = 0;
                }
                if (J < nb() && !wu_phi[J]) {
                    wu_phi[J] = 1;
                    changed = true;
                }
            }
        }
    }
    // a shown loop or present-uniform branch keeps its values' classes, which can show more: again until settled
    for (size_t shown = ~size_t(0); shown != shown_loops.size() + shown_uniform.size();) {
        shown = shown_loops.size() + shown_uniform.size();
        failures.clear();
        why.clear();
        why_at = 0;
        non_gu.assign(nb(), 0);
        under_memo.clear();
        uniform_over_memo.clear();
        can_narrow_ready = false;
        presence_reads.clear();
        shown_branches.clear();
        shown_loop_infos.clear();
        run_round();
    }
}

void LaneForm::compute_can_narrow_under() {
    can_narrow_ready = true;
    const uint8_t lim = half_mode ? C_H : C_W;
    const size_t n = ir.insts.size();
    can_narrow_under.assign(n, 0);
    for (size_t v = 1; v < n; v++) {
        if (cls[v] <= lim) {
            can_narrow_under[v] = 1;
        } else if (!uniform_on.empty() && uniform_on.count(ValueId(v))) {
            can_narrow_under[v] = 1;
        } else if (const Op op = I(ValueId(v)).op; op == Op::LaneSelect || op == Op::Select || op == Op::LAnd ||
                                                   op == Op::LOr || op == Op::MaskLaneBit) {
            can_narrow_under[v] = 1;
        }
    }
    // Propagate monotonically: a non-hard-stop instruction can return <= lim from under(v, e) only if every operand
    // can return <= lim from under(a, e).
    for (bool changed = true; changed;) {
        changed = false;
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead)
                continue;
            auto check = [&](ValueId id) {
                if (can_narrow_under[id])
                    return;
                const IrInst& x = I(id);
                if (x.op == Op::Phi && !phi_by_wave(id))
                    return;
                if (x.op == Op::ReadFirstLane || x.op == Op::MaskAny || x.op == Op::MaskFromLane ||
                    is_cross_lane(x.op) || x.op == Op::MbcntLo || x.op == Op::MbcntHi || x.op == Op::Entry ||
                    x.op == Op::LdsRead || x.op == Op::LdsAtomic || is_store(x.op))
                    return;
                bool all_ok = true;
                operands(x, [&](ValueId a, size_t) {
                    if (!can_narrow_under[a])
                        all_ok = false;
                });
                if (all_ok) {
                    can_narrow_under[id] = 1;
                    changed = true;
                }
            };
            for (ValueId id : B.phis)
                check(id);
            for (ValueId id : B.body)
                check(id);
        }
    }
}

void LaneForm::run_round() {
    classes();
    can_narrow_ready = false;
    uniform_over_memo.clear();
    const uint8_t rfl_lim = half_mode ? C_H : C_W;
    if (half_mode)
        ensure_live_users();
    auto feeds_pred_only = [&](ValueId root, ValueId vote_root) -> bool {
        // Only a group-uniform (full 64-lane wave-wide) vote may feed region-lowered predicates (LNot/LAnd/LOr/Phi/
        // CondBranch/effect_exec/Select). A non-GU vote is marked half_local (32-lane SubgroupAny) by half_form, so
        // letting it escape beyond its own local CondBranch (checked by branches() for masked_exec/masked_to) would
        // split the two halves of a wave64 across unmasked effects or S-1 Selects (caught on 22974).
        if (non_gu[I(vote_root).block])
            return false;
        std::vector<ValueId> stk{root};
        std::unordered_set<ValueId> vis{root};
        while (!stk.empty()) {
            const ValueId cur = stk.back();
            stk.pop_back();
            for (ValueId u : live_users_cache[cur]) {
                const Op op = I(u).op;
                if (op == Op::CondBranch || op == Op::WorkgroupAny)
                    continue;
                if (op == Op::LNot || op == Op::LAnd || op == Op::LOr || op == Op::Phi || op == Op::Copy) {
                    if (vis.insert(u).second)
                        stk.push_back(u);
                    continue;
                }
                if (lane::has_effect(I(u)) && lane::effect_exec(I(u)) == cur)
                    continue;
                if ((op == Op::Select || op == Op::MaskSelect) && !non_gu[I(u).block])
                    continue;
                return false;
            }
        }
        return true;
    };
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (u.op == Op::WorkgroupAny) // S-5: WorkgroupAny requires aligned wave/subgroup mode, never Independent
            not_independent(id, "a workgroup-wide vote (workgroup_any) requires wave-wide execution");
        if (is_cross_lane(u.op))
            not_independent(id,
                            std::string("a cross-lane operation or a lane mask read as data (") + op_name(u.op) + ")");
        // a vote (any lane of a mask that differs between lanes) is read only by a branch, or negated for one
        if (u.op != Op::CondBranch && !(half_mode && u.op == Op::WorkgroupAny))
            operands(u, [&](ValueId a, size_t) {
                const bool negated_vote = I(a).op == Op::LNot && is_vote(I(a).args[0]);
                const ValueId v_root = negated_vote ? I(a).args[0] : a;
                if (half_mode && (negated_vote || is_vote(a))) {
                    const Op op = u.op;
                    if ((op == Op::LNot || op == Op::LAnd || op == Op::LOr || op == Op::Phi || op == Op::Copy) &&
                        feeds_pred_only(id, v_root))
                        return;
                    if ((op == Op::Select || op == Op::MaskSelect) && !non_gu[I(v_root).block] && !non_gu[u.block])
                        return;
                }
                if (negated_vote || (is_vote(a) && !(u.op == Op::LNot && feeds_branch_only(id)))) {
                    // filed at the reader and at the vote: a half may not take the vote for itself (HF-1)
                    const char* why_vote = "a vote (any lane of a mask that differs between lanes) read as a value";
                    not_independent(id, why_vote);
                    not_independent(id, why_vote, I(v_root).block);
                }
            });
    });
    branches();
    // a first-lane read: the source the same in every lane, or in every lane of its exec while only such lanes are
    // present (an invocation present there reads its own value, which is the first active lane's)
    each_live([&](ValueId id) {
        const IrInst& u = I(id);
        if (u.op != Op::ReadFirstLane || cls[u.args[0]] <= rfl_lim)
            return;
        const ValueId p = presence[u.block];
        if (!p || !within(p, u.args[1]) || under(u.args[0], u.args[1]) > rfl_lim)
            not_independent(id, "a first-lane read of a value that differs between lanes");
        else {
            presence_reads.insert(id);
            presence_relied.push_back({presence_by[u.block], id}); // shown by presence (HF-2)
        }
    });
}

void LaneForm::not_independent(ValueId at, const std::string& w, BlockId decided_in) {
    if (why.empty()) {
        why = w;
        why_at = at;
    }
    failures.push_back({at, decided_in == BlockId(~0u) ? I(at).block : decided_in, w});
}

// Through copies and writes under exec -1.
ValueId LaneForm::plain(ValueId v) const {
    for (int n = 0; n < 64 && v; n++) {
        const IrInst& x = I(v);
        if (x.op == Op::Copy || x.op == Op::Bitcast)
            v = x.args[0];
        else if (x.op == Op::LaneSelect && always_on(x.args[0]))
            v = x.args[1];
        else
            break;
    }
    return v;
}

// The value of an expression of constants (the lifter leaves s_bfe's fields as ones without the fold pass).
bool LaneForm::constant(ValueId v, uint32_t& r, int depth) const {
    v = plain(v);
    const IrInst& x = I(v);
    if (x.op == Op::Const32) {
        r = uint32_t(x.imm);
        return true;
    }
    if (depth > 8 || !x.extra.empty())
        return false;
    uint32_t a[4] = {};
    for (int k = 0; k < 4; k++)
        if (x.args[k] && !constant(x.args[k], a[k], depth + 1))
            return false;
    return eval_u32(x.op, a, r);
}

bool LaneForm::dominates(BlockId a, BlockId b) const {
    if (a < dom_in.size() && b < dom_in.size())
        return dom_in[a] != 0 && dom_in[a] <= dom_in[b] && dom_out[b] <= dom_out[a];
    for (int n = 0; n < 1 << 16 && b < idom.size() && idom[b] != ~0u; n++) {
        if (a == b)
            return true;
        if (idom[b] == b)
            return false;
        b = idom[b];
    }
    return false;
}

// Every live user of `v` is a branch.
bool LaneForm::feeds_branch_only(ValueId v) {
    if (non_branch_user.empty()) {
        non_branch_user.assign(ir.insts.size(), 0);
        each_live([&](ValueId id) {
            if (I(id).op != Op::CondBranch)
                operands(I(id), [&](ValueId a, size_t) { non_branch_user[a] = 1; });
        });
    }
    return v >= non_branch_user.size() || !non_branch_user[v];
}

// A lane's bit that is set in every lane (a write under exec -1, as the lifter leaves it without the fold pass).
bool LaneForm::always_on(ValueId eb) const {
    const IrInst& x = I(eb);
    if (x.op == Op::ConstBool)
        return x.imm != 0;
    return x.op == Op::MaskLaneBit && full_launch_mask(x.args[0]);
}

bool LaneForm::full_launch_mask(ValueId e) const {
    const IrInst& x = I(e);
    return e == ir.v_exec_init || (x.op == Op::MaskConst && x.imm) || x.op == Op::MaskEntry;
}

// One value's class from its operands' (the Phis' from sync too).
uint8_t LaneForm::transfer(ValueId id) {
    const IrInst& i = I(id);
    switch (i.op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::MaskConst:
    case Op::Undef: // the core makes every undefined value 0
    case Op::MaskEntry:
    case Op::WorkgroupAny:
        return C_U;
    case Op::Entry:
        return entry_class(i);
    case Op::MaskAny:
        if (half_mode) {
            const uint8_t mc = cls[i.args[0]];
            return mc == C_NONE ? C_NONE : (mc <= C_W ? mc : C_H);
        }
        break;
    case Op::ReadFirstLane: {
        const uint8_t c = cls[i.args[0]];
        if (c == C_NONE)
            return C_NONE;
        if (half_mode && c > C_W && non_gu[i.block])
            return C_H;
        return c <= C_W ? c : C_W;
    }
    case Op::MaskFromBits: // a mask of words: its own bit is the lane's bit of the word (LF-1)
    case Op::MaskBfm:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::LdsAtomic:
    case Op::BufAtomic:
    case Op::GlobalAtomic:
    case Op::ImgAtomic:
        return C_V;
    case Op::LdsRead: {
        // A workgroup barrier orders the writes before an entry-block read, and pass_lds has also
        // ordered any later overlapping writes without requiring wave convergence. All lanes
        // executing a uniform address then read the same word.
        bool active = false;
        if (!is_single_wave_compute(ir) || ir.builder || i.block != 0 || !ir.blocks[0].preds.empty() ||
            !(ir.passes_run & Pass_Lds) || !ir.lds_wave_independent || !(i.flags & IF_LdsSyncWorkgroup) ||
            !ir.is_const_bool(i.args[1], active) || !active)
            return C_V;
        break;
    }
    case Op::Phi: {
        uint8_t c = sync[i.block];
        for (size_t k = 0; k < i.extra.size(); k += 2)
            c = cjoin(c, cls[i.extra[k]]);
        return c;
    }
    case Op::Copy:
    case Op::Bitcast:
        return cls[i.args[0]];
    case Op::LaneSelect:
        if (always_on(i.args[0]))
            return cls[i.args[1]];
        break;
    case Op::SLoad:
    case Op::SBufferLoad:
        if (i.flags & (IF_Glc | IF_Dlc))
            return C_V;
        break;
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::ImgLoad:
    case Op::ImgSample:
    case Op::ImgGetResinfo:
    case Op::BvhIntersect:
    case Op::RayQuery:
        if ((i.flags & (IF_Glc | IF_Dlc)) || (stores && !load_unchanged(id)))
            return C_V;
        break;
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        return C_V;
    default:
        if (is_cross_lane(i.op))
            return C_V;
        break;
    }
    uint8_t c = C_U;
    bool any = false;
    operands(i, [&](ValueId a, size_t) {
        const uint8_t x = cls[a];
        if (x == C_NONE)
            return;
        any = true;
        c = cjoin(c, x);
    });
    return any || (i.args[0] == 0 && i.extra.empty()) ? c : C_NONE;
}

// Blocks reachable from `from` without passing `stop`.
std::vector<BlockId> LaneForm::region(BlockId from, uint32_t stop) const {
    std::vector<BlockId> out;
    std::vector<uint8_t> seen(nb(), 0);
    std::vector<BlockId> work{from};
    while (!work.empty()) {
        const BlockId x = work.back();
        work.pop_back();
        if (x == stop || x >= nb() || seen[x] || ir.blocks[x].dead)
            continue;
        seen[x] = 1;
        out.push_back(x);
        for (BlockId s : ir.blocks[x].succs)
            work.push_back(s);
    }
    return out;
}

void LaneForm::classes() {
    const size_t n = ir.insts.size();
    cls.assign(n, C_NONE);
    sync.assign(nb(), C_U);
    floor.assign(nb(), C_U);
    std::vector<uint8_t> side(nb(), 0);
    std::vector<uint8_t> br_done(nb(), C_U);
    std::vector<BlockId> work, touched;
    // to its fixed point: each round raises a block's sync or floor, at most three times each (LF-5)
    for (uint32_t round = 0;; round++) {
        if (round > 8 * nb() + 8) {
            unsettled = true;
            return;
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (BlockId b : ir.rpo) {
                const IrBlock& B = ir.blocks[b];
                if (B.dead)
                    continue;
                auto upd = [&](ValueId id) {
                    uint8_t c = cjoin(cls[id], transfer(id));
                    if (c != C_NONE && floor[b] != C_U)
                        c = cjoin(c, floor[b]);
                    if (c != cls[id]) {
                        cls[id] = c;
                        changed = true;
                    }
                };
                for (ValueId id : B.phis)
                    upd(id);
                for (ValueId id : B.body)
                    upd(id);
            }
            for (ValueId v : ir.entry_values)
                if (v < n && cls[v] == C_NONE) {
                    cls[v] = transfer(v);
                    changed = true;
                }
        }
        // A branch whose condition is not the group's: the Phis where its two sides' paths meet take its class
        // (the blocks both sides reach before its join, and the join); if it leaves a loop, everything the loop
        // computes does too (its lanes or waves leave on different iterations).
        bool raised = false;
        auto raise = [&](std::vector<uint8_t>& at, BlockId x, uint8_t c) {
            const uint8_t nx = cjoin(at[x], c);
            if (nx != at[x]) {
                at[x] = nx;
                raised = true;
            }
        };
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead || !B.term || I(B.term).op != Op::CondBranch || B.succs.size() != 2)
                continue;
            const uint8_t raw_c = cls[I(B.term).args[0]];
            if (raw_c == C_U || raw_c == C_NONE)
                continue;
            const uint8_t c = shown_uniform.count(b) ? std::min<uint8_t>(raw_c, C_W) : raw_c;
            if (br_done[b] >= c)
                continue;
            br_done[b] = c;
            const uint32_t J = ipdom[b];
            touched.clear();
            bool loop = false;
            for (int k = 0; k < 2; k++) {
                const uint8_t bit = uint8_t(1u << k);
                work.clear();
                work.push_back(B.succs[k]);
                while (!work.empty()) {
                    const BlockId x = work.back();
                    work.pop_back();
                    if (x == J || x >= nb() || (side[x] & bit) || ir.blocks[x].dead)
                        continue;
                    if (!side[x])
                        touched.push_back(x);
                    side[x] |= bit;
                    if (half_mode && !non_gu[x])
                        raised = true;
                    non_gu[x] = 1;
                    loop |= x == b;
                    for (BlockId s : ir.blocks[x].succs)
                        work.push_back(s);
                }
            }
            const bool raise_loop = loop && !shown_loops.count(b);
            for (BlockId x : touched) {
                if (side[x] == 3)
                    raise(sync, x, c);
                if (raise_loop)
                    raise(floor, x, c);
                side[x] = 0;
            }
            if (J < nb())
                raise(sync, J, c);
        }
        if (!raised)
            return;
    }
}

bool LaneForm::same(ValueId a, ValueId b) {
    if (a == b)
        return true;
    if (!a || !b)
        return false;
    const IrInst &x = I(a), &y = I(b);
    const bool pure = (x.op >= Op::IAdd && x.op <= Op::ICmp16) || (x.op >= Op::FAdd && x.op <= Op::CvtPkU8F32) ||
                      (x.op >= Op::LNot && x.op <= Op::Select) ||
                      (x.op >= Op::MaskFromLane && x.op <= Op::MaskSelect) || x.op == Op::MaskLaneBit ||
                      x.op == Op::Copy || x.op == Op::Bitcast;
    if (!pure || x.op != y.op || x.ty != y.ty || x.sub != y.sub || x.imm != y.imm || x.fp_mode != y.fp_mode ||
        (x.flags & 0xffffu) != (y.flags & 0xffffu) || !x.extra.empty() || !y.extra.empty()) // LF-7: the lifter's flags
        return false;
    const uint64_t key = uint64_t(std::min(a, b)) << 32 | std::max(a, b);
    if (const uint8_t* p = same_memo.find(key))
        return *p != 0;
    bool r = true;
    for (int k = 0; r && k < 4; k++)
        r = same(x.args[k], y.args[k]);
    same_memo[key] = r ? 1 : 0;
    return r;
}

// Boolean c equals the own bit of mask m, structurally (e-int's c0bf8661, the masks pass's forms in pass.h): m's lane
// bit, the boolean m was balloted from, the same algebra on both sides (and/land, or/lor, xor/lxor, not/lnot, select/
// mask_select, constants, the launch exec's bit being true), or the masks pass's clone of a mask Phi (the same incoming
// edges, each value the other's bit).
bool LaneForm::bit_equal(ValueId c, ValueId m, int depth) {
    if (!c || !m || depth > 48)
        return false;
    const IrInst& b = I(c);
    const IrInst& k = I(m);
    if (b.ty != Ty::B1 || k.ty != Ty::Mask)
        return false;
    if (b.op == Op::MaskLaneBit && same(b.args[0], m))
        return true;
    if (k.op == Op::MaskFromLane && same(k.args[0], c))
        return true;
    if (b.op == Op::ConstBool)
        return (k.op == Op::MaskConst && (k.imm != 0) == (b.imm != 0)) || (b.imm && full_launch_mask(m));
    const bool can_recurse = (b.op == Op::LAnd && (k.op == Op::MaskAnd || k.op == Op::MaskAndN2)) ||
                             (b.op == Op::LOr && k.op == Op::MaskOr) || (b.op == Op::LXor && k.op == Op::MaskXor) ||
                             (b.op == Op::LNot && k.op == Op::MaskNot) ||
                             (b.op == Op::Select && k.op == Op::MaskSelect) ||
                             (b.op == Op::Phi && k.op == Op::Phi && b.block == k.block &&
                              b.extra.size() == k.extra.size() && !b.extra.empty());
    if (!can_recurse)
        return false;
    const uint64_t key = uint64_t(c) << 32 | m;
    uint8_t& st = bit_memo[key];
    if (st == W_BUSY)
        return true; // a cycle of Phis: taken as holding while in progress (provisional below)
    if (st)
        return st == W_YES;
    st = W_BUSY;
    const size_t mark = provisional.size();
    depth_++;
    bool r = false;
    auto pair = [&](Op bo, Op mo) {
        return b.op == bo && k.op == mo &&
               ((bit_equal(b.args[0], k.args[0], depth + 1) && bit_equal(b.args[1], k.args[1], depth + 1)) ||
                (bit_equal(b.args[0], k.args[1], depth + 1) && bit_equal(b.args[1], k.args[0], depth + 1)));
    };
    auto andn2 = [&]() {
        if (b.op != Op::LAnd || k.op != Op::MaskAndN2)
            return false;
        for (int s = 0; s < 2; s++) {
            const IrInst& neg = I(b.args[s]);
            if (neg.op == Op::LNot && bit_equal(b.args[1 - s], k.args[0], depth + 1) &&
                bit_equal(neg.args[0], k.args[1], depth + 1))
                return true;
        }
        return false;
    };
    if (pair(Op::LAnd, Op::MaskAnd) || pair(Op::LOr, Op::MaskOr) || pair(Op::LXor, Op::MaskXor) || andn2())
        r = true;
    else if (b.op == Op::LNot && k.op == Op::MaskNot)
        r = bit_equal(b.args[0], k.args[0], depth + 1);
    else if (b.op == Op::Select && k.op == Op::MaskSelect)
        r = same(b.args[0], k.args[0]) && bit_equal(b.args[1], k.args[1], depth + 1) &&
            bit_equal(b.args[2], k.args[2], depth + 1);
    else if (b.op == Op::Phi && k.op == Op::Phi && b.block == k.block && b.extra.size() == k.extra.size()) {
        r = !b.extra.empty();
        for (size_t j = 0; r && j + 1 < b.extra.size(); j += 2)
            r = b.extra[j + 1] == k.extra[j + 1] && bit_equal(b.extra[j], k.extra[j], depth + 1);
    }
    uint8_t& done = bit_memo[key]; // the map may have grown
    if (r) {
        done = W_YES;
        if (depth_ > 1) // nested in a query still in progress: holds only if that one does
            provisional.push_back({&bit_memo, key});
    } else { // false whatever was assumed; what was derived since this one started may rest on it
        for (size_t k_idx = mark; k_idx < provisional.size(); k_idx++)
            provisional[k_idx].first->erase(provisional[k_idx].second);
        provisional.resize(mark);
        done = W_NO;
    }
    if (--depth_ == 0)
        provisional.clear();
    return r;
}

bool LaneForm::within(ValueId e, ValueId m) {
    // Unwrap single-operand transparent wrappers before memo lookup so distinct MaskLaneBit/MaskFromLane/Copy
    // wrappers around the same underlying mask share one memo entry.
    for (int step = 0; step < 64 && e; step++) {
        const Op op = I(e).op;
        if (op == Op::Copy || op == Op::MaskLaneBit || op == Op::MaskFromLane)
            e = I(e).args[0];
        else
            break;
    }
    for (int step = 0; step < 64 && m; step++) {
        const Op op = I(m).op;
        if (op == Op::MaskLaneBit || op == Op::MaskFromLane)
            m = I(m).args[0];
        else
            break;
    }
    if (e == m)
        return true;
    if (!e || !m)
        return false;
    const IrInst& mi = I(m);
    if ((mi.op == Op::MaskConst || mi.op == Op::ConstBool) && mi.imm)
        return true;
    const IrInst& x = I(e);
    if (x.op == Op::MaskConst || x.op == Op::ConstBool)
        return x.imm == 0;
    auto is_rhs_comb = [](Op op) {
        return op == Op::MaskAnd || op == Op::LAnd || op == Op::MaskAndN2 || op == Op::MaskNot || op == Op::LNot ||
               op == Op::Phi;
    };
    auto is_lhs_comb = [](Op op) {
        return op == Op::MaskAnd || op == Op::LAnd || op == Op::MaskAndN2 || op == Op::MaskSelect || op == Op::Select ||
               op == Op::MaskOr || op == Op::LOr || op == Op::MaskXor || op == Op::LXor || op == Op::Phi;
    };
    if (!is_rhs_comb(mi.op) && !is_lhs_comb(x.op))
        return same(e, m);
    const uint64_t key = uint64_t(e) << 32 | m;
    uint8_t& st = within_memo[key];
    if (st == W_BUSY)
        return true; // a cycle: taken as holding while in progress (provisional below)
    if (st)
        return st == W_YES;
    st = W_BUSY;
    const size_t mark = provisional.size();
    depth_++;
    bool r = false;
    if (same(e, m) || (x.ty == Ty::B1 && mi.ty == Ty::Mask && bit_equal(e, m)) ||
        (mi.ty == Ty::B1 && x.ty == Ty::Mask && bit_equal(m, e))) {
        r = true;
    } else if (mi.op == Op::MaskAnd || mi.op == Op::LAnd) {
        r = within(e, mi.args[0]) && within(e, mi.args[1]);
    } else if ((mi.op == Op::MaskAndN2 && within(e, mi.args[0]) && excludes(e, mi.args[1])) ||
               ((mi.op == Op::MaskNot || mi.op == Op::LNot) && excludes(e, mi.args[0]))) {
        r = true; // an else arm's exec: saved and not the then arm's (else e's own form, below)
    } else {
        switch (x.op) {
        case Op::MaskConst:
        case Op::ConstBool:
            r = x.imm == 0;
            break;
        case Op::MaskAnd:
        case Op::LAnd:
            r = within(x.args[0], m) || within(x.args[1], m);
            break;
        case Op::MaskAndN2:
            r = within(x.args[0], m);
            break;
        case Op::MaskSelect:
        case Op::Select:
            r = within(x.args[1], m) && within(x.args[2], m);
            break;
        case Op::MaskOr:
        case Op::LOr:
        case Op::MaskXor:
        case Op::LXor:
            r = within(x.args[0], m) && within(x.args[1], m);
            break;
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::Copy:
            r = within(x.args[0], m);
            break;
        case Op::Phi:
            r = !x.extra.empty();
            if (mi.op == Op::Phi && mi.block == x.block && mi.extra.size() == x.extra.size()) {
                // two Phis of one block: on each edge in, e's value within m's on that edge (a loop's two forms of its
                // exec, a cycle through the back edge taken as holding)
                for (size_t k = 0; r && k + 1 < x.extra.size(); k += 2) {
                    ValueId mk = 0;
                    for (size_t j = 0; j + 1 < mi.extra.size(); j += 2)
                        if (mi.extra[j + 1] == x.extra[k + 1])
                            mk = mi.extra[j];
                    r = mk && within(x.extra[k], mk);
                }
                if (r)
                    break;
                r = true;
            }
            for (size_t k = 0; r && k < x.extra.size(); k += 2)
                r = within(x.extra[k], m);
            break;
        default:
            break;
        }
    }
    uint8_t& done = within_memo[key]; // the map may have grown
    if (r) {
        done = W_YES;
        if (depth_ > 1) // nested in a query still in progress: holds only if that one does
            provisional.push_back({&within_memo, key});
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

// No lane has both e's bit and b's: e has a conjunct that is the negation of a mask or boolean b lies within.
// Memoized (1 = true, 2 + d = false at depth >= d) with provisional rollback when nested inside within/bit_equal.
bool LaneForm::excludes_impl(ValueId e, ValueId b, int depth, bool& hit_cap) {
    while (depth <= 16 && e) {
        const Op op = I(e).op;
        if (op == Op::MaskLaneBit || op == Op::MaskFromLane || op == Op::Copy) {
            e = I(e).args[0];
            depth++;
        } else {
            break;
        }
    }
    if (depth > 16) {
        hit_cap = true;
        return false;
    }
    if (!e || !b)
        return false;
    const IrInst& x = I(e);
    switch (x.op) {
    case Op::MaskConst:
    case Op::ConstBool:
        return x.imm == 0;
    case Op::MaskNot:
    case Op::LNot:
    case Op::MaskAndN2:
    case Op::MaskAnd:
    case Op::LAnd:
    case Op::MaskSelect:
    case Op::Select:
        break;
    default:
        return false;
    }
    const uint64_t key = uint64_t(e) << 32 | b;
    if (const uint8_t* p = excludes_memo.find(key)) {
        if (*p == 1)
            return true;
        const int fd = int(*p) - 2;
        if (depth >= fd) {
            if (fd > 0)
                hit_cap = true;
            return false;
        }
    }
    bool r = false;
    bool sub_cap = false;
    switch (x.op) {
    case Op::MaskNot:
    case Op::LNot:
        r = within(b, x.args[0]);
        break;
    case Op::MaskAndN2:
        r = within(b, x.args[1]) || excludes_impl(x.args[0], b, depth + 1, sub_cap);
        break;
    case Op::MaskAnd:
    case Op::LAnd:
        r = excludes_impl(x.args[0], b, depth + 1, sub_cap) || excludes_impl(x.args[1], b, depth + 1, sub_cap);
        break;
    case Op::MaskLaneBit:
    case Op::MaskFromLane:
    case Op::Copy:
        r = excludes_impl(x.args[0], b, depth + 1, sub_cap);
        break;
    case Op::MaskSelect:
    case Op::Select:
        r = excludes_impl(x.args[1], b, depth + 1, sub_cap) && excludes_impl(x.args[2], b, depth + 1, sub_cap);
        break;
    default:
        break;
    }
    if (r) {
        excludes_memo[key] = 1;
        if (depth_ > 0)
            provisional.push_back({&excludes_memo, key});
    } else {
        if (sub_cap)
            hit_cap = true;
        const uint8_t enc = uint8_t(2 + (sub_cap ? depth : 0));
        uint8_t& slot = excludes_memo[key];
        if (!slot || enc < slot)
            slot = enc;
    }
    return r;
}

bool LaneForm::excludes(ValueId e, ValueId b, int depth) {
    bool cap = false;
    return excludes_impl(e, b, depth, cap);
}

// A block that only returns: no live Phi or operation, its terminator a return.
bool LaneForm::bare_return(BlockId x) const {
    if (x >= nb())
        return false;
    const IrBlock& X = ir.blocks[x];
    if (!X.term || I(X.term).op != Op::Return)
        return false;
    for (ValueId id : X.phis)
        if (live[id] && !(I(id).flags & IF_Dead))
            return false;
    for (ValueId id : X.body)
        if (live[id] && !(I(id).flags & IF_Dead))
            return false;
    return true;
}

// Within m, or within what m is in a wave that takes its branch (a factor of class W or below is set in every lane
// there: m without it).
bool LaneForm::within_branch(ValueId e, ValueId m) {
    for (int depth = 0; m && depth < 16; depth++) {
        if (within(e, m))
            return true;
        const IrInst& x = I(m);
        if (x.op == Op::MaskAnd && cls[x.args[1]] <= C_W)
            m = x.args[0];
        else if (x.op == Op::MaskAnd && cls[x.args[0]] <= C_W)
            m = x.args[1];
        else if (x.op == Op::MaskAndN2 && cls[x.args[1]] <= C_W)
            m = x.args[0];
        else
            return false;
    }
    return false;
}

// The own bit of mask or boolean x is the same in every invocation whose bit of p is set.
bool LaneForm::uniform_over_impl(ValueId x, ValueId p, int depth, bool& hit_cap) {
    const uint8_t lim = half_mode ? C_H : C_W;
    if (x == p || cls[x] <= lim)
        return true;
    if (!x || !p)
        return false;
    const uint64_t key = uint64_t(x) << 32 | p;
    if (const uint8_t* mp = uniform_over_memo.find(key)) {
        if (*mp == 1)
            return true;
        const int fd = int(*mp) - 2;
        if (depth >= fd) {
            if (fd > 0)
                hit_cap = true;
            return false;
        }
    }
    bool r = false;
    bool sub_cap = false;
    const IrInst& i = I(x);
    if (same(x, p) || (i.ty == Ty::B1 && I(p).ty == Ty::Mask && bit_equal(x, p)) ||
        (I(p).ty == Ty::B1 && i.ty == Ty::Mask && bit_equal(p, x)) || given_on(x, p)) {
        r = true;
    } else if ((i.ty == Ty::Mask || i.ty == Ty::B1) && (within(p, x) || excludes(p, x) || excludes(x, p))) {
        r = true;
    } else if (i.ty == Ty::B1 && under(x, p) <= lim) { // a lane's boolean the same in every lane of p
        r = true;
    } else if (depth > 32) {
        sub_cap = true;
    } else {
        switch (i.op) {
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::MaskSelect:
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::LNot:
        case Op::Copy:
            r = true;
            for (ValueId a : i.args)
                if (a && !uniform_over_impl(a, p, depth + 1, sub_cap)) {
                    r = false;
                    break;
                }
            break;
        case Op::Select:
            if (i.ty == Ty::B1) {
                r = true;
                for (ValueId a : i.args)
                    if (a && !uniform_over_impl(a, p, depth + 1, sub_cap)) {
                        r = false;
                        break;
                    }
            }
            break;
        case Op::Phi:
            // An acyclic wave-uniform merge Phi: every lane of the wave enters from the same predecessor edge, so x is
            // uniform over p when every arm is uniform over p (or over the matching arm of a parallel Phi p in the same
            // merge block).
            if ((i.ty == Ty::Mask || i.ty == Ty::B1) && !i.extra.empty() && phi_by_wave(x)) {
                const IrInst& pi = I(p);
                const bool parallel_p = (pi.op == Op::Phi && pi.block == i.block && !pi.extra.empty());
                r = true;
                for (size_t k = 0; k + 1 < i.extra.size(); k += 2) {
                    ValueId target_p = p;
                    if (parallel_p) {
                        target_p = 0;
                        const ValueId pred = i.extra[k + 1];
                        for (size_t j = 0; j + 1 < pi.extra.size(); j += 2)
                            if (pi.extra[j + 1] == pred) {
                                target_p = pi.extra[j];
                                break;
                            }
                        if (!target_p) {
                            r = false;
                            break;
                        }
                    }
                    if (!uniform_over_impl(i.extra[k], target_p, depth + 1, sub_cap)) {
                        r = false;
                        break;
                    }
                }
            }
            break;
        default:
            break;
        }
    }
    if (r) {
        uniform_over_memo[key] = 1;
    } else {
        if (sub_cap)
            hit_cap = true;
        const uint8_t enc = uint8_t(2 + (sub_cap ? depth : 0));
        uint8_t& slot = uniform_over_memo[key];
        if (!slot || enc < slot)
            slot = enc;
    }
    return r;
}

bool LaneForm::uniform_over(ValueId x, ValueId p, int depth) {
    bool cap = false;
    return uniform_over_impl(x, p, depth, cap);
}

// A Phi every lane of a wave takes the same edge into: no branch whose sides meet at its block differs between the
// lanes (sync), and none of its edges is a loop's back edge (a lane would go round with the wave).
bool LaneForm::phi_by_wave(ValueId v) const {
    const IrInst& x = I(v);
    const uint8_t lim = half_mode ? C_H : C_W;
    if (sync[x.block] > lim)
        return false;
    for (size_t k = 0; k + 1 < x.extra.size(); k += 2)
        if (dominates(x.block, BlockId(x.extra[k + 1])))
            return false;
    return true;
}

uint8_t LaneForm::under(ValueId v, ValueId e, int depth) {
    if (given_on(v, e))
        return C_W; // a stage shows it the same in every lane of a mask e lies within
    const uint8_t lim = half_mode ? C_H : C_W;
    if (cls[v] <= lim || depth > 64)
        return cls[v];
    if (!can_narrow_ready)
        compute_can_narrow_under();
    if (v < can_narrow_under.size() && !can_narrow_under[v])
        return C_V;
    const IrInst& x = I(v);
    if (x.op == Op::Phi && !phi_by_wave(v))
        return cls[v];
    if (x.op == Op::ReadFirstLane || x.op == Op::MaskAny || x.op == Op::MaskFromLane || is_cross_lane(x.op) ||
        x.op == Op::MbcntLo || x.op == Op::MbcntHi || x.op == Op::Entry)
        return cls[v];
    const uint64_t key = uint64_t(v) << 32 | e;
    if (const uint8_t* p = under_memo.find(key))
        return *p;
    uint8_t c = C_U;
    if (x.op == Op::LaneSelect && within(e, x.args[0]))
        c = under(x.args[1], e, depth + 1);
    else if (x.op == Op::LaneSelect && excludes(e, x.args[0]))
        c = under(x.args[2], e, depth + 1); // no lane of e writes: the old value
    else if (x.op == Op::Select && within(e, x.args[0]))
        c = under(x.args[1], e, depth + 1);
    else if (x.op == Op::Select && excludes(e, x.args[0]))
        c = under(x.args[2], e, depth + 1);
    else if (x.op == Op::LAnd && (excludes(e, x.args[0]) || excludes(e, x.args[1])))
        c = C_U; // false in every lane of e
    else if (x.op == Op::LAnd && within(e, x.args[0]))
        c = under(x.args[1], e, depth + 1);
    else if (x.op == Op::LAnd && within(e, x.args[1]))
        c = under(x.args[0], e, depth + 1);
    else if (x.op == Op::LOr && (within(e, x.args[0]) || within(e, x.args[1])))
        c = C_U; // true in every lane of e
    else if (x.op == Op::LOr && excludes(e, x.args[0]))
        c = under(x.args[1], e, depth + 1);
    else if (x.op == Op::LOr && excludes(e, x.args[1]))
        c = under(x.args[0], e, depth + 1);
    else if (x.op == Op::MaskLaneBit && (within(e, x.args[0]) || excludes(e, x.args[0])))
        c = C_U; // constant true/false in every lane of e
    else if (x.op == Op::LdsRead || x.op == Op::LdsAtomic || is_store(x.op) ||
             (stores && is_load(x.op) && !load_unchanged(v)))
        c = C_V; // memory another lane may have written
    else
        operands(x, [&](ValueId a, size_t) {
            if (c > lim)
                return;
            const uint8_t y = under(a, e, depth + 1);
            c = cjoin(c, y);
        });
    return under_memo[key] = c;
}

} // namespace xlat::ir
