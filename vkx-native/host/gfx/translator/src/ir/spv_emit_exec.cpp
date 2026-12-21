// Core SPIR-V emitter: WaveMode::Independent (and pixel quad-model) exec CFG truth propagation & simplification.
#include "ir_pred.h"
#include "spv_emit_internal.h"

#include <algorithm>
#include <vector>

namespace xlat::ir {

// In WaveMode::Independent (non-quad, i.e. stage != pixel), every Ty::Mask value lowers as a single per-lane bool
// (spv_wave.cpp): MaskAny(m) === MaskFromLane(m) === MaskLaneBit(m) === MaskWqm(m) === m, MaskAnd === LAnd,
// MaskOr === LOr, MaskNot === LNot, MaskAndN2(a, b) === LAnd(a, LNot(b)). Therefore a CondBranch on MaskAny(m)
// (e.g. s_cbranch_execz) proves m true for every lane reaching the body (and false on the skipped edge), which in turn
// elides redundant LaneSelects, side-effect exec_guard branches (unlocking GVN CSE across sibling stores), and
// loop-carried exec Phis. Strictly bit-exact on all lanes (including compute_shell) because every lane reaching block B
// traversed the proving CondBranch edge.
void simplify_independent_exec_cfg(IrModule& m, const Cfg& cfg, const std::vector<BlockId>& order, BlockId entry_blk,
                                   bool main_graph, bool quad_model) {
    const uint32_t nb = uint32_t(m.blocks.size());
    std::vector<uint8_t> in_graph(nb, 0);
    for (BlockId b : order)
        if (b < nb && (!main_graph || !m.blocks[b].dead))
            in_graph[b] = 1;

    auto is_per_lane_mask_any = [&](const IrInst& ins) -> bool {
        return !quad_model || ((ins.flags & IF_PerLane) && (ins.flags & IF_QuadOutsideZero));
    };

    const bool ext_pixel_facts = quad_model;
    const bool fold_empty_quad = quad_model && !m.compute_shell;
    std::vector<std::vector<ValueId>> known_true(nb), known_false(nb);
    auto add_fact = [&](auto&& self, std::vector<ValueId>& T, std::vector<ValueId>& F, ValueId v, bool truth,
                        int depth) -> bool {
        if (!v || v >= m.insts.size() || depth > 12)
            return false;
        auto& dst = truth ? T : F;
        if (std::find(dst.begin(), dst.end(), v) != dst.end())
            return false;
        dst.push_back(v);
        bool added = true;
        const IrInst& ins = m.insts[v];
        if (ins.flags & IF_Dead)
            return added;
        switch (ins.op) {
        case Op::Copy:
        case Op::MaskFromLane:
        case Op::MaskLaneBit:
            added |= self(self, T, F, ins.args[0], truth, depth + 1);
            break;
        case Op::MaskAny:
            if (!truth || is_per_lane_mask_any(ins))
                added |= self(self, T, F, ins.args[0], truth, depth + 1);
            break;
        case Op::MaskWqm:
            if (!quad_model || !truth)
                added |= self(self, T, F, ins.args[0], truth, depth + 1);
            break;
        case Op::LNot:
        case Op::MaskNot:
            added |= self(self, T, F, ins.args[0], !truth, depth + 1);
            break;
        case Op::LXor:
            if (ext_pixel_facts) {
                bool cb = false;
                if (m.is_const_bool(ins.args[0], cb) && cb)
                    added |= self(self, T, F, ins.args[1], !truth, depth + 1);
                else if (m.is_const_bool(ins.args[1], cb) && cb)
                    added |= self(self, T, F, ins.args[0], !truth, depth + 1);
            }
            break;
        case Op::MaskXor:
            if (ext_pixel_facts) {
                bool cm = false;
                if (m.is_const_mask(ins.args[0], cm) && cm)
                    added |= self(self, T, F, ins.args[1], !truth, depth + 1);
                else if (m.is_const_mask(ins.args[1], cm) && cm)
                    added |= self(self, T, F, ins.args[0], !truth, depth + 1);
            }
            break;
        case Op::LAnd:
        case Op::MaskAnd:
            if (truth) {
                added |= self(self, T, F, ins.args[0], true, depth + 1);
                added |= self(self, T, F, ins.args[1], true, depth + 1);
            }
            break;
        case Op::MaskAndN2:
            if (truth) {
                added |= self(self, T, F, ins.args[0], true, depth + 1);
                added |= self(self, T, F, ins.args[1], false, depth + 1);
            }
            break;
        case Op::LOr:
        case Op::MaskOr:
            if (!truth) {
                added |= self(self, T, F, ins.args[0], false, depth + 1);
                added |= self(self, T, F, ins.args[1], false, depth + 1);
            }
            break;
        default:
            break;
        }
        return added;
    };

    auto eval_truth = [&](auto&& self, const std::vector<ValueId>& T, const std::vector<ValueId>& F, ValueId v,
                          int depth) -> int {
        if (!v || v >= m.insts.size() || depth > 10)
            return 0;
        bool cb = false;
        if (m.is_const_bool(v, cb))
            return cb ? 1 : -1;
        if (m.is_const_mask(v, cb))
            return cb ? 1 : -1;
        if (std::find(T.begin(), T.end(), v) != T.end())
            return 1;
        if (std::find(F.begin(), F.end(), v) != F.end())
            return -1;
        const IrInst& ins = m.insts[v];
        if (ins.flags & IF_Dead)
            return 0;
        switch (ins.op) {
        case Op::Copy:
        case Op::MaskFromLane:
        case Op::MaskLaneBit:
            return self(self, T, F, ins.args[0], depth + 1);
        case Op::MaskAny: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            if (is_per_lane_mask_any(ins))
                return a;
            return a == 1 ? 1 : 0;
        }
        case Op::MaskWqm: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            if (!quad_model)
                return a;
            return a == 1 ? 1 : 0;
        }
        case Op::LNot:
        case Op::MaskNot:
            return -self(self, T, F, ins.args[0], depth + 1);
        case Op::LAnd:
        case Op::MaskAnd: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            if (a == -1)
                return -1;
            const int b = self(self, T, F, ins.args[1], depth + 1);
            if (b == -1)
                return -1;
            return (a == 1 && b == 1) ? 1 : 0;
        }
        case Op::MaskAndN2: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            if (a == -1)
                return -1;
            const int b = self(self, T, F, ins.args[1], depth + 1);
            if (b == 1)
                return -1;
            return (a == 1 && b == -1) ? 1 : 0;
        }
        case Op::LOr:
        case Op::MaskOr: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            if (a == 1)
                return 1;
            const int b = self(self, T, F, ins.args[1], depth + 1);
            if (b == 1)
                return 1;
            return (a == -1 && b == -1) ? -1 : 0;
        }
        case Op::LXor:
        case Op::MaskXor:
        case Op::MaskNe: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            const int b = self(self, T, F, ins.args[1], depth + 1);
            if (a != 0 && b != 0)
                return a != b ? 1 : -1;
            if (ext_pixel_facts && (ins.op == Op::LXor || ins.op == Op::MaskXor)) {
                auto strip_lane = [&](ValueId x) -> ValueId {
                    for (int g = 0; g < 8 && x && x < m.insts.size(); g++) {
                        const Op o = m.insts[x].op;
                        if (o != Op::Copy && o != Op::MaskFromLane && o != Op::MaskLaneBit)
                            break;
                        x = m.insts[x].args[0];
                    }
                    return x;
                };
                const ValueId sa = strip_lane(ins.args[0]), sb = strip_lane(ins.args[1]);
                auto match_list = [&](const std::vector<ValueId>& list) -> bool {
                    for (ValueId tv : list) {
                        if (!tv || tv >= m.insts.size())
                            continue;
                        const IrInst& ti = m.insts[tv];
                        if (ti.op != Op::LXor && ti.op != Op::MaskXor)
                            continue;
                        const ValueId ta = strip_lane(ti.args[0]), tb = strip_lane(ti.args[1]);
                        if ((ta == sa && tb == sb) || (ta == sb && tb == sa))
                            return true;
                    }
                    return false;
                };
                if (match_list(T))
                    return 1;
                if (match_list(F))
                    return -1;
            }
            return 0;
        }
        case Op::MaskEq: {
            const int a = self(self, T, F, ins.args[0], depth + 1);
            const int b = self(self, T, F, ins.args[1], depth + 1);
            return (a != 0 && b != 0) ? (a == b ? 1 : -1) : 0;
        }
        case Op::Select:
        case Op::LaneSelect:
        case Op::MaskSelect: {
            if (ins.ty != Ty::B1 && ins.ty != Ty::Mask)
                return 0;
            const int c = self(self, T, F, ins.args[0], depth + 1);
            if (c == 1)
                return self(self, T, F, ins.args[1], depth + 1);
            if (c == -1)
                return self(self, T, F, ins.args[2], depth + 1);
            const int t = self(self, T, F, ins.args[1], depth + 1);
            const int f = self(self, T, F, ins.args[2], depth + 1);
            return (t != 0 && t == f) ? t : 0;
        }
        default:
            return 0;
        }
    };

    auto edge_cond = [&](BlockId p, BlockId b, ValueId& out_v, bool& out_truth) -> bool {
        if (p >= nb || !in_graph[p] || !m.blocks[p].term)
            return false;
        const IrInst& tm = m.insts[m.blocks[p].term];
        if (tm.op != Op::CondBranch || !tm.args[0])
            return false;
        const BlockId tk = cbranch_taken(tm.imm), fl = cbranch_fall(tm.imm);
        if (tk == fl)
            return false;
        if (b == tk) {
            out_v = tm.args[0];
            out_truth = true;
            return true;
        }
        if (b == fl) {
            out_v = tm.args[0];
            out_truth = false;
            return true;
        }
        return false;
    };

    auto edge_truth = [&](BlockId p, BlockId b, ValueId v) -> int {
        ValueId cv = 0;
        bool ct = false;
        if (!edge_cond(p, b, cv, ct))
            return eval_truth(eval_truth, known_true[p], known_false[p], v, 0);
        // On the empty edge of a quad vote, a predicate implying membership
        // in the voted mask is false for every incoming lane of this Phi.
        if (fold_empty_quad && m.insts[v].ty == Ty::B1) {
            const ValueId cond = pred::strip_copy(m, cv);
            const ValueId negated = pred::peel_b1_not(m, cond);
            const IrInst& vote = m.insts[negated ? negated : cond];
            if (ct == bool(negated) && vote.op == Op::MaskAny && vote.block == p && (vote.flags & IF_QuadOutsideZero) &&
                !(vote.flags & IF_QuadOutsideOne) && pred::b1_implies_mask_deep(m, v, vote.args[0]))
                return -1;
        }
        std::vector<ValueId> T = known_true[p];
        std::vector<ValueId> F = known_false[p];
        add_fact(add_fact, T, F, cv, ct, 0);
        return eval_truth(eval_truth, T, F, v, 0);
    };

    // Phase 1: Dominator-tree + edge + bool/mask Phi truth propagation (up to 2 RPO passes for loop back-edges).
    for (int pass = 0; pass < 2; pass++) {
        bool any_added = false;
        for (BlockId b : order) {
            if (b >= nb || !in_graph[b])
                continue;
            if (b != entry_blk && b < cfg.blocks.size()) {
                const uint32_t idom = cfg.blocks[b].idom;
                if (idom < nb && idom != b && in_graph[idom]) {
                    for (ValueId v : known_true[idom])
                        any_added |= add_fact(add_fact, known_true[b], known_false[b], v, true, 0);
                    for (ValueId v : known_false[idom])
                        any_added |= add_fact(add_fact, known_true[b], known_false[b], v, false, 0);
                }
            }
            std::vector<BlockId> lpreds;
            for (BlockId p : m.blocks[b].preds)
                if (p < nb && in_graph[p])
                    lpreds.push_back(p);
            if (lpreds.size() == 1) {
                ValueId cv = 0;
                bool ct = false;
                if (edge_cond(lpreds[0], b, cv, ct))
                    any_added |= add_fact(add_fact, known_true[b], known_false[b], cv, ct, 0);
            } else if (lpreds.size() > 1) {
                for (ValueId pid : m.blocks[b].phis) {
                    const IrInst& pins = m.insts[pid];
                    if ((pins.flags & IF_Dead) || (pins.ty != Ty::B1 && pins.ty != Ty::Mask))
                        continue;
                    if (pins.extra.size() != m.blocks[b].preds.size() * 2)
                        continue;
                    int all_tr = 0;
                    bool ok = true;
                    bool has_non_self = false;
                    for (size_t k = 0; k < pins.extra.size(); k += 2) {
                        const ValueId vk = pins.extra[k];
                        const BlockId pk = pins.extra[k + 1];
                        if (pk >= nb || !in_graph[pk])
                            continue;
                        if (vk == pid)
                            continue;
                        has_non_self = true;
                        const int tr = edge_truth(pk, b, vk);
                        if (tr == 0 || (all_tr != 0 && tr != all_tr)) {
                            ok = false;
                            break;
                        }
                        all_tr = tr;
                    }
                    if (ok && has_non_self && all_tr != 0)
                        any_added |= add_fact(add_fact, known_true[b], known_false[b], pid, all_tr == 1, 0);
                }
            }
        }
        if (!any_added)
            break;
    }

    // Quick exit if no facts were proven anywhere in this CFG.
    bool any_facts = false;
    for (BlockId b : order)
        if (b < nb && in_graph[b] && (!known_true[b].empty() || !known_false[b].empty())) {
            any_facts = true;
            break;
        }
    if (!any_facts)
        return;

    // Phase 2: Replace provably constant B1/Mask operands and fold trivial LaneSelect/Select/bool/mask ops.
    std::vector<ValueId> rep(m.insts.size(), 0);
    auto fix = [&](ValueId v) -> ValueId {
        uint32_t guard = 0;
        while (v && v < rep.size() && rep[v] && rep[v] != v && ++guard < 64)
            v = rep[v];
        return v;
    };
    auto fold = [&](ValueId id, ValueId target) {
        target = fix(target);
        if (!target || target == id)
            return;
        if (id >= rep.size())
            rep.resize(m.insts.size(), 0);
        rep[id] = target;
        m.insts[id].flags |= IF_Dead;
    };
    auto simplify_operand = [&](BlockId b, ValueId& opnd) {
        if (!opnd)
            return;
        opnd = fix(opnd);
        if (!opnd || opnd >= m.insts.size())
            return;
        const Ty ty = m.insts[opnd].ty;
        if (ty != Ty::B1 && ty != Ty::Mask)
            return;
        bool dummy = false;
        if (ty == Ty::B1 && m.is_const_bool(opnd, dummy))
            return;
        if (ty == Ty::Mask && m.is_const_mask(opnd, dummy))
            return;
        const int tr = eval_truth(eval_truth, known_true[b], known_false[b], opnd, 0);
        if (tr == 1)
            opnd = (ty == Ty::B1) ? m.cbool(true) : m.cmask(true);
        else if (tr == -1)
            opnd = (ty == Ty::B1) ? m.cbool(false) : m.cmask(false);
    };

    // Design 5.2: preserve the exec guard of GlobalLoad (and any MaskLaneBit/Copy chain feeding it) from being folded
    // to constant true inside conditional blocks, so direct-address GlobalLoads always keep an OpSelect(exec, addr,
    // safe_word) address guard against speculative hoisting.
    std::vector<uint8_t> keep_gload_exec(m.insts.size(), 0);
    for (BlockId b : order) {
        if (b >= nb || !in_graph[b])
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::GlobalLoad || ins.extra.empty())
                continue;
            ValueId wl[16];
            size_t wn = 0;
            wl[wn++] = ins.extra[0];
            for (size_t wi = 0; wi < wn; ++wi) {
                const ValueId v = wl[wi];
                if (!v || v >= keep_gload_exec.size() || keep_gload_exec[v])
                    continue;
                keep_gload_exec[v] = 1;
                const IrInst& vi = m.insts[v];
                auto push = [&](ValueId c) {
                    if (c && wn < std::size(wl))
                        wl[wn++] = c;
                };
                switch (vi.op) {
                case Op::Copy:
                case Op::MaskLaneBit:
                case Op::MaskFromLane:
                case Op::MaskNot:
                case Op::LNot:
                    push(vi.args[0]);
                    break;
                case Op::MaskAnd:
                case Op::MaskOr:
                case Op::MaskAndN2:
                case Op::LAnd:
                case Op::LOr:
                    push(vi.args[0]);
                    push(vi.args[1]);
                    break;
                default:
                    break;
                }
            }
        }
    }

    bool any_folded = false;
    for (BlockId b : order) {
        if (b >= nb || !in_graph[b])
            continue;
        IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const Ty pty = m.insts[pid].ty;
            const size_t n_ex = m.insts[pid].extra.size();
            for (size_t k = 0; k < n_ex; k += 2)
                m.insts[pid].extra[k] = fix(m.insts[pid].extra[k]);
            if (pty != Ty::B1 && pty != Ty::Mask)
                continue;
            if (pid < keep_gload_exec.size() && keep_gload_exec[pid])
                continue;
            const int ptr = eval_truth(eval_truth, known_true[b], known_false[b], pid, 0);
            if (ptr == 1) {
                fold(pid, (pty == Ty::B1) ? m.cbool(true) : m.cmask(true));
                any_folded = true;
            } else if (ptr == -1) {
                fold(pid, (pty == Ty::B1) ? m.cbool(false) : m.cmask(false));
                any_folded = true;
            }
        }
        for (ValueId id : B.body) {
            if (m.insts[id].flags & IF_Dead)
                continue;
            // In quad_model (Stage::pixel), never rewrite operands of cross-lane/quad/sample ops using per-lane facts.
            const Op cur_op = m.insts[id].op;
            const bool skip_quad_op =
                quad_model && (cur_op == Op::MaskWqm || cur_op == Op::MaskPopCount || cur_op == Op::MaskFirstOne ||
                               (cur_op == Op::MaskAny && !is_per_lane_mask_any(m.insts[id])) || cur_op == Op::Dpp16 ||
                               cur_op == Op::Dpp8 || cur_op == Op::PermLaneX16 || cur_op == Op::DsSwizzle ||
                               cur_op == Op::DsBpermute || cur_op == Op::ReadFirstLane || cur_op == Op::ReadLane ||
                               cur_op == Op::WriteLane || cur_op == Op::ImgSample);
            const bool keep_exec_def = id < keep_gload_exec.size() && keep_gload_exec[id] != 0;
            if (!skip_quad_op && !keep_exec_def) {
                // Simplify operands (note: m.cbool/cmask may reallocate m.insts, so index m.insts[id] by id!).
                for (int k = 0; k < 4; k++) {
                    ValueId a = m.insts[id].args[k];
                    simplify_operand(b, a);
                    m.insts[id].args[k] = a;
                }
                for (size_t k = 0; k < m.insts[id].extra.size(); k++) {
                    ValueId a = m.insts[id].extra[k];
                    if (cur_op == Op::GlobalLoad && k == 0) {
                        if (a)
                            m.insts[id].extra[k] = fix(a);
                        continue;
                    }
                    simplify_operand(b, a);
                    m.insts[id].extra[k] = a;
                }
            } else {
                for (int k = 0; k < 4; k++)
                    if (m.insts[id].args[k])
                        m.insts[id].args[k] = fix(m.insts[id].args[k]);
                for (size_t k = 0; k < m.insts[id].extra.size(); k++)
                    if (m.insts[id].extra[k])
                        m.insts[id].extra[k] = fix(m.insts[id].extra[k]);
            }
            if (keep_exec_def)
                continue;
            const Op op = m.insts[id].op;
            const ValueId a0 = m.insts[id].args[0];
            const ValueId a1 = m.insts[id].args[1];
            const ValueId a2 = m.insts[id].args[2];
            bool c0 = false, c1 = false;
            ValueId folded = 0;
            switch (op) {
            case Op::Copy:
                folded = a0;
                break;
            case Op::LaneSelect:
            case Op::Select:
            case Op::MaskSelect:
                if (m.is_const_bool(a0, c0))
                    folded = c0 ? a1 : a2;
                else if (a1 && a1 == a2)
                    folded = a1;
                break;
            case Op::LNot:
                if (m.is_const_bool(a0, c0))
                    folded = m.cbool(!c0);
                break;
            case Op::LAnd:
                if (m.is_const_bool(a0, c0))
                    folded = c0 ? a1 : m.cbool(false);
                else if (m.is_const_bool(a1, c1))
                    folded = c1 ? a0 : m.cbool(false);
                break;
            case Op::LOr:
                if (m.is_const_bool(a0, c0))
                    folded = c0 ? m.cbool(true) : a1;
                else if (m.is_const_bool(a1, c1))
                    folded = c1 ? m.cbool(true) : a0;
                break;
            case Op::LXor:
                if (m.is_const_bool(a0, c0) && !c0)
                    folded = a1;
                else if (m.is_const_bool(a1, c1) && !c1)
                    folded = a0;
                break;
            case Op::MaskNot:
                if (m.is_const_mask(a0, c0))
                    folded = m.cmask(!c0);
                break;
            case Op::MaskAnd:
                if (m.is_const_mask(a0, c0))
                    folded = c0 ? a1 : m.cmask(false);
                else if (m.is_const_mask(a1, c1))
                    folded = c1 ? a0 : m.cmask(false);
                break;
            case Op::MaskOr:
                if (m.is_const_mask(a0, c0))
                    folded = c0 ? m.cmask(true) : a1;
                else if (m.is_const_mask(a1, c1))
                    folded = c1 ? m.cmask(true) : a0;
                break;
            case Op::MaskAndN2:
                if (m.is_const_mask(a1, c1))
                    folded = c1 ? m.cmask(false) : a0;
                else if (m.is_const_mask(a0, c0) && !c0)
                    folded = m.cmask(false);
                break;
            case Op::MaskFromLane:
                if (m.is_const_bool(a0, c0))
                    folded = m.cmask(c0);
                break;
            case Op::MaskLaneBit:
                if (m.is_const_mask(a0, c0))
                    folded = m.cbool(c0);
                break;
            case Op::MaskAny:
                if (m.is_const_mask(a0, c0) && (c0 || is_per_lane_mask_any(m.insts[id])))
                    folded = m.cbool(c0);
                break;
            case Op::MaskWqm:
                if (m.is_const_mask(a0, c0) && (!quad_model || c0))
                    folded = m.cmask(c0);
                break;
            default:
                break;
            }
            if (folded && folded != id) {
                fold(id, folded);
                any_folded = true;
            }
        }
        if (B.term) {
            for (int k = 0; k < 4; k++) {
                ValueId a = m.insts[B.term].args[k];
                simplify_operand(b, a);
                m.insts[B.term].args[k] = a;
            }
            for (size_t k = 0; k < m.insts[B.term].extra.size(); k++) {
                ValueId a = m.insts[B.term].extra[k];
                simplify_operand(b, a);
                m.insts[B.term].extra[k] = a;
            }
        }
    }

    if (!any_folded)
        return;

    // Phase 3: Fix up back-edge Phi uses, shell_returns, and outlined return values.
    for (BlockId b : order) {
        if (b >= nb || !in_graph[b])
            continue;
        IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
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
    if (main_graph) {
        for (ShellReturnState& sr : m.shell_returns) {
            if (sr.exec)
                sr.exec = fix(sr.exec);
            if (sr.scc)
                sr.scc = fix(sr.scc);
            for (auto& [r, v] : sr.regs)
                if (v)
                    v = fix(v);
        }
    } else {
        for (OutlinedFn& fn : m.outlined)
            if (!fn.blocks.empty() && fn.blocks[0] == entry_blk)
                for (ValueId& rv : fn.ret_vals)
                    if (rv)
                        rv = fix(rv);
    }

    // Phase 4: Conservative dead-code sweep of pure bool/mask/select/Phi ops whose uses became zero.
    auto is_swept_pure = [](Op op) {
        switch (op) {
        case Op::Phi:
        case Op::Copy:
        case Op::LaneSelect:
        case Op::Select:
        case Op::LNot:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::MaskFromLane:
        case Op::MaskLaneBit:
        case Op::MaskAny:
        case Op::MaskWqm:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::MaskSelect:
        case Op::MaskEq:
        case Op::MaskNe:
            return true;
        default:
            return false;
        }
    };
    const size_t ni = m.insts.size();
    std::vector<uint32_t> uses(ni, 0);
    auto bump = [&](ValueId v) {
        if (v && v < ni)
            uses[v]++;
    };
    for (BlockId b : order) {
        if (b >= nb || !in_graph[b])
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            if (m.insts[pid].flags & IF_Dead)
                continue;
            const auto& ex = m.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                bump(ex[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                bump(a);
            for (ValueId a : ins.extra)
                bump(a);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                bump(a);
            for (ValueId a : tm.extra)
                bump(a);
        }
    }
    if (main_graph) {
        for (const ShellReturnState& sr : m.shell_returns) {
            bump(sr.exec);
            bump(sr.scc);
            for (const auto& [r, v] : sr.regs)
                bump(v);
        }
    } else {
        for (const OutlinedFn& fn : m.outlined)
            if (!fn.blocks.empty() && fn.blocks[0] == entry_blk)
                for (ValueId rv : fn.ret_vals)
                    bump(rv);
    }
    std::vector<ValueId> wl;
    for (BlockId b : order) {
        if (b >= nb || !in_graph[b])
            continue;
        for (ValueId pid : m.blocks[b].phis)
            if (!(m.insts[pid].flags & IF_Dead) && uses[pid] == 0)
                wl.push_back(pid);
        for (ValueId id : m.blocks[b].body)
            if (!(m.insts[id].flags & IF_Dead) && uses[id] == 0 && is_swept_pure(m.insts[id].op))
                wl.push_back(id);
    }
    auto drop = [&](ValueId v) {
        if (!v || v >= ni || !uses[v])
            return;
        if (--uses[v] == 0 && !(m.insts[v].flags & IF_Dead) && is_swept_pure(m.insts[v].op))
            wl.push_back(v);
    };
    while (!wl.empty()) {
        const ValueId id = wl.back();
        wl.pop_back();
        if (m.insts[id].flags & IF_Dead)
            continue;
        m.insts[id].flags |= IF_Dead;
        if (m.insts[id].op == Op::Phi) {
            const auto& ex = m.insts[id].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                drop(ex[k]);
        } else {
            for (ValueId a : m.insts[id].args)
                drop(a);
            for (ValueId a : m.insts[id].extra)
                drop(a);
        }
    }
}

} // namespace xlat::ir
