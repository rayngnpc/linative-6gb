// Post-exec B1/Mask CSE, subsumed LaneSelect collapse, and dominated MaskAny folding
// (split from pass_exec_rbw.cpp).
#include "pass_exec_rbw_helpers.h"
#include "pass_exec_rbw_internal.h"
#include "pass_regions_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

namespace {

struct CseKey {
    uint8_t op;
    ValueId a0;
    ValueId a1;
    bool operator==(const CseKey& o) const = default;
};

struct CseHash {
    size_t operator()(const CseKey& k) const noexcept {
        uint64_t h = (uint64_t(k.op) << 56) ^ (uint64_t(k.a0) << 28) ^ uint64_t(k.a1);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return size_t(h);
    }
};

struct CseEvalResult {
    bool is_dom_pure = false;
    bool is_local_conv = false;
    Op key_op = Op::Nop;
    ValueId a0 = 0;
    ValueId a1 = 0;
    ValueId fold_r = 0;
};

struct B1MaskCse {
    IrModule& m;
    const Cfg& g;
    std::vector<std::vector<BlockId>> dom_children;
    std::vector<ValueId> rep;
    bool changed = false;

    B1MaskCse(IrModule& mod, const Cfg& cfg) : m(mod), g(cfg), dom_children(mod.blocks.size()) {
        const uint32_t nb = uint32_t(m.blocks.size());
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || b == m.rpo[0])
                continue;
            const uint32_t id = g.blocks[b].idom;
            if (id < nb && id != b && !m.blocks[id].dead)
                dom_children[id].push_back(b);
        }
    }

    ValueId resolve(ValueId v) const {
        for (uint32_t step = 0; v && step < 32; ++step) {
            if (v < rep.size() && rep[v] && rep[v] != v) {
                v = rep[v];
                continue;
            }
            if (v < m.insts.size() && m.insts[v].op == Op::Copy && m.insts[v].args[0]) {
                v = m.insts[v].args[0];
                continue;
            }
            break;
        }
        return v;
    }

    ValueId peel_b1_not_res(ValueId v) const {
        v = resolve(v);
        if (!v || v >= m.insts.size())
            return 0;
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::LNot && vi.args[0])
            return resolve(vi.args[0]);
        if (vi.op == Op::LXor && vi.args[0] && vi.args[1]) {
            const ValueId x0 = resolve(vi.args[0]), x1 = resolve(vi.args[1]);
            bool c = false;
            if (m.is_const_bool(x0, c) && c)
                return x1;
            if (m.is_const_bool(x1, c) && c)
                return x0;
        }
        return 0;
    }

    ValueId peel_mask_not_res(ValueId v) const {
        v = resolve(v);
        if (!v || v >= m.insts.size())
            return 0;
        const IrInst& vi = m.insts[v];
        if (vi.op == Op::MaskNot && vi.args[0])
            return resolve(vi.args[0]);
        if (vi.op == Op::MaskXor && vi.args[0] && vi.args[1]) {
            const ValueId x0 = resolve(vi.args[0]), x1 = resolve(vi.args[1]);
            bool c = false;
            if (m.is_const_mask(x0, c) && c)
                return x1;
            if (m.is_const_mask(x1, c) && c)
                return x0;
        }
        if (vi.op == Op::MaskAndN2 && vi.args[0] && vi.args[1]) {
            const ValueId x0 = resolve(vi.args[0]), x1 = resolve(vi.args[1]);
            bool c = false;
            if (m.is_const_mask(x0, c) && c)
                return x1;
        }
        return 0;
    }

    void set_rep(ValueId id, ValueId r) {
        if (rep.size() < m.insts.size())
            rep.resize(m.insts.size(), 0);
        rep[id] = r;
        m.insts[id].flags |= IF_Dead;
        changed = true;
    }

    CseEvalResult eval_b1_op(Op op, ValueId raw0, ValueId raw1) {
        CseEvalResult r;
        r.key_op = op;
        switch (op) {
        case Op::LNot:
            if (raw0) {
                r.a0 = resolve(raw0);
                bool cb = false;
                if (m.is_const_bool(r.a0, cb))
                    r.fold_r = m.cbool(!cb);
                else if (ValueId inner = peel_b1_not_res(r.a0))
                    r.fold_r = inner;
                else
                    r.is_dom_pure = true;
            }
            break;
        case Op::LXor:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                const bool k0 = m.is_const_bool(r.a0, c0);
                const bool k1 = m.is_const_bool(r.a1, c1);
                if (r.a0 == r.a1) {
                    r.fold_r = m.cbool(false);
                } else if (k0 && !c0) {
                    r.fold_r = r.a1;
                } else if (k1 && !c1) {
                    r.fold_r = r.a0;
                } else if (k0 && c0) {
                    if (k1)
                        r.fold_r = m.cbool(!c1);
                    else if (ValueId inner = peel_b1_not_res(r.a1))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::LNot;
                        r.a0 = r.a1;
                        r.a1 = 0;
                    }
                } else if (k1 && c1) {
                    if (ValueId inner = peel_b1_not_res(r.a0))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::LNot;
                        r.a1 = 0;
                    }
                } else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::LAnd:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                if (r.a0 == r.a1)
                    r.fold_r = r.a0;
                else if (m.is_const_bool(r.a0, c0))
                    r.fold_r = c0 ? r.a1 : m.cbool(false);
                else if (m.is_const_bool(r.a1, c1))
                    r.fold_r = c1 ? r.a0 : m.cbool(false);
                else if (peel_b1_not_res(r.a0) == r.a1 || peel_b1_not_res(r.a1) == r.a0)
                    r.fold_r = m.cbool(false);
                else if (pred_implies(m, r.a0, r.a1) || pred::b1_implies_deep(m, r.a0, r.a1))
                    r.fold_r = r.a0;
                else if (pred_implies(m, r.a1, r.a0) || pred::b1_implies_deep(m, r.a1, r.a0))
                    r.fold_r = r.a1;
                else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::LOr:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                if (r.a0 == r.a1)
                    r.fold_r = r.a0;
                else if (m.is_const_bool(r.a0, c0))
                    r.fold_r = c0 ? m.cbool(true) : r.a1;
                else if (m.is_const_bool(r.a1, c1))
                    r.fold_r = c1 ? m.cbool(true) : r.a0;
                else if (peel_b1_not_res(r.a0) == r.a1 || peel_b1_not_res(r.a1) == r.a0)
                    r.fold_r = m.cbool(true);
                else if (pred_implies(m, r.a0, r.a1) || pred::b1_implies_deep(m, r.a0, r.a1))
                    r.fold_r = r.a1;
                else if (pred_implies(m, r.a1, r.a0) || pred::b1_implies_deep(m, r.a1, r.a0))
                    r.fold_r = r.a0;
                else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        default:
            break;
        }
        return r;
    }

    CseEvalResult eval_mask_op(Op op, ValueId id, ValueId raw0, ValueId raw1) {
        CseEvalResult r;
        r.key_op = op;
        switch (op) {
        case Op::MaskNot:
            if (raw0) {
                r.a0 = resolve(raw0);
                bool cm = false;
                if (m.is_const_mask(r.a0, cm))
                    r.fold_r = m.cmask(!cm);
                else if (ValueId inner = peel_mask_not_res(r.a0))
                    r.fold_r = inner;
                else
                    r.is_dom_pure = true;
            }
            break;
        case Op::MaskLaneBit:
            if (raw0) {
                r.a0 = resolve(raw0);
                bool cm = false;
                if (m.is_const_mask(r.a0, cm))
                    r.fold_r = m.cbool(cm);
                else
                    r.is_dom_pure = true;
            }
            break;
        case Op::MaskXor:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                const bool k0 = m.is_const_mask(r.a0, c0);
                const bool k1 = m.is_const_mask(r.a1, c1);
                if (r.a0 == r.a1) {
                    r.fold_r = m.cmask(false);
                } else if (k0 && !c0) {
                    r.fold_r = r.a1;
                } else if (k1 && !c1) {
                    r.fold_r = r.a0;
                } else if (k0 && c0) {
                    if (k1)
                        r.fold_r = m.cmask(!c1);
                    else if (ValueId inner = peel_mask_not_res(r.a1))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::MaskNot;
                        r.a0 = r.a1;
                        r.a1 = 0;
                    }
                } else if (k1 && c1) {
                    if (ValueId inner = peel_mask_not_res(r.a0))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::MaskNot;
                        r.a1 = 0;
                    }
                } else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::MaskAnd:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                if (r.a0 == r.a1)
                    r.fold_r = r.a0;
                else if (m.is_const_mask(r.a0, c0))
                    r.fold_r = c0 ? r.a1 : m.cmask(false);
                else if (m.is_const_mask(r.a1, c1))
                    r.fold_r = c1 ? r.a0 : m.cmask(false);
                else if (peel_mask_not_res(r.a0) == r.a1 || peel_mask_not_res(r.a1) == r.a0)
                    r.fold_r = m.cmask(false);
                else if (mask_implies(m, r.a0, r.a1))
                    r.fold_r = r.a0;
                else if (mask_implies(m, r.a1, r.a0))
                    r.fold_r = r.a1;
                else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::MaskOr:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                if (r.a0 == r.a1)
                    r.fold_r = r.a0;
                else if (m.is_const_mask(r.a0, c0))
                    r.fold_r = c0 ? m.cmask(true) : r.a1;
                else if (m.is_const_mask(r.a1, c1))
                    r.fold_r = c1 ? m.cmask(true) : r.a0;
                else if (peel_mask_not_res(r.a0) == r.a1 || peel_mask_not_res(r.a1) == r.a0)
                    r.fold_r = m.cmask(true);
                else if (mask_implies(m, r.a0, r.a1))
                    r.fold_r = r.a1;
                else if (mask_implies(m, r.a1, r.a0))
                    r.fold_r = r.a0;
                else {
                    if (r.a0 > r.a1)
                        std::swap(r.a0, r.a1);
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::MaskAndN2:
            if (raw0 && raw1) {
                r.a0 = resolve(raw0);
                r.a1 = resolve(raw1);
                bool c0 = false, c1 = false;
                const bool k0 = m.is_const_mask(r.a0, c0);
                const bool k1 = m.is_const_mask(r.a1, c1);
                if (r.a0 == r.a1 || (k0 && !c0) || (k1 && c1)) {
                    r.fold_r = m.cmask(false);
                } else if (k1 && !c1) {
                    r.fold_r = r.a0;
                } else if (k0 && c0) {
                    if (ValueId inner = peel_mask_not_res(r.a1))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::MaskNot;
                        r.a0 = r.a1;
                        r.a1 = 0;
                    }
                } else if (ValueId inner = peel_mask_not_res(r.a1)) {
                    if (r.a0 == inner || mask_implies(m, r.a0, inner))
                        r.fold_r = r.a0;
                    else if (mask_implies(m, inner, r.a0))
                        r.fold_r = inner;
                    else {
                        r.is_dom_pure = true;
                        r.key_op = Op::MaskAnd;
                        r.a1 = inner;
                        if (r.a0 > r.a1)
                            std::swap(r.a0, r.a1);
                    }
                } else {
                    r.is_dom_pure = true;
                }
            }
            break;
        case Op::MaskFromLane:
        case Op::MaskWqm:
            if (raw0) {
                r.is_local_conv = true;
                r.a0 = resolve(raw0);
            }
            break;
        case Op::MaskAny:
            if (raw0) {
                r.is_local_conv = true;
                r.a0 = resolve(raw0);
                r.a1 = m.insts[id].flags & (IF_QuadOutsideZero | IF_QuadOutsideOne | IF_PerLane);
            }
            break;
        default:
            break;
        }
        return r;
    }

    bool run_round() {
        rep.assign(m.insts.size(), 0);
        changed = false;

        std::unordered_map<CseKey, ValueId, CseHash> dom_map;
        std::vector<CseKey> undo_keys;
        std::vector<std::pair<BlockId, size_t>> stk;
        stk.push_back({m.rpo[0], SIZE_MAX}); // SIZE_MAX => entering block

        while (!stk.empty()) {
            auto [b, mark] = stk.back();
            stk.pop_back();
            if (mark != SIZE_MAX) {
                while (undo_keys.size() > mark) {
                    dom_map.erase(undo_keys.back());
                    undo_keys.pop_back();
                }
                continue;
            }
            const size_t save_mark = undo_keys.size();
            stk.push_back({b, save_mark});

            std::unordered_map<CseKey, ValueId, CseHash> local_map;
            const auto body_copy = m.blocks[b].body;
            for (ValueId id : body_copy) {
                if (m.insts[id].flags & IF_Dead)
                    continue;
                const Op op = m.insts[id].op;
                if (!is_pure_op(op)) {
                    local_map.clear();
                    continue;
                }
                const ValueId raw0 = m.insts[id].args[0];
                const ValueId raw1 = m.insts[id].args[1];
                const CseEvalResult ev = (op == Op::LNot || op == Op::LXor || op == Op::LAnd || op == Op::LOr)
                                             ? eval_b1_op(op, raw0, raw1)
                                             : eval_mask_op(op, id, raw0, raw1);
                if (ev.fold_r) {
                    set_rep(id, ev.fold_r);
                } else if (ev.is_dom_pure) {
                    const CseKey k{uint8_t(ev.key_op), ev.a0, ev.a1};
                    if (auto it = dom_map.find(k); it != dom_map.end()) {
                        set_rep(id, it->second);
                    } else {
                        dom_map.emplace(k, id);
                        undo_keys.push_back(k);
                    }
                } else if (ev.is_local_conv) {
                    const CseKey k{uint8_t(ev.key_op), ev.a0, ev.a1};
                    if (auto it = local_map.find(k); it != local_map.end()) {
                        set_rep(id, it->second);
                    } else {
                        local_map.emplace(k, id);
                    }
                }
            }
            // Push children in reverse order so first child is processed first.
            const auto& ch = dom_children[b];
            for (size_t i = ch.size(); i-- > 0;)
                stk.push_back({ch[i], SIZE_MAX});
        }

        if (!changed)
            return false;
        apply_replacements(m, rep);
        return true;
    }
};

struct DominatedMaskAnyFolder {
    IrModule& m;
    const Cfg& g;
    uint32_t nb;
    bool has_unif;
    bool native_pixel;
    Scope min_u_scope;
    std::vector<uint8_t> in_lifted;
    std::vector<std::vector<ValueId>> known_nz;
    std::vector<std::vector<ValueId>> known_z;
    std::vector<uint32_t> inst_pos;
    std::vector<uint8_t> qu_mask;

    DominatedMaskAnyFolder(IrModule& mod, const Cfg& cfg)
        : m(mod), g(cfg), nb(uint32_t(mod.blocks.size())), has_unif((mod.passes_run & Pass_Uniformity) != 0),
          native_pixel(mod.stage == Stage::pixel && !mod.compute_shell && mod.quad_sound),
          min_u_scope((mod.stage == Stage::pixel && !mod.compute_shell)
                          ? Scope::Quad
                          : ((mod.wave == 64) ? Scope::ConsoleWave : Scope::Subgroup)) {}

    bool is_per_lane_branch(const IrInst& tm) const {
        if (tm.op != Op::CondBranch)
            return false;
        if (tm.flags & IF_ExecBranchLifted)
            return true;
        if (m.stage == Stage::pixel && tm.args[0]) {
            ValueId c = strip_copy(m, tm.args[0]);
            if (c && m.insts[c].op == Op::LNot && m.insts[c].args[0])
                c = strip_copy(m, m.insts[c].args[0]);
            if (c && m.insts[c].op == Op::MaskAny && (m.insts[c].flags & IF_PerLane))
                return true;
        }
        return false;
    }

    // Exclude blocks strictly inside an already-lifted per-lane branch (e.g. per-lane RayQuery loop or pixel
    // IF_PerLane branch) so convergence facts from outside a diverged region are never assumed inside it.
    void mark_lifted_regions() {
        const std::vector<uint32_t> ipdom = regions_detail::compute_ipdom(m);
        in_lifted.assign(nb, 0);
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || !m.blocks[b].term)
                continue;
            const IrInst& tm = m.insts[m.blocks[b].term];
            if (!is_per_lane_branch(tm))
                continue;
            const uint32_t stop = b < ipdom.size() ? ipdom[b] : nb;
            std::vector<BlockId> stk;
            for (BlockId s : m.blocks[b].succs)
                if (s < nb && s != stop && !m.blocks[s].dead && !in_lifted[s]) {
                    in_lifted[s] = 1;
                    stk.push_back(s);
                }
            while (!stk.empty()) {
                const BlockId x = stk.back();
                stk.pop_back();
                for (BlockId s : m.blocks[x].succs)
                    if (s < nb && s != stop && !m.blocks[s].dead && !in_lifted[s]) {
                        in_lifted[s] = 1;
                        stk.push_back(s);
                    }
            }
        }
    }

    // Track dominating non-zero and zero masks along the dominator tree outside lifted regions.
    void compute_dom_known_masks() {
        known_nz.assign(nb, {});
        known_z.assign(nb, {});
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead || b == m.rpo[0] || in_lifted[b])
                continue;
            const uint32_t id = g.blocks[b].idom;
            if (id < nb && id != b && !in_lifted[id]) {
                known_nz[b] = known_nz[id];
                known_z[b] = known_z[id];
            }
            if (m.blocks[b].preds.size() == 1) {
                const BlockId p = m.blocks[b].preds[0];
                if (p < nb && !in_lifted[p] && m.blocks[p].term) {
                    const IrInst& tm = m.insts[m.blocks[p].term];
                    if (tm.op == Op::CondBranch && !is_per_lane_branch(tm) && tm.args[0]) {
                        const BlockId t = cbranch_taken(tm.imm), f = cbranch_fall(tm.imm);
                        if (t != f) {
                            ValueId c = strip_copy(m, tm.args[0]);
                            bool neg = false;
                            if (c && m.insts[c].op == Op::LNot && m.insts[c].args[0]) {
                                neg = true;
                                c = strip_copy(m, m.insts[c].args[0]);
                            }
                            if (c && m.insts[c].op == Op::MaskAny && m.insts[c].args[0] &&
                                (m.stage != Stage::pixel ||
                                 ((m.insts[c].flags & IF_QuadOutsideZero) && !(m.insts[c].flags & IF_QuadOutsideOne) &&
                                  !(m.insts[c].flags & IF_PerLane)))) {
                                const ValueId dom_m = strip_copy(m, m.insts[c].args[0]);
                                const bool is_nz_edge = (!neg && b == t) || (neg && b == f);
                                auto& dst = is_nz_edge ? known_nz[b] : known_z[b];
                                if (dom_m && std::find(dst.begin(), dst.end(), dom_m) == dst.end())
                                    dst.push_back(dom_m);
                            }
                        }
                    }
                }
            }
        }
    }

    // True iff every lane set in `dom_m` is also set in `x` (`dom_m => x`).
    bool mask_covers_dom(ValueId dom_m, ValueId x, int depth) const {
        if (!dom_m || !x || depth > 8)
            return false;
        dom_m = strip_copy(m, dom_m);
        x = strip_copy(m, x);
        if (dom_m == x || mask_implies(m, dom_m, x))
            return true;
        const IrInst& xi = m.insts[x];
        if (xi.op == Op::MaskAnd && xi.args[0] && xi.args[1])
            return mask_covers_dom(dom_m, xi.args[0], depth + 1) && mask_covers_dom(dom_m, xi.args[1], depth + 1);
        if (xi.op == Op::MaskFromLane && xi.args[0])
            return mask_bit_implies_pred(m, dom_m, xi.args[0]) || pred::mask_bit_implies_b1_deep(m, dom_m, xi.args[0]);
        return false;
    }

    bool is_wave_uniform_b1(ValueId v, ValueId use_id) const {
        v = strip_copy(m, v);
        if (!v || v >= m.insts.size() || (m.insts[v].flags & IF_Dead))
            return false;
        const IrInst& vi = m.insts[v];
        return vi.ty == Ty::B1 && vi.scope >= min_u_scope && val_dom_inst(m, g, inst_pos, v, use_id);
    }

    // Extract wave-uniform B1 `u` when `x === M_base & u` on every lane with `dom_m => M_base`.
    ValueId extract_uniform_factor(ValueId dom_m, ValueId x, ValueId use_id, int depth) const {
        if (!dom_m || !x || depth > 8)
            return 0;
        x = strip_copy(m, x);
        const IrInst& xi = m.insts[x];
        if (xi.op == Op::MaskFromLane && xi.args[0]) {
            const ValueId b1 = strip_copy(m, xi.args[0]);
            if (is_wave_uniform_b1(b1, use_id))
                return b1;
            const IrInst& bi = m.insts[b1];
            if (bi.op == Op::LAnd && bi.args[0] && bi.args[1]) {
                const ValueId b0 = strip_copy(m, bi.args[0]);
                const ValueId b2 = strip_copy(m, bi.args[1]);
                if (is_wave_uniform_b1(b0, use_id) &&
                    (mask_bit_implies_pred(m, dom_m, b2) || pred::mask_bit_implies_b1_deep(m, dom_m, b2)))
                    return b0;
                if (is_wave_uniform_b1(b2, use_id) &&
                    (mask_bit_implies_pred(m, dom_m, b0) || pred::mask_bit_implies_b1_deep(m, dom_m, b0)))
                    return b2;
            }
            return 0;
        }
        if (xi.op == Op::MaskAnd && xi.args[0] && xi.args[1]) {
            if (mask_covers_dom(dom_m, xi.args[0], 0))
                if (ValueId u = extract_uniform_factor(dom_m, xi.args[1], use_id, depth + 1))
                    return u;
            if (mask_covers_dom(dom_m, xi.args[1], 0))
                if (ValueId u = extract_uniform_factor(dom_m, xi.args[0], use_id, depth + 1))
                    return u;
        }
        return 0;
    }

    // True iff every lane executing `use_id` is guaranteed to have its own bit set in mask `x`.
    // Holds even inside diverged/lifted blocks because any dominating MaskFromLane(true) executed on every lane
    // reaching `use_id`.
    bool mask_always_contains_self(ValueId x, ValueId use_id, int depth) const {
        if (!x || depth > 8)
            return false;
        x = strip_copy(m, x);
        bool cm = false;
        if (m.is_const_mask(x, cm))
            return cm;
        const IrInst& xi = m.insts[x];
        if (xi.op == Op::MaskFromLane && xi.args[0]) {
            bool cb = false;
            if (m.is_const_bool(strip_copy(m, xi.args[0]), cb) && cb && val_dom_inst(m, g, inst_pos, x, use_id))
                return true;
            return false;
        }
        if (xi.op == Op::MaskAnd && xi.args[0] && xi.args[1])
            return mask_always_contains_self(xi.args[0], use_id, depth + 1) &&
                   mask_always_contains_self(xi.args[1], use_id, depth + 1);
        if (xi.op == Op::MaskOr && xi.args[0] && xi.args[1])
            return mask_always_contains_self(xi.args[0], use_id, depth + 1) ||
                   mask_always_contains_self(xi.args[1], use_id, depth + 1);
        return false;
    }

    // For native Stage::pixel, compute quad-uniform Ty::Mask values (all 4 lanes in every 2x2 quad identical) so
    // quad-uniform MaskAny(M) can drop its redundant quad vote (IF_PerLane).
    void compute_quad_uniform_masks() {
        if (!native_pixel || !has_unif)
            return;
        const size_t ni = m.insts.size();
        qu_mask.assign(ni, 0);
        for (size_t i = 1; i < ni; ++i) {
            const IrInst& d = m.insts[i];
            if ((d.flags & IF_Dead) || d.ty != Ty::Mask || d.scope < Scope::Quad)
                continue;
            switch (d.op) {
            case Op::MaskConst:
            case Op::MaskWqm:
            case Op::Copy:
            case Op::MaskNot:
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
            case Op::MaskSelect:
            case Op::MaskFromLane:
            case Op::Phi:
                qu_mask[i] = 1;
                break;
            default:
                break;
            }
        }
        auto is_qu_b1 = [&](ValueId v) -> bool {
            v = strip_copy(m, v);
            if (!v || v >= ni)
                return false;
            const IrInst& d = m.insts[v];
            return !(d.flags & IF_Dead) && d.ty == Ty::B1 && d.scope >= Scope::Quad && d.op != Op::MaskAny;
        };
        auto eval_qu = [&](ValueId id) -> bool {
            const IrInst& d = m.insts[id];
            switch (d.op) {
            case Op::MaskConst:
            case Op::MaskWqm:
                return d.scope >= Scope::Quad;
            case Op::Copy:
            case Op::MaskNot:
                return d.args[0] < ni && qu_mask[d.args[0]] != 0;
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskXor:
            case Op::MaskAndN2:
                return d.args[0] < ni && d.args[1] < ni && qu_mask[d.args[0]] && qu_mask[d.args[1]];
            case Op::MaskSelect:
                return is_qu_b1(d.args[0]) && d.args[1] < ni && d.args[2] < ni && qu_mask[d.args[1]] &&
                       qu_mask[d.args[2]];
            case Op::MaskFromLane:
                return is_qu_b1(d.args[0]);
            case Op::Phi:
                if (d.scope < Scope::Quad || d.extra.empty())
                    return false;
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    if (d.extra[k] >= ni || !qu_mask[d.extra[k]])
                        return false;
                return true;
            default:
                return false;
            }
        };
        for (int it = 0; it < 64; ++it) {
            bool dropped = false;
            for (size_t i = 1; i < ni; ++i) {
                if (qu_mask[i] && !eval_qu(ValueId(i))) {
                    qu_mask[i] = 0;
                    dropped = true;
                }
            }
            if (!dropped)
                break;
        }
    }

    bool fold_and_cleanup() {
        std::vector<ValueId> rep;
        bool changed = false;
        bool flag_changed = false;
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                const uint32_t flags = m.insts[id].flags;
                const Op op = m.insts[id].op;
                const ValueId a0 = m.insts[id].args[0];
                if ((flags & IF_Dead) || op != Op::MaskAny || !a0)
                    continue;
                const ValueId mv = strip_copy(m, a0);
                bool all = false;
                if (m.is_const_mask(mv, all))
                    continue;
                if (m.stage == Stage::pixel && (!(flags & IF_QuadOutsideZero) || (flags & IF_QuadOutsideOne)))
                    continue;
                ValueId replacement = 0;
                if (mask_always_contains_self(mv, id, 0)) {
                    replacement = m.cbool(true);
                } else if (!in_lifted[b]) {
                    for (ValueId dom_m : known_nz[b]) {
                        if (mask_covers_dom(dom_m, mv, 0)) {
                            replacement = m.cbool(true);
                            break;
                        }
                        if (has_unif) {
                            if (ValueId u = extract_uniform_factor(dom_m, mv, id, 0)) {
                                replacement = u;
                                break;
                            }
                        }
                    }
                    if (!replacement) {
                        for (ValueId dom_z : known_z[b]) {
                            if (mask_covers_dom(mv, dom_z, 0)) {
                                replacement = m.cbool(false);
                                break;
                            }
                        }
                    }
                }
                if (replacement) {
                    if (rep.size() < m.insts.size())
                        rep.resize(m.insts.size(), 0);
                    rep[id] = replacement;
                    m.insts[id].flags |= IF_Dead;
                    changed = true;
                } else if (native_pixel && !(flags & IF_PerLane) && mv < qu_mask.size() && qu_mask[mv]) {
                    // All 4 quad bits of `mv` are identical: QuadAny(mv) === own lane bit (zero quad vote/WARPSYNC).
                    m.insts[id].flags |= IF_PerLane;
                    flag_changed = true;
                }
            }
        }

        if (changed) {
            apply_replacements(m, rep);
            // Fold any newly constant `LNot(ConstBool)` so `CondBranch` terminators immediately expose constants.
            std::vector<ValueId> nrep;
            bool any_not = false;
            for (BlockId b : m.rpo) {
                if (m.blocks[b].dead)
                    continue;
                for (ValueId id : m.blocks[b].body) {
                    const IrInst& ins = m.insts[id];
                    if ((ins.flags & IF_Dead) || ins.op != Op::LNot || !ins.args[0])
                        continue;
                    bool cb = false;
                    if (m.is_const_bool(strip_copy(m, ins.args[0]), cb)) {
                        const ValueId c = m.cbool(!cb);
                        if (nrep.size() < m.insts.size())
                            nrep.resize(m.insts.size(), 0);
                        nrep[id] = c;
                        m.insts[id].flags |= IF_Dead;
                        any_not = true;
                    }
                }
            }
            if (any_not)
                apply_replacements(m, nrep);
        }
        return changed || flag_changed;
    }
};

} // namespace

bool cse_b1_and_masks(IrModule& m, const Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (nb == 0 || m.rpo.empty() || g.blocks.size() < nb)
        return false;

    B1MaskCse cse(m, g);
    bool ever_changed = false;
    for (int round = 0; round < 3; ++round) {
        if (!cse.run_round())
            break;
        ever_changed = true;
    }
    return ever_changed;
}

bool collapse_subsumed_lane_selects(IrModule& m, const Cfg& g, PassStats* st) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (nb == 0 || m.rpo.empty())
        return false;

    bool ever_changed = false;
    for (int round = 0; round < 8; ++round) {
        const size_t ni = m.insts.size();
        std::vector<ValueId> rep(ni, 0);
        bool round_changed = false;

        auto fix = [&](ValueId v) -> ValueId {
            for (uint32_t step = 0; v && v < rep.size() && rep[v] && rep[v] != v && step < 64; ++step)
                v = rep[v];
            return v;
        };

        for (BlockId b : m.rpo) {
            const IrBlock& B = m.blocks[b];
            if (B.dead)
                continue;
            for (ValueId id : B.body) {
                IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::LaneSelect)
                    continue;
                const ValueId eb = strip_copy(m, fix(ins.args[0]));
                const ValueId nv = strip_copy(m, fix(ins.args[1]));
                const ValueId ov = fix(ins.args[2]);
                if (!eb || !nv || !ov)
                    continue;
                // Check if `ov` already equals `nv` bit-for-bit on every lane where `eb == true`:
                // walk `ov` through LaneSelect(eb_k, nv_k, old_k) chains (stepping past disjoint predicates or
                // identical `nv_k == nv`) until hitting `nv` or a subsuming `eb => eb_k` with `nv_k == nv`.
                bool subsumed = false;
                ValueId cur = strip_copy(m, ov);
                for (int depth = 0; depth < 16 && cur && cur < ni; ++depth) {
                    if (cur == nv) {
                        subsumed = true;
                        break;
                    }
                    const IrInst& ci = m.insts[cur];
                    if ((ci.flags & IF_Dead) || ci.op != Op::LaneSelect || ci.ty != ins.ty)
                        break;
                    const ValueId eb2 = strip_copy(m, fix(ci.args[0]));
                    const ValueId nv2 = strip_copy(m, fix(ci.args[1]));
                    const ValueId ov2 = strip_copy(m, fix(ci.args[2]));
                    if (nv2 == nv && (pred_implies(m, eb, eb2) || pred::b1_implies_deep(m, eb, eb2))) {
                        subsumed = true;
                        break;
                    }
                    if (nv2 == nv || b1_disjoint(m, eb, eb2)) {
                        cur = ov2;
                        continue;
                    }
                    break;
                }
                if (subsumed) {
                    rep[id] = ov;
                    ins.flags |= IF_Dead;
                    round_changed = true;
                    ever_changed = true;
                    if (st)
                        st->lane_selects_elided++;
                }
            }
        }
        if (!round_changed)
            break;
        apply_replacements(m, rep);

        // Collapse newly trivial Phis exposed by unifying identical LaneSelect arms across multi-exit cascades.
        const std::vector<uint32_t> inst_pos = build_exec_inst_pos(m);
        collapse_trivial_phis(m, g, inst_pos);
    }
    return ever_changed;
}

bool fold_dominated_mask_any(IrModule& m, const Cfg& g) {
    const uint32_t nb = uint32_t(m.blocks.size());
    if (nb == 0 || m.rpo.empty() || g.blocks.size() < nb || g.irreducible_edges != 0)
        return false;

    DominatedMaskAnyFolder folder(m, g);
    folder.mark_lifted_regions();
    folder.compute_dom_known_masks();
    folder.inst_pos = build_exec_inst_pos(m);
    folder.compute_quad_uniform_masks();
    return folder.fold_and_cleanup();
}

} // namespace xlat::ir::exec_rbw_detail
