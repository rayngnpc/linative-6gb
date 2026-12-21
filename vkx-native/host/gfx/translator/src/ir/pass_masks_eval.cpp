// Wave-mode-sound path evaluation and dead-mask join elimination (Op::MaskLo / Op::MaskHi) for pass_masks.
#include "ir_eval.h"
#include "pass_masks_internal.h"

#include <algorithm>
#include <vector>

namespace xlat::ir {

namespace {

// Wave-mode-sound constant evaluation along a single acyclic path from a MaskLo/MaskHi definition.
// Two strictly separated levels of facts:
//   1. Wave-wide facts (`penv`, `venv`, `nonzero_masks`):
//      `wave_edge_eval` returns true ONLY when `v` has the exact same known value `r` in EVERY lane of the wave
//      (U32/F32: bit pattern `r`; B1: 0/1; Mask: all-zeros `0` or all-ones `1`).
//      `nonzero_masks` tracks Ty::Mask values proven to have at least one 1 bit (`MaskAny(M) == 1`) on this path.
//   2. Active-lane facts (`ActiveFacts` derived from a guarding mask `E` in `MaskAnd(E, X)` / `MaskAndN2(E, X)`):
//      `lane_eval_under` returns true ONLY when `v` equals `r` in EVERY lane L where `E[L] == 1`.
//      This reduces `MaskAndN2(E, X)` -> `all-0` (when X==1 on E-lanes) or `E` (when X==0 on E-lanes), and
//      `MaskAnd(E, X)` -> `all-0` (when X==0 on E-lanes) or `E` (when X==1 on E-lanes), without EVER treating a
//      per-lane predicate as wave-wide!
using MaskSet = std::vector<ValueId>;

// O(1) generation-stamped + undo-trailed DFS state for wave-sound dead-mask path walks (zero copies on branches,
// O(1) lookup/update for penv, venv, nz, holds, visited; preserves exact LIFO exploration order and budgets).
struct MaskWalkState {
    std::vector<ValueId> penv_val;
    std::vector<uint32_t> penv_gen;
    std::vector<uint32_t> venv_val;
    std::vector<uint32_t> venv_gen;
    std::vector<uint32_t> nz_gen;
    std::vector<uint32_t> holds_gen;
    std::vector<ValueId> holds;
    std::vector<uint32_t> visited_gen;
    std::vector<uint8_t> on_stack;
    uint32_t gen = 1;
    bool full_opt = true;

    struct PUndo {
        ValueId k;
        uint32_t old_gen;
        ValueId old_val;
    };
    struct VUndo {
        ValueId k;
        uint32_t old_gen;
        uint32_t old_val;
    };
    std::vector<PUndo> p_undo;
    std::vector<VUndo> v_undo;
    std::vector<ValueId> nz_undo;

    struct Mark {
        size_t p, v, nz, holds;
    };

    void init(size_t ni, size_t nb) {
        penv_val.assign(ni, 0);
        penv_gen.assign(ni, 0);
        venv_val.assign(ni, 0);
        venv_gen.assign(ni, 0);
        nz_gen.assign(ni, 0);
        holds_gen.assign(ni, 0);
        visited_gen.assign(nb, 0);
        on_stack.assign(ni, 0);
        gen = 1;
    }

    void reset_path() {
        p_undo.clear();
        v_undo.clear();
        nz_undo.clear();
        holds.clear();
        if (++gen == 0) {
            std::fill(penv_gen.begin(), penv_gen.end(), 0);
            std::fill(venv_gen.begin(), venv_gen.end(), 0);
            std::fill(nz_gen.begin(), nz_gen.end(), 0);
            std::fill(holds_gen.begin(), holds_gen.end(), 0);
            std::fill(visited_gen.begin(), visited_gen.end(), 0);
            gen = 1;
        }
    }

    Mark mark() const { return {p_undo.size(), v_undo.size(), nz_undo.size(), holds.size()}; }

    void restore(Mark mk) {
        while (p_undo.size() > mk.p) {
            const PUndo u = p_undo.back();
            p_undo.pop_back();
            penv_gen[u.k] = u.old_gen;
            penv_val[u.k] = u.old_val;
        }
        while (v_undo.size() > mk.v) {
            const VUndo u = v_undo.back();
            v_undo.pop_back();
            venv_gen[u.k] = u.old_gen;
            venv_val[u.k] = u.old_val;
        }
        while (nz_undo.size() > mk.nz) {
            nz_gen[nz_undo.back()] = 0;
            nz_undo.pop_back();
        }
        while (holds.size() > mk.holds) {
            holds_gen[holds.back()] = 0;
            holds.pop_back();
        }
    }

    bool penv_find(ValueId k, ValueId& out) const {
        if (k < penv_gen.size() && penv_gen[k] == gen) {
            out = penv_val[k];
            return true;
        }
        return false;
    }
    void penv_set(ValueId k, ValueId v) {
        if (k >= penv_gen.size())
            return;
        if (penv_gen[k] == gen && penv_val[k] == v)
            return;
        p_undo.push_back({k, penv_gen[k], penv_val[k]});
        penv_gen[k] = gen;
        penv_val[k] = v;
    }
    bool venv_find(ValueId k, uint32_t& out) const {
        if (k < venv_gen.size() && venv_gen[k] == gen) {
            out = venv_val[k];
            return true;
        }
        return false;
    }
    void venv_set(ValueId k, uint32_t v) {
        if (k >= venv_gen.size())
            return;
        if (venv_gen[k] == gen && venv_val[k] == v)
            return;
        v_undo.push_back({k, venv_gen[k], venv_val[k]});
        venv_gen[k] = gen;
        venv_val[k] = v;
    }
    bool nz_has(ValueId v) const { return v < nz_gen.size() && nz_gen[v] == gen; }
    void nz_add(ValueId v) {
        if (v && v < nz_gen.size() && nz_gen[v] != gen) {
            nz_gen[v] = gen;
            nz_undo.push_back(v);
        }
    }
    bool holds_has(ValueId v) const { return v < holds_gen.size() && holds_gen[v] == gen; }
    void holds_add(ValueId v) {
        if (v && v < holds_gen.size() && holds_gen[v] != gen) {
            holds_gen[v] = gen;
            holds.push_back(v);
        }
    }
};

bool mask_set_has(const MaskSet& s, ValueId v) {
    return std::find(s.begin(), s.end(), v) != s.end();
}

void record_branch_fact(const IrModule& m, MaskWalkState& ws, ValueId cond, uint32_t val, int depth = 0);

// Record `MaskAny(mv) == 1` (plus every mask `A` where `mv <= A`, i.e. MaskAnd/MaskAndN2/MaskSelect inputs).
void record_nonzero_mask(const IrModule& m, MaskWalkState& ws, ValueId mv, int depth = 0) {
    if (!mv || mv >= m.insts.size() || depth > 16)
        return;
    ws.nz_add(mv);
    const IrInst& ins = m.insts[mv];
    if (ins.op == Op::Copy) {
        record_nonzero_mask(m, ws, ins.args[0], depth + 1);
    } else if (ins.op == Op::Phi) {
        ValueId pv = 0;
        if (ws.penv_find(mv, pv) && pv != mv)
            record_nonzero_mask(m, ws, pv, depth + 1);
    } else if (ins.op == Op::MaskAnd) {
        record_nonzero_mask(m, ws, ins.args[0], depth + 1);
        record_nonzero_mask(m, ws, ins.args[1], depth + 1);
    } else if (ins.op == Op::MaskAndN2) {
        record_nonzero_mask(m, ws, ins.args[0], depth + 1);
    } else if (ws.full_opt && ins.op == Op::MaskSelect && ins.args[0]) {
        bool ct = false, cf = false;
        if (m.is_const_mask(ins.args[2], cf) && !cf) {
            record_branch_fact(m, ws, ins.args[0], 1, depth + 1);
            record_nonzero_mask(m, ws, ins.args[1], depth + 1);
        } else if (m.is_const_mask(ins.args[1], ct) && !ct) {
            record_branch_fact(m, ws, ins.args[0], 0, depth + 1);
            record_nonzero_mask(m, ws, ins.args[2], depth + 1);
        }
    }
}

// Record wave-wide branch condition `cond == val` (0 or 1), unwinding LNot, LAnd/LOr, and MaskAny.
void record_branch_fact(const IrModule& m, MaskWalkState& ws, ValueId cond, uint32_t val, int depth) {
    if (!cond || cond >= m.insts.size() || depth > 16)
        return;
    ws.venv_set(cond, val);
    const IrInst& ins = m.insts[cond];
    if (ins.op == Op::Copy) {
        record_branch_fact(m, ws, ins.args[0], val, depth + 1);
    } else if (ins.op == Op::LNot) {
        record_branch_fact(m, ws, ins.args[0], val ? 0u : 1u, depth + 1);
    } else if (ws.full_opt && ins.op == Op::LAnd && val) {
        record_branch_fact(m, ws, ins.args[0], 1, depth + 1);
        record_branch_fact(m, ws, ins.args[1], 1, depth + 1);
    } else if (ws.full_opt && ins.op == Op::LOr && !val) {
        record_branch_fact(m, ws, ins.args[0], 0, depth + 1);
        record_branch_fact(m, ws, ins.args[1], 0, depth + 1);
    } else if (ins.op == Op::MaskAny) {
        if (val)
            record_nonzero_mask(m, ws, ins.args[0], depth + 1);
        else
            ws.venv_set(ins.args[0], 0); // MaskAny(M) == 0 iff M is all-zeros!
    }
}

struct ActiveFacts {
    MaskSet true_vals;
    MaskSet false_vals;
};

void collect_active_facts(const IrModule& m, const MaskWalkState& ws, ActiveFacts& af, ValueId v, bool pol,
                          int depth = 0) {
    if (!v || v >= m.insts.size() || depth > 16)
        return;
    MaskSet& dst = pol ? af.true_vals : af.false_vals;
    if (mask_set_has(dst, v))
        return;
    dst.push_back(v);
    const IrInst& ins = m.insts[v];
    if (ins.op == Op::Copy) {
        collect_active_facts(m, ws, af, ins.args[0], pol, depth + 1);
    } else if (ins.op == Op::Phi) {
        ValueId pv = 0;
        if (ws.penv_find(v, pv) && pv != v)
            collect_active_facts(m, ws, af, pv, pol, depth + 1);
    } else if (ins.op == Op::MaskFromLane || ins.op == Op::MaskLaneBit) {
        collect_active_facts(m, ws, af, ins.args[0], pol, depth + 1);
    } else if (ins.op == Op::MaskNot || ins.op == Op::LNot) {
        collect_active_facts(m, ws, af, ins.args[0], !pol, depth + 1);
    } else if (pol && (ins.op == Op::MaskAnd || ins.op == Op::LAnd)) {
        collect_active_facts(m, ws, af, ins.args[0], true, depth + 1);
        collect_active_facts(m, ws, af, ins.args[1], true, depth + 1);
    } else if (pol && ins.op == Op::MaskAndN2) {
        collect_active_facts(m, ws, af, ins.args[0], true, depth + 1);
        collect_active_facts(m, ws, af, ins.args[1], false, depth + 1);
    } else if (!pol && (ins.op == Op::MaskOr || ins.op == Op::LOr)) {
        collect_active_facts(m, ws, af, ins.args[0], false, depth + 1);
        collect_active_facts(m, ws, af, ins.args[1], false, depth + 1);
    }
}

bool eval_mask_any(const IrModule& m, ValueId mv, const MaskWalkState& ws, uint32_t& r, int& eval_budget, int depth);

// Evaluate `v` either wave-wide (`af == nullptr`) or on all lanes where `af` holds (`af != nullptr`).
bool eval_value(const IrModule& m, ValueId v, const MaskWalkState& ws, const ActiveFacts* af, uint32_t& r,
                int& eval_budget, int depth = 0) {
    if (!v || v >= m.insts.size() || depth > 32 || --eval_budget < 0)
        return false;
    if (ws.venv_find(v, r))
        return true;
    if (af) {
        if (mask_set_has(af->true_vals, v)) {
            r = 1;
            return true;
        }
        if (mask_set_has(af->false_vals, v)) {
            r = 0;
            return true;
        }
    }
    const IrInst& i = m.insts[v];
    auto ev = [&](ValueId a, uint32_t& x) { return eval_value(m, a, ws, af, x, eval_budget, depth + 1); };
    uint32_t a = 0, b = 0, c = 0;
    switch (i.op) {
    case Op::Const32:
    case Op::ConstBool:
        r = uint32_t(i.imm);
        return true;
    case Op::MaskConst:
        r = i.imm ? 1u : 0u;
        return true;
    case Op::Phi: {
        ValueId pv = 0;
        return ws.penv_find(v, pv) && pv != v && ev(pv, r);
    }
    case Op::Copy:
    case Op::MaskLaneBit:
    case Op::MaskFromLane:
        return ev(i.args[0], r);
    case Op::MaskAny:
        // MaskAny always inspects ALL lanes of the wave, never restricted to `af`!
        return eval_mask_any(m, i.args[0], ws, r, eval_budget, depth + 1);
    case Op::Bitcast:
        return (i.ty == Ty::U32 || i.ty == Ty::F32) && ev(i.args[0], r);
    case Op::LNot:
    case Op::MaskNot:
        if (!ev(i.args[0], a))
            return false;
        r = a ? 0u : 1u;
        return true;
    case Op::LAnd:
    case Op::MaskAnd:
        if (ev(i.args[0], a) && !a)
            return r = 0, true;
        if (ev(i.args[1], b) && !b)
            return r = 0, true;
        if (ev(i.args[0], a) && ev(i.args[1], b))
            return r = (a && b) ? 1u : 0u, true;
        return false;
    case Op::LOr:
    case Op::MaskOr:
        if (ev(i.args[0], a) && a)
            return r = 1, true;
        if (ev(i.args[1], b) && b)
            return r = 1, true;
        if (ev(i.args[0], a) && ev(i.args[1], b))
            return r = (a || b) ? 1u : 0u, true;
        return false;
    case Op::LXor:
    case Op::MaskXor:
        if (!ev(i.args[0], a) || !ev(i.args[1], b))
            return false;
        return r = (a != 0) != (b != 0), true;
    case Op::MaskAndN2:
        if (ev(i.args[0], a) && !a)
            return r = 0, true;
        if (ev(i.args[1], b) && b)
            return r = 0, true;
        if (ev(i.args[0], a) && ev(i.args[1], b))
            return r = (a && !b) ? 1u : 0u, true;
        return false;
    case Op::MaskEq:
    case Op::MaskNe:
        if (af)
            return false; // wave-wide comparison cannot rely on active-lane facts
        if (!ev(i.args[0], a) || !ev(i.args[1], b))
            return false;
        r = (i.op == Op::MaskEq) ? ((a != 0) == (b != 0)) : ((a != 0) != (b != 0));
        return true;
    case Op::Select:
    case Op::MaskSelect:
    case Op::LaneSelect:
        if (!ev(i.args[0], c))
            return false;
        return ev(c ? i.args[1] : i.args[2], r);
    case Op::ICmp:
        if (!ev(i.args[0], a) || !ev(i.args[1], b))
            return false;
        return r = eval_icmp(i.sub, a, b, false) ? 1u : 0u, true;
    default: {
        if (i.ty != Ty::U32 || !i.extra.empty())
            return false;
        uint32_t x[4] = {};
        for (int k = 0; k < 4; k++)
            if (i.args[k] && !ev(i.args[k], x[k]))
                return false;
        return eval_u32(i.op, x, r);
    }
    }
}

bool eval_mask_any(const IrModule& m, ValueId mv, const MaskWalkState& ws, uint32_t& r, int& eval_budget, int depth) {
    if (!mv || mv >= m.insts.size() || depth > 32 || --eval_budget < 0)
        return false;
    if (ws.nz_has(mv)) {
        r = 1;
        return true;
    }
    if (eval_value(m, mv, ws, nullptr, r, eval_budget, depth + 1))
        return true;
    const IrInst& ins = m.insts[mv];
    if (ins.op == Op::MaskEntry && mv == m.v_exec_init && !m.compute_shell) {
        // Every hardware wave launches with at least one active lane.
        r = 1;
        return true;
    }
    if (ins.op == Op::Copy)
        return eval_mask_any(m, ins.args[0], ws, r, eval_budget, depth + 1);
    if (ins.op == Op::Phi) {
        ValueId pv = 0;
        return ws.penv_find(mv, pv) && pv != mv && eval_mask_any(m, pv, ws, r, eval_budget, depth + 1);
    }
    if (ins.op == Op::MaskSelect) {
        uint32_t c = 0;
        if (eval_value(m, ins.args[0], ws, nullptr, c, eval_budget, depth + 1))
            return eval_mask_any(m, c ? ins.args[1] : ins.args[2], ws, r, eval_budget, depth + 1);
        return false;
    }
    if (ins.op == Op::MaskAndN2) {
        // E & ~X: evaluate X on all lanes where E[L] == 1.
        const ValueId E = ins.args[0];
        const ValueId X = ins.args[1];
        ActiveFacts af;
        collect_active_facts(m, ws, af, E, true);
        uint32_t xv = 0;
        if (eval_value(m, X, ws, &af, xv, eval_budget, depth + 1)) {
            if (xv) {
                r = 0;
                return true;
            }
            return eval_mask_any(m, E, ws, r, eval_budget, depth + 1);
        }
        return false;
    }
    if (ins.op == Op::MaskAnd) {
        // E & X: try either operand as the active guard mask.
        for (int side = 0; side < 2; side++) {
            const ValueId E = ins.args[side];
            const ValueId X = ins.args[1 - side];
            ActiveFacts af;
            collect_active_facts(m, ws, af, E, true);
            uint32_t xv = 0;
            if (eval_value(m, X, ws, &af, xv, eval_budget, depth + 1)) {
                if (!xv) {
                    r = 0;
                    return true;
                }
                return eval_mask_any(m, E, ws, r, eval_budget, depth + 1);
            }
        }
        return false;
    }
    return false;
}

// Seed `ws` with dominating single-pred CondBranch facts that MUST hold whenever block `anchor` executes.
void seed_dom_facts(const IrModule& m, const Cfg& g, BlockId anchor, MaskWalkState& ws) {
    const size_t nb = m.blocks.size();
    BlockId cur = anchor;
    for (uint32_t guard = 0; cur < nb && cur != 0 && guard < nb; guard++) {
        if (m.blocks[cur].preds.size() == 1) {
            const BlockId pr = m.blocks[cur].preds[0];
            if (pr < nb && m.blocks[pr].term) {
                const IrInst& tm = m.insts[m.blocks[pr].term];
                if (tm.op == Op::CondBranch) {
                    const BlockId taken = cbranch_taken(tm.imm);
                    const BlockId fall = cbranch_fall(tm.imm);
                    if (taken != fall) {
                        if (cur == taken)
                            record_branch_fact(m, ws, tm.args[0], 1);
                        else if (cur == fall)
                            record_branch_fact(m, ws, tm.args[0], 0);
                    }
                }
            }
        }
        const uint32_t idom = cur < g.blocks.size() ? g.blocks[cur].idom : 0;
        if (idom >= nb || idom == cur)
            break;
        cur = idom;
    }
}

// Recursive undo-trailed DFS matching the exact LIFO order and budget of a stack-based walk (zero copies on branches).
bool walk_mask_dfs(const IrModule& m, MaskWalkState& ws, BlockId at, BlockId from,
                   const std::vector<std::vector<ValueId>>& users,
                   const std::vector<std::vector<BlockId>>& shell_ret_blocks, const std::vector<uint64_t>& reach_bits,
                   size_t reach_words, int& budget, int& mod_budget) {
    if (--budget < 0 || --mod_budget < 0)
        return false;
    const size_t nb = m.blocks.size();
    if (at >= nb || m.blocks[at].dead)
        return true;
    auto can_reach = [&](BlockId a, BlockId b) -> bool {
        return a == b || ((reach_bits[size_t(a) * reach_words + (b >> 6)] >> (b & 63)) & 1ull) != 0;
    };
    bool live_on = false;
    for (ValueId h : ws.holds) {
        for (ValueId u : users[h])
            if (can_reach(at, m.insts[u].block)) {
                live_on = true;
                break;
            }
        if (live_on)
            break;
        for (BlockId sb : shell_ret_blocks[h])
            if (can_reach(at, sb)) {
                live_on = true;
                break;
            }
        if (live_on)
            break;
    }
    if (!live_on)
        return true;
    if (ws.visited_gen[at] == ws.gen)
        return false; // loop while value holding mid is still live

    ws.visited_gen[at] = ws.gen;
    const MaskWalkState::Mark mk = ws.mark();
    auto leave = [&](bool ok) {
        ws.restore(mk);
        ws.visited_gen[at] = 0;
        return ok;
    };

    const IrBlock& B = m.blocks[at];
    std::vector<ValueId> new_holds;
    for (ValueId ph : B.phis) {
        const IrInst& x = m.insts[ph];
        if (x.flags & IF_Dead)
            continue;
        for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
            if (x.extra[k + 1] == from) {
                ws.penv_set(ph, x.extra[k]);
                if (ws.holds_has(x.extra[k]))
                    new_holds.push_back(ph);
            }
        }
    }
    for (ValueId h : new_holds)
        ws.holds_add(h);

    auto reads = [&](ValueId v) {
        const IrInst& x = m.insts[v];
        if (x.flags & IF_Dead)
            return false;
        for (ValueId a : x.args)
            if (a && ws.holds_has(a))
                return true;
        for (ValueId a : x.extra)
            if (a && ws.holds_has(a))
                return true;
        return false;
    };
    for (ValueId v : B.body)
        if (reads(v))
            return leave(false);
    if (B.term && reads(B.term))
        return leave(false);
    for (ValueId h : ws.holds)
        for (BlockId sb : shell_ret_blocks[h])
            if (sb == at)
                return leave(false);

    if (!B.term)
        return leave(true);
    const IrInst& t = m.insts[B.term];
    if (t.op == Op::CondBranch) {
        const BlockId taken = cbranch_taken(t.imm);
        const BlockId fall = cbranch_fall(t.imm);
        uint32_t go = 0;
        int eval_budget = 256;
        if (eval_value(m, t.args[0], ws, nullptr, go, eval_budget))
            return leave(walk_mask_dfs(m, ws, go ? taken : fall, at, users, shell_ret_blocks, reach_bits, reach_words,
                                       budget, mod_budget));
        if (taken != fall) {
            const MaskWalkState::Mark bm = ws.mark();
            record_branch_fact(m, ws, t.args[0], 1);
            const bool ok_t =
                walk_mask_dfs(m, ws, taken, at, users, shell_ret_blocks, reach_bits, reach_words, budget, mod_budget);
            ws.restore(bm);
            if (!ok_t)
                return leave(false);
            record_branch_fact(m, ws, t.args[0], 0);
            const bool ok_f =
                walk_mask_dfs(m, ws, fall, at, users, shell_ret_blocks, reach_bits, reach_words, budget, mod_budget);
            ws.restore(bm);
            return leave(ok_f);
        }
    }
    for (size_t k = B.succs.size(); k-- > 0;) {
        if (!walk_mask_dfs(m, ws, B.succs[k], at, users, shell_ret_blocks, reach_bits, reach_words, budget, mod_budget))
            return leave(false);
    }
    return leave(true);
}

// Prove that no dynamic wave execution starting from `mid` (a live Op::MaskLo / Op::MaskHi) can ever reach a non-Phi
// instruction or ShellReturnState reading `mid` or any Phi carrying `mid` along the path.
// Because every CFG branch in RDNA2 IR is wave-wide and `eval_value`/`eval_mask_any` are strictly wave-sound,
// replacing a proven-unreachable MaskLo/MaskHi with Const32(0) is exact under every wave mode and compute_shell.
bool mask_read_ruled_out_wave_sound(const IrModule& m, const Cfg& g, ValueId mid, MaskWalkState& ws,
                                    const std::vector<std::vector<ValueId>>& users,
                                    const std::vector<std::vector<BlockId>>& shell_ret_blocks,
                                    const std::vector<uint64_t>& reach_bits, size_t reach_words, int& mod_budget) {
    const IrInst& def = m.insts[mid];
    const size_t nb = m.blocks.size();
    bool has_phi_user = false;
    for (ValueId u : users[mid]) {
        if (m.insts[u].op == Op::Phi)
            has_phi_user = true;
        else if (m.insts[u].block == def.block)
            return false;
    }
    if (!has_phi_user)
        return false; // dead-mask joins always flow through at least one Phi
    for (BlockId sb : shell_ret_blocks[mid])
        if (sb == def.block)
            return false;

    // 1. Direct forward path walk from def.block (handles 1-join and multi-join guard-carried dead masks).
    {
        ws.reset_path();
        ws.holds_add(mid);
        ws.visited_gen[def.block] = ws.gen;
        seed_dom_facts(m, g, def.block, ws);

        int budget = 1024;
        bool ok = true;
        const IrBlock& B = m.blocks[def.block];
        if (B.term) {
            const IrInst& t = m.insts[B.term];
            if (t.op == Op::CondBranch) {
                const BlockId taken = cbranch_taken(t.imm);
                const BlockId fall = cbranch_fall(t.imm);
                uint32_t go = 0;
                int eval_budget = 256;
                if (eval_value(m, t.args[0], ws, nullptr, go, eval_budget)) {
                    ok = walk_mask_dfs(m, ws, go ? taken : fall, def.block, users, shell_ret_blocks, reach_bits,
                                       reach_words, budget, mod_budget);
                } else if (taken != fall) {
                    const MaskWalkState::Mark bm = ws.mark();
                    record_branch_fact(m, ws, t.args[0], 1);
                    ok = walk_mask_dfs(m, ws, taken, def.block, users, shell_ret_blocks, reach_bits, reach_words,
                                       budget, mod_budget);
                    ws.restore(bm);
                    if (ok) {
                        record_branch_fact(m, ws, t.args[0], 0);
                        ok = walk_mask_dfs(m, ws, fall, def.block, users, shell_ret_blocks, reach_bits, reach_words,
                                           budget, mod_budget);
                        ws.restore(bm);
                    }
                } else {
                    for (size_t k = B.succs.size(); ok && k-- > 0;)
                        ok = walk_mask_dfs(m, ws, B.succs[k], def.block, users, shell_ret_blocks, reach_bits,
                                           reach_words, budget, mod_budget);
                }
            } else {
                for (size_t k = B.succs.size(); ok && k-- > 0;)
                    ok = walk_mask_dfs(m, ws, B.succs[k], def.block, users, shell_ret_blocks, reach_bits, reach_words,
                                       budget, mod_budget);
            }
        }
        if (ok)
            return true;
    }

    // 2. Inductive Phi-cut-set check: when an unrelated loop sits between `def.block` and the dead-mask join,
    //    if `val` has ZERO non-Phi and ZERO shell_returns uses, then `val` can only be observed through its Phi
    //    users. Proving every incoming edge `(val, pred) -> ph` is ruled out (directly from `pred -> block(ph)`,
    //    or inductively through `ph`'s own Phi-only users with cycle rejection) proves `val` is never observed.
    auto phi_edge_ruled_out = [&](ValueId val, ValueId ph, BlockId pred) -> bool {
        const BlockId join = m.insts[ph].block;
        ws.reset_path();
        ws.holds_add(val);
        seed_dom_facts(m, g, pred, ws);
        if (pred < nb && m.blocks[pred].term) {
            const IrInst& tm = m.insts[m.blocks[pred].term];
            if (tm.op == Op::CondBranch) {
                const BlockId taken = cbranch_taken(tm.imm);
                const BlockId fall = cbranch_fall(tm.imm);
                if (taken != fall) {
                    if (join == taken)
                        record_branch_fact(m, ws, tm.args[0], 1);
                    else if (join == fall)
                        record_branch_fact(m, ws, tm.args[0], 0);
                }
            }
        }
        int budget = 1024;
        return walk_mask_dfs(m, ws, join, pred, users, shell_ret_blocks, reach_bits, reach_words, budget, mod_budget);
    };

    auto val_never_observed = [&](auto&& self, ValueId val, int depth) -> bool {
        if (depth > 8 || mod_budget <= 0 || !val || val >= ws.on_stack.size() || ws.on_stack[val])
            return false;
        if (!shell_ret_blocks[val].empty())
            return false;
        for (ValueId u : users[val])
            if (m.insts[u].op != Op::Phi)
                return false;
        ws.on_stack[val] = 1;
        bool ok = true;
        for (ValueId ph : users[val]) {
            const IrInst& phi = m.insts[ph];
            if (phi.flags & IF_Dead)
                continue;
            bool ph_ok = true;
            for (size_t k = 0; k + 1 < phi.extra.size(); k += 2) {
                if (phi.extra[k] != val)
                    continue;
                if (!phi_edge_ruled_out(val, ph, phi.extra[k + 1])) {
                    ph_ok = false;
                    break;
                }
            }
            if (!ph_ok && !self(self, ph, depth + 1)) {
                ok = false;
                break;
            }
        }
        ws.on_stack[val] = 0;
        return ok;
    };
    return val_never_observed(val_never_observed, mid, 0);
}

} // namespace

// Phase 4: Eliminate dead-mask join reads (Op::MaskLo / Op::MaskHi) whose value can never reach any non-Phi
// instruction or ShellReturnState along any wave-sound execution path (e.g. compiler dead-mask joins across 1-2
// branches where a guard Phi steers away from every reader on the mask arm).
bool eliminate_dead_mask_words(IrModule& m, const Cfg& g, bool full_opt) {
    std::vector<ValueId> live_mask_words;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && (ins.op == Op::MaskLo || ins.op == Op::MaskHi))
                live_mask_words.push_back(id);
        }
    }
    if (live_mask_words.empty())
        return false;

    const size_t nb = m.blocks.size();
    std::vector<std::vector<ValueId>> users(m.insts.size());
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            const IrInst& u = m.insts[pid];
            if (u.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < u.extra.size(); k += 2)
                if (u.extra[k] && u.extra[k] < users.size())
                    users[u.extra[k]].push_back(pid);
        }
        for (ValueId id : B.body) {
            const IrInst& u = m.insts[id];
            if (u.flags & IF_Dead)
                continue;
            for (ValueId a : u.args)
                if (a && a < users.size())
                    users[a].push_back(id);
            for (ValueId a : u.extra)
                if (a && a < users.size())
                    users[a].push_back(id);
        }
        if (B.term) {
            const IrInst& u = m.insts[B.term];
            for (ValueId a : u.args)
                if (a && a < users.size())
                    users[a].push_back(B.term);
            for (ValueId a : u.extra)
                if (a && a < users.size())
                    users[a].push_back(B.term);
        }
    }
    std::vector<std::vector<BlockId>> shell_ret_blocks(m.insts.size());
    for (const ShellReturnState& sr : m.shell_returns) {
        auto add_sr = [&](ValueId v) {
            if (v && v < shell_ret_blocks.size())
                shell_ret_blocks[v].push_back(sr.block);
        };
        add_sr(sr.exec);
        add_sr(sr.scc);
        for (const auto& [r, v] : sr.regs)
            add_sr(v);
    }
    const size_t reach_words = (nb + 63u) / 64u;
    std::vector<uint64_t> reach_bits(nb * reach_words, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = m.rpo.rbegin(); it != m.rpo.rend(); ++it) {
            const BlockId b = *it;
            if (m.blocks[b].dead)
                continue;
            uint64_t* dst = reach_bits.data() + size_t(b) * reach_words;
            for (BlockId s : m.blocks[b].succs) {
                if (s >= nb || m.blocks[s].dead)
                    continue;
                const uint64_t sbit = 1ull << (s & 63);
                if (!(dst[s >> 6] & sbit)) {
                    dst[s >> 6] |= sbit;
                    changed = true;
                }
                const uint64_t* src = reach_bits.data() + size_t(s) * reach_words;
                for (size_t w = 0; w < reach_words; w++) {
                    const uint64_t nw = dst[w] | src[w];
                    if (nw != dst[w]) {
                        dst[w] = nw;
                        changed = true;
                    }
                }
            }
        }
    }
    std::vector<ValueId> dead_rep(m.insts.size(), 0);
    bool any_ruled_out = false;
    ValueId zero32 = 0;
    int mod_budget = 16384;
    MaskWalkState ws;
    ws.init(m.insts.size(), nb);
    ws.full_opt = full_opt;
    for (ValueId mid : live_mask_words) {
        if (mod_budget <= 0)
            break;
        if (mask_read_ruled_out_wave_sound(m, g, mid, ws, users, shell_ret_blocks, reach_bits, reach_words,
                                           mod_budget)) {
            if (!zero32)
                zero32 = m.c32(0);
            if (dead_rep.size() < m.insts.size())
                dead_rep.resize(m.insts.size(), 0);
            dead_rep[mid] = zero32;
            m.insts[mid].flags |= IF_Dead;
            any_ruled_out = true;
        }
    }
    if (any_ruled_out)
        rewrite_mask_uses(m, dead_rep);
    return any_ruled_out;
}

} // namespace xlat::ir
