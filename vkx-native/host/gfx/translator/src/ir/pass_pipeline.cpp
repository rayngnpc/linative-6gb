// Unit 2 — Canonical IR pass pipeline driver with per-pass name selection (DebugOptions::ir_passes)
// and constant-branch CFG pruning / Cfg refresh (pass.h invariant 6).
#include "pass.h"
#include "pass_rayquery.h"
#include "pass_regions.h"
#include "pass_unscalarize.h"
#if __has_include("pass_quad.h")
#include "pass_quad.h"
#define XLAT_IR_HAS_QUAD 1
#else
#define XLAT_IR_HAS_QUAD 0
#endif
#if __has_include("pass_outline.h")
#include "pass_outline.h"
#define XLAT_IR_HAS_OUTLINE 1
#else
#define XLAT_IR_HAS_OUTLINE 0
#endif

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace xlat::ir {

namespace {

constexpr uint32_t kNo = 0xffffffffu;

std::vector<std::string> split_pass_list(const std::string& spec) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < spec.size()) {
        while (i < spec.size() && (spec[i] == ',' || std::isspace(static_cast<unsigned char>(spec[i]))))
            i++;
        if (i >= spec.size())
            break;
        size_t j = i;
        while (j < spec.size() && spec[j] != ',' && !std::isspace(static_cast<unsigned char>(spec[j])))
            j++;
        std::string tok = spec.substr(i, j - i);
        for (char& ch : tok)
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        out.push_back(std::move(tok));
        i = j;
    }
    return out;
}

bool const_bool_through_copy(const IrModule& m, ValueId v, bool& out) {
    for (uint32_t depth = 0; v && v < m.insts.size() && depth < 16; depth++) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::ConstBool) {
            out = ins.imm != 0;
            return true;
        }
        if (ins.op == Op::Copy) {
            v = ins.args[0];
            continue;
        }
        return false;
    }
    return false;
}

// Rebuilds g's edge lists, reverse post-order, dominators, back edges, loops, and merge flags from m.blocks
// (matching cfg.cpp::analyse identically) without renumbering blocks or touching original block metadata.
void refresh_cfg_from_ir(const IrModule& m, Cfg& g) {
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

    // Reverse post-order by depth-first walk in successor order, recording retreating edges.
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

    // Predecessors in reverse post-order of the source.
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

    // Back edges, loops, merge nodes.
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
}

void apply_replacements(IrModule& m, const std::vector<ValueId>& rep) {
    auto fix = [&](ValueId v) {
        for (uint32_t guard = 0; v && v < rep.size() && rep[v] && rep[v] != v && guard < 64; guard++)
            v = rep[v];
        return v;
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                ins.extra[k] = fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            a = fix(a);
        for (ValueId& a : ins.extra)
            a = fix(a);
    };
    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        if (B.term)
            fix_inst(B.term);
    }
    for (ShellReturnState& sr : m.shell_returns) {
        sr.exec = fix(sr.exec);
        sr.scc = fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            v = fix(v);
    }
}

bool has_live_ls_and_phi(const IrModule& m) {
    bool has_ls = false, has_phi = false;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        if (!has_phi) {
            for (ValueId pid : B.phis) {
                if (!(m.insts[pid].flags & IF_Dead)) {
                    has_phi = true;
                    break;
                }
            }
        }
        if (!has_ls) {
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::LaneSelect) {
                    has_ls = true;
                    break;
                }
            }
        }
        if (has_ls && has_phi)
            return true;
    }
    return false;
}

uint32_t count_live_selects(const IrModule& m) {
    uint32_t n = 0;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (!(ins.flags & IF_Dead) && (ins.op == Op::LaneSelect || ins.op == Op::Select))
                n++;
        }
    }
    return n;
}

} // namespace

void refresh_ir_cfg(IrModule& m, Cfg& g) {
    const size_t nb = m.blocks.size();
    if (nb == 0)
        return;

    refresh_cfg_from_ir(m, g);

    std::vector<uint8_t> live_blk(nb, 0);
    for (uint32_t b : g.order)
        live_blk[b] = 1;
    m.set_rpo(g.order);

    for (size_t b = 0; b < nb; b++) {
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
        }
    }

    for (BlockId b : m.rpo) {
        IrBlock& B = m.blocks[b];
        const Cfg::Block& GB = g.blocks[b];
        B.preds.clear();
        B.preds.reserve(GB.npred);
        for (uint32_t q = 0; q < GB.npred; q++)
            B.preds.push_back(g.pred[GB.pred_at + q]);
    }

    m.shell_returns.erase(
        std::remove_if(m.shell_returns.begin(), m.shell_returns.end(),
                       [&](const ShellReturnState& sr) { return sr.block >= nb || !live_blk[sr.block]; }),
        m.shell_returns.end());

    // Filter Phi incoming edges to live predecessors (matching exact B.preds order) and collapse trivial Phis.
    std::vector<ValueId> rep;
    for (;;) {
        rep.assign(m.insts.size(), 0);
        bool any_rep = false;
        std::vector<ValueId> kept_phis;
        std::vector<ValueId> new_extra;
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.phis.empty())
                continue;
            kept_phis.clear();
            for (ValueId pid : B.phis) {
                IrInst& pins = m.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                new_extra.clear();
                new_extra.reserve(B.preds.size() * 2);
                for (BlockId pr : B.preds) {
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        if (pins.extra[k + 1] == pr) {
                            new_extra.push_back(pins.extra[k]);
                            new_extra.push_back(pr);
                            break;
                        }
                    }
                }
                pins.extra.swap(new_extra);

                ValueId uniq = 0;
                bool multi = false;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const ValueId v = pins.extra[k];
                    if (v == pid)
                        continue;
                    if (!uniq)
                        uniq = v;
                    else if (uniq != v) {
                        multi = true;
                        break;
                    }
                }
                if (!multi && uniq) {
                    rep[pid] = uniq;
                    pins.flags |= IF_Dead;
                    any_rep = true;
                } else {
                    kept_phis.push_back(pid);
                }
            }
            B.phis.swap(kept_phis);
        }
        if (!any_rep)
            break;
        apply_replacements(m, rep);
    }
}

bool prune_const_branches(IrModule& m, Cfg& g, PassStats* st) {
    (void)st;
    const size_t nb = m.blocks.size();
    if (nb == 0 || m.rpo.empty())
        return false;

    // Fast path: exit immediately when no live block ends in a constant CondBranch.
    bool any_const = false;
    for (BlockId b : m.rpo) {
        const IrBlock& B = m.blocks[b];
        if (B.dead || !B.term)
            continue;
        const IrInst& tm = m.insts[B.term];
        bool c = false;
        if (tm.op == Op::CondBranch && const_bool_through_copy(m, tm.args[0], c)) {
            any_const = true;
            break;
        }
    }
    if (!any_const)
        return false;

    bool ever_changed = false;
    std::vector<ValueId> rep;

    for (;;) {
        bool round_changed = false;

        // 1. Rewrite every live constant CondBranch to an unconditional Branch and trim B.succs.
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            if (B.dead || !B.term)
                continue;
            IrInst& tm = m.insts[B.term];
            bool c = false;
            if (tm.op == Op::CondBranch && const_bool_through_copy(m, tm.args[0], c)) {
                const BlockId live_tgt = c ? cbranch_taken(tm.imm) : cbranch_fall(tm.imm);
                tm.op = Op::Branch;
                tm.sub = 0;
                tm.args[0] = 0;
                tm.imm = live_tgt;
                B.succs.assign(1, live_tgt);
                round_changed = true;
            }
        }

        if (!round_changed)
            break;
        ever_changed = true;

        // 2. Refresh Cfg g from the updated edges (computes exact reachability, RPO, preds, idom, loops).
        refresh_cfg_from_ir(m, g);

        std::vector<uint8_t> live_blk(nb, 0);
        for (uint32_t b : g.order)
            live_blk[b] = 1;
        m.set_rpo(g.order);

        // 3. Mark newly unreachable blocks dead (along with all their instructions) and clear their lists.
        for (size_t b = 0; b < nb; b++) {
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
            }
        }

        // 4. Rebuild IrBlock::preds on live blocks in exact Cfg::pred order (RPO of source).
        for (BlockId b : m.rpo) {
            IrBlock& B = m.blocks[b];
            const Cfg::Block& GB = g.blocks[b];
            B.preds.clear();
            B.preds.reserve(GB.npred);
            for (uint32_t q = 0; q < GB.npred; q++)
                B.preds.push_back(g.pred[GB.pred_at + q]);
        }

        // 5. Drop shell_returns entries belonging to dead blocks.
        m.shell_returns.erase(
            std::remove_if(m.shell_returns.begin(), m.shell_returns.end(),
                           [&](const ShellReturnState& sr) { return sr.block >= nb || !live_blk[sr.block]; }),
            m.shell_returns.end());

        // 6. Filter Phi incoming edges to live predecessors and collapse single-pred / uniform Phis to fixpoint.
        for (;;) {
            rep.assign(m.insts.size(), 0);
            bool any_rep = false;
            std::vector<ValueId> kept_phis;
            std::vector<ValueId> new_extra;
            for (BlockId b : m.rpo) {
                IrBlock& B = m.blocks[b];
                if (B.phis.empty())
                    continue;
                kept_phis.clear();
                for (ValueId pid : B.phis) {
                    IrInst& pins = m.insts[pid];
                    if (pins.flags & IF_Dead)
                        continue;
                    new_extra.clear();
                    new_extra.reserve(B.preds.size() * 2);
                    for (BlockId pr : B.preds) {
                        for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                            if (pins.extra[k + 1] == pr) {
                                new_extra.push_back(pins.extra[k]);
                                new_extra.push_back(pr);
                                break;
                            }
                        }
                    }
                    pins.extra.swap(new_extra);

                    ValueId uniq = 0;
                    bool multi = false;
                    for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                        const ValueId v = pins.extra[k];
                        if (v == pid)
                            continue;
                        if (!uniq)
                            uniq = v;
                        else if (uniq != v) {
                            multi = true;
                            break;
                        }
                    }
                    if (!multi && uniq) {
                        rep[pid] = uniq;
                        pins.flags |= IF_Dead;
                        any_rep = true;
                    } else {
                        kept_phis.push_back(pid);
                    }
                }
                B.phis.swap(kept_phis);
            }
            if (!any_rep)
                break;
            apply_replacements(m, rep);
        }
    }

    return ever_changed;
}

bool run_ir_passes(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st) {
    PassStats local;
    PassStats* out = st ? st : &local;

    // Canonical pipeline order (matches pass.h invariants 4 & 6):
    //   1. waterfall  -> pass_waterfall: strict R6 waterfall erasure, followed by CFG prune & Cfg refresh.
    //   2. masks      -> pass_masks_inverse_ballot: push MaskLaneBit up through Mask ops/Phis & fold Mask algebra.
    //   3. exec       -> pass_exec_rbw: elide redundant LaneSelect BEFORE uniformity & intervals.
    //   4. uniformity -> pass_uniformity: 6-level uniformity lattice, ReadFirstLane/ReadLane collapse, [umin, umax].
    //   5. fold       -> pass_fold: P1 constant/algebraic folding, origin discovery (sets Pass_Origins), & DCE,
    //                    followed by CFG prune & Cfg refresh for any branch folded to a constant.
    //   6. lds        -> pass_lds: R4 LDS bounds, hazard barriers (IF_LdsSync*), and m.lds_wave_independent.
    //   7. quad       -> pass_quad: Stage::pixel quad screen (`quad_sound`, `IF_QuadOutside*`, `IF_QuadWwmIdentity`).
    //   8. lockstep   -> pass_lockstep: wave-mode facts & nested LockstepRegion tree.
    // After pass_cbv_words copies the program: its words are constants in the copy, so fold and prune it.
    auto refold_after_cfg_edit = [&] {
        pass_uniformity(m, g, opts, out);
        pass_fold(m, g, opts, out);
        prune_const_branches(m, g, out);
    };
    auto run_const_spec_fixpoint = [&] {
        if (opts.user_data_consts.empty() && opts.cbuffer_consts.empty())
            return;
        for (int round = 0; round < 3; round++) {
            if (!pass_const_spec(m, opts, out))
                break;
            if (m.passes_run & Pass_Masks)
                pass_masks_inverse_ballot(m, g, out);
            if (m.passes_run & Pass_Exec)
                pass_exec_rbw(m, g, out);
            if (m.passes_run & Pass_Uniformity)
                pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            if (prune_const_branches(m, g, out)) {
                if (m.passes_run & Pass_Masks)
                    pass_masks_inverse_ballot(m, g, out);
                if (m.passes_run & Pass_Exec)
                    pass_exec_rbw(m, g, out);
                if (m.passes_run & Pass_Uniformity)
                    pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        }
    };
    auto run_all = [&]() -> bool {
        if (!opts.user_data_consts.empty() || !opts.cbuffer_consts.empty())
            pass_const_spec(m, opts, out);
        pass_waterfall(m, g, out, &opts);
        m.passes_run |= Pass_Waterfall;
        prune_const_branches(m, g, out);
        pass_masks_inverse_ballot(m, g, out);
        m.passes_run |= Pass_Masks;
        pass_exec_rbw(m, g, out);
        m.passes_run |= Pass_Exec;
        pass_uniformity(m, g, opts, out);
        m.passes_run |= Pass_Uniformity;
        pass_fold(m, g, opts, out);
        m.passes_run |= Pass_Fold;
        if (prune_const_branches(m, g, out)) {
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
        }
        run_const_spec_fixpoint();
        if (pass_cbv_words(m, g, opts, out))
            refold_after_cfg_edit();
        if (pass_unscalarize(m, g, opts, out)) {
            prune_const_branches(m, g, out);
            pass_masks_inverse_ballot(m, g, out);
            pass_exec_rbw(m, g, out);
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
        }
        if (opts.native_ray_query && pass_rayquery(m, g, opts, out)) {
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
        }
        if (pass_shortcircuit(m, g, opts, out)) {
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
        }
        if (pass_tailmerge(m, g, opts, out)) {
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
        }
        if (pass_reroll(m, g, opts, out)) {
            pass_uniformity(m, g, opts, out);
            pass_fold(m, g, opts, out);
            prune_const_branches(m, g, out);
            pass_uniformity(m, g, opts, out);
        }
        pass_fold_bitwise_float_sign(m);
        pass_lds(m, g, opts, out);
        m.passes_run |= Pass_Lds;
#if XLAT_IR_HAS_QUAD
        pass_quad(m, g, opts, out);
        m.passes_run |= Pass_Quad;
#endif
        if (!pass_lockstep(m, g, opts, out))
            return false;
        m.passes_run |= Pass_Lockstep;
        if (m.stage == Stage::pixel && has_live_ls_and_phi(m)) {
            const uint32_t sel_before = count_live_selects(m);
            const uint32_t ls_before = out->lane_selects_elided;
            pass_exec_rbw(m, g, out);
            if (out->lane_selects_elided > ls_before || count_live_selects(m) < sel_before) {
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        }
        if (!pass_regions(m, g, opts)) {
            out->refusal_detail = m.pass_refusal.detail;
            return false;
        }
        if (pass_exec_branch(m, g, opts, out) && prune_const_branches(m, g, out))
            narrow_dead_sbuf_loads(m);
#if XLAT_IR_HAS_OUTLINE
        pass_outline(m, g, opts, out);
        m.passes_run |= Pass_Outline;
#endif
        return true;
    };

    if (opts.pass_filter.empty())
        return run_all();

    const std::vector<std::string> names = split_pass_list(opts.pass_filter);
    if (!opts.user_data_consts.empty() || !opts.cbuffer_consts.empty()) {
        const bool is_none = names.size() == 1 && (names[0] == "none" || names[0] == "0");
        if (!is_none)
            pass_const_spec(m, opts, out);
    }
    for (const std::string& name : names) {
        if (name == "none" || name == "0") {
            continue;
        } else if (name == "all" || name == "1") {
            if (!run_all())
                return false;
        } else if (name == "waterfall") {
            pass_waterfall(m, g, out, &opts);
            m.passes_run |= Pass_Waterfall;
            prune_const_branches(m, g, out);
        } else if (name == "masks") {
            pass_masks_inverse_ballot(m, g, out);
            m.passes_run |= Pass_Masks;
        } else if (name == "exec") {
            const bool post_lockstep = (m.passes_run & Pass_Exec) && (m.passes_run & Pass_Lockstep);
            if (!post_lockstep || has_live_ls_and_phi(m)) {
                const uint32_t sel_before = post_lockstep ? count_live_selects(m) : 0;
                const uint32_t ls_before = out->lane_selects_elided;
                pass_exec_rbw(m, g, out);
                m.passes_run |= Pass_Exec;
                if (post_lockstep && (m.passes_run & Pass_Fold) &&
                    (out->lane_selects_elided > ls_before || count_live_selects(m) < sel_before)) {
                    pass_fold(m, g, opts, out);
                    prune_const_branches(m, g, out);
                }
            }
            if (post_lockstep && m.stage == Stage::pixel) {
                if (pass_exec_branch(m, g, opts, out) && prune_const_branches(m, g, out))
                    narrow_dead_sbuf_loads(m);
            }
        } else if (name == "uniformity") {
            pass_uniformity(m, g, opts, out);
            m.passes_run |= Pass_Uniformity;
        } else if (name == "fold") {
            pass_fold(m, g, opts, out);
            m.passes_run |= Pass_Fold;
            if (prune_const_branches(m, g, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
            run_const_spec_fixpoint();
            if (pass_cbv_words(m, g, opts, out))
                refold_after_cfg_edit();
            if (m.stage != Stage::mesh && pass_unscalarize(m, g, opts, out)) {
                prune_const_branches(m, g, out);
                pass_masks_inverse_ballot(m, g, out);
                pass_exec_rbw(m, g, out);
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
            if (opts.native_ray_query && pass_rayquery(m, g, opts, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
            pass_fold_bitwise_float_sign(m);
        } else if (name == "unscalarize") {
            if (pass_unscalarize(m, g, opts, out)) {
                prune_const_branches(m, g, out);
                pass_masks_inverse_ballot(m, g, out);
                pass_exec_rbw(m, g, out);
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        } else if (name == "rayquery") {
            if (pass_rayquery(m, g, opts, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        } else if (name == "shortcircuit") {
            if (pass_shortcircuit(m, g, opts, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        } else if (name == "reroll") {
            if (pass_reroll(m, g, opts, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        } else if (name == "tailmerge") {
            if (pass_tailmerge(m, g, opts, out)) {
                pass_uniformity(m, g, opts, out);
                pass_fold(m, g, opts, out);
                prune_const_branches(m, g, out);
            }
        } else if (name == "lds") {
            pass_lds(m, g, opts, out);
            m.passes_run |= Pass_Lds;
        } else if (name == "quad") {
#if XLAT_IR_HAS_QUAD
            pass_quad(m, g, opts, out);
            m.passes_run |= Pass_Quad;
#else
            out->refusal_detail = "quad pass (pass_quad.cpp) is not yet merged on this branch";
            return false;
#endif
        } else if (name == "lockstep") {
            if (!pass_lockstep(m, g, opts, out))
                return false;
            m.passes_run |= Pass_Lockstep;
        } else if (name == "regions") {
            if (!pass_regions(m, g, opts)) {
                out->refusal_detail = m.pass_refusal.detail;
                return false;
            }
            if (pass_exec_branch(m, g, opts, out) && prune_const_branches(m, g, out))
                narrow_dead_sbuf_loads(m);
        } else if (name == "execbranch") {
            if (pass_exec_branch(m, g, opts, out) && prune_const_branches(m, g, out))
                narrow_dead_sbuf_loads(m);
        } else if (name == "outline") {
#if XLAT_IR_HAS_OUTLINE
            pass_outline(m, g, opts, out);
            m.passes_run |= Pass_Outline;
#else
            out->refusal_detail = "outline pass (pass_outline.cpp) is not yet merged on this branch";
            return false;
#endif
        } else {
            out->refusal_detail = "unknown pass in XLAT_IR_PASSES: '" + name + "'";
            return false;
        }
    }
    return true;
}

} // namespace xlat::ir
