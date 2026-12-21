// Flat O(1)-depth structured SPIR-V CFG walker, natural-loop Phi lifetime kills, and loop guards.
#include "spv_emit_internal.h"
#include "spv_range.h"

#include <algorithm>

namespace xlat::ir {

uint32_t loop_header_pc(const SpvEmitCtx& ctx, BlockId h) {
    if (h < ctx.opts.block_pc.size())
        return ctx.opts.block_pc[h];
    if (h < ctx.ir.blocks.size()) {
        const IrBlock& B = ctx.ir.blocks[h];
        for (ValueId id : B.body) {
            const IrInst& ins = ctx.ir.insts[id];
            if (!(ins.flags & IF_Dead) && !is_hoisted_op(ins.op) && ins.op != Op::Nop)
                return ins.orig_pc;
        }
        if (B.term)
            return ctx.ir.insts[B.term].orig_pc;
    }
    return 0;
}

bool loop_needs_guard(const SpvEmitCtx& ctx, BlockId h) {
    if (ctx.opts.guarded_loops.empty())
        return true;
    return h < ctx.opts.guarded_loops.size() && ctx.opts.guarded_loops[h] != 0;
}

void emit_structured_cfg_impl(SpvEmitCtx& ctx, StageShell& shell, const Cfg& cfg, const Structure& st,
                              const std::vector<uint32_t>& phi_var, const std::function<void()>& on_return,
                              bool reset_guard_counters, const std::function<bool(BlockId)>& on_node) {
    const IrModule& ir = ctx.ir;
    const auto& ev = st.events;
    const uint32_t nb = uint32_t(std::max(ir.blocks.size(), cfg.blocks.size()));
    auto block_tid = [&](uint32_t node) -> uint32_t { return node + 1u; };
    auto cont_tid = [&](uint32_t node) -> uint32_t { return nb + node + 1u; };
    auto in_cfg = [&](BlockId b) -> bool { return b < cfg.blocks.size() && cfg.blocks[b].rpo != 0xffffffffu; };
    auto emit_ret = [&]() {
        if (on_return)
            on_return();
        else
            ctx.m.op0(spv::OpReturn, {});
        ctx.cur_open = false;
    };

    // Natural-loop Phi lifetime kills: any single-load Phi Function variable (phi_var[pid] with !spill_var[pid])
    // belonging to a block S != H that is written inside loop H — and not also used as a Phi variable of H itself
    // (when Phi variables are coloured across blocks) — can never be live across H's back-edge (entering H executes H,
    // and any later execution of S != H must pass through a predecessor of S that overwrites phi_var[pid]). Storing
    // OpUndef at the top of H's loop body kills those dead lifetimes so driver mem2reg (RADV NIR, NVIDIA) does not
    // promote them to undef-initialized loop-carried Phis at H.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> loop_kill_phis(nb); // (var_id, spv_ty)
    if (cfg.loops > 0) {
        std::vector<uint32_t> mark(nb, 0), wl;
        uint32_t stamp = 0;
        for (uint32_t h : cfg.order) {
            if (h >= nb || !cfg.blocks[h].header)
                continue;
            ++stamp;
            mark[h] = stamp;
            wl.clear();
            for (uint64_t e : cfg.back) {
                if (uint32_t(e) == h) {
                    const uint32_t u = uint32_t(e >> 32);
                    if (u < nb && mark[u] != stamp) {
                        mark[u] = stamp;
                        wl.push_back(u);
                    }
                }
            }
            std::vector<uint32_t> lnodes{h};
            while (!wl.empty()) {
                const uint32_t x = wl.back();
                wl.pop_back();
                lnodes.push_back(x);
                const Cfg::Block& GB = cfg.blocks[x];
                for (uint32_t q = 0; q < GB.npred; q++) {
                    const uint32_t pr = cfg.pred[GB.pred_at + q];
                    if (pr < nb && mark[pr] != stamp) {
                        mark[pr] = stamp;
                        wl.push_back(pr);
                    }
                }
            }
            std::unordered_set<uint32_t> hdr_vars, seen_vars;
            if (h < ir.blocks.size()) {
                for (ValueId pid : ir.blocks[h].phis) {
                    const IrInst& pins = ir.insts[pid];
                    if ((pins.flags & IF_Dead) || pid >= phi_var.size() || !phi_var[pid])
                        continue;
                    hdr_vars.insert(phi_var[pid]);
                }
            }
            auto& kills = loop_kill_phis[h];
            for (uint32_t b : lnodes) {
                if (!in_cfg(b) || b >= ir.blocks.size())
                    continue;
                for (BlockId succ : ir.blocks[b].succs) {
                    if (succ == h || succ >= ir.blocks.size() || !in_cfg(succ))
                        continue;
                    for (ValueId pid : ir.blocks[succ].phis) {
                        const IrInst& pins = ir.insts[pid];
                        if ((pins.flags & IF_Dead) || pid >= phi_var.size() || !phi_var[pid] ||
                            (pid < ctx.spill_var.size() && ctx.spill_var[pid]))
                            continue;
                        const uint32_t vid = phi_var[pid];
                        if (hdr_vars.count(vid) || !seen_vars.insert(vid).second)
                            continue;
                        kills.push_back({vid, ctx.spv_type_of(pid)});
                    }
                }
            }
        }
    }
    auto undef_of = [&](uint32_t ty) -> uint32_t { return ctx.m.intern(spv::OpUndef, {ty}, true); };

    // Index shell_returns by block for O(1) lookup at Op::Return
    std::vector<int32_t> ret_idx(nb, -1);
    for (size_t k = 0; k < ir.shell_returns.size(); k++)
        if (ir.shell_returns[k].block < nb)
            ret_idx[ir.shell_returns[k].block] = int32_t(k);

    // Map branch_if -> branch_else / branch_end and branch_else -> branch_if, and open_block -> close_block / open_loop
    // -> close_loop
    std::vector<size_t> if_else(ev.size(), 0), if_end(ev.size(), 0), else_if(ev.size(), 0);
    std::vector<size_t> ob_close(ev.size(), 0), lp_close(ev.size(), 0);
    {
        std::vector<size_t> st, ob_st, lp_st;
        for (size_t i = 0; i < ev.size(); i++) {
            if (ev[i].kind == Event::branch_if)
                st.push_back(i);
            else if (ev[i].kind == Event::branch_else) {
                if_else[st.back()] = i;
                else_if[i] = st.back();
            } else if (ev[i].kind == Event::branch_end) {
                if_end[st.back()] = i;
                st.pop_back();
            } else if (ev[i].kind == Event::open_block) {
                ob_st.push_back(i);
            } else if (ev[i].kind == Event::close_block) {
                ob_close[ob_st.back()] = i;
                ob_st.pop_back();
            } else if (ev[i].kind == Event::open_loop) {
                lp_st.push_back(i);
            } else if (ev[i].kind == Event::close_loop) {
                lp_close[lp_st.back()] = i;
                lp_st.pop_back();
            }
        }
    }

    const bool guard_exit = ctx.sc_guard_lo != 0;
    const bool ring = ctx.v_guard_pc != 0;
    auto guarded = [&](uint32_t h) { return ring && loop_needs_guard(ctx, h); };

    struct LatchForce {
        uint32_t loop = ~0u;
        bool taken_cont = false;
    };
    std::vector<uint8_t> latch_loop(nb, 0);
    std::vector<LatchForce> latch_force;
    std::vector<uint32_t> local_cnt(nb, 0);
    if (ring) {
        latch_force.resize(ev.size());
        std::vector<int8_t> st(nb, -1);
        std::vector<std::pair<size_t, LatchForce>> cand;
        for (size_t i = 0; i < ev.size(); i++) {
            if (ev[i].kind != Event::go_continue)
                continue;
            const uint32_t h = ev[i].b;
            if (h >= nb || !guarded(h))
                continue;
            bool ok = false;
            size_t bif = 0;
            bool taken_cont = false;
            if (i > 0 && i + 1 < ev.size() && ev[i - 1].kind == Event::branch_if &&
                ev[i + 1].kind == Event::branch_else) {
                bif = i - 1;
                taken_cont = true;
                bool other_cont = false;
                for (size_t j = i + 2; j < if_end[bif]; j++)
                    if (ev[j].kind == Event::go_continue && ev[j].b == h)
                        other_cont = true;
                ok = !other_cont;
            } else if (i > 0 && i + 1 < ev.size() && ev[i - 1].kind == Event::branch_else &&
                       ev[i + 1].kind == Event::branch_end) {
                bif = else_if[i - 1];
                taken_cont = false;
                bool other_cont = false;
                for (size_t j = bif + 1; j < i - 1; j++)
                    if (ev[j].kind == Event::go_continue && ev[j].b == h)
                        other_cont = true;
                ok = !other_cont;
            }
            if (st[h] == -1)
                st[h] = ok ? 1 : 0;
            else if (!ok)
                st[h] = 0;
            if (ok)
                cand.push_back({bif, {h, taken_cont}});
        }
        for (size_t h = 0; h < nb; h++)
            if (st[h] == 1)
                latch_loop[h] = 1;
        for (const auto& [bif, lf] : cand)
            if (latch_loop[lf.loop])
                latch_force[bif] = lf;
        if (ctx.wave_mode != WaveMode::Independent) {
            std::vector<uint32_t> lstack;
            std::vector<uint8_t> has_bar(nb, 0);
            const bool w64_xchg = ctx.wave_mode == WaveMode::WorkgroupLockstep;
            for (const Event& e : ev) {
                if (e.kind == Event::open_loop)
                    lstack.push_back(e.a);
                else if (e.kind == Event::close_loop)
                    lstack.pop_back();
                else if (e.kind == Event::node && !lstack.empty() && e.a < nb) {
                    bool bar = false;
                    for (ValueId id : ir.blocks[e.a].body) {
                        const IrInst& ins = ir.insts[id];
                        if (ins.flags & IF_Dead)
                            continue;
                        if (ins.op == Op::Barrier || ins.op == Op::WorkgroupAny) {
                            bar = true;
                            break;
                        }
                        if (w64_xchg && !ctx.is_half_local(id) &&
                            (ins.op == Op::ReadLane || ins.op == Op::ReadFirstLane || ins.op == Op::WriteLane ||
                             ins.op == Op::PermLaneX16 || ins.op == Op::DsSwizzle || ins.op == Op::DsBpermute ||
                             ins.op == Op::Dpp16 || ins.op == Op::Dpp8 || ins.op == Op::MaskAny ||
                             ins.op == Op::MaskEq || ins.op == Op::MaskNe || ins.op == Op::MaskPopCount ||
                             ins.op == Op::MaskFirstOne || ins.op == Op::MaskLo || ins.op == Op::MaskHi ||
                             ins.op == Op::MaskFromLane)) {
                            bar = true;
                            break;
                        }
                    }
                    if (bar)
                        for (uint32_t lh : lstack)
                            if (lh < nb && guarded(lh))
                                has_bar[lh] = 1;
                }
            }
            for (size_t h = 0; h < nb; h++)
                if (has_bar[h])
                    local_cnt[h] = ctx.add_private_var(ctx.t_u32);
        }
    }

    // Pre-pass A: detect natural loop-latch open_blocks (open_loop H { open_block L { body } close_block L; node L;
    // branch_if L { [node C;] go_continue H } else { [node E;] go_break exit_of_H } } close_loop H) so L becomes H's
    // SPIR-V continue construct (`OpLoopMerge %land %cont`), allowing `if (skip) continue;` inside the loop body at
    // O(1) nesting depth.
    std::vector<uint8_t> cont_ob(ev.size(), 0);          // indexed by open_block event index oi
    std::vector<uint8_t> loop_has_cont_ob(ev.size(), 0); // indexed by open_loop event index li
    struct ContLatchInfo {
        uint8_t mode = 0; // 0=none, 1=taken_cont, 2=else_cont
        BlockId cont_node = ~0u;
        BlockId exit_node = ~0u;
    };
    std::vector<ContLatchInfo> cont_latch_if(ev.size());
    {
        struct Encl {
            uint8_t kind; // 1=open_block, 2=open_loop
            uint32_t node;
        };
        std::vector<Encl> encl;
        for (size_t li = 0; li < ev.size(); li++) {
            if (ev[li].kind == Event::open_block) {
                encl.push_back({1, ev[li].a});
                continue;
            }
            if (ev[li].kind == Event::close_block || ev[li].kind == Event::close_loop) {
                encl.pop_back();
                continue;
            }
            if (ev[li].kind != Event::open_loop)
                continue;
            const uint32_t H = ev[li].a;
            const size_t cl = lp_close[li];
            if (!guard_exit && li + 1 < cl && ev[li + 1].kind == Event::open_block) {
                const size_t oi = li + 1;
                const size_t ci = ob_close[oi];
                const uint32_t L = ev[oi].a;
                if (ci + 2 < cl && ev[ci + 1].kind == Event::node && ev[ci + 1].a == L &&
                    ev[ci + 2].kind == Event::branch_if && ev[ci + 2].a == L && if_end[ci + 2] + 1 == cl) {
                    const size_t bif = ci + 2, el = if_else[bif], en = if_end[bif];
                    auto parse_arm = [&](size_t a, size_t b, Event::Kind want, BlockId& opt_node,
                                         uint32_t& tgt) -> bool {
                        opt_node = ~0u;
                        if (b == a + 1 && ev[a].kind == want) {
                            tgt = ev[a].b;
                            return true;
                        }
                        if (b == a + 2 && ev[a].kind == Event::node && ev[a + 1].kind == want) {
                            opt_node = ev[a].a;
                            tgt = ev[a + 1].b;
                            return true;
                        }
                        return false;
                    };
                    BlockId cn = ~0u, enode = ~0u;
                    uint32_t ct = ~0u, bt = ~0u;
                    uint8_t mode = 0;
                    if (parse_arm(bif + 1, el, Event::go_continue, cn, ct) && ct == H &&
                        parse_arm(el + 1, en, Event::go_break, enode, bt)) {
                        mode = 1;
                    } else if (parse_arm(el + 1, en, Event::go_continue, cn, ct) && ct == H &&
                               parse_arm(bif + 1, el, Event::go_break, enode, bt)) {
                        mode = 2;
                    }
                    if (mode != 0) {
                        // Verify exit target is the immediate enclosing open_block above H (so no v_ladder on exit).
                        const bool direct_exit = (!encl.empty() && encl.back().kind == 1 && encl.back().node == bt);
                        // Verify no go_continue targeting H appears inside the loop body (oi..ci).
                        bool body_cont_H = false;
                        for (size_t j = oi + 1; j < ci; j++) {
                            if (ev[j].kind == Event::go_continue && ev[j].b == H) {
                                body_cont_H = true;
                                break;
                            }
                        }
                        if (direct_exit && !body_cont_H) {
                            cont_ob[oi] = 1;
                            loop_has_cont_ob[li] = 1;
                            cont_latch_if[bif] = {mode, cn, enode};
                        }
                    }
                }
            }
            encl.push_back({2, H});
        }
    }

    // Pre-pass B: identify branch_if arms that always terminate (go_break/go_continue/go_return on every path)
    // and promote chained multi-exit open_blocks to single-iteration OpLoopMerge break scopes (do { ... } while(false))
    // strictly when doing so reduces structured nesting depth (with no outer break/continue crossing the block, so zero
    // extra v_ladder/tree_guard overhead is introduced). This prevents hardware convergence barrier exhaustion
    // (e.g. SM120 B0..B11 spill + WARPSYNC.ALL deadlock) without OpSwitch.
    std::vector<uint8_t> br_t_term(ev.size(), 0), br_f_term(ev.size(), 0);
    std::vector<uint8_t> br_flatten_taken(ev.size(), 0); // 1: put taken inside sel, else at depth 0; 2: vice versa
    std::vector<uint8_t> flat_ob(ev.size(), 0);
    {
        struct DepthSt {
            uint8_t kind; // 0=if, 1=open_block, 2=open_loop, 5=cont_ob
            size_t idx;
            uint32_t node;
            bool t_term = false;
            uint32_t norm_t = 0; // normal max nesting depth inside taken arm
            uint32_t flat_t = 0; // flattened max nesting depth inside taken arm (relative to enclosing flat_ob/cont_ob)
            uint32_t cur_norm = 0;
            uint32_t cur_flat = 0;
            bool has_outer_exit = false;
        };
        std::vector<DepthSt> st;
        bool cur_term = false;
        uint32_t cur_norm = 0;
        uint32_t cur_flat =
            0; // depth inside current open_block if it becomes a flat_block (excluding the OpLoopMerge itself)

        for (size_t i = 0; i < ev.size(); i++) {
            const Event& e = ev[i];
            switch (e.kind) {
            case Event::node:
                break;
            case Event::go_break:
                cur_term = true;
                // Mark any open_block strictly inside target e.b as having an outer break crossing it.
                for (size_t k = st.size(); k-- > 0;) {
                    if ((st[k].kind == 1 || st[k].kind == 5) && st[k].node == e.b)
                        break;
                    if (st[k].kind == 1)
                        st[k].has_outer_exit = true;
                }
                break;
            case Event::go_continue:
                cur_term = true;
                for (size_t k = st.size(); k-- > 0;) {
                    if (st[k].kind == 2 && st[k].node == e.b)
                        break;
                    if (st[k].kind == 1)
                        st[k].has_outer_exit = true;
                }
                break;
            case Event::go_return:
                cur_term = true;
                break;
            case Event::open_loop:
            case Event::open_block: {
                const uint8_t k = e.kind == Event::open_loop ? 2 : (cont_ob[i] ? 5 : 1);
                st.push_back({k, i, e.a, false, 0, 0, cur_norm, cur_flat, false});
                cur_term = false;
                cur_norm = 0;
                cur_flat = 0;
                break;
            }
            case Event::close_loop: {
                const DepthSt top = st.back();
                st.pop_back();
                const uint32_t loop_d = 1u + cur_norm;
                cur_norm = std::max(top.cur_norm, loop_d);
                cur_flat = std::max(top.cur_flat, loop_d);
                cur_term = false;
                break;
            }
            case Event::close_block: {
                const DepthSt top = st.back();
                st.pop_back();
                uint32_t chosen_d = cur_norm;
                if (top.kind == 5) {
                    // cont_ob adds ZERO extra OpLoopMerge (uses enclosing loop's continue target): always flatten!
                    chosen_d = cur_flat;
                } else {
                    const uint32_t block_flat_d = 1u + cur_flat; // +1 for the single-iter OpLoopMerge itself
                    if (!ctx.opts.caps.no_flat_break_scopes && !top.has_outer_exit && block_flat_d < cur_norm) {
                        flat_ob[top.idx] = 1;
                        chosen_d = block_flat_d;
                    }
                }
                cur_norm = std::max(top.cur_norm, chosen_d);
                cur_flat = std::max(top.cur_flat, chosen_d);
                cur_term = false;
                break;
            }
            case Event::branch_if:
                st.push_back({0, i, e.a, false, 0, 0, cur_norm, cur_flat, false});
                cur_term = false;
                cur_norm = 0;
                cur_flat = 0;
                break;
            case Event::branch_else:
                st.back().t_term = cur_term;
                st.back().norm_t = cur_norm;
                st.back().flat_t = cur_flat;
                cur_term = false;
                cur_norm = 0;
                cur_flat = 0;
                break;
            case Event::branch_end: {
                const DepthSt top = st.back();
                st.pop_back();
                const bool ft = cur_term;
                const uint32_t norm_f = cur_norm;
                const uint32_t flat_f = cur_flat;
                const bool lf = ring && latch_force[top.idx].loop != ~0u;
                const bool tt = !lf && top.t_term;
                const bool fterm = !lf && ft;
                br_t_term[top.idx] = tt ? 1 : 0;
                br_f_term[top.idx] = fterm ? 1 : 0;
                cur_term = tt && fterm;

                const uint32_t norm_if = 1u + std::max(top.norm_t, norm_f);
                uint32_t flat_if = norm_if;
                // Find innermost enclosing block/loop (skipping ifs) to see if we're directly inside an open_block or
                // cont_ob
                bool under_ob = false;
                uint32_t ob_node = 0;
                for (size_t k = st.size(); k-- > 0;) {
                    if (st[k].kind == 0)
                        continue;
                    if (st[k].kind == 1 || st[k].kind == 5) {
                        under_ob = true;
                        ob_node = st[k].node;
                    }
                    break;
                }
                const size_t el = if_else[top.idx], en = if_end[top.idx];
                const bool both_bare = (el == top.idx + 2) && (en == el + 2);
                if (under_ob && (tt || fterm) && !both_bare) {
                    const bool bare_t = tt && (el == top.idx + 2) && ev[top.idx + 1].kind == Event::go_break &&
                                        ev[top.idx + 1].b == ob_node;
                    const bool bare_f =
                        fterm && (en == el + 2) && ev[el + 1].kind == Event::go_break && ev[el + 1].b == ob_node;
                    // Cost of putting taken in selection & else at depth 0 (requires tt):
                    const uint32_t cost_t = tt ? std::max(bare_t ? 0u : (1u + top.norm_t), flat_f) : ~0u;
                    // Cost of putting else in selection & taken at depth 0 (requires fterm):
                    const uint32_t cost_f = fterm ? std::max(bare_f ? 0u : (1u + norm_f), top.flat_t) : ~0u;
                    if (cost_t <= cost_f && cost_t <= flat_if) {
                        flat_if = cost_t;
                        br_flatten_taken[top.idx] = 1;
                    } else if (cost_f < cost_t && cost_f <= flat_if) {
                        flat_if = cost_f;
                        br_flatten_taken[top.idx] = 2;
                    }
                }
                cur_norm = std::max(top.cur_norm, norm_if);
                cur_flat = std::max(top.cur_flat, flat_if);
                break;
            }
            }
        }
    }

    // Flat merge-frame pre-pass (identical to walk.cpp, plus flat_ob single-iteration break scopes as kind=4)
    std::vector<uint8_t> skipped, targeted, cont_target;
    std::vector<uint32_t> ev_ordinal(ev.size(), 0);
    bool uses_target = false;
    {
        std::vector<uint32_t> stack;
        std::vector<std::pair<uint8_t, uint32_t>> info;
        for (size_t ei = 0; ei < ev.size(); ei++) {
            const Event& e = ev[ei];
            switch (e.kind) {
            case Event::open_loop:
            case Event::open_block:
            case Event::branch_if: {
                const uint8_t k = e.kind == Event::open_loop    ? 2
                                  : e.kind == Event::open_block ? (cont_ob[ei]   ? 5
                                                                   : flat_ob[ei] ? 4
                                                                                 : 1)
                                                                : 0;
                ev_ordinal[ei] = uint32_t(info.size());
                stack.push_back(uint32_t(info.size()));
                info.push_back({k, e.a});
                skipped.push_back(0);
                targeted.push_back(0);
                cont_target.push_back(0);
                if (e.kind == Event::open_loop && (guard_exit || (e.a < nb && guarded(e.a) && !latch_loop[e.a]))) {
                    uint32_t outer_loops = 0;
                    for (size_t j = stack.size() - 1; j-- > 0;) {
                        auto [kind, node] = info[stack[j]];
                        (void)node;
                        if (kind == 0)
                            continue;
                        if (kind == 1 || kind == 4 || kind == 5) {
                            if (outer_loops > 0) {
                                targeted[stack[j]] = 1;
                                uses_target = true;
                            }
                            break;
                        }
                        if (kind == 2)
                            outer_loops++;
                    }
                }
                break;
            }
            case Event::close_loop:
            case Event::close_block:
            case Event::branch_end:
                stack.pop_back();
                break;
            case Event::go_break: {
                bool seen_loop = false;
                uint32_t outer_loops = 0;
                std::vector<uint32_t> crossed_blocks;
                for (size_t k = stack.size(); k-- > 0;) {
                    auto [kind, node] = info[stack[k]];
                    if (kind == 0)
                        continue;
                    if ((kind == 1 || kind == 4 || kind == 5) && node == e.b) {
                        if ((kind == 4 || kind == 5) && !seen_loop && outer_loops == 0)
                            break; // direct structured break to flat_block land or enclosing loop cont
                        if (!crossed_blocks.empty() || outer_loops > 0) {
                            for (uint32_t o : crossed_blocks)
                                skipped[o] = 1;
                            targeted[stack[k]] = 1;
                            uses_target = true;
                        }
                        break;
                    }
                    if (kind == 2) {
                        if (!seen_loop) {
                            seen_loop = true;
                            crossed_blocks.clear();
                        } else
                            outer_loops++;
                    } else if (kind == 4) {
                        if (!seen_loop) {
                            seen_loop = true;
                            crossed_blocks.clear();
                        } else
                            outer_loops++;
                        crossed_blocks.push_back(stack[k]);
                    } else if (kind == 1 || kind == 5) {
                        crossed_blocks.push_back(stack[k]);
                    }
                }
                break;
            }
            case Event::go_continue: {
                bool seen_loop = false;
                std::vector<uint32_t> crossed_blocks;
                for (size_t k = stack.size(); k-- > 0;) {
                    auto [kind, node] = info[stack[k]];
                    if (kind == 0)
                        continue;
                    if (kind == 2 && node == e.b) {
                        if (seen_loop) {
                            for (uint32_t o : crossed_blocks)
                                skipped[o] = 1;
                            cont_target[stack[k]] = 1;
                            uses_target = true;
                        }
                        break;
                    }
                    if (kind == 2) {
                        if (!seen_loop) {
                            seen_loop = true;
                            crossed_blocks.clear();
                        }
                    } else if ((kind == 1 || kind == 4 || kind == 5) && seen_loop) {
                        crossed_blocks.push_back(stack[k]);
                    }
                }
                break;
            }
            default:
                break;
            }
        }
    }

    if (uses_target)
        ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(0)});
    if (reset_guard_counters) {
        if (ctx.v_guard_trips)
            ctx.m.op0(spv::OpStore, {ctx.v_guard_trips, ctx.c32(0)});
        if (ctx.v_guard_pc)
            ctx.m.op0(spv::OpStore, {ctx.v_guard_pc, ctx.c32(0)});
    }

    struct Frame {
        uint8_t kind = 0; // 0=if, 1=open_block, 2=loop, 3=tree_guard, 4=flat_block (single-iter OpLoopMerge)
        uint32_t node = 0;
        uint32_t land = 0, cont = 0, ifm = 0, fall = 0, ordinal = 0;
        bool used = false;
    };
    struct PendingExitRec {
        uint32_t loop = ~0u, hit = 0;
        bool on_else = false;
        bool skip_else = false;
    };
    struct FlatIf {
        uint8_t kind = 0; // 0=skip_end, 1=taken_term, 2=else_bare_break, 3=else_term_p0, 4=else_term_p1
        size_t taken_start = 0, taken_end = 0, end_idx = 0;
        uint32_t merge_lbl = 0;
        size_t base_frames = 0;
    };
    std::vector<Frame> frames;
    std::vector<PendingExitRec> pending_rec;
    std::vector<FlatIf> flat_ifs;

    auto start = [&](uint32_t lbl) {
        ctx.m.label(lbl);
        ctx.cur_open = true;
        ctx.cur_gen++;
    };
    auto branch = [&](uint32_t lbl) {
        ctx.m.op0(spv::OpBranch, {lbl});
        ctx.cur_open = false;
    };
    auto close_tree_guards_above = [&](size_t base) {
        while (frames.size() > base && frames.back().kind == 3) {
            const uint32_t after = frames.back().land;
            if (ctx.cur_open)
                branch(after);
            start(after);
            frames.pop_back();
        }
    };
    auto close_tree_guards = [&]() { close_tree_guards_above(0); };
    auto emit_ring_record = [&](uint32_t h, uint32_t hit) {
        const uint32_t was = ctx.m.op(spv::OpLoad, ctx.t_bool, {ctx.v_guard_tripped});
        const uint32_t first =
            ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, hit, ctx.un_op(spv::OpLogicalNot, ctx.t_bool, was));
        ctx.m.op0(spv::OpStore, {ctx.v_guard_tripped, ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, was, hit)});
        const uint32_t old_pc = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_guard_pc});
        const uint32_t lpc = ctx.c32(loop_header_pc(ctx, h));
        ctx.m.op0(spv::OpStore, {ctx.v_guard_pc, ctx.sel(ctx.t_u32, first, lpc, old_pc)});
    };
    auto emit_ring_count = [&](uint32_t h) {
        const uint32_t ctr = (h < nb && local_cnt[h]) ? local_cnt[h] : ctx.v_guard_trips;
        const uint32_t cnt = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.m.op(spv::OpLoad, ctx.t_u32, {ctr}), ctx.c32(1));
        ctx.m.op0(spv::OpStore, {ctr, cnt});
        return ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, cnt, ctx.c32(kLoopGuardLimit));
    };
    auto simple_break_tid = [&](size_t idx, uint32_t& out_tid) -> bool {
        if (idx >= ev.size() || ev[idx].kind != Event::go_break)
            return false;
        uint32_t crossed_blocks = 0;
        for (size_t f = frames.size(); f-- > 0;) {
            if (frames[f].kind == 0 || frames[f].kind == 3)
                continue;
            if (frames[f].kind == 2 || frames[f].kind == 4)
                return false;
            if (frames[f].kind == 1 && frames[f].node == ev[idx].b) {
                out_tid = crossed_blocks > 0 ? block_tid(ev[idx].b) : 0u;
                return true;
            }
            if (frames[f].kind == 1)
                crossed_blocks++;
        }
        return false;
    };

    auto emit_node_block = [&](BlockId b) -> bool {
        if (on_node && on_node(b))
            return true;
        const IrBlock& B = ir.blocks[b];
        ctx.cur_gen++;
        for (ValueId pid : B.phis) {
            const IrInst& pins = ir.insts[pid];
            if ((pins.flags & IF_Dead) || pid >= phi_var.size() || !phi_var[pid])
                continue;
            const uint32_t ld = ctx.m.op(spv::OpLoad, ctx.spv_type_of(pid), {phi_var[pid]});
            ctx.block_val[pid] = ld;
            ctx.block_val_gen[pid] = ctx.cur_gen;
            if (t_spill && !t_spill->helper_depth && !ctx.spill_var[pid])
                t_spill->defs.push_back({ld, uint32_t(ctx.m.code.size()), pid});
        }
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (!emit_instruction(ctx, shell, id, ins))
                return false;
        }
        for (BlockId succ : B.succs) {
            if (!in_cfg(succ))
                continue;
            for (ValueId pid : ir.blocks[succ].phis) {
                const IrInst& pins = ir.insts[pid];
                if ((pins.flags & IF_Dead) || pid >= phi_var.size() || !phi_var[pid])
                    continue;
                const auto& ex = pins.extra;
                for (size_t k = 0; k < ex.size(); k += 2) {
                    if (ex[k + 1] == b) {
                        ctx.m.op0(spv::OpStore, {phi_var[pid], ctx.is_lane_only_mask(pid) ? ctx.val_as_lane_b1(ex[k])
                                                                                          : ctx.val(ex[k])});
                        break;
                    }
                }
            }
        }
        if (!on_return && B.term && ir.insts[B.term].op == Op::Return &&
            !shell.emit_stage_op(ctx, B.term, ir.insts[B.term]))
            return false;
        return true;
    };

    for (size_t ei = 0; ei < ev.size(); ei++) {
        const Event& e = ev[ei];
        switch (e.kind) {
        case Event::open_loop: {
            Frame f{2, e.a, ctx.m.id(), ctx.m.id(), 0, loop_has_cont_ob[ei] ? 1u : 0u, ev_ordinal[ei], false};
            const uint32_t hdr = ctx.m.id(), body = ctx.m.id();
            if (ctx.cur_open) {
                if (ring && e.a < nb && local_cnt[e.a])
                    ctx.m.op0(spv::OpStore, {local_cnt[e.a], ctx.c32(0)});
                branch(hdr);
            }
            start(hdr);
            ctx.m.op0(spv::OpLoopMerge, {f.land, f.cont, 0});
            ctx.m.op0(spv::OpBranch, {body});
            start(body);
            if (e.a < nb) {
                for (const auto& [vid, pty] : loop_kill_phis[e.a])
                    ctx.m.op0(spv::OpStore, {vid, undef_of(pty)});
            }
            f.ifm = hdr;
            frames.push_back(f);
            if (guard_exit) {
                const uint32_t cnt = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_guard_trips});
                ctx.m.op0(spv::OpStore, {ctx.v_guard_trips, ctx.bin_op(spv::OpIAdd, ctx.t_u32, cnt, ctx.c32(1))});
                const uint32_t tripped =
                    ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, cnt, ctx.c32(kLoopGuardLimit));
                const uint32_t trap = ctx.m.id(), cont_body = ctx.m.id();
                ctx.m.op0(spv::OpSelectionMerge, {cont_body, 0});
                ctx.m.op0(spv::OpBranchConditional, {tripped, trap, cont_body});
                ctx.cur_open = false;
                start(trap);
                const uint32_t lo64 = ctx.m.op(spv::OpUConvert, ctx.t_u64, {ctx.sc_guard_lo});
                const uint32_t hi64 = ctx.m.op(spv::OpUConvert, ctx.t_u64, {ctx.sc_guard_hi});
                const uint32_t addr = ctx.bin_op(spv::OpBitwiseOr, ctx.t_u64, lo64,
                                                 ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64, hi64, ctx.c32(32)));
                const uint32_t has_addr = ctx.bin_op(spv::OpINotEqual, ctx.t_bool, addr, ctx.c64(0));
                const uint32_t rec_blk = ctx.m.id(), rec_done = ctx.m.id();
                ctx.m.op0(spv::OpSelectionMerge, {rec_done, 0});
                ctx.m.op0(spv::OpBranchConditional, {has_addr, rec_blk, rec_done});
                ctx.cur_open = false;
                start(rec_blk);
                const uint32_t pu32 = ctx.t_pu32_psb();
                const uint32_t p0 = ctx.m.op(spv::OpConvertUToPtr, pu32, {addr});
                const uint32_t prev =
                    ctx.m.op(spv::OpAtomicExchange, ctx.t_u32, {p0, ctx.c32(spv::ScopeDevice), ctx.c32(0), ctx.c32(1)});
                const uint32_t first = ctx.bin_op(spv::OpIEqual, ctx.t_bool, prev, ctx.c32(0));
                const uint32_t wr_blk = ctx.m.id(), wr_done = ctx.m.id();
                ctx.m.op0(spv::OpSelectionMerge, {wr_done, 0});
                ctx.m.op0(spv::OpBranchConditional, {first, wr_blk, wr_done});
                ctx.cur_open = false;
                start(wr_blk);
                const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                auto store_g = [&](uint64_t off, uint32_t val) {
                    const uint32_t p =
                        ctx.m.op(spv::OpConvertUToPtr, pu32, {ctx.bin_op(spv::OpIAdd, ctx.t_u64, addr, ctx.c64(off))});
                    ctx.m.op0(spv::OpStore, {p, val, mem_mask, 4});
                };
                store_g(4, ctx.c32(loop_header_pc(ctx, e.a)));
                store_g(8, ctx.c32(0));
                store_g(12, ctx.v_lane ? ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_lane}) : ctx.c32(0));
                branch(wr_done);
                start(wr_done);
                branch(rec_done);
                start(rec_done);
                ctx.m.op0(spv::OpStore, {ctx.v_guard_tripped, ctx.cbool(true)});
                uint32_t tgt_block = ~0u, outer_loops = 0;
                for (size_t k = frames.size() - 1; k-- > 0;) {
                    if (frames[k].kind == 0 || frames[k].kind == 3)
                        continue;
                    if (frames[k].kind == 1 || frames[k].kind == 4) {
                        tgt_block = frames[k].node;
                        break;
                    }
                    if (frames[k].kind == 2)
                        outer_loops++;
                }
                if (tgt_block != ~0u) {
                    if (outer_loops > 0)
                        ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(block_tid(tgt_block))});
                    frames.back().used = true;
                    branch(frames.back().land);
                } else {
                    emit_ret();
                }
                start(cont_body);
            }
            break;
        }
        case Event::close_loop: {
            close_tree_guards();
            Frame& fl = frames.back();
            if (fl.fall == 1u) {
                // Loop's continue construct + conditional backedge were already emitted by cont_ob + cont_latch_if.
                Frame f = fl;
                start(f.land);
                if (ring && f.node < nb && guarded(f.node) && !latch_loop[f.node]) {
                    const uint32_t ctr = local_cnt[f.node] ? local_cnt[f.node] : ctx.v_guard_trips;
                    const uint32_t at_lim =
                        ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, ctx.m.op(spv::OpLoad, ctx.t_u32, {ctr}),
                                   ctx.c32(kLoopGuardLimit));
                    emit_ring_record(f.node, at_lim);
                }
                if (f.used) {
                    ctx.cur_open = true;
                } else {
                    ctx.m.op0(spv::OpUnreachable, {});
                    ctx.cur_open = false;
                }
                frames.pop_back();
                break;
            }
            if (ctx.cur_open) {
                if (cont_target[fl.ordinal]) {
                    const uint32_t v = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_ladder});
                    const uint32_t is_c = ctx.bin_op(spv::OpIEqual, ctx.t_bool, v, ctx.c32(cont_tid(fl.node)));
                    const uint32_t do_c = ctx.m.id(), unr = ctx.m.id();
                    fl.used = true;
                    ctx.m.op0(spv::OpSelectionMerge, {unr, 0});
                    ctx.m.op0(spv::OpBranchConditional, {is_c, do_c, fl.land});
                    ctx.m.label(do_c);
                    ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(0)});
                    ctx.m.op0(spv::OpBranch, {fl.cont});
                    ctx.m.label(unr);
                    ctx.m.op0(spv::OpUnreachable, {});
                    ctx.cur_open = false;
                } else {
                    fl.used = true;
                    branch(fl.land);
                }
            }
            Frame f = fl;
            start(f.cont);
            if (ring && f.node < nb && guarded(f.node) && !latch_loop[f.node]) {
                const uint32_t hit = emit_ring_count(f.node);
                uint32_t tgt_block = ~0u, outer_loops = 0;
                for (size_t k = frames.size() - 1; k-- > 0;) {
                    if (frames[k].kind == 0 || frames[k].kind == 3)
                        continue;
                    if (frames[k].kind == 1 || frames[k].kind == 4) {
                        tgt_block = frames[k].node;
                        break;
                    }
                    if (frames[k].kind == 2)
                        outer_loops++;
                }
                if (tgt_block != ~0u && outer_loops > 0)
                    ctx.m.op0(spv::OpStore,
                              {ctx.v_ladder, ctx.sel(ctx.t_u32, hit, ctx.c32(block_tid(tgt_block)), ctx.c32(0))});
                ctx.m.op0(spv::OpBranchConditional, {hit, f.land, f.ifm});
                ctx.cur_open = false;
                start(f.land);
                const uint32_t ctr = local_cnt[f.node] ? local_cnt[f.node] : ctx.v_guard_trips;
                const uint32_t at_lim = ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool,
                                                   ctx.m.op(spv::OpLoad, ctx.t_u32, {ctr}), ctx.c32(kLoopGuardLimit));
                emit_ring_record(f.node, at_lim);
                if (tgt_block == ~0u && !f.used) {
                    emit_ret();
                } else {
                    ctx.cur_open = true;
                }
                frames.pop_back();
                break;
            }
            branch(f.ifm);
            start(f.land);
            if (f.used) {
                ctx.cur_open = true;
            } else {
                ctx.m.op0(spv::OpUnreachable, {});
                ctx.cur_open = false;
            }
            frames.pop_back();
            break;
        }
        case Event::open_block:
            if (cont_ob[ei]) {
                // Loop-latch open_block directly inside open_loop: its merge target IS the enclosing loop's cont block.
                frames.push_back(Frame{5, e.a, frames.back().cont, 0, frames.back().ifm, 0, ev_ordinal[ei], false});
            } else if (flat_ob[ei]) {
                Frame f{4, e.a, ctx.m.id(), ctx.m.id(), 0, 0, ev_ordinal[ei], false};
                const uint32_t hdr = ctx.m.id(), body = ctx.m.id();
                if (ctx.cur_open)
                    branch(hdr);
                start(hdr);
                ctx.m.op0(spv::OpLoopMerge, {f.land, f.cont, 0});
                ctx.m.op0(spv::OpBranch, {body});
                start(body);
                f.ifm = hdr;
                frames.push_back(f);
            } else {
                frames.push_back(Frame{1, e.a, 0, 0, 0, 0, ev_ordinal[ei], false});
            }
            break;
        case Event::close_block: {
            close_tree_guards();
            Frame f = frames.back();
            if ((f.kind == 4 || f.kind == 5) && ctx.cur_open) {
                f.used = true;
                branch(f.land);
            }
            frames.pop_back();
            if (f.kind == 4) {
                start(f.cont);
                branch(f.ifm);
                start(f.land);
                if (f.used) {
                    ctx.cur_open = true;
                } else {
                    ctx.m.op0(spv::OpUnreachable, {});
                    ctx.cur_open = false;
                }
            } else if (f.kind == 5) {
                start(f.land);
                ctx.cur_open = true;
            }
            const bool is_skip = skipped[f.ordinal] != 0;
            const bool is_tgt = targeted[f.ordinal] != 0;
            if (!is_skip) {
                if (is_tgt && ctx.cur_open)
                    ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(0)});
            } else if (ctx.cur_open) {
                const uint32_t v = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_ladder});
                uint32_t run = ctx.bin_op(spv::OpIEqual, ctx.t_bool, v, ctx.c32(0));
                if (is_tgt)
                    run = ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, run,
                                     ctx.bin_op(spv::OpIEqual, ctx.t_bool, v, ctx.c32(block_tid(f.node))));
                const uint32_t do_tree = ctx.m.id(), after = ctx.m.id();
                ctx.m.op0(spv::OpSelectionMerge, {after, 0});
                ctx.m.op0(spv::OpBranchConditional, {run, do_tree, after});
                start(do_tree);
                if (is_tgt)
                    ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(0)});
                frames.push_back(Frame{3, f.node, after, 0, after, 0, 0, true});
            }
            break;
        }
        case Event::node: {
            if (!emit_node_block(e.a))
                return;
            break;
        }
        case Event::branch_if: {
            const BlockId b = e.a;
            const IrInst& tm = ir.insts[ir.blocks[b].term];
            uint32_t cond = tm.op == Op::CondBranch ? ctx.val(tm.args[0]) : ctx.cbool(true);
            if (cont_latch_if[ei].mode != 0) {
                // Single backedge block at the end of a loop's continue construct:
                // apply any loop-guard forced exit before selecting optional arm node(s), so a guard-tripped
                // iteration skips cont_node and takes exit_node before OpBranchConditional keep hdr land.
                Frame& hl = frames.back();
                const ContLatchInfo& cli = cont_latch_if[ei];
                const bool taken_cont = (cli.mode == 1);
                uint32_t keep = taken_cont ? cond : ctx.un_op(spv::OpLogicalNot, ctx.t_bool, cond);
                if (ring && hl.node < nb && guarded(hl.node)) {
                    if (latch_loop[hl.node]) {
                        const uint32_t hit = emit_ring_count(hl.node);
                        keep = ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, keep,
                                          ctx.un_op(spv::OpLogicalNot, ctx.t_bool, hit));
                        emit_ring_record(hl.node, hit);
                    } else {
                        // Guard counter increments only on actual backedge iterations (keep == true).
                        const uint32_t ctr = local_cnt[hl.node] ? local_cnt[hl.node] : ctx.v_guard_trips;
                        const uint32_t old_c = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctr});
                        const uint32_t inc_c =
                            ctx.bin_op(spv::OpIAdd, ctx.t_u32, old_c, ctx.sel(ctx.t_u32, keep, ctx.c32(1), ctx.c32(0)));
                        ctx.m.op0(spv::OpStore, {ctr, inc_c});
                        const uint32_t hit =
                            ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, inc_c, ctx.c32(kLoopGuardLimit));
                        const uint32_t tripped = ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, keep, hit);
                        uint32_t tgt_block = ~0u, outer_loops = 0;
                        for (size_t k = frames.size() - 1; k-- > 0;) {
                            if (frames[k].kind == 0 || frames[k].kind == 3)
                                continue;
                            if (frames[k].kind == 1 || frames[k].kind == 4 || frames[k].kind == 5) {
                                tgt_block = frames[k].node;
                                break;
                            }
                            if (frames[k].kind == 2)
                                outer_loops++;
                        }
                        if (tgt_block != ~0u && outer_loops > 0) {
                            const uint32_t prev_l = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_ladder});
                            ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.sel(ctx.t_u32, tripped,
                                                                           ctx.c32(block_tid(tgt_block)), prev_l)});
                        }
                        keep = ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, keep,
                                          ctx.un_op(spv::OpLogicalNot, ctx.t_bool, hit));
                    }
                }
                if (cli.cont_node != ~0u || cli.exit_node != ~0u) {
                    const uint32_t back = ctx.m.id();
                    const uint32_t c_lbl = cli.cont_node != ~0u ? ctx.m.id() : back;
                    const uint32_t e_lbl = cli.exit_node != ~0u ? ctx.m.id() : back;
                    ctx.m.op0(spv::OpSelectionMerge, {back, 0});
                    ctx.m.op0(spv::OpBranchConditional, {keep, c_lbl, e_lbl});
                    ctx.cur_open = false;
                    if (cli.cont_node != ~0u) {
                        start(c_lbl);
                        if (!emit_node_block(cli.cont_node))
                            return;
                        if (ctx.cur_open)
                            branch(back);
                    }
                    if (cli.exit_node != ~0u) {
                        start(e_lbl);
                        if (!emit_node_block(cli.exit_node))
                            return;
                        if (ctx.cur_open)
                            branch(back);
                    }
                    start(back);
                }
                hl.used = true;
                ctx.m.op0(spv::OpBranchConditional, {keep, hl.ifm, hl.land});
                ctx.cur_open = false;
                ei = if_end[ei];
                break;
            }
            PendingExitRec pr;
            if (ring && latch_force[ei].loop != ~0u) {
                const uint32_t hit = emit_ring_count(latch_force[ei].loop);
                cond = latch_force[ei].taken_cont ? ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, cond,
                                                               ctx.un_op(spv::OpLogicalNot, ctx.t_bool, hit))
                                                  : ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, cond, hit);
                pr = {latch_force[ei].loop, hit, latch_force[ei].taken_cont, false};
            }
            const size_t el = if_else[ei], en = if_end[ei];
            // Flatten early-exit and else-if chains directly under an enclosing flat_block (4) or cont_ob (5).
            if (pr.loop == ~0u && br_flatten_taken[ei] != 0) {
                size_t fi_flat = frames.size();
                for (size_t k = frames.size(); k-- > 0;) {
                    if (frames[k].kind == 3)
                        continue;
                    if (frames[k].kind == 4 || frames[k].kind == 5)
                        fi_flat = k;
                    break;
                }
                if (fi_flat < frames.size()) {
                    Frame& fb = frames[fi_flat];
                    const bool flatten_taken = (br_flatten_taken[ei] == 1);
                    if (flatten_taken) {
                        const bool bare_brk =
                            (el == ei + 2) && ev[ei + 1].kind == Event::go_break && ev[ei + 1].b == fb.node;
                        const uint32_t cont_lbl = ctx.m.id();
                        if (bare_brk) {
                            fb.used = true;
                            ctx.m.op0(spv::OpSelectionMerge, {cont_lbl, 0});
                            ctx.m.op0(spv::OpBranchConditional, {cond, fb.land, cont_lbl});
                            start(cont_lbl);
                            flat_ifs.push_back({0, 0, el, en, 0, 0});
                            ei = el;
                            break;
                        }
                        const uint32_t taken_lbl = ctx.m.id();
                        ctx.m.op0(spv::OpSelectionMerge, {cont_lbl, 0});
                        ctx.m.op0(spv::OpBranchConditional, {cond, taken_lbl, cont_lbl});
                        start(taken_lbl);
                        flat_ifs.push_back({1, 0, el, en, cont_lbl, frames.size()});
                        break;
                    } else {
                        const bool bare_brk =
                            (en == el + 2) && ev[el + 1].kind == Event::go_break && ev[el + 1].b == fb.node;
                        const uint32_t cont_lbl = ctx.m.id();
                        if (bare_brk) {
                            fb.used = true;
                            ctx.m.op0(spv::OpSelectionMerge, {cont_lbl, 0});
                            ctx.m.op0(spv::OpBranchConditional, {cond, cont_lbl, fb.land});
                            start(cont_lbl);
                            flat_ifs.push_back({2, 0, el, en, 0, 0});
                            break;
                        }
                        const uint32_t else_lbl = ctx.m.id();
                        ctx.m.op0(spv::OpSelectionMerge, {cont_lbl, 0});
                        ctx.m.op0(spv::OpBranchConditional, {cond, cont_lbl, else_lbl});
                        start(else_lbl);
                        flat_ifs.push_back({3, ei + 1, el, en, cont_lbl, frames.size()});
                        ei = el;
                        break;
                    }
                }
            }
            uint32_t tid_t = 0, tid_f = 0;
            const bool empty_taken =
                (pr.loop == ~0u || pr.on_else) && (el == ei + 2) && simple_break_tid(ei + 1, tid_t);
            const bool empty_else =
                (pr.loop == ~0u || !pr.on_else) && (en == el + 2) && simple_break_tid(el + 1, tid_f);
            if (empty_taken && empty_else && pr.loop == ~0u) {
                if (tid_t != 0 || tid_f != 0)
                    ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.sel(ctx.t_u32, cond, ctx.c32(tid_t), ctx.c32(tid_f))});
                ei = en;
                break;
            }
            if (empty_taken && tid_t != 0)
                ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.sel(ctx.t_u32, cond, ctx.c32(tid_t), ctx.c32(0))});
            else if (empty_else && tid_f != 0)
                ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.sel(ctx.t_u32, cond, ctx.c32(0), ctx.c32(tid_f))});
            pr.skip_else = empty_else;
            Frame f{0, b, 0, 0, ctx.m.id(), empty_else ? 0u : ctx.m.id(), ev_ordinal[ei], empty_taken || empty_else};
            const uint32_t taken = empty_taken ? f.ifm : ctx.m.id();
            const uint32_t fall = empty_else ? f.ifm : f.fall;
            ctx.m.op0(spv::OpSelectionMerge, {f.ifm, 0});
            ctx.m.op0(spv::OpBranchConditional, {cond, taken, fall});
            ctx.cur_open = false;
            frames.push_back(f);
            pending_rec.push_back(pr);
            if (empty_taken) {
                ei++;
            } else {
                start(taken);
                if (pr.loop != ~0u && !pr.on_else)
                    emit_ring_record(pr.loop, pr.hit);
            }
            break;
        }
        case Event::branch_else: {
            if (!flat_ifs.empty() && flat_ifs.back().taken_end == ei) {
                FlatIf& fi = flat_ifs.back();
                if (fi.kind == 1) {
                    close_tree_guards_above(fi.base_frames);
                    if (ctx.cur_open)
                        branch(fi.merge_lbl);
                    start(fi.merge_lbl);
                    fi.kind = 0;
                    break;
                }
                if (fi.kind == 2 || fi.kind == 4) {
                    const size_t skip_to = fi.end_idx;
                    flat_ifs.pop_back();
                    ei = skip_to;
                    break;
                }
            }
            close_tree_guards();
            Frame& f = frames.back();
            if (ctx.cur_open) {
                f.used = true;
                branch(f.ifm);
            }
            const PendingExitRec& pr = pending_rec.back();
            if (pr.skip_else) {
                ei++;
            } else {
                start(f.fall);
                if (pr.loop != ~0u && pr.on_else)
                    emit_ring_record(pr.loop, pr.hit);
            }
            break;
        }
        case Event::branch_end: {
            if (!flat_ifs.empty() && flat_ifs.back().end_idx == ei) {
                FlatIf& fi = flat_ifs.back();
                if (fi.kind == 0) {
                    flat_ifs.pop_back();
                    break;
                }
                if (fi.kind == 3) {
                    close_tree_guards_above(fi.base_frames);
                    if (ctx.cur_open)
                        branch(fi.merge_lbl);
                    start(fi.merge_lbl);
                    fi.kind = 4;
                    ei = fi.taken_start - 1;
                    break;
                }
            }
            close_tree_guards();
            Frame f = frames.back();
            if (ctx.cur_open) {
                f.used = true;
                branch(f.ifm);
            }
            start(f.ifm);
            if (f.used) {
                ctx.cur_open = true;
            } else {
                ctx.m.op0(spv::OpUnreachable, {});
                ctx.cur_open = false;
            }
            frames.pop_back();
            pending_rec.pop_back();
            break;
        }
        case Event::go_continue: {
            size_t loop_in = frames.size();
            for (size_t f = frames.size(); f-- > 0;) {
                if (frames[f].kind != 2 && frames[f].kind != 4)
                    continue;
                if (loop_in == frames.size())
                    loop_in = f;
                if (frames[f].kind == 2 && frames[f].node == e.b) {
                    if (loop_in == f) {
                        branch(frames[f].cont);
                    } else {
                        ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(cont_tid(e.b))});
                        frames[loop_in].used = true;
                        branch(frames[loop_in].land);
                    }
                    break;
                }
            }
            break;
        }
        case Event::go_break: {
            size_t loop_in = frames.size();
            uint32_t outer_loops = 0, crossed_blocks = 0;
            for (size_t f = frames.size(); f-- > 0;) {
                if (frames[f].kind == 0 || frames[f].kind == 3)
                    continue;
                if ((frames[f].kind == 1 || frames[f].kind == 4 || frames[f].kind == 5) && frames[f].node == e.b) {
                    if ((frames[f].kind == 4 || frames[f].kind == 5) && loop_in == frames.size()) {
                        frames[f].used = true;
                        branch(frames[f].land);
                    } else if (loop_in != frames.size()) {
                        if (crossed_blocks > 0 || outer_loops > 0)
                            ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(block_tid(e.b))});
                        frames[loop_in].used = true;
                        branch(frames[loop_in].land);
                    } else {
                        if (crossed_blocks > 0)
                            ctx.m.op0(spv::OpStore, {ctx.v_ladder, ctx.c32(block_tid(e.b))});
                        for (size_t s = frames.size(); s-- > f + 1;) {
                            if (frames[s].kind == 0 || frames[s].kind == 3) {
                                frames[s].used = true;
                                branch(frames[s].ifm);
                                break;
                            }
                        }
                    }
                    break;
                }
                if (frames[f].kind == 2) {
                    if (loop_in == frames.size()) {
                        loop_in = f;
                        crossed_blocks = 0;
                    } else
                        outer_loops++;
                } else if (frames[f].kind == 4) {
                    if (loop_in == frames.size()) {
                        loop_in = f;
                        crossed_blocks = 0;
                    } else
                        outer_loops++;
                    crossed_blocks++;
                } else if (frames[f].kind == 1 || frames[f].kind == 5) {
                    crossed_blocks++;
                }
            }
            break;
        }
        case Event::go_return:
            emit_ret();
            break;
        }
        if (ctx.failed)
            return;
    }
    close_tree_guards();
}

void emit_structured_cfg(SpvEmitCtx& ctx, StageShell& shell, const Cfg& cfg, const Structure& st,
                         const std::vector<uint32_t>& phi_var, const std::function<void()>& on_return,
                         bool reset_guard_counters, const std::function<bool(BlockId)>& on_node) {
    emit_structured_cfg_impl(ctx, shell, cfg, st, phi_var, on_return, reset_guard_counters, on_node);
}

} // namespace xlat::ir
