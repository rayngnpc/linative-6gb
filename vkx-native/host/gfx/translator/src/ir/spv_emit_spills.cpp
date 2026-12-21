// Spill planning, emitted-SPIR-V dominance verification (SpillRule), cross-block writer reuse hooks,
// and outlined-helper spill retry loop.
#include "spv_emit_internal.h"
#include "spv_opt_internal.h"
#include "spv_range.h"

#include <algorithm>

namespace xlat::ir {

thread_local SpillRule* t_spill = nullptr;

void plan_spills(SpvEmitCtx& ctx, SpillRule& rule) {
    const IrModule& ir = ctx.ir;
    const size_t ni = ir.insts.size();
    ctx.block_val.assign(ni, 0);
    ctx.spill_var.assign(ni, 0);
    ctx.block_val_gen.assign(ni, 0);
    rule.phi_var.assign(ni, 0);
    rule.defs.clear();
    rule.force.resize(ni, 0);

    // Dedicated Function variables per Phi allow post-emit pruned-SSA mem2reg in spv_gvn.cpp to promote every Phi
    // into an interference-free OpPhi without false cross-Phi edges from pooled slots.
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            const IrInst& pins = ir.insts[pid];
            if ((pins.flags & IF_Dead) || pins.ty == Ty::Void || pins.ty == Ty::Tuple)
                continue;
            rule.phi_var[pid] = ctx.add_func_var(ctx.spv_type_of(pid));
            if (rule.force[pid] || rule.all)
                ctx.spill_var[pid] = rule.phi_var[pid];
        }
    }
    if (!rule.all) {
        for (size_t id = 1; id < ni; id++) {
            const IrInst& ins = ir.insts[id];
            if (!rule.force[id] || ctx.spill_var[id] || (ins.flags & IF_Dead) || ins.ty == Ty::Void ||
                ins.ty == Ty::Tuple || is_hoisted_op(ins.op))
                continue;
            ctx.spill_var[id] = ctx.add_func_var(ctx.spv_type_of(ValueId(id)));
        }
        return;
    }

    // The last resort (before the rule): every value used outside its IrBlock.
    // Track conservative RPO live intervals [first_rpo, last_rpo] (extended over any backedges spanning the interval)
    // so non-overlapping spilled values of identical SPIR-V type reuse Function variable slots across disjoint
    // loops/regions instead of allocating one variable per spilled SSA value.
    const size_t nb_ir = ir.blocks.size();
    std::vector<uint32_t> rpo_pos(nb_ir, ~0u);
    for (size_t k = 0; k < ir.rpo.size(); k++)
        if (ir.rpo[k] < nb_ir)
            rpo_pos[ir.rpo[k]] = uint32_t(k);
    std::vector<std::pair<uint32_t, uint32_t>> back_spans;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead || rpo_pos[b] == ~0u)
            continue;
        for (BlockId s : B.succs) {
            if (s < nb_ir && !ir.blocks[s].dead && rpo_pos[s] != ~0u && rpo_pos[s] <= rpo_pos[b])
                back_spans.push_back({rpo_pos[s], rpo_pos[b]});
        }
    }

    std::vector<uint8_t> needs_spill(ni, 0);
    std::vector<uint32_t> live_lo(ni, ~0u), live_hi(ni, 0);
    auto note_blk = [&](ValueId v, BlockId blk) {
        if (!v || v >= ni || blk >= nb_ir || rpo_pos[blk] == ~0u)
            return;
        const uint32_t p = rpo_pos[blk];
        if (p < live_lo[v])
            live_lo[v] = p;
        if (p > live_hi[v])
            live_hi[v] = p;
    };
    auto mark_if_cross = [&](ValueId v, BlockId use_blk) {
        if (!v || v >= ni)
            return;
        const IrInst& def = ir.insts[v];
        if (is_hoisted_op(def.op))
            return;
        note_blk(v, def.block);
        note_blk(v, use_blk);
        if (def.block != use_blk)
            needs_spill[v] = 1;
    };

    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId pid : B.phis) {
            if (ir.insts[pid].flags & IF_Dead)
                continue;
            needs_spill[pid] = 1; // Every Phi gets a Function variable
            note_blk(pid, b);
            const auto& ex = ir.insts[pid].extra;
            for (size_t k = 0; k < ex.size(); k += 2)
                mark_if_cross(ex[k], ex[k + 1]); // Phi incoming copy runs at end of pred ex[k+1]
        }
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                mark_if_cross(ins.args[k], b);
            for (ValueId v : ins.extra)
                mark_if_cross(v, b);
        }
        if (B.term) {
            const IrInst& tm = ir.insts[B.term];
            for (int k = 0; k < 4; k++)
                mark_if_cross(tm.args[k], b);
            for (ValueId v : tm.extra)
                mark_if_cross(v, b);
        }
    }
    for (const ShellReturnState& sr : ir.shell_returns) {
        mark_if_cross(sr.exec, sr.block);
        mark_if_cross(sr.scc, sr.block);
        for (const auto& [r, v] : sr.regs)
            mark_if_cross(v, sr.block);
    }

    struct SpillCand {
        ValueId id;
        uint32_t sty;
        uint32_t lo;
        uint32_t hi;
    };
    std::vector<SpillCand> cands;
    for (size_t id = 1; id < ni; id++) {
        if (!(needs_spill[id] || rule.force[id]) || ctx.spill_var[id])
            continue;
        const IrInst& ins = ir.insts[id];
        if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Tuple)
            continue;
        if (!needs_spill[id] && is_hoisted_op(ins.op))
            continue;
        uint32_t lo = live_lo[id], hi = live_hi[id];
        if (lo == ~0u) {
            lo = 0;
            hi = uint32_t(ir.rpo.size());
        } else {
            // Extend interval over any loop backedge whose body overlaps [lo, hi].
            for (bool ch = true; ch;) {
                ch = false;
                for (const auto& [h, l] : back_spans) {
                    if (lo <= l && hi >= h) {
                        if (h < lo) {
                            lo = h;
                            ch = true;
                        }
                        if (l > hi) {
                            hi = l;
                            ch = true;
                        }
                    }
                }
            }
        }
        cands.push_back({ValueId(id), ctx.spv_type_of(ValueId(id)), lo, hi});
    }
    // Linear-scan interval coloring per SPIR-V type: reuse Function variable slots across strictly disjoint intervals.
    std::sort(cands.begin(), cands.end(), [](const SpillCand& a, const SpillCand& b) {
        if (a.sty != b.sty)
            return a.sty < b.sty;
        if (a.lo != b.lo)
            return a.lo < b.lo;
        return a.hi < b.hi;
    });
    struct SlotEnd {
        uint32_t var;
        uint32_t end_hi;
    };
    std::vector<SlotEnd> pool;
    uint32_t cur_sty = ~0u;
    for (const SpillCand& sc : cands) {
        if (sc.sty != cur_sty) {
            pool.clear();
            cur_sty = sc.sty;
        }
        uint32_t chosen = 0;
        for (SlotEnd& se : pool) {
            if (se.end_hi < sc.lo) {
                se.end_hi = sc.hi;
                chosen = se.var;
                break;
            }
        }
        if (!chosen) {
            chosen = ctx.add_func_var(sc.sty);
            pool.push_back({chosen, sc.hi});
        }
        ctx.spill_var[sc.id] = chosen;
    }
}

// The spill rule's check (SpillRule): the body's blocks from its words [begin, end), their dominators, and every ID
// operand use of a recorded definition. Exact SPIR-V result-ID definitions and ID-operand positions (via
// spv_opt::has_result_id / for_each_id_operand) prevent literal operands (such as ImageOperands NonPrivateTexel =
// 0x400) or aliased entry-block SSA IDs from causing false dominance failures; an OpPhi operand is checked in its
// parent block, and a use in an unreachable block counts as undominated.
void check_spills(const SpvEmitCtx& ctx, size_t begin, SpillRule& rule) {
    const spv::Module& m = ctx.m;
    const std::vector<uint32_t>& c = m.code;
    const uint32_t bound = m.bound;
    rule.bad.clear();
    rule.bad_keys.clear();
    if (rule.defs.empty())
        return;

    // Ids declared in the globals section (constants, variables, types): never a body definition.
    std::vector<uint8_t> global(bound, 0);
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc)
            break;
        const bool is_type = op >= 19 && op <= 39;
        if (wc > 1 && m.globals[i + 1] < bound)
            global[m.globals[i + 1]] = 1;
        if (!is_type && wc > 2 && m.globals[i + 2] < bound)
            global[m.globals[i + 2]] = 1;
        i += wc;
    }

    // Blocks and each body result ID's actual defining SPIR-V block.
    size_t nb = 0;
    std::vector<int32_t> blk_of(bound, -1);
    std::vector<int32_t> actual_def_blk(bound, -1);
    {
        int32_t cur = -1;
        for (size_t i = begin; i < c.size();) {
            const uint32_t wc = c[i] >> 16, op = c[i] & 0xffff;
            if (!wc)
                return;
            if (op == spv::OpLabel && wc > 1 && c[i + 1] < bound) {
                cur = int32_t(nb++);
                blk_of[c[i + 1]] = cur;
            } else if (cur >= 0 && spv_opt::has_result_id(uint16_t(op)) && wc >= 3 && c[i + 2] < bound) {
                actual_def_blk[c[i + 2]] = cur;
            }
            i += wc;
        }
    }
    if (!nb)
        return;

    // Each recorded id's actual defining block (skipping globals and function parameters, which dominate the body).
    std::vector<int32_t> def_blk(bound, -1);
    for (const SpillRule::Def& d : rule.defs) {
        if (d.spv >= bound || global[d.spv])
            continue;
        const int32_t b = actual_def_blk[d.spv];
        if (b >= 0)
            def_blk[d.spv] = b;
    }

    // Edges: each terminator's label operands (skipping OpBranchConditional weights and OpSwitch case literals).
    std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
    {
        int32_t cur = -1;
        auto add_edge = [&](uint32_t lbl) {
            if (lbl < bound && blk_of[lbl] >= 0) {
                succ[cur].push_back(uint32_t(blk_of[lbl]));
                pred[blk_of[lbl]].push_back(uint32_t(cur));
            }
        };
        for (size_t i = begin; i < c.size();) {
            const uint32_t wc = c[i] >> 16, op = c[i] & 0xffff;
            if (op == spv::OpLabel)
                cur = blk_of[c[i + 1]];
            else if (cur >= 0 && op == spv::OpBranch && wc >= 2)
                add_edge(c[i + 1]);
            else if (cur >= 0 && op == spv::OpBranchConditional && wc >= 4) {
                add_edge(c[i + 2]);
                add_edge(c[i + 3]);
            } else if (cur >= 0 && op == spv::OpSwitch && wc >= 3) {
                add_edge(c[i + 2]);
                for (size_t k = 4; k < wc; k += 2)
                    add_edge(c[i + k]);
            }
            i += wc;
        }
    }

    // Dominators (Cooper, Harvey and Kennedy) over the reverse postorder from the entry, then each block's interval
    // in the dominator tree: a dominates b when b's interval lies in a's.
    std::vector<int32_t> rpo_num(nb, -1);
    std::vector<uint32_t> order;
    {
        std::vector<uint8_t> seen(nb, 0);
        std::vector<std::pair<uint32_t, size_t>> st{{0u, 0}};
        seen[0] = 1;
        while (!st.empty()) {
            auto& [b, k] = st.back();
            if (k < succ[b].size()) {
                const uint32_t n = succ[b][k++];
                if (!seen[n]) {
                    seen[n] = 1;
                    st.push_back({n, 0});
                }
            } else {
                order.push_back(b);
                st.pop_back();
            }
        }
        std::reverse(order.begin(), order.end());
        for (size_t k = 0; k < order.size(); k++)
            rpo_num[order[k]] = int32_t(k);
    }
    std::vector<int32_t> idom(nb, -1);
    idom[0] = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = 1; k < order.size(); k++) {
            const uint32_t b = order[k];
            int32_t nd = -1;
            for (uint32_t p : pred[b]) {
                if (idom[p] < 0)
                    continue;
                if (nd < 0) {
                    nd = int32_t(p);
                    continue;
                }
                int32_t x = int32_t(p), y = nd;
                while (x != y) {
                    while (rpo_num[x] > rpo_num[y])
                        x = idom[x];
                    while (rpo_num[y] > rpo_num[x])
                        y = idom[y];
                }
                nd = x;
            }
            if (nd >= 0 && idom[b] != nd) {
                idom[b] = nd;
                changed = true;
            }
        }
    }
    std::vector<uint32_t> tin(nb, 0), tout(nb, 0);
    {
        std::vector<std::vector<uint32_t>> kids(nb);
        for (size_t k = 1; k < order.size(); k++)
            kids[idom[order[k]]].push_back(order[k]);
        uint32_t t = 0;
        std::vector<std::pair<uint32_t, size_t>> st{{0u, 0}};
        tin[0] = t++;
        while (!st.empty()) {
            auto& [b, k] = st.back();
            if (k < kids[b].size()) {
                const uint32_t n = kids[b][k++];
                tin[n] = t++;
                st.push_back({n, 0});
            } else {
                tout[b] = t++;
                st.pop_back();
            }
        }
    }
    auto dominates = [&](int32_t a, int32_t b) {
        if (a == b)
            return true;
        if (rpo_num[a] < 0 || rpo_num[b] < 0)
            return false;
        return tin[a] <= tin[b] && tout[b] <= tout[a];
    };

    // Uses.
    std::vector<uint8_t> bad_id(bound, 0);
    auto use = [&](uint32_t w, int32_t ub) {
        if (w < bound && def_blk[w] >= 0 && !dominates(def_blk[w], ub))
            bad_id[w] = 1;
    };
    int32_t cur = -1;
    for (size_t i = begin; i < c.size();) {
        const uint32_t wc = c[i] >> 16, op = c[i] & 0xffff;
        if (op == spv::OpLabel)
            cur = blk_of[c[i + 1]];
        else if (cur >= 0 && op == spv::OpPhi) {
            for (size_t k = 3; k + 1 < wc; k += 2) {
                const uint32_t parent = c[i + k + 1];
                use(c[i + k], parent < bound && blk_of[parent] >= 0 ? blk_of[parent] : cur);
            }
        } else if (cur >= 0) {
            spv_opt::for_each_id_operand(uint16_t(op), wc, [&](uint32_t k) { use(c[i + k], cur); });
        }
        i += wc;
    }
    std::vector<uint8_t> marked(ctx.ir.insts.size(), 0);
    for (const SpillRule::Def& d : rule.defs) {
        if (d.spv >= bound || !bad_id[d.spv])
            continue;
        if (d.key) {
            if (std::find(rule.bad_keys.begin(), rule.bad_keys.end(), d.key) == rule.bad_keys.end())
                rule.bad_keys.push_back(d.key);
        } else if (!marked[d.v]) {
            marked[d.v] = 1;
            rule.bad.push_back(d.v);
        }
    }
}

// spv_range.h: a writer's own value reused across blocks, under the spill rule's check.
bool cross_block_reuse_ok(SpvEmitCtx& ctx, uint64_t key) {
    (void)ctx;
    return t_spill && t_spill->allow_mem_reuse && !t_spill->helper_depth && !t_spill->no_reuse.count(key);
}

void track_cross_block(SpvEmitCtx& ctx, uint32_t spv_id, uint64_t key) {
    if (t_spill && t_spill->allow_mem_reuse && !t_spill->helper_depth)
        t_spill->defs.push_back({spv_id, uint32_t(ctx.m.code.size()), 0, key});
}

bool spv_outline_emit_with_spills(SpvEmitCtx& ctx,
                                  const std::function<void(const std::vector<uint8_t>& force, bool all)>& emit_body) {
    SpillRule fn_rule;
    fn_rule.allow_mem_reuse = false;
    fn_rule.force.assign(ctx.ir.insts.size(), 0);
    SpillRule* const outer = t_spill;
    t_spill = &fn_rule;
    bool ok = false;
    for (int round = 0;; round++) {
        fn_rule.defs.clear();
        fn_rule.bad.clear();
        fn_rule.bad_keys.clear();
        ctx.m.code.clear();
        ctx.func_var_decls.clear();
        const uint32_t round_bound = ctx.m.bound;
        const size_t saved_globals = ctx.m.globals.size();
        const size_t saved_helpers = ctx.helpers.size();
        const size_t saved_annots = ctx.m.annots.size();
        emit_body(fn_rule.force, fn_rule.all);
        if (ctx.failed) {
            ok = false;
            break;
        }
        check_spills(ctx, 0, fn_rule);
        if (fn_rule.bad.empty()) {
            ok = true;
            break;
        }
        // Strip OpDecorate entries added during this discarded round whose targets were defined inside the
        // discarded function body (e.g. NoContraction, NonUniform), while keeping decorations on any persisted
        // globals/types/helpers created during the round.
        if (ctx.m.annots.size() > saved_annots) {
            const uint32_t bound = ctx.m.bound;
            std::vector<uint8_t> kept_id(bound - round_bound, 0);
            auto mark_res = [&](uint32_t id) {
                if (id >= round_bound && id < bound)
                    kept_id[id - round_bound] = 1;
            };
            for (size_t i = saved_globals; i < ctx.m.globals.size();) {
                const uint32_t wc = ctx.m.globals[i] >> 16, op = ctx.m.globals[i] & 0xffff;
                if (!wc)
                    break;
                const bool is_type = op >= 19 && op <= 39;
                if (is_type && wc > 1)
                    mark_res(ctx.m.globals[i + 1]);
                else if (!is_type && wc > 2)
                    mark_res(ctx.m.globals[i + 2]);
                i += wc;
            }
            for (size_t i = saved_helpers; i < ctx.helpers.size();) {
                const uint32_t wc = ctx.helpers[i] >> 16, op = ctx.helpers[i] & 0xffff;
                if (!wc)
                    break;
                if (spv_opt::has_result_id(uint16_t(op)) && wc >= 3)
                    mark_res(ctx.helpers[i + 2]);
                i += wc;
            }
            std::vector<uint32_t> kept;
            kept.reserve(ctx.m.annots.size() - saved_annots);
            for (size_t i = saved_annots; i < ctx.m.annots.size();) {
                const uint32_t wc = ctx.m.annots[i] >> 16, op = ctx.m.annots[i] & 0xffff;
                if (!wc)
                    break;
                const uint32_t tgt = (op == spv::OpDecorate && wc >= 3) ? ctx.m.annots[i + 1] : 0;
                const bool drop = tgt >= round_bound && tgt < bound && !kept_id[tgt - round_bound];
                if (!drop)
                    kept.insert(kept.end(), ctx.m.annots.begin() + ptrdiff_t(i),
                                ctx.m.annots.begin() + ptrdiff_t(i + wc));
                i += wc;
            }
            ctx.m.annots.resize(saved_annots);
            ctx.m.annots.insert(ctx.m.annots.end(), kept.begin(), kept.end());
        }
        if (round == 3)
            fn_rule.all = true;
        for (ValueId v : fn_rule.bad)
            fn_rule.force[v] = 1;
        if (round == 4) {
            ok = false;
            break;
        }
    }
    t_spill = outer;
    return ok;
}

} // namespace xlat::ir
