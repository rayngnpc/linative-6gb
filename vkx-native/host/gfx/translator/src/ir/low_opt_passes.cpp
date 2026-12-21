// Step 3 Low-IR region passes split from low_opt.cpp:
// LICM, backward DCE, structured control-flow simplification, load coalescing, and LowBufAddr output trimming.
#include "low_opt_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::low_opt_detail {

void run_low_licm_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main, LowOptStats& st) {
    if (g.back.empty())
        return;
    const size_t nb = m.blocks.size();
    std::vector<uint8_t> in_order(nb, 0);
    for (BlockId b : order)
        if (b < nb && (!is_main || !m.blocks[b].dead))
            in_order[b] = 1;

    const std::vector<uint32_t> depth = g.loop_depths(nb);

    // Group back edges by loop header.
    std::unordered_map<BlockId, std::vector<BlockId>> latches_by_hdr;
    for (uint64_t e : g.back) {
        const BlockId from = BlockId(e >> 32), to = BlockId(e & 0xffffffffu);
        if (from < nb && to < nb && in_order[from] && in_order[to])
            latches_by_hdr[to].push_back(from);
    }
    if (latches_by_hdr.empty())
        return;

    // Sort loops from innermost to outermost so invariant ops can hoist across nested loops.
    std::vector<BlockId> headers;
    headers.reserve(latches_by_hdr.size());
    for (const auto& [h, _] : latches_by_hdr)
        headers.push_back(h);
    std::sort(headers.begin(), headers.end(), [&](BlockId a, BlockId b) {
        if (depth[a] != depth[b])
            return depth[a] > depth[b];
        return a < b;
    });

    const size_t ni = m.insts.size();
    std::vector<uint8_t> is_entry_val(ni, 0);
    for (ValueId ev : m.entry_values)
        if (ev && ev < ni)
            is_entry_val[ev] = 1;
    for (size_t i = 1; i < ni; i++)
        if (is_hoisted_or_param_op(m.insts[i].op))
            is_entry_val[i] = 1;

    for (BlockId hdr : headers) {
        // Collect all blocks in natural loop `hdr`.
        std::vector<uint8_t> in_loop(nb, 0);
        in_loop[hdr] = 1;
        std::vector<BlockId> wl;
        for (BlockId latch : latches_by_hdr[hdr]) {
            if (!in_loop[latch]) {
                in_loop[latch] = 1;
                wl.push_back(latch);
            }
        }
        while (!wl.empty()) {
            const BlockId x = wl.back();
            wl.pop_back();
            for (BlockId p : m.blocks[x].preds) {
                if (p < nb && in_order[p] && !in_loop[p]) {
                    in_loop[p] = 1;
                    wl.push_back(p);
                }
            }
        }

        // Require a unique dedicated preheader (`pre` dominates `hdr` and has `hdr` as its sole live successor).
        BlockId pre = ~0u;
        uint32_t fwd_preds = 0;
        for (BlockId p : m.blocks[hdr].preds) {
            if (p < nb && in_order[p] && !in_loop[p]) {
                pre = p;
                fwd_preds++;
            }
        }
        if (fwd_preds != 1 || pre >= nb || pre == hdr)
            continue;
        if (m.blocks[pre].succs.size() != 1 || m.blocks[pre].succs[0] != hdr)
            continue;
        if (!cfg_dominates_checked(g, pre, hdr))
            continue;

        // Only hoist from `hdr` (which unconditionally executes on every loop entry at arm 0) to guarantee zero
        // speculation. Check direct tuple uses so hoisted Tuples only have arm-0 Extract users in `hdr`.
        std::vector<uint8_t> bad_tuple(ni, 0);
        for (BlockId b : order) {
            if (b >= nb || !in_order[b])
                continue;
            const IrBlock& B = m.blocks[b];
            int scan_arm = 0;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::LowIf) {
                    scan_arm++;
                    continue;
                }
                if (ins.op == Op::LowEndIf) {
                    if (scan_arm > 0)
                        scan_arm--;
                    continue;
                }
                for (int k = 0; k < 4; k++) {
                    const ValueId a = ins.args[k];
                    if (a && a < ni && m.insts[a].ty == Ty::Tuple &&
                        !(ins.op == Op::Extract && k == 0 && b == hdr && scan_arm == 0))
                        bad_tuple[a] = 1;
                }
                for (ValueId a : ins.extra)
                    if (a && a < ni && m.insts[a].ty == Ty::Tuple)
                        bad_tuple[a] = 1;
            }
        }

        auto op_invariant = [&](ValueId a) -> bool {
            if (!a)
                return true;
            if (a < is_entry_val.size() && is_entry_val[a])
                return true;
            const BlockId ab = m.insts[a].block;
            if (ab >= nb || in_loop[ab])
                return false;
            return cfg_dominates_checked(g, ab, pre);
        };

        auto& hbody = m.blocks[hdr].body;
        auto& pbody = m.blocks[pre].body;
        std::vector<uint8_t> hoisted_here(ni, 0);
        std::vector<ValueId> kept;
        kept.reserve(hbody.size());
        int arm_depth = 0;

        for (ValueId id : hbody) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::LowIf) {
                arm_depth++;
                kept.push_back(id);
                continue;
            }
            if (ins.op == Op::LowElse) {
                kept.push_back(id);
                continue;
            }
            if (ins.op == Op::LowEndIf) {
                if (arm_depth > 0)
                    arm_depth--;
                kept.push_back(id);
                continue;
            }
            if (arm_depth != 0) {
                kept.push_back(id);
                continue;
            }

            const bool is_hoisted_ext =
                ins.op == Op::Extract && ins.args[0] && ins.args[0] < ni && hoisted_here[ins.args[0]];
            bool want = is_hoisted_ext || is_licm_op(ins);
            if (want && ins.ty == Ty::Tuple && bad_tuple[id])
                want = false;
            if (want && !is_hoisted_ext) {
                for (ValueId a : ins.args)
                    if (!op_invariant(a))
                        want = false;
                for (ValueId a : ins.extra)
                    if (!op_invariant(a))
                        want = false;
            }
            if (want) {
                ins.block = pre;
                pbody.push_back(id);
                if (id < hoisted_here.size())
                    hoisted_here[id] = 1;
                if (!is_hoisted_ext)
                    st.licm_hoisted++;
            } else {
                kept.push_back(id);
            }
        }
        hbody = std::move(kept);
    }
}

void run_low_dce_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, const OutlinedFn* outlined_fn,
                        const std::vector<uint8_t>& cse_load_src, LowOptStats& st) {
    const size_t nb = m.blocks.size();
    const size_t ni = m.insts.size();
    std::vector<uint32_t> use_cnt(ni, 0);
    std::vector<uint8_t> in_body(ni, 0);

    auto add_use = [&](ValueId v) {
        if (v && v < ni)
            use_cnt[v]++;
    };

    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& ins = m.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                add_use(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            in_body[id] = 1;
            for (ValueId a : ins.args)
                add_use(a);
            for (ValueId a : ins.extra)
                add_use(a);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                add_use(a);
            for (ValueId a : tm.extra)
                add_use(a);
        }
    }
    if (is_main) {
        for (const ShellReturnState& sr : m.shell_returns) {
            add_use(sr.exec);
            add_use(sr.scc);
            for (const auto& [r, v] : sr.regs)
                add_use(v);
        }
        for (const LockstepRegion& r : m.regions)
            add_use(r.live_var);
        for (ValueId v : m.sw_tlas_header_loads)
            add_use(v);
    } else if (outlined_fn) {
        for (ValueId rv : outlined_fn->ret_vals)
            add_use(rv);
    }

    std::vector<ValueId> wl;
    for (size_t id = 1; id < ni; id++) {
        if (in_body[id] && use_cnt[id] == 0 && is_dce_removable(m, ValueId(id), m.insts[id], cse_load_src))
            wl.push_back(ValueId(id));
    }

    bool changed = false;
    while (!wl.empty()) {
        const ValueId id = wl.back();
        wl.pop_back();
        IrInst& ins = m.insts[id];
        if (ins.flags & IF_Dead)
            continue;
        ins.flags |= IF_Dead;
        st.dce_removed++;
        changed = true;
        auto drop = [&](ValueId a) {
            if (a && a < ni && use_cnt[a] > 0) {
                if (--use_cnt[a] == 0 && in_body[a] && is_dce_removable(m, a, m.insts[a], cse_load_src))
                    wl.push_back(a);
            }
        };
        for (ValueId a : ins.args)
            drop(a);
        for (ValueId a : ins.extra)
            drop(a);
    }
    if (changed)
        compact_block_bodies(m, order, is_main);
}

// Simplifies structured `LowIf` / `LowElse` / `LowEndIf` / `LowMerge` selections inside each block:
//  - Constant-condition non-exec `LowIf(true/false)` -> inline taken arm, kill dead arm + markers, replace LowMerge.
//  - Constant-false `LowIf(kLowIfExec, false)` -> kill entire guarded region.
//  - Identical-value `LowMerge(a, b)` where both arms produce the same outer value/constant -> replace with outer val.
//  - Side-effect-free `LowIf..LowEndIf` whose LowMerges are all dead/absent -> kill entire selection.
bool run_low_cf_simplify_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, OutlinedFn* outlined_fn,
                                LowOptStats& st) {
    const size_t nb = m.blocks.size();
    const size_t ni = m.insts.size();
    std::vector<ValueId> rep(ni, 0);
    auto resolve = [&](ValueId v) -> ValueId {
        while (v && v < rep.size() && rep[v])
            v = rep[v];
        return v;
    };

    auto has_side_effect = [&](const IrInst& ins) -> bool {
        if (ins.flags & IF_Dead)
            return false;
        if (is_pure_low_op(ins.op) || ins.op == Op::LowBlockLoad || ins.op == Op::Addr48SignExt ||
            is_immutable_ro_native_load(ins) || is_pure_scalar_op(ins))
            return false;
        return true;
    };

    // Precompute use counts for dead-selection detection.
    std::vector<uint32_t> use_cnt(ni, 0);
    auto add_u = [&](ValueId v) {
        if (v && v < ni)
            use_cnt[v]++;
    };
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead))
                for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                    add_u(m.insts[pid].extra[k]);
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                add_u(a);
            for (ValueId a : ins.extra)
                add_u(a);
        }
        if (B.term) {
            for (ValueId a : m.insts[B.term].args)
                add_u(a);
            for (ValueId a : m.insts[B.term].extra)
                add_u(a);
        }
    }
    if (is_main) {
        for (const ShellReturnState& sr : m.shell_returns) {
            add_u(sr.exec);
            add_u(sr.scc);
            for (const auto& [r, v] : sr.regs)
                add_u(v);
        }
        for (const LockstepRegion& r : m.regions)
            add_u(r.live_var);
        for (ValueId v : m.sw_tlas_header_loads)
            add_u(v);
    } else if (outlined_fn) {
        for (ValueId rv : outlined_fn->ret_vals)
            add_u(rv);
    }

    bool any_changed = false;
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const auto& body = m.blocks[b].body;
        // Match innermost-first or linear scan of top-level / nested LowIf spans by stack.
        struct IfSpan {
            size_t if_idx = 0;
            size_t else_idx = std::string::npos;
            size_t endif_idx = std::string::npos;
            size_t merge_end = 0; // exclusive index of trailing LowMerges
            bool exec = false;
            bool has_effect = false;
        };
        std::vector<IfSpan> stack;
        std::vector<IfSpan> spans;
        for (size_t i = 0; i < body.size(); i++) {
            const IrInst& ins = m.insts[body[i]];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::LowIf) {
                stack.push_back({i, std::string::npos, std::string::npos, 0, (ins.imm & kLowIfExec) != 0, false});
            } else if (ins.op == Op::LowElse) {
                if (!stack.empty())
                    stack.back().else_idx = i;
            } else if (ins.op == Op::LowEndIf) {
                if (!stack.empty()) {
                    IfSpan sp = stack.back();
                    stack.pop_back();
                    sp.endif_idx = i;
                    size_t me = i + 1;
                    while (me < body.size() &&
                           ((m.insts[body[me]].flags & IF_Dead) || m.insts[body[me]].op == Op::LowMerge))
                        me++;
                    sp.merge_end = me;
                    if (!stack.empty() && sp.has_effect)
                        stack.back().has_effect = true;
                    spans.push_back(sp);
                }
            } else if (ins.op != Op::LowMerge) {
                if (!stack.empty() && has_side_effect(ins))
                    stack.back().has_effect = true;
            }
        }
        // `spans` is in post-order (innermost LowIfs first).
        for (const IfSpan& sp : spans) {
            const ValueId if_id = body[sp.if_idx];
            if (m.insts[if_id].flags & IF_Dead)
                continue;
            const IrInst& if_ins = m.insts[if_id];
            // Case 1: Constant-condition LowIf folding.
            bool cond_c = false;
            if (if_ins.args[0] && m.is_const_bool(resolve(if_ins.args[0]), cond_c)) {
                if (sp.exec) {
                    if (!cond_c) {
                        for (size_t k = sp.if_idx; k <= sp.endif_idx; k++)
                            m.insts[body[k]].flags |= IF_Dead;
                        st.cf_simplified++;
                        any_changed = true;
                    }
                    continue;
                }
                if (sp.else_idx != std::string::npos) {
                    // Kill LowIf, LowElse, LowEndIf, and the untaken arm; rewrite trailing LowMerges to taken arm.
                    m.insts[body[sp.if_idx]].flags |= IF_Dead;
                    m.insts[body[sp.else_idx]].flags |= IF_Dead;
                    m.insts[body[sp.endif_idx]].flags |= IF_Dead;
                    const size_t dead_lo = cond_c ? (sp.else_idx + 1) : (sp.if_idx + 1);
                    const size_t dead_hi = cond_c ? sp.endif_idx : sp.else_idx;
                    for (size_t k = dead_lo; k < dead_hi; k++)
                        m.insts[body[k]].flags |= IF_Dead;
                    for (size_t k = sp.endif_idx + 1; k < sp.merge_end; k++) {
                        const ValueId mid = body[k];
                        IrInst& mins = m.insts[mid];
                        if ((mins.flags & IF_Dead) || mins.op != Op::LowMerge)
                            continue;
                        rep[mid] = resolve(cond_c ? mins.args[0] : mins.args[1]);
                        mins.flags |= IF_Dead;
                    }
                    st.cf_simplified++;
                    any_changed = true;
                    continue;
                }
            }
            // Case 2: Identical-arm LowMerge(Copy(x), Copy(x)) or Const(k)/Const(k) -> x, where x is outside LowIf.
            if (!sp.exec && sp.else_idx != std::string::npos) {
                auto outer_equiv = [&](ValueId v) -> ValueId {
                    v = resolve(v);
                    if (!v || v >= ni)
                        return 0;
                    const IrInst& vi = m.insts[v];
                    if (vi.op == Op::Copy && vi.args[0]) {
                        const ValueId src = resolve(vi.args[0]);
                        // Check `src` is not defined inside `[sp.if_idx, sp.endif_idx]`.
                        bool inside_if = false;
                        for (size_t k = sp.if_idx; k <= sp.endif_idx; k++)
                            if (body[k] == src) {
                                inside_if = true;
                                break;
                            }
                        if (!inside_if)
                            return src;
                    }
                    return 0;
                };
                uint32_t live_merges = 0;
                for (size_t k = sp.endif_idx + 1; k < sp.merge_end; k++) {
                    const ValueId mid = body[k];
                    IrInst& mins = m.insts[mid];
                    if ((mins.flags & IF_Dead) || mins.op != Op::LowMerge)
                        continue;
                    const ValueId oa = outer_equiv(mins.args[0]);
                    const ValueId ob = outer_equiv(mins.args[1]);
                    if (oa && oa == ob && m.insts[oa].ty == mins.ty) {
                        rep[mid] = oa;
                        mins.flags |= IF_Dead;
                        st.cf_simplified++;
                        any_changed = true;
                    } else if (use_cnt[mid] > 0) {
                        live_merges++;
                    }
                }
                // Case 3: Side-effect-free selection with zero live LowMerges -> remove whole LowIf..LowEndIf!
                if (!sp.has_effect && live_merges == 0) {
                    for (size_t k = sp.if_idx; k < sp.merge_end; k++)
                        m.insts[body[k]].flags |= IF_Dead;
                    st.cf_simplified++;
                    any_changed = true;
                }
            } else if (sp.exec && !sp.has_effect) {
                // Side-effect-free LowIf(kLowIfExec) -> remove whole LowIf..LowEndIf!
                for (size_t k = sp.if_idx; k <= sp.endif_idx; k++)
                    m.insts[body[k]].flags |= IF_Dead;
                st.cf_simplified++;
                any_changed = true;
            }
        }
    }

    if (!any_changed)
        return false;

    auto rewrite_val = [&](ValueId& v) {
        if (v)
            v = resolve(v);
    };
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead))
                for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                    rewrite_val(m.insts[pid].extra[k]);
        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                rewrite_val(ins.args[k]);
            for (ValueId& v : ins.extra)
                rewrite_val(v);
        }
        if (B.term) {
            for (int k = 0; k < 4; k++)
                rewrite_val(m.insts[B.term].args[k]);
            for (ValueId& v : m.insts[B.term].extra)
                rewrite_val(v);
        }
    }
    if (is_main) {
        for (ShellReturnState& sr : m.shell_returns) {
            rewrite_val(sr.exec);
            rewrite_val(sr.scc);
            for (auto& [r, v] : sr.regs)
                rewrite_val(v);
        }
        for (LockstepRegion& r : m.regions)
            rewrite_val(r.live_var);
        for (ValueId& v : m.sw_tlas_header_loads)
            rewrite_val(v);
    } else if (outlined_fn) {
        for (ValueId& rv : outlined_fn->ret_vals)
            rewrite_val(rv);
    }
    compact_block_bodies(m, order, is_main);
    return true;
}

// Same-block, same-arm, clobber-free `LowBufLoad` (+ `LowBufAddr`) coalescing & widening:
// widens contiguous 4x1->4 scalar runs and branchless direct aligned runs (const `voff`, no 32-bit wrap),
// eliminating redundant `LowBufAddr` ops, unaligned slow-path branches, and scalar `LDG.E` loads without hoisting
// across intervening unrelated branching loads.
bool run_low_coalesce_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, const LowOptOptions& opts,
                             LowOptStats& st) {
    if (!opts.coalesce_buf_loads)
        return false;

    const size_t nb = m.blocks.size();
    const size_t orig_ni = m.insts.size();

    // Collect all direct (non-Extract) uses of tuples and map each tuple -> all live Extract ValueIds.
    std::vector<uint8_t> direct_tuple_use(orig_ni, 0);
    std::unordered_map<ValueId, std::vector<ValueId>> extracts_of;
    auto note_direct = [&](ValueId v) {
        if (v && v < orig_ni && m.insts[v].ty == Ty::Tuple)
            direct_tuple_use[v] = 1;
    };
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis)
            if (!(m.insts[pid].flags & IF_Dead))
                for (size_t k = 0; k < m.insts[pid].extra.size(); k += 2)
                    note_direct(m.insts[pid].extra[k]);
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Extract && ins.args[0]) {
                extracts_of[ins.args[0]].push_back(id);
                continue;
            }
            for (int k = 0; k < 4; k++)
                note_direct(ins.args[k]);
            for (ValueId v : ins.extra)
                note_direct(v);
        }
        if (B.term) {
            for (int k = 0; k < 4; k++)
                note_direct(m.insts[B.term].args[k]);
            for (ValueId v : m.insts[B.term].extra)
                note_direct(v);
        }
    }

    auto rewrite_extracts = [&](ValueId old_ld, ValueId new_ld, uint8_t word_delta) {
        if (auto it = extracts_of.find(old_ld); it != extracts_of.end()) {
            for (ValueId eid : it->second) {
                IrInst& ext = m.insts[eid];
                if (ext.flags & IF_Dead)
                    continue;
                ext.args[0] = new_ld;
                ext.sub = uint8_t(ext.sub + word_delta);
            }
        }
    };

    struct BufKey {
        ValueId w[4] = {};
        ValueId bidx = 0, voff = 0, so = 0, exec = 0, base = 0, counted = 0, ld_exec = 0, ld_w0 = 0;
        uint64_t ba_hi = 0;
        bool operator==(const BufKey&) const = default;
    };
    struct BufKeyHash {
        size_t operator()(const BufKey& k) const noexcept {
            auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
                return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
            };
            uint64_t h = k.ba_hi;
            for (ValueId v : k.w)
                h = mix(h, v);
            for (ValueId v : {k.bidx, k.voff, k.so, k.exec, k.base, k.counted, k.ld_exec, k.ld_w0})
                h = mix(h, v);
            return size_t(h);
        }
    };
    struct BufItem {
        size_t pos = 0;
        ValueId ld_id = 0;
        ValueId ba_id = 0;
        uint32_t off = 0;
        uint32_t voff_c = 0;
        uint8_t n = 0;
        uint8_t ok_first = 3;
        uint8_t ok_all = 3;
        uint8_t align_log2 = 0;
        bool off_aligned = false;
    };

    bool any_changed = false;

    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const auto& body = m.blocks[b].body;
        if (body.size() < 2)
            continue;

        // Pending insertions placed right BEFORE a given instruction id in `body`.
        std::unordered_map<ValueId, std::vector<ValueId>> insert_before;

        // Partition `body` into clobber-free, single-arm segments.
        std::unordered_map<BufKey, std::vector<BufItem>, BufKeyHash> buf_groups;

        auto flush_segment = [&]() {
            // 1. Coalesce LowBufLoad (+ LowBufAddr) runs (n <= 4).
            for (auto& [key, items] : buf_groups) {
                if (items.size() < 2)
                    continue;
                std::sort(items.begin(), items.end(), [](const BufItem& a, const BufItem& b) {
                    if (a.off != b.off)
                        return a.off < b.off;
                    return a.pos < b.pos;
                });
                size_t i = 0;
                while (i < items.size()) {
                    const uint32_t off_start = items[i].off;
                    const uint32_t voff_c = items[i].voff_c;
                    uint64_t cur_end = uint64_t(off_start) + 4ull * items[i].n;
                    size_t min_pos = items[i].pos, max_pos = items[i].pos;
                    size_t j = i + 1;
                    while (j < items.size()) {
                        const BufItem& cand = items[j];
                        if (((cand.off - off_start) & 3u) != 0 || uint64_t(cand.off) > cur_end)
                            break;
                        const uint64_t new_end = std::max<uint64_t>(cur_end, uint64_t(cand.off) + 4ull * cand.n);
                        if (new_end - off_start > 16ull || uint64_t(voff_c) + new_end > 0xffffffffull)
                            break;
                        const size_t nmin = std::min(min_pos, cand.pos), nmax = std::max(max_pos, cand.pos);
                        if (opts.coalesce_max_dist && (nmax - nmin) > opts.coalesce_max_dist)
                            break;
                        cur_end = new_end;
                        min_pos = nmin;
                        max_pos = nmax;
                        j++;
                    }
                    if (j - i >= 2) {
                        const uint8_t merged_n = uint8_t((cur_end - off_start) / 4ull);
                        // Find earliest instruction position in the run as the anchor.
                        size_t anchor_idx = i;
                        bool all_ok = true;
                        for (size_t k = i; k < j; k++) {
                            if (items[k].pos < items[anchor_idx].pos)
                                anchor_idx = k;
                            if (items[k].ok_all != 1)
                                all_ok = false;
                        }
                        const BufItem& anchor = items[anchor_idx];
                        const BufItem& first = items[i];
                        const uint8_t merged_ok_all = all_ok ? 1u : 3u;
                        const bool need_rem = merged_n >= 2 && merged_ok_all != 1u;
                        // Upgrading narrow unaligned/bounded loads into a fast/slow `vec4` Phi region adds a 4-register
                        // aligned quad + `buf_load_slow_4` call across the merge; only widen bounded/unaligned runs
                        // when collapsing 4 scalar 1-dword loads into one 4-dword load (`j - i == 4 && merged_n == 4`),
                        // or for branchless direct aligned loads.
                        const bool direct_aligned = !need_rem && first.align_log2 >= 2;
                        if (!direct_aligned && !(merged_n == 4 && (j - i) >= 4)) {
                            i = j;
                            continue;
                        }
                        // Never hoist a coalesced LowBufLoad across an intervening unrelated branching/call-emitting
                        // memory load (which would force live VGPRs across its internal fast/slow selection & helper
                        // call).
                        bool has_intervening_load = false;
                        for (size_t p = min_pos + 1; p < max_pos; p++) {
                            const ValueId pid = body[p];
                            const IrInst& pins = m.insts[pid];
                            if (pins.flags & IF_Dead)
                                continue;
                            const bool is_branching_load = pins.op == Op::LowBufLoad || pins.op == Op::LowBufLoadFmt ||
                                                           pins.op == Op::LowFmtLoadConst ||
                                                           pins.op == Op::LowFmtLoadFn || pins.op == Op::LowLimitLoad ||
                                                           pins.op == Op::LowGuardedLoad || pins.op == Op::LowMemLoad ||
                                                           pins.op == Op::LowSlotLoad || pins.op == Op::LowTexelLoad;
                            if (!is_branching_load)
                                continue;
                            bool in_run = false;
                            for (size_t k = i; k < j; k++)
                                if (items[k].ld_id == pid) {
                                    in_run = true;
                                    break;
                                }
                            if (!in_run) {
                                has_intervening_load = true;
                                break;
                            }
                        }
                        if (has_intervening_load) {
                            i = j;
                            continue;
                        }

                        // Emit a fresh LowBufAddr at `off_start` right before `anchor.ld_id`.
                        IrInst ba_new = m.insts[anchor.ba_id];
                        ba_new.flags &= ~IF_Dead;
                        ba_new.block = b;
                        ba_new.imm = (ba_new.imm & ~0xffffffffull) | uint64_t(off_start);
                        ba_new.sub = need_rem ? kLowBufRem : (merged_n == 1 ? first.n : 0u);
                        if (merged_n == 1)
                            ba_new.sub = m.insts[first.ba_id].sub;
                        const ValueId ba_new_id = ValueId(m.insts.size());
                        m.insts.push_back(ba_new);

                        IrInst ext_addr;
                        ext_addr.op = Op::Extract;
                        ext_addr.ty = Ty::U64;
                        ext_addr.sub = 0;
                        ext_addr.block = b;
                        ext_addr.orig_pc = ba_new.orig_pc;
                        ext_addr.fp_mode = ba_new.fp_mode;
                        ext_addr.scope = ba_new.scope;
                        ext_addr.args[0] = ba_new_id;
                        const ValueId ext_addr_id = ValueId(m.insts.size());
                        m.insts.push_back(ext_addr);

                        ValueId ext_rem_id = 0;
                        if (need_rem) {
                            IrInst ext_rem = ext_addr;
                            ext_rem.ty = Ty::U32;
                            ext_rem.sub = 1;
                            ext_rem_id = ValueId(m.insts.size());
                            m.insts.push_back(ext_rem);
                        }
                        ValueId ext_ok_id = 0;
                        if (merged_n == 1 && first.ok_first != 1) {
                            IrInst ext_ok = ext_addr;
                            ext_ok.ty = Ty::B1;
                            ext_ok.sub = 2;
                            ext_ok_id = ValueId(m.insts.size());
                            m.insts.push_back(ext_ok);
                        }

                        auto& ins_list = insert_before[anchor.ld_id];
                        ins_list.push_back(ba_new_id);
                        ins_list.push_back(ext_addr_id);
                        if (ext_rem_id)
                            ins_list.push_back(ext_rem_id);
                        if (ext_ok_id)
                            ins_list.push_back(ext_ok_id);

                        // Mutate `anchor.ld_id` in place into the widened LowBufLoad.
                        IrInst& ld = m.insts[anchor.ld_id];
                        ld.sub = merged_n;
                        ld.nresults = merged_n;
                        ld.args[0] = ext_addr_id;
                        ld.args[1] = ext_rem_id;
                        ld.args[2] = ext_ok_id;
                        uint64_t new_imm = ld.imm;
                        new_imm &= ~(3ull << kLowBufAccFirstShift);
                        new_imm &= ~(3ull << kLowBufAccAllShift);
                        new_imm &= ~kLowBufAccOffAligned;
                        new_imm &= ~(0x3full << kLowBufAccAlignShift);
                        new_imm |= (uint64_t(first.ok_first) << kLowBufAccFirstShift);
                        new_imm |= (uint64_t(merged_ok_all) << kLowBufAccAllShift);
                        if (first.off_aligned)
                            new_imm |= kLowBufAccOffAligned;
                        new_imm |= (uint64_t(first.align_log2) << kLowBufAccAlignShift);
                        ld.imm = new_imm;

                        // Rewrite all Extracts across the run and kill merged sibling loads.
                        for (size_t k = i; k < j; k++) {
                            const uint8_t wdelta = uint8_t((items[k].off - off_start) / 4u);
                            rewrite_extracts(items[k].ld_id, anchor.ld_id, wdelta);
                            if (items[k].ld_id != anchor.ld_id) {
                                m.insts[items[k].ld_id].flags |= IF_Dead;
                                st.buf_loads_coalesced++;
                            }
                        }
                        any_changed = true;
                    }
                    i = j;
                }
            }
            buf_groups.clear();
        };

        for (size_t pos = 0; pos < body.size(); pos++) {
            const ValueId id = body[pos];
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::LowIf || ins.op == Op::LowElse || ins.op == Op::LowEndIf || ins.op == Op::LowMerge ||
                is_buf_mem_clobber(ins.op)) {
                flush_segment();
                continue;
            }
            if (id < orig_ni && direct_tuple_use[id])
                continue;

            // LowBufLoad (+ LowBufAddr) candidate.
            if (ins.op == Op::LowBufLoad && ins.sub >= 1 && ins.sub <= 4 && ins.nresults == ins.sub &&
                !(ins.imm & (kLowBufAccShort | kLowBufAccCoherent)) && ins.extra.size() == 1 && ins.args[0]) {
                const uint8_t ok_first = uint8_t((ins.imm >> kLowBufAccFirstShift) & 3u);
                if (ok_first != 0) {
                    const IrInst& aext = m.insts[ins.args[0]];
                    if (aext.op == Op::Extract && aext.sub == 0 && aext.args[0] &&
                        m.insts[aext.args[0]].op == Op::LowBufAddr) {
                        const ValueId ba_id = aext.args[0];
                        const IrInst& ba = m.insts[ba_id];
                        const bool ok_args =
                            (!ins.args[1] || (m.insts[ins.args[1]].op == Op::Extract && m.insts[ins.args[1]].sub == 1 &&
                                              m.insts[ins.args[1]].args[0] == ba_id)) &&
                            (!ins.args[2] || (m.insts[ins.args[2]].op == Op::Extract && m.insts[ins.args[2]].sub == 2 &&
                                              m.insts[ins.args[2]].args[0] == ba_id));
                        const size_t counted = (ba.imm & kLowBufAddrCounted) ? 1u : 0u;
                        uint32_t voff_c = 0;
                        if (ok_args && !(ba.sub & kLowBufOkDyn) && !(ba.imm & kLowBufAddrOwnFmt) &&
                            ba.extra.size() == 5u + counted && m.is_const32(ba.extra[1], voff_c)) {
                            BufKey bk;
                            for (int k = 0; k < 4; k++)
                                bk.w[k] = ba.args[k];
                            bk.bidx = ba.extra[0];
                            bk.voff = ba.extra[1];
                            bk.so = ba.extra[2];
                            bk.exec = ba.extra[3];
                            bk.base = ba.extra[4];
                            bk.counted = counted ? ba.extra[5] : 0;
                            bk.ld_exec = ins.args[3];
                            bk.ld_w0 = ins.extra[0];
                            bk.ba_hi = ba.imm & ~0xffffffffull;
                            buf_groups[bk].push_back({pos, id, ba_id, uint32_t(ba.imm), voff_c, ins.sub, ok_first,
                                                      uint8_t((ins.imm >> kLowBufAccAllShift) & 3u),
                                                      uint8_t((ins.imm >> kLowBufAccAlignShift) & 0x3fu),
                                                      (ins.imm & kLowBufAccOffAligned) != 0});
                        }
                    }
                }
            }
        }
        flush_segment();

        if (!insert_before.empty()) {
            auto& bbody = m.blocks[b].body;
            std::vector<ValueId> rebuilt;
            rebuilt.reserve(bbody.size() + insert_before.size() * 3);
            for (ValueId id : bbody) {
                if (auto it = insert_before.find(id); it != insert_before.end())
                    rebuilt.insert(rebuilt.end(), it->second.begin(), it->second.end());
                rebuilt.push_back(id);
            }
            bbody = std::move(rebuilt);
        }
    }

    if (any_changed)
        compact_block_bodies(m, order, is_main);
    return any_changed;
}

// Clear unused `kLowBufRem` (element 1) and static `kLowBufOkShift` (element 2) flags on live `LowBufAddr` ops so
// spv_serialize does not emit dead `rem_bytes()` / `ok()` bounds arithmetic.
void run_trim_buf_addr_outputs(IrModule& m, const std::vector<BlockId>& order, bool is_main, LowOptStats& st) {
    const size_t nb = m.blocks.size();
    const size_t ni = m.insts.size();
    std::vector<uint8_t> elem_mask(ni, 0);
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Extract && ins.args[0] && ins.args[0] < ni && ins.sub < 3)
                elem_mask[ins.args[0]] |= uint8_t(1u << ins.sub);
        }
    }
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        for (ValueId id : m.blocks[b].body) {
            IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::LowBufAddr)
                continue;
            const uint8_t used = elem_mask[id];
            uint8_t new_sub = ins.sub;
            if ((new_sub & kLowBufRem) && !(used & (1u << 1)))
                new_sub &= uint8_t(~kLowBufRem);
            if (!(new_sub & kLowBufOkDyn) && !(ins.imm & kLowBufAddrOwnFmt) && ((new_sub >> kLowBufOkShift) & 0x3fu) &&
                !(used & (1u << 2)))
                new_sub &= uint8_t(~(0x3fu << kLowBufOkShift));
            if (new_sub != ins.sub) {
                ins.sub = new_sub;
                st.buf_addr_trimmed++;
            }
        }
    }
}

// Pressure-strict Low-IR sinking (cross-block to LCA(uses) + intra-block across `LowIf` diamonds and long live spans):
// sinks immutable/write-free loads (with their tuple `Extract`s and single-use address/coord chains) and pure
// Low/scalar/FP ops closer to their uses before `serialize_low_op` expands `LowIf` / `LowGuardedLoad` / `LowLimitLoad`
// / `LowBufLoad` into multi-block SPIR-V diamonds that downstream drivers cannot sink across.
// Every move enforces exact non-increasing live-word pressure (`new_live_in_words <= out_words`) and respects CFG
// dominance, natural loop nesting depth, memory/LDS clobbers, `SetRegMode`, and `LowIf` arm scoping.
void run_low_sink_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main,
                         const OutlinedFn* outlined_fn, LowOptStats& st) {
    if (order.empty())
        return;
    const size_t nb = m.blocks.size();
    const size_t ni = m.insts.size();

    auto ty_words = [](Ty ty) -> uint32_t {
        switch (ty) {
        case Ty::U64:
        case Ty::F64:
            return 2u;
        case Ty::U32x4:
            return 4u;
        case Ty::Void:
        case Ty::Mask:
        case Ty::Tuple:
            return 0u;
        default:
            return 1u;
        }
    };
    auto is_lds_clobber = [](const IrInst& ins) -> bool {
        if (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup))
            return true;
        switch (ins.op) {
        case Op::LowLdsStore:
        case Op::LowLdsAtomic:
        case Op::LdsWrite:
        case Op::LdsAtomic:
        case Op::Barrier:
        case Op::Call:
        case Op::SendMsg:
        case Op::SetRegMode:
        case Op::MovRelRead:
        case Op::MovRelWrite:
            return true;
        default:
            return false;
        }
    };
    auto is_mem_clobber = [](const IrInst& ins) -> bool {
        if (is_buf_mem_clobber(ins.op))
            return true;
        switch (ins.op) {
        case Op::LowImgStore:
        case Op::LowImgAtomic:
        case Op::Export:
        case Op::SendMsg:
        case Op::MovRelWrite:
            return true;
        default:
            return false;
        }
    };
    auto is_fp_mode_clobber = [](const IrInst& ins) -> bool { return ins.op == Op::SetRegMode || ins.op == Op::Call; };
    auto is_heap_desc_load = [&](const IrInst& ins) -> bool {
        if (ins.op != Op::LowMemLoad || ins.ty != Ty::Tuple)
            return false;
        if (!(ins.imm & kLowMemScalar) || (ins.imm & (kLowMemCoherent | kLowMemCode | kLowMemShort)))
            return false;
        ValueId cur = ins.args[0];
        for (int step = 0; step < 8 && cur && cur < ni; step++) {
            const IrInst& a = m.insts[cur];
            if (a.op == Op::LowHeapBase)
                return true;
            if (a.op == Op::LowAddrAdd) {
                cur = a.args[0];
                continue;
            }
            break;
        }
        return false;
    };
    auto is_explicit_lod_sample = [](const IrInst& ins) -> bool {
        if (ins.op == Op::LowImgSample) {
            if (ins.imm & (kLowImgSampleNativeImp | kLowImgSampleQdImp))
                return false;
            const auto sk = ImgSampleKind(ins.sub);
            return sk != ImgSampleKind::Sample && sk != ImgSampleKind::SampleB && sk != ImgSampleKind::SampleO &&
                   sk != ImgSampleKind::GetLod;
        }
        if (ins.op == Op::LowImgGather)
            return true;
        return false;
    };

    // Clobber class for sinkable ops:
    //   0 = not sinkable
    //   1 = pure / immutable (no mem or fp-mode clobber)
    //   2 = pure FP (clobbered by SetRegMode/Call)
    //   3 = immutable load (no mem clobber)
    //   4 = mem-checked load (clobbered by is_mem_clobber)
    //   5 = LDS-checked load (clobbered by is_lds_clobber)
    auto classify_sink = [&](const IrInst& ins, bool allow_img_ops) -> uint8_t {
        if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask || is_hoisted_or_param_op(ins.op))
            return 0;
        switch (ins.op) {
        case Op::LowBlockLoad:
        case Op::LowCodeLoad:
        case Op::LowCbvLoad:
            return 3;
        case Op::LowSsboLoad:
            return ((ins.imm & kLowSsboReadOnly) && !(ins.flags & (IF_Glc | IF_Dlc))) ? 3 : 0;
        case Op::LowSlotLoad:
            return !(ins.imm & kLowSlotRw) ? 3 : 0;
        case Op::LowMemLoad:
            if (is_heap_desc_load(ins))
                return 3;
            return !(ins.imm & kLowMemCoherent) ? 4 : 0;
        case Op::LowGuardedLoad:
            return 4;
        case Op::LowLimitLoad:
            return !(ins.imm & kLowLimitCoherent) ? 4 : 0;
        case Op::LowBufLoad:
        case Op::LowBufLoadFmt:
            return !(ins.imm & kLowBufAccCoherent) ? 4 : 0;
        case Op::LowFmtLoadConst:
        case Op::LowFmtLoadFn:
            return !(ins.imm & kLowFmtCoherent) ? 4 : 0;
        case Op::LowLdsLoad:
            return !(ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)) ? 5 : 0;
        case Op::LowImgLoad:
            return (allow_img_ops && !(ins.flags & (IF_Glc | IF_Dlc))) ? 4 : 0;
        case Op::LowImgSample:
        case Op::LowImgGather:
            return (allow_img_ops && is_explicit_lod_sample(ins)) ? 4 : 0;
        case Op::LowTuple:
        case Op::LowWitness:
        case Op::LowAssume:
        case Op::LowIf:
        case Op::LowElse:
        case Op::LowEndIf:
        case Op::LowMerge:
        case Op::Phi:
            return 0;
        case Op::LowImgClassIs:
        case Op::Bitcast:
        case Op::LaneSelect:
            return 1;
        default:
            break;
        }
        if (is_pure_low_op(ins.op) || is_pure_scalar_op(ins))
            return 1;
        if (ins.op >= Op::LNot && ins.op <= Op::ICmp16 && ins.ty != Ty::Tuple)
            return 1;
        if (ins.op >= Op::FAdd && ins.op <= Op::CvtPkU8F32 && ins.ty != Ty::Tuple)
            return 2;
        return 0;
    };

    auto is_cheap_load_addr_op = [](const IrInst& ins) -> bool {
        if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask || is_hoisted_or_param_op(ins.op))
            return false;
        switch (ins.op) {
        case Op::IAdd:
        case Op::ISub:
        case Op::IMul:
        case Op::IOr:
        case Op::IAnd:
        case Op::IShl:
        case Op::ILShr:
        case Op::IAddLshl:
        case Op::ILshlAdd:
        case Op::Copy:
        case Op::Bitcast:
        case Op::Pack64:
        case Op::Lo32:
        case Op::Hi32:
        case Op::Addr48SignExt:
        case Op::LowAddr48:
        case Op::LowAddrAdd:
        case Op::LowLdsInside:
        case Op::LowRootWord:
        case Op::LowDescExtent:
        case Op::LowDescDecode:
        case Op::LowDescFmt:
        case Op::LowFmtField:
        case Op::LowBufAddr:
        case Op::LowHeapBase:
        case Op::LowImgCoord:
        case Op::LowImgClass:
        case Op::LowImgClassIs:
            return true;
        case Op::LowImgSamplePrep: {
            if (ins.imm & kLowImgPrepQdImp)
                return false;
            const auto sk = ImgSampleKind(ins.sub);
            return sk != ImgSampleKind::Sample && sk != ImgSampleKind::SampleB && sk != ImgSampleKind::SampleO &&
                   sk != ImgSampleKind::GetLod;
        }
        default:
            return false;
        }
    };

    // Flag externally pinned values (shell_returns, lockstep regions, sw_tlas_header_loads, outlined returns).
    std::vector<uint8_t> pinned(ni, 0);
    auto pin_val = [&](ValueId v) {
        if (v && v < ni)
            pinned[v] = 1;
    };
    if (is_main) {
        for (const ShellReturnState& sr : m.shell_returns) {
            pin_val(sr.exec);
            pin_val(sr.scc);
            for (const auto& [r, v] : sr.regs)
                pin_val(v);
        }
        for (const LockstepRegion& r : m.regions)
            pin_val(r.live_var);
        for (ValueId v : m.sw_tlas_header_loads)
            pin_val(v);
    } else if (outlined_fn) {
        for (ValueId rv : outlined_fn->ret_vals)
            pin_val(rv);
    }

    // -------------------------------------------------------------------------
    // Stage 1: Cross-block pressure-strict sinking to LCA(uses) (bottom-up).
    // -------------------------------------------------------------------------
    if (order.size() >= 2 && g.blocks.size() >= nb) {
        std::vector<uint8_t> in_region(nb, 0);
        for (BlockId b : order)
            if (b < nb && !(is_main && m.blocks[b].dead))
                in_region[b] = 1;

        // Natural-loop nesting depth per block.
        std::vector<uint32_t> loop_depth(nb, 0);
        {
            std::vector<uint32_t> mark(nb, 0);
            uint32_t epoch = 0;
            std::vector<BlockId> wl;
            for (BlockId u : order) {
                if (!in_region[u])
                    continue;
                for (BlockId h : m.blocks[u].succs) {
                    if (h >= nb || !in_region[h] || !cfg_dominates_checked(g, h, u))
                        continue;
                    ++epoch;
                    mark[h] = epoch;
                    loop_depth[h]++;
                    if (u != h && mark[u] != epoch) {
                        mark[u] = epoch;
                        loop_depth[u]++;
                        wl.push_back(u);
                    }
                    while (!wl.empty()) {
                        const BlockId x = wl.back();
                        wl.pop_back();
                        for (BlockId p : m.blocks[x].preds) {
                            if (p < nb && in_region[p] && mark[p] != epoch) {
                                mark[p] = epoch;
                                loop_depth[p]++;
                                wl.push_back(p);
                            }
                        }
                    }
                }
            }
        }

        // Per-block clobber flags and per-value cross-block use block sets (Phi uses belong to incoming pred block).
        // Track same-block uses with a flat byte array so 90%+ same-block values never allocate a vector.
        std::vector<uint8_t> blk_mem_clob(nb, 0), blk_lds_clob(nb, 0), blk_fp_clob(nb, 0);
        std::vector<uint8_t> used_in_def_blk(ni, 0);
        std::unordered_map<ValueId, std::vector<BlockId>> val_xblk_uses;
        std::unordered_map<ValueId, std::vector<ValueId>> same_blk_extracts;
        std::vector<uint8_t> tuple_bad_use(ni, 0);
        std::vector<uint8_t> inst_top_level(ni, 0);

        auto add_use_blk = [&](ValueId v, BlockId ub) {
            if (!v || v >= ni)
                return;
            if (m.insts[v].block == ub)
                used_in_def_blk[v] = 1;
            else
                val_xblk_uses[v].push_back(ub);
        };

        for (BlockId b : order) {
            if (!in_region[b])
                continue;
            const IrBlock& B = m.blocks[b];
            for (ValueId pid : B.phis) {
                const IrInst& pi = m.insts[pid];
                if (pi.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                    const ValueId v = pi.extra[k];
                    const BlockId pr = pi.extra[k + 1];
                    add_use_blk(v, pr);
                    if (v && v < ni && m.insts[v].ty == Ty::Tuple)
                        tuple_bad_use[v] = 1;
                }
            }
            uint32_t depth = 0;
            for (ValueId id : B.body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::LowIf) {
                    depth++;
                } else if (ins.op == Op::LowEndIf) {
                    if (depth > 0)
                        depth--;
                } else if (depth == 0) {
                    inst_top_level[id] = 1;
                }
                if (is_mem_clobber(ins))
                    blk_mem_clob[b] = 1;
                if (is_lds_clobber(ins))
                    blk_lds_clob[b] = 1;
                if (is_fp_mode_clobber(ins))
                    blk_fp_clob[b] = 1;
                auto rec = [&](ValueId a, int arg_idx) {
                    if (!a || a >= ni)
                        return;
                    add_use_blk(a, b);
                    if (m.insts[a].ty == Ty::Tuple) {
                        if (ins.op == Op::Extract && arg_idx == 0 && depth == 0 && m.insts[a].block == b)
                            same_blk_extracts[a].push_back(id);
                        else
                            tuple_bad_use[a] = 1;
                    }
                };
                for (int k = 0; k < 4; k++)
                    rec(ins.args[k], k);
                for (ValueId a : ins.extra)
                    rec(a, -1);
            }
            if (B.term) {
                const IrInst& tm = m.insts[B.term];
                for (ValueId a : tm.args) {
                    add_use_blk(a, b);
                    if (a && a < ni && m.insts[a].ty == Ty::Tuple)
                        tuple_bad_use[a] = 1;
                }
                for (ValueId a : tm.extra) {
                    add_use_blk(a, b);
                    if (a && a < ni && m.insts[a].ty == Ty::Tuple)
                        tuple_bad_use[a] = 1;
                }
            }
        }

        auto dom_lca = [&](BlockId a, BlockId b) -> BlockId {
            if (a == b)
                return a;
            uint32_t guard = 0;
            while (a != b && ++guard <= nb * 2) {
                if (g.dominates(a, b))
                    return a;
                if (g.dominates(b, a))
                    return b;
                const uint32_t pa = g.blocks[a].idom;
                const uint32_t pb = g.blocks[b].idom;
                if (pa == a && pb == b)
                    return a;
                if (pa != a && (pb == b || g.blocks[a].rpo > g.blocks[b].rpo))
                    a = pa;
                else
                    b = pb;
            }
            return a;
        };

        std::vector<uint32_t> path_mark(nb, 0);
        uint32_t path_epoch = 0;
        std::vector<BlockId> path_wl;
        auto paths_clobber_free = [&](BlockId def_bb, BlockId target_bb, uint8_t cls) -> bool {
            if (cls == 1 || cls == 3)
                return true;
            const auto& blk_c = (cls == 2) ? blk_fp_clob : ((cls == 5) ? blk_lds_clob : blk_mem_clob);
            ++path_epoch;
            path_wl.clear();
            path_mark[def_bb] = path_epoch;
            path_mark[target_bb] = path_epoch;
            for (BlockId p : m.blocks[target_bb].preds) {
                if (p < nb && in_region[p] && path_mark[p] != path_epoch) {
                    if (blk_c[p])
                        return false;
                    path_mark[p] = path_epoch;
                    path_wl.push_back(p);
                }
            }
            while (!path_wl.empty()) {
                const BlockId x = path_wl.back();
                path_wl.pop_back();
                for (BlockId p : m.blocks[x].preds) {
                    if (p < nb && in_region[p] && path_mark[p] != path_epoch) {
                        if (blk_c[p])
                            return false;
                        path_mark[p] = path_epoch;
                        path_wl.push_back(p);
                    }
                }
            }
            return true;
        };

        if (!val_xblk_uses.empty()) {
            std::vector<std::vector<ValueId>> prepend_rev(nb);
            std::vector<uint8_t> moved_xblk(ni, 0);

            for (size_t oi = order.size(); oi-- > 0;) {
                const BlockId b = order[oi];
                if (!in_region[b])
                    continue;
                auto& body = m.blocks[b].body;
                const uint32_t n = uint32_t(body.size());
                if (n == 0)
                    continue;

                // Prefix clobber counts in `b` so suffix check `[i+1 .. n)` is O(1).
                std::vector<uint32_t> pref_mem(n + 1, 0), pref_lds(n + 1, 0), pref_fp(n + 1, 0);
                for (uint32_t i = 0; i < n; i++) {
                    const IrInst& ins = m.insts[body[i]];
                    const bool dead = (ins.flags & IF_Dead) != 0;
                    pref_mem[i + 1] = pref_mem[i] + ((!dead && is_mem_clobber(ins)) ? 1u : 0u);
                    pref_lds[i + 1] = pref_lds[i] + ((!dead && is_lds_clobber(ins)) ? 1u : 0u);
                    pref_fp[i + 1] = pref_fp[i] + ((!dead && is_fp_mode_clobber(ins)) ? 1u : 0u);
                }

                bool blk_moved_any = false;
                for (uint32_t i = n; i-- > 0;) {
                    const ValueId id = body[i];
                    if (id >= ni || moved_xblk[id] || pinned[id] || !inst_top_level[id])
                        continue;
                    const IrInst& ins = m.insts[id];
                    // Never sink a same-block Extract of a same-block Tuple independently: let the parent Tuple
                    // load/op sink atomically with all its Extracts together!
                    if (ins.op == Op::Extract && ins.args[0] && ins.args[0] < ni &&
                        m.insts[ins.args[0]].ty == Ty::Tuple && m.insts[ins.args[0]].block == b)
                        continue;
                    const uint8_t cls = classify_sink(ins, /*allow_img_ops=*/false);
                    if (cls == 0)
                        continue;

                    // Suffix clobber check in `b`.
                    if (cls == 2 && pref_fp[n] != pref_fp[i + 1])
                        continue;
                    if (cls == 4 && pref_mem[n] != pref_mem[i + 1])
                        continue;
                    if (cls == 5 && pref_lds[n] != pref_lds[i + 1])
                        continue;

                    // Collect atomic group: either `{id}` or `{id, same_blk_extracts[id]...}` for Tuple loads.
                    std::vector<ValueId> grp;
                    uint32_t out_words = 0;
                    bool ok_grp = true;
                    std::vector<BlockId> real_use_blks;
                    if (ins.ty == Ty::Tuple) {
                        if (tuple_bad_use[id])
                            continue;
                        auto eit = same_blk_extracts.find(id);
                        if (eit == same_blk_extracts.end() || eit->second.empty())
                            continue;
                        grp.push_back(id);
                        for (ValueId eid : eit->second) {
                            if (moved_xblk[eid] || pinned[eid] || (m.insts[eid].flags & IF_Dead) ||
                                used_in_def_blk[eid]) {
                                ok_grp = false;
                                break;
                            }
                            auto uit = val_xblk_uses.find(eid);
                            if (uit == val_xblk_uses.end() || uit->second.empty())
                                continue;
                            grp.push_back(eid);
                            out_words += ty_words(m.insts[eid].ty);
                            for (BlockId ub : uit->second)
                                real_use_blks.push_back(ub);
                        }
                        if (!ok_grp || grp.size() <= 1 || grp.size() != eit->second.size() + 1)
                            continue;
                    } else {
                        if (used_in_def_blk[id])
                            continue;
                        auto uit = val_xblk_uses.find(id);
                        if (uit == val_xblk_uses.end() || uit->second.empty())
                            continue;
                        grp.push_back(id);
                        out_words = ty_words(ins.ty);
                        real_use_blks = uit->second;
                    }
                    if (out_words == 0 || real_use_blks.empty())
                        continue;

                    bool used_in_b = false;
                    BlockId target_bb = real_use_blks[0];
                    for (BlockId ub : real_use_blks) {
                        if (ub == b || ub >= nb || !in_region[ub]) {
                            used_in_b = true;
                            break;
                        }
                        target_bb = dom_lca(target_bb, ub);
                    }
                    if (used_in_b || target_bb == b)
                        continue;
                    while (target_bb != b && loop_depth[target_bb] > loop_depth[b]) {
                        const uint32_t p = g.blocks[target_bb].idom;
                        if (p == target_bb || p >= nb)
                            break;
                        target_bb = p;
                    }
                    if (target_bb == b || !g.dominates(b, target_bb))
                        continue;
                    if (!paths_clobber_free(b, target_bb, cls))
                        continue;

                    // Pressure-strict check: an external non-hoisted operand `a` of `id` increases live-outs of `b`
                    // ONLY if `a` had NO use outside `b`.
                    uint32_t new_in_words = 0;
                    std::vector<ValueId> seen_in;
                    auto check_in = [&](ValueId a) {
                        if (!a || a >= ni || is_hoisted_or_param_op(m.insts[a].op))
                            return;
                        if (std::find(seen_in.begin(), seen_in.end(), a) != seen_in.end())
                            return;
                        seen_in.push_back(a);
                        bool already_live_out = pinned[a] != 0;
                        if (!already_live_out) {
                            if (auto uit = val_xblk_uses.find(a); uit != val_xblk_uses.end()) {
                                for (BlockId ub : uit->second) {
                                    if (ub != b) {
                                        already_live_out = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!already_live_out)
                            new_in_words += ty_words(m.insts[a].ty);
                    };
                    for (ValueId a : ins.args)
                        check_in(a);
                    for (ValueId a : ins.extra)
                        check_in(a);
                    if (new_in_words >= out_words)
                        continue;

                    // Commit cross-block sink: push in reverse order to `prepend_rev[target_bb]`.
                    for (size_t k = grp.size(); k-- > 0;) {
                        const ValueId v = grp[k];
                        moved_xblk[v] = 1;
                        m.insts[v].block = target_bb;
                        prepend_rev[target_bb].push_back(v);
                    }
                    auto redirect_use = [&](ValueId a) {
                        if (!a || a >= ni)
                            return;
                        if (m.insts[a].block == b)
                            val_xblk_uses[a].push_back(target_bb);
                        else if (auto uit = val_xblk_uses.find(a); uit != val_xblk_uses.end()) {
                            for (BlockId& ub : uit->second) {
                                if (ub == b) {
                                    ub = target_bb;
                                    break;
                                }
                            }
                        }
                    };
                    for (ValueId a : ins.args)
                        redirect_use(a);
                    for (ValueId a : ins.extra)
                        redirect_use(a);

                    if (ins.op == Op::LowLdsLoad)
                        st.lds_loads_sunk++;
                    st.xblk_sunk++;
                    blk_moved_any = true;
                }
                if (blk_moved_any) {
                    body.erase(std::remove_if(body.begin(), body.end(),
                                              [&](ValueId id) { return id < ni && moved_xblk[id] != 0; }),
                               body.end());
                }
            }
            for (BlockId b : order) {
                if (!in_region[b] || prepend_rev[b].empty())
                    continue;
                auto& pr = prepend_rev[b];
                std::reverse(pr.begin(), pr.end());
                auto& body = m.blocks[b].body;
                pr.insert(pr.end(), body.begin(), body.end());
                body = std::move(pr);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 2: Intra-block pressure-strict sinking across `LowIf` diamonds and long spans.
    // -------------------------------------------------------------------------
    auto block_has_stage2_trigger = [&](BlockId b) -> bool {
        const auto& body = m.blocks[b].body;
        const uint32_t n = uint32_t(body.size());
        if (n < 4)
            return false;
        for (uint32_t i = 0; i < n; i++) {
            const IrInst& ins = m.insts[body[i]];
            if (ins.flags & IF_Dead)
                continue;
            const Op op = ins.op;
            if (op == Op::LowIf || op == Op::LowLdsLoad || op == Op::LowGuardedLoad || op == Op::LowLimitLoad ||
                op == Op::LowBufLoad || op == Op::LowBufLoadFmt || op == Op::LowFmtLoadConst ||
                op == Op::LowFmtLoadFn ||
                (n >= 20u && (op == Op::LowBlockLoad || op == Op::LowCodeLoad || op == Op::LowCbvLoad ||
                              op == Op::LowSsboLoad || op == Op::LowSlotLoad || op == Op::LowMemLoad)))
                return true;
        }
        return false;
    };
    bool region_has_stage2 = false;
    for (BlockId b : order) {
        if (b < nb && !(is_main && m.blocks[b].dead) && block_has_stage2_trigger(b)) {
            region_has_stage2 = true;
            break;
        }
    }
    if (!region_has_stage2)
        return;

    std::vector<uint32_t> total_uses(ni, 0);
    std::vector<uint8_t> used_outside_body(ni, 0);
    auto note_use = [&](ValueId v, BlockId use_blk, bool in_body) {
        if (!v || v >= ni)
            return;
        total_uses[v]++;
        if (!in_body || m.insts[v].block != use_blk)
            used_outside_body[v] = 1;
    };
    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead))
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& pi = m.insts[pid];
            if (pi.flags & IF_Dead)
                continue;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2)
                note_use(pi.extra[k], b, /*in_body=*/false);
        }
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                note_use(a, b, /*in_body=*/true);
            for (ValueId a : ins.extra)
                note_use(a, b, /*in_body=*/true);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (ValueId a : tm.args)
                note_use(a, b, /*in_body=*/false);
            for (ValueId a : tm.extra)
                note_use(a, b, /*in_body=*/false);
        }
    }
    for (ValueId v = 1; v < ni; v++)
        if (pinned[v])
            used_outside_body[v] = 1;

    constexpr uint32_t kNoPos = ~0u;
    std::vector<uint32_t> pos_of(ni, kNoPos);

    for (BlockId b : order) {
        if (b >= nb || (is_main && m.blocks[b].dead) || !block_has_stage2_trigger(b))
            continue;
        auto& body = m.blocks[b].body;
        const uint32_t n = uint32_t(body.size());

        std::vector<uint32_t> arm_depth(n, 0);
        std::vector<uint32_t> outer_if_start(n, 0);
        std::vector<uint32_t> pref_lds(n + 1, 0), pref_mem(n + 1, 0), pref_fp(n + 1, 0), pref_lowif(n + 1, 0);
        uint32_t cur_depth = 0;
        uint32_t cur_outer_if = 0;
        for (uint32_t i = 0; i < n; i++) {
            const ValueId id = body[i];
            if (id < ni)
                pos_of[id] = i;
            const IrInst& ins = m.insts[id];
            const bool dead = (ins.flags & IF_Dead) != 0;
            if (!dead && ins.op == Op::LowIf) {
                if (cur_depth == 0)
                    cur_outer_if = i;
                arm_depth[i] = cur_depth;
                outer_if_start[i] = cur_outer_if;
                cur_depth++;
            } else if (!dead && ins.op == Op::LowEndIf) {
                if (cur_depth > 0)
                    cur_depth--;
                arm_depth[i] = cur_depth;
                outer_if_start[i] = cur_outer_if;
            } else {
                arm_depth[i] = cur_depth;
                outer_if_start[i] = cur_outer_if;
            }
            const bool is_spv_branch =
                !dead && (ins.op == Op::LowIf || ins.op == Op::LowGuardedLoad || ins.op == Op::LowLimitLoad ||
                          ins.op == Op::LowBufLoad || ins.op == Op::LowBufLoadFmt || ins.op == Op::LowFmtLoadConst ||
                          ins.op == Op::LowFmtLoadFn);
            pref_lds[i + 1] = pref_lds[i] + ((!dead && is_lds_clobber(ins)) ? 1u : 0u);
            pref_mem[i + 1] = pref_mem[i] + ((!dead && is_mem_clobber(ins)) ? 1u : 0u);
            pref_fp[i + 1] = pref_fp[i] + ((!dead && is_fp_mode_clobber(ins)) ? 1u : 0u);
            pref_lowif[i + 1] = pref_lowif[i] + (is_spv_branch ? 1u : 0u);
        }

        std::vector<uint32_t> first_use(n, n);
        std::vector<uint32_t> last_use(n, 0);
        std::unordered_map<uint32_t, std::vector<uint32_t>> tuple_extracts;
        std::vector<uint8_t> tuple_non_extract_use(n, 0);
        for (uint32_t i = 0; i < n; i++) {
            const ValueId id = body[i];
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            auto record_op = [&](ValueId a, int arg_idx) {
                if (!a || a >= ni)
                    return;
                const uint32_t dp = pos_of[a];
                if (dp == kNoPos || dp >= i)
                    return;
                if (m.insts[a].ty == Ty::Tuple) {
                    if (ins.op == Op::Extract && arg_idx == 0 && arm_depth[i] == 0)
                        tuple_extracts[dp].push_back(i);
                    else
                        tuple_non_extract_use[dp] = 1;
                }
                if (i < first_use[dp])
                    first_use[dp] = i;
                if (i > last_use[dp])
                    last_use[dp] = i;
            };
            for (int k = 0; k < 4; k++)
                record_op(ins.args[k], k);
            for (ValueId a : ins.extra)
                record_op(a, -1);
        }

        std::vector<uint8_t> sunk(n, 0);
        std::vector<std::vector<ValueId>> insert_before;
        bool blk_changed = false;

        // Pass 2A: Sink loads (+ tuple Extracts + single-use cheap address/coord producers).
        for (uint32_t i = 0; i < n; i++) {
            if (sunk[i])
                continue;
            const ValueId id = body[i];
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || arm_depth[i] != 0)
                continue;
            const uint8_t cls = classify_sink(ins, /*allow_img_ops=*/true);
            if (cls < 3)
                continue;

            uint32_t target = n;
            uint32_t last_grp_pos = i;
            uint32_t out_words = 0;
            std::vector<uint32_t> grp_pos;
            if (ins.ty == Ty::Tuple) {
                if (used_outside_body[id] || tuple_non_extract_use[i])
                    continue;
                auto it = tuple_extracts.find(i);
                if (it == tuple_extracts.end() || it->second.empty())
                    continue;
                for (uint32_t ep : it->second) {
                    const ValueId eid = body[ep];
                    if (first_use[ep] < target)
                        target = first_use[ep];
                    if (first_use[ep] < n || used_outside_body[eid])
                        out_words += ty_words(m.insts[eid].ty);
                    if (ep > last_grp_pos)
                        last_grp_pos = ep;
                }
                grp_pos.push_back(i);
                for (uint32_t ep : it->second)
                    grp_pos.push_back(ep);
            } else {
                target = first_use[i];
                if (target == n && !used_outside_body[id])
                    continue;
                out_words = ty_words(ins.ty);
                grp_pos.push_back(i);
            }
            if (out_words == 0)
                continue;

            if (target < n && arm_depth[target] > 0)
                target = outer_if_start[target];
            if (target <= last_grp_pos)
                continue;
            const bool is_img_load_op =
                ins.op == Op::LowImgLoad || ins.op == Op::LowImgSample || ins.op == Op::LowImgGather;
            const bool crosses_if = pref_lowif[target] > pref_lowif[i + 1];
            if (cls == 5) {
                if (!crosses_if && (target - last_grp_pos) < 12u)
                    continue;
            } else if (is_img_load_op) {
                if (!crosses_if)
                    continue;
            } else if (cls == 3) {
                if (!crosses_if && (target - last_grp_pos) < 20u)
                    continue;
            } else {
                if (!crosses_if)
                    continue;
            }
            if (cls == 4 && pref_mem[target] != pref_mem[i + 1])
                continue;
            if (cls == 5 && pref_lds[target] != pref_lds[i + 1])
                continue;

            // Pull single-use same-block cheap address/coord/descriptor producers (depth <= 2) into the group.
            std::vector<uint32_t> full_pos;
            std::vector<uint32_t> prod_pos;
            auto try_pull_prod = [&](auto&& self, ValueId v, int depth) -> void {
                if (depth > 2 || !v || v >= ni || total_uses[v] != 1u || used_outside_body[v])
                    return;
                const uint32_t p = pos_of[v];
                if (p == kNoPos || p >= i || sunk[p] || arm_depth[p] != 0)
                    return;
                const IrInst& pi = m.insts[v];
                if (!is_cheap_load_addr_op(pi))
                    return;
                if (std::find(prod_pos.begin(), prod_pos.end(), p) != prod_pos.end())
                    return;
                prod_pos.push_back(p);
                for (ValueId a : pi.args)
                    self(self, a, depth + 1);
                for (ValueId a : pi.extra)
                    self(self, a, depth + 1);
            };
            for (ValueId a : ins.args)
                try_pull_prod(try_pull_prod, a, 0);
            for (ValueId a : ins.extra)
                try_pull_prod(try_pull_prod, a, 0);
            std::sort(prod_pos.begin(), prod_pos.end());
            for (uint32_t p : prod_pos)
                full_pos.push_back(p);
            for (uint32_t p : grp_pos)
                full_pos.push_back(p);

            // Pressure-strict check (non-LDS loads): external dying input words must be <= out_words.
            if (cls != 5) {
                uint32_t dying_in_words = 0;
                std::vector<ValueId> seen_in;
                auto in_full = [&](uint32_t p) {
                    return std::find(full_pos.begin(), full_pos.end(), p) != full_pos.end();
                };
                for (uint32_t p : full_pos) {
                    const IrInst& pi = m.insts[body[p]];
                    auto chk = [&](ValueId a) {
                        if (!a || a >= ni || is_hoisted_or_param_op(m.insts[a].op))
                            return;
                        const uint32_t ap = pos_of[a];
                        if (ap != kNoPos && in_full(ap))
                            return;
                        if (std::find(seen_in.begin(), seen_in.end(), a) != seen_in.end())
                            return;
                        seen_in.push_back(a);
                        if (ap != kNoPos && !used_outside_body[a] && last_use[ap] <= last_grp_pos)
                            dying_in_words += ty_words(m.insts[a].ty);
                    };
                    for (ValueId a : pi.args)
                        chk(a);
                    for (ValueId a : pi.extra)
                        chk(a);
                }
                if (dying_in_words >= out_words)
                    continue;
            }

            if (insert_before.empty())
                insert_before.resize(n + 1);
            for (uint32_t p : full_pos) {
                sunk[p] = 1;
                insert_before[target].push_back(body[p]);
            }
            if (ins.op == Op::LowLdsLoad)
                st.lds_loads_sunk++;
            else
                st.intra_sunk++;
            blk_changed = true;
        }

        // Pass 2B: Sink pure non-load scalar/Low/FP ops with STRICT pressure reduction (zero dying inputs).
        for (uint32_t i = 0; i < n; i++) {
            if (sunk[i])
                continue;
            const ValueId id = body[i];
            const IrInst& ins = m.insts[id];
            if ((ins.flags & IF_Dead) || arm_depth[i] != 0 || ins.ty == Ty::Tuple)
                continue;
            if (ins.op == Op::Extract && ins.args[0] && ins.args[0] < ni && m.insts[ins.args[0]].ty == Ty::Tuple &&
                m.insts[ins.args[0]].block == b)
                continue;
            const uint8_t cls = classify_sink(ins, /*allow_img_ops=*/false);
            if (cls != 1 && cls != 2)
                continue;
            const uint32_t out_w = ty_words(ins.ty);
            if (out_w == 0)
                continue;
            uint32_t target = first_use[i];
            if (target == n && !used_outside_body[id])
                continue;
            if (target < n && arm_depth[target] > 0)
                target = outer_if_start[target];
            if (target <= i)
                continue;
            const bool crosses_if = pref_lowif[target] > pref_lowif[i + 1];
            if (!crosses_if)
                continue;
            if (cls == 2 && pref_fp[target] != pref_fp[i + 1])
                continue;

            // Strict zero-dying-input check: every non-hoisted operand must ALREADY be live past `i` (and not sunk
            // after `target`), so sinking `id` strictly reduces live words by `out_w` across `[i .. target)`.
            uint32_t dying_in_w = 0;
            bool bad_in = false;
            auto chk_in = [&](ValueId a) {
                if (!a || a >= ni || is_hoisted_or_param_op(m.insts[a].op))
                    return;
                const uint32_t ap = pos_of[a];
                if (ap != kNoPos) {
                    if (sunk[ap]) {
                        bad_in = true;
                        return;
                    }
                    if (!used_outside_body[a] && last_use[ap] <= i)
                        dying_in_w += ty_words(m.insts[a].ty);
                }
            };
            for (ValueId a : ins.args)
                chk_in(a);
            for (ValueId a : ins.extra)
                chk_in(a);
            if (bad_in || dying_in_w >= out_w)
                continue;

            if (insert_before.empty())
                insert_before.resize(n + 1);
            sunk[i] = 1;
            insert_before[target].push_back(id);
            st.intra_sunk++;
            blk_changed = true;
        }

        if (blk_changed) {
            std::vector<ValueId> rebuilt;
            rebuilt.reserve(n);
            for (uint32_t i = 0; i < n; i++) {
                if (!insert_before[i].empty())
                    rebuilt.insert(rebuilt.end(), insert_before[i].begin(), insert_before[i].end());
                if (!sunk[i])
                    rebuilt.push_back(body[i]);
            }
            if (!insert_before[n].empty())
                rebuilt.insert(rebuilt.end(), insert_before[n].begin(), insert_before[n].end());
            body = std::move(rebuilt);
        }

        for (ValueId id : body)
            if (id < ni)
                pos_of[id] = kNoPos;
    }
}

} // namespace xlat::ir::low_opt_detail
