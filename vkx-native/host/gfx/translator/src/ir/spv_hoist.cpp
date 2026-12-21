// Shared SPIR-V dominator-tree helper, metadata stripping, and post-GVN divergent-selection warp-uniform hoisting.
#include "spv_opt_internal.h"

#include "../../../range_table.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace xlat::ir::spv_opt {

SpvDomTree build_dom_tree(size_t nb, const std::vector<std::vector<uint32_t>>& succ,
                          const std::vector<std::vector<uint32_t>>& pred) {
    SpvDomTree dt;
    dt.rpo_num.assign(nb, -1);
    dt.order.reserve(nb);
    if (nb == 0)
        return dt;

    // Reverse postorder from block 0 (function entry).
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
                dt.order.push_back(b);
                st.pop_back();
            }
        }
        std::reverse(dt.order.begin(), dt.order.end());
        for (size_t k = 0; k < dt.order.size(); k++)
            dt.rpo_num[dt.order[k]] = int32_t(k);
    }

    // Cooper-Harvey-Kennedy immediate dominators.
    dt.idom.assign(nb, -1);
    dt.idom[0] = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = 1; k < dt.order.size(); k++) {
            const uint32_t b = dt.order[k];
            int32_t nd = -1;
            for (uint32_t p : pred[b]) {
                if (dt.idom[p] < 0)
                    continue;
                if (nd < 0) {
                    nd = int32_t(p);
                    continue;
                }
                int32_t x = int32_t(p), y = nd;
                while (x != y) {
                    while (dt.rpo_num[x] > dt.rpo_num[y])
                        x = dt.idom[x];
                    while (dt.rpo_num[y] > dt.rpo_num[x])
                        y = dt.idom[y];
                }
                nd = x;
            }
            if (nd >= 0 && dt.idom[b] != nd) {
                dt.idom[b] = nd;
                changed = true;
            }
        }
    }

    dt.dom_kids.resize(nb);
    for (size_t k = 1; k < dt.order.size(); k++)
        dt.dom_kids[dt.idom[dt.order[k]]].push_back(dt.order[k]);

    // Euler tour on the dominator tree for O(1) dominance queries.
    dt.tin.assign(nb, -1);
    dt.tout.assign(nb, -1);
    {
        int32_t timer = 0;
        std::vector<std::pair<uint32_t, size_t>> st{{0u, 0}};
        dt.tin[0] = timer++;
        while (!st.empty()) {
            auto& [u, k] = st.back();
            if (k < dt.dom_kids[u].size()) {
                const uint32_t c = dt.dom_kids[u][k++];
                dt.tin[c] = timer++;
                st.push_back({c, 0});
            } else {
                dt.tout[u] = timer++;
                st.pop_back();
            }
        }
    }
    return dt;
}

void strip_removed_meta(spv::Module& m, const std::vector<uint8_t>& dropped_ids) {
    if (!m.annots.empty()) {
        std::vector<uint32_t> kept;
        kept.reserve(m.annots.size());
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            const bool drop = (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < dropped_ids.size() &&
                               dropped_ids[m.annots[i + 1]]);
            if (!drop)
                kept.insert(kept.end(), m.annots.begin() + ptrdiff_t(i), m.annots.begin() + ptrdiff_t(i + wc));
            i += wc;
        }
        m.annots = std::move(kept);
    }
    if (!m.debug.empty()) {
        std::vector<uint32_t> kept;
        kept.reserve(m.debug.size());
        for (size_t i = 0; i < m.debug.size();) {
            const uint32_t wc = m.debug[i] >> 16, op = m.debug[i] & 0xffff;
            if (!wc || i + wc > m.debug.size())
                break;
            const bool drop =
                (op == spv::OpName && wc >= 3 && m.debug[i + 1] < dropped_ids.size() && dropped_ids[m.debug[i + 1]]);
            if (!drop)
                kept.insert(kept.end(), m.debug.begin() + ptrdiff_t(i), m.debug.begin() + ptrdiff_t(i + wc));
            i += wc;
        }
        m.debug = std::move(kept);
    }
}

void hoist_divergent_uniform_ops(spv::Module& m, const HoistCtx& ctx) {
    // RDNA2 scalar-unit hoisting rule (native/areas/design/translator.md, "Scalar-unit work runs outside per-lane
    // branches"): on RDNA2, scalar instructions (SALU and SMEM) are not governed by EXEC, so inside a region only some
    // lanes enter, the console runs the scalar work once for the wave regardless of each lane's exec bit. When a
    // divergent branch (per-lane or per-quad within a wave) is lowered to an OpSelectionMerge, emit the scalar-unit
    // work inside its acyclic, barrier-free arms — pure wave-uniform ops, statically in-bounds immutable PushConstant
    // and set-2 Uniform loads, and bounds-checked scalar PhysicalStorageBuffer loads (guarded by the safe address or
    // range-table read sink, with no intervening memory write/atomic/barrier and not inside a nested uniform branch) —
    // before the divergent OpSelectionMerge, where the console's scalar unit runs them, leaving vector work under the
    // lane's condition. Then CSE any newly-dominating hoisted duplicates along the dominator tree.
    const uint32_t b8c = m.bound;
    const uint32_t bound = ctx.init_bound;
    const uint32_t glsl_ext_id = ctx.glsl_ext_id;

    // Non-local memory write / atomic / barrier opcode predicate (excluding local Function / Private / Output stores).
    auto is_atomic_op = [](uint16_t op) -> bool {
        // Core SPIR-V atomics (OpAtomicLoad..OpAtomicXor) plus SPV_EXT_shader_atomic_float (5614, 5615, 6035).
        return (op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) || op == 5614u || op == 5615u || op == 6035u;
    };

    std::vector<uint8_t> deco_bits_8c(b8c, 0);
    // (struct_type_id << 32 | member_idx) -> byte offset from OpMemberDecorate Offset.
    std::unordered_map<uint64_t, uint32_t> member_offset;
    for (size_t i = 0; i < m.annots.size();) {
        const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
        if (!wc || i + wc > m.annots.size())
            break;
        if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < b8c) {
            deco_bits_8c[m.annots[i + 1]] |= (m.annots[i + 2] == spv::DecNoContraction ? 1u : 2u);
        } else if (op == spv::OpMemberDecorate && wc >= 5 && m.annots[i + 3] == spv::DecOffset) {
            const uint64_t k = (uint64_t(m.annots[i + 1]) << 32) | uint64_t(m.annots[i + 2]);
            member_offset[k] = m.annots[i + 4];
        }
        i += wc;
    }

    auto is_uniform_block_var = [&](uint32_t vid) -> bool {
        return ctx.var_set[vid] == kUniformBlockSet && ctx.var_binding[vid] < kUniformBlockCount;
    };
    auto is_diag_header_var = [&](uint32_t vid) -> bool {
        return ctx.var_set[vid] == host::gfx::kRangeTableSet && ctx.var_binding[vid] == host::gfx::kRangeTableBinding;
    };

    std::vector<uint8_t> global_wu(b8c, 0);
    std::vector<uint8_t> global_const_ib(b8c, 0);
    std::vector<uint32_t> ty_bytes(b8c, 0);
    std::vector<uint32_t> ptr_ty_sc(b8c, ~0u);
    std::vector<uint32_t> ptr_ty_pointee(b8c, 0);
    std::vector<uint32_t> ptr_ty_pointee_bytes(b8c, 0);
    std::vector<uint32_t> var_struct_ty(b8c, 0);
    std::vector<uint32_t> global_id_sc(b8c, ~0u);
    if (glsl_ext_id && glsl_ext_id < b8c)
        global_wu[glsl_ext_id] = 1;
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc || i + wc > m.globals.size())
            break;
        if ((op == spv::OpTypeInt || op == spv::OpTypeFloat) && wc >= 3 && m.globals[i + 1] < b8c) {
            ty_bytes[m.globals[i + 1]] = m.globals[i + 2] / 8u;
        } else if (op == spv::OpTypeVector && wc >= 4 && m.globals[i + 1] < b8c && m.globals[i + 2] < b8c) {
            ty_bytes[m.globals[i + 1]] = ty_bytes[m.globals[i + 2]] * m.globals[i + 3];
        } else if (op == spv::OpTypeStruct && wc == 3 && m.globals[i + 1] < b8c && m.globals[i + 2] < b8c) {
            ty_bytes[m.globals[i + 1]] = ty_bytes[m.globals[i + 2]];
        } else if (op == spv::OpTypePointer && wc >= 4 && m.globals[i + 1] < b8c) {
            const uint32_t pt = m.globals[i + 1], sc = m.globals[i + 2], elem = m.globals[i + 3];
            ptr_ty_sc[pt] = sc;
            ptr_ty_pointee[pt] = elem;
            if (elem < b8c)
                ptr_ty_pointee_bytes[pt] = ty_bytes[elem];
        } else if (((op >= spv::OpConstantTrue && op <= OpConstantNull) ||
                    (op >= OpSpecConstantTrue && op <= OpSpecConstantOp)) &&
                   wc >= 3 && m.globals[i + 2] < b8c) {
            global_wu[m.globals[i + 2]] = 1;
        } else if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < bound) {
            const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2], sc = m.globals[i + 3];
            global_id_sc[vid] = sc;
            if (pty < b8c)
                var_struct_ty[vid] = ptr_ty_pointee[pty];
            if (!ctx.var_volatile[vid]) {
                if (sc == spv::PushConstant) {
                    global_wu[vid] = 1;
                    global_const_ib[vid] = 1;
                } else if (sc == spv::Uniform && !ctx.var_written[vid]) {
                    global_wu[vid] = 1;
                    if (is_uniform_block_var(vid))
                        global_const_ib[vid] = 1;
                } else if (sc == spv::Private && !ctx.var_written[vid]) {
                    global_wu[vid] = 1;
                }
            }
        }
        i += wc;
    }

    // Collect current function spans in m.code and compute which functions may write non-local memory or synchronize.
    std::vector<FnSpan> cur_funcs;
    std::vector<uint32_t> cur_fn_ids;
    std::unordered_map<uint32_t, size_t> fn_index_of;
    {
        size_t fn_start = 0;
        uint32_t fn_id = 0;
        bool in_fn = false;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpFunction && wc >= 3) {
                fn_start = i;
                fn_id = m.code[i + 2];
                in_fn = true;
            } else if (op == spv::OpFunctionEnd && in_fn) {
                fn_index_of[fn_id] = cur_funcs.size();
                cur_funcs.push_back({fn_start, i + wc});
                cur_fn_ids.push_back(fn_id);
                in_fn = false;
            }
            i += wc;
        }
    }

    auto is_local_sc = [](uint32_t sc) -> bool {
        return sc == spv::Function || sc == spv::Private || sc == spv::Output;
    };

    std::vector<uint8_t> fn_writes_mem(cur_funcs.size(), 0);
    std::vector<std::vector<size_t>> fn_callees(cur_funcs.size());
    {
        std::vector<uint32_t> id_sc = global_id_sc;
        for (size_t fi = 0; fi < cur_funcs.size(); fi++) {
            const FnSpan& fn = cur_funcs[fi];
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > fn.end)
                    break;
                if (has_result_id(op) && wc >= 3 && m.code[i + 1] < b8c && m.code[i + 2] < b8c &&
                    ptr_ty_sc[m.code[i + 1]] != ~0u) {
                    id_sc[m.code[i + 2]] = ptr_ty_sc[m.code[i + 1]];
                }
                if (op == spv::OpStore && wc >= 3) {
                    const uint32_t ptr = m.code[i + 1];
                    const uint32_t sc = ptr < b8c ? id_sc[ptr] : ~0u;
                    if (!is_local_sc(sc))
                        fn_writes_mem[fi] = 1;
                } else if (op == spv::OpImageWrite || op == spv::OpControlBarrier || op == OpMemoryBarrier ||
                           is_atomic_op(op)) {
                    fn_writes_mem[fi] = 1;
                } else if (op == spv::OpFunctionCall && wc >= 4) {
                    if (auto it = fn_index_of.find(m.code[i + 3]); it != fn_index_of.end())
                        fn_callees[fi].push_back(it->second);
                    else
                        fn_writes_mem[fi] = 1;
                }
                i += wc;
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t fi = 0; fi < cur_funcs.size(); fi++) {
                if (fn_writes_mem[fi])
                    continue;
                for (size_t cal : fn_callees[fi]) {
                    if (fn_writes_mem[cal]) {
                        fn_writes_mem[fi] = 1;
                        changed = true;
                        break;
                    }
                }
            }
        }
    }

    struct InstSlice {
        size_t off;
        uint32_t wc;
    };
    std::vector<int32_t> blk_of8(b8c, -1);
    std::vector<int32_t> def_blk8(b8c, -1);
    std::vector<uint8_t> wu(b8c, 0);
    std::vector<uint8_t> ptr_const_ib(b8c, 0);
    std::vector<uint8_t> ptr_safe_u64(b8c, 0);
    std::vector<uint8_t> safe_psb_u64(b8c, 0);
    std::vector<uint8_t> ptr_safe_psb_ro(b8c, 0);
    std::vector<uint8_t> ptr_used_by_write(b8c, 0);
    std::vector<uint32_t> id_sc(b8c, ~0u);
    std::vector<uint32_t> rep8(b8c, 0);
    std::vector<uint8_t> drop_id8(b8c, 0);
    auto resolve8 = [&](uint32_t id) -> uint32_t {
        if (id >= b8c || !rep8[id])
            return id;
        uint32_t r = id;
        while (r < b8c && rep8[r])
            r = rep8[r];
        while (id < b8c && rep8[id] && rep8[id] != r) {
            const uint32_t nxt = rep8[id];
            rep8[id] = r;
            id = nxt;
        }
        return r;
    };

    std::unordered_map<ExprKey, uint32_t, ExprHash> dom_tbl;
    std::vector<UndoEntry> undo_stack;
    std::vector<uint32_t> new_code;
    bool any_hoisted = false;
    bool any_cse8 = false;
    size_t emitted_up_to = 0;

    for (size_t fi = 0; fi < cur_funcs.size(); fi++) {
        const FnSpan& fn = cur_funcs[fi];
        const bool fn_has_mem_write = fn_writes_mem[fi] != 0;
        std::vector<BlockSpan> blocks;
        std::vector<uint32_t> fn_labels;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < b8c) {
                if (!blocks.empty())
                    blocks.back().end = i;
                blk_of8[m.code[i + 1]] = int32_t(blocks.size());
                fn_labels.push_back(m.code[i + 1]);
                blocks.push_back({i, fn.end});
            } else if (op == spv::OpFunctionEnd && !blocks.empty()) {
                blocks.back().end = i;
            }
            i += wc;
        }
        const size_t nb = blocks.size();
        if (nb < 3) {
            for (uint32_t lbl : fn_labels)
                blk_of8[lbl] = -1;
            continue;
        }

        std::vector<std::vector<InstSlice>> blk_insts(nb);
        std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
        std::vector<int32_t> sel_merge(nb, -1);
        std::vector<uint8_t> has_loop_merge(nb, 0);
        std::vector<uint8_t> has_barrier(nb, 0);
        std::vector<uint8_t> blk_has_mem_write(nb, 0);
        std::vector<uint32_t> br_cond(nb, 0);
        std::vector<int32_t> br_t(nb, -1), br_f(nb, -1);
        std::vector<uint32_t> fn_defs;

        // Track pointer storage classes and pointers used by writes/atomics in this function.
        std::copy(global_id_sc.begin(), global_id_sc.end(), id_sc.begin());
        for (size_t i = fn.start; i < blocks[0].start;) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > blocks[0].start)
                break;
            if (op == spv::OpFunctionParameter && wc >= 3 && m.code[i + 1] < b8c && m.code[i + 2] < b8c &&
                ptr_ty_sc[m.code[i + 1]] != ~0u)
                id_sc[m.code[i + 2]] = ptr_ty_sc[m.code[i + 1]];
            i += wc;
        }

        auto is_mem_write_inst = [&](const uint32_t* w, uint32_t wc) -> bool {
            const uint16_t op = uint16_t(w[0] & 0xffff);
            if (op == spv::OpStore && wc >= 3) {
                const uint32_t ptr = w[1];
                const uint32_t sc = ptr < b8c ? id_sc[ptr] : ~0u;
                return !is_local_sc(sc);
            }
            if (op == spv::OpImageWrite || op == spv::OpControlBarrier || op == OpMemoryBarrier || is_atomic_op(op))
                return true;
            if (op == spv::OpFunctionCall && wc >= 4) {
                auto it = fn_index_of.find(w[3]);
                return it == fn_index_of.end() || fn_writes_mem[it->second] != 0;
            }
            return false;
        };

        bool any_sel_hdr = false;
        for (size_t b = 0; b < nb; b++) {
            auto& bi = blk_insts[b];
            for (size_t i = blocks[b].start; i < blocks[b].end;) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > blocks[b].end)
                    break;
                bi.push_back({i, wc});
                if (op == spv::OpSelectionMerge && wc >= 2 && m.code[i + 1] < b8c && blk_of8[m.code[i + 1]] >= 0) {
                    sel_merge[b] = blk_of8[m.code[i + 1]];
                    any_sel_hdr = true;
                } else if (op == spv::OpLoopMerge) {
                    has_loop_merge[b] = 1;
                } else if (op == spv::OpControlBarrier || op == OpMemoryBarrier) {
                    has_barrier[b] = 1;
                } else if (has_result_id(op) && wc >= 3 && m.code[i + 2] < b8c) {
                    const uint32_t ty = m.code[i + 1], rid = m.code[i + 2];
                    def_blk8[rid] = int32_t(b);
                    fn_defs.push_back(rid);
                    if (ty < b8c && ptr_ty_sc[ty] != ~0u)
                        id_sc[rid] = ptr_ty_sc[ty];
                }
                i += wc;
            }
            if (bi.empty())
                continue;
            const size_t last_off = bi.back().off;
            const uint32_t wc = bi.back().wc;
            const uint16_t op = uint16_t(m.code[last_off] & 0xffff);
            auto add_edge = [&](uint32_t lbl) -> int32_t {
                if (lbl < b8c && blk_of8[lbl] >= 0) {
                    const uint32_t t = uint32_t(blk_of8[lbl]);
                    succ[b].push_back(t);
                    pred[t].push_back(uint32_t(b));
                    return int32_t(t);
                }
                return -1;
            };
            if (op == spv::OpBranch && wc >= 2) {
                add_edge(m.code[last_off + 1]);
            } else if (op == spv::OpBranchConditional && wc >= 4) {
                br_cond[b] = m.code[last_off + 1];
                br_t[b] = add_edge(m.code[last_off + 2]);
                br_f[b] = add_edge(m.code[last_off + 3]);
            } else if (op == spv::OpSwitch && wc >= 3) {
                br_cond[b] = m.code[last_off + 1];
                add_edge(m.code[last_off + 2]);
                const uint32_t sel = m.code[last_off + 1];
                const uint32_t sel_ty = sel < ctx.id_type.size() ? ctx.id_type[sel] : 0u;
                const uint32_t lit_w = sel_ty < bound ? ctx.int_ty_words[sel_ty] : 1u;
                const uint32_t step = lit_w + 1u;
                for (uint32_t k = 3u + lit_w; k < wc; k += step)
                    add_edge(m.code[last_off + k]);
            }
        }

        if (!any_sel_hdr) {
            for (uint32_t rid : fn_defs)
                def_blk8[rid] = -1;
            for (uint32_t lbl : fn_labels)
                blk_of8[lbl] = -1;
            continue;
        }

        for (size_t b = 0; b < nb; b++) {
            for (const InstSlice& sl : blk_insts[b]) {
                const uint32_t* w = &m.code[sl.off];
                const uint32_t wc = sl.wc;
                const uint16_t op = uint16_t(w[0] & 0xffff);
                if (is_mem_write_inst(w, wc))
                    blk_has_mem_write[b] = 1;
                if ((op == spv::OpStore || op == spv::OpAtomicStore) && wc >= 2 && w[1] < b8c)
                    ptr_used_by_write[w[1]] = 1;
                else if (is_atomic_op(op) && wc >= 4 && w[3] < b8c)
                    ptr_used_by_write[w[3]] = 1;
            }
        }

        const SpvDomTree dom = build_dom_tree(nb, succ, pred);

        // Compute natural-loop nesting depth per block so post-hoist CSE never stretches live ranges across a loop
        // boundary and divergent hoisting never lifts values above a sibling arm that contains a loop.
        std::vector<uint32_t> loop_depth(nb, 0);
        std::vector<int32_t> enclosing_loop(nb, -1); // innermost natural-loop header dominating/containing b
        {
            std::vector<uint32_t> lmark(nb, 0);
            uint32_t lstamp = 0;
            std::vector<uint32_t> lwl;
            for (uint32_t b : dom.order) {
                for (uint32_t h : succ[b]) {
                    if (!dom.dominates(int32_t(h), int32_t(b)))
                        continue;
                    ++lstamp;
                    lmark[h] = lstamp;
                    lwl.clear();
                    if (b != h) {
                        lmark[b] = lstamp;
                        lwl.push_back(b);
                    }
                    while (!lwl.empty()) {
                        const uint32_t u = lwl.back();
                        lwl.pop_back();
                        for (uint32_t p : pred[u]) {
                            if (dom.rpo_num[p] >= 0 && lmark[p] != lstamp) {
                                lmark[p] = lstamp;
                                lwl.push_back(p);
                            }
                        }
                    }
                    for (uint32_t x : dom.order) {
                        if (lmark[x] == lstamp) {
                            loop_depth[x]++;
                            if (enclosing_loop[x] < 0 || dom.rpo_num[h] > dom.rpo_num[size_t(enclosing_loop[x])])
                                enclosing_loop[x] = int32_t(h);
                        }
                    }
                }
            }
        }

        // Forward RPO pass: mark wave-uniform SSA IDs (`wu`), statically in-bounds immutable pointers (`ptr_const_ib`),
        // safe fallback addresses (`ptr_safe_u64` / `safe_psb_u64`), and safe read-only bounds-checked PSB pointers
        // (`ptr_safe_psb_ro`).
        std::copy(global_wu.begin(), global_wu.end(), wu.begin());
        std::copy(global_const_ib.begin(), global_const_ib.end(), ptr_const_ib.begin());
        std::fill(ptr_safe_u64.begin(), ptr_safe_u64.end(), 0);
        std::fill(safe_psb_u64.begin(), safe_psb_u64.end(), 0);
        std::fill(ptr_safe_psb_ro.begin(), ptr_safe_psb_ro.end(), 0);

        constexpr uint32_t kSafeLoadMemOpsMask = spv::MemAligned | 4u /* Nontemporal */;
        auto is_plain_load_ops = [&](const uint32_t* w, uint32_t wc) -> bool {
            return wc < 5 || (w[4] & ~kSafeLoadMemOpsMask) == 0u;
        };

        for (uint32_t b : dom.order) {
            for (const InstSlice& sl : blk_insts[b]) {
                const uint32_t* w = &m.code[sl.off];
                const uint32_t wc = sl.wc;
                const uint16_t op = uint16_t(w[0] & 0xffff);
                if (!has_result_id(op) || wc < 3)
                    continue;
                const uint32_t rid = w[2];
                if (rid >= b8c)
                    continue;
                if (op == spv::OpAccessChain || op == OpInBoundsAccessChain) {
                    bool all_wu = wc >= 4;
                    for (uint32_t k = 3; k < wc && all_wu; k++)
                        if (w[k] >= b8c || !wu[w[k]])
                            all_wu = false;
                    if (all_wu)
                        wu[rid] = 1;
                    if (wc >= 4 && w[3] < bound) {
                        const uint32_t base = w[3];
                        const uint32_t rv = ctx.root_var[base];
                        const uint32_t sc = ctx.root_sc[base];
                        if (rv && !ctx.var_volatile[rv]) {
                            if (sc == spv::PushConstant ||
                                (sc == spv::Uniform && !ctx.var_written[rv] && is_uniform_block_var(rv))) {
                                bool all_c = ptr_const_ib[base] != 0;
                                for (uint32_t k = 4; k < wc && all_c; k++)
                                    if (w[k] >= ctx.is_const.size() || !ctx.is_const[w[k]])
                                        all_c = false;
                                if (all_c)
                                    ptr_const_ib[rid] = 1;
                            } else if (sc == spv::Uniform && !ctx.var_written[rv] && is_diag_header_var(rv) &&
                                       base == rv && wc == 5 && w[4] < ctx.is_const.size() && ctx.is_const[w[4]] &&
                                       ctx.const_val[w[4]] < host::gfx::kRangeHeaderMembers) {
                                // Scalar header members of set 2 binding 5 DiagHeader (fault_buffer).
                                ptr_const_ib[rid] = 1;
                            }
                            if (base == rv && wc == 5 && w[4] < ctx.is_const.size() && ctx.is_const[w[4]]) {
                                const uint32_t st = var_struct_ty[rv];
                                const uint32_t mem = uint32_t(ctx.const_val[w[4]]);
                                const auto oit = member_offset.find((uint64_t(st) << 32) | uint64_t(mem));
                                if (oit != member_offset.end()) {
                                    if (sc == spv::PushConstant && oit->second == host::gfx::kRangeTablePushOffset) {
                                        ptr_safe_u64[rid] = 1;
                                    }
                                }
                            }
                        } else if (base < b8c && ptr_safe_psb_ro[base] && !ptr_used_by_write[rid] && wc == 5 &&
                                   w[4] < ctx.is_const.size() && ctx.is_const[w[4]] && ctx.const_val[w[4]] == 0) {
                            ptr_safe_psb_ro[rid] = 1;
                        }
                    }
                } else if (op == spv::OpLoad) {
                    const uint32_t ptr = wc >= 4 ? w[3] : 0u;
                    const bool plain = is_plain_load_ops(w, wc);
                    if (plain && ptr < b8c && wu[ptr]) {
                        if (ptr < bound) {
                            const uint32_t rv = ctx.root_var[ptr];
                            const uint32_t sc = ctx.root_sc[ptr];
                            if (rv && !ctx.var_volatile[rv] &&
                                (sc == spv::PushConstant ||
                                 ((sc == spv::Uniform || sc == spv::Private) && !ctx.var_written[rv]))) {
                                wu[rid] = 1;
                            }
                        }
                        if (ptr_safe_u64[ptr])
                            safe_psb_u64[rid] = 1;
                        if (ptr_safe_psb_ro[ptr])
                            wu[rid] = 1;
                    }
                } else if (op == spv::OpConvertUToPtr) {
                    if (wc >= 4 && w[3] < b8c && wu[w[3]]) {
                        wu[rid] = 1;
                        const uint32_t pty = w[1];
                        if (safe_psb_u64[w[3]] && !ptr_used_by_write[rid] && pty < b8c &&
                            ptr_ty_sc[pty] == spv::PhysicalStorageBuffer && ptr_ty_pointee_bytes[pty] > 0 &&
                            ptr_ty_pointee_bytes[pty] <= host::gfx::kSafeReadableBytes) {
                            ptr_safe_psb_ro[rid] = 1;
                        }
                    }
                } else if (op == OpGroupNonUniformAll || op == OpGroupNonUniformAny ||
                           op == OpGroupNonUniformAllEqual || op == OpGroupNonUniformBroadcast ||
                           op == OpGroupNonUniformBroadcastFirst || op == OpGroupNonUniformBallot) {
                    // Uniform over the active subgroup lanes at this point; never hoisted itself, so any pure consumer
                    // can only hoist to a header dominated by this op.
                    wu[rid] = 1;
                } else if (is_pure_op(op, w, wc, glsl_ext_id)) {
                    bool all_wu = true;
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = w[k];
                        if (id >= b8c || !wu[id])
                            all_wu = false;
                    });
                    if (all_wu) {
                        wu[rid] = 1;
                        if (op == spv::OpSelect && wc == 6 && w[4] < b8c && w[5] < b8c &&
                            (safe_psb_u64[w[4]] || safe_psb_u64[w[5]])) {
                            safe_psb_u64[rid] = 1;
                        } else if (op == spv::OpBitwiseAnd && wc == 5 && w[3] < b8c && w[4] < b8c) {
                            auto is_align_mask = [&](uint32_t id) -> bool {
                                if (id >= ctx.is_const.size() || !ctx.is_const[id])
                                    return false;
                                const uint64_t v = ctx.const_val[id];
                                return v == ~3ull || v == ~7ull || v == ~15ull;
                            };
                            if ((safe_psb_u64[w[3]] && is_align_mask(w[4])) ||
                                (safe_psb_u64[w[4]] && is_align_mask(w[3]))) {
                                safe_psb_u64[rid] = 1;
                            }
                        }
                    }
                }
            }
        }

        // Reverse RPO (innermost selections first): hoist scalar-unit ops out of acyclic, barrier-free single-entry
        // divergent arms to right before `h`'s OpSelectionMerge.
        bool fn_hoisted = false;
        std::vector<uint32_t> arm_blks;
        std::vector<InstSlice> hoisted_to_h;
        std::vector<uint8_t> in_arm(nb, 0);
        std::vector<uint8_t> under_unif_br(nb, 0);
        std::vector<uint8_t> blk_out_wrote(nb, 0);
        auto collect_arm = [&](int32_t entry, int32_t merge, std::vector<uint32_t>& out, bool& has_write_out) -> bool {
            out.clear();
            has_write_out = false;
            std::vector<uint32_t> dfs_st{uint32_t(entry)};
            while (!dfs_st.empty()) {
                const uint32_t b = dfs_st.back();
                dfs_st.pop_back();
                if (int32_t(b) == merge)
                    continue;
                if (has_loop_merge[b] || has_barrier[b])
                    return false;
                for (uint32_t s : succ[b])
                    if (dom.rpo_num[s] <= dom.rpo_num[b])
                        return false;
                if (blk_has_mem_write[b])
                    has_write_out = true;
                out.push_back(b);
                for (uint32_t c : dom.dom_kids[b])
                    if (int32_t(c) != merge)
                        dfs_st.push_back(c);
            }
            return !out.empty();
        };

        std::vector<uint32_t> sib_blks;
        for (size_t oi = dom.order.size(); oi--;) {
            const uint32_t h = dom.order[oi];
            const int32_t merge = sel_merge[h];
            if (merge < 0 || !br_cond[h] || br_t[h] < 0 || br_f[h] < 0)
                continue;
            if (br_cond[h] < b8c && wu[br_cond[h]])
                continue; // wave-uniform branch: console itself skips the scalar work when false
            auto& hi = blk_insts[h];
            if (hi.size() < 3)
                continue;
            const size_t merge_pos = hi.size() - 2;
            if ((m.code[hi[merge_pos].off] & 0xffffu) != spv::OpSelectionMerge)
                continue;

            const int32_t arms[2] = {br_t[h], br_f[h]};
            // Check whether each arm contains any memory write/atomic/barrier or is large/cyclic (e.g. contains a
            // loop). A target that is an outer break/continue exit (not uniquely entered from `h`) does not execute
            // before the surviving lanes in the other arm.
            bool arm_has_write[2] = {false, false};
            bool arm_heavy[2] = {false, false};
            for (int ai = 0; ai < 2; ai++) {
                const int32_t entry = arms[ai];
                if (entry < 0 || entry == merge)
                    continue;
                if (pred[entry].size() != 1 || pred[entry][0] != h)
                    continue;
                bool w = false;
                if (!collect_arm(entry, merge, sib_blks, w)) {
                    arm_has_write[ai] = true;
                    arm_heavy[ai] = true;
                } else {
                    arm_has_write[ai] = w;
                    if (sib_blks.size() > 12)
                        arm_heavy[ai] = true;
                }
            }

            for (int ai = 0; ai < 2; ai++) {
                const int32_t entry = arms[ai];
                if (entry < 0)
                    continue;
                if (ai == 1 && entry == arms[0])
                    continue;
                if (pred[entry].size() != 1 || pred[entry][0] != h)
                    continue;
                // Do not hoist values out of a divergent arm above a sibling arm that contains a loop or large
                // subgraph in large shaders, where lifting uniform values across a high-pressure sibling loop
                // extends live ranges into local-memory spills.
                if (nb > 64 && arm_heavy[1 - ai])
                    continue;

                bool this_arm_write = false;
                if (entry == merge) {
                    // Flattened early-exit continuation: `merge` is entered solely from divergent guard `h`
                    // (the sibling arm exited to an enclosing loop/break scope or returned). Bound cascading
                    // to compact shaders (nb <= 64) so giant multi-thousand-block shaders do not hoist uniform
                    // values across hundreds of blocks into local-memory spills.
                    if (has_loop_merge[entry] || has_barrier[entry] || nb > 64)
                        continue;
                    arm_blks.clear();
                    arm_blks.push_back(uint32_t(entry));
                } else {
                    if (!collect_arm(entry, merge, arm_blks, this_arm_write))
                        continue;
                    // Keep hoisting restricted to small divergent arms (<= 12 blocks) so live-range extension
                    // never triggers local-memory register spills across large material-resolve branches.
                    if (arm_blks.size() > 12)
                        continue;
                    std::sort(arm_blks.begin(), arm_blks.end(),
                              [&](uint32_t a, uint32_t b) { return dom.rpo_num[a] < dom.rpo_num[b]; });
                }

                for (uint32_t b : arm_blks) {
                    in_arm[b] = 1;
                    under_unif_br[b] = 0;
                    blk_out_wrote[b] = 0;
                }
                // Mark blocks inside any nested uniform selection within this arm so scalar PSB loads guarded by a
                // wave-uniform condition are never speculated across that uniform branch.
                for (uint32_t b : arm_blks) {
                    if (sel_merge[b] >= 0 && br_cond[b] && br_cond[b] < b8c && wu[br_cond[b]]) {
                        const int32_t im = sel_merge[b];
                        for (uint32_t s : succ[b]) {
                            if (int32_t(s) == im || !in_arm[s])
                                continue;
                            std::vector<uint32_t> ust{s};
                            while (!ust.empty()) {
                                const uint32_t u = ust.back();
                                ust.pop_back();
                                if (int32_t(u) == im || !in_arm[u] || under_unif_br[u])
                                    continue;
                                under_unif_br[u] = 1;
                                for (uint32_t c : dom.dom_kids[u])
                                    if (int32_t(c) != im)
                                        ust.push_back(c);
                            }
                        }
                    }
                }

                const bool sib_writes = arm_has_write[1 - ai];
                const size_t hoist_cap = nb > 64 ? 24u : ~size_t(0);
                hoisted_to_h.clear();
                for (uint32_t b : arm_blks) {
                    bool mem_write_before = sib_writes;
                    if (!mem_write_before) {
                        for (uint32_t p : pred[b]) {
                            if (in_arm[p] && blk_out_wrote[p]) {
                                mem_write_before = true;
                                break;
                            }
                        }
                    }
                    auto& bi = blk_insts[b];
                    size_t wpos = 0;
                    for (size_t idx = 0; idx < bi.size(); idx++) {
                        const InstSlice sl = bi[idx];
                        const uint32_t* w = &m.code[sl.off];
                        const uint32_t wc = sl.wc;
                        const uint16_t op = uint16_t(w[0] & 0xffff);
                        if (is_mem_write_inst(w, wc))
                            mem_write_before = true;
                        bool do_hoist = false;
                        if (hoisted_to_h.size() < hoist_cap && has_result_id(op) && wc >= 3 && op != spv::OpPhi &&
                            op != spv::OpVariable) {
                            const uint32_t rid = w[2];
                            if (rid < b8c && wu[rid] && deco_bits_8c[rid] <= 1u) {
                                bool op_ok = false;
                                if (op == spv::OpAccessChain || op == OpInBoundsAccessChain) {
                                    op_ok =
                                        (ptr_const_ib[rid] != 0) || (!under_unif_br[b] && ptr_safe_psb_ro[rid] != 0);
                                } else if (op == spv::OpConvertUToPtr) {
                                    op_ok = (!under_unif_br[b] && ptr_safe_psb_ro[rid] != 0);
                                } else if (op == spv::OpLoad) {
                                    const uint32_t ptr = wc >= 4 ? w[3] : 0u;
                                    const bool plain = is_plain_load_ops(w, wc);
                                    if (plain && ptr < b8c) {
                                        if (ptr_const_ib[ptr])
                                            op_ok = true;
                                        else if (!under_unif_br[b] && !mem_write_before && ptr_safe_psb_ro[ptr])
                                            op_ok = true;
                                    }
                                } else {
                                    op_ok = is_hoistable_pure_op(op, w, wc, glsl_ext_id);
                                }
                                if (op_ok) {
                                    bool ops_dom = true;
                                    for_each_id_operand(op, wc, [&](uint32_t k) {
                                        const uint32_t id = w[k];
                                        if (id < b8c && def_blk8[id] >= 0 && !dom.dominates(def_blk8[id], int32_t(h)))
                                            ops_dom = false;
                                    });
                                    if (ops_dom) {
                                        do_hoist = true;
                                        hoisted_to_h.push_back(sl);
                                        def_blk8[rid] = int32_t(h);
                                    }
                                }
                            }
                        }
                        if (!do_hoist)
                            bi[wpos++] = sl;
                    }
                    bi.resize(wpos);
                    blk_out_wrote[b] = mem_write_before ? 1u : 0u;
                }
                for (uint32_t b : arm_blks)
                    in_arm[b] = 0;

                if (!hoisted_to_h.empty()) {
                    const size_t ins_at = hi.size() - 2; // right before OpSelectionMerge
                    hi.insert(hi.begin() + ptrdiff_t(ins_at), hoisted_to_h.begin(), hoisted_to_h.end());
                    fn_hoisted = true;
                }
            }
        }

        if (fn_hoisted) {
            any_hoisted = true;
            // Dominator-tree CSE over hoisted pure ops, immutable uniform/push loads, and (in write-free functions)
            // safe read-only scalar PSB loads so sibling arms and later dominated blocks share them.
            dom_tbl.clear();
            undo_stack.clear();
            struct DfsFrame {
                uint32_t b;
                size_t child_idx;
                size_t undo_mark;
            };
            std::vector<DfsFrame> dfs;
            dfs.reserve(nb);
            auto enter_blk = [&](uint32_t b) {
                const size_t mark = undo_stack.size();
                for (InstSlice& sl : blk_insts[b]) {
                    const uint32_t* w = &m.code[sl.off];
                    const uint32_t wc = sl.wc;
                    const uint16_t op = uint16_t(w[0] & 0xffff);
                    if (!has_result_id(op) || wc < 3)
                        continue;
                    const uint32_t rid = w[2];
                    if (rid >= b8c || deco_bits_8c[rid] > 1u)
                        continue;
                    bool cse_ok = false;
                    if (op == spv::OpBitcast) {
                        cse_ok = false; // zero-cost reinterpret: never stretch across blocks/loops
                    } else if (op == spv::OpAccessChain || op == OpInBoundsAccessChain) {
                        cse_ok = (ptr_const_ib[rid] != 0) || (ptr_safe_psb_ro[rid] != 0);
                    } else if (op == spv::OpConvertUToPtr) {
                        cse_ok = (ptr_safe_psb_ro[rid] != 0);
                    } else if (op == spv::OpLoad) {
                        const uint32_t ptr = wc >= 4 ? w[3] : 0u;
                        const bool plain = is_plain_load_ops(w, wc);
                        cse_ok = plain && ptr < b8c &&
                                 (ptr_const_ib[ptr] != 0 || (!fn_has_mem_write && ptr_safe_psb_ro[ptr] != 0));
                    } else {
                        cse_ok = is_hoistable_pure_op(op, w, wc, glsl_ext_id);
                    }
                    if (!cse_ok)
                        continue;
                    ExprKey key;
                    key.op = op;
                    key.ty = w[1];
                    key.deco_cls = deco_bits_8c[rid];
                    if (op == spv::OpLoad) {
                        key.add(resolve8(w[3]));
                        for (uint32_t k = 4; k < wc; k++)
                            key.add(w[k]);
                    } else if (op == spv::OpExtInst) {
                        key.add(w[3]);
                        key.add(w[4]);
                        for (uint32_t k = 5; k < wc; k++)
                            key.add(resolve8(w[k]));
                    } else if (op == spv::OpCompositeExtract) {
                        key.add(resolve8(w[3]));
                        for (uint32_t k = 4; k < wc; k++)
                            key.add(w[k]);
                    } else if (op == OpCompositeInsert || op == spv::OpVectorShuffle) {
                        key.add(resolve8(w[3]));
                        key.add(resolve8(w[4]));
                        for (uint32_t k = 5; k < wc; k++)
                            key.add(w[k]);
                    } else if (is_commutative_int_bool(op) && wc == 5) {
                        uint32_t a = resolve8(w[3]), b_op = resolve8(w[4]);
                        if (a > b_op)
                            std::swap(a, b_op);
                        key.add(a);
                        key.add(b_op);
                    } else {
                        for (uint32_t k = 3; k < wc; k++)
                            key.add(resolve8(w[k]));
                    }
                    key.finish_hash();
                    auto it = dom_tbl.find(key);
                    if (it != dom_tbl.end()) {
                        const uint32_t prev = it->second;
                        const int32_t pb = prev < b8c ? def_blk8[prev] : -1;
                        // Avoid stretching values across a loop boundary in large shaders: only merge when the
                        // dominating definition is in the same loop scope (or same block) or the shader is small.
                        const bool same_loop_scope = nb <= 64 || pb < 0 || pb == int32_t(b) ||
                                                     (loop_depth[size_t(pb)] == loop_depth[b] &&
                                                      enclosing_loop[size_t(pb)] == enclosing_loop[b] &&
                                                      dom.rpo_num[b] - dom.rpo_num[size_t(pb)] <= 24);
                        if (same_loop_scope) {
                            rep8[rid] = prev;
                            drop_id8[rid] = 1;
                            sl.wc = 0;
                            any_cse8 = true;
                        }
                    } else {
                        dom_tbl.emplace(key, rid);
                        undo_stack.push_back({std::move(key), 0u});
                    }
                }
                dfs.push_back({b, 0, mark});
            };
            enter_blk(0u);
            while (!dfs.empty()) {
                auto& top = dfs.back();
                if (top.child_idx < dom.dom_kids[top.b].size()) {
                    const uint32_t c = dom.dom_kids[top.b][top.child_idx++];
                    enter_blk(c);
                } else {
                    while (undo_stack.size() > top.undo_mark) {
                        const UndoEntry& ue = undo_stack.back();
                        dom_tbl.erase(ue.key);
                        undo_stack.pop_back();
                    }
                    dfs.pop_back();
                }
            }

            // Emit untouched code before this function, then the rebuilt function.
            if (new_code.empty())
                new_code.reserve(m.code.size());
            new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(emitted_up_to),
                            m.code.begin() + ptrdiff_t(blocks[0].start));
            for (size_t b = 0; b < nb; b++) {
                for (const InstSlice& sl : blk_insts[b]) {
                    if (!sl.wc)
                        continue;
                    const size_t dst = new_code.size();
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(sl.off),
                                    m.code.begin() + ptrdiff_t(sl.off + sl.wc));
                    if (any_cse8) {
                        const uint16_t op = uint16_t(new_code[dst] & 0xffff);
                        for_each_id_operand(op, sl.wc, [&](uint32_t k) {
                            const uint32_t id = new_code[dst + k];
                            if (id < b8c && rep8[id])
                                new_code[dst + k] = resolve8(id);
                        });
                    }
                }
            }
            new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(blocks.back().end),
                            m.code.begin() + ptrdiff_t(fn.end));
            emitted_up_to = fn.end;
        }

        for (uint32_t rid : fn_defs)
            def_blk8[rid] = -1;
        for (uint32_t lbl : fn_labels)
            blk_of8[lbl] = -1;
    }

    if (any_hoisted) {
        new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(emitted_up_to), m.code.end());
        m.code = std::move(new_code);
        if (any_cse8)
            strip_removed_meta(m, drop_id8);
    }
}

} // namespace xlat::ir::spv_opt
