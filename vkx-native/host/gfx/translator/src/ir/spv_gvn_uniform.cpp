// Step 7c: Quad/subgroup-uniform convergent op GVN and dead-branch pruning.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_fold_convergent_uniform_ops(spv::Module& m, GvnModuleInfo& info) {
    constexpr uint16_t kOpKill = 252;
    constexpr uint16_t kOpTerminateInvocation = 4416;
    constexpr uint16_t kOpQuadAllKHR = 5110;
    constexpr uint16_t kOpQuadAnyKHR = spv::OpGroupNonUniformQuadAnyKHR; // 5111
    constexpr uint32_t kMemMakePtrVisible = 0x10u;

    // Fast exit if the module contains no target convergent subgroup/quad ops.
    bool has_target = false;
    for (size_t i = 0; i < m.code.size();) {
        const uint32_t wc = m.code[i] >> 16;
        const uint16_t op = uint16_t(m.code[i] & 0xffff);
        if (!wc || i + wc > m.code.size())
            break;
        if (op == kOpQuadAnyKHR || op == kOpQuadAllKHR || op == spv::OpGroupNonUniformQuadBroadcast ||
            op == spv::OpGroupNonUniformQuadSwap || op == OpGroupNonUniformAny || op == OpGroupNonUniformAll ||
            op == OpGroupNonUniformBallot || op == OpGroupNonUniformBroadcastFirst) {
            has_target = true;
            break;
        }
        i += wc;
    }
    if (!has_target || m.code.empty())
        return;

    for (int pass = 0; pass < 2; ++pass) {
        info.rebuild_deco_bits(m);
        const uint32_t cur_bound = info.cur_bound;
        const uint32_t glsl_ext_id = info.glsl_ext_id;

        // Scan m.globals for OpTypeBool, OpConstantTrue, OpConstantFalse, ScopeSubgroup (u32 == 3), OpTypePointer
        // storage classes, and immutable subgroup-uniform variables (including uniform BuiltIn Inputs, never
        // Flat/lane-varying).
        uint32_t t_bool = 0, c_true = 0, c_false = 0;
        std::vector<uint8_t> is_const_global(cur_bound, 0);
        std::vector<uint8_t> is_scope_sg(cur_bound, 0);
        std::vector<uint8_t> var_is_immut_sgu(cur_bound, 0);
        std::vector<uint8_t> var_written(cur_bound, 0);
        std::vector<uint8_t> var_vol(cur_bound, 0);
        std::vector<uint8_t> var_unif_builtin(cur_bound, 0);
        std::vector<uint8_t> type_buf_blk(cur_bound, 0);
        std::vector<uint32_t> ptr_sc(cur_bound, ~0u);
        std::vector<uint32_t> global_ty(cur_bound, 0);
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < cur_bound) {
                const uint32_t tgt = m.annots[i + 1], dec = m.annots[i + 2];
                if (dec == DecVolatile || dec == DecCoherent)
                    var_vol[tgt] = 1;
                else if (dec == DecBufferBlock)
                    type_buf_blk[tgt] = 1;
                else if (dec == spv::DecBuiltIn && wc >= 4) {
                    const uint32_t bi = m.annots[i + 3];
                    // Strictly subgroup-uniform BuiltIns (WorkgroupId, NumWorkgroups, SubgroupSize, NumSubgroups,
                    // SubgroupId, BaseVertex, BaseInstance, DrawIndex). Never SubgroupLocalInvocationId / FragCoord!
                    if (bi == 24u || bi == 26u || bi == 36u || bi == 38u || bi == 40u || bi == 4424u || bi == 4425u ||
                        bi == 4426u)
                        var_unif_builtin[tgt] = 1;
                }
            }
            i += wc;
        }
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpStore && wc >= 2 && m.code[i + 1] < info.root_var.size()) {
                const uint32_t rv = info.root_var[m.code[i + 1]];
                if (rv < cur_bound)
                    var_written[rv] = 1;
            } else if (is_atomic_write(uint16_t(op))) {
                const uint32_t pi = (op == spv::OpAtomicStore) ? 1u : 3u;
                if (wc > pi && m.code[i + pi] < info.root_var.size()) {
                    const uint32_t rv = info.root_var[m.code[i + pi]];
                    if (rv < cur_bound)
                        var_written[rv] = 1;
                }
            }
            i += wc;
        }
        std::vector<uint8_t> is_u32_ty(cur_bound, 0);
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpTypeBool && wc >= 2)
                t_bool = m.globals[i + 1];
            else if (op == spv::OpTypeInt && wc >= 4 && m.globals[i + 2] == 32u && m.globals[i + 1] < cur_bound)
                is_u32_ty[m.globals[i + 1]] = 1;
            else if (op == spv::OpTypePointer && wc >= 4 && m.globals[i + 1] < cur_bound)
                ptr_sc[m.globals[i + 1]] = m.globals[i + 2];
            else if (op == spv::OpConstantTrue && wc >= 3 && m.globals[i + 2] < cur_bound) {
                c_true = m.globals[i + 2];
                is_const_global[c_true] = 1;
                global_ty[c_true] = m.globals[i + 1];
            } else if (op == spv::OpConstantFalse && wc >= 3 && m.globals[i + 2] < cur_bound) {
                c_false = m.globals[i + 2];
                is_const_global[c_false] = 1;
                global_ty[c_false] = m.globals[i + 1];
            } else if (((op >= spv::OpConstant && op <= OpConstantNull) ||
                        (op >= OpSpecConstantTrue && op <= OpSpecConstantOp)) &&
                       wc >= 3 && m.globals[i + 2] < cur_bound) {
                is_const_global[m.globals[i + 2]] = 1;
                global_ty[m.globals[i + 2]] = m.globals[i + 1];
                if (op == spv::OpConstant && wc == 4 && m.globals[i + 1] < cur_bound && is_u32_ty[m.globals[i + 1]] &&
                    m.globals[i + 3] == uint32_t(spv::ScopeSubgroup))
                    is_scope_sg[m.globals[i + 2]] = 1;
            } else if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < cur_bound) {
                const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2], sc = m.globals[i + 3];
                global_ty[vid] = pty;
                const uint32_t pt = pty < info.ptr_pointee.size() ? info.ptr_pointee[pty] : 0u;
                const bool bb = pt < cur_bound && type_buf_blk[pt];
                if (!var_vol[vid] && !bb &&
                    (sc == spv::PushConstant || sc == spv::UniformConstant ||
                     (sc == spv::Input && var_unif_builtin[vid]) ||
                     ((sc == spv::Uniform || sc == spv::Private) && !var_written[vid])))
                    var_is_immut_sgu[vid] = 1;
            }
            i += wc;
        }

        auto ensure_bool_const = [&](bool val) -> uint32_t {
            uint32_t& slot = val ? c_true : c_false;
            if (slot)
                return slot;
            if (!t_bool)
                return 0u;
            slot = m.id();
            spv::Module::put(m.globals, val ? spv::OpConstantTrue : spv::OpConstantFalse, {t_bool, slot});
            return slot;
        };

        // Inter-procedural summary of functions that may terminate/kill/demote an invocation.
        const std::vector<FnSpan> funcs = collect_spv_funcs(m.code);
        std::vector<uint8_t> fn_defined(cur_bound, 0), fn_may_term(cur_bound, 0);
        std::vector<std::pair<uint32_t, uint32_t>> call_edges;
        for (const FnSpan& fn : funcs) {
            uint32_t fid = 0;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpFunction && wc >= 3 && m.code[i + 2] < cur_bound) {
                    fid = m.code[i + 2];
                    fn_defined[fid] = 1;
                } else if (fid) {
                    if (op == kOpKill || op == kOpTerminateInvocation || op == OpDemoteToHelperInvocation)
                        fn_may_term[fid] = 1;
                    else if (op == spv::OpFunctionCall && wc >= 4) {
                        const uint32_t callee = m.code[i + 3];
                        if (callee >= cur_bound)
                            fn_may_term[fid] = 1;
                        else
                            call_edges.push_back({fid, callee});
                    }
                }
                i += wc;
            }
        }
        for (bool ch = true; ch;) {
            ch = false;
            for (const auto& [caller, callee] : call_edges) {
                if (!fn_may_term[caller] && (!fn_defined[callee] || fn_may_term[callee])) {
                    fn_may_term[caller] = 1;
                    ch = true;
                }
            }
        }

        std::vector<int32_t> blk_of(cur_bound, -1);
        std::vector<uint32_t> rebuilt;
        size_t emitted_up_to = 0;
        bool mod_changed = false;
        std::vector<uint8_t> dropped_ids(cur_bound, 0);

        for (const FnSpan& fn : funcs) {
            std::vector<BlockSpan> bspans;
            std::vector<uint32_t> flbls;
            bool fn_has_target = false;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpLabel && wc >= 2) {
                    if (!bspans.empty())
                        bspans.back().end = i;
                    const uint32_t lbl = m.code[i + 1];
                    if (lbl < cur_bound) {
                        blk_of[lbl] = int32_t(bspans.size());
                        flbls.push_back(lbl);
                    }
                    bspans.push_back({i, fn.end});
                } else if (op == spv::OpFunctionEnd && !bspans.empty()) {
                    bspans.back().end = i;
                } else if (op == kOpQuadAnyKHR || op == kOpQuadAllKHR || op == spv::OpGroupNonUniformQuadBroadcast ||
                           op == spv::OpGroupNonUniformQuadSwap || op == OpGroupNonUniformAny ||
                           op == OpGroupNonUniformAll || op == OpGroupNonUniformBallot ||
                           op == OpGroupNonUniformBroadcastFirst) {
                    fn_has_target = true;
                }
                i += wc;
            }
            const size_t nb = bspans.size();
            if (!fn_has_target || nb == 0) {
                for (uint32_t l : flbls)
                    blk_of[l] = -1;
                continue;
            }

            struct Iw {
                std::vector<uint32_t> w;
                bool dead = false;
                uint16_t op() const { return uint16_t(w[0] & 0xffff); }
                uint32_t wc() const { return uint32_t(w.size()); }
            };
            std::vector<std::vector<Iw>> binsts(nb);
            std::vector<uint32_t> blbl(nb, 0);
            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            std::vector<int32_t> sel_merge(nb, -1), loop_merge(nb, -1);
            std::vector<uint8_t> is_loop_cont(nb, 0);
            std::vector<uint32_t> br_cond(nb, 0), sw_sel(nb, 0);
            std::vector<int32_t> br_t(nb, -1), br_f(nb, -1);
            std::vector<uint8_t> blk_term_op_exits(nb, 0);
            std::vector<uint8_t> blk_has_kill(nb, 0);
            std::vector<uint16_t> def_op(cur_bound, 0);
            std::vector<uint32_t> def_a0(cur_bound, 0), def_a1(cur_bound, 0);
            std::vector<uint32_t> local_ty = global_ty;

            for (size_t b = 0; b < nb; b++) {
                for (size_t i = bspans[b].start; i < bspans[b].end;) {
                    const uint32_t wc = m.code[i] >> 16;
                    const uint16_t op = uint16_t(m.code[i] & 0xffff);
                    if (!wc || i + wc > bspans[b].end)
                        break;
                    binsts[b].push_back(
                        {std::vector<uint32_t>(m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc)),
                         false});
                    const uint32_t* w = &m.code[i];
                    if (op == spv::OpLabel && wc >= 2)
                        blbl[b] = w[1];
                    else if (op == spv::OpSelectionMerge && wc >= 2 && w[1] < cur_bound && blk_of[w[1]] >= 0)
                        sel_merge[b] = blk_of[w[1]];
                    else if (op == spv::OpLoopMerge && wc >= 3 && w[1] < cur_bound && blk_of[w[1]] >= 0) {
                        loop_merge[b] = blk_of[w[1]];
                        if (w[2] < cur_bound && blk_of[w[2]] >= 0)
                            is_loop_cont[size_t(blk_of[w[2]])] = 1;
                    } else if (op == spv::OpBranchConditional && wc >= 4) {
                        br_cond[b] = w[1];
                        if (w[2] < cur_bound)
                            br_t[b] = blk_of[w[2]];
                        if (w[3] < cur_bound)
                            br_f[b] = blk_of[w[3]];
                    } else if (op == spv::OpSwitch && wc >= 3) {
                        sw_sel[b] = w[1];
                    } else if (op == kOpKill || op == kOpTerminateInvocation || op == OpDemoteToHelperInvocation ||
                               (op == spv::OpFunctionCall && wc >= 4 && (w[3] >= cur_bound || fn_may_term[w[3]]))) {
                        blk_has_kill[b] = 1;
                    }
                    if (op == spv::OpReturn || op == spv::OpReturnValue || op == spv::OpUnreachable || op == kOpKill ||
                        op == kOpTerminateInvocation)
                        blk_term_op_exits[b] = 1;
                    if (has_result_id(op) && wc >= 3 && w[2] < cur_bound) {
                        local_ty[w[2]] = w[1];
                        def_op[w[2]] = op;
                        if (wc >= 4)
                            def_a0[w[2]] = w[3];
                        if (wc >= 5)
                            def_a1[w[2]] = w[4];
                    }
                    i += wc;
                }
                if (!binsts[b].empty()) {
                    const Iw& tm = binsts[b].back();
                    for_each_term_target(tm.w.data(), tm.wc(), info.id_type, info.int_ty_words, [&](uint32_t l) {
                        if (l < cur_bound && blk_of[l] >= 0) {
                            const uint32_t t = uint32_t(blk_of[l]);
                            if (std::find(succ[b].begin(), succ[b].end(), t) == succ[b].end()) {
                                succ[b].push_back(t);
                                pred[t].push_back(uint32_t(b));
                            }
                        }
                    });
                }
            }

            const SpvDomTree dom = build_dom_tree(nb, succ, pred);

            // Build reachable predecessor lists (ignores unreachable continue blocks of single-iteration break-scope
            // OpLoopMerge constructs, so their headers have a single reachable predecessor).
            std::vector<std::vector<uint32_t>> rpred(nb);
            for (uint32_t b : dom.order)
                for (uint32_t s : succ[b])
                    rpred[s].push_back(b);

            // Precompute unconditional SESE constructs (every active lane at `b` unconditionally reconverges at `mg`
            // with zero kills/demotes/returns/escapes). Inside an outer region (hdr -> outer_mg), an inner
            // unconditional SESE construct `u -> m_u` (where `u != hdr` and `u` does not dominate `outer_mg`) behaves
            // as a single edge `u -> m_u` for escape and merge-predecessor uniformity analysis, so internal divergent
            // diamonds do not falsely poison outer uniform-controlled merges.
            std::vector<uint8_t> sese_uncond_sel(nb, 0), sese_uncond_loop(nb, 0);
            std::vector<uint32_t> reg_vis(nb, 0);
            uint32_t reg_epoch = 0;
            std::vector<uint32_t> reg_nodes;
            {
                auto check_uncond_sese = [&](uint32_t b, int32_t mg) -> bool {
                    if (mg < 0 || !dom.dominates(int32_t(b), mg))
                        return false;
                    ++reg_epoch;
                    reg_nodes.clear();
                    for (uint32_t s : succ[b]) {
                        if (int32_t(s) == mg)
                            continue;
                        if (!dom.dominates(int32_t(b), int32_t(s)))
                            return false;
                        if (reg_vis[s] != reg_epoch) {
                            reg_vis[s] = reg_epoch;
                            reg_nodes.push_back(s);
                        }
                    }
                    for (size_t qi = 0; qi < reg_nodes.size(); qi++) {
                        const uint32_t u = reg_nodes[qi];
                        if (blk_has_kill[u] || blk_term_op_exits[u] || !dom.dominates(int32_t(b), int32_t(u)))
                            return false;
                        for (uint32_t s : succ[u]) {
                            if (int32_t(s) == mg)
                                continue;
                            if (!dom.dominates(int32_t(b), int32_t(s)))
                                return false;
                            if (reg_vis[s] != reg_epoch) {
                                reg_vis[s] = reg_epoch;
                                reg_nodes.push_back(s);
                            }
                        }
                    }
                    return true;
                };
                for (uint32_t b : dom.order) {
                    if (sel_merge[b] >= 0 && check_uncond_sese(b, sel_merge[b]))
                        sese_uncond_sel[b] = 1;
                    if (loop_merge[b] >= 0 && check_uncond_sese(b, loop_merge[b]))
                        sese_uncond_loop[b] = 1;
                }
            }

            // Region uniformity analyzer for a selection/loop header `hdr` with merge `mg`:
            // - Returns true for reconvergence (`check_phi_preds == false`) iff no block in the region kills/demotes,
            //   and every branch/switch in the region that can reach BOTH an exit outside dom(hdr) AND `mg` is in
            //   `unif`. (In particular, if no block can escape, reconvergence holds unconditionally even for empty
            //   `unif`.)
            // - When `check_phi_preds == true`, also checks that `mg` is acyclic and every branch/switch in the region
            //   that can reach >= 2 distinct reachable predecessors of `mg` is in `unif`, proving all lanes in the same
            //   quad/subgroup arriving at `mg` enter from the exact same predecessor edge.
            std::vector<uint8_t> can_esc(nb, 0), can_mg(nb, 0);
            std::vector<int32_t> pred_st(nb, -1); // -1: none, >=0: unique pred of mg, -2: multiple distinct preds
            auto region_uniform_ok = [&](uint32_t hdr, uint32_t mg, const std::vector<uint8_t>* unif,
                                         bool check_phi_preds) -> bool {
                if (!dom.dominates(int32_t(hdr), int32_t(mg)))
                    return false;
                if (check_phi_preds) {
                    if (rpred[mg].size() < 2 || dom.idom[mg] != int32_t(hdr))
                        return false;
                    for (uint32_t p : rpred[mg])
                        if (dom.rpo_num[p] < 0 || dom.rpo_num[p] >= dom.rpo_num[mg])
                            return false;
                }
                // Helper: if `u != hdr` is an inner unconditional SESE construct whose merge `m_u != mg` does not
                // contain `mg`, collapse `u`'s successors to `{m_u}`!
                auto inner_sese_jump = [&](uint32_t u) -> int32_t {
                    if (u == hdr || dom.dominates(int32_t(u), int32_t(mg)))
                        return -1;
                    if (sese_uncond_sel[u] && sel_merge[u] >= 0 && uint32_t(sel_merge[u]) != mg)
                        return sel_merge[u];
                    if (sese_uncond_loop[u] && loop_merge[u] >= 0 && uint32_t(loop_merge[u]) != mg)
                        return loop_merge[u];
                    return -1;
                };
                ++reg_epoch;
                reg_nodes.clear();
                reg_vis[hdr] = reg_epoch;
                reg_nodes.push_back(hdr);
                for (size_t qi = 0; qi < reg_nodes.size(); qi++) {
                    const uint32_t u = reg_nodes[qi];
                    if (u != hdr && blk_has_kill[u])
                        return false;
                    const int32_t sj = inner_sese_jump(u);
                    if (sj >= 0) {
                        const uint32_t s = uint32_t(sj);
                        if (dom.dominates(int32_t(hdr), int32_t(s)) && reg_vis[s] != reg_epoch) {
                            reg_vis[s] = reg_epoch;
                            reg_nodes.push_back(s);
                        }
                        continue;
                    }
                    for (uint32_t s : succ[u]) {
                        if (s == mg)
                            continue;
                        if (dom.dominates(int32_t(hdr), int32_t(s)) && reg_vis[s] != reg_epoch) {
                            reg_vis[s] = reg_epoch;
                            reg_nodes.push_back(s);
                        }
                    }
                }
                for (uint32_t u : reg_nodes) {
                    can_esc[u] = blk_term_op_exits[u] ? 1u : 0u;
                    can_mg[u] = 0u;
                    pred_st[u] = -1;
                    if (inner_sese_jump(u) >= 0)
                        continue;
                    for (uint32_t s : succ[u]) {
                        if (s == mg) {
                            can_mg[u] = 1u;
                            pred_st[u] = int32_t(u);
                        } else if (!dom.dominates(int32_t(hdr), int32_t(s))) {
                            can_esc[u] = 1u;
                        }
                    }
                }
                for (bool ch = true; ch;) {
                    ch = false;
                    for (size_t ri = reg_nodes.size(); ri-- > 0;) {
                        const uint32_t u = reg_nodes[ri];
                        auto pull = [&](uint32_t s) {
                            if (s == mg || reg_vis[s] != reg_epoch)
                                return;
                            if (can_esc[s] && !can_esc[u]) {
                                can_esc[u] = 1u;
                                ch = true;
                            }
                            if (can_mg[s] && !can_mg[u]) {
                                can_mg[u] = 1u;
                                ch = true;
                            }
                            if (check_phi_preds && pred_st[s] != -1) {
                                const int32_t ns = (pred_st[u] == -1 || pred_st[u] == pred_st[s]) ? pred_st[s] : -2;
                                if (ns != pred_st[u]) {
                                    pred_st[u] = ns;
                                    ch = true;
                                }
                            }
                        };
                        const int32_t sj = inner_sese_jump(u);
                        if (sj >= 0) {
                            pull(uint32_t(sj));
                        } else {
                            for (uint32_t s : succ[u])
                                pull(s);
                        }
                    }
                }
                auto cond_uniform = [&](uint32_t u) -> bool {
                    if (!unif)
                        return false;
                    if (br_cond[u])
                        return br_cond[u] < cur_bound && (*unif)[br_cond[u]] != 0;
                    if (sw_sel[u])
                        return sw_sel[u] < cur_bound && (*unif)[sw_sel[u]] != 0;
                    return false;
                };
                for (uint32_t u : reg_nodes) {
                    if (inner_sese_jump(u) >= 0 || succ[u].size() < 2)
                        continue;
                    if (can_esc[u] && can_mg[u] && !cond_uniform(u))
                        return false;
                    if (check_phi_preds && pred_st[u] == -2 && !cond_uniform(u))
                        return false;
                }
                return true;
            };

            // Conservative subgroup-uniform (`is_sgu`) and quad-uniform (`is_qu`) SSA classification in RPO.
            std::vector<uint8_t> is_sgu(cur_bound, 0), is_qu(cur_bound, 0);
            for (uint32_t id = 1; id < cur_bound; id++) {
                if (is_const_global[id] || var_is_immut_sgu[id])
                    is_sgu[id] = is_qu[id] = 1;
            }
            if (glsl_ext_id && glsl_ext_id < cur_bound)
                is_sgu[glsl_ext_id] = is_qu[glsl_ext_id] = 1;

            std::vector<uint32_t> local_root_var(cur_bound, 0);
            for (uint32_t id = 1; id < cur_bound; id++) {
                if (id < info.root_var.size() && info.root_var[id])
                    local_root_var[id] = info.root_var[id];
                else if (var_is_immut_sgu[id])
                    local_root_var[id] = id;
            }
            for (uint32_t b : dom.order) {
                const int32_t idb = dom.idom[b];
                const bool is_merge_of_idb =
                    (idb >= 0 && uint32_t(idb) != b &&
                     (sel_merge[size_t(idb)] == int32_t(b) || loop_merge[size_t(idb)] == int32_t(b)));
                const bool phi_qu_ctrl =
                    (is_merge_of_idb && region_uniform_ok(uint32_t(idb), b, &is_qu, /*check_phi_preds=*/true));
                const bool phi_sgu_ctrl =
                    (phi_qu_ctrl && region_uniform_ok(uint32_t(idb), b, &is_sgu, /*check_phi_preds=*/true));
                for (const Iw& iw : binsts[b]) {
                    const uint16_t op = iw.op();
                    const uint32_t wc = iw.wc();
                    if (!has_result_id(op) || wc < 3)
                        continue;
                    const uint32_t rid = iw.w[2];
                    if (rid >= cur_bound)
                        continue;
                    if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain) && wc >= 4 && iw.w[3] < cur_bound)
                        local_root_var[rid] = local_root_var[iw.w[3]];
                    if (info.deco_bits[rid] & 2u) // any non-NoContraction decoration (e.g. NonUniform)
                        continue;
                    if (op == spv::OpUndef)
                        continue;
                    if (op == spv::OpPhi) {
                        if (phi_qu_ctrl) {
                            bool all_s = phi_sgu_ctrl, all_q = true, any_non_undef = false;
                            for (uint32_t k = 3; k + 1 < wc; k += 2) {
                                const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                                if (pl < cur_bound && blk_of[pl] >= 0 && dom.rpo_num[size_t(blk_of[pl])] < 0)
                                    continue;
                                if (v < cur_bound && def_op[v] == spv::OpUndef)
                                    continue; // OpUndef refines to any uniform value on this uniform-selected edge
                                any_non_undef = true;
                                if (v >= cur_bound || !is_sgu[v])
                                    all_s = false;
                                if (v >= cur_bound || !is_qu[v])
                                    all_q = false;
                            }
                            if (any_non_undef) {
                                if (all_s)
                                    is_sgu[rid] = is_qu[rid] = 1;
                                else if (all_q)
                                    is_qu[rid] = 1;
                            }
                        }
                        continue;
                    }
                    if (op == spv::OpLoad && wc >= 4) {
                        const uint32_t ptr = iw.w[3];
                        const bool bad_mem = wc >= 5 && (iw.w[4] & (MemVolatile | kMemMakePtrVisible)) != 0u;
                        const uint32_t rv = ptr < cur_bound ? local_root_var[ptr] : 0u;
                        const uint32_t pty = ptr < cur_bound ? local_ty[ptr] : 0u;
                        const uint32_t sc = pty < cur_bound ? ptr_sc[pty] : ~0u;
                        const bool shared_non_vol =
                            (sc == spv::PhysicalStorageBuffer || sc == spv::StorageBuffer || sc == spv::Workgroup) &&
                            (rv == 0u || (rv < cur_bound && !var_vol[rv]));
                        if (!bad_mem && ptr < cur_bound &&
                            ((rv < cur_bound && var_is_immut_sgu[rv]) || shared_non_vol)) {
                            if (is_sgu[ptr])
                                is_sgu[rid] = is_qu[rid] = 1;
                            else if (is_qu[ptr])
                                is_qu[rid] = 1;
                        }
                    } else if ((op == OpGroupNonUniformAll || op == OpGroupNonUniformAny ||
                                op == OpGroupNonUniformAllEqual || op == OpGroupNonUniformBroadcastFirst ||
                                op == OpGroupNonUniformBallot) &&
                               wc >= 4 && iw.w[3] < cur_bound && is_scope_sg[iw.w[3]]) {
                        is_sgu[rid] = is_qu[rid] = 1;
                    } else if (op == kOpQuadAnyKHR || op == kOpQuadAllKHR) {
                        is_qu[rid] = 1;
                    } else if (op == spv::OpGroupNonUniformQuadBroadcast && wc >= 6 && iw.w[3] < cur_bound &&
                               is_scope_sg[iw.w[3]] && iw.w[5] < cur_bound && is_qu[iw.w[5]]) {
                        is_qu[rid] = 1;
                    } else if (is_pure_op(op, iw.w.data(), wc, glsl_ext_id)) {
                        bool all_sgu = true, all_qu = true;
                        for_each_id_operand(op, wc, [&](uint32_t k) {
                            const uint32_t a = iw.w[k];
                            if (a >= cur_bound || !is_sgu[a])
                                all_sgu = false;
                            if (a >= cur_bound || !is_qu[a])
                                all_qu = false;
                        });
                        if (all_sgu)
                            is_sgu[rid] = is_qu[rid] = 1;
                        else if (all_qu)
                            is_qu[rid] = 1;
                    }
                }
            }

            // Precompute reconvergence safety at selection & loop merges (both unconditional SESE and uniform-escape
            // SESE).
            std::vector<uint8_t> sel_qu_safe(nb, 0), sel_sgu_safe(nb, 0);
            std::vector<uint8_t> loop_qu_safe(nb, 0), loop_sgu_safe(nb, 0);
            for (uint32_t b : dom.order) {
                if (sel_merge[b] >= 0) {
                    const uint32_t mg = uint32_t(sel_merge[b]);
                    if (region_uniform_ok(b, mg, nullptr, false)) {
                        sel_qu_safe[b] = sel_sgu_safe[b] = 1;
                    } else {
                        if (region_uniform_ok(b, mg, &is_qu, false))
                            sel_qu_safe[b] = 1;
                        if (region_uniform_ok(b, mg, &is_sgu, false))
                            sel_sgu_safe[b] = 1;
                    }
                }
                if (loop_merge[b] >= 0) {
                    const uint32_t mg = uint32_t(loop_merge[b]);
                    if (region_uniform_ok(b, mg, nullptr, false)) {
                        loop_qu_safe[b] = loop_sgu_safe[b] = 1;
                    } else {
                        if (region_uniform_ok(b, mg, &is_qu, false))
                            loop_qu_safe[b] = 1;
                        if (region_uniform_ok(b, mg, &is_sgu, false))
                            loop_sgu_safe[b] = 1;
                    }
                }
            }

            std::vector<uint32_t> rep(cur_bound, 0);
            auto resolve = [&](uint32_t id) -> uint32_t {
                while (id < cur_bound && rep[id])
                    id = rep[id];
                return id;
            };
            auto b1_implies = [&](auto&& self, uint32_t sub, uint32_t sup, int depth) -> bool {
                sub = resolve(sub);
                sup = resolve(sup);
                if (sub == sup)
                    return true;
                if (depth >= 4 || sub >= cur_bound || (info.deco_bits[sub] & 2u))
                    return false;
                if (def_op[sub] == spv::OpLogicalAnd)
                    return self(self, def_a0[sub], sup, depth + 1) || self(self, def_a1[sub], sup, depth + 1);
                return false;
            };

            struct ConvState {
                std::vector<std::pair<uint32_t, uint32_t>> qany;                    // (pred, rid)
                std::vector<std::pair<uint32_t, uint32_t>> qall;                    // (pred, rid)
                std::vector<std::pair<uint64_t, std::pair<uint32_t, int32_t>>> qop; // key -> (rid, def_rpo)
                std::vector<uint32_t> q_true, q_false;           // known QuadAny true/false predicates
                std::vector<std::pair<uint32_t, uint32_t>> sany; // (pred, rid)
                std::vector<std::pair<uint32_t, uint32_t>> sall; // (pred, rid)
                std::vector<std::pair<uint64_t, uint32_t>> sop;  // ((op<<32)|arg -> rid)
                std::vector<uint32_t> s_true, s_false;           // known SubgroupAny true/false predicates
                std::vector<uint32_t> lane_t, lane_f;            // per-lane known true/false across dom tree
                void clear_quad() {
                    qany.clear();
                    qall.clear();
                    qop.clear();
                    q_true.clear();
                    q_false.clear();
                }
                void clear_sg() {
                    sany.clear();
                    sall.clear();
                    sop.clear();
                    s_true.clear();
                    s_false.clear();
                }
            };

            bool fn_changed = false;
            // Explicit-stack DFS over dominator tree (safe on 3k+ block shaders).
            struct Frame {
                uint32_t b;
                size_t next_kid;
                ConvState st;
            };
            auto find_pair = [](const auto& vec, auto key) -> uint32_t {
                for (const auto& [k, v] : vec)
                    if (k == key)
                        return v;
                return 0u;
            };
            auto has_elem = [](const std::vector<uint32_t>& vec, uint32_t x) -> bool {
                return std::find(vec.begin(), vec.end(), x) != vec.end();
            };
            auto add_unique = [&](std::vector<uint32_t>& vec, uint32_t x) {
                if (x && !has_elem(vec, x))
                    vec.push_back(x);
            };
            auto add_lane_true = [&](auto&& self, ConvState& st, uint32_t p, int depth) -> void {
                p = resolve(p);
                if (!p || depth >= 4 || p >= cur_bound)
                    return;
                add_unique(st.lane_t, p);
                if (info.deco_bits[p] == 0u && def_op[p] == spv::OpLogicalNot)
                    add_unique(st.lane_f, resolve(def_a0[p]));
                else if (info.deco_bits[p] == 0u && def_op[p] == spv::OpLogicalAnd) {
                    self(self, st, def_a0[p], depth + 1);
                    self(self, st, def_a1[p], depth + 1);
                }
            };
            auto add_lane_false = [&](auto&& self, ConvState& st, uint32_t p, int depth) -> void {
                p = resolve(p);
                if (!p || depth >= 4 || p >= cur_bound)
                    return;
                add_unique(st.lane_f, p);
                if (info.deco_bits[p] == 0u && def_op[p] == spv::OpLogicalNot)
                    add_unique(st.lane_t, resolve(def_a0[p]));
                else if (info.deco_bits[p] == 0u && def_op[p] == spv::OpLogicalOr) {
                    self(self, st, def_a0[p], depth + 1);
                    self(self, st, def_a1[p], depth + 1);
                }
            };

            auto process_blk = [&](uint32_t b, ConvState& st) {
                std::vector<std::pair<std::vector<uint32_t>, uint32_t>> seen_phis;
                for (Iw& iw : binsts[b]) {
                    if (iw.dead)
                        continue;
                    const uint16_t op = iw.op();
                    const uint32_t wc = iw.wc();
                    // Rewrite operands through rep.
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t a = iw.w[k];
                        const uint32_t ra = resolve(a);
                        if (ra != a) {
                            iw.w[k] = ra;
                            fn_changed = true;
                        }
                    });
                    if (op == spv::OpBranchConditional && wc >= 4) {
                        const uint32_t c = iw.w[1];
                        if (has_elem(st.lane_t, c)) {
                            if (const uint32_t ct = ensure_bool_const(true)) {
                                iw.w[1] = ct;
                                fn_changed = true;
                            }
                        } else if (has_elem(st.lane_f, c)) {
                            if (const uint32_t cf = ensure_bool_const(false)) {
                                iw.w[1] = cf;
                                fn_changed = true;
                            }
                        }
                        continue;
                    }
                    if (op == kOpKill || op == kOpTerminateInvocation || op == OpDemoteToHelperInvocation ||
                        (op == spv::OpFunctionCall && wc >= 4 && (iw.w[3] >= cur_bound || fn_may_term[iw.w[3]]))) {
                        st.clear_quad();
                        st.clear_sg();
                        continue;
                    }
                    if (!has_result_id(op) || wc < 3)
                        continue;
                    const uint32_t rid = iw.w[2];
                    if (rid >= cur_bound || info.deco_bits[rid] != 0u)
                        continue;

                    auto replace_with = [&](uint32_t target) {
                        if (!target || target == rid)
                            return;
                        rep[rid] = target;
                        iw.dead = true;
                        dropped_ids[rid] = 1;
                        fn_changed = true;
                    };

                    if (op == spv::OpPhi) {
                        // CSE identical OpPhis in the same block (e.g. duplicate quad-uniform EXEC phis).
                        std::vector<std::pair<uint32_t, uint32_t>> pairs;
                        for (uint32_t k = 3; k + 1 < wc; k += 2)
                            pairs.push_back({iw.w[k + 1], iw.w[k]});
                        std::sort(pairs.begin(), pairs.end());
                        std::vector<uint32_t> key;
                        key.reserve(1 + pairs.size() * 2);
                        key.push_back(iw.w[1]);
                        for (const auto& [lbl, val] : pairs) {
                            key.push_back(lbl);
                            key.push_back(val);
                        }
                        uint32_t prev = 0;
                        for (const auto& [pk, pid] : seen_phis) {
                            if (pk == key) {
                                prev = pid;
                                break;
                            }
                        }
                        if (prev) {
                            replace_with(prev);
                            continue;
                        }
                        seen_phis.push_back({std::move(key), rid});
                    } else if (op == kOpQuadAnyKHR && wc == 4) {
                        const uint32_t p = iw.w[3];
                        if (has_elem(st.lane_t, p)) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        if (has_elem(st.lane_f, p)) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (p == c_true || p == c_false || (p < cur_bound && is_qu[p])) {
                            replace_with(p);
                            continue;
                        }
                        bool known_t = false, known_f = false;
                        for (uint32_t q : st.q_true)
                            if (b1_implies(b1_implies, q, p, 0)) {
                                known_t = true;
                                break;
                            }
                        if (known_t) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        for (uint32_t q : st.q_false)
                            if (b1_implies(b1_implies, p, q, 0)) {
                                known_f = true;
                                break;
                            }
                        if (!known_f)
                            for (uint32_t q : st.s_false)
                                if (b1_implies(b1_implies, p, q, 0)) {
                                    known_f = true;
                                    break;
                                }
                        if (known_f) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (const uint32_t prev = find_pair(st.qany, p)) {
                            replace_with(prev);
                            continue;
                        }
                        st.qany.push_back({p, rid});
                    } else if (op == kOpQuadAllKHR && wc == 4) {
                        const uint32_t p = iw.w[3];
                        if (has_elem(st.lane_t, p)) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        if (has_elem(st.lane_f, p)) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (p == c_true || p == c_false || (p < cur_bound && is_qu[p])) {
                            replace_with(p);
                            continue;
                        }
                        if (const uint32_t prev = find_pair(st.qall, p)) {
                            replace_with(prev);
                            continue;
                        }
                        st.qall.push_back({p, rid});
                    } else if ((op == spv::OpGroupNonUniformQuadBroadcast || op == spv::OpGroupNonUniformQuadSwap) &&
                               wc == 6 && iw.w[3] < cur_bound && is_scope_sg[iw.w[3]]) {
                        const uint32_t val = iw.w[4];
                        if (val < cur_bound && is_const_global[val]) {
                            replace_with(val);
                            continue;
                        }
                        const uint64_t key = (uint64_t(op == spv::OpGroupNonUniformQuadSwap ? 1u : 0u) << 62) |
                                             (uint64_t(val) << 31) | uint64_t(iw.w[5]);
                        // Keep QuadBroadcast/QuadSwap CSE strictly block-local so we never stretch 32-bit live ranges.
                        uint32_t prev = 0;
                        for (auto& [k, pr] : st.qop) {
                            if (k == key) {
                                if (dom.rpo_num[b] == pr.second)
                                    prev = pr.first;
                                else
                                    pr = {rid, dom.rpo_num[b]};
                                break;
                            }
                        }
                        if (prev) {
                            replace_with(prev);
                            continue;
                        }
                        bool found = false;
                        for (const auto& [k, _] : st.qop)
                            if (k == key) {
                                found = true;
                                break;
                            }
                        if (!found)
                            st.qop.push_back({key, {rid, dom.rpo_num[b]}});
                    } else if (op == OpGroupNonUniformAny && wc == 5 && iw.w[3] < cur_bound && is_scope_sg[iw.w[3]]) {
                        const uint32_t p = iw.w[4];
                        if (has_elem(st.lane_t, p)) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        if (has_elem(st.lane_f, p)) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (p == c_true || p == c_false || (p < cur_bound && is_sgu[p])) {
                            replace_with(p);
                            continue;
                        }
                        bool known_t = false, known_f = false;
                        for (uint32_t q : st.s_true)
                            if (b1_implies(b1_implies, q, p, 0)) {
                                known_t = true;
                                break;
                            }
                        if (known_t) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        for (uint32_t q : st.s_false)
                            if (b1_implies(b1_implies, p, q, 0)) {
                                known_f = true;
                                break;
                            }
                        if (known_f) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (const uint32_t prev = find_pair(st.sany, p)) {
                            replace_with(prev);
                            continue;
                        }
                        st.sany.push_back({p, rid});
                    } else if (op == OpGroupNonUniformAll && wc == 5 && iw.w[3] < cur_bound && is_scope_sg[iw.w[3]]) {
                        const uint32_t p = iw.w[4];
                        if (has_elem(st.lane_t, p)) {
                            replace_with(ensure_bool_const(true));
                            continue;
                        }
                        if (has_elem(st.lane_f, p)) {
                            replace_with(ensure_bool_const(false));
                            continue;
                        }
                        if (p == c_true || p == c_false || (p < cur_bound && is_sgu[p])) {
                            replace_with(p);
                            continue;
                        }
                        if (const uint32_t prev = find_pair(st.sall, p)) {
                            replace_with(prev);
                            continue;
                        }
                        st.sall.push_back({p, rid});
                    } else if ((op == OpGroupNonUniformBallot || op == OpGroupNonUniformBroadcastFirst) && wc == 5 &&
                               iw.w[3] < cur_bound && is_scope_sg[iw.w[3]]) {
                        const uint32_t arg = iw.w[4];
                        if (op == OpGroupNonUniformBroadcastFirst && arg < cur_bound && is_sgu[arg]) {
                            replace_with(arg);
                            continue;
                        }
                        const uint64_t key = (uint64_t(op) << 32) | uint64_t(arg);
                        if (const uint32_t prev = find_pair(st.sop, key)) {
                            replace_with(prev);
                            continue;
                        }
                        st.sop.push_back({key, rid});
                    } else if (op == spv::OpLogicalNot && wc == 4) {
                        const uint32_t a = iw.w[3];
                        if ((c_true && a == c_true) || has_elem(st.lane_t, a))
                            replace_with(ensure_bool_const(false));
                        else if ((c_false && a == c_false) || has_elem(st.lane_f, a))
                            replace_with(ensure_bool_const(true));
                    } else if (op == spv::OpLogicalAnd && wc == 5) {
                        const uint32_t a = iw.w[3], x = iw.w[4];
                        if ((c_false && (a == c_false || x == c_false)) || has_elem(st.lane_f, a) ||
                            has_elem(st.lane_f, x))
                            replace_with(ensure_bool_const(false));
                        else if ((c_true && a == c_true) || has_elem(st.lane_t, a))
                            replace_with(x);
                        else if ((c_true && x == c_true) || has_elem(st.lane_t, x))
                            replace_with(a);
                        else if (a == x)
                            replace_with(a);
                    } else if (op == spv::OpLogicalOr && wc == 5) {
                        const uint32_t a = iw.w[3], x = iw.w[4];
                        if ((c_true && (a == c_true || x == c_true)) || has_elem(st.lane_t, a) ||
                            has_elem(st.lane_t, x))
                            replace_with(ensure_bool_const(true));
                        else if ((c_false && a == c_false) || has_elem(st.lane_f, a))
                            replace_with(x);
                        else if ((c_false && x == c_false) || has_elem(st.lane_f, x))
                            replace_with(a);
                        else if (a == x)
                            replace_with(a);
                    } else if (op == spv::OpSelect && wc == 6) {
                        const uint32_t c = iw.w[3], tv = iw.w[4], fv = iw.w[5];
                        if ((c_true && c == c_true) || has_elem(st.lane_t, c))
                            replace_with(tv);
                        else if ((c_false && c == c_false) || has_elem(st.lane_f, c))
                            replace_with(fv);
                        else if (tv == fv)
                            replace_with(tv);
                    }
                }
            };

            std::vector<Frame> stk;
            stk.reserve(nb);
            {
                ConvState st0;
                process_blk(0, st0);
                stk.push_back({0u, 0u, std::move(st0)});
            }
            while (!stk.empty()) {
                Frame& f = stk.back();
                if (f.next_kid < dom.dom_kids[f.b].size()) {
                    const uint32_t ch = dom.dom_kids[f.b][f.next_kid++];
                    ConvState cst = f.st;
                    if (rpred[ch].size() == 1 && rpred[ch][0] == f.b) {
                        const uint32_t bc = br_cond[f.b] ? resolve(br_cond[f.b]) : 0u;
                        const uint32_t sw = sw_sel[f.b] ? resolve(sw_sel[f.b]) : 0u;
                        if (bc) {
                            const bool qu_ok = (bc == c_true || bc == c_false || (bc < cur_bound && is_qu[bc]));
                            const bool sg_ok = (bc == c_true || bc == c_false || (bc < cur_bound && is_sgu[bc]));
                            if (!qu_ok)
                                cst.clear_quad();
                            if (!sg_ok)
                                cst.clear_sg();
                            if (br_t[f.b] != br_f[f.b]) {
                                const bool on_t = (int32_t(ch) == br_t[f.b]);
                                if (on_t)
                                    add_lane_true(add_lane_true, cst, bc, 0);
                                else
                                    add_lane_false(add_lane_false, cst, bc, 0);
                                if (qu_ok) {
                                    uint32_t cc = bc;
                                    bool inv = false;
                                    if (cc < cur_bound && def_op[cc] == spv::OpLogicalNot && info.deco_bits[cc] == 0u) {
                                        inv = true;
                                        cc = resolve(def_a0[cc]);
                                    }
                                    const bool is_t = on_t ^ inv;
                                    if (cc < cur_bound && def_op[cc] == kOpQuadAnyKHR && info.deco_bits[cc] == 0u) {
                                        const uint32_t p = resolve(def_a0[cc]);
                                        if (is_t)
                                            add_unique(cst.q_true, p);
                                        else {
                                            add_unique(cst.q_false, p);
                                            add_lane_false(add_lane_false, cst, p, 0);
                                        }
                                    } else if (sg_ok && cc < cur_bound && def_op[cc] == OpGroupNonUniformAny &&
                                               info.deco_bits[cc] == 0u && def_a0[cc] < cur_bound &&
                                               is_scope_sg[def_a0[cc]]) {
                                        const uint32_t p = resolve(def_a1[cc]);
                                        if (is_t)
                                            add_unique(cst.s_true, p);
                                        else {
                                            add_unique(cst.s_false, p);
                                            add_lane_false(add_lane_false, cst, p, 0);
                                        }
                                    }
                                }
                            }
                        } else if (sw) {
                            if (!(sw < cur_bound && is_qu[sw]))
                                cst.clear_quad();
                            if (!(sw < cur_bound && is_sgu[sw]))
                                cst.clear_sg();
                        }
                    } else if (sel_merge[f.b] == int32_t(ch)) {
                        if (!sel_qu_safe[f.b])
                            cst.clear_quad();
                        if (!sel_sgu_safe[f.b])
                            cst.clear_sg();
                    } else if (loop_merge[f.b] == int32_t(ch)) {
                        if (!loop_qu_safe[f.b])
                            cst.clear_quad();
                        if (!loop_sgu_safe[f.b])
                            cst.clear_sg();
                    } else {
                        cst.clear_quad();
                        cst.clear_sg();
                    }
                    process_blk(ch, cst);
                    stk.push_back({ch, 0u, std::move(cst)});
                } else {
                    stk.pop_back();
                }
            }

            // Fold constant-condition OpSelectionMerge + OpBranchConditional into unconditional OpBranch when safe.
            bool cfg_changed = false;
            for (size_t b = 0; b < nb; b++) {
                if (binsts[b].size() < 2)
                    continue;
                Iw& tm = binsts[b].back();
                if (tm.op() != spv::OpBranchConditional || tm.wc() < 4)
                    continue;
                const uint32_t c = resolve(tm.w[1]);
                if (!((c_true && c == c_true) || (c_false && c == c_false)))
                    continue;
                const int32_t live = (c_true && c == c_true) ? br_t[b] : br_f[b];
                if (live < 0)
                    continue;
                if (sel_merge[b] < 0) {
                    if (loop_merge[b] < 0 && !is_loop_cont[b]) {
                        tm.w = {(2u << 16) | spv::OpBranch, blbl[size_t(live)]};
                        cfg_changed = true;
                        fn_changed = true;
                    }
                    continue;
                }
                // Verify previous instruction is OpSelectionMerge targeting sel_merge[b].
                size_t mi = binsts[b].size() - 2;
                while (mi > 0 && binsts[b][mi].dead)
                    mi--;
                if (binsts[b][mi].op() != spv::OpSelectionMerge)
                    continue;
                const int32_t mg = sel_merge[b];
                // Safe to dissolve OpSelectionMerge %mg if live == mg, OR inside the live arm no nested
                // OpSelectionMerge/OpLoopMerge breaks directly out to %mg.
                bool safe = (live == mg);
                if (!safe) {
                    ++reg_epoch;
                    reg_nodes.clear();
                    reg_vis[size_t(live)] = reg_epoch;
                    reg_nodes.push_back(uint32_t(live));
                    safe = true;
                    for (size_t qi = 0; qi < reg_nodes.size() && safe; qi++) {
                        const uint32_t u = reg_nodes[qi];
                        bool has_edge_to_mg = false;
                        for (uint32_t s : succ[u]) {
                            if (int32_t(s) == mg) {
                                has_edge_to_mg = true;
                            } else if (dom.dominates(live, int32_t(s))) {
                                if (reg_vis[s] != reg_epoch) {
                                    reg_vis[s] = reg_epoch;
                                    reg_nodes.push_back(s);
                                }
                            }
                        }
                        if (has_edge_to_mg) {
                            // Ensure u is not enclosed in any active nested selection/loop construct inside dom(live).
                            if (sel_merge[u] >= 0 || loop_merge[u] >= 0) {
                                safe = false;
                            } else {
                                int32_t a = dom.idom[u];
                                while (a >= 0 && a != int32_t(b) && dom.dominates(live, a)) {
                                    if (sel_merge[size_t(a)] >= 0 && !dom.dominates(sel_merge[size_t(a)], int32_t(u))) {
                                        safe = false;
                                        break;
                                    }
                                    if (loop_merge[size_t(a)] >= 0 &&
                                        !dom.dominates(loop_merge[size_t(a)], int32_t(u))) {
                                        safe = false;
                                        break;
                                    }
                                    if (a == live)
                                        break;
                                    a = dom.idom[size_t(a)];
                                }
                            }
                        }
                    }
                }
                if (!safe)
                    continue;
                binsts[b][mi].dead = true;
                tm.w = {(2u << 16) | spv::OpBranch, blbl[size_t(live)]};
                cfg_changed = true;
                fn_changed = true;
            }

            if (cfg_changed) {
                // Recompute reachability from block 0, drop dead blocks, and prune dead OpPhi incoming edges.
                std::vector<std::vector<uint32_t>> nsucc(nb);
                for (size_t b = 0; b < nb; b++) {
                    if (binsts[b].empty())
                        continue;
                    const Iw& tm = binsts[b].back();
                    for_each_term_target(tm.w.data(), tm.wc(), info.id_type, info.int_ty_words, [&](uint32_t l) {
                        if (l < cur_bound && blk_of[l] >= 0) {
                            const uint32_t t = uint32_t(blk_of[l]);
                            if (std::find(nsucc[b].begin(), nsucc[b].end(), t) == nsucc[b].end())
                                nsucc[b].push_back(t);
                        }
                    });
                }
                std::vector<uint8_t> reach(nb, 0);
                std::vector<uint32_t> q{0u};
                reach[0] = 1;
                for (size_t qi = 0; qi < q.size(); qi++) {
                    const uint32_t u = q[qi];
                    for (uint32_t s : nsucc[u])
                        if (!reach[s]) {
                            reach[s] = 1;
                            q.push_back(s);
                        }
                    // Preserve unreachable merge/continue labels still referenced by live OpSelectionMerge/OpLoopMerge.
                    for (const Iw& iw : binsts[u]) {
                        if (iw.dead)
                            continue;
                        if (iw.op() == spv::OpSelectionMerge && iw.wc() >= 2 && iw.w[1] < cur_bound &&
                            blk_of[iw.w[1]] >= 0) {
                            const uint32_t m = uint32_t(blk_of[iw.w[1]]);
                            if (!reach[m]) {
                                reach[m] = 1;
                                q.push_back(m);
                            }
                        } else if (iw.op() == spv::OpLoopMerge && iw.wc() >= 3) {
                            for (uint32_t k : {1u, 2u}) {
                                if (iw.w[k] < cur_bound && blk_of[iw.w[k]] >= 0) {
                                    const uint32_t m = uint32_t(blk_of[iw.w[k]]);
                                    if (!reach[m]) {
                                        reach[m] = 1;
                                        q.push_back(m);
                                    }
                                }
                            }
                        }
                    }
                }
                std::vector<std::unordered_set<uint32_t>> live_pred_lbls(nb);
                for (size_t b = 0; b < nb; b++) {
                    if (!reach[b]) {
                        for (Iw& iw : binsts[b]) {
                            if (!iw.dead && has_result_id(iw.op()) && iw.wc() >= 3 && iw.w[2] < cur_bound)
                                dropped_ids[iw.w[2]] = 1;
                            if (iw.op() == spv::OpLabel && iw.wc() >= 2 && iw.w[1] < cur_bound)
                                dropped_ids[iw.w[1]] = 1;
                            iw.dead = true;
                        }
                    } else {
                        for (uint32_t s : nsucc[b])
                            live_pred_lbls[s].insert(blbl[b]);
                    }
                }
                // Prune dead incoming pairs from OpPhi and simplify single-incoming OpPhis!
                bool phi_simplified = false;
                for (size_t b = 0; b < nb; b++) {
                    if (!reach[b])
                        continue;
                    for (Iw& iw : binsts[b]) {
                        if (iw.dead || iw.op() != spv::OpPhi)
                            continue;
                        std::vector<uint32_t> nw = {0u, iw.w[1], iw.w[2]};
                        for (uint32_t k = 3; k + 1 < iw.wc(); k += 2) {
                            if (live_pred_lbls[b].count(iw.w[k + 1])) {
                                nw.push_back(resolve(iw.w[k]));
                                nw.push_back(iw.w[k + 1]);
                            }
                        }
                        if (nw.size() == 5 && iw.w[2] < cur_bound && info.deco_bits[iw.w[2]] == 0u) {
                            // Single incoming predecessor! Replace OpPhi with its unique value!
                            rep[iw.w[2]] = nw[3];
                            dropped_ids[iw.w[2]] = 1;
                            iw.dead = true;
                            phi_simplified = true;
                        } else if (nw.size() != iw.wc()) {
                            nw[0] = (uint32_t(nw.size()) << 16) | spv::OpPhi;
                            iw.w = std::move(nw);
                        }
                    }
                }
                if (phi_simplified) {
                    for (size_t b = 0; b < nb; b++) {
                        if (!reach[b])
                            continue;
                        for (Iw& iw : binsts[b]) {
                            if (iw.dead)
                                continue;
                            for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) { iw.w[k] = resolve(iw.w[k]); });
                        }
                    }
                }
            }

            if (fn_changed) {
                // Final operand resolve pass in case an earlier instruction referenced a later-simplified Phi
                // (unlikely) or replacement chain.
                for (size_t b = 0; b < nb; b++)
                    for (Iw& iw : binsts[b])
                        if (!iw.dead)
                            for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) { iw.w[k] = resolve(iw.w[k]); });

                mod_changed = true;
                if (rebuilt.empty())
                    rebuilt.reserve(m.code.size());
                rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(emitted_up_to),
                               m.code.begin() + ptrdiff_t(bspans[0].start));
                for (size_t b = 0; b < nb; b++)
                    for (const Iw& iw : binsts[b])
                        if (!iw.dead)
                            rebuilt.insert(rebuilt.end(), iw.w.begin(), iw.w.end());
                rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(bspans.back().end),
                               m.code.begin() + ptrdiff_t(fn.end));
                emitted_up_to = fn.end;
            }
            for (uint32_t l : flbls)
                blk_of[l] = -1;
        }

        if (mod_changed) {
            rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(emitted_up_to), m.code.end());
            m.code = std::move(rebuilt);
            strip_removed_meta(m, dropped_ids);
            info.rebuild_deco_bits(m);
        } else {
            break;
        }
    }
}

} // namespace xlat::ir::spv_opt
