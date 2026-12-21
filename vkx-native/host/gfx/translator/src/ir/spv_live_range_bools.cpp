// Step 8e: Uniform predicate (UP0..UP6) pressure relief over emitted SPIR-V functions
// (rematerializing cheap bit-test bools at remote uses and packing excess long-lived subgroup-uniform bools).
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void pack_and_remat_uniform_bools(spv::Module& m, GvnModuleInfo& info) {
    if (m.code.empty() || m.bound <= 1)
        return;

    constexpr uint32_t kHotSguBoolThr = 6u; // SM120 has 7 uniform predicates (UP0..UP6); >=7 overflows to local mem.
    constexpr uint32_t kTargetSguBool = 4u;
    constexpr uint32_t kMinBfRemoteUses = 24u; // Only add BroadcastFirst barrier for high-fanout packed masks.
    constexpr uint16_t kOpKill = 252;
    constexpr uint16_t kOpTerminateInvocation = 4416;
    constexpr uint16_t kOpQuadAllKHR = 5110;
    constexpr uint16_t kOpQuadAnyKHR = spv::OpGroupNonUniformQuadAnyKHR;
    constexpr uint16_t kOpPtrAccessChain = 67;
    constexpr uint16_t kOpCopyObject = 83;
    constexpr uint16_t kOpUntypedAccessChainKHR = 4420;
    constexpr uint16_t kOpUntypedInBoundsAccessChainKHR = 4421;
    constexpr uint32_t kMemMakePtrVisible = 0x10u;

    const uint32_t cur_b = m.bound;
    const uint32_t glsl_ext_id = info.glsl_ext_id;

    // 1. Scan globals & annotations for types, u32 constants, decorations, and immutable subgroup-uniform vars.
    uint32_t t_bool = 0, t_u32 = 0;
    std::unordered_map<uint32_t, uint32_t> u32_const_intern;
    std::vector<uint8_t> is_u32_const(cur_b, 0);
    std::vector<uint32_t> u32_const_val(cur_b, 0);
    std::vector<uint8_t> is_const_global(cur_b, 0);
    std::vector<uint8_t> deco_any(cur_b, 0);
    std::vector<uint8_t> var_vol(cur_b, 0);
    std::vector<uint8_t> var_written(cur_b, 0);
    std::vector<uint8_t> var_unif_builtin(cur_b, 0);
    std::vector<uint8_t> type_buf_blk(cur_b, 0);
    std::vector<uint32_t> ptr_pointee(cur_b, 0);
    std::vector<uint32_t> ptr_sc(cur_b, ~0u);
    std::vector<uint8_t> int_ty_words(cur_b, 1);
    std::vector<uint32_t> id_ty(cur_b, 0);
    std::vector<uint8_t> var_is_immut_sgu(cur_b, 0);
    std::vector<uint32_t> global_root_var(cur_b, 0);

    for (size_t i = 0; i < m.annots.size();) {
        const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
        if (!wc || i + wc > m.annots.size())
            break;
        if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < cur_b) {
            const uint32_t tgt = m.annots[i + 1], dec = m.annots[i + 2];
            deco_any[tgt] = 1;
            if (dec == DecVolatile || dec == DecCoherent)
                var_vol[tgt] = 1;
            else if (dec == DecBufferBlock)
                type_buf_blk[tgt] = 1;
            else if (dec == spv::DecBuiltIn && wc >= 4) {
                const uint32_t bi = m.annots[i + 3];
                if (bi == 24u || bi == 26u || bi == 36u || bi == 38u || bi == 40u || bi == 4424u || bi == 4425u ||
                    bi == 4426u)
                    var_unif_builtin[tgt] = 1;
            }
        }
        i += wc;
    }

    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpTypeBool && wc >= 2) {
            t_bool = m.globals[i + 1];
        } else if (op == spv::OpTypeInt && wc >= 4 && m.globals[i + 1] < cur_b) {
            const uint32_t tid = m.globals[i + 1];
            int_ty_words[tid] = m.globals[i + 2] > 32u ? 2 : 1;
            if (m.globals[i + 2] == 32u && m.globals[i + 3] == 0u && !t_u32)
                t_u32 = tid;
        } else if (op == spv::OpTypePointer && wc >= 4 && m.globals[i + 1] < cur_b) {
            ptr_sc[m.globals[i + 1]] = m.globals[i + 2];
            ptr_pointee[m.globals[i + 1]] = m.globals[i + 3];
        } else if (op == spv::OpTypeUntypedPointerKHR && wc >= 3 && m.globals[i + 1] < cur_b) {
            ptr_sc[m.globals[i + 1]] = m.globals[i + 2];
        } else if ((op == spv::OpVariable || op == spv::OpUntypedVariableKHR) && wc >= 4 && m.globals[i + 2] < cur_b) {
            const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2];
            id_ty[vid] = pty;
            global_root_var[vid] = vid;
        } else if (((op >= spv::OpConstantTrue && op <= OpConstantNull) ||
                    (op >= OpSpecConstantTrue && op <= OpSpecConstantOp)) &&
                   wc >= 3 && m.globals[i + 2] < cur_b) {
            const uint32_t cty = m.globals[i + 1], cid = m.globals[i + 2];
            id_ty[cid] = cty;
            is_const_global[cid] = 1;
            if (op == spv::OpConstant && wc == 4 && cty == t_u32) {
                is_u32_const[cid] = 1;
                u32_const_val[cid] = m.globals[i + 3];
                u32_const_intern.emplace(m.globals[i + 3], cid);
            }
        }
        i += wc;
    }
    if (!t_bool || !t_u32)
        return;

    // Allow zero-capability Part 1 rematerialization and Part 2 bitmask packing (with loop_depth==0 BroadcastFirst
    // barrier on strictly-uniform high-fanout chains so NVuc cannot peel the packed mask back into spilled UPs) on
    // Fragment and Compute shaders (including zero-subgroup Compute shaders that saturate UP0..UP6 via descriptor /
    // buffer-bounds comparisons). Scan m.modes for LocalSize and skip 1024-thread workgroups (SM120's hard 64-reg/
    // thread cap, where extra mask/remat temps spill directly to local memory).
    uint32_t max_wg_threads = 0;
    {
        bool any_ep = false, eligible_stage = false;
        for (size_t i = 0; i < m.entries.size();) {
            const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
            if (!wc || i + wc > m.entries.size())
                break;
            if (op == spv::OpEntryPoint && wc >= 3) {
                any_ep = true;
                const uint32_t model = m.entries[i + 1];
                if (model == spv::ModelFragment || model == spv::ModelGLCompute)
                    eligible_stage = true;
            }
            i += wc;
        }
        if (any_ep && !eligible_stage)
            return;
        for (size_t i = 0; i < m.modes.size();) {
            const uint32_t wc = m.modes[i] >> 16, op = m.modes[i] & 0xffff;
            if (!wc || i + wc > m.modes.size())
                break;
            if (op == spv::OpExecutionMode && wc >= 6 && m.modes[i + 2] == spv::ModeLocalSize) {
                const uint64_t t = uint64_t(m.modes[i + 3]) * uint64_t(m.modes[i + 4]) * uint64_t(m.modes[i + 5]);
                if (t > max_wg_threads)
                    max_wg_threads = t > 0xffffffffull ? 0xffffffffu : uint32_t(t);
            }
            i += wc;
        }
        if (max_wg_threads >= 1024u)
            return;
    }
    const bool mod_allow_bf = true;

    // Track written global variables across m.code (including AccessChains, Bitcasts, CopyObjects, and pointer args
    // passed to OpFunctionCall).
    {
        std::vector<uint32_t> rv = global_root_var;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == kOpPtrAccessChain ||
                 op == kOpCopyObject || op == spv::OpBitcast) &&
                wc >= 4 && m.code[i + 2] < cur_b && m.code[i + 3] < cur_b) {
                rv[m.code[i + 2]] = rv[m.code[i + 3]];
            } else if ((op == kOpUntypedAccessChainKHR || op == kOpUntypedInBoundsAccessChainKHR) && wc >= 5 &&
                       m.code[i + 2] < cur_b && m.code[i + 4] < cur_b) {
                rv[m.code[i + 2]] = rv[m.code[i + 4]];
            } else if (op == spv::OpStore && wc >= 2 && m.code[i + 1] < cur_b) {
                const uint32_t v = rv[m.code[i + 1]];
                if (v < cur_b)
                    var_written[v] = 1;
            } else if (is_atomic_write(uint16_t(op))) {
                const uint32_t pi = (op == spv::OpAtomicStore) ? 1u : 3u;
                if (wc > pi && m.code[i + pi] < cur_b) {
                    const uint32_t v = rv[m.code[i + pi]];
                    if (v < cur_b)
                        var_written[v] = 1;
                }
            } else if (op == spv::OpFunctionCall && wc >= 5) {
                for (uint32_t k = 4; k < wc; k++) {
                    const uint32_t arg = m.code[i + k];
                    if (arg < cur_b && rv[arg] < cur_b && rv[arg] != 0u)
                        var_written[rv[arg]] = 1;
                }
            }
            i += wc;
        }
    }
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < cur_b) {
            const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2], sc = m.globals[i + 3];
            const uint32_t pt = pty < cur_b ? ptr_pointee[pty] : 0u;
            const bool bb = pt < cur_b && type_buf_blk[pt];
            if (!var_vol[vid] && !bb &&
                (sc == spv::PushConstant || sc == spv::UniformConstant || (sc == spv::Input && var_unif_builtin[vid]) ||
                 ((sc == spv::Uniform || sc == spv::Private) && !var_written[vid])))
                var_is_immut_sgu[vid] = 1;
        }
        i += wc;
    }

    auto get_u32_const = [&](uint32_t v) -> uint32_t {
        if (auto it = u32_const_intern.find(v); it != u32_const_intern.end())
            return it->second;
        const uint32_t cid = m.id();
        spv::Module::put(m.globals, spv::OpConstant, {t_u32, cid, v});
        u32_const_intern.emplace(v, cid);
        return cid;
    };

    const std::vector<FnSpan> funcs = collect_spv_funcs(m.code);
    if (funcs.empty())
        return;

    // Inter-procedural kill/terminate/demote summary (Blocker 4: calls to terminating callees break uniformity).
    std::vector<uint8_t> fn_defined, fn_may_term;
    compute_fn_may_term(m.code, funcs, cur_b, fn_defined, fn_may_term);

    // Determine which functions are guaranteed to be entered in subgroup-uniform control flow at loop depth 0:
    // entry points and 0-parameter functions called exclusively from the entry block (before any branch/kill) of
    // another sgu-entry function (`main` -> wrappers -> `body_fn`). Excludes outlined helpers called from divergent
    // regions or loops.
    std::vector<uint8_t> fn_is_entry(cur_b, 0);
    for (size_t i = 0; i < m.entries.size();) {
        const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
        if (!wc || i + wc > m.entries.size())
            break;
        if (op == spv::OpEntryPoint && wc >= 3 && m.entries[i + 2] < cur_b)
            fn_is_entry[m.entries[i + 2]] = 1;
        i += wc;
    }
    std::vector<uint8_t> fn_zero_params(cur_b, 1);
    std::vector<uint8_t> fn_has_caller(cur_b, 0);
    std::vector<uint8_t> fn_bad_caller(cur_b, 0);
    std::vector<std::pair<uint32_t, uint32_t>> uncond_call_edges;
    for (const FnSpan& fn : funcs) {
        uint32_t fid = 0;
        uint32_t lbl_seen = 0;
        bool saw_kill_or_branch = false;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpFunction && wc >= 3 && m.code[i + 2] < cur_b) {
                fid = m.code[i + 2];
            } else if (op == spv::OpFunctionParameter && fid) {
                fn_zero_params[fid] = 0;
            } else if (op == spv::OpLabel) {
                ++lbl_seen;
            } else if (op == kOpKill || op == kOpTerminateInvocation || op == OpDemoteToHelperInvocation ||
                       op == spv::OpBranchConditional || op == spv::OpSwitch) {
                saw_kill_or_branch = true;
            } else if (op == spv::OpFunctionCall && wc >= 4 && fid) {
                const uint32_t callee = m.code[i + 3];
                if (callee < cur_b) {
                    fn_has_caller[callee] = 1;
                    if (lbl_seen != 1u || saw_kill_or_branch)
                        fn_bad_caller[callee] = 1;
                    else
                        uncond_call_edges.push_back({fid, callee});
                    if (!fn_defined[callee] || fn_may_term[callee])
                        saw_kill_or_branch = true;
                } else {
                    saw_kill_or_branch = true;
                }
            }
            i += wc;
        }
    }
    std::vector<uint8_t> fn_sgu_entry(cur_b, 0);
    for (uint32_t fid = 0; fid < cur_b; ++fid)
        if (fn_is_entry[fid])
            fn_sgu_entry[fid] = 1;
    for (bool ch = true; ch;) {
        ch = false;
        for (const auto& [caller, callee] : uncond_call_edges) {
            if (fn_sgu_entry[caller] && !fn_sgu_entry[callee] && fn_zero_params[callee] && !fn_bad_caller[callee]) {
                // Verify all unconditional callers are already sgu_entry (no mixed non-sgu caller).
                bool all_callers_ok = fn_has_caller[callee] != 0;
                for (const auto& [c2, t2] : uncond_call_edges) {
                    if (t2 == callee && !fn_sgu_entry[c2]) {
                        all_callers_ok = false;
                        break;
                    }
                }
                if (all_callers_ok) {
                    fn_sgu_entry[callee] = 1;
                    ch = true;
                }
            }
        }
    }

    struct Iw {
        std::vector<uint32_t> w;
        uint16_t op() const { return uint16_t(w[0] & 0xffff); }
        uint32_t wc() const { return w[0] >> 16; }
    };

    std::vector<int32_t> blk_of(cur_b, -1);
    std::vector<uint32_t> rebuilt;
    size_t emitted_up_to = 0;
    bool mod_changed = false;

    for (const FnSpan& fn : funcs) {
        uint32_t cur_fid = 0;
        if (fn.start < fn.end && (m.code[fn.start] & 0xffffu) == spv::OpFunction && (m.code[fn.start] >> 16) >= 3 &&
            m.code[fn.start + 2] < cur_b)
            cur_fid = m.code[fn.start + 2];
        const bool fn_allow_bf = mod_allow_bf && cur_fid != 0u && fn_sgu_entry[cur_fid] != 0u;
        std::vector<BlockSpan> bspans;
        std::vector<uint32_t> flbls;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < cur_b) {
                if (!bspans.empty())
                    bspans.back().end = i;
                const uint32_t lbl = m.code[i + 1];
                blk_of[lbl] = int32_t(bspans.size());
                flbls.push_back(lbl);
                bspans.push_back({i, fn.end});
            } else if (op == spv::OpFunctionEnd && !bspans.empty()) {
                bspans.back().end = i;
            }
            i += wc;
        }
        const size_t nb = bspans.size();
        if (nb < 3) {
            for (uint32_t l : flbls)
                blk_of[l] = -1;
            continue;
        }

        std::vector<std::vector<Iw>> binsts(nb);
        std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
        std::vector<int32_t> def_blk(cur_b, -1);
        std::vector<uint32_t> def_pos(cur_b, 0);
        std::vector<uint32_t> fn_id_ty = id_ty;
        std::vector<uint32_t> fn_root_var = global_root_var;
        std::vector<uint8_t> blk_has_kill(nb, 0);
        std::vector<uint8_t> blk_exits(nb, 0);
        std::vector<int32_t> blk_merge(nb, -1);
        std::vector<uint32_t> blk_br_cond(nb, 0);

        for (size_t b = 0; b < nb; b++) {
            for (size_t i = bspans[b].start; i < bspans[b].end;) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > bspans[b].end)
                    break;
                Iw iw;
                iw.w.assign(m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                const uint32_t pos = uint32_t(binsts[b].size());
                if (has_result_id(op) && wc >= 3 && iw.w[2] < cur_b) {
                    const uint32_t rid = iw.w[2];
                    def_blk[rid] = int32_t(b);
                    def_pos[rid] = pos;
                    fn_id_ty[rid] = iw.w[1];
                    if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain) && wc >= 4 && iw.w[3] < cur_b)
                        fn_root_var[rid] = fn_root_var[iw.w[3]];
                }
                if (op == kOpKill || op == kOpTerminateInvocation || op == OpDemoteToHelperInvocation) {
                    blk_has_kill[b] = 1;
                    blk_exits[b] = 1;
                } else if (op == spv::OpFunctionCall && wc >= 4) {
                    const uint32_t callee = iw.w[3];
                    if (callee >= cur_b || !fn_defined[callee] || fn_may_term[callee]) {
                        blk_has_kill[b] = 1;
                        blk_exits[b] = 1;
                    }
                }
                if (op == spv::OpReturn || op == spv::OpReturnValue || op == spv::OpUnreachable)
                    blk_exits[b] = 1;
                if ((op == spv::OpSelectionMerge || op == spv::OpLoopMerge) && wc >= 2 && iw.w[1] < cur_b &&
                    blk_of[iw.w[1]] >= 0)
                    blk_merge[b] = blk_of[iw.w[1]];
                if ((op == spv::OpBranchConditional && wc >= 4) || (op == spv::OpSwitch && wc >= 3))
                    blk_br_cond[b] = iw.w[1];
                binsts[b].push_back(std::move(iw));
                i += wc;
            }
            if (!binsts[b].empty()) {
                const Iw& tm = binsts[b].back();
                for_each_term_target(tm.w.data(), tm.wc(), fn_id_ty, int_ty_words, [&](uint32_t lbl) {
                    if (lbl < cur_b && blk_of[lbl] >= 0) {
                        const uint32_t sb = uint32_t(blk_of[lbl]);
                        if (std::find(succ[b].begin(), succ[b].end(), sb) == succ[b].end()) {
                            succ[b].push_back(sb);
                            pred[sb].push_back(uint32_t(b));
                        }
                    }
                });
            }
        }

        const SpvDomTree dom = build_dom_tree(nb, succ, pred);

        // Compute natural-loop nesting depth for reachable blocks.
        std::vector<uint32_t> loop_depth(nb, 0);
        {
            std::vector<uint32_t> mark(nb, 0);
            uint32_t epoch = 0;
            std::vector<uint32_t> wl;
            for (uint32_t u : dom.order) {
                for (uint32_t h : succ[u]) {
                    if (!dom.dominates(int32_t(h), int32_t(u)))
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
                        const uint32_t x = wl.back();
                        wl.pop_back();
                        for (uint32_t p : pred[x]) {
                            if (dom.rpo_num[p] >= 0 && mark[p] != epoch) {
                                mark[p] = epoch;
                                loop_depth[p]++;
                                wl.push_back(p);
                            }
                        }
                    }
                }
            }
        }

        // Compute two subgroup-uniformity lattices to a fixed point:
        //   - strict_sgu: mathematically proven identical across all lanes in a subgroup (safe for BroadcastFirst).
        //   - is_sgu: includes non-volatile PhysicalStorageBuffer loads from uniform addresses (matches NVuc's UP
        //     uniformity estimator for pressure counting; pure bitmask packing without BroadcastFirst is exact
        //     lane-by-lane even without strict uniformity).
        std::vector<uint8_t> strict_sgu(cur_b, 0);
        std::vector<uint8_t> is_sgu(cur_b, 0);
        for (uint32_t id = 1; id < cur_b; id++) {
            if (is_const_global[id] || var_is_immut_sgu[id]) {
                strict_sgu[id] = 1;
                is_sgu[id] = 1;
            }
        }

        auto phi_region_sgu = [&](uint32_t b, const std::vector<uint8_t>& lat) -> bool {
            const int32_t idb = dom.idom[b];
            if (idb < 0)
                return false;
            std::vector<uint8_t> vis(nb, 0);
            std::vector<uint32_t> q;
            for (uint32_t p : pred[b]) {
                if (dom.rpo_num[p] >= 0 && !vis[p]) {
                    vis[p] = 1;
                    q.push_back(p);
                }
            }
            for (size_t qi = 0; qi < q.size(); qi++) {
                const uint32_t u = q[qi];
                if (blk_has_kill[u])
                    return false;
                if (blk_br_cond[u] && (blk_br_cond[u] >= cur_b || !lat[blk_br_cond[u]]))
                    return false;
                if (int32_t(u) == idb)
                    continue;
                if (!dom.dominates(idb, int32_t(u)))
                    return false;
                for (uint32_t p : pred[u]) {
                    if (dom.rpo_num[p] >= 0 && !vis[p]) {
                        vis[p] = 1;
                        q.push_back(p);
                    }
                }
            }
            return true;
        };

        auto solve_sgu = [&](std::vector<uint8_t>& lat, bool allow_psb) {
            for (int iter = 0; iter < 16; iter++) {
                bool ch = false;
                for (uint32_t b : dom.order) {
                    bool sgu_phi_ok_cached = false;
                    bool sgu_phi_checked = false;
                    for (const Iw& iw : binsts[b]) {
                        const uint16_t op = iw.op();
                        const uint32_t wc = iw.wc();
                        if (!has_result_id(op) || wc < 3 || iw.w[2] >= cur_b)
                            continue;
                        const uint32_t rid = iw.w[2];
                        if (lat[rid])
                            continue;
                        bool ok = false;
                        if (op == OpGroupNonUniformAll || op == OpGroupNonUniformAny ||
                            op == OpGroupNonUniformAllEqual || op == OpGroupNonUniformBroadcastFirst ||
                            op == OpGroupNonUniformBallot || op == OpGroupNonUniformBroadcast) {
                            ok = wc >= 4 && iw.w[3] < cur_b && is_u32_const[iw.w[3]] &&
                                 u32_const_val[iw.w[3]] == uint32_t(spv::ScopeSubgroup);
                        } else if (op == kOpQuadAllKHR || op == kOpQuadAnyKHR) {
                            ok = false;
                        } else if (op == spv::OpLoad && wc >= 4) {
                            const uint32_t ptr = iw.w[3];
                            const bool is_vol = wc >= 5 && (iw.w[4] & (MemVolatile | kMemMakePtrVisible));
                            if (!is_vol && ptr < cur_b && lat[ptr]) {
                                const uint32_t pty = fn_id_ty[ptr];
                                const bool is_psb =
                                    allow_psb && (pty < cur_b && ptr_sc[pty] == spv::PhysicalStorageBuffer);
                                if (is_psb || (fn_root_var[ptr] < cur_b && var_is_immut_sgu[fn_root_var[ptr]]))
                                    ok = true;
                            }
                        } else if (op == spv::OpFunctionCall && wc >= 4 && iw.w[3] < cur_b &&
                                   iw.w[3] < info.pure_helper_fn.size() && info.pure_helper_fn[iw.w[3]]) {
                            ok = true;
                            for (uint32_t k = 4; k < wc; k++)
                                if (iw.w[k] >= cur_b || !lat[iw.w[k]])
                                    ok = false;
                        } else if (op == spv::OpPhi) {
                            bool all_sgu = true;
                            uint32_t first_v = 0;
                            bool all_same = true;
                            for (uint32_t k = 3; k + 1 < wc; k += 2) {
                                const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                                if (pl >= cur_b || blk_of[pl] < 0 || dom.rpo_num[size_t(blk_of[pl])] < 0)
                                    continue;
                                if (v >= cur_b || !lat[v]) {
                                    all_sgu = false;
                                    break;
                                }
                                if (!first_v)
                                    first_v = v;
                                else if (v != first_v)
                                    all_same = false;
                            }
                            if (all_sgu && first_v) {
                                if (all_same) {
                                    ok = true;
                                } else {
                                    if (!sgu_phi_checked) {
                                        sgu_phi_checked = true;
                                        sgu_phi_ok_cached = phi_region_sgu(b, lat);
                                    }
                                    ok = sgu_phi_ok_cached;
                                }
                            }
                        } else if (is_pure_op(op, iw.w.data(), wc, glsl_ext_id)) {
                            ok = true;
                            for_each_id_operand(op, wc, [&](uint32_t k) {
                                if (iw.w[k] >= cur_b || !lat[iw.w[k]])
                                    ok = false;
                            });
                        }
                        if (ok) {
                            lat[rid] = 1;
                            ch = true;
                        }
                    }
                }
                if (!ch)
                    break;
            }
        };
        solve_sgu(strict_sgu, /*allow_psb=*/false);
        solve_sgu(is_sgu, /*allow_psb=*/true);

        const std::vector<uint8_t> blk_sgu_cf =
            compute_structured_sgu_cf(nb, succ, dom, blk_br_cond, blk_merge, blk_has_kill, blk_exits, &strict_sgu);

        // Helper: compute exact cross-block liveness for subgroup-uniform (`want_sgu=true`) or divergent
        // (`want_sgu=false`) OpTypeBool SSA values.
        struct BoolLiveness {
            std::vector<uint32_t> id_of_vid;
            std::vector<int32_t> vid_of;
            std::vector<uint8_t> has_unreach_use;
            std::vector<uint64_t> live_in; // [b * nw + w]
            std::vector<uint32_t> live_cnt;
            size_t nw = 0;
            uint32_t max_live = 0;
        };
        auto compute_bool_liveness = [&](bool want_sgu) -> BoolLiveness {
            BoolLiveness L;
            L.vid_of.assign(cur_b, -1);
            L.has_unreach_use.assign(cur_b, 0);
            std::vector<uint8_t> is_xblk(cur_b, 0);
            auto want_id = [&](uint32_t v) -> bool {
                return v < cur_b && def_blk[v] >= 0 && fn_id_ty[v] == t_bool && (bool(is_sgu[v]) == want_sgu);
            };
            for (size_t b = 0; b < nb; b++) {
                const bool reach = dom.rpo_num[b] >= 0;
                for (const Iw& iw : binsts[b]) {
                    const uint16_t op = iw.op();
                    const uint32_t wc = iw.wc();
                    if (op == spv::OpPhi) {
                        for (uint32_t k = 3; k + 1 < wc; k += 2) {
                            const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                            if (!want_id(v))
                                continue;
                            if (!reach || pl >= cur_b || blk_of[pl] < 0 || dom.rpo_num[size_t(blk_of[pl])] < 0) {
                                L.has_unreach_use[v] = 1;
                                continue;
                            }
                            if (blk_of[pl] != def_blk[v])
                                is_xblk[v] = 1;
                        }
                    } else {
                        for_each_id_operand(op, wc, [&](uint32_t k) {
                            const uint32_t v = iw.w[k];
                            if (!want_id(v))
                                return;
                            if (!reach) {
                                L.has_unreach_use[v] = 1;
                                return;
                            }
                            if (int32_t(b) != def_blk[v])
                                is_xblk[v] = 1;
                        });
                    }
                }
            }
            for (uint32_t id = 1; id < cur_b; id++) {
                if (is_xblk[id] && def_blk[id] >= 0 && dom.rpo_num[size_t(def_blk[id])] >= 0) {
                    L.vid_of[id] = int32_t(L.id_of_vid.size());
                    L.id_of_vid.push_back(id);
                }
            }
            const size_t nv = L.id_of_vid.size();
            L.nw = (nv + 63u) >> 6;
            L.live_in.assign(nb * L.nw, 0);
            L.live_cnt.assign(nb, 0);
            if (!nv)
                return L;

            std::vector<uint64_t> use_b(nb * L.nw, 0), def_b(nb * L.nw, 0), phi_out(nb * L.nw, 0),
                phi_def(nb * L.nw, 0);
            for (uint32_t b : dom.order) {
                for (const Iw& iw : binsts[b]) {
                    const uint16_t op = iw.op();
                    const uint32_t wc = iw.wc();
                    if (op == spv::OpPhi) {
                        if (wc >= 3 && iw.w[2] < cur_b && L.vid_of[iw.w[2]] >= 0)
                            bit_set(&phi_def[size_t(b) * L.nw], uint32_t(L.vid_of[iw.w[2]]));
                        for (uint32_t k = 3; k + 1 < wc; k += 2) {
                            const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                            if (v < cur_b && L.vid_of[v] >= 0 && pl < cur_b && blk_of[pl] >= 0 &&
                                dom.rpo_num[size_t(blk_of[pl])] >= 0)
                                bit_set(&phi_out[size_t(blk_of[pl]) * L.nw], uint32_t(L.vid_of[v]));
                        }
                    } else {
                        for_each_id_operand(op, wc, [&](uint32_t k) {
                            const uint32_t v = iw.w[k];
                            if (v < cur_b && L.vid_of[v] >= 0 &&
                                !bit_get(&def_b[size_t(b) * L.nw], uint32_t(L.vid_of[v])))
                                bit_set(&use_b[size_t(b) * L.nw], uint32_t(L.vid_of[v]));
                        });
                        if (has_result_id(op) && wc >= 3 && iw.w[2] < cur_b && L.vid_of[iw.w[2]] >= 0)
                            bit_set(&def_b[size_t(b) * L.nw], uint32_t(L.vid_of[iw.w[2]]));
                    }
                }
            }
            std::vector<uint64_t> live_out(nb * L.nw, 0);
            for (bool ch = true; ch;) {
                ch = false;
                for (size_t ri = dom.order.size(); ri--;) {
                    const uint32_t b = dom.order[ri];
                    uint64_t* lo = &live_out[size_t(b) * L.nw];
                    uint64_t* li = &L.live_in[size_t(b) * L.nw];
                    const uint64_t* ub = &use_b[size_t(b) * L.nw];
                    const uint64_t* db = &def_b[size_t(b) * L.nw];
                    const uint64_t* po = &phi_out[size_t(b) * L.nw];
                    for (size_t w = 0; w < L.nw; w++) {
                        uint64_t no = po[w];
                        for (uint32_t s : succ[b])
                            no |= L.live_in[size_t(s) * L.nw + w] & ~phi_def[size_t(s) * L.nw + w];
                        const uint64_t ni = ub[w] | (no & ~db[w]);
                        if (no != lo[w] || ni != li[w]) {
                            lo[w] = no;
                            li[w] = ni;
                            ch = true;
                        }
                    }
                }
            }
            for (uint32_t b : dom.order) {
                uint32_t cnt = 0;
                for (size_t w = 0; w < L.nw; w++)
                    cnt += uint32_t(__builtin_popcountll(L.live_in[size_t(b) * L.nw + w]));
                L.live_cnt[b] = cnt;
                if (cnt > L.max_live)
                    L.max_live = cnt;
            }
            return L;
        };

        auto first_body_pos = [&](uint32_t b) -> size_t {
            const auto& bi = binsts[b];
            size_t p = 1;
            while (p < bi.size() && (bi[p].op() == spv::OpPhi || bi[p].op() == spv::OpVariable))
                p++;
            return p;
        };
        auto before_term_pos = [&](uint32_t b) -> size_t {
            const auto& bi = binsts[b];
            if (bi.size() < 2)
                return bi.size();
            size_t p = bi.size() - 1;
            if (p > 0 && (bi[p - 1].op() == spv::OpSelectionMerge || bi[p - 1].op() == spv::OpLoopMerge))
                p--;
            return p;
        };

        constexpr uint32_t kHotDivBoolThr = 7u; // SM120 has 7 per-lane predicates (P0..P6); >7 spills to GPR/mem.
        constexpr uint32_t kTargetDivBool = 5u;
        constexpr uint32_t kMaxDivRemoteUses = 16u;

        bool fn_changed = false;

        auto refresh_def_pos = [&]() {
            for (uint32_t b : dom.order)
                for (uint32_t p = 0; p < binsts[b].size(); p++)
                    if (has_result_id(binsts[b][p].op()) && binsts[b][p].wc() >= 3 && binsts[b][p].w[2] < cur_b)
                        def_pos[binsts[b][p].w[2]] = p;
        };

        auto is_u32_cmp_op = [](uint16_t op) -> bool {
            return op == spv::OpIEqual || op == spv::OpINotEqual || op == spv::OpULessThan ||
                   op == spv::OpULessThanEqual || op == spv::OpUGreaterThan || op == spv::OpUGreaterThanEqual ||
                   op == OpSLessThan || op == OpSLessThanEqual || op == OpSGreaterThan || op == OpSGreaterThanEqual;
        };

        auto run_bool_class = [&](bool want_sgu) {
            const uint32_t hot_thr = want_sgu ? kHotSguBoolThr : kHotDivBoolThr;
            const uint32_t target_cnt = want_sgu ? kTargetSguBool : kTargetDivBool;
            const bool allow_bf = want_sgu && fn_allow_bf;
            const uint32_t min_chain = want_sgu ? 2u : 3u;

            BoolLiveness L = compute_bool_liveness(want_sgu);
            if (L.max_live <= hot_thr)
                return;

            // Track each u32's furthest non-bool-cmp RPO use, each bool's furthest RPO use, and per-bool remote use
            // count / deeper-loop remote use flag.
            std::vector<int32_t> id_max_rpo(cur_b, -1);
            std::vector<int32_t> u32_other_max_rpo(cur_b, -1);
            std::vector<uint32_t> bool_remote_uses(cur_b, 0);
            std::vector<uint8_t> bool_deeper_loop_use(cur_b, 0);
            for (uint32_t b : dom.order) {
                const int32_t br = dom.rpo_num[b];
                for (const Iw& iw : binsts[b]) {
                    const uint16_t op = iw.op();
                    const uint32_t wc = iw.wc();
                    if (op == spv::OpPhi) {
                        for (uint32_t k = 3; k + 1 < wc; k += 2) {
                            const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                            if (v < cur_b && pl < cur_b && blk_of[pl] >= 0 && dom.rpo_num[size_t(blk_of[pl])] >= 0) {
                                const uint32_t pb = uint32_t(blk_of[pl]);
                                const int32_t pr = dom.rpo_num[pb];
                                if (pr > id_max_rpo[v])
                                    id_max_rpo[v] = pr;
                                if (fn_id_ty[v] == t_u32 && (!want_sgu || is_sgu[v]) && pr > u32_other_max_rpo[v])
                                    u32_other_max_rpo[v] = pr;
                                if (L.vid_of[v] >= 0 && int32_t(pb) != def_blk[v]) {
                                    bool_remote_uses[v]++;
                                    if (loop_depth[pb] > loop_depth[size_t(def_blk[v])])
                                        bool_deeper_loop_use[v] = 1;
                                }
                            }
                        }
                    } else {
                        const bool is_const_cmp =
                            is_u32_cmp_op(op) && wc == 5 &&
                            ((iw.w[3] < cur_b && is_u32_const[iw.w[3]]) || (iw.w[4] < cur_b && is_u32_const[iw.w[4]]));
                        for_each_id_operand(op, wc, [&](uint32_t k) {
                            const uint32_t v = iw.w[k];
                            if (v >= cur_b)
                                return;
                            if (br > id_max_rpo[v])
                                id_max_rpo[v] = br;
                            if (!is_const_cmp && fn_id_ty[v] == t_u32 && (!want_sgu || is_sgu[v]) &&
                                br > u32_other_max_rpo[v])
                                u32_other_max_rpo[v] = br;
                            if (L.vid_of[v] >= 0 && int32_t(b) != def_blk[v]) {
                                bool_remote_uses[v]++;
                                if (loop_depth[b] > loop_depth[size_t(def_blk[v])])
                                    bool_deeper_loop_use[v] = 1;
                            }
                        });
                    }
                }
            }

            bool class_changed = false;

            // Part 1: Rematerialize cross-block bit-test bools (`(x & const) != 0` / `== 0`) and direct constant
            // comparisons (`x <cmp> const` / `const <cmp> x` when `x` is already live past `bid` or shared by >=2
            // hot divergent bools) right before first use in each remote block.
            {
                struct BitTest {
                    uint16_t cmp_op = 0;
                    uint32_t src = 0;
                    uint32_t mask_c = 0; // 0 if direct cmp against cmp_c
                    uint32_t cmp_c = 0;
                    bool const_on_lhs = false;
                };
                std::unordered_map<uint32_t, BitTest> btests;
                std::vector<std::pair<uint32_t, BitTest>> direct_cands;
                for (uint32_t vid = 0; vid < L.id_of_vid.size(); vid++) {
                    const uint32_t bid = L.id_of_vid[vid];
                    if (deco_any[bid] || L.has_unreach_use[bid])
                        continue;
                    if (!want_sgu && (bool_deeper_loop_use[bid] || bool_remote_uses[bid] > kMaxDivRemoteUses))
                        continue;
                    bool crosses_hot = false;
                    for (uint32_t b : dom.order) {
                        if (L.live_cnt[b] > hot_thr && bit_get(&L.live_in[size_t(b) * L.nw], vid)) {
                            crosses_hot = true;
                            break;
                        }
                    }
                    if (!crosses_hot)
                        continue;
                    const Iw& biw = binsts[size_t(def_blk[bid])][def_pos[bid]];
                    const uint16_t op = biw.op();
                    if (!is_u32_cmp_op(op) || biw.wc() != 5)
                        continue;
                    uint32_t lhs = biw.w[3], rhs = biw.w[4];
                    uint32_t val_id = 0, cmp_c = 0;
                    bool const_on_lhs = false;
                    if (lhs < cur_b && is_u32_const[lhs]) {
                        val_id = rhs;
                        cmp_c = lhs;
                        const_on_lhs = true;
                    } else if (rhs < cur_b && is_u32_const[rhs]) {
                        val_id = lhs;
                        cmp_c = rhs;
                        const_on_lhs = false;
                    } else {
                        continue;
                    }
                    if (val_id >= cur_b || fn_id_ty[val_id] != t_u32 || (want_sgu && !is_sgu[val_id]))
                        continue;
                    const bool is_zero_eq =
                        (op == spv::OpINotEqual || op == spv::OpIEqual) && u32_const_val[cmp_c] == 0u;
                    if (is_zero_eq && def_blk[val_id] >= 0 && !deco_any[val_id]) {
                        const Iw& viw = binsts[size_t(def_blk[val_id])][def_pos[val_id]];
                        if (viw.op() == spv::OpBitwiseAnd && viw.wc() == 5) {
                            uint32_t a0 = viw.w[3], a1 = viw.w[4];
                            if (a1 < cur_b && is_u32_const[a1] && a0 < cur_b && fn_id_ty[a0] == t_u32 &&
                                (!want_sgu || is_sgu[a0])) {
                                btests[bid] = {op, a0, a1, cmp_c, false};
                                continue;
                            }
                            if (a0 < cur_b && is_u32_const[a0] && a1 < cur_b && fn_id_ty[a1] == t_u32 &&
                                (!want_sgu || is_sgu[a1])) {
                                btests[bid] = {op, a1, a0, cmp_c, false};
                                continue;
                            }
                        }
                    }
                    if (!deco_any[val_id])
                        direct_cands.push_back({bid, {op, val_id, 0u, cmp_c, const_on_lhs}});
                }
                for (const auto& [bid, bt] : direct_cands) {
                    const bool already_live_past = id_max_rpo[bid] >= 0 && u32_other_max_rpo[bt.src] >= id_max_rpo[bid];
                    if (already_live_past)
                        btests[bid] = bt;
                }

                if (!btests.empty()) {
                    struct PhiRef {
                        uint32_t sb, idx, k;
                    };
                    std::vector<std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>>> reg_uses(nb);
                    std::vector<std::unordered_map<uint32_t, std::vector<PhiRef>>> phi_uses(nb);
                    std::unordered_map<uint32_t, uint32_t> src_remote_uses;
                    for (uint32_t b : dom.order) {
                        const auto& bi = binsts[b];
                        for (uint32_t idx = 0; idx < bi.size(); idx++) {
                            const Iw& iw = bi[idx];
                            if (iw.op() == spv::OpPhi) {
                                for (uint32_t k = 3; k + 1 < iw.wc(); k += 2) {
                                    const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                                    if (!btests.count(v) || pl >= cur_b || blk_of[pl] < 0)
                                        continue;
                                    const uint32_t pb = uint32_t(blk_of[pl]);
                                    if (int32_t(pb) != def_blk[v]) {
                                        phi_uses[pb][v].push_back({b, idx, k});
                                        src_remote_uses[btests.at(v).src]++;
                                    }
                                }
                            } else {
                                for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
                                    const uint32_t v = iw.w[k];
                                    if (btests.count(v) && int32_t(b) != def_blk[v]) {
                                        reg_uses[b][v].push_back({idx, k});
                                        src_remote_uses[btests.at(v).src]++;
                                    }
                                });
                            }
                        }
                    }

                    std::unordered_map<uint32_t, uint32_t> src_bf_id;
                    std::vector<std::vector<std::pair<size_t, Iw>>> src_bf_inserts(nb);
                    if (allow_bf) {
                        for (const auto& [src, ruses] : src_remote_uses) {
                            if (ruses < kMinBfRemoteUses || src >= cur_b || def_blk[src] < 0 || !strict_sgu[src] ||
                                deco_any[src])
                                continue;
                            const uint32_t sb = uint32_t(def_blk[src]);
                            if (dom.rpo_num[sb] < 0 || loop_depth[sb] != 0u || !blk_sgu_cf[sb])
                                continue;
                            const Iw& siw = binsts[sb][def_pos[src]];
                            if (siw.op() != spv::OpBitwiseOr)
                                continue;
                            const uint32_t c_sg = get_u32_const(uint32_t(spv::ScopeSubgroup));
                            m.capability(spv::CapGroupNonUniform);
                            m.capability(spv::CapGroupNonUniformBallot);
                            const uint32_t bf_id = m.id();
                            src_bf_id[src] = bf_id;
                            src_bf_inserts[sb].push_back(
                                {size_t(def_pos[src]) + 1u,
                                 Iw{{(5u << 16) | OpGroupNonUniformBroadcastFirst, t_u32, bf_id, c_sg, src}}});
                        }
                    }
                    if (!src_bf_id.empty()) {
                        for (size_t b = 0; b < nb; b++) {
                            auto& bi = binsts[b];
                            for (size_t idx = 0; idx < bi.size(); idx++) {
                                Iw& iw = bi[idx];
                                for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
                                    const uint32_t v = iw.w[k];
                                    auto it = src_bf_id.find(v);
                                    if (it == src_bf_id.end())
                                        return;
                                    if (int32_t(b) == def_blk[v] && idx <= def_pos[v])
                                        return;
                                    iw.w[k] = it->second;
                                });
                            }
                        }
                    }
                    for (uint32_t b : dom.order) {
                        if (reg_uses[b].empty() && phi_uses[b].empty() && src_bf_inserts[b].empty())
                            continue;
                        std::unordered_set<uint32_t> bids;
                        for (const auto& [v, _] : reg_uses[b])
                            bids.insert(v);
                        for (const auto& [v, _] : phi_uses[b])
                            bids.insert(v);
                        std::vector<std::pair<size_t, std::vector<Iw>>> inserts;
                        const size_t fb = first_body_pos(b), bt = before_term_pos(b);
                        for (uint32_t bid : bids) {
                            const BitTest& bt_info = btests.at(bid);
                            size_t pos = bt;
                            if (auto it = reg_uses[b].find(bid); it != reg_uses[b].end()) {
                                for (const auto& [idx, _] : it->second)
                                    pos = std::min(pos, size_t(idx));
                            }
                            if (pos < fb)
                                pos = fb;
                            std::vector<Iw> seq;
                            uint32_t cmp_lhs = bt_info.src;
                            if (auto bfit = src_bf_id.find(bt_info.src); bfit != src_bf_id.end())
                                cmp_lhs = bfit->second;
                            if (bt_info.mask_c) {
                                const uint32_t aid = m.id();
                                seq.push_back(
                                    Iw{{(5u << 16) | spv::OpBitwiseAnd, t_u32, aid, cmp_lhs, bt_info.mask_c}});
                                cmp_lhs = aid;
                            }
                            const uint32_t nb_id = m.id();
                            if (bt_info.const_on_lhs)
                                seq.push_back(Iw{{(5u << 16) | bt_info.cmp_op, t_bool, nb_id, bt_info.cmp_c, cmp_lhs}});
                            else
                                seq.push_back(Iw{{(5u << 16) | bt_info.cmp_op, t_bool, nb_id, cmp_lhs, bt_info.cmp_c}});
                            if (auto it = reg_uses[b].find(bid); it != reg_uses[b].end())
                                for (const auto& [idx, k] : it->second)
                                    binsts[b][idx].w[k] = nb_id;
                            if (auto it = phi_uses[b].find(bid); it != phi_uses[b].end())
                                for (const PhiRef& pr : it->second)
                                    binsts[pr.sb][pr.idx].w[pr.k] = nb_id;
                            inserts.push_back({pos, std::move(seq)});
                            class_changed = true;
                        }
                        for (auto& [pos, bfiw] : src_bf_inserts[b]) {
                            std::vector<Iw> seq;
                            seq.push_back(std::move(bfiw));
                            inserts.push_back({pos, std::move(seq)});
                            class_changed = true;
                        }
                        std::stable_sort(inserts.begin(), inserts.end(),
                                         [](const auto& a, const auto& b2) { return a.first > b2.first; });
                        for (size_t ii = 0; ii < inserts.size();) {
                            const size_t pos = inserts[ii].first;
                            size_t jj = ii + 1;
                            while (jj < inserts.size() && inserts[jj].first == pos)
                                jj++;
                            std::vector<Iw> merged;
                            for (size_t kk = ii; kk < jj; kk++)
                                merged.insert(merged.end(), std::make_move_iterator(inserts[kk].second.begin()),
                                              std::make_move_iterator(inserts[kk].second.end()));
                            binsts[b].insert(binsts[b].begin() + ptrdiff_t(pos),
                                             std::make_move_iterator(merged.begin()),
                                             std::make_move_iterator(merged.end()));
                            ii = jj;
                        }
                    }
                    if (class_changed) {
                        fn_changed = true;
                        refresh_def_pos();
                        L = compute_bool_liveness(want_sgu);
                    }
                }
            }

            // Part 2: Pack excess long-lived subgroup-uniform bools into dominator-chain u32 bitmasks (up to 32 bools
            // per UR) when live uniform bool pressure still exceeds SM120's UP0..UP6 budget. (Divergent bools only
            // use Part 1 zero-GPR rematerialization; NVuc already packs spilled divergent predicates into GPRs.)
            if (want_sgu && L.max_live > hot_thr) {
                std::vector<uint32_t> rem_cnt = L.live_cnt;
                std::vector<uint8_t> picked(L.id_of_vid.size(), 0);
                std::vector<uint32_t> picked_ids;
                for (;;) {
                    uint32_t worst = 0;
                    for (uint32_t b : dom.order)
                        if (rem_cnt[b] > worst)
                            worst = rem_cnt[b];
                    if (worst <= target_cnt)
                        break;
                    int32_t best_vid = -1;
                    uint64_t best_score = 0;
                    for (uint32_t vid = 0; vid < L.id_of_vid.size(); vid++) {
                        if (picked[vid])
                            continue;
                        const uint32_t bid = L.id_of_vid[vid];
                        if (deco_any[bid] || L.has_unreach_use[bid])
                            continue;
                        if (!want_sgu && bool_remote_uses[bid] > kMaxDivRemoteUses)
                            continue;
                        uint32_t hot = 0;
                        for (uint32_t b : dom.order)
                            if (rem_cnt[b] > target_cnt && bit_get(&L.live_in[size_t(b) * L.nw], vid))
                                hot++;
                        if (!hot)
                            continue;
                        const uint64_t score =
                            want_sgu ? uint64_t(hot)
                                     : ((uint64_t(hot) << 12) / std::max<uint64_t>(1u, bool_remote_uses[bid]));
                        if (score > best_score) {
                            best_score = score;
                            best_vid = int32_t(vid);
                        }
                    }
                    if (best_vid < 0 || best_score == 0)
                        break;
                    picked[size_t(best_vid)] = 1;
                    picked_ids.push_back(L.id_of_vid[size_t(best_vid)]);
                    for (uint32_t b : dom.order)
                        if (bit_get(&L.live_in[size_t(b) * L.nw], uint32_t(best_vid)) && rem_cnt[b] > 0)
                            rem_cnt[b]--;
                }

                if (picked_ids.size() >= min_chain) {
                    std::unordered_set<uint32_t> pack_set(picked_ids.begin(), picked_ids.end());
                    std::vector<std::vector<uint32_t>> pack_defs_in_blk(nb);
                    for (uint32_t bid : picked_ids)
                        pack_defs_in_blk[size_t(def_blk[bid])].push_back(bid);
                    for (uint32_t b : dom.order) {
                        auto& v = pack_defs_in_blk[b];
                        std::sort(v.begin(), v.end(), [&](uint32_t a, uint32_t c) { return def_pos[a] < def_pos[c]; });
                    }

                    struct PackSlot {
                        uint32_t chain = 0;
                        uint32_t bit = 0;
                    };
                    struct PackEmit {
                        uint32_t bid = 0;
                        uint32_t prev_mask = 0;
                        uint32_t new_mask = 0;
                        uint32_t bit = 0;
                    };
                    std::unordered_map<uint32_t, PackSlot> pack_slot;
                    std::vector<std::vector<PackEmit>> blk_pack_emits(nb);
                    std::vector<std::unordered_map<uint32_t, uint32_t>> blk_entry_mask(nb);

                    struct ChainState {
                        uint32_t chain_id = 0;
                        uint32_t mask_id = 0;
                        uint32_t next_bit = 0;
                        uint32_t depth = 0;
                    };
                    uint32_t next_chain_id = 1;
                    std::unordered_map<uint32_t, uint32_t> active_mask;
                    std::vector<ChainState> cur_chain_by_depth;

                    auto dfs = [&](auto&& self, uint32_t b) -> void {
                        blk_entry_mask[b] = active_mask;
                        const uint32_t ld = loop_depth[b];
                        if (cur_chain_by_depth.size() <= ld)
                            cur_chain_by_depth.resize(ld + 1);
                        const ChainState saved_cs = cur_chain_by_depth[ld];
                        std::vector<std::pair<uint32_t, uint32_t>> saved_active;

                        for (uint32_t bid : pack_defs_in_blk[b]) {
                            ChainState& cs = cur_chain_by_depth[ld];
                            if (cs.chain_id == 0 || cs.next_bit >= 32u) {
                                cs.chain_id = next_chain_id++;
                                cs.mask_id = 0;
                                cs.next_bit = 0;
                                cs.depth = ld;
                            }
                            const uint32_t bit = cs.next_bit++;
                            const uint32_t prev = cs.mask_id;
                            const uint32_t nm = m.id();
                            pack_slot[bid] = {cs.chain_id, bit};
                            blk_pack_emits[b].push_back({bid, prev, nm, bit});
                            cs.mask_id = nm;
                            auto it = active_mask.find(cs.chain_id);
                            saved_active.push_back({cs.chain_id, it != active_mask.end() ? it->second : 0u});
                            active_mask[cs.chain_id] = nm;
                        }

                        for (uint32_t c : dom.dom_kids[b])
                            self(self, c);

                        for (size_t k = saved_active.size(); k--;) {
                            const auto [cid, old_m] = saved_active[k];
                            if (old_m == 0u)
                                active_mask.erase(cid);
                            else
                                active_mask[cid] = old_m;
                        }
                        cur_chain_by_depth[ld] = saved_cs;
                    };
                    dfs(dfs, 0u);

                    std::unordered_map<uint32_t, uint32_t> chain_count;
                    std::unordered_map<uint32_t, uint8_t> chain_strict;
                    for (const auto& [bid, ps] : pack_slot) {
                        chain_count[ps.chain]++;
                        if (!chain_strict.count(ps.chain))
                            chain_strict[ps.chain] = 1;
                        if (!strict_sgu[bid])
                            chain_strict[ps.chain] = 0;
                    }
                    for (auto it = pack_slot.begin(); it != pack_slot.end();) {
                        if (chain_count[it->second.chain] < min_chain) {
                            pack_set.erase(it->first);
                            it = pack_slot.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    for (uint32_t b : dom.order) {
                        auto& emits = blk_pack_emits[b];
                        emits.erase(std::remove_if(emits.begin(), emits.end(),
                                                   [&](const PackEmit& pe) { return !pack_set.count(pe.bid); }),
                                    emits.end());
                    }

                    struct PhiRef2 {
                        uint32_t sb, idx, k;
                    };
                    std::vector<std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>>> reg_uses(nb);
                    std::vector<std::unordered_map<uint32_t, std::vector<PhiRef2>>> phi_uses(nb);
                    for (uint32_t b : dom.order) {
                        const auto& bi = binsts[b];
                        for (uint32_t idx = 0; idx < bi.size(); idx++) {
                            const Iw& iw = bi[idx];
                            if (iw.op() == spv::OpPhi) {
                                for (uint32_t k = 3; k + 1 < iw.wc(); k += 2) {
                                    const uint32_t v = iw.w[k], pl = iw.w[k + 1];
                                    if (!pack_set.count(v) || pl >= cur_b || blk_of[pl] < 0)
                                        continue;
                                    const uint32_t pb = uint32_t(blk_of[pl]);
                                    if (int32_t(pb) != def_blk[v])
                                        phi_uses[pb][v].push_back({b, idx, k});
                                }
                            } else {
                                for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
                                    const uint32_t v = iw.w[k];
                                    if (pack_set.count(v) && int32_t(b) != def_blk[v])
                                        reg_uses[b][v].push_back({idx, k});
                                });
                            }
                        }
                    }

                    const uint32_t c_zero = get_u32_const(0u);
                    std::unordered_map<uint32_t, uint32_t> chain_remote_uses;
                    for (uint32_t b : dom.order) {
                        for (const auto& [v, vec] : reg_uses[b])
                            chain_remote_uses[pack_slot.at(v).chain] += uint32_t(vec.size());
                        for (const auto& [v, vec] : phi_uses[b])
                            chain_remote_uses[pack_slot.at(v).chain] += uint32_t(vec.size());
                    }
                    uint32_t c_sg = 0;
                    if (allow_bf) {
                        for (uint32_t b : dom.order) {
                            if (loop_depth[b] != 0u || !blk_sgu_cf[b])
                                continue;
                            for (size_t pei = 0; pei < blk_pack_emits[b].size(); pei++) {
                                const PackEmit& pe = blk_pack_emits[b][pei];
                                const uint32_t ch = pack_slot.at(pe.bid).chain;
                                const bool is_last = (pei + 1u == blk_pack_emits[b].size()) ||
                                                     (pack_slot.at(blk_pack_emits[b][pei + 1u].bid).chain != ch);
                                if (pe.prev_mask != 0u && is_last && chain_strict[ch] &&
                                    chain_remote_uses[ch] >= kMinBfRemoteUses) {
                                    c_sg = get_u32_const(uint32_t(spv::ScopeSubgroup));
                                    m.capability(spv::CapGroupNonUniform);
                                    m.capability(spv::CapGroupNonUniformBallot);
                                    break;
                                }
                            }
                            if (c_sg != 0u)
                                break;
                        }
                    }

                    bool packed_any = false;
                    for (uint32_t b : dom.order) {
                        const size_t fb = first_body_pos(b), bt = before_term_pos(b);
                        std::vector<std::pair<size_t, std::vector<Iw>>> inserts;

                        std::unordered_set<uint32_t> ubids;
                        for (const auto& [v, _] : reg_uses[b])
                            ubids.insert(v);
                        for (const auto& [v, _] : phi_uses[b])
                            ubids.insert(v);
                        for (uint32_t bid : ubids) {
                            const PackSlot ps = pack_slot.at(bid);
                            auto mit = blk_entry_mask[b].find(ps.chain);
                            if (mit == blk_entry_mask[b].end() || !mit->second)
                                continue;
                            const uint32_t mask_id = mit->second;
                            size_t pos = bt;
                            if (auto it = reg_uses[b].find(bid); it != reg_uses[b].end()) {
                                for (const auto& [idx, _] : it->second)
                                    pos = std::min(pos, size_t(idx));
                            }
                            if (pos < fb)
                                pos = fb;
                            const uint32_t c_bit = get_u32_const(1u << ps.bit);
                            const uint32_t aid = m.id();
                            const uint32_t nb_id = m.id();
                            std::vector<Iw> seq;
                            seq.push_back(Iw{{(5u << 16) | spv::OpBitwiseAnd, t_u32, aid, mask_id, c_bit}});
                            seq.push_back(Iw{{(5u << 16) | spv::OpINotEqual, t_bool, nb_id, aid, c_zero}});
                            if (auto it = reg_uses[b].find(bid); it != reg_uses[b].end())
                                for (const auto& [idx, k] : it->second)
                                    binsts[b][idx].w[k] = nb_id;
                            if (auto it = phi_uses[b].find(bid); it != phi_uses[b].end())
                                for (const PhiRef2& pr : it->second)
                                    binsts[pr.sb][pr.idx].w[pr.k] = nb_id;
                            inserts.push_back({pos, std::move(seq)});
                            packed_any = true;
                        }

                        for (size_t pei = 0; pei < blk_pack_emits[b].size(); pei++) {
                            const PackEmit& pe = blk_pack_emits[b][pei];
                            const uint32_t ch = pack_slot.at(pe.bid).chain;
                            const bool is_last_in_blk_for_chain =
                                (pei + 1u == blk_pack_emits[b].size()) ||
                                (pack_slot.at(blk_pack_emits[b][pei + 1u].bid).chain != ch);
                            const bool use_bf = c_sg != 0u && loop_depth[b] == 0u && blk_sgu_cf[b] &&
                                                pe.prev_mask != 0u && is_last_in_blk_for_chain && chain_strict[ch] &&
                                                chain_remote_uses[ch] >= kMinBfRemoteUses;
                            const uint32_t dp = def_pos[pe.bid];
                            const size_t pos = (binsts[b][dp].op() == spv::OpPhi) ? fb : (size_t(dp) + 1u);
                            const uint32_t c_bit = get_u32_const(1u << pe.bit);
                            std::vector<Iw> seq;
                            if (pe.prev_mask == 0u) {
                                seq.push_back(
                                    Iw{{(6u << 16) | spv::OpSelect, t_u32, pe.new_mask, pe.bid, c_bit, c_zero}});
                            } else if (use_bf) {
                                const uint32_t sid = m.id();
                                const uint32_t oid = m.id();
                                seq.push_back(Iw{{(6u << 16) | spv::OpSelect, t_u32, sid, pe.bid, c_bit, c_zero}});
                                seq.push_back(Iw{{(5u << 16) | spv::OpBitwiseOr, t_u32, oid, pe.prev_mask, sid}});
                                seq.push_back(
                                    Iw{{(5u << 16) | OpGroupNonUniformBroadcastFirst, t_u32, pe.new_mask, c_sg, oid}});
                            } else {
                                const uint32_t sid = m.id();
                                seq.push_back(Iw{{(6u << 16) | spv::OpSelect, t_u32, sid, pe.bid, c_bit, c_zero}});
                                seq.push_back(
                                    Iw{{(5u << 16) | spv::OpBitwiseOr, t_u32, pe.new_mask, pe.prev_mask, sid}});
                            }
                            inserts.push_back({pos, std::move(seq)});
                            packed_any = true;
                        }

                        if (!inserts.empty()) {
                            std::stable_sort(inserts.begin(), inserts.end(),
                                             [](const auto& a, const auto& b2) { return a.first > b2.first; });
                            for (size_t ii = 0; ii < inserts.size();) {
                                const size_t pos = inserts[ii].first;
                                size_t jj = ii + 1;
                                while (jj < inserts.size() && inserts[jj].first == pos)
                                    jj++;
                                std::vector<Iw> merged;
                                for (size_t kk = ii; kk < jj; kk++)
                                    merged.insert(merged.end(), std::make_move_iterator(inserts[kk].second.begin()),
                                                  std::make_move_iterator(inserts[kk].second.end()));
                                binsts[b].insert(binsts[b].begin() + ptrdiff_t(pos),
                                                 std::make_move_iterator(merged.begin()),
                                                 std::make_move_iterator(merged.end()));
                                ii = jj;
                            }
                        }
                    }
                    if (packed_any) {
                        fn_changed = true;
                        refresh_def_pos();
                    }
                }
            }
        };

        run_bool_class(/*want_sgu=*/true);
        run_bool_class(/*want_sgu=*/false);

        if (fn_changed) {
            mod_changed = true;
            if (rebuilt.empty())
                rebuilt.reserve(m.code.size() + 2048);
            rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(emitted_up_to),
                           m.code.begin() + ptrdiff_t(bspans[0].start));
            for (size_t b = 0; b < nb; b++)
                for (const Iw& iw : binsts[b])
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
        info.rebuild_deco_bits(m);
    }
}

} // namespace xlat::ir::spv_opt
