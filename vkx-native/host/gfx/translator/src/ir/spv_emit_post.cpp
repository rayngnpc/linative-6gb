// Core SPIR-V emitter: post-emission SPIR-V module fixups (Vulkan memory model barrier semantics,
// SM120 subgroup reconvergence guard, and post-GVN subgroup exit convergence barrier).
#include "spv_emit_internal.h"
#include "spv_opt_internal.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

namespace {

enum : uint16_t {
    OpMemoryBarrier = 225,
};

bool is_subgroup_nonuniform_op(uint16_t op) {
    // SPIR-V 1.3 GroupNonUniform* (333..366, including QuadBroadcast=365 and QuadSwap=366),
    // RotateKHR (4431), Quad{All,Any}KHR (5110..5111), and PartitionNV (5296).
    return (op >= spv::OpGroupNonUniformElect && op <= spv::OpGroupNonUniformQuadSwap) ||
           op == spv::OpGroupNonUniformRotateKHR || op == spv::OpGroupNonUniformQuadAllKHR ||
           op == spv::OpGroupNonUniformQuadAnyKHR || op == spv::OpGroupNonUniformPartitionNV;
}

bool is_subgroup_value_exchange_op(uint16_t op) {
    // Broadcast(337), BroadcastFirst(338), Shuffle/ShuffleXor/ShuffleUp/ShuffleDown(345..348),
    // QuadBroadcast(365), QuadSwap(366), RotateKHR(4431).
    return op == spv::OpGroupNonUniformBroadcast || op == spv::OpGroupNonUniformBroadcastFirst ||
           (op >= spv::OpGroupNonUniformShuffle && op <= 348u) || op == spv::OpGroupNonUniformQuadBroadcast ||
           op == spv::OpGroupNonUniformQuadSwap || op == spv::OpGroupNonUniformRotateKHR;
}

// Post-GVN safe OpConstant u32 lookup/emission: scans `m.globals` directly so constants pruned by `gvn_dce_module`
// (which does not evict `m.short_` / `m.interned_`) never produce dangling IDs.
uint32_t find_or_emit_u32_const(spv::Module& m, uint32_t t_u32, uint32_t val) {
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16;
        const uint16_t op = uint16_t(m.globals[i] & 0xffffu);
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpConstant && wc == 4 && m.globals[i + 1] == t_u32 && m.globals[i + 3] == val)
            return m.globals[i + 2];
        i += wc;
    }
    const uint32_t cid = m.id();
    spv::Module::put(m.globals, spv::OpConstant, {t_u32, cid, val});
    return cid;
}

// Collect `id_ty` and `int_ty_words` from `m.globals` + `m.code` for accurate OpSwitch literal-width parsing.
void collect_int_ty_words(const spv::Module& m, std::vector<uint32_t>& id_ty, std::vector<uint8_t>& int_ty_words) {
    const uint32_t bound = m.bound;
    id_ty.assign(bound, 0);
    int_ty_words.assign(bound, 1);
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16;
        const uint16_t op = uint16_t(m.globals[i] & 0xffffu);
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpTypeInt && wc >= 4 && m.globals[i + 1] < bound)
            int_ty_words[m.globals[i + 1]] = m.globals[i + 2] > 32u ? 2u : 1u;
        else if (spv_opt::has_result_id(op) && wc >= 3 && m.globals[i + 2] < bound)
            id_ty[m.globals[i + 2]] = m.globals[i + 1];
        i += wc;
    }
    for (size_t i = 0; i < m.code.size();) {
        const uint32_t wc = m.code[i] >> 16;
        const uint16_t op = uint16_t(m.code[i] & 0xffffu);
        if (!wc || i + wc > m.code.size())
            break;
        if (spv_opt::has_result_id(op) && wc >= 3 && m.code[i + 2] < bound)
            id_ty[m.code[i + 2]] = m.code[i + 1];
        i += wc;
    }
}

// Detects whether `fn` has an early return (a bare `OpReturn` targeted by a forward selection/loop merge, conditional
// branch, or switch enclosing a subgroup op / barrier, OR any multi-`OpReturn` function that executes a subgroup op /
// barrier). On NVIDIA Blackwell SM120, NVVM can lower early `OpReturn` to untracked `BRA.U [EXIT]` (omitting `BSSY`
// reconvergence) and then lower subgroup ops/barriers to `WARPSYNC.ALL`, deadlocking the warp (Xid 109 / WDDM TDR).
bool fn_has_early_return_and_subgroup_op(const std::vector<uint32_t>& code, size_t fn_begin, size_t fn_end,
                                         const std::vector<uint32_t>& id_ty, const std::vector<uint8_t>& int_ty_words) {
    std::unordered_map<uint32_t, size_t> bare_ret_pos;
    uint32_t ret_count = 0;
    bool has_subgroup_or_bar = false;
    for (size_t i = fn_begin; i < fn_end;) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > fn_end)
            break;
        if (op == spv::OpReturn)
            ++ret_count;
        if (is_subgroup_nonuniform_op(op) || op == spv::OpControlBarrier)
            has_subgroup_or_bar = true;
        if (op == spv::OpLabel && wc >= 2 && i + wc < fn_end) {
            const uint32_t next_wc = code[i + wc] >> 16;
            const uint16_t next_op = uint16_t(code[i + wc] & 0xffffu);
            if (next_wc >= 1 && next_op == spv::OpReturn)
                bare_ret_pos.emplace(code[i + 1], i);
        }
        i += wc;
    }
    if (!has_subgroup_or_bar)
        return false;
    if (ret_count > 1u)
        return true;
    if (bare_ret_pos.empty())
        return false;

    size_t max_ret_pos = 0;
    auto check_target = [&](uint32_t lbl, size_t pos) {
        if (const auto it = bare_ret_pos.find(lbl); it != bare_ret_pos.end() && it->second > pos)
            max_ret_pos = std::max(max_ret_pos, it->second);
    };
    for (size_t i = fn_begin; i < fn_end;) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > fn_end)
            break;
        if ((op == spv::OpSelectionMerge || op == spv::OpLoopMerge) && wc >= 2) {
            check_target(code[i + 1], i);
        } else if (op == spv::OpBranchConditional && wc >= 4) {
            check_target(code[i + 2], i);
            check_target(code[i + 3], i);
        } else if (op == spv::OpSwitch && wc >= 3) {
            spv_opt::for_each_term_target(code.data() + i, wc, id_ty, int_ty_words,
                                          [&](uint32_t lbl) { check_target(lbl, i); });
        } else if (i < max_ret_pos && (is_subgroup_nonuniform_op(op) || op == spv::OpControlBarrier)) {
            return true;
        }
        i += wc;
    }
    return false;
}

} // namespace

// Under MemoryModelVulkan, upgrade any Acquire/Release/AcquireRelease memory semantics on barriers or atomics emitted
// by stage shells/helpers to include MakeAvailable/MakeVisible so non-private accesses remain strictly ordered.
void patch_vmm_barrier_semantics(SpvEmitCtx& ctx) {
    std::unordered_map<uint32_t, uint32_t> const_u32;
    for (size_t i = 0; i < ctx.m.globals.size();) {
        const uint32_t wc = ctx.m.globals[i] >> 16;
        const uint16_t op = uint16_t(ctx.m.globals[i] & 0xffff);
        if (!wc || i + wc > ctx.m.globals.size())
            break;
        if (op == spv::OpConstant && wc == 4 && ctx.m.globals[i + 1] == ctx.t_u32)
            const_u32[ctx.m.globals[i + 2]] = ctx.m.globals[i + 3];
        i += wc;
    }
    auto upgrade_sem = [&](uint32_t& id) {
        const auto it = const_u32.find(id);
        if (it == const_u32.end())
            return;
        const uint32_t sem = it->second;
        if (!(sem & (spv::MemSemUniformMemory | spv::MemSemWorkgroupMemory | spv::MemSemImageMemory)))
            return;
        uint32_t add = 0;
        if (sem & (spv::MemSemRelease | spv::MemSemAcquireRelease))
            add |= spv::MemSemMakeAvailable;
        if (sem & (spv::MemSemAcquire | spv::MemSemAcquireRelease))
            add |= spv::MemSemMakeVisible;
        if ((sem | add) != sem) {
            const uint32_t nid = ctx.c32(sem | add);
            const_u32[nid] = sem | add;
            id = nid;
        }
    };
    auto patch_stream = [&](std::vector<uint32_t>& code) {
        for (size_t i = 0; i < code.size();) {
            const uint32_t wc = code[i] >> 16;
            const uint16_t op = uint16_t(code[i] & 0xffff);
            if (!wc || i + wc > code.size())
                break;
            if (op == spv::OpControlBarrier && wc >= 4)
                upgrade_sem(code[i + 3]);
            else if (op == OpMemoryBarrier && wc >= 3)
                upgrade_sem(code[i + 2]);
            else if (op == spv::OpAtomicStore && wc >= 4)
                upgrade_sem(code[i + 3]);
            i += wc;
        }
    };
    patch_stream(ctx.m.code);
    patch_stream(ctx.helpers);
}

// On NVIDIA Blackwell SM120 (driver 620.73.04), NVVM's CFG-merging pass can merge two structured selections
// `if (c) { A } ; x = OpGroupNonUniform*(...) ; if (c) { B(x) }` into a single divergent branch, dropping
// `BSYNC.RECONVERGENT` at the merge block and sinking the subgroup op (`WARPSYNC R1; SHFL.IDX`) inside the
// divergent branch while keeping the pre-divergence active mask `R1`, deadlocking the warp (`NVRM: Xid 109`).
// Inserting an execution-only subgroup barrier (`OpControlBarrier(Subgroup, Subgroup, None)`) before the first
// `OpGroupNonUniform*` in an `OpSelectionMerge` merge block when either:
//   (1) the merge block's predecessor selection and own trailing `OpBranchConditional` share the same (or negated)
//       condition SSA value, or
//   (2) the merge block performs a value-exchanging subgroup op (`Shuffle*`/`Broadcast*`/`Quad*`/`RotateKHR`),
// prevents illegal CFG merging and restores `BSYNC.RECONVERGENT` before `WARPSYNC` with zero extra `WARPSYNC`s.
// Without `ModeMaximallyReconvergesKHR`, `OpControlBarrier(Subgroup)` is UB in non-uniform control flow (and causes
// AB-BA `WARPSYNC.ALL` deadlocks when lanes are parked at an outer `BSYNC` or early `EXIT`), so insertion is strictly
// gated on `ModeMaximallyReconvergesKHR` or proven subgroup-uniform control flow (`compute_structured_sgu_cf`).
void guard_subgroup_reconvergence(SpvEmitCtx& ctx, uint32_t body_fn) {
    const std::vector<uint32_t>& code = ctx.m.code;
    std::unordered_map<uint32_t, uint32_t> sel_merge_cond;
    std::unordered_map<uint32_t, uint32_t> not_of;
    std::unordered_set<uint32_t> is_sel_merge;

    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > code.size())
            break;
        if (op == spv::OpLogicalNot && wc == 4) {
            not_of[code[i + 2]] = code[i + 3];
        } else if (op == spv::OpSelectionMerge && wc >= 2) {
            const uint32_t merge_lbl = code[i + 1];
            is_sel_merge.insert(merge_lbl);
            if (i + wc < code.size()) {
                const uint32_t nwc = code[i + wc] >> 16;
                const uint16_t nop = uint16_t(code[i + wc] & 0xffffu);
                if (nop == spv::OpBranchConditional && nwc >= 4)
                    sel_merge_cond[merge_lbl] = code[i + wc + 1];
            }
        }
        i += wc;
    }
    if (is_sel_merge.empty())
        return;

    bool has_max_reconv = false;
    for (size_t i = 0; i < ctx.m.modes.size();) {
        const uint32_t wc = ctx.m.modes[i] >> 16;
        const uint16_t op = uint16_t(ctx.m.modes[i] & 0xffffu);
        if (!wc || i + wc > ctx.m.modes.size())
            break;
        if (op == spv::OpExecutionMode && wc >= 3 && ctx.m.modes[i + 2] == spv::ModeMaximallyReconvergesKHR)
            has_max_reconv = true;
        i += wc;
    }

    std::unordered_set<uint32_t> sgu_cf_labels;
    if (!has_max_reconv) {
        const uint32_t cur_b = ctx.m.bound;
        std::unordered_set<uint32_t> allowed_fns;
        allowed_fns.insert(body_fn);
        for (size_t i = 0; i < ctx.m.entries.size();) {
            const uint32_t wc = ctx.m.entries[i] >> 16;
            const uint16_t op = uint16_t(ctx.m.entries[i] & 0xffffu);
            if (!wc || i + wc > ctx.m.entries.size())
                break;
            if (op == spv::OpEntryPoint && wc >= 3)
                allowed_fns.insert(ctx.m.entries[i + 2]);
            i += wc;
        }
        const std::vector<spv_opt::FnSpan> funcs = spv_opt::collect_spv_funcs(code);
        std::vector<uint8_t> fn_defined, fn_may_term;
        spv_opt::compute_fn_may_term(code, funcs, cur_b, fn_defined, fn_may_term);
        std::vector<uint32_t> id_ty;
        std::vector<uint8_t> int_ty_words;
        collect_int_ty_words(ctx.m, id_ty, int_ty_words);
        std::vector<int32_t> blk_of(cur_b, -1);
        constexpr uint16_t kOpKill = 252;
        constexpr uint16_t kOpTerminateInvocation = 4416;
        for (const spv_opt::FnSpan& fn : funcs) {
            uint32_t cur_fid = 0;
            if (fn.start < fn.end && (code[fn.start] & 0xffffu) == spv::OpFunction && (code[fn.start] >> 16) >= 3)
                cur_fid = code[fn.start + 2];
            if (!allowed_fns.count(cur_fid))
                continue;
            std::vector<spv_opt::BlockSpan> bspans;
            std::vector<uint32_t> flbls;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = code[i] >> 16;
                const uint16_t op = uint16_t(code[i] & 0xffffu);
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpLabel && wc >= 2 && code[i + 1] < cur_b) {
                    if (!bspans.empty())
                        bspans.back().end = i;
                    const uint32_t lbl = code[i + 1];
                    blk_of[lbl] = int32_t(bspans.size());
                    flbls.push_back(lbl);
                    bspans.push_back({i, fn.end});
                } else if (op == spv::OpFunctionEnd && !bspans.empty()) {
                    bspans.back().end = i;
                }
                i += wc;
            }
            const size_t nb = bspans.size();
            if (nb == 0)
                continue;
            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            std::vector<uint32_t> blk_br_cond(nb, 0);
            std::vector<int32_t> blk_merge(nb, -1);
            std::vector<uint8_t> blk_has_kill(nb, 0);
            std::vector<uint8_t> blk_exits(nb, 0);
            for (size_t b = 0; b < nb; ++b) {
                size_t last_inst = bspans[b].start;
                for (size_t i = bspans[b].start; i < bspans[b].end;) {
                    const uint32_t wc = code[i] >> 16;
                    const uint16_t op = uint16_t(code[i] & 0xffffu);
                    if (!wc || i + wc > bspans[b].end)
                        break;
                    last_inst = i;
                    if (op == kOpKill || op == kOpTerminateInvocation || op == spv_opt::OpDemoteToHelperInvocation) {
                        blk_has_kill[b] = 1;
                        blk_exits[b] = 1;
                    } else if (op == spv::OpFunctionCall && wc >= 4) {
                        const uint32_t callee = code[i + 3];
                        if (callee >= cur_b || !fn_defined[callee] || fn_may_term[callee]) {
                            blk_has_kill[b] = 1;
                            blk_exits[b] = 1;
                        }
                    } else if (op == spv::OpReturn || op == spv::OpReturnValue || op == spv::OpUnreachable) {
                        blk_exits[b] = 1;
                    } else if ((op == spv::OpSelectionMerge || op == spv::OpLoopMerge) && wc >= 2 &&
                               code[i + 1] < cur_b && blk_of[code[i + 1]] >= 0) {
                        blk_merge[b] = blk_of[code[i + 1]];
                    } else if ((op == spv::OpBranchConditional && wc >= 4) || (op == spv::OpSwitch && wc >= 3)) {
                        blk_br_cond[b] = code[i + 1];
                    }
                    i += wc;
                }
                if (last_inst < bspans[b].end) {
                    const uint32_t twc = code[last_inst] >> 16;
                    spv_opt::for_each_term_target(code.data() + last_inst, twc, id_ty, int_ty_words, [&](uint32_t lbl) {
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
            const spv_opt::SpvDomTree dom = spv_opt::build_dom_tree(nb, succ, pred);
            const std::vector<uint8_t> blk_sgu_cf = spv_opt::compute_structured_sgu_cf(
                nb, succ, dom, blk_br_cond, blk_merge, blk_has_kill, blk_exits, /*strict_sgu=*/nullptr);
            for (size_t b = 0; b < nb; ++b) {
                if (blk_sgu_cf[b])
                    sgu_cf_labels.insert(flbls[b]);
            }
            for (uint32_t l : flbls)
                blk_of[l] = -1;
        }
    }

    auto canon_cond = [&](uint32_t id) {
        auto it = not_of.find(id);
        return it != not_of.end() ? it->second : id;
    };

    // Collect instruction word offsets where a subgroup OpControlBarrier must be inserted.
    std::vector<size_t> insert_at;
    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > code.size())
            break;
        if (op != spv::OpLabel || wc < 2) {
            i += wc;
            continue;
        }
        const uint32_t lbl = code[i + 1];
        const size_t blk_start = i + wc;
        size_t j = blk_start;
        size_t first_gnu_pos = std::string::npos;
        bool has_cbar_before_gnu = false;
        bool has_val_xchg = false;
        uint32_t term_cond = 0;
        while (j < code.size()) {
            const uint32_t jwc = code[j] >> 16;
            const uint16_t jop = uint16_t(code[j] & 0xffffu);
            if (!jwc || j + jwc > code.size())
                break;
            if (jop == spv::OpLabel || jop == spv::OpFunctionEnd)
                break;
            if (jop == spv::OpControlBarrier && first_gnu_pos == std::string::npos)
                has_cbar_before_gnu = true;
            if (is_subgroup_nonuniform_op(jop)) {
                if (first_gnu_pos == std::string::npos)
                    first_gnu_pos = j;
                if (is_subgroup_value_exchange_op(jop))
                    has_val_xchg = true;
            }
            if (jop == spv::OpBranchConditional && jwc >= 4)
                term_cond = code[j + 1];
            j += jwc;
        }
        if (first_gnu_pos != std::string::npos && !has_cbar_before_gnu && is_sel_merge.count(lbl) &&
            (has_max_reconv || sgu_cf_labels.count(lbl))) {
            bool same_cond = false;
            if (term_cond) {
                if (const auto it = sel_merge_cond.find(lbl); it != sel_merge_cond.end())
                    same_cond = canon_cond(term_cond) == canon_cond(it->second);
            }
            if (same_cond || has_val_xchg)
                insert_at.push_back(first_gnu_pos);
        }
        i = j;
    }
    if (insert_at.empty())
        return;

    const uint32_t c_sg = find_or_emit_u32_const(ctx.m, ctx.t_u32, spv::ScopeSubgroup);
    const uint32_t c_none = find_or_emit_u32_const(ctx.m, ctx.t_u32, 0u);
    const uint32_t bar[4] = {(4u << 16) | spv::OpControlBarrier, c_sg, c_sg, c_none};
    std::vector<uint32_t> rebuilt;
    rebuilt.reserve(code.size() + insert_at.size() * 4);
    size_t prev = 0;
    for (size_t pos : insert_at) {
        rebuilt.insert(rebuilt.end(), code.begin() + ptrdiff_t(prev), code.begin() + ptrdiff_t(pos));
        rebuilt.insert(rebuilt.end(), bar, bar + 4);
        prev = pos;
    }
    rebuilt.insert(rebuilt.end(), code.begin() + ptrdiff_t(prev), code.end());
    ctx.m.code = std::move(rebuilt);
}

// Single post-GVN owner for subgroup exit convergence: when `body_fn` has early returns and executes any subgroup op
// or barrier (including ones introduced by `gvn_spirv_module` or `guard_subgroup_reconvergence`), splice a
// subgroup-scope compiler `OpMemoryBarrier` immediately after `OpFunctionCall ... %body_fn` so NVVM retains structured
// `BSSY` reconvergence across early returns instead of lowering them to early `EXIT` + `WARPSYNC.ALL`. Compiles to
// zero `MEMBAR`/`BAR` hardware instructions on SM120.
void ensure_post_gvn_subgroup_exit_convergence(SpvEmitCtx& ctx, uint32_t body_fn) {
    const std::vector<uint32_t>& code = ctx.m.code;
    size_t fn_begin = 0, fn_end = 0;
    bool found_fn = false;
    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > code.size())
            break;
        if (op == spv::OpFunction && wc >= 3 && code[i + 2] == body_fn) {
            fn_begin = i;
            found_fn = true;
        } else if (found_fn && op == spv::OpFunctionEnd) {
            fn_end = i + wc;
            break;
        }
        i += wc;
    }
    if (!found_fn || fn_end <= fn_begin)
        return;

    std::vector<uint32_t> id_ty;
    std::vector<uint8_t> int_ty_words;
    collect_int_ty_words(ctx.m, id_ty, int_ty_words);
    if (!fn_has_early_return_and_subgroup_op(code, fn_begin, fn_end, id_ty, int_ty_words))
        return;

    std::vector<size_t> splice_at;
    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > code.size())
            break;
        if (op == spv::OpFunctionCall && wc >= 4 && code[i + 3] == body_fn) {
            const size_t next = i + wc;
            bool already_barrier = false;
            if (next < code.size()) {
                const uint16_t nop = uint16_t(code[next] & 0xffffu);
                if (nop == OpMemoryBarrier)
                    already_barrier = true;
            }
            if (!already_barrier)
                splice_at.push_back(next);
        }
        i += wc;
    }
    if (splice_at.empty())
        return;

    const uint32_t c_sg = find_or_emit_u32_const(ctx.m, ctx.t_u32, spv::ScopeSubgroup);
    const uint32_t sem =
        spv::MemSemRelease | spv::MemSemUniformMemory | (ctx.vulkan_memory_model ? spv::MemSemMakeAvailable : 0u);
    const uint32_t c_sem = find_or_emit_u32_const(ctx.m, ctx.t_u32, sem);
    const uint32_t mbar[3] = {(3u << 16) | OpMemoryBarrier, c_sg, c_sem};
    std::vector<uint32_t> rebuilt;
    rebuilt.reserve(code.size() + splice_at.size() * 3);
    size_t prev = 0;
    for (size_t pos : splice_at) {
        rebuilt.insert(rebuilt.end(), code.begin() + ptrdiff_t(prev), code.begin() + ptrdiff_t(pos));
        rebuilt.insert(rebuilt.end(), mbar, mbar + 3);
        prev = pos;
    }
    rebuilt.insert(rebuilt.end(), code.begin() + ptrdiff_t(prev), code.end());
    ctx.m.code = std::move(rebuilt);
}

} // namespace xlat::ir
