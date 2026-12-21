// SPIR-V emission for outlined DontInline helper functions (pass_outline.cpp -> IrModule::outlined / Op::Call).
// Reuses spv_emit_core.cpp's shared emit_structured_cfg() so outlined loops share loop_guard and loop_guard_faults
// without duplicating any control-flow or guard machinery.
#include "pass_outline.h"
#include "spv_emit.h"
#include "spv_emit_internal.h"
#include "trace.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

namespace {

std::string fn_id_key(uint32_t idx) {
    return "outline.fn." + std::to_string(idx);
}
std::string fn_retty_key(uint32_t idx) {
    return "outline.retty." + std::to_string(idx);
}

} // namespace

// Clear the image writer's per-function class caches so outlined helpers and body_fn never reference each other's
// SSA IDs. (The memory accesses keep none: their descriptors' values are operands.)
void clear_outline_image_class_cache(SpvEmitCtx& ctx) {
    auto is_per_fn_vec = [](const std::string& k) {
        return k.rfind("img.slot_cls:", 0) == 0 || k.rfind("img.cls:", 0) == 0 || k.rfind("img.dom", 0) == 0;
    };
    for (auto it = ctx.writer_vec_cache.begin(); it != ctx.writer_vec_cache.end();) {
        if (is_per_fn_vec(it->first))
            it = ctx.writer_vec_cache.erase(it);
        else
            ++it;
    }
    auto is_per_fn_scalar = [](const std::string& k) { return k.rfind("img.slot_cls:", 0) == 0; };
    for (auto it = ctx.writer_cache.begin(); it != ctx.writer_cache.end();) {
        if (is_per_fn_scalar(it->first))
            it = ctx.writer_cache.erase(it);
        else
            ++it;
    }
}

namespace {

// Plan Function-scope spill variables and Phi variables strictly within one OutlinedFn's block set.
// Under the SpillRule, Phis always get a copy variable (`phi_var`); cross-block SSA values stay plain SSA IDs
// unless `force[v]` (flagged by `check_spills`) or `all` (fallback round) requests a Function variable.
void plan_outlined_spills(SpvEmitCtx& ctx, const OutlinedFn& fn, std::vector<uint32_t>& phi_var,
                          const std::vector<uint8_t>& force, bool all) {
    const IrModule& ir = ctx.ir;
    const size_t ni = ir.insts.size();
    ctx.spill_var.assign(ni, 0);
    ctx.tuple_vals.clear();
    ctx.tuple_spill_vars.clear();
    phi_var.assign(ni, 0);

    for (BlockId b : fn.blocks) {
        const IrBlock& B = ir.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& pins = ir.insts[pid];
            if ((pins.flags & IF_Dead) || pins.ty == Ty::Void || pins.ty == Ty::Tuple)
                continue;
            phi_var[pid] = ctx.add_func_var(ctx.spv_type(pins.ty));
            if (all || (pid < force.size() && force[pid]))
                ctx.spill_var[pid] = phi_var[pid];
        }
    }

    if (!all) {
        for (BlockId b : fn.blocks) {
            const IrBlock& B = ir.blocks[b];
            for (ValueId id : B.body) {
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || id >= force.size() || !force[id] || ctx.spill_var[id])
                    continue;
                if (ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                    continue;
                ctx.spill_var[id] = ctx.add_func_var(ctx.spv_type(ins.ty));
            }
        }
        return;
    }

    // Fallback round (`all == true`): spill every cross-block value used outside its IrBlock.
    std::unordered_set<BlockId> in_fn(fn.blocks.begin(), fn.blocks.end());
    std::unordered_set<ValueId> param_set(fn.params.begin(), fn.params.end());
    std::vector<uint8_t> needs_spill(ni, 0);

    auto mark_if_cross = [&](ValueId v, BlockId use_blk) {
        if (!v || v >= ni || param_set.count(v))
            return;
        const IrInst& def = ir.insts[v];
        if (def.op == Op::Const32 || def.op == Op::Const64 || def.op == Op::ConstBool || def.op == Op::MaskConst ||
            def.op == Op::Undef || def.op == Op::Param)
            return;
        if (!in_fn.count(def.block))
            return;
        if (def.block != use_blk)
            needs_spill[v] = 1;
    };

    for (BlockId b : fn.blocks) {
        const IrBlock& B = ir.blocks[b];
        for (ValueId pid : B.phis) {
            const IrInst& pins = ir.insts[pid];
            if (pins.flags & IF_Dead)
                continue;
            const auto& ex = pins.extra;
            for (size_t k = 0; k + 1 < ex.size(); k += 2) {
                const BlockId pr = BlockId(ex[k + 1]);
                if (in_fn.count(pr))
                    mark_if_cross(ex[k], pr);
            }
        }
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                mark_if_cross(a, b);
            for (ValueId a : ins.extra)
                mark_if_cross(a, b);
        }
        if (B.term) {
            const IrInst& tm = ir.insts[B.term];
            for (ValueId a : tm.args)
                mark_if_cross(a, b);
            for (ValueId a : tm.extra)
                mark_if_cross(a, b);
        }
    }
    if (!fn.blocks.empty()) {
        const BlockId ret_blk = fn.blocks.back();
        for (ValueId rv : fn.ret_vals)
            mark_if_cross(rv, ret_blk);
    }

    for (BlockId b : fn.blocks) {
        const IrBlock& B = ir.blocks[b];
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || !(needs_spill[id] || (id < force.size() && force[id])) || ctx.spill_var[id])
                continue;
            if (ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                continue;
            ctx.spill_var[id] = ctx.add_func_var(ctx.spv_type(ins.ty));
        }
    }
}

} // namespace

bool emit_outlined_function_one(SpvEmitCtx& ctx, StageShell& shell, uint32_t fi, bool save_caller_ssa) {
    const IrModule& ir = ctx.ir;
    const size_t ni = ir.insts.size();
    const OutlinedFn& fn = ir.outlined[fi];
    if (fn.blocks.empty())
        return true;
    if (ctx.writer_cache.count(fn_id_key(fi)))
        return true;

    // Return type: Void, single scalar/mask type, or OpTypeStruct of all return types.
    uint32_t ret_ty = ctx.t_void;
    if (fn.ret_tys.size() == 1) {
        ret_ty = ctx.spv_type(fn.ret_tys[0]);
    } else if (fn.ret_tys.size() > 1) {
        std::vector<uint32_t> fields;
        fields.reserve(fn.ret_tys.size());
        for (Ty t : fn.ret_tys)
            fields.push_back(ctx.spv_type(t));
        ret_ty = ctx.m.intern(spv::OpTypeStruct, fields.data(), fields.size());
    }

    // Function type: (ret_ty, param_tys...). SPIR-V limits OpTypeFunction to <= 255 arguments; when fn.params
    // exceeds 200, pack parameters into chunks of 64 inside OpTypeStruct arguments (transparent to IR).
    constexpr size_t kPackThreshold = 200;
    constexpr size_t kPackChunk = 64;
    const bool packed_params = fn.params.size() > kPackThreshold;
    std::vector<uint32_t> pack_struct_tys;
    std::vector<uint32_t> fn_ty_ops;
    fn_ty_ops.push_back(ret_ty);
    if (!packed_params) {
        fn_ty_ops.reserve(1 + fn.params.size());
        for (ValueId p : fn.params)
            fn_ty_ops.push_back(ctx.spv_type(ir.insts[p].ty));
    } else {
        for (size_t base = 0; base < fn.params.size(); base += kPackChunk) {
            const size_t cnt = std::min(kPackChunk, fn.params.size() - base);
            std::vector<uint32_t> flds;
            flds.reserve(cnt);
            for (size_t k = 0; k < cnt; k++)
                flds.push_back(ctx.spv_type(ir.insts[fn.params[base + k]].ty));
            const uint32_t sty = ctx.m.intern(spv::OpTypeStruct, flds.data(), flds.size());
            pack_struct_tys.push_back(sty);
            fn_ty_ops.push_back(sty);
        }
        ctx.writer_vec_cache["outline.pack." + std::to_string(fi)] = pack_struct_tys;
    }
    const uint32_t t_fn = ctx.m.intern(spv::OpTypeFunction, fn_ty_ops.data(), fn_ty_ops.size());

    const uint32_t spv_fn = ctx.m.id();
    ctx.writer_cache[fn_id_key(fi)] = spv_fn;
    ctx.writer_cache[fn_retty_key(fi)] = ret_ty;

    // Save emitter code stream & per-function state (including entry-materialized SSA IDs when called from body_fn).
    std::vector<uint32_t> saved_code;
    saved_code.swap(ctx.m.code);
    std::vector<uint32_t> saved_func_vars;
    saved_func_vars.swap(ctx.func_var_decls);
    const bool saved_open = ctx.cur_open;
    const uint32_t saved_res_base = ctx.spv_res_base;
    const uint32_t saved_smp_base = ctx.spv_smp_base;
    const uint32_t saved_safe_addr = ctx.spv_safe_addr;
    const uint32_t saved_lane_id = ctx.spv_lane_id;
    const uint32_t saved_v_ladder = ctx.v_ladder;
    ctx.spv_res_base = 0;
    ctx.spv_smp_base = 0;
    ctx.spv_safe_addr = 0;
    ctx.spv_lane_id = 0;

    std::vector<uint32_t> saved_block_val, saved_block_val_gen, saved_spill_var;
    std::unordered_map<ValueId, std::vector<uint32_t>> saved_tuple_vals, saved_tuple_spill_vars;
    const uint32_t saved_cur_gen = ctx.cur_gen;
    if (save_caller_ssa) {
        saved_block_val.swap(ctx.block_val);
        saved_block_val_gen.swap(ctx.block_val_gen);
        saved_spill_var.swap(ctx.spill_var);
        saved_tuple_vals.swap(ctx.tuple_vals);
        saved_tuple_spill_vars.swap(ctx.tuple_spill_vars);
    }
    clear_outline_image_class_cache(ctx);

    size_t var_insert_pos = 0;
    const bool ok = spv_outline_emit_with_spills(ctx, [&](const std::vector<uint8_t>& force, bool all) {
        clear_outline_image_class_cache(ctx);
        ctx.block_val.assign(ni, 0);
        ctx.block_val_gen.assign(ni, 0);
        ctx.cur_gen = 1;

        // FunctionControl DontInline = 0x2.
        ctx.m.op0(spv::OpFunction, {ret_ty, spv_fn, 2u /* DontInline */, t_fn});
        std::vector<uint32_t> pack_spv_params;
        if (!packed_params) {
            for (ValueId p : fn.params) {
                const uint32_t pid = ctx.m.op(spv::OpFunctionParameter, ctx.spv_type(ir.insts[p].ty), {});
                ctx.block_val[p] = pid;
                ctx.block_val_gen[p] = ctx.cur_gen;
            }
        } else {
            pack_spv_params.reserve(pack_struct_tys.size());
            for (uint32_t sty : pack_struct_tys)
                pack_spv_params.push_back(ctx.m.op(spv::OpFunctionParameter, sty, {}));
        }
        ctx.m.label(ctx.m.id());
        ctx.cur_open = true;
        var_insert_pos = ctx.m.code.size();
        if (packed_params) {
            for (size_t base = 0, ci = 0; base < fn.params.size(); base += kPackChunk, ci++) {
                const size_t cnt = std::min(kPackChunk, fn.params.size() - base);
                for (size_t k = 0; k < cnt; k++) {
                    const ValueId p = fn.params[base + k];
                    const uint32_t ext = ctx.m.op(spv::OpCompositeExtract, ctx.spv_type(ir.insts[p].ty),
                                                  {pack_spv_params[ci], uint32_t(k)});
                    ctx.block_val[p] = ext;
                    ctx.block_val_gen[p] = ctx.cur_gen;
                }
            }
        }

        std::vector<uint32_t> phi_var;
        plan_outlined_spills(ctx, fn, phi_var, force, all);
        // Use a per-function Function-scope ladder variable inside each DontInline helper so body_fn's Private
        // v_ladder is neither clobbered across calls nor forced into local memory by NVIDIA's cross-function Private
        // aliasing rules.
        ctx.v_ladder = ctx.add_func_var(ctx.t_u32);

        auto on_return = [&]() {
            if (fn.ret_tys.empty()) {
                ctx.m.op0(spv::OpReturn, {});
            } else if (fn.ret_tys.size() == 1) {
                ctx.m.op0(spv::OpReturnValue, {ctx.val(fn.ret_vals[0])});
            } else {
                std::vector<uint32_t> elems;
                elems.reserve(fn.ret_vals.size());
                for (ValueId rv : fn.ret_vals)
                    elems.push_back(ctx.val(rv));
                const uint32_t st_val = ctx.m.op(spv::OpCompositeConstruct, ret_ty, elems.data(), elems.size());
                ctx.m.op0(spv::OpReturnValue, {st_val});
            }
            ctx.cur_open = false;
        };

        emit_structured_cfg(ctx, shell, fn.cfg, fn.st, phi_var, on_return, /*reset_guard_counters=*/false);
        if (ctx.failed)
            return;
        if (ctx.cur_open)
            ctx.m.op0(spv::OpUnreachable, {});
        ctx.m.op0(spv::OpFunctionEnd, {});
    });

    auto restore_caller = [&]() {
        saved_code.swap(ctx.m.code);
        saved_func_vars.swap(ctx.func_var_decls);
        ctx.cur_open = saved_open;
        ctx.spv_res_base = saved_res_base;
        ctx.spv_smp_base = saved_smp_base;
        ctx.spv_safe_addr = saved_safe_addr;
        ctx.spv_lane_id = saved_lane_id;
        ctx.v_ladder = saved_v_ladder;
        if (save_caller_ssa) {
            saved_block_val.swap(ctx.block_val);
            saved_block_val_gen.swap(ctx.block_val_gen);
            saved_spill_var.swap(ctx.spill_var);
            saved_tuple_vals.swap(ctx.tuple_vals);
            saved_tuple_spill_vars.swap(ctx.tuple_spill_vars);
            ctx.cur_gen = saved_cur_gen;
        } else {
            ctx.block_val.assign(ni, 0);
            ctx.block_val_gen.assign(ni, 0);
            ctx.spill_var.assign(ni, 0);
            ctx.tuple_vals.clear();
            ctx.tuple_spill_vars.clear();
        }
        clear_outline_image_class_cache(ctx);
    };

    if (!ok || ctx.failed) {
        ctx.writer_cache.erase(fn_id_key(fi));
        ctx.writer_cache.erase(fn_retty_key(fi));
        restore_caller();
        return false;
    }

    if (!ctx.func_var_decls.empty())
        ctx.m.code.insert(ctx.m.code.begin() + ptrdiff_t(var_insert_pos), ctx.func_var_decls.begin(),
                          ctx.func_var_decls.end());

    ctx.helpers.insert(ctx.helpers.end(), ctx.m.code.begin(), ctx.m.code.end());
    restore_caller();
    return true;
}

// Monolithic-function SPIR-V pair-splitter: breaks a single huge structured body_fn (e.g. 22813
// CS_ScreenProbes_ActivateRays: 25,654 SPIR-V blocks -> >120 s quadratic compile on RTX 5080) at disjoint clean
// SESE OpSelectionMerge boundaries (~200..650 blocks each) and pairs adjacent spans (S_{2k}, S_{2k+1}) into
// standalone DontInline OpFunctions (`if (which == 0) S_{2k} else S_{2k+1}`, ~400..1,300 blocks each).
// Pairing gives every DontInline helper K=2 genuine distinct call sites (passing literal 0 and 1), which prevents
// NVIDIA's single-caller inliner from folding splits back into body_fn while remaining 100% defined (zero UB) and
// letting RADV constant-fold `which` on inline with zero code duplication.
// Cross-group Function-scope OpVariables (in ctx.func_var_decls) are promoted to Private OpVariables; group-local
// Function variables move into each helper's entry block.
void split_monolithic_body_spv(SpvEmitCtx& ctx) {
    uint32_t min_spv_blks = 4000u;
    if (const uint32_t v = ctx.opts.debug.outline_split_min_blocks) {
        if (v == DebugOptions::kNever)
            return;
        min_spv_blks = v;
    }
    const uint32_t min_span = (min_spv_blks < 4000u) ? std::max(3u, min_spv_blks / 6u) : 400u;
    const uint32_t max_span = (min_spv_blks < 4000u) ? std::max(min_span * 2u, min_spv_blks) : 1500u;

    const std::vector<uint32_t>& code = ctx.m.code;
    struct SpvInst {
        uint16_t op = 0;
        uint32_t off = 0;
        uint32_t wc = 0;
    };
    struct SpvBlk {
        uint32_t lbl = 0;
        std::vector<SpvInst> insts; // starts with OpLabel
    };

    std::vector<SpvInst> fn_head;
    std::vector<SpvBlk> blks;
    std::unordered_map<uint32_t, uint32_t> lbl_idx;
    for (size_t i = 0; i < code.size();) {
        const uint32_t wc = code[i] >> 16;
        const uint16_t op = uint16_t(code[i] & 0xffffu);
        if (!wc || i + wc > code.size())
            return;
        if (op == spv::OpLabel) {
            lbl_idx[code[i + 1]] = uint32_t(blks.size());
            blks.push_back({code[i + 1], {{op, uint32_t(i), wc}}});
        } else if (blks.empty()) {
            fn_head.push_back({op, uint32_t(i), wc});
        } else {
            blks.back().insts.push_back({op, uint32_t(i), wc});
        }
        i += wc;
    }
    const uint32_t nblks = uint32_t(blks.size());
    if (nblks < min_spv_blks)
        return;

    auto has_res_id = [](uint16_t op, uint32_t wc) -> bool {
        if (wc < 3)
            return false;
        switch (op) {
        case 0:    // OpNop
        case 54:   // OpFunction
        case 56:   // OpFunctionEnd
        case 62:   // OpStore
        case 99:   // OpImageWrite
        case 218:  // OpEmitVertex
        case 219:  // OpEndPrimitive
        case 224:  // OpControlBarrier
        case 225:  // OpMemoryBarrier
        case 228:  // OpAtomicStore
        case 246:  // OpLoopMerge
        case 247:  // OpSelectionMerge
        case 248:  // OpLabel
        case 249:  // OpBranch
        case 250:  // OpBranchConditional
        case 251:  // OpSwitch
        case 252:  // OpKill
        case 253:  // OpReturn
        case 254:  // OpReturnValue
        case 255:  // OpUnreachable
        case 4416: // OpTerminateInvocation
        case 5295: // OpSetMeshOutputsEXT
        case 5380: // OpDemoteToHelperInvocation
            return false;
        default:
            return true;
        }
    };

    auto visit_id_ops = [&](uint16_t op, const uint32_t* ws, uint32_t wc, const auto& fn) {
        if (op == spv::OpStore) {
            if (wc >= 3) {
                fn(ws[1]);
                fn(ws[2]);
            }
            return;
        }
        if (op == spv::OpLoad || op == spv::OpCompositeExtract) {
            if (wc >= 4)
                fn(ws[3]);
            return;
        }
        if (op == 82u /* OpCompositeInsert */ || op == 79u /* OpVectorShuffle */) {
            if (wc >= 4)
                fn(ws[3]);
            if (wc >= 5)
                fn(ws[4]);
            return;
        }
        if (op == spv::OpExtInst) {
            for (uint32_t k = 5; k < wc; k++)
                fn(ws[k]);
            return;
        }
        if (op == spv::OpBranchConditional) {
            if (wc >= 2)
                fn(ws[1]);
            return;
        }
        if (op == spv::OpSwitch) {
            if (wc >= 2)
                fn(ws[1]);
            return;
        }
        if (op == spv::OpReturnValue) {
            if (wc >= 2)
                fn(ws[1]);
            return;
        }
        if (op == spv::OpLabel || op == spv::OpBranch || op == spv::OpSelectionMerge || op == spv::OpLoopMerge ||
            op == spv::OpReturn || op == spv::OpUnreachable || op == spv::OpFunction || op == spv::OpFunctionEnd ||
            op == spv::OpVariable || op == 252u || op == 4416u)
            return;
        if (op == 245u /* OpPhi */) {
            for (uint32_t k = 3; k + 1 < wc; k += 2)
                fn(ws[k]);
            return;
        }
        const uint32_t start = has_res_id(op, wc) ? 3u : 1u;
        for (uint32_t k = start; k < wc; k++)
            fn(ws[k]);
    };

    // Build CFG (succs/preds) and dominators on `blks` to verify SSA dominance before splitting.
    std::vector<std::vector<uint32_t>> b_succs(nblks), b_preds(nblks);
    for (uint32_t bi = 0; bi < nblks; bi++) {
        for (const SpvInst& si : blks[bi].insts) {
            const uint32_t* ws = code.data() + si.off;
            if (si.op == spv::OpBranch && si.wc >= 2) {
                if (auto it = lbl_idx.find(ws[1]); it != lbl_idx.end())
                    b_succs[bi].push_back(it->second);
            } else if (si.op == spv::OpBranchConditional && si.wc >= 4) {
                if (auto it = lbl_idx.find(ws[2]); it != lbl_idx.end())
                    b_succs[bi].push_back(it->second);
                if (auto it = lbl_idx.find(ws[3]); it != lbl_idx.end())
                    b_succs[bi].push_back(it->second);
            } else if (si.op == spv::OpSwitch && si.wc >= 3) {
                if (auto it = lbl_idx.find(ws[2]); it != lbl_idx.end())
                    b_succs[bi].push_back(it->second);
                for (uint32_t k = 3; k + 1 < si.wc; k += 2)
                    if (auto it = lbl_idx.find(ws[k + 1]); it != lbl_idx.end())
                        b_succs[bi].push_back(it->second);
            }
        }
        for (uint32_t s : b_succs[bi])
            b_preds[s].push_back(bi);
    }

    // RPO + Cooper-Harvey-Kennedy dominators on `blks`.
    constexpr uint32_t kUndef = 0xffffffffu;
    std::vector<uint32_t> rpo;
    std::vector<uint32_t> rpo_num(nblks, kUndef);
    {
        std::vector<uint8_t> vis(nblks, 0);
        std::vector<std::pair<uint32_t, uint32_t>> st;
        st.push_back({0, 0});
        vis[0] = 1;
        while (!st.empty()) {
            auto [u, idx] = st.back();
            st.pop_back();
            if (idx < b_succs[u].size()) {
                st.push_back({u, idx + 1});
                const uint32_t v = b_succs[u][idx];
                if (!vis[v]) {
                    vis[v] = 1;
                    st.push_back({v, 0});
                }
            } else {
                rpo.push_back(u);
            }
        }
        std::reverse(rpo.begin(), rpo.end());
        for (uint32_t i = 0; i < rpo.size(); i++)
            rpo_num[rpo[i]] = i;
    }
    std::vector<uint32_t> idom(nblks, kUndef);
    idom[0] = 0;
    auto intersect = [&](uint32_t a, uint32_t b) {
        while (a != b) {
            while (rpo_num[a] > rpo_num[b])
                a = idom[a];
            while (rpo_num[b] > rpo_num[a])
                b = idom[b];
        }
        return a;
    };
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t ri = 1; ri < rpo.size(); ri++) {
            const uint32_t b = rpo[ri];
            uint32_t nid = kUndef;
            for (uint32_t p : b_preds[b]) {
                if (idom[p] == kUndef)
                    continue;
                nid = (nid == kUndef) ? p : intersect(p, nid);
            }
            if (nid != kUndef && nid != idom[b]) {
                idom[b] = nid;
                chg = true;
            }
        }
    }
    auto dominates = [&](uint32_t a, uint32_t b) -> bool {
        if (rpo_num[a] == kUndef || rpo_num[b] == kUndef)
            return false;
        while (rpo_num[b] > rpo_num[a])
            b = idom[b];
        return b == a;
    };

    // Map body_fn result IDs -> (def_blk, res_ty).
    const uint32_t bound0 = ctx.m.bound;
    std::vector<int32_t> def_blk(bound0, -1);
    std::vector<uint32_t> res_ty(bound0, 0);
    for (uint32_t bi = 0; bi < nblks; bi++) {
        for (const SpvInst& si : blks[bi].insts) {
            const uint32_t* ws = code.data() + si.off;
            if (has_res_id(si.op, si.wc) && ws[2] < bound0) {
                def_blk[ws[2]] = int32_t(bi);
                res_ty[ws[2]] = ws[1];
            }
        }
    }

    // Abort splitting on this round if ANY SSA use in body_fn is undominated (so check_spills retries cleanly!).
    // An OpPhi (245) operand (val, pred_lbl) is used in its predecessor block, not in `bi`.
    const TraceLog dbg_sp(ctx.opts.debug.outline_log, ctx.opts.debug.trace);
    for (uint32_t bi = 0; bi < nblks; bi++) {
        if (rpo_num[bi] == kUndef)
            continue;
        for (const SpvInst& si : blks[bi].insts) {
            bool bad_dom = false;
            uint32_t bad_u = 0;
            const uint32_t* ws = code.data() + si.off;
            if (si.op == 245u /* OpPhi */) {
                for (uint32_t k = 3; k + 1 < si.wc; k += 2) {
                    const uint32_t u = ws[k];
                    auto pit = lbl_idx.find(ws[k + 1]);
                    if (pit == lbl_idx.end() || rpo_num[pit->second] == kUndef)
                        continue;
                    if (u < bound0 && def_blk[u] >= 0 && !dominates(uint32_t(def_blk[u]), pit->second)) {
                        bad_dom = true;
                        bad_u = u;
                    }
                }
            } else {
                visit_id_ops(si.op, ws, si.wc, [&](uint32_t u) {
                    if (u < bound0 && def_blk[u] >= 0 && !dominates(uint32_t(def_blk[u]), bi)) {
                        bad_dom = true;
                        bad_u = u;
                    }
                });
            }
            if (bad_dom) {
                if (dbg_sp)
                    dbg_sp.printf("[spv_split] abort bad_dom: bi=%u op=%u u=%u def_blk=%d\n", bi, si.op, bad_u,
                                  def_blk[bad_u]);
                return;
            }
        }
    }

    // Parse Function-scope OpVariables from ctx.func_var_decls and map OpTypePointer in ctx.m.globals.
    std::unordered_map<uint32_t, uint32_t> ptr_to_pointee;
    for (size_t i = 0; i < ctx.m.globals.size();) {
        const uint32_t wc = ctx.m.globals[i] >> 16;
        const uint16_t op = uint16_t(ctx.m.globals[i] & 0xffffu);
        if (!wc || i + wc > ctx.m.globals.size())
            break;
        if (op == spv::OpTypePointer && wc >= 4)
            ptr_to_pointee[ctx.m.globals[i + 1]] = ctx.m.globals[i + 3];
        i += wc;
    }
    struct FVarInfo {
        uint32_t ptr_ty = 0;
        uint32_t pointee_ty = 0;
        uint32_t decl_off = 0;
    };
    std::unordered_map<uint32_t, FVarInfo> fvars;
    for (size_t i = 0; i < ctx.func_var_decls.size();) {
        const uint32_t wc = ctx.func_var_decls[i] >> 16;
        const uint16_t op = uint16_t(ctx.func_var_decls[i] & 0xffffu);
        if (!wc || i + wc > ctx.func_var_decls.size())
            break;
        if (op == spv::OpVariable && wc == 4 && ctx.func_var_decls[i + 3] == spv::Function) {
            auto pit = ptr_to_pointee.find(ctx.func_var_decls[i + 1]);
            if (pit != ptr_to_pointee.end())
                fvars[ctx.func_var_decls[i + 2]] = {ctx.func_var_decls[i + 1], pit->second, uint32_t(i)};
        }
        i += wc;
    }

    // Collect candidate OpSelectionMerge spans [lo..hi) in [min_span..max_span] blocks.
    struct SpanCand {
        uint32_t lo = 0, hi = 0;
    };
    std::vector<SpanCand> merges;
    for (uint32_t bi = 1; bi < nblks; bi++) {
        for (const SpvInst& si : blks[bi].insts) {
            if (si.op == spv::OpSelectionMerge && si.wc >= 2) {
                auto it = lbl_idx.find(code[si.off + 1]);
                if (it != lbl_idx.end() && it->second > bi) {
                    const uint32_t sz = it->second - bi;
                    if (sz >= min_span && sz <= max_span)
                        merges.push_back({bi, it->second});
                }
            }
        }
    }
    std::sort(merges.begin(), merges.end(), [](const SpanCand& a, const SpanCand& b) {
        const uint32_t sa = a.hi - a.lo, sb = b.hi - b.lo;
        if (sa != sb)
            return sa > sb;
        return a.lo < b.lo;
    });

    auto is_clean_sese = [&](uint32_t lo, uint32_t hi) -> bool {
        // Reject spans whose entry block `lo` or merge block `hi` contains OpPhi (moving `lo` into a helper or
        // replacing [lo..hi) with one call block changes incoming predecessor labels/counts).
        for (const SpvInst& si : blks[lo].insts)
            if (si.op == 245u /* OpPhi */)
                return false;
        for (const SpvInst& si : blks[hi].insts)
            if (si.op == 245u /* OpPhi */)
                return false;
        for (uint32_t bi = lo; bi < hi; bi++) {
            for (const SpvInst& si : blks[bi].insts) {
                if (si.op == spv::OpReturn || si.op == spv::OpReturnValue || si.op == 252u || si.op == 4416u)
                    return false;
            }
            for (uint32_t s : b_succs[bi])
                if (s < lo || s > hi)
                    return false;
            if (bi > lo) {
                for (uint32_t p : b_preds[bi])
                    if (p < lo || p >= hi)
                        return false;
            }
        }
        return true;
    };

    // Precompute SSA use min/max block to check ssa_in / ssa_out quickly per span.
    std::vector<uint32_t> max_use_blk(bound0, 0);
    for (uint32_t bi = 0; bi < nblks; bi++) {
        for (const SpvInst& si : blks[bi].insts) {
            visit_id_ops(si.op, code.data() + si.off, si.wc, [&](uint32_t u) {
                if (u < bound0 && def_blk[u] >= 0 && bi > max_use_blk[u])
                    max_use_blk[u] = bi;
            });
        }
    }

    struct SelectedSpan {
        uint32_t lo = 0, hi = 0;
        std::vector<uint32_t> ssa_in;
        std::vector<uint32_t> ssa_out;
    };
    std::vector<SelectedSpan> spans;
    std::vector<uint8_t> used_blk(nblks, 0);
    std::vector<uint32_t> seen_mark(bound0, 0);
    uint32_t cur_mark = 0;
    for (const SpanCand& mc : merges) {
        bool overlap = false;
        for (uint32_t bi = mc.lo; bi < mc.hi; bi++)
            if (used_blk[bi]) {
                overlap = true;
                break;
            }
        if (overlap || !is_clean_sese(mc.lo, mc.hi))
            continue;

        SelectedSpan sp{mc.lo, mc.hi, {}, {}};
        ++cur_mark;
        for (uint32_t bi = mc.lo; bi < mc.hi; bi++) {
            for (const SpvInst& si : blks[bi].insts) {
                visit_id_ops(si.op, code.data() + si.off, si.wc, [&](uint32_t u) {
                    if (u < bound0 && def_blk[u] >= 0 && uint32_t(def_blk[u]) < mc.lo && !fvars.count(u) &&
                        seen_mark[u] != cur_mark) {
                        seen_mark[u] = cur_mark;
                        sp.ssa_in.push_back(u);
                    }
                });
            }
        }
        if (sp.ssa_in.size() > 200)
            continue;
        for (uint32_t bi = mc.lo; bi < mc.hi; bi++) {
            for (const SpvInst& si : blks[bi].insts) {
                const uint32_t* ws = code.data() + si.off;
                if (has_res_id(si.op, si.wc) && ws[2] < bound0 && max_use_blk[ws[2]] >= mc.hi)
                    sp.ssa_out.push_back(ws[2]);
            }
        }
        if (sp.ssa_out.size() > 1)
            continue;

        for (uint32_t bi = mc.lo; bi < mc.hi; bi++)
            used_blk[bi] = 1;
        spans.push_back(std::move(sp));
    }
    if (dbg_sp)
        dbg_sp.printf("[spv_split] nblks=%u merges=%zu selected_spans=%zu fvars=%zu\n", nblks, merges.size(),
                      spans.size(), fvars.size());
    if (spans.size() < 2)
        return;

    // Drop the smallest span if odd so every helper pairs exactly 2 spans (K=2 genuine call sites).
    if (spans.size() & 1u)
        spans.pop_back();
    std::sort(spans.begin(), spans.end(), [](const SelectedSpan& a, const SelectedSpan& b) { return a.lo < b.lo; });

    // Pair adjacent spans (2k, 2k+1) that fit within SPIR-V's OpTypeFunction parameter limit.
    std::vector<std::pair<SelectedSpan, SelectedSpan>> pairs;
    pairs.reserve(spans.size() / 2);
    for (size_t i = 0; i + 1 < spans.size(); i += 2) {
        if (1 + spans[i].ssa_in.size() + spans[i + 1].ssa_in.size() > 200)
            continue;
        pairs.push_back({std::move(spans[i]), std::move(spans[i + 1])});
    }
    if (pairs.empty())
        return;

    // Map every block -> helper group index (-1 = body, 0..G-1 = pair index).
    std::vector<int32_t> blk_reg(nblks, -1);
    for (size_t gi = 0; gi < pairs.size(); gi++) {
        for (uint32_t bi = pairs[gi].first.lo; bi < pairs[gi].first.hi; bi++)
            blk_reg[bi] = int32_t(gi);
        for (uint32_t bi = pairs[gi].second.lo; bi < pairs[gi].second.hi; bi++)
            blk_reg[bi] = int32_t(gi);
    }

    // Partition Function OpVariables: >1 group -> promote to Private; 1 group -> move into helper's entry; else keep.
    std::unordered_map<uint32_t, int32_t> fvar_reg; // -2 = multi-group (promote to Private)
    for (uint32_t bi = 0; bi < nblks; bi++) {
        const int32_t rg = blk_reg[bi];
        for (const SpvInst& si : blks[bi].insts) {
            visit_id_ops(si.op, code.data() + si.off, si.wc, [&](uint32_t u) {
                if (!fvars.count(u))
                    return;
                auto [it, ins] = fvar_reg.emplace(u, rg);
                if (!ins && it->second != rg)
                    it->second = -2;
            });
        }
    }
    std::vector<uint32_t> promote_priv;
    std::vector<std::vector<uint32_t>> grp_local_fvars(pairs.size());
    std::unordered_set<uint32_t> removed_fvars;
    for (const auto& [vid, rg] : fvar_reg) {
        if (rg == -2) {
            promote_priv.push_back(vid);
            removed_fvars.insert(vid);
        } else if (rg >= 0) {
            grp_local_fvars[size_t(rg)].push_back(vid);
            removed_fvars.insert(vid);
        }
    }
    std::sort(promote_priv.begin(), promote_priv.end());
    for (uint32_t vid : promote_priv) {
        const uint32_t pptr = ctx.m.t_ptr(spv::Private, fvars[vid].pointee_ty);
        spv::Module::put(ctx.m.globals, spv::OpVariable, {pptr, vid, spv::Private});
        ctx.interface.push_back(vid);
    }
    // Filter removed Function variables out of ctx.func_var_decls.
    {
        std::vector<uint32_t> kept_decls;
        kept_decls.reserve(ctx.func_var_decls.size());
        for (size_t i = 0; i < ctx.func_var_decls.size();) {
            const uint32_t wc = ctx.func_var_decls[i] >> 16;
            const uint16_t op = uint16_t(ctx.func_var_decls[i] & 0xffffu);
            if (!wc || i + wc > ctx.func_var_decls.size())
                break;
            const bool drop = (op == spv::OpVariable && wc == 4 && removed_fvars.count(ctx.func_var_decls[i + 2]));
            if (!drop)
                kept_decls.insert(kept_decls.end(), ctx.func_var_decls.begin() + ptrdiff_t(i),
                                  ctx.func_var_decls.begin() + ptrdiff_t(i + wc));
            i += wc;
        }
        ctx.func_var_decls.swap(kept_decls);
    }

    const uint32_t c_zero = ctx.c32(0u);
    const uint32_t c_one = ctx.c32(1u);
    auto get_undef = [&](uint32_t ty) -> uint32_t { return ctx.m.intern(spv::OpUndef, {ty}, true); };

    std::unordered_map<uint32_t, uint32_t> body_out_remap;
    std::unordered_map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> span_call_words;

    for (size_t gi = 0; gi < pairs.size(); gi++) {
        const SelectedSpan& sp0 = pairs[gi].first;
        const SelectedSpan& sp1 = pairs[gi].second;
        const bool ho0 = !sp0.ssa_out.empty();
        const bool ho1 = !sp1.ssa_out.empty();
        const uint32_t ot0 = ho0 ? res_ty[sp0.ssa_out[0]] : 0u;
        const uint32_t ot1 = ho1 ? res_ty[sp1.ssa_out[0]] : 0u;
        const bool struct_ret = ho0 && ho1 && ot0 != ot1;
        uint32_t ret_ty = ctx.t_void;
        if (struct_ret) {
            const uint32_t flds[2] = {ot0, ot1};
            ret_ty = ctx.m.intern(spv::OpTypeStruct, flds, 2);
        } else if (ho0) {
            ret_ty = ot0;
        } else if (ho1) {
            ret_ty = ot1;
        }

        std::vector<uint32_t> ft_ops;
        ft_ops.reserve(2 + sp0.ssa_in.size() + sp1.ssa_in.size());
        ft_ops.push_back(ret_ty);
        ft_ops.push_back(ctx.t_u32); // `which` selector (0 -> sp0, 1 -> sp1)
        for (uint32_t u : sp0.ssa_in)
            ft_ops.push_back(res_ty[u]);
        for (uint32_t u : sp1.ssa_in)
            ft_ops.push_back(res_ty[u]);
        const uint32_t t_fn = ctx.m.intern(spv::OpTypeFunction, ft_ops.data(), ft_ops.size());
        const uint32_t fn_id = ctx.m.id();

        const uint32_t which_pid = ctx.m.id();
        std::unordered_map<uint32_t, uint32_t> remap0, remap1;
        remap0.reserve(sp0.ssa_in.size() * 2 + 8);
        remap1.reserve(sp1.ssa_in.size() * 2 + 8);
        std::vector<std::pair<uint32_t, uint32_t>> params;
        params.reserve(1 + sp0.ssa_in.size() + sp1.ssa_in.size());
        params.push_back({ctx.t_u32, which_pid});
        for (uint32_t u : sp0.ssa_in) {
            const uint32_t pid = ctx.m.id();
            params.push_back({res_ty[u], pid});
            remap0[u] = pid;
        }
        for (uint32_t u : sp1.ssa_in) {
            const uint32_t pid = ctx.m.id();
            params.push_back({res_ty[u], pid});
            remap1[u] = pid;
        }

        const uint32_t fn_lo0 = ctx.m.id();
        const uint32_t fn_ret0 = ctx.m.id();
        remap0[blks[sp0.lo].lbl] = fn_lo0;
        remap0[blks[sp0.hi].lbl] = fn_ret0;

        const uint32_t fn_lo1 = ctx.m.id();
        const uint32_t fn_ret1 = ctx.m.id();
        remap1[blks[sp1.lo].lbl] = fn_lo1;
        remap1[blks[sp1.hi].lbl] = fn_ret1;

        const uint32_t fn_entry = ctx.m.id();
        const uint32_t fn_merge = ctx.m.id();
        const uint32_t cmp_w = ctx.m.id();

        spv::Module::put(ctx.helpers, spv::OpFunction, {ret_ty, fn_id, 2u /* DontInline */, t_fn});
        for (const auto& [pt, pid] : params)
            spv::Module::put(ctx.helpers, spv::OpFunctionParameter, {pt, pid});
        spv::Module::put(ctx.helpers, spv::OpLabel, {fn_entry});
        for (uint32_t vid : grp_local_fvars[gi])
            spv::Module::put(ctx.helpers, spv::OpVariable, {fvars[vid].ptr_ty, vid, spv::Function});
        spv::Module::put(ctx.helpers, spv::OpIEqual, {ctx.t_bool, cmp_w, which_pid, c_zero});
        spv::Module::put(ctx.helpers, spv::OpSelectionMerge, {fn_merge, 0u});
        spv::Module::put(ctx.helpers, spv::OpBranchConditional, {cmp_w, fn_lo0, fn_lo1});

        auto emit_arm = [&](const SelectedSpan& sp, const std::unordered_map<uint32_t, uint32_t>& remap,
                            uint32_t ret_lbl, bool has_out, bool is_first) {
            std::vector<uint32_t> tmp;
            for (uint32_t bi = sp.lo; bi < sp.hi; bi++) {
                for (const SpvInst& inst : blks[bi].insts) {
                    tmp.assign(code.begin() + ptrdiff_t(inst.off), code.begin() + ptrdiff_t(inst.off + inst.wc));
                    const uint16_t op = inst.op;
                    for (uint32_t k = 1; k < inst.wc; k++) {
                        if (op == spv::OpCompositeExtract && k >= 4)
                            break;
                        if ((op == 82u || op == 79u) && k >= 5)
                            break;
                        if (op == spv::OpExtInst && (k == 3 || k == 4))
                            continue;
                        if (op == spv::OpLoad && k >= 4)
                            break;
                        if (op == spv::OpStore && k >= 3)
                            break;
                        if (op == spv::OpSelectionMerge && k >= 2)
                            break;
                        if (op == spv::OpLoopMerge && k >= 3)
                            break;
                        if (op == spv::OpSwitch && k >= 3 && ((k - 3) & 1u) == 0)
                            continue;
                        if (auto rit = remap.find(tmp[k]); rit != remap.end())
                            tmp[k] = rit->second;
                    }
                    ctx.helpers.insert(ctx.helpers.end(), tmp.begin(), tmp.end());
                }
            }
            spv::Module::put(ctx.helpers, spv::OpLabel, {ret_lbl});
            if (ret_ty == ctx.t_void) {
                spv::Module::put(ctx.helpers, spv::OpReturn, {});
            } else if (struct_ret) {
                const uint32_t st_val = ctx.m.id();
                const uint32_t e0 = is_first ? sp.ssa_out[0] : get_undef(ot0);
                const uint32_t e1 = is_first ? get_undef(ot1) : sp.ssa_out[0];
                spv::Module::put(ctx.helpers, spv::OpCompositeConstruct, {ret_ty, st_val, e0, e1});
                spv::Module::put(ctx.helpers, spv::OpReturnValue, {st_val});
            } else {
                const uint32_t rv = has_out ? sp.ssa_out[0] : get_undef(ret_ty);
                spv::Module::put(ctx.helpers, spv::OpReturnValue, {rv});
            }
        };

        emit_arm(sp0, remap0, fn_ret0, ho0, true);
        emit_arm(sp1, remap1, fn_ret1, ho1, false);
        spv::Module::put(ctx.helpers, spv::OpLabel, {fn_merge});
        spv::Module::put(ctx.helpers, spv::OpUnreachable, {});
        spv::Module::put(ctx.helpers, spv::OpFunctionEnd, {});

        // Emit direct unconditional OpFunctionCall at each span's site in body_fn (zero hot-path branches).
        auto emit_site = [&](const SelectedSpan& sp, uint32_t which_c, bool is_first, bool has_out) {
            const uint32_t call_res = ctx.m.id();
            std::vector<uint32_t> call_ops;
            call_ops.reserve(4 + sp0.ssa_in.size() + sp1.ssa_in.size());
            call_ops.push_back(ret_ty);
            call_ops.push_back(call_res);
            call_ops.push_back(fn_id);
            call_ops.push_back(which_c);
            if (is_first) {
                call_ops.insert(call_ops.end(), sp0.ssa_in.begin(), sp0.ssa_in.end());
                for (uint32_t u : sp1.ssa_in)
                    call_ops.push_back(get_undef(res_ty[u]));
            } else {
                for (uint32_t u : sp0.ssa_in)
                    call_ops.push_back(get_undef(res_ty[u]));
                call_ops.insert(call_ops.end(), sp1.ssa_in.begin(), sp1.ssa_in.end());
            }
            std::vector<uint32_t> cw;
            spv::Module::put(cw, spv::OpLabel, {blks[sp.lo].lbl});
            spv::Module::put(cw, spv::OpFunctionCall, call_ops.data(), call_ops.size());
            if (has_out) {
                if (struct_ret) {
                    const uint32_t ext_id = ctx.m.id();
                    spv::Module::put(cw, spv::OpCompositeExtract,
                                     {res_ty[sp.ssa_out[0]], ext_id, call_res, is_first ? 0u : 1u});
                    body_out_remap[sp.ssa_out[0]] = ext_id;
                } else {
                    body_out_remap[sp.ssa_out[0]] = call_res;
                }
            }
            spv::Module::put(cw, spv::OpBranch, {blks[sp.hi].lbl});
            span_call_words[sp.lo] = {sp.hi, std::move(cw)};
        };

        emit_site(sp0, c_zero, true, ho0);
        emit_site(sp1, c_one, false, ho1);
    }

    // Rebuild ctx.m.code (preserving fn_head + blks[0]'s OpLabel at exact index 7 for spv_emit_core's var_insert_pos!).
    std::vector<uint32_t> new_code;
    new_code.reserve(code.size() / 4 + 4096);
    for (const SpvInst& hi : fn_head)
        new_code.insert(new_code.end(), code.begin() + ptrdiff_t(hi.off), code.begin() + ptrdiff_t(hi.off + hi.wc));

    std::vector<uint32_t> tmp;
    for (uint32_t bi = 0; bi < nblks;) {
        if (auto sit = span_call_words.find(bi); sit != span_call_words.end()) {
            const auto& [hi, cw] = sit->second;
            if (!body_out_remap.empty()) {
                for (size_t i = 0; i < cw.size();) {
                    const uint32_t wc = cw[i] >> 16;
                    const uint16_t op = uint16_t(cw[i] & 0xffffu);
                    tmp.assign(cw.begin() + ptrdiff_t(i), cw.begin() + ptrdiff_t(i + wc));
                    if (op == spv::OpFunctionCall) {
                        for (uint32_t k = 4; k < wc; k++)
                            if (auto rit = body_out_remap.find(tmp[k]); rit != body_out_remap.end())
                                tmp[k] = rit->second;
                    }
                    new_code.insert(new_code.end(), tmp.begin(), tmp.end());
                    i += wc;
                }
            } else {
                new_code.insert(new_code.end(), cw.begin(), cw.end());
            }
            bi = hi;
            continue;
        }

        for (const SpvInst& inst : blks[bi].insts) {
            if (body_out_remap.empty()) {
                new_code.insert(new_code.end(), code.begin() + ptrdiff_t(inst.off),
                                code.begin() + ptrdiff_t(inst.off + inst.wc));
            } else {
                tmp.assign(code.begin() + ptrdiff_t(inst.off), code.begin() + ptrdiff_t(inst.off + inst.wc));
                const uint16_t op = inst.op;
                for (uint32_t k = 1; k < inst.wc; k++) {
                    if (op == spv::OpCompositeExtract && k >= 4)
                        break;
                    if ((op == 82u || op == 79u) && k >= 5)
                        break;
                    if (op == spv::OpExtInst && (k == 3 || k == 4))
                        continue;
                    if (op == spv::OpLoad && k >= 4)
                        break;
                    if (op == spv::OpStore && k >= 3)
                        break;
                    if (op == spv::OpSelectionMerge && k >= 2)
                        break;
                    if (op == spv::OpLoopMerge && k >= 3)
                        break;
                    if (op == spv::OpSwitch && k >= 3 && ((k - 3) & 1u) == 0)
                        continue;
                    if (auto rit = body_out_remap.find(tmp[k]); rit != body_out_remap.end())
                        tmp[k] = rit->second;
                }
                new_code.insert(new_code.end(), tmp.begin(), tmp.end());
            }
        }
        bi++;
    }

    ctx.m.code.swap(new_code);
}

bool emit_outlined_functions(SpvEmitCtx& ctx, StageShell& shell) {
    for (uint32_t fi = 0; fi < ctx.ir.outlined.size(); fi++)
        if (!emit_outlined_function_one(ctx, shell, fi, /*save_caller_ssa=*/false))
            return false;
    return true;
}

bool emit_outlined_call(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    const uint32_t fi = uint32_t(ins.imm);
    if (fi >= ctx.ir.outlined.size())
        return ctx.fail(Reason::unsupported_construct, ins, "Op::Call references out-of-range outlined function");
    const auto fn_it = ctx.writer_cache.find(fn_id_key(fi));
    const auto rt_it = ctx.writer_cache.find(fn_retty_key(fi));
    if (fn_it == ctx.writer_cache.end() || rt_it == ctx.writer_cache.end())
        return ctx.fail(Reason::unsupported_construct, ins, "Op::Call target outlined function was not emitted");

    const OutlinedFn& fn = ctx.ir.outlined[fi];
    std::vector<uint32_t> ops;
    const auto pack_it = ctx.writer_vec_cache.find("outline.pack." + std::to_string(fi));
    if (pack_it == ctx.writer_vec_cache.end()) {
        ops.reserve(1 + ins.extra.size());
        ops.push_back(fn_it->second);
        for (ValueId a : ins.extra)
            ops.push_back(ctx.val(a));
    } else {
        constexpr size_t kPackChunk = 64;
        const auto& pack_tys = pack_it->second;
        ops.reserve(1 + pack_tys.size());
        ops.push_back(fn_it->second);
        for (size_t base = 0, ci = 0; base < ins.extra.size(); base += kPackChunk, ci++) {
            const size_t cnt = std::min(kPackChunk, ins.extra.size() - base);
            std::vector<uint32_t> elems;
            elems.reserve(cnt);
            for (size_t k = 0; k < cnt; k++)
                elems.push_back(ctx.val(ins.extra[base + k]));
            ops.push_back(ctx.m.op(spv::OpCompositeConstruct, pack_tys[ci], elems.data(), elems.size()));
        }
    }

    const uint32_t res = ctx.m.op(spv::OpFunctionCall, rt_it->second, ops.data(), ops.size());
    // An outlined helper may contain v_xchg barriers or loop-guard writes; invalidate block-local spill caches.
    ctx.cur_gen++;

    if (fn.ret_tys.empty())
        return true;
    if (fn.ret_tys.size() == 1) {
        ctx.set_val(id, res);
        return true;
    }
    std::vector<uint32_t> elems;
    elems.reserve(fn.ret_tys.size());
    for (uint32_t k = 0; k < fn.ret_tys.size(); k++)
        elems.push_back(ctx.m.op(spv::OpCompositeExtract, ctx.spv_type(fn.ret_tys[k]), {res, k}));
    ctx.set_tuple(id, elems);
    return true;
}

} // namespace xlat::ir
