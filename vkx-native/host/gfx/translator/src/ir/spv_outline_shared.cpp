// Shared-body outlining emitter: loop-around-switch state machine inside body_fn.
#include "pass_outline.h"
#include "spv_emit.h"
#include "spv_emit_internal.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

// Shared-body outlining emitter: lowers all ir.outlined functions + Op::Call sites into a single loop-around-switch
// state machine inside body_fn with ZERO OpFunctionCall instructions (cannot be inlined by RADV and pays zero call ABI
// overhead on NVIDIA).
void emit_outlined_shared_body(SpvEmitCtx& ctx, StageShell& shell, const std::vector<uint32_t>& body_phi_var,
                               const std::vector<uint8_t>& force, bool all) {
    const IrModule& ir = ctx.ir;
    const size_t nb = ir.blocks.size();
    const size_t ni = ir.insts.size();
    constexpr uint32_t kNo = 0xffffffffu;
    constexpr uint32_t kStateDone = 0xffffffffu;

    const size_t nf = ir.outlined.size();

    // 0a. Classify each outlined function:
    //     - Single-call (K=1) split functions,
    //     - Any outlined function participating in a nested call DAG (contains an Op::Call or is called from another
    //       OutlinedFn — flat shared-body OpSwitch has no call stack), and
    //     - High-call-count hierarchical outlines (>24 total call sites, where shared-body OpSwitch + kill-stores bloat
    //       SPIR-V and defeat per-function compilation)
    //     are emitted in bottom-up topological order as standalone DontInline OpFunctions via
    //     emit_outlined_function_one.
    std::vector<uint32_t> call_count(nf, 0);
    std::vector<uint8_t> calls_other(nf, 0);
    std::vector<uint8_t> called_by_other(nf, 0);
    uint32_t total_calls = 0;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (!(ins.flags & IF_Dead) && ins.op == Op::Call && ins.imm < nf) {
                call_count[size_t(ins.imm)]++;
                total_calls++;
            }
        }
    }
    for (size_t fi = 0; fi < nf; fi++) {
        for (BlockId b : ir.outlined[fi].blocks) {
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::Call && ins.imm < nf) {
                    call_count[size_t(ins.imm)]++;
                    calls_other[fi] = 1;
                    called_by_other[size_t(ins.imm)] = 1;
                    total_calls++;
                }
            }
        }
    }
    const bool force_standalone = total_calls > 24u;
    std::vector<uint8_t> is_dontinline(nf, 0);
    bool any_shared = false;
    for (size_t fi = 0; fi < nf; fi++) {
        if (ir.outlined[fi].blocks.empty())
            continue;
        if (call_count[fi] <= 1u || calls_other[fi] || called_by_other[fi] || force_standalone) {
            is_dontinline[fi] = 1;
            if (!emit_outlined_function_one(ctx, shell, uint32_t(fi), /*save_caller_ssa=*/true))
                return;
        } else {
            any_shared = true;
        }
    }
    if (!any_shared) {
        // Check if monolithic splitting is eligible (body_fn alone); if so, emit under an inner SpillRule so
        // check_spills converges BEFORE split_monolithic_body_spv rewrites ctx.m.code offsets (avoiding stale d.off
        // false positives in the outer check_spills).
        uint32_t live_ir_blks = 0;
        for (BlockId b : ir.rpo)
            if (!ir.blocks[b].dead)
                live_ir_blks++;
        uint32_t min_spv_blks = 4000u;
        if (const uint32_t v = ctx.opts.debug.outline_split_min_blocks)
            min_spv_blks = v; // DebugOptions::kNever: never
        if (live_ir_blks >= min_spv_blks / 2u) {
            const std::vector<uint32_t> entry_code = ctx.m.code;
            const std::vector<uint32_t> entry_block_val = ctx.block_val;
            const std::vector<uint32_t> entry_block_val_gen = ctx.block_val_gen;
            const uint32_t entry_cur_gen = ctx.cur_gen;
            const std::vector<uint32_t> entry_func_vars = ctx.func_var_decls;
            const std::vector<uint32_t> entry_spill_var = ctx.spill_var;
            const auto entry_tuple_vals = ctx.tuple_vals;
            const auto entry_tuple_spill_vars = ctx.tuple_spill_vars;

            std::vector<uint32_t> inner_phi_var = body_phi_var;
            const bool ok = spv_outline_emit_with_spills(ctx, [&](const std::vector<uint8_t>& in_force, bool in_all) {
                clear_outline_image_class_cache(ctx);
                ctx.m.code = entry_code;
                ctx.func_var_decls = entry_func_vars;
                ctx.block_val = entry_block_val;
                ctx.block_val_gen = entry_block_val_gen;
                ctx.cur_gen = entry_cur_gen;
                ctx.spill_var = entry_spill_var;
                ctx.tuple_vals = entry_tuple_vals;
                ctx.tuple_spill_vars = entry_tuple_spill_vars;
                ctx.cur_open = true;
                for (size_t v = 1; v < ni; v++) {
                    if (!in_all && (v >= in_force.size() || !in_force[v]))
                        continue;
                    if (ctx.spill_var[v])
                        continue;
                    const IrInst& ins = ir.insts[v];
                    if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                        continue;
                    if (ins.op == Op::Phi && v < inner_phi_var.size() && inner_phi_var[v])
                        ctx.spill_var[v] = inner_phi_var[v];
                    else if (ins.op != Op::Const32 && ins.op != Op::Const64 && ins.op != Op::ConstBool &&
                             ins.op != Op::MaskConst && ins.op != Op::Undef && ins.op != Op::Entry &&
                             ins.op != Op::MaskEntry && ins.op != Op::Param)
                        ctx.spill_var[v] = ctx.add_func_var(ctx.spv_type(ins.ty));
                }
                emit_structured_cfg(ctx, shell, ctx.g, ctx.s, inner_phi_var, {}, /*reset_guard_counters=*/true);
            });
            if (ok && !ctx.failed)
                split_monolithic_body_spv(ctx);
            return;
        }
        emit_structured_cfg(ctx, shell, ctx.g, ctx.s, body_phi_var, {}, /*reset_guard_counters=*/true);
        return;
    }

    // 0b. Verify no shared-body outlined function contains a nested shared-body Op::Call (depth-1 dispatcher).
    for (size_t fi = 0; fi < nf; fi++) {
        if (is_dontinline[fi])
            continue;
        for (BlockId b : ir.outlined[fi].blocks) {
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if (!(ins.flags & IF_Dead) && ins.op == Op::Call &&
                    (ins.imm >= nf || !is_dontinline[size_t(ins.imm)])) {
                    ctx.fail(Reason::unsupported_construct, ins,
                             "shared-body outlining: nested Op::Call inside outlined function");
                    return;
                }
            }
        }
    }

    // 1. Allocate Phi Function variables for shared-body outlined function blocks (body_fn Phis are already in
    // body_phi_var). Pool fn-local Phi variables by SPIR-V type across all shared-body outlined functions (depth-1:
    // only one runs at a time) and track per-fn local vars so we store OpUndef before loop_hdr and at the end of
    // case_fn[fi], preventing driver mem2reg (RADV NIR / NVIDIA) from turning thousands of fn-local vars into
    // loop-carried Phis at loop_hdr.
    std::vector<uint32_t> all_phi_var = body_phi_var;
    if (all_phi_var.size() < ni)
        all_phi_var.resize(ni, 0);
    std::unordered_map<uint32_t, std::vector<uint32_t>> fn_var_pool;
    std::vector<std::pair<uint32_t, uint32_t>> all_fn_local_vars;
    std::unordered_set<uint32_t> seen_all_fn_v;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> fn_local_vars(nf); // (var_id, spv_ty)
    for (size_t fi = 0; fi < nf; fi++) {
        if (is_dontinline[fi])
            continue;
        const OutlinedFn& fn = ir.outlined[fi];
        std::unordered_map<uint32_t, size_t> used_ty;
        std::unordered_set<uint32_t> seen_v;
        auto rec_v = [&](uint32_t vid, uint32_t sty) {
            if (vid && seen_v.insert(vid).second)
                fn_local_vars[fi].push_back({vid, sty});
            if (vid && seen_all_fn_v.insert(vid).second)
                all_fn_local_vars.push_back({vid, sty});
        };
        auto alloc_pooled = [&](uint32_t sty) -> uint32_t {
            const size_t idx = used_ty[sty]++;
            auto& pool = fn_var_pool[sty];
            if (idx == pool.size())
                pool.push_back(ctx.add_func_var(sty));
            return pool[idx];
        };
        for (BlockId b : fn.blocks) {
            for (ValueId pid : ir.blocks[b].phis) {
                const IrInst& pins = ir.insts[pid];
                if ((pins.flags & IF_Dead) || pins.ty == Ty::Void || pins.ty == Ty::Tuple)
                    continue;
                const uint32_t sty = ctx.spv_type(pins.ty);
                if (!all_phi_var[pid])
                    all_phi_var[pid] = alloc_pooled(sty);
                if (all || (pid < force.size() && force[pid]))
                    ctx.spill_var[pid] = all_phi_var[pid];
                rec_v(all_phi_var[pid], sty);
            }
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                    continue;
                if (ctx.spill_var[id])
                    rec_v(ctx.spill_var[id], ctx.spv_type(ins.ty));
            }
        }
    }

    // 2. Allocate dispatcher state & shared transfer pool (arg_vars, ret_vars, and chunk-entry Phi vars).
    //    At every outer sw_merge -> loop_hdr hop, at most one transfer is in flight (call->fn, fn->resume, or
    //    chunk/resume->chunk), so all three share one type-indexed pool and are killed with OpUndef immediately
    //    after being loaded at the destination case entry.
    const uint32_t v_state = ctx.add_func_var(ctx.t_u32);
    const uint32_t v_ret_state = ctx.add_func_var(ctx.t_u32);
    std::unordered_map<uint32_t, std::vector<uint32_t>> xfer_pool;
    std::vector<std::pair<uint32_t, uint32_t>> all_xfer_vars;
    auto alloc_xfer = [&](std::unordered_map<uint32_t, size_t>& used, uint32_t sty) -> uint32_t {
        const size_t idx = used[sty]++;
        auto& pool = xfer_pool[sty];
        if (idx == pool.size()) {
            const uint32_t vid = ctx.add_func_var(sty);
            pool.push_back(vid);
            all_xfer_vars.push_back({vid, sty});
        }
        return pool[idx];
    };
    std::vector<std::vector<uint32_t>> arg_vars(nf), ret_vars(nf);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> fn_arg_kills(nf), fn_ret_kills(nf);
    for (size_t fi = 0; fi < nf; fi++) {
        if (is_dontinline[fi])
            continue;
        const OutlinedFn& fn = ir.outlined[fi];
        std::unordered_map<uint32_t, size_t> used_arg, used_ret;
        arg_vars[fi].reserve(fn.params.size());
        fn_arg_kills[fi].reserve(fn.params.size());
        for (ValueId p : fn.params) {
            const uint32_t sty = ctx.spv_type(ir.insts[p].ty);
            const uint32_t vid = alloc_xfer(used_arg, sty);
            arg_vars[fi].push_back(vid);
            fn_arg_kills[fi].push_back({vid, sty});
        }
        ret_vars[fi].reserve(fn.ret_tys.size());
        fn_ret_kills[fi].reserve(fn.ret_tys.size());
        for (Ty rt : fn.ret_tys) {
            const uint32_t sty = ctx.spv_type(rt);
            const uint32_t vid = alloc_xfer(used_ret, sty);
            ret_vars[fi].push_back(vid);
            fn_ret_kills[fi].push_back({vid, sty});
        }
    }

    // 3. Locate Op::Call blocks in main CFG.
    std::vector<size_t> call_pos(nb, SIZE_MAX);
    std::vector<uint32_t> call_idx(nb, kNo);
    std::vector<BlockId> call_blocks;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (size_t k = 0; k < B.body.size(); k++) {
            const IrInst& ins = ir.insts[B.body[k]];
            if ((ins.flags & IF_Dead) || ins.op != Op::Call || (ins.imm < nf && is_dontinline[size_t(ins.imm)]))
                continue;
            if (call_pos[b] != SIZE_MAX) {
                ctx.fail(Reason::unsupported_construct, ins, "shared-body outlining: multiple Op::Call in one block");
                return;
            }
            call_pos[b] = k;
            call_idx[b] = uint32_t(call_blocks.size());
            call_blocks.push_back(b);
        }
    }

    // 4. Partition main CFG into disjoint, single-entry, reducible chunks separated at call sites and merges.
    //    When a call block `cb` unconditionally branches to a single-predecessor successor `tgt`, fuse `tgt`'s chunk
    //    directly into `lbl_resume[j]` (is_entry[tgt] == 2) instead of making `tgt` a separate outer OpSwitch case.
    std::vector<BlockId> fused_succ(call_blocks.size(), kNo);
    std::vector<uint8_t> is_entry(nb, 0); // 1 = standalone chunk case, 2 = fused into a resume case
    if (!ir.rpo.empty())
        is_entry[ir.rpo[0]] = 1;
    for (size_t j = 0; j < call_blocks.size(); j++) {
        const BlockId cb = call_blocks[j];
        const IrBlock& B = ir.blocks[cb];
        BlockId fuse_tgt = kNo;
        if (B.term && ir.insts[B.term].op == Op::Branch && B.succs.size() == 1) {
            const BlockId tgt = BlockId(ir.insts[B.term].imm);
            if (tgt < nb && !ir.blocks[tgt].dead && tgt != ir.rpo[0] && is_entry[tgt] == 0) {
                uint32_t live_preds = 0;
                for (BlockId p : ir.blocks[tgt].preds)
                    if (p < nb && !ir.blocks[p].dead)
                        live_preds++;
                if (live_preds == 1)
                    fuse_tgt = tgt;
            }
        }
        if (fuse_tgt != kNo) {
            fused_succ[j] = fuse_tgt;
            is_entry[fuse_tgt] = 2;
        } else {
            for (BlockId s : B.succs)
                if (s < nb && !ir.blocks[s].dead)
                    is_entry[s] = 1;
        }
    }

    std::vector<uint32_t> owner(nb, kNo);
    for (bool restarted = true; restarted;) {
        restarted = false;
        std::fill(owner.begin(), owner.end(), kNo);
        for (BlockId b : ir.rpo)
            if (!ir.blocks[b].dead && is_entry[b])
                owner[b] = b;
        for (bool chg = true; chg && !restarted;) {
            chg = false;
            for (BlockId u : ir.rpo) {
                if (owner[u] == kNo || call_pos[u] != SIZE_MAX)
                    continue;
                for (BlockId v : ir.blocks[u].succs) {
                    if (v >= nb || ir.blocks[v].dead || is_entry[v])
                        continue;
                    if (owner[v] == kNo) {
                        owner[v] = owner[u];
                        chg = true;
                    } else if (owner[v] != owner[u]) {
                        is_entry[v] = 1;
                        restarted = true;
                        break;
                    }
                }
            }
        }
    }

    std::vector<BlockId> chunk_entries;
    std::vector<uint32_t> state_of_entry(nb, kNo);
    for (BlockId b : ir.rpo) {
        if (!ir.blocks[b].dead && is_entry[b] == 1) {
            state_of_entry[b] = uint32_t(chunk_entries.size());
            chunk_entries.push_back(b);
        }
    }
    const uint32_t base_resume_state = uint32_t(chunk_entries.size());
    const uint32_t base_fn_state = base_resume_state + uint32_t(call_blocks.size());
    for (size_t j = 0; j < call_blocks.size(); j++)
        if (fused_succ[j] != kNo)
            state_of_entry[fused_succ[j]] = base_resume_state + uint32_t(j);

    // 4b. Pool chunk-entry Phis into `xfer_pool` and kill them immediately upon loading at the top of `lbl_chunk[ci]`,
    //     preventing hundreds of single-hop entry Phis from staying live across the outer dispatch loop and helpers.
    std::vector<uint32_t> entry_xfer_var(ni, 0);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> entry_phi_kills(chunk_entries.size());
    for (size_t ci = 0; ci < chunk_entries.size(); ci++) {
        const BlockId E = chunk_entries[ci];
        if ((!ir.rpo.empty() && E == ir.rpo[0]) || ir.blocks[E].phis.empty())
            continue;
        bool can_pool = true;
        for (BlockId p : ir.blocks[E].preds) {
            if (p < nb && !ir.blocks[p].dead && call_pos[p] != SIZE_MAX && ir.blocks[p].succs.size() > 1) {
                can_pool = false;
                break;
            }
        }
        if (!can_pool)
            continue;
        std::unordered_map<uint32_t, size_t> used_ep;
        for (ValueId pid : ir.blocks[E].phis) {
            const IrInst& pins = ir.insts[pid];
            if ((pins.flags & IF_Dead) || pid >= all_phi_var.size() || !all_phi_var[pid])
                continue;
            const uint32_t sty = ctx.spv_type(pins.ty);
            const uint32_t vid = alloc_xfer(used_ep, sty);
            entry_xfer_var[pid] = vid;
            entry_phi_kills[ci].push_back({vid, sty});
            all_phi_var[pid] = 0; // loaded & killed at top of lbl_chunk[ci] before emit_chunk_body
        }
    }

    // 5. Pre-spill main-CFG values used in a different switch case (different chunk or post-call resume) so round 0
    //    converges immediately without SpillRule retries, and record inter-case def/use sets for backward liveness
    //    OpUndef kills (keeping live loop-carried Function vars minimal across the outer dispatch loop).
    std::vector<uint8_t> need_spill(ni, 0);
    std::vector<uint32_t> def_case(ni, kNo);
    std::vector<std::vector<uint32_t>> spill_uses(ni);
    {
        auto is_hoisted = [](Op op) {
            return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst ||
                   op == Op::Undef || op == Op::Entry || op == Op::MaskEntry || op == Op::Param;
        };
        // Assign each main-CFG value a "case id": chunk entry state for normal / pre-call, resume state for post-call.
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead || owner[b] == kNo)
                continue;
            const uint32_t cs = state_of_entry[owner[b]];
            const size_t cp = call_pos[b];
            const uint32_t rs = (cp != SIZE_MAX) ? (base_resume_state + call_idx[b]) : cs;
            for (ValueId pid : ir.blocks[b].phis)
                if (!(ir.insts[pid].flags & IF_Dead))
                    def_case[pid] = cs;
            for (size_t k = 0; k < ir.blocks[b].body.size(); k++) {
                const ValueId id = ir.blocks[b].body[k];
                if (!(ir.insts[id].flags & IF_Dead))
                    def_case[id] = (cp != SIZE_MAX && k >= cp) ? rs : cs;
            }
        }
        auto check_use = [&](ValueId v, uint32_t use_case) {
            if (!v || v >= ni || def_case[v] == kNo || def_case[v] == use_case)
                return;
            if (!is_hoisted(ir.insts[v].op)) {
                need_spill[v] = 1;
                auto& uvec = spill_uses[v];
                if (uvec.empty() || uvec.back() != use_case)
                    uvec.push_back(use_case);
            }
        };
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead || owner[b] == kNo)
                continue;
            const uint32_t cs = state_of_entry[owner[b]];
            const size_t cp = call_pos[b];
            const uint32_t rs = (cp != SIZE_MAX) ? (base_resume_state + call_idx[b]) : cs;
            for (ValueId pid : ir.blocks[b].phis) {
                const IrInst& pins = ir.insts[pid];
                if (pins.flags & IF_Dead)
                    continue;
                for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                    const BlockId pr = BlockId(pins.extra[k + 1]);
                    if (pr < nb && !ir.blocks[pr].dead && owner[pr] != kNo) {
                        const uint32_t pr_case =
                            (call_pos[pr] != SIZE_MAX) ? (base_resume_state + call_idx[pr]) : state_of_entry[owner[pr]];
                        check_use(pins.extra[k], pr_case);
                    }
                }
            }
            for (size_t k = 0; k < ir.blocks[b].body.size(); k++) {
                const ValueId id = ir.blocks[b].body[k];
                const IrInst& ins = ir.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                const uint32_t uc = (cp != SIZE_MAX && k > cp) ? rs : cs;
                for (ValueId a : ins.args)
                    check_use(a, uc);
                for (ValueId a : ins.extra)
                    check_use(a, uc);
            }
            if (ir.blocks[b].term) {
                const IrInst& tm = ir.insts[ir.blocks[b].term];
                const uint32_t uc = (cp != SIZE_MAX) ? rs : cs;
                for (ValueId a : tm.args)
                    check_use(a, uc);
                for (ValueId a : tm.extra)
                    check_use(a, uc);
            }
        }
        for (const ShellReturnState& sr : ir.shell_returns) {
            if (sr.block >= nb || ir.blocks[sr.block].dead || owner[sr.block] == kNo)
                continue;
            const uint32_t uc = (call_pos[sr.block] != SIZE_MAX) ? (base_resume_state + call_idx[sr.block])
                                                                 : state_of_entry[owner[sr.block]];
            check_use(sr.exec, uc);
            check_use(sr.scc, uc);
            for (const auto& [r, v] : sr.regs)
                check_use(v, uc);
        }
        for (size_t id = 1; id < ni; id++) {
            if (!need_spill[id] || ctx.spill_var[id])
                continue;
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                continue;
            ctx.spill_var[id] =
                (ins.op == Op::Phi && all_phi_var[id]) ? all_phi_var[id] : ctx.add_func_var(ctx.spv_type(ins.ty));
        }
    }

    // 5b. Inter-case backward liveness over `need_spill` Function variables:
    //     Kill every killable `need_spill` var on entry to `loop_hdr` (none is live before entry), at the exit of any
    //     case where it dies (`(live_in[s] | def[s]) & ~live_out[s]`), and along cross-case edges `s -> t` where it is
    //     live on another branch (`live_out[s] & ~live_in[t]`).
    std::vector<std::pair<uint32_t, uint32_t>> killable_spills; // idx -> (var_id, spv_ty)
    std::vector<std::vector<uint64_t>> case_live_in(base_fn_state), case_live_out(base_fn_state);
    std::vector<std::vector<uint64_t>> case_def_mask(base_fn_state);
    size_t liveness_words = 0;
    {
        std::unordered_map<uint32_t, uint32_t> var_uses;
        std::vector<ValueId> k_ids;
        for (size_t id = 1; id < ni; id++) {
            if (!need_spill[id] || !ctx.spill_var[id] || def_case[id] >= base_fn_state)
                continue;
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Tuple)
                continue;
            // Skip non-pooled chunk-entry Phis whose OpStore lives in predecessor cases rather than def_case[id].
            if (ins.op == Op::Phi && ins.block < nb && is_entry[ins.block] == 1 && !entry_xfer_var[id])
                continue;
            var_uses[ctx.spill_var[id]]++;
            k_ids.push_back(ValueId(id));
        }
        std::vector<ValueId> uniq_ids;
        uniq_ids.reserve(k_ids.size());
        for (ValueId id : k_ids) {
            if (var_uses[ctx.spill_var[id]] == 1) {
                uniq_ids.push_back(id);
                killable_spills.push_back({ctx.spill_var[id], ctx.spv_type(ir.insts[id].ty)});
            }
        }
        const size_t n_sp = uniq_ids.size();
        liveness_words = (n_sp + 63u) / 64u;
        if (liveness_words > 0) {
            std::vector<std::vector<uint32_t>> case_succs(base_fn_state);
            auto add_cedge = [&](uint32_t u, uint32_t v) {
                if (u >= base_fn_state || v >= base_fn_state)
                    return;
                auto& sv = case_succs[u];
                if (std::find(sv.begin(), sv.end(), v) == sv.end())
                    sv.push_back(v);
            };
            for (BlockId b : ir.rpo) {
                if (ir.blocks[b].dead || owner[b] == kNo)
                    continue;
                const uint32_t cs = state_of_entry[owner[b]];
                if (call_pos[b] != SIZE_MAX) {
                    const uint32_t j = call_idx[b];
                    const uint32_t rs = base_resume_state + j;
                    add_cedge(cs, rs);
                    if (fused_succ[j] == kNo) {
                        for (BlockId v : ir.blocks[b].succs)
                            if (v < nb && !ir.blocks[v].dead && state_of_entry[v] < base_fn_state)
                                add_cedge(rs, state_of_entry[v]);
                    }
                } else {
                    for (BlockId v : ir.blocks[b].succs)
                        if (v < nb && !ir.blocks[v].dead && is_entry[v] && state_of_entry[v] < base_fn_state)
                            add_cedge(cs, state_of_entry[v]);
                }
            }

            std::vector<std::vector<uint64_t>> use_m(base_fn_state, std::vector<uint64_t>(liveness_words, 0));
            for (uint32_t s = 0; s < base_fn_state; s++) {
                case_def_mask[s].assign(liveness_words, 0);
                case_live_in[s].assign(liveness_words, 0);
                case_live_out[s].assign(liveness_words, 0);
            }
            for (size_t idx = 0; idx < n_sp; idx++) {
                const ValueId id = uniq_ids[idx];
                const size_t w = idx >> 6;
                const uint64_t bit = 1ull << (idx & 63u);
                case_def_mask[def_case[id]][w] |= bit;
                for (uint32_t uc : spill_uses[id])
                    if (uc < base_fn_state)
                        use_m[uc][w] |= bit;
            }
            for (bool changed = true; changed;) {
                changed = false;
                for (uint32_t s = base_fn_state; s-- > 0;) {
                    for (size_t w = 0; w < liveness_words; w++) {
                        uint64_t lo = 0;
                        for (uint32_t t : case_succs[s])
                            lo |= case_live_in[t][w];
                        const uint64_t li = use_m[s][w] | (lo & ~case_def_mask[s][w]);
                        if (lo != case_live_out[s][w] || li != case_live_in[s][w]) {
                            case_live_out[s][w] = lo;
                            case_live_in[s][w] = li;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    // Helper: write outgoing Phi copies for edge u -> v (using entry_xfer_var when pooled, else all_phi_var).
    auto write_outgoing_phis = [&](BlockId u, BlockId v) {
        if (v >= nb || ir.blocks[v].dead)
            return;
        for (ValueId pid : ir.blocks[v].phis) {
            const IrInst& pins = ir.insts[pid];
            const uint32_t pv = (pid < entry_xfer_var.size() && entry_xfer_var[pid])
                                    ? entry_xfer_var[pid]
                                    : (pid < all_phi_var.size() ? all_phi_var[pid] : 0u);
            if ((pins.flags & IF_Dead) || !pv)
                continue;
            for (size_t k = 0; k + 1 < pins.extra.size(); k += 2) {
                if (BlockId(pins.extra[k + 1]) == u) {
                    ctx.m.op0(spv::OpStore, {pv, ctx.val(pins.extra[k])});
                    break;
                }
            }
        }
    };

    // Track case-local Function variables (indexed by switch case state < base_fn_state, not live across the outer
    // dispatch loop) for OpUndef lifetime kills.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> case_local_vars(base_fn_state);
    {
        std::vector<std::unordered_set<uint32_t>> seen_cv(base_fn_state);
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead || owner[b] == kNo)
                continue;
            const uint32_t ci = state_of_entry[owner[b]];
            if (is_entry[b] != 1) {
                for (ValueId pid : ir.blocks[b].phis) {
                    const IrInst& pins = ir.insts[pid];
                    if ((pins.flags & IF_Dead) || pid >= all_phi_var.size() || !all_phi_var[pid] || need_spill[pid])
                        continue;
                    if (seen_cv[ci].insert(all_phi_var[pid]).second)
                        case_local_vars[ci].push_back({all_phi_var[pid], ctx.spv_type(pins.ty)});
                }
            } else {
                // Pooled chunk-entry Phis whose spill_var is a separate intra-chunk spill var (not need_spill).
                for (ValueId pid : ir.blocks[b].phis) {
                    const IrInst& pins = ir.insts[pid];
                    if ((pins.flags & IF_Dead) || !entry_xfer_var[pid] || !ctx.spill_var[pid] || need_spill[pid])
                        continue;
                    if (seen_cv[ci].insert(ctx.spill_var[pid]).second)
                        case_local_vars[ci].push_back({ctx.spill_var[pid], ctx.spv_type(pins.ty)});
                }
            }
            const size_t cp = call_pos[b];
            const size_t lim = (cp != SIZE_MAX) ? cp : ir.blocks[b].body.size();
            for (size_t k = 0; k < lim; k++) {
                const ValueId id = ir.blocks[b].body[k];
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || !ctx.spill_var[id] || need_spill[id])
                    continue;
                if (seen_cv[ci].insert(ctx.spill_var[id]).second)
                    case_local_vars[ci].push_back({ctx.spill_var[id], ctx.spv_type(ins.ty)});
            }
            if (cp != SIZE_MAX) {
                const uint32_t ri = base_resume_state + call_idx[b];
                for (size_t k = cp + 1; k < ir.blocks[b].body.size(); k++) {
                    const ValueId id = ir.blocks[b].body[k];
                    const IrInst& ins = ir.insts[id];
                    if ((ins.flags & IF_Dead) || !ctx.spill_var[id] || need_spill[id])
                        continue;
                    if (seen_cv[ri].insert(ctx.spill_var[id]).second)
                        case_local_vars[ri].push_back({ctx.spill_var[id], ctx.spv_type(ins.ty)});
                }
            }
        }
        // Add inter-case dead `need_spill` vars to `case_local_vars[s]` so they die immediately at case exit.
        for (uint32_t s = 0; s < base_fn_state && liveness_words > 0; s++) {
            for (size_t w = 0; w < liveness_words; w++) {
                uint64_t dead_here = (case_live_in[s][w] | case_def_mask[s][w]) & ~case_live_out[s][w];
                while (dead_here) {
                    const uint32_t bit = uint32_t(__builtin_ctzll(dead_here));
                    dead_here &= dead_here - 1;
                    const auto [vid, sty] = killable_spills[(w << 6) | bit];
                    if (seen_cv[s].insert(vid).second)
                        case_local_vars[s].push_back({vid, sty});
                }
            }
        }
    }
    auto kill_vars = [&](const std::vector<std::pair<uint32_t, uint32_t>>& vs) {
        for (const auto& [vid, sty] : vs)
            ctx.m.op0(spv::OpStore, {vid, ctx.m.intern(spv::OpUndef, {sty}, true)});
    };
    auto kill_edge_dead = [&](uint32_t src_st, uint32_t dst_st) {
        if (liveness_words == 0 || src_st >= base_fn_state || dst_st >= base_fn_state)
            return;
        for (size_t w = 0; w < liveness_words; w++) {
            uint64_t edge_dead = case_live_out[src_st][w] & ~case_live_in[dst_st][w];
            while (edge_dead) {
                const uint32_t bit = uint32_t(__builtin_ctzll(edge_dead));
                edge_dead &= edge_dead - 1;
                const auto [vid, sty] = killable_spills[(w << 6) | bit];
                ctx.m.op0(spv::OpStore, {vid, ctx.m.intern(spv::OpUndef, {sty}, true)});
            }
        }
    };

    // 6. Initialize guard counters once at body entry, kill case-local/xfer/fn-local/spill vars to OpUndef on loop
    //    entry, then emit outer dispatch loop + OpSwitch.
    if (ctx.v_guard_trips)
        ctx.m.op0(spv::OpStore, {ctx.v_guard_trips, ctx.c32(0)});
    if (ctx.v_guard_pc)
        ctx.m.op0(spv::OpStore, {ctx.v_guard_pc, ctx.c32(0)});
    ctx.m.op0(spv::OpStore, {v_ret_state, ctx.m.intern(spv::OpUndef, {ctx.t_u32}, true)});
    kill_vars(all_xfer_vars);
    kill_vars(all_fn_local_vars);
    kill_vars(killable_spills);
    for (uint32_t ci = 0; ci < base_fn_state; ci++)
        kill_vars(case_local_vars[ci]);

    const uint32_t loop_hdr = ctx.m.id();
    const uint32_t loop_body = ctx.m.id();
    const uint32_t loop_cont = ctx.m.id();
    const uint32_t loop_exit = ctx.m.id();
    const uint32_t sw_default = ctx.m.id();
    const uint32_t sw_merge = ctx.m.id();

    std::vector<uint32_t> lbl_chunk(chunk_entries.size());
    for (size_t k = 0; k < chunk_entries.size(); k++)
        lbl_chunk[k] = ctx.m.id();
    std::vector<uint32_t> lbl_resume(call_blocks.size());
    for (size_t k = 0; k < call_blocks.size(); k++)
        lbl_resume[k] = ctx.m.id();
    std::vector<uint32_t> lbl_fn(nf);
    for (size_t fi = 0; fi < nf; fi++)
        lbl_fn[fi] = ctx.m.id();

    ctx.m.op0(spv::OpStore, {v_state, ctx.c32(ir.rpo.empty() ? kStateDone : state_of_entry[ir.rpo[0]])});
    ctx.m.op0(spv::OpBranch, {loop_hdr});

    ctx.m.label(loop_hdr);
    const uint32_t cur_st = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_state});
    const uint32_t go = ctx.bin_op(spv::OpINotEqual, ctx.t_bool, cur_st, ctx.c32(kStateDone));
    ctx.m.op0(spv::OpLoopMerge, {loop_exit, loop_cont, 0});
    ctx.m.op0(spv::OpBranchConditional, {go, loop_body, loop_exit});

    ctx.m.label(loop_body);
    ctx.m.op0(spv::OpSelectionMerge, {sw_merge, 0});
    {
        std::vector<uint32_t> sw_ops;
        sw_ops.reserve(2 + 2 * (chunk_entries.size() + call_blocks.size() + nf));
        sw_ops.push_back(cur_st);
        sw_ops.push_back(sw_default);
        for (size_t k = 0; k < chunk_entries.size(); k++) {
            sw_ops.push_back(uint32_t(k));
            sw_ops.push_back(lbl_chunk[k]);
        }
        for (size_t k = 0; k < call_blocks.size(); k++) {
            sw_ops.push_back(base_resume_state + uint32_t(k));
            sw_ops.push_back(lbl_resume[k]);
        }
        for (size_t fi = 0; fi < nf; fi++) {
            if (is_dontinline[fi] || ir.outlined[fi].blocks.empty())
                continue;
            sw_ops.push_back(base_fn_state + uint32_t(fi));
            sw_ops.push_back(lbl_fn[fi]);
        }
        spv::Module::put(ctx.m.code, spv::OpSwitch, sw_ops.data(), sw_ops.size());
    }

    ctx.m.label(sw_default);
    ctx.m.op0(spv::OpStore, {v_state, ctx.c32(kStateDone)});
    ctx.m.op0(spv::OpBranch, {sw_merge});

    // Helper: emit a structured sub-CFG chunk rooted at `E` (whose blocks have `owner[b] == E`), killing
    // `case_local_vars[case_st]` upon exit to `sw_merge`. Shared by standalone chunk cases and fused resume cases.
    auto emit_chunk_body = [&](BlockId E, uint32_t case_st) -> bool {
        const BlockId X_chunk = BlockId(nb);
        BlockId next_synth = BlockId(nb + 1);
        std::vector<BlockId> blocks;
        std::vector<std::vector<BlockId>> succs;
        std::unordered_map<BlockId, std::pair<BlockId, BlockId>> stub_edge; // synth_blk -> (u, v)

        blocks.push_back(E);
        for (BlockId b : ir.rpo)
            if (b != E && !ir.blocks[b].dead && owner[b] == E)
                blocks.push_back(b);

        const size_t n_real = blocks.size();
        succs.resize(n_real);
        for (size_t i = 0; i < n_real; i++) {
            const BlockId u = blocks[i];
            const IrBlock& B = ir.blocks[u];
            if (call_pos[u] != SIZE_MAX || (B.term && ir.insts[B.term].op == Op::Return) || B.succs.empty()) {
                succs[i].push_back(X_chunk);
                continue;
            }
            for (BlockId v : B.succs) {
                if (v >= nb || ir.blocks[v].dead)
                    continue;
                if (is_entry[v]) {
                    const BlockId sb = next_synth++;
                    stub_edge[sb] = {u, v};
                    blocks.push_back(sb);
                    succs.push_back({X_chunk});
                    succs[i].push_back(sb);
                } else {
                    succs[i].push_back(v);
                }
            }
            if (succs[i].empty())
                succs[i].push_back(X_chunk);
        }
        blocks.push_back(X_chunk);
        succs.push_back({});

        Cfg chunk_cfg;
        Structure chunk_st;
        if (!build_and_structure_outlined_cfg(ir, ctx.g, blocks, succs, chunk_cfg, chunk_st)) {
            ctx.fail(Reason::unsupported_construct, ir.insts[0],
                     "shared-body outlining: chunk sub-CFG structuring failed");
            return false;
        }

        auto chunk_ret = [&]() {
            kill_vars(case_local_vars[case_st]);
            ctx.m.op0(spv::OpBranch, {sw_merge});
            ctx.cur_open = false;
        };
        auto chunk_node = [&](BlockId b) -> bool {
            if (b == X_chunk)
                return true;
            if (auto sit = stub_edge.find(b); sit != stub_edge.end()) {
                const auto [u, v] = sit->second;
                write_outgoing_phis(u, v);
                kill_edge_dead(case_st, state_of_entry[v]);
                ctx.m.op0(spv::OpStore, {v_state, ctx.c32(state_of_entry[v])});
                return true;
            }
            const IrBlock& B = ir.blocks[b];
            const bool is_cb = call_pos[b] != SIZE_MAX;
            const bool is_ret = B.term && ir.insts[B.term].op == Op::Return;
            if (!is_cb && !is_ret)
                return false;

            ctx.cur_gen++;
            for (ValueId pid : B.phis) {
                const IrInst& pins = ir.insts[pid];
                if ((pins.flags & IF_Dead) || pid >= all_phi_var.size() || !all_phi_var[pid])
                    continue;
                const uint32_t ld = ctx.m.op(spv::OpLoad, ctx.spv_type(pins.ty), {all_phi_var[pid]});
                ctx.block_val[pid] = ld;
                ctx.block_val_gen[pid] = ctx.cur_gen;
            }
            const size_t lim = is_cb ? call_pos[b] : B.body.size();
            for (size_t k = 0; k < lim; k++) {
                const ValueId id = B.body[k];
                const IrInst& ins = ir.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (!emit_ir_inst(ctx, shell, id, ins))
                    return true;
            }
            if (is_cb) {
                const IrInst& call = ir.insts[B.body[call_pos[b]]];
                const uint32_t fi = uint32_t(call.imm);
                for (size_t p = 0; p < call.extra.size(); p++)
                    ctx.m.op0(spv::OpStore, {arg_vars[fi][p], ctx.val(call.extra[p])});
                ctx.m.op0(spv::OpStore, {v_ret_state, ctx.c32(base_resume_state + call_idx[b])});
                ctx.m.op0(spv::OpStore, {v_state, ctx.c32(base_fn_state + fi)});
            } else {
                if (!shell.emit_stage_op(ctx, B.term, ir.insts[B.term]))
                    return true;
                ctx.m.op0(spv::OpStore, {v_state, ctx.c32(kStateDone)});
            }
            return true;
        };

        emit_structured_cfg(ctx, shell, chunk_cfg, chunk_st, all_phi_var, chunk_ret, /*reset_guard_counters=*/false,
                            chunk_node);
        if (ctx.failed)
            return false;
        if (ctx.cur_open) {
            kill_vars(case_local_vars[case_st]);
            ctx.m.op0(spv::OpBranch, {sw_merge});
            ctx.cur_open = false;
        }
        return true;
    };

    // 7. Emit each main-CFG chunk case (loading & immediately killing pooled entry Phis at case entry).
    for (size_t ci = 0; ci < chunk_entries.size(); ci++) {
        const BlockId E = chunk_entries[ci];
        ctx.m.label(lbl_chunk[ci]);
        ctx.cur_open = true;
        ctx.cur_gen++;
        clear_outline_image_class_cache(ctx);
        for (ValueId pid : ir.blocks[E].phis) {
            const IrInst& pins = ir.insts[pid];
            if ((pins.flags & IF_Dead) || !entry_xfer_var[pid])
                continue;
            const uint32_t ld = ctx.m.op(spv::OpLoad, ctx.spv_type(pins.ty), {entry_xfer_var[pid]});
            ctx.set_val(pid, ld);
        }
        kill_vars(entry_phi_kills[ci]);
        if (!emit_chunk_body(E, uint32_t(ci)))
            return;
    }

    // 8. Emit each post-call resume case R_j (fusing its single-predecessor successor chunk when available).
    for (size_t j = 0; j < call_blocks.size(); j++) {
        const BlockId cb = call_blocks[j];
        const IrBlock& B = ir.blocks[cb];
        const size_t cp = call_pos[cb];
        const ValueId call_id = B.body[cp];
        const IrInst& call = ir.insts[call_id];
        const uint32_t fi = uint32_t(call.imm);
        const OutlinedFn& fn = ir.outlined[fi];
        const uint32_t res_st = base_resume_state + uint32_t(j);

        ctx.m.label(lbl_resume[j]);
        ctx.cur_open = true;
        ctx.cur_gen++;
        clear_outline_image_class_cache(ctx);

        if (fn.ret_tys.size() == 1) {
            const uint32_t rv = ctx.m.op(spv::OpLoad, ctx.spv_type(fn.ret_tys[0]), {ret_vars[fi][0]});
            ctx.set_val(call_id, rv);
        } else if (fn.ret_tys.size() > 1) {
            std::vector<uint32_t> elems;
            elems.reserve(fn.ret_tys.size());
            for (size_t r = 0; r < fn.ret_tys.size(); r++)
                elems.push_back(ctx.m.op(spv::OpLoad, ctx.spv_type(fn.ret_tys[r]), {ret_vars[fi][r]}));
            ctx.set_tuple(call_id, elems);
        }
        kill_vars(fn_ret_kills[fi]);

        for (size_t k = cp + 1; k < B.body.size(); k++) {
            const ValueId id = B.body[k];
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (!emit_ir_inst(ctx, shell, id, ins))
                return;
        }

        for (BlockId succ : B.succs)
            write_outgoing_phis(cb, succ);

        if (fused_succ[j] != kNo) {
            if (!emit_chunk_body(fused_succ[j], res_st))
                return;
            continue;
        }

        if (B.term) {
            const IrInst& tm = ir.insts[B.term];
            if (tm.op == Op::Branch) {
                const BlockId tgt = BlockId(tm.imm);
                kill_edge_dead(res_st, state_of_entry[tgt]);
                ctx.m.op0(spv::OpStore, {v_state, ctx.c32(state_of_entry[tgt])});
            } else if (tm.op == Op::CondBranch) {
                const uint32_t st_t = state_of_entry[cbranch_taken(tm.imm)];
                const uint32_t st_f = state_of_entry[cbranch_fall(tm.imm)];
                ctx.m.op0(spv::OpStore,
                          {v_state, ctx.sel(ctx.t_u32, ctx.val(tm.args[0]), ctx.c32(st_t), ctx.c32(st_f))});
            } else if (tm.op == Op::Return) {
                if (!shell.emit_stage_op(ctx, B.term, tm))
                    return;
                ctx.m.op0(spv::OpStore, {v_state, ctx.c32(kStateDone)});
            }
        } else {
            ctx.m.op0(spv::OpStore, {v_state, ctx.c32(kStateDone)});
        }
        kill_vars(case_local_vars[res_st]);
        ctx.m.op0(spv::OpBranch, {sw_merge});
        ctx.cur_open = false;
    }

    // 9. Emit ONE shared copy of each shared-body outlined function as a switch case.
    for (size_t fi = 0; fi < nf; fi++) {
        const OutlinedFn& fn = ir.outlined[fi];
        if (is_dontinline[fi] || fn.blocks.empty())
            continue;
        ctx.m.label(lbl_fn[fi]);
        ctx.cur_open = true;
        ctx.cur_gen++;
        clear_outline_image_class_cache(ctx);

        for (size_t p = 0; p < fn.params.size(); p++) {
            const ValueId pid = fn.params[p];
            ctx.spill_var[pid] = 0; // entry of case dominates all of fn.blocks
            const uint32_t ld = ctx.m.op(spv::OpLoad, ctx.spv_type(ir.insts[pid].ty), {arg_vars[fi][p]});
            ctx.block_val[pid] = ld;
            ctx.block_val_gen[pid] = ctx.cur_gen;
        }
        kill_vars(fn_arg_kills[fi]);

        auto fn_ret = [&]() {
            for (size_t r = 0; r < fn.ret_vals.size(); r++)
                ctx.m.op0(spv::OpStore, {ret_vars[fi][r], ctx.val(fn.ret_vals[r])});
            kill_vars(fn_local_vars[fi]);
            const uint32_t rs = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_ret_state});
            ctx.m.op0(spv::OpStore, {v_ret_state, ctx.m.intern(spv::OpUndef, {ctx.t_u32}, true)});
            ctx.m.op0(spv::OpStore, {v_state, rs});
            ctx.m.op0(spv::OpBranch, {sw_merge});
            ctx.cur_open = false;
        };

        emit_structured_cfg(ctx, shell, fn.cfg, fn.st, all_phi_var, fn_ret, /*reset_guard_counters=*/false);
        if (ctx.failed)
            return;
        if (ctx.cur_open) {
            ctx.m.op0(spv::OpBranch, {sw_merge});
            ctx.cur_open = false;
        }
    }

    // 10. Close switch and outer dispatch loop.
    ctx.m.label(sw_merge);
    ctx.m.op0(spv::OpBranch, {loop_cont});
    ctx.m.label(loop_cont);
    ctx.m.op0(spv::OpBranch, {loop_hdr});
    ctx.m.label(loop_exit);
    ctx.m.op0(spv::OpReturn, {});
    ctx.cur_open = false;
}

} // namespace xlat::ir
