// Core SPIR-V emitter for xlat::ir::IrModule:
//   - Stage shell wiring (src/ir/shell.h), single-shot module assembly, and spill-rule retry entry points
//   - Companion units:
//       spv_emit_inst.cpp   (entry materialization, central IR instruction dispatch, fault-ring wrapper)
//       spv_emit_masks.cpp  (lane-only Ty::Mask & 1-hop MaskFromLane -> MaskAny ballot-fusion planning)
//       spv_emit_exec.cpp   (WaveMode::Independent / quad-model exec CFG simplification)
//       spv_emit_post.cpp   (post-emit VMM barrier semantics & SM120 subgroup reconvergence guards)
//       spv_emit_ctx.cpp    (SpvEmitCtx helpers)
//       spv_emit_cfg.cpp    (structured CFG walk)
//       spv_emit_spills.cpp (spill planning & emitted dominance verification)
#include "low_opt.h"
#include "lower.h"
#include "mem_base.h"
#include "pass.h"
#include "shell_mesh.h"
#include "spv_carry_guard.h"
#include "spv_emit_internal.h"
#include "spv_image.h"
#include "spv_image_bounds.h"
#include "spv_range.h"
#include "wave_mode.h"

namespace xlat::ir {

namespace {

void emit_structured_body(SpvEmitCtx& ctx, StageShell& shell) {
    emit_structured_cfg_impl(ctx, shell, ctx.g, ctx.s, t_spill->phi_var, {}, true);
}

// The stage shells (shell.h): a new shell joins with one line here.
std::unique_ptr<StageShell> make_shell(const IrModule& ir) {
    if (ir.compute_shell)
        return make_compute_test_shell();
    if (ir.builder)
        return make_builder_shell();
    switch (ir.stage) {
    case Stage::compute:
        return make_compute_shell();
    case Stage::vertex:
        return make_vertex_shell();
    case Stage::export_vertex:
        return make_export_shell();
    case Stage::geometry:
        return make_geometry_shell();
    case Stage::pixel:
        return make_pixel_shell();
    case Stage::mesh:
        return make_mesh_shell();
    default:
        return nullptr;
    }
}

// Whether the module has the loop guard's variable: under Input::loop_guard always, under loop_guard_faults where a
// loop of the body or of an outlined function is one the guard watches. Every access under an exec is then written
// in a branch that tests the variable too (SpvEmitCtx::exec_guard_begin), which lower_buf.cpp has to know.
bool has_loop_guard_var(const IrModule& ir, const Structure& s, const EmitOptions& opts) {
    if (opts.loop_guard)
        return true;
    if (!opts.loop_guard_faults)
        return false;
    const auto guarded = [&](const Structure& st) {
        for (const Event& e : st.events)
            if (e.kind == Event::open_loop &&
                (opts.guarded_loops.empty() || (e.a < opts.guarded_loops.size() && opts.guarded_loops[e.a] != 0)))
                return true;
        return false;
    };
    if (guarded(s))
        return true;
    for (const OutlinedFn& fn : ir.outlined)
        if (guarded(fn.st))
            return true;
    return false;
}

// Returns true iff every live memory access in `program` derives solely from descriptors, root tables, sampler heap,
// or the program's own code table (no range-table lookups, no raw 64-bit pointer chasing, no global/BVH addresses).
bool compute_all_addresses_from_descriptors(const IrModule& program, const Description& desc) {
    if (program.compute_shell || program.builder || desc.has_global_store || !(program.passes_run & Pass_Origins))
        return false;
    auto check_block = [&](BlockId b) -> bool {
        if (b >= program.blocks.size())
            return true;
        for (ValueId id : program.blocks[b].body) {
            if (!id || id >= program.insts.size())
                continue;
            const IrInst& ins = program.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::GlobalLoad: {
                const auto it = program.mem_origins.find(id);
                if (it == program.mem_origins.end() || it->second.kind != 3)
                    return false;
                break;
            }
            case Op::GlobalStore:
            case Op::GlobalAtomic:
            case Op::BvhIntersect:
                return false;
            case Op::SLoad: {
                if (program.stage == Stage::geometry && mem::driver_record_hi(program, ins.args[1]))
                    break;
                const auto it = program.mem_origins.find(id);
                if (it == program.mem_origins.end() || (it->second.kind != 1 && it->second.kind != 3))
                    return false;
                break;
            }
            case Op::SBufferLoad:
            case Op::BufLoad:
            case Op::BufStore:
            case Op::BufLoadFmt:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
                if (!(ins.flags & IF_RangeDirect))
                    return false;
                break;
            default:
                break;
            }
        }
        return true;
    };
    for (BlockId b : program.rpo)
        if (b < program.blocks.size() && !program.blocks[b].dead && !check_block(b))
            return false;
    for (const OutlinedFn& fn : program.outlined)
        for (BlockId b : fn.blocks)
            if (!check_block(b))
                return false;
    return true;
}

// Count live non-null exports whose enabled channel values transitively depend on an unwritten register
// (Op::Undef -> shell zero; matches today's derivative_leftover_exports diagnostic, unit.cpp:1278).
uint32_t count_undef_tainted_exports(const IrModule& ir) {
    const size_t ni = ir.insts.size();
    std::vector<uint8_t> undef_taint(ni, 0);
    bool has_undef = false;
    for (size_t i = 1; i < ni; i++) {
        const IrInst& ins = ir.insts[i];
        if (!(ins.flags & IF_Dead) && ins.op == Op::Undef && ins.ty != Ty::Mask && ins.ty != Ty::B1 &&
            ins.ty != Ty::Void) {
            undef_taint[i] = 1;
            has_undef = true;
        }
    }
    if (!has_undef)
        return 0;

    for (bool changed = true; changed;) {
        changed = false;
        for (BlockId b : ir.rpo) {
            const IrBlock& B = ir.blocks[b];
            if (B.dead)
                continue;
            for (ValueId pid : B.phis) {
                if (undef_taint[pid] || (ir.insts[pid].flags & IF_Dead))
                    continue;
                const auto& ex = ir.insts[pid].extra;
                for (size_t k = 0; k < ex.size(); k += 2) {
                    if (ex[k] < ni && undef_taint[ex[k]]) {
                        undef_taint[pid] = 1;
                        changed = true;
                        break;
                    }
                }
            }
            for (ValueId id : B.body) {
                if (undef_taint[id])
                    continue;
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask || ins.ty == Ty::B1 ||
                    ins.op == Op::Entry || ins.op == Op::Const32 || ins.op == Op::Const64 || ins.op == Op::ConstBool ||
                    ins.op == Op::MaskConst || ins.op == Op::MaskEntry || ins.op == Op::SLoad ||
                    ins.op == Op::SBufferLoad || ins.op == Op::UboLoad || ins.op == Op::BufLoad ||
                    ins.op == Op::BufLoadFmt || ins.op == Op::GlobalLoad || ins.op == Op::LdsRead ||
                    ins.op == Op::LowLdsLoad || ins.op == Op::LowMemLoad || ins.op == Op::LowBlockLoad ||
                    ins.op == Op::LowGuardedLoad || ins.op == Op::LowLimitLoad || ins.op == Op::LowBufLoad ||
                    ins.op == Op::LowBufLoadFmt || ins.op == Op::LowCodeLoad || ins.op == Op::LowCbvLoad ||
                    ins.op == Op::LowSsboLoad || ins.op == Op::LowSlotLoad || ins.op == Op::LowFmtLoadFn ||
                    ins.op == Op::LowFmtLoadConst || ins.op == Op::LowTexelLoad || ins.op == Op::ImgSample ||
                    ins.op == Op::ImgLoad || ins.op == Op::ImgGetResinfo || ins.op == Op::LowImgLoad ||
                    ins.op == Op::LowImgSample || ins.op == Op::LowImgGather || ins.op == Op::LowImgResinfo ||
                    ins.op == Op::BvhIntersect || ins.op == Op::RayQuery || ins.op == Op::RayQueryInit ||
                    ins.op == Op::RayQueryProceed || ins.op == Op::RayQueryConfirm || ins.op == Op::RayQueryInfo ||
                    ins.op == Op::VertexFetch || ins.op == Op::InterpP1 || ins.op == Op::InterpP2 ||
                    ins.op == Op::InterpMov || ins.op == Op::InterpP1llF16 || ins.op == Op::InterpP2F16 ||
                    ins.op == Op::InterpAttr)
                    continue;
                bool t = false;
                if (ins.op == Op::LaneSelect || ins.op == Op::Select) {
                    t = (ins.args[1] < ni && undef_taint[ins.args[1]]) ||
                        (ins.args[2] < ni && undef_taint[ins.args[2]]);
                } else {
                    for (ValueId a : ins.args)
                        if (a && a < ni && undef_taint[a])
                            t = true;
                }
                if (t) {
                    undef_taint[id] = 1;
                    changed = true;
                }
            }
        }
    }
    uint32_t exp_cnt = 0;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::Export || exp_tgt(ins.imm) == 9)
                continue;
            const uint32_t en = exp_en(ins.imm);
            const bool compr = exp_compr(ins.imm);
            bool t = false;
            for (uint32_t k = 0; k < 4; k++) {
                if (!(en >> k & 1))
                    continue;
                const ValueId a = ins.args[compr ? (k & ~1u) : k];
                if (a && a < ni && undef_taint[a])
                    t = true;
            }
            if (t)
                exp_cnt++;
        }
    }
    return exp_cnt;
}

bool emit_once(const IrModule& ir, const IrModule& program, const Cfg& g, const Structure& s, const EmitOptions& opts,
               std::span<const RootImageClassFact> root_facts, std::span<const RootBufferMetaFact> root_buf_facts,
               std::span<const RootImageMetaFact> root_img_meta_facts, const WaveModeDecision& wm, Output& out,
               SpillRule& rule) {
    out.spirv.clear();
    out.refusal = {};
    out.desc = {};
    out.desc.stage = ir.stage;
    for (ValueId load_id : ir.sw_tlas_header_loads) {
        if (load_id < ir.insts.size() && !(ir.insts[load_id].flags & IF_Dead)) {
            const BlockId blk = ir.insts[load_id].block;
            if (blk < ir.blocks.size() && !ir.blocks[blk].dead) {
                out.desc.has_sw_tlas_header_load = true;
                break;
            }
        }
    }

    std::unique_ptr<StageShell> shell = make_shell(ir);
    if (!shell) {
        out.refusal = {Reason::unsupported_stage,
                       0,
                       {},
                       std::string("IR SPIR-V emitter: no shell yet for stage ") + std::to_string(int(ir.stage)) +
                           (ir.builder ? " (the builder's launch)" : "")};
        return false;
    }

    SpvEmitCtx ctx(ir, g, s, opts, out.desc, out.refusal);
    ctx.program = &program;
    ctx.vulkan_memory_model = opts.caps.vulkan_memory_model;
    if (opts.fast_math >= 2) {
        ctx.allow_fp_contraction = true;
    } else if (opts.fast_math >= 1 || ctx.native_pc_fp()) {
        bool has_frag_depth = false;
        if (ir.stage == Stage::pixel) {
            for (const SigElement& e : ir.osg) {
                if (e.system_value == 65 || e.system_value == 67 || e.system_value == 68) {
                    has_frag_depth = true;
                    break;
                }
            }
            if (!has_frag_depth) {
                for (size_t i = 1; i < ir.insts.size(); i++) {
                    const IrInst& ins = ir.insts[i];
                    if (!(ins.flags & IF_Dead) && ins.op == Op::Export && exp_tgt(ins.imm) == 8) {
                        has_frag_depth = true;
                        break;
                    }
                }
            }
        }
        ctx.allow_fp_contraction = ir.stage == Stage::compute || (ir.stage == Stage::pixel && !has_frag_depth);
    }
    if (!root_facts.empty())
        image::set_root_image_classes(ctx, root_facts);
    if (!root_buf_facts.empty())
        mem::set_root_buffer_meta(ctx, root_buf_facts);
    if (!root_img_meta_facts.empty())
        image::set_root_image_meta(ctx, root_img_meta_facts);
    ctx.wave_mode = wm.mode;
    out.desc.subgroup_early_outs = wm.subgroup_early_outs;
    for (ValueId v : wm.own_lane) // the vertex rule's own-lane reads and votes, by offset (tests/vertex_neighbours.py)
        out.desc.own_lane_reads.push_back(ir.insts[v].orig_pc);
    for (ValueId v : wm.own_lane_votes)
        out.desc.own_lane_votes.push_back(ir.insts[v].orig_pc);
    if (!wm.half_local.empty()) { // the stage rule's own-half values (wave_mode.h): no cross-half exchange for them
        ctx.half_local.assign(ir.insts.size(), 0);
        for (ValueId v : wm.half_local)
            if (v < ctx.half_local.size())
                ctx.half_local[v] = 1;
    }
    if (!wm.own_lane.empty()) { // the stage rule's own-lane reads (wave_mode.h): own operand in Independent only
        ctx.own_lane.assign(ir.insts.size(), 0);
        for (ValueId v : wm.own_lane)
            if (v < ctx.own_lane.size())
                ctx.own_lane[v] = 1;
    }

    // Core types & capabilities
    ctx.t_void = ctx.m.t_void();
    ctx.t_bool = ctx.m.t_bool();
    ctx.t_u32 = ctx.m.t_u32();
    ctx.t_i32 = ctx.m.t_i32();
    ctx.t_u64 = ctx.m.t_u64();
    ctx.t_f32 = ctx.m.t_f32();
    ctx.t_fn_void = ctx.m.t_fn(ctx.t_void);

    ctx.m.capability(spv::CapShader);
    ctx.m.capability(spv::CapInt64);
    if (!opts.caps.float_controls2 && !opts.fast_math)
        ctx.m.capability(spv::CapSignedZeroInfNanPreserve);
    ctx.require_feature(feat_int64);
    ctx.v_ladder = ctx.add_private_var(ctx.t_u32); // the structured walk's (reset in the body)
    const bool guard_ring = !opts.loop_guard && has_loop_guard_var(ir, s, opts);
    if (opts.loop_guard || guard_ring) {
        // starts false: a Private variable without an initializer is undefined (NVIDIA's is not 0)
        ctx.v_guard_tripped = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpVariable,
                         {ctx.m.t_ptr(spv::Private, ctx.t_bool), ctx.v_guard_tripped, spv::Private, ctx.cbool(false)});
        ctx.interface.push_back(ctx.v_guard_tripped);
        ctx.v_guard_trips = ctx.add_private_var(ctx.t_u32);
        if (opts.loop_guard) {
            ctx.sc_guard_lo = ctx.m.id();
            ctx.sc_guard_hi = ctx.m.id();
            spv::Module::put(ctx.m.globals, spv::OpSpecConstant, {ctx.t_u32, ctx.sc_guard_lo, 0});
            spv::Module::put(ctx.m.globals, spv::OpSpecConstant, {ctx.t_u32, ctx.sc_guard_hi, 0});
            ctx.m.decorate(ctx.sc_guard_lo, spv::DecSpecId, {1002});
            ctx.m.decorate(ctx.sc_guard_hi, spv::DecSpecId, {1003});
        } else {
            ctx.v_guard_pc = ctx.add_private_var(ctx.t_u32);
        }
    }
    shell->declare_vars(ctx);

    {
        ctx.carry_out_used.assign(ir.insts.size(), 0);
        for (BlockId b : ir.rpo) {
            if (ir.blocks[b].dead)
                continue;
            for (ValueId id : ir.blocks[b].body) {
                const IrInst& ins = ir.insts[id];
                if ((ins.flags & IF_Dead) || ins.op != Op::Extract || ins.sub != 1)
                    continue;
                if (ins.args[0] < ctx.carry_out_used.size())
                    ctx.carry_out_used[ins.args[0]] = 1;
            }
        }
    }

    plan_lane_only_masks(ctx);

    const bool shared_body_outline = !ir.outlined.empty() && opts.debug.outline_shared;
    if (!ir.outlined.empty() && !shared_body_outline && !emit_outlined_functions(ctx, *shell))
        return false;

    // Plan Function-scope variables for Phis and cross-block values
    plan_spills(ctx, rule);

    // Emit body function
    const size_t body_begin = ctx.m.code.size();
    const uint32_t body_fn = ctx.m.id();
    ctx.m.op0(spv::OpFunction, {ctx.t_void, body_fn, 0, ctx.t_fn_void});
    ctx.m.label(ctx.m.id());
    const size_t var_insert_pos = ctx.m.code.size();

    materialize_entries(ctx, *shell);
    if (!ctx.failed) {
        plan_descriptor_bindings(ctx);
        if (shared_body_outline)
            emit_outlined_shared_body(ctx, *shell, rule.phi_var, rule.force, rule.all);
        else
            emit_structured_body(ctx, *shell);
    }
    if (ctx.failed)
        return false;

    if (ctx.cur_open)
        ctx.m.op0(spv::OpUnreachable, {});
    ctx.m.op0(spv::OpFunctionEnd, {});
    check_spills(ctx, body_begin, rule);
    if (!rule.bad.empty() || !rule.bad_keys.empty())
        return true; // emitted again by the caller, with variables for rule.bad

    // Hoist all Function-scope OpVariable declarations to the top of body's entry block (required by SPIR-V)
    if (!ctx.func_var_decls.empty())
        ctx.m.code.insert(ctx.m.code.begin() + ptrdiff_t(var_insert_pos), ctx.func_var_decls.begin(),
                          ctx.func_var_decls.end());

    const uint32_t entry_fn = guard_ring ? emit_guard_ring_wrapper(ctx, body_fn) : body_fn;
    shell->emit_main(ctx, entry_fn);
    if (ctx.failed)
        return false;
    ctx.finish_float_rules();

    if (!ir.compute_shell)
        ctx.desc.derivative_leftover_exports = count_undef_tainted_exports(ir);

    // In a module Low_Img lowered a class or a class test accesses share is an operand of theirs
    // (lower_img.cpp): the writer kept none by a word's key, at the head or where an access stands.
    if (ir.low_families & Low_Img) {
        const auto kept = [](const std::string& key) {
            return key.rfind("img.slot_cls:", 0) == 0 || key.rfind("img.cls", 0) == 0;
        };
        for (const auto& c : ctx.writer_cache)
            if (kept(c.first) && c.second)
                return ctx.fail(Reason::unsupported_construct, IrInst{},
                                "a lowered module whose writer kept an image class on the side: " + c.first);
        for (const auto& c : ctx.writer_vec_cache)
            if (kept(c.first) && !c.second.empty())
                return ctx.fail(Reason::unsupported_construct, IrInst{},
                                "a lowered module whose writer kept an image class on the side: " + c.first);
    }

    // Memory model & prepended helper functions
    if (ctx.vulkan_memory_model) {
        ctx.m.capability(spv::CapVulkanMemoryModel);
        ctx.m.capability(spv::CapVulkanMemoryModelDeviceScope);
        patch_vmm_barrier_semantics(ctx);
    }
    spv::Module::put(ctx.m.model, spv::OpMemoryModel,
                     {ctx.uses_psb_ ? spv::AddressingPhysicalStorageBuffer64 : 0u,
                      ctx.vulkan_memory_model ? spv::MemoryVulkan : spv::MemoryGLSL450});
    if (!ctx.helpers.empty())
        ctx.m.code.insert(ctx.m.code.begin(), ctx.helpers.begin(), ctx.helpers.end());

    ctx.desc.all_addresses_from_descriptors = compute_all_addresses_from_descriptors(*ctx.program, ctx.desc);
    image::publish_image_class_slot_recipes(ctx);
    mem::publish_buffer_meta_slot_recipes(ctx);
    image::publish_image_meta_slot_recipes(ctx);

    if (!ctx.opts.spirv_as_written) {
        SpvOptConfig gvn_cfg;
        gvn_cfg.state_kill_fences = !ctx.opts.caps.no_state_kill_fences;
        gvn_spirv_module(ctx.m, gvn_cfg);
        if (ir.stage == Stage::compute && !ir.compute_shell && !ir.builder && ir.rpo.size() >= 4 &&
            ctx.wave_mode == WaveMode::Independent)
            fuse_image_bounds_guards(ctx.m);
    }
    guard_subgroup_reconvergence(ctx, body_fn);
    ensure_post_gvn_subgroup_exit_convergence(ctx, body_fn);
    out.spirv = ctx.m.finish();
    if (ctx.opts.device_shift_add_carry_wrong)
        guard_shift_add_carry(out.spirv);
    return true;
}

bool has_cond_branch(const IrModule& ir) {
    for (BlockId b : ir.rpo)
        if (!ir.blocks[b].dead && ir.blocks[b].term && ir.insts[ir.blocks[b].term].op == Op::CondBranch)
            return true;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (b < ir.blocks.size() && ir.blocks[b].term && ir.insts[ir.blocks[b].term].op == Op::CondBranch)
                return true;
    return false;
}

struct PreparedSpirvEmit {
    WaveModeDecision wm;
    bool has_sw_tlas_header_load = false;
    bool used_ir_opt = false;
    IrModule ir_opt;

    const IrModule& emit_ir(const IrModule& orig) const noexcept { return used_ir_opt ? ir_opt : orig; }
};

bool prepare_spirv_emit(const IrModule& ir, const Cfg& g, const EmitOptions& opts, PreparedSpirvEmit& prep,
                        Refusal& refusal) {
    prep.has_sw_tlas_header_load = false;
    for (ValueId load_id : ir.sw_tlas_header_loads) {
        if (load_id < ir.insts.size() && !(ir.insts[load_id].flags & IF_Dead)) {
            const BlockId blk = ir.insts[load_id].block;
            if (blk < ir.blocks.size() && !ir.blocks[blk].dead) {
                prep.has_sw_tlas_header_load = true;
                break;
            }
        }
    }
    if (!make_shell(ir)) {
        refusal = {Reason::unsupported_stage,
                   0,
                   {},
                   std::string("IR SPIR-V emitter: no shell yet for stage ") + std::to_string(int(ir.stage)) +
                       (ir.builder ? " (the builder's launch)" : "")};
        return false;
    }
    // The stage's wave-mode rule (wave_mode.h), whole: computed once across spill-retry rounds.
    prep.wm = choose_wave_mode(ir, opts);
    if (!prep.wm.ok) {
        refusal = {prep.wm.refusal_reason, 0, {}, prep.wm.refusal_detail};
        return false;
    }
    if ((ir.passes_run & prep.wm.required_passes) != prep.wm.required_passes) {
        refusal = {Reason::unsupported_construct,
                   0,
                   {},
                   "the stage's wave mode relies on passes that have not run (mask " +
                       std::to_string(prep.wm.required_passes & ~ir.passes_run) + ")"};
        return false;
    }
    prep.used_ir_opt = false;
    if (prep.wm.mode == WaveMode::Independent && has_cond_branch(ir)) {
        const bool quad_model = (ir.stage == Stage::pixel);
        prep.ir_opt = ir;
        simplify_independent_exec_cfg(prep.ir_opt, g, prep.ir_opt.rpo, 0, true, quad_model);
        for (const OutlinedFn& fn : prep.ir_opt.outlined)
            if (!fn.blocks.empty())
                simplify_independent_exec_cfg(prep.ir_opt, fn.cfg, fn.cfg.order, fn.blocks[0], false, quad_model);
        (void)prove_fmul_fnz(prep.ir_opt, /*full_fp_proofs=*/false);
        if (!opts.mesh_capture && !opts.mesh_split && prep.ir_opt.stage == Stage::mesh)
            hoist_guarded_mesh_exports(prep.ir_opt, opts);
        prep.used_ir_opt = true;
    }
    return true;
}

LowerOptions make_lower_options(const IrModule& emit_ir, const Cfg& g, const Structure& s, const EmitOptions& opts,
                                const WaveModeDecision& wm, std::span<const RootImageClassFact> root_facts,
                                const std::vector<RootBufferMetaFact>& lower_facts,
                                const std::vector<RootImageMetaFact>& lower_img_meta) {
    LowerOptions lo;
    lo.caps = opts.caps;
    lo.loop_guard = opts.loop_guard || opts.loop_guard_faults;
    lo.direct_addresses = opts.direct_addresses;
    lo.aligned_wide_loads = opts.aligned_wide_loads;
    lo.auto_cbv_ubo = opts.auto_cbv_ubo;
    lo.auto_buf_ssbo = opts.auto_buf_ssbo;
    lo.has_buffer_profile = opts.has_buffer_profile;
    lo.cbv_ubo_slots = opts.cbv_ubo_slots;
    lo.buf_ssbo_slots = opts.buf_ssbo_slots;
    lo.native_buffer_caps = opts.native_buffer_caps;
    lo.buf_meta_facts = lower_facts;
    lo.cfg = &g;
    lo.image_class_facts = root_facts.empty() ? image::active_root_image_classes_for_test() : root_facts;
    lo.image_meta_facts = lower_img_meta;
    lo.independent_lanes = wm.mode == WaveMode::Independent;
    lo.lockstep_lanes = wm.mode == WaveMode::WorkgroupLockstep;
    lo.device_quad_divergent_implicit_lod = opts.device_quad_divergent_implicit_lod;
    lo.unwritten_sampler_faults = opts.unwritten_sampler_faults;
    lo.loop_guard_var = has_loop_guard_var(emit_ir, s, opts);
    return lo;
}

bool emit_prepared_spirv(const IrModule& ir, const PreparedSpirvEmit& prep, const Cfg& g, const Structure& s,
                         const EmitOptions& opts, std::span<const RootImageClassFact> root_facts,
                         std::span<const RootBufferMetaFact> root_buf_facts,
                         std::span<const RootImageMetaFact> root_img_meta_facts,
                         const std::vector<RootBufferMetaFact>& lower_facts,
                         const std::vector<RootImageMetaFact>& lower_img_meta, Output& out) {
    out.spirv.clear();
    out.refusal = {};
    out.desc = {};
    out.desc.stage = ir.stage;
    out.desc.has_sw_tlas_header_load = prep.has_sw_tlas_header_load;
    const IrModule* emit_ir = &prep.emit_ir(ir);
    // The Low dialect (lower.h), once every reader of the High ops above has read them. In place and without a new
    // block, so `g` and `s` still describe the module.
    const LowerOptions lo = make_lower_options(*emit_ir, g, s, opts, prep.wm, root_facts, lower_facts, lower_img_meta);
    // All three memory families (LDS, buffer/global, image) are lowered unconditionally through the Low dialect.
    const bool need_lower = lower_lds_wanted(*emit_ir) || lower_buf_wanted(*emit_ir, lo) || lower_img_wanted(*emit_ir);
    // The lowered module is a copy: the shells ask their questions about the program of the module as the passes
    // left it (SpvEmitCtx::program).
    const IrModule* const program = emit_ir;
    IrModule ir_low;
    if (need_lower) {
        ir_low = *emit_ir;
        ir_low.low_from = std::shared_ptr<const IrModule>(emit_ir, [](const IrModule*) {}); // not owned: it outlives
        if (!lower_to_low(ir_low, lo, out.refusal))
            return false;
        run_low_opt(ir_low, g);
        if (std::string why; opts.verify_lowered && !verify_ir(ir_low, g, why)) {
            out.refusal = {Reason::unsupported_construct, 0, {}, "a lowered module that does not verify: " + why};
            return false;
        }
        emit_ir = &ir_low;
    }
    SpillRule rule;
    SpillRule* const outer = t_spill;
    t_spill = &rule;
    bool ok = false;
    for (int round = 0;; round++) {
        ok = emit_once(*emit_ir, *program, g, s, opts, root_facts, root_buf_facts, root_img_meta_facts, prep.wm, out,
                       rule);
        if (!ok || (rule.bad.empty() && rule.bad_keys.empty()))
            break;
        rule.no_reuse.insert(rule.bad_keys.begin(), rule.bad_keys.end());
        if (round == 3)
            rule.all = true;
        for (ValueId v : rule.bad)
            rule.force[v] = 1;
        if (round == 4) { // as before the rule, and still a use its definition does not dominate: no module
            out.spirv.clear();
            out.refusal = {Reason::unsupported_construct,
                           0,
                           {},
                           "IR SPIR-V emitter: a value's definition does not dominate its use in the emitted code"};
            ok = false;
            break;
        }
    }
    t_spill = outer;
    return ok;
}

} // namespace

// The spill rule (SpillRule): emitted with a variable for every Phi's copies only, then again with a variable for each
// value a use of which its definition does not dominate, until none is left (a few rounds; then as before the rule).
bool emit_ir_to_spirv_with_descriptor_meta(const IrModule& ir, const Cfg& g, const Structure& s,
                                           const EmitOptions& opts, std::span<const RootImageClassFact> root_facts,
                                           std::span<const RootBufferMetaFact> root_buf_facts,
                                           std::span<const RootImageMetaFact> root_img_meta_facts, Output& out) {
    out.spirv.clear();
    out.refusal = {};
    out.desc = {};
    out.desc.stage = ir.stage;
    PreparedSpirvEmit prep;
    if (!prepare_spirv_emit(ir, g, opts, prep, out.refusal)) {
        out.desc.has_sw_tlas_header_load = prep.has_sw_tlas_header_load;
        return false;
    }
    const std::vector<RootBufferMetaFact> lower_facts = mem::canonicalize_root_buffer_meta(root_buf_facts);
    const std::vector<RootImageMetaFact> lower_img_meta = image::canonicalize_root_image_meta(root_img_meta_facts);
    return emit_prepared_spirv(ir, prep, g, s, opts, root_facts, root_buf_facts, root_img_meta_facts, lower_facts,
                               lower_img_meta, out);
}

bool emit_ir_dual_to_spirv_with_descriptor_meta(const IrModule& ir, const Cfg& g, const Structure& s,
                                                const EmitOptions& generic_opts, bool direct_auto_cbv_ubo,
                                                bool direct_auto_buf_ssbo,
                                                std::span<const RootImageClassFact> root_facts,
                                                std::span<const RootBufferMetaFact> root_buf_facts,
                                                std::span<const RootImageMetaFact> root_img_meta_facts,
                                                Output& generic_out, Output& direct_out, bool& direct_same_as_generic) {
    direct_same_as_generic = false;
    generic_out.spirv.clear();
    generic_out.refusal = {};
    generic_out.desc = {};
    generic_out.desc.stage = ir.stage;
    direct_out.spirv.clear();
    direct_out.refusal = {};
    direct_out.desc = {};
    direct_out.desc.stage = ir.stage;

    PreparedSpirvEmit prep;
    if (!prepare_spirv_emit(ir, g, generic_opts, prep, generic_out.refusal)) {
        generic_out.desc.has_sw_tlas_header_load = prep.has_sw_tlas_header_load;
        return false;
    }
    const std::vector<RootBufferMetaFact> lower_facts = mem::canonicalize_root_buffer_meta(root_buf_facts);
    const std::vector<RootImageMetaFact> lower_img_meta = image::canonicalize_root_image_meta(root_img_meta_facts);
    if (!emit_prepared_spirv(ir, prep, g, s, generic_opts, root_facts, root_buf_facts, root_img_meta_facts, lower_facts,
                             lower_img_meta, generic_out))
        return false;

    EmitOptions direct_opts = generic_opts;
    direct_opts.auto_cbv_ubo = direct_auto_cbv_ubo;
    direct_opts.auto_buf_ssbo = direct_auto_buf_ssbo;
    direct_opts.cbv_ubo_slots = {};
    direct_opts.buf_ssbo_slots = {};
    const LowerOptions lo_direct =
        make_lower_options(prep.emit_ir(ir), g, s, direct_opts, prep.wm, root_facts, lower_facts, lower_img_meta);
    if (!has_promoted_direct_buffer_slots(prep.emit_ir(ir), lo_direct)) {
        direct_same_as_generic = true;
        return true;
    }
    direct_same_as_generic = false;
    if (!emit_prepared_spirv(ir, prep, g, s, direct_opts, root_facts, root_buf_facts, root_img_meta_facts, lower_facts,
                             lower_img_meta, direct_out)) {
        generic_out.spirv.clear();
        generic_out.refusal = direct_out.refusal;
        direct_same_as_generic = false;
        return false;
    }
    return true;
}

bool emit_ir_to_spirv_with_facts(const IrModule& ir, const Cfg& g, const Structure& s, const EmitOptions& opts,
                                 std::span<const RootImageClassFact> root_facts, Output& out) {
    return emit_ir_to_spirv_with_descriptor_meta(ir, g, s, opts, root_facts, {}, {}, out);
}

bool emit_ir_to_spirv(const IrModule& ir, const Cfg& g, const Structure& s, const EmitOptions& opts, Output& out) {
    return emit_ir_to_spirv_with_descriptor_meta(ir, g, s, opts, {}, {}, {}, out);
}

} // namespace xlat::ir
