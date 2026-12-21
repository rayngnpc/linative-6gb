// Core SPIR-V emitter: entry-value materialization, central IR instruction dispatch,
// and fault-ring / loop-guard wrapper emission.
#include "spv_emit_internal.h"
#include "spv_rayquery.h"
#include "spv_serialize.h"

#include "../../../range_table.h"

#include <algorithm>
#include <vector>

namespace xlat::ir {

namespace {

enum : uint16_t {
    OpUMod = 137,
    OpMemoryBarrier = 225,
};

// Declares (once per module) the set 2 binding 5 DiagHeader Uniform block carrying `fault_buffer` at byte offset 24
// for `--loop-guard` and `--sampler-faults`.
uint32_t find_or_declare_range_header(SpvEmitCtx& ctx) {
    if (const auto it = ctx.writer_cache.find("xlat.diag.fault_header"); it != ctx.writer_cache.end())
        return it->second;
    const uint32_t st = ctx.m.id();
    spv::Module::put(ctx.m.globals, spv::OpTypeStruct, {st, ctx.t_u32, ctx.t_u32, ctx.t_u64, ctx.t_u64, ctx.t_u64});
    ctx.m.decorate(st, spv::DecBlock);
    static_assert(host::gfx::kRangeHeaderMembers == 5);
    const uint32_t offs[host::gfx::kRangeHeaderMembers] = {0, 4, 8, 16, 24};
    for (uint32_t k = 0; k < host::gfx::kRangeHeaderMembers; k++) {
        ctx.m.member_decorate(st, k, spv::DecOffset, {offs[k]});
        ctx.m.member_decorate(st, k, spv::DecNonWritable);
    }
    const uint32_t v = ctx.m.variable(ctx.m.t_ptr(spv::Uniform, st), spv::Uniform);
    ctx.m.decorate(v, spv::DecDescriptorSet, {host::gfx::kRangeTableSet});
    ctx.m.decorate(v, spv::DecBinding, {host::gfx::kRangeTableBinding});
    ctx.interface.push_back(v);
    ctx.writer_cache["xlat.diag.fault_header"] = v;
    return v;
}

} // namespace

// Wraps body_fn so every stage shell records a loop_guard_faults trip in the fault ring at body exit without
// duplicating set 2 binding 5 or editing individual stage shells.
uint32_t emit_guard_ring_wrapper(SpvEmitCtx& ctx, uint32_t body_fn) {
    const uint32_t wrap_fn = ctx.m.id();
    ctx.m.op0(spv::OpFunction, {ctx.t_void, wrap_fn, 0, ctx.t_fn_void});
    ctx.m.label(ctx.m.id());
    ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
    const uint32_t tr = ctx.m.op(spv::OpLoad, ctx.t_bool, {ctx.v_guard_tripped});
    const uint32_t then = ctx.m.id(), merge = ctx.m.id();
    ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
    ctx.m.op0(spv::OpBranchConditional, {tr, then, merge});
    ctx.m.label(then);
    emit_fault_record(ctx, ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_guard_pc}), host::gfx::kFaultLoopTrip);
    ctx.m.op0(spv::OpBranch, {merge});
    ctx.m.label(merge);
    ctx.m.op0(spv::OpReturn, {});
    ctx.m.op0(spv::OpFunctionEnd, {});
    return wrap_fn;
}

void emit_fault_record(SpvEmitCtx& ctx, uint32_t pc, uint32_t flags) {
    const uint32_t rt = find_or_declare_range_header(ctx);
    const uint32_t fb = ctx.m.op(
        spv::OpLoad, ctx.t_u64, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Uniform, ctx.t_u64), {rt, ctx.c32(4)})});
    const uint32_t pu32 = ctx.t_pu32_psb();
    auto at = [&](uint32_t base, uint64_t off) {
        const uint32_t a = off ? ctx.bin_op(spv::OpIAdd, ctx.t_u64, base, ctx.c64(off)) : base;
        return ctx.m.op(spv::OpConvertUToPtr, pu32, {a});
    };
    const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    const uint32_t cap = ctx.m.op(spv::OpLoad, ctx.t_u32, {at(fb, 4), mem_mask, 4});
    const uint32_t idx =
        ctx.m.op(spv::OpAtomicIAdd, ctx.t_u32, {at(fb, 0), ctx.c32(spv::ScopeDevice), ctx.c32(0), ctx.c32(1)});
    const uint32_t slot = ctx.bin_op(OpUMod, ctx.t_u32, idx, cap);
    const uint32_t slot64 = ctx.m.op(spv::OpUConvert, ctx.t_u64, {slot});
    const uint32_t rec = ctx.bin_op(
        spv::OpIAdd, ctx.t_u64, ctx.bin_op(spv::OpIAdd, ctx.t_u64, fb, ctx.c64(sizeof(host::gfx::FaultBufferHeader))),
        ctx.bin_op(spv::OpIMul, ctx.t_u64, slot64, ctx.c64(sizeof(host::gfx::AddressFault))));
    ctx.m.op0(spv::OpStore, {at(rec, 0), pc, mem_mask, 4});
    ctx.m.op0(spv::OpStore, {at(rec, 4), ctx.c32(0), mem_mask, 4});
    ctx.m.op0(spv::OpStore, {at(rec, 8), ctx.c32(ctx.opts.program_id), mem_mask, 4});
    const uint32_t vmm_bar = ctx.vulkan_memory_model ? (spv::MemSemMakeAvailable | spv::MemSemMakeVisible) : 0u;
    ctx.m.op0(OpMemoryBarrier,
              {ctx.c32(spv::ScopeDevice), ctx.c32(spv::MemSemAcquireRelease | spv::MemSemUniformMemory | vmm_bar)});
    ctx.m.op0(spv::OpStore, {at(rec, 12), ctx.c32(host::gfx::kFaultWritten | flags), mem_mask, 4});
}

void materialize_entries(SpvEmitCtx& ctx, StageShell& shell) {
    const IrModule& ir = ctx.ir;
    const size_t ni = ir.insts.size();
    std::vector<uint8_t> used(ni, 0);
    bool changed = true;
    auto mark = [&](ValueId v) {
        if (v && v < ni && !used[v]) {
            used[v] = 1;
            changed = true;
        }
    };
    // Pure mask / lane-bit ops in the native pixel shell that can be skipped when nothing live reads them (e.g.
    // MaskAnd(MaskWqm(MaskEntry), MaskEntry) -> MaskLaneBit feeding only direct-out Exports, so BuiltInHelperInvocation
    // is not declared or loaded when no live op observes helper state; A-hot H2 / B-hot H3).
    const bool native_ps = !ir.compute_shell && ir.stage == Stage::pixel;
    const bool ps_no_valid = native_ps && pixel_always_valid(ir);
    auto is_skippable_ps_mask = [&](const IrInst& ins) {
        if (!native_ps)
            return false;
        switch (ins.op) {
        case Op::MaskWqm:
        case Op::MaskLaneBit:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::MaskSelect:
        case Op::MaskFromLane:
        case Op::MaskFromBits:
        case Op::MaskBfm:
            return true;
        default:
            return false;
        }
    };

    for (const ShellReturnState& sr : ir.shell_returns) {
        mark(sr.exec);
        mark(sr.scc);
        for (const auto& [r, v] : sr.regs)
            mark(v);
    }
    while (changed) {
        changed = false;
        for (size_t ri = ir.rpo.size(); ri-- > 0;) {
            const IrBlock& B = ir.blocks[ir.rpo[ri]];
            if (B.dead)
                continue;
            if (B.term) {
                const IrInst& tm = ir.insts[B.term];
                for (int k = 0; k < 4; k++)
                    mark(tm.args[k]);
                for (ValueId v : tm.extra)
                    mark(v);
            }
            for (size_t bi = B.body.size(); bi-- > 0;) {
                const ValueId id = B.body[bi];
                const IrInst& ins = ir.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::MaskWqm && is_native_pixel_wqm_entry(ir, id))
                    continue;
                if (ins.op == Op::MaskLaneBit && is_native_pixel_wqm_entry(ir, ins.args[0]))
                    continue;
                if (is_skippable_ps_mask(ins) && !used[id])
                    continue;
                if (ins.op == Op::LaneSelect && is_native_pixel_wqm_entry_b1(ir, ins.args[0])) {
                    mark(ins.args[1]);
                    continue;
                }
                for (int k = 0; k < 4; k++)
                    mark(ins.args[k]);
                if (native_ps && ins.op == Op::Export && !ins.extra.empty() && (ps_no_valid || !exp_done(ins.imm)) &&
                    pixel_implies_launch_exec(ir, ins.extra[0])) {
                    for (size_t ek = 1; ek < ins.extra.size(); ek++)
                        mark(ins.extra[ek]);
                } else {
                    for (ValueId v : ins.extra)
                        mark(v);
                }
            }
            for (ValueId pid : B.phis) {
                if (ir.insts[pid].flags & IF_Dead)
                    continue;
                const auto& ex = ir.insts[pid].extra;
                for (size_t k = 0; k < ex.size(); k += 2)
                    mark(ex[k]);
            }
        }
    }

    ctx.skip_dead_mask.assign(ni, 0);
    if (native_ps) {
        for (size_t i = 1; i < ni; i++)
            if (!used[i] && is_skippable_ps_mask(ir.insts[i]))
                ctx.skip_dead_mask[i] = 1;
    }

    // Launch values at the body's entry block (dominates every block in body): the shell's.
    if (ctx.v_lane)
        ctx.spv_lane_id = ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.v_lane});
    for (ValueId id : ir.entry_values) {
        if (!used[id])
            continue;
        const IrInst& ins = ir.insts[id];
        if (is_const_or_undef_op(ins.op))
            continue;
        if (!shell.materialize_entry(ctx, id, ins))
            return;
    }
}

bool emit_instruction(SpvEmitCtx& ctx, StageShell& shell, ValueId id, const IrInst& ins) {
    if (id < ctx.skip_dead_mask.size() && ctx.skip_dead_mask[id])
        return true;
    if (is_low(ins.op)) // the Low dialect is spv_serialize.cpp's, every op of it
        return serialize_low_op(ctx, id, ins);
    const uint32_t u32 = ctx.t_u32;
    const uint32_t u64 = ctx.t_u64;
    const uint32_t b1 = ctx.t_bool;

    switch (ins.op) {
    case Op::Nop:
    case Op::SetRegMode:
        return true;

    case Op::Copy:
        ctx.set_val(id, ctx.is_lane_only_mask(id) ? ctx.val_as_lane_b1(ins.args[0]) : ctx.val(ins.args[0]));
        return true;

    case Op::Bitcast: {
        const uint32_t src = ctx.val(ins.args[0]);
        const uint32_t dst_ty = ctx.spv_type(ins.ty);
        if (ctx.ir.insts[ins.args[0]].ty == ins.ty)
            ctx.set_val(id, src);
        else
            ctx.set_val(id, ctx.bitcast(dst_ty, src));
        return true;
    }

    case Op::Extract:
        ctx.set_val(id, ctx.tuple_elem(ins.args[0], ins.sub));
        return true;

    case Op::Pack64: {
        const uint32_t lo = ctx.m.op(spv::OpUConvert, u64, {ctx.val(ins.args[0])});
        const uint32_t hi = ctx.m.op(spv::OpUConvert, u64, {ctx.val(ins.args[1])});
        ctx.set_val(id,
                    ctx.bin_op(spv::OpBitwiseOr, u64, lo, ctx.bin_op(spv::OpShiftLeftLogical, u64, hi, ctx.c32(32))));
        return true;
    }
    case Op::GetPc64: // the address after s_getpc in the program's own words (design 5.2)
        ctx.set_val(id, ctx.c64(kPcBase + ins.imm));
        return true;
    case Op::Lo32:
        ctx.set_val(id, ctx.m.op(spv::OpUConvert, u32, {ctx.val(ins.args[0])}));
        return true;
    case Op::Hi32:
        ctx.set_val(id, ctx.m.op(spv::OpUConvert, u32,
                                 {ctx.bin_op(spv::OpShiftRightLogical, u64, ctx.val(ins.args[0]), ctx.c32(32))}));
        return true;

    // --- Booleans & Select ---
    case Op::LNot:
        ctx.set_val(id, ctx.un_op(spv::OpLogicalNot, b1, ctx.val(ins.args[0])));
        return true;
    case Op::LAnd:
        ctx.set_val(id, ctx.bin_op(spv::OpLogicalAnd, b1, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    case Op::LOr:
        ctx.set_val(id, ctx.bin_op(spv::OpLogicalOr, b1, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    case Op::LXor:
        ctx.set_val(id, ctx.bin_op(spv::OpLogicalNotEqual, b1, ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    case Op::LaneSelect:
        if (is_native_pixel_wqm_entry_b1(ctx.ir, ins.args[0])) {
            ctx.set_val(id, ctx.val(ins.args[1]));
            return true;
        }
        [[fallthrough]];
    case Op::Select: {
        if (ctx.is_lane_only_mask(id)) {
            ctx.set_val(id, ctx.sel(b1, ctx.val(ins.args[0]), ctx.val_as_lane_b1(ins.args[1]),
                                    ctx.val_as_lane_b1(ins.args[2])));
            return true;
        }
        const uint32_t ty = ctx.spv_type(ins.ty);
        ctx.set_val(id, ctx.sel(ty, ctx.val(ins.args[0]), ctx.val(ins.args[1]), ctx.val(ins.args[2])));
        return true;
    }

    // --- Masks, Cross-Lane, & Wave Ops (src/ir/spv_wave.cpp) ---
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskBfm:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskWqm:
    case Op::MaskLaneBit:
    case Op::MaskAny:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::ReadFirstLane:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::WorkgroupAny:
        return emit_wave_op(ctx, id, ins);

    case Op::Barrier: // the shared-memory writer's: its scope from `sub`, buffer memory ordered as today's s_barrier
        if (!(ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup))) {
            if (!ctx.ir.compute_shell && ctx.ir.stage == Stage::mesh)
                return shell.emit_stage_op(ctx, id, ins); // the mesh shell drops those that order only its outputs
            // The compute test shell's instruction forms run without the uniformity pass, so where the barrier stands
            // is unknown to the writer: there it is the one wave's s_barrier, as before, with today's memory
            // semantics.
            if (ctx.ir.compute_shell && !(ctx.ir.passes_run & Pass_Uniformity)) {
                uint32_t sem = spv::MemSemAcquireRelease | spv::MemSemUniformMemory | spv::MemSemWorkgroupMemory |
                               spv::MemSemImageMemory;
                if (ctx.vulkan_memory_model)
                    sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
                ctx.m.op0(spv::OpControlBarrier,
                          {ctx.c32(spv::ScopeWorkgroup), ctx.c32(spv::ScopeWorkgroup), ctx.c32(sem)});
                return true;
            }
        }
        return emit_lds_io_op(ctx, id, ins); // the ring stages' barrier is dropped there, as today

    // --- Family E1: Integer ALU + MovRel ---
    case Op::IAdd:
    case Op::ISub:
    case Op::IAddCarry:
    case Op::ISubBorrow:
    case Op::IAddCoCi:
    case Op::ISubCoCi:
    case Op::IMul:
    case Op::UMulHi:
    case Op::SMulHi:
    case Op::IMul24U:
    case Op::IMul24S:
    case Op::IMad24U:
    case Op::IMad24S:
    case Op::IMad64U32:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::IXnor:
    case Op::INot:
    case Op::IAndN2:
    case Op::IOrN2:
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr:
    case Op::IShl64:
    case Op::ILShr64:
    case Op::IBitset0:
    case Op::IBitset1:
    case Op::IBfm:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::IBfi:
    case Op::IBfRev:
    case Op::IBcnt:
    case Op::IFF1:
    case Op::IFlbitU:
    case Op::IFlbitS:
    case Op::IAlignBit:
    case Op::IAlignByte:
    case Op::IPerm:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
    case Op::IMin3U:
    case Op::IMax3U:
    case Op::IMed3U:
    case Op::IMed3S:
    case Op::IAbsS:
    case Op::IAdd3:
    case Op::ILshlAdd:
    case Op::IAddLshl:
    case Op::ILshlOr:
    case Op::IAndOr:
    case Op::IOr3:
    case Op::IXad:
    case Op::IAddU16:
    case Op::ILShr16:
    case Op::PkLShl16:
    case Op::PkLShr16:
    case Op::ICmp:
    case Op::ICmp64:
    case Op::ICmp16:
    case Op::MovRelRead:
    case Op::MovRelWrite:
        return emit_int_op(ctx, id, ins);

    // --- Family E2: Float32/64, Transcendentals, Half-Precision, Conversions ---
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FMulLegacy:
    case Op::FFma:
    case Op::FMad:
    case Op::FMadLegacy:
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FMed3:
    case Op::FClampOrd:
    case Op::FOutMod:
    case Op::FClamp01:
    case Op::FAbs:
    case Op::FNeg:
    case Op::FCeil:
    case Op::FFloor:
    case Op::FTrunc:
    case Op::FRndNE:
    case Op::FFract:
    case Op::FRcp:
    case Op::FRcpIflag:
    case Op::FRsq:
    case Op::FSqrt:
    case Op::FSin:
    case Op::FCos:
    case Op::FExp2:
    case Op::FLog2:
    case Op::FCubeId:
    case Op::FCubeMa:
    case Op::FCubeSc:
    case Op::FCubeTc:
    case Op::FAdd64:
    case Op::FCmp:
    case Op::FClass:
    case Op::FFmaMixF32:
    case Op::FFmaMixLoF16:
    case Op::FFmaMixHiF16:
    case Op::PackF16:
    case Op::F16Add:
    case Op::F16Sub:
    case Op::F16Mul:
    case Op::F16Fma:
    case Op::F16Min:
    case Op::F16Max:
    case Op::F16Min3:
    case Op::F16Max3:
    case Op::F16Med3:
    case Op::F16Trunc:
    case Op::F16Rcp:
    case Op::F16Rsq:
    case Op::F16Sqrt:
    case Op::F16Exp2:
    case Op::F16Sin:
    case Op::F16Cos:
    case Op::F16Cmp:
    case Op::PkF16Add:
    case Op::PkF16Mul:
    case Op::PkF16Fma:
    case Op::PkF16Min:
    case Op::PkF16Max:
    case Op::CvtF32I32:
    case Op::CvtF32U32:
    case Op::CvtU32F32:
    case Op::CvtI32F32:
    case Op::CvtF32F16:
    case Op::CvtF16F32:
    case Op::CvtF16F32NoNaN:
    case Op::CvtF32F64:
    case Op::CvtUByteF32:
    case Op::CvtPkRtzF16F32:
    case Op::CvtPkU8F32:
        return emit_float_op(ctx, id, ins);

    // --- Family E3: SMEM, Buffer, Global, Atomics, Addr48 ---
    case Op::Addr48SignExt:
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
        return emit_mem_op(ctx, id, ins);

    // --- Family E4: Images & BVH ---
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
        return emit_image_op(ctx, id, ins);
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        return emit_ray_query_op(ctx, id, ins);

    // --- Family E5: Interp, Export ---
    case Op::InterpP1:
    case Op::InterpP2:
    case Op::InterpAttr:
    case Op::InterpMov:
    case Op::InterpP1llF16:
    case Op::InterpP2F16:
        return emit_lds_io_op(ctx, id, ins);
    case Op::Export: // the stage's: each shell places its outputs (the compute test shell its export area)
        return shell.emit_export(ctx, ins);

    case Op::SendMsg:
    case Op::VertexFetch:
        return shell.emit_stage_op(ctx, id, ins);

    case Op::Param:
        return true;

    case Op::Call:
        return emit_outlined_call(ctx, id, ins);

    default:
        return ctx.unimplemented(ins);
    }
}

// Core hook for spv_outline.cpp (declared in spv_emit.h).
bool emit_ir_inst(SpvEmitCtx& ctx, StageShell& shell, ValueId id, const IrInst& ins) {
    return emit_instruction(ctx, shell, id, ins);
}

} // namespace xlat::ir
