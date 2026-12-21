// The compute test shell: one invocation per lane of each job case, its registers read from the case's input record
// and written back to its output record (the layout of src/emit/stage_compute_test.cpp, spv_emit.h kIn* / kOut*).
#include "shell.h"

#include <algorithm>

namespace xlat::ir {

namespace {

enum : uint16_t { OpUDiv = 134, OpUMod = 137 };

struct ComputeTestShell final : StageShell {
    uint32_t lanes_ = 0; // push member, loaded once in the body

    // 48 bytes of push constants: res, smp, in, out bases (u64), then nv, lanes, count, tail (u32).
    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        (void)ctx.t_pu32_psb(); // the in and out records are device addresses
        const uint32_t st = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                         {st, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32});
        ctx.m.decorate(st, spv::DecBlock);
        const uint32_t offs[8] = {0, 8, 16, 24, 32, 36, 40, 44};
        for (uint32_t k = 0; k < 8; k++)
            ctx.m.member_decorate(st, k, spv::DecOffset, {offs[k]});
        ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
        ctx.interface.push_back(ctx.v_push);
        ctx.v_gin = ctx.add_private_var(ctx.t_u64);
        ctx.v_gout = ctx.add_private_var(ctx.t_u64);
        ctx.v_lane = ctx.add_private_var(ctx.t_u32);
        // A pixel body's lanes talk within its quad (four consecutive invocations), as on the console's pixel waves
        // and today's test shell: quad operations, no subgroup size asked for.
        ctx.is_quad_model = ir.stage == Stage::pixel;
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep && !ctx.is_quad_model)
            ctx.v_wave_half = ctx.add_private_var(ctx.t_u32);
        if (ir.uses_lds)
            ctx.ensure_lds();
        // the registers the program writes come back from Private variables set at each Op::Return
        ctx.shell_out_exec_var = ctx.add_private_var(ctx.t_bool);
        if (ir.shell_wrote_scc)
            ctx.shell_out_scc_var = ctx.add_private_var(ctx.t_bool);
        for (uint32_t r = 0; r < 512; r++)
            if (ir.shell_written[r])
                ctx.shell_out_var[r] = ctx.add_private_var(ctx.t_u32);
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        const IrModule& ir = ctx.ir;
        if (ins.op == Op::MaskEntry) {
            const uint32_t lo = ctx.shell_in_word(ctx.c32(kInExecLo));
            const uint32_t hi = ir.wave == 64 ? ctx.shell_in_word(ctx.c32(kInExecHi)) : ctx.c32(0);
            ctx.block_val[id] = ctx.mask_from_bits(lo, hi);
            return true;
        }
        const uint32_t idx = entry_index(ins.imm);
        switch (entry_kind(ins.imm)) {
        case EntryKind::ResBase:
            ctx.block_val[id] = ctx.push_member(kShellPushResBase, ctx.t_u64);
            return true;
        case EntryKind::SmpBase:
            ctx.block_val[id] = ctx.push_member(kShellPushSmpBase, ctx.t_u64);
            return true;
        case EntryKind::SafeAddr:
            ctx.block_val[id] = ctx.safe_addr();
            return true;
        case EntryKind::LaneId:
            ctx.block_val[id] = ctx.lane_id();
            return true;
        case EntryKind::ComputeTestSgpr:
            ctx.block_val[id] = ctx.shell_in_word(ctx.c32(kInSgpr + idx));
            return true;
        case EntryKind::RootArg: // a body with its root signature: the argument's register in the job
            ctx.block_val[id] = ctx.shell_in_word(ctx.c32(kInSgpr + ir.arg_base + idx));
            return true;
        case EntryKind::ComputeTestScc:
            ctx.block_val[id] =
                ctx.bin_op(spv::OpINotEqual, ctx.t_bool, ctx.shell_in_word(ctx.c32(kInScc)), ctx.c32(0));
            return true;
        case EntryKind::ComputeTestVgpr: {
            if (idx < 256)
                ctx.shell_read_vgpr[idx] = 1; // read, so written back unchanged
            if (!lanes_)
                lanes_ = ctx.push_member(kShellPushLanes, ctx.t_u32);
            const uint32_t word =
                ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kInV),
                           ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIMul, ctx.t_u32, ctx.c32(idx), lanes_),
                                      ctx.lane_id()));
            ctx.block_val[id] = ctx.shell_in_word(word);
            return true;
        }
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the compute test shell has not");
        }
    }

    // Op::Return: the live-out registers into their Private variables (main() writes them to the out record).
    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        (void)id;
        if (ins.op != Op::Return)
            return ctx.unimplemented(ins);
        for (const ShellReturnState& sr : ctx.ir.shell_returns) {
            if (sr.block != ins.block)
                continue;
            ctx.m.op0(spv::OpStore, {ctx.shell_out_exec_var, ctx.mask_lane_bit(ctx.val(sr.exec))});
            if (sr.scc && ctx.shell_out_scc_var)
                ctx.m.op0(spv::OpStore, {ctx.shell_out_scc_var, ctx.val(sr.scc)});
            for (const auto& [r, v] : sr.regs)
                if (ctx.shell_out_var[r])
                    ctx.m.op0(spv::OpStore, {ctx.shell_out_var[r], ctx.val(v)});
        }
        return true;
    }

    // Exports go to the job's export area, as the export writer lays it out (spv_lds_io.cpp).
    bool emit_export(SpvEmitCtx& ctx, const IrInst& ins) override { return emit_lds_io_op(ctx, 0, ins); }

    // The case's local data share: copied in from the input record's tail before the body and back after it.
    static void lds_copy(SpvEmitCtx& ctx, uint32_t lane, uint32_t lanes, uint32_t tail, bool back) {
        auto barrier = [&] {
            uint32_t sem = spv::MemSemAcquireRelease | spv::MemSemWorkgroupMemory;
            if (ctx.vulkan_memory_model)
                sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
            ctx.m.op0(spv::OpControlBarrier,
                      {ctx.c32(spv::ScopeWorkgroup), ctx.c32(spv::ScopeWorkgroup), ctx.c32(sem)});
        };
        if (back)
            barrier();
        const uint32_t nv = ctx.push_member(kShellPushNv, ctx.t_u32);
        const uint32_t base =
            ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kInV), ctx.bin_op(spv::OpIMul, ctx.t_u32, nv, lanes));
        const uint32_t pre = ctx.m.id(), hdr = ctx.m.id(), body = ctx.m.id(), cont = ctx.m.id(), mg = ctx.m.id();
        const uint32_t k = ctx.m.id(), next = ctx.m.id();
        ctx.m.op0(spv::OpBranch, {pre});
        ctx.m.label(pre);
        ctx.m.op0(spv::OpBranch, {hdr});
        ctx.m.label(hdr);
        spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, k, lane, pre, next, cont});
        const uint32_t more = ctx.bin_op(spv::OpULessThan, ctx.t_bool, k, ctx.c32(kShellLdsWords));
        ctx.m.op0(spv::OpLoopMerge, {mg, cont, 0});
        ctx.m.op0(spv::OpBranchConditional, {more, body, mg});
        ctx.m.label(body);
        const uint32_t inside = ctx.bin_op(spv::OpULessThan, ctx.t_bool, k, tail);
        const uint32_t at = ctx.bin_op(spv::OpIAdd, ctx.t_u32, base, k);
        if (!back) {
            const uint32_t then = ctx.m.id(), then_end = ctx.m.id(), join = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {join, 0});
            ctx.m.op0(spv::OpBranchConditional, {inside, then, join});
            ctx.m.label(then);
            const uint32_t w = ctx.shell_in_word(at);
            ctx.m.op0(spv::OpBranch, {then_end});
            ctx.m.label(then_end);
            ctx.m.op0(spv::OpBranch, {join});
            ctx.m.label(join);
            const uint32_t v = ctx.m.op(spv::OpPhi, ctx.t_u32, {w, then_end, ctx.c32(0), body});
            ctx.lds_store_u32(k, v);
        } else {
            const uint32_t then = ctx.m.id(), join = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {join, 0});
            ctx.m.op0(spv::OpBranchConditional, {inside, then, join});
            ctx.m.label(then);
            const uint32_t w = ctx.lds_load_u32(k);
            const uint32_t gin = ctx.m.op(spv::OpLoad, ctx.t_u64, {ctx.v_gin});
            const uint32_t off =
                ctx.bin_op(spv::OpIMul, ctx.t_u64, ctx.m.op(spv::OpUConvert, ctx.t_u64, {at}), ctx.c64(4));
            const uint32_t ptr =
                ctx.m.op(spv::OpConvertUToPtr, ctx.t_pu32_psb(), {ctx.bin_op(spv::OpIAdd, ctx.t_u64, gin, off)});
            const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            ctx.m.op0(spv::OpStore, {ptr, w, mem_mask, 4});
            ctx.m.op0(spv::OpBranch, {join});
            ctx.m.label(join);
        }
        ctx.m.op0(spv::OpBranch, {cont});
        ctx.m.label(cont);
        spv::Module::put(ctx.m.code, spv::OpIAdd, {ctx.t_u32, next, k, lanes});
        ctx.m.op0(spv::OpBranch, {hdr});
        ctx.m.label(mg);
        if (!back)
            barrier();
    }

    // main(): invocation gid is lane gid % lanes of case gid / lanes; the case's records found, the body run, and
    // s0..s127, SCC, exec and v0..v15 plus every vector register written or read put in the out record.
    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        const uint32_t fn = ctx.m.id();
        ctx.m.op0(spv::OpFunction, {ctx.t_void, fn, 0, ctx.t_fn_void});
        ctx.m.label(ctx.m.id());

        const uint32_t v_gid = ctx.m.variable(ctx.m.t_ptr(spv::Input, ctx.m.t_vec(ctx.t_u32, 3)), spv::Input);
        ctx.interface.push_back(v_gid);
        ctx.m.decorate(v_gid, spv::DecBuiltIn, {spv::BuiltInGlobalInvocationId});
        const uint32_t gid = ctx.m.op(spv::OpCompositeExtract, ctx.t_u32,
                                      {ctx.m.op(spv::OpLoad, ctx.m.t_vec(ctx.t_u32, 3), {v_gid}), 0});
        const uint32_t nv = ctx.push_member(kShellPushNv, ctx.t_u32);
        const uint32_t lanes = ctx.push_member(kShellPushLanes, ctx.t_u32);
        const uint32_t count = ctx.push_member(kShellPushCount, ctx.t_u32);
        const uint32_t tail = ctx.push_member(kShellPushTail, ctx.t_u32);
        const uint32_t ok =
            ctx.bin_op(spv::OpULessThan, ctx.t_bool, gid, ctx.bin_op(spv::OpIMul, ctx.t_u32, count, lanes));
        const uint32_t then = ctx.m.id(), merge = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
        ctx.m.op0(spv::OpBranchConditional, {ok, then, merge});
        ctx.m.label(then);

        const uint32_t cs = ctx.bin_op(OpUDiv, ctx.t_u32, gid, lanes);
        const uint32_t lane = ctx.bin_op(OpUMod, ctx.t_u32, gid, lanes);
        ctx.m.op0(spv::OpStore, {ctx.v_lane, lane});
        if (ctx.v_wave_half)
            ctx.m.op0(spv::OpStore,
                      {ctx.v_wave_half,
                       ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                  ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, lane, ctx.c32(5)), ctx.c32(1))});
        const uint32_t in_words =
            ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kInV), tail),
                       ctx.bin_op(spv::OpIMul, ctx.t_u32, nv, lanes));
        const uint32_t out_words = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kOutV + kExpTargets * kExpWords), nv);
        auto u64 = [&](uint32_t x) { return ctx.m.op(spv::OpUConvert, ctx.t_u64, {x}); };
        auto words = [&](uint32_t n) { return ctx.bin_op(spv::OpIMul, ctx.t_u64, u64(n), ctx.c64(4)); };
        ctx.m.op0(spv::OpStore,
                  {ctx.v_gin, ctx.bin_op(spv::OpIAdd, ctx.t_u64, ctx.push_member(kShellPushInBase, ctx.t_u64),
                                         words(ctx.bin_op(spv::OpIMul, ctx.t_u32, cs, in_words)))});
        ctx.m.op0(spv::OpStore,
                  {ctx.v_gout, ctx.bin_op(spv::OpIAdd, ctx.t_u64, ctx.push_member(kShellPushOutBase, ctx.t_u64),
                                          words(ctx.bin_op(spv::OpIMul, ctx.t_u32, gid, out_words)))});

        if (ctx.v_lds)
            lds_copy(ctx, lane, lanes, tail, false);
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        if (ctx.v_lds)
            lds_copy(ctx, lane, lanes, tail, true);

        const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        auto put = [&](uint32_t idx, uint32_t v) { ctx.m.op0(spv::OpStore, {ctx.shell_out_ptr(idx), v, mem_mask, 4}); };
        auto bit = [&](uint32_t var) {
            return ctx.sel(ctx.t_u32, ctx.m.op(spv::OpLoad, ctx.t_bool, {var}), ctx.c32(1), ctx.c32(0));
        };
        for (uint32_t r = 0; r < 128; r++)
            put(ctx.c32(r), ctx.shell_out_var[r] ? ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.shell_out_var[r]})
                                                 : ctx.shell_in_word(ctx.c32(kInSgpr + r)));
        put(ctx.c32(kOutScc), ctx.shell_out_scc_var ? bit(ctx.shell_out_scc_var) : ctx.shell_in_word(ctx.c32(kInScc)));
        put(ctx.c32(kOutExec), bit(ctx.shell_out_exec_var));
        for (uint32_t v = 0; v < 256; v++) {
            const uint32_t r = kVgpr0 + v;
            if (ctx.shell_out_var[r]) {
                put(ctx.c32(kOutV + v), ctx.m.op(spv::OpLoad, ctx.t_u32, {ctx.shell_out_var[r]}));
            } else if (v < 16 || ctx.shell_read_vgpr[v]) { // unchanged, where the job has the register
                const uint32_t vt = ctx.m.id(), vm = ctx.m.id();
                const uint32_t in_range = ctx.bin_op(spv::OpULessThan, ctx.t_bool, ctx.c32(v), nv);
                ctx.m.op0(spv::OpSelectionMerge, {vm, 0});
                ctx.m.op0(spv::OpBranchConditional, {in_range, vt, vm});
                ctx.m.label(vt);
                const uint32_t widx = ctx.bin_op(
                    spv::OpIAdd, ctx.t_u32, ctx.c32(kInV),
                    ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.bin_op(spv::OpIMul, ctx.t_u32, ctx.c32(v), lanes), lane));
                put(ctx.c32(kOutV + v), ctx.shell_in_word(widx));
                ctx.m.op0(spv::OpBranch, {vm});
                ctx.m.label(vm);
            }
        }
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(merge);
        ctx.m.op0(spv::OpReturn, {});
        ctx.m.op0(spv::OpFunctionEnd, {});

        // one console wave a workgroup when lanes talk (shared memory, a convergent wave), else 64 invocations
        const bool conv = ctx.wave_mode != WaveMode::Independent && !ctx.is_quad_model;
        const uint32_t local_x = (ctx.v_lds || conv) ? uint32_t(ir.wave) : 64u;
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, local_x, 1, 1});
        ctx.float_rules(fn);
        for (const std::vector<uint32_t>& mode : ctx.extra_exec_modes) {
            std::vector<uint32_t> ops = {fn};
            ops.insert(ops.end(), mode.begin(), mode.end());
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, ops.data(), ops.size());
        }
        if (conv) {
            ctx.m.extension("SPV_KHR_subgroup_uniform_control_flow");
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeSubgroupUniformControlFlowKHR});
            ctx.require_extension(ext_subgroup_uniform_control_flow);
            ctx.desc.full_subgroups = true;
            ctx.desc.required_subgroup_size = ctx.wave_mode == WaveMode::WorkgroupLockstep ? 32u : uint32_t(ir.wave);
        }
        ctx.desc.stage = Stage::compute;
        ctx.desc.push_constant_bytes = 48;
        ctx.desc.workgroup[0] = local_x;
        ctx.desc.workgroup[1] = 1;
        ctx.desc.workgroup[2] = 1;
        ctx.desc.vgprs = 0; // as stage_compute_test.cpp: the job gives the registers
        ctx.desc.shared_bytes = (ctx.v_lds ? ctx.lds_words_ * 4u : 0u) + ctx.xchg_shared_bytes();

        std::sort(ctx.interface.begin(), ctx.interface.end());
        ctx.interface.erase(std::unique(ctx.interface.begin(), ctx.interface.end()), ctx.interface.end());
        std::vector<uint32_t> ep = {spv::ModelGLCompute, fn};
        spv::Module::put_string(ep, "main");
        ep.insert(ep.end(), ctx.interface.begin(), ctx.interface.end());
        spv::Module::put(ctx.m.entries, spv::OpEntryPoint, ep.data(), ep.size());
    }
};

} // namespace

std::unique_ptr<StageShell> make_compute_test_shell() {
    return std::make_unique<ComputeTestShell>();
}

} // namespace xlat::ir
