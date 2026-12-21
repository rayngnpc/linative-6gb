// The ordinary compute stage (design 5.11a): a program launched through a PRIV root signature, carried over from
// src/emit/stage_compute.cpp and launch.cpp. The parameter block of 5.1 (res_base, smp_base, the root arguments, and
// at bytes 120-127 the always-readable word of 5.2); one invocation a lane. Independent: the console's group is the
// workgroup. Convergent (design 5.9): the group rounded up to whole waves as (N, 1, 1), thread ids unpacked x-fast from
// the linear index, the added lanes starting with exec clear.
#include "half_form.h"
#include "shell.h"

#include <algorithm>
#include <string>

namespace xlat::ir {

namespace {

enum : uint16_t { OpUDiv = 134, OpUMod = 137 };

// The parameter block's members: two addresses, the root argument dwords, the safe word at byte 120.
constexpr uint32_t kPushResBase = 0, kPushSmpBase = 1, kPushArgs = 2, kPushSafe = 3;
// Batched compute instancing push members: res_base (@0), smp_base (@8), inst_table_bda (@16), wg_map_bda (@24),
// safe_addr (@120), optional zero_span_addr (@128).
constexpr uint32_t kPushInstTable = 2, kPushWgMap = 3, kPushBatchedSafe = 4, kPushBatchedZeroSpan = 5;
constexpr uint32_t kArgDwords = 12; // as launch.cpp declares them

struct ComputeShell final : StageShell {
    uint32_t v_wg_id = 0, v_local_id = 0, v_local_index = 0;
    // Batched compute dispatch state (populated once at main() entry from wg_map[WorkgroupId.x]).
    uint32_t v_batch_inst = 0, v_batch_wg_x = 0, v_batch_wg_y = 0, v_batch_wg_z = 0;
    uint32_t batch_inst_base = 0;

    static bool convergent(const SpvEmitCtx& ctx) { return ctx.wave_mode != WaveMode::Independent; }
    static uint32_t threads(const IrModule& ir) { return ir.group[0] * ir.group[1] * ir.group[2]; }
    // The workgroup's x: whole waves of the group in the convergent form (or 32 when single_half_lockstep proves
    // lanes 32..63 dead on console, or one wave when each console wave has its own workgroup).
    static uint32_t local_x(const SpvEmitCtx& ctx) {
        if (ctx.single_half_lockstep)
            return 32u;
        const uint32_t W = uint32_t(ctx.ir.wave);
        if (ctx.wave_groups > 1)
            return W;
        return convergent(ctx) ? (threads(ctx.ir) + W - 1) / W * W : ctx.ir.group[0];
    }

    uint32_t builtin(SpvEmitCtx& ctx, uint32_t& var, uint32_t type, uint32_t id) {
        if (!var) {
            var = ctx.m.variable(ctx.m.t_ptr(spv::Input, type), spv::Input);
            ctx.m.decorate(var, spv::DecBuiltIn, {id});
            ctx.interface.push_back(var);
        }
        return ctx.m.op(spv::OpLoad, type, {var});
    }
    uint32_t local_id(SpvEmitCtx& ctx, uint32_t axis) {
        const uint32_t id =
            ctx.m.op(spv::OpCompositeExtract, ctx.t_u32,
                     {builtin(ctx, v_local_id, ctx.m.t_vec(ctx.t_u32, 3), spv::BuiltInLocalInvocationId), axis});
        if (ctx.wave_groups <= 1 || axis != 0)
            return id;
        // One console wave a workgroup: the console's linear index is the wave's base (W * the wave's index, the
        // workgroup's x modulo wave_groups) plus the invocation's.
        const uint32_t wave = ctx.bin_op(OpUMod, ctx.t_u32, host_group_x(ctx), ctx.c32(ctx.wave_groups));
        return ctx.bin_op(spv::OpIAdd, ctx.t_u32, id,
                          ctx.bin_op(spv::OpIMul, ctx.t_u32, wave, ctx.c32(uint32_t(ctx.ir.wave))));
    }
    uint32_t host_group_x(SpvEmitCtx& ctx) {
        if (ctx.opts.batched_compute_dispatch)
            return ctx.m.op(spv::OpLoad, ctx.t_u32, {v_batch_wg_x});
        return ctx.m.op(spv::OpCompositeExtract, ctx.t_u32,
                        {builtin(ctx, v_wg_id, ctx.m.t_vec(ctx.t_u32, 3), spv::BuiltInWorkgroupId), 0});
    }

    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        const bool nb_push = ctx.opts.native_buffer_caps.supports_zero_span();
        if (ctx.opts.batched_compute_dispatch) {
            const uint32_t st = ctx.m.id();
            if (nb_push)
                spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                                 {st, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64});
            else
                spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                                 {st, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64, ctx.t_u64});
            ctx.m.decorate(st, spv::DecBlock);
            ctx.m.member_decorate(st, kPushResBase, spv::DecOffset, {0});
            ctx.m.member_decorate(st, kPushSmpBase, spv::DecOffset, {8});
            ctx.m.member_decorate(st, kPushInstTable, spv::DecOffset, {batched_cs::kPushInstTableOffset});
            ctx.m.member_decorate(st, kPushWgMap, spv::DecOffset, {batched_cs::kPushWgMapOffset});
            ctx.m.member_decorate(st, kPushBatchedSafe, spv::DecOffset, {120});
            if (nb_push) {
                ctx.m.member_decorate(st, kPushBatchedZeroSpan, spv::DecOffset, {native_buf::kZeroSpanPushOffset});
                ctx.writer_cache[kShellPushZeroSpanKey] = kPushBatchedZeroSpan;
            }
            ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
            ctx.interface.push_back(ctx.v_push);
            ctx.writer_cache[kShellPushSafeKey] = kPushBatchedSafe;
            v_batch_inst = ctx.add_private_var(ctx.t_u32);
            v_batch_wg_x = ctx.add_private_var(ctx.t_u32);
            v_batch_wg_y = ctx.add_private_var(ctx.t_u32);
            v_batch_wg_z = ctx.add_private_var(ctx.t_u32);
        } else {
            const uint32_t arr = ctx.m.t_array(ctx.t_u32, kArgDwords);
            ctx.m.decorate(arr, spv::DecArrayStride, {4});
            const uint32_t st = ctx.m.id();
            if (nb_push)
                spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                                 {st, ctx.t_u64, ctx.t_u64, arr, ctx.t_u64, ctx.t_u64, ctx.t_u64});
            else
                spv::Module::put(ctx.m.globals, spv::OpTypeStruct, {st, ctx.t_u64, ctx.t_u64, arr, ctx.t_u64});
            ctx.m.decorate(st, spv::DecBlock);
            ctx.m.member_decorate(st, 0, spv::DecOffset, {0});
            ctx.m.member_decorate(st, 1, spv::DecOffset, {8});
            ctx.m.member_decorate(st, 2, spv::DecOffset, {16});
            ctx.m.member_decorate(st, 3, spv::DecOffset, {120});
            if (nb_push) {
                ctx.m.member_decorate(st, 4, spv::DecOffset, {native_buf::kZeroSpanPushOffset});
                ctx.m.member_decorate(st, 5, spv::DecOffset, {native_buf::kNativeBufferWitnessPushOffset});
                ctx.writer_cache[kShellPushZeroSpanKey] = 4;
                ctx.writer_cache[kShellPushWitnessKey] = 5;
            }
            ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
            ctx.interface.push_back(ctx.v_push);
            ctx.writer_cache[kShellPushSafeKey] = kPushSafe;
        }
        if (ir.uses_lane_id || convergent(ctx))
            ctx.v_lane = ctx.add_private_var(ctx.t_u32);
        if (convergent(ctx)) // pass_lockstep's fact: each console wave its own host workgroup (half_form.h C3)
            ctx.wave_groups = ir.wave_groups;
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep) { // wave64 on 32-lane subgroups: which half, which wave
            // asked of the program: the rule reads the accesses' own execs, which a lowered module no longer names
            ctx.single_half_lockstep = is_single_half_compute_safe(*ctx.program);
            ctx.v_wave_half = ctx.add_private_var(ctx.t_u32);
            if (threads(ir) > 64 && ctx.wave_groups <= 1)
                ctx.v_wave_idx = ctx.add_private_var(ctx.t_u32);
        }
        if (ir.uses_lds)
            ctx.ensure_lds();
    }

    // The convergent form's exec at launch: the wave's lanes below the group's thread count.
    uint32_t launch_exec(SpvEmitCtx& ctx) {
        const uint32_t W = uint32_t(ctx.ir.wave), n = threads(ctx.ir);
        const uint32_t base = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, local_id(ctx, 0), ctx.c32(~(W - 1u)));
        const uint32_t has = ctx.bin_op(spv::OpUGreaterThan, ctx.t_bool, ctx.c32(n), base);
        const uint32_t diff = ctx.sel(ctx.t_u32, has, ctx.bin_op(spv::OpISub, ctx.t_u32, ctx.c32(n), base), ctx.c32(0));
        auto mask_of = [&](uint32_t k) {
            const uint32_t full = ctx.bin_op(spv::OpUGreaterThanEqual, ctx.t_bool, k, ctx.c32(32));
            const uint32_t sh = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, k, ctx.c32(31));
            const uint32_t part = ctx.bin_op(
                spv::OpISub, ctx.t_u32, ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, ctx.c32(1), sh), ctx.c32(1));
            return ctx.sel(ctx.t_u32, full, ctx.c32(~0u), part);
        };
        uint32_t hi = ctx.c32(0);
        if (W == 64) {
            const uint32_t hi_has = ctx.bin_op(spv::OpUGreaterThan, ctx.t_bool, diff, ctx.c32(32));
            hi = mask_of(ctx.sel(ctx.t_u32, hi_has, ctx.bin_op(spv::OpISub, ctx.t_u32, diff, ctx.c32(32)), ctx.c32(0)));
        }
        return ctx.mask_from_bits(mask_of(diff), hi);
    }

    // Thread id `axis`: the builtin, or in the convergent form x-fast from the linear index (an added lane's ids lie
    // past the group; its exec is clear).
    uint32_t thread_id(SpvEmitCtx& ctx, uint32_t axis) {
        if (!convergent(ctx))
            return local_id(ctx, axis);
        const IrModule& ir = ctx.ir;
        const uint32_t gx = ir.group[0], gy = ir.group[1], gz = ir.group[2], li = local_id(ctx, 0);
        if (axis == 0)
            return (gy == 1 && gz == 1) ? li : ctx.bin_op(OpUMod, ctx.t_u32, li, ctx.c32(gx));
        if (axis == 1) {
            const uint32_t q = ctx.bin_op(OpUDiv, ctx.t_u32, li, ctx.c32(gx));
            return gz == 1 ? q : ctx.bin_op(OpUMod, ctx.t_u32, q, ctx.c32(gy));
        }
        return ctx.bin_op(OpUDiv, ctx.t_u32, li, ctx.c32(gx * gy));
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::MaskEntry) { // independent: one invocation a launched lane, exec set
            ctx.block_val[id] = convergent(ctx) ? launch_exec(ctx) : ctx.cbool(true);
            return true;
        }
        const uint32_t idx = entry_index(ins.imm);
        switch (entry_kind(ins.imm)) {
        case EntryKind::ResBase:
            ctx.block_val[id] = ctx.push_member(kPushResBase, ctx.t_u64);
            return true;
        case EntryKind::SmpBase:
            ctx.block_val[id] = ctx.push_member(kPushSmpBase, ctx.t_u64);
            return true;
        case EntryKind::SafeAddr:
            ctx.block_val[id] = ctx.safe_addr();
            return true;
        case EntryKind::LaneId:
            ctx.block_val[id] = ctx.lane_id();
            return true;
        case EntryKind::DriverZero:
            ctx.block_val[id] = ctx.c32(0);
            return true;
        case EntryKind::RootArg: {
            if (idx >= kArgDwords)
                return ctx.fail(Reason::unsupported_form, ins, "a root argument past the parameter block's dwords");
            if (ctx.opts.batched_compute_dispatch) {
                if (!batch_inst_base) {
                    const uint32_t inst_table = ctx.push_member(kPushInstTable, ctx.t_u64);
                    const uint32_t inst_idx = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_batch_inst});
                    const uint32_t off = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64,
                                                    ctx.m.op(spv::OpUConvert, ctx.t_u64, {inst_idx}), ctx.c64(7));
                    batch_inst_base = ctx.bin_op(spv::OpIAdd, ctx.t_u64, inst_table, off);
                }
                const uint32_t addr = ctx.bin_op(spv::OpIAdd, ctx.t_u64, batch_inst_base,
                                                 ctx.c64(batched_cs::kInstanceArgsOffset + 4u * idx));
                const uint32_t ptr = ctx.m.op(spv::OpConvertUToPtr, ctx.t_pu32_psb(), {addr});
                const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                ctx.block_val[id] = ctx.m.op(spv::OpLoad, ctx.t_u32, {ptr, mem_mask, 4});
                return true;
            }
            const uint32_t p = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::PushConstant, ctx.t_u32),
                                        {ctx.v_push, ctx.c32(kPushArgs), ctx.c32(idx)});
            ctx.block_val[id] = ctx.m.op(spv::OpLoad, ctx.t_u32, {p});
            return true;
        }
        case EntryKind::GroupId:
            if (ctx.opts.batched_compute_dispatch) {
                const uint32_t var = idx == 0 ? v_batch_wg_x : (idx == 1 ? v_batch_wg_y : v_batch_wg_z);
                ctx.block_val[id] = ctx.m.op(spv::OpLoad, ctx.t_u32, {var});
            } else {
                ctx.block_val[id] =
                    ctx.m.op(spv::OpCompositeExtract, ctx.t_u32,
                             {builtin(ctx, v_wg_id, ctx.m.t_vec(ctx.t_u32, 3), spv::BuiltInWorkgroupId), idx});
            }
            if (ctx.wave_groups > 1 && idx == 0) // the console group of this wave's workgroup
                ctx.block_val[id] = ctx.bin_op(OpUDiv, ctx.t_u32, ctx.block_val[id], ctx.c32(ctx.wave_groups));
            return true;
        case EntryKind::ThreadId:
            ctx.block_val[id] = thread_id(ctx, idx);
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the compute stage has not");
        }
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        (void)id;
        if (ins.op == Op::Return)
            return true; // nothing to write back: a compute program's results are its stores
        return ctx.unimplemented(ins);
    }

    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        const uint32_t W = uint32_t(ir.wave), lx = local_x(ctx);
        const bool conv = convergent(ctx);
        const uint32_t fn = ctx.m.id();
        ctx.m.op0(spv::OpFunction, {ctx.t_void, fn, 0, ctx.t_fn_void});
        ctx.m.label(ctx.m.id());
        if (ctx.opts.batched_compute_dispatch) {
            const uint32_t flat_w =
                ctx.m.op(spv::OpCompositeExtract, ctx.t_u32,
                         {builtin(ctx, v_wg_id, ctx.m.t_vec(ctx.t_u32, 3), spv::BuiltInWorkgroupId), 0});
            const uint32_t wg_map = ctx.push_member(kPushWgMap, ctx.t_u64);
            const uint32_t entry_off = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u64,
                                                  ctx.m.op(spv::OpUConvert, ctx.t_u64, {flat_w}), ctx.c64(3));
            const uint32_t entry_addr = ctx.bin_op(spv::OpIAdd, ctx.t_u64, wg_map, entry_off);
            const uint32_t pu32 = ctx.t_pu32_psb();
            const uint32_t p0 = ctx.m.op(spv::OpConvertUToPtr, pu32, {entry_addr});
            const uint32_t p1 =
                ctx.m.op(spv::OpConvertUToPtr, pu32, {ctx.bin_op(spv::OpIAdd, ctx.t_u64, entry_addr, ctx.c64(4))});
            const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            const uint32_t w0 = ctx.m.op(spv::OpLoad, ctx.t_u32, {p0, mem_mask, 4});
            const uint32_t w1 = ctx.m.op(spv::OpLoad, ctx.t_u32, {p1, mem_mask, 4});
            ctx.m.op0(spv::OpStore, {v_batch_inst, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w0, ctx.c32(0xffffu))});
            ctx.m.op0(spv::OpStore, {v_batch_wg_x, ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w0, ctx.c32(16))});
            ctx.m.op0(spv::OpStore, {v_batch_wg_y, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w1, ctx.c32(0xffffu))});
            ctx.m.op0(spv::OpStore, {v_batch_wg_z, ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w1, ctx.c32(16))});
        }
        if (ctx.v_lane || ctx.v_lds || ctx.v_wave_half) {
            const uint32_t li =
                conv ? local_id(ctx, 0) : builtin(ctx, v_local_index, ctx.t_u32, spv::BuiltInLocalInvocationIndex);
            if (ctx.v_lds)
                shell_lds_zero(ctx, li, conv ? lx : threads(ir));
            if (ctx.v_lane)
                ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(OpUMod, ctx.t_u32, li, ctx.c32(W))});
            if (ctx.v_wave_half)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_half, ctx.single_half_lockstep ? ctx.c32(0)
                                                                     : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                                                                  ctx.bin_op(spv::OpShiftRightLogical,
                                                                                             ctx.t_u32, li, ctx.c32(5)),
                                                                                  ctx.c32(1))});
            if (ctx.v_wave_idx)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_idx, ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, li, ctx.c32(6))});
        }
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        ctx.m.op0(spv::OpReturn, {});
        ctx.m.op0(spv::OpFunctionEnd, {});

        if (conv) {
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, lx, 1, 1});
            ctx.m.extension("SPV_KHR_subgroup_uniform_control_flow");
            ctx.m.capability(spv::CapGroupNonUniform);
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeSubgroupUniformControlFlowKHR});
        } else {
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode,
                             {fn, spv::ModeLocalSize, ir.group[0], ir.group[1], ir.group[2]});
        }
        ctx.float_rules(fn);
        for (const std::vector<uint32_t>& mode : ctx.extra_exec_modes) {
            std::vector<uint32_t> ops = {fn};
            ops.insert(ops.end(), mode.begin(), mode.end());
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, ops.data(), ops.size());
        }

        Description& D = ctx.desc;
        const uint32_t n_args = uint32_t(ir.rs.dwords.size());
        D.stage = Stage::compute;
        D.root_signature_key = ir.rs.key;
        D.param_dwords = n_args;
        D.push_constant_bytes = 16 + 4 * n_args;
        D.launch = Launch::registers;
        D.reads_thread_counts = false;
        for (int k = 0; k < 3; k++)
            D.console_group[k] = D.workgroup[k] = ir.group[k];
        if (conv) {
            D.workgroup[0] = lx, D.workgroup[1] = D.workgroup[2] = 1;
            D.wave_groups = ctx.wave_groups;
            D.full_subgroups = true;
            D.required_subgroup_size =
                ctx.wave_mode == WaveMode::WorkgroupLockstep || ctx.split_wave_subgroups() ? 32u : W;
            D.extensions |= ext_subgroup_uniform_control_flow;
        }
        D.shared_bytes = (ctx.v_lds ? ctx.lds_word_count() * 4u : 0u) + ctx.xchg_shared_bytes();
        D.vgprs = ir.vgprs; // the lifter's count: an upper bound (nothing in the layer reads it)
        describe_atomic64_slots(ctx);

        std::sort(ctx.interface.begin(), ctx.interface.end());
        ctx.interface.erase(std::unique(ctx.interface.begin(), ctx.interface.end()), ctx.interface.end());
        std::vector<uint32_t> ep = {spv::ModelGLCompute, fn};
        spv::Module::put_string(ep, "main");
        ep.insert(ep.end(), ctx.interface.begin(), ctx.interface.end());
        spv::Module::put(ctx.m.entries, spv::OpEntryPoint, ep.data(), ep.size());
    }
};

} // namespace

std::unique_ptr<StageShell> make_compute_shell() {
    return std::make_unique<ComputeShell>();
}

// The group's shared memory starts at zero (design 5.11a; the console's chip does not clear it between groups,
// so a word read before the group writes it holds what an earlier group left, and zero is one value it can give,
// the same on every device): invocation `idx` of `n` zeroes four words at a time (the driver makes one 16-byte
// store of them), 4 idx, 4 (idx + n), ... below the last whole four, then invocation 0 the up to three left, then a
// workgroup barrier before the body. When pass_lds computed lds_zero_ranges, only those ranges are zeroed (and if
// empty, no zeroing loop or prologue barrier is emitted).
void shell_lds_zero(SpvEmitCtx& ctx, uint32_t idx, uint32_t n) {
    if (ctx.lds_zero_initialized())
        return;
    const uint32_t words = ctx.lds_word_count();
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    if (ctx.ir.lds_zero_computed && !ctx.ir.compute_shell && !ctx.ir.builder) {
        for (const auto& [lo, hi] : ctx.ir.lds_zero_ranges)
            if (lo < hi && lo < words)
                ranges.push_back({lo, std::min(hi, words)});
        if (ranges.empty())
            return;
    } else if (words) {
        ranges.push_back({0u, words});
    } else {
        return;
    }
    for (const auto& [lo, hi] : ranges) {
        const uint32_t len = hi - lo, whole = len & ~3u;
        if (whole) {
            const uint32_t pre = ctx.m.id(), hdr = ctx.m.id(), body = ctx.m.id(), cont = ctx.m.id(), mg = ctx.m.id();
            const uint32_t k = ctx.m.id(), next = ctx.m.id();
            uint32_t from = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, idx, ctx.c32(2));
            if (lo)
                from = ctx.bin_op(spv::OpIAdd, ctx.t_u32, from, ctx.c32(lo));
            ctx.m.op0(spv::OpBranch, {pre});
            ctx.m.label(pre);
            ctx.m.op0(spv::OpBranch, {hdr});
            ctx.m.label(hdr);
            spv::Module::put(ctx.m.code, spv::OpPhi, {ctx.t_u32, k, from, pre, next, cont});
            const uint32_t more = ctx.bin_op(spv::OpULessThan, ctx.t_bool, k, ctx.c32(lo + whole));
            ctx.m.op0(spv::OpLoopMerge, {mg, cont, 0});
            ctx.m.op0(spv::OpBranchConditional, {more, body, mg});
            ctx.m.label(body);
            for (uint32_t q = 0; q < 4; q++)
                ctx.lds_store_u32(q ? ctx.bin_op(spv::OpIAdd, ctx.t_u32, k, ctx.c32(q)) : k, ctx.c32(0));
            ctx.m.op0(spv::OpBranch, {cont});
            ctx.m.label(cont);
            spv::Module::put(ctx.m.code, spv::OpIAdd, {ctx.t_u32, next, k, ctx.c32(4 * n)});
            ctx.m.op0(spv::OpBranch, {hdr});
            ctx.m.label(mg);
        }
        if (len > whole) {
            const uint32_t then = ctx.m.id(), mg = ctx.m.id();
            const uint32_t first = ctx.bin_op(spv::OpIEqual, ctx.t_bool, idx, ctx.c32(0));
            ctx.m.op0(spv::OpSelectionMerge, {mg, 0});
            ctx.m.op0(spv::OpBranchConditional, {first, then, mg});
            ctx.m.label(then);
            for (uint32_t w = lo + whole; w < hi; w++)
                ctx.lds_store_u32(ctx.c32(w), ctx.c32(0));
            ctx.m.op0(spv::OpBranch, {mg});
            ctx.m.label(mg);
        }
    }
    uint32_t sem = spv::MemSemAcquireRelease | spv::MemSemWorkgroupMemory;
    if (ctx.vulkan_memory_model)
        sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
    ctx.m.op0(spv::OpControlBarrier, {ctx.c32(spv::ScopeWorkgroup), ctx.c32(spv::ScopeWorkgroup), ctx.c32(sem)});
}

} // namespace xlat::ir
