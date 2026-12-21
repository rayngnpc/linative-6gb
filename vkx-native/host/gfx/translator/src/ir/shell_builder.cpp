// The builder's programs (design 5.11), carried over from src/emit/shell_builder.cpp: launched through the root
// table, not a PRIV root signature. The parameter block: res_base, smp_base, P[0..1] the root table's 64-bit address
// (byte 16), the dispatch's thread counts (byte 64; zero when the dispatch counts groups), the safe word of 5.2 (byte
// 120). One invocation a lane, the workgroup the console's group rounded up to whole waves (5.9); s[0:1] the root
// table, s2 = s3 = 0, s4 the group id, v0 the thread id (continuing past the group in the added lanes). A lane starts
// with exec set when it is inside the console's group and below the thread counts. Every address the program forms
// is looked up (5.13: the root table is verbatim), which the memory writer does from ir.builder.
#include "shell.h"

#include <algorithm>
#include <string>

namespace xlat::ir {

namespace {

enum : uint16_t { OpUMod = 137 };

constexpr uint32_t kPushResBase = 0, kPushSmpBase = 1, kPushArgs = 2, kPushCounts = 3, kPushSafe = 4;

struct BuilderShell final : StageShell {
    uint32_t v_wg_id = 0, v_local_id = 0;

    static bool convergent(const SpvEmitCtx& ctx) { return ctx.wave_mode != WaveMode::Independent; }
    static uint32_t local_x(const IrModule& ir) {
        const uint32_t w = uint32_t(ir.wave);
        return (ir.group[0] + w - 1) / w * w; // whole waves: the added lanes start with exec clear
    }

    uint32_t builtin_x(SpvEmitCtx& ctx, uint32_t& var, uint32_t id, uint32_t axis) {
        const uint32_t t3 = ctx.m.t_vec(ctx.t_u32, 3);
        if (!var) {
            var = ctx.m.variable(ctx.m.t_ptr(spv::Input, t3), spv::Input);
            ctx.m.decorate(var, spv::DecBuiltIn, {id});
            ctx.interface.push_back(var);
        }
        return ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {ctx.m.op(spv::OpLoad, t3, {var}), axis});
    }
    uint32_t lx(SpvEmitCtx& ctx) { return builtin_x(ctx, v_local_id, spv::BuiltInLocalInvocationId, 0); }
    uint32_t wg(SpvEmitCtx& ctx, uint32_t axis) { return builtin_x(ctx, v_wg_id, spv::BuiltInWorkgroupId, axis); }
    uint32_t push_word(SpvEmitCtx& ctx, uint32_t member, uint32_t k) {
        return ctx.m.op(spv::OpLoad, ctx.t_u32,
                        {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::PushConstant, ctx.t_u32),
                                  {ctx.v_push, ctx.c32(member), ctx.c32(k)})});
    }

    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        const uint32_t arr = ctx.m.t_array(ctx.t_u32, 12), arr4 = ctx.m.t_array(ctx.t_u32, 4);
        ctx.m.decorate(arr, spv::DecArrayStride, {4});
        ctx.m.decorate(arr4, spv::DecArrayStride, {4});
        const uint32_t st = ctx.m.id();
        const bool nb_push = ctx.opts.native_buffer_caps.supports_zero_span();
        if (nb_push)
            spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                             {st, ctx.t_u64, ctx.t_u64, arr, arr4, ctx.t_u64, ctx.t_u64, ctx.t_u64});
        else
            spv::Module::put(ctx.m.globals, spv::OpTypeStruct, {st, ctx.t_u64, ctx.t_u64, arr, arr4, ctx.t_u64});
        ctx.m.decorate(st, spv::DecBlock);
        const uint32_t offs[5] = {0, 8, 16, 64, 120};
        for (uint32_t k = 0; k < 5; k++)
            ctx.m.member_decorate(st, k, spv::DecOffset, {offs[k]});
        if (nb_push) {
            ctx.m.member_decorate(st, 5, spv::DecOffset, {native_buf::kZeroSpanPushOffset});
            ctx.m.member_decorate(st, 6, spv::DecOffset, {native_buf::kNativeBufferWitnessPushOffset});
            ctx.writer_cache[kShellPushZeroSpanKey] = 5;
            ctx.writer_cache[kShellPushWitnessKey] = 6;
        }
        ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
        ctx.interface.push_back(ctx.v_push);
        ctx.writer_cache[kShellPushSafeKey] = kPushSafe;
        if (ir.uses_lane_id || convergent(ctx))
            ctx.v_lane = ctx.add_private_var(ctx.t_u32);
        if (ctx.wave_mode == WaveMode::WorkgroupLockstep) {
            ctx.v_wave_half = ctx.add_private_var(ctx.t_u32);
            if (ir.group[0] > 64)
                ctx.v_wave_idx = ctx.add_private_var(ctx.t_u32);
        }
        if (ir.uses_lds)
            ctx.ensure_lds();
    }

    // Whether `id` is below `count`, a count of zero meaning no limit (a dispatch that counts groups).
    uint32_t below(SpvEmitCtx& ctx, uint32_t id, uint32_t count) {
        return ctx.bin_op(spv::OpLogicalOr, ctx.t_bool, ctx.bin_op(spv::OpIEqual, ctx.t_bool, count, ctx.c32(0)),
                          ctx.bin_op(spv::OpULessThan, ctx.t_bool, id, count));
    }

    // The launch exec. Independent: this lane, inside the console's group and below the thread counts. Convergent: the
    // wave's lanes below the count of such lanes in the group.
    uint32_t launch_exec(SpvEmitCtx& ctx) {
        const IrModule& ir = ctx.ir;
        const uint32_t gx = ir.group[0], l = lx(ctx);
        const uint32_t tc0 = push_word(ctx, kPushCounts, 0), tc1 = push_word(ctx, kPushCounts, 1),
                       tc2 = push_word(ctx, kPushCounts, 2);
        const uint32_t gok =
            ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, below(ctx, wg(ctx, 1), tc1), below(ctx, wg(ctx, 2), tc2));
        const uint32_t base_x = ctx.bin_op(spv::OpIMul, ctx.t_u32, wg(ctx, 0), ctx.c32(gx));
        if (!convergent(ctx)) {
            uint32_t e = ctx.bin_op(spv::OpULessThan, ctx.t_bool, l, ctx.c32(gx));
            e = ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, e,
                           below(ctx, ctx.bin_op(spv::OpIAdd, ctx.t_u32, base_x, l), tc0));
            return ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, e, gok);
        }
        const uint32_t has_x = ctx.bin_op(spv::OpUGreaterThan, ctx.t_bool, tc0, base_x);
        const uint32_t rem_x = ctx.sel(ctx.t_u32, has_x, ctx.bin_op(spv::OpISub, ctx.t_u32, tc0, base_x), ctx.c32(0));
        const uint32_t clamped =
            ctx.sel(ctx.t_u32, ctx.bin_op(spv::OpULessThan, ctx.t_bool, rem_x, ctx.c32(gx)), rem_x, ctx.c32(gx));
        const uint32_t lim_x =
            ctx.sel(ctx.t_u32, ctx.bin_op(spv::OpIEqual, ctx.t_bool, tc0, ctx.c32(0)), ctx.c32(gx), clamped);
        const uint32_t n = ctx.sel(ctx.t_u32, gok, lim_x, ctx.c32(0)); // lanes launched in the group
        const uint32_t W = uint32_t(ir.wave);
        const uint32_t wave_base = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, l, ctx.c32(~(W - 1u)));
        const uint32_t has = ctx.bin_op(spv::OpUGreaterThan, ctx.t_bool, n, wave_base);
        const uint32_t diff = ctx.sel(ctx.t_u32, has, ctx.bin_op(spv::OpISub, ctx.t_u32, n, wave_base), ctx.c32(0));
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

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::MaskEntry) {
            ctx.block_val[id] = launch_exec(ctx);
            return true;
        }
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
        case EntryKind::RootTableAddrLo:
            ctx.block_val[id] = push_word(ctx, kPushArgs, 0);
            return true;
        case EntryKind::RootTableAddrHi:
            ctx.block_val[id] = push_word(ctx, kPushArgs, 1);
            return true;
        case EntryKind::GroupId:
            ctx.block_val[id] = wg(ctx, 0);
            return true;
        case EntryKind::ThreadId:
            ctx.block_val[id] = lx(ctx);
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the builder's launch has not");
        }
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        (void)id;
        if (ins.op == Op::Return)
            return true; // its results are its stores
        return ctx.unimplemented(ins);
    }

    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        const uint32_t W = uint32_t(ir.wave), lxs = local_x(ir);
        const bool conv = convergent(ctx);
        const uint32_t fn = ctx.m.id();
        ctx.m.op0(spv::OpFunction, {ctx.t_void, fn, 0, ctx.t_fn_void});
        ctx.m.label(ctx.m.id());
        if (ctx.v_lane || ctx.v_lds || ctx.v_wave_half) {
            const uint32_t l = lx(ctx);
            if (ctx.v_lds)
                shell_lds_zero(ctx, l, lxs);
            if (ctx.v_lane)
                ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(OpUMod, ctx.t_u32, l, ctx.c32(W))});
            if (ctx.v_wave_half)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_half,
                           ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                      ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, l, ctx.c32(5)), ctx.c32(1))});
            if (ctx.v_wave_idx)
                ctx.m.op0(spv::OpStore,
                          {ctx.v_wave_idx, ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, l, ctx.c32(6))});
        }
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        ctx.m.op0(spv::OpReturn, {});
        ctx.m.op0(spv::OpFunctionEnd, {});

        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeLocalSize, lxs, 1, 1});
        ctx.float_rules(fn);
        if (conv) {
            ctx.m.extension("SPV_KHR_subgroup_uniform_control_flow");
            ctx.m.capability(spv::CapGroupNonUniform);
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeSubgroupUniformControlFlowKHR});
        }
        for (const std::vector<uint32_t>& mode : ctx.extra_exec_modes) {
            std::vector<uint32_t> ops = {fn};
            ops.insert(ops.end(), mode.begin(), mode.end());
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, ops.data(), ops.size());
        }

        Description& D = ctx.desc;
        D.stage = Stage::compute;
        D.push_constant_bytes = 80;
        D.launch = Launch::root_table;
        D.reads_thread_counts = true;
        D.param_dwords = 2;
        for (int k = 0; k < 3; k++)
            D.console_group[k] = ir.group[k];
        D.workgroup[0] = lxs, D.workgroup[1] = D.workgroup[2] = 1;
        D.vgprs = ir.vgprs;
        if (conv) {
            D.full_subgroups = true;
            D.required_subgroup_size = ctx.wave_mode == WaveMode::WorkgroupLockstep ? 32u : W;
            D.extensions |= ext_subgroup_uniform_control_flow;
        }
        D.shared_bytes = (ctx.v_lds ? ctx.lds_word_count() * 4u : 0u) + ctx.xchg_shared_bytes();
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

std::unique_ptr<StageShell> make_builder_shell() {
    return std::make_unique<BuilderShell>();
}

} // namespace xlat::ir
