// Unit E5: barriers, fragment interpolation, and exports -> SPIR-V.
// LDS read/write/atomic are lowered unconditionally to LowLds* in lower_lds.cpp and serialized in spv_serialize.cpp.
// Interpolation for the compute test shell and the pixel stage (its inputs from shell_pixel.cpp); exports for the
// compute test shell (a stage's are its shell's).
#include "half_form.h"
#include "lower.h"
#include "shell_pixel.h"
#include "shell_vertex.h"
#include "spv_emit.h"

namespace xlat::ir {

namespace {

// The export and geometry stages' shared memory: the ring, an invocation's own array (lower.h).
bool ring(const SpvEmitCtx& ctx) {
    return lds_is_ring(ctx.ir);
}

// A barrier of `scope` (workgroup or subgroup), made where it is valid: a workgroup barrier in a group-uniform block,
// or anywhere in a group of one console wave in a convergent mode, whose branches are all on wave-wide values (ir.h 3B;
// choose_wave_mode_compute C3); a subgroup barrier in a convergent mode only. `sem` the memory it orders.
bool barrier(SpvEmitCtx& ctx, const IrInst& ins, bool workgroup, uint32_t sem, const char* what) {
    const bool one_wave = is_one_wave_group(ctx.ir) && ctx.wave_mode != WaveMode::Independent;
    if (workgroup && !ctx.ir.blocks[ins.block].group_uniform && !one_wave)
        return ctx.fail(Reason::unsupported_construct, ins,
                        std::string("workgroup ") + what + " inside non-group-uniform control flow");
    if (!workgroup && ctx.wave_mode == WaveMode::Independent)
        return ctx.fail(Reason::unsupported_construct, ins,
                        std::string("subgroup ") + what + " in the independent wave mode");
    if (ctx.vulkan_memory_model && (sem & spv::MemSemAcquireRelease))
        sem |= spv::MemSemMakeAvailable | spv::MemSemMakeVisible;
    ctx.m.op0(spv::OpControlBarrier, {ctx.c32(workgroup ? spv::ScopeWorkgroup : spv::ScopeSubgroup),
                                      ctx.c32(spv::ScopeWorkgroup), ctx.c32(sem)});
    return true;
}

// Op::Barrier (s_barrier, or one a pass inserts with its scope in `sub`): today's s_barrier orders shared and buffer
// memory (lower/control.cpp: acquire-release, uniform and workgroup memory). In the export and geometry stages the ring
// is an invocation's own and the stage interface orders it: nothing (as today).
bool barrier_op(SpvEmitCtx& ctx, const IrInst& ins) {
    if (ring(ctx))
        return true;
    const bool lds_only = (ins.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)) != 0;
    const uint32_t sem = lds_only ? (spv::MemSemAcquireRelease | spv::MemSemWorkgroupMemory)
                                  : (spv::MemSemAcquireRelease | spv::MemSemUniformMemory | spv::MemSemWorkgroupMemory |
                                     spv::MemSemImageMemory);
    return barrier(ctx, ins, ins.sub == Barrier_Workgroup, sem, lds_only ? "LDS barrier" : "barrier");
}

// The three parameters of attribute `attr` channel `ch` in the compute test shell as f32 values: the hardware's LDS
// layout of them (m0 = 0), P0 at word 12a + 2c, P10 at 12a + 2c + 1, P20 at 12a + 8 + c of the case's input tail
// (measured on gfx1036, sim/../hw/interp.py LdsParams). A 16-bit form reads the half `high` names of each word.
void test_shell_params(SpvEmitCtx& ctx, const IrInst& ins, uint32_t p[3]) {
    const bool f16 = ins.op == Op::InterpP1llF16 || ins.op == Op::InterpP2F16;
    const uint32_t attr = interp_attr(ins.imm), ch = interp_chan(ins.imm);
    const uint32_t nv = ctx.push_member(kShellPushNv, ctx.t_u32), lanes = ctx.push_member(kShellPushLanes, ctx.t_u32);
    const uint32_t base =
        ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kInV), ctx.bin_op(spv::OpIMul, ctx.t_u32, nv, lanes));
    const uint32_t at[3] = {12 * attr + 2 * ch, 12 * attr + 2 * ch + 1, 12 * attr + 8 + ch};
    for (int k = 0; k < 3; k++) {
        uint32_t w = ctx.shell_in_word(ctx.bin_op(spv::OpIAdd, ctx.t_u32, base, ctx.c32(at[k])));
        if (f16)
            w = ctx.f16_to_f32(interp_high(ins.imm) ? ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w, ctx.c32(16))
                                                    : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w, ctx.c32(0xffff)));
        p[k] = ctx.bitcast(ctx.t_f32, w);
    }
}

// An f32 operand flushed as MODE says (an interpolation's I, J or accumulator).
uint32_t flushed(SpvEmitCtx& ctx, ValueId v) {
    return ctx.bitcast(ctx.t_f32, ctx.flush_f32(ctx.bitcast(ctx.t_u32, ctx.val(v))));
}

// An attribute channel's three parameters (P0, P10, P20): the pixel shell's per-vertex inputs, or the compute test
// shell's LDS layout.
bool interp_params(SpvEmitCtx& ctx, const IrInst& ins, uint32_t p[3]) {
    if (!ctx.ir.compute_shell)
        return pixel_interp_params(ctx, ins, p);
    test_shell_params(ctx, ins, p);
    return true;
}

bool interp_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    const bool pixel = !ctx.ir.compute_shell && ctx.ir.stage == Stage::pixel;
    if (!ctx.ir.compute_shell && !pixel)
        return ctx.fail(Reason::unsupported_form, ins,
                        "interpolation outside the compute test shell and the pixel stage");
    if (pixel) { // a plain input (a pair the device interpolates, a flat word) is the pixel shell's
        bool handled = false;
        if (!pixel_interp_input(ctx, id, ins, handled) || handled)
            return !ctx.failed;
    }
    switch (ins.op) {
    case Op::InterpMov: {
        const uint32_t sel = interp_param(ins.imm); // 0 P10, 1 P20, 2 P0
        if (sel > 2)
            return ctx.fail(Reason::unsupported_form, ins, "interpolation parameter selector");
        uint32_t p[3];
        if (!interp_params(ctx, ins, p))
            return false;
        ctx.set_val(id, sel == 0 ? p[1] : sel == 1 ? p[2] : p[0]);
        return true;
    }
    case Op::InterpP1:
    case Op::InterpP2: { // both steps round once (fused): measured on gfx1036 (hw README, "interp")
        uint32_t p[3];
        if (!interp_params(ctx, ins, p))
            return false;
        const uint32_t r = ins.op == Op::InterpP1 ? ctx.fma_f32(ctx.val(ins.args[0]), p[1], p[0], true)
                                                  : ctx.fma_f32(ctx.val(ins.args[1]), p[2], ctx.val(ins.args[0]), true);
        ctx.set_val(id, r);
        return true;
    }
    case Op::InterpP1llF16: { // P10 * I + P0 from the halves, rounded once to f32; I flushed as MODE says
        uint32_t p[3];
        if (!interp_params(ctx, ins, p))
            return false;
        ctx.set_val(id, ctx.fma_f32(flushed(ctx, ins.args[0]), p[1], p[0], true));
        return true;
    }
    case Op::InterpP2F16: {
        // P20 * J + S to f16 into the low half as MODE[3:2] at this instruction rounds, the upper half kept
        if (ins.fp_mode != 0 && ins.fp_mode != 3)
            return ctx.fail(Reason::unsupported_form, ins, "f16 rounding other than nearest even or toward zero");
        uint32_t p[3];
        if (!interp_params(ctx, ins, p))
            return false;
        const uint32_t h = ctx.fma_f16(flushed(ctx, ins.args[1]), p[2], flushed(ctx, ins.args[0]), ins.fp_mode);
        ctx.set_val(id, ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32,
                                   ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, ctx.val(ins.args[2]), ctx.c32(0xffff0000u)),
                                   ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, h, ctx.c32(0xffff))));
        return true;
    }
    default: // InterpAttr: the fused pair, a pixel shell's input
        return ctx.fail(Reason::unsupported_form, ins, "fused interpolation outside a pixel shell");
    }
}

// Export in the compute test shell (its emit_export): slot s at kOutV + nv + 5 s, four values and a word
// {en | compr << 4 | done << 5 | vm << 6}.
bool export_op(SpvEmitCtx& ctx, const IrInst& ins) {
    if (!ctx.ir.compute_shell) // a stage's exports are its shell's (StageShell::emit_export)
        return ctx.fail(Reason::unsupported_form, ins, "export outside the compute test shell");
    const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
    const int slot = exp_slot(tgt);
    if (slot < 0)
        return ctx.fail(Reason::unsupported_form, ins,
                        "export target " + std::to_string(tgt) + " (the compute test shell has no slot for it)");
    return export_with(ctx, ins, [&](const uint32_t* vals) {
        const uint32_t nv = ctx.push_member(kShellPushNv, ctx.t_u32);
        const uint32_t base = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(kOutV + kExpWords * uint32_t(slot)), nv);
        const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        auto put = [&](uint32_t k, uint32_t v) {
            ctx.m.op0(spv::OpStore,
                      {ctx.shell_out_ptr(ctx.bin_op(spv::OpIAdd, ctx.t_u32, base, ctx.c32(k))), v, mem_mask, 4});
        };
        for (uint32_t k = 0; k < 4; k++)
            if (vals[k])
                put(k, vals[k]);
        put(4, ctx.c32(en | uint32_t(exp_compr(ins.imm)) << 4 | uint32_t(exp_done(ins.imm)) << 5 |
                       uint32_t(exp_vm(ins.imm)) << 6));
        return true;
    });
}

} // namespace

// The channel values of an export (16-bit halves unpacked as raw bits when compressed; 0 for a channel not written,
// and for every channel of `null`), and the export made in the lanes on.
bool export_with(SpvEmitCtx& ctx, const IrInst& ins, const std::function<bool(const uint32_t*)>& put) {
    const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
    uint32_t vals[4] = {};
    for (int k = 0; k < 4; k++) {
        if (!(en >> k & 1) || tgt == 9)
            continue;
        if (exp_compr(ins.imm)) { // channel k: a half of the word args[k & ~1] carries
            const uint32_t w = ctx.val(ins.args[k & ~1]);
            vals[k] = (k & 1) ? ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w, ctx.c32(16))
                              : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w, ctx.c32(0xffff));
        } else {
            vals[k] = ctx.val(ins.args[k]);
        }
    }
    const ExecGuard g = ctx.exec_guard_begin(ins.extra.empty() ? 0 : ins.extra[0]);
    const bool ok = put(vals);
    ctx.exec_guard_end(g);
    return ok;
}

bool emit_lds_io_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    switch (ins.op) {
    case Op::InterpP1:
    case Op::InterpP2:
    case Op::InterpMov:
    case Op::InterpP1llF16:
    case Op::InterpP2F16:
    case Op::InterpAttr:
        return interp_op(ctx, id, ins);
    case Op::Export:
        return export_op(ctx, ins);
    case Op::Barrier: // once the core hands it here
        return barrier_op(ctx, ins);
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
