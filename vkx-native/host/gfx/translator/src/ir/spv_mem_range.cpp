// Canonical value peeling, IR dominator queries, and descriptor binding planning for the memory writer.
#include "spv_mem_impl.h"

#include "ir_dom.h"

namespace xlat::ir::mem {

ValueId canon_copy(const IrModule& ir, ValueId v) {
    for (int depth = 0; depth < 16 && v && v < ir.insts.size(); depth++) {
        const IrInst& i = ir.insts[v];
        if (i.op == Op::Copy || (i.op == Op::Bitcast && i.args[0] && i.args[0] < ir.insts.size() &&
                                 (ir.insts[i.args[0]].ty == Ty::U32 || ir.insts[i.args[0]].ty == Ty::F32)))
            v = i.args[0];
        else
            break;
    }
    return v;
}

// Strips operations on a descriptor's high word that provably leave bits 15:0 (the 48-bit address high bits)
// unchanged, so descriptors sharing a base pointer with different strides/flags share one base decode.
ValueId canon_addr_hi(const IrModule& ir, ValueId v) {
    for (int depth = 0; depth < 16 && v && v < ir.insts.size(); depth++) {
        const IrInst& i = ir.insts[v];
        uint32_t c = 0;
        if (i.op == Op::Copy || (i.op == Op::Bitcast && i.args[0] && i.args[0] < ir.insts.size() &&
                                 (ir.insts[i.args[0]].ty == Ty::U32 || ir.insts[i.args[0]].ty == Ty::F32)))
            v = i.args[0];
        else if (i.op == Op::IOr && ir.is_const32(i.args[1], c) && (c & 0xffffu) == 0)
            v = i.args[0];
        else if (i.op == Op::IOr && ir.is_const32(i.args[0], c) && (c & 0xffffu) == 0)
            v = i.args[1];
        else if (i.op == Op::IAnd && ir.is_const32(i.args[1], c) && (c & 0xffffu) == 0xffffu)
            v = i.args[0];
        else if (i.op == Op::IAnd && ir.is_const32(i.args[0], c) && (c & 0xffffu) == 0xffffu)
            v = i.args[1];
        else if ((i.op == Op::IBitset1 || i.op == Op::IBitset0) && ir.is_const32(i.args[1], c) && (c & 31u) >= 16u)
            v = i.args[0];
        else
            break;
    }
    return v;
}

// Whether IrBlock a dominates IrBlock b: the IR's dominators (Cooper, Harvey and Kennedy over ir.rpo), made once a
// module and kept in the writer's cache as {rpo index, idom} per block.
bool ir_dominates(SpvEmitCtx& ctx, BlockId a, BlockId b) {
    std::vector<uint32_t>& d = ctx.writer_vec_cache["mem.idom"];
    if (d.size() != 2 * ctx.ir.blocks.size()) {
        if (ctx.ir.rpo.empty())
            return a == b;
        IrDom::build(ctx.ir, d);
    }
    return IrDom::dominates(d, a, b);
}

} // namespace xlat::ir::mem

namespace xlat::ir {

using namespace mem;

void plan_descriptor_bindings(SpvEmitCtx& ctx) {
    const IrModule& ir = ctx.ir;
    if (ir.compute_shell || ir.rpo.empty() || !(ir.passes_run & Pass_Origins))
        return;
    const std::vector<uint32_t> loop_depth = compute_loop_depths(ctx);
    plan_cbv_ubo_slots(ctx, loop_depth);
    plan_buf_ssbo_slots(ctx, loop_depth);
    if (ir.outlined.empty())
        plan_native_buffer_slots(ctx, loop_depth);
}

} // namespace xlat::ir
