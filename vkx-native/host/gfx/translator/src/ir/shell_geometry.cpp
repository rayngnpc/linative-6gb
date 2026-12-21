// The export and geometry stages (design: "Geometry (195 pairs)"), carried over from src/emit/stage_geometry.cpp: the
// console's merged export + geometry wave as a Vulkan vertex shader and a geometry shader.
//
// On the console the export stage (payload 0 of a two-payload vertex container) runs a vertex per lane, stores its
// outputs to the local data share (the ring), waits at a barrier and jumps into the geometry program, which reads its
// primitive's vertices from the ring at the offsets in v0 (vertices 0 and 1, low and high halves) and v1 (vertex 2),
// writes each vertex it emits to the ring and sends MSG_GS emit and cut. A ring vertex is its signature's registers in
// order, 16 bytes each (word 4r + c is register r, component c).
//
// Here one invocation is lane 0 of its own wave, and the ring is an invocation's own array (zero at the start; the
// shared-memory writer addresses it, spv_lds_io.cpp, and makes no barrier: the stage interface orders it):
// - the export stage writes its vertex at word 0 (s3 says one vertex) and the shell outputs the words: SV_Position as
//   the position, each other element at its location, the four words of its register typed by the element;
// - the geometry stage puts its three input vertices at words 0, S and 2S (S the input vertex's words) and gives the
//   program v0 = S << 16, v1 = 2S; the program's emitted vertices go to the output region it computes from s2 (the
//   output base), its driver record's word (+0xb8 of s[8:9], which the shell points at the always-zero safe word) and
//   the lane index (0); emit k copies vertex k of that region to the outputs and calls EmitVertex, cut EndPrimitive.
// That equals the console's lane while the values the shell invents to place a lane in the ring reach nothing but
// shared-memory addresses, exec and the message registers; a between-lane channel is refused (independent only).
#include "shell_vertex.h"

#include "../emit.h" // location_of

#include <algorithm>
#include <string>

namespace xlat {
Element sig_element(const SigElement& e, uint32_t loc); // emit/locations.cpp
} // namespace xlat

namespace xlat::ir {

namespace {

constexpr uint32_t kDriverRecordWord = 0xb8; // the geometry program's s_load from s[8:9]: its output base's word

// A ring vertex's words: four per register of the signature, through its highest register.
uint32_t ring_vertex_words(const std::vector<SigElement>& sig) {
    uint32_t n = 0;
    for (const SigElement& e : sig)
        n = std::max(n, 4 * (e.reg + 1));
    return n ? n : 4;
}

// The geometry program's output region starts past its three input vertices, at a multiple of 256 bytes.
uint32_t gs_out_base_words(const IrModule& ir) {
    return (3 * ring_vertex_words(ir.isg) + 63) / 64 * 64;
}

// The ring: an invocation's own array of `words`, zero at the start.
void declare_ring(SpvEmitCtx& ctx, uint32_t words) {
    const uint32_t arr = ctx.m.t_array_plain(ctx.t_u32, words);
    ctx.v_lds = ctx.m.id();
    spv::Module::put(
        ctx.m.globals, spv::OpVariable,
        {ctx.m.t_ptr(spv::Private, arr), ctx.v_lds, spv::Private, ctx.m.intern(46 /* OpConstantNull */, {arr}, true)});
    ctx.interface.push_back(ctx.v_lds);
    ctx.lds_words_ = words;
}

uint32_t ring_ptr(SpvEmitCtx& ctx, uint32_t word) {
    return ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ctx.t_u32), {ctx.v_lds, word});
}

// The four ring words of register `reg` of the vertex at word `base` (an id), as a vec4 of `ty`.
uint32_t ring_vec4(SpvEmitCtx& ctx, uint32_t base, uint32_t reg, uint32_t ty) {
    uint32_t w[4];
    for (uint32_t ch = 0; ch < 4; ch++) {
        w[ch] = ctx.m.op(spv::OpLoad, ctx.t_u32,
                         {ring_ptr(ctx, ctx.bin_op(spv::OpIAdd, ctx.t_u32, base, ctx.c32(4 * reg + ch)))});
        if (ty != ctx.t_u32)
            w[ch] = ctx.bitcast(ty, w[ch]);
    }
    return ctx.m.op(spv::OpCompositeConstruct, ctx.m.t_vec(ty, 4), {w[0], w[1], w[2], w[3]});
}

uint32_t output(SpvEmitCtx& ctx, const SigElement& e, uint32_t ty) {
    const uint32_t v = ctx.m.variable(ctx.m.t_ptr(spv::Output, ctx.m.t_vec(ty, 4)), spv::Output);
    if (e.system_value == 1)
        ctx.m.decorate(v, spv::DecBuiltIn, {spv::BuiltInPosition});
    else
        ctx.m.decorate(v, spv::DecLocation, {uint32_t(location_of(e.semantic, e.index))});
    ctx.interface.push_back(v);
    return v;
}

} // namespace

// The elements a stage passes on (describe_export, describe_geometry): the position and the non-system ones.
void describe_elements(const std::vector<SigElement>& sig, std::vector<Element>& out) {
    for (const SigElement& e : sig)
        if (e.system_value == 0 || e.system_value == 1)
            out.push_back(sig_element(e, e.system_value == 1 ? ~0u : uint32_t(location_of(e.semantic, e.index))));
}

namespace {

bool element_ok(SpvEmitCtx& ctx, const std::vector<SigElement>& sig, const char* part) {
    for (const SigElement& e : sig)
        if (e.system_value == 0 && location_of(e.semantic, e.index) < 0) {
            IrInst none;
            return ctx.fail(Reason::unsupported_form, none,
                            std::string(part) + " element " + e.semantic + std::to_string(e.index) +
                                " has no location");
        }
    return true;
}

// The export stage: s3 = one vertex, one primitive, wave 0 of its group (bits 7:0, 15:8, 27:24); v5 the vertex index
// less the base vertex; v0..v4, the geometry program's launch values it keeps for the jump, zero (the lifter's).
struct ExportShell final : RootShell {
    void declare_vars(SpvEmitCtx& ctx) override {
        declare_params(ctx, needs_safe_address(*ctx.program));
        declare_ring(ctx, ring_vertex_words(ctx.ir.osg));
        ctx.v_lane = ctx.add_private_var(ctx.t_u32); // lane 0 of its own wave (stored in main)
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        bool handled = false;
        if (!root_entry(ctx, id, ins, handled) || handled)
            return !ctx.failed;
        switch (entry_kind(ins.imm)) {
        case EntryKind::ExportStateReg:
            ctx.block_val[id] = ctx.c32(1u | 1u << 8);
            return true;
        case EntryKind::VertexId:
            ctx.block_val[id] = vertex_index(ctx);
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the export stage has not");
        }
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::Return)
            return true;
        if (ins.op == Op::VertexFetch)
            return fetch(ctx, id, ins);
        return ctx.fail(Reason::unsupported_form, ins, "a message from an export stage");
    }

    // The vertex the program stored at word 0 of the ring, as the vertex's outputs.
    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        if (!independent(ctx, "export") || !element_ok(ctx, ir.osg, "OSG1"))
            return;
        const uint32_t fn = open_main(ctx);
        ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.c32(0)});
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        for (const SigElement& e : ir.osg) {
            if (e.system_value != 0 && e.system_value != 1)
                continue;
            const uint32_t ty = e.system_value == 1 ? ctx.t_f32 : elem_type(ctx, e);
            ctx.m.op0(spv::OpStore, {output(ctx, e, ty), ring_vec4(ctx, ctx.c32(0), e.reg, ty)});
        }
        close_main(ctx, fn, spv::ModelVertex);
        describe_root(ctx, Stage::export_vertex);
        if (ir.uses_fetch)
            for (const SigElement& e : ir.isg)
                if (e.system_value == 0)
                    ctx.desc.inputs.push_back(sig_element(e, e.reg));
        describe_elements(ir.osg, ctx.desc.outputs);
    }
};

// The geometry stage: s2 the output region's byte offset, s3 = one primitive (bits 15:8), s[8:9] the driver record (the
// safe word less the record's offset), v0 and v1 the input vertices' word offsets, v2 the primitive index.
struct GeometryShell final : RootShell {
    uint32_t v_count = 0;          // the vertices emitted so far
    std::vector<uint32_t> outputs; // per OSG1 element: its output (0: none)

    uint32_t S(const IrModule& ir) const { return ring_vertex_words(ir.isg); }

    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        ctx.m.capability(spv::CapGeometry);
        declare_params(ctx, true);
        declare_ring(ctx, gs_out_base_words(ir) + ir.gs_max_vertices * ring_vertex_words(ir.osg));
        ctx.v_lane = ctx.add_private_var(ctx.t_u32); // lane 0 of its own wave (stored in main)
        v_count = ctx.m.id();
        spv::Module::put(ctx.m.globals, spv::OpVariable,
                         {ctx.m.t_ptr(spv::Private, ctx.t_u32), v_count, spv::Private, ctx.c32(0)});
        ctx.interface.push_back(v_count);
        outputs.assign(ir.osg.size(), 0);
        for (size_t e = 0; e < ir.osg.size(); e++) {
            const SigElement& el = ir.osg[e];
            if (el.system_value == 1 || (el.system_value == 0 && location_of(el.semantic, el.index) >= 0))
                outputs[e] = output(ctx, el, el.system_value == 1 ? ctx.t_f32 : elem_type(ctx, el));
        }
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        bool handled = false;
        if (!root_entry(ctx, id, ins, handled) || handled)
            return !ctx.failed;
        const IrModule& ir = ctx.ir;
        auto record = [&] { // the driver record: its word at +0xb8 is the safe word's (zero)
            return ctx.bin_op(spv::OpISub, ctx.t_u64, ctx.safe_addr(), ctx.c64(kDriverRecordWord));
        };
        switch (entry_kind(ins.imm)) {
        case EntryKind::GsOutBase:
            ctx.block_val[id] = ctx.c32(4 * gs_out_base_words(ir));
            return true;
        case EntryKind::GsStateReg:
            ctx.block_val[id] = ctx.c32(1u << 8);
            return true;
        case EntryKind::GsDriverRecLo:
            ctx.block_val[id] = ctx.un_op(spv::OpUConvert, ctx.t_u32, record());
            return true;
        case EntryKind::GsDriverRecHi:
            ctx.block_val[id] = ctx.un_op(spv::OpUConvert, ctx.t_u32,
                                          ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u64, record(), ctx.c32(32)));
            return true;
        case EntryKind::GsVertOff01:
            ctx.block_val[id] = ctx.c32(S(ir) << 16);
            return true;
        case EntryKind::GsVertOff2:
            ctx.block_val[id] = ctx.c32(2 * S(ir));
            return true;
        case EntryKind::GsPrimId:
            ctx.block_val[id] = builtin(ctx, 7 /* PrimitiveId */);
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the geometry stage has not");
        }
    }

    // MSG_GS emit: vertex k of the output region (k the vertices emitted so far) to the outputs, then EmitVertex; one
    // past the program's PSV0 count is not emitted (the console drops it too). Cut: EndPrimitive.
    void emit(SpvEmitCtx& ctx) {
        const IrModule& ir = ctx.ir;
        const uint32_t R = ring_vertex_words(ir.osg);
        const uint32_t k = ctx.m.op(spv::OpLoad, ctx.t_u32, {v_count});
        const uint32_t yes = ctx.m.id(), merge = ctx.m.id();
        const uint32_t room = ctx.bin_op(spv::OpULessThan, ctx.t_bool, k, ctx.c32(ir.gs_max_vertices));
        ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
        ctx.m.op0(spv::OpBranchConditional, {room, yes, merge});
        ctx.m.label(yes);
        const uint32_t base = ctx.bin_op(spv::OpIAdd, ctx.t_u32, ctx.c32(gs_out_base_words(ir)),
                                         ctx.bin_op(spv::OpIMul, ctx.t_u32, k, ctx.c32(R)));
        for (size_t e = 0; e < ir.osg.size(); e++)
            if (outputs[e]) {
                const SigElement& el = ir.osg[e];
                ctx.m.op0(spv::OpStore, {outputs[e], ring_vec4(ctx, base, el.reg,
                                                               el.system_value == 1 ? ctx.t_f32 : elem_type(ctx, el))});
            }
        ctx.m.op0(spv::OpEmitVertex, {});
        ctx.m.op0(spv::OpBranch, {merge});
        ctx.m.label(merge);
        ctx.m.op0(spv::OpStore, {v_count, ctx.bin_op(spv::OpIAdd, ctx.t_u32, k, ctx.c32(1))});
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        (void)id;
        if (ins.op == Op::Return)
            return true;
        if (ins.op != Op::SendMsg)
            return ctx.unimplemented(ins);
        // the geometry program's MSG_GS (2) emit (op 2) and cut (op 1) on stream 0, and MSG_GS_DONE (3)
        const uint32_t msg = ins.imm & 0xf, op = (ins.imm >> 4) & 7, stream = (ins.imm >> 8) & 3;
        if (msg == 3)
            return true;
        if (msg != 2 || (op != 1 && op != 2) || stream != 0)
            return ctx.fail(Reason::unsupported_form, ins,
                            "a geometry program's message other than emit or cut on stream 0");
        const ExecGuard g = ctx.exec_guard_begin(ins.args[1]);
        if (op == 2)
            emit(ctx);
        else
            ctx.m.op0(spv::OpEndPrimitive, {});
        ctx.exec_guard_end(g);
        return true;
    }

    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        if (!independent(ctx, "geometry") || !element_ok(ctx, ir.isg, "ISG1") || !element_ok(ctx, ir.osg, "OSG1"))
            return;
        // The program keeps bits 7:0 of its driver record's high half (s_and_b32 s1, s9, 0xff): the identity under
        // the contract that a table address is below 2^40 (today's AV_TABLEHI), which the origins pass makes; without
        // it the address is cut where the device's lie above 2^40 (RADV, llvmpipe).
        if (!(ir.passes_run & Pass_Origins))
            for (size_t v = 1; v < ir.insts.size(); v++) {
                const IrInst& i = ir.insts[v];
                if (i.op != Op::IAnd || (i.flags & IF_Dead))
                    continue;
                for (int k = 0; k < 2; k++) {
                    const IrInst& a = ir.insts[i.args[k]];
                    if (a.op == Op::Entry && entry_kind(a.imm) == EntryKind::GsDriverRecHi) {
                        ctx.fail(Reason::unsupported_construct, i,
                                 "the driver record's high half cut to its low byte needs the origins pass");
                        return;
                    }
                }
            }
        if (ir.gs_max_vertices == 0) {
            IrInst none;
            ctx.fail(Reason::unsupported_stage, none, "a geometry program without PSV0's output shape");
            return;
        }
        const uint32_t fn = open_main(ctx);
        ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.c32(0)});
        // the three input vertices into the ring at words 0, S and 2S
        const uint32_t s = S(ir), v4 = ctx.m.t_vec(ctx.t_f32, 4);
        for (const SigElement& e : ir.isg) {
            uint32_t src = 0, ty = ctx.t_f32;
            if (e.system_value == 1) { // gl_in[k].gl_Position
                const uint32_t blk = ctx.m.id();
                spv::Module::put(ctx.m.globals, spv::OpTypeStruct, {blk, v4});
                ctx.m.decorate(blk, spv::DecBlock);
                ctx.m.member_decorate(blk, 0, spv::DecBuiltIn, {spv::BuiltInPosition});
                src = ctx.m.variable(ctx.m.t_ptr(spv::Input, ctx.m.t_array(blk, 3)), spv::Input);
            } else if (e.system_value == 0) {
                ty = elem_type(ctx, e);
                src = ctx.m.variable(ctx.m.t_ptr(spv::Input, ctx.m.t_array(ctx.m.t_vec(ty, 4), 3)), spv::Input);
                ctx.m.decorate(src, spv::DecLocation, {uint32_t(location_of(e.semantic, e.index))});
            } else {
                continue;
            }
            ctx.interface.push_back(src);
            const uint32_t vt = ctx.m.t_vec(ty, 4);
            for (uint32_t k = 0; k < 3; k++) {
                const uint32_t p =
                    e.system_value == 1
                        ? ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, v4), {src, ctx.c32(k), ctx.c32(0)})
                        : ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, vt), {src, ctx.c32(k)});
                const uint32_t v = ctx.m.op(spv::OpLoad, vt, {p});
                for (uint32_t ch = 0; ch < 4; ch++) {
                    uint32_t x = ctx.m.op(spv::OpCompositeExtract, ty, {v, ch});
                    if (ty != ctx.t_u32)
                        x = ctx.bitcast(ctx.t_u32, x);
                    ctx.m.op0(spv::OpStore, {ring_ptr(ctx, ctx.c32(k * s + 4 * e.reg + ch)), x});
                }
            }
        }
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        close_main(ctx, fn, spv::ModelGeometry);
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeTriangles});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeInvocations, 1});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeOutputTriangleStrip});
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, {fn, spv::ModeOutputVertices, ir.gs_max_vertices});
        describe_root(ctx, Stage::geometry);
        describe_elements(ir.isg, ctx.desc.inputs);
        describe_elements(ir.osg, ctx.desc.outputs);
    }
};

} // namespace

std::unique_ptr<StageShell> make_export_shell() {
    return std::make_unique<ExportShell>();
}

std::unique_ptr<StageShell> make_geometry_shell() {
    return std::make_unique<GeometryShell>();
}

} // namespace xlat::ir
