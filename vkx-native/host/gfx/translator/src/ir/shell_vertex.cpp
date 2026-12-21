// The vertex stage (design section 5), carried over from src/emit/stage_vertex.cpp, launch.cpp, locations.cpp,
// lower/control.cpp (the fetch) and lower/exports.cpp (the vertex exports). One invocation a vertex, independent:
// exec starts true (exec_at_entry_graphics). The parameter block of 5.1: res_base, smp_base, the root arguments, and
// at bytes 120-127 the always-readable word of 5.2 when a load may be guarded. v0 is the vertex index less the base
// vertex, v3 the instance index less the base instance. The rect-list stage is made from this description's outputs
// (Translator::rect_list_stage), so it comes with them unchanged.
#include "shell_vertex.h"

#include "../emit.h" // location_of: the fixed location table both stages derive from

#include <algorithm>
#include <array>
#include <string>

namespace xlat {
Element sig_element(const SigElement& e, uint32_t loc); // emit/locations.cpp
} // namespace xlat

namespace xlat::ir {

namespace {

constexpr uint32_t kPushResBase = 0, kPushSmpBase = 1, kPushArgs = 2;
constexpr uint32_t kArgDwords = 12; // as launch.cpp declares them
constexpr uint32_t kDecInvariant =
    18; // SPIR-V Decoration::Invariant (bit-identical Position across pruned/generic libs)

uint32_t as_type(SpvEmitCtx& ctx, uint32_t ty, uint32_t u32) {
    return ty == ctx.t_u32 ? u32 : ctx.bitcast(ty, u32);
}

// The interface variables the exports make, by key in ctx.writer_cache (the description reads them back).
const std::string kPos = "vs.pos", kClip = "vs.clip", kCull = "vs.cull", kElem = "vs.elem.";

uint32_t output_var(SpvEmitCtx& ctx, const std::string& key, uint32_t type, const std::function<void(uint32_t)>& deco) {
    if (const auto it = ctx.writer_cache.find(key); it != ctx.writer_cache.end())
        return it->second;
    const uint32_t v = ctx.m.variable(ctx.m.t_ptr(spv::Output, type), spv::Output);
    deco(v);
    ctx.interface.push_back(v);
    ctx.writer_cache[key] = v;
    return v;
}

void store_channel(SpvEmitCtx& ctx, uint32_t var, uint32_t ty, uint32_t k, uint32_t value) {
    ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ty), {var, ctx.c32(k)}), value});
}

struct VertexShell final : RootShell {
    void declare_vars(SpvEmitCtx& ctx) override { declare_params(ctx, needs_safe_address(*ctx.program)); }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        bool handled = false;
        if (!root_entry(ctx, id, ins, handled) || handled)
            return !ctx.failed;
        switch (entry_kind(ins.imm)) {
        case EntryKind::VertexId:
            ctx.block_val[id] = vertex_index(ctx);
            return true;
        case EntryKind::InstanceId:
            ctx.block_val[id] = ctx.bin_op(spv::OpISub, ctx.t_u32, builtin(ctx, spv::BuiltInInstanceIndex),
                                           builtin(ctx, spv::BuiltInBaseInstance));
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the vertex stage has not");
        }
    }

    bool emit_export(SpvEmitCtx& ctx, const IrInst& ins) override {
        return export_with(ctx, ins, [&](const uint32_t* vals) { return vertex_export(ctx, ins, vals); });
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::Return)
            return true; // the exports were made where they stand
        if (ins.op == Op::VertexFetch)
            return fetch(ctx, id, ins);
        return ctx.unimplemented(ins);
    }

    // The description (stage_vertex.cpp's describe_vertex): the fetched inputs by register, the parameter outputs
    // by location, the position, the distances.
    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        if (!independent(ctx, "vertex"))
            return;
        const IrModule& ir = ctx.ir;
        const uint32_t fn = open_main(ctx);
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        close_main(ctx, fn, spv::ModelVertex);
        describe_root(ctx, Stage::vertex);
        Description& D = ctx.desc;
        if (ir.uses_fetch)
            for (const SigElement& e : ir.isg)
                if (e.system_value == 0)
                    D.inputs.push_back(sig_element(e, e.reg));
        SlotMap pm;
        std::string why;
        if (slot_map(ir, SlotSide::vertex_outputs, pm, why))
            for (uint32_t p = 0; p < 32; p++)
                for (const auto* c4 : {&pm.comp[p], &pm.hi_comp[p]})
                    for (uint32_t k = 0; k < 4; k++) {
                        const int16_t e = (*c4)[k];
                        bool first = e >= 0 && ctx.writer_cache.count(kElem + std::to_string(e));
                        for (uint32_t j = 0; j < k; j++)
                            first &= (*c4)[j] != e;
                        if (first)
                            D.outputs.push_back(
                                sig_element(ir.osg[e], uint32_t(location_of(ir.osg[e].semantic, ir.osg[e].index))));
                    }
        if (ctx.writer_cache.count(kPos))
            for (const SigElement& e : ir.osg)
                if (e.system_value == 1)
                    D.outputs.push_back(sig_element(e, ~0u));
        const bool clip = ctx.writer_cache.count(kClip), cull = ctx.writer_cache.count(kCull);
        if (clip || cull) {
            for (const SigElement& e : ir.osg)
                if ((e.system_value == 2 && clip) || (e.system_value == 3 && cull))
                    D.outputs.push_back(sig_element(e, ~0u));
            D.clip_distances = clip ? uint8_t(distances(ir, 2)) : 0;
            D.cull_distances = cull ? uint8_t(distances(ir, 3)) : 0;
            D.features |= feat_clip_distance;
        }
    }
};

} // namespace

void widen_packed(SpvEmitCtx& ctx, const uint32_t vals[4], uint32_t en, uint32_t lo[4], uint32_t hi[4]) {
    for (uint32_t ch = 0; ch < 4; ch++) {
        uint32_t* out = ch < 2 ? lo : hi;
        const uint32_t c = 2 * (ch & 1);
        if (!(en >> ch & 1)) {
            out[c] = out[c + 1] = ctx.c32(0);
            continue;
        }
        const uint32_t w = vals[ch];
        // Single UnpackHalf2x16 unpacks both lo and hi halves in one instruction (exact for all finite/subnormal/
        // zero/Inf f16s, maps NaN -> NaN; avoids 28-insn NaN-payload reconstruction per packed output word).
        const uint32_t v2 = ctx.glsl(62 /* UnpackHalf2x16 */, ctx.m.t_vec(ctx.t_f32, 2), {w});
        out[c] = ctx.bitcast(ctx.t_u32, ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {v2, 0}));
        out[c + 1] = ctx.bitcast(ctx.t_u32, ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {v2, 1}));
    }
}

bool clip_cull_slot(const IrModule& ir, uint32_t pos, uint32_t c, bool& cull, uint32_t& index) {
    std::vector<uint32_t> regs;
    for (const SigElement& e : ir.osg)
        if ((e.system_value == 2 || e.system_value == 3) && std::find(regs.begin(), regs.end(), e.reg) == regs.end())
            regs.push_back(e.reg);
    std::sort(regs.begin(), regs.end());
    if (pos < 1 || pos > regs.size())
        return false;
    const uint32_t reg = regs[pos - 1];
    for (const SigElement& e : ir.osg)
        if ((e.system_value == 2 || e.system_value == 3) && e.reg == reg && (e.mask >> c & 1)) {
            cull = e.system_value == 3;
            index = 0;
            for (const SigElement& o : ir.osg)
                if (o.system_value == e.system_value)
                    for (uint32_t k = 0; k < 4; k++)
                        if ((o.mask >> k & 1) && (o.reg < reg || (o.reg == reg && k < c)))
                            index++;
            return true;
        }
    return false;
}

uint32_t distances(const IrModule& ir, uint32_t system_value) {
    return distances(ir.osg, system_value);
}

uint32_t distances(const std::vector<SigElement>& osg, uint32_t system_value) {
    uint32_t n = 0;
    for (const SigElement& e : osg)
        if (e.system_value == system_value)
            n += uint32_t(__builtin_popcount(e.mask));
    return n;
}

std::unique_ptr<StageShell> make_vertex_shell() {
    return std::make_unique<VertexShell>();
}

uint32_t elem_type(SpvEmitCtx& ctx, const SigElement& e) {
    return e.component_type == 1 ? ctx.t_u32 : e.component_type == 2 ? ctx.t_i32 : ctx.t_f32;
}

bool needs_safe_address(const IrModule& ir) {
    if (ir.stage == Stage::geometry) // the driver record's word
        return true;
    for (size_t v = 1; v < ir.insts.size(); v++)
        switch (ir.insts[v].op) {
        case Op::SLoad:
            if (!(ir.insts[v].flags & IF_Dead) && ir.insts[v].args[3])
                return true;
            break;
        case Op::SBufferLoad:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
            return true;
        default:
            break;
        }
    return false;
}

void RootShell::declare_params(SpvEmitCtx& ctx, bool safe) {
    const uint32_t arr = ctx.m.t_array(ctx.t_u32, kArgDwords);
    ctx.m.decorate(arr, spv::DecArrayStride, {4});
    const uint32_t st = ctx.m.id();
    const bool nb_push = ctx.opts.native_buffer_caps.supports_zero_span();
    std::vector<uint32_t> fields = {st, ctx.t_u64, ctx.t_u64, arr};
    const bool split_copy = ctx.opts.mesh_split >= 2 && ctx.ir.stage == Stage::mesh;
    // Members in ascending Offset order (a block's members must not go backwards: gate 69, the native pairing's
    // copy-mesh declared 152/160 before 120/128/136 and read a wrong record address). The copy-mesh's own words:
    // this draw's InstanceRecord address and the records' base, at 64/72, or at 152/160 (mesh_split 4, the native-v1
    // pairing's copy-mesh: the direct bases) after every other member.
    const bool split_late = split_copy && ctx.opts.mesh_split == 4;
    const uint32_t split_at = split_late ? 152u : 64u;
    struct Member {
        uint32_t offset;
        int role; // 0 split word 0, 1 split word 1, 2 safe, 3 zero span, 4 witness
    };
    std::vector<Member> members;
    if (split_copy && !split_late)
        members.push_back({split_at, 0}), members.push_back({split_at + 8u, 1});
    if (safe)
        members.push_back({120u, 2});
    if (nb_push) {
        members.push_back({native_buf::kZeroSpanPushOffset, 3});
        members.push_back({native_buf::kNativeBufferWitnessPushOffset, 4});
    }
    if (split_late)
        members.push_back({split_at, 0}), members.push_back({split_at + 8u, 1});
    for (size_t i = 0; i < members.size(); ++i)
        fields.push_back(ctx.t_u64);
    spv::Module::put(ctx.m.globals, spv::OpTypeStruct, fields.data(), fields.size());
    ctx.m.decorate(st, spv::DecBlock);
    ctx.m.member_decorate(st, 0, spv::DecOffset, {0});
    ctx.m.member_decorate(st, 1, spv::DecOffset, {8});
    ctx.m.member_decorate(st, 2, spv::DecOffset, {16});
    uint32_t next_member = 3;
    for (const Member& m : members) {
        ctx.m.member_decorate(st, next_member, spv::DecOffset, {m.offset});
        if (m.role == 0)
            split_push_member = next_member; // the next member is word 1
        else if (m.role == 2)
            ctx.writer_cache[kShellPushSafeKey] = next_member;
        else if (m.role == 3)
            ctx.writer_cache[kShellPushZeroSpanKey] = next_member;
        else if (m.role == 4)
            ctx.writer_cache[kShellPushWitnessKey] = next_member;
        ++next_member;
    }
    ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
    ctx.interface.push_back(ctx.v_push);
    if (ctx.ir.uses_psb) // the program's loads are through 64-bit addresses: the capability and the model
        ctx.t_pu32_psb();
}

bool RootShell::root_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, bool& handled) {
    handled = true;
    if (ins.op == Op::MaskEntry) { // one invocation a launched lane: its own exec bit set
        ctx.block_val[id] = ctx.cbool(true);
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
    case EntryKind::DriverZero:
        ctx.block_val[id] = ctx.c32(0);
        return true;
    case EntryKind::RootArg: {
        if (idx >= kArgDwords)
            return ctx.fail(Reason::unsupported_form, ins, "a root argument past the parameter block's dwords");
        const uint32_t p = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::PushConstant, ctx.t_u32),
                                    {ctx.v_push, ctx.c32(kPushArgs), ctx.c32(idx)});
        ctx.block_val[id] = ctx.m.op(spv::OpLoad, ctx.t_u32, {p});
        return true;
    }
    default:
        handled = false;
        return true;
    }
}

uint32_t RootShell::builtin(SpvEmitCtx& ctx, uint32_t id) {
    uint32_t& var = builtins[id];
    if (!var) {
        var = ctx.m.variable(ctx.m.t_ptr(spv::Input, ctx.t_u32), spv::Input);
        ctx.m.decorate(var, spv::DecBuiltIn, {id});
        ctx.interface.push_back(var);
        if (id == spv::BuiltInBaseVertex || id == spv::BuiltInBaseInstance)
            ctx.m.capability(spv::CapDrawParameters);
    }
    return ctx.m.op(spv::OpLoad, ctx.t_u32, {var});
}

uint32_t RootShell::vertex_index(SpvEmitCtx& ctx) {
    return ctx.bin_op(spv::OpISub, ctx.t_u32, builtin(ctx, spv::BuiltInVertexIndex),
                      builtin(ctx, spv::BuiltInBaseVertex));
}

// The vertex fetch (design 5.4): each ISG1 input register's four words from its location's vec4, as its class.
bool RootShell::fetch(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    const uint32_t nf = uint32_t(ins.imm);
    std::vector<uint32_t> out(nf, ctx.c32(0));
    for (const SigElement& e : ctx.ir.isg) {
        if (e.system_value != 0)
            continue;
        if (e.reg >= 32 || e.component_type < 1 || e.component_type > 3)
            return ctx.fail(Reason::unsupported_form, ins, "vertex input " + e.semantic + " register");
        const uint32_t ct = e.component_type == 3 ? ctx.t_f32 : ctx.t_u32, vt = ctx.m.t_vec(ct, 4);
        uint32_t& var = v_in[e.reg];
        if (!var) {
            var = ctx.m.variable(ctx.m.t_ptr(spv::Input, vt), spv::Input);
            ctx.m.decorate(var, spv::DecLocation, {e.reg});
            ctx.interface.push_back(var);
        }
        const uint32_t val = ctx.m.op(spv::OpLoad, vt, {var});
        for (uint32_t k = 0; k < 4 && 4 * e.reg + k < nf; k++) {
            const uint32_t x = ctx.m.op(spv::OpCompositeExtract, ct, {val, k});
            out[4 * e.reg + k] = ct == ctx.t_f32 ? ctx.bitcast(ctx.t_u32, x) : x;
        }
    }
    if (nf)
        ctx.set_tuple(id, out);
    return true;
}

bool RootShell::independent(SpvEmitCtx& ctx, const char* stage) {
    // the core refuses by the stage's rule (wave_mode_vertex.cpp); a vertex-launched stage runs independent only
    if (ctx.wave_mode == WaveMode::Independent)
        return true;
    IrInst none;
    return ctx.fail(Reason::unsupported_construct, none,
                    std::string("a ") + stage + " program in a wave-wide form (one invocation a lane only)");
}

uint32_t RootShell::open_main(SpvEmitCtx& ctx) {
    const uint32_t fn = ctx.m.id();
    ctx.m.op0(spv::OpFunction, {ctx.t_void, fn, 0, ctx.t_fn_void});
    ctx.m.label(ctx.m.id());
    return fn;
}

void RootShell::close_main(SpvEmitCtx& ctx, uint32_t fn, uint32_t model) {
    ctx.m.op0(spv::OpReturn, {});
    ctx.m.op0(spv::OpFunctionEnd, {});
    ctx.float_rules(fn);
    for (const std::vector<uint32_t>& mode : ctx.extra_exec_modes) {
        std::vector<uint32_t> ops = {fn};
        ops.insert(ops.end(), mode.begin(), mode.end());
        spv::Module::put(ctx.m.modes, spv::OpExecutionMode, ops.data(), ops.size());
    }
    std::sort(ctx.interface.begin(), ctx.interface.end());
    ctx.interface.erase(std::unique(ctx.interface.begin(), ctx.interface.end()), ctx.interface.end());
    std::vector<uint32_t> ep = {model, fn};
    spv::Module::put_string(ep, "main");
    ep.insert(ep.end(), ctx.interface.begin(), ctx.interface.end());
    spv::Module::put(ctx.m.entries, spv::OpEntryPoint, ep.data(), ep.size());
}

// launch.cpp's describe_root and module.cpp's common lines.
void RootShell::describe_root(SpvEmitCtx& ctx, Stage stage) {
    Description& D = ctx.desc;
    D.stage = stage;
    D.root_signature_key = ctx.ir.rs.key;
    D.param_dwords = uint32_t(ctx.ir.rs.dwords.size());
    D.push_constant_bytes = 16 + 4 * D.param_dwords;
    D.launch = Launch::registers;
    D.vgprs = ctx.ir.vgprs; // an upper bound: the program's allocation
}

bool vertex_export(SpvEmitCtx& ctx, const IrInst& ins, const uint32_t vals[4]) {
    const IrModule& ir = ctx.ir;
    const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
    if (tgt == 9)
        return true; // null: the last export of a program that writes no colour after it; it carries no data
    if (tgt < 12 || (tgt >= 16 && tgt < 32) || tgt >= 64)
        return ctx.fail(Reason::unsupported_form, ins, "vertex export to target " + std::to_string(tgt));
    if (tgt == 12) { // pos0
        const uint32_t v4 = ctx.m.t_vec(ctx.t_f32, 4);
        const uint32_t var = output_var(ctx, kPos, v4, [&](uint32_t v) {
            ctx.m.decorate(v, spv::DecBuiltIn, {spv::BuiltInPosition});
            ctx.m.decorate(v, kDecInvariant);
        });
        for (uint32_t k = 0; k < 4; k++)
            if (en >> k & 1)
                store_channel(ctx, var, ctx.t_f32, k, ctx.bitcast(ctx.t_f32, vals[k]));
        return true;
    }
    if (tgt < 16) { // pos1-3: clip and cull distances
        bool any = false;
        for (uint32_t k = 0; k < 4; k++) {
            bool cull = false;
            uint32_t index = 0;
            if (!clip_cull_slot(ir, tgt - 12, k, cull, index))
                continue;
            any = true;
            if (!(en >> k & 1))
                continue;
            const uint32_t n = distances(ir, cull ? 3 : 2);
            const uint32_t var = output_var(ctx, cull ? kCull : kClip, ctx.m.t_array(ctx.t_f32, n), [&](uint32_t v) {
                ctx.m.decorate(v, spv::DecBuiltIn, {cull ? spv::BuiltInCullDistance : spv::BuiltInClipDistance});
                ctx.m.capability(cull ? spv::CapCullDistance : spv::CapClipDistance);
            });
            store_channel(ctx, var, ctx.t_f32, index, ctx.bitcast(ctx.t_f32, vals[k]));
        }
        if (!any)
            return ctx.fail(Reason::unsupported_form, ins,
                            "pos" + std::to_string(tgt - 12) + " without a clip or cull distance register in OSG1");
        return true;
    }
    // A parameter: every channel the export writes goes to the location of each element of the register. The pixel
    // programs read channels outside an element's mask, so the words travel as they are, typed by the element. A
    // param no OSG1 element names (the compiler's dummy, or a distance register) is read by no pixel program.
    SlotMap pm;
    std::string why;
    if (!slot_map(ir, SlotSide::vertex_outputs, pm, why))
        return ctx.fail(Reason::unsupported_form, ins, why);
    const uint32_t p = tgt - 32;
    // the words for each element: the export's own, or a packed slot's widened to each register's four components
    uint32_t lo[4], hi[4];
    if (pm.packed[p])
        widen_packed(ctx, vals, en, lo, hi);
    auto put = [&](const std::array<int16_t, 4>& comp, const uint32_t* words, uint32_t written) {
        std::array<int16_t, 4> done{-1, -1, -1, -1};
        for (uint32_t k = 0; k < 4; k++) {
            const int16_t e = comp[k];
            if (e < 0 || ir.osg[e].system_value != 0 || std::find(done.begin(), done.end(), e) != done.end())
                continue;
            done[k] = e;
            const SigElement& el = ir.osg[e];
            const uint32_t loc = uint32_t(location_of(el.semantic, el.index));
            // Input::prune_outputs: narrow declared Output variables to the exact contiguous component runs the linked
            // pixel program loads (and write no other word); an element left with none is not declared at all.
            const uint32_t decl_mask = ctx.opts.prune_outputs ? ctx.opts.live_outputs.location_mask(loc) : 0xfu;
            const uint32_t live = written & decl_mask;
            if (!live)
                continue;
            const uint32_t ty = pm.packed[p] ? ctx.t_f32 : elem_type(ctx, el);
            const InterfaceRuns runs = interface_runs(decl_mask);
            for (uint8_t r = 0; r < runs.n; r++) {
                const InterfaceRun& run = runs.runs[r];
                const uint32_t run_mask = ((1u << run.count) - 1u) << run.comp;
                const uint32_t rw = live & run_mask;
                const uint32_t run_ty = run.count == 1 ? ty : ctx.m.t_vec(ty, run.count);
                const uint32_t var = output_var(ctx, kElem + std::to_string(e) + "." + std::to_string(run.comp), run_ty,
                                                [&](uint32_t v) {
                                                    ctx.m.decorate(v, spv::DecLocation, {loc});
                                                    if (run.comp > 0)
                                                        ctx.m.decorate(v, spv::DecComponent, {run.comp});
                                                });
                ctx.writer_cache.emplace(kElem + std::to_string(e), var);
                if (!rw)
                    continue;
                if (run.count == 1) {
                    ctx.m.op0(spv::OpStore, {var, as_type(ctx, ty, words[run.comp])});
                } else {
                    for (uint32_t j = 0; j < run.count; j++)
                        if ((rw >> (run.comp + j)) & 1u)
                            store_channel(ctx, var, ty, j, as_type(ctx, ty, words[run.comp + j]));
                }
            }
        }
    };
    if (!pm.packed[p]) {
        put(pm.comp[p], vals, en);
    } else { // x, y: the first register's components 0-1, 2-3; z, w: the second's
        put(pm.comp[p], lo, (en & 1 ? 3u : 0u) | (en & 2 ? 12u : 0u));
        put(pm.hi_comp[p], hi, (en & 4 ? 3u : 0u) | (en & 8 ? 12u : 0u));
    }
    return true;
}

} // namespace xlat::ir
