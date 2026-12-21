// ---------------------------------------------------------------------------------------------------------------
// The rect-list stage (design 5.8, corrected: the corner is found, not assumed to be vertex 0; README, "Rect lists").
#include "emit.h"
#include "spirv.h"

namespace xlat {

using spv::Module;

bool emit_rect_stage(const std::vector<Element>& outs, Output& out) {
    out = Output{};
    Module m;
    const uint32_t t_void = m.t_void(), t_bool = m.t_bool(), t_f32 = m.t_f32();
    const uint32_t t_v4 = m.t_vec(t_f32, 4), t_v2 = m.t_vec(t_f32, 2);
    (void)t_bool;
    m.capability(spv::CapShader);
    m.capability(spv::CapGeometry);
    m.capability(spv::CapClipDistance);
    Module::put(m.model, spv::OpMemoryModel, {0, spv::MemoryGLSL450});
    std::vector<uint32_t> iface;
    auto var = [&](uint32_t type, uint32_t sc) {
        const uint32_t v = m.variable(m.t_ptr(sc, type), sc);
        iface.push_back(v);
        return v;
    };
    auto c = [&](uint32_t v) { return m.c_u32(v); };
    // inputs: gl_in[3].gl_Position (a block), each location as vec4[3]; outputs: position, two clip distances
    const uint32_t t_in_block = m.id();
    Module::put(m.globals, spv::OpTypeStruct, {t_in_block, t_v4});
    m.decorate(t_in_block, spv::DecBlock);
    m.member_decorate(t_in_block, 0, spv::DecBuiltIn, {spv::BuiltInPosition});
    const uint32_t in_pos = var(m.t_array(t_in_block, 3), spv::Input);
    const uint32_t t_cd = m.t_array(t_f32, 2);
    const uint32_t t_out_block = m.id();
    Module::put(m.globals, spv::OpTypeStruct, {t_out_block, t_v4, t_cd});
    m.decorate(t_out_block, spv::DecBlock);
    m.member_decorate(t_out_block, 0, spv::DecBuiltIn, {spv::BuiltInPosition});
    m.member_decorate(t_out_block, 1, spv::DecBuiltIn, {spv::BuiltInClipDistance});
    const uint32_t out_pv = var(t_out_block, spv::Output);
    struct Io {
        uint32_t in, out;
    };
    std::vector<Io> io;
    for (const Element& e : outs) {
        if (e.location == ~0u)
            continue; // the position
        if (e.component_type != 3) {
            out.refusal = {Reason::unsupported_form, 0, {}, "rect stage: non-float output " + e.semantic};
            return false;
        }
        Io x{var(m.t_array(t_v4, 3), spv::Input), var(t_v4, spv::Output)};
        m.decorate(x.in, spv::DecLocation, {e.location});
        m.decorate(x.out, spv::DecLocation, {e.location});
        io.push_back(x);
    }
    const uint32_t t_fnv = m.t_fn(t_void);
    const uint32_t fn = m.id();
    m.op0(spv::OpFunction, {t_void, fn, 0, t_fnv});
    m.label(m.id());
    auto fop = [&](uint16_t o, uint32_t ty, uint32_t a, uint32_t b) {
        const uint32_t r = m.op(o, ty, {a, b});
        m.decorate(r, spv::DecNoContraction);
        return r;
    };
    uint32_t p[3], s[3];
    for (uint32_t k = 0; k < 3; k++) {
        p[k] = m.op(spv::OpLoad, t_v4, {m.op(spv::OpAccessChain, m.t_ptr(spv::Input, t_v4), {in_pos, c(k), c(0)})});
        const uint32_t xy = m.op(spv::OpVectorShuffle, t_v2, {p[k], p[k], 0, 1});
        const uint32_t w = m.op(spv::OpCompositeExtract, t_f32, {p[k], 3});
        s[k] = m.op(136 /* OpFDiv */, t_v2, {xy, m.op(spv::OpCompositeConstruct, t_v2, {w, w})});
    }
    // squared screen-space edge lengths; the corner is the vertex opposite the longest edge
    auto len2 = [&](uint32_t a, uint32_t b) {
        const uint32_t dlt = fop(spv::OpFSub, t_v2, s[a], s[b]);
        return m.op(148 /* OpDot */, t_f32, {dlt, dlt});
    };
    const uint32_t l01 = len2(0, 1), l12 = len2(1, 2), l02 = len2(0, 2);
    const uint32_t k1 = m.op(spv::OpLogicalAnd, t_bool,
                             {m.op(186 /* OpFOrdGreaterThan */, t_bool, {l02, l01}), m.op(186, t_bool, {l02, l12})});
    const uint32_t k2 = m.op(spv::OpLogicalAnd, t_bool, {m.op(186, t_bool, {l01, l02}), m.op(186, t_bool, {l01, l12})});
    // E1 = v0 + 2 d1, E2 = v0 + 2 d2 with (d1, d2) = (v1 - v0, v2 - v0) for corner 0, (v1 - v0, v2 - v1) for
    // corner 1 (the longest edge is 0-2), (v1 - v2, v2 - v0) for corner 2 (the longest edge is 0-1): in each,
    // d1 x d2 = (v1 - v0) x (v2 - v0), so (v0, E1, E2) keeps the triangle's winding
    auto extrap = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t* e1, uint32_t* e2) {
        const uint32_t two = m.op(spv::OpCompositeConstruct, t_v4, {m.c_f32(2), m.c_f32(2), m.c_f32(2), m.c_f32(2)});
        auto ext = [&](uint32_t base, uint32_t a, uint32_t b) { // base + 2 (a - b)
            return fop(spv::OpFAdd, t_v4, base, fop(spv::OpFMul, t_v4, two, fop(spv::OpFSub, t_v4, a, b)));
        };
        const uint32_t c0e1 = ext(v0, v1, v0), c0e2 = ext(v0, v2, v0);
        const uint32_t c1e2 = ext(v0, v2, v1);
        const uint32_t c2e1 = ext(v0, v1, v2), c2e2 = ext(v0, v2, v0);
        auto selv = [&](uint32_t cond, uint32_t a, uint32_t b) {
            const uint32_t cv = m.op(spv::OpCompositeConstruct, m.t_vec(t_bool, 4), {cond, cond, cond, cond});
            return m.op(spv::OpSelect, t_v4, {cv, a, b});
        };
        *e1 = selv(k2, c2e1, c0e1); // corner 1 shares E1 with corner 0
        *e2 = selv(k1, c1e2, selv(k2, c2e2, c0e2));
    };
    uint32_t pe1, pe2;
    extrap(p[0], p[1], p[2], &pe1, &pe2);
    std::vector<uint32_t> a0, a1, a2;
    for (const Io& x : io) {
        uint32_t a[3];
        for (uint32_t k = 0; k < 3; k++)
            a[k] = m.op(spv::OpLoad, t_v4, {m.op(spv::OpAccessChain, m.t_ptr(spv::Input, t_v4), {x.in, c(k)})});
        uint32_t e1, e2;
        extrap(a[0], a[1], a[2], &e1, &e2);
        a0.push_back(a[0]);
        a1.push_back(e1);
        a2.push_back(e2);
    }
    const float cd0[3] = {1, -1, 1}, cd1[3] = {1, 1, -1};
    const uint32_t pos[3] = {p[0], pe1, pe2};
    for (uint32_t k = 0; k < 3; k++) {
        m.op0(spv::OpStore, {m.op(spv::OpAccessChain, m.t_ptr(spv::Output, t_v4), {out_pv, c(0)}), pos[k]});
        m.op0(spv::OpStore,
              {m.op(spv::OpAccessChain, m.t_ptr(spv::Output, t_f32), {out_pv, c(1), c(0)}), m.c_f32(cd0[k])});
        m.op0(spv::OpStore,
              {m.op(spv::OpAccessChain, m.t_ptr(spv::Output, t_f32), {out_pv, c(1), c(1)}), m.c_f32(cd1[k])});
        for (size_t j = 0; j < io.size(); j++)
            m.op0(spv::OpStore, {io[j].out, k == 0 ? a0[j] : k == 1 ? a1[j] : a2[j]});
        m.op0(spv::OpEmitVertex, {});
    }
    m.op0(spv::OpEndPrimitive, {});
    m.op0(spv::OpReturn, {});
    m.op0(spv::OpFunctionEnd, {});
    std::vector<uint32_t> ep = {spv::ModelGeometry, fn};
    Module::put_string(ep, "main");
    ep.insert(ep.end(), iface.begin(), iface.end());
    Module::put(m.entries, spv::OpEntryPoint, ep.data(), ep.size());
    Module::put(m.modes, spv::OpExecutionMode, {fn, spv::ModeTriangles});
    Module::put(m.modes, spv::OpExecutionMode, {fn, spv::ModeInvocations, 1});
    Module::put(m.modes, spv::OpExecutionMode, {fn, spv::ModeOutputTriangleStrip});
    Module::put(m.modes, spv::OpExecutionMode, {fn, spv::ModeOutputVertices, 3});
    out.spirv = m.finish();
    out.desc.stage = Stage::geometry;
    out.desc.clip_distances = 2;
    out.desc.outputs = outs;
    out.desc.features = feat_clip_distance;
    return true;
}

} // namespace xlat
