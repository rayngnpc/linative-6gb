// Native SPV_KHR_ray_query SPIR-V emitter for Op::RayQuery.
// Reads the native VkAccelerationStructureKHR device address in O(1) from the 8-byte GPU-ordered slot whose
// canonical 48-bit Vulkan device address is carried by the SRV (words 0..1), converts it with
// OpConvertUToAccelerationStructureKHR, and runs a structured OpRayQueryInitializeKHR / OpRayQueryProceedKHR loop
// returning (hit_flag: u32, hit_t_bits: u32).
#include "spv_rayquery.h"
#include "spv_emit_internal.h"
#include "spv_range.h"

#include <bit>
#include <vector>

namespace xlat::ir {

namespace {

// Verified against glslangValidator --target-env vulkan1.2 / SPV_KHR_ray_query specification.
enum : uint16_t {
    OpConvertUToAccelerationStructureKHR = 4447,
    OpTypeRayQueryKHR = 4472,
    OpRayQueryInitializeKHR = 4473,
    OpRayQueryTerminateKHR = 4474,
    OpRayQueryConfirmIntersectionKHR = 4476,
    OpRayQueryProceedKHR = 4477,
    OpRayQueryGetIntersectionTypeKHR = 4479,
    OpRayQueryGetIntersectionTriangleVertexPositionsKHR = 5340,
    OpTypeAccelerationStructureKHR = 5341,
    OpRayQueryGetIntersectionTKHR = 6018,
    OpRayQueryGetIntersectionInstanceCustomIndexKHR = 6019,
    OpRayQueryGetIntersectionInstanceIdKHR = 6020,
    OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR = 6021,
    OpRayQueryGetIntersectionGeometryIndexKHR = 6022,
    OpRayQueryGetIntersectionPrimitiveIndexKHR = 6023,
    OpRayQueryGetIntersectionBarycentricsKHR = 6024,
    OpRayQueryGetIntersectionFrontFaceKHR = 6025,
    OpRayQueryGetIntersectionObjectToWorldKHR = 6031,
    OpTypeMatrix = 24,
    OpIsNan = 156,
    OpIsInf = 157,
    OpFOrdGreaterThan = 186,
    OpFOrdGreaterThanEqual = 190,
};

enum : uint32_t {
    CapRayQueryKHR = 4472,
    CapRayTraversalPrimitiveCullingKHR = 4478,
    CapRayQueryPositionFetchKHR = 5391,
};

struct TriangleRayFlags {
    uint32_t flags;
    uint32_t mask;
};

// The matched BVH loops intersect triangles. A procedural AABB is never confirmed and has no
// barycentrics or front face for the candidate shader to read. Cull it during traversal. A ray
// that also skips triangles sees no instances (Vulkan forbids combining both skip flags).
TriangleRayFlags triangle_ray_flags(SpvEmitCtx& ctx, const IrInst& ins) {
    constexpr uint32_t skip_triangles = 0x100u, skip_aabbs = 0x200u;
    constexpr uint32_t dynamic_flags = 0x80000000u;
    ctx.m.capability(CapRayTraversalPrimitiveCullingKHR);
    const uint32_t packed = ctx.val(ins.args[3]);
    const uint32_t fixed = uint32_t(ins.imm) & ~dynamic_flags;
    uint32_t flags = ctx.c32((fixed & ~skip_triangles) | skip_aabbs);
    uint32_t mask = packed; // OpRayQueryInitializeKHR uses only the low eight bits.
    if (ins.imm & dynamic_flags) {
        const uint32_t dynamic = ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, packed, ctx.c32(8));
        const uint32_t skip = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, dynamic, ctx.c32(skip_triangles));
        mask = ctx.m.op(spv::OpSelect, ctx.t_u32,
                        {ctx.m.op(spv::OpIEqual, ctx.t_bool, {skip, ctx.c32(0)}), mask, ctx.c32(0)});
        flags = ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, flags,
                           ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, dynamic, ctx.c32(~skip_triangles)));
    }
    return {flags, (fixed & skip_triangles) ? ctx.c32(0) : mask};
}

// Validate ray inputs against Vulkan OpRayQueryInitializeKHR VUIDs 06348 (finite RayOrigin and RayDirection),
// 06349 (non-negative RayTmin and RayTmax), 06350 (RayTmin <= RayTmax; strictly tmax > tmin for RDNA2 BVH),
// and 06351 (no NaNs in origin, direction, tmin, or tmax).
uint32_t emit_helper_ray_valid(SpvEmitCtx& ctx, const std::vector<uint32_t>& p, bool pre_resolved_as) {
    auto& m = ctx.m;
    uint32_t bad = 0;
    if (pre_resolved_as) {
        // OpFOrdGreaterThan(tmax, tmin) and OpFOrdGreaterThanEqual(tmin, 0) already reject NaN tmax or tmin.
        bad = m.op(OpIsNan, ctx.t_bool, {p[1]});
        for (int k = 2; k <= 6; ++k)
            bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, m.op(OpIsNan, ctx.t_bool, {p[k]})});
    } else {
        bad = m.op(OpIsNan, ctx.t_bool, {p[8]});
        for (int k = 1; k <= 7; ++k)
            bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, m.op(OpIsNan, ctx.t_bool, {p[k]})});
    }
    for (int k = 1; k <= 6; ++k)
        bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, m.op(OpIsInf, ctx.t_bool, {p[k]})});
    const uint32_t tmin_ok = m.op(OpFOrdGreaterThanEqual, ctx.t_bool, {p[7], m.c_f32(0.0f)});
    const uint32_t tmax_ok = m.op(OpFOrdGreaterThan, ctx.t_bool, {p[8], p[7]});
    const uint32_t range_ok = m.op(spv::OpLogicalAnd, ctx.t_bool, {tmin_ok, tmax_ok});
    return m.op(spv::OpLogicalAnd, ctx.t_bool, {m.op(spv::OpLogicalNot, ctx.t_bool, {bad}), range_ok});
}

uint32_t emit_intersection_prim_index(SpvEmitCtx& ctx, uint32_t v_rq, uint32_t c_int) {
    return ctx.m.op(OpRayQueryGetIntersectionPrimitiveIndexKHR, ctx.t_u32, {v_rq, c_int});
}

// Single shared O(1) emitter reading the native VkAccelerationStructureKHR device address from the 8-byte
// GPU-ordered native TLAS slot (PhysicalStorageBuffer64, NonWritable, Aligned 8). A null slot address (0)
// short-circuits to 0 without dereferencing memory. Used by all ray-query modes (2-result, 10-result, candidate-test,
// and TLAS presence check). Named "xlat.rt.tlas_lookup" so spv_gvn treats it as a pure read-only CSE-able lookup.
uint32_t build_tlas_lookup_helper(SpvEmitCtx& ctx) {
    uint32_t& fn_id = ctx.writer_cache["xlat.rt.tlas_lookup"];
    if (fn_id)
        return fn_id;

    auto& m = ctx.m;
    m.capability(CapRayQueryKHR);
    m.capability(spv::CapInt64);
    m.extension("SPV_KHR_ray_query");
    ctx.require_extension(ext_ray_query);
    ctx.require_feature(feat_int64);
    (void)ctx.t_pu32_psb(); // enables PhysicalStorageBuffer64 addressing + feat_buffer_device_address
    ctx.desc.uses_ray_query = true;

    uint32_t& t_slot_blk = ctx.writer_cache["xlat.rt.tlas_slot_blk"];
    if (!t_slot_blk) {
        t_slot_blk = m.id();
        spv::Module::put(m.globals, spv::OpTypeStruct, {t_slot_blk, ctx.t_u64});
        m.decorate(t_slot_blk, spv::DecBlock);
        m.member_decorate(t_slot_blk, 0, spv::DecOffset, {0});
        m.member_decorate(t_slot_blk, 0, spv::DecNonWritable);
    }
    const uint32_t t_ptr_blk = m.t_ptr(spv::PhysicalStorageBuffer, t_slot_blk);
    const uint32_t t_ptr_u64 = m.t_ptr(spv::PhysicalStorageBuffer, ctx.t_u64);

    const uint32_t pt[1] = {ctx.t_u64};
    const uint32_t fn_ty = m.t_fn(ctx.t_u64, pt, 1);
    const uint32_t fn = m.id();
    {
        std::vector<uint32_t> nm = {fn};
        spv::Module::put_string(nm, "xlat.rt.tlas_lookup");
        spv::Module::put(m.debug, spv::OpName, nm.data(), nm.size());
    }

    std::vector<uint32_t> saved;
    saved.swap(m.code);

    m.op0(spv::OpFunction, {ctx.t_u64, fn, 0, fn_ty});
    const uint32_t p_slot = m.id();
    m.op0(spv::OpFunctionParameter, {ctx.t_u64, p_slot});

    const uint32_t entry_lbl = m.id();
    m.label(entry_lbl);

    const uint32_t c0 = ctx.c32(0);
    const uint32_t c0_64 = ctx.c64(0);
    const uint32_t is_nz = m.op(spv::OpINotEqual, ctx.t_bool, {p_slot, c0_64});

    const uint32_t l_then = m.id(), l_merge = m.id();
    m.op0(spv::OpSelectionMerge, {l_merge, 0});
    m.op0(spv::OpBranchConditional, {is_nz, l_then, l_merge});

    m.label(l_then);
    const uint32_t blk_ptr = m.op(spv::OpConvertUToPtr, t_ptr_blk, {p_slot});
    const uint32_t field_ptr = m.op(spv::OpAccessChain, t_ptr_u64, {blk_ptr, c0});
    const uint32_t mem_mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    const uint32_t na = m.op(spv::OpLoad, ctx.t_u64, {field_ptr, mem_mask, 8u});
    m.op0(spv::OpBranch, {l_merge});

    m.label(l_merge);
    const uint32_t out_addr = m.op(spv::OpPhi, ctx.t_u64, {c0_64, entry_lbl, na, l_then});
    m.op0(spv::OpReturnValue, {out_addr});
    m.op0(spv::OpFunctionEnd, {});

    ctx.helpers.insert(ctx.helpers.end(), m.code.begin(), m.code.end());
    saved.swap(m.code);
    fn_id = fn;
    return fn;
}

// A committed T is defined only on a hit. Invalid rays and traversals that missed
// both return {0, tmax_bits} through the outer selection's merge.
void return_hit_distance(SpvEmitCtx& ctx, uint32_t v_rq, uint32_t t_merge, uint32_t tmax_bits) {
    auto& m = ctx.m;
    const uint32_t t_v2u = m.t_vec(ctx.t_u32, 2);
    const uint32_t c0 = ctx.c32(0), c1 = ctx.c32(1);
    const uint32_t ctype = m.op(OpRayQueryGetIntersectionTypeKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t is_hit = m.op(spv::OpINotEqual, ctx.t_bool, {ctype, c0});
    const uint32_t hit = m.id(), miss = m.id();
    m.op0(spv::OpSelectionMerge, {miss, 0});
    m.op0(spv::OpBranchConditional, {is_hit, hit, miss});
    m.label(hit);
    const uint32_t t = m.op(OpRayQueryGetIntersectionTKHR, ctx.t_f32, {v_rq, c1});
    m.op0(spv::OpReturnValue, {m.op(spv::OpCompositeConstruct, t_v2u, {c1, ctx.bitcast(ctx.t_u32, t)})});
    m.label(miss);
    m.op0(spv::OpBranch, {t_merge});

    m.label(t_merge);
    m.op0(spv::OpReturnValue, {m.op(spv::OpCompositeConstruct, t_v2u, {c0, tmax_bits})});
}

uint32_t build_ray_query_helper(SpvEmitCtx& ctx, bool confirm_non_opaque = false, bool pre_resolved_as = false) {
    const std::string key = std::string(confirm_non_opaque ? "xlat.rt.trace_helper_confirm" : "xlat.rt.trace_helper") +
                            (pre_resolved_as ? "_as" : "");
    uint32_t& fn_id = ctx.writer_cache[key];
    if (fn_id)
        return fn_id;

    auto& m = ctx.m;
    const uint32_t tlas_lookup_fn = pre_resolved_as ? 0u : build_tlas_lookup_helper(ctx);
    if (pre_resolved_as) {
        m.capability(CapRayQueryKHR);
        m.capability(spv::CapInt64);
        m.extension("SPV_KHR_ray_query");
        ctx.require_extension(ext_ray_query);
        ctx.require_feature(feat_int64);
        ctx.desc.uses_ray_query = true;
    }

    const uint32_t t_rq = m.intern(OpTypeRayQueryKHR, {});
    const uint32_t t_as = m.intern(OpTypeAccelerationStructureKHR, {});
    const uint32_t t_v2u = m.t_vec(ctx.t_u32, 2);
    const uint32_t t_v3f = m.t_vec(ctx.t_f32, 3);

    // Parameters:
    //   0: tlas_va (u64)
    //   1..3: ox, oy, oz (f32)
    //   4..6: dx, dy, dz (f32)
    //   7: tmin (f32), 8: tmax (f32)
    //   9: ray_flags (u32), 10: cull_mask (u32)
    //   [11: pooled Function-pointer RayQueryKHR when ctx.opts.reuse_ray_query is enabled]
    // Returns: uvec2(hit_flag [0|1], hit_t_bits)
    std::vector<uint32_t> pt = {ctx.t_u64, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32,
                                ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_u32, ctx.t_u32};
    if (ctx.opts.reuse_ray_query)
        pt.push_back(m.t_ptr(spv::Function, t_rq));
    const uint32_t fn_ty = m.t_fn(t_v2u, pt.data(), pt.size());
    const uint32_t fn = m.id();

    std::vector<uint32_t> saved;
    saved.swap(m.code);

    m.op0(spv::OpFunction, {t_v2u, fn, 0, fn_ty});
    std::vector<uint32_t> p;
    p.reserve(pt.size());
    for (uint32_t ty : pt) {
        const uint32_t pid = m.id();
        m.op0(spv::OpFunctionParameter, {ty, pid});
        p.push_back(pid);
    }

    const uint32_t entry_lbl = m.id();
    m.label(entry_lbl);
    uint32_t v_rq = 0;
    if (ctx.opts.reuse_ray_query) {
        v_rq = p[11];
    } else {
        // Function-scope OpVariable declarations MUST appear at the start of the entry block.
        v_rq = m.id();
        m.op0(spv::OpVariable, {m.t_ptr(spv::Function, t_rq), v_rq, spv::Function});
    }

    const uint32_t c0_64 = ctx.c64(0);
    const uint32_t tmax_bits = ctx.bitcast(ctx.t_u32, p[8]);

    // 1. Validate ray inputs (VUID-06348/06349/06350/06351: finite origin & dir, 0 <= tmin < tmax, no NaN).
    const uint32_t ray_ok = emit_helper_ray_valid(ctx, p, pre_resolved_as);

    // 2. Look up p[0] (guest TLAS VA) in set 2 binding 6 via the single shared lookup helper (or use pre-resolved AS).
    const uint32_t as_addr = pre_resolved_as ? p[0] : m.op(spv::OpFunctionCall, ctx.t_u64, {tlas_lookup_fn, p[0]});
    const uint32_t has_as = m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, c0_64});
    const uint32_t do_trace = m.op(spv::OpLogicalAnd, ctx.t_bool, {ray_ok, has_as});

    // 3. If valid ray and mapped non-empty TLAS: initialize & proceed ray query!
    const uint32_t t_then = m.id(), t_merge = m.id();
    m.op0(spv::OpSelectionMerge, {t_merge, 0});
    m.op0(spv::OpBranchConditional, {do_trace, t_then, t_merge});

    m.label(t_then);
    const uint32_t as_handle = m.op(OpConvertUToAccelerationStructureKHR, t_as, {as_addr});
    const uint32_t orig = m.op(spv::OpCompositeConstruct, t_v3f, {p[1], p[2], p[3]});
    const uint32_t dir = m.op(spv::OpCompositeConstruct, t_v3f, {p[4], p[5], p[6]});
    m.op0(OpRayQueryInitializeKHR, {v_rq, as_handle, p[9], p[10], orig, p[7], dir, p[8]});

    const uint32_t rq_hdr = m.id(), rq_cont = m.id(), rq_done = m.id();
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_hdr);
    const uint32_t more = m.op(OpRayQueryProceedKHR, ctx.t_bool, {v_rq});
    m.op0(spv::OpLoopMerge, {rq_done, rq_cont, 0});
    m.op0(spv::OpBranchConditional, {more, rq_cont, rq_done});

    m.label(rq_cont);
    if (confirm_non_opaque)
        m.op0(OpRayQueryConfirmIntersectionKHR, {v_rq});
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_done);
    return_hit_distance(ctx, v_rq, t_merge, tmax_bits);
    m.op0(spv::OpFunctionEnd, {});

    ctx.helpers.insert(ctx.helpers.end(), m.code.begin(), m.code.end());
    saved.swap(m.code);
    fn_id = fn;
    return fn;
}

uint32_t build_ray_query_face_helper(SpvEmitCtx& ctx, bool want_front, bool pre_resolved_as = false) {
    const std::string key = std::string(want_front ? "xlat.rt.trace_face_front" : "xlat.rt.trace_face_back") +
                            (pre_resolved_as ? "_as" : "");
    uint32_t& fn_id = ctx.writer_cache[key];
    if (fn_id)
        return fn_id;

    auto& m = ctx.m;
    const uint32_t tlas_lookup_fn = pre_resolved_as ? 0u : build_tlas_lookup_helper(ctx);
    if (pre_resolved_as) {
        m.capability(CapRayQueryKHR);
        m.capability(spv::CapInt64);
        m.extension("SPV_KHR_ray_query");
        ctx.require_extension(ext_ray_query);
        ctx.require_feature(feat_int64);
        ctx.desc.uses_ray_query = true;
    }

    const uint32_t t_rq = m.intern(OpTypeRayQueryKHR, {});
    const uint32_t t_as = m.intern(OpTypeAccelerationStructureKHR, {});
    const uint32_t t_v2u = m.t_vec(ctx.t_u32, 2);
    const uint32_t t_v3f = m.t_vec(ctx.t_f32, 3);

    std::vector<uint32_t> pt = {ctx.t_u64, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32,
                                ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_u32, ctx.t_u32};
    if (ctx.opts.reuse_ray_query)
        pt.push_back(m.t_ptr(spv::Function, t_rq));
    const uint32_t fn_ty = m.t_fn(t_v2u, pt.data(), pt.size());
    const uint32_t fn = m.id();

    std::vector<uint32_t> saved;
    saved.swap(m.code);

    m.op0(spv::OpFunction, {t_v2u, fn, 0, fn_ty});
    std::vector<uint32_t> p;
    p.reserve(pt.size());
    for (uint32_t ty : pt) {
        const uint32_t pid = m.id();
        m.op0(spv::OpFunctionParameter, {ty, pid});
        p.push_back(pid);
    }

    const uint32_t entry_lbl = m.id();
    m.label(entry_lbl);
    uint32_t v_rq = 0;
    if (ctx.opts.reuse_ray_query) {
        v_rq = p[11];
    } else {
        v_rq = m.id();
        m.op0(spv::OpVariable, {m.t_ptr(spv::Function, t_rq), v_rq, spv::Function});
    }

    const uint32_t c0_64 = ctx.c64(0);
    const uint32_t tmax_bits = ctx.bitcast(ctx.t_u32, p[8]);

    const uint32_t ray_ok = emit_helper_ray_valid(ctx, p, pre_resolved_as);

    const uint32_t as_addr = pre_resolved_as ? p[0] : m.op(spv::OpFunctionCall, ctx.t_u64, {tlas_lookup_fn, p[0]});
    const uint32_t has_as = m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, c0_64});
    const uint32_t do_trace = m.op(spv::OpLogicalAnd, ctx.t_bool, {ray_ok, has_as});

    const uint32_t t_then = m.id(), t_merge = m.id();
    m.op0(spv::OpSelectionMerge, {t_merge, 0});
    m.op0(spv::OpBranchConditional, {do_trace, t_then, t_merge});

    m.label(t_then);
    const uint32_t as_handle = m.op(OpConvertUToAccelerationStructureKHR, t_as, {as_addr});
    const uint32_t orig = m.op(spv::OpCompositeConstruct, t_v3f, {p[1], p[2], p[3]});
    const uint32_t dir = m.op(spv::OpCompositeConstruct, t_v3f, {p[4], p[5], p[6]});
    m.op0(OpRayQueryInitializeKHR, {v_rq, as_handle, p[9], p[10], orig, p[7], dir, p[8]});

    const uint32_t rq_hdr = m.id(), rq_body = m.id(), rq_conf = m.id(), rq_cont = m.id(), rq_done = m.id();
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_hdr);
    const uint32_t more = m.op(OpRayQueryProceedKHR, ctx.t_bool, {v_rq});
    m.op0(spv::OpLoopMerge, {rq_done, rq_body, 0});
    m.op0(spv::OpBranchConditional, {more, rq_body, rq_done});

    m.label(rq_body);
    const uint32_t ff = m.op(OpRayQueryGetIntersectionFrontFaceKHR, ctx.t_bool, {v_rq, ctx.c32(0)});
    const uint32_t face_ok = want_front ? ff : m.op(spv::OpLogicalNot, ctx.t_bool, {ff});
    m.op0(spv::OpSelectionMerge, {rq_cont, 0});
    m.op0(spv::OpBranchConditional, {face_ok, rq_conf, rq_cont});

    m.label(rq_conf);
    m.op0(OpRayQueryConfirmIntersectionKHR, {v_rq});
    m.op0(spv::OpBranch, {rq_cont});

    m.label(rq_cont);
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_done);
    return_hit_distance(ctx, v_rq, t_merge, tmax_bits);
    m.op0(spv::OpFunctionEnd, {});

    ctx.helpers.insert(ctx.helpers.end(), m.code.begin(), m.code.end());
    saved.swap(m.code);
    fn_id = fn;
    return fn;
}

uint32_t get_or_declare_res10_type(SpvEmitCtx& ctx) {
    uint32_t& ty = ctx.writer_cache["xlat.rt.res10_ty"];
    if (ty)
        return ty;
    ty = ctx.m.id();
    spv::Module::put(ctx.m.globals, spv::OpTypeStruct,
                     {ty, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32, ctx.t_u32,
                      ctx.t_u32, ctx.t_u32});
    return ty;
}

uint32_t build_ray_query_full_helper(SpvEmitCtx& ctx, bool confirm_non_opaque = false, bool pre_resolved_as = false) {
    const std::string key =
        std::string(confirm_non_opaque ? "xlat.rt.trace_full_helper_confirm" : "xlat.rt.trace_full_helper") +
        (pre_resolved_as ? "_as" : "");
    uint32_t& fn_id = ctx.writer_cache[key];
    if (fn_id)
        return fn_id;

    auto& m = ctx.m;
    const uint32_t tlas_lookup_fn = pre_resolved_as ? 0u : build_tlas_lookup_helper(ctx);
    if (pre_resolved_as) {
        m.capability(CapRayQueryKHR);
        m.capability(spv::CapInt64);
        m.extension("SPV_KHR_ray_query");
        ctx.require_extension(ext_ray_query);
        ctx.require_feature(feat_int64);
        ctx.desc.uses_ray_query = true;
    }

    const uint32_t t_rq = m.intern(OpTypeRayQueryKHR, {});
    const uint32_t t_as = m.intern(OpTypeAccelerationStructureKHR, {});
    const uint32_t t_res10 = get_or_declare_res10_type(ctx);
    const uint32_t t_v2f = m.t_vec(ctx.t_f32, 2);
    const uint32_t t_v3f = m.t_vec(ctx.t_f32, 3);

    // Parameters: tlas_va, ox, oy, oz, dx, dy, dz, tmin, tmax, ray_flags, cull_mask [, pooled rq ptr].
    // Returns: struct { hit_flag, hit_t_bits, bary_u_bits, bary_v_bits, front_word (0xfe/0xff),
    //                   custom_id, sbt_offset, inst_id, geom_id, prim_id }.
    std::vector<uint32_t> pt = {ctx.t_u64, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_f32,
                                ctx.t_f32, ctx.t_f32, ctx.t_f32, ctx.t_u32, ctx.t_u32};
    if (ctx.opts.reuse_ray_query)
        pt.push_back(m.t_ptr(spv::Function, t_rq));
    const uint32_t fn_ty = m.t_fn(t_res10, pt.data(), pt.size());
    const uint32_t fn = m.id();

    std::vector<uint32_t> saved;
    saved.swap(m.code);

    m.op0(spv::OpFunction, {t_res10, fn, 0, fn_ty});
    std::vector<uint32_t> p;
    p.reserve(pt.size());
    for (uint32_t ty : pt) {
        const uint32_t pid = m.id();
        m.op0(spv::OpFunctionParameter, {ty, pid});
        p.push_back(pid);
    }

    const uint32_t entry_lbl = m.id();
    m.label(entry_lbl);
    uint32_t v_rq = 0;
    if (ctx.opts.reuse_ray_query) {
        v_rq = p[11];
    } else {
        v_rq = m.id();
        m.op0(spv::OpVariable, {m.t_ptr(spv::Function, t_rq), v_rq, spv::Function});
    }

    const uint32_t c0 = ctx.c32(0), c1 = ctx.c32(1);
    const uint32_t c_0xfe = ctx.c32(0xfeu), c_0xff = ctx.c32(0xffu);
    const uint32_t c0_64 = ctx.c64(0);
    const uint32_t tmax_bits = ctx.bitcast(ctx.t_u32, p[8]);

    const uint32_t miss_res =
        m.op(spv::OpCompositeConstruct, t_res10, {c0, tmax_bits, c0, c0, c_0xff, c0, c0, c0, c0, c0});

    // 1. Validate ray inputs (VUID-06348/06349/06350/06351: finite origin & dir, 0 <= tmin < tmax, no NaN).
    const uint32_t ray_ok = emit_helper_ray_valid(ctx, p, pre_resolved_as);

    // 2. Look up p[0] (guest TLAS VA) in set 2 binding 6 via the single shared lookup helper (or use pre-resolved AS).
    const uint32_t as_addr = pre_resolved_as ? p[0] : m.op(spv::OpFunctionCall, ctx.t_u64, {tlas_lookup_fn, p[0]});
    const uint32_t has_as = m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, c0_64});
    const uint32_t do_trace = m.op(spv::OpLogicalAnd, ctx.t_bool, {ray_ok, has_as});

    // 3. If valid ray and mapped non-empty TLAS: initialize & proceed ray query.
    const uint32_t t_then = m.id(), t_merge = m.id();
    m.op0(spv::OpSelectionMerge, {t_merge, 0});
    m.op0(spv::OpBranchConditional, {do_trace, t_then, t_merge});

    m.label(t_then);
    const uint32_t as_handle = m.op(OpConvertUToAccelerationStructureKHR, t_as, {as_addr});
    const uint32_t orig = m.op(spv::OpCompositeConstruct, t_v3f, {p[1], p[2], p[3]});
    const uint32_t dir = m.op(spv::OpCompositeConstruct, t_v3f, {p[4], p[5], p[6]});
    m.op0(OpRayQueryInitializeKHR, {v_rq, as_handle, p[9], p[10], orig, p[7], dir, p[8]});

    const uint32_t rq_hdr = m.id(), rq_cont = m.id(), rq_done = m.id();
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_hdr);
    const uint32_t more = m.op(OpRayQueryProceedKHR, ctx.t_bool, {v_rq});
    m.op0(spv::OpLoopMerge, {rq_done, rq_cont, 0});
    m.op0(spv::OpBranchConditional, {more, rq_cont, rq_done});

    m.label(rq_cont);
    if (confirm_non_opaque)
        m.op0(OpRayQueryConfirmIntersectionKHR, {v_rq});
    m.op0(spv::OpBranch, {rq_hdr});

    m.label(rq_done);
    const uint32_t ctype = m.op(OpRayQueryGetIntersectionTypeKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t is_hit = m.op(spv::OpINotEqual, ctx.t_bool, {ctype, c0});
    const uint32_t h_then = m.id(), h_merge = m.id();
    m.op0(spv::OpSelectionMerge, {h_merge, 0});
    m.op0(spv::OpBranchConditional, {is_hit, h_then, h_merge});

    m.label(h_then);
    const uint32_t comm_t = m.op(OpRayQueryGetIntersectionTKHR, ctx.t_f32, {v_rq, c1});
    const uint32_t comm_bary = m.op(OpRayQueryGetIntersectionBarycentricsKHR, t_v2f, {v_rq, c1});
    const uint32_t comm_bu = m.op(spv::OpCompositeExtract, ctx.t_f32, {comm_bary, 0});
    const uint32_t comm_bv = m.op(spv::OpCompositeExtract, ctx.t_f32, {comm_bary, 1});
    const uint32_t comm_ff = m.op(OpRayQueryGetIntersectionFrontFaceKHR, ctx.t_bool, {v_rq, c1});
    const uint32_t comm_fw = m.op(spv::OpSelect, ctx.t_u32, {comm_ff, c_0xfe, c_0xff});
    const uint32_t comm_cust = m.op(OpRayQueryGetIntersectionInstanceCustomIndexKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t comm_sbt =
        m.op(OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t comm_inst = m.op(OpRayQueryGetIntersectionInstanceIdKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t comm_geom = m.op(OpRayQueryGetIntersectionGeometryIndexKHR, ctx.t_u32, {v_rq, c1});
    const uint32_t comm_prim = emit_intersection_prim_index(ctx, v_rq, c1);
    const uint32_t hit_res =
        m.op(spv::OpCompositeConstruct, t_res10,
             {c1, ctx.bitcast(ctx.t_u32, comm_t), ctx.bitcast(ctx.t_u32, comm_bu), ctx.bitcast(ctx.t_u32, comm_bv),
              comm_fw, comm_cust, comm_sbt, comm_inst, comm_geom, comm_prim});
    m.op0(spv::OpBranch, {h_merge});

    m.label(h_merge);
    const uint32_t th_res = m.op(spv::OpPhi, t_res10, {hit_res, h_then, miss_res, rq_done});
    m.op0(spv::OpBranch, {t_merge});

    m.label(t_merge);
    const uint32_t out_res = m.op(spv::OpPhi, t_res10, {miss_res, entry_lbl, th_res, h_merge});
    m.op0(spv::OpReturnValue, {out_res});
    m.op0(spv::OpFunctionEnd, {});

    ctx.helpers.insert(ctx.helpers.end(), m.code.begin(), m.code.end());
    saved.swap(m.code);
    fn_id = fn;
    return fn;
}

uint32_t get_or_declare_rq_var(SpvEmitCtx& ctx, uint32_t slot) {
    const std::string key = "xlat.rt.var." + std::to_string(slot);
    uint32_t& var_id = ctx.writer_cache[key];
    if (var_id)
        return var_id;
    ctx.m.capability(CapRayQueryKHR);
    ctx.m.capability(spv::CapInt64);
    ctx.m.extension("SPV_KHR_ray_query");
    ctx.require_extension(ext_ray_query);
    ctx.require_feature(feat_int64);
    const uint32_t t_rq = ctx.m.intern(OpTypeRayQueryKHR, {});
    var_id = ctx.add_func_var(t_rq);
    return var_id;
}

bool is_tlas_va_uniform(const SpvEmitCtx& ctx, ValueId lo_id, ValueId hi_id) {
    if (!lo_id || !hi_id || lo_id >= ctx.ir.insts.size() || hi_id >= ctx.ir.insts.size())
        return false;
    return ctx.ir.insts[lo_id].scope >= Scope::Subgroup && ctx.ir.insts[hi_id].scope >= Scope::Subgroup;
}

// Canonicalize `(tlas_lo, tlas_hi)` across sibling/dominated RayQuery sites that each apply `iand(src, mask)` to the
// same underlying TLAS VA words, returning `(key_lo, key_hi)` (or `(lo_id, hi_id)` if non-canonical).
std::pair<ValueId, ValueId> canonical_tlas_key(const IrModule& ir, ValueId lo_id, ValueId hi_id) {
    auto peel = [&](ValueId v, uint32_t mask_a, uint32_t mask_b) -> ValueId {
        for (int step = 0; step < 8 && v && v < ir.insts.size(); ++step) {
            const IrInst& ins = ir.insts[v];
            if (ins.op == Op::Copy || ins.op == Op::Bitcast) {
                v = ins.args[0];
                continue;
            }
            if (ins.op == Op::IAnd && ins.args[0] && ins.args[1]) {
                uint32_t c = 0;
                if (ir.is_const32(ins.args[1], c) && (c == mask_a || c == mask_b))
                    return ins.args[0];
                if (ir.is_const32(ins.args[0], c) && (c == mask_a || c == mask_b))
                    return ins.args[1];
            }
            break;
        }
        return v;
    };
    return {peel(lo_id, 0xfffffff8u, 0xfffffff8u), peel(hi_id, 0xffffu, 0xffffu)};
}

// Resolve canonical 48-bit TLAS slot BDA -> native VkAccelerationStructureKHR device address via O(1) slot load,
// reusing a dominating / same-block lookup for the same canonical `(tlas_lo, tlas_hi)` under the spill rule's
// cross-block dominance checker.
uint32_t resolve_tlas_addr(SpvEmitCtx& ctx, BlockId cur_blk, ValueId lo_id, ValueId hi_id, bool can_cache) {
    auto& m = ctx.m;
    // Never cache/reuse SSA IDs across outlined function boundaries (t_spill->allow_mem_reuse is false inside outlined
    // fns).
    can_cache = can_cache && (!t_spill || t_spill->allow_mem_reuse);
    const auto [klo, khi] = canonical_tlas_key(ctx.ir, lo_id, hi_id);
    const uint64_t reuse_key = (uint64_t(klo & 0x7fffffffu) << 32) | uint64_t(khi) | 0x8000000000000000ull;
    auto& cache = ctx.writer_vec_cache["xlat.rt.tlas_cache"];
    if (can_cache) {
        const bool xb_ok = cross_block_reuse_ok(ctx, reuse_key);
        for (size_t i = 0; i + 4 < cache.size(); i += 5) {
            if (cache[i] != klo || cache[i + 1] != khi)
                continue;
            const BlockId def_blk = cache[i + 2];
            const uint32_t def_gen = cache[i + 3];
            const uint32_t as_id = cache[i + 4];
            if (ctx.gen_live(def_gen) || (xb_ok && def_blk < ctx.ir.blocks.size() && cur_blk < ctx.ir.blocks.size() &&
                                          ctx.g.dominates(def_blk, cur_blk)))
                return as_id;
        }
    }
    const uint32_t lookup_fn = build_tlas_lookup_helper(ctx);
    const uint32_t tlas_slot = ctx.addr48_sign_ext(ctx.val(lo_id), ctx.val(hi_id));
    const uint32_t as_addr = m.op(spv::OpFunctionCall, ctx.t_u64, {lookup_fn, tlas_slot});
    if (can_cache) {
        track_cross_block(ctx, as_addr, reuse_key);
        cache.push_back(klo);
        cache.push_back(khi);
        cache.push_back(cur_blk);
        cache.push_back(ctx.cur_gen);
        cache.push_back(as_addr);
    }
    return as_addr;
}

bool emit_ray_query_init(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    if (ins.extra.size() != 8)
        return ctx.fail(Reason::unsupported_form, ins, "Op::RayQueryInit invalid extra count");

    auto& m = ctx.m;
    const uint32_t v_rq = get_or_declare_rq_var(ctx, ins.sub);
    const bool per_lane = !ctx.ir.compute_shell;
    const bool uniform_hoist = per_lane && is_tlas_va_uniform(ctx, ins.args[1], ins.args[2]);
    const uint32_t lookup_fn = uniform_hoist ? 0u : build_tlas_lookup_helper(ctx);
    const uint32_t t_as = m.intern(OpTypeAccelerationStructureKHR, {});
    const uint32_t t_v3f = m.t_vec(ctx.t_f32, 3);

    const uint32_t eb = ctx.val(ins.args[0]);
    uint32_t tlas_va = 0;
    const auto [rflags, mask] = triangle_ray_flags(ctx, ins);
    if (!uniform_hoist) {
        tlas_va = ctx.addr48_sign_ext(ctx.val(ins.args[1]), ctx.val(ins.args[2]));
    }

    const uint32_t r[8] = {ctx.val(ins.extra[0]), ctx.val(ins.extra[1]), ctx.val(ins.extra[2]), ctx.val(ins.extra[3]),
                           ctx.val(ins.extra[4]), ctx.val(ins.extra[5]), ctx.val(ins.extra[6]), ctx.val(ins.extra[7])};

    auto is_const_finite_f32 = [&](ValueId v) -> bool {
        uint32_t bits = 0;
        return ctx.ir.is_const32(v, bits) && ((bits & 0x7f800000u) != 0x7f800000u);
    };
    auto is_const_nonneg_f32 = [&](ValueId v) -> bool {
        uint32_t bits = 0;
        return ctx.ir.is_const32(v, bits) && ((bits & 0x7f800000u) != 0x7f800000u) &&
               std::bit_cast<float>(bits) >= 0.0f;
    };

    // Validate ray inputs (VUID-06348/06349/06350/06351: finite origin & dir, 0 <= tmin < tmax, no NaN).
    uint32_t bad = 0;
    if (per_lane) {
        // OpFOrdGreaterThan(r[7], r[6]) and OpFOrdGreaterThanEqual(r[6], 0) already reject NaN tmax/tmin;
        // skip constant-finite origin/direction operands too.
        for (int k = 0; k < 6; ++k) {
            if (is_const_finite_f32(ins.extra[k]))
                continue;
            const uint32_t nan_k = m.op(OpIsNan, ctx.t_bool, {r[k]});
            bad = bad ? m.op(spv::OpLogicalOr, ctx.t_bool, {bad, nan_k}) : nan_k;
            const uint32_t inf_k = m.op(OpIsInf, ctx.t_bool, {r[k]});
            bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, inf_k});
        }
    } else {
        bad = m.op(OpIsNan, ctx.t_bool, {r[7]});
        for (int k = 0; k < 7; ++k)
            bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, m.op(OpIsNan, ctx.t_bool, {r[k]})});
        for (int k = 0; k < 6; ++k)
            bad = m.op(spv::OpLogicalOr, ctx.t_bool, {bad, m.op(OpIsInf, ctx.t_bool, {r[k]})});
    }
    const uint32_t tmax_ok = m.op(OpFOrdGreaterThan, ctx.t_bool, {r[7], r[6]});
    const uint32_t range_ok = (per_lane && is_const_nonneg_f32(ins.extra[6]))
                                  ? tmax_ok
                                  : m.op(spv::OpLogicalAnd, ctx.t_bool,
                                         {m.op(OpFOrdGreaterThanEqual, ctx.t_bool, {r[6], m.c_f32(0.0f)}), tmax_ok});
    const uint32_t ray_ok =
        bad ? m.op(spv::OpLogicalAnd, ctx.t_bool, {m.op(spv::OpLogicalNot, ctx.t_bool, {bad}), range_ok}) : range_ok;
    bool eb_true = false;
    const uint32_t pre_ok = (per_lane && ctx.ir.is_const_bool(ins.args[0], eb_true) && eb_true)
                                ? ray_ok
                                : m.op(spv::OpLogicalAnd, ctx.t_bool, {eb, ray_ok});

    if (uniform_hoist) {
        // Uniform TLAS VA: resolve before the per-lane `pre_ok` guard so the lookup runs once on the SM120 uniform
        // datapath (and hits the dominator cache across presence checks & sibling/downstream traces), collapsing two
        // nested OpSelectionMerges + OpPhi into one branch.
        const uint32_t as_addr = resolve_tlas_addr(ctx, ins.block, ins.args[1], ins.args[2], /*can_cache=*/true);
        const uint32_t has_as = m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, ctx.c64(0)});
        const uint32_t do_trace = m.op(spv::OpLogicalAnd, ctx.t_bool, {pre_ok, has_as});

        const uint32_t i_then = m.id(), i_merge = m.id();
        m.op0(spv::OpSelectionMerge, {i_merge, 0});
        m.op0(spv::OpBranchConditional, {do_trace, i_then, i_merge});

        m.label(i_then);
        const uint32_t as_handle = m.op(OpConvertUToAccelerationStructureKHR, t_as, {as_addr});
        const uint32_t orig = m.op(spv::OpCompositeConstruct, t_v3f, {r[0], r[1], r[2]});
        const uint32_t dir = m.op(spv::OpCompositeConstruct, t_v3f, {r[3], r[4], r[5]});
        m.op0(OpRayQueryInitializeKHR, {v_rq, as_handle, rflags, mask, orig, r[6], dir, r[7]});
        m.op0(spv::OpBranch, {i_merge});

        m.label(i_merge);
        ctx.set_val(id, do_trace);
        return true;
    }

    const uint32_t then_lbl = m.id(), else_lbl = m.id(), merge_lbl = m.id();
    m.op0(spv::OpSelectionMerge, {merge_lbl, 0});
    m.op0(spv::OpBranchConditional, {pre_ok, then_lbl, else_lbl});

    m.label(then_lbl);
    const uint32_t as_addr = m.op(spv::OpFunctionCall, ctx.t_u64, {lookup_fn, tlas_va});
    const uint32_t has_as = m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, ctx.c64(0)});
    const uint32_t i_then = m.id(), i_merge = m.id();
    m.op0(spv::OpSelectionMerge, {i_merge, 0});
    m.op0(spv::OpBranchConditional, {has_as, i_then, i_merge});

    m.label(i_then);
    const uint32_t as_handle = m.op(OpConvertUToAccelerationStructureKHR, t_as, {as_addr});
    const uint32_t orig = m.op(spv::OpCompositeConstruct, t_v3f, {r[0], r[1], r[2]});
    const uint32_t dir = m.op(spv::OpCompositeConstruct, t_v3f, {r[3], r[4], r[5]});
    m.op0(OpRayQueryInitializeKHR, {v_rq, as_handle, rflags, mask, orig, r[6], dir, r[7]});
    m.op0(spv::OpBranch, {i_merge});

    m.label(i_merge);
    m.op0(spv::OpBranch, {merge_lbl});

    m.label(else_lbl);
    m.op0(spv::OpBranch, {merge_lbl});

    m.label(merge_lbl);
    const uint32_t do_trace = m.op(spv::OpPhi, ctx.t_bool, {has_as, i_merge, ctx.cbool(false), else_lbl});
    ctx.set_val(id, do_trace);
    return true;
}

bool emit_ray_query_proceed(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    auto& m = ctx.m;
    const uint32_t v_rq = get_or_declare_rq_var(ctx, ins.sub);
    bool always_active = false;
    if (ctx.ir.is_const_bool(ins.args[0], always_active) && always_active) {
        const uint32_t more = m.op(OpRayQueryProceedKHR, ctx.t_bool, {v_rq});
        ctx.set_val(id, more);
        return true;
    }
    const uint32_t active = ctx.val(ins.args[0]);

    const uint32_t then_lbl = m.id(), else_lbl = m.id(), merge_lbl = m.id();
    m.op0(spv::OpSelectionMerge, {merge_lbl, 0});
    m.op0(spv::OpBranchConditional, {active, then_lbl, else_lbl});

    m.label(then_lbl);
    const uint32_t more = m.op(OpRayQueryProceedKHR, ctx.t_bool, {v_rq});
    m.op0(spv::OpBranch, {merge_lbl});

    m.label(else_lbl);
    m.op0(spv::OpBranch, {merge_lbl});

    m.label(merge_lbl);
    const uint32_t res = m.op(spv::OpPhi, ctx.t_bool, {more, then_lbl, ctx.cbool(false), else_lbl});
    ctx.set_val(id, res);
    return true;
}

bool emit_ray_query_confirm(SpvEmitCtx& ctx, const IrInst& ins) {
    auto& m = ctx.m;
    const uint32_t v_rq = get_or_declare_rq_var(ctx, ins.sub);
    const bool terminate = (ins.imm & 1u) != 0;
    bool always_init = false;
    const uint32_t cond = (ctx.ir.is_const_bool(ins.args[1], always_init) && always_init)
                              ? ctx.val(ins.args[0])
                              : m.op(spv::OpLogicalAnd, ctx.t_bool, {ctx.val(ins.args[0]), ctx.val(ins.args[1])});

    const uint32_t then_lbl = m.id(), merge_lbl = m.id();
    m.op0(spv::OpSelectionMerge, {merge_lbl, 0});
    m.op0(spv::OpBranchConditional, {cond, then_lbl, merge_lbl});

    m.label(then_lbl);
    m.op0(OpRayQueryConfirmIntersectionKHR, {v_rq});
    if (terminate)
        m.op0(OpRayQueryTerminateKHR, {v_rq});
    m.op0(spv::OpBranch, {merge_lbl});

    m.label(merge_lbl);
    return true;
}

bool emit_ray_query_info(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    const bool committed = (ins.imm & 1u) != 0;
    const bool want_o2w = (ins.imm & 2u) != 0;
    const bool want_pos = (ins.imm & 4u) != 0;
    const uint32_t nres = want_pos ? 31u : (want_o2w ? 22u : 10u);
    if (ins.nresults != nres)
        return ctx.fail(Reason::unsupported_form, ins, "Op::RayQueryInfo nresults mismatch");

    // Determine which tuple channels are actually demanded by live Op::Extract users so we never emit dead
    // OpRayQueryGetIntersection*KHR queries (which post-emit SPIR-V DCE cannot remove) or unused OpPhis.
    uint32_t used_mask = 0;
    for (ValueId vid = 1; vid < ctx.ir.insts.size(); ++vid) {
        const IrInst& u = ctx.ir.insts[vid];
        if (u.flags & IF_Dead)
            continue;
        if (u.op == Op::Extract && u.args[0] == id) {
            if (u.sub < nres)
                used_mask |= (1u << u.sub);
            continue;
        }
        bool ref = false;
        for (int a = 0; a < 4; ++a)
            if (u.args[a] == id)
                ref = true;
        if (!ref && !u.extra.empty()) {
            const size_t step = (u.op == Op::Phi) ? 2u : 1u;
            for (size_t e = 0; e < u.extra.size(); e += step)
                if (u.extra[e] == id) {
                    ref = true;
                    break;
                }
        }
        if (ref) {
            used_mask = (nres == 32u) ? ~0u : ((1u << nres) - 1u);
            break;
        }
    }
    const bool need_o2w = want_o2w && ((used_mask & 0x003ffc00u) != 0);
    const bool need_pos = want_pos && ((used_mask & 0x7fc00000u) != 0);

    auto& m = ctx.m;
    const uint32_t v_rq = get_or_declare_rq_var(ctx, ins.sub);
    if (need_pos) {
        m.capability(CapRayQueryPositionFetchKHR);
        m.extension("SPV_KHR_ray_tracing_position_fetch");
        ctx.require_extension(ext_ray_tracing_position_fetch);
    }
    const uint32_t c0 = ctx.c32(0), c1 = ctx.c32(1);
    const uint32_t c_0xfe = ctx.c32(0xfeu), c_0xff = ctx.c32(0xffu);
    const uint32_t tmax_bits = ctx.bitcast(ctx.t_u32, ctx.val(ins.args[2]));
    uint32_t miss_defs[31]{};
    miss_defs[0] = c0;
    miss_defs[1] = tmax_bits;
    miss_defs[2] = c0;
    miss_defs[3] = c0;
    miss_defs[4] = c_0xff;
    for (uint32_t k = 5; k < nres; ++k)
        miss_defs[k] = c0;

    if (used_mask == 0u) {
        std::vector<uint32_t> elems(miss_defs, miss_defs + nres);
        ctx.set_tuple(id, elems);
        return true;
    }

    bool a0_true = false, a1_true = false;
    ctx.ir.is_const_bool(ins.args[0], a0_true);
    ctx.ir.is_const_bool(ins.args[1], a1_true);
    const bool always_active = a0_true && a1_true;
    const uint32_t t_v2f = (used_mask & ((1u << 2) | (1u << 3))) ? m.t_vec(ctx.t_f32, 2) : 0u;
    const uint32_t t_v3f = (need_o2w || need_pos) ? m.t_vec(ctx.t_f32, 3) : 0u;
    const uint32_t t_mat4x3 = need_o2w ? m.intern(OpTypeMatrix, {t_v3f, 4u}) : 0u;
    const uint32_t t_pos3 = need_pos ? m.t_array(t_v3f, 3u) : 0u;
    const uint32_t c_int = committed ? c1 : c0;

    auto emit_fetch_live = [&](uint32_t dst[31]) {
        for (uint32_t k = 0; k < nres; ++k)
            dst[k] = miss_defs[k];
        if (used_mask & (1u << 0))
            dst[0] = c1;
        if (used_mask & (1u << 1)) {
            const uint32_t rt = m.op(OpRayQueryGetIntersectionTKHR, ctx.t_f32, {v_rq, c_int});
            dst[1] = ctx.bitcast(ctx.t_u32, rt);
        }
        if (used_mask & ((1u << 2) | (1u << 3))) {
            const uint32_t rb = m.op(OpRayQueryGetIntersectionBarycentricsKHR, t_v2f, {v_rq, c_int});
            if (used_mask & (1u << 2))
                dst[2] = ctx.bitcast(ctx.t_u32, m.op(spv::OpCompositeExtract, ctx.t_f32, {rb, 0}));
            if (used_mask & (1u << 3))
                dst[3] = ctx.bitcast(ctx.t_u32, m.op(spv::OpCompositeExtract, ctx.t_f32, {rb, 1}));
        }
        if (used_mask & (1u << 4)) {
            const uint32_t rff = m.op(OpRayQueryGetIntersectionFrontFaceKHR, ctx.t_bool, {v_rq, c_int});
            dst[4] = m.op(spv::OpSelect, ctx.t_u32, {rff, c_0xfe, c_0xff});
        }
        if (used_mask & (1u << 5))
            dst[5] = m.op(OpRayQueryGetIntersectionInstanceCustomIndexKHR, ctx.t_u32, {v_rq, c_int});
        if (used_mask & (1u << 6))
            dst[6] = m.op(OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR, ctx.t_u32, {v_rq, c_int});
        if (used_mask & (1u << 7))
            dst[7] = m.op(OpRayQueryGetIntersectionInstanceIdKHR, ctx.t_u32, {v_rq, c_int});
        if (used_mask & (1u << 8))
            dst[8] = m.op(OpRayQueryGetIntersectionGeometryIndexKHR, ctx.t_u32, {v_rq, c_int});
        if (used_mask & (1u << 9))
            dst[9] = emit_intersection_prim_index(ctx, v_rq, c_int);
        if (need_o2w) {
            const uint32_t o2w = m.op(OpRayQueryGetIntersectionObjectToWorldKHR, t_mat4x3, {v_rq, c_int});
            for (uint32_t row = 0; row < 3; ++row) {
                for (uint32_t col = 0; col < 4; ++col) {
                    const uint32_t ch = 10u + row * 4u + col;
                    if (used_mask & (1u << ch)) {
                        const uint32_t ef = m.op(spv::OpCompositeExtract, ctx.t_f32, {o2w, col, row});
                        dst[ch] = ctx.bitcast(ctx.t_u32, ef);
                    }
                }
            }
        }
        if (need_pos) {
            const uint32_t pos = m.op(OpRayQueryGetIntersectionTriangleVertexPositionsKHR, t_pos3, {v_rq, c_int});
            for (uint32_t vi = 0; vi < 3; ++vi) {
                for (uint32_t ci = 0; ci < 3; ++ci) {
                    const uint32_t ch = 22u + vi * 3u + ci;
                    if (used_mask & (1u << ch)) {
                        const uint32_t pf = m.op(spv::OpCompositeExtract, ctx.t_f32, {pos, vi, ci});
                        dst[ch] = ctx.bitcast(ctx.t_u32, pf);
                    }
                }
            }
        }
    };

    if (always_active && !committed) {
        uint32_t th[31]{};
        emit_fetch_live(th);
        std::vector<uint32_t> elems(th, th + nres);
        ctx.set_tuple(id, elems);
        return true;
    }

    // `RayQueryInit(eb, ...)` already implies `eb`, so `eb && rq_init === rq_init` without emitting OpLogicalAnd.
    const bool a0_implied_by_a1 = !ctx.ir.compute_shell && ins.args[1] && ins.args[1] < ctx.ir.insts.size() &&
                                  ctx.ir.insts[ins.args[1]].op == Op::RayQueryInit &&
                                  ctx.ir.insts[ins.args[1]].args[0] == ins.args[0];
    const uint32_t active =
        a1_true ? ctx.val(ins.args[0])
                : ((a0_true || a0_implied_by_a1)
                       ? ctx.val(ins.args[1])
                       : m.op(spv::OpLogicalAnd, ctx.t_bool, {ctx.val(ins.args[0]), ctx.val(ins.args[1])}));

    // Test the committed type under the initialization guard, then merge the hit attributes
    // once. Misses and inactive lanes have the same defaults for every channel.
    uint32_t fetch = active;
    if (committed) {
        auto is_hit = [&] {
            const uint32_t ty = m.op(OpRayQueryGetIntersectionTypeKHR, ctx.t_u32, {v_rq, c1});
            return m.op(spv::OpINotEqual, ctx.t_bool, {ty, c0});
        };
        if (always_active) {
            fetch = is_hit();
        } else {
            const uint32_t test = m.id(), inactive = m.id(), join = m.id();
            m.op0(spv::OpSelectionMerge, {join, 0});
            m.op0(spv::OpBranchConditional, {active, test, inactive});
            m.label(test);
            const uint32_t hit = is_hit();
            m.op0(spv::OpBranch, {join});
            m.label(inactive);
            m.op0(spv::OpBranch, {join});
            m.label(join);
            fetch = m.op(spv::OpPhi, ctx.t_bool, {hit, test, ctx.cbool(false), inactive});
        }
    }

    std::vector<uint32_t> elems(miss_defs, miss_defs + nres);
    if (used_mask & ~1u) {
        const uint32_t hit_lbl = m.id(), miss_lbl = m.id(), join = m.id();
        m.op0(spv::OpSelectionMerge, {join, 0});
        m.op0(spv::OpBranchConditional, {fetch, hit_lbl, miss_lbl});
        m.label(hit_lbl);
        uint32_t values[31]{};
        emit_fetch_live(values);
        m.op0(spv::OpBranch, {join});
        m.label(miss_lbl);
        m.op0(spv::OpBranch, {join});
        m.label(join);
        for (uint32_t k = 1; k < nres; ++k) {
            if ((used_mask & (1u << k)) && values[k] != miss_defs[k])
                elems[k] = m.op(spv::OpPhi, ctx.t_u32, {values[k], hit_lbl, miss_defs[k], miss_lbl});
        }
    }
    if (used_mask & 1u)
        elems[0] = m.op(spv::OpSelect, ctx.t_u32, {fetch, c1, c0});

    ctx.set_tuple(id, elems);
    return true;
}

} // namespace

bool emit_ray_query_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    if (ins.op == Op::RayQueryInit)
        return emit_ray_query_init(ctx, id, ins);
    if (ins.op == Op::RayQueryProceed)
        return emit_ray_query_proceed(ctx, id, ins);
    if (ins.op == Op::RayQueryConfirm)
        return emit_ray_query_confirm(ctx, ins);
    if (ins.op == Op::RayQueryInfo)
        return emit_ray_query_info(ctx, id, ins);
    if (ins.extra.size() != 8 || (ins.nresults != 2 && ins.nresults != 10))
        return ctx.fail(Reason::unsupported_form, ins, "Op::RayQuery invalid operand or result count");

    // sub == 3: native TLAS presence check (replaces guest TLAS+0x30 rootNodePtr empty-check without reading guest
    // Xbox BVH bytes). Returns (tlas_lookup(tlas_va) != 0 ? 1u : (imm & 1 ? 0xffffffffu : 0u), 0u).
    if (ins.sub == 3) {
        if (ins.nresults != 2)
            return ctx.fail(Reason::unsupported_form, ins, "Op::RayQuery TLAS presence check requires nresults=2");
        uint32_t as_addr = 0;
        if (!ctx.ir.compute_shell) {
            as_addr = resolve_tlas_addr(ctx, ins.block, ins.args[1], ins.args[2], /*can_cache=*/true);
        } else {
            const uint32_t lookup_fn = build_tlas_lookup_helper(ctx);
            const uint32_t tlas_slot = ctx.addr48_sign_ext(ctx.val(ins.args[1]), ctx.val(ins.args[2]));
            as_addr = ctx.m.op(spv::OpFunctionCall, ctx.t_u64, {lookup_fn, tlas_slot});
        }
        const uint32_t has_as = ctx.m.op(spv::OpINotEqual, ctx.t_bool, {as_addr, ctx.c64(0)});
        const uint32_t invalid_val = (ins.imm & 1u) ? ctx.c32(0xffffffffu) : ctx.c32(0u);
        const uint32_t valid_u32 = ctx.m.op(spv::OpSelect, ctx.t_u32, {has_as, ctx.c32(1u), invalid_val});
        ctx.set_tuple(id, {valid_u32, ctx.c32(0u)});
        return true;
    }

    const bool full = (ins.nresults == 10);
    if (full && ins.sub != 0)
        return ctx.fail(Reason::unsupported_form, ins, "Op::RayQuery face-filtered helper only supports nresults=2");
    const bool confirm_non_opaque = (ins.imm & 0x80000000ull) != 0;
    const bool pre_resolve = !ctx.ir.compute_shell && is_tlas_va_uniform(ctx, ins.args[1], ins.args[2]);
    const uint32_t fn = full           ? build_ray_query_full_helper(ctx, confirm_non_opaque, pre_resolve)
                        : ins.sub == 1 ? build_ray_query_face_helper(ctx, true, pre_resolve)
                        : ins.sub == 2 ? build_ray_query_face_helper(ctx, false, pre_resolve)
                                       : build_ray_query_helper(ctx, confirm_non_opaque, pre_resolve);
    const uint32_t ret_ty = full ? get_or_declare_res10_type(ctx) : ctx.m.t_vec(ctx.t_u32, 2);

    const uint32_t eb = ctx.val(ins.args[0]);
    const auto [rflags, mask] = triangle_ray_flags(ctx, ins);

    uint32_t tlas_arg = 0;
    if (pre_resolve) {
        tlas_arg = resolve_tlas_addr(ctx, ins.block, ins.args[1], ins.args[2], /*can_cache=*/true);
    } else {
        tlas_arg = ctx.addr48_sign_ext(ctx.val(ins.args[1]), ctx.val(ins.args[2]));
    }

    const uint32_t ox = ctx.val(ins.extra[0]);
    const uint32_t oy = ctx.val(ins.extra[1]);
    const uint32_t oz = ctx.val(ins.extra[2]);
    const uint32_t dx = ctx.val(ins.extra[3]);
    const uint32_t dy = ctx.val(ins.extra[4]);
    const uint32_t dz = ctx.val(ins.extra[5]);
    const uint32_t tmin = ctx.val(ins.extra[6]);
    const uint32_t tmax = ctx.val(ins.extra[7]);
    const uint32_t tmax_bits = ctx.bitcast(ctx.t_u32, tmax);

    const uint32_t c0 = ctx.c32(0), c_0xff = ctx.c32(0xffu);
    const uint32_t miss_defs[10] = {c0, tmax_bits, c0, c0, c_0xff, c0, c0, c0, c0, c0};
    std::vector<uint32_t> elems(ins.nresults, 0);

    auto call_rq_helper = [&]() -> uint32_t {
        if (ctx.opts.reuse_ray_query) {
            constexpr uint32_t kHelperPoolSlot = 0xfeu;
            const uint32_t pooled_rq = get_or_declare_rq_var(ctx, kHelperPoolSlot);
            return ctx.m.op(spv::OpFunctionCall, ret_ty,
                            {fn, tlas_arg, ox, oy, oz, dx, dy, dz, tmin, tmax, rflags, mask, pooled_rq});
        }
        return ctx.m.op(spv::OpFunctionCall, ret_ty, {fn, tlas_arg, ox, oy, oz, dx, dy, dz, tmin, tmax, rflags, mask});
    };

    bool const_true = false;
    if (ctx.ir.is_const_bool(ins.args[0], const_true) && const_true) {
        const uint32_t r = call_rq_helper();
        for (uint32_t k = 0; k < ins.nresults; ++k)
            elems[k] = ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {r, k});
    } else {
        const uint32_t then_lbl = ctx.m.id(), else_lbl = ctx.m.id(), merge_lbl = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {merge_lbl, 0});
        ctx.m.op0(spv::OpBranchConditional, {eb, then_lbl, else_lbl});

        ctx.m.label(then_lbl);
        const uint32_t r = call_rq_helper();
        std::vector<uint32_t> th(ins.nresults, 0);
        for (uint32_t k = 0; k < ins.nresults; ++k)
            th[k] = ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {r, k});
        ctx.m.op0(spv::OpBranch, {merge_lbl});

        ctx.m.label(else_lbl);
        ctx.m.op0(spv::OpBranch, {merge_lbl});

        ctx.m.label(merge_lbl);
        for (uint32_t k = 0; k < ins.nresults; ++k)
            elems[k] = ctx.m.op(spv::OpPhi, ctx.t_u32, {th[k], then_lbl, miss_defs[k], else_lbl});
    }

    ctx.set_tuple(id, elems);
    return true;
}

} // namespace xlat::ir
