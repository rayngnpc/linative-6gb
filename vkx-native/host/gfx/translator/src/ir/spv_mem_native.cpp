// Native buffer descriptor heap planning, entry descriptor guards, and buffer metadata recipes for spv_mem.
#include "spv_mem_impl.h"

#include "../emit.h"
#include "shell.h"

#include <algorithm>
#include <tuple>
#include <unordered_set>

namespace xlat::ir::mem {

// Natural loop depth per block from ctx.g.back.
std::vector<uint32_t> compute_loop_depths(const SpvEmitCtx& ctx) {
    return ctx.g.loop_depths(ctx.ir.blocks.size());
}

// Compute GFX10 T# numeric class (0=float, 1=sint, 2=uint) from word 1 bits 28:20 (matches spv_image.h format_class).
uint32_t emit_img_format_class(Mem& s, uint32_t word1) {
    const uint32_t fmt = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, word1, s.c(20)), s.c(0x1ff));
    const uint32_t b = s.bin_op(spv::OpShiftRightLogical, fmt, s.c(6));
    const uint32_t sh = s.u64(s.bin_op(spv::OpBitwiseAnd, fmt, s.c(63)));
    auto sel64 = [&](uint32_t cond, uint32_t a, uint32_t d) { return s.m.op(spv::OpSelect, s.t_u64, {cond, a, d}); };
    uint32_t um2 = sel64(s.eq(b, s.c(4)), s.c64(kGfx10UintMask[4] << 1), s.c64(0));
    um2 = sel64(s.eq(b, s.c(2)), s.c64(kGfx10UintMask[2] << 1), um2);
    um2 = sel64(s.eq(b, s.c(1)), s.c64(kGfx10UintMask[1] << 1), um2);
    um2 = sel64(s.eq(b, s.c(0)), s.c64(kGfx10UintMask[0] << 1), um2);
    const uint32_t t = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpShiftRightLogical, um2, sh, s.t_u64)});
    const uint32_t is_u = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, t, s.c(2)), s.c(0));
    const uint32_t is_s = s.lor(s.land(s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, t, s.c(1)), s.c(0)),
                                       s.cmp(spv::OpULessThan, b, s.c(2))),
                                s.eq(fmt, s.c(291)));
    return s.sel(is_u, s.c(2), s.sel(is_s, s.c(1), s.c(0)));
}

// Entry-hoisted descriptor guards and native buffer witness planning.

uint32_t witness_table_block(Mem& s) {
    const std::vector<uint32_t> key = Mem::encode("xlat.mem.witness_tbl");
    if (const uint32_t v = s.find_named(key))
        return v;
    const uint32_t t_v4 = s.m.id(), t_entry = s.m.id(), t_entries = s.m.id(), t_tbl = s.m.id();
    spv::Module::put(s.m.globals, spv::OpTypeArray, {t_v4, s.t_u32, s.c(4)});
    s.m.decorate(t_v4, spv::DecArrayStride, {4});
    spv::Module::put(s.m.globals, spv::OpTypeStruct, {t_entry, t_v4, s.t_u32, s.t_u32, s.t_u32, s.t_u32});
    s.m.member_decorate(t_entry, 0, spv::DecOffset, {0});
    s.m.member_decorate(t_entry, 1, spv::DecOffset, {16});
    s.m.member_decorate(t_entry, 2, spv::DecOffset, {20});
    s.m.member_decorate(t_entry, 3, spv::DecOffset, {24});
    s.m.member_decorate(t_entry, 4, spv::DecOffset, {28});
    spv::Module::put(s.m.globals, spv::OpTypeArray,
                     {t_entries, t_entry, s.c(native_buf::kNativeBufferWitnessMaxEntries)});
    s.m.decorate(t_entries, spv::DecArrayStride, {32});
    spv::Module::put(s.m.globals, spv::OpTypeStruct,
                     {t_tbl, s.t_u32, s.t_u32, s.t_u32, s.t_u32, s.t_u32, s.t_u32, s.t_u32, s.t_u32, t_entries});
    s.m.decorate(t_tbl, spv::DecBlock);
    const uint32_t offs[9] = {0, 4, 8, 12, 16, 20, 24, 28, native_buf::kNativeBufferWitnessHeaderBytes};
    for (uint32_t k = 0; k < 9; k++) {
        s.m.member_decorate(t_tbl, k, spv::DecOffset, {offs[k]});
        s.m.member_decorate(t_tbl, k, spv::DecNonWritable);
    }
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::Uniform, t_tbl), spv::Uniform);
    s.m.decorate(v, spv::DecDescriptorSet, {native_buf::kNativeBufferSet});
    s.m.decorate(v, spv::DecBinding, {native_buf::kNativeBufferWitnessTableBinding});
    s.x.interface.push_back(v);
    s.put_name(v, key);
    return v;
}

uint32_t witness_find_helper(Mem& s) {
    const uint32_t t_v2u = s.m.t_vec(s.t_u32, 2);
    const uint32_t u = s.t_u32;
    return s.helper("xlat.mem.witness_find", t_v2u, {u, u, u, u, u}, [&](const uint32_t* p) {
        const uint32_t tbl = witness_table_block(s);
        const uint32_t pu32 = s.m.t_ptr(spv::Uniform, u);
        const uint32_t z = s.c(0);
        const uint32_t zero2 = s.m.intern(spv::OpConstantComposite, {t_v2u, z, z}, true);
        const uint32_t raw_cnt = s.m.op(spv::OpLoad, u, {s.m.op(spv::OpAccessChain, pu32, {tbl, s.c(0)})});
        const uint32_t cnt = s.glsl(GLSL_UMin, u, {raw_cnt, s.c(native_buf::kNativeBufferWitnessMaxEntries)});
        const uint32_t ssbo_cap = s.m.op(spv::OpLoad, u, {s.m.op(spv::OpAccessChain, pu32, {tbl, s.c(2)})});
        const uint32_t utex_cap = s.m.op(spv::OpLoad, u, {s.m.op(spv::OpAccessChain, pu32, {tbl, s.c(3)})});
        const uint32_t stex_cap = s.m.op(spv::OpLoad, u, {s.m.op(spv::OpAccessChain, pu32, {tbl, s.c(4)})});
        const uint32_t cap =
            s.sel(s.cmp(spv::OpULessThanEqual, p[4], s.c(2)), ssbo_cap, s.sel(s.eq(p[4], s.c(3)), utex_cap, stex_cap));
        const uint32_t entry_blk = s.new_block();
        const uint32_t hdr = s.m.id(), body = s.m.id(), cont = s.m.id(), after = s.m.id();
        const uint32_t i_phi = s.m.id(), res_phi = s.m.id(), done_phi = s.m.id();
        const uint32_t i_next = s.m.id(), res_next = s.m.id(), done_next = s.m.id();
        s.m.op0(spv::OpBranch, {hdr});
        s.m.label(hdr);
        spv::Module::put(s.m.code, spv::OpPhi, {u, i_phi, z, entry_blk, i_next, cont});
        spv::Module::put(s.m.code, spv::OpPhi, {t_v2u, res_phi, zero2, entry_blk, res_next, cont});
        spv::Module::put(s.m.code, spv::OpPhi, {s.t_bool, done_phi, s.x.cbool(false), entry_blk, done_next, cont});
        const uint32_t more = s.land(s.lnot(done_phi), s.cmp(spv::OpULessThan, i_phi, cnt));
        s.m.op0(spv::OpLoopMerge, {after, cont, spv::LoopCtrlDontUnroll});
        s.m.op0(spv::OpBranchConditional, {more, body, after});
        s.m.label(body);
        auto load_u = [&](std::initializer_list<uint32_t> idx) {
            return s.m.op(spv::OpLoad, u, {s.m.op(spv::OpAccessChain, pu32, idx)});
        };
        const uint32_t eslot = load_u({tbl, s.c(8), i_phi, s.c(1)});
        const uint32_t eflags = load_u({tbl, s.c(8), i_phi, s.c(2)});
        const uint32_t eelem = load_u({tbl, s.c(8), i_phi, s.c(4)});
        const uint32_t ev0 = load_u({tbl, s.c(8), i_phi, s.c(0), s.c(0)});
        const uint32_t ev1 = load_u({tbl, s.c(8), i_phi, s.c(0), s.c(1)});
        const uint32_t ev2 = load_u({tbl, s.c(8), i_phi, s.c(0), s.c(2)});
        const uint32_t ev3 = load_u({tbl, s.c(8), i_phi, s.c(0), s.c(3)});
        uint32_t hit = s.land(s.cmp(spv::OpINotEqual, eslot, z), s.cmp(spv::OpULessThan, eslot, cap));
        hit = s.land(hit, s.eq(s.bin_op(spv::OpBitwiseAnd, eflags, s.c(native_buf::kWitnessKindMask)), p[4]));
        hit = s.land(hit, s.land(s.eq(ev0, p[0]), s.eq(ev1, p[1])));
        hit = s.land(hit, s.land(s.eq(ev2, p[2]), s.eq(ev3, p[3])));
        const uint32_t cand = s.m.op(spv::OpCompositeConstruct, t_v2u, {eslot, eelem});
        spv::Module::put(s.m.code, spv::OpSelect, {t_v2u, res_next, hit, cand, res_phi});
        spv::Module::put(s.m.code, spv::OpCopyObject, {s.t_bool, done_next, hit});
        s.m.op0(spv::OpBranch, {cont});
        s.m.label(cont);
        spv::Module::put(s.m.code, spv::OpIAdd, {u, i_next, i_phi, s.c(1)});
        s.m.op0(spv::OpBranch, {hdr});
        s.m.label(after);
        return res_phi;
    });
}

uint32_t native_texel_var(Mem& s, bool storage, uint32_t cls, bool for_read, bool for_write) {
    static const char* kNames[2][3] = {
        {"xlat.mem.utexel_f", "xlat.mem.utexel_i", "xlat.mem.utexel_u"},
        {"xlat.mem.stexel_f", "xlat.mem.stexel_i", "xlat.mem.stexel_u"},
    };
    const std::vector<uint32_t> key = Mem::encode(kNames[storage ? 1 : 0][cls]);
    if (storage) {
        s.m.capability(spv::CapImageBuffer);
        if (for_read)
            s.m.capability(spv::CapStorageImageReadWithoutFormat);
        if (for_write)
            s.m.capability(spv::CapStorageImageWriteWithoutFormat);
        s.m.capability(spv::CapStorageTexelBufferArrayDynamicIndexing);
        s.m.capability(spv::CapStorageTexelBufferArrayNonUniformIndexing);
        s.x.require_feature(feat_storage_texel_dynamic);
        s.x.require_feature(feat_storage_texel_nonuniform);
    } else {
        s.m.capability(spv::CapSampledBuffer);
        s.m.capability(spv::CapUniformTexelBufferArrayDynamicIndexing);
        s.m.capability(spv::CapUniformTexelBufferArrayNonUniformIndexing);
        s.x.require_feature(feat_uniform_texel_dynamic);
        s.x.require_feature(feat_uniform_texel_nonuniform);
    }
    s.m.capability(spv::CapShaderNonUniform);
    s.m.capability(spv::CapRuntimeDescriptorArray);
    s.x.require_feature(feat_runtime_descriptor_array);
    s.x.require_feature(feat_robust_buffer_access2);
    s.x.require_feature(feat_null_descriptor);
    if (const uint32_t v = s.find_named(key))
        return v;
    const uint32_t elem_ty = cls == 0 ? s.t_f32 : cls == 1 ? s.x.t_i32 : s.t_u32;
    const uint32_t img_ty = s.m.intern(spv::OpTypeImage, {elem_ty, spv::DimBuffer, 0, 0, 0, storage ? 2u : 1u, 0});
    const uint32_t rta = s.m.intern(spv::OpTypeRuntimeArray, {img_ty});
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::UniformConstant, rta), spv::UniformConstant);
    s.m.decorate(v, spv::DecDescriptorSet, {native_buf::kNativeBufferSet});
    s.m.decorate(
        v, spv::DecBinding,
        {storage ? native_buf::kNativeStorageTexelBufferBinding : native_buf::kNativeUniformTexelBufferBinding});
    s.x.interface.push_back(v);
    s.put_name(v, key);
    return v;
}

// The module's descriptor plan (desc_plan.h): lower_buf.cpp's where it lowered the module (made while the accesses
// were still what the planners read), else made here, once an emission, where the body is about to be written.
const DescPlan& desc_plan_of(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth) {
    if (ctx.ir.low_desc_plan)
        return *ctx.ir.low_desc_plan;
    if (!ctx.desc_plan) {
        std::vector<RootBufferMetaFact> scratch;
        DescPlanInput in{ctx.ir, loop_depth};
        in.direct_addresses = ctx.opts.direct_addresses;
        in.aligned_wide_loads = ctx.opts.aligned_wide_loads;
        in.facts = active_root_buffer_meta(ctx, scratch);
        in.readable = [&](const RootWord& rw) { return root_word_materialized(ctx, rw); };
        in.auto_cbv_ubo = ctx.opts.auto_cbv_ubo;
        in.auto_buf_ssbo = ctx.opts.auto_buf_ssbo;
        in.has_buffer_profile = ctx.opts.has_buffer_profile;
        in.cbv_ubo_slots = ctx.opts.cbv_ubo_slots;
        in.buf_ssbo_slots = ctx.opts.buf_ssbo_slots;
        in.caps = ctx.opts.native_buffer_caps;
        in.native_witness = ctx.writer_cache.count(kShellPushWitnessKey) != 0;
        ctx.desc_plan = std::make_shared<const DescPlan>(make_desc_plan(in));
    }
    return *ctx.desc_plan;
}

void plan_cbv_ubo_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth) {
    for (const CbvUboPlan& p : desc_plan_of(ctx, loop_depth).cbv)
        ctx.desc.cbv_ubo_slots.push_back(p.slot);
}

uint32_t cbv_ubo_var(Mem& s, uint32_t binding_slot, uint32_t declared_bytes) {
    const std::string name = "xlat.mem.cbv" + std::to_string(binding_slot);
    const std::vector<uint32_t> key = Mem::encode(name.c_str());
    if (const uint32_t v = s.find_named(key))
        return v;
    // Host rounds 16B-aligned CBV VAs down to kCbvUboBaseAlignBytes (256 B, satisfying every GPU's
    // minUniformBufferOffsetAlignment <= 256, including RTX 5080's 64 B) and shaders add the uniform dword bias
    // `(w0 >> 2) & kCbvUboBiasMask` (max +240 B). Pad the Uniform block array by +kCbvUboMaxDeltaBytes whenever
    // `declared_bytes + kCbvUboMaxDeltaBytes <= kCbvUboMaxBytes` so every biased access stays in-bounds while
    // `CbvUboSlot::declared_bytes` preserves the exact guest byte span for runtime extent/OOB checks.
    const uint32_t padded_bytes = (declared_bytes <= native_buf::kCbvUboMaxBytes - native_buf::kCbvUboMaxDeltaBytes)
                                      ? (declared_bytes + native_buf::kCbvUboMaxDeltaBytes)
                                      : declared_bytes;
    const uint32_t arr = s.m.id(), st = s.m.id();
    const uint32_t n_vecs = std::max(1u, (padded_bytes + 15u) >> 4);
    spv::Module::put(s.m.globals, spv::OpTypeArray, {arr, s.m.t_vec(s.t_u32, 4), s.c(n_vecs)});
    s.m.decorate(arr, spv::DecArrayStride, {16});
    spv::Module::put(s.m.globals, spv::OpTypeStruct, {st, arr});
    s.m.decorate(st, spv::DecBlock);
    s.m.member_decorate(st, 0, spv::DecOffset, {0});
    s.m.member_decorate(st, 0, spv::DecNonWritable);
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::Uniform, st), spv::Uniform);
    s.m.decorate(v, spv::DecDescriptorSet, {native_buf::kNativeBufferSet});
    s.m.decorate(v, spv::DecBinding, {native_buf::kCbvUboBaseBinding + binding_slot});
    s.x.interface.push_back(v);
    s.x.require_feature(feat_robust_buffer_access2);
    s.put_name(v, key);
    return v;
}

void plan_buf_ssbo_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth) {
    for (const BufSsboPlan& p : desc_plan_of(ctx, loop_depth).ssbo)
        ctx.desc.buf_ssbo_slots.push_back(p.slot);
}

uint32_t buf_ssbo_var(Mem& s, uint32_t binding_slot, bool writable) {
    const std::string name = "xlat.mem.ssbo" + std::to_string(binding_slot);
    const std::vector<uint32_t> key = Mem::encode(name.c_str());
    if (const uint32_t v = s.find_named(key))
        return v;
    const uint32_t arr = s.m.id(), st = s.m.id();
    spv::Module::put(s.m.globals, spv::OpTypeRuntimeArray, {arr, s.t_u32});
    s.m.decorate(arr, spv::DecArrayStride, {4});
    spv::Module::put(s.m.globals, spv::OpTypeStruct, {st, arr});
    s.m.decorate(st, spv::DecBlock);
    s.m.member_decorate(st, 0, spv::DecOffset, {0});
    if (!writable)
        s.m.member_decorate(st, 0, spv::DecNonWritable);
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::StorageBuffer, st), spv::StorageBuffer);
    s.m.decorate(v, spv::DecDescriptorSet, {native_buf::kNativeBufferSet});
    s.m.decorate(v, spv::DecBinding, {native_buf::kBufSsboBaseBinding + binding_slot});
    s.x.interface.push_back(v);
    s.x.require_feature(feat_robust_buffer_access2);
    s.put_name(v, key);
    return v;
}

uint32_t ssbo_resolved_base_align(Mem& s, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir,
                                  uint32_t known_w0_align) {
    uint32_t align = known_w0_align;
    if (align == 0u) {
        align = known_bits(s.ir, w0_ir).align_bytes();
        if (has_active_root_buffer_meta(s.x)) {
            const ResolvedBufMeta bm = resolve_buf_meta_for_words(s.x, w0_ir, w1_ir, w2_ir, w3_ir);
            if (bm.has_base_align && bm.base_align > align)
                align = bm.base_align;
        }
    }
    return align;
}

uint32_t ssbo_base_dw_delta(Mem& s, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir, uint32_t w0_id,
                            uint32_t known_w0_align) {
    const uint32_t align = ssbo_resolved_base_align(s, w0_ir, w1_ir, w2_ir, w3_ir, known_w0_align);
    if (align >= native_buf::kBufSsboBaseAlign)
        return 0u;
    uint32_t delta = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w0_id, s.c(2)), s.c(3));
    if (!s.ir.compute_shell && !s.x.is_quad_model && s.x.wave_mode != WaveMode::Independent && w0_ir &&
        w0_ir < s.ir.insts.size() && s.ir.insts[w0_ir].scope >= Scope::Subgroup) {
        s.m.capability(spv::CapGroupNonUniform);
        s.m.capability(spv::CapGroupNonUniformBallot);
        delta = s.m.op(spv::OpGroupNonUniformBroadcastFirst, s.t_u32, {s.c(spv::ScopeSubgroup), delta});
    }
    return delta;
}

uint32_t buf_ssbo_load_u32(Mem& s, uint32_t var, uint32_t idx) {
    const uint32_t p = s.m.op(spv::OpAccessChain, s.m.t_ptr(spv::StorageBuffer, s.t_u32), {var, s.c(0), idx});
    if (s.x.vulkan_memory_model)
        return s.m.op(spv::OpLoad, s.t_u32, {p, spv::MemNonPrivatePointer});
    return s.m.op(spv::OpLoad, s.t_u32, {p});
}

void buf_ssbo_store_u32(Mem& s, uint32_t var, uint32_t idx, uint32_t val) {
    const uint32_t p = s.m.op(spv::OpAccessChain, s.m.t_ptr(spv::StorageBuffer, s.t_u32), {var, s.c(0), idx});
    if (s.x.vulkan_memory_model)
        s.m.op0(spv::OpStore, {p, val, spv::MemNonPrivatePointer});
    else
        s.m.op0(spv::OpStore, {p, val});
}

// A pointer to a vector of `n` dwords at dword index `idx` of the binding's block (SPV_NV_raw_access_chains). The
// chain is byte-addressed: Stride 0, the byte offset in Offset. A non-zero Stride would have to hold the whole pointee
// ("If Stride is not zero, Offset plus the size of the pointee type must be less than or equal to Stride"), which a
// dword stride cannot. Each component is bounds-checked on its own (RobustnessPerComponentNV), or whole-vector
// (RobustnessPerElementNV) when the caller proved either all n dwords are in-bounds or all are OOB.
static uint32_t buf_ssbo_vec_ptr(Mem& s, uint32_t var, uint32_t idx, uint32_t t_vec, uint32_t stride_bytes = 0,
                                 bool per_elem = false) {
    s.m.capability(spv::CapRawAccessChainsNV);
    s.m.extension("SPV_NV_raw_access_chains");
    if (per_elem && stride_bytes == 16u) {
        const uint32_t elem_idx = s.bin_op(spv::OpShiftRightLogical, idx, s.c(2));
        return s.m.op(spv::OpRawAccessChainNV, s.m.t_ptr(spv::StorageBuffer, t_vec),
                      {var, s.c(16), elem_idx, s.c(0), spv::RawAccessChainRobustnessPerElementNV});
    }
    if (per_elem && stride_bytes == 8u) {
        const uint32_t elem_idx = s.bin_op(spv::OpShiftRightLogical, idx, s.c(1));
        return s.m.op(spv::OpRawAccessChainNV, s.m.t_ptr(spv::StorageBuffer, t_vec),
                      {var, s.c(8), elem_idx, s.c(0), spv::RawAccessChainRobustnessPerElementNV});
    }
    const uint32_t byte_off = s.bin_op(spv::OpShiftLeftLogical, idx, s.c(2));
    // SPV_NV_raw_access_chains: a robust chain with zero stride must check per component.
    return s.m.op(spv::OpRawAccessChainNV, s.m.t_ptr(spv::StorageBuffer, t_vec),
                  {var, s.c(0), s.c(0), byte_off, spv::RawAccessChainRobustnessPerComponentNV});
}

// The validated scalar extent covers every component and the biased byte offset fits in a dword.
// RawAccessChain with no robustness operand lets the driver use that proof for the whole access.
void buf_ssbo_load_in_bounds(Mem& s, uint32_t var, uint32_t idx, int n, uint32_t* out, uint32_t align) {
    s.m.capability(spv::CapRawAccessChainsNV);
    s.m.extension("SPV_NV_raw_access_chains");
    const uint32_t type = n == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t byte_off = s.bin_op(spv::OpShiftLeftLogical, idx, s.c(2));
    const uint32_t ptr =
        s.m.op(spv::OpRawAccessChainNV, s.m.t_ptr(spv::StorageBuffer, type), {var, s.c(0), s.c(0), byte_off});
    const uint32_t mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    const uint32_t v = s.m.op(spv::OpLoad, type, {ptr, mask, align});
    for (int k = 0; k < n; k++)
        out[k] = n == 1 ? v : s.m.op(spv::OpCompositeExtract, s.t_u32, {v, uint32_t(k)});
}

void buf_ssbo_load_vec(Mem& s, uint32_t var, uint32_t idx, int n, uint32_t* out, uint32_t align, bool per_elem) {
    const uint32_t mem_mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    if (n == 4 && align == 8u) {
        // Two 64-bit aligned loads (LDG.E.64 x2) instead of four scalar LDG.E.
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        for (int q = 0; q < 2; q++) {
            const uint32_t iq = q ? s.bin_op(spv::OpIAdd, idx, s.c(2)) : idx;
            const uint32_t v2 =
                s.m.op(spv::OpLoad, t_v2, {buf_ssbo_vec_ptr(s, var, iq, t_v2, 8u, per_elem), mem_mask, 8u});
            out[2 * q] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 0});
            out[2 * q + 1] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 1});
        }
        return;
    }
    if (n == 3 && align >= 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        const uint32_t v2 =
            s.m.op(spv::OpLoad, t_v2, {buf_ssbo_vec_ptr(s, var, idx, t_v2, 8u, per_elem), mem_mask, 8u});
        out[0] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 0});
        out[1] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 1});
        out[2] = buf_ssbo_load_u32(s, var, s.bin_op(spv::OpIAdd, idx, s.c(2)));
        return;
    }
    const uint32_t ca = n == 4 && align >= 16u ? 16u : (n == 2 && align >= 8u ? 8u : 4u);
    const uint32_t t_vec = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t vec = s.m.op(spv::OpLoad, t_vec, {buf_ssbo_vec_ptr(s, var, idx, t_vec, ca, per_elem), mem_mask, ca});
    for (int k = 0; k < n; k++)
        out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {vec, uint32_t(k)});
}

void buf_ssbo_store_vec(Mem& s, uint32_t var, uint32_t idx, int n, const uint32_t* vals, uint32_t align,
                        bool per_elem) {
    const uint32_t mem_mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    if (n == 4 && align == 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        for (int q = 0; q < 2; q++) {
            const uint32_t iq = q ? s.bin_op(spv::OpIAdd, idx, s.c(2)) : idx;
            const uint32_t v2 = s.m.op(spv::OpCompositeConstruct, t_v2, {vals[2 * q], vals[2 * q + 1]});
            s.m.op0(spv::OpStore, {buf_ssbo_vec_ptr(s, var, iq, t_v2, 8u, per_elem), v2, mem_mask, 8u});
        }
        return;
    }
    if (n == 3 && align >= 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        const uint32_t v2 = s.m.op(spv::OpCompositeConstruct, t_v2, {vals[0], vals[1]});
        s.m.op0(spv::OpStore, {buf_ssbo_vec_ptr(s, var, idx, t_v2, 8u, per_elem), v2, mem_mask, 8u});
        buf_ssbo_store_u32(s, var, s.bin_op(spv::OpIAdd, idx, s.c(2)), vals[2]);
        return;
    }
    const uint32_t ca = n == 4 && align >= 16u ? 16u : (n == 2 && align >= 8u ? 8u : 4u);
    const uint32_t t_vec = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t vec = s.m.op(spv::OpCompositeConstruct, t_vec, vals, size_t(n));
    s.m.op0(spv::OpStore, {buf_ssbo_vec_ptr(s, var, idx, t_vec, ca, per_elem && ca >= 8u), vec, mem_mask, ca});
}

// Structured SSBO access via OpRawAccessChainNV(var, Stride, Index, Offset, RobustnessPerElementNV):
// Shares ONE element address (Index * Stride) and ONE per-element bounds check across every field loaded/stored
// from the same structured record, using Blackwell immediate [Rbase + UR + Offset] addressing.
static uint32_t buf_ssbo_struct_ptr(Mem& s, uint32_t var, uint32_t stride_bytes, uint32_t elem_idx, uint32_t byte_off,
                                    uint32_t t_val) {
    s.m.capability(spv::CapRawAccessChainsNV);
    s.m.extension("SPV_NV_raw_access_chains");
    return s.m.op(spv::OpRawAccessChainNV, s.m.t_ptr(spv::StorageBuffer, t_val),
                  {var, s.c(stride_bytes), elem_idx, s.c(byte_off), spv::RawAccessChainRobustnessPerElementNV});
}

void buf_ssbo_load_struct(Mem& s, uint32_t var, uint32_t stride_bytes, uint32_t elem_idx, uint32_t byte_off, int n,
                          uint32_t* out, uint32_t align) {
    const uint32_t mem_mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    if (n == 1) {
        out[0] = s.m.op(spv::OpLoad, s.t_u32,
                        {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, s.t_u32), mem_mask, 4u});
        return;
    }
    if (n == 4 && align == 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        for (int q = 0; q < 2; q++) {
            const uint32_t v2 = s.m.op(
                spv::OpLoad, t_v2,
                {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off + 8u * uint32_t(q), t_v2), mem_mask, 8u});
            out[2 * q] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 0});
            out[2 * q + 1] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 1});
        }
        return;
    }
    if (n == 3 && align >= 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        const uint32_t v2 = s.m.op(spv::OpLoad, t_v2,
                                   {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, t_v2), mem_mask, 8u});
        out[0] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 0});
        out[1] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, 1});
        out[2] = s.m.op(spv::OpLoad, s.t_u32,
                        {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off + 8u, s.t_u32), mem_mask, 4u});
        return;
    }
    const uint32_t ca = n == 4 && align >= 16u ? 16u : (n == 2 && align >= 8u ? 8u : 4u);
    const uint32_t t_vec = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t vec = s.m.op(spv::OpLoad, t_vec,
                                {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, t_vec), mem_mask, ca});
    for (int k = 0; k < n; k++)
        out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {vec, uint32_t(k)});
}

void buf_ssbo_store_struct(Mem& s, uint32_t var, uint32_t stride_bytes, uint32_t elem_idx, uint32_t byte_off, int n,
                           const uint32_t* vals, uint32_t align) {
    const uint32_t mem_mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
    if (n == 1) {
        s.m.op0(spv::OpStore,
                {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, s.t_u32), vals[0], mem_mask, 4u});
        return;
    }
    if (n == 4 && align == 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        for (int q = 0; q < 2; q++) {
            const uint32_t v2 = s.m.op(spv::OpCompositeConstruct, t_v2, {vals[2 * q], vals[2 * q + 1]});
            s.m.op0(spv::OpStore,
                    {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off + 8u * uint32_t(q), t_v2), v2,
                     mem_mask, 8u});
        }
        return;
    }
    if (n == 3 && align >= 8u) {
        const uint32_t t_v2 = s.m.t_vec(s.t_u32, 2);
        const uint32_t v2 = s.m.op(spv::OpCompositeConstruct, t_v2, {vals[0], vals[1]});
        s.m.op0(spv::OpStore, {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, t_v2), v2, mem_mask, 8u});
        s.m.op0(spv::OpStore,
                {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off + 8u, s.t_u32), vals[2], mem_mask, 4u});
        return;
    }
    const uint32_t ca = n == 4 && align >= 16u ? 16u : (n == 2 && align >= 8u ? 8u : 4u);
    const uint32_t t_vec = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t vec = s.m.op(spv::OpCompositeConstruct, t_vec, vals, size_t(n));
    s.m.op0(spv::OpStore, {buf_ssbo_struct_ptr(s, var, stride_bytes, elem_idx, byte_off, t_vec), vec, mem_mask, ca});
}

// The host's witness table searched for a descriptor's words as a view of `kind`: the binding's index (0: none),
// its element count, and whether one was named.
static NativeBufferWitness witness_find(Mem& s, native_buf::ViewKind kind, uint32_t w0, uint32_t w1, uint32_t w2,
                                        uint32_t w3) {
    NativeBufferWitness w{};
    const uint32_t pair = s.call(s.m.t_vec(s.t_u32, 2), witness_find_helper(s), {w0, w1, w2, w3, s.c(uint32_t(kind))});
    w.slot = s.m.op(spv::OpCompositeExtract, s.t_u32, {pair, 0});
    w.elem_count = s.m.op(spv::OpCompositeExtract, s.t_u32, {pair, 1});
    w.ok = s.cmp(spv::OpINotEqual, w.slot, s.c(0));
    w.want_kind = kind;
    return w;
}

// ... as a storage block, with what its accesses ask of the descriptor's shape: the stride, whether it is raw bytes
// (stride 0, bounds mode 3) and whether whole records (a stride that is a multiple of 4, bounds mode 0). For the
// lookup's Low form too (LowWitness).
NativeBufferWitness storage_witness(Mem& s, native_buf::ViewKind kind, uint32_t w0, uint32_t w1, uint32_t w2,
                                    uint32_t w3) {
    NativeBufferWitness w = witness_find(s, kind, w0, w1, w2, w3);
    const uint32_t z = s.c(0);
    w.stride = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w1, s.c(16)), s.c(0x3fff));
    const uint32_t mode = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w3, s.c(28)), s.c(3));
    w.is_raw_m3 = s.land(s.eq(w.stride, z), s.eq(mode, s.c(3)));
    w.is_struct_m0 = s.land(s.cmp(spv::OpINotEqual, w.stride, z),
                            s.land(s.eq(s.bin_op(spv::OpBitwiseAnd, w.stride, s.c(3)), z), s.eq(mode, z)));
    return w;
}

// ... as a texel buffer: the numeric class of its format (0 float, 1 signed, 2 unsigned / raw 4-component f32,
// 3 raw 1..3-component f32 needing 1.0f in missing W) and the four channels an element outside it reads (the
// descriptor's swizzle of 0 and 1). For the lookup's Low form too (LowWitness).
NativeBufferWitness texel_witness(Mem& s, native_buf::ViewKind kind, uint32_t w0, uint32_t w1, uint32_t w2,
                                  uint32_t w3) {
    NativeBufferWitness w = witness_find(s, kind, w0, w1, w2, w3);
    const uint32_t z = s.c(0);
    const uint32_t meta64 = s.fmt_meta(w3);
    const uint32_t fkind = s.meta_field(meta64, 52, 7);
    const uint32_t is_u = s.eq(fkind, s.c(FK_UINT));
    const uint32_t is_si = s.eq(fkind, s.c(FK_SINT));
    const uint32_t is_f = s.eq(fkind, s.c(FK_FLOAT));
    const uint32_t b0 = s.meta_field(meta64, 7, 63);
    const uint32_t ncomp = s.meta_field(meta64, 60, 7);
    const uint32_t is_f32_raw = s.land(is_f, s.eq(b0, s.c(32)));
    const uint32_t is_f32_partial = s.land(is_f32_raw, s.cmp(spv::OpULessThan, ncomp, s.c(4)));
    w.texel_cls = s.sel(is_f32_partial, s.c(3), s.sel(s.lor(is_u, is_f32_raw), s.c(2), s.sel(is_si, s.c(1), z)));
    const uint32_t one = s.sel(s.lor(is_u, is_si), s.c(1), s.c(0x3f800000u));
    uint32_t oob[4];
    for (uint32_t c = 0; c < 4; c++) {
        const uint32_t ds =
            s.bin_op(spv::OpBitwiseAnd, c ? s.bin_op(spv::OpShiftRightLogical, w3, s.c(3u * c)) : w3, s.c(7));
        oob[c] = s.sel(s.eq(ds, s.c(1)), one, z);
    }
    w.texel_oob_v4 = s.m.op(spv::OpCompositeConstruct, s.m.t_vec(s.t_u32, 4), {oob[0], oob[1], oob[2], oob[3]});
    return w;
}

// The descriptors the plan resolves through the host's witness table: each looked up once here, where the body
// begins, for the accesses through it.
void plan_native_buffer_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth) {
    const std::vector<NativeSlotPlan>& eligible = desc_plan_of(ctx, loop_depth).native;
    if (eligible.empty())
        return;
    if (!ctx.writer_cache.count(kShellPushWitnessKey)) { // the plan counted on a member the shell did not declare
        ctx.fail(Reason::unsupported_construct, IrInst{},
                 "native buffer slots planned for a shell without the witness member");
        return;
    }
    Mem s(ctx);
    witness_find_helper(s); // declared here, ahead of what the head of the body declares
    s.m.t_vec(s.t_u32, 4);  // (as the four-dword type and the constant 0 are: the modules' numbering rests on it)
    s.c(0);
    for (const NativeSlotPlan& g : eligible) {
        const native_buf::ViewKind kind =
            g.texel ? (g.need_rw ? native_buf::ViewKind::StorageTexelBuffer : native_buf::ViewKind::UniformTexelBuffer)
                    : (g.need_rw ? native_buf::ViewKind::StorageBufferReadWrite
                                 : native_buf::ViewKind::StorageBufferReadOnly);
        native_buf::DeclaredBufferSlot decl{};
        decl.table_slot = g.slot.table_slot;
        decl.want_kind = kind;
        decl.access_flags = uint16_t((g.has_read ? native_buf::kDeclaredBufferAccessRead : 0u) |
                                     (g.has_write ? native_buf::kDeclaredBufferAccessWrite : 0u));
        decl.byte_offset = g.slot.byte_offset;
        ctx.desc.declared_buffer_slots.push_back(decl);
    }
}

uint32_t native_ssbo_var(Mem& s, bool writable) {
    const std::vector<uint32_t> key = Mem::encode(writable ? "xlat.mem.ssbo_rw" : "xlat.mem.ssbo_ro");
    s.m.capability(spv::CapShaderNonUniform);
    s.m.capability(spv::CapRuntimeDescriptorArray);
    s.m.capability(spv::CapStorageBufferArrayNonUniformIndexing);
    s.x.require_feature(feat_runtime_descriptor_array);
    s.x.require_feature(feat_robust_buffer_access2);
    s.x.require_feature(feat_null_descriptor);
    s.x.require_feature(feat_storage_buffer_nonuniform);
    if (const uint32_t v = s.find_named(key))
        return v;
    const uint32_t rta_u32 = s.m.id(), st = s.m.id(), rta_st = s.m.id();
    spv::Module::put(s.m.globals, spv::OpTypeRuntimeArray, {rta_u32, s.t_u32});
    s.m.decorate(rta_u32, spv::DecArrayStride, {4});
    spv::Module::put(s.m.globals, spv::OpTypeStruct, {st, rta_u32});
    s.m.decorate(st, spv::DecBlock);
    s.m.member_decorate(st, 0, spv::DecOffset, {0});
    if (!writable)
        s.m.member_decorate(st, 0, spv::DecNonWritable);
    spv::Module::put(s.m.globals, spv::OpTypeRuntimeArray, {rta_st, st});
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::StorageBuffer, rta_st), spv::StorageBuffer);
    s.m.decorate(v, spv::DecDescriptorSet, {native_buf::kNativeBufferSet});
    s.m.decorate(v, spv::DecBinding, {native_buf::kNativeStorageBufferBinding});
    s.x.interface.push_back(v);
    s.put_name(v, key);
    return v;
}

uint32_t native_ssbo_load(Mem& s, uint32_t var, uint32_t slot, uint32_t dword_idx) {
    const uint32_t nu_slot = s.m.op(spv::OpCopyObject, s.t_u32, {slot});
    s.m.decorate(nu_slot, spv::DecNonUniform);
    const uint32_t p_u32 = s.m.t_ptr(spv::StorageBuffer, s.t_u32);
    const uint32_t ptr = s.m.op(spv::OpAccessChain, p_u32, {var, nu_slot, s.c(0), dword_idx});
    s.m.decorate(ptr, spv::DecNonUniform);
    if (s.x.vulkan_memory_model)
        return s.m.op(spv::OpLoad, s.t_u32, {ptr, spv::MemNonPrivatePointer});
    return s.m.op(spv::OpLoad, s.t_u32, {ptr});
}

void native_ssbo_store(Mem& s, uint32_t var, uint32_t slot, uint32_t dword_idx, uint32_t val) {
    const uint32_t nu_slot = s.m.op(spv::OpCopyObject, s.t_u32, {slot});
    s.m.decorate(nu_slot, spv::DecNonUniform);
    const uint32_t p_u32 = s.m.t_ptr(spv::StorageBuffer, s.t_u32);
    const uint32_t ptr = s.m.op(spv::OpAccessChain, p_u32, {var, nu_slot, s.c(0), dword_idx});
    s.m.decorate(ptr, spv::DecNonUniform);
    if (s.x.vulkan_memory_model)
        s.m.op0(spv::OpStore, {ptr, val, spv::MemNonPrivatePointer});
    else
        s.m.op0(spv::OpStore, {ptr, val});
}

uint32_t native_texel_load(Mem& s, bool storage, uint32_t slot, uint32_t cls, uint32_t coord_i32) {
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const uint32_t u = s.t_u32;
    const char* name = storage ? "xlat.mem.stexel_read" : "xlat.mem.utexel_fetch";
    const uint32_t fn = s.helper(name, t_v4u, {u, u, s.x.t_i32}, [&](const uint32_t* p) {
        const uint32_t nu_slot = s.m.op(spv::OpCopyObject, u, {p[0]});
        s.m.decorate(nu_slot, spv::DecNonUniform);
        const uint32_t l_f = s.m.id(), l_i = s.m.id(), l_u = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        spv::Module::put(s.m.code, spv::OpSwitch, {p[1], l_f, 1u, l_i, 2u, l_u, 3u, l_u});
        auto emit_arm = [&](uint32_t lbl, uint32_t c) -> uint32_t {
            s.m.label(lbl);
            const uint32_t var = native_texel_var(s, storage, c, true, false);
            const uint32_t elem_ty = c == 0 ? s.t_f32 : c == 1 ? s.x.t_i32 : u;
            const uint32_t img_ty =
                s.m.intern(spv::OpTypeImage, {elem_ty, spv::DimBuffer, 0, 0, 0, storage ? 2u : 1u, 0});
            const uint32_t img_ptr =
                s.m.op(spv::OpAccessChain, s.m.t_ptr(spv::UniformConstant, img_ty), {var, nu_slot});
            s.m.decorate(img_ptr, spv::DecNonUniform);
            const uint32_t img = s.m.op(spv::OpLoad, img_ty, {img_ptr});
            s.m.decorate(img, spv::DecNonUniform);
            const uint32_t v4_ty = s.m.t_vec(elem_ty, 4);
            const uint32_t raw = (storage && s.x.vulkan_memory_model)
                                     ? s.m.op(spv::OpImageRead, v4_ty, {img, p[2], spv::ImageNonPrivateTexel})
                                     : s.m.op(storage ? spv::OpImageRead : spv::OpImageFetch, v4_ty, {img, p[2]});
            uint32_t out = c == 2 ? raw : s.m.op(spv::OpBitcast, t_v4u, {raw});
            if (c == 2) {
                const uint32_t x_bits = s.m.op(spv::OpCompositeExtract, u, {raw, 0});
                const uint32_t y_bits = s.m.op(spv::OpCompositeExtract, u, {raw, 1});
                const uint32_t z_bits = s.m.op(spv::OpCompositeExtract, u, {raw, 2});
                const uint32_t w_bits = s.m.op(spv::OpCompositeExtract, u, {raw, 3});
                const uint32_t w_fix = s.sel(s.eq(p[1], s.c(3)), s.c(0x3f800000u), w_bits);
                out = s.m.op(spv::OpCompositeConstruct, t_v4u, {x_bits, y_bits, z_bits, w_fix});
            }
            s.m.op0(spv::OpBranch, {mg});
            return out;
        };
        const uint32_t vf = emit_arm(l_f, 0);
        const uint32_t vi = emit_arm(l_i, 1);
        const uint32_t vu = emit_arm(l_u, 2);
        s.m.label(mg);
        return s.m.op(spv::OpPhi, t_v4u, {vf, l_f, vi, l_i, vu, l_u});
    });
    return s.call(t_v4u, fn, {slot, cls, coord_i32});
}

void native_texel_store(Mem& s, uint32_t slot, uint32_t cls, uint32_t coord_i32, uint32_t val_v4u) {
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const uint32_t u = s.t_u32;
    const uint32_t fn = s.helper("xlat.mem.stexel_write", s.t_void, {u, u, s.x.t_i32, t_v4u}, [&](const uint32_t* p) {
        const uint32_t nu_slot = s.m.op(spv::OpCopyObject, u, {p[0]});
        s.m.decorate(nu_slot, spv::DecNonUniform);
        const uint32_t l_f = s.m.id(), l_i = s.m.id(), l_u = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        spv::Module::put(s.m.code, spv::OpSwitch, {p[1], l_f, 1u, l_i, 2u, l_u, 3u, l_u});
        auto emit_arm = [&](uint32_t lbl, uint32_t c) {
            s.m.label(lbl);
            const uint32_t var = native_texel_var(s, true, c, false, true);
            const uint32_t elem_ty = c == 0 ? s.t_f32 : c == 1 ? s.x.t_i32 : u;
            const uint32_t img_ty = s.m.intern(spv::OpTypeImage, {elem_ty, spv::DimBuffer, 0, 0, 0, 2u, 0});
            const uint32_t img_ptr =
                s.m.op(spv::OpAccessChain, s.m.t_ptr(spv::UniformConstant, img_ty), {var, nu_slot});
            s.m.decorate(img_ptr, spv::DecNonUniform);
            const uint32_t img = s.m.op(spv::OpLoad, img_ty, {img_ptr});
            s.m.decorate(img, spv::DecNonUniform);
            const uint32_t v4_ty = s.m.t_vec(elem_ty, 4);
            const uint32_t tv = c == 2 ? p[3] : s.m.op(spv::OpBitcast, v4_ty, {p[3]});
            if (s.x.vulkan_memory_model)
                s.m.op0(spv::OpImageWrite, {img, p[2], tv, spv::ImageNonPrivateTexel});
            else
                s.m.op0(spv::OpImageWrite, {img, p[2], tv});
            s.m.op0(spv::OpBranch, {mg});
        };
        emit_arm(l_f, 0);
        emit_arm(l_i, 1);
        emit_arm(l_u, 2);
        s.m.label(mg);
        return 0u;
    });
    s.call(s.t_void, fn, {slot, cls, coord_i32, val_v4u});
}

uint32_t entry_fmt_meta(Mem& s, ValueId w3_ir) {
    uint32_t w3_c = 0;
    if (s.ir.is_const32(w3_ir, w3_c)) {
        const uint32_t raw = (w3_c >> 12) & 0x7fu;
        return s.c64(raw >= 1u && raw < 78u ? pack_fmt_lut64(kBufFmt[raw]) : 0ull);
    }
    return 0;
}

std::vector<BufferMetaSlotRecipe> build_buffer_meta_slot_recipes(const IrModule& ir, bool direct_addresses,
                                                                 std::span<const RootBufferMetaFact> active_facts,
                                                                 bool interior_pairs) {
    std::vector<BufferMetaSlotRecipe> recipes;
    if (ir.compute_shell)
        return recipes;
    struct SlotAccum {
        BufferMetaSlotRecipe r;
        bool has_unambiguous_use = false;
        bool has_applied_extent = false;
        bool has_ambiguous_phi_only = false;
    };
    std::vector<SlotAccum> acc;

    struct UboLoadOrigin {
        uint8_t blk = 0;
        uint32_t base_off = 0;
        uint32_t end_off = 0;
        uint16_t dw = RootBufferMetaFact::kAnyRootDword;
        bool valid = false;
    };
    bool ubo_origins_built = false;
    std::vector<UboLoadOrigin> ubo_origins;
    auto check_unique_ubo_origin = [&](uint8_t blk, uint16_t word_byte_offset, uint16_t expected_dword) -> bool {
        if (!ubo_origins_built) {
            ubo_origins_built = true;
            auto collect_block = [&](BlockId b) {
                if (b >= ir.blocks.size())
                    return;
                for (ValueId id : ir.blocks[b].body) {
                    if (!id || id >= ir.insts.size())
                        continue;
                    const IrInst& ins = ir.as_lifted(id);
                    if ((ins.flags & IF_Dead) || ins.op != Op::UboLoad)
                        continue;
                    const uint32_t ub = uint32_t(ins.imm >> 32);
                    if (ub >= 3u)
                        continue;
                    const uint32_t base_off = uint32_t(ins.imm & 0xffffffffu);
                    const uint32_t load_bytes = uint32_t(std::max<uint8_t>(ins.nresults, 1u)) * 4u;
                    RootWord probe;
                    probe.kind = RootWord::Ubo;
                    probe.blk = ub;
                    probe.root_arg = canon_copy(ir, ins.args[0]);
                    probe.val = base_off;
                    uint16_t dw = RootBufferMetaFact::kAnyRootDword;
                    const bool ok = extract_unique_root_dword_u16(ir, probe, dw);
                    ubo_origins.push_back({uint8_t(ub), base_off, base_off + load_bytes, dw, ok});
                }
            };
            for (BlockId b : ir.rpo)
                if (b < ir.blocks.size() && !ir.blocks[b].dead)
                    collect_block(b);
            for (const OutlinedFn& fn : ir.outlined)
                for (BlockId b : fn.blocks)
                    collect_block(b);
        }
        for (const UboLoadOrigin& u : ubo_origins) {
            if (u.blk == blk && uint32_t(word_byte_offset) >= u.base_off && uint32_t(word_byte_offset) < u.end_off) {
                if (!u.valid || u.dw != expected_dword)
                    return false;
            }
        }
        return true;
    };

    auto get_slot = [&](uint8_t blk, uint16_t slot_off, uint16_t dw, bool valid_origin, bool is_ambig_phi) -> size_t {
        size_t found = acc.size();
        for (size_t i = 0; i < acc.size(); i++) {
            if (acc[i].r.root_table == blk && acc[i].r.byte_offset == slot_off) {
                found = i;
                break;
            }
        }
        if (found == acc.size()) {
            SlotAccum sa;
            sa.r.stage = ir.stage;
            sa.r.root_table = blk;
            sa.r.byte_offset = slot_off;
            sa.r.root_dword_origin = (valid_origin && !is_ambig_phi) ? dw : RootBufferMetaFact::kAnyRootDword;
            sa.r.rule_version = uint16_t(kBufferMetaSpecRuleVersion);
            sa.r.unique_origin = valid_origin && !is_ambig_phi;
            sa.has_unambiguous_use = valid_origin && !is_ambig_phi;
            sa.has_ambiguous_phi_only = is_ambig_phi;
            acc.push_back(sa);
            return found;
        }
        SlotAccum& sa = acc[found];
        if (!is_ambig_phi) {
            if (!valid_origin) {
                sa.r.unique_origin = false;
                sa.r.root_dword_origin = RootBufferMetaFact::kAnyRootDword;
            } else if (sa.has_ambiguous_phi_only && !sa.has_unambiguous_use) {
                // Slot had an ambiguous Phi reference elsewhere, plus a genuine direct unambiguous use here.
                sa.r.unique_origin = true;
                sa.r.root_dword_origin = dw;
                sa.has_unambiguous_use = true;
                sa.has_ambiguous_phi_only = false;
            } else if (!sa.r.unique_origin || sa.r.root_dword_origin != dw) {
                sa.r.unique_origin = false;
                sa.r.root_dword_origin = RootBufferMetaFact::kAnyRootDword;
            }
        }
        return found;
    };

    auto resolve_word_for_recipe = [&](ValueId v, uint32_t word_delta, uint8_t& blk_out, uint16_t& slot_off_out,
                                       uint16_t& dw_out, bool& unique_out) -> bool {
        if (!v || v >= ir.insts.size())
            return false;
        const RootWord rw = extract_spec_root_word(ir, v);
        if (rw.kind != RootWord::Ubo || rw.blk >= 3u || rw.val > 0xffffu || rw.val < word_delta)
            return false;
        const uint32_t slot_off = rw.val - word_delta;
        if ((slot_off & 3u) != 0u || slot_off + 16u > 0x10000u)
            return false;
        uint16_t dw = RootBufferMetaFact::kAnyRootDword;
        const bool valid_origin =
            extract_unique_root_dword_u16(ir, rw, dw) && check_unique_ubo_origin(uint8_t(rw.blk), uint16_t(rw.val), dw);
        blk_out = uint8_t(rw.blk);
        slot_off_out = uint16_t(slot_off);
        dw_out = valid_origin ? dw : RootBufferMetaFact::kAnyRootDword;
        unique_out = valid_origin;
        return true;
    };

    // Records direct-root slots reachable ONLY through an ambiguous Phi/Select with unique_origin = false so callers
    // can inspect that the ambiguous origin was explicitly refused.
    auto note_ambiguous_phi_leaves = [&](ValueId root_v, uint32_t word_delta, uint8_t field_bit) {
        if (!root_v || root_v >= ir.insts.size())
            return;
        const ValueId base = canon_copy(ir, root_v);
        if (!base || base >= ir.insts.size())
            return;
        const Op bop = ir.insts[base].op;
        if (bop != Op::Phi && bop != Op::Select && bop != Op::LaneSelect)
            return;
        std::vector<ValueId> work{base}, seen;
        while (!work.empty() && seen.size() < 32u) {
            const ValueId cur = canon_copy(ir, work.back());
            work.pop_back();
            if (!cur || cur >= ir.insts.size() || std::find(seen.begin(), seen.end(), cur) != seen.end())
                continue;
            seen.push_back(cur);
            const IrInst& d = ir.insts[cur];
            if (d.op == Op::Phi) {
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    work.push_back(d.extra[k]);
            } else if (d.op == Op::Select || d.op == Op::LaneSelect) {
                work.push_back(d.args[1]);
                work.push_back(d.args[2]);
            } else if (d.op == Op::Extract) {
                const RootWord rw = extract_root_word(ir, cur);
                if (rw.kind == RootWord::Ubo && rw.blk < 3u && rw.val <= 0xffffu && rw.val >= word_delta) {
                    const uint32_t slot_off = rw.val - word_delta;
                    if ((slot_off & 3u) == 0u && slot_off + 16u <= 0x10000u) {
                        const size_t idx = get_slot(uint8_t(rw.blk), uint16_t(slot_off),
                                                    RootBufferMetaFact::kAnyRootDword, false, true);
                        if (!acc[idx].has_unambiguous_use) {
                            acc[idx].r.used_fields_mask |= field_bit;
                            if (acc[idx].r.use_count < 0xffffu)
                                acc[idx].r.use_count++;
                        }
                    }
                }
            }
        }
    };

    auto bump_use = [&](size_t idx, size_t (&touched)[4], uint32_t& ntouched) {
        for (uint32_t k = 0; k < ntouched; k++)
            if (touched[k] == idx)
                return;
        if (ntouched < 4u)
            touched[ntouched++] = idx;
        if (acc[idx].r.use_count < 0xffffu)
            acc[idx].r.use_count++;
    };

    auto scan_block = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op != Op::SBufferLoad && ins.op != Op::BufLoad && ins.op != Op::BufStore &&
                ins.op != Op::BufLoadFmt && ins.op != Op::BufStoreFmt && ins.op != Op::BufAtomic)
                continue;

            const bool coherent = (ins.flags & (IF_Glc | IF_Dlc)) != 0;
            const bool needs_range = !mem_op_is_direct_host(ir, direct_addresses, ins);
            size_t touched[4];
            uint32_t ntouched = 0;

            if (ins.op == Op::SBufferLoad) {
                const KnownBits kb_w0 = known_bits(ir, ins.args[0]);
                const KnownBits kb_w1 = known_bits(ir, ins.args[1]);
                uint32_t dummy = 0;
                const bool stride_static = kb_w1.field_const(16, 0x3fffu, dummy);
                uint8_t b0 = 0, b1 = 0, b2 = 0;
                uint16_t s0 = 0, s1 = 0, s2 = 0;
                uint16_t d0 = 0, d1 = 0, d2 = 0;
                bool u0 = false, u1 = false, u2 = false;
                const bool ok0 = resolve_word_for_recipe(ins.args[0], 0u, b0, s0, d0, u0);
                const bool ok1 = resolve_word_for_recipe(ins.args[1], 4u, b1, s1, d1, u1);
                const bool ok2 = resolve_word_for_recipe(ins.args[2], 8u, b2, s2, d2, u2);
                if (!ok1)
                    note_ambiguous_phi_leaves(ins.args[1], 4u, kBufMetaStride);
                if (ok1 && !stride_static) {
                    const size_t idx = get_slot(b1, s1, d1, u1, false);
                    acc[idx].r.used_fields_mask |= kBufMetaStride;
                    bump_use(idx, touched, ntouched);
                }
                const KnownBits kb_off = known_bits(ir, ins.extra[0]);
                const bool off_const = kb_off.is_const();
                const uint32_t off_c = off_const ? (kb_off.value() & ~3u) : 0u;
                const uint64_t end64 = uint64_t(off_c) + 4u * uint32_t(ins.sub);
                if (!coherent && !needs_range && off_const && end64 <= 0xffffffffull && ok0 && ok1 && ok2 && b0 == b1 &&
                    b0 == b2 && s0 == s1 && s0 == s2) {
                    const bool all_u = u0 && u1 && u2 && d0 == d1 && d0 == d2;
                    const size_t idx = get_slot(b0, s0, all_u ? d0 : RootBufferMetaFact::kAnyRootDword, all_u, false);
                    acc[idx].r.used_fields_mask |= (kBufMetaScalarExtent | kBufMetaBaseAlign);
                    acc[idx].r.max_scalar_end_byte = std::max(acc[idx].r.max_scalar_end_byte, end64);
                    uint8_t req = 4u;
                    if (ins.sub >= 4 && (off_c & 15u) == 0u)
                        req = 16u;
                    else if ((ins.sub >= 2 && (off_c & 7u) == 0u) ||
                             has_interior_pair(interior_pairs, ins.sub, 8, off_c))
                        req = 8u;
                    acc[idx].r.required_base_align = std::max(acc[idx].r.required_base_align, req);
                    if (all_u && !active_facts.empty()) {
                        const RootBufferMetaFact f = lookup_root_buffer_meta(active_facts, b0, s0, d0);
                        if ((f.field_mask & kBufMetaScalarExtent) && f.scalar_extent_min >= end64)
                            acc[idx].has_applied_extent = true;
                    }
                    bump_use(idx, touched, ntouched);
                } else if (!coherent && !needs_range && ins.sub >= 2 && ok0 && kb_w0.align_bytes() < 16u) {
                    const size_t idx = get_slot(b0, s0, d0, u0, false);
                    acc[idx].r.used_fields_mask |= kBufMetaBaseAlign;
                    acc[idx].r.required_base_align = std::max<uint8_t>(acc[idx].r.required_base_align, 16u);
                    bump_use(idx, touched, ntouched);
                }
                continue;
            }

            // Vector buffer ops: BufLoad, BufStore, BufLoadFmt, BufStoreFmt, BufAtomic
            const ValueId act_exec = ins.extra[3];
            const KnownBits kb_w0 = known_bits(ir, ins.args[0], 0, act_exec);
            const KnownBits kb_w1 = known_bits(ir, ins.args[1], 0, act_exec);
            const KnownBits kb_w3 = known_bits(ir, ins.args[3], 0, act_exec);
            const KnownBits kb_bidx = known_bits(ir, ins.extra[0], 0, act_exec);
            const bool bidx_zero = kb_bidx.is_const() && kb_bidx.value() == 0u;
            uint32_t fld = 0;
            const bool stride_static = kb_w1.field_const(16, 0x3fffu, fld);
            const bool mode_static = kb_w3.field_const(28, 3u, fld);
            const int mode_val = mode_static ? int(fld) : -1;
            const bool fmt_static = kb_w3.field_const(12, 0x7fu, fld);
            const bool is_fmt_dyn =
                (ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt) && !buf_tbuf_format(ins.imm);

            uint8_t b0 = 0, b1 = 0, b3 = 0;
            uint16_t s0 = 0, s1 = 0, s3 = 0;
            uint16_t d0 = 0, d1 = 0, d3 = 0;
            bool u0 = false, u1 = false, u3 = false;
            const bool ok0 = resolve_word_for_recipe(ins.args[0], 0u, b0, s0, d0, u0);
            const bool ok1 = resolve_word_for_recipe(ins.args[1], 4u, b1, s1, d1, u1);
            const bool ok3 = resolve_word_for_recipe(ins.args[3], 12u, b3, s3, d3, u3);

            const bool need_stride = !bidx_zero || mode_val == 0 || mode_val < 0;
            if (!ok1 && !stride_static && need_stride)
                note_ambiguous_phi_leaves(ins.args[1], 4u, kBufMetaStride);
            if (!ok3 && !mode_static)
                note_ambiguous_phi_leaves(ins.args[3], 12u, kBufMetaOobMode);
            if (!ok3 && is_fmt_dyn && !fmt_static)
                note_ambiguous_phi_leaves(ins.args[3], 12u, kBufMetaFormat);

            if (ok1 && !stride_static && need_stride) {
                const size_t idx = get_slot(b1, s1, d1, u1, false);
                acc[idx].r.used_fields_mask |= kBufMetaStride;
                bump_use(idx, touched, ntouched);
            }
            if (ok3 && !mode_static) {
                const size_t idx = get_slot(b3, s3, d3, u3, false);
                acc[idx].r.used_fields_mask |= kBufMetaOobMode;
                bump_use(idx, touched, ntouched);
            }
            if (ok3 && is_fmt_dyn && !fmt_static) {
                const size_t idx = get_slot(b3, s3, d3, u3, false);
                acc[idx].r.used_fields_mask |= kBufMetaFormat;
                bump_use(idx, touched, ntouched);
            }
            // Vector BufLoad/BufStore (sub >= 2) benefit from 16B base alignment: eliminates buf_ssbo
            // base_dw_delta ((w0 >> 2) & 3 + BroadcastFirst + IAdd) and unlocks 128-bit/64-bit vector
            // loads/stores (LDG.E.128/64, STG.E.128/64) and structured OpRawAccessChainNV. Single-dword
            // ops (sub == 1) stay at 4B so 4B-aligned sub-allocations reuse one PGO variant.
            const uint8_t req_align = ((ins.op == Op::BufLoad || ins.op == Op::BufStore) && ins.sub >= 2) ? 16u : 4u;
            if (ok0 && !needs_range && kb_w0.align_bytes() < req_align && !(ins.flags & IF_Short16)) {
                const size_t idx = get_slot(b0, s0, d0, u0, false);
                acc[idx].r.used_fields_mask |= kBufMetaBaseAlign;
                acc[idx].r.required_base_align = std::max<uint8_t>(acc[idx].r.required_base_align, req_align);
                bump_use(idx, touched, ntouched);
            }
        }
    };

    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead)
            scan_block(b);
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            scan_block(b);

    recipes.reserve(acc.size());
    for (SlotAccum& sa : acc) {
        if (!sa.r.used_fields_mask)
            continue;
        if (sa.r.unique_origin && !active_facts.empty()) {
            const RootBufferMetaFact f =
                lookup_root_buffer_meta(active_facts, sa.r.root_table, sa.r.byte_offset, sa.r.root_dword_origin);
            uint8_t applied = uint8_t(f.field_mask & sa.r.used_fields_mask);
            if ((applied & kBufMetaScalarExtent) && !sa.has_applied_extent)
                applied &= uint8_t(~kBufMetaScalarExtent);
            if ((applied & kBufMetaBaseAlign) && f.base_align < 4u)
                applied &= uint8_t(~kBufMetaBaseAlign);
            sa.r.applied_fields_mask = applied;
        } else {
            sa.r.applied_fields_mask = 0u;
        }
        recipes.push_back(sa.r);
    }

    std::sort(recipes.begin(), recipes.end(), [](const BufferMetaSlotRecipe& a, const BufferMetaSlotRecipe& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        return a.byte_offset < b.byte_offset;
    });
    return recipes;
}

void publish_buffer_meta_slot_recipes(SpvEmitCtx& ctx) {
    std::vector<RootBufferMetaFact> scratch;
    const std::span<const RootBufferMetaFact> active = active_root_buffer_meta(ctx, scratch);
    // of the program: a lowered access is no longer the op the recipes are counted from
    ctx.desc.buffer_meta_slots =
        build_buffer_meta_slot_recipes(*ctx.program, ctx.opts.direct_addresses, active, ctx.opts.aligned_wide_loads);
}

} // namespace xlat::ir::mem
