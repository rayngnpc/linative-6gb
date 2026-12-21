// Shared SPIR-V image type/sampler/descriptor helpers for Low_Img serialization (spv_serialize_img.cpp),
// shared sample/cube/quad helpers (spv_image_sample.cpp), slot recipes (spv_image.cpp), and SW BVH (spv_bvh.cpp).
#pragma once

#include <map>

#include "image_kinds.h"
#include "spv_emit.h"
#include "spv_image_class.h"
#include "spv_range.h"

#include "../emit.h" // kGfx10UintMask, kGfx10SintMask: the formats' integer classes

#include <algorithm>
#include <bit>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace xlat::ir::image {

enum : uint16_t {
    OpFunctionParameter = 55,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpFConvert = 115,
    OpFDiv = 136,
    OpSMod = 139,
    OpUMulExtended = 151,
    OpSGreaterThan = 173,
    OpSLessThanEqual = 179,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpFOrdLessThanEqual = 188,
    OpReturnValue = 254,
};
enum : uint32_t {
    G_FAbs = 4,
    G_Floor = 8,
    G_Exp2 = 29,
    G_Log2 = 30,
    G_Sqrt = 31,
    G_FMin = 37,
    G_UMin = 38,
    G_SMin = 39,
    G_FMax = 40,
    G_UMax = 41,
    G_SMax = 42,
    G_SClamp = 45,
    G_PackHalf2x16 = 58,
    G_UnpackHalf2x16 = 62,
    G_FindUMsb = 75,
};
constexpr uint32_t kDecCoherent = 23;

// Design 5.3: an image descriptor names its view by index: word 0 the sampled view, word 7 the storage view (the layer
// writes both for a UAV, word 7 zero for an SRV), word 6 for a 32_32_UINT UAV the R64_UINT storage view of the same
// image that a 64-bit atomic needs (zero otherwise). Stores, atomics and storage reads take word 7.
constexpr uint32_t kStorageIndexWord = 7, kWideIndexWord = 6;

// The console's dims (0..7): 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA, 2D_MSAA_ARRAY.
inline int dim_coord_count(uint32_t dim) { // address components of the coordinate, as the instruction takes them
    static constexpr int kCoords[8] = {1, 2, 3, 3, 2, 3, 3, 4};
    return kCoords[dim & 7];
}
inline int dim_grad_count(uint32_t dim) {
    static constexpr int kGrads[8] = {2, 4, 6, 4, 2, 4, 4, 4};
    return kGrads[dim & 7];
}
inline int spv_coord_count(uint32_t dim) { // SPIR-V coordinate components (an MSAA image's sample index is separate)
    static constexpr int kSpvCoords[8] = {1, 2, 3, 3, 2, 3, 2, 3};
    return kSpvCoords[dim & 7];
}
inline bool is_msaa_dim(uint32_t dim) {
    return dim == 6 || dim == 7;
}

// Address dwords a sample takes. With 16-bit addresses each of dP/dx and dP/dy starts a dword of its own.
inline int sample_addr_dwords(uint32_t dim, bool a16, const SampleSpec& sp) {
    const int extra = int(sp.o) + int(sp.b) + int(sp.c);
    const int comps = dim_coord_count(dim) + int(sp.l || sp.cl);
    const int grads = sp.d ? dim_grad_count(dim) : 0;
    if (a16)
        return extra + (sp.d ? ((grads / 2 + 1) / 2) * 2 : 0) + (comps + 1) / 2;
    return extra + grads + comps;
}

struct Decl {
    uint32_t var = 0, t_img = 0;
    bool storage = false;
};

struct W {
    SpvEmitCtx& ctx;
    spv::Module& m;
    const IrInst& ins;
    uint32_t u32, i32, f32, b1, u64;
    std::vector<uint32_t> x; // every extra operand, read before anything branches (used by spv_bvh.cpp)
    uint32_t exec = 0;
    bool exec_all = false;

    W(SpvEmitCtx& c, const IrInst& i, bool load_operands = true)
        : ctx(c), m(c.m), ins(i), u32(c.t_u32), i32(c.t_i32), f32(c.t_f32), b1(c.t_bool), u64(c.t_u64) {
        if (!load_operands)
            return;
        x.reserve(i.extra.size());
        for (ValueId v : i.extra)
            x.push_back(ctx.val(v));
        exec_all = runs_in_every_lane(ctx.ir, i);
        if (!exec_all)
            exec = ctx.val(i.args[0]);
    }

    // --- scalar helpers ---
    uint32_t c(uint32_t v) { return ctx.c32(v); }
    uint32_t cf(float f) { return m.c_f32(f); }
    uint32_t ci(int32_t v) { return m.intern(spv::OpConstant, {i32, uint32_t(v)}, true); }
    uint32_t vec(uint32_t t, uint32_t n) { return m.t_vec(t, n); }
    uint32_t op(uint16_t o, uint32_t a, uint32_t b, uint32_t ty = 0) { return m.op(o, ty ? ty : u32, {a, b}); }
    uint32_t fop(uint16_t o, uint32_t a, uint32_t b) { return ctx.no_contraction(m.op(o, f32, {a, b})); }
    uint32_t sel(uint32_t cnd, uint32_t a, uint32_t b, uint32_t ty = 0) {
        return m.op(spv::OpSelect, ty ? ty : u32, {cnd, a, b});
    }
    uint32_t cmp(uint16_t o, uint32_t a, uint32_t b) { return m.op(o, b1, {a, b}); }
    uint32_t eq(uint32_t a, uint32_t b) { return cmp(spv::OpIEqual, a, b); }
    uint32_t ne(uint32_t a, uint32_t b) { return cmp(spv::OpINotEqual, a, b); }
    uint32_t ult(uint32_t a, uint32_t b) { return cmp(spv::OpULessThan, a, b); }
    uint32_t ule(uint32_t a, uint32_t b) { return cmp(spv::OpULessThanEqual, a, b); }
    uint32_t land(uint32_t a, uint32_t b) { return cmp(spv::OpLogicalAnd, a, b); }
    uint32_t lor(uint32_t a, uint32_t b) { return cmp(spv::OpLogicalOr, a, b); }
    uint32_t lnot(uint32_t a) { return m.op(spv::OpLogicalNot, b1, {a}); }
    uint32_t band(uint32_t a, uint32_t b) { return op(spv::OpBitwiseAnd, a, b); }
    uint32_t bor(uint32_t a, uint32_t b) { return op(spv::OpBitwiseOr, a, b); }
    uint32_t shr(uint32_t a, uint32_t n) { return op(spv::OpShiftRightLogical, a, c(n)); }
    uint32_t shl(uint32_t a, uint32_t n) { return op(spv::OpShiftLeftLogical, a, c(n)); }
    uint32_t bits(uint32_t w, uint32_t lo, uint32_t mask) { return band(lo ? shr(w, lo) : w, c(mask)); }
    uint32_t to_f(uint32_t u) { return m.op(spv::OpBitcast, f32, {u}); }
    uint32_t to_u(uint32_t v) { return m.op(spv::OpBitcast, u32, {v}); }
    uint32_t to_i(uint32_t u) { return m.op(spv::OpBitcast, i32, {u}); }
    uint32_t g(uint32_t e, uint32_t ty, std::initializer_list<uint32_t> a) { return ctx.glsl(e, ty, a); }
    uint32_t ext(uint32_t ty, uint32_t v, uint32_t k) { return m.op(spv::OpCompositeExtract, ty, {v, k}); }
    uint32_t make(uint32_t ty, std::initializer_list<uint32_t> a) { return m.op(spv::OpCompositeConstruct, ty, a); }
    uint32_t u64_of(uint32_t lo, uint32_t hi) {
        return op(spv::OpBitwiseOr, m.op(spv::OpUConvert, u64, {lo}),
                  op(spv::OpShiftLeftLogical, m.op(spv::OpUConvert, u64, {hi}), c(32), u64), u64);
    }

    // --- structured control inside one operation ---
    // An if/else whose sides each give a list of u32 values, joined after it. Only inserts a close_side block when a
    // side emitted an internal OpLabel (leaving the side's entry block), avoiding empty trampoline blocks on flat arms.
    bool emitted_label_since(size_t mark) const {
        for (size_t at = mark; at < m.code.size();) {
            const uint32_t wc = m.code[at] >> 16;
            if ((m.code[at] & 0xffffu) == spv::OpLabel)
                return true;
            at += wc ? wc : 1;
        }
        return false;
    }
    uint32_t close_side(uint32_t merge) {
        const uint32_t l = m.id();
        m.op0(spv::OpBranch, {l});
        m.label(l);
        m.op0(spv::OpBranch, {merge});
        return l;
    }
    uint32_t finish_side(uint32_t entry_label, size_t code_mark, uint32_t merge) {
        if (!emitted_label_since(code_mark)) {
            m.op0(spv::OpBranch, {merge});
            return entry_label;
        }
        return close_side(merge);
    }
    uint32_t zero_for_ty(uint32_t ty) {
        if (ty == u32)
            return c(0);
        const uint32_t z = c(0);
        return m.intern(spv::OpConstantComposite, {ty, z, z, z, z}, true);
    }
    template <class F, class G>
    std::vector<uint32_t> branch(uint32_t cond, F&& then_fn, G&& else_fn, std::span<const uint32_t> slot_tys = {}) {
        const uint32_t t = m.id(), e = m.id(), mg = m.id();
        m.op0(spv::OpSelectionMerge, {mg, 0});
        m.op0(spv::OpBranchConditional, {cond, t, e});
        m.label(t);
        const size_t t_mark = m.code.size();
        const std::vector<uint32_t> vt = then_fn();
        const uint32_t t_end = finish_side(t, t_mark, mg);
        m.label(e);
        const size_t e_mark = m.code.size();
        const std::vector<uint32_t> ve = else_fn();
        const uint32_t e_end = finish_side(e, e_mark, mg);
        m.label(mg);
        ctx.cur_gen++;
        std::vector<uint32_t> r(std::max(vt.size(), ve.size()), 0);
        for (size_t k = 0; k < r.size(); k++) {
            const uint32_t a = k < vt.size() ? vt[k] : 0, b = k < ve.size() ? ve[k] : 0;
            if (a || b) {
                const uint32_t ty = (k < slot_tys.size() && slot_tys[k]) ? slot_tys[k] : u32;
                const uint32_t z = (!a || !b) ? zero_for_ty(ty) : 0;
                r[k] = m.op(spv::OpPhi, ty, {a ? a : z, t_end, b ? b : z, e_end});
            }
        }
        return r;
    }
    // The operation's work in the lanes exec has on; the others take 0 (used by spv_bvh.cpp).
    template <class F> std::vector<uint32_t> under_exec(F&& fn, std::span<const uint32_t> slot_tys = {}) {
        if (exec_all)
            return fn();
        return branch(exec, fn, [] { return std::vector<uint32_t>{}; }, slot_tys);
    }

    // --- module state: made once per module, kept in the context's writer cache under "image." and "bvh." keys ---
    uint32_t& cached(const std::string& key) { return ctx.writer_cache[key]; }
    bool storage_img_coherent() {
        uint32_t& flag = cached("image.needs_coherent");
        if (!flag) {
            bool has_bar = false, has_wr = false, has_coh = false;
            for (const IrBlock& B : ctx.ir.blocks) {
                if (B.dead)
                    continue;
                for (ValueId id : B.body) {
                    const IrInst& u = ctx.ir.insts[id];
                    if (u.flags & IF_Dead)
                        continue;
                    if (u.op == Op::Barrier && !(u.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup)))
                        has_bar = true;
                    else if (u.op == Op::LowImgStore || u.op == Op::LowImgAtomic)
                        has_wr = true;
                    if ((u.op == Op::LowImgLoad || u.op == Op::LowImgStore || u.op == Op::LowImgAtomic) &&
                        (u.flags & (IF_Glc | IF_Dlc)))
                        has_coh = true;
                }
            }
            flag = ((has_bar && has_wr) || has_coh) ? 2u : 1u;
        }
        return flag == 2u;
    }

    // --- image arrays (design 5.3): one runtime array per image type, all at set 0 binding 0 ---
    static uint32_t fmt_index(uint32_t f) {
        return f == spv::ImgFmtR32i ? 1 : f == spv::ImgFmtR32ui ? 2 : f == spv::ImgFmtR64ui ? 3 : 0;
    }
    Decl image_array(uint32_t dim, bool arrayed, uint32_t cls, bool storage, uint32_t fmt = spv::ImgFmtUnknown) {
        arrayed = arrayed || dim == 4 || dim == 5 || dim == 7;
        const uint32_t key = (((dim * 2 + arrayed) * 3 + cls) * 2 + storage) * 4 + fmt_index(fmt);
        const bool int64 = fmt == spv::ImgFmtR64ui;
        const uint32_t stype = int64 ? u64 : cls == 1 ? i32 : cls == 2 ? u32 : f32;
        if (int64) {
            m.capability(spv::CapInt64ImageEXT);
            m.capability(spv::CapInt64Atomics);
            m.extension("SPV_EXT_shader_image_int64");
            ctx.require_extension(ext_image_int64_atomics);
        }
        uint32_t sdim = spv::Dim2D, sarr = 0, ms = 0;
        switch (dim) {
        case 0:
            sdim = spv::Dim1D;
            break;
        case 2:
            sdim = spv::Dim3D;
            break;
        case 3:
            sdim = spv::DimCube;
            sarr = arrayed;
            break;
        case 4:
            sdim = spv::Dim1D;
            sarr = 1;
            break;
        case 5:
            sarr = 1;
            break;
        case 6:
            ms = 1;
            break;
        case 7:
            sarr = ms = 1;
            break;
        default:
            break;
        }
        Decl d;
        d.storage = storage;
        d.t_img = m.intern(spv::OpTypeImage, {stype, sdim, 0, sarr, ms, storage ? 2u : 1u, fmt});
        uint32_t& var = cached("image.array." + std::to_string(key));
        if (!var) {
            if (sdim == spv::Dim1D)
                m.capability(storage ? spv::CapImage1D : spv::CapSampled1D);
            if (sdim == spv::DimCube && sarr)
                m.capability(storage ? spv::CapImageCubeArray : spv::CapSampledCubeArray);
            if (ms && storage)
                m.capability(spv::CapStorageImageMultisample);
            m.capability(spv::CapRuntimeDescriptorArray);
            ctx.require_feature(feat_runtime_descriptor_array);
            const uint32_t t_arr = m.intern(spv::OpTypeRuntimeArray, {d.t_img});
            var = m.variable(m.t_ptr(spv::UniformConstant, t_arr), spv::UniformConstant);
            ctx.interface.push_back(var);
            m.decorate(var, spv::DecDescriptorSet, {0});
            m.decorate(var, spv::DecBinding, {0});
            // A 64-bit atomic takes a second view of its image (R64_UINT, T# word 6) beside the 32_32_UINT storage
            // view the program's stores and loads take (word 7): two descriptors of one image in one program, which
            // the console's one T# never is. A storage access need not see what the other view did in the same
            // invocation unless coherent (the RTX 5080: a store, a 64-bit maximum, then a load of the texel read the
            // stored value), so in a program with the R64 view every other storage array is Coherent.
            // In a program with a rasteriser-ordered section every storage array is Coherent: a later fragment's
            // section sees an earlier one's writes only through coherent accesses (the RTX 5080 without it: 352 of
            // 1,024 pixels lost an update in tests/pops_draw.py; the console's loads and stores there are glc).
            // In a program with a workgroup barrier and a storage image write (or any glc/dlc image op), mark storage
            // image arrays Coherent so OpControlBarrier(..., ImageMemory) makes image stores visible across waves in
            // the GLSL450 memory model (read-xlat finding 2).
            // Under MemoryModelVulkan, legacy Coherent variable decorations are illegal; per-access MakeTexelAvailable
            // / MakeTexelVisible / NonPrivateTexel image operands in spv_serialize_img.cpp replace them.
            if (!ctx.vulkan_memory_model && storage &&
                (ctx.ir.pops || (!int64 && ctx.ir.uses_image_int64_atomics) || storage_img_coherent()))
                m.decorate(var, kDecCoherent);
            bool dup = false;
            for (const ImageArray& e : ctx.desc.images)
                dup |= e.dim == dim && e.arrayed == arrayed && e.sampled_class == cls && e.storage == storage;
            if (!dup)
                ctx.desc.images.push_back({uint8_t(dim), arrayed, uint8_t(cls), storage, 0, 0});
        }
        d.var = var;
        return d;
    }
    uint32_t image_ptr_nu(const Decl& d, uint32_t index, bool non_uniform) {
        const uint32_t p = m.op(spv::OpAccessChain, m.t_ptr(spv::UniformConstant, d.t_img), {d.var, index});
        if (non_uniform) {
            m.capability(spv::CapShaderNonUniform);
            m.capability(d.storage ? spv::CapStorageImageArrayNonUniformIndexing
                                   : spv::CapSampledImageArrayNonUniformIndexing);
            m.decorate(p, spv::DecNonUniform);
        }
        return p;
    }
    uint32_t load_image_nu(const Decl& d, uint32_t index, bool non_uniform) {
        const uint32_t img = m.op(spv::OpLoad, d.t_img, {image_ptr_nu(d, index, non_uniform)});
        if (non_uniform)
            m.decorate(img, spv::DecNonUniform);
        return img;
    }
    uint32_t image_ptr(const Decl& d, uint32_t index) {
        return image_ptr_nu(d, index, (ins.flags & IF_NonUniform) != 0);
    }
    uint32_t load_image(const Decl& d, uint32_t index) {
        return load_image_nu(d, index, (ins.flags & IF_NonUniform) != 0);
    }
    uint32_t t_sampler() { return m.intern(spv::OpTypeSampler, {}); }
    uint32_t load_sampler(uint32_t index) {
        uint32_t& arr = cached("image.samplers");
        if (!arr) {
            arr = m.variable(m.t_ptr(spv::UniformConstant, m.intern(spv::OpTypeRuntimeArray, {t_sampler()})),
                             spv::UniformConstant);
            ctx.interface.push_back(arr);
            m.decorate(arr, spv::DecDescriptorSet, {1});
            m.decorate(arr, spv::DecBinding, {0});
            m.capability(spv::CapRuntimeDescriptorArray);
            ctx.require_feature(feat_runtime_descriptor_array);
        }
        const uint32_t p = m.op(spv::OpAccessChain, m.t_ptr(spv::UniformConstant, t_sampler()), {arr, index});
        if (ins.flags & IF_NonUniform) {
            m.capability(spv::CapShaderNonUniform);
            m.capability(spv::CapSampledImageArrayNonUniformIndexing);
            m.decorate(p, spv::DecNonUniform);
        }
        const uint32_t smp = m.op(spv::OpLoad, t_sampler(), {p});
        if (ins.flags & IF_NonUniform)
            m.decorate(smp, spv::DecNonUniform);
        return smp;
    }
    uint32_t sampled(const Decl& d, uint32_t img, uint32_t smp) {
        const uint32_t si = m.op(spv::OpSampledImage, m.intern(spv::OpTypeSampledImage, {d.t_img}), {img, smp});
        if (ins.flags & IF_NonUniform)
            m.decorate(si, spv::DecNonUniform);
        return si;
    }

    // A sampler the program builds from literal words: the layer creates it and supplies its index through a
    // specialization constant (LiteralSampler::spec_id, the sampler's place in Description::samplers).
    uint32_t literal_sampler(const uint32_t w[4]) {
        size_t k = 0;
        for (; k < ctx.desc.samplers.size(); k++)
            if (!memcmp(ctx.desc.samplers[k].words, w, 16))
                break;
        if (k == ctx.desc.samplers.size()) {
            LiteralSampler ls;
            memcpy(ls.words, w, 16);
            ls.spec_id = uint32_t(k);
            ctx.desc.samplers.push_back(ls);
            const uint32_t sc = m.id();
            spv::Module::put(m.globals, spv::OpSpecConstant, {u32, sc, 0});
            m.decorate(sc, spv::DecSpecId, {uint32_t(k)});
            cached("image.spec." + std::to_string(k)) = sc;
        }
        return cached("image.spec." + std::to_string(k));
    }

    // Specialized 1-bit numeric-class predicates for LowImgClassIs.
    uint32_t format_is_sint(uint32_t word1) {
        const uint32_t fmt = bits(word1, 20, 0x1ff);
        const uint32_t b = shr(fmt, 6);
        const uint32_t sh = m.op(spv::OpUConvert, u64, {band(fmt, c(63))});
        auto sel64 = [&](uint32_t cond, uint32_t a, uint32_t d) { return sel(cond, a, d, u64); };
        uint32_t sm = sel64(eq(b, c(1)), m.c_u64(kGfx10SintMask[1]), m.c_u64(0));
        sm = sel64(eq(b, c(0)), m.c_u64(kGfx10SintMask[0]), sm);
        const uint32_t bit = band(m.op(spv::OpUConvert, u32, {op(spv::OpShiftRightLogical, sm, sh, u64)}), c(1));
        return lor(ne(bit, c(0)), eq(fmt, c(291)));
    }
    uint32_t format_is_uint(uint32_t word1) {
        const uint32_t fmt = bits(word1, 20, 0x1ff);
        const uint32_t b = shr(fmt, 6);
        const uint32_t sh = m.op(spv::OpUConvert, u64, {band(fmt, c(63))});
        auto sel64 = [&](uint32_t cond, uint32_t a, uint32_t d) { return sel(cond, a, d, u64); };
        uint32_t um = sel64(eq(b, c(4)), m.c_u64(kGfx10UintMask[4]), m.c_u64(0));
        um = sel64(eq(b, c(2)), m.c_u64(kGfx10UintMask[2]), um);
        um = sel64(eq(b, c(1)), m.c_u64(kGfx10UintMask[1]), um);
        um = sel64(eq(b, c(0)), m.c_u64(kGfx10UintMask[0]), um);
        const uint32_t bit = band(m.op(spv::OpUConvert, u32, {op(spv::OpShiftRightLogical, um, sh, u64)}), c(1));
        return ne(bit, c(0));
    }
    // A class-is predicate of word 1 in the form class_is_form chose (not FullClass: that is LowImgClass, compared).
    uint32_t emit_class_is(uint32_t word1, const ClassIsForm& f) {
        switch (f.kind) {
        case ClassIsForm::Bit: {
            const uint32_t masked = band(word1, c(f.mask));
            return f.want_one ? ne(masked, c(0)) : eq(masked, c(0));
        }
        case ClassIsForm::Sint:
            return format_is_sint(word1);
        case ClassIsForm::Uint:
            return format_is_uint(word1);
        case ClassIsForm::NotSint:
            return lnot(format_is_sint(word1));
        default:
            return lnot(format_is_uint(word1));
        }
    }

    // --- half floats ---
    // f16 (low 16 bits) to f32: UnpackHalf2x16 for finite and infinite values, NaN bits kept exactly.
    uint32_t f16_to_f32(uint32_t h) {
        if (ctx.opts.fast_f16_cvt || ctx.native_pc_fp())
            return ctx.f16_to_f32(h);
        const uint32_t u = to_u(ext(f32, g(G_UnpackHalf2x16, vec(f32, 2), {h}), 0));
        const uint32_t is_nan = cmp(spv::OpUGreaterThan, band(h, c(0x7fff)), c(0x7c00));
        const uint32_t nan = bor(shl(band(h, c(0x8000)), 16), bor(c(0x7f800000), shl(band(h, c(0x3ff)), 13)));
        return sel(is_nan, nan, u);
    }
    // f32 to f16 (low 16 bits), nearest even, NaN payload kept: OpFConvert on a device with 16-bit floats, else exact
    // integer arithmetic (an f32 denormal gives a signed zero either way).
    uint32_t f32_to_f16_rne(uint32_t xv) {
        if ((ctx.opts.fast_f16_cvt || ctx.native_pc_fp()) && ctx.opts.device_float16 && ctx.opts.device_float16_szinp)
            return ctx.f32_to_f16_rne(xv);
        const uint32_t ax = band(xv, c(0x7fffffff));
        const uint32_t sign = band(shr(xv, 16), c(0x8000));
        const uint32_t nan = bor(c(0x7e00), band(shr(ax, 13), c(0x3ff)));
        if (ctx.opts.device_float16) {
            const uint32_t h = m.op(OpFConvert, ctx.t_f16_type(), {to_f(xv)});
            const uint32_t r = m.op(spv::OpUConvert, u32, {m.op(spv::OpBitcast, ctx.t_u16_type(), {h})});
            return sel(cmp(spv::OpUGreaterThan, ax, c(0x7f800000)), bor(sign, nan), r);
        }
        const uint32_t e = shr(ax, 23);
        const uint32_t mant = band(ax, c(0x7fffff));
        const uint32_t base = bor(op(spv::OpShiftLeftLogical, op(spv::OpISub, e, c(112)), c(10)), shr(mant, 13));
        auto rne = [&](uint32_t q, uint32_t rem, uint32_t half) {
            const uint32_t up = lor(cmp(spv::OpUGreaterThan, rem, half), land(eq(rem, half), ne(band(q, c(1)), c(0))));
            return op(spv::OpIAdd, q, sel(up, c(1), c(0)));
        };
        const uint32_t norm = rne(base, band(mant, c(0x1fff)), c(0x1000));
        const uint32_t sig = bor(mant, c(0x800000));
        const uint32_t s = g(G_UMin, u32, {op(spv::OpISub, c(126), g(G_UMin, u32, {e, c(126)})), c(31)});
        const uint32_t q = op(spv::OpShiftRightLogical, sig, s);
        const uint32_t rem = band(sig, op(spv::OpISub, op(spv::OpShiftLeftLogical, c(1), s), c(1)));
        const uint32_t dn = rne(q, rem, op(spv::OpShiftLeftLogical, c(1), op(spv::OpISub, s, c(1))));
        uint32_t r = sel(ult(ax, c(0x38800000)), dn, norm);
        r = sel(ule(ax, c(0x33000000)), c(0), r);
        r = sel(cmp(spv::OpUGreaterThanEqual, ax, c(0x477ff000)), c(0x7c00), r);
        r = sel(cmp(spv::OpUGreaterThan, ax, c(0x7f800000)), nan, r);
        return bor(sign, r);
    }
    // Two f32 to a packed f16 pair rounded toward zero (q65 P1): the device's half-pack is within one unit of the
    // exact value, so a half whose widened value is larger in magnitude than the input steps one unit toward zero.
    // Widen each packed half via integer bit ops rather than UnpackHalf2x16(h) so NVIDIA cannot fold the round-trip away.
    // A device measured to pack toward zero (RADV) needs no step.
    uint32_t pack_f16_rtz(uint32_t a, uint32_t b) {
        const uint32_t h = g(G_PackHalf2x16, u32, {make(vec(f32, 2), {to_f(a), to_f(b)})});
        if (ctx.opts.device_pack_half_rtz)
            return h;
        uint32_t r = h;
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t mh = band(k ? shr(h, 16) : h, c(0x7fffu));
            const uint32_t my_norm = shl(op(spv::OpIAdd, mh, c(0x1c000u)), 13);
            const uint32_t my_sub = to_u(fop(spv::OpFMul, m.op(spv::OpConvertUToF, f32, {mh}), cf(0x1p-24f)));
            uint32_t my = sel(ult(mh, c(0x0400u)), my_sub, my_norm);
            my = sel(eq(mh, c(0x7c00u)), c(0x7f800000u), my);
            const uint32_t ax = band(k ? b : a, c(0x7fffffffu));
            const uint32_t over = land(ule(mh, c(0x7c00u)), cmp(spv::OpUGreaterThan, my, ax));
            r = sel(over, op(spv::OpISub, r, c(k ? 0x10000u : 1u)), r);
        }
        return r;
    }

    uint32_t int_coord(uint32_t dim, const uint32_t comps[4]) {
        const int sc = spv_coord_count(dim);
        if (sc == 1)
            return to_i(comps[0]);
        if (sc == 2)
            return make(vec(i32, 2), {to_i(comps[0]), to_i(comps[1])});
        return make(vec(i32, 3), {to_i(comps[0]), to_i(comps[1]), to_i(comps[2])});
    }

    // Sign-extend a 6-bit field at bit `shift` of a packed MIMG offset dword to i32.
    uint32_t unpack_s6(uint32_t off_u, uint32_t shift) {
        return to_i(op(spv::OpShiftRightArithmetic, shl(off_u, 26 - shift), c(26)));
    }

    bool lower_bvh(ValueId id);
    uint32_t loaded_sampler(uint32_t index);
    std::vector<uint32_t> outputs_for(const IrInst& target, const std::vector<uint32_t>& v) {
        std::vector<uint32_t> r(target.nresults, 0);
        for (size_t k = 0; k < r.size(); k++)
            r[k] = k < v.size() && v[k] ? v[k] : c(0);
        return r;
    }
    std::vector<uint32_t> outputs(const std::vector<uint32_t>& v) { return outputs_for(ins, v); }
};

// Shared sample helpers (spv_image_sample.cpp), also used by spv_serialize_img.cpp.
struct CubeProj {
    uint32_t dx = 0, dy = 0, dz = 0, slice_f = 0;
    uint32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0;
};
CubeProj inverse_cube(W& w, uint32_t s_f, uint32_t t_f, uint32_t face_f);
uint32_t cube_grad(W& w, const CubeProj& p, uint32_t ds, uint32_t dt);
void quad_grads(W& w, uint32_t dim, const uint32_t comp_f[4], uint32_t gdx[3], uint32_t gdy[3], uint32_t bias_f);
uint32_t quad_get_lod(W& w, uint32_t dim, bool arrayed, uint32_t img, const uint32_t gdx[3], const uint32_t gdy[3],
                      uint32_t samp_w1, uint32_t samp_w2);
void quad_derivatives(SpvEmitCtx& ctx);

// True when a compute-stage implicit-LOD sample/query may lower natively via VK_KHR_compute_shader_derivatives
// (DerivativeGroupLinearKHR + QuadDerivativesKHR + MaximallyReconvergesKHR).
// VUID-StandaloneSpirv-DerivativeGroupLinearKHR-10152 requires the declared LocalSize product to be a multiple of 4:
//   - compute_shell and convergent compute modes always declare LocalSize.x as a multiple of 32 (divisible by 4).
//   - Independent compute mode declares LocalSize = (group[0], group[1], group[2]), so require product % 4 == 0
//     and a single-block CFG (matching S4's lockstep guarantee for quad derivatives).
inline bool use_native_compute_derivatives(const IrModule& ir, bool independent_lanes,
                                           const TargetCaps& caps) noexcept {
    if (!caps.compute_shader_derivatives || ir.stage != Stage::compute)
        return false;
    if (!independent_lanes)
        return true;
    if (!ir.compute_shell) {
        const uint64_t wg = uint64_t(ir.group[0]) * uint64_t(ir.group[1]) * uint64_t(ir.group[2]);
        if (wg == 0 || (wg & 3u) != 0)
            return false;
    }
    uint32_t live = 0;
    for (const IrBlock& b : ir.blocks)
        live += !b.dead;
    return live == 1;
}

// Attaches per-root-slot T# class facts to a SpvEmitCtx (stored in ctx.writer_vec_cache) for production plumbing
// from `xlat::Input::root_image_classes`, taking precedence over the thread-local test hook.
void set_root_image_classes(SpvEmitCtx& ctx, std::span<const RootImageClassFact> facts);
std::span<const RootImageClassFact> active_root_image_classes(const SpvEmitCtx& ctx,
                                                              std::vector<RootImageClassFact>& scratch);
// Publishes the canonical Stage 6C slot dependency recipe onto `ctx.desc.image_class_slots`.
void publish_image_class_slot_recipes(SpvEmitCtx& ctx);

// While one stands (a thread's emission of one module, which does not change under it), the image writers' pure
// questions are answered once each: a source block's reachable set is found once per (graph, block) in place of one
// walk of the graph per question, and same_lane_bit's search is made once per (module, pair). The answers are the
// walk's and the search's own; outside a scope both are made as asked.
struct ImageQueryScope {
    ImageQueryScope();
    ~ImageQueryScope();
    ImageQueryScope(const ImageQueryScope&) = delete;
    ImageQueryScope& operator=(const ImageQueryScope&) = delete;
    std::map<std::pair<const Cfg*, BlockId>, std::vector<uint64_t>> from;
    std::map<std::pair<const IrModule*, uint64_t>, bool> lane_bits;

  private:
    ImageQueryScope* outer_;
};

} // namespace xlat::ir::image

namespace xlat::ir {
// Production IR -> SPIR-V entry point taking immutable direct-root image-class facts by lifetime-safe span.
bool emit_ir_to_spirv_with_facts(const IrModule& ir, const Cfg& g, const Structure& s, const EmitOptions& opts,
                                 std::span<const RootImageClassFact> root_facts, Output& out);
} // namespace xlat::ir
