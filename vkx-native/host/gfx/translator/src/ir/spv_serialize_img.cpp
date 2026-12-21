// SPIR-V serialization of the Low_Img dialect ops (ir.h, lower_img.cpp).
#include "spv_serialize.h"

#include "../../../range_table.h"
#include "spv_image.h"
#include "spv_mem_impl.h"

#include <bit>
#include <vector>

namespace xlat::ir {

namespace {

using namespace image;

// Indices into LowImgSamplePrep's opaque SPIR-V tuple.
enum PrepSlot : size_t {
    kPrepOffU = 0,
    kPrepBiasF = 1,
    kPrepDrefF = 2,
    kPrepGdx0 = 3,
    kPrepGdx1 = 4,
    kPrepGdx2 = 5,
    kPrepGdy0 = 6,
    kPrepGdy1 = 7,
    kPrepGdy2 = 8,
    kPrepCompF0 = 9,
    kPrepCompF1 = 10,
    kPrepCompF2 = 11,
    kPrepCompF3 = 12,
    kPrepLodF = 13,
    kPrepClampF = 14,
    kPrepCubeDx = 15,
    kPrepCubeDy = 16,
    kPrepCubeDz = 17,
    kPrepCubeSliceF = 18,
    kPrepCubeDpdx = 19,
    kPrepCubeDpdy = 20,
    kPrepGatherCoord = 21,
    kPrepGatherOffV2i = 22,
    kPrepCount = 23,
};

uint32_t load_img_cached(W& w, uint32_t dim, bool arrayed, uint32_t cls, bool storage, uint32_t index,
                         bool non_uniform) {
    SpvEmitCtx& ctx = w.ctx;
    if (ctx.low_img_cache_gen != ctx.cur_gen) {
        ctx.low_img_cache_gen = ctx.cur_gen;
        ctx.low_img_cache.clear();
    }
    for (const auto& e : ctx.low_img_cache) {
        if (e.dim == dim && e.arrayed == arrayed && e.cls == cls && e.storage == storage && e.index == index &&
            e.non_uniform == non_uniform)
            return e.im;
    }
    const Decl decl = w.image_array(dim, arrayed, cls, storage);
    const uint32_t im = w.load_image_nu(decl, index, non_uniform);
    ctx.low_img_cache.push_back({dim, cls, index, im, arrayed, storage, non_uniform});
    return im;
}

bool ser_coord(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const bool mip = (ins.imm & kLowImgCoordMip) != 0;
    const bool a16 = (ins.imm & kLowImgCoordA16) != 0;
    const bool zero_sample = (ins.imm & kLowImgCoordZeroSample) != 0;
    const int ncoords = dim_coord_count(dim);
    const int ncomps = ncoords + (mip ? 1 : 0);
    uint32_t raw[4] = {};
    for (uint8_t k = 0; k < ins.sub && k < 4; k++)
        raw[k] = ctx.val(ins.args[k]);
    uint32_t comps[4] = {};
    for (int k = 0; k < ncomps; k++)
        comps[k] = !a16 ? raw[k] : (k & 1) ? w.shr(raw[k >> 1], 16) : w.band(raw[k >> 1], w.c(0xffff));
    const uint32_t coord = w.int_coord(dim, comps);
    const uint32_t sample = is_msaa_dim(dim) ? w.to_i(comps[ncoords - 1]) : (zero_sample ? w.ci(0) : 0u);
    const uint32_t lod = mip ? w.to_i(comps[ncoords]) : w.ci(0);
    ctx.set_tuple(id, {coord, sample, lod});
    return true;
}

bool ser_load(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
    const bool storage = (ins.imm & kLowImgLoadStorage) != 0;
    const bool d16 = (ins.imm & kLowImgLoadD16) != 0;
    const bool non_uniform = (ins.flags & IF_NonUniform) != 0;
    if (storage)
        ctx.m.capability(spv::CapStorageImageReadWithoutFormat);
    const uint32_t coord = ctx.tuple_elem(ins.args[0], 0);
    const uint32_t sample = ctx.tuple_elem(ins.args[0], 1);
    const uint32_t lod = ctx.tuple_elem(ins.args[0], 2);
    const uint32_t index = ctx.val(ins.args[1]);
    const uint32_t old_last = ins.args[2] ? ctx.val(ins.args[2]) : 0u;

    const uint32_t v4u = w.vec(w.u32, 4), v4i = w.vec(w.i32, 4), v4f = w.vec(w.f32, 4);
    const uint32_t rty = cls == 1 ? v4i : cls == 2 ? v4u : v4f;
    const uint32_t cty = cls == 1 ? w.i32 : cls == 2 ? w.u32 : w.f32;
    const uint32_t im = load_img_cached(w, dim, false, cls, storage, index, non_uniform);
    uint32_t v = 0;
    if (storage) {
        const bool msaa = is_msaa_dim(dim);
        const bool vmm_vis = ctx.vulkan_memory_model &&
                             ((ins.flags & (IF_Glc | IF_Dlc)) || ctx.ir.pops || ctx.ir.uses_image_int64_atomics);
        uint32_t img_ops = msaa ? spv::ImageSample : 0u;
        if (ctx.vulkan_memory_model)
            img_ops |= spv::ImageNonPrivateTexel | (vmm_vis ? spv::ImageMakeTexelVisible : 0u);
        uint32_t ops[5] = {im, coord};
        size_t nops = 2;
        if (img_ops) {
            ops[nops++] = img_ops;
            if (msaa)
                ops[nops++] = sample;
            if (vmm_vis)
                ops[nops++] = w.c(spv::ScopeDevice);
        }
        v = w.m.op(spv::OpImageRead, rty, ops, nops);
    } else {
        v = is_msaa_dim(dim) ? w.m.op(spv::OpImageFetch, rty, {im, coord, spv::ImageSample, sample})
                             : w.m.op(spv::OpImageFetch, rty, {im, coord, spv::ImageLod, lod});
    }

    int chs[4] = {}, ncomp = 0;
    for (int ch = 0; ch < 4; ch++)
        if (dmask >> ch & 1)
            chs[ncomp++] = ch;

    if (!d16 && ncomp == 4) {
        ctx.set_val(id, cls == 2 ? v : w.m.op(spv::OpBitcast, v4u, {v}));
        return true;
    }

    const int ndst = d16 ? (ncomp + 1) / 2 : ncomp;
    uint32_t e[4] = {};
    for (int k = 0; k < ncomp; k++)
        e[k] = w.ext(cty, v, uint32_t(chs[k]));
    std::vector<uint32_t> r(size_t(ndst), 0);
    if (!d16) {
        for (int k = 0; k < ncomp; k++)
            r[size_t(k)] = cls == 2 ? e[k] : w.to_u(e[k]);
    } else {
        uint32_t half[4] = {};
        for (int k = 0; k < ncomp; k++) {
            if (cls == 0) {
                if (k & 1)
                    continue;
                const uint32_t pair = w.pack_f16_rtz(w.to_u(e[k]), k + 1 < ncomp ? w.to_u(e[k + 1]) : w.c(0));
                half[k] = w.band(pair, w.c(0xffff));
                if (k + 1 < ncomp)
                    half[k + 1] = w.shr(pair, 16);
            } else if (cls == 1) {
                const uint32_t cl = w.g(G_SMin, w.i32, {w.g(G_SMax, w.i32, {e[k], w.ci(-32768)}), w.ci(32767)});
                half[k] = w.band(w.to_u(cl), w.c(0xffff));
            } else {
                half[k] = w.g(G_UMin, w.u32, {e[k], w.c(0xffff)});
            }
        }
        for (int p = 0; p < ndst; p++)
            r[size_t(p)] = 2 * p + 1 < ncomp ? w.bor(half[2 * p], w.shl(half[2 * p + 1], 16))
                                             : w.bor(w.band(old_last, w.c(0xffff0000u)), half[2 * p]);
    }
    ctx.set_tuple(id, w.outputs(r));
    return true;
}

bool ser_unpack4(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t v4 = ctx.val(ins.args[0]);
    std::vector<uint32_t> r(ins.nresults, w.c(0));
    for (uint32_t k = 0; k < 4 && k < ins.nresults; k++)
        r[k] = w.ext(w.u32, v4, k);
    ctx.set_tuple(id, r);
    return true;
}

bool ser_store(SpvEmitCtx& ctx, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
    const bool non_uniform = (ins.flags & IF_NonUniform) != 0;
    ctx.m.capability(spv::CapStorageImageWriteWithoutFormat);
    const uint32_t coord = ctx.tuple_elem(ins.args[0], 0);
    const uint32_t sample = ctx.tuple_elem(ins.args[0], 1);
    const uint32_t index = ctx.val(ins.args[1]);
    uint32_t tex_u[4] = {w.c(0), w.c(0), w.c(0), w.c(0)};
    for (uint32_t ch = 0, k = 0; ch < 4; ch++)
        if (dmask >> ch & 1)
            tex_u[ch] = ctx.val(ins.extra[k++]);
    const uint32_t im = load_img_cached(w, dim, false, cls, true, index, non_uniform);
    uint32_t texel = 0;
    if (cls == 0)
        texel = w.make(w.vec(w.f32, 4),
                       {(dmask & 1) ? w.to_f(tex_u[0]) : w.cf(0.0f), (dmask & 2) ? w.to_f(tex_u[1]) : w.cf(0.0f),
                        (dmask & 4) ? w.to_f(tex_u[2]) : w.cf(0.0f), (dmask & 8) ? w.to_f(tex_u[3]) : w.cf(0.0f)});
    else if (cls == 1)
        texel = w.make(w.vec(w.i32, 4),
                       {(dmask & 1) ? w.to_i(tex_u[0]) : w.ci(0), (dmask & 2) ? w.to_i(tex_u[1]) : w.ci(0),
                        (dmask & 4) ? w.to_i(tex_u[2]) : w.ci(0), (dmask & 8) ? w.to_i(tex_u[3]) : w.ci(0)});
    else
        texel = w.make(w.vec(w.u32, 4), {tex_u[0], tex_u[1], tex_u[2], tex_u[3]});
    const bool msaa = is_msaa_dim(dim);
    const bool vmm_avail =
        ctx.vulkan_memory_model && ((ins.flags & (IF_Glc | IF_Dlc)) || ctx.ir.pops || ctx.ir.uses_image_int64_atomics);
    uint32_t img_ops = msaa ? spv::ImageSample : 0u;
    if (ctx.vulkan_memory_model)
        img_ops |= spv::ImageNonPrivateTexel | (vmm_avail ? spv::ImageMakeTexelAvailable : 0u);
    uint32_t ops[6] = {im, coord, texel};
    size_t nops = 3;
    if (img_ops) {
        ops[nops++] = img_ops;
        if (msaa)
            ops[nops++] = sample;
        if (vmm_avail)
            ops[nops++] = w.c(spv::ScopeDevice);
    }
    spv::Module::put(w.m.code, spv::OpImageWrite, ops, nops);
    return true;
}

bool ser_atomic(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const bool is_sint = (ins.imm & kLowImgAtomicSint) != 0;
    const bool wide = (ins.imm & kLowImgAtomicWide) != 0;
    const AtomicOp aop = AtomicOp(ins.sub);
    const bool is_cmp = aop == AtomicOp::CmpSwap;
    const uint32_t coord = ctx.tuple_elem(ins.args[0], 0);
    const uint32_t sample = ctx.tuple_elem(ins.args[0], 1);
    const uint32_t index = ctx.val(ins.args[1]);
    const uint32_t val0 = ctx.val(ins.args[2]);
    const uint32_t val1 = ins.args[3] ? ctx.val(ins.args[3]) : 0u;
    if (wide) {
        const uint32_t v = w.u64_of(val0, val1);
        const Decl decl = w.image_array(dim, false, 2, true, spv::ImgFmtR64ui);
        const uint32_t tp =
            w.m.op(spv::OpImageTexelPointer, w.m.t_ptr(spv::Image, w.u64), {w.image_ptr(decl, index), coord, sample});
        if (ins.flags & IF_NonUniform)
            w.m.decorate(tp, spv::DecNonUniform);
        const uint32_t old = w.m.op(spv::OpAtomicUMax, w.u64, {tp, w.c(1), w.c(0), v});
        if (ins.ty == Ty::Tuple) {
            const std::vector<uint32_t> out = {
                w.m.op(spv::OpUConvert, w.u32, {old}),
                w.m.op(spv::OpUConvert, w.u32, {w.op(spv::OpShiftRightLogical, old, w.c(32), w.u64)})};
            ctx.set_tuple(id, w.outputs(out));
        }
        return true;
    }
    const Decl decl = w.image_array(dim, false, is_sint ? 1u : 2u, true, is_sint ? spv::ImgFmtR32i : spv::ImgFmtR32ui);
    const uint32_t ty = is_sint ? w.i32 : w.u32;
    const uint32_t tp =
        w.m.op(spv::OpImageTexelPointer, w.m.t_ptr(spv::Image, ty), {w.image_ptr(decl, index), coord, sample});
    if (ins.flags & IF_NonUniform)
        w.m.decorate(tp, spv::DecNonUniform);
    const uint32_t v0 = is_sint ? w.to_i(val0) : val0;
    uint32_t r = 0;
    if (is_cmp) {
        r = w.m.op(spv::OpAtomicCompareExchange, ty, {tp, w.c(1), w.c(0), w.c(0), v0, is_sint ? w.to_i(val1) : val1});
    } else {
        const uint16_t o = aop == AtomicOp::Add    ? spv::OpAtomicIAdd
                           : aop == AtomicOp::Or   ? spv::OpAtomicOr
                           : aop == AtomicOp::UMin ? spv::OpAtomicUMin
                                                   : spv::OpAtomicUMax;
        r = w.m.op(o, ty, {tp, w.c(1), w.c(0), v0});
    }
    if (ins.ty == Ty::Tuple)
        ctx.set_tuple(id, w.outputs({is_sint ? w.to_u(r) : r}));
    return true;
}

bool ser_resinfo(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
    const uint32_t nf_enc = uint32_t(ins.imm >> kLowImgResNullShift) & 3u;
    const int null_fmt_st = nf_enc == 1u ? 0 : nf_enc == 2u ? 1 : -1;
    const uint16_t tmask = uint16_t((ins.imm >> kLowImgResTmaskShift) & 0xffffu);

    const uint32_t mip = ctx.val(ins.args[0]);
    const uint32_t w1 = ctx.val(ins.args[1]);
    const uint32_t w2 = ctx.val(ins.args[2]);
    const uint32_t w3 = ctx.val(ins.args[3]);
    const uint32_t w4 = ctx.val(ins.extra[0]);
    const uint32_t w5 = ctx.val(ins.extra[1]);

    auto umax = [&](uint32_t a, uint32_t b) { return w.g(G_UMax, w.u32, {a, b}); };
    auto umin = [&](uint32_t a, uint32_t b) { return w.g(G_UMin, w.u32, {a, b}); };
    auto add = [&](uint32_t a, uint32_t b) { return w.op(spv::OpIAdd, a, b); };
    auto sub = [&](uint32_t a, uint32_t b) { return w.op(spv::OpISub, a, b); };

    const int msaa_st = mask_pred_state(tmask, 0xc000u);
    const int layered_st = mask_pred_state(tmask, (1u << 11) | (1u << 12) | (1u << 13) | (1u << 15));
    const int is_1d_st = mask_pred_state(tmask, (1u << 8) | (1u << 12));
    const int is_3d_st = mask_pred_state(tmask, 1u << 10);
    const int is_cube_st = mask_pred_state(tmask, 1u << 11);
    const int buf_typ_st = mask_pred_state(tmask, 0x00ffu);
    const uint32_t null_fmt = null_fmt_st >= 0 ? w.m.c_bool(null_fmt_st != 0) : [&] {
        const uint32_t fmt = w.bits(w1, 20, 0x1ff);
        return w.lor(w.lor(w.eq(fmt, w.c(0)), w.eq(fmt, w.c(155))),
                     w.lor(w.ult(sub(fmt, w.c(78)), w.c(50)), w.ule(w.c(294), fmt)));
    }();
    const bool need_typ =
        msaa_st < 0 || layered_st < 0 || is_1d_st < 0 || is_3d_st < 0 || is_cube_st < 0 || buf_typ_st < 0;
    const uint32_t typ = need_typ ? w.shr(w3, 28) : 0;
    const uint32_t msaa = msaa_st >= 0 ? w.m.c_bool(msaa_st != 0) : w.ule(w.c(14), typ);
    const uint32_t base = w.bits(w3, 12, 0xf);
    const uint32_t last = umin(w.bits(w3, 16, 0xf), w.c(14));
    const uint32_t span = sub(last, base);
    const uint32_t non_msaa_levels = w.sel(w.ule(base, add(last, w.c(1))), add(span, w.c(1)), w.c(15));
    const uint32_t levels = msaa_st == 1   ? w.c(1)
                            : msaa_st == 0 ? non_msaa_levels
                                           : w.sel(msaa, w.c(1), non_msaa_levels);
    const uint32_t in_levels = msaa_st == 1   ? w.land(w.eq(mip, w.c(0)), w.ult(base, w.c(15)))
                               : msaa_st == 0 ? w.land(w.ule(base, last), w.ule(mip, span))
                                              : w.sel(msaa, w.land(w.eq(mip, w.c(0)), w.ult(base, w.c(15))),
                                                      w.land(w.ule(base, last), w.ule(mip, span)), w.b1);
    const uint32_t lvl = msaa_st == 1   ? w.c(0)
                         : msaa_st == 0 ? w.sel(in_levels, add(base, mip), w.c(0))
                                        : w.sel(w.land(in_levels, w.lnot(msaa)), add(base, mip), w.c(0));
    const uint32_t ok = w.land(in_levels, w.ule(w.bits(w1, 16, 0xf), add(base, w.sel(in_levels, mip, w.c(0)))));
    const uint32_t corner = w.ne(w.bits(w5, 23, 1), w.c(0));
    auto size = [&](uint32_t n) {
        const uint32_t plain = umax(w.op(spv::OpShiftRightLogical, n, lvl), w.c(1));
        const uint32_t up = umax(add(w.op(spv::OpShiftRightLogical, sub(n, w.c(1)), lvl), w.c(1)), umin(n, w.c(2)));
        return w.sel(ok, w.sel(corner, up, plain), w.c(0));
    };
    const uint32_t width = add(w.bor(w.shr(w1, 30), w.shl(w.bits(w2, 0, 0xfff), 2)), w.c(1));
    const uint32_t height = add(w.bits(w2, 14, 0x3fff), w.c(1));
    const uint32_t last_arr = w.bits(w4, 0, 0x1fff), base_arr = w.bits(w4, 16, 0x1fff);
    const uint32_t depth = add(last_arr, w.c(1));
    const uint32_t range = add(sub(last_arr, base_arr), w.c(1));
    const uint32_t has_range = w.ult(base_arr, last_arr);
    const uint32_t cube_or_one = is_cube_st == 1   ? w.c(6)
                                 : is_cube_st == 0 ? w.c(1)
                                                   : w.sel(w.eq(typ, w.c(11)), w.c(6), w.c(1));
    const uint32_t layered_cnt = w.sel(has_range, range, cube_or_one);
    const uint32_t count =
        layered_st == 1 ? layered_cnt
        : layered_st == 0
            ? w.c(1)
            : w.sel(w.lor(w.lor(w.eq(typ, w.c(11)), w.eq(typ, w.c(12))), w.lor(w.eq(typ, w.c(13)), w.eq(typ, w.c(15)))),
                    layered_cnt, w.c(1));
    const bool reports_layers = dim != 0 && dim != 1 && dim != 6;
    const uint32_t layers = reports_layers ? w.sel(ok, count, w.c(0)) : w.c(0);
    const uint32_t slices = w.sel(ok, w.sel(has_range, range, w.c(1)), w.c(0));
    const uint32_t third_3d = w.sel(w.ne(w.bits(w5, 0, 1), w.c(0)), slices, size(depth));
    const uint32_t ch1 = is_1d_st == 1   ? layers
                         : is_1d_st == 0 ? size(height)
                                         : w.sel(w.lor(w.eq(typ, w.c(8)), w.eq(typ, w.c(12))), layers, size(height));
    const uint32_t ch2_non1d = is_3d_st == 1   ? third_3d
                               : is_3d_st == 0 ? layers
                                               : w.sel(w.eq(typ, w.c(10)), third_3d, layers);
    const uint32_t ch2 = is_1d_st == 1   ? w.c(0)
                         : is_1d_st == 0 ? ch2_non1d
                                         : w.sel(w.lor(w.eq(typ, w.c(8)), w.eq(typ, w.c(12))), w.c(0), ch2_non1d);
    const uint32_t ch_val[4] = {size(width), ch1, ch2, levels};
    const int keep_st = (buf_typ_st == 0 || null_fmt_st == 1) ? 0 : (buf_typ_st == 1 && null_fmt_st == 0) ? 1 : -1;
    const uint32_t keep = keep_st >= 0 ? w.m.c_bool(keep_st != 0) : w.land(w.ult(typ, w.c(8)), w.lnot(null_fmt));
    const uint32_t one_zero = keep_st == 1   ? w.m.c_bool(false)
                              : keep_st == 0 ? w.ne(w.bits(w5, 24, 1), w.c(0))
                                             : w.land(w.lnot(keep), w.ne(w.bits(w5, 24, 1), w.c(0)));
    std::vector<uint32_t> out;
    for (uint32_t ch = 0; ch < 4; ch++) {
        if (!(dmask >> ch & 1))
            continue;
        const uint32_t old = ctx.val(ins.extra[2u + out.size()]);
        const uint32_t after_null = null_fmt_st == 1   ? w.c(0)
                                    : null_fmt_st == 0 ? ch_val[ch]
                                                       : w.sel(null_fmt, w.c(0), ch_val[ch]);
        const uint32_t after_oz = keep_st == 1 ? old : w.sel(one_zero, out.empty() ? w.c(0) : old, after_null);
        out.push_back(keep_st == 1 ? old : keep_st == 0 ? after_oz : w.sel(keep, old, after_oz));
    }
    ctx.set_tuple(id, w.outputs(out));
    return true;
}

bool ser_sampler(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    w.exec_all = ins.extra.empty();
    if (!w.exec_all)
        w.exec = ctx.val(ins.extra[0]);
    const IrModule::LowSamplerPlan& plan = ctx.ir.low_samplers[size_t(ins.imm)];
    if (!plan.loaded && plan.literals.size() == 1) {
        ctx.set_val(id, w.literal_sampler(plan.literals[0].w));
        return true;
    }
    if (plan.literals.empty()) {
        ctx.set_val(id, w.loaded_sampler(w.band(ctx.val(ins.args[3]), w.c(0xfff))));
        return true;
    }
    uint32_t sv[4] = {};
    for (int k = 0; k < 4; k++)
        sv[k] = ctx.val(ins.args[k]);
    uint32_t first = 0;
    for (size_t t = 0; t < plan.literals.size(); t++) {
        const uint32_t sc = w.literal_sampler(plan.literals[t].w);
        if (t == 0)
            first = sc;
    }
    const uint32_t nmatch = plan.loaded ? 3u : 4u;
    uint32_t idx = plan.loaded ? w.c(0) : first;
    for (size_t s = 0; s < ctx.desc.samplers.size(); s++) {
        const uint32_t* lw = ctx.desc.samplers[s].words;
        uint32_t hit = w.eq(sv[0], w.c(lw[0]));
        for (uint32_t k = 1; k < nmatch; k++)
            hit = w.land(hit, w.eq(sv[k], w.c(lw[k])));
        idx = w.sel(hit, w.cached("image.spec." + std::to_string(s)), idx);
    }
    if (plan.loaded) {
        const uint32_t li = w.band(sv[3], w.c(0xfff));
        idx = w.loaded_sampler(w.sel(w.ne(li, w.c(0)), li, idx));
    }
    ctx.set_val(id, idx);
    return true;
}

bool ser_sample_prep(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const SampleSpec sp = sample_spec(ImgSampleKind(ins.sub));
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const bool a16 = (ins.imm & kLowImgPrepA16) != 0;
    const bool qd_imp = (ins.imm & kLowImgPrepQdImp) != 0;
    std::vector<uint32_t> raw;
    raw.reserve(ins.extra.size());
    for (ValueId v : ins.extra)
        raw.push_back(ctx.val(v));

    int pos = 0;
    const uint32_t off_u = sp.o ? raw[size_t(pos++)] : 0;
    const uint32_t bias_f = sp.b ? w.to_f(a16 ? w.f16_to_f32(raw[size_t(pos)]) : raw[size_t(pos)]) : 0;
    pos += sp.b;
    const uint32_t dref_f = sp.c ? w.to_f(raw[size_t(pos++)]) : 0;

    uint32_t gdx[3] = {}, gdy[3] = {};
    const int ng = (sp.d || qd_imp) ? dim_grad_count(dim) / 2 : 0;
    if (sp.d) {
        if (a16) {
            const int gw_half = (ng + 1) / 2;
            for (int k = 0; k < ng; k++) {
                uint32_t hx = raw[size_t(pos + k / 2)], hy = raw[size_t(pos + gw_half + k / 2)];
                if (k & 1) {
                    hx = w.shr(hx, 16);
                    hy = w.shr(hy, 16);
                }
                gdx[k] = w.to_f(w.f16_to_f32(hx));
                gdy[k] = w.to_f(w.f16_to_f32(hy));
            }
            pos += gw_half * 2;
        } else {
            for (int k = 0; k < ng; k++) {
                gdx[k] = w.to_f(raw[size_t(pos + k)]);
                gdy[k] = w.to_f(raw[size_t(pos + ng + k)]);
            }
            pos += ng * 2;
        }
    }
    const int ncoord = dim_coord_count(dim);
    const int ncomps = ncoord + int(sp.l || sp.cl);
    uint32_t comp_f[4] = {};
    for (int k = 0; k < ncomps; k++) {
        if (a16) {
            uint32_t h = raw[size_t(pos + k / 2)];
            if (k & 1)
                h = w.shr(h, 16);
            comp_f[k] = w.to_f(w.f16_to_f32(h));
        } else {
            comp_f[k] = w.to_f(raw[size_t(pos + k)]);
        }
    }
    const uint32_t lod_f = sp.l ? comp_f[ncoord] : w.cf(0.0f);
    const uint32_t clamp_f = sp.cl ? comp_f[ncoord] : 0;
    if (qd_imp)
        quad_grads(w, dim, comp_f, gdx, gdy, sp.b ? bias_f : 0);

    std::vector<uint32_t> bundle(kPrepCount, 0);
    bundle[kPrepOffU] = off_u;
    bundle[kPrepBiasF] = bias_f;
    bundle[kPrepDrefF] = dref_f;
    bundle[kPrepGdx0] = gdx[0], bundle[kPrepGdx1] = gdx[1], bundle[kPrepGdx2] = gdx[2];
    bundle[kPrepGdy0] = gdy[0], bundle[kPrepGdy1] = gdy[1], bundle[kPrepGdy2] = gdy[2];
    bundle[kPrepCompF0] = comp_f[0], bundle[kPrepCompF1] = comp_f[1], bundle[kPrepCompF2] = comp_f[2],
    bundle[kPrepCompF3] = comp_f[3];
    bundle[kPrepLodF] = lod_f;
    bundle[kPrepClampF] = clamp_f;
    if (dim == 3) {
        const CubeProj cp = inverse_cube(w, comp_f[0], comp_f[1], comp_f[2]);
        bundle[kPrepCubeDx] = cp.dx;
        bundle[kPrepCubeDy] = cp.dy;
        bundle[kPrepCubeDz] = cp.dz;
        bundle[kPrepCubeSliceF] = cp.slice_f;
        if (!sp.gather && (sp.d || qd_imp)) {
            bundle[kPrepCubeDpdx] = cube_grad(w, cp, gdx[0], gdx[1]);
            bundle[kPrepCubeDpdy] = cube_grad(w, cp, gdy[0], gdy[1]);
        }
    }
    if (sp.gather && !sp.l) {
        if (sp.o) {
            w.m.capability(spv::CapImageGatherExtended);
            bundle[kPrepGatherOffV2i] = w.make(w.vec(w.i32, 2), {w.unpack_s6(off_u, 0), w.unpack_s6(off_u, 8)});
        }
        if (dim != 3) {
            bundle[kPrepGatherCoord] = dim == 5 ? w.make(w.vec(w.f32, 3), {comp_f[0], comp_f[1], comp_f[2]})
                                                : w.make(w.vec(w.f32, 2), {comp_f[0], comp_f[1]});
        }
    }
    ctx.set_tuple(id, bundle);
    return true;
}

bool ser_quad_any(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const uint32_t exec = ctx.val(ins.args[0]);
    if (!ctx.ir.compute_shell || ctx.ir.stage == Stage::compute) {
        if (ctx.ir.stage == Stage::compute)
            quad_derivatives(ctx);
        ctx.set_val(id, w.m.op(spv::OpGroupNonUniformQuadAnyKHR, w.b1, {exec}));
        return true;
    }
    w.m.capability(spv::CapGroupNonUniform);
    w.m.capability(spv::CapGroupNonUniformQuad);
    const uint32_t u = w.sel(exec, w.c(1), w.c(0));
    const uint32_t s0 = w.m.op(spv::OpGroupNonUniformQuadSwap, w.u32, {w.c(spv::ScopeSubgroup), u, w.c(0)});
    const uint32_t s1 = w.m.op(spv::OpGroupNonUniformQuadSwap, w.u32, {w.c(spv::ScopeSubgroup), u, w.c(1)});
    const uint32_t s2 = w.m.op(spv::OpGroupNonUniformQuadSwap, w.u32, {w.c(spv::ScopeSubgroup), u, w.c(2)});
    ctx.set_val(id, w.ne(w.bor(w.bor(u, s0), w.bor(s1, s2)), w.c(0)));
    return true;
}

bool ser_quad_active(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    w.m.capability(spv::CapGroupNonUniform);
    w.m.capability(spv::CapGroupNonUniformQuad);
    const uint32_t exec = ctx.val(ins.args[0]);
    const uint32_t val = ctx.val(ins.args[1]);
    const uint32_t sg = w.c(spv::ScopeSubgroup);
    // Zero inactive lanes first, then propagate horizontally and vertically across the 2x2 quad:
    // active lanes keep their own value, inactive helper lanes inherit an active quad neighbor's value,
    // and an all-inactive quad yields 0 (the null descriptor slot).
    const uint32_t v0 = w.sel(exec, val, w.c(0));
    const uint32_t eh = w.m.op(spv::OpGroupNonUniformQuadSwap, w.b1, {sg, exec, w.c(0)});
    const uint32_t vh = w.m.op(spv::OpGroupNonUniformQuadSwap, w.u32, {sg, v0, w.c(0)});
    const uint32_t e1 = w.lor(exec, eh);
    const uint32_t v1 = w.sel(exec, v0, vh);
    const uint32_t vv = w.m.op(spv::OpGroupNonUniformQuadSwap, w.u32, {sg, v1, w.c(1)});
    ctx.set_val(id, w.sel(e1, v1, vv));
    return true;
}

bool ser_sample(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const SampleSpec sp = sample_spec(ImgSampleKind(ins.sub));
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
    const bool arrayed = (ins.imm & kLowImgSampleArrayed) != 0;
    const bool d16 = (ins.imm & kLowImgSampleD16) != 0;
    const bool native_imp = (ins.imm & kLowImgSampleNativeImp) != 0;
    const bool qd_imp = (ins.imm & kLowImgSampleQdImp) != 0;
    const int32_t const_off[3] = {
        int8_t(uint8_t(ins.imm >> kLowImgSampleOffXShift)),
        int8_t(uint8_t(ins.imm >> kLowImgSampleOffYShift)),
        int8_t(uint8_t(ins.imm >> kLowImgSampleOffZShift)),
    };
    if (native_imp)
        quad_derivatives(ctx);
    if (sp.cl)
        w.m.capability(spv::CapMinLod);
    if (sp.get_lod)
        w.m.capability(spv::CapImageQuery);

    const ValueId prep = ins.args[0];
    const uint32_t bias_f = ctx.tuple_elem(prep, kPrepBiasF);
    const uint32_t dref_f = ctx.tuple_elem(prep, kPrepDrefF);
    const uint32_t gdx[3] = {ctx.tuple_elem(prep, kPrepGdx0), ctx.tuple_elem(prep, kPrepGdx1),
                             ctx.tuple_elem(prep, kPrepGdx2)};
    const uint32_t gdy[3] = {ctx.tuple_elem(prep, kPrepGdy0), ctx.tuple_elem(prep, kPrepGdy1),
                             ctx.tuple_elem(prep, kPrepGdy2)};
    const uint32_t comp_f[4] = {ctx.tuple_elem(prep, kPrepCompF0), ctx.tuple_elem(prep, kPrepCompF1),
                                ctx.tuple_elem(prep, kPrepCompF2), ctx.tuple_elem(prep, kPrepCompF3)};
    const uint32_t lod_f = ctx.tuple_elem(prep, kPrepLodF);
    const uint32_t clamp_f = ctx.tuple_elem(prep, kPrepClampF);

    const uint32_t index = ctx.val(ins.args[1]);
    const uint32_t sidx = ctx.val(ins.args[2]);
    const uint32_t old_last = ins.args[3] ? ctx.val(ins.args[3]) : 0u;
    const uint32_t samp_w1 = ins.extra.size() >= 2 ? ctx.val(ins.extra[0]) : 0u;
    const uint32_t samp_w2 = ins.extra.size() >= 2 ? ctx.val(ins.extra[1]) : 0u;
    const uint32_t v2f = w.vec(w.f32, 2), v3f = w.vec(w.f32, 3), v4f = w.vec(w.f32, 4);

    auto const_offset = [&]() -> uint32_t {
        const int n = (dim == 0 || dim == 4) ? 1 : dim == 2 ? 3 : 2;
        if (n == 1)
            return w.ci(const_off[0]);
        std::vector<uint32_t> vec_w{w.vec(w.i32, uint32_t(n))};
        for (int k = 0; k < n; k++)
            vec_w.push_back(w.ci(const_off[k]));
        return w.m.intern(spv::OpConstantComposite, vec_w.data(), vec_w.size(), true);
    };

    const Decl decl = w.image_array(dim, arrayed, 0, false);
    const uint32_t img = w.load_image(decl, index);
    const uint32_t si = w.sampled(decl, img, w.load_sampler(sidx));
    uint32_t coord = 0, dpdx = 0, dpdy = 0;
    if (dim == 3) {
        const uint32_t dx = ctx.tuple_elem(prep, kPrepCubeDx);
        const uint32_t dy = ctx.tuple_elem(prep, kPrepCubeDy);
        const uint32_t dz = ctx.tuple_elem(prep, kPrepCubeDz);
        coord = arrayed ? w.make(v4f, {dx, dy, dz, ctx.tuple_elem(prep, kPrepCubeSliceF)}) : w.make(v3f, {dx, dy, dz});
        dpdx = ctx.tuple_elem(prep, kPrepCubeDpdx);
        dpdy = ctx.tuple_elem(prep, kPrepCubeDpdy);
    } else {
        const int ncoord = dim_coord_count(dim);
        coord = ncoord == 1   ? comp_f[0]
                : ncoord == 2 ? w.make(v2f, {comp_f[0], comp_f[1]})
                              : w.make(v3f, {comp_f[0], comp_f[1], comp_f[2]});
        const int ng = (sp.d || qd_imp) ? dim_grad_count(dim) / 2 : 0;
        if (ng == 1) {
            dpdx = gdx[0], dpdy = gdy[0];
        } else if (ng == 2) {
            dpdx = w.make(v2f, {gdx[0], gdx[1]}), dpdy = w.make(v2f, {gdy[0], gdy[1]});
        } else if (ng == 3) {
            dpdx = w.make(v3f, {gdx[0], gdx[1], gdx[2]}), dpdy = w.make(v3f, {gdy[0], gdy[1], gdy[2]});
        }
    }

    uint32_t res = 0;
    if (qd_imp && sp.get_lod) {
        res = quad_get_lod(w, dim, arrayed, img, gdx, gdy, samp_w1, samp_w2);
    } else if (qd_imp && sp.o) {
        res = w.m.op(spv::OpImageSampleExplicitLod, v4f,
                     {si, coord, spv::ImageGrad | spv::ImageConstOffset, dpdx, dpdy, const_offset()});
    } else if (qd_imp) {
        res = w.m.op(spv::OpImageSampleExplicitLod, v4f, {si, coord, spv::ImageGrad, dpdx, dpdy});
    } else if (sp.get_lod) {
        const uint32_t q = w.m.op(spv::OpImageQueryLod, v2f, {si, coord});
        res = w.make(v4f, {w.ext(w.f32, q, 0), w.ext(w.f32, q, 1), w.cf(0.0f), w.cf(0.0f)});
    } else if (sp.imp && sp.b) {
        res = w.m.op(spv::OpImageSampleImplicitLod, v4f, {si, coord, spv::ImageBias, bias_f});
    } else if (sp.imp && sp.o) {
        res = w.m.op(spv::OpImageSampleImplicitLod, v4f, {si, coord, spv::ImageConstOffset, const_offset()});
    } else if (sp.imp) {
        res = w.m.op(spv::OpImageSampleImplicitLod, v4f, {si, coord});
    } else if (sp.c) {
        res = w.m.op(spv::OpImageSampleDrefExplicitLod, w.f32, {si, coord, dref_f, spv::ImageLod, lod_f});
    } else if (sp.d && sp.cl) {
        res = w.m.op(spv::OpImageSampleExplicitLod, v4f,
                     {si, coord, spv::ImageGrad | spv::ImageMinLod, dpdx, dpdy, clamp_f});
    } else if (sp.d) {
        res = w.m.op(spv::OpImageSampleExplicitLod, v4f, {si, coord, spv::ImageGrad, dpdx, dpdy});
    } else {
        res = w.m.op(spv::OpImageSampleExplicitLod, v4f, {si, coord, spv::ImageLod, lod_f});
    }

    std::vector<uint32_t> vals;
    for (uint32_t ch = 0; ch < 4; ch++)
        if (dmask >> ch & 1)
            vals.push_back(sp.c ? (ch == 0   ? w.to_u(res)
                                   : ch == 3 ? w.c(0x3f800000)
                                             : w.c(0))
                                : w.to_u(w.ext(w.f32, res, ch)));
    if (!d16) {
        ctx.set_tuple(id, w.outputs(vals));
        return true;
    }
    std::vector<uint32_t> out;
    for (size_t j = 0; j < vals.size(); j += 2) {
        const uint32_t lo = w.f32_to_f16_rne(vals[j]);
        out.push_back(j + 1 < vals.size() ? w.bor(lo, w.shl(w.f32_to_f16_rne(vals[j + 1]), 16))
                                          : w.bor(lo, w.band(old_last, w.c(0xffff0000u))));
    }
    ctx.set_tuple(id, w.outputs(out));
    return true;
}

bool ser_gather(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    W w(ctx, ins, false);
    const SampleSpec sp = sample_spec(ImgSampleKind(ins.sub));
    const uint32_t dim = uint32_t(ins.imm & 7u);
    const uint32_t dmask = uint32_t(ins.imm >> kLowImgDmaskShift) & 0xfu;
    const uint32_t cls = uint32_t(ins.imm >> kLowImgClsShift) & 3u;
    const bool arrayed = (ins.imm & kLowImgGatherArrayed) != 0;
    const bool d16 = (ins.imm & kLowImgGatherD16) != 0;
    const uint32_t comp = uint32_t(std::countr_zero(dmask));

    const ValueId prep = ins.args[0];
    const uint32_t off_u = ctx.tuple_elem(prep, kPrepOffU);
    const uint32_t comp_f[3] = {ctx.tuple_elem(prep, kPrepCompF0), ctx.tuple_elem(prep, kPrepCompF1),
                                ctx.tuple_elem(prep, kPrepCompF2)};
    const uint32_t lod_f = ctx.tuple_elem(prep, kPrepLodF);
    const uint32_t index = ctx.val(ins.args[1]);
    const uint32_t sidx = ctx.val(ins.args[2]);
    const uint32_t v2f = w.vec(w.f32, 2), v3f = w.vec(w.f32, 3), v4f = w.vec(w.f32, 4);
    const uint32_t v2i = w.vec(w.i32, 2), v3i = w.vec(w.i32, 3), v4i = w.vec(w.i32, 4), v4u = w.vec(w.u32, 4);
    const uint32_t ox_i = sp.o ? w.unpack_s6(off_u, 0) : 0;
    const uint32_t oy_i = sp.o ? w.unpack_s6(off_u, 8) : 0;

    auto pack_d16 = [&](const std::vector<uint32_t>& vals) -> std::vector<uint32_t> {
        if (cls == 0)
            return {w.bor(w.f32_to_f16_rne(vals[0]), w.shl(w.f32_to_f16_rne(vals[1]), 16)),
                    w.bor(w.f32_to_f16_rne(vals[2]), w.shl(w.f32_to_f16_rne(vals[3]), 16))};
        auto lo16 = [&](uint32_t v) { return w.band(v, w.c(0xffff)); };
        return {w.bor(lo16(vals[0]), w.shl(lo16(vals[1]), 16)), w.bor(lo16(vals[2]), w.shl(lo16(vals[3]), 16))};
    };

    const Decl decl = w.image_array(dim, arrayed, cls, false);
    if (sp.l) {
        w.m.capability(spv::CapImageQuery);
        const uint32_t samp_w0 = ctx.val(ins.args[3]);
        const uint32_t ox_f = sp.o ? w.m.op(OpConvertSToF, w.f32, {ox_i}) : 0;
        const uint32_t oy_f = sp.o ? w.m.op(OpConvertSToF, w.f32, {oy_i}) : 0;
        const uint32_t slice_f = dim == 5 ? comp_f[2] : 0;
        const uint32_t wrap_x = w.eq(w.band(samp_w0, w.c(7)), w.c(0));
        const uint32_t wrap_y = w.eq(w.bits(samp_w0, 3, 7), w.c(0));

        const uint32_t img = w.load_image(decl, index);
        const uint32_t levels = w.m.op(spv::OpImageQueryLevels, w.u32, {img});
        const uint32_t max_lv_u =
            w.sel(w.cmp(spv::OpUGreaterThan, levels, w.c(0)), w.op(spv::OpISub, levels, w.c(1)), w.c(0));
        const uint32_t max_lv_f = w.m.op(spv::OpConvertUToF, w.f32, {max_lv_u});
        const uint32_t lv_r = w.g(G_Floor, w.f32, {w.fop(spv::OpFAdd, lod_f, w.cf(0.5f))});
        const uint32_t lv_cl = w.g(G_FMin, w.f32, {w.g(G_FMax, w.f32, {lv_r, w.cf(0.0f)}), max_lv_f});
        const uint32_t lv_i = w.m.op(OpConvertFToS, w.i32, {lv_cl});
        const uint32_t sz = w.m.op(spv::OpImageQuerySizeLod, dim == 5 ? w.vec(w.u32, 3) : w.vec(w.u32, 2), {img, lv_i});
        const uint32_t w_u = w.ext(w.u32, sz, 0), h_u = w.ext(w.u32, sz, 1);
        const uint32_t fw = w.m.op(spv::OpConvertUToF, w.f32, {w_u});
        const uint32_t fh = w.m.op(spv::OpConvertUToF, w.f32, {h_u});
        uint32_t i0_f = w.g(G_Floor, w.f32, {w.fop(spv::OpFSub, w.fop(spv::OpFMul, comp_f[0], fw), w.cf(0.5f))});
        uint32_t j0_f = w.g(G_Floor, w.f32, {w.fop(spv::OpFSub, w.fop(spv::OpFMul, comp_f[1], fh), w.cf(0.5f))});
        if (sp.o) {
            i0_f = w.fop(spv::OpFAdd, i0_f, ox_f);
            j0_f = w.fop(spv::OpFAdd, j0_f, oy_f);
        }
        std::vector<uint32_t> vals(4);
        if (cls == 0) {
            const uint32_t si = w.sampled(decl, img, w.load_sampler(sidx));
            const uint32_t u0 = w.fop(OpFDiv, w.fop(spv::OpFAdd, i0_f, w.cf(0.5f)), fw);
            const uint32_t u1 = w.fop(OpFDiv, w.fop(spv::OpFAdd, i0_f, w.cf(1.5f)), fw);
            const uint32_t v0 = w.fop(OpFDiv, w.fop(spv::OpFAdd, j0_f, w.cf(0.5f)), fh);
            const uint32_t v1 = w.fop(OpFDiv, w.fop(spv::OpFAdd, j0_f, w.cf(1.5f)), fh);
            const uint32_t ux[4] = {u0, u1, u1, u0}, vy[4] = {v1, v1, v0, v0};
            for (int q = 0; q < 4; q++) {
                const uint32_t coord = dim == 5 ? w.make(v3f, {ux[q], vy[q], slice_f}) : w.make(v2f, {ux[q], vy[q]});
                const uint32_t s = w.m.op(spv::OpImageSampleExplicitLod, v4f, {si, coord, spv::ImageLod, lv_cl});
                vals[size_t(q)] = w.to_u(w.ext(w.f32, s, comp));
            }
        } else {
            const uint32_t rty = cls == 1 ? v4i : v4u, cty = cls == 1 ? w.i32 : w.u32;
            const uint32_t w_i = w.to_i(w_u), h_i = w.to_i(h_u);
            const uint32_t wm1 = w.m.op(spv::OpISub, w.i32, {w_i, w.ci(1)});
            const uint32_t hm1 = w.m.op(spv::OpISub, w.i32, {h_i, w.ci(1)});
            const uint32_t i0_i = w.m.op(OpConvertFToS, w.i32, {i0_f});
            const uint32_t j0_i = w.m.op(OpConvertFToS, w.i32, {j0_f});
            const uint32_t i1_i = w.m.op(spv::OpIAdd, w.i32, {i0_i, w.ci(1)});
            const uint32_t j1_i = w.m.op(spv::OpIAdd, w.i32, {j0_i, w.ci(1)});
            auto addr_c = [&](uint32_t xv, uint32_t lim, uint32_t lim_m1, uint32_t is_wrap) {
                return w.sel(is_wrap, w.m.op(OpSMod, w.i32, {xv, lim}), w.g(G_SClamp, w.i32, {xv, w.ci(0), lim_m1}),
                             w.i32);
            };
            const uint32_t ix0 = addr_c(i0_i, w_i, wm1, wrap_x), ix1 = addr_c(i1_i, w_i, wm1, wrap_x);
            const uint32_t jy0 = addr_c(j0_i, h_i, hm1, wrap_y), jy1 = addr_c(j1_i, h_i, hm1, wrap_y);
            uint32_t sl_i = 0;
            if (dim == 5) {
                const uint32_t lay_m1 = w.m.op(spv::OpISub, w.i32, {w.to_i(w.ext(w.u32, sz, 2)), w.ci(1)});
                const uint32_t sr = w.g(G_Floor, w.f32, {w.fop(spv::OpFAdd, slice_f, w.cf(0.5f))});
                sl_i = w.g(G_SClamp, w.i32, {w.m.op(OpConvertFToS, w.i32, {sr}), w.ci(0), lay_m1});
            }
            const uint32_t qx[4] = {ix0, ix1, ix1, ix0}, qy[4] = {jy1, jy1, jy0, jy0};
            for (int q = 0; q < 4; q++) {
                const uint32_t ic = dim == 5 ? w.make(v3i, {qx[q], qy[q], sl_i}) : w.make(v2i, {qx[q], qy[q]});
                const uint32_t e = w.ext(cty, w.m.op(spv::OpImageFetch, rty, {img, ic, spv::ImageLod, lv_i}), comp);
                vals[size_t(q)] = cls == 2 ? e : w.to_u(e);
            }
        }
        ctx.set_tuple(id, w.outputs(d16 ? pack_d16(vals) : vals));
        return true;
    }

    // image_gather4_lz / _lz_o
    const uint32_t off_v2i = sp.o ? ctx.tuple_elem(prep, kPrepGatherOffV2i) : 0u;
    uint32_t coord = 0;
    if (dim == 3) {
        const uint32_t dx = ctx.tuple_elem(prep, kPrepCubeDx);
        const uint32_t dy = ctx.tuple_elem(prep, kPrepCubeDy);
        const uint32_t dz = ctx.tuple_elem(prep, kPrepCubeDz);
        coord = arrayed ? w.make(v4f, {dx, dy, dz, ctx.tuple_elem(prep, kPrepCubeSliceF)}) : w.make(v3f, {dx, dy, dz});
    } else {
        coord = ctx.tuple_elem(prep, kPrepGatherCoord);
    }
    const uint32_t si = w.sampled(decl, w.load_image(decl, index), w.load_sampler(sidx));
    const uint32_t rty = cls == 1 ? v4i : cls == 2 ? v4u : v4f;
    const uint32_t res = sp.o ? w.m.op(spv::OpImageGather, rty, {si, coord, w.c(comp), spv::ImageOffset, off_v2i})
                              : w.m.op(spv::OpImageGather, rty, {si, coord, w.c(comp)});
    const uint32_t res_u = cls == 2 ? res : w.m.op(spv::OpBitcast, v4u, {res});
    if (!d16) {
        ctx.set_val(id, res_u);
        return true;
    }
    std::vector<uint32_t> vals(4);
    for (uint32_t ch = 0; ch < 4; ch++)
        vals[ch] = w.ext(w.u32, res_u, ch);
    ctx.set_tuple(id, w.outputs(pack_d16(vals)));
    return true;
}

} // namespace

bool serialize_low_img_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    switch (ins.op) {
    case Op::LowImgClass: {
        mem::Mem s(ctx);
        ctx.set_val(id, mem::emit_img_format_class(s, ctx.val(ins.args[0])));
        return true;
    }
    case Op::LowImgClassIs:
        ctx.set_val(id, emit_img_class_is(ctx, ins));
        return true;
    case Op::LowImgCoord:
        return ser_coord(ctx, id, ins);
    case Op::LowImgLoad:
        return ser_load(ctx, id, ins);
    case Op::LowImgUnpack4:
        return ser_unpack4(ctx, id, ins);
    case Op::LowImgStore:
        return ser_store(ctx, ins);
    case Op::LowImgAtomic:
        return ser_atomic(ctx, id, ins);
    case Op::LowImgResinfo:
        return ser_resinfo(ctx, id, ins);
    case Op::LowImgSampler:
        return ser_sampler(ctx, id, ins);
    case Op::LowImgSamplePrep:
        return ser_sample_prep(ctx, id, ins);
    case Op::LowImgQuadAny:
        return ser_quad_any(ctx, id, ins);
    case Op::LowImgQuadActive:
        return ser_quad_active(ctx, id, ins);
    case Op::LowImgSample:
        return ser_sample(ctx, id, ins);
    case Op::LowImgGather:
        return ser_gather(ctx, id, ins);
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
