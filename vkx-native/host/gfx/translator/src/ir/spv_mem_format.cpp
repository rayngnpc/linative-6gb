// The memory writer (E3): GFX10 buffer formats as SPIR-V: half floats, decoding and encoding of each format's
// fields, and the formatted loads and stores (buffer_load_format_*, tbuffer_*), as helper functions.
#include "spv_mem_impl.h"

#include <algorithm>
#include <array>

namespace xlat::ir::mem {

// Every value of the 7-bit FORMAT field names a record, including zero records for invalid formats.
// Like a shader's embedded code table, the initialized Private array is read-only.
uint32_t Mem::fmt_meta(uint32_t w3) {
    const uint32_t raw = m.op(spv::OpBitFieldUExtract, t_u32, {w3, c(12), c(7)});
    const uint32_t fn = helper("xlat.mem.fmt_meta", t_u64, {t_u32}, [&](const uint32_t* p) {
        constexpr uint32_t count = 128;
        const uint32_t type = m.t_array(t_u64, count);
        std::array<uint32_t, count + 1> records;
        records.fill(c64(0));
        records[0] = type;
        for (size_t k = 1; k < std::size(kBufFmt); ++k)
            records[1 + k] = c64(pack_fmt_lut64(kBufFmt[k]));
        const uint32_t init = m.intern(spv::OpConstantComposite, records.data(), records.size(), true);
        const uint32_t table = m.id();
        spv::Module::put(m.globals, spv::OpVariable, {m.t_ptr(spv::Private, type), table, spv::Private, init});
        x.interface.push_back(table);
        const uint32_t ptr = m.op(spv::OpAccessChain, m.t_ptr(spv::Private, t_u64), {table, p[0]});
        return m.op(spv::OpLoad, t_u64, {ptr});
    });
    return call(t_u64, fn, {raw});
}

// --- Half floats (src/emit/float.cpp's exact forms) ------------------------------------------------------------

// f16 (low 16 bits) to f32 bits, NaN bits kept exactly.
uint32_t f16_to_f32(Mem& s, uint32_t h) {
    if (s.x.opts.fast_f16_cvt || s.x.native_pc_fp())
        return s.x.f16_to_f32(h);
    const uint32_t v2 = s.glsl(GLSL_UnpackHalf2x16, s.m.t_vec(s.t_f32, 2), {h});
    const uint32_t u = s.to_u(s.m.op(spv::OpCompositeExtract, s.t_f32, {v2, 0}));
    const uint32_t is_nan = s.cmp(spv::OpUGreaterThan, s.bin_op(spv::OpBitwiseAnd, h, s.c(0x7fff)), s.c(0x7c00));
    const uint32_t nan = s.bin_op(
        spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpBitwiseAnd, h, s.c(0x8000)), s.c(16)),
        s.bin_op(spv::OpBitwiseOr, s.c(0x7f800000),
                 s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpBitwiseAnd, h, s.c(0x3ff)), s.c(13))));
    return s.sel(is_nan, nan, u);
}

// f32 bits to f16 bits, round to nearest even, NaN payload kept (quieted), in integer arithmetic on every device. An
// f32 denormal rounds to a signed zero either way, so the device's flushing does not matter here.
uint32_t f32_to_f16_rne(Mem& s, uint32_t xv) {
    if ((s.x.opts.fast_f16_cvt || s.x.native_pc_fp()) && s.x.opts.device_float16 && s.x.opts.device_float16_szinp)
        return s.x.f32_to_f16_rne(xv);
    auto nz = [&](uint32_t v) { return s.cmp(spv::OpINotEqual, v, s.c(0)); };
    auto umin = [&](uint32_t a, uint32_t b) { return s.glsl(GLSL_UMin, s.t_u32, {a, b}); };
    const uint32_t sign = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, xv, s.c(16)), s.c(0x8000));
    const uint32_t ax = s.bin_op(spv::OpBitwiseAnd, xv, s.c(0x7fffffff));
    const uint32_t e = s.bin_op(spv::OpShiftRightLogical, ax, s.c(23));
    const uint32_t mant = s.bin_op(spv::OpBitwiseAnd, ax, s.c(0x7fffff));
    const uint32_t base =
        s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpISub, e, s.c(112)), s.c(10)),
                 s.bin_op(spv::OpShiftRightLogical, mant, s.c(13)));
    auto rne = [&](uint32_t q, uint32_t rem, uint32_t half) {
        const uint32_t up = s.lor(s.cmp(spv::OpUGreaterThan, rem, half),
                                  s.land(s.eq(rem, half), nz(s.bin_op(spv::OpBitwiseAnd, q, s.c(1)))));
        return s.bin_op(spv::OpIAdd, q, s.sel(up, s.c(1), s.c(0)));
    };
    const uint32_t norm = rne(base, s.bin_op(spv::OpBitwiseAnd, mant, s.c(0x1fff)), s.c(0x1000));
    const uint32_t sig = s.bin_op(spv::OpBitwiseOr, mant, s.c(0x800000));
    const uint32_t sh = umin(s.bin_op(spv::OpISub, s.c(126), umin(e, s.c(126))), s.c(31));
    const uint32_t q = s.bin_op(spv::OpShiftRightLogical, sig, sh);
    const uint32_t rem =
        s.bin_op(spv::OpBitwiseAnd, sig, s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), sh), s.c(1)));
    const uint32_t dn = rne(q, rem, s.bin_op(spv::OpShiftLeftLogical, s.c(1), s.bin_op(spv::OpISub, sh, s.c(1))));
    const uint32_t nan =
        s.bin_op(spv::OpBitwiseOr, s.c(0x7e00),
                 s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, ax, s.c(13)), s.c(0x3ff)));
    uint32_t r = s.sel(s.cmp(spv::OpULessThan, ax, s.c(0x38800000)), dn, norm);
    r = s.sel(s.cmp(spv::OpULessThanEqual, ax, s.c(0x33000000)), s.c(0), r);
    r = s.sel(s.cmp(spv::OpUGreaterThanEqual, ax, s.c(0x477ff000)), s.c(0x7c00), r);
    r = s.sel(s.cmp(spv::OpUGreaterThan, ax, s.c(0x7f800000)), nan, r);
    return s.bin_op(spv::OpBitwiseOr, sign, r);
}

// --- Format decoding --------------------------------------------------------------------------------------------

// An 11-bit (e5m6) or 10-bit (e5m5) unsigned float to f32 bits (denormals kept, NaN payload shifted up unquieted).
uint32_t small_float_to_f32(Mem& s, uint32_t v, uint32_t bits_id) {
    const uint32_t is11 = s.eq(bits_id, s.c(11));
    const uint32_t mbits = s.sel(is11, s.c(6), s.c(5));
    const uint32_t mmask = s.sel(is11, s.c(0x3f), s.c(0x1f));
    const uint32_t lsh = s.sel(is11, s.c(17), s.c(18));                    // 23 - mbits
    const uint32_t dscale = s.sel(is11, s.c(0x35800000), s.c(0x36000000)); // 2^-20 or 2^-19
    const uint32_t e = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, v, mbits), s.c(31));
    const uint32_t mant = s.bin_op(spv::OpBitwiseAnd, v, mmask);
    const uint32_t normal =
        s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpIAdd, e, s.c(112)), s.c(23)),
                 s.bin_op(spv::OpShiftLeftLogical, mant, lsh));
    const uint32_t special = s.bin_op(spv::OpBitwiseOr, s.c(0x7f800000), s.bin_op(spv::OpShiftLeftLogical, mant, lsh));
    const uint32_t den = s.to_u(s.x.no_contraction(
        s.m.op(spv::OpFMul, s.t_f32, {s.m.op(spv::OpConvertUToF, s.t_f32, {mant}), s.to_f(dscale)})));
    const uint32_t r = s.sel(s.eq(e, s.c(31)), special, normal);
    return s.sel(s.eq(e, s.c(0)), den, r);
}

// f32 bits to f16 bits for typed stores and d16 loads of 32_FLOAT (Q44 gfx1036): toward zero, a finite overflow
// saturates to +-0x7bff, infinities stay, NaN keeps its sign and unquieted payload (at least 1).
uint32_t typed_f32_to_f16(Mem& s, uint32_t b) {
    const uint32_t sign = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, b, s.c(16)), s.c(0x8000));
    const uint32_t ax = s.bin_op(spv::OpBitwiseAnd, b, s.c(0x7fffffff));
    const uint32_t e = s.bin_op(spv::OpShiftRightLogical, ax, s.c(23));
    const uint32_t mant = s.bin_op(spv::OpBitwiseAnd, ax, s.c(0x7fffff));
    const uint32_t norm =
        s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpISub, e, s.c(112)), s.c(10)),
                 s.bin_op(spv::OpShiftRightLogical, mant, s.c(13)));
    const uint32_t sig = s.bin_op(spv::OpBitwiseOr, mant, s.c(0x800000));
    const uint32_t e_cl = s.sel(s.cmp(spv::OpULessThan, e, s.c(126)), e, s.c(126));
    const uint32_t sh_raw = s.bin_op(spv::OpISub, s.c(126), e_cl);
    const uint32_t sh = s.sel(s.cmp(spv::OpULessThan, sh_raw, s.c(31)), sh_raw, s.c(31));
    const uint32_t dn = s.bin_op(spv::OpShiftRightLogical, sig, sh);
    const uint32_t pay0 = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, ax, s.c(13)), s.c(0x3ff));
    const uint32_t pay = s.sel(s.eq(pay0, s.c(0)), s.c(1), pay0);
    const uint32_t nan = s.bin_op(spv::OpBitwiseOr, s.c(0x7c00), pay);
    uint32_t r = s.sel(s.cmp(spv::OpULessThan, ax, s.c(0x38800000)), dn, norm);
    r = s.sel(s.cmp(spv::OpULessThan, ax, s.c(0x33800000)), s.c(0), r);
    r = s.sel(s.cmp(spv::OpUGreaterThanEqual, ax, s.c(0x477fe000)), s.c(0x7bff), r);
    r = s.sel(s.eq(ax, s.c(0x7f800000)), s.c(0x7c00), r);
    r = s.sel(s.cmp(spv::OpUGreaterThan, ax, s.c(0x7f800000)), nan, r);
    return s.bin_op(spv::OpBitwiseOr, sign, r);
}

// The correctly rounded f32 of min(u, M) / M for M = 2^n - 1, 1 <= n <= 16, as bits, without a divide (u6_buffer.cpp
// norm_f32_bits: the quotient's expansion is u's n-bit pattern repeated, so the 24 significant bits and the rounding
// bit come from repeating it; never a tie). n is `n_const` when not 0, else `n_id` at run time.
uint32_t norm_f32_bits(Mem& s, uint32_t u, uint32_t n_id, uint32_t n_const) {
    if (n_const == 1)
        return s.sel(s.cmp(spv::OpINotEqual, u, s.c(0)), s.c(0x3f800000), s.c(0));
    const uint32_t msb = s.glsl(GLSL_FindUMsb, s.t_u32, {u});
    uint32_t xv = s.bin_op(spv::OpShiftLeftLogical, u, s.bin_op(spv::OpISub, s.c(31), msb));
    uint32_t max = 0, exp_base = 0; // M, and (126 - n) << 23
    if (n_const) {
        for (uint32_t span = n_const; span < 25; span *= 2)
            xv = s.bin_op(spv::OpBitwiseOr, xv, s.bin_op(spv::OpShiftRightLogical, xv, s.c(span)));
        max = s.c((1u << n_const) - 1u);
        exp_base = s.c((126u - n_const) << 23);
    } else {
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t span =
                k ? s.glsl(GLSL_UMin, s.t_u32, {s.bin_op(spv::OpShiftLeftLogical, n_id, s.c(k)), s.c(31)}) : n_id;
            xv = s.bin_op(spv::OpBitwiseOr, xv, s.bin_op(spv::OpShiftRightLogical, xv, span));
        }
        max = s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), n_id), s.c(1));
        exp_base = s.bin_op(spv::OpShiftLeftLogical, s.bin_op(spv::OpISub, s.c(126), n_id), s.c(23));
    }
    const uint32_t sig =
        s.bin_op(spv::OpShiftRightLogical,
                 s.bin_op(spv::OpIAdd, s.bin_op(spv::OpShiftRightLogical, xv, s.c(7)), s.c(1)), s.c(1));
    const uint32_t bits =
        s.bin_op(spv::OpIAdd, s.bin_op(spv::OpShiftLeftLogical, msb, s.c(23)), s.bin_op(spv::OpIAdd, exp_base, sig));
    const uint32_t r = s.sel(s.eq(u, s.c(0)), s.c(0), bits);
    return s.sel(s.cmp(spv::OpUGreaterThanEqual, u, max), s.c(0x3f800000), r);
}

// A component of a format known when translating (MTBUF / constant-format MUBUF): no selects over kinds.
uint32_t decode_field_const(Mem& s, uint32_t raw_v, uint8_t bits, uint8_t kind) {
    if (bits == 0)
        return s.c(0);
    auto sext = [&](uint32_t v) {
        if (bits == 32)
            return v;
        const uint32_t sh = s.c(32u - bits);
        return s.bin_op(spv::OpShiftRightArithmetic, s.bin_op(spv::OpShiftLeftLogical, v, sh), sh);
    };
    switch (kind) {
    case FK_UINT:
        return raw_v;
    case FK_SINT:
        return sext(raw_v);
    case FK_USCALED:
        return s.to_u(s.m.op(spv::OpConvertUToF, s.t_f32, {raw_v}));
    case FK_SSCALED:
        return s.to_u(s.m.op(OpConvertSToF, s.t_f32, {sext(raw_v)}));
    case FK_UNORM:
        return norm_f32_bits(s, raw_v, 0, bits <= 16 ? bits : 1);
    case FK_SNORM: {
        const uint32_t sv = sext(raw_v);
        const uint32_t is_neg = s.cmp(OpSLessThan, sv, s.c(0));
        const uint32_t mag = s.sel(is_neg, s.bin_op(spv::OpISub, s.c(0), sv), sv);
        const uint32_t res = norm_f32_bits(s, mag, 0, bits <= 16 ? bits - 1u : 1);
        return s.sel(is_neg, s.bin_op(spv::OpBitwiseOr, res, s.c(0x80000000u)), res);
    }
    case FK_FLOAT:
        if (bits == 32)
            return raw_v;
        if (bits == 16)
            return f16_to_f32(s, raw_v);
        return small_float_to_f32(s, raw_v, s.c(bits));
    default:
        return s.c(0);
    }
}

// Constant-format d16 decode: exact bit-for-bit match with decode_to_d16_dyn(decode_field_dyn(...)), with all
// per-kind/per-width selects folded away at translation time.
uint32_t decode_to_d16_const(Mem& s, uint32_t raw_v, uint8_t bits, uint8_t kind) {
    if (bits == 0)
        return s.c(0);
    switch (kind) {
    case FK_FLOAT:
        if (bits == 16)
            return s.bin_op(spv::OpBitwiseAnd, raw_v, s.c(0xffff));
        if (bits == 32)
            return typed_f32_to_f16(s, raw_v);
        return f32_to_f16_rne(s, small_float_to_f32(s, raw_v, s.c(bits)));
    case FK_UINT:
        if (bits <= 16)
            return raw_v;
        return s.sel(s.cmp(spv::OpUGreaterThan, raw_v, s.c(0xffff)), s.c(0xffff), raw_v);
    case FK_SINT: {
        if (bits == 16)
            return s.bin_op(spv::OpBitwiseAnd, raw_v, s.c(0xffff));
        if (bits < 16) {
            const uint32_t sh = s.c(32u - bits);
            const uint32_t sv = s.bin_op(spv::OpShiftRightArithmetic, s.bin_op(spv::OpShiftLeftLogical, raw_v, sh), sh);
            return s.bin_op(spv::OpBitwiseAnd, sv, s.c(0xffff));
        }
        uint32_t h = s.sel(s.cmp(OpSLessThan, raw_v, s.c(0xffff8000u)), s.c(0xffff8000u), raw_v);
        h = s.sel(s.cmp(OpSGreaterThan, h, s.c(0x7fff)), s.c(0x7fff), h);
        return s.bin_op(spv::OpBitwiseAnd, h, s.c(0xffff));
    }
    case FK_UNORM: {
        uint32_t h = f32_to_f16_rne(s, decode_field_const(s, raw_v, bits, FK_UNORM));
        if (bits == 16) {
            h = s.sel(s.eq(raw_v, s.c(0xffaf)), s.c(0x3bfd), h);
            h = s.sel(s.eq(raw_v, s.c(0xffef)), s.c(0x3bff), h);
        }
        return h;
    }
    case FK_SNORM: {
        uint32_t h = f32_to_f16_rne(s, decode_field_const(s, raw_v, bits, FK_SNORM));
        if (bits == 16) {
            h = s.sel(s.eq(raw_v, s.c(0x7ff7)), s.c(0x3bff), h);
            h = s.sel(s.eq(raw_v, s.c(0x8009)), s.c(0xbbff), h);
        }
        return h;
    }
    case FK_USCALED:
    case FK_SSCALED:
        return f32_to_f16_rne(s, decode_field_const(s, raw_v, bits, kind));
    default:
        return s.c(0);
    }
}

// A component of a format read from the descriptor at run time: selects over the 7 kinds, any width in
// {0, 2, 8, 10, 11, 16, 32}.
uint32_t decode_field_dyn(Mem& s, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id) {
    const uint32_t sv = s.m.op(OpBitFieldSExtract, s.t_u32, {raw_v, s.c(0), bits_id});
    // Scaled components are at most 16 bits; either signedness fits in an i32 for conversion.
    const uint32_t scaled = s.sel(s.eq(kind_id, s.c(FK_SSCALED)), sv, raw_v);
    const uint32_t v_scaled = s.to_u(s.m.op(OpConvertSToF, s.t_f32, {scaled}));
    // Only the normalized kinds consume this width, and never have 32-bit fields.
    const uint32_t norm_b = s.bin_op(spv::OpBitwiseAnd, bits_id, s.c(31));
    const uint32_t is_snorm = s.eq(kind_id, s.c(FK_SNORM));
    const uint32_t is_neg = s.land(is_snorm, s.cmp(OpSLessThan, sv, s.c(0)));
    const uint32_t mag = s.sel(is_neg, s.bin_op(spv::OpISub, s.c(0), sv), raw_v);
    const uint32_t norm = norm_f32_bits(s, mag, s.sel(is_snorm, s.bin_op(spv::OpISub, norm_b, s.c(1)), norm_b), 0);
    const uint32_t v_norm = s.sel(is_neg, s.bin_op(spv::OpBitwiseOr, norm, s.c(0x80000000u)), norm);
    const uint32_t v_float =
        s.sel(s.eq(bits_id, s.c(32)), raw_v,
              s.sel(s.eq(bits_id, s.c(16)), f16_to_f32(s, raw_v), small_float_to_f32(s, raw_v, bits_id)));
    uint32_t r = v_norm; // UNORM and SNORM
    r = s.sel(s.lor(s.eq(kind_id, s.c(FK_USCALED)), s.eq(kind_id, s.c(FK_SSCALED))), v_scaled, r);
    r = s.sel(s.eq(kind_id, s.c(FK_UINT)), raw_v, r);
    r = s.sel(s.eq(kind_id, s.c(FK_SINT)), sv, r);
    r = s.sel(s.eq(kind_id, s.c(FK_FLOAT)), v_float, r);
    return s.sel(s.eq(bits_id, s.c(0)), s.c(0), r);
}

// A decoded component `dec` (raw bits `raw_v`) as the 16-bit half register of buffer_load_format_d16_*: exact single
// rounding for UNORM16/SNORM16, toward zero for 32_FLOAT, 16_FLOAT passed through, UINT/SINT saturated.
uint32_t decode_to_d16_dyn(Mem& s, uint32_t dec, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id) {
    const uint32_t rne = f32_to_f16_rne(s, dec);
    const uint32_t rtz = typed_f32_to_f16(s, dec);
    // the two double-rounding inputs of UNORM16 and of SNORM16 (every other one is exact through f32 -> f16 RNE)
    const uint32_t is16 = s.eq(bits_id, s.c(16));
    uint32_t h_unorm = rne;
    h_unorm = s.sel(s.land(is16, s.eq(raw_v, s.c(0xffaf))), s.c(0x3bfd), h_unorm);
    h_unorm = s.sel(s.land(is16, s.eq(raw_v, s.c(0xffef))), s.c(0x3bff), h_unorm);
    uint32_t h_snorm = rne;
    h_snorm = s.sel(s.land(is16, s.eq(raw_v, s.c(0x7ff7))), s.c(0x3bff), h_snorm);
    h_snorm = s.sel(s.land(is16, s.eq(raw_v, s.c(0x8009))), s.c(0xbbff), h_snorm);
    const uint32_t is32 = s.eq(bits_id, s.c(32));
    const uint32_t h_float = s.sel(is16, s.bin_op(spv::OpBitwiseAnd, raw_v, s.c(0xffff)), s.sel(is32, rtz, rne));
    const uint32_t h_uint = s.sel(s.cmp(spv::OpUGreaterThan, dec, s.c(0xffff)), s.c(0xffff), dec);
    uint32_t h_sint = s.sel(s.cmp(OpSLessThan, dec, s.c(0xffff8000u)), s.c(0xffff8000u), dec);
    h_sint = s.sel(s.cmp(OpSGreaterThan, h_sint, s.c(0x7fff)), s.c(0x7fff), h_sint);
    h_sint = s.bin_op(spv::OpBitwiseAnd, h_sint, s.c(0xffff));
    uint32_t r = h_unorm;
    r = s.sel(s.eq(kind_id, s.c(FK_SNORM)), h_snorm, r);
    r = s.sel(s.eq(kind_id, s.c(FK_USCALED)), rne, r);
    r = s.sel(s.eq(kind_id, s.c(FK_SSCALED)), rne, r);
    r = s.sel(s.eq(kind_id, s.c(FK_UINT)), h_uint, r);
    r = s.sel(s.eq(kind_id, s.c(FK_SINT)), h_sint, r);
    r = s.sel(s.eq(kind_id, s.c(FK_FLOAT)), h_float, r);
    return s.sel(s.eq(bits_id, s.c(0)), s.c(0), r);
}

uint32_t call_decode_field_dyn(Mem& s, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id, bool d16) {
    const uint32_t fn = s.helper(d16 ? "xlat.mem.decode_d16" : "xlat.mem.decode", s.t_u32, {s.t_u32, s.t_u32, s.t_u32},
                                 [&](const uint32_t* p) {
                                     const uint32_t d32 = decode_field_dyn(s, p[0], p[1], p[2]);
                                     return d16 ? decode_to_d16_dyn(s, d32, p[0], p[1], p[2]) : d32;
                                 });
    return s.call(s.t_u32, fn, {raw_v, bits_id, kind_id});
}

// Fields f[0..3] of the element's words raw[0..3] for a layout known when translating.
void unpack_layout_const(Mem& s, uint8_t layout, const uint32_t raw[4], uint32_t f[4]) {
    auto ext = [&](uint32_t w, uint32_t sh, uint32_t mask) {
        const uint32_t v = sh ? s.bin_op(spv::OpShiftRightLogical, w, s.c(sh)) : w;
        return mask == ~0u ? v : s.bin_op(spv::OpBitwiseAnd, v, s.c(mask));
    };
    f[0] = f[1] = f[2] = f[3] = s.c(0);
    switch (layout) {
    case FL_8:
        f[0] = ext(raw[0], 0, 0xff);
        break;
    case FL_16:
        f[0] = ext(raw[0], 0, 0xffff);
        break;
    case FL_8_8:
        f[0] = ext(raw[0], 0, 0xff), f[1] = ext(raw[0], 8, 0xff);
        break;
    case FL_32:
        f[0] = raw[0];
        break;
    case FL_16_16:
        f[0] = ext(raw[0], 0, 0xffff), f[1] = ext(raw[0], 16, 0xffff);
        break;
    case FL_10_11_11:
        f[0] = ext(raw[0], 0, 0x7ff), f[1] = ext(raw[0], 11, 0x7ff), f[2] = ext(raw[0], 22, 0x3ff);
        break;
    case FL_11_11_10:
        f[0] = ext(raw[0], 0, 0x3ff), f[1] = ext(raw[0], 10, 0x7ff), f[2] = ext(raw[0], 21, 0x7ff);
        break;
    case FL_10_10_10_2:
        f[0] = ext(raw[0], 0, 0x3), f[1] = ext(raw[0], 2, 0x3ff), f[2] = ext(raw[0], 12, 0x3ff),
        f[3] = ext(raw[0], 22, 0x3ff);
        break;
    case FL_2_10_10_10:
        f[0] = ext(raw[0], 0, 0x3ff), f[1] = ext(raw[0], 10, 0x3ff), f[2] = ext(raw[0], 20, 0x3ff),
        f[3] = ext(raw[0], 30, 0x3);
        break;
    case FL_8_8_8_8:
        f[0] = ext(raw[0], 0, 0xff), f[1] = ext(raw[0], 8, 0xff), f[2] = ext(raw[0], 16, 0xff),
        f[3] = ext(raw[0], 24, 0xff);
        break;
    case FL_32_32:
        f[0] = raw[0], f[1] = raw[1];
        break;
    case FL_16_16_16_16:
        f[0] = ext(raw[0], 0, 0xffff), f[1] = ext(raw[0], 16, 0xffff), f[2] = ext(raw[1], 0, 0xffff),
        f[3] = ext(raw[1], 16, 0xffff);
        break;
    case FL_32_32_32:
        f[0] = raw[0], f[1] = raw[1], f[2] = raw[2];
        break;
    case FL_32_32_32_32:
        f[0] = raw[0], f[1] = raw[1], f[2] = raw[2], f[3] = raw[3];
        break;
    default:
        break;
    }
}

// --- Format encoding (buffer_store_format_*) ---------------------------------------------------------------------

// UNORM/SNORM (and USCALED/SSCALED, which the hardware stores the same) in exact 64-bit integer arithmetic: NaN to 0,
// the product x * M rounded to nearest even, except 2-bit SNORM, which rounds half away from zero.
uint32_t encode_norm_bits(Mem& s, uint32_t b, uint32_t bits_id, uint32_t is_signed) {
    const uint32_t safe_b = s.sel(s.cmp(spv::OpULessThanEqual, bits_id, s.c(16)),
                                  s.sel(s.cmp(spv::OpUGreaterThan, bits_id, s.c(0)), bits_id, s.c(8)), s.c(8));
    const uint32_t m_bits =
        s.sel(is_signed,
              s.sel(s.cmp(spv::OpUGreaterThan, safe_b, s.c(1)), s.bin_op(spv::OpISub, safe_b, s.c(1)), s.c(1)), safe_b);
    const uint32_t max_m = s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), m_bits), s.c(1));
    const uint32_t field_mask = s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), safe_b), s.c(1));
    const uint32_t ax = s.bin_op(spv::OpBitwiseAnd, b, s.c(0x7fffffff));
    const uint32_t is_neg = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, b, s.c(0x80000000u)), s.c(0));
    const uint32_t is_nan = s.cmp(spv::OpUGreaterThan, ax, s.c(0x7f800000));
    const uint32_t e = s.bin_op(spv::OpShiftRightLogical, ax, s.c(23));
    const uint32_t sig = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpBitwiseAnd, ax, s.c(0x7fffff)), s.c(0x800000));
    const uint32_t in_mid = s.land(s.cmp(spv::OpUGreaterThanEqual, e, s.c(100)), s.cmp(spv::OpULessThan, e, s.c(127)));
    const uint32_t e_safe = s.sel(in_mid, e, s.c(126));
    const uint32_t rsh64 = s.u64(s.bin_op(spv::OpISub, s.c(150), e_safe)); // in [24..50]
    const uint32_t prod = s.bin_op(spv::OpIMul, s.u64(sig), s.u64(max_m), s.t_u64);
    const uint32_t q64 = s.bin_op(spv::OpShiftRightLogical, prod, rsh64, s.t_u64);
    const uint32_t mask64 =
        s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c64(1), rsh64, s.t_u64), s.c64(1), s.t_u64);
    const uint32_t rem = s.bin_op(spv::OpBitwiseAnd, prod, mask64, s.t_u64);
    const uint32_t half =
        s.bin_op(spv::OpShiftLeftLogical, s.c64(1), s.bin_op(spv::OpISub, rsh64, s.c64(1), s.t_u64), s.t_u64);
    const uint32_t gt_half = s.cmp(spv::OpUGreaterThan, rem, half);
    const uint32_t eq_half = s.eq(rem, half);
    const uint32_t q_odd = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, q64, s.c64(1), s.t_u64), s.c64(0));
    const uint32_t tie_away = s.land(is_signed, s.eq(safe_b, s.c(2)));
    const uint32_t round_up = s.lor(gt_half, s.land(eq_half, s.lor(tie_away, q_odd)));
    const uint32_t mid_mag =
        s.bin_op(spv::OpIAdd, s.m.op(spv::OpUConvert, s.t_u32, {q64}), s.sel(round_up, s.c(1), s.c(0)));
    uint32_t mag = s.sel(s.cmp(spv::OpUGreaterThanEqual, ax, s.c(0x3f800000)), max_m, s.sel(in_mid, mid_mag, s.c(0)));
    mag = s.sel(s.lor(is_nan, s.land(is_neg, s.lnot(is_signed))), s.c(0), mag);
    const uint32_t neg_mag = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpISub, s.c(0), mag), field_mask);
    return s.sel(s.land(is_signed, is_neg), neg_mag, mag);
}

// f32 bits to an 11-bit (e5m6) or 10-bit (e5m5) unsigned float: toward zero, a finite overflow to the largest finite,
// NaN kept, negative to 0.
uint32_t encode_small_float(Mem& s, uint32_t b, uint32_t bits_id) {
    const uint32_t is11 = s.eq(bits_id, s.c(11));
    const uint32_t mbits = s.sel(is11, s.c(6), s.c(5));
    const uint32_t mmask = s.sel(is11, s.c(0x3f), s.c(0x1f));
    const uint32_t rsh = s.sel(is11, s.c(17), s.c(18)); // 23 - mbits
    const uint32_t max_fin = s.sel(is11, s.c(0x7bf), s.c(0x3df));
    const uint32_t inf_v = s.sel(is11, s.c(0x7c0), s.c(0x3e0));
    const uint32_t ax = s.bin_op(spv::OpBitwiseAnd, b, s.c(0x7fffffff));
    const uint32_t is_neg = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, b, s.c(0x80000000u)), s.c(0));
    const uint32_t e = s.bin_op(spv::OpShiftRightLogical, ax, s.c(23));
    const uint32_t mant = s.bin_op(spv::OpBitwiseAnd, ax, s.c(0x7fffff));
    const uint32_t e_norm =
        s.sel(s.cmp(spv::OpUGreaterThanEqual, e, s.c(113)), s.bin_op(spv::OpISub, e, s.c(112)), s.c(0));
    const uint32_t norm = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, e_norm, mbits),
                                   s.bin_op(spv::OpShiftRightLogical, mant, rsh));
    const uint32_t sig = s.bin_op(spv::OpBitwiseOr, mant, s.c(0x800000));
    const uint32_t sh_base = s.sel(is11, s.c(130), s.c(131)); // 136 - mbits
    const uint32_t e_cl = s.sel(s.cmp(spv::OpULessThan, e, sh_base), e, sh_base);
    const uint32_t dsh_raw = s.bin_op(spv::OpISub, sh_base, e_cl);
    const uint32_t dsh = s.sel(s.cmp(spv::OpULessThan, dsh_raw, s.c(31)), dsh_raw, s.c(31));
    const uint32_t den =
        s.sel(s.cmp(spv::OpUGreaterThanEqual, dsh_raw, s.c(24)), s.c(0), s.bin_op(spv::OpShiftRightLogical, sig, dsh));
    const uint32_t pay0 = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, ax, rsh), mmask);
    const uint32_t pay = s.sel(s.eq(pay0, s.c(0)), s.c(1), pay0);
    const uint32_t nan = s.bin_op(spv::OpBitwiseOr, inf_v, pay);
    uint32_t r = s.sel(s.cmp(spv::OpUGreaterThanEqual, e, s.c(113)), norm, den);
    r = s.sel(s.cmp(spv::OpUGreaterThanEqual, e, s.c(143)), max_fin, r);
    r = s.sel(s.eq(ax, s.c(0x7f800000)), inf_v, r);
    r = s.sel(is_neg, s.c(0), r);
    return s.sel(s.cmp(spv::OpUGreaterThan, ax, s.c(0x7f800000)), nan, r);
}

// A component encoded for any of the 7 kinds (USCALED/SSCALED encode as UNORM/SNORM, as the hardware does).
uint32_t encode_field_dyn(Mem& s, uint32_t val_f32, uint32_t val_u, uint32_t val_s, uint32_t bits_id,
                          uint32_t kind_id) {
    const uint32_t is32 = s.eq(bits_id, s.c(32));
    const uint32_t is16 = s.eq(bits_id, s.c(16));
    const uint32_t is0 = s.eq(bits_id, s.c(0));
    const uint32_t sub_b = s.sel(s.cmp(spv::OpULessThan, bits_id, s.c(32)), s.sel(is0, s.c(1), bits_id), s.c(1));
    const uint32_t umax =
        s.sel(is32, s.c(~0u), s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), sub_b), s.c(1)));
    const uint32_t v_uint = s.sel(s.cmp(spv::OpUGreaterThan, val_u, umax), umax, val_u);
    const uint32_t sm_b =
        s.sel(s.cmp(spv::OpUGreaterThan, sub_b, s.c(1)), s.bin_op(spv::OpISub, sub_b, s.c(1)), s.c(1));
    const uint32_t smax = s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c(1), sm_b), s.c(1));
    const uint32_t smin = s.bin_op(spv::OpISub, s.c(0), s.bin_op(spv::OpShiftLeftLogical, s.c(1), sm_b));
    uint32_t sc = s.sel(s.cmp(OpSLessThan, val_s, smin), smin, val_s);
    sc = s.sel(s.cmp(OpSGreaterThan, sc, smax), smax, sc);
    const uint32_t v_sint = s.sel(is32, val_s, s.bin_op(spv::OpBitwiseAnd, sc, umax));
    const uint32_t is_snorm_kind = s.lor(s.eq(kind_id, s.c(FK_SNORM)), s.eq(kind_id, s.c(FK_SSCALED)));
    const uint32_t v_norm = encode_norm_bits(s, val_f32, bits_id, is_snorm_kind);
    const uint32_t v_float =
        s.sel(is32, val_f32, s.sel(is16, typed_f32_to_f16(s, val_f32), encode_small_float(s, val_f32, bits_id)));
    uint32_t r = v_norm; // UNORM, SNORM, USCALED, SSCALED
    r = s.sel(s.eq(kind_id, s.c(FK_UINT)), v_uint, r);
    r = s.sel(s.eq(kind_id, s.c(FK_SINT)), v_sint, r);
    r = s.sel(s.eq(kind_id, s.c(FK_FLOAT)), v_float, r);
    return s.sel(is0, s.c(0), r);
}

uint32_t call_encode_field_dyn(Mem& s, uint32_t vf, uint32_t vu, uint32_t vs, uint32_t bits_id, uint32_t kind_id) {
    const uint32_t u = s.t_u32;
    const uint32_t fn = s.helper("xlat.mem.encode", u, {u, u, u, u, u},
                                 [&](const uint32_t* p) { return encode_field_dyn(s, p[0], p[1], p[2], p[3], p[4]); });
    return s.call(u, fn, {vf, vu, vs, bits_id, kind_id});
}

namespace {

// Exact 64-bit integer UNORM/SNORM encoder with compile-time bit width and signedness (matches encode_norm_bits
// bit-for-bit without runtime width/mask/tie selection).
uint32_t encode_norm_bits_const(Mem& s, uint32_t b, uint8_t bits, bool is_signed) {
    const uint32_t safe_b = (bits > 0 && bits <= 16) ? bits : 8u;
    const uint32_t m_bits = is_signed ? (safe_b > 1 ? safe_b - 1u : 1u) : safe_b;
    const uint32_t max_m = (1u << m_bits) - 1u;
    const uint32_t field_mask = (1u << safe_b) - 1u;
    const uint32_t ax = s.bin_op(spv::OpBitwiseAnd, b, s.c(0x7fffffff));
    const uint32_t is_neg = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, b, s.c(0x80000000u)), s.c(0));
    const uint32_t is_nan = s.cmp(spv::OpUGreaterThan, ax, s.c(0x7f800000));
    const uint32_t e = s.bin_op(spv::OpShiftRightLogical, ax, s.c(23));
    const uint32_t sig = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpBitwiseAnd, ax, s.c(0x7fffff)), s.c(0x800000));
    const uint32_t in_mid = s.land(s.cmp(spv::OpUGreaterThanEqual, e, s.c(100)), s.cmp(spv::OpULessThan, e, s.c(127)));
    const uint32_t e_safe = s.sel(in_mid, e, s.c(126));
    const uint32_t rsh64 = s.u64(s.bin_op(spv::OpISub, s.c(150), e_safe));
    const uint32_t prod = s.bin_op(spv::OpIMul, s.u64(sig), s.c64(max_m), s.t_u64);
    const uint32_t q64 = s.bin_op(spv::OpShiftRightLogical, prod, rsh64, s.t_u64);
    const uint32_t mask64 =
        s.bin_op(spv::OpISub, s.bin_op(spv::OpShiftLeftLogical, s.c64(1), rsh64, s.t_u64), s.c64(1), s.t_u64);
    const uint32_t rem = s.bin_op(spv::OpBitwiseAnd, prod, mask64, s.t_u64);
    const uint32_t half =
        s.bin_op(spv::OpShiftLeftLogical, s.c64(1), s.bin_op(spv::OpISub, rsh64, s.c64(1), s.t_u64), s.t_u64);
    const uint32_t gt_half = s.cmp(spv::OpUGreaterThan, rem, half);
    const uint32_t eq_half = s.eq(rem, half);
    const uint32_t round_up =
        (is_signed && safe_b == 2u)
            ? s.lor(gt_half, eq_half)
            : s.lor(gt_half, s.land(eq_half, s.cmp(spv::OpINotEqual,
                                                   s.bin_op(spv::OpBitwiseAnd, q64, s.c64(1), s.t_u64), s.c64(0))));
    const uint32_t mid_mag =
        s.bin_op(spv::OpIAdd, s.m.op(spv::OpUConvert, s.t_u32, {q64}), s.sel(round_up, s.c(1), s.c(0)));
    uint32_t mag =
        s.sel(s.cmp(spv::OpUGreaterThanEqual, ax, s.c(0x3f800000)), s.c(max_m), s.sel(in_mid, mid_mag, s.c(0)));
    if (is_signed) {
        mag = s.sel(is_nan, s.c(0), mag);
        const uint32_t neg_mag = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpISub, s.c(0), mag), s.c(field_mask));
        return s.sel(is_neg, neg_mag, mag);
    }
    return s.sel(s.lor(is_nan, is_neg), s.c(0), mag);
}

} // namespace

// Constant-format component encoder (exact parity with encode_field_dyn / buf_store_fmt_helper plain fast paths).
uint32_t encode_field_const(Mem& s, uint32_t val_f32, uint32_t val_u, uint32_t val_s, uint8_t bits, uint8_t kind,
                            bool d16) {
    if (bits == 0)
        return s.c(0);
    switch (kind) {
    case FK_UINT: {
        if (bits == 32 || (d16 && bits == 16))
            return val_u;
        const uint32_t umax = (1u << bits) - 1u;
        return s.sel(s.cmp(spv::OpUGreaterThan, val_u, s.c(umax)), s.c(umax), val_u);
    }
    case FK_SINT: {
        if (bits == 32)
            return val_s;
        if (d16 && bits == 16)
            return s.bin_op(spv::OpBitwiseAnd, val_u, s.c(0xffff));
        const uint32_t umax = (1u << bits) - 1u;
        const uint32_t sm_b = bits > 1 ? bits - 1u : 1u;
        const uint32_t smax = (1u << sm_b) - 1u;
        const uint32_t smin = 0u - (1u << sm_b);
        uint32_t sc = s.sel(s.cmp(OpSLessThan, val_s, s.c(smin)), s.c(smin), val_s);
        sc = s.sel(s.cmp(OpSGreaterThan, sc, s.c(smax)), s.c(smax), sc);
        return s.bin_op(spv::OpBitwiseAnd, sc, s.c(umax));
    }
    case FK_FLOAT:
        if (bits == 32)
            return val_f32;
        if (bits == 16)
            return d16 ? s.bin_op(spv::OpBitwiseAnd, val_u, s.c(0xffff)) : typed_f32_to_f16(s, val_f32);
        return encode_small_float(s, val_f32, s.c(bits));
    case FK_UNORM:
    case FK_USCALED:
        return encode_norm_bits_const(s, val_f32, bits, false);
    case FK_SNORM:
    case FK_SSCALED:
        return encode_norm_bits_const(s, val_f32, bits, true);
    default:
        return s.c(0);
    }
}

// Inline fixed-format buffer_load_format_* / _d16_* emitter: bypasses fmt_meta, dynamic layout lookup, and the
// 7-kind/14-layout dynamic decode helpers while preserving exact bounds, replication, DST_SEL, and D16 semantics.
void emit_buf_load_fmt_const(Mem& s, const BufOperands& o, uint8_t fmt, bool d16, int want_n, uint32_t ch[4]) {
    const uint32_t z = s.c(0);
    for (int c = 0; c < 4; c++)
        ch[c] = z;
    if (fmt == 0 || fmt >= 78) {
        // Invalid format: fmt_meta returns 0 (kind = FK_UNORM), element is always OOB, DST_SEL 1 -> float one.
        const uint32_t one = s.c(d16 ? 0x3c00u : 0x3f800000u);
        for (int c = 0; c < want_n; c++) {
            if (o.dst_sel_const >= 0) {
                const uint32_t ds = (uint32_t(o.dst_sel_const) >> (3u * uint32_t(c))) & 7u;
                ch[c] = ds == 1u ? one : z;
            } else {
                const uint32_t ds =
                    s.bin_op(spv::OpBitwiseAnd,
                             c ? s.bin_op(spv::OpShiftRightLogical, o.w[3], s.c(3u * uint32_t(c))) : o.w[3], s.c(7));
                ch[c] = s.sel(s.eq(ds, s.c(1)), one, z);
            }
        }
        return;
    }

    const FmtInfo& fi = kBufFmt[fmt];
    const uint32_t one = (fi.kind == FK_UINT || fi.kind == FK_SINT) ? s.c(1) : s.c(d16 ? 0x3c00u : 0x3f800000u);
    const BufAddr ba(s, o);
    const int8_t inb_c = ba.ok_const(fi.esize);
    const uint32_t inb = inb_c == 1 ? s.x.cbool(true) : inb_c == 0 ? s.x.cbool(false) : ba.ok(s, fi.esize);
    const uint32_t addr0 = ba.addr0;
    const uint32_t addr_align = effective_addr_align(s, o.addr_align);

    bool comp_needed[4] = {};
    int chan_comp[4] = {-1, -1, -1, -1};
    uint32_t chan_ds[4] = {};
    if (o.dst_sel_const >= 0) {
        for (int c = 0; c < want_n; c++) {
            const uint32_t ds = (uint32_t(o.dst_sel_const) >> (3u * uint32_t(c))) & 7u;
            chan_ds[c] = ds;
            if (ds >= 4u) {
                const uint32_t j = ds & 3u;
                const uint32_t r = fi.ncomp == 1 ? 0u : fi.ncomp == 2 ? (j & 1u) : (fi.ncomp == 3 && j == 3u) ? 0u : j;
                chan_comp[c] = int(r);
                comp_needed[r] = true;
            }
        }
    } else {
        for (int j = 0; j < fi.ncomp; j++)
            comp_needed[j] = true;
    }

    bool word_needed[4] = {};
    uint32_t bit_pos = 0;
    for (int j = 0; j < fi.ncomp; j++) {
        if (comp_needed[j])
            word_needed[bit_pos / 32u] = true;
        bit_pos += fi.bits[j];
    }

    uint32_t raw[4] = {z, z, z, z};
    uint32_t dec[4] = {z, z, z, z};
    if (inb_c != 0) {
        if (fi.esize < 4) {
            if (word_needed[0])
                raw[0] = checked_bytes(s, inb, addr0, s.c(fi.esize));
        } else {
            const uint32_t nw = fi.esize / 4u;
            if (addr_align >= 4u) {
                for (uint32_t w = 0; w < nw; w++) {
                    if (!word_needed[w])
                        continue;
                    const uint32_t aw = s.add64(addr0, 4u * w);
                    // Keep guard(inb, aw) so scalar PSB loads inside conditional blocks always satisfy Design 5.2.
                    raw[w] = s.load_guarded_u32(inb, aw);
                }
            } else {
                // Straight-line aligned fast loads before the alignment branch (invariant 6): aligned OOB reads
                // return 0 without entering the unaligned slow block, and only genuinely in-bounds unaligned reads
                // execute load_u32_unaligned.
                const uint32_t al = o.off_align4
                                        ? s.eq(s.bin_op(spv::OpBitwiseAnd, o.w[0], s.c(3)), s.c(0))
                                        : s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(3), s.t_u64), s.c64(0));
                const uint32_t ok_al = inb_c == 1 ? al : s.land(inb, al);
                const uint32_t need_un = inb_c == 1 ? s.lnot(al) : s.land(inb, s.lnot(al));
                uint32_t ra[4] = {z, z, z, z}, ru[4] = {z, z, z, z};
                for (uint32_t w = 0; w < nw; w++) {
                    if (!word_needed[w])
                        continue;
                    ra[w] = s.load_guarded_u32(ok_al, s.add64(addr0, 4u * w));
                }
                const uint32_t pre = s.new_block(), l_un = s.m.id(), mg = s.m.id();
                s.m.op0(spv::OpSelectionMerge, {mg, 0});
                s.m.op0(spv::OpBranchConditional, {need_un, l_un, mg});
                s.m.label(l_un);
                s.x.cur_gen++;
                for (uint32_t w = 0; w < nw; w++) {
                    if (!word_needed[w])
                        continue;
                    ru[w] = load_u32_unaligned(s, s.guard(need_un, s.add64(addr0, 4u * w)));
                }
                const uint32_t un_end = s.new_block();
                s.m.op0(spv::OpBranch, {mg});
                s.m.label(mg);
                s.x.cur_gen++;
                for (uint32_t w = 0; w < nw; w++)
                    if (word_needed[w])
                        raw[w] = s.m.op(spv::OpPhi, s.t_u32, {ra[w], pre, ru[w], un_end});
            }
        }
        uint32_t fields[4];
        unpack_layout_const(s, fi.layout, raw, fields);
        for (int j = 0; j < fi.ncomp; j++) {
            if (!comp_needed[j])
                continue;
            // raw[w] is already 0 when !inb, and every decode_*_const maps 0 -> 0 bit-for-bit.
            dec[j] = d16 ? decode_to_d16_const(s, fields[j], fi.bits[j], fi.kind)
                         : decode_field_const(s, fields[j], fi.bits[j], fi.kind);
        }
    }

    if (o.dst_sel_const >= 0) {
        for (int c = 0; c < want_n; c++) {
            if (chan_comp[c] >= 0)
                ch[c] = dec[chan_comp[c]];
            else
                ch[c] = chan_ds[c] == 1u ? one : z;
        }
    } else {
        for (int c = 0; c < want_n; c++) {
            const uint32_t ds =
                s.bin_op(spv::OpBitwiseAnd,
                         c ? s.bin_op(spv::OpShiftRightLogical, o.w[3], s.c(3u * uint32_t(c))) : o.w[3], s.c(7));
            const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
            uint32_t v = dec[0];
            if (fi.ncomp == 2) {
                v = s.sel(s.eq(s.bin_op(spv::OpBitwiseAnd, j, s.c(1)), z), dec[0], dec[1]);
            } else if (fi.ncomp == 3) {
                v = s.sel(s.eq(j, s.c(1)), dec[1], s.sel(s.eq(j, s.c(2)), dec[2], dec[0]));
            } else if (fi.ncomp == 4) {
                v = s.sel(s.eq(j, z), dec[0], s.sel(s.eq(j, s.c(1)), dec[1], s.sel(s.eq(j, s.c(2)), dec[2], dec[3])));
            }
            ch[c] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
        }
    }
}

// Inline fixed-format buffer_store_format_xyzw / _d16_xyzw emitter: bypasses fmt_meta, dynamic store helper, and
// encode_field_dyn while preserving exact bounds, swizzle, D16, and byte/short/dword store semantics.
void emit_buf_store_fmt_const(Mem& s, const BufOperands& o, uint8_t fmt, bool d16, const uint32_t d[4]) {
    if (fmt == 0 || fmt >= 78)
        return;
    const FmtInfo& fi = kBufFmt[fmt];
    const BufAddr ba(s, o);
    const int8_t inb_c = ba.ok_const(fi.esize);
    if (inb_c == 0)
        return;
    const uint32_t inb = inb_c == 1 ? s.x.cbool(true) : ba.ok(s, fi.esize);
    const uint32_t addr0 = ba.addr0;
    const uint32_t addr_align = effective_addr_align(s, o.addr_align);

    uint32_t mg = 0;
    if (inb_c != 1) {
        const uint32_t then = s.m.id();
        mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {inb, then, mg});
        s.m.label(then);
    }

    // Swizzle rules (exact match with buf_store_fmt_helper):
    //   ncomp == 2 && !(ds_y == 5 && ds_z < 4) -> channel 1 reads input W instead of Y.
    //   ncomp >= 3 && ds_x == 6 && ds_y == 5 && ds_z == 4 -> swap R and B (channels 0 and 2).
    bool swz_const = o.dst_sel_const >= 0;
    bool use_w_const = false, swap_rb_const = false;
    uint32_t use_w_id = 0, swap_rb_id = 0;
    if (swz_const) {
        const uint32_t ds_x = uint32_t(o.dst_sel_const) & 7u;
        const uint32_t ds_y = (uint32_t(o.dst_sel_const) >> 3) & 7u;
        const uint32_t ds_z = (uint32_t(o.dst_sel_const) >> 6) & 7u;
        use_w_const = fi.ncomp == 2 && !(ds_y == 5u && ds_z < 4u);
        swap_rb_const = fi.ncomp >= 3 && ds_x == 6u && ds_y == 5u && ds_z == 4u;
    } else {
        const uint32_t ds_x = s.bin_op(spv::OpBitwiseAnd, o.w[3], s.c(7));
        const uint32_t ds_y = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, o.w[3], s.c(3)), s.c(7));
        const uint32_t ds_z = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, o.w[3], s.c(6)), s.c(7));
        if (fi.ncomp == 2)
            use_w_id = s.lnot(s.land(s.eq(ds_y, s.c(5)), s.cmp(spv::OpULessThan, ds_z, s.c(4))));
        if (fi.ncomp >= 3)
            swap_rb_id = s.land(s.eq(ds_x, s.c(6)), s.land(s.eq(ds_y, s.c(5)), s.eq(ds_z, s.c(4))));
    }
    auto swz = [&](const uint32_t v[4], int k) -> uint32_t {
        if (swz_const) {
            if (k == 0)
                return swap_rb_const ? v[2] : v[0];
            if (k == 1)
                return use_w_const ? v[3] : v[1];
            if (k == 2)
                return swap_rb_const ? v[0] : v[2];
            return v[3];
        }
        if (k == 0 && swap_rb_id)
            return s.sel(swap_rb_id, v[2], v[0]);
        if (k == 1 && use_w_id)
            return s.sel(use_w_id, v[3], v[1]);
        if (k == 2 && swap_rb_id)
            return s.sel(swap_rb_id, v[0], v[2]);
        return v[k];
    };

    const bool need_f32 = fi.kind == FK_UNORM || fi.kind == FK_SNORM || fi.kind == FK_USCALED ||
                          fi.kind == FK_SSCALED || (fi.kind == FK_FLOAT && !(d16 && fi.bits[0] == 16));
    const bool need_s32 = fi.kind == FK_SINT && !(d16 && fi.bits[0] == 16);
    uint32_t src_f32[4] = {}, src_u[4] = {}, src_s[4] = {};
    if (d16) {
        const uint32_t rh[4] = {
            s.bin_op(spv::OpBitwiseAnd, d[0], s.c(0xffff)), s.bin_op(spv::OpShiftRightLogical, d[0], s.c(16)),
            s.bin_op(spv::OpBitwiseAnd, d[1], s.c(0xffff)), s.bin_op(spv::OpShiftRightLogical, d[1], s.c(16))};
        for (int k = 0; k < fi.ncomp; k++) {
            const uint32_t h = swz(rh, k);
            src_u[k] = h;
            if (need_f32)
                src_f32[k] = f16_to_f32(s, h);
            if (need_s32)
                src_s[k] =
                    s.bin_op(spv::OpShiftRightArithmetic, s.bin_op(spv::OpShiftLeftLogical, h, s.c(16)), s.c(16));
        }
    } else {
        for (int k = 0; k < fi.ncomp; k++)
            src_f32[k] = src_u[k] = src_s[k] = swz(d, k);
    }

    uint32_t out_w[4] = {};
    bool has_w[4] = {};
    uint32_t bit_pos = 0;
    for (int k = 0; k < fi.ncomp; k++) {
        const uint32_t enc = encode_field_const(s, src_f32[k], src_u[k], src_s[k], fi.bits[k], fi.kind, d16);
        const uint32_t widx = bit_pos / 32u;
        const uint32_t sh = bit_pos % 32u;
        const uint32_t part = sh ? s.bin_op(spv::OpShiftLeftLogical, enc, s.c(sh)) : enc;
        out_w[widx] = has_w[widx] ? s.bin_op(spv::OpBitwiseOr, out_w[widx], part) : part;
        has_w[widx] = true;
        bit_pos += fi.bits[k];
    }

    if (fi.esize == 1) {
        store_byte_any(s, addr0, out_w[0]);
    } else if (fi.esize == 2) {
        store_short_any(s, addr0, out_w[0]);
    } else {
        const uint32_t nw = fi.esize / 4u;
        if (!s.coherent && (nw == 2 || nw == 4) && addr_align >= fast_words_store_align(int(nw))) {
            const uint32_t al = fast_words_store_align(int(nw));
            const uint32_t tv = s.m.t_vec(s.t_u32, nw);
            const uint32_t pv = (s.x.t_pu32_psb(), s.m.t_ptr(spv::PhysicalStorageBuffer, tv));
            const uint32_t vec = s.m.op(spv::OpCompositeConstruct, tv, out_w, size_t(nw));
            const uint32_t mem_mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {addr0}), vec, mem_mask, al});
        } else if (addr_align >= 4u) {
            if (s.coherent && nw >= 2) {
                s.coherent_barrier(spv::MemSemRelease);
                for (uint32_t k = 0; k < nw; k++)
                    s.store_psb_relaxed(s.add64(addr0, 4u * k), out_w[k]);
            } else {
                for (uint32_t k = 0; k < nw; k++)
                    s.store_psb(s.add64(addr0, 4u * k), out_w[k]);
            }
        } else {
            for (uint32_t k = 0; k < nw; k++)
                store_dword_any(s, s.add64(addr0, 4u * k), out_w[k]);
        }
    }

    if (mg) {
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
    }
}

// A formatted access's address, and whether its whole element of `esize` bytes (an id; 0 is never in) is in range:
// typed elements are all or nothing.
void formatted_addr_bounds(Mem& s, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t bidx, uint32_t boff,
                           uint32_t so, uint32_t esize, uint32_t& addr0, uint32_t& inb) {
    const BufAddr a(s, w0, w1, w2, w3, bidx, boff, so);
    addr0 = a.addr0;
    inb = s.land(a.ok_u32(s, esize), s.cmp(spv::OpINotEqual, esize, s.c(0)));
}

// An element of `esize` bytes (1, 2, 4, 8, 12 or 16; an id) at addr0, word by word, each read at a selected address:
// nothing past the element and nothing when !inb. The branch on `esize > 4` depends only on the descriptor's format
// (never on a range check, preserving invariant 6) and avoids three safe-address loads for 1/2/4-byte formats.
void load_element(Mem& s, uint32_t inb, uint32_t addr0, uint32_t esize, uint32_t raw[4]) {
    raw[0] = checked_bytes(s, inb, addr0, esize);
    const uint32_t z = s.c(0);
    const uint32_t wide = s.cmp(spv::OpUGreaterThan, esize, s.c(4));
    const uint32_t pre = s.new_block(), l_wide = s.m.id(), mg = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {mg, 0});
    s.m.op0(spv::OpBranchConditional, {wide, l_wide, mg});
    s.m.label(l_wide);
    s.x.cur_gen++;
    uint32_t rw[3];
    for (uint32_t k = 1; k < 4; k++)
        rw[k - 1] = checked_bytes(s, s.land(inb, s.cmp(spv::OpUGreaterThanEqual, esize, s.c(4 * k + 4))),
                                  s.add64(addr0, 4 * k), s.c(4));
    const uint32_t wide_end = s.new_block();
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(mg);
    s.x.cur_gen++;
    for (uint32_t k = 1; k < 4; k++)
        raw[k] = s.m.op(spv::OpPhi, s.t_u32, {z, pre, rw[k - 1], wide_end});
}

FmtChannels fmt_channels(Mem& s, uint32_t w3, uint32_t meta64, int want_n) {
    FmtChannels f;
    f.meta64 = meta64;
    f.kind = s.meta_field(f.meta64, 52, 7), f.esize = s.meta_field(f.meta64, 55, 0x1f);
    f.ncomp = s.meta_field(f.meta64, 60, 7);
    for (int c = 0; c < want_n; c++) {
        f.ds[c] = s.bin_op(spv::OpBitwiseAnd, c ? s.bin_op(spv::OpShiftRightLogical, w3, s.c(3u * c)) : w3, s.c(7));
        const uint32_t j = s.bin_op(spv::OpBitwiseAnd, f.ds[c], s.c(3));
        f.entry[c] =
            s.m.op(spv::OpUConvert, s.t_u32,
                   {s.bin_op(spv::OpShiftRightLogical, f.meta64, s.u64(s.bin_op(spv::OpIMul, j, s.c(13))), s.t_u64)});
    }
    return f;
}

// Channel c from its decoded component (0 when the element is out of range: the selector still applies, so a channel
// of DST_SEL one reads one).
uint32_t fmt_channel_value(Mem& s, const FmtChannels& f, int c, uint32_t dec, bool d16) {
    const uint32_t is_int = s.lor(s.eq(f.kind, s.c(FK_UINT)), s.eq(f.kind, s.c(FK_SINT)));
    const uint32_t one = s.sel(is_int, s.c(1), s.c(d16 ? 0x3c00u : 0x3f800000u));
    const uint32_t v = s.sel(s.eq(f.ds[c], s.c(1)), one, s.c(0));
    return s.sel(s.cmp(spv::OpUGreaterThanEqual, f.ds[c], s.c(4)), dec, v);
}

int fmt_load_sites(Mem& s) {
    if (const auto it = s.x.writer_cache.find("mem.fmt_load_sites"); it != s.x.writer_cache.end())
        return int(it->second);
    // of the program (desc_plan.h): the lowering counted the same loads before it gave any its operands
    const int sites = int(mem::fmt_load_sites(*s.x.program));
    s.x.writer_cache["mem.fmt_load_sites"] = uint32_t(sites);
    return sites;
}

bool fmt_load_out_of_line(Mem& s) {
    return uint32_t(fmt_load_sites(s)) > kFmtLoadsOutOfLine;
}

// The bytes containing the selected field. Align down its first byte, then fetch the next word
// only if this field crosses the word boundary. Both physical loads carry their address guards.
static uint32_t load_format_field(Mem& s, uint32_t base, uint32_t inb, uint32_t entry, uint32_t width) {
    const uint32_t bit = s.bin_op(spv::OpBitwiseAnd, entry, s.c(127));
    const uint32_t byte = s.bin_op(spv::OpShiftRightLogical, bit, s.c(3));
    const uint32_t addr = s.bin_op(spv::OpIAdd, base, s.u64(byte), s.t_u64);
    const uint32_t aligned = s.bin_op(spv::OpBitwiseAnd, addr, s.c64(~3ull), s.t_u64);
    const uint32_t offset = s.bin_op(spv::OpBitwiseAnd, s.m.op(spv::OpUConvert, s.t_u32, {addr}), s.c(3));
    const uint32_t shift = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftLeftLogical, offset, s.c(3)),
                                    s.bin_op(spv::OpBitwiseAnd, bit, s.c(7)));
    const uint32_t lo = s.load_guarded_u32(inb, aligned);
    const uint32_t crosses = s.cmp(spv::OpUGreaterThan, s.bin_op(spv::OpIAdd, shift, width), s.c(32));
    const uint32_t lower = s.bin_op(spv::OpShiftRightLogical, lo, shift);
    const uint32_t pre = s.new_block(), high = s.m.id(), end = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {end, 0});
    s.m.op0(spv::OpBranchConditional, {crosses, high, end});
    s.m.label(high);
    const uint32_t hi = s.load_guarded_u32(s.land(inb, crosses), s.add64(aligned, 4));
    const uint32_t shifted =
        s.bin_op(spv::OpBitwiseOr, lower, s.bin_op(spv::OpShiftLeftLogical, hi, s.bin_op(spv::OpISub, s.c(32), shift)));
    s.m.op0(spv::OpBranch, {end});
    s.m.label(end);
    const uint32_t word = s.m.op(spv::OpPhi, s.t_u32, {lower, pre, shifted, high});
    return s.m.op(spv::OpBitFieldUExtract, s.t_u32, {word, s.c(0), width});
}

// Decode channels after the caller has resolved the whole element's address and bounds.
uint32_t buf_load_fmt_gen_helper(Mem& s, bool d16, int want_n) {
    const char* names[2][4] = {
        {"xlat.mem.load_fmt1_gen", "xlat.mem.load_fmt2_gen", "xlat.mem.load_fmt3_gen", "xlat.mem.load_fmt4_gen"},
        {"xlat.mem.load_fmt_d16_1_gen", "xlat.mem.load_fmt_d16_2_gen", "xlat.mem.load_fmt_d16_3_gen",
         "xlat.mem.load_fmt_d16_4_gen"}};
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const uint32_t u = s.t_u32, q = s.t_u64;
    const std::string gname =
        std::string(names[d16][want_n - 1]) + (s.coherent ? "_coh" : (s.need_ro_helper_suffix() ? "_ro" : ""));
    return s.helper(
        gname.c_str(), t_v4u, {u, q, q, s.t_bool},
        [&](const uint32_t* gp) {
            const uint32_t z = s.c(0);
            const FmtChannels gf = fmt_channels(s, gp[0], gp[1], want_n);
            const uint32_t gaddr0 = gp[2], ginb = gp[3];
            uint32_t ch[4] = {z, z, z, z};
            uint32_t raw[4];
            if (want_n > 1)
                load_element(s, ginb, gaddr0, gf.esize, raw);
            for (int c = 0; c < want_n; c++) {
                const uint32_t e = gf.entry[c];
                const uint32_t bw = s.m.op(spv::OpBitFieldUExtract, s.t_u32, {e, s.c(7), s.c(6)});
                uint32_t field;
                if (want_n == 1) {
                    field = load_format_field(s, gaddr0, ginb, e, bw);
                } else {
                    const uint32_t widx = s.m.op(spv::OpBitFieldUExtract, u, {e, s.c(5), s.c(2)});
                    const uint32_t sh = s.bin_op(spv::OpBitwiseAnd, e, s.c(31));
                    const uint32_t word =
                        s.sel(s.eq(widx, z), raw[0],
                              s.sel(s.eq(widx, s.c(1)), raw[1], s.sel(s.eq(widx, s.c(2)), raw[2], raw[3])));
                    field = s.m.op(spv::OpBitFieldUExtract, s.t_u32, {word, sh, bw});
                }
                uint32_t dec;
                if (want_n == 1 && !d16) {
                    const uint32_t pre = s.new_block(), convert = s.m.id(), end = s.m.id();
                    const uint32_t plain = s.eq(bw, s.c(32));
                    s.m.op0(spv::OpSelectionMerge, {end, 0});
                    s.m.op0(spv::OpBranchConditional, {plain, end, convert});
                    s.m.label(convert);
                    const uint32_t converted = call_decode_field_dyn(s, field, bw, gf.kind, false);
                    s.m.op0(spv::OpBranch, {end});
                    s.m.label(end);
                    dec = s.m.op(spv::OpPhi, u, {field, pre, converted, convert});
                } else {
                    dec = call_decode_field_dyn(s, field, bw, gf.kind, d16);
                }
                ch[c] = fmt_channel_value(s, gf, c, dec, d16);
            }
            return s.m.op(spv::OpCompositeConstruct, t_v4u, {ch[0], ch[1], ch[2], ch[3]});
        },
        d16 ? spv::FnCtrlDontInline : spv::FnCtrlNone);
}

// Resolve a dynamic formatted load and return its requested channels, padded to four with zeros.
// Shaders with many sites share the entire helper, including the aligned multi-channel fast path.
uint32_t buf_load_fmt_helper(Mem& s, bool d16, int want_n) {
    const char* names[2][4] = {
        {"xlat.mem.load_fmt1", "xlat.mem.load_fmt2", "xlat.mem.load_fmt3", "xlat.mem.load_fmt4"},
        {"xlat.mem.load_fmt_d16_1", "xlat.mem.load_fmt_d16_2", "xlat.mem.load_fmt_d16_3", "xlat.mem.load_fmt_d16_4"}};
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const bool ool = fmt_load_out_of_line(s);
    const uint32_t ctl = ool ? uint32_t(spv::FnCtrlDontInline) : uint32_t(spv::FnCtrlNone);
    const uint32_t u = s.t_u32, q = s.t_u64;
    const std::function<uint32_t(const uint32_t*)> body = [&](const uint32_t* p) {
        const uint32_t z = s.c(0);
        const FmtChannels f = fmt_channels(s, p[3], p[7], want_n);
        uint32_t addr0 = 0, inb = 0;
        formatted_addr_bounds(s, p[0], p[1], p[2], p[3], p[4], p[5], p[6], f.esize, addr0, inb);
        auto emit_general = [&]() -> uint32_t {
            return s.call(t_v4u, buf_load_fmt_gen_helper(s, d16, want_n), {p[3], p[7], addr0, inb});
        };
        if (!d16 && ool && want_n > 1) {
            const uint32_t bw0 = s.meta_field(f.meta64, 7, 63);
            const uint32_t plain =
                s.land(s.land(s.eq(bw0, s.c(32)), s.cmp(spv::OpUGreaterThanEqual, f.kind, s.c(FK_UINT))),
                       s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(3), s.t_u64), s.c64(0)));
            const uint32_t l_plain = s.m.id(), l_gen = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {plain, l_plain, l_gen});
            s.m.label(l_plain);
            const uint32_t one = s.sel(s.eq(f.kind, s.c(FK_FLOAT)), s.c(0x3f800000u), s.c(1));
            const uint32_t count = s.sel(s.eq(f.ncomp, z), s.c(1), f.ncomp);
            uint32_t cp[4] = {z, z, z, z};
            for (int k = 0; k < want_n; k++) {
                const uint32_t ds = f.ds[k];
                const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
                const uint32_t r =
                    s.sel(s.eq(count, s.c(1)), z,
                          s.sel(s.cmp(spv::OpUGreaterThanEqual, j, count), s.bin_op(spv::OpISub, j, count), j));
                const uint32_t wa =
                    s.bin_op(spv::OpIAdd, addr0, s.u64(s.bin_op(spv::OpShiftLeftLogical, r, s.c(2))), s.t_u64);
                const uint32_t v = s.sel(inb, s.load_psb(s.guard(inb, wa)), z);
                cp[k] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
            }
            const uint32_t v_plain = s.m.op(spv::OpCompositeConstruct, t_v4u, {cp[0], cp[1], cp[2], cp[3]});
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(l_gen);
            const uint32_t v_gen = emit_general();
            const uint32_t gen_end = s.new_block();
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            return s.m.op(spv::OpPhi, t_v4u, {v_plain, l_plain, v_gen, gen_end});
        }
        if (d16) {
            // Fast path for plain 16-bit (16/16_16/16_16_16_16 x UINT/SINT/FLOAT: bit-exact pass-through) and plain
            // 32-bit (32/32_32/32_32_32/32_32_32_32 x UINT/SINT/FLOAT: direct aligned loads without general format
            // decoding) formats. Branches depend only on the descriptor format and address alignment (invariant 6).
            const uint32_t bw0 = s.meta_field(f.meta64, 7, 63);
            const uint32_t al_mask = s.m.op(spv::OpSelect, q, {s.eq(f.esize, s.c(2)), s.c64(1), s.c64(3)});
            const uint32_t al_ok = s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, al_mask, q), s.c64(0));
            const uint32_t plain_kind = s.cmp(spv::OpUGreaterThanEqual, f.kind, s.c(FK_UINT));
            const uint32_t is_p16 = s.land(s.eq(bw0, s.c(16)), plain_kind);
            const uint32_t is_p32 = s.land(s.eq(bw0, s.c(32)), plain_kind);
            const uint32_t use_fast = s.land(al_ok, s.lor(is_p16, is_p32));
            const uint32_t l_fast = s.m.id(), l_gen = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {use_fast, l_fast, l_gen});
            s.m.label(l_fast);
            const uint32_t one = s.sel(s.eq(f.kind, s.c(FK_FLOAT)), s.c(0x3c00u), s.c(1));
            const uint32_t l_p16 = s.m.id(), l_p32 = s.m.id(), mg_f = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg_f, 0});
            s.m.op0(spv::OpBranchConditional, {is_p16, l_p16, l_p32});
            s.m.label(l_p16);
            const uint32_t al4 = s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(~3ull), q);
            const uint32_t w0 = s.sel(inb, s.load_psb(s.guard(inb, al4)), z);
            const uint32_t is2 = s.eq(f.esize, s.c(2));
            const uint32_t is8 = s.eq(f.esize, s.c(8));
            const uint32_t hi2 = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(2), q), s.c64(0));
            const uint32_t h0 =
                s.bin_op(spv::OpBitwiseAnd,
                         s.sel(s.land(is2, hi2), s.bin_op(spv::OpShiftRightLogical, w0, s.c(16)), w0), s.c(0xffff));
            const uint32_t h1 = s.bin_op(spv::OpShiftRightLogical, w0, s.c(16));
            const uint32_t inb8 = s.land(inb, is8);
            const uint32_t w1 = s.sel(inb8, s.load_psb(s.guard(inb8, s.add64(al4, 4))), z);
            const uint32_t h2 = s.bin_op(spv::OpBitwiseAnd, w1, s.c(0xffff));
            const uint32_t h3 = s.bin_op(spv::OpShiftRightLogical, w1, s.c(16));
            const uint32_t n1 = s.eq(f.ncomp, s.c(1));
            const uint32_t n2 = s.eq(f.ncomp, s.c(2));
            uint32_t cp16[4] = {z, z, z, z};
            for (int k = 0; k < want_n; k++) {
                const uint32_t ds = f.ds[k];
                const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
                const uint32_t r = s.sel(n1, z, s.sel(n2, s.bin_op(spv::OpBitwiseAnd, j, s.c(1)), j));
                const uint32_t v = s.sel(s.eq(r, z), h0, s.sel(s.eq(r, s.c(1)), h1, s.sel(s.eq(r, s.c(2)), h2, h3)));
                cp16[k] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
            }
            const uint32_t v_p16 = s.m.op(spv::OpCompositeConstruct, t_v4u, {cp16[0], cp16[1], cp16[2], cp16[3]});
            s.m.op0(spv::OpBranch, {mg_f});
            s.m.label(l_p32);
            const uint32_t count32 = s.sel(s.eq(f.ncomp, z), s.c(1), f.ncomp);
            const uint32_t is_flt = s.eq(f.kind, s.c(FK_FLOAT));
            const uint32_t is_uint = s.eq(f.kind, s.c(FK_UINT));
            auto cvt_p32 = [&](uint32_t raw) {
                const uint32_t h_flt = typed_f32_to_f16(s, raw);
                const uint32_t h_uint = s.sel(s.cmp(spv::OpUGreaterThan, raw, s.c(0xffff)), s.c(0xffff), raw);
                uint32_t h_sint = s.sel(s.cmp(OpSLessThan, raw, s.c(0xffff8000u)), s.c(0xffff8000u), raw);
                h_sint = s.sel(s.cmp(OpSGreaterThan, h_sint, s.c(0x7fff)), s.c(0x7fff), h_sint);
                h_sint = s.bin_op(spv::OpBitwiseAnd, h_sint, s.c(0xffff));
                return s.sel(is_flt, h_flt, s.sel(is_uint, h_uint, h_sint));
            };
            uint32_t v_p32 = 0, p32_end = l_p32;
            if (want_n >= 2) {
                // Single-component 32-bit formats (e.g. 32_FLOAT format 22): load and convert word 0 ONCE instead of
                // repeating the load and 30-op typed_f32_to_f16 conversion for every channel.
                const uint32_t is_n1 = s.eq(count32, s.c(1));
                const uint32_t l_n1 = s.m.id(), l_nm = s.m.id(), mg_32 = s.m.id();
                s.m.op0(spv::OpSelectionMerge, {mg_32, 0});
                s.m.op0(spv::OpBranchConditional, {is_n1, l_n1, l_nm});
                s.m.label(l_n1);
                const uint32_t raw0 = s.load_psb(s.guard(inb, addr0));
                const uint32_t v0 = s.sel(inb, cvt_p32(raw0), z);
                uint32_t cp1[4] = {z, z, z, z};
                for (int k = 0; k < want_n; k++) {
                    const uint32_t ds = f.ds[k];
                    cp1[k] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v0, s.sel(s.eq(ds, s.c(1)), one, z));
                }
                const uint32_t vn1 = s.m.op(spv::OpCompositeConstruct, t_v4u, {cp1[0], cp1[1], cp1[2], cp1[3]});
                s.m.op0(spv::OpBranch, {mg_32});
                s.m.label(l_nm);
                uint32_t cpm[4] = {z, z, z, z};
                for (int k = 0; k < want_n; k++) {
                    const uint32_t ds = f.ds[k];
                    const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
                    const uint32_t r =
                        s.sel(s.cmp(spv::OpUGreaterThanEqual, j, count32), s.bin_op(spv::OpISub, j, count32), j);
                    const uint32_t wa =
                        s.bin_op(spv::OpIAdd, addr0, s.u64(s.bin_op(spv::OpShiftLeftLogical, r, s.c(2))), q);
                    const uint32_t raw = s.load_psb(s.guard(inb, wa));
                    const uint32_t v = s.sel(inb, cvt_p32(raw), z);
                    cpm[k] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
                }
                const uint32_t vnm = s.m.op(spv::OpCompositeConstruct, t_v4u, {cpm[0], cpm[1], cpm[2], cpm[3]});
                s.m.op0(spv::OpBranch, {mg_32});
                s.m.label(mg_32);
                v_p32 = s.m.op(spv::OpPhi, t_v4u, {vn1, l_n1, vnm, l_nm});
                p32_end = mg_32;
            } else {
                const uint32_t ds = f.ds[0];
                const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
                const uint32_t r =
                    s.sel(s.eq(count32, s.c(1)), z,
                          s.sel(s.cmp(spv::OpUGreaterThanEqual, j, count32), s.bin_op(spv::OpISub, j, count32), j));
                const uint32_t wa =
                    s.bin_op(spv::OpIAdd, addr0, s.u64(s.bin_op(spv::OpShiftLeftLogical, r, s.c(2))), q);
                const uint32_t raw = s.load_psb(s.guard(inb, wa));
                const uint32_t v = s.sel(inb, cvt_p32(raw), z);
                const uint32_t c0 =
                    s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
                v_p32 = s.m.op(spv::OpCompositeConstruct, t_v4u, {c0, z, z, z});
            }
            s.m.op0(spv::OpBranch, {mg_f});
            s.m.label(mg_f);
            const uint32_t v_plain = s.m.op(spv::OpPhi, t_v4u, {v_p16, l_p16, v_p32, p32_end});
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(l_gen);
            const uint32_t v_gen = emit_general();
            const uint32_t gen_end = s.new_block();
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            return s.m.op(spv::OpPhi, t_v4u, {v_plain, mg_f, v_gen, gen_end});
        }
        return emit_general();
    };
    const std::string name =
        std::string(names[d16][want_n - 1]) + (s.coherent ? "_coh" : (s.need_ro_helper_suffix() ? "_ro" : ""));
    return s.helper(name.c_str(), t_v4u, {u, u, u, u, u, u, u, q}, body, ctl);
}

// All formats with 32-bit components take the plain store path. Every remaining layout fits
// in 64 bits. The caller has already swizzled the source and excluded empty/out-of-bounds elements.
static uint32_t encode_packed_element(Mem& s, uint32_t channels, uint32_t meta, bool d16) {
    static_assert(std::all_of(std::begin(kBufFmt), std::end(kBufFmt),
                              [](const FmtInfo& f) { return f.esize <= 8 || (f.bits[0] == 32 && f.kind >= FK_UINT); }));
    const uint32_t u = s.t_u32, q = s.t_u64, z = s.c(0);
    const uint32_t fn = s.helper(
        d16 ? "xlat.mem.encode_elem_d16" : "xlat.mem.encode_elem", q, {s.m.t_vec(u, 4), q},
        [&](const uint32_t* p) {
            const uint32_t count = s.meta_field(p[1], 60, 7), kind = s.meta_field(p[1], 52, 7);
            const uint32_t before = s.new_block(), head = s.m.id(), cont = s.m.id(), end = s.m.id();
            const uint32_t k = s.m.id(), next = s.m.id(), bits = s.m.id(), packed = s.m.id();
            const uint32_t entries = s.m.id(), rest = s.m.id();
            s.m.op0(spv::OpBranch, {head});
            s.m.label(head);
            spv::Module::put(s.m.code, spv::OpPhi, {u, k, z, before, next, cont});
            spv::Module::put(s.m.code, spv::OpPhi, {q, entries, p[1], before, rest, cont});
            spv::Module::put(s.m.code, spv::OpPhi, {q, bits, s.c64(0), before, packed, cont});
            s.m.op0(spv::OpLoopMerge, {end, cont, spv::LoopCtrlDontUnroll});
            s.m.op0(spv::OpBranch, {cont});
            s.m.label(cont);
            const uint32_t entry = s.m.op(spv::OpUConvert, u, {entries});
            const uint32_t width = s.m.op(spv::OpBitFieldUExtract, u, {entry, s.c(7), s.c(6)});
            const uint32_t offset = s.bin_op(spv::OpBitwiseAnd, entry, s.c(127));
            const uint32_t v = s.m.op(spv::OpVectorExtractDynamic, u, {p[0], k});
            const uint32_t vf = d16 ? f16_to_f32(s, v) : v;
            const uint32_t vs =
                d16 ? s.bin_op(spv::OpShiftRightArithmetic, s.bin_op(spv::OpShiftLeftLogical, v, s.c(16)), s.c(16)) : v;
            const uint32_t field = call_encode_field_dyn(s, vf, v, vs, width, kind);
            const uint32_t placed = s.bin_op(spv::OpShiftLeftLogical, s.u64(field), offset, q);
            spv::Module::put(s.m.code, spv::OpBitwiseOr, {q, packed, bits, placed});
            spv::Module::put(s.m.code, spv::OpShiftRightLogical, {q, rest, entries, s.c(13)});
            spv::Module::put(s.m.code, spv::OpIAdd, {u, next, k, s.c(1)});
            s.m.op0(spv::OpBranchConditional, {s.cmp(spv::OpULessThan, next, count), head, end});
            s.m.label(end);
            return packed;
        },
        d16 ? spv::FnCtrlDontInline : spv::FnCtrlNone);
    return s.call(q, fn, {channels, meta});
}

// The general formatted store, buffer_store_format_xyzw (d16 false) and _d16_xyzw (true):
// (w0, w1, w2, w3, bidx, boff, so, src_v4, meta64) -> void. Writes exactly the element's bytes, only in range.
uint32_t buf_store_fmt_helper(Mem& s, bool d16) {
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const uint32_t u = s.t_u32, q = s.t_u64;
    const std::function<uint32_t(const uint32_t*)> body = [&](const uint32_t* p) {
        const uint32_t w3 = p[3], src_v4 = p[7];
        const uint32_t meta64 = p[8];
        const uint32_t kind = s.meta_field(meta64, 52, 7), esize = s.meta_field(meta64, 55, 0x1f);
        const uint32_t ncomp = s.meta_field(meta64, 60, 7);
        uint32_t addr0 = 0, inb = 0;
        formatted_addr_bounds(s, p[0], p[1], p[2], w3, p[4], p[5], p[6], esize, addr0, inb);
        const uint32_t then = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {inb, then, mg});
        s.m.label(then);
        // Plain 16-bit and plain 32-bit UINT/SINT/FLOAT formats skip the general 64-bit norm/small-float encoder.
        // For d16 stores, plain 16-bit passes bits through directly and plain 32-bit widens halves via f16_to_f32 /
        // zext / sext (avoiding the general encoder on 32_FLOAT format 22).
        const uint32_t bw0 = s.meta_field(meta64, 7, 63);
        const uint32_t plain_kind = s.cmp(spv::OpUGreaterThanEqual, kind, s.c(FK_UINT));
        const uint32_t is_p16 = s.land(s.eq(bw0, s.c(16)), plain_kind);
        const uint32_t is_p32 = s.land(s.eq(bw0, s.c(32)), plain_kind);
        const uint32_t plain_st = d16 ? s.lor(is_p16, is_p32) : is_p32;
        const uint32_t ds_x = s.bin_op(spv::OpBitwiseAnd, w3, s.c(7));
        const uint32_t ds_y = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w3, s.c(3)), s.c(7));
        const uint32_t ds_z = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w3, s.c(6)), s.c(7));
        const uint32_t two_xy = s.land(s.eq(ds_y, s.c(5)), s.cmp(spv::OpULessThan, ds_z, s.c(4)));
        const uint32_t use_w_for_1 = s.land(s.eq(ncomp, s.c(2)), s.lnot(two_xy));
        const uint32_t swap_rb = s.land(s.cmp(spv::OpUGreaterThanEqual, ncomp, s.c(3)),
                                        s.land(s.eq(ds_x, s.c(6)), s.land(s.eq(ds_y, s.c(5)), s.eq(ds_z, s.c(4)))));
        uint32_t src[4];
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t word = s.m.op(spv::OpCompositeExtract, u, {src_v4, d16 ? k / 2 : k});
            src[k] = d16 ? s.m.op(spv::OpBitFieldUExtract, u, {word, s.c(16 * (k % 2)), s.c(16)}) : word;
        }
        const uint32_t ch[4] = {s.sel(swap_rb, src[2], src[0]), s.sel(use_w_for_1, src[3], src[1]),
                                s.sel(swap_rb, src[0], src[2]), src[3]};
        const uint32_t l_pf = s.m.id(), l_gf = s.m.id(), mg_pf = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg_pf, 0});
        s.m.op0(spv::OpBranchConditional, {plain_st, l_pf, l_gf});
        s.m.label(l_pf);
        if (d16) {
            const uint32_t l_s16 = s.m.id(), l_s32 = s.m.id(), mg_d16 = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg_d16, 0});
            s.m.op0(spv::OpBranchConditional, {is_p16, l_s16, l_s32});
            s.m.label(l_s16);
            const uint32_t p0 = s.bin_op(spv::OpBitwiseOr, ch[0], s.bin_op(spv::OpShiftLeftLogical, ch[1], s.c(16)));
            const uint32_t p1 = s.bin_op(spv::OpBitwiseOr, ch[2], s.bin_op(spv::OpShiftLeftLogical, ch[3], s.c(16)));
            const uint32_t l2 = s.m.id(), l48 = s.m.id(), m16 = s.m.id();
            const uint32_t is2 = s.eq(esize, s.c(2));
            s.m.op0(spv::OpSelectionMerge, {m16, 0});
            s.m.op0(spv::OpBranchConditional, {is2, l2, l48});
            s.m.label(l2);
            store_short_any(s, addr0, ch[0]);
            s.m.op0(spv::OpBranch, {m16});
            s.m.label(l48);
            store_dword_any(s, addr0, p0);
            store_dword_checked(s, s.eq(esize, s.c(8)), s.add64(addr0, 4), p1);
            s.m.op0(spv::OpBranch, {m16});
            s.m.label(m16);
            s.m.op0(spv::OpBranch, {mg_d16});
            s.m.label(l_s32);
            const uint32_t is_flt = s.eq(kind, s.c(FK_FLOAT));
            const uint32_t is_uint = s.eq(kind, s.c(FK_UINT));
            auto widen16 = [&](uint32_t h) {
                const uint32_t vf = f16_to_f32(s, h);
                const uint32_t vs =
                    s.bin_op(spv::OpShiftRightArithmetic, s.bin_op(spv::OpShiftLeftLogical, h, s.c(16)), s.c(16));
                return s.sel(is_flt, vf, s.sel(is_uint, h, vs));
            };
            store_dword_any(s, addr0, widen16(ch[0]));
            const uint32_t has_more = s.cmp(spv::OpUGreaterThan, esize, s.c(4));
            const uint32_t l_more = s.m.id(), mg_s32 = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg_s32, 0});
            s.m.op0(spv::OpBranchConditional, {has_more, l_more, mg_s32});
            s.m.label(l_more);
            for (uint32_t k = 1; k < 4; k++)
                store_dword_checked(s, s.cmp(spv::OpUGreaterThanEqual, esize, s.c(4 * k + 4)), s.add64(addr0, 4 * k),
                                    widen16(ch[k]));
            s.m.op0(spv::OpBranch, {mg_s32});
            s.m.label(mg_s32);
            s.m.op0(spv::OpBranch, {mg_d16});
            s.m.label(mg_d16);
        } else {
            store_dword_any(s, addr0, ch[0]);
            for (uint32_t k = 1; k < 4; k++)
                store_dword_checked(s, s.cmp(spv::OpUGreaterThanEqual, esize, s.c(4 * k + 4)), s.add64(addr0, 4 * k),
                                    ch[k]);
        }
        s.m.op0(spv::OpBranch, {mg_pf});
        s.m.label(l_gf);
        const uint32_t channels = s.m.op(spv::OpCompositeConstruct, t_v4u, ch, 4);
        const uint32_t packed = encode_packed_element(s, channels, meta64, d16);
        const uint32_t out_w[2] = {s.m.op(spv::OpUConvert, u, {packed}), s.meta_field(packed, 32, ~0u)};
        // the element's bytes: a byte, a short, or whole words
        const uint32_t l_ge4 = s.m.id(), l_lt4 = s.m.id(), l_1 = s.m.id(), l_2 = s.m.id(), l_sub = s.m.id(),
                       mg2 = s.m.id();
        const uint32_t ge4 = s.cmp(spv::OpUGreaterThanEqual, esize, s.c(4));
        s.m.op0(spv::OpSelectionMerge, {mg2, 0});
        s.m.op0(spv::OpBranchConditional, {ge4, l_ge4, l_lt4});
        s.m.label(l_ge4);
        store_dword_any(s, addr0, out_w[0]);
        store_dword_checked(s, s.eq(esize, s.c(8)), s.add64(addr0, 4), out_w[1]);
        s.m.op0(spv::OpBranch, {mg2});
        s.m.label(l_lt4);
        s.m.op0(spv::OpSelectionMerge, {l_sub, 0});
        spv::Module::put(s.m.code, spv::OpSwitch, {esize, l_sub, 1, l_1, 2, l_2});
        s.m.label(l_1);
        store_byte_any(s, addr0, out_w[0]);
        s.m.op0(spv::OpBranch, {l_sub});
        s.m.label(l_2);
        store_short_any(s, addr0, out_w[0]);
        s.m.op0(spv::OpBranch, {l_sub});
        s.m.label(l_sub);
        s.m.op0(spv::OpBranch, {mg2});
        s.m.label(mg2);
        s.m.op0(spv::OpBranch, {mg_pf});
        s.m.label(mg_pf);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        return 0u;
    };
    const std::string name =
        std::string(d16 ? "xlat.mem.store_fmt_d16" : "xlat.mem.store_fmt") + (s.coherent ? "_coh" : "");
    return s.helper(name.c_str(), s.t_void, {u, u, u, u, u, u, u, t_v4u, q}, body);
}

} // namespace xlat::ir::mem
