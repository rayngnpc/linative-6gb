// Unit E1: integer ALU (IAdd..ICmp16) and MovRelRead/MovRelWrite -> SPIR-V.
// The formulas are today's lowerings (src/lower/u1_salu.cpp, u2_valu_int.cpp, movrel.cpp), proven by the form families
// tests/forms/{u1_salu,u2_valu_int,movrel}.py against the reference interpreter and the console's own code on hardware.
#include "spv_emit.h"

#include <vector>

namespace xlat::ir {

namespace {

enum : uint32_t { G_UMin = 38, G_SMin = 39, G_UMax = 41, G_SMax = 42, G_FindILsb = 73, G_FindUMsb = 75 };
enum : uint16_t {
    OpUMulExtended = 151,
    OpSMulExtended = 152,
    OpSGreaterThan = 173,
    OpSGreaterThanEqual = 175,
    OpSLessThan = 177,
    OpSLessThanEqual = 179,
    OpBitReverse = 204,
};

struct IntW {
    SpvEmitCtx& ctx;
    const IrInst& ins;
    uint32_t u32, u64, b1;

    uint32_t a(int k) { return ctx.val(ins.args[k]); }
    uint32_t c(uint32_t v) { return ctx.c32(v); }
    uint32_t op(uint16_t o, uint32_t x, uint32_t y) { return ctx.bin_op(o, u32, x, y); }
    uint32_t op64(uint16_t o, uint32_t x, uint32_t y) { return ctx.bin_op(o, u64, x, y); }
    uint32_t cmp(uint16_t o, uint32_t x, uint32_t y) { return ctx.bin_op(o, b1, x, y); }
    uint32_t sel(uint32_t cnd, uint32_t t, uint32_t f) { return ctx.sel(u32, cnd, t, f); }
    uint32_t nz(uint32_t x) { return cmp(spv::OpINotEqual, x, c(0)); }
    uint32_t inot(uint32_t x) { return ctx.un_op(spv::OpNot, u32, x); }
    uint32_t g(uint32_t e, uint32_t x, uint32_t y) { return ctx.glsl(e, u32, {x, y}); }
    uint32_t to64(uint32_t x) { return ctx.un_op(spv::OpUConvert, u64, x); }
    uint32_t lo(uint32_t x64) { return ctx.un_op(spv::OpUConvert, u32, x64); }
    uint32_t hi(uint32_t x64) { return lo(op64(spv::OpShiftRightLogical, x64, c(32))); }
    uint32_t pair(uint32_t lo32, uint32_t hi32) { // lo | hi << 32
        return op64(spv::OpBitwiseOr, to64(lo32), op64(spv::OpShiftLeftLogical, to64(hi32), c(32)));
    }
    // A shift count taken modulo the width, as the console takes it. The lifter masks most counts already; a constant
    // in range needs no second mask.
    uint32_t mod(int k, uint32_t m) {
        uint32_t v = 0;
        if (ctx.ir.is_const32(ins.args[k], v) && v <= m)
            return a(k);
        return op(spv::OpBitwiseAnd, a(k), c(m));
    }
    uint32_t mulhi(uint16_t o, uint32_t x, uint32_t y) {
        const uint32_t st2 = ctx.m.intern(spv::OpTypeStruct, {u32, u32});
        return ctx.m.op(spv::OpCompositeExtract, u32, {ctx.m.op(o, st2, {x, y}), 1});
    }
    uint32_t sext24(uint32_t x) { return op(spv::OpShiftRightArithmetic, op(spv::OpShiftLeftLogical, x, c(8)), c(8)); }
    // Leading zeros (or sign bits once x is folded to its magnitude), -1 when there are none.
    uint32_t flbit(uint32_t x) { return sel(nz(x), op(spv::OpISub, c(31), ctx.glsl(G_FindUMsb, u32, {x})), c(~0u)); }
    uint32_t half(uint32_t x, bool high) {
        return high ? op(spv::OpShiftRightLogical, x, c(16)) : op(spv::OpBitwiseAnd, x, c(0xffff));
    }
    // A 16-bit result written into a 32-bit register: the other half keeps the old value (opsel bit 3 names the half
    // written). An SDWA form (no keep_hi) is refused: its source byte selections do not reach the form.
    bool put16(ValueId id, uint32_t r16) {
        if (!u16_keep_hi(ins.imm))
            return ctx.fail(Reason::unsupported_form, ins, "SDWA 16-bit integer operation");
        if (u16_clamp(ins.imm))
            return ctx.fail(Reason::unsupported_form, ins, "clamp on a 16-bit integer operation");
        const uint32_t old = a(2);
        ctx.set_val(id, (u16_opsel(ins.imm) & 8)
                            ? op(spv::OpBitwiseOr, op(spv::OpBitwiseAnd, old, c(0xffff)),
                                 op(spv::OpShiftLeftLogical, r16, c(16)))
                            : op(spv::OpBitwiseOr, op(spv::OpBitwiseAnd, old, c(0xffff0000u)), r16));
        return true;
    }
};

uint16_t cmp_opcode(CmpPred p, bool sig) {
    switch (p) {
    case CmpPred::EQ:
        return spv::OpIEqual;
    case CmpPred::NE:
        return spv::OpINotEqual;
    case CmpPred::LT:
        return sig ? uint16_t(OpSLessThan) : uint16_t(spv::OpULessThan);
    case CmpPred::LE:
        return sig ? uint16_t(OpSLessThanEqual) : uint16_t(spv::OpULessThanEqual);
    case CmpPred::GT:
        return sig ? uint16_t(OpSGreaterThan) : uint16_t(spv::OpUGreaterThan);
    case CmpPred::GE:
        return sig ? uint16_t(OpSGreaterThanEqual) : uint16_t(spv::OpUGreaterThanEqual);
    default:
        return 0;
    }
}

// MovRelRead: a switch on M0 (an SGPR, the same in every lane): one case per register from the base to the program's
// count. Past them, a register the program never names reads 0 and one past the allocation reads v0.
bool movrel_read(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    IntW w{ctx, ins, ctx.t_u32, ctx.t_u64, ctx.t_bool};
    const uint32_t base = movrel_base(ins.imm), alloc = movrel_alloc(ins.imm);
    const uint32_t m0 = w.a(0);
    std::vector<uint32_t> vals;
    vals.reserve(ins.extra.size() + 1);
    for (ValueId v : ins.extra)
        vals.push_back(ctx.val(v));
    vals.push_back(w.sel(w.cmp(spv::OpULessThan, m0, w.c(alloc > base ? alloc - base : 0)), w.c(0), w.a(1)));
    if (vals.size() == 1) {
        ctx.set_val(id, vals[0]);
        return true;
    }
    const uint32_t n = uint32_t(ins.extra.size());
    std::vector<uint32_t> lbl(n + 2);
    for (uint32_t& l : lbl)
        l = ctx.m.id();
    const uint32_t dflt = lbl[n], merge = lbl[n + 1];
    std::vector<uint32_t> sw = {m0, dflt};
    for (uint32_t k = 0; k < n; k++)
        sw.insert(sw.end(), {k, lbl[k]});
    ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
    spv::Module::put(ctx.m.code, spv::OpSwitch, sw.data(), sw.size());
    std::vector<uint32_t> phi;
    phi.reserve(2 * (n + 1));
    for (uint32_t k = 0; k <= n; k++) {
        ctx.m.label(lbl[k]);
        ctx.m.op0(spv::OpBranch, {merge});
        phi.insert(phi.end(), {vals[k], lbl[k]});
    }
    ctx.m.label(merge);
    ctx.set_val(id, ctx.m.op(spv::OpPhi, ctx.t_u32, phi.data(), phi.size()));
    return true;
}

// MovRelWrite: register base+k takes the value where M0 == k in an active lane, and keeps its old value elsewhere; an
// M0 past the registers the program names writes nothing.
bool movrel_write(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    if (ins.extra.empty())
        return true;
    IntW w{ctx, ins, ctx.t_u32, ctx.t_u64, ctx.t_bool};
    const uint32_t m0 = w.a(0), v = w.a(1), exec = w.a(2);
    std::vector<uint32_t> out;
    out.reserve(ins.extra.size());
    for (uint32_t k = 0; k < ins.extra.size(); k++) {
        const uint32_t hit = ctx.bin_op(spv::OpLogicalAnd, w.b1, exec, w.cmp(spv::OpIEqual, m0, w.c(k)));
        out.push_back(w.sel(hit, v, ctx.val(ins.extra[k])));
    }
    ctx.set_tuple(id, out);
    return true;
}

} // namespace

// Opt-in VK_KHR_shader_integer_dot_product (Vulkan 1.3): recognize a 4x8-bit packed byte dot-product sum tree
// `sum_{k=0..3} byte_k(A) * byte_k(B) [+ acc]` and lower to a single OpSDot / OpUDot (PackedVectorFormat4x8Bit).
bool try_emit_packed_dot4(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    if (!ctx.opts.caps.integer_dot_product || ins.ty != Ty::U32)
        return false;
    struct ByteExt {
        ValueId src = 0;
        uint32_t lane = 0;
        bool is_signed = false;
        bool ok = false;
    };
    auto match_byte = [&](ValueId v) -> ByteExt {
        if (!v || v >= ctx.ir.insts.size())
            return {};
        const IrInst& i = ctx.ir.insts[v];
        uint32_t c0 = 0, c1 = 0;
        if ((i.op == Op::IBfeU || i.op == Op::IBfeS) && ctx.ir.is_const32(i.args[1], c0) &&
            ctx.ir.is_const32(i.args[2], c1) && (c1 & 31u) == 8u && (c0 & 7u) == 0u && c0 <= 24u)
            return {i.args[0], c0 >> 3, i.op == Op::IBfeS, true};
        if (i.op == Op::IAnd) {
            ValueId x = 0;
            if (ctx.ir.is_const32(i.args[1], c0) && c0 == 0xffu)
                x = i.args[0];
            else if (ctx.ir.is_const32(i.args[0], c0) && c0 == 0xffu)
                x = i.args[1];
            if (x && x < ctx.ir.insts.size()) {
                const IrInst& xi = ctx.ir.insts[x];
                if (xi.op == Op::ILShr && ctx.ir.is_const32(xi.args[1], c1) && (c1 & 7u) == 0u && c1 <= 24u)
                    return {xi.args[0], c1 >> 3, false, true};
                return {x, 0, false, true};
            }
        }
        if ((i.op == Op::ILShr || i.op == Op::IAShr) && ctx.ir.is_const32(i.args[1], c1) && (c1 & 31u) == 24u)
            return {i.args[0], 3, i.op == Op::IAShr, true};
        return {};
    };
    ValueId terms[5] = {};
    int nterms = 0;
    auto collect = [&](auto& self, ValueId v, int depth) -> bool {
        if (!v || v >= ctx.ir.insts.size() || depth > 5)
            return false;
        const IrInst& vi = ctx.ir.insts[v];
        if (vi.ty == Ty::U32 && vi.block == ins.block && (vi.op == Op::IAdd || vi.op == Op::IAdd3)) {
            if (!self(self, vi.args[0], depth + 1) || !self(self, vi.args[1], depth + 1))
                return false;
            if (vi.op == Op::IAdd3 && !self(self, vi.args[2], depth + 1))
                return false;
            return true;
        }
        if (nterms >= 5)
            return false;
        terms[nterms++] = v;
        return true;
    };
    if (!collect(collect, id, 0) || nterms < 4)
        return false;
    ValueId vec_a = 0, vec_b = 0, acc = 0;
    bool is_signed = false, have_pair = false;
    uint32_t lane_mask = 0;
    for (int t = 0; t < nterms; t++) {
        const IrInst& ti = ctx.ir.insts[terms[t]];
        ByteExt ba{}, bb{};
        if (ti.op == Op::IMul && ti.ty == Ty::U32) {
            ba = match_byte(ti.args[0]);
            bb = match_byte(ti.args[1]);
        }
        if (ba.ok && bb.ok && ba.lane == bb.lane && ba.is_signed == bb.is_signed) {
            if (!have_pair) {
                vec_a = ba.src;
                vec_b = bb.src;
                is_signed = ba.is_signed;
                have_pair = true;
            }
            const bool direct = (ba.src == vec_a && bb.src == vec_b);
            const bool swapped = (ba.src == vec_b && bb.src == vec_a);
            if ((direct || swapped) && ba.is_signed == is_signed && !((lane_mask >> ba.lane) & 1u)) {
                lane_mask |= 1u << ba.lane;
                continue;
            }
        }
        if (acc || nterms == 4)
            return false;
        acc = terms[t];
    }
    if (lane_mask != 0xfu)
        return false;
    ctx.m.capability(spv::CapDotProduct);
    ctx.m.capability(spv::CapDotProductInput4x8BitPacked);
    ctx.m.extension("SPV_KHR_integer_dot_product");
    const uint32_t dot = ctx.m.op(is_signed ? spv::OpSDot : spv::OpUDot, ctx.t_u32,
                                  {ctx.val(vec_a), ctx.val(vec_b), spv::PackedVectorFormat4x8Bit});
    ctx.set_val(id, acc ? ctx.bin_op(spv::OpIAdd, ctx.t_u32, dot, ctx.val(acc)) : dot);
    return true;
}

bool emit_int_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    IntW w{ctx, ins, ctx.t_u32, ctx.t_u64, ctx.t_bool};
    const uint32_t u32 = w.u32, b1 = w.b1;
    auto set = [&](uint32_t v) {
        ctx.set_val(id, v);
        return true;
    };

    switch (ins.op) {
    case Op::IAdd:
        if (try_emit_packed_dot4(ctx, id, ins))
            return true;
        return set(ctx.bin_op(spv::OpIAdd, ctx.spv_type(ins.ty), w.a(0), w.a(1)));
    case Op::ISub:
        return set(ctx.bin_op(spv::OpISub, ctx.spv_type(ins.ty), w.a(0), w.a(1)));
    case Op::IAddCarry: {
        // Tuple(U32 sum, B1 carry_or_ovf); sub == 0 unsigned carry, sub == 1 signed overflow (s_add_i32/s_addk_i32).
        const uint32_t a = w.a(0), b = w.a(1);
        const uint32_t sum = w.op(spv::OpIAdd, a, b);
        if (!ctx.is_carry_out_used(id)) {
            ctx.set_tuple(id, {sum, 0});
            return true;
        }
        uint32_t flag = 0;
        if (ins.sub == 0) {
            flag = w.cmp(spv::OpULessThan, sum, a);
        } else { // signed overflow: ((sum ^ a) & (sum ^ b)) has its sign bit set
            const uint32_t ov =
                w.op(spv::OpBitwiseAnd, w.op(spv::OpBitwiseXor, sum, a), w.op(spv::OpBitwiseXor, sum, b));
            flag = w.cmp(OpSLessThan, ov, w.c(0));
        }
        ctx.set_tuple(id, {sum, flag});
        return true;
    }
    case Op::ISubBorrow: {
        // Tuple(U32 diff, B1 borrow_or_ovf); sub == 0 unsigned borrow, sub == 1 signed overflow (s_sub_i32).
        const uint32_t a = w.a(0), b = w.a(1);
        const uint32_t diff = w.op(spv::OpISub, a, b);
        if (!ctx.is_carry_out_used(id)) {
            ctx.set_tuple(id, {diff, 0});
            return true;
        }
        uint32_t flag = 0;
        if (ins.sub == 0) {
            flag = w.cmp(spv::OpULessThan, a, b);
        } else { // signed overflow of a - b: ((a ^ b) & (a ^ diff)) has its sign bit set
            const uint32_t ov =
                w.op(spv::OpBitwiseAnd, w.op(spv::OpBitwiseXor, a, b), w.op(spv::OpBitwiseXor, a, diff));
            flag = w.cmp(OpSLessThan, ov, w.c(0));
        }
        ctx.set_tuple(id, {diff, flag});
        return true;
    }
    case Op::IAddCoCi: { // Tuple(U32 sum, B1 carry): a + b + cin
        const uint32_t cin = w.sel(w.a(2), w.c(1), w.c(0));
        if (!ctx.is_carry_out_used(id)) {
            uint32_t c0 = 0, c1 = 0;
            const bool a_zero = ctx.ir.is_const32(ins.args[0], c0) && c0 == 0;
            const bool b_zero = ctx.ir.is_const32(ins.args[1], c1) && c1 == 0;
            uint32_t sum = 0;
            if (a_zero && b_zero)
                sum = cin;
            else if (a_zero)
                sum = w.op(spv::OpIAdd, w.a(1), cin);
            else if (b_zero)
                sum = w.op(spv::OpIAdd, w.a(0), cin);
            else
                sum = w.op(spv::OpIAdd, w.op(spv::OpIAdd, w.a(0), w.a(1)), cin);
            ctx.set_tuple(id, {sum, 0});
            return true;
        }
        const uint32_t a = w.a(0), b = w.a(1);
        const uint32_t s1 = w.op(spv::OpIAdd, a, b);
        const uint32_t sum = w.op(spv::OpIAdd, s1, cin);
        ctx.set_tuple(id, {sum, ctx.bin_op(spv::OpLogicalOr, b1, w.cmp(spv::OpULessThan, s1, a),
                                           w.cmp(spv::OpULessThan, sum, s1))});
        return true;
    }
    case Op::ISubCoCi: { // Tuple(U32 diff, B1 borrow): a - b - bin
        const uint32_t bin = w.sel(w.a(2), w.c(1), w.c(0));
        if (!ctx.is_carry_out_used(id)) {
            uint32_t c1 = 0;
            const bool b_zero = ctx.ir.is_const32(ins.args[1], c1) && c1 == 0;
            const uint32_t diff =
                b_zero ? w.op(spv::OpISub, w.a(0), bin) : w.op(spv::OpISub, w.op(spv::OpISub, w.a(0), w.a(1)), bin);
            ctx.set_tuple(id, {diff, 0});
            return true;
        }
        const uint32_t a = w.a(0), b = w.a(1);
        const uint32_t d1 = w.op(spv::OpISub, a, b);
        ctx.set_tuple(id, {w.op(spv::OpISub, d1, bin), ctx.bin_op(spv::OpLogicalOr, b1, w.cmp(spv::OpULessThan, a, b),
                                                                  w.cmp(spv::OpULessThan, d1, bin))});
        return true;
    }
    case Op::IMul:
        return set(w.op(spv::OpIMul, w.a(0), w.a(1)));
    case Op::UMulHi:
        return set(w.mulhi(OpUMulExtended, w.a(0), w.a(1)));
    case Op::SMulHi:
        return set(w.mulhi(OpSMulExtended, w.a(0), w.a(1)));
    case Op::IMul24U:
    case Op::IMad24U: {
        uint32_t r = w.op(spv::OpIMul, w.op(spv::OpBitwiseAnd, w.a(0), w.c(0xffffff)),
                          w.op(spv::OpBitwiseAnd, w.a(1), w.c(0xffffff)));
        if (ins.op == Op::IMad24U)
            r = w.op(spv::OpIAdd, r, w.a(2));
        return set(r);
    }
    case Op::IMul24S:
    case Op::IMad24S: {
        uint32_t r = w.op(spv::OpIMul, w.sext24(w.a(0)), w.sext24(w.a(1)));
        if (ins.op == Op::IMad24S)
            r = w.op(spv::OpIAdd, r, w.a(2));
        return set(r);
    }
    case Op::IMad64U32: { // Tuple(U32 lo, U32 hi, B1 carry): a * b + c over 64 bits
        const uint32_t p = w.op64(spv::OpIMul, w.to64(w.a(0)), w.to64(w.a(1)));
        const uint32_t cc = w.pair(w.a(2), w.a(3));
        const uint32_t r = w.op64(spv::OpIAdd, p, cc);
        ctx.set_tuple(id, {w.lo(r), w.hi(r), w.cmp(spv::OpULessThan, r, cc)});
        return true;
    }
    case Op::IAnd:
        return set(ctx.bin_op(spv::OpBitwiseAnd, ctx.spv_type(ins.ty), w.a(0), w.a(1)));
    case Op::IOr:
        return set(ctx.bin_op(spv::OpBitwiseOr, ctx.spv_type(ins.ty), w.a(0), w.a(1)));
    case Op::IXor:
        return set(ctx.bin_op(spv::OpBitwiseXor, ctx.spv_type(ins.ty), w.a(0), w.a(1)));
    case Op::INot:
        return set(ctx.un_op(spv::OpNot, ctx.spv_type(ins.ty), w.a(0)));
    case Op::IXnor:
        return set(w.inot(w.op(spv::OpBitwiseXor, w.a(0), w.a(1))));
    case Op::IAndN2:
        return set(w.op(spv::OpBitwiseAnd, w.a(0), w.inot(w.a(1))));
    case Op::IOrN2:
        return set(w.op(spv::OpBitwiseOr, w.a(0), w.inot(w.a(1))));
    case Op::IShl:
        return set(w.op(spv::OpShiftLeftLogical, w.a(0), w.mod(1, 31)));
    case Op::ILShr:
        return set(w.op(spv::OpShiftRightLogical, w.a(0), w.mod(1, 31)));
    case Op::IAShr:
        return set(w.op(spv::OpShiftRightArithmetic, w.a(0), w.mod(1, 31)));
    case Op::IShl64:
        return set(w.op64(spv::OpShiftLeftLogical, w.a(0), w.mod(1, 63)));
    case Op::ILShr64:
        return set(w.op64(spv::OpShiftRightLogical, w.a(0), w.mod(1, 63)));
    case Op::IBitset0:
        return set(w.op(spv::OpBitwiseAnd, w.a(0), w.inot(w.op(spv::OpShiftLeftLogical, w.c(1), w.mod(1, 31)))));
    case Op::IBitset1:
        return set(w.op(spv::OpBitwiseOr, w.a(0), w.op(spv::OpShiftLeftLogical, w.c(1), w.mod(1, 31))));
    case Op::IBfm: { // ((1 << width) - 1) << offset, both modulo 32
        const uint32_t ones = w.op(spv::OpISub, w.op(spv::OpShiftLeftLogical, w.c(1), w.mod(0, 31)), w.c(1));
        return set(w.op(spv::OpShiftLeftLogical, ones, w.mod(1, 31)));
    }
    case Op::IBfeU:
    case Op::IBfeS: {
        // The offset modulo 32; a width of 0 gives 0 and a width of 32 or more the whole shifted value (s_bfe's 7-bit
        // field). v_bfe takes its width modulo 32: the lifter must mask it (see the report: lifted unmasked today).
        const bool sx = ins.op == Op::IBfeS;
        const uint16_t shr = sx ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical;
        uint32_t w_c = 0;
        if (ctx.ir.is_const32(ins.args[2], w_c)) {
            if (w_c == 0)
                return set(w.c(0));
            uint32_t o_c = 0;
            const bool o_const = ctx.ir.is_const32(ins.args[1], o_c);
            o_c &= 31u;
            if (w_c >= 32)
                return set(o_const && o_c == 0 ? w.a(0) : w.op(shr, w.a(0), o_const ? w.c(o_c) : w.mod(1, 31)));
            if (!sx) {
                const uint32_t v = o_const && o_c == 0 ? w.a(0) : w.op(shr, w.a(0), o_const ? w.c(o_c) : w.mod(1, 31));
                return set(w.op(spv::OpBitwiseAnd, v, w.c((1u << w_c) - 1u)));
            }
            if (o_const && o_c + w_c <= 32) {
                const uint32_t lsh = 32u - o_c - w_c;
                const uint32_t shifted = lsh ? w.op(spv::OpShiftLeftLogical, w.a(0), w.c(lsh)) : w.a(0);
                return set(w.op(spv::OpShiftRightArithmetic, shifted, w.c(32u - w_c)));
            }
            const uint32_t v = o_const && o_c == 0 ? w.a(0) : w.op(shr, w.a(0), o_const ? w.c(o_c) : w.mod(1, 31));
            const uint32_t up = w.c(32u - w_c);
            return set(w.op(shr, w.op(spv::OpShiftLeftLogical, v, up), up));
        }
        const uint32_t wd = w.a(2);
        const uint32_t v = w.op(shr, w.a(0), w.mod(1, 31));
        const uint32_t up = w.op(spv::OpBitwiseAnd, w.op(spv::OpISub, w.c(32), wd), w.c(31));
        const uint32_t r = w.op(shr, w.op(spv::OpShiftLeftLogical, v, up), up);
        return set(w.sel(w.nz(wd), w.sel(w.cmp(spv::OpUGreaterThanEqual, wd, w.c(32)), v, r), w.c(0)));
    }
    case Op::IBfi: {
        const uint32_t m = w.a(0);
        return set(
            w.op(spv::OpBitwiseOr, w.op(spv::OpBitwiseAnd, m, w.a(1)), w.op(spv::OpBitwiseAnd, w.inot(m), w.a(2))));
    }
    case Op::IBfRev:
        return set(ctx.un_op(OpBitReverse, u32, w.a(0)));
    case Op::IBcnt: {
        const uint32_t n = ctx.un_op(spv::OpBitCount, u32, w.a(0));
        uint32_t acc = 0;
        return set(ctx.ir.is_const32(ins.args[1], acc) && acc == 0 ? n : w.op(spv::OpIAdd, n, w.a(1)));
    }
    case Op::IFF1:
        return set(ctx.glsl(G_FindILsb, u32, {w.a(0)})); // -1 for 0
    case Op::IFlbitU:
        return set(w.flbit(w.a(0)));
    case Op::IFlbitS: {
        const uint32_t x = w.a(0);
        return set(w.flbit(w.sel(w.cmp(OpSLessThan, x, w.c(0)), w.inot(x), x)));
    }
    case Op::IAlignBit:
    case Op::IAlignByte: { // {hi, lo} >> shift (alignbyte: whole bytes, shift & 3)
        const uint32_t s = ins.op == Op::IAlignBit
                               ? w.mod(2, 31)
                               : w.op(spv::OpShiftLeftLogical, w.op(spv::OpBitwiseAnd, w.a(2), w.c(3)), w.c(3));
        return set(w.lo(w.op64(spv::OpShiftRightLogical, w.pair(w.a(1), w.a(0)), s)));
    }
    case Op::IPerm: {
        // {hi, lo} as 8 bytes (lo bytes 0..3, hi bytes 4..7); a selector byte per output byte: 0..7 a data byte, 8..11
        // the sign bit of byte 1, 3, 5 or 7 replicated, 12 -> 0x00, 13 and above -> 0xff.
        const uint32_t data = w.pair(w.a(1), w.a(0));
        const uint32_t selw = w.a(2);
        uint32_t out = 0;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t sb =
                w.op(spv::OpBitwiseAnd, k ? w.op(spv::OpShiftRightLogical, selw, w.c(8 * k)) : selw, w.c(0xff));
            const uint32_t bsh = w.op(spv::OpShiftLeftLogical, w.op(spv::OpBitwiseAnd, sb, w.c(7)), w.c(3));
            const uint32_t byte = w.op(spv::OpBitwiseAnd, w.lo(w.op64(spv::OpShiftRightLogical, data, bsh)), w.c(0xff));
            const uint32_t ssh =
                w.op(spv::OpIAdd, w.op(spv::OpShiftLeftLogical, w.op(spv::OpBitwiseAnd, sb, w.c(3)), w.c(4)), w.c(15));
            const uint32_t sbit = w.op(spv::OpBitwiseAnd, w.lo(w.op64(spv::OpShiftRightLogical, data, ssh)), w.c(1));
            uint32_t r = w.sel(w.cmp(spv::OpIEqual, sb, w.c(12)), w.c(0), w.c(0xff));
            r = w.sel(w.cmp(spv::OpULessThan, sb, w.c(12)), w.sel(w.nz(sbit), w.c(0xff), w.c(0)), r);
            r = w.sel(w.cmp(spv::OpULessThan, sb, w.c(8)), byte, r);
            out = k ? w.op(spv::OpBitwiseOr, out, w.op(spv::OpShiftLeftLogical, r, w.c(8 * k))) : r;
        }
        return set(out);
    }
    case Op::IMinU:
        return set(w.g(G_UMin, w.a(0), w.a(1)));
    case Op::IMaxU:
        return set(w.g(G_UMax, w.a(0), w.a(1)));
    case Op::IMinS:
        return set(w.g(G_SMin, w.a(0), w.a(1)));
    case Op::IMaxS:
        return set(w.g(G_SMax, w.a(0), w.a(1)));
    case Op::IMin3U:
        return set(w.g(G_UMin, w.g(G_UMin, w.a(0), w.a(1)), w.a(2)));
    case Op::IMax3U:
        return set(w.g(G_UMax, w.g(G_UMax, w.a(0), w.a(1)), w.a(2)));
    case Op::IMed3U:
    case Op::IMed3S: { // max(min(a, b), min(max(a, b), c))
        const bool s = ins.op == Op::IMed3S;
        const uint32_t mn = s ? G_SMin : G_UMin, mx = s ? G_SMax : G_UMax;
        const uint32_t a = w.a(0), b = w.a(1);
        return set(w.g(mx, w.g(mn, a, b), w.g(mn, w.g(mx, a, b), w.a(2))));
    }
    case Op::IAbsS: {
        const uint32_t a = w.a(0);
        return set(w.sel(w.cmp(OpSLessThan, a, w.c(0)), w.op(spv::OpISub, w.c(0), a), a));
    }
    case Op::IAdd3:
        return set(w.op(spv::OpIAdd, w.op(spv::OpIAdd, w.a(0), w.a(1)), w.a(2)));
    case Op::ILshlAdd:
        return set(w.op(spv::OpIAdd, w.op(spv::OpShiftLeftLogical, w.a(0), w.mod(1, 31)), w.a(2)));
    case Op::IAddLshl:
        return set(w.op(spv::OpShiftLeftLogical, w.op(spv::OpIAdd, w.a(0), w.a(1)), w.mod(2, 31)));
    case Op::ILshlOr:
        return set(w.op(spv::OpBitwiseOr, w.op(spv::OpShiftLeftLogical, w.a(0), w.mod(1, 31)), w.a(2)));
    case Op::IAndOr:
        return set(w.op(spv::OpBitwiseOr, w.op(spv::OpBitwiseAnd, w.a(0), w.a(1)), w.a(2)));
    case Op::IOr3:
        return set(w.op(spv::OpBitwiseOr, w.op(spv::OpBitwiseOr, w.a(0), w.a(1)), w.a(2)));
    case Op::IXad:
        return set(w.op(spv::OpIAdd, w.op(spv::OpBitwiseXor, w.a(0), w.a(1)), w.a(2)));
    case Op::IAddU16:
    case Op::ILShr16: {
        const uint32_t os = u16_opsel(ins.imm);
        const uint32_t x = (os & 1) ? w.op(spv::OpShiftRightLogical, w.a(0), w.c(16)) : w.a(0);
        const uint32_t y = (os & 2) ? w.op(spv::OpShiftRightLogical, w.a(1), w.c(16)) : w.a(1);
        const uint32_t r16 = ins.op == Op::ILShr16 // ILShr16: x the count (modulo 16), y the value
                                 ? w.op(spv::OpShiftRightLogical, w.op(spv::OpBitwiseAnd, y, w.c(0xffff)),
                                        w.op(spv::OpBitwiseAnd, x, w.c(15)))
                                 : w.op(spv::OpBitwiseAnd, w.op(spv::OpIAdd, x, y), w.c(0xffff));
        return w.put16(id, r16);
    }
    case Op::PkLShl16:
    case Op::PkLShr16: { // each half: count from src0's half (modulo 16), value from src1's half, opsel / opsel_hi
        const uint32_t s0 = w.a(0), s1 = w.a(1);
        const uint16_t sh = ins.op == Op::PkLShl16 ? spv::OpShiftLeftLogical : spv::OpShiftRightLogical;
        auto lane = [&](uint32_t om) {
            const uint32_t cnt = w.op(spv::OpBitwiseAnd, w.half(s0, om & 1), w.c(15));
            return w.op(spv::OpBitwiseAnd, w.op(sh, w.half(s1, (om >> 1) & 1), cnt), w.c(0xffff));
        };
        const uint32_t lo = lane(pkf16_opsel(ins.imm)), hi = lane(pkf16_opsel_hi(ins.imm));
        return set(w.op(spv::OpBitwiseOr, lo, w.op(spv::OpShiftLeftLogical, hi, w.c(16))));
    }
    case Op::ICmp:
    case Op::ICmp64:
    case Op::ICmp16: {
        const CmpPred p = CmpPred(ins.sub & 0xfu);
        const bool sig = (ins.sub >> 4 & 1u) != 0;
        if (p == CmpPred::F || p == CmpPred::T)
            return set(ctx.cbool(p == CmpPred::T));
        const uint16_t o = cmp_opcode(p, sig);
        if (!o)
            return ctx.fail(Reason::unsupported_form, ins, "integer compare with an invalid predicate");
        uint32_t a = w.a(0), b = w.a(1);
        if (ins.op == Op::ICmp16) { // the half opsel names, zero- or sign-extended
            const uint32_t os = u16_opsel(ins.imm);
            a = w.half(a, os & 1);
            b = w.half(b, os & 2);
            if (sig) {
                a = w.op(spv::OpShiftRightArithmetic, w.op(spv::OpShiftLeftLogical, a, w.c(16)), w.c(16));
                b = w.op(spv::OpShiftRightArithmetic, w.op(spv::OpShiftLeftLogical, b, w.c(16)), w.c(16));
            }
        }
        return set(w.cmp(o, a, b));
    }
    case Op::MovRelRead:
        return movrel_read(ctx, id, ins);
    case Op::MovRelWrite:
        return movrel_write(ctx, id, ins);
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
