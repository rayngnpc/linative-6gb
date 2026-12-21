// Unit E4: the ray-intersection unit, `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` -> SPIR-V. Today's
// lowering (src/lower/bvh.cpp), proven by tests/forms/bvh.py against the reference interpreter and the Radeon.
#include "spv_image.h"

namespace xlat::ir::image {

namespace {

// --- The ray-intersection unit (serial piece S7) ---------------------------------------------------------------------
// The unit's model, and the Radeon measurements behind it, are native/shader/sim/bvh.py; this is that model in SPIR-V,
// rule for rule. Its arithmetic is binary32 rounded toward zero, denormals flushed, overflow to the largest value, no
// fused operations: in integers when EmitOptions::exact_intersection asks (every device the same bits), otherwise in
// the device's own floats with each box interval widened two ulps outward (decided: seven times faster on the RTX
// 5080, no box child dropped, no edge cracked). The helpers are SPIR-V functions made once per module, placed ahead
// of the program's body.

constexpr uint32_t kSign = 0x80000000u, kInf = 0x7f800000u, kMax = 0x7f7fffffu, kNan = 0xffc00000u, kOne = 0x3f800000u,
                   kNone = 0xffffffffu;
constexpr uint32_t G_NMin = 79, G_NMax = 80;

struct Bvh {
    W& w;
    spv::Module& m;
    uint32_t t_u, t_b, t_v4, t64;
    uint32_t rtz_add = 0, rtz_mul = 0, box = 0, tri = 0, node = 0;
    bool native = false;

    explicit Bvh(W& w_) : w(w_), m(w_.m), t_u(w_.u32), t_b(w_.b1), t_v4(w_.vec(w_.u32, 4)), t64(w_.u64) {}

    uint32_t c(uint32_t v) { return w.c(v); }
    uint32_t c64(uint64_t v) { return m.c_u64(v); }
    uint32_t op(uint16_t o, uint32_t a, uint32_t b, uint32_t ty = 0) { return m.op(o, ty ? ty : t_u, {a, b}); }
    uint32_t sel(uint32_t cond, uint32_t a, uint32_t b, uint32_t ty = 0) { return w.sel(cond, a, b, ty); }
    uint32_t eq(uint32_t a, uint32_t b) { return w.eq(a, b); }
    uint32_t ne(uint32_t a, uint32_t b) { return w.ne(a, b); }
    uint32_t ugt(uint32_t a, uint32_t b) { return w.cmp(spv::OpUGreaterThan, a, b); }
    uint32_t uge(uint32_t a, uint32_t b) { return w.cmp(spv::OpUGreaterThanEqual, a, b); }
    uint32_t ult_(uint32_t a, uint32_t b) { return w.ult(a, b); }
    uint32_t sgt(uint32_t a, uint32_t b) { return w.cmp(OpSGreaterThan, a, b); }
    uint32_t bne(uint32_t a, uint32_t b) { return w.cmp(spv::OpLogicalNotEqual, a, b); }
    uint32_t beq(uint32_t a, uint32_t b) { return w.cmp(spv::OpLogicalEqual, a, b); }
    uint32_t land(uint32_t a, uint32_t b) { return w.land(a, b); }
    uint32_t lor(uint32_t a, uint32_t b) { return w.lor(a, b); }
    uint32_t lnot(uint32_t a) { return w.lnot(a); }
    uint32_t band(uint32_t a, uint32_t b) { return w.band(a, b); }
    uint32_t bor(uint32_t a, uint32_t b) { return w.bor(a, b); }
    uint32_t mag(uint32_t v) { return band(v, c(0x7fffffff)); }

    // the unit's view of a word: denormals are zero
    uint32_t flush(uint32_t v) { return sel(eq(band(v, c(kInf)), c(0)), band(v, c(kSign)), v); }
    uint32_t is_zero(uint32_t v) { return eq(band(v, c(kInf)), c(0)); } // zero or denormal
    uint32_t is_nan(uint32_t v) { return ugt(mag(v), c(kInf)); }
    uint32_t is_inf(uint32_t v) { return eq(mag(v), c(kInf)); }
    uint32_t neg(uint32_t v) { return ne(band(v, c(kSign)), c(0)); }
    // a < b and a <= b as numbers after flushing, false with a NaN (-0 equals +0)
    uint32_t flt_f(uint32_t a, uint32_t b) { return w.cmp(OpFOrdLessThan, w.to_f(a), w.to_f(b)); }
    uint32_t fle_f(uint32_t a, uint32_t b) { return w.cmp(OpFOrdLessThanEqual, w.to_f(a), w.to_f(b)); }
    uint32_t flt(uint32_t a, uint32_t b) { return flt_f(flush(a), flush(b)); }
    uint32_t flt0(uint32_t a) { return flt_f(flush(a), c(0)); }
    uint32_t fle(uint32_t a, uint32_t b) { return fle_f(flush(a), flush(b)); }

    uint32_t call(uint32_t fn, uint32_t ty, std::initializer_list<uint32_t> args) {
        std::vector<uint32_t> v{ty, m.id(), fn};
        v.insert(v.end(), args.begin(), args.end());
        spv::Module::put(m.code, spv::OpFunctionCall, v.data(), v.size());
        return v[1];
    }
    uint32_t fop(uint16_t o, uint32_t a, uint32_t b) { return w.to_u(w.fop(o, w.to_f(a), w.to_f(b))); }
    uint32_t add(uint32_t a, uint32_t b) { return native ? fop(spv::OpFAdd, a, b) : call(rtz_add, t_u, {a, b}); }
    uint32_t sub(uint32_t a, uint32_t b) {
        return native ? fop(spv::OpFSub, a, b) : add(a, op(spv::OpBitwiseXor, b, c(kSign)));
    }
    uint32_t mul(uint32_t a, uint32_t b) { return native ? fop(spv::OpFMul, a, b) : call(rtz_mul, t_u, {a, b}); }
    // n ulps toward -inf (down) or +inf (up) of a finite value; zero, infinities and NaN as they are
    uint32_t nudge(uint32_t v, bool up, uint32_t n) {
        const uint32_t finite_nonzero = land(lnot(is_zero(v)), ult_(mag(v), c(kInf)));
        const uint32_t away = beq(lnot(neg(v)), m.c_bool(up)); // grows in magnitude
        return sel(finite_nonzero, sel(away, op(spv::OpIAdd, v, c(n)), op(spv::OpISub, v, c(n))), v);
    }

    std::vector<uint32_t> begin(uint32_t fn, uint32_t ret, const std::vector<uint32_t>& params) {
        std::vector<uint32_t> ft{ret};
        ft.insert(ft.end(), params.begin(), params.end());
        m.op0(spv::OpFunction, {ret, fn, 0, m.intern(spv::OpTypeFunction, ft.data(), ft.size())});
        std::vector<uint32_t> p;
        for (uint32_t t : params)
            p.push_back(m.op(OpFunctionParameter, t, {}));
        m.label(m.id());
        return p;
    }
    void end(uint32_t v) {
        m.op0(OpReturnValue, {v});
        m.op0(spv::OpFunctionEnd, {});
    }

    // (then value, else value) through a structured selection, each side its own block
    template <class F, class G> uint32_t branch(uint32_t cond, uint32_t ty, F&& then_fn, G&& else_fn) {
        const uint32_t t = m.id(), e = m.id(), mg = m.id();
        m.op0(spv::OpSelectionMerge, {mg, 0});
        m.op0(spv::OpBranchConditional, {cond, t, e});
        m.label(t);
        const uint32_t vt = then_fn();
        const uint32_t t_end = w.close_side(mg);
        m.label(e);
        const uint32_t ve = else_fn();
        const uint32_t e_end = w.close_side(mg);
        m.label(mg);
        return m.op(spv::OpPhi, ty, {vt, t_end, ve, e_end});
    }
    uint32_t v4(uint32_t a, uint32_t b, uint32_t cc, uint32_t d) { return w.make(t_v4, {a, b, cc, d}); }

    void make_add() {
        const auto p = begin(rtz_add, t_u, {t_u, t_u});
        const uint32_t a = flush(p[0]), b = flush(p[1]);
        // specials: a NaN, or infinities of both signs, make the unit's NaN; an infinity otherwise wins
        const uint32_t ia = is_inf(a), ib = is_inf(b);
        const uint32_t nan =
            lor(lor(is_nan(a), is_nan(b)), land(land(ia, ib), ne(band(a, c(kSign)), band(b, c(kSign)))));
        const uint32_t special = sel(nan, c(kNan), sel(ia, a, b));
        // finite: x the larger magnitude, y the other, aligned in 64 bits with 32 guard bits
        const uint32_t swap = ugt(mag(b), mag(a));
        const uint32_t x = sel(swap, b, a), y = sel(swap, a, b);
        const uint32_t ex = w.shr(mag(x), 23), ey = w.shr(mag(y), 23);
        auto frac = [&](uint32_t v, uint32_t e) {
            return sel(eq(e, c(0)), c(0), bor(band(v, c(0x7fffff)), c(0x800000)));
        };
        auto u64 = [&](uint32_t v) { return m.op(spv::OpUConvert, t64, {v}); };
        const uint32_t X = op(spv::OpShiftLeftLogical, u64(frac(x, ex)), c(32), t64);
        const uint32_t Y0 = op(spv::OpShiftLeftLogical, u64(frac(y, ey)), c(32), t64);
        const uint32_t d = w.g(G_UMin, t_u, {op(spv::OpISub, ex, ey), c(63)});
        const uint32_t Y = op(spv::OpShiftRightLogical, Y0, d, t64);
        const uint32_t lost = ne64(
            op(spv::OpBitwiseAnd, Y0, op(spv::OpISub, op(spv::OpShiftLeftLogical, c64(1), d, t64), c64(1), t64), t64));
        const uint32_t same = eq(band(x, c(kSign)), band(y, c(kSign)));
        const uint32_t S = sel(same, op(spv::OpIAdd, X, Y, t64),
                               op(spv::OpISub, op(spv::OpISub, X, Y, t64), sel(lost, c64(1), c64(0), t64), t64), t64);
        const uint32_t hi = m.op(spv::OpUConvert, t_u, {op(spv::OpShiftRightLogical, S, c(32), t64)});
        const uint32_t lo = m.op(spv::OpUConvert, t_u, {S});
        const uint32_t msb =
            sel(ne(hi, c(0)), op(spv::OpIAdd, c(32), w.g(G_FindUMsb, t_u, {hi})), w.g(G_FindUMsb, t_u, {lo}));
        // exponent ex + msb - 55 (a sum's leading bit is 55 or 56), the significand's top 24 bits truncated
        const uint32_t e = op(spv::OpISub, op(spv::OpIAdd, ex, msb), c(55));
        const uint32_t big = uge(msb, c(23));
        const uint32_t mant = m.op(spv::OpUConvert, t_u,
                                   {sel(big, op(spv::OpShiftRightLogical, S, op(spv::OpISub, msb, c(23)), t64),
                                        op(spv::OpShiftLeftLogical, S, op(spv::OpISub, c(23), msb), t64), t64)});
        const uint32_t sx = band(x, c(kSign));
        const uint32_t normal = bor(sx, bor(op(spv::OpShiftLeftLogical, e, c(23)), band(mant, c(0x7fffff))));
        const uint32_t finite =
            sel(eq(mag(x), c(0)), band(band(a, b), c(kSign)),             // two zeros: -0 only from two -0
                sel(w.cmp(spv::OpIEqual, S, c64(0)), c(0),                // exact cancellation: +0
                    sel(w.cmp(OpSLessThanEqual, e, c(0)), sx,             // below the normals: flushed
                        sel(sgt(e, c(254)), bor(sx, c(kMax)), normal)))); // above: the largest value
        end(sel(lor(lor(ia, ib), nan), special, finite));
    }
    uint32_t ne64(uint32_t v) { return w.cmp(spv::OpINotEqual, v, c64(0)); }

    void make_mul() {
        const auto p = begin(rtz_mul, t_u, {t_u, t_u});
        const uint32_t a = flush(p[0]), b = flush(p[1]);
        const uint32_t sign = band(op(spv::OpBitwiseXor, a, b), c(kSign));
        const uint32_t za = eq(mag(a), c(0)), zb = eq(mag(b), c(0)), ia = is_inf(a), ib = is_inf(b);
        const uint32_t nan = lor(lor(is_nan(a), is_nan(b)), lor(land(ia, zb), land(ib, za)));
        const uint32_t special = sel(nan, c(kNan), sel(lor(ia, ib), bor(sign, c(kInf)), sign));
        const uint32_t ea = w.shr(mag(a), 23), eb = w.shr(mag(b), 23);
        const uint32_t fa = bor(band(a, c(0x7fffff)), c(0x800000)), fb = bor(band(b, c(0x7fffff)), c(0x800000));
        const uint32_t pr = m.op(OpUMulExtended, m.intern(spv::OpTypeStruct, {t_u, t_u}), {fa, fb});
        const uint32_t plo = w.ext(t_u, pr, 0), phi = w.ext(t_u, pr, 1);
        const uint32_t top = w.shr(phi, 15); // the 48-bit product's bit 47
        const uint32_t mant =
            sel(ne(top, c(0)), bor(w.shl(phi, 8), w.shr(plo, 24)), bor(w.shl(phi, 9), w.shr(plo, 23)));
        const uint32_t e = op(spv::OpIAdd, op(spv::OpISub, op(spv::OpIAdd, ea, eb), c(127)), top);
        const uint32_t finite =
            sel(w.cmp(OpSLessThanEqual, e, c(0)), sign,
                sel(sgt(e, c(254)), bor(sign, c(kMax)),
                    bor(sign, bor(op(spv::OpShiftLeftLogical, e, c(23)), band(mant, c(0x7fffff))))));
        end(sel(lor(lor(ia, ib), lor(lor(za, zb), nan)), special, finite));
    }

    // f16 bits (low half of h) to the f32 they are, exactly (subnormal halves are normal floats)
    uint32_t f16_to_f32(uint32_t h) {
        const uint32_t sign = w.shl(band(h, c(0x8000)), 16);
        const uint32_t e5 = band(w.shr(h, 10), c(31)), m10 = band(h, c(0x3ff));
        const uint32_t msb = w.g(G_FindUMsb, t_u, {m10});
        const uint32_t sub_ = bor(op(spv::OpShiftLeftLogical, op(spv::OpIAdd, msb, c(103)), c(23)),
                                  band(op(spv::OpShiftLeftLogical, m10, op(spv::OpISub, c(23), msb)), c(0x7fffff)));
        const uint32_t normal = bor(op(spv::OpShiftLeftLogical, op(spv::OpIAdd, e5, c(112)), c(23)), w.shl(m10, 13));
        const uint32_t special = bor(c(kInf), w.shl(m10, 13));
        return bor(sign, sel(eq(e5, c(31)), special, sel(eq(e5, c(0)), sel(eq(m10, c(0)), c(0), sub_), normal)));
    }

    uint32_t ray_invalid(const uint32_t* ray) {
        uint32_t bad = is_nan(ray[0]);
        for (int k = 1; k < 10; k++)
            bad = lor(bad, is_nan(ray[k]));
        for (int k = 1; k < 4; k++)
            bad = lor(bad, is_inf(ray[k]));
        return bad;
    }

    std::vector<uint32_t> load_words(uint32_t addr, int n) { // n words from a 64-byte-aligned address
        const uint32_t pv = m.t_ptr(spv::PhysicalStorageBuffer, t_v4);
        uint32_t pst = 0;
        if (!w.ctx.ir.builder && !w.ctx.ir.compute_shell) {
            const std::string key = "mem.psb_ro_pt." + std::to_string(t_v4);
            if (const auto it = w.ctx.writer_cache.find(key); it != w.ctx.writer_cache.end()) {
                pst = it->second;
            } else {
                const uint32_t st = m.id();
                spv::Module::put(m.globals, spv::OpTypeStruct, {st, t_v4});
                m.decorate(st, spv::DecBlock);
                m.member_decorate(st, 0, spv::DecOffset, {0});
                m.member_decorate(st, 0, spv::DecNonWritable);
                pst = m.t_ptr(spv::PhysicalStorageBuffer, st);
                w.ctx.writer_cache[key] = pst;
            }
        }
        std::vector<uint32_t> r;
        for (int q = 0; q < n / 4; q++) {
            const uint32_t a = q ? op(spv::OpIAdd, addr, c64(16u * uint32_t(q)), t64) : addr;
            const uint32_t mask = spv::MemAligned | (w.ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            const uint32_t p = pst ? m.op(spv::OpAccessChain, pv, {m.op(spv::OpConvertUToPtr, pst, {a}), c(0)})
                                   : m.op(spv::OpConvertUToPtr, pv, {a});
            const uint32_t v = m.op(spv::OpLoad, t_v4, {p, mask, 16});
            for (uint32_t k = 0; k < 4; k++)
                r.push_back(w.ext(t_u, v, k));
        }
        return r;
    }

    // box(address, f16, sort, ray[10]) -> the four children
    void make_box() {
        std::vector<uint32_t> pt{t64, t_b, t_b};
        pt.insert(pt.end(), 10, t_u);
        const auto p = begin(box, t_v4, pt);
        const uint32_t* ray = &p[3];
        end(branch(
            ray_invalid(ray), t_v4, [&] { return v4(c(kNone), c(kNone), c(kNone), c(kNone)); },
            [&] { return box_body(p, ray); }));
    }

    uint32_t box_body(const std::vector<uint32_t>& p, const uint32_t* ray) {
        // words 0..15 (children, then f16 bounds or the first f32 ones); words 16..27 only for an f32 box, whose node
        // is 128 bytes (an f16 box is 64, and nothing past it is read). Evaluate each child's slab test on the fly
        // inside the f16/f32 arms so only 6 bound scalars are live at a time (instead of a 24-word struct Phi).
        const std::vector<uint32_t> wd = load_words(p[0], 16);
        const uint32_t extent_f = flush(ray[0]);
        const uint32_t* orig = ray + 1;
        const uint32_t* inv = ray + 7;
        // Hoist axis swap flags once across all 4 children (-0 and denormals do not swap).
        const uint32_t swap[3] = {flt0(inv[0]), flt0(inv[1]), flt0(inv[2])};

        auto test_child = [&](int i, const uint32_t lo[3], const uint32_t hi[3], uint32_t& out_child,
                              uint32_t& out_key) {
            uint32_t t0[3], t1[3];
            for (int a = 0; a < 3; a++) {
                const uint32_t near = sel(swap[a], hi[a], lo[a]), far = sel(swap[a], lo[a], hi[a]);
                t0[a] = mul(sub(near, orig[a]), inv[a]);
                t1[a] = mul(sub(far, orig[a]), inv[a]);
            }
            // the largest near and smallest far, NaN ignored (NaN only when all three are)
            uint32_t tn = t0[0], tf = t1[0];
            if (native) {
                uint32_t tnf = w.to_f(tn), tff = w.to_f(tf);
                for (int a = 1; a < 3; a++) {
                    tnf = w.g(G_NMax, w.f32, {tnf, w.to_f(t0[a])});
                    tff = w.g(G_NMin, w.f32, {tff, w.to_f(t1[a])});
                }
                // the exact interval lies inside [tn, tf] once each is moved two ulps outward
                tn = nudge(w.to_u(tnf), false, 2);
                tf = nudge(w.to_u(tff), true, 2);
            } else {
                for (int a = 1; a < 3; a++) {
                    tn = sel(is_nan(tn), t0[a], sel(lor(is_nan(t0[a]), lnot(flt(tn, t0[a]))), tn, t0[a]));
                    tf = sel(is_nan(tf), t1[a], sel(lor(is_nan(t1[a]), lnot(flt(t1[a], tf))), tf, t1[a]));
                }
            }
            const uint32_t tn_f = flush(tn), tf_f = flush(tf);
            const uint32_t entry = sel(flt_f(tn_f, c(0)), c(0), tn_f);
            const uint32_t hit =
                land(land(lnot(is_nan(tn_f)), lnot(is_nan(tf_f))), land(fle_f(entry, tf_f), fle_f(entry, extent_f)));
            out_child = sel(hit, wd[size_t(i)], c(kNone));
            const uint32_t missed = eq(out_child, c(kNone));
            out_key = sel(missed, c(kInf), entry);
        };

        const uint32_t t_res = m.intern(spv::OpTypeStruct, {t_v4, t_v4});
        const uint32_t t_v2f = w.vec(w.f32, 2);
        const uint32_t res_st = branch(
            p[1], t_res,
            [&] {
                uint32_t ch[4], ky[4];
                for (int i = 0; i < 4; i++) {
                    uint32_t b[6];
                    if (native) {
                        for (int j = 0; j < 3; j++) {
                            const uint32_t f2 = w.g(G_UnpackHalf2x16, t_v2f, {wd[size_t(4 + 3 * i + j)]});
                            b[2 * j] = w.to_u(w.ext(w.f32, f2, 0));
                            b[2 * j + 1] = w.to_u(w.ext(w.f32, f2, 1));
                        }
                    } else {
                        for (int h = 0; h < 6; h++) {
                            const uint32_t word = wd[size_t(4 + 3 * i + h / 2)];
                            const uint32_t half = band(w.shr(word, 16u * uint32_t(h & 1)), c(0xffff));
                            b[h] = f16_to_f32(half);
                        }
                    }
                    const uint32_t lo[3] = {b[0], b[1], b[2]}, hi[3] = {b[3], b[4], b[5]};
                    test_child(i, lo, hi, ch[i], ky[i]);
                }
                return w.make(t_res, {v4(ch[0], ch[1], ch[2], ch[3]), v4(ky[0], ky[1], ky[2], ky[3])});
            },
            [&] {
                uint32_t ch[4], ky[4];
                // Children 0..1 live in wd[4..15]; load words 16..27 lazily for children 2..3 to cap live bounds.
                {
                    const uint32_t lo0[3] = {wd[4], wd[5], wd[6]}, hi0[3] = {wd[7], wd[8], wd[9]};
                    test_child(0, lo0, hi0, ch[0], ky[0]);
                    const uint32_t lo1[3] = {wd[10], wd[11], wd[12]}, hi1[3] = {wd[13], wd[14], wd[15]};
                    test_child(1, lo1, hi1, ch[1], ky[1]);
                }
                const auto hi01 = load_words(op(spv::OpIAdd, p[0], c64(64), t64), 8);
                {
                    const uint32_t lo2[3] = {hi01[0], hi01[1], hi01[2]}, hi2[3] = {hi01[3], hi01[4], hi01[5]};
                    test_child(2, lo2, hi2, ch[2], ky[2]);
                }
                const auto hi2 = load_words(op(spv::OpIAdd, p[0], c64(96), t64), 4);
                {
                    const uint32_t lo3[3] = {hi01[6], hi01[7], hi2[0]}, hi3[3] = {hi2[1], hi2[2], hi2[3]};
                    test_child(3, lo3, hi3, ch[3], ky[3]);
                }
                return w.make(t_res, {v4(ch[0], ch[1], ch[2], ch[3]), v4(ky[0], ky[1], ky[2], ky[3])});
            });

        const uint32_t ch_v4 = w.ext(t_v4, res_st, 0);
        const uint32_t ky_v4 = w.ext(t_v4, res_st, 1);
        uint32_t sc[4], sk[4], sm[4];
        for (uint32_t i = 0; i < 4; i++) {
            sc[i] = w.ext(t_u, ch_v4, i);
            sk[i] = w.ext(t_u, ky_v4, i);
            sm[i] = eq(sc[i], c(kNone));
        }
        // sorted by entry, a missed child after every hit, ties in slot order (when the descriptor asks)
        const int net[5][2] = {{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}};
        for (const auto& pr : net) {
            const int a = pr[0], b = pr[1];
            const uint32_t sw = land(p[2], lor(land(sm[a], lnot(sm[b])), land(beq(sm[a], sm[b]), flt_f(sk[b], sk[a]))));
            const uint32_t ca = sel(sw, sc[b], sc[a]), cb = sel(sw, sc[a], sc[b]);
            const uint32_t ka = sel(sw, sk[b], sk[a]), kb = sel(sw, sk[a], sk[b]);
            const uint32_t ma = sel(sw, sm[b], sm[a], t_b), mb = sel(sw, sm[a], sm[b], t_b);
            sc[a] = ca, sc[b] = cb, sk[a] = ka, sk[b] = kb, sm[a] = ma, sm[b] = mb;
        }
        return v4(sc[0], sc[1], sc[2], sc[3]);
    }

    // tri(address, kind, ray[10]) -> (t, det, b_i, b_j)
    void make_tri() {
        std::vector<uint32_t> pt{t64, t_u};
        pt.insert(pt.end(), 10, t_u);
        const auto p = begin(tri, t_v4, pt);
        const uint32_t* ray = &p[2];
        end(branch(
            ray_invalid(ray), t_v4, [&] { return v4(c(kInf), c(kOne), c(0), c(0)); },
            [&] { return tri_body(p[0], p[1], ray); }));
    }

    uint32_t tri_body(uint32_t addr, uint32_t kind, const uint32_t* ray) {
        const auto wd = load_words(addr, 16);
        // the vertex slots of each kind: (0,1,2) (1,3,2) (2,3,4) (2,4,0)
        const uint32_t k0 = eq(kind, c(0)), k1 = eq(kind, c(1)), k2 = eq(kind, c(2));
        const uint32_t k01 = lor(k0, k1), k12 = lor(k1, k2);
        uint32_t vert[3][3];
        for (int a = 0; a < 3; a++) {
            const size_t o = size_t(a);
            vert[0][a] = sel(k0, wd[o], sel(k1, wd[3 + o], wd[6 + o]));
            vert[1][a] = sel(k0, wd[3 + o], sel(k12, wd[9 + o], wd[12 + o]));
            vert[2][a] = sel(k01, wd[6 + o], sel(k2, wd[12 + o], wd[o]));
        }
        const uint32_t* orig = ray + 1;
        const uint32_t* d = ray + 4;
        // the dominant axis kz, then kx, ky; swapped when d[kz] < 0
        const uint32_t ad0 = mag(flush(d[0])), ad1 = mag(flush(d[1])), ad2 = mag(flush(d[2]));
        const uint32_t xdom = land(lnot(flt_f(ad0, ad1)), lnot(flt_f(ad0, ad2)));
        const uint32_t ydom = lnot(flt_f(ad1, ad2));
        const uint32_t kz = sel(xdom, c(0), sel(ydom, c(1), c(2)));
        const uint32_t kx0 = sel(xdom, c(1), sel(ydom, c(2), c(0)));
        const uint32_t ky0 = sel(xdom, c(2), sel(ydom, c(0), c(1)));
        auto pick = [&](const uint32_t* v, uint32_t k) { return sel(eq(k, c(0)), v[0], sel(eq(k, c(1)), v[1], v[2])); };
        const uint32_t dkz = pick(d, kz);
        const uint32_t swapped = flt0(dkz);
        const uint32_t kx = sel(swapped, ky0, kx0), ky = sel(swapped, kx0, ky0);
        const uint32_t dkx = pick(d, kx), dky = pick(d, ky);
        uint32_t px[3], py[3], rz[3];
        for (int v = 0; v < 3; v++) {
            uint32_t rel[3];
            for (int a = 0; a < 3; a++)
                rel[a] = sub(vert[v][a], orig[a]);
            const uint32_t rkx = pick(rel, kx), rky = pick(rel, ky);
            rz[v] = pick(rel, kz);
            px[v] = sub(mul(dkz, rkx), mul(dkx, rz[v]));
            py[v] = sub(mul(dkz, rky), mul(dky, rz[v]));
        }
        const uint32_t ax = px[0], ay = py[0], bx = px[1], by = py[1], cx = px[2], cy = py[2];
        const uint32_t u = sub(mul(cx, by), mul(cy, bx));
        const uint32_t v = sub(mul(ax, cy), mul(ay, cx));
        const uint32_t wv = sub(mul(bx, ay), mul(by, ax));
        const uint32_t adkz = sel(xdom, ad0, sel(ydom, ad1, ad2));
        const uint32_t us = mul(u, adkz), vs = mul(v, adkz), ws = mul(wv, adkz);
        const uint32_t det = add(add(us, vs), ws);
        const uint32_t sgn = sel(swapped, c(kSign | kOne), c(kOne));
        const uint32_t t = mul(add(add(mul(u, rz[0]), mul(v, rz[1])), mul(wv, rz[2])), sgn);
        const uint32_t selw = band(op(spv::OpShiftRightLogical, wd[15], op(spv::OpIMul, kind, c(8))), c(0xff));
        auto bary = [&](uint32_t s2) { return sel(eq(s2, c(1)), vs, sel(eq(s2, c(2)), ws, us)); };
        const uint32_t bi = bary(band(selw, c(3))), bj = bary(band(w.shr(selw, 2), c(3)));
        // the hit: a nonzero determinant, every edge function of its sign or zero
        const uint32_t pos = lnot(neg(det));
        uint32_t hit = land(lnot(is_zero(det)), lnot(is_nan(det)));
        for (uint32_t e : {u, v, wv})
            hit = land(hit, lnot(lor(is_nan(e), land(lnot(is_zero(e)), bne(lnot(neg(e)), pos)))));
        // an edge through the ray: owned by its direction in the unswapped projection
        auto ux = [&](int k) { return sel(swapped, py[k], px[k]); };
        auto uy = [&](int k) { return sel(swapped, px[k], py[k]); };
        const int edges[3][2] = {{1, 2}, {2, 0}, {0, 1}};
        const uint32_t ef[3] = {u, v, wv};
        for (int k = 0; k < 3; k++) {
            const int P = edges[k][0], Q = edges[k][1];
            const uint32_t tx = mul(sub(ux(Q), ux(P)), sgn), ty = mul(sub(uy(Q), uy(P)), sgn);
            const uint32_t ok = sel(is_zero(ty), land(lnot(is_zero(tx)), beq(lnot(neg(tx)), pos)),
                                    beq(lnot(neg(ty)), bne(pos, swapped)), t_b);
            hit = land(hit, lor(lnot(is_zero(ef[k])), ok));
        }
        // t >= 0 (a zero t of either sign), not NaN
        hit = land(hit, lnot(lor(is_nan(t), land(lnot(is_zero(t)), bne(lnot(neg(t)), pos)))));
        auto z = [&](uint32_t xv) { return sel(is_zero(xv), c(0), xv); }; // zeros leave the unit as +0
        const uint32_t dz = z(det);
        return v4(sel(hit, z(t), bor(band(dz, c(kSign)), c(kInf))), dz, z(bi), z(bj));
    }

    // node(desc0, desc1, node_lo, node_hi, ray[10]) -> the four result words.
    void make_node() {
        std::vector<uint32_t> pt(14, t_u);
        const auto p = begin(node, t_v4, pt);
        const uint32_t kind = band(p[2], c(7));
        const uint32_t base = op(spv::OpShiftLeftLogical, w.u64_of(p[0], band(p[1], c(0xff))), c(8), t64);
        const uint32_t idx = op(spv::OpShiftLeftLogical, w.u64_of(band(p[2], c(~7u)), p[3]), c(3), t64);
        const uint32_t sum = op(spv::OpIAdd, base, idx, t64);
        const uint32_t addr = op(spv::OpShiftRightArithmetic, op(spv::OpShiftLeftLogical, sum, c(16), t64), c(16), t64);
        const uint32_t sort = ne(w.shr(p[1], 31), c(0));
        const uint32_t* ray = &p[4];
        end(branch(
            uge(kind, c(6)), t_v4, [&] { return v4(c(kNone), c(kNone), c(kNone), c(kNone)); },
            [&] {
                const uint32_t is_box = uge(kind, c(4));
                const uint32_t f16 = eq(kind, c(4));
                return branch(
                    is_box, t_v4,
                    [&] {
                        return call(box, t_v4,
                                    {addr, f16, sort, ray[0], ray[1], ray[2], ray[3], ray[4], ray[5], ray[6], ray[7],
                                     ray[8], ray[9]});
                    },
                    [&] {
                        return call(tri, t_v4,
                                    {addr, kind, ray[0], ray[1], ray[2], ray[3], ray[4], ray[5], ray[6], ray[7], ray[8],
                                     ray[9]});
                    });
            }));
    }
};

} // namespace

bool W::lower_bvh(ValueId id) {
    ctx.desc.has_sw_bvh_intersect = true;
    const bool wide = ins.sub == 1;
    const uint32_t na = img_meta_naddr(ins.imm);
    if (ins.flags & (IF_A16 | IF_D16))
        return ctx.fail(Reason::unsupported_form, ins, "image_bvh*_intersect_ray with a16 or d16");
    if (na != (wide ? 12u : 11u) || x.size() != na + 4)
        return ctx.fail(Reason::unsupported_form, ins, "image_bvh operands not as ir.h lays them out");
    (void)ctx.t_pu32_psb(); // PhysicalStorageBuffer64 addressing
    uint32_t& fn = cached("bvh.node");
    if (!fn) {
        // the arithmetic and the two node kinds once a module, each node variant on them
        uint32_t &add = cached("bvh.add"), &mul = cached("bvh.mul"), &box = cached("bvh.box"), &tri = cached("bvh.tri");
        const bool fresh = !box;
        if (fresh)
            add = m.id(), mul = m.id(), box = m.id(), tri = m.id();
        Bvh f(*this);
        f.native = !ctx.opts.exact_intersection;
        f.rtz_add = add, f.rtz_mul = mul, f.box = box, f.tri = tri;
        f.node = fn = m.id();
        std::vector<uint32_t> body;
        body.swap(m.code);
        if (fresh) {
            if (!f.native) {
                f.make_add();
                f.make_mul();
            }
            f.make_box();
            f.make_tri();
        }
        f.make_node();
        ctx.helpers.insert(ctx.helpers.end(), m.code.begin(), m.code.end());
        m.code.swap(body);
    }
    const uint32_t* a = x.data();
    const uint32_t* ray = wide ? a + 2 : a + 1;
    const uint32_t d0 = x[na], d1 = x[na + 1];
    const std::vector<uint32_t> out = under_exec([&] {
        std::vector<uint32_t> v{vec(u32, 4), m.id(), fn, d0, d1, a[0], wide ? a[1] : c(0)};
        v.insert(v.end(), ray, ray + 10);
        spv::Module::put(m.code, spv::OpFunctionCall, v.data(), v.size());
        std::vector<uint32_t> r;
        for (uint32_t k = 0; k < 4; k++)
            r.push_back(ext(u32, v[1], k));
        return r;
    });
    ctx.set_tuple(id, outputs(out));
    return true;
}

} // namespace xlat::ir::image
