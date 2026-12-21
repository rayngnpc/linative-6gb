// Unit E3: scalar memory, buffer, global loads/stores/atomics, and Addr48SignExt -> SPIR-V.
// Proven against tests/forms/{smem,u6_buffer,u7_atomic}.py.
//
// The formulas are today's (src/lower/smem.cpp, u6_buffer.cpp, u7_atomic.cpp, src/emit/memory.cpp), measured against
// the Radeon; they are carried over here rather than shared, since the old path is retired when a pipeline type
// switches over. What changed is the shape of a bounded load (spv_emit.h invariant 6): it is straight-line. Every word
// is read at `select(ok, address, safe)` and its value kept by `select(ok, value, 0)`, with no branch on `ok` around
// it, so a compiler that learns `ok` from a branch cannot fold the select away and hoist the load. Stores and atomics
// stay under branches (their exec guard and their bounds check): a compiler never speculates a store or an atomic, so
// a branch is what keeps one from happening, and no address of a store is selected (a select would write the safe
// word).
//
// Address provenance (design 5.2 table and heap pointers, 5.12 uniform blocks, 5.13 range lookups) is the origin
// pass's (IrModule::mem_origins, IF_RangeDirect): in a native shell an address it did not prove host-written is looked
// up in the range table, and without the pass every access is refused by name. In the compute test shell a raw pair
// of registers is a final address.
#include "pass_origins.h"
#include "spv_mem_impl.h"

#include <algorithm>
#include <bit>
#include <unordered_map>

namespace xlat::ir::mem {

BufOperands buf_operands(Mem& s, const IrInst& ins) {
    BufOperands o{};
    o.cur_block = ins.block;
    for (int k = 0; k < 4; k++) {
        o.w[k] = s.x.val(ins.args[k]);
        o.w_ir[k] = ins.args[k];
    }
    // Everything known of the access before it is written (desc_plan.h): the lowering asks the same of the same
    // function. Below are the operands' values only.
    std::vector<RootBufferMetaFact> scratch;
    const BufStatics st = buf_statics(s.ir, active_root_buffer_meta(s.x, scratch), ins);
    const BufBound& bd = st.bound;
    o.bidx = s.x.val(ins.extra[0]);
    o.bidx_const = st.bidx_const, o.bidx_val = st.bidx_val, o.bidx_zero = st.bidx_zero, o.bidx_umax = st.bidx_umax;
    const uint32_t imm_off = buf_offset(ins.imm);
    if (bd.boff_const)
        o.boff = s.c(bd.boff_val);
    else
        o.boff = imm_off ? s.bin_op(spv::OpIAdd, s.x.val(ins.extra[1]), s.c(imm_off)) : s.x.val(ins.extra[1]);
    o.boff_const = bd.boff_const, o.boff_val = bd.boff_val, o.boff_zero = st.boff_zero, o.boff_umax = bd.boff_umax;
    o.so = s.x.val(ins.extra[2]);
    o.so_const = bd.so_const, o.so_val = bd.so_val, o.so_zero = st.so_zero, o.so_umax = bd.so_umax;
    o.w1_const = st.w1_const, o.w1_val = st.w1_val, o.w3_const = st.w3_const, o.w3_val = st.w3_val;
    o.dst_sel_const = st.dst_sel_const;
    o.stride_const = bd.stride_const, o.stride_val = bd.stride_val, o.mode_const = bd.mode_const;
    o.fmt_const = st.fmt_const, o.fmt_from_fact = st.fmt_from_fact, o.from_meta_fact = st.from_meta_fact;
    o.exec = ins.extra[3];
    // A switched-off lane's descriptor may derive from a register never written (ir.h section 1): it reads with
    // NUM_RECORDS 0, which puts every access out of range in every OOB_SELECT mode, so at the safe address.
    o.exec_always_on = st.exec_always_on;
    if (is_low(ins.op) && (ins.imm & kLowBufAddrCounted))
        o.w[2] = s.x.val(ins.extra.back()); // made ahead of the access
    else if (!o.exec_always_on)
        o.w[2] = s.sel(s.x.val(o.exec), o.w[2], s.c(0));
    o.w2_const = bd.w2_const, o.w2_val = bd.w2_val;
    o.off_align4 = st.off_align4;
    o.boff_so_align4 = st.boff_so_align4;
    o.w0_align = st.w0_align;
    o.addr_align = st.addr_align;
    return o;
}

// The lane's exec as a bool (true when the form knows it is set).
uint32_t exec_on(Mem& s, ValueId exec) {
    bool on = false;
    return s.ir.is_const_bool(exec, on) && on ? s.x.cbool(true) : s.x.val(exec);
}

// Passthrough helper for formatted call arguments.
std::vector<uint32_t> fmt_args(Mem&, std::vector<uint32_t> args, ValueId) {
    return args;
}

// Offset & exact RDNA2 remaining-bytes calculation for direct-root StorageBuffer (SSBO) lowering (no 64-bit base48).
struct BufSsboAddr {
    uint32_t idx32 = 0;
    uint32_t idx_in_range = 0;
    uint32_t lo2 = 0;
    uint32_t rem = 0;
    uint32_t align = 4;
    bool align4 = false;
    int8_t ok_all_const = -1;
    bool base_align16 = false;
};

static BufSsboAddr compute_buf_ssbo_addr(Mem& s, const BufOperands& o, bool assume_stride_align4, int n = 1) {
    BufSsboAddr a{};
    const uint32_t z = s.c(0);
    // Reuse BufAddr's stride/offset unpack and exact RDNA2 OOB rem_bytes() without materializing a 64-bit BDA base.
    const BufAddr ba(s, o, /*compute_addr=*/false);
    a.rem = ba.rem_bytes(s);
    a.ok_all_const = ba.ok_const(4u * uint64_t(n));
    a.align = o.addr_align >= 16u ? 16u : (o.addr_align >= 8u ? 8u : 4u);

    const bool stride_is_zero = o.stride_const && o.stride_val == 0u;
    // Never shift stride >> 2 unless stride itself is statically proven a multiple of 4 (known_bits / PGO
    // RootBufferMetaFact) or explicitly contracted via BufSsboFact::stride_align4 (and not contradicted statically).
    const bool stride_al4 = (o.stride_const && (o.stride_val & 3u) == 0u) || (!o.stride_const && assume_stride_align4);
    a.align4 = o.off_align4 || (stride_al4 && o.boff_so_align4);
    const bool has_elem = !o.bidx_zero && !stride_is_zero;

    if (!has_elem && o.so_zero) {
        a.idx32 = o.boff_const ? s.c(o.boff_val >> 2) : s.bin_op(spv::OpShiftRightLogical, o.boff, s.c(2));
        a.idx_in_range = s.x.cbool(true);
        if (!a.align4)
            a.lo2 = o.boff_const ? s.c(o.boff_val & 3u) : s.bin_op(spv::OpBitwiseAnd, o.boff, s.c(3));
    } else if (!has_elem && o.boff_zero) {
        a.idx32 = o.so_const ? s.c(o.so_val >> 2) : s.bin_op(spv::OpShiftRightLogical, o.so, s.c(2));
        a.idx_in_range = s.x.cbool(true);
        if (!a.align4)
            a.lo2 = o.so_const ? s.c(o.so_val & 3u) : s.bin_op(spv::OpBitwiseAnd, o.so, s.c(3));
    } else if (o.boff_so_align4) {
        // Because (boff + so) is statically a multiple of 4, adding it cannot carry from bits [1:0] into bit 2:
        //   (elem_off + boff + so) >> 2 == (elem_off >> 2) + ((boff + so) >> 2),
        //   (elem_off + boff + so) & 3  == elem_off & 3.
        // Narrowing elem_off64 immediately to 32-bit (elem_dw32, elem_ok, lo2) lets sibling field loads off the same
        // structured element CSE into a single 32-bit base VGPR even when stride is dynamic or non-4-aligned (e.g. 6).
        uint32_t elem_dw32 = z;
        uint32_t elem_ok = s.x.cbool(true);
        if (has_elem) {
            if (o.bidx_const && o.stride_const) {
                const uint64_t ebytes = uint64_t(o.bidx_val) * uint64_t(o.stride_val);
                const uint64_t edw = ebytes >> 2;
                elem_ok = s.x.cbool(edw < 0x40000000ull);
                elem_dw32 = s.c(uint32_t(edw));
                if (!a.align4)
                    a.lo2 = s.c(uint32_t(ebytes & 3ull));
            } else if (stride_al4) {
                const uint32_t stride_dw =
                    o.stride_const ? s.c(o.stride_val >> 2) : s.bin_op(spv::OpShiftRightLogical, ba.stride, s.c(2));
                const uint32_t elem_dw64 = s.bin_op(spv::OpIMul, s.u64(o.bidx), s.u64(stride_dw), s.t_u64);
                elem_ok = s.cmp(spv::OpULessThan, elem_dw64, s.c64(0x40000000ull));
                elem_dw32 = s.m.op(spv::OpUConvert, s.t_u32, {elem_dw64});
            } else {
                const uint32_t elem_off64 = s.bin_op(spv::OpIMul, s.u64(o.bidx),
                                                     o.stride_const ? s.c64(o.stride_val) : s.u64(ba.stride), s.t_u64);
                const uint32_t elem_dw64 = s.bin_op(spv::OpShiftRightLogical, elem_off64, s.c(2), s.t_u64);
                elem_ok = s.cmp(spv::OpULessThan, elem_dw64, s.c64(0x40000000ull));
                elem_dw32 = s.m.op(spv::OpUConvert, s.t_u32, {elem_dw64});
                if (!a.align4)
                    a.lo2 = s.bin_op(spv::OpBitwiseAnd, s.m.op(spv::OpUConvert, s.t_u32, {elem_off64}), s.c(3));
            }
        } else if (!a.align4) {
            a.lo2 = z;
        }
        if (o.boff_zero && o.so_zero) {
            a.idx32 = elem_dw32;
            a.idx_in_range = elem_ok;
        } else if (o.boff_const && o.so_const) {
            const uint64_t add_dw = (uint64_t(o.boff_val) + uint64_t(o.so_val)) >> 2;
            if (add_dw >= 0x40000000ull) {
                a.idx32 = s.c(kSsboOobDwordIdx);
                a.idx_in_range = s.x.cbool(false);
            } else if (!has_elem) {
                a.idx32 = s.c(uint32_t(add_dw));
                a.idx_in_range = s.x.cbool(true);
            } else {
                a.idx32 = add_dw ? s.bin_op(spv::OpIAdd, elem_dw32, s.c(uint32_t(add_dw))) : elem_dw32;
                a.idx_in_range = add_dw ? s.land(elem_ok, s.cmp(spv::OpULessThan, a.idx32, s.c(0x40000000u))) : elem_ok;
            }
        } else {
            const uint32_t boff_so_dw64 = s.bin_op(spv::OpShiftRightLogical, ba.boff_so64, s.c(2), s.t_u64);
            const uint32_t add_ok = s.cmp(spv::OpULessThan, boff_so_dw64, s.c64(0x40000000ull));
            const uint32_t add_dw32 = s.m.op(spv::OpUConvert, s.t_u32, {boff_so_dw64});
            if (!has_elem) {
                a.idx32 = add_dw32;
                a.idx_in_range = add_ok;
            } else {
                a.idx32 = s.bin_op(spv::OpIAdd, elem_dw32, add_dw32);
                a.idx_in_range = s.land(s.land(elem_ok, add_ok), s.cmp(spv::OpULessThan, a.idx32, s.c(0x40000000u)));
            }
        }
    } else {
        uint32_t elem_off64 = s.c64(0);
        if (has_elem) {
            if (o.bidx_const && o.stride_const)
                elem_off64 = s.c64(uint64_t(o.bidx_val) * uint64_t(o.stride_val));
            else
                elem_off64 = s.bin_op(spv::OpIMul, s.u64(o.bidx),
                                      o.stride_const ? s.c64(o.stride_val) : s.u64(ba.stride), s.t_u64);
        }
        uint32_t byte_off64 = elem_off64;
        if (!(o.boff_zero && o.so_zero)) {
            if (!has_elem)
                byte_off64 = ba.boff_so64;
            else if (o.boff_const && o.so_const)
                byte_off64 = s.add64(elem_off64, uint64_t(o.boff_val) + uint64_t(o.so_val));
            else
                byte_off64 = s.bin_op(spv::OpIAdd, elem_off64, ba.boff_so64, s.t_u64);
        }
        const uint32_t idx64 = s.bin_op(spv::OpShiftRightLogical, byte_off64, s.c(2), s.t_u64);
        a.idx_in_range = s.cmp(spv::OpULessThan, idx64, s.c64(0x40000000ull));
        a.idx32 = s.m.op(spv::OpUConvert, s.t_u32, {idx64});
        a.lo2 = s.bin_op(spv::OpBitwiseAnd, s.m.op(spv::OpUConvert, s.t_u32, {byte_off64}), s.c(3));
    }

    // Host binds the SSBO at `dev_va & ~15` (satisfying RTX 5080 minStorageBufferOffsetAlignment = 16); add the
    // uniform dword delta `(w0 >> 2) & 3` when w0 is not statically known 16-byte aligned (zero VGPR cost).
    if (const uint32_t base_dw_delta =
            ssbo_base_dw_delta(s, o.w_ir[0], o.w_ir[1], o.w_ir[2], o.w_ir[3], o.w[0], o.w0_align)) {
        a.idx32 = (a.idx32 == z) ? base_dw_delta : s.bin_op(spv::OpIAdd, a.idx32, base_dw_delta);
    } else {
        a.base_align16 = true;
    }
    return a;
}

static void ssbo_load_unaligned(Mem& s, uint32_t binding_slot, uint32_t var, int n, uint32_t idx32, uint32_t lo2,
                                uint32_t rem, uint32_t idx_ok, uint32_t* out) {
    const std::string name = "xlat.mem.ssbo_load_un_s" + std::to_string(binding_slot) + "_n" + std::to_string(n);
    const uint32_t ret_ty = n == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t fn = s.helper(
        name.c_str(), ret_ty, {s.t_u32, s.t_u32, s.t_u32, s.t_bool},
        [&](const uint32_t* p) {
            const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, p[1], s.c(3));
            const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh);
            uint32_t raw[5];
            for (int k = 0; k <= n; k++) {
                // raw[k] contributes low bytes to output word k (needs rem >= 4*(k+1)) and high bytes to output word
                // k-1 (needs rem >= 4*k); loading whenever rem >= max(4, 4*k) keeps word k-1's trailing bytes intact
                // on partial-OOB accesses such as n=2, lo2=1, rem=5.
                const uint32_t need = std::max(4u, 4u * uint32_t(k));
                const uint32_t ok_k = s.land(s.cmp(spv::OpULessThanEqual, s.c(need), p[2]), p[3]);
                const uint32_t ik =
                    s.sel(ok_k, k ? s.bin_op(spv::OpIAdd, p[0], s.c(uint32_t(k))) : p[0], s.c(kSsboOobDwordIdx));
                raw[k] = buf_ssbo_load_u32(s, var, ik);
            }
            uint32_t v[4];
            for (int k = 0; k < n; k++) {
                const uint32_t ok_k = s.land(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k + 1)), p[2]), p[3]);
                const uint32_t stitched = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, raw[k], sh),
                                                   s.bin_op(spv::OpShiftLeftLogical, raw[k + 1], rsh));
                v[k] = s.sel(ok_k, stitched, s.c(0));
            }
            return n == 1 ? v[0] : s.m.op(spv::OpCompositeConstruct, ret_ty, v, size_t(n));
        },
        spv::FnCtrlNone);
    const uint32_t r = s.call(ret_ty, fn, {idx32, lo2, rem, idx_ok});
    if (n == 1)
        out[0] = r;
    else
        for (int k = 0; k < n; k++)
            out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {r, uint32_t(k)});
}

// A buffer load of dwords (or one halfword) past its address and its bounds: `F` says what was decided of it
// before it is written, `first_inside` gives whether its first dword (or its halfword) is inside the buffer and
// `bytes_inside` the bytes inside from its start on (each is asked only where the form needs it). A dword past the
// bounds reads 0. The address is resolved through the range, or the split-span test, where it is the load's own to
// resolve.
void buf_load_words(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside,
                    const std::function<uint32_t()>& bytes_inside, uint32_t* vals) {
    const int n = F.n;
    const bool u16 = F.u16;
    const int8_t ok_first = F.ok_first, ok_all_c = F.ok_all;
    const uint32_t addr_align = effective_addr_align(s, F.addr_align);
    const bool need_rem = !u16 && n >= 2 && (ok_all_c < 0 || (ok_all_c == 0 && ok_first != 0));
    const uint32_t rem = need_rem ? bytes_inside() : (!u16 && n >= 2 && ok_all_c == 1 ? s.c(4u * uint32_t(n)) : s.c(0));
    const uint32_t addr0 = F.addr;
    auto aligned4_id = [&]() -> uint32_t {
        if (F.off_align4)
            return s.eq(s.bin_op(spv::OpBitwiseAnd, F.w0, s.c(3)), s.c(0));
        return s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(3), s.t_u64), s.c64(0));
    };
    if (ok_first == 0) {
        for (int k = 0; k < n; k++)
            vals[k] = s.c(0);
    } else if (u16) {
        vals[0] = checked_bytes(s, first_inside(), addr0, s.c(2));
    } else if (n == 1) {
        const uint32_t ok = first_inside();
        if (addr_align >= 4u) {
            // Statically 4-byte aligned: completely branchless single load (zero slow path / Phi).
            vals[0] = s.load_guarded_u32(ok, addr0);
        } else {
            // Both paths need the word containing the first byte. Read it once, then fetch the next word
            // only for in-bounds unaligned accesses. The guarded addresses are safe even if the driver
            // speculates either load.
            // A failed range lookup can replace the address with an aligned sink. Test the
            // resolved address so the stitch never sees a shift of 32.
            const uint32_t off = s.bin_op(spv::OpBitwiseAnd, s.m.op(spv::OpUConvert, s.t_u32, {addr0}), s.c(3));
            const uint32_t aligned = s.eq(off, s.c(0));
            const uint32_t need_un = ok_first == 1 ? s.lnot(aligned) : s.land(ok, s.lnot(aligned));
            const uint32_t word = s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(~3ull), s.t_u64);
            const uint32_t zero_span = s.zero_span_addr();
            const uint32_t lo =
                s.load_psb(zero_span ? s.m.op(spv::OpSelect, s.t_u64, {ok, word, zero_span}) : s.guard(ok, word));
            // Keep the address select outside the branch so its guard survives local folding.
            const uint32_t hi_addr = s.guard(need_un, s.add64(word, 4u));
            const uint32_t pre = s.new_block(), slow_l = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {need_un, slow_l, mg});
            s.m.label(slow_l);
            s.x.cur_gen++;
            const uint32_t hi = s.load_psb(hi_addr);
            const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
            const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh); // sh is 8, 16 or 24 in this branch
            const uint32_t vs = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, lo, sh),
                                         s.bin_op(spv::OpShiftLeftLogical, hi, rsh));
            const uint32_t slow_end = s.new_block();
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            s.x.cur_gen++;
            const uint32_t result = s.m.op(spv::OpPhi, s.t_u32, {lo, pre, vs, slow_end});
            vals[0] = zero_span ? result : s.sel(ok, result, s.c(0));
        }
    } else if (ok_all_c == 1 && addr_align >= 4u) {
        // Statically proven in-bounds and 4-byte aligned: direct vector load, zero branches/fallback.
        if (s.x.opts.caps.expect_assume)
            s.x.emit_assume(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(n)), rem));
        load_words(s, addr0, n, vals, 0, words_align(s, n, addr_align));
    } else {
        const uint32_t al = words_align(s, n, addr_align);
        const uint32_t ok_all =
            ok_all_c == 1 ? s.x.cbool(true) : s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(n)), rem);
        if (addr_align >= 4u) {
            if (!s.coherent && al == 4u && s.zero_span_addr() != 0u && !geom_cold_slow_opt(s, true)) {
                for (int k = 0; k < n; k++) {
                    const uint32_t okk = s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4u), rem);
                    vals[k] = s.load_guarded_u32(okk, s.add64(addr0, 4u * uint32_t(k)));
                }
            } else if (!s.coherent) {
                const bool cold = geom_cold_slow_opt(s, true);
                fast_words_all(
                    s, ok_all, addr0, n, [&](uint32_t* vs) { buf_load_partial_n(s, n, addr0, rem, vs, cold); }, vals,
                    al, cold);
            } else {
                auto slow = [&](int k) {
                    const uint32_t okk = s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4u), rem);
                    return s.load_guarded_u32(okk, s.add64(addr0, 4u * uint32_t(k)));
                };
                fast_words(s, ok_all, addr0, n, slow, vals, al);
            }
        } else {
            const uint32_t aligned = aligned4_id();
            const uint32_t fast = ok_all_c == 1 ? aligned : s.land(ok_all, aligned);
            if (!s.coherent) {
                const bool cold = geom_cold_slow_opt(s, true);
                fast_words_all(
                    s, fast, addr0, n, [&](uint32_t* vs) { buf_load_slow_n(s, n, addr0, rem, vs, cold); }, vals, al,
                    cold);
            } else {
                auto slow = [&](int k) {
                    return checked_u32_unaligned(s, s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4), rem),
                                                 s.add64(addr0, 4u * uint32_t(k)));
                };
                fast_words(s, fast, addr0, n, slow, vals, al);
            }
        }
    }
}

// --- Witnessed native bindings (lookup_native_buffer_witness): the pieces of an access through one, for its Low
// forms too (LowWitUse, LowSlotLoad, LowSlotStore) -----------------------------------------------------------------

// Whether an access of `n` dwords reads the binding the host named: one was named, and the descriptor is raw bytes
// and the offset a multiple of 4, or (with no second offset) whole records with the dwords inside one.
WitUse witness_use(Mem& s, const WitOffsets& o, const NativeBufferWitness& nw, int n) {
    WitUse u;
    u.raw_off64 = (o.boff_const && o.so_const)
                      ? s.c64(uint64_t(o.boff_val) + uint64_t(o.so_val))
                      : (o.so_zero     ? s.u64(o.boff)
                         : o.boff_zero ? s.u64(o.so)
                                       : s.bin_op(spv::OpIAdd, s.u64(o.boff), s.u64(o.so), s.t_u64));
    const uint32_t raw_al4 =
        o.off_align4 ? s.x.cbool(true) : s.eq(s.bin_op(spv::OpBitwiseAnd, u.raw_off64, s.c64(3), s.t_u64), s.c64(0));
    u.raw_ok = o.off_align4 ? nw.is_raw_m3 : s.land(nw.is_raw_m3, raw_al4);
    uint32_t struct_ok = s.x.cbool(false);
    if (o.so_zero) {
        const uint32_t boff_al4 = (o.boff_const && (o.boff_val & 3u) == 0u)
                                      ? s.x.cbool(true)
                                      : s.eq(s.bin_op(spv::OpBitwiseAnd, o.boff, s.c(3)), s.c(0));
        const uint32_t in_rec =
            s.cmp(spv::OpULessThanEqual, s.add64(s.u64(o.boff), 4u * uint64_t(n)), s.u64(nw.stride));
        struct_ok = s.land(nw.is_struct_m0, s.land(boff_al4, in_rec));
    }
    u.use_nat = s.land(nw.ok, o.so_zero ? s.lor(u.raw_ok, struct_ok) : u.raw_ok);
    return u;
}

// The access's first dword in the binding: the byte offset (raw, or record index * stride + offset) over 4, or an
// index past any binding where that does not fit, or (`exec`, a load's) where the lane is off.
uint32_t witness_index(Mem& s, const WitOffsets& o, uint32_t stride, const WitUse& u, ValueId exec) {
    uint32_t byte_off64 = u.raw_off64;
    if (o.so_zero) {
        const uint32_t struct_off64 =
            o.bidx_zero ? s.u64(o.boff)
                        : s.bin_op(spv::OpIAdd, s.bin_op(spv::OpIMul, s.u64(o.bidx), s.u64(stride), s.t_u64),
                                   s.u64(o.boff), s.t_u64);
        byte_off64 = s.m.op(spv::OpSelect, s.t_u64, {u.raw_ok, u.raw_off64, struct_off64});
    }
    const uint32_t idx64 = s.bin_op(spv::OpShiftRightLogical, byte_off64, s.c(2), s.t_u64);
    uint32_t idx_ok = s.cmp(spv::OpULessThan, idx64, s.c64(0x40000000ull));
    if (exec)
        idx_ok = s.land(idx_ok, s.x.val(exec));
    return s.sel(idx_ok, s.m.op(spv::OpUConvert, s.t_u32, {idx64}), s.c(0x7fffffffu));
}

// `n` dwords of the binding from `base_idx` on; of a read-write one each 0 past its element count (a read-only one
// reads 0 there by the device's rule).
void slot_load_words(Mem& s, const NativeBufferWitness& nw, uint32_t base_idx, int n, uint32_t* vals) {
    const bool rw = nw.want_kind == native_buf::ViewKind::StorageBufferReadWrite;
    const uint32_t var = native_ssbo_var(s, rw);
    for (int k = 0; k < n; k++) {
        const uint32_t idx_k = k ? s.bin_op(spv::OpIAdd, base_idx, s.c(uint32_t(k))) : base_idx;
        const uint32_t v = native_ssbo_load(s, var, nw.slot, idx_k);
        vals[k] = rw ? s.sel(s.cmp(spv::OpULessThan, idx_k, nw.elem_count), v, s.c(0)) : v;
    }
}

void slot_store_words(Mem& s, uint32_t slot, uint32_t base_idx, int n, const uint32_t* v) {
    const uint32_t var = native_ssbo_var(s, true);
    for (int k = 0; k < n; k++) {
        const uint32_t idx_k = k ? s.bin_op(spv::OpIAdd, base_idx, s.c(uint32_t(k))) : base_idx;
        native_ssbo_store(s, var, slot, idx_k, v[k]);
    }
}

static bool buf_ssbo_rem_all_or_nothing(const BufOperands& o, int n) {
    if (o.mode_const == 1 || o.mode_const == 2)
        return true;
    if (o.mode_const == 0 && o.stride_const) {
        if (o.boff_const && uint64_t(o.boff_val) + 4u * uint64_t(n) <= uint64_t(o.stride_val))
            return true;
        if (o.boff_umax != ~0u && uint64_t(o.boff_umax) + 4u * uint64_t(n) <= uint64_t(o.stride_val))
            return true;
    }
    return false;
}

static uint32_t buf_ssbo_vec_align(const BufOperands& o, bool base_align16, uint32_t known_align, int n) {
    uint32_t al = known_align;
    if (base_align16 && n >= 2 && n <= 4) {
        const bool has_elem = !o.bidx_zero && !(o.stride_const && o.stride_val == 0u);
        const uint32_t stride_al = !has_elem ? 16u : (o.stride_const ? pow2_align(o.stride_val) : 1u);
        const uint32_t off_al =
            (o.boff_zero && o.so_zero)
                ? 16u
                : ((o.boff_const && o.so_const) ? pow2_align(uint32_t(uint64_t(o.boff_val) + uint64_t(o.so_val))) : 1u);
        al = std::max(al, std::min(stride_al, off_al));
    }
    if (n == 4 && al >= 16u)
        return 16u;
    if (n >= 2 && al >= 8u)
        return 8u;
    return 4u;
}

static bool buf_ssbo_can_struct_rac(const Mem& s, const BufOperands& o, bool base_align16, int n) {
    return s.x.opts.caps.raw_access_chains && base_align16 && n >= 1 && n <= 4 &&
           (o.mode_const == 0 || o.mode_const == 1) && o.stride_const && o.stride_val >= 4u &&
           (o.stride_val & 3u) == 0u && o.so_zero && o.boff_const && (o.boff_val & 3u) == 0u &&
           uint64_t(o.boff_val) + 4u * uint64_t(n) <= uint64_t(o.stride_val);
}

// A buffer load of dwords through a storage block bound for its descriptor (the slot planners', desc_plan.h), for
// its Low form too (LowSsboLoad with kLowSsboRecords): the dwords at index * stride + offsets, each 0 past the
// descriptor's extent; an offset that is not a multiple of 4 reads the two dwords it lies across.
void buf_ssbo_load_words(Mem& s, const BufOperands& o, const BufSsboBinding& ssbo, int n, uint32_t* vals) {
    const uint32_t var = buf_ssbo_var(s, ssbo.binding_slot, !ssbo.non_writable);
    const bool base_align16 = ssbo_resolved_base_align(s, o.w_ir[0], o.w_ir[1], o.w_ir[2], o.w_ir[3], o.w0_align) >=
                              native_buf::kBufSsboBaseAlign;
    const uint32_t known_al = o.addr_align >= 16u ? 16u : (o.addr_align >= 8u ? 8u : 4u);
    if (buf_ssbo_can_struct_rac(s, o, base_align16, n)) {
        // Structured record access with constant Stride and in-record Offset: OpRawAccessChainNV handles hardware
        // per-element bounds checking against range (= NUM_RECORDS * Stride) and shares one (Index * Stride) base
        // address + immediate offsets across all fields of the record, without emitting dead dword-offset math.
        const uint32_t stride = o.stride_val;
        const uint32_t max_safe = uint32_t((0xffffffffull - uint64_t(stride)) / uint64_t(stride));
        uint32_t safe_idx = o.bidx_zero ? s.c(0) : o.bidx;
        const bool no_ovf =
            o.bidx_zero ||
            (o.bidx_umax != ~0u && uint64_t(o.bidx_umax) * uint64_t(stride) + uint64_t(stride) <= 0xffffffffull);
        if (o.exec_always_on && no_ovf) {
            // Hardware PerElementNV checks `safe_idx * stride < range (= w2 * stride)` directly without 32-bit wrap.
        } else {
            const uint32_t ok_elem = no_ovf ? s.cmp(spv::OpULessThan, safe_idx, o.w[2])
                                            : s.land(s.cmp(spv::OpULessThan, safe_idx, o.w[2]),
                                                     s.cmp(spv::OpULessThanEqual, safe_idx, s.c(max_safe)));
            safe_idx = s.sel(ok_elem, safe_idx, s.c(max_safe));
        }
        const uint32_t vec_al = buf_ssbo_vec_align(o, true, known_al, n);
        buf_ssbo_load_struct(s, var, stride, safe_idx, o.boff_val, n, vals, vec_al);
        return;
    }
    const BufSsboAddr sa = compute_buf_ssbo_addr(s, o, ssbo.stride_align4, n);
    const bool rem_all_or_nothing = buf_ssbo_rem_all_or_nothing(o, n);
    const uint32_t vec_al = buf_ssbo_vec_align(o, sa.base_align16, sa.align, n);
    auto emit_aligned = [&](uint32_t* out_v) {
        const uint32_t ok0 = s.land(s.cmp(spv::OpULessThanEqual, s.c(4), sa.rem), sa.idx_in_range);
        const uint32_t base_idx = s.sel(ok0, sa.idx32, s.c(kSsboOobDwordIdx));
        if (s.x.opts.caps.raw_access_chains && n >= 2 && n <= 4) {
            uint32_t raw_v[4];
            const uint32_t vec_idx =
                vec_al >= 8u ? s.bin_op(spv::OpBitwiseAnd, base_idx, s.c(vec_al >= 16u ? ~3u : ~1u)) : base_idx;
            const bool per_elem = (sa.ok_all_const == 1) || rem_all_or_nothing;
            buf_ssbo_load_vec(s, var, vec_idx, n, raw_v, vec_al, per_elem);
            for (int k = 0; k < n; k++)
                out_v[k] =
                    (k == 0 || rem_all_or_nothing)
                        ? raw_v[k]
                        : s.sel(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k + 1)), sa.rem), raw_v[k], s.c(0));
        } else {
            for (int k = 0; k < n; k++) {
                const uint32_t ik = k ? s.bin_op(spv::OpIAdd, base_idx, s.c(uint32_t(k))) : base_idx;
                const uint32_t lv = buf_ssbo_load_u32(s, var, ik);
                out_v[k] = (k == 0 || rem_all_or_nothing)
                               ? lv
                               : s.sel(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k + 1)), sa.rem), lv, s.c(0));
            }
        }
    };
    if (sa.align4) {
        emit_aligned(vals);
    } else {
        const uint32_t al = s.eq(sa.lo2, s.c(0));
        const uint32_t l_al = s.m.id(), l_un = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {al, l_al, l_un});
        s.m.label(l_al);
        s.x.cur_gen++;
        uint32_t vf[4], vs[4];
        emit_aligned(vf);
        const uint32_t al_end = s.new_block();
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(l_un);
        s.x.cur_gen++;
        ssbo_load_unaligned(s, ssbo.binding_slot, var, n, sa.idx32, sa.lo2, sa.rem, sa.idx_in_range, vs);
        const uint32_t un_end = s.new_block();
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        s.x.cur_gen++;
        for (int k = 0; k < n; k++)
            vals[k] = s.m.op(spv::OpPhi, s.t_u32, {vf[k], al_end, vs[k], un_end});
    }
}

// A buffer store of dwords (or one halfword) past its address and its bounds, as buf_load_words is a load: the
// dwords inside the buffer are written, in one aligned run where all of them are and the address allows it.
void buf_store_words(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside,
                     const std::function<uint32_t()>& bytes_inside, const uint32_t* v) {
    const int n = F.n;
    const bool u16 = F.u16;
    const int8_t ok_first = F.ok_first, ok_all_c = F.ok_all;
    const uint32_t addr_align = effective_addr_align(s, F.addr_align);
    const bool need_rem = !u16 && n >= 2 && ok_all_c != 1;
    const uint32_t rem = need_rem ? bytes_inside() : 0;
    const uint32_t addr0 = F.addr;
    if (u16) {
        if (ok_first == 1) {
            store_short_any(s, addr0, v[0]);
        } else {
            const uint32_t then = s.m.id(), mg = s.m.id();
            const uint32_t ok = first_inside();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {ok, then, mg});
            s.m.label(then);
            store_short_any(s, addr0, v[0]);
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
        }
    } else {
        const bool vec_store_ok = !s.coherent || s.x.vulkan_memory_model;
        const uint32_t al = vec_store_ok ? fast_words_store_align(n) : 4u;
        const bool aligned_const = addr_align >= al;
        auto emit_fast_store = [&]() {
            if (vec_store_ok && (n == 2 || n == 4)) {
                const uint32_t tv = s.m.t_vec(s.t_u32, uint32_t(n));
                const uint32_t pv = (s.x.t_pu32_psb(), s.m.t_ptr(spv::PhysicalStorageBuffer, tv));
                const uint32_t a_al =
                    aligned_const ? addr0 : s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(~uint64_t(al - 1)), s.t_u64);
                const uint32_t vec = s.m.op(spv::OpCompositeConstruct, tv, v, size_t(n));
                if (s.x.vulkan_memory_model) {
                    if (s.coherent)
                        s.m.op0(spv::OpStore,
                                {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec,
                                 spv::MemAligned | spv::MemMakePointerAvailable | spv::MemNonPrivatePointer, al,
                                 s.c(spv::ScopeDevice)});
                    else
                        s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec,
                                               spv::MemAligned | spv::MemNonPrivatePointer, al});
                } else {
                    s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec, spv::MemAligned, al});
                }
            } else if (s.coherent && !s.x.vulkan_memory_model && n >= 2) {
                s.coherent_barrier(spv::MemSemRelease);
                for (int k = 0; k < n; k++)
                    s.store_psb_relaxed(s.add64(addr0, 4u * uint32_t(k)), v[k]);
            } else {
                for (int k = 0; k < n; k++)
                    s.store_psb(s.add64(addr0, 4u * uint32_t(k)), v[k]);
            }
        };
        if (ok_all_c == 1 && aligned_const) {
            emit_fast_store();
        } else if (n == 1 && aligned_const) {
            store_dword_checked_aligned(s, first_inside(), addr0, v[0]);
        } else {
            uint32_t ok[4];
            if (n >= 2) {
                for (int k = 0; k < n; k++)
                    ok[k] =
                        ok_all_c == 1 ? s.x.cbool(true) : s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4), rem);
            } else {
                ok[0] = first_inside();
            }
            const uint32_t aligned = aligned_const ? s.x.cbool(true)
                                     : (al == 4u && F.off_align4)
                                         ? s.eq(s.bin_op(spv::OpBitwiseAnd, F.w0, s.c(3)), s.c(0))
                                         : s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(al - 1), s.t_u64), s.c64(0));
            const uint32_t t_fast = s.m.id(), t_slow = s.m.id(), mg = s.m.id();
            const uint32_t fast = aligned_const ? ok[n - 1] : (ok_all_c == 1 ? aligned : s.land(ok[n - 1], aligned));
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {fast, t_fast, t_slow});
            s.m.label(t_fast);
            emit_fast_store();
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(t_slow);
            for (int k = 0; k < n; k++) {
                if (addr_align >= 4u)
                    store_dword_checked_aligned(s, ok[k], s.add64(addr0, 4u * uint32_t(k)), v[k]);
                else
                    store_dword_checked(s, ok[k], s.add64(addr0, 4u * uint32_t(k)), v[k]);
            }
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
        }
    }
}

// A buffer store of dwords through a writable storage block bound for its descriptor, for its Low form too
// (LowSsboStore): under the lane's exec, the dwords inside the descriptor's extent are written, in one run where
// the last one is inside; at an offset that is not a multiple of 4 each is two masked atomic updates of the dwords
// it lies across.
void buf_ssbo_store(Mem& s, const IrInst& ins, const BufSsboBinding& ssbo) {
    const BufOperands o = buf_operands(s, ins);
    const int n = ins.sub;
    uint32_t v[4];
    for (int k = 0; k < n; k++)
        v[k] = s.x.val(ins.extra[4 + k]);
    const ExecGuard g = s.x.exec_guard_begin(o.exec);
    const bool prev_sub = s.in_sub_branch;
    if (g.active)
        s.in_sub_branch = true;
    const uint32_t var = buf_ssbo_var(s, ssbo.binding_slot, true);
    const bool base_align16 = ssbo_resolved_base_align(s, o.w_ir[0], o.w_ir[1], o.w_ir[2], o.w_ir[3], o.w0_align) >=
                              native_buf::kBufSsboBaseAlign;
    const uint32_t known_al = o.addr_align >= 16u ? 16u : (o.addr_align >= 8u ? 8u : 4u);
    if (buf_ssbo_can_struct_rac(s, o, base_align16, n)) {
        const uint32_t stride = o.stride_val;
        const uint32_t max_safe = uint32_t((0xffffffffull - uint64_t(stride)) / uint64_t(stride));
        const uint32_t elem_idx = o.bidx_zero ? s.c(0) : o.bidx;
        const bool no_ovf =
            o.bidx_zero ||
            (o.bidx_umax != ~0u && uint64_t(o.bidx_umax) * uint64_t(stride) + uint64_t(stride) <= 0xffffffffull);
        const uint32_t ok_elem = no_ovf ? s.cmp(spv::OpULessThan, elem_idx, o.w[2])
                                        : s.land(s.cmp(spv::OpULessThan, elem_idx, o.w[2]),
                                                 s.cmp(spv::OpULessThanEqual, elem_idx, s.c(max_safe)));
        const uint32_t vec_al = buf_ssbo_vec_align(o, true, known_al, n);
        const uint32_t t_all = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {ok_elem, t_all, mg});
        s.m.label(t_all);
        buf_ssbo_store_struct(s, var, stride, elem_idx, o.boff_val, n, v, vec_al);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        s.in_sub_branch = prev_sub;
        s.x.exec_guard_end(g);
        return;
    }
    const BufSsboAddr sa = compute_buf_ssbo_addr(s, o, ssbo.stride_align4, n);
    const bool rem_all_or_nothing = buf_ssbo_rem_all_or_nothing(o, n);
    const uint32_t vec_al = buf_ssbo_vec_align(o, sa.base_align16, sa.align, n);
    const uint32_t ok_all = s.land(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(n)), sa.rem), sa.idx_in_range);
    auto emit_aligned_store = [&]() {
        auto emit_vec_or_scalar = [&]() {
            if (s.x.opts.caps.raw_access_chains && n >= 2 && n <= 4) {
                const uint32_t vec_idx =
                    vec_al >= 8u ? s.bin_op(spv::OpBitwiseAnd, sa.idx32, s.c(vec_al >= 16u ? ~3u : ~1u)) : sa.idx32;
                buf_ssbo_store_vec(s, var, vec_idx, n, v, vec_al, true);
            } else {
                for (int k = 0; k < n; k++) {
                    const uint32_t ik = k ? s.bin_op(spv::OpIAdd, sa.idx32, s.c(uint32_t(k))) : sa.idx32;
                    buf_ssbo_store_u32(s, var, ik, v[k]);
                }
            }
        };
        if (n == 1 || rem_all_or_nothing) {
            const uint32_t t_all = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {ok_all, t_all, mg});
            s.m.label(t_all);
            emit_vec_or_scalar();
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            return;
        }
        const uint32_t t_all = s.m.id(), t_part = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {ok_all, t_all, t_part});
        s.m.label(t_all);
        emit_vec_or_scalar();
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(t_part);
        if (n >= 2) {
            for (int k = 0; k < n - 1; k++) {
                const uint32_t ok_k =
                    s.land(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k + 1)), sa.rem), sa.idx_in_range);
                const uint32_t th = s.m.id(), nx = s.m.id();
                s.m.op0(spv::OpSelectionMerge, {nx, 0});
                s.m.op0(spv::OpBranchConditional, {ok_k, th, nx});
                s.m.label(th);
                const uint32_t ik = k ? s.bin_op(spv::OpIAdd, sa.idx32, s.c(uint32_t(k))) : sa.idx32;
                buf_ssbo_store_u32(s, var, ik, v[k]);
                s.m.op0(spv::OpBranch, {nx});
                s.m.label(nx);
            }
        }
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
    };
    if (sa.align4) {
        emit_aligned_store();
    } else {
        const uint32_t al = s.eq(sa.lo2, s.c(0));
        const uint32_t l_al = s.m.id(), l_un = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {al, l_al, l_un});
        s.m.label(l_al);
        emit_aligned_store();
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(l_un);
        const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, sa.lo2, s.c(3));
        const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh);
        const uint32_t m_lo = s.bin_op(spv::OpShiftLeftLogical, s.c(~0u), sh);
        const uint32_t m_hi = s.bin_op(spv::OpShiftRightLogical, s.c(~0u), rsh);
        for (int k = 0; k < n; k++) {
            const uint32_t ok_k =
                s.land(s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k + 1)), sa.rem), sa.idx_in_range);
            const uint32_t th = s.m.id(), nx = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {nx, 0});
            s.m.op0(spv::OpBranchConditional, {ok_k, th, nx});
            s.m.label(th);
            const uint32_t i0 = k ? s.bin_op(spv::OpIAdd, sa.idx32, s.c(uint32_t(k))) : sa.idx32;
            const uint32_t i1 = s.bin_op(spv::OpIAdd, sa.idx32, s.c(uint32_t(k + 1)));
            ssbo_atomic_masked_store(s, ssbo.binding_slot, var, i0, m_lo, s.bin_op(spv::OpShiftLeftLogical, v[k], sh));
            ssbo_atomic_masked_store(s, ssbo.binding_slot, var, i1, m_hi,
                                     s.bin_op(spv::OpShiftRightLogical, v[k], rsh));
            s.m.op0(spv::OpBranch, {nx});
            s.m.label(nx);
        }
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
    }
    s.in_sub_branch = prev_sub;
    s.x.exec_guard_end(g);
}

// A formatted load with a format of its own (the instruction's, `F.fmt`), past its address and whether its element
// is inside the buffer (`inb`): the element's components in order, each 0 where the element is not inside or the
// descriptor's own format field is 0.
void buf_own_fmt_load(Mem& s, const BufFmtForm& F, uint32_t inb, uint32_t* vals) {
    const FmtInfo fi = kBufFmt[F.fmt < 78 ? F.fmt : 0];
    const uint32_t desc_fmt = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, F.w3, s.c(12)), s.c(0x7f));
    inb = s.land(inb, s.cmp(spv::OpINotEqual, desc_fmt, s.c(0)));
    const uint32_t addr0 = F.addr;
    uint32_t raw[4] = {s.c(0), s.c(0), s.c(0), s.c(0)};
    if (fi.esize < 4)
        raw[0] = load_bytes(s, s.guard(inb, addr0), s.c(fi.esize));
    else
        for (uint32_t k = 0; k < fi.esize / 4u; k++)
            raw[k] = load_bytes(s, s.guard(inb, s.add64(addr0, 4 * k)), s.c(4));
    uint32_t fields[4];
    unpack_layout_const(s, fi.layout, raw, fields);
    for (int k = 0; k < F.want_n; k++)
        vals[k] = s.sel(inb, k < fi.ncomp ? decode_field_const(s, fields[k], fi.bits[k], fi.kind) : s.c(0), s.c(0));
}

// A formatted buffer load whose format is not known, past its address and its bounds: `meta64` is the decode of
// the format record (kind, element size, component count and widths), `inside` whether the element's `esize`
// bytes are inside the buffer. Scalar loads read the selected field directly. Multi-channel loads have
// a separate path for aligned 32-bit components.
void buf_fmt_load_dyn(Mem& s, const BufFmtForm& F, uint32_t meta64, uint32_t kind, uint32_t esize, uint32_t ncomp,
                      uint32_t bw0, const std::function<uint32_t()>& inside, uint32_t* out_ch) {
    const int want_n = F.want_n;
    const uint32_t z = s.c(0);
    const uint32_t t_v4u = s.m.t_vec(s.t_u32, 4);
    const uint32_t inb = s.land(inside(), s.cmp(spv::OpINotEqual, esize, z));
    const uint32_t addr0 = F.addr;
    if (want_n == 1) {
        const uint32_t v = s.call(t_v4u, buf_load_fmt_gen_helper(s, false, 1), {F.w3, meta64, addr0, inb});
        out_ch[0] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, 0});
        return;
    }
    const uint32_t fmt_plain = s.land(s.eq(bw0, s.c(32)), s.cmp(spv::OpUGreaterThanEqual, kind, s.c(FK_UINT)));
    uint32_t plain = fmt_plain;
    if (effective_addr_align(s, F.addr_align) < 4u) {
        const uint32_t al = F.off_align4 ? s.eq(s.bin_op(spv::OpBitwiseAnd, F.w0, s.c(3)), s.c(0))
                                         : s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(3), s.t_u64), s.c64(0));
        plain = s.land(fmt_plain, al);
    }
    const uint32_t l_plain = s.m.id(), l_gen = s.m.id(), mg = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {mg, 0});
    s.m.op0(spv::OpBranchConditional, {plain, l_plain, l_gen});
    s.m.label(l_plain);
    const uint32_t one = s.sel(s.eq(kind, s.c(FK_FLOAT)), s.c(0x3f800000u), s.c(1));
    const uint32_t count = s.sel(s.eq(ncomp, z), s.c(1), ncomp);
    uint32_t cp[4];
    for (int k = 0; k < want_n; k++) {
        const uint32_t ds =
            s.bin_op(spv::OpBitwiseAnd, k ? s.bin_op(spv::OpShiftRightLogical, F.w3, s.c(3u * k)) : F.w3, s.c(7));
        const uint32_t j = s.bin_op(spv::OpBitwiseAnd, ds, s.c(3));
        const uint32_t r = s.sel(s.eq(count, s.c(1)), z,
                                 s.sel(s.cmp(spv::OpUGreaterThanEqual, j, count), s.bin_op(spv::OpISub, j, count), j));
        const uint32_t wa = s.bin_op(spv::OpIAdd, addr0, s.u64(s.bin_op(spv::OpShiftLeftLogical, r, s.c(2))), s.t_u64);
        const uint32_t v = s.load_guarded_u32(inb, wa);
        cp[k] = s.sel(s.cmp(spv::OpUGreaterThanEqual, ds, s.c(4)), v, s.sel(s.eq(ds, s.c(1)), one, z));
    }
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(l_gen);
    // Pass already-computed (w3, meta64, addr0, inb) to avoid recomputing BufAddr/range_dev and keeping
    // w0..w2 live.
    const uint32_t v4 = s.call(t_v4u, buf_load_fmt_gen_helper(s, false, want_n), {F.w3, meta64, addr0, inb});
    uint32_t cg[4];
    for (int k = 0; k < want_n; k++)
        cg[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v4, uint32_t(k)});
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(mg);
    s.x.cur_gen++;
    for (int k = 0; k < want_n; k++)
        out_ch[k] = s.m.op(spv::OpPhi, s.t_u32, {cp[k], l_plain, cg[k], l_gen});
}

// The general formatted functions' calls (spv_mem_format.cpp), for their Low forms too (LowFmtLoadFn,
// LowFmtStoreFn): the descriptor's words (the record count as a lane that is off reads it), the access's offsets,
// the format record's decode, and for a store the four channels.
void fmt_load_fn(Mem& s, const FmtFn& f, uint32_t ch[4]) {
    const uint32_t gen_fn = buf_load_fmt_helper(s, f.d16, f.want_n);
    const uint32_t v4 = s.call(s.m.t_vec(s.t_u32, 4), gen_fn,
                               fmt_args(s, {f.w[0], f.w[1], f.w[2], f.w[3], f.bidx, f.boff, f.so, f.meta64}, f.exec));
    for (int k = 0; k < f.want_n; k++)
        ch[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v4, uint32_t(k)});
}

void fmt_store_fn(Mem& s, const FmtFn& f, uint32_t src_v4) {
    s.call(s.t_void, buf_store_fmt_helper(s, f.d16),
           fmt_args(s, {f.w[0], f.w[1], f.w[2], f.w[3], f.bidx, f.boff, f.so, src_v4, f.meta64}, f.exec));
}

// A formatted load's result from its channels: as they are, or 16-bit channels packed two a dword (one channel
// keeps the destination's high half).
void fmt_pack(Mem& s, bool d16, int want_n, uint32_t old_dst0, const uint32_t ch[4], uint32_t vals[4]) {
    if (!d16) {
        for (int k = 0; k < want_n; k++)
            vals[k] = ch[k];
    } else if (want_n == 1) {
        vals[0] = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpBitwiseAnd, old_dst0, s.c(0xffff0000u)), ch[0]);
    } else {
        vals[0] = s.bin_op(spv::OpBitwiseOr, ch[0], s.bin_op(spv::OpShiftLeftLogical, ch[1], s.c(16)));
        vals[1] = s.bin_op(spv::OpBitwiseOr, ch[2], s.bin_op(spv::OpShiftLeftLogical, ch[3], s.c(16)));
    }
}

// An element of a witnessed texel binding (lookup_native_buffer_witness), for its Low form too (LowTexelLoad):
// the element at the index (none for a lane that is off), or what an element outside reads; and a store's.
void texel_load_words(Mem& s, const NativeBufferWitness& nw, uint32_t bidx, ValueId exec, int want_n, uint32_t* ch) {
    const uint32_t safe_bidx = exec ? s.sel(s.x.val(exec), bidx, s.c(0x7fffffffu)) : bidx;
    const uint32_t coord = s.m.op(spv::OpBitcast, s.x.t_i32, {safe_bidx});
    const bool storage = nw.want_kind == native_buf::ViewKind::StorageTexelBuffer;
    const uint32_t fetched = native_texel_load(s, storage, nw.slot, nw.texel_cls, coord);
    const uint32_t inb = s.cmp(spv::OpULessThan, safe_bidx, nw.elem_count);
    const uint32_t v4 = s.m.op(spv::OpSelect, s.m.t_vec(s.t_u32, 4), {inb, fetched, nw.texel_oob_v4});
    for (int k = 0; k < want_n; k++)
        ch[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v4, uint32_t(k)});
}

void texel_store(Mem& s, const NativeBufferWitness& nw, uint32_t bidx, const uint32_t d[4]) {
    const uint32_t src_v4 = s.m.op(spv::OpCompositeConstruct, s.m.t_vec(s.t_u32, 4), {d[0], d[1], d[2], d[3]});
    const uint32_t coord = s.m.op(spv::OpBitcast, s.x.t_i32, {bidx});
    native_texel_store(s, nw.slot, nw.texel_cls, coord, src_v4);
}

// `live`, and not in the program's own words: an address there is read from the code table.
uint32_t live_outside_code(Mem& s, uint32_t live, uint32_t game, const CodeTable& t) {
    return s.land(live, s.cmp(spv::OpUGreaterThanEqual,
                              s.bin_op(spv::OpISub, game, s.c64(kPcBase + uint64_t(t.base_word) * 4u), s.t_u64),
                              s.c64(uint64_t(t.words) * 4u)));
}

// The words of the program itself at game address `a` (an address pass_origins proved to come from s_getpc): no
// range-table lookup and no memory read.
void code_load_words(Mem& s, uint32_t a, int n, bool u16, uint32_t* vals) {
    const CodeTable t = s.ir.code_words ? code_table(s) : CodeTable{};
    for (int k = 0; k < n; k++) {
        if (!t.var) {
            vals[k] = s.c(0);
            continue;
        }
        const uint32_t ak = s.add64(a, 4u * uint32_t(k));
        const uint32_t rel = s.bin_op(spv::OpISub, ak, s.c64(kPcBase + uint64_t(t.base_word) * 4u), s.t_u64);
        const uint32_t inside = s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(t.words) * 4u));
        const uint32_t w = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpShiftRightLogical, rel, s.c(2), s.t_u64)});
        const uint32_t sh =
            s.bin_op(spv::OpShiftLeftLogical,
                     s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, rel, s.c64(3), s.t_u64)}), s.c(3));
        uint32_t vc = s.bin_op(spv::OpShiftRightLogical, code_word(s, t, s.sel(inside, w, s.c(0))), sh);
        if (u16)
            vc = s.bin_op(spv::OpBitwiseAnd, vc, s.c(0xffff));
        const uint32_t filler = s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(t.words + s.ir.code_end_words) * 4u));
        const uint32_t fill_v =
            u16 ? s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, s.c(0xbf9f0000u), sh), s.c(0xffff))
                : s.c(0xbf9f0000u);
        vals[k] = s.sel(inside, vc, s.sel(filler, fill_v, s.c(0)));
    }
}

// `n` dwords (or one halfword each, `u16`) at device address `dv`, in the invocations `on` holds in (0: all; an
// inactive lane's address is not the program's to read, so each word's address is selected by it, no branch).
// `addr_align` is the alignment proven for `dv`. With a code table `t`, a word whose game address (`a` and on) lies
// in the program's own words is that word, not memory.
void global_load_words(Mem& s, uint32_t a, uint32_t dv, uint32_t on, int n, bool u16, const CodeTable& t,
                       uint32_t addr_align, uint32_t* vals) {
    if (!t.var && !u16) {
        const uint32_t al = words_align(s, n, addr_align);
        if (addr_align >= al) {
            load_words(s, dv, n, vals, on, al);
        } else {
            const uint32_t aligned = s.eq(s.bin_op(spv::OpBitwiseAnd, dv, s.c64(al - 1), s.t_u64), s.c64(0));
            const uint32_t a0 = on ? s.guard(on, dv) : dv;
            const uint32_t fast = on ? s.lor(s.lnot(on), aligned) : aligned;
            if (!s.coherent && n >= 2) {
                fast_words_all(s, fast, a0, n, [&](uint32_t* vs) { glob_load_slow_n(s, n, dv, on, vs); }, vals, al);
            } else {
                auto slow = [&](int k) {
                    const uint32_t dk = s.add64(dv, 4u * uint32_t(k));
                    return load_u32_unaligned(s, on ? s.guard(on, dk) : dk);
                };
                fast_words(s, fast, a0, n, slow, vals, al);
            }
        }
        return;
    }
    const bool code_aligned4 = !u16 && addr_align >= 4u;
    for (int k = 0; k < n; k++) {
        const uint32_t ak = s.add64(a, 4u * uint32_t(k));
        if (!t.var) {
            const uint32_t dk = s.add64(dv, 4u * uint32_t(k));
            vals[k] = load_bytes(s, on ? s.guard(on, dk) : dk, s.c(u16 ? 2 : 4));
            continue;
        }
        const uint32_t rel = s.bin_op(spv::OpISub, ak, s.c64(kPcBase + uint64_t(t.base_word) * 4u), s.t_u64);
        const uint32_t inside = s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(t.words) * 4u));
        const uint32_t w = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpShiftRightLogical, rel, s.c(2), s.t_u64)});
        uint32_t vc = 0;
        if (code_aligned4) {
            vc = code_word(s, t, s.sel(inside, w, s.c(0)));
        } else {
            const uint32_t sh = s.bin_op(
                spv::OpShiftLeftLogical,
                s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, rel, s.c64(3), s.t_u64)}), s.c(3));
            vc = s.bin_op(spv::OpShiftRightLogical, code_word(s, t, s.sel(inside, w, s.c(0))), sh);
            if (u16)
                vc = s.bin_op(spv::OpBitwiseAnd, vc, s.c(0xffff));
        }
        const uint32_t ok = on ? s.land(on, s.lnot(inside)) : s.lnot(inside);
        const uint32_t mem_ptr = s.guard(ok, s.add64(dv, 4u * uint32_t(k)));
        const uint32_t mem_v = code_aligned4 ? s.load_psb(mem_ptr) : load_bytes(s, mem_ptr, s.c(u16 ? 2 : 4));
        vals[k] = s.sel(inside, vc, mem_v);
    }
}

// `n` dwords stored at device address `a` in the lanes `exec` names: aligned stores (wide 16B/8B for 4/2 words), or
// the per-dword / unaligned fallback where `addr_align` (the alignment proven for `a`) does not reach.
void global_store_words(Mem& s, uint32_t a, ValueId exec, int n, const uint32_t* v, uint32_t addr_align) {
    const ExecGuard g = s.x.exec_guard_begin(exec);
    const bool vec_store_ok = !s.coherent || s.x.vulkan_memory_model;
    const uint32_t al = vec_store_ok ? fast_words_store_align(n) : 4u;
    auto emit_aligned_store = [&](bool mask_addr) {
        if (vec_store_ok && (n == 2 || n == 4)) {
            const uint32_t tv = s.m.t_vec(s.t_u32, uint32_t(n));
            const uint32_t pv = (s.x.t_pu32_psb(), s.m.t_ptr(spv::PhysicalStorageBuffer, tv));
            const uint32_t a_al = mask_addr ? s.bin_op(spv::OpBitwiseAnd, a, s.c64(~uint64_t(al - 1)), s.t_u64) : a;
            const uint32_t vec = s.m.op(spv::OpCompositeConstruct, tv, v, size_t(n));
            if (s.x.vulkan_memory_model) {
                if (s.coherent)
                    s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec,
                                           spv::MemAligned | spv::MemMakePointerAvailable | spv::MemNonPrivatePointer,
                                           al, s.c(spv::ScopeDevice)});
                else
                    s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec,
                                           spv::MemAligned | spv::MemNonPrivatePointer, al});
            } else {
                s.m.op0(spv::OpStore, {s.m.op(spv::OpConvertUToPtr, pv, {a_al}), vec, spv::MemAligned, al});
            }
        } else if (s.coherent && !s.x.vulkan_memory_model && n >= 2) {
            s.coherent_barrier(spv::MemSemRelease);
            for (int k = 0; k < n; k++)
                s.store_psb_relaxed(s.add64(a, 4u * uint32_t(k)), v[k]);
        } else {
            for (int k = 0; k < n; k++)
                s.store_psb(s.add64(a, 4u * uint32_t(k)), v[k]);
        }
    };
    if (addr_align >= al) {
        emit_aligned_store(false);
    } else {
        const uint32_t aligned = s.eq(s.bin_op(spv::OpBitwiseAnd, a, s.c64(al - 1), s.t_u64), s.c64(0));
        const uint32_t t_al = s.m.id(), t_un = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {aligned, t_al, t_un});
        s.m.label(t_al);
        emit_aligned_store(true);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(t_un);
        for (int k = 0; k < n; k++) {
            if (addr_align >= 4u)
                s.store_psb(s.add64(a, 4u * uint32_t(k)), v[k]);
            else if (vec_store_ok && (n == 2 || n == 4))
                store_dword_any(s, s.add64(a, 4u * uint32_t(k)), v[k]);
            else
                store_dword_unaligned(s, s.add64(a, 4u * uint32_t(k)), v[k]);
        }
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
    }
    s.x.exec_guard_end(g);
}

// The atomic at a pointer: (p, data0, data1) -> the old value. cmpswap: data0 the new value, data1 the comparator.
// Device-scope AcquireRelease | UniformMemory orders prior coherent/device stores against other workgroups (e.g.
// bottom-up BVH handoff: glc stores -> s_waitcnt_vscnt -> buffer_atomic_add -> consumer glc dlc loads).
uint32_t atomic_rmw(Mem& s, AtomicOp op, uint32_t p, uint32_t d0, uint32_t d1) {
    const uint32_t scope = s.c(spv::ScopeDevice);
    const uint32_t vmm_ar = s.x.vulkan_memory_model ? (spv::MemSemMakeAvailable | spv::MemSemMakeVisible) : 0u;
    const uint32_t vmm_acq = s.x.vulkan_memory_model ? spv::MemSemMakeVisible : 0u;
    const uint32_t sem = s.c(spv::MemSemAcquireRelease | spv::MemSemUniformMemory | vmm_ar);
    const uint32_t acq = s.c(spv::MemSemAcquire | spv::MemSemUniformMemory | vmm_acq);
    switch (op) {
    case AtomicOp::CmpSwap:
        return s.m.op(spv::OpAtomicCompareExchange, s.t_u32, {p, scope, sem, acq, d0, d1});
    case AtomicOp::Add:
        return s.m.op(spv::OpAtomicIAdd, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::Sub:
        return s.m.op(spv::OpAtomicISub, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::And:
        return s.m.op(spv::OpAtomicAnd, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::Or:
        return s.m.op(spv::OpAtomicOr, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::UMin:
        return s.m.op(spv::OpAtomicUMin, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::UMax:
        return s.m.op(spv::OpAtomicUMax, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::SMin:
        return s.m.op(spv::OpAtomicSMin, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::SMax:
        return s.m.op(spv::OpAtomicSMax, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::Swap:
        return s.m.op(spv::OpAtomicExchange, s.t_u32, {p, scope, sem, d0});
    case AtomicOp::FMin:
    case AtomicOp::FMax: {
        // a compare-exchange loop on the bit patterns
        const uint32_t init = s.m.op(spv::OpAtomicLoad, s.t_u32, {p, scope, acq});
        const uint32_t pre = s.new_block();
        const uint32_t hdr = s.m.id(), body = s.m.id(), cont = s.m.id(), mg = s.m.id(), cur = s.m.id(), prev = s.m.id();
        s.m.op0(spv::OpBranch, {hdr});
        s.m.label(hdr);
        spv::Module::put(s.m.code, spv::OpPhi, {s.t_u32, cur, init, pre, prev, cont});
        s.m.op0(spv::OpLoopMerge, {mg, cont, 0});
        s.m.op0(spv::OpBranch, {body});
        s.m.label(body);
        const uint32_t next = atomic_fminmax_bits(s, cur, d0, op == AtomicOp::FMax);
        spv::Module::put(s.m.code, spv::OpAtomicCompareExchange, {s.t_u32, prev, p, scope, sem, acq, next, cur});
        s.m.op0(spv::OpBranchConditional, {s.eq(prev, cur), mg, cont});
        s.m.label(cont);
        s.m.op0(spv::OpBranch, {hdr});
        s.m.label(mg);
        return cur;
    }
    }
    return 0;
}

// buffer_atomic_*: under the lane's exec, and only when the dword is in range and aligned (else nothing happens and
// the old value reads 0).
// A buffer atomic past its address and its bounds: the operation on the dword at the address where the dword is
// inside the buffer and the address a multiple of 4 (the old value; 0 where it does not run).
uint32_t buf_atomic_word(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside, AtomicOp op,
                         uint32_t d0, uint32_t d1) {
    const uint32_t addr0 = F.addr;
    const uint32_t run =
        F.fact_aligned4 ? first_inside()
                        : s.land(first_inside(), s.eq(s.bin_op(spv::OpBitwiseAnd, addr0, s.c64(3), s.t_u64), s.c64(0)));
    const uint32_t entered = s.new_block(); // the block the check leaves from (the range's miss note has its own)
    const uint32_t then = s.m.id(), mg = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {mg, 0});
    s.m.op0(spv::OpBranchConditional, {run, then, mg});
    s.m.label(then);
    const uint32_t got = atomic_rmw(s, op, s.ptr(addr0), d0, d1);
    const uint32_t then_end = s.new_block();
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(mg);
    return s.m.op(spv::OpPhi, s.t_u32, {got, then_end, s.c(0), entered});
}

// The atomic at device address `a` in the lanes `exec` names: the old value there, 0 elsewhere.
uint32_t global_atomic_at(Mem& s, AtomicOp op, uint32_t a, ValueId exec, uint32_t d0, uint32_t d1) {
    const uint32_t pre = s.new_block();
    const ExecGuard g = s.x.exec_guard_begin(exec);
    uint32_t r = atomic_rmw(s, op, s.ptr(a), d0, d1);
    if (g.active) {
        const uint32_t inner_end = s.new_block();
        s.x.exec_guard_end(g);
        r = s.m.op(spv::OpPhi, s.t_u32, {r, inner_end, s.c(0), pre});
    }
    return r;
}

} // namespace xlat::ir::mem

namespace xlat::ir {

using namespace mem;

bool emit_mem_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    if (ins.op == Op::Addr48SignExt) {
        ctx.set_val(id, ctx.addr48_sign_ext(ctx.val(ins.args[0]), ctx.val(ins.args[1])));
        return true;
    }
    const IrModule& ir = ctx.ir;
    const bool global = ins.op == Op::GlobalLoad || ins.op == Op::GlobalStore || ins.op == Op::GlobalAtomic;
    if (ins.op == Op::GlobalStore || ins.op == Op::GlobalAtomic)
        ctx.desc.has_global_store = true;
    const bool sa = global && (ins.flags & IF_HasSAddr);
    // The access's base pair: a scalar pair, a descriptor's words 0 and 1, a global access's SGPR or VGPR pair.
    const ValueId lo_v = sa ? ins.args[2] : ins.args[0], hi_v = sa ? ins.args[3] : ins.args[1];
    // In a native shell every address rests on the origin pass (design 5.2, 5.13; ir.h's pass-provenance contract).
    if (!ir.compute_shell && ins.op != Op::UboLoad && !(ir.passes_run & Pass_Origins))
        return ctx.fail(Reason::unsupported_construct, ins, "descriptor origin check (pass_origins) has not run");
    // The geometry stage's driver record (shell_geometry.cpp): the shell makes only its words at +0xb8..+0xbf
    // readable (the safe word), so a scalar load of those from the record itself is the one access through it.
    if (ir.stage == Stage::geometry && !ir.compute_shell && driver_record_hi(ir, hi_v)) {
        uint32_t off = 0;
        const IrInst& lo = ir.insts[lo_v];
        if (ins.op != Op::SLoad || lo.op != Op::Entry || entry_kind(lo.imm) != EntryKind::GsDriverRecLo ||
            !ir.is_const32(ins.args[2], off) || off < 0xb8 || off + 4u * ins.sub > 0xc0)
            return ctx.fail(Reason::unsupported_construct, ins,
                            "an access through the geometry driver record other than a load of its words at "
                            "+0xb8..+0xbf (all the shell provides)");
    }
    // Design 5.2: where the pointer comes from: the origin pass's fact (pass_origins.cpp), else the same rules here
    // for a scalar load. In the compute test shell a raw pair of registers is a final address.
    Origin origin = Origin::Final;
    const auto fact = ir.mem_origins.find(id);
    if (ins.op == Op::SLoad && fact != ir.mem_origins.end()) {
        const MemOrigin& f = fact->second;
        origin = f.kind == 3   ? Origin::Code
                 : f.kind == 5 ? Origin::Final
                 : f.kind == 1 ? (ArgKind(f.arg_cls) == ArgKind::smp_heap ? Origin::SmpHeap : Origin::TableOrResHeap)
                               : Origin::Unknown;
    } else if (ins.op == Op::GlobalLoad && fact != ir.mem_origins.end() && fact->second.kind == 3) {
        origin = Origin::Code; // pass_origins proved both address halves derive from s_getpc
    } else if (ins.op != Op::SLoad && (ins.flags & IF_RangeDirect)) {
        origin = Origin::Final; // the origin pass proved the descriptor's base host-written
    } else if (ins.op == Op::SLoad) {
        // of the program: a scalar pointer made of loaded words is one whatever op the load has now
        origin = pointer_origin(*ctx.program, ins.args[0], ins.args[1]);
        if (origin == Origin::Unknown && ir.compute_shell)
            origin = Origin::Final;
    }
    uint32_t hi_c = 1;
    const bool hi_zero = ins.op == Op::SLoad && ir.is_const32(ins.args[1], hi_c) && hi_c == 0;
    const bool code_load = (ins.op == Op::SLoad || ins.op == Op::GlobalLoad) && origin == Origin::Code;
    if (ins.op == Op::SLoad && origin == Origin::Unknown && (ir.builder || !hi_zero))
        origin = Origin::Final; // 64-bit native pointer (only ambiguous 32-bit hi_zero pointers are refused)
    if (origin == Origin::Unknown || (ins.op != Op::SLoad && !code_load && origin != Origin::Final))
        return ctx.fail(Reason::unsupported_construct, ins,
                        ins.op == Op::SLoad
                            ? "scalar load whose pointer has no single origin (design 5.2)"
                            : "buffer descriptor whose base is not a root view, a loaded descriptor or a raw pair");
    if (ins.op >= Op::BufLoad && ins.op <= Op::BufAtomic && ins.op != Op::GlobalLoad && ins.op != Op::GlobalStore)
        if (const IrInst& w3 = ctx.ir.insts[ins.args[3]]; w3.op == Op::Const32 && (w3.imm >> 23 & 1))
            return ctx.fail(Reason::unsupported_form, ins, "buffer descriptor with ADD_TID_ENABLE");
    // The test shell's root data is read from the heap, by the load as it is (a native shell's is a LowBlockLoad).
    if (ins.op == Op::UboLoad) {
        Mem s(ctx);
        return lower_ubo_load(s, id, ins);
    }
    // Every other access has a Low form, which lower_buf.cpp makes and spv_serialize.cpp writes. One that arrives
    // here with its own op and none of the reasons above is one the lowering left as it was: a defect there, not
    // a program to write from a second writer.
    return ctx.fail(Reason::unsupported_construct, ins, "a memory access the lowering left as it was");
}

} // namespace xlat::ir
