// Raw, unaligned, and bounds-checked byte/word memory I/O primitives for spv_mem.
#include "spv_mem_impl.h"

#include <algorithm>
#include <cstdint>
#include <functional>

namespace xlat::ir::mem {

uint32_t load_bytes(Mem& s, uint32_t a, uint32_t size) {
    const char* name = s.coherent                  ? "xlat.mem.load_bytes_coh"
                       : s.need_ro_helper_suffix() ? "xlat.mem.load_bytes_ro"
                                                   : "xlat.mem.load_bytes";
    const uint32_t fn = s.helper(name, s.t_u32, {s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t off = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)});
        const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
        const uint32_t aligned = s.eq(off, s.c(0));
        const uint32_t ge4 = s.cmp(spv::OpUGreaterThanEqual, p[1], s.c(4));
        const uint32_t split2 = s.land(s.eq(p[1], s.c(2)), s.eq(off, s.c(3)));
        const uint32_t need_hi = s.land(s.lnot(aligned), s.lor(ge4, split2));
        const uint32_t lo = s.load_psb(al);
        uint32_t hi = lo;
        if (s.coherent) {
            // Avoid a duplicate device-scope atomic acquire when the access does not cross a 4-byte boundary.
            const uint32_t pre = s.new_block();
            const uint32_t l_hi = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {need_hi, l_hi, mg});
            s.m.label(l_hi);
            const uint32_t hi_v = s.load_psb(s.add64(al, 4));
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            hi = s.m.op(spv::OpPhi, s.t_u32, {hi_v, l_hi, lo, pre});
        } else {
            hi = s.load_psb(s.m.op(spv::OpSelect, s.t_u64, {need_hi, s.add64(al, 4), al}));
        }
        const uint32_t un = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, lo, sh),
                                     s.bin_op(spv::OpShiftLeftLogical, hi, s.bin_op(spv::OpISub, s.c(32), sh)));
        const uint32_t v = s.sel(aligned, lo, un);
        const uint32_t mask =
            s.sel(ge4, s.c(~0u), s.sel(s.eq(p[1], s.c(2)), s.c(0xffff), s.sel(s.eq(p[1], s.c(1)), s.c(0xff), s.c(0))));
        return s.bin_op(spv::OpBitwiseAnd, v, mask);
    });
    return s.call(s.t_u32, fn, {a, size});
}

// Lean 4-byte unaligned load for dword buffer/global slow paths (no runtime size/ge4/split2/mask logic; ~3x smaller
// than load_bytes).
uint32_t load_u32_unaligned(Mem& s, uint32_t a) {
    const char* name = s.coherent                  ? "xlat.mem.load_u32_unaligned_coh"
                       : s.need_ro_helper_suffix() ? "xlat.mem.load_u32_unaligned_ro"
                                                   : "xlat.mem.load_u32_unaligned";
    const uint32_t fn = s.helper(name, s.t_u32, {s.t_u64}, [&](const uint32_t* p) {
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t off = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)});
        const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
        const uint32_t aligned = s.eq(off, s.c(0));
        const uint32_t lo = s.load_psb(al);
        uint32_t hi = lo;
        if (s.coherent) {
            const uint32_t unal = s.lnot(aligned);
            const uint32_t pre = s.new_block();
            const uint32_t l_hi = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {unal, l_hi, mg});
            s.m.label(l_hi);
            const uint32_t hi_v = s.load_psb(s.add64(al, 4));
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            hi = s.m.op(spv::OpPhi, s.t_u32, {hi_v, l_hi, lo, pre});
        } else {
            hi = s.load_psb(s.m.op(spv::OpSelect, s.t_u64, {aligned, al, s.add64(al, 4)}));
        }
        const uint32_t un = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, lo, sh),
                                     s.bin_op(spv::OpShiftLeftLogical, hi, s.bin_op(spv::OpISub, s.c(32), sh)));
        return s.sel(aligned, lo, un);
    });
    return s.call(s.t_u32, fn, {a});
}

// Outline cold multi-dword OOB/unaligned buffer-load slow helpers (`FnCtrlDontInline` + disjoint fast/slow) on
// non-coarsened geometry stages (`mesh` with `wg_size < 128`, `vertex`, `export_vertex`, `geometry`):
//   - `all_guarded == false`: dynamic-offset multi-dword loads (`buf_load_partial_n`), threshold >= 8
//   - `all_guarded == true`:  all guarded multi-dword loads (`sbuf_slow_lim_chunk`, `sbuf_slow_chunk`,
//   `buf_load_slow_n`),
//                             threshold >= 32 (avoids SM120 CALL ABI register overhead on small shaders)
bool geom_cold_slow_opt(Mem& s, bool all_guarded) {
    const Stage st = s.ir.stage;
    if (st == Stage::mesh) {
        if (s.x.mesh_workgroup_size >= 128)
            return false; // never split NVuc's 4x thread-coarsening loop with CALL
    } else if (st != Stage::vertex && st != Stage::export_vertex && st != Stage::geometry) {
        return false;
    }
    const char* key = all_guarded ? "geom_all_guarded_cnt" : "geom_dyn_partial_cnt";
    if (const auto it = s.x.writer_cache.find(key); it != s.x.writer_cache.end())
        return it->second >= (all_guarded ? 32u : 8u);
    uint32_t dyn_cnt = 0, all_cnt = 0;
    for (const IrBlock& B : s.ir.blocks) {
        if (B.dead)
            continue;
        for (ValueId id : B.body) {
            const IrInst& u = s.ir.insts[id];
            if ((u.flags & IF_Dead) || u.sub < 2)
                continue;
            if (u.op == Op::LowLimitLoad && !(u.imm & (kLowLimitHeld | kLowLimitCoherent))) {
                all_cnt++;
                if (u.sub <= 4 && !(u.imm & kLowLimitConst) && u.args[1] && u.args[1] < s.ir.insts.size() &&
                    s.ir.insts[u.args[1]].op != Op::Const32)
                    dyn_cnt++;
            } else if (u.op == Op::LowGuardedLoad) {
                all_cnt++;
            } else if (u.op == Op::LowBufLoad && u.sub <= 4 && !(u.flags & (IF_Glc | IF_Dlc))) {
                all_cnt++;
            } else if (u.op == Op::SBufferLoad && !(u.flags & (IF_Glc | IF_Dlc))) {
                all_cnt++;
                if (u.sub <= 4 && !u.extra.empty() && u.extra[0] && u.extra[0] < s.ir.insts.size() &&
                    s.ir.insts[u.extra[0]].op != Op::Const32)
                    dyn_cnt++;
            } else if (u.op == Op::BufLoad && u.sub <= 4 && !(u.flags & (IF_Glc | IF_Dlc))) {
                all_cnt++;
            }
        }
    }
    s.x.writer_cache.emplace("geom_dyn_partial_cnt", dyn_cnt);
    s.x.writer_cache.emplace("geom_all_guarded_cnt", all_cnt);
    return all_guarded ? (all_cnt >= 32u) : (dyn_cnt >= 8u);
}

// Fused multi-word (n = 2..4) unaligned/partial buffer load slow path: computes alignment once and reads n+1 adjacent
// aligned words (instead of 2n loads across n separate load_u32_unaligned calls), strictly honoring invariant 6.
void buf_load_slow_n(Mem& s, int n, uint32_t addr0, uint32_t rem, uint32_t* out, bool dont_inline) {
    static const char* kNames[2][3] = {
        {"xlat.mem.buf_load_slow_2", "xlat.mem.buf_load_slow_3", "xlat.mem.buf_load_slow_4"},
        {"xlat.mem.buf_load_slow_2_ro", "xlat.mem.buf_load_slow_3_ro", "xlat.mem.buf_load_slow_4_ro"}};
    const uint32_t tv = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t fn = s.helper(
        kNames[s.need_ro_helper_suffix() ? 1 : 0][n - 2], tv, {s.t_u64, s.t_u32},
        [&](const uint32_t* p) {
            const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
            const uint32_t off =
                s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)});
            const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
            const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh);
            const uint32_t aligned = s.eq(off, s.c(0));
            uint32_t ok[4], w[5], res[4];
            for (int k = 0; k < n; k++)
                ok[k] = s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4u), p[1]);
            w[0] = s.load_psb(s.guard(ok[0], al));
            for (int k = 1; k < n; k++) {
                const uint32_t need = s.m.op(spv::OpSelect, s.t_bool, {aligned, ok[k], ok[k - 1]});
                w[k] = s.load_psb(s.guard(need, s.add64(al, 4u * uint32_t(k))));
            }
            const uint32_t need_n = s.land(ok[n - 1], s.lnot(aligned));
            w[n] = s.load_psb(s.guard(need_n, s.add64(al, 4u * uint32_t(n))));
            for (int k = 0; k < n; k++) {
                const uint32_t un = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, w[k], sh),
                                             s.bin_op(spv::OpShiftLeftLogical, w[k + 1], rsh));
                res[k] = s.sel(ok[k], s.sel(aligned, w[k], un), s.c(0));
            }
            return s.m.op(spv::OpCompositeConstruct, tv, res, size_t(n));
        },
        dont_inline ? spv::FnCtrlDontInline : spv::FnCtrlNone);
    const uint32_t v = s.call(tv, fn, {addr0, rem});
    for (int k = 0; k < n; k++)
        out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, uint32_t(k)});
}

// Lean aligned partial-tail multi-word (n = 2..4) buffer load helper: used when addr0 is statically proven 4-byte
// aligned, avoiding the extra (n+1)th load and unaligned byte-stitching while preserving exact per-dword partial tails.
void buf_load_partial_n(Mem& s, int n, uint32_t addr0, uint32_t rem, uint32_t* out, bool dont_inline) {
    static const char* kNames[2][3] = {
        {"xlat.mem.buf_load_part_2", "xlat.mem.buf_load_part_3", "xlat.mem.buf_load_part_4"},
        {"xlat.mem.buf_load_part_2_ro", "xlat.mem.buf_load_part_3_ro", "xlat.mem.buf_load_part_4_ro"}};
    const uint32_t tv = s.m.t_vec(s.t_u32, uint32_t(n));
    const uint32_t fn = s.helper(
        kNames[s.need_ro_helper_suffix() ? 1 : 0][n - 2], tv, {s.t_u64, s.t_u32},
        [&](const uint32_t* p) {
            uint32_t res[4];
            for (int k = 0; k < n; k++) {
                const uint32_t ok = s.cmp(spv::OpULessThanEqual, s.c(4u * uint32_t(k) + 4u), p[1]);
                res[k] = s.load_guarded_u32(ok, s.add64(p[0], 4u * uint32_t(k)));
            }
            return s.m.op(spv::OpCompositeConstruct, tv, res, size_t(n));
        },
        dont_inline ? spv::FnCtrlDontInline : spv::FnCtrlNone);
    const uint32_t v = s.call(tv, fn, {addr0, rem});
    for (int k = 0; k < n; k++)
        out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, uint32_t(k)});
}

// Fused multi-word (n = 2..4) unaligned global load slow path (non-coherent): computes alignment once and reads n+1
// aligned words (guarded by `on` when predicated), strictly honoring invariant 6.
void glob_load_slow_n(Mem& s, int n, uint32_t dv, uint32_t on, uint32_t* out) {
    static const char* kNames[2][2][3] = {
        {{"xlat.mem.glob_load_slow_2", "xlat.mem.glob_load_slow_3", "xlat.mem.glob_load_slow_4"},
         {"xlat.mem.glob_load_slow_2_g", "xlat.mem.glob_load_slow_3_g", "xlat.mem.glob_load_slow_4_g"}},
        {{"xlat.mem.glob_load_slow_2_ro", "xlat.mem.glob_load_slow_3_ro", "xlat.mem.glob_load_slow_4_ro"},
         {"xlat.mem.glob_load_slow_2_g_ro", "xlat.mem.glob_load_slow_3_g_ro", "xlat.mem.glob_load_slow_4_g_ro"}}};
    const bool guarded = on != 0;
    const int ro = s.need_ro_helper_suffix() ? 1 : 0;
    const uint32_t tv = s.m.t_vec(s.t_u32, uint32_t(n));
    const auto body = [&](const uint32_t* p) {
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t off = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)});
        const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
        const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh);
        const uint32_t aligned = s.eq(off, s.c(0));
        uint32_t w[5], res[4];
        for (int k = 0; k < n; k++) {
            const uint32_t ak = s.add64(al, 4u * uint32_t(k));
            w[k] = s.load_psb(guarded ? s.guard(p[1], ak) : ak);
        }
        const uint32_t need_n = guarded ? s.land(p[1], s.lnot(aligned)) : s.lnot(aligned);
        const uint32_t an = s.add64(al, 4u * uint32_t(n));
        w[n] = s.load_psb(guarded ? s.guard(need_n, an) : s.m.op(spv::OpSelect, s.t_u64, {aligned, al, an}));
        for (int k = 0; k < n; k++) {
            const uint32_t un = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpShiftRightLogical, w[k], sh),
                                         s.bin_op(spv::OpShiftLeftLogical, w[k + 1], rsh));
            res[k] = s.sel(aligned, w[k], un);
        }
        return s.m.op(spv::OpCompositeConstruct, tv, res, size_t(n));
    };
    const uint32_t fn = guarded ? s.helper(kNames[ro][1][n - 2], tv, {s.t_u64, s.t_bool}, body)
                                : s.helper(kNames[ro][0][n - 2], tv, {s.t_u64}, body);
    const uint32_t v = guarded ? s.call(tv, fn, {dv, on}) : s.call(tv, fn, {dv});
    for (int k = 0; k < n; k++)
        out[k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, uint32_t(k)});
}

// A bounded word: `size` bytes at `a` when `ok`, else 0, read at a selected address (invariant 6).
// Uses zero_span_addr() when available to avoid the trailing OpSelect(ok, val, 0).
uint32_t checked_bytes(Mem& s, uint32_t ok, uint32_t a, uint32_t size) {
    if (const uint32_t zs = s.zero_span_addr())
        return load_bytes(s, s.m.op(spv::OpSelect, s.t_u64, {ok, a, zs}), size);
    return s.sel(ok, load_bytes(s, s.guard(ok, a), size), s.c(0));
}

uint32_t checked_u32_unaligned(Mem& s, uint32_t ok, uint32_t a) {
    if (const uint32_t zs = s.zero_span_addr())
        return load_u32_unaligned(s, s.m.op(spv::OpSelect, s.t_u64, {ok, a, zs}));
    return s.sel(ok, load_u32_unaligned(s, s.guard(ok, a)), s.c(0));
}

// n dwords at a0 + 4k (n >= 1) when `fast` says the whole access is in range and a0 is `align`-aligned (every check
// grows with k): loads of up to four words each, straight-line at select(fast, a0 + 16q, safe) (invariant 6; 16 bytes
// is the most read at the safe address, kSafeReadableBytes, and safe is >= 256-byte aligned). Masking by `~(ca - 1)`
// is a no-op under `fast` and exposes the proven alignment directly to the driver. Only when not fast, each word as
// `slow(k)` gives it.
void fast_words_all(Mem& s, uint32_t fast, uint32_t a0, int n, const std::function<void(uint32_t*)>& slow_all,
                    uint32_t* vals, uint32_t align, bool force_disjoint) {
    uint32_t vf[16], vs[16];
    auto emit_fast = [&]() {
        if (s.coherent && !s.x.vulkan_memory_model) {
            if (n >= 2) {
                for (int k = 0; k < n; k++)
                    vf[k] = s.load_psb_relaxed(s.guard(fast, s.add64(a0, 4u * uint32_t(k))));
                s.coherent_barrier(spv::MemSemAcquire);
            } else {
                vf[0] = s.load_psb(s.guard(fast, a0));
            }
        } else {
            for (int q = 0; q * 4 < n; q++) {
                const uint32_t m = uint32_t(std::min(4, n - 4 * q));
                const uint32_t ca = m == 4 ? align : m == 2 ? std::min(align, 8u) : 4u;
                uint32_t aq = s.add64(a0, 16u * uint32_t(q));
                if (ca > 4)
                    aq = s.bin_op(spv::OpBitwiseAnd, aq, s.c64(~uint64_t(ca - 1)), s.t_u64);
                const uint32_t a = s.guard(fast, aq);
                if (m == 1) {
                    vf[4 * q] = s.load_psb(a);
                    continue;
                }
                const uint32_t part = vec_part(m, ca);
                for (uint32_t at = 0; at < m; at += part) {
                    const uint32_t v = load_vec(s, at ? s.add64(a, 4u * at) : a, part, ca);
                    for (uint32_t k = 0; k < part; k++)
                        vf[4 * q + int(at + k)] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, k});
                }
            }
        }
    };
    if (force_disjoint) {
        const uint32_t fast_l = s.m.id(), slow_l = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {fast, fast_l, slow_l});
        s.m.label(fast_l);
        s.x.cur_gen++;
        emit_fast();
        const uint32_t fast_end = s.new_block();
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(slow_l);
        s.x.cur_gen++;
        slow_all(vs);
        const uint32_t slow_end = s.new_block(); // the slow words may have left the block
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        s.x.cur_gen++;
        for (int k = 0; k < n; k++)
            vals[k] = s.m.op(spv::OpPhi, s.t_u32, {vf[k], fast_end, vs[k], slow_end});
        return;
    }
    emit_fast();
    const uint32_t pre = s.new_block(), slow_l = s.m.id(), mg = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {mg, 0});
    s.m.op0(spv::OpBranchConditional, {fast, mg, slow_l});
    s.m.label(slow_l);
    s.x.cur_gen++;
    slow_all(vs);
    const uint32_t slow_end = s.new_block(); // the slow words may have left the block
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(mg);
    s.x.cur_gen++;
    for (int k = 0; k < n; k++)
        vals[k] = s.m.op(spv::OpPhi, s.t_u32, {vf[k], pre, vs[k], slow_end});
}

void fast_words(Mem& s, uint32_t fast, uint32_t a0, int n, const std::function<uint32_t(int)>& slow, uint32_t* vals,
                uint32_t align) {
    fast_words_all(
        s, fast, a0, n,
        [&](uint32_t* vs) {
            for (int k = 0; k < n; k++)
                vs[k] = slow(k);
        },
        vals, align);
}

// The widest single load at a selected address (fast_words: four words) fits the safe address's readable bytes.
static_assert(16 <= host::gfx::kSafeReadableBytes);

// --- Stores: under their branch, never speculated ------------------------------------------------------------------

// Atomically replaces (*ptr & ~mask) | val_masked (bits of val_masked outside mask zero): lanes writing disjoint bytes
// of one word do not race. Shared between PhysicalStorageBuffer and StorageBuffer masked-store helpers.
void emit_atomic_masked_cas(Mem& s, uint32_t ptr, uint32_t mask, uint32_t val_masked) {
    const uint32_t keep = s.m.op(spv::OpNot, s.t_u32, {mask});
    const uint32_t scope = s.c(spv::ScopeDevice);
    // Under VulkanMemoryModel, Device-scope relaxed atomics are already coherent at their own location (matching
    // relaxed MakePointerAvailable on store_psb) without storage-class MakeAvailable/MakeVisible CCTL.IVALL + MEMBAR.
    const uint32_t acq =
        (s.coherent && !s.x.vulkan_memory_model) ? s.c(spv::MemSemAcquire | spv::MemSemUniformMemory) : s.c(0);
    const uint32_t rel =
        (s.coherent && !s.x.vulkan_memory_model) ? s.c(spv::MemSemAcquireRelease | spv::MemSemUniformMemory) : s.c(0);
    const uint32_t init = s.m.op(spv::OpAtomicLoad, s.t_u32, {ptr, scope, acq});
    const uint32_t pre = s.new_block();
    const uint32_t hdr = s.m.id(), body = s.m.id(), cont = s.m.id(), mg = s.m.id(), cur = s.m.id(), prev = s.m.id();
    s.m.op0(spv::OpBranch, {hdr});
    s.m.label(hdr);
    spv::Module::put(s.m.code, spv::OpPhi, {s.t_u32, cur, init, pre, prev, cont});
    s.m.op0(spv::OpLoopMerge, {mg, cont, 0});
    s.m.op0(spv::OpBranch, {body});
    s.m.label(body);
    const uint32_t next = s.bin_op(spv::OpBitwiseOr, s.bin_op(spv::OpBitwiseAnd, cur, keep), val_masked);
    spv::Module::put(s.m.code, spv::OpAtomicCompareExchange, {s.t_u32, prev, ptr, scope, rel, acq, next, cur});
    s.m.op0(spv::OpBranchConditional, {s.eq(prev, cur), mg, cont});
    s.m.label(cont);
    s.m.op0(spv::OpBranch, {hdr});
    s.m.label(mg);
}

void atomic_masked_store(Mem& s, uint32_t al64, uint32_t mask, uint32_t val_masked) {
    const char* name = s.coherent ? "xlat.mem.masked_store_coh" : "xlat.mem.masked_store";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_u64, s.t_u32, s.t_u32}, [&](const uint32_t* a) {
        emit_atomic_masked_cas(s, s.ptr(a[0]), a[1], a[2]);
        return 0u;
    });
    s.call(s.t_void, fn, {al64, mask, val_masked});
}

void ssbo_atomic_masked_store(Mem& s, uint32_t binding_slot, uint32_t var, uint32_t idx, uint32_t mask,
                              uint32_t val_masked) {
    const std::string name = "xlat.mem.ssbo_masked_store_" + std::to_string(binding_slot);
    const uint32_t fn = s.helper(name.c_str(), s.t_void, {s.t_u32, s.t_u32, s.t_u32}, [&](const uint32_t* a) {
        const uint32_t p = s.m.op(spv::OpAccessChain, s.m.t_ptr(spv::StorageBuffer, s.t_u32), {var, s.c(0), a[0]});
        emit_atomic_masked_cas(s, p, a[1], a[2]);
        return 0u;
    });
    s.call(s.t_void, fn, {idx, mask, val_masked});
}

// Four bytes at an address known not 4-aligned.
void store_dword_unaligned(Mem& s, uint32_t a, uint32_t val) {
    const char* name = s.coherent ? "xlat.mem.store_unaligned_coh" : "xlat.mem.store_unaligned";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        if (!s.coherent && s.x.opts.device_storage_8_16bit) {
            const uint32_t t_u8 = s.x.t_u8_type(), p8 = s.x.t_pu8_psb();
            const uint32_t mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            for (uint32_t b = 0; b < 4; b++) {
                const uint32_t bv = b ? s.bin_op(spv::OpShiftRightLogical, p[1], s.c(8 * b)) : p[1];
                const uint32_t ptr = s.m.op(spv::OpConvertUToPtr, p8, {s.add64(p[0], b)});
                s.m.op0(spv::OpStore, {ptr, s.m.op(spv::OpUConvert, t_u8, {bv}), mask, 1});
            }
            return 0u;
        }
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t sh =
            s.bin_op(spv::OpShiftLeftLogical,
                     s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)}), s.c(3));
        const uint32_t rsh = s.bin_op(spv::OpISub, s.c(32), sh);
        atomic_masked_store(s, al, s.bin_op(spv::OpShiftLeftLogical, s.c(~0u), sh),
                            s.bin_op(spv::OpShiftLeftLogical, p[1], sh));
        atomic_masked_store(s, s.add64(al, 4), s.bin_op(spv::OpShiftRightLogical, s.c(~0u), rsh),
                            s.bin_op(spv::OpShiftRightLogical, p[1], rsh));
        return 0u;
    });
    s.call(s.t_void, fn, {a, val});
}

// Four bytes at any address: one store when aligned, byte-masked compare-exchanges when not.
void store_dword_any(Mem& s, uint32_t a, uint32_t val) {
    const char* name = s.coherent ? "xlat.mem.store_dword_coh" : "xlat.mem.store_dword";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        const uint32_t aligned = s.eq(s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64), s.c64(0));
        const uint32_t t_al = s.m.id(), t_un = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {aligned, t_al, t_un});
        s.m.label(t_al);
        s.store_psb(p[0], p[1]);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(t_un);
        store_dword_unaligned(s, p[0], p[1]);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        return 0u;
    });
    s.call(s.t_void, fn, {a, val});
}

// A dword store made only when ok.
void store_dword_checked(Mem& s, uint32_t ok, uint32_t a, uint32_t val) {
    const char* name = s.coherent ? "xlat.mem.store_checked_coh" : "xlat.mem.store_checked";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_bool, s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        const uint32_t then = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {p[0], then, mg});
        s.m.label(then);
        store_dword_any(s, p[1], p[2]);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        return 0u;
    });
    s.call(s.t_void, fn, {ok, a, val});
}

// A 4-byte-aligned dword store made only when ok (avoids dragging in unaligned byte/CAS fallback).
void store_dword_checked_aligned(Mem& s, uint32_t ok, uint32_t a, uint32_t val) {
    const char* name = s.coherent ? "xlat.mem.store_checked_al_coh" : "xlat.mem.store_checked_al";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_bool, s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        const uint32_t then = s.m.id(), mg = s.m.id();
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {p[0], then, mg});
        s.m.label(then);
        s.store_psb(p[1], p[2]);
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        return 0u;
    });
    s.call(s.t_void, fn, {ok, a, val});
}

// The low byte of val at any address.
void store_byte_any(Mem& s, uint32_t a, uint32_t val) {
    if (!s.coherent && s.x.opts.device_storage_8_16bit) {
        const uint32_t p8 = s.m.op(spv::OpConvertUToPtr, s.x.t_pu8_psb(), {a});
        const uint32_t v8 = s.m.op(spv::OpUConvert, s.x.t_u8_type(), {val});
        const uint32_t mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        s.m.op0(spv::OpStore, {p8, v8, mask, 1});
        return;
    }
    const char* name = s.coherent ? "xlat.mem.store_byte_coh" : "xlat.mem.store_byte";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        const uint32_t v8 = s.bin_op(spv::OpBitwiseAnd, p[1], s.c(0xff));
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t sh =
            s.bin_op(spv::OpShiftLeftLogical,
                     s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)}), s.c(3));
        atomic_masked_store(s, al, s.bin_op(spv::OpShiftLeftLogical, s.c(0xff), sh),
                            s.bin_op(spv::OpShiftLeftLogical, v8, sh));
        return 0u;
    });
    s.call(s.t_void, fn, {a, val});
}

// The low 16 bits of val at any address; the next word is written only when the two bytes cross into it.
void store_short_any(Mem& s, uint32_t a, uint32_t val) {
    const char* name = s.coherent ? "xlat.mem.store_short_coh" : "xlat.mem.store_short";
    const uint32_t fn = s.helper(name, s.t_void, {s.t_u64, s.t_u32}, [&](const uint32_t* p) {
        if (!s.coherent && s.x.opts.device_storage_8_16bit) {
            const uint32_t aligned = s.eq(s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(1), s.t_u64), s.c64(0));
            const uint32_t t_al = s.m.id(), t_un = s.m.id(), mg = s.m.id();
            s.m.op0(spv::OpSelectionMerge, {mg, 0});
            s.m.op0(spv::OpBranchConditional, {aligned, t_al, t_un});
            s.m.label(t_al);
            const uint32_t a16 = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~1ull), s.t_u64);
            const uint32_t p16 = s.m.op(spv::OpConvertUToPtr, s.x.t_pu16_psb(), {a16});
            const uint32_t v16 = s.m.op(spv::OpUConvert, s.x.t_u16_type(), {p[1]});
            const uint32_t mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
            s.m.op0(spv::OpStore, {p16, v16, mask, 2});
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(t_un);
            const uint32_t t_u8 = s.x.t_u8_type(), p8 = s.x.t_pu8_psb();
            const uint32_t lo_ptr = s.m.op(spv::OpConvertUToPtr, p8, {p[0]});
            const uint32_t hi_ptr = s.m.op(spv::OpConvertUToPtr, p8, {s.add64(p[0], 1)});
            s.m.op0(spv::OpStore, {lo_ptr, s.m.op(spv::OpUConvert, t_u8, {p[1]}), mask, 1});
            const uint32_t hi_v = s.bin_op(spv::OpShiftRightLogical, p[1], s.c(8));
            s.m.op0(spv::OpStore, {hi_ptr, s.m.op(spv::OpUConvert, t_u8, {hi_v}), mask, 1});
            s.m.op0(spv::OpBranch, {mg});
            s.m.label(mg);
            return 0u;
        }
        const uint32_t v16 = s.bin_op(spv::OpBitwiseAnd, p[1], s.c(0xffff));
        const uint32_t al = s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(~3ull), s.t_u64);
        const uint32_t off = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpBitwiseAnd, p[0], s.c64(3), s.t_u64)});
        const uint32_t t_sp = s.m.id(), t_in = s.m.id(), mg = s.m.id();
        const uint32_t split = s.eq(off, s.c(3));
        s.m.op0(spv::OpSelectionMerge, {mg, 0});
        s.m.op0(spv::OpBranchConditional, {split, t_sp, t_in});
        s.m.label(t_sp);
        atomic_masked_store(s, al, s.c(0xff000000u), s.bin_op(spv::OpShiftLeftLogical, v16, s.c(24)));
        atomic_masked_store(s, s.add64(al, 4), s.c(0x000000ffu), s.bin_op(spv::OpShiftRightLogical, v16, s.c(8)));
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(t_in);
        const uint32_t sh = s.bin_op(spv::OpShiftLeftLogical, off, s.c(3));
        atomic_masked_store(s, al, s.bin_op(spv::OpShiftLeftLogical, s.c(0xffff), sh),
                            s.bin_op(spv::OpShiftLeftLogical, v16, sh));
        s.m.op0(spv::OpBranch, {mg});
        s.m.label(mg);
        return 0u;
    });
    s.call(s.t_void, fn, {a, val});
}

// RDNA2 float32 atomic min/max on bit patterns (denormals flushed to signed zero, +0 > -0, a signalling NaN returns
// that NaN quieted, one quiet NaN returns the other operand, two quiet NaNs leave memory as it was).
uint32_t atomic_fminmax_bits(Mem& s, uint32_t raw_a, uint32_t raw_b, bool want_max) {
    auto flush = [&](uint32_t v) {
        return s.sel(s.eq(s.bin_op(spv::OpBitwiseAnd, v, s.c(0x7f800000)), s.c(0)),
                     s.bin_op(spv::OpBitwiseAnd, v, s.c(0x80000000u)), v);
    };
    auto ord_u = [&](uint32_t v) {
        const uint32_t neg = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, v, s.c(0x80000000u)), s.c(0));
        return s.sel(neg, s.m.op(spv::OpNot, s.t_u32, {v}), s.bin_op(spv::OpBitwiseOr, v, s.c(0x80000000u)));
    };
    const uint32_t a = flush(raw_a), b = flush(raw_b);
    uint32_t r = s.sel(s.cmp(want_max ? spv::OpUGreaterThanEqual : spv::OpULessThanEqual, ord_u(a), ord_u(b)), a, b);
    const uint32_t nan_a = s.cmp(spv::OpUGreaterThan, s.bin_op(spv::OpBitwiseAnd, a, s.c(0x7fffffff)), s.c(0x7f800000));
    const uint32_t nan_b = s.cmp(spv::OpUGreaterThan, s.bin_op(spv::OpBitwiseAnd, b, s.c(0x7fffffff)), s.c(0x7f800000));
    const uint32_t q_a = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, a, s.c(0x400000)), s.c(0));
    const uint32_t q_b = s.cmp(spv::OpINotEqual, s.bin_op(spv::OpBitwiseAnd, b, s.c(0x400000)), s.c(0));
    r = s.sel(s.land(nan_a, q_a), b, r);
    r = s.sel(s.land(nan_b, q_b), a, r);
    r = s.sel(s.land(nan_b, s.lnot(q_b)), s.bin_op(spv::OpBitwiseOr, b, s.c(0x400000)), r);
    r = s.sel(s.land(nan_a, s.lnot(q_a)), s.bin_op(spv::OpBitwiseOr, a, s.c(0x400000)), r);
    return r;
}

// --- Per-operation lowerings ---------------------------------------------------------------------------------------

void set_results(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, const uint32_t* vals) {
    ctx.set_tuple(id, std::vector<uint32_t>(vals, vals + ins.nresults));
}

// s_load_dword*: no range (the console reads whatever is there). Bits 47:0 of base + offset, sign-extended, the low
// two bits dropped; the words read four at a time.
// n dwords at a 4-aligned address, four at a time (no range: a scalar load reads whatever is there). When `on` is
// non-zero (per-lane SLoad from a collapsed waterfall), each 4-word chunk is guarded straight-line with `safe()` so
// inactive lanes never dereference uninitialized offsets, never read past `safe() + kSafeReadableBytes`, and return 0.
uint32_t load_vec(Mem& s, uint32_t a, uint32_t w, uint32_t ca) {
    const uint32_t tv = s.m.t_vec(s.t_u32, w), pv = (s.x.t_pu32_psb(), s.m.t_ptr(spv::PhysicalStorageBuffer, tv));
    if (!s.coherent && s.read_only) {
        // NVuc's vector-load scalarizer drops NonWritable when splitting an under-aligned vector load (e.g. Aligned 4
        // v4uint -> 4x LDG.E.STRONG.SM on MeshEXT). Split under-aligned read-only vector loads into naturally aligned
        // NonWritable chunks so every load keeps LDG.E.CONSTANT (with zero extra SASS instructions).
        if (w == 4u && ca < 16u) {
            if (ca >= 8u) {
                const uint32_t lo = load_vec(s, a, 2u, 8u);
                const uint32_t hi = load_vec(s, s.add64(a, 8u), 2u, 8u);
                return s.m.op(spv::OpCompositeConstruct, tv,
                              {s.m.op(spv::OpCompositeExtract, s.t_u32, {lo, 0}),
                               s.m.op(spv::OpCompositeExtract, s.t_u32, {lo, 1}),
                               s.m.op(spv::OpCompositeExtract, s.t_u32, {hi, 0}),
                               s.m.op(spv::OpCompositeExtract, s.t_u32, {hi, 1})});
            }
            uint32_t ws[4];
            for (uint32_t k = 0; k < 4u; k++)
                ws[k] = s.load_psb(s.add64(a, 4u * k));
            return s.m.op(spv::OpCompositeConstruct, tv, ws, 4u);
        }
        if ((w == 2u && ca < 8u) || w == 3u) {
            uint32_t ws[3];
            for (uint32_t k = 0; k < w; k++)
                ws[k] = s.load_psb(s.add64(a, 4u * k));
            return s.m.op(spv::OpCompositeConstruct, tv, ws, w);
        }
        const uint32_t p = s.ptr_ro(a, tv, pv);
        const uint32_t mask = spv::MemAligned | (s.x.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
        return s.m.op(spv::OpLoad, tv, {p, mask, ca});
    }
    if (s.x.vulkan_memory_model) {
        if (s.coherent)
            return s.m.op(spv::OpLoad, tv,
                          {s.m.op(spv::OpConvertUToPtr, pv, {a}),
                           spv::MemAligned | spv::MemMakePointerVisible | spv::MemNonPrivatePointer, ca,
                           s.c(spv::ScopeDevice)});
        return s.m.op(spv::OpLoad, tv,
                      {s.m.op(spv::OpConvertUToPtr, pv, {a}), spv::MemAligned | spv::MemNonPrivatePointer, ca});
    }
    return s.m.op(spv::OpLoad, tv, {s.m.op(spv::OpConvertUToPtr, pv, {a}), spv::MemAligned, ca});
}

void load_words(Mem& s, uint32_t addr, int n, uint32_t* vals, uint32_t on, uint32_t align) {
    if (s.coherent && !s.x.vulkan_memory_model) {
        if (n >= 2) {
            for (int q = 0; q < n; q++) {
                const uint32_t raw_a = s.add64(addr, 4u * uint32_t(q));
                const uint32_t v = s.load_psb_relaxed(on ? s.guard(on, raw_a) : raw_a);
                vals[q] = on ? s.sel(on, v, s.c(0)) : v;
            }
            s.coherent_barrier(spv::MemSemAcquire);
        } else {
            const uint32_t v = s.load_psb(on ? s.guard(on, addr) : addr);
            vals[0] = on ? s.sel(on, v, s.c(0)) : v;
        }
        return;
    }
    const uint32_t zs = on ? s.zero_span_addr() : 0u;
    for (int q = 0; q < n; q += 4) {
        const uint32_t w = uint32_t(std::min(4, n - q));
        const uint32_t raw_a = s.add64(addr, 4u * uint32_t(q));
        const uint32_t a = on ? (zs ? s.m.op(spv::OpSelect, s.t_u64, {on, raw_a, zs}) : s.guard(on, raw_a)) : raw_a;
        if (w == 1) {
            const uint32_t v = s.load_psb(a);
            vals[q] = (on && !zs) ? s.sel(on, v, s.c(0)) : v;
            continue;
        }
        if (w == 3 && align >= 8u) {
            const uint32_t v2 = load_vec(s, a, 2, 8u);
            for (uint32_t k = 0; k < 2; k++) {
                const uint32_t ek = s.m.op(spv::OpCompositeExtract, s.t_u32, {v2, k});
                vals[q + k] = (on && !zs) ? s.sel(on, ek, s.c(0)) : ek;
            }
            const uint32_t v3 = s.load_psb(s.add64(a, 8u));
            vals[q + 2] = (on && !zs) ? s.sel(on, v3, s.c(0)) : v3;
            continue;
        }
        // a later chunk of four starts a multiple of 16 on: it is as aligned as the first
        const uint32_t ca = w == 4 ? align : w == 2 ? std::min(align, 8u) : 4u;
        const uint32_t part = vec_part(w, ca);
        for (uint32_t at = 0; at < w; at += part) {
            const uint32_t v = load_vec(s, at ? s.add64(a, 4u * at) : a, part, ca);
            for (uint32_t k = 0; k < part; k++) {
                const uint32_t ek = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, k});
                vals[q + at + k] = (on && !zs) ? s.sel(on, ek, s.c(0)) : ek;
            }
        }
    }
}

// Uniform block b of design 5.12 (set 2, binding b): an array of dwords as long as the program reads it, (P & 63)
// included; its extent goes into the description.

} // namespace xlat::ir::mem
