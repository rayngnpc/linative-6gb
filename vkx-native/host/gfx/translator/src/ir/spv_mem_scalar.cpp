// Scalar memory (SLoad, UboLoad, SBufferLoad) and V# descriptor precomputation for spv_mem.
#include "ir_eval.h"
#include "ir_pred.h"
#include "pass_origins.h"
#include "spv_mem_impl.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::mem {

uint32_t Mem::zero_span_addr() {
    if (coherent)
        return 0;
    if (const auto it = x.writer_cache.find("shell.push_zero_span_member"); it != x.writer_cache.end())
        return x.push_member(it->second, t_u64);
    return 0;
}

// --- Descriptor unpack & metadata reuse across adjacent / sibling buffer accesses ---------------------------------

uint32_t desc_base(Mem& s, uint32_t w0, uint32_t w1) {
    return s.given_base ? s.given_base : s.x.addr48_sign_ext(w0, w1);
}

// Canonical descriptor word key for a specific sub-word of an SLoad or UboLoad, matching desc_word_key(ir, Extract).
std::string load_word_key(const IrModule& ir, ValueId load_id, uint32_t sub) {
    if (!ir.compute_shell && load_id && load_id < ir.insts.size()) {
        const IrInst& u = ir.as_lifted(load_id);
        if (u.op == Op::UboLoad) {
            const uint32_t blk = uint32_t(u.imm >> 32);
            const uint32_t off = uint32_t(u.imm);
            if (blk < kUniformBlockCount) {
                const uint32_t word_off = off + 4u * sub;
                if (blk == 3)
                    return "rw:" + root_word_key({RootWord::Ubo, blk, 0, word_off});
                const ValueId base = canon_copy(ir, u.args[0]);
                if (base && base < ir.insts.size()) {
                    const IrInst& b = ir.insts[base];
                    if (b.op == Op::Entry && entry_kind(b.imm) == EntryKind::RootArg)
                        return "rw:" + root_word_key({RootWord::Ubo, blk, base, word_off});
                    uint32_t bc = 0;
                    if (ir.is_const32(base, bc))
                        return "rw:" + root_word_key({RootWord::Ubo, blk, 0, (bc & 63u) + word_off});
                }
            }
        }
    }
    return "e" + std::to_string(load_id) + "." + std::to_string(sub);
}

// A descriptor's limit, count * stride in 64 bits, as two words and whether the high one is not zero. The stride is
// `eff_stride` where it is known (0 already counted as 1; a stride of 1 makes the limit the count itself), else bits
// 29:16 of word 1.
DescLimit desc_limit(Mem& s, uint32_t w1, uint32_t w2, bool stride_known, uint32_t eff_stride) {
    if (stride_known && eff_stride == 1u)
        return {w2, s.c(0), s.x.cbool(false)};
    const uint32_t by = stride_known ? s.c(eff_stride) : [&]() {
        const uint32_t stride =
            s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w1, s.c(16)), s.c(0x3fff));
        return s.sel(s.eq(stride, s.c(0)), s.c(1), stride);
    }();
    const uint32_t pair = s.m.intern(spv::OpTypeStruct, {s.t_u32, s.t_u32});
    const uint32_t limit = s.m.op(OpUMulExtended, pair, {w2, by});
    DescLimit l;
    l.lo = s.m.op(spv::OpCompositeExtract, s.t_u32, {limit, 0});
    l.hi = s.m.op(spv::OpCompositeExtract, s.t_u32, {limit, 1});
    l.hi_nz = s.cmp(spv::OpINotEqual, l.hi, s.c(0));
    return l;
}

// --- Loads: straight-line, at addresses already in range or safe ---------------------------------------------------

// `size` bytes (1, 2, or 4 and more: four) at any byte address `a`, as the interpreter's read_unaligned: the aligned
// word holding `a`, and the next one only when the bytes cross into it; else the first is read again (its address
// selected, no branch: a + 4 can be past the buffer). size 0 gives 0.

uint32_t block_var(Mem& s, uint32_t b) {
    static_assert(kUniformBlockCount == 4);
    const char* names[kUniformBlockCount] = {"xlat.mem.block0", "xlat.mem.block1", "xlat.mem.block2",
                                             "xlat.mem.block3"};
    const std::vector<uint32_t> key = Mem::encode(names[b]);
    if (const uint32_t v = s.find_named(key))
        return v;
    const uint32_t arr = s.m.id(), st = s.m.id();
    const uint32_t t_v4 = s.m.t_vec(s.t_u32, 4);
    const uint32_t n_vecs = std::max(1u, (s.ir.block_bytes[b] + 63u + 15u) / 16u);
    spv::Module::put(s.m.globals, spv::OpTypeArray, {arr, t_v4, s.c(n_vecs)});
    s.m.decorate(arr, spv::DecArrayStride, {16});
    spv::Module::put(s.m.globals, spv::OpTypeStruct, {st, arr});
    s.m.decorate(st, spv::DecBlock);
    s.m.member_decorate(st, 0, spv::DecOffset, {0});
    s.m.member_decorate(st, 0, spv::DecNonWritable);
    const uint32_t v = s.m.variable(s.m.t_ptr(spv::Uniform, st), spv::Uniform);
    s.m.decorate(v, spv::DecDescriptorSet, {kUniformBlockSet});
    s.m.decorate(v, spv::DecBinding, {b});
    s.x.interface.push_back(v);
    s.put_name(v, key);
    s.x.desc.block_bytes[b] = s.ir.block_bytes[b];
    return v;
}

// The pieces of a scalar load past its address, for its Low form too (spv_serialize.cpp). `own`: the program's own
// words, where a looked-up address may be one of them (it then reads the words, or the console's filler after
// them, never the range table's miss); a table without a variable where it cannot.
static uint32_t scalar_in_code(Mem& s, uint32_t a, const CodeTable& own) {
    const uint32_t rel = s.bin_op(spv::OpISub, a, s.c64(kPcBase + uint64_t(own.base_word) * 4u), s.t_u64);
    return s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(own.words + s.ir.code_end_words) * 4u));
}
// Whether the load reads memory at `game`: under its exec (`on`, 0: always), and not where the address is the
// program's own.
uint32_t scalar_live(Mem& s, uint32_t on, uint32_t game, const CodeTable& own) {
    return on ? (own.var ? s.land(on, s.lnot(scalar_in_code(s, game, own))) : on)
              : (own.var ? s.lnot(scalar_in_code(s, game, own)) : s.x.cbool(true));
}
// The `n` dwords at device address `addr` (game address `game`), each the program's own word where its address is.
void scalar_load_words(Mem& s, uint32_t addr, uint32_t game, uint32_t on, int n, const CodeTable& own, uint32_t* vals,
                       uint32_t align, uint32_t used) {
    const uint32_t eff_al = align >= 16u ? 16u : (align >= 8u ? 8u : 4u);
    auto emit_chunk = [&](int q, uint32_t* out) {
        const int m = std::min(4, n - 4 * q);
        const uint32_t full = (1u << m) - 1u;
        const uint32_t mask = (used >> (4 * q)) & full;
        if (!mask) {
            std::fill_n(out, m, s.c(0));
            return;
        }
        const uint32_t aq = s.add64(addr, 16u * uint32_t(q));
        if (mask != full && std::has_single_bit(mask)) {
            std::fill_n(out, m, s.c(0));
            const uint32_t w = std::countr_zero(mask);
            load_words(s, s.add64(aq, 4u * w), 1, out + w, on, 4u);
            return;
        }
        if (m == 4 && (mask == 3u || mask == 12u)) {
            std::fill_n(out, m, s.c(0));
            const int off = (mask == 12u) ? 2 : 0;
            load_words(s, s.add64(aq, 4u * uint32_t(off)), 2, out + off, on, std::min(eff_al, 8u));
            return;
        }
        load_words(s, aq, m, out, on, words_align(s, m, eff_al));
    };
    if (!own.var) {
        for (int q = 0; q * 4 < n; q++)
            emit_chunk(q, vals + 4 * q);
        return;
    }
    uint32_t mem[16];
    for (int q = 0; q * 4 < n; q++)
        emit_chunk(q, mem + 4 * q);
    for (int k = 0; k < n; k++) {
        if (!((used >> k) & 1u)) {
            vals[k] = s.c(0);
            continue;
        }
        const uint32_t ak = s.add64(game, 4u * uint32_t(k));
        vals[k] = s.sel(scalar_in_code(s, ak, own), load_code(s, own, ak), mem[k]);
    }
}
// The `n` words at `at`, an address the origin pass proved to lie in the program's own words; zero in a module
// that has none to read.
void scalar_code_words(Mem& s, uint32_t at, int n, uint32_t* vals) {
    const CodeTable t = s.ir.code_words ? code_table(s) : CodeTable{};
    for (int k = 0; k < n; k++)
        vals[k] = t.var ? load_code(s, t, s.add64(at, 4u * uint32_t(k))) : s.c(0);
}

// UboLoad (design 5.12, rewritten from an SLoad by the origin pass): table argument `imm >> 32` (0..2) read from its
// uniform block at word ((P & 63) + offset) / 4, or the sampler heap's fixed slots (block 3) at offset / 4; the block
// is declared as long as the program reads it (block_bytes) at set 2, binding = block. The compute test shell has no
// blocks: there the same words are read where the block is bound, the heap's base + P + offset.
bool lower_ubo_load(Mem& s, ValueId id, const IrInst& ins) {
    const int n = ins.sub;
    const uint32_t blk = uint32_t(ins.imm >> 32), off = uint32_t(ins.imm);
    const uint32_t p = s.x.val(ins.args[0]);
    uint32_t vals[16];
    if (s.ir.compute_shell || blk > 3) {
        if (blk > 3)
            return s.x.fail(Reason::unsupported_form, ins, "a uniform block past the four of design 5.12");
        const uint32_t base = s.bin_op(spv::OpIAdd, blk == 3 ? s.x.smp_base() : s.x.res_base(), s.u64(p), s.t_u64);
        load_words(s, s.bin_op(spv::OpBitwiseAnd, s.add64(base, off), s.c64(~3ull), s.t_u64), n, vals);
        set_results(s.x, id, ins, vals);
        return true;
    }
    block_load_words(s, blk, off, p, n, vals, sbuf_used_words(s, id));
    set_results(s.x, id, ins, vals);
    return true;
}

// The `n` words of uniform block `blk` from byte `off` on, plus the low six bits of the root argument `p` for the
// three table blocks (the tables are bound from the 64 bytes their argument points into).
void block_load_words(Mem& s, uint32_t blk, uint32_t off, uint32_t p, int n, uint32_t* vals, uint32_t used) {
    const uint32_t var = block_var(s, blk);
    const uint32_t live_mask = used & ((1u << n) - 1u);
    if (!live_mask) {
        std::fill_n(vals, n, s.c(0));
        return;
    }
    const uint32_t t_v4 = s.m.t_vec(s.t_u32, 4);
    const uint32_t p_v4 = s.m.t_ptr(spv::Uniform, t_v4);
    const uint32_t p_u32 = s.m.t_ptr(spv::Uniform, s.t_u32);
    // Descriptor table pointers in the resource heap are 32B-aligned, so (P & 63) is 0 or 32 (multiple of 16B).
    const uint32_t base_v4 =
        (blk == 3 || !p) ? 0u : s.bin_op(spv::OpShiftRightLogical, s.bin_op(spv::OpBitwiseAnd, p, s.c(63)), s.c(4));
    const uint32_t w0_idx = off >> 2;
    std::fill_n(vals, n, s.c(0));
    for (int k = 0; k < n;) {
        if (!((live_mask >> k) & 1u)) {
            k++;
            continue;
        }
        const uint32_t v4_off = (w0_idx + uint32_t(k)) >> 2;
        int end = k + 1;
        int live_cnt = 1;
        while (end < n && ((w0_idx + uint32_t(end)) >> 2) == v4_off) {
            if ((live_mask >> end) & 1u)
                live_cnt++;
            end++;
        }
        const uint32_t v4_idx =
            base_v4 ? (v4_off ? s.bin_op(spv::OpIAdd, base_v4, s.c(v4_off)) : base_v4) : s.c(v4_off);
        if (live_cnt >= 3) {
            const uint32_t v = s.m.op(spv::OpLoad, t_v4, {s.m.op(spv::OpAccessChain, p_v4, {var, s.c(0), v4_idx})});
            for (int j = k; j < end; j++)
                if ((live_mask >> j) & 1u)
                    vals[j] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, (w0_idx + uint32_t(j)) & 3u});
        } else {
            for (int j = k; j < end; j++) {
                if (!((live_mask >> j) & 1u))
                    continue;
                const uint32_t comp = (w0_idx + uint32_t(j)) & 3u;
                vals[j] =
                    s.m.op(spv::OpLoad, s.t_u32, {s.m.op(spv::OpAccessChain, p_u32, {var, s.c(0), v4_idx, s.c(comp)})});
            }
        }
        k = end;
    }
}

// Out-of-line slow fallback for guarded constant-offset s_buffer_load_dword* (n >= 2): handles partial reads, OOB
// words, and misaligned descriptors identically to the inline per-word path.
static uint32_t sbuf_slow_chunk(Mem& s, int chunk_n, bool dont_inline = false) {
    const std::string name = std::string(chunk_n == 1   ? "xlat.mem.sbuf_slow_1"
                                         : chunk_n == 2 ? "xlat.mem.sbuf_slow_2"
                                         : chunk_n == 3 ? "xlat.mem.sbuf_slow_3"
                                                        : "xlat.mem.sbuf_slow_4") +
                             (s.need_ro_helper_suffix() ? "_ro" : "");
    const uint32_t ret_ty = chunk_n == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(chunk_n));
    return s.helper(
        name.c_str(), ret_ty, {s.t_u64, s.t_u32, s.t_u32, s.t_u32},
        [&](const uint32_t* p) {
            const uint32_t base = p[0], w1 = p[1], w2 = p[2], off_c = p[3];
            const uint32_t stride =
                s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w1, s.c(16)), s.c(0x3fff));
            const uint32_t pair = s.m.intern(spv::OpTypeStruct, {s.t_u32, s.t_u32});
            const uint32_t limit = s.m.op(OpUMulExtended, pair, {w2, s.sel(s.eq(stride, s.c(0)), s.c(1), stride)});
            const uint32_t lim_lo = s.m.op(spv::OpCompositeExtract, s.t_u32, {limit, 0});
            const uint32_t lim_hi_nz =
                s.cmp(spv::OpINotEqual, s.m.op(spv::OpCompositeExtract, s.t_u32, {limit, 1}), s.c(0));
            const uint32_t addr0 = s.bin_op(spv::OpIAdd, base, s.u64(off_c), s.t_u64);
            uint32_t out[4];
            for (int k = 0; k < chunk_n; k++) {
                // Caller guarantees off_c + 4*chunk_n <= 0xffffffff, so 32-bit addition cannot wrap.
                const uint32_t end32 = s.bin_op(spv::OpIAdd, off_c, s.c(4u * uint32_t(k) + 4u));
                const uint32_t ok = s.lor(lim_hi_nz, s.cmp(spv::OpULessThanEqual, end32, lim_lo));
                const uint32_t ak = s.add64(addr0, 4u * uint32_t(k));
                out[k] = s.load_guarded_u32(ok, ak);
            }
            if (chunk_n == 1)
                return out[0];
            return s.m.op(spv::OpCompositeConstruct, ret_ty, out, size_t(chunk_n));
        },
        dont_inline ? spv::FnCtrlDontInline : spv::FnCtrlNone);
}

// Per-m-word slow chunk (m = 1..4) taking precomputed (lim_lo, lim_hi_nz) so OpUMulExtended is computed once and
// CSE'd across loads from the same V# instead of duplicated per cold slow block.
static uint32_t sbuf_slow_lim_chunk(Mem& s, int chunk_n, bool dont_inline = false) {
    const std::string name = std::string(chunk_n == 1   ? "xlat.mem.sbuf_slow_lim_1"
                                         : chunk_n == 2 ? "xlat.mem.sbuf_slow_lim_2"
                                         : chunk_n == 3 ? "xlat.mem.sbuf_slow_lim_3"
                                                        : "xlat.mem.sbuf_slow_lim_4") +
                             (s.need_ro_helper_suffix() ? "_ro" : "");
    const uint32_t ret_ty = chunk_n == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(chunk_n));
    return s.helper(
        name.c_str(), ret_ty, {s.t_u64, s.t_u32, s.t_bool, s.t_u32},
        [&](const uint32_t* p) {
            const uint32_t addr0 = p[0], lim_lo = p[1], lim_hi_nz = p[2], off_c = p[3];
            uint32_t out[4];
            for (int k = 0; k < chunk_n; k++) {
                const uint32_t end32 = s.bin_op(spv::OpIAdd, off_c, s.c(4u * uint32_t(k) + 4u));
                const uint32_t ok = s.lor(lim_hi_nz, s.cmp(spv::OpULessThanEqual, end32, lim_lo));
                out[k] = s.load_guarded_u32(ok, s.add64(addr0, 4u * uint32_t(k)));
            }
            if (chunk_n == 1)
                return out[0];
            return s.m.op(spv::OpCompositeConstruct, ret_ty, out, size_t(chunk_n));
        },
        dont_inline ? spv::FnCtrlDontInline : spv::FnCtrlNone);
}

// A tuple is observable through Extract (specific words) or any direct tuple consumer such as LowMerge/Phi (all words).
// Keep this map once per emitted module so narrowing a read does not rescan the function for each descriptor.
uint32_t sbuf_used_words(Mem& s, ValueId id) {
    auto& used = s.x.writer_vec_cache["mem.sbuf_used_words"];
    if (used.empty()) {
        used.resize(s.ir.insts.size());
        auto mark_all = [&](ValueId v) {
            if (v && v < used.size() && s.ir.insts[v].ty == Ty::Tuple)
                used[v] = ~0u;
        };
        for (const IrInst& inst : s.ir.insts) {
            if (inst.flags & IF_Dead)
                continue;
            if (inst.op == Op::Extract) {
                if (inst.sub < 16 && inst.args[0] < used.size())
                    used[inst.args[0]] |= 1u << inst.sub;
                continue;
            }
            for (ValueId a : inst.args)
                mark_all(a);
            for (ValueId a : inst.extra)
                mark_all(a);
        }
    }
    return used[id];
}

// A scalar-buffer load the host's facts hold in place (desc_plan.h, SbufStatics::direct_fact_fast): its `n` dwords at
// `addr0`, nothing tested. The descriptor's base is a multiple of `eff_align` and the load is `off_c` bytes past
// it, which says which runs of dwords one wide aligned load may read; `used` says which dwords are read at all
// (the others are 0, and no load is made for them).
void sbuf_direct_words(Mem& s, uint32_t used, uint32_t addr0, int n, uint32_t eff_align, uint32_t off_c,
                       uint32_t* vals) {
    auto emit_direct = [&](uint32_t aq, uint32_t cnt, uint32_t ca, int dst) {
        const uint32_t full = (1u << cnt) - 1u;
        const uint32_t mask = (used >> dst) & full;
        if (mask != full) {
            // Cover the live components with the smallest aligned subvector of this load.
            std::fill_n(vals + dst, cnt, s.c(0));
            if (!mask)
                return;
            if (std::has_single_bit(mask)) {
                const uint32_t word = std::countr_zero(mask);
                vals[dst + word] = s.load_psb(s.add64(aq, 4u * word));
                return;
            }
            if (cnt == 4 && (mask == 3 || mask == 12)) {
                if (mask == 12) {
                    aq = s.add64(aq, 8);
                    dst += 2;
                }
                cnt = 2;
                ca = std::min(ca, 8u);
            }
        }
        if (cnt == 1) {
            vals[dst] = s.load_psb(aq);
            return;
        }
        const uint32_t v = load_vec(s, aq, cnt, ca);
        for (uint32_t k = 0; k < cnt; k++)
            vals[dst + int(k)] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, k});
    };
    for (int q = 0; q * 4 < n; q++) {
        const uint32_t m = uint32_t(std::min(4, n - 4 * q));
        const uint32_t off_q = off_c + 16u * uint32_t(q);
        const uint32_t aq = s.add64(addr0, 16u * uint32_t(q));
        if (m == 4 && eff_align >= 16u && (off_q & 15u) == 0u) {
            emit_direct(aq, 4, 16, 4 * q);
        } else if (m == 4 && eff_align >= 8u && (off_q & 7u) == 0u) {
            emit_direct(aq, 2, 8, 4 * q);
            emit_direct(s.add64(aq, 8), 2, 8, 4 * q + 2);
        } else if (m == 2 && eff_align >= 8u && (off_q & 7u) == 0u) {
            emit_direct(aq, 2, 8, 4 * q);
        } else if (has_interior_pair(s.x.opts.aligned_wide_loads, m, eff_align, off_q)) {
            emit_direct(aq, 1, 4, 4 * q);
            emit_direct(s.add64(aq, 4), 2, 8, 4 * q + 1);
            if (m == 4)
                emit_direct(s.add64(aq, 12), 1, 4, 4 * q + 3);
        } else {
            emit_direct(aq, m, 4, 4 * q);
        }
    }
}

// A scalar-buffer load under its descriptor's entry guard (desc_plan.h, SbufGuard): `n` dwords at `off_c` past
// `base`. Where the guard holds they are read in place through the wide aligned forms its alignment allows; where
// only its dword tier holds, in place with dword-aligned loads; else through the slow function, which tests each
// dword against the limit it computes from words 1 and 2.
void sbuf_guarded_words(Mem& s, uint32_t base, uint32_t w1, uint32_t w2, uint32_t off_c, int n, const EntrySbufGuard& g,
                        uint32_t* vals, uint32_t used) {
    const uint32_t live = used & ((1u << n) - 1u);
    if (!live) {
        std::fill_n(vals, n, s.c(0));
        return;
    }
    uint32_t vf[16], vs[16];
    auto load_vec = [&](uint32_t aq, uint32_t m, uint32_t ca, int dst, bool guard_addr) {
        const uint32_t full = (1u << m) - 1u;
        const uint32_t cmask = (live >> dst) & full;
        if (cmask != full) {
            std::fill_n(vf + dst, m, s.c(0));
            if (!cmask)
                return;
            if (std::has_single_bit(cmask)) {
                const uint32_t word = std::countr_zero(cmask);
                const uint32_t wa = s.add64(aq, 4u * word);
                vf[dst + int(word)] = s.load_psb(guard_addr ? s.guard(g.ok, wa) : wa);
                return;
            }
            if (m == 4 && (cmask == 3u || cmask == 12u)) {
                if (cmask == 12u) {
                    aq = s.add64(aq, 8);
                    dst += 2;
                }
                m = 2;
                ca = std::min(ca, 8u);
            }
        }
        if (ca > 4)
            aq = s.bin_op(spv::OpBitwiseAnd, aq, s.c64(~uint64_t(ca - 1)), s.t_u64);
        const uint32_t a = guard_addr ? s.guard(g.ok, aq) : aq;
        if (m == 1) {
            vf[dst] = s.load_psb(a);
            return;
        }
        const uint32_t v = mem::load_vec(s, a, m, ca);
        for (uint32_t k = 0; k < m; k++)
            vf[dst + int(k)] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, k});
    };
    auto chunk_live = [&](int q, uint32_t m) { return ((live >> (4 * q)) & ((1u << m) - 1u)) != 0u; };
    auto emit_fast = [&](uint32_t a0, bool guard_addr) {
        for (int q = 0; q * 4 < n; q++) {
            const uint32_t m = uint32_t(std::min(4, n - 4 * q));
            if (!chunk_live(q, m)) {
                std::fill_n(vf + 4 * q, m, s.c(0));
                continue;
            }
            const uint32_t off_q = off_c + 16u * uint32_t(q);
            const uint32_t aq = s.add64(a0, 16u * uint32_t(q));
            if (m == 4 && g.align >= 16u && (off_q & 15u) == 0) {
                load_vec(aq, 4, 16, 4 * q, guard_addr);
            } else if (m == 4 && g.align >= 8u && (off_q & 7u) == 0) {
                load_vec(aq, 2, 8, 4 * q, guard_addr);
                load_vec(s.add64(aq, 8), 2, 8, 4 * q + 2, guard_addr);
            } else if (m == 2 && g.align >= 8u && (off_q & 7u) == 0) {
                load_vec(aq, 2, 8, 4 * q, guard_addr);
            } else if (has_interior_pair(s.x.opts.aligned_wide_loads, m, g.align, off_q)) {
                load_vec(aq, 1, 4, 4 * q, guard_addr);
                load_vec(s.add64(aq, 4), 2, 8, 4 * q + 1, guard_addr);
                if (m == 4)
                    load_vec(s.add64(aq, 12), 1, 4, 4 * q + 3, guard_addr);
            } else {
                load_vec(aq, m, 4, 4 * q, guard_addr);
            }
        }
    };
    const uint32_t fast_l = s.m.id();
    const uint32_t slow_l = s.m.id(), mg = s.m.id();
    s.m.op0(spv::OpSelectionMerge, {mg, 0});
    s.m.op0(spv::OpBranchConditional, {g.ok, fast_l, slow_l});
    s.m.label(fast_l);
    s.x.cur_gen++;
    const uint32_t fast_a0 = s.add64(base, off_c);
    emit_fast(fast_a0, false);
    const uint32_t fast_src = fast_l;
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(slow_l);
    s.x.cur_gen++;
    const bool cold_all = geom_cold_slow_opt(s, true);
    for (int q = 0; q * 4 < n; q++) {
        const int m = std::min(4, n - 4 * q);
        const uint32_t cmask = (live >> (4 * q)) & ((1u << m) - 1u);
        if (!cmask) {
            std::fill_n(vs + 4 * q, m, s.c(0));
            continue;
        }
        std::fill_n(vs + 4 * q, m, s.c(0));
        const int first_w = int(std::countr_zero(cmask));
        const int span_m = (32 - int(std::countl_zero(cmask))) - first_w;
        const uint32_t fn = sbuf_slow_chunk(s, span_m, cold_all);
        const uint32_t ret_ty = span_m == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(span_m));
        const uint32_t r = s.call(ret_ty, fn, {base, w1, w2, s.c(off_c + 16u * uint32_t(q) + 4u * uint32_t(first_w))});
        if (span_m == 1)
            vs[4 * q + first_w] = r;
        else
            for (int k = 0; k < span_m; k++)
                vs[4 * q + first_w + k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {r, uint32_t(k)});
    }
    const uint32_t other = slow_l;
    s.m.op0(spv::OpBranch, {mg});
    s.m.label(mg);
    s.x.cur_gen++;
    for (int k = 0; k < n; k++)
        vals[k] = ((live >> k) & 1u) ? s.m.op(spv::OpPhi, s.t_u32, {vf[k], fast_src, vs[k], other}) : s.c(0);
}
// A scalar-buffer load that tests its offset against its descriptor's limit (desc_plan.h, SbufUse::decode), past
// the decisions: each of its `n` dwords is read where its end is within the limit, and is 0 past it. Read in place
// as one aligned run where the whole load is within and the address is a multiple of 4, else dword by dword.
void sbuf_limit_words(Mem& s, const SbufLimit& L, uint32_t* vals, uint32_t used) {
    const int n = L.n;
    if (!(used & ((1u << n) - 1u))) {
        std::fill_n(vals, n, s.c(0));
        return;
    }
    const bool fact_extent_covers = L.fact_extent_covers, limit_const = L.limit_const, off_is_const = L.off_is_const;
    const bool lim_hi_known_zero = L.lim_hi_known_zero, w0_aligned4 = L.w0_aligned4;
    const uint32_t off_c = L.off_c, off_umax = L.off_umax, w0 = L.w0, base48 = L.base48;
    const uint32_t lim_lo = L.lim_lo, lim_hi = L.lim_hi, lim_hi_nz = L.lim_hi_nz, cached_al4 = L.al4;
    const uint64_t limit64_val = L.limit64;
    auto within_const = [&](uint32_t bytes) -> int8_t {
        if (fact_extent_covers && bytes <= 4u * uint32_t(n))
            return 1;
        if (limit_const) {
            if (off_is_const)
                return (uint64_t(off_c) + bytes <= limit64_val) ? 1 : 0;
            if (uint64_t(off_umax) + bytes <= limit64_val)
                return 1;
            if (limit64_val < bytes)
                return 0;
        } else if (lim_hi_known_zero && off_is_const && uint64_t(off_c) + bytes > 0xffffffffull) {
            return 0;
        }
        return -1;
    };

    const uint32_t off = off_is_const ? s.c(off_c) : s.bin_op(spv::OpBitwiseAnd, s.x.val(L.off), s.c(~3u));
    uint32_t rem = 0;
    if (n >= 2 && !off_is_const && within_const(4u * uint32_t(n)) < 0) {
        if (off_is_const && off_c == 0) {
            rem = lim_hi_known_zero ? lim_lo : s.sel(lim_hi_nz, s.c(~0u), lim_lo);
        } else if (lim_hi_known_zero) {
            rem = s.sel(s.cmp(spv::OpULessThanEqual, off, lim_lo), s.bin_op(spv::OpISub, lim_lo, off), s.c(0));
        } else {
            const uint32_t diff = s.bin_op(spv::OpISub, lim_lo, off);
            const uint32_t le0 = s.cmp(spv::OpULessThanEqual, off, lim_lo);
            const uint32_t hi0 = s.eq(lim_hi, s.c(0));
            const uint32_t hi1 = s.eq(lim_hi, s.c(1));
            rem = s.sel(hi0, s.sel(le0, diff, s.c(0)), s.sel(s.land(hi1, s.lnot(le0)), diff, s.c(~0u)));
        }
    }
    auto within = [&](uint32_t bytes) -> uint32_t {
        const int8_t wc = within_const(bytes);
        if (wc >= 0)
            return s.x.cbool(wc != 0);
        if (off_is_const) {
            const uint64_t end64 = uint64_t(off_c) + bytes;
            if (end64 <= 0xffffffffull) {
                const uint32_t le = s.cmp(spv::OpULessThanEqual, s.c(uint32_t(end64)), lim_lo);
                return lim_hi_known_zero ? le : s.lor(lim_hi_nz, le);
            }
            return s.lor(s.cmp(spv::OpUGreaterThan, lim_hi, s.c(1)),
                         s.land(s.eq(lim_hi, s.c(1)), s.cmp(spv::OpULessThanEqual, s.c(uint32_t(end64)), lim_lo)));
        }
        if (n >= 2)
            return s.cmp(spv::OpULessThanEqual, s.c(bytes), rem);
        const uint32_t no_wrap = s.land(s.cmp(spv::OpINotEqual, off, s.c(0xfffffffcu)),
                                        s.cmp(spv::OpULessThanEqual, s.bin_op(spv::OpIAdd, off, s.c(4)), lim_lo));
        return lim_hi_known_zero ? no_wrap : s.lor(lim_hi_nz, no_wrap);
    };

    const uint32_t addr0 = off_is_const ? s.add64(base48, off_c) : s.bin_op(spv::OpIAdd, base48, s.u64(off), s.t_u64);
    const int8_t w_all = within_const(4u * uint32_t(n));
    const int8_t w_first = within_const(4);
    const bool aligned_const = w0_aligned4;
    auto aligned_id = [&]() -> uint32_t {
        // off is always 4-byte aligned (masked & ~3u), so (addr0 & 3) == (w0 & 3) — CSEs across all loads of V#!
        return cached_al4 ? cached_al4 : s.eq(s.bin_op(spv::OpBitwiseAnd, w0, s.c(3)), s.c(0));
    };

    auto word = [&](int k) -> uint32_t {
        const int8_t wk = within_const(4u * uint32_t(k) + 4u);
        if (wk == 0)
            return s.c(0);
        const uint32_t ok = within(4u * uint32_t(k) + 4u);
        return s.load_guarded_u32(ok, s.add64(addr0, 4u * uint32_t(k)));
    };
    if (w_first == 0) {
        for (int k = 0; k < n; k++)
            vals[k] = s.c(0);
    } else if (n == 1) {
        vals[0] = word(0);
    } else if (w_all == 1 && aligned_const) {
        // Direct aligned scalar-buffer vector read: statically proven in-bounds and 4-byte aligned.
        load_words(s, addr0, n, vals);
    } else if (w_all == 0) {
        // Statically known partial tail: emit exact per-word prefix and constant 0 for OOB tail words.
        for (int k = 0; k < n; k++)
            vals[k] = ((used >> k) & 1u) ? word(k) : s.c(0);
    } else if (!s.coherent && fast_words_align(n) == 4u && s.zero_span_addr() != 0u &&
               !geom_cold_slow_opt(s, off_is_const && uint64_t(off_c) + 4u * uint32_t(n) <= 0xffffffffull)) {
        // 4-byte-aligned multi-word scalar load with zero_span: a wide fast path would already split into scalar
        // 32-bit loads, so emitting per-word zero-span guarded loads directly avoids doubling loads, CFG diamonds,
        // Phis, and cold slow helpers without extending guard predicate live ranges across loads (skip when
        // geom_cold_slow_opt outlines slow helpers on heavy geometry/mesh shaders that already pay CALL ABI).
        for (int k = 0; k < n; k++)
            vals[k] = ((used >> k) & 1u) ? word(k) : s.c(0);
    } else if (!s.coherent && off_is_const && uint64_t(off_c) + 4u * uint32_t(n) <= 0xffffffffull) {
        const uint32_t al = fast_words_align(n);
        const uint32_t ok_all = within(4u * uint32_t(n));
        const uint32_t fast = aligned_const ? ok_all : (w_all == 1 ? aligned_id() : s.land(ok_all, aligned_id()));
        const bool cold_all = geom_cold_slow_opt(s, true);
        fast_words_all(
            s, fast, addr0, n,
            [&](uint32_t* vs) {
                for (int q = 0; q * 4 < n; q++) {
                    const int m = std::min(4, n - 4 * q);
                    const uint32_t fn = sbuf_slow_lim_chunk(s, m, cold_all);
                    const uint32_t ret_ty = m == 1 ? s.t_u32 : s.m.t_vec(s.t_u32, uint32_t(m));
                    const uint32_t r =
                        s.call(ret_ty, fn,
                               {s.add64(addr0, 16u * uint32_t(q)), lim_lo, lim_hi_nz, s.c(off_c + 16u * uint32_t(q))});
                    if (m == 1)
                        vs[4 * q] = r;
                    else
                        for (int k = 0; k < m; k++)
                            vs[4 * q + k] = s.m.op(spv::OpCompositeExtract, s.t_u32, {r, uint32_t(k)});
                }
            },
            vals, al, cold_all);
    } else if (!s.coherent && !off_is_const && !limit_const && !fact_extent_covers && rem != 0 && n >= 2 && n <= 4) {
        const uint32_t al = fast_words_align(n);
        const uint32_t ok_all = within(4u * uint32_t(n));
        const uint32_t fast = aligned_const ? ok_all : (w_all == 1 ? aligned_id() : s.land(ok_all, aligned_id()));
        const bool cold_out = geom_cold_slow_opt(s, false);
        fast_words_all(
            s, fast, addr0, n, [&](uint32_t* vs) { buf_load_partial_n(s, n, addr0, rem, vs, cold_out); }, vals, al,
            cold_out);
    } else {
        const uint32_t al = fast_words_align(n);
        const uint32_t ok_all = within(4u * uint32_t(n));
        const uint32_t fast = aligned_const ? ok_all : (w_all == 1 ? aligned_id() : s.land(ok_all, aligned_id()));
        fast_words(s, fast, addr0, n, word, vals, al);
    }
}
// A scalar-buffer load through its descriptor's native binding (the slot planners', desc_plan.h), for its Low form
// too (LowCbvLoad, LowSsboLoad): the dwords some instruction reads, 0 for the others. `st`: the load's statics.
// As a constant buffer bound as a uniform block of `cbv.declared_bytes`: the words at the offset, past the block's
// first word by the base's low bits where the base is not known aligned to the binding's.
void sbuf_cbv_words(Mem& s, ValueId id, const IrInst& ins, const SbufStatics& st, const CbvUboBinding& cbv,
                    uint32_t* vals) {
    const int n = ins.sub;
    const KnownBits kb_off = known_bits(s.ir, ins.extra[0]);
    const bool off_is_const = st.off_is_const;
    const uint32_t off_c = st.off_c;
    const uint32_t used = sbuf_used_words(s, id) & ((1u << n) - 1u);
    if (!used) {
        for (int k = 0; k < n; k++)
            vals[k] = s.c(0);
        return;
    }
    const uint32_t var = cbv_ubo_var(s, cbv.binding_slot, cbv.declared_bytes);
    const uint32_t ptr = s.m.t_ptr(spv::Uniform, s.t_u32);
    // CBV UBO is uvec4[] (ArrayStride 16). Host enforces (dev_va & 15) == 0, so the 256B-window bias is always
    // an exact vec4 count: (w0 >> 4) & 15.
    const uint32_t t_v4 = s.m.t_vec(s.t_u32, 4);
    const uint32_t p_v4 = s.m.t_ptr(spv::Uniform, t_v4);
    uint32_t base_v4_delta = 0u;
    if (cbv.declared_bytes <= native_buf::kCbvUboMaxBytes - native_buf::kCbvUboMaxDeltaBytes &&
        known_bits(s.ir, ins.args[0]).align_bytes() < native_buf::kCbvUboBaseAlignBytes) {
        const uint32_t w0 = s.x.val(ins.args[0]);
        base_v4_delta = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w0, s.c(4)),
                                 s.c((native_buf::kCbvUboBaseAlignBytes >> 4) - 1u));
    }
    std::fill_n(vals, n, s.c(0));
    if (off_is_const) {
        const uint32_t w0_idx = off_c >> 2;
        for (int k = 0; k < n;) {
            if (!((used >> k) & 1u)) {
                k++;
                continue;
            }
            const uint32_t v4_off = (w0_idx + uint32_t(k)) >> 2;
            int end = k + 1;
            int live_cnt = 1;
            while (end < n && ((w0_idx + uint32_t(end)) >> 2) == v4_off) {
                if ((used >> end) & 1u)
                    live_cnt++;
                end++;
            }
            const uint32_t v4_idx = base_v4_delta
                                        ? (v4_off ? s.bin_op(spv::OpIAdd, base_v4_delta, s.c(v4_off)) : base_v4_delta)
                                        : s.c(v4_off);
            if (live_cnt >= 3) {
                const uint32_t v = s.m.op(spv::OpLoad, t_v4, {s.m.op(spv::OpAccessChain, p_v4, {var, s.c(0), v4_idx})});
                for (int j = k; j < end; j++)
                    if ((used >> j) & 1u)
                        vals[j] = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, (w0_idx + uint32_t(j)) & 3u});
            } else {
                for (int j = k; j < end; j++) {
                    if (!((used >> j) & 1u))
                        continue;
                    const uint32_t comp = (w0_idx + uint32_t(j)) & 3u;
                    vals[j] = s.m.op(spv::OpLoad, s.t_u32,
                                     {s.m.op(spv::OpAccessChain, ptr, {var, s.c(0), v4_idx, s.c(comp)})});
                }
            }
            k = end;
        }
        return;
    }
    const uint32_t off_raw_id = s.x.val(ins.extra[0]);
    const uint32_t off_al = s.bin_op(spv::OpBitwiseAnd, off_raw_id, s.c(~3u));
    const uint32_t off_umax = value_umax(s.ir, ins.extra[0], kb_off) & ~3u;
    if (n >= 2 && kb_off.align_bytes() >= 16u) {
        // Dynamic offset proven 16B-aligned (e.g. matrix/struct arrays): emit uvec4 LDCU.128 per 4-dword chunk.
        // cbv.declared_bytes is a multiple of 16, so one bounds check covers all 4 lanes of a chunk identically.
        const uint32_t v4_base = s.bin_op(spv::OpShiftRightLogical, off_raw_id, s.c(4));
        const uint32_t shifted_v4 = base_v4_delta ? s.bin_op(spv::OpIAdd, v4_base, base_v4_delta) : v4_base;
        for (int q = 0; q * 4 < n; q++) {
            const int m = std::min(4, n - 4 * q);
            const uint32_t mask = (used >> (4 * q)) & ((1u << m) - 1u);
            if (!mask)
                continue;
            const uint32_t chunk_end = 16u * uint32_t(q + 1);
            if (chunk_end > cbv.declared_bytes)
                continue;
            const uint32_t v4_q = q ? s.bin_op(spv::OpIAdd, shifted_v4, s.c(uint32_t(q))) : shifted_v4;
            const bool proven_in = uint64_t(off_umax) + chunk_end <= cbv.declared_bytes;
            const uint32_t ok_q =
                proven_in ? 0u : s.cmp(spv::OpULessThanEqual, off_al, s.c(cbv.declared_bytes - chunk_end));
            const uint32_t safe_v4 = proven_in ? v4_q : s.sel(ok_q, v4_q, s.c(0));
            if (std::popcount(mask) >= 3) {
                const uint32_t v =
                    s.m.op(spv::OpLoad, t_v4, {s.m.op(spv::OpAccessChain, p_v4, {var, s.c(0), safe_v4})});
                for (int j = 0; j < m; j++) {
                    if (!((mask >> j) & 1u))
                        continue;
                    const uint32_t ej = s.m.op(spv::OpCompositeExtract, s.t_u32, {v, uint32_t(j)});
                    vals[4 * q + j] = proven_in ? ej : s.sel(ok_q, ej, s.c(0));
                }
            } else {
                for (int j = 0; j < m; j++) {
                    if (!((mask >> j) & 1u))
                        continue;
                    const uint32_t lv =
                        s.m.op(spv::OpLoad, s.t_u32,
                               {s.m.op(spv::OpAccessChain, ptr, {var, s.c(0), safe_v4, s.c(uint32_t(j))})});
                    vals[4 * q + j] = proven_in ? lv : s.sel(ok_q, lv, s.c(0));
                }
            }
        }
        return;
    }
    const uint32_t w_base = s.bin_op(spv::OpShiftRightLogical, off_raw_id, s.c(2));
    const uint32_t shifted_base =
        base_v4_delta ? s.bin_op(spv::OpIAdd, w_base, s.bin_op(spv::OpShiftLeftLogical, base_v4_delta, s.c(2)))
                      : w_base;
    for (int k = 0; k < n; k++) {
        if (!((used >> k) & 1u))
            continue;
        const uint32_t need_bytes = 4u * uint32_t(k + 1);
        if (need_bytes > cbv.declared_bytes)
            continue;
        const uint32_t wk = k ? s.bin_op(spv::OpIAdd, shifted_base, s.c(uint32_t(k))) : shifted_base;
        if (uint64_t(off_umax) + need_bytes <= cbv.declared_bytes) {
            const uint32_t v4_idx = s.bin_op(spv::OpShiftRightLogical, wk, s.c(2));
            const uint32_t comp = s.bin_op(spv::OpBitwiseAnd, wk, s.c(3));
            vals[k] = s.m.op(spv::OpLoad, s.t_u32, {s.m.op(spv::OpAccessChain, ptr, {var, s.c(0), v4_idx, comp})});
        } else {
            const uint32_t ok_k = s.cmp(spv::OpULessThanEqual, off_al, s.c(cbv.declared_bytes - need_bytes));
            const uint32_t safe_wk = s.sel(ok_k, wk, s.c(0));
            const uint32_t v4_idx = s.bin_op(spv::OpShiftRightLogical, safe_wk, s.c(2));
            const uint32_t comp = s.bin_op(spv::OpBitwiseAnd, safe_wk, s.c(3));
            const uint32_t lv =
                s.m.op(spv::OpLoad, s.t_u32, {s.m.op(spv::OpAccessChain, ptr, {var, s.c(0), v4_idx, comp})});
            vals[k] = s.sel(ok_k, lv, s.c(0));
        }
    }
}

// As a buffer bound as a storage block: the words at the offset, each 0 past the descriptor's extent.
void sbuf_ssbo_words(Mem& s, ValueId id, const IrInst& ins, const SbufStatics& st, const BufSsboBinding& ssbo,
                     uint32_t* vals) {
    const int n = ins.sub;
    const bool off_is_const = st.off_is_const;
    const uint32_t off_c = st.off_c;
    const uint32_t used = sbuf_used_words(s, id) & ((1u << n) - 1u);
    if (!used) {
        for (int k = 0; k < n; k++)
            vals[k] = s.c(0);
        return;
    }
    const uint32_t var = buf_ssbo_var(s, ssbo.binding_slot, !ssbo.non_writable);
    // The binding's base and every served guest base are at least dword aligned.
    const uint32_t base_align = std::max({4u, st.fact_base_align, known_bits(s.ir, ins.args[0]).align_bytes()});
    // When stride > 0 is statically known (or from PGO) and divisible by A in {8, 16}, the SSBO byte extent
    // (records * stride) is an exact multiple of A. With base_dw_delta == 0 (base 16B aligned), every A-aligned
    // A-byte access is either wholly in-bounds or wholly OOB, making RobustnessPerElementNV bit-exact and letting
    // Blackwell NVuc emit 1x LDG.E.128 / LDG.E.64 instead of scalarizing RobustnessPerComponentNV into 4x LDG.E.
    const uint32_t sbuf_stride_align =
        (st.stride_const && st.eff_stride > 0u) ? (1u << std::min(4, std::countr_zero(st.eff_stride))) : 1u;
    const uint32_t base_dw_delta =
        ssbo_base_dw_delta(s, ins.args[0], ins.args[1], ins.args[2], ins.args[3], s.x.val(ins.args[0]), base_align);
    const uint32_t w_base =
        off_is_const ? s.c(off_c >> 2) : s.bin_op(spv::OpShiftRightLogical, s.x.val(ins.extra[0]), s.c(2));
    const uint32_t shifted_base =
        base_dw_delta
            ? ((off_is_const && (off_c >> 2) == 0u) ? base_dw_delta : s.bin_op(spv::OpIAdd, w_base, base_dw_delta))
            : w_base;
    const KnownBits offset_bits = off_is_const ? KnownBits::constant(off_c) : known_bits(s.ir, ins.extra[0]);
    const uint32_t off_align = std::max(4u, offset_bits.align_bytes()); // SMEM clears the two low bits
    // A storage descriptor has a 32-bit byte range. Even a typed access chain can wrap in the
    // driver's address calculation if the base bias or final component crosses 4 GiB.
    const uint32_t max_off = off_is_const ? off_c : value_umax(s.ir, ins.extra[0], offset_bits) & ~3u;
    const bool fits_byte_offset = uint64_t(max_off) + (base_dw_delta ? 12u : 0u) + 4u * (n - 1) <= UINT32_MAX;
    for (int k = 0; k < n;) {
        if (!((used >> k) & 1u)) {
            vals[k++] = s.c(0);
            continue;
        }
        int run = 1;
        if (s.x.opts.caps.raw_access_chains && fits_byte_offset) {
            while (run < 4 && (k + run) < n && ((used >> (k + run)) & 1u))
                run++;
        }
        const uint32_t wk = off_is_const ? s.c((off_c >> 2) + uint32_t(k))
                                         : (k ? s.bin_op(spv::OpIAdd, w_base, s.c(uint32_t(k))) : w_base);
        const uint32_t index =
            base_dw_delta ? (k ? s.bin_op(spv::OpIAdd, shifted_base, s.c(uint32_t(k))) : shifted_base) : wk;
        const uint32_t run_align =
            off_is_const ? pow2_align(off_c + 4u * uint32_t(k)) : std::min(off_align, pow2_align(4u * uint32_t(k)));
        // DirectSsboBounds includes every complete scalar dword plus any prefix from rounding the
        // Vulkan view base down. The same validated extent that covers this guest load covers its live words.
        if (s.x.opts.caps.raw_access_chains && fits_byte_offset && st.fact_extent_covers) {
            buf_ssbo_load_in_bounds(s, var, index, run, vals + k, std::min(base_align, run_align));
            k += run;
            continue;
        }
        if (run >= 2) {
            const uint32_t want_align = run == 4 ? std::min(run_align, 16u) : std::min(run_align, 8u);
            // If extent isn't statically proven, check whether stride divisibility makes RobustnessPerElementNV exact.
            // If want_align == 16 but stride is only 8B-aligned (e.g., stride=56/136), downgrade to 8B (2x LDG.E.64
            // PerElementNV) instead of 16B PerComponentNV (which NVuc scalarizes to 4x LDG.E).
            uint32_t fast_align = want_align;
            bool fast_per_elem = st.fact_extent_covers;
            if (!fast_per_elem && fast_align >= 8u && sbuf_stride_align >= 8u) {
                if (fast_align == 16u && sbuf_stride_align < 16u)
                    fast_align = 8u;
                fast_per_elem = true;
            }
            uint32_t raw_v[4];
            if (base_dw_delta != 0u && fast_align >= 8u) {
                // Single uniform 1-bit base-alignment check `base_dw_delta == 0` per SSBO slot (CSE'd across all loads
                // of this slot -> BRA.U on SM120): unlocks LDG.E.128 / LDG.E.64 on 16B-aligned SSBOs without host
                // RootBufferMetaFact::base_align while keeping at most 1 live uniform predicate per slot.
                const uint32_t al_ok = s.eq(base_dw_delta, s.c(0));
                const uint32_t l_fast = s.m.id(), l_slow = s.m.id(), l_mg = s.m.id();
                s.m.op0(spv::OpSelectionMerge, {l_mg, 0});
                s.m.op0(spv::OpBranchConditional, {al_ok, l_fast, l_slow});
                s.m.label(l_fast);
                s.x.cur_gen++;
                uint32_t vf[4], vs[4];
                buf_ssbo_load_vec(s, var, wk, run, vf, fast_align, fast_per_elem);
                const uint32_t fast_end = s.new_block();
                s.m.op0(spv::OpBranch, {l_mg});
                s.m.label(l_slow);
                s.x.cur_gen++;
                buf_ssbo_load_vec(s, var, index, run, vs, 4u);
                const uint32_t slow_end = s.new_block();
                s.m.op0(spv::OpBranch, {l_mg});
                s.m.label(l_mg);
                s.x.cur_gen++;
                for (int j = 0; j < run; j++)
                    raw_v[j] = s.m.op(spv::OpPhi, s.t_u32, {vf[j], fast_end, vs[j], slow_end});
            } else {
                const uint32_t vec_align = base_dw_delta == 0u ? fast_align : 4u;
                const bool per_elem = base_dw_delta == 0u ? fast_per_elem : st.fact_extent_covers;
                buf_ssbo_load_vec(s, var, index, run, raw_v, vec_align, per_elem);
            }
            for (int j = 0; j < run; j++)
                vals[k + j] = raw_v[j];
            k += run;
        } else {
            // No Vulkan storage-buffer range can include the complete dword at byte 0xfffffffc.
            const uint32_t safe =
                fits_byte_offset ? index : s.x.glsl(38 /* UMin */, s.t_u32, {index, s.c(0x3fffffffu)});
            vals[k++] = buf_ssbo_load_u32(s, var, safe);
        }
    }
}

} // namespace xlat::ir::mem
