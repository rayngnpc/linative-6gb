// The memory writer's inside (E3: spv_mem*.cpp): the writer's view of the context (Mem), the formats table, the
// types its parts share, and what each part gives the others. Not for other writers: they take spv_range.h.
#pragma once

#include "desc_plan.h"
#include "known_bits.h"
#include "spv_emit.h"
#include "spv_range.h"

#include "../../../range_table.h"

#include <cassert>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

namespace xlat::ir::mem {

enum : uint16_t {
    OpConvertSToF = 111,
    OpUMulExtended = 151,
    OpSGreaterThan = 173,
    OpSLessThan = 177,
    OpBitFieldSExtract = 202,
    GLSL_UMin = 38,
    GLSL_UnpackHalf2x16 = 62,
    GLSL_FindUMsb = 75,
};

// --- GFX10 unified buffer formats (BUF_FMT 1..77) ---------------------------------------------------------------

enum FmtKind : uint8_t { FK_UNORM, FK_SNORM, FK_USCALED, FK_SSCALED, FK_UINT, FK_SINT, FK_FLOAT };

// Bit layout of a format (14 layouts cover all 77).
enum FmtLayout : uint8_t {
    FL_INVALID,
    FL_8,
    FL_16,
    FL_8_8,
    FL_32,
    FL_16_16,
    FL_10_11_11,   // x=11, y=11, z=10
    FL_11_11_10,   // x=10, y=11, z=11
    FL_10_10_10_2, // x=2, y=10, z=10, w=10
    FL_2_10_10_10, // x=10, y=10, z=10, w=2
    FL_8_8_8_8,
    FL_32_32,
    FL_16_16_16_16,
    FL_32_32_32,
    FL_32_32_32_32,
};

struct FmtInfo {
    uint8_t layout, kind, esize, ncomp;
    uint8_t bits[4]; // component widths from x (LSB) to w
};

constexpr FmtInfo make_fmt(uint8_t layout, uint8_t kind) {
    switch (layout) {
    case FL_8:
        return {layout, kind, 1, 1, {8, 0, 0, 0}};
    case FL_16:
        return {layout, kind, 2, 1, {16, 0, 0, 0}};
    case FL_8_8:
        return {layout, kind, 2, 2, {8, 8, 0, 0}};
    case FL_32:
        return {layout, kind, 4, 1, {32, 0, 0, 0}};
    case FL_16_16:
        return {layout, kind, 4, 2, {16, 16, 0, 0}};
    case FL_10_11_11:
        return {layout, kind, 4, 3, {11, 11, 10, 0}};
    case FL_11_11_10:
        return {layout, kind, 4, 3, {10, 11, 11, 0}};
    case FL_10_10_10_2:
        return {layout, kind, 4, 4, {2, 10, 10, 10}};
    case FL_2_10_10_10:
        return {layout, kind, 4, 4, {10, 10, 10, 2}};
    case FL_8_8_8_8:
        return {layout, kind, 4, 4, {8, 8, 8, 8}};
    case FL_32_32:
        return {layout, kind, 8, 2, {32, 32, 0, 0}};
    case FL_16_16_16_16:
        return {layout, kind, 8, 4, {16, 16, 16, 16}};
    case FL_32_32_32:
        return {layout, kind, 12, 3, {32, 32, 32, 0}};
    case FL_32_32_32_32:
        return {layout, kind, 16, 4, {32, 32, 32, 32}};
    default:
        return {FL_INVALID, 0, 0, 0, {0, 0, 0, 0}};
    }
}

constexpr FmtInfo kBufFmt[78] = {
    make_fmt(FL_INVALID, FK_UINT),
    // 1..6: 8_*
    make_fmt(FL_8, FK_UNORM),
    make_fmt(FL_8, FK_SNORM),
    make_fmt(FL_8, FK_USCALED),
    make_fmt(FL_8, FK_SSCALED),
    make_fmt(FL_8, FK_UINT),
    make_fmt(FL_8, FK_SINT),
    // 7..13: 16_*
    make_fmt(FL_16, FK_UNORM),
    make_fmt(FL_16, FK_SNORM),
    make_fmt(FL_16, FK_USCALED),
    make_fmt(FL_16, FK_SSCALED),
    make_fmt(FL_16, FK_UINT),
    make_fmt(FL_16, FK_SINT),
    make_fmt(FL_16, FK_FLOAT),
    // 14..19: 8_8_*
    make_fmt(FL_8_8, FK_UNORM),
    make_fmt(FL_8_8, FK_SNORM),
    make_fmt(FL_8_8, FK_USCALED),
    make_fmt(FL_8_8, FK_SSCALED),
    make_fmt(FL_8_8, FK_UINT),
    make_fmt(FL_8_8, FK_SINT),
    // 20..22: 32_*
    make_fmt(FL_32, FK_UINT),
    make_fmt(FL_32, FK_SINT),
    make_fmt(FL_32, FK_FLOAT),
    // 23..29: 16_16_*
    make_fmt(FL_16_16, FK_UNORM),
    make_fmt(FL_16_16, FK_SNORM),
    make_fmt(FL_16_16, FK_USCALED),
    make_fmt(FL_16_16, FK_SSCALED),
    make_fmt(FL_16_16, FK_UINT),
    make_fmt(FL_16_16, FK_SINT),
    make_fmt(FL_16_16, FK_FLOAT),
    // 30..36: 10_11_11_*
    make_fmt(FL_10_11_11, FK_UNORM),
    make_fmt(FL_10_11_11, FK_SNORM),
    make_fmt(FL_10_11_11, FK_USCALED),
    make_fmt(FL_10_11_11, FK_SSCALED),
    make_fmt(FL_10_11_11, FK_UINT),
    make_fmt(FL_10_11_11, FK_SINT),
    make_fmt(FL_10_11_11, FK_FLOAT),
    // 37..43: 11_11_10_*
    make_fmt(FL_11_11_10, FK_UNORM),
    make_fmt(FL_11_11_10, FK_SNORM),
    make_fmt(FL_11_11_10, FK_USCALED),
    make_fmt(FL_11_11_10, FK_SSCALED),
    make_fmt(FL_11_11_10, FK_UINT),
    make_fmt(FL_11_11_10, FK_SINT),
    make_fmt(FL_11_11_10, FK_FLOAT),
    // 44..49: 10_10_10_2_*
    make_fmt(FL_10_10_10_2, FK_UNORM),
    make_fmt(FL_10_10_10_2, FK_SNORM),
    make_fmt(FL_10_10_10_2, FK_USCALED),
    make_fmt(FL_10_10_10_2, FK_SSCALED),
    make_fmt(FL_10_10_10_2, FK_UINT),
    make_fmt(FL_10_10_10_2, FK_SINT),
    // 50..55: 2_10_10_10_*
    make_fmt(FL_2_10_10_10, FK_UNORM),
    make_fmt(FL_2_10_10_10, FK_SNORM),
    make_fmt(FL_2_10_10_10, FK_USCALED),
    make_fmt(FL_2_10_10_10, FK_SSCALED),
    make_fmt(FL_2_10_10_10, FK_UINT),
    make_fmt(FL_2_10_10_10, FK_SINT),
    // 56..61: 8_8_8_8_*
    make_fmt(FL_8_8_8_8, FK_UNORM),
    make_fmt(FL_8_8_8_8, FK_SNORM),
    make_fmt(FL_8_8_8_8, FK_USCALED),
    make_fmt(FL_8_8_8_8, FK_SSCALED),
    make_fmt(FL_8_8_8_8, FK_UINT),
    make_fmt(FL_8_8_8_8, FK_SINT),
    // 62..64: 32_32_*
    make_fmt(FL_32_32, FK_UINT),
    make_fmt(FL_32_32, FK_SINT),
    make_fmt(FL_32_32, FK_FLOAT),
    // 65..71: 16_16_16_16_*
    make_fmt(FL_16_16_16_16, FK_UNORM),
    make_fmt(FL_16_16_16_16, FK_SNORM),
    make_fmt(FL_16_16_16_16, FK_USCALED),
    make_fmt(FL_16_16_16_16, FK_SSCALED),
    make_fmt(FL_16_16_16_16, FK_UINT),
    make_fmt(FL_16_16_16_16, FK_SINT),
    make_fmt(FL_16_16_16_16, FK_FLOAT),
    // 72..74: 32_32_32_*
    make_fmt(FL_32_32_32, FK_UINT),
    make_fmt(FL_32_32_32, FK_SINT),
    make_fmt(FL_32_32_32, FK_FLOAT),
    // 75..77: 32_32_32_32_*
    make_fmt(FL_32_32_32_32, FK_UINT),
    make_fmt(FL_32_32_32_32, FK_SINT),
    make_fmt(FL_32_32_32_32, FK_FLOAT),
};

// A format's metadata in one 64-bit word, the table the shader indexes by a descriptor's format at run time:
// bits 51:0 four 13-bit component entries (bit offset 6:0, width 12:7), 54:52 kind, 59:55 esize, 62:60 ncomp.
constexpr uint64_t pack_fmt_lut64(const FmtInfo& f) {
    uint64_t v = (uint64_t(f.kind) << 52) | (uint64_t(f.esize) << 55) | (uint64_t(f.ncomp) << 60);
    uint32_t bit_pos = 0;
    for (uint32_t k = 0; f.ncomp && k < 4; k++) {
        // RDNA replicates available fields into missing load channels (XYXY, XYZX).
        if (k % f.ncomp == 0)
            bit_pos = 0;
        const uint32_t b = f.bits[k % f.ncomp];
        const uint64_t entry = bit_pos | (b << 7);
        v |= entry << (13 * k);
        bit_pos += b;
    }
    return v;
}

// What the host's witness table says of a descriptor a native binding may serve (lookup_native_buffer_witness).
struct NativeBufferWitness {
    uint32_t slot = 0;         // u32 descriptor index in binding 7/8/9 (0 on miss)
    uint32_t elem_count = 0;   // u32 bounded element count (dwords for SSBO, texels for texel)
    uint32_t ok = 0;           // bool: slot != 0
    uint32_t stride = 0;       // SSBO: u32 (w1 >> 16) & 0x3fff
    uint32_t is_raw_m3 = 0;    // SSBO: bool (stride == 0 && mode == 3)
    uint32_t is_struct_m0 = 0; // SSBO: bool (stride > 0 && (stride & 3) == 0 && mode == 0)
    uint32_t texel_cls = 0;    // Texel: u32 0=f32, 1=i32, 2=u32
    uint32_t texel_oob_v4 = 0; // Texel: uvec4 exact RDNA2 OOB result from DST_SEL + numeric class
    native_buf::ViewKind want_kind = native_buf::ViewKind::None;
};

// The writer's view of the context: the vocabulary today's helpers were written in, so their formulas read the same.
struct Mem {
    SpvEmitCtx& x;
    spv::Module& m;
    const IrModule& ir;
    uint32_t t_u32, t_u64, t_bool, t_f32, t_void;

    explicit Mem(SpvEmitCtx& ctx)
        : x(ctx), m(ctx.m), ir(ctx.ir), t_u32(ctx.t_u32), t_u64(ctx.t_u64), t_bool(ctx.t_bool), t_f32(ctx.t_f32),
          t_void(ctx.t_void) {}

    uint32_t c(uint32_t v) { return x.c32(v); }
    uint32_t c64(uint64_t v) { return x.c64(v); }
    uint32_t bin_op(uint16_t o, uint32_t a, uint32_t b, uint32_t ty = 0) { return m.op(o, ty ? ty : t_u32, {a, b}); }
    uint32_t cmp(uint16_t o, uint32_t a, uint32_t b) { return m.op(o, t_bool, {a, b}); }
    uint32_t sel(uint32_t cond, uint32_t a, uint32_t b) { return m.op(spv::OpSelect, t_u32, {cond, a, b}); }
    uint32_t land(uint32_t a, uint32_t b) { return cmp(spv::OpLogicalAnd, a, b); }
    uint32_t lor(uint32_t a, uint32_t b) { return cmp(spv::OpLogicalOr, a, b); }
    uint32_t lnot(uint32_t a) { return m.op(spv::OpLogicalNot, t_bool, {a}); }
    uint32_t eq(uint32_t a, uint32_t b) { return cmp(spv::OpIEqual, a, b); }
    uint32_t to_u(uint32_t f) { return m.op(spv::OpBitcast, t_u32, {f}); }
    uint32_t to_f(uint32_t u) { return m.op(spv::OpBitcast, t_f32, {u}); }
    uint32_t u64(uint32_t v) { return m.op(spv::OpUConvert, t_u64, {v}); }
    uint32_t add64(uint32_t a, uint64_t k) { return k ? bin_op(spv::OpIAdd, a, c64(k), t_u64) : a; }
    uint32_t glsl(uint32_t ext, uint32_t ty, std::initializer_list<uint32_t> a) { return x.glsl(ext, ty, a); }
    uint32_t ptr(uint32_t a) { return m.op(spv::OpConvertUToPtr, x.t_pu32_psb(), {a}); }
    bool coherent = false;      // IF_Glc | IF_Dlc: device-coherent acquire load / release store
    bool read_only = false;     // proven non-aliasing read-only PSB load -> Block + NonWritable (LDG.E.CONSTANT)
    bool in_sub_branch = false; // true inside an intra-op branch (exec_guard / format arm): never populate block caches
    bool need_ro_helper_suffix() const { return !coherent && read_only && !ir.low_module_ro_mem; }
    uint32_t psb_ro_struct_ptr_ty(uint32_t elem_ty) {
        const std::string key = "mem.psb_ro_pt." + std::to_string(elem_ty);
        if (const auto it = x.writer_cache.find(key); it != x.writer_cache.end())
            return it->second;
        x.t_pu32_psb();
        const uint32_t st = m.id();
        spv::Module::put(m.globals, spv::OpTypeStruct, {st, elem_ty});
        m.decorate(st, spv::DecBlock);
        m.member_decorate(st, 0, spv::DecOffset, {0});
        m.member_decorate(st, 0, spv::DecNonWritable);
        const uint32_t pst = m.t_ptr(spv::PhysicalStorageBuffer, st);
        x.writer_cache[key] = pst;
        return pst;
    }
    uint32_t ptr_ro(uint32_t a, uint32_t elem_ty, uint32_t ptr_elem_ty) {
        const uint32_t st_ptr = m.op(spv::OpConvertUToPtr, psb_ro_struct_ptr_ty(elem_ty), {a});
        return m.op(spv::OpAccessChain, ptr_elem_ty, {st_ptr, c(0)});
    }
    uint32_t load_psb(uint32_t a) {
        const uint32_t p = (!coherent && read_only) ? ptr_ro(a, t_u32, x.t_pu32_psb()) : ptr(a);
        if (x.vulkan_memory_model) {
            if (coherent)
                return m.op(spv::OpLoad, t_u32,
                            {p, spv::MemAligned | spv::MemMakePointerVisible | spv::MemNonPrivatePointer, 4,
                             c(spv::ScopeDevice)});
            return m.op(spv::OpLoad, t_u32, {p, spv::MemAligned | spv::MemNonPrivatePointer, 4});
        }
        if (coherent)
            return m.op(spv::OpAtomicLoad, t_u32,
                        {p, c(spv::ScopeDevice), c(spv::MemSemAcquire | spv::MemSemUniformMemory)});
        return m.op(spv::OpLoad, t_u32, {p, spv::MemAligned, 4});
    }
    uint32_t load_psb_relaxed(uint32_t a) {
        if (x.vulkan_memory_model)
            return load_psb(a);
        if (coherent)
            return m.op(spv::OpAtomicLoad, t_u32, {ptr(a), c(spv::ScopeDevice), c(0)});
        const uint32_t p = read_only ? ptr_ro(a, t_u32, x.t_pu32_psb()) : ptr(a);
        return m.op(spv::OpLoad, t_u32, {p, spv::MemAligned, 4});
    }
    void store_psb(uint32_t a, uint32_t val) {
        if (x.vulkan_memory_model) {
            if (coherent)
                m.op0(spv::OpStore,
                      {ptr(a), val, spv::MemAligned | spv::MemMakePointerAvailable | spv::MemNonPrivatePointer, 4,
                       c(spv::ScopeDevice)});
            else
                m.op0(spv::OpStore, {ptr(a), val, spv::MemAligned | spv::MemNonPrivatePointer, 4});
            return;
        }
        if (coherent)
            m.op0(spv::OpAtomicStore,
                  {ptr(a), c(spv::ScopeDevice), c(spv::MemSemRelease | spv::MemSemUniformMemory), val});
        else
            m.op0(spv::OpStore, {ptr(a), val, spv::MemAligned, 4});
    }
    void store_psb_relaxed(uint32_t a, uint32_t val) {
        if (x.vulkan_memory_model) {
            store_psb(a, val);
            return;
        }
        if (coherent)
            m.op0(spv::OpAtomicStore, {ptr(a), c(spv::ScopeDevice), c(0), val});
        else
            m.op0(spv::OpStore, {ptr(a), val, spv::MemAligned, 4});
    }
    void coherent_barrier(uint32_t sem) {
        if (x.vulkan_memory_model)
            return; // per-access MakePointerVisible / MakePointerAvailable replaces device-scope MEMBAR.SC.GPU
        m.op0(225 /* OpMemoryBarrier */, {c(spv::ScopeDevice), c(sem | spv::MemSemUniformMemory)});
    }

    // Design 5.2: a word every shell can always read (the shell's: the compute test shell's input record, a game
    // shell's parameter block bytes 120-127), loaded where it is used.
    uint32_t safe() { return x.safe_addr(); }
    uint32_t guard(uint32_t ok, uint32_t a) { return m.op(spv::OpSelect, t_u64, {ok, a, safe()}); }

    // Returns a guaranteed-zero, >=16-byte readable device address when available for non-coherent reads
    // (published via `shell.push_zero_span_member`, backed by SafePage::zero_span_address()).
    // Returns 0 when no zero span is available (caller falls back to `safe()` + `OpSelect(ok, val, 0)`).
    uint32_t zero_span_addr();
    // The base of the descriptor of the access being written, where it is an operand of the access (0: none).
    uint32_t given_base = 0;
    // Bounded 4-byte aligned dword load: returns *a when ok, else 0 (straight-line, invariant 6).
    // Uses zero_span_addr() when available to avoid the trailing OpSelect(ok, val, 0).
    uint32_t load_guarded_u32(uint32_t ok, uint32_t a) {
        if (const uint32_t zs = zero_span_addr())
            return load_psb(m.op(spv::OpSelect, t_u64, {ok, a, zs}));
        return sel(ok, load_psb(guard(ok, a)), c(0));
    }

    // A new block, for a Phi that names the block a branch leaves from.
    uint32_t new_block() {
        const uint32_t l = m.id();
        m.op0(spv::OpBranch, {l});
        m.label(l);
        return l;
    }

    // A helper function, made once per module and found again by its name (the context has no slot for a writer's
    // per-module state; the name is in the module, so it can never be another module's).
    uint32_t find_named(const std::vector<uint32_t>& name) const {
        for (size_t at = 0; at < m.debug.size();) {
            const uint32_t wc = m.debug[at] >> 16;
            if ((m.debug[at] & 0xffffu) == spv::OpName && wc == name.size() + 2 &&
                std::equal(name.begin(), name.end(), m.debug.begin() + ptrdiff_t(at + 2)))
                return m.debug[at + 1];
            at += wc ? wc : 1;
        }
        return 0;
    }
    void put_name(uint32_t id, const std::vector<uint32_t>& name) {
        std::vector<uint32_t> ops = {id};
        ops.insert(ops.end(), name.begin(), name.end());
        spv::Module::put(m.debug, spv::OpName, ops.data(), ops.size());
    }
    static std::vector<uint32_t> encode(const char* name) {
        std::vector<uint32_t> w;
        spv::Module::put_string(w, name);
        return w;
    }
    uint32_t helper(const char* name, uint32_t ret, std::initializer_list<uint32_t> params,
                    const std::function<uint32_t(const uint32_t*)>& body, uint32_t ctrl = spv::FnCtrlNone) {
        const std::string ckey = std::string("h:") + name;
        if (const auto it = x.writer_cache.find(ckey); it != x.writer_cache.end())
            return it->second;
        const std::vector<uint32_t> key = encode(name);
        if (const uint32_t fn = find_named(key)) {
            x.writer_cache.emplace(ckey, fn);
            return fn;
        }
        const uint32_t fn = x.build_helper(ret, params, body, ctrl);
        put_name(fn, key);
        x.writer_cache.emplace(ckey, fn);
        return fn;
    }
    uint32_t call(uint32_t ret, uint32_t fn, std::initializer_list<uint32_t> args) {
        std::vector<uint32_t> ops = {fn};
        ops.insert(ops.end(), args.begin(), args.end());
        return m.op(spv::OpFunctionCall, ret, ops.data(), ops.size());
    }
    uint32_t call(uint32_t ret, uint32_t fn, const std::vector<uint32_t>& args) {
        std::vector<uint32_t> ops = {fn};
        ops.insert(ops.end(), args.begin(), args.end());
        return m.op(spv::OpFunctionCall, ret, ops.data(), ops.size());
    }

    uint32_t fmt_meta(uint32_t w3);
    uint32_t meta_field(uint32_t meta64, uint32_t sh, uint32_t mask) {
        return bin_op(spv::OpBitwiseAnd,
                      m.op(spv::OpUConvert, t_u32, {bin_op(spv::OpShiftRightLogical, meta64, c(sh), t_u64)}), c(mask));
    }
};

struct CodeTable {
    uint32_t var = 0, base_word = 0, words = 0;
    bool chunked = false;
};

// A formatted load's channels: which component of the element each output channel reads. Channel c's DST_SEL (word 3,
// bits 3c+2:3c) is 0 (zero), 1 (one) or 4..7 (X..W); X..W read component j, replicated by the component count as the
// hardware does (one: X everywhere; two: X Y X Y; three: X Y Z X).
struct FmtChannels {
    uint32_t meta64 = 0, kind = 0, esize = 0, ncomp = 0;
    uint32_t ds[4] = {}, entry[4] = {};
};

using ::xlat::ir::pow2_align;

uint64_t fnv1a_key(const std::string& s);

// The operands every buffer access shares: descriptor words, index, offset (vector offset + instruction offset),
// soffset, plus compile-time constant/known-bits metadata so BufAddr and format lowerings elide dead terms,
// inactive OOB_SELECT modes, alignment checks, and dynamic format switches.
struct BufOperands {
    uint32_t w[4], bidx, boff, so;
    ValueId w_ir[4] = {};
    ValueId exec;
    bool exec_always_on = false;
    bool bidx_zero = false, bidx_const = false;
    bool boff_zero = false, boff_const = false;
    bool so_zero = false, so_const = false;
    bool w1_const = false, w3_const = false;
    bool stride_const = false, w2_const = false;
    bool off_align4 = false;     // true when (bidx * stride + boff + so) is statically 4-byte aligned
    bool boff_so_align4 = false; // true when (boff + so) is statically 4-byte aligned (independent of stride)
    uint32_t bidx_val = 0, boff_val = 0, so_val = 0;
    uint32_t w1_val = 0, w2_val = 0, w3_val = 0, stride_val = 0;
    int mode_const = -1;    // 0..3 when w3[29:28] is statically known, else -1
    int fmt_const = -1;     // 0..127 when w3[18:12] is statically known, else -1
    int dst_sel_const = -1; // 0..0xfff when w3[11:0] is statically known, else -1
    uint32_t addr_align = 1;
    uint32_t w0_align = 1;
    uint32_t bidx_umax = ~0u, boff_umax = ~0u, so_umax = ~0u;
    BlockId cur_block = 0;
    bool from_meta_fact = false;
    bool fmt_from_fact = false;
};

// Loads and stores (spv_mem_io.cpp)
uint32_t load_bytes(Mem& s, uint32_t a, uint32_t size);
uint32_t load_u32_unaligned(Mem& s, uint32_t a);
bool geom_cold_slow_opt(Mem& s, bool all_guarded);
void buf_load_slow_n(Mem& s, int n, uint32_t addr0, uint32_t rem, uint32_t* out, bool dont_inline = false);
void buf_load_partial_n(Mem& s, int n, uint32_t addr0, uint32_t rem, uint32_t* out, bool dont_inline = false);
void glob_load_slow_n(Mem& s, int n, uint32_t dv, uint32_t on, uint32_t* out);
uint32_t checked_bytes(Mem& s, uint32_t ok, uint32_t a, uint32_t size);
uint32_t checked_u32_unaligned(Mem& s, uint32_t ok, uint32_t a);
// PSB vector loads use 4-byte alignment (scalar layout allows %v2/%v4 Aligned 4, avoiding unaligned byte-load
// fallbacks on 4-byte-aligned structs); vector stores keep natural 16/8/4 alignment (their 4-aligned fallback is
// per-dword OpStore Aligned 4, not byte-packing).
constexpr uint32_t fast_words_align(int) {
    return 4u;
}
// The alignment a load of n dwords states for an address proven a multiple of `proven`. NVuc reads four dwords in one
// 128-bit load only where the load says Aligned 16 and two in one 64-bit load only at Aligned 8 (xlat_vk probe-spv on
// the RTX 5080); four dwords at an 8-aligned address are read as two pairs (load_vec_words).
inline uint32_t words_align(const Mem&, int n, uint32_t proven) {
    return n == 4 && proven >= 16 ? 16u : (n == 2 || n == 4) && proven >= 8 ? 8u : 4u;
}
// How many dwords one vector load takes of m (2..4) at an address that is a multiple of `ca`: all of them, or pairs
// for four dwords at 8 (a 128-bit load needs a multiple of 16; two 64-bit loads do not).
constexpr uint32_t vec_part(uint32_t m, uint32_t ca) {
    return m == 4 && ca == 8 ? 2u : m;
}
// One vector load of w dwords at device address `a`, stating alignment `ca`.
uint32_t load_vec(Mem& s, uint32_t a, uint32_t w, uint32_t ca);
constexpr uint32_t fast_words_store_align(int n) {
    return n >= 4 ? 16u : n == 2 ? 8u : 4u;
}
inline uint32_t effective_addr_align(const Mem&, uint32_t proven_align) {
    return proven_align;
}
void fast_words_all(Mem& s, uint32_t fast, uint32_t a0, int n, const std::function<void(uint32_t*)>& slow_all,
                    uint32_t* vals, uint32_t align = 4, bool force_disjoint = false);
void fast_words(Mem& s, uint32_t fast, uint32_t a0, int n, const std::function<uint32_t(int)>& slow, uint32_t* vals,
                uint32_t align = 4);
void emit_atomic_masked_cas(Mem& s, uint32_t ptr, uint32_t mask, uint32_t val_masked);
void atomic_masked_store(Mem& s, uint32_t al64, uint32_t mask, uint32_t val_masked);
void ssbo_atomic_masked_store(Mem& s, uint32_t binding_slot, uint32_t var, uint32_t idx, uint32_t mask,
                              uint32_t val_masked);
void store_dword_unaligned(Mem& s, uint32_t a, uint32_t val);
void store_dword_any(Mem& s, uint32_t a, uint32_t val);
void store_dword_checked(Mem& s, uint32_t ok, uint32_t a, uint32_t val);
void store_dword_checked_aligned(Mem& s, uint32_t ok, uint32_t a, uint32_t val);
void store_byte_any(Mem& s, uint32_t a, uint32_t val);
void store_short_any(Mem& s, uint32_t a, uint32_t val);
uint32_t atomic_fminmax_bits(Mem& s, uint32_t raw_a, uint32_t raw_b, bool want_max);

// Half floats, format decoding and encoding, formatted access (spv_mem_format.cpp)
uint32_t f16_to_f32(Mem& s, uint32_t h);
uint32_t f32_to_f16_rne(Mem& s, uint32_t xv);
uint32_t small_float_to_f32(Mem& s, uint32_t v, uint32_t bits_id);
uint32_t typed_f32_to_f16(Mem& s, uint32_t b);
uint32_t norm_f32_bits(Mem& s, uint32_t u, uint32_t n_id, uint32_t n_const);
uint32_t decode_field_const(Mem& s, uint32_t raw_v, uint8_t bits, uint8_t kind);
uint32_t decode_to_d16_const(Mem& s, uint32_t raw_v, uint8_t bits, uint8_t kind);
uint32_t decode_field_dyn(Mem& s, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id);
uint32_t decode_to_d16_dyn(Mem& s, uint32_t dec, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id);
uint32_t call_decode_field_dyn(Mem& s, uint32_t raw_v, uint32_t bits_id, uint32_t kind_id, bool d16);
void unpack_layout_const(Mem& s, uint8_t layout, const uint32_t raw[4], uint32_t f[4]);
uint32_t encode_norm_bits(Mem& s, uint32_t b, uint32_t bits_id, uint32_t is_signed);
uint32_t encode_small_float(Mem& s, uint32_t b, uint32_t bits_id);
uint32_t encode_field_const(Mem& s, uint32_t val_f32, uint32_t val_u, uint32_t val_s, uint8_t bits, uint8_t kind,
                            bool d16);
uint32_t encode_field_dyn(Mem& s, uint32_t val_f32, uint32_t val_u, uint32_t val_s, uint32_t bits_id, uint32_t kind_id);
uint32_t call_encode_field_dyn(Mem& s, uint32_t vf, uint32_t vu, uint32_t vs, uint32_t bits_id, uint32_t kind_id);
void formatted_addr_bounds(Mem& s, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t bidx, uint32_t boff,
                           uint32_t so, uint32_t esize, uint32_t& addr0, uint32_t& inb);
void load_element(Mem& s, uint32_t inb, uint32_t addr0, uint32_t esize, uint32_t raw[4]);
FmtChannels fmt_channels(Mem& s, uint32_t w3, uint32_t meta64, int want_n);
uint32_t fmt_channel_value(Mem& s, const FmtChannels& f, int c, uint32_t dec, bool d16);
int fmt_load_sites(Mem& s);
bool fmt_load_out_of_line(Mem& s);
void emit_buf_load_fmt_const(Mem& s, const BufOperands& o, uint8_t fmt, bool d16, int want_n, uint32_t ch[4]);
void emit_buf_store_fmt_const(Mem& s, const BufOperands& o, uint8_t fmt, bool d16, const uint32_t d[4]);
uint32_t buf_load_fmt_gen_helper(Mem& s, bool d16, int want_n);
uint32_t buf_load_fmt_helper(Mem& s, bool d16, int want_n);
uint32_t buf_store_fmt_helper(Mem& s, bool d16);
// The base of the descriptor of the access being written: its operand (Mem::given_base), else made of the
// descriptor's words 0 and 1 where the access stands.
uint32_t desc_base(Mem& s, uint32_t w0, uint32_t w1);

// IR dominators (spv_mem_range.cpp)
bool ir_dominates(SpvEmitCtx& ctx, BlockId a, BlockId b);

// Where a pointer comes from, and the program's own words (spv_mem_origin.cpp)
bool root_arg(const IrModule& ir, ValueId v, ArgKind kind, uint32_t* idx = nullptr);
bool view_hi(const IrModule& ir, ValueId v, uint32_t& idx);
bool loaded(const IrModule& ir, ValueId v, int depth = 0);
bool from_pc(const IrModule& ir, ValueId v, int depth = 0);
uint32_t code_base_word(const IrModule& ir);
CodeTable code_table(Mem& s);
uint32_t code_word(Mem& s, const CodeTable& t, uint32_t w);
uint32_t load_code(Mem& s, const CodeTable& t, uint32_t a);

// Direct-root descriptor word provenance and entry-point guard helpers (spv_mem_origin.cpp, spv_mem_range.cpp)
bool root_word_materialized(const SpvEmitCtx& ctx, const RootWord& rw);
uint32_t emit_root_word(Mem& s, const RootWord& rw);

// Direct-root V# buffer metadata specialization provenance & fact lookup (Stage 2A-1, spv_mem_origin.cpp /
// spv_mem_range.cpp).
static_assert(std::is_trivially_copyable_v<RootBufferMetaFact>);
static_assert(std::is_standard_layout_v<RootBufferMetaFact>);
void set_root_buffer_meta(SpvEmitCtx& ctx, std::span<const RootBufferMetaFact> facts);
bool has_active_root_buffer_meta(const SpvEmitCtx& ctx);
std::span<const RootBufferMetaFact> active_root_buffer_meta(const SpvEmitCtx& ctx,
                                                            std::vector<RootBufferMetaFact>& scratch);

ResolvedBufMeta resolve_buf_meta_for_words(const SpvEmitCtx& ctx, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir,
                                           ValueId w3_ir);
std::vector<BufferMetaSlotRecipe> build_buffer_meta_slot_recipes(const IrModule& ir, bool direct_addresses = false,
                                                                 std::span<const RootBufferMetaFact> active_facts = {},
                                                                 bool interior_pairs = false);
void publish_buffer_meta_slot_recipes(SpvEmitCtx& ctx);
struct EntrySbufGuard {
    uint32_t ok = 0;    // entry-point uniform bool: extent >= max_end && (w0 & (align - 1)) == 0
    uint32_t align = 4; // proven base alignment in bytes (4, 8, or 16) when `ok` is true
};
uint32_t entry_fmt_meta(Mem& s, ValueId w3);
// The numeric class of an image descriptor's format from its word 1: 0 float, 1 signed, 2 unsigned (the head of
// the body's decode; LowImgClass is this).
uint32_t emit_img_format_class(Mem& s, uint32_t word1);

NativeBufferWitness storage_witness(Mem& s, native_buf::ViewKind kind, uint32_t w0, uint32_t w1, uint32_t w2,
                                    uint32_t w3);
NativeBufferWitness texel_witness(Mem& s, native_buf::ViewKind kind, uint32_t w0, uint32_t w1, uint32_t w2,
                                  uint32_t w3);
uint32_t native_ssbo_var(Mem& s, bool writable);
uint32_t native_ssbo_load(Mem& s, uint32_t var, uint32_t slot, uint32_t dword_idx);
void native_ssbo_store(Mem& s, uint32_t var, uint32_t slot, uint32_t dword_idx, uint32_t val);
uint32_t native_texel_load(Mem& s, bool storage, uint32_t slot, uint32_t cls, uint32_t coord_i32);
void native_texel_store(Mem& s, uint32_t slot, uint32_t cls, uint32_t coord_i32, uint32_t val_v4u);

// Native buffer descriptor heap & entry guard planning (spv_mem_native.cpp)
std::vector<uint32_t> compute_loop_depths(const SpvEmitCtx& ctx);
struct CbvUboBinding {
    uint32_t binding_slot = 0;   // 0..kMaxCbvUboSlots-1 -> set 2 binding (11 + binding_slot)
    uint32_t declared_bytes = 0; // byte span of declared Uniform array (<= 65536)
    bool valid = false;
};
// The dwords of a scalar-buffer load that some instruction reads (bit k: dword k), and the load itself where the
// host's facts hold it in place (spv_mem_scalar.cpp; LowMemLoad with kLowMemSbuf is the latter).
uint32_t sbuf_used_words(Mem& s, ValueId id);
void sbuf_direct_words(Mem& s, uint32_t used, uint32_t addr0, int n, uint32_t eff_align, uint32_t off_c,
                       uint32_t* vals);
// ... and the load under its descriptor's entry guard (LowGuardedLoad is this).
struct EntrySbufGuard;
void sbuf_guarded_words(Mem& s, uint32_t base, uint32_t w1, uint32_t w2, uint32_t off_c, int n, const EntrySbufGuard& g,
                        uint32_t* vals, uint32_t used = ~0u);
// ... and the load that tests its offset against the descriptor's limit (LowLimitLoad is this): what was decided
// of it before it is written, and the values it reads.
struct SbufLimit {
    int n = 0;
    bool off_is_const = false;
    uint32_t off_c = 0;    // the constant offset, a multiple of 4
    ValueId off = 0;       // the offset where it is not constant (its low two bits are dropped)
    uint32_t off_umax = 0; // ... and the most it can be
    bool fact_extent_covers = false, limit_const = false, lim_hi_known_zero = false;
    uint64_t limit64 = 0; // the constant limit
    bool w0_aligned4 = false;
    uint32_t base48 = 0, lim_lo = 0, lim_hi = 0, lim_hi_nz = 0;
    uint32_t al4 = 0; // whether the base is a multiple of 4, where a decode holds it; else it is tested from w0
    uint32_t w0 = 0;
};
void sbuf_limit_words(Mem& s, const SbufLimit& L, uint32_t* vals, uint32_t used = ~0u);
// ... and the load through a native binding of its descriptor (LowCbvLoad, LowSsboLoad are these).
struct CbvUboBinding;
struct BufSsboBinding;
void sbuf_cbv_words(Mem& s, ValueId id, const IrInst& ins, const SbufStatics& st, const CbvUboBinding& cbv,
                    uint32_t* vals);
void sbuf_ssbo_words(Mem& s, ValueId id, const IrInst& ins, const SbufStatics& st, const BufSsboBinding& ssbo,
                     uint32_t* vals);
// The general formatted functions' calls, a formatted load's result from its channels, and a witnessed texel
// binding's element (spv_mem.cpp; LowFmtLoadFn, LowFmtStoreFn, LowTexelLoad and LowTexelStore are these).
struct FmtFn {
    uint32_t w[4] = {}, bidx = 0, boff = 0, so = 0, meta64 = 0;
    ValueId exec = 0; // read where the access is looked up
    bool d16 = false;
    int want_n = 0;
};
void fmt_load_fn(Mem& s, const FmtFn& f, uint32_t ch[4]);
void fmt_store_fn(Mem& s, const FmtFn& f, uint32_t src_v4);
void fmt_pack(Mem& s, bool d16, int want_n, uint32_t old_dst0, const uint32_t ch[4], uint32_t vals[4]);
void texel_load_words(Mem& s, const NativeBufferWitness& nw, uint32_t bidx, ValueId exec, int want_n, uint32_t* ch);
void texel_store(Mem& s, const NativeBufferWitness& nw, uint32_t bidx, const uint32_t d[4]);
// An access through a witnessed native binding (spv_mem.cpp): its offsets as values with what is known of them,
// the test that says whether it reads the binding, its first dword there, and the dwords' reads and writes.
struct WitOffsets {
    uint32_t bidx = 0, boff = 0, so = 0;
    bool bidx_zero = false, boff_const = false, boff_zero = false, so_const = false, so_zero = false;
    bool off_align4 = false;
    uint32_t boff_val = 0, so_val = 0;
};
struct WitUse {
    uint32_t use_nat = 0, raw_ok = 0, raw_off64 = 0;
};
WitUse witness_use(Mem& s, const WitOffsets& o, const NativeBufferWitness& nw, int n);
uint32_t witness_index(Mem& s, const WitOffsets& o, uint32_t stride, const WitUse& u, ValueId exec);
void slot_load_words(Mem& s, const NativeBufferWitness& nw, uint32_t base_idx, int n, uint32_t* vals);
void slot_store_words(Mem& s, uint32_t slot, uint32_t base_idx, int n, const uint32_t* v);
// A buffer load or store of dwords through the storage block bound for its descriptor (spv_mem.cpp; LowSsboLoad
// with kLowSsboRecords and LowSsboStore are these).
void buf_ssbo_load_words(Mem& s, const BufOperands& o, const BufSsboBinding& ssbo, int n, uint32_t* vals);
void buf_ssbo_store(Mem& s, const IrInst& ins, const BufSsboBinding& ssbo);
// A descriptor's limit (count * stride) as two words and whether the high one is not zero.
struct DescLimit {
    uint32_t lo = 0, hi = 0, hi_nz = 0;
};
DescLimit desc_limit(Mem& s, uint32_t w1, uint32_t w2, bool stride_known, uint32_t eff_stride);
// The module's descriptor plan (desc_plan.h), which the planners below and ensure_vsharp_plan apply.
const DescPlan& desc_plan_of(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth);
void plan_cbv_ubo_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth);
uint32_t cbv_ubo_var(Mem& s, uint32_t binding_slot, uint32_t declared_bytes);
// Sentinel dword index guaranteed out-of-bounds for any Vulkan StorageBuffer (<= 4 GiB maxStorageBufferRange), so
// robustBufferAccess2 returns 0 on loads without branching. Leaves >= 16 indices of headroom for multi-dword loads.
inline constexpr uint32_t kSsboOobDwordIdx = 0x7ffffff0u;

struct BufSsboBinding {
    uint32_t binding_slot = 0; // 0..kMaxBufSsboSlots-1 -> set 2 binding (27 + binding_slot)
    bool writable = false;
    bool stride_align4 = false; // explicit host/PGO contract that dynamic stride is a multiple of 4
    bool non_writable = false;  // true iff SPIR-V StorageBuffer member may carry DecNonWritable
    bool valid = false;
};
void plan_buf_ssbo_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth);
uint32_t buf_ssbo_var(Mem& s, uint32_t binding_slot, bool writable);
uint32_t ssbo_resolved_base_align(Mem& s, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir,
                                  uint32_t known_w0_align = 0);
uint32_t ssbo_base_dw_delta(Mem& s, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir, uint32_t w0_id,
                            uint32_t known_w0_align = 0);
uint32_t buf_ssbo_load_u32(Mem& s, uint32_t var, uint32_t idx);
void buf_ssbo_store_u32(Mem& s, uint32_t var, uint32_t idx, uint32_t val);
// A direct binding with a validated extent covering all n dwords (1..4).
void buf_ssbo_load_in_bounds(Mem& s, uint32_t var, uint32_t idx, int n, uint32_t* out, uint32_t align);
// VK_NV_raw_access_chains (SPV_NV_raw_access_chains): vector load/store (n in 2..4) at 4/8/16-byte-aligned
// dword index `idx`, with hardware per-component (or per-element when proven in-bounds / all-or-nothing) OOB
// robustness.
void buf_ssbo_load_vec(Mem& s, uint32_t var, uint32_t idx, int n, uint32_t* out, uint32_t align = 4,
                       bool per_elem = false);
void buf_ssbo_store_vec(Mem& s, uint32_t var, uint32_t idx, int n, const uint32_t* vals, uint32_t align = 4,
                        bool per_elem = false);
void buf_ssbo_load_struct(Mem& s, uint32_t var, uint32_t stride_bytes, uint32_t elem_idx, uint32_t byte_off, int n,
                          uint32_t* out, uint32_t align);
void buf_ssbo_store_struct(Mem& s, uint32_t var, uint32_t stride_bytes, uint32_t elem_idx, uint32_t byte_off, int n,
                           const uint32_t* vals, uint32_t align);
void plan_native_buffer_slots(SpvEmitCtx& ctx, const std::vector<uint32_t>& loop_depth);

// Per-operation lowerings (spv_mem.cpp, spv_mem_scalar.cpp)
void set_results(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, const uint32_t* vals);
void load_words(Mem& s, uint32_t addr, int n, uint32_t* vals, uint32_t on = 0, uint32_t align = 4);
uint32_t block_var(Mem& s, uint32_t b);
// A scalar load past its address (spv_mem_scalar.cpp), for its Low form too.
uint32_t scalar_live(Mem& s, uint32_t on, uint32_t game, const CodeTable& own);
void scalar_load_words(Mem& s, uint32_t addr, uint32_t game, uint32_t on, int n, const CodeTable& own, uint32_t* vals,
                       uint32_t align = 4, uint32_t used = ~0u);
void scalar_code_words(Mem& s, uint32_t at, int n, uint32_t* vals);
bool lower_ubo_load(Mem& s, ValueId id, const IrInst& ins);
// A uniform block's words (spv_mem_scalar.cpp), for the load's Low form too (LowBlockLoad).
void block_load_words(Mem& s, uint32_t blk, uint32_t off, uint32_t p, int n, uint32_t* vals, uint32_t used = ~0u);
BufOperands buf_operands(Mem& s, const IrInst& ins);
uint32_t exec_on(Mem& s, ValueId exec);
std::vector<uint32_t> fmt_args(Mem& s, std::vector<uint32_t> args, ValueId exec);
// The operands with nothing taken as known of them: their values alone.
inline BufOperands without_statics(const BufOperands& o) {
    BufOperands r{};
    std::copy(o.w, o.w + 4, r.w);
    std::copy(o.w_ir, o.w_ir + 4, r.w_ir);
    r.bidx = o.bidx, r.boff = o.boff, r.so = o.so;
    r.exec = o.exec;
    r.cur_block = o.cur_block;
    return r;
}

// A buffer load, store or atomic past its address and bounds (spv_mem.cpp), for its Low form too (LowBufLoad,
// LowBufStore, LowBufAtomic): what was decided of it before it is written.
struct BufForm {
    int n = 1;                         // dwords
    bool u16 = false;                  // one halfword instead
    int8_t ok_first = -1, ok_all = -1; // whether the first dword (the halfword), and all, are known inside: 1, 0, -1
    uint32_t addr_align = 1;           // what is known of the address
    bool off_align4 = false;           // its offset from the base is a multiple of 4
    bool fact_aligned4 = false;        // (an atomic) the host's facts make the address a multiple of 4
    uint32_t addr = 0;                 // the device address
    ValueId exec = 0;
    uint32_t w0 = 0; // the descriptor's word 0 (the base's low bits tell the address's alignment)
};
void buf_load_words(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside,
                    const std::function<uint32_t()>& bytes_inside, uint32_t* vals);
void buf_store_words(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside,
                     const std::function<uint32_t()>& bytes_inside, const uint32_t* v);
uint32_t buf_atomic_word(Mem& s, const BufForm& F, const std::function<uint32_t()>& first_inside, AtomicOp op,
                         uint32_t d0, uint32_t d1);
// A formatted buffer load past its address and bounds (spv_mem.cpp, spv_mem_format.cpp), for its Low form too
// (LowBufLoadFmt): what was decided of it before it is written.
struct BufFmtForm {
    int want_n = 4;          // channels
    bool d16 = false;        // 16-bit channels
    uint32_t addr_align = 1; // what is known of the address
    bool off_align4 = false; // its offset from the base is a multiple of 4
    uint32_t addr = 0;       // the device address
    ValueId exec = 0;
    uint32_t w0 = 0, w3 = 0; // the descriptor's words 0 (alignment of the base) and 3 (which channel reads which)
    // a format that is known:
    uint8_t fmt = 0;
    int8_t inside = -1;     // whether its element is known inside the buffer: 1, 0, -1
    int dst_sel_const = -1; // word 3's bits 11:0, where known
};
void buf_own_fmt_load(Mem& s, const BufFmtForm& F, uint32_t inb, uint32_t* vals);
void buf_fmt_load_dyn(Mem& s, const BufFmtForm& F, uint32_t meta64, uint32_t kind, uint32_t esize, uint32_t ncomp,
                      uint32_t bw0, const std::function<uint32_t()>& inside, uint32_t* out_ch);
// A global access past its address (spv_mem.cpp), for the access's Low form too (spv_serialize.cpp).
uint32_t live_outside_code(Mem& s, uint32_t live, uint32_t game, const CodeTable& t);
void code_load_words(Mem& s, uint32_t a, int n, bool u16, uint32_t* vals);
void global_load_words(Mem& s, uint32_t a, uint32_t dv, uint32_t on, int n, bool u16, const CodeTable& t,
                       uint32_t addr_align, uint32_t* vals);
void global_store_words(Mem& s, uint32_t a, ValueId exec, int n, const uint32_t* v, uint32_t addr_align);
uint32_t global_atomic_at(Mem& s, AtomicOp op, uint32_t a, ValueId exec, uint32_t d0, uint32_t d1);
uint32_t atomic_rmw(Mem& s, AtomicOp op, uint32_t p, uint32_t d0, uint32_t d1);

// --- Buffer addressing -------------------------------------------------------------------------------------------

// A buffer access's address and range check (V#: base 47:0, stride w1 29:16, NUM_RECORDS w2, OOB_SELECT w3 29:28), as
// sim/memops.py buffer_bounds, measured: `ok(end)` says whether the bytes up to `end` past the access's start are in.
struct BufAddr {
    uint32_t addr0 = 0;
    uint32_t w2_id = 0, boff = 0, stride = 0, boff64 = 0, boff_so64 = 0, stride64 = 0, w2_64 = 0;
    uint32_t idx_in = 0, m2 = 0, is_m0 = 0, is_m2 = 0, lt_m2 = 0;
    bool bidx_zero = false, bidx_const = false;
    bool boff_zero = false, boff_const = false;
    bool so_zero = false, so_const = false;
    bool stride_const = false, w2_const = false;
    uint32_t bidx_val = 0, boff_val = 0, so_val = 0, stride_val = 0, w2_val = 0;
    uint32_t bidx_umax = ~0u, boff_umax = ~0u, so_umax = ~0u;
    int mode_const = -1;   // 0..3 when w3[29:28] is statically known, else -1 (dynamic)
    int8_t m2_known = -1;  // 0/1 when w2 != 0 is statically known, else -1
    int8_t idx_known = -1; // 0/1 when bidx < w2 is statically known, else -1
    bool addr_computed = true;

    void init(Mem& s, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t bidx, uint32_t boff_in, uint32_t so,
              bool bidx_zero_in, bool bidx_const_in, uint32_t bidx_val_in, bool boff_zero_in, bool boff_const_in,
              uint32_t boff_val_in, bool so_zero_in, bool so_const_in, uint32_t so_val_in, bool stride_const_in,
              uint32_t stride_val_in, bool w2_const_in, uint32_t w2_val_in, int mode_const_in,
              uint32_t bidx_umax_in = ~0u, uint32_t boff_umax_in = ~0u, uint32_t so_umax_in = ~0u, ValueId w0_ir = 0,
              ValueId w1_ir = 0, BlockId cur_blk = 0, bool compute_addr = true) {
        addr_computed = compute_addr;
        const uint32_t base =
            compute_addr ? ((w0_ir && w1_ir) ? desc_base(s, w0, w1) : s.x.addr48_sign_ext(w0, w1)) : 0u;
        w2_id = w2;
        boff = boff_in;
        bidx_zero = bidx_zero_in;
        bidx_const = bidx_const_in;
        bidx_val = bidx_val_in;
        boff_zero = boff_zero_in;
        boff_const = boff_const_in;
        boff_val = boff_val_in;
        so_zero = so_zero_in;
        so_const = so_const_in;
        so_val = so_val_in;
        stride_const = stride_const_in;
        stride_val = stride_val_in;
        w2_const = w2_const_in;
        w2_val = w2_val_in;
        mode_const = mode_const_in;
        bidx_umax = bidx_umax_in;
        boff_umax = boff_umax_in;
        so_umax = so_umax_in;

        const bool need_stride = !bidx_zero || mode_const == 0 || mode_const < 0;
        if (need_stride) {
            stride = stride_const
                         ? s.c(stride_val)
                         : s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w1, s.c(16)), s.c(0x3fff));
            if (compute_addr)
                stride64 = stride_const ? s.c64(stride_val) : s.u64(stride);
        }
        const bool need_boff = !(boff_zero && so_zero) || mode_const == 0 || mode_const == 3 || mode_const < 0;
        if (need_boff) {
            boff64 = boff_const ? s.c64(boff_val) : s.u64(boff);
            if (boff_const && so_const)
                boff_so64 = s.c64(uint64_t(boff_val) + uint64_t(so_val));
            else
                boff_so64 = so_zero     ? boff64
                            : boff_zero ? s.u64(so)
                                        : s.bin_op(spv::OpIAdd, s.u64(so), boff64, s.t_u64);
        }
        if (mode_const == 3 || mode_const < 0)
            w2_64 = w2_const ? s.c64(w2_val) : s.u64(w2);

        if (compute_addr) {
            // Form element base `base + bidx * stride` BEFORE adding constant/per-field `boff_so64` so sibling field
            // loads off the same structured buffer element CSE `base + bidx * stride` into a single pointer.
            uint32_t a = base;
            if (bidx_const && stride_const && boff_const && so_const) {
                const uint64_t total_off =
                    uint64_t(bidx_val) * uint64_t(stride_val) + uint64_t(boff_val) + uint64_t(so_val);
                a = s.add64(a, total_off);
            } else {
                if (!bidx_zero && !(stride_const && stride_val == 0)) {
                    if (bidx_const && stride_const)
                        a = s.add64(a, uint64_t(bidx_val) * uint64_t(stride_val));
                    else
                        a = s.bin_op(spv::OpIAdd, a, s.bin_op(spv::OpIMul, s.u64(bidx), stride64, s.t_u64), s.t_u64);
                }
                if (!(boff_zero && so_zero)) {
                    if (boff_const && so_const)
                        a = s.add64(a, uint64_t(boff_val) + uint64_t(so_val));
                    else
                        a = s.bin_op(spv::OpIAdd, a, boff_so64, s.t_u64);
                }
            }
            addr0 = a;
        }

        // what is known of the count and the index (desc_plan.h, BufBound: one rule for the writer and the lowering)
        BufBound bd = bound();
        bd.know(bidx_zero, bidx_const, bidx_val, bidx_umax);
        m2_known = bd.m2_known, idx_known = bd.idx_known;
        if (mode_const != 3) {
            m2 = m2_known >= 0 ? s.x.cbool(m2_known != 0) : s.cmp(spv::OpINotEqual, w2, s.c(0));
            idx_in = bidx_zero ? m2 : idx_known >= 0 ? s.x.cbool(idx_known != 0) : s.cmp(spv::OpULessThan, bidx, w2);
        }
        if (mode_const < 0) {
            const uint32_t mode = s.bin_op(spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, w3, s.c(28)), s.c(3));
            is_m0 = s.eq(mode, s.c(0));
            is_m2 = s.eq(mode, s.c(2));
            lt_m2 = s.cmp(spv::OpULessThan, mode, s.c(2));
        }
    }

    BufAddr(Mem& s, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t bidx, uint32_t boff_in, uint32_t so) {
        init(s, w0, w1, w2, w3, bidx, boff_in, so, false, false, 0, false, false, 0, false, false, 0, false, 0, false,
             0, -1);
    }
    BufAddr(Mem& s, const BufOperands& o, bool compute_addr = true) {
        init(s, o.w[0], o.w[1], o.w[2], o.w[3], o.bidx, o.boff, o.so, o.bidx_zero, o.bidx_const, o.bidx_val,
             o.boff_zero, o.boff_const, o.boff_val, o.so_zero, o.so_const, o.so_val, o.stride_const, o.stride_val,
             o.w2_const, o.w2_val, o.mode_const, o.bidx_umax, o.boff_umax, o.so_umax, o.w_ir[0], o.w_ir[1], o.cur_block,
             compute_addr);
    }

    // Compile-time bounds proof for constant `end_val`: returns 1 if guaranteed in-bounds, 0 if guaranteed OOB, else
    // -1.
    BufBound bound() const {
        BufBound b;
        b.mode_const = mode_const;
        b.stride_const = stride_const, b.stride_val = stride_val;
        b.boff_const = boff_const, b.boff_val = boff_val, b.boff_umax = boff_umax;
        b.so_const = so_const, b.so_val = so_val, b.so_umax = so_umax;
        b.w2_const = w2_const, b.w2_val = w2_val;
        b.m2_known = m2_known, b.idx_known = idx_known;
        return b;
    }
    int8_t ok_const(uint64_t end_val) const { return bound().ok_const(end_val); }

    // `end` a u64 id (used for single-check n==1 loads/stores and formatted loads)
    uint32_t ok_id(Mem& s, uint32_t end, bool end_const = false, uint64_t end_val = 0) const {
        assert(addr_computed && "BufAddr::ok_id requires compute_addr=true (stride64)");
        if (end_const) {
            const int8_t kc = ok_const(end_val);
            if (kc >= 0)
                return s.x.cbool(kc != 0);
        }
        auto end_m0 = [&] {
            return (boff_const && end_const) ? s.c64(uint64_t(boff_val) + end_val)
                                             : s.bin_op(spv::OpIAdd, boff64, end, s.t_u64);
        };
        auto end_m3 = [&] {
            return (boff_const && so_const && end_const) ? s.c64(uint64_t(boff_val) + uint64_t(so_val) + end_val)
                                                         : s.bin_op(spv::OpIAdd, boff_so64, end, s.t_u64);
        };
        if (mode_const == 0) {
            if (end_const && stride_const &&
                ((boff_const && uint64_t(boff_val) + end_val <= uint64_t(stride_val)) ||
                 (boff_umax != ~0u && uint64_t(boff_umax) + end_val <= uint64_t(stride_val))))
                return idx_in;
            const uint32_t within_stride = s.cmp(spv::OpULessThanEqual, end_m0(), stride64);
            return idx_known == 1 ? within_stride : s.land(idx_in, within_stride);
        }
        if (mode_const == 1)
            return idx_in;
        if (mode_const == 2)
            return m2;
        if (mode_const == 3) {
            if (end_const && boff_const && so_const) {
                const uint64_t e64 = uint64_t(boff_val) + uint64_t(so_val) + end_val;
                if (e64 > 0xffffffffull)
                    return s.x.cbool(false);
                return s.cmp(spv::OpULessThanEqual, s.c(uint32_t(e64)), w2_id);
            }
            return s.cmp(spv::OpULessThanEqual, end_m3(), w2_64);
        }
        const uint32_t m0 = s.land(idx_in, s.cmp(spv::OpULessThanEqual, end_m0(), stride64));
        const uint32_t m3 = s.cmp(spv::OpULessThanEqual, end_m3(), w2_64);
        const uint32_t in01 = s.m.op(spv::OpSelect, s.t_bool, {is_m0, m0, idx_in});
        const uint32_t in23 = s.m.op(spv::OpSelect, s.t_bool, {is_m2, m2, m3});
        return s.m.op(spv::OpSelect, s.t_bool, {lt_m2, in01, in23});
    }
    // Remaining in-bounds bytes clamped to [0, 0xffffffff]: for multi-word (n >= 2) accesses where ok() is checked
    // n+1 times, collapsing all four OOB_SELECT modes into one u32 turns each per-word check into `end <= rem`.
    uint32_t rem_bytes(Mem& s) const {
        const uint32_t z = s.c(0), all = s.c(~0u);
        auto make_m0 = [&] {
            if (stride_const && boff_const) {
                if (boff_val > stride_val)
                    return z;
                const uint32_t diff = s.c(stride_val - boff_val);
                return idx_known == 1 ? diff : idx_known == 0 ? z : s.sel(idx_in, diff, z);
            }
            if (boff_zero)
                return idx_known == 1 ? stride : idx_known == 0 ? z : s.sel(idx_in, stride, z);
            return s.sel(s.land(idx_in, s.cmp(spv::OpULessThanEqual, boff, stride)),
                         s.bin_op(spv::OpISub, stride, boff), z);
        };
        auto make_m3 = [&] {
            if (boff_const && so_const) {
                const uint64_t off64 = uint64_t(boff_val) + uint64_t(so_val);
                if (off64 > 0xffffffffull)
                    return z;
                if (w2_const)
                    return s.c(off64 <= w2_val ? uint32_t(w2_val - off64) : 0u);
                if (off64 == 0)
                    return w2_id;
                const uint32_t oc = s.c(uint32_t(off64));
                return s.sel(s.cmp(spv::OpULessThanEqual, oc, w2_id), s.bin_op(spv::OpISub, w2_id, oc), z);
            }
            if (so_zero && boff_zero)
                return w2_id;
            return s.sel(s.cmp(spv::OpULessThanEqual, boff_so64, w2_64),
                         s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpISub, w2_64, boff_so64, s.t_u64)}), z);
        };
        if (mode_const == 0)
            return make_m0();
        if (mode_const == 1)
            return idx_known == 1 ? all : idx_known == 0 ? z : s.sel(idx_in, all, z);
        if (mode_const == 2)
            return m2_known == 1 ? all : m2_known == 0 ? z : s.sel(m2, all, z);
        if (mode_const == 3)
            return make_m3();
        const uint32_t m0 = make_m0();
        const uint32_t m1 = s.sel(idx_in, all, z);
        const uint32_t m2v = s.sel(m2, all, z);
        const uint32_t m3 = make_m3();
        return s.sel(lt_m2, s.sel(is_m0, m0, m1), s.sel(is_m2, m2v, m3));
    }
    uint32_t ok_u32(Mem& s, uint32_t end) const { return ok_id(s, s.u64(end)); }
    uint32_t ok(Mem& s, uint64_t end) const { return ok_id(s, s.c64(end), true, end); }
};

} // namespace xlat::ir::mem
