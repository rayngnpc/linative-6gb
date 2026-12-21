// The memory writer (E3): where a pointer comes from (design 5.2) when the origin pass gave no fact, and the
// program's own words (s_getpc addresses), carried over from src/emit/memory.cpp.
#include "spv_mem_impl.h"

#include <algorithm>
#include <bit>

namespace xlat::ir::mem {

// --- Where a pointer comes from (design 5.2) -------------------------------------------------------------------

bool root_arg(const IrModule& ir, ValueId v, ArgKind kind, uint32_t* idx) {
    const IrInst& i = ir.insts[v];
    if (i.op != Op::Entry || entry_kind(i.imm) != EntryKind::RootArg || ArgKind(entry_arg_kind(i.imm)) != kind)
        return false;
    if (idx)
        *idx = entry_index(i.imm);
    return true;
}

// A root view's high half, with fields ORed in above its 48-bit address (VS_Clear's stride, s_bitset1 of bit 16+).
bool view_hi(const IrModule& ir, ValueId v, uint32_t& idx) {
    for (int depth = 0; depth < 8; depth++) {
        if (root_arg(ir, v, ArgKind::view_hi, &idx))
            return true;
        const IrInst& i = ir.insts[v];
        uint32_t c = 0;
        if (i.op == Op::IOr && ir.is_const32(i.args[1], c) && !(c & 0xffff))
            v = i.args[0];
        else if (i.op == Op::IOr && ir.is_const32(i.args[0], c) && !(c & 0xffff))
            v = i.args[1];
        else if (i.op == Op::IBitset1 && ir.is_const32(i.args[1], c) && (c & 31) >= 16)
            v = i.args[0];
        else
            return false;
    }
    return false;
}

bool is_root_srv(const IrModule& ir, ValueId lo, ValueId hi) {
    uint32_t ilo = 0, ihi = 0;
    if (!root_arg(ir, lo, ArgKind::view_lo, &ilo) || !view_hi(ir, hi, ihi) || ihi != ilo + 1)
        return false;
    for (const RootSig::View& v : ir.rs.views)
        if (v.dword == ilo)
            return !v.uav;
    return false;
}

// A value read from memory by a scalar load (through Phis whose every incoming value is one).
bool loaded(const IrModule& ir, ValueId v, int depth) {
    const IrInst& i = ir.insts[v];
    if (i.op == Op::Extract) {
        const Op src = ir.as_lifted(i.args[0]).op;
        return src == Op::SLoad || src == Op::SBufferLoad || src == Op::UboLoad;
    }
    if (i.op == Op::Phi && depth < 8) {
        for (size_t k = 0; k < i.extra.size(); k += 2)
            if (i.extra[k] != v && !loaded(ir, i.extra[k], depth + 1))
                return false;
        return !i.extra.empty();
    }
    return false;
}

// A value computed from s_getpc's (the program's own words).
bool from_pc(const IrModule& ir, ValueId v, int depth) {
    const IrInst& i = ir.insts[v];
    if (i.op == Op::GetPc64)
        return true;
    if (depth >= 12 || i.op == Op::Entry || i.op == Op::Phi)
        return false;
    for (ValueId a : i.args)
        if (a && from_pc(ir, a, depth + 1))
            return true;
    return false;
}

// The geometry stage's driver record (s[8:9] at launch, which the shell builds, stage_geometry.cpp): its high half,
// also where the program keeps only bits 7:0 of it (`s_and_b32 sN, s9, 0xff`). On the console the record lies below
// 2^40, where that mask is a move; the host's may lie above, so it is kept a move. 0 when `hi` is neither.
ValueId driver_record_hi(const IrModule& ir, ValueId hi) {
    auto is_rec_hi = [&](ValueId v) {
        const IrInst& i = ir.insts[v];
        return i.op == Op::Entry && entry_kind(i.imm) == EntryKind::GsDriverRecHi;
    };
    if (is_rec_hi(hi))
        return hi;
    const IrInst& i = ir.insts[hi];
    uint32_t c = 0;
    if (i.op == Op::IAnd &&
        ((is_rec_hi(i.args[0]) && ir.is_const32(i.args[1], c)) ||
         (is_rec_hi(i.args[1]) && ir.is_const32(i.args[0], c))) &&
        (c & 0xff) == 0xff)
        return is_rec_hi(i.args[0]) ? i.args[0] : i.args[1];
    return 0;
}

Origin pointer_origin(const IrModule& ir, ValueId lo, ValueId hi) {
    uint32_t c = 1, ilo = 0, ihi = 0;
    if (ir.is_const32(hi, c) && c == 0) {
        if (root_arg(ir, lo, ArgKind::table) || root_arg(ir, lo, ArgKind::res_heap))
            return Origin::TableOrResHeap;
        if (root_arg(ir, lo, ArgKind::smp_heap))
            return Origin::SmpHeap;
    }
    if ((root_arg(ir, lo, ArgKind::view_lo, &ilo) && view_hi(ir, hi, ihi) && ihi == ilo + 1) ||
        (loaded(ir, lo) && loaded(ir, hi)))
        return Origin::Final;
    if (from_pc(ir, lo) && from_pc(ir, hi))
        return Origin::Code;
    return Origin::Unknown;
}

// --- The program's own words (design 5.2: s_getpc addresses), carried over from src/emit/memory.cpp -------------

// The first word of the program a read through s_getpc can reach: when every s_getpc's low half is used only by an
// add of a constant (the table's offset) and every such target lies past the last instruction, the targets' lowest,
// less the most negative global offset; else 0 (the whole program). A 25,162-word Private array is a blowup on RADV.
uint32_t code_base_word(const IrModule& ir) {
    if (ir.code_words <= 64)
        return 0;
    std::vector<std::vector<ValueId>> users(ir.insts.size());
    uint32_t max_end = 0;
    int32_t min_neg_flat = 0;
    for (size_t v = 1; v < ir.insts.size(); v++) {
        const IrInst& i = ir.insts[v];
        max_end = std::max(max_end, i.orig_pc + 12u); // an instruction is at most 12 bytes
        if (i.flags & IF_Dead)
            continue;
        for (ValueId a : i.args)
            if (a)
                users[a].push_back(ValueId(v));
        if (i.op == Op::Phi) {
            for (size_t k = 0; k + 1 < i.extra.size(); k += 2)
                if (i.extra[k])
                    users[i.extra[k]].push_back(ValueId(v));
        } else {
            for (ValueId a : i.extra)
                if (a)
                    users[a].push_back(ValueId(v));
        }
        if (i.op == Op::GlobalLoad && from_pc(ir, i.args[0]))
            min_neg_flat = std::min(min_neg_flat, int32_t(uint32_t(i.imm)));
    }
    uint64_t min_target = ~0ull;
    for (size_t v = 1; v < ir.insts.size(); v++) {
        if ((ir.insts[v].flags & IF_Dead) || ir.insts[v].op != Op::GetPc64 || ir.insts[v].sub != 0)
            continue;
        for (ValueId u : users[v]) {
            if (ir.insts[u].op == Op::Hi32)
                continue;
            if (ir.insts[u].op != Op::Lo32)
                return 0;
            for (ValueId w : users[u]) {
                const IrInst& add = ir.insts[w];
                uint32_t c = 0;
                const ValueId other = add.args[0] == u ? add.args[1] : add.args[0];
                if ((add.op != Op::IAdd && add.op != Op::IAddCarry) || !ir.is_const32(other, c))
                    return 0;
                const int64_t t = int64_t(ir.insts[v].imm) + int64_t(int32_t(c));
                if (t < 0)
                    return 0;
                min_target = std::min(min_target, uint64_t(t));
            }
        }
    }
    if (min_target == ~0ull || min_target < max_end || min_target >= uint64_t(ir.code_words) * 4u)
        return 0;
    const uint64_t adj = uint64_t(-int64_t(min_neg_flat));
    const uint64_t base = min_target > adj ? min_target - adj : 0;
    return base >= max_end ? uint32_t(base / 4u) : 0;
}

// The program's words from base_word as an unwritten Private constant array (chunked in rows of 4,096 past one
// constant's 65,532 words). Both RADV (nir_opt_large_constants -> .rodata) and NVIDIA (constant bank LDC) lower an
// unwritten Private constant array to constant-cache loads with zero per-thread local scratch, avoiding the
// if-conversion explosion and VGPR spills of multi-hundred-case OpSwitch helpers (e.g. 23721/23762 hair: 15/20
// RADV spills -> 0, 21228 foliage: 512 B -> 16 B RTX scratch).
CodeTable code_table(Mem& s) {
    CodeTable t;
    const IrModule& ir = s.ir;
    const auto base_it = s.x.writer_cache.find("mem.code.base");
    if (base_it != s.x.writer_cache.end()) {
        t.base_word = base_it->second;
    } else {
        t.base_word = code_base_word(*s.x.program); // of the program: a lowered global load no longer names its offset
        s.x.writer_cache["mem.code.base"] = t.base_word;
    }
    t.words = ir.code_words - t.base_word;
    t.chunked = t.words > 65532u;
    if (const auto var_it = s.x.writer_cache.find("mem.code.var"); var_it != s.x.writer_cache.end()) {
        t.var = var_it->second;
        return t;
    }
    const std::vector<uint32_t> key = Mem::encode("xlat.mem.code");
    if ((t.var = s.find_named(key))) {
        s.x.writer_cache["mem.code.var"] = t.var;
        return t;
    }
    auto composite = [&](uint32_t ty, const std::vector<uint32_t>& elems) {
        const uint32_t cc = s.m.id();
        s.m.globals.push_back(uint32_t(elems.size() + 3) << 16 | spv::OpConstantComposite);
        s.m.globals.push_back(ty);
        s.m.globals.push_back(cc);
        s.m.globals.insert(s.m.globals.end(), elems.begin(), elems.end());
        return cc;
    };
    uint32_t at = 0, cc = 0;
    if (!t.chunked) {
        at = s.m.t_array(s.t_u32, t.words);
        std::vector<uint32_t> w(t.words);
        for (uint32_t k = 0; k < t.words; k++)
            w[k] = s.c(ir.code[t.base_word + k]);
        cc = composite(at, w);
    } else {
        constexpr uint32_t kChunk = 4096u;
        const uint32_t rows = (t.words + kChunk - 1u) / kChunk;
        const uint32_t row_ty = s.m.t_array(s.t_u32, kChunk);
        at = s.m.t_array(row_ty, rows);
        std::vector<uint32_t> outer, row(kChunk);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t j = 0; j < kChunk; j++) {
                const uint32_t k = r * kChunk + j;
                row[j] = s.c(k < t.words ? ir.code[t.base_word + k] : 0u);
            }
            outer.push_back(composite(row_ty, row));
        }
        cc = composite(at, outer);
    }
    t.var = s.m.id();
    spv::Module::put(s.m.globals, spv::OpVariable, {s.m.t_ptr(spv::Private, at), t.var, spv::Private, cc});
    s.x.interface.push_back(t.var);
    s.put_name(t.var, key);
    s.x.writer_cache["mem.code.var"] = t.var;
    return t;
}

uint32_t code_word(Mem& s, const CodeTable& t, uint32_t w) {
    const uint32_t p = s.m.t_ptr(spv::Private, s.t_u32);
    if (!t.chunked)
        return s.m.op(spv::OpLoad, s.t_u32, {s.m.op(spv::OpAccessChain, p, {t.var, w})});
    return s.m.op(
        spv::OpLoad, s.t_u32,
        {s.m.op(spv::OpAccessChain, p,
                {t.var, s.bin_op(spv::OpShiftRightLogical, w, s.c(12)), s.bin_op(spv::OpBitwiseAnd, w, s.c(4095))})});
}

// A dword of the program's own words at an s_getpc address (the low two bits dropped, as a scalar load does). Past the
// last word the console's code range holds s_code_end filler (code_end_words of them, measured 28 to 43 in every game
// payload), which is what it reads there; past that, zero, never memory at an address no buffer has.
uint32_t load_code(Mem& s, const CodeTable& t, uint32_t a) {
    const uint64_t base = kPcBase + uint64_t(t.base_word) * 4u;
    const uint32_t rel = s.bin_op(spv::OpISub, a, s.c64(base), s.t_u64);
    const uint32_t inside = s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(t.words) * 4u));
    const uint32_t w = s.m.op(spv::OpUConvert, s.t_u32, {s.bin_op(spv::OpShiftRightLogical, rel, s.c(2), s.t_u64)});
    const uint32_t v = code_word(s, t, s.sel(inside, w, s.c(0)));
    const uint32_t filler = s.cmp(spv::OpULessThan, rel, s.c64(uint64_t(t.words + s.ir.code_end_words) * 4u));
    return s.sel(inside, v, s.sel(filler, s.c(0xbf9f0000u), s.c(0)));
}

// --- Direct-root descriptor word provenance (for entry-point uniform guards) -------------------------------------

RootWord extract_root_word(const IrModule& ir, ValueId v) {
    for (int d = 0; d < 16 && v && v < ir.insts.size(); d++) {
        const Op op = ir.insts[v].op;
        if (op == Op::Copy ||
            (op == Op::Bitcast && (ir.insts[v].ty == Ty::U32 || ir.insts[v].ty == Ty::F32) &&
             ir.insts[v].args[0] < ir.insts.size() &&
             (ir.insts[ir.insts[v].args[0]].ty == Ty::U32 || ir.insts[ir.insts[v].args[0]].ty == Ty::F32))) {
            v = ir.insts[v].args[0];
            continue;
        }
        break;
    }
    if (!v || v >= ir.insts.size())
        return {};
    const IrInst& i = ir.insts[v];
    uint32_t c = 0;
    if (ir.is_const32(v, c))
        return {RootWord::Const, 0, 0, c};
    if (i.op == Op::Entry && entry_kind(i.imm) == EntryKind::RootArg)
        return {RootWord::RootArg, 0, v, 0};
    if (i.op == Op::LowRootWord) // the root word itself, as lower_buf.cpp reads one
        return {RootWord::Ubo, uint32_t(i.imm & 0xff), i.args[0], uint32_t(i.imm >> 8)};
    if (i.op == Op::Extract && i.args[0] && i.args[0] < ir.insts.size()) {
        const IrInst& u = ir.as_lifted(i.args[0]); // the load, whatever op a lowering gave it
        if (u.op == Op::UboLoad) {
            const uint32_t blk = uint32_t(u.imm >> 32);
            const uint32_t off = uint32_t(u.imm);
            if (blk >= kUniformBlockCount)
                return {};
            const uint32_t word_off = off + 4u * uint32_t(i.sub);
            if (blk == 3)
                return {RootWord::Ubo, blk, 0, word_off};
            const ValueId base = canon_copy(ir, u.args[0]);
            if (!base || base >= ir.insts.size())
                return {};
            const IrInst& b = ir.insts[base];
            if (b.op == Op::Entry && entry_kind(b.imm) == EntryKind::RootArg)
                return {RootWord::Ubo, blk, base, word_off};
            uint32_t bc = 0;
            if (ir.is_const32(base, bc))
                return {RootWord::Ubo, blk, 0, (bc & 63u) + word_off};
        }
    }
    return {};
}

std::string root_word_key(const RootWord& rw) {
    switch (rw.kind) {
    case RootWord::Ubo:
        return "u" + std::to_string(rw.blk) + ":" + std::to_string(rw.root_arg) + ":" + std::to_string(rw.val);
    case RootWord::Const:
        return "c" + std::to_string(rw.val);
    case RootWord::RootArg:
        return "r" + std::to_string(rw.root_arg);
    default:
        return {};
    }
}

bool root_word_materialized(const SpvEmitCtx& ctx, const RootWord& rw) {
    if (rw.kind == RootWord::None)
        return false;
    if (rw.kind == RootWord::Ubo) {
        if (rw.blk >= kUniformBlockCount || ctx.ir.block_bytes[rw.blk] == 0)
            return false;
        if (rw.root_arg && (rw.root_arg >= ctx.block_val.size() || !ctx.block_val[rw.root_arg]))
            return false;
        const uint32_t limit_bytes = std::max(1u, (ctx.ir.block_bytes[rw.blk] + 63u) / 4u) * 4u;
        const uint32_t max_off = rw.val + ((rw.blk != 3 && rw.root_arg) ? 63u : 0u);
        return max_off < limit_bytes;
    }
    if (rw.kind == RootWord::RootArg)
        return rw.root_arg && rw.root_arg < ctx.block_val.size() && ctx.block_val[rw.root_arg] != 0;
    return true;
}

// The same asked before anything is emitted: an entry value has its SPIR-V value where the body begins exactly when
// it is live.
bool root_word_readable(const IrModule& ir, const RootWord& rw) {
    const auto live_entry = [&](ValueId v) {
        return v && v < ir.insts.size() && ir.insts[v].op == Op::Entry && !(ir.insts[v].flags & IF_Dead);
    };
    if (rw.kind == RootWord::None)
        return false;
    if (rw.kind == RootWord::Ubo) {
        if (rw.blk >= kUniformBlockCount || ir.block_bytes[rw.blk] == 0)
            return false;
        if (rw.root_arg && !live_entry(rw.root_arg))
            return false;
        const uint32_t limit_bytes = std::max(1u, (ir.block_bytes[rw.blk] + 63u) / 4u) * 4u;
        const uint32_t max_off = rw.val + ((rw.blk != 3 && rw.root_arg) ? 63u : 0u);
        return max_off < limit_bytes;
    }
    if (rw.kind == RootWord::RootArg)
        return live_entry(rw.root_arg);
    return true;
}

uint32_t emit_root_word(Mem& s, const RootWord& rw) {
    if (rw.kind == RootWord::Const)
        return s.c(rw.val);
    if (rw.kind == RootWord::RootArg)
        return s.x.val(rw.root_arg);
    const uint32_t var = block_var(s, rw.blk);
    // Uniform blocks are uvec4[] (ArrayStride 16); descriptor table offsets (P & 63) are multiples of 32 B (16 B).
    const uint32_t ptr = s.m.t_ptr(spv::Uniform, s.t_u32);
    const uint32_t v4_off = rw.val >> 4;
    const uint32_t comp = (rw.val >> 2) & 3u;
    uint32_t v4_idx = s.c(v4_off);
    if (rw.blk != 3 && rw.root_arg) {
        const uint32_t base_v4 =
            s.bin_op(spv::OpShiftRightLogical, s.bin_op(spv::OpBitwiseAnd, s.x.val(rw.root_arg), s.c(63)), s.c(4));
        v4_idx = v4_off ? s.bin_op(spv::OpIAdd, base_v4, s.c(v4_off)) : base_v4;
    }
    return s.m.op(spv::OpLoad, s.t_u32, {s.m.op(spv::OpAccessChain, ptr, {var, s.c(0), v4_idx, s.c(comp)})});
}

// --- Static known-bits, small constant format sets, and canonical descriptor keys --------------------------------

namespace {

bool collect_small_fmts(const IrModule& ir, ValueId v, uint8_t out_fmts[2], int& count, ValueId* visited, int& nvis,
                        int depth) {
    v = canon_copy(ir, v);
    if (!v || v >= ir.insts.size() || depth >= 10)
        return false;
    for (int i = 0; i < nvis; i++)
        if (visited[i] == v)
            return true;
    const KnownBits kb = known_bits(ir, v);
    uint32_t f = 0;
    if (kb.field_const(12, 0x7fu, f)) {
        const uint8_t fb = uint8_t(f);
        for (int i = 0; i < count; i++)
            if (out_fmts[i] == fb)
                return true;
        if (count >= 2)
            return false;
        out_fmts[count++] = fb;
        return true;
    }
    if (nvis >= 16)
        return false;
    visited[nvis++] = v;
    const IrInst& ins = ir.insts[v];
    if (ins.op == Op::Select || ins.op == Op::LaneSelect) {
        return collect_small_fmts(ir, ins.args[1], out_fmts, count, visited, nvis, depth + 1) &&
               collect_small_fmts(ir, ins.args[2], out_fmts, count, visited, nvis, depth + 1);
    }
    if (ins.op == Op::Phi && !ins.extra.empty()) {
        bool any = false;
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
            if (canon_copy(ir, ins.extra[k]) == v)
                continue;
            any = true;
            if (!collect_small_fmts(ir, ins.extra[k], out_fmts, count, visited, nvis, depth + 1))
                return false;
        }
        return any;
    }
    return false;
}

bool same_b1(const IrModule& ir, ValueId a, ValueId b) {
    a = canon_copy(ir, a);
    b = canon_copy(ir, b);
    if (!a || !b)
        return false;
    if (a == b)
        return true;
    if (a < ir.insts.size() && b < ir.insts.size()) {
        const IrInst& ia = ir.insts[a];
        const IrInst& ib = ir.insts[b];
        if (ia.op == Op::MaskLaneBit && ib.op == Op::MaskLaneBit &&
            canon_copy(ir, ia.args[0]) == canon_copy(ir, ib.args[0]))
            return true;
    }
    return false;
}

} // namespace

KnownBits known_bits(const IrModule& ir, ValueId v, int depth, ValueId active_exec, bool track_shl64) {
    if (!v || v >= ir.insts.size() || depth >= 12)
        return {};
    if (active_exec)
        active_exec = canon_copy(ir, active_exec);
    const IrInst& ins = ir.insts[v];
    auto kb = [&](ValueId x) { return known_bits(ir, x, depth + 1, active_exec, track_shl64); };
    KnownBits r{};
    switch (ins.op) {
    case Op::Const32: {
        const uint32_t c = uint32_t(ins.imm);
        return {~c, c};
    }
    case Op::Undef:
        return {~0u, 0u};
    case Op::Entry: {
        const EntryKind ek = entry_kind(ins.imm);
        if (ek == EntryKind::DriverZero ||
            (!ir.compute_shell && ir.stage == Stage::pixel && ek == EntryKind::PrimMask)) {
            return {~0u, 0u};
        }
        if (!ir.compute_shell && ek == EntryKind::RootArg) {
            const ArgKind ak = ArgKind(entry_arg_kind(ins.imm));
            if (ak == ArgKind::view_hi)
                return {0xffff0000u, 0u};
            if (ak == ArgKind::view_lo)
                return {3u, 0u}; // D3D12 root CBV/SRV/UAV GPUVA is >= 4-byte aligned
        }
        return {};
    }
    case Op::Copy:
        return kb(ins.args[0]);
    case Op::ReadFirstLane:
        return known_bits(ir, ins.args[0], depth + 1, 0, track_shl64);
    case Op::Bitcast:
        if (ins.args[0] && ins.args[0] < ir.insts.size() &&
            (ir.insts[ins.args[0]].ty == Ty::U32 || ir.insts[ins.args[0]].ty == Ty::F32))
            return kb(ins.args[0]);
        return {};
    case Op::Lo32: {
        const ValueId src = canon_copy(ir, ins.args[0]);
        if (src && src < ir.insts.size()) {
            const IrInst& si = ir.insts[src];
            if (si.op == Op::Pack64 || si.op == Op::Addr48SignExt)
                return kb(si.args[0]);
            if (track_shl64 && si.op == Op::IShl64) {
                const KnownBits sh_kb = kb(si.args[1]);
                if (sh_kb.is_const()) {
                    const uint32_t sh = sh_kb.value() & 63u;
                    if (sh >= 32u)
                        return {~0u, 0u};
                    const ValueId base64 = canon_copy(ir, si.args[0]);
                    KnownBits lo_kb{};
                    if (base64 && base64 < ir.insts.size() &&
                        (ir.insts[base64].op == Op::Pack64 || ir.insts[base64].op == Op::Addr48SignExt))
                        lo_kb = kb(ir.insts[base64].args[0]);
                    if (sh == 0u)
                        return lo_kb;
                    const uint32_t low_mask = (1u << sh) - 1u;
                    return {(lo_kb.zero << sh) | low_mask, lo_kb.one << sh};
                }
            }
        }
        return {};
    }
    case Op::Hi32: {
        const ValueId src = canon_copy(ir, ins.args[0]);
        if (src && src < ir.insts.size() && ir.insts[src].op == Op::Pack64)
            return kb(ir.insts[src].args[1]);
        return {};
    }
    case Op::Extract: {
        const ValueId src = ins.args[0];
        if (src && src < ir.insts.size() && ins.sub == 0) {
            if (ir.insts[src].op == Op::IAddCarry)
                r = KnownBits::add(kb(ir.insts[src].args[0]), kb(ir.insts[src].args[1]));
            else if (ir.insts[src].op == Op::ISubBorrow)
                r = KnownBits::sub(kb(ir.insts[src].args[0]), kb(ir.insts[src].args[1]));
        }
        break;
    }
    case Op::IAnd:
        r = KnownBits::bit_and(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IOr:
        r = KnownBits::bit_or(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IOr3:
        r = KnownBits::bit_or(KnownBits::bit_or(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::IAndOr:
        r = KnownBits::bit_or(KnownBits::bit_and(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::IAndN2:
        r = KnownBits::bit_andn2(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IOrN2:
        r = KnownBits::bit_orn2(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::INot:
        r = KnownBits::bit_not(kb(ins.args[0]));
        break;
    case Op::IXor:
        r = KnownBits::bit_xor(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IShl: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[1], sh))
            r = KnownBits::shl_const(kb(ins.args[0]), sh);
        break;
    }
    case Op::ILShr: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[1], sh))
            r = KnownBits::lshr_const(kb(ins.args[0]), sh);
        break;
    }
    case Op::IAShr: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[1], sh))
            r = KnownBits::ashr_const(kb(ins.args[0]), sh);
        break;
    }
    case Op::IBitset0: {
        uint32_t bit = 0;
        if (ir.is_const32(ins.args[1], bit))
            r = KnownBits::bitset0(kb(ins.args[0]), bit);
        break;
    }
    case Op::IBitset1: {
        uint32_t bit = 0;
        if (ir.is_const32(ins.args[1], bit))
            r = KnownBits::bitset1(kb(ins.args[0]), bit);
        break;
    }
    case Op::IBfeU: {
        uint32_t off = 0, w = 0;
        if (ir.is_const32(ins.args[1], off) && ir.is_const32(ins.args[2], w))
            r = KnownBits::bfe_const(kb(ins.args[0]), off, w, false);
        break;
    }
    case Op::IBfeS: {
        uint32_t off = 0, w = 0;
        if (ir.is_const32(ins.args[1], off) && ir.is_const32(ins.args[2], w))
            r = KnownBits::bfe_const(kb(ins.args[0]), off, w, true);
        break;
    }
    case Op::IBfi:
        r = KnownBits::bit_bfi(kb(ins.args[0]), kb(ins.args[1]), kb(ins.args[2]));
        break;
    case Op::IAlignBit: {
        uint32_t s = 0;
        if (ir.is_const32(ins.args[2], s))
            r = KnownBits::align_bit_const(kb(ins.args[0]), kb(ins.args[1]), s);
        break;
    }
    case Op::IMinU:
        r = KnownBits::umin(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMaxU:
        r = KnownBits::umax(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMin3U:
        r = KnownBits::umin(KnownBits::umin(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::IMax3U:
        r = KnownBits::umax(KnownBits::umax(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::IAdd:
        r = KnownBits::add(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IAdd3:
        r = KnownBits::add(KnownBits::add(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::ISub:
        r = KnownBits::sub(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMul:
        r = KnownBits::mul(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMul24U:
        r = KnownBits::mul24u(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMad24U:
        r = KnownBits::add(KnownBits::mul24u(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::IMul24S:
        r = KnownBits::mul24s(kb(ins.args[0]), kb(ins.args[1]));
        break;
    case Op::IMad24S:
        r = KnownBits::add(KnownBits::mul24s(kb(ins.args[0]), kb(ins.args[1])), kb(ins.args[2]));
        break;
    case Op::ILshlAdd: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[1], sh))
            r = KnownBits::add(KnownBits::shl_const(kb(ins.args[0]), sh), kb(ins.args[2]));
        break;
    }
    case Op::IAddLshl: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[2], sh))
            r = KnownBits::shl_const(KnownBits::add(kb(ins.args[0]), kb(ins.args[1])), sh);
        break;
    }
    case Op::ILshlOr: {
        uint32_t sh = 0;
        if (ir.is_const32(ins.args[1], sh))
            r = KnownBits::bit_or(KnownBits::shl_const(kb(ins.args[0]), sh), kb(ins.args[2]));
        break;
    }
    case Op::Select:
    case Op::LaneSelect: {
        if (active_exec && same_b1(ir, ins.args[0], active_exec))
            return kb(ins.args[1]);
        r = KnownBits::join(kb(ins.args[1]), kb(ins.args[2]));
        break;
    }
    case Op::Phi: {
        if (!ins.extra.empty() && depth < 6) {
            uint32_t z = ~0u, o = ~0u;
            bool any = false;
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                const ValueId inc = ins.extra[k];
                if (inc == v)
                    continue;
                // The incoming lane mask can be from an earlier loop iteration.
                const KnownBits ki = known_bits(ir, inc, depth + 1, 0, track_shl64);
                z &= ki.zero;
                o &= ki.one;
                any = true;
                if (!z && !o)
                    break;
            }
            if (any)
                r = {z, o};
        }
        break;
    }
    default:
        break;
    }
    if ((ir.passes_run & Pass_Uniformity) && ins.ty == Ty::U32) {
        if (ins.umin == ins.umax) {
            r.zero |= ~ins.umin;
            r.one |= ins.umin;
        } else if (ins.umax < 0xffffffffu) {
            const uint32_t lz = ins.umax ? uint32_t(std::countl_zero(ins.umax)) : 32u;
            if (lz > 0)
                r.zero |= lz >= 32u ? ~0u : (~0u << (32u - lz));
        }
    }
    if (r.conflict())
        return {};
    return r;
}

uint32_t value_umax(const IrModule& ir, ValueId v, const KnownBits& kb, ValueId active_exec) {
    uint32_t hi = ~kb.zero;
    v = canon_copy(ir, v);
    if (active_exec) {
        for (int d = 0;
             d < 8 && v && v < ir.insts.size() && (ir.insts[v].op == Op::LaneSelect || ir.insts[v].op == Op::Select) &&
             same_b1(ir, ir.insts[v].args[0], active_exec);
             d++)
            v = canon_copy(ir, ir.insts[v].args[1]);
    }
    if ((ir.passes_run & Pass_Uniformity) && v && v < ir.insts.size() && ir.insts[v].ty == Ty::U32)
        hi = std::min(hi, ir.insts[v].umax);
    return hi;
}

int small_const_buf_fmts(const IrModule& ir, ValueId w3_ir, uint8_t out_fmts[2], int depth) {
    int count = 0, nvis = 0;
    ValueId visited[16] = {};
    if (!collect_small_fmts(ir, w3_ir, out_fmts, count, visited, nvis, depth))
        return 0;
    return count;
}

std::string desc_word_key(const IrModule& ir, ValueId v) {
    v = canon_copy(ir, v);
    if (!v || v >= ir.insts.size())
        return "v0";
    const RootWord rw = extract_root_word(ir, v);
    if (rw.kind != RootWord::None && (!ir.compute_shell || rw.kind != RootWord::Ubo))
        return "rw:" + root_word_key(rw);
    const IrInst& ins = ir.insts[v];
    if (ins.op == Op::Extract && ins.args[0] && ins.args[0] < ir.insts.size())
        return "e" + std::to_string(ins.args[0]) + "." + std::to_string(ins.sub);
    return "v" + std::to_string(v);
}

uint64_t fnv1a_key(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (char ch : s)
        h = (h ^ uint8_t(ch)) * 0x100000001b3ull;
    return h | 1ull;
}

// --- Stage 2A-1 direct-root V# buffer metadata provenance, canonicalization & lookup -----------------------------

namespace {

constexpr const char* kCtxRootBufferMetaKey = "mem.root_buffer_meta_facts";
constexpr uint64_t kMaxScalarExtent = 0xffffffffull * 0x3fffull;

bool sanitize_root_buffer_meta_fact(const RootBufferMetaFact& in, RootBufferMetaFact& out) {
    out = {};
    if (in.root_table >= 3u || (in.byte_offset & 3u) != 0u || uint32_t(in.byte_offset) + 16u > 0x10000u)
        return false;
    uint8_t fm = uint8_t(in.field_mask & kBufMetaAll);
    if ((fm & kBufMetaStride) && in.stride > 0x3fffu)
        fm &= uint8_t(~kBufMetaStride);
    if ((fm & kBufMetaOobMode) && in.oob_mode > 3u)
        fm &= uint8_t(~kBufMetaOobMode);
    if ((fm & kBufMetaFormat) && in.format > 127u)
        fm &= uint8_t(~kBufMetaFormat);
    if ((fm & kBufMetaBaseAlign) && !(in.base_align == 4u || in.base_align == 8u || in.base_align == 16u))
        fm &= uint8_t(~kBufMetaBaseAlign);
    if ((fm & kBufMetaScalarExtent) && (in.scalar_extent_min == 0ull || in.scalar_extent_min > kMaxScalarExtent))
        fm &= uint8_t(~kBufMetaScalarExtent);
    if (!fm)
        return false;
    out.root_table = in.root_table;
    out.field_mask = fm;
    out.byte_offset = in.byte_offset;
    out.root_dword = in.root_dword;
    out.stride = (fm & kBufMetaStride) ? in.stride : 0u;
    out.oob_mode = (fm & kBufMetaOobMode) ? in.oob_mode : 0u;
    out.format = (fm & kBufMetaFormat) ? in.format : 0u;
    out.base_align = (fm & kBufMetaBaseAlign) ? in.base_align : 0u;
    out.reserved = 0u;
    out.scalar_extent_min = (fm & kBufMetaScalarExtent) ? in.scalar_extent_min : 0ull;
    return true;
}

RootWord extract_spec_root_word_impl(const IrModule& ir, ValueId v, int depth, std::vector<ValueId>& active_params) {
    for (int d = 0; d < 16 && v && v < ir.insts.size(); d++) {
        const IrInst& ins = ir.insts[v];
        if (ins.op == Op::Copy || ins.op == Op::ReadFirstLane ||
            (ins.op == Op::Bitcast && (ins.ty == Ty::U32 || ins.ty == Ty::F32) && ins.args[0] &&
             ins.args[0] < ir.insts.size() &&
             (ir.insts[ins.args[0]].ty == Ty::U32 || ir.insts[ins.args[0]].ty == Ty::F32))) {
            v = ins.args[0];
            continue;
        }
        break;
    }
    if (!v || v >= ir.insts.size() || depth >= 8)
        return {};
    const IrInst& i = ir.insts[v];
    if (i.op == Op::Param) {
        if (std::find(active_params.begin(), active_params.end(), v) != active_params.end())
            return {};
        int fn_idx = -1;
        for (size_t k = 0; k < ir.outlined.size(); ++k) {
            const auto& bs = ir.outlined[k].blocks;
            if (std::find(bs.begin(), bs.end(), i.block) != bs.end()) {
                fn_idx = int(k);
                break;
            }
        }
        if (fn_idx < 0)
            return {};
        const uint32_t pidx = uint32_t(i.imm);
        active_params.push_back(v);
        bool have = false;
        bool ok = true;
        RootWord agreed{};
        auto scan_calls = [&](BlockId cb) {
            if (!ok || cb >= ir.blocks.size())
                return;
            for (ValueId cid : ir.blocks[cb].body) {
                const IrInst& c = ir.insts[cid];
                if ((c.flags & IF_Dead) || c.op != Op::Call || int(c.imm) != fn_idx)
                    continue;
                if (pidx >= c.extra.size()) {
                    ok = false;
                    return;
                }
                const RootWord cw = extract_spec_root_word_impl(ir, c.extra[pidx], depth + 1, active_params);
                if (cw.kind != RootWord::Ubo) {
                    ok = false;
                    return;
                }
                if (!have) {
                    agreed = cw;
                    have = true;
                } else if (!(agreed == cw)) {
                    ok = false;
                    return;
                }
            }
        };
        for (BlockId cb : ir.rpo)
            if (cb < ir.blocks.size() && !ir.blocks[cb].dead)
                scan_calls(cb);
        for (const OutlinedFn& fn : ir.outlined)
            for (BlockId cb : fn.blocks)
                scan_calls(cb);
        active_params.pop_back();
        return (ok && have) ? agreed : RootWord{};
    }
    if (i.op == Op::Select || i.op == Op::LaneSelect) {
        const RootWord yes = extract_spec_root_word_impl(ir, i.args[1], depth + 1, active_params);
        if (yes.kind == RootWord::Ubo && yes == extract_spec_root_word_impl(ir, i.args[2], depth + 1, active_params))
            return yes;
        return {};
    }
    if (i.op == Op::Phi) {
        // Dynamic or multi-slot Phi origins are refused; only a degenerate Phi whose every non-self incoming arm
        // resolves to the identical direct-root UBO word is accepted.
        if (i.extra.empty() || depth >= 4)
            return {};
        bool have = false;
        RootWord agreed{};
        for (size_t k = 0; k + 1 < i.extra.size(); k += 2) {
            const ValueId inc = i.extra[k];
            if (inc == v)
                continue;
            const RootWord iw = extract_spec_root_word_impl(ir, inc, depth + 1, active_params);
            if (iw.kind != RootWord::Ubo)
                return {};
            if (!have) {
                agreed = iw;
                have = true;
            } else if (!(agreed == iw)) {
                return {};
            }
        }
        return have ? agreed : RootWord{};
    }
    return extract_root_word(ir, v);
}

} // namespace

RootWord extract_spec_root_word(const IrModule& ir, ValueId v, int depth) {
    std::vector<ValueId> active_params;
    return extract_spec_root_word_impl(ir, v, depth, active_params);
}

bool extract_unique_root_dword_u16(const IrModule& ir, const RootWord& rw, uint16_t& out_dword) {
    out_dword = RootBufferMetaFact::kAnyRootDword;
    if (rw.kind != RootWord::Ubo || rw.blk >= 3u || rw.val > 0xffffu)
        return false;
    if (!rw.root_arg || rw.root_arg >= ir.insts.size())
        return false;
    const IrInst& ra = ir.insts[rw.root_arg];
    if (ra.op != Op::Entry || entry_kind(ra.imm) != EntryKind::RootArg)
        return false;
    if (ArgKind(entry_arg_kind(ra.imm)) != ArgKind::table)
        return false;
    const uint32_t dw = entry_index(ra.imm);
    if (dw >= 0xffffu)
        return false;
    if (!ir.rs.tables.empty()) {
        if (rw.blk >= ir.rs.tables.size() || ir.rs.tables[rw.blk].dword != dw)
            return false;
    }
    out_dword = uint16_t(dw);
    return true;
}

bool buf_slot_has_unique_root_dword_origin(const IrModule& ir, uint8_t blk, uint16_t word_byte_offset,
                                           uint16_t expected_dword) {
    auto check_block = [&](BlockId b) -> bool {
        if (b >= ir.blocks.size())
            return true;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.as_lifted(id);
            if ((ins.flags & IF_Dead) || ins.op != Op::UboLoad)
                continue;
            const uint32_t ub = uint32_t(ins.imm >> 32);
            if (ub != blk)
                continue;
            const uint32_t base_off = uint32_t(ins.imm & 0xffffffffu);
            const uint32_t load_bytes = uint32_t(std::max<uint8_t>(ins.nresults, 1u)) * 4u;
            if (word_byte_offset < base_off || uint32_t(word_byte_offset) >= base_off + load_bytes)
                continue;
            RootWord probe;
            probe.kind = RootWord::Ubo;
            probe.blk = ub;
            probe.root_arg = canon_copy(ir, ins.args[0]);
            probe.val = word_byte_offset;
            uint16_t dw = RootBufferMetaFact::kAnyRootDword;
            if (!extract_unique_root_dword_u16(ir, probe, dw) || dw != expected_dword)
                return false;
        }
        return true;
    };
    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead && !check_block(b))
            return false;
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            if (!check_block(b))
                return false;
    return true;
}

RootBufferMetaFact lookup_root_buffer_meta(std::span<const RootBufferMetaFact> facts, uint8_t root_table,
                                           uint32_t byte_offset, uint16_t root_dword) {
    RootBufferMetaFact out{};
    if (facts.empty() || root_table >= 3u || (byte_offset & 3u) != 0u || byte_offset + 16u > 0x10000u)
        return out;
    const uint16_t off16 = uint16_t(byte_offset);
    uint8_t conflict_mask = 0;
    for (const RootBufferMetaFact& raw : facts) {
        RootBufferMetaFact f;
        if (!sanitize_root_buffer_meta_fact(raw, f))
            continue;
        if (f.root_table != root_table || f.byte_offset != off16)
            continue;
        if (f.root_dword != RootBufferMetaFact::kAnyRootDword && root_dword != RootBufferMetaFact::kAnyRootDword &&
            f.root_dword != root_dword)
            continue;
        if ((f.field_mask & kBufMetaStride) && !(conflict_mask & kBufMetaStride)) {
            if (!(out.field_mask & kBufMetaStride)) {
                out.field_mask |= kBufMetaStride;
                out.stride = f.stride;
            } else if (out.stride != f.stride) {
                conflict_mask |= kBufMetaStride;
                out.field_mask &= uint8_t(~kBufMetaStride);
                out.stride = 0u;
            }
        }
        if ((f.field_mask & kBufMetaOobMode) && !(conflict_mask & kBufMetaOobMode)) {
            if (!(out.field_mask & kBufMetaOobMode)) {
                out.field_mask |= kBufMetaOobMode;
                out.oob_mode = f.oob_mode;
            } else if (out.oob_mode != f.oob_mode) {
                conflict_mask |= kBufMetaOobMode;
                out.field_mask &= uint8_t(~kBufMetaOobMode);
                out.oob_mode = 0u;
            }
        }
        if ((f.field_mask & kBufMetaFormat) && !(conflict_mask & kBufMetaFormat)) {
            if (!(out.field_mask & kBufMetaFormat)) {
                out.field_mask |= kBufMetaFormat;
                out.format = f.format;
            } else if (out.format != f.format) {
                conflict_mask |= kBufMetaFormat;
                out.field_mask &= uint8_t(~kBufMetaFormat);
                out.format = 0u;
            }
        }
        if (f.field_mask & kBufMetaBaseAlign) {
            if (!(out.field_mask & kBufMetaBaseAlign)) {
                out.field_mask |= kBufMetaBaseAlign;
                out.base_align = f.base_align;
            } else {
                out.base_align = std::min(out.base_align, f.base_align);
            }
        }
        if (f.field_mask & kBufMetaScalarExtent) {
            if (!(out.field_mask & kBufMetaScalarExtent)) {
                out.field_mask |= kBufMetaScalarExtent;
                out.scalar_extent_min = f.scalar_extent_min;
            } else {
                out.scalar_extent_min = std::min(out.scalar_extent_min, f.scalar_extent_min);
            }
        }
    }
    if (out.field_mask) {
        out.root_table = root_table;
        out.byte_offset = off16;
        out.root_dword = root_dword;
    }
    return out;
}

std::vector<RootBufferMetaFact> canonicalize_root_buffer_meta(std::span<const RootBufferMetaFact> facts) {
    std::vector<RootBufferMetaFact> out;
    if (facts.empty())
        return out;
    std::vector<RootBufferMetaFact> tmp;
    tmp.reserve(facts.size());
    for (const RootBufferMetaFact& raw : facts) {
        RootBufferMetaFact f;
        if (sanitize_root_buffer_meta_fact(raw, f))
            tmp.push_back(f);
    }
    std::sort(tmp.begin(), tmp.end(), [](const RootBufferMetaFact& a, const RootBufferMetaFact& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        if (a.byte_offset != b.byte_offset)
            return a.byte_offset < b.byte_offset;
        return a.root_dword < b.root_dword;
    });
    out.reserve(tmp.size());
    for (size_t i = 0; i < tmp.size();) {
        const uint8_t tbl = tmp[i].root_table;
        const uint16_t off = tmp[i].byte_offset;
        const uint16_t dw = tmp[i].root_dword;
        size_t j = i + 1;
        while (j < tmp.size() && tmp[j].root_table == tbl && tmp[j].byte_offset == off && tmp[j].root_dword == dw)
            ++j;
        const RootBufferMetaFact merged =
            lookup_root_buffer_meta(std::span<const RootBufferMetaFact>(tmp.data() + i, j - i), tbl, off, dw);
        if (merged.field_mask)
            out.push_back(merged);
        i = j;
    }
    return out;
}

void set_root_buffer_meta(SpvEmitCtx& ctx, std::span<const RootBufferMetaFact> facts) {
    std::vector<uint32_t>& dst = ctx.writer_vec_cache[kCtxRootBufferMetaKey];
    dst.clear();
    const std::vector<RootBufferMetaFact> canon = canonicalize_root_buffer_meta(facts);
    dst.reserve(canon.size() * 5u);
    for (const RootBufferMetaFact& f : canon) {
        dst.push_back(uint32_t(f.root_table) | (uint32_t(f.field_mask) << 8) | (uint32_t(f.byte_offset) << 16));
        dst.push_back(uint32_t(f.root_dword) | (uint32_t(f.stride) << 16));
        dst.push_back(uint32_t(f.oob_mode) | (uint32_t(f.format) << 8) | (uint32_t(f.base_align) << 16));
        dst.push_back(uint32_t(f.scalar_extent_min & 0xffffffffu));
        dst.push_back(uint32_t(f.scalar_extent_min >> 32));
    }
}

bool has_active_root_buffer_meta(const SpvEmitCtx& ctx) {
    if (ctx.ir.compute_shell)
        return false;
    const auto it = ctx.writer_vec_cache.find(kCtxRootBufferMetaKey);
    return it != ctx.writer_vec_cache.end() && it->second.size() >= 5u && (it->second.size() % 5u) == 0u;
}

std::span<const RootBufferMetaFact> active_root_buffer_meta(const SpvEmitCtx& ctx,
                                                            std::vector<RootBufferMetaFact>& scratch) {
    scratch.clear();
    if (ctx.ir.compute_shell)
        return {};
    const auto it = ctx.writer_vec_cache.find(kCtxRootBufferMetaKey);
    if (it == ctx.writer_vec_cache.end() || it->second.size() < 5u || (it->second.size() % 5u) != 0u)
        return {};
    const auto& src = it->second;
    scratch.reserve(src.size() / 5u);
    for (size_t i = 0; i + 4 < src.size(); i += 5) {
        RootBufferMetaFact f;
        f.root_table = uint8_t(src[i] & 0xffu);
        f.field_mask = uint8_t((src[i] >> 8) & 0xffu);
        f.byte_offset = uint16_t(src[i] >> 16);
        f.root_dword = uint16_t(src[i + 1] & 0xffffu);
        f.stride = uint16_t(src[i + 1] >> 16);
        f.oob_mode = uint8_t(src[i + 2] & 0xffu);
        f.format = uint8_t((src[i + 2] >> 8) & 0xffu);
        f.base_align = uint8_t((src[i + 2] >> 16) & 0xffu);
        f.scalar_extent_min = uint64_t(src[i + 3]) | (uint64_t(src[i + 4]) << 32);
        scratch.push_back(f);
    }
    return scratch;
}

ResolvedBufMeta resolve_buf_meta_for_words(const SpvEmitCtx& ctx, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir,
                                           ValueId w3_ir) {
    if (!has_active_root_buffer_meta(ctx))
        return {};
    std::vector<RootBufferMetaFact> scratch;
    return resolve_buf_meta(ctx.ir, active_root_buffer_meta(ctx, scratch), w0_ir, w1_ir, w2_ir, w3_ir);
}

ResolvedBufMeta resolve_buf_meta(const IrModule& ir, std::span<const RootBufferMetaFact> facts, ValueId w0_ir,
                                 ValueId w1_ir, ValueId w2_ir, ValueId w3_ir) {
    ResolvedBufMeta r{};
    if (facts.empty())
        return r;

    auto resolve_word = [&](ValueId v, uint32_t word_delta, uint8_t& blk_out, uint32_t& slot_off_out,
                            uint16_t& dw_out) -> bool {
        if (!v || v >= ir.insts.size())
            return false;
        const RootWord rw = extract_spec_root_word(ir, v);
        uint16_t dw = RootBufferMetaFact::kAnyRootDword;
        if (!extract_unique_root_dword_u16(ir, rw, dw))
            return false;
        if (rw.val < word_delta)
            return false;
        const uint32_t slot_off = rw.val - word_delta;
        if ((slot_off & 3u) != 0u || slot_off + 16u > 0x10000u)
            return false;
        if (!buf_slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw))
            return false;
        blk_out = uint8_t(rw.blk);
        slot_off_out = slot_off;
        dw_out = dw;
        return true;
    };

    uint8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint16_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const bool ok0 = resolve_word(w0_ir, 0u, b0, s0, d0);
    const bool ok1 = resolve_word(w1_ir, 4u, b1, s1, d1);
    const bool ok2 = resolve_word(w2_ir, 8u, b2, s2, d2);
    const bool ok3 = resolve_word(w3_ir, 12u, b3, s3, d3);

    if (ok0) {
        const RootBufferMetaFact f = lookup_root_buffer_meta(facts, b0, s0, d0);
        if (f.field_mask & kBufMetaBaseAlign) {
            r.has_base_align = true;
            r.base_align = f.base_align;
        }
    }
    if (ok1) {
        const RootBufferMetaFact f = lookup_root_buffer_meta(facts, b1, s1, d1);
        if (f.field_mask & kBufMetaStride) {
            r.has_stride = true;
            r.stride = f.stride;
        }
    }
    if (ok0 && ok1 && ok2 && b0 == b1 && b0 == b2 && s0 == s1 && s0 == s2 && d0 == d1 && d0 == d2) {
        const RootBufferMetaFact f = lookup_root_buffer_meta(facts, b0, s0, d0);
        if (f.field_mask & kBufMetaScalarExtent) {
            r.has_scalar_extent = true;
            r.scalar_extent_min = f.scalar_extent_min;
        }
    }
    if (ok3) {
        const RootBufferMetaFact f = lookup_root_buffer_meta(facts, b3, s3, d3);
        if (f.field_mask & kBufMetaOobMode) {
            r.has_oob_mode = true;
            r.oob_mode = f.oob_mode;
        }
        if (f.field_mask & kBufMetaFormat) {
            r.has_format = true;
            r.format = f.format;
        }
    }
    return r;
}

} // namespace xlat::ir::mem
