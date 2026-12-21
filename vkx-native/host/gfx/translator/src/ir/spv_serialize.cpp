// The Low dialect's SPIR-V (spv_serialize.h).
#include "spv_serialize.h"

#include "lower.h"
#include "spv_mem_impl.h"

#include <functional>

namespace xlat::ir {

namespace {

// A structured `if (cond) { body }` around an effect, entered from a fresh block so that the body's result (a u32)
// can be merged by a phi: 0 where the branch is not taken. cond == 0: no test, the body runs where it stands.
uint32_t guarded_effect(SpvEmitCtx& ctx, uint32_t cond, const std::function<uint32_t()>& body) {
    if (!cond)
        return body();
    auto& m = ctx.m;
    const uint32_t pre = m.id(), then = m.id(), mg = m.id();
    m.op0(spv::OpBranch, {pre});
    m.label(pre);
    m.op0(spv::OpSelectionMerge, {mg, 0});
    m.op0(spv::OpBranchConditional, {cond, then, mg});
    m.label(then);
    ctx.cur_gen++;
    const uint32_t got = body();
    m.op0(spv::OpBranch, {mg});
    m.label(mg);
    ctx.cur_gen++;
    return got ? m.op(spv::OpPhi, ctx.t_u32, {got, then, ctx.c32(0), pre}) : 0;
}

// The local data share. Two encodings of the Workgroup share: a u32 array (every device), or one untyped variable
// with u16 / u32 / uvec2 views (TargetCaps::untyped_pointers), in which a halfword store is a store and an 8-aligned
// 8-byte access one access. The ring (lower.h) is an invocation's own Private u32 array in both.
struct LdsSerializer {
    SpvEmitCtx& ctx;
    const IrInst& ins;
    const bool ring;
    const bool untyped;

    LdsSerializer(SpvEmitCtx& c, const IrInst& i)
        : ctx(c), ins(i), ring(lds_is_ring(c.ir)), untyped(!ring && c.lds_untyped()) {
        if (!ring)
            ctx.ensure_lds(); // the ring is its shell's to declare
    }

    uint32_t c(uint32_t v) { return ctx.c32(v); }
    uint32_t and_(uint32_t a, uint32_t b) { return ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, a, b); }
    uint32_t shl(uint32_t a, uint32_t b) { return ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, a, b); }
    uint32_t shr(uint32_t a, uint32_t b) { return ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, a, b); }
    uint32_t word_of(uint32_t a) { return shr(a, c(2)); }
    // The bit offset of the halfword at byte address a within its dword.
    uint32_t half_shift(uint32_t a) { return shl(and_(a, c(2)), c(3)); }

    uint32_t word_ptr(uint32_t word) {
        if (!ring)
            return ctx.lds_ptr(word);
        return ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Private, ctx.t_u32), {ctx.v_lds, word});
    }
    uint32_t load_word(uint32_t word) {
        return ring ? ctx.m.op(spv::OpLoad, ctx.t_u32, {word_ptr(word)}) : ctx.lds_load_u32(word);
    }
    void store_word(uint32_t word, uint32_t v) {
        if (ring)
            ctx.m.op0(spv::OpStore, {word_ptr(word), v});
        else
            ctx.lds_store_u32(word, v);
    }
    // One 8-byte access is a valid spelling of two dwords where the lowering proved the address a multiple of 8.
    bool as_pair() const { return untyped && (ins.imm & kLowLdsAlign8) != 0 && ctx.lds_word_count() >= 2; }

    // An effect happens where its `pred` holds, and never after a tripped loop guard (as SpvEmitCtx::exec_guard_begin).
    uint32_t effect(const std::function<uint32_t()>& body) {
        uint32_t cond = ins.args[3] ? ctx.val(ins.args[3]) : 0;
        if (ctx.v_guard_tripped) {
            const uint32_t live =
                ctx.un_op(spv::OpLogicalNot, ctx.t_bool, ctx.m.op(spv::OpLoad, ctx.t_bool, {ctx.v_guard_tripped}));
            cond = cond ? ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, cond, live) : live;
        }
        return guarded_effect(ctx, cond, body);
    }

    bool inside(ValueId id) {
        const uint64_t size = uint64_t(ctx.lds_word_count()) * 4;
        ctx.set_val(id, size < ins.sub ? ctx.cbool(false)
                                       : ctx.bin_op(spv::OpULessThanEqual, ctx.t_bool, ctx.val(ins.args[0]),
                                                    c(uint32_t(size - ins.sub))));
        return true;
    }

    bool load(ValueId id) {
        const uint32_t a = ctx.val(ins.args[0]);
        switch (ins.sub) {
        case 4:
            ctx.set_val(id, load_word(word_of(a)));
            return true;
        case 2:
            if (untyped) {
                const uint32_t p = ctx.lds_ptr_u16(shr(a, c(1)));
                const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                const uint32_t h = ctx.m.op(spv::OpLoad, ctx.t_u16_type(), {p, mask, 2});
                ctx.set_val(id, ctx.m.op(spv::OpUConvert, ctx.t_u32, {h}));
            } else {
                ctx.set_val(id, and_(shr(load_word(word_of(a)), half_shift(a)), c(0xffff)));
            }
            return true;
        case 8:
            if (as_pair()) {
                const uint32_t p = ctx.lds_ptr_v2(shr(a, c(3)));
                const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                const uint32_t v2 = ctx.m.op(spv::OpLoad, ctx.m.t_vec(ctx.t_u32, 2), {p, mask, 8});
                ctx.set_tuple(id, {ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {v2, 0}),
                                   ctx.m.op(spv::OpCompositeExtract, ctx.t_u32, {v2, 1})});
            } else {
                const uint32_t w = word_of(a);
                const uint32_t lo = load_word(w);
                ctx.set_tuple(id, {lo, load_word(ctx.bin_op(spv::OpIAdd, ctx.t_u32, w, c(1)))});
            }
            return true;
        default:
            return ctx.unimplemented(ins);
        }
    }

    bool store() {
        const uint32_t a = ctx.val(ins.args[0]), d0 = ctx.val(ins.args[1]);
        switch (ins.sub) {
        case 4:
            effect([&] {
                store_word(word_of(a), d0);
                return 0u;
            });
            return true;
        case 8: {
            const uint32_t d1 = ctx.val(ins.args[2]);
            if (as_pair()) {
                const uint32_t v2 = ctx.m.op(spv::OpCompositeConstruct, ctx.m.t_vec(ctx.t_u32, 2), {d0, d1});
                const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                effect([&] {
                    ctx.m.op0(spv::OpStore, {ctx.lds_ptr_v2(shr(a, c(3))), v2, mask, 8});
                    return 0u;
                });
            } else {
                effect([&] {
                    const uint32_t w = word_of(a);
                    store_word(w, d0);
                    store_word(ctx.bin_op(spv::OpIAdd, ctx.t_u32, w, c(1)), d1);
                    return 0u;
                });
            }
            return true;
        }
        case 2:
            if (untyped) {
                const uint32_t h = ctx.m.op(spv::OpUConvert, ctx.t_u16_type(), {d0});
                const uint32_t mask = spv::MemAligned | (ctx.vulkan_memory_model ? spv::MemNonPrivatePointer : 0u);
                effect([&] {
                    ctx.m.op0(spv::OpStore, {ctx.lds_ptr_u16(shr(a, c(1))), h, mask, 2});
                    return 0u;
                });
            } else {
                // The dword's other half may be another invocation's to store at the same time: this half is cleared
                // and set atomically, each a DS instruction that orders nothing beyond itself.
                const uint32_t sh = half_shift(a);
                const uint32_t keep = ctx.un_op(spv::OpNot, ctx.t_u32, shl(c(0xffff), sh));
                const uint32_t set = shl(and_(d0, c(0xffff)), sh);
                effect([&] {
                    const uint32_t q = word_ptr(word_of(a));
                    ctx.m.op(spv::OpAtomicAnd, ctx.t_u32, {q, c(spv::ScopeWorkgroup), c(0), keep});
                    ctx.m.op(spv::OpAtomicOr, ctx.t_u32, {q, c(spv::ScopeWorkgroup), c(0), set});
                    return 0u;
                });
            }
            return true;
        default:
            return ctx.unimplemented(ins);
        }
    }

    bool atomic(ValueId id) {
        uint16_t o = 0;
        switch (AtomicOp(ins.sub)) {
        case AtomicOp::Add:
            o = spv::OpAtomicIAdd;
            break;
        case AtomicOp::Sub:
            o = spv::OpAtomicISub;
            break;
        case AtomicOp::And:
            o = spv::OpAtomicAnd;
            break;
        case AtomicOp::Or:
            o = spv::OpAtomicOr;
            break;
        case AtomicOp::UMin:
            o = spv::OpAtomicUMin;
            break;
        case AtomicOp::UMax:
            o = spv::OpAtomicUMax;
            break;
        case AtomicOp::SMin:
            o = spv::OpAtomicSMin;
            break;
        case AtomicOp::SMax:
            o = spv::OpAtomicSMax;
            break;
        case AtomicOp::Swap:
            o = spv::OpAtomicExchange;
            break;
        case AtomicOp::CmpSwap:
            o = spv::OpAtomicCompareExchange;
            break;
        default:
            return ctx.unimplemented(ins);
        }
        const uint32_t a = ctx.val(ins.args[0]), d0 = ctx.val(ins.args[1]);
        const uint32_t d1 = o == spv::OpAtomicCompareExchange ? ctx.val(ins.args[2]) : 0;
        const uint32_t scope = c(spv::ScopeWorkgroup), relaxed = c(0);
        const uint32_t old = effect([&] {
            const uint32_t q = word_ptr(word_of(a));
            if (o == spv::OpAtomicCompareExchange) // d0 the comparand, d1 the value stored
                return ctx.m.op(o, ctx.t_u32, {q, scope, relaxed, relaxed, d1, d0});
            return ctx.m.op(o, ctx.t_u32, {q, scope, relaxed, d0});
        });
        if (ins.ty == Ty::U32)
            ctx.set_val(id, old);
        return true;
    }
};

// An access at a device address. How it is spelled (one wide access, a test of the address's alignment before one,
// dwords or bytes) is the memory writer's encoders' (spv_mem.cpp, spv_mem_io.cpp), by what the op says is proven.
bool mem_access(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    mem::Mem s(ctx);
    s.coherent = (ins.imm & kLowMemCoherent) != 0;
    s.read_only = (ins.op == Op::LowMemLoad) && ((ins.imm & kLowMemReadOnly) != 0);
    const uint32_t d = ctx.val(ins.args[0]);
    const ValueId pred = ins.args[1];
    const uint32_t align = 1u << std::min<uint64_t>(ins.imm & kLowMemAlignLog2, 31);
    if (ins.imm & kLowMemGlobal)
        ctx.desc.has_global_store = true;
    if (ins.op == Op::LowMemLoad && (ins.imm & kLowMemInPlace)) {
        uint32_t vals[16];
        mem::sbuf_direct_words(s, mem::sbuf_used_words(s, id), d, ins.sub, align,
                               uint32_t(ins.imm >> kLowMemResidueShift & 15), vals);
        mem::set_results(ctx, id, ins, vals);
    } else if (ins.op == Op::LowMemLoad && (ins.imm & kLowMemScalar)) {
        bool all = false;
        const uint32_t on = ctx.ir.is_const_bool(pred, all) && all ? 0 : ctx.val(pred);
        const bool code = (ins.imm & kLowMemCode) != 0;
        uint32_t vals[16];
        const uint32_t used = mem::sbuf_used_words(s, id);
        mem::scalar_load_words(s, d, code ? ctx.val(ins.args[2]) : 0u, on, ins.sub,
                               code ? mem::code_table(s) : mem::CodeTable{}, vals, align, used);
        mem::set_results(ctx, id, ins, vals);
    } else if (ins.op == Op::LowMemLoad) {
        bool all = false;
        const uint32_t on = ctx.ir.is_const_bool(pred, all) && all ? 0 : ctx.val(pred);
        const bool code = (ins.imm & kLowMemCode) != 0;
        const mem::CodeTable t = code ? mem::code_table(s) : mem::CodeTable{};
        uint32_t vals[4];
        mem::global_load_words(s, code ? ctx.val(ins.args[2]) : d, d, on, ins.sub, (ins.imm & kLowMemShort) != 0, t,
                               align, vals);
        mem::set_results(ctx, id, ins, vals);
    } else if (ins.op == Op::LowMemStore) {
        uint32_t v[4];
        for (int k = 0; k < ins.sub; k++)
            v[k] = ctx.val(ins.extra[size_t(k)]);
        mem::global_store_words(s, d, pred, ins.sub, v, align);
    } else {
        const uint32_t d0 = ctx.val(ins.args[2]);
        const uint32_t d1 = ins.args[3] ? ctx.val(ins.args[3]) : 0;
        const uint32_t old = mem::global_atomic_at(s, AtomicOp(ins.sub), d, pred, d0, d1);
        if (ins.ty == Ty::Tuple)
            ctx.set_tuple(id, {old});
    }
    return true;
}

bool emitted_label_since(const spv::Module& m, size_t mark) {
    for (size_t at = mark; at < m.code.size();) {
        const uint32_t wc = m.code[at] >> 16;
        if ((m.code[at] & 0xffffu) == spv::OpLabel)
            return true;
        at += wc ? wc : 1;
    }
    return false;
}

uint32_t finish_low_side(SpvEmitCtx& ctx, uint32_t entry_lbl, size_t mark, uint32_t merge_lbl) {
    if (!emitted_label_since(ctx.m, mark)) {
        ctx.m.op0(spv::OpBranch, {merge_lbl});
        return entry_lbl;
    }
    const uint32_t l = ctx.m.id();
    ctx.m.op0(spv::OpBranch, {l});
    ctx.m.label(l);
    ctx.m.op0(spv::OpBranch, {merge_lbl});
    return l;
}

uint32_t low_zero_for_ty(SpvEmitCtx& ctx, Ty ty) {
    switch (ty) {
    case Ty::U32x4: {
        const uint32_t z = ctx.c32(0);
        return ctx.m.intern(spv::OpConstantComposite, {ctx.m.t_vec(ctx.t_u32, 4), z, z, z, z}, true);
    }
    case Ty::F32:
        return ctx.cf32(0);
    case Ty::U64:
        return ctx.c64(0);
    case Ty::B1:
        return ctx.cbool(false);
    default:
        return ctx.c32(0);
    }
}

void collect_low_merges(SpvEmitCtx& ctx, ValueId low_if_id, BlockId blk, SpvEmitCtx::LowRegion& r) {
    if (!r.merges || blk >= ctx.ir.blocks.size())
        return;
    const auto& body = ctx.ir.blocks[blk].body;
    size_t pos = body.size();
    if (ctx.low_scan_blk == blk && ctx.low_scan_idx < body.size()) {
        for (size_t i = ctx.low_scan_idx; i < body.size(); i++) {
            if (body[i] == low_if_id) {
                pos = i;
                break;
            }
        }
    }
    if (pos == body.size()) {
        for (size_t i = 0; i < body.size(); i++) {
            if (body[i] == low_if_id) {
                pos = i;
                break;
            }
        }
    }
    if (pos >= body.size())
        return;
    ctx.low_scan_blk = blk;
    ctx.low_scan_idx = pos + 1;
    uint32_t depth = 1;
    size_t i = pos + 1;
    for (; i < body.size() && depth > 0; i++) {
        const IrInst& bi = ctx.ir.insts[body[i]];
        if (bi.flags & IF_Dead)
            continue;
        if (bi.op == Op::LowIf)
            depth++;
        else if (bi.op == Op::LowEndIf)
            depth--;
    }
    for (; i < body.size(); i++) {
        const ValueId mid = body[i];
        const IrInst& mi = ctx.ir.insts[mid];
        if (mi.flags & IF_Dead)
            continue;
        if (mi.op != Op::LowMerge)
            break;
        SpvEmitCtx::LowRegion::MergeSlot slot;
        slot.merge_id = mid;
        slot.args[0] = mi.args[0];
        slot.args[1] = mi.args[1];
        slot.args[2] = mi.args[2];
        slot.is_tuple = mi.ty == Ty::Tuple;
        slot.nresults = mi.nresults;
        r.merge_slots.push_back(std::move(slot));
    }
}

// Materialize each trailing LowMerge's incoming SSA value for `arm_idx` at the end of that arm (BEFORE branching to
// merge_lbl) so spilled arm values load inside the arm block and never emit OpLoad before OpPhi in merge_lbl.
void materialize_low_arm_merges(SpvEmitCtx& ctx, SpvEmitCtx::LowRegion& r, uint32_t arm_idx) {
    if (!r.merges || arm_idx >= 3)
        return;
    for (auto& slot : r.merge_slots) {
        const ValueId arg = slot.args[arm_idx];
        if (!arg)
            continue;
        if (slot.is_tuple) {
            slot.spv_vals[arm_idx].resize(slot.nresults);
            for (uint8_t k = 0; k < slot.nresults; k++)
                slot.spv_vals[arm_idx][k] = ctx.tuple_elem(arg, k);
        } else {
            slot.spv_vals[arm_idx] = {ctx.val(arg)};
        }
    }
}

} // namespace

bool serialize_low_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    switch (ins.op) {
    case Op::LowTuple: {
        std::vector<uint32_t> elems(ins.nresults);
        for (uint32_t k = 0; k < ins.nresults && k < 4; k++)
            elems[k] = ctx.val(ins.args[k]);
        ctx.set_tuple(id, elems);
        return true;
    }
    case Op::LowAssume:
        ctx.emit_assume(ctx.val(ins.args[0]));
        return true;
    case Op::LowLdsInside:
        return LdsSerializer(ctx, ins).inside(id);
    case Op::LowLdsLoad:
        return LdsSerializer(ctx, ins).load(id);
    case Op::LowLdsStore:
        return LdsSerializer(ctx, ins).store();
    case Op::LowLdsAtomic:
        return LdsSerializer(ctx, ins).atomic(id);
    case Op::LowAddr48: {
        mem::Mem s(ctx);
        const uint32_t moved = s.add64(ctx.val(ins.args[0]), uint64_t(int64_t(int32_t(uint32_t(ins.imm)))));
        ctx.set_val(id, s.bin_op(spv::OpShiftRightArithmetic,
                                 s.bin_op(spv::OpShiftLeftLogical, moved, s.c(16), s.t_u64), s.c(16), s.t_u64));
        return true;
    }
    case Op::LowAddrAdd: {
        mem::Mem s(ctx);
        uint32_t a = ctx.val(ins.args[0]);
        if (ins.args[1])
            a = s.bin_op(spv::OpIAdd, a, s.u64(ctx.val(ins.args[1])), s.t_u64);
        a = s.add64(a, uint32_t(ins.imm));
        if (ins.imm & kLowAddrAlign4)
            a = s.bin_op(spv::OpBitwiseAnd, a, s.c64(~3ull), s.t_u64);
        ctx.set_val(id, a);
        return true;
    }
    case Op::LowHeapBase: {
        ctx.set_val(id, ins.sub ? ctx.smp_base() : ctx.res_base());
        return true;
    }
    case Op::LowCodeLoad: {
        mem::Mem s(ctx);
        uint32_t vals[16];
        if (ins.imm & kLowMemScalar)
            mem::scalar_code_words(s, ctx.val(ins.args[0]), ins.sub, vals);
        else
            mem::code_load_words(s, ctx.val(ins.args[0]), ins.sub, (ins.imm & kLowMemShort) != 0, vals);
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowMemLoad:
    case Op::LowMemStore:
    case Op::LowMemAtomic:
        return mem_access(ctx, id, ins);
    case Op::LowDescDecode: {
        mem::Mem s(ctx);
        const uint32_t w0 = ctx.val(ins.args[0]), w1 = ctx.val(ins.args[1]), w2 = ctx.val(ins.args[2]);
        const mem::DescLimit lim =
            mem::desc_limit(s, w1, w2, (ins.imm & kLowDecodeStride) != 0, uint32_t(ins.imm >> 32));
        const uint32_t al4 = !(ins.imm & kLowDecodeAlign)       ? 0u
                             : (ins.imm & kLowDecodeAlignKnown) ? ctx.cbool(true)
                                                                : s.eq(s.bin_op(spv::OpBitwiseAnd, w0, s.c(3)), s.c(0));
        ctx.set_tuple(id, {lim.lo, lim.hi, lim.hi_nz, al4});
        return true;
    }
    case Op::LowGuardedLoad: {
        mem::Mem s(ctx);
        s.read_only = (ins.imm & kLowGuardedReadOnly) != 0;
        mem::EntrySbufGuard g;
        g.ok = ctx.val(ins.args[1]);
        g.align = uint32_t(ins.imm >> kLowGuardedAlignShift & 0xff);
        uint32_t vals[16];
        mem::sbuf_guarded_words(s, ctx.val(ins.args[0]), ctx.val(ins.extra[0]), ctx.val(ins.extra[1]),
                                uint32_t(ins.imm), ins.sub, g, vals, mem::sbuf_used_words(s, id));
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowBufAddr: {
        // The access's operands are where the High access had them, so the facts it is written from are the
        // same question of the same function (desc_plan.h, buf_statics); the base is its operand.
        mem::Mem s(ctx);
        const bool dyn = (ins.sub & kLowBufOkDyn) != 0;                // the byte count of element 2 is an operand,
        const size_t counted = (ins.imm & kLowBufAddrCounted) ? 1 : 0; // before the record count where that is one
        s.given_base = ctx.val(ins.extra[4]);
        const bool raw = (ins.imm & kLowBufAddrRaw) != 0;
        const mem::BufOperands known = mem::buf_operands(s, ins);
        const mem::BufOperands o = raw ? mem::without_statics(known) : known;
        const mem::BufAddr a(s, o);
        const uint32_t rem = (ins.sub & kLowBufRem) ? a.rem_bytes(s) : 0u;
        const uint32_t end = ins.sub >> kLowBufOkShift & 0x3f;
        uint32_t ok = 0;
        if (ins.imm & kLowBufAddrOwnFmt) {
            // one element of the access's own format: by the count where the operands are known, else as of a
            // count that is not (which also says the count is not 0)
            const uint32_t fmt = buf_tbuf_format(ins.imm);
            const uint32_t esize = mem::kBufFmt[fmt < 78 ? fmt : 0].esize;
            ok = raw     ? s.land(a.ok_u32(s, s.c(esize)), s.cmp(spv::OpINotEqual, s.c(esize), s.c(0)))
                 : esize ? a.ok(s, esize)
                         : ctx.cbool(false);
        } else {
            ok = dyn ? a.ok_u32(s, ctx.val(ins.extra[ins.extra.size() - 1 - counted])) : end ? a.ok(s, end) : 0u;
        }
        ctx.set_tuple(id, {a.addr0, rem, ok});
        return true;
    }
    case Op::LowBufLoad: {
        mem::Mem s(ctx);
        s.coherent = (ins.imm & kLowBufAccCoherent) != 0;
        s.read_only = (ins.imm & kLowBufAccReadOnly) != 0;
        const auto known = [&](unsigned shift) { // 1, 0, or -1 not known
            const uint64_t v = ins.imm >> shift & 3;
            return int8_t(v == 3 ? -1 : int(v));
        };
        mem::BufForm F;
        F.u16 = (ins.imm & kLowBufAccShort) != 0;
        F.n = F.u16 ? 1 : ins.sub;
        F.ok_first = known(kLowBufAccFirstShift), F.ok_all = known(kLowBufAccAllShift);
        F.addr_align = 1u << (ins.imm >> kLowBufAccAlignShift & 0x3f);
        F.off_align4 = (ins.imm & kLowBufAccOffAligned) != 0;
        F.addr = ctx.val(ins.args[0]);
        F.exec = ins.args[3];
        F.w0 = ctx.val(ins.extra[0]);
        uint32_t vals[4];
        mem::buf_load_words(s, F, [&]() { return ctx.val(ins.args[2]); }, [&]() { return ctx.val(ins.args[1]); }, vals);
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowFmtField: {
        mem::Mem s(ctx);
        ctx.set_val(id, s.meta_field(ctx.val(ins.args[0]), uint32_t(ins.imm & 0xff), uint32_t(ins.imm >> 8)));
        return true;
    }
    case Op::LowBufLoadFmt: {
        mem::Mem s(ctx);
        s.read_only = (ins.imm & kLowBufAccReadOnly) != 0;
        mem::BufFmtForm F;
        F.want_n = ins.sub;
        F.d16 = (ins.imm & kLowBufFmtD16) != 0;
        F.addr_align = 1u << (ins.imm >> kLowBufAccAlignShift & 0x3f);
        F.off_align4 = (ins.imm & kLowBufAccOffAligned) != 0;
        F.addr = ctx.val(ins.args[0]);
        F.exec = ins.args[3];
        F.w0 = ctx.val(ins.extra[0]), F.w3 = ctx.val(ins.extra[1]);
        uint32_t ch[4] = {s.c(0), s.c(0), s.c(0), s.c(0)};
        if (ins.imm & kLowBufFmtOwn) { // the instruction's own format
            F.fmt = uint8_t(ins.imm >> kLowBufFmtShift & 0x7f);
            mem::buf_own_fmt_load(s, F, ctx.val(ins.args[1]), ch);
            mem::set_results(ctx, id, ins, ch);
            return true;
        }
        // a format that is not known: the record's fields say how the element is read
        const uint32_t meta64 = ctx.val(ins.args[2]);
        const uint32_t kind = s.meta_field(meta64, 52, 7), ncomp = s.meta_field(meta64, 60, 7);
        const uint32_t bw0 = s.meta_field(meta64, 7, 63);
        mem::buf_fmt_load_dyn(
            s, F, meta64, kind, ctx.val(ins.extra[2]), ncomp, bw0, [&]() { return ctx.val(ins.args[1]); }, ch);
        mem::set_results(ctx, id, ins, ch);
        return true;
    }
    case Op::LowBufStore: {
        mem::Mem s(ctx);
        s.coherent = (ins.imm & kLowBufAccCoherent) != 0;
        const size_t data = 1;
        const auto known = [&](unsigned shift) {
            const uint64_t v = ins.imm >> shift & 3;
            return int8_t(v == 3 ? -1 : int(v));
        };
        mem::BufForm F;
        F.u16 = (ins.imm & kLowBufAccShort) != 0;
        F.n = F.u16 ? 1 : ins.sub;
        F.ok_first = known(kLowBufAccFirstShift), F.ok_all = known(kLowBufAccAllShift);
        F.addr_align = 1u << (ins.imm >> kLowBufAccAlignShift & 0x3f);
        F.off_align4 = (ins.imm & kLowBufAccOffAligned) != 0;
        F.addr = ctx.val(ins.args[0]);
        F.w0 = ctx.val(ins.extra[0]);
        uint32_t v[4];
        for (int k = 0; k < F.n; k++)
            v[k] = ctx.val(ins.extra[data + size_t(k)]);
        // under its exec where that may be off: the store is in a branch (which also tests the loop guard)
        const bool pred = (ins.imm & kLowBufAccPred) != 0;
        const ExecGuard g = pred ? ctx.exec_guard_begin(ins.args[3]) : ExecGuard{};
        mem::buf_store_words(s, F, [&]() { return ctx.val(ins.args[2]); }, [&]() { return ctx.val(ins.args[1]); }, v);
        ctx.exec_guard_end(g);
        return true;
    }
    case Op::LowBufAtomic: {
        mem::Mem s(ctx);
        mem::BufForm F;
        F.fact_aligned4 = (ins.imm & kLowBufAccFactAligned) != 0;
        F.addr = ctx.val(ins.args[0]);
        const uint32_t d0 = ctx.val(ins.args[2]), d1 = ins.args[3] ? ctx.val(ins.args[3]) : 0u;
        // under its exec where that may be off: in a branch, and the old value is 0 where it does not run
        const bool pred = (ins.imm & kLowBufAccPred) != 0;
        const uint32_t pre = pred ? s.new_block() : 0u;
        const ExecGuard g = pred ? ctx.exec_guard_begin(ins.extra.back()) : ExecGuard{};
        uint32_t old = mem::buf_atomic_word(s, F, [&]() { return ctx.val(ins.args[1]); }, AtomicOp(ins.sub), d0, d1);
        if (g.active) {
            const uint32_t inner_end = s.new_block();
            ctx.exec_guard_end(g);
            old = s.m.op(spv::OpPhi, s.t_u32, {old, inner_end, s.c(0), pre});
        }
        if (ins.ty == Ty::Tuple)
            ctx.set_tuple(id, {old});
        return true;
    }
    case Op::LowLimitLoad: {
        mem::Mem s(ctx);
        s.coherent = (ins.imm & kLowLimitCoherent) != 0;
        s.read_only = (ins.imm & kLowLimitReadOnly) != 0;
        mem::SbufLimit L;
        L.n = ins.sub;
        L.off_is_const = ctx.ir.is_const32(ins.args[1], L.off_c);
        L.off = ins.args[1];
        L.off_umax = uint32_t(ctx.ir.insts[ins.extra[4]].imm);
        L.fact_extent_covers = (ins.imm & kLowLimitHeld) != 0;
        L.limit_const = (ins.imm & kLowLimitConst) != 0;
        if (L.limit_const)
            L.limit64 = ctx.ir.insts[ins.extra[0]].imm | ctx.ir.insts[ins.extra[1]].imm << 32;
        L.lim_hi_known_zero = (ins.imm & kLowLimitHiZero) != 0;
        L.w0_aligned4 = (ins.imm & kLowLimitAligned) != 0;
        L.w0 = ctx.val(ins.args[2]);
        L.base48 = ctx.val(ins.args[0]);
        L.lim_lo = ctx.val(ins.extra[0]), L.lim_hi = ctx.val(ins.extra[1]), L.lim_hi_nz = ctx.val(ins.extra[2]);
        L.al4 = ins.extra[3] ? ctx.val(ins.extra[3]) : 0u;
        uint32_t vals[16];
        mem::sbuf_limit_words(s, L, vals, mem::sbuf_used_words(s, id));
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowBlockLoad: {
        mem::Mem s(ctx);
        uint32_t vals[16];
        mem::block_load_words(s, uint32_t(ins.imm >> 32), uint32_t(ins.imm), ins.args[0] ? ctx.val(ins.args[0]) : 0u,
                              ins.sub, vals, mem::sbuf_used_words(s, id));
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowIf: {
        SpvEmitCtx::LowRegion r;
        r.merges = ins.sub != 0;
        r.exec = (ins.imm & kLowIfExec) != 0;
        r.flat = (ins.imm & kLowIfFlat) != 0;
        r.one_arm = (ins.imm & kLowIfOneArm) != 0;
        r.switch3 = (ins.imm & kLowIfSwitch3) != 0;
        ctx.low_outer_gens.push_back(ctx.cur_gen); // this block's, which the arms are under
        if (r.exec && !r.one_arm) {                // a side effect's guard: no branch where nothing can be false
            r.guard = ctx.exec_guard_begin(ins.args[0]);
            ctx.low_regions.push_back(std::move(r));
            return true;
        }
        collect_low_merges(ctx, id, ins.block, r);
        if (r.switch3) {
            const uint32_t cls = ctx.val(ins.args[0]);
            const uint32_t c1 = uint32_t((ins.imm >> kLowIfCase1Shift) & 3u);
            const uint32_t c2 = uint32_t((ins.imm >> kLowIfCase2Shift) & 3u);
            r.case_lbl[0] = ctx.m.id(), r.case_lbl[1] = ctx.m.id(), r.case_lbl[2] = ctx.m.id();
            r.merge_lbl = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {r.merge_lbl, 0});
            ctx.m.op0(spv::OpSwitch, {cls, r.case_lbl[0], c1, r.case_lbl[1], c2, r.case_lbl[2]});
            ctx.m.label(r.case_lbl[0]);
            r.arm_idx = 0;
            r.arm_lbl = r.case_lbl[0];
            r.arm_mark = ctx.m.code.size();
            ctx.cur_gen++;
            ctx.low_regions.push_back(std::move(r));
            return true;
        }
        uint32_t cond = 0;
        if (r.exec) {
            bool c = false;
            const bool always = !ins.args[0] || (ctx.ir.is_const_bool(ins.args[0], c) && c) ||
                                is_native_pixel_wqm_entry_b1(ctx.ir, ins.args[0]);
            if (ctx.v_guard_tripped) {
                const uint32_t ok =
                    ctx.un_op(spv::OpLogicalNot, ctx.t_bool, ctx.m.op(spv::OpLoad, ctx.t_bool, {ctx.v_guard_tripped}));
                cond = always ? ok : ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, ctx.val(ins.args[0]), ok);
            } else {
                cond = always ? ctx.cbool(true) : ctx.val(ins.args[0]);
            }
        } else {
            cond = ctx.val(ins.args[0]);
        }
        const uint32_t then_lbl = ctx.m.id();
        r.else_lbl = ctx.m.id(), r.merge_lbl = ctx.m.id();
        ctx.m.op0(spv::OpSelectionMerge, {r.merge_lbl, 0});
        ctx.m.op0(spv::OpBranchConditional, {cond, then_lbl, r.else_lbl});
        ctx.m.label(then_lbl);
        r.arm_lbl = then_lbl;
        r.arm_mark = ctx.m.code.size();
        ctx.cur_gen++;
        ctx.low_regions.push_back(std::move(r));
        return true;
    }
    case Op::LowElse: {
        if (ctx.low_regions.empty())
            return ctx.fail(Reason::unsupported_construct, ins, "a LowElse outside a selection that takes one");
        SpvEmitCtx::LowRegion& r = ctx.low_regions.back();
        if (r.switch3) {
            if (r.arm_idx >= 2)
                return ctx.fail(Reason::unsupported_construct, ins, "too many LowElse in a 3-way switch");
            materialize_low_arm_merges(ctx, r, r.arm_idx);
            r.arm_end[r.arm_idx] = finish_low_side(ctx, r.arm_lbl, r.arm_mark, r.merge_lbl);
            r.arm_idx++;
            ctx.m.label(r.case_lbl[r.arm_idx]);
            r.arm_lbl = r.case_lbl[r.arm_idx];
            r.arm_mark = ctx.m.code.size();
            ctx.cur_gen++;
            return true;
        }
        if (r.exec || r.one_arm || r.then_end)
            return ctx.fail(Reason::unsupported_construct, ins, "a LowElse outside a selection that takes one");
        materialize_low_arm_merges(ctx, r, 0);
        if (r.flat) {
            r.then_end = r.arm_end[0] = finish_low_side(ctx, r.arm_lbl, r.arm_mark, r.merge_lbl);
            ctx.m.label(r.else_lbl);
            r.arm_lbl = r.else_lbl;
            r.arm_mark = ctx.m.code.size();
            ctx.cur_gen++;
            return true;
        }
        mem::Mem s(ctx);
        r.then_end = r.arm_end[0] =
            r.merges ? s.new_block() : r.else_lbl; // a merge names the block the arm leaves from
        ctx.m.op0(spv::OpBranch, {r.merge_lbl});
        ctx.m.label(r.else_lbl);
        ctx.cur_gen++;
        return true;
    }
    case Op::LowEndIf: {
        if (ctx.low_regions.empty())
            return ctx.fail(Reason::unsupported_construct, ins, "a LowEndIf outside a selection");
        SpvEmitCtx::LowRegion r = std::move(ctx.low_regions.back());
        ctx.low_regions.pop_back();
        ctx.low_outer_gens.pop_back();
        if (r.exec && !r.one_arm) {
            ctx.exec_guard_end(r.guard);
            return true;
        }
        if (r.one_arm) {
            materialize_low_arm_merges(ctx, r, 0);
            r.then_end = r.arm_end[0] = finish_low_side(ctx, r.arm_lbl, r.arm_mark, r.merge_lbl);
            ctx.m.label(r.else_lbl);
            ctx.m.op0(spv::OpBranch, {r.merge_lbl});
            r.else_end = r.arm_end[1] = r.else_lbl;
            ctx.m.label(r.merge_lbl);
            ctx.cur_gen++;
            ctx.low_closed = std::move(r);
            return true;
        }
        if (r.switch3) {
            if (r.arm_idx != 2)
                return ctx.fail(Reason::unsupported_construct, ins, "a 3-way switch without two LowElse");
            materialize_low_arm_merges(ctx, r, 2);
            r.arm_end[2] = finish_low_side(ctx, r.arm_lbl, r.arm_mark, r.merge_lbl);
            ctx.m.label(r.merge_lbl);
            ctx.cur_gen++;
            ctx.low_closed = std::move(r);
            return true;
        }
        if (!r.then_end)
            return ctx.fail(Reason::unsupported_construct, ins, "a selection without a LowElse");
        materialize_low_arm_merges(ctx, r, 1);
        if (r.flat) {
            r.else_end = r.arm_end[1] = finish_low_side(ctx, r.arm_lbl, r.arm_mark, r.merge_lbl);
            ctx.m.label(r.merge_lbl);
            ctx.cur_gen++;
            ctx.low_closed = std::move(r);
            return true;
        }
        mem::Mem s(ctx);
        if (r.merges)
            r.else_end = r.arm_end[1] = s.new_block();
        ctx.m.op0(spv::OpBranch, {r.merge_lbl});
        ctx.m.label(r.merge_lbl);
        ctx.cur_gen++;
        ctx.low_closed = std::move(r);
        return true;
    }
    case Op::LowMerge: {
        SpvEmitCtx::LowRegion& r = ctx.low_closed;
        if (!r.merges)
            return ctx.fail(Reason::unsupported_construct, ins, "a LowMerge after no selection that merges");
        const SpvEmitCtx::LowRegion::MergeSlot* slot = nullptr;
        if (r.merge_next < r.merge_slots.size() && r.merge_slots[r.merge_next].merge_id == id) {
            slot = &r.merge_slots[r.merge_next++];
        } else {
            for (size_t i = 0; i < r.merge_slots.size(); i++) {
                if (r.merge_slots[i].merge_id == id) {
                    slot = &r.merge_slots[i];
                    r.merge_next = i + 1;
                    break;
                }
            }
        }
        if (!slot)
            return ctx.fail(Reason::unsupported_construct, ins, "a LowMerge without materialized arm values");
        auto arm_scalar = [&](uint32_t arm) -> uint32_t {
            return !slot->spv_vals[arm].empty() ? slot->spv_vals[arm][0] : ctx.c32(0);
        };
        auto arm_elem = [&](uint32_t arm, uint8_t k) -> uint32_t {
            return k < slot->spv_vals[arm].size() ? slot->spv_vals[arm][k] : ctx.c32(0);
        };
        auto finish_merge_stores = [&]() {
            if (r.merge_next >= r.merge_slots.size() && !r.deferred_phi_stores.empty()) {
                for (const auto& [var, val] : r.deferred_phi_stores)
                    ctx.m.op0(spv::OpStore, {var, val});
                r.deferred_phi_stores.clear();
            }
        };
        if (r.switch3) {
            if (ins.ty == Ty::Tuple) {
                std::vector<uint32_t> elems(ins.nresults);
                for (uint8_t k = 0; k < ins.nresults; k++)
                    elems[k] = ctx.m.op(
                        spv::OpPhi, ctx.t_u32,
                        {arm_elem(0, k), r.arm_end[0], arm_elem(1, k), r.arm_end[1], arm_elem(2, k), r.arm_end[2]});
                ctx.set_phi_tuple(id, elems, r.deferred_phi_stores);
            } else {
                ctx.set_phi_val(
                    id,
                    ctx.m.op(spv::OpPhi, ctx.spv_type_of(id),
                             {arm_scalar(0), r.arm_end[0], arm_scalar(1), r.arm_end[1], arm_scalar(2), r.arm_end[2]}),
                    r.deferred_phi_stores);
            }
            finish_merge_stores();
            return true;
        }
        if (!r.else_end)
            return ctx.fail(Reason::unsupported_construct, ins, "a LowMerge after no selection that merges");
        if (r.one_arm) {
            if (ins.ty == Ty::Tuple) {
                std::vector<uint32_t> elems(ins.nresults);
                const uint32_t z = ctx.c32(0);
                for (uint8_t k = 0; k < ins.nresults; k++)
                    elems[k] = ctx.m.op(spv::OpPhi, ctx.t_u32, {arm_elem(0, k), r.then_end, z, r.else_end});
                ctx.set_phi_tuple(id, elems, r.deferred_phi_stores);
            } else {
                const uint32_t z = low_zero_for_ty(ctx, ins.ty);
                ctx.set_phi_val(id,
                                ctx.m.op(spv::OpPhi, ctx.spv_type_of(id), {arm_scalar(0), r.then_end, z, r.else_end}),
                                r.deferred_phi_stores);
            }
            finish_merge_stores();
            return true;
        }
        if (ins.ty == Ty::Tuple) {
            std::vector<uint32_t> elems(ins.nresults);
            for (uint8_t k = 0; k < ins.nresults; k++)
                elems[k] = ctx.m.op(spv::OpPhi, ctx.t_u32, {arm_elem(0, k), r.then_end, arm_elem(1, k), r.else_end});
            ctx.set_phi_tuple(id, elems, r.deferred_phi_stores);
        } else {
            ctx.set_phi_val(
                id, ctx.m.op(spv::OpPhi, ctx.spv_type_of(id), {arm_scalar(0), r.then_end, arm_scalar(1), r.else_end}),
                r.deferred_phi_stores);
        }
        finish_merge_stores();
        return true;
    }
    case Op::LowWitUse: {
        mem::Mem s(ctx);
        mem::WitOffsets o;
        o.boff = ctx.val(ins.args[0]), o.so = ctx.val(ins.args[1]);
        o.boff_const = ctx.ir.is_const32(ins.args[0], o.boff_val), o.boff_zero = o.boff_const && o.boff_val == 0;
        o.so_const = (ins.imm & kLowWitSoConst) != 0, o.so_val = uint32_t(ins.imm >> 32);
        o.so_zero = o.so_const && o.so_val == 0;
        o.off_align4 = (ins.imm & kLowWitAligned4) != 0;
        mem::NativeBufferWitness nw;
        nw.ok = ctx.val(ins.args[2]), nw.stride = ctx.val(ins.args[3]);
        nw.is_raw_m3 = ctx.val(ins.extra[0]), nw.is_struct_m0 = ctx.val(ins.extra[1]);
        const mem::WitUse u = mem::witness_use(s, o, nw, ins.sub);
        ctx.set_tuple(id, {u.use_nat, u.raw_ok, u.raw_off64});
        return true;
    }
    case Op::LowSlotLoad:
    case Op::LowSlotStore: {
        mem::Mem s(ctx);
        const bool store = ins.op == Op::LowSlotStore;
        const int n = ins.sub;
        mem::NativeBufferWitness nw;
        nw.slot = ctx.val(ins.args[0]);
        nw.want_kind = (store || (ins.imm & kLowSlotRw)) ? native_buf::ViewKind::StorageBufferReadWrite
                                                         : native_buf::ViewKind::StorageBufferReadOnly;
        uint32_t base_idx = 0;
        if (store || (ins.imm & kLowSlotRecords)) {
            const size_t at = store ? 1 : 2; // the LowWitUse's elements
            mem::WitOffsets o;
            o.bidx = ctx.val(ins.extra[0]), o.boff = ctx.val(ins.extra[1]);
            o.so_zero = (ins.imm & kLowSlotSoZero) != 0, o.bidx_zero = (ins.imm & kLowSlotIdxZero) != 0;
            mem::WitUse u;
            u.raw_ok = ctx.val(ins.args[at]), u.raw_off64 = ctx.val(ins.args[at + 1]);
            base_idx = mem::witness_index(s, o, ctx.val(ins.extra[2]), u, store ? 0 : ins.extra[3]);
        } else {
            base_idx = ctx.val(ins.args[2]);
        }
        if (store) {
            uint32_t v[4];
            for (int k = 0; k < n; k++)
                v[k] = ctx.val(ins.extra[3 + size_t(k)]);
            mem::slot_store_words(s, nw.slot, base_idx, n, v);
            return true;
        }
        nw.elem_count = ctx.val(ins.args[1]);
        uint32_t vals[16];
        mem::slot_load_words(s, nw, base_idx, n, vals);
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowWitness: {
        mem::Mem s(ctx);
        const native_buf::ViewKind kind = static_cast<native_buf::ViewKind>(ins.imm);
        const uint32_t w0 = ctx.val(ins.args[0]), w1 = ctx.val(ins.args[1]);
        const uint32_t w2 = ctx.val(ins.args[2]), w3 = ctx.val(ins.args[3]);
        if (ins.nresults == 5) { // a texel buffer's
            const mem::NativeBufferWitness w = mem::texel_witness(s, kind, w0, w1, w2, w3);
            ctx.set_tuple(id, {w.slot, w.elem_count, w.ok, w.texel_cls, w.texel_oob_v4});
        } else {
            const mem::NativeBufferWitness w = mem::storage_witness(s, kind, w0, w1, w2, w3);
            ctx.set_tuple(id, {w.slot, w.elem_count, w.ok, w.stride, w.is_raw_m3, w.is_struct_m0});
        }
        return true;
    }
    case Op::LowImgClass:
    case Op::LowImgClassIs:
    case Op::LowImgCoord:
    case Op::LowImgLoad:
    case Op::LowImgUnpack4:
    case Op::LowImgStore:
    case Op::LowImgAtomic:
    case Op::LowImgResinfo:
    case Op::LowImgSampler:
    case Op::LowImgSamplePrep:
    case Op::LowImgQuadAny:
    case Op::LowImgQuadActive:
    case Op::LowImgSample:
    case Op::LowImgGather:
        return serialize_low_img_op(ctx, id, ins);
    case Op::LowTexelLoad: {
        mem::Mem s(ctx);
        mem::NativeBufferWitness nw;
        nw.slot = ctx.val(ins.args[0]), nw.elem_count = ctx.val(ins.args[1]), nw.texel_cls = ctx.val(ins.args[2]);
        nw.want_kind = (ins.imm & kLowTexelStorage) ? native_buf::ViewKind::StorageTexelBuffer
                                                    : native_buf::ViewKind::UniformTexelBuffer;
        nw.texel_oob_v4 = ctx.tuple_elem(ins.extra[1], 4);
        uint32_t ch[4] = {s.c(0), s.c(0), s.c(0), s.c(0)};
        mem::texel_load_words(s, nw, ctx.val(ins.args[3]), ins.extra[0], ins.sub, ch);
        mem::set_results(ctx, id, ins, ch);
        return true;
    }
    case Op::LowTexelStore: {
        mem::Mem s(ctx);
        mem::NativeBufferWitness nw;
        nw.slot = ctx.val(ins.args[0]), nw.texel_cls = ctx.val(ins.args[1]);
        uint32_t d[4];
        for (int k = 0; k < 4; k++)
            d[k] = ctx.val(ins.extra[size_t(k)]);
        mem::texel_store(s, nw, ctx.val(ins.args[2]), d);
        return true;
    }
    case Op::LowFmtLoadFn:
    case Op::LowFmtStoreFn:
    case Op::LowFmtLoadConst:
    case Op::LowFmtStoreConst: {
        mem::Mem s(ctx);
        const bool store = ins.op == Op::LowFmtStoreFn || ins.op == Op::LowFmtStoreConst;
        const bool fn = ins.op == Op::LowFmtLoadFn || ins.op == Op::LowFmtStoreFn;
        const bool d16 = (ins.imm & kLowFmtD16) != 0;
        s.coherent = (ins.imm & kLowFmtCoherent) != 0;
        s.read_only = !store && ((ins.imm & kLowFmtReadOnly) != 0);
        const uint32_t z = s.c(0);
        // after the access's operands: the format record (a function's) or the base (a known format's), a
        // store's channels, a load's old destination, the range
        size_t at = fn ? 3 : 4;
        const ValueId lead = ins.extra[at++];
        if (fn)
            at++; // the exec
        uint32_t d[4] = {z, z, z, z};
        for (int k = 0; store && k < 4; k++)
            d[k] = ctx.val(ins.extra[at++]);
        const uint32_t old = (ins.imm & kLowFmtOld) ? ctx.val(ins.extra[at++]) : z;
        uint32_t ch[4] = {z, z, z, z};
        if (fn) {
            mem::FmtFn f;
            for (int k = 0; k < 4; k++)
                f.w[k] = ctx.val(ins.args[k]);
            f.bidx = ctx.val(ins.extra[0]), f.boff = ctx.val(ins.extra[1]), f.so = ctx.val(ins.extra[2]);
            f.exec = ins.extra[4];
            f.d16 = d16, f.want_n = ins.sub;
            if (store) {
                const uint32_t src_v4 =
                    s.m.op(spv::OpCompositeConstruct, s.m.t_vec(s.t_u32, 4), {d[0], d[1], d[2], d[3]});
                f.meta64 = lead ? ctx.val(lead) : mem::entry_fmt_meta(s, ins.args[3]);
                mem::fmt_store_fn(s, f, src_v4);
                return true;
            }
            f.meta64 = lead ? ctx.val(lead) : mem::entry_fmt_meta(s, ins.args[3]);
            mem::fmt_load_fn(s, f, ch);
        } else {
            // the access's operands are where it had them: the facts it is written from are the same question
            // of the same function (buf_statics), and the base is its operand
            s.given_base = lead ? ctx.val(lead) : 0u;
            s.in_sub_branch = true;
            const mem::BufOperands o = mem::buf_operands(s, ins);
            const uint8_t fmt = uint8_t(ins.imm >> kLowFmtConstShift & 0x7f);
            if (store) {
                mem::emit_buf_store_fmt_const(s, o, fmt, d16, d);
                return true;
            }
            mem::emit_buf_load_fmt_const(s, o, fmt, d16, ins.sub, ch);
        }
        uint32_t vals[4] = {z, z, z, z};
        mem::fmt_pack(s, d16, ins.sub, old, ch, vals);
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowCbvLoad: {
        mem::Mem s(ctx);
        mem::CbvUboBinding cbv;
        cbv.binding_slot = uint32_t(ins.imm >> kLowNativeSlotShift & 0xff), cbv.declared_bytes = uint32_t(ins.imm);
        cbv.valid = true;
        uint32_t vals[16];
        mem::sbuf_cbv_words(s, id, ins, mem::sbuf_statics(ctx.ir, {}, ins, false), cbv, vals);
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowSsboLoad:
    case Op::LowSsboStore: {
        mem::Mem s(ctx);
        mem::BufSsboBinding ssbo;
        ssbo.binding_slot = uint32_t(ins.imm >> kLowNativeSlotShift & 0xff);
        ssbo.non_writable = (ins.imm & kLowSsboReadOnly) != 0, ssbo.writable = ins.op == Op::LowSsboStore;
        ssbo.stride_align4 = (ins.imm & kLowSsboStrideAlign4) != 0;
        ssbo.valid = true;
        if (ins.op == Op::LowSsboStore) {
            mem::buf_ssbo_store(s, ins, ssbo);
            return true;
        }
        uint32_t vals[16];
        if (ins.imm & kLowSsboRecords) {
            mem::buf_ssbo_load_words(s, mem::buf_operands(s, ins), ssbo, ins.sub, vals);
        } else {
            const auto meta = mem::resolve_buf_meta_for_words(ctx, ins.args[0], ins.args[1], ins.args[2], ins.args[3]);
            mem::sbuf_ssbo_words(s, id, ins, mem::sbuf_statics(ctx.ir, meta, ins, true), ssbo, vals);
        }
        mem::set_results(ctx, id, ins, vals);
        return true;
    }
    case Op::LowDescFmt: {
        mem::Mem s(ctx);
        ctx.set_val(id, s.fmt_meta(ctx.val(ins.args[0])));
        return true;
    }
    case Op::LowRootWord: {
        mem::Mem s(ctx);
        ctx.set_val(id, mem::emit_root_word(s, mem::RootWord{mem::RootWord::Ubo, uint32_t(ins.imm & 0xff), ins.args[0],
                                                             uint32_t(ins.imm >> 8)}));
        return true;
    }
    case Op::LowDescExtent: {
        // limit = count * stride, in 64 bits, against the byte count: the entry guards' extent test
        mem::Mem s(ctx);
        const uint32_t w2 = ctx.val(ins.args[0]);
        const uint32_t host_stride = uint32_t(ins.imm >> 32);
        uint32_t limit = 0;
        if (host_stride) {
            limit = host_stride == 1u ? s.u64(w2) : s.bin_op(spv::OpIMul, s.u64(w2), s.c64(host_stride), s.t_u64);
        } else {
            const uint32_t stride = s.bin_op(
                spv::OpBitwiseAnd, s.bin_op(spv::OpShiftRightLogical, ctx.val(ins.args[1]), s.c(16)), s.c(0x3fff));
            const uint32_t eff_stride = s.sel(s.eq(stride, s.c(0)), s.c(1), stride);
            limit = s.bin_op(spv::OpIMul, s.u64(w2), s.u64(eff_stride), s.t_u64);
        }
        ctx.set_val(id, s.cmp(spv::OpUGreaterThanEqual, limit, s.c64(ins.imm & 0xffffffffull)));
        return true;
    }
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
