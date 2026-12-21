// Low_Buf: the scalar, buffer and global memory accesses (SLoad, SBufferLoad, Buf*, Global*) through the Low dialect.
// The family's only form (kVersion 62): what a memory writer once decided while it wrote SPIR-V is instructions
// made here, and spv_serialize.cpp writes them with the encoders of spv_mem*.cpp. The stages below are the order
// the family moved in, kept as the description of its forms.
//
// Stage 3, first family: GlobalLoad / GlobalStore / GlobalAtomic are Low ops outright. A global access touches no
// descriptor, so everything it is can be said now: its game address (Pack64, LowAddrAdd, LowAddr48), its device
// address where that needs the range table or the split-span test (LowDevAddr, which takes the range), and the
// access at the device address with what is proven of it (LowMemLoad / LowMemStore / LowMemAtomic; LowCodeLoad for
// an address the origin pass proved to lie in the program's own words).
//
// Stage 3, second: a scalar-buffer load the host's facts hold in its buffer whole (desc_plan.h, SbufUse::direct) is
// the descriptor's base plus its offset (LowAddrAdd), the split-span test where that applies (LowDevAddr), and a
// LowMemLoad that says what is proven of the address (kLowMemInPlace).
//
// Stage 3, fourth: a scalar load (SLoad). Where its pointer comes from (the origin pass's fact, or the rules of
// design 5.2) decides its address: the pair as it is (Addr48SignExt), a 32-bit pointer off the resource or
// sampler heap (LowHeapBase, LowAddrAdd), then the offset, whole dwords (LowAddrAdd with kLowAddrAlign4); the
// device address where the pair is looked up or may carry the split-span mark (LowDevAddr); and the load
// (LowMemLoad with kLowMemScalar), or LowCodeLoad for a pointer into the program's own words.
//
// Stage 3, sixth: a buffer load, store or atomic of dwords or a halfword (BufLoad, BufStore, BufAtomic) that forms
// its address (no native binding serves it and it is not the fallback of a witnessed one: desc_plan.h, buf_use).
// A store or an atomic whose exec may be off carries the exec as a predicate (kLowBufAccPred): the writer puts it
// in a branch, and so does the serializer, but the address and the bounds are values made before the branch. Its
// address and its bounds are one value, LowBufAddr (base + index * stride + offsets; the bytes inside from there on and
// whether the first dword is, by the descriptor's bounds mode), and the access is a LowBufLoad, LowBufStore or
// LowBufAtomic at that address with what is known of the bounds before anything is tested.
//
// Stage 3, fifth: a scalar-buffer load that tests its offset against its descriptor's limit is a LowLimitLoad: the
// base, the offset and the limit are its operands (the limit a decode's elements, constants where it is known, or
// the record count), and what was decided of the test is in its immediate.
//
// Stage 3, seventh: an access a native binding of its descriptor serves whole (desc_plan.h: the slot planners'
// uniform block for a constant buffer, storage block for a buffer; sbuf_use and buf_use name the binding). It
// forms no address and reads nothing of the descriptor but its words, so it keeps its operands and becomes the op
// that names the binding: LowCbvLoad, LowSsboLoad (a scalar-buffer load's operands, or a buffer load's), and
// LowSsboStore.
//
// Stage 3, eighth: an access through a witnessed native binding, which reads the binding where the host named one
// and goes its own way otherwise. The lookup that decides it is an instruction (LowWitness, at the head of the
// body), and the access is a selection inside its block (LowIf .. LowElse .. LowEndIf): one arm the binding's
// dwords (LowSlotLoad, LowSlotStore), the other the access as it is lowered where no binding serves it, and a
// load their LowMerge. No scalar-buffer load, buffer load or buffer store keeps its op.
//
// Stage 3, ninth: the formatted accesses by their ways (desc_plan.h, BufUse::Fmt). A format of its own, or an
// unknown one read where it stands, is an address and a LowBufLoadFmt. The general function is LowFmtLoadFn /
// LowFmtStoreFn, whose operands are the function's. A known format is LowFmtLoadConst / LowFmtStoreConst, which
// name it; one of two known formats is a selection on the descriptor's format field with one in each arm. A
// store stands under its exec's selection. Through a witnessed texel binding the access is a selection on whether
// the host named one: the binding's element (LowTexelLoad, LowTexelStore) in one arm, its way in the other.
// With this no access of the family keeps its op (verify_ir refuses one that does), but: an access in a block that
// is not written, the test shell's UboLoad (emit_mem_op writes it), and what emit_mem_op refuses by its reasons.
//
// Stage 3, third: a scalar-buffer load read under its descriptor's entry guard is a LowGuardedLoad: three
// alternatives in one op (the wide aligned forms where the guard holds, plain dwords where only its tier does, the
// slow function otherwise), with the base, the guard and the descriptor's words 1 and 2 as operands.
//
// Stage 2, first decision: entry guards (desc_plan.h). Where a scalar-buffer descriptor of the root data is read
// twice or in a loop, one test at the head of the body says whether its extent holds every guarded load and its
// base is aligned for their wide forms; the loads take that as operands and read in place where it holds. The
// test is instructions here: the descriptor's words (LowRootWord, or the root argument or constant a word is), the
// extent (LowDescExtent), the base's alignment and the conjunction (IAnd, ICmp, LAnd), and for more than four
// guards their bits in one word (Select, IOr), each load testing its own. Which descriptors are guarded is the
// descriptor plan's, with which a native buffer binding serves instead; the plan is made here before any family
// changes an op its planners read, and the writer applies it (IrModule::low_desc_plan).
//
// Stage 2, second decision: a descriptor's base and decode. A scalar-buffer load no native binding serves forms an
// address from the descriptor's base (Addr48SignExt of its words 0 and 1), and one that tests its offset against
// the descriptor's limit (no host fact or entry guard serves it: desc_plan.h, sbuf_use) reads the descriptor's
// decode: limit, whether the base is a multiple of 4 (LowDescDecode). The load takes both as operands, and where
// they are made is decided here, in the writer's three ways:
//   - before the entry block's first access, for the root descriptors the plan picks (VsharpPlan::root: read in
//     sibling blocks); none where the entry block holds no access;
//   - after the UboLoad or SLoad that brings the descriptor, for those the plan names (VsharpPlan::loads);
//   - before the first load that needs one, otherwise.
// A load takes the one made before it in its block or in a block that dominates its own. The writer kept these in
// caches keyed by the words and filled them as it met accesses; it keeps none in a module lowered here.
//
// The formatted accesses (BufLoad, BufStore, BufLoadFmt, BufStoreFmt, BufAtomic) take the base the same way: a
// descriptor read both ways has one. Those whose format is not known also take the decode of the format record
// (LowDescFmt of word 3), which is made where the body begins for the records the plan picks
// (DescPlan::fmt_records), after the load that brings one the plan names (VsharpPlan::fmts), or before the first
// access that needs it. Which of the two an access reads, and whether it may make one for others (not from a
// branch of its own: under its exec, in a witnessed binding's fallback, in one arm of two formats), is
// desc_plan.h's buf_use.
//
// Stage 1: range lookups. Design 5.13: an address the origin pass did not prove host-written is
// looked up in the range table before it is used. A lookup depends on the access's base alone (mem_base.h), so one
// LowRangeFind serves every access through that base that it dominates, and each such access's address takes the
// range as operands (its LowDevAddr, LowBufAddr or limit). Where the lookups go:
//   - In the body, an access takes the lookup of its base made earlier in its block or in a block that dominates
//     its own; otherwise one is made just before it.
//   - A base whose accesses lie in a loop its words are defined outside of, or in several blocks, is looked up once
//     at the end of the block that dominates them all (taken out of the loops the words are defined outside of),
//     unless that block itself holds one of the accesses. Not in a program with outlined functions.
//   - In an outlined function a lookup serves its own block only.
//   - A global access's lookup names, as a hint, the first lookup made before an access earlier in its block
//     whose base differs from its own only by a small constant: both usually lie in one range.
// (These were the memory writer's rules, kept so that the two could be compared lookup for lookup.)
#include "lower.h"

#include "desc_plan.h"
#include "ir_dom.h"

#include <algorithm>
#include <bit>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace xlat::ir {

namespace {

bool is_global(Op op) {
    return op == Op::GlobalLoad || op == Op::GlobalStore || op == Op::GlobalAtomic;
}

bool is_access(const IrInst& ins) {
    switch (ins.op) {
    case Op::UboLoad:
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
        return true;
    default:
        return false;
    }
}

// What the descriptor plan reads, of a module that is still as the passes left it.
mem::DescPlanInput desc_plan_input(const IrModule& m, const LowerOptions& o, const std::vector<uint32_t>& loop_depth) {
    mem::DescPlanInput in{m, loop_depth};
    in.direct_addresses = o.direct_addresses;
    in.aligned_wide_loads = o.aligned_wide_loads;
    in.facts = o.buf_meta_facts;
    in.readable = [&m](const mem::RootWord& rw) { return mem::root_word_readable(m, rw); };
    in.auto_cbv_ubo = o.auto_cbv_ubo;
    in.auto_buf_ssbo = o.auto_buf_ssbo;
    in.has_buffer_profile = o.has_buffer_profile;
    in.cbv_ubo_slots = o.cbv_ubo_slots;
    in.buf_ssbo_slots = o.buf_ssbo_slots;
    in.caps = o.native_buffer_caps;
    // every native shell declares the witness table's address where the device has a zero span
    in.native_witness = !m.compute_shell && o.native_buffer_caps.supports_zero_span();
    return in;
}

struct BufPlan {
    IrModule& m;
    const LowerOptions& o;
    Refusal& ref;
    LowBuilder b{m};
    IrDom dom;
    // A block that is written: not dead, or an outlined function's (which the outlining marks dead in the body).
    std::vector<uint8_t> written;
    bool is_written(BlockId blk) const { return blk < written.size() && written[blk]; }

    // --- Read-only PhysicalStorageBuffer provenance (Block + NonWritable -> LDG.E.CONSTANT) ----------------------
    bool module_ro_mem = false;
    bool has_global_write = false;
    std::unordered_set<uint32_t> written_direct_slots;

    void plan_ro_mem() {
        if (m.builder || m.compute_shell)
            return;
        bool any_mem_write = false;
        const auto scan_blk = [&](BlockId blk) {
            for (ValueId id : m.blocks[blk].body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (ins.op == Op::GlobalStore || ins.op == Op::GlobalAtomic) {
                    any_mem_write = true;
                    has_global_write = true;
                } else if (ins.op == Op::BufStore || ins.op == Op::BufStoreFmt || ins.op == Op::BufAtomic) {
                    any_mem_write = true;
                    uint8_t tbl = 0;
                    uint16_t off = 0, dw = 0;
                    std::string k;
                    if (mem::extract_direct_sbuf_slot(m, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, k))
                        written_direct_slots.insert((uint32_t(tbl) << 16) | uint32_t(off));
                }
            }
        };
        for (BlockId blk : m.rpo)
            if (!m.blocks[blk].dead)
                scan_blk(blk);
        for (const OutlinedFn& fn : m.outlined)
            for (BlockId blk : fn.blocks)
                scan_blk(blk);
        module_ro_mem = !any_mem_write;
        m.low_module_ro_mem = module_ro_mem;
    }

    bool is_ro_buf_desc(const IrInst& ins) const {
        if (m.builder || m.compute_shell || has_global_write || (ins.flags & (IF_Glc | IF_Dlc)))
            return false;
        if (module_ro_mem)
            return true;
        if (mem::is_root_srv(m, ins.args[0], ins.args[1]))
            return true;
        uint8_t tbl = 0;
        uint16_t off = 0, dw = 0;
        std::string k;
        if (mem::extract_direct_sbuf_slot(m, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, k)) {
            if (written_direct_slots.count((uint32_t(tbl) << 16) | uint32_t(off)))
                return false;
            if (tbl < m.rs.tables.size() && m.rs.tables[tbl].dword == dw) {
                const SlotKind sk = m.rs.tables[tbl].kind(uint32_t(off) / 32u);
                if (sk == SlotKind::srv || sk == SlotKind::cbv)
                    return true;
            }
            if (m.static_meta.has_no_uav)
                return true;
        }
        return false;
    }

    bool is_ro_global_load(const IrInst& ins) const {
        if (m.builder || m.compute_shell || has_global_write || (ins.flags & (IF_Glc | IF_Dlc)))
            return false;
        if (module_ro_mem)
            return true;
        const bool sa = (ins.flags & IF_HasSAddr) != 0;
        return mem::is_root_srv(m, sa ? ins.args[2] : ins.args[0], sa ? ins.args[3] : ins.args[1]);
    }

    bool is_ro_scalar_load(const IrInst& ins, mem::Origin origin) const {
        if (m.builder || m.compute_shell || (ins.flags & (IF_Glc | IF_Dlc)))
            return false;
        if (origin == mem::Origin::TableOrResHeap || origin == mem::Origin::SmpHeap)
            return true;
        if (has_global_write)
            return false;
        if (module_ro_mem)
            return true;
        return mem::is_root_srv(m, ins.args[0], ins.args[1]);
    }

    // --- Entry guards -------------------------------------------------------------------------------------------
    struct Guard {
        ValueId ok = 0;   // the guard: B1, or the word its bit is in
        uint32_t bit = 0; // the guard's bit in that word (0: it is the B1 itself)
        uint32_t align = 4;
    };
    std::vector<uint32_t> loop_depth;
    std::unordered_map<std::string, Guard> guards; // by root key
    std::vector<ValueId> at_head;                  // the guards' instructions, for the head of the body

    mem::DescPlanInput plan_input() const { return desc_plan_input(m, o, loop_depth); }

    // --- Witnessed native bindings -------------------------------------------------------------------------------
    // The descriptors the plan resolves through the host's witness table (NativeSlotPlan: to a storage block, or
    // to a texel buffer): each looked up once, at the head of the body and ahead of the guards (the writer's
    // order), as a LowWitness whose elements the accesses through the descriptor take.
    // By the slot's key, after "S:" (a storage block's: its six elements) or "T:" (a texel buffer's: index, count,
    // named, numeric class, then the LowWitness itself, whose last element no Extract names).
    std::unordered_map<std::string, std::array<ValueId, 6>> witnesses;
    std::unordered_map<ValueId, const std::array<ValueId, 6>*> witness_of;
    std::unordered_map<ValueId, mem::SbufUse> witnessed_sbuf; // the scalar-buffer loads among them
    std::unordered_map<ValueId, mem::BufUse> fmt_use;         // the formatted accesses' ways, as planned

    void plan_witnesses() {
        if (!m.low_desc_plan)
            return;
        for (const mem::NativeSlotPlan& g : m.low_desc_plan->native) {
            ValueId w[4];
            for (int k = 0; k < 4; k++)
                w[k] = root_word(g.slot.rw[k], at_head);
            using native_buf::ViewKind;
            const ViewKind kind =
                g.texel ? (g.need_rw ? ViewKind::StorageTexelBuffer : ViewKind::UniformTexelBuffer)
                        : (g.need_rw ? ViewKind::StorageBufferReadWrite : ViewKind::StorageBufferReadOnly);
            static constexpr Ty kElem[6] = {Ty::U32, Ty::U32, Ty::B1, Ty::U32, Ty::B1, Ty::B1};
            const uint8_t named = g.texel ? 4 : 6; // the elements an Extract names
            const ValueId found = b.make(m.rpo[0], IrInst{}, Op::LowWitness, Ty::Tuple, {w[0], w[1], w[2], w[3]}, 0,
                                         uint64_t(kind), g.texel ? 5 : 6);
            at_head.push_back(found);
            std::array<ValueId, 6>& elems = witnesses[(g.texel ? "T:" : "S:") + g.slot.key];
            elems = {};
            for (uint8_t k = 0; k < named; k++) {
                elems[k] = b.make(m.rpo[0], IrInst{}, Op::Extract, kElem[k], {found}, k);
                at_head.push_back(elems[k]);
            }
            if (g.texel)
                elems[4] = found;
        }
    }
    // The witness an access reads, where the plan says it reads one.
    void takes_witness(ValueId id, const mem::NativeSlotPlan* slot) {
        if (!slot)
            return;
        if (const auto w = witnesses.find((slot->texel ? "T:" : "S:") + slot->slot.key); w != witnesses.end())
            witness_of[id] = &w->second;
    }

    void plan_guards() {
        if (!m.low_desc_plan || m.low_desc_plan->guards.empty())
            return;
        const std::vector<mem::SbufGuard>& plans = m.low_desc_plan->guards;
        const BlockId entry = m.rpo[0];
        const IrInst like{};
        const auto make = [&](Op op, Ty ty, std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0) {
            at_head.push_back(b.make(entry, like, op, ty, args, sub, imm));
            return at_head.back();
        };
        const auto word = [&](const mem::RootWord& rw) { return root_word(rw, at_head); };
        const auto multiple_of = [&](ValueId w0, uint32_t align) {
            return make(Op::ICmp, Ty::B1, {make(Op::IAnd, Ty::U32, {w0, m.c32(align - 1u)}), m.c32(0)},
                        uint8_t(CmpPred::EQ));
        };
        const bool packed = plans.size() > 4; // one bit a guard, in a word
        ValueId bits = 0;
        for (size_t k = 0; k < plans.size(); k++) {
            const mem::SbufGuard& g = plans[k];
            const ValueId w0 = word(g.rw0), w2 = word(g.rw2);
            const ValueId extent =
                g.fact_stride ? make(Op::LowDescExtent, Ty::B1, {w2, 0}, 0, g.max_end | uint64_t(g.eff_stride) << 32)
                              : make(Op::LowDescExtent, Ty::B1, {w2, word(g.rw1)}, 0, g.max_end);
            Guard out;
            out.align = g.align;
            out.ok = make(Op::LAnd, Ty::B1, {extent, multiple_of(w0, g.align)});
            if (packed) {
                out.bit = 1u << k; // at most 8 guards
                const ValueId mine = out.ok ? make(Op::Select, Ty::U32, {out.ok, m.c32(out.bit), m.c32(0)}) : m.c32(0);
                bits = k == 0 ? mine : make(Op::IOr, Ty::U32, {bits, mine});
            }
            guards[g.key] = out;
        }
        if (packed)
            for (const mem::SbufGuard& g : plans) {
                Guard& out = guards[g.key];
                out.ok = bits;
            }
    }

    // A word of the root data as a value in the entry block: the constant or root argument it is, or a read of
    // its block, which goes into `made`.
    ValueId root_word(const mem::RootWord& rw, std::vector<ValueId>& made) { return low_root_word(b, m, rw, made); }

    // --- Descriptor values: base and decode ---------------------------------------------------------------------
    // A value made once for the accesses through a descriptor: its key says which descriptor, `at` is the value
    // (a base) or the elements (a decode; the last 0 where it holds no alignment bit).
    struct Shared {
        std::string key;
        BlockId blk = 0;
        ValueId at[4] = {};
    };
    std::vector<Shared> bases, decodes, fmts;
    // access -> the base, the decode, the format record's decode it takes
    std::unordered_map<ValueId, uint32_t> base_of, decode_of, fmt_of;
    std::unordered_map<ValueId, mem::SbufUse> in_place; // the loads the host's facts hold in their buffer whole
    std::unordered_set<ValueId> addressed;              // the buffer accesses that form their address where they stand
    std::unordered_set<ValueId> under_exec; // the stores and atomics the writer puts in a branch on their exec
    std::unordered_map<ValueId, mem::SbufUse> limited; // the loads that test their offset against the limit
    // The accesses a native binding serves whole: the Low op each becomes and the binding as its immediate names it.
    std::unordered_map<ValueId, std::pair<Op, uint64_t>> native_of;
    std::unordered_map<ValueId, std::vector<ValueId>> put_before, put_after; // instruction -> the values made at it

    // The one of `made` for `key` that an access in `blk` may take: made in its block before it, or (in the main
    // body) in a block that dominates its own.
    uint32_t shared(const std::vector<Shared>& made, const std::string& key, BlockId blk, const IrDom& scope) const {
        for (uint32_t k = 0; k < made.size(); k++)
            if (made[k].key == key && scope.dominates(made[k].blk, blk))
                return k;
        return ~0u;
    }
    // A descriptor's base, keyed as the writer keyed it: word 0 and what of word 1 the address is made of.
    uint32_t base_for(BlockId blk, const IrDom& scope, bool make, const IrInst& like, ValueId w0, ValueId w1,
                      std::vector<ValueId>& into) {
        std::string key = mem::desc_word_key(m, w0) + "|" + mem::desc_word_key(m, mem::canon_addr_hi(m, w1));
        uint32_t at = shared(bases, key, blk, scope);
        if (at == ~0u && make) {
            Shared s{std::move(key), blk, {}};
            s.at[0] = b.make(blk, like, Op::Addr48SignExt, Ty::U64, {w0, w1});
            into.push_back(s.at[0]);
            bases.push_back(std::move(s));
            at = uint32_t(bases.size() - 1);
        }
        return at;
    }
    // A format record's decode, keyed by the descriptor's word 3.
    uint32_t add_fmt(std::string key, BlockId blk, const IrInst& like, ValueId w3, std::vector<ValueId>& into) {
        Shared f{std::move(key), blk, {}};
        f.at[0] = b.make(blk, like, Op::LowDescFmt, Ty::U64, {w3});
        into.push_back(f.at[0]);
        fmts.push_back(std::move(f));
        return uint32_t(fmts.size() - 1);
    }
    uint32_t add_decode(std::string key, BlockId blk, const IrInst& like, ValueId w0, ValueId w1, ValueId w2,
                        uint64_t imm, std::vector<ValueId>& into) {
        Shared d{std::move(key), blk, {}};
        const ValueId tuple = b.make(blk, like, Op::LowDescDecode, Ty::Tuple, {w0, w1, w2}, 0, imm, 4);
        into.push_back(tuple);
        static constexpr Ty kElem[4] = {Ty::U32, Ty::U32, Ty::B1, Ty::B1};
        for (uint8_t k = 0; k < 4; k++)
            if (k < 3 || (imm & kLowDecodeAlign)) {
                d.at[k] = b.make(blk, like, Op::Extract, kElem[k], {tuple}, k);
                into.push_back(d.at[k]);
            }
        decodes.push_back(std::move(d));
        return uint32_t(decodes.size() - 1);
    }

    // Whether a scalar-buffer load reads under its descriptor's entry guard.
    bool under_guard(ValueId id, const IrInst& ins) const {
        uint32_t off = 0;
        return !guards.empty() && guards.count(mem::sbuf_root_key(m, ins)) &&
               mem::sbuf_guard_load(plan_input(), id, ins, off);
    }

    // A storage block's binding as a Low access names it.
    static uint64_t ssbo_bits(const mem::BufSsboPlan& p) {
        return uint64_t(p.binding) << kLowNativeSlotShift | (p.non_writable ? kLowSsboReadOnly : 0) |
               (p.stride_align4 ? kLowSsboStrideAlign4 : 0);
    }

    void plan_values() {
        if (!m.low_desc_plan)
            return;
        const mem::DescPlan& plan = *m.low_desc_plan;
        const mem::VsharpPlan& vp = plan.vsharp;
        const mem::DescPlanInput in = plan_input();
        // Direct root words can be precomputed at the main entry only.
        const bool root_ahead = m.outlined.empty();
        const uint32_t fmt_sites = mem::fmt_load_sites(m);
        // The format records the plan decodes once where the body begins (the writer's head: a native shell's,
        // with the origin pass run).
        if (root_ahead && !m.compute_shell && (m.passes_run & Pass_Origins))
            for (const mem::SlotWord& g : plan.fmt_records)
                add_fmt("rw:" + g.key, m.rpo[0], IrInst{}, root_word(g.rw, at_head), at_head);
        const auto block = [&](BlockId blk, const IrDom& scope) {
            bool first = root_ahead && &scope == &dom && blk == m.rpo[0] && vp.root_considered;
            for (const ValueId id : m.blocks[blk].body) {
                const IrInst ins = m.insts[id]; // a copy: instructions are made below
                if ((ins.flags & IF_Dead) || !is_access(ins))
                    continue;
                if (std::exchange(first, false))
                    for (const mem::RootVsharp& g : vp.root) {
                        std::vector<ValueId>& into = put_before[id];
                        const ValueId w0 = root_word(g.rw0, into), w1 = root_word(g.rw1, into),
                                      w2 = root_word(g.rw2, into);
                        base_for(blk, scope, true, IrInst{}, w0, w1, into);
                        add_decode("rw:" + mem::root_word_key(g.rw0) + "|rw:" + mem::root_word_key(g.rw1) +
                                       "|rw:" + mem::root_word_key(g.rw2),
                                   blk, IrInst{}, w0, w1, w2,
                                   (g.need_align ? kLowDecodeAlign : 0) | (g.fact_al4 ? kLowDecodeAlignKnown : 0) |
                                       (g.fact_stride ? kLowDecodeStride | uint64_t(g.eff_stride) << 32 : 0),
                                   into);
                    }
                if (ins.op == Op::SBufferLoad) {
                    const mem::SbufUse use = mem::sbuf_use(in, plan, id, ins, under_guard(id, ins));
                    if (use.cbv)
                        native_of[id] = {Op::LowCbvLoad, uint64_t(use.cbv->declared_bytes) |
                                                             uint64_t(use.cbv->binding) << kLowNativeSlotShift};
                    else if (use.ssbo)
                        native_of[id] = {Op::LowSsboLoad, ssbo_bits(*use.ssbo)};
                    if (!use.address)
                        continue;
                    takes_witness(id, use.witness);
                    if (witness_of.count(id))
                        witnessed_sbuf[id] = use;
                    std::vector<ValueId> made;
                    if (const uint32_t at = base_for(blk, scope, !use.own_branch, ins, ins.args[0], ins.args[1], made);
                        at != ~0u) {
                        base_of[id] = at;
                        if (use.direct && !use.own_branch)
                            in_place[id] = use;
                        else if (!use.direct && !use.guarded && !use.own_branch)
                            limited[id] = use;
                    }
                    if (use.decode) {
                        std::string key = mem::desc_word_key(m, ins.args[0]) + "|" +
                                          mem::desc_word_key(m, ins.args[1]) + "|" + mem::desc_word_key(m, ins.args[2]);
                        uint32_t at = shared(decodes, key, blk, scope);
                        if (at == ~0u && use.makes_decode)
                            at = add_decode(
                                std::move(key), blk, ins, ins.args[0], ins.args[1], ins.args[2],
                                (use.align ? kLowDecodeAlign : 0) |
                                    (use.stride_const ? kLowDecodeStride | uint64_t(use.eff_stride) << 32 : 0),
                                made);
                        if (at != ~0u)
                            decode_of[id] = at;
                    }
                    if (!made.empty())
                        put_before[id].insert(put_before[id].end(), made.begin(), made.end());
                } else if (ins.op == Op::BufLoad || ins.op == Op::BufStore || ins.op == Op::BufLoadFmt ||
                           ins.op == Op::BufStoreFmt || ins.op == Op::BufAtomic) {
                    const mem::BufUse use = mem::buf_use(in, plan, id, ins, o.loop_guard_var, fmt_sites);
                    if (use.ssbo)
                        native_of[id] = ins.op == Op::BufLoad
                                            ? std::pair{Op::LowSsboLoad, ssbo_bits(*use.ssbo) | kLowSsboRecords}
                                            : std::pair{Op::LowSsboStore, ssbo_bits(*use.ssbo)};
                    takes_witness(id, use.witness);
                    if (use.way != mem::BufUse::Fmt::None)
                        fmt_use[id] = use;
                    std::vector<ValueId> made;
                    if (use.fmt != mem::DescRead::None) {
                        std::string key = mem::desc_word_key(m, ins.args[3]);
                        uint32_t at = shared(fmts, key, blk, scope);
                        if (at == ~0u && use.fmt == mem::DescRead::Made)
                            at = add_fmt(std::move(key), blk, ins, ins.args[3], made);
                        if (at != ~0u)
                            fmt_of[id] = at;
                    }
                    if (use.base != mem::DescRead::None)
                        if (const uint32_t at = base_for(blk, scope, use.base == mem::DescRead::Made, ins, ins.args[0],
                                                         ins.args[1], made);
                            at != ~0u) {
                            base_of[id] = at;
                            if (use.base == mem::DescRead::Made)
                                addressed.insert(id);
                        }
                    if (use.base == mem::DescRead::Taken && !use.witnessed &&
                        (ins.op == Op::BufStore || ins.op == Op::BufAtomic))
                        under_exec.insert(id);
                    if (!made.empty())
                        put_before[id].insert(put_before[id].end(), made.begin(), made.end());
                } else if (ins.op == Op::UboLoad || ins.op == Op::SLoad) {
                    // A load of fewer words than the plan counted on brings no such descriptor.
                    for (const mem::LoadVsharp& l : vp.loads) {
                        if (l.load != id || l.k0 >= ins.sub || l.k1 >= ins.sub || l.k2 >= ins.sub)
                            continue;
                        std::string key = mem::load_word_key(m, id, l.k0) + "|" + mem::load_word_key(m, id, l.k1) +
                                          "|" + mem::load_word_key(m, id, l.k2);
                        if (shared(decodes, key, blk, scope) != ~0u)
                            continue; // a block above has it
                        std::vector<ValueId>& into = put_after[id];
                        const uint8_t from[3] = {l.k0, l.k1, l.k2};
                        ValueId w[3];
                        for (int k = 0; k < 3; k++) {
                            w[k] = b.make(blk, ins, Op::Extract, Ty::U32, {id}, from[k]);
                            into.push_back(w[k]);
                        }
                        base_for(blk, scope, true, ins, w[0], w[1], into);
                        add_decode(std::move(key), blk, ins, w[0], w[1], w[2], l.need_align ? kLowDecodeAlign : 0,
                                   into);
                    }
                    // ... nor such a format record.
                    for (const mem::LoadFmt& l : vp.fmts) {
                        if (l.load != id || l.k3 >= ins.sub)
                            continue;
                        std::string key = mem::load_word_key(m, id, l.k3);
                        if (shared(fmts, key, blk, scope) != ~0u)
                            continue;
                        std::vector<ValueId>& into = put_after[id];
                        const ValueId w3 = b.make(blk, ins, Op::Extract, Ty::U32, {id}, l.k3);
                        into.push_back(w3);
                        add_fmt(std::move(key), blk, ins, w3, into);
                    }
                }
            }
        };
        for (BlockId blk : m.rpo)
            if (!m.blocks[blk].dead)
                block(blk, dom);
        for (const OutlinedFn& fn : m.outlined) {
            IrDom fn_dom;
            const bool ir_order = fn.has_ir_block_order();
            if (ir_order)
                IrDom::build(fn.cfg, fn_dom.d);
            for (BlockId blk : ir_order ? fn.cfg.order : fn.blocks)
                block(blk, fn_dom);
        }
    }

    // A scalar-buffer load's entry guard as its LowGuardedLoad takes it ({guard, tier, alignment}), or nothing.
    std::vector<ValueId> guard_operands(LowBuilder& lb) {
        const IrInst ins = lb.src();
        if (ins.op != Op::SBufferLoad || guards.empty() || m.blocks[ins.block].dead)
            return {};
        const auto g = guards.find(mem::sbuf_root_key(m, ins));
        if (g == guards.end())
            return {};
        const Guard& gd = g->second;
        if (!under_guard(lb.id(), ins))
            return {0, 0, m.c32(gd.align)}; // under a guarded descriptor, not read under the guard
        const auto mine = [&](ValueId v) {
            if (!v || !gd.bit)
                return v;
            return lb.put(Op::ICmp, Ty::B1, {lb.put(Op::IAnd, Ty::U32, {v, m.c32(gd.bit)}), m.c32(0)},
                          uint8_t(CmpPred::NE));
        };
        const ValueId ok = mine(gd.ok);
        return {ok, 0, m.c32(gd.align)};
    }

    bool fail(const IrInst& ins, const char* detail) {
        ref = {Reason::unsupported_construct, ins.orig_pc, op_name(ins.op), detail};
        return false;
    }

    // A global access, whole.
    bool lower_global(LowBuilder& lb) {
        const IrInst ins = lb.src();
        const bool sa = (ins.flags & IF_HasSAddr) != 0;
        // What the memory writer refuses of any access (emit_mem_op), by its reasons.
        if (!m.compute_shell && !(m.passes_run & Pass_Origins))
            return fail(ins, "descriptor origin check (pass_origins) has not run");
        if (m.stage == Stage::geometry && !m.compute_shell && mem::driver_record_hi(m, sa ? ins.args[3] : ins.args[1]))
            return fail(ins, "an access through the geometry driver record other than a load of its words at "
                             "+0xb8..+0xbf (all the shell provides)");
        const ValueId exec = ins.extra[0];
        // The device address: bits 47:0 of (saddr + zero-extended vaddr, or the 64-bit vaddr) + the signed offset,
        // sign-extended from bit 47.
        const ValueId pair =
            sa ? lb.put(Op::LowAddrAdd, Ty::U64, {lb.put(Op::Pack64, Ty::U64, {ins.args[2], ins.args[3]}), ins.args[0]})
               : lb.put(Op::Pack64, Ty::U64, {ins.args[0], ins.args[1]});
        const ValueId game = lb.put(Op::LowAddr48, Ty::U64, {pair}, 0, uint32_t(ins.imm));
        const auto proven = [&](uint32_t game_align) { return uint64_t(std::countr_zero(game_align)); };
        const uint64_t mem = (ins.flags & (IF_Glc | IF_Dlc)) ? kLowMemCoherent : 0;
        if (ins.op == Op::GlobalLoad) {
            const uint64_t half = (ins.flags & IF_Short16) ? kLowMemShort : 0;
            if (const auto fact = m.mem_origins.find(lb.id()); fact != m.mem_origins.end() && fact->second.kind == 3) {
                lb.finish(Op::LowCodeLoad, {game}, ins.sub, half);
                return true;
            }
            const bool code = mem::global_load_reads_code(m, ins);
            lb.finish(Op::LowMemLoad, {game, exec, code ? game : 0}, ins.sub,
                      mem | half | (code ? kLowMemCode : 0) | (is_ro_global_load(ins) ? kLowMemReadOnly : 0) |
                          proven(mem::global_addr_align(m, ins)));
        } else if (ins.op == Op::GlobalStore) {
            lb.finish(Op::LowMemStore, {game, exec},
                      std::vector<ValueId>(ins.extra.begin() + 1, ins.extra.begin() + 1 + ins.sub), ins.sub,
                      mem | kLowMemGlobal | proven(mem::global_store_addr_align(m, ins)));
        } else {
            lb.finish(Op::LowMemAtomic, {game, exec, ins.extra[1], ins.extra.size() > 2 ? ins.extra[2] : 0}, ins.sub,
                      mem | kLowMemGlobal);
        }
        return true;
    }

    // The base an access forms its address from: the shared one it takes, or its own where it takes none (in a
    // branch of its own it makes none for others).
    ValueId base_value(LowBuilder& lb, const IrInst& ins) {
        const auto shared_base = base_of.find(lb.id());
        return shared_base != base_of.end() ? bases[shared_base->second].at[0]
                                            : lb.put(Op::Addr48SignExt, Ty::U64, {ins.args[0], ins.args[1]});
    }

    void lower_in_place(LowBuilder& lb, const mem::SbufUse& use) {
        const IrInst ins = lb.src();
        const ValueId on = m.cbool(true);
        ValueId d = base_value(lb, ins);
        if (use.off_c)
            d = lb.put(Op::LowAddrAdd, Ty::U64, {d, 0}, 0, use.off_c);
        lb.finish(Op::LowMemLoad, {d, on, 0}, ins.sub,
                  kLowMemInPlace | (is_ro_buf_desc(ins) ? kLowMemReadOnly : 0) |
                      uint64_t(std::countr_zero(use.base_align)) | uint64_t(use.off_c & 15u) << kLowMemResidueShift);
    }

    // A scalar load (s_load_dword*), whole: where its pointer comes from decides its address, and the access is
    // a LowMemLoad of dwords, or a LowCodeLoad where the origin pass proved the address the program's own.
    bool lower_scalar(LowBuilder& lb) {
        const IrInst ins = lb.src();
        const ValueId lo = ins.args[0], hi = ins.args[1];
        if (!m.compute_shell && !(m.passes_run & Pass_Origins))
            return false;
        // The geometry stage's driver record: only its words at +0xb8..+0xbf, through the record itself, and
        // the address is then the record's (its high half as the driver gave it, not as the program masked it).
        const ValueId rec_hi = m.stage == Stage::geometry ? mem::driver_record_hi(m, hi) : 0;
        mem::Origin origin = mem::Origin::Final;
        if (rec_hi && !m.compute_shell) {
            uint32_t off = 0;
            const IrInst& l = m.insts[lo];
            if (l.op != Op::Entry || entry_kind(l.imm) != EntryKind::GsDriverRecLo || !m.is_const32(ins.args[2], off) ||
                off < 0xb8 || off + 4u * ins.sub > 0xc0)
                return false;
        } else if (const auto fact = m.mem_origins.find(lb.id()); fact != m.mem_origins.end()) {
            const MemOrigin& f = fact->second;
            origin = f.kind == 3   ? mem::Origin::Code
                     : f.kind == 5 ? mem::Origin::Final
                     : f.kind == 1 ? (ArgKind(f.arg_cls) == ArgKind::smp_heap ? mem::Origin::SmpHeap
                                                                              : mem::Origin::TableOrResHeap)
                                   : mem::Origin::Unknown;
        } else {
            origin = mem::pointer_origin(m, lo, hi);
            if (origin == mem::Origin::Unknown && m.compute_shell)
                origin = mem::Origin::Final;
        }
        uint32_t hi_c = 1;
        const bool hi_zero = m.is_const32(hi, hi_c) && hi_c == 0;
        if (origin == mem::Origin::Unknown && (m.builder || !hi_zero))
            origin = mem::Origin::Final; // 64-bit native pointer (only ambiguous 32-bit hi_zero pointers are refused)
        if (origin == mem::Origin::Unknown)
            return false;
        const ValueId on = ins.args[3] ? ins.args[3] : m.cbool(true);
        const uint64_t scalar = kLowMemScalar | ((ins.flags & (IF_Glc | IF_Dlc)) ? kLowMemCoherent : 0);
        if (origin == mem::Origin::Code) {
            const ValueId at =
                lb.put(Op::LowAddrAdd, Ty::U64, {lb.put(Op::Addr48SignExt, Ty::U64, {lo, hi}), ins.args[2]});
            lb.finish(Op::LowCodeLoad, {at}, ins.sub, scalar);
            return true;
        }
        // A final address as it is (bits 47:0, sign-extended), or a 32-bit table or heap pointer off its heap.
        const ValueId base =
            origin == mem::Origin::Final
                ? lb.put(Op::Addr48SignExt, Ty::U64, {lo, rec_hi ? rec_hi : hi})
                : lb.put(Op::LowAddrAdd, Ty::U64,
                         {lb.put(Op::LowHeapBase, Ty::U64, {}, origin == mem::Origin::SmpHeap ? 1 : 0), lo});
        const ValueId game = lb.put(Op::LowAddrAdd, Ty::U64, {base, ins.args[2]}, 0, kLowAddrAlign4);
        // An unproven final address in a program that reads its own words may be one of them unless proven non-code.
        const bool non_code =
            (m.passes_run & Pass_Origins) ? (ins.flags & IF_NonCodeAddr) != 0 : prove_non_code_addr_standalone(m, ins);
        const bool own =
            !non_code && origin == mem::Origin::Final && !(ins.flags & IF_RangeDirect) && m.uses_getpc && m.code_words;
        uint64_t align_log2 = 2u;
        {
            uint32_t lo_al = mem::known_bits(m, lo).align_bytes();
            if (origin == mem::Origin::TableOrResHeap || origin == mem::Origin::SmpHeap) {
                // Resource/sampler heap bases and descriptor table root pointers are >= 16B aligned.
                const ValueId lo_c = mem::canon_copy(m, lo);
                if (lo_c && lo_c < m.insts.size() && m.insts[lo_c].op == Op::Entry &&
                    entry_kind(m.insts[lo_c].imm) == EntryKind::RootArg)
                    lo_al = 16u;
            }
            const uint32_t off_al = mem::known_bits(m, ins.args[2]).align_bytes();
            if (lo_al >= 4u && off_al >= 4u)
                align_log2 = uint64_t(std::countr_zero(std::min({16u, lo_al, off_al})));
        }
        lb.finish(Op::LowMemLoad, {game, on, own ? game : 0}, ins.sub,
                  scalar | (own ? kLowMemCode : 0) | (is_ro_scalar_load(ins, origin) ? kLowMemReadOnly : 0) |
                      align_log2);
        return true;
    }

    // A buffer access's address and bounds, as a value: the access's own operands where it had them, and the base.
    ValueId counted_w2 = 0;
    ValueId buf_addr(LowBuilder& lb, const IrInst& ins, bool rem, uint32_t ok_bytes, ValueId ok_of = 0,
                     uint64_t how = 0) {
        const ValueId base = base_value(lb, ins);
        std::vector<ValueId> extra{ins.extra[0], ins.extra[1], ins.extra[2], ins.extra[3], base};
        if (ok_of)
            extra.push_back(ok_of);
        if (counted_w2)
            extra.push_back(counted_w2);
        return lb.put(Op::LowBufAddr, Ty::Tuple, {ins.args[0], ins.args[1], ins.args[2], ins.args[3]}, extra,
                      uint8_t((rem ? kLowBufRem : 0) | (ok_of ? kLowBufOkDyn : uint8_t(ok_bytes << kLowBufOkShift))),
                      ins.imm | how | (counted_w2 ? kLowBufAddrCounted : 0), 3);
    }

    // A formatted buffer load with a format of its own (the instruction's): the address and whether one element of
    // that format is inside a LowBufAddr, the load a LowBufLoadFmt in its own-format mode. The writer takes
    // nothing as known of such a load's operands unless the host gave facts about the descriptor, and neither
    // does the address then (kLowBufAddrRaw); with facts it shares the descriptor's base.
    void lower_own_fmt_load(LowBuilder& lb) {
        const IrInst ins = lb.src();
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const ValueId at = buf_addr(lb, ins, false, 0, 0, kLowBufAddrOwnFmt | (st.from_meta_fact ? 0 : kLowBufAddrRaw));
        const ValueId addr = lb.put(Op::Extract, Ty::U64, {at}, 0);
        const ValueId inside = lb.put(Op::Extract, Ty::B1, {at}, 2);
        std::vector<ValueId> extra{ins.args[0], ins.args[3], 0};
        lb.finish(Op::LowBufLoadFmt, {addr, inside, 0, ins.extra[3]}, std::move(extra), ins.sub,
                  kLowBufFmtKnown | kLowBufFmtOwn | uint64_t(buf_tbuf_format(ins.imm) & 0x7f) << kLowBufFmtShift |
                      (is_ro_buf_desc(ins) ? kLowBufAccReadOnly : 0));
    }

    // The format record's decode a formatted access reads: the shared one it takes, its own where it takes none
    // (in a branch of its own), or 0 for a constant word 3, whose record is a constant.
    ValueId record_value(LowBuilder& lb, const IrInst& ins) {
        if (const auto f = fmt_of.find(lb.id()); f != fmt_of.end())
            return fmts[f->second].at[0];
        uint32_t w3 = 0;
        return m.is_const32(ins.args[3], w3) ? 0 : lb.put(Op::LowDescFmt, Ty::U64, {ins.args[3]});
    }

    // A formatted buffer load (BufLoadFmt) that reads its element where it stands, of a format that is not known:
    // the element's size is a field of the format record's decode, the address and whether that many bytes are
    // inside a LowBufAddr, and the load a LowBufLoadFmt that takes the record. (A constant word 3 here names no
    // format: its record is 0.)
    void fmt_inline(LowBuilder& lb, const IrInst& ins) {
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const ValueId record = record_value(lb, ins);
        const ValueId meta = record ? record : m.c64(0);
        const ValueId esize = lb.put(Op::LowFmtField, Ty::U32, {meta}, 0, 55u | uint64_t(0x1f) << 8);
        const ValueId at = buf_addr(lb, ins, false, 0, esize);
        const ValueId addr = lb.put(Op::Extract, Ty::U64, {at}, 0);
        const ValueId inside = lb.put(Op::Extract, Ty::B1, {at}, 2);
        std::vector<ValueId> extra{ins.args[0], ins.args[3], esize};
        lb.finish(Op::LowBufLoadFmt, {addr, inside, meta, ins.extra[3]}, std::move(extra), ins.sub,
                  (st.off_align4 ? kLowBufAccOffAligned : 0) | (is_ro_buf_desc(ins) ? kLowBufAccReadOnly : 0) |
                      uint64_t(std::countr_zero(st.addr_align)) << kLowBufAccAlignShift);
    }

    // What a buffer access's two ways both read, made ahead of them as its writer makes them (and where the
    // post-emission pass merges them across accesses): its byte offset (a constant, the offset operand, or their
    // sum with the instruction's own, which then carries what was known of the operand) and, under an exec that
    // may be off, the record count as that lane reads it (0). `access`: the access with the sum as its offset.
    struct Ahead {
        IrInst access;
        ValueId boff = 0, counted = 0;
    };
    Ahead operands_ahead(LowBuilder& lb, const IrInst& ins, const mem::BufStatics& st) {
        Ahead a{ins, ins.extra[1], 0};
        if (st.bound.boff_const) {
            a.boff = m.c32(st.bound.boff_val);
        } else if (const uint32_t own_off = buf_offset(ins.imm)) {
            a.boff = lb.put(Op::IAdd, Ty::U32, {ins.extra[1], m.c32(own_off)});
            m.insts[a.boff].umax = st.bound.boff_umax;
            a.access.extra[1] = a.boff;
            a.access.imm &= ~0xffffffffull;
        }
        // (Inside an arm the post-emission pass cannot merge it across accesses: the sample with native buffers
        // came out 61,000 words larger, one module 9%.)
        if (!st.exec_always_on)
            a.counted = lb.put(Op::Select, Ty::U32, {ins.extra[3], ins.args[2], m.c32(0)});
        return a;
    }

    // A formatted access's way other than a load read where it stands: the general function, one known format,
    // or one of two known formats, each in an arm of a selection on the descriptor's format field. The last
    // instruction of each is the builder's `finish`.
    void fmt_way(LowBuilder& lb, const mem::BufUse& use, const Ahead& a) {
        const IrInst& ins = a.access;
        const IrInst src = lb.src();
        const bool load = src.op == Op::BufLoadFmt, d16 = (src.flags & IF_D16) != 0;
        uint64_t how = (d16 ? kLowFmtD16 : 0) | ((src.flags & (IF_Glc | IF_Dlc)) ? kLowFmtCoherent : 0) |
                       ((load && is_ro_buf_desc(src)) ? kLowFmtReadOnly : 0);
        std::vector<ValueId> tail; // a store's channels or a load's old destination
        for (size_t k = 4; !load && k < 8; k++)
            tail.push_back(k < src.extra.size() ? src.extra[k] : m.c32(0));
        if (load && d16 && src.sub == 1) {
            tail.push_back(src.extra[4]);
            how |= kLowFmtOld;
        }
        const auto known = [&](uint8_t fmt) {
            const bool element = fmt >= 1 && fmt < 78; // else nothing is addressed
            std::vector<ValueId> extra{ins.extra[0], ins.extra[1], ins.extra[2], ins.extra[3],
                                       element ? base_value(lb, src) : 0};
            extra.insert(extra.end(), tail.begin(), tail.end());
            if (a.counted)
                extra.push_back(a.counted);
            lb.finish(load ? Op::LowFmtLoadConst : Op::LowFmtStoreConst,
                      {ins.args[0], ins.args[1], ins.args[2], ins.args[3]}, std::move(extra), src.sub,
                      (ins.imm & 0xffffffffull) | how | uint64_t(fmt) << kLowFmtConstShift |
                          (a.counted ? kLowBufAddrCounted : 0));
        };
        switch (use.way) {
        case mem::BufUse::Fmt::Known:
            known(use.fmts[0]);
            return;
        case mem::BufUse::Fmt::OneOfTwo: {
            const ValueId field =
                lb.put(Op::IAnd, Ty::U32, {lb.put(Op::ILShr, Ty::U32, {ins.args[3], m.c32(12)}), m.c32(0x7f)});
            const ValueId first = lb.put(Op::ICmp, Ty::B1, {field, m.c32(use.fmts[0])}, uint8_t(CmpPred::EQ));
            lb.put(Op::LowIf, Ty::Void, {first}, load ? 1 : 0);
            const bool outer = lb.detached(); // the access's ways are already another selection's arm
            lb.begin_detached();
            known(use.fmts[0]);
            const ValueId one = lb.made();
            lb.put(Op::LowElse, Ty::Void, {});
            known(use.fmts[1]);
            const ValueId other = lb.made();
            if (!outer)
                lb.end_detached();
            if (load) {
                lb.put(Op::LowEndIf, Ty::Void, {});
                lb.finish(Op::LowMerge, {one, other}, src.sub, 0);
            } else {
                lb.finish(Op::LowEndIf, {}, 0, 0);
            }
            return;
        }
        default: { // the general function
            std::vector<ValueId> extra{ins.extra[0], a.boff, ins.extra[2], record_value(lb, src), ins.extra[3]};
            extra.insert(extra.end(), tail.begin(), tail.end());
            lb.finish(load ? Op::LowFmtLoadFn : Op::LowFmtStoreFn,
                      {ins.args[0], ins.args[1], a.counted ? a.counted : ins.args[2], ins.args[3]}, std::move(extra),
                      src.sub, how);
            return;
        }
        }
    }

    // A formatted access (BufLoadFmt, BufStoreFmt), whole. A format of its own, or an unknown one read where it
    // stands, is an address and a LowBufLoadFmt; the other ways are fmt_way's. A store stands under its exec's
    // selection (kLowIfExec). Through a witnessed texel binding the access is a selection on whether the host
    // named one: the binding's element in one arm (LowTexelLoad, LowTexelStore), its way in the other, a load
    // their LowMerge.
    bool lower_fmt(LowBuilder& lb) {
        const IrInst ins = lb.src();
        const bool load = ins.op == Op::BufLoadFmt;
        if (load && buf_tbuf_format(ins.imm)) {
            lower_own_fmt_load(lb);
            return true;
        }
        const mem::BufUse use = fmt_use.at(lb.id());
        const auto w = witness_of.find(lb.id());
        const bool witnessed = w != witness_of.end();
        if (use.way == mem::BufUse::Fmt::Inline && !witnessed) {
            fmt_inline(lb, ins);
            return true;
        }
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const Ahead a = operands_ahead(lb, ins, st);
        if (!load)
            lb.put(Op::LowIf, Ty::Void, {ins.extra[3]}, 0, kLowIfExec);
        ValueId native = 0;
        if (witnessed) {
            const std::array<ValueId, 6>& e = *w->second;
            lb.put(Op::LowIf, Ty::Void, {e[2]}, load ? 1 : 0);
            if (load) {
                const bool storage = m.insts[e[4]].imm == uint64_t(native_buf::ViewKind::StorageTexelBuffer);
                native = lb.put(Op::LowTexelLoad, Ty::Tuple, {e[0], e[1], e[3], ins.extra[0]},
                                std::vector<ValueId>{st.exec_always_on ? 0 : ins.extra[3], e[4]}, ins.sub,
                                storage ? kLowTexelStorage : 0, ins.sub);
            } else {
                std::vector<ValueId> channels;
                for (size_t k = 4; k < 8; k++)
                    channels.push_back(k < ins.extra.size() ? ins.extra[k] : m.c32(0));
                lb.put(Op::LowTexelStore, Ty::Void, {e[0], e[3], ins.extra[0]}, channels, 0, 0, 0);
            }
            lb.put(Op::LowElse, Ty::Void, {});
        }
        const bool inner = witnessed || !load; // the way's last instruction is not the access's
        if (inner)
            lb.begin_detached();
        counted_w2 = a.counted;
        if (use.way == mem::BufUse::Fmt::Inline)
            fmt_inline(lb, a.access);
        else
            fmt_way(lb, use, a);
        counted_w2 = 0;
        const ValueId own = inner ? lb.end_detached() : 0;
        if (load && witnessed) {
            lb.put(Op::LowEndIf, Ty::Void, {});
            lb.finish(Op::LowMerge, {native, own}, ins.sub, 0);
        } else if (!load) {
            if (witnessed)
                lb.put(Op::LowEndIf, Ty::Void, {});
            lb.finish(Op::LowEndIf, {}, 0, 0); // the exec's
        }
        return true;
    }

    // A buffer load or store of dwords or a halfword (BufLoad, BufStore) that forms its address where it stands:
    // the address and bounds (LowBufAddr), and a LowBufLoad or LowBufStore that says what is known of them before
    // anything is tested. A store that stands here has an exec known set (buf_use: another is in a branch).
    // `as`: the access as it is to be read where that is not as it stands (its byte offset made a value).
    void lower_buf_access(LowBuilder& lb, const IrInst* as = nullptr) {
        const IrInst ins = as ? *as : lb.src();
        const bool store = ins.op == Op::BufStore;
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const bool u16 = (ins.flags & IF_Short16) != 0;
        const uint32_t n = u16 ? 1u : ins.sub;
        const int8_t ok_first = st.bound.ok_const(u16 ? 2 : 4), ok_all = st.bound.ok_const(u16 ? 2 : 4u * n);
        // What the access's form reads of the bounds: the bytes inside where two dwords or more are not all
        // known inside, and whether the first is inside for one dword or a halfword.
        const bool rem = !u16 && n >= 2 && (store ? ok_all != 1 : (ok_all < 0 || (ok_all == 0 && ok_first != 0)));
        const bool ok = store ? (u16 || n == 1) : (ok_first != 0 && (u16 || n == 1));
        const ValueId at = buf_addr(lb, ins, rem, ok ? (u16 ? 2u : 4u) : 0u);
        const ValueId addr = lb.put(Op::Extract, Ty::U64, {at}, 0);
        const ValueId left = rem ? lb.put(Op::Extract, Ty::U32, {at}, 1) : 0;
        const ValueId first = ok ? lb.put(Op::Extract, Ty::B1, {at}, 2) : 0;
        const auto known = [](int8_t k) { return uint64_t(k < 0 ? 3 : k); };
        const bool pred = under_exec.count(lb.id()) != 0; // a store the writer puts in a branch on its exec
        const uint64_t imm = (pred ? kLowBufAccPred : 0) | (u16 ? kLowBufAccShort : 0) |
                             known(ok_first) << kLowBufAccFirstShift | known(ok_all) << kLowBufAccAllShift |
                             (st.off_align4 ? kLowBufAccOffAligned : 0) |
                             ((ins.flags & (IF_Glc | IF_Dlc)) ? kLowBufAccCoherent : 0) |
                             ((!store && is_ro_buf_desc(ins)) ? kLowBufAccReadOnly : 0) |
                             uint64_t(std::countr_zero(st.addr_align)) << kLowBufAccAlignShift;
        std::vector<ValueId> extra{ins.args[0]};
        if (store)
            extra.insert(extra.end(), ins.extra.begin() + 4, ins.extra.begin() + 4 + n);
        if (store)
            lb.finish(Op::LowBufStore, {addr, left, first, pred ? ins.extra[3] : 0}, std::move(extra), ins.sub, imm);
        else
            lb.finish(Op::LowBufLoad, {addr, left, first, ins.extra[3]}, std::move(extra), ins.sub, imm);
    }

    // A buffer atomic that stands here (its exec known set): the address and whether its dword is inside
    // (LowBufAddr), and the operation there.
    void lower_buf_atomic(LowBuilder& lb) {
        const IrInst ins = lb.src();
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const ValueId at = buf_addr(lb, ins, false, 4);
        const ValueId addr = lb.put(Op::Extract, Ty::U64, {at}, 0);
        const ValueId first = lb.put(Op::Extract, Ty::B1, {at}, 2);
        const bool pred = under_exec.count(lb.id()) != 0; // an atomic the writer puts in a branch on its exec
        std::vector<ValueId> extra;
        if (pred)
            extra.push_back(ins.extra[3]);
        lb.finish(Op::LowBufAtomic, {addr, first, ins.extra[4], ins.extra.size() > 5 ? ins.extra[5] : 0},
                  std::move(extra), ins.sub,
                  (pred ? kLowBufAccPred : 0) |
                      ((st.from_meta_fact && st.addr_align >= 4u) ? kLowBufAccFactAligned : 0));
    }

    // A scalar-buffer load that tests its offset against its descriptor's limit: the base, the offset, and the
    // limit as values (the host's "held", a constant limit, the descriptor's decode, or the record count itself
    // where the stride is 1), with what was decided of the test in the immediate.
    bool lower_limited(LowBuilder& lb, const mem::SbufUse& use) {
        const IrInst ins = lb.src();
        const mem::SbufStatics& st = use.st;
        const bool stride1 = st.stride_const && st.eff_stride == 1u;
        const ValueId base = base_value(lb, ins); // ahead of a decode of its own, as its writer has them
        if (st.record_load_align) {
            const ValueId off = ins.extra[0];
            const auto shift = std::countr_zero(st.eff_stride);
            const ValueId record = lb.put(Op::ILShr, Ty::U32, {off, m.c32(shift)});
            const ValueId inside = lb.put(Op::ICmp, Ty::B1, {record, ins.args[2]}, uint8_t(CmpPred::LT));
            const ValueId word_off = lb.put(Op::IAnd, Ty::U32, {off, m.c32(~3u)});
            const ValueId addr = lb.put(Op::LowAddrAdd, Ty::U64, {base, word_off});
            lb.finish(Op::LowMemLoad, {addr, inside, 0}, ins.sub,
                      kLowMemScalar | (is_ro_buf_desc(ins) ? kLowMemReadOnly : 0) |
                          uint64_t(std::countr_zero(st.record_load_align)));
            return true;
        }
        ValueId lim[4] = {};
        if (st.fact_extent_covers) {
            lim[0] = m.c32(~0u), lim[1] = m.c32(1), lim[2] = m.cbool(true);
        } else if (st.limit_const) {
            lim[0] = m.c32(uint32_t(st.limit64)), lim[1] = m.c32(uint32_t(st.limit64 >> 32));
            lim[2] = m.cbool((st.limit64 >> 32) != 0);
        } else if (const auto d = decode_of.find(lb.id()); d != decode_of.end()) {
            std::copy(decodes[d->second].at, decodes[d->second].at + 4, lim);
        } else if (stride1) {
            lim[0] = ins.args[2], lim[1] = m.c32(0), lim[2] = m.cbool(false); // the record count is the limit
        } else if (use.own_branch) { // in a branch of its own: its own decode, where it stands
            const uint64_t how = (use.align ? kLowDecodeAlign : 0) |
                                 (use.stride_const ? kLowDecodeStride | uint64_t(use.eff_stride) << 32 : 0);
            const ValueId decode = lb.put(Op::LowDescDecode, Ty::Tuple, {ins.args[0], ins.args[1], ins.args[2]},
                                          std::vector<ValueId>{}, 0, how, 4);
            static constexpr Ty kElem[4] = {Ty::U32, Ty::U32, Ty::B1, Ty::B1};
            for (uint8_t k = 0; k < 4; k++)
                if (k < 3 || use.align)
                    lim[k] = lb.put(Op::Extract, kElem[k], {decode}, k);
        } else {
            return false; // no decode where one was due: left for the writer, which refuses it
        }
        const ValueId off = st.off_is_const ? m.c32(st.off_c) : ins.extra[0];
        const uint32_t off_umax = mem::value_umax(m, ins.extra[0], mem::known_bits(m, ins.extra[0])) & ~3u;
        std::vector<ValueId> extra{lim[0], lim[1], lim[2], lim[3], m.c32(off_umax)};
        lb.finish(Op::LowLimitLoad, {base, off, ins.args[0]}, std::move(extra), ins.sub,
                  (st.fact_extent_covers ? kLowLimitHeld : 0) | (st.limit_const ? kLowLimitConst : 0) |
                      ((stride1 || (st.limit_const && st.limit64 <= 0xffffffffull)) ? kLowLimitHiZero : 0) |
                      (st.w0_aligned4 ? kLowLimitAligned : 0) |
                      ((ins.flags & (IF_Glc | IF_Dlc)) ? kLowLimitCoherent : 0) |
                      (is_ro_buf_desc(ins) ? kLowLimitReadOnly : 0));
        return true;
    }

    // A scalar-buffer load read under its descriptor's entry guard (`guard`: the guard, its tier, the alignment):
    // the base, the guard and what the slow way needs of the descriptor are its operands.
    void lower_guarded(LowBuilder& lb, const std::vector<ValueId>& guard) {
        const IrInst ins = lb.src();
        uint32_t off = 0;
        mem::sbuf_guard_load(plan_input(), lb.id(), ins, off);
        lb.finish(Op::LowGuardedLoad, {bases[base_of.at(lb.id())].at[0], guard[0], guard[1]},
                  std::vector<ValueId>{ins.args[1], ins.args[2]}, ins.sub,
                  uint64_t(off) | uint64_t(m.insts[guard[2]].imm) << kLowGuardedAlignShift |
                      (is_ro_buf_desc(ins) ? kLowGuardedReadOnly : 0));
    }

    // An access through a witnessed native binding: a selection (LowIf) on whether it reads the binding the host
    // named. One arm reads or writes the binding's dwords (LowSlotLoad, LowSlotStore); the other is the access
    // as it is lowered where no binding serves it, with what it makes of its descriptor made in that arm; a
    // load is the two arms' LowMerge. Nothing of the way not taken is computed. A buffer access tests more than
    // the witness (LowWitUse: the descriptor's shape against its offsets), and its byte offset is a value both
    // arms read (the offset operand plus the instruction's own); a store stands under its exec (a LowIf with
    // kLowIfExec around all of it, as its writer's guard is). `w`: the LowWitness's elements. A load under an
    // entry guard is refused: the plan guards no descriptor a native binding serves (DescPlan::slot_covered).
    bool lower_witnessed(LowBuilder& lb, const std::array<ValueId, 6>& w) {
        const IrInst ins = lb.src();
        const bool rw = m.insts[m.insts[w[0]].args[0]].imm == uint64_t(native_buf::ViewKind::StorageBufferReadWrite);
        const std::vector<ValueId> none;
        if (ins.op == Op::SBufferLoad) {
            const mem::SbufUse& use = witnessed_sbuf.at(lb.id());
            if (use.guarded)
                return fail(ins, "a scalar-buffer load through a witnessed binding under an entry guard");
            // the first dword's index in the binding, a value ahead of the selection (loads at one offset share it)
            const ValueId first =
                use.st.off_is_const ? m.c32(use.st.off_c >> 2) : lb.put(Op::ILShr, Ty::U32, {ins.extra[0], m.c32(2)});
            lb.put(Op::LowIf, Ty::Void, {w[2]}, 1);
            const ValueId native =
                lb.put(Op::LowSlotLoad, Ty::Tuple, {w[0], w[1], first}, none, ins.sub, rw ? kLowSlotRw : 0, ins.sub);
            lb.put(Op::LowElse, Ty::Void, {});
            lb.begin_detached();
            if (use.direct)
                lower_in_place(lb, use);
            else
                lower_limited(lb, use);
            const ValueId own = lb.end_detached();
            lb.put(Op::LowEndIf, Ty::Void, {});
            lb.finish(Op::LowMerge, {native, own}, ins.sub, 0);
            return true;
        }
        const bool store = ins.op == Op::BufStore;
        const mem::BufStatics st = mem::buf_statics(m, o.buf_meta_facts, ins);
        const Ahead ahead = operands_ahead(lb, ins, st);
        const IrInst& access = ahead.access;
        const ValueId boff = ahead.boff, counted = ahead.counted;
        if (store)
            lb.put(Op::LowIf, Ty::Void, {ins.extra[3]}, 0, kLowIfExec);
        const ValueId test = lb.put(Op::LowWitUse, Ty::Tuple, {boff, ins.extra[2], w[2], w[3]},
                                    std::vector<ValueId>{w[4], w[5]}, ins.sub,
                                    (st.off_align4 ? kLowWitAligned4 : 0) |
                                        (st.bound.so_const ? kLowWitSoConst | uint64_t(st.bound.so_val) << 32 : 0),
                                    3);
        const ValueId use_native = lb.put(Op::Extract, Ty::B1, {test}, 0);
        const ValueId raw = lb.put(Op::Extract, Ty::B1, {test}, 1);
        const ValueId raw_off = lb.put(Op::Extract, Ty::U64, {test}, 2);
        const uint64_t how = kLowSlotRecords | (st.so_zero ? kLowSlotSoZero : 0) | (st.bidx_zero ? kLowSlotIdxZero : 0);
        lb.put(Op::LowIf, Ty::Void, {use_native}, store ? 0 : 1);
        ValueId native = 0;
        if (store) {
            std::vector<ValueId> extra{ins.extra[0], boff, w[3]};
            extra.insert(extra.end(), ins.extra.begin() + 4, ins.extra.begin() + 4 + ins.sub);
            lb.put(Op::LowSlotStore, Ty::Void, {w[0], raw, raw_off}, extra, ins.sub, how | kLowSlotRw, 0);
        } else {
            native = lb.put(Op::LowSlotLoad, Ty::Tuple, {w[0], w[1], raw, raw_off},
                            std::vector<ValueId>{ins.extra[0], boff, w[3], st.exec_always_on ? 0 : ins.extra[3]},
                            ins.sub, how | (rw ? kLowSlotRw : 0), ins.sub);
        }
        lb.put(Op::LowElse, Ty::Void, {});
        lb.begin_detached();
        counted_w2 = counted;
        lower_buf_access(lb, &access);
        counted_w2 = 0;
        const ValueId own = lb.end_detached();
        if (store) {
            lb.put(Op::LowEndIf, Ty::Void, {});
            lb.finish(Op::LowEndIf, {}, 0, 0); // the exec's
        } else {
            lb.put(Op::LowEndIf, Ty::Void, {});
            lb.finish(Op::LowMerge, {native, own}, ins.sub, 0);
        }
        return true;
    }

    bool rewrite() {
        const auto lower = [](LowBuilder& lb, void* state) {
            BufPlan& p = *static_cast<BufPlan*>(state);
            const ValueId id = lb.id();
            if (const auto ahead = p.put_before.find(id); ahead != p.put_before.end())
                for (ValueId v : ahead->second)
                    lb.place(v);
            // The accesses of a block that is not written are left as they are: nothing refuses them.
            if (is_global(lb.src().op) && p.is_written(lb.src().block))
                return p.lower_global(lb);
            if (const auto direct = p.in_place.find(id); direct != p.in_place.end()) {
                p.lower_in_place(lb, direct->second);
                return true;
            }
            // A formatted access, by its way (through a witnessed texel binding too).
            if ((lb.src().op == Op::BufLoadFmt || lb.src().op == Op::BufStoreFmt) && p.fmt_use.count(id))
                return p.lower_fmt(lb);
            // Through a witnessed native binding: its two ways are the arms of a selection.
            if (const auto w = p.witness_of.find(id); w != p.witness_of.end())
                return p.lower_witnessed(lb, *w->second);
            // Served whole by a native binding of its descriptor: the access's operands are that way's.
            if (const auto native = p.native_of.find(id); native != p.native_of.end()) {
                lb.finish_as(native->second.first, native->second.second);
                return true;
            }
            if (lb.src().op == Op::SLoad && p.is_written(lb.src().block) && p.lower_scalar(lb)) {
                if (const auto after = p.put_after.find(id); after != p.put_after.end())
                    for (ValueId v : after->second)
                        lb.place(v);
                return true;
            }
            if ((p.addressed.count(id) || p.under_exec.count(id)) &&
                (lb.src().op == Op::BufLoad || lb.src().op == Op::BufStore || lb.src().op == Op::BufAtomic)) {
                if (lb.src().op == Op::BufAtomic)
                    p.lower_buf_atomic(lb);
                else
                    p.lower_buf_access(lb);
                return true;
            }
            // A uniform block's words in a native shell: nothing of the load is left to decide. (The test shell's
            // reads the heap, and one past the four blocks is the writer's to refuse.)
            if (const IrInst& load = lb.src();
                load.op == Op::UboLoad && !p.m.compute_shell && (load.imm >> 32) <= 3 && p.is_written(load.block)) {
                lb.finish(Op::LowBlockLoad, {load.args[0]}, load.sub, load.imm);
                if (const auto after = p.put_after.find(id); after != p.put_after.end())
                    for (ValueId v : after->second)
                        lb.place(v);
                return true;
            }
            std::vector<ValueId> more = p.guard_operands(lb);
            if (!more.empty() && more[0]) { // read under its descriptor's entry guard: a Low op of its own
                p.lower_guarded(lb, more);
                return true;
            }
            if (const auto lim = p.limited.find(id); lim != p.limited.end() && p.lower_limited(lb, lim->second))
                return true;
            // Nothing lowers it (it is in a block that is not written, or one of the forms emit_mem_op refuses by its
            // reasons): it is left as it is.
            lb.keep();
            if (const auto after = p.put_after.find(id); after != p.put_after.end())
                for (ValueId v : after->second)
                    lb.place(v);
            return true;
        };
        if (!lower_blocks(m, is_access, lower, this))
            return false;
        if (!at_head.empty())
            b.prepend(m.rpo[0], at_head);
        return true;
    }
};

} // namespace

ValueId low_root_word(LowBuilder& b, IrModule& m, const mem::RootWord& rw, std::vector<ValueId>& made) {
    if (rw.kind == mem::RootWord::Const)
        return m.c32(rw.val);
    if (rw.kind == mem::RootWord::RootArg)
        return rw.root_arg;
    made.push_back(b.make(m.rpo[0], IrInst{}, Op::LowRootWord, Ty::U32, {rw.root_arg}, 0,
                          uint64_t(rw.blk) | uint64_t(rw.val) << 8));
    return made.back();
}

bool lower_buf_wanted(const IrModule& m, const LowerOptions& opts) {
    for (const IrBlock& blk : m.blocks)
        for (ValueId id : blk.body)
            if (const IrInst& ins = m.insts[id]; !(ins.flags & IF_Dead) && is_access(ins))
                return true;
    return false;
}

void plan_descriptors(IrModule& m, const LowerOptions& opts) {
    const std::vector<uint32_t> loop_depth =
        opts.cfg ? opts.cfg->loop_depths(m.blocks.size()) : std::vector<uint32_t>(m.blocks.size(), 0);
    m.low_desc_plan = std::make_shared<const mem::DescPlan>(mem::make_desc_plan(desc_plan_input(m, opts, loop_depth)));
}

bool has_promoted_direct_buffer_slots(const IrModule& m, const LowerOptions& opts) {
    if (!opts.auto_cbv_ubo && !opts.auto_buf_ssbo && opts.cbv_ubo_slots.empty() && opts.buf_ssbo_slots.empty())
        return false;
    if (!lower_buf_wanted(m, opts))
        return false;
    const std::vector<uint32_t> loop_depth =
        opts.cfg ? opts.cfg->loop_depths(m.blocks.size()) : std::vector<uint32_t>(m.blocks.size(), 0);
    const mem::DescPlanInput dpi = desc_plan_input(m, opts, loop_depth);
    const std::vector<mem::CbvUboPlan> cbv = mem::plan_cbv_ubo_slots(dpi);
    if (!cbv.empty())
        return true;
    const std::vector<mem::BufSsboPlan> ssbo = mem::plan_buf_ssbo_slots(dpi, cbv);
    return !ssbo.empty();
}

bool lower_buf(IrModule& m, const LowerOptions& opts, Refusal& ref) {
    BufPlan p{m, opts, ref};
    p.written.resize(m.blocks.size());
    for (BlockId blk = 0; blk < m.blocks.size(); blk++)
        p.written[blk] = !m.blocks[blk].dead;
    for (const OutlinedFn& fn : m.outlined)
        for (BlockId blk : fn.blocks)
            p.written[blk] = 1;
    p.loop_depth = opts.cfg ? opts.cfg->loop_depths(m.blocks.size()) : std::vector<uint32_t>(m.blocks.size(), 0);
    IrDom::build(m, p.dom.d);
    p.plan_ro_mem();
    p.plan_witnesses();
    p.plan_guards();
    p.plan_values();
    if (!p.rewrite())
        return false;
    m.low_families |= Low_Buf;
    return true;
}

} // namespace xlat::ir
