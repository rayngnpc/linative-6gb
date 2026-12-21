// See mem_slots.h.
#include "mem_slots.h"

#include <algorithm>

namespace xlat::ir {

namespace {

bool same(const DescriptorSlot& a, const DescriptorSlot& b) {
    return a.table == b.table && a.index == b.index && a.kind == b.kind;
}

// Strip copy / 32-bit bitcast and (when allow_hi16 is set) high-16-bit-only word-1 stride/swizzle modifiers.
ValueId strip_slot_word(const IrModule& ir, ValueId v, bool allow_hi16) {
    for (int n = 0; n < 16 && v && v < ir.insts.size(); n++) {
        const IrInst& x = ir.insts[v];
        if (x.op == Op::Copy) {
            v = x.args[0];
            continue;
        }
        if (x.op == Op::Bitcast && (x.ty == Ty::U32 || x.ty == Ty::F32) && x.args[0] && x.args[0] < ir.insts.size() &&
            (ir.insts[x.args[0]].ty == Ty::U32 || ir.insts[x.args[0]].ty == Ty::F32)) {
            v = x.args[0];
            continue;
        }
        if (!allow_hi16)
            break;
        uint32_t c = 0;
        if (x.op == Op::IOr) {
            if (ir.is_const32(x.args[1], c) && !(c & 0xffffu)) {
                v = x.args[0];
                continue;
            }
            if (ir.is_const32(x.args[0], c) && !(c & 0xffffu)) {
                v = x.args[1];
                continue;
            }
        } else if (x.op == Op::IAnd) {
            if (ir.is_const32(x.args[1], c) && (c & 0xffffu) == 0xffffu) {
                v = x.args[0];
                continue;
            }
            if (ir.is_const32(x.args[0], c) && (c & 0xffffu) == 0xffffu) {
                v = x.args[1];
                continue;
            }
        } else if ((x.op == Op::IBitset0 || x.op == Op::IBitset1) && ir.is_const32(x.args[1], c) && (c & 31u) >= 16u) {
            v = x.args[0];
            continue;
        } else if (x.op == Op::IOr3) {
            uint32_t c1 = 0, c2 = 0;
            if (ir.is_const32(x.args[1], c1) && !(c1 & 0xffffu) && ir.is_const32(x.args[2], c2) && !(c2 & 0xffffu)) {
                v = x.args[0];
                continue;
            }
            if (ir.is_const32(x.args[0], c1) && !(c1 & 0xffffu) && ir.is_const32(x.args[2], c2) && !(c2 & 0xffffu)) {
                v = x.args[1];
                continue;
            }
            if (ir.is_const32(x.args[0], c1) && !(c1 & 0xffffu) && ir.is_const32(x.args[1], c2) && !(c2 & 0xffffu)) {
                v = x.args[2];
                continue;
            }
        }
        break;
    }
    return v;
}

bool fssm_load_is_readonly(const IrModule& ir, uint32_t pc) {
    const auto& dls = ir.static_meta.desc_loads;
    if (dls.empty())
        return false;
    auto it = std::lower_bound(dls.begin(), dls.end(), pc, [](const FssmDescLoad& a, uint32_t p) { return a.pc < p; });
    if (it == dls.end() || it->pc != pc)
        return false;
    // All records at this PC must be SRV (0) or CBV (2) (never UAV=1).
    for (; it != dls.end() && it->pc == pc; ++it)
        if (it->res_class != 0u && it->res_class != 2u)
            return false;
    return true;
}

// `seen`: the Phis on the walk, so a loop's Phi through itself adds nothing.
DescriptorSlot slot_of(const IrModule& ir, ValueId word, std::vector<ValueId>& seen, bool allow_hi16 = false) {
    DescriptorSlot out;
    word = strip_slot_word(ir, word, allow_hi16);
    if (!word || word >= ir.insts.size())
        return out;
    const IrInst& w = ir.insts[word];
    if (w.op == Op::Phi) { // the same slot's word on every incoming edge (a draw's slot does not change in it)
        if (std::find(seen.begin(), seen.end(), word) != seen.end())
            return {-2, 0, SlotKind::unknown}; // this Phi again: its words are already among those compared
        if (seen.size() >= 16)
            return {};
        seen.push_back(word);
        bool any = false;
        for (size_t k = 0; k < w.extra.size(); k += 2) {
            const DescriptorSlot s = slot_of(ir, w.extra[k], seen, allow_hi16);
            if (s.table == -2)
                continue;
            if (s.table < 0 || (any && !same(s, out)))
                return {};
            out = s;
            any = true;
        }
        return any ? out : DescriptorSlot{};
    }
    if (w.op == Op::Select || w.op == Op::LaneSelect) {
        if (std::find(seen.begin(), seen.end(), word) != seen.end())
            return {-2, 0, SlotKind::unknown};
        if (seen.size() >= 16)
            return {};
        seen.push_back(word);
        const DescriptorSlot a = slot_of(ir, w.args[1], seen, allow_hi16);
        const DescriptorSlot b = slot_of(ir, w.args[2], seen, allow_hi16);
        if (a.table == -2)
            return b;
        if (b.table == -2)
            return a;
        return (a.table >= 0 && same(a, b)) ? a : DescriptorSlot{};
    }
    if (w.op != Op::Extract)
        return out;
    const ValueId ld = w.args[0];
    const IrInst& l = ir.as_lifted(ld);
    const auto it = ir.mem_origins.find(ld);
    if (it == ir.mem_origins.end())
        return out;
    const MemOrigin& o = it->second;
    int32_t table = -1;
    uint64_t byte = 0;
    if (l.op == Op::UboLoad && o.kind == 2) { // block arg_idx: 0..2 the first three table arguments, 3 the sampler heap
        if (o.arg_idx >= 3 || o.arg_idx >= ir.rs.tables.size())
            return out;
        table = int32_t(o.arg_idx);
        byte = uint32_t(l.imm);
    } else if (l.op == Op::SLoad && o.kind == 1 && ArgKind(o.arg_cls) == ArgKind::table) { // root dword arg_idx
        for (size_t t = 0; t < ir.rs.tables.size(); t++)
            if (ir.rs.tables[t].dword == o.arg_idx)
                table = int32_t(t);
        uint32_t off = 0;
        if (table < 0 || !ir.is_const32(l.args[2], off)) // the offset must be the constant the origin recorded
            return out;
        byte = off;
    } else {
        return out;
    }
    byte += 4ull * w.sub; // this word of the loaded descriptor
    const RootSig::Table& t = ir.rs.tables[size_t(table)];
    out.table = table;
    out.index = uint32_t(byte / 32);
    out.kind = t.kind(out.index);
    return out;
}

// Under frontend_prov_opt: true iff every leaf of a Phi/Select/LaneSelect/Copy chain for this descriptor word is
// proven read-only — either any SRV/CBV slot in RootSig::tables, or a dynamically-indexed descriptor load from a table
// or resource heap whose FSSM CombinedDescriptorLoadInfo proves SRV or CBV.
bool word_is_readonly_desc(const IrModule& ir, ValueId word, bool allow_hi16, std::vector<ValueId>& seen) {
    word = strip_slot_word(ir, word, allow_hi16);
    if (!word || word >= ir.insts.size())
        return false;
    const IrInst& w = ir.insts[word];
    if (w.op == Op::Phi) {
        if (std::find(seen.begin(), seen.end(), word) != seen.end())
            return true;
        if (seen.size() >= 16)
            return false;
        seen.push_back(word);
        bool any = false;
        for (size_t k = 0; k < w.extra.size(); k += 2) {
            if (!word_is_readonly_desc(ir, w.extra[k], allow_hi16, seen))
                return false;
            any = true;
        }
        return any;
    }
    if (w.op == Op::Select || w.op == Op::LaneSelect) {
        if (std::find(seen.begin(), seen.end(), word) != seen.end())
            return true;
        if (seen.size() >= 16)
            return false;
        seen.push_back(word);
        return word_is_readonly_desc(ir, w.args[1], allow_hi16, seen) &&
               word_is_readonly_desc(ir, w.args[2], allow_hi16, seen);
    }
    if (w.op != Op::Extract)
        return false;
    const ValueId ld = w.args[0];
    const IrInst& l = ir.as_lifted(ld);
    const auto it = ir.mem_origins.find(ld);
    if (it == ir.mem_origins.end())
        return false;
    const MemOrigin& o = it->second;
    if (l.op == Op::UboLoad && o.kind == 2) {
        if (o.arg_idx >= 3 || o.arg_idx >= ir.rs.tables.size())
            return false;
        const uint64_t byte = uint32_t(l.imm) + 4ull * w.sub;
        const SlotKind k = ir.rs.tables[o.arg_idx].kind(uint32_t(byte / 32));
        return k == SlotKind::srv || k == SlotKind::cbv;
    }
    if (l.op == Op::SLoad && o.kind == 1) {
        const ArgKind ak = ArgKind(o.arg_cls);
        if (ak == ArgKind::table) {
            int32_t table = -1;
            for (size_t t = 0; t < ir.rs.tables.size(); t++)
                if (ir.rs.tables[t].dword == o.arg_idx)
                    table = int32_t(t);
            uint32_t off = 0;
            if (table >= 0 && ir.is_const32(l.args[2], off)) {
                const uint64_t byte = uint64_t(off) + 4ull * w.sub;
                const SlotKind k = ir.rs.tables[size_t(table)].kind(uint32_t(byte / 32));
                if (k == SlotKind::srv || k == SlotKind::cbv)
                    return true;
            }
            return fssm_load_is_readonly(ir, l.orig_pc);
        }
        if (ak == ArgKind::res_heap)
            return fssm_load_is_readonly(ir, l.orig_pc);
    }
    return false;
}

// Through copies.
ValueId plain(const IrModule& ir, ValueId v) {
    for (int n = 0; n < 16 && v && ir.insts[v].op == Op::Copy; n++)
        v = ir.insts[v].args[0];
    return v;
}

// Root dword `d` itself, launched as the root argument of kind `k`.
bool root_dword(const IrModule& ir, ValueId v, ArgKind k, uint32_t& d) {
    const IrInst& x = ir.insts[plain(ir, v)];
    if (x.op != Op::Entry || entry_kind(x.imm) != EntryKind::RootArg || ArgKind((x.imm >> 24) & 0xff) != k)
        return false;
    d = uint32_t(x.imm >> 8) & 0xffffu;
    return true;
}

} // namespace

int32_t root_view_of(const IrModule& ir, const ValueId w[4]) {
    uint32_t lo = 0, hi = 0;
    if (!root_dword(ir, w[0], ArgKind::view_lo, lo))
        return -1;
    // word 1: the view's high dword, with at most bits 16 and up set over it (stride, swizzle: not the base's 47:32)
    const IrInst& x = ir.insts[plain(ir, w[1])];
    uint32_t c = 0;
    bool ok = root_dword(ir, w[1], ArgKind::view_hi, hi);
    if (!ok && x.op == Op::IOr)
        for (int k = 0; k < 2 && !ok; k++)
            ok = root_dword(ir, x.args[k], ArgKind::view_hi, hi) && ir.is_const32(x.args[1 - k], c) && !(c & 0xffffu);
    if (!ok && x.op == Op::IBitset1)
        ok = root_dword(ir, x.args[0], ArgKind::view_hi, hi) && ir.is_const32(x.args[1], c) && (c & 31) >= 16;
    if (!ok || hi != lo + 1)
        return -1;
    for (size_t v = 0; v < ir.rs.views.size(); v++)
        if (ir.rs.views[v].dword == lo)
            return int32_t(v);
    return -1;
}

DescriptorSlot descriptor_slot(const IrModule& ir, ValueId word) {
    if (!(ir.passes_run & Pass_Origins))
        return {};
    std::vector<ValueId> seen;
    const DescriptorSlot s = slot_of(ir, word, seen);
    return s.table < 0 ? DescriptorSlot{} : s;
}

bool load_reads_readonly_slot(const IrModule& ir, ValueId load) {
    if (!load || load >= ir.insts.size())
        return false;
    const IrInst& l = ir.insts[load];
    if (l.op == Op::BufLoad || l.op == Op::BufLoadFmt || l.op == Op::SBufferLoad) {
        const int32_t v = root_view_of(ir, l.args); // read from the launch's own dwords: no origin needed
        if (v >= 0)
            return !ir.rs.views[size_t(v)].uav;
    }
    if (l.op == Op::UboLoad || l.op == Op::ImgGetResinfo)
        return true;
    if (!(ir.passes_run & Pass_Origins))
        return false;
    if (l.op == Op::SLoad) {
        if (l.flags & (IF_Glc | IF_Dlc))
            return false;
        const auto it = ir.mem_origins.find(load);
        if (it == ir.mem_origins.end())
            return false;
        const MemOrigin& o = it->second;
        if (o.kind == 2)
            return true;
        if (o.kind == 1) {
            const ArgKind ak = ArgKind(o.arg_cls);
            return ak == ArgKind::table || ak == ArgKind::res_heap || ak == ArgKind::smp_heap;
        }
        return false;
    }
    auto check_words = [&](const ValueId* ws, size_t nw, bool vsharp_hi16) -> bool {
        if (nw == 0)
            return false;
        for (size_t k = 0; k < nw; k++) {
            uint32_t c = 0;
            if (vsharp_hi16 && k >= 2 && ir.is_const32(ws[k], c))
                continue;
            std::vector<ValueId> seen;
            if (!word_is_readonly_desc(ir, ws[k], vsharp_hi16 && k == 1, seen))
                return false;
        }
        return true;
    };
    switch (l.op) {
    case Op::BufLoad:
    case Op::BufLoadFmt:
        return check_words(l.args, 4, true);
    case Op::SBufferLoad:
        return !(l.flags & (IF_Glc | IF_Dlc)) && check_words(l.args, 3, true);
    case Op::ImgLoad:
    case Op::ImgSample:
    case Op::BvhIntersect: {
        const uint32_t na = img_meta_naddr(l.imm), nr = img_meta_nrsrc(l.imm);
        if (na + nr > l.extra.size())
            return false;
        return check_words(l.extra.data() + na, nr, false);
    }
    default:
        return false;
    }
}

} // namespace xlat::ir
