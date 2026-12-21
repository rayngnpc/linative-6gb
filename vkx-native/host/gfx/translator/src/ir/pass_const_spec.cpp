// Unconditional runtime ubershader constant / known-bits specialization (Phase 2.2).
//
// Applies caller-guaranteed `UserDataConstFact` (root-constant dwords P[k], ArgKind::constant only) and
// `CBufferConstFact` (direct-root read-only uniform constant-offset SBufferLoad dwords in any live block):
//   - Full 32-bit facts (`known_mask == ~0u`): replace all uses of the RootArg or Extract(SBufferLoad) directly with
//     `Op::Const32(known_value)` so subsequent passes (fold, CFG pruning, DCE, origins, lockstep, regions, outline)
//     completely eliminate dead branches, dead descriptor/memory/image ops, and dead VGPR live ranges.
//   - Partial known-bits facts (`known_mask != ~0u`): attach `KnownBits32{known_mask & ~known_value, known_mask &
//     known_value}` to `IrModule::specialized_known_bits[id]` so `pass_fold` folds single-bit feature tests, bitfield
//     extracts, shifts, masks, and signed/unsigned comparisons without needing all 32 bits to be constant.
//
// Idempotent: a second run with the same facts makes zero changes and returns false.
#include "pass.h"
#include "spv_mem_impl.h"

#include <algorithm>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir {

namespace {

constexpr uint32_t kMaxUserConstRootDword = 64u;

bool is_live(const IrModule& m, ValueId id) {
    return id && id < m.insts.size() && !(m.insts[id].flags & IF_Dead);
}

ValueId strip_copy_bitcast(const IrModule& m, ValueId v) {
    for (int d = 0; d < 16 && v && v < m.insts.size(); d++) {
        const IrInst& ins = m.insts[v];
        if (ins.op == Op::Copy ||
            (ins.op == Op::Bitcast && (ins.ty == Ty::U32 || ins.ty == Ty::F32) && ins.args[0] < m.insts.size() &&
             (m.insts[ins.args[0]].ty == Ty::U32 || m.insts[ins.args[0]].ty == Ty::F32))) {
            v = ins.args[0];
            continue;
        }
        break;
    }
    return v;
}

// Extracts direct-root table word provenance for `v`: works both post-`find_origins` (via `UboLoad` /
// `mem::extract_root_word`) and pre-`find_origins` or when `table_blocks == false` (via raw `SLoad` from a
// `RootArg(ArgKind::table)` base with `hi == 0` and constant offset).
bool extract_direct_table_word(const IrModule& m, ValueId v, uint8_t& out_table, uint16_t& out_root_dword,
                               uint32_t& out_byte_off) {
    const mem::RootWord rw = mem::extract_root_word(m, v);
    if (rw.kind == mem::RootWord::Ubo && rw.root_arg && rw.blk < 3u && rw.val <= 0xfffcu) {
        const IrInst& ra = m.insts[rw.root_arg];
        if (ra.op == Op::Entry && entry_kind(ra.imm) == EntryKind::RootArg) {
            out_table = uint8_t(rw.blk);
            out_root_dword = uint16_t(entry_index(ra.imm));
            out_byte_off = rw.val;
            return true;
        }
    }
    const ValueId sv = strip_copy_bitcast(m, v);
    if (!sv || sv >= m.insts.size())
        return false;
    const IrInst& ex = m.insts[sv];
    if (ex.op != Op::Extract || !ex.args[0] || ex.args[0] >= m.insts.size())
        return false;
    const IrInst& ld = m.insts[ex.args[0]];
    if (ld.op != Op::SLoad || (ld.flags & (IF_Glc | IF_Dlc)))
        return false;
    uint32_t hi = 0, off = 0;
    if (!m.is_const32(strip_copy_bitcast(m, ld.args[1]), hi) || hi != 0u)
        return false;
    if (!m.is_const32(strip_copy_bitcast(m, ld.args[2]), off))
        return false;
    const ValueId base = strip_copy_bitcast(m, ld.args[0]);
    if (!base || base >= m.insts.size())
        return false;
    const IrInst& ra = m.insts[base];
    if (ra.op != Op::Entry || entry_kind(ra.imm) != EntryKind::RootArg ||
        ArgKind(entry_arg_kind(ra.imm)) != ArgKind::table)
        return false;
    const uint32_t rd = entry_index(ra.imm);
    uint32_t tbl_ord = 0;
    for (uint32_t k = 0; k < rd && k < m.rs.dwords.size(); k++)
        if (m.rs.dwords[k] == ArgKind::table)
            tbl_ord++;
    if (tbl_ord >= 3u)
        return false;
    const uint64_t word_off = uint64_t(off) + 4ull * uint64_t(ex.sub);
    if (word_off > 0xfffcu)
        return false;
    out_table = uint8_t(tbl_ord);
    out_root_dword = uint16_t(rd);
    out_byte_off = uint32_t(word_off);
    return true;
}

bool direct_root_vsharp_spec(const IrModule& m, const IrInst& ld, uint8_t& out_table, uint16_t& out_desc_off,
                             uint16_t& out_root_dword) {
    uint8_t tbl[4] = {};
    uint16_t rd[4] = {};
    uint32_t off[4] = {};
    for (int k = 0; k < 4; k++) {
        if (!extract_direct_table_word(m, ld.args[k], tbl[k], rd[k], off[k]))
            return false;
    }
    if (off[0] > 0xfff0u || (off[0] & 3u) != 0u)
        return false;
    for (uint32_t k = 1; k < 4; k++) {
        if (tbl[k] != tbl[0] || rd[k] != rd[0] || off[k] != off[0] + 4u * k)
            return false;
    }
    out_table = tbl[0];
    out_desc_off = uint16_t(off[0]);
    out_root_dword = rd[0];
    return true;
}

// Commutative, associative, conflict-safe known-bits merge:
// Any bit claimed as both 0 and 1 across conflicting inputs is dropped to unknown (sound meet).
KnownBits32 merge_known_bits_safe(KnownBits32 a, KnownBits32 b) {
    const uint32_t conflict = (a.zero & b.one) | (a.one & b.zero);
    return {(a.zero | b.zero) & ~conflict, (a.one | b.one) & ~conflict};
}

bool record_known_bits(IrModule& m, ValueId id, KnownBits32 kb) {
    if (kb.conflict() || (kb.zero == 0u && kb.one == 0u))
        return false;
    auto it = m.specialized_known_bits.find(id);
    if (it == m.specialized_known_bits.end()) {
        m.specialized_known_bits.emplace(id, kb);
        return true;
    }
    const KnownBits32 merged = merge_known_bits_safe(it->second, kb);
    if (merged == it->second)
        return false;
    if (merged.zero == 0u && merged.one == 0u)
        m.specialized_known_bits.erase(it);
    else
        it->second = merged;
    return true;
}

bool rewrite_uses(IrModule& m, const std::vector<ValueId>& rep) {
    bool any_rewritten = false;
    auto fix = [&](ValueId& v) {
        if (v && v < rep.size() && rep[v] && rep[v] != v) {
            v = rep[v];
            any_rewritten = true;
        }
    };
    auto fix_inst = [&](ValueId id) {
        IrInst& ins = m.insts[id];
        if (ins.op == Op::Phi) {
            for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                fix(ins.extra[k]);
            return;
        }
        for (ValueId& a : ins.args)
            fix(a);
        for (ValueId& a : ins.extra)
            fix(a);
    };
    for (BlockId b : m.rpo) {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            continue;
        const IrBlock& B = m.blocks[b];
        for (ValueId id : B.phis)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        for (ValueId id : B.body)
            if (!(m.insts[id].flags & IF_Dead))
                fix_inst(id);
        if (B.term && !(m.insts[B.term].flags & IF_Dead))
            fix_inst(B.term);
    }
    for (ShellReturnState& sr : m.shell_returns) {
        fix(sr.exec);
        fix(sr.scc);
        for (auto& [r, v] : sr.regs)
            fix(v);
    }
    for (LockstepRegion& r : m.regions)
        fix(r.live_var);
    for (OutlinedFn& fn : m.outlined)
        for (ValueId& rv : fn.ret_vals)
            fix(rv);
    return any_rewritten;
}

} // namespace

std::vector<UserDataConstFact> canonicalize_user_data_consts(std::span<const UserDataConstFact> in) {
    std::vector<UserDataConstFact> tmp;
    tmp.reserve(in.size());
    for (const UserDataConstFact& f : in) {
        if (f.known_mask == 0u || f.root_dword >= kMaxUserConstRootDword)
            continue;
        tmp.push_back({f.root_dword, f.known_mask, f.known_value & f.known_mask});
    }
    if (tmp.empty())
        return tmp;
    std::sort(tmp.begin(), tmp.end(), [](const UserDataConstFact& a, const UserDataConstFact& b) {
        return std::tie(a.root_dword, a.known_mask, a.known_value) <
               std::tie(b.root_dword, b.known_mask, b.known_value);
    });
    std::vector<UserDataConstFact> out;
    out.reserve(tmp.size());
    size_t i = 0;
    while (i < tmp.size()) {
        const uint32_t rd = tmp[i].root_dword;
        uint32_t seen = 0u, val = 0u, conflict = 0u;
        while (i < tmp.size() && tmp[i].root_dword == rd) {
            const uint32_t m = tmp[i].known_mask;
            const uint32_t v = tmp[i].known_value & m;
            conflict |= (seen & m) & (val ^ v);
            val |= v;
            seen |= m;
            i++;
        }
        const uint32_t eff_mask = seen & ~conflict;
        if (eff_mask != 0u)
            out.push_back({rd, eff_mask, val & eff_mask});
    }
    return out;
}

std::vector<CBufferConstFact> canonicalize_cbuffer_consts(std::span<const CBufferConstFact> in) {
    std::vector<CBufferConstFact> tmp;
    tmp.reserve(in.size());
    for (const CBufferConstFact& f : in) {
        if (f.known_mask == 0u || f.root_table >= 3u || (f.desc_byte_offset & 3u) != 0u ||
            uint32_t(f.desc_byte_offset) + 16u > 0x10000u || (f.word_byte_offset & 3u) != 0u)
            continue;
        CBufferConstFact clean{};
        clean.root_table = f.root_table;
        clean.desc_byte_offset = f.desc_byte_offset;
        clean.root_dword = f.root_dword;
        clean.word_byte_offset = f.word_byte_offset;
        clean.known_mask = f.known_mask;
        clean.known_value = f.known_value & f.known_mask;
        tmp.push_back(clean);
    }
    if (tmp.empty())
        return tmp;
    auto key = [](const CBufferConstFact& f) {
        return std::tie(f.root_table, f.desc_byte_offset, f.root_dword, f.word_byte_offset);
    };
    std::sort(tmp.begin(), tmp.end(), [&](const CBufferConstFact& a, const CBufferConstFact& b) {
        return std::tie(a.root_table, a.desc_byte_offset, a.root_dword, a.word_byte_offset, a.known_mask,
                        a.known_value) < std::tie(b.root_table, b.desc_byte_offset, b.root_dword, b.word_byte_offset,
                                                  b.known_mask, b.known_value);
    });
    std::vector<CBufferConstFact> out;
    out.reserve(tmp.size());
    size_t i = 0;
    while (i < tmp.size()) {
        const auto k0 = key(tmp[i]);
        const CBufferConstFact base = tmp[i];
        uint32_t seen = 0u, val = 0u, conflict = 0u;
        while (i < tmp.size() && key(tmp[i]) == k0) {
            const uint32_t m = tmp[i].known_mask;
            const uint32_t v = tmp[i].known_value & m;
            conflict |= (seen & m) & (val ^ v);
            val |= v;
            seen |= m;
            i++;
        }
        const uint32_t eff_mask = seen & ~conflict;
        if (eff_mask != 0u) {
            CBufferConstFact merged{};
            merged.root_table = base.root_table;
            merged.desc_byte_offset = base.desc_byte_offset;
            merged.root_dword = base.root_dword;
            merged.word_byte_offset = base.word_byte_offset;
            merged.known_mask = eff_mask;
            merged.known_value = val & eff_mask;
            out.push_back(merged);
        }
    }
    return out;
}

bool pass_const_spec(IrModule& m, const PassOptions& opts, PassStats* st) {
    if (m.compute_shell || (opts.user_data_consts.empty() && opts.cbuffer_consts.empty()))
        return false;

    const std::vector<UserDataConstFact> user_facts = canonicalize_user_data_consts(opts.user_data_consts);
    const std::vector<CBufferConstFact> cbv_facts = canonicalize_cbuffer_consts(opts.cbuffer_consts);
    if (user_facts.empty() && cbv_facts.empty())
        return false;

    std::vector<ValueId> rep(m.insts.size(), 0);
    std::vector<ValueId> dead_extracts;
    std::vector<ValueId> touched_sbufs;
    bool kb_changed = false;
    uint32_t user_applied = 0u;
    uint32_t cbv_applied = 0u;

    // 1. UserData (root-constant) specialization: only ArgKind::constant root arguments are eligible.
    if (!user_facts.empty()) {
        auto try_root_arg = [&](ValueId v) {
            if (!is_live(m, v))
                return;
            const IrInst& ins = m.insts[v];
            if (ins.op != Op::Entry || ins.ty != Ty::U32 || entry_kind(ins.imm) != EntryKind::RootArg ||
                ArgKind(entry_arg_kind(ins.imm)) != ArgKind::constant)
                return;
            const uint32_t rd = entry_index(ins.imm);
            for (const UserDataConstFact& f : user_facts) {
                if (f.root_dword != rd)
                    continue;
                if (f.known_mask == ~0u) {
                    const ValueId c = m.c32(f.known_value);
                    if (rep.size() < m.insts.size())
                        rep.resize(m.insts.size(), 0);
                    rep[v] = c;
                } else {
                    const KnownBits32 kb{f.known_mask & ~f.known_value, f.known_mask & f.known_value};
                    if (record_known_bits(m, v, kb)) {
                        kb_changed = true;
                        user_applied++;
                    }
                }
                break;
            }
        };
        if (!m.v_root_args.empty()) {
            for (ValueId v : m.v_root_args)
                try_root_arg(v);
        } else {
            for (ValueId v : m.entry_values)
                try_root_arg(v);
        }
    }

    // 2. Direct-root CBV / read-only constant-buffer dword specialization across ALL live blocks.
    if (!cbv_facts.empty()) {
        struct SbufInfo {
            uint8_t table = 0;
            uint16_t desc_off = 0;
            uint16_t root_dword = 0;
            uint32_t base_off = 0;
        };
        std::unordered_map<ValueId, SbufInfo> matched_loads;
        for (BlockId b : m.rpo) {
            if (b >= m.blocks.size() || m.blocks[b].dead)
                continue;
            for (ValueId id : m.blocks[b].body) {
                if (!is_live(m, id))
                    continue;
                const IrInst& ld = m.insts[id];
                if (ld.op != Op::SBufferLoad || (ld.flags & (IF_Glc | IF_Dlc)) || ld.extra.empty())
                    continue;
                if ((m.passes_run & Pass_Uniformity) && ld.scope < Scope::Workgroup)
                    continue;
                uint32_t off = 0;
                if (!m.is_const32(strip_copy_bitcast(m, ld.extra[0]), off))
                    continue;
                uint8_t table = 0;
                uint16_t desc_off = 0, rd = 0;
                if (!direct_root_vsharp_spec(m, ld, table, desc_off, rd))
                    continue;
                matched_loads.emplace(id, SbufInfo{table, desc_off, rd, off});
            }
        }
        if (!matched_loads.empty()) {
            for (BlockId b : m.rpo) {
                if (b >= m.blocks.size() || m.blocks[b].dead)
                    continue;
                for (ValueId id : m.blocks[b].body) {
                    if (!is_live(m, id))
                        continue;
                    const IrInst& ex = m.insts[id];
                    if (ex.op != Op::Extract || ex.ty != Ty::U32)
                        continue;
                    const auto it = matched_loads.find(ex.args[0]);
                    if (it == matched_loads.end())
                        continue;
                    const SbufInfo& info = it->second;
                    const uint64_t woff64 = uint64_t(info.base_off) + 4ull * uint64_t(ex.sub);
                    if (woff64 > 0xffffffffull)
                        continue;
                    const uint32_t woff = uint32_t(woff64);
                    uint32_t seen = 0u, val = 0u, conflict = 0u;
                    for (const CBufferConstFact& f : cbv_facts) {
                        if (f.root_table == info.table && f.desc_byte_offset == info.desc_off &&
                            f.word_byte_offset == woff &&
                            (f.root_dword == CBufferConstFact::kAnyRootDword || f.root_dword == info.root_dword)) {
                            const uint32_t fm = f.known_mask;
                            const uint32_t fv = f.known_value & fm;
                            conflict |= (seen & fm) & (val ^ fv);
                            val |= fv;
                            seen |= fm;
                        }
                    }
                    const uint32_t eff_mask = seen & ~conflict;
                    if (eff_mask == 0u)
                        continue;
                    const uint32_t eff_val = val & eff_mask;
                    if (eff_mask == ~0u) {
                        const ValueId c = m.c32(eff_val);
                        if (rep.size() < m.insts.size())
                            rep.resize(m.insts.size(), 0);
                        rep[id] = c;
                        dead_extracts.push_back(id);
                        touched_sbufs.push_back(ex.args[0]);
                        cbv_applied++;
                    } else {
                        const KnownBits32 kb{eff_mask & ~eff_val, eff_mask & eff_val};
                        if (record_known_bits(m, id, kb)) {
                            kb_changed = true;
                            cbv_applied++;
                        }
                    }
                }
            }
        }
    }

    const bool rewrote = rewrite_uses(m, rep);
    if (rewrote) {
        // Count full-constant UserData replacements that actually rewrote at least one live use.
        for (ValueId v : m.v_root_args)
            if (v < rep.size() && rep[v])
                user_applied++;
    }
    for (ValueId id : dead_extracts)
        m.insts[id].flags |= IF_Dead;

    // If every Extract of a specialized read-only SBufferLoad became dead, eliminate the unused SBufferLoad itself.
    if (!touched_sbufs.empty()) {
        std::sort(touched_sbufs.begin(), touched_sbufs.end());
        touched_sbufs.erase(std::unique(touched_sbufs.begin(), touched_sbufs.end()), touched_sbufs.end());
        std::vector<uint8_t> has_live_use(m.insts.size(), 0);
        auto mark = [&](ValueId v) {
            if (v && v < has_live_use.size())
                has_live_use[v] = 1;
        };
        for (BlockId b : m.rpo) {
            if (b >= m.blocks.size() || m.blocks[b].dead)
                continue;
            const IrBlock& B = m.blocks[b];
            for (ValueId id : B.phis)
                if (!(m.insts[id].flags & IF_Dead))
                    for (size_t k = 0; k + 1 < m.insts[id].extra.size(); k += 2)
                        mark(m.insts[id].extra[k]);
            for (ValueId id : B.body)
                if (!(m.insts[id].flags & IF_Dead)) {
                    for (ValueId a : m.insts[id].args)
                        mark(a);
                    for (ValueId a : m.insts[id].extra)
                        mark(a);
                }
            if (B.term && !(m.insts[B.term].flags & IF_Dead))
                for (ValueId a : m.insts[B.term].args)
                    mark(a);
        }
        for (ValueId ld : touched_sbufs)
            if (is_live(m, ld) && !has_live_use[ld])
                m.insts[ld].flags |= IF_Dead;
    }

    if (st) {
        st->const_spec_user_applied += user_applied;
        st->const_spec_cbv_applied += cbv_applied;
    }
    return rewrote || kb_changed || !dead_extracts.empty();
}

} // namespace xlat::ir
