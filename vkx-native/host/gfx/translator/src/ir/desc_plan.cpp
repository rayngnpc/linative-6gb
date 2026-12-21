// The descriptor plan (desc_plan.h).
#include "desc_plan.h"

#include "image_kinds.h"
#include "ir_dom.h"

#include <algorithm>
#include <bit>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace xlat::ir {
// spv_emit.h's (spv_wave_helpers.cpp), asked of the IR alone: an exec that is the pixel launch's, set in every lane.
bool is_native_pixel_wqm_entry_b1(const IrModule& ir, ValueId v);
} // namespace xlat::ir

namespace xlat::ir::mem {

std::string sbuf_root_key(const IrModule& ir, const IrInst& ins) {
    const RootWord rw0 = extract_root_word(ir, ins.args[0]);
    const RootWord rw1 = extract_root_word(ir, ins.args[1]);
    const RootWord rw2 = extract_root_word(ir, ins.args[2]);
    if (rw0.kind == RootWord::None || rw1.kind == RootWord::None || rw2.kind == RootWord::None)
        return {};
    return root_word_key(rw0) + "|" + root_word_key(rw1) + "|" + root_word_key(rw2);
}

bool sbuf_guard_load(const DescPlanInput& in, ValueId id, const IrInst& ins, uint32_t& off) {
    const IrModule& ir = in.ir;
    if (ins.op != Op::SBufferLoad || ins.sub < 2 || (ins.flags & (IF_Glc | IF_Dlc)) ||
        !mem_op_is_direct_host(ir, in.direct_addresses, ins))
        return false;
    uint32_t off_raw = 0;
    if (!ir.is_const32(ins.extra[0], off_raw))
        return false;
    off = off_raw & ~3u;
    const uint64_t end64 = uint64_t(off) + 4u * uint32_t(ins.sub);
    if (end64 > 0xffffffffull)
        return false;
    if (!in.facts.empty()) {
        const ResolvedBufMeta bm = resolve_buf_meta(ir, in.facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3]);
        if (bm.has_scalar_extent && bm.scalar_extent_min >= end64 && bm.has_base_align && bm.base_align >= 4u)
            return false;
    }
    return true;
}

std::vector<SbufGuard> plan_sbuf_guards(const DescPlanInput& in,
                                        const std::function<bool(const std::string&)>& slot_covered) {
    const IrModule& ir = in.ir;
    if (ir.compute_shell || !ir.outlined.empty() || ir.rpo.empty() || !(ir.passes_run & Pass_Origins))
        return {};
    std::unordered_map<std::string, size_t> index;
    std::vector<SbufGuard> groups;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        const bool bloop = b < in.loop_depth.size() && in.loop_depth[b] > 0;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            uint32_t off_c = 0;
            if ((ins.flags & IF_Dead) || !sbuf_guard_load(in, id, ins, off_c))
                continue;
            const RootWord rw0 = extract_root_word(ir, ins.args[0]);
            const RootWord rw1 = extract_root_word(ir, ins.args[1]);
            const RootWord rw2 = extract_root_word(ir, ins.args[2]);
            if (!in.readable(rw0) || !in.readable(rw1) || !in.readable(rw2))
                continue;
            if (rw0.kind == RootWord::Const && rw1.kind == RootWord::Const && rw2.kind == RootWord::Const)
                continue;
            const std::string key = root_word_key(rw0) + "|" + root_word_key(rw1) + "|" + root_word_key(rw2);
            if (slot_covered(key))
                continue;
            auto [it, inserted] = index.emplace(key, groups.size());
            if (inserted) {
                SbufGuard g;
                g.key = key;
                g.rw0 = rw0, g.rw1 = rw1, g.rw2 = rw2;
                groups.push_back(std::move(g));
            }
            SbufGuard& g = groups[it->second];
            g.max_end = std::max(g.max_end, uint64_t(off_c) + 4u * uint32_t(ins.sub));
            // The alignment the guard tests is what the loads at aligned offsets need. A load's inner pair
            // (Input::aligned_wide_loads) is taken where the guard holds 8 for another load.
            if (ins.sub >= 4 && (off_c & 15u) == 0)
                g.align = 16;
            else if ((off_c & 7u) == 0)
                g.align = std::max(g.align, 8u);
            g.loads++;
            g.in_loop |= bloop;
        }
    }
    // A guard pays for a descriptor read twice or in a loop; and not on the giant multi-descriptor shaders.
    std::vector<SbufGuard> guards;
    uint32_t loads = 0;
    for (SbufGuard& g : groups)
        if (g.loads >= 2 || g.in_loop) {
            loads += g.loads;
            guards.push_back(std::move(g));
        }
    if (guards.size() > 8 || loads > 64) {
        // Keep the top-4 hottest descriptors (prioritizing loop descriptors, then highest load count) so giant
        // multi-descriptor shaders get aligned wide LDG.E.128/64 on their dominant constant buffers without exceeding
        // the 4-guard unpacked predicate threshold (avoiding bitmask-word LDS/LDL spills on SM120).
        std::stable_sort(guards.begin(), guards.end(), [](const SbufGuard& a, const SbufGuard& b) {
            if (a.in_loop != b.in_loop)
                return a.in_loop > b.in_loop;
            if (a.loads != b.loads)
                return a.loads > b.loads;
            return a.key < b.key;
        });
        if (guards.size() > 4)
            guards.resize(4);
    }
    for (SbufGuard& g : guards) {
        uint16_t dw1 = RootBufferMetaFact::kAnyRootDword;
        if (!in.facts.empty() && extract_unique_root_dword_u16(ir, g.rw1, dw1) && g.rw1.val >= 4u &&
            ((g.rw1.val - 4u) & 3u) == 0u && g.rw1.val - 4u + 16u <= 0x10000u &&
            buf_slot_has_unique_root_dword_origin(ir, uint8_t(g.rw1.blk), uint16_t(g.rw1.val), dw1)) {
            const RootBufferMetaFact f = lookup_root_buffer_meta(in.facts, uint8_t(g.rw1.blk), g.rw1.val - 4u, dw1);
            if (f.field_mask & kBufMetaStride) {
                g.fact_stride = true;
                g.eff_stride = f.stride ? uint32_t(f.stride) : 1u;
            }
        }
    }
    return guards;
}

// --- Native buffer bindings (the slot planners) -----------------------------------------------------------------

bool extract_direct_sbuf_slot(const IrModule& ir, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, uint8_t& table,
                              uint16_t& byte_off, uint16_t& root_dw, std::string& s3key) {
    const RootWord rw0 = extract_root_word(ir, w0_ir);
    const RootWord rw1 = extract_root_word(ir, w1_ir);
    const RootWord rw2 = extract_root_word(ir, w2_ir);
    if (rw0.kind != RootWord::Ubo || rw1.kind != RootWord::Ubo || rw2.kind != RootWord::Ubo)
        return false;
    if (rw0.blk >= 3 || rw1.blk != rw0.blk || rw2.blk != rw0.blk)
        return false;
    if (!rw0.root_arg || rw1.root_arg != rw0.root_arg || rw2.root_arg != rw0.root_arg)
        return false;
    if ((rw0.val & 15u) != 0 || rw0.val + 16u > 0x10000u || rw1.val != rw0.val + 4u || rw2.val != rw0.val + 8u)
        return false;
    uint16_t dw = CbvUboFact::kAnyRootDword;
    if (!extract_unique_root_dword_u16(ir, rw0, dw))
        return false;
    if (!buf_slot_has_unique_root_dword_origin(ir, uint8_t(rw0.blk), uint16_t(rw0.val), dw))
        return false;
    table = uint8_t(rw0.blk);
    byte_off = uint16_t(rw0.val);
    root_dw = dw;
    s3key = root_word_key(rw0) + "|" + root_word_key(rw1) + "|" + root_word_key(rw2);
    return true;
}

bool extract_direct_buf4_slot(const IrModule& ir, ValueId w0_ir, ValueId w1_ir, ValueId w2_ir, ValueId w3_ir,
                              uint8_t& table, uint16_t& byte_off, uint16_t& root_dw, std::string& s3key) {
    if (!extract_direct_sbuf_slot(ir, w0_ir, w1_ir, w2_ir, table, byte_off, root_dw, s3key))
        return false;
    const RootWord rw0 = extract_root_word(ir, w0_ir);
    const RootWord rw3 = extract_root_word(ir, w3_ir);
    return rw3.kind == RootWord::Ubo && rw3.blk == rw0.blk && rw3.root_arg == rw0.root_arg && rw3.val == rw0.val + 12u;
}

bool extract_direct_vsharp_slot(const IrModule& ir, const std::function<bool(const RootWord&)>& readable,
                                const ValueId w_ir[4], DirectVsharpSlot& out) {
    for (int k = 0; k < 4; k++) {
        out.rw[k] = extract_root_word(ir, w_ir[k]);
        if (out.rw[k].kind != RootWord::Ubo || out.rw[k].blk >= 3 || !out.rw[k].root_arg)
            return false;
        if (!readable(out.rw[k]))
            return false;
    }
    const uint32_t blk = out.rw[0].blk;
    const ValueId rarg = out.rw[0].root_arg;
    const uint32_t base_off = out.rw[0].val;
    if ((base_off & 31u) != 0)
        return false;
    for (int k = 1; k < 4; k++) {
        if (out.rw[k].blk != blk || out.rw[k].root_arg != rarg || out.rw[k].val != base_off + 4u * uint32_t(k))
            return false;
    }
    out.table_slot = uint8_t(blk);
    out.byte_offset = base_off;
    out.key = std::to_string(blk) + ":" + std::to_string(rarg) + ":" + std::to_string(base_off);
    return true;
}

std::vector<CbvUboPlan> plan_cbv_ubo_slots(const DescPlanInput& in) {
    std::vector<CbvUboPlan> out;
    const IrModule& ir = in.ir;
    const bool explicit_mode = !in.cbv_ubo_slots.empty();
    const bool auto_mode = in.auto_cbv_ubo && !explicit_mode;
    if (!explicit_mode && !auto_mode)
        return out;
    if (ir.compute_shell || ir.rpo.empty() || !(ir.passes_run & Pass_Origins))
        return out;

    const auto for_each_live_block = [&](const auto& fn) {
        for (BlockId b : ir.rpo) {
            if (!ir.blocks[b].dead)
                fn(b, b < in.loop_depth.size() && in.loop_depth[b] > 0);
        }
        for (const OutlinedFn& ofn : ir.outlined) {
            for (BlockId b : ofn.blocks)
                fn(b, false);
        }
    };

    // Never promote a V# slot that any live store, atomic, or device-coherent op accesses.
    std::unordered_set<uint32_t> written_slots;
    for_each_live_block([&](BlockId b, bool) {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            const bool is_buf_write = ins.op == Op::BufStore || ins.op == Op::BufStoreFmt || ins.op == Op::BufAtomic;
            const bool is_buf_coh = (ins.flags & (IF_Glc | IF_Dlc)) &&
                                    (ins.op == Op::SBufferLoad || ins.op == Op::BufLoad || ins.op == Op::BufLoadFmt);
            if (!is_buf_write && !is_buf_coh)
                continue;
            uint8_t tbl = 0;
            uint16_t off = 0, dw = 0;
            std::string k;
            if (extract_direct_sbuf_slot(ir, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, k))
                written_slots.insert((uint32_t(tbl) << 16) | uint32_t(off));
        }
    });

    struct CbvCand {
        uint8_t table = 0;
        uint16_t byte_off = 0;
        uint16_t root_dw = CbvUboFact::kAnyRootDword;
        std::string s3key;
        uint32_t use_count = 0;
        uint32_t max_const_end = 0;
        uint32_t max_dyn_end = 0;
        uint32_t resolved_decl_bytes = 0;
        bool has_dyn_off = false;
        bool has_unbounded_dyn = false;
        bool has_over_64k = false;
        bool in_loop = false;
        bool static_non16b_stride = false;
    };
    std::unordered_map<std::string, size_t> idx_map;
    std::vector<CbvCand> cands;

    for_each_live_block([&](BlockId b, bool bloop) {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || ins.op != Op::SBufferLoad || (ins.flags & (IF_Glc | IF_Dlc)))
                continue;
            if (!mem_op_is_direct_host(ir, in.direct_addresses, ins))
                continue;
            uint8_t tbl = 0;
            uint16_t off = 0, dw = 0;
            std::string s3key;
            if (!extract_direct_sbuf_slot(ir, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, s3key))
                continue;
            if (written_slots.count((uint32_t(tbl) << 16) | uint32_t(off)))
                continue;
            auto [it, ins_new] = idx_map.emplace(s3key, cands.size());
            if (ins_new)
                cands.push_back({tbl, off, dw, s3key, 0, 0, 0, 0, false, false, false, false, false});
            CbvCand& c = cands[it->second];
            c.use_count++;
            c.in_loop |= bloop;
            uint32_t stride_val = 0;
            if (known_bits(ir, ins.args[1]).field_const(16, 0x3fffu, stride_val) &&
                (stride_val == 0u || (stride_val & 15u) != 0u))
                c.static_non16b_stride = true;
            const KnownBits kb_off = known_bits(ir, ins.extra[0]);
            if (kb_off.is_const()) {
                const uint64_t end64 = uint64_t(kb_off.value() & ~3u) + 4u * uint32_t(ins.sub);
                if (end64 > native_buf::kCbvUboMaxBytes)
                    c.has_over_64k = true;
                else
                    c.max_const_end = std::max(c.max_const_end, uint32_t(end64));
            } else {
                c.has_dyn_off = true;
                const uint32_t off_umax = value_umax(ir, ins.extra[0], kb_off) & ~3u;
                const uint64_t dyn_end64 = uint64_t(off_umax) + 4u * uint32_t(ins.sub);
                if (dyn_end64 <= native_buf::kCbvUboMaxBytes)
                    c.max_dyn_end = std::max(c.max_dyn_end, uint32_t(dyn_end64));
                else
                    c.has_unbounded_dyn = true;
            }
        }
    });
    if (cands.empty())
        return out;

    if (explicit_mode) {
        std::sort(cands.begin(), cands.end(), [](const CbvCand& a, const CbvCand& b) {
            return std::tie(a.table, a.byte_off, a.root_dw) < std::tie(b.table, b.byte_off, b.root_dw);
        });
        uint32_t used_bindings = 0u;
        for (const CbvCand& c : cands) {
            const CbvUboFact* matched = nullptr;
            for (const CbvUboFact& f : in.cbv_ubo_slots) {
                if (f.root_table == c.table && f.byte_offset == c.byte_off &&
                    (f.root_dword == CbvUboFact::kAnyRootDword || f.root_dword == c.root_dw)) {
                    matched = &f;
                    break;
                }
            }
            if (!matched)
                continue;
            if (matched->binding_slot >= native_buf::kMaxCbvUboSlots || (used_bindings & (1u << matched->binding_slot)))
                continue;
            used_bindings |= 1u << matched->binding_slot;
            const uint32_t decl_bytes =
                std::min(native_buf::kCbvUboMaxBytes, std::max(16u, (matched->max_bytes + 15u) & ~15u));
            CbvUboSlot slot{};
            slot.root_table = c.table;
            slot.binding_slot = matched->binding_slot;
            slot.byte_offset = c.byte_off;
            slot.root_dword_origin = c.root_dw;
            slot.use_count = uint16_t(std::min<uint32_t>(c.use_count, 0xffffu));
            slot.declared_bytes = decl_bytes;
            slot.has_dynamic_offset = c.has_dyn_off;
            slot.applied = true;
            out.push_back({c.s3key, matched->binding_slot, decl_bytes, slot});
        }
        return out;
    }

    // Auto mode (XLAT_CBV_UBO=1): rank qualifying slots (constant offsets <= 64 KiB, or dynamic offsets statically
    // upper-bounded <= 64 KiB via value_umax) by loop/use frequency. Unbounded dynamic-offset slots are always
    // skipped — never use RootBufferMetaFact::scalar_extent_min (which is a lower bound on runtime extent, not an
    // upper bound on dynamic offsets) and never force declared_bytes = 65536 (which poisons static CBVs on the same
    // shader). When XLAT_BUF_SSBO=1 is also active, skipped dynamic SBufferLoads fall through to runtime-sized SSBOs.
    std::vector<const CbvCand*> ranked;
    ranked.reserve(cands.size());
    for (CbvCand& c : cands) {
        if (c.has_over_64k || c.has_unbounded_dyn)
            continue;
        const uint32_t bound_bytes = std::max(c.max_const_end, c.max_dyn_end);
        const uint32_t decl_bytes = std::min(native_buf::kCbvUboMaxBytes, std::max(16u, (bound_bytes + 15u) & ~15u));
        if (in.auto_buf_ssbo) {
            const RootBufferMetaFact f = lookup_root_buffer_meta(in.facts, c.table, c.byte_off, c.root_dw);
            const bool stride16 = (f.field_mask & kBufMetaStride) && f.stride && (f.stride & 15u) == 0u;
            // An extent lower bound can round up only when every live extent is a multiple of 16.
            const uint64_t proven_extent = stride16 ? (f.scalar_extent_min + 15u) & ~15ull : f.scalar_extent_min;
            const bool covers = (f.field_mask & kBufMetaScalarExtent) && proven_extent >= decl_bytes;
            const SlotKind kind = c.table < ir.rs.tables.size() && ir.rs.tables[c.table].dword == c.root_dw
                                      ? ir.rs.tables[c.table].kind(c.byte_off / 32u)
                                      : SlotKind::unknown;
            // SRV/UAV table entries can be short or raw even when the shader loads them with SMEM.
            // Keep ordinary CBVs on the constant path. A profiled variant has an actual extent witness.
            if (c.static_non16b_stride || ((f.field_mask & kBufMetaStride) && !stride16) ||
                ((f.field_mask & kBufMetaOobMode) && f.oob_mode == 3u) ||
                (!covers && (in.has_buffer_profile || kind == SlotKind::srv || kind == SlotKind::uav)))
                continue;
        }
        c.resolved_decl_bytes = decl_bytes;
        ranked.push_back(&c);
    }
    std::sort(ranked.begin(), ranked.end(), [](const CbvCand* a, const CbvCand* b) {
        if (a->in_loop != b->in_loop)
            return a->in_loop > b->in_loop;
        if (a->use_count != b->use_count)
            return a->use_count > b->use_count;
        return std::tie(a->table, a->byte_off, a->root_dw) < std::tie(b->table, b->byte_off, b->root_dw);
    });
    const size_t nbind = std::min<size_t>(ranked.size(), native_buf::kMaxCbvUboSlots);
    for (size_t i = 0; i < nbind; ++i) {
        const CbvCand& c = *ranked[i];
        const uint32_t decl_bytes = c.resolved_decl_bytes;
        CbvUboSlot slot{};
        slot.root_table = c.table;
        slot.binding_slot = uint8_t(i);
        slot.byte_offset = c.byte_off;
        slot.root_dword_origin = c.root_dw;
        slot.use_count = uint16_t(std::min<uint32_t>(c.use_count, 0xffffu));
        slot.declared_bytes = decl_bytes;
        slot.has_dynamic_offset = c.has_dyn_off;
        slot.applied = true;
        out.push_back({c.s3key, uint32_t(i), decl_bytes, slot});
    }
    return out;
}

std::vector<BufSsboPlan> plan_buf_ssbo_slots(const DescPlanInput& in, const std::vector<CbvUboPlan>& cbv) {
    std::vector<BufSsboPlan> out;
    const IrModule& ir = in.ir;
    const bool explicit_mode = !in.buf_ssbo_slots.empty();
    const bool auto_mode = in.auto_buf_ssbo && !explicit_mode;
    if (!explicit_mode && !auto_mode)
        return out;
    if (ir.compute_shell || ir.rpo.empty() || !(ir.passes_run & Pass_Origins))
        return out;
    const auto cbv_covered = [&](const std::string& key) {
        return std::any_of(cbv.begin(), cbv.end(), [&](const CbvUboPlan& p) { return p.s3key == key; });
    };

    const auto for_each_live_block = [&](const auto& fn) {
        for (BlockId b : ir.rpo) {
            if (!ir.blocks[b].dead)
                fn(b, b < in.loop_depth.size() && in.loop_depth[b] > 0);
        }
        for (const OutlinedFn& ofn : ir.outlined) {
            for (BlockId b : ofn.blocks)
                fn(b, false);
        }
    };

    // Exclude any V# slot touched by device-coherent ops, atomics, formatted stores, or 16-bit buffer ops so the
    // SSBO view stays coherent and never aliases unsupported sub-dword/atomic updates. Also track every slot touched
    // by ANY live store or atomic (via w0..w2, including stores that fall back to BDA because of range lookup or
    // non-root w3) so a written slot is never falsely decorated NonWritable.
    // Read-only aliasing contract: distinct direct-root read-only slots (writable == false, NonWritable in SPIR-V)
    // rely on DXC's default no-alias assumption (without -res-may-alias) that a read-only binding does not alias a
    // written UAV in the same dispatch/draw (dynamically-indexed descriptor-heap writes are not tracked statically).
    std::unordered_set<uint32_t> excluded_slots;
    std::unordered_set<uint32_t> excluded_vector_slots;
    std::unordered_set<uint32_t> written_slots;
    std::unordered_set<uint32_t> vmem_slots;
    std::unordered_map<ValueId, uint16_t> vector_ends;
    std::unordered_set<ValueId> vector_indexed;
    bool has_global_write = false;
    bool has_barrier = false;
    for_each_live_block([&](BlockId b, bool) {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Barrier) {
                has_barrier = true;
                continue;
            }
            if (ins.op == Op::GlobalStore || ins.op == Op::GlobalAtomic) {
                // Global/flat stores or atomics can write arbitrary BDA addresses that may alias a direct-root
                // VMEM buffer slot in the same dispatch, so never emit NonWritable on VMEM-accessed SSBOs.
                has_global_write = true;
                continue;
            }
            const bool is_buf_op = ins.op == Op::SBufferLoad || ins.op == Op::BufLoad || ins.op == Op::BufStore ||
                                   ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt || ins.op == Op::BufAtomic;
            if (!is_buf_op)
                continue;
            const bool is_write = ins.op == Op::BufStore || ins.op == Op::BufStoreFmt || ins.op == Op::BufAtomic;
            bool bad = (ins.flags & (IF_Glc | IF_Dlc)) != 0 || ins.op == Op::BufAtomic || ins.op == Op::BufStoreFmt ||
                       ((ins.op == Op::BufLoad || ins.op == Op::BufStore) && (ins.flags & IF_Short16) != 0);
            const bool check_vector_address = !bad && (ins.op == Op::BufLoad || ins.op == Op::BufStore);
            if (check_vector_address) {
                const ValueId act_exec = ins.extra[3];
                const KnownBits kb_bidx = known_bits(ir, ins.extra[0], 0, act_exec);
                const KnownBits kb_voff = known_bits(ir, ins.extra[1], 0, act_exec);
                const KnownBits kb_so = known_bits(ir, ins.extra[2], 0, act_exec);
                const bool bidx_zero = kb_bidx.is_const() && kb_bidx.value() == 0u;
                const bool so_zero = kb_so.is_const() && kb_so.value() == 0u;
                uint32_t mode_fld = 0;
                bool mode_known = known_bits(ir, ins.args[3], 0, act_exec).field_const(28, 3u, mode_fld);
                uint32_t stride_fld = 0;
                bool stride_known = known_bits(ir, ins.args[1], 0, act_exec).field_const(16, 0x3fffu, stride_fld);
                if ((!mode_known || !stride_known) && !in.facts.empty()) {
                    const ResolvedBufMeta bm =
                        resolve_buf_meta(ir, in.facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3]);
                    if (!mode_known && bm.has_oob_mode) {
                        mode_known = true;
                        mode_fld = bm.oob_mode;
                    }
                    if (!stride_known && bm.has_stride) {
                        stride_known = true;
                        stride_fld = bm.stride;
                    }
                }
                const bool stride_zero = stride_known && stride_fld == 0u;
                const uint32_t imm_off = buf_offset(ins.imm);
                uint32_t boff_umax = ~0u;
                if (kb_voff.is_const()) {
                    const uint64_t sum = uint64_t(kb_voff.value()) + uint64_t(imm_off);
                    boff_umax = (sum <= 0xffffffffull) ? uint32_t(sum) : ~0u;
                } else {
                    const uint32_t vu = value_umax(ir, ins.extra[1], kb_voff, act_exec);
                    boff_umax = (uint64_t(vu) + uint64_t(imm_off) <= 0xffffffffull) ? (vu + imm_off) : ~0u;
                }
                const uint32_t so_umax =
                    kb_so.is_const() ? kb_so.value() : value_umax(ir, ins.extra[2], kb_so, act_exec);
                const uint64_t elem_end = uint64_t(boff_umax) + uint64_t(so_umax) + 4ull * uint64_t(ins.sub);
                const uint16_t vector_end =
                    uint16_t(std::min<uint64_t>(elem_end, native_buf::DirectSsboBounds::kUnbounded));
                vector_ends.emplace(id, vector_end);
                const bool fits_in_stride = stride_known && stride_fld > 0u && elem_end <= uint64_t(stride_fld);
                // Mode 2 (OOB_SELECT_DISABLED) has unbounded rem_bytes (~0u) and can never bind as a bounded SSBO.
                // Mode 1 (OOB_SELECT_STRUCTURED, used by D3D12 StructuredBuffer/TypedBuffer) checks only index <
                // num_records, so it is sound as a w2*stride SSBO iff every access's intra-element byte span
                // (boff + soffset + 4*n) is statically proven <= stride (guaranteeing index < w2 => end <= w2*stride).
                // Mode 0 (OOB_SELECT_STRUCTURED_WITH_OFFSET) checks index < w2 and boff + end <= stride, but omits
                // soffset; it is sound when soffset == 0 OR boff + soffset + 4*n <= stride.
                // Mode 3 (OOB_SELECT_RAW) checks boff + soffset + end <= w2 and omits index * stride, so a non-zero
                // or dynamic bidx (with possibly non-zero stride) is unsound in mode 3; DirectSsboBounds::indexed
                // rejects live (mode == 3 && stride != 0) at host bind time so unknown-mode indexed StructuredBuffers
                // promote soundly without waiting for PGO.
                if (mode_known && mode_fld == 2u)
                    bad = true;
                else if (mode_known && mode_fld == 1u) {
                    if (stride_known ? !fits_in_stride : vector_end == native_buf::DirectSsboBounds::kUnbounded)
                        bad = true;
                } else if (mode_known && mode_fld == 0u) {
                    if (!so_zero && !fits_in_stride)
                        bad = true;
                } else if (mode_known && mode_fld == 3u) {
                    if (!bidx_zero && !stride_zero)
                        bad = true;
                } else {
                    if (!so_zero)
                        bad = true;
                    else if (!bidx_zero && !stride_zero) {
                        if (stride_known ? !fits_in_stride : vector_end == native_buf::DirectSsboBounds::kUnbounded)
                            bad = true;
                        else
                            vector_indexed.insert(id);
                    }
                }
                if (!bad && auto_mode) {
                    const uint32_t boff_al = kb_voff.is_const() ? pow2_align(kb_voff.value() + imm_off)
                                                                : std::min(kb_voff.align_bytes(), pow2_align(imm_off));
                    const uint32_t so_al = kb_so.is_const() ? pow2_align(kb_so.value()) : kb_so.align_bytes();
                    if (std::min(boff_al, so_al) < 4u)
                        bad = true;
                }
            }
            const bool is_vmem_buf = ins.op != Op::SBufferLoad;
            if (!bad && !is_write && !is_vmem_buf)
                continue;
            uint8_t tbl = 0;
            uint16_t off = 0, dw = 0;
            std::string k;
            if (extract_direct_sbuf_slot(ir, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, k)) {
                const uint32_t slot_id = (uint32_t(tbl) << 16) | uint32_t(off);
                if (is_vmem_buf)
                    vmem_slots.insert(slot_id);
                if (is_write)
                    written_slots.insert(slot_id);
                if (bad) {
                    // An unsupported vector address can coexist with direct scalar reads on a read-only slot.
                    // Coherence, atomics and writes still exclude the entire binding.
                    if (check_vector_address && auto_mode && !is_write)
                        excluded_vector_slots.insert(slot_id);
                    else
                        excluded_slots.insert(slot_id);
                }
            }
        }
    });

    struct SsboCand {
        uint8_t table = 0;
        uint16_t byte_off = 0;
        uint16_t root_dw = BufSsboFact::kAnyRootDword;
        std::string s3key;
        uint32_t use_count = 0;
        bool writable = false;
        bool in_loop = false;
        bool has_dyn_idxen_stride = false;
        bool has_vmem_access = false;
        native_buf::DirectSsboBounds bounds{0, false, false};
        uint32_t scalar_uses = 0;
    };
    std::unordered_map<std::string, size_t> idx_map;
    std::vector<SsboCand> cands;

    for_each_live_block([&](BlockId b, bool bloop) {
        for (ValueId id : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || (ins.flags & (IF_Glc | IF_Dlc)))
                continue;
            if (ins.op != Op::BufLoad && ins.op != Op::BufStore && ins.op != Op::SBufferLoad)
                continue;
            if ((ins.op == Op::BufLoad || ins.op == Op::BufStore) && (ins.flags & IF_Short16))
                continue;
            if (!mem_op_is_direct_host(ir, in.direct_addresses, ins))
                continue;
            uint8_t tbl = 0;
            uint16_t off = 0, dw = 0;
            std::string s3key;
            const bool ok =
                (ins.op == Op::SBufferLoad)
                    ? extract_direct_sbuf_slot(ir, ins.args[0], ins.args[1], ins.args[2], tbl, off, dw, s3key)
                    : extract_direct_buf4_slot(ir, ins.args[0], ins.args[1], ins.args[2], ins.args[3], tbl, off, dw,
                                               s3key);
            if (!ok)
                continue;
            if (ins.op == Op::SBufferLoad && cbv_covered(s3key))
                continue;
            const uint32_t slot_id = (uint32_t(tbl) << 16) | uint32_t(off);
            if (excluded_slots.count(slot_id) ||
                (excluded_vector_slots.count(slot_id) && (ins.op != Op::SBufferLoad || written_slots.count(slot_id))))
                continue;
            auto [it, ins_new] = idx_map.emplace(s3key, cands.size());
            if (ins_new)
                cands.push_back({tbl, off, dw, s3key, 0, written_slots.count(slot_id) != 0, false, false,
                                 vmem_slots.count(slot_id) != 0});
            SsboCand& c = cands[it->second];
            c.use_count++;
            c.in_loop |= bloop;
            if (ins.op == Op::SBufferLoad) {
                c.bounds.scalar_reads = true;
                ++c.scalar_uses;
            } else {
                c.bounds.vector_end = std::max(c.bounds.vector_end, vector_ends.at(id));
                if (vector_indexed.count(id))
                    c.bounds.indexed = true;
            }
            if ((ins.op == Op::BufLoad || ins.op == Op::BufStore) && !c.has_dyn_idxen_stride) {
                const ValueId act_exec = ins.extra[3];
                const KnownBits kb_bidx = known_bits(ir, ins.extra[0], 0, act_exec);
                if (!(kb_bidx.is_const() && kb_bidx.value() == 0u)) {
                    uint32_t stride_val = 0;
                    bool stride_known = known_bits(ir, ins.args[1], 0, act_exec).field_const(16, 0x3fffu, stride_val);
                    if (!stride_known && !in.facts.empty())
                        stride_known =
                            resolve_buf_meta(ir, in.facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3])
                                .has_stride;
                    if (!stride_known)
                        c.has_dyn_idxen_stride = true;
                }
            }
        }
    });
    if (cands.empty())
        return out;

    auto commit_slot = [&](const SsboCand& c, uint8_t binding_slot, bool writable, bool stride_align4) {
        const bool eff_stride_align4 = stride_align4 && c.bounds.vector_end && c.has_dyn_idxen_stride;
        // An SBufferLoad-only read-only slot (zero VMEM accesses, zero writes)
        // originates from a D3D12 SRV/CBV or compiler-proven read-only resource (the Xbox compiler only emits scalar
        // loads for non-clobbered SRV/CBV data, and D3D12 forbids binding one resource as both SRV and UAV in the same
        // dispatch), so it cannot legally alias a GlobalStore/GlobalAtomic and keeps DecNonWritable (`!has_barrier` is
        // an additional conservative guard).
        const bool sbuf_only_ro = !writable && !c.has_vmem_access && !has_barrier;
        // A direct-root descriptor slot whose PRIV RootSig table range proves it is
        // an SRV or CBV (slot_idx < srv or srv+uav <= slot_idx < srv+uav+cbv, matching mem_slots.cpp) cannot alias a
        // UAV/GlobalStore in the same D3D12 draw/dispatch, so it keeps DecNonWritable (and spv_live_range still checks
        // full CFG store/atomic/barrier hazards).
        bool priv_srv_ro = false;
        if (!writable && c.table < ir.rs.tables.size() && ir.rs.tables[c.table].dword == c.root_dw) {
            const SlotKind sk = ir.rs.tables[c.table].kind(uint32_t(c.byte_off) / 32u);
            if (sk == SlotKind::srv || sk == SlotKind::cbv)
                priv_srv_ro = true;
        }
        if (!writable && ir.static_meta.has_no_uav)
            priv_srv_ro = true;
        const bool non_writable = !writable && (!has_global_write || sbuf_only_ro || priv_srv_ro);
        BufSsboSlot slot{};
        slot.root_table = c.table;
        slot.binding_slot = binding_slot;
        slot.byte_offset = c.byte_off;
        slot.root_dword_origin = c.root_dw;
        slot.use_count = uint16_t(std::min<uint32_t>(c.use_count, 0xffffu));
        slot.writable = writable;
        slot.requires_stride_align4 = eff_stride_align4;
        slot.bounds = c.bounds;
        slot.applied = true;
        out.push_back({c.s3key, binding_slot, writable, eff_stride_align4, non_writable, slot});
    };

    if (explicit_mode) {
        std::sort(cands.begin(), cands.end(), [](const SsboCand& a, const SsboCand& b) {
            return std::tie(a.table, a.byte_off, a.root_dw) < std::tie(b.table, b.byte_off, b.root_dw);
        });
        uint32_t used_bindings = 0u;
        for (const SsboCand& c : cands) {
            const BufSsboFact* matched = nullptr;
            for (const BufSsboFact& f : in.buf_ssbo_slots) {
                if (f.root_table == c.table && f.byte_offset == c.byte_off &&
                    (f.root_dword == BufSsboFact::kAnyRootDword || f.root_dword == c.root_dw)) {
                    matched = &f;
                    break;
                }
            }
            if (!matched)
                continue;
            if (matched->binding_slot >= native_buf::kMaxBufSsboSlots ||
                (used_bindings & (1u << matched->binding_slot)))
                continue;
            if (c.writable && !matched->writable)
                continue;
            used_bindings |= 1u << matched->binding_slot;
            commit_slot(c, matched->binding_slot, c.writable || matched->writable, matched->stride_align4);
        }
        return out;
    }

    std::vector<const SsboCand*> ranked;
    ranked.reserve(cands.size());
    for (SsboCand& c : cands) {
        if (!c.writable && c.scalar_uses && c.bounds.vector_end == native_buf::DirectSsboBounds::kUnbounded) {
            const auto f = lookup_root_buffer_meta(in.facts, c.table, c.byte_off, c.root_dw);
            if (!(f.field_mask & kBufMetaOobMode) || f.oob_mode == 1u) {
                // An unbounded vector offset would reject this entire pipeline on a structured view.
                // Keep the scalar users of this read-only slot direct and let VMEM retain its native RDNA bounds.
                c.bounds.vector_end = 0;
                c.bounds.indexed = false;
                c.use_count = c.scalar_uses;
            }
        }
        ranked.push_back(&c);
    }
    std::sort(ranked.begin(), ranked.end(), [](const SsboCand* a, const SsboCand* b) {
        if (a->in_loop != b->in_loop)
            return a->in_loop > b->in_loop;
        if (a->use_count != b->use_count)
            return a->use_count > b->use_count;
        return std::tie(a->table, a->byte_off, a->root_dw) < std::tie(b->table, b->byte_off, b->root_dw);
    });
    const size_t nbind = std::min<size_t>(ranked.size(), native_buf::kMaxBufSsboSlots);
    for (size_t i = 0; i < nbind; ++i) {
        const SsboCand& c = *ranked[i];
        bool meta_mode_only = false;
        if (!in.facts.empty()) {
            const RootBufferMetaFact f = lookup_root_buffer_meta(in.facts, c.table, c.byte_off, c.root_dw);
            if ((f.field_mask & kBufMetaOobMode) && !(f.field_mask & kBufMetaStride))
                meta_mode_only = true;
        }
        commit_slot(c, uint8_t(i), c.writable, c.bounds.indexed && !meta_mode_only);
    }
    return out;
}

std::vector<NativeSlotPlan> plan_native_buffer_slots(const DescPlanInput& in, const std::vector<CbvUboPlan>& cbv,
                                                     const std::vector<BufSsboPlan>& ssbo) {
    std::vector<NativeSlotPlan> eligible;
    const IrModule& ir = in.ir;
    const auto& caps = in.caps;
    if (ir.compute_shell || !ir.outlined.empty() || ir.rpo.empty() || !(ir.passes_run & Pass_Origins))
        return eligible;
    if (!in.native_witness)
        return eligible;
    const bool allow_ssbo = caps.supports_native_ssbo();
    const bool allow_utex = caps.supports_native_uniform_texel();
    const bool allow_stex = caps.supports_native_storage_texel();
    if (!allow_ssbo && !allow_utex && !allow_stex)
        return eligible;
    const auto cbv_covered = [&](const std::string& key) {
        return std::any_of(cbv.begin(), cbv.end(), [&](const CbvUboPlan& p) { return p.s3key == key; });
    };
    const auto ssbo_covered = [&](const std::string& key) {
        return std::any_of(ssbo.begin(), ssbo.end(), [&](const BufSsboPlan& p) { return p.s3key == key; });
    };

    using CandGroup = NativeSlotPlan;
    std::unordered_map<std::string, size_t> idx_map;
    std::vector<CandGroup> groups;

    auto add_cand = [&](const DirectVsharpSlot& slot, bool texel, bool rw, bool bloop) {
        const std::string gkey = (texel ? "T:" : "S:") + slot.key;
        auto [it, inserted] = idx_map.emplace(gkey, groups.size());
        if (inserted)
            groups.push_back({slot, texel, rw, !rw, rw, 0, false});
        CandGroup& g = groups[it->second];
        g.need_rw |= rw;
        g.has_read |= !rw;
        g.has_write |= rw;
        g.count++;
        g.in_loop |= bloop;
    };

    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        const bool bloop = b < in.loop_depth.size() && in.loop_depth[b] > 0;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || (ins.flags & (IF_Glc | IF_Dlc)))
                continue;
            if (!mem_op_is_direct_host(ir, in.direct_addresses, ins))
                continue;
            if (ins.op == Op::SBufferLoad) {
                if (!allow_ssbo)
                    continue;
                DirectVsharpSlot slot;
                if (extract_direct_vsharp_slot(ir, in.readable, ins.args, slot)) {
                    const std::string s3key =
                        root_word_key(slot.rw[0]) + "|" + root_word_key(slot.rw[1]) + "|" + root_word_key(slot.rw[2]);
                    if (!cbv_covered(s3key) && !ssbo_covered(s3key))
                        add_cand(slot, false, false, bloop);
                }
            } else if (ins.op == Op::BufLoad || ins.op == Op::BufStore) {
                if (!allow_ssbo || (ins.flags & IF_Short16))
                    continue;
                DirectVsharpSlot slot;
                if (extract_direct_vsharp_slot(ir, in.readable, ins.args, slot)) {
                    const std::string s3key =
                        root_word_key(slot.rw[0]) + "|" + root_word_key(slot.rw[1]) + "|" + root_word_key(slot.rw[2]);
                    if (!ssbo_covered(s3key))
                        add_cand(slot, false, ins.op == Op::BufStore, bloop);
                }
            } else if (ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt) {
                if ((ins.flags & IF_D16) || buf_tbuf_format(ins.imm) || buf_offset(ins.imm) != 0)
                    continue;
                const bool is_store = ins.op == Op::BufStoreFmt;
                if (is_store ? !allow_stex : (!allow_utex && !allow_stex))
                    continue;
                const ValueId act_exec = ins.extra[3];
                const KnownBits kb_voff = known_bits(ir, ins.extra[1], 0, act_exec);
                const KnownBits kb_so = known_bits(ir, ins.extra[2], 0, act_exec);
                if (!kb_voff.is_const() || kb_voff.value() != 0 || !kb_so.is_const() || kb_so.value() != 0)
                    continue;
                DirectVsharpSlot slot;
                if (extract_direct_vsharp_slot(ir, in.readable, ins.args, slot))
                    add_cand(slot, true, is_store, bloop);
            }
        }
    }

    // Filter out texel groups whose resolved kind isn't supported by caps.
    eligible.reserve(groups.size());
    for (CandGroup& g : groups) {
        if (g.texel) {
            if (g.need_rw && !allow_stex)
                continue;
            if (!g.need_rw && !allow_utex)
                continue;
        }
        eligible.push_back(std::move(g));
    }
    if (eligible.empty())
        return eligible;

    std::sort(eligible.begin(), eligible.end(), [](const CandGroup& a, const CandGroup& b) {
        if (a.in_loop != b.in_loop)
            return a.in_loop > b.in_loop;
        if (a.count != b.count)
            return a.count > b.count;
        if (a.slot.table_slot != b.slot.table_slot)
            return a.slot.table_slot < b.slot.table_slot;
        if (a.slot.byte_offset != b.slot.byte_offset)
            return a.slot.byte_offset < b.slot.byte_offset;
        return a.texel < b.texel;
    });
    if (eligible.size() > native_buf::kNativeBufferWitnessMaxEntries)
        eligible.resize(native_buf::kNativeBufferWitnessMaxEntries);
    return eligible;
}

// --- Words decoded once at the head of the body --------------------------------------------------------------------

namespace {

void count_word(std::vector<SlotWord>& groups, std::unordered_map<std::string, size_t>& index, const RootWord& rw,
                bool in_loop) {
    const std::string key = root_word_key(rw);
    auto [it, inserted] = index.emplace(key, groups.size());
    if (inserted)
        groups.push_back({key, rw, 0, false});
    SlotWord& g = groups[it->second];
    g.count++;
    g.in_loop |= in_loop;
}

bool plans_entry_words(const IrModule& ir) {
    return !(ir.compute_shell || !ir.outlined.empty() || ir.rpo.empty() || !(ir.passes_run & Pass_Origins));
}

} // namespace

std::vector<SlotWord> plan_fmt_records(const DescPlanInput& in) {
    const IrModule& ir = in.ir;
    std::vector<SlotWord> groups;
    std::unordered_map<std::string, size_t> index;
    if (!plans_entry_words(ir))
        return groups;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        const bool bloop = b < in.loop_depth.size() && in.loop_depth[b] > 0;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if ((ins.flags & IF_Dead) || (ins.op != Op::BufLoadFmt && ins.op != Op::BufStoreFmt) ||
                buf_tbuf_format(ins.imm))
                continue;
            if (!in.facts.empty() && resolve_buf_meta(ir, in.facts, 0, 0, 0, ins.args[3]).has_format)
                continue;
            const RootWord rw3 = extract_root_word(ir, ins.args[3]);
            if ((rw3.kind != RootWord::Ubo && rw3.kind != RootWord::RootArg) || !in.readable(rw3))
                continue;
            count_word(groups, index, rw3, bloop);
        }
    }
    // A table lookup at its use avoids keeping two registers live from entry for an isolated loop access.
    std::erase_if(groups, [](const SlotWord& g) { return g.count < 3; });
    return groups;
}

std::vector<SlotWord> plan_image_classes(const DescPlanInput& in) {
    const IrModule& ir = in.ir;
    std::vector<SlotWord> groups;
    std::unordered_map<std::string, size_t> index;
    if (!plans_entry_words(ir))
        return groups;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        const bool bloop = b < in.loop_depth.size() && in.loop_depth[b] > 0;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            // the instructions whose spelling depends on the image's numeric class
            if (!image::picks_type_by_class(ins))
                continue;
            const uint32_t na = img_meta_naddr(ins.imm), nr = img_meta_nrsrc(ins.imm);
            if (nr < 2 || ins.extra.size() < na + 2)
                continue;
            const RootWord rw1 = extract_root_word(ir, ins.extra[na + 1]);
            if ((rw1.kind != RootWord::Ubo && rw1.kind != RootWord::RootArg) || !in.readable(rw1))
                continue;
            count_word(groups, index, rw1, bloop);
        }
    }
    std::erase_if(groups, [](const SlotWord& g) { return g.count < 2 && !g.in_loop; });
    return groups;
}

// --- V# precompute -------------------------------------------------------------------------------------------------

static void plan_vsharp_function(const DescPlanInput& in, const DescPlan& made, VsharpPlan& out,
                                 const Cfg* outlined_cfg) {
    const IrModule& ir = in.ir;
    const auto& order = outlined_cfg ? outlined_cfg->order : ir.rpo;
    if (order.empty())
        return;
    IrDom dom;
    if (outlined_cfg)
        IrDom::build(*outlined_cfg, dom.d);
    else
        IrDom::build(ir, dom.d);
    const auto loop_depth = outlined_cfg ? outlined_cfg->loop_depths(ir.blocks.size()) : std::vector<uint32_t>{};
    const auto guarded = [&](const std::string& key) {
        return std::any_of(made.guards.begin(), made.guards.end(), [&](const SbufGuard& g) { return g.key == key; });
    };
    const auto cbv_covered = [&](const std::string& key) {
        return std::any_of(made.cbv.begin(), made.cbv.end(), [&](const CbvUboPlan& p) { return p.s3key == key; });
    };
    const auto ssbo_covered = [&](const std::string& key) {
        return std::any_of(made.ssbo.begin(), made.ssbo.end(), [&](const BufSsboPlan& p) { return p.s3key == key; });
    };
    const auto fmt_at_entry = [&](const std::string& key) {
        return std::any_of(made.fmt_records.begin(), made.fmt_records.end(),
                           [&](const SlotWord& w) { return w.key == key; });
    };

    struct SbufUseInfo {
        ValueId src_load = 0;
        uint8_t k0 = 0, k1 = 0, k2 = 0;
        uint32_t count = 0;
        bool need_align = false;
        std::vector<BlockId> blocks;
    };
    struct RootSbufUseInfo {
        std::string rkey;
        RootWord rw0, rw1, rw2;
        uint32_t count = 0;
        bool need_align = false;
        std::vector<BlockId> blocks;
    };
    struct FmtUseInfo {
        ValueId src_load = 0;
        uint8_t k3 = 0;
        uint32_t count = 0;
        std::vector<BlockId> blocks;
    };
    std::unordered_map<uint64_t, SbufUseInfo> sbuf_uses;
    std::unordered_map<std::string, RootSbufUseInfo> root_sbuf_uses;
    std::unordered_map<uint64_t, FmtUseInfo> fmt_uses;

    auto extract_of_load = [&](ValueId v, ValueId& src, uint8_t& sub) -> bool {
        v = canon_copy(ir, v);
        if (!v || v >= ir.insts.size())
            return false;
        const IrInst& i = ir.insts[v];
        if (i.op != Op::Extract || !i.args[0] || i.args[0] >= ir.insts.size())
            return false;
        const IrInst& l = ir.insts[i.args[0]];
        if (l.op != Op::UboLoad && l.op != Op::SLoad)
            return false;
        if (l.block >= ir.blocks.size() || !dom.dominates(order.front(), l.block))
            return false;
        src = i.args[0];
        sub = i.sub;
        return true;
    };

    // (whether the hoist happens is the caller's: it needs the module's first memory access in the entry block)
    const bool can_root_hoist =
        !outlined_cfg && ir.outlined.empty() && !ir.compute_shell && (ir.passes_run & Pass_Origins);

    for (BlockId b : order) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead && !outlined_cfg)
            continue;
        for (ValueId id : B.body) {
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::SBufferLoad) {
                const RootWord rw0 = extract_root_word(ir, ins.args[0]);
                const RootWord rw1 = extract_root_word(ir, ins.args[1]);
                const RootWord rw2 = extract_root_word(ir, ins.args[2]);
                bool covered_by_entry = false;
                if (!in.facts.empty() && !(ins.flags & (IF_Glc | IF_Dlc))) {
                    const KnownBits kb_off = known_bits(ir, ins.extra[0]);
                    if (kb_off.is_const()) {
                        const uint32_t off_c = kb_off.value() & ~3u;
                        const uint64_t end64 = uint64_t(off_c) + 4u * uint32_t(ins.sub);
                        if (end64 <= 0xffffffffull) {
                            const ResolvedBufMeta bm =
                                resolve_buf_meta(ir, in.facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3]);
                            if (bm.has_scalar_extent && bm.scalar_extent_min >= end64 && bm.has_base_align &&
                                bm.base_align >= 4u)
                                covered_by_entry = true;
                        }
                    }
                }
                if (!covered_by_entry && rw0.kind != RootWord::None && rw1.kind != RootWord::None &&
                    rw2.kind != RootWord::None) {
                    const std::string rkey = root_word_key(rw0) + "|" + root_word_key(rw1) + "|" + root_word_key(rw2);
                    if (guarded(rkey) || cbv_covered(rkey) || ssbo_covered(rkey)) {
                        covered_by_entry = true;
                    } else if (can_root_hoist &&
                               !(rw0.kind == RootWord::Const && rw1.kind == RootWord::Const &&
                                 rw2.kind == RootWord::Const) &&
                               in.readable(rw0) && in.readable(rw1) && in.readable(rw2)) {
                        RootSbufUseInfo& rinfo = root_sbuf_uses[rkey];
                        if (rinfo.count == 0) {
                            rinfo.rkey = rkey;
                            rinfo.rw0 = rw0;
                            rinfo.rw1 = rw1;
                            rinfo.rw2 = rw2;
                        }
                        rinfo.count++;
                        if (ins.sub >= 2)
                            rinfo.need_align = true;
                        rinfo.blocks.push_back(b);
                    }
                }
                if (covered_by_entry)
                    continue;
                ValueId s0 = 0, s1 = 0, s2 = 0;
                uint8_t k0 = 0, k1 = 0, k2 = 0;
                if (extract_of_load(ins.args[0], s0, k0) && extract_of_load(ins.args[1], s1, k1) &&
                    extract_of_load(ins.args[2], s2, k2) && s0 == s1 && s0 == s2) {
                    const uint64_t pk = (uint64_t(s0) << 24) | (uint64_t(k0) << 16) | (uint64_t(k1) << 8) | k2;
                    SbufUseInfo& info = sbuf_uses[pk];
                    info.src_load = s0;
                    info.k0 = k0;
                    info.k1 = k1;
                    info.k2 = k2;
                    info.count++;
                    if (ins.sub >= 2)
                        info.need_align = true;
                    info.blocks.push_back(b);
                }
            } else if ((ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt) && !buf_tbuf_format(ins.imm)) {
                if (!in.facts.empty() && resolve_buf_meta(ir, in.facts, 0, 0, 0, ins.args[3]).has_format)
                    continue;
                uint8_t cfmts[2];
                if (small_const_buf_fmts(ir, ins.args[3], cfmts) > 0)
                    continue;
                const RootWord rw3 = extract_root_word(ir, ins.args[3]);
                if ((rw3.kind == RootWord::Ubo || rw3.kind == RootWord::RootArg) && fmt_at_entry(root_word_key(rw3)))
                    continue;
                ValueId s3 = 0;
                uint8_t k3 = 0;
                if (extract_of_load(ins.args[3], s3, k3)) {
                    const uint64_t pk = (uint64_t(s3) << 8) | k3;
                    FmtUseInfo& info = fmt_uses[pk];
                    info.src_load = s3;
                    info.k3 = k3;
                    info.count++;
                    info.blocks.push_back(b);
                }
            }
        }
    }

    auto distinct_block_count = [&](const std::vector<BlockId>& blks) -> uint32_t {
        std::vector<BlockId> u = blks;
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        return uint32_t(u.size());
    };

    auto has_non_dominating_pair = [&](const std::vector<BlockId>& blks) {
        // Uses were collected in RPO. A later use cannot dominate the first.
        return std::any_of(blks.begin() + 1, blks.end(), [&](BlockId b) { return !dom.dominates(blks.front(), b); });
    };

    // 1. Bounded entry-block precompute for the hottest direct-root V# triples with >= 3 non-dominating sibling blocks.
    constexpr size_t kMaxHoistedRootVsharps = 8;
    if (can_root_hoist && !root_sbuf_uses.empty()) {
        out.root_considered = true;
        struct Cand {
            const RootSbufUseInfo* info;
            uint32_t nblks;
        };
        std::vector<Cand> cands;
        for (const auto& [rk, info] : root_sbuf_uses) {
            const uint32_t nb = distinct_block_count(info.blocks);
            if (nb >= 3 && has_non_dominating_pair(info.blocks))
                cands.push_back({&info, nb});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.nblks != b.nblks)
                return a.nblks > b.nblks;
            if (a.info->count != b.info->count)
                return a.info->count > b.info->count;
            return a.info->rkey < b.info->rkey;
        });
        if (cands.size() > kMaxHoistedRootVsharps)
            cands.resize(kMaxHoistedRootVsharps);
        for (const Cand& c : cands) {
            const RootSbufUseInfo& g = *c.info;
            bool fact_has_stride = false;
            uint32_t fact_eff_stride = 1u;
            bool fact_al4 = false;
            if (!in.facts.empty()) {
                const std::span<const RootBufferMetaFact> facts = in.facts;
                uint16_t dw1 = RootBufferMetaFact::kAnyRootDword;
                if (extract_unique_root_dword_u16(ir, g.rw1, dw1) && g.rw1.val >= 4u && ((g.rw1.val - 4u) & 3u) == 0u &&
                    g.rw1.val - 4u + 16u <= 0x10000u &&
                    buf_slot_has_unique_root_dword_origin(ir, uint8_t(g.rw1.blk), uint16_t(g.rw1.val), dw1)) {
                    const RootBufferMetaFact f =
                        lookup_root_buffer_meta(facts, uint8_t(g.rw1.blk), g.rw1.val - 4u, dw1);
                    if (f.field_mask & kBufMetaStride) {
                        fact_has_stride = true;
                        fact_eff_stride = f.stride ? uint32_t(f.stride) : 1u;
                    }
                }
                uint16_t dw0 = RootBufferMetaFact::kAnyRootDword;
                if (extract_unique_root_dword_u16(ir, g.rw0, dw0) && (g.rw0.val & 3u) == 0u &&
                    g.rw0.val + 16u <= 0x10000u &&
                    buf_slot_has_unique_root_dword_origin(ir, uint8_t(g.rw0.blk), uint16_t(g.rw0.val), dw0)) {
                    const RootBufferMetaFact f = lookup_root_buffer_meta(facts, uint8_t(g.rw0.blk), g.rw0.val, dw0);
                    if ((f.field_mask & kBufMetaBaseAlign) && f.base_align >= 4u)
                        fact_al4 = true;
                }
            }
            out.root.push_back({g.rw0, g.rw1, g.rw2, g.need_align, fact_has_stride, fact_eff_stride, fact_al4});
        }
    }

    const auto worthwhile = [&](ValueId load, const std::vector<BlockId>& uses) {
        if (has_non_dominating_pair(uses))
            return true;
        if (!outlined_cfg)
            return false;
        const BlockId def = ir.insts[load].block;
        return std::any_of(uses.begin(), uses.end(),
                           [&](BlockId use) { return dom.dominates(def, use) && loop_depth[def] < loop_depth[use]; });
    };
    for (const auto& [pk, info] : sbuf_uses)
        if (worthwhile(info.src_load, info.blocks))
            out.loads.push_back({info.src_load, info.k0, info.k1, info.k2, info.need_align});
    for (const auto& [pk, info] : fmt_uses)
        if (worthwhile(info.src_load, info.blocks))
            out.fmts.push_back({info.src_load, info.k3});
}

VsharpPlan plan_vsharp(const DescPlanInput& in, const DescPlan& made) {
    VsharpPlan out;
    plan_vsharp_function(in, made, out, nullptr);
    for (const OutlinedFn& fn : in.ir.outlined)
        if (fn.has_ir_block_order())
            plan_vsharp_function(in, made, out, &fn.cfg);
    return out;
}

SbufStatics sbuf_statics(const IrModule& ir, const ResolvedBufMeta& bm, const IrInst& ins, bool plain) {
    SbufStatics st;
    const uint32_t n = ins.sub;
    const KnownBits kb_off = known_bits(ir, ins.extra[0]);
    st.off_is_const = kb_off.is_const();
    st.off_c = (st.off_is_const ? kb_off.value() : 0u) & ~3u;
    st.end64 = uint64_t(st.off_c) + 4u * n;
    st.fact_extent_covers = plain && st.off_is_const && st.end64 <= 0xffffffffull && bm.has_scalar_extent &&
                            bm.scalar_extent_min >= st.end64;
    st.fact_base_align = (plain && bm.has_base_align) ? uint32_t(bm.base_align) : 1u;
    st.direct_fact_fast = st.fact_extent_covers && st.fact_base_align >= 4u;
    uint32_t stride = 0;
    st.stride_const = known_bits(ir, ins.args[1]).field_const(16, 0x3fffu, stride);
    if (!st.stride_const && bm.has_stride) {
        st.stride_const = true;
        stride = bm.stride;
    }
    st.eff_stride = stride ? stride : 1u;
    const KnownBits kb_w2 = known_bits(ir, ins.args[2]);
    st.limit_const = st.stride_const && kb_w2.is_const();
    st.limit64 = st.limit_const ? uint64_t(kb_w2.value()) * uint64_t(st.eff_stride) : 0ull;
    const uint32_t base_align = std::max(known_bits(ir, ins.args[0]).align_bytes(), st.fact_base_align);
    st.w0_aligned4 = base_align >= 4u;
    if (plain && st.w0_aligned4 && st.stride_const && std::has_single_bit(st.eff_stride) && !st.limit_const &&
        !st.fact_extent_covers) {
        // SMEM drops the low two offset bits. If even the last possible byte stays in the record,
        // every component has the same bounds predicate: (offset >> log2(stride)) < NUM_RECORDS.
        const KnownBits word_off = KnownBits::bit_and(kb_off, KnownBits::constant(~3u));
        const uint32_t last_start = ~word_off.zero & (st.eff_stride - 1u);
        if (last_start + 4u * n <= st.eff_stride)
            st.record_load_align = std::min(base_align, word_off.align_bytes());
    }
    return st;
}

SbufUse sbuf_use(const DescPlanInput& in, const DescPlan& plan, ValueId id, const IrInst& ins, bool guarded) {
    (void)id;
    const IrModule& ir = in.ir;
    const bool plain = !(ins.flags & (IF_Glc | IF_Dlc)) && mem_op_is_direct_host(ir, in.direct_addresses, ins);
    const ResolvedBufMeta bm = (!ir.compute_shell && !in.facts.empty())
                                   ? resolve_buf_meta(ir, in.facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3])
                                   : ResolvedBufMeta{};
    const SbufStatics st = sbuf_statics(ir, bm, ins, plain);
    SbufUse u;
    if (plain) {
        uint8_t table = 0;
        uint16_t off = 0, dw = 0;
        std::string s3key;
        if ((!plan.cbv.empty() || !plan.ssbo.empty()) &&
            extract_direct_sbuf_slot(ir, ins.args[0], ins.args[1], ins.args[2], table, off, dw, s3key)) {
            u.st = st;
            for (const CbvUboPlan& p : plan.cbv)
                if (p.s3key == s3key && (!st.off_is_const || st.end64 <= p.declared_bytes)) {
                    u.cbv = &p;
                    return u;
                }
            for (const BufSsboPlan& p : plan.ssbo)
                if (p.s3key == s3key && p.slot.bounds.scalar_reads) {
                    u.ssbo = &p;
                    return u;
                }
        }
        DirectVsharpSlot slot;
        if (!plan.native.empty() && extract_direct_vsharp_slot(ir, in.readable, ins.args, slot))
            for (const NativeSlotPlan& p : plan.native)
                if (!p.texel && p.slot.key == slot.key) {
                    u.own_branch = true;
                    u.witness = &p;
                }
    }
    u.address = true;
    u.guarded = guarded;
    u.st = st;
    u.direct = st.direct_fact_fast;
    u.off_c = st.off_c;
    u.base_align = std::max(known_bits(ir, ins.args[0]).align_bytes(), st.fact_base_align);
    if (st.direct_fact_fast || guarded || st.limit_const || st.fact_extent_covers || st.record_load_align)
        return u;
    u.decode = true;
    u.makes_decode = !(st.stride_const && st.eff_stride == 1u) && !u.own_branch;
    u.align = !st.w0_aligned4 && ins.sub >= 2;
    u.stride_const = st.stride_const;
    u.eff_stride = st.eff_stride;
    return u;
}

void BufBound::know(bool bidx_zero, bool bidx_const, uint32_t bidx_val, uint32_t bidx_umax) {
    m2_known = idx_known = -1;
    if (w2_const)
        m2_known = w2_val != 0 ? 1 : 0;
    if (mode_const == 3) // the count is a byte count there: no index test
        return;
    if (bidx_zero)
        idx_known = m2_known;
    else if (w2_const && w2_val == 0)
        idx_known = 0;
    else if (w2_const && bidx_const)
        idx_known = bidx_val < w2_val ? 1 : 0;
    else if (w2_const && bidx_umax < w2_val)
        idx_known = 1;
}

int8_t BufBound::ok_const(uint64_t end_val) const {
    if (mode_const == 0) {
        if (stride_const) {
            if (boff_const) {
                if (uint64_t(boff_val) + end_val > uint64_t(stride_val))
                    return 0;
                return idx_known;
            }
            if (boff_umax != ~0u && uint64_t(boff_umax) + end_val <= uint64_t(stride_val))
                return idx_known;
        }
        if (idx_known == 0)
            return 0;
        return -1;
    }
    if (mode_const == 1)
        return idx_known;
    if (mode_const == 2)
        return m2_known;
    if (mode_const == 3 && w2_const) {
        if (boff_const && so_const)
            return (uint64_t(boff_val) + uint64_t(so_val) + end_val <= uint64_t(w2_val)) ? 1 : 0;
        if (boff_umax != ~0u && so_umax != ~0u && uint64_t(boff_umax) + uint64_t(so_umax) + end_val <= uint64_t(w2_val))
            return 1;
        if (w2_val == 0 && end_val > 0)
            return 0;
    }
    return -1;
}

BufStatics buf_statics(const IrModule& ir, std::span<const RootBufferMetaFact> facts, const IrInst& ins) {
    BufStatics st;
    BufBound& bd = st.bound;
    const ValueId act_exec = ins.extra[3];
    const KnownBits kb_bidx = known_bits(ir, ins.extra[0], 0, act_exec);
    const KnownBits kb_voff = known_bits(ir, ins.extra[1], 0, act_exec);
    const KnownBits kb_so = known_bits(ir, ins.extra[2], 0, act_exec);
    const KnownBits kb_w1 = known_bits(ir, ins.args[1], 0, act_exec);
    const KnownBits kb_w2 = known_bits(ir, ins.args[2], 0, act_exec);
    const KnownBits kb_w3 = known_bits(ir, ins.args[3], 0, act_exec);
    st.bidx_const = kb_bidx.is_const();
    st.bidx_val = st.bidx_const ? kb_bidx.value() : 0u;
    st.bidx_zero = st.bidx_const && st.bidx_val == 0;
    st.bidx_umax = value_umax(ir, ins.extra[0], kb_bidx, act_exec);
    // the byte offset: the offset operand plus the instruction's own
    const uint32_t imm_off = buf_offset(ins.imm);
    const KnownBits kb_boff = KnownBits::add(kb_voff, KnownBits::constant(imm_off));
    if (kb_voff.is_const()) {
        bd.boff_const = true;
        bd.boff_val = bd.boff_umax = kb_voff.value() + imm_off;
        st.boff_zero = bd.boff_val == 0;
    } else {
        const uint32_t vu = value_umax(ir, ins.extra[1], kb_voff, act_exec);
        bd.boff_umax = (uint64_t(vu) + uint64_t(imm_off) <= 0xffffffffull) ? (vu + imm_off) : ~0u;
    }
    bd.so_const = kb_so.is_const();
    bd.so_val = bd.so_const ? kb_so.value() : 0u;
    st.so_zero = bd.so_const && bd.so_val == 0;
    bd.so_umax = value_umax(ir, ins.extra[2], kb_so, act_exec);
    st.w1_const = kb_w1.is_const();
    st.w1_val = st.w1_const ? kb_w1.value() : 0u;
    st.w3_const = kb_w3.is_const();
    st.w3_val = st.w3_const ? kb_w3.value() : 0u;
    bd.stride_const = kb_w1.field_const(16, 0x3fffu, bd.stride_val);
    uint32_t fld = 0;
    if (kb_w3.field_const(28, 3u, fld))
        bd.mode_const = int(fld);
    if (kb_w3.field_const(12, 0x7fu, fld))
        st.fmt_const = int(fld);
    if (kb_w3.field_const(0, 0xfffu, fld))
        st.dst_sel_const = int(fld);
    const KnownBits kb_w0 = known_bits(ir, ins.args[0], 0, act_exec);
    st.w0_align = kb_w0.align_bytes();
    if (!ir.compute_shell && !facts.empty()) {
        const ResolvedBufMeta bm = resolve_buf_meta(ir, facts, ins.args[0], ins.args[1], ins.args[2], ins.args[3]);
        if (!bd.stride_const && bm.has_stride) {
            bd.stride_const = true;
            bd.stride_val = bm.stride;
            st.from_meta_fact = true;
        }
        if (bd.mode_const < 0 && bm.has_oob_mode) {
            bd.mode_const = int(bm.oob_mode);
            st.from_meta_fact = true;
        }
        if (st.fmt_const < 0 && bm.has_format && (ins.op == Op::BufLoadFmt || ins.op == Op::BufStoreFmt) &&
            !buf_tbuf_format(ins.imm)) {
            st.fmt_const = int(bm.format);
            st.fmt_from_fact = true;
            st.from_meta_fact = true;
        }
        if (bm.has_base_align && bm.base_align > st.w0_align) {
            st.w0_align = bm.base_align;
            st.from_meta_fact = true;
        }
    }
    // A switched-off lane's descriptor may derive from a register never written: it reads with NUM_RECORDS 0, so
    // the count is known only under an exec that is set.
    bool on = false;
    st.exec_always_on = ir.is_const_bool(act_exec, on) && on;
    if (st.exec_always_on && kb_w2.is_const()) {
        bd.w2_const = true;
        bd.w2_val = kb_w2.value();
    }
    bd.know(st.bidx_zero, st.bidx_const, st.bidx_val, st.bidx_umax);
    // The emitted address uses wide arithmetic, but its low bits are the
    // same as those of the wrapping dword arithmetic used for this proof.
    const KnownBits stride =
        bd.stride_const ? KnownBits::constant(bd.stride_val) : KnownBits::bfe_const(kb_w1, 16, 14, false);
    const KnownBits bytes = KnownBits::add(kb_boff, kb_so);
    const KnownBits off = KnownBits::add(KnownBits::mul_low_bits(kb_bidx, stride), bytes);
    // A host alignment fact adds low zero bits. If a specialization
    // contradicts the static descriptor, keep the static bits.
    const KnownBits base =
        (kb_w0.one & (st.w0_align - 1u)) == 0u ? KnownBits{kb_w0.zero | (st.w0_align - 1u), kb_w0.one} : kb_w0;
    st.off_align4 = off.align_bytes() >= 4u;
    st.boff_so_align4 = bytes.align_bytes() >= 4u;
    st.addr_align = KnownBits::add(base, off).align_bytes();
    return st;
}

uint32_t fmt_load_sites(const IrModule& ir) {
    uint32_t sites = 0;
    const auto count = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        for (ValueId v : ir.blocks[b].body) {
            const IrInst& ins = ir.insts[v];
            sites += !(ins.flags & IF_Dead) && ins.op == Op::BufLoadFmt && !(ins.flags & IF_D16) &&
                     !buf_tbuf_format(ins.imm);
        }
    };
    for (BlockId b : ir.rpo)
        if (!ir.blocks[b].dead)
            count(b);
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            count(b);
    return sites;
}

BufUse buf_use(const DescPlanInput& in, const DescPlan& plan, ValueId id, const IrInst& ins, bool guard_var,
               uint32_t fmt_sites) {
    (void)id;
    const IrModule& ir = in.ir;
    const BufStatics st = buf_statics(ir, in.facts, ins);
    const bool plain = !(ins.flags & (IF_Glc | IF_Dlc)) && mem_op_is_direct_host(ir, in.direct_addresses, ins);
    const bool u16 = (ins.flags & IF_Short16) != 0, d16 = (ins.flags & IF_D16) != 0;
    // The access's exec: a store or an atomic under one that is not known set is written in a branch.
    const ValueId exec = ins.extra[3];
    bool set = false;
    const bool exec_branch =
        guard_var || !(!exec || (ir.is_const_bool(exec, set) && set) || is_native_pixel_wqm_entry_b1(ir, exec));
    // The native bindings (the slot planners'): a storage block serves the whole access; a witnessed one leaves
    // the address as the fallback, in a branch.
    const auto ssbo = [&]() -> const BufSsboPlan* {
        uint8_t table = 0;
        uint16_t off = 0, dw = 0;
        std::string s3key;
        if (!plan.ssbo.empty() &&
            extract_direct_buf4_slot(ir, ins.args[0], ins.args[1], ins.args[2], ins.args[3], table, off, dw, s3key))
            for (const BufSsboPlan& p : plan.ssbo)
                if (p.s3key == s3key && p.slot.bounds.vector_end != 0)
                    return &p;
        return nullptr;
    };
    const auto witness = [&](bool texel) -> const NativeSlotPlan* {
        DirectVsharpSlot slot;
        if (!plan.native.empty() && extract_direct_vsharp_slot(ir, in.readable, ins.args, slot))
            for (const NativeSlotPlan& p : plan.native)
                if (p.texel == texel && p.slot.key == slot.key)
                    return &p;
        return nullptr;
    };
    const auto here = [](bool branch) { return branch ? DescRead::Taken : DescRead::Made; };
    BufUse u;
    switch (ins.op) {
    case Op::BufLoad:
        if (!u16 && plain) {
            if ((u.ssbo = ssbo()))
                return u;
            u.witness = witness(false);
            u.base = here(u.witness != nullptr);
        } else {
            u.base = DescRead::Made;
        }
        return u;
    case Op::BufStore: {
        bool branch = exec_branch;
        if (!u16 && plain) {
            if (const BufSsboPlan* p = ssbo(); p && p->writable) {
                u.ssbo = p;
                return u;
            }
            if (const NativeSlotPlan* w = witness(false); w && w->need_rw) {
                branch = u.witnessed = true;
                u.witness = w;
            }
        }
        u.base = here(branch);
        return u;
    }
    case Op::BufAtomic:
        u.base = here(exec_branch);
        return u;
    case Op::BufLoadFmt:
    case Op::BufStoreFmt: {
        const bool load = ins.op == Op::BufLoadFmt;
        if (load && buf_tbuf_format(ins.imm)) { // a format of its own: the address by the host's facts only
            u.base = st.from_meta_fact ? DescRead::Made : DescRead::None;
            u.way = BufUse::Fmt::Own;
            return u;
        }
        bool branch = !load && exec_branch;
        if (!d16 && plain && st.boff_zero && st.so_zero)
            if (const NativeSlotPlan* w = witness(true); w && (load || w->need_rw)) {
                branch = true;
                u.witness = w;
            }
        uint8_t* const fmts = u.fmts;
        const int n =
            st.fmt_const >= 0 ? (fmts[0] = uint8_t(st.fmt_const), 1) : small_const_buf_fmts(ir, ins.args[3], fmts);
        const auto valid = [](uint8_t f) { return f >= 1 && f < 78; };
        const bool known = n > 0 && valid(fmts[0]) && (n == 1 || valid(fmts[1]));
        if ((st.fmt_from_fact && st.fmt_const >= 0) || (known && n == 1)) {
            u.base = valid(fmts[0]) ? here(branch) : DescRead::None;
            u.way = BufUse::Fmt::Known;
        } else if (known && n == 2) {
            u.base = DescRead::Taken; // each format in an arm of its own
            u.way = BufUse::Fmt::OneOfTwo;
        } else {
            uint32_t w3 = 0;
            u.fmt = ir.is_const32(ins.args[3], w3) ? DescRead::None : here(branch); // a constant's is a constant
            // the general decode: a function (always for a store), or in line with the address
            const bool function = !load || d16 || fmt_sites > kFmtLoadsOutOfLine;
            u.base = function ? DescRead::None : here(branch);
            u.way = function ? BufUse::Fmt::Function : BufUse::Fmt::Inline;
        }
        return u;
    }
    default:
        return u;
    }
}

bool DescPlan::slot_covered(const std::string& s3key) const {
    for (const CbvUboPlan& p : cbv)
        if (p.s3key == s3key)
            return true;
    for (const BufSsboPlan& p : ssbo)
        if (p.s3key == s3key)
            return true;
    for (const NativeSlotPlan& p : native)
        if (!p.texel &&
            root_word_key(p.slot.rw[0]) + "|" + root_word_key(p.slot.rw[1]) + "|" + root_word_key(p.slot.rw[2]) ==
                s3key)
            return true;
    return false;
}

// The slot planners first, each knowing what the one before took; then the guards, for what none of them serves;
// then the words decoded at the head of the body; then the precomputes, for what none of those covers.
DescPlan make_desc_plan(const DescPlanInput& in) {
    DescPlan p;
    p.cbv = plan_cbv_ubo_slots(in);
    p.ssbo = plan_buf_ssbo_slots(in, p.cbv);
    p.native = plan_native_buffer_slots(in, p.cbv, p.ssbo);
    p.guards = plan_sbuf_guards(in, [&](const std::string& key) { return p.slot_covered(key); });
    p.fmt_records = plan_fmt_records(in);
    p.image_classes = plan_image_classes(in);
    p.vsharp = plan_vsharp(in, p);
    return p;
}

} // namespace xlat::ir::mem
