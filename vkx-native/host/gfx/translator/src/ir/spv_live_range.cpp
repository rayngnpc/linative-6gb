// Step 8d: Pressure-gated live-range shortening over emitted SPIR-V functions — module metadata, per-function
// CFG/dom/loop/hazard/liveness analysis, shared placement helpers, and subpass driver.
#include "spv_live_range_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

namespace live_range_detail {

namespace {

bool is_ssbo_aliasing_sc(uint32_t sc) {
    return sc != spv::Function && sc != spv::Private && sc != spv::Workgroup && sc != spv::Output;
}

bool is_any_atomic_op(uint16_t op) {
    return (op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) || op == 5614u || op == 5615u || op == 6035u;
}

} // namespace

bool is_remat_alu_op(uint16_t op) {
    switch (op) {
    case spv::OpBitcast:
    case spv::OpCompositeExtract:
    case spv::OpCompositeConstruct:
    case spv::OpVectorShuffle:
    case OpCompositeInsert:
    case spv::OpConvertUToPtr:
    case spv::OpAccessChain:
    case OpInBoundsAccessChain:
    case spv::OpUConvert:
    case OpSConvert:
    case OpFConvert:
    case spv::OpConvertUToF:
    case OpConvertSToF:
    case OpConvertFToU:
    case OpConvertFToS:
    case spv::OpNot:
    case spv::OpLogicalNot:
    case OpSNegate:
    case spv::OpFNegate:
    case spv::OpIAdd:
    case spv::OpISub:
    case spv::OpIMul:
    case OpIAddCarry:
    case OpISubBorrow:
    case OpUMulExtended:
    case OpSMulExtended:
    case spv::OpBitwiseAnd:
    case spv::OpBitwiseOr:
    case spv::OpBitwiseXor:
    case spv::OpShiftRightLogical:
    case spv::OpShiftRightArithmetic:
    case spv::OpShiftLeftLogical:
    case spv::OpBitFieldUExtract:
    case OpBitFieldSExtract:
    case OpBitFieldInsert:
    case OpBitReverse:
    case spv::OpBitCount:
    case spv::OpIEqual:
    case spv::OpINotEqual:
    case spv::OpUGreaterThan:
    case spv::OpUGreaterThanEqual:
    case spv::OpULessThan:
    case spv::OpULessThanEqual:
    case OpSGreaterThan:
    case OpSGreaterThanEqual:
    case OpSLessThan:
    case OpSLessThanEqual:
    case spv::OpLogicalEqual:
    case spv::OpLogicalNotEqual:
    case spv::OpLogicalAnd:
    case spv::OpLogicalOr:
    case spv::OpSelect:
        return true;
    default:
        return false;
    }
}

LiveRangeModuleState::LiveRangeModuleState(spv::Module& mod, uint32_t glsl_ext,
                                           const std::vector<uint8_t>& init_var_volatile,
                                           const std::vector<uint8_t>& init_var_written)
    : m(mod), glsl_ext_id(glsl_ext) {
    scan_entry_models();
    div_loop_live_thr = is_fragment_mod ? 88u : 96u;
    hot_tot_thr = is_fragment_mod ? 96u : 100u;
    hot_loop_tot_thr = div_loop_live_thr;
    hot_peak_thr = is_fragment_mod ? 104u : 108u;

    // Scan annotations and globals ONCE before subpasses (shorten_loop_live_ranges never modifies m.globals or
    // m.annots).
    const uint32_t init_b = m.bound;
    is_immut_var.assign(init_b, 0);
    is_ssbo_var.assign(init_b, 0);
    int_ty_words.assign(init_b, 1);
    ty_words.assign(init_b, 1);
    base_id_ty.assign(init_b, 0);
    ptr_pointee.assign(init_b, 0);
    ptr_ty_sc.assign(init_b, ~0u);
    type_buf_blk.assign(init_b, 0);
    deco_any.assign(init_b, 0);
    deco_no_contract.assign(init_b, 0);
    var_vol.assign(init_b, 0);
    var_nonwritable.assign(init_b, 0);
    struct_m0_nonwritable.assign(init_b, 0);
    struct_m0_vol.assign(init_b, 0);
    for (size_t i = 0; i < init_var_volatile.size() && i < init_b; i++)
        var_vol[i] = init_var_volatile[i];

    scan_debug_names(init_b);
    scan_annots(init_b);
    scan_globals(init_b, init_var_written);
    id_ty = base_id_ty;
}

// Detect whether all entry points in this module are Fragment (ExecutionModel::Fragment = 4).
void LiveRangeModuleState::scan_entry_models() {
    uint32_t ep_cnt = 0;
    bool all_frag = true;
    for (size_t i = 0; i < m.entries.size();) {
        const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
        if (!wc || i + wc > m.entries.size())
            break;
        if (op == spv::OpEntryPoint && wc >= 4) {
            ep_cnt++;
            if (m.entries[i + 1] != 4u)
                all_frag = false;
        }
        i += wc;
    }
    is_fragment_mod = (ep_cnt > 0 && all_frag);
}

// Locate pure helper `xlat.mem.fmt_meta` (1-arg immutable descriptor metadata unpack, 64-bit / 2 VGPRs) so
// Step 8d can sink or rematerialize entry-hoisted fmt_meta calls under high register pressure.
void LiveRangeModuleState::scan_debug_names(uint32_t init_b) {
    for (size_t i = 0; i < m.debug.size();) {
        const uint32_t wc = m.debug[i] >> 16, op = m.debug[i] & 0xffff;
        if (!wc || i + wc > m.debug.size())
            break;
        if (op == spv::OpName && wc >= 3 && m.debug[i + 1] < init_b &&
            strcmp(reinterpret_cast<const char*>(&m.debug[i + 2]), "xlat.mem.fmt_meta") == 0) {
            fmt_meta_fn_id = m.debug[i + 1];
            break;
        }
        i += wc;
    }
}

void LiveRangeModuleState::scan_annots(uint32_t init_b) {
    for (size_t i = 0; i < m.annots.size();) {
        const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
        if (!wc || i + wc > m.annots.size())
            break;
        if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < init_b) {
            const uint32_t tgt = m.annots[i + 1], dec = m.annots[i + 2];
            if (dec == spv::DecNoContraction)
                deco_no_contract[tgt] = 1;
            else
                deco_any[tgt] = 1;
            if (dec == DecVolatile || dec == DecCoherent)
                var_vol[tgt] = 1;
            else if (dec == DecBufferBlock)
                type_buf_blk[tgt] = 1;
            else if (dec == spv::DecNonWritable)
                var_nonwritable[tgt] = 1;
            else if (dec == spv::DecBuiltIn && wc >= 4 && m.annots[i + 3] == BuiltInHelperInvocation)
                var_vol[tgt] = 1;
        } else if (op == spv::OpMemberDecorate && wc >= 4 && m.annots[i + 1] < init_b && m.annots[i + 2] == 0u) {
            const uint32_t st = m.annots[i + 1], dec = m.annots[i + 3];
            if (dec == spv::DecNonWritable)
                struct_m0_nonwritable[st] = 1;
            else if (dec == DecVolatile || dec == DecCoherent)
                struct_m0_vol[st] = 1;
        }
        i += wc;
    }
}

void LiveRangeModuleState::scan_globals(uint32_t init_b, const std::vector<uint8_t>& init_var_written) {
    for (size_t i = 0; i < m.globals.size();) {
        const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
        if (!wc || i + wc > m.globals.size())
            break;
        if (op == spv::OpTypeInt && wc >= 4 && m.globals[i + 1] < init_b) {
            const uint32_t w = m.globals[i + 2] > 32 ? 2u : 1u;
            int_ty_words[m.globals[i + 1]] = uint8_t(w);
            ty_words[m.globals[i + 1]] = w;
        } else if (op == spv::OpTypeFloat && wc >= 3 && m.globals[i + 1] < init_b) {
            ty_words[m.globals[i + 1]] = m.globals[i + 2] > 32 ? 2u : 1u;
        } else if (op == spv::OpTypeVector && wc >= 4 && m.globals[i + 1] < init_b && m.globals[i + 2] < init_b) {
            ty_words[m.globals[i + 1]] = ty_words[m.globals[i + 2]] * m.globals[i + 3];
        } else if (op == spv::OpTypeStruct && wc >= 3 && m.globals[i + 1] < init_b) {
            uint32_t sum = 0;
            for (uint32_t k = 2; k < wc; k++)
                sum += m.globals[i + k] < init_b ? ty_words[m.globals[i + k]] : 1u;
            ty_words[m.globals[i + 1]] = std::max(1u, sum);
        } else if (op == spv::OpTypePointer && wc >= 4 && m.globals[i + 1] < init_b) {
            ptr_ty_sc[m.globals[i + 1]] = m.globals[i + 2];
            ptr_pointee[m.globals[i + 1]] = m.globals[i + 3];
            if (m.globals[i + 2] == spv::PhysicalStorageBuffer)
                any_ssbo_var = true;
        } else if (((op >= spv::OpConstantTrue && op <= OpConstantNull) ||
                    (op >= OpSpecConstantTrue && op <= OpSpecConstantOp)) &&
                   wc >= 3 && m.globals[i + 2] < init_b) {
            base_id_ty[m.globals[i + 2]] = m.globals[i + 1];
        } else if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < init_b) {
            const uint32_t pty = m.globals[i + 1], vid = m.globals[i + 2], sc = m.globals[i + 3];
            base_id_ty[vid] = pty;
            const uint32_t pt = pty < init_b ? ptr_pointee[pty] : 0u;
            const bool bb_vol = pt < init_b && type_buf_blk[pt];
            const bool written = vid < init_var_written.size() ? (init_var_written[vid] != 0) : true;
            if (!var_vol[vid] && !bb_vol &&
                (sc == spv::PushConstant || sc == spv::UniformConstant ||
                 ((sc == spv::Uniform || sc == spv::Private) && !written)))
                is_immut_var[vid] = 1;
            if (sc == spv::StorageBuffer && !var_vol[vid] && !bb_vol && !written &&
                !(pt < init_b && struct_m0_vol[pt]) &&
                (var_nonwritable[vid] || (pt < init_b && struct_m0_nonwritable[pt]))) {
                is_immut_var[vid] = 1;
                is_ssbo_var[vid] = 1;
                any_ssbo_var = true;
            }
        }
        i += wc;
    }
}

bool LiveRangeModuleState::is_cheap_div_fp_or_glsl(uint16_t op, const uint32_t* w, uint32_t wc) const {
    if (op == spv::OpFAdd || op == spv::OpFSub || op == spv::OpFMul || op == spv::OpFmaKHR || op == OpIsNan ||
        op == OpIsInf || (op >= OpFOrdEqual && op <= OpFUnordGreaterThanEqual))
        return true;
    if (op == spv::OpExtInst && wc >= 5 && glsl_ext_id != 0 && w[3] == glsl_ext_id) {
        switch (w[4]) {
        case 4:  // FAbs
        case 5:  // SAbs
        case 37: // FMin
        case 38: // UMin
        case 39: // SMin
        case 40: // FMax
        case 41: // UMax
        case 42: // SMax
        case 43: // FClamp
        case 44: // UClamp
        case 45: // SClamp
        case 46: // FMix
        case 50: // Fma
        case 58: // PackHalf2x16
        case 62: // UnpackHalf2x16
        case 79: // NMin
        case 80: // NMax
        case 81: // NClamp
            return true;
        default:
            return false;
        }
    }
    return false;
}

bool LiveRangeModuleState::inst_is_ssbo_hazard(uint16_t op, const uint32_t* w, uint32_t wc,
                                               const std::vector<uint32_t>& cur_id_ty,
                                               const std::vector<uint8_t>& fn_haz) const {
    if (op == spv::OpControlBarrier || op == OpMemoryBarrier || op == 63u /* OpCopyMemory */ ||
        op == 64u /* OpCopyMemorySized */ || op == 99u /* OpImageWrite */ || op == 318u /* OpAtomicFlagTestAndSet */ ||
        op == 319u /* OpAtomicFlagClear */)
        return true;
    if (op == spv::OpStore && wc >= 2) {
        const uint32_t ptr = w[1];
        const uint32_t pty = ptr < cur_id_ty.size() ? cur_id_ty[ptr] : 0u;
        const uint32_t sc = pty < ptr_ty_sc.size() ? ptr_ty_sc[pty] : ~0u;
        return is_ssbo_aliasing_sc(sc);
    }
    if (is_any_atomic_op(op)) {
        const uint32_t ptr_idx = (op == spv::OpAtomicStore) ? 1u : 3u;
        const uint32_t ptr = wc > ptr_idx ? w[ptr_idx] : 0u;
        const uint32_t pty = ptr < cur_id_ty.size() ? cur_id_ty[ptr] : 0u;
        const uint32_t sc = pty < ptr_ty_sc.size() ? ptr_ty_sc[pty] : ~0u;
        return is_ssbo_aliasing_sc(sc);
    }
    if (op == spv::OpFunctionCall && wc >= 4) {
        const uint32_t callee = w[3];
        return callee >= fn_haz.size() || fn_haz[callee] != 0;
    }
    return false;
}

// Inter-procedural hazard summary for NonWritable StorageBuffer loads (barriers, StorageBuffer/PSB stores or
// atomics, or calls into functions containing any of them). Invariant across 8d subpasses.
void LiveRangeModuleState::build_fn_mem_hazards(uint32_t init_b) {
    fn_has_mem_hazard.assign(init_b, 0);
    std::vector<uint8_t> fn_defined(init_b, 0);
    std::vector<uint32_t> scan_id_ty = base_id_ty;
    const std::vector<FnSpan> init_funcs = collect_spv_funcs(m.code);
    for (const FnSpan& fn : init_funcs) {
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpFunction && wc >= 3 && m.code[i + 2] < init_b)
                fn_defined[m.code[i + 2]] = 1;
            if (has_result_id(op) && wc >= 3 && m.code[i + 2] < init_b)
                scan_id_ty[m.code[i + 2]] = m.code[i + 1];
            i += wc;
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> call_edges;
    const std::vector<uint8_t> empty_haz;
    for (const FnSpan& fn : init_funcs) {
        uint32_t fid = 0;
        for (size_t i = fn.start; i < fn.end;) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > fn.end)
                break;
            if (op == spv::OpFunction && wc >= 3 && m.code[i + 2] < init_b) {
                fid = m.code[i + 2];
            } else if (fid) {
                if (op == spv::OpFunctionCall && wc >= 4) {
                    const uint32_t callee = m.code[i + 3];
                    if (callee >= init_b || !fn_defined[callee])
                        fn_has_mem_hazard[fid] = 1;
                    else
                        call_edges.push_back({fid, callee});
                } else if (inst_is_ssbo_hazard(op, &m.code[i], wc, scan_id_ty, empty_haz)) {
                    fn_has_mem_hazard[fid] = 1;
                }
            }
            i += wc;
        }
    }
    for (bool ch = !call_edges.empty(); ch;) {
        ch = false;
        for (const auto& [caller, callee] : call_edges) {
            if (fn_has_mem_hazard[callee] && !fn_has_mem_hazard[caller]) {
                fn_has_mem_hazard[caller] = 1;
                ch = true;
            }
        }
    }
}

void LiveRangeModuleState::resize_for_bound(uint32_t cur_b) {
    if (cur_b > is_immut_var.size()) {
        is_immut_var.resize(cur_b, 0);
        is_ssbo_var.resize(cur_b, 0);
        int_ty_words.resize(cur_b, 1);
        ty_words.resize(cur_b, 1);
        deco_any.resize(cur_b, 0);
        deco_no_contract.resize(cur_b, 0);
        id_ty.resize(cur_b, 0);
    }
}

void LiveRangeModuleState::clone_no_contract(uint32_t orig_id, uint32_t nid) {
    if (orig_id < deco_no_contract.size() && deco_no_contract[orig_id]) {
        if (nid >= deco_no_contract.size())
            deco_no_contract.resize(size_t(nid) + 1u, 0);
        deco_no_contract[nid] = 1;
        spv::Module::put(m.annots, spv::OpDecorate, {nid, spv::DecNoContraction});
    }
}

LiveRangeShortener::LiveRangeShortener(LiveRangeModuleState& state, SubpassKind subpass_kind, uint32_t bound,
                                       std::vector<int32_t>& block_of_label)
    : ms(state), kind(subpass_kind), cur_b(bound), blk_of(block_of_label) {}

LiveRangeShortener::~LiveRangeShortener() {
    for (uint32_t l : flbls)
        blk_of[l] = -1;
}

bool LiveRangeShortener::collect_blocks_and_cfg(const FnSpan& fn) {
    uint32_t fn_defs = 0;
    for (size_t i = fn.start; i < fn.end;) {
        const uint32_t wc = ms.m.code[i] >> 16, op = ms.m.code[i] & 0xffff;
        if (!wc || i + wc > fn.end)
            break;
        if (op == spv::OpLabel && wc >= 2 && ms.m.code[i + 1] < cur_b) {
            if (!bspans.empty())
                bspans.back().end = i;
            blk_of[ms.m.code[i + 1]] = int32_t(bspans.size());
            flbls.push_back(ms.m.code[i + 1]);
            bspans.push_back({i, fn.end});
        } else if (op == spv::OpFunctionEnd && !bspans.empty()) {
            bspans.back().end = i;
        } else if (has_result_id(uint16_t(op)) && wc >= 3 && ms.m.code[i + 2] < cur_b) {
            ms.id_ty[ms.m.code[i + 2]] = ms.m.code[i + 1];
            fn_defs++;
        }
        i += wc;
    }
    nb = bspans.size();
    if (nb < 2 || (kind == SubpassKind::NonLoopRemat && (nb < 3 || fn_defs < kHotUrWords / 2u)) ||
        (kind == SubpassKind::UnifLoopRemat && fn_defs < kHotUrLoopWords / 2u))
        return false;

    // Build CFG edges directly from block terminators (deferring per-instruction copies until needed).
    succ.assign(nb, {});
    pred.assign(nb, {});
    for (size_t b = 0; b < nb; b++) {
        size_t last_off = bspans[b].start;
        uint32_t last_wc = 0;
        for (size_t i = bspans[b].start; i < bspans[b].end;) {
            const uint32_t wc = ms.m.code[i] >> 16;
            if (!wc || i + wc > bspans[b].end)
                break;
            last_off = i;
            last_wc = wc;
            i += wc;
        }
        if (!last_wc)
            continue;
        for_each_term_target(&ms.m.code[last_off], last_wc, ms.id_ty, ms.int_ty_words, [&](uint32_t lbl) {
            if (lbl < cur_b && blk_of[lbl] >= 0) {
                const uint32_t t = uint32_t(blk_of[lbl]);
                if (std::find(succ[b].begin(), succ[b].end(), t) == succ[b].end()) {
                    succ[b].push_back(t);
                    pred[t].push_back(uint32_t(b));
                }
            }
        });
    }
    dom = build_dom_tree(nb, succ, pred);
    return true;
}

void LiveRangeShortener::find_natural_loops() {
    hdr_to_loop.assign(nb, -1);
    for (uint32_t b : dom.order) {
        for (uint32_t h : succ[b]) {
            if (!dom.dominates(int32_t(h), int32_t(b)))
                continue;
            int32_t li = hdr_to_loop[h];
            if (li < 0) {
                li = int32_t(loops.size());
                hdr_to_loop[h] = li;
                NatLoop nl;
                nl.hdr = h;
                nl.in_loop.assign(nb, 0);
                nl.in_loop[h] = 1;
                loops.push_back(std::move(nl));
            }
            loops[size_t(li)].latches.push_back(b);
        }
    }
}

// Check cross-block word budget directly from m.code before allocating per-instruction InstWords.
bool LiveRangeShortener::check_pre_xblk_pressure() const {
    const bool is_unif = (kind == SubpassKind::UnifLoopRemat);
    const uint32_t pre_tot_thr = is_unif ? ms.hot_loop_tot_thr : ms.hot_tot_thr;
    const uint32_t pre_ur_thr = is_unif ? kHotUrLoopWords : kHotUrWords;
    std::vector<int32_t> pre_def_blk(cur_b, -1);
    std::vector<uint8_t> pre_xblk(cur_b, 0);
    for (size_t b = 0; b < nb; b++) {
        if (dom.rpo_num[b] < 0)
            continue;
        for (size_t i = bspans[b].start; i < bspans[b].end;) {
            const uint32_t wc = ms.m.code[i] >> 16;
            const uint16_t op = uint16_t(ms.m.code[i] & 0xffff);
            if (!wc || i + wc > bspans[b].end)
                break;
            if (has_result_id(op) && wc >= 3 && ms.m.code[i + 2] < cur_b)
                pre_def_blk[ms.m.code[i + 2]] = int32_t(b);
            i += wc;
        }
    }
    uint32_t pre_n_xblk = 0, pre_xblk_words = 0;
    auto mark_pre_xblk = [&](uint32_t v) {
        if (v < cur_b && pre_def_blk[v] >= 0 && !pre_xblk[v]) {
            pre_xblk[v] = 1;
            pre_n_xblk++;
            const uint32_t ty = ms.id_ty[v];
            pre_xblk_words += ty < cur_b ? ms.ty_words[ty] : 1u;
        }
    };
    for (size_t b = 0; b < nb; b++) {
        if (dom.rpo_num[b] < 0)
            continue;
        for (size_t i = bspans[b].start; i < bspans[b].end;) {
            const uint32_t wc = ms.m.code[i] >> 16;
            const uint16_t op = uint16_t(ms.m.code[i] & 0xffff);
            if (!wc || i + wc > bspans[b].end)
                break;
            if (op == spv::OpPhi && wc >= 5) {
                for (uint32_t k = 3; k + 1 < wc; k += 2) {
                    const uint32_t pl = ms.m.code[i + k + 1];
                    const int32_t pb = pl < cur_b ? blk_of[pl] : -1;
                    if (pb >= 0 && dom.rpo_num[size_t(pb)] >= 0)
                        mark_pre_xblk(ms.m.code[i + k]);
                }
            } else {
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t v = ms.m.code[i + k];
                    if (v < cur_b && pre_def_blk[v] >= 0 && pre_def_blk[v] != int32_t(b))
                        mark_pre_xblk(v);
                });
            }
            i += wc;
        }
    }
    return pre_n_xblk != 0 && (pre_n_xblk >= pre_tot_thr || pre_xblk_words >= pre_ur_thr);
}

void LiveRangeShortener::copy_block_insts_and_loop_depths() {
    binsts.resize(nb);
    for (size_t b = 0; b < nb; b++) {
        auto& bi = binsts[b];
        for (size_t i = bspans[b].start; i < bspans[b].end;) {
            const uint32_t wc = ms.m.code[i] >> 16;
            if (!wc || i + wc > bspans[b].end)
                break;
            InstWord iw;
            iw.w.assign(ms.m.code.begin() + ptrdiff_t(i), ms.m.code.begin() + ptrdiff_t(i + wc));
            bi.push_back(std::move(iw));
            i += wc;
        }
    }
    loop_depth.assign(nb, 0);
    for (NatLoop& nl : loops) {
        std::vector<uint32_t> wl;
        for (uint32_t lat : nl.latches) {
            if (!nl.in_loop[lat]) {
                nl.in_loop[lat] = 1;
                wl.push_back(lat);
            }
        }
        while (!wl.empty()) {
            const uint32_t u = wl.back();
            wl.pop_back();
            for (uint32_t p : pred[u]) {
                if (dom.rpo_num[p] >= 0 && !nl.in_loop[p]) {
                    nl.in_loop[p] = 1;
                    wl.push_back(p);
                }
            }
        }
        for (uint32_t b : dom.order)
            if (nl.in_loop[b])
                loop_depth[b]++;
    }
}

void LiveRangeShortener::ensure_loop_reach(NatLoop& nl) {
    if (!nl.after_reach.empty())
        return;
    std::vector<uint32_t> rwl;
    nl.after_reach.assign(nb, 0);
    for (uint32_t b : dom.order) {
        if (!nl.in_loop[b])
            continue;
        for (uint32_t s : succ[b]) {
            if (dom.rpo_num[s] >= 0 && !nl.in_loop[s] && !nl.after_reach[s]) {
                nl.after_reach[s] = 1;
                rwl.push_back(s);
            }
        }
    }
    while (!rwl.empty()) {
        const uint32_t u = rwl.back();
        rwl.pop_back();
        for (uint32_t s : succ[u]) {
            if (dom.rpo_num[s] >= 0 && !nl.after_reach[s]) {
                nl.after_reach[s] = 1;
                rwl.push_back(s);
            }
        }
    }
    // Backward reachability to nl.hdr WITHOUT traversing backedges of enclosing outer loops
    // (so an inner loop's own exit block inside the same outer loop is recognized as post-loop!).
    nl.can_reach_hdr.assign(nb, 0);
    nl.can_reach_hdr[nl.hdr] = 1;
    rwl.push_back(nl.hdr);
    while (!rwl.empty()) {
        const uint32_t u = rwl.back();
        rwl.pop_back();
        const int32_t oli = hdr_to_loop[u];
        const bool is_outer_hdr = (oli >= 0 && u != nl.hdr && loops[size_t(oli)].in_loop[nl.hdr]);
        for (uint32_t p : pred[u]) {
            if (dom.rpo_num[p] < 0 || nl.can_reach_hdr[p])
                continue;
            if (is_outer_hdr && loops[size_t(oli)].in_loop[p])
                continue;
            nl.can_reach_hdr[p] = 1;
            rwl.push_back(p);
        }
    }
}

// Record every local SSA definition (excluding OpLabel and OpVariable) and propagate immutable pointer
// provenance (both constant- and dynamic-indexed OpAccessChain from immutable globals).
void LiveRangeShortener::collect_defs_and_immut_ptrs() {
    def_blk.assign(cur_b, -1);
    def_pos.assign(cur_b, 0);
    is_immut_ptr.assign(cur_b, 0);
    is_ssbo_ptr.assign(cur_b, 0);
    is_psb_ptr.assign(cur_b, 0);
    for (uint32_t id = 1; id < cur_b; id++) {
        if (ms.is_immut_var[id])
            is_immut_ptr[id] = 1;
        if (ms.is_ssbo_var[id])
            is_ssbo_ptr[id] = 1;
    }

    for (uint32_t b : dom.order) {
        const auto& bi = binsts[b];
        for (uint32_t idx = 0; idx < bi.size(); idx++) {
            const InstWord& iw = bi[idx];
            const uint16_t op = iw.op();
            const uint32_t rid = iw.rid();
            if (!rid || rid >= cur_b || op == spv::OpLabel || op == spv::OpVariable)
                continue;
            def_blk[rid] = int32_t(b);
            def_pos[rid] = idx;
            def_order.push_back(rid);
            if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == spv::OpRawAccessChainNV) &&
                iw.wc() >= 4 && !ms.deco_any[rid]) {
                const uint32_t base = iw.w[3];
                if (base < cur_b && is_immut_ptr[base])
                    is_immut_ptr[rid] = 1;
                if (base < cur_b && is_ssbo_ptr[base])
                    is_ssbo_ptr[rid] = 1;
                if (base < cur_b && is_psb_ptr[base])
                    is_psb_ptr[rid] = 1;
            } else if (op == spv::OpConvertUToPtr && iw.wc() >= 4 && !ms.deco_any[rid]) {
                const uint32_t pty = iw.w[1];
                if (pty < ms.ptr_ty_sc.size() && ms.ptr_ty_sc[pty] == spv::PhysicalStorageBuffer) {
                    is_immut_ptr[rid] = 1;
                    is_ssbo_ptr[rid] = 1;
                    is_psb_ptr[rid] = 1;
                }
            }
        }
    }
    topo_rank.assign(cur_b, 0);
    for (uint32_t r = 0; r < def_order.size(); r++)
        topo_rank[def_order[r]] = r;
}

void LiveRangeShortener::build_ssbo_hazards() {
    if (!ms.any_ssbo_var || ssbo_hazards_built)
        return;
    ssbo_hazards_built = true;
    if (ms.fn_has_mem_hazard.empty())
        ms.build_fn_mem_hazards(uint32_t(ms.base_id_ty.size()));
    blk_has_hazard.assign(nb, 0);
    blk_last_hazard.assign(nb, -1);
    can_reach_from_hazard.assign(nb, 0);
    hz_stamp.assign(nb, 0);
    std::vector<uint32_t> fwd_wl;
    for (uint32_t b : dom.order) {
        const auto& bi = binsts[b];
        for (uint32_t idx = 0; idx < bi.size(); idx++) {
            if (ms.inst_is_ssbo_hazard(bi[idx].op(), bi[idx].w.data(), bi[idx].wc(), ms.id_ty, ms.fn_has_mem_hazard)) {
                blk_has_hazard[b] = 1;
                blk_last_hazard[b] = int32_t(idx);
            }
        }
        if (blk_has_hazard[b]) {
            for (uint32_t s : succ[b]) {
                if (dom.rpo_num[s] >= 0 && !can_reach_from_hazard[s]) {
                    can_reach_from_hazard[s] = 1;
                    fwd_wl.push_back(s);
                }
            }
        }
    }
    for (size_t qi = 0; qi < fwd_wl.size(); qi++) {
        const uint32_t u = fwd_wl[qi];
        for (uint32_t s : succ[u]) {
            if (dom.rpo_num[s] >= 0 && !can_reach_from_hazard[s]) {
                can_reach_from_hazard[s] = 1;
                fwd_wl.push_back(s);
            }
        }
    }
}

bool LiveRangeShortener::no_ssbo_hazard(uint32_t db, uint32_t dp, uint32_t tb) {
    if (!ms.any_ssbo_var)
        return true;
    if (!ssbo_hazards_built)
        build_ssbo_hazards();
    if (blk_last_hazard[db] > int32_t(dp) || blk_has_hazard[tb])
        return false;
    if (!can_reach_from_hazard[tb])
        return true;
    const uint64_t key = (uint64_t(db) << 32) | uint64_t(tb);
    if (auto it = ssbo_safe_cache.find(key); it != ssbo_safe_cache.end())
        return it->second != 0;
    ++hz_epoch;
    hz_wl.clear();
    bool safe = true;
    for (uint32_t p : pred[tb]) {
        if (dom.rpo_num[p] < 0 || p == db)
            continue;
        if (blk_has_hazard[p]) {
            safe = false;
            break;
        }
        if (hz_stamp[p] != hz_epoch) {
            hz_stamp[p] = hz_epoch;
            hz_wl.push_back(p);
        }
    }
    for (size_t qi = 0; safe && qi < hz_wl.size(); qi++) {
        if (hz_wl.size() > 512u) {
            safe = false;
            break;
        }
        const uint32_t u = hz_wl[qi];
        for (uint32_t p : pred[u]) {
            if (dom.rpo_num[p] < 0 || p == db)
                continue;
            if (blk_has_hazard[p]) {
                safe = false;
                break;
            }
            if (hz_stamp[p] != hz_epoch) {
                hz_stamp[p] = hz_epoch;
                hz_wl.push_back(p);
            }
        }
    }
    ssbo_safe_cache[key] = safe ? 1u : 0u;
    return safe;
}

bool LiveRangeShortener::dag_ssbo_safe_at(const std::vector<uint32_t>& ids, uint32_t tb) {
    if (!ms.any_ssbo_var)
        return true;
    for (uint32_t id : ids) {
        const int32_t idb = def_blk[id];
        if (idb < 0)
            continue;
        const uint32_t idp = def_pos[id];
        const InstWord& iw = binsts[size_t(idb)][idp];
        if (iw.op() == spv::OpLoad && iw.wc() >= 4 && iw.w[3] < cur_b && is_ssbo_ptr[iw.w[3]]) {
            if (is_psb_ptr[iw.w[3]]) {
                if (!dom.dominates(idb, int32_t(tb)) || loop_depth[tb] > loop_depth[size_t(idb)])
                    return false;
            }
            if (!no_ssbo_hazard(uint32_t(idb), idp, tb))
                return false;
        }
    }
    return true;
}

bool LiveRangeShortener::compute_uses_and_liveness() {
    // Collect per-ID use count and cross-block flag (counting ALL blocks, including unreachable, for safety).
    total_uses.assign(cur_b, 0);
    has_unreach_use.assign(cur_b, 0);
    is_xblk.assign(cur_b, 0);
    for (size_t b = 0; b < nb; b++) {
        const bool reach = dom.rpo_num[b] >= 0;
        for (const InstWord& iw : binsts[b]) {
            const uint16_t op = iw.op();
            const uint32_t wc = iw.wc();
            if (op == spv::OpPhi) {
                for (uint32_t k = 3; k + 1 < wc; k += 2) {
                    const uint32_t v = iw.w[k];
                    const uint32_t pl = iw.w[k + 1];
                    if (v >= cur_b || def_blk[v] < 0)
                        continue;
                    total_uses[v]++;
                    const int32_t pb = pl < cur_b ? blk_of[pl] : -1;
                    if (!reach || pb < 0 || dom.rpo_num[size_t(pb)] < 0)
                        has_unreach_use[v] = 1;
                    else
                        is_xblk[v] = 1;
                }
            } else {
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t v = iw.w[k];
                    if (v >= cur_b || def_blk[v] < 0)
                        return;
                    total_uses[v]++;
                    if (!reach)
                        has_unreach_use[v] = 1;
                    else if (def_blk[v] != int32_t(b))
                        is_xblk[v] = 1;
                });
            }
        }
    }

    // Assign dense bit indices to cross-block local SSA values.
    vid_of.assign(cur_b, -1);
    id_of_vid.reserve(def_order.size() / 2);
    for (uint32_t rid : def_order) {
        if (is_xblk[rid]) {
            vid_of[rid] = int32_t(id_of_vid.size());
            id_of_vid.push_back(rid);
        }
    }
    n_xblk = id_of_vid.size();
    nw = (n_xblk + 63u) / 64u;
    if (n_xblk == 0 || nb * nw > 8000000u)
        return false;

    const bool is_nonloop = (kind == SubpassKind::NonLoopRemat);
    const bool is_unif = (kind == SubpassKind::UnifLoopRemat);
    if ((is_nonloop || is_unif) && n_xblk < (is_unif ? ms.hot_loop_tot_thr : ms.hot_tot_thr)) {
        uint32_t max_xblk_words = 0;
        for (uint32_t rid : id_of_vid) {
            const uint32_t ty = rid < cur_b ? ms.id_ty[rid] : 0u;
            max_xblk_words += ty < cur_b ? ms.ty_words[ty] : 1u;
        }
        if (max_xblk_words < (is_unif ? kHotUrLoopWords : kHotUrWords))
            return false;
    }

    // Build per-block gen/kill and per-edge OpPhi use bitsets for exact backward CFG liveness.
    std::vector<uint64_t> gen(nb * nw, 0), kill(nb * nw, 0);
    live_in.assign(nb * nw, 0);
    for (uint32_t b : dom.order) {
        uint64_t* g = &gen[b * nw];
        uint64_t* k = &kill[b * nw];
        for (const InstWord& iw : binsts[b]) {
            const uint16_t op = iw.op();
            const uint32_t wc = iw.wc();
            if (op == spv::OpPhi) {
                for (uint32_t j = 3; j + 1 < wc; j += 2) {
                    const uint32_t v = iw.w[j];
                    const uint32_t pl = iw.w[j + 1];
                    if (v < cur_b && vid_of[v] >= 0 && pl < cur_b && blk_of[pl] >= 0) {
                        const uint32_t pb = uint32_t(blk_of[pl]);
                        if (dom.rpo_num[pb] >= 0)
                            phi_edge_uses[(uint64_t(pb) << 32) | uint64_t(b)].push_back(uint32_t(vid_of[v]));
                    }
                }
            } else {
                for_each_id_operand(op, wc, [&](uint32_t j) {
                    const uint32_t v = iw.w[j];
                    if (v < cur_b && vid_of[v] >= 0) {
                        const uint32_t vi = uint32_t(vid_of[v]);
                        if (!bit_get(k, vi))
                            bit_set(g, vi);
                    }
                });
            }
            const uint32_t rid = iw.rid();
            if (rid && rid < cur_b && vid_of[rid] >= 0)
                bit_set(k, uint32_t(vid_of[rid]));
        }
    }

    // Worklist backward dataflow in reverse RPO order.
    std::vector<uint32_t> wl;
    wl.reserve(dom.order.size() * 2);
    std::vector<uint8_t> in_wl(nb, 0);
    for (size_t i = dom.order.size(); i--;) {
        const uint32_t b = dom.order[i];
        wl.push_back(b);
        in_wl[b] = 1;
    }
    std::vector<uint64_t> tmp(nw, 0);
    size_t wl_head = 0;
    while (wl_head < wl.size()) {
        const uint32_t b = wl[wl_head++];
        in_wl[b] = 0;
        std::fill(tmp.begin(), tmp.end(), 0);
        for (uint32_t s : succ[b]) {
            if (dom.rpo_num[s] < 0)
                continue;
            const uint64_t* ls = &live_in[s * nw];
            for (size_t w = 0; w < nw; w++)
                tmp[w] |= ls[w];
            if (auto it = phi_edge_uses.find((uint64_t(b) << 32) | uint64_t(s)); it != phi_edge_uses.end()) {
                for (uint32_t vi : it->second)
                    bit_set(tmp.data(), vi);
            }
        }
        const uint64_t* gb = &gen[b * nw];
        const uint64_t* kb = &kill[b * nw];
        uint64_t* lb = &live_in[b * nw];
        bool ch = false;
        for (size_t w = 0; w < nw; w++) {
            const uint64_t nv = gb[w] | (tmp[w] & ~kb[w]);
            if (lb[w] != nv) {
                lb[w] = nv;
                ch = true;
            }
        }
        if (ch) {
            for (uint32_t p : pred[b]) {
                if (dom.rpo_num[p] >= 0 && !in_wl[p]) {
                    in_wl[p] = 1;
                    wl.push_back(p);
                }
            }
        }
    }
    return true;
}

void LiveRangeShortener::compute_loop_back_liveness() {
    const size_t nloops = loops.size();
    loop_back_live.assign(nloops * nw, 0);
    loop_live_cnt.assign(nloops, 0);
    crossed_loops.assign(n_xblk, {});
    for (size_t li = 0; li < nloops; li++) {
        const NatLoop& nl = loops[li];
        uint64_t* bl = &loop_back_live[li * nw];
        const uint64_t* lh = &live_in[nl.hdr * nw];
        for (size_t w = 0; w < nw; w++)
            bl[w] = lh[w];
        for (uint32_t lat : nl.latches) {
            if (auto it = phi_edge_uses.find((uint64_t(lat) << 32) | uint64_t(nl.hdr)); it != phi_edge_uses.end()) {
                for (uint32_t vi : it->second)
                    bit_set(bl, vi);
            }
        }
        uint32_t lcnt = 0;
        for (size_t w = 0; w < nw; w++) {
            uint64_t bits = bl[w];
            lcnt += uint32_t(__builtin_popcountll(bits));
            while (bits) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const uint32_t vi = uint32_t((w << 6) + tz);
                if (vi < n_xblk) {
                    const uint32_t rid = id_of_vid[vi];
                    const int32_t db = def_blk[rid];
                    if (db >= 0 && !nl.in_loop[size_t(db)])
                        crossed_loops[vi].push_back(uint32_t(li));
                }
            }
        }
        loop_live_cnt[li] = lcnt;
    }
}

void LiveRangeShortener::compute_intra_block_peak_dw() {
    blk_peak_dw.assign(nb, 0);
    std::vector<uint32_t> live_stamp(cur_b, 0);
    std::vector<uint64_t> tmp(nw, 0);
    uint32_t live_epoch = 0;
    for (uint32_t b : dom.order) {
        ++live_epoch;
        uint32_t cur_dw = 0;
        std::fill(tmp.begin(), tmp.end(), 0);
        for (uint32_t s : succ[b]) {
            if (dom.rpo_num[s] < 0)
                continue;
            const uint64_t* ls = &live_in[s * nw];
            for (size_t w = 0; w < nw; w++)
                tmp[w] |= ls[w];
            if (auto it = phi_edge_uses.find((uint64_t(b) << 32) | uint64_t(s)); it != phi_edge_uses.end()) {
                for (uint32_t vi : it->second)
                    bit_set(tmp.data(), vi);
            }
        }
        for (size_t w = 0; w < nw; w++) {
            uint64_t bits = tmp[w];
            while (bits) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const uint32_t vi = uint32_t((w << 6) + tz);
                if (vi < n_xblk) {
                    const uint32_t rid = id_of_vid[vi];
                    if (live_stamp[rid] != live_epoch) {
                        live_stamp[rid] = live_epoch;
                        cur_dw += id_words(rid);
                    }
                }
            }
        }
        uint32_t peak_dw = cur_dw;
        const auto& bi = binsts[b];
        for (size_t idx = bi.size(); idx--;) {
            const InstWord& iw = bi[idx];
            const uint16_t op = iw.op();
            if (op == spv::OpLabel || op == spv::OpPhi || op == spv::OpVariable)
                break;
            if (cur_dw > peak_dw)
                peak_dw = cur_dw;
            const uint32_t rid = iw.rid();
            if (rid && rid < cur_b && live_stamp[rid] == live_epoch) {
                live_stamp[rid] = 0;
                const uint32_t dw = id_words(rid);
                cur_dw = cur_dw >= dw ? cur_dw - dw : 0u;
            }
            for_each_id_operand(op, iw.wc(), [&](uint32_t k) {
                const uint32_t v = iw.w[k];
                if (v < cur_b && def_blk[v] >= 0 && live_stamp[v] != live_epoch) {
                    live_stamp[v] = live_epoch;
                    cur_dw += id_words(v);
                }
            });
            if (cur_dw > peak_dw)
                peak_dw = cur_dw;
        }
        blk_peak_dw[b] = peak_dw;
    }
    const size_t nloops = loops.size();
    loop_peak_dw.assign(nloops, 0);
    for (size_t li = 0; li < nloops; li++) {
        uint32_t lp = 0;
        for (uint32_t b : dom.order)
            if (loops[li].in_loop[b] && blk_peak_dw[b] > lp)
                lp = blk_peak_dw[b];
        loop_peak_dw[li] = lp;
    }
}

void LiveRangeShortener::populate_immut_exprs() {
    is_immut_expr.assign(cur_b, 0);
    if (kind == SubpassKind::Sink)
        return;
    for (uint32_t rid : def_order) {
        const InstWord& iw = binsts[size_t(def_blk[rid])][def_pos[rid]];
        if (!is_rematable_inst(iw))
            continue;
        // Never mark a PhysicalStorageBuffer load as an immutable expression: PSB loads remain directly
        // rematerializable via `is_dyn_immut_load_root` / `collect_avail_dag` when hazard-free and dominated,
        // without poisoning downstream pure ALU ops into dragging the PSB load across stores or into loops.
        if (iw.op() == spv::OpLoad && iw.wc() >= 4 && iw.w[3] < cur_b && is_psb_ptr[iw.w[3]])
            continue;
        bool all_immut = true;
        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
            const uint32_t a = iw.w[k];
            if (a >= cur_b || def_blk[a] < 0)
                return;
            if (!is_immut_expr[a])
                all_immut = false;
        });
        if (all_immut)
            is_immut_expr[rid] = 1;
    }
}

bool LiveRangeShortener::prepare_function(const FnSpan& fn, bool& seen_loop_this_pass) {
    if (!collect_blocks_and_cfg(fn))
        return false;
    find_natural_loops();
    if (!loops.empty())
        seen_loop_this_pass = true;
    if (loops.empty() && kind == SubpassKind::LoopRemat)
        return false;
    if ((kind == SubpassKind::NonLoopRemat || kind == SubpassKind::UnifLoopRemat) && !check_pre_xblk_pressure())
        return false;

    copy_block_insts_and_loop_depths();
    collect_defs_and_immut_ptrs();
    if (!compute_uses_and_liveness())
        return false;
    compute_loop_back_liveness();
    if (kind != SubpassKind::Sink)
        compute_intra_block_peak_dw();
    populate_immut_exprs();
    return true;
}

bool LiveRangeShortener::is_immut_load(const InstWord& iw) const {
    if (iw.op() != spv::OpLoad || iw.wc() < 4 || iw.wc() > 6)
        return false;
    const uint32_t rid = iw.rid();
    if (!rid || rid >= cur_b || ms.deco_any[rid])
        return false;
    const uint32_t mem_mask = iw.wc() >= 5 ? iw.w[4] : 0u;
    if ((mem_mask & ~(spv::MemAligned | spv::MemNonPrivatePointer)) != 0u)
        return false;
    const uint32_t ptr = iw.w[3];
    return ptr < cur_b && is_immut_ptr[ptr];
}

bool LiveRangeShortener::is_sinkable_inst(const InstWord& iw) const {
    const uint32_t rid = iw.rid();
    const uint16_t op = iw.op();
    if (!rid || rid >= cur_b || ms.deco_any[rid] || op == spv::OpPhi || op == spv::OpVariable || op == spv::OpLabel)
        return false;
    if (op == spv::OpConvertUToPtr)
        return true;
    if (op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == spv::OpRawAccessChainNV)
        return is_immut_ptr[rid] != 0;
    if (op == spv::OpLoad)
        return is_immut_load(iw);
    if (op == spv::OpFunctionCall && ms.fmt_meta_fn_id && iw.wc() == 5 && iw.w[3] == ms.fmt_meta_fn_id)
        return true;
    return is_hoistable_pure_op(op, iw.w.data(), iw.wc(), ms.glsl_ext_id);
}

bool LiveRangeShortener::is_rematable_inst(const InstWord& iw) const {
    const uint32_t rid = iw.rid();
    const uint16_t op = iw.op();
    if (!rid || rid >= cur_b || ms.deco_any[rid] || op == spv::OpPhi || op == spv::OpVariable || op == spv::OpLabel)
        return false;
    if (op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == spv::OpRawAccessChainNV)
        return is_immut_ptr[rid] != 0;
    if (op == spv::OpLoad)
        return is_immut_load(iw);
    if (op == OpGroupNonUniformBroadcastFirst && iw.wc() == 5) {
        const uint32_t src = iw.w[4];
        return src >= cur_b || def_blk[src] < 0 || is_immut_expr[src] != 0;
    }
    if (op == spv::OpFunctionCall && ms.fmt_meta_fn_id && iw.wc() == 5 && iw.w[3] == ms.fmt_meta_fn_id)
        return true;
    if (is_remat_alu_op(op))
        return true;
    return kind == SubpassKind::UnifLoopRemat && ms.is_cheap_div_fp_or_glsl(op, iw.w.data(), iw.wc());
}

uint32_t LiveRangeShortener::id_words(uint32_t id) const {
    const uint32_t ty = id < cur_b ? ms.id_ty[id] : 0u;
    return ty < cur_b ? ms.ty_words[ty] : 1u;
}

int32_t LiveRangeShortener::dom_lca(int32_t a, int32_t b) const {
    if (a < 0)
        return b;
    if (b < 0)
        return a;
    while (a != b) {
        while (dom.rpo_num[size_t(a)] > dom.rpo_num[size_t(b)])
            a = dom.idom[size_t(a)];
        while (dom.rpo_num[size_t(b)] > dom.rpo_num[size_t(a)])
            b = dom.idom[size_t(b)];
    }
    return a;
}

bool LiveRangeShortener::live_at_loops(uint32_t id, const std::vector<uint32_t>& llist) const {
    if (id >= cur_b || def_blk[id] < 0)
        return true; // global constant / variable / function parameter
    const int32_t vi = vid_of[id];
    if (vi < 0)
        return false;
    for (uint32_t li : llist) {
        if (!bit_get(&loop_back_live[size_t(li) * nw], uint32_t(vi)))
            return false;
    }
    return true;
}

size_t LiveRangeShortener::first_body_pos(uint32_t b) const {
    const auto& bi = binsts[b];
    size_t pos = 0;
    while (pos < bi.size()) {
        const uint16_t op = bi[pos].op();
        if (op == spv::OpLabel || op == spv::OpPhi || op == spv::OpVariable)
            pos++;
        else
            break;
    }
    return pos;
}

size_t LiveRangeShortener::before_term_pos(uint32_t b) const {
    const auto& bi = binsts[b];
    if (bi.empty())
        return 0;
    size_t pos = bi.size() - 1;
    if (pos > 0) {
        const uint16_t pop = bi[pos - 1].op();
        if (pop == spv::OpSelectionMerge || pop == spv::OpLoopMerge)
            pos--;
    }
    return pos;
}

// Just-in-time per-instruction placement of topologically-ordered `cvec` into `binsts[b]`: each cloned
// instruction is emitted immediately before its own earliest consumer in `b` (clamped to [fb, bt]),
// preventing large blocks from holding dozens of rematerialized loads live simultaneously.
void LiveRangeShortener::insert_cloned_jit(uint32_t b, std::vector<InstWord>& cvec) {
    if (cvec.empty())
        return;
    auto& bi = binsts[b];
    const size_t fb = first_body_pos(b);
    const size_t bt = before_term_pos(b);
    const size_t nc = cvec.size();
    std::unordered_map<uint32_t, size_t> cid_to_ix;
    cid_to_ix.reserve(nc * 2);
    for (size_t ci = 0; ci < nc; ci++) {
        if (const uint32_t rid = cvec[ci].rid())
            cid_to_ix.emplace(rid, ci);
    }
    std::vector<size_t> ins_pos(nc, bt);
    for (size_t idx = fb; idx < bi.size(); idx++) {
        const size_t eff = std::min(idx, bt);
        for_each_id_operand(bi[idx].op(), bi[idx].wc(), [&](uint32_t k) {
            if (auto it = cid_to_ix.find(bi[idx].w[k]); it != cid_to_ix.end())
                ins_pos[it->second] = std::min(ins_pos[it->second], eff);
        });
    }
    for (size_t ci = nc; ci--;) {
        const size_t p = ins_pos[ci];
        for_each_id_operand(cvec[ci].op(), cvec[ci].wc(), [&](uint32_t k) {
            if (auto it = cid_to_ix.find(cvec[ci].w[k]); it != cid_to_ix.end() && it->second < ci)
                ins_pos[it->second] = std::min(ins_pos[it->second], p);
        });
    }
    std::vector<std::vector<size_t>> buckets(bi.size() + 1);
    for (size_t ci = 0; ci < nc; ci++) {
        const size_t p = std::max(fb, std::min(ins_pos[ci], bt));
        buckets[p].push_back(ci);
    }
    std::vector<InstWord> merged;
    merged.reserve(bi.size() + nc);
    for (size_t idx = 0; idx < bi.size(); idx++) {
        for (size_t ci : buckets[idx])
            merged.push_back(std::move(cvec[ci]));
        merged.push_back(std::move(bi[idx]));
    }
    for (size_t ci : buckets[bi.size()])
        merged.push_back(std::move(cvec[ci]));
    bi = std::move(merged);
}

// Sweep dead original immutable loads and their dead address/pure trees so rematerialized loads are not
// left behind as unused zombies (which downstream driver GVN would otherwise CSE back to def_blk).
void LiveRangeShortener::sweep_dead_immut_loads() {
    const uint32_t sweep_b = ms.m.bound;
    std::vector<std::pair<uint32_t, uint32_t>> def_loc(sweep_b, {~0u, ~0u});
    std::vector<std::vector<uint8_t>> inst_live(nb);
    std::vector<std::pair<uint32_t, uint32_t>> swl;
    for (size_t b = 0; b < nb; b++) {
        inst_live[b].assign(binsts[b].size(), 0);
        for (size_t idx = 0; idx < binsts[b].size(); idx++) {
            const InstWord& iw = binsts[b][idx];
            const uint32_t rid = iw.rid();
            if (rid && rid < sweep_b)
                def_loc[rid] = {uint32_t(b), uint32_t(idx)};
            const bool removable = rid && rid < cur_b && !ms.deco_any[rid] && iw.op() != spv::OpFunctionCall &&
                                   (is_immut_load(iw) || is_rematable_inst(iw));
            if (!removable) {
                inst_live[b][idx] = 1;
                swl.push_back({uint32_t(b), uint32_t(idx)});
            }
        }
    }
    while (!swl.empty()) {
        const auto [b, idx] = swl.back();
        swl.pop_back();
        const InstWord& iw = binsts[b][idx];
        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
            const uint32_t a = iw.w[k];
            if (a < sweep_b && def_loc[a].first != ~0u) {
                const auto [ab, ai] = def_loc[a];
                if (!inst_live[ab][ai]) {
                    inst_live[ab][ai] = 1;
                    swl.push_back({ab, ai});
                }
            }
        });
    }
    std::vector<uint8_t> dropped_ids(cur_b, 0);
    bool any_dropped = false;
    for (size_t b = 0; b < nb; b++) {
        auto& bi = binsts[b];
        size_t wpos = 0;
        for (size_t idx = 0; idx < bi.size(); idx++) {
            if (inst_live[b][idx]) {
                if (wpos != idx)
                    bi[wpos] = std::move(bi[idx]);
                wpos++;
            } else {
                const uint32_t rid = bi[idx].rid();
                if (rid && rid < cur_b) {
                    dropped_ids[rid] = 1;
                    any_dropped = true;
                }
            }
        }
        bi.resize(wpos);
    }
    if (any_dropped)
        strip_removed_meta(ms.m, dropped_ids);
}

void LiveRangeShortener::finalize_cloned_insts(std::vector<std::vector<InstWord>>& blk_cloned_insts) {
    for (size_t b = 0; b < nb; b++) {
        auto& cvec = blk_cloned_insts[b];
        if (!cvec.empty())
            insert_cloned_jit(uint32_t(b), cvec);
    }
    sweep_dead_immut_loads();
}

uint32_t LiveRangeShortener::clone_dag_into_block(uint32_t tgt, const std::vector<uint32_t>& dag_ids, uint32_t root_rid,
                                                  std::vector<std::unordered_map<uint32_t, uint32_t>>& blk_clone_map,
                                                  std::vector<std::vector<InstWord>>& blk_cloned_insts,
                                                  std::vector<std::unordered_set<uint32_t>>& blk_cloned_roots) {
    auto& cmap = blk_clone_map[tgt];
    auto& cvec = blk_cloned_insts[tgt];
    for (uint32_t orig_id : dag_ids) {
        if (cmap.count(orig_id))
            continue;
        InstWord copy = binsts[size_t(def_blk[orig_id])][def_pos[orig_id]];
        const uint32_t nid = ms.m.id();
        copy.w[2] = nid;
        ms.clone_no_contract(orig_id, nid);
        for_each_id_operand(copy.op(), copy.wc(), [&](uint32_t k) {
            const uint32_t opnd = copy.w[k];
            if (auto it = cmap.find(opnd); it != cmap.end())
                copy.w[k] = it->second;
        });
        cmap[orig_id] = nid;
        cvec.push_back(std::move(copy));
    }
    const uint32_t new_root = cmap.at(root_rid);
    blk_cloned_roots[tgt].insert(new_root);
    return new_root;
}

void LiveRangeShortener::rewrite_cluster_uses(const std::vector<uint32_t>& ubs, uint32_t new_root,
                                              std::unordered_map<uint32_t, BlkUses>& umap) {
    for (uint32_t ub : ubs) {
        const BlkUses& bu = umap[ub];
        for (const auto& [inst_idx, opnd_k] : bu.reg_sites)
            binsts[ub][inst_idx].w[opnd_k] = new_root;
        for (const PhiUseSite& ps : bu.phi_sites)
            binsts[ps.succ_blk][ps.inst_idx].w[ps.opnd_k] = new_root;
        umap.erase(ub);
    }
}

} // namespace live_range_detail

// Step 8d: Pressure-gated live-range shortening over emitted SPIR-V functions.
// Runs four pressure-strict sub-passes right before final DCE:
//   8d-1. Post-loop sinking (up to 2 rounds).
//   8d-2. Post-loop LCA rematerialization (up to 4 rounds, early stop on convergence).
//   8d-3. High-pressure / uniform-register-pressure pure immutable-root rematerialization (1 round Fragment, 2 other).
//   8d-4. Pressure-gated uniform / NonWritable-SSBO load + cheap divergent ALU rematerialization (up to 3 rounds).
void shorten_loop_live_ranges(spv::Module& m, uint32_t glsl_ext_id, const std::vector<uint8_t>& init_var_volatile,
                              const std::vector<uint8_t>& init_var_written, const SpvOptConfig& cfg) {
    using namespace live_range_detail;
    (void)cfg;
    if (m.code.empty() || m.bound <= 1)
        return;

    // Fast zero-allocation early-out for modules with no eligible multi-block functions.
    bool init_has_loop = false;
    {
        uint32_t cur_lbls = 0, max_lbls = 0;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpFunction)
                cur_lbls = 0;
            else if (op == spv::OpLabel) {
                if (++cur_lbls > max_lbls)
                    max_lbls = cur_lbls;
            } else if (op == spv::OpLoopMerge) {
                init_has_loop = true;
            }
            i += wc;
        }
        if (max_lbls < 2u || (!init_has_loop && max_lbls < 3u))
            return;
    }

    LiveRangeModuleState ms(m, glsl_ext_id, init_var_volatile, init_var_written);

    const int nonloop_rounds = ms.is_fragment_mod ? 1 : 2;
    const int unif_loop_start = kRematEnd + nonloop_rounds;
    const int total_subpasses = unif_loop_start + kUnifLoopRounds;
    bool prev_changed = true;
    bool mod_has_any_loop = init_has_loop;

    for (int subpass = 0; subpass < total_subpasses; subpass++) {
        if (subpass == 1 && !prev_changed)
            continue;
        if (subpass >= kSinkEnd && subpass < kRematEnd && !mod_has_any_loop)
            continue;
        if (subpass > kSinkEnd && subpass < kRematEnd && !prev_changed)
            continue;
        if (subpass > kRematEnd && subpass < unif_loop_start && !prev_changed)
            continue;
        if (subpass > unif_loop_start && !prev_changed)
            break;

        const SubpassKind kind = subpass < kSinkEnd
                                     ? SubpassKind::Sink
                                     : (subpass < kRematEnd ? SubpassKind::LoopRemat
                                                            : (subpass < unif_loop_start ? SubpassKind::NonLoopRemat
                                                                                         : SubpassKind::UnifLoopRemat));
        if (subpass == kSinkEnd || subpass == kRematEnd || subpass == unif_loop_start)
            prev_changed = true;

        const uint32_t cur_b = m.bound;
        if (cur_b <= 1)
            return;
        ms.resize_for_bound(cur_b);

        const std::vector<FnSpan> funcs = collect_spv_funcs(m.code);
        std::vector<uint32_t> rebuilt;
        size_t emitted_up_to = 0;
        bool any_changed = false;
        bool seen_loop_this_pass = false;
        std::vector<int32_t> blk_of(cur_b, -1);

        for (const FnSpan& fn : funcs) {
            LiveRangeShortener s(ms, kind, cur_b, blk_of);
            if (!s.prepare_function(fn, seen_loop_this_pass))
                continue;

            bool fn_changed = false;
            switch (kind) {
            case SubpassKind::Sink:
                fn_changed = s.run_post_loop_sink();
                break;
            case SubpassKind::LoopRemat:
                fn_changed = s.run_post_loop_remat();
                break;
            case SubpassKind::NonLoopRemat:
                fn_changed = s.run_nonloop_hot_remat();
                break;
            case SubpassKind::UnifLoopRemat:
                fn_changed = s.run_uniform_loop_remat();
                break;
            }

            if (fn_changed) {
                any_changed = true;
                if (rebuilt.empty())
                    rebuilt.reserve(m.code.size() + 1024);
                rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(emitted_up_to),
                               m.code.begin() + ptrdiff_t(s.bspans[0].start));
                for (size_t b = 0; b < s.nb; b++) {
                    for (const InstWord& iw : s.binsts[b])
                        rebuilt.insert(rebuilt.end(), iw.w.begin(), iw.w.end());
                }
                rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(s.bspans.back().end),
                               m.code.begin() + ptrdiff_t(fn.end));
                emitted_up_to = fn.end;
            }
        }

        if (subpass == 0)
            mod_has_any_loop = seen_loop_this_pass;
        prev_changed = any_changed;
        if (any_changed) {
            rebuilt.insert(rebuilt.end(), m.code.begin() + ptrdiff_t(emitted_up_to), m.code.end());
            m.code = std::move(rebuilt);
        }
    }
}

} // namespace xlat::ir::spv_opt
