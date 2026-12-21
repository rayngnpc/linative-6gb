// Step 3 opt-in Low-IR optimizer (`low_opt.h`): arm-aware dominator-tree CSE/GVN, algebraic address folding,
// loop-region-bounded immutable & write-free load CSE, conservative LICM, and backward DCE.
#include "low_opt.h"

#include "ir_dom.h"
#include "low_opt_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir {

using namespace low_opt_detail;

namespace {

bool is_write_free_buf_load(const IrInst& ins, const LowOptOptions& opts) {
    switch (ins.op) {
    case Op::LowGuardedLoad:
        return opts.cse_guarded_loads;
    case Op::LowLimitLoad:
        return opts.cse_ro_buf_loads && (ins.imm & kLowLimitCoherent) == 0;
    case Op::LowBufLoad:
        return opts.cse_ro_buf_loads && (ins.imm & kLowBufAccCoherent) == 0;
    case Op::LowBufLoadFmt:
        return opts.cse_fmt_loads && (ins.imm & kLowBufAccCoherent) == 0;
    case Op::LowFmtLoadConst:
    case Op::LowFmtLoadFn:
        return opts.cse_fmt_loads && (ins.imm & kLowFmtCoherent) == 0;
    case Op::LowMemLoad:
        return opts.cse_ro_buf_loads && (ins.imm & kLowMemCoherent) == 0 && (ins.imm & kLowMemInPlace) != 0;
    default:
        return false;
    }
}

template <typename ResolveFn> bool is_heap_desc_load(const IrModule& m, const IrInst& ins, ResolveFn&& resolve) {
    if (ins.op != Op::LowMemLoad || ins.ty != Ty::Tuple)
        return false;
    if (!(ins.imm & kLowMemScalar) || (ins.imm & (kLowMemCoherent | kLowMemCode | kLowMemShort)))
        return false;
    ValueId cur = resolve(ins.args[0]);
    for (int step = 0; step < 8 && cur && cur < m.insts.size(); step++) {
        const IrInst& a = m.insts[cur];
        if (a.op == Op::LowHeapBase)
            return true;
        if (a.op == Op::LowAddrAdd) {
            cur = resolve(a.args[0]);
            continue;
        }
        break;
    }
    return false;
}

bool is_word_cse_load_source(const IrModule& m, const IrInst& ld, const LowOptOptions& opts) {
    if (ld.op == Op::LowBlockLoad)
        return true;
    if (opts.cse_ro_native) {
        if (ld.op == Op::LowCbvLoad) {
            uint32_t off_c = 0;
            return !ld.extra.empty() && m.is_const32(ld.extra[0], off_c);
        }
        if (ld.op == Op::LowSsboLoad && (ld.imm & kLowSsboReadOnly) && !(ld.imm & kLowSsboRecords) &&
            !(ld.flags & (IF_Glc | IF_Dlc))) {
            uint32_t off_c = 0;
            return !ld.extra.empty() && m.is_const32(ld.extra[0], off_c);
        }
    }
    if (opts.cse_guarded_loads && ld.op == Op::LowGuardedLoad)
        return true;
    if (opts.cse_ro_buf_loads) {
        if (ld.op == Op::LowLimitLoad && !(ld.imm & kLowLimitCoherent)) {
            uint32_t off_c = 0;
            return m.is_const32(ld.args[1], off_c);
        }
    }
    return false;
}

enum class CseKind : uint8_t {
    None = 0,
    Pure,            // pure Low/scalar ops + LowRootWord + LowDevAddr (pure_table, no span limit)
    BlockLoadWord,   // Extract(LowBlockLoad, k) (pure_table, controlled by cse_block_load_loop / block_load_rpo_span)
    HeapLoad,        // Immutable LowMemLoad from LowHeapBase (pure_table, controlled by heap_load_rpo_span)
    ImmutableLoad,   // Tier 1 immutable loads (pure_table, controlled by cse_loads_cross_loop / load_rpo_span)
    WriteFreeLoad,   // Tier 2 write-free loads (mem_table, invalidated on clobber, controlled by loop/span)
    GuardedLoadWord, // Extract(LowGuardedLoad, k) (mem_table, pressure-aware guarded_load_rpo_span)
};

template <typename ResolveFn>
CseKind classify_cse_candidate(const IrModule& m, ValueId id, const IrInst& ins, const LowOptOptions& opts,
                               ResolveFn&& resolve) {
    if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask)
        return CseKind::None;
    if (is_pure_low_op(ins.op) || ins.op == Op::Addr48SignExt)
        return CseKind::Pure;
    if (opts.cse_heap_loads && is_heap_desc_load(m, ins, resolve))
        return CseKind::HeapLoad;
    if (opts.cse_ro_native && is_immutable_ro_native_load(ins)) {
        // Constant-offset LowCbvLoad / LowSsboLoad (non-records) are CSE'd per-word via their Extracts so overlapping
        // ranges unify; dynamic-offset / record loads are CSE'd as whole Tuples here.
        if ((ins.op == Op::LowCbvLoad || (ins.op == Op::LowSsboLoad && !(ins.imm & kLowSsboRecords))) &&
            !ins.extra.empty()) {
            uint32_t off_c = 0;
            if (m.is_const32(ins.extra[0], off_c))
                return CseKind::None;
        }
        return CseKind::ImmutableLoad;
    }
    if ((opts.cse_ro_buf_loads || opts.cse_guarded_loads) && is_write_free_buf_load(ins, opts)) {
        // LowGuardedLoad and constant-offset LowLimitLoad are CSE'd per-word via their Extracts.
        if (ins.op == Op::LowGuardedLoad)
            return CseKind::None;
        if (ins.op == Op::LowLimitLoad) {
            uint32_t off_c = 0;
            if (m.is_const32(ins.args[1], off_c))
                return CseKind::None;
        }
        return CseKind::WriteFreeLoad;
    }
    if (!is_pure_scalar_op(ins))
        return CseKind::None;
    if (ins.op == Op::Extract && ins.ty == Ty::U32 && ins.args[0]) {
        const IrInst& ld = m.insts[ins.args[0]];
        if (ld.op == Op::LowBlockLoad)
            return CseKind::BlockLoadWord;
        if (is_word_cse_load_source(m, ld, opts)) {
            if (ld.op == Op::LowCbvLoad || ld.op == Op::LowSsboLoad)
                return CseKind::ImmutableLoad;
            if (ld.op == Op::LowGuardedLoad)
                return CseKind::GuardedLoadWord;
            return CseKind::WriteFreeLoad;
        }
    }
    // Only CSE non-Low scalar/ALU ops created during lowering (or Extracts of Low tuples / CSE'd loads) so we never
    // perturb pre-lowering live ranges that pass_fold / spv_live_range already scheduled.
    if (m.low_from && id < m.low_from->insts.size()) {
        if (ins.op == Op::Extract && ins.args[0]) {
            const IrInst& src = m.insts[ins.args[0]];
            if (is_pure_low_op(src.op) || src.op == Op::LowBlockLoad ||
                (opts.cse_heap_loads && is_heap_desc_load(m, src, resolve)) ||
                (opts.cse_ro_native && is_immutable_ro_native_load(src)) ||
                ((opts.cse_ro_buf_loads || opts.cse_guarded_loads) && is_write_free_buf_load(src, opts)))
                return CseKind::Pure;
        }
        return CseKind::None;
    }
    return CseKind::Pure;
}

void note_cse_stat(Op op, LowOptStats& st, Op word_src = Op::Invalid) {
    st.cse_merged++;
    if (word_src != Op::Invalid) {
        switch (word_src) {
        case Op::LowBlockLoad:
            st.cse_block_load++;
            return;
        case Op::LowCbvLoad:
            st.cse_cbv_load++;
            return;
        case Op::LowSsboLoad:
            st.cse_ssbo_load++;
            return;
        case Op::LowGuardedLoad:
            st.cse_guarded_load++;
            return;
        case Op::LowLimitLoad:
            st.cse_limit_load++;
            return;
        default:
            break;
        }
    }
    switch (op) {
    case Op::LowRootWord:
        st.cse_root_word++;
        break;
    case Op::LowDescExtent:
        st.cse_desc_extent++;
        break;
    case Op::LowDescDecode:
        st.cse_desc_decode++;
        break;
    case Op::LowDescFmt:
        st.cse_desc_fmt++;
        break;
    case Op::LowFmtField:
        st.cse_fmt_field++;
        break;
    case Op::Addr48SignExt:
    case Op::LowAddr48:
        st.cse_addr48++;
        break;
    case Op::LowHeapBase:
        st.cse_heap_base++;
        break;
    case Op::LowAddrAdd:
        st.cse_addr_add++;
        break;
    case Op::LowWitness:
        st.cse_witness++;
        break;
    case Op::LowWitUse:
        st.cse_wit_use++;
        break;
    case Op::LowBufAddr:
        st.cse_buf_addr++;
        break;
    case Op::LowLdsInside:
        st.cse_lds_inside++;
        break;
    case Op::LowImgClass:
        st.cse_img_class++;
        break;
    case Op::LowTuple:
        st.cse_tuple++;
        break;
    case Op::Extract:
        st.cse_extract++;
        break;
    case Op::LowMemLoad:
        st.cse_heap_load++;
        break;
    case Op::LowCbvLoad:
        st.cse_cbv_load++;
        break;
    case Op::LowSsboLoad:
        st.cse_ssbo_load++;
        break;
    case Op::LowGuardedLoad:
        st.cse_guarded_load++;
        break;
    case Op::LowLimitLoad:
        st.cse_limit_load++;
        break;
    case Op::LowBufLoad:
        st.cse_buf_load++;
        break;
    case Op::LowBufLoadFmt:
    case Op::LowFmtLoadConst:
    case Op::LowFmtLoadFn:
        st.cse_fmt_load++;
        break;
    default:
        st.cse_scalar++;
        break;
    }
}

struct ExprKey {
    Op op = Op::Invalid;
    Ty ty = Ty::Void;
    uint8_t sub = 0;
    uint8_t nresults = 1;
    uint32_t flags = 0;
    uint64_t imm = 0;
    ValueId args[4] = {};
    std::vector<ValueId> extra;

    bool operator==(const ExprKey& o) const = default;
};

struct ExprKeyHash {
    size_t operator()(const ExprKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = uint64_t(k.op) | (uint64_t(k.ty) << 16) | (uint64_t(k.sub) << 24) | (uint64_t(k.nresults) << 32);
        h = mix(h, k.flags);
        h = mix(h, k.imm);
        for (ValueId a : k.args)
            h = mix(h, a);
        h = mix(h, k.extra.size());
        for (ValueId e : k.extra)
            h = mix(h, e);
        return size_t(h);
    }
};

uint8_t flip_icmp_pred(uint8_t sub) {
    switch (CmpPred(sub)) {
    case CmpPred::LT:
        return uint8_t(CmpPred::GT);
    case CmpPred::GT:
        return uint8_t(CmpPred::LT);
    case CmpPred::LE:
        return uint8_t(CmpPred::GE);
    case CmpPred::GE:
        return uint8_t(CmpPred::LE);
    default:
        return sub;
    }
}

bool is_commutative_binop(Op op) {
    switch (op) {
    case Op::IAdd:
    case Op::IMul:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
        return true;
    default:
        return false;
    }
}

// Builds dominators over the live blocks of `order` using `m.blocks[b].preds`, returning {rpo_idx, idom} per BlockId.
std::vector<uint32_t> compute_region_dom(const IrModule& m, const std::vector<BlockId>& order, bool is_main) {
    const size_t nb = m.blocks.size();
    std::vector<uint32_t> d(2 * nb, IrDom::kNone);
    std::vector<BlockId> live;
    live.reserve(order.size());
    for (BlockId b : order) {
        if (b >= nb)
            continue;
        if (is_main && m.blocks[b].dead)
            continue;
        d[2 * b] = uint32_t(live.size());
        live.push_back(b);
    }
    if (live.empty())
        return d;
    const BlockId entry = live[0];
    d[2 * entry + 1] = entry;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t k = 1; k < live.size(); k++) {
            const BlockId bb = live[k];
            uint32_t nd = IrDom::kNone;
            for (BlockId p : m.blocks[bb].preds) {
                if (p >= nb || d[2 * p + 1] == IrDom::kNone)
                    continue;
                if (nd == IrDom::kNone) {
                    nd = p;
                    continue;
                }
                uint32_t x = p, y = nd;
                while (x != y) {
                    while (d[2 * x] > d[2 * y])
                        x = d[2 * x + 1];
                    while (d[2 * y] > d[2 * x])
                        y = d[2 * y + 1];
                }
                nd = x;
            }
            if (nd != IrDom::kNone && d[2 * bb + 1] != nd) {
                d[2 * bb + 1] = nd;
                changed = true;
            }
        }
    }
    return d;
}

struct LoopInfo {
    std::vector<uint32_t> depth;
    std::vector<uint32_t> inner_hdr;
    std::vector<uint8_t> is_hdr;
    std::vector<uint8_t> exits_loop;
};

LoopInfo compute_loop_info(const IrModule& m, const Cfg& g, const std::vector<BlockId>& live_blocks,
                           const std::vector<uint32_t>& dom) {
    const size_t nb = m.blocks.size();
    LoopInfo info;
    info.depth.assign(nb, 0);
    info.inner_hdr.assign(nb, IrDom::kNone);
    info.is_hdr.assign(nb, 0);
    info.exits_loop.assign(nb, 0);
    if (g.back.empty())
        return info;

    std::unordered_map<BlockId, std::vector<BlockId>> latches_by_hdr;
    for (uint64_t e : g.back) {
        const BlockId from = BlockId(e >> 32), to = BlockId(e & 0xffffffffu);
        if (from < nb && to < nb && dom[2 * from + 1] != IrDom::kNone && dom[2 * to + 1] != IrDom::kNone) {
            latches_by_hdr[to].push_back(from);
            info.is_hdr[to] = 1;
        }
    }
    if (latches_by_hdr.empty())
        return info;

    // Collect natural loop blocks per header and accumulate loop depths.
    std::unordered_map<BlockId, std::vector<BlockId>> loop_blocks;
    std::vector<uint8_t> in_loop(nb, 0);
    std::vector<BlockId> wl;
    for (const auto& [hdr, latches] : latches_by_hdr) {
        auto& members = loop_blocks[hdr];
        in_loop[hdr] = 1;
        members.push_back(hdr);
        for (BlockId latch : latches) {
            if (!in_loop[latch]) {
                in_loop[latch] = 1;
                members.push_back(latch);
                wl.push_back(latch);
            }
        }
        while (!wl.empty()) {
            const BlockId x = wl.back();
            wl.pop_back();
            for (BlockId p : m.blocks[x].preds) {
                if (p < nb && dom[2 * p + 1] != IrDom::kNone && !in_loop[p]) {
                    in_loop[p] = 1;
                    members.push_back(p);
                    wl.push_back(p);
                }
            }
        }
        for (BlockId x : members) {
            info.depth[x]++;
            in_loop[x] = 0;
        }
    }

    // Assign innermost loop header by visiting loops outermost -> innermost (ascending header depth).
    std::vector<BlockId> headers;
    headers.reserve(loop_blocks.size());
    for (const auto& [h, _] : loop_blocks)
        headers.push_back(h);
    std::sort(headers.begin(), headers.end(), [&](BlockId a, BlockId b) {
        if (info.depth[a] != info.depth[b])
            return info.depth[a] < info.depth[b];
        return dom[2 * a] < dom[2 * b];
    });
    for (BlockId h : headers) {
        for (BlockId x : loop_blocks[h])
            info.inner_hdr[x] = h;
    }

    // Mark blocks that can be reached after exiting a loop so values are never stretched OVER a loop.
    for (BlockId b : live_blocks) {
        for (BlockId p : m.blocks[b].preds) {
            if (p >= nb || dom[2 * p + 1] == IrDom::kNone)
                continue;
            if (info.depth[p] > info.depth[b] ||
                (info.inner_hdr[p] != IrDom::kNone && info.inner_hdr[p] != info.inner_hdr[b] && !info.is_hdr[b])) {
                info.exits_loop[b] = 1;
                break;
            }
        }
    }
    return info;
}

// Computes `dirty_from_idom[b]`: true iff any CFG path from `idom[b]` to `b` (not revisiting `idom[b]`) passes
// through a block containing a memory clobber (including loop back-edges when `b` is a loop header).
std::vector<uint8_t> compute_dirty_from_idom(const IrModule& m, const std::vector<BlockId>& live_blocks,
                                             const std::vector<uint32_t>& dom,
                                             const std::vector<uint8_t>& blk_has_clobber, bool any_clobber) {
    const size_t nb = m.blocks.size();
    std::vector<uint8_t> dirty(nb, 0);
    if (!any_clobber || live_blocks.empty())
        return dirty;

    const BlockId entry = live_blocks[0];
    std::vector<uint32_t> seen(nb, 0);
    uint32_t stamp = 0;
    std::vector<BlockId> wl;

    for (BlockId b : live_blocks) {
        if (b == entry)
            continue;
        const BlockId p_dom = dom[2 * b + 1];
        const auto& preds = m.blocks[b].preds;
        if (preds.size() == 1 && preds[0] == p_dom)
            continue;

        stamp++;
        wl.clear();
        for (BlockId pr : preds) {
            if (pr >= nb || dom[2 * pr + 1] == IrDom::kNone || pr == p_dom)
                continue;
            if (seen[pr] != stamp) {
                seen[pr] = stamp;
                wl.push_back(pr);
            }
        }
        while (!wl.empty()) {
            const BlockId x = wl.back();
            wl.pop_back();
            if (blk_has_clobber[x]) {
                dirty[b] = 1;
                break;
            }
            if (x == b)
                continue;
            for (BlockId pp : m.blocks[x].preds) {
                if (pp >= nb || dom[2 * pp + 1] == IrDom::kNone || pp == p_dom)
                    continue;
                if (seen[pp] != stamp) {
                    seen[pp] = stamp;
                    wl.push_back(pp);
                }
            }
        }
    }
    return dirty;
}

void run_low_cse_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main,
                        OutlinedFn* outlined_fn, const LowOptOptions& opts, LowOptStats& st,
                        std::vector<uint8_t>& cse_load_src) {
    const size_t nb = m.blocks.size();
    const size_t orig_ni = m.insts.size();
    if (cse_load_src.size() < orig_ni)
        cse_load_src.resize(orig_ni, 0);
    const std::vector<uint32_t> dom = compute_region_dom(m, order, is_main);

    std::vector<BlockId> live_blocks;
    live_blocks.reserve(order.size());
    for (BlockId b : order) {
        if (b < nb && (!is_main || !m.blocks[b].dead) && dom[2 * b + 1] != IrDom::kNone)
            live_blocks.push_back(b);
    }
    if (live_blocks.empty())
        return;
    const BlockId entry = live_blocks[0];

    // Dominator tree children, ordered by RPO for deterministic traversal.
    std::vector<std::vector<BlockId>> dom_children(nb);
    for (size_t k = 1; k < live_blocks.size(); k++) {
        const BlockId b = live_blocks[k];
        const BlockId p = dom[2 * b + 1];
        if (p < nb && p != b)
            dom_children[p].push_back(b);
    }

    const LoopInfo loops = compute_loop_info(m, g, live_blocks, dom);

    // Precompute:
    //  - `merge_pinned[v]`: directly referenced by a LowMerge (must stay in its exact arm).
    //  - `direct_tuple_use[v]`: Tuple used directly by an op other than Extract and LowRangeFind::args[1].
    //  - `is_entry_val[v]`: lives in m.entry_values or is an Op::Param.
    //  - `blk_has_clobber[b]`: whether block `b` contains any memory-writing / barrier / call instruction.
    std::vector<uint8_t> merge_pinned(orig_ni, 0);
    std::vector<uint8_t> direct_tuple_use(orig_ni, 0);
    std::vector<uint8_t> is_entry_val(orig_ni, 0);
    std::vector<uint8_t> blk_has_clobber(nb, 0);
    bool any_clobber = false;

    for (ValueId ev : m.entry_values)
        if (ev && ev < orig_ni)
            is_entry_val[ev] = 1;
    if (outlined_fn) {
        for (ValueId pv : outlined_fn->params)
            if (pv && pv < orig_ni)
                is_entry_val[pv] = 1;
    }

    // Pass 1: collect merge_pinned and memory clobbers (before direct_tuple_use so pinned Extracts see merge_pinned).
    for (BlockId b : live_blocks) {
        for (ValueId id : m.blocks[b].body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::LowMerge) {
                if (ins.args[0] && ins.args[0] < orig_ni)
                    merge_pinned[ins.args[0]] = 1;
                if (ins.args[1] && ins.args[1] < orig_ni)
                    merge_pinned[ins.args[1]] = 1;
            }
            if (is_buf_mem_clobber(ins.op)) {
                blk_has_clobber[b] = 1;
                any_clobber = true;
            }
        }
    }

    const bool track_write_free = opts.cse_ro_buf_loads || opts.cse_guarded_loads;
    const std::vector<uint8_t> dirty_from_idom =
        track_write_free ? compute_dirty_from_idom(m, live_blocks, dom, blk_has_clobber, any_clobber)
                         : std::vector<uint8_t>(nb, 0);

    auto note_direct_tuple = [&](ValueId v) {
        if (v && v < orig_ni && m.insts[v].ty == Ty::Tuple)
            direct_tuple_use[v] = 1;
    };
    for (BlockId b : live_blocks) {
        const IrBlock& B = m.blocks[b];
        for (ValueId id : B.body) {
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::Extract) {
                if (merge_pinned[id])
                    note_direct_tuple(ins.args[0]);
                continue;
            }
            for (int k = 0; k < 4; k++)
                note_direct_tuple(ins.args[k]);
            for (ValueId v : ins.extra)
                note_direct_tuple(v);
        }
        if (B.term) {
            const IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                note_direct_tuple(tm.args[k]);
            for (ValueId v : tm.extra)
                note_direct_tuple(v);
        }
    }

    // Scoped GVN tables (pure/immutable + write-free memory loads) with O(1) rollback on arm / domtree-block exit.
    struct Entry {
        ValueId id = 0;
        BlockId blk = 0;
        uint32_t arm = 0;
        uint32_t loop_region = 0;
        uint32_t rpo_pos = 0;
        bool entry_val = false;
    };
    struct ScopedTable {
        std::unordered_map<ExprKey, Entry, ExprKeyHash> map;
        struct Undo {
            ExprKey key;
            Entry prev;
            bool had_prev = false;
        };
        std::vector<Undo> undo;

        size_t push() const { return undo.size(); }
        void pop(size_t mark) {
            while (undo.size() > mark) {
                Undo u = std::move(undo.back());
                undo.pop_back();
                if (u.had_prev)
                    map[std::move(u.key)] = u.prev;
                else
                    map.erase(u.key);
            }
        }
        void insert(const ExprKey& key, Entry val) {
            auto it = map.find(key);
            if (it != map.end()) {
                undo.push_back({key, it->second, true});
                it->second = val;
            } else {
                undo.push_back({key, {}, false});
                map.emplace(key, val);
            }
        }
        void clear_scoped() {
            if (map.empty())
                return;
            for (auto& [k, v] : map)
                undo.push_back({k, v, true});
            map.clear();
        }
    };
    ScopedTable pure_tbl;
    ScopedTable mem_tbl;

    // Seed root scope with hoisted entry constants so duplicate constants in block bodies merge into entry_values.
    for (ValueId ev : m.entry_values) {
        if (!ev || ev >= orig_ni)
            continue;
        const IrInst& ins = m.insts[ev];
        if ((ins.flags & IF_Dead) || (ins.op != Op::Const32 && ins.op != Op::Const64 && ins.op != Op::ConstBool))
            continue;
        ExprKey k;
        k.op = ins.op;
        k.ty = ins.ty;
        k.sub = ins.sub;
        k.nresults = ins.nresults;
        k.flags = ins.flags & ~IF_Dead;
        k.imm = ins.imm;
        pure_tbl.map.emplace(std::move(k), Entry{ev, entry, 0, 0, 0, true});
    }

    std::vector<ValueId> rep(orig_ni, 0);
    std::vector<ValueId> tuple_cse(orig_ni, 0);
    // Maps (tuple_id << 8 | elem_idx) -> scalar Extract ValueId located in tuple_id's own block at arm 0.
    std::unordered_map<uint64_t, ValueId> tuple_extracts;
    std::unordered_map<ValueId, std::vector<ValueId>> pending_after;

    auto resolve = [&](ValueId v) -> ValueId {
        if (!v || v >= orig_ni)
            return v;
        ValueId cur = v;
        while (cur < orig_ni && rep[cur])
            cur = rep[cur];
        ValueId p = v;
        while (p < orig_ni && rep[p]) {
            const ValueId nxt = rep[p];
            rep[p] = cur;
            p = nxt;
        }
        return cur;
    };

    const size_t lifted_n = m.low_from ? m.low_from->insts.size() : 0;

    // Algebraic simplification of LowAddrAdd / LowAddr48 on resolved operands (returns replacement ValueId if the op
    // collapses to an identity, or 0 if it stays as an instruction — possibly with folded operands).
    auto simplify_addr_op = [&](ValueId id, IrInst& ins, BlockId b, uint32_t cur_arm) -> ValueId {
        auto can_replace_with = [&](ValueId target) -> bool {
            if (!target || target == id || m.insts[target].ty != ins.ty)
                return false;
            const bool t_entry = target < orig_ni && is_entry_val[target];
            const BlockId tblk = m.insts[target].block;
            if (!t_entry && !cfg_dominates_checked(g, tblk, b))
                return false;
            if (merge_pinned[id] && !(!t_entry && tblk == b && cur_arm == 0))
                return false;
            if (lifted_n && id < lifted_n && target >= lifted_n)
                return false;
            return true;
        };

        if (ins.op == Op::LowAddrAdd) {
            ins.args[0] = resolve(ins.args[0]);
            if (ins.args[1])
                ins.args[1] = resolve(ins.args[1]);
            // Rule 1: fold constant U32 offset `w` into `imm[31:0]` when no 32-bit unsigned overflow occurs.
            if (ins.args[1]) {
                uint32_t kw = 0;
                if (m.is_const32(ins.args[1], kw)) {
                    const uint64_t sum = uint64_t(uint32_t(ins.imm)) + uint64_t(kw);
                    if (sum <= 0xffffffffull) {
                        ins.args[1] = 0;
                        ins.imm = (ins.imm & kLowAddrAlign4) | sum;
                        st.addr_folded++;
                    }
                }
            }
            // Rule 2: fold chained `LowAddrAdd(LowAddrAdd(base, w1, c1), w2, c2)`.
            if (ins.args[0] && m.insts[ins.args[0]].op == Op::LowAddrAdd) {
                const IrInst& inner = m.insts[ins.args[0]];
                const ValueId inner_base = resolve(inner.args[0]);
                const ValueId inner_w = resolve(inner.args[1]);
                const uint32_t inner_c = uint32_t(inner.imm);
                const bool inner_al = (inner.imm & kLowAddrAlign4) != 0;
                const ValueId outer_w = ins.args[1];
                const uint32_t outer_c = uint32_t(ins.imm);
                const bool outer_al = (ins.imm & kLowAddrAlign4) != 0;
                if (inner_al && !outer_w && outer_c == 0) {
                    if (can_replace_with(ins.args[0])) {
                        st.addr_folded++;
                        return ins.args[0];
                    }
                } else if (!inner_al && (!inner_w || !outer_w)) {
                    const uint64_t sum = uint64_t(inner_c) + uint64_t(outer_c);
                    if (sum <= 0xffffffffull && inner_base) {
                        ins.args[0] = inner_base;
                        ins.args[1] = inner_w ? inner_w : outer_w;
                        ins.imm = (outer_al ? kLowAddrAlign4 : 0ull) | sum;
                        st.addr_folded++;
                    }
                }
            }
            // Rule 3: identity `LowAddrAdd(a, 0, 0)` (no align4) -> `a`.
            if (!ins.args[1] && uint32_t(ins.imm) == 0 && !(ins.imm & kLowAddrAlign4)) {
                if (can_replace_with(ins.args[0])) {
                    st.addr_folded++;
                    return ins.args[0];
                }
            }
        } else if (ins.op == Op::LowAddr48) {
            ins.args[0] = resolve(ins.args[0]);
            const int32_t k2 = int32_t(uint32_t(ins.imm));
            if (ins.args[0]) {
                const IrInst& inner = m.insts[ins.args[0]];
                if (inner.op == Op::Addr48SignExt && k2 == 0) {
                    if (can_replace_with(ins.args[0])) {
                        st.addr_folded++;
                        return ins.args[0];
                    }
                } else if (inner.op == Op::LowAddr48) {
                    if (k2 == 0) {
                        if (can_replace_with(ins.args[0])) {
                            st.addr_folded++;
                            return ins.args[0];
                        }
                    } else {
                        const int32_t k1 = int32_t(uint32_t(inner.imm));
                        const int64_t sum = int64_t(k1) + int64_t(k2);
                        if (sum >= std::numeric_limits<int32_t>::min() && sum <= std::numeric_limits<int32_t>::max()) {
                            ins.args[0] = resolve(inner.args[0]);
                            ins.imm = uint64_t(uint32_t(int32_t(sum)));
                            st.addr_folded++;
                        }
                    }
                }
            }
        }
        return 0;
    };

    auto build_key = [&](const IrInst& ins, Op& word_src_out, ExprKey& k) -> bool {
        word_src_out = Op::Invalid;
        // Unify immutable uniform-block word loads: LowRootWord(blk, off, p) and Extract(LowBlockLoad(blk, base, p),
        // k) both load dword (blk, p, off) from set 2 binding `blk` (0..3; block 3 ignores p).
        if (ins.op == Op::LowRootWord) {
            const uint32_t blk = uint32_t(ins.imm & 0xffu);
            const uint64_t off = ins.imm >> 8;
            k.op = Op::LowRootWord;
            k.ty = Ty::U32;
            k.imm = uint64_t(blk) | (off << 8);
            k.args[0] = blk == 3 ? 0 : resolve(ins.args[0]);
            return true;
        }
        if (ins.op == Op::Extract && ins.ty == Ty::U32 && ins.args[0]) {
            const IrInst& ld = m.insts[ins.args[0]];
            if (ld.op == Op::LowBlockLoad) {
                word_src_out = Op::LowBlockLoad;
                const uint32_t blk = uint32_t(ld.imm >> 32);
                const uint64_t off = uint64_t(uint32_t(ld.imm)) + 4ull * ins.sub;
                k.op = Op::LowRootWord;
                k.ty = Ty::U32;
                k.imm = uint64_t(blk) | (off << 8);
                k.args[0] = blk == 3 ? 0 : resolve(ld.args[0]);
                return true;
            }
            if (opts.cse_ro_native && ld.op == Op::LowCbvLoad && !ld.extra.empty()) {
                uint32_t off_c = 0;
                if (m.is_const32(ld.extra[0], off_c)) {
                    const uint64_t boff = uint64_t(off_c & ~3u) + 4ull * ins.sub;
                    if (boff > 0xffffffffull)
                        return false;
                    word_src_out = Op::LowCbvLoad;
                    k.op = Op::LowCbvLoad;
                    k.ty = Ty::U32;
                    k.sub = 0xff;
                    k.imm = ld.imm;
                    for (int i = 0; i < 4; i++)
                        k.args[i] = resolve(ld.args[i]);
                    k.extra = {uint32_t(boff)};
                    return true;
                }
            }
            if (opts.cse_ro_native && ld.op == Op::LowSsboLoad && (ld.imm & kLowSsboReadOnly) &&
                !(ld.imm & kLowSsboRecords) && !(ld.flags & (IF_Glc | IF_Dlc)) && !ld.extra.empty()) {
                uint32_t off_c = 0;
                if (m.is_const32(ld.extra[0], off_c)) {
                    const uint64_t boff = uint64_t(off_c & ~3u) + 4ull * ins.sub;
                    if (boff > 0xffffffffull)
                        return false;
                    word_src_out = Op::LowSsboLoad;
                    k.op = Op::LowSsboLoad;
                    k.ty = Ty::U32;
                    k.sub = 0xff;
                    k.imm = ld.imm;
                    for (int i = 0; i < 4; i++)
                        k.args[i] = resolve(ld.args[i]);
                    k.extra = {uint32_t(boff)};
                    return true;
                }
            }
            if (opts.cse_guarded_loads && ld.op == Op::LowGuardedLoad) {
                const uint64_t boff = uint64_t(uint32_t(ld.imm)) + 4ull * ins.sub;
                if (boff > 0xffffffffull || ld.extra.size() < 2)
                    return false;
                word_src_out = Op::LowGuardedLoad;
                k.op = Op::LowGuardedLoad;
                k.ty = Ty::U32;
                k.sub = 0xff;
                k.imm = 0;
                k.args[0] = resolve(ld.args[0]);
                k.args[1] = resolve(ld.extra[0]);
                k.args[2] = resolve(ld.extra[1]);
                k.extra = {uint32_t(boff)};
                return true;
            }
            if (opts.cse_ro_buf_loads && ld.op == Op::LowLimitLoad && !(ld.imm & kLowLimitCoherent)) {
                uint32_t off_c = 0;
                if (m.is_const32(ld.args[1], off_c) && ld.extra.size() >= 5) {
                    const uint64_t boff = uint64_t(off_c & ~3u) + 4ull * ins.sub;
                    if (boff > 0xffffffffull)
                        return false;
                    word_src_out = Op::LowLimitLoad;
                    k.op = Op::LowLimitLoad;
                    k.ty = Ty::U32;
                    k.sub = 0xff;
                    k.imm = 0;
                    k.args[0] = resolve(ld.args[0]);
                    k.args[1] = resolve(ld.args[2]);
                    k.args[2] = resolve(ld.extra[0]);
                    k.args[3] = resolve(ld.extra[1]);
                    k.extra.push_back(uint32_t(boff));
                    return true;
                }
            }
        }
        k.op = ins.op;
        k.ty = ins.ty;
        k.sub = ins.sub;
        k.nresults = ins.nresults;
        k.flags = ins.flags & ~IF_Dead;
        k.imm = ins.imm;
        for (int i = 0; i < 4; i++)
            k.args[i] = resolve(ins.args[i]);
        k.extra.reserve(ins.extra.size());
        for (ValueId e : ins.extra)
            k.extra.push_back(resolve(e));
        if (is_commutative_binop(k.op) && k.args[0] > k.args[1])
            std::swap(k.args[0], k.args[1]);
        else if ((k.op == Op::ICmp || k.op == Op::ICmp64) && k.args[0] > k.args[1]) {
            std::swap(k.args[0], k.args[1]);
            k.sub = flip_icmp_pred(k.sub);
        }
        return true;
    };

    // Dominator-tree DFS with arm-scoped GVN and loop-region tracking.
    uint32_t next_arm_id = 1;
    uint32_t next_loop_region = 1;
    auto dfs = [&](auto&& self, BlockId b, uint32_t parent_loop_region, uint32_t parent_inner_hdr) -> void {
        const size_t pure_mark = pure_tbl.push();
        const size_t mem_mark = mem_tbl.push();

        uint32_t cur_loop_region = parent_loop_region;
        if (b != entry && (loops.is_hdr[b] || loops.exits_loop[b] || loops.inner_hdr[b] != parent_inner_hdr))
            cur_loop_region = next_loop_region++;
        const uint32_t cur_rpo = dom[2 * b];

        if (track_write_free && dirty_from_idom[b])
            mem_tbl.clear_scoped();

        const IrBlock& B = m.blocks[b];

        struct ArmFrame {
            uint32_t parent_arm = 0;
            size_t pure_mark = 0;
            size_t mem_mark = 0;
            bool exec = false;
            bool any_clobber = false;
        };
        std::vector<ArmFrame> arms;
        uint32_t cur_arm = 0;

        for (ValueId id : B.body) {
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;

            // Maintain arm scopes across LowIf / LowElse / LowEndIf.
            if (ins.op == Op::LowIf) {
                arms.push_back({cur_arm, pure_tbl.push(), mem_tbl.push(), (ins.imm & kLowIfExec) != 0, false});
                cur_arm = next_arm_id++;
                continue;
            }
            if (ins.op == Op::LowElse) {
                if (!arms.empty()) {
                    pure_tbl.pop(arms.back().pure_mark);
                    mem_tbl.pop(arms.back().mem_mark);
                    arms.back().pure_mark = pure_tbl.push();
                    arms.back().mem_mark = mem_tbl.push();
                    cur_arm = next_arm_id++;
                }
                continue;
            }
            if (ins.op == Op::LowEndIf) {
                if (!arms.empty()) {
                    const bool arm_clobbered = arms.back().any_clobber;
                    pure_tbl.pop(arms.back().pure_mark);
                    mem_tbl.pop(arms.back().mem_mark);
                    cur_arm = arms.back().parent_arm;
                    arms.pop_back();
                    if (arm_clobbered) {
                        if (!arms.empty())
                            arms.back().any_clobber = true;
                        if (track_write_free)
                            mem_tbl.clear_scoped();
                    }
                }
                continue;
            }
            if (ins.op == Op::LowMerge)
                continue;

            // Memory clobber invalidates write-free (Tier 2) loads only.
            if (is_buf_mem_clobber(ins.op)) {
                if (!arms.empty())
                    arms.back().any_clobber = true;
                if (track_write_free)
                    mem_tbl.clear_scoped();
                continue;
            }

            // Algebraic simplification on LowAddrAdd / LowAddr48 before CSE lookup.
            if (opts.simplify_addr && (ins.op == Op::LowAddrAdd || ins.op == Op::LowAddr48)) {
                if (const ValueId folded = simplify_addr_op(id, ins, b, cur_arm)) {
                    rep[id] = folded;
                    note_cse_stat(ins.op, st);
                    continue;
                }
            }

            // Post-lowering scalar algebraic identities (only on instructions created during lowering).
            if (opts.simplify_post_scalar && (!lifted_n || id >= lifted_n) && is_pure_scalar_op(ins) &&
                !merge_pinned[id]) {
                const Op sop = ins.op;
                const Ty sty = ins.ty;
                const ValueId a0 = resolve(ins.args[0]);
                const ValueId a1 = resolve(ins.args[1]);
                const ValueId a2 = resolve(ins.args[2]);
                auto can_fold_val = [&](ValueId target) -> bool {
                    if (!target || target == id || m.insts[target].ty != sty)
                        return false;
                    const bool t_entry =
                        (target < orig_ni && is_entry_val[target]) || is_hoisted_or_param_op(m.insts[target].op);
                    return t_entry || cfg_dominates_checked(g, m.insts[target].block, b);
                };
                bool cb0 = false, cb1 = false;
                uint32_t c0 = 0, c1 = 0;
                ValueId folded_val = 0;
                switch (sop) {
                case Op::LNot:
                    if (m.is_const_bool(a0, cb0))
                        folded_val = m.cbool(!cb0);
                    break;
                case Op::LAnd:
                    if (m.is_const_bool(a0, cb0))
                        folded_val = cb0 ? a1 : m.cbool(false);
                    else if (m.is_const_bool(a1, cb1))
                        folded_val = cb1 ? a0 : m.cbool(false);
                    else if (a0 == a1)
                        folded_val = a0;
                    break;
                case Op::LOr:
                    if (m.is_const_bool(a0, cb0))
                        folded_val = cb0 ? m.cbool(true) : a1;
                    else if (m.is_const_bool(a1, cb1))
                        folded_val = cb1 ? m.cbool(true) : a0;
                    else if (a0 == a1)
                        folded_val = a0;
                    break;
                case Op::Select:
                    if (m.is_const_bool(a0, cb0))
                        folded_val = cb0 ? a1 : a2;
                    else if (a1 == a2)
                        folded_val = a1;
                    break;
                case Op::IAdd:
                case Op::IOr:
                case Op::IXor:
                    if (m.is_const32(a1, c1) && c1 == 0)
                        folded_val = a0;
                    else if (m.is_const32(a0, c0) && c0 == 0)
                        folded_val = a1;
                    else if (sop == Op::IOr && a0 == a1)
                        folded_val = a0;
                    break;
                case Op::IAnd:
                    if (m.is_const32(a1, c1) && c1 == ~0u)
                        folded_val = a0;
                    else if (m.is_const32(a0, c0) && c0 == ~0u)
                        folded_val = a1;
                    else if ((m.is_const32(a1, c1) && c1 == 0) || (m.is_const32(a0, c0) && c0 == 0))
                        folded_val = m.c32(0);
                    else if (a0 == a1)
                        folded_val = a0;
                    break;
                default:
                    break;
                }
                if (folded_val && can_fold_val(folded_val)) {
                    rep[id] = folded_val;
                    st.scalar_folded++;
                    continue;
                }
            }
            // Re-acquire reference in case m.cbool/m.c32 above grew m.insts (none grow unless folded_val!=0).
            IrInst& ins_cur = m.insts[id];
            const CseKind kind = classify_cse_candidate(m, id, ins_cur, opts, resolve);
            if (kind == CseKind::None)
                continue;

            // Copy canonicalization (respecting LowMerge arm pinning and CFG dominance).
            if (ins.op == Op::Copy) {
                const ValueId src = resolve(ins.args[0]);
                if (src && src != id && m.insts[src].ty == ins.ty) {
                    const bool src_entry = src < orig_ni && is_entry_val[src];
                    const BlockId sblk = m.insts[src].block;
                    const bool ok_dom = src_entry || cfg_dominates_checked(g, sblk, b);
                    const bool ok_pin = !merge_pinned[id] || (!src_entry && sblk == b && cur_arm == 0);
                    if (ok_dom && ok_pin) {
                        rep[id] = src;
                        note_cse_stat(Op::Copy, st);
                    }
                }
                continue;
            }

            // Cross-block Tuple-CSE Extract redirect: resolve Extract(tuple_B, k) to a scalar Extract(tuple_A, k)
            // placed in tuple_A's own block (at arm 0) so check_spills handles any cross-block spilling.
            if (ins.op == Op::Extract) {
                const ValueId raw_t = ins.args[0];
                if (raw_t && raw_t < orig_ni && tuple_cse[raw_t]) {
                    const ValueId cid = tuple_cse[raw_t];
                    const BlockId cblk = m.insts[cid].block;
                    if (!merge_pinned[id] && cfg_dominates_checked(g, cblk, b)) {
                        const uint64_t ek = (uint64_t(cid) << 8) | ins.sub;
                        ValueId target = 0;
                        if (auto eit = tuple_extracts.find(ek); eit != tuple_extracts.end()) {
                            target = eit->second;
                        } else {
                            IrInst ext;
                            ext.op = Op::Extract;
                            ext.ty = ins.ty;
                            ext.sub = ins.sub;
                            ext.block = cblk;
                            ext.orig_pc = m.insts[cid].orig_pc;
                            ext.fp_mode = m.insts[cid].fp_mode;
                            ext.scope = m.insts[cid].scope;
                            ext.args[0] = cid;
                            target = ValueId(m.insts.size());
                            m.insts.push_back(std::move(ext));
                            pending_after[cid].push_back(target);
                            tuple_extracts.emplace(ek, target);
                        }
                        rep[id] = target;
                        note_cse_stat(Op::Extract, st);
                        continue;
                    }
                }
            }

            Op word_src = Op::Invalid;
            ExprKey key;
            if (!build_key(ins, word_src, key))
                continue;

            ScopedTable& tbl =
                (kind == CseKind::WriteFreeLoad || kind == CseKind::GuardedLoadWord) ? mem_tbl : pure_tbl;
            if (auto it = tbl.map.find(key); it != tbl.map.end()) {
                const Entry& cand = it->second;
                const bool same_blk = !cand.entry_val && cand.blk == b;
                const bool same_arm = same_blk && cand.arm == cur_arm;
                const bool dom_ok = cand.entry_val || cfg_dominates_checked(g, cand.blk, b);
                const bool pin_ok = !merge_pinned[id] || same_arm;
                // Never replace a pre-lowering value (which carries as_lifted() provenance for spv_image / desc_plan
                // and original block placement) with a post-lowering value.
                const bool prov_ok = !lifted_n || id >= lifted_n || cand.id < lifted_n;
                const uint32_t rpo_dist = cur_rpo >= cand.rpo_pos ? (cur_rpo - cand.rpo_pos) : 0u;
                bool span_ok = true;
                if (kind == CseKind::BlockLoadWord) {
                    if (!opts.cse_block_load_loop)
                        span_ok = same_blk;
                    else
                        span_ok = same_blk || (cand.loop_region == cur_loop_region &&
                                               (!opts.block_load_rpo_span || rpo_dist <= opts.block_load_rpo_span));
                } else if (kind == CseKind::HeapLoad) {
                    const uint32_t load_words = ins.ty == Ty::Tuple ? ins.nresults : 1u;
                    const bool width_ok = !opts.max_xblk_heap_words || load_words <= opts.max_xblk_heap_words;
                    span_ok =
                        same_blk || (width_ok && (opts.cse_loads_cross_loop || cand.loop_region == cur_loop_region) &&
                                     (!opts.heap_load_rpo_span || rpo_dist <= opts.heap_load_rpo_span));
                } else if (kind == CseKind::GuardedLoadWord) {
                    const uint32_t load_words =
                        (ins.op == Op::Extract && ins.args[0]) ? m.insts[ins.args[0]].nresults : 1u;
                    const bool width_ok = !opts.max_xblk_guarded_words || load_words <= opts.max_xblk_guarded_words;
                    span_ok =
                        same_blk || (opts.guarded_load_rpo_span > 0 && width_ok &&
                                     cand.loop_region == cur_loop_region && rpo_dist <= opts.guarded_load_rpo_span);
                } else if (kind == CseKind::ImmutableLoad || kind == CseKind::WriteFreeLoad) {
                    const uint32_t load_words =
                        (ins.ty == Ty::Tuple)
                            ? ins.nresults
                            : ((ins.op == Op::Extract && ins.args[0]) ? m.insts[ins.args[0]].nresults : 1u);
                    const uint32_t max_w =
                        (kind == CseKind::ImmutableLoad) ? opts.max_xblk_native_words : opts.max_xblk_load_words;
                    const bool width_ok = !max_w || load_words <= max_w;
                    span_ok =
                        same_blk || (width_ok && (opts.cse_loads_cross_loop || cand.loop_region == cur_loop_region) &&
                                     (!opts.load_rpo_span || rpo_dist <= opts.load_rpo_span));
                }

                if (dom_ok && pin_ok && prov_ok && span_ok) {
                    if (ins.ty == Ty::Tuple) {
                        if (same_blk) {
                            rep[id] = cand.id;
                            note_cse_stat(ins.op, st, word_src);
                            continue;
                        }
                        if (cand.arm == 0) {
                            if (direct_tuple_use[id]) {
                                // Only direct cross-block tuple reuse allowed is from entry block (e.g. LowWitness ->
                                // LowTexelLoad) with matching opcode so verify_ir and tuple_vals dominance both hold.
                                if (cand.blk == entry && m.insts[cand.id].op == ins.op) {
                                    rep[id] = cand.id;
                                    note_cse_stat(ins.op, st, word_src);
                                    continue;
                                }
                            } else {
                                // All non-hint uses are Op::Extract: defer to scalar Extract(cand.id, k) in cand.blk.
                                tuple_cse[id] = cand.id;
                                note_cse_stat(ins.op, st, word_src);
                                continue;
                            }
                        }
                    } else {
                        rep[id] = cand.id;
                        if (word_src != Op::Invalid && ins.args[0] && ins.args[0] < orig_ni)
                            cse_load_src[ins.args[0]] = 1;
                        note_cse_stat(ins.op, st, word_src);
                        continue;
                    }
                }
            }

            // Record (or refresh when span/region prevented reuse of an earlier entry) in current scope.
            tbl.insert(key, Entry{id, b, cur_arm, cur_loop_region, cur_rpo, false});
            if (ins.op == Op::Extract && cur_arm == 0) {
                const ValueId t = resolve(ins.args[0]);
                if (t && m.insts[t].ty == Ty::Tuple && m.insts[t].block == b)
                    tuple_extracts.try_emplace((uint64_t(t) << 8) | ins.sub, id);
            }
        }

        // Unwind any unclosed arm frames (defensive; well-formed IR closes all arms inside the block).
        while (!arms.empty()) {
            pure_tbl.pop(arms.back().pure_mark);
            mem_tbl.pop(arms.back().mem_mark);
            arms.pop_back();
        }

        // Recurse into dominator-tree children (only arm-0 entries from `b` remain in tables).
        for (BlockId child : dom_children[b])
            self(self, child, cur_loop_region, loops.inner_hdr[b]);

        mem_tbl.pop(mem_mark);
        pure_tbl.pop(pure_mark);
    };

    dfs(dfs, entry, 0, loops.inner_hdr[entry]);

    // Insert any newly materialized cross-block Tuple Extracts right after their defining Tuple in its own block.
    if (!pending_after.empty()) {
        for (BlockId b : live_blocks) {
            auto& body = m.blocks[b].body;
            bool any = false;
            for (ValueId id : body) {
                if (pending_after.count(id)) {
                    any = true;
                    break;
                }
            }
            if (!any)
                continue;
            std::vector<ValueId> rebuilt;
            rebuilt.reserve(body.size() + 8);
            for (ValueId id : body) {
                rebuilt.push_back(id);
                if (auto pit = pending_after.find(id); pit != pending_after.end())
                    rebuilt.insert(rebuilt.end(), pit->second.begin(), pit->second.end());
            }
            body = std::move(rebuilt);
        }
    }

    // Rewrite all operands across the region using the final transitive `rep[]` map.
    auto rewrite_val = [&](ValueId& v) {
        if (v)
            v = resolve(v);
    };
    for (BlockId b : live_blocks) {
        IrBlock& B = m.blocks[b];
        for (ValueId pid : B.phis) {
            IrInst& ins = m.insts[pid];
            if (ins.flags & IF_Dead)
                continue;
            for (size_t k = 0; k < ins.extra.size(); k += 2)
                rewrite_val(ins.extra[k]);
        }
        for (ValueId id : B.body) {
            if (id < orig_ni && (rep[id] || tuple_cse[id]))
                continue;
            IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (int k = 0; k < 4; k++)
                rewrite_val(ins.args[k]);
            for (ValueId& v : ins.extra)
                rewrite_val(v);
        }
        if (B.term) {
            IrInst& tm = m.insts[B.term];
            for (int k = 0; k < 4; k++)
                rewrite_val(tm.args[k]);
            for (ValueId& v : tm.extra)
                rewrite_val(v);
        }
    }
    if (is_main) {
        for (ShellReturnState& sr : m.shell_returns) {
            rewrite_val(sr.exec);
            rewrite_val(sr.scc);
            for (auto& [r, v] : sr.regs)
                rewrite_val(v);
        }
        for (LockstepRegion& r : m.regions)
            rewrite_val(r.live_var);
        for (ValueId& v : m.sw_tlas_header_loads)
            rewrite_val(v);
    } else if (outlined_fn) {
        for (ValueId& rv : outlined_fn->ret_vals)
            rewrite_val(rv);
    }

    // Mark CSE-replaced instructions dead (for cross-block tuple_cse, only if zero live uses remain) and compact.
    std::vector<uint8_t> tuple_still_used(orig_ni, 0);
    auto note_live_tuple = [&](ValueId v) {
        if (v && v < orig_ni && tuple_cse[v])
            tuple_still_used[v] = 1;
    };
    for (BlockId b : live_blocks) {
        const IrBlock& B = m.blocks[b];
        for (ValueId id : B.body) {
            if (id < orig_ni && (rep[id] || tuple_cse[id]))
                continue;
            const IrInst& ins = m.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            for (ValueId a : ins.args)
                note_live_tuple(a);
            for (ValueId a : ins.extra)
                note_live_tuple(a);
        }
    }
    for (size_t id = 1; id < orig_ni; id++) {
        if (rep[id] || (tuple_cse[id] && !tuple_still_used[id]))
            m.insts[id].flags |= IF_Dead;
    }
    compact_block_bodies(m, live_blocks, is_main);
}

void optimize_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main,
                     OutlinedFn* outlined_fn, const LowOptOptions& opts, LowOptStats& st) {
    if (order.empty())
        return;
    std::vector<uint8_t> cse_load_src;
    if (opts.simplify_low_cf)
        run_low_cf_simplify_region(m, order, is_main, outlined_fn, st);
    if (opts.cse)
        run_low_cse_region(m, g, order, is_main, outlined_fn, opts, st, cse_load_src);
    if (opts.licm) {
        const uint32_t before = st.licm_hoisted;
        run_low_licm_region(m, g, order, is_main, st);
        if (opts.cse && st.licm_hoisted > before)
            run_low_cse_region(m, g, order, is_main, outlined_fn, opts, st, cse_load_src);
    }
    if (run_low_coalesce_region(m, order, is_main, opts, st) && opts.cse)
        run_low_cse_region(m, g, order, is_main, outlined_fn, opts, st, cse_load_src);
    if (opts.dce)
        run_low_dce_region(m, order, is_main, outlined_fn, cse_load_src, st);
    if (opts.trim_buf_addr_outputs)
        run_trim_buf_addr_outputs(m, order, is_main, st);
    run_low_sink_region(m, g, order, is_main, outlined_fn, st);
}

} // namespace

void run_low_opt(IrModule& m, const Cfg& g, const LowOptOptions& opts, LowOptStats* stats) {
    LowOptStats local;
    LowOptStats& st = stats ? *stats : local;
    optimize_region(m, g, m.rpo, /*is_main=*/true, nullptr, opts, st);
    for (OutlinedFn& fn : m.outlined) {
        if (!fn.cfg.order.empty())
            optimize_region(m, fn.cfg, fn.cfg.order, /*is_main=*/false, &fn, opts, st);
    }
}

} // namespace xlat::ir
