// Shared IR predicate, mask implication, and exec-operand helpers
// (shared by pass_fold.cpp, pass_exec_rbw.cpp, pass_unscalarize.cpp, pass_lockstep.cpp, spv_mem_origin.cpp).
#pragma once

#include <memory>

#include "ir.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::pred {

inline ValueId strip_copy(const IrModule& m, ValueId v, int max_depth = 16) {
    for (int d = 0; d < max_depth && v && v < m.insts.size() && m.insts[v].op == Op::Copy; d++)
        v = m.insts[v].args[0];
    return v;
}

inline ValueId peel_b1_not_stripped(const IrModule& m, ValueId b) {
    const IrInst& bi = m.insts[b];
    if (bi.op == Op::LNot)
        return strip_copy(m, bi.args[0]);
    if (bi.op == Op::LXor) {
        bool c = false;
        if (m.is_const_bool(bi.args[0], c) && c)
            return strip_copy(m, bi.args[1]);
        if (m.is_const_bool(bi.args[1], c) && c)
            return strip_copy(m, bi.args[0]);
    }
    return 0;
}

inline ValueId peel_b1_not(const IrModule& m, ValueId b) {
    b = strip_copy(m, b);
    return b ? peel_b1_not_stripped(m, b) : 0;
}

inline ValueId peel_mask_not_stripped(const IrModule& m, ValueId M) {
    const IrInst& mi = m.insts[M];
    if (mi.op == Op::MaskNot)
        return strip_copy(m, mi.args[0]);
    if (mi.op == Op::MaskXor) {
        bool c = false;
        if (m.is_const_mask(mi.args[0], c) && c)
            return strip_copy(m, mi.args[1]);
        if (m.is_const_mask(mi.args[1], c) && c)
            return strip_copy(m, mi.args[0]);
    }
    return 0;
}

inline ValueId peel_mask_not(const IrModule& m, ValueId M) {
    M = strip_copy(m, M);
    return M ? peel_mask_not_stripped(m, M) : 0;
}

// Any op that touches memory, images, LDS, exports, or side effects and carries an explicit exec_b1 operand.
inline bool is_predicated_effect_or_mem_op(Op op) {
    switch (op) {
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsRead:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
    case Op::Export:
        return true;
    default:
        return false;
    }
}

// Returns the explicit exec_b1 operand of a predicated op, or 0 if unpredicated.
inline ValueId op_exec_b1(const IrInst& ins) {
    switch (ins.op) {
    case Op::LaneSelect:
        return ins.args[0];
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
        return ins.extra.size() >= 4 ? ins.extra[3] : 0;
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
        return !ins.extra.empty() ? ins.extra[0] : 0;
    case Op::LdsRead:
        return ins.args[1];
    case Op::LdsWrite:
    case Op::LdsAtomic:
        return ins.args[3];
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        return ins.args[0];
    case Op::Export:
        return !ins.extra.empty() ? ins.extra[0] : 0;
    default:
        return 0;
    }
}

inline void set_op_exec_b1(IrInst& ins, ValueId new_eb) {
    switch (ins.op) {
    case Op::LaneSelect:
        ins.args[0] = new_eb;
        break;
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
        if (ins.extra.size() >= 4)
            ins.extra[3] = new_eb;
        break;
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
        if (!ins.extra.empty())
            ins.extra[0] = new_eb;
        break;
    case Op::LdsRead:
        ins.args[1] = new_eb;
        break;
    case Op::LdsWrite:
    case Op::LdsAtomic:
        ins.args[3] = new_eb;
        break;
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
        ins.args[0] = new_eb;
        break;
    case Op::Export:
        if (!ins.extra.empty())
            ins.extra[0] = new_eb;
        break;
    default:
        break;
    }
}

// --- Fast, zero-allocation shallow propositional helpers (for hot-loop callers such as pass_fold / pass_exec_rbw) ---

inline bool b1_implies_fast(const IrModule& m, ValueId sub, ValueId sup, int& budget, int depth);
inline bool mask_bit_implies_b1_fast(const IrModule& m, ValueId mask, ValueId b, int& budget, int depth);
inline bool b1_implies_mask_fast(const IrModule& m, ValueId b, ValueId mask, int& budget, int depth);
inline bool b1_disjoint_fast(const IrModule& m, ValueId a, ValueId b, int& budget, int depth);

inline bool mask_implies_fast(const IrModule& m, ValueId sub, ValueId sup, int& budget, int depth) {
    if (!sub || !sup || depth > 8 || --budget < 0)
        return false;
    sub = strip_copy(m, sub, 8);
    sup = strip_copy(m, sup, 8);
    if (sub == sup)
        return true;
    bool c = false;
    if (m.is_const_mask(sub, c) && !c)
        return true;
    if (m.is_const_mask(sup, c) && c)
        return true;
    const IrInst& si = m.insts[sub];
    const IrInst& ui = m.insts[sup];
    if (si.op == Op::MaskAnd && (mask_implies_fast(m, si.args[0], sup, budget, depth + 1) ||
                                 mask_implies_fast(m, si.args[1], sup, budget, depth + 1)))
        return true;
    if (si.op == Op::MaskAndN2 && mask_implies_fast(m, si.args[0], sup, budget, depth + 1))
        return true;
    if (si.op == Op::MaskOr)
        return mask_implies_fast(m, si.args[0], sup, budget, depth + 1) &&
               mask_implies_fast(m, si.args[1], sup, budget, depth + 1);
    if (ui.op == Op::MaskAnd)
        return mask_implies_fast(m, sub, ui.args[0], budget, depth + 1) &&
               mask_implies_fast(m, sub, ui.args[1], budget, depth + 1);
    if (ui.op == Op::MaskOr && (mask_implies_fast(m, sub, ui.args[0], budget, depth + 1) ||
                                mask_implies_fast(m, sub, ui.args[1], budget, depth + 1)))
        return true;
    if (ui.op == Op::MaskWqm)
        return mask_implies_fast(m, sub, ui.args[0], budget, depth + 1);
    if (si.op == Op::MaskFromLane && ui.op == Op::MaskFromLane)
        return b1_implies_fast(m, si.args[0], ui.args[0], budget, depth + 1);
    if (si.op == Op::MaskFromLane && b1_implies_mask_fast(m, si.args[0], sup, budget, depth + 1))
        return true;
    return false;
}

inline bool b1_implies_mask_fast(const IrModule& m, ValueId b, ValueId mask, int& budget, int depth) {
    if (!b || !mask || depth > 8 || --budget < 0)
        return false;
    b = strip_copy(m, b, 8);
    mask = strip_copy(m, mask, 8);
    bool c = false;
    if (m.is_const_bool(b, c) && !c)
        return true;
    if (m.is_const_mask(mask, c) && c)
        return true;
    const IrInst& bi = m.insts[b];
    const IrInst& mi = m.insts[mask];
    if (bi.op == Op::MaskLaneBit && mask_implies_fast(m, bi.args[0], mask, budget, depth + 1))
        return true;
    if (mi.op == Op::MaskWqm)
        return b1_implies_mask_fast(m, b, mi.args[0], budget, depth + 1);
    if (mi.op == Op::MaskFromLane && b1_implies_fast(m, b, mi.args[0], budget, depth + 1))
        return true;
    if (mi.op == Op::MaskAnd)
        return b1_implies_mask_fast(m, b, mi.args[0], budget, depth + 1) &&
               b1_implies_mask_fast(m, b, mi.args[1], budget, depth + 1);
    if (mi.op == Op::MaskOr)
        return b1_implies_mask_fast(m, b, mi.args[0], budget, depth + 1) ||
               b1_implies_mask_fast(m, b, mi.args[1], budget, depth + 1);
    if (bi.op == Op::LAnd)
        return b1_implies_mask_fast(m, bi.args[0], mask, budget, depth + 1) ||
               b1_implies_mask_fast(m, bi.args[1], mask, budget, depth + 1);
    if (bi.op == Op::LOr)
        return b1_implies_mask_fast(m, bi.args[0], mask, budget, depth + 1) &&
               b1_implies_mask_fast(m, bi.args[1], mask, budget, depth + 1);
    return false;
}

inline bool mask_bit_implies_b1_fast(const IrModule& m, ValueId mask, ValueId b, int& budget, int depth) {
    if (!mask || !b || depth > 8 || --budget < 0)
        return false;
    mask = strip_copy(m, mask, 8);
    b = strip_copy(m, b, 8);
    bool c = false;
    if (m.is_const_mask(mask, c) && !c)
        return true;
    if (m.is_const_bool(b, c) && c)
        return true;
    const IrInst& mi = m.insts[mask];
    const IrInst& bi = m.insts[b];
    if (mi.op == Op::MaskFromLane && b1_implies_fast(m, mi.args[0], b, budget, depth + 1))
        return true;
    if (bi.op == Op::MaskLaneBit && mask_implies_fast(m, mask, bi.args[0], budget, depth + 1))
        return true;
    if (mi.op == Op::MaskAnd && (mask_bit_implies_b1_fast(m, mi.args[0], b, budget, depth + 1) ||
                                 mask_bit_implies_b1_fast(m, mi.args[1], b, budget, depth + 1)))
        return true;
    if (mi.op == Op::MaskAndN2 && mask_bit_implies_b1_fast(m, mi.args[0], b, budget, depth + 1))
        return true;
    if (mi.op == Op::MaskOr)
        return mask_bit_implies_b1_fast(m, mi.args[0], b, budget, depth + 1) &&
               mask_bit_implies_b1_fast(m, mi.args[1], b, budget, depth + 1);
    if (bi.op == Op::LAnd)
        return mask_bit_implies_b1_fast(m, mask, bi.args[0], budget, depth + 1) &&
               mask_bit_implies_b1_fast(m, mask, bi.args[1], budget, depth + 1);
    if (bi.op == Op::LOr && (mask_bit_implies_b1_fast(m, mask, bi.args[0], budget, depth + 1) ||
                             mask_bit_implies_b1_fast(m, mask, bi.args[1], budget, depth + 1)))
        return true;
    return false;
}

inline bool b1_implies_fast(const IrModule& m, ValueId sub, ValueId sup, int& budget, int depth) {
    if (!sub || !sup || depth > 8 || --budget < 0)
        return false;
    sub = strip_copy(m, sub, 8);
    sup = strip_copy(m, sup, 8);
    if (sub == sup)
        return true;
    bool c = false;
    if (m.is_const_bool(sub, c) && !c)
        return true;
    if (m.is_const_bool(sup, c) && c)
        return true;
    const IrInst& si = m.insts[sub];
    const IrInst& ui = m.insts[sup];
    if (si.op == Op::LAnd && (b1_implies_fast(m, si.args[0], sup, budget, depth + 1) ||
                              b1_implies_fast(m, si.args[1], sup, budget, depth + 1)))
        return true;
    if (ui.op == Op::LAnd)
        return b1_implies_fast(m, sub, ui.args[0], budget, depth + 1) &&
               b1_implies_fast(m, sub, ui.args[1], budget, depth + 1);
    if (si.op == Op::LOr)
        return b1_implies_fast(m, si.args[0], sup, budget, depth + 1) &&
               b1_implies_fast(m, si.args[1], sup, budget, depth + 1);
    if (ui.op == Op::LOr && (b1_implies_fast(m, sub, ui.args[0], budget, depth + 1) ||
                             b1_implies_fast(m, sub, ui.args[1], budget, depth + 1)))
        return true;
    if (si.op == Op::LNot && ui.op == Op::LNot && si.args[0] && ui.args[0])
        return b1_implies_fast(m, ui.args[0], si.args[0], budget, depth + 1);
    if (si.op == Op::MaskLaneBit && ui.op == Op::MaskLaneBit)
        return mask_implies_fast(m, si.args[0], ui.args[0], budget, depth + 1);
    if (si.op == Op::MaskLaneBit && mask_bit_implies_b1_fast(m, si.args[0], sup, budget, depth + 1))
        return true;
    if (ui.op == Op::MaskLaneBit && b1_implies_mask_fast(m, sub, ui.args[0], budget, depth + 1))
        return true;
    return false;
}

inline bool b1_disjoint_fast(const IrModule& m, ValueId a, ValueId b, int& budget, int depth) {
    if (!a || !b || depth > 6 || --budget < 0)
        return false;
    a = strip_copy(m, a, 8);
    b = strip_copy(m, b, 8);
    bool c = false;
    if ((m.is_const_bool(a, c) && !c) || (m.is_const_bool(b, c) && !c))
        return true;
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (ai.op == Op::LNot && b1_implies_fast(m, b, ai.args[0], budget, depth + 1))
        return true;
    if (bi.op == Op::LNot && b1_implies_fast(m, a, bi.args[0], budget, depth + 1))
        return true;
    if (ai.op == Op::LAnd && (b1_disjoint_fast(m, ai.args[0], b, budget, depth + 1) ||
                              b1_disjoint_fast(m, ai.args[1], b, budget, depth + 1)))
        return true;
    if (bi.op == Op::LAnd && (b1_disjoint_fast(m, a, bi.args[0], budget, depth + 1) ||
                              b1_disjoint_fast(m, a, bi.args[1], budget, depth + 1)))
        return true;
    if (ai.op == Op::MaskLaneBit && m.insts[ai.args[0]].op == Op::MaskAndN2 &&
        b1_implies_mask_fast(m, b, m.insts[ai.args[0]].args[1], budget, depth + 1))
        return true;
    if (bi.op == Op::MaskLaneBit && m.insts[bi.args[0]].op == Op::MaskAndN2 &&
        b1_implies_mask_fast(m, a, m.insts[bi.args[0]].args[1], budget, depth + 1))
        return true;
    return false;
}

inline bool b1_covers_fast(const IrModule& m, ValueId a, ValueId b, int& budget, int depth) {
    if (!a || !b || depth > 6 || --budget < 0)
        return false;
    a = strip_copy(m, a, 8);
    b = strip_copy(m, b, 8);
    bool c = false;
    if ((m.is_const_bool(a, c) && c) || (m.is_const_bool(b, c) && c))
        return true;
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (ai.op == Op::LNot && b1_implies_fast(m, ai.args[0], b, budget, depth + 1))
        return true;
    if (bi.op == Op::LNot && b1_implies_fast(m, bi.args[0], a, budget, depth + 1))
        return true;
    if (ai.op == Op::LOr &&
        (b1_covers_fast(m, ai.args[0], b, budget, depth + 1) || b1_covers_fast(m, ai.args[1], b, budget, depth + 1)))
        return true;
    if (bi.op == Op::LOr &&
        (b1_covers_fast(m, a, bi.args[0], budget, depth + 1) || b1_covers_fast(m, a, bi.args[1], budget, depth + 1)))
        return true;
    return false;
}

inline bool b1_implies(const IrModule& m, ValueId sub, ValueId sup) {
    int budget = 64;
    return b1_implies_fast(m, sub, sup, budget, 0);
}
inline bool mask_implies(const IrModule& m, ValueId sub, ValueId sup) {
    int budget = 64;
    return mask_implies_fast(m, sub, sup, budget, 0);
}
inline bool mask_bit_implies_b1(const IrModule& m, ValueId mask, ValueId b) {
    int budget = 64;
    return mask_bit_implies_b1_fast(m, mask, b, budget, 0);
}
inline bool b1_disjoint(const IrModule& m, ValueId a, ValueId b) {
    int budget = 64;
    return b1_disjoint_fast(m, a, b, budget, 0);
}
inline bool b1_covers(const IrModule& m, ValueId a, ValueId b) {
    int budget = 64;
    return b1_covers_fast(m, a, b, budget, 0);
}

// --- Full memoized, co-inductive predicate & mask prover (shared by pass_unscalarize & pass_exec_rbw) ---

inline constexpr int kMaxDeepDepth = 16;

// A search's proven pairs: key -> uint8_t state:
//   255 = proven true (independent of depth and active co-inductive assumptions)
//   1   = proven exact false (no depth/budget/active-depth limit hit)
//   2+d = false at any depth >= d (depth limit hit; shallower queries retry)
// A search is started for nearly every question a pass asks and most prove a handful of pairs, so the first pairs live
// in the state itself and only a long search allocates. Keys are never 0 (ImpState::key's tag is 1 or more).
class ImpMemo {
  public:
    void clear() {
        if (used_ == 0)
            return;
        if (heap_keys_.empty()) {
            std::fill(std::begin(inline_keys_), std::end(inline_keys_), 0ull);
        } else {
            std::fill(heap_keys_.begin(), heap_keys_.end(), 0ull);
        }
        used_ = 0;
    }
    const uint8_t* find(uint64_t k) const {
        const uint64_t* keys = heap_keys_.empty() ? inline_keys_ : heap_keys_.data();
        const uint8_t* vals = heap_keys_.empty() ? inline_vals_ : heap_vals_.get();
        for (uint32_t i = slot(k, cap_);; i = (i + 1) & (cap_ - 1)) {
            if (keys[i] == k)
                return &vals[i];
            if (!keys[i])
                return nullptr;
        }
    }
    void set(uint64_t k, uint8_t v) {
        if ((used_ + 1) * 2 > cap_)
            grow();
        uint64_t* keys = heap_keys_.empty() ? inline_keys_ : heap_keys_.data();
        uint8_t* vals = heap_keys_.empty() ? inline_vals_ : heap_vals_.get();
        uint32_t i = slot(k, cap_);
        while (keys[i] && keys[i] != k)
            i = (i + 1) & (cap_ - 1);
        used_ += !keys[i];
        keys[i] = k;
        vals[i] = v;
    }
    void set_min_lim(uint64_t k, uint8_t nv) {
        if ((used_ + 1) * 2 > cap_)
            grow();
        uint64_t* keys = heap_keys_.empty() ? inline_keys_ : heap_keys_.data();
        uint8_t* vals = heap_keys_.empty() ? inline_vals_ : heap_vals_.get();
        uint32_t i = slot(k, cap_);
        while (keys[i] && keys[i] != k)
            i = (i + 1) & (cap_ - 1);
        if (!keys[i]) {
            used_++;
            keys[i] = k;
            vals[i] = nv;
        } else if (vals[i] != 255 && vals[i] != 1 && nv < vals[i]) {
            vals[i] = nv;
        }
    }

  private:
    static constexpr uint32_t kInline = 32;
    static uint32_t slot(uint64_t k, uint32_t cap) { return uint32_t((k * 0x9e3779b97f4a7c15ull) >> 32) & (cap - 1); }
    void grow() {
        const uint32_t ncap = cap_ * 4;
        std::vector<uint64_t> nk(ncap, 0);
        std::unique_ptr<uint8_t[]> nv(new uint8_t[ncap]);
        const uint64_t* keys = heap_keys_.empty() ? inline_keys_ : heap_keys_.data();
        const uint8_t* vals = heap_keys_.empty() ? inline_vals_ : heap_vals_.get();
        for (uint32_t i = 0; i < cap_; i++) {
            if (!keys[i])
                continue;
            uint32_t j = slot(keys[i], ncap);
            while (nk[j])
                j = (j + 1) & (ncap - 1);
            nk[j] = keys[i];
            nv[j] = vals[i];
        }
        heap_keys_ = std::move(nk);
        heap_vals_ = std::move(nv);
        cap_ = ncap;
    }
    uint64_t inline_keys_[kInline] = {};
    uint8_t inline_vals_[kInline];
    std::vector<uint64_t> heap_keys_;
    std::unique_ptr<uint8_t[]> heap_vals_;
    uint32_t cap_ = kInline, used_ = 0;
};

struct ImpState {
    int budget = 4096;
    ImpMemo memo;                 // 255 = true, 1 = false, 2+d = depth-limited false at depth >= d (when persistent)
    std::vector<uint64_t> active; // active co-inductive Phi-pair assumptions on the recursion stack
    size_t min_dep = SIZE_MAX;    // shallowest active-stack index hit during current subtree
    bool hit_lim = false;         // true if current subtree failed after hitting depth, budget, or active-depth limit
    bool persistent = false; // true when reused across queries via reset_budget() (enables depth-aware negative memo)

    void reset_budget(int b = 4096) {
        budget = b;
        min_dep = SIZE_MAX;
        hit_lim = false;
        persistent = true;
    }

    static uint64_t key(uint64_t tag, ValueId a, ValueId b) {
        return (tag << 60) | (uint64_t(a & 0x3fffffffu) << 30) | uint64_t(b & 0x3fffffffu);
    }
    bool lookup(uint64_t k, int depth, bool& out) {
        if (const uint8_t* hit = memo.find(k)) {
            const uint8_t v = *hit;
            if (v == 255) {
                out = true;
                return true;
            }
            if (v == 1) {
                out = false;
                return true;
            }
            if (depth >= int(v) - 2) {
                hit_lim = true;
                out = false;
                return true;
            }
            return false;
        }
        for (size_t i = 0; i < active.size(); i++) {
            if (active[i] == k) {
                if (i < min_dep)
                    min_dep = i;
                out = true;
                return true;
            }
        }
        return false;
    }
    void store(uint64_t k, int depth, bool res, size_t saved_min_dep, size_t cur_depth, bool saved_hit_lim) {
        const bool local_lim = hit_lim;
        if (res) {
            if (min_dep >= cur_depth)
                memo.set(k, 255);
        } else if (budget > 0) {
            if (!local_lim || !persistent) {
                memo.set(k, 1);
            } else if (cur_depth < 8 && depth >= 0 && depth < 250) {
                memo.set_min_lim(k, uint8_t(depth + 2));
            }
        }
        min_dep = std::min(saved_min_dep, min_dep);
        hit_lim = saved_hit_lim || (!res && local_lim);
    }
};

inline bool match_same_block_phis(const IrModule& m, ValueId a, ValueId b,
                                  std::vector<std::pair<ValueId, ValueId>>& pairs) {
    if (!a || !b || a == b)
        return false;
    const IrInst& pa = m.insts[a];
    const IrInst& pb = m.insts[b];
    if (pa.op != Op::Phi || pb.op != Op::Phi || pa.block != pb.block)
        return false;
    if (pa.extra.empty() || pa.extra.size() != pb.extra.size())
        return false;
    pairs.clear();
    pairs.reserve(pa.extra.size() / 2);
    for (size_t k = 0; k + 1 < pa.extra.size(); k += 2) {
        const ValueId va = pa.extra[k];
        const BlockId pred = pa.extra[k + 1];
        ValueId vb = 0;
        if (pb.extra[k + 1] == pred) {
            vb = pb.extra[k];
        } else {
            for (size_t j = 0; j + 1 < pb.extra.size(); j += 2) {
                if (pb.extra[j + 1] == pred) {
                    vb = pb.extra[j];
                    break;
                }
            }
        }
        if (!va || !vb)
            return false;
        pairs.push_back({va, vb});
    }
    return !pairs.empty();
}

// A one-sided Phi rule proves "phi R other" from "every incoming value R other", taking the goal itself as proven
// where the walk meets it again. The value coming in on a retreating edge is an earlier iteration's, so that step
// says something of this iteration only if `other` is the same value in both: defined in a block before the Phi's
// in reverse post-order (the blocks of a loop a retreating edge closes all come at or after its header), or at the
// entry. Without that the rule proved `p => !p` for `p = phi(false, !p)`. A Phi with no retreating edge compares
// values of one iteration, whatever `other` is. A Phi the order does not hold proves nothing this way.
inline bool held_across_phi(const IrModule& m, const IrInst& phi, const IrInst& other) {
    switch (other.op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::MaskConst:
    case Op::Undef:
    case Op::Entry:
    case Op::MaskEntry:
        return true;
    default:
        break;
    }
    const uint32_t at = m.rpo_pos(phi.block);
    if (at == ~0u)
        return false;
    if (m.rpo_pos(other.block) < at)
        return true; // defined before the Phi's block
    for (size_t i = 0; i + 1 < phi.extra.size(); i += 2)
        if (const uint32_t from = m.rpo_pos(BlockId(phi.extra[i + 1])); from != ~0u && from >= at)
            return false; // a retreating edge, and `other` at or after the Phi's block (or nowhere in the order)
    return true;
}

inline bool mask_sub_mask_impl(const IrModule& m, ValueId sub, ValueId sup, int depth, ImpState& st);
inline bool b1_imp_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st);
inline bool mask_imp_b1_impl(const IrModule& m, ValueId M, ValueId b, int depth, ImpState& st);
inline bool b1_imp_not_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st);
inline bool mask_disjoint_mask_impl(const IrModule& m, ValueId a, ValueId b, int depth, ImpState& st);
inline bool mask_imp_not_b1_impl(const IrModule& m, ValueId M, ValueId b, int depth, ImpState& st);
inline bool b1_equiv_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st);

inline bool b1_imp_b1_impl(const IrModule& m, ValueId sub, ValueId sup, int depth, ImpState& st) {
    if (!sub || !sup)
        return false;
    sub = strip_copy(m, sub);
    sup = strip_copy(m, sup);
    if (sub == sup)
        return true;
    bool c = false;
    if (m.is_const_bool(sub, c) && !c)
        return true;
    if (m.is_const_bool(sup, c) && c)
        return true;
    const IrInst& si = m.insts[sub];
    const IrInst& ui = m.insts[sup];
    if (si.op != Op::LAnd && si.op != Op::LOr && si.op != Op::MaskLaneBit && si.op != Op::Select && si.op != Op::Phi &&
        si.op != Op::LNot && si.op != Op::LXor && ui.op != Op::LAnd && ui.op != Op::LOr && ui.op != Op::MaskLaneBit &&
        ui.op != Op::Select)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(1, sub, sup);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    bool res = false;
    if (si.op == Op::LAnd &&
        (b1_imp_b1_impl(m, si.args[0], sup, depth + 1, st) || b1_imp_b1_impl(m, si.args[1], sup, depth + 1, st)))
        res = true;
    else if (si.op == Op::Phi && ui.op == Op::Phi && si.block == ui.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, sub, sup, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!b1_imp_b1_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (si.op == Op::Phi && cur_depth < 8 && !si.extra.empty() && held_across_phi(m, si, ui)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < si.extra.size(); i += 2) {
            if (!b1_imp_b1_impl(m, si.extra[i], sup, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    } else if (ui.op == Op::LAnd)
        res = b1_imp_b1_impl(m, sub, ui.args[0], depth + 1, st) && b1_imp_b1_impl(m, sub, ui.args[1], depth + 1, st);
    else if (si.op == Op::LOr)
        res = b1_imp_b1_impl(m, si.args[0], sup, depth + 1, st) && b1_imp_b1_impl(m, si.args[1], sup, depth + 1, st);
    else if (const ValueId nsub = peel_b1_not_stripped(m, sub), nsup = nsub ? peel_b1_not_stripped(m, sup) : 0;
             nsub && nsup)
        res = b1_imp_b1_impl(m, nsup, nsub, depth + 1, st);
    else if (si.op == Op::MaskLaneBit && ui.op == Op::MaskLaneBit)
        res = mask_sub_mask_impl(m, si.args[0], ui.args[0], depth + 1, st);
    else if (si.op == Op::MaskLaneBit && mask_imp_b1_impl(m, si.args[0], sup, depth + 1, st))
        res = true;
    else if (ui.op == Op::MaskLaneBit && b1_imp_mask_impl(m, sub, ui.args[0], depth + 1, st))
        res = true;
    else if (si.op == Op::Select && ui.op == Op::Select && strip_copy(m, si.args[0]) == strip_copy(m, ui.args[0]) &&
             b1_imp_b1_impl(m, si.args[1], ui.args[1], depth + 1, st) &&
             b1_imp_b1_impl(m, si.args[2], ui.args[2], depth + 1, st))
        res = true;
    else if (si.op == Op::Select && b1_imp_b1_impl(m, si.args[1], sup, depth + 1, st) &&
             b1_imp_b1_impl(m, si.args[2], sup, depth + 1, st))
        res = true;
    else if (ui.op == Op::Select && b1_imp_b1_impl(m, sub, ui.args[1], depth + 1, st) &&
             b1_imp_b1_impl(m, sub, ui.args[2], depth + 1, st))
        res = true;
    else if (ui.op == Op::LOr &&
             (b1_imp_b1_impl(m, sub, ui.args[0], depth + 1, st) || b1_imp_b1_impl(m, sub, ui.args[1], depth + 1, st)))
        res = true;
    else if (si.op == Op::LXor && ui.op == Op::LXor) {
        auto eq_b1 = [&](ValueId x, ValueId y) {
            return b1_imp_b1_impl(m, x, y, depth + 1, st) && b1_imp_b1_impl(m, y, x, depth + 1, st);
        };
        res = (eq_b1(si.args[0], ui.args[0]) && eq_b1(si.args[1], ui.args[1])) ||
              (eq_b1(si.args[0], ui.args[1]) && eq_b1(si.args[1], ui.args[0]));
    }
    if (!res && si.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool mask_imp_b1_impl(const IrModule& m, ValueId M, ValueId b, int depth, ImpState& st) {
    if (!M || !b)
        return false;
    M = strip_copy(m, M);
    b = strip_copy(m, b);
    bool c = false;
    if (m.is_const_mask(M, c) && !c)
        return true;
    if (m.is_const_bool(b, c) && c)
        return true;
    const IrInst& mi = m.insts[M];
    const IrInst& bi = m.insts[b];
    if (mi.op != Op::MaskFromLane && mi.op != Op::MaskAnd && mi.op != Op::MaskAndN2 && mi.op != Op::MaskOr &&
        mi.op != Op::MaskSelect && mi.op != Op::MaskXor && mi.op != Op::MaskNot && mi.op != Op::Phi &&
        bi.op != Op::MaskLaneBit && bi.op != Op::LAnd && bi.op != Op::LOr && bi.op != Op::Select)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(2, M, b);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId nb = peel_b1_not_stripped(m, b);
    const ValueId nm = peel_mask_not_stripped(m, M);
    bool res = false;
    if (mi.op == Op::MaskFromLane && b1_imp_b1_impl(m, mi.args[0], b, depth + 1, st))
        res = true;
    else if (bi.op == Op::MaskLaneBit && mask_sub_mask_impl(m, M, bi.args[0], depth + 1, st))
        res = true;
    else if (nm && nb && b1_imp_mask_impl(m, nb, nm, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskAnd &&
             (mask_imp_b1_impl(m, mi.args[0], b, depth + 1, st) || mask_imp_b1_impl(m, mi.args[1], b, depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskAndN2 && (mask_imp_b1_impl(m, mi.args[0], b, depth + 1, st) ||
                                        (nb && b1_imp_mask_impl(m, nb, mi.args[1], depth + 1, st))))
        res = true;
    else if (bi.op == Op::LAnd)
        res = mask_imp_b1_impl(m, M, bi.args[0], depth + 1, st) && mask_imp_b1_impl(m, M, bi.args[1], depth + 1, st);
    else if (mi.op == Op::MaskOr)
        res = mask_imp_b1_impl(m, mi.args[0], b, depth + 1, st) && mask_imp_b1_impl(m, mi.args[1], b, depth + 1, st);
    else if (bi.op == Op::LOr &&
             (mask_imp_b1_impl(m, M, bi.args[0], depth + 1, st) || mask_imp_b1_impl(m, M, bi.args[1], depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskSelect && bi.op == Op::Select && strip_copy(m, mi.args[0]) == strip_copy(m, bi.args[0]) &&
             mask_imp_b1_impl(m, mi.args[1], bi.args[1], depth + 1, st) &&
             mask_imp_b1_impl(m, mi.args[2], bi.args[2], depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskSelect && mask_imp_b1_impl(m, mi.args[1], b, depth + 1, st) &&
             mask_imp_b1_impl(m, mi.args[2], b, depth + 1, st))
        res = true;
    else if (bi.op == Op::Select && mask_imp_b1_impl(m, M, bi.args[1], depth + 1, st) &&
             mask_imp_b1_impl(m, M, bi.args[2], depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskXor && bi.op == Op::LXor && b1_equiv_mask_impl(m, b, M, depth + 1, st))
        res = true;
    else if (mi.op == Op::Phi && bi.op == Op::Phi && mi.block == bi.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, M, b, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!mask_imp_b1_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (mi.op == Op::Phi && cur_depth < 8 && !mi.extra.empty() && held_across_phi(m, mi, bi)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < mi.extra.size(); i += 2) {
            if (!mask_imp_b1_impl(m, mi.extra[i], b, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    }
    if (!res && mi.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool mask_imp_not_b1_impl(const IrModule& m, ValueId M, ValueId b, int depth, ImpState& st) {
    if (!M || !b)
        return false;
    M = strip_copy(m, M);
    b = strip_copy(m, b);
    bool c = false;
    if (m.is_const_mask(M, c) && !c)
        return true;
    if (m.is_const_bool(b, c) && !c)
        return true;
    const IrInst& mi = m.insts[M];
    const IrInst& bi = m.insts[b];
    if (mi.op != Op::MaskOr && mi.op != Op::MaskNot && mi.op != Op::MaskXor && mi.op != Op::MaskAnd &&
        mi.op != Op::MaskAndN2 && mi.op != Op::MaskFromLane && mi.op != Op::MaskSelect && mi.op != Op::Phi &&
        bi.op != Op::LNot && bi.op != Op::LXor && bi.op != Op::LOr && bi.op != Op::MaskLaneBit && bi.op != Op::LAnd &&
        bi.op != Op::Select)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(7, M, b);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId nb = peel_b1_not_stripped(m, b);
    const ValueId nm = peel_mask_not_stripped(m, M);
    bool res = false;
    if (nb)
        res = mask_imp_b1_impl(m, M, nb, depth + 1, st);
    else if (bi.op == Op::LOr)
        res = mask_imp_not_b1_impl(m, M, bi.args[0], depth + 1, st) &&
              mask_imp_not_b1_impl(m, M, bi.args[1], depth + 1, st);
    else if (mi.op == Op::MaskOr)
        res = mask_imp_not_b1_impl(m, mi.args[0], b, depth + 1, st) &&
              mask_imp_not_b1_impl(m, mi.args[1], b, depth + 1, st);
    else if (bi.op == Op::MaskLaneBit && mask_disjoint_mask_impl(m, M, bi.args[0], depth + 1, st))
        res = true;
    else if (nm && b1_imp_mask_impl(m, b, nm, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskAnd && (mask_imp_not_b1_impl(m, mi.args[0], b, depth + 1, st) ||
                                      mask_imp_not_b1_impl(m, mi.args[1], b, depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskAndN2 && (mask_imp_not_b1_impl(m, mi.args[0], b, depth + 1, st) ||
                                        b1_imp_mask_impl(m, b, mi.args[1], depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskFromLane && b1_imp_not_mask_impl(m, b, M, depth + 1, st))
        res = true;
    else if (bi.op == Op::LAnd && (mask_imp_not_b1_impl(m, M, bi.args[0], depth + 1, st) ||
                                   mask_imp_not_b1_impl(m, M, bi.args[1], depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskSelect && mask_imp_not_b1_impl(m, mi.args[1], b, depth + 1, st) &&
             mask_imp_not_b1_impl(m, mi.args[2], b, depth + 1, st))
        res = true;
    else if (bi.op == Op::Select && mask_imp_not_b1_impl(m, M, bi.args[1], depth + 1, st) &&
             mask_imp_not_b1_impl(m, M, bi.args[2], depth + 1, st))
        res = true;
    else if (mi.op == Op::Phi && bi.op == Op::Phi && mi.block == bi.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, M, b, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!mask_imp_not_b1_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (mi.op == Op::Phi && cur_depth < 8 && !mi.extra.empty() && held_across_phi(m, mi, bi)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < mi.extra.size(); i += 2) {
            if (!mask_imp_not_b1_impl(m, mi.extra[i], b, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    }
    if (!res && mi.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool mask_disjoint_mask_impl(const IrModule& m, ValueId a, ValueId b, int depth, ImpState& st) {
    if (!a || !b)
        return false;
    a = strip_copy(m, a);
    b = strip_copy(m, b);
    bool c = false;
    if ((m.is_const_mask(a, c) && !c) || (m.is_const_mask(b, c) && !c))
        return true;
    if (a > b)
        std::swap(a, b);
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (ai.op != Op::MaskNot && ai.op != Op::MaskXor && ai.op != Op::MaskOr && ai.op != Op::MaskAndN2 &&
        ai.op != Op::MaskAnd && ai.op != Op::MaskFromLane && ai.op != Op::MaskSelect && bi.op != Op::MaskNot &&
        bi.op != Op::MaskXor && bi.op != Op::MaskOr && bi.op != Op::MaskAndN2 && bi.op != Op::MaskAnd &&
        bi.op != Op::MaskFromLane && bi.op != Op::MaskSelect)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(6, a, b);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId na = peel_mask_not_stripped(m, a);
    const ValueId nb = peel_mask_not_stripped(m, b);
    bool res = false;
    if (na && mask_sub_mask_impl(m, b, na, depth + 1, st))
        res = true;
    else if (nb && mask_sub_mask_impl(m, a, nb, depth + 1, st))
        res = true;
    else if (ai.op == Op::MaskOr)
        res = mask_disjoint_mask_impl(m, ai.args[0], b, depth + 1, st) &&
              mask_disjoint_mask_impl(m, ai.args[1], b, depth + 1, st);
    else if (bi.op == Op::MaskOr)
        res = mask_disjoint_mask_impl(m, a, bi.args[0], depth + 1, st) &&
              mask_disjoint_mask_impl(m, a, bi.args[1], depth + 1, st);
    else if (ai.op == Op::MaskAndN2 && (mask_sub_mask_impl(m, b, ai.args[1], depth + 1, st) ||
                                        mask_disjoint_mask_impl(m, ai.args[0], b, depth + 1, st)))
        res = true;
    else if (bi.op == Op::MaskAndN2 && (mask_sub_mask_impl(m, a, bi.args[1], depth + 1, st) ||
                                        mask_disjoint_mask_impl(m, a, bi.args[0], depth + 1, st)))
        res = true;
    else if (ai.op == Op::MaskAnd && (mask_disjoint_mask_impl(m, ai.args[0], b, depth + 1, st) ||
                                      mask_disjoint_mask_impl(m, ai.args[1], b, depth + 1, st)))
        res = true;
    else if (bi.op == Op::MaskAnd && (mask_disjoint_mask_impl(m, a, bi.args[0], depth + 1, st) ||
                                      mask_disjoint_mask_impl(m, a, bi.args[1], depth + 1, st)))
        res = true;
    else if (ai.op == Op::MaskFromLane && b1_imp_not_mask_impl(m, ai.args[0], b, depth + 1, st))
        res = true;
    else if (bi.op == Op::MaskFromLane && b1_imp_not_mask_impl(m, bi.args[0], a, depth + 1, st))
        res = true;
    else if (ai.op == Op::MaskSelect && mask_disjoint_mask_impl(m, ai.args[1], b, depth + 1, st) &&
             mask_disjoint_mask_impl(m, ai.args[2], b, depth + 1, st))
        res = true;
    else if (bi.op == Op::MaskSelect && mask_disjoint_mask_impl(m, a, bi.args[1], depth + 1, st) &&
             mask_disjoint_mask_impl(m, a, bi.args[2], depth + 1, st))
        res = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool b1_imp_not_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st) {
    if (!b || !M)
        return false;
    b = strip_copy(m, b);
    M = strip_copy(m, M);
    bool c = false;
    if (m.is_const_bool(b, c) && !c)
        return true;
    if (m.is_const_mask(M, c) && !c)
        return true;
    const IrInst& bi = m.insts[b];
    const IrInst& mi = m.insts[M];
    if (bi.op != Op::LNot && bi.op != Op::LXor && bi.op != Op::LOr && bi.op != Op::MaskLaneBit && bi.op != Op::LAnd &&
        bi.op != Op::Select && bi.op != Op::Phi && mi.op != Op::MaskOr && mi.op != Op::MaskNot &&
        mi.op != Op::MaskXor && mi.op != Op::MaskAnd && mi.op != Op::MaskAndN2 && mi.op != Op::MaskSelect)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(3, b, M);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId nb = peel_b1_not_stripped(m, b);
    const ValueId nm = peel_mask_not_stripped(m, M);
    bool res = false;
    if (nb && mi.op == Op::MaskFromLane &&
        (nb == strip_copy(m, mi.args[0]) || b1_imp_b1_impl(m, mi.args[0], nb, depth + 1, st)))
        res = true;
    else if (nb && mi.op != Op::MaskFromLane && mask_imp_b1_impl(m, M, nb, depth + 1, st))
        res = true;
    else if (bi.op == Op::LOr)
        res = b1_imp_not_mask_impl(m, bi.args[0], M, depth + 1, st) &&
              b1_imp_not_mask_impl(m, bi.args[1], M, depth + 1, st);
    else if (mi.op == Op::MaskOr)
        res = b1_imp_not_mask_impl(m, b, mi.args[0], depth + 1, st) &&
              b1_imp_not_mask_impl(m, b, mi.args[1], depth + 1, st);
    else if (bi.op == Op::MaskLaneBit && mask_disjoint_mask_impl(m, bi.args[0], M, depth + 1, st))
        res = true;
    else if (nm && b1_imp_mask_impl(m, b, nm, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskAnd && (b1_imp_not_mask_impl(m, b, mi.args[0], depth + 1, st) ||
                                      b1_imp_not_mask_impl(m, b, mi.args[1], depth + 1, st)))
        res = true;
    else if (mi.op == Op::MaskAndN2 && (b1_imp_not_mask_impl(m, b, mi.args[0], depth + 1, st) ||
                                        b1_imp_mask_impl(m, b, mi.args[1], depth + 1, st)))
        res = true;
    else if (bi.op == Op::LAnd && (b1_imp_not_mask_impl(m, bi.args[0], M, depth + 1, st) ||
                                   b1_imp_not_mask_impl(m, bi.args[1], M, depth + 1, st)))
        res = true;
    else if (bi.op == Op::Select && b1_imp_not_mask_impl(m, bi.args[1], M, depth + 1, st) &&
             b1_imp_not_mask_impl(m, bi.args[2], M, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskSelect && b1_imp_not_mask_impl(m, b, mi.args[1], depth + 1, st) &&
             b1_imp_not_mask_impl(m, b, mi.args[2], depth + 1, st))
        res = true;
    else if (bi.op == Op::Phi && mi.op == Op::Phi && bi.block == mi.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, b, M, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!b1_imp_not_mask_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (bi.op == Op::Phi && cur_depth < 8 && !bi.extra.empty() && held_across_phi(m, bi, mi)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < bi.extra.size(); i += 2) {
            if (!b1_imp_not_mask_impl(m, bi.extra[i], M, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    }
    if (!res && bi.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool b1_equiv_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st) {
    if (!b || !M)
        return false;
    b = strip_copy(m, b);
    M = strip_copy(m, M);
    bool cb = false, cm = false;
    if (m.is_const_bool(b, cb) && m.is_const_mask(M, cm))
        return cb == cm;
    const IrInst& bi = m.insts[b];
    const IrInst& mi = m.insts[M];
    if (mi.op == Op::MaskFromLane && strip_copy(m, mi.args[0]) == b)
        return true;
    if (bi.op == Op::MaskLaneBit && strip_copy(m, bi.args[0]) == M)
        return true;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(8, b, M);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId nb = peel_b1_not_stripped(m, b);
    const ValueId nm = peel_mask_not_stripped(m, M);
    bool res = false;
    if (mi.op == Op::MaskFromLane)
        res = b1_imp_b1_impl(m, b, mi.args[0], depth + 1, st) && b1_imp_b1_impl(m, mi.args[0], b, depth + 1, st);
    else if (bi.op == Op::MaskLaneBit)
        res =
            mask_sub_mask_impl(m, bi.args[0], M, depth + 1, st) && mask_sub_mask_impl(m, M, bi.args[0], depth + 1, st);
    else if (nb && nm)
        res = b1_equiv_mask_impl(m, nb, nm, depth + 1, st);
    else if ((bi.op == Op::LAnd && mi.op == Op::MaskAnd) || (bi.op == Op::LOr && mi.op == Op::MaskOr) ||
             (bi.op == Op::LXor && mi.op == Op::MaskXor))
        res = (b1_equiv_mask_impl(m, bi.args[0], mi.args[0], depth + 1, st) &&
               b1_equiv_mask_impl(m, bi.args[1], mi.args[1], depth + 1, st)) ||
              (b1_equiv_mask_impl(m, bi.args[0], mi.args[1], depth + 1, st) &&
               b1_equiv_mask_impl(m, bi.args[1], mi.args[0], depth + 1, st));
    else if (bi.op == Op::LAnd && mi.op == Op::MaskAndN2) {
        const ValueId nb0 = peel_b1_not(m, bi.args[0]);
        const ValueId nb1 = peel_b1_not(m, bi.args[1]);
        if (nb1 && b1_equiv_mask_impl(m, bi.args[0], mi.args[0], depth + 1, st) &&
            b1_equiv_mask_impl(m, nb1, mi.args[1], depth + 1, st))
            res = true;
        else if (nb0 && b1_equiv_mask_impl(m, bi.args[1], mi.args[0], depth + 1, st) &&
                 b1_equiv_mask_impl(m, nb0, mi.args[1], depth + 1, st))
            res = true;
    } else if (bi.op == Op::Select && mi.op == Op::MaskSelect && strip_copy(m, bi.args[0]) == strip_copy(m, mi.args[0]))
        res = b1_equiv_mask_impl(m, bi.args[1], mi.args[1], depth + 1, st) &&
              b1_equiv_mask_impl(m, bi.args[2], mi.args[2], depth + 1, st);
    else if (bi.op == Op::Phi && mi.op == Op::Phi && bi.block == mi.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, b, M, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!b1_equiv_mask_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    }
    if (!res && bi.op == Op::Phi && mi.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool b1_imp_mask_impl(const IrModule& m, ValueId b, ValueId M, int depth, ImpState& st) {
    if (!b || !M)
        return false;
    b = strip_copy(m, b);
    M = strip_copy(m, M);
    bool c = false;
    if (m.is_const_bool(b, c) && !c)
        return true;
    if (m.is_const_mask(M, c) && c)
        return true;
    const IrInst& mi = m.insts[M];
    const IrInst& bi = m.insts[b];
    if (mi.op != Op::MaskFromLane && mi.op != Op::MaskWqm && mi.op != Op::MaskAnd && mi.op != Op::MaskAndN2 &&
        mi.op != Op::MaskNot && mi.op != Op::MaskXor && mi.op != Op::MaskSelect && mi.op != Op::MaskOr &&
        bi.op != Op::MaskLaneBit && bi.op != Op::Select && bi.op != Op::LOr && bi.op != Op::Phi && bi.op != Op::LXor &&
        bi.op != Op::LAnd)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(4, b, M);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    bool res = false;
    if (mi.op == Op::MaskFromLane && b1_imp_b1_impl(m, b, mi.args[0], depth + 1, st))
        res = true;
    else if (bi.op == Op::MaskLaneBit && mask_sub_mask_impl(m, bi.args[0], M, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskWqm && b1_imp_mask_impl(m, b, mi.args[0], depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskAnd)
        res = b1_imp_mask_impl(m, b, mi.args[0], depth + 1, st) && b1_imp_mask_impl(m, b, mi.args[1], depth + 1, st);
    else if (mi.op == Op::MaskAndN2)
        res =
            b1_imp_mask_impl(m, b, mi.args[0], depth + 1, st) && b1_imp_not_mask_impl(m, b, mi.args[1], depth + 1, st);
    else if (const ValueId nm = peel_mask_not_stripped(m, M))
        res = b1_imp_not_mask_impl(m, b, nm, depth + 1, st);
    else if (bi.op == Op::Select && mi.op == Op::MaskSelect && strip_copy(m, bi.args[0]) == strip_copy(m, mi.args[0]) &&
             b1_imp_mask_impl(m, bi.args[1], mi.args[1], depth + 1, st) &&
             b1_imp_mask_impl(m, bi.args[2], mi.args[2], depth + 1, st))
        res = true;
    else if (bi.op == Op::Select && b1_imp_mask_impl(m, bi.args[1], M, depth + 1, st) &&
             b1_imp_mask_impl(m, bi.args[2], M, depth + 1, st))
        res = true;
    else if (mi.op == Op::MaskSelect && b1_imp_mask_impl(m, b, mi.args[1], depth + 1, st) &&
             b1_imp_mask_impl(m, b, mi.args[2], depth + 1, st))
        res = true;
    else if (bi.op == Op::LOr)
        res = b1_imp_mask_impl(m, bi.args[0], M, depth + 1, st) && b1_imp_mask_impl(m, bi.args[1], M, depth + 1, st);
    else if (bi.op == Op::Phi && mi.op == Op::Phi && bi.block == mi.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, b, M, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!b1_imp_mask_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (bi.op == Op::Phi && cur_depth < 8 && !bi.extra.empty() && held_across_phi(m, bi, mi)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < bi.extra.size(); i += 2) {
            if (!b1_imp_mask_impl(m, bi.extra[i], M, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    } else if (bi.op == Op::LXor && mi.op == Op::MaskXor) {
        res = (b1_equiv_mask_impl(m, bi.args[0], mi.args[0], depth + 1, st) &&
               b1_equiv_mask_impl(m, bi.args[1], mi.args[1], depth + 1, st)) ||
              (b1_equiv_mask_impl(m, bi.args[0], mi.args[1], depth + 1, st) &&
               b1_equiv_mask_impl(m, bi.args[1], mi.args[0], depth + 1, st));
    } else {
        if (bi.op == Op::LAnd &&
            (b1_imp_mask_impl(m, bi.args[0], M, depth + 1, st) || b1_imp_mask_impl(m, bi.args[1], M, depth + 1, st)))
            res = true;
        else if (mi.op == Op::MaskOr && (b1_imp_mask_impl(m, b, mi.args[0], depth + 1, st) ||
                                         b1_imp_mask_impl(m, b, mi.args[1], depth + 1, st)))
            res = true;
    }
    if (!res && bi.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool mask_sub_mask_impl(const IrModule& m, ValueId sub, ValueId sup, int depth, ImpState& st) {
    if (!sub || !sup)
        return false;
    sub = strip_copy(m, sub);
    sup = strip_copy(m, sup);
    if (sub == sup)
        return true;
    bool c = false;
    if (m.is_const_mask(sub, c) && !c)
        return true;
    if (m.is_const_mask(sup, c) && c)
        return true;
    const IrInst& si = m.insts[sub];
    const IrInst& ui = m.insts[sup];
    if (si.op != Op::MaskOr && si.op != Op::MaskSelect && si.op != Op::Phi && si.op != Op::MaskAnd &&
        si.op != Op::MaskAndN2 && si.op != Op::MaskFromLane && ui.op != Op::MaskAnd && ui.op != Op::MaskAndN2 &&
        ui.op != Op::MaskNot && ui.op != Op::MaskXor && ui.op != Op::MaskWqm && ui.op != Op::MaskSelect &&
        ui.op != Op::MaskOr)
        return false;
    if (depth > kMaxDeepDepth || --st.budget <= 0) {
        st.hit_lim = true;
        return false;
    }
    const uint64_t k = ImpState::key(5, sub, sup);
    bool cached = false;
    if (st.lookup(k, depth, cached))
        return cached;
    const size_t saved_min = st.min_dep;
    const size_t cur_depth = st.active.size();
    const bool saved_lim = st.hit_lim;
    st.min_dep = SIZE_MAX;
    st.hit_lim = false;
    const ValueId nsub = peel_mask_not_stripped(m, sub);
    const ValueId nsup = peel_mask_not_stripped(m, sup);
    bool res = false;
    if (ui.op == Op::MaskAnd)
        res = mask_sub_mask_impl(m, sub, ui.args[0], depth + 1, st) &&
              mask_sub_mask_impl(m, sub, ui.args[1], depth + 1, st);
    else if (ui.op == Op::MaskAndN2)
        res = mask_sub_mask_impl(m, sub, ui.args[0], depth + 1, st) &&
              mask_disjoint_mask_impl(m, sub, ui.args[1], depth + 1, st);
    else if (si.op == Op::MaskOr)
        res = mask_sub_mask_impl(m, si.args[0], sup, depth + 1, st) &&
              mask_sub_mask_impl(m, si.args[1], sup, depth + 1, st);
    else if (si.op == Op::MaskSelect)
        res = mask_sub_mask_impl(m, si.args[1], sup, depth + 1, st) &&
              mask_sub_mask_impl(m, si.args[2], sup, depth + 1, st);
    else if (nsub && nsup)
        res = mask_sub_mask_impl(m, nsup, nsub, depth + 1, st);
    else if (nsup)
        res = mask_disjoint_mask_impl(m, sub, nsup, depth + 1, st);
    else if (ui.op == Op::MaskWqm && mask_sub_mask_impl(m, sub, ui.args[0], depth + 1, st))
        res = true;
    else if (ui.op == Op::MaskSelect && mask_sub_mask_impl(m, sub, ui.args[1], depth + 1, st) &&
             mask_sub_mask_impl(m, sub, ui.args[2], depth + 1, st))
        res = true;
    else if (si.op == Op::Phi && ui.op == Op::Phi && si.block == ui.block && cur_depth < 8) {
        std::vector<std::pair<ValueId, ValueId>> pairs;
        if (match_same_block_phis(m, sub, sup, pairs)) {
            st.active.push_back(k);
            res = true;
            for (const auto& [va, vb] : pairs) {
                if (!mask_sub_mask_impl(m, va, vb, depth + 1, st)) {
                    res = false;
                    break;
                }
            }
            st.active.pop_back();
        }
    } else if (si.op == Op::Phi && cur_depth < 8 && !si.extra.empty() && held_across_phi(m, si, ui)) {
        st.active.push_back(k);
        res = true;
        for (size_t i = 0; i + 1 < si.extra.size(); i += 2) {
            if (!mask_sub_mask_impl(m, si.extra[i], sup, depth + 1, st)) {
                res = false;
                break;
            }
        }
        st.active.pop_back();
    } else {
        if (si.op == Op::MaskAnd && (mask_sub_mask_impl(m, si.args[0], sup, depth + 1, st) ||
                                     mask_sub_mask_impl(m, si.args[1], sup, depth + 1, st)))
            res = true;
        else if (si.op == Op::MaskAndN2 && mask_sub_mask_impl(m, si.args[0], sup, depth + 1, st))
            res = true;
        else if (si.op == Op::MaskFromLane && b1_imp_mask_impl(m, si.args[0], sup, depth + 1, st))
            res = true;
        else if (ui.op == Op::MaskOr && (mask_sub_mask_impl(m, sub, ui.args[0], depth + 1, st) ||
                                         mask_sub_mask_impl(m, sub, ui.args[1], depth + 1, st)))
            res = true;
    }
    if (!res && si.op == Op::Phi && cur_depth >= 8)
        st.hit_lim = true;
    st.store(k, depth, res, saved_min, cur_depth, saved_lim);
    return res;
}

inline bool b1_implies_deep(const IrModule& m, ValueId sub, ValueId sup) {
    ImpState st;
    return b1_imp_b1_impl(m, sub, sup, 0, st);
}
inline bool b1_implies_mask_deep(const IrModule& m, ValueId b, ValueId M) {
    ImpState st;
    return b1_imp_mask_impl(m, b, M, 0, st);
}
inline bool mask_implies_deep(const IrModule& m, ValueId sub, ValueId sup) {
    ImpState st;
    return mask_sub_mask_impl(m, sub, sup, 0, st);
}
inline bool mask_bit_implies_b1_deep(const IrModule& m, ValueId M, ValueId b) {
    ImpState st;
    return mask_imp_b1_impl(m, M, b, 0, st);
}
inline bool b1_disjoint_deep(const IrModule& m, ValueId a, ValueId b, int depth = 0) {
    if (!a || !b || depth > 8)
        return false;
    a = strip_copy(m, a);
    b = strip_copy(m, b);
    bool c = false;
    if ((m.is_const_bool(a, c) && !c) || (m.is_const_bool(b, c) && !c))
        return true;
    ImpState st;
    if (const ValueId na = peel_b1_not(m, a); na && b1_imp_b1_impl(m, b, na, 0, st))
        return true;
    if (const ValueId nb = peel_b1_not(m, b); nb && b1_imp_b1_impl(m, a, nb, 0, st))
        return true;
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (ai.op == Op::MaskLaneBit && b1_imp_not_mask_impl(m, b, ai.args[0], 0, st))
        return true;
    if (bi.op == Op::MaskLaneBit && b1_imp_not_mask_impl(m, a, bi.args[0], 0, st))
        return true;
    if (ai.op == Op::LAnd &&
        (b1_disjoint_deep(m, ai.args[0], b, depth + 1) || b1_disjoint_deep(m, ai.args[1], b, depth + 1)))
        return true;
    if (bi.op == Op::LAnd &&
        (b1_disjoint_deep(m, a, bi.args[0], depth + 1) || b1_disjoint_deep(m, a, bi.args[1], depth + 1)))
        return true;
    return false;
}

inline bool b1_covers_deep(const IrModule& m, ValueId a, ValueId b, int depth = 0) {
    if (!a || !b || depth > 8)
        return false;
    a = strip_copy(m, a);
    b = strip_copy(m, b);
    bool c = false;
    if ((m.is_const_bool(a, c) && c) || (m.is_const_bool(b, c) && c))
        return true;
    ImpState st;
    if (const ValueId na = peel_b1_not(m, a); na && b1_imp_b1_impl(m, na, b, 0, st))
        return true;
    if (const ValueId nb = peel_b1_not(m, b); nb && b1_imp_b1_impl(m, nb, a, 0, st))
        return true;
    const IrInst& ai = m.insts[a];
    const IrInst& bi = m.insts[b];
    if (ai.op == Op::LOr &&
        (b1_covers_deep(m, ai.args[0], b, depth + 1) || b1_covers_deep(m, ai.args[1], b, depth + 1)))
        return true;
    if (bi.op == Op::LOr &&
        (b1_covers_deep(m, a, bi.args[0], depth + 1) || b1_covers_deep(m, a, bi.args[1], depth + 1)))
        return true;
    return false;
}

} // namespace xlat::ir::pred
