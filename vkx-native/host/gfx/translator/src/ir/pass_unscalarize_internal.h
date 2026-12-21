// Shared internal helpers and Unscalarizer declaration for pass_unscalarize*.cpp.
#pragma once

#include "ir_pred.h"
#include "pass_unscalarize.h"
#include "wave_mode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::unscalar_detail {

constexpr int kMaxDepth = 16;

inline bool is_implicit_lod_sample(const IrInst& ins) {
    if (ins.op != Op::ImgSample)
        return false;
    const ImgSampleKind sk = ImgSampleKind(ins.sub);
    return sk == ImgSampleKind::Sample || sk == ImgSampleKind::SampleB || sk == ImgSampleKind::SampleO ||
           sk == ImgSampleKind::GetLod;
}

inline bool is_side_effect_op(Op op) {
    switch (op) {
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::MovRelWrite:
    case Op::Export:
    case Op::Barrier:
    case Op::SendMsg:
    case Op::SetRegMode:
    case Op::VertexFetch:
    case Op::Call:
        return true;
    default:
        return false;
    }
}

inline bool is_cross_lane_op(Op op) {
    switch (op) {
    case Op::ReadFirstLane:
    case Op::ReadLane:
    case Op::WriteLane:
    case Op::Dpp16:
    case Op::Dpp8:
    case Op::PermLaneX16:
    case Op::DsSwizzle:
    case Op::DsBpermute:
    case Op::MbcntLo:
    case Op::MbcntHi:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskWqm:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::WorkgroupAny:
        return true;
    default:
        return false;
    }
}

inline bool is_pure_alu_op(Op op) {
    if (op >= Op::LNot && op <= Op::CvtPkU8F32)
        return true;
    switch (op) {
    case Op::Copy:
    case Op::Bitcast:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
        return true;
    default:
        return false;
    }
}

inline bool is_descriptor_consumer(Op op) {
    switch (op) {
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgGetResinfo:
    case Op::BvhIntersect:
        return true;
    default:
        return false;
    }
}

inline bool is_quad_uniform_entry(EntryKind k) {
    switch (k) {
    case EntryKind::RootArg:
    case EntryKind::DriverZero:
    case EntryKind::ResBase:
    case EntryKind::SmpBase:
    case EntryKind::SafeAddr:
    case EntryKind::RootTableAddrLo:
    case EntryKind::RootTableAddrHi:
    case EntryKind::GroupId:
    case EntryKind::WaveId:
    case EntryKind::PrimMask:
    case EntryKind::PopsOverlap:
    case EntryKind::FrontFacing:
        return true;
    default:
        return false;
    }
}

// True iff f32 constant `bits` is an exact negative power of two `2^-k` with `1 <= k <= 23`
// (so multiplying a 2x2 quad's FragCoord.xy in {2q+0.5, 2q+1.5} by it and truncating to u32/i32 is quad-uniform).
inline bool is_exact_inv_pow2_f32(uint32_t bits) {
    // IEEE 754 binary32: sign=0, mantissa=0, exp = 127 - k where 1 <= k <= 23 -> exp in [104, 126].
    if ((bits & 0x807fffffu) != 0)
        return false;
    const uint32_t exp = (bits >> 23) & 0xffu;
    return exp >= 104u && exp <= 126u;
}

template <class F> void for_each_operand(const IrInst& ins, F&& f) {
    if (ins.op == Op::Phi) {
        for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
            if (ins.extra[k])
                f(ins.extra[k]);
        return;
    }
    for (ValueId a : ins.args)
        if (a)
            f(a);
    for (ValueId a : ins.extra)
        if (a)
            f(a);
}

using pred::strip_copy;

inline ValueId strip_copy_bitcast(const IrModule& m, ValueId v) {
    for (int d = 0; d < 16 && v && v < m.insts.size(); d++) {
        const Op op = m.insts[v].op;
        if (op != Op::Copy && op != Op::Bitcast)
            return v;
        v = m.insts[v].args[0];
    }
    return v;
}

// Exact lane-source formulas matching pass_quad.cpp.
inline int dpp16_source(uint32_t ctrl, uint32_t l) {
    const int c = int(l & 15), base = int(l & ~15u);
    int s;
    if (ctrl <= 0xff)
        s = (c & ~3) | int(ctrl >> (2 * (c & 3)) & 3);
    else if (ctrl >= 0x101 && ctrl <= 0x10f)
        s = c + int(ctrl & 15) < 16 ? c + int(ctrl & 15) : -1;
    else if (ctrl >= 0x111 && ctrl <= 0x11f)
        s = c - int(ctrl & 15) >= 0 ? c - int(ctrl & 15) : -1;
    else if (ctrl >= 0x121 && ctrl <= 0x12f)
        s = (c - int(ctrl & 15)) & 15;
    else if (ctrl == 0x140)
        s = 15 - c;
    else if (ctrl == 0x141)
        s = (c & 8) | (7 - (c & 7));
    else if (ctrl >= 0x150 && ctrl <= 0x15f)
        s = int(ctrl & 15);
    else if (ctrl >= 0x160 && ctrl <= 0x16f)
        s = c ^ int(ctrl & 15);
    else
        return -2;
    return s < 0 ? -1 : base + s;
}

inline uint32_t dpp8_source(uint64_t imm, uint32_t l) {
    return (l & ~7u) | dpp8_sel(imm, int(l & 7));
}

inline uint32_t permlanex16_source(uint32_t sel_lo, uint32_t sel_hi, uint32_t l) {
    const uint32_t p = l & 15, sel = p < 8 ? sel_lo : sel_hi;
    return (l & ~31u) | ((l & 16) ^ 16) | (sel >> (4 * (p & 7)) & 15);
}

inline uint32_t swizzle_source(uint32_t off, uint32_t l) {
    if (off & 0x8000)
        return (l & ~3u) | (off >> (2 * (l & 3)) & 3);
    const uint32_t c = l & 31;
    return (l & ~31u) | ((((c & (off & 31)) | (off >> 5 & 31)) ^ (off >> 10 & 31)) & 31);
}

inline bool is_idempotent_int_red_op(Op op, uint32_t& ident) {
    switch (op) {
    case Op::IOr:
        ident = 0u;
        return true;
    case Op::IAnd:
        ident = ~0u;
        return true;
    case Op::IMinU:
        ident = ~0u;
        return true;
    case Op::IMaxU:
        ident = 0u;
        return true;
    case Op::IMinS:
        ident = 0x7fffffffu;
        return true;
    case Op::IMaxS:
        ident = 0x80000000u;
        return true;
    default:
        return false;
    }
}

struct WaveReduction {
    Op red_op = Op::Invalid;
    uint32_t identity = 0;
    ValueId root_result = 0; // ReadLane(..., 0) / ReadFirstLane
    ValueId final_vec = 0;   // final vector RED_OP result feeding root_result
    ValueId masked_val = 0;  // select(exec_b1, my_val, ident) or unmasked leaf
    ValueId my_val = 0;      // per-lane U32 value (unwrapped through Bitcast/Copy)
    ValueId exec_b1 = 0;     // active-lane B1 (0 if unmasked)
    BlockId block = 0;
    std::unordered_set<ValueId> chain_ops; // all reduction-internal ops (moves, RED_OPs, ReadLanes)
};

using pred::b1_equiv_mask_impl;
using pred::b1_imp_b1_impl;
using pred::b1_imp_mask_impl;
using pred::b1_imp_not_mask_impl;
using pred::ImpState;
using pred::mask_disjoint_mask_impl;
using pred::mask_imp_b1_impl;
using pred::mask_imp_not_b1_impl;
using pred::mask_sub_mask_impl;
using pred::match_same_block_phis;
using pred::peel_b1_not;
using pred::peel_mask_not;

inline bool b1_imp_b1(const IrModule& m, ValueId sub, ValueId sup, int depth = 0) {
    ImpState st;
    return b1_imp_b1_impl(m, sub, sup, depth, st);
}
inline bool b1_imp_mask(const IrModule& m, ValueId b, ValueId M, int depth = 0) {
    ImpState st;
    return b1_imp_mask_impl(m, b, M, depth, st);
}
inline bool mask_sub_mask(const IrModule& m, ValueId sub, ValueId sup, int depth = 0) {
    ImpState st;
    return mask_sub_mask_impl(m, sub, sup, depth, st);
}
inline bool mask_imp_b1(const IrModule& m, ValueId M, ValueId b) {
    ImpState st;
    return mask_imp_b1_impl(m, M, b, 0, st);
}

inline bool b1_outside_zero(const IrModule& m, ValueId b, int depth = 0);

// Conservative check that a mask's bits past the 4-lane quad are 0 (QZ in pass_quad's lattice).
inline bool mask_outside_zero(const IrModule& m, ValueId M, int depth = 0) {
    if (!M || depth > kMaxDepth)
        return false;
    M = strip_copy(m, M);
    const IrInst& ins = m.insts[M];
    switch (ins.op) {
    case Op::MaskEntry:
        return true;
    case Op::MaskWqm:
        return mask_outside_zero(m, ins.args[0], depth + 1);
    case Op::MaskConst:
        return ins.imm == 0;
    case Op::MaskFromLane:
        return b1_outside_zero(m, ins.args[0], depth + 1);
    case Op::MaskAnd:
        return mask_outside_zero(m, ins.args[0], depth + 1) || mask_outside_zero(m, ins.args[1], depth + 1);
    case Op::MaskAndN2:
        return mask_outside_zero(m, ins.args[0], depth + 1);
    case Op::MaskOr:
    case Op::MaskXor:
        return mask_outside_zero(m, ins.args[0], depth + 1) && mask_outside_zero(m, ins.args[1], depth + 1);
    case Op::MaskSelect:
        return mask_outside_zero(m, ins.args[1], depth + 1) && mask_outside_zero(m, ins.args[2], depth + 1);
    default:
        return false;
    }
}

// Conservative check that a per-lane B1 is 0 on all lanes past the 4-lane pixel quad (QZ).
inline bool b1_outside_zero(const IrModule& m, ValueId b, int depth) {
    if (!b || depth > kMaxDepth)
        return false;
    b = strip_copy(m, b);
    bool cv = false;
    if (m.is_const_bool(b, cv))
        return !cv;
    const IrInst& ins = m.insts[b];
    if (ins.op == Op::MaskLaneBit)
        return mask_outside_zero(m, ins.args[0], depth + 1);
    if (ins.op == Op::LAnd)
        return b1_outside_zero(m, ins.args[0], depth + 1) || b1_outside_zero(m, ins.args[1], depth + 1);
    if (ins.op == Op::LOr)
        return b1_outside_zero(m, ins.args[0], depth + 1) && b1_outside_zero(m, ins.args[1], depth + 1);
    if (ins.op == Op::Select || ins.op == Op::LaneSelect)
        return (b1_outside_zero(m, ins.args[0], depth + 1) && b1_outside_zero(m, ins.args[2], depth + 1)) ||
               (b1_outside_zero(m, ins.args[1], depth + 1) && b1_outside_zero(m, ins.args[2], depth + 1));
    return m.v_exec_init && b1_imp_mask(m, b, m.v_exec_init, depth + 1);
}

// True when M is guaranteed to have all 4 lanes (0..3) set in every launched pixel quad (covered + helpers alike).
inline bool is_all4_active_mask(const IrModule& m, ValueId M, int depth = 0) {
    if (!M || depth > 8 || m.compute_shell || m.stage != Stage::pixel)
        return false;
    M = strip_copy(m, M);
    bool all1 = false;
    if (m.is_const_mask(M, all1))
        return all1;
    const IrInst& ins = m.insts[M];
    if (ins.op == Op::MaskWqm && m.v_exec_init && mask_sub_mask(m, m.v_exec_init, ins.args[0]))
        return true;
    if (ins.op == Op::MaskOr)
        return is_all4_active_mask(m, ins.args[0], depth + 1) || is_all4_active_mask(m, ins.args[1], depth + 1);
    return false;
}

inline bool b1_is_all4_true(const IrModule& m, ValueId b, int depth = 0) {
    if (!b || depth > 8 || m.compute_shell || m.stage != Stage::pixel)
        return false;
    b = strip_copy(m, b);
    bool cv = false;
    if (m.is_const_bool(b, cv))
        return cv;
    const IrInst& ins = m.insts[b];
    if (ins.op == Op::MaskLaneBit)
        return is_all4_active_mask(m, ins.args[0], depth + 1);
    if (ins.op == Op::LAnd)
        return b1_is_all4_true(m, ins.args[0], depth + 1) && b1_is_all4_true(m, ins.args[1], depth + 1);
    if (ins.op == Op::LOr)
        return b1_is_all4_true(m, ins.args[0], depth + 1) || b1_is_all4_true(m, ins.args[1], depth + 1);
    return false;
}

class Unscalarizer {
  public:
    Unscalarizer(IrModule& m, const Cfg& g) : m(m), g(g) {}
    bool run(PassStats* st);

  private:
    IrModule& m;
    const Cfg& g;

    std::vector<std::vector<ValueId>> users;
    std::vector<std::vector<BlockId>> dom_children;
    std::vector<std::vector<ValueId>> dom_nonzero_masks; // per block: masks guaranteed non-empty on entry
    std::vector<uint32_t> inst_pos;                      // within block body, or 0 for entry/phi
    std::vector<uint8_t> is_entry_val;
    bool mem_store_free = false;
    bool img_store_free = false;

    void rebuild_tables();
    ValueId phi_value_on_lanes(ValueId v, ValueId active) const;
    bool value_dominates_block(ValueId v, BlockId b) const;
    bool value_dominates_inst(ValueId v, ValueId use_id) const;
    bool is_known_nonzero(BlockId b, ValueId M) const;
    bool is_known_nonzero_impl(BlockId b, ValueId M, std::vector<ValueId>& vis_phi, int depth) const;
    bool edge_cond_implies_nonzero(BlockId pred, BlockId dst, ValueId M) const;
    std::vector<ValueId> dominating_nonzero_masks(BlockId b) const;
    ValueId mask_to_b1(ValueId M) const;
    bool b1_implies_pred_under_mask(ValueId mask_E, ValueId active_b1, ValueId pred) const;
    bool b1_implies_not_pred_under_mask(ValueId mask_E, ValueId active_b1, ValueId pred) const;
    bool mask_sub_mask_asked(ValueId sub, ValueId sup) const;

    // The implication questions of one round of run_active_lane_collapse, each answered once. A question starts its
    // search from nothing (its own ImpState), so its answer is a function of the instructions it walks, and within
    // a round those do not change: a round only appends instructions and marks the collapsed op dead (which no
    // search reads), and replaces operands at its end (apply_replacements). Off outside a round.
    struct Asked {
        uint32_t kind, a, b, c;
        bool operator==(const Asked&) const = default;
    };
    struct AskedHash {
        size_t operator()(const Asked& q) const noexcept {
            uint64_t h = (uint64_t(q.a) << 32 | q.b) * 0x9e3779b97f4a7c15ull;
            h ^= (uint64_t(q.c) << 2 | q.kind) * 0xbf58476d1ce4e5b9ull;
            return size_t(h ^ h >> 29);
        }
    };
    mutable std::unordered_map<Asked, bool, AskedHash> round_answers_;
    bool round_open_ = false;
    template <class Search> bool asked(uint32_t kind, ValueId a, ValueId b, ValueId c, Search&& search) const {
        if (!round_open_)
            return search();
        const Asked q{kind, a, b, c};
        if (const auto it = round_answers_.find(q); it != round_answers_.end())
            return it->second;
        const bool r = search();
        round_answers_.emplace(q, r);
        return r;
    }

    // Pending instruction materialization (dry-run vs commit).
    struct PendingOp {
        IrInst ins;
        ValueId placeholder = 0; // >= m.insts.size()
    };

    // Sub-pass 1: active-lane-uniform ReadFirstLane and MaskAny collapse.
    ValueId eval_under_active(ValueId v, ValueId mask_E, ValueId active_b1, BlockId use_blk, ValueId use_id,
                              std::vector<PendingOp>& pending, std::unordered_map<ValueId, ValueId>& memo,
                              std::vector<std::pair<BlockId, IrInst>>& pending_phis, int depth);
    ValueId eval_mask_bit_under_active(ValueId M, ValueId mask_E, ValueId active_b1, BlockId use_blk, ValueId use_id,
                                       std::vector<PendingOp>& pending, std::unordered_map<ValueId, ValueId>& memo,
                                       std::vector<std::pair<BlockId, IrInst>>& pending_phis, int depth);
    ValueId commit_pending(BlockId blk, ValueId before_id, const std::vector<PendingOp>& pending,
                           const std::vector<std::pair<BlockId, IrInst>>& pending_phis, ValueId root_placeholder);
    bool run_mask_and_popcnt_simplify(PassStats* st);
    bool run_active_lane_collapse(PassStats* st);

    // Reduction recognizer.
    bool match_reduction(ValueId root_id, WaveReduction& out) const;
    std::vector<WaveReduction> find_reductions() const;

    // Sub-pass 2B: pixel quad-uniform idempotent reduction elimination.
    std::vector<uint8_t> compute_pixel_quad_uniform(bool all4_lanes = false) const;
    bool is_qu_under_b1(ValueId v, ValueId active_b1, const std::vector<uint8_t>& qu, int depth = 0) const;
    bool check_case1_arm_per_lane(BlockId br_blk, ValueId guard_mask, const std::vector<BlockId>& arm_blks,
                                  BlockId skip_target, const std::unordered_set<ValueId>& ignore_ops) const;
    bool run_pixel_quad_reduction_elim(PassStats* st);

    // Sub-pass 2A: general wave/quad OR-reduction + bit-walk loop un-scalarization (and redundant bit-test collapse).
    bool is_dead_old_val_only(ValueId v, const std::unordered_set<ValueId>& ignore) const;
    bool run_bitwalk_unscalarize(PassStats* st);

    void apply_replacements(const std::vector<ValueId>& rep);
};

} // namespace xlat::ir::unscalar_detail
