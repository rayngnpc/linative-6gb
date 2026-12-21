// Shared internal types and helpers for pass_fold, pass_fold_int, pass_fold_range, pass_fold_select,
// pass_fold_float, and pass_fold_fnz.
#pragma once

#include "ir_pred.h"
#include "known_bits.h"
#include "pass.h"

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace xlat::ir::fold_detail {

inline bool hoisted(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::Undef || op == Op::Entry ||
           op == Op::MaskConst || op == Op::MaskEntry;
}

// An operation that only computes its result: removable when unused, replaceable by an equal value. Memory, image,
// export, message and control operations are not (a load can fault, or record a fault, differently when removed).
inline bool pure(Op op) {
    switch (op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::Undef:
    case Op::Entry:
    case Op::Phi:
    case Op::Copy:
    case Op::Bitcast:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::GetPc64:
    case Op::MaskConst:
    case Op::MaskEntry:
    case Op::MaskFromLane:
    case Op::MaskFromBits:
    case Op::MaskBfm:
    case Op::MaskAnd:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskAndN2:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskWqm:
    case Op::MaskLaneBit:
    case Op::MaskAny:
    case Op::MaskEq:
    case Op::MaskNe:
    case Op::MaskPopCount:
    case Op::MaskFirstOne:
    case Op::MaskLo:
    case Op::MaskHi:
    case Op::LaneSelect:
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
    case Op::WorkgroupAny:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::Select:
    case Op::MovRelRead:
    case Op::MovRelWrite:
    case Op::InterpP1:
    case Op::InterpP2:
    case Op::InterpMov:
    case Op::InterpP1llF16:
    case Op::InterpP2F16:
    case Op::InterpAttr:
        return true;
    default:
        // The integer, float, half and conversion families are pure.
        return op >= Op::IAdd && op <= Op::CvtPkU8F32;
    }
}

inline bool is_cross_lane_obs_op(const IrInst& ins) {
    switch (ins.op) {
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
    case Op::MaskFromLane:
    case Op::WorkgroupAny:
        return true;
    case Op::ImgSample: {
        // Implicit-LOD samples compute quad derivatives across 2x2 neighbors (observing inactive/helper lanes).
        const ImgSampleKind k = ImgSampleKind(ins.sub);
        return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
               k == ImgSampleKind::GetLod;
    }
    default:
        return false;
    }
}

using pred::is_predicated_effect_or_mem_op;
using pred::op_exec_b1;

inline bool mask_sub_fold(const IrModule& m, ValueId sub, ValueId sup) {
    return pred::mask_implies(m, sub, sup);
}
inline bool mask_imp_b1_fold(const IrModule& m, ValueId mask, ValueId b) {
    return pred::mask_bit_implies_b1(m, mask, b);
}
inline bool b1_imp_fold(const IrModule& m, ValueId sub, ValueId sup) {
    return pred::b1_implies(m, sub, sup);
}
inline bool b1_disjoint_fold(const IrModule& m, ValueId a, ValueId b) {
    return pred::b1_disjoint(m, a, b);
}
inline bool b1_covers_fold(const IrModule& m, ValueId a, ValueId b) {
    return pred::b1_covers(m, a, b);
}

// Exact Cooper-Harvey-Kennedy immediate dominators over `m.rpo` / `m.blocks[b].preds`.
struct DomInfo {
    std::vector<int32_t> rpo_pos;
    std::vector<int32_t> idom;
    std::vector<uint8_t> is_loop_hdr;

    explicit DomInfo(const IrModule& m) {
        const size_t nb = m.blocks.size();
        rpo_pos.assign(nb, -1);
        idom.assign(nb, -1);
        is_loop_hdr.assign(nb, 0);
        for (size_t k = 0; k < m.rpo.size(); k++)
            if (m.rpo[k] < nb)
                rpo_pos[m.rpo[k]] = int32_t(k);
        if (!m.rpo.empty() && m.rpo[0] < nb) {
            idom[m.rpo[0]] = int32_t(m.rpo[0]);
            for (bool changed = true; changed;) {
                changed = false;
                for (size_t k = 1; k < m.rpo.size(); k++) {
                    const BlockId b = m.rpo[k];
                    if (b >= nb || m.blocks[b].dead)
                        continue;
                    int32_t nd = -1;
                    for (BlockId p : m.blocks[b].preds) {
                        if (p >= nb || idom[p] < 0)
                            continue;
                        if (nd < 0) {
                            nd = int32_t(p);
                            continue;
                        }
                        int32_t x = int32_t(p), y = nd;
                        while (x != y) {
                            while (rpo_pos[x] > rpo_pos[y])
                                x = idom[x];
                            while (rpo_pos[y] > rpo_pos[x])
                                y = idom[y];
                        }
                        nd = x;
                    }
                    if (nd >= 0 && idom[b] != nd) {
                        idom[b] = nd;
                        changed = true;
                    }
                }
            }
        }
        for (BlockId b : m.rpo) {
            if (b >= nb || m.blocks[b].dead)
                continue;
            for (BlockId p : m.blocks[b].preds) {
                if (p < nb && rpo_pos[p] >= rpo_pos[b]) {
                    is_loop_hdr[b] = 1;
                    break;
                }
            }
        }
    }

    bool dom(BlockId a, BlockId b) const {
        if (a == b)
            return true;
        if (a >= rpo_pos.size() || b >= rpo_pos.size() || rpo_pos[a] < 0 || rpo_pos[b] < 0 || rpo_pos[a] > rpo_pos[b])
            return false;
        int32_t cur = int32_t(b);
        while (cur >= 0 && rpo_pos[cur] > rpo_pos[a]) {
            const int32_t nxt = idom[cur];
            if (nxt == cur)
                break;
            cur = nxt;
        }
        return cur == int32_t(a);
    }
};

constexpr double kFltMax = 3.40282346638528859811704183484516925e+38;
constexpr double kFltMinNorm = 1.17549435082228750796873653722224568e-38; // 2^-126

enum FloatInfoFlag : uint8_t {
    FI_NONE = 0,
    FI_NO_NAN = 1u << 0,      // guaranteed not NaN
    FI_NO_NEG_INF = 1u << 1,  // guaranteed not -Inf (lo is finite)
    FI_NO_POS_INF = 1u << 2,  // guaranteed not +Inf (hi is finite)
    FI_NONZERO = 1u << 3,     // guaranteed not +-0 and not f32 denormal (|x| >= 2^-126)
    FI_NO_NEG_ZERO = 1u << 4, // guaranteed not -0.0 and not -denormal
    FI_NO_SUBNORM = 1u << 5,  // guaranteed not +-f32-subnormal (exp != 0 || mant == 0)
};

struct FloatInfo {
    uint8_t state = 0; // 0 = unvisited (top), 1 = valid
    uint8_t flags = 0;
    double lo = -INFINITY; // finite iff (flags & FI_NO_NEG_INF)
    double hi = +INFINITY; // finite iff (flags & FI_NO_POS_INF)
    double min_abs = 0.0;  // lower bound on |x| when no_nan() (>= kFltMinNorm iff FI_NONZERO)

    bool unvisited() const { return state == 0; }
    bool valid() const { return state != 0; }
    bool no_nan() const { return valid() && (flags & FI_NO_NAN); }
    bool no_neg_inf() const { return valid() && (flags & FI_NO_NEG_INF); }
    bool no_pos_inf() const { return valid() && (flags & FI_NO_POS_INF); }
    bool no_subnorm() const { return valid() && (flags & (FI_NO_SUBNORM | FI_NONZERO)); }
    bool no_neg_subnorm() const { return valid() && (flags & (FI_NO_SUBNORM | FI_NO_NEG_ZERO | FI_NONZERO)); }
    bool no_pos_subnorm() const {
        return valid() && ((flags & (FI_NO_SUBNORM | FI_NONZERO)) || (no_nan() && no_pos_inf() && hi <= -kFltMinNorm));
    }
    bool is_finite() const {
        constexpr uint8_t kFin = FI_NO_NAN | FI_NO_NEG_INF | FI_NO_POS_INF;
        return valid() && (flags & kFin) == kFin;
    }
    bool is_fnz() const { return is_finite() && (flags & FI_NONZERO); }
    bool is_nonneg_no_negzero_finite() const { return is_finite() && lo >= 0.0 && (flags & FI_NO_NEG_ZERO); }

    static FloatInfo bottom() {
        FloatInfo r;
        r.state = 1;
        return r;
    }
    static FloatInfo top() { return FloatInfo{}; }

    void normalize() {
        if (!valid())
            return;
        if (!(flags & FI_NO_NEG_INF) || !std::isfinite(lo) || lo < -kFltMax) {
            flags &= uint8_t(~FI_NO_NEG_INF);
            lo = -INFINITY;
        }
        if (!(flags & FI_NO_POS_INF) || !std::isfinite(hi) || hi > kFltMax) {
            flags &= uint8_t(~FI_NO_POS_INF);
            hi = +INFINITY;
        }
        if ((flags & FI_NO_NEG_INF) && (flags & FI_NO_POS_INF) && lo > hi) {
            flags &= uint8_t(~(FI_NO_NEG_INF | FI_NO_POS_INF | FI_NONZERO));
            lo = -INFINITY;
            hi = +INFINITY;
            min_abs = 0.0;
        }
        if (!std::isfinite(min_abs) || min_abs < kFltMinNorm)
            min_abs = 0.0;
        if (no_nan()) {
            if (no_neg_inf() && lo >= kFltMinNorm)
                min_abs = std::max(min_abs, lo);
            else if (no_pos_inf() && hi <= -kFltMinNorm)
                min_abs = std::max(min_abs, -hi);
            if (min_abs >= kFltMinNorm)
                flags |= FI_NONZERO | FI_NO_NEG_ZERO;
            else if (flags & FI_NONZERO)
                min_abs = kFltMinNorm;
        } else {
            flags &= uint8_t(~FI_NONZERO);
            min_abs = 0.0;
        }
    }

    bool operator==(const FloatInfo& o) const {
        if (state != o.state || flags != o.flags)
            return false;
        if (!valid())
            return true;
        if ((flags & FI_NO_NEG_INF) && lo != o.lo)
            return false;
        if ((flags & FI_NO_POS_INF) && hi != o.hi)
            return false;
        if ((flags & FI_NONZERO) && min_abs != o.min_abs)
            return false;
        return true;
    }
    bool operator!=(const FloatInfo& o) const { return !(*this == o); }
};

struct PredFact {
    ValueId val = 0;
    FloatInfo refine;
};

struct F32SignAbs {
    ValueId base = 0;
    bool has_abs = false;
    bool has_neg = false;
};

struct CorrelForm {
    ValueId base = 0;
    double hi_zero_abs = -1.0;    // finite |x| > hi_zero_abs cannot make this operand 0/denorm
    double lo_bad_abs = INFINITY; // finite |x| < lo_bad_abs cannot make this operand Inf/NaN
    bool nan_can_be_zero = false; // x == NaN could make this operand 0/denorm
    bool inf_can_be_zero = false; // |x| == Inf could make this operand 0/denorm
    bool valid = false;
};

struct PredCtx {
    const IrModule& m;
    const std::vector<FloatInfo>* cur_facts = nullptr;
    ValueId exec = 0;
    const std::vector<std::pair<ValueId, bool>>* blk_b1s = nullptr;
    const std::vector<FloatInfo>* memo_facts = nullptr;
    const std::vector<uint32_t>* memo_gen = nullptr;
    uint32_t gen = 0;

    const FloatInfo* fact_of(ValueId v) const {
        if (!v)
            return nullptr;
        if (memo_facts && memo_gen && v < memo_gen->size() && (*memo_gen)[v] == gen)
            return &(*memo_facts)[v];
        if (cur_facts && v < cur_facts->size())
            return &(*cur_facts)[v];
        return nullptr;
    }

    bool known_true(ValueId c) const {
        if ((!exec && !blk_b1s) || !c || c >= m.insts.size())
            return false;
        if (exec && (exec == c || b1_imp_fold(m, exec, c)))
            return true;
        if (blk_b1s) {
            for (const auto& [bp, tr] : *blk_b1s) {
                if (tr) {
                    if (bp == c || b1_imp_fold(m, bp, c))
                        return true;
                } else if (m.insts[bp].op == Op::LNot &&
                           (m.insts[bp].args[0] == c || b1_imp_fold(m, m.insts[bp].args[0], c))) {
                    return true;
                }
            }
        }
        return false;
    }
    bool known_false(ValueId c) const {
        if ((!exec && !blk_b1s) || !c || c >= m.insts.size())
            return false;
        if (exec && b1_disjoint_fold(m, exec, c))
            return true;
        if (blk_b1s) {
            for (const auto& [bp, tr] : *blk_b1s) {
                if (tr) {
                    if (b1_disjoint_fold(m, bp, c))
                        return true;
                } else if (bp == c || b1_imp_fold(m, c, bp)) {
                    return true;
                }
            }
        }
        return false;
    }
    ValueId strip_exec(ValueId v) const {
        const bool has_pred = (exec != 0 || blk_b1s != nullptr);
        for (int d = 0; d < 12 && v && v < m.insts.size(); d++) {
            const IrInst& ins = m.insts[v];
            if ((ins.op == Op::Copy || ins.op == Op::Bitcast) && ins.args[0] &&
                (m.insts[ins.args[0]].ty == Ty::U32 || m.insts[ins.args[0]].ty == Ty::F32)) {
                v = ins.args[0];
                continue;
            }
            if (has_pred && (ins.op == Op::LaneSelect || ins.op == Op::Select) && ins.args[0]) {
                if (known_true(ins.args[0])) {
                    v = ins.args[1];
                    continue;
                }
                if (known_false(ins.args[0])) {
                    v = ins.args[2];
                    continue;
                }
            }
            break;
        }
        return v;
    }
};

double fi_widen_lo(double v, double eps);
double fi_widen_hi(double v, double eps);
FloatInfo fi_make(uint8_t flags, double lo, double hi, double min_abs = 0.0);
FloatInfo fi_range(double lo, double hi, bool no_neg_zero = false, double eps = 0.0);
FloatInfo fi_meet(const FloatInfo& a, const FloatInfo& b);
FloatInfo fi_intersect(const FloatInfo& a, const FloatInfo& b);
FloatInfo fi_const32(uint32_t k);
uint32_t f16_to_f32_bits_const(uint16_t h);
FloatInfo fi_abs(const FloatInfo& a);
FloatInfo fi_neg(const FloatInfo& a);
FloatInfo fi_add(const FloatInfo& a, const FloatInfo& b);
FloatInfo fi_mul(const FloatInfo& a, const FloatInfo& b, bool same_operand, bool is_legacy = false);
FloatInfo fi_fmin(const FloatInfo& a, const FloatInfo& b);
FloatInfo fi_fmax(const FloatInfo& a, const FloatInfo& b);
ValueId strip_f32_copy_bc(const IrModule& m, ValueId v);
F32SignAbs peel_f32_sign_abs(const IrModule& m, ValueId v);
FloatInfo fi_from_known_bits(KnownBits32 kb);
CorrelForm analyze_correl_form(const IrModule& m, ValueId v, const std::vector<FloatInfo>& fact);
bool same_source_fmul_safe(const IrModule& m, ValueId va, ValueId vb, const std::vector<FloatInfo>& fact);
bool is_same_sign_square(const IrModule& m, ValueId va, ValueId vb);
F32SignAbs peel_f32_sign_abs_ctx(const PredCtx& pctx, ValueId v);
void push_pred_fact(const PredCtx& pctx, ValueId target, const FloatInfo& ref, std::vector<PredFact>& out,
                    int depth = 0);
void extract_pred_facts(const PredCtx& pctx, ValueId pred, bool truth, std::vector<PredFact>& out, int depth = 0);

enum Kind : uint8_t {
    K_copy,
    K_bitcast,
    K_pack,
    K_phi,
    K_select,
    K_logic,
    K_mask,
    K_int,
    K_int_ident,
    K_med3,
    K_count
};
inline constexpr const char* kKindName[K_count] = {"copy",  "bitcast", "pack", "phi",       "select",
                                                   "logic", "mask",    "int",  "int_ident", "med3"};

inline bool has_live_bvh_intersect(const IrModule& m) {
    for (BlockId b : m.rpo) {
        if (b >= m.blocks.size() || m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body)
            if (!(m.insts[id].flags & IF_Dead) && m.insts[id].op == Op::BvhIntersect)
                return true;
    }
    return false;
}

struct Folder {
    IrModule& m;
    const PassOptions& opts;
    std::vector<ValueId> rep; // replacement (0: none), path-compressed
    uint32_t counts[K_count] = {};
    std::map<std::string, uint32_t> left; // all-constant operations not folded (statistics)
    bool stats = false;
    bool preserve_lane_select = false;
    bool entry_ranges_valid = false;

    struct KbCacheEntry {
        KnownBits32 val;
        uint32_t gen = 0;
        uint8_t lo_d = 0;
        uint8_t hi_d = 0;
    };
    struct ErCacheEntry {
        uint32_t lo = 0;
        uint32_t hi = ~0u;
        uint32_t gen = 0;
        uint8_t lo_d = 0;
        uint8_t hi_d = 0;
    };
    mutable std::vector<KbCacheEntry> kb_cache;
    mutable std::vector<ErCacheEntry> er_cache;
    mutable pred::ImpMemo pred_memo;
    uint32_t kb_gen = 1;
    uint32_t er_gen = 1;
    bool reps_dirty = false;

    void invalidate_pred_memo() { pred_memo.clear(); }
    void invalidate_kb_cache() {
        if (++kb_gen == 0) {
            kb_cache.clear();
            kb_gen = 1;
        }
    }
    void invalidate_er_cache() {
        if (++er_gen == 0) {
            er_cache.clear();
            er_gen = 1;
        }
    }
    static bool is_pred_ast_op(Op op) noexcept {
        switch (op) {
        case Op::Copy:
        case Op::LNot:
        case Op::LAnd:
        case Op::LOr:
        case Op::LXor:
        case Op::Select:
        case Op::LaneSelect:
        case Op::Phi:
        case Op::ConstBool:
        case Op::MaskConst:
        case Op::MaskLaneBit:
        case Op::MaskFromLane:
        case Op::MaskAnd:
        case Op::MaskAndN2:
        case Op::MaskOr:
        case Op::MaskNot:
        case Op::MaskXor:
        case Op::MaskWqm:
        case Op::MaskSelect:
        case Op::MaskAny:
            return true;
        default:
            return false;
        }
    }
    void invalidate_eval_caches() {
        invalidate_kb_cache();
        invalidate_er_cache();
    }
    void invalidate_for_inst(const IrInst& ins, bool in_place_rewrite = false) {
        if (ins.ty == Ty::U32) {
            invalidate_kb_cache();
            invalidate_er_cache();
        } else if (ins.ty == Ty::F32 || (!m.specialized_known_bits.empty() && ins.ty == Ty::Tuple)) {
            invalidate_kb_cache();
        } else if (ins.ty == Ty::B1 || ins.ty == Ty::Mask) {
            if (in_place_rewrite || is_pred_ast_op(ins.op))
                invalidate_pred_memo();
        }
    }

    Folder(IrModule& m_, const PassOptions& o)
        : m(m_), opts(o), stats(o.debug.fold_stats != 0 && static_cast<bool>(o.debug.trace)),
          preserve_lane_select(has_live_bvh_intersect(m_)) {
        if (!m.compute_shell && !m.builder) {
            if (m.stage != Stage::compute) {
                entry_ranges_valid = true;
            } else {
                const uint64_t thr = uint64_t(m.group[0]) * m.group[1] * m.group[2];
                entry_ranges_valid = thr > 0 && (thr % uint64_t(m.wave)) == 0;
            }
        }
    }

    ValueId find(ValueId v) {
        if (v >= rep.size())
            return v;
        ValueId r = v;
        while (r < rep.size() && rep[r])
            r = rep[r];
        while (v < rep.size() && rep[v] && rep[v] != r) {
            const ValueId n = rep[v];
            rep[v] = r;
            v = n;
        }
        return r;
    }

    bool replace(ValueId id, ValueId by, Kind k) {
        if (by == id || m.insts[by].ty != m.insts[id].ty)
            return false;
        if (rep.size() < m.insts.size())
            rep.resize(m.insts.size(), 0);
        rep[id] = by;
        reps_dirty = true;
        counts[k]++;
        return true;
    }

    bool k32(ValueId v, uint32_t& x) const { return m.is_const32(v, x); }
    bool k64(ValueId v, uint64_t& x) const {
        if (!v || m.insts[v].op != Op::Const64)
            return false;
        x = m.insts[v].imm;
        return true;
    }
    bool kb(ValueId v, bool& b) const { return m.is_const_bool(v, b); }
    bool km(ValueId v, bool& all) const { return m.is_const_mask(v, all); }
    bool is_c32(ValueId v, uint32_t want) const {
        uint32_t x;
        return k32(v, x) && x == want;
    }

    // True iff `sub == true` logically implies `sup == true` (bounded depth).
    bool b1_implies(ValueId sub, ValueId sup) const { return b1_imp_fold(m, sub, sup); }

    // Operands through the replacements found so far (a Phi's odd extra entries are block ids).
    bool canon(ValueId id) {
        IrInst& ins = m.insts[id];
        bool changed = false;
        for (ValueId& a : ins.args) {
            const ValueId r = find(a);
            if (r != a) {
                a = r;
                changed = true;
            }
        }
        const size_t step = ins.op == Op::Phi ? 2 : 1;
        for (size_t k = 0; k < ins.extra.size(); k += step) {
            const ValueId r = find(ins.extra[k]);
            if (r != ins.extra[k]) {
                ins.extra[k] = r;
                changed = true;
            }
        }
        if (changed)
            invalidate_for_inst(ins);
        return changed;
    }

    bool fold(ValueId id);
    bool fold_int(ValueId id);
    bool fold_mask(ValueId id);
    KnownBits32 eval_known_bits_rec(ValueId v, int depth, uint8_t& out_lo_d, uint8_t& out_hi_d) const;
    KnownBits32 eval_known_bits(ValueId v, int depth = 0) const;
    void eval_entry_range_cached(ValueId v, uint32_t& lo, uint32_t& hi, int depth, uint8_t& out_lo_d,
                                 uint8_t& out_hi_d) const;
    void eval_entry_range(ValueId v, uint32_t& lo, uint32_t& hi, BlockId subst_hdr = ~0u, BlockId subst_pre = ~0u,
                          int depth = 0) const;
    static bool fold_icmp_range(uint32_t sub, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, bool& res);
    bool fold_dead_backedges(const Cfg& g);
    uint32_t collapse_dead_lane_selects(const DomInfo& dom);
    uint32_t fold_correlated_select_phis(const DomInfo& dom);
    uint32_t fold_select_ladder_over_sbuf_loads(const DomInfo& dom, std::unordered_set<ValueId>& folded_sbufs);
    void run(const Cfg& g, PassStats* st);
    uint32_t dce();
    uint32_t live_count() const {
        uint32_t n = 0;
        for (const IrBlock& B : m.blocks)
            if (!B.dead) {
                for (ValueId v : B.phis)
                    n += !(m.insts[v].flags & IF_Dead);
                for (ValueId v : B.body)
                    n += !(m.insts[v].flags & IF_Dead);
            }
        return n;
    }
};

} // namespace xlat::ir::fold_detail
