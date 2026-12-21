// Private shared state and phase declarations for prove_fmul_fnz (pass_fold_fnz.cpp + pass_fold_fnz_apply.cpp).
#pragma once

#include "pass_fold_internal.h"

#include <span>
#include <utility>
#include <vector>

namespace xlat::ir::fnz_detail {

using namespace fold_detail;

struct DeferredRewrite {
    ValueId id = 0;
    ValueId src = 0; // 0 = use bool_val
    bool bool_val = false;
};

struct FnzProver {
    IrModule& m;
    bool full_fp_proofs;
    size_t ni;
    size_t nb;
    DomInfo dom;
    std::vector<FloatInfo> fact;
    std::vector<std::vector<PredFact>> blk_facts;
    std::vector<std::vector<std::pair<ValueId, bool>>> blk_b1s;
    std::span<const RootBufferMetaFact> buf_facts;
    std::vector<uint8_t> spec_fmt_state;
    std::vector<FloatInfo> spec_fmt_val;
    std::vector<KnownBits32> kb;
    std::vector<uint32_t> umin;
    std::vector<uint32_t> umax;

    // Observed-exec backward dataflow + eval_under_root memoization.
    std::vector<ValueId> obs_exec;
    std::vector<FloatInfo> memo_val;
    std::vector<uint32_t> memo_gen;
    uint32_t cur_memo_gen = 0;
    ValueId last_memo_exec = ValueId(~0u);
    BlockId last_memo_blk = BlockId(~0u);
    uint32_t last_memo_root_gen = 0;
    std::vector<PredFact> cached_pfs;

    FnzProver(IrModule& mod, bool full_fp, std::span<const RootBufferMetaFact> root_buf_facts);

    // Inline accessors.
    KnownBits32 kb_of(ValueId v) const { return (v && v < ni) ? kb[v] : KnownBits32::unknown(); }
    FloatInfo read_raw(ValueId v) const { return (v && v < ni) ? fact[v] : FloatInfo::bottom(); }
    FloatInfo read_final(ValueId v) const {
        if (!v || v >= ni)
            return FloatInfo::bottom();
        return fact[v].valid() ? fact[v] : FloatInfo::bottom();
    }
    ValueId obs_exec_of(ValueId v) const {
        if (v >= obs_exec.size())
            return 0;
        const ValueId ex = obs_exec[v];
        return (ex && ex != ValueId(~0u)) ? ex : 0;
    }

    FloatInfo apply_pfs(ValueId v, FloatInfo cur, const std::vector<PredFact>& pfs) const;
    FloatInfo buf_load_fmt_info(ValueId load_id, uint32_t opsel_hi_bit, bool want_d16);

    // Phase 1-3 (pass_fold_fnz.cpp): seeding, known-bits, forward fixpoint, on-demand observed-exec eval.
    void build_dom_pred_facts();
    void seed_hoisted_facts();
    void compute_known_bits_rpo();
    bool run_forward_fixpoint();
    void enrich_dom_pred_facts();
    FloatInfo eval_under_root(ValueId root, ValueId exec, BlockId use_blk);

    // Phase 4-6 (pass_fold_fnz_apply.cpp): observed-exec backward flow, proof/flag application, backward FP demand.
    void compute_observed_exec();
    FloatInfo query_op(ValueId arg, BlockId b, ValueId user_v, bool try_obs);
    uint32_t apply_fp_proofs();
    void propagate_backward_fp_demand();

  private:
    FloatInfo eval_under_root_rec(ValueId v, int d, uint32_t g, const PredCtx& base_pctx, ValueId exec,
                                  const std::vector<PredFact>& pfs);
    void warm_eval_cond(ValueId c, int wd, ValueId cur_v, int d, uint32_t g, const PredCtx& cur_pctx, ValueId exec,
                        const std::vector<PredFact>& pfs);

    // Observed-exec helpers (pass_fold_fnz_apply.cpp).
    uint32_t collect_b1_fac(ValueId c, ValueId out[16]) const;
    ValueId join_exec(ValueId a, ValueId b) const;
    ValueId narrow_exec(ValueId cur, ValueId extra) const;
    bool dom_b1_ok(ValueId ex, BlockId vb) const;
    ValueId project_dom_b1(ValueId ex, BlockId vb, int d) const;
    bool mark_obs(ValueId v, ValueId ex);

    // Per-op proof application helpers (pass_fold_fnz_apply.cpp).
    uint32_t prove_cvt_f16(BlockId b, ValueId v);
    uint32_t prove_fmul_legacy(BlockId b, ValueId v);
    uint32_t prove_stage5_op(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites);
    uint32_t prove_fmin_fmax(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites);
    uint32_t prove_fclamp_ord(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites);
    uint32_t prove_fcmp(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites);
    uint32_t prove_fclass(BlockId b, ValueId v, std::vector<DeferredRewrite>& rewrites);
    void apply_deferred_rewrites(const std::vector<DeferredRewrite>& rewrites);
};

} // namespace xlat::ir::fnz_detail
