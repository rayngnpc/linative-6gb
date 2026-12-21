#pragma once

// Internal types and side-effect-free analysis vs CFG-rewrite boundaries for pass_rayquery.
#include "pass_rayquery.h"
#include "trace.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::rq_detail {

// Vulkan RayFlagsKHR bit values (SPV_KHR_ray_query).
constexpr uint32_t kRayFlagOpaque = 0x0001u;
constexpr uint32_t kRayFlagForceNonOpaque = 0x0002u;
constexpr uint32_t kRayFlagTerminateOnFirstHit = 0x0004u;
constexpr uint32_t kRayFlagCullBackFacing = 0x0010u;
constexpr uint32_t kRayFlagCullFrontFacing = 0x0020u;
constexpr uint64_t kRayQueryDynFlagsBit = 0x80000000ull;

struct TriHitInfo {
    BlockId tri_blk = UINT32_MAX;
    ValueId phi_hit_tri = 0;    // header Phi carrying committed triangle node ptr (0 on miss, non-zero on hit)
    ValueId phi_hit_inst = 0;   // optional header Phi carrying committed instance node ptr
    ValueId phi_tmax = 0;       // header Phi carrying tmax
    ValueId tmin_val = 0;       // 0 => constant 0.0f, else loop-invariant F32 tmin SSA value
    ValueId phi_bary_u = 0;     // optional header Phi carrying barycentric u (F32)
    ValueId phi_bary_v = 0;     // optional header Phi carrying barycentric v (F32)
    ValueId phi_front_word = 0; // optional header Phi carrying front-face word (0xfe=front, 0xff=back)
    ValueId reject_cond = 0;    // B1 reject predicate
    bool terminate_on_first = false;
};

// Special rq_chan sentinel: replace the matched load result with constant 0u (e.g. Xbox BLAS header +0x3c
// leaf-compression scale/rotation flags, which are already undone by VK_KHR_ray_tracing_position_fetch).
constexpr uint32_t kMetaConstZero = 0xffffffffu;

struct Bvh4MetaReplacement {
    ValueId old_val = 0;  // SSA value to replace (Extract(gload, c) or ilshr(Extract(gload, 0), 8))
    uint32_t rq_chan = 0; // channel in Op::RayQuery / Op::RayQueryInfo tuple (5..30) or kMetaConstZero
    ValueId gload_id = 0; // originating GlobalLoad instruction
};

struct ExtraAccumInfo {
    ValueId hdr_phi = 0;       // header Phi in original loop (inner BLAS header for nested bvh32)
    ValueId outer_hdr_phi = 0; // outer TLAS header Phi for nested bvh32 (0 for bvh64)
    ValueId init_val = 0;      // incoming value from `pre`
    ValueId exit_arm = 0;      // value arriving at `commit_merge` from `non_opaque_exit`
    ValueId loop_exit_val = 0; // value escaping `loop_body` (latch incoming for `hdr_phi`)
    bool is_min_t = false;
    bool is_argmin_payload = false;
    bool is_monotone_counter = false;
    bool dead_on_active = false;
    ValueId update_cond = 0; // B1 update predicate (for pairing argmin payload with min_t)
    ValueId paired_min_phi = 0;
    ValueId rq_phi = 0; // created Phi in `rq_hdr`
};

struct CandTestInfo {
    BlockId tri_blk = UINT32_MAX;
    BlockId cand_hdr = UINT32_MAX;
    BlockId non_opaque_entry = UINT32_MAX;
    BlockId non_opaque_exit = UINT32_MAX;
    BlockId commit_merge = UINT32_MAX;
    std::unordered_set<BlockId> non_opaque_region;

    ValueId cand_exec = 0;
    ValueId non_opaque_exec = 0;
    ValueId non_opaque_mask = 0;
    ValueId commit_cond = 0;
    ValueId tmin_val = 0;

    ValueId cand_t = 0;
    ValueId cand_bary_u = 0;
    ValueId cand_bary_v = 0;
    ValueId cand_front_word = 0;
    ValueId cand_tri_node = 0;
    ValueId cand_inst_node = 0;
    std::unordered_set<ValueId> cand_t_aliases;
    std::unordered_set<ValueId> cand_u_aliases;
    std::unordered_set<ValueId> cand_v_aliases;
    std::unordered_set<ValueId> cand_front_aliases;
    std::unordered_set<ValueId> cand_tri_aliases;
    std::unordered_set<ValueId> cand_inst_aliases;

    ValueId phi_hit_tri = 0;
    ValueId phi_hit_inst = 0;
    ValueId phi_tmax = 0;
    ValueId phi_bary_u = 0;
    ValueId phi_bary_v = 0;
    ValueId phi_front_word = 0;
    bool terminate_on_first = false;

    std::unordered_set<ValueId> dead_commit_insts;
    std::vector<ExtraAccumInfo> extra_accums;
    std::vector<Bvh4MetaReplacement> cand_meta_reps;
    std::unordered_set<ValueId> cand_meta_dead;
    std::vector<std::pair<ValueId, ValueId>> cand_meta_ls_bypass;
    std::unordered_set<ValueId> inactive_zero_inputs;
    std::vector<std::pair<ValueId, ValueId>> invariant_inputs; // (in_loop_val, pre_loop_val)
};

struct EscapingUse {
    ValueId val = 0;
    enum class Kind : uint8_t {
        HitFlag,
        HitT,
        BaryU,
        BaryV,
        FrontWord,
        IterTimeoutZero,
        InactiveFallback,
        ExtraAccum,
        LeakPlugMinT
    } kind = Kind::InactiveFallback;
    ValueId fallback_init = 0;
    size_t accum_idx = 0;
};

struct AnalyzedSite {
    BlockId bvh_blk = UINT32_MAX;
    ValueId bvh_id = 0;
    BlockId hdr = UINT32_MAX;
    BlockId pre = UINT32_MAX;
    BlockId latch = UINT32_MAX;
    BlockId exit_src = UINT32_MAX;
    BlockId exit_blk = UINT32_MAX;
    std::unordered_set<BlockId> loop_body;
    ValueId entry_exec = 0;
    ValueId phi_tmax = 0;
    ValueId phi_ox = 0, phi_oy = 0, phi_oz = 0;
    ValueId phi_dx = 0, phi_dy = 0, phi_dz = 0;
    ValueId tlas_d0 = 0, tlas_d1 = 0;
    ValueId tlas_shr8_lo = 0, tlas_shr8_hi = 0;
    ValueId tlas_root_load = 0; // matched SLoad.1 / GlobalLoad.1 at (tlas_va | 0x30)
    ValueId mask_ssa = 0;
    uint32_t const_mask = 0;
    bool dynamic_mask = false;
    int32_t cull_factor = 0;
    ValueId dyn_ray_flags = 0; // loop-invariant DXR RayFlags U32 (bits [9:0] map 1:1 to SPIR-V RayFlags)
    bool is_cand_mode = false;
    bool is_leak_plug_mode = false;
    bool leak_plug_min_t_on_front = false; // true => min_t tracks front-faces (0xfe), commit tracks back-faces (0xff)
    ValueId leak_plug_phi_min_t = 0;       // header Phi carrying min_t for the non-committed winding
    bool need_full_rq = false;
    TriHitInfo tri_info;
    CandTestInfo cand_info;
    ValueId exit_hit_tri = 0;
    ValueId exit_hit_inst = 0;
    ValueId pre_hit_tri = 0;
    ValueId pre_hit_inst = 0;
    std::vector<Bvh4MetaReplacement> meta_reps;
    std::vector<std::pair<ValueId, ValueId>> meta_ls_bypass;
    std::unordered_set<ValueId> meta_dead;
    std::vector<EscapingUse> escapes;
    uint32_t ray_flags = 0;

    // Two-level nested bvh32 (TLAS + inner BLAS) traversal fields:
    bool is_nested_bvh32 = false;
    ValueId blas_bvh_id = 0;
    BlockId blas_hdr = UINT32_MAX;
    std::unordered_set<BlockId> exit_trampolines;
    std::unordered_set<BlockId> exit_arm_preds;
    ValueId ray_ox = 0, ray_oy = 0, ray_oz = 0;
    ValueId ray_dx = 0, ray_dy = 0, ray_dz = 0;
    ValueId ray_tmax = 0;
    struct ExitPhiPlan {
        ValueId exit_phi = 0;
        EscapingUse::Kind kind = EscapingUse::Kind::InactiveFallback;
        ValueId fallback_init = 0;
        size_t accum_idx = 0;
    };
    std::vector<ExitPhiPlan> exit_phi_plans;
};

struct RewrittenTlasRoot {
    ValueId load_id = 0;
    ValueId tlas_d0 = 0;
    ValueId tlas_d1 = 0;
};

// Immutable paired-site plan produced by side-effect-free analysis and consumed by emit_paired_site_plan.
struct PairedSitePlan {
    AnalyzedSite siteA;
    AnalyzedSite siteB;
    BlockId merge_blk = UINT32_MAX;
    BlockId a_arm_pred = UINT32_MAX;
    BlockId b_arm_pred = UINT32_MAX;
    bool a_exits_direct_to_M = false;
    bool b_exits_direct_to_M = false;
    bool is_disjoint_branch = false; // true => siteA and siteB are mutually exclusive branches merging at merge_blk
    std::vector<Bvh4MetaReplacement> shared_reps;
    std::vector<std::pair<ValueId, ValueId>> shared_ls_bypass;
    std::unordered_set<ValueId> shared_dead;
    std::unordered_set<BlockId> both_loops;
};

// Immutable multi-site nested bvh32 shared-consumer metadata plan (e.g. sequential/skip-edge cascades feeding a
// shared post-loop metadata merge block M). Every member extracts demanded scalar channels immediately in its own
// done block so rayQueryEXT lifetimes never overlap across members.
struct NestedBvh32GroupPlan {
    struct DagNode {
        bool is_member = false;
        size_t member_idx = 0; // valid when is_member
        ValueId tri_val = 0;   // exit_hit_tri (member) or Phi (merge)
        BlockId blk = UINT32_MAX;
        ValueId member_pre_tri = 0; // for member: fallback hit_tri carried on !entry_exec (0 => const 0)
        std::vector<std::pair<ValueId, BlockId>> phi_arms;  // for Phi: (inc_tri, pred_blk)
        std::vector<std::pair<ValueId, BlockId>> skip_arms; // for member exit_blk: non-loop skip (inc_tri, pred_blk)
    };
    std::vector<AnalyzedSite> members; // RPO order: earliest .. latest
    BlockId merge_blk = UINT32_MAX;
    ValueId m_tri = 0;
    std::vector<DagNode> dag_nodes; // topological order (dependencies before users, ending at m_tri)
    std::vector<Bvh4MetaReplacement> shared_reps;
    std::vector<std::pair<ValueId, ValueId>> shared_ls_bypass;
    std::unordered_set<ValueId> shared_dead;
    std::unordered_set<BlockId> all_loops; // union of all members' loop_body + exit_trampolines
};

struct EmittedSite {
    BlockId done_blk = UINT32_MAX;
    ValueId done_tuple = 0;
    uint32_t rq_slot = 0;
    std::vector<ValueId> min_t_rq_phis;
    std::vector<ValueId> argmin_rq_phis;
    std::vector<ValueId> counter_rq_phis;
};

struct CoreAnalysisResult {
    RayQueryRejectReason reason = RayQueryRejectReason::Ok;
    std::string detail;
    bool ok() const noexcept { return reason == RayQueryRejectReason::Ok; }
};

// Per-pass RAII predicate memoization cache (owned on `pass_rayquery`'s stack; cleared on every IR rewrite).
struct PredCacheScope {
    explicit PredCacheScope(bool stage5_match = false);
    ~PredCacheScope();
    void clear();
    PredCacheScope(const PredCacheScope&) = delete;
    PredCacheScope& operator=(const PredCacheScope&) = delete;
};
bool stage5_match_enabled();

// Shared pure IR query and predicate helpers (pass_rayquery_pred.cpp).
void invalidate_rayquery_pred_cache();
bool cfg_can_reach_cached(const IrModule& m, BlockId src, BlockId dst);
bool pred_cache_lookup_phi_dg(ValueId phi_id, ValueId cur, int depth, ValueId& out);
void pred_cache_store_phi_dg(ValueId phi_id, ValueId cur, int depth, ValueId val);
ValueId strip_cast(const IrModule& m, ValueId v);
bool get_const_u32(const IrModule& m, ValueId v, uint32_t& out);
bool get_const_f32_bits(const IrModule& m, ValueId v, uint32_t& out);
ValueId peel_lane_select_new(const IrModule& m, ValueId v, ValueId expected_cond = 0);
std::unordered_set<BlockId> compute_natural_loop(const IrModule& m, const Cfg& g, BlockId hdr, BlockId latch);
bool find_innermost_loop(const IrModule& m, const Cfg& g, BlockId blk, BlockId& out_hdr,
                         std::unordered_set<BlockId>& out_loop);
// Returns all natural loops containing `blk`, sorted innermost -> outermost.
void find_containing_loops(const IrModule& m, const Cfg& g, BlockId blk,
                           std::vector<std::pair<BlockId, std::unordered_set<BlockId>>>& out);
std::vector<BlockId> build_def_block(const IrModule& m);
std::vector<std::vector<ValueId>> build_users(const IrModule& m);
bool clear_overwritten_loop_seeds(IrModule& m, const Cfg& g, const std::vector<std::vector<ValueId>>& users);
ValueId phi_incoming(const IrInst& pins, BlockId pred);
ValueId trace_to_hdr_phi(const IrModule& m, BlockId hdr, ValueId v, int depth = 0);
bool b1_implies(const IrModule& m, ValueId a, ValueId b, int depth = 0);
bool mask_eq_b1(const IrModule& m, ValueId mask_val, ValueId b1_val, int depth = 0);
bool mask_implies_b1(const IrModule& m, ValueId mask_val, ValueId want_b1);
bool b1_disjoint(const IrModule& m, ValueId a, ValueId b);
bool b1_implies_eq_zero(const IrModule& m, ValueId cond, ValueId target);
bool b1_are_complements(const IrModule& m, ValueId x, ValueId y);
ValueId complement_union_guard(const IrModule& m, ValueId a, ValueId b);
void collect_lor_leaves(const IrModule& m, ValueId v, std::vector<ValueId>& out, int depth = 0);
ValueId unwrap_exec_land(const IrModule& m, ValueId v);
ValueId unwrap_accept_to_reject(const IrModule& m, ValueId accept_cond);

// Overwrite, zero-test, and timeout analysis (pass_rayquery_overwrite.cpp).
bool is_undef_init(const IrModule& m, ValueId v, ValueId entry_exec);
bool is_lane_local_pure_alu(Op op);
ValueId widen_guard_by_dom_skip(const IrModule& m, BlockId blk, ValueId dg);
ValueId phi_diamond_overwrite_guard(const IrModule& m, ValueId phi_id, ValueId cur, int depth = 0);
ValueId phi_complement_overwrite_guard(const IrModule& m, ValueId phi_id, ValueId v_then, ValueId p);
bool only_zero_tested(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                      ValueId entry_exec, const std::unordered_set<BlockId>& loop_body,
                      const std::vector<BlockId>& def_blk, const std::unordered_set<ValueId>* ignore_users = nullptr,
                      ValueId* fail_user = nullptr);
bool is_iter_timeout_val(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId val, ValueId init_v,
                         ValueId entry_exec, BlockId hdr, const std::unordered_set<BlockId>& loop_body,
                         const std::vector<BlockId>& def_blk,
                         const std::unordered_set<ValueId>* ignore_users = nullptr);

// Inactive-lane taint & dead-VGPR carryover proofs (pass_rayquery_taint.cpp).
bool is_inactive_fallback_only(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                               ValueId init_val, ValueId entry_exec, const std::unordered_set<BlockId>& loop_body,
                               const std::vector<BlockId>& def_blk,
                               const std::unordered_set<ValueId>* ignore_dead = nullptr, TraceLog dbg = {});
bool inactive_lanes_unobserved(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                               ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                               const std::unordered_set<BlockId>* ignore_blocks = nullptr,
                               const std::vector<BlockId>* def_blk_ptr = nullptr,
                               const std::unordered_set<ValueId>* ignore_users = nullptr, int depth = 0);
bool only_dead_vgpr_carryover(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId root,
                              ValueId ls_exec, const std::unordered_set<ValueId>& dead,
                              const std::unordered_set<BlockId>* ignore_blocks = nullptr,
                              const std::vector<BlockId>* def_blk_ptr = nullptr,
                              const std::unordered_set<ValueId>* ignore_users = nullptr, ValueId init_ov_guard = 0);

// Triangle / instance / cull-flag matching (pass_rayquery_tri.cpp).
bool match_tlas_base_shr8(const IrModule& m, ValueId v, ValueId entry_exec, ValueId& out_d0, ValueId& out_d1);
bool find_instance_mask(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                        const std::vector<BlockId>& def_blk, ValueId inst_gload, ValueId& out_mask_val,
                        uint32_t& out_const_mask, bool& out_dynamic);
bool find_cull_factor(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                      const std::vector<BlockId>& def_blk, ValueId inst_gload, int32_t& out_cull,
                      ValueId* out_dyn_ray_flags = nullptr, const Cfg* g_ptr = nullptr, BlockId pre_blk = UINT32_MAX,
                      BlockId hdr_blk = UINT32_MAX, ValueId entry_exec = 0);
int classify_cand_node_kind(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                            const std::vector<BlockId>& def_blk, ValueId v, ValueId cur_node_root, int depth = 0);
bool match_tri_hit_block(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                         const std::vector<BlockId>& def_blk, BlockId hdr, ValueId bvh_id, ValueId expected_phi_tmax,
                         ValueId cur_node_root, TriHitInfo& out, std::string& why);
bool match_leak_plug_tri_region(const IrModule& m, const std::unordered_set<BlockId>& loop_body,
                                const std::vector<BlockId>& def_blk, BlockId hdr, ValueId bvh_id,
                                ValueId expected_phi_tmax, ValueId cur_node_root, TriHitInfo& out,
                                bool& out_min_t_on_front, ValueId& out_phi_min_t, std::string& why,
                                const std::unordered_set<BlockId>* outer_loop_body = nullptr);

// BVH4 metadata load matching & dead-set closure (pass_rayquery_meta.cpp).
bool is_const_zero_peeled(const IrModule& m, ValueId v);
bool match_inst_addr(const IrModule& m, ValueId lo, ValueId hi, ValueId tlas_d0, ValueId tlas_d1, ValueId hit_inst,
                     uint32_t& out_off, ValueId gload_exec = 0, ValueId pre_inst_lo = 0, ValueId pre_inst_hi = 0);
void match_bvh4_metadata_loads(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                               const std::vector<BlockId>& blocks_to_scan, ValueId tlas_d0, ValueId tlas_d1,
                               ValueId hit_inst, ValueId hit_tri, std::vector<Bvh4MetaReplacement>& out,
                               const std::unordered_set<ValueId>* ignore_users = nullptr,
                               const std::unordered_set<BlockId>* ignore_blocks = nullptr,
                               const std::vector<BlockId>* def_blk_ptr = nullptr, bool allow_o2w = false,
                               bool allow_pos = false, ValueId pre_inst_lo = 0, ValueId pre_inst_hi = 0);
std::unordered_set<ValueId>
compute_meta_dead_set(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                      const std::vector<Bvh4MetaReplacement>& metas, const std::unordered_set<BlockId>& skip_blocks,
                      const std::vector<BlockId>& def_blk, std::vector<std::pair<ValueId, ValueId>>& ls_bypass,
                      bool ignore_users_in_skip = false, const std::unordered_set<ValueId>* ignore_users = nullptr);

// Site-level utilities (pass_rayquery_site.cpp).
ValueId hdr_phi_for_exit_val(const IrModule& m, BlockId hdr, BlockId latch, ValueId exit_val);
bool find_tlas_shr8_pair(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId pre_init,
                         ValueId entry_exec, ValueId& out_lo, ValueId& out_hi);

// Candidate-region accumulator & guard proofs (pass_rayquery_cand_accum.cpp).
bool peels_to_val(const IrModule& m, ValueId v, ValueId target);
bool guard_covers_all_hits(const IrModule& m, ValueId guard, ValueId entry_exec, ValueId hit_tri_esc);
bool verify_min_t_postloop_guarded(const IrModule& m, const std::vector<std::vector<ValueId>>& users, ValueId esc_val,
                                   ValueId final_tmax_esc, ValueId entry_exec,
                                   const std::unordered_set<BlockId>& loop_body, const std::vector<BlockId>& def_blk,
                                   const std::unordered_set<ValueId>& meta_dead,
                                   std::unordered_set<ValueId>& out_guard_cmps,
                                   const std::unordered_set<ValueId>* paired_safe_phis = nullptr,
                                   const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
                                   ValueId exit_hit_tri = 0);
bool verify_argmin_payload_postloop_guarded(const IrModule& m, const std::vector<std::vector<ValueId>>& users,
                                            ValueId esc_val, ValueId entry_exec,
                                            const std::unordered_set<BlockId>& loop_body,
                                            const std::vector<BlockId>& def_blk,
                                            const std::unordered_set<ValueId>& meta_dead,
                                            const std::unordered_set<ValueId>& guard_cmps,
                                            const std::unordered_set<ValueId>* paired_safe_phis = nullptr,
                                            const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr);
bool extract_cbr_lane_guard(const IrModule& m, BlockId b, ValueId& out_b1, BlockId& out_active, BlockId& out_skip);
void compute_region_exec(const IrModule& m, BlockId entry, ValueId entry_exec,
                         const std::unordered_set<BlockId>& region, std::unordered_map<BlockId, ValueId>& blk_exec,
                         std::unordered_map<BlockId, ValueId>& skip_edge_guard);
ValueId narrow_req_on_skip_edge(const IrModule& m, ValueId req, ValueId skip_guard);
bool prove_in_region_min_t(const IrModule& m, ValueId hdr_phi, ValueId exit_arm,
                           const std::unordered_set<BlockId>& non_opaque_region, const std::vector<BlockId>& def_blk,
                           const std::unordered_set<ValueId>& cand_t_aliases,
                           const std::unordered_map<BlockId, ValueId>& blk_exec,
                           const std::unordered_map<BlockId, ValueId>& skip_edge_guard, ValueId& out_update_cond,
                           ValueId entry_exec = 0);
bool prove_in_region_argmin_payload(const IrModule& m, ValueId hdr_phi, ValueId exit_arm, ValueId want_cond,
                                    const std::unordered_set<BlockId>& non_opaque_region,
                                    const std::vector<BlockId>& def_blk,
                                    const std::unordered_map<BlockId, ValueId>& blk_exec,
                                    const std::unordered_map<BlockId, ValueId>& skip_edge_guard);
bool prove_in_region_monotone_counter(const IrModule& m, ValueId hdr_phi, ValueId exit_arm,
                                      const std::unordered_set<BlockId>& non_opaque_region,
                                      const std::vector<BlockId>& def_blk,
                                      const std::unordered_map<BlockId, ValueId>& blk_exec,
                                      const std::unordered_map<BlockId, ValueId>& skip_edge_guard);

// Candidate-test region analysis (pass_rayquery_cand.cpp; side-effect-free).
// When `outer_loop_body` / `outer_hdr` / `blas_pre` are set (nested bvh32), `loop_body` and `hdr` refer to the inner
// BLAS loop while committed hit Phis are lifted through `blas_pre` to `outer_hdr` and shell-input audits cover all of
// `outer_loop_body \ non_opaque_region`.
bool match_cand_test_region(
    const IrModule& m, const std::unordered_set<BlockId>& loop_body, const std::vector<BlockId>& def_blk,
    const std::vector<std::vector<ValueId>>& users, BlockId hdr, BlockId pre, BlockId latch, ValueId entry_exec,
    ValueId bvh_id, ValueId phi_tmax, ValueId cur_node_root, ValueId tlas_d0, ValueId tlas_d1,
    const std::vector<std::pair<BlockId, ValueId>>& cand_only_ops, CandTestInfo& out, std::string& err,
    const std::unordered_set<ValueId>* extra_post_meta_dead = nullptr,
    const std::unordered_set<ValueId>* paired_safe_phis = nullptr,
    const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
    const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr, bool allow_pos_fetch = false,
    const std::unordered_set<ValueId>* proven_rq_counter_phis = nullptr,
    const std::unordered_set<BlockId>* outer_loop_body = nullptr, BlockId outer_hdr = UINT32_MAX,
    BlockId blas_pre = UINT32_MAX, ValueId outer_phi_tmax = 0, BlockId outer_exit_blk = UINT32_MAX,
    const std::unordered_set<BlockId>* outer_exit_preds = nullptr, const std::vector<BlockId>* outer_latches = nullptr,
    TraceLog dbg = {}); // dbg: DebugOptions::rayquery_log

// Site & paired-site analysis (pass_rayquery_analysis.cpp; side-effect-free).
CoreAnalysisResult
analyze_site_core(const IrModule& m, const Cfg& g, BlockId bvh_blk, ValueId bvh_id, const std::vector<BlockId>& def_blk,
                  const std::vector<std::vector<ValueId>>& users, AnalyzedSite& out,
                  const std::unordered_set<ValueId>* extra_post_meta_dead = nullptr,
                  const std::unordered_set<ValueId>* paired_safe_phis = nullptr, bool allow_canonical_leak_plug = false,
                  const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
                  const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr, bool allow_pos_fetch = false,
                  const std::unordered_set<ValueId>* proven_rq_counter_phis = nullptr,
                  TraceLog dbg = {}); // dbg: DebugOptions::rayquery_log

// Two-level nested bvh32 (TLAS + inner BLAS) analyzer (pass_rayquery_analysis.cpp; side-effect-free).
CoreAnalysisResult analyze_nested_bvh32_site(const IrModule& m, const Cfg& g, BlockId bvh_blk, ValueId bvh_id,
                                             const std::vector<BlockId>& def_blk,
                                             const std::vector<std::vector<ValueId>>& users, AnalyzedSite& out,
                                             TraceLog dbg, bool allow_pos_fetch = false,
                                             const std::unordered_set<ValueId>* extra_post_meta_dead = nullptr,
                                             bool probe_only = false, bool allow_canonical_leak_plug = false,
                                             const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
                                             const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr,
                                             const std::unordered_set<ValueId>* proven_rq_counter_phis = nullptr);

// Side-effect-free multi-site nested bvh32 shared-consumer metadata planner.
bool plan_nested_bvh32_group(const IrModule& m, const Cfg& g, const std::vector<BlockId>& def_blk,
                             const std::vector<std::vector<ValueId>>& users, const AnalyzedSite& trigger_site,
                             const std::vector<std::pair<BlockId, ValueId>>& sites,
                             const std::unordered_set<ValueId>& consumed_sites, TraceLog dbg, bool allow_pos_fetch,
                             NestedBvh32GroupPlan& out_plan,
                             const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
                             const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr,
                             const std::unordered_set<ValueId>* proven_rq_counter_phis = nullptr);

// Eliminate guest TLAS+0x30 root-node loads whose TLAS is served by native Op::RayQuery.
void eliminate_rewritten_tlas_root_loads(IrModule& m, const std::vector<RewrittenTlasRoot>& roots, TraceLog dbg);

RayQueryRejectReason verify_site_escapes(const IrModule& m, const std::vector<BlockId>& def_blk,
                                         const std::vector<std::vector<ValueId>>& users, AnalyzedSite& site,
                                         const std::unordered_set<ValueId>& combined_dead, TraceLog dbg);

bool plan_paired_site(const IrModule& m, const Cfg& g, const std::vector<BlockId>& def_blk,
                      const std::vector<std::vector<ValueId>>& users, const AnalyzedSite& siteB_in,
                      const std::vector<std::pair<BlockId, ValueId>>& sites, size_t si,
                      const std::unordered_set<ValueId>& consumed_sites, TraceLog dbg, PairedSitePlan& out_plan,
                      const std::unordered_set<ValueId>* proven_rq_min_t_phis = nullptr,
                      const std::unordered_set<ValueId>* proven_rq_argmin_phis = nullptr, bool allow_pos_fetch = false,
                      const std::unordered_set<ValueId>* proven_rq_counter_phis = nullptr);

// CFG rewrite & DCE (pass_rayquery_emit.cpp, pass_rayquery_emit_group.cpp; mutates IrModule & Cfg).
void replace_uses(IrModule& m, ValueId from, ValueId to, const std::unordered_set<BlockId>* skip_blocks = nullptr);
void replace_uses_with_users(IrModule& m, std::vector<std::vector<ValueId>>& users, size_t orig_inst_count,
                             ValueId from, ValueId to, const std::unordered_set<BlockId>* skip_blocks = nullptr);
void replace_uses_batch(IrModule& m, const std::vector<std::pair<ValueId, ValueId>>& reps,
                        const std::unordered_set<BlockId>* skip_blocks = nullptr);
void replace_uses_in_blocks(IrModule& m, ValueId from, ValueId to, const std::unordered_set<BlockId>& only_blocks);
ValueId make_const32(IrModule& m, Ty ty, uint32_t bits);
ValueId ensure_f32(IrModule& m, BlockId blk, ValueId v);
bool is_pure_for_dce(Op op);
bool local_dce(IrModule& m);
EmittedSite emit_analyzed_site(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk, const AnalyzedSite& site,
                               uint32_t& next_rq_slot, std::unordered_set<BlockId>& dead_preheader_lds_check,
                               bool per_lane_rq = false, std::vector<std::vector<ValueId>>* users = nullptr);
void emit_paired_site_plan(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk, const PairedSitePlan& plan,
                           uint32_t& next_rq_slot, std::unordered_set<BlockId>& dead_preheader_lds_check,
                           EmittedSite& out_emA, EmittedSite& out_emB, bool per_lane_rq = false,
                           std::vector<std::vector<ValueId>>* users = nullptr);
void emit_nested_bvh32_group(IrModule& m, Cfg& g, const std::vector<BlockId>& def_blk, const NestedBvh32GroupPlan& plan,
                             uint32_t& next_rq_slot, std::unordered_set<BlockId>& dead_preheader_lds_check,
                             std::vector<EmittedSite>& out_emitted, bool per_lane_rq = false,
                             std::vector<std::vector<ValueId>>* users = nullptr);
void cleanup_dead_preheader_lds(IrModule& m, const std::unordered_set<BlockId>& dead_preheader_lds_check);
void cleanup_dead_uses_getpc(IrModule& m, Cfg& g, const PassOptions& opts, TraceLog dbg = {});
void coalesce_rayquery_slots(IrModule& m, uint32_t min_slots_to_coalesce = 8u, TraceLog dbg = {});

} // namespace xlat::ir::rq_detail
