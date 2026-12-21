// Private shared state and phase declarations for shorten_loop_live_ranges
// (spv_live_range.cpp + spv_live_range_remat.cpp).
#pragma once

#include "spv_opt_internal.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt::live_range_detail {

constexpr int kSinkEnd = 2;
constexpr int kRematEnd = 6;
constexpr uint32_t kHighPressureLoopLive = 112u;
constexpr uint32_t kHotUrWords = 56u;
constexpr uint32_t kHotUrLoopWords = 52u;
constexpr uint32_t kMaxNonLoopClusters = 6u;
constexpr int kUnifLoopRounds = 3;

enum class SubpassKind : uint8_t {
    Sink,
    LoopRemat,
    NonLoopRemat,
    UnifLoopRemat,
};

struct InstWord {
    std::vector<uint32_t> w;
    uint16_t op() const { return uint16_t(w[0] & 0xffff); }
    uint32_t wc() const { return uint32_t(w.size()); }
    uint32_t rid() const { return (has_result_id(op()) && w.size() >= 3) ? w[2] : 0u; }
};

struct NatLoop {
    uint32_t hdr = 0;
    std::vector<uint32_t> latches;
    std::vector<uint8_t> in_loop;
    std::vector<uint8_t> after_reach;   // blocks reachable from any exit edge (u in L -> v not in L)
    std::vector<uint8_t> can_reach_hdr; // blocks that can reach hdr in the CFG
};

struct PhiUseSite {
    uint32_t succ_blk;
    uint32_t inst_idx;
    uint32_t opnd_k;
};

struct BlkUses {
    std::vector<std::pair<uint32_t, uint32_t>> reg_sites;
    std::vector<PhiUseSite> phi_sites;
};

struct RematCluster {
    int32_t lca = -1;
    std::vector<uint32_t> ubs;
};

struct TargetCluster {
    uint32_t tgt = 0;
    std::vector<uint32_t> ubs;
};

bool is_remat_alu_op(uint16_t op);

// Module-wide immutable metadata scanned once before the subpass loop.
struct LiveRangeModuleState {
    spv::Module& m;
    uint32_t glsl_ext_id = 0;
    bool is_fragment_mod = false;
    bool any_ssbo_var = false;
    uint32_t fmt_meta_fn_id = 0;
    uint32_t div_loop_live_thr = 135u;
    uint32_t hot_tot_thr = 170u;
    uint32_t hot_loop_tot_thr = 135u;
    uint32_t hot_peak_thr = 165u;

    std::vector<uint8_t> is_immut_var;
    std::vector<uint8_t> is_ssbo_var;
    std::vector<uint8_t> int_ty_words;
    std::vector<uint32_t> ty_words;
    std::vector<uint32_t> base_id_ty;
    std::vector<uint32_t> ptr_pointee;
    std::vector<uint32_t> ptr_ty_sc;
    std::vector<uint8_t> type_buf_blk;
    std::vector<uint8_t> deco_any;
    std::vector<uint8_t> deco_no_contract;
    std::vector<uint8_t> var_vol;
    std::vector<uint8_t> var_nonwritable;
    std::vector<uint8_t> struct_m0_nonwritable;
    std::vector<uint8_t> struct_m0_vol;
    std::vector<uint8_t> fn_has_mem_hazard;
    std::vector<uint32_t> id_ty;

    LiveRangeModuleState(spv::Module& mod, uint32_t glsl_ext, const std::vector<uint8_t>& init_var_volatile,
                         const std::vector<uint8_t>& init_var_written);

    bool is_cheap_div_fp_or_glsl(uint16_t op, const uint32_t* w, uint32_t wc) const;
    bool inst_is_ssbo_hazard(uint16_t op, const uint32_t* w, uint32_t wc, const std::vector<uint32_t>& cur_id_ty,
                             const std::vector<uint8_t>& fn_haz) const;
    void resize_for_bound(uint32_t cur_b);
    void clone_no_contract(uint32_t orig_id, uint32_t nid);
    void build_fn_mem_hazards(uint32_t init_b);

  private:
    void scan_entry_models();
    void scan_debug_names(uint32_t init_b);
    void scan_annots(uint32_t init_b);
    void scan_globals(uint32_t init_b, const std::vector<uint8_t>& init_var_written);
};

// Per-function CFG, dominator, loop, hazard, and liveness state shared across subpasses 8d-1..8d-4.
struct LiveRangeShortener {
    LiveRangeModuleState& ms;
    SubpassKind kind;
    uint32_t cur_b;
    std::vector<int32_t>& blk_of;

    std::vector<BlockSpan> bspans;
    std::vector<uint32_t> flbls;
    size_t nb = 0;
    std::vector<std::vector<uint32_t>> succ;
    std::vector<std::vector<uint32_t>> pred;
    SpvDomTree dom;

    std::vector<int32_t> hdr_to_loop;
    std::vector<NatLoop> loops;
    std::vector<std::vector<InstWord>> binsts;
    std::vector<uint32_t> loop_depth;

    std::vector<int32_t> def_blk;
    std::vector<uint32_t> def_pos;
    std::vector<uint32_t> def_order;
    std::vector<uint32_t> topo_rank;
    std::vector<uint8_t> is_immut_ptr;
    std::vector<uint8_t> is_ssbo_ptr;
    std::vector<uint8_t> is_psb_ptr;
    std::vector<uint8_t> is_immut_expr;

    // Per-function SSBO hazard state.
    std::vector<uint8_t> blk_has_hazard;
    std::vector<int32_t> blk_last_hazard;
    std::vector<uint8_t> can_reach_from_hazard;
    std::vector<uint32_t> hz_stamp;
    std::vector<uint32_t> hz_wl;
    std::unordered_map<uint64_t, uint8_t> ssbo_safe_cache;
    uint32_t hz_epoch = 0;
    bool ssbo_hazards_built = false;

    // Uses & exact backward CFG liveness.
    std::vector<uint32_t> total_uses;
    std::vector<uint8_t> has_unreach_use;
    std::vector<uint8_t> is_xblk;
    std::vector<int32_t> vid_of;
    std::vector<uint32_t> id_of_vid;
    size_t n_xblk = 0;
    size_t nw = 0;
    std::vector<uint64_t> live_in;
    std::unordered_map<uint64_t, std::vector<uint32_t>> phi_edge_uses;
    std::vector<uint64_t> loop_back_live;
    std::vector<uint32_t> loop_live_cnt;
    std::vector<std::vector<uint32_t>> crossed_loops;
    std::vector<uint32_t> blk_peak_dw;
    std::vector<uint32_t> loop_peak_dw;

    LiveRangeShortener(LiveRangeModuleState& state, SubpassKind subpass_kind, uint32_t bound,
                       std::vector<int32_t>& block_of_label);
    ~LiveRangeShortener();

    // Analysis setup (spv_live_range.cpp).
    bool prepare_function(const FnSpan& fn, bool& seen_loop_this_pass);
    void ensure_loop_reach(NatLoop& nl);
    bool no_ssbo_hazard(uint32_t db, uint32_t dp, uint32_t tb);
    bool dag_ssbo_safe_at(const std::vector<uint32_t>& ids, uint32_t tb);

    // Instruction predicates & shared helpers (spv_live_range.cpp).
    bool is_immut_load(const InstWord& iw) const;
    bool is_sinkable_inst(const InstWord& iw) const;
    bool is_rematable_inst(const InstWord& iw) const;
    uint32_t id_words(uint32_t id) const;
    int32_t dom_lca(int32_t a, int32_t b) const;
    bool live_at_loops(uint32_t id, const std::vector<uint32_t>& llist) const;
    size_t first_body_pos(uint32_t b) const;
    size_t before_term_pos(uint32_t b) const;
    void insert_cloned_jit(uint32_t b, std::vector<InstWord>& cvec);
    void sweep_dead_immut_loads();
    void finalize_cloned_insts(std::vector<std::vector<InstWord>>& blk_cloned_insts);
    uint32_t clone_dag_into_block(uint32_t tgt, const std::vector<uint32_t>& dag_ids, uint32_t root_rid,
                                  std::vector<std::unordered_map<uint32_t, uint32_t>>& blk_clone_map,
                                  std::vector<std::vector<InstWord>>& blk_cloned_insts,
                                  std::vector<std::unordered_set<uint32_t>>& blk_cloned_roots);
    void rewrite_cluster_uses(const std::vector<uint32_t>& ubs, uint32_t new_root,
                              std::unordered_map<uint32_t, BlkUses>& umap);

    // Subpass phases (spv_live_range_remat.cpp).
    bool run_post_loop_sink();
    bool run_post_loop_remat();
    bool run_nonloop_hot_remat();
    bool run_uniform_loop_remat();

  private:
    bool collect_blocks_and_cfg(const FnSpan& fn);
    void find_natural_loops();
    bool check_pre_xblk_pressure() const;
    void copy_block_insts_and_loop_depths();
    void collect_defs_and_immut_ptrs();
    void build_ssbo_hazards();
    bool compute_uses_and_liveness();
    void compute_loop_back_liveness();
    void compute_intra_block_peak_dw();
    void populate_immut_exprs();

    // Subpass helpers (spv_live_range_remat.cpp).
    bool is_entry_root_table_base_shift(uint32_t id) const;
    bool is_nonloop_eligible_root(uint32_t id) const;
    bool is_dyn_immut_load_root(uint32_t id) const;
    std::vector<std::unordered_map<uint32_t, BlkUses>>
    collect_cross_block_uses(const std::vector<uint8_t>* filter) const;
    void find_post_loop_clusters(uint32_t rid, int32_t vi, uint32_t db, const std::vector<uint32_t>& ublks,
                                 bool pure_immut_root, std::vector<RematCluster>& best_clusters, uint32_t& best_li);
    void cluster_nonloop_targets(uint32_t db, std::unordered_map<uint32_t, std::vector<uint32_t>>& lifted_groups,
                                 const std::vector<uint32_t>& crossed_hot, const std::vector<int32_t>& crossed_hot_rpo,
                                 std::vector<TargetCluster>& clusters) const;
    void cluster_unif_targets(uint32_t db, std::vector<uint32_t>& tgts, const std::vector<uint32_t>& crossed_hot,
                              const std::vector<int32_t>& crossed_hot_rpo, size_t max_clusters,
                              std::vector<TargetCluster>& clusters) const;
};

} // namespace xlat::ir::spv_opt::live_range_detail
