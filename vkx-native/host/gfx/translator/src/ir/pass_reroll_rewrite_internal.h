// Internal RerollRewriter declaration shared across pass_reroll_rewrite.cpp, pass_reroll_emit.cpp, and
// pass_reroll_finalize.cpp.
#pragma once

#include "pass_reroll_internal.h"
#include "trace.h"

#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::reroll_detail {

struct PreHdrEntry {
    BlockId orig_p;
    BlockId actual_p; // direct predecessor of pre_hdr
    uint32_t target_j;
};

struct SelKey {
    BlockId blk;
    std::vector<std::pair<uint32_t, ValueId>> items;
    bool operator==(const SelKey& o) const { return blk == o.blk && items == o.items; }
};

struct SelKeyHash {
    size_t operator()(const SelKey& k) const {
        uint64_t h = hash_mix(0x123456789abcdefull, k.blk);
        for (const auto& [j, v] : k.items) {
            h = hash_mix(h, j);
            h = hash_mix(h, v);
        }
        return size_t(h);
    }
};

struct PhiGroup {
    uint32_t bi = 0;
    Ty ty = Ty::U32;
    uint32_t flags = 0;
    std::vector<ValueId> orig; // size K (0 if copy j does not participate)
    ValueId merged_phi = 0;
};

struct UnifiedState {
    Ty ty = Ty::U32;
    std::vector<ValueId> init_val;  // size K: outside/H0-phi/const value used on iter j when hj_phi[j] == 0
    std::vector<uint8_t> init_conf; // size K: 1 if aligned sites disagreed on init_val[j]
    std::vector<ValueId> hj_phi;    // size K: hj_phi[j] for j >= 1 is original Phi at H_j (0 if absent)
    ValueId init_v = 0;             // value entering loop_hdr from pre_hdr
    ValueId hdr_phi = 0;            // single loop_hdr Phi
};

struct SubExitPred {
    BlockId clone_b;
    BlockId orig_b;
    uint32_t j;
};

struct BreakEdge {
    BlockId orig_gb;
    BlockId pred_blk; // direct predecessor of loop_exit
    uint32_t t_idx;   // index into exit_targets
    uint32_t glue_j;
};

// Rewrites one validated RerollChain into a structured loop.
// Safety rule: never hold a reference into m.insts or m.blocks across any call that appends to either vector.
struct RerollRewriter {
    IrModule& m;
    Cfg& g;
    const PassOptions& opts;
    const RerollChain& ch;
    PassStats* st;

    const uint32_t K;
    const uint32_t M;
    const uint32_t orig_nb;
    const BlockId H0;
    const BlockId XK;
    const TraceLog dbg;

    // Classification & analysis state.
    std::vector<std::unordered_map<BlockId, uint32_t>> blk_to_si;
    std::unordered_map<BlockId, uint32_t> multi_sub_blk_si;
    std::vector<uint8_t> owner_kind; // 0 = outside, 1 = in R_j, 2 = in G_j
    std::vector<uint32_t> owner_idx;
    std::vector<uint32_t> rpo_idx;
    std::vector<std::vector<BlockId>> hj_out_preds;
    bool has_entry_bypass = false;
    Scope iter_scope = Scope::Global;
    std::vector<BlockId> exit_targets;

    std::vector<ValueId> carry_vals;
    std::unordered_map<ValueId, uint32_t> carry_idx;
    std::vector<uint8_t> carry_from_glue; // 0 = from R_m, 1 = from G_m
    std::vector<uint32_t> carry_iter;
    std::unordered_set<ValueId> needed_after_r;
    std::unordered_set<ValueId> needed_cross_blk;

    // Loop structural blocks and emitted state.
    BlockId pre_hdr = kNo, loop_hdr = kNo, r_exit = kNo, loop_exit = kNo, loop_latch = kNo;
    bool any_glue = false;
    std::vector<BlockId> entry_blk, exit_blk;
    std::vector<std::vector<BlockSeg>> blk_segs;
    std::vector<PreHdrEntry> pre_hdr_entries;
    std::unordered_map<ValueId, ValueId> h0_phi_init;
    ValueId v_iter = 0;
    std::vector<ValueId> carry_hdr_phi;
    std::vector<ValueId> v_iter_eq;
    std::unordered_map<SelKey, ValueId, SelKeyHash> sel_cache;
    std::vector<std::pair<uint32_t, ValueId>> sel_items_buf;

    // Phi unification and per-copy value mappings.
    std::vector<std::unordered_map<ValueId, ValueId>> val_map;
    std::vector<PhiGroup> phi_groups;
    std::vector<std::unordered_map<ValueId, uint32_t>> phi_to_grp;
    std::vector<UnifiedState> unified_states;
    std::unordered_map<ValueId, uint32_t> hj_phi_to_ustate;
    std::unordered_map<ValueId, uint32_t> hdr_phi_to_ustate;
    std::unordered_map<ValueId, ValueId> prehdr_lift_map;

    // SubRegion edge tracking.
    std::vector<std::vector<SubExitPred>> single_exit_sub_preds;
    std::vector<std::vector<SubExitPred>> sub_to_node_preds;
    std::vector<SubExitPred> sub_to_rexit_preds;
    std::unordered_map<BlockId, uint32_t> sub_clone_iter;
    std::vector<std::unordered_map<ValueId, ValueId>> sub_pre_join_val;

    // Exit & glue tracking.
    std::vector<std::vector<uint32_t>> si_in_preds;
    std::vector<uint32_t> rexit_pred_sis;
    std::unordered_map<ValueId, ValueId> xj_phi_at_rexit;
    std::unordered_map<ValueId, ValueId> xk_phi_from_rk;
    std::vector<ValueId> ustate_after_r;
    std::vector<ValueId> carry_after_r;
    BlockId glue_entry = kNo;
    std::vector<std::vector<BlockId>> glue_exit_preds;
    std::vector<BreakEdge> break_edges;
    std::unordered_map<ValueId, ValueId> inv_ustate_rep;

    RerollRewriter(IrModule& mod, Cfg& cfg, const PassOptions& o, const RerollChain& chain, PassStats* stats)
        : m(mod), g(cfg), opts(o), ch(chain), st(stats), K(uint32_t(chain.insts.size())),
          M(uint32_t(chain.skel.size())), orig_nb(uint32_t(mod.blocks.size())), H0(chain.insts[0].H),
          XK(chain.insts[K - 1].X), dbg(o.debug.reroll_log, o.debug.trace), blk_to_si(K), owner_kind(orig_nb, 0),
          owner_idx(orig_nb, kNo), rpo_idx(orig_nb, kNo), hj_out_preds(K), val_map(K), phi_to_grp(K),
          single_exit_sub_preds(M), sub_to_node_preds(M), sub_pre_join_val(K), si_in_preds(M), glue_exit_preds(K - 1) {}

    bool fail(const char* why) const;
    BlockId new_block();
    std::vector<uint32_t> bis_of(uint32_t si) const;
    BlockId common_idom(BlockId a, BlockId b) const;
    bool run();

    // Steps 1..4 (pass_reroll_rewrite.cpp)
    bool classify_and_validate();
    bool check_bypass_uniformity();
    bool scan_uses_and_carries();
    bool check_multi_sub_escapes() const;
    void allocate_structure();
    ValueId lift_hj_out_phi_to_prehdr(uint32_t j, ValueId pid);
    void emit_preheader_and_header();
    ValueId emit_select_items(BlockId blk, const std::vector<std::pair<uint32_t, ValueId>>& items);
    ValueId lift_outside_val(ValueId v);
    ValueId resolve_in_r(uint32_t j, ValueId v);
    bool unify_phis_and_states();
    bool unify_inter_iter_states();

    // Steps 5..7 (pass_reroll_emit.cpp)
    bool emit_shared_inst(BlockId dst_blk, const std::vector<uint32_t>& bis, const std::vector<uint32_t>& members,
                          const std::vector<uint32_t>& pos);
    bool emit_supernodes();
    bool emit_single_node(uint32_t si, const std::vector<uint32_t>& all_members);
    bool emit_subregion_node(uint32_t si);
    ValueId resolve_phi_from_node(uint32_t p_si, uint32_t j, ValueId opid);
    bool fill_internal_phis();
    ValueId emit_rexit_phi_for(uint32_t j, ValueId opid);
    bool rewrite_glue_val_for(uint32_t j, ValueId v, ValueId& out_v);
    bool emit_rexit_and_glue();

    // Steps 8..9 (pass_reroll_finalize.cpp)
    bool emit_latch_and_exits();
    bool finalize_and_verify();
    bool lift_asymmetric_dominance();
};

} // namespace xlat::ir::reroll_detail
