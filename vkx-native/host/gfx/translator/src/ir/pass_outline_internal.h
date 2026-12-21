#pragma once
// Internal declarations shared across the pass_outline implementation units:
//   - pass_outline_cfg.cpp   : predicates, intra-block canonicalization, ipdom, SESE discovery, CFG/IR helpers
//   - pass_outline_exact.cpp : exact SESE region isomorphism check and outlining
//   - pass_outline_param.cpp : parametric SESE region matching, prefix/suffix hoisting, and outlining
//   - pass_outline.cpp       : pass_outline() round driver and class selection
#include "pass_outline.h"
#include "trace.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::outline_detail {

inline constexpr uint32_t kNo = 0xffffffffu;
inline constexpr uint32_t kDefaultMinInsts = 92000u;
inline constexpr uint32_t kDefaultMinRegionInsts = 120u;
inline constexpr uint32_t kMinNetSavings = 4500u;
inline constexpr uint32_t kMaxPdomSteps = 64u;
inline constexpr uint32_t kMaxRounds = 32u;
inline constexpr uint32_t kMaxParams = 1024u;
inline constexpr uint32_t kMaxReturns = 250u;
inline constexpr uint32_t kSplitMinBlocks = 4000u;

inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

enum class EffectKind : uint8_t { Pure = 0, Read = 1, Sync = 2 };

struct CanonUndo {
    std::vector<std::pair<BlockId, std::vector<ValueId>>> bodies;
    std::vector<std::pair<ValueId, std::pair<ValueId, ValueId>>> swapped_args;
};

struct RegionCand {
    BlockId H = 0, X = 0;
    bool has_loop_back = false;
    uint32_t live_insts = 0;
    uint64_t hash = 0;
    std::vector<BlockId> blocks;            // canonical DFS-RPO from H stopping at X
    std::vector<BlockId> exit_preds;        // blocks in `blocks` with edge -> X, in `blocks` order
    std::vector<std::vector<ValueId>> body; // live non-dead body ValueIds per block in `blocks`
    std::unordered_map<BlockId, uint32_t> loc;
    std::unordered_map<ValueId, std::pair<uint32_t, uint32_t>> body_pos; // ValueId -> (bi, k)
};

// Per-block precomputed metadata (built once per outlining round in O(total insts)) so candidate discovery over
// (H, ipdom^step[H]) never re-scans block bodies or allocates hash maps for singleton/unprofitable regions.
struct BlockMeta {
    uint32_t live_cnt = 0;    // live body insts + 1 (for term)
    uint32_t non_wrapper = 0; // live body insts with op != Call && op != Extract
    uint64_t body_hash = 0;   // structural hash of B.body live insts + size + term op/sub/flags
    uint8_t forbidden = 0;    // 1 if block cannot belong to any outlined SESE region
    uint8_t term_kind = 0;    // 0=other, 1=Branch, 2=CondBranch
    BlockId term_t0 = 0;
    BlockId term_t1 = 0;
};

// Fixed-size (40-byte, zero heap allocation) SESE region descriptor kept during candidate discovery.
// Full RegionCand (blocks, loc, exit_preds, body, body_pos) is materialized lazily only for buckets with >= 2 entries
// that pass the profitability upper bound.
struct CandProto {
    BlockId H = 0, X = 0;
    uint32_t nblocks = 0;
    uint32_t live_insts = 0;
    uint64_t hash = 0;
    uint64_t topo_hash = 0;
    bool has_loop_back = false;
};

struct DiscoverScratch {
    std::vector<uint32_t> stamp;
    std::vector<uint32_t> loc;
    uint32_t cur_stamp = 0;
    std::vector<BlockId> post;
    std::vector<std::pair<BlockId, uint32_t>> stack;
    explicit DiscoverScratch(uint32_t nb) : stamp(nb, 0), loc(nb, kNo) {}
};

// External input site inside template R0.
struct ExtSite {
    enum Kind : uint8_t { InstArg, InstExtra, TermArg, PhiIn, HeaderPhiInit };
    Kind kind = InstArg;
    ValueId inst_id = 0; // in R0 (instruction, terminator, or internal Phi)
    uint32_t slot = 0;   // arg idx, extra idx, or phi pair idx (k in extra[k])
    Ty ty = Ty::U32;
    bool locked_const = false;
};

struct IsoMatch {
    std::vector<ValueId> b_vals;                           // external argument in B for each site (R0 site order)
    std::vector<std::pair<ValueId, ValueId>> matched_phis; // (phi_in_A, phi_in_B)
    std::unordered_map<ValueId, ValueId> phi_a_to_b;
    std::unordered_map<ValueId, ValueId> phi_b_to_a;
};

struct OutlineClass {
    std::vector<RegionCand> insts; // K >= 2 pairwise block-disjoint isomorphic instances (in RPO order)
    std::vector<ExtSite> sites;
    std::vector<IsoMatch> matches; // matches[j] aligns insts[0] -> insts[j] (matches[0] is identity)
    uint64_t savings = 0;
};

struct ParamOutlineClass {
    std::vector<RegionCand> insts;
    std::vector<uint8_t> shared;                              // size N: 1 if all K instances match block bi exactly
    std::vector<std::vector<std::vector<uint32_t>>> variants; // variants[bi][v] = list of instance indices j in arm v
    uint64_t net_savings = 0;
    uint32_t shared_blks = 0;
    uint32_t shared_insts = 0;
};

// --- pass_outline_cfg.cpp ---
bool is_module_const(const IrModule& m, ValueId v);
bool is_forbidden_op(Op op);
bool reaches_const32(const IrModule& m, ValueId v, int depth = 0);
bool img_sample_has_offset(ImgSampleKind k);
bool operand_must_lock_const(const IrModule& m, const IrInst& ins, uint32_t slot_idx, ValueId a0, ValueId a1);
bool is_commutative_binop(const IrInst& ins);
EffectKind inst_effect_kind(const IrInst& ins);
void restore_canonicalize(IrModule& m, const CanonUndo& undo);
void canonicalize_blocks(IrModule& m, CanonUndo& undo);
bool inst_is_cross_lane(const IrModule& m, const IrInst& ins);
uint32_t count_live_insts(const IrModule& m);
std::vector<uint32_t> compute_ipdom(const IrModule& m);
void refresh_cfg_and_rpo(IrModule& m, Cfg& g);
bool build_and_structure_outlined_cfg_impl(const IrModule& m, const Cfg& orig_g, const std::vector<BlockId>& fn_blocks,
                                           const std::vector<std::vector<BlockId>>& fn_succs, Cfg& out_cfg,
                                           Structure& out_st, bool dry_run = false);
bool is_internal_val(const IrModule& m, const RegionCand& R, ValueId v);
std::vector<BlockMeta> build_block_meta(const IrModule& m, bool allow_calls = false);
bool discover_region_proto(const IrModule& m, const Cfg& g, const std::vector<BlockMeta>& meta, BlockId H, BlockId X,
                           uint32_t min_region_insts, bool compute_topo, DiscoverScratch& sc, CandProto& out,
                           bool& fatal_for_h, uint32_t min_param_insts = 400u);
RegionCand materialize_region_cand(const IrModule& m, const CandProto& proto, DiscoverScratch& sc);
bool mem_origin_eq(const IrModule& m, ValueId a, ValueId b);
void replace_block_in_term(IrModule& m, BlockId pred, BlockId old_t, BlockId new_t);
void apply_replacements_all(IrModule& m, const std::unordered_map<ValueId, ValueId>& rep);
ValueId materialize_header_init(IrModule& m, BlockId C_j, const std::vector<BlockId>& P_out, ValueId phi_id);
ValueId make_undef(IrModule& m, Ty ty);

// --- pass_outline_exact.cpp ---
bool regions_isomorphic(const IrModule& m, const RegionCand& A, const RegionCand& B, IsoMatch& out,
                        const std::vector<std::vector<BlockId>>& phi_use_blks,
                        std::vector<ExtSite>* sites_out = nullptr,
                        const std::vector<ExtSite>* expected_sites = nullptr);
bool apply_outline_class(IrModule& m, const Cfg& orig_g, OutlineClass& cls, bool enforce_profitability, PassStats* st,
                         uint32_t min_net_sav = kMinNetSavings, bool standalone_cost = false, TraceLog log_dbg = {});

struct ColdOutlineConfig {
    uint32_t min_module_insts = 20000u;
    uint32_t min_region_insts = 600u;
    uint32_t max_params = 48u;
    uint32_t max_returns = 24u;
    uint32_t max_boundary = 56u;
    uint32_t max_loop_depth = 1u;
    uint32_t max_regions = 8u;
    bool require_branch_arm = true;
    bool audit_only = false;
    TraceLog log; // DebugOptions::outline_log (or audit_only) + DebugOptions::trace
};
uint32_t apply_cold_spill_budget_outlining(IrModule& m, Cfg& g, const ColdOutlineConfig& cfg, PassStats* st);

// --- pass_outline_param.cpp ---
bool block_inst_exact_match(const IrModule& m, const RegionCand& A, const RegionCand& B, uint32_t bi, size_t k);
bool block_bodies_exact_match(const IrModule& m, const RegionCand& A, const RegionCand& B, uint32_t bi);
uint32_t compute_common_prefix_len(const IrModule& m, const std::vector<RegionCand>& insts, uint32_t bi);
uint32_t compute_common_suffix_len(const IrModule& m, const std::vector<RegionCand>& insts, uint32_t bi,
                                   uint32_t prefix_len);
bool regions_same_topology(const IrModule& m, const RegionCand& A, const RegionCand& B);
bool apply_parametric_outline_class(IrModule& m, const Cfg& orig_g, ParamOutlineClass& cls, PassStats* st,
                                    TraceLog log = {});

} // namespace xlat::ir::outline_detail
