// ===================================================================================================================
// pass_reroll_internal.h — Internal data structures and helpers shared across pass_reroll*.cpp.
// ===================================================================================================================
#pragma once

#include "pass.h"

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::reroll_detail {

constexpr uint32_t kNo = 0xffffffffu;
// Maximum outer-to-inner nested re-rolling rounds on a single module.
constexpr uint32_t kMaxRounds = 16u;
// Maximum immediate post-dominator steps explored per candidate entry block on round 0 (32 on later rounds).
constexpr uint32_t kMaxPdomSteps = 12u;
// Minimum live instructions in a single candidate SESE region so loop-header/select overhead is amortized.
constexpr uint32_t kMinRegionInsts = 150u;
// Minimum net live-instruction savings required to materialize a rolled loop.
constexpr uint32_t kMinNetSavings = 400u;
// Default module size gate: skip small shaders so normal programs incur no search overhead.
constexpr uint32_t kMinModInsts = 6000u;

inline uint64_t hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t pack_cbr(BlockId t, BlockId f) {
    return uint64_t(t) | (uint64_t(f) << 32);
}

struct ExtractScratch {
    std::vector<uint32_t> stamp;
    std::vector<uint32_t> loc;
    uint32_t cur_stamp = 0;
    explicit ExtractScratch(uint32_t nb) : stamp(nb, 0), loc(nb, kNo) {}
};

// Lightweight SESE summary used during discovery before materializing full per-block maps.
struct SeseProto {
    BlockId H = 0, X = 0;
    uint32_t nblocks = 0;
    uint32_t live_insts = 0;
    uint64_t topo_hash = 0;
};

struct SeseCand {
    BlockId H = 0, X = 0;
    uint32_t live_insts = 0;
    uint64_t topo_hash = 0;
    std::vector<BlockId> blocks;
    std::vector<BlockId> exit_preds;
    std::vector<std::vector<ValueId>> body;
    std::unordered_map<BlockId, uint32_t> loc;
    std::unordered_map<ValueId, std::pair<uint32_t, uint32_t>> body_pos;
};

struct BlockSeg {
    bool is_shared = false;
    std::vector<uint32_t> start; // size K (inclusive)
    std::vector<uint32_t> end;   // size K (exclusive)
};

struct AlignedNode {
    bool is_sub = false;
    bool single_exit = false;
    uint32_t single_exit_si = kNo;         // target SuperNode index when is_sub && single_exit (kNo == R.X)
    std::vector<BlockId> blk;              // size K when !is_sub
    std::vector<uint8_t> inv_cbr;          // size K when !is_sub (1 = CondBranch taken/fall swapped vs copy 0)
    std::vector<std::vector<BlockId>> sub; // size K when is_sub (RPO order; may be empty on one copy if single_exit)
    std::vector<BlockId> sub_exit_blk;     // size K when is_sub && single_exit (original exit BlockId in copy j)
};

struct PairAlign {
    std::vector<AlignedNode> nodes; // K=2 nodes in RPO order by A's entry block
    uint32_t sub_blks_a = 0;
    uint32_t sub_blks_b = 0;
    uint32_t matched_nodes = 0;
};

struct GlueCand {
    std::vector<BlockId> blocks; // RPO order, blocks[0] == X_j
    uint32_t live_insts = 0;
    std::vector<BlockId> break_targets; // distinct early-break targets (!= H_next)
};

struct RerollChain {
    std::vector<SeseCand> insts;                   // K >= 2
    std::vector<AlignedNode> skel;                 // M aligned SuperNodes (Single or SubRegion)
    std::vector<std::vector<BlockId>> glue_blocks; // K - 1 (empty when X_j == H_{j+1})
    std::vector<uint8_t> shared;                   // M (1 iff !skel[si].is_sub and all K blocks exact-match)
    std::vector<std::vector<std::vector<uint32_t>>> variants;
    uint32_t shared_blks = 0;
    uint32_t glue_insts = 0;
    uint64_t net_savings = 0;
};

// Shared IR predicates and builders (defined in pass_reroll_match.cpp).
bool is_module_const(const IrModule& m, ValueId v);
bool is_pure_speculatable(const IrInst& ins);
bool is_forbidden_op(Op op);
bool operand_must_lock_const(const IrModule& m, const IrInst& ins, uint32_t slot_idx, ValueId a0, ValueId a1);
bool is_commutative_binop(const IrInst& ins);
bool mem_origin_eq(const IrModule& m, ValueId a, ValueId b);
ValueId make_undef(IrModule& m, Ty ty);
ValueId make_select(IrModule& m, BlockId blk, ValueId cond, ValueId t_val, ValueId f_val);

// Normalization and CFG utilities (defined in pass_reroll_match.cpp).
void canonicalize_blocks(IrModule& m);
std::vector<uint32_t> compute_ipdom(const IrModule& m);
bool collapse_empty_trampolines(IrModule& m, Cfg& g);

// SESE discovery, instruction/block matching, pairwise alignment, and glue discovery (defined in
// pass_reroll_match.cpp).
bool discover_sese_proto(const IrModule& m, const Cfg& g, const std::vector<uint8_t>& forbid_blk, BlockId H, BlockId X,
                         ExtractScratch& sc, SeseProto& out, bool allow_small = false);
SeseCand materialize_sese(const IrModule& m, const SeseProto& proto, ExtractScratch& sc);
bool regions_same_topology(const IrModule& m, const SeseCand& A, const SeseCand& B);
bool inst_header_eq(const IrModule& m, ValueId i0, ValueId i1);
bool inst_segment_compat(const IrModule& m, const SeseCand& A, const SeseCand& B, uint32_t bi_a, uint32_t bi_b,
                         uint32_t k0, uint32_t k1, uint32_t base0, uint32_t base1, bool allow_commute,
                         const std::vector<uint32_t>* match_id_a = nullptr,
                         const std::vector<uint32_t>* match_id_b = nullptr);
bool block_bodies_exact_match(const IrModule& m, const SeseCand& A, const SeseCand& B, uint32_t bi_a, uint32_t bi_b);
std::vector<BlockSeg> align_block_segments(const IrModule& m, const std::vector<SeseCand>& insts,
                                           const std::vector<uint32_t>& bis);
bool align_pair_sese(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& ipdom, const SeseCand& A,
                     const SeseCand& B, PairAlign& out);
bool build_aligned_skeleton(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& ipdom,
                            const std::vector<SeseCand>& cands, std::vector<AlignedNode>& out_skel);
bool discover_guarded_glue(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& rpo_idx,
                           const std::vector<uint8_t>& forbid_blk, BlockId X_j, BlockId H_next, uint32_t min_break_rpo,
                           uint32_t max_insts, uint32_t max_blocks, ExtractScratch& sc, GlueCand& out);

// Loop re-rolling rewrite (defined in pass_reroll_rewrite.cpp).
bool apply_reroll_chain(IrModule& m, Cfg& g, const PassOptions& opts, const RerollChain& ch, PassStats* st);

} // namespace xlat::ir::reroll_detail
