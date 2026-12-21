// Internal shared declarations for the split pass_regions implementation (owner: ir-lds).
#pragma once

#include "pass_regions.h"

#include "lane_form.h"

#include <array>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::regions_detail {

constexpr uint32_t kNo = 0xffffffffu;

inline uint64_t mk_cbr(BlockId taken, BlockId fall) {
    return uint64_t(taken) | (uint64_t(fall) << 32);
}

// --- CFG facts (pass_regions_cfg.cpp) -----------------------------------------------------------------------------

// Rebuilds Cfg `g` (edges, RPO, preds, idom, back-edges, loops, merge flags) plus `m.rpo` and each live
// `IrBlock::preds` from `m.blocks`.
void refresh_cfg_and_ir(IrModule& m, Cfg& g);

// Cooper-Harvey-Kennedy immediate post-dominators over `nodes` with virtual exit `m.blocks.size()`.
// Any successor `s` of `u` where `!is_local_succ(u, s)` (or a block with no successors) exits to the virtual exit.
std::vector<uint32_t> compute_ipdom_subset(const IrModule& m, const std::vector<BlockId>& nodes,
                                           const std::function<bool(BlockId, BlockId)>& is_local_succ);

// Immediate post-dominators over all live blocks of `m`; virtual exit = `m.blocks.size()`.
std::vector<uint32_t> compute_ipdom(const IrModule& m);

// --- IR edit helpers (pass_regions_edit.cpp) ----------------------------------------------------------------------

bool is_hoisted_val(Op op);
bool is_pure_gu_slice_op(const IrInst& u);

BlockId new_block(IrModule& m);
ValueId emit_op(IrModule& m, BlockId b, Op op, Ty ty, std::array<ValueId, 4> a = {}, uint64_t imm = 0, uint32_t pc = 0);
ValueId emit_const(IrModule& m, Op op, Ty ty, uint64_t imm);
ValueId emit_const_bool(IrModule& m, bool v);
ValueId emit_zero(IrModule& m, Ty ty);
bool is_const_bool_val(const IrModule& m, ValueId v, bool& out);

ValueId emit_land(IrModule& m, BlockId b, ValueId a, ValueId c, uint32_t pc = 0);
ValueId emit_lor(IrModule& m, BlockId b, ValueId a, ValueId c, uint32_t pc = 0);
ValueId emit_lnot(IrModule& m, BlockId b, ValueId a, uint32_t pc = 0);
ValueId emit_select(IrModule& m, BlockId b, Ty ty, ValueId cond, ValueId t_val, ValueId f_val, uint32_t pc = 0);

void set_branch(IrModule& m, BlockId b, BlockId target, uint32_t pc);
void set_cbranch(IrModule& m, BlockId b, ValueId cond, BlockId taken, BlockId fall, uint32_t pc);

ValueId find_pre_base(const IrModule& m, const std::unordered_set<BlockId>& piece, ValueId v);
ValueId coerce_pre_base(IrModule& m, BlockId insert_blk, Ty need_ty, ValueId pre_v, uint32_t pc);
void replace_uses_outside(IrModule& m, const std::unordered_set<BlockId>& exclude_blks, ValueId old_v, ValueId new_v,
                          ValueId skip_inst = 0);
void replace_uses_outside_map(IrModule& m, const std::unordered_set<BlockId>& exclude_blks,
                              const std::unordered_map<ValueId, ValueId>& repl,
                              const std::unordered_set<ValueId>& skip_insts);
void replace_uses_everywhere(IrModule& m, ValueId old_v, ValueId new_v, ValueId skip_inst = 0);
void redirect_edges(IrModule& m, const std::unordered_set<BlockId>& from_set, BlockId old_tgt, BlockId new_tgt);
std::vector<ValueId> find_live_outs(const IrModule& m, const std::unordered_set<BlockId>& blks);

// Monotone over-approximate use-list active during Step 8 (`lower_subcfg` + exit Phi merges) so
// `find_live_outs` and `replace_uses_outside*` run in O(|piece| + |uses|) instead of scanning the full module.
struct UseIndex {
    std::vector<std::vector<ValueId>> users;
    void build(const IrModule& m);
    void add_use(ValueId v, ValueId user);
    void record_inst(const IrModule& m, ValueId id);
};
struct ScopedUseIndex {
    UseIndex idx;
    UseIndex* prev = nullptr;
    explicit ScopedUseIndex(const IrModule& m);
    ~ScopedUseIndex();
};
void use_index_add(ValueId v, ValueId user);
void use_index_record(const IrModule& m, ValueId id);

void wrap_skip_piece_impl(IrModule& m, BlockId guard_blk, ValueId pred, BlockId entry, BlockId exit_blk,
                          BlockId after_blk, const std::unordered_set<BlockId>& piece_blks, uint32_t pc,
                          std::unordered_map<ValueId, ValueId>& remapped, ValueId extra_live_out = 0);

// R6 empty-half skip pass (WorkgroupLockstep only): upgrades sync-free, exchange-free, mask-controlled GU skip arms
// to branch on a dedicated IF_HalfLocal MaskAny(M), and splits long straight-line mask-controlled spans inside GU
// blocks before/between/after rendezvous points. Returns true iff the IR was modified.
bool guard_empty_half_regions(IrModule& m, const Cfg& g, LaneForm& L, const std::vector<ValueId>& already_hl,
                              RegionStats& st);

bool is_body_seed(const IrModule& m, ValueId id, const std::unordered_set<ValueId>& seed_vals);
void predicate_lds_sync_op(IrModule& m, BlockId b, ValueId id, ValueId active);
void split_blocks_at_seeds(IrModule& m, std::unordered_set<BlockId>& region_blks,
                           const std::unordered_set<ValueId>& seed_vals, std::unordered_set<BlockId>& seed_blks,
                           std::unordered_map<BlockId, BlockId>& split_tail);

bool block_has_work(const IrModule& m, BlockId b);
ValueId resolve_val(const std::unordered_map<ValueId, ValueId>& remapped, ValueId v);

// --- Sub-CFG lowering (pass_regions_lower.cpp) --------------------------------------------------------------------

struct LowerResult {
    BlockId last_blk = kNo;
    std::unordered_map<BlockId, ValueId> edge_to_X; // orig_pred -> edge_active reaching X
    ValueId total_to_X = 0;                         // OR of all edges reaching X
    std::unordered_map<BlockId, std::vector<std::pair<BlockId, ValueId>>>
        loop_exits; // ext_target -> [(orig_pred, act)]
};

bool lower_subcfg(IrModule& m, const Cfg& g, const LaneForm& L, BlockId entry, BlockId exit_target,
                  const std::unordered_set<BlockId>& scope_blks, const std::unordered_set<BlockId>& body_seed_blks,
                  const std::unordered_set<BlockId>& ctrl_seed_blks, ValueId entry_active, BlockId prev_lin_blk,
                  RegionStats& st, LowerResult& res, std::unordered_map<ValueId, ValueId>& remapped,
                  const std::unordered_set<BlockId>* enclosing_loop_blks = nullptr);

} // namespace xlat::ir::regions_detail
