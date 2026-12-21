// Internal shared helpers between pass_exec_rbw, pass_exec_demand, pass_exec_retype, pass_exec_cascade, and
// pass_exec_branch.
#pragma once

#include "ir_pred.h"
#include "pass.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

using pred::b1_disjoint;
using pred::is_predicated_effect_or_mem_op;
using pred::op_exec_b1;
using pred::peel_b1_not;
using pred::set_op_exec_b1;
using pred::strip_copy;

bool is_pure_op(Op op);
bool is_hoisted_op(Op op);
bool is_cross_lane_op(const IrInst& ins);
bool is_sensitive_sink(Op op);
bool mask_implies(const IrModule& m, ValueId sub, ValueId sup);
bool pred_implies(const IrModule& m, ValueId eb2, ValueId eb);
bool mask_bit_implies_pred(const IrModule& m, ValueId mask, ValueId eb);
ValueId try_widen_or(const IrModule& m, ValueId a, ValueId b, bool& widened_to_true);
ValueId edge_zero_mask(const IrModule& m, BlockId pred, BlockId succ);
ValueId try_widen_with_zero_mask(const IrModule& m, ValueId v, ValueId zero_mask, bool& widened_to_true);
void apply_replacements(IrModule& m, const std::vector<ValueId>& rep);
std::vector<uint8_t> compute_live_insts(const IrModule& m);
void build_use_lists(const IrModule& m, std::vector<std::vector<ValueId>>& users, std::vector<uint8_t>& escapes_shell,
                     const std::vector<uint8_t>* live_inst = nullptr);
bool val_dom_block(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& pos, ValueId v, BlockId b,
                   bool strict_in_same_block = false);
bool val_dom_inst(const IrModule& m, const Cfg& g, const std::vector<uint32_t>& pos, ValueId def, ValueId use);
ValueId materialize_lane_bit(IrModule& m, BlockId ins_blk, ValueId mask_id, std::vector<ValueId>& emitted,
                             int depth = 0, bool opt_absorb = false);
bool simplify_bitcasts(IrModule& m);

bool is_known_true_in_block(const IrModule& m, const std::vector<std::vector<ValueId>>& known_true, BlockId b,
                            ValueId v);
bool mask_known_nonzero_in_block(const IrModule& m, const std::vector<std::vector<ValueId>>& known_true, BlockId b,
                                 ValueId mask);

bool collapse_const_exec_cascades(IrModule& m, const Cfg& g);
bool cse_b1_and_masks(IrModule& m, const Cfg& g);
bool collapse_subsumed_lane_selects(IrModule& m, const Cfg& g, PassStats* st);
bool fold_dominated_mask_any(IrModule& m, const Cfg& g);
struct ExecBwdDemand {
    std::vector<uint8_t> dk; // 0 = D_Dead, 1 = D_Pred, 2 = D_All
    std::vector<ValueId> dp; // predicate ValueId when dk == 1
};

bool run_exec_rbw_bwd_demand(IrModule& m, const Cfg& g, PassStats* st, bool protect_lockstep, bool has_lane_select,
                             bool has_phi, const std::vector<uint32_t>& inst_pos,
                             const std::vector<std::vector<ValueId>>& known_true,
                             const std::vector<std::vector<ValueId>>& merge_mask_any,
                             bool exec_sload_lor_demand = false, bool diet_opt = false,
                             ExecBwdDemand* out_demand = nullptr);
void retype_float_clusters_and_cse_bitcasts(IrModule& m, const Cfg& g, std::vector<std::vector<ValueId>>& users,
                                            std::vector<uint8_t>& escapes_shell);
void exec_rbw_impl(IrModule& m, const Cfg& g, PassStats* st, bool protect_lockstep, bool exec_sload_lor_demand = false,
                   bool diet_opt = false, ExecBwdDemand* query_only = nullptr);

} // namespace xlat::ir::exec_rbw_detail
