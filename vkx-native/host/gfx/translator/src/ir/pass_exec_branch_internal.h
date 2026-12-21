// Private shared helpers and phase declarations for pass_exec_branch
// (pass_exec_branch.cpp, pass_exec_branch_analysis.cpp, pass_exec_branch_fuse.cpp, pass_exec_branch_loops.cpp).
#pragma once

#include "pass_exec_rbw_internal.h"
#include "pass_regions_internal.h"

#include <cstdint>
#include <vector>

namespace xlat::ir::exec_branch_detail {

inline bool is_exec_branch_wqm_or_deriv(const IrInst& u) {
    if (u.op == Op::MaskWqm || u.op == Op::InterpP1 || u.op == Op::InterpP2 || u.op == Op::InterpMov ||
        u.op == Op::InterpP1llF16 || u.op == Op::InterpP2F16 || u.op == Op::InterpAttr)
        return true;
    if (u.op == Op::ImgSample) {
        const ImgSampleKind k = ImgSampleKind(u.sub);
        return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
               k == ImgSampleKind::GetLod;
    }
    return false;
}

inline bool is_exec_branch_lds_op(Op op) {
    return op == Op::LdsRead || op == Op::LdsWrite || op == Op::LdsAtomic;
}

inline bool is_exec_branch_hard_barrier_op(const IrInst& u) {
    if (u.flags & (IF_LdsSyncWorkgroup | IF_LdsSyncSubgroup))
        return true;
    switch (u.op) {
    case Op::Barrier:
    case Op::SendMsg:
    case Op::SetRegMode:
    case Op::MovRelRead:
    case Op::MovRelWrite:
    case Op::Call:
    case Op::VertexFetch:
        return true;
    default:
        return false;
    }
}

inline bool is_exec_branch_mem_op(Op op) {
    switch (op) {
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::UboLoad:
    case Op::BufLoad:
    case Op::BufStore:
    case Op::BufLoadFmt:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalLoad:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
    case Op::BvhIntersect:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
    case Op::Export:
        return true;
    default:
        return false;
    }
}

inline bool is_exec_branch_dead_mask_op(Op op) {
    switch (op) {
    case Op::MaskAny:
    case Op::MaskFromLane:
    case Op::MaskAnd:
    case Op::MaskAndN2:
    case Op::MaskOr:
    case Op::MaskXor:
    case Op::MaskNot:
    case Op::MaskSelect:
    case Op::MaskLaneBit:
    case Op::LNot:
        return true;
    default:
        return false;
    }
}

struct ExecBranchCand {
    BlockId br_blk = 0;
    BlockId active = 0;
    BlockId skip = 0;
    ValueId cnd_id = 0;
    ValueId lnot_id = 0;
    ValueId mask_id = 0;
    bool inv = false;
    bool alu_only = false;
    uint32_t alu_insts = 0;
    uint32_t ls_count = 0;
    std::vector<BlockId> arm;
    std::vector<ValueId> demand_masked_phis;
};

// Predicate implication, lifted-edge masking, and SESE diamond candidate analysis (pass_exec_branch_analysis.cpp).
bool b1_imp_mask_local(const IrModule& m, const Cfg& g, ValueId b, ValueId mask_id, bool ext = false);
bool mask_imp_b1_local(const IrModule& m, const Cfg& g, ValueId mask_id, ValueId b, bool ext = false);
bool block_masked_by_lifted_local(const IrModule& m, const Cfg& g, BlockId x, ValueId mask_id,
                                  const std::vector<uint8_t>& in_arm, bool ext = false);
bool edge_masked_by_lifted_local(const IrModule& m, const Cfg& g, BlockId from, BlockId to, ValueId mask_id,
                                 const std::vector<uint8_t>& in_arm, bool ext = false);
bool agrees_off_mask_local(const IrModule& m, const Cfg& g, ValueId v_arm, ValueId v_skip, ValueId mask_id,
                           const std::vector<uint8_t>& in_arm, bool ext = false);
void analyze_exec_branch_candidates(const IrModule& m, const Cfg& g, ExecBranchCensus& cen,
                                    std::vector<ExecBranchCand>* out_cands, uint32_t want_mode,
                                    const std::vector<uint8_t>* half_local_mask = nullptr,
                                    const std::vector<uint8_t>* in_lockstep_region = nullptr,
                                    const std::vector<uint8_t>* skip_blocks = nullptr, bool ext_b1_pred = false,
                                    const exec_rbw_detail::ExecBwdDemand* bwd_demand = nullptr,
                                    const std::vector<uint8_t>* lockstep_loop_blocks = nullptr);
bool lane_active_implies_eb(const IrModule& m, const Cfg& g, ValueId cond_b1, ValueId mask_id, ValueId eb,
                            bool ext = false);

// Pure-ALU MaskAny chain fusion and disjoint lifted diamond fusion (pass_exec_branch_fuse.cpp).
bool fuse_pure_alu_mask_any_chains(IrModule& m, Cfg& g, const std::vector<uint8_t>* in_lockstep_region,
                                   bool ext_b1_pred);
bool fuse_disjoint_exec_diamonds(IrModule& m, Cfg& g, PassStats* st, bool opt_neg = false);

// Pure single-exit per-lane EXEC-narrowing natural loop lifting (pass_exec_branch_loops.cpp).
bool lift_pure_exec_loops(IrModule& m, const Cfg& g, PassStats* st, bool b1_opt,
                          const std::vector<uint8_t>* in_lockstep_region);

} // namespace xlat::ir::exec_branch_detail
