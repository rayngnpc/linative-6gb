// Shared internal helpers and pass declarations for low_opt.cpp and low_opt_passes.cpp.
#pragma once

#include "low_opt.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xlat::ir::low_opt_detail {

inline bool is_hoisted_or_param_op(Op op) {
    return op == Op::Const32 || op == Op::Const64 || op == Op::ConstBool || op == Op::MaskConst || op == Op::Entry ||
           op == Op::MaskEntry || op == Op::Undef || op == Op::Param;
}

inline bool is_pure_low_op(Op op) {
    switch (op) {
    case Op::LowTuple:
    case Op::LowLdsInside:
    case Op::LowAddr48:
    case Op::LowAddrAdd:
    case Op::LowHeapBase:
    case Op::LowRootWord:
    case Op::LowDescExtent:
    case Op::LowDescDecode:
    case Op::LowDescFmt:
    case Op::LowFmtField:
    case Op::LowBufAddr:
    case Op::LowWitness:
    case Op::LowWitUse:
    case Op::LowImgClass:
        return true;
    default:
        return false;
    }
}

inline bool is_pure_scalar_op(const IrInst& ins) {
    if (ins.ty == Ty::Void || ins.ty == Ty::Mask)
        return false;
    switch (ins.op) {
    case Op::Const32:
    case Op::Const64:
    case Op::ConstBool:
    case Op::Copy:
    case Op::Extract:
    case Op::Addr48SignExt:
    case Op::Pack64:
    case Op::Lo32:
    case Op::Hi32:
    case Op::GetPc64:
    case Op::LNot:
    case Op::LAnd:
    case Op::LOr:
    case Op::LXor:
    case Op::Select:
    case Op::IAdd:
    case Op::ISub:
    case Op::IMul:
    case Op::IAnd:
    case Op::IOr:
    case Op::IXor:
    case Op::INot:
    case Op::IAndN2:
    case Op::IOrN2:
    case Op::IShl:
    case Op::ILShr:
    case Op::IAShr:
    case Op::ICmp:
    case Op::ICmp64:
    case Op::IBfeU:
    case Op::IBfeS:
    case Op::IMinU:
    case Op::IMaxU:
    case Op::IMinS:
    case Op::IMaxS:
        return true;
    default:
        return false;
    }
}

inline bool is_buf_mem_clobber(Op op) {
    switch (op) {
    case Op::LowMemStore:
    case Op::LowMemAtomic:
    case Op::LowBufStore:
    case Op::LowBufAtomic:
    case Op::LowSsboStore:
    case Op::LowSlotStore:
    case Op::LowFmtStoreFn:
    case Op::LowFmtStoreConst:
    case Op::LowTexelStore:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::Barrier:
    case Op::Call:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
        return true;
    default:
        return false;
    }
}

inline bool is_immutable_ro_native_load(const IrInst& ins) {
    switch (ins.op) {
    case Op::LowCodeLoad:
    case Op::LowCbvLoad:
        return true;
    case Op::LowSsboLoad:
        return (ins.imm & kLowSsboReadOnly) != 0 && (ins.flags & (IF_Glc | IF_Dlc)) == 0;
    case Op::LowSlotLoad:
        return (ins.imm & kLowSlotRw) == 0;
    default:
        return false;
    }
}

inline bool is_dce_removable(const IrModule& m, ValueId id, const IrInst& ins,
                             const std::vector<uint8_t>& cse_load_src) {
    if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask)
        return false;
    // Never remove structural Low ops (LowIf/LowElse/LowEndIf/LowMerge), LowAssume, LowDevAddr (fault ring),
    // or any mutable/un-replaced memory op. Immutable uniform/RO-native loads with zero users are safe to drop, as
    // are Tier-2 loads whose Extracts were all replaced by dominating identical loads (`cse_load_src`).
    if (is_pure_low_op(ins.op) || ins.op == Op::LowBlockLoad || ins.op == Op::Addr48SignExt ||
        is_immutable_ro_native_load(ins))
        return true;
    if (id < cse_load_src.size() && cse_load_src[id])
        return true;
    if (!is_pure_scalar_op(ins))
        return false;
    if (m.low_from && id < m.low_from->insts.size())
        return ins.op == Op::Extract;
    return true;
}

inline bool is_licm_op(const IrInst& ins) {
    if ((ins.flags & IF_Dead) || ins.ty == Ty::Void || ins.ty == Ty::Mask)
        return false;
    switch (ins.op) {
    case Op::LowRootWord:
    case Op::LowDescExtent:
    case Op::LowDescDecode:
    case Op::LowDescFmt:
    case Op::LowFmtField:
    case Op::LowHeapBase:
    case Op::Addr48SignExt:
    case Op::LowWitness:
    case Op::LowImgClass:
        return true;
    default:
        return false;
    }
}

inline bool cfg_dominates_checked(const Cfg& g, BlockId a, BlockId b) {
    if (a == b)
        return true;
    if (a < g.blocks.size() && b < g.blocks.size())
        return g.dominates(a, b);
    return true;
}

inline void compact_block_bodies(IrModule& m, const std::vector<BlockId>& order, bool is_main) {
    for (BlockId b : order) {
        if (b >= m.blocks.size() || (is_main && m.blocks[b].dead))
            continue;
        auto& body = m.blocks[b].body;
        body.erase(
            std::remove_if(body.begin(), body.end(), [&](ValueId id) { return (m.insts[id].flags & IF_Dead) != 0; }),
            body.end());
    }
}

void run_low_licm_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main, LowOptStats& st);
void run_low_dce_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, const OutlinedFn* outlined_fn,
                        const std::vector<uint8_t>& cse_load_src, LowOptStats& st);
bool run_low_cf_simplify_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, OutlinedFn* outlined_fn,
                                LowOptStats& st);
bool run_low_coalesce_region(IrModule& m, const std::vector<BlockId>& order, bool is_main, const LowOptOptions& opts,
                             LowOptStats& st);
void run_trim_buf_addr_outputs(IrModule& m, const std::vector<BlockId>& order, bool is_main, LowOptStats& st);
void run_low_sink_region(IrModule& m, const Cfg& g, const std::vector<BlockId>& order, bool is_main,
                         const OutlinedFn* outlined_fn, LowOptStats& st);

} // namespace xlat::ir::low_opt_detail
