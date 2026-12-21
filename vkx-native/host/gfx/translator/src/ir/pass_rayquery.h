#pragma once

// Native ray-query region recognition & rewrite pass (Op::BvhIntersect loop -> Op::RayQuery).
// Runs only when PassOptions::native_ray_query is enabled (or explicitly selected in pass_filter).
// Strictly conservative: every region is rewritten only after proving single-entry/single-exit loop
// structure, purity (no external stores, no alpha-test image/buffer candidate loads, no unmodeled
// cross-lane ops), exact ray live-ins (TLAS VA, origin, dir, tmin=0, tmax, instance mask, ray flags),
// and exact escaping live-out semantics. Unproven regions are kept translated verbatim.

#include "pass.h"

#include <cstdint>
#include <string>
#include <vector>

namespace xlat::ir {

enum class RayQueryMode : uint8_t {
    None = 0,
    Plain,
    Full,
    Cand,
    LeakPlugMinT,
    PairedPlain,
    PairedCand,
    NestedBvh32,
    NestedBvh32Cand,
};

enum class RayQueryRejectReason : uint8_t {
    Ok = 0,
    Bvh32NotBvh64,
    UnexpectedBvh64Operands,
    NotInNaturalLoop,
    NonSimpleHeaderPreds,
    MultipleLoopEntries,
    MultipleLoopExits,
    ExternalStoreInLoop,
    BarrierOrIoInLoop,
    CrossLaneOpInLoop,
    NonSwapLdsAtomicInLoop,
    MultipleGlobalLoad4InLoop,
    MultipleBvhInLoop,
    NoInstanceGlobalLoad4,
    NoHeaderExecPhi,
    MissingRayHeaderPhis,
    MissingBvhBasePhi,
    UnrecognizedTlasBaseExpr,
    NoPreheaderTlasRootLoad,
    UnrecognizedInstanceMask,
    UnrecognizedCullFactor,
    UnmatchedTriOrCandRegion,
    HitPhiNotZeroInit,
    HitNodeBitsObservedOutsideLoop,
    UnprovenEscapingLiveOut,
};

const char* rayquery_mode_name(RayQueryMode mode) noexcept;
const char* rayquery_reject_name(RayQueryRejectReason reason) noexcept;

struct RayQuerySiteAudit {
    ValueId bvh_inst = 0;
    BlockId header = 0;
    bool rewritten = false;
    RayQueryMode mode = RayQueryMode::None;
    RayQueryRejectReason reject_reason = RayQueryRejectReason::Ok;
    uint32_t ray_flags = 0;
    uint32_t cull_mask = 0; // 0 if dynamic SSA mask
    bool dynamic_mask = false;
    std::string reason; // mode name if rewritten, else diagnostic detail
};

// Rewrites proven bvh64 traversal loops into Op::RayQuery. Returns true if the IR/CFG changed.
bool pass_rayquery(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr,
                   std::vector<RayQuerySiteAudit>* audit = nullptr);

} // namespace xlat::ir
