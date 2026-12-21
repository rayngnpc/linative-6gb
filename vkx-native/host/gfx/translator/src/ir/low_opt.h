// Step 3 opt-in Low-IR optimizer (`Input::low_opt`, tools: `XLAT_LOW_OPT=1`):
// runs after `lower_to_low()` and before `verify_ir()` / `spv_serialize()`.
//
// Passes (each strictly respecting CFG dominance, loop boundaries, memory effects, and
// `LowIf`/`LowElse`/`LowEndIf`/`LowMerge` arm scoping):
//   1. `low_cf`:   constant-condition `LowIf` folding, identical-arm `LowMerge(x, x)` folding, and dead
//                  side-effect-free `LowIf..LowEndIf` elimination.
//   2. `low_cse`:  arm-aware dominator-tree CSE / GVN + algebraic address & post-lowering scalar folding over:
//                    - pure Low ops (`LowRootWord`, `LowDescExtent`, `LowDescDecode`, `LowDescFmt`, `LowFmtField`,
//                      `Addr48SignExt`, `LowAddr48`, `LowHeapBase`, `LowAddrAdd`, `LowRangeFind`, `LowWitness`,
//                      `LowWitUse`, `LowBufAddr`, `LowLdsInside`, `LowTuple`, `LowImgClass`) and post-lowering pure
//                      non-Mask scalar/ALU ops;
//                    - loop-region-bounded `LowBlockLoad` / `LowRootWord` unification;
//                    - dominated `LowDevAddr` deduplication;
//                    - pressure-bounded immutable resource/sampler heap `LowMemLoad` CSE;
//                    - immutable native load CSE: `LowCodeLoad`, `LowCbvLoad`, `LowSsboLoad(kLowSsboReadOnly)`,
//                      `LowSlotLoad(!kLowSlotRw)`;
//                    - write-free non-coherent buffer/formatted load CSE: pressure-bounded `LowGuardedLoad`,
//                      `LowLimitLoad`, `LowBufLoad`, `LowMemLoad(kLowMemInPlace)`, `LowBufLoadFmt`,
//                      `LowFmtLoadConst`, `LowFmtLoadFn` (invalidated by any store/atomic/barrier/call).
//   3. `low_licm`: conservative loop-invariant hoisting of strictly pure, zero-side-effect descriptor/base ops out of
//                  natural loops to dedicated preheaders (opt-in via `LowOptOptions::licm`).
//   4. `low_coal`: same-block, same-arm, clobber-free `LowBufLoad` (+ `LowBufAddr`) coalescing for 4x1->4 scalar runs
//                  and branchless direct aligned runs, eliminating redundant address math, slow-path branches, and
//                  scalar `LDG.E` loads without hoisting across intervening branching loads.
//   5. `low_dce`:  iterative backward dead-code elimination of pure Low/scalar ops and dead immutable/CSE-replaced
//                  loads (never removing `LowIf`/`LowElse`/`LowEndIf`/`LowMerge`, `LowAssume`, `LowDevAddr`, or any
//                  side-effecting / un-replaced memory op), followed by unused `LowBufAddr` rem/ok output trimming.
#pragma once

#include "ir.h"

#include "../cfg.h"

#include <cstdint>

namespace xlat::ir {

struct LowOptOptions {
    bool cse = true;
    bool dce = true;
    bool licm = false;
    // Round 2 Low-IR sub-passes (each individually toggleable for A/B measurement & unit testing):
    bool simplify_addr = true;       // LowAddrAdd / LowAddr48 algebraic folding
    bool cse_block_load_loop = true; // Loop-region-bounded cross-block LowBlockLoad CSE (never crosses loops)
    uint32_t block_load_rpo_span =
        8;                      // Optional RPO block-span cap for cross-block LowBlockLoad CSE (0 = uncapped in region)
    bool cse_heap_loads = true; // Immutable LowMemLoad from LowHeapBase (resource/sampler descriptor heap)
    uint32_t heap_load_rpo_span = 8; // RPO block-span cap for cross-block heap descriptor load CSE (0 = uncapped)
    uint32_t max_xblk_heap_words =
        4;                         // Max tuple width (dwords) for cross-block heap descriptor load CSE (0 = uncapped)
    bool cse_ro_native = true;     // Immutable LowCbvLoad, LowSsboLoad(kLowSsboReadOnly), LowSlotLoad(!rw), LowCodeLoad
    bool cse_ro_buf_loads = true;  // Write-free non-coherent LowLimitLoad / LowBufLoad / LowMemLoad(InPlace)
    bool cse_guarded_loads = true; // Write-free LowGuardedLoad per-word CSE
    uint32_t guarded_load_rpo_span = 8;  // RPO block-span cap for cross-block LowGuardedLoad CSE (0 = same-block only)
    uint32_t max_xblk_guarded_words = 4; // Max tuple width (dwords) for cross-block LowGuardedLoad CSE
    bool cse_loads_cross_loop =
        false;                  // Allow immutable load CSE across loop boundaries (default: same loop region only)
    uint32_t load_rpo_span = 0; // Optional RPO block-span cap for cross-block load CSE (0 = uncapped in region)
    uint32_t max_xblk_load_words = 8; // Max tuple width (dwords) for cross-block write-free buf load CSE (0 = uncapped)
    uint32_t max_xblk_native_words =
        4; // Max tuple width (dwords) for cross-block immutable native load CSE (0 = uncapped)
    // Round 3 Low-IR sub-passes (each individually toggleable for A/B measurement & unit testing):
    bool coalesce_buf_loads = true;    // Same-block 4x1->4 (or direct aligned) LowBufLoad + LowBufAddr widening
    uint32_t coalesce_max_dist = 0;    // Optional max instruction distance between coalesced loads (0 = uncapped)
    bool cse_fmt_loads = true;         // Write-free non-coherent LowBufLoadFmt / LowFmtLoadConst / LowFmtLoadFn CSE
    bool simplify_low_cf = true;       // Constant-cond LowIf, identical LowMerge(x,x), dead side-effect-free LowIf
    bool simplify_post_scalar = true;  // Post-lowering scalar algebraic identities (LAnd/LOr/LNot/Select/IAdd/IAnd/IOr)
    bool trim_buf_addr_outputs = true; // Clear unused LowBufAddr rem/ok bits after CSE/coalescing
};

struct LowOptStats {
    uint32_t cse_merged = 0;
    uint32_t cse_root_word = 0;
    uint32_t cse_block_load = 0;
    uint32_t cse_desc_extent = 0;
    uint32_t cse_desc_decode = 0;
    uint32_t cse_desc_fmt = 0;
    uint32_t cse_fmt_field = 0;
    uint32_t cse_addr48 = 0;
    uint32_t cse_heap_base = 0;
    uint32_t cse_addr_add = 0;
    uint32_t cse_witness = 0;
    uint32_t cse_wit_use = 0;
    uint32_t cse_buf_addr = 0;
    uint32_t cse_lds_inside = 0;
    uint32_t cse_img_class = 0;
    uint32_t cse_tuple = 0;
    uint32_t cse_extract = 0;
    uint32_t cse_scalar = 0;
    uint32_t cse_heap_load = 0;
    uint32_t cse_cbv_load = 0;
    uint32_t cse_ssbo_load = 0;
    uint32_t cse_guarded_load = 0;
    uint32_t cse_limit_load = 0;
    uint32_t cse_buf_load = 0;
    uint32_t cse_fmt_load = 0;
    uint32_t addr_folded = 0;
    uint32_t scalar_folded = 0;
    uint32_t cf_simplified = 0;
    uint32_t buf_loads_coalesced = 0;
    uint32_t buf_addr_trimmed = 0;
    uint32_t lds_loads_sunk = 0;
    uint32_t xblk_sunk = 0;
    uint32_t intra_sunk = 0;
    uint32_t dce_removed = 0;
    uint32_t licm_hoisted = 0;
};

void run_low_opt(IrModule& m, const Cfg& g, const LowOptOptions& opts = {}, LowOptStats* stats = nullptr);

} // namespace xlat::ir
