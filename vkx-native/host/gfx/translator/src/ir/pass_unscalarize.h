// General AMD wave/quad un-scalarizer pass (Rule 4b: zero program IDs, purely structural IR proofs).
//
// Three composable, sound sub-passes:
//   1. Active-lane-uniform collapse (all stages):
//      - Collapses `ReadFirstLane(v, exec)` -> `u` whenever `exec` is proven non-empty at the site and `v` evaluates
//        (through Copy/Bitcast/LaneSelect/pure ALU/loop-carrier Phi) to a wave-uniform value `u` on active lanes.
//      - Collapses `MaskAny(M)` -> `c_W` whenever `M <= E` for a known-non-empty mask `E` (with zero outside bits in
//        pixel quad model) and the per-lane bit of `M` evaluates to a wave-uniform boolean `c_W` on active lanes of
//        `E`.
//   2. Pixel quad-uniform idempotent reduction elimination (`!compute_shell && Stage::pixel`):
//      - Proves `floor(FragCoord.xy * 2^-k)` (k >= 1) and `uint(FragCoord.xy) >> k` (k >= 1) are 2x2 quad-uniform,
//        propagating through pure ALU and read-only loads.
//      - Eliminates idempotent DPP/PermLaneX16/DsSwizzle/ReadLane wave reductions (`IOr`, `IAnd`, `IMinU`, `IMaxU`,
//        `IMinS`, `IMaxS`) of active-lane quad-uniform values when either unconditionally quad-uniform or enclosed in
//        a Case-1 `IF_PerLane`-sound diamond arm (no implicit-LOD samples, no side effects, no other cross-lane ops).
//   3. General wave/quad OR-reduction + bit-walk loop un-scalarization (all stages):
//      - Un-scalarizes `wave_or(my_mask)` -> `select(exec_b1, my_mask, 0)` (or simplifies an already-per-lane
//        `rem = my_mask` bit-walk) when a zero-guarded bit-walk loop (`iff1` + `1 << bit` + `rem ^= bit`) guards its
//        body with `(my_mask & bit) != 0`, folding the now-invariant bit check and skip edge to constant `true`,
//        provided the loop body has zero implicit-LOD samples, zero side effects, and zero cross-lane ops.
#pragma once

#include "pass.h"

namespace xlat::ir {

// Returns true if the IR was modified (caller refreshes masks/exec/uniformity/fold/CFG).
bool pass_unscalarize(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

} // namespace xlat::ir
