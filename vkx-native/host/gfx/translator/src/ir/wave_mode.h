// ===================================================================================================================
// Per-stage WaveMode selection contract.
//
// File & function ownership (each stage's rule lives in its owner's file so agents never edit the same .cpp):
//   - wave_mode_vertex.cpp  -> choose_wave_mode_vertex()       (e-int: Stage::vertex, export_vertex, geometry)
//   - wave_mode_pixel.cpp   -> choose_wave_mode_pixel()        (e-image: Stage::pixel, paired with pass_quad)
//   - wave_mode_compute.cpp -> choose_wave_mode_compute()      (ir-lds: Stage::compute, paired with pass_lds)
//   - wave_mode_mesh.cpp    -> choose_wave_mode_mesh()         (e-mesh: Stage::mesh)
//   - wave_mode.cpp         -> dispatcher, default/test-shell rules, and shared helpers below (IR Lead / Neon)
//
// Contract guarantees:
//   1. Return value (`WaveModeDecision`):
//      - `ok == true`: `mode` is sound for the stage and `opts.target_subgroup_size`; `required_passes` lists any
//        `PassBit`s the stage rule relied on (the caller / shell verifies `(ir.passes_run & required_passes) ==
//        required_passes` or refuses by name).
//      - `ok == false`: the stage rule refuses the program by name (`refusal_reason`, `refusal_detail`), e.g. when a
//        stage requires a check pass that has not run or rejects an unsupported wave construct.
//      - The stage's rule (`choose_wave_mode_<stage>`) is the sole WaveMode decision point; `pass_lockstep` records
//        facts (`IF_PerLane`, `IF_HalfLocal`, `regions[]`, `lockstep_*`) and never sets `ir.wave_mode` or refuses
//        (see `pass.h` invariant 5). If any pass recorded `ir.pass_refusal`, `choose_wave_mode` returns that refusal.
//      - `half_local`: optional list of `ValueId`s the stage rule has proven need NO cross-half `v_xchg` exchange.
//        The writer (`spv_wave.cpp`) honours it in `WorkgroupLockstep` and when compute selects
//        `SubgroupConvergent` for two 32-lane subgroups of a console wave64:
//          * `Op::MaskFromLane`: emits an intra-32-lane `OpGroupNonUniformBallot` replicated into both 32-bit halves
//            (`w0 | (w0 << 32)`). Proof obligation: no consumer (transitively through pure Mask ops and Phis) may
//            observe bits from the opposite 32-lane half (valid: `MaskLaneBit`, `half_local`/`IF_HalfLocal` `MaskAny`,
//            and own-half `Dpp16`/`Dpp8`/`PermLaneX16`/`DsSwizzle`/`DsBpermute`; NOT `MaskLo`/`MaskHi`/`MaskPopCount`/
//            `MaskFirstOne`/`MaskEq`/`MaskNe`/full `MaskAny`/`shell_returns`, or full `ReadFirstLane`).
//          * `Op::ReadFirstLane` / `Op::ReadLane`: emits an intra-32-lane `OpGroupNonUniformShuffle` from this half's
//            lowest active lane (or lane 0 of this half when `exec_half == 0`, or `lane & 31`). Proof obligation: the
//            value read from this half agrees with the console wave's read for every consumer (e.g. wave-uniform
//            source, or active lanes / consumers confined to this half).
//          * `Op::MaskAny`: emits an intra-32-lane `OpGroupNonUniformAny(ScopeSubgroup, mask_lane_bit(M))`. Proof
//            obligation (K-3): splitting halves across the branch must preserve side effects and escaping Phis on
//            inactive lanes, the arm MUST contain NO `Op::Barrier`, `IF_LdsSync*`, or non-`half_local` cross-half
//            exchange op (otherwise one half reaches a Workgroup barrier the other half skips), and the stage rule
//            MUST NOT rely on `IrBlock::group_uniform` inside the half-split arm (it is falsified by the split).
//      - `own_lane`: optional list of `ValueId`s the stage rule has proven equal their own operand in
//        `WaveMode::Independent` (e.g. a min/max wave-reduction chain whose result in a wave of one is the lane's own
//        value, q77). The writer (`spv_wave.cpp`) honours it ONLY in `WaveMode::Independent` for:
//          * `Op::Dpp8` / `Op::ReadLane`: emits `args[0]` directly.
//          * `Op::PermLaneX16`: emits `args[1]` (`src0`) directly.
//          * `Op::Dpp16`: emits the tuple `(args[0], true)` (own operand with the write made).
//   2. Shared helpers declared below (implemented in wave_mode.cpp; stage owners MUST call these rather than copy):
//      - `compute_live_values(ir)`: exact backward liveness from side effects, terminators, and `shell_returns`
//        without mutating `IrModule`. Dead pure ops (e.g. unused `MaskLo`/`MaskHi`) are ignored on the default path.
//      - `compute_body_used_values(ir)`: values referenced by non-dead `phis`, `body`, or `term` (excluding
//        `shell_returns`-only writebacks).
//      - `choose_wave_mode_default(ir, opts)`: general conservative fallback (SubgroupConvergent for
//      w32/sg64/non-cs/ms;
//        WorkgroupLockstep for w64 on sg<64 in cs/ms). Never assumes stage-specific uniformity or quad facts.
//      - `choose_wave_mode_compute_test(ir, opts)`: compute test shell (`ir.compute_shell == true`).
//      - `choose_wave_mode(ir, opts)`: top-level stage dispatcher.
// ===================================================================================================================
#pragma once

#include "spv_emit.h"

#include <string>
#include <vector>

namespace xlat::ir {

struct WaveModeDecision {
    WaveMode mode = WaveMode::Independent;
    bool ok = true;
    Reason refusal_reason = Reason::none;
    std::string refusal_detail;
    uint32_t required_passes = 0;     // PassBit mask relied on by this stage decision
    uint32_t subgroup_early_outs = 0; // count of per-half wave votes/reductions (triggers 32-lane half-wave ref)
    std::vector<ValueId> half_local;  // stage-rule-proven own-half ops (zero v_xchg in WorkgroupLockstep; see header)
    std::vector<ValueId> zero_xchg;   // half_form-proven zero-xchg mask queries & R-6 ReadLane (no v_xchg emitted)
    std::vector<ValueId> own_lane;    // stage-rule-proven cross-lane reads whose value in Independent is own operand
    std::vector<ValueId> own_lane_votes; // vertex: branches taken on the invocation's own bit (a wave of one; e-mesh)
};

// --- Shared helpers implemented in wave_mode.cpp (call these from wave_mode_*.cpp; do not copy) ---

// Pure backward-liveness helper (live[v] == 1 iff ValueId v reaches a side effect, terminator, or — when
// include_shell_returns is true — shell_returns).
std::vector<uint8_t> compute_live_values(const IrModule& ir, bool include_shell_returns = true);

// Marks ValueIds referenced by any non-dead Phi, body instruction, or terminator (excludes shell_returns-only uses).
std::vector<uint8_t> compute_body_used_values(const IrModule& ir);

// General conservative fallback (owned by IR Lead / Neon).
WaveModeDecision choose_wave_mode_default(const IrModule& ir, const EmitOptions& opts);

// Compute test shell chooser (`ir.compute_shell == true`, owned by IR Lead / Neon).
WaveModeDecision choose_wave_mode_compute_test(const IrModule& ir, const EmitOptions& opts);

// --- Per-stage choosers (each owned by its stage's shell owner in wave_mode_<stage>.cpp) ---
WaveModeDecision choose_wave_mode_vertex(const IrModule& ir, const EmitOptions& opts); // e-int (wave_mode_vertex.cpp)
WaveModeDecision choose_wave_mode_pixel(const IrModule& ir, const EmitOptions& opts);  // e-image (wave_mode_pixel.cpp)
WaveModeDecision choose_wave_mode_compute(const IrModule& ir,
                                          const EmitOptions& opts);                  // ir-lds (wave_mode_compute.cpp)
WaveModeDecision choose_wave_mode_mesh(const IrModule& ir, const EmitOptions& opts); // e-mesh (wave_mode_mesh.cpp)

// Top-level dispatcher: selects the stage's chooser (or compute_test when ir.compute_shell is true).
WaveModeDecision choose_wave_mode(const IrModule& ir, const EmitOptions& opts);

} // namespace xlat::ir
