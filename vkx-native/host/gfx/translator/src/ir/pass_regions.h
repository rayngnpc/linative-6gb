// Lockstep region lowering pass (owner: ir-lds; design: native/areas/design/translator-regions.md).
//
// Lowers minimal single-entry, single-exit (SESE) regions [E, X) enclosing non-group-uniform cross-half exchanges
// or required workgroup barriers in Stage::compute and Stage::mesh using per-block predicates and skip guards
// (Moll & Hack 2018 partial linearization with console waves/halves in place of lanes).
//
// Invariants preserved:
//   - No new Op, IrInst field, IrBlock field, or WaveModeDecision field.
//   - Never changes CFG or IR instructions on programs that already translate without regions; per S-3, once half_form
//     is verified, clears stale conservative K-6 region markers from pass_lockstep (while spv_wave's group-uniform
//     checks remain active).
//   - Refreshes Cfg, m.rpo, and IrBlock::preds and re-runs pass_uniformity so all safety facts are re-derived.
//   - Refuses unsupported shapes by name in m.pass_refusal (never silently emits UB).
#pragma once

#include "ir.h"
#include "pass.h"

#include <cstdint>
#include <string>

namespace xlat::ir {

struct RegionStats {
    uint32_t regions_lowered = 0;
    uint32_t loops_lowered = 0;
    uint32_t skip_pieces = 0;
    uint32_t seeds_lowered = 0;
    uint32_t unified_returns = 0;
    uint32_t gu_slices_hoisted = 0;
    uint32_t half_guards_added = 0;
    uint32_t half_spans_split = 0;
    std::string refusal;
};

// Runs lockstep region lowering on `m` (updates `g`, `m.rpo`, `preds`, and re-runs `pass_uniformity`).
// Returns false only when a hard refusal is recorded in `m.pass_refusal`.
bool pass_regions(IrModule& m, Cfg& g, const PassOptions& opts, RegionStats* st = nullptr);

// Per-wave host workgroups (Input::enable_wave_groups, default ON; pass_regions records it in IrModule::wave_groups
// before it forms any region): how many host workgroups run one console group of a wave64 program on 32-lane subgroups,
// one console wave (two subgroups) each, or 1 to keep the console group whole. A cross-half exchange is a workgroup
// barrier, so a whole group of N waves makes every exchange wait for all 2N subgroups; N workgroups wait for the two
// halves of one wave. Sound only when nothing the program does joins its waves: no group-shared memory, no group
// barrier, group vote or message, and no loop that may wait on another wave's write (a returning atomic or a coherent
// load in a loop: D3D12 gives waves of a group no forward progress guarantee outside a group barrier, so a wait between
// them reads coherent memory or an atomic). The host workgroup is then one console wave (half_form.h
// is_single_wave_compute): a wave-uniform branch is group-uniform, so pass_regions linearizes none around an exchange
// (no select merges keeping both arms' values live). The convergent compute shell rebuilds the console's group id and
// linear thread index from the host workgroup id (`Description::wave_groups`; the layer launches that many workgroups
// per console group).
uint32_t wave_groups_of(const IrModule& ir, uint32_t subgroup_size);

} // namespace xlat::ir
