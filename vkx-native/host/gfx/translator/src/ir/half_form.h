// The two-halves form (owner: ir-lds): a wave64 on 32-lane subgroups as two halves (WaveMode::WorkgroupLockstep), on
// the one-lane form's results (lane_form.h).
#pragma once

#include "lane_form.h"

#include <string>
#include <vector>

namespace xlat::ir {

// Shared predicates for the two-halves form (used by half_form, half_form_unshown, pass_regions, and compute's C9).
// Rule C3 / C7b: in a single-wave compute workgroup (group_size <= wave, or each console wave its own host workgroup
// per IrModule::wave_groups, outside compute_shell), the workgroup IS the single console wave, so every wave-uniform
// branch is group-uniform; halves can diverge only on branches whose condition is not wave-uniform (C_V or
// IF_HalfLocal MaskAny, tracked in LaneForm::non_wu).
inline bool is_single_wave_compute(const IrModule& ir) {
    if (ir.stage != Stage::compute || ir.compute_shell || ir.wave == 0)
        return false;
    if (ir.wave_groups > 1)
        return true;
    const uint64_t g3 = uint64_t(ir.group[0]) * ir.group[1] * ir.group[2];
    return g3 > 0 && g3 <= uint64_t(ir.wave);
}
inline bool is_one_wave_group(const IrModule& ir) {
    return ir.compute_shell || is_single_wave_compute(ir);
}
inline bool half_apart(const LaneForm& L, BlockId b) {
    if (is_single_wave_compute(L.ir))
        return b < L.non_wu.size() && L.non_wu[b] != 0;
    return L.non_gu[b] || ((L.ir.passes_run & Pass_Uniformity) && !L.ir.blocks[b].group_uniform);
}
// Greatest fixed point over the mask graph: ok[v] == 1 iff no transitive consumer of mask `v` (nor `ir.shell_returns`)
// observes bits from the other 32-lane half. Linear and order-independent.
std::vector<uint8_t> compute_own_bits(LaneForm& L, const std::vector<uint8_t>& local,
                                      const std::vector<uint8_t>* r6_popcnt = nullptr);
inline bool is_intra_half_op(Op op) {
    return op == Op::Dpp16 || op == Op::Dpp8 || op == Op::PermLaneX16 || op == Op::DsSwizzle || op == Op::DsBpermute;
}
inline bool is_mask_query_op(Op op) {
    return op == Op::MaskLo || op == Op::MaskHi || op == Op::MaskPopCount || op == Op::MaskFirstOne ||
           op == Op::MaskEq || op == Op::MaskNe || op == Op::MaskWqm;
}

// The wave-wide form on 32-lane subgroups (WaveMode::WorkgroupLockstep, a wave64 as two halves). An exchange between
// the halves waits at a workgroup barrier, so it may sit only in flow the whole group takes (outside non_gu). Elsewhere
// each half decides for its own lanes, which is exact wherever the one-lane proof shows a lane's decision exact (a half
// is a set of lanes): there every operation that would exchange is listed half-local (wave_mode.h's obligations):
// - "any lane on" whose decision is shown: a branch's, lane-dependent and shown or present-uniform, or of a mask the
//   same in every lane; the arms it splits hold no barrier and no shared-memory sync the halves would reach apart;
// - a first-lane read the one-lane proof shows (its source the same in every lane, or in every lane of its exec, the
//   lanes present within that exec);
// - a ballot whose every reader takes only a lane's own bit, or is a half-local "any lane on" or first-lane read
//   (through the mask algebra and Phis).
// Anything else there that exchanges, and any decision not shown there, is named (empty: the form is shown).
// When non-null, `*subgroup_early_outs` receives the count of R-6 per-half wave votes and associative idempotent
// reductions relied on (0 when the translation is exact for 64-lane waves).
std::string half_form(LaneForm& L, std::vector<ValueId>& half_local, ValueId& at,
                      uint32_t* subgroup_early_outs = nullptr, std::vector<ValueId>* zero_xchg = nullptr);

// Collects every unshown cross-half exchange, barrier/sync, or non-GU decision that half_form cannot accept
// (used by pass_regions to seed minimal SESE lockstep regions). Excludes any barrier listed in `dropped_barriers`.
struct HalfSeed {
    ValueId at = 0;
    BlockId in = 0;
    bool is_barrier = false;
    std::string why;
};
std::vector<HalfSeed> half_form_unshown(LaneForm& L, const std::vector<ValueId>& dropped_barriers = {});

// True when a wave64 WorkgroupLockstep compute shader with <= 32 threads is bit-exact when launched as one single
// 32-lane subgroup (LocalSize 32 1 1, zero v_xchg barriers / shared memory): every side effect, ReadFirstLane, and
// WorkgroupAny is dead on console lanes 32..63, every ReadLane reads a constant lane < 32, no WriteLane exists, and
// every MaskFromLane either has hi == 0 on console or has no transitive consumer observing bits 32..63.
bool is_single_half_compute_safe(const IrModule& ir);

} // namespace xlat::ir
