// Active-lane uniformity on top of lane_form (owner: ir-lds), carried over from today's convergent_uniform.cpp (its
// wave-uniform values by exec depth and the taint check behind them): a first-lane read is exact without asking which
// lanes are present when
// - A1 its source is the same in every lane of its exec (LaneForm::under, with A3), and
// - A2 its result reaches a lane only through a write or an effect under an exec within the read's, or through pure
//   arithmetic, loads safe in every lane and Phis on the way there; never a branch, a vote, a cross-lane operation, a
//   scalar load's address or an exec;
// - A3 a load is the same over the exec when every lane of it makes the load at an address the same over it.
// Then a lane of the read's exec gets the console's value (its own, in the one-lane form; its half's first such lane,
// in the two-halves form), and a lane outside it, or a half with no lane of it, holds a value nothing observes.
#pragma once

#include "lane_form.h"

namespace xlat::ir {

// lane_form's pairs (LaneForm::uniform_on): v -> e where v is the same in every lane of e (A3's sameness), e an exec
// one of v's readers uses it under (a first-lane read's, the exec a ballot of it is and-ed with, a masked write's), the
// widest that shows it. lane_form reads a pair only where the lanes it asks about lie within e.
// If `used_origins` is non-null, sets *used_origins = true whenever a pair relied on Pass_Origins (mem_slots.h).
std::unordered_map<ValueId, ValueId> active_lane_pairs(const IrModule& ir, bool* used_origins = nullptr,
                                                       bool half_mode = false);

// Computes active-lane pairs directly into `L` (which must already have `half_mode` set and stage-matching
// `entry_class` / `load_unchanged`), reusing `L`'s structural caches across fixpoint rounds and leaving `L` with the
// completed `run_form()` state for the final `L.uniform_on`.
void active_lane_pairs_into(LaneForm& L);

// Drops from L.failures (after L.run_form()) the first-lane reads A1 and A2 show; returns how many it dropped. Call it
// before half_form.
size_t drop_active_lane_reads(LaneForm& L);

} // namespace xlat::ir
