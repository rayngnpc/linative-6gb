// Private header shared by pass_masks.cpp (algebraic mask folding, inverse-ballot pushdown, ballot fusion)
// and pass_masks_eval.cpp (wave-sound path evaluator and dead MaskLo/MaskHi elimination).
#pragma once

#include "../cfg.h"
#include "ir.h"

#include <vector>

namespace xlat::ir {

void rewrite_mask_uses(IrModule& m, const std::vector<ValueId>& rep);
bool eliminate_dead_mask_words(IrModule& m, const Cfg& g, bool full_opt = true);

} // namespace xlat::ir
