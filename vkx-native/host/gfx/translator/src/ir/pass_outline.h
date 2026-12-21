// SESE region outlining pass for large Stage::compute shaders.
// Finds repeated isomorphic / parametric single-entry single-exit regions and outlines each equivalence class into an
// OutlinedFn (Op::Param / Op::Call). Also provides an opt-in spill-budgeted K=1 cold-region outliner
// (DebugOptions::outline_cold, default OFF: kept opt-in until target driver ABI-call allocators stop spilling caller
// frames). Runs ONLY on Stage::compute above the size gate.
#pragma once

#include "pass.h"

namespace xlat::ir {

void pass_outline(IrModule& m, Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

// Build and structure a single-entry sub-CFG over `fn_blocks` / `fn_succs` (with global BlockId remapping,
// supporting synthetic BlockIds >= m.blocks.size() for shared-body dispatch chunks).
bool build_and_structure_outlined_cfg(const IrModule& m, const Cfg& orig_g, const std::vector<BlockId>& fn_blocks,
                                      const std::vector<std::vector<BlockId>>& fn_succs, Cfg& out_cfg,
                                      Structure& out_st);

} // namespace xlat::ir
