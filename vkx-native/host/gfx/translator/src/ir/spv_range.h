// Descriptor binding planning and cross-block reuse tracking for SPIR-V emission.
#pragma once

#include "spv_emit.h"

namespace xlat::ir {

// Before the body is written: the bindings the descriptor plan gives the module (the uniform and storage blocks of
// root descriptors, the witnessed native bindings' declared slots).
void plan_descriptor_bindings(SpvEmitCtx& ctx);

// A writer's own value reused in a later block (in every block its block dominates), under the
// spill rule's check of the emitted code (spv_emit_core.cpp): track_cross_block records the definition of `spv_id`
// where the body's code stands, under `key` (non-zero); a round that finds a use it does not dominate emits the
// module again, and cross_block_reuse_ok(key) is false from then on (the value is made again in each block).
bool cross_block_reuse_ok(SpvEmitCtx& ctx, uint64_t key);
void track_cross_block(SpvEmitCtx& ctx, uint32_t spv_id, uint64_t key);

} // namespace xlat::ir
