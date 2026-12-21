#pragma once

// Native SPV_KHR_ray_query SPIR-V emitter for Op::RayQuery.
#include "spv_emit.h"

namespace xlat::ir {

bool emit_ray_query_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);

} // namespace xlat::ir
