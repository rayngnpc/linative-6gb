// The Low dialect's SPIR-V: every Low op (ir.h, `is_low`) is spelled here and nowhere else.
//
// A Low op says what the target must do; this file chooses how SPIR-V says it, among the encodings the target's
// capabilities allow (xlat::TargetCaps). An encoding never changes a result: the same Low module serialized with and
// without a capability computes the same bits, which is what the encoding tests compare (tests/ir_unit/low_lds.cpp;
// tests/forms/u10_lds.py run both ways on each device that has the capability).
//
// The core emitter hands an instruction here on `is_low(ins.op)` (spv_emit_core.cpp, emit_instruction), so a family
// that moves to the Low dialect leaves its old writer file without touching the walk or the other writers.
#pragma once

#include "spv_emit.h"

namespace xlat::ir {

bool serialize_low_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);
bool serialize_low_img_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);

} // namespace xlat::ir
