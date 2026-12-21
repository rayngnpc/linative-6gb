// The pixel stage's shell (shell_pixel.cpp): what the interpolation and export writer (spv_lds_io.cpp) hands it.
#pragma once

#include "shell.h"

namespace xlat::ir {

std::unique_ptr<StageShell> make_pixel_shell();

// The three parameters of an interpolation's attribute channel as f32 values: P0, P10 = P1 - P0, P20 = P2 - P0, from
// the three vertices' words as the vertex program exported them (per-vertex inputs); for a 16-bit form, those of the
// half its `high` bit selects. The pixel stage's counterpart of the compute test shell's LDS layout.
bool pixel_interp_params(SpvEmitCtx& ctx, const IrInst& ins, uint32_t p[3]);

// An interpolation read as a plain input, as today's pairs (emit/interp_pairs.cpp, design 5.6): `handled` when it is
// one (a p1 of a pair, whose value only its p2 takes; a p2 of a pair, or Op::InterpAttr, the attribute interpolated
// by the device at the pixel centre; a `mov p0` of an attribute read no other way, vertex 0's word through a flat
// input), and false where the writer reads the attribute per vertex (pixel_interp_params).
bool pixel_interp_input(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, bool& handled);

// `exp` of a pixel program (mrt0-7 typed by OSG1's targets, mrtz the depth, null nothing), with its channel values
// already unpacked; made inside the export's exec guard.
// `whole`: vals are whole 32-bit channel words (an integer output's, taken from before the export's pack to halves).
bool pixel_export(SpvEmitCtx& ctx, const IrInst& ins, const uint32_t vals[4], uint8_t whole_mask);
uint32_t target_type(const IrModule& ir, uint32_t tgt);

} // namespace xlat::ir
