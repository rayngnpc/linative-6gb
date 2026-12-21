// The stage shells the core chooses from (each in its own src/ir/shell_*.cpp, behind spv_emit.h's StageShell).
//
// How the core calls a shell, in order:
//   declare_vars       once, after the core's types and capabilities, before spill planning
//   materialize_entry  for every live Op::Entry / Op::MaskEntry, at the body function's entry (block 0)
//   emit_stage_op      for Op::SendMsg and Op::VertexFetch where they stand, and for every block that ends in
//                      Op::Return, after the block's Phi copies and before OpReturn (a shell's epilogue: write-back)
//   emit_main          once, after the body function: main() calls body_fn
// The core owns v_ladder (declared and reset in the body) and the walk; a shell never emits control flow that
// crosses an IrBlock.
#pragma once

#include "spv_emit.h"

#include <memory>

namespace xlat::ir {

// The compute test shell (forms_run.py, compute.py's instruction tests): stage_compute_test.cpp's job layout.
std::unique_ptr<StageShell> make_compute_test_shell();
// The ordinary compute stage (PRIV root signature, design 5.11a): stage_compute.cpp's.
std::unique_ptr<StageShell> make_compute_shell();
// The builder's launch through the root table (design 5.11): shell_builder.cpp's, today's shell_builder.cpp's.
std::unique_ptr<StageShell> make_builder_shell();
// The vertex, export-vertex and geometry stages (shell_vertex.cpp, shell_geometry.cpp: e-int) and the pixel stage
// (shell_pixel.cpp: e-image); stage_*.cpp's.
std::unique_ptr<StageShell> make_vertex_shell();
std::unique_ptr<StageShell> make_export_shell();
std::unique_ptr<StageShell> make_geometry_shell();
std::unique_ptr<StageShell> make_pixel_shell();

// The group's shared memory zeroed at launch (shell_compute.cpp): invocation `idx` of `n` (every invocation of the
// group, at main's entry, before any test), then a workgroup barrier. Native compute and builder shells.
void shell_lds_zero(SpvEmitCtx& ctx, uint32_t idx, uint32_t n);

// Where a game shell keeps design 5.2's always-readable word: the parameter block's member index, in
// ctx.writer_cache under this key (the safe address is loaded where it is used, helper functions included).
inline constexpr const char* kShellPushSafeKey = "shell.push_safe_member";
// Phase 2B native buffer push-data members (push bytes 128..135 zero_span_addr, 136..143 witness_table_addr).
inline constexpr const char* kShellPushZeroSpanKey = "shell.push_zero_span_member";
inline constexpr const char* kShellPushWitnessKey = "shell.push_witness_member";

// The 64-bit image atomics' descriptor slots the origin pass recorded (translator.h: the layer gives each an R64_UINT
// view), into the description: a native shell's part of emit_main.
inline void describe_atomic64_slots(SpvEmitCtx& ctx) {
    ctx.desc.atomic64_slots = ctx.ir.atomic64_slots;
}

} // namespace xlat::ir
