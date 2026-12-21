// The stages launched through a root signature with a vertex launch (shell_vertex.cpp: the vertex stage;
// shell_geometry.cpp: the export-vertex and geometry stages), and what the export writer (spv_lds_io.cpp) hands them.
#pragma once

#include "shell.h"
#include "slot_map.h"

#include <array>
#include <functional>
#include <string>
#include <unordered_map>

namespace xlat::ir {

std::unique_ptr<StageShell> make_vertex_shell();
std::unique_ptr<StageShell> make_export_shell();
std::unique_ptr<StageShell> make_geometry_shell();

// `exp` of a vertex program (pos0, pos1-3 as clip and cull distances, param0-31 to their elements' locations), with
// its channel values already unpacked; made inside the export's exec guard.
bool vertex_export(SpvEmitCtx& ctx, const IrInst& ins, const uint32_t vals[4]);

// The export writer's part (spv_lds_io.cpp): the channel values unpacked, `put` called with them in the lanes on.
bool export_with(SpvEmitCtx& ctx, const IrInst& ins, const std::function<bool(const uint32_t*)>& put);

// The numeric type a signature element travels as between stages (locations.cpp's elem_type): 32-bit float for
// float32 and float16, else the integer class.
uint32_t elem_type(SpvEmitCtx& ctx, const SigElement& e);

// What the three shells share: the parameter block of design 5.1 (res_base, smp_base, the root arguments, and at
// bytes 120-127 the always-readable word of 5.2 when the program may need it), its launch values, the vertex
// launch's built-ins, the vertex fetch, one invocation a launched lane (independent), and the entry point.
struct RootShell : StageShell {
    std::unordered_map<uint32_t, uint32_t> builtins; // BuiltIn -> its Input variable
    std::array<uint32_t, 32> v_in{};                 // a fetched register's input, by ISG1 register
    uint32_t split_push_member = 0; // Input::mesh_split == 2: the member at byte 64 (72 is the next)

    void declare_params(SpvEmitCtx& ctx, bool safe_word);
    // A launch value every such stage has (the parameter block's, exec); `handled` false for the stage's own.
    bool root_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, bool& handled);
    uint32_t builtin(SpvEmitCtx& ctx, uint32_t id);
    uint32_t vertex_index(SpvEmitCtx& ctx); // the vertex index less the base vertex
    bool fetch(SpvEmitCtx& ctx, ValueId id, const IrInst& ins);
    // One invocation a launched lane: the stage's rule (wave_mode_vertex.cpp) refuses by name what needs the wave,
    // and the core passes its refusal on; anything else in a wave-wide form is refused here.
    bool independent(SpvEmitCtx& ctx, const char* stage);
    uint32_t open_main(SpvEmitCtx& ctx);
    void close_main(SpvEmitCtx& ctx, uint32_t fn, uint32_t model);
    void describe_root(SpvEmitCtx& ctx, Stage stage);
};

// A packed slot's four words widened: `lo` the first register's components 0 to 3 (x.lo x.hi y.lo y.hi), `hi` the
// second's (z, w), each a 32-bit float's bits; a channel the export does not write (`en`) leaves its two at 0. Every
// stage carries a packed register as four floats at its element's location, so a pixel program reads it whatever
// register its own table pairs it with.
void widen_packed(SpvEmitCtx& ctx, const uint32_t vals[4], uint32_t en, uint32_t lo[4], uint32_t hi[4]);

// `exp pos1` to `pos3` channel c: the clip or cull distance it carries (exports.cpp's clip_cull_slot). The program
// exports its clip and cull distance registers, in register order, to pos1 on; Vulkan's arrays number the distances
// of each kind in register and component order.
bool clip_cull_slot(const IrModule& ir, uint32_t pos, uint32_t c, bool& cull, uint32_t& index);
// The number of OSG1 components of a system value (2: clip distances, 3: cull distances).
uint32_t distances(const IrModule& ir, uint32_t system_value);
uint32_t distances(const std::vector<SigElement>& osg, uint32_t system_value);
// The elements an export or geometry stage passes on (shell_geometry.cpp): the position and the non-system ones.
void describe_elements(const std::vector<SigElement>& sig, std::vector<Element>& out);

// Whether the program may make a guarded load (memory.cpp's needs_safe_address).
bool needs_safe_address(const IrModule& ir);

} // namespace xlat::ir
