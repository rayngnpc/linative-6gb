// What a replacement SPIR-V module (a shader override) states about itself, read from its words alone, and the
// stage-interface description a translation of its container would give for exactly the interface it declares. The
// container half of xlat::inspect_override_container (translate.cpp) pairs these with the container's own parts so a
// replaced program is described without decoding, lifting or emitting the program it replaces.
#pragma once

#include "../parts.h"

#include <xlat/translator.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xlat::ir {

struct OverrideSpirvFacts {
    uint32_t entry_points = 0;
    uint32_t model = ~0u; // the (one) entry point's execution model
    bool local_size = false;
    uint32_t local[3] = {1, 1, 1};
    uint32_t output_vertices = 0;      // OpExecutionMode OutputVertices (mesh/geometry)
    uint32_t output_primitives = 0;    // OpExecutionMode OutputPrimitivesEXT (mesh)
    uint32_t subgroup_size_mode = 0;   // OpExecutionMode SubgroupSize N (0: none)
    bool uniform_control_flow = false; // OpExecutionMode SubgroupUniformControlFlowKHR
    bool group_non_uniform = false;    // any GroupNonUniform* capability
    uint32_t extensions = 0;           // Extension bits the module's extensions and capabilities need
    uint32_t features = 0;             // Feature bits the module's capabilities and bindings need
    uint32_t workgroup_bytes = 0;      // every Workgroup variable (explicitly laid out blocks alias: their largest)
    bool psb_store = false;            // an OpStore / OpAtomic* / copy through a PhysicalStorageBuffer pointer
    uint64_t in_locations = 0;         // non-built-in Input variables, by Location
    uint64_t out_locations = 0;        // non-built-in Output variables, by Location
    uint64_t out_targets = 0;          // non-built-in Output variables, by Index when decorated (dual source), else
                                       // Location: a pixel program's colour targets
    InterfaceWords in_words;           // the (Location, Component) words the Input variables cover
    bool out_position = false, out_clip = false, out_cull = false; // built-in outputs
};

// False with `why` for words that are not a module this reader can describe (an array length or local size given by a
// specialization constant, a Location past 63, a Workgroup type without a size).
bool scan_override_spirv(std::span<const uint32_t> words, OverrideSpirvFacts& out, std::string& why);

// The stage's inputs, outputs, clip and cull distance counts and (pixel) input words, as the stage's shell describes
// them (shell_vertex.cpp, shell_pixel.cpp, shell_mesh.cpp, shell_geometry.cpp) with "the program reads / writes it"
// taken from the variables the module declares. `slots` is the FSSM's parameter table (vertex, mesh, pixel).
void describe_override_interface(Stage stage, std::span<const ParamSlot> slots, const std::vector<SigElement>& isg,
                                 const std::vector<SigElement>& osg, const OverrideSpirvFacts& f, Description& D);

} // namespace xlat::ir
