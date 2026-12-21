// The mesh stage (shell_mesh.cpp) and its wave-mode rule (wave_mode_mesh.cpp): what the rule proves that the shell
// also needs.
#pragma once

#include "shell.h"
#include "wave_mode.h"

#include <vector>

namespace xlat::ir {

std::unique_ptr<StageShell> make_mesh_shell();

struct MeshFacts {
    WaveModeDecision decision;
    // True when every Op::SendMsg in the program was proven to be a uniform MSG_GS_ALLOC_REQ (or no SendMsg exists).
    bool sendmsg_ok = true;
    // True when every Op::SendMsg in the program is guaranteed to be executed by at least one thread in 0..31
    // whenever any thread of the 128-thread group executes it (either group-uniform, or guarded only by
    // group-uniform branches and only_thread0 branches). Required for packed mesh workgroups (32 or 64).
    bool sendmsg_in_first_32 = true;
    // Barriers in control flow not every invocation of the group takes, with no local data, store, atomic or load of
    // stored memory reachable after them: they order only the exports and the allocation message, which the shell
    // orders itself, so they are emitted as nothing (a workgroup barrier there would not be reached by every
    // invocation).
    std::vector<ValueId> dropped_barriers;
};

// The mesh rule, whole: the mode, its refusal by name, and the barriers the shell drops.
MeshFacts mesh_facts(const IrModule& ir, const EmitOptions& opts);

// On wg_size == 128 Independent mesh shaders where OpSetMeshOutputsEXT hoists to an
// earlier real barrier, sink late guarded vertex exports back into the preceding shading arm when the skip edge
// mathematically contradicts the export guard, eliminating live-out vertex Phis across SM120's 4x coarsening split.
void hoist_guarded_mesh_exports(IrModule& ir, const EmitOptions& opts);

} // namespace xlat::ir
