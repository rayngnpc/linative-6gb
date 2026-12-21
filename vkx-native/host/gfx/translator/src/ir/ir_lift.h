// Lifter from decoded RDNA2 instructions + reducible Cfg into typed SSA xlat::ir::IrModule.
#pragma once

#include "ir.h"

namespace xlat::ir {

struct LiftInput {
    const Decoded* d = nullptr;
    const Cfg* g = nullptr;
    Stage stage = Stage::compute;
    int wave = 64;
    bool compute_shell = false;
    bool builder = false;
    bool pops = false;
    uint32_t rsrc2 = 0;
    uint32_t group[3] = {1, 1, 1};
    uint32_t lds_bytes = 0;
    uint32_t vgprs = 0;
    uint32_t gs_max_vertices = 0;
    uint32_t mesh_max_vertices = 0;
    uint32_t mesh_max_primitives = 0;
    uint8_t init_fp_mode = 0;
    const RootSig* rs = nullptr;
    const std::vector<SigElement>* isg = nullptr;
    const std::vector<SigElement>* osg = nullptr;
    const std::vector<ParamSlot>* slots = nullptr;
    const uint32_t* code = nullptr;
    uint32_t code_words = 0;
    uint32_t code_end_words = 0;
};

// Lifts a decoded, CFG-built program into `out`. Never mutates CFG or erases waterfalls (lifting is 100% faithful).
// Returns false with `ref` populated ONLY on an unlifted instruction or invalid stage metadata.
bool lift_to_ir(const LiftInput& in, IrModule& out, Refusal& ref);

} // namespace xlat::ir
