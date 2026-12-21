// Pure-IR wave butterfly reduction matcher shared between SPIR-V lowering (spv_wave_dpp.cpp) and
// HLSL decompilation (xlat_decompile_clean.cpp).
#pragma once

#include "ir/ir.h"

#include <vector>

namespace xlat::ir {

struct IrWaveReduction {
    Op red_op = Op::Invalid;
    ValueId first_dpp = 0;
    ValueId leaf = 0;
    ValueId terminal_id = 0;
    bool is_wave64 = false;
    bool f16_hi_zero = false;
    std::vector<ValueId> internal_ids; // single-use internal ops consumed solely by this reduction
};

// Scan every live block of `ir` for exact full-wave (32-lane or 64-lane) DPP/PermLaneX16/DsSwizzle
// butterfly reductions (IAdd, FAdd, F16Add, IOr, IAnd, IXor, IMinU, IMaxU, IMinS, IMaxS, FMin, FMax).
std::vector<IrWaveReduction> find_ir_wave_reductions(const IrModule& ir);

} // namespace xlat::ir
