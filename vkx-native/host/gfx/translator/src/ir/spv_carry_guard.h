#pragma once

// The shift-add carry guard (xlat::Input::device_shift_add_carry_wrong), over a finished SPIR-V module.
//
// ACO (Mesa 26.3.2) folds s_lshl_b32 by 1 to 4 into an s_add_u32 as s_lshlN_add_u32 even when the add's carry is used,
// and that instruction's carry also counts the bits the shift dropped. Scalar code reaches it three ways, all of which
// the guard rewrites when an operand of the add is a shift by 1 to 4 (OpShiftLeftLogical by such a constant, OpIMul by
// 2, 4, 8 or 16, or x + x: NIR turns each into ishl), seen through OpBitcast and OpCopyObject, unless the shifted
// value's top bits are known clear (a constant, a right shift, a mask, a narrow field: nothing is dropped, so the fused
// carry is right):
//   - a 32-bit carry compare on an add: (a + b) < a or < b, and >=, and the swapped > and <= (nir_opt_uadd_carry
//     makes each an add with carry): the compare becomes a test of the bit-31 majority ((a & b) | ((a | b) & ~sum)),
//     which no NIR or ACO pattern takes for a carry;
//   - OpIAddCarry: its carry member, the same majority;
//   - a 64-bit OpIAdd whose operand's low word is such a shift (OpUConvert or OpSConvert of it, or a bitcast of a
//     two-word vector built from it; ACO adds 64 bits as s_add_u32 and s_addc_u32): two 32-bit adds with the majority
//     as the carry between them.
// The 32-bit sum itself is right either way, so the fold may still happen there; only the carry it gave is no longer
// read. A module with none of these comes back unchanged.

#include <cstdint>
#include <vector>

namespace xlat::ir {

struct CarryGuardCounts {
    uint32_t compares = 0;    // carry compares rewritten
    uint32_t add_carries = 0; // OpIAddCarry carries rewritten
    uint32_t adds64 = 0;      // 64-bit adds split
};

// Rewrites `words` (a whole module) in place; returns the number of sites rewritten.
uint32_t guard_shift_add_carry(std::vector<uint32_t>& words, CarryGuardCounts* counts = nullptr);

} // namespace xlat::ir
