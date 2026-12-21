// The pixel quad (design section 3; today's src/emit/quad.cpp): a pixel program runs as the console's wave of one
// quad, lanes 0..3 its corners and the others never launched. What a cross-lane operation of such a program means
// depends on the bits of its lane masks past the quad, which today's quad screen follows, and so does this one.
#pragma once

#include "ir.h"
#include "pass.h"

#include <string>

namespace xlat::ir {

// True when every lane read of a pixel program is the console's in the pixel shell's quad model (pass_quad.cpp);
// otherwise false with `at` the first that is not, and `why` its refusal. `needs_identity`: whether a read past the
// quad inside a reduction needs the identity the pass records (IF_QuadWwmIdentity): then the pass must have run.
bool quad_screen(const IrModule& ir, ValueId& at, std::string& why, bool* needs_identity = nullptr);

// The pass (pipeline name "quad", ir.h's pixel-stage contract): in a pixel program, IrModule::quad_sound is whether it
// passes the screen; Pass_Quad is set. It tags no mask's bits past the quad yet (IF_QuadOutsideZero/One), so the
// pixel stage holds every mask that reaches a scalar as an integer (wave_mode.cpp's pixel rule).
void pass_quad(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st = nullptr);

} // namespace xlat::ir
