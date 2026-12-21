#pragma once

#include "decode.h"

#include <string>

namespace xlat {

// The instruction in LLVM's printed syntax (gfx1013; wave 32 or 64 decides vcc and mask widths).
std::string print(const Inst& in, int wave);

// The number of address dwords of an image instruction, as LLVM computes it (getAddrSizeMIMGOp).
int mimg_addr_dwords(const Inst& in);

} // namespace xlat
