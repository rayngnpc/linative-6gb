// Which loops the game's loop guard counts (loop_bound.cpp).
#pragma once

#include "cfg.h"

#include <cstdint>
#include <vector>

namespace xlat {

// Per block: 1 for the header of a loop the guard must count, 0 for a loop its own code bounds and for every block
// that heads no loop.
std::vector<uint8_t> loops_needing_guard(const Decoded& d, const Cfg& g, int wave);

} // namespace xlat
