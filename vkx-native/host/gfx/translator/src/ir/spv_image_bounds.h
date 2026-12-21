// Fold adjacent per-invocation image bounds checks after wave operations have been lowered.
#pragma once

#include "spirv.h"

namespace xlat::ir {
void fuse_image_bounds_guards(spv::Module& m);
}
