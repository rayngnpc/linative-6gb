#pragma once
// The host's interface (vkx_ui_*): its frame for the present that asks.

#include <cstdint>

#include "gfx/ui_draw.h"

namespace vkx {
// One frame of the host's interface for an output of width x height, built on the presenting thread; null without
// a frame callback or when it drew nothing. Valid until the next call.
const host::gfx::UiFrame* host_ui(uint32_t width, uint32_t height);
} // namespace vkx
