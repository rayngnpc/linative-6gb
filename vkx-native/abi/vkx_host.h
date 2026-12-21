// Inside the library: the callbacks nativ64 gave vkx_init (abi/vkx_abi.cpp).
#pragma once
#include "vkx.h"

namespace vkx {
// The recorded callbacks with every field the caller did not know set to null, or null before vkx_init.
const VkxHostCallbacks* host();
} // namespace vkx
