#pragma once
#include "gfx/vendor_sr.h"

namespace host::gfx::vendor_sr {
// The loader adopts this single worker for the whole Intel session. Each
// command is recorded synchronously; the worker never submits game frames.
using RunIntel = int (*)(void (*)(void*, const uintptr_t*), void*);
std::shared_ptr<Session> intel_session(VkInstance, VkPhysicalDevice, VkDevice, VkQueue,
                                       std::mutex&, Config, uint32_t quality, std::string&);
} // namespace host::gfx::vendor_sr
extern "C" void vkx_set_intel_worker(host::gfx::vendor_sr::RunIntel worker);
