// Every wait on GPU progress in the graphics layer and the memory component has a limit. After a ring reset that
// does not lose the device (RADV: "device wedged, but no recovery needed"), the lost submission's fence or timeline
// value never arrives: an unlimited wait would hold the run, and the Radeon's lock, for ever. Past the limit the
// caller stops the run loudly, naming what it waited for.
#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace host::gfx::memory {

// The process's configured limit in seconds (0: not configured), and optional millisecond test override (0: unused).
inline std::atomic<uint64_t>& gpu_wait_limit_configured_s() {
    static std::atomic<uint64_t> seconds{0};
    return seconds;
}

inline std::atomic<uint64_t>& gpu_wait_limit_test_ms() {
    static std::atomic<uint64_t> ms{0};
    return ms;
}

// Sets the process's limit explicitly (the host's configuration); 0 returns to the default below.
inline void set_gpu_wait_limit_s(uint64_t seconds) {
    gpu_wait_limit_configured_s().store(seconds, std::memory_order_relaxed);
}

// Tests only: override wait limit in milliseconds (0 clears) so hang-watchdog checks do not sleep a full second.
inline void set_gpu_wait_limit_ms_for_test(uint64_t ms) {
    gpu_wait_limit_test_ms().store(ms, std::memory_order_relaxed);
}

// The longest one submission may take: test ms override, else configured limit, else GFX_GPU_WAIT_LIMIT_S seconds
// (standalone tools and tests), else 20 (the longest single submission of the suites is a few hundred milliseconds
// on the Radeon; the game's frames are milliseconds).
inline uint64_t gpu_wait_limit_ns() {
    if (const uint64_t ms = gpu_wait_limit_test_ms().load(std::memory_order_relaxed))
        return ms * 1'000'000ull;
    uint64_t s = gpu_wait_limit_configured_s().load(std::memory_order_relaxed);
    if (!s) {
        const char* v = std::getenv("GFX_GPU_WAIT_LIMIT_S");
        const long env = v ? std::strtol(v, nullptr, 10) : 0;
        s = env > 0 ? uint64_t(env) : 20;
    }
    return s * 1'000'000'000ull;
}

// VK_SUCCESS when `value` was reached, VK_TIMEOUT past the limit, or the driver's error (VK_ERROR_DEVICE_LOST).
inline VkResult wait_timeline(VkDevice device, VkSemaphore timeline, uint64_t value) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline;
    wi.pValues = &value;
    return vkWaitSemaphores(device, &wi, gpu_wait_limit_ns());
}

inline VkResult wait_fence(VkDevice device, VkFence fence) {
    return vkWaitForFences(device, 1, &fence, VK_TRUE, gpu_wait_limit_ns());
}

} // namespace host::gfx::memory
