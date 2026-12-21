#pragma once

// Shader work under way in this process and finished so far: driver compiles (every HeavyCompileLock, large or not)
// and CPU translations (find_translation). nativ64 feeds the title's hang detector while any of it runs, as the
// title's own thread is blocked in it (vkx.h 0.16, vkx_compile_activity).

#include <atomic>
#include <cstdint>

namespace host::gfx::memory {

inline std::atomic<uint32_t> compiles_in_flight{0};
inline std::atomic<uint64_t> compiles_finished{0};

// Counts one unit of shader work for its scope.
struct ScopedCompileActivity {
    ScopedCompileActivity() noexcept { compiles_in_flight.fetch_add(1, std::memory_order_relaxed); }
    ~ScopedCompileActivity() noexcept {
        compiles_in_flight.fetch_sub(1, std::memory_order_relaxed);
        compiles_finished.fetch_add(1, std::memory_order_relaxed);
    }
    ScopedCompileActivity(const ScopedCompileActivity&) = delete;
    ScopedCompileActivity& operator=(const ScopedCompileActivity&) = delete;
};

} // namespace host::gfx::memory
