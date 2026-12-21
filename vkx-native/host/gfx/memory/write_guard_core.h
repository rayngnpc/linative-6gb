#pragma once

// OS-independent commit-contract write guard core (write_guard.cpp). Everything here is async-signal-safe.

#include <cstdint>

namespace host::gfx::memory::guard::core {

void level_lock();
void level_unlock();
struct LevelLock {
    LevelLock() { level_lock(); }
    ~LevelLock() { level_unlock(); }
    LevelLock(const LevelLock&) = delete;
    LevelLock& operator=(const LevelLock&) = delete;
};

void run_promotion_hook();
uint64_t frame_of(uint64_t va);
void count_protect();
void count_protect_failure();
void count_fault();

void step_then_publish(uint64_t addr, uint64_t rip);
bool publish_stepped();

bool retry_unexplained(uint64_t addr, uint64_t rip);
void reset_retry();

} // namespace host::gfx::memory::guard::core
