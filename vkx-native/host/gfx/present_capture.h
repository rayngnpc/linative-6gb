#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace host::gfx {
// Successful queue presents only. Never wait for the writer, sample system
// counters, allocate, or poll the GPU on the presentation path.
class PresentCapture {
    using Clock = std::chrono::steady_clock;
    struct Sample {
        uint64_t elapsed_us, frame;
        uint32_t width, height, generated, dropped;
    };
    struct Manual {
        Sample sample;
        uint64_t acquire_ns, present_ns;
    };
    struct System;
    class RollingFile;
    static void save(const std::string& dir, const std::vector<Manual>& frames, const std::vector<System>& stats);
    std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> active_{false}, history_{false};
    std::atomic<uint32_t> dropped_{0};
    uint32_t history_overflow_ = 0;
    Clock::time_point start_, deadline_, origin_;
    std::vector<Manual> samples_;
    std::vector<Sample> pending_;
    std::thread writer_;
    bool quitting_ = false, manual_ = false;
    void run(std::string dir);

  public:
    ~PresentCapture();
    // active() controls the additional per-frame timing probes for Shift+F7 only.
    bool active() const { return active_.load(std::memory_order_relaxed); }
    void enable_history(const std::string& dir);
    void toggle(const std::string& dir, std::chrono::milliseconds length = std::chrono::seconds(30));
    void present(uint64_t frame, uint32_t width, uint32_t height, bool generated,
                 uint64_t acquire_ns = 0, uint64_t present_ns = 0);
    void stop();
};
} // namespace host::gfx
