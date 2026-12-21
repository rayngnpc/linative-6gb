#pragma once

// Minimal host GPU page shared across all translated shaders (buffers/design.md §5):
//
//   buffer_ (128 KiB, DEVICE_LOCAL | HOST_VISIBLE, allocated once at device init):
//     [0 .. 64 KiB)   Safe page, whose device address (`word_address()`) is pushed at push bytes 120–127:
//       +0..7         Constant indirect pointer to the immutable 32-byte diagnostic header at `kDiagHeaderOffset`
//                     (also satisfies `kSafeReadableBytes = 16` for guarded loads whose predicate is false).
//       +kDiagHeaderOffset (8192)
//                     Immutable 32-byte diagnostic header carrying `fault_buffer` at byte offset 24 for diagnostic
//                     `--loop-guard` (`kFaultLoopTrip`) and `--sampler-faults` (`kFaultUnwrittenSampler`).
//     [64 KiB .. 128 KiB)
//                     Immutable 64 KiB all-zero span (`zero_span_address()`, pushed at `kZeroSpanPushOffset = 128`).
//
//   fault_buffer_ (~4 KiB, HOST_CACHED):
//     Diagnostic ring for `--loop-guard` (`kFaultLoopTrip`) and `--sampler-faults` (`kFaultUnwrittenSampler`).

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "gfx/range_table.h"

namespace host::gfx::memory {
class CardMemory;
}

namespace host::gfx {

class SafePage {
  public:
    static constexpr uint64_t kPageBytes = 64 * 1024;
    static constexpr uint64_t kZeroSpanOffset = kPageBytes;
    static constexpr uint64_t kZeroSpanBytes = 64 * 1024;
    static constexpr uint64_t kTotalBytes = kZeroSpanOffset + kZeroSpanBytes;
    static constexpr uint64_t kDiagHeaderOffset = 8192;
    static constexpr uint64_t kFaultBytes = sizeof(FaultBufferHeader) + kFaultCapacity * sizeof(AddressFault);
    // Independent of the translator fault ring; descriptor guards must not crowd out loop trips.
    static constexpr uint64_t kGuardOffset = (kFaultBytes + 255) & ~uint64_t(255);
    static constexpr uint64_t kGuardBytes = 256;
    void report_descriptor_guards(bool force);

    bool init(VkDevice device, memory::CardMemory& card, std::string& why);
    void shutdown();

    // Address of the safe page, pushed at byte 120 once per recording.
    uint64_t word_address() const noexcept { return address_; }
    // Immutable 64 KiB GPU-readable all-zero span (pushed at kZeroSpanPushOffset = 128).
    uint64_t zero_span_address() const noexcept { return address_ ? address_ + kZeroSpanOffset : 0; }
    const uint8_t* zero_span_cpu() const noexcept { return map_ ? map_ + kZeroSpanOffset : nullptr; }
    VkBuffer buffer() const noexcept { return buffer_; }
    VkBuffer fault_buffer() const noexcept { return fault_buffer_; }
    uint64_t fault_buffer_address() const noexcept { return fault_address_; }

    // Diagnostic fault ring for --loop-guard and --sampler-faults.
    std::vector<AddressFault> take_faults(uint64_t* lost = nullptr);
    std::vector<AddressFault> snapshot_faults(uint64_t* lost = nullptr) const;
    void report_faults_from(const std::vector<AddressFault>& f, uint64_t lost, bool stop_on_fatal = true);
    void report_faults();
    bool first_fault(AddressFault& out) const;
    std::vector<AddressFault> fault_history() const;
    uint64_t faults_reported() const noexcept { return faults_reported_.load(std::memory_order_relaxed); }
    uint64_t total_faults() const noexcept { return total_faults_.load(std::memory_order_relaxed); }
    uint64_t total_lost() const noexcept { return total_lost_.load(std::memory_order_relaxed); }
    uint64_t unwritten_sampler_faults() const noexcept {
        return unwritten_sampler_faults_.load(std::memory_order_relaxed);
    }
    void set_stop_on_sampler_fault(bool stop) noexcept { stop_on_sampler_fault_ = stop; }
    bool stop_on_sampler_fault() const noexcept { return stop_on_sampler_fault_; }
    // Checking-mode unwritten-sampler trapping helper: enables loud stop on any kFaultUnwrittenSampler record
    // whenever either checking mode or explicit `--sampler-faults` stop policy is active.
    void configure_for_checking_mode(bool checking, bool explicit_stop_on_sampler_fault = false) noexcept {
        stop_on_sampler_fault_ = checking || explicit_stop_on_sampler_fault;
    }
    void hold_faults(bool hold) noexcept { hold_faults_.store(hold, std::memory_order_relaxed); }
    bool faults_held() const noexcept { return hold_faults_.load(std::memory_order_relaxed); }
    void discard_faults();
    void reset_fault_diagnostics_for_test();

  private:
    bool stop_on_sampler_fault_ = false;
    memory::CardMemory* card_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    uint8_t* map_ = nullptr;
    uint64_t address_ = 0;

    VkBuffer fault_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory fault_memory_ = VK_NULL_HANDLE;
    uint8_t* fault_map_ = nullptr;
    std::atomic<uint32_t> guard_seen_[8]{};
    uint64_t fault_address_ = 0;

    mutable std::mutex fault_mutex_;
    std::vector<AddressFault> history_;
    bool has_first_fault_ = false;
    AddressFault first_fault_{};
    uint32_t fault_cursor_ = 0;
    std::atomic<uint64_t> faults_reported_{0};
    std::atomic<uint64_t> total_faults_{0};
    std::atomic<uint64_t> total_lost_{0};
    std::atomic<uint64_t> unwritten_sampler_faults_{0};
    std::atomic<bool> hold_faults_{false};
};

} // namespace host::gfx
