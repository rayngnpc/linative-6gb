#pragma once

// Race-free blocking GPU-fence wait table for sysIpc_WaitValueMwaitx (0x144fb0ad0).
//
// The game's fence wait loop alternates ~100 us MWAITX with Sleep(0) (0x144fb0c22) or Sleep(1) (0x144fb0d8e), checking
// the 64-bit guest completion word [rdi] and running the 10-second GPU hang watchdog grcGpuHangWatchdog_Poll
// (0x14010a0c0). Replacing only the sleep calls with FenceWakeTable::wait_reached() turns the spin into a kernel futex
// sleep woken immediately by the completion publisher, while keeping the game's loop, device-removed (-1) handling,
// and hang watchdog intact.
//
// Zero-lost-wake construction (Dekker / seq_cst total order on word, epoch, and waiters):
//   Writer:  word->store(v, seq_cst);  slot.epoch.fetch_add(1, seq_cst);  if (slot.waiters.load(seq_cst)) wake_all;
//   Waiter:  ep = slot.epoch.load(acquire);  slot.waiters.fetch_add(1, seq_cst);  cur = word->load(seq_cst);
//            if (!satisfied(cur)) wait_u32_until(slot.epoch, ep, deadline);
// Because word->store, epoch.fetch_add, waiters.load, waiters.fetch_add, and word->load all participate in the single
// seq_cst total order:
//   - If writer's word->store precedes waiter's word->load, waiter observes v directly and never sleeps.
//   - If waiter's word->load precedes writer's word->store, then waiter's waiters.fetch_add precedes writer's
//     waiters.load, so writer observes waiters >= 1 and schedules wake_all(slot.epoch) (which may be flushed after
//     releasing CompletionState::mutex); waiter either observes epoch != ep (EAGAIN) or is woken by wake_all.
// Using an epoch word in host BSS also handles arbitrary 64-bit fence transitions (including low-32-bit-preserving
// changes) and avoids passing guest memory addresses to SYS_futex / WaitOnAddress.

#include "os/wait.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace host::gfx {

// Bounded wait timeout (50 ms): long enough to sleep once through any normal GPU frame wait (including 4K+FG / 30 FPS)
// with zero intermediate MWAITX spins, while still running grcGpuHangWatchdog_Poll (0x14010a0c0, 10 s hang threshold
// after >= 10 stalled iterations) at 20 Hz if the GPU ever hangs.
inline constexpr uint64_t kDefaultGpuFenceWaitTimeoutNs = 50'000'000ull;

// Matches grcGpuSubmit_FenceValueReached (0x14010a330, read): ((current - target) & (1ull << 55)) == 0, plus the
// UINT64_MAX device-removed sentinel checked before the predicate in sysIpc_WaitValueMwaitx.
inline bool fence_value_reached(uint64_t current, uint64_t target) noexcept {
    return current == UINT64_MAX || (((current - target) & (1ull << 55)) == 0);
}

enum class FenceWaitOutcome : uint8_t {
    already_reached = 0,
    woken = 1,
    woken_by_timeout = 2, // timed out, yet fence word was already satisfied afterwards (missed wake!)
    timed_out = 3,        // timed out and fence word is still unsatisfied
};

struct FenceWaitStats {
    uint64_t waits = 0;        // blocking waits entered (excluding already_reached)
    uint64_t wakes = 0;        // completed via normal wake before timeout
    uint64_t missed_wakes = 0; // woken_by_timeout: timed out with word already satisfied
    uint64_t timeouts = 0;     // genuine timeouts with word still unsatisfied
};

class FenceWakeTable {
  public:
    static constexpr size_t kSlots = 64;
    static_assert(kSlots == 64, "wake_mask uses a 64-bit bitmask across kSlots");

    // Stores `value` to `*word` with seq_cst semantics, bumps the slot epoch, and returns a 1-bit wake mask if any
    // waiter is active on `word`'s slot (0 otherwise). Callers holding CompletionState::mutex accumulate the mask and
    // call flush_wakes(mask) after unlocking so wake syscalls never run inside the critical section.
    [[nodiscard]] uint64_t publish_deferred(std::atomic<uint64_t>* word, uint64_t value) noexcept;

    // Issues os::wake_all for every slot bit set in `wake_mask` (zero syscalls when `wake_mask == 0`).
    void flush_wakes(uint64_t wake_mask) noexcept;

    // Convenience: publish_deferred + flush_wakes immediately (for callers not holding a lock).
    void publish_and_wake(std::atomic<uint64_t>* word, uint64_t value) noexcept;

    // Bumps `word`'s slot epoch and wakes any sleeping waiters (caller must have already stored to `*word`).
    void wake(const std::atomic<uint64_t>* word) noexcept;

    // Wakes every slot with active waiters (used on device loss, called after unlocking CompletionState::mutex).
    void wake_all_slots() noexcept;

    // Blocks inside GuestThread::ExitParkPoint until `word` satisfies fence_value_reached(cur, target), reaches
    // UINT64_MAX (device removed), or `timeout_ns` elapses (0 = wait indefinitely). Emits a rate-limited
    // gfx.fence_wake_missed event and returns woken_by_timeout when the wait timed out yet the word was already
    // satisfied.
    FenceWaitOutcome wait_reached(const std::atomic<uint64_t>* word, uint64_t target, uint64_t timeout_ns,
                                  decltype(&os::wait_u32_until) wait = os::wait_u32_until) noexcept;

    // Diagnostic/stop-report counters (lock-free atomics).
    FenceWaitStats stats() const noexcept;

    // Test/diagnostic inspection: active registered waiters on `word`'s slot.
    uint32_t waiters_for(const std::atomic<uint64_t>* word) const noexcept;

  private:
    struct alignas(64) Slot {
        std::atomic<uint32_t> epoch{0};
        std::atomic<uint32_t> waiters{0};
    };

    static size_t slot_index(const void* word) noexcept {
        return (reinterpret_cast<uintptr_t>(word) >> 6) & (kSlots - 1);
    }
    Slot& slot_for(const void* word) noexcept { return slots_[slot_index(word)]; }
    const Slot& slot_for(const void* word) const noexcept { return slots_[slot_index(word)]; }

    std::array<Slot, kSlots> slots_{};
    std::atomic<uint64_t> waits_{0};
    std::atomic<uint64_t> wakes_{0};
    std::atomic<uint64_t> missed_wakes_{0};
    std::atomic<uint64_t> timeouts_{0};
};

// Process-wide GPU fence wake table shared by completion publishers and the guest fence-wait hook.
FenceWakeTable& fence_wake_table() noexcept;

} // namespace host::gfx
