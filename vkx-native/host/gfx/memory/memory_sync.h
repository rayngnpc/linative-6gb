// Synchronization, atomic bitset, and thread-local scope-tag primitives for GpuMemory internals.

#pragma once

#include "gfx/memory/gpu_memory.h"
#include "os/clock.h"
#include "os/thread_safety.h"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

namespace host::gfx::memory {

constexpr uint64_t kPage = host::mem::kPageSize; // 64 KiB: frames, sparse pages, video-memory pages
constexpr uint64_t kSub = 0x1000;                // 4 KiB: validity and guard granule
constexpr uint32_t kSubs = kPage / kSub;

inline uint64_t now_ns() {
    return os::mono_ns();
}

inline uint64_t cpu_ns() {
    return os::thread_cpu_ns();
}

inline void atomic_max_relaxed(std::atomic<uint64_t>& target, uint64_t v) noexcept {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (v > cur && !target.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

// Per console frame (index = frame id >> 4). Zero-initialised by the reservation.
// Single-writer (strictly under Impl::state_mu) 16-bit mask with lock-free acquire reads for Close-thread view fast
// paths. `|=`, `&=` and `=` perform relaxed loads followed by release stores and must NEVER be called without state_mu.
struct AtomicMask16 {
    std::atomic<uint16_t> bits{0};
    AtomicMask16() = default;
    AtomicMask16(const AtomicMask16& o) noexcept : bits(o.bits.load(std::memory_order_relaxed)) {}
    AtomicMask16& operator=(const AtomicMask16& o) noexcept {
        bits.store(o.bits.load(std::memory_order_relaxed), std::memory_order_release);
        return *this;
    }
    uint16_t load_acquire() const noexcept { return bits.load(std::memory_order_acquire); }
    operator uint16_t() const noexcept { return bits.load(std::memory_order_relaxed); }
    AtomicMask16& operator=(uint16_t v) noexcept {
        bits.store(v, std::memory_order_release);
        return *this;
    }
    AtomicMask16& operator|=(uint16_t m) noexcept {
        bits.store(static_cast<uint16_t>(bits.load(std::memory_order_relaxed) | m), std::memory_order_release);
        return *this;
    }
    AtomicMask16& operator&=(uint16_t m) noexcept {
        bits.store(static_cast<uint16_t>(bits.load(std::memory_order_relaxed) & m), std::memory_order_release);
        return *this;
    }
};

// Fixed-size lock-free atomic bitset (allocated once before RegionState is published in Impl::table).
struct AtomicBitset {
    std::unique_ptr<std::atomic<uint64_t>[]> words;
    size_t word_count = 0;
    uint64_t bit_count = 0;
    bool touched = false; // mutated under state_mu for O(1) skip when no bit was ever set

    void init(uint64_t nbits) {
        if (!words && nbits) {
            bit_count = nbits;
            word_count = static_cast<size_t>((nbits + 63) / 64);
            words = std::make_unique<std::atomic<uint64_t>[]>(word_count);
            for (size_t i = 0; i < word_count; ++i)
                words[i].store(0, std::memory_order_relaxed);
        }
    }
    bool contains(uint64_t idx) const noexcept {
        const size_t w = static_cast<size_t>(idx >> 6);
        return words && idx < bit_count && ((words[w].load(std::memory_order_acquire) >> (idx & 63)) & 1ull) != 0;
    }
    // Inclusive [i0..i1].
    bool all(uint64_t i0, uint64_t i1) const noexcept {
        if (!words || i1 < i0 || i1 >= bit_count)
            return false;
        const size_t w0 = static_cast<size_t>(i0 >> 6);
        const size_t w1 = static_cast<size_t>(i1 >> 6);
        if (w0 == w1) {
            const uint64_t count = i1 - i0 + 1;
            const uint64_t mask = (count == 64) ? ~0ull : (((1ull << count) - 1ull) << (i0 & 63));
            return (words[w0].load(std::memory_order_acquire) & mask) == mask;
        }
        const uint64_t m0 = ~0ull << (i0 & 63);
        if ((words[w0].load(std::memory_order_acquire) & m0) != m0)
            return false;
        for (size_t w = w0 + 1; w < w1; ++w)
            if (words[w].load(std::memory_order_acquire) != ~0ull)
                return false;
        const uint64_t tail = (i1 & 63) + 1;
        const uint64_t m1 = (tail == 64) ? ~0ull : ((1ull << tail) - 1ull);
        return (words[w1].load(std::memory_order_acquire) & m1) == m1;
    }
    void set(uint64_t idx) noexcept {
        if (words && idx < bit_count) {
            touched = true;
            const size_t w = static_cast<size_t>(idx >> 6);
            words[w].fetch_or(1ull << (idx & 63), std::memory_order_release);
        }
    }
    void clear(uint64_t idx) noexcept {
        if (words && idx < bit_count) {
            const size_t w = static_cast<size_t>(idx >> 6);
            words[w].fetch_and(~(1ull << (idx & 63)), std::memory_order_release);
        }
    }
    bool any_in_subpage_group(uint64_t page) const noexcept {
        const uint64_t s0 = page * kSubs;
        if (!words || !touched || s0 + kSubs > bit_count)
            return false;
        const size_t w = static_cast<size_t>(s0 >> 6);
        const uint64_t shift = s0 & 63; // always 0, 16, 32, or 48 since kSubs == 16
        return ((words[w].load(std::memory_order_relaxed) >> shift) & 0xffffull) != 0;
    }
    void clear_subpage_group(uint64_t page) noexcept {
        const uint64_t s0 = page * kSubs;
        if (!words || !touched || s0 + kSubs > bit_count)
            return;
        const size_t w = static_cast<size_t>(s0 >> 6);
        const uint64_t shift = s0 & 63; // always 0, 16, 32, or 48 since kSubs == 16
        if (((words[w].load(std::memory_order_relaxed) >> shift) & 0xffffull) != 0)
            words[w].fetch_and(~(0xffffull << shift), std::memory_order_release);
    }
};

// DMA copy from a frame-file staging chunk directly into a Tier 3 VRAM mirror (or Ranges A+B slice of unified A-E).
// A publication can enqueue several kinds of copy or call through a nested repair.
inline thread_local UploadSource current_upload_source = UploadSource::Other;
struct UploadOrigin {
    UploadSource previous;
    explicit UploadOrigin(UploadSource source) : previous(current_upload_source) { current_upload_source = source; }
    ~UploadOrigin() { current_upload_source = previous; }
};

inline thread_local RawViewCaller current_raw_view_caller = RawViewCaller::Unset;
struct RawViewCallerScope {
    RawViewCaller previous;
    explicit RawViewCallerScope(RawViewCaller caller) noexcept : previous(current_raw_view_caller) {
        current_raw_view_caller = caller;
    }
    ~RawViewCallerScope() noexcept { current_raw_view_caller = previous; }
};

inline thread_local UploadReason current_upload_reason = UploadReason::Other;
struct UploadReasonScope {
    UploadReason previous;
    explicit UploadReasonScope(UploadReason reason) noexcept : previous(current_upload_reason) {
        current_upload_reason = reason;
    }
    ~UploadReasonScope() noexcept { current_upload_reason = previous; }
};

inline thread_local StateMuHolder current_state_mu_holder = StateMuHolder::Other;
struct StateMuTagScope {
    StateMuHolder previous;
    explicit StateMuTagScope(StateMuHolder holder) noexcept : previous(current_state_mu_holder) {
        current_state_mu_holder = holder;
    }
    ~StateMuTagScope() noexcept { current_state_mu_holder = previous; }
    StateMuTagScope(const StateMuTagScope&) = delete;
    StateMuTagScope& operator=(const StateMuTagScope&) = delete;
};

// Instrumented lockable mutex wrapping `std::mutex` directly so EVERY `state_mu` acquisition (including direct
// `StateLockGuard`/`StateLock`, `lk.unlock()`/`lk.lock()`, and `StateCondVar::wait()`) accurately measures
// ONLY true lock-held time, with a single predicted-not-taken relaxed bool check when `trace_memory_diag` is OFF.
class HOST_CAPABILITY("mutex") InstrumentedMutex {
  public:
    struct HolderStat {
        std::atomic<uint64_t> acquires{0};
        std::atomic<uint64_t> wait_ns{0};
        std::atomic<uint64_t> hold_ns{0};
        std::atomic<uint64_t> max_hold_ns{0};
    };

    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    void lock() HOST_ACQUIRE() HOST_NO_THREAD_SAFETY_ANALYSIS {
        if (__builtin_expect(!enabled_.load(std::memory_order_relaxed), 1)) {
            mu_.lock();
            held_timed_ = false;
            return;
        }
        const StateMuHolder h = current_state_mu_holder;
        const uint64_t t0 = now_ns();
        mu_.lock();
        const uint64_t t1 = now_ns();
        held_timed_ = true;
        held_holder_ = h;
        held_since_ns_ = t1;
        auto& s = stats_[static_cast<size_t>(h)];
        s.acquires.fetch_add(1, std::memory_order_relaxed);
        s.wait_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    }

    bool try_lock() HOST_TRY_ACQUIRE(true) HOST_NO_THREAD_SAFETY_ANALYSIS {
        if (__builtin_expect(!enabled_.load(std::memory_order_relaxed), 1)) {
            if (!mu_.try_lock())
                return false;
            held_timed_ = false;
            return true;
        }
        const StateMuHolder h = current_state_mu_holder;
        if (!mu_.try_lock())
            return false;
        const uint64_t t1 = now_ns();
        held_timed_ = true;
        held_holder_ = h;
        held_since_ns_ = t1;
        stats_[static_cast<size_t>(h)].acquires.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    void unlock() noexcept HOST_RELEASE() HOST_NO_THREAD_SAFETY_ANALYSIS {
        if (__builtin_expect(held_timed_, 0)) {
            const uint64_t held = now_ns() - held_since_ns_;
            const StateMuHolder h = held_holder_;
            held_timed_ = false;
            mu_.unlock();
            auto& s = stats_[static_cast<size_t>(h)];
            s.hold_ns.fetch_add(held, std::memory_order_relaxed);
            atomic_max_relaxed(s.max_hold_ns, held);
            return;
        }
        mu_.unlock();
    }

    void add_wait_ns(uint64_t ns) const noexcept {
        if (!ns || __builtin_expect(!enabled_.load(std::memory_order_relaxed), 1))
            return;
        stats_[static_cast<size_t>(current_state_mu_holder)].wait_ns.fetch_add(ns, std::memory_order_relaxed);
    }

    // Called exclusively by StateCondVar while the calling thread owns `mu_`.
    void note_unlock_for_cv() noexcept HOST_REQUIRES(this) {
        if (__builtin_expect(held_timed_, 0)) {
            const uint64_t held = now_ns() - held_since_ns_;
            const StateMuHolder h = held_holder_;
            held_timed_ = false;
            auto& s = stats_[static_cast<size_t>(h)];
            s.hold_ns.fetch_add(held, std::memory_order_relaxed);
            atomic_max_relaxed(s.max_hold_ns, held);
        }
    }

    void note_reacquired_after_cv() noexcept HOST_REQUIRES(this) {
        if (__builtin_expect(!enabled_.load(std::memory_order_relaxed), 1)) {
            held_timed_ = false;
            return;
        }
        const StateMuHolder h = current_state_mu_holder;
        held_timed_ = true;
        held_holder_ = h;
        held_since_ns_ = now_ns();
        stats_[static_cast<size_t>(h)].acquires.fetch_add(1, std::memory_order_relaxed);
    }

    std::mutex& raw_mutex() noexcept { return mu_; }
    const HolderStat& stat(StateMuHolder h) const noexcept { return stats_[static_cast<size_t>(h)]; }
    const InstrumentedMutex& operator!() const noexcept { return *this; }

  private:
    std::mutex mu_;
    std::atomic<bool> enabled_{false};
    // Guarded by `this` (only accessed by the single thread currently holding `mu_`).
    bool held_timed_ HOST_GUARDED_BY(this) = false;
    StateMuHolder held_holder_ HOST_GUARDED_BY(this) = StateMuHolder::Other;
    uint64_t held_since_ns_ HOST_GUARDED_BY(this) = 0;
    mutable HolderStat stats_[static_cast<size_t>(StateMuHolder::Count)]{};
};

class HOST_SCOPED_CAPABILITY StateLockGuard {
  public:
    explicit StateLockGuard(InstrumentedMutex& mu) HOST_ACQUIRE(mu) : mu_(mu) { mu_.lock(); }
    ~StateLockGuard() HOST_RELEASE() { mu_.unlock(); }

    StateLockGuard(const StateLockGuard&) = delete;
    StateLockGuard& operator=(const StateLockGuard&) = delete;

  private:
    InstrumentedMutex& mu_;
};

class HOST_SCOPED_CAPABILITY StateLock {
  public:
    explicit StateLock(InstrumentedMutex& mu) HOST_ACQUIRE(mu) : lock_(mu) {}
    StateLock(InstrumentedMutex& mu, std::adopt_lock_t) HOST_REQUIRES(mu) : lock_(mu, std::adopt_lock) {}
    ~StateLock() HOST_RELEASE() {
        if (lock_.owns_lock())
            lock_.unlock();
    }

    StateLock(const StateLock&) = delete;
    StateLock& operator=(const StateLock&) = delete;

    void lock() HOST_ACQUIRE() { lock_.lock(); }
    bool try_lock() HOST_TRY_ACQUIRE(true) { return lock_.try_lock(); }
    void unlock() HOST_RELEASE() { lock_.unlock(); }
    // Temporarily release/reacquire a caller-owned StateLock& inside a HOST_REQUIRES(mu) helper so Clang tracks the
    // exact off-lock window against `mu` and verifies `mu` is re-held on every return path.
    void unlock_for(InstrumentedMutex& mu) HOST_RELEASE(mu) HOST_NO_THREAD_SAFETY_ANALYSIS {
        assert(lock_.mutex() == &mu);
        lock_.unlock();
    }
    void lock_for(InstrumentedMutex& mu) HOST_ACQUIRE(mu) HOST_NO_THREAD_SAFETY_ANALYSIS {
        assert(lock_.mutex() == &mu);
        lock_.lock();
    }
    bool owns_lock() const noexcept { return lock_.owns_lock(); }
    InstrumentedMutex* mutex() const noexcept { return lock_.mutex(); }

  private:
    std::unique_lock<InstrumentedMutex> lock_;
};

// Thin condition-variable wrapper over `std::condition_variable` paired with `InstrumentedMutex` so time spent asleep
// inside `wait()` is never counted as `state_mu` hold time, with zero extra mutex overhead vs condition_variable_any.
class StateCondVar {
  public:
    void notify_one() noexcept { cv_.notify_one(); }
    void notify_all() noexcept { cv_.notify_all(); }

    void wait(StateLock& lk) HOST_NO_THREAD_SAFETY_ANALYSIS {
        InstrumentedMutex* m = lk.mutex();
        m->note_unlock_for_cv();
        std::unique_lock<std::mutex> raw(m->raw_mutex(), std::adopt_lock);
        ReattachGuard reattach{raw, m};
        cv_.wait(raw);
    }

    template <typename Pred> void wait(StateLock& lk, Pred pred) HOST_NO_THREAD_SAFETY_ANALYSIS {
        if (pred())
            return;
        InstrumentedMutex* m = lk.mutex();
        m->note_unlock_for_cv();
        std::unique_lock<std::mutex> raw(m->raw_mutex(), std::adopt_lock);
        ReattachGuard reattach{raw, m};
        cv_.wait(raw, pred);
    }

  private:
    // Guarantees raw_mutex ownership is always returned to StateLock even if pred() throws after wakeup, preventing
    // ~unique_lock() + ~StateLock() from double-unlocking InstrumentedMutex::mu_.
    struct ReattachGuard {
        std::unique_lock<std::mutex>& raw;
        InstrumentedMutex* m;
        ~ReattachGuard() noexcept HOST_NO_THREAD_SAFETY_ANALYSIS {
            if (raw.owns_lock()) {
                (void)raw.release();
                m->note_reacquired_after_cv();
            }
        }
    };

    std::condition_variable cv_;
};

} // namespace host::gfx::memory
