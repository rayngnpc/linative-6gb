#pragma once
// Lock-free WB RAM shadow for Low4G Range C transient descriptor tables.
//
// When Range C (30 MiB transient descriptor table ring) is placed live in Tier-2 ReBAR WC BAR1 VRAM, the game's
// descriptor table builders (`graphics.desc_table_build_gfx` / `graphics.desc_table_build_cmp`) build tables in this
// L1-hot WB shadow and stream strictly ascending 32-byte AVX2 stores to WC BAR1. Host descriptor readers redirect
// Range C addresses into the WB shadow via `descriptor_read_ptr()` in ~3 instructions, performing 0 WC BAR1 CPU reads
// while the GPU keeps 960 GiB/s GDDR7 reads with 0 DMA copies.

#if defined(__x86_64__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

#include "diag/diag.h"
#include "os/thread.h"
#include "os/thread_safety.h"
#include "os/vm.h"

namespace host::gfx::memory {

// Immutable publication snapshot for Range C WB shadow. Lock-free readers load a single atomic pointer so `(lo, size,
// delta)` are never observed torn, and retired snapshots keep their anonymous WB backing mapped until process exit so
// concurrent lock-free readers holding a pointer into `backing` can never SIGSEGV on use-after-`munmap`.
struct RangeCShadowView {
    uint64_t lo = 0;
    uint64_t size = 0;
    int64_t delta = 0;
    // Exact immutable Range C transient-descriptor-table window `[range_c_lo, range_c_hi)` (strictly excludes mutable
    // Range B pass tables when Range B+C share the WB shadow window `[lo, lo + size)`).
    uint64_t range_c_lo = 0;
    uint64_t range_c_hi = 0;
    void* backing = nullptr;
    size_t backing_size = 0;
    RangeCShadowView* next_retired = nullptr;

    bool is_immutable_range_c(uint64_t guest_va, size_t bytes) const noexcept {
        if (range_c_hi <= range_c_lo || bytes > range_c_hi - range_c_lo)
            return false;
        return guest_va >= range_c_lo && guest_va <= range_c_hi - bytes;
    }
};

// Default checking-mode read-time spot-check sampling mask (power-of-two minus 1 -> 1-in-64 reads).
inline constexpr uint32_t kRangeCSpotCheckDefaultMask = 63u;

using RangeCSpotCheckFn = void (*)(const RangeCShadowView* view, uint64_t guest_va, const void* shadow_ptr,
                                   size_t bytes, uint64_t caller_pc) noexcept;
using RangeCLiveReadFn = bool (*)(uint64_t guest_va, void* dst, size_t bytes) noexcept;
using RangeAPrefixSpotCheckFn = void (*)(void* ctx, uint64_t guest_va, size_t bytes) noexcept;

struct RangeCShadow {
    // Low bit (bit 0) of `view_tagged` signals that `prefix_spot_check_fn` is armed; the upper bits hold the
    // aligned `const RangeCShadowView*` pointer. `descriptor_read_ptr()` therefore pays ZERO extra loads on
    // non-Range-B/C descriptor reads when checking mode is off.
    std::atomic<uintptr_t> view_tagged{0};
    // Kept adjacent to `view_tagged` on the same cache line: nullptr when checking mode is off.
    std::atomic<RangeCSpotCheckFn> spot_check_fn{nullptr};
    std::atomic<RangeAPrefixSpotCheckFn> prefix_spot_check_fn{nullptr};
    std::atomic<void*> prefix_spot_check_ctx{nullptr};
    std::atomic<uint32_t> prefix_spot_check_inflight{0};
    std::atomic<bool> descriptor_checking_active{false};
    std::atomic<uint32_t> spot_check_mask{kRangeCSpotCheckDefaultMask};
    std::atomic<uint64_t> spot_checks_run{0};
    std::atomic<uint64_t> spot_check_mismatches{0};
    std::atomic<uint64_t> spot_check_skipped_m3{0};
    // 64-shard per-32-byte-slot spinlock serializing concurrent dual writes (shadow + live WC BAR1) to the same Range
    // B/C descriptor slot (e.g. multiple gfxSubrender_ThreadEntry threads calling 0x144e31bb0 into the same Range B
    // slot).
    static constexpr size_t kWriteLockShards = 64u;
    struct alignas(64) WriteShard {
        std::atomic_flag flag = ATOMIC_FLAG_INIT;
    };
    WriteShard write_shards[kWriteLockShards]{};
    host::os::CheckedMutex mu;
    RangeCShadowView* current HOST_GUARDED_BY(mu) = nullptr;
    RangeCShadowView* retired_head HOST_GUARDED_BY(mu) = nullptr;
};

// Immortal pointer-rooted singleton: avoids static-destruction-order UB against `~g_ctx` (and keeps retired backings
// mapped until OS process teardown so lock-free readers can never fault) while remaining pointer-rooted for LSan.
inline RangeCShadow& range_c_shadow_state() noexcept {
    static RangeCShadow* const s = new RangeCShadow();
    return *s;
}

inline const RangeCShadowView* range_c_shadow_view_of(const RangeCShadow& s) noexcept {
    return reinterpret_cast<const RangeCShadowView*>(s.view_tagged.load(std::memory_order_acquire) & ~uintptr_t(1u));
}

inline void range_c_shadow_publish_view_locked(RangeCShadow& s, const RangeCShadowView* v, bool prefix_on) noexcept
    HOST_REQUIRES(s.mu) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(v) | (prefix_on ? uintptr_t(1u) : uintptr_t(0u));
    s.view_tagged.store(raw, std::memory_order_seq_cst);
}

inline bool range_c_shadow_active() noexcept {
    return range_c_shadow_view_of(range_c_shadow_state()) != nullptr;
}

inline bool is_immutable_range_c(uint64_t guest_va, size_t bytes = 1) noexcept {
    const RangeCShadowView* v = range_c_shadow_view_of(range_c_shadow_state());
    return v && v->is_immutable_range_c(guest_va, bytes);
}

inline void range_c_shadow_set_descriptor_checking(bool on) noexcept {
    range_c_shadow_state().descriptor_checking_active.store(on, std::memory_order_release);
}

inline bool range_c_shadow_descriptor_checking_active() noexcept {
    return range_c_shadow_state().descriptor_checking_active.load(std::memory_order_relaxed);
}

inline bool range_c_shadow_spot_check_active() noexcept {
    return range_c_shadow_state().spot_check_fn.load(std::memory_order_acquire) != nullptr;
}

inline void range_c_shadow_set_spot_check(RangeCSpotCheckFn fn,
                                          uint32_t sample_mask = kRangeCSpotCheckDefaultMask) noexcept {
    RangeCShadow& s = range_c_shadow_state();
    s.spot_check_mask.store(sample_mask, std::memory_order_relaxed);
    s.spot_check_fn.store(fn, std::memory_order_release);
}

inline void range_c_shadow_set_spot_check_mask(uint32_t sample_mask) noexcept {
    range_c_shadow_state().spot_check_mask.store(sample_mask, std::memory_order_relaxed);
}

// Registers or clears the checking-mode Range A prefix parity spot-check callback invoked on non-Range-B/C
// `descriptor_read_ptr()` reads. Clearing Dekker-drains any in-flight callback so owner teardown can never UAF.
inline void range_a_prefix_set_spot_check(RangeAPrefixSpotCheckFn fn, void* ctx) noexcept {
    RangeCShadow& s = range_c_shadow_state();
    host::os::CheckedLockGuard lk(s.mu);
    if (!fn || !ctx) {
        range_c_shadow_publish_view_locked(s, s.current, false);
        s.prefix_spot_check_fn.store(nullptr, std::memory_order_seq_cst);
        s.prefix_spot_check_ctx.store(nullptr, std::memory_order_seq_cst);
        while (s.prefix_spot_check_inflight.load(std::memory_order_seq_cst) != 0u) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
        return;
    }
    s.prefix_spot_check_ctx.store(ctx, std::memory_order_seq_cst);
    s.prefix_spot_check_fn.store(fn, std::memory_order_seq_cst);
    range_c_shadow_publish_view_locked(s, s.current, true);
}

inline void range_a_prefix_clear_spot_check_if_owner(void* ctx) noexcept {
    if (!ctx)
        return;
    RangeCShadow& s = range_c_shadow_state();
    host::os::CheckedLockGuard lk(s.mu);
    if (s.prefix_spot_check_ctx.load(std::memory_order_acquire) != ctx)
        return;
    range_c_shadow_publish_view_locked(s, s.current, false);
    s.prefix_spot_check_fn.store(nullptr, std::memory_order_seq_cst);
    s.prefix_spot_check_ctx.store(nullptr, std::memory_order_seq_cst);
    while (s.prefix_spot_check_inflight.load(std::memory_order_seq_cst) != 0u) {
#if defined(__x86_64__)
        _mm_pause();
#endif
    }
}

[[gnu::noinline]] inline void range_a_prefix_spot_check_cold(RangeCShadow& s, uint64_t guest_va,
                                                             size_t bytes) noexcept {
    if (!guest_va || bytes == 0)
        return;
    s.prefix_spot_check_inflight.fetch_add(1, std::memory_order_seq_cst);
    const RangeAPrefixSpotCheckFn fn = s.prefix_spot_check_fn.load(std::memory_order_seq_cst);
    void* const ctx = s.prefix_spot_check_ctx.load(std::memory_order_seq_cst);
    if (fn && ctx)
        fn(ctx, guest_va, bytes);
    s.prefix_spot_check_inflight.fetch_sub(1, std::memory_order_release);
}

// Verifies up to 32 bytes of `shadow_ptr` against live BAR1 at `guest_va`. Uses before/after shadow reads and a
// 2-retry confirm pass on initial mismatch so a concurrent writer updating shadow->live (or a draining WC store)
// never false-alarms. Emits `mem.range_c_shadow_mismatch` via `DIAG(...)` on confirmed divergence.
[[gnu::noinline]] inline void range_c_shadow_verify_slot(const RangeCShadowView* v, uint64_t guest_va,
                                                         const void* shadow_ptr, size_t bytes,
                                                         RangeCLiveReadFn live_read = nullptr,
                                                         uint64_t caller_pc = 0) noexcept {
    if (!v || !shadow_ptr || bytes == 0)
        return;
    RangeCShadow& s = range_c_shadow_state();
    const size_t check_bytes = std::min<size_t>(bytes, 32u);
    alignas(32) uint8_t shadow_pre[32]{};
    alignas(32) uint8_t live[32]{};
    alignas(32) uint8_t shadow_post[32]{};

    auto read_once = [&]() noexcept -> int {
        if (range_c_shadow_view_of(s) != v)
            return -1;
        std::memcpy(shadow_pre, shadow_ptr, check_bytes);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (live_read) {
            if (!live_read(guest_va, live, check_bytes))
                return -1;
        } else {
            std::memcpy(live, reinterpret_cast<const void*>(guest_va), check_bytes);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (range_c_shadow_view_of(s) != v)
            return -1;
        std::memcpy(shadow_post, shadow_ptr, check_bytes);
        if (std::memcmp(shadow_pre, shadow_post, check_bytes) != 0)
            return -1; // concurrent write mutated shadow during check
        return (std::memcmp(shadow_pre, live, check_bytes) == 0) ? 0 : 1;
    };

    int res = read_once();
    if (res < 0)
        return;
    s.spot_checks_run.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(res == 0, 1))
        return;

    // Rare mismatch confirm pass: fence + yield twice so a concurrent hooked writer preempted between
    // `memcpy(shadow)` and `memcpy(live)` (or a buffered WC store draining to BAR1) resolves without false-alarming.
    alignas(32) uint8_t first_shadow[32]{};
    std::memcpy(first_shadow, shadow_pre, check_bytes);
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        os::yield_thread();
        res = read_once();
        if (res <= 0)
            return;
        if (std::memcmp(first_shadow, shadow_pre, check_bytes) != 0)
            return;
    }

    s.spot_check_mismatches.fetch_add(1, std::memory_order_relaxed);
    const uint64_t slot = (guest_va - v->lo) / 32u;
    size_t diff_off = 0;
    while (diff_off < check_bytes && shadow_pre[diff_off] == live[diff_off])
        ++diff_off;
    const size_t w_off = (diff_off & ~size_t(3u));
    const size_t w_len = (w_off < check_bytes) ? std::min<size_t>(4u, check_bytes - w_off) : 0u;
    uint32_t shadow_w0 = 0;
    uint32_t live_w0 = 0;
    if (w_len) {
        std::memcpy(&shadow_w0, shadow_pre + w_off, w_len);
        std::memcpy(&live_w0, live + w_off, w_len);
    }
    uint32_t sw[8]{}, lw[8]{};
    std::memcpy(sw, shadow_pre, check_bytes);
    std::memcpy(lw, live, check_bytes);
    DIAG(mem_range_c_shadow_mismatch,
         "va=0x%llx slot=%llu bytes=%zu diff_off=%zu shadow_w0=0x%08x live_w0=0x%08x caller=0x%llx "
         "s=%08x_%08x_%08x_%08x l=%08x_%08x_%08x_%08x",
         static_cast<unsigned long long>(guest_va), static_cast<unsigned long long>(slot), check_bytes, diff_off,
         shadow_w0, live_w0, static_cast<unsigned long long>(caller_pc), sw[0], sw[1], sw[2], sw[3], lw[0], lw[1],
         lw[2], lw[3]);
}

inline void range_c_shadow_spot_check_direct(const RangeCShadowView* v, uint64_t guest_va, const void* shadow_ptr,
                                             size_t bytes, uint64_t caller_pc) noexcept {
    range_c_shadow_verify_slot(v, guest_va, shadow_ptr, bytes, nullptr, caller_pc);
}

[[gnu::noinline]] inline void range_c_shadow_spot_check_cold(const RangeCShadow& s, const RangeCShadowView* v,
                                                             uint64_t guest_va, const void* shadow_ptr, size_t bytes,
                                                             uint64_t caller_pc) noexcept {
    const RangeCSpotCheckFn fn = s.spot_check_fn.load(std::memory_order_acquire);
    if (!fn || bytes == 0)
        return;
    const uint32_t mask = s.spot_check_mask.load(std::memory_order_relaxed);
    thread_local uint32_t t_sample_ctr = 0;
    if ((t_sample_ctr++ & mask) != 0)
        return;
    fn(v, guest_va, shadow_ptr, bytes, caller_pc);
}

// Serializes concurrent dual writes (`shadow` + live WC BAR1) targeting overlapping 32-byte slots in Range B/C so a
// slower WC BAR1 store from an earlier thread can never overwrite live BAR1 behind a newer thread's shadow update.
// Acquires shards in strictly ascending index order (deadlock-free for multi-slot spans; single shard for <= 32 B).
struct RangeCShadowWriteGuard {
    RangeCShadow* state = nullptr;
    uint64_t mask = 0;

    [[gnu::noinline]] static void lock_shard_slow(RangeCShadow::WriteShard& shard) noexcept {
        unsigned spins = 0;
        for (;;) {
            if (spins < 64u) {
                ++spins;
#if defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                os::yield_thread();
            }
            if (!shard.flag.test_and_set(std::memory_order_acquire))
                return;
        }
    }

    static void lock_shard(RangeCShadow::WriteShard& shard) noexcept {
        if (__builtin_expect(shard.flag.test_and_set(std::memory_order_acquire), 0))
            lock_shard_slow(shard);
    }

    [[gnu::noinline]] void lock_multi_slow(uint64_t first, uint64_t last) noexcept {
        RangeCShadow& s = *state;
        const uint64_t count = last - first + 1u;
        if (count >= RangeCShadow::kWriteLockShards) {
            mask = ~0ull;
        } else {
            for (uint64_t i = 0; i < count; ++i)
                mask |= 1ull << ((first + i) & (RangeCShadow::kWriteLockShards - 1u));
        }
        uint64_t m = mask;
        while (m) {
            const unsigned idx = static_cast<unsigned>(__builtin_ctzll(m));
            m &= m - 1u;
            lock_shard(s.write_shards[idx]);
        }
    }

    [[gnu::noinline]] void unlock_multi_slow() noexcept {
        RangeCShadow& s = *state;
        uint64_t m = mask;
        while (m) {
            const unsigned idx = static_cast<unsigned>(__builtin_ctzll(m));
            m &= m - 1u;
            s.write_shards[idx].flag.clear(std::memory_order_release);
        }
    }

    [[gnu::always_inline]] RangeCShadowWriteGuard(uint64_t guest_va, size_t bytes) noexcept {
        if (__builtin_expect(!bytes, 0))
            return;
        const uint64_t first = guest_va >> 5;
        const uint64_t last = (guest_va + bytes - 1u) >> 5;
        RangeCShadow& s = range_c_shadow_state();
        state = &s;
        if (__builtin_expect(first == last, 1)) {
            const unsigned idx = static_cast<unsigned>(first & (RangeCShadow::kWriteLockShards - 1u));
            mask = 1ull << idx;
            lock_shard(s.write_shards[idx]);
            return;
        }
        lock_multi_slow(first, last);
    }
    [[gnu::always_inline]] ~RangeCShadowWriteGuard() noexcept {
        if (__builtin_expect(!mask, 0))
            return;
#if defined(__x86_64__)
        // A plain WB release store (`flag.clear`) does NOT drain x86-64 Write-Combining Buffers (WCBs); without
        // SFENCE before unlock, Core 1's older WC BAR1 store can evict over PCIe AFTER Core 2's newer store to the
        // same Range B/C slot, leaving shadow != live BAR1.
        _mm_sfence();
#endif
        if (__builtin_expect((mask & (mask - 1u)) == 0, 1)) {
            state->write_shards[static_cast<unsigned>(__builtin_ctzll(mask))].flag.clear(std::memory_order_release);
            return;
        }
        unlock_multi_slow();
    }
    RangeCShadowWriteGuard(const RangeCShadowWriteGuard&) = delete;
    RangeCShadowWriteGuard& operator=(const RangeCShadowWriteGuard&) = delete;
};

// Checking-mode-only guard for non-Range-B/C descriptor writes: inert (1 relaxed load, 0 locks) when checking is off,
// and shares `RangeCShadow::write_shards` when checking is on so concurrent descriptor scans never decode torn words.
struct DescriptorCheckingWriteGuard {
    RangeCShadow* state = nullptr;
    uint64_t mask = 0;

    [[gnu::noinline]] void lock_checking_slow(RangeCShadow& s, uint64_t guest_va, size_t bytes) noexcept {
        const uint64_t first = guest_va >> 5;
        const uint64_t last = (guest_va + bytes - 1u) >> 5;
        state = &s;
        if (__builtin_expect(first == last, 1)) {
            const unsigned idx = static_cast<unsigned>(first & (RangeCShadow::kWriteLockShards - 1u));
            mask = 1ull << idx;
            RangeCShadowWriteGuard::lock_shard(s.write_shards[idx]);
            return;
        }
        const uint64_t count = last - first + 1u;
        if (count >= RangeCShadow::kWriteLockShards) {
            mask = ~0ull;
        } else {
            for (uint64_t i = 0; i < count; ++i)
                mask |= 1ull << ((first + i) & (RangeCShadow::kWriteLockShards - 1u));
        }
        uint64_t m = mask;
        while (m) {
            const unsigned idx = static_cast<unsigned>(__builtin_ctzll(m));
            m &= m - 1u;
            RangeCShadowWriteGuard::lock_shard(s.write_shards[idx]);
        }
    }

    [[gnu::always_inline]] DescriptorCheckingWriteGuard(uint64_t guest_va, size_t bytes) noexcept {
        RangeCShadow& s = range_c_shadow_state();
        if (__builtin_expect(!s.descriptor_checking_active.load(std::memory_order_relaxed) || !bytes, 1))
            return;
        lock_checking_slow(s, guest_va, bytes);
    }
    [[gnu::noinline]] void unlock_checking_slow() noexcept {
        RangeCShadow& s = *state;
        uint64_t m = mask;
        if (__builtin_expect((m & (m - 1u)) == 0, 1)) {
            s.write_shards[static_cast<unsigned>(__builtin_ctzll(m))].flag.clear(std::memory_order_release);
            return;
        }
        while (m) {
            const unsigned idx = static_cast<unsigned>(__builtin_ctzll(m));
            m &= m - 1u;
            s.write_shards[idx].flag.clear(std::memory_order_release);
        }
    }
    [[gnu::always_inline]] ~DescriptorCheckingWriteGuard() noexcept {
        if (__builtin_expect(!mask, 1))
            return;
        unlock_checking_slow();
    }
    DescriptorCheckingWriteGuard(const DescriptorCheckingWriteGuard&) = delete;
    DescriptorCheckingWriteGuard& operator=(const DescriptorCheckingWriteGuard&) = delete;
};

// Result of a single-load Range B/C WB shadow write lookup: carries both the writable WB shadow pointer and whether
// `[guest_va, guest_va + bytes)` lies strictly inside immutable per-thread Range C (`[range_c_lo, range_c_hi)`).
struct RangeCShadowWriteTarget {
    uint8_t* shadow = nullptr;
    bool immutable_rc = false;
};

// Single-load Range B/C WB shadow lookup for descriptor writers: returns `{guest_va + delta, is_immutable_range_c}`
// if `[guest_va, guest_va + bytes)` lies inside the active shadow window `[lo, lo + size)`, else `{nullptr, false}`.
inline RangeCShadowWriteTarget range_c_shadow_write_target(uint64_t guest_va, size_t bytes) noexcept {
    const RangeCShadowView* v = range_c_shadow_view_of(range_c_shadow_state());
    if (__builtin_expect(!v, 0))
        return {};
    const uint64_t off = guest_va - v->lo;
    if (off < v->size && bytes <= v->size - off) {
        auto* ptr = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(guest_va + static_cast<uint64_t>(v->delta)));
        return {ptr, v->is_immutable_range_c(guest_va, bytes)};
    }
    return {};
}

// Returns `guest_va + delta` (writable WB shadow pointer) if `[guest_va, guest_va + bytes)` lies inside the active
// Range C window `[lo, lo + size)`, otherwise `nullptr`.
inline uint8_t* range_c_shadow_write_ptr(uint64_t guest_va, size_t bytes) noexcept {
    return range_c_shadow_write_target(guest_va, bytes).shadow;
}

// Synchronized checking-mode descriptor slot snapshot: acquires the 32-byte slot's shard lock (shared with
// `RangeCShadowWriteGuard` and `DescriptorCheckingWriteGuard`) and copies `dword_count` dwords atomically relative to
// descriptor writers so checking-mode scans never decode torn BDAs or image indices.
inline void descriptor_snapshot_words(const uint32_t* slot_base, uint32_t* out_words, size_t dword_count) noexcept {
    if (!slot_base || !out_words || !dword_count)
        return;
    const uint64_t slot_va = reinterpret_cast<uintptr_t>(slot_base);
    const size_t bytes = dword_count * sizeof(uint32_t);
    RangeCShadowWriteGuard lk(slot_va, bytes);
    const uint8_t* sp = range_c_shadow_write_ptr(slot_va, bytes);
    std::memcpy(out_words, sp ? static_cast<const void*>(sp) : static_cast<const void*>(slot_base), bytes);
}

// Fast 3-instruction descriptor read redirection: if `[guest_ptr, guest_ptr + bytes)` lies inside the active
// live-ReBAR WB shadow window (Range B+C when Range B is live in ReBAR, or Range C alone) `[lo, lo + size)`, returns
// the WB shadow pointer (`guest_ptr + delta`); otherwise returns `guest_ptr` (Range A is already WB-cached `memfd`).
// In checking mode, bit 0 of `view_tagged` dispatches Range A prefix spot-checks with zero extra loads when off.
inline const void* descriptor_read_ptr(const void* guest_ptr, size_t bytes = 4) noexcept {
    RangeCShadow& s = range_c_shadow_state();
    const uintptr_t raw = s.view_tagged.load(std::memory_order_acquire);
    const auto* v = reinterpret_cast<const RangeCShadowView*>(raw & ~uintptr_t(1u));
    if (__builtin_expect(v != nullptr, 1)) {
        const uint64_t p = reinterpret_cast<uintptr_t>(guest_ptr);
        const uint64_t off = p - v->lo;
        if (off < v->size && bytes <= v->size - off) {
            const void* shadow_ptr =
                reinterpret_cast<const void*>(static_cast<uintptr_t>(p + static_cast<uint64_t>(v->delta)));
            if (__builtin_expect(s.spot_check_fn.load(std::memory_order_relaxed) != nullptr, 0))
                range_c_shadow_spot_check_cold(s, v, p, shadow_ptr, bytes,
                                               reinterpret_cast<uintptr_t>(__builtin_return_address(0)));
            return shadow_ptr;
        }
    }
    if (__builtin_expect((raw & uintptr_t(1u)) != 0u, 0))
        range_a_prefix_spot_check_cold(s, reinterpret_cast<uintptr_t>(guest_ptr), bytes);
    return guest_ptr;
}

inline void range_c_shadow_unregister() noexcept {
    RangeCShadow& s = range_c_shadow_state();
    host::os::CheckedLockGuard lk(s.mu);
    s.spot_check_fn.store(nullptr, std::memory_order_release);
    if (RangeCShadowView* old = s.current) {
        const bool p_on = s.prefix_spot_check_fn.load(std::memory_order_relaxed) != nullptr;
        range_c_shadow_publish_view_locked(s, nullptr, p_on);
        s.current = nullptr;
        old->next_retired = s.retired_head;
        s.retired_head = old;
    }
}

using RangeCShadowSeedFn = void (*)(uint8_t* dst, uint64_t size, void* ctx);

// Registers the WB shadow covering `[lo, lo + size)` (unconditionally enabled for ReBAR FrameArena).
// `[range_c_lo, range_c_lo + range_c_size)` records the exact immutable Range C transient descriptor ring strictly
// excluding mutable Range B pass tables (0/0 disables immutable-Range-C fast paths).
inline bool range_c_shadow_register(uint64_t lo, uint64_t size, RangeCShadowSeedFn seed = nullptr,
                                    void* seed_ctx = nullptr, uint64_t range_c_lo = 0,
                                    uint64_t range_c_size = 0) noexcept {
    if (!lo || !size || lo > UINT64_MAX - size)
        return false;
    uint64_t rc_lo = 0;
    uint64_t rc_hi = 0;
    if (range_c_size != 0) {
        if (range_c_lo < lo || range_c_lo > UINT64_MAX - range_c_size || range_c_lo - lo > size ||
            range_c_size > size - (range_c_lo - lo))
            return false;
        rc_lo = range_c_lo;
        rc_hi = range_c_lo + range_c_size;
    }
    RangeCShadow& s = range_c_shadow_state();
    host::os::CheckedLockGuard lk(s.mu);
    auto retire_current = [&]() HOST_REQUIRES(s.mu) noexcept {
        if (RangeCShadowView* old = s.current) {
            const bool p_on = s.prefix_spot_check_fn.load(std::memory_order_relaxed) != nullptr;
            range_c_shadow_publish_view_locked(s, nullptr, p_on);
            s.current = nullptr;
            old->next_retired = s.retired_head;
            s.retired_head = old;
        }
    };
    void* mem = os::map_zeroed(size);
    if (!mem) {
        retire_current();
        return false;
    }
    if (seed)
        seed(static_cast<uint8_t*>(mem), size, seed_ctx);
    const int64_t d = static_cast<int64_t>(reinterpret_cast<uintptr_t>(mem) - lo);
    auto* next =
        new (std::nothrow) RangeCShadowView{lo, size, d, rc_lo, rc_hi, mem, static_cast<size_t>(size), nullptr};
    if (!next) {
        os::unmap(mem, size);
        retire_current();
        return false;
    }
    RangeCShadowView* old = s.current;
    s.current = next;
    const bool p_on = s.prefix_spot_check_fn.load(std::memory_order_relaxed) != nullptr;
    range_c_shadow_publish_view_locked(s, next, p_on);
    if (old) {
        old->next_retired = s.retired_head;
        s.retired_head = old;
    }
    return true;
}

struct ScopedRangeCShadow {
    bool active = false;
    ScopedRangeCShadow(uint64_t lo, uint64_t size) noexcept
        : active(range_c_shadow_register(lo, size, nullptr, nullptr, lo, size)) {}
    ScopedRangeCShadow(uint64_t lo, uint64_t size, uint64_t range_c_lo, uint64_t range_c_size) noexcept
        : active(range_c_shadow_register(lo, size, nullptr, nullptr, range_c_lo, range_c_size)) {}
    ~ScopedRangeCShadow() noexcept {
        if (active)
            range_c_shadow_unregister();
    }
    ScopedRangeCShadow(const ScopedRangeCShadow&) = delete;
    ScopedRangeCShadow& operator=(const ScopedRangeCShadow&) = delete;
};

} // namespace host::gfx::memory
