// Waiting on a 32-bit word in memory, the primitive host locks and events park on (Linux futex; Windows
// WaitOnAddress).
#pragma once

#include <atomic>
#include <cstdint>

namespace host::os {

// Blocks while word == expected, until woken, `timeout_ns` passes (0: no limit) or spuriously. The caller rechecks.
void wait_u32(const std::atomic<uint32_t>& word, uint32_t expected, uint64_t timeout_ns);
// Wakes one, or every, or up to `count` threads waiting on `word`.
void wake_one(const std::atomic<uint32_t>& word);
void wake_all(const std::atomic<uint32_t>& word);
void wake_n(const std::atomic<uint32_t>& word, int count);

enum class WaitResult : uint8_t { woken, timed_out };
// Blocks while word == expected until woken, spuriously woken, or monotonic clock reaches `deadline_ns` (0: infinite).
WaitResult wait_u32_until(const std::atomic<uint32_t>& word, uint32_t expected, uint64_t deadline_ns);

enum class WaitAnyResult : uint8_t { woken, timed_out, unsupported };
// True when wait_any_u32() is supported by this OS (Linux SYS_futex_waitv).
bool wait_any_u32_supported() noexcept;
// Blocks until any word[i] != expected[i] or monotonic clock reaches `deadline_ns` (0: infinite).
WaitAnyResult wait_any_u32(const std::atomic<uint32_t>* const* words, const uint32_t* expected, uint32_t count,
                           uint64_t deadline_ns);

// Process-wide memory barrier across all threads (Linux SYS_membarrier; Windows FlushProcessWriteBuffers).
void flush_process_write_buffers();

} // namespace host::os
