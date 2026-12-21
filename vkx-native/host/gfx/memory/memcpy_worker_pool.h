// Persistent, zero-overhead-when-idle host thread pool for parallel large snapshot memcpys
// (detile_resolve snapshot copies). Fork-safe via pthread_atfork.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "os/thread_safety.h"
#include "threads/guest_thread.h"

namespace host::gfx::memory {

// The automatic worker count for `hw` hardware threads (0 = unknown): clamp(hw / 4, 1, 6), 4 when unknown.
constexpr size_t memcpy_workers_for(unsigned hw) noexcept {
    return hw == 0 ? 4 : size_t(hw / 4u < 1u ? 1u : hw / 4u > 6u ? 6u : hw / 4u);
}

class MemcpyWorkerPool {
  public:
    MemcpyWorkerPool();
    ~MemcpyWorkerPool();
    MemcpyWorkerPool(const MemcpyWorkerPool&) = delete;
    MemcpyWorkerPool& operator=(const MemcpyWorkerPool&) = delete;

    // Starts persistent workers (0 => auto: clamp(hw_threads / 4, 1, 6)). Idempotent if already running.
    void start(size_t worker_count = 0);

    // Joins all persistent workers cleanly. Safe to call repeatedly and across start/stop cycles.
    void stop();

    size_t worker_count() const noexcept { return worker_count_.load(std::memory_order_acquire); }
    uint64_t worker_chunks() const noexcept { return worker_chunks_.load(std::memory_order_relaxed); }

    // Dispatches [0, count) in dynamic work-stealing chunks of `stride` items across persistent workers plus the
    // calling thread. Falls back inline with zero locking if stopped, `count <= stride`, or another caller is
    // concurrently using the pool. Returns immediately once all items complete without waiting for sleeping workers.
    template <typename Fn> void parallel_for(size_t count, size_t stride, Fn&& fn) {
        if (count == 0)
            return;
        if (stride == 0)
            stride = 1;
        if (count <= stride || worker_count_.load(std::memory_order_acquire) == 0) {
            fn(size_t{0}, count);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        auto thunk = +[](void* ctx, size_t lo, size_t hi) { (*static_cast<FnT*>(ctx))(lo, hi); };
        dispatch_raw(count, stride, thunk, static_cast<void*>(&fn));
    }

    // Internal pthread_atfork hooks.
    // POSIX pthread_atfork acquires locks in prepare() and releases them in separate parent()/child() callbacks.
    void atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS;
    void atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS;
    void atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS;

  private:
    using JobFn = void (*)(void* ctx, size_t lo, size_t hi);

    // Heap-owned synchronization state so atfork_child() can replace locked parent primitives cleanly with zero UB.
    struct SyncState {
        host::os::CheckedMutex dispatch_mu;
        host::os::CheckedMutex mu;
        std::condition_variable wake_cv;
        std::condition_variable done_cv;
    };

    void dispatch_raw(size_t count, size_t stride, JobFn fn, void* ctx);
    void worker_loop();

    std::unique_ptr<SyncState> sync_;
    std::vector<host::ThreadHandle> threads_ HOST_GUARDED_BY(sync_->mu);
    bool running_ HOST_GUARDED_BY(sync_->mu) = false;
    bool stop_ HOST_GUARDED_BY(sync_->mu) = false;
    bool job_live_ HOST_GUARDED_BY(sync_->mu) = false;
    bool registered_atfork_ HOST_GUARDED_BY(sync_->mu) = false;
    uint32_t owner_pid_ HOST_GUARDED_BY(sync_->mu) = 0;
    uint64_t epoch_ HOST_GUARDED_BY(sync_->mu) = 0;

    std::atomic<size_t> worker_count_{0};
    std::atomic<size_t> next_item_{0};
    std::atomic<size_t> items_remaining_{0};
    std::atomic<uint64_t> worker_chunks_{0};

    JobFn job_fn_ HOST_GUARDED_BY(sync_->mu) = nullptr;
    void* job_ctx_ HOST_GUARDED_BY(sync_->mu) = nullptr;
    size_t job_count_ HOST_GUARDED_BY(sync_->mu) = 0;
    size_t job_stride_ HOST_GUARDED_BY(sync_->mu) = 1;
};

} // namespace host::gfx::memory
