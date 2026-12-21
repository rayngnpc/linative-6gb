#include "gfx/memory/memcpy_worker_pool.h"

#include <algorithm>
#include <thread>
#include <utility>

#include "diag/diag.h"
#include "os/process.h"
#include "os/thread.h"

namespace host::gfx::memory {

namespace {

host::os::CheckedMutex g_mc_atfork_mu;
std::vector<MemcpyWorkerPool*> g_mc_atfork_pools HOST_GUARDED_BY(g_mc_atfork_mu);
std::once_flag g_mc_atfork_once;

// POSIX pthread_atfork acquires g_mc_atfork_mu in prepare and releases it in separate parent/child callbacks.
void mc_atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS {
    g_mc_atfork_mu.lock();
    for (MemcpyWorkerPool* pool : g_mc_atfork_pools)
        pool->atfork_prepare();
}

void mc_atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_mc_atfork_pools.rbegin(); it != g_mc_atfork_pools.rend(); ++it)
        (*it)->atfork_parent();
    g_mc_atfork_mu.unlock();
}

void mc_atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_mc_atfork_pools.rbegin(); it != g_mc_atfork_pools.rend(); ++it)
        (*it)->atfork_child();
    g_mc_atfork_pools.clear();
    g_mc_atfork_mu.unlock();
}

void ensure_mc_atfork_registered() {
    std::call_once(g_mc_atfork_once, [] { os::at_fork(mc_atfork_prepare, mc_atfork_parent, mc_atfork_child); });
}

size_t default_memcpy_worker_count() {
    return memcpy_workers_for(std::thread::hardware_concurrency());
}

} // namespace

MemcpyWorkerPool::MemcpyWorkerPool() : sync_(std::make_unique<SyncState>()) {}

MemcpyWorkerPool::~MemcpyWorkerPool() {
    stop();
}

void MemcpyWorkerPool::start(size_t worker_count) {
    ensure_mc_atfork_registered();
    const size_t n = worker_count ? worker_count : default_memcpy_worker_count();
    // Strict lock order matching mc_atfork_prepare(): g_mc_atfork_mu -> dispatch_mu -> mu.
    host::os::CheckedLockGuard afk(g_mc_atfork_mu);
    host::os::CheckedLockGuard dlk(sync_->dispatch_mu);
    host::os::CheckedLockGuard lk(sync_->mu);
    if (running_ && owner_pid_ == os::process_id())
        return;
    stop_ = false;
    job_live_ = false;
    epoch_ = 0;
    job_fn_ = nullptr;
    job_ctx_ = nullptr;
    job_count_ = 0;
    job_stride_ = 1;
    next_item_.store(0, std::memory_order_relaxed);
    items_remaining_.store(0, std::memory_order_relaxed);
    owner_pid_ = os::process_id();
    running_ = true;
    threads_.clear();
    threads_.reserve(n);
    for (size_t i = 0; i < n; ++i)
        threads_.push_back(host::HostThread::spawn([this] { worker_loop(); }));
    worker_count_.store(n, std::memory_order_release);
    if (!registered_atfork_) {
        registered_atfork_ = true;
        g_mc_atfork_pools.push_back(this);
    }
}

void MemcpyWorkerPool::stop() {
    std::vector<host::ThreadHandle> to_join;
    {
        // Strict lock order matching mc_atfork_prepare(): g_mc_atfork_mu -> dispatch_mu -> mu.
        host::os::CheckedLockGuard afk(g_mc_atfork_mu);
        host::os::CheckedLockGuard dlk(sync_->dispatch_mu);
        host::os::CheckedLockGuard lk(sync_->mu);
        worker_count_.store(0, std::memory_order_release);
        stop_ = true;
        job_live_ = false;
        const bool same_pid = running_ && owner_pid_ == os::process_id();
        running_ = false;
        owner_pid_ = 0;
        if (std::exchange(registered_atfork_, false)) {
            g_mc_atfork_pools.erase(std::remove(g_mc_atfork_pools.begin(), g_mc_atfork_pools.end(), this),
                                    g_mc_atfork_pools.end());
        }
        if (same_pid) {
            to_join.swap(threads_);
        } else if (!threads_.empty()) {
            // Child process after fork: parent's pthread_t handles do not exist; abandon without calling pthread_join.
            auto* abandoned = new std::vector<host::ThreadHandle>(std::move(threads_));
            (void)abandoned;
            threads_.clear();
        }
        sync_->wake_cv.notify_all();
    }
    for (host::ThreadHandle& t : to_join)
        t.join();
}

void MemcpyWorkerPool::dispatch_raw(size_t count, size_t stride, JobFn fn, void* ctx) {
    if (!sync_->dispatch_mu.try_lock()) {
        fn(ctx, 0, count);
        return;
    }
    host::os::CheckedUniqueLock dlk(sync_->dispatch_mu, std::adopt_lock);
    size_t active_workers = 0;
    uint64_t my_epoch = 0;
    bool fallback_inline = false;
    {
        host::os::CheckedLockGuard lk(sync_->mu);
        if (!running_ || stop_ || owner_pid_ != os::process_id() || threads_.empty()) {
            fallback_inline = true;
        } else {
            active_workers = threads_.size();
            job_fn_ = fn;
            job_ctx_ = ctx;
            job_count_ = count;
            job_stride_ = stride;
            next_item_.store(0, std::memory_order_relaxed);
            items_remaining_.store(count, std::memory_order_relaxed);
            job_live_ = true;
            my_epoch = ++epoch_;
        }
    }
    if (fallback_inline) {
        dlk.unlock();
        fn(ctx, 0, count);
        return;
    }
    const size_t total_chunks = (count + stride - 1u) / stride;
    const size_t wake_n = total_chunks > 1u ? std::min<size_t>(active_workers, total_chunks - 1u) : 0u;
    if (wake_n == 1u)
        sync_->wake_cv.notify_one();
    else if (wake_n > 1u)
        sync_->wake_cv.notify_all();

    // Calling thread participates in dynamic work stealing while workers wake and run.
    // Note: stealing `next` BEFORE decrementing `items_remaining_` establishes a strict happens-before edge so
    // `items_remaining_` cannot reach 0 until every thread's final `next_item_` touch for this epoch has completed.
    size_t idx = next_item_.fetch_add(stride, std::memory_order_relaxed);
    while (idx < count) {
        const size_t end = std::min(idx + stride, count);
        fn(ctx, idx, end);
        const size_t done_n = end - idx;
        const size_t next = next_item_.fetch_add(stride, std::memory_order_relaxed);
        if (items_remaining_.fetch_sub(done_n, std::memory_order_acq_rel) == done_n) {
            host::os::CheckedLockGuard lk(sync_->mu);
            if (epoch_ == my_epoch)
                job_live_ = false;
            sync_->done_cv.notify_one();
            break;
        }
        idx = next;
    }

    // Wait ONLY for all items to complete (`items_remaining_ == 0`), never for idle/sleeping workers to wake.
    for (int spin = 0; spin < 2048; ++spin) {
        if (items_remaining_.load(std::memory_order_acquire) == 0)
            break;
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    if (items_remaining_.load(std::memory_order_acquire) != 0) {
        host::os::CheckedUniqueLock lk(sync_->mu);
        lk.wait(sync_->done_cv, [&] { return items_remaining_.load(std::memory_order_acquire) == 0; });
    }
}

void MemcpyWorkerPool::worker_loop() {
    diag::set_thread_name("gfx_memcpy");
    uint64_t seen_epoch = 0;
    for (;;) {
        JobFn fn = nullptr;
        void* ctx = nullptr;
        size_t count = 0;
        size_t stride = 1;
        size_t idx = 0;
        {
            host::os::CheckedUniqueLock lk(sync_->mu);
            lk.wait(sync_->wake_cv,
                    [&]() HOST_REQUIRES(sync_->mu) { return stop_ || (job_live_ && epoch_ != seen_epoch); });
            if (stop_)
                return;
            seen_epoch = epoch_;
            // Claim the first chunk under `sync_->mu` while `job_live_` is true: if all items are already claimed,
            // loop back to sleep without ever reading `fn`/`ctx` (TSan-clean, zero use-after-return).
            idx = next_item_.fetch_add(job_stride_, std::memory_order_relaxed);
            if (idx >= job_count_)
                continue;
            fn = job_fn_;
            ctx = job_ctx_;
            count = job_count_;
            stride = job_stride_;
        }
        for (;;) {
            const size_t end = std::min(idx + stride, count);
            fn(ctx, idx, end);
            worker_chunks_.fetch_add(1, std::memory_order_relaxed);
            const size_t done_n = end - idx;
            const size_t next = next_item_.fetch_add(stride, std::memory_order_relaxed);
            if (items_remaining_.fetch_sub(done_n, std::memory_order_acq_rel) == done_n) {
                host::os::CheckedLockGuard lk(sync_->mu);
                if (epoch_ == seen_epoch)
                    job_live_ = false;
                sync_->done_cv.notify_one();
                break;
            }
            if (next >= count)
                break;
            idx = next;
        }
    }
}

void MemcpyWorkerPool::atfork_prepare() {
    sync_->dispatch_mu.lock();
    sync_->mu.lock();
}

void MemcpyWorkerPool::atfork_parent() {
    sync_->mu.unlock();
    sync_->dispatch_mu.unlock();
}

void MemcpyWorkerPool::atfork_child() {
    worker_count_.store(0, std::memory_order_release);
    running_ = false;
    stop_ = false;
    job_live_ = false;
    registered_atfork_ = false;
    owner_pid_ = 0;
    epoch_ = 0;
    job_fn_ = nullptr;
    job_ctx_ = nullptr;
    job_count_ = 0;
    next_item_.store(0, std::memory_order_relaxed);
    items_remaining_.store(0, std::memory_order_relaxed);
    if (!threads_.empty()) {
        // Parent's threads do not exist in the forked child; abandon handles without joining.
        auto* abandoned = new std::vector<host::ThreadHandle>(std::move(threads_));
        (void)abandoned;
        threads_.clear();
    }
    // Abandon locked parent mutexes/condvars and construct fresh synchronization primitives (zero UB after fork).
    (void)sync_.release();
    sync_ = std::make_unique<SyncState>();
}

} // namespace host::gfx::memory
