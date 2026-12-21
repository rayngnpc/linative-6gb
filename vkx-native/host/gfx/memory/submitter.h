#pragma once

// The one thread that serializes Vulkan queue submissions in FIFO order.
//
// Topology contract (P2-02):
// - Primary queue (`queue_`, graphics `q0`): passed to every `post(Job)` / `run(Job)` callback (and to `post_on` /
//   `run_on` when `target == VK_NULL_HANDLE`).
// - Secondary queues: `post_on(target, Job)`, `run_on(target, Job)` (e.g. `GpuMemory`'s dedicated `mem_queue`), and
//   multi-queue `post_submit(SubmitJob)` (e.g. graphics/compute lanes `q1..q4`, batched per consecutive matching queue
//   handle). Each `VkQueue` submitted through `Submitter` must not be submitted to concurrently from outside
//   `Submitter`.
// - Ordering: a component assigns a submission's timeline value and posts its job under one lock, so timeline values
//   follow FIFO enqueue order and no submission waits for a signal not yet submitted.
// - Drain vs idle semantics:
//     * `run(job)` / `run_on(target, job)`: FIFO drain — returns once every job posted ahead of `job` (and `job`
//       itself) has been submitted.
//     * `wait_idle()`: drains the FIFO and calls `vkQueueWaitIdle` on `queue_` AND every distinct `VkQueue` ever
//       targeted by `post_on` / `run_on` / `post_submit`. This idles all queues owned by this `Submitter`, distinct
//       from a device-wide `vkDeviceWaitIdle` (which also covers queues submitted outside `Submitter`).
// - Jobs make Vulkan queue calls and take no lock a caller holds while it posts or runs one (a failed call may publish
//   a lost device or stop the process).
//
// The card lease (the Radeon, shared by every checkout, card_lock.h): given the card's lock file, the thread takes it
// before running a job and gives it back once it has no job left and every submission so far has completed (an empty
// batch on `queue_` after each job signals `card_timeline_`). Card-leased configurations are single-queue (`queue_`):
// any multi-queue `SubmitJob` or `post_on`/`run_on` targeting a secondary queue on a leased device would escape the
// single-queue marker, so `loop()` enforces that `card_fd_ != os::kNoFd` submits only to `queue_`.

#include <vulkan/vulkan.h>

#include "os/file.h"
#include "os/thread_safety.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <thread>
#include <variant>
#include <vector>

namespace host::gfx::memory {

class Submitter {
  public:
    using Job = std::function<void(VkQueue)>;

    enum class Site { Main, Fixup };
    struct SubmitHook {
        using BeginFn = uint64_t (*)(void* ctx, uint64_t pre_id, bool mark_submit, uint64_t& shared_marked_id,
                                     VkLatencySubmissionPresentIdNV& storage, const void*& pnext);
        using EndFn = void (*)(void* ctx, uint64_t id);
        BeginFn begin = nullptr;
        EndFn end = nullptr;
        void* ctx = nullptr;
        uint64_t pre_id = 0;
        bool mark_submit = false;
    };
    struct SubmitJob {
        VkQueue queue;
        std::vector<VkSemaphoreSubmitInfo> waits;
        std::vector<VkCommandBufferSubmitInfo> cbs;
        std::vector<VkSemaphoreSubmitInfo> signals;
        std::function<void(VkResult)> on_done;
        Site site = Site::Main;
        std::atomic<uint64_t>* post_tsc = nullptr; // optional: diag::tl::now() right before vkQueueSubmit2
        uint64_t flow = 0;                         // the submission's timeline flow (its ticket; 0: none)
        SubmitHook hook{};
        VkSubmitInfo2 info() const;
    };
    void post_submit(SubmitJob job) HOST_EXCLUDES(mu_);
    void post_submit_pair(SubmitJob first, SubmitJob second) HOST_EXCLUDES(mu_);
    // Temporarily hold SubmitJob wakeups for `queue` while the caller drains consecutive same-queue batches already
    // queued behind the current one so Submitter submits them in one merged vkQueueSubmit2 call. Jobs still enter
    // the FIFO immediately under `mu_`; any TargetedJob, different-queue SubmitJob, run(), wait_idle(), or uncork()
    // immediately flushes.
    void cork(VkQueue queue) HOST_EXCLUDES(mu_);
    void uncork() HOST_EXCLUDES(mu_);
    bool is_corked() const noexcept { return corked_.load(std::memory_order_acquire); }
    uint64_t merged_calls() const { return merged_calls_.load(std::memory_order_relaxed); }
    uint64_t single_calls(Site site) const {
        return single_calls_[static_cast<unsigned>(site)].load(std::memory_order_relaxed);
    }

    Submitter() = default;
    ~Submitter() { stop(); }
    Submitter(const Submitter&) = delete;
    Submitter& operator=(const Submitter&) = delete;

    // `card_fd`: an open card lock file to lease (card_lock.h), or kNoFd; the lease needs `device`.
    using DeviceLost = std::function<void(const char*)>;
    using BusyHook = void (*)(void*) noexcept;
    // Optional lock-free enter/exit hook invoked around `vkQueueSubmit2` on the submitter thread (e.g. pausing
    // background Vulkan object destruction while a submission is in the driver). Set before `start()`.
    void set_busy_hook(BusyHook begin, BusyHook end, void* ctx) noexcept {
        busy_begin_ = begin;
        busy_end_ = end;
        busy_ctx_ = ctx;
    }
    void start(VkQueue queue, VkDevice device = VK_NULL_HANDLE, os::Fd card_fd = os::kNoFd, DeviceLost lost = {})
        HOST_EXCLUDES(mu_);
    VkResult check_device_lost(VkResult result, const char* operation) const {
        if (result == VK_ERROR_DEVICE_LOST && device_lost_)
            device_lost_(operation);
        return result;
    }
    // Runs every job already posted, waits for the queue to go idle and ends the thread.
    void stop() HOST_EXCLUDES(mu_);
    // Runs `job` on the thread after every job posted before it, passing `queue_` (or `target` when non-null).
    void post(Job job) HOST_EXCLUDES(mu_);
    void post_on(VkQueue target, Job job) HOST_EXCLUDES(mu_);
    // The same, and returns once it has run.
    void run(const Job& job) HOST_EXCLUDES(mu_);
    void run_on(VkQueue target, const Job& job) HOST_EXCLUDES(mu_);
    // Every job posted so far has run and every queue submitted through this Submitter (`queue_` + any `post_on` /
    // `run_on` / `SubmitJob` target queues) is idle.
    void wait_idle() HOST_EXCLUDES(mu_);
    // Number of distinct VkQueues tracked for wait_idle() (`queue_` plus any distinct secondary target queues).
    size_t tracked_queue_count() const HOST_EXCLUDES(mu_);
    // The primary queue (`q0`) passed to `start()`.
    VkQueue primary_queue() const noexcept { return queue_; }
    // True when a multi-process card lease is active (forces single-queue `q0` submission).
    bool has_card_lease() const noexcept { return card_fd_ != os::kNoFd; }
    // True when called from the submitter's own thread (stop-report hooks must not wait_idle/run_now re-entrantly).
    bool on_thread() const noexcept { return std::this_thread::get_id() == thread_.get_id(); }
    // Tests: cumulative user+system CPU time (ms) of the submitter thread.
    double cpu_ms();

  private:
    void loop() HOST_EXCLUDES(mu_);
    void take_card();
    bool card_work_done(); // every submission so far completed (waits a little)
    void record_submitted_queue(VkQueue target) HOST_EXCLUDES(mu_);

    DeviceLost device_lost_; // installed before the worker starts
    BusyHook busy_begin_ = nullptr;
    BusyHook busy_end_ = nullptr;
    void* busy_ctx_ = nullptr;
    VkQueue queue_ = VK_NULL_HANDLE;
    mutable host::os::CheckedMutex mu_;
    std::vector<VkQueue> submitted_queues_
        HOST_GUARDED_BY(mu_); // distinct VkQueues ever submitted to (mutated under mu_ on first sight)
    std::condition_variable work_cv_, done_cv_;
    struct TargetedJob {
        VkQueue queue = VK_NULL_HANDLE; // VK_NULL_HANDLE => primary `queue_`
        Job fn;
    };
    using Item = std::variant<TargetedJob, SubmitJob>;
    void enqueue(Item item) HOST_EXCLUDES(mu_);
    std::deque<Item> jobs_ HOST_GUARDED_BY(mu_);
    std::atomic<uint64_t> merged_calls_{}, single_calls_[2]{};
    uint64_t posted_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t done_ HOST_GUARDED_BY(mu_) = 0;
    uint32_t waiters_ HOST_GUARDED_BY(mu_) = 0; // threads inside run(): only then is a finished job announced
    bool sleeping_ HOST_GUARDED_BY(mu_) = false;
    bool stopping_ HOST_GUARDED_BY(mu_) = false;
    VkQueue corked_queue_ HOST_GUARDED_BY(mu_) = VK_NULL_HANDLE;
    std::atomic<bool> corked_{false};
    std::thread thread_;
    VkDevice device_ = VK_NULL_HANDLE;
    os::Fd card_fd_ = os::kNoFd;
    std::atomic<uint32_t> tid_{0}; // the submission thread's OS thread id, for its CPU time
    bool card_held_ = false;
    VkSemaphore card_timeline_ = VK_NULL_HANDLE;
    uint64_t card_value_ = 0;
};

} // namespace host::gfx::memory
