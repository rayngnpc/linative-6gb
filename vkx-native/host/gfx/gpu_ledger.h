#pragma once

// The GPU half of the per-present ledger (diag/timeline.h ledger_gpu and ledger_set; the columns are the GPU names of
// the profiler design's contract, native/host/diag/README.md "Timeline and ledger"). Pure bookkeeping, no Vulkan:
// gpu_timeline.cpp feeds it what the submission brackets measured, on one clock, GPU nanoseconds (GPU ticks times the
// tick period; CPU times are mapped onto it through the GPU clock's calibration).
//
// A row is a physical present interval: from the GPU end of one present's blit to the next's (present(F, end) gives
// interval F's end; the interval before the first present has no row). Interval F is computed when present F+1
// arrives, so work that retires a little later (another queue, the memory component's copies) is in it. Per row:
//   busy          the union of every queue's spans in the interval (gpu_busy_us), and per queue (gpu_q<n>_us)
//   semwait       idle time while a submission had been handed to the driver but had not started: semaphore waits,
//                 and the driver's own submit latency (gpu_idle_semwait_us)
//   unknown       idle time the GPU may have spent on work no bracket covered (a submission that found no free stamp
//                 slot): taken out of coverage (gpu_coverage_pct, rounded down)
//   nowork        the rest of the idle time: nothing had been submitted (gpu_idle_nowork_us)
//   handoffs      per frame, as gpu_timeline.cpp measures them (h_gpu_done_to_fence_us, h_submit_to_gpu_start_us,
//                 h_enqueue_to_post_us, h_queued_behind_us)
//   min delay     per queue, the smallest wait from a submission's vkQueueSubmit2 to its first stamp among the
//                 submissions that started in the interval: how far the queue ran behind its submitter (q0_pacer.h)
// busy + semwait + unknown + nowork is the interval. Without a calibration (no CPU times on the GPU clock) the idle
// split is not known: the row leaves those columns out (NA in perf/frames.tsv).

#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace host::gfx {

class GpuLedger {
  public:
    static constexpr uint32_t kQueues = 5; // diag::tl::kLedgerQueues
    static constexpr int64_t kNone = INT64_MIN;
    struct Row {
        uint64_t frame = 0;
        uint64_t interval_ns = 0;
        uint64_t busy_ns = 0;
        uint64_t queue_busy_ns[kQueues] = {};
        uint32_t queues = 0; // 1 + the highest queue that had a span so far
        bool idle_split = false;
        uint64_t idle_nowork_ns = 0, idle_semwait_ns = 0, unknown_ns = 0;
        int64_t coverage_pct = 0;
        int64_t gpu_done_to_fence_ns = kNone, submit_to_gpu_start_ns = kNone, enqueue_to_post_ns = kNone;
        int64_t queued_behind_ns = kNone;
        int64_t queue_min_delay_ns[kQueues] = {kNone, kNone, kNone, kNone, kNone}; // kNone: no submission started
    };
    using Sink = std::function<void(const Row&)>;
    explicit GpuLedger(Sink sink) : sink_(std::move(sink)) {}

    // GPU work on a queue, [t0, t1).
    void span(uint32_t queue, uint64_t t0, uint64_t t1);
    // A submission handed to the driver at `from` that started at `to`.
    void pending(uint64_t from, uint64_t to);
    // A submission on `queue` that started at `start`, `delay` after it was handed to the driver (signed: the clock map
    // can put a start a little before its submit).
    void submit_delay(uint32_t queue, uint64_t start, int64_t delay);
    // A window in which the GPU may have run work no bracket covered.
    void unknown(uint64_t from, uint64_t to);
    // Calibration state: rows whose interval had none leave the idle split out.
    void set_calibrated(bool on);
    enum class Handoff : uint8_t { GpuDoneToFence, SubmitToGpuStart, EnqueueToPost, QueuedBehind, count_ };
    void handoff(uint64_t frame, Handoff which, int64_t ns);
    // Present `frame`'s GPU end: closes the interval before it (computed at the next present).
    void present(uint64_t frame, uint64_t end);

    struct Stats {
        uint64_t rows = 0;
        uint64_t late = 0; // spans and windows that ended in an interval already written
        uint64_t presents_out_of_order = 0;
        uint64_t dropped = 0;       // spans dropped to bound memory with no present for long (counted unknown)
        uint64_t handoffs_late = 0; // handoffs for a frame already written
    };
    Stats stats() const;

  private:
    struct Iv {
        uint64_t a, b;
    };
    struct QIv {
        uint64_t a, b;
        uint32_t q;
    };
    struct QDelay {
        uint64_t start;
        int64_t delay;
        uint32_t q;
    };
    struct FrameHandoffs {
        uint64_t frame;
        int64_t v[size_t(Handoff::count_)];
    };
    void finish_locked(uint64_t frame, uint64_t a, uint64_t b);
    void drop_before_locked(uint64_t b);
    FrameHandoffs& handoffs_locked(uint64_t frame);

    Sink sink_;
    mutable std::mutex mu_;
    std::vector<QIv> spans_;
    std::vector<Iv> pending_, unknown_;
    std::vector<QDelay> delays_;
    std::vector<FrameHandoffs> handoffs_;
    bool have_prev_ = false, have_open_ = false;
    uint64_t prev_end_ = 0;
    uint64_t open_frame_ = 0, open_end_ = 0;
    uint64_t written_end_ = 0;   // the end of the last interval written
    uint64_t written_frame_ = 0; // its frame (handoffs at or before it are late)
    bool calibrated_ = false;
    bool prev_calibrated_ = false; // calibrated when the open interval's start (the previous present) came
    uint32_t queues_ = 0;
    Stats stats_;
};

} // namespace host::gfx
