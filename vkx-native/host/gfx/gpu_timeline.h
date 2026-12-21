#pragma once

// The GPU side of the timeline (diag/timeline.h; native/host/gfx/README.md "GPU timeline"): submission brackets, the
// GPU clock's calibration, and the per-present ledger's GPU half (gpu_ledger.h).
//
// Brackets (always on, channel gpu): every submission that runs guest work is bracketed by timestamps the submission
// path owns, never the recordings: one before its first command buffer and one after each run of command buffers of
// one kind (the lists' segments, a fixup, RT work, the present's blit, run_now's work). A replayed list is covered at
// every execution, labelled with the frame its batch's first list was recorded for and the ticket it ran under.
//   - Slots: one timestamp query pool of kSlots; a submission takes up to kMaxStamps contiguous slots (Batch), the
//     lowest free (so the slots in use, and the buffers recorded for them, stay as few as the stamps in flight), and
//     gives back what it did not use; retire reads them, resets them from the host (hostQueryReset) and frees them.
//   - Stamps: a slot's stamp is written by a small command buffer recorded once (per slot and queue family, on first
//     use) and appended to the batch, or inline into a buffer the path records anyway (present, run_now). A recorded
//     buffer holds ~19 KB of host memory on the RTX 5080 (620.73; measured): hence first-fit slots, and a stamp per
//     change of kind rather than per list segment (gpu_op stamps each operation when that detail is wanted).
//   - ALL_COMMANDS stamps: written when everything submitted before them on their queue has finished. A batch's first
//     stamp is when its queue was free of earlier work and its semaphore waits were met; its runs partition the
//     queue's busy time without overlap.
//   - Retire (the completion thread): each run becomes a GpuSpan (site gpu.list / gpu.fixup / gpu.rt / gpu.present /
//     gpu.host; aux = queue; arg = recorded-for frame | ticket << 32, the ticket being the low 32 bits of the
//     submission's flow id) and a span of the ledger.
// Calibration: vkGetCalibratedTimestampsKHR (DEVICE + CLOCK_MONOTONIC) at start and every kCalibrateNs, written as
// GpuCalib records (often enough that the completion thread's ring, mostly spans, always holds one); diag fits them
// (tl::gpu_ns_of_mono, tl::gpu_tsc_of: the one in-process map), so CPU times map onto the GPU clock for the ledger.
// Unbracketed GPU work (a submission that found no free slot) marks the next bracketed batch on that
// queue (the first committed with stamps, taken at its finish() under the queue's commit lock: a batch that stamps
// nothing, or is cancelled, leaves the mark): the gap before it is unknown to the ledger, not idle.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "gfx/gpu_ledger.h"

namespace host::gfx {

enum class GpuRun : uint8_t { None, List, Fixup, Rt, Present, Host, Copy };

class GpuTimeline {
  public:
    static constexpr uint32_t kSlots = 4096;
    static constexpr uint32_t kMaxStamps = 16; // per submission (contiguous within 64); further runs fold into the last
    static constexpr uint32_t kQueues = GpuLedger::kQueues;
    static constexpr uint64_t kCalibrateNs = 250'000'000;

    // A submission's slots, carried by its Retire entry (count 0: none).
    struct Ref {
        uint32_t first = UINT32_MAX;
        uint32_t count = 0;
    };
    struct Setup {
        VkDevice device = VK_NULL_HANDLE;
        uint32_t families[2] = {UINT32_MAX, UINT32_MAX}; // graphics, compute (UINT32_MAX: none)
        double period_ns = 1.0;
        uint32_t valid_bits = 64;
        PFN_vkGetCalibratedTimestampsKHR calibrated = nullptr; // null: no calibration (spans in raw ticks only)
        VkTimeDomainKHR host_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
        uint32_t queues = 1; // the device's queues: a ledger column each
    };

    GpuTimeline();
    ~GpuTimeline();
    // False (and a gpu.metrics_unavailable event) when the device cannot stamp: brackets stay off.
    bool init(const Setup& s);
    void shutdown(); // after the device is idle
    bool on() const { return pool_ != VK_NULL_HANDLE; }

    // ---- one submission's stamps, built in submission order under its queue's commit lock
    class Batch {
      public:
        Batch() = default;
        Batch(Batch&& o) noexcept { *this = std::move(o); }
        Batch& operator=(Batch&& o) noexcept;
        ~Batch() { cancel(); }
        bool on() const { return t_ != nullptr; }
        // The next stamp on `queue`: it closes the run open since the previous stamp (the first opens without closing
        // one) and opens a run of `next`. UINT32_MAX when no slot is left.
        uint32_t stamp(GpuRun next, uint32_t frame, uint32_t queue);
        // The run open now is `next` instead (nothing was appended since the last stamp).
        void relabel(GpuRun next, uint32_t frame);
        VkCommandBuffer cb(uint32_t slot, bool compute); // the recorded buffer that writes `slot`
        void write(VkCommandBuffer cmd, uint32_t slot);  // or written into a buffer being recorded
        // The vkQueueSubmit2 time (tsc), written by the thread that makes the call. Null for a batch without stamps
        // (its slots go back at finish()); ask after the last stamp.
        std::atomic<uint64_t>* post_tsc();
        void set_present(uint64_t frame, uint64_t last_execute_ticket);
        void set_ticket(uint64_t ticket);
        // Gives back unused slots and takes the queue's mark of unbracketed work (a batch with stamps); the Ref goes
        // into the Retire entry. Called under the home queue's commit lock, in submission order (a submission that
        // is never made: cancel(), which leaves the mark).
        Ref finish();
        void cancel();

      private:
        friend class GpuTimeline;
        GpuTimeline* t_ = nullptr;
        uint32_t first_ = 0, reserved_ = 0, used_ = 0;
        GpuRun open_ = GpuRun::None;
        uint32_t open_frame_ = 0;
    };
    // up to max_stamps slots (min kMaxStamps) for a submission on `home_queue`; off when the timeline is off or full.
    Batch begin(uint32_t max_stamps, uint32_t home_queue, uint64_t ticket, uint64_t enqueue_tsc);

    // ---- the completion thread
    struct Retired {
        Ref ref;
        uint64_t frame_fence = 0;     // this submission carried the frame fence of present `frame_fence` (0: none)
        uint64_t fence_published = 0; // tsc it was published at
    };
    void retire(const Retired& r);
    void calibrate_if_due();

    // The frame fence published as its Signal arrived (the work it covers had already completed, on `queue`): from
    // the later of that work's GPU end and the Signal's enqueue (tsc) to the publication (tsc).
    void fence_published_at_signal(uint64_t frame, uint32_t queue, uint64_t signal_tsc, uint64_t published_tsc);

    // ---- other threads
    // The memory component's copies on queue 0: posted (its timeline value; the submission's flow starts, id
    // copy_ticket(value)), and their own stamps (raw ticks) once harvested, a gpu.copy span with that ticket.
    static uint64_t copy_ticket(uint64_t value) { return 0x80000000ull | (value & 0x7fffffffull); }
    void copy_posted(uint64_t value);
    void copy_span(uint64_t t0_ticks, uint64_t t1_ticks, uint64_t value, uint32_t frame, uint32_t queue = 0);
    // GPU work no bracket covers was put on `queue` (the next batch there marks the gap before it unknown).
    void note_unbracketed(uint32_t queue) {
        if (queue < kQueues)
            unbracketed_[queue].fetch_add(1, std::memory_order_relaxed);
    }
    // Whether such work waits for the next stamped batch on `queue` to mark it (tests).
    bool unbracketed_pending(uint32_t queue) const {
        return queue < kQueues && unbracketed_[queue].load(std::memory_order_relaxed) != 0;
    }

    GpuLedger& ledger() { return ledger_; }
    // CPU tsc on the GPU clock (GPU ns): false without a calibration.
    bool gpu_ns_of_tsc(uint64_t tsc, uint64_t* out) const;
    // ticks x period on diag's GPU clock (the period in whole picoseconds, as the GpuCalib records carry it)
    uint64_t gpu_ns(uint64_t ticks) const { return uint64_t((unsigned __int128)(ticks & mask_) * period_ps_ / 1000); }
    double period_ns() const { return period_ns_; }

    struct Stats {
        uint64_t batches = 0, stamps = 0, spans = 0;
        uint64_t full = 0;        // submissions that found no free slot (unbracketed)
        uint64_t unavailable = 0; // stamps not available at retire
        uint64_t calibrations = 0;
        uint64_t recorded_cbs = 0;
    };
    Stats stats() const;
    // A test's sink for the ledger's rows (else diag::tl's columns); before the first present.
    void set_ledger_sink_for_test(GpuLedger::Sink sink);
    // Also hands each row to `observer` (on the completion thread, under the retire lock: keep it short); before the
    // first present. Adaptive resolution's GPU time (adaptive_res.h).
    void set_row_observer(GpuLedger::Sink observer);
    // Whether the finished batch `r` took the mark of unbracketed work before it (tests; before it retires).
    bool after_unbracketed_for_test(const Ref& r) const { return r.count && heads_[r.first].after_unbracketed; }
    // Brackets off (begin() gives none): A/B measurements of their cost (and GFX_GPU_BRACKETS=0 at device creation).
    void set_enabled(bool on) { enabled_.store(on, std::memory_order_relaxed); }

  private:
    struct Slot {
        GpuRun kind = GpuRun::None; // the run this stamp closes
        uint8_t queue = 0;
        uint32_t frame = 0;
    };
    struct Head { // at a submission's first slot
        uint64_t ticket = 0, enqueue_tsc = 0;
        std::atomic<uint64_t> post_tsc{0};
        uint64_t present_frame = 0, last_execute_ticket = 0;
        uint32_t home_queue = 0;
        bool after_unbracketed = false;
    };
    struct TicketStart { // a ticket's first batch, for the frame's handoffs
        uint64_t ticket = 0, enqueue_tsc = 0, post_tsc = 0, gpu_start = 0;
        int64_t queued_behind = GpuLedger::kNone; // of [post, start], the time its queue still ran earlier work
    };
    struct CopyPost {
        std::atomic<uint64_t> value{0}, tsc{0};
    };
    CopyPost copy_posts_[1024];
    uint32_t queues_ = 1;
    bool alloc(uint32_t n, uint32_t* first);
    void free_slots(uint32_t first, uint32_t n);
    VkCommandBuffer record(uint32_t slot, uint32_t fam);
    void calibrate_locked(uint64_t mono_now);
    void frame_handoffs_locked(uint64_t frame, const TicketStart& t);
    void ledger_row(const GpuLedger::Row& row);

    VkDevice device_ = VK_NULL_HANDLE;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_[2] = {};
    uint32_t families_[2] = {UINT32_MAX, UINT32_MAX};
    std::unique_ptr<VkCommandBuffer[]> cbs_[2];
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<Head[]> heads_;
    double period_ns_ = 1.0;
    uint32_t period_ps_ = 1000;
    uint64_t mask_ = ~0ull;
    PFN_vkGetCalibratedTimestampsKHR calibrated_ = nullptr;
    VkTimeDomainKHR host_domain_ = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;

    std::mutex alloc_mu_;             // the slots
    uint64_t busy_[kSlots / 64] = {}; // a bit per slot in use
    std::atomic<uint32_t> unbracketed_[kQueues] = {};
    std::atomic<bool> enabled_{true};

    mutable std::mutex retire_mu_; // retire state and the clock fit
    uint64_t last_calib_mono_ = 0;
    uint64_t calibrations_ = 0;
    uint64_t queue_end_[kQueues] = {};
    TicketStart tickets_[1024];
    struct Wanted {
        uint64_t frame, ticket;
    };
    std::vector<Wanted> wanted_; // presents whose last execute has not retired yet

    GpuLedger ledger_;
    GpuLedger::Sink test_sink_;
    GpuLedger::Sink observer_;
    std::atomic<uint64_t> st_batches_{0}, st_stamps_{0}, st_spans_{0}, st_full_{0}, st_unavailable_{0},
        st_calibrations_{0}, st_recorded_{0};
};

} // namespace host::gfx
