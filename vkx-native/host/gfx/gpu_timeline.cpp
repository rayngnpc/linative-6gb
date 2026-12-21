#include "gfx/gpu_timeline.h"

#include <algorithm>
#include <cstring>
#include <time.h>

#include "diag/diag.h"
#include "os/clock.h"

namespace host::gfx {

namespace tl = diag::tl;

namespace {

// One site per run kind (GpuRun order). "present" in the present's name: readers bound physical present intervals by
// it.
constinit tl::Site g_run_sites[] = {
    {"gpu.batch", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.list", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.fixup", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.rt", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.present", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.host", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
    {"gpu.copy", __FILE__, __LINE__, tl::Ch::gpu, tl::Bucket::none},
};

// The ledger's GPU columns (the GPU agent's names in the profiler design's contract). gpu_busy_us and gpu_q<n>_us
// are diag's (tl::ledger_gpu).
const uint32_t kColNowork = tl::ledger_column("gpu_idle_nowork_us");
const uint32_t kColSemwait = tl::ledger_column("gpu_idle_semwait_us");
const uint32_t kColCoverage = tl::ledger_column("gpu_coverage_pct");
// The uncovered idle (GpuLedger::Row::unknown_ns): with busy, semwait and nowork it sums to the GPU's own present
// interval exactly, which perf.py's GPU breakdown needs (coverage_pct alone is rounded).
const uint32_t kColUnknown = tl::ledger_column("gpu_idle_unknown_us");
const uint32_t kColDoneToFence = tl::ledger_column("h_gpu_done_to_fence_us");
const uint32_t kColSubmitToStart = tl::ledger_column("h_submit_to_gpu_start_us");
const uint32_t kColEnqueueToPost = tl::ledger_column("h_enqueue_to_post_us");
const uint32_t kColQueuedBehind = tl::ledger_column("h_queued_behind_us");

int64_t us(int64_t ns) {
    return ns >= 0 ? (ns + 500) / 1000 : -((-ns + 500) / 1000);
}

uint64_t mono_now() {
    return os::mono_ns();
}

} // namespace

GpuTimeline::GpuTimeline() : ledger_([this](const GpuLedger::Row& r) { ledger_row(r); }) {}

GpuTimeline::~GpuTimeline() = default;

bool GpuTimeline::init(const Setup& s) {
    device_ = s.device;
    period_ns_ = s.period_ns > 0 ? s.period_ns : 1.0;
    period_ps_ = uint32_t(period_ns_ * 1000.0 + 0.5);
    mask_ = s.valid_bits >= 64 ? ~0ull : (1ull << s.valid_bits) - 1;
    calibrated_ = s.calibrated;
    host_domain_ = s.host_domain;
    queues_ = std::clamp<uint32_t>(s.queues, 1, kQueues);
    tl::ledger_gpu_queues(queues_); // a gpu_q<n>_us column per queue the device has
    if (!s.valid_bits) {
        DIAG(gpu_metrics_unavailable, "operation=brackets code=no_timestamp_bits");
        return false;
    }
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = kSlots;
    if (VkResult r = vkCreateQueryPool(device_, &qci, nullptr, &pool_); r != VK_SUCCESS) {
        pool_ = VK_NULL_HANDLE;
        DIAG(gpu_metrics_unavailable, "operation=vkCreateQueryPool.brackets code=%d", int(r));
        return false;
    }
    vkResetQueryPool(device_, pool_, 0, kSlots);
    for (uint32_t f = 0; f < 2; ++f) {
        families_[f] = s.families[f];
        if (families_[f] == UINT32_MAX)
            continue;
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = families_[f];
        if (vkCreateCommandPool(device_, &pci, nullptr, &cmd_pool_[f]) != VK_SUCCESS) {
            cmd_pool_[f] = VK_NULL_HANDLE;
            families_[f] = UINT32_MAX;
            continue;
        }
        cbs_[f] = std::make_unique<VkCommandBuffer[]>(kSlots);
    }
    slots_ = std::make_unique<Slot[]>(kSlots);
    heads_ = std::make_unique<Head[]>(kSlots);
    if (!calibrated_)
        DIAG(gpu_metrics_unavailable, "operation=vkGetCalibratedTimestampsKHR code=no_device_and_monotonic_domains");
    std::lock_guard lk(retire_mu_);
    calibrate_locked(mono_now());
    return true;
}

void GpuTimeline::shutdown() {
    if (pool_) {
        const Stats s = stats();
        const GpuLedger::Stats l = ledger_.stats();
        DIAG(gpu_timeline,
             "batches=%llu stamps=%llu spans=%llu full=%llu unavailable=%llu calibrations=%llu buffers=%llu rows=%llu "
             "late=%llu presents_out_of_order=%llu",
             (unsigned long long)s.batches, (unsigned long long)s.stamps, (unsigned long long)s.spans,
             (unsigned long long)s.full, (unsigned long long)s.unavailable, (unsigned long long)s.calibrations,
             (unsigned long long)s.recorded_cbs, (unsigned long long)l.rows, (unsigned long long)l.late,
             (unsigned long long)l.presents_out_of_order);
    }
    for (uint32_t f = 0; f < 2; ++f)
        if (cmd_pool_[f]) {
            vkDestroyCommandPool(device_, cmd_pool_[f], nullptr); // frees its buffers
            cmd_pool_[f] = VK_NULL_HANDLE;
            cbs_[f].reset();
        }
    if (pool_) {
        vkDestroyQueryPool(device_, pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
    }
}

// ---------------------------------------------------------------- slots
// The lowest n free slots in a row inside one 64-slot word (n <= kMaxStamps).
bool GpuTimeline::alloc(uint32_t n, uint32_t* first) {
    const uint64_t run = n >= 64 ? ~0ull : (1ull << n) - 1;
    std::lock_guard lk(alloc_mu_);
    for (uint32_t w = 0; w < kSlots / 64; ++w) {
        const uint64_t free = ~busy_[w];
        uint64_t starts = free; // bit i: slots i .. i + n - 1 of the word are free
        for (uint32_t k = 1; k < n && starts; ++k)
            starts &= free >> k;
        if (!starts)
            continue;
        const uint32_t i = uint32_t(__builtin_ctzll(starts));
        busy_[w] |= run << i;
        *first = w * 64 + i;
        return true;
    }
    return false;
}

void GpuTimeline::free_slots(uint32_t first, uint32_t n) {
    if (!n)
        return;
    const uint64_t run = n >= 64 ? ~0ull : (1ull << n) - 1;
    std::lock_guard lk(alloc_mu_);
    busy_[first / 64] &= ~(run << (first % 64));
}

VkCommandBuffer GpuTimeline::record(uint32_t slot, uint32_t fam) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmd_pool_[fam];
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &ai, &cb) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, slot);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    st_recorded_.fetch_add(1, std::memory_order_relaxed);
    return cb;
}

GpuTimeline::Batch GpuTimeline::begin(uint32_t max_stamps, uint32_t home_queue, uint64_t ticket, uint64_t enqueue_tsc) {
    Batch b;
    if (!on() || !enabled_.load(std::memory_order_relaxed))
        return b;
    const uint32_t q = std::min(home_queue, kQueues - 1);
    const uint32_t n = std::clamp<uint32_t>(max_stamps, 2, kMaxStamps);
    uint32_t first = 0;
    if (!alloc(n, &first)) {
        st_full_.fetch_add(1, std::memory_order_relaxed);
        note_unbracketed(q);
        DIAG(gpu_bracket_slots_full, "stamps=%u queue=%u", n, q);
        return b;
    }
    Head& h = heads_[first];
    h.ticket = ticket;
    h.enqueue_tsc = enqueue_tsc;
    h.post_tsc.store(0, std::memory_order_relaxed);
    h.present_frame = 0;
    h.last_execute_ticket = 0;
    h.home_queue = q;
    h.after_unbracketed = false; // taken at finish(): a batch that stamps nothing leaves the mark to the next
    b.t_ = this;
    b.first_ = first;
    b.reserved_ = n;
    return b;
}

GpuTimeline::Batch& GpuTimeline::Batch::operator=(Batch&& o) noexcept {
    if (this != &o) {
        cancel();
        t_ = o.t_;
        first_ = o.first_;
        reserved_ = o.reserved_;
        used_ = o.used_;
        open_ = o.open_;
        open_frame_ = o.open_frame_;
        o.t_ = nullptr;
    }
    return *this;
}

uint32_t GpuTimeline::Batch::stamp(GpuRun next, uint32_t frame, uint32_t queue) {
    // The last slot is the last run's end: past the reservation, runs fold into the one open.
    if (!t_ || used_ == reserved_ || (used_ + 1 == reserved_ && next != GpuRun::None))
        return UINT32_MAX;
    const uint32_t slot = first_ + used_++;
    Slot& s = t_->slots_[slot];
    s.kind = open_;
    s.frame = open_frame_;
    s.queue = uint8_t(std::min(queue, kQueues - 1));
    open_ = next;
    open_frame_ = frame;
    return slot;
}

void GpuTimeline::Batch::relabel(GpuRun next, uint32_t frame) {
    open_ = next;
    open_frame_ = frame;
}

VkCommandBuffer GpuTimeline::Batch::cb(uint32_t slot, bool compute) {
    uint32_t fam = compute ? 1 : 0;
    if (t_->families_[fam] == UINT32_MAX)
        fam = 0;
    VkCommandBuffer& cb = t_->cbs_[fam][slot];
    if (!cb) // the submission worker records a slot's buffer once, the first time it is used (one producer)
        cb = t_->record(slot, fam);
    return cb;
}

void GpuTimeline::Batch::write(VkCommandBuffer cmd, uint32_t slot) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t_->pool_, slot);
}

std::atomic<uint64_t>* GpuTimeline::Batch::post_tsc() {
    // A batch that stamps nothing gives its slots back at finish(): another submission may take its head.
    return t_ && used_ ? &t_->heads_[first_].post_tsc : nullptr;
}

void GpuTimeline::Batch::set_present(uint64_t frame, uint64_t last_execute_ticket) {
    if (!t_)
        return;
    t_->heads_[first_].present_frame = frame;
    t_->heads_[first_].last_execute_ticket = last_execute_ticket;
}

void GpuTimeline::Batch::set_ticket(uint64_t ticket) {
    if (t_)
        t_->heads_[first_].ticket = ticket;
}

GpuTimeline::Ref GpuTimeline::Batch::finish() {
    Ref r;
    if (!t_)
        return r;
    if (used_ < reserved_)
        t_->free_slots(first_ + used_, reserved_ - used_);
    if (used_) {
        // Taken here, under the queue's commit lock where every finish() runs, in the order the queue's submissions
        // are made: a batch stamped earlier but committed later must not take the mark of work queued before
        // another batch committed ahead of it.
        Head& h = t_->heads_[first_];
        h.after_unbracketed = t_->unbracketed_[h.home_queue].exchange(0, std::memory_order_relaxed) != 0;
        r.first = first_;
        r.count = used_;
        t_->st_batches_.fetch_add(1, std::memory_order_relaxed);
        t_->st_stamps_.fetch_add(used_, std::memory_order_relaxed);
    }
    t_ = nullptr;
    return r;
}

void GpuTimeline::Batch::cancel() {
    if (!t_)
        return;
    t_->free_slots(first_, reserved_);
    t_ = nullptr;
}

// ---------------------------------------------------------------- calibration
void GpuTimeline::calibrate_locked(uint64_t mono) {
    last_calib_mono_ = mono;
    if (!calibrated_)
        return;
    const VkCalibratedTimestampInfoKHR ci[2] = {
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, VK_TIME_DOMAIN_DEVICE_KHR},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, host_domain_}};
    uint64_t ts[2] = {}, deviation = 0;
    if (calibrated_(device_, 2, ci, ts, &deviation) != VK_SUCCESS)
        return;
    const uint64_t host_mono_ns =
        (host_domain_ == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR) ? os::qpc_ticks_to_mono_ns(ts[1]) : ts[1];
    tl::gpu_calib(host_mono_ns, ts[0] & mask_, period_ps_, deviation);
    st_calibrations_.fetch_add(1, std::memory_order_relaxed);
    // diag owns the fit (tl::gpu_ns_of_mono, tl::gpu_tsc_of: this ledger's and the hardware counters' one map)
    if (!calibrations_++)
        ledger_.set_calibrated(true);
}

void GpuTimeline::calibrate_if_due() {
    const uint64_t now = mono_now();
    std::lock_guard lk(retire_mu_);
    if (now - last_calib_mono_ >= kCalibrateNs)
        calibrate_locked(now);
}

bool GpuTimeline::gpu_ns_of_tsc(uint64_t tsc, uint64_t* out) const {
    return tl::gpu_ns_of_mono(tl::mono_ns_of(tsc), out);
}

// ---------------------------------------------------------------- retire
void GpuTimeline::retire(const Retired& r) {
    const uint32_t first = r.ref.first, n = r.ref.count;
    if (!n || !on())
        return;
    uint64_t v[2 * kMaxStamps];
    const VkResult res =
        vkGetQueryPoolResults(device_, pool_, first, n, sizeof(uint64_t) * 2 * n, v, 2 * sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res != VK_SUCCESS && res != VK_NOT_READY)
        std::memset(v, 0, sizeof(uint64_t) * 2 * n);
    const Head& h = heads_[first];
    const uint64_t now = mono_now();
    std::lock_guard lk(retire_mu_);
    if (now - last_calib_mono_ >= kCalibrateNs)
        calibrate_locked(now);
    uint32_t spans = 0, unavailable = 0;
    uint64_t start = 0, end = 0;
    const uint64_t queue_end_before = queue_end_[h.home_queue]; // the end of the work before this on its queue
    for (uint32_t i = 0; i < n; ++i) {
        if (!v[2 * i + 1]) {
            ++unavailable;
            continue;
        }
        const uint64_t t = v[2 * i] & mask_;
        if (!start)
            start = t;
        end = t;
        if (i == 0 || !v[2 * i - 1])
            continue;
        const uint64_t t0 = v[2 * i - 2] & mask_;
        const Slot& s = slots_[first + i];
        if (t < t0 || s.kind == GpuRun::None)
            continue;
        tl::gpu_span(g_run_sites[size_t(s.kind)], s.queue, t0, t, s.frame, h.ticket);
        ledger_.span(s.queue, gpu_ns(t0), gpu_ns(t));
        queue_end_[s.queue] = std::max(queue_end_[s.queue], gpu_ns(t));
        ++spans;
    }
    st_spans_.fetch_add(spans, std::memory_order_relaxed);
    if (unavailable)
        st_unavailable_.fetch_add(unavailable, std::memory_order_relaxed);
    if (start) {
        const uint64_t start_ns = gpu_ns(start), end_ns = gpu_ns(end);
        const uint64_t post = h.post_tsc.load(std::memory_order_acquire);
        uint64_t post_ns = 0, enq_ns = 0;
        const bool mapped = post && tl::gpu_ns_of_mono(tl::mono_ns_of(post), &post_ns);
        if (mapped) {
            ledger_.pending(post_ns, start_ns);
            ledger_.submit_delay(h.home_queue, start_ns, int64_t(start_ns - post_ns));
        }
        if (h.after_unbracketed && queue_end_before && queue_end_before < start_ns)
            ledger_.unknown(queue_end_before, start_ns);
        // the ticket's first batch, for the handoffs of the frame whose last execute it is
        TicketStart& ts = tickets_[h.ticket & 1023];
        if (h.ticket && ts.ticket != h.ticket) {
            // of the wait from the hand-over to the start, the part its queue still ran earlier work: queueing, not
            // a handoff (the earlier work's end is the start of what this batch could have had)
            int64_t behind = GpuLedger::kNone;
            if (mapped)
                behind = queue_end_before > post_ns ? int64_t(std::min(queue_end_before, start_ns) - post_ns) : 0;
            ts = {h.ticket, h.enqueue_tsc, post, start_ns, behind};
            for (auto it = wanted_.begin(); it != wanted_.end();)
                if (it->ticket == h.ticket) {
                    frame_handoffs_locked(it->frame, ts);
                    it = wanted_.erase(it);
                } else {
                    ++it;
                }
        }
        if (h.present_frame) {
            ledger_.present(h.present_frame, end_ns);
            if (const uint64_t want = h.last_execute_ticket) {
                const TicketStart& lt = tickets_[want & 1023];
                if (lt.ticket == want)
                    frame_handoffs_locked(h.present_frame, lt);
                else if (wanted_.size() < 64)
                    wanted_.push_back({h.present_frame, want});
            }
        }
        if (r.frame_fence && r.fence_published && tl::gpu_ns_of_mono(tl::mono_ns_of(r.fence_published), &enq_ns))
            ledger_.handoff(r.frame_fence, GpuLedger::Handoff::GpuDoneToFence, int64_t(enq_ns - end_ns));
    }
    vkResetQueryPool(device_, pool_, first, n);
    free_slots(first, n);
}

void GpuTimeline::frame_handoffs_locked(uint64_t frame, const TicketStart& t) {
    uint64_t enq = 0, post = 0;
    if (!t.enqueue_tsc || !tl::gpu_ns_of_mono(tl::mono_ns_of(t.enqueue_tsc), &enq))
        return;
    ledger_.handoff(frame, GpuLedger::Handoff::SubmitToGpuStart, int64_t(t.gpu_start - enq));
    if (t.post_tsc && tl::gpu_ns_of_mono(tl::mono_ns_of(t.post_tsc), &post))
        ledger_.handoff(frame, GpuLedger::Handoff::EnqueueToPost, int64_t(post - enq));
    if (t.queued_behind != GpuLedger::kNone)
        ledger_.handoff(frame, GpuLedger::Handoff::QueuedBehind, t.queued_behind);
}

void GpuTimeline::fence_published_at_signal(uint64_t frame, uint32_t queue, uint64_t signal_tsc,
                                            uint64_t published_tsc) {
    uint64_t sig = 0, pub = 0;
    if (!frame || !tl::gpu_ns_of_mono(tl::mono_ns_of(signal_tsc), &sig) ||
        !tl::gpu_ns_of_mono(tl::mono_ns_of(published_tsc), &pub))
        return;
    std::lock_guard lk(retire_mu_);
    const uint64_t from = std::max(sig, queue_end_[std::min(queue, kQueues - 1)]);
    ledger_.handoff(frame, GpuLedger::Handoff::GpuDoneToFence, pub > from ? int64_t(pub - from) : 0);
}

void GpuTimeline::copy_posted(uint64_t value) {
    CopyPost& p = copy_posts_[value & 1023];
    p.tsc.store(tl::now(), std::memory_order_relaxed);
    p.value.store(value, std::memory_order_release);
    TL_FLOW_OUT(submit, "submission", copy_ticket(value));
}

void GpuTimeline::copy_span(uint64_t t0_ticks, uint64_t t1_ticks, uint64_t value, uint32_t frame, uint32_t queue) {
    const uint64_t t0 = t0_ticks & mask_, t1 = t1_ticks & mask_;
    if (t1 < t0)
        return;
    const uint32_t q = std::min(queue, kQueues - 1);
    tl::gpu_span(g_run_sites[size_t(GpuRun::Copy)], q, t0, t1, frame, copy_ticket(value));
    ledger_.span(q, gpu_ns(t0), gpu_ns(t1));
    const CopyPost& p = copy_posts_[value & 1023];
    uint64_t post = 0;
    if (p.value.load(std::memory_order_acquire) == value &&
        tl::gpu_ns_of_mono(tl::mono_ns_of(p.tsc.load(std::memory_order_relaxed)), &post))
        ledger_.pending(post, gpu_ns(t0)); // handed over, not started: a gap before it is a wait, not idle
}

// ---------------------------------------------------------------- the ledger's columns
void GpuTimeline::set_ledger_sink_for_test(GpuLedger::Sink sink) {
    std::lock_guard lk(retire_mu_);
    test_sink_ = std::move(sink);
}

void GpuTimeline::set_row_observer(GpuLedger::Sink observer) {
    std::lock_guard lk(retire_mu_);
    observer_ = std::move(observer);
}

void GpuTimeline::ledger_row(const GpuLedger::Row& row) {
    if (observer_)
        observer_(row);
    if (test_sink_) {
        test_sink_(row);
        return;
    }
    // The non-required columns first: one thread's queue entries are taken in order, so they are in before the
    // required gpu_busy_us lets the row be written.
    if (row.idle_split) {
        tl::ledger_set(row.frame, kColNowork, us(int64_t(row.idle_nowork_ns)));
        tl::ledger_set(row.frame, kColSemwait, us(int64_t(row.idle_semwait_ns)));
        tl::ledger_set(row.frame, kColUnknown, us(int64_t(row.unknown_ns)));
    }
    tl::ledger_set(row.frame, kColCoverage, row.coverage_pct);
    if (row.gpu_done_to_fence_ns != GpuLedger::kNone)
        tl::ledger_set(row.frame, kColDoneToFence, us(row.gpu_done_to_fence_ns));
    if (row.submit_to_gpu_start_ns != GpuLedger::kNone)
        tl::ledger_set(row.frame, kColSubmitToStart, us(row.submit_to_gpu_start_ns));
    if (row.enqueue_to_post_ns != GpuLedger::kNone)
        tl::ledger_set(row.frame, kColEnqueueToPost, us(row.enqueue_to_post_ns));
    if (row.queued_behind_ns != GpuLedger::kNone)
        tl::ledger_set(row.frame, kColQueuedBehind, us(row.queued_behind_ns));
    tl::ledger_gpu(row.frame, row.busy_ns, row.queue_busy_ns, std::max(row.queues, queues_)); // 0 for idle queues
}

GpuTimeline::Stats GpuTimeline::stats() const {
    Stats s;
    s.batches = st_batches_.load(std::memory_order_relaxed);
    s.stamps = st_stamps_.load(std::memory_order_relaxed);
    s.spans = st_spans_.load(std::memory_order_relaxed);
    s.full = st_full_.load(std::memory_order_relaxed);
    s.unavailable = st_unavailable_.load(std::memory_order_relaxed);
    s.calibrations = st_calibrations_.load(std::memory_order_relaxed);
    s.recorded_cbs = st_recorded_.load(std::memory_order_relaxed);
    return s;
}

} // namespace host::gfx
