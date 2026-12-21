#include "gfx/gpu_ledger.h"

#include <algorithm>

namespace host::gfx {

namespace {

constexpr size_t kMaxHeld = 1u << 18; // spans held with no present for long: the oldest half is dropped (unknown)

struct Seg {
    uint64_t a, b;
};

// The parts of `in` inside [a, b), sorted and merged.
template <typename T, typename Pred>
std::vector<Seg> clip_merge(const std::vector<T>& in, uint64_t a, uint64_t b, Pred keep) {
    std::vector<Seg> out;
    for (const T& x : in)
        if (keep(x) && x.b > a && x.a < b)
            out.push_back({std::max(x.a, a), std::min(x.b, b)});
    std::sort(out.begin(), out.end(), [](const Seg& l, const Seg& r) { return l.a < r.a; });
    size_t n = 0;
    for (const Seg& x : out) {
        if (n && x.a <= out[n - 1].b)
            out[n - 1].b = std::max(out[n - 1].b, x.b);
        else
            out[n++] = x;
    }
    out.resize(n);
    return out;
}

uint64_t measure(const std::vector<Seg>& v) {
    uint64_t t = 0;
    for (const Seg& x : v)
        t += x.b - x.a;
    return t;
}

// a minus b (both sorted and disjoint).
std::vector<Seg> minus(const std::vector<Seg>& a, const std::vector<Seg>& b) {
    std::vector<Seg> out;
    size_t j = 0;
    for (Seg x : a) {
        while (j < b.size() && b[j].b <= x.a)
            ++j;
        for (size_t k = j; k < b.size() && b[k].a < x.b; ++k) {
            if (b[k].a > x.a)
                out.push_back({x.a, b[k].a});
            x.a = std::max(x.a, b[k].b);
            if (x.a >= x.b)
                break;
        }
        if (x.a < x.b)
            out.push_back(x);
    }
    return out;
}

} // namespace

void GpuLedger::span(uint32_t queue, uint64_t t0, uint64_t t1) {
    if (t1 <= t0)
        return;
    std::lock_guard lk(mu_);
    if (have_prev_ && t1 <= written_end_) {
        ++stats_.late;
        return;
    }
    queues_ = std::max(queues_, std::min(queue, kQueues - 1) + 1);
    spans_.push_back({t0, t1, std::min(queue, kQueues - 1)});
    if (spans_.size() > kMaxHeld) { // no present for a long time (a loading screen): keep memory bounded
        auto mid = spans_.begin() + std::ptrdiff_t(spans_.size() / 2);
        std::nth_element(spans_.begin(), mid, spans_.end(), [](const QIv& l, const QIv& r) { return l.b < r.b; });
        uint64_t lo = UINT64_MAX, hi = 0;
        for (auto it = spans_.begin(); it != mid; ++it)
            lo = std::min(lo, it->a), hi = std::max(hi, it->b);
        stats_.dropped += uint64_t(mid - spans_.begin());
        spans_.erase(spans_.begin(), mid);
        unknown_.push_back({lo, hi});
    }
}

void GpuLedger::pending(uint64_t from, uint64_t to) {
    if (to <= from)
        return;
    std::lock_guard lk(mu_);
    if (have_prev_ && to <= written_end_)
        return; // nothing of it in an interval still open
    if (pending_.size() < kMaxHeld)
        pending_.push_back({from, to});
}

void GpuLedger::submit_delay(uint32_t queue, uint64_t start, int64_t delay) {
    std::lock_guard lk(mu_);
    if (have_prev_ && start < written_end_)
        return; // its interval is written
    if (delays_.size() < kMaxHeld)
        delays_.push_back({start, delay, std::min(queue, kQueues - 1)});
}

void GpuLedger::unknown(uint64_t from, uint64_t to) {
    if (to <= from)
        return;
    std::lock_guard lk(mu_);
    if (have_prev_ && to <= written_end_) {
        ++stats_.late;
        return;
    }
    if (unknown_.size() < kMaxHeld)
        unknown_.push_back({from, to});
}

void GpuLedger::set_calibrated(bool on) {
    std::lock_guard lk(mu_);
    calibrated_ = on;
}

GpuLedger::FrameHandoffs& GpuLedger::handoffs_locked(uint64_t frame) {
    for (FrameHandoffs& h : handoffs_)
        if (h.frame == frame)
            return h;
    handoffs_.push_back({frame, {kNone, kNone, kNone, kNone}});
    return handoffs_.back();
}

void GpuLedger::handoff(uint64_t frame, Handoff which, int64_t ns) {
    std::lock_guard lk(mu_);
    if (stats_.rows && frame <= written_frame_) {
        ++stats_.handoffs_late;
        return;
    }
    if (handoffs_.size() >= 64) // frames whose interval never closes (no present stamp): drop the oldest
        handoffs_.erase(handoffs_.begin());
    handoffs_locked(frame).v[size_t(which)] = ns;
}

void GpuLedger::present(uint64_t frame, uint64_t end) {
    std::lock_guard lk(mu_);
    if (!have_prev_) {
        have_prev_ = true;
        prev_end_ = written_end_ = end;
        prev_calibrated_ = calibrated_;
        drop_before_locked(end);
        return;
    }
    const uint64_t last = have_open_ ? open_end_ : prev_end_;
    if (end <= last) {
        ++stats_.presents_out_of_order;
        return;
    }
    if (have_open_) {
        finish_locked(open_frame_, prev_end_, open_end_);
        prev_end_ = open_end_;
        prev_calibrated_ = calibrated_;
    }
    have_open_ = true;
    open_frame_ = frame;
    open_end_ = end;
}

void GpuLedger::finish_locked(uint64_t frame, uint64_t a, uint64_t b) {
    Row row;
    row.frame = frame;
    row.interval_ns = b - a;
    row.queues = queues_;
    const auto all = [](const QIv&) { return true; };
    const std::vector<Seg> busy = clip_merge(spans_, a, b, all);
    row.busy_ns = measure(busy);
    for (uint32_t q = 0; q < queues_; ++q)
        row.queue_busy_ns[q] = measure(clip_merge(spans_, a, b, [q](const QIv& x) { return x.q == q; }));
    const auto any = [](const Iv&) { return true; };
    // Unbracketed GPU work takes precedence over pending waits: a submission handed over while unbracketed work ran
    // overlaps that unknown span and must not be misclassified as idle semwait with 100% coverage.
    const std::vector<Seg> unk = minus(clip_merge(unknown_, a, b, any), busy);
    row.unknown_ns = measure(unk);
    std::vector<Seg> busy_or_unk = busy;
    busy_or_unk.insert(busy_or_unk.end(), unk.begin(), unk.end());
    std::sort(busy_or_unk.begin(), busy_or_unk.end(), [](const Seg& l, const Seg& r) { return l.a < r.a; });
    const std::vector<Seg> pend = minus(clip_merge(pending_, a, b, any), busy_or_unk);
    const uint64_t idle = row.interval_ns - row.busy_ns;
    row.idle_split = prev_calibrated_ && calibrated_;
    if (row.idle_split) {
        row.idle_semwait_ns = measure(pend);
        const uint64_t known = row.idle_semwait_ns + row.unknown_ns;
        row.idle_nowork_ns = idle > known ? idle - known : 0;
    }
    row.coverage_pct = row.interval_ns ? int64_t((row.interval_ns - row.unknown_ns) * 100 / row.interval_ns) : 0;
    for (const QDelay& d : delays_)
        if (d.start >= a && d.start < b) {
            int64_t& m = row.queue_min_delay_ns[d.q];
            m = m == kNone ? d.delay : std::min(m, d.delay);
        }
    for (auto it = handoffs_.begin(); it != handoffs_.end();) {
        if (it->frame == frame) {
            row.gpu_done_to_fence_ns = it->v[size_t(Handoff::GpuDoneToFence)];
            row.submit_to_gpu_start_ns = it->v[size_t(Handoff::SubmitToGpuStart)];
            row.enqueue_to_post_ns = it->v[size_t(Handoff::EnqueueToPost)];
            row.queued_behind_ns = it->v[size_t(Handoff::QueuedBehind)];
        }
        it = it->frame <= frame ? handoffs_.erase(it) : it + 1;
    }
    written_end_ = b;
    written_frame_ = frame;
    ++stats_.rows;
    drop_before_locked(b);
    if (sink_)
        sink_(row);
}

void GpuLedger::drop_before_locked(uint64_t b) {
    std::erase_if(spans_, [b](const QIv& x) { return x.b <= b; });
    std::erase_if(pending_, [b](const Iv& x) { return x.b <= b; });
    std::erase_if(unknown_, [b](const Iv& x) { return x.b <= b; });
    std::erase_if(delays_, [b](const QDelay& x) { return x.start < b; });
}

GpuLedger::Stats GpuLedger::stats() const {
    std::lock_guard lk(mu_);
    return stats_;
}

} // namespace host::gfx
