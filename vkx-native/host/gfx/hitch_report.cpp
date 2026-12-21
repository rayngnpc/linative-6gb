#include "gfx/hitch_report.h"

#ifdef __linux__
#include <asm/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "diag/diag.h"
#include "os/file.h"
#include "os/thread.h"

namespace host::gfx {

namespace {

constexpr size_t kMaxSpans = 1024;
constexpr int kChainHops = 4;
constexpr size_t kListed = 3;
constexpr size_t kMaxQueuedHitches = 64;

struct HitchJob {
    uint64_t seq = 0;
    uint64_t gap_ns = 0;
    uint64_t cadence_ns = 0;
    uint64_t end_us = 0;
    char presenter[48] = {};
};

uint64_t overlap_us(const diag::Span& s, uint64_t start_us, uint64_t end_us) {
    const uint64_t a = s.start_us > start_us ? s.start_us : start_us;
    const uint64_t b = s.end_us < end_us ? s.end_us : end_us;
    return b > a ? b - a : 0;
}

__attribute__((format(printf, 2, 3))) void fd_printf(os::Fd fd, const char* fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (n > 0)
        (void)os::write_all(fd, line, std::min(size_t(n), sizeof line - 1));
}

std::mutex g_tsv_mu;
bool g_tsv_tried = false, g_txt_tried = false;
os::Fd g_tsv = os::kNoFd; // no run folder, or not opened yet
os::Fd g_txt =
    os::kNoFd; // gpu/hitches.txt: every hitch's line (events.log rate-limits them); the recorder's summary reads it

void append_tsv(uint64_t seq, uint64_t gap_ns, uint64_t cadence_ns, uint64_t end_us, const char* presenter,
                const diag::Span* spans, size_t n, uint64_t start_us) {
    std::lock_guard lk(g_tsv_mu);
    if (!g_tsv_tried) {
        g_tsv_tried = true;
        g_tsv = diag::create_file("gpu", "hitches.tsv");
        if (g_tsv != os::kNoFd)
            fd_printf(g_tsv, "frame\tend_us\tgap_ms\tcadence_ms\tpresenter\trank\tthread\tkind\twhat\tobject\tsite\t"
                             "overlap_ms\tspan_ms\tframes\twaker\twaker_site\n");
    }
    if (g_tsv == os::kNoFd)
        return;
    for (size_t i = 0; i < n; ++i) {
        const diag::Span& s = spans[i];
        char who[48] = "-";
        if (s.waker_tid)
            diag::thread_label_of(s.waker_tid, who, sizeof who);
        fd_printf(g_tsv,
                  "%" PRIu64 "\t%" PRIu64 "\t%.2f\t%.2f\t%s\t%zu\t%s\t%c\t%s\t%#" PRIx64 "\t%#" PRIx64
                  "\t%.2f\t%.2f\t%#" PRIx64 ",%#" PRIx64 ",%#" PRIx64 ",%#" PRIx64 "\t%s\t%#" PRIx64 "\n",
                  seq, end_us, double(gap_ns) / 1e6, double(cadence_ns) / 1e6, presenter, i, s.thread, s.kind, s.what,
                  s.object, s.site, double(overlap_us(s, start_us, end_us)) / 1e3, double(s.end_us - s.start_us) / 1e3,
                  s.frames[0], s.frames[1], s.frames[2], s.frames[3], who[0] ? who : "?", s.waker_site);
    }
    if (n == 0)
        fd_printf(g_tsv, "%" PRIu64 "\t%" PRIu64 "\t%.2f\t%.2f\t%s\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\n", seq, end_us,
                  double(gap_ns) / 1e6, double(cadence_ns) / 1e6, presenter);
}

// "what@0x1<0x2<0x3 12.3ms by thread@0x4; ..." for up to kListed spans, into out.
void list(char* out, size_t cap, const diag::Span* const* spans, size_t n, uint64_t start_us, uint64_t end_us,
          bool with_thread) {
    size_t used = 0;
    out[0] = 0;
    auto put = [&](const char* fmt, auto... a) {
        if (used + 1 >= cap)
            return;
        const int k = std::snprintf(out + used, cap - used, fmt, a...);
        if (k > 0)
            used += size_t(k) < cap - used ? size_t(k) : cap - used - 1;
    };
    for (size_t i = 0; i < n && i < kListed; ++i) {
        const diag::Span& s = *spans[i];
        put("%s%s%s%s@%#" PRIx64, i ? "; " : "", with_thread ? s.thread : "", with_thread ? " " : "", s.what,
            s.frames[0] ? s.frames[0] : s.site);
        for (size_t f = 1; f < 4 && s.frames[f]; ++f)
            put("<%#" PRIx64, s.frames[f]);
        put(" %.1fms", double(overlap_us(s, start_us, end_us)) / 1e3);
        if (s.waker_tid) {
            char who[48];
            diag::thread_label_of(s.waker_tid, who, sizeof who);
            put(" by %s@%#" PRIx64, who[0] ? who : "?", s.waker_site);
        }
    }
}

void emit_hitch_report(const HitchJob& job) {
    const uint64_t gap_us = job.gap_ns / 1000;
    const uint64_t start_us = job.end_us > gap_us ? job.end_us - gap_us : 0;
    std::vector<diag::Span> spans(kMaxSpans);
    spans.resize(diag::spans_between(start_us, job.end_us, spans.data(), spans.size()));
    const char* presenter = job.presenter;

    // The chain: the presenting thread's longest wait, the thread that ended it and its longest wait, and so on.
    // A thread that was not waiting was running (game or host code): the chain ends there.
    char chain[900] = "";
    size_t used = 0;
    auto put = [&](const char* fmt, auto... a) {
        if (used + 1 >= sizeof chain)
            return;
        const int k = [&] {
            if constexpr (sizeof...(a) == 0)
                return std::snprintf(chain + used, sizeof chain - used, "%s", fmt);
            else
                return std::snprintf(chain + used, sizeof chain - used, fmt, a...);
        }();
        if (k > 0)
            used += size_t(k) < sizeof chain - used ? size_t(k) : sizeof chain - used - 1;
    };
    char thread[48];
    std::snprintf(thread, sizeof thread, "%s", presenter);
    uint64_t presenter_waited_us = 0;
    for (int hop = 0; hop < kChainHops && thread[0]; ++hop) {
        const diag::Span* top = nullptr;
        uint64_t waited = 0, top_us = 0;
        size_t count = 0;
        for (const diag::Span& sp : spans) {
            if (std::strcmp(sp.thread, thread) != 0)
                continue;
            const uint64_t o = overlap_us(sp, start_us, job.end_us);
            waited += o;
            ++count;
            if (o > top_us) {
                top_us = o;
                top = &sp;
            }
        }
        if (hop == 0)
            presenter_waited_us = waited;
        diag::watch_thread(thread); // the next stutter through it also says where it blocked off CPU
        put("%s%s waited %.1fms", hop ? " <- " : "", thread, double(waited) / 1e3);
        if (!top || waited * 2 < gap_us) {
            // Running more than waiting: what the CPU sampler saw it in.
            char ran[360];
            if (diag::profile(thread, start_us, job.end_us, ran, sizeof ran))
                put(", running in %s", ran);
            else
                put(" (running)");
            if (!top)
                break;
        }
        put(" (%zu waits), longest %s@%#" PRIx64, count, top->what, top->frames[0] ? top->frames[0] : top->site);
        for (size_t f = 1; f < 4 && top->frames[f]; ++f)
            put("<%#" PRIx64, top->frames[f]);
        put(" %.1fms", double(top_us) / 1e3);
        if (!top->waker_tid)
            break;
        char next[48];
        diag::thread_label_of(top->waker_tid, next, sizeof next);
        put(" set by %s@%#" PRIx64, next[0] ? next : "?", top->waker_site);
        if (!std::strcmp(next, thread))
            break;
        std::snprintf(thread, sizeof thread, "%s", next);
    }

    // Host work anywhere in the gap (pipeline builds, driver calls on host threads).
    std::vector<const diag::Span*> host;
    for (const diag::Span& sp : spans)
        if (sp.kind == 'h')
            host.push_back(&sp);
    char work[400], qc[960], qh[440];
    list(work, sizeof work, host.data(), host.size(), start_us, job.end_us, true);
    const uint64_t running_us = gap_us > presenter_waited_us ? gap_us - presenter_waited_us : 0;
    DIAG(gfx_hitch,
         "frame=%" PRIu64 " gap_ms=%.1f cadence_ms=%.1f presenter=%s waited_ms=%.1f running_ms=%.1f chain=%s host=%s",
         job.seq, double(job.gap_ns) / 1e6, double(job.cadence_ns) / 1e6, presenter, double(presenter_waited_us) / 1e3,
         double(running_us) / 1e3, diag::quote(qc, sizeof qc, chain),
         diag::quote(qh, sizeof qh, host.empty() ? "none" : work));
    append_tsv(job.seq, job.gap_ns, job.cadence_ns, job.end_us, presenter, spans.data(), spans.size(), start_us);
    diag::tl::request_dump("hitch",
                           job.gap_ns); // the timeline's tail, if the stutter passes the dump rule (timeline.h)
    {
        std::lock_guard lk(g_tsv_mu);
        if (!g_txt_tried) {
            g_txt_tried = true;
            g_txt = diag::create_file("gpu", "hitches.txt");
        }
        if (g_txt != os::kNoFd)
            fd_printf(g_txt, "f%" PRIu64 "\t+%.3f\t%.1f\t%.1f\t%s\n", job.seq, double(job.end_us) / 1e6,
                      double(job.gap_ns) / 1e6, double(job.cadence_ns) / 1e6, chain);
    }
}

struct AsyncHitchReporter {
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::deque<HitchJob> queue;
    uint64_t worker_gen = 0;
    uint64_t dropped_unreported = 0;
    uint64_t dropped_total = 0;
    bool inflight = false;
    std::thread worker;
    uint64_t worker_pid = 0;

    ~AsyncHitchReporter() { shutdown(); }

    void enqueue(const HitchJob& job) {
        std::lock_guard lk(mu);
        const uint64_t me = os::process_id();
        if (!worker.joinable() || worker_pid != me) {
            if (worker.joinable())
                worker.detach();
            const uint64_t gen = ++worker_gen;
            worker_pid = me;
            worker = std::thread([this, gen] { run(gen); });
        }
        if (queue.size() >= kMaxQueuedHitches) {
            queue.pop_front();
            ++dropped_unreported;
            ++dropped_total;
        }
        queue.push_back(job);
        cv.notify_one();
    }

    void flush() {
        std::unique_lock lk(mu);
        if (worker_pid != os::process_id() || !worker.joinable())
            return;
        idle_cv.wait(lk, [&] { return queue.empty() && !inflight; });
    }

    bool flush_for(uint32_t timeout_ms) {
        std::unique_lock lk(mu);
        if (worker_pid != os::process_id() || !worker.joinable())
            return true;
        return idle_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return queue.empty() && !inflight; });
    }

    void shutdown() {
        std::thread t;
        {
            std::unique_lock lk(mu);
            if (worker_pid == os::process_id() && worker.joinable()) {
                idle_cv.wait(lk, [&] { return queue.empty() && !inflight; });
                ++worker_gen;
                t = std::move(worker);
            } else if (worker.joinable()) {
                worker.detach();
            }
            worker_pid = 0;
        }
        cv.notify_all();
        if (t.joinable())
            t.join();
    }

  private:
    void run(uint64_t my_gen) {
#ifdef __linux__
        // S1: Worker may be spawned lazily from a guest thread (PresentX); clear inherited guest TEB %gs base.
        (void)syscall(SYS_arch_prctl, ARCH_SET_GS, 0ul);
#endif
        os::set_current_thread_name("gfx-hitch-rep");
        diag::set_thread_name("gfx-hitch-rep");
#ifdef __linux__
        const auto tid = static_cast<id_t>(syscall(SYS_gettid));
        (void)setpriority(PRIO_PROCESS, tid, 10);
#endif
        for (;;) {
            HitchJob job;
            uint64_t dropped_now = 0;
            uint64_t dropped_all = 0;
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return my_gen != worker_gen || !queue.empty(); });
                if (my_gen != worker_gen)
                    return;
                job = queue.front();
                queue.pop_front();
                if (dropped_unreported) {
                    dropped_now = dropped_unreported;
                    dropped_all = dropped_total;
                    dropped_unreported = 0;
                }
                inflight = true;
            }
            if (dropped_now)
                DIAG(gfx_hitch_dropped, "dropped=%" PRIu64 " total=%" PRIu64, dropped_now, dropped_all);
            emit_hitch_report(job);
            {
                std::lock_guard lk(mu);
                inflight = false;
                if (queue.empty())
                    idle_cv.notify_all();
            }
        }
    }
};

AsyncHitchReporter& reporter() {
    static AsyncHitchReporter r;
    return r;
}

} // namespace

void report_hitch(uint64_t seq, uint64_t gap_ns, uint64_t cadence_ns, uint64_t end_us) {
    HitchJob job{};
    job.seq = seq;
    job.gap_ns = gap_ns;
    job.cadence_ns = cadence_ns;
    job.end_us = end_us;
    std::snprintf(job.presenter, sizeof job.presenter, "%s", diag::thread_label());
    reporter().enqueue(job);
}

void flush_hitch_reports() {
    reporter().flush();
}

bool flush_hitch_reports_for(uint32_t timeout_ms) {
    return reporter().flush_for(timeout_ms);
}

void shutdown_hitch_reporter() {
    reporter().shutdown();
}

} // namespace host::gfx
