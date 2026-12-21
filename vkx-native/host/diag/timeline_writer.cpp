// The timeline's writer thread: the stream (trace.tlb), the per-present ledger (perf/frames.tsv,
// perf/frame_threads.tsv), the clock's anchors every second and requested dumps. Producers hand it notes through a
// bounded lock-free queue; nothing here runs on a producer's thread but posting the note.
#include "diag/diag.h"
#include "diag/timeline_internal.h"
#include "os/clock.h"
#include "os/file.h"
#include "os/thread.h"
#include "os/wait.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

namespace diag::tl {

using namespace detail;

namespace {

// ---------------------------------------------------------------- the notes queue (bounded MPSC, Vyukov)
enum NoteKind : uint32_t { kMark, kBusy, kPresent, kSet, kDump, kSync };
struct Note {
    std::atomic<uint64_t> seq{0};
    uint32_t kind = 0;
    uint64_t frame = 0, tsc = 0, a = 0, b = 0;
    const char* text = nullptr;
};
constexpr uint64_t kNotes = 1024;
Note g_notes[kNotes];
std::atomic<uint64_t> g_enq{0};
uint64_t g_deq = 0; // writer only

std::atomic<bool> g_on{false};   // the writer accepts notes
std::atomic<bool> g_stop{false}; // asked to stop
std::atomic<bool> g_done{true};  // stopped (its last writes made)
std::atomic<uint32_t> g_wake{0}; // futex word
std::atomic<uint32_t> g_writer_tid{0};
std::atomic<host::os::Fd> g_fds[3] = {host::os::kNoFd, host::os::kNoFd,
                                      host::os::kNoFd}; // the files the writer holds open (owns_fd)
std::atomic<uint64_t> g_sync_req{0}, g_synced{0};
std::atomic<uint64_t> g_last_dump_tsc{0};
std::atomic<uint32_t> g_requested{0};
// The last kDumpMedianOf present intervals in microseconds (request_dump's rule), written by the presenting thread.
std::atomic<uint32_t> g_interval_us[kDumpMedianOf];
std::atomic<uint64_t> g_intervals{0}, g_last_present_tsc{0};

thread_local bool t_writer = false; // the calling thread is the writer (ledger hooks run there)
std::atomic<LedgerHook> g_hooks[kMaxLedgerHooks] = {};
void run_hooks(uint64_t frame, uint64_t tsc, bool final) {
    for (auto& h : g_hooks)
        if (const LedgerHook fn = h.load(std::memory_order_acquire))
            fn(frame, tsc, final);
}

std::atomic<uint64_t> g_lost{0}, g_streamed{0}, g_below_rule{0}, g_rate_limited{0}, g_rows{0}, g_na_rows{0}, g_late{0},
    g_notes_dropped{0};

// ---------------------------------------------------------------- the ledger's named columns
struct Column {
    char name[48];
    bool required;
    std::atomic<uint64_t> na{0}; // rows written without its value
};
Column g_cols[kMaxLedgerColumns + 1]; // ids 1..g_ncols
std::mutex g_cols_mu;
std::atomic<uint32_t> g_ncols{0};
std::atomic<uint64_t> g_required{0}; // bit per required column id
bool g_header_out = false;           // frames.tsv's header is written: the set is fixed (under g_cols_mu)
std::atomic<uint64_t> g_columns_late{0};
// ledger_totals: the written rows' sums (the writer adds a row under the mutex; a reader only tries it).
std::mutex g_totals_mu;
LedgerTotals g_totals;

void wake() {
    if (g_wake.exchange(1, std::memory_order_acq_rel) == 0)
        host::os::wake_one(g_wake);
}

template <typename Fill> bool post(Fill&& fill, bool wake_writer) {
    if (!g_on.load(std::memory_order_acquire))
        return false;
    uint64_t pos = g_enq.load(std::memory_order_relaxed);
    Note* n;
    for (;;) {
        n = &g_notes[pos & (kNotes - 1)];
        const int64_t dif = int64_t(n->seq.load(std::memory_order_acquire)) - int64_t(pos);
        if (dif == 0) {
            if (g_enq.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed))
                break;
        } else if (dif < 0) {
            g_notes_dropped.fetch_add(1, std::memory_order_relaxed);
            return false; // full: the writer is stalled
        } else {
            pos = g_enq.load(std::memory_order_relaxed);
        }
    }
    fill(*n);
    n->seq.store(pos + 1, std::memory_order_release);
    if (wake_writer)
        wake();
    return true;
}

uint64_t ticks_ns(uint64_t ticks) {
    return uint64_t((unsigned __int128)ticks * 1000000000ull / tsc_hz());
}

// ---------------------------------------------------------------- the writer's state (writer thread only)
struct ThreadRow {
    uint32_t tid;
    char label[48];
    uint64_t cpu_ns;
    uint64_t b[kBuckets];
    uint64_t sw[2]; // switch outs: voluntary, preempted
};
struct Row {
    uint64_t frame = 0, tsc = 0, prev_tsc = 0, snap_tsc = 0, proc_cpu_ns = 0, threads_cpu_ns = 0;
    bool shown = false;
    uint64_t b[kBuckets] = {};
    uint64_t sw[2] = {};
    uint64_t has = 0; // bit per column id with a value
    int64_t col[kMaxLedgerColumns + 1] = {};
    std::vector<ThreadRow> threads;
    void set(uint32_t id, int64_t v) {
        col[id] = v;
        has |= 1ull << id;
    }
};

struct Text { // a file written in blocks
    host::os::Fd fd = host::os::kNoFd;
    std::vector<char> buf;
    void open(const char* sub, const char* name, const char* head) {
        fd = create_file(sub, name);
        if (fd < 0)
            DIAG(timeline_write_failed, "file=%s/%s os_error=%d", sub, name, host::os::file_error());
        buf.reserve(1 << 16);
        add(head);
    }
    void add(const char* s) { buf.insert(buf.end(), s, s + std::strlen(s)); }
    template <typename... A> void addf(const char* fmt, A... a) {
        char line[512];
        const int k = std::snprintf(line, sizeof line, fmt, a...);
        if (k > 0)
            buf.insert(buf.end(), line, line + std::min(size_t(k), sizeof line - 1));
    }
    void flush() {
        if (fd >= 0)
            host::os::write_all(fd, buf.data(), buf.size());
        buf.clear();
    }
    void close() {
        flush();
        host::os::close(fd);
        fd = host::os::kNoFd;
    }
};

struct Window {
    uint64_t s, e;
};

struct Writer {
    Config cfg;
    // the stream
    host::os::Fd stream_fd = host::os::kNoFd;
    Out* out = nullptr;
    Record* tmp = nullptr;
    uint64_t tmp_cap = 0;
    uint32_t strings_written = 0;
    std::vector<bool> sites_written;
    bool wrote_gpu_calib = false;
    // the stream's frame windows (VKX_TIMELINE_FRAMES)
    bool windowed = false;
    std::vector<Window> windows;
    std::vector<FrameSpec::Frames> selected; // frames the windows hold (GPU spans by their frame)
    bool open = false;
    uint64_t busy_base = FrameSpec::kNoBusy;
    uint64_t origin_tsc = 0;
    // the ledger
    Text frames, frame_threads;
    std::deque<Row> rows;
    std::map<uint64_t, std::vector<std::pair<uint32_t, int64_t>>> early; // values set before their present
    bool header_done = false;                                            // frames.tsv's columns line is written
    uint32_t file_cols = 0;                                              // registered columns in it
    uint64_t last_present_tsc = 0, last_proc_cpu_ns = 0, latest_frame = 0, written_frame = 0;
    bool any_present = false;
    uint64_t last_calib = 0;

    void start();
    void cycle(bool last);
    void finish();
    void handle(Note& n);
    // the stream
    void decide(uint64_t frame, uint64_t at);
    bool keep(const Record& r, bool& sample_kept) const;
    void drain();
    // the ledger
    void present(uint64_t frame, uint64_t tsc, bool shown);
    void set(uint64_t frame, uint32_t id, int64_t v);
    void header();
    void flush_rows(bool all);
    void write_row(const Row& r);
};
Writer* g_w = nullptr;

// The CPU time a thread used since the last snapshot (by its CPU clock; a thread that exited, by its time at exit).
uint64_t snapshot(ThreadBuf& b) {
    bool ok = false;
    uint64_t cpu;
    if (b.state.load(std::memory_order_acquire) == kRetired) {
        cpu = b.exit_cpu_ns.load(std::memory_order_relaxed);
        ok = cpu != 0;
    } else {
        cpu = host::os::thread_cpu_ns_of(b.tid.load(std::memory_order_relaxed), &ok);
    }
    if (!ok || cpu < b.w_cpu_ns)
        return 0;
    const uint64_t d = cpu - b.w_cpu_ns;
    b.w_cpu_ns = cpu;
    return d;
}

void Writer::start() {
    tmp_cap = std::max<uint64_t>(64, cfg.ring_records) * 2;
    if (cfg.stream) {
        stream_fd = create_file("timeline", "trace.tlb");
        if (stream_fd < 0) {
            DIAG(timeline_write_failed, "file=timeline/trace.tlb os_error=%d", host::os::file_error());
        } else {
            out = new Out(stream_fd);
            write_header(*out, kFlagStream);
            write_names(*out);
        }
        for (ThreadBuf* b = threads(); b; b = b->next) // the stream starts now: earlier records are the tail's
            b->tail.store(b->ring.head.load(std::memory_order_acquire), std::memory_order_release);
        windowed = cfg.frames != nullptr;
        const ClockPair p = clock_pair();
        const uint64_t since = p.mono_ns > clock_origin_ns() ? p.mono_ns - clock_origin_ns() : 0;
        const uint64_t back = uint64_t((unsigned __int128)since * tsc_hz() / 1000000000ull);
        origin_tsc = p.tsc > back ? p.tsc - back : 0;
        if (windowed)
            decide(1, p.tsc); // frame 1 runs from the start
    }
    char head[256];
    std::snprintf(head, sizeof head, "# vkx perf/frames.tsv v1 tsc_hz=%llu clock_origin_ns=%llu\n",
                  (unsigned long long)tsc_hz(), (unsigned long long)clock_origin_ns());
    frames.open("perf", "frames.tsv", head); // the columns' line comes with the first row (header())
    {
        std::lock_guard<std::mutex> lk(g_cols_mu);
        g_header_out = false; // a new file: columns may still be registered
    }
    frame_threads.open("perf", "frame_threads.tsv", "# vkx perf/frame_threads.tsv v1\n");
    frame_threads.add("frame\ttid\tthread\tcpu_us");
    for (size_t b = 1; b < kBuckets; ++b)
        frame_threads.addf("\t%s_us", name(Bucket(b)));
    frame_threads.add("\tcpu_switches_vol\tcpu_switches_pre\n");
    g_fds[0].store(stream_fd);
    g_fds[1].store(frames.fd);
    g_fds[2].store(frame_threads.fd);
    // The ledger's baseline: the first row holds what the threads did from now to the first present.
    for (ThreadBuf* b = threads(); b; b = b->next) {
        b->w_gen = b->gen.load(std::memory_order_acquire);
        b->w_cpu_ns = 0;
        (void)snapshot(*b);
        for (size_t k = 1; k < kBuckets; ++k)
            b->w_bucket[k] = b->ring.bucket[k].load(std::memory_order_relaxed);
        for (int k = 0; k < 2; ++k)
            b->w_switches[k] = b->switches[k].load(std::memory_order_relaxed);
    }
    last_proc_cpu_ns = host::os::process_cpu_ns();
    last_calib = now();
}

// ---------------------------------------------------------------- the stream
void Writer::decide(uint64_t frame, uint64_t at) {
    const FrameSpec& spec = frame_spec();
    const double secs = double(at > origin_tsc ? at - origin_tsc : 0) / double(tsc_hz());
    const bool sel = spec.has_frame(frame, busy_base) || spec.has_second(secs);
    if (sel && !open)
        windows.push_back({at, ~0ull});
    if (!sel && open)
        windows.back().e = at;
    open = sel;
    if (sel) {
        if (!selected.empty() && selected.back().b + 1 == frame)
            selected.back().b = frame;
        else
            selected.push_back({frame, frame});
    }
}

bool Writer::keep(const Record& r, bool& sample_kept) const {
    auto in = [&](uint64_t t0, uint64_t t1) {
        for (const Window& w : windows)
            if (t0 <= w.e && t1 >= w.s)
                return true;
        return false;
    };
    switch (Kind(r.kind)) {
    case Kind::Calib:
    case Kind::GpuCalib:
    case Kind::Lost:
    case Kind::ThreadName:
        return true;
    case Kind::GpuSpan: { // the GpuOp records after it go with it
        const uint64_t f = r.arg & 0xffffffffu;
        for (const auto& s : selected)
            if (f >= s.a && f <= s.b)
                return sample_kept = true;
        return sample_kept = false;
    }
    case Kind::GpuOp:
        return sample_kept;
    case Kind::Zone:
    case Kind::ThreadZone:
        return in(r.t0, r.t1);
    case Kind::Sample:
        return sample_kept = in(r.t0, r.t0);
    case Kind::SampleFrames:
        return sample_kept;
    default:
        return in(r.t0, r.t0);
    }
}

void Writer::drain() {
    if (!out)
        return;
    if (tmp && tmp_cap < max_ring_records()) { // a bigger ring registered (reserve_ring): a copy of it must fit
        unmap_pages(tmp, tmp_cap * sizeof(Record));
        tmp = nullptr;
    }
    tmp_cap = std::max(tmp_cap, max_ring_records());
    if (!tmp)
        tmp = static_cast<Record*>(map_pages(tmp_cap * sizeof(Record)));
    // New strings, sites and threads first (a record's site may still follow it: readers resolve at the end).
    if (const uint32_t n = string_count(); n > strings_written) {
        write_strings(*out, strings_written + 1, n);
        strings_written = n;
    }
    uint64_t bytes = 0;
    uint32_t count = 0;
    std::vector<Site*> fresh;
    for (Site* s = sites(); s; s = s->next.load(std::memory_order_relaxed)) {
        const uint32_t id = s->id.load(std::memory_order_relaxed);
        if (id < sites_written.size() && sites_written[id])
            continue;
        if (id >= sites_written.size())
            sites_written.resize(id + 64);
        sites_written[id] = true;
        fresh.push_back(s);
        bytes += site_bytes(*s);
        ++count;
    }
    if (count) {
        out->section(kSecSites, count, bytes);
        for (Site* s : fresh)
            write_site(*out, *s);
    }
    bytes = 0;
    count = 0;
    for (ThreadBuf* b = threads(); b; b = b->next)
        if (b->gen.load(std::memory_order_acquire) != b->w_named_gen) {
            bytes += thread_bytes(*b);
            ++count;
        }
    if (count) {
        out->section(kSecThreads, count, bytes);
        for (ThreadBuf* b = threads(); b && count; b = b->next)
            if (const uint32_t g = b->gen.load(std::memory_order_acquire); g != b->w_named_gen) {
                write_thread(*out, *b);
                b->w_named_gen = g;
                --count;
            }
    }
    bool any_overrun = false;
    for (ThreadBuf* b = threads(); b && tmp; b = b->next) {
        const uint64_t tail = b->tail.load(std::memory_order_relaxed);
        if (b->ring.head.load(std::memory_order_acquire) == tail)
            continue;
        uint64_t first, head;
        size_t n = copy_ring(*b, tail, tmp, &first, &head);
        const uint32_t tid = b->tid.load(std::memory_order_relaxed);
        if (const uint64_t lost = first - tail) {
            any_overrun = true;
            const Record mark{now(), 0, 0, uint16_t(Kind::Lost), 0, lost};
            out->chunk(tid, &mark, 1);
            const uint64_t total = g_lost.fetch_add(lost, std::memory_order_relaxed) + lost;
            DIAG(timeline_overrun, "thread=%s lost=%llu total=%llu ring=%llu", b->label, (unsigned long long)lost,
                 (unsigned long long)total, (unsigned long long)b->cap);
        }
        if (windowed) {
            bool sample_kept = false;
            size_t m = 0;
            for (size_t i = 0; i < n; ++i)
                if (keep(tmp[i], sample_kept))
                    tmp[m++] = tmp[i];
            n = m;
        }
        if (!wrote_gpu_calib)
            for (size_t i = 0; i < n; ++i)
                if (Kind(tmp[i].kind) == Kind::GpuCalib) {
                    wrote_gpu_calib = true;
                    break;
                }
        out->chunk(tid, tmp, n);
        g_streamed.fetch_add(n, std::memory_order_relaxed);
        b->tail.store(head, std::memory_order_release);
    }
    if ((!wrote_gpu_calib || any_overrun) && (enabled(Ch::gpu) || enabled(Ch::gpu_op))) {
        Record cal[2];
        if (const size_t nc = gpu_calib_records(cal, 2)) {
            out->chunk(g_writer_tid.load(std::memory_order_relaxed), cal, nc);
            g_streamed.fetch_add(nc, std::memory_order_relaxed);
            wrote_gpu_calib = true;
        }
    }
    out->flush();
}

// ---------------------------------------------------------------- the ledger
void Writer::present(uint64_t frame, uint64_t tsc, bool shown) {
    Row r;
    r.frame = frame;
    r.tsc = tsc;
    r.shown = shown;
    r.prev_tsc = any_present ? last_present_tsc : 0;
    any_present = true;
    last_present_tsc = tsc;
    latest_frame = std::max(latest_frame, frame);
    r.snap_tsc = now();
    const uint64_t proc = host::os::process_cpu_ns();
    r.proc_cpu_ns = proc > last_proc_cpu_ns ? proc - last_proc_cpu_ns : 0;
    last_proc_cpu_ns = proc;
    for (ThreadBuf* b = threads(); b; b = b->next) {
        const uint32_t g = b->gen.load(std::memory_order_acquire);
        if (!g)
            continue;
        if (g != b->w_gen) { // a new owner: its clocks start from zero
            b->w_gen = g;
            b->w_cpu_ns = 0;
            std::fill(std::begin(b->w_bucket), std::end(b->w_bucket), 0);
            b->w_switches[0] = b->w_switches[1] = 0;
        }
        ThreadRow t{};
        t.tid = b->tid.load(std::memory_order_relaxed);
        t.cpu_ns = snapshot(*b);
        bool any = t.cpu_ns != 0;
        for (size_t k = 1; k < kBuckets; ++k) {
            const uint64_t v = b->ring.bucket[k].load(std::memory_order_relaxed);
            const uint64_t d = v >= b->w_bucket[k] ? v - b->w_bucket[k] : v;
            b->w_bucket[k] = v;
            t.b[k] = ticks_ns(d);
            r.b[k] += t.b[k];
            any = any || d;
        }
        for (int k = 0; k < 2; ++k) {
            const uint64_t v = b->switches[k].load(std::memory_order_relaxed);
            t.sw[k] = v >= b->w_switches[k] ? v - b->w_switches[k] : v;
            b->w_switches[k] = v;
            r.sw[k] += t.sw[k];
            any = any || t.sw[k];
        }
        r.threads_cpu_ns += t.cpu_ns;
        if (any) {
            std::memcpy(t.label, b->label, sizeof t.label);
            t.label[sizeof t.label - 1] = 0;
            r.threads.push_back(t);
        }
    }
    if (const auto it = early.find(frame); it != early.end()) {
        for (const auto& [id, v] : it->second)
            r.set(id, v);
        early.erase(it);
    }
    rows.push_back(std::move(r));
}

void Writer::set(uint64_t frame, uint32_t id, int64_t v) {
    if (!id || id > kMaxLedgerColumns)
        return;
    for (auto it = rows.rbegin(); it != rows.rend(); ++it)
        if (it->frame == frame) {
            it->set(id, v);
            return;
        }
    if (any_present && frame <= written_frame)
        g_late.fetch_add(1, std::memory_order_relaxed); // its row is written
    else
        early[frame].emplace_back(id, v); // its present has not come yet
}

// The column names, once: the built-in ones, a column per bucket, then every registered column (fixed from here).
void Writer::header() {
    {
        std::lock_guard<std::mutex> lk(g_cols_mu);
        g_header_out = true;
        file_cols = g_ncols.load(std::memory_order_relaxed);
    }
    frames.add("frame\tshown\tt_us\tinterval_us\tsnap_lag_us\tproc_cpu_us\tthreads_cpu_us");
    for (size_t b = 1; b < kBuckets; ++b)
        frames.addf("\t%s_us", name(Bucket(b)));
    frames.add("\tcpu_switches_vol\tcpu_switches_pre");
    for (uint32_t id = 1; id <= file_cols; ++id)
        frames.addf("\t%s", g_cols[id].name);
    frames.add("\n");
    header_done = true;
}

void Writer::write_row(const Row& r) {
    auto us = [](uint64_t ns) { return (unsigned long long)((ns + 500) / 1000); };
    frames.addf("%llu\t%d\t%llu\t", (unsigned long long)r.frame, int(r.shown), (unsigned long long)run_us_of(r.tsc));
    if (r.prev_tsc && r.tsc >= r.prev_tsc)
        frames.addf("%llu", us(ticks_ns(r.tsc - r.prev_tsc)));
    else
        frames.add("NA");
    frames.addf("\t%llu\t%llu\t%llu", us(ticks_ns(r.snap_tsc > r.tsc ? r.snap_tsc - r.tsc : 0)), us(r.proc_cpu_ns),
                us(r.threads_cpu_ns));
    for (size_t b = 1; b < kBuckets; ++b)
        frames.addf("\t%llu", us(r.b[b]));
    frames.addf("\t%llu\t%llu", (unsigned long long)r.sw[0], (unsigned long long)r.sw[1]);
    bool na_required = false;
    for (uint32_t id = 1; id <= file_cols; ++id) {
        if (r.has >> id & 1) {
            frames.addf("\t%lld", (long long)r.col[id]);
        } else {
            frames.add("\tNA");
            g_cols[id].na.fetch_add(1, std::memory_order_relaxed);
            na_required = na_required || g_cols[id].required;
        }
    }
    if (na_required)
        g_na_rows.fetch_add(1, std::memory_order_relaxed);
    frames.add("\n");
    written_frame = std::max(written_frame, r.frame);
    {
        std::lock_guard<std::mutex> lk(g_totals_mu);
        ++g_totals.rows;
        if (r.prev_tsc && r.tsc >= r.prev_tsc) {
            ++g_totals.intervals;
            g_totals.interval_ns += ticks_ns(r.tsc - r.prev_tsc);
        }
        for (size_t b = 1; b < kBuckets; ++b)
            g_totals.bucket_ns[b] += r.b[b];
        for (uint32_t id = 1; id <= file_cols; ++id)
            if (r.has >> id & 1) {
                ++g_totals.col_rows[id];
                g_totals.col[id] += r.col[id];
            }
    }
    constexpr uint64_t kMinNs = 50'000; // a thread's row when it ran or held a bucket this long
    for (const ThreadRow& t : r.threads) {
        constexpr uint64_t kMinSwitches = 50; // ... or switched this often (a storm of short blocks)
        bool big = t.cpu_ns >= kMinNs || t.sw[0] + t.sw[1] >= kMinSwitches;
        for (size_t b = 1; b < kBuckets; ++b)
            big = big || t.b[b] >= kMinNs;
        if (!big)
            continue;
        frame_threads.addf("%llu\t%u\t%s\t%llu", (unsigned long long)r.frame, t.tid, t.label[0] ? t.label : "-",
                           us(t.cpu_ns));
        for (size_t b = 1; b < kBuckets; ++b)
            frame_threads.addf("\t%llu", us(t.b[b]));
        frame_threads.addf("\t%llu\t%llu\n", (unsigned long long)t.sw[0], (unsigned long long)t.sw[1]);
    }
    g_rows.fetch_add(1, std::memory_order_relaxed);
}

void Writer::flush_rows(bool all) {
    const uint64_t required = g_required.load(std::memory_order_relaxed);
    while (!rows.empty()) {
        const Row& r = rows.front();
        if (!((r.has & required) == required || all || latest_frame >= r.frame + cfg.lag_frames))
            break;
        if (!header_done)
            header();
        write_row(r);
        rows.pop_front();
    }
    // Values for frames whose row is written (or that had no present; at the end, every one left) came too late.
    while (!early.empty() && ((any_present && early.begin()->first <= written_frame) || all)) {
        g_late.fetch_add(early.begin()->second.size(), std::memory_order_relaxed);
        early.erase(early.begin());
    }
    frames.flush();
    frame_threads.flush();
}

// ---------------------------------------------------------------- the loop
void Writer::handle(Note& n) {
    switch (n.kind) {
    case kMark:
        if (windowed)
            decide(n.frame + 1, n.tsc);
        break;
    case kBusy:
        if (busy_base == FrameSpec::kNoBusy) {
            busy_base = n.frame;
            DIAG(perf_busy_frame, "frame=%llu", (unsigned long long)n.frame); // perf.py's busy+ segments
        }
        break;
    case kPresent:
        present(n.frame, n.tsc, n.a != 0);
        run_hooks(n.frame, n.tsc, false);
        break;
    case kSet:
        set(n.frame, uint32_t(n.a), int64_t(n.b));
        break;
    case kDump:
        dump_within(n.text, kRequestedDumpS, dump_budget_bytes() / 4 * 3);
        break;
    default:
        break;
    }
}

void Writer::cycle(bool last) {
    uint64_t sync_to = 0;
    for (;;) {
        Note& n = g_notes[g_deq & (kNotes - 1)];
        if (n.seq.load(std::memory_order_acquire) != g_deq + 1)
            break;
        if (n.kind == kSync)
            sync_to = std::max(sync_to, n.frame);
        else
            handle(n);
        n.seq.store(g_deq + kNotes, std::memory_order_release);
        ++g_deq;
    }
    if (const uint64_t t = now(); t - last_calib >= tsc_hz() || last) {
        calibrate();
        last_calib = t;
    }
    drain();
    flush_rows(last);
    if (sync_to)
        g_synced.store(sync_to, std::memory_order_release);
}

void Writer::finish() {
    cycle(false); // the last notes, then the hooks' last values, before the last rows
    run_hooks(0, 0, true);
    cycle(true);
    if (out) {
        delete out;
        out = nullptr;
        host::os::close(stream_fd);
        DIAG(timeline_dump, "reason=stream file=timeline/trace.tlb records=%llu lost=%llu",
             (unsigned long long)g_streamed.load(), (unsigned long long)g_lost.load());
    }
    unmap_pages(tmp, tmp_cap * sizeof(Record));
    tmp = nullptr;
    for (auto& fd : g_fds)
        fd.store(host::os::kNoFd);
    if (!header_done && frames.fd >= 0)
        header();
    frames.close();
    {
        std::lock_guard<std::mutex> lk(g_cols_mu);
        g_header_out = false; // no file open: the next start's may take new columns
    }
    frame_threads.close();
    if (any_present) {
        char na[400] = "";
        size_t used = 0;
        for (uint32_t id = 1; id <= file_cols; ++id)
            if (const uint64_t n = g_cols[id].na.load(); n && used + 1 < sizeof na) {
                const int k = std::snprintf(na + used, sizeof na - used, "%s%s:%llu", used ? "," : "", g_cols[id].name,
                                            (unsigned long long)n);
                used += k > 0 ? std::min(size_t(k), sizeof na - 1 - used) : 0;
            }
        DIAG(perf_ledger, "rows=%llu na_rows=%llu late=%llu notes_dropped=%llu na=%s file=perf/frames.tsv",
             (unsigned long long)g_rows.load(), (unsigned long long)g_na_rows.load(), (unsigned long long)g_late.load(),
             (unsigned long long)g_notes_dropped.load(), na[0] ? na : "-");
    }
}

void writer_main(void*) {
    g_writer_tid.store(host::os::thread_id());
    t_writer = true;
    set_thread_name("tl_writer");
    Writer& w = *g_w;
    while (!g_stop.load(std::memory_order_acquire)) {
        g_wake.store(0, std::memory_order_release);
        if (g_notes[g_deq & (kNotes - 1)].seq.load(std::memory_order_acquire) != g_deq + 1 &&
            !g_stop.load(std::memory_order_acquire)) {
            host::os::wait_u32(g_wake, 0, 20'000'000);
        }
        w.cycle(false);
    }
    g_on.store(false, std::memory_order_release);
    w.finish();
    g_writer_tid.store(0);
    g_done.store(true, std::memory_order_release);
}

void nap_us(long us) {
    host::os::sleep_ns(uint64_t(us) * 1000);
}

} // namespace

// ---------------------------------------------------------------- producers
void frame_mark(uint64_t frame) {
    const uint64_t t = now();
    if (enabled(Ch::frame)) {
        static constinit Site site{"frame", __FILE__, __LINE__, Ch::frame, Bucket::none};
        emit(site, Kind::FrameMark, t, 0, 0, frame);
    }
    if (config().frames)
        post(
            [&](Note& n) {
                n.kind = kMark;
                n.frame = frame;
                n.tsc = t;
            },
            false);
}

void note_busy_frame(uint64_t frame) {
    post(
        [&](Note& n) {
            n.kind = kBusy;
            n.frame = frame;
        },
        false);
}

void ledger_present(uint64_t frame, bool shown) {
    if (!g_on.load(std::memory_order_acquire))
        return; // no writer (no run folder): nothing to note
    const uint64_t t = now();
    if (const uint64_t last = g_last_present_tsc.exchange(t, std::memory_order_relaxed); last && t > last) {
        const uint64_t n = g_intervals.fetch_add(1, std::memory_order_relaxed);
        g_interval_us[n % kDumpMedianOf].store(uint32_t(std::min<uint64_t>(ticks_ns(t - last) / 1000, ~0u)),
                                               std::memory_order_relaxed);
    }
    post(
        [&](Note& n) {
            n.kind = kPresent;
            n.frame = frame;
            n.tsc = t;
            n.a = shown;
        },
        true);
}

uint32_t ledger_column(const char* name, bool required) {
    const char* why = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_cols_mu);
        const uint32_t n = g_ncols.load(std::memory_order_relaxed);
        for (uint32_t id = 1; id <= n; ++id)
            if (std::strcmp(g_cols[id].name, name) == 0) {
                if (required && !g_cols[id].required && !g_header_out) {
                    g_cols[id].required = true;
                    g_required.fetch_or(1ull << id);
                }
                return id;
            }
        if (g_header_out)
            why = "header_written";
        else if (n == kMaxLedgerColumns || !name[0] || std::strlen(name) >= sizeof g_cols[0].name)
            why = n == kMaxLedgerColumns ? "too_many" : "bad_name";
        if (!why) {
            const uint32_t id = n + 1;
            std::strcpy(g_cols[id].name, name);
            g_cols[id].required = required;
            if (required)
                g_required.fetch_or(1ull << id);
            g_ncols.store(id, std::memory_order_release);
            return id;
        }
    }
    g_columns_late.fetch_add(1, std::memory_order_relaxed);
    char q[80];
    DIAG(perf_column_late, "column=%s why=%s", quote(q, sizeof q, name), why);
    return 0;
}

void ledger_set(uint64_t frame, uint32_t column, int64_t value) {
    if (__builtin_expect(t_writer, 0) && g_w) { // a ledger hook: at once, before the rows it may complete are flushed
        g_w->set(frame, column, value);
        return;
    }
    if (column)
        post(
            [&](Note& n) {
                n.kind = kSet;
                n.frame = frame;
                n.a = column;
                n.b = uint64_t(value);
            },
            false);
}

bool ledger_totals(LedgerTotals* out) {
    std::unique_lock<std::mutex> lk(g_totals_mu, std::try_to_lock);
    if (!lk.owns_lock())
        return false;
    *out = g_totals;
    return true;
}

uint32_t ledger_column_id(const char* name) {
    std::lock_guard<std::mutex> lk(g_cols_mu);
    const uint32_t n = g_ncols.load(std::memory_order_relaxed);
    for (uint32_t id = 1; id <= n; ++id)
        if (std::strcmp(g_cols[id].name, name) == 0)
            return id;
    return 0;
}

uint64_t ledger_column_na(uint32_t column) {
    return column && column <= kMaxLedgerColumns ? g_cols[column].na.load(std::memory_order_relaxed) : 0;
}

// ledger_gpu's columns (the GPU agent owns these names; design.md "Contract between agents").
namespace {
const uint32_t kGpuBusyColumn = ledger_column("gpu_busy_us", true);
std::atomic<uint32_t> g_gpu_queue_cols[kLedgerQueues] = {}; // ledger_gpu_queues: the queues that exist
} // namespace

uint32_t ledger_gpu_queues(uint32_t queues) {
    char name[16];
    uint32_t n = 0;
    for (uint32_t q = 0; q < std::min(queues, kLedgerQueues); ++q) {
        std::snprintf(name, sizeof name, "gpu_q%u_us", q);
        if (const uint32_t id = ledger_column(name)) {
            g_gpu_queue_cols[q].store(id, std::memory_order_relaxed);
            ++n;
        }
    }
    return n;
}

void ledger_gpu(uint64_t frame, uint64_t union_busy_ns, const uint64_t* per_queue_busy_ns, uint32_t queues) {
    ledger_set(frame, kGpuBusyColumn, int64_t((union_busy_ns + 500) / 1000));
    for (uint32_t q = 0; q < std::min(queues, kLedgerQueues); ++q)
        ledger_set(frame, g_gpu_queue_cols[q].load(std::memory_order_relaxed),
                   int64_t((per_queue_busy_ns[q] + 500) / 1000));
}

bool add_ledger_hook(LedgerHook hook) {
    for (auto& h : g_hooks) {
        LedgerHook none = nullptr;
        if (h.load() == hook || h.compare_exchange_strong(none, hook))
            return true;
    }
    return false;
}

void remove_ledger_hook(LedgerHook hook) {
    for (auto& h : g_hooks) {
        LedgerHook want = hook;
        h.compare_exchange_strong(want, nullptr);
    }
}

bool owns_fd(host::os::Fd fd) {
    for (const auto& f : g_fds)
        if (fd >= 0 && f.load(std::memory_order_relaxed) == fd)
            return true;
    return false;
}

// The gap a stutter needs for a dump: max(kDumpMinGapNs, kDumpMedianFactor x the median present interval); the
// floor alone until 8 intervals are known.
uint64_t dump_threshold_ns() {
    const uint64_t n = std::min<uint64_t>(g_intervals.load(std::memory_order_relaxed), kDumpMedianOf);
    if (n < 8)
        return kDumpMinGapNs;
    uint32_t v[kDumpMedianOf];
    for (uint64_t i = 0; i < n; ++i)
        v[i] = g_interval_us[i].load(std::memory_order_relaxed);
    std::nth_element(v, v + n / 2, v + n);
    return std::max<uint64_t>(kDumpMinGapNs, uint64_t(v[n / 2]) * 1000 * kDumpMedianFactor);
}

void request_dump(const char* reason, uint64_t gap_ns) {
    if (!g_on.load(std::memory_order_acquire))
        return;
    if (gap_ns && gap_ns < dump_threshold_ns()) {
        g_below_rule.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint64_t t = now();
    uint64_t last = g_last_dump_tsc.load(std::memory_order_relaxed);
    if ((last && t - last < uint64_t(kRequestedDumpS * double(tsc_hz()))) || g_requested.load() >= kMaxRequestedDumps ||
        !g_last_dump_tsc.compare_exchange_strong(last, t)) {
        g_rate_limited.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_requested.fetch_add(1);
    post(
        [&](Note& n) {
            n.kind = kDump;
            n.text = reason;
        },
        true);
}

void sync() {
    if (!g_on.load(std::memory_order_acquire) || on_writer_thread())
        return;
    const uint64_t ticket = g_sync_req.fetch_add(1) + 1;
    for (int i = 0; i < 5000; ++i) {
        if (post(
                [&](Note& n) {
                    n.kind = kSync;
                    n.frame = ticket;
                },
                true))
            break;
        nap_us(1000);
    }
    for (int i = 0; i < 25000 && g_synced.load(std::memory_order_acquire) < ticket && !g_done.load(); ++i)
        nap_us(200);
}

namespace detail {

void writer_start(const Config& cfg) {
    if (!g_done.load())
        writer_stop();
    if (!g_done.load())
        return; // the last one is still writing: keep it
    delete g_w; // never freed while its thread may run: the process's end does not wait for it
    g_w = new Writer();
    g_w->cfg = cfg;
    for (auto* c : {&g_lost, &g_streamed, &g_below_rule, &g_rate_limited, &g_intervals, &g_last_present_tsc, &g_rows,
                    &g_na_rows, &g_late, &g_notes_dropped})
        c->store(0);
    for (auto& c : g_cols)
        c.na.store(0);
    g_sync_req.store(0);
    g_synced.store(0);
    g_last_dump_tsc.store(0);
    g_requested.store(0);
    for (uint64_t i = 0; i < kNotes; ++i)
        g_notes[i].seq.store(i, std::memory_order_relaxed);
    g_enq.store(0);
    g_deq = 0;
    g_stop.store(false);
    g_done.store(false);
    g_w->start(); // here, not on the writer: the stream and the ledger's baseline begin before start() returns
    g_on.store(true, std::memory_order_release);
    // The writer takes no signal: the host's (the sampler's, the stop report's) are for guest and host threads.
    if (const int rc = host::os::start_detached_thread(writer_main, nullptr); rc != 0) {
        g_on.store(false);
        g_done.store(true);
        DIAG(timeline_write_failed, "file=- os_error=%d what=writer_thread", rc);
    }
}

void writer_stop() {
    if (g_done.load(std::memory_order_acquire))
        return;
    g_stop.store(true, std::memory_order_release);
    if (on_writer_thread())
        return; // a stop on the writer itself: its loop ends after this cycle
    wake();
    for (int i = 0; i < 2500 && !g_done.load(std::memory_order_acquire); ++i)
        nap_us(200);
}

bool writer_running() {
    return g_on.load(std::memory_order_acquire);
}

bool on_writer_thread() {
    return g_writer_tid.load() == host::os::thread_id();
}

uint64_t writer_lost() {
    return g_lost.load(std::memory_order_relaxed);
}

void writer_stats(Stats& s) {
    s.lost = g_lost.load(std::memory_order_relaxed);
    s.streamed = g_streamed.load(std::memory_order_relaxed);
    s.dumps_below_rule = g_below_rule.load(std::memory_order_relaxed);
    s.dumps_rate_limited = g_rate_limited.load(std::memory_order_relaxed);
    s.ledger_rows = g_rows.load(std::memory_order_relaxed);
    s.ledger_na_rows = g_na_rows.load(std::memory_order_relaxed);
    s.ledger_late = g_late.load(std::memory_order_relaxed);
    s.ledger_columns_refused = g_columns_late.load(std::memory_order_relaxed);
}

} // namespace detail

} // namespace diag::tl
