#include "diag/diag.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

#include "os/clock.h"
#include "os/file.h"
#include "os/thread.h"

namespace diag {

namespace {

const EventInfo kEvents[] = {
#define EV(sym, id, sev, outcome, meaning, next) {id, Sev::sev, outcome, meaning, next},
#define KEY(sym, name, meaning)
#include "diag/events.def"
#undef EV
#undef KEY
};
static_assert(sizeof kEvents / sizeof kEvents[0] == size_t(Ev::count_));

struct KeyRow {
    Key* key;
    const char* meaning;
};

const GameSite kGameSites[] = {
#define SITE(va, sym, how, evidence) {va, Ev::sym, #how, evidence},
#include "diag/game_sites.def"
#undef SITE
};

namespace os = host::os;

// The fallback sink's value until set_fallback_fd: the process's standard error, resolved when written to.
constexpr os::Fd kStandardError = -2;

std::atomic<os::Fd> g_events_fd{os::kNoFd};
std::atomic<os::Fd> g_fallback_fd{kStandardError};
std::atomic<os::Fd> g_test_fd{os::kNoFd};
std::atomic<os::Fd> g_dir_fd{os::kNoFd};
std::atomic<os::Fd> g_stop_fd{os::kNoFd};
std::atomic<uint64_t> g_t0_ns{0};
std::atomic<Site*> g_sites{nullptr};
StopHandler g_stop_handler = nullptr;

uint64_t mono_ns() {
    return os::mono_ns();
}

uint64_t t0_ns() {
    uint64_t t = g_t0_ns.load(std::memory_order_relaxed);
    if (t == 0) { // no run opened: the first use is the origin
        uint64_t want = mono_ns();
        if (g_t0_ns.compare_exchange_strong(t, want))
            t = want;
    }
    return t;
}

// ---------------------------------------------------------------- a formatter with no printf (signal handlers)
struct Out {
    char* p;
    size_t cap;
    size_t n = 0;
    void ch(char c) {
        if (n + 1 < cap)
            p[n++] = c;
    }
    void str(const char* s) {
        while (s && *s)
            ch(*s++);
    }
    void word(const char* s) { // one column: blanks become '_'
        for (; s && *s; ++s)
            ch(*s == ' ' || *s == '\t' ? '_' : *s);
    }
    void dec(uint64_t v, int width = 0, char pad = ' ') {
        char d[24];
        int k = 0;
        do
            d[k++] = char('0' + v % 10);
        while ((v /= 10) && k < 24);
        for (int i = k; i < width; ++i)
            ch(pad);
        while (k)
            ch(d[--k]);
    }
    void hex(uint64_t v) {
        str("0x");
        char d[16];
        int k = 0;
        do
            d[k++] = "0123456789abcdef"[v & 15];
        while ((v >>= 4) && k < 16);
        while (k)
            ch(d[--k]);
    }
    void pad_to(size_t col) {
        while (n < col)
            ch(' ');
        ch(' ');
    }
};

const char* base_name(const char* path) {
    const char* b = path;
    for (const char* q = path; q && *q; ++q)
        if (*q == '/')
            b = q + 1;
    return b;
}

thread_local char t_thread[48];
thread_local bool t_named = false;

void remember_label(uint32_t tid, const char* label);

void thread_column(Out& o) {
    if (!t_thread[0]) {
        char comm[17] = {};
        os::thread_name(comm, sizeof comm);
        Out t{t_thread, sizeof t_thread};
        t.word(comm[0] ? comm : "thread");
        t.ch('/');
        t.dec(os::thread_id());
        t_thread[t.n] = 0;
        remember_label(os::thread_id(), t_thread);
    }
    o.str(t_thread);
}

// ---------------------------------------------------------------- slow spans
struct SpanSlot {
    std::atomic<uint64_t> seq{0}; // 0 while written, else the record's number + 1
    Span s;
};
constexpr size_t kSpanSlots = 4096;
SpanSlot g_spans[kSpanSlots];
std::atomic<uint64_t> g_span_next{0};
thread_local uint64_t t_call_site = 0;
thread_local uint32_t t_waker_tid = 0;
thread_local uint64_t t_waker_site = 0;
std::atomic<StackCapture> g_stack_capture{nullptr};

// Kernel tid -> THREAD column, for naming a thread from another (a waker in gfx.hitch). Open addressing, never
// removed: tids are not reused within a run often enough to matter for a diagnostic. Labels live in a monotonic
// immutable arena published with release/acquire so lock-free readers never observe partially copied strings.
struct LabelSlot {
    std::atomic<uint32_t> tid{0};
    std::atomic<const char*> label{nullptr};
};
constexpr size_t kLabelSlots = 2048;
constexpr size_t kLabelArenaBytes = kLabelSlots * 64;
LabelSlot g_labels[kLabelSlots];
char g_label_arena[kLabelArenaBytes];
std::atomic<size_t> g_label_arena_used{0};

void remember_label(uint32_t tid, const char* label) {
    if (!label || !label[0])
        return;
    const size_t len = std::min<size_t>(std::strlen(label), 47);
    const size_t pos = g_label_arena_used.fetch_add(len + 1, std::memory_order_relaxed);
    if (pos + len + 1 > kLabelArenaBytes)
        return;
    std::memcpy(g_label_arena + pos, label, len);
    g_label_arena[pos + len] = 0;
    const char* published = g_label_arena + pos;
    for (size_t i = 0; i < kLabelSlots; ++i) {
        LabelSlot& s = g_labels[(tid * 2654435761u + i) % kLabelSlots];
        uint32_t cur = s.tid.load(std::memory_order_acquire);
        if (cur == 0 && s.tid.compare_exchange_strong(cur, tid, std::memory_order_acq_rel))
            cur = tid;
        if (cur == tid) {
            s.label.store(published, std::memory_order_release);
            return;
        }
    }
}

// "SEV +SECONDS.MICROS fFRAME THREAD EVENT-ID [n=N] "
void prefix(Out& o, Ev ev, uint64_t n) {
    const EventInfo& e = kEvents[size_t(ev)];
    o.ch(char(e.sev));
    o.str(" +");
    const uint64_t us = now_us();
    o.dec(us / 1000000, 4, '0');
    o.ch('.');
    o.dec(us % 1000000, 6, '0');
    o.str(" f");
    const size_t fcol = o.n + 6;
    if (key::frame.is_set())
        o.dec(key::frame.get());
    else
        o.ch('-');
    o.pad_to(fcol);
    const size_t tcol = o.n + 26;
    thread_column(o);
    o.pad_to(tcol);
    const size_t icol = o.n + 22;
    o.str(e.id);
    o.pad_to(icol);
    if (n > 1) {
        o.str("n=");
        o.dec(n);
        o.ch(' ');
    }
}

void suffix(Out& o, const Site& s, uint64_t n) {
    if (s.count_group) {
        o.ch(' ');
        o.str(s.count_group);
    }
    if (n == 8) {
        o.str(" more_at=16");
    }
    o.str(" src=");
    o.str(base_name(s.file));
    o.ch(':');
    o.dec(uint64_t(s.line));
    o.ch('\n');
}

os::Fd sink() {
    const os::Fd t = g_test_fd.load(std::memory_order_relaxed);
    if (t >= 0)
        return t;
    const os::Fd fd = g_events_fd.load(std::memory_order_relaxed);
    if (fd >= 0)
        return fd;
    const os::Fd fallback = g_fallback_fd.load(std::memory_order_relaxed);
    return fallback == kStandardError ? os::standard_error() : fallback;
}

void put(os::Fd fd, const char* p, size_t n) {
    if (fd >= 0)
        os::write_all(fd, p, n);
}

void link(Site& s) {
    Site* head = g_sites.load(std::memory_order_relaxed);
    do
        s.next.store(head, std::memory_order_relaxed);
    while (!g_sites.compare_exchange_weak(head, &s, std::memory_order_release, std::memory_order_relaxed));
}

void count(Site& s, uint64_t n) {
    if (n == 1)
        link(s);
}

void write_line(Site& s, uint64_t n, const char* body) {
    char buf[2048];
    Out o{buf, sizeof buf - 1};
    prefix(o, s.ev, n);
    o.str(body);
    // a line that ran out of room still ends with its source and a newline
    if (o.n > sizeof buf - 96)
        o.n = sizeof buf - 96;
    suffix(o, s, n);
    s.written.store(n, std::memory_order_relaxed);
    put(sink(), buf, o.n);
}

void write_registry(os::Fd dir) {
    const os::Fd fd = os::create_in(dir, "registry.tsv", os::Create::truncate);
    if (fd < 0)
        return;
    std::string_view head = "kind\tid\tseverity\toutcome\tmeaning\tnext\n";
    put(fd, head.data(), head.size());
    char buf[1024];
    for (const EventInfo& e : kEvents) {
        const int n = std::snprintf(buf, sizeof buf, "event\t%s\t%c\t%s\t%s\t%s\n", e.id, char(e.sev), e.outcome,
                                    e.meaning, e.next);
        put(fd, buf, size_t(std::min(n, int(sizeof buf) - 1)));
    }
    static const KeyRow keys[] = {
#define EV(sym, id, sev, outcome, meaning, next)
#define KEY(sym, name, meaning) {&key::sym, meaning},
#include "diag/events.def"
#undef EV
#undef KEY
    };
    for (const KeyRow& k : keys) {
        const int n = std::snprintf(buf, sizeof buf, "key\t%s\t-\t-\t%s\t-\n", k.key->name, k.meaning);
        put(fd, buf, size_t(std::min(n, int(sizeof buf) - 1)));
    }
    for (const GameSite& g : kGameSites) {
        const int n = std::snprintf(buf, sizeof buf, "site\t0x%llx\t%c\t%s\t%s (%s)\t-\n", (unsigned long long)g.va,
                                    char(kEvents[size_t(g.ev)].sev), kEvents[size_t(g.ev)].id, g.evidence, g.how);
        put(fd, buf, size_t(std::min(n, int(sizeof buf) - 1)));
    }
    os::close(fd);
}

// ---------------------------------------------------------------- flight recorder
constexpr uint32_t kRing = 64;
struct Ring {
    TraceRec recs[kRing];
    std::atomic<uint32_t> head{0};
    char thread[48];
    Ring* next = nullptr;
};
std::atomic<Ring*> g_rings{nullptr};
thread_local Ring* t_ring = nullptr;

} // namespace

#define EV(sym, id, sev, outcome, meaning, next)
#define KEY(sym, name, meaning) constinit Key key::sym{name};
#include "diag/events.def"
#undef EV
#undef KEY

const EventInfo& info(Ev ev) {
    return kEvents[size_t(ev)];
}

uint64_t clock_origin_ns() {
    return t0_ns();
}

uint64_t now_us() {
    const uint64_t t0 = t0_ns();
    const uint64_t now = mono_ns();
    return now > t0 ? (now - t0) / 1000 : 0;
}

void span_record(char kind, const char* what, uint64_t object, uint64_t site, uint64_t start_us, uint64_t end_us) {
    const uint64_t n = g_span_next.fetch_add(1, std::memory_order_relaxed);
    SpanSlot& slot = g_spans[n % kSpanSlots];
    slot.seq.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    char name[64];
    Out t{name, sizeof name};
    thread_column(t);
    const size_t len = std::min(t.n, sizeof slot.s.thread - 1);
    std::memcpy(slot.s.thread, name, len);
    slot.s.thread[len] = 0;
    slot.s.kind = kind;
    slot.s.what = what;
    slot.s.object = object;
    slot.s.site = site;
    slot.s.start_us = start_us;
    slot.s.end_us = end_us;
    std::memset(slot.s.frames, 0, sizeof slot.s.frames);
    const uint64_t dur_us = (end_us > start_us) ? (end_us - start_us) : 0;
    if (StackCapture capture = g_stack_capture.load(std::memory_order_relaxed);
        capture && kind == 'w' && dur_us >= kSpanUnwindMinUs)
        capture(slot.s.frames, 4);
    if (!slot.s.frames[0])
        slot.s.frames[0] = site;
    slot.s.waker_tid = t_waker_tid;
    slot.s.waker_site = t_waker_site;
    t_waker_tid = 0;
    t_waker_site = 0;
    slot.seq.store(n + 1, std::memory_order_release);
}

std::atomic<OpenSpans> g_open_spans{nullptr};
void set_open_spans(OpenSpans fn) {
    g_open_spans.store(fn, std::memory_order_release);
}

size_t spans_between(uint64_t t0_us, uint64_t t1_us, Span* out, size_t max) {
    std::vector<std::pair<uint64_t, Span>> hits; // (overlap, span)
    if (const OpenSpans open = g_open_spans.load(std::memory_order_acquire)) {
        Span extra[64];
        const size_t k = open(t0_us, t1_us, extra, 64);
        for (size_t i = 0; i < k; ++i) {
            const uint64_t a = std::max(extra[i].start_us, t0_us), b = std::min(extra[i].end_us, t1_us);
            if (b > a)
                hits.emplace_back(b - a, extra[i]);
        }
    }
    for (SpanSlot& slot : g_spans) {
        const uint64_t seq = slot.seq.load(std::memory_order_acquire);
        if (!seq)
            continue;
        Span s;
        std::memcpy(&s, &slot.s, sizeof s);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) != seq) // rewritten while read
            continue;
        const uint64_t a = std::max(s.start_us, t0_us), b = std::min(s.end_us, t1_us);
        if (b > a)
            hits.emplace_back(b - a, s);
    }
    std::sort(hits.begin(), hits.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    const size_t n = std::min(max, hits.size());
    for (size_t i = 0; i < n; ++i)
        out[i] = hits[i].second;
    return n;
}

const char* thread_label() {
    char name[64];
    Out t{name, sizeof name};
    thread_column(t); // fills t_thread on first use
    return t_thread;
}

void set_span_waker(uint32_t tid, uint64_t site) {
    t_waker_tid = tid;
    t_waker_site = site;
}

std::atomic<Profiler> g_profiler{nullptr};
std::atomic<Watcher> g_watcher{nullptr};
void set_profiler(Profiler fn, Watcher watch) {
    g_watcher.store(watch, std::memory_order_release);
    g_profiler.store(fn, std::memory_order_release);
}
void watch_thread(const char* thread) {
    if (const Watcher fn = g_watcher.load(std::memory_order_acquire))
        fn(thread);
}
size_t profile(const char* thread, uint64_t t0_us, uint64_t t1_us, char* out, size_t cap) {
    const Profiler fn = g_profiler.load(std::memory_order_acquire);
    if (cap)
        out[0] = 0;
    return fn ? fn(thread, t0_us, t1_us, out, cap) : 0;
}

void set_stack_capture(StackCapture fn) {
    g_stack_capture.store(fn, std::memory_order_relaxed);
}

void thread_label_of(uint32_t tid, char* out, size_t cap) {
    out[0] = 0;
    for (size_t i = 0; i < kLabelSlots && cap; ++i) {
        const LabelSlot& s = g_labels[(tid * 2654435761u + i) % kLabelSlots];
        const uint32_t cur = s.tid.load(std::memory_order_acquire);
        if (cur == 0)
            return;
        if (cur == tid) {
            if (const char* lbl = s.label.load(std::memory_order_acquire)) {
                std::strncpy(out, lbl, cap - 1);
                out[cap - 1] = 0;
            }
            return;
        }
    }
}

void for_each_thread_label(void (*fn)(uint32_t tid, const char* label, void* arg), void* arg) noexcept {
    if (!fn)
        return;
    for (const LabelSlot& s : g_labels) {
        const uint32_t tid = s.tid.load(std::memory_order_acquire);
        const char* lbl = tid ? s.label.load(std::memory_order_acquire) : nullptr;
        if (lbl && lbl[0] != 0)
            fn(tid, lbl, arg);
    }
}

void set_call_site(uint64_t site) {
    t_call_site = site;
}
uint64_t call_site() {
    return t_call_site;
}

namespace {
std::atomic<ThreadHook> g_thread_hook{nullptr};
std::atomic<ThreadNameHook> g_thread_name_hook{nullptr};
thread_local bool t_hooked = false;
} // namespace

void set_thread_hook(ThreadHook fn) {
    g_thread_hook.store(fn, std::memory_order_release);
}

void set_thread_name_hook(ThreadNameHook fn) {
    g_thread_name_hook.store(fn, std::memory_order_release);
}

void set_thread_name(const char* name) {
    t_named = true;
    Out t{t_thread, sizeof t_thread};
    t.word(name);
    t.ch('/');
    t.dec(os::thread_id());
    t_thread[t.n] = 0;
    if (t_ring)
        std::memcpy(t_ring->thread, t_thread, sizeof t_ring->thread);
    remember_label(os::thread_id(), t_thread);
    tl::name_thread(t_thread);
    if (const ThreadNameHook fn = g_thread_name_hook.load(std::memory_order_acquire))
        fn(name);
    run_thread_hook();
}

bool has_thread_name() noexcept {
    return t_named;
}

void run_thread_hook() {
    if (t_hooked)
        return;
    if (const ThreadHook fn = g_thread_hook.load(std::memory_order_acquire)) {
        t_hooked = true;
        fn();
    }
}

namespace {
// timeline null: tl::config_from_env(), read once events.log is open so a bad value's event lands in it.
bool open_run_with(const char* dir, tl::ConfigLookup lookup, void* ctx) {
    if (const char* t0 = std::getenv("VKX_DIAG_T0_NS"))
        g_t0_ns.store(std::strtoull(t0, nullptr, 10));
    else
        g_t0_ns.store(mono_ns()); // the run's clock starts with the host; run.start says when (mono_ns)
    const os::Fd dfd = os::open_directory(dir);
    if (dfd < 0)
        return false;
    const os::Fd efd = os::create_in(dfd, "events.log", os::Create::append);
    if (efd < 0) {
        os::close(dfd);
        return false;
    }
    g_dir_fd.store(dfd);
    g_events_fd.store(efd);
    write_registry(dfd);
    // The timeline's settings are read only now, with events.log open: one it cannot read is recorded there.
    tl::start(lookup ? tl::config_from(lookup, ctx) : tl::config_from_env());
    return true;
}
} // namespace

bool open_run(const char* dir, tl::ConfigLookup lookup, void* ctx) {
    return open_run_with(dir, lookup, ctx);
}

bool open_run(const char* dir) {
    return open_run_with(dir, nullptr, nullptr);
}

bool open_run_from_env() {
    const char* dir = std::getenv("VKX_RUN_DIR");
    return dir && *dir && open_run(dir);
}

bool has_run() {
    return g_events_fd.load() >= 0;
}

os::Fd run_dir_fd() {
    return g_dir_fd.load();
}

os::Fd stop_fd() {
    os::Fd fd = g_stop_fd.load();
    if (fd >= 0)
        return fd;
    const os::Fd dir = g_dir_fd.load();
    if (dir < 0)
        return os::kNoFd;
    const os::Fd opened = os::create_in(dir, "stop.txt", os::Create::append);
    if (opened < 0)
        return os::kNoFd;
    if (!g_stop_fd.compare_exchange_strong(fd, opened)) {
        os::close(opened);
        return fd;
    }
    return opened;
}

os::Fd create_file(const char* sub, const char* name) {
    const os::Fd dir = g_dir_fd.load();
    if (dir < 0)
        return os::kNoFd;
    if (!sub || !*sub)
        return os::create_in(dir, name, os::Create::truncate);
    char path[256];
    std::snprintf(path, sizeof path, "%s", sub);
    for (char* p = path; (p = std::strchr(p + 1, '/'));) { // each parent of a nested sub ("gpu/nvperf")
        *p = 0;
        os::make_directory_in(dir, path);
        *p = '/';
    }
    if (!os::make_directory_in(dir, sub))
        return os::kNoFd;
    std::snprintf(path, sizeof path, "%s/%s", sub, name);
    return os::create_in(dir, path, os::Create::truncate);
}

void vemit(Site& s, uint64_t n, const char* fmt, va_list ap) {
    count(s, n);
    char body[1536];
    const int k = std::vsnprintf(body, sizeof body, fmt, ap);
    if (k < 0)
        body[0] = 0;
    write_line(s, n, body);
}

void emit(Site& s, uint64_t n, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vemit(s, n, fmt, ap);
    va_end(ap);
}

void emit_raw(Site& s, const char* body) {
    const uint64_t n = s.count.fetch_add(1, std::memory_order_relaxed) + 1;
    count(s, n);
    write_line(s, n, body);
}

void set_stop_handler(StopHandler h) {
    g_stop_handler = h;
}

void stop(Site& s, int exit_code, const char* fmt, ...) {
    char body[1024];
    va_list ap;
    va_start(ap, fmt);
    const int k = std::vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    if (k < 0)
        body[0] = 0;
    emit_raw(s, body);
    write_stop_minidump();
    if (g_stop_handler)
        g_stop_handler(s.ev, exit_code, body);
    write_totals();
    os::exit_now(exit_code);
}

void write_totals() {
    tl::finish(); // once: its own events are counted below
    static constinit Site totals_site{Ev::diag_count, __FILE__, __LINE__};
    for (Site* s = g_sites.load(std::memory_order_acquire); s; s = s->next.load(std::memory_order_relaxed)) {
        const uint64_t c = s->count.load(std::memory_order_relaxed);
        if (c <= s->written.load(std::memory_order_relaxed))
            continue;
        char buf[512];
        Out o{buf, sizeof buf - 1};
        prefix(o, Ev::diag_count, 0);
        o.str("event=");
        o.str(kEvents[size_t(s->ev)].id);
        o.str(" n=");
        o.dec(c);
        o.str(" at=");
        o.str(base_name(s->file));
        o.ch(':');
        o.dec(uint64_t(s->line));
        if (s->count_group) {
            o.ch(' ');
            o.str(s->count_group);
        }
        o.str(" src=");
        o.str(base_name(totals_site.file));
        o.ch(':');
        o.dec(uint64_t(totals_site.line));
        o.ch('\n');
        s->written.store(c, std::memory_order_relaxed);
        put(sink(), buf, o.n);
    }
}

uint64_t total(Ev ev) {
    uint64_t sum = 0;
    for (Site* s = g_sites.load(std::memory_order_acquire); s; s = s->next.load(std::memory_order_relaxed))
        if (s->ev == ev)
            sum += s->count.load(std::memory_order_relaxed);
    return sum;
}

const char* quote(char* out, size_t cap, const char* text) {
    Out o{out, cap};
    o.ch('"');
    for (const char* p = text; p && *p && o.n + 4 < cap; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\') {
            o.ch('\\');
            o.ch(char(c));
        } else if (c == '\n') {
            o.str("\\n");
        } else if (c < 0x20 || c == 0x7f) {
            o.ch(' ');
        } else {
            o.ch(char(c));
        }
    }
    o.ch('"');
    out[o.n] = 0;
    return out;
}

void write_keys(os::Fd fd) {
    static Key* const keys[] = {
#define EV(sym, id, sev, outcome, meaning, next)
#define KEY(sym, name, meaning) &key::sym,
#include "diag/events.def"
#undef EV
#undef KEY
    };
    char buf[512];
    Out o{buf, sizeof buf - 1};
    o.str("keys:");
    for (Key* k : keys) {
        if (!k->is_set())
            continue;
        o.ch(' ');
        o.str(k->name);
        o.ch('=');
        o.dec(k->get());
    }
    o.str(" now_us=");
    o.dec(now_us());
    o.ch('\n');
    put(fd, buf, o.n);
}

void trace_record(Site& s, const char* fmt, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    Ring* r = t_ring;
    if (!r) {
        r = new Ring();
        char name[48];
        Out t{name, sizeof name};
        thread_column(t);
        name[t.n] = 0;
        std::memcpy(r->thread, name, sizeof name);
        Ring* head = g_rings.load(std::memory_order_relaxed);
        do
            r->next = head;
        while (!g_rings.compare_exchange_weak(head, r, std::memory_order_release, std::memory_order_relaxed));
        t_ring = r;
    }
    s.count.fetch_add(1, std::memory_order_relaxed);
    const uint32_t i = r->head.load(std::memory_order_relaxed);
    TraceRec& rec = r->recs[i % kRing];
    rec.t_us = now_us();
    rec.site = &s;
    rec.fmt = fmt;
    rec.a[0] = a0;
    rec.a[1] = a1;
    rec.a[2] = a2;
    rec.a[3] = a3;
    r->head.store(i + 1, std::memory_order_release);
}

void write_flight_recorder(os::Fd fd) {
    char buf[1024];
    for (Ring* r = g_rings.load(std::memory_order_acquire); r; r = r->next) {
        const uint32_t head = r->head.load(std::memory_order_acquire);
        if (head == 0)
            continue;
        const uint32_t from = head > kRing ? head - kRing : 0;
        Out o{buf, sizeof buf - 1};
        o.str("  thread ");
        o.str(r->thread);
        o.str(": the last ");
        o.dec(head - from);
        o.str(" of ");
        o.dec(head);
        o.str(" records\n");
        put(fd, buf, o.n);
        for (uint32_t i = from; i < head; ++i) {
            const TraceRec& rec = r->recs[i % kRing];
            Out l{buf, sizeof buf - 1};
            l.str("    D +");
            l.dec(rec.t_us / 1000000, 4, '0');
            l.ch('.');
            l.dec(rec.t_us % 1000000, 6, '0');
            l.ch(' ');
            l.str(rec.site ? kEvents[size_t(rec.site->ev)].id : "?");
            l.ch(' ');
            if (rec.fmt) {
                const int k =
                    std::snprintf(buf + l.n, sizeof buf - 2 - l.n, rec.fmt, rec.a[0], rec.a[1], rec.a[2], rec.a[3]);
                if (k > 0)
                    l.n += std::min(size_t(k), sizeof buf - 2 - l.n);
            }
            l.ch('\n');
            put(fd, buf, l.n);
        }
    }
}

const GameSite* game_site(uint64_t va) {
    for (const GameSite& g : kGameSites)
        if (g.va == va)
            return &g;
    return nullptr;
}

void set_events_fd_for_test(os::Fd fd) {
    g_test_fd.store(fd);
}

size_t count_events_for_test(void (*fn)(void*), void* ctx, const char* event_id) {
    const os::Fd fd = os::memory_file();
    if (fd < 0)
        return 0;
    set_events_fd_for_test(fd);
    fn(ctx);
    set_events_fd_for_test(-1);
    const std::string events = os::read_all(fd);
    os::close(fd);
    const std::string needle = std::string(" ") + event_id + " ";
    size_t n = 0;
    for (size_t at = 0; (at = events.find(needle, at)) != std::string::npos; at += needle.size())
        ++n;
    return n;
}

void set_fallback_fd(os::Fd fd) {
    g_fallback_fd.store(fd);
}

bool owns_fd(os::Fd fd) {
    return fd >= 0 && (fd == g_events_fd.load() || fd == g_dir_fd.load() || fd == g_stop_fd.load() || tl::owns_fd(fd));
}

} // namespace diag
