#pragma once

// diag: what a run reports, and where (native/host/diag/README.md).
//
//   DIAG(gpu_shader_fault, "prog=%016llx addr=%#llx", prog, addr);  // severity from events.def
//   DIAG_TRACE(net_trace, "req=%u status=%u", id, status);             // the flight recorder only (D)
//   diag::stop(site, exit_code, "text")                                // F: the stop handler; never returns
//   diag::key::frame.set(n);                                           // a context key every event and stop reads
//
// An event is one line of <run>/events.log, written with one write() to a file opened O_APPEND (lines of different
// threads and of the recorder never interleave; a crash loses nothing already written):
//
//   SEV +SECONDS.MICROS fFRAME THREAD EVENT-ID [n=N] key=value ... src=FILE:LINE
//
// Each call site counts every hit, writes its first 8 in full and then only the 16th, 32nd, 64th ...; the run's end
// (and every stop) writes a diag.count line for each site whose last hits were not written. A site that never fires
// costs nothing; one that fires and is not written costs one relaxed atomic add.
//
// Without a run folder (VKX_RUN_DIR unset: unit tests, tools started directly) events go to stderr.
// Everything here may be called from any thread; what is async-signal-safe says so.

#include "diag/timeline.h"

#include "os/file.h"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace diag {

enum class Sev : char { F = 'F', E = 'E', W = 'W', I = 'I', D = 'D' };

enum class Ev : uint16_t {
#define EV(sym, id, sev, outcome, meaning, next) sym,
#define KEY(sym, name, meaning)
#include "diag/events.def"
#undef EV
#undef KEY
    count_
};

struct EventInfo {
    const char* id;
    Sev sev;
    const char* outcome; // "-" unless the event ends the run
    const char* meaning;
    const char* next;
};
const EventInfo& info(Ev ev);

// ---------------------------------------------------------------- the run folder
// Opens <dir>/events.log and writes <dir>/registry.tsv. The run's clock starts now (CLOCK_MONOTONIC; VKX_DIAG_T0_NS
// overrides it); run.start carries the origin as mono_ns, so the recorder's lines share the clock. Then starts the
// timeline with tl::config_from(lookup, ctx) (a resolved launch configuration's values by name) or, in the one-argument
// form, tl::config_from_env(): read once events.log is open, so a value it cannot read is a timeline.bad_config event
// in it. Call once, early.
uint64_t clock_origin_ns();
bool open_run(const char* dir, tl::ConfigLookup lookup, void* ctx);
bool open_run(const char* dir);
// open_run(getenv("VKX_RUN_DIR")) when it is set; true when a run folder is open.
bool open_run_from_env();
bool has_run();
// The run folder's descriptor (for files a component writes into it: openat), or -1.
host::os::Fd run_dir_fd();
// <run>/stop.txt, opened on first use (async-signal-safe); -1 without a run folder.
host::os::Fd stop_fd();
// <run>/<sub>/<name> created for writing (sub and its parents made if missing: "gpu/nvperf"); -1 without a run
// folder. Not signal-safe.
host::os::Fd create_file(const char* sub, const char* name);

// Microseconds since the run's clock origin (async-signal-safe).
uint64_t now_us();
// Names the calling thread in the THREAD column ("renderThread_Entry"; "/tid" is added). Unnamed threads show
// their kernel name. A host thread worth profiling names itself: its first call also runs the thread hook.
void set_thread_name(const char* name);
// Run once on each thread worth profiling (installed once by the app: its CPU sampler's timer and the thread's
// context-switch records, app/src/sampler.h): at its first set_thread_name, or at run_thread_hook (every guest thread,
// at its gate's start).
using ThreadHook = void (*)();
void set_thread_hook(ThreadHook fn);
void run_thread_hook();
// Called from set_thread_name(name) on the naming thread (installed by win32 thread policy to route named host and
// runlog-identified threads across asymmetric CCDs without coupling diag or gfx to win32).
using ThreadNameHook = void (*)(const char* name);
void set_thread_name_hook(ThreadNameHook fn);
// The calling thread's THREAD column ("renderThread_Entry/82").
const char* thread_label();
// True once set_thread_name() has explicitly named this thread (false while using the OS comm fallback).
bool has_thread_name() noexcept;

// ---------------------------------------------------------------- call sites
struct Site {
    constexpr Site(Ev e, const char* f, int l, const char* group = nullptr)
        : ev(e), file(f), line(l), count_group(group) {}
    const Ev ev;
    const char* const file;
    const int line;
    const char* const count_group; // optional stable "count_by=field field=value" for per-signature counts
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> written{0}; // the count its last events.log line showed
    std::atomic<Site*> next{nullptr}; // the list of sites that fired (for the totals)
};

// Counts a hit; true when this hit's line is written (the first 8, then each power of two).
inline bool hit(Site& s, uint64_t& n) {
    n = s.count.fetch_add(1, std::memory_order_relaxed) + 1;
    return n <= 8 || (n & (n - 1)) == 0;
}
void emit(Site& s, uint64_t n, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
void vemit(Site& s, uint64_t n, const char* fmt, va_list ap);
// An event line from a signal handler: the body is already formatted (no printf). Counts and writes always.
void emit_raw(Site& s, const char* body);

// Ends the run: writes the F line, then hands over to the stop handler (set_stop_handler: the app's stop report, which
// writes stop.txt and ends the process); without one, the totals and _exit(exit_code). body is key=value text.
using StopHandler = void (*)(Ev ev, int exit_code, const char* body);
void set_stop_handler(StopHandler h);
// Writes at most one small crash minidump (stop.dmp) into the open run folder on Windows (no-op on Linux or without an
// open run folder). `exception_pointers` is an optional Windows EXCEPTION_POINTERS*.
void write_stop_minidump(void* exception_pointers = nullptr) noexcept;
[[noreturn]] void stop(Site& s, int exit_code, const char* fmt, ...) __attribute__((format(printf, 3, 4)));

// A diag.count line for each site whose count passed its last written line (async-signal-safe). Every end of a run
// (its end, each stop) calls it, so it first finishes the timeline (tl::finish: the stream's and ledger's last
// writes, the tail dump).
void write_totals();
// Exact total of every hit of ev so far (every site).
uint64_t total(Ev ev);

// "..." with quotes, backslashes and control characters escaped, into out (always terminated): text=%s.
const char* quote(char* out, size_t cap, const char* text);

// ---------------------------------------------------------------- context keys ("crash keys")
struct Key {
    static constexpr uint64_t kUnset = ~uint64_t{0};
    constexpr Key(const char* n) : name(n) {}
    const char* const name;
    std::atomic<uint64_t> v{kUnset};
    void set(uint64_t x) { v.store(x, std::memory_order_relaxed); }
    void set_max(uint64_t x) {
        uint64_t old = get();
        while ((old == kUnset || x > old) && !v.compare_exchange_weak(old, x, std::memory_order_relaxed)) {
        }
    }
    uint64_t get() const { return v.load(std::memory_order_relaxed); }
    bool is_set() const { return get() != kUnset; }
};
namespace key {
#define EV(sym, id, sev, outcome, meaning, next)
#define KEY(sym, name, meaning) extern Key sym;
#include "diag/events.def"
#undef EV
#undef KEY
} // namespace key
// "keys: frame=3412 last_present_us=91204000 ..." (set keys only) to fd (async-signal-safe).
void write_keys(host::os::Fd fd);

// ---------------------------------------------------------------- the flight recorder (D)
// The last 64 records of each thread, kept in memory and written into stop.txt by a stop. A record holds the format
// and up to four integer or pointer arguments; the text is formatted only when it is written out, so a %s argument
// must point to text that lives for the whole run.
struct TraceRec {
    uint64_t t_us;
    const Site* site;
    const char* fmt;
    uint64_t a[4];
};
void trace_record(Site& s, const char* fmt, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
template <class... A> inline void trace(Site& s, const char* fmt, A... a) {
    static_assert(sizeof...(A) <= 4, "DIAG_TRACE takes at most four arguments");
    static_assert(((std::is_integral_v<A> || std::is_pointer_v<A> || std::is_enum_v<A>) && ...),
                  "DIAG_TRACE arguments are integers or pointers (formatted only when a stop writes them)");
    uint64_t v[4] = {(uint64_t)(a)...};
    trace_record(s, fmt, v[0], v[1], v[2], v[3]);
}
// Every thread's records, oldest first, to fd. Called by a stop (async-signal-safe but for snprintf of integers).
void write_flight_recorder(host::os::Fd fd);

// ---------------------------------------------------------------- slow spans
// Every wait or piece of host work of 2 ms or more, on any thread: the last 4096, in memory. A long frame
// (gfx.hitch) lists the ones that overlapped it, so a stutter names what held it up without a rerun.
constexpr uint64_t kSpanMinUs = 2000;
// Routine waits (2-10 ms) record the span and its immediate call site only; unwinding deeper guest frames via SEH
// (process_vm_readv) is reserved for hitch-scale waits (>= 10 ms) so routine frame waits stay cheap.
constexpr uint64_t kSpanUnwindMinUs = 10000;
struct Span {
    char thread[48];  // the THREAD column's name ("renderThread_Entry/82")
    char kind;        // 'w': a game thread blocked (GuestThread::WaitScope); 'p': a poll streak (short sleeps at one
                      // call, frames[0] only); 'h': host work or a host thread's wait
    const char* what; // static text: the wait or the work
    uint64_t object;  // the handle, address or identity it was about
    uint64_t site;    // the game's call that led here (the Win32 import's return address), or 0
    uint64_t start_us, end_us;
    uint64_t frames[4];  // the game's stack above the wait, innermost first (0: none), when a capturer is set
    uint32_t waker_tid;  // the thread whose signal ended the wait (0: unknown, or it timed out)
    uint64_t waker_site; // the game's call that signalled (SetEvent, ReleaseSemaphore ...)
};
void span_record(char kind, const char* what, uint64_t object, uint64_t site, uint64_t start_us, uint64_t end_us);
// The spans overlapping [t0_us, t1_us], longest overlap first, at most max; returns how many. Includes the open
// spans a source offers (set_open_spans: the Win32 layer's poll streaks still going).
size_t spans_between(uint64_t t0_us, uint64_t t1_us, Span* out, size_t max);
using OpenSpans = size_t (*)(uint64_t t0_us, uint64_t t1_us, Span* out, size_t max);
void set_open_spans(OpenSpans fn);
// The game call the calling thread is inside (set by the Win32 imports that can block; 0 outside one).
void set_call_site(uint64_t site);
uint64_t call_site();
// Who ended the calling thread's current wait: the next span this thread records carries it (and clears it).
void set_span_waker(uint32_t tid, uint64_t site);
// How a game wait's span gets the game's stack (installed by the app, which owns the unwinder): fills up to max
// return addresses, innermost first, and returns how many. Called on the waiting thread after the wait.
using StackCapture = size_t (*)(uint64_t* out, size_t max);
void set_stack_capture(StackCapture fn);
// What a thread was running in [t0_us, t1_us] (the app's CPU sampler): "fn 41% < caller; ... (n samples)" into out,
// returning its length (0: no samples). Installed once; gfx.hitch asks it about a thread that was not waiting.
using Profiler = size_t (*)(const char* thread, uint64_t t0_us, uint64_t t1_us, char* out, size_t cap);
// Watching a thread off CPU too (where it blocks outside any named wait) costs a look every 5 ms, so only threads a
// hitch's chain named are watched: the next stutter through them says where they were blocked.
using Watcher = void (*)(const char* thread);
void set_profiler(Profiler fn, Watcher watch);
size_t profile(const char* thread, uint64_t t0_us, uint64_t t1_us, char* out, size_t cap);
void watch_thread(const char* thread);
// The THREAD column name of another thread, by kernel tid ("" if it never emitted or named itself).
void thread_label_of(uint32_t tid, char* out, size_t cap);
// Signal-safe walk over every thread that named itself (diag::set_thread_name) or emitted a diagnostic line.
void for_each_thread_label(void (*fn)(uint32_t tid, const char* label, void* arg), void* arg) noexcept;
// Host work worth naming in a hitch: records itself if it took kSpanMinUs or more. Every one is also a timeline zone
// (channel host, named by what, arg = object) whose time feeds bucket (tl::Bucket::none: none).
class SlowSpan {
  public:
    explicit SlowSpan(const char* what, uint64_t object = 0, tl::Bucket bucket = tl::Bucket::none)
        : what_(what), object_(object), t0_(now_us()),
          zone_(&tl::text_site(what, tl::Ch::host, bucket), tl::Ch::host, bucket) {
        zone_.set_arg(object);
    }
    ~SlowSpan() {
        if (const uint64_t t1 = now_us(); t1 - t0_ >= kSpanMinUs)
            span_record('h', what_, object_, call_site(), t0_, t1);
    }
    SlowSpan(const SlowSpan&) = delete;
    SlowSpan& operator=(const SlowSpan&) = delete;

  private:
    const char* what_;
    uint64_t object_;
    uint64_t t0_;
    tl::Zone zone_;
};

// ---------------------------------------------------------------- game sites (game_sites.def)
struct GameSite {
    uint64_t va;
    Ev ev;
    const char* how; // "read" or "inferred"
    const char* evidence;
};
// The site at exactly va, or null (async-signal-safe).
const GameSite* game_site(uint64_t va);

// Emitting into a file other than events.log (the in-process tests): -1 restores the default.
void set_events_fd_for_test(host::os::Fd fd);
// How many `event_id` events (e.g. "storage.stuck_wave") the process emitted while fn ran (in-process tests).
size_t count_events_for_test(void (*fn)(void*), void* ctx, const char* event_id);
template <typename F> size_t count_events_for_test(F&& fn, const char* event_id) {
    return count_events_for_test([](void* c) { (*static_cast<std::remove_reference_t<F>*>(c))(); }, &fn, event_id);
}
// Without a run folder events go to this descriptor (default 2; -1 drops them). The fault handler sets a non-blocking
// one, so an event in a signal handler never waits on a full stderr pipe.
void set_fallback_fd(host::os::Fd fd);
// One of diag's own descriptors (the run folder, events.log, stop.txt, the timeline's and ledger's files).
bool owns_fd(host::os::Fd fd);

} // namespace diag

#define DIAG_SITE_(sym)                                                                                                \
    static constinit ::diag::Site diag_site_ {                                                                         \
        ::diag::Ev::sym, __FILE__, __LINE__                                                                            \
    }

// An event at its registered severity. The format is checked like printf's.
#define DIAG(sym, ...)                                                                                                 \
    do {                                                                                                               \
        DIAG_SITE_(sym);                                                                                               \
        uint64_t diag_n_;                                                                                              \
        if (::diag::hit(diag_site_, diag_n_))                                                                          \
            ::diag::emit(diag_site_, diag_n_, __VA_ARGS__);                                                            \
    } while (0)

// An event written on every hit, for milestones bounded by construction (start-up phases): no rate limit.
#define DIAG_ALWAYS(sym, ...)                                                                                          \
    do {                                                                                                               \
        DIAG_SITE_(sym);                                                                                               \
        uint64_t diag_n_;                                                                                              \
        ::diag::hit(diag_site_, diag_n_);                                                                              \
        ::diag::emit(diag_site_, diag_n_, __VA_ARGS__);                                                                \
    } while (0)

// F: the run ends here (the stop handler never returns).
#define DIAG_STOP(sym, exit_code, ...)                                                                                 \
    do {                                                                                                               \
        DIAG_SITE_(sym);                                                                                               \
        ::diag::stop(diag_site_, exit_code, __VA_ARGS__);                                                              \
    } while (0)

// D: a record in this thread's flight recorder (integer and pointer arguments only; see trace()).
#define DIAG_TRACE(sym, fmt, ...)                                                                                      \
    do {                                                                                                               \
        DIAG_SITE_(sym);                                                                                               \
        if (false)                                                                                                     \
            __builtin_printf(fmt __VA_OPT__(, ) __VA_ARGS__);                                                          \
        ::diag::trace(diag_site_, fmt __VA_OPT__(, ) __VA_ARGS__);                                                     \
    } while (0)
