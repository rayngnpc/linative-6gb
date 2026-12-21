#pragma once

// diag::tl: one timeline on one clock (Layer 1) and the per-present ledger (Layer 0). README.md "Timeline and ledger".
//
//   TL_ZONE(submit, "ExecuteCommandLists");               // a zone until the end of the scope (channel submit)
//   TL_ZONE_B(submit, "Close", close);                    // ... whose exclusive time also feeds ledger bucket close
//   TL_ZONE_V(z, wait, "a fence", wait_gpu); z.set_arg(v); // a named zone, to attach an argument
//   TL_INSTANT(host, "swapchain recreated", generation);
//   TL_COUNTER(counter, "submission queue depth", depth);
//   TL_FLOW_OUT(submit, "ticket", ticket); ... TL_FLOW_IN(submit, "ticket", ticket);   // an arrow between threads
//   tl::frame_mark(frame); tl::ledger_present(frame, shown);                          // the present path, per present
//
// Clock: rdtscp ticks (now()), the clock and epoch of the guest's QueryPerformanceCounter. Calib records pair
// (tsc, CLOCK_MONOTONIC ns) at the start, every second and at each dump; readers fit the map, and diag::now_us()
// (events.log) is CLOCK_MONOTONIC since diag::clock_origin_ns(), which the file's header carries, so the timeline and
// events.log join exactly.
//
// Records are 32 bytes in a per-thread single-producer ring, registered on first use with the thread's kernel tid
// and diag::thread_label(). Modes:
//   tail   (default) rings overwrite; dump(reason) writes them to <run>/timeline/<seq>-<reason>.tlb: the last 2 s at
//          a significant gfx.hitch (request_dump's rule and budget), every ring at a stop and at the run's end (finish,
//          from diag::write_totals).
//   stream VKX_TIMELINE_MODE=stream, or VKX_TIMELINE_FRAMES=<frame spec> (frame_spec.h; frames numbered as
//          frame_mark counts them, busy+ from note_busy_frame): the writer thread drains every ring each ~20 ms into
//          <run>/timeline/trace.tlb (records outside the spec's frames are left out: a frame runs from the mark before
//          it to its own, and its GPU spans go by their recorded-for frame; a window can end up to one drain late); a
//          ring that wrapped before it was drained loses records, counted in a Lost record and timeline.overrun.
// Channels: VKX_TIMELINE=<name>,...|default,<name>...|all|off (timeline.def). A record of a disabled channel costs
// one relaxed load and a branch. Ledger buckets are always on (Layer 0), whatever the channels.
//
// The file (.tlb, version kVersion): a 64-byte header {magic "VKX6TLB\0", u32 version, u32 header bytes, u32 record
// bytes, u32 flags, u64 tsc_hz, u64 clock_origin_ns, u32 pid, u32 0, u64 created tsc, u64 created mono ns}, then
// sections {u32 type, u32 count, u64 bytes} a reader skips by size when it does not know the type: channel names,
// bucket names, strings, sites, threads, and record chunks {u32 tid, u32 0, count records}. Readers skip record kinds
// they do not know. Every integer is little-endian. timeline.py is the reader.
//
// Not from signal handlers: a record pushed by a handler interrupting the same thread's push can be lost or torn.
// dump() and finish() suit a stop's signal path: no locks and no allocation of their own (mmap'd buffers, plain
// syscalls), bounded waits for the writer.

#include "os/file.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace diag::tl {

// ---------------------------------------------------------------- the clock
// rdtscp, not rdtsc: it waits for earlier loads, so a stamp read after another thread's published stamp is never
// smaller (plain rdtsc showed 545k backward steps in 1.6M cross-thread reads). The guest's QPC is this value.
inline uint64_t now() {
    unsigned aux;
    return __builtin_ia32_rdtscp(&aux);
}
// Ticks per second: os::tsc_hz (the OS's own TSC-to-ns factor where it gives one, else a 50 ms calibration).
namespace detail {
inline constinit std::atomic<uint64_t> g_tsc_hz{0};
uint64_t init_tsc_hz();
} // namespace detail
inline uint64_t tsc_hz() { // inline: QueryPerformanceFrequency is an ms_abi thunk (a SysV call there spills xmm6-15)
    const uint64_t hz = detail::g_tsc_hz.load(std::memory_order_relaxed);
    return __builtin_expect(hz != 0, 1) ? hz : detail::init_tsc_hz();
}
// One (tsc, CLOCK_MONOTONIC ns) pair: the tightest of four bracketed reads; width is the bracket in ticks.
struct ClockPair {
    uint64_t tsc, mono_ns, width;
};
ClockPair clock_pair();
// Takes a pair, writes it as a Calib record on the calling thread and makes it the in-process map's anchor.
void calibrate();
// tsc to CLOCK_MONOTONIC ns, and to diag::now_us()'s clock, by the latest anchor and tsc_hz().
uint64_t mono_ns_of(uint64_t tsc);
uint64_t run_us_of(uint64_t tsc);

// ---------------------------------------------------------------- channels and buckets (timeline.def)
enum class Ch : uint8_t {
#define TL_CHANNEL(sym, name, on, meaning) sym,
#define TL_BUCKET(sym, name, meaning)
#include "diag/timeline.def"
#undef TL_CHANNEL
#undef TL_BUCKET
    count_
};
enum class Bucket : uint8_t {
    none,
#define TL_CHANNEL(sym, name, on, meaning)
#define TL_BUCKET(sym, name, meaning) sym,
#include "diag/timeline.def"
#undef TL_CHANNEL
#undef TL_BUCKET
    count_
};
static_assert(size_t(Ch::count_) <= 32);
constexpr size_t kBuckets = size_t(Bucket::count_); // with none, at index 0
const char* name(Ch c);
const char* name(Bucket b);
constexpr uint32_t bit(Ch c) {
    return 1u << unsigned(c);
}
constexpr uint32_t kDefaultChannels = 0
#define TL_CHANNEL(sym, name, on, meaning) | ((on) ? bit(Ch::sym) : 0u)
#define TL_BUCKET(sym, name, meaning)
#include "diag/timeline.def"
#undef TL_CHANNEL
#undef TL_BUCKET
    ;
// "frame,gpu", "default,gpu_op", "all", "off" (VKX_TIMELINE). False at an unknown name (*mask unchanged).
bool parse_channels(const char* text, uint32_t* mask);
namespace detail {
inline constinit std::atomic<uint32_t> g_channels{kDefaultChannels};
}
inline bool enabled(Ch c) {
    return (detail::g_channels.load(std::memory_order_relaxed) & bit(c)) != 0;
}
inline uint32_t channels() {
    return detail::g_channels.load(std::memory_order_relaxed);
}
void set_channels(uint32_t mask);

// ---------------------------------------------------------------- records
enum class Kind : uint16_t {
    Zone = 1,          // t0, t1: tsc; site; arg
    Instant = 2,       // t0; site; arg
    Counter = 3,       // t0; t1: the value (int64); site; arg
    FlowOut = 4,       // t0; site; arg: the flow id (FlowIn with the same id ends the arrow)
    FlowIn = 5,        //
    FrameMark = 6,     // t0; arg: the frame (frame_mark's numbering)
    GpuSpan = 7,       // t0, t1: GPU ticks; site; aux: queue; arg: recorded-for frame (low 32) | ticket << 32
    GpuCalib = 8,      // t0: CLOCK_MONOTONIC ns; t1: GPU ticks; site: tick period in ps; aux: GPU clock id; arg:
                       // the calibration's max deviation in ns
    Calib = 9,         // t0: tsc; t1: CLOCK_MONOTONIC ns; arg: bracket width in ticks
    ThreadName = 10,   // t0; arg: string id of the chunk's thread's new label
    Sample = 11,       // t0: tsc; t1: the sampled thread's tid; aux: frame count; arg: frames[0]; then
    SampleFrames = 12, //   ceil((n - 1) / 3) of these: t0, t1, arg = frames[aux], [aux + 1], [aux + 2] (0: none)
    CtxSwitch = 13,    // t0: tsc; t1: the thread's tid; site: cpu; aux: kSwitch* flags; arg: the other tid (0:
                       // unknown)
    Lost = 14,         // t0: tsc when found; arg: how many of the chunk's thread's records were lost
    ThreadZone = 15,   // a zone of another thread, recorded on its behalf (on_thread): t0, t1: tsc; site; arg: its
                       // tid (low 32) | the value (high 32)
    ThreadInst = 16,   // an instant of another thread (on_thread): t0; site; arg as ThreadZone
    GpuOp = 17,        // three after a GpuSpan of channel gpu_op (same thread), aux = part 0..2: the operation's
                       // GpuOpMeta (gpu_op() below says which field goes where)
};
constexpr uint16_t kArgString = 0x8000; // aux flag (Zone, Instant): arg is a string id (intern)
constexpr uint16_t kSwitchOut = 1, kSwitchPreempt = 2;
// A file header flag (beside the stream's 1 and a tail dump's 2): channel gpu_op was on when it was written
// (per-operation GPU stamps recorded into the lists change the GPU timing they measure).
constexpr uint32_t kFlagPerturbing = 4;
struct Record {
    uint64_t t0;
    uint64_t t1;
    uint32_t site;
    uint16_t kind;
    uint16_t aux;
    uint64_t arg;
};
static_assert(sizeof(Record) == 32);
constexpr uint32_t kVersion = 1;

// ---------------------------------------------------------------- sites and strings
// A static constinit site per call site (the macros make one); its id is assigned on first use and the site table
// is written into every file.
struct Site {
    constexpr Site(const char* n, const char* f, uint32_t l, Ch c, Bucket b)
        : name(n), file(f), line(l), channel(c), bucket(b) {}
    const char* const name;
    const char* const file;
    const uint32_t line;
    const Ch channel;
    const Bucket bucket;
    std::atomic<uint32_t> id{0};
    std::atomic<Site*> next{nullptr};           // the registry
    std::atomic<void*> lock_diag_site{nullptr}; // lazy per-site diag::Site for diag.lock_contention rate limiting
};
uint32_t register_site(Site& s);
inline uint32_t site_id(Site& s) {
    const uint32_t id = s.id.load(std::memory_order_relaxed);
    return __builtin_expect(id != 0, 1) ? id : register_site(s);
}
// The site named by text that lives for the whole run (a string literal: WaitScope's and SlowSpan's what), made on
// first use; channel and bucket are the first caller's.
Site& text_site(const char* static_text, Ch c, Bucket b);
// A string id for text of any lifetime (copied); records carry it in arg with kArgString. Takes a lock: cache it.
uint32_t intern(std::string_view text);

// ---------------------------------------------------------------- the calling thread's ring
namespace detail {
struct Ring {
    std::atomic<uint64_t> head{0}; // records written so far (the producer's only store)
    Record* recs = nullptr;
    uint64_t mask = 0;                        // capacity - 1
    std::atomic<uint64_t> bucket[kBuckets]{}; // ledger: exclusive ticks per bucket (owner adds, writer reads)
    uint64_t child = 0;                       // ticks of bucketed zones inside the open one (owner only)
};
extern thread_local constinit Ring* t_ring;
Ring* attach(); // registers the calling thread (allocates its ring once)
inline Ring* ring() {
    Ring* r = t_ring;
    return __builtin_expect(r != nullptr, 1) ? r : attach();
}
inline void push(Ring* r, uint64_t t0, uint64_t t1, uint32_t site, Kind k, uint16_t aux, uint64_t arg) {
    const uint64_t h = r->head.load(std::memory_order_relaxed);
    Record& x = r->recs[h & r->mask];
    x.t0 = t0;
    x.t1 = t1;
    x.site = site;
    x.kind = uint16_t(k);
    x.aux = aux;
    x.arg = arg;
    r->head.store(h + 1, std::memory_order_release);
}
} // namespace detail

// A record on the calling thread, unconditionally (callers check enabled()).
inline void emit(Site& s, Kind k, uint64_t t0, uint64_t t1, uint16_t aux, uint64_t arg) {
    detail::push(detail::ring(), t0, t1, site_id(s), k, aux, arg);
}

// ---------------------------------------------------------------- zones
// A zone from construction to destruction on one thread. Recorded when its channel is on; when its site has a
// bucket, its exclusive time (minus bucketed zones nested in it) goes to that ledger bucket whatever the channels.
class Zone {
  public:
    Zone(Site& s, Ch c, Bucket b) noexcept : site_(&s), bucket_(uint8_t(b)), rec_(enabled(c)) {
        if (rec_ || bucket_)
            begin();
    }
    // No site: no zone (a wait that is not one).
    Zone(Site* s, Ch c, Bucket b) noexcept : site_(s), bucket_(s ? uint8_t(b) : 0), rec_(s && enabled(c)) {
        if (rec_ || bucket_)
            begin();
    }
    explicit Zone(Site& s) noexcept : Zone(s, s.channel, s.bucket) {}
    ~Zone() {
        if (t0_)
            end();
    }
    Zone(const Zone&) = delete;
    Zone& operator=(const Zone&) = delete;
    void set_arg(uint64_t a) { arg_ = a; }
    void set_text(uint32_t string_id) {
        arg_ = string_id;
        aux_ = kArgString;
    }

  private:
    void begin() {
        r_ = detail::ring();
        if (bucket_) {
            saved_child_ = r_->child;
            r_->child = 0;
        }
        t0_ = now();
    }
    void end() {
        const uint64_t t1 = now();
        if (bucket_) {
            const uint64_t d = t1 - t0_;
            const uint64_t own = d > r_->child ? d - r_->child : 0;
            std::atomic<uint64_t>& acc = r_->bucket[bucket_];
            acc.store(acc.load(std::memory_order_relaxed) + own, std::memory_order_relaxed);
            r_->child = saved_child_ + d;
        }
        if (rec_)
            detail::push(r_, t0_, t1, site_id(*site_), Kind::Zone, aux_, arg_);
    }
    Site* site_;
    detail::Ring* r_ = nullptr;
    uint64_t t0_ = 0;
    uint64_t saved_child_ = 0;
    uint64_t arg_ = 0;
    uint16_t aux_ = 0;
    uint8_t bucket_;
    bool rec_;
};

inline void instant(Site& s, Ch c, uint64_t arg) {
    if (enabled(c))
        emit(s, Kind::Instant, now(), 0, 0, arg);
}
inline void counter(Site& s, Ch c, int64_t value, uint64_t arg = 0) {
    if (enabled(c))
        emit(s, Kind::Counter, now(), uint64_t(value), 0, arg);
}
inline void flow(Site& s, Ch c, bool out, uint64_t id) {
    if (enabled(c))
        emit(s, out ? Kind::FlowOut : Kind::FlowIn, now(), 0, 0, id);
}

// ---------------------------------------------------------------- contended lock profiler
// Default contention warning threshold for TimedLockGuard / TL_LOCK_GUARD (emits diag.lock_contention).
constexpr uint64_t kDefaultLockContentionUs = 500;

namespace detail {
// Cold out-of-line slow-path recorder: emits a timeline Zone on s.channel (when enabled) and, if wait_us >=
// threshold_us, emits diag.lock_contention on a per-site diag::Site. Kept out-of-line and noexcept so the
// uncontended try_lock() fast path pays zero rdtscp/timeline/diag overhead and lock acquisition can never leak a
// held mutex on exception.
__attribute__((noinline, cold)) void record_lock_contention(Site& s, uint64_t t0, uint64_t t1,
                                                            uint64_t threshold_us) noexcept;
} // namespace detail

// Zero-fast-path-cost contended lock guard:
//   - Fast path: calls mu.try_lock() first — zero rdtscp and zero timeline records when uncontended.
//   - Slow path (only when try_lock() fails): measures actual wait with rdtscp, acquires mu, emits a timeline Zone
//     on Ch::lock, and emits diag.lock_contention if wait_us >= threshold_us.
template <typename Mutex> class TimedLockGuard {
  public:
    TimedLockGuard(Mutex& mu, Site& site, uint64_t threshold_us = kDefaultLockContentionUs) : mu_(mu) {
        if (!mu_.try_lock()) [[unlikely]]
            lock_slow(site, threshold_us);
    }
    TimedLockGuard(Mutex& mu, const char* name, uint64_t threshold_us = kDefaultLockContentionUs) : mu_(mu) {
        if (!mu_.try_lock()) [[unlikely]]
            lock_slow_named(name, threshold_us);
    }
    ~TimedLockGuard() { mu_.unlock(); }
    TimedLockGuard(const TimedLockGuard&) = delete;
    TimedLockGuard& operator=(const TimedLockGuard&) = delete;

  private:
    __attribute__((noinline, cold)) void lock_slow(Site& site, uint64_t threshold_us) {
        const uint64_t t0 = now();
        mu_.lock();
        const uint64_t t1 = now();
        detail::record_lock_contention(site, t0, t1, threshold_us);
    }
    __attribute__((noinline, cold)) void lock_slow_named(const char* name, uint64_t threshold_us) {
        // Resolve the site before acquiring mu_ so any allocation inside text_site() happens while mu_ is unlocked.
        Site& site = text_site(name, Ch::lock, Bucket::none);
        lock_slow(site, threshold_us);
    }
    Mutex& mu_;
};

// ---------------------------------------------------------------- the present path
// Each present, numbered as gfx counts frames (VkDeviceContext::frame_number()): a FrameMark record
// (channel frame) and the stream window's clock. note_busy_frame: the first busy frame, for busy+ windows.
void frame_mark(uint64_t frame);
void note_busy_frame(uint64_t frame);

// ---------------------------------------------------------------- records other components emit
// A GPU span in raw GPU ticks (channel of the site: gpu or gpu_op), from the thread that read the timestamps.
void gpu_span(Site& s, uint32_t queue, uint64_t gpu_t0, uint64_t gpu_t1, uint32_t recorded_for_frame, uint64_t ticket);
// A per-operation GPU span (channel gpu_op, perturbing: stamps recorded into the list around each operation) and what
// the operation was: a GpuSpan, then three GpuOp records, aux = part:
//   0: t0 pso_hash, t1 stage_hash[0], site op_index, arg stage_hash[1]
//   1: t0 stage_hash[2], t1 dim[0] | dim[1] << 32, site segment, arg dim[2] | groups[0] << 32
//   2: t0 groups[1] | groups[2] << 32, t1 rt_w | rt_h << 32,
//      site rtv_count | has_dsv << 8 | ((pass_id == 0xffff ? 0 : pass_id + 1) << 16), arg vk_serial
struct GpuOpMeta {
    uint64_t pso_hash = 0;
    uint64_t stage_hash[3] = {}; // CS or VS/MS, PS, GS
    uint32_t dim[3] = {};        // draws: counts; dispatches: groups; others: amounts (bytes, texels, ops)
    uint32_t groups[3] = {};     // dispatch groups (an indirect dispatch's as the card read them)
    uint32_t rt_w = 0, rt_h = 0;
    uint32_t op_index = 0, segment = 0;
    uint8_t rtv_count = 0, has_dsv = 0;
    uint16_t pass_id = 0xFFFF; // game render pass id (0xFFFF: unknown/unset)
    uint64_t vk_serial = 0;    // the queue timeline value of the batch it ran in
};
void gpu_op(Site& s, uint32_t queue, uint64_t gpu_t0, uint64_t gpu_t1, uint32_t recorded_for_frame, uint64_t ticket,
            const GpuOpMeta& m);
// A GPU clock calibration (vkGetCalibratedTimestampsKHR: device + CLOCK_MONOTONIC), channel gpu. Whatever the
// channels, the latest one also becomes the in-process GPU anchor gpu_tsc_of reads.
void gpu_calib(uint64_t mono_ns, uint64_t gpu_ticks, uint32_t period_ps, uint64_t max_deviation_ns,
               uint16_t clock_id = 0);
// The in-process GPU clock, the one map from the device clock to the CPU's (gfx's ledger and hardware counter
// samples use it; readers fit the GpuCalib records the same way): the latest gpu_calib, with the slope over the last
// 32 of them. gpu_tsc_of: a GPU time in nanoseconds (ticks x period) as tsc, through the latest CPU anchor;
// gpu_ns_of_mono: a CLOCK_MONOTONIC time on the GPU clock. False until a gpu_calib has been made.
bool gpu_tsc_of(uint64_t gpu_ns, uint64_t* tsc);
bool gpu_ns_of_mono(uint64_t mono_ns, uint64_t* gpu_ns);
// A CPU sample of thread tid at tsc: n return addresses, innermost first (channel sample). From a normal thread
// context (the sampler's drain), never from the signal handler that took it.
void sample(uint32_t tid, uint64_t tsc, const uint64_t* frames, uint32_t n);
// A context switch of thread tid (channel sched): out (else in), preempted (else blocked), other tid if known.
void ctx_switch(uint32_t tid, uint64_t tsc, uint32_t cpu, bool out, bool preempt, uint32_t other_tid = 0);
// A zone [t0, t1] (t1 == 0: an instant at t0) of thread tid that the calling thread learned of after the fact (the
// game's frame phases, read from the game's own stamps): readers place it on tid's track. Channel of the site.
void on_thread(Site& s, uint32_t tid, uint64_t t0, uint64_t t1, uint32_t value);

// ---------------------------------------------------------------- the ledger (Layer 0)
// At each present: the interval since the last, each registered thread's CPU time and bucket deltas, the process's
// CPU time. Costs the presenting thread a queue entry and a futex wake: the writer thread takes the snapshot
// (snap_lag_us in the row says how long after the present) and writes the row.
void ledger_present(uint64_t frame, bool shown);
//
// Named columns: perf/frames.tsv has the built-in columns (frame shown t_us interval_us snap_lag_us proc_cpu_us
// threads_cpu_us, then <bucket>_us per bucket), then one per registered column, in registration order. Readers select
// columns by name. Reserved names and their owners: local design "Contract between agents"; others take their owner's
// prefix.
constexpr uint32_t kMaxLedgerColumns = 63;
// The column's id (1..kMaxLedgerColumns; the same name gives the same id). Register before the first row is written
// (at component init or in a static initializer; the first row waits for the first present): later, or past
// kMaxLedgerColumns, is a perf.column_late event and id 0, which ledger_set ignores. A required column holds its row
// back until it has a value or Config::lag_frames presents have passed (then NA, counted per column).
uint32_t ledger_column(const char* name, bool required = false);
// frame's value in the column (int64: microseconds for *_us, else as the name says), from any thread, before or after
// its present, until its row is written; a value for a written row is counted late (perf.ledger late=). One queue
// entry: no lock, no wake.
void ledger_set(uint64_t frame, uint32_t column, int64_t value);
// Rows written so far without the column's value.
uint64_t ledger_column_na(uint32_t column);
// A component's ledger hook, run on the writer thread: after each present's snapshot (frame, the present's tsc,
// final false), and once at the end (frame 0, final true) before the last rows are written. The values it
// ledger_set()s apply at once, so a row still held (a required column) takes them. At most kMaxLedgerHooks; add
// before start(). False when full.
using LedgerHook = void (*)(uint64_t frame, uint64_t present_tsc, bool final);
constexpr uint32_t kMaxLedgerHooks = 4;
bool add_ledger_hook(LedgerHook hook);
void remove_ledger_hook(LedgerHook hook); // tests
// The GPU half of a frame's row (columns gpu_busy_us, required, and gpu_q<n>_us, which the GPU agent owns): busy
// time (union over queues) and per-queue busy time, rounded to microseconds.
constexpr uint32_t kLedgerQueues = 5;
void ledger_gpu(uint64_t frame, uint64_t union_busy_ns, const uint64_t* per_queue_busy_ns, uint32_t queues);
// Context switches of thread tid (the app's switch records, from its drain thread): switch outs that blocked
// (voluntary) and that were preempted, added to the thread's ledger counters: perf/frame_threads.tsv
// cpu_switches_vol / cpu_switches_pre and their totals in frames.tsv. A present's row has what the drain delivered by
// then (up to one drain period, 10 ms, late). A thread with no timeline ring is not counted (register_thread).
void ledger_switches(uint32_t tid, uint32_t voluntary, uint32_t preempted);
// Registers gpu_q0_us .. gpu_q<queues - 1>_us: one column per GPU queue the device has (gfx, at device creation,
// before the first row). Returns how many are registered.
uint32_t ledger_gpu_queues(uint32_t queues);
//
// The ledger while the game runs: the rows written so far, summed. A reader (the performance HUD) takes the totals
// twice and divides the differences: the means frames.tsv gives over the presents in between, with no row missed
// however the two looks fall. Rows are written up to Config::lag_frames presents after their present.
struct LedgerTotals {
    uint64_t rows = 0;                             // rows written
    uint64_t intervals = 0, interval_ns = 0;       // rows that had an interval (all but the first), and their sum
    uint64_t bucket_ns[kBuckets] = {};             // each bucket's time, every thread's together
    uint64_t col_rows[kMaxLedgerColumns + 1] = {}; // rows that had a value in the column
    int64_t col[kMaxLedgerColumns + 1] = {};       // those values' sum
};
// False, and *out untouched, when the writer has the totals just now: look again at the next present (the reader
// never waits for the writer thread).
bool ledger_totals(LedgerTotals* out);
// A registered column's id by name, without registering it; 0: no such column.
uint32_t ledger_column_id(const char* name);

// ---------------------------------------------------------------- lifecycle, dumps
struct Config {
    uint32_t channels = kDefaultChannels;
    bool stream = false;
    const char* frames = nullptr;     // a frame spec: stream only those frames
    uint32_t ring_records = 1u << 14; // per thread (rounded up to a power of two): 512 KiB
    uint32_t lag_frames = 8;          // presents a row waits for its required columns
    uint32_t dump_mb = 64;            // the run's budget for tail dumps (VKX_TIMELINE_DUMP_MB)
};
// The settings by name, VKX_TIMELINE (channels), VKX_TIMELINE_MODE (tail|stream), VKX_TIMELINE_FRAMES (a frame
// spec), VKX_TIMELINE_RING (records per thread, 64..2^24), VKX_TIMELINE_DUMP_MB (0..2^20), each looked up through
// `lookup` (nullptr or "": unset), so a resolved launch configuration and the environment read them alike. An
// unreadable value is a timeline.bad_config event and its default. Config::frames points at lookup's string, which
// must live until start() copies it.
using ConfigLookup = const char* (*)(const char* name, void* ctx);
Config config_from(ConfigLookup lookup, void* ctx);
// config_from over getenv.
Config config_from_env();
// Applies cfg (frames implies stream; ring_records applies to threads registered from now on) and, with a run folder
// open, starts the writer thread (perf/frames.tsv, the stream). diag::open_run calls start() (with config_from_env() or
// the caller's Config). A second start ends the first one's writer without a tail dump.
bool start(const Config& cfg);
bool running();
// Once per start, in the process that started it: the stream's last records, the ledger's last rows, and a tail
// dump ("stop" after an F event, else "end"). diag::write_totals calls it.
void finish();
// Waits until the writer has handled everything queued before the call (tests, and before a synchronous dump).
void sync();
// Writes the rings to <run>/timeline/<seq>-<reason>.tlb now, on the calling thread: whole, or only the records of the
// last last_s seconds (GPU spans and calibrations whatever their age). A record already in an earlier dump is not
// written again. The run's dumps share a budget (Config::dump_mb): a dump stops at it (truncated=1), and one that
// finds it spent is not written (over_budget). False when nothing was written.
bool dump(const char* reason, double last_s = 0);
// A stutter's tail: the last kRequestedDumpS seconds, by the writer thread within ~20 ms (the presenting thread never
// writes megabytes). reason: static text. Written only when it is worth the bytes: the gap (gap_ns; 0: no rule) is at
// least max(kDumpMinGapNs, kDumpMedianFactor x the median of the last kDumpMedianOf present intervals), at most one
// per kRequestedDumpS and kMaxRequestedDumps a run, and while the run's dumps are under three quarters of the budget
// (the final dump keeps a quarter). Every one not written is counted (timeline.dumps at the run's end).
constexpr double kRequestedDumpS = 2.0;
constexpr uint32_t kMaxRequestedDumps = 64;
constexpr uint64_t kDumpMinGapNs = 100'000'000;
constexpr uint32_t kDumpMedianFactor = 3, kDumpMedianOf = 64;
void request_dump(const char* reason, uint64_t gap_ns = 0);
// One of the writer's open files (trace.tlb, perf/*.tsv): diag::owns_fd.
bool owns_fd(host::os::Fd fd);
// The calling thread's label changed (diag::set_thread_name): a ThreadName record, and the thread is registered.
void name_thread(const char* label);
// The calling thread's ring holds at least `records` (rounded up to a power of two) when it registers: a thread that
// records for many (the app's CPU drain: every thread's samples and context switches). Before its first record.
void reserve_ring(uint32_t records);
// Registers the calling thread's ring now: a thread the ledger lists before it records anything.
void register_thread();

struct Stats {
    uint64_t threads;            // rings registered
    uint64_t lost;               // stream records lost to overruns
    uint64_t streamed;           // records written to trace.tlb
    uint64_t dumps;              // .tlb dumps written
    uint64_t dump_bytes;         // their bytes
    uint64_t dumps_below_rule;   // request_dump calls for a gap under the rule
    uint64_t dumps_rate_limited; // request_dump calls within kRequestedDumpS of the last, or past kMaxRequestedDumps
    uint64_t dumps_over_budget;  // dumps not written: the budget was spent
    uint64_t dumps_truncated;    // dumps the budget cut short
    uint64_t ledger_rows;        // frames.tsv rows written
    uint64_t ledger_na_rows;     // of them, with a required column NA
    uint64_t ledger_late;        // ledger_set values that came after their row was written
    uint64_t ledger_columns_refused; // ledger_column calls refused (perf.column_late)
};
Stats stats();

// In-process readers (tests, checks): fn(tid, record) for every record still in the registered rings, each thread's
// oldest first (records a producer overwrites while they are read are left out). Site and string names by id ("" when
// unknown).
template <typename Fn> void for_each_record(Fn&& fn);
void for_each_record_cb(void (*cb)(void* ctx, uint32_t tid, const Record& r), void* ctx);
const char* site_name(uint32_t site_id);
const char* string_text(uint32_t string_id);
template <typename Fn> void for_each_record(Fn&& fn) {
    for_each_record_cb([](void* c, uint32_t tid, const Record& r) { (*static_cast<Fn*>(c))(tid, r); }, &fn);
}

} // namespace diag::tl

namespace diag {
using tl::TimedLockGuard;
} // namespace diag

#define TL_CAT2_(a, b) a##b
#define TL_CAT_(a, b) TL_CAT2_(a, b)
// A static site (for gpu_span and the like): TL_SITE(var, gpu, "batch", none).
#define TL_SITE(var, ch, name, bucket)                                                                                 \
    static constinit ::diag::tl::Site var {                                                                            \
        name, __FILE__, __LINE__, ::diag::tl::Ch::ch, ::diag::tl::Bucket::bucket                                       \
    }
#define TL_ZONE_V(var, ch, name, bucket)                                                                               \
    TL_SITE(TL_CAT_(var, _site_), ch, name, bucket);                                                                   \
    ::diag::tl::Zone var(TL_CAT_(var, _site_), ::diag::tl::Ch::ch, ::diag::tl::Bucket::bucket)
#define TL_ZONE_B(ch, name, bucket) TL_ZONE_V(TL_CAT_(tl_zone_, __COUNTER__), ch, name, bucket)
#define TL_ZONE(ch, name) TL_ZONE_B(ch, name, none)
#define TL_INSTANT(ch, name, arg)                                                                                      \
    do {                                                                                                               \
        TL_SITE(tl_site_, ch, name, none);                                                                             \
        ::diag::tl::instant(tl_site_, ::diag::tl::Ch::ch, arg);                                                        \
    } while (0)
#define TL_COUNTER(ch, name, value)                                                                                    \
    do {                                                                                                               \
        TL_SITE(tl_site_, ch, name, none);                                                                             \
        ::diag::tl::counter(tl_site_, ::diag::tl::Ch::ch, value);                                                      \
    } while (0)
#define TL_FLOW_OUT(ch, name, id)                                                                                      \
    do {                                                                                                               \
        TL_SITE(tl_site_, ch, name, none);                                                                             \
        ::diag::tl::flow(tl_site_, ::diag::tl::Ch::ch, true, id);                                                      \
    } while (0)
#define TL_FLOW_IN(ch, name, id)                                                                                       \
    do {                                                                                                               \
        TL_SITE(tl_site_, ch, name, none);                                                                             \
        ::diag::tl::flow(tl_site_, ::diag::tl::Ch::ch, false, id);                                                     \
    } while (0)
#define TL_LOCK_GUARD_V_(var, mu, name, threshold_us)                                                                  \
    TL_SITE(TL_CAT_(var, _site_), lock, name, none);                                                                   \
    ::diag::tl::TimedLockGuard var(mu, TL_CAT_(var, _site_), threshold_us)
#define TL_LOCK_GUARD_THRESHOLD(mu, name, threshold_us)                                                                \
    TL_LOCK_GUARD_V_(TL_CAT_(tl_lock_, __COUNTER__), mu, name, threshold_us)
#define TL_LOCK_GUARD(mu, name) TL_LOCK_GUARD_THRESHOLD(mu, name, ::diag::tl::kDefaultLockContentionUs)
