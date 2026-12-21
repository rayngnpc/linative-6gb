// The timeline's records: per-thread rings, sites and strings, the .tlb file, dumps, configuration (timeline.h).
#include "diag/config_parse.h"
#include "diag/diag.h"
#include "diag/timeline_internal.h"
#include "os/clock.h"
#include "os/file.h"
#include "os/thread.h"
#include "os/vm.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <new>
#include <string_view>
#include <unordered_map>

namespace diag::tl {

namespace detail {
thread_local constinit Ring* t_ring = nullptr;
}

using namespace detail;

namespace {

const char* const kChannelNames[] = {
#define TL_CHANNEL(sym, name, on, meaning) name,
#define TL_BUCKET(sym, name, meaning)
#include "diag/timeline.def"
#undef TL_CHANNEL
#undef TL_BUCKET
};
const char* const kBucketNames[] = {
    "none",
#define TL_CHANNEL(sym, name, on, meaning)
#define TL_BUCKET(sym, name, meaning) name,
#include "diag/timeline.def"
#undef TL_CHANNEL
#undef TL_BUCKET
};

// ---------------------------------------------------------------- configuration
Config g_config;
char g_frames_text[256];
FrameSpec g_spec;
std::atomic<bool> g_running{false};
std::atomic<uint32_t> g_owner{0};
std::atomic<uint32_t> g_dump_seq{0};
std::atomic<uint64_t> g_dumps{0}, g_dump_bytes{0}, g_dumps_over_budget{0}, g_dumps_truncated{0};
std::atomic<bool> g_dump_busy{false}; // dumps take turns (the writer's requested ones, the final one)

// ---------------------------------------------------------------- rings
std::atomic<ThreadBuf*> g_threads{nullptr};
std::atomic<uint32_t> g_thread_count{0};
std::atomic<uint64_t> g_max_cap{0};
thread_local bool t_dead = false;    // the thread has exited: later records go to the sink
thread_local uint64_t t_reserve = 0; // reserve_ring: this thread's ring is at least this big

ThreadBuf& sink() { // never drained or dumped
    static Record recs[64];
    static ThreadBuf* b = [] {
        static ThreadBuf s;
        s.ring.recs = recs;
        s.ring.mask = 63;
        s.cap = 64;
        return &s;
    }();
    return *b;
}

struct ExitHook {
    ThreadBuf* b = nullptr;
    ~ExitHook() {
        if (!b)
            return;
        b->exit_cpu_ns.store(host::os::thread_cpu_ns(), std::memory_order_relaxed);
        b->retired_tsc.store(now(), std::memory_order_relaxed);
        b->state.store(kRetired, std::memory_order_release);
        t_dead = true;
        t_ring = &sink().ring;
    }
};
thread_local ExitHook t_exit;

ThreadBuf* new_buf(uint64_t cap) {
    const size_t head = (sizeof(ThreadBuf) + 63) & ~size_t(63);
    void* p = map_pages(head + cap * sizeof(Record));
    if (!p)
        return nullptr;
    auto* b = new (p) ThreadBuf();
    b->cap = cap;
    b->ring.recs = reinterpret_cast<Record*>(static_cast<char*>(p) + head);
    b->ring.mask = cap - 1;
    b->state.store(kClaiming, std::memory_order_relaxed);
    ThreadBuf* top = g_threads.load(std::memory_order_relaxed);
    do
        b->next = top;
    while (!g_threads.compare_exchange_weak(top, b, std::memory_order_release, std::memory_order_relaxed));
    g_thread_count.fetch_add(1, std::memory_order_relaxed);
    uint64_t m = g_max_cap.load(std::memory_order_relaxed);
    while (cap > m && !g_max_cap.compare_exchange_weak(m, cap)) {
    }
    return b;
}

uint64_t ring_records() {
    uint64_t n = 64;
    while (n < std::max<uint64_t>(g_config.ring_records, t_reserve) && n < (1u << 24))
        n <<= 1;
    return n;
}

// A ring retired over 2 s ago (and drained, when streaming), for a new thread.
ThreadBuf* claim_retired(uint64_t t) {
    const uint64_t grace = 2 * tsc_hz();
    for (ThreadBuf* b = g_threads.load(std::memory_order_acquire); b; b = b->next) {
        if (b->cap != ring_records() || b->state.load(std::memory_order_acquire) != kRetired ||
            t - b->retired_tsc.load(std::memory_order_relaxed) < grace)
            continue;
        if (g_config.stream && b->tail.load(std::memory_order_acquire) != b->ring.head.load(std::memory_order_relaxed))
            continue;
        uint32_t want = kRetired;
        if (b->state.compare_exchange_strong(want, kClaiming, std::memory_order_acq_rel))
            return b;
    }
    return nullptr;
}

// ---------------------------------------------------------------- sites and strings
std::atomic<Site*> g_sites{nullptr};
std::atomic<uint32_t> g_next_site{1};

struct TextSlot {
    std::atomic<const char*> key{nullptr};
    std::atomic<Site*> site{nullptr};
};
constexpr size_t kTextSlots = 4096;
TextSlot g_text[kTextSlots];

Site& wait_published(TextSlot& s) {
    Site* p;
    while (!(p = s.site.load(std::memory_order_acquire)))
        __builtin_ia32_pause();
    return *p;
}

constexpr uint32_t kMaxStrings = 1u << 16;
const char* g_strs[kMaxStrings];
std::atomic<uint32_t> g_str_n{0};
std::mutex g_str_mu;

// ---------------------------------------------------------------- the run's state
bool run_stopped() { // an F event was emitted: the run is ending in a stop
    for (size_t i = 0; i < size_t(Ev::count_); ++i)
        if (info(Ev(i)).sev == Sev::F && total(Ev(i)))
            return true;
    return false;
}

} // namespace

// ---------------------------------------------------------------- detail
namespace detail {

void* map_pages(size_t bytes) {
    return host::os::map_zeroed(bytes);
}
void unmap_pages(void* p, size_t bytes) {
    host::os::unmap(p, bytes);
}

ThreadBuf* threads() {
    return g_threads.load(std::memory_order_acquire);
}
uint32_t thread_count() {
    return g_thread_count.load(std::memory_order_relaxed);
}
uint64_t max_ring_records() {
    return g_max_cap.load(std::memory_order_relaxed);
}
const Config& config() {
    return g_config;
}
const FrameSpec& frame_spec() {
    return g_spec;
}
uint32_t string_count() {
    return g_str_n.load(std::memory_order_acquire);
}
const char* string_at(uint32_t id) {
    return id && id <= string_count() ? g_strs[id] : "";
}
Site* sites() {
    return g_sites.load(std::memory_order_acquire);
}

Ring* attach() {
    if (t_dead)
        return &sink().ring;
    ThreadBuf* b = claim_retired(now());
    if (!b)
        b = new_buf(ring_records());
    if (!b)
        return &sink().ring;
    b->tid.store(host::os::thread_id(), std::memory_order_relaxed);
    std::strncpy(b->label, thread_label(), sizeof b->label - 1);
    for (auto& acc : b->ring.bucket)
        acc.store(0, std::memory_order_relaxed);
    for (auto& acc : b->switches)
        acc.store(0, std::memory_order_relaxed);
    b->exit_cpu_ns.store(0, std::memory_order_relaxed);
    b->ring.child = 0;
    b->base.store(b->ring.head.load(std::memory_order_relaxed), std::memory_order_relaxed);
    b->gen.fetch_add(1, std::memory_order_relaxed);
    b->state.store(kLive, std::memory_order_release);
    t_ring = &b->ring;
    t_exit.b = b;
    return &b->ring;
}

// ---------------------------------------------------------------- the file
constexpr size_t kOutBytes = 1u << 20;

Out::Out(host::os::Fd fd) : fd_(fd), buf_(static_cast<char*>(map_pages(kOutBytes))) {}
Out::~Out() {
    flush();
    unmap_pages(buf_, kOutBytes);
}

void Out::flush() {
    if (!buf_ || failed_ || fd_ < 0) {
        n_ = 0;
        return;
    }
    if (!host::os::write_all(fd_, buf_, n_))
        failed_ = true;
    n_ = 0;
}

void Out::put(const void* p, size_t n) {
    if (!buf_)
        return;
    const char* s = static_cast<const char*>(p);
    total_ += n;
    while (n) {
        if (n_ == kOutBytes)
            flush();
        const size_t k = std::min(n, kOutBytes - n_);
        std::memcpy(buf_ + n_, s, k);
        n_ += k;
        s += k;
        n -= k;
    }
}

void Out::text16(const char* s) {
    const size_t n = std::min(s ? std::strlen(s) : 0, size_t(0xffff));
    u16(uint16_t(n));
    put(s, n);
}

void Out::section(uint32_t type, uint32_t count, uint64_t bytes) {
    u32(type);
    u32(count);
    u64(bytes);
}

void Out::chunk(uint32_t tid, const Record* recs, size_t n) {
    if (!n)
        return;
    section(kSecRecords, uint32_t(n), 8 + n * sizeof(Record));
    u32(tid);
    u32(0);
    put(recs, n * sizeof(Record));
}

void write_header(Out& o, uint32_t flags) {
    const ClockPair p = clock_pair();
    o.put("VKX6TLB", 8);
    o.u32(kVersion);
    o.u32(64);
    o.u32(sizeof(Record));
    o.u32(flags | (enabled(Ch::gpu_op) ? kFlagPerturbing : 0u));
    o.u64(tsc_hz());
    o.u64(clock_origin_ns());
    o.u32(host::os::process_id());
    o.u32(0);
    o.u64(p.tsc);
    o.u64(p.mono_ns);
}

namespace {
uint64_t text_bytes(const char* s) {
    return 2 + std::min(s ? std::strlen(s) : 0, size_t(0xffff));
}
} // namespace

void write_names(Out& o) {
    uint64_t bytes = 0;
    for (const char* n : kChannelNames)
        bytes += 1 + text_bytes(n);
    o.section(kSecChannels, uint32_t(Ch::count_), bytes);
    for (size_t i = 0; i < size_t(Ch::count_); ++i) {
        o.u8(uint8_t(i));
        o.text16(kChannelNames[i]);
    }
    bytes = 0;
    for (const char* n : kBucketNames)
        bytes += 1 + text_bytes(n);
    o.section(kSecBuckets, uint32_t(kBuckets), bytes);
    for (size_t i = 0; i < kBuckets; ++i) {
        o.u8(uint8_t(i));
        o.text16(kBucketNames[i]);
    }
}

void write_strings(Out& o, uint32_t from, uint32_t to) {
    if (from > to)
        return;
    uint64_t bytes = 0;
    for (uint32_t id = from; id <= to; ++id)
        bytes += 4 + text_bytes(g_strs[id]);
    o.section(kSecStrings, to - from + 1, bytes);
    for (uint32_t id = from; id <= to; ++id) {
        o.u32(id);
        o.text16(g_strs[id]);
    }
}

uint64_t site_bytes(const Site& s) {
    return 12 + text_bytes(s.name) + text_bytes(s.file);
}
void write_site(Out& o, const Site& s) {
    o.u32(s.id.load(std::memory_order_relaxed));
    o.u8(uint8_t(s.channel));
    o.u8(uint8_t(s.bucket));
    o.u16(0);
    o.u32(s.line);
    o.text16(s.name);
    o.text16(s.file);
}

uint64_t thread_bytes(const ThreadBuf& b) {
    return 4 + text_bytes(b.label);
}
void write_thread(Out& o, const ThreadBuf& b) {
    o.u32(b.tid.load(std::memory_order_relaxed));
    o.text16(b.label);
}

size_t copy_ring(ThreadBuf& b, uint64_t from, Record* out, uint64_t* first, uint64_t* head_out) {
    const uint64_t cap = b.cap;
    const uint64_t h = b.ring.head.load(std::memory_order_acquire);
    *head_out = h;
    if (from + cap < h)
        from = h - cap;
    if (from >= h) {
        *first = h;
        return 0;
    }
    const uint64_t n = h - from;
    const uint64_t at = from & b.ring.mask;
    const uint64_t k = std::min(n, cap - at);
    std::memcpy(out, b.ring.recs + at, k * sizeof(Record));
    if (k < n)
        std::memcpy(out + k, b.ring.recs, (n - k) * sizeof(Record));
    // The producer writes record j into the slot of j - cap before it publishes head = j + 1: with head now h2,
    // records before h2 + 1 - cap may have been overwritten while they were copied.
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t h2 = b.ring.head.load(std::memory_order_relaxed);
    const uint64_t valid = h2 + 1 > cap ? h2 + 1 - cap : 0;
    const uint64_t skip = valid > from ? std::min(valid - from, n) : 0;
    if (skip)
        std::memmove(out, out + skip, (n - skip) * sizeof(Record));
    *first = from + skip;
    return size_t(n - skip);
}

void record_lock_contention(Site& s, uint64_t t0, uint64_t t1, uint64_t threshold_us) noexcept {
    const uint64_t ticks = t1 > t0 ? (t1 - t0) : 0;
    const uint64_t hz = tsc_hz();
    const uint64_t wait_us =
        hz ? static_cast<uint64_t>((static_cast<unsigned __int128>(ticks) * 1'000'000ull) / hz) : 0;
    if (enabled(s.channel))
        emit(s, Kind::Zone, t0, t1, 0, wait_us);
    if (wait_us >= threshold_us) {
        // Give each lock site its own process-lifetime diag::Site so one hot lock never consumes the first-8
        // rate-limit budget of other locks, and src= / diag.count attribute to the actual call site.
        void* raw = s.lock_diag_site.load(std::memory_order_acquire);
        if (!raw) {
            const char* file = (s.file && *s.file) ? s.file : __FILE__;
            const int line = s.line ? static_cast<int>(s.line) : __LINE__;
            auto* fresh = new (std::nothrow) diag::Site(diag::Ev::diag_lock_contention, file, line);
            if (fresh) {
                if (s.lock_diag_site.compare_exchange_strong(raw, fresh, std::memory_order_acq_rel,
                                                             std::memory_order_acquire)) {
                    raw = fresh;
                } else {
                    delete fresh;
                }
            }
        }
        static diag::Site fallback_site{diag::Ev::diag_lock_contention, __FILE__, __LINE__};
        diag::Site& ds = raw ? *static_cast<diag::Site*>(raw) : fallback_site;
        uint64_t n = 0;
        if (diag::hit(ds, n)) {
            diag::emit(ds, n, "lock=%s wait_us=%llu", s.name ? s.name : "(unnamed)",
                       static_cast<unsigned long long>(wait_us));
        }
    }
}

} // namespace detail

// ---------------------------------------------------------------- channels and buckets
const char* name(Ch c) {
    return size_t(c) < size_t(Ch::count_) ? kChannelNames[size_t(c)] : "?";
}
const char* name(Bucket b) {
    return size_t(b) < kBuckets ? kBucketNames[size_t(b)] : "?";
}

bool parse_channels(const char* text, uint32_t* mask) {
    uint32_t m = 0;
    const char* p = text ? text : "";
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '|')
            ++p;
        const char* e = p;
        while (*e && *e != ',' && *e != ' ' && *e != '|')
            ++e;
        const std::string_view w(p, size_t(e - p));
        p = e;
        if (w.empty())
            continue;
        if (w == "all") {
            m = (size_t(Ch::count_) == 32 ? ~0u : (1u << size_t(Ch::count_)) - 1);
        } else if (w == "off" || w == "none") {
            m = 0;
        } else if (w == "default") {
            m |= kDefaultChannels;
        } else {
            size_t i = 0;
            while (i < size_t(Ch::count_) && w != kChannelNames[i])
                ++i;
            if (i == size_t(Ch::count_))
                return false;
            m |= bit(Ch(i));
        }
    }
    *mask = m;
    return true;
}

void set_channels(uint32_t mask) {
    detail::g_channels.store(mask, std::memory_order_relaxed);
}

// ---------------------------------------------------------------- sites and strings
uint32_t register_site(Site& s) {
    const uint32_t want = g_next_site.fetch_add(1, std::memory_order_relaxed);
    uint32_t cur = 0;
    if (!s.id.compare_exchange_strong(cur, want, std::memory_order_acq_rel))
        return cur; // another thread named it first
    Site* top = g_sites.load(std::memory_order_relaxed);
    do
        s.next.store(top, std::memory_order_relaxed);
    while (!g_sites.compare_exchange_weak(top, &s, std::memory_order_release, std::memory_order_relaxed));
    return want;
}

Site& text_site(const char* text, Ch c, Bucket b) {
    if (!text)
        text = "(unnamed)";
    const size_t h = size_t((uint64_t(reinterpret_cast<uintptr_t>(text)) >> 3) * 0x9E3779B97F4A7C15ull >> 52);
    for (size_t i = 0; i < kTextSlots; ++i) {
        TextSlot& s = g_text[(h + i) & (kTextSlots - 1)];
        const char* k = s.key.load(std::memory_order_acquire);
        if (k == text)
            return wait_published(s);
        if (k)
            continue;
        if (s.key.compare_exchange_strong(k, text, std::memory_order_acq_rel)) {
            Site* p = new Site(text, "", 0, c, b);
            s.site.store(p, std::memory_order_release);
            return *p;
        }
        if (k == text)
            return wait_published(s);
    }
    static constinit Site full{"(more than 4096 named waits)", __FILE__, __LINE__, Ch::host, Bucket::none};
    return full;
}

uint32_t intern(std::string_view text) {
    static auto& ids = *new std::unordered_map<std::string_view, uint32_t>;
    std::lock_guard<std::mutex> lock(g_str_mu);
    if (const auto it = ids.find(text); it != ids.end())
        return it->second;
    const uint32_t id = g_str_n.load(std::memory_order_relaxed) + 1;
    if (id >= kMaxStrings)
        return 0;
    char* copy = static_cast<char*>(std::malloc(text.size() + 1));
    if (!copy)
        return 0;
    std::memcpy(copy, text.data(), text.size());
    copy[text.size()] = 0;
    g_strs[id] = copy;
    ids.emplace(std::string_view(copy, text.size()), id);
    g_str_n.store(id, std::memory_order_release);
    return id;
}

void reserve_ring(uint32_t records) {
    t_reserve = records;
}

void register_thread() {
    (void)ring();
}

void ledger_switches(uint32_t tid, uint32_t voluntary, uint32_t preempted) {
    // The live thread with that tid, else the last one that had it (its final switches come after it exits).
    ThreadBuf* found = nullptr;
    for (ThreadBuf* b = detail::threads(); b; b = b->next) {
        if (b->tid.load(std::memory_order_relaxed) != tid)
            continue;
        const uint32_t st = b->state.load(std::memory_order_acquire);
        if (st == kLive) {
            found = b;
            break;
        }
        if (st == kRetired && (!found || b->retired_tsc.load(std::memory_order_relaxed) >
                                             found->retired_tsc.load(std::memory_order_relaxed)))
            found = b;
    }
    if (found) {
        found->switches[0].fetch_add(voluntary, std::memory_order_relaxed);
        found->switches[1].fetch_add(preempted, std::memory_order_relaxed);
    }
}

void name_thread(const char* label) {
    Ring* r = ring();
    ThreadBuf* b = reinterpret_cast<ThreadBuf*>(r);
    std::strncpy(b->label, label, sizeof b->label - 1);
    b->label[sizeof b->label - 1] = 0;
    if (b != &sink())
        push(r, now(), 0, 0, Kind::ThreadName, 0, intern(label));
}

// ---------------------------------------------------------------- records other components emit
void gpu_span(Site& s, uint32_t queue, uint64_t gpu_t0, uint64_t gpu_t1, uint32_t frame, uint64_t ticket) {
    if (enabled(s.channel))
        emit(s, Kind::GpuSpan, gpu_t0, gpu_t1, uint16_t(queue), uint64_t(frame) | ticket << 32);
}

void gpu_op(Site& s, uint32_t queue, uint64_t gpu_t0, uint64_t gpu_t1, uint32_t frame, uint64_t ticket,
            const GpuOpMeta& m) {
    if (!enabled(s.channel))
        return;
    Ring* r = ring();
    push(r, gpu_t0, gpu_t1, site_id(s), Kind::GpuSpan, uint16_t(queue), uint64_t(frame) | ticket << 32);
    push(r, m.pso_hash, m.stage_hash[0], m.op_index, Kind::GpuOp, 0, m.stage_hash[1]);
    push(r, m.stage_hash[2], uint64_t(m.dim[0]) | uint64_t(m.dim[1]) << 32, m.segment, Kind::GpuOp, 1,
         uint64_t(m.dim[2]) | uint64_t(m.groups[0]) << 32);
    const uint32_t pass_enc = (m.pass_id == 0xFFFFu) ? 0u : ((uint32_t(m.pass_id) + 1u) & 0xFFFFu);
    push(r, uint64_t(m.groups[1]) | uint64_t(m.groups[2]) << 32, uint64_t(m.rt_w) | uint64_t(m.rt_h) << 32,
         uint32_t(m.rtv_count) | uint32_t(m.has_dsv) << 8 | pass_enc << 16, Kind::GpuOp, 2, m.vk_serial);
}

void gpu_calib(uint64_t mono_ns, uint64_t gpu_ticks, uint32_t period_ps, uint64_t max_deviation_ns, uint16_t clock_id) {
    set_gpu_anchor(mono_ns, gpu_ticks, period_ps, max_deviation_ns, clock_id);
    if (enabled(Ch::gpu) || enabled(Ch::gpu_op))
        push(ring(), mono_ns, gpu_ticks, period_ps, Kind::GpuCalib, clock_id, max_deviation_ns);
}

void sample(uint32_t tid, uint64_t tsc, const uint64_t* frames, uint32_t n) {
    if (!enabled(Ch::sample))
        return;
    Ring* r = ring();
    n = std::min<uint32_t>(n, 0xffff);
    push(r, tsc, tid, 0, Kind::Sample, uint16_t(n), n ? frames[0] : 0);
    for (uint32_t i = 1; i < n; i += 3)
        push(r, frames[i], i + 1 < n ? frames[i + 1] : 0, 0, Kind::SampleFrames, uint16_t(i),
             i + 2 < n ? frames[i + 2] : 0);
}

void ctx_switch(uint32_t tid, uint64_t tsc, uint32_t cpu, bool out, bool preempt, uint32_t other_tid) {
    if (enabled(Ch::sched))
        push(ring(), tsc, tid, cpu, Kind::CtxSwitch, uint16_t((out ? kSwitchOut : 0) | (preempt ? kSwitchPreempt : 0)),
             other_tid);
}

// ---------------------------------------------------------------- in-process readers
void for_each_record_cb(void (*cb)(void* ctx, uint32_t tid, const Record& r), void* ctx) {
    for (ThreadBuf* b = threads(); b; b = b->next) {
        if (b == &sink())
            continue;
        const uint64_t cap = b->cap;
        Record* buf = static_cast<Record*>(map_pages(cap * sizeof(Record)));
        if (!buf)
            return;
        uint64_t first = 0, head = 0;
        const size_t n = copy_ring(*b, b->base.load(std::memory_order_relaxed), buf, &first, &head);
        const uint32_t tid = b->tid.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i)
            cb(ctx, tid, buf[i]);
        unmap_pages(buf, cap * sizeof(Record));
    }
}

const char* site_name(uint32_t id) {
    for (Site* s = sites(); s; s = s->next.load(std::memory_order_relaxed))
        if (s->id.load(std::memory_order_relaxed) == id)
            return s->name;
    return "";
}

const char* string_text(uint32_t id) {
    return string_at(id);
}

void on_thread(Site& s, uint32_t tid, uint64_t t0, uint64_t t1, uint32_t value) {
    if (enabled(s.channel))
        emit(s, t1 ? Kind::ThreadZone : Kind::ThreadInst, t0, t1, 0, uint64_t(tid) | uint64_t(value) << 32);
}

// ---------------------------------------------------------------- dumps
namespace {
// Compacts recs to those that ended at or after cutoff (tsc); GPU-clock kinds stay whatever their age.
size_t keep_since(Record* recs, size_t n, uint64_t cutoff) {
    size_t m = 0;
    bool sample_kept = false;
    for (size_t i = 0; i < n; ++i) {
        const Record& r = recs[i];
        bool keep;
        switch (Kind(r.kind)) {
        case Kind::GpuSpan:
        case Kind::GpuCalib:
        case Kind::GpuOp:
            keep = true;
            break;
        case Kind::Zone:
        case Kind::ThreadZone:
            keep = r.t1 >= cutoff;
            break;
        case Kind::SampleFrames:
            keep = sample_kept;
            break;
        default:
            keep = r.t0 >= cutoff;
            break;
        }
        if (Kind(r.kind) == Kind::Sample)
            sample_kept = keep;
        if (keep)
            recs[m++] = r;
    }
    return m;
}
} // namespace

namespace detail {
uint64_t dump_budget_bytes() {
    return uint64_t(g_config.dump_mb) << 20;
}
} // namespace detail

bool dump(const char* reason, double last_s) {
    return dump_within(reason, last_s, dump_budget_bytes());
}

bool detail::dump_within(const char* reason, double last_s, uint64_t limit) {
    if (!has_run())
        return false;
    for (int i = 0; g_dump_busy.exchange(true, std::memory_order_acquire); ++i) {
        if (i == 2000)
            return false; // another dump is stuck: never wait forever (a stop's signal path)
        host::os::sleep_ns(500'000);
    }
    struct Release {
        ~Release() { g_dump_busy.store(false, std::memory_order_release); }
    } release;
    // A dump the budget cannot hold is not started: an empty file would say nothing (counted in timeline.dumps).
    constexpr uint64_t kSmallest = 64 << 10;
    if (g_dump_bytes.load(std::memory_order_relaxed) + kSmallest > limit) {
        g_dumps_over_budget.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    calibrate(); // the dump carries an anchor taken now
    char name[96];
    std::snprintf(name, sizeof name, "%03u-%s.tlb", g_dump_seq.fetch_add(1, std::memory_order_relaxed), reason);
    const host::os::Fd fd = create_file("timeline", name);
    if (fd < 0) {
        DIAG(timeline_write_failed, "file=timeline/%s os_error=%d", name, host::os::file_error());
        return false;
    }
    const uint64_t cap = g_max_cap.load(std::memory_order_relaxed);
    auto* tmp = static_cast<Record*>(map_pages(std::max<uint64_t>(cap, 64) * sizeof(Record)));
    uint64_t records = 0, file_bytes = 0;
    uint32_t threads = 0;
    bool ok = false, truncated = false;
    {
        Out o(fd);
        write_header(o, kFlagTail);
        write_names(o);
        write_strings(o, 1, string_count());
        uint64_t bytes = 0;
        uint32_t count = 0;
        for (Site* s = sites(); s; s = s->next.load(std::memory_order_relaxed), ++count)
            bytes += site_bytes(*s);
        o.section(kSecSites, count, bytes);
        for (Site* s = sites(); s && count; s = s->next.load(std::memory_order_relaxed), --count)
            write_site(o, *s);
        bytes = 0;
        count = 0;
        for (ThreadBuf* b = detail::threads(); b; b = b->next)
            if (b->gen.load(std::memory_order_relaxed)) {
                bytes += thread_bytes(*b);
                ++count;
            }
        o.section(kSecThreads, count, bytes);
        for (ThreadBuf* b = detail::threads(); b && count; b = b->next)
            if (b->gen.load(std::memory_order_relaxed)) {
                write_thread(o, *b);
                --count;
            }
        // Each ring from where the last dump left it (no record is in two dumps), within the window, until the
        // run's dumps reach the limit (the ring there gives its newest records that fit). Reserve room for a fallback
        // GpuCalib anchor chunk (up to 2 records) so a tail dump never loses GPU clock calibration to ring wrap,
        // earlier hitch dumps advancing b->dumped, or budget truncation.
        constexpr uint64_t kGpuCalibReserve = 24 + 2 * sizeof(Record);
        const uint64_t cutoff = last_s > 0 ? now() - uint64_t(last_s * double(tsc_hz())) : 0;
        const uint64_t room = limit - g_dump_bytes.load(std::memory_order_relaxed);
        const uint64_t data_room = room > kGpuCalibReserve ? room - kGpuCalibReserve : 0;
        bool saw_gpu_calib = false;
        for (ThreadBuf* b = detail::threads(); b && tmp; b = b->next) {
            uint64_t first, head;
            const uint64_t from = std::max(b->base.load(std::memory_order_relaxed), b->dumped.load());
            size_t n = copy_ring(*b, from, tmp, &first, &head);
            if (cutoff)
                n = keep_since(tmp, n, cutoff);
            if (const uint64_t left = data_room > o.bytes() + 24 ? (data_room - o.bytes() - 24) / sizeof(Record) : 0;
                n > left) {
                std::memmove(tmp, tmp + (n - left), left * sizeof(Record)); // the newest that fit
                n = size_t(left);
                truncated = true;
            }
            if (!saw_gpu_calib)
                for (size_t i = 0; i < n; ++i)
                    if (Kind(tmp[i].kind) == Kind::GpuCalib) {
                        saw_gpu_calib = true;
                        break;
                    }
            o.chunk(b->tid.load(std::memory_order_relaxed), tmp, n);
            b->dumped.store(head);
            records += n;
            threads += n ? 1 : 0;
            if (truncated)
                break;
        }
        if (!saw_gpu_calib && (enabled(Ch::gpu) || enabled(Ch::gpu_op))) {
            Record cal[2];
            if (const size_t nc = gpu_calib_records(cal, 2)) {
                o.chunk(host::os::thread_id(), cal, nc);
                records += nc;
            }
        }
        o.flush();
        ok = o.ok();
        file_bytes = o.bytes();
    }
    const int write_err = ok ? 0 : host::os::file_error();
    host::os::close(fd);
    unmap_pages(tmp, std::max<uint64_t>(cap, 64) * sizeof(Record));
    if (!ok) {
        DIAG(timeline_write_failed, "file=timeline/%s os_error=%d", name, write_err);
        return false;
    }
    g_dumps.fetch_add(1, std::memory_order_relaxed);
    const uint64_t total = g_dump_bytes.fetch_add(file_bytes, std::memory_order_relaxed) + file_bytes;
    if (truncated)
        g_dumps_truncated.fetch_add(1, std::memory_order_relaxed);
    DIAG(timeline_dump, "reason=%s file=timeline/%s records=%llu threads=%u bytes=%llu total_bytes=%llu truncated=%d",
         reason, name, (unsigned long long)records, threads, (unsigned long long)file_bytes, (unsigned long long)total,
         int(truncated));
    return true;
}

// ---------------------------------------------------------------- lifecycle
Config config_from(ConfigLookup lookup, void* ctx) {
    Config c;
    char q[160];
    auto get = [&](const char* name) -> const char* {
        const char* v = lookup(name, ctx);
        return v && *v ? v : nullptr;
    };
    auto refuse = [&](const char* name, const char* v) {
        DIAG(timeline_bad_config, "var=%s value=%s", name, quote(q, sizeof q, v));
    };
    if (const char* v = get("VKX_TIMELINE")) {
        uint32_t m;
        if (parse_channels(v, &m))
            c.channels = m;
        else
            refuse("VKX_TIMELINE", v);
    }
    if (const char* v = get("VKX_TIMELINE_MODE")) {
        if (std::strcmp(v, "stream") == 0)
            c.stream = true;
        else if (std::strcmp(v, "tail") != 0)
            refuse("VKX_TIMELINE_MODE", v);
    }
    if (const char* v = get("VKX_TIMELINE_FRAMES")) {
        FrameSpec spec;
        if (spec.parse(v) && !spec.empty()) {
            c.frames = v;
            c.stream = true;
        } else {
            refuse("VKX_TIMELINE_FRAMES", v);
        }
    }
    if (const char* v = get("VKX_TIMELINE_DUMP_MB"))
        if (cfg::parse_u32(v, c.dump_mb, 0, 1u << 20) != cfg::Error::none)
            refuse("VKX_TIMELINE_DUMP_MB", v);
    if (const char* v = get("VKX_TIMELINE_RING"))
        if (cfg::parse_u32(v, c.ring_records, 64, 1u << 24) != cfg::Error::none)
            refuse("VKX_TIMELINE_RING", v);
    return c;
}

Config config_from_env() {
    return config_from([](const char* name, void*) -> const char* { return std::getenv(name); }, nullptr);
}

bool start(const Config& cfg) {
    if (g_running.exchange(false))
        writer_stop(); // a restart (tests): the stream and ledger end, no tail dump
    g_config = cfg;
    g_config.stream = cfg.stream || cfg.frames;
    g_dump_seq.store(0);
    for (auto* c : {&g_dumps, &g_dump_bytes, &g_dumps_over_budget, &g_dumps_truncated})
        c->store(0); // the budget is per run
    g_frames_text[0] = 0;
    if (cfg.frames)
        std::snprintf(g_frames_text, sizeof g_frames_text, "%s", cfg.frames);
    g_config.frames = g_frames_text[0] ? g_frames_text : nullptr;
    g_spec.parse(g_config.frames);
    set_channels(cfg.channels);
    reset_gpu_anchor();
    (void)tsc_hz();
    calibrate();
    if (!has_run())
        return false;
    g_owner.store(host::os::process_id());
    g_running.store(true);
    writer_start(g_config);
    char names[256];
    size_t used = 0;
    names[0] = 0;
    for (size_t i = 0; i < size_t(Ch::count_); ++i)
        if (cfg.channels & bit(Ch(i))) {
            const int k = std::snprintf(names + used, sizeof names - used, "%s%s", used ? "," : "", name(Ch(i)));
            used += k > 0 ? std::min(size_t(k), sizeof names - 1 - used) : 0;
        }
    DIAG(timeline_config, "mode=%s channels=%s ring=%llu frames=%s tsc_hz=%llu", cfg.stream ? "stream" : "tail",
         names[0] ? names : "off", (unsigned long long)ring_records(), g_frames_text[0] ? g_frames_text : "-",
         (unsigned long long)tsc_hz());
    return true;
}

bool running() {
    return g_running.load(std::memory_order_acquire);
}

void finish() {
    if (g_owner.load() != host::os::process_id() || !g_running.exchange(false))
        return; // not started here (a forked child), or finished already
    writer_stop();
    dump(run_stopped() ? "stop" : "end");
    const Stats s = stats();
    DIAG_ALWAYS(timeline_dumps, // once a run
                "dumps=%llu bytes=%llu budget_mb=%u below_rule=%llu rate_limited=%llu over_budget=%llu truncated=%llu",
                (unsigned long long)s.dumps, (unsigned long long)s.dump_bytes, g_config.dump_mb,
                (unsigned long long)s.dumps_below_rule, (unsigned long long)s.dumps_rate_limited,
                (unsigned long long)s.dumps_over_budget, (unsigned long long)s.dumps_truncated);
}

Stats stats() {
    Stats s{};
    s.threads = thread_count();
    s.dumps = g_dumps.load(std::memory_order_relaxed);
    s.dump_bytes = g_dump_bytes.load(std::memory_order_relaxed);
    s.dumps_over_budget = g_dumps_over_budget.load(std::memory_order_relaxed);
    s.dumps_truncated = g_dumps_truncated.load(std::memory_order_relaxed);
    writer_stats(s);
    return s;
}

} // namespace diag::tl
