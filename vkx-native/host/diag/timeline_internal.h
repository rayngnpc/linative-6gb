#pragma once

// Shared by timeline.cpp (rings, sites, strings, the file, dumps), timeline_writer.cpp (the writer thread: stream,
// ledger, calibration) and timeline_clock.cpp. Not for other components: timeline.h is the API.

#include "diag/frame_spec.h"
#include "diag/timeline.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace diag::tl::detail {

// A registered thread's ring. Allocated once (mmap) and never freed: a thread's exit retires it, and a thread that
// starts 2 s later (once the stream has drained it) may take it over; base marks where the new owner's records start.
struct ThreadBuf {
    Ring ring; // first: t_ring points here
    uint64_t cap = 0;
    std::atomic<uint32_t> tid{0};
    std::atomic<uint32_t> state{0}; // kLive, kRetired, kClaiming
    std::atomic<uint64_t> base{0};
    std::atomic<uint64_t> retired_tsc{0};
    std::atomic<uint64_t> exit_cpu_ns{0};   // the owner's CPU time when it exited (the ledger's last delta)
    std::atomic<uint32_t> gen{0};           // owners so far
    std::atomic<uint64_t> switches[2] = {}; // ledger_switches: voluntary, preempted (any thread adds)
    char label[48] = {};                    // the owner's diag::thread_label() (read racily by dumps: text only)
    std::atomic<uint64_t> dumped{0};        // records up to here are in a dump already (dumps never repeat one)
    std::atomic<uint64_t> tail{0};          // the stream's drain cursor (writer only stores)
    ThreadBuf* next = nullptr;              // the registry (push only)
    // the ledger's previous snapshot (writer only)
    uint32_t w_gen = 0;
    uint64_t w_cpu_ns = 0;
    uint64_t w_bucket[kBuckets] = {};
    uint64_t w_switches[2] = {};
    // the stream's thread table (writer only): the owner generation last written
    uint32_t w_named_gen = 0;
};
constexpr uint32_t kLive = 0, kRetired = 1, kClaiming = 2;

// gpu_calib's in-process anchor (timeline_clock.cpp).
void set_gpu_anchor(uint64_t mono_ns, uint64_t gpu_ticks, uint32_t period_ps, uint64_t max_deviation_ns,
                    uint16_t clock_id);
void reset_gpu_anchor();
// Lock-free copy of up to 2 stored GpuCalib records (earliest & latest in the current fit window) so tail dumps and
// streams always carry a GPU clock calibration even if rings wrapped or an earlier dump consumed it.
size_t gpu_calib_records(Record* out, size_t max);

ThreadBuf* threads(); // every ring ever registered (newest first)
uint32_t thread_count();
uint64_t max_ring_records(); // the largest ring's capacity (a copy buffer for any ring holds this many)
const Config& config();
// The current config's frame spec (stream windows) and the run's start in tsc (t+ windows).
const FrameSpec& frame_spec();

// Strings (id 0 is none) and sites, readable without a lock.
uint32_t string_count(); // ids 1 .. string_count()
const char* string_at(uint32_t id);
Site* sites();

// The .tlb writer: a buffered file (mmap'd buffer, plain write()s: usable in a stop's signal path).
class Out {
  public:
    explicit Out(host::os::Fd fd);
    ~Out();
    Out(const Out&) = delete;
    Out& operator=(const Out&) = delete;
    bool ok() const { return fd_ >= 0 && buf_ && !failed_; }
    uint64_t bytes() const { return total_; } // put so far
    void put(const void* p, size_t n);
    void u8(uint8_t v) { put(&v, 1); }
    void u16(uint16_t v) { put(&v, 2); }
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void text16(const char* s); // u16 length, then the bytes
    void flush();
    // A section's head: its type, entry count and payload bytes (callers size the payload first).
    void section(uint32_t type, uint32_t count, uint64_t bytes);
    // A record chunk: a section of the thread's records.
    void chunk(uint32_t tid, const Record* recs, size_t n);

  private:
    host::os::Fd fd_;
    char* buf_ = nullptr;
    size_t n_ = 0;
    uint64_t total_ = 0;
    bool failed_ = false;
};
enum Section : uint32_t {
    kSecChannels = 1,
    kSecBuckets = 2,
    kSecStrings = 3,
    kSecSites = 4,
    kSecThreads = 5,
    kSecRecords = 6
};
constexpr uint32_t kFlagStream = 1, kFlagTail = 2;
void write_header(Out& o, uint32_t flags);
void write_names(Out& o);
void write_strings(Out& o, uint32_t from_id, uint32_t to_id); // ids [from, to]
uint64_t site_bytes(const Site& s);
void write_site(Out& o, const Site& s);
uint64_t thread_bytes(const ThreadBuf& b);
void write_thread(Out& o, const ThreadBuf& b);
// Copies a ring's records [from, head) into out (cap records), dropping any the producer may have overwritten while
// it copied; returns how many, with the first one's index in *first and the head in *head_out.
size_t copy_ring(ThreadBuf& b, uint64_t from, Record* out, uint64_t* first, uint64_t* head_out);

// A dump that stops before the run's dumps reach limit_bytes (dump() and finish(): the budget; requested dumps:
// three quarters of it, so the final dump always has room).
bool dump_within(const char* reason, double last_s, uint64_t limit_bytes);
uint64_t dump_budget_bytes();

// The writer thread (timeline_writer.cpp).
void writer_start(const Config& cfg);
void writer_stop(); // the stream's and ledger's last writes; waits up to 500 ms
bool writer_running();
bool on_writer_thread();
uint64_t writer_lost();
void writer_stats(Stats& s);

// Pages (mmap, so usable in a signal handler).
void* map_pages(size_t bytes);
void unmap_pages(void* p, size_t bytes);

} // namespace diag::tl::detail
