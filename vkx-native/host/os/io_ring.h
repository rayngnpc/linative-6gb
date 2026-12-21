// A submission/completion ring of positioned file reads (Linux io_uring; Windows IoRing): queue reads tagged with the
// caller's 64-bit tag, submit them in one call, and reap their completions in any order. Storage's read engine owns one
// and drives it from a single thread; nothing here locks.
//
// Windows IoRing was measured against IOCP for storage's request shapes (real RDS5 chunks, 64 KiB, 1 MiB; queue depth
// 32 and 128): the same throughput and per-op CPU, with one system call per batch and the io_uring model. Its handles
// must be overlapped (os::open_read_async): over a synchronous handle IoRing serializes every read on the file object.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "os/file.h"

namespace host::os {

// One destination span of a vectored read (laid out as Linux's struct iovec).
struct IoSpan {
    void* base;
    size_t len;
};

struct IoCompletion {
    uint64_t tag;
    int64_t result; // bytes read (0 at end of file), or -(errno on Linux, GetLastError on Windows)
};

// Opens `path` for reads through an IoRing (Windows: overlapped; Linux: the same descriptor as open_read).
Fd open_read_async(const std::filesystem::path& path);

class IoRing {
  public:
    IoRing();
    ~IoRing();
    IoRing(const IoRing&) = delete;
    IoRing& operator=(const IoRing&) = delete;

    // Creates the ring with room for `entries` queued reads. `deferred`: the thread that will submit is not this one;
    // it calls enable() first (Linux creates a single-issuer ring disabled until then). False with os_error() set.
    bool open(unsigned entries, bool deferred);
    // On the submitting thread, before its first read when open() was deferred. False: the ring is closed.
    bool enable();
    void close();
    bool is_open() const noexcept;
    int os_error() const noexcept { return os_err_; }

    // The most spans one queue_readv takes.
    size_t max_readv_spans() const noexcept;
    // Queues one read of `len` bytes at `offset` into `dst`. False when the queue is full: submit, then queue again.
    bool queue_read(Fd fd, void* dst, uint32_t len, uint64_t offset, uint64_t tag);
    // Queues one read filling `spans` in order from `offset`; it completes once, with the bytes of all spans.
    bool queue_readv(Fd fd, const IoSpan* spans, size_t count, uint64_t offset, uint64_t tag);
    // Hands the queued reads to the OS and, when `wait_for` > 0, blocks until that many completions are ready.
    // Returns how many queued reads the OS accepted (the oldest first), or -(OS error) with the ring unusable.
    int submit(unsigned wait_for);
    // Blocks until a completion is ready. 0, or -(OS error).
    int wait();
    // Moves up to `max` ready completions to `out` without blocking; returns how many.
    size_t reap(IoCompletion* out, size_t max);
    // Asks the OS to cancel every submitted read; each still completes once (cancelled ones with an error result).
    // False when the request itself could not be queued or submitted.
    bool cancel_all();

  private:
    struct State;
    std::unique_ptr<State> s_;
    int os_err_ = 0;
};

} // namespace host::os
