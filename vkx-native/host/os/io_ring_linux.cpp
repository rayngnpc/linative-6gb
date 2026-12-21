#include "os/io_ring.h"

#include <fcntl.h>
#include <liburing.h>
#include <sys/uio.h>

#include <cerrno>
#include <climits>
#include <cstddef>

namespace host::os {

static_assert(sizeof(IoSpan) == sizeof(iovec) && offsetof(IoSpan, base) == offsetof(iovec, iov_base) &&
              offsetof(IoSpan, len) == offsetof(iovec, iov_len));

namespace {
constexpr uint64_t kCancelTag = ~0ull; // cancel_all's own completion, never handed to reap()'s caller
} // namespace

struct IoRing::State {
    io_uring ring{};
    bool needs_enable = false;
    unsigned entries = 0;
};

Fd open_read_async(const std::filesystem::path& path) {
    return ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

IoRing::IoRing() = default;
IoRing::~IoRing() {
    close();
}

bool IoRing::open(unsigned entries, bool deferred) {
    close();
    // SINGLE_ISSUER | DEFER_TASKRUN removes cross-CPU task_work IPIs and the ring's internal locking; created off the
    // submitting thread it must start disabled (R_DISABLED) until enable() runs there. Older kernels and restricted
    // seccomp sandboxes fall back to COOP_TASKRUN, then to no flags.
    struct TryFlags {
        unsigned flags;
        bool needs_enable;
    };
    const TryFlags attempts[] = {
        {IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | (deferred ? IORING_SETUP_R_DISABLED : 0u), deferred},
        {IORING_SETUP_COOP_TASKRUN, false},
        {0u, false},
    };
    auto st = std::make_unique<State>();
    for (const TryFlags& t : attempts) {
        io_uring_params params{};
        params.flags = t.flags;
        const int rc = io_uring_queue_init_params(entries, &st->ring, &params);
        if (rc == 0) {
            st->needs_enable = t.needs_enable;
            st->entries = entries;
            s_ = std::move(st);
            os_err_ = 0;
            return true;
        }
        os_err_ = -rc;
    }
    return false;
}

bool IoRing::enable() {
    if (!s_ || !s_->needs_enable) {
        return s_ != nullptr;
    }
    if (io_uring_enable_rings(&s_->ring) == 0) {
        s_->needs_enable = false;
        return true;
    }
    // A kernel that refuses the deferred start: recreate the ring here, on the submitting thread.
    const unsigned entries = s_->entries;
    return open(entries, /*deferred=*/false);
}

void IoRing::close() {
    if (s_) {
        io_uring_queue_exit(&s_->ring);
        s_.reset();
    }
}

bool IoRing::is_open() const noexcept {
    return s_ != nullptr;
}

size_t IoRing::max_readv_spans() const noexcept {
    return IOV_MAX;
}

bool IoRing::queue_read(Fd fd, void* dst, uint32_t len, uint64_t offset, uint64_t tag) {
    io_uring_sqe* sqe = io_uring_get_sqe(&s_->ring);
    if (!sqe) {
        return false;
    }
    io_uring_prep_read(sqe, fd, dst, len, offset);
    io_uring_sqe_set_data64(sqe, tag);
    return true;
}

bool IoRing::queue_readv(Fd fd, const IoSpan* spans, size_t count, uint64_t offset, uint64_t tag) {
    io_uring_sqe* sqe = io_uring_get_sqe(&s_->ring);
    if (!sqe) {
        return false;
    }
    // The kernel reads the spans when the read is issued: they live until its completion (the caller's contract).
    io_uring_prep_readv(sqe, fd, reinterpret_cast<const iovec*>(spans), static_cast<unsigned>(count), offset);
    io_uring_sqe_set_data64(sqe, tag);
    return true;
}

int IoRing::submit(unsigned wait_for) {
    for (;;) {
        const int rc = wait_for > 0 ? io_uring_submit_and_wait(&s_->ring, wait_for) : io_uring_submit(&s_->ring);
        if (rc != -EINTR) {
            if (rc < 0) {
                os_err_ = -rc;
            }
            return rc;
        }
    }
}

int IoRing::wait() {
    io_uring_cqe* cqe = nullptr;
    int rc = io_uring_peek_cqe(&s_->ring, &cqe);
    while (rc == -EAGAIN || rc == -EINTR) {
        rc = io_uring_wait_cqe(&s_->ring, &cqe);
    }
    if (rc < 0) {
        os_err_ = -rc;
    }
    return rc;
}

size_t IoRing::reap(IoCompletion* out, size_t max) {
    size_t n = 0;
    unsigned seen = 0;
    unsigned head = 0;
    io_uring_cqe* cqe = nullptr;
    io_uring_for_each_cqe(&s_->ring, head, cqe) {
        if (n == max) {
            break;
        }
        ++seen;
        const uint64_t tag = io_uring_cqe_get_data64(cqe);
        if (tag == kCancelTag) {
            continue;
        }
        out[n++] = IoCompletion{tag, cqe->res};
    }
    io_uring_cq_advance(&s_->ring, seen);
    return n;
}

bool IoRing::cancel_all() {
    io_uring_sqe* sqe = io_uring_get_sqe(&s_->ring);
    if (!sqe) {
        return false;
    }
    io_uring_prep_cancel(sqe, nullptr, IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY);
    io_uring_sqe_set_data64(sqe, kCancelTag);
    return submit(0) >= 0;
}

} // namespace host::os
