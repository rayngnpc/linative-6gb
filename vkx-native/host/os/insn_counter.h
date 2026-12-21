// Instructions retired in user mode by the calling thread (test_support/insn_count.h explains why tests count them).
// Linux reads the CPU's counter through perf_event_open. Windows gives an unprivileged process no retired-instruction
// counter, so there the counter is never ok() and the tests that budget instructions report SKIP.
#pragma once

#include <cstdint>

#if defined(__linux__) && !defined(HOST_SANITIZED)
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace host::os {

// Sanitized builds (ASan/UBSan/TSan) inflate retired instructions by 2x-15x; leave ok() false so instruction-budget
// assertions skip cleanly just like on Windows while functional/lifetime assertions still execute.
#if defined(__linux__) && !defined(HOST_SANITIZED)
class InsnCounter {
  public:
    InsnCounter() {
        perf_event_attr attr;
        std::memset(&attr, 0, sizeof attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.size = sizeof attr;
        attr.config = PERF_COUNT_HW_INSTRUCTIONS;
        attr.disabled = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        fd_ = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
    }
    ~InsnCounter() {
        if (fd_ >= 0)
            close(fd_);
    }
    InsnCounter(const InsnCounter&) = delete;
    InsnCounter& operator=(const InsnCounter&) = delete;

    bool ok() const { return fd_ >= 0; }
    void start() {
        ioctl(fd_, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd_, PERF_EVENT_IOC_ENABLE, 0);
    }
    uint64_t stop() {
        ioctl(fd_, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t value = 0;
        return read(fd_, &value, sizeof value) == static_cast<ssize_t>(sizeof value) ? value : 0;
    }

  private:
    int fd_ = -1;
};
#else
class InsnCounter {
  public:
    bool ok() const { return false; }
    void start() {}
    uint64_t stop() { return 0; }
};
#endif

} // namespace host::os
