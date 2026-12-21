#include "diag/diag.h"

#include "os/file.h"
#include "os/self.h"

#include <atomic>

namespace diag {

void write_stop_minidump(void* exception_pointers) noexcept {
    namespace os = host::os;
    if (!os::supports_minidump() || !has_run())
        return;
    static std::atomic<bool> g_minidump_once{false};
    if (g_minidump_once.exchange(true, std::memory_order_acq_rel))
        return;
    const os::Fd fd = create_file(nullptr, "stop.dmp");
    if (fd == os::kNoFd) {
        DIAG(host_minidump_failed, "file=stop.dmp step=create_file os_error=%d", os::file_error());
        return;
    }
    uint64_t bytes = 0;
    int err = 0;
    const os::MinidumpResult r = os::write_minidump(fd, exception_pointers, bytes, err);
    os::close(fd);
    if (r == os::MinidumpResult::written) {
        DIAG(host_minidump, "file=stop.dmp bytes=%llu", static_cast<unsigned long long>(bytes));
    } else if (r == os::MinidumpResult::failed) {
        DIAG(host_minidump_failed, "file=stop.dmp step=write_dump os_error=%d", err);
    }
}

} // namespace diag
