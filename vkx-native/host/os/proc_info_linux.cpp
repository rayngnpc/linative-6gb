#include "os/proc_info.h"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace host::os {

std::optional<uint64_t> open_handle_count() {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir)
        return std::nullopt;
    uint64_t count = 0;
    while (const dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.')
            continue;
        ++count;
    }
    ::closedir(dir);
    return count > 0 ? count - 1 : 0;
}

uint64_t vma_count() {
    const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    char buf[8192];
    uint64_t lines = 0;
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n <= 0)
            break;
        for (ssize_t i = 0; i < n; ++i)
            if (buf[i] == '\n')
                ++lines;
    }
    ::close(fd);
    return lines;
}

uint64_t max_vma_count() {
    const int fd = ::open("/proc/sys/vm/max_map_count", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    char buf[64]{};
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0)
        return 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(buf, &end, 10);
    return end != buf ? uint64_t(val) : 0;
}

uint32_t default_vk_queue_count() noexcept {
    return 3u;
}

void raise_open_file_limit() {
    if (struct rlimit rl{}; ::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
        rl.rlim_cur = rl.rlim_max;
        (void)::setrlimit(RLIMIT_NOFILE, &rl);
    }
}

const char* thread_parked_state(uint32_t tid) {
    char path[64];
    std::snprintf(path, sizeof path, "/proc/self/task/%u/status", tid);
    FILE* f = std::fopen(path, "r");
    if (!f)
        return "gone";
    char line[256];
    const char* state = "unknown";
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "SigBlk:", 7) == 0)
            state = (std::strtoull(line + 7, nullptr, 16) >> (SIGUSR2 - 1)) & 1 ? "parked" : "running";
    }
    std::fclose(f);
    return state;
}

bool verify_sandbox(const std::filesystem::path& package_dir, std::string& why) {
    struct statvfs v{};
    if (statvfs("/", &v) != 0 || !(v.f_flag & ST_RDONLY)) {
        why = "the root file system is writable";
        return false;
    }
    if (statvfs(package_dir.c_str(), &v) != 0 || !(v.f_flag & ST_RDONLY)) {
        why = "the package folder is not a read-only mount";
        return false;
    }
    FILE* f = std::fopen("/proc/net/dev", "r");
    if (!f) {
        why = "cannot read /proc/net/dev";
        return false;
    }
    char line[512];
    int n = 0;
    bool only_lo = true;
    while (std::fgets(line, sizeof line, f)) {
        if (++n <= 2)
            continue;
        const char* p = line;
        while (*p == ' ')
            ++p;
        if (std::strncmp(p, "lo:", 3) != 0)
            only_lo = false;
    }
    std::fclose(f);
    if (!only_lo) {
        why = "the network namespace has an interface other than loopback";
        return false;
    }
    return true;
}

// vkx-native: never opens a connection. The shared tree used this to prove its sandbox had no network.
bool probe_tcp_connect(const std::string& /*host_ip*/, uint16_t /*port*/, std::string& detail) {
    detail = "disabled in vkx-native";
    return false;
}

void list_open_caller_fds(bool (*is_host_fd)(Fd), void (*cb)(int index, const char* kind, bool inert)) {
    for (int fd = 0; fd < 1024; ++fd) {
        struct stat st{};
        if (::fstat(fd, &st) != 0 || (is_host_fd && is_host_fd(fd)))
            continue;
        const char* kind = S_ISFIFO(st.st_mode)   ? "pipe"
                           : S_ISCHR(st.st_mode)  ? "chr"
                           : S_ISREG(st.st_mode)  ? "file"
                           : S_ISDIR(st.st_mode)  ? "dir"
                           : S_ISSOCK(st.st_mode) ? "socket"
                                                  : "other";
        const bool inert = S_ISFIFO(st.st_mode) || S_ISCHR(st.st_mode);
        cb(fd, kind, inert);
    }
}

bool export_lock_for_exec(Fd fd, const char* env_var) {
    if (fd < 0 || ::fcntl(fd, F_SETFD, 0) != 0)
        return false;
    const std::string s = std::to_string(fd);
    return ::setenv(env_var, s.c_str(), 1) == 0;
}

Fd adopt_inherited_lock(const std::filesystem::path& lock_path, const char* env_var, bool& cloexec_failed) {
    cloexec_failed = false;
    const char* env_fd = std::getenv(env_var);
    if (!env_fd || !*env_fd)
        return kNoFd;
    char* end = nullptr;
    const long v = std::strtol(env_fd, &end, 10);
    if (!end || *end != '\0' || v < 3 || v > 100000)
        return kNoFd;
    const int fd = int(v);
    struct stat st_fd{}, st_path{};
    if (::fstat(fd, &st_fd) != 0)
        return kNoFd;
    if (::stat(lock_path.c_str(), &st_path) != 0)
        return kNoFd;
    if (st_fd.st_dev != st_path.st_dev || st_fd.st_ino != st_path.st_ino)
        return kNoFd;
    while (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EINTR)
            continue;
        return kNoFd;
    }
    if (::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        cloexec_failed = true;
        return kNoFd;
    }
    return fd;
}

} // namespace host::os
