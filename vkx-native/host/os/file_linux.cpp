#include "os/file.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace host::os {

namespace {
thread_local int t_file_error = 0;

Fd record_fd(int fd) {
    if (fd < 0)
        t_file_error = errno;
    return fd;
}
} // namespace

int file_error() {
    return t_file_error;
}

Fd standard_error() {
    return 2;
}

Fd fd_of(std::FILE* f) {
    return f ? ::fileno(f) : kNoFd;
}

std::FILE* stream_of(Fd fd, const char* mode) {
    return ::fdopen(fd, mode);
}

Fd open_directory(const char* path) {
    return record_fd(::open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC));
}

Fd create_in(Fd dir, const char* name, Create how) {
    const int mode = how == Create::append ? O_APPEND : O_TRUNC;
    return record_fd(::openat(dir, name, O_WRONLY | O_CREAT | mode | O_CLOEXEC, 0644));
}

bool make_directory_in(Fd dir, const char* name) {
    if (::mkdirat(dir, name, 0755) == 0 || errno == EEXIST)
        return true;
    t_file_error = errno;
    return false;
}

Fd memory_file() {
    return record_fd(::memfd_create("host-memory-file", MFD_CLOEXEC));
}

bool write_all(Fd fd, const void* p, size_t n) {
    if (fd < 0) {
        t_file_error = EBADF;
        return false;
    }
    const char* c = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t w = ::write(fd, c, n);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0) {
            t_file_error = w < 0 ? errno : EIO;
            return false;
        }
        c += w;
        n -= size_t(w);
    }
    return true;
}

Fd open_read(const std::filesystem::path& path) {
    return record_fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
}

int64_t file_size(Fd fd) {
    if (fd < 0)
        return -1;
    struct stat st{};
    return ::fstat(fd, &st) == 0 ? int64_t(st.st_size) : -1;
}

bool read_at(Fd fd, void* dst, size_t len, uint64_t offset) {
    if (fd < 0)
        return false;
    auto* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        const ssize_t n = ::pread(fd, p, std::min<size_t>(len, 1ull << 30), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        p += n;
        offset += uint64_t(n);
        len -= size_t(n);
    }
    return true;
}

std::string read_all(Fd fd) {
    const off_t end = ::lseek(fd, 0, SEEK_END);
    if (end <= 0)
        return {};
    std::string s(size_t(end), '\0');
    if (::pread(fd, s.data(), s.size(), 0) != ssize_t(s.size()))
        s.clear();
    return s;
}

void close(Fd fd) {
    if (fd >= 0)
        ::close(fd);
}

void binary_standard_streams() {}

namespace {

constexpr uint64_t kEpochDiff100ns = 116444736000000000ULL;
constexpr int64_t kTicksPerSecond = 10000000LL;

uint64_t timespec_to_ft(const struct timespec& ts) {
    const int64_t ticks = static_cast<int64_t>(kEpochDiff100ns) + static_cast<int64_t>(ts.tv_sec) * kTicksPerSecond +
                          static_cast<int64_t>(ts.tv_nsec) / 100LL;
    return ticks < 0 ? 0ULL : static_cast<uint64_t>(ticks);
}

void ft_to_timespec(uint64_t ft, struct timespec& out) {
    if (ft < kEpochDiff100ns) {
        out.tv_sec = 0;
        out.tv_nsec = 0;
        return;
    }
    const uint64_t since_unix = ft - kEpochDiff100ns;
    out.tv_sec = static_cast<time_t>(since_unix / static_cast<uint64_t>(kTicksPerSecond));
    out.tv_nsec = static_cast<long>((since_unix % static_cast<uint64_t>(kTicksPerSecond)) * 100ULL);
}

void fill_meta(const struct stat& st, FileMeta& out) {
    out.is_dir = S_ISDIR(st.st_mode);
    out.is_reg = S_ISREG(st.st_mode);
    out.read_only = (st.st_mode & 0222) == 0;
    out.size = out.is_dir ? 0ULL : static_cast<uint64_t>(st.st_size);
    out.dev = static_cast<uint64_t>(st.st_dev);
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.links = static_cast<uint32_t>(st.st_nlink);
    out.creation_ft = timespec_to_ft(st.st_ctim);
    out.access_ft = timespec_to_ft(st.st_atim);
    out.write_ft = timespec_to_ft(st.st_mtim);
}

} // namespace

Fd open_file(const std::filesystem::path& path, OpenMode mode, OpenDisp disp, bool& existed, int& os_err) {
    int oflags = O_CLOEXEC;
    switch (mode) {
    case OpenMode::read:
        oflags |= O_RDONLY;
        break;
    case OpenMode::write:
        oflags |= O_WRONLY;
        break;
    case OpenMode::read_write:
        oflags |= O_RDWR;
        break;
    }
    struct stat st{};
    existed = (::stat(path.c_str(), &st) == 0);
    switch (disp) {
    case OpenDisp::create_new:
        oflags |= O_CREAT | O_EXCL;
        break;
    case OpenDisp::create_always:
        oflags |= O_CREAT | O_TRUNC;
        break;
    case OpenDisp::open_existing:
        break;
    case OpenDisp::open_always:
        oflags |= O_CREAT;
        break;
    case OpenDisp::truncate_existing:
        oflags |= O_TRUNC;
        break;
    }
    const int fd = ::open(path.c_str(), oflags, 0666);
    if (fd < 0) {
        os_err = errno;
        return kNoFd;
    }
    os_err = 0;
    return fd;
}

Fd open_append(const std::filesystem::path& path, bool fresh) {
    return record_fd(::open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC | (fresh ? O_CREAT | O_TRUNC : 0), 0644));
}

Fd open_write_truncate(const char* path) {
    return record_fd(::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
}

namespace {

// The transfer calls' success path is one call and a test (ReadFile's hot path); EINTR retries and the error result
// live out of line so the common case saves no registers for them.
template <typename Op> [[gnu::noinline, gnu::cold]] IoResult retry_or_fail(Op op) {
    ssize_t r = 0;
    while (errno == EINTR) {
        r = op();
        if (r >= 0)
            return {static_cast<int64_t>(r), 0, false};
    }
    const int e = errno;
    return {-1, e, e == EFAULT};
}

} // namespace

IoResult read_fd(Fd fd, void* dst, size_t len) {
    const ssize_t r = ::read(fd, dst, len);
    if (r >= 0) [[likely]]
        return {static_cast<int64_t>(r), 0, false};
    return retry_or_fail([=] { return ::read(fd, dst, len); });
}

IoResult pread_fd(Fd fd, void* dst, size_t len, uint64_t offset) {
    const ssize_t r = ::pread(fd, dst, len, static_cast<off_t>(offset));
    if (r >= 0) [[likely]]
        return {static_cast<int64_t>(r), 0, false};
    return retry_or_fail([=] { return ::pread(fd, dst, len, static_cast<off_t>(offset)); });
}

IoResult write_fd(Fd fd, const void* src, size_t len) {
    const ssize_t r = ::write(fd, src, len);
    if (r >= 0) [[likely]]
        return {static_cast<int64_t>(r), 0, false};
    return retry_or_fail([=] { return ::write(fd, src, len); });
}

IoResult pwrite_fd(Fd fd, const void* src, size_t len, uint64_t offset) {
    const ssize_t r = ::pwrite(fd, src, len, static_cast<off_t>(offset));
    if (r >= 0) [[likely]]
        return {static_cast<int64_t>(r), 0, false};
    return retry_or_fail([=] { return ::pwrite(fd, src, len, static_cast<off_t>(offset)); });
}

IoResult pread_advance_fd(Fd fd, void* dst, size_t len, uint64_t offset) {
    const IoResult r = pread_fd(fd, dst, len, offset);
    if (r.value >= 0)
        (void)::lseek(fd, static_cast<off_t>(offset + static_cast<uint64_t>(r.value)), SEEK_SET);
    return r;
}

IoResult pwrite_advance_fd(Fd fd, const void* src, size_t len, uint64_t offset) {
    const IoResult r = pwrite_fd(fd, src, len, offset);
    if (r.value >= 0)
        (void)::lseek(fd, static_cast<off_t>(offset + static_cast<uint64_t>(r.value)), SEEK_SET);
    return r;
}

IoResult pread_unpositioned_fd(Fd fd, void* dst, size_t len, uint64_t offset) {
    return pread_fd(fd, dst, len, offset);
}

IoResult pwrite_unpositioned_fd(Fd fd, const void* src, size_t len, uint64_t offset) {
    return pwrite_fd(fd, src, len, offset);
}

IoResult seek_fd(Fd fd, int64_t dist, int whence) {
    const int w = (whence == 0) ? SEEK_SET : (whence == 1 ? SEEK_CUR : SEEK_END);
    const off_t r = ::lseek(fd, static_cast<off_t>(dist), w);
    if (r == static_cast<off_t>(-1))
        return {-1, errno, false};
    return {static_cast<int64_t>(r), 0, false};
}

int truncate_fd(Fd fd, int64_t size) {
    return ::ftruncate(fd, static_cast<off_t>(size)) == 0 ? 0 : errno;
}

int flush_fd(Fd fd) {
    if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS)
        return errno;
    return 0;
}

int sync_path(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return errno;
    const int err = ::fsync(fd) == 0 ? 0 : errno;
    const int close_err = ::close(fd) == 0 ? 0 : errno;
    return err ? err : close_err;
}

bool AccessDenial::deny(const std::filesystem::path& path) {
    struct stat st{};
    if (state_ != -1 || ::stat(path.c_str(), &st) != 0 || ::chmod(path.c_str(), 0) != 0)
        return false;
    path_ = path;
    state_ = intptr_t(st.st_mode & 07777);
    return true;
}

void AccessDenial::release() {
    if (state_ != -1)
        (void)::chmod(path_.c_str(), mode_t(state_));
    state_ = -1;
}

int stat_path(const std::filesystem::path& path, bool follow_links, FileMeta& out) {
    struct stat st{};
    const int rc = follow_links ? ::stat(path.c_str(), &st) : ::lstat(path.c_str(), &st);
    if (rc != 0)
        return errno;
    fill_meta(st, out);
    return 0;
}

int stat_fd(Fd fd, FileMeta& out) {
    struct stat st{};
    if (::fstat(fd, &st) != 0)
        return errno;
    fill_meta(st, out);
    return 0;
}

int set_file_times_fd(Fd fd, bool set_access, uint64_t access_ft, bool set_write, uint64_t write_ft) {
    struct timespec times[2];
    if (set_access) {
        ft_to_timespec(access_ft, times[0]);
    } else {
        times[0].tv_sec = 0;
        times[0].tv_nsec = UTIME_OMIT;
    }
    if (set_write) {
        ft_to_timespec(write_ft, times[1]);
    } else {
        times[1].tv_sec = 0;
        times[1].tv_nsec = UTIME_OMIT;
    }
    return ::futimens(fd, times) == 0 ? 0 : errno;
}

int set_readonly_path(const std::filesystem::path& path, bool read_only) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0)
        return errno;
    mode_t mode = st.st_mode & 07777;
    if (read_only) {
        mode &= ~static_cast<mode_t>(0222);
    } else {
        mode |= 0200;
    }
    return ::chmod(path.c_str(), mode) == 0 ? 0 : errno;
}

int list_dir_names(const std::filesystem::path& path, std::vector<std::string>& out) {
    out.clear();
    DIR* dir = ::opendir(path.c_str());
    if (!dir)
        return errno;
    while (struct dirent* ent = ::readdir(dir)) {
        out.emplace_back(ent->d_name);
    }
    ::closedir(dir);
    return 0;
}

int mkdir_path(const std::filesystem::path& path) {
    return ::mkdir(path.c_str(), 0777) == 0 ? 0 : errno;
}

int rmdir_path(const std::filesystem::path& path) {
    return ::rmdir(path.c_str()) == 0 ? 0 : errno;
}

int unlink_path(const std::filesystem::path& path) {
    return ::unlink(path.c_str()) == 0 ? 0 : errno;
}

int rename_path(const std::filesystem::path& from, const std::filesystem::path& to, bool replace) {
    if (!replace) {
        struct stat st{};
        if (::lstat(to.c_str(), &st) == 0)
            return EEXIST;
    }
    return ::rename(from.c_str(), to.c_str()) == 0 ? 0 : errno;
}

int disk_free_space(const std::filesystem::path& path, uint64_t& avail, uint64_t& total, uint64_t& total_free) {
    struct statvfs vfs{};
    if (::statvfs(path.c_str(), &vfs) != 0)
        return errno;
    const uint64_t frsize = static_cast<uint64_t>(vfs.f_frsize ? vfs.f_frsize : vfs.f_bsize);
    avail = static_cast<uint64_t>(vfs.f_bavail) * frsize;
    total = static_cast<uint64_t>(vfs.f_blocks) * frsize;
    total_free = static_cast<uint64_t>(vfs.f_bfree) * frsize;
    return 0;
}

uint32_t os_error_to_win32(int err, bool& mapped) {
    mapped = true;
    switch (err) {
    case 0:
        return 0U; // ERROR_SUCCESS
    case ENOENT:
        return 2U; // ERROR_FILE_NOT_FOUND
    case ENOTDIR:
        return 3U; // ERROR_PATH_NOT_FOUND
    case EACCES:
    case EPERM:
    case EROFS:
    case EISDIR:
        return 5U; // ERROR_ACCESS_DENIED
    case EBADF:
        return 6U; // ERROR_INVALID_HANDLE
    case EEXIST:
        return 183U; // ERROR_ALREADY_EXISTS
    case ENOTEMPTY:
        return 145U; // ERROR_DIR_NOT_EMPTY
    case EINVAL:
        return 87U; // ERROR_INVALID_PARAMETER
    case ENOMEM:
        return 8U; // ERROR_NOT_ENOUGH_MEMORY
    case EBUSY:
    case ETXTBSY:
        return 32U; // ERROR_SHARING_VIOLATION
    case ENOSPC:
    case EDQUOT:
        return 112U; // ERROR_DISK_FULL
    case ENAMETOOLONG:
        return 206U; // ERROR_FILENAME_EXCED_RANGE
    case EMFILE:
    case ENFILE:
        return 4U; // ERROR_TOO_MANY_OPEN_FILES
    case EXDEV:
        return 17U; // ERROR_NOT_SAME_DEVICE
    default:
        mapped = false;
        return 0U;
    }
}

namespace {
void nb_append_str(char* buf, size_t cap, size_t& pos, const char* s) noexcept {
    while (*s && pos + 1 < cap)
        buf[pos++] = *s++;
}
void nb_append_u64(char* buf, size_t cap, size_t& pos, uint64_t v) noexcept {
    char tmp[32];
    size_t n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v && n < sizeof(tmp));
    while (n > 0 && pos + 1 < cap)
        buf[pos++] = tmp[--n];
}
} // namespace

Fd open_null_write() {
    const int fd = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
    return fd < 0 ? kNoFd : fd;
}

bool write_nonblock_safe(Fd fd, const char* data, size_t len) noexcept {
    if (fd < 0)
        return false;
    const int saved_errno = errno;
    int write_fd = fd;
    int owned_nb_fd = -1;
    int fl = ::fcntl(fd, F_GETFL, 0);
    bool is_nonblock = fl >= 0 && (fl & O_NONBLOCK) != 0;
    if (!is_nonblock) {
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISFIFO(st.st_mode)) {
            char path[48];
            size_t ppos = 0;
            nb_append_str(path, sizeof(path), ppos, "/proc/self/fd/");
            nb_append_u64(path, sizeof(path), ppos, static_cast<uint64_t>(fd));
            path[ppos] = '\0';
            const int nb = ::open(path, O_WRONLY | O_NONBLOCK | O_CLOEXEC);
            if (nb < 0) {
                errno = saved_errno;
                return false;
            }
            owned_nb_fd = nb;
            write_fd = nb;
            is_nonblock = true;
        }
    }
    constexpr size_t kChunkMax = 4096;
    size_t eintr_retries = 0;
    bool ok = true;
    while (len > 0) {
        struct pollfd pfd{};
        pfd.fd = write_fd;
        pfd.events = is_nonblock ? 0 : POLLOUT;
        const int pr = ::poll(&pfd, 1, 0);
        if (pr < 0) {
            if (errno == EINTR && ++eintr_retries <= 4)
                continue;
            ok = false;
            break;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            ok = false;
            break;
        }
        if (!is_nonblock && (pr == 0 || (pfd.revents & POLLOUT) == 0)) {
            ok = false;
            break;
        }
        const size_t chunk = (!is_nonblock && len > kChunkMax) ? kChunkMax : len;
        const ssize_t w = ::write(write_fd, data, chunk);
        if (w < 0) {
            if (errno == EINTR && ++eintr_retries <= 4)
                continue;
            ok = false;
            break;
        }
        if (w == 0) {
            ok = false;
            break;
        }
        data += w;
        len -= static_cast<size_t>(w);
    }
    if (owned_nb_fd >= 0)
        ::close(owned_nb_fd);
    errno = saved_errno;
    return ok;
}

std::filesystem::path temp_directory() {
    std::error_code ec;
    if (const char* t = std::getenv("TMPDIR"); t && *t && std::filesystem::is_directory(t, ec))
        return std::filesystem::path(t);
    return std::filesystem::temp_directory_path(ec);
}

} // namespace host::os
