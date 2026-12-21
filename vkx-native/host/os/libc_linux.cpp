#include "os/libc.h"

#include <climits>
#include <cstdlib>
#include <fcntl.h>
#include <malloc.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

namespace host::os::libc {

int open(const char* path, int oflags) {
    return ::open(path, oflags, 0666);
}

int64_t read(int fd, void* buf, size_t n) {
    return ::read(fd, buf, n);
}

int64_t write(int fd, const void* buf, size_t n) {
    return ::write(fd, buf, n);
}

int64_t seek(int fd, int64_t offset, int whence) {
    return ::lseek(fd, static_cast<off_t>(offset), whence);
}

int close(int fd) {
    return ::close(fd);
}

void binary_standard_descriptors() {}

int unlink(const char* path) {
    return ::unlink(path);
}

int rename(const char* from, const char* to) {
    return ::rename(from, to);
}

int chdir(const char* path) {
    return ::chdir(path);
}

int rmdir(const char* path) {
    return ::rmdir(path);
}

bool getcwd(std::string& out) {
    char buf[PATH_MAX];
    if (!::getcwd(buf, sizeof buf))
        return false;
    out = buf;
    return true;
}

int stat(const char* path, FileInfo* out) {
    struct stat st{};
    if (::stat(path, &st) != 0)
        return -1;
    out->device = static_cast<uint32_t>(st.st_dev);
    out->directory = S_ISDIR(st.st_mode);
    out->character_device = S_ISCHR(st.st_mode);
    out->owner_read = (st.st_mode & S_IRUSR) != 0;
    out->owner_write = (st.st_mode & S_IWUSR) != 0;
    out->owner_execute = (st.st_mode & S_IXUSR) != 0;
    out->links = static_cast<uint32_t>(st.st_nlink);
    out->size = static_cast<int64_t>(st.st_size);
    out->access_time = static_cast<int64_t>(st.st_atim.tv_sec);
    out->modify_time = static_cast<int64_t>(st.st_mtim.tv_sec);
    out->change_time = static_cast<int64_t>(st.st_ctim.tv_sec);
    return 0;
}

void tzset() {
    ::tzset();
}

long timezone_west_seconds() {
    return ::timezone;
}

bool gmtime(int64_t t, std::tm* out) {
    time_t tt = static_cast<time_t>(t);
    return ::gmtime_r(&tt, out) != nullptr;
}

bool localtime(int64_t t, std::tm* out) {
    time_t tt = static_cast<time_t>(t);
    return ::localtime_r(&tt, out) != nullptr;
}

int64_t mktime(std::tm* tm) {
    return static_cast<int64_t>(::mktime(tm));
}

int64_t utc_mktime(std::tm* tm) {
    return static_cast<int64_t>(::timegm(tm));
}

size_t heap_usable_size(void* p) {
    return ::malloc_usable_size(p);
}

void qsort(void* base, size_t count, size_t size, int (*compare)(const void*, const void*, void*), void* context) {
    ::qsort_r(base, count, size, compare, context);
}

bool random_bytes(void* out, size_t n) {
    return random_bytes_checked(out, n) == RandomStatus::ok;
}

RandomStatus random_bytes_checked(void* out, size_t n) {
    auto* p = static_cast<unsigned char*>(out);
    while (n > 0) {
        const ssize_t r = ::getrandom(p, n, 0);
        if (r < 0) {
            if (errno == EINTR)
                continue;
            return errno == EFAULT ? RandomStatus::fault : RandomStatus::failed;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return RandomStatus::ok;
}

void lock_stderr() {
    ::flockfile(stderr);
}

} // namespace host::os::libc
