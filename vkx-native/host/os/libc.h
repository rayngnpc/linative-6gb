// C library calls whose names or types differ between glibc and Microsoft's C runtime, for the host's implementation
// of the guest's C runtime (ucrt/). Each fails as the C call does: -1 (or false) with errno set, so the caller maps
// errno to the guest's. Paths are UTF-8 on every OS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <string>

namespace host::os::libc {

// --- Descriptors. Bytes pass through unchanged: Windows' C runtime would otherwise open them in text mode. ---
// `oflags` are <fcntl.h>'s O_* of this OS; a created file may be read and written by its owner and others (0666).
int open(const char* path, int oflags);
int64_t read(int fd, void* buf, size_t n);
int64_t write(int fd, const void* buf, size_t n);
int64_t seek(int fd, int64_t offset, int whence); // SEEK_SET / SEEK_CUR / SEEK_END; the new offset
int close(int fd);
// Makes the standard descriptors (0, 1, 2) carry bytes unchanged as well (Linux always does).
void binary_standard_descriptors();

// --- Paths ---
int unlink(const char* path);
int rename(const char* from, const char* to);
int chdir(const char* path);
int rmdir(const char* path);
bool getcwd(std::string& out);

struct FileInfo {
    uint32_t device;
    bool directory;
    bool character_device;
    bool owner_read, owner_write, owner_execute;
    uint32_t links;
    int64_t size;
    int64_t access_time, modify_time, change_time; // seconds since 1970 UTC
};
int stat(const char* path, FileInfo* out);

// --- Time (the C library's own time zone rules, read again from the environment by tzset) ---
void tzset();
long timezone_west_seconds(); // the standard-time offset west of UTC, after tzset
bool gmtime(int64_t t, std::tm* out);
bool localtime(int64_t t, std::tm* out);
int64_t mktime(std::tm* tm);     // local time; normalises *tm
int64_t utc_mktime(std::tm* tm); // UTC (timegm); normalises *tm

// --- Memory, sorting, randomness ---
size_t heap_usable_size(void* p); // a malloc block's usable bytes (>= its requested size)
void qsort(void* base, size_t count, size_t size, int (*compare)(const void*, const void*, void*), void* context);
bool random_bytes(void* out, size_t n); // cryptographically random

enum class RandomStatus : uint8_t { ok, fault, failed };
// Same as random_bytes, distinguishing an unwritable/unmapped destination buffer (`fault`) from other errors.
RandomStatus random_bytes_checked(void* out, size_t n);

// Acquires stderr's C-library stdio lock (flockfile / _lock_file) without releasing it (for exit-deadlock tests).
void lock_stderr();

} // namespace host::os::libc
