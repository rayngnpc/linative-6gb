// Files the host writes for itself (the run directory's logs and reports): created relative to an open directory,
// written whole, usable from a fault or signal path on Linux.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace host::os {

// An open file or directory: a descriptor on Linux, a HANDLE on Windows.
#if defined(_WIN32)
using Fd = intptr_t;
#else
using Fd = int;
#endif
inline constexpr Fd kNoFd = -1; // also Windows' INVALID_HANDLE_VALUE

enum class Create {
    truncate, // a new, empty file
    append,   // keep what is there; every write goes to the end
};

// The process's standard error.
Fd standard_error();
// The errno (Linux) or GetLastError() (Windows) of this thread's last host-file operation that failed (open_directory,
// create_in, make_directory_in, memory_file, write_all, open_read, read_at, open_write_truncate, open_append).
int file_error();
// The OS file under a C stream (Linux fileno; Windows the handle under its C runtime descriptor); kNoFd when none.
Fd fd_of(std::FILE* f);
// A C stream over `fd` that owns it from now on (fclose closes it); null when the C runtime refuses (`fd` stays open).
std::FILE* stream_of(Fd fd, const char* mode);
// Opens the directory at `path` (kNoFd on failure).
Fd open_directory(const char* path);
// Creates or opens `name` in the directory `dir` for writing (kNoFd on failure).
Fd create_in(Fd dir, const char* name, Create how);
// Creates the directory `name` in `dir`; true when it exists afterwards.
bool make_directory_in(Fd dir, const char* name);
// A file that lives only in memory (Linux memfd; Windows a temporary file deleted on close).
Fd memory_file();
// Writes all of [p, p + n); false when the OS refused part of it (it stops at the first error).
bool write_all(Fd fd, const void* p, size_t n);
// Opens an existing file at `path` for reading (kNoFd on failure).
Fd open_read(const std::filesystem::path& path);
// Byte length of the regular file `fd`, or -1 on failure.
int64_t file_size(Fd fd);
// Reads all `len` bytes from `fd` starting at `offset` into `dst` without changing the file position; false on short
// read or error.
bool read_at(Fd fd, void* dst, size_t len, uint64_t offset);
// The whole content of `fd` from its start.
std::string read_all(Fd fd);
void close(Fd fd);

// Makes this process's standard input and output carry bytes as they are: Windows' C runtime otherwise turns a line
// feed into a carriage return and a line feed there, and ends input at a Ctrl-Z byte (Linux never changes them).
void binary_standard_streams();

// --- General file & directory operations (for platform/win32) ---
enum class OpenMode : uint8_t { read, write, read_write };
enum class OpenDisp : uint8_t { create_new, create_always, open_existing, open_always, truncate_existing };

struct IoResult {
    int64_t value = -1; // bytes transferred / new offset on success, -1 on error
    int os_err = 0;     // errno on Linux, GetLastError() on Windows
    bool is_fault = false;
};

struct FileMeta {
    bool is_dir = false;
    bool is_reg = false;
    bool read_only = false;
    uint64_t size = 0;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint32_t links = 1;
    // Windows FILETIME ticks (100 ns intervals since 1601-01-01 UTC).
    uint64_t creation_ft = 0;
    uint64_t access_ft = 0;
    uint64_t write_ft = 0;
};

Fd open_file(const std::filesystem::path& path, OpenMode mode, OpenDisp disp, bool& existed, int& os_err);
Fd open_write_truncate(const char* path);
// Opens the OS null sink (/dev/null on Linux, NUL on Windows) for writing; kNoFd on failure.
Fd open_null_write();
// Opens `path` so that every write lands at its end (Linux O_APPEND; Windows FILE_APPEND_DATA): `fresh` creates it or
// empties it, else it must exist. kNoFd on failure. A torn tail is cut by path (std::filesystem::resize_file) first.
Fd open_append(const std::filesystem::path& path, bool fresh);
IoResult read_fd(Fd fd, void* dst, size_t len);
// Reads/writes at `offset` without changing the file position.
IoResult pread_fd(Fd fd, void* dst, size_t len, uint64_t offset);
IoResult write_fd(Fd fd, const void* src, size_t len);
IoResult pwrite_fd(Fd fd, const void* src, size_t len, uint64_t offset);
// As pread_fd/pwrite_fd, then the file position is left after the bytes transferred (unchanged on an error): a
// synchronous Win32 ReadFile/WriteFile given an OVERLAPPED offset. One OS call on Windows, two on Linux.
IoResult pread_advance_fd(Fd fd, void* dst, size_t len, uint64_t offset);
IoResult pwrite_advance_fd(Fd fd, const void* src, size_t len, uint64_t offset);
// Reads/writes at an explicit `offset` when the caller never relies on the OS file pointer: plain ::pread/::pwrite on
// Linux, and single-syscall OVERLAPPED ReadFile/WriteFile on Windows (no userspace file_pos_mutex or SetFilePointerEx).
IoResult pread_unpositioned_fd(Fd fd, void* dst, size_t len, uint64_t offset);
IoResult pwrite_unpositioned_fd(Fd fd, const void* src, size_t len, uint64_t offset);
// whence: 0 = begin, 1 = current, 2 = end.
IoResult seek_fd(Fd fd, int64_t dist, int whence);
int truncate_fd(Fd fd, int64_t size);
int flush_fd(Fd fd);
// Puts the file or directory at `path` (its data, its entries, its metadata) on the disk: 0, or the OS's error code.
int sync_path(const std::filesystem::path& path);
int stat_path(const std::filesystem::path& path, bool follow_links, FileMeta& out);
int stat_fd(Fd fd, FileMeta& out);
int set_file_times_fd(Fd fd, bool set_access, uint64_t access_ft, bool set_write, uint64_t write_ft);
int set_readonly_path(const std::filesystem::path& path, bool read_only);
int list_dir_names(const std::filesystem::path& path, std::vector<std::string>& out);
int mkdir_path(const std::filesystem::path& path);
int rmdir_path(const std::filesystem::path& path);
int unlink_path(const std::filesystem::path& path);
int rename_path(const std::filesystem::path& from, const std::filesystem::path& to, bool replace);
int disk_free_space(const std::filesystem::path& path, uint64_t& avail, uint64_t& total, uint64_t& total_free);

// Test aid for error paths: while held, this process cannot open `path` (a file or directory) to read or write it.
// Linux clears its permission bits and puts them back on release (root ignores them); Windows, whose access checks
// a process's own files always pass, holds it open sharing nothing.
class AccessDenial {
  public:
    AccessDenial() = default;
    ~AccessDenial() { release(); }
    AccessDenial(const AccessDenial&) = delete;
    AccessDenial& operator=(const AccessDenial&) = delete;
    bool deny(const std::filesystem::path& path); // false when the OS refused (or one is already held)
    void release();

  private:
    std::filesystem::path path_;
    intptr_t state_ = -1; // Linux: the permission bits to put back; Windows: the handle
};

// Maps an OS error code (errno on Linux, GetLastError on Windows) to a Win32 error code; sets `mapped=false` if
// unrecognised (so callers can stop loudly).
uint32_t os_error_to_win32(int os_err, bool& mapped);

// Non-blocking / signal-safe write for crash/stop debug dumps (Linux: O_NONBLOCK reopen on FIFOs + poll; Windows:
// direct WriteFile).
bool write_nonblock_safe(Fd fd, const char* data, size_t len) noexcept;

// Writable temporary directory for host scratch files: prefers TMPDIR when set to an existing directory (e.g.
// $STATE/temp inside a sandbox), else std::filesystem::temp_directory_path().
std::filesystem::path temp_directory();

} // namespace host::os
