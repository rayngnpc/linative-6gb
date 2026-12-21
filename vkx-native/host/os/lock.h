// A directory held by one process at a time: the save store a running host owns (platform/gdk) and that `mod saves`
// must not change under it. Locks on open files: the GPU and compile locks every checkout shares (local/native/*.lock).
#pragma once

#include "os/file.h"

#include <cstdint>
#include <filesystem>

namespace host::os {

// Locks held through one open file `f`: released when it is closed or the process ends however it ends; another open
// of the same file, in this process or another, is another holder.
enum class LockKind : uint8_t { shared, exclusive };
enum class LockResult : uint8_t {
    held,  // this open file holds it
    busy,  // another holder conflicts (only when not waiting)
    error, // the OS refused for another reason
};
// The errno (Linux) or GetLastError() (Windows) of this thread's last lock operation that failed or saw busy.
int lock_error();

// The whole file: Linux flock(2); Windows LockFileEx on byte 0 (length 1), as diag/file_lock.py takes it, so the host
// and the suites' scripts exclude each other on both OSes. `wait` false: try once.
LockResult lock_file(Fd f, LockKind kind, bool wait);
void unlock_file(Fd f);
// Bytes [offset, offset + bytes): Linux open-file-description locks (F_OFD_SETLK), which do not touch the whole-file
// lock; Windows LockFileEx. Ranges stay clear of byte 0 so they work alike on both.
LockResult lock_range(Fd f, uint64_t offset, uint64_t bytes, LockKind kind, bool wait);
void unlock_range(Fd f, uint64_t offset, uint64_t bytes);
// Whether another holder locks part of [offset, offset + bytes) (in a way an exclusive lock would conflict with).
bool range_locked_elsewhere(Fd f, uint64_t offset, uint64_t bytes);

class DirectoryLock {
  public:
    enum class Result {
        held,    // this object holds the directory until it is destroyed (or the process ends, however it ends)
        busy,    // another holder has it
        missing, // there is no such directory
        error,   // the OS refused for another reason
    };
    DirectoryLock() = default;
    ~DirectoryLock();
    DirectoryLock(const DirectoryLock&) = delete;
    DirectoryLock& operator=(const DirectoryLock&) = delete;

    // Takes the directory at `path` without waiting. Two holds of one directory exclude each other also within one
    // process.
    Result try_hold(const std::filesystem::path& path);

    // Puts everything written beneath the held directory on the disk; false when a write-back failed. Linux flushes
    // the file system holding it (syncfs); Windows, which flushes a whole volume only for an administrator, flushes
    // each file and directory beneath it.
    bool sync() const;

  private:
    intptr_t handle_ = -1;       // Linux: the directory's descriptor (flock); Windows: a named semaphore
    std::filesystem::path path_; // Windows: the directory held
};

} // namespace host::os
