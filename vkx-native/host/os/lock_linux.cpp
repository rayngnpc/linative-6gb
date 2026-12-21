#include "os/lock.h"

#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace host::os {

namespace {
thread_local int t_lock_error = 0;
} // namespace

int lock_error() {
    return t_lock_error;
}

DirectoryLock::~DirectoryLock() {
    if (handle_ >= 0)
        ::close(int(handle_));
}

DirectoryLock::Result DirectoryLock::try_hold(const std::filesystem::path& path) {
    if (handle_ >= 0) {
        t_lock_error = EALREADY;
        return Result::error;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        t_lock_error = errno;
        return t_lock_error == ENOENT || t_lock_error == ENOTDIR ? Result::missing : Result::error;
    }
    // flock belongs to this open file description: a second hold in this process conflicts too.
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        t_lock_error = errno;
        const bool busy = t_lock_error == EWOULDBLOCK;
        ::close(fd);
        return busy ? Result::busy : Result::error;
    }
    handle_ = fd;
    return Result::held;
}

LockResult lock_file(Fd f, LockKind kind, bool wait) {
    const int op = (kind == LockKind::shared ? LOCK_SH : LOCK_EX) | (wait ? 0 : LOCK_NB);
    for (;;) {
        if (::flock(f, op) == 0)
            return LockResult::held;
        if (errno == EINTR)
            continue;
        t_lock_error = errno;
        return t_lock_error == EWOULDBLOCK ? LockResult::busy : LockResult::error;
    }
}

void unlock_file(Fd f) {
    ::flock(f, LOCK_UN);
}

namespace {
bool ofd(Fd f, int cmd, short type, uint64_t offset, uint64_t bytes, struct flock* out = nullptr) {
    struct flock l{};
    l.l_type = type;
    l.l_whence = SEEK_SET;
    l.l_start = static_cast<off_t>(offset);
    l.l_len = static_cast<off_t>(bytes);
    const bool ok = ::fcntl(f, cmd, &l) == 0;
    if (out)
        *out = l;
    return ok;
}
} // namespace

LockResult lock_range(Fd f, uint64_t offset, uint64_t bytes, LockKind kind, bool wait) {
    const short type = kind == LockKind::shared ? F_RDLCK : F_WRLCK;
    for (;;) {
        if (ofd(f, wait ? F_OFD_SETLKW : F_OFD_SETLK, type, offset, bytes))
            return LockResult::held;
        if (errno == EINTR)
            continue;
        t_lock_error = errno;
        return t_lock_error == EAGAIN || t_lock_error == EACCES ? LockResult::busy : LockResult::error;
    }
}

void unlock_range(Fd f, uint64_t offset, uint64_t bytes) {
    ofd(f, F_OFD_SETLK, F_UNLCK, offset, bytes);
}

bool range_locked_elsewhere(Fd f, uint64_t offset, uint64_t bytes) {
    struct flock l{};
    return ofd(f, F_OFD_GETLK, F_WRLCK, offset, bytes, &l) && l.l_type != F_UNLCK;
}

bool DirectoryLock::sync() const {
    return handle_ >= 0 && ::syncfs(int(handle_)) == 0;
}

} // namespace host::os
