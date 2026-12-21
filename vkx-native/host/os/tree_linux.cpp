#include "os/tree.h"

#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <linux/openat2.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host::os {

namespace {

bool fail(std::string* err, const std::string& what) {
    if (err)
        *err = what + ": " + std::strerror(errno);
    return false;
}

// openat2 refuses every link and every step out of `dir` in the kernel, for each component of `name`.
int open_beneath(int dir, const std::string& name, uint64_t flags) {
    open_how how{};
    how.flags = flags | O_CLOEXEC | O_NOFOLLOW;
    how.resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS;
    return int(syscall(SYS_openat2, dir, name.empty() ? "." : name.c_str(), &how, sizeof how));
}

} // namespace

SealedTree::~SealedTree() {
    if (root_ >= 0)
        ::close(int(root_));
}

bool SealedTree::open(const std::filesystem::path& path, std::string* err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return fail(err, path.string());
    root_ = fd;
    return true;
}

bool SealedTree::list(const std::string& rel, std::vector<Entry>& out, std::string* err) const {
    const int fd = open_beneath(int(root_), rel, O_RDONLY | O_DIRECTORY);
    if (fd < 0)
        return fail(err, rel);
    DIR* d = fdopendir(fd);
    if (!d) {
        ::close(fd);
        return fail(err, rel);
    }
    out.clear();
    bool ok = true;
    for (dirent* e; (e = readdir(d));) {
        const std::string name = e->d_name;
        if (name == "." || name == "..")
            continue;
        struct stat st;
        if (fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            ok = fail(err, rel.empty() ? name : rel + "/" + name);
            break;
        }
        const Kind k = S_ISLNK(st.st_mode)   ? Kind::link
                       : S_ISDIR(st.st_mode) ? Kind::directory
                       : S_ISREG(st.st_mode) ? Kind::file
                                             : Kind::other;
        out.push_back({name, k});
    }
    closedir(d);
    return ok;
}

bool SealedTree::read(const std::string& rel, std::vector<uint8_t>& out, std::string* err) const {
    const int fd = open_beneath(int(root_), rel, O_RDONLY);
    if (fd < 0)
        return fail(err, rel);
    out.clear();
    uint8_t buf[65536];
    for (ssize_t n; (n = ::read(fd, buf, sizeof buf)) != 0;) {
        if (n < 0) {
            if (errno == EINTR)
                continue;
            fail(err, rel);
            ::close(fd);
            return false;
        }
        out.insert(out.end(), buf, buf + n);
    }
    ::close(fd);
    return true;
}

} // namespace host::os
