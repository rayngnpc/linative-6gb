#include "os/watch.h"

#include <sys/inotify.h>
#include <unistd.h>

namespace host::os {

namespace {
constexpr uint32_t kEvents = IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_MOVED_FROM;
}

TreeWatch::TreeWatch(const std::filesystem::path& root) : root_(root) {
    handle_ = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    add(root_);
}

TreeWatch::~TreeWatch() {
    if (handle_ >= 0)
        close(int(handle_));
}

// inotify watches one directory: each one beneath gets its own (adding a watched directory again is harmless).
void TreeWatch::add(const std::filesystem::path& dir) {
    const int wd = inotify_add_watch(int(handle_), dir.c_str(), kEvents);
    if (wd >= 0)
        dirs_[wd] = dir;
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.is_directory(ec) && !e.is_symlink(ec))
            add(e.path());
}

std::vector<TreeWatch::Change> TreeWatch::changes() {
    std::vector<Change> out;
    alignas(inotify_event) char buf[16384];
    for (;;) {
        const ssize_t n = read(int(handle_), buf, sizeof buf);
        if (n <= 0)
            break;
        for (char* p = buf; p < buf + n;) {
            auto* e = reinterpret_cast<inotify_event*>(p);
            Change c{e->len ? e->name : "", (e->mask & IN_ISDIR) && (e->mask & (IN_CREATE | IN_MOVED_TO))};
            if (c.new_directory)
                if (auto d = dirs_.find(e->wd); d != dirs_.end())
                    add(d->second / c.name);
            out.push_back(std::move(c));
            p += sizeof(inotify_event) + e->len;
        }
    }
    return out;
}

} // namespace host::os
