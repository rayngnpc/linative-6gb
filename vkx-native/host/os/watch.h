// Changes in a directory tree, asked for without waiting (`mod run`'s hot reload).
#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace host::os {

class TreeWatch {
  public:
    struct Change {
        std::string name;           // the last component of what changed (UTF-8)
        bool new_directory = false; // a directory created or moved into the tree: its files may have come with it
    };

    // Watches `root` and every directory beneath it, including those created later.
    explicit TreeWatch(const std::filesystem::path& root);
    ~TreeWatch();
    TreeWatch(const TreeWatch&) = delete;
    TreeWatch& operator=(const TreeWatch&) = delete;

    // What was created, written, renamed or deleted since the last call (empty when nothing). A change made before
    // this call returns is in it.
    std::vector<Change> changes();

  private:
    std::filesystem::path root_;
    intptr_t handle_ = -1; // Linux: the inotify descriptor; Windows: the root directory
#ifdef _WIN32
    void* pending_ = nullptr; // Windows: the read in flight
#else
    void add(const std::filesystem::path& dir); // Linux: watches `dir` and every directory beneath it
    std::map<int, std::filesystem::path> dirs_; // Linux: each watch's directory
#endif
};

} // namespace host::os
