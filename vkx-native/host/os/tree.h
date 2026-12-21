// A directory tree read without leaving it (a mod's folder): nothing outside the root is reached through a symbolic
// link, a Windows junction or other reparse point, or "..", also when one is put in place while the tree is read.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace host::os {

class SealedTree {
  public:
    enum class Kind { file, directory, link, other };
    struct Entry {
        std::string name; // UTF-8
        Kind kind;
    };

    SealedTree() = default;
    ~SealedTree();
    SealedTree(const SealedTree&) = delete;
    SealedTree& operator=(const SealedTree&) = delete;

    // Opens the root directory `path`: false, with why in `err`, when it is not one.
    bool open(const std::filesystem::path& path, std::string* err);
    // The entries of the directory `rel` beneath the root ('/' between names; "" is the root itself), without "." and
    // "..". A link is listed as one, never followed.
    bool list(const std::string& rel, std::vector<Entry>& out, std::string* err) const;
    // The whole content of the regular file `rel` beneath the root.
    bool read(const std::string& rel, std::vector<uint8_t>& out, std::string* err) const;

  private:
    intptr_t root_ = -1; // Linux: a descriptor; Windows: a HANDLE
};

} // namespace host::os
