// A whole file mapped read-only into memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace host::os {

class MappedFile {
  public:
    MappedFile() = default;
    // Maps the whole file. A file that cannot be opened, or is empty, leaves data() null and size() 0.
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : data_(o.data_), size_(o.size_) {
        o.data_ = nullptr;
        o.size_ = 0;
    }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            reset();
            data_ = o.data_;
            size_ = o.size_;
            o.data_ = nullptr;
            o.size_ = 0;
        }
        return *this;
    }

    void reset() noexcept;

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }

  private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

} // namespace host::os
