#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace host {

inline constexpr int kUnimplementedExitCode = 125;

std::string ascii_lower(std::string s);

// Registry mapping ("dll!name" or "dll!#ordinal") to __attribute__((ms_abi)) host functions.
class ImportRegistry {
  public:
    void bind(const std::string& dll, const std::string& symbol, void* ms_abi_fn);
    void bind_ordinal(const std::string& dll, uint16_t ordinal, void* ms_abi_fn);
    void* lookup(const std::string& dll_lower, const std::string& symbol) const;
    void clear();
    size_t size() const;

  private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, void*> bindings_;
};

// Generates one executable 32-byte Win64-ABI trampoline per unimplemented import.
// Each chunk is one memory file mapped twice: read+execute where stubs run, read+write where new stubs are written.
// No page that holds a published stub ever changes protection, so a stub stays callable on other threads while
// later imports are bound, and no mapping is writable and executable at once.
// Calling a stub prints `dll!name` (or `dll!#ordinal`) and the caller's address (resolved via
// the installed CallerResolver callback) to stderr and terminates the process immediately.
class StubPool {
  public:
    using CallerResolver = std::function<std::string(uint64_t caller_rip)>;

    explicit StubPool(CallerResolver resolver = {});
    StubPool(const StubPool&) = delete;
    StubPool& operator=(const StubPool&) = delete;
    ~StubPool();

    void set_resolver(CallerResolver resolver);
    void* get_or_create(const std::string& dll, const std::string& symbol);
    size_t stub_count() const;

    std::string resolve_caller(uint64_t caller_rip) const;

  private:
    struct StubRecord {
        std::string label; // "dll!name" or "dll!#ordinal"
        const StubPool* owner = nullptr;
    };

    struct Chunk {
        uint8_t* base = nullptr;  // read + execute view
        uint8_t* write = nullptr; // read + write view of the same pages
        size_t size = 0;
        size_t used = 0;
    };

    void allocate_chunk();

    mutable std::mutex mutex_;
    CallerResolver resolver_;
    std::vector<Chunk> chunks_;
    std::vector<std::unique_ptr<StubRecord>> records_;
    std::unordered_map<std::string, void*> stubs_;
};

} // namespace host
