#pragma once

// Root tables in memory (the settled binding contract, "Arguments through a root table in memory"):
// root-table-form dispatches read their root arguments from a table whose device address is in s[0:1], laid out as
// the root signature's parameters in order, a constant one dword and a root view its 8-byte final address, with no
// padding. The layer writes one snapshot of the arguments per dispatch into this arena, and the parameter block's
// first two argument dwords carry the table's device address directly.
//
// The arena is one buffer of GPU-readable, CPU-written memory cut into 64 KiB chunks. A recording takes chunks at
// Close and gives them back when it is reset or destroyed (never while it can run), like list slot 148's uploads.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "gfx/memory/card_memory.h"

namespace host::gfx {

class RootTableArena {
  public:
    static constexpr uint32_t kChunkBytes = 64 * 1024;
    static constexpr uint32_t kChunks = 512; // 32 MiB: builder root tables
    // A batched dispatch's 64 KiB UBO window can start partway through the last chunk. Only the staged words are
    // read, but the full declared range must fit inside the VkBuffer.
    static constexpr uint64_t kGuardBytes = kChunkBytes;

    bool init(VkDevice device, memory::CardMemory& card, std::string& why);
    void shutdown();

    // A free chunk's index; stops loudly when every chunk is held by a recording.
    uint32_t take();
    void give_back(uint32_t chunk);
    uint8_t* cpu(uint32_t chunk) const noexcept { return map_ + size_t(chunk) * kChunkBytes; }
    uint64_t gpu(uint32_t chunk) const noexcept { return address_ + uint64_t(chunk) * kChunkBytes; }
    uint64_t bytes() const noexcept { return uint64_t(kChunkBytes) * kChunks; }
    uint64_t alloc_bytes() const noexcept { return bytes() + kGuardBytes; }
    uint32_t free_chunks() const;
    // The arena's one buffer: a draw's slot-31 stand-in vertex constant lives in a recording's chunk too, bound at
    // its offset (gpu(chunk) + n - gpu(0)).
    VkBuffer buffer() const noexcept { return buffer_; }

  private:
    memory::CardMemory* card_ = nullptr; // every allocation goes through the card's owner
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    uint8_t* map_ = nullptr;
    uint64_t address_ = 0;
    mutable std::mutex mutex_;
    std::vector<uint32_t> free_;
};

} // namespace host::gfx
