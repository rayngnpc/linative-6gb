// The one owner of this component's host-visible staging memory: 8 MiB slabs (128 x 64 KiB pages) of system RAM
// the card reads/writes over the bus (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, never DEVICE_LOCAL on a discrete
// card), permanently mapped and device-addressable. Four clients share it:
//   - whole-slab leases (`lease_slab` / `return_slab`, the Upload client; no production caller since the upload
//     snapshot ring was removed),
//   - detile snapshots, the op=2 staging ring, and GPU-to-host copy-backs take page runs and give pages back one at a
//     time (`alloc_pages` / `alloc_scattered_pages` / `free_page`), so multi-page runs never wait on their last page.
// Each client is guaranteed its reservation and may borrow what the others leave unused, up to the pool cap.
// Wholly free slabs past the warm floor go back to the driver after they have been idle (`trim_idle`).
//
// Lock rank: `slab_mu` is a Rank 4 leaf (never acquires Ranks 0-3) and is never held across vkCreateBuffer,
// vkAllocateMemory, vkMapMemory, vkUnmapMemory, vkDestroyBuffer or vkFreeMemory.

#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "gfx/memory/card_memory.h"

namespace host::gfx::memory {

inline constexpr uint64_t kStagingPageBytes = 64ull << 10;
inline constexpr uint64_t kStagingSlabBytes = 8ull << 20;
inline constexpr uint32_t kStagingSlabPages = static_cast<uint32_t>(kStagingSlabBytes / kStagingPageBytes);

enum class StagingClient : uint8_t { Upload, Detile, StreamedTexture, CopyBack, VideoSnapshot, Count };
inline constexpr size_t kStagingClientCount = static_cast<size_t>(StagingClient::Count);

// A contiguous run of pages inside one slab (a whole slab for a lease).
struct StagingRun {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t buf_offset = 0;
    VkDeviceAddress bda = 0;
    uint8_t* host_ptr = nullptr;
    uint32_t slab = UINT32_MAX;
    uint32_t first_page = 0;
    uint32_t page_count = 0;
    explicit operator bool() const noexcept { return host_ptr != nullptr; }
    uint64_t bytes() const noexcept { return uint64_t(page_count) * kStagingPageBytes; }
};

class HostStagingSlabPool {
  public:
    struct Limits {
        uint64_t cap_bytes = 0;                                    // all clients together
        uint64_t warm_bytes = 0;                                   // wholly free slabs kept mapped past trim_idle
        std::array<uint64_t, kStagingClientCount> reserve_bytes{}; // guaranteed to each client
        std::array<uint64_t, kStagingClientCount> max_bytes{};     // each client's own ceiling (0: the cap)
    };
    // clamp(host RAM / 32, 256 MiB, 1 GiB), in whole slabs.
    static uint64_t default_cap_bytes(uint64_t host_ram_bytes) noexcept;
    // Upload >= 128 MiB, detile 64 MiB reserve / 256 MiB max (capped at cap/4 and cap/2), op=2 the remainder.
    static Limits default_limits(uint64_t cap_bytes) noexcept;

    HostStagingSlabPool(VkDevice device, CardMemory& card, const VkPhysicalDeviceMemoryProperties& mem_props,
                        bool unified_memory, const Limits& limits);
    ~HostStagingSlabPool();
    HostStagingSlabPool(const HostStagingSlabPool&) = delete;
    HostStagingSlabPool& operator=(const HostStagingSlabPool&) = delete;

    // A run of `page_count` (1..128) contiguous pages, growing a slab off-lock if none has room. Call off Ranks 0-3.
    // `beyond_cap`: transient overflow may exceed client max / pool cap (reclaimed by trim_idle once idle).
    // Empty when the client's share or the cap is spent, the pool is shut down, or the driver refuses a slab.
    StagingRun alloc_pages(StagingClient client, uint32_t page_count, bool beyond_cap = false);
    // Appends up to `count` single-page runs (not necessarily contiguous) into `out` with batched locking.
    // Returns the number of pages appended. Call off Ranks 0-3.
    size_t alloc_scattered_pages(StagingClient client, size_t count, std::vector<StagingRun>& out,
                                 bool beyond_cap = false);
    // Gives one page of an earlier run back (any thread, any lock: Rank 4 leaf, no Vulkan call).
    void free_page(StagingClient client, uint32_t slab, uint32_t page);
    // Gives a batch of (slab, page) entries back under one slab_mu acquisition (Rank 4 leaf, no Vulkan call).
    void free_pages_batch(StagingClient client, std::span<const std::pair<uint32_t, uint32_t>> slab_pages);
    void free_run(StagingClient client, const StagingRun& run);

    // A whole slab. `beyond_cap`: bytes with no other source (mandatory detached uploads) may exceed the cap.
    StagingRun lease_slab(StagingClient client, bool beyond_cap = false);
    void return_slab(StagingClient client, const StagingRun& run);

    // Frees wholly free slabs idle >= idle_ns past the warm floor (all of them with idle_ns == 0 and warm == false).
    // Vulkan frees run off slab_mu. Returns the slabs freed.
    size_t trim_idle(uint64_t now_ns, uint64_t idle_ns, bool keep_warm = true);
    // Stops new allocations and frees every wholly free slab; slabs with live pages go when the pool is destroyed.
    void shutdown();

    struct Usage {
        uint64_t cap_bytes = 0;
        uint64_t live_bytes = 0; // pages and leased slabs handed out
        uint64_t peak_live_bytes = 0;
        uint64_t slab_bytes = 0; // mapped slabs, free or not
        uint64_t peak_slab_bytes = 0;
        uint64_t slabs_created = 0, slabs_freed = 0, denials = 0;
        std::array<uint64_t, kStagingClientCount> client_bytes{};
        std::array<uint64_t, kStagingClientCount> client_peak_bytes{};
    };
    Usage usage() const;
    uint64_t client_bytes(StagingClient client) const;
    Limits limits() const;
    // Updates a client's guaranteed reservation and hard ceiling (0: pool cap) under slab_mu.
    void set_client_limits(StagingClient client, uint64_t reserve_bytes, uint64_t max_bytes);
    // Tests only: overrides a client's hard ceiling (0: pool cap unless zero_means_deny) and returns the previous
    // value.
    uint64_t set_client_max_for_test(StagingClient client, uint64_t max_bytes, bool zero_means_deny = false);
    uint32_t memory_type() const noexcept; // UINT32_MAX until the first slab
    bool memory_type_device_local() const noexcept;
    // Diag-3 Invariant #9: opt-in bitmap double-free, lease state, and accounting sum checks (0 ns when off).
    void set_verify_invariants(bool on, std::atomic<uint64_t>* checks_counter = nullptr,
                               std::atomic<uint64_t>* violations_counter = nullptr,
                               bool stop_on_error = false) noexcept;

  private:
    struct State;
    std::unique_ptr<State> s_;
};

} // namespace host::gfx::memory
