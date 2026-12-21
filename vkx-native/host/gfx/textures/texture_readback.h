#pragma once

// Host-owned cached CPU readback handoff for RAGE `gfxTextureReadback` records that take the raw-backing
// branch (`rb->cpu_buffer == nullptr`, e.g. PedShot linear targets, Savegame/HDR screenshots, StudioShot PNGs).
//
// Design (native/DESIGN.md §4):
//  - On Scarlett UMA, `gfxTextureReadback_Init` (0x1409799e0) only allocates a CPU staging buffer for streamed
//    textures (`flags_c & 0x40` + streaming handle), leaving `rb->cpu_buffer == nullptr` and pointing
//    `rb->sample_data` directly at raw RT memory; `gfxTextureReadback_Copy` (0x140979650) then returns before
//    command-list slot 62 (`CopyMemoryToMemoryX`), and CPU converters read raw RT bytes via `memcpy`.
//  - On a discrete GPU host, GPU-only RT memory is never read by the CPU. At `gfxTextureReadback_Copy`, we
//    allocate/reuse a host-owned cached CPU buffer, point `rb->sample_data` at it, and schedule a Vulkan
//    image->host-cached staging copy directly on the active command list. Strictly before the submission's fences
//    publish, the completion thread populates this cached buffer and marks the generation complete. Before CPU
//    conversion (`gfxTextureReadback_DetileInto`, JPEG/PNG export), `wait_ready()` guarantees visibility.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace host::gfx {

class VkDeviceContext;

namespace textures {

// One immutable-capacity host-owned cached CPU buffer backing a `gfxTextureReadback` handoff.
// Shared between `TextureReadbackRegistry` (keyed by guest `gfxTextureReadback*`) and the in-flight
// `Recording::RetileOp` so destroying or overwriting the guest record while GPU work is in flight never
// causes a use-after-free.
struct TextureReadbackBuffer {
    explicit TextureReadbackBuffer(uint64_t bytes) : data(static_cast<size_t>(bytes), 0u) {}

    void* cpu_ptr() noexcept { return data.data(); }
    uint64_t byte_size() const noexcept { return static_cast<uint64_t>(data.size()); }

    void mark_submitted(uint64_t gen) noexcept {
        uint64_t cur = submitted_gen.load(std::memory_order_relaxed);
        while (gen > cur && !submitted_gen.compare_exchange_weak(cur, gen, std::memory_order_release)) {
        }
    }

    void mark_complete(uint64_t gen) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (gen > completed_gen.load(std::memory_order_relaxed))
                completed_gen.store(gen, std::memory_order_release);
        }
        cv.notify_all();
    }

    void mark_aborted(uint64_t gen) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (gen > completed_gen.load(std::memory_order_relaxed)) {
                failed.store(true, std::memory_order_release);
                completed_gen.store(gen, std::memory_order_release);
            }
        }
        cv.notify_all();
    }

    std::vector<uint8_t> data; // host-owned cached CPU memory (never resized after construction)
    mutable std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> pending_gen{0};
    std::atomic<uint64_t> submitted_gen{0};
    std::atomic<uint64_t> completed_gen{0};
    std::atomic<bool> failed{false};
};

// Per-device owner of active raw-backing `gfxTextureReadback` handoffs.
class TextureReadbackRegistry {
  public:
    struct Lease {
        std::shared_ptr<TextureReadbackBuffer> buffer;
        uint64_t gen = 0;
    };

    struct Stats {
        uint64_t copies_recorded = 0;
        uint64_t waits_fast = 0;
        uint64_t waits_blocked = 0;
        uint64_t waits_unsubmitted = 0;
        uint64_t releases = 0;
        uint64_t live_entries = 0;
    };

    // Allocates (or safely reuses if idle and large enough) a host-owned cached CPU buffer for `guest_readback`
    // and advances its pending generation.
    Lease begin_copy(uint64_t guest_readback, uint64_t required_bytes);

    // Guarantees that the latest recorded GPU->cached-host readback for `guest_readback` has completed and its
    // bytes are visible in the cached buffer before CPU reads. Returns true if ready (or untracked), false if
    // aborted, device-lost, or never submitted.
    bool wait_ready(uint64_t guest_readback, VkDeviceContext* ctx);

    // Drops the registry entry for `guest_readback` (called on `~gfxTextureReadback`). Any in-flight GPU
    // recording keeps its own shared_ptr alive until completion.
    void release(uint64_t guest_readback);

    // Aborts all pending entries and clears the registry (device shutdown / test reset).
    void clear();

    Stats stats() const noexcept;

  private:
    struct Entry {
        std::shared_ptr<TextureReadbackBuffer> buffer;
        uint64_t target_gen = 0;
    };

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Entry> entries_;
    std::atomic<uint64_t> copies_recorded_{0};
    std::atomic<uint64_t> waits_fast_{0};
    std::atomic<uint64_t> waits_blocked_{0};
    std::atomic<uint64_t> waits_unsubmitted_{0};
    std::atomic<uint64_t> releases_{0};
};

} // namespace textures
} // namespace host::gfx
