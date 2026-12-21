#pragma once
// Texture commit identity tracker & --checking verifier for non-streamed RAGE textures
// (H1 grcTexture_PlaceFromResource, H2 grcTexture_Create, H4 grcTexture_ReleaseBacking).
//
// Maintains a lock-safe identity map (`grcTexture*` / GPU VA -> commit record + optional `--checking`
// content hash at commit time vs first GPU detile/use).

#include "gfx/textures/texture_registry.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace host::gfx::textures {

enum class CommitOrigin : uint8_t {
    None = 0,
    Place = 1,  // H1: grcTexture_PlaceFromResource (0x14032514e)
    Create = 2, // H2: grcTexture_Create (0x14034c001)
};

struct TextureCommitInput {
    uint64_t tex_ptr = 0;      // grcTexture*
    uint64_t memory_va = 0;    // raw [tex+0x18]
    uint64_t gpu_va = 0;       // resolved GPU VA (d3d_resource->gpu_va or arena-rebased memory_va)
    uint64_t cpu_va = 0;       // CPU-readable VA for --checking content hash (0 if unreadable / N/A)
    uint64_t d3d_resource = 0; // [tex+0x20] ID3D12Resource* (0 when lazy)
    uint64_t bytes = 0;        // backing byte size
    uint16_t resource_flags = 0;
    uint16_t bind_flags = 0;
    GameTextureDesc desc{};
    CommitOrigin origin = CommitOrigin::None;
    bool has_guest_pixels = false;
};

struct CommitUnmatchedSample {
    uint64_t gpu_va = 0;
    uint64_t bytes = 0;
    uint64_t caller_rip = 0;
    uint32_t dxgi_format = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    bool is_slot70 = false;
    bool is_arena = false;
};

struct CommitHashMismatchSample {
    uint64_t gpu_va = 0;
    uint64_t bytes = 0;
    uint64_t commit_hash = 0;
    uint64_t use_hash = 0;
    uint32_t dxgi_format = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    CommitOrigin origin = CommitOrigin::None;
};

struct CallerCountEntry {
    uint64_t caller_rip = 0;
    uint64_t count = 0;
};

struct TextureCommitStats {
    // Hook counts (H1 / H2 / H4)
    uint64_t h1_places = 0;
    uint64_t h2_creates = 0;
    uint64_t h2_creates_with_pixels = 0;
    uint64_t h4_releases = 0;
    uint64_t h4_matched_releases = 0;
    uint64_t h4_unmatched_releases = 0;
    uint64_t commit_stale_marked = 0;
    uint64_t live_registered = 0;
    uint64_t peak_live_registered = 0;

    // Host non-streamed guest image matching
    uint64_t host_images_slot70 = 0;
    uint64_t host_images_slot133 = 0;
    uint64_t host_images_matched_h1 = 0;
    uint64_t host_images_matched_h2 = 0;
    uint64_t host_images_backfilled_slot133 = 0;
    uint64_t host_images_unmatched_slot70 = 0;
    uint64_t host_images_unmatched_slot133 = 0;
    std::vector<CommitUnmatchedSample> unmatched_samples;

    // --checking: guest-byte hash at H1/H2 commit vs first GPU detile/use
    uint64_t commit_hashed = 0;
    uint64_t commit_hash_unreadable = 0;
    uint64_t first_use_checked = 0;
    uint64_t first_use_match = 0;
    uint64_t first_use_mismatch_h1 = 0;
    uint64_t first_use_mismatch_h2 = 0;
    uint64_t first_use_unreadable = 0;
    uint64_t first_use_skipped_unmap_written = 0;
    uint64_t first_use_skipped_no_hash = 0;
    std::vector<CommitHashMismatchSample> hash_mismatch_samples;

    // Unmap redetile caller attribution
    uint64_t unmap_redetiles = 0;
    std::vector<CallerCountEntry> unmap_redetile_callers;
};

class TextureCommitTracker {
  public:
    static TextureCommitTracker& instance() noexcept;

    bool active() const noexcept { return active_.load(std::memory_order_acquire); }
    void set_active(bool on) noexcept { active_.store(on, std::memory_order_release); }

    bool checking() const noexcept { return checking_.load(std::memory_order_acquire); }
    void set_checking(bool on) noexcept { checking_.store(on, std::memory_order_release); }

    void reset();

    // Safe FNV-1a content hash of guest bytes at `cpu_va` (reads via host::os::read_memory; never faults).
    // For sizes > 4 MiB hashes first 2 MiB + last 2 MiB so large textures stay bounded under --checking.
    static bool hash_guest_bytes(uint64_t cpu_va, uint64_t bytes, uint64_t& out_hash,
                                 uint64_t& out_hashed_bytes) noexcept;

    // H1 / H2: register a committed grcTexture identity (hashes guest bytes off-lock when checking() is true).
    void on_texture_commit(const TextureCommitInput& in);

    // H4: unregister a grcTexture identity on backing release.
    void on_texture_release(uint64_t tex_ptr);

    void note_commit_stale_marked(uint64_t count) noexcept;

    // Called when a non-streamed, non-Bink `contents_from_guest` host Image is created (Slot-70 or Slot-133).
    void on_host_image_created(uint64_t image_id, uint64_t gpu_va, uint64_t bytes, bool is_slot70, bool is_arena,
                               uint16_t width, uint16_t height, uint32_t dxgi_format, uint64_t caller_rip);

    // Called when a host Image is retired.
    void on_host_image_retired(uint64_t image_id);

    // Called when resource_unmap commits a CPU write to an image (excludes legitimate Map/Unmap writes from §5.1).
    void on_image_unmap_write(uint64_t image_id, uint64_t gpu_va);

    // §5.1: called once per image at first GPU use under --checking.
    void on_first_gpu_use(uint64_t image_id, uint64_t gpu_va, uint64_t bytes);

    // Called when resource_unmap triggers a redetile.
    void on_unmap_redetile(uint64_t caller_rip);

    // Non-blocking stats snapshot for stop/crash reporting (returns false if mutex is contended).
    bool try_stats(TextureCommitStats& out) const;
    TextureCommitStats stats() const;

    static std::string format_stop_summary(const TextureCommitStats& st);

  private:
    TextureCommitTracker() = default;

    struct CommitRecord {
        uint64_t tex_ptr = 0;
        uint64_t memory_va = 0;
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t d3d_resource = 0;
        uint64_t bytes = 0;
        uint16_t resource_flags = 0;
        uint16_t bind_flags = 0;
        GameTextureDesc desc{};
        CommitOrigin origin = CommitOrigin::None;
        bool has_guest_pixels = false;
        bool has_commit_hash = false;
        uint64_t commit_hash = 0;
        uint64_t hash_bytes = 0;
        bool unmap_written = false;
    };

    struct HostImageRecord {
        uint64_t image_id = 0;
        uint64_t gpu_va = 0;
        uint64_t bytes = 0;
        uint64_t matched_tex_ptr = 0;
        CommitOrigin matched_origin = CommitOrigin::None;
        uint64_t caller_rip = 0;
        uint32_t dxgi_format = 0;
        uint16_t width = 0;
        uint16_t height = 0;
        bool is_slot70 = false;
        bool is_arena = false;
        bool matched = false;
        bool unmap_written = false;
    };

    static constexpr size_t kMaxUnmatchedSamples = 8;
    static constexpr size_t kMaxHashMismatchSamples = 8;
    static constexpr size_t kMaxUnmapCallers = 16;

    void fill_stats_locked(TextureCommitStats& out) const;
    void erase_va_link_locked(uint64_t gpu_va, uint64_t tex_ptr);
    void erase_host_va_link_locked(uint64_t gpu_va, uint64_t image_id);
    static void record_caller_locked(std::vector<CallerCountEntry>& table, size_t max_entries, uint64_t rip);

    std::atomic<bool> active_{false};
    std::atomic<bool> checking_{false};

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, CommitRecord> live_by_tex_;
    std::unordered_multimap<uint64_t, uint64_t> live_by_gpu_va_;

    std::unordered_map<uint64_t, HostImageRecord> host_images_;
    std::unordered_multimap<uint64_t, uint64_t> host_images_by_va_;

    // Counters
    uint64_t h1_places_ = 0;
    uint64_t h2_creates_ = 0;
    uint64_t h2_creates_with_pixels_ = 0;
    uint64_t h4_releases_ = 0;
    uint64_t h4_matched_releases_ = 0;
    uint64_t h4_unmatched_releases_ = 0;
    uint64_t commit_stale_marked_ = 0;
    uint64_t peak_live_registered_ = 0;

    uint64_t host_images_slot70_ = 0;
    uint64_t host_images_slot133_ = 0;
    uint64_t host_images_matched_h1_ = 0;
    uint64_t host_images_matched_h2_ = 0;
    uint64_t host_images_backfilled_slot133_ = 0;
    uint64_t host_images_unmatched_retired_slot70_ = 0;
    uint64_t host_images_unmatched_retired_slot133_ = 0;
    std::vector<CommitUnmatchedSample> unmatched_samples_;

    uint64_t commit_hashed_ = 0;
    uint64_t commit_hash_unreadable_ = 0;
    uint64_t first_use_checked_ = 0;
    uint64_t first_use_match_ = 0;
    uint64_t first_use_mismatch_h1_ = 0;
    uint64_t first_use_mismatch_h2_ = 0;
    uint64_t first_use_unreadable_ = 0;
    uint64_t first_use_skipped_unmap_written_ = 0;
    uint64_t first_use_skipped_no_hash_ = 0;
    std::vector<CommitHashMismatchSample> hash_mismatch_samples_;

    uint64_t unmap_redetiles_ = 0;
    std::vector<CallerCountEntry> unmap_redetile_callers_;
};

} // namespace host::gfx::textures
