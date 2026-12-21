#pragma once

// Opt-in graphics texture, mip-streaming, descriptor, and frame-health auditor (Diag-1).
//
// Zero overhead when disabled:
//   - Every hook call site and entry point gates strictly on relaxed atomic flags (`GfxAuditor::flags_`, default 0).
//   - When all opt-in flags are OFF: zero mutexes taken, zero counters bumped, zero stdout/stderr lines emitted, and
//     `format_gfx_audit_summary()` returns empty.
//
// Lock ordering invariant:
//   - `GfxAuditor::mu_` is strictly a leaf mutex. No Vulkan call, `GpuMemory` call, `DescriptorHeapStore` lock, or
//     file/stderr I/O is ever performed while `mu_` is held.
//
// Environment variables (parsed strictly in `vk_config_env.cpp`):
//   GFX_DUMP_TEXTURES_FRAME=<frame_spec>     diag::FrameSpec (N, A-B, busy+N, busy+A-B, t+S, all)
//   GFX_DUMP_TEXTURES_DIR=<dir>              output directory for textures_f<present>.tsv (or falls back to
//                                            GFX_DUMP_FRAMES_DIR; never writes to cwd `.`)
//   GFX_AUDIT_TEXTURES=0|1                   detailed per-texture mip-upgrade, descriptor & detile-source auditing
//   GFX_AUDIT_MIP_STALL_FRAMES=<N>           present threshold before unresolved mip upgrade is flagged (default 120)
//   GFX_AUDIT_MIP_STALL_MS=<N>               wall-clock floor (ms) before unresolved mip upgrade is flagged (default
//                                            2000; avoids false positives during high-FPS loading screens)
//   GFX_DUMP_FRAMES_AT=<frame_spec>          diag::FrameSpec for targeted present/busy+N PPM dumps (needs
//                                            GFX_DUMP_FRAMES_DIR)
//   GFX_CHECK_FRAME_HEALTH=0|1               opt-in backbuffer health canary (NaN/Inf, magenta sampler-0, uniform)
//   GFX_CHECK_FRAME_HEALTH_EVERY=<N>         cadence for frame health checks when not dumping (default 30)
//   GFX_CHECK_FRAME_HEALTH_MAGENTA_MIN=<N>   minimum opaque magenta pixels to flag anomaly (default 1)

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "diag/frame_spec.h"

namespace host::gfx {

enum class DetileSourceKind : uint8_t {
    Unknown = 0,
    HostSnap = 1,
    HostChunk = 2,
    Op2Ring = 3,
    Mirror = 4,
    Zero = 5,
};

const char* detile_source_kind_name(DetileSourceKind kind) noexcept;

// Standard IEEE 802.3 CRC32 (polynomial 0xEDB88320).
uint32_t crc32_bytes(const void* data, size_t bytes) noexcept;

// Returns true when `data[0..bytes)` is non-empty and every byte is zero.
bool bytes_all_zero(const void* data, size_t bytes) noexcept;

// Returns true for floating-point VkFormats that can hold IEEE NaN/Inf.
bool is_float_health_format(VkFormat fmt) noexcept;

// Bytes per pixel for formats supported by the frame health analyzer (0 if unsupported).
uint32_t frame_health_format_bpp(VkFormat fmt) noexcept;

struct FrameHealthReport {
    uint64_t pixels_checked = 0;
    uint64_t nan_inf_pixels = 0;
    uint64_t magenta_sampler0_pixels = 0;
    bool is_uniform = false;
    bool is_all_black = false;
    bool anomaly = false;
    float uniform_rgb[3] = {0.0f, 0.0f, 0.0f};
};

// Pure pixel-buffer analyzer for the backbuffer health canary (supports RGBA8/BGRA8 UNORM/SRGB,
// A2B10G10R10/A2R10G10B10, B10G11R11_UFLOAT, R16G16B16A16_SFLOAT, R32G32B32A32_SFLOAT).
FrameHealthReport analyze_frame_health(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                       uint64_t magenta_threshold = 1) noexcept;

struct GfxAuditorConfig {
    std::string dump_textures_frame_spec;
    std::string dump_textures_dir;
    bool audit_textures = false;
    // True when GFX_AUDIT_TEXTURES was explicitly set (including 0 to disable in --checking).
    bool audit_textures_explicit = false;
    uint64_t mip_stall_presents = 120;
    uint64_t mip_stall_min_ms = 2000;

    // Targeted frame dumping via diag::FrameSpec (evaluated alongside GFX_DUMP_FRAMES_EVERY; needs
    // GFX_DUMP_FRAMES_DIR).
    std::string dump_frames_at_spec;

    // Backbuffer health canary (default OFF; default cadence every 30 presents when not dumping).
    bool check_frame_health = false;
    uint64_t check_frame_health_every = 30;
    uint64_t magenta_pixel_threshold = 1;
};

struct GfxAuditCounts {
    uint64_t stalled_mip_upgrades = 0;
    uint64_t active_pending_mip_upgrades = 0;
    uint64_t null_tsharp_binds = 0;
    uint64_t sampler0_binds = 0;
    uint64_t source_first_page_zero = 0;
    uint64_t frame_health_checked = 0;
    uint64_t frame_health_nan_inf_frames = 0;
    uint64_t frame_health_nan_inf_pixels = 0;
    uint64_t frame_health_magenta_frames = 0;
    uint64_t frame_health_magenta_pixels = 0;
    uint64_t frame_health_uniform_frames = 0;
    uint64_t texture_dumps = 0;
    uint64_t presents_observed = 0;
};

class GfxAuditor {
  public:
    using Snapshot = GfxAuditCounts;
    static constexpr uint32_t kMaxUniqueLogs = 32;

    static GfxAuditor& instance() noexcept;

    // Fast-path relaxed atomic gates (single load when disabled).
    static bool audit_textures_enabled() noexcept {
        return __builtin_expect((flags_.load(std::memory_order_relaxed) & kFlagAuditTextures) != 0u, 0);
    }
    static bool mip_stall_audit_enabled() noexcept {
        return __builtin_expect(
            (flags_.load(std::memory_order_relaxed) & (kFlagAuditTextures | kFlagAuditMipStall)) != 0u, 0);
    }
    static bool dump_textures_enabled() noexcept {
        return __builtin_expect((flags_.load(std::memory_order_relaxed) & kFlagDumpTextures) != 0u, 0);
    }
    static bool frame_health_enabled() noexcept {
        return __builtin_expect((flags_.load(std::memory_order_relaxed) & kFlagCheckFrameHealth) != 0u, 0);
    }
    static bool dump_frames_at_enabled() noexcept {
        return __builtin_expect((flags_.load(std::memory_order_relaxed) & kFlagDumpFramesAt) != 0u, 0);
    }
    static bool any_opt_in_enabled() noexcept {
        return __builtin_expect(flags_.load(std::memory_order_relaxed) != 0u, 0);
    }

    // Configures the auditor. Automatically enables `audit_textures` whenever `dump_textures_frame_spec` is valid and
    // non-empty so texture metadata, detile counts, and bindless slots are populated before the dump frame fires.
    void configure(const GfxAuditorConfig& cfg);
    // Enables ONLY lightweight `kFlagAuditMipStall` (NOT heavy `kFlagAuditTextures`) when `--checking` is active
    // unless `GFX_AUDIT_TEXTURES` was explicitly configured (honoring `GFX_AUDIT_TEXTURES=0` to disable even
    // `kFlagAuditMipStall`, `GFX_AUDIT_TEXTURES=1` for full auditing, and keeping `--no-checking` strictly inert).
    void configure_for_checking_mode(bool checking_mode);
    GfxAuditorConfig config() const;

    // Resets all counters, tracked textures, pending upgrades, dumped frames, and config to default OFF (for tests).
    void reset() noexcept;

    // Test-only clock injection for deterministic wall-clock stall checks without sleeping.
    using ClockFn = std::function<std::chrono::steady_clock::time_point()>;
    void set_clock_for_test(ClockFn fn);

    // ---- Texture & mip-residency lifecycle hooks (strictly no-op when audit_textures_enabled() is false)
    struct TextureInfo {
        uint64_t image_id = 0;
        uint64_t gpu_va = 0;
        uint64_t guest_bytes = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mips = 0;
        uint32_t first_mip = 0;
        uint32_t total_mips = 0;
        uint32_t dxgi_fmt = 0;
        bool streamed = false;
    };

    void on_image_created(const TextureInfo& info);
    void on_image_view(const TextureInfo& info, bool req_ranged, uint32_t req_most_mip, bool empty_mip_range);
    void on_bindless_slot(const TextureInfo& info, uint32_t slot);
    void on_bindless_rebind(uint32_t slot, uint64_t old_image_id, const TextureInfo& new_info,
                            bool preserve_old_timer = false);
    void on_bindless_release(uint64_t image_id, uint32_t slot);
    void on_image_destroyed(uint64_t image_id);

    // Guest mip-residency observation (`observe_guest_mip_residency` in `d3d12_xs_slot70.cpp`).
    // When `requested_rank == 0` and `cap_rank > completed_rank`, `cap_rank` is treated as the expected target rank.
    void on_mip_residency(uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes, uint8_t completed_rank,
                          uint8_t cap_rank, uint8_t requested_rank = 0);

    // Detile observation (tracks detile count, last detile present, source kind, optional CRC32, and all-zero guest
    // source first page when `source_kind` is a non-zero host/ring source).
    void on_detile(const TextureInfo& info, DetileSourceKind source_kind, bool has_crc32, uint32_t first_page_crc32,
                   bool source_first_page_zero);

    // ---- Descriptor anomaly hooks (strictly gated on audit_textures_enabled(); zero cost when OFF)
    void on_null_tsharp_bind(uint64_t site_va, uint32_t slot, bool storage, const char* reason = nullptr);
    void on_sampler0_bind(uint64_t site_va, uint32_t word0, uint32_t word3, const char* reason = nullptr);

    // ---- Present, GFX_DUMP_FRAMES_AT, texture TSV dump & backbuffer health hooks
    // Returns true if `present_frame` matches `GFX_DUMP_FRAMES_AT`.
    bool should_dump_frame_at(uint64_t present_frame, uint64_t busy_base) const noexcept;

    // Returns true if `GFX_CHECK_FRAME_HEALTH` should inspect this present.
    bool should_check_frame_health(uint64_t present_frame, bool dumping_this_frame) const noexcept;

    // Records the health check result of a presented frame, updating counters and logging loudly on anomaly.
    FrameHealthReport check_frame_health(uint64_t present_frame, VkFormat fmt, uint32_t width, uint32_t height,
                                         const void* pixels, size_t bytes);

    using GuestPageReader = std::function<bool(uint64_t va, uint64_t bytes, std::vector<uint8_t>& out)>;

    // Called once per present (no-op when `!any_opt_in_enabled()`): evaluates pending mip-upgrade stalls and, if the
    // present matches `GFX_DUMP_TEXTURES_FRAME`, dumps `textures_f<present_frame>.tsv`. Returns the dumped file path
    // if a TSV was written, otherwise empty.
    std::string on_present(uint64_t present_frame, uint64_t busy_base, const GuestPageReader& reader = {},
                           const std::string& fallback_dump_dir = {});

    // ---- Summary & inspection
    Snapshot counts() const noexcept;
    Snapshot snapshot() const noexcept { return counts(); }
    // Returns empty string when all opt-in flags are OFF.
    std::string format_gfx_audit_summary() const;
    // Emits `[gfx] ...` once at shutdown strictly when `any_opt_in_enabled()` is true.
    void report_summary_once() noexcept;

  private:
    GfxAuditor() = default;

    enum FlagBits : uint32_t {
        kFlagAuditTextures = 1u << 0,
        kFlagDumpTextures = 1u << 1,
        kFlagCheckFrameHealth = 1u << 2,
        kFlagDumpFramesAt = 1u << 3,
        kFlagAuditMipStall = 1u << 4,
    };

    struct TrackedTexture {
        uint64_t image_id = 0;
        uint64_t gpu_va = 0;
        uint64_t guest_bytes = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mips = 0;
        uint32_t first_mip = 0;
        uint32_t total_mips = 0;
        uint32_t dxgi_fmt = 0;
        bool streamed = false;

        uint8_t resident_rank = 0;
        uint8_t cap_rank = 0;
        uint8_t requested_rank = 0;
        bool has_guest_residency = false;
        uint64_t upgrade_req_present = 0;
        std::chrono::steady_clock::time_point upgrade_req_time{};
        bool stall_counted = false;

        uint64_t detile_count = 0;
        uint64_t last_detile_present = 0;
        DetileSourceKind detile_source_kind = DetileSourceKind::Unknown;
        uint32_t first_page_crc32 = 0;
        bool has_first_page_crc32 = false;

        std::vector<uint32_t> bindless_slots;
    };

    struct PendingVaResidency {
        uint8_t completed_rank = 0;
        uint8_t cap_rank = 0;
        uint8_t requested_rank = 0;
        uint64_t upgrade_req_present = 0;
        std::chrono::steady_clock::time_point upgrade_req_time{};
        bool stall_counted = false;
    };

    static inline std::atomic<uint32_t> flags_{0};

    std::chrono::steady_clock::time_point now_locked() const noexcept;
    void update_flags_locked() noexcept;
    TrackedTexture& upsert_locked(const TextureInfo& info);
    void reindex_va_locked(uint64_t image_id, uint64_t old_va, uint64_t new_va);
    void apply_residency_to_entry_locked(TrackedTexture& e, uint8_t completed_rank, uint8_t cap_rank,
                                         uint8_t requested_rank, uint64_t now_present,
                                         std::chrono::steady_clock::time_point now_time, bool from_guest_residency);
    void log_unique(uint64_t key, const char* fmt, ...) noexcept;

    mutable std::mutex mu_;
    GfxAuditorConfig cfg_{};
    ClockFn clock_fn_{};
    diag::FrameSpec dump_textures_spec_{};
    diag::FrameSpec dump_frames_at_spec_{};
    std::chrono::steady_clock::time_point start_time_ = std::chrono::steady_clock::now();

    std::unordered_map<uint64_t, TrackedTexture> textures_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> va_to_ids_;
    std::unordered_map<uint64_t, PendingVaResidency> va_residency_;
    std::unordered_set<uint64_t> dumped_presents_;
    std::unordered_set<uint64_t> logged_keys_;
    bool missing_tex_dir_warned_ = false;
    bool mip_stall_auto_enabled_ = false;

    std::atomic<uint32_t> logged_count_{0};
    std::atomic<uint64_t> current_present_{0};
    std::atomic<uint64_t> pending_upgrades_{0};

    std::atomic<uint64_t> stalled_mip_upgrades_{0};
    std::atomic<uint64_t> null_tsharp_binds_{0};
    std::atomic<uint64_t> sampler0_binds_{0};
    std::atomic<uint64_t> source_first_page_zero_{0};
    std::atomic<uint64_t> frame_health_checked_{0};
    std::atomic<uint64_t> frame_health_nan_inf_frames_{0};
    std::atomic<uint64_t> frame_health_nan_inf_pixels_{0};
    std::atomic<uint64_t> frame_health_magenta_frames_{0};
    std::atomic<uint64_t> frame_health_magenta_pixels_{0};
    std::atomic<uint64_t> frame_health_uniform_frames_{0};
    std::atomic<uint64_t> texture_dumps_{0};
    std::atomic<uint64_t> presents_observed_{0};
    std::atomic<bool> summary_reported_{false};
};

} // namespace host::gfx
