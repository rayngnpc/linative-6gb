#pragma once
// Authoritative host registry of RAGE's streamed textures (grcTextureStreamer_* / texStream*).
//
// Keyed by the stable guest `grcTexture*` stored in `texStreamMipSlot.texture` (g_texStreamMipSlots,
// 0x149c3e108), which survives backing swaps across `ApplyMipResidency` (0x1443c4bf0) and
// `grcTexture_ReplaceBacking` (0x145454ca0). Fed by named code patches (streamed_texture_hooks.h)
// and DirectStorage request-identity tagging (platform/storage/memory_interface.h).
//
// Drives `TextureRegistryBackend` (`StreamedTextureManager`), which owns one host `VkImage` per
// streamed `grcTexture*` for its whole life. Keeps ownership invariants and mismatch counters
// (all 0 in a healthy run); expensive untagged-storage cross-checks run only under `--checking`.

#include "gfx/gfx_abi.h"
#include "gfx/registry_mismatches.h"
#include "os/thread_safety.h"
#include "platform/storage/memory_interface.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace host::gfx::textures {

// Exact 14-byte RAGE `gfxTextureDesc` embedded at `grcTexture+0x38` and `gfxTexStreamRecord+0x08`
// (read: 0x14501f4a0, 0x140164e52, 0x144ecc940).
struct GameTextureDesc {
    uint16_t width = 0;
    uint16_t height = 0;
    uint16_t depth_or_array_size = 0;
    uint8_t dimension = 0;    // 0=1D, 1=2D, 2=cube, 3=3D
    uint8_t format = 0;       // DXGI_FORMAT byte
    uint8_t swizzle_mode = 0; // AMD swizzle mode byte (0=linear, 5=4KB_S, 9/10=64KB_D)
    uint8_t sample_mode = 0;  // 0=1x
    uint8_t mip_count = 0;
    uint8_t flags_b = 0;
    uint8_t flags_c = 0; // bit 4 = force 0x10a
    uint8_t flags_d = 0; // bit 6 = perf modulation, bit 7 = force array view

    bool operator==(const GameTextureDesc&) const noexcept = default;
};
static_assert(sizeof(GameTextureDesc) == 14, "gfxTextureDesc must match RAGE's 14-byte layout");

// Parsed 0x38-byte RAGE `gfxTexStreamRecord` from `tex_stream_records` (0x149c3e1d0, read: 0x1451fb680).
struct GameStreamLayout {
    uint32_t layout_index = 0;
    uint32_t key_lo = 0;             // +0x00 (> 0xfffffff => has packed tail rank)
    uint32_t mip_flags = 0;          // +0x04 (bits 0..2 rank_count, 24..26 floor_rank, 27 bit27)
    GameTextureDesc desc{};          // +0x08 (14 bytes)
    uint16_t total_tiles = 0;        // +0x16 (64 KiB tiles)
    uint16_t group_start_pages[4]{}; // +0x18 (4 KiB pages)
    uint16_t group_page_counts[4]{}; // +0x20 (4 KiB pages)
    uint16_t slice_count = 0;        // +0x28
    uint16_t pages_per_slice = 0;    // +0x2a (4 KiB pages)
    uint32_t total_bytes = 0;        // +0x2c
    uint16_t backing_offset = 0;     // +0x30

    uint8_t rank_count() const noexcept { return static_cast<uint8_t>(mip_flags & 7u); }
    uint8_t floor_rank() const noexcept { return static_cast<uint8_t>((mip_flags >> 24) & 7u); }
    bool has_bit27() const noexcept { return ((mip_flags >> 27) & 1u) != 0; }
    bool has_tail_rank() const noexcept { return key_lo >= 0x10000000u; }
    uint8_t max_rank() const noexcept { return static_cast<uint8_t>(rank_count() + (has_tail_rank() ? 1u : 0u)); }

    // Exact MostDetailedMip computed by ApplyMipResidency (0x1443c4d35), RetirePreviousBacking
    // (0x140121da4), and texStreamBatch_Commit (0x1443c529a), with sub_144ecc510's 0xf clamp.
    uint32_t min_mip_for_rank(uint8_t effective_rank) const noexcept {
        if (effective_rank == 0)
            return desc.mip_count > 0 ? uint32_t(desc.mip_count - 1u) : 0u;
        const int32_t raw = int32_t(rank_count()) - int32_t(effective_rank) + (has_tail_rank() ? 1 : 0);
        return raw > 0 ? static_cast<uint32_t>(raw) : 0u;
    }

    // Exact mip-group index [0..3] (0 = finest, max_rank-1 = coarsest/tail) for 1-based rank.
    uint8_t group_for_rank(uint8_t rank) const noexcept {
        if (rank == 0)
            return 0xffu;
        const int32_t g = int32_t(rank_count()) - int32_t(rank) + (has_tail_rank() ? 1 : 0);
        return (g >= 0 && g < 4) ? static_cast<uint8_t>(g) : 0xffu;
    }

    // Exact block size-class rounding from grcTextureStreamer_RoundBlockBytes (0x144fd2840) and
    // tex_stream_block_size_class_pages (0x1465f6d20, read): <= 0x18000 maps to {1,2,4,8,12,16,24} 4 KiB pages,
    // larger sizes round up to 64 KiB.
    static uint64_t round_block_bytes(uint64_t bytes) noexcept {
        static constexpr uint8_t kClassPages[25] = {1,  1,  2,  4,  4,  8,  8,  8,  8,  12, 12, 12, 12,
                                                    16, 16, 16, 16, 24, 24, 24, 24, 24, 24, 24, 24};
        if (bytes <= 0x18000u)
            return uint64_t(kClassPages[(bytes + 0xfffu) >> 12]) << 12;
        return (bytes + 0xffffu) & ~0xffffull;
    }

    // Exact GPU backing allocation size owned by this texture at `rank`:
    // - Block path (1 <= rank <= floor_rank): grcTextureStreamer_AllocGpuBlock allocates only
    //   RoundBlockBytes(group_page_counts[group_for_rank(rank)] << 12) (read: 0x140123035, 0x1443c4ee0),
    //   even though CreateTextureOnBlock stores layout.total_bytes in grcTexture+0x08/+0x0c for D3D12 SRV sizing.
    // - Page path (rank > floor_rank): memArena_AllocPagesGpu reserves total_bytes (starting at +backing_offset,
    //   read: 0x140122fd6, 0x1443c4ce1).
    uint64_t backing_alloc_bytes_for_rank(uint8_t rank) const noexcept {
        if (rank == 0)
            return 0;
        if (rank <= floor_rank()) {
            const uint8_t grp = group_for_rank(rank);
            if (grp < 4 && group_page_counts[grp] != 0)
                return round_block_bytes(uint64_t(group_page_counts[grp]) << 12);
            return 0;
        }
        if (total_bytes > backing_offset)
            return uint64_t(total_bytes - backing_offset);
        return uint64_t(total_bytes);
    }

    // Parse raw 0x38 bytes from guest `tex_stream_records + layout_index * 0x38`.
    static GameStreamLayout parse_raw(uint32_t layout_index, const void* raw_record) noexcept;
};

enum class CreateSource : uint8_t {
    AddMipSlotRefs = 0, // texStreamHandle_AddMipSlotRefs -> sub_14501f1a0 (0x1400e9c65)
    EnqueueMipReads = 1 // texStreamManager_EnqueueMipReads when slot->texture was null (0x1443c4850)
};

enum class DestroySource : uint8_t {
    DetachSlotTexture = 0, // grcTextureStreamer_DetachSlotTexture (0x14516b5d0)
    EvictMips = 1          // grcTextureStreamer_EvictMips (0x1443c4f5f)
};

enum class RankEventKind : uint8_t {
    Create = 0,
    Request = 1,
    StorageArrived = 2,
    ApplyResidency = 3,
    CommitCap = 4,
    Publish = 5,
    Evict = 6,
    Retire = 7,
    Destroy = 8,
};

struct RankHistoryEntry {
    RankEventKind kind = RankEventKind::Create;
    uint8_t from_rank = 0;
    uint8_t to_rank = 0;
    uint8_t cap_rank = 0;
    uint8_t group_first = 0xff;
    uint8_t group_last = 0xff;
    uint64_t backing_va = 0;
    uint64_t seq = 0;
};

struct StreamedTextureSnapshot {
    uint64_t texture_ptr = 0;
    uint64_t handle_ptr = 0;
    uint64_t persistent_desc_handle = 0;
    uint64_t backing_gpu_va = 0;
    uint64_t backing_bytes = 0;
    uint32_t layout_index = 0;
    uint16_t slot_index = 0;
    uint8_t requested_rank = 0;
    uint8_t completed_rank = 0;
    uint8_t cap_rank = 0;
    uint8_t published_min_mip = 0xff;
    uint8_t arrived_group_mask = 0; // bit g set when storage delivered group g
    bool alive = false;
    uint32_t generation = 0;
    GameStreamLayout layout{};
    uint32_t history_count = 0;
    std::array<RankHistoryEntry, 16> history{};
};

// First offender recorded for each mismatch counter (shared with RtRegistry via gfx/registry_mismatches.h).
using FirstOffender = host::gfx::RegistryFirstOffender;

enum class MismatchKind : uint8_t {
    UnregisteredPublish = 0,
    StorageUntaggedTtpf = 1,
    StorageUntaggedStreamedPage = 2,
    StorageUnknownTag = 3,
    RankMismatch = 4,
    VaMismatch = 5,
    LifetimeMismatch = 6,
    DoubleDestroy = 7,
    UnknownDestroy = 8,
    SlotOverwrittenLive = 9,
    LeakedAtShutdown = 10,
    Count = 11,
};

const char* mismatch_kind_name(MismatchKind kind) noexcept;

using TexMismatchTable = host::gfx::RegistryMismatchTable<MismatchKind, static_cast<size_t>(MismatchKind::Count)>;

struct TextureRegistryStats {
    bool checking_mode = false;
    bool shutdown_audit_table_cleared = false;

    // Activity counters
    uint64_t created_add_slot_refs = 0;
    uint64_t created_enqueue_reads = 0;
    uint64_t destroyed_detach = 0;
    uint64_t destroyed_evict = 0;
    uint64_t live_now = 0;
    uint64_t peak_live = 0;

    uint64_t requests_total = 0;
    uint64_t requests_page_path = 0;
    uint64_t requests_block_path = 0;
    uint64_t requests_downgrade_read = 0;

    uint64_t storage_tagged_reqs = 0;
    uint64_t storage_tagged_bytes = 0;
    uint64_t storage_completed_tagged = 0;
    uint64_t storage_completed_ttpf = 0;
    uint64_t storage_ttpf_catalog = 0; // ETPF pool header/catalog metadata reads in texStreamManager_LoadPool
    uint64_t storage_checked_untagged_va = 0;

    uint64_t publish_views = 0;

    uint64_t commit_cap_updates = 0;
    uint64_t evicts_total = 0;
    uint64_t retires_total = 0;
    uint64_t mip_residency_crosschecks = 0;
    uint64_t checked_shutdown_slots = 0;

    // Shared mismatch table (counts, denominators, and first offenders; every count must be 0 in a healthy run).
    TexMismatchTable mismatch_table{};

    uint64_t mismatch(MismatchKind k) const noexcept { return mismatch_table.count(k); }
    const FirstOffender& offender(MismatchKind k) const noexcept { return mismatch_table.offender(k); }
    uint64_t total_mismatches() const noexcept { return mismatch_table.total(); }
};

// Thread-local active slot-70 view context set around `sub_144ecc510` (Publish) and
// `grcTextureStreamer_UpdateResidency` (StreamCreate).
struct ActiveViewContext {
    enum class Kind : uint8_t { None = 0, Publish = 1, StreamCreate = 2 };
    Kind kind = Kind::None;
    uint64_t texture_ptr = 0;
    uint64_t view_ptr = 0;
    uint64_t desc_handle = 0;
    uint32_t min_mip = 0;
};

// Host backend driven by TextureRegistry lifecycle events (implemented by StreamedTextureManager).
class TextureRegistryBackend {
  public:
    virtual ~TextureRegistryBackend() = default;
    virtual void on_texture_create(uint64_t texture_ptr, uint32_t generation, const GameStreamLayout& layout,
                                   uint64_t initial_backing_gpu_va) noexcept = 0;
    virtual void on_texture_request(uint64_t texture_ptr, const GameStreamLayout& layout, uint8_t cur_rank,
                                    uint8_t target_rank, uint64_t new_backing_gpu_va,
                                    bool is_downgrade_read) noexcept = 0;
    virtual void on_texture_residency(uint64_t texture_ptr, uint64_t old_gpu_va, uint64_t res_gpu_va,
                                      uint8_t completed_rank, uint8_t cap_rank) noexcept = 0;
    virtual void on_texture_evict(uint64_t old_texture_ptr, uint64_t new_texture_ptr, uint8_t cur_rank,
                                  uint8_t target_rank, uint8_t post_completed_rank, uint8_t post_cap_rank,
                                  uint64_t post_backing_gpu_va, uint32_t expected_generation = UINT32_MAX) noexcept = 0;
    virtual void on_texture_detach(uint64_t texture_ptr) noexcept = 0;
};

class TextureRegistry {
  public:
    static constexpr size_t kMaxDestroyedGens = 65536;
    static constexpr uint32_t kAnyGeneration = UINT32_MAX;

    static TextureRegistry& instance() noexcept;

    void reset();

    // Attaches or detaches the host streamed-texture backend (owned by VkDeviceContext).
    void set_backend(TextureRegistryBackend* backend) noexcept { backend_.store(backend, std::memory_order_release); }
    TextureRegistryBackend* backend() const noexcept { return backend_.load(std::memory_order_acquire); }

    // Enables/disables heavy cross-checks on unrelated hot paths (no-context slot-70 views and
    // untagged DirectStorage completions). Wired to host `--checking` mode in main.cpp.
    void set_checking(bool enabled) noexcept;
    bool checking_enabled() const noexcept { return checking_.load(std::memory_order_relaxed); }

    // Thread-local view context helpers (zero lock, zero allocation).
    static void set_active_view_context(const ActiveViewContext& ctx) noexcept;
    static void clear_active_view_context() noexcept;
    static const ActiveViewContext& active_view_context() noexcept;

    // Lifecycle observations from RAGE's streamer hooks.
    void on_create(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index, const GameStreamLayout& layout,
                   uint64_t persistent_desc_handle, uint64_t initial_backing_gpu_va, uint64_t initial_backing_bytes,
                   CreateSource source);

    void on_request(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index, const GameStreamLayout& layout,
                    uint8_t cur_rank, uint8_t target_rank, uint64_t new_backing_gpu_va, uint64_t new_backing_bytes,
                    bool is_temp_replacement_tex, bool is_downgrade_read);

    void on_commit_cap(uint64_t texture_ptr, uint16_t slot_index, uint8_t new_cap_rank);

    // Completion cross-check from `stream.mip_residency` (0x1443c4d1e inside ApplyMipResidency).
    void on_mip_residency(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index, uint32_t layout_index,
                          uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes, uint8_t from_rank,
                          uint8_t to_rank, uint8_t completed_rank, uint8_t cap_rank);

    // Called BEFORE `sub_144ecc510` executes slot 70; saves and returns the prior TLS view context, installs Publish
    // context, and cross-checks identity. Pass the returned context to `on_publish_exit(prev)` to restore it (required
    // when `EvictMips` calls `CopyNullSrv -> PublishStreamedSrv` inside `UpdateResidency`'s `StreamCreate` scope).
    [[nodiscard]] ActiveViewContext on_publish_enter(uint64_t texture_ptr, uint64_t view_ptr, uint64_t desc_handle,
                                                     uint32_t min_mip, uint64_t current_backing_gpu_va);
    void on_publish_exit(const ActiveViewContext& prev) noexcept;

    // Called around `grcTextureStreamer_EvictMips` (0x1443c4d90).
    // `on_evict_enter` captures the pre-evict generation (0 if not live) and marks `old_texture_ptr` as in-flight
    // so a concurrent `AddMipSlotRefs` reusing the freed pointer between `grcTexture_Release` (0x1443c4f5f) and
    // `on_evict_complete` neither emits a false `LifetimeMismatch` nor has its new entry destroyed.
    // `expected_generation == kAnyGeneration` disables the generation guard for legacy unit tests.
    uint32_t on_evict_enter(uint64_t old_texture_ptr) noexcept;
    void on_evict_complete(uint64_t old_texture_ptr, uint64_t new_texture_ptr, uint64_t handle_ptr, uint16_t slot_index,
                           uint8_t cur_rank, uint8_t target_rank, uint8_t post_completed_rank, uint8_t post_cap_rank,
                           uint64_t post_backing_gpu_va, uint32_t expected_generation = kAnyGeneration);

    // Called around `grcTextureStreamer_RetirePreviousBacking` (0x140121c70):
    // `on_retire_enter` arms a zero-lock TLS marker so an in-call RebindSlotSrv (which only runs when
    // RAGE's atomic `lock dec slot->lock_flag` hit 0) updates completed/cap without racing `Commit`.
    // `on_retire_complete` runs after the call returns, retiring `retired_backing_gpu_va` and syncing post ranks.
    void on_retire_enter(uint64_t texture_ptr, uint8_t target_rank) noexcept;
    void on_retire_complete(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index, uint8_t cur_rank,
                            uint8_t target_rank, uint8_t post_completed_rank, uint8_t post_cap_rank,
                            uint64_t retired_backing_gpu_va);

    // Called from `grcTextureStreamer_DetachSlotTexture` (0x14516b5d0).
    void on_detach(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index);

    // Cross-check from DirectStorage request completion (before IsComplete publishes).
    void on_storage_completed(const host::storage::StorageRequestCompletedInfo& info);

    // Shutdown cross-check against RAGE's live `g_texStreamMipSlots` table (16 B per slot, +0 = texture*).
    // Marks any registry entry still `alive` whose slot no longer points to `texture_ptr` as `LeakedAtShutdown`.
    // Optional `safe_reader(slot_addr, out_tex)` allows crash-safe OS reads (`guest_read.h`).
    using SlotReadFn = std::function<bool(uint64_t slot_addr, uint64_t& out_tex)>;
    void audit_against_slot_table(const void* slots_base, uint32_t slot_table_entries = 0,
                                  const SlotReadFn& safe_reader = {});
    bool try_audit_against_slot_table(const void* slots_base, uint32_t slot_table_entries = 0,
                                      const SlotReadFn& safe_reader = {});
    void note_shutdown_audit_table_cleared();
    bool try_note_shutdown_audit_table_cleared();

    struct BackingMatch {
        uint64_t texture_ptr = 0;
        uint64_t base_gpu_va = 0;
        uint64_t bytes = 0;
    };
    // Span overlap query against `backing_index_` (O(1) lock-free fast-out when empty; O(log N) otherwise).
    bool find_backing_overlap(uint64_t gpu_va, uint64_t bytes, BackingMatch& out) const noexcept;
    // Returns true if `texture_ptr` was previously destroyed/detached (used by S2 to distinguish late storage reads
    // after detach from truly unregistered textures).
    bool was_recently_detached(uint64_t texture_ptr) const noexcept;
    // Returns the live entry's per-pointer generation (1, 2, ...), or 0 if `texture_ptr` is not currently live.
    uint32_t generation_of(uint64_t texture_ptr) const noexcept;

    bool lookup(uint64_t texture_ptr, StreamedTextureSnapshot& out) const;
    size_t backing_index_size() const;
    size_t destroyed_gens_size() const;
    TextureRegistryStats stats() const;
    bool try_stats(TextureRegistryStats& out) const;
    std::string format_stop_summary() const;
    bool try_format_stop_summary(std::string& out) const;
    static std::string format_stop_summary_from_stats(const TextureRegistryStats& s);

    // Test-only RAII lock guard for verifying stop-path try_lock APIs never deadlock when mu_ is held.
    class ScopedLockForTest {
      public:
        explicit ScopedLockForTest(TextureRegistry& reg) : lk_(reg.mu_) {}

      private:
        host::os::CheckedUniqueLock lk_;
    };

    // True once at least one streamed-texture lifecycle event has been observed (`any_event_`).
    bool active() const noexcept { return any_event_.load(std::memory_order_relaxed); }

  private:
    struct PendingBacking {
        uint64_t gpu_va = 0;
        uint64_t bytes = 0;
    };

    struct Entry {
        uint64_t texture_ptr = 0;
        uint64_t handle_ptr = 0;
        uint64_t persistent_desc_handle = 0;
        uint64_t backing_gpu_va = 0;
        uint64_t backing_bytes = 0;
        uint32_t layout_index = 0;
        uint16_t slot_index = 0;
        uint8_t requested_rank = 0;
        uint8_t completed_rank = 0;
        uint8_t cap_rank = 0;
        uint8_t published_min_mip = 0xff;
        uint8_t arrived_group_mask = 0;
        bool alive = true;
        uint32_t generation = 1;
        GameStreamLayout layout{};

        std::array<PendingBacking, 4> pending_backings{};
        uint8_t pending_count = 0;
        std::array<PendingBacking, 4> retiring_backings{};
        uint8_t retiring_count = 0;

        // Set of distinct base VAs currently registered in `backing_index_` for this entry (no refcounts).
        std::array<uint64_t, 8> indexed_vas{};
        uint8_t indexed_va_count = 0;
        std::vector<uint64_t> indexed_vas_overflow;

        std::array<RankHistoryEntry, 16> history{};
        uint32_t history_head = 0;
        uint32_t history_count = 0;

        void push_history(const RankHistoryEntry& ev) noexcept {
            history[history_head] = ev;
            history_head = (history_head + 1u) % history.size();
            if (history_count < history.size())
                ++history_count;
        }

        bool has_indexed_va(uint64_t va) const noexcept {
            for (uint8_t i = 0; i < indexed_va_count; ++i)
                if (indexed_vas[i] == va)
                    return true;
            for (uint64_t v : indexed_vas_overflow)
                if (v == va)
                    return true;
            return false;
        }

        void add_indexed_va(uint64_t va) {
            if (has_indexed_va(va))
                return;
            if (indexed_va_count < indexed_vas.size())
                indexed_vas[indexed_va_count++] = va;
            else
                indexed_vas_overflow.push_back(va);
        }

        bool remove_indexed_va(uint64_t va) noexcept {
            for (uint8_t i = 0; i < indexed_va_count; ++i) {
                if (indexed_vas[i] == va) {
                    indexed_vas[i] = indexed_vas[--indexed_va_count];
                    return true;
                }
            }
            for (size_t i = 0; i < indexed_vas_overflow.size(); ++i) {
                if (indexed_vas_overflow[i] == va) {
                    indexed_vas_overflow[i] = indexed_vas_overflow.back();
                    indexed_vas_overflow.pop_back();
                    return true;
                }
            }
            return false;
        }
    };

    struct BackingSpan {
        uint64_t end_va = 0;
        uint64_t texture_ptr = 0;
    };

    using DiagReport = TexMismatchTable::PendingEvent;

    DiagReport record_mismatch_locked(MismatchKind kind, uint64_t addr, uint64_t caller, uint64_t detail_a,
                                      uint64_t detail_b) noexcept HOST_REQUIRES(mu_);
    static void emit_diag(const DiagReport& r) noexcept;

    void index_backing_locked(Entry& owner, uint64_t va, uint64_t bytes, DiagReport& out_alias_diag) HOST_REQUIRES(mu_);
    void unindex_backing_locked(Entry& owner, uint64_t va) HOST_REQUIRES(mu_);
    void unindex_all_backings_locked(Entry& owner) HOST_REQUIRES(mu_);
    uint64_t find_backing_owner_locked(uint64_t va) const noexcept HOST_REQUIRES(mu_);
    void record_destroyed_gen_locked(uint64_t texture_ptr, uint32_t gen) HOST_REQUIRES(mu_);
    void destroy_entry_locked(uint64_t texture_ptr, uint64_t handle_ptr, uint16_t slot_index, DestroySource source,
                              DiagReport& out_diag) HOST_REQUIRES(mu_);
    void audit_against_slot_table_locked(const void* slots_base, uint32_t slot_table_entries,
                                         const SlotReadFn& safe_reader, DiagReport& first_diag) HOST_REQUIRES(mu_);

    mutable host::os::CheckedMutex mu_;
    std::unordered_map<uint64_t, Entry> live_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint16_t, uint64_t> slot_to_tex_ HOST_GUARDED_BY(mu_);
    std::unordered_map<uint64_t, uint32_t>
        in_flight_evicts_ HOST_GUARDED_BY(mu_); // texture_ptr -> active EvictMips refcount
    std::unordered_map<uint64_t, uint32_t>
        destroyed_gens_ HOST_GUARDED_BY(mu_); // texture_ptr -> last generation destroyed (bounded FIFO)
    std::deque<uint64_t> destroyed_order_ HOST_GUARDED_BY(mu_);
    std::map<uint64_t, BackingSpan>
        backing_index_ HOST_GUARDED_BY(mu_);     // base_gpu_va -> owned span (set-owned, zero refcounts)
    std::atomic<size_t> backing_index_count_{0}; // lock-free fast-out for find_backing_overlap()
    TextureRegistryStats stats_ HOST_GUARDED_BY(mu_){};
    uint64_t seq_ HOST_GUARDED_BY(mu_) = 0;
    std::atomic<bool> any_event_{false};
    std::atomic<bool> checking_{false};
    std::atomic<TextureRegistryBackend*> backend_{nullptr};
};

} // namespace host::gfx::textures
