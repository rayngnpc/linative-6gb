#pragma once
// Host-owned streamed-texture lifecycle and direct storage->staging->detile->VkImage upload pipeline.
//
// Design:
// - One ordinary dense VkImage per live texture, sized strictly to the mips the game has resident (`[first_mip ..
// mips)`),
//   suballocated from large blocks through ImageHeap (MemClass::Streamed). An unpopulated texture holds no VkImage.
// - Rank up: create a new larger right-sized dense VkImage off the recording/submit path, copy retained mips GPU->GPU
//   (`vkCmdCopyImage` on `detile_queue_`), detile only the newly arrived mips from staging into it, then switch the
//   texture's descriptor-heap slots in place once `detile_timeline_` completes and retire the old VkImage after the
//   last consumer submission that could read it (paced off-submit via ImageReaper).
// - Rank down / evict: create a smaller right-sized dense VkImage, copy retained coarse mips GPU->GPU on
// `detile_queue_`,
//   switch descriptor-heap slots once complete, and retire the larger VkImage (full evict to rank 0 nulls slots and
//   retires the VkImage without creating a replacement).
//
// Invariants:
// - Every mutation of a `StreamedEntry` happens strictly under `mu_`. Off-lock Vulkan creation and recording use only
//   value snapshots and retained `Image*`.
// - Descriptor slots only expose GPU-completed mips (`completed_mip_mask`) on a completed `Image*`, and all live
//   descriptor updates/nulls go through GPU-ordered `PendingDescriptorRebind` fixups carrying `(detile_timeline_, S)`
//   so consumer queues establish explicit Vulkan device-side ordering without CPU polling or host-memcpy races.
// - Staging uses `HostStagingSlabPool` as the sole cap (`beyond_cap=false`) with FIFO arrival-order ticketing.

#include "gfx/gfx_abi.h"
#include "gfx/gfx_auditor.h"
#include "gfx/gpu_detile.h"
#include "gfx/linear_ring_arena.h"
#include "gfx/memory/host_staging_pool.h"
#include "gfx/textures/streamed_texture_planner.h"
#include "gfx/textures/texture_registry.h"
#include "gfx/xg_layout.h"
#include "platform/storage/memory_interface.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace host::gfx {
class VkDeviceContext;
class Image;
struct ViewKey;
} // namespace host::gfx

namespace host::gfx::textures {

struct StreamedCopyOp {
    enum class Dir : uint8_t {
        CpuToStreamed = 0,
        StreamedToStreamed = 1,
        StreamedToOther = 2,
        OtherToStreamed = 3,
    };
    Dir dir = Dir::CpuToStreamed;
    uint64_t dst_texture_ptr = 0;
    uint64_t src_texture_ptr = 0;
    Image* dst_img = nullptr; // concrete list-captured dst Image* (retained by Recording)
    Image* src_img = nullptr; // concrete list-captured src Image* (retained by Recording)
    bool whole_resource = false;
    bool is_boxed = false;
    bool dst_shrunk_desc = false;
    bool src_shrunk_desc = false;
    uint32_t dst_mip = 0;
    uint32_t dst_layer = 0;
    uint32_t src_mip = 0;
    uint32_t src_layer = 0;
    uint32_t src_local_written_mask =
        0; // full-resource mip bits already written to src_img earlier in the same Recording
    std::vector<uint32_t> src_local_slice_written_mask; // per-layer local writes for whole-resource multi-layer reads
    uint64_t caller_rip = 0;
};

struct StreamedTextureManagerStats {
    uint64_t live_textures = 0;
    uint64_t populated_textures = 0;
    uint64_t peak_live_textures = 0;
    uint64_t images_created = 0;
    uint64_t images_destroyed = 0;
    uint64_t deferred_retire_pending = 0;

    // Memory comparison: game's resident texture bytes vs live VkImages vs ImageHeap MemClass::Streamed blocks.
    uint64_t live_game_resident_bytes = 0;
    uint64_t peak_game_resident_bytes = 0;
    uint64_t live_image_vram_bytes = 0;
    uint64_t peak_image_vram_bytes = 0;
    uint64_t heap_used_bytes = 0;
    uint64_t heap_block_bytes = 0;
    uint64_t heap_slack_bytes = 0;
    uint64_t heap_blocks = 0;
    uint64_t heap_dedicated_blocks = 0;
    uint64_t heap_vk_allocs = 0;
    uint64_t heap_vk_frees = 0;
    uint64_t direct_dedicated_allocs = 0;
    uint64_t direct_dedicated_frees = 0;
    uint64_t direct_dedicated_bytes = 0;

    // Image creation / destruction pacing metrics.
    double create_rate_per_sec = 0.0;
    double destroy_rate_per_sec = 0.0;
    uint64_t max_create_batch_count = 0;
    double max_create_batch_ms = 0.0;
    uint64_t max_destroy_batch_count = 0;
    double max_destroy_batch_ms = 0.0;

    // Rank transitions & uploads.
    uint64_t rank_up_swaps = 0;
    uint64_t rank_down_swaps = 0;
    uint64_t evict_full_clears = 0;
    uint64_t evict_cancels = 0;
    uint64_t retained_mip_copies = 0;

    uint64_t staging_chunks_acquired = 0;
    uint64_t staging_bytes_acquired = 0;
    uint64_t staging_backpressure_waits = 0;
    uint64_t skipped_redundant_reqs = 0;
    uint64_t skipped_redundant_bytes = 0;
    uint64_t skipped_dead_reqs = 0;
    uint64_t skipped_dead_detached = 0;
    uint64_t skipped_dead_replaced = 0;
    uint64_t multi_chunk_mips_assembled = 0;
    uint64_t shrunk_cube_uploads = 0;

    uint64_t upload_batches = 0;
    uint64_t heap_detile_batches = 0;
    uint64_t view_detile_batches = 0;
    uint64_t detiled_subresources = 0;
    uint64_t heap_detile_subresources = 0;
    uint64_t detiled_bytes = 0;

    uint64_t publish_calls = 0;
    uint64_t publish_null_unpopulated = 0;
    uint64_t deferred_slot_publishes = 0;
    uint64_t deferred_slot_upgrades = 0;
    uint64_t slot_image_swaps = 0;
    uint64_t slot62_readback_hits = 0;

    // Streamed-texture copy telemetry (recorded at command-list translate time).
    uint64_t copy_cpu_to_streamed = 0;
    uint64_t copy_streamed_to_streamed = 0;
    uint64_t copy_streamed_to_other = 0;
    uint64_t copy_other_to_streamed = 0;
    uint64_t copy_whole_resource = 0;
    uint64_t copy_region = 0;
    uint64_t copy_boxed = 0;
    uint64_t copy_full_mip = 0;
    uint64_t copy_shrunk_desc = 0;
    uint64_t copy_src_mip_present = 0;
    uint64_t copy_src_mip_absent = 0;

    uint64_t fill_to_sampled_count = 0;
    double fill_to_sampled_mean_ms = 0.0;
    double fill_to_sampled_max_ms = 0.0;
};

class StreamedTextureManager final : public host::storage::DirectTextureStagingProvider, public TextureRegistryBackend {
  public:
    explicit StreamedTextureManager(VkDeviceContext& ctx);
    ~StreamedTextureManager() override;

    StreamedTextureManager(const StreamedTextureManager&) = delete;
    StreamedTextureManager& operator=(const StreamedTextureManager&) = delete;

    bool init(std::string& why);
    void shutdown();

    // ---- DirectTextureStagingProvider (DirectStorage I/O & decode threads) ----
    bool can_skip_already_resident(const host::storage::StreamedTextureRequestTag& tag,
                                   uint32_t dest_size) noexcept override;
    host::storage::DirectTextureStagingStatus try_acquire_staging(const host::storage::StreamedTextureRequestTag& tag,
                                                                  uint32_t dest_size,
                                                                  host::storage::DirectStagingLease& out) override;
    void finish_staging(host::storage::DirectStagingLease& lease, bool succeeded) override;
    void flush_pending_uploads() override;

    // ---- TextureRegistryBackend (RAGE streamer hooks) ----
    void on_texture_create(uint64_t texture_ptr, uint32_t generation, const GameStreamLayout& layout,
                           uint64_t initial_backing_gpu_va) noexcept override;
    void on_texture_request(uint64_t texture_ptr, const GameStreamLayout& layout, uint8_t cur_rank, uint8_t target_rank,
                            uint64_t new_backing_gpu_va, bool is_downgrade_read) noexcept override;
    void on_texture_residency(uint64_t texture_ptr, uint64_t old_gpu_va, uint64_t res_gpu_va, uint8_t completed_rank,
                              uint8_t cap_rank) noexcept override;
    void on_texture_evict(uint64_t old_texture_ptr, uint64_t new_texture_ptr, uint8_t cur_rank, uint8_t target_rank,
                          uint8_t post_completed_rank, uint8_t post_cap_rank, uint64_t post_backing_gpu_va,
                          uint32_t expected_generation = UINT32_MAX) noexcept override;
    void on_texture_detach(uint64_t texture_ptr) noexcept override;

    // ---- Slot-70 Publish (Gated Descriptor Slots) ----
    struct PublishedStreamedImage {
        Image* img = nullptr; // retained reference when non-null (caller must `img->release()`)
        std::shared_ptr<const StreamedLayoutMeta> meta; // non-null whenever `live_entry` is true
        D3D12ShaderResourceViewDesc effective_srv{};
        uint64_t entry_generation = 0;
        uint64_t entry_instance_id = 0;
        uint32_t pub_mip_mask = 0;
        uint64_t ready_detile_serial = 0;
        bool live_entry = false; // true for any live streamed entry, even with 0 resident mips (deferred slot binding)
        bool populated = false;
        bool needs_deferred_upgrade = false;
    };
    PublishedStreamedImage resolve_for_publish(uint64_t texture_ptr, const D3D12ShaderResourceViewDesc& srv,
                                               uint32_t min_mip) noexcept;

    // Allocates/returns the stable bindless descriptor heap slot owned by `StreamedEntry` for `(guest_dest_va,
    // full_key)` (in full-resource mip coordinates). When `guest_dest_va != 0` matches an existing tracked slot on
    // this entry (e.g., an in-place mip-rank update of the game's persistent SRV slot), reuses that `heap_index`
    // in place via GPU-ordered fixup so in-flight frames continue sampling the prior valid mip without a 1-frame
    // NULL window. For a never-used (`!recycled`) fresh slot whose image is already detiled on the GPU, writes the
    // descriptor synchronously to ReBAR VRAM before returning.
    uint32_t publish_view_slot(uint64_t texture_ptr, const PublishedStreamedImage& pub, const ViewKey& full_key,
                               uint64_t caller_rip, uint64_t guest_dest_va = 0);

    // Tests only: holds subsequent detile submits behind a caller-controlled timeline semaphore value.
    void set_detile_hold_semaphore_for_test(VkSemaphore sem, uint64_t wait_value) noexcept;
    // Tests only: callback invoked inside flush_pending_uploads() right after off-lock image creation (off mu_).
    void set_after_create_hook_for_test(std::function<void()> hook);
    // Tests only: force fallback per-subresource VkImageView storage detile path instead of descriptor-heap detile.
    void set_force_view_detile_for_test(bool force) noexcept {
        force_view_detile_for_test_.store(force, std::memory_order_release);
    }
    // Tests only: cap effective descriptor-heap detile ring capacity (0 restores full reserved ring capacity) so
    // ring wrap-around & fallback tests can exercise wrap cleanly without uploading 4,096+ subresources.
    void set_heap_ring_capacity_for_test(uint32_t cap);
    bool heap_detile_enabled() const noexcept { return heap_detile_enabled_.load(std::memory_order_acquire); }
    size_t checking_history_count_for_test() const noexcept;

    // Slot-62 readback lookup (`gfxTextureReadback_Copy`).
    Image* find_image_by_backing_va(uint64_t gpu_va, uint64_t bytes, uint32_t& out_resident_mip_mask,
                                    uint64_t& out_base_va) noexcept;

    // Record-time copy lookup (slots 85/86): resolves any streamed backing overlap to its live Image* (retained;
    // lazily allocates an unpopulated full-size image for an unpopulated copy destination without marking it resident).
    Image* lookup_copy_image(uint64_t gpu_va, uint64_t bytes, const D3D12ResourceDesc& guest_desc,
                             uint32_t& out_mip_offset, bool& out_shrunk_desc, uint64_t caller_rip) noexcept;

    struct CopyTranslateResult {
        uint32_t effective_mip_mask = 0;
        uint32_t written_full_mip_mask = 0; // full-resource mip bits written into dst_img (for same-Recording tracking)
        uint32_t written_first_layer = 0;
        uint32_t written_layer_count = 0;
        VkSemaphore wait_semaphore = VK_NULL_HANDLE;
        uint64_t wait_value = 0;
        std::function<void()> on_complete; // run pre-fence on GPU completion of the consumer Recording
    };

    VkSemaphore detile_timeline() const noexcept { return detile_timeline_; }

    // Translate-time copy preparation (`vk_translate_ops.cpp`): records telemetry counters, validates concrete Image*
    // generation & full-resource mip coordinates, returns consumer-queue detile wait + post-GPU completion publisher
    // (never blocks on detile_timeline_ or acquires flush_mu_).
    CopyTranslateResult on_translate_copy(const StreamedCopyOp& op);

    // Reclaims completed detile/copy batches, switches descriptor slots onto completed images, and hands GPU-retired
    // replaced images to ImageReaper. Never acquires `flush_mu_`.
    void reclaim_completed() noexcept;
    // Lock-free hint for `gfx_submit` / `publish_view_slot`: true when any upload, shrink, dirty slot sync, or
    // deferred image retirement is pending reclaim.
    bool has_pending_reclaim() const noexcept { return has_pending_reclaim_.load(std::memory_order_acquire); }

    // Blocks until all submitted uploads and ready rank-down shrinks have finished on the GPU (tests & shutdown).
    void wait_idle() noexcept;

    static D3D12ResourceDesc build_xg_desc(const GameTextureDesc& desc) noexcept {
        return build_streamed_xg_desc(desc);
    }
    static D3D12ResourceDesc build_mip_subset_desc(const StreamedLayoutMeta& meta, uint32_t first_mip) noexcept;
    static bool is_shrunk_4kb_cube(const GameTextureDesc& desc, uint32_t min_mip) noexcept {
        return host::gfx::textures::is_shrunk_4kb_cube(desc, min_mip);
    }

    // Called from Image::~Image() (lock-free) for every streamed-managed Image so live bytes & destroy count stay 1:1.
    void on_image_destroyed(uint64_t memory_bytes, bool direct_dedicated) noexcept;

    StreamedTextureManagerStats stats() const;
    std::string format_stop_summary() const;

  private:
    struct StagingChunk {
        memory::StagingRun run{};
        DetileBuffer standalone{}; // used only for rare >8 MiB single chunks
        uint32_t byte_size = 0;
        void* host_ptr = nullptr;
        VkDeviceAddress bda = 0;
        bool is_standalone = false;
    };

    struct PendingChunk {
        uint64_t entry_generation = 0;
        host::storage::StreamedTextureRequestTag tag{};
        StagingChunk chunk{};
        uint64_t arrived_ns = 0;
    };

    struct StreamedEntry {
        uint64_t texture_ptr = 0;
        uint64_t generation = 0;
        uint64_t instance_id = 0; // strictly monotonic per on_texture_create, even if caller reuses generation
        uint64_t backing_va = 0;
        GameStreamLayout layout{};
        std::shared_ptr<const StreamedLayoutMeta> meta;

        // `img`: currently active GPU-completed right-sized dense image (`[img->first_mip .. meta->mips)`), or null.
        // `pending_img`: latest right-sized dense image currently in flight on `detile_queue_`, or null.
        Image* img = nullptr;
        Image* pending_img = nullptr;

        // Residency bitmasks (bit m = full-resource mip m); mutated strictly under `mu_`.
        // `completed_mip_mask` = mips whose upload/copy batch has completed on `detile_queue_`.
        // `resident_mip_mask`  = `completed_mip_mask` | mips currently in-flight on `detile_queue_`.
        uint32_t completed_mip_mask = 0;
        std::vector<uint32_t> per_slice_completed_mask; // non-empty only when meta->layers > 1
        uint32_t resident_mip_mask = 0;
        std::vector<uint32_t> per_slice_resident_mask; // non-empty only when meta->layers > 1
        uint64_t resident_game_bytes = 0;

        // Pending / in-flight rank-down shrink tracking:
        // - `pending_shrink_min_mip`: queued target not yet submitted (0 = none, 1..mips-1 = partial, >= mips = full).
        // - `inflight_shrink_min_mip`: submitted shrink currently in flight on `detile_queue_` (kept visible to read
        //   admission via `pending_evict_mask()` so overlapping rank-ups are never skipped as already resident).
        // - `swap_epoch` / `latest_upgrade_epoch`: prevents an older completing shrink from stripping fine mips
        //   belonging to a newer overlapping rank-up already submitted behind it.
        // - `evict_epoch`: bumped on every rank-0 eviction even while initial off-lock image creation is in flight.
        uint32_t pending_shrink_min_mip = 0;
        uint32_t inflight_shrink_min_mip = 0;
        // Mips whose pending shrink was cancelled by an overlapping upload in the current flush_pending_uploads()
        // batch; kept masked in pending_evict_mask() until the batch posts its new detile serial so no concurrent
        // publish_view_slot or reclaim retry can expose the finer mips with an older detile wait.
        uint32_t inflight_cancel_evict_mask = 0;
        uint32_t outgoing_shrink_floor_mip =
            0; // kept through shrink reclaim even if an upgrade clears inflight_shrink_min_mip
        uint64_t pending_shrink_consumer_serial = 0;
        uint64_t swap_epoch = 0;
        uint64_t latest_upgrade_epoch = 0;
        uint64_t evict_epoch = 0;
        uint32_t inflight_create_count = 0;
        uint32_t copy_completed_pending_mask = 0; // guest copy mips completed on `pending_img` before swap finishes
        // Actual full-resource mip bits written AFTER an in-flight shrink was accepted (per-slice for multi-layer),
        // so completing that shrink retains `keep_mip_mask | post_shrink_written` without leaking pre-shrink finer
        // bits.
        uint32_t post_shrink_written_mask = 0;
        std::vector<uint32_t> post_shrink_per_slice_written_mask;

        // Upload synchronization & telemetry (`detile_timeline_` serial).
        uint64_t upload_ready_serial = 0;
        uint64_t completed_detile_serial = 0;
        uint64_t last_upload_finished_ns = 0;
        bool waiting_first_publish_sample = false;

        // Rare multi-chunk partial staging pieces (CPU-owned bytes, zero GPU staging pool pins across flushes).
        std::vector<PartialSpan> partial_spans;

        // Bindless descriptor-heap slots owned by this StreamedEntry for its whole lifetime. Rewritten in place via
        // GPU-ordered fixup CBs when `img` is replaced on rank-up or rank-down, and released on `on_texture_detach`.
        struct TrackedViewSlot {
            uint32_t heap_index = 0;
            uint64_t alloc_gen = 0;  // DescriptorHeapStore allocation generation captured at add_image
            uint64_t update_seq = 0; // monotonic sequence per slot allocation
            uint64_t guest_dest_va = 0;
            std::shared_ptr<const ViewKey> full_key;
            std::shared_ptr<const ViewKey> bound_full_key;
            uint32_t target_mip_mask = 0;
            Image* bound_img = nullptr; // OWNING ref (+1) of last accepted bound target image until replaced/detached
            uint32_t bound_completed_mask = 0;
            bool pending_upgrade = false;
        };
        std::vector<TrackedViewSlot> tracked_slots;

        Image* latest_image() const noexcept { return pending_img ? pending_img : img; }
        uint32_t pending_evict_mask() const noexcept;
        struct EffectiveBinding {
            Image* img = nullptr;
            uint32_t mask = 0;
            uint64_t wait_serial = 0;
        };
        EffectiveBinding effective_binding() const noexcept;
    };

    // `--checking`-only 8-entry per-texture event ring (zero storage & zero writes when `--checking` is off).
    struct CheckingHistory {
        struct RecentEvent {
            const char* tag = nullptr;
            uint32_t a = 0;
            uint32_t b = 0;
            uint64_t frame = 0;
        };
        static constexpr size_t kCap = 8;
        RecentEvent events[kCap]{};
        uint8_t head = 0;
        uint8_t count = 0;
    };

    struct CompletedUploadItem {
        uint64_t texture_ptr = 0;
        uint64_t entry_generation = 0;
        uint32_t written_mip_mask = 0;
        uint32_t first_layer = 0;
        uint32_t layer_count = 1;
    };

    struct CompletedImageSwap {
        uint64_t texture_ptr = 0;
        uint64_t entry_generation = 0;
        Image* new_img = nullptr; // owns 1 ref transferred to `e.img` (or released if entry died)
        uint32_t keep_mip_mask = ~0u;
        uint64_t swap_epoch = 0;
        bool is_shrink = false;
    };

    struct PendingSlotSync {
        uint64_t texture_ptr = 0;
        uint64_t entry_generation = 0;
        uint32_t heap_index = 0;
        uint64_t alloc_gen = 0;
        Image* target_img = nullptr; // retained temporary ref (released in finish_reclaim_unlocked)
        std::shared_ptr<const ViewKey> full_key;
        uint32_t full_mips = 0;
        uint32_t completed_mask = 0;
        uint64_t wait_detile_serial = 0;
        bool is_null = false;
        bool count_as_swap = false;
        bool expect_upgrade = false;
    };

    struct NewlyRetiredImage {
        Image* img = nullptr; // owns 1 ref
        uint64_t detile_serial = 0;
    };

    struct DeferredRetireImage {
        Image* img = nullptr; // owns 1 ref until passed to ImageReaper / deleted
        uint64_t retire_consumer_serial = 0;
        uint64_t retire_detile_serial = 0;
    };

    struct InFlightUploadBatch {
        uint64_t signal_serial = 0;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t heap_slot_slice_id = 0;
        std::vector<StagingChunk> staging_chunks;
        std::vector<DetileBuffer> detile_buffers;
        std::vector<Image*> retained_images;
        std::vector<CompletedImageSwap> image_swaps;
        std::vector<CompletedUploadItem> completed_items;
    };

    enum class ReadDecision : uint8_t {
        Proceed = 0,
        SkipAlreadyResident = 1,
        SkipDeadDetached = 2,
        SkipDeadReplaced = 3,
        Unregistered = 4,
    };

    bool checking_history_enabled() const noexcept;
    void record_entry_event_locked(StreamedEntry& e, const char* tag, uint32_t a, uint32_t b) noexcept;
    std::string format_entry_history_locked(uint64_t texture_ptr) const;
    bool schedule_shrink_locked(StreamedEntry& e, uint8_t keep_rank, uint64_t consumer_serial) noexcept;
    void trim_resident_for_shrink_locked(StreamedEntry& e, uint32_t keep_mip_mask) noexcept;
    void set_entry_resident_mask_locked(StreamedEntry& e, uint32_t new_mask) noexcept;
    void note_image_created_locked(Image* img) noexcept;
    void wait_for_detile_serial(uint64_t serial) noexcept;
    static uint32_t finest_completed_mip_in_range(uint32_t first_mip, uint32_t end_mip,
                                                  uint32_t completed_mask) noexcept;
    static uint64_t compute_resident_xg_bytes(const XgLayoutSpans& spans, uint32_t mip_mask) noexcept;
    static bool adapt_view_key_for_image(const ViewKey& full_key, const Image& img, uint32_t full_mips,
                                         uint32_t completed_mask, ViewKey& out_key) noexcept;
    static void sync_auditor_slot_commit_locked(const StreamedEntry& e, uint32_t heap_index, Image* old_img,
                                                Image* new_img) noexcept;
    static void clear_auditor_detached_slot_locked(uint32_t heap_index, Image* old_img) noexcept;

    Image* create_right_sized_image_unlocked(uint64_t texture_ptr, const StreamedLayoutMeta& meta, uint64_t backing_va,
                                             uint32_t first_mip, uint64_t caller_rip);
    std::shared_ptr<const StreamedLayoutMeta> get_or_build_layout_meta(const GameTextureDesc& desc);
    ReadDecision classify_read_locked(const host::storage::StreamedTextureRequestTag& tag, uint32_t dest_size,
                                      uint64_t& out_entry_gen) noexcept;
    bool alloc_staging_backing_unlocked(size_t byte_size, StagingChunk& out);
    void release_staging_chunk_locked(const StagingChunk& c, std::vector<DetileBuffer>& out_recycle_bufs);

    static constexpr uint32_t kStreamedHeapRingSlots = 4096;
    bool ensure_heap_detile_ready_under_flush();
    bool acquire_heap_ring_slots(uint32_t count, uint32_t& out_first_slot, uint64_t& out_slice_id);
    void commit_heap_ring_slice(uint64_t slice_id, uint64_t detile_serial) noexcept;
    void release_heap_ring_slice(uint64_t slice_id, uint64_t hw_detile) noexcept;

    uint64_t poll_detile_timeline_locked() noexcept;
    VkCommandBuffer acquire_detile_cb_under_flush(uint64_t caller_rip);
    void submit_detile_cb_locked(VkCommandBuffer cmd, uint64_t s_detile, uint64_t heap_slot_slice_id,
                                 std::vector<VkSemaphoreSubmitInfo>&& extra_waits,
                                 std::vector<StagingChunk>&& staging_chunks, std::vector<DetileBuffer>&& detile_buffers,
                                 std::vector<Image*>&& retained_images, std::vector<CompletedImageSwap>&& image_swaps,
                                 std::vector<CompletedUploadItem>&& completed_items);
    void enqueue_slot_syncs_for_entry_locked(StreamedEntry& e, std::vector<PendingSlotSync>& out_slot_syncs,
                                             bool count_as_swap);
    void complete_guest_copy_write(Image* dst_img, uint64_t dst_texture_ptr, uint64_t entry_generation,
                                   uint32_t eff_mask, uint32_t first_layer, uint32_t layer_count) noexcept;
    void reclaim_completed_locked(uint64_t hw_detile, uint64_t hw_consumer, std::vector<Image*>& out_retire_releases,
                                  std::vector<Image*>& out_release_refs, std::vector<DetileBuffer>& out_recycle_bufs,
                                  std::vector<PendingSlotSync>& out_slot_syncs,
                                  std::vector<NewlyRetiredImage>& out_newly_retired, bool& out_freed_staging,
                                  bool& out_wake_shrink);
    void finish_reclaim_unlocked(std::vector<Image*>& retire_releases, std::vector<Image*>& release_refs,
                                 std::vector<DetileBuffer>& recycle_bufs, std::vector<PendingSlotSync>& slot_syncs,
                                 std::vector<NewlyRetiredImage>& newly_retired, bool freed_staging,
                                 bool wake_shrink) noexcept;
    void release_retired_batch_unlocked(std::vector<Image*>& retire_releases) noexcept;
    void wake_shrink_worker() noexcept;
    void shrink_worker_loop();

    void update_pending_reclaim_locked() noexcept {
        has_pending_reclaim_.store(!inflight_uploads_.empty() || !pending_shrink_ptrs_.empty() ||
                                       !dirty_slot_sync_ptrs_.empty() || !deferred_retire_images_.empty() ||
                                       !pending_upgrade_ptrs_.empty(),
                                   std::memory_order_release);
    }

    static uint64_t monotonic_ns() noexcept;

    void on_texture_detach_if_gen(uint64_t texture_ptr, uint32_t expected_generation) noexcept;

    VkDeviceContext& ctx_;

    bool initialized_ = false;
    uint64_t init_ns_ = 0;

    VkQueue detile_queue_ = VK_NULL_HANDLE;
    uint32_t detile_family_ = UINT32_MAX;
    VkCommandPool detile_cmd_pool_ = VK_NULL_HANDLE;
    VkSemaphore detile_timeline_ = VK_NULL_HANDLE; // signalled exclusively on detile_queue_

    // Background shrink trigger: wakes only when ready partial rank-downs need GPU copy+swap during quiet I/O windows.
    std::mutex shrink_mu_;
    std::condition_variable shrink_cv_;
    std::thread shrink_thread_;
    uint32_t shrink_pid_ = 0;
    bool shrink_stop_ = false;
    bool shrink_wakeup_ = false;

    // Lock order: `flush_mu_` -> `mu_` (never acquire `flush_mu_` while holding `mu_`).
    // `reclaim_completed()` NEVER acquires `flush_mu_`.
    mutable std::mutex flush_mu_;
    mutable std::mutex mu_;
    std::condition_variable staging_cv_;
    std::condition_variable reclaim_finish_cv_;
    uint32_t active_reclaim_finishes_ = 0; // under mu_: in-flight finish_reclaim_unlocked with slot_syncs/newly_retired
    uint32_t inflight_recording_shrinks_ = 0; // under mu_: accepted shrinks off mu_ between Section 2.5 and Section 3
    std::mutex meta_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<const StreamedLayoutMeta>> layout_meta_cache_;

    uint64_t next_fallback_gen_ = 1;
    uint64_t next_entry_instance_id_ = 1;
    std::unordered_map<uint64_t, std::unique_ptr<StreamedEntry>> live_;
    std::unordered_set<uint64_t> pending_upgrade_ptrs_;
    std::unordered_set<uint64_t> pending_shrink_ptrs_;
    std::unordered_set<uint64_t> dirty_slot_sync_ptrs_;
    std::unordered_map<uint64_t, CheckingHistory> checking_history_; // populated only under --checking

    // Staging token table + FIFO arrival-order ticket queue for DirectStorage decodes.
    struct ActiveStaging {
        host::storage::StreamedTextureRequestTag tag{};
        uint64_t entry_generation = 0;
        StagingChunk chunk{};
    };
    uint64_t next_staging_token_ = 1;
    uint64_t staging_next_ticket_ = 1;
    uint64_t staging_serving_ticket_ = 1;
    std::unordered_map<uint64_t, ActiveStaging> active_staging_;
    std::vector<PendingChunk> pending_chunks_;

    // Timeline & in-flight GPU work.
    uint64_t next_detile_serial_ = 0;
    uint64_t last_hw_detile_serial_ = 0;
    std::atomic<uint64_t> last_hw_detile_atomic_{0};
    VkSemaphore test_detile_hold_sem_ = VK_NULL_HANDLE;
    uint64_t test_detile_hold_val_ = 0;
    std::function<void()> test_after_create_hook_;

    // GPU-staged zero-VkImageView descriptor-heap detile ring (retired strictly on `detile_timeline_`).
    // `heap_ring_mu_` is a strictly leaf mutex (never nests with `mu_` or `flush_mu_`).
    bool heap_detile_init_attempted_ = false;
    std::atomic<bool> heap_detile_enabled_{false};
    std::atomic<bool> force_view_detile_for_test_{false};
    uint32_t heap_ring_base_ = 0;
    uint32_t heap_ring_reserved_ = 0;
    mutable std::mutex heap_ring_mu_;
    LinearRingArena streamed_heap_ring_;

    std::deque<InFlightUploadBatch> inflight_uploads_;
    std::vector<DeferredRetireImage> deferred_retire_images_;
    std::vector<VkCommandBuffer> free_detile_cmds_;
    std::atomic<bool> has_pending_reclaim_{false};

    StreamedTextureManagerStats stats_{};
    double fill_to_sampled_sum_ms_ = 0.0;
    std::atomic<uint64_t> stat_publish_calls_{0};
    std::atomic<uint64_t> stat_publish_null_{0};
    std::atomic<uint64_t> stat_slot62_hits_{0};
    std::atomic<uint64_t> stat_images_destroyed_{0};
    std::atomic<int64_t> stat_live_image_vram_bytes_{0};
    std::atomic<uint64_t> stat_peak_image_vram_bytes_{0};
    std::atomic<uint64_t> stat_direct_ded_frees_{0};
    std::atomic<int64_t> stat_direct_ded_bytes_{0};
};

} // namespace host::gfx::textures
