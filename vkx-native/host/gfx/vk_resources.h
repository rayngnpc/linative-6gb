#pragma once

// Host Vulkan resource wrappers with deferred destruction: HostObject, Image, ImageView,
// Sampler, NativeBufferView, QueryPool, RetileReadback, and StableTable.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/gpu_detile.h"
#include "gfx/interval_index.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/native_binding_abi.h"
#include "gfx/rt_pool_plan.h"
#include "gfx/xg_layout.h"
#include "os/thread_safety.h"

namespace host::gfx {

// ---------------------------------------------------------------- host objects with deferred destruction
// Every Vulkan object the game's interfaces stand for is a HostObject. The game's COM object holds one reference;
// a closed recording holds one for each object its commands use, until that recording is re-recorded or destroyed,
// which happens only after its last submission has completed. So a Release() after Close (allowed on the console,
// where command buffers hold only addresses) never frees what queued GPU work still uses.
// Writes this thread has made to reference counts that other threads share (one cache line per object): counted so
// a test can show the Close path writes shared lines per object it references, never per record.
inline thread_local uint64_t g_shared_object_writes = 0;

class HostObject {
  public:
    static constexpr uint32_t kLiveMagic = 0x484F5354u; // "HOST"
    static constexpr uint32_t kDeadMagic = 0xDEAD484Fu;

    HostObject() = default;
    HostObject(const HostObject&) = delete;
    HostObject& operator=(const HostObject&) = delete;

    bool is_live_magic() const noexcept { return magic_.load(std::memory_order_acquire) == kLiveMagic; }

    void retain() noexcept {
        if (__builtin_expect(magic_.load(std::memory_order_acquire) != kLiveMagic, 0))
            stop_loudly("HostObject::retain() on destroyed or corrupted object", 0);
        ++g_shared_object_writes;
        const uint32_t prev = refs_.fetch_add(1, std::memory_order_relaxed);
        if (__builtin_expect(prev == 0, 0))
            stop_loudly("HostObject::retain() after refcount reached zero", 0);
    }
    // A reference only if one is still held somewhere (false once the count reached zero).
    bool try_retain() noexcept {
        if (__builtin_expect(magic_.load(std::memory_order_acquire) != kLiveMagic, 0))
            stop_loudly("HostObject::try_retain() on destroyed or corrupted object", 0);
        uint32_t n = refs_.load(std::memory_order_relaxed);
        while (n != 0)
            if (refs_.compare_exchange_weak(n, n + 1, std::memory_order_acq_rel))
                return true;
        return false;
    }
    void release() noexcept {
        if (__builtin_expect(magic_.load(std::memory_order_acquire) != kLiveMagic, 0))
            stop_loudly("HostObject::release() on destroyed or corrupted object", 0);
        ++g_shared_object_writes;
        const uint32_t prev = refs_.fetch_sub(1, std::memory_order_acq_rel);
        if (__builtin_expect(prev == 0, 0))
            stop_loudly("HostObject::release() refcount underflow (double-release)", 0);
        if (prev == 1)
            last_release();
    }
    // Decrements the refcount without calling `last_release()`; returns true if the caller released the final
    // reference and must retire the object (used to batch `NativeBufferView` retirements under one mutex lock).
    bool release_ref_only() noexcept {
        if (__builtin_expect(magic_.load(std::memory_order_acquire) != kLiveMagic, 0))
            stop_loudly("HostObject::release_ref_only() on destroyed or corrupted object", 0);
        ++g_shared_object_writes;
        const uint32_t prev = refs_.fetch_sub(1, std::memory_order_acq_rel);
        if (__builtin_expect(prev == 0, 0))
            stop_loudly("HostObject::release_ref_only() refcount underflow (double-release)", 0);
        return prev == 1;
    }
    uint32_t ref_count() const noexcept { return refs_.load(std::memory_order_relaxed); }

  protected:
    virtual ~HostObject() {
        if (__builtin_expect(magic_.exchange(kDeadMagic, std::memory_order_acq_rel) != kLiveMagic, 0))
            stop_loudly("HostObject::~HostObject() double-destroy or corrupted object", 0);
    }
    // What happens when the last reference goes (an image defers its destruction past pending GPU work).
    virtual void last_release() noexcept { delete this; }

  private:
    std::atomic<uint32_t> refs_{1};
    std::atomic<uint32_t> magic_{kLiveMagic};
};

struct RtAccessSlot;

class VkDeviceContext;

struct ImageView;
int64_t live_image_count() noexcept; // tests: images not yet destroyed

// Ref-counted non-sparse VkDeviceMemory allocation shared by host-planned RT-pool images/buffers
// or a non-sparse placed-alias shadow triple. Destroyed only after every bound VkImage and
// RtPooledBuffer has already been destroyed post-GPU-completion.
struct RtPoolBacking {
    VkDeviceContext* ctx = nullptr;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t bytes = 0;
    uint32_t memory_type = UINT32_MAX;
    uint64_t buffer_image_granularity = 1;
    bool is_placed_alias_group = false;

    RtPoolBacking(VkDeviceContext* c, VkDeviceMemory mem, uint64_t sz, uint32_t mt, uint64_t gran,
                  bool placed_alias = false) noexcept
        : ctx(c), memory(mem), bytes(sz), memory_type(mt), buffer_image_granularity(gran),
          is_placed_alias_group(placed_alias) {}
    RtPoolBacking(const RtPoolBacking&) = delete;
    RtPoolBacking& operator=(const RtPoolBacking&) = delete;
    ~RtPoolBacking();

    void add_member(Image* img);
    void remove_member(Image* img) noexcept;
    template <typename Fn> void for_each_overlapping_member(const Image* target, Fn&& fn) const;
    template <typename Fn>
    void for_each_overlapping_range_member(uint64_t off, uint64_t size, bool linear_writer, const Image* skip,
                                           Fn&& fn) const {
        if (!size)
            return;
        uint64_t end = off + size;
        // For a buffer, a precise image span overlaps iff it touches a page of the rounded buffer span.
        if (linear_writer) {
            end = rt_plan_align_up(end, buffer_image_granularity);
            off = rt_plan_align_down(off, buffer_image_granularity);
        }
        host::os::CheckedLockGuard lock(members_mutex_);
        members_.query_overlap(off, end, [&](Image* member) {
            if (member != skip)
                fn(member);
        });
    }

  private:
    mutable host::os::CheckedMutex members_mutex_;
    IntervalIndex<Image*> members_ HOST_GUARDED_BY(members_mutex_);
};

// Non-sparse VkBuffer bound into a host-planned RT-pool RtPoolBacking (or dedicated allocation) and
// registered with GpuMemory::register_external_buffers. Retired after GPU completion before destruction.
class RtPooledBuffer final : public HostObject {
  public:
    VkDeviceContext* ctx = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory dedicated_memory = VK_NULL_HANDLE;
    uint64_t dedicated_bytes = 0;
    uint64_t device_address = 0;
    uint64_t guest_va = 0;
    uint64_t bytes = 0;
    uint64_t memory_offset = 0;
    uint32_t first_phase = 0;
    uint32_t last_phase = 0;
    bool has_lifetime = false;
    std::shared_ptr<RtPoolBacking> backing;

    explicit RtPooledBuffer(VkDeviceContext* c) noexcept : ctx(c) {}

  private:
    friend class VkDeviceContext;
    ~RtPooledBuffer() override;
    void last_release() noexcept override;
};

// A texture, render target or depth buffer. All game images live in VK_IMAGE_LAYOUT_GENERAL
// (VK_KHR_unified_image_layouts on this driver): layouts are the translator's, never the game's.
class Image final : public HostObject {
  public:
    VkDeviceContext* ctx = nullptr;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t memory_offset = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageType type = VK_IMAGE_TYPE_2D;
    VkImageUsageFlags usage = 0;
    uint64_t memory_bytes = 0;   // dedicated allocation, slab suballocation, or RT-pool aliased size
    void* memory_slab = nullptr; // non-null when suballocated from the card owner's image heap (its block)
    uint64_t memory_block_id = 0;
    uint64_t memory_block_capacity = 0;
    memory::MemClass memory_class = memory::MemClass::Texture;
    CensusAllocKind memory_alloc_kind = CensusAllocKind::Unknown;
    // Lock-free deduplication state for opt-in placed VRAM census (unused when GFX_LOG_PLACED_CENSUS is unset).
    std::atomic<uint32_t> census_exposure_bits{0};
    std::atomic<uint32_t> census_min_mip{UINT32_MAX};
    // Set at image creation. A descriptor publication or retile touching the other family must honour this.
    bool graphics_only = false;
    void check_heap_access() const;
    // Host-planned non-sparse pool backing (either an RT-pool memory-type group or a placed-alias shadow group).
    std::shared_ptr<RtPoolBacking> rt_pool_backing;
    bool rt_pool_planned = false;         // bound by the host RT-pool planner or placed-alias group (non-sparse)
    bool rt_pool_shared_memory = false;   // true iff lifetimes/aliasing share this memory -> VK_IMAGE_CREATE_ALIAS_BIT
    bool rt_pool_is_placed_alias = false; // true for slot-2 placed-alias shadow groups
    bool rt_pool_dedicated_subres_dsv = false; // Scaleform CreateDepthMapping (0x1457c10c0) unequal-size dedicated DSV
    RtAccessSlot* rt_access_slot = nullptr; // stable lock-free slot in RtRegistry when tracked (nullptr if untracked)
    bool deferred_bytes_counted = false; // counted in VkDeviceContext::deferred_image_bytes_ while awaiting GPU retire
    // A depth-stencil the game created with unordered access (flags 6). Every depth-copy/upscale/downsample shader is
    // lowered natively; only tiled lighting (#24560 CS_GenerateMaterialMasks and #24561 CS_MaterialTilesInitial)
    // writes a DXGI 118 (D16_UNORM_S8_UINT) target through storage views. Those views point at one-way colour twins
    // (R16_UNORM for depth, R8_UINT for stencil) flushed one way (colour -> depth/stencil) before graphics/reads
    // (vk_translate_ops_twins.cpp); any other shader binding a depth UAV stops loudly.
    bool depth_with_storage = false;
    Image* storage_twin = nullptr;     // depth plane colour twin (R16_UNORM); owned; under views_mutex
    Image* stencil_twin = nullptr;     // stencil plane colour twin (R8_UINT); owned; under views_mutex
    Image* twin_of = nullptr;          // the twin's depth image (not retained: the depth image owns the twin)
    VkImageAspectFlags twin_plane = 0; // a twin: the plane of `twin_of` it stands for
    bool twin_converts = false;        // D16_UNORM_S8_UINT held as D24_UNORM_S8_UINT: one-way convert draw into depth
    bool twin_depth_seeded = false; // submit-thread state: true after #24560 seeds depth twin until direct depth write
    VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t dxgi_format = 0;
    uint32_t width = 1, height = 1, depth = 1;
    uint32_t mips = 1, layers = 1, samples = 1;
    uint64_t guest_va = 0; // game GPU address of its backing (0 for host-owned memory)
    uint64_t guest_bytes = 0;
    uint64_t created_unmap_seq = 0; // GpuMemory::unmap_seq() when this address view was created/confirmed live
    uint64_t created_map_gen = 0;   // GpuMemory region mapping generation when this address view was created/confirmed
    uint64_t created_free_seq = 0;  // the last guest free event drained before this address image was created
    // Checking-mode alias region descriptor (address-overlap content validity is deleted from production; the debug
    // verifier stores per-image state out-of-line on VkDeviceContext only when checking_mode() is enabled).
    struct AliasRegion {
        uint16_t base_mip = 0;
        uint16_t mip_count = 0; // 0 = all mips
        uint16_t base_layer = 0;
        uint16_t layer_count = 0;                // 0 = all layers
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0; // x1 == 0 && y1 == 0 => full mip extent
        uint8_t aspects = 0;                     // 0 = all image aspects; else VkImageAspectFlags subset (F4)
    };
    struct AliasNote {
        const char* what = nullptr;
        uint8_t kind = 0; // 1=Write, 2=Init, 3=Read, 4=Discard, 5=Registered
        uint16_t base_mip = 0, mip_count = 0, base_layer = 0, layer_count = 0;
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    };
    static constexpr uint32_t kAliasRecentCap = 4;
    std::atomic<bool> aliased{false};
    uint64_t image_id = 0; // stable per-Image monotonic identity
    bool exclusive_streamed_noted = false;
    std::atomic<bool> newly_created_unpublished{false};
    // P1-04: True once this image has ever been submitted/published to any GPU queue (initial layout transition,
    // first detile, descriptor rebind, recording first_use, or present). Combined with `newly_created_unpublished`
    // and `has_aliased_backing()` to distinguish brand-new exclusive init/first-detile batches from visible mutations.
    std::atomic<bool> published_to_gpu{false};
    std::atomic<bool> contents_from_guest{false}; // a texture over game memory: pixels come from the game's tiled bytes
    bool direct_detile = false; // prepared with GpuDetiler storage usage/flags for direct compute detile
    bool streamed_managed =
        false; // owned by StreamedTextureManager (layout & lifetime managed directly, never re-detiled)
    uint64_t streamed_texture_ptr = 0;               // stable guest grcTexture* when streamed_managed is true
    std::atomic<uint64_t> streamed_detile_serial{0}; // highest detile_timeline_ serial that wrote/init'd this Image
    std::atomic<uint64_t> streamed_detile_read_serial{
        0};                              // highest detile_timeline_ serial that read this Image (copy src)
    uint64_t streamed_guest_serial[5]{}; // per-queue highest guest submit serial (under streamed_image_order_mutex_)
    uint32_t streamed_resident_mip_mask =
        0; // full-resource mip bits populated on THIS concrete Image generation (under StreamedTextureManager::mu_)
    std::vector<uint32_t> streamed_slice_mip_mask; // non-empty only for multi-layer streamed Images (under mu_)
    bool has_aliased_backing() const noexcept {
        return rt_pool_shared_memory || aliased.load(std::memory_order_acquire);
    }
    std::atomic<uint32_t> placed_owner{0}; // count of live placed XsResources (slot 133) owning this image
    D3D12ResourceDesc xg_desc{};           // its description, with the console layout (for detiling)
    XgLayoutSpans xg_spans{}; // precomputed subresource byte spans from xg_desc (T3: zero alloc on hot paths)
    // A streamed texture with only its small mips in memory is viewed by its whole description at the address where
    // the whole layout would begin; the console's layout puts the small mips first, and the bytes where the larger
    // mips would be are not the texture's (they belong to its neighbours, or lie past the end of the memory).
    // guest_va and guest_bytes are those bytes; guest_layout_offset is how far into the layout they begin; the image
    // is made of the mips from first_mip on only (its mip 0 is the description's mip first_mip), so width, height,
    // depth and mips are those of that sub-chain while xg_desc stays the whole texture's.
    uint64_t guest_layout_offset = 0;
    uint32_t first_mip = 0;
    D3D12ResourceDesc placed_desc{};       // actual slot-133 placement description (even if adopted from slot 70)
    bool has_placed_clear_value = false;   // whether slot 133 supplied an optimized clear value
    D3D12ClearValue placed_clear_value{};  // semantic optimized clear value for D3D12 inheritance matching
    bool placed_rt_pool_requested = false; // requested RT-pool placement class (distinct from actual rt_alias_pool)
    // Set when guest-backed texels must be uploaded/detiled before next GPU use (initial detile, H1/H2 texture commit
    // hooks, MapTiles remap/invalidation, or CPU Unmap). Synchronized with `dirty_mip_mask`, `last_stale_seq`, and
    // `VkDeviceContext::stale_` under `VkDeviceContext::stale_mutex_`.
    std::atomic<bool> stale{false};
    enum class DetileCause : uint8_t { Unknown = 0, Initial = 1, InPlace = 2, Redetile = 3 };
    std::atomic<uint8_t> detile_cause{0};
    std::atomic<uint32_t> dirty_mip_mask{0};  // full-desc mip bits needing detile (synchronized under `stale_mutex_`)
    std::atomic<uint64_t> last_stale_seq{0};  // direct-upload sequence stamped when marked stale (orders vs uploads)
    std::atomic<uint64_t> stale_marked_ns{0}; // CLOCK_MONOTONIC ns when stale transitioned false -> true
    std::atomic<bool> freed_by_guest{false};  // observed under guest release_subpages / mip_residency old_va
    std::atomic<bool> detiled_once{false};    // true once GPU-detiled at least once
    enum class EvictionSource : uint8_t {
        None = 0,
        Unmap = 1,
        OverlapReplaced = 2,
        FreeMipBlock = 3,
        ReleaseSubpages = 4,
        PlacedDetach = 5,
        InPlace = 6,
        Count = 7,
    };
    static const char* eviction_source_name(EvictionSource s) noexcept {
        switch (s) {
        case EvictionSource::None:
            return "None";
        case EvictionSource::Unmap:
            return "Unmap";
        case EvictionSource::OverlapReplaced:
            return "OverlapReplaced";
        case EvictionSource::FreeMipBlock:
            return "FreeMipBlock";
        case EvictionSource::ReleaseSubpages:
            return "ReleaseSubpages";
        case EvictionSource::PlacedDetach:
            return "PlacedDetach";
        case EvictionSource::InPlace:
            return "InPlace";
        case EvictionSource::Count:
            break;
        }
        return "?";
    }
    std::atomic<uint8_t> eviction_source{0}; // Image::EvictionSource set when evicted from address_textures
    enum class OverlapEvictKind : uint8_t { None = 0, SameVaReusedPool = 1, RangeSweep = 2 };
    std::atomic<uint8_t> overlap_evict_kind{0}; // OverlapEvictKind when evicted with EvictionSource::OverlapReplaced
    uint64_t evicted_by_va = 0;                 // diagnostic: evictor VA for OverlapReplaced stale-release logs
    uint64_t evicted_by_bytes = 0;              // diagnostic: evictor byte span for OverlapReplaced stale-release logs
    // Phase-1/2 verification (§5.1): ensures --checking first-GPU-use guest-byte hash runs at most once per image.
    std::atomic<uint8_t> commit_first_use_checked{0};
    // Submit side sets true once the image has left VK_IMAGE_LAYOUT_UNDEFINED (read by Map readback after draining).
    std::atomic<bool> initialized{false};
    // A card-written texture the game has mapped to read: the device keeps the bytes it last read back for it.
    std::atomic<bool> cpu_read{false};
    // Placed pure CPU-readback staging texture (kCpuReads without kCpuWrites, desc.flags == 0): never holds initial
    // guest pixels and, when backed by Pool-0 HostHeap, copies straight to its HostHeap VkBuffer.
    bool cpu_readback_staging = false;
    // Backing guest_va lives in Pool-0 HostHeap (WB DDR5 VkBuffer directly CPU-accessible at guest_va).
    bool host_heap_backed = false;
    // Registered via register_direct_cpu_read over HostHeap: Map returns guest_va directly without a shadow vector.
    std::atomic<bool> direct_host_heap_read{false};
    std::atomic<bool> direct_host_heap_published{false};
    // Monotonic CPU-write publication generation for direct-VA HostHeap textures: `cpu_write_gen` increments on CPU
    // write Unmap; `cpu_upload_done_gen` advances only after fixup (`refresh_guest_image_locked`) captures HostHeap
    // bytes into the staging upload, protecting `va` from older async and synchronous GPU readbacks across the window.
    std::atomic<uint64_t> cpu_write_gen{0};
    std::atomic<uint64_t> cpu_upload_done_gen{0};
    enum class CpuReadForgetReason : uint8_t { None = 0, UnmapHanded = 1, UnmapGuest = 2, Release = 3, Other = 4 };
    std::atomic<uint8_t> last_cpu_read_forget{0};
    uint64_t detile_serial = 0; // submit side: the submission of its last GPU detile (vk_detile.cpp)
    uint64_t init_mark_gen = 0; // submit side: O(1) dedup generation for scratch_init_ / init_barriers
    // Submit-side start-of-lifetime hand-off state for host-planned shared RT-pool images:
    //   - `rt_pool_needs_handoff`: set when an overlapping pooled image peer is submitted, forcing
    //     UNDEFINED -> GENERAL + peer-queue wait before this image's next use.
    //   - `rt_pool_handoff_frame`: execute-time game frame of this image's last start-of-lifetime hand-off,
    //     ensuring a fresh UNDEFINED -> GENERAL at the start of each frame's lifetime when overlapping buffer peers.
    //   - `rt_pool_overlaps_buffer`: true iff an RtPooledBuffer overlaps this image's granularity-aligned backing span.
    //   - `rt_pool_peer_img_phases` / `rt_pool_peer_buf_phases`: exact 256-phase lifetime bitmasks of overlapping
    //     image peers (including self) and buffer peers on `rt_pool_backing`; bounded flags stay false (conservative
    //     fallback) if any peer lacks a valid lifetime or exceeds phase 255.
    //   - `last_handoff_q_serial` / `last_direct_use_q_serial`: submit-worker-only per-queue frontiers for exact
    //     cross-queue ordering of direct uses and already-initialized RT-pool handoffs without stalling unrelated work.
    bool rt_pool_needs_handoff = false;
    bool rt_pool_overlaps_buffer = false;
    bool rt_pool_peer_img_phases_bounded = false;
    bool rt_pool_peer_buf_phases_bounded = false;
    uint64_t rt_pool_handoff_frame = UINT64_MAX;
    uint64_t rt_pool_peer_img_phases[4]{};
    uint64_t rt_pool_peer_buf_phases[4]{};
    // perf-frametime gate 56 (GFX_RT_POOL_NO_SHARE + GFX_WAIT_AB): the alias metadata the sharing plan would have given
    // this image, read by the hand-off rule in A/B phase A only (memory is bound from the no-share plan in both phases)
    bool rt_legacy_valid = false, rt_legacy_overlaps_buffer = false, rt_legacy_img_bounded = true, rt_legacy_buf_bounded = true;
    uint64_t rt_legacy_img_phases[4]{};
    uint64_t rt_legacy_buf_phases[4]{};
    static constexpr uint32_t kWriterMaxQueues = 5;
    uint64_t last_handoff_q_serial[kWriterMaxQueues]{};
    uint64_t last_direct_use_q_serial[kWriterMaxQueues]{};
    // Stage 3G-3: Per-image GPU writer-frontier tracking for narrow first-Map synchronization.
    // `last_writer_ticket` tracks submit-queue FIFO sequence numbers (`submit_seq_enqueued_`);
    // `writer_submit_active` closes the window between popping `stale_`/`pending_init_` and publishing
    // `last_writer_q_serial[q]`; `last_writer_q_serial[q]` records the highest submitted `vk_serial` on
    // queue `q` that wrote, initialized, cleared, copied to, rendered to, or detiled this image.
    std::atomic<uint64_t> last_writer_ticket{0};
    std::atomic<uint32_t> writer_submit_active{0};
    std::atomic<uint64_t> last_writer_q_serial[kWriterMaxQueues]{};

    static void set_phase_range_bits(uint64_t (&mask)[4], uint32_t first, uint32_t last) noexcept {
        if (first > last || first >= 256u)
            return;
        const uint32_t hi = last < 256u ? last : 255u;
        for (uint32_t p = first; p <= hi; ++p)
            mask[p >> 6] |= 1ull << (p & 63u);
    }
    static bool phase_masks_overlap(const uint64_t (&a)[4], const uint64_t (&b)[4]) noexcept {
        return ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3])) != 0ull;
    }

    static void atomic_max_u64(std::atomic<uint64_t>& dst, uint64_t val) noexcept {
        uint64_t cur = dst.load(std::memory_order_relaxed);
        while (val > cur &&
               !dst.compare_exchange_weak(cur, val, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }
    }
    void note_writer_ticket(uint64_t seq) noexcept {
        if (seq)
            atomic_max_u64(last_writer_ticket, seq);
    }
    void note_writer_q_serial(uint32_t vk_q, uint64_t vk_serial) noexcept {
        if (vk_q < kWriterMaxQueues && vk_serial)
            atomic_max_u64(last_writer_q_serial[vk_q], vk_serial);
    }

    VkImageCreateFlags create_flags = 0;
    // Exact compatible view formats chained in VkImageFormatListCreateInfo (count <= 1 => non-mutable, full DCC).
    std::array<VkFormat, 16> view_formats{};
    uint32_t view_format_count = 0;
    bool allows_view_format(VkFormat f) const noexcept {
        if (f == format)
            return true;
        if (!(create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
            return false;
        if (view_format_count == 0)
            return true;
        for (uint32_t i = 0; i < view_format_count; ++i)
            if (view_formats[i] == f)
                return true;
        return false;
    }
    std::mutex views_mutex;
    std::vector<ImageView*> views;               // owned; destroyed with the image
    std::vector<VkImageView> detile_views;       // cached per-(layer*mips+mip) storage views for direct GPU detile
    std::atomic<bool> detile_views_ready{false}; // true once precreate_detile_views populated detile_views

    struct ScratchTag {};
    explicit Image(VkDeviceContext* c);
    explicit Image(ScratchTag) noexcept {}

  private:
    friend class VkDeviceContext;
    friend class ImageReaper; // destroys on gfx_reaper what the completion thread hands it
    ~Image() override;
    // Programs can reach an image through a copied descriptor (its bindless index) without any recording retaining
    // it, so the image, its memory and its indices outlive every submission made before its last release
    // (VkDeviceContext::retire_image).
    void last_release() noexcept override;
};

template <typename Fn> inline void RtPoolBacking::for_each_overlapping_member(const Image* target, Fn&& fn) const {
    if (!target || !target->memory_bytes)
        return;
    for_each_overlapping_range_member(target->memory_offset, target->memory_bytes, false, target, std::forward<Fn>(fn));
}

// The UNORM sibling of an sRGB colour target (for UAVs or reading encoded values), otherwise unchanged.
VkFormat unorm_view_format(VkFormat format);

struct ViewKey {
    VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
    // Original D3D12 SRV mip request in the full description's numbering (set for ranged SRVs so in-place first_mip
    // promotion/demotion recomputes base_mip/mip_count/min_lod_bits accurately against the new Image::first_mip).
    uint32_t req_most_mip = 0;
    uint32_t req_mip_levels = 0; // 0 = not ranged; 0xFFFFFFFFu = all remaining mips
    // Canonical IEEE-754 float bits for the original D3D12 ResourceMinLODClamp (in full-resource mip numbering, set
    // only when > req_most_mip; <=0 or NaN canonicalize to 0) and the effective VkImageViewMinLodCreateInfoEXT::minLod
    // (in the VkImage's mip numbering, strictly in (float(base_mip), float(base_mip + mip_count - 1)] when non-zero,
    // else 0). Storing bits makes operator== exact with zero -0.0f or NaN key splits.
    uint32_t req_min_lod_bits = 0;
    uint32_t min_lod_bits = 0;
    bool req_mip_ranged = false;
    // True when ResourceMinLODClamp excludes every accessible mip in the guest SRV range (D3D12 returns 0 -> null
    // sampled descriptor while preserving the original ViewKey/request for streaming promotion rebind).
    bool empty_mip_range = false;
    // VkComponentSwizzle per channel (0 = IDENTITY); non-zero only on sampled views (A8_UNORM or non-default
    // Shader4ComponentMapping).
    uint8_t swizzle[4] = {0, 0, 0, 0};
    bool has_swizzle() const noexcept { return (swizzle[0] | swizzle[1] | swizzle[2] | swizzle[3]) != 0; }
    bool has_min_lod() const noexcept { return min_lod_bits != 0u; }
    float min_lod() const noexcept {
        float f = 0.0f;
        std::memcpy(&f, &min_lod_bits, sizeof f);
        return f;
    }
    float req_min_lod() const noexcept {
        float f = 0.0f;
        std::memcpy(&f, &req_min_lod_bits, sizeof f);
        return f;
    }
    static uint32_t canonical_min_lod_bits(float v) noexcept {
        if (!(v > 0.0f)) // NaN, -Inf, negative, -0.0f, +0.0f -> 0
            return 0u;
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof bits);
        return bits;
    }
    // D3D12 empty-mip-range check: when ResourceMinLODClamp exceeds the guest view's coarsest accessible mip
    // (req_most_mip + guest_mips - 1, e.g. 0.1f on a 1-mip view or 1.1f on a 2-mip view), no mip is accessible
    // and sampling must return zero (null sampled descriptor).
    static bool is_empty_min_lod_range(float resource_clamp, uint32_t req_most_mip, uint32_t req_mip_levels,
                                       uint32_t full_mips) noexcept {
        if (req_most_mip >= full_mips)
            return true;
        const uint32_t avail = full_mips - req_most_mip;
        const uint32_t guest_mips = (req_mip_levels == 0xFFFFFFFFu) ? avail : std::min(req_mip_levels, avail);
        if (guest_mips == 0u)
            return true;
        if (!(resource_clamp > 0.0f)) // NaN, -Inf, negative, +-0.0f
            return false;
        const float last_guest_mip = static_cast<float>(req_most_mip + guest_mips - 1u);
        return resource_clamp > last_guest_mip;
    }
    // Computes the effective VkImageViewMinLodCreateInfoEXT::minLod bits in the VkImage's mip numbering (where
    // VkImage mip 0 is full-resource mip `first_mip`), clamped strictly to satisfy
    // VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456 (`minLod <= base_mip + mip_count - 1`).
    // Returns 0 whenever the clamp does not restrict beyond `base_mip` (including 1-mip views, <=0, or NaN).
    static uint32_t compute_effective_min_lod_bits(float resource_clamp, uint32_t first_mip, uint32_t base_mip,
                                                   uint32_t mip_count) noexcept {
        if (!(resource_clamp > 0.0f) || mip_count <= 1u)
            return 0u;
        const float last_mip = static_cast<float>(base_mip + mip_count - 1u);
        const float img_clamp =
            std::isinf(resource_clamp) ? last_mip : (resource_clamp - static_cast<float>(first_mip));
        if (!(img_clamp > static_cast<float>(base_mip)))
            return 0u;
        return canonical_min_lod_bits(std::min(img_clamp, last_mip));
    }
    VkComponentMapping vk_components() const noexcept {
        return {VkComponentSwizzle(swizzle[0]), VkComponentSwizzle(swizzle[1]), VkComponentSwizzle(swizzle[2]),
                VkComponentSwizzle(swizzle[3])};
    }
    bool operator==(const ViewKey&) const = default;
};

// One specific view of an image (a mip range, array range, format, aspect): what an RTV, DSV, SRV or UAV
// descriptor names, by its index in the view table.
struct ImageView {
    Image* image = nullptr; // not retained: the view is owned by (and destroyed with) its image
    ViewKey key{};
    VkImageView view = VK_NULL_HANDLE;
    uint32_t table_index = 0;
    uint32_t table_generation = 0;
    // Its descriptors in the bindless heap (descriptor_heap.h), made on first SRV / UAV use; 0 until then.
    std::atomic<uint32_t> heap_sampled{0}, heap_storage{0};
    // Additional heap indices migrated onto this view when two distinct views on an old image remap to the same
    // ViewKey during an in-place first_mip change (under image->views_mutex; empty in the common case).
    std::vector<uint32_t> extra_heap_sampled, extra_heap_storage;
    // A view of a depth image made with unordered access: the same view of its colour twin, once a dispatch has
    // named this one's storage index (VkDeviceContext::twin_view).
    std::atomic<ImageView*> twin{nullptr};
};

// Stable indices for views and samplers: descriptors carry (generation << 32 | index), and a descriptor whose view
// was destroyed stops loudly instead of reading a reused slot. Reads are lock-free; storage is allocated lazily on
// first insert() so unused tables (such as legacy samplers_) cost zero RAM and zero startup instructions (GFX-B14).
template <typename T> class StableTable {
  public:
    static constexpr uint32_t kCapacity = 1u << 20;
    StableTable() = default;
    ~StableTable();
    bool allocated() const noexcept { return entries_.load(std::memory_order_acquire) != nullptr; }
    // Returns {index, generation}.
    std::pair<uint32_t, uint32_t> insert(T* item);
    void erase(uint32_t index);
    T* lookup(uint64_t packed) const noexcept {
        const uint32_t index = static_cast<uint32_t>(packed);
        const uint32_t gen = static_cast<uint32_t>(packed >> 32);
        const Entry* entries = entries_.load(std::memory_order_acquire);
        if (!entries || index == 0 || index >= kCapacity)
            return nullptr;
        const Entry& e = entries[index];
        T* p = e.item.load(std::memory_order_acquire);
        if (!p || e.generation.load(std::memory_order_acquire) != gen)
            return nullptr;
        return p;
    }

  private:
    struct Entry {
        std::atomic<T*> item{nullptr};
        std::atomic<uint32_t> generation{0};
    };
    std::atomic<Entry*> entries_{nullptr};
    host::os::CheckedMutex mutex_;
    std::vector<uint32_t> free_ HOST_GUARDED_BY(mutex_);
    uint32_t next_ HOST_GUARDED_BY(mutex_) = 1; // index 0 is never handed out (a zero descriptor names nothing)
};

struct Sampler {
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t key_hash = 0;
    uint32_t table_index = 0, table_generation = 0;
};

class NativeBufferView;

// API-tracked guest descriptor slot metadata for slots 17 (CBV), 18/19 (buffer SRV/UAV), 70/71 (address buffer
// SRV/UAV), propagated by slot 24 (CopyDescriptorsSimple) and cleared on image/null/AS overwrites or VA unmaps.
struct BufferSlotMeta {
    uint64_t dest = 0;              // guest CPU address of the 32-byte descriptor slot
    uint64_t guest_va = 0;          // start guest GPU VA of the buffer view
    uint64_t device_address = 0;    // resolved final canonical 48-bit BDA encoded in vsharp[0..1]
    uint64_t byte_size = 0;         // exact encoded byte extent (16B-rounded for slot-17 CBVs)
    uint32_t vsharp[4] = {};        // exact 128-bit GFX10.3 V# words written to `dest`
    uint32_t elem_count = 0;        // element count (dwords for raw/CBV, elements for typed/structured)
    uint32_t dxgi_format = 0;       // DXGI format (0 for CBV / raw / structured)
    uint32_t structure_stride = 0;  // structured buffer stride (0 otherwise)
    uint8_t is_writable = 0;        // 1 for UAV (slots 19/71), 0 for CBV/SRV (slots 17/18/70)
    uint8_t is_raw = 0;             // 1 for D3D12_BUFFER_*_FLAG_RAW
    uint8_t identity_swizzle = 1;   // 1 when shader4_component_mapping is XYZW (0x1688) or UAV
    uint8_t gfx10_format = 0;       // GFX10_FORMAT_* (0..127)
    uint8_t has_native_slot = 0;    // 1 when `dest` holds a per-view NativeBufferView handle in w4..w7
    uint32_t mapping_gen = 0;       // host mapping generation when recorded
    uint64_t created_unmap_seq = 0; // source backing unmap_seq when created; spares legacy data from older unmaps
    uint64_t dest_unmap_seq = 0;    // destination slot publication unmap_seq (refreshed on copy_buffer_slots)
    uint64_t view_lo = 0;           // exact guest VA interval [view_lo, view_hi) registered in nb_.view_intervals
    uint64_t view_hi = 0; //   (covers rebase alignment + rba_align padding so slot tombstoning matches view eviction)
    NativeBufferView* native_view = nullptr; // retained by BufferSlotTable while tracked; nullptr for arena/legacy
};

// Retained, bounded native descriptor-heap buffer view (SSBO, uniform texel buffer, or storage texel buffer).
// Retained in Recording::retained for the full lifetime of any command buffer referencing it, and retired only after
// GPU completion across all queues so neither the descriptor heap slot nor the pinned ImportHolders can UAF.
class NativeBufferView final : public HostObject {
  public:
    VkDeviceContext* ctx = nullptr;
    NativeBufferViewKind kind = NativeBufferViewKind::None;
    // Second-Chance Clock reference bit (0 = cold / one-shot, 1 = re-referenced on cache hit); sits in padding after
    // `kind` so sizeof(NativeBufferView) is unchanged.
    std::atomic<uint8_t> clock_ref{0};
    // 1 while a native binding ABI slot or root view names this view (vk_native_slots.h): it holds one reference,
    // which only an unmap of the backing drops, so capacity pressure never evicts the view.
    std::atomic<uint8_t> native_pin{0};
    uint32_t slot_index = 0;
    uint32_t elem_count = 0;
    uint32_t flags = 0; // packed NativeBufferWitnessEntry::flags (excluding table_slot)
    uint32_t vsharp[4] = {};
    uint64_t guest_va = 0;
    uint64_t device_address = 0;
    uint64_t byte_size = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t mapping_gen = 0;

    explicit NativeBufferView(VkDeviceContext* c) : ctx(c) {}

    void touch_clock() noexcept {
        if (clock_ref.load(std::memory_order_relaxed) == 0u)
            clock_ref.store(1u, std::memory_order_relaxed);
    }

    // Slot-table references (`BufferSlotMeta::native_view`) are tracked separately from `HostObject::refs_`
    // (cache + pin + recordings + callers) in `slot_state_` = `(slot_refs << 32) | kLiveDone`.
    // When the last live ref drops while `slot_refs > 0`, `on_last_live_ref()` queues a descriptor-heap-side
    // null (keeping `slot_index` reserved out of `free_slots`) and sets `kLiveDone`; `slot_index` is retired and
    // returned to `free_slots` only once both `HostObject::refs_ == 0` (`kLiveDone`) AND `slot_refs == 0`.
    static constexpr uint64_t kSlotRefUnit = 1ull << 32;
    static constexpr uint64_t kLiveDoneBit = 1ull;

    void retain_slot() noexcept { slot_state_.fetch_add(kSlotRefUnit, std::memory_order_relaxed); }
    bool release_slot_only() noexcept {
        const uint64_t prev = slot_state_.fetch_sub(kSlotRefUnit, std::memory_order_acq_rel);
        if (__builtin_expect((prev >> 32) == 0u, 0))
            stop_loudly("NativeBufferView::release_slot_only() underflow", 0);
        return prev == (kSlotRefUnit | kLiveDoneBit);
    }
    void release_slot() noexcept;
    // Every batched drop of a live reference MUST go through `release_live_only()` so the final live release always
    // transitions `slot_state_` (queueing GPU-ordered nulling if tombstoned slots still reference `slot_index`).
    bool release_live_only() noexcept { return HostObject::release_ref_only() && on_last_live_ref(); }
    bool on_last_live_ref() noexcept;
    uint32_t slot_ref_count() const noexcept { return uint32_t(slot_state_.load(std::memory_order_acquire) >> 32); }
    bool is_sole_cache_ref() const noexcept { return ref_count() == 1u && slot_ref_count() == 0u; }

  private:
    friend class VkDeviceContext;
    using HostObject::release_ref_only; // hidden: use `release_live_only()` so `on_last_live_ref()` is never bypassed
    std::atomic<uint64_t> slot_state_{0};
    ~NativeBufferView() override;
    void last_release() noexcept override;
};

// The resource-heap-words SSBO of one shader-visible CBV/SRV/UAV heap (native binding ABI set 3 binding 4; state in
// vk_native_slots.h). Its index is pushed per bind, not written into any slot: the heap's map entry holds one reference
// and each recording that pushed the index holds another (Recording::retained), and the last release returns the
// slot behind the GPU timeline (submitted serial at that point).
class NativeHeapWords final : public HostObject {
  public:
    VkDeviceContext* ctx = nullptr;
    uint32_t index = 0;
    uint64_t device_address = 0;
    uint64_t bytes = 0;
    explicit NativeHeapWords(VkDeviceContext* c) : ctx(c) {}

  private:
    friend class VkDeviceContext;
    ~NativeHeapWords() override = default;
    void last_release() noexcept override;
};

class QueryPool final : public HostObject {
  public:
    VkDeviceContext* ctx = nullptr;
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t d3d_type = 0; // D3D12_QUERY_HEAP_TYPE: 0 occlusion, 1 timestamp, 2 pipeline statistics
    uint32_t count = 0;
    explicit QueryPool(VkDeviceContext* c) : ctx(c) {}

  private:
    ~QueryPool() override;
};

// A post-submission CPU action that must wait for this recording's GPU work (list slot 62 texture readback re-tile).
struct RetileReadback {
    struct LinearSubresCopy {
        uint64_t staging_off = 0;
        uint64_t dst_off = 0;
        uint32_t src_row_pitch = 0;
        uint32_t dst_row_pitch = 0;
        uint32_t row_bytes = 0;
        uint32_t rows = 0;
        uint32_t slices = 1;
        uint64_t src_slice_pitch = 0;
        uint64_t dst_slice_pitch = 0;
    };
    D3D12ResourceDesc desc{};
    DetileBuffer staging;
    std::vector<DetileOutput> outputs; // tight rows: offset, width * bytes_per_element a row
    // Precomputed layout metadata (populated once in prepare_retile_readback; reused across frames on CpuRead::Slot):
    uint64_t alloc_bytes = 0;
    std::shared_ptr<void> xg_computer; // cached host_XGCreateTextureComputer handle (RAII xg_release deleter)
    std::vector<LinearSubresCopy> linear_copies;
    bool covers_all_subresources = false;
    bool is_linear_layout = false;
};

// Reads a 32-bit descriptor word7 (offset +28 of a 32-byte descriptor slot). When Range C's WB shadow is active,
// Range C addresses redirect via `descriptor_read_ptr()` to a plain cached load (0 WC BAR1 CPU reads). Otherwise,
// on x86-64 SSE4.1, falls back to MOVNTDQA on the containing 16-byte-aligned quadword so Write-Combining BAR1 memory
// (Range C transient descriptor tables) loads a full 64-byte cache line into the CPU's streaming fill buffer in one
// PCIe burst (adjacent 32-byte slots in the same line hit in ~1-2 ns instead of issuing separate ~500 ns scalar PCIe
// reads), while WB-cached memory (Ranges A & B / RAM) executes at normal cached speed.
#if defined(__x86_64__)
__attribute__((target("sse4.1"))) inline uint32_t read_uav_word7_sse41(const uint32_t* word7) noexcept {
    using v4u32 = uint32_t __attribute__((vector_size(16)));
    const uintptr_t addr = reinterpret_cast<uintptr_t>(word7);
    const auto* p16 = reinterpret_cast<const v4u32*>(addr & ~uintptr_t(15));
    v4u32 vec;
    __asm__ __volatile__("movntdqa %1, %0" : "=x"(vec) : "m"(*p16));
    alignas(16) uint32_t lanes[4];
    __builtin_memcpy(lanes, &vec, sizeof lanes);
    return lanes[(addr & 15u) >> 2];
}
#endif
inline uint32_t read_uav_word7_raw(const uint32_t* word7) noexcept {
    const void* rp = memory::descriptor_read_ptr(word7, sizeof(uint32_t));
    if (rp != word7)
        return *static_cast<const uint32_t*>(rp);
#if defined(__x86_64__)
    static const bool sse41 = __builtin_cpu_supports("sse4.1");
    if (__builtin_expect(sse41, 1))
        return read_uav_word7_sse41(word7);
#endif
    return *static_cast<const volatile uint32_t*>(word7);
}
// A UAV slot's storage image index word: a texture UAV's word 7, or 0 for a buffer slot, whose word 7 is 0 (console)
// or the native binding ABI's tag (bit 31 set, never an image index: native_binding_abi.h).
inline uint32_t read_uav_word7(const uint32_t* word7) noexcept {
    const uint32_t w = read_uav_word7_raw(word7);
    return (w & native_abi::kNativeTag) ? 0u : w;
}

// ---------------------------------------------------------------- StableTable implementation
template <typename T> StableTable<T>::~StableTable() {
    delete[] entries_.load(std::memory_order_relaxed);
}
template <typename T> std::pair<uint32_t, uint32_t> StableTable<T>::insert(T* item) {
    host::os::CheckedLockGuard lock(mutex_);
    Entry* entries = entries_.load(std::memory_order_relaxed);
    if (__builtin_expect(!entries, 0)) {
        entries = new Entry[kCapacity];
        entries_.store(entries, std::memory_order_release);
    }
    uint32_t index = 0;
    if (!free_.empty()) {
        index = free_.back();
        free_.pop_back();
    } else {
        if (next_ >= kCapacity)
            return {0, 0};
        index = next_++;
    }
    Entry& e = entries[index];
    const uint32_t gen = e.generation.load(std::memory_order_relaxed) + 1;
    e.generation.store(gen, std::memory_order_release);
    e.item.store(item, std::memory_order_release);
    return {index, gen};
}
template <typename T> void StableTable<T>::erase(uint32_t index) {
    host::os::CheckedLockGuard lock(mutex_);
    Entry* entries = entries_.load(std::memory_order_relaxed);
    if (!entries || index == 0 || index >= kCapacity)
        return;
    Entry& e = entries[index];
    e.item.store(nullptr, std::memory_order_release);
    e.generation.fetch_add(1, std::memory_order_acq_rel);
    free_.push_back(index);
}

} // namespace host::gfx
