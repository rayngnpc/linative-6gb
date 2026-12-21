#pragma once

// The GPU detile of console textures: a compute pass (detile.comp) from a texture's tiled bytes, read through their
// device address, for every subresource of a batch of textures in one dispatch. Two ways out:
//   - the storage path: each element stored straight into the image through an unsigned view of its size (a
//     block-compressed image's blocks through block-texel views). The layer's way wherever the device takes it.
//   - the buffer path: linear rows in a buffer, then vkCmdCopyBufferToImage. For the rest (on RADV, 3D images of
//     16-byte BC blocks, which no streamed texture is; images the game also renders into).
// Why: on the RTX 5080 the copy of rows into a BC image costs 9.5 us a MiB, four times the detile itself (2.4) and
// five times the same bytes into an uncompressed image (1.85) (tests/test_detile.cpp, cost_measurement).
// The addressing is XG's (xg_layout.h, XgSubresourceAddressing), and XG's CopyFromSubresource is its oracle
// (tests/test_detile.cpp).

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/linear_ring_arena.h"
#include "gfx/memory/card_memory.h"

namespace host::gfx {

struct XgSubresourceAddressing;

// A buffer (or suballocated byte slice of a persistent detile arena) with a device address, optionally mapped.
// When `slice_id != 0`, this is a slice of a persistent GpuDetiler arena (`memory == VK_NULL_HANDLE`, `offset` is the
// byte offset inside `buffer`, and `address`/`map` are already rebased by `offset`).
struct DetileBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    void* map = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t slice_id = 0;
    bool host_visible = false;
    bool host_cached = false;
    uint64_t pooled_at_trim = 0; // in the pool: the trim count when it went in (trim_buffer_pool)
};

// One texture of a batch: its description with the console layout, and where its tiled bytes are: one device
// address (`tiled`), or a table of 64 KiB pages (`page_bdas`, when not empty) for bytes that are not contiguous on the
// device (pages of game memory each imported or mirrored on its own).
struct DetileSource {
    D3D12ResourceDesc desc{};
    VkDeviceAddress tiled = 0;      // where the description's layout begins (or at `tiled_base_offset` into it)
    uint64_t tiled_base_offset = 0; // byte offset in the XG layout corresponding to `tiled` (non-paged only)
    uint32_t first_mip = 0;         // mips below it are not in the tiled bytes, get no job, and are not in the image
    uint32_t mip_mask = ~0u;        // bit m (full-description mip numbering): only set mips are planned/detiled
    uint32_t first_layer = 0;       // first array slice to plan when layer_count != 0
    uint32_t layer_count = 0;       // 0 = all layers; >0 = only [first_layer, first_layer + layer_count)
    // Paged: page_bdas[i] is the device address of the 64 KiB page i of game memory from the page holding the layout's
    // origin (layout_va & ~0xffff, layout_va = guest_va - guest_layout_offset); layout_va_offset = layout_va & 0xffff,
    // a multiple of 16. Every byte the pass reads (read_end) must be in the table; plan() stops loudly otherwise.
    std::vector<uint64_t> page_bdas;
    uint64_t layout_va_offset = 0;
};

// Where one subresource's linear rows are in the batch's output buffer.
struct DetileOutput {
    uint32_t texture = 0;     // index into the batch
    uint32_t subresource = 0; // XG's numbering: slice * mips + mip (a volume's is its mip)
    uint32_t mip = 0, layer = 0;
    uint64_t offset = 0;                       // bytes from the buffer's start; 16-byte aligned
    uint32_t row_pitch = 0;                    // bytes between rows (a multiple of 16)
    uint32_t width = 0, height = 0, depth = 1; // elements (texels, or blocks of a compressed format)
    uint32_t bytes_per_element = 0, block_width = 1, block_height = 1;
    // The copy of these rows into mip `mip`, layer `layer` of an image whose mip has `texels` (at most the rows hold).
    VkBufferImageCopy region(VkExtent3D texels) const;
};

struct DetilePlan {
    std::vector<DetileOutput> outputs;
    // The dispatch's job table (detile.comp's Job, 80 bytes each, one an output), output offsets relative, then the
    // paged textures' page tables (16-byte aligned). The job buffer holds all of it.
    std::vector<uint8_t> jobs;
    uint64_t linear_bytes = 0; // the output buffer's size
    uint32_t groups = 0;       // workgroups of 64
};

class GpuDetiler {
  public:
    using MemoryTypeFn = std::function<uint32_t(uint32_t bits, VkMemoryPropertyFlags props)>;
    // `layout`: a pipeline layout whose push-constant range covers 24 bytes for every stage.
    // `cache`: the device's application pipeline cache (VkDeviceContext::pipeline_cache), never VK_NULL_HANDLE on a
    // device that has one (the NVIDIA driver's compression dictionary, q73).
    // `card`: the owner every buffer and image memory of the detile is allocated through.
    bool create(VkPhysicalDevice phys, VkDevice device, VkPipelineLayout layout, MemoryTypeFn memory_type,
                VkPipelineCache cache, memory::CardMemory& card);
    void destroy();
    bool ready() const noexcept { return pipeline_ != VK_NULL_HANDLE; }

    // Every subresource of every texture, each at the extent XG's CopyFromSubresource copies. Stops loudly on what
    // XGCreateTextureComputer stops on.
    DetilePlan plan(std::span<const DetileSource> textures) const;
    // Bytes from the layout's origin to one past the last the pass reads of `src`'s planned mips (0 when none): the
    // extent a page table must cover, less layout_va_offset.
    uint64_t read_end(const DetileSource& src) const;
    // Sorted, coalesced half-open [first_page, last_page_excl) 64 KiB page intervals (relative to the layout origin's
    // containing page, i.e., origin & ~0xffff) that `src`'s planned (first_mip, mip_mask) subresources can read.
    // CPU-only: safe to call before create() (uses only cached_addressing and xg_swizzle_luts).
    void selected_page_ranges(const DetileSource& src, uint64_t layout_va_offset,
                              std::vector<std::pair<uint32_t, uint32_t>>& out) const;
    std::vector<std::pair<uint32_t, uint32_t>> selected_page_ranges(const DetileSource& src,
                                                                    uint64_t layout_va_offset) const;
    // Why plan() would refuse `src`'s page table ("" when every read is inside it, or `src` is not paged).
    std::string paged_extent_error(const DetileSource& src) const;
    // A buffer usable as the output (storage, transfer source and destination) or a job table; host-visible ones are
    // mapped. Pass host_cached=true for CPU read-back buffers so reads hit cached host RAM instead of WC BAR1.
    // False when the device has no memory for it.
    bool make_buffer(uint64_t bytes, bool host_visible, DetileBuffer& out, bool host_cached = false) const;
    void release(DetileBuffer& b) const;
    // Persistent q0 BDA byte-slice arenas (VM-05 / P1-02): pre-allocated coherent host-visible Jobs Arena (16 MiB)
    // and device-local Linear Output Arena (64 MiB), suballocated linearly in ring order and reclaimed by q0 timeline
    // serial. Oversize or capacity-exhausted batches fall back cleanly to standalone buffers freed via card.free_async.
    static constexpr uint64_t kJobsArenaBytes = 16ull << 20;
    static constexpr uint64_t kLinearArenaBytes = 64ull << 20;
    void set_q0_timeline(std::function<uint64_t()> completed, std::function<uint64_t()> hw_completed = {}) const;
    bool acquire_slice(uint64_t bytes, bool host_visible, DetileBuffer& out) const;
    void commit_slice(const DetileBuffer& b, uint64_t q0_serial) const;
    void release_slice(DetileBuffer& b) const;

    // Pooled whole-buffer acquisition/recycling (kept for standalone callers/tests outside the q0 slice arena path).
    bool acquire_buffer(uint64_t bytes, bool host_visible, DetileBuffer& out, bool host_cached = false) const;
    void recycle_buffer(DetileBuffer& b) const;
    // Under card budget pressure: releases the pooled buffers no detile has taken since the trim before (those put
    // back since are in use every frame; releasing them only made the next detiles allocate them again).
    // `all`: every pooled buffer (the detiler is going away).
    void trim_buffer_pool(bool all = false) const;
    // Before a batch's dispatches on a queue: what came earlier on it is done with the images' old pixels, and its
    // writes of the tiled bytes (a video mirror, or memory the GPU wrote) are visible to the pass's reads of them.
    static void record_entry_barrier(VkCommandBuffer cmd);
    // Writes the plan's job table into `jobs` (host-visible, plan.jobs.size() bytes) for output at `linear`, and
    // records the dispatch. The caller orders the tiled bytes' writes before it and the output's reads after it.
    void record(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                const DetileBuffer& jobs, VkDeviceAddress linear) const;

    // The storage path: the pass writes each element straight into the image through an unsigned view of the
    // element's size (a block-compressed image's blocks, by VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT), one
    // view a mip and layer. The image is created with image_flags() and image_usage(), in layout GENERAL; whether this
    // device takes it for a format and type is can_write_directly().
    static constexpr VkImageCreateFlags image_flags(bool compressed) {
        return VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
               (compressed ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0);
    }
    static constexpr VkImageUsageFlags image_usage() { return VK_IMAGE_USAGE_STORAGE_BIT; }
    // Unsigned integer storage-view format used by detile_images.comp for elements/blocks of `bytes_per_element`
    // bytes; VK_FORMAT_UNDEFINED when `bytes_per_element` is not in {1, 2, 4, 8, 16}.
    static VkFormat storage_element_format(uint32_t bytes_per_element) noexcept;
    // Qualifies the storage path against BOTH the unsigned view format's STORAGE_IMAGE + STORAGE_WRITE_WITHOUT_FORMAT
    // features (VUID-VkImageViewCreateInfo-usage-02275, VUID-vkCmdDispatch-OpTypeImage-07027) AND the image's FINAL
    // VkImageCreateInfo usage/flags/dimensions via vkGetPhysicalDeviceImageFormatProperties2.
    static bool can_write_directly(VkPhysicalDevice phys, VkFormat format, VkImageType type, bool compressed,
                                   uint32_t bytes_per_element, VkImageUsageFlags final_usage,
                                   VkImageCreateFlags final_flags, VkExtent3D extent = {1, 1, 1},
                                   uint32_t mip_levels = 1, uint32_t array_layers = 1,
                                   VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
    static bool can_write_directly(VkPhysicalDevice phys, VkFormat format, VkImageType type, bool compressed);
    bool can_write_directly(VkFormat format, VkImageType type, bool compressed) const {
        return can_write_directly(phys_, format, type, compressed);
    }
    // Creates one storage image view for a single (mip, layer) subresource (cached per Image for zero-alloc redetiles).
    VkImageView create_storage_view(VkImage image, bool volume, uint32_t bytes_per_element, uint32_t mip,
                                    uint32_t layer) const;
    // Populates storage image view create info for a single (mip, layer) subresource (used by descriptor-heap detile).
    static bool fill_storage_view_ci(VkImage image, bool volume, uint32_t bytes_per_element, uint32_t mip,
                                     uint32_t layer, VkImageViewUsageCreateInfo& vu,
                                     VkImageViewCreateInfo& vi) noexcept;

    // Descriptor-heap storage & buffer detile path: eliminates all per-subresource VkImageView handles and collapses
    // ceil(N/16) push-descriptor dispatches into 1 compute dispatch using a dedicated timeline-retired slot ring.
    static constexpr uint32_t kHeapRingSlots = 4096;
    struct HeapSlotLease {
        uint32_t first_slot = 0;
        uint32_t count = 0;
        uint64_t slice_id = 0;
    };
    bool enable_descriptor_heap(uint32_t image_stride, uint32_t ring_base_slot, uint32_t ring_capacity,
                                PFN_vkCmdPushDataEXT cmd_push_data);
    // Lazily compiles the descriptor-heap detile compute pipelines (detile_images_heap.comp + heap buffer detile)
    // without enabling the q0 CPU-written descriptor ring, so callers with their own GPU-staged timeline-retired ring
    // (e.g. StreamedTextureManager on detile_queue_) can dispatch zero-view descriptor-heap detiles safely.
    bool ensure_heap_pipelines(uint32_t image_stride, PFN_vkCmdPushDataEXT cmd_push_data) const;
    bool heap_pipelines_ready() const noexcept { return heap_pipelines_ready_.load(std::memory_order_acquire); }
    bool descriptor_heap_enabled() const noexcept { return heap_ring_enabled_ && heap_pipelines_ready(); }
    bool acquire_heap_slots(uint32_t count, HeapSlotLease& out) const;
    void commit_heap_slots(const HeapSlotLease& lease, uint64_t q0_serial) const;
    void release_heap_slots(HeapSlotLease& lease) const;
    void record_into_images_heap(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                                 std::span<const uint32_t> output_slots, const DetileBuffer& jobs) const;
    // Buffer-path dispatch strictly on the VK_EXT_descriptor_heap compute pipeline (`pipeline_heap_` +
    // `vkCmdPushDataEXT`), for command buffers that already bound descriptor heaps and must not mix classic push
    // constants.
    void record_heap(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                     const DetileBuffer& jobs, VkDeviceAddress linear) const;

    // One-time transition of the internal 1x1 spare storage images from UNDEFINED -> GENERAL (idempotent; safe to
    // call during device init so concurrent compute and graphics detile queues never race on the first transition).
    // Returns true if barriers were recorded into `cmd`.
    bool init_spare_layouts(VkCommandBuffer cmd) const;

    // Records the storage-path dispatches using caller-owned pre-created views (1:1 with plan.outputs).
    void record_into_images_with_views(VkCommandBuffer cmd, const DetilePlan& plan,
                                       std::span<const DetileSource> textures,
                                       std::span<const VkImageView> output_views, const DetileBuffer& jobs) const;
    // Records the dispatches (16 views of each kind at most in one) writing every subresource of the plan into
    // `images[texture]`; the views made are appended to `views`, for release (release_views) once the submission is
    // done. `jobs`: host-visible, plan.jobs.size() bytes. The caller orders the images' earlier use before it.
    void record_into_images(VkCommandBuffer cmd, const DetilePlan& plan, std::span<const DetileSource> textures,
                            std::span<const VkImage> images, const DetileBuffer& jobs,
                            std::vector<VkImageView>& views) const;
    void release_views(std::vector<VkImageView>& views) const;

    uint64_t addressing_cache_hits() const noexcept { return addressing_cache_hits_.load(std::memory_order_relaxed); }
    uint64_t addressing_cache_misses() const noexcept {
        return addressing_cache_misses_.load(std::memory_order_relaxed);
    }
    uint64_t buffer_pool_hits() const noexcept { return buffer_pool_hits_.load(std::memory_order_relaxed); }
    uint64_t buffer_pool_misses() const noexcept { return buffer_pool_misses_.load(std::memory_order_relaxed); }
    uint64_t arena_hits() const noexcept { return arena_hits_.load(std::memory_order_relaxed); }
    uint64_t arena_overflows() const noexcept { return arena_overflows_.load(std::memory_order_relaxed); }
    uint64_t arena_reclaims() const noexcept { return arena_reclaims_.load(std::memory_order_relaxed); }
    uint64_t arena_capacity(bool host_visible) const noexcept {
        return host_visible ? jobs_arena_.buf.bytes : linear_arena_.buf.bytes;
    }

  private:
    struct DetileArena {
        DetileBuffer buf{};
        LinearRingArena ring;
        bool host_visible = false;
    };
    bool init_arenas();
    struct AddressingKey {
        uint32_t dimension = 0;
        uint64_t alignment = 0;
        uint64_t width = 0;
        uint32_t height = 0;
        uint16_t depth_or_array_size = 0;
        uint16_t mip_levels = 0;
        uint32_t format = 0;
        uint32_t sample_count = 0;
        uint32_t sample_quality = 0;
        uint32_t layout = 0;
        uint32_t flags = 0;
        bool operator==(const AddressingKey& o) const noexcept {
            return dimension == o.dimension && alignment == o.alignment && width == o.width && height == o.height &&
                   depth_or_array_size == o.depth_or_array_size && mip_levels == o.mip_levels && format == o.format &&
                   sample_count == o.sample_count && sample_quality == o.sample_quality && layout == o.layout &&
                   flags == o.flags;
        }
    };
    struct AddressingKeyHash {
        size_t operator()(const AddressingKey& k) const noexcept {
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ull;
            };
            mix(k.dimension);
            mix(k.alignment);
            mix(k.width);
            mix(k.height);
            mix((uint64_t(k.depth_or_array_size) << 16) | k.mip_levels);
            mix(k.format);
            mix((uint64_t(k.sample_count) << 32) | k.sample_quality);
            mix((uint64_t(k.layout) << 32) | k.flags);
            return static_cast<size_t>(h);
        }
    };
    // A description's subresources (XG's addressing) and, for each, the byte bounds [read_begin, read_end) from its
    // base that the pass can read.
    struct Addressing {
        std::vector<XgSubresourceAddressing> subs;
        std::vector<uint64_t> read_begin;
        std::vector<uint64_t> read_end;
    };
    std::shared_ptr<const Addressing> cached_addressing(const D3D12ResourceDesc& d) const;
    // Calls fn(subresource index, mip, layer, addressing, read end) for each subresource of `src` the plan detiles.
    template <typename Fn> void for_planned(const DetileSource& src, const Addressing& a, Fn&& fn) const;
    memory::CardMemory* card_ = nullptr;
    bool create_image_path();
    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    // The storage path's: a push-descriptor set of 16 plane and 16 volume views, its layout and pipeline, and a
    // 1x1 image of each kind for the slots a dispatch leaves empty.
    VkDescriptorSetLayout image_set_ = VK_NULL_HANDLE;
    VkPipelineLayout image_layout_ = VK_NULL_HANDLE;
    VkPipeline image_pipeline_ = VK_NULL_HANDLE;
    // Descriptor-heap variants (VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT + vkCmdPushDataEXT): both buffer and
    // storage detile stay pure descriptor-heap so a fixup/upload CB never mixes classic push constants with push data.
    mutable std::mutex heap_init_mu_;
    mutable std::atomic<bool> heap_pipelines_ready_{false};
    bool heap_ring_enabled_ = false;
    mutable VkPipeline pipeline_heap_ = VK_NULL_HANDLE;
    mutable VkPipeline image_heap_pipeline_ = VK_NULL_HANDLE;
    mutable PFN_vkCmdPushDataEXT cmd_push_data_ = nullptr;
    uint32_t heap_ring_base_ = 0;
    mutable LinearRingArena heap_slot_ring_;
    VkImage spare_image_[2] = {};
    VkDeviceMemory spare_memory_[2] = {};
    VkImageView spare_view_[2] = {};
    mutable std::atomic<bool> spares_general_{false};
    MemoryTypeFn memory_type_;
    DetileBuffer luts_;
    mutable std::mutex plan_cache_mu_;
    mutable std::unordered_map<AddressingKey, std::shared_ptr<const Addressing>, AddressingKeyHash> addressing_cache_;
    mutable std::mutex arena_mu_;
    mutable DetileArena jobs_arena_;
    mutable DetileArena linear_arena_;
    mutable std::function<uint64_t()> q0_completed_;
    mutable std::function<uint64_t()> q0_hw_completed_;
    mutable std::mutex pool_mu_;
    mutable std::vector<DetileBuffer> buffer_pool_;
    mutable uint64_t pool_trims_ = 0; // under pool_mu_
    mutable uint64_t host_pool_bytes_ = 0;
    mutable uint64_t dev_pool_bytes_ = 0;
    mutable std::atomic<uint64_t> addressing_cache_hits_{0};
    mutable std::atomic<uint64_t> addressing_cache_misses_{0};
    mutable std::atomic<uint64_t> buffer_pool_hits_{0};
    mutable std::atomic<uint64_t> buffer_pool_misses_{0};
    mutable std::atomic<uint64_t> arena_hits_{0};
    mutable std::atomic<uint64_t> arena_overflows_{0};
    mutable std::atomic<uint64_t> arena_reclaims_{0};
};

} // namespace host::gfx
