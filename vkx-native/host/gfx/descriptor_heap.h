#pragma once

// The bindless store: one VK_EXT_descriptor_heap resource heap holding every image view a program can name, and one
// sampler heap. Chosen by measurement (bench/bindless_bench.cpp, RTX 5080 driver 620.73): 2-6% faster GPU sampling
// than mutable or descriptor-buffer backings, ~1.2 us vs ~2.0 us view replacement with no VkImageView/VkSampler
// objects (avoiding the 4,000-sampler cap), and a unified 32-byte index space (descriptor buffers have mismatched
// per-type descriptor sizes, 4 B vs 16 B, on this driver). VK_DESCRIPTOR_TYPE_MUTABLE_EXT is the fallback on the
// same binding table:
//   set 0, binding 0: every image-view array the translator declares (aliased typed declarations), mapped onto the
//                     resource heap at offset 0 with a stride of one image descriptor; index i is view i.
//   set 1, binding 0: the sampler array, mapped onto the sampler heap the same way.
// Index 0 of both is the null descriptor (reads zeros); image indices stay below 0x800000 and sampler indices below
// 4096 (the console descriptor fields that carry them). The 32 MiB resource heap holds ~1,045,544 image slots; the
// shipped package has 357,115 streamed texture records (q46) and 2,612 texture dictionaries (~1/3 capacity at one
// view each, deduplicated per image+view). An image index is reused only after the GPU work submitted before its
// view died has completed.

#include <vulkan/vulkan.h>

#include "gfx/desc/hw_descriptors.h"
#include "gfx/memory/card_memory.h"
#include "gfx/native_buffer_abi.h"
#include "gfx/translation_provider.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace host::gfx {

class DescriptorHeapStore {
  public:
    static constexpr uint32_t kMaxImageIndex = 0x800000; // T# word 0 carries the index (desc/hw_descriptors.h)
    static constexpr uint32_t kMaxSamplerIndex = 4096;   // S# word 3 bits 11:0
    // Host-only view kind for the bounded VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER partition (outside xlat's 0..4 witness
    // ABI).
    static constexpr NativeBufferViewKind kUniformBufferViewKind = static_cast<NativeBufferViewKind>(5);

    bool init(VkPhysicalDevice phys, VkDevice device, memory::CardMemory& card, std::string& why);
    void shutdown();

    // Writes a sampled (storage = false) or storage image descriptor built from `view` and returns its index.
    // Indices released before `completed_serial` are reused first. Stops loudly when the heap is full.
    uint32_t add_image(const VkImageViewCreateInfo& view, bool storage, uint64_t completed_serial,
                       void* owner = nullptr) {
        return add_image(&view, storage, completed_serial, owner);
    }
    // How add_image publishes `view`. A recycled index (released and handed out again) can still be read by work
    // already submitted, through a stale T# the game keeps in its persistent descriptor heap (release_image nulls the
    // index for exactly that reader). A CPU write would show that work an image created after it was submitted, whose
    // memory need not be mapped for it yet (WDDM maps a new allocation behind a paging fence only later submissions
    // wait on: VK_ERROR_DEVICE_LOST, READ_INVALID). `FreshOnly` writes `view` at a never-used index only; a recycled
    // index keeps its null descriptor, and the caller publishes `view` GPU-ordered behind every earlier reader
    // (VkDeviceContext::publish_recycled_image_slot).
    enum class Publish : uint8_t { Now, FreshOnly };
    // The same for a view that does not exist yet: `view` null writes the null descriptor (reads zeros, stores
    // dropped), and set_image writes the view's descriptor at that index once it does.
    uint32_t add_image(const VkImageViewCreateInfo* view, bool storage, uint64_t completed_serial, void* owner,
                       Publish publish = Publish::Now, uint64_t* out_alloc_gen = nullptr);
    // Whether the live `index` was handed out again after a release rather than fresh from the high-water mark
    // (lock-free; see Publish).
    bool recycled(uint32_t index) const noexcept {
        return index && index < image_capacity_ && recycled_[index].load(std::memory_order_acquire);
    }
    // Batch-allocates `count` storage-image descriptor slots under a single mutex acquisition and writes them via
    // batched `vkWriteResourceDescriptorsEXT` calls (up to 32 per call, stack-buffered for ReBAR write-combining).
    void add_storage_images_batch(const VkImageViewCreateInfo* views, size_t count, uint64_t completed_serial,
                                  uint32_t* out_indices, void* owner = nullptr);
    // Permanently reserves a contiguous range of `count` image slots from the heap (used once at init by internal
    // timeline-retired rings such as GpuDetiler). Returns the base index, or 0 if insufficient capacity remains.
    uint32_t reserve_contiguous_image_slots(uint32_t count);
    // Lock-free batched write of `count` storage-image descriptors into pre-reserved contiguous slots
    // `[first_slot, first_slot + count)`. Uses stack buffering + sequential memcpy for ReBAR write-combining.
    void write_storage_images_batch(uint32_t first_slot, const VkImageViewCreateInfo* views, size_t count) const;
    void set_image(uint32_t index, const VkImageViewCreateInfo& view, bool storage) {
        write_image(index, &view, storage);
    }
    // Encodes an image descriptor into a caller-owned buffer of `image_stride()` bytes (for GPU-ordered in-place heap
    // updates via vkCmdUpdateBuffer in the fixup command buffer).
    void encode_image_descriptor(const VkImageViewCreateInfo* view, bool storage, uint8_t* dst) const;
    // Current per-slot allocation generation (incremented on every add_image hand-out and release_image, lock-free).
    uint64_t image_alloc_gen(uint32_t index) const noexcept {
        return (alloc_gen_ && index && index < image_capacity_) ? alloc_gen_[index].load(std::memory_order_acquire) : 0;
    }
    // Atomically validates that `index` still belongs to `expected_alloc_gen`, is not pending release, and that
    // `update_seq` is strictly newer than the last committed rebind sequence for this allocation; if so, updates
    // `owners_[index]` and pins `rebind_inflight_[index]++`. Returns false (leaving the slot untouched) if the slot
    // was detached, recycled, or superseded by a newer update.
    bool begin_rebind_if_matching(uint32_t index, uint64_t expected_alloc_gen, uint64_t update_seq, void* new_owner);
    // Synchronously writes already-encoded descriptor bytes to a never-used (`!recycled`) fresh slot in ReBAR VRAM
    // before the guest descriptor table points at `index`, advancing `last_rebind_seq_[index]` and `owners_[index]`
    // atomically without queueing a deferred GPU fixup. Returns false if the slot was recycled, detached, or already
    // written (caller must fall back to the GPU fixup rebind path).
    bool write_fresh_image_bytes_if_matching(uint32_t index, uint64_t expected_alloc_gen, uint64_t update_seq,
                                             void* new_owner, const uint8_t* bytes, size_t byte_count);
    // Transfers ownership of an already-allocated live slot to `new_owner` in place (clearing `replaced_`) and pins
    // the slot against CPU null-writes and recycling until the matching `end_rebind` runs after the fixup CB's
    // `vkCmdUpdateBuffer` has completed on the GPU.
    void begin_rebind(uint32_t index, void* new_owner);
    // Marks one pending/in-flight GPU rebind on `index` completed. If `release_image` arrived while a rebind or
    // recycled-slot publish was in flight, writes the null descriptor and queues `index` for reuse once `after_serial`
    // (and the release's own serial) has completed.
    void end_rebind(uint32_t index, uint64_t after_serial);
    // Tests: count of pending + in-flight GPU replacement rebinds currently pinning `index`.
    uint32_t rebind_inflight(uint32_t index) const noexcept;
    // Pins a freshly allocated recycled slot against CPU null-writes and recycling until the fixup CB that publishes
    // its initial descriptor (replacing the null descriptor, not another live image) retires. Unlike `begin_rebind`,
    // this does not change `owner` or invalidate recording witnesses (`rebind_inflight` stays 0, `slot_gen` unchanged).
    void begin_publish(uint32_t index);
    void end_publish(uint32_t index, uint64_t after_serial);
    uint32_t publish_inflight(uint32_t index) const noexcept;
    VkBuffer resource_buffer() const noexcept { return res_.buffer; }
    // What add_image was given as `owner` for a live index (lock-free; null for a free or null index). Not a
    // reference: valid while the caller keeps the owner alive (the tests' freshness probe does).
    void* owner(uint32_t index) const noexcept {
        return index && index < image_capacity_ ? owners_[index].load(std::memory_order_acquire) : nullptr;
    }
    // The owner of a live index, handed to `fn` while the index cannot be released: an image's destructor releases
    // its views' indices before it frees the views, so inside `fn` the owner is still an object (its image may be
    // past its last reference: take one with try_retain). For a reader that does not hold the owner alive itself.
    template <class Fn> void with_owner(uint32_t index, Fn&& fn) const {
        std::lock_guard<std::mutex> lock(mutex_);
        fn(index && index < image_capacity_ ? owners_[index].load(std::memory_order_acquire) : nullptr);
    }
    // The same, or false without calling `fn` when another thread holds the heap's lock (a device-loss report, which
    // may run while a thread that holds it waits on the lost device).
    template <class Fn> bool try_with_owner(uint32_t index, Fn&& fn) const {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock())
            return false;
        fn(index && index < image_capacity_ ? owners_[index].load(std::memory_order_acquire) : nullptr);
        return true;
    }
    // The index may be reused once the device has completed serial `after_serial`.
    // When `already_gpu_null` is true, the caller guarantees the slot already holds the null descriptor (never written
    // non-null, or already queued for a GPU-ordered null write via PendingDescriptorRebind) so neither release_image
    // nor deferred end_rebind performs a redundant host memcpy via poison_image_slot().
    void release_image(uint32_t index, uint64_t after_serial, bool already_gpu_null = false);
    // Opt-in checking-mode quarantine: delays image- and buffer-slot recycling by `extra_serials` beyond
    // `after_serial` (default 0 in normal runs, DiagConfig::kCheckingDefaultQuarantineSerials in checking mode;
    // single relaxed load on release; zero overhead when off). Under heap/partition exhaustion, emergency pressure
    // drain reclaims only GPU-retired (`after_serial <= completed_serial`) quarantined slots and emits a warning.
    void set_quarantine_serials(uint64_t extra_serials) noexcept {
        quarantine_serials_.store(extra_serials, std::memory_order_relaxed);
    }
    uint64_t quarantine_serials() const noexcept { return quarantine_serials_.load(std::memory_order_relaxed); }
    uint64_t quarantine_emergency_drains() const noexcept {
        return quarantine_emergency_drains_.load(std::memory_order_relaxed);
    }
    uint64_t quarantine_emergency_reclaimed() const noexcept {
        return quarantine_emergency_reclaimed_.load(std::memory_order_relaxed);
    }
    uint64_t total_image_releases() const noexcept { return total_releases_.load(std::memory_order_relaxed); }
    // Tests: artificially cap effective allocation capacity of the image heap (0 restores full image_capacity_).
    void set_image_capacity_limit_for_test(uint32_t limit) noexcept;
    uint32_t image_high_water_for_test() const noexcept;
    // Evidence for the address-view lifetime question (d3d12_xs.cpp, slot 70): an index whose image a newer view
    // over the same memory replaced, marked until add_image hands the index out again (lock-free).
    void mark_replaced(uint32_t index) noexcept {
        if (index && index < image_capacity_) {
            replaced_[index].store(1, std::memory_order_relaxed);
            if (slot_gen_)
                slot_gen_[index].fetch_add(1, std::memory_order_release);
        }
    }
    // The storage index of a depth texture's unordered-access view (owner: the depth image's ImageView). Its
    // descriptor is null until a dispatch names it; then it is the view of the depth image's colour twin
    // (VkDeviceContext::twin_view), and the dispatch has the twin copied from and to the depth plane around it
    // (vk_translate.cpp). Marked until the index is handed out again (lock-free).
    void mark_storage_twin(uint32_t index) noexcept {
        if (index && index < image_capacity_) {
            if (!storage_twin_[index].exchange(1, std::memory_order_relaxed))
                storage_twin_count_.fetch_add(1, std::memory_order_release);
        }
    }
    bool storage_twin(uint32_t index) const noexcept {
        return index && index < image_capacity_ && storage_twin_[index].load(std::memory_order_relaxed);
    }
    bool has_storage_twin() const noexcept { return storage_twin_count_.load(std::memory_order_acquire) != 0; }
    bool replaced(uint32_t index) const noexcept {
        return index && index < image_capacity_ && replaced_[index].load(std::memory_order_relaxed);
    }
    // Writes a sampler descriptor and returns its index (from 1; samplers are deduplicated by the caller and never
    // released: the game's distinct states are few, q41 found 27 among 174,428 literal samplers).
    uint32_t add_sampler(const VkSamplerCreateInfo& info);
    // The same from the decoders' bundle (desc/hw_descriptors.h): a custom border colour is registered once per
    // distinct colour (vkRegisterCustomBorderColorEXT) and its index chained before the write. Stops loudly when the
    // device's border colours run out.
    uint32_t add_sampler(VkSamplerHeapData& data);
    uint32_t border_colors() const;
    // One sampler index per distinct state (the full dedup key: words without the index, and a custom border
    // colour), owned by this device's store: `create` makes it the first time.
    uint32_t sampler_for(const HwSamplerDedupKey& key, const std::function<uint32_t()>& create);
    std::map<uint32_t, CustomBorderColorKey> capture_sampler_borders();

    // Binds both heaps to a command buffer (once per recording, before any pipeline of heap mode).
    void bind(VkCommandBuffer cmd) const;

    uint32_t image_capacity() const noexcept { return image_capacity_; }
    uint32_t sampler_capacity() const noexcept { return sampler_capacity_; }
    uint32_t live_images() const noexcept;
    uint32_t image_stride() const noexcept { return image_stride_; }
    uint32_t buffer_stride() const noexcept { return buffer_stride_; }
    uint32_t sampler_stride() const noexcept { return sampler_stride_; }
    uint32_t max_push_data_size() const noexcept { return max_push_data_size_; }
    uint64_t resource_address() const noexcept { return res_.address; }
    uint64_t resource_heap_size() const noexcept { return res_.size; }
    uint64_t sampler_address() const noexcept { return smp_.address; }
    // Native buffer descriptor partitions inside `res_` (set 2 bindings 7, 8, 9)
    // (set 2 binding 10). Index 0 of every partition is a valid typed nullDescriptor.
    uint32_t storage_buffer_offset() const noexcept { return ssbo_.heap_offset; }
    uint32_t storage_buffer_capacity() const noexcept { return ssbo_.capacity; }
    uint32_t uniform_texel_offset() const noexcept { return utexel_.heap_offset; }
    uint32_t uniform_texel_capacity() const noexcept { return utexel_.capacity; }
    uint32_t storage_texel_offset() const noexcept { return stexel_.heap_offset; }
    uint32_t storage_texel_capacity() const noexcept { return stexel_.capacity; }
    uint32_t uniform_buffer_offset() const noexcept { return ubo_.heap_offset; }
    uint32_t uniform_buffer_capacity() const noexcept { return ubo_.capacity; }
    // The SSBO slots views are allocated from (the rest of the partition is transient per-recording chunks).
    uint32_t storage_buffer_persistent_capacity() const noexcept {
        return ssbo_.persistent_capacity ? ssbo_.persistent_capacity : ssbo_.capacity;
    }
    // The SSBO index reserved at init for the native binding ABI's set 3 binding 5 (native_binding_abi.h): one fixed
    // descriptor over RtManager's TLAS slot buffer, the typed null SSBO until set_tlas_slots_buffer writes it. Every
    // native-v1 pipeline maps it at this index, so it never moves.
    uint32_t tlas_slots_ssbo_index() const noexcept { return tlas_ssbo_index_; }
    void set_tlas_slots_buffer(uint64_t device_address, uint64_t size);

    // Allocates and writes a bounded native storage-buffer, uniform-buffer, or texel-buffer descriptor in its
    // resource-heap partition. Returns 0 (never stops loudly) if the partition is exhausted or `size == 0`, so callers
    // fall back to BDA. Precondition when a buffer-pressure callback is installed by VkDeviceContext: the caller holds
    // `VkDeviceContext::buffer_view_mutex_` (which the callback relies on; `alloc_buffer_slot` drops `pool.mutex`
    // before invoking the callback so the lock order stays strictly `buffer_view_mutex_ -> pool.mutex`).
    uint32_t add_storage_buffer(uint64_t device_address, uint64_t size, uint64_t completed_serial,
                                bool* recycled = nullptr);
    uint32_t add_uniform_buffer(uint64_t device_address, uint64_t size, uint64_t completed_serial,
                                bool* recycled = nullptr);
    uint32_t add_texel_buffer(uint64_t device_address, uint64_t size, VkFormat format, bool storage,
                              uint64_t completed_serial, bool* recycled = nullptr);
    // Queues `index` (or a batch of indices in the same pool) for reuse once the GPU has completed `after_serial`
    // (plus the checking-mode quarantine). The descriptor bytes stay intact while submitted work up to `after_serial`
    // may still read them: they become the partition's typed null descriptor at once when `completed_serial` (the
    // caller's view of GPU completion) already covers `after_serial`, else when the slot is reclaimed (at allocation,
    // or reclaim_buffer_slots), before it can be handed out again.
    void release_buffer_descriptor(NativeBufferViewKind kind, uint32_t index, uint64_t after_serial,
                                   uint64_t completed_serial = 0);
    void release_buffer_descriptors(NativeBufferViewKind kind, const uint32_t* indices, size_t count,
                                    uint64_t after_serial, uint64_t completed_serial = 0);
    // GPU-ordered buffer-descriptor nulling (copies slot 0's typed null descriptor into `index` on the GPU via
    // `vkCmdCopyBuffer` inside the fixup command buffer, strictly ordered after prior readers on all queues and
    // before subsequent readers on all queues — zero CPU-GPU race on live descriptor heap memory).
    // `owner` is an opaque retained pointer (e.g. `NativeBufferView*` holding a `slot_ref`) released once the GPU
    // copy completes so `index` cannot be freed/recycled until the null copy has finished.
    struct PendingGpuBufferNull {
        uint32_t src_offset = 0;
        uint32_t dst_offset = 0;
        uint32_t size = 0;
        void* owner = nullptr;
    };
    bool queue_gpu_buffer_null(NativeBufferViewKind kind, uint32_t index, void* owner);
    bool has_pending_buffer_nulls() const noexcept { return pending_null_count_.load(std::memory_order_acquire) != 0u; }
    void take_pending_gpu_buffer_nulls(std::vector<PendingGpuBufferNull>& out);
    void record_gpu_buffer_nulls(VkCommandBuffer cmd, const std::vector<VkBufferCopy>& copies,
                                 bool conservative_barriers = false) const noexcept;
    // Reclaims every pending buffer slot whose recycle serial `completed_serial` has reached (each becomes the null
    // descriptor and free for reuse). Called as views retire, so a stale index reads null promptly.
    void reclaim_buffer_slots(uint64_t completed_serial);
    // True when `kind`'s pool already has at least one free or `<= completed_serial` pending slot ready to recycle.
    bool has_reclaimable_buffer_slot(NativeBufferViewKind kind, uint64_t completed_serial) const noexcept;
    // Pressure hook invoked by `alloc_buffer_slot` (with `pool.mutex` NOT held, while callers of `add_storage_buffer` /
    // `add_texel_buffer` hold `VkDeviceContext::buffer_view_mutex_`) when a buffer partition approaches or hits its
    // effective capacity. Returns the number of cached buffer views slot-released/evicted.
    using BufferPressureCallback =
        std::function<uint32_t(NativeBufferViewKind kind, uint64_t completed_serial, uint32_t target)>;
    void set_buffer_pressure_callback(BufferPressureCallback cb);

    struct BufferPartitionStats {
        uint32_t live = 0;
        uint32_t peak = 0;
        uint32_t capacity = 0;
        uint64_t published = 0;
        uint64_t recycles = 0;
        uint64_t heap_bytes = 0;
    };
    BufferPartitionStats buffer_partition_stats(NativeBufferViewKind kind) const noexcept;
    // Tests: artificially cap effective allocation capacity of a buffer partition (0 restores full partition capacity).
    void set_buffer_capacity_limit_for_test(NativeBufferViewKind kind, uint32_t limit) noexcept;
    // Tracks pinned native SSBO slots so proactive eviction measures unpinned capacity/live headroom instead of
    // treating permanent native pins as pressure.
    void note_ssbo_pin(int32_t delta) noexcept {
        if (delta > 0) {
            ssbo_pinned_count_.fetch_add(uint32_t(delta), std::memory_order_relaxed);
        } else if (delta < 0) {
            const uint32_t sub = uint32_t(-delta);
            uint32_t cur = ssbo_pinned_count_.load(std::memory_order_relaxed);
            while (cur > 0u) {
                const uint32_t next = cur > sub ? (cur - sub) : 0u;
                if (ssbo_pinned_count_.compare_exchange_weak(cur, next, std::memory_order_relaxed))
                    break;
            }
        }
    }
    uint32_t ssbo_pinned_count() const noexcept { return ssbo_pinned_count_.load(std::memory_order_relaxed); }
    // Track image replacements and GPU writes to guest descriptor slots.
    uint64_t image_slot_gen(uint32_t index) const noexcept {
        return (slot_gen_ && index && index < image_capacity_) ? slot_gen_[index].load(std::memory_order_acquire) : 0;
    }
    void register_guest_heap_range(uint64_t game_va, uint64_t bytes);
    void unregister_guest_heap_range(uint64_t game_va, uint64_t bytes);
    bool is_guest_range_registered(uint64_t lo, uint64_t hi) const noexcept {
        return lo < hi && guest_heap_ranges_.contains_range(lo, hi);
    }
    bool overlaps_guest_heap_range(uint64_t lo, uint64_t hi) const noexcept {
        return lo < hi && guest_heap_ranges_.overlaps(lo, hi);
    }
    void note_gpu_write_range(uint64_t game_va, uint64_t bytes);
    void mark_guest_range_gpu_written(uint64_t game_va, uint64_t bytes);
    void clear_guest_range_gpu_written(uint64_t game_va, uint64_t bytes);
    void clear_all_gpu_written_ranges();
    bool is_guest_range_gpu_written(uint64_t game_va, uint64_t bytes) const noexcept;

    struct RecordingImageWitness {
        uint32_t seg_idx = 0;
        uint64_t guest_slot_va = 0;
        const uint32_t* word0_ptr = nullptr;
        uint32_t expected_heap_index = 0;
        uint64_t expected_slot_gen = 0;
        uint32_t expected_words[8] = {};
    };
    // A guest descriptor slot a binding witness must not specialize on: GPU-written, or marked volatile by a failed
    // submit-time check (inline lock-free empty fast path; seqlock + atomic hash table on slow path; shared_mutex only
    // on overflow).
    inline bool has_unwitnessable_slots() const noexcept;
    inline bool is_guest_slot_unwitnessable(uint64_t guest_slot_va, uint64_t bytes) const noexcept;
    bool is_guest_slot_unwitnessable_slow(uint64_t guest_slot_va, uint64_t bytes) const noexcept;
    void mark_guest_slot_volatile(uint64_t guest_slot_va) {
        if (guest_slot_va)
            volatile_slots_.insert(guest_slot_va);
    }
    void record_recording_witnesses(const void* rec_key, const RecordingImageWitness* w, size_t n, uint32_t seg_idx);
    // Verify descriptor snapshots embedded in lowered commands and mark mutated slots volatile.
    bool verify_recording_witnesses(const void* rec_key, uint32_t seg_idx);
    void clear_recording_witnesses(const void* rec_key);
    bool is_guest_slot_volatile(uint64_t guest_slot_va) const noexcept;
    void clear_volatile_guest_slots();
    uint64_t submit_witness_mismatches() const noexcept {
        return submit_witness_mismatches_.load(std::memory_order_relaxed);
    }

    // Tests: the bytes of an image, sampler, or native buffer slot.
    const uint8_t* image_slot(uint32_t index) const noexcept { return res_.map + size_t(index) * image_stride_; }
    const uint8_t* sampler_slot(uint32_t index) const noexcept { return smp_.map + size_t(index) * sampler_stride_; }
    const uint8_t* buffer_slot(NativeBufferViewKind kind, uint32_t index) const noexcept;

  private:
    memory::CardMemory* card_ = nullptr; // every allocation goes through the card's owner
    struct HeapBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0, reserved_offset = 0, reserved_size = 0;
    };
    struct PendingSlot {
        uint64_t after_serial = 0;   // GPU retirement serial; never reclaimed while > completed_serial
        uint64_t recycle_serial = 0; // after_serial + quarantine; normal reclaim threshold (ascending in pending)
        uint32_t index = 0;
    };
    struct BufferPool {
        mutable std::mutex mutex;
        uint32_t heap_offset = 0;
        uint32_t stride = 0;
        uint32_t capacity = 0;
        uint32_t persistent_capacity = 0; // 0 = full `capacity`; < capacity when tail is carved for transient chunks
        uint32_t effective_limit = 0;     // 0 = full `persistent_capacity`
        uint32_t next = 1;
        uint32_t released = 0;
        uint32_t peak_live = 0;
        uint64_t published = 0;
        uint64_t recycles = 0;
        uint64_t heap_bytes = 0;
        uint64_t next_proactive_evict_at = 0;
        uint64_t urgent_attempts = 0;
        uint64_t next_urgent_evict_at = 0;
        uint64_t last_urgent_evict_serial = UINT64_MAX;
        std::vector<uint32_t> free_slots;
        std::deque<PendingSlot> pending; // recycle_serial ascending
        std::vector<uint8_t> null_bytes;
    };
    bool make_heap(HeapBuffer& h, VkDeviceSize descriptors_bytes, VkDeviceSize alignment, VkDeviceSize reserved,
                   std::string& why);
    void write_image(uint32_t index, const VkImageViewCreateInfo* view, bool storage);
    void poison_image_slot(uint32_t index);
    void write_storage_buffer(uint32_t index, const VkDeviceAddressRangeEXT* range) const;
    void write_uniform_buffer(uint32_t index, const VkDeviceAddressRangeEXT* range);
    void write_texel_buffer(const BufferPool& pool, uint32_t index, const VkTexelBufferDescriptorInfoEXT* info,
                            bool storage);
    void write_sampler(uint32_t index, const VkSamplerCreateInfo* info);
    void attach_border(VkSamplerHeapData& data);
    uint32_t alloc_buffer_slot(BufferPool& pool, NativeBufferViewKind kind, uint64_t completed_serial, bool* recycled);
    void release_buffer_slots(BufferPool& pool, const uint32_t* indices, size_t count, uint64_t after_serial,
                              uint64_t completed_serial);
    void reclaim_pending_locked(BufferPool& pool, uint64_t completed_serial) noexcept; // pool.mutex held
    void write_null_buffer_slot(const BufferPool& pool, uint32_t index) noexcept;
    BufferPool* pool_for(NativeBufferViewKind kind) noexcept;
    const BufferPool* pool_for(NativeBufferViewKind kind) const noexcept;
    mutable std::mutex buffer_pressure_cb_mutex_;
    BufferPressureCallback buffer_pressure_cb_;

    VkDevice device_ = VK_NULL_HANDLE;
    const VkPhysicalDeviceMemoryProperties* mem_ = nullptr;
    PFN_vkWriteResourceDescriptorsEXT write_resources_ = nullptr;
    PFN_vkWriteSamplerDescriptorsEXT write_samplers_ = nullptr;
    PFN_vkCmdBindResourceHeapEXT bind_resources_ = nullptr;
    PFN_vkCmdBindSamplerHeapEXT bind_samplers_ = nullptr;
    PFN_vkRegisterCustomBorderColorEXT register_border_ = nullptr;
    std::map<CustomBorderColorKey, uint32_t> borders_; // under mutex_
    uint32_t first_border_index_ = UINT32_MAX;         // under mutex_: detects NV constant-index quirk
    bool border_registration_noop_ = false;            // under mutex_: driver ignores border registration
    uint32_t border_noop_index_ = 0;                   // under mutex_
    std::mutex sampler_mutex_;                         // held while a new sampler is made (add_sampler takes mutex_)
    std::map<HwSamplerDedupKey, uint32_t> samplers_;
    HeapBuffer res_, smp_;
    uint32_t image_stride_ = 0, buffer_stride_ = 0, sampler_stride_ = 0, image_capacity_ = 0, sampler_capacity_ = 0;
    uint32_t max_push_data_size_ = 0;
    BufferPool ssbo_, utexel_, stexel_, ubo_;
    uint32_t tlas_ssbo_index_ = 0;
    std::mutex gpu_null_mutex_;
    std::vector<PendingGpuBufferNull> pending_gpu_buffer_nulls_;
    std::atomic<uint32_t> pending_null_count_{0};
    std::atomic<uint32_t> ssbo_pinned_count_{0};

    std::unique_ptr<std::atomic<void*>[]> owners_;
    std::unique_ptr<std::atomic<uint8_t>[]> replaced_;
    std::unique_ptr<std::atomic<uint8_t>[]> recycled_; // 1 while the live index was handed out from free_ (Publish)
    std::unique_ptr<std::atomic<uint8_t>[]> storage_twin_;
    std::atomic<uint32_t> storage_twin_count_{0};
    std::unique_ptr<std::atomic<uint64_t>[]> slot_gen_;
    struct GuestRange {
        uint64_t begin = 0;
        uint64_t end = 0;
    };
    // Lock-free read-mostly sorted/coalesced half-open interval set: readers validate an inline atomic mirror via a
    // C++20 atomic-payload seqlock (zero locks and zero atomic writes in steady state), falling back to a shared_mutex
    // binary search only when > kInlineCap disjoint intervals exist or a writer is actively publishing.
    struct alignas(64) LockFreeRangeSet {
        static constexpr uint32_t kInlineCap = 64;
        static constexpr uint32_t kMaxSpin = 64;
        struct AtomicRange {
            std::atomic<uint64_t> begin{0};
            std::atomic<uint64_t> end{0};
        };
        mutable std::shared_mutex mu;
        std::vector<GuestRange> ranges; // sorted, strictly disjoint, non-touching; guarded by mu
        std::atomic<uint64_t> seq{0};   // even = stable, odd = writer publishing inline mirror
        std::atomic<uint32_t> count{0};
        std::atomic<bool> has_overflow{false};
        std::atomic<uint64_t> min_begin{UINT64_MAX};
        std::atomic<uint64_t> max_end{0};
        AtomicRange inline_ranges[kInlineCap];

        void publish_locked() noexcept;
        bool overlaps(uint64_t lo, uint64_t hi) const noexcept;
        bool contains_range(uint64_t lo, uint64_t hi) const noexcept;
        void collect_overlaps(uint64_t lo, uint64_t hi, GuestRange* inline_out, size_t& inline_n,
                              std::vector<GuestRange>& overflow_out) const;
        bool add(uint64_t lo, uint64_t hi);
        void subtract(uint64_t lo, uint64_t hi);
        void clear();
    };
    // Lock-free read-mostly uint64_t set for volatile guest slot VAs: open-addressed atomic table for the first 2,048
    // slots (zero locks and zero atomic writes on reads), spilling to a shared_mutex unordered_set beyond that.
    struct alignas(64) LockFreeUint64Set {
        static constexpr size_t kFastCap = 4096;
        static constexpr size_t kFastMask = kFastCap - 1;
        static constexpr size_t kMaxFastEntries = kFastCap / 2;

        LockFreeUint64Set() : table(std::make_unique<std::atomic<uint64_t>[]>(kFastCap)) {}

        static size_t hash_u64(uint64_t key) noexcept {
            key ^= key >> 30;
            key *= 0xbf58476d1ce4e5b9ull;
            key ^= key >> 27;
            key *= 0x94d049bb133111ebull;
            key ^= key >> 31;
            return size_t(key);
        }

        bool contains(uint64_t key) const noexcept;
        void insert(uint64_t key);
        void clear();

        mutable std::shared_mutex mu;
        std::unique_ptr<std::atomic<uint64_t>[]> table;
        std::unordered_set<uint64_t> overflow;
        size_t fast_count = 0; // guarded by mu
        std::atomic<uint32_t> total_count{0};
        std::atomic<bool> has_overflow{false};
        std::atomic<uint64_t> clear_gen{0}; // even = stable, odd = clear() in progress
    };
    struct RecordingWitnessEntry {
        std::vector<RecordingImageWitness> witnesses;
    };
    // Per-recording witness state sharded by rec_key across 64 cache-line-aligned shards so concurrent subrender
    // threads and the submit worker never serialize on unrelated recordings.
    static constexpr size_t kWitnessShards = 64;
    struct alignas(64) WitnessShard {
        mutable std::mutex mutex;
        std::unordered_map<const void*, RecordingWitnessEntry> map;
    };
    static size_t witness_shard_index(const void* rec_key) noexcept {
        uint64_t x = reinterpret_cast<uintptr_t>(rec_key);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        return size_t(x & (kWitnessShards - 1));
    }
    LockFreeRangeSet guest_heap_ranges_;
    LockFreeRangeSet gpu_written_ranges_;
    LockFreeUint64Set volatile_slots_;
    WitnessShard witness_shards_[kWitnessShards];
    std::atomic<uint32_t> recording_witness_count_{0};
    std::atomic<uint64_t> submit_witness_mismatches_{0};
    mutable std::mutex mutex_;
    std::vector<uint32_t> free_;      // reusable now
    std::deque<PendingSlot> pending_; // recycle_serial ascending
    std::vector<uint8_t> null_image_bytes_;
    // Pending + in-flight GPU replacement rebinds and recycled-slot initial publishes per slot (written under mutex_,
    // read lock-free). `release_image` defers poisoning/recycling until both reach 0.
    std::unique_ptr<std::atomic<uint32_t>[]> rebind_inflight_;
    std::unique_ptr<std::atomic<uint32_t>[]> publish_inflight_;
    std::unique_ptr<std::atomic<uint64_t>[]> alloc_gen_; // bumped on add_image & release_image (under mutex_)
    std::vector<uint64_t> last_rebind_seq_;              // under mutex_: monotonic update_seq per live allocation
    std::vector<uint8_t> deferred_release_;              // under mutex_: release_image deferred until pins==0
    std::vector<uint8_t> deferred_release_skip_poison_;  // under mutex_: GPU already wrote null; skip host poison
    void enqueue_deferred_release(uint32_t index, uint64_t retire_serial, uint64_t recycle_serial,
                                  bool skip_poison = false);
    std::vector<uint64_t> deferred_release_serial_; // under mutex_: max after_serial for deferred release
    uint32_t image_capacity_limit_ = 0;             // under mutex_: 0 = full image_capacity_ (tests)
    uint32_t next_image_ = 1;
    uint32_t released_ = 0;
    uint32_t next_sampler_ = 1;
    std::atomic<uint64_t> quarantine_serials_{0};
    std::atomic<uint64_t> quarantine_emergency_drains_{0};
    std::atomic<uint64_t> quarantine_emergency_reclaimed_{0};
    std::atomic<uint64_t> total_releases_{0};
};

inline bool DescriptorHeapStore::has_unwitnessable_slots() const noexcept {
    const uint64_t s = gpu_written_ranges_.seq.load(std::memory_order_acquire);
    if (__builtin_expect((s & 1u) != 0 || gpu_written_ranges_.count.load(std::memory_order_relaxed) != 0, 0))
        return true;
    return volatile_slots_.total_count.load(std::memory_order_acquire) != 0;
}

inline bool DescriptorHeapStore::is_guest_slot_unwitnessable(uint64_t guest_slot_va, uint64_t bytes) const noexcept {
    if (__builtin_expect(!guest_slot_va || !has_unwitnessable_slots(), 1))
        return false;
    return is_guest_slot_unwitnessable_slow(guest_slot_va, bytes);
}

} // namespace host::gfx
