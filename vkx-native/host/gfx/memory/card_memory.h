#pragma once

// The one owner of the host's Vulkan memory. Every vkAllocateMemory of the graphics layer and of this component goes
// through allocate(), with the class of what it holds; the class sets the residency priority, and the ledger counts
// bytes per class, so a run can say what it holds on the card against what the driver says the process uses
// (VK_EXT_memory_budget). What of ours the driver paged to system memory (pageable device-local memory) the ledger
// reports as `not resident`, at least: where heapUsage counts what is resident (Linux), our bytes above it; under
// WDDM, where heapUsage counts every device-local allocation whether resident or not (RTX 5090, NVIDIA 617.42: 16 GiB
// demoted to system memory left heapUsage at card_bytes), our bytes past heapBudget, the most WDDM keeps resident.
// On amdgpu, where heapUsage counts what the process allocated and never moves on a page-out, the kernel's own count of
// this process's evicted VRAM (amdgpu_sampler.h) stands in, beside the card's VRAM and GTT use.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/memory/amdgpu_sampler.h"
#include "os/thread.h"
#include "os/thread_safety.h"

namespace host::gfx::memory {

enum class MemClass : uint8_t {
    Pages,    // ArenaHeap blocks holding the pages of game buffers (geometry, BVH, constants)
    Texture,  // images whose pixels come from game bytes (detiled), kept while the game keeps them
    Streamed, // the same over the streaming arena: textures the game streams in and out
    Target,   // render targets, depth and UAV images, and the pools they are placed in
    Shared, // game ranges the CPU and GPU both use: placed ReBAR (tier 2) and card mirrors of CPU-read ranges (tier 3)
    Internal, // the layer's own tables, heaps, scratch and staging
    SysMem,   // host system memory the GPU reads over PCIe, never on the card: the host's own cached blocks, ArenaHeap
              // spill slabs and the detile zero page; host-pointer imports only on unified-memory devices and Windows
};
inline constexpr size_t kMemClasses = 7;
const char* mem_class_name(MemClass);
// The residency priority of a class's device-local memory (VK_EXT_memory_priority): what the driver keeps on the
// card longest when it must page. Least harm first: streamed textures (the game re-streams them), then textures it
// keeps, then the pages of game buffers (geometry, BVH, constants: read every frame), then render targets, shared
// ranges and the layer's own (written and read every frame, or read by every program).
float mem_class_priority(MemClass);

class CardMemory {
  public:
    // Resources whose guest addresses or descriptors can be consumed by graphics, compute, or transfer queue families.
    void set_queue_families(uint32_t graphics, uint32_t compute, uint32_t transfer = UINT32_MAX) {
        family_count_ = 0;
        auto push = [&](uint32_t f) {
            if (f == UINT32_MAX)
                return;
            for (uint32_t i = 0; i < family_count_; ++i)
                if (families_[i] == f)
                    return;
            families_[family_count_++] = f;
        };
        push(graphics);
        push(compute);
        push(transfer);
    }
    template <class CreateInfo> void share_between_queues(CreateInfo& info) const {
        if (family_count_ > 1) {
            info.sharingMode = VK_SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = family_count_;
            info.pQueueFamilyIndices = families_.data();
        }
    }
    struct HeapSample {
        uint64_t usage = 0;  // the driver's heapUsage of the main device-local heap (this process)
        uint64_t budget = 0; // its heapBudget, less the share kept free for the driver (driver_sample)
        bool valid = false;
        uint64_t driver_budget = 0; // heapBudget as the driver reported it (0: same as `budget`)
        uint64_t raw_budget() const noexcept { return driver_budget ? driver_budget : budget; }
    };
    // Video memory vkx leaves unused under the driver's budget, for the driver's own allocations: a sixteenth of the
    // budget, at most kDriverReserveCap. Public issue 31 (RTX 5070 12 GB, driver 621.73.03): with vkx's steering
    // aiming at the budget itself, usage reached 37 MiB under it, the kernel then failed to map the driver's own
    // objects (dmaAllocMapping "can't update VA space") and a driver worker thread crashed on a null object.
    static constexpr uint64_t kDriverReserveCap = 384ull << 20;
    static constexpr uint64_t driver_reserve_of(uint64_t driver_budget, uint64_t cap) noexcept {
        return std::min<uint64_t>(cap, driver_budget / 16);
    }
    // The sample every budget decision reads: `budget` is the driver's figure less driver_reserve_of().
    static constexpr HeapSample driver_sample(uint64_t usage, uint64_t driver_budget, uint64_t cap) noexcept {
        const uint64_t keep = driver_reserve_of(driver_budget, cap);
        return HeapSample{usage, driver_budget - keep, driver_budget > 0, driver_budget};
    }
    // Whether `bytes` more on top of `base` (max(heapUsage, ours)) and `reserved` reaches into the kept share.
    static constexpr bool driver_reserve_crossed(const HeapSample& h, uint64_t base, uint64_t reserved,
                                                 uint64_t bytes) noexcept {
        if (!h.valid || h.raw_budget() == h.budget)
            return false;
        const uint64_t need = base + reserved;
        return need > h.budget || bytes > h.budget - need;
    }
    // At least this much of ours (`card` bytes on the main device-local heap) is not resident there. Resident-usage
    // drivers: what heapUsage leaves out, trusted only when `usage_covers` (queried after every current allocation, so
    // a fresh allocation against a stale heapUsage is not taken for a page-out). Logical-usage drivers (WDDM): what of
    // ours lies past heapBudget. Allocations queued for an async free are left out either way. `evicted`: the kernel's
    // count of this process's VRAM held elsewhere (amdgpu fdinfo), at most `card` of it taken as ours; 0 without one.
    static uint64_t not_resident_of(const HeapSample& h, uint64_t card, uint64_t pending_free, bool usage_is_logical,
                                    bool usage_covers, uint64_t evicted = 0) noexcept {
        if (!h.valid)
            return 0;
        uint64_t gap = 0;
        if (usage_is_logical) {
            // Paging starts past the driver's own budget, not past the share vkx keeps free under it.
            const uint64_t effective = h.usage > card ? h.usage : card;
            const uint64_t budget = h.raw_budget();
            if (effective > budget)
                gap = effective - budget < card ? effective - budget : card;
        } else {
            if (usage_covers && card > h.usage)
                gap = card - h.usage;
            const uint64_t ev = evicted < card ? evicted : card;
            if (ev > gap)
                gap = ev;
        }
        return gap > pending_free ? gap - pending_free : 0;
    }
    enum class PressureEvent : uint8_t {
        EnterPressure,
        ExitPressure,
        NewPeakNotResident,
        NewPeakOverBudget,
        NewPeakCardBytes,
        BudgetDrop,
    };
    struct PressureSample {
        uint64_t t_ns = 0;               // CLOCK_MONOTONIC timestamp
        uint64_t census_seq = 0;         // monotonic census event sequence captured lock-free at observation
        uint64_t heap_sample_age_ns = 0; // age of driver heap sample when recorded
        uint64_t heap_usage = 0;
        uint64_t heap_budget = 0;
        uint64_t card_bytes = 0;
        uint64_t pending_free_bytes = 0;
        uint64_t reserved_bytes = 0;
        uint64_t not_resident_bytes = 0;
        uint64_t over_budget_bytes = 0;
        std::array<uint64_t, kMemClasses> device_bytes{}; // main device-local heap bytes per class
        std::array<uint64_t, kMemClasses> all_bytes{};    // all-heap bytes per class (context)
        uint64_t slab_used_bytes = 0;
        uint64_t slab_alloc_bytes = 0;
        uint64_t slab_dedicated_bytes = 0;
        uint64_t streamed_slab_used_bytes = 0;
        uint64_t streamed_slab_alloc_bytes = 0;
        PressureEvent event = PressureEvent::EnterPressure;
    };
    static constexpr size_t kPressureRingCapacity = 64;
    static constexpr uint64_t kDefaultOptionalHeadroom = UINT64_MAX;

    struct PressureState {
        bool valid = false;
        bool under_pressure = false; // effective + trigger_headroom > budget || not_resident > 0
        bool near_pressure = false;  // effective + target_headroom > budget
        uint64_t budget = 0;
        uint64_t effective_usage = 0; // max(usage, card_bytes) + reserved_bytes
        uint64_t available_bytes = 0; // budget > effective_usage ? budget - effective_usage : 0
    };

    // RAII reservation for optional device-local heap growth (e.g., speculative multi-image slabs).
    // Automatically refunds on destruction or allocation failure; atomically transfers to card_bytes on success
    // via allocate_with_reservation().
    class OptionalReservation {
      public:
        OptionalReservation() = default;
        OptionalReservation(const OptionalReservation&) = delete;
        OptionalReservation& operator=(const OptionalReservation&) = delete;
        OptionalReservation(OptionalReservation&& other) noexcept : card_(other.card_), bytes_(other.bytes_) {
            other.card_ = nullptr;
            other.bytes_ = 0;
        }
        OptionalReservation& operator=(OptionalReservation&& other) noexcept {
            if (this != &other) {
                release();
                card_ = other.card_;
                bytes_ = other.bytes_;
                other.card_ = nullptr;
                other.bytes_ = 0;
            }
            return *this;
        }
        ~OptionalReservation() { release(); }

        explicit operator bool() const noexcept { return card_ != nullptr; }
        uint64_t bytes() const noexcept { return bytes_; }
        void release() noexcept;

      private:
        friend class CardMemory;
        OptionalReservation(CardMemory* card, uint64_t bytes) : card_(card), bytes_(bytes) {}
        CardMemory* card_ = nullptr;
        uint64_t bytes_ = 0;
    };

    struct Ledger {
        std::array<uint64_t, kMemClasses> bytes{}, count{};
        std::array<uint64_t, kMemClasses> device_bytes{};              // main device-local heap only, per class
        std::array<uint64_t, kMemClasses> pending_free_device_bytes{}; // queued free_async() on device heap, per class
        // Device-heap frees whose vkFreeMemory already finished AFTER `heap` was sampled (`free_id >
        // heap_covers_free_seq`): still counted in `heap.usage`, so streaming attribution keeps them until the next
        // memory-properties probe covers them.
        std::array<uint64_t, kMemClasses> freed_after_probe_device_bytes{};
        uint64_t card_bytes = 0;         // ours in the main device-local heap, all classes
        uint64_t pending_free_bytes = 0; // ours queued via free_async(), not yet freed by vkFreeMemory
        uint64_t free_enqueued_seq = 0;  // monotonic free_id of device-heap frees initiated
        uint64_t heap_covers_free_seq =
            0;                        // contiguous completed watermark: every free_id <= this finished before `heap`
        uint64_t reserved_bytes = 0;  // outstanding optional-growth reservations on device heap
        uint64_t peak_card_bytes = 0; // exact sampled high-water of card_bytes
        uint64_t peak_not_resident_bytes = 0; // exact sampled high-water of not_resident()
        uint64_t peak_over_budget_bytes = 0;  // exact sampled high-water of over_budget()
        uint64_t peak_reserved_bytes = 0;
        HeapSample heap;
        bool usage_is_logical = false; // heapUsage counts allocations, not residency (WDDM)
        amdgpu::Sample amd;            // the kernel's figures on amdgpu (amd.valid false elsewhere)
        bool amd_steer = false;        // set_amdgpu_steer(): the kernel's figures steer, not only report
        // Ours on the card the driver does not hold there: at least this much was paged out (not_resident_of). What
        // the steering reads: the amdgpu eviction count is in it only with `amd_steer`.
        uint64_t not_resident() const {
            return not_resident_of(heap, card_bytes, pending_free_bytes, usage_is_logical, /*usage_covers=*/true,
                                   amd_steer && amd.valid ? amd.evicted : 0);
        }
        // The same with the amdgpu eviction count always in it: what reports (the HUD) show.
        uint64_t paged_out() const {
            return not_resident_of(heap, card_bytes, pending_free_bytes, usage_is_logical, /*usage_covers=*/true,
                                   amd.valid ? amd.evicted : 0);
        }
        // GTT use past amdgpu::gtt_deficit()'s limits, with `amd_steer` only.
        uint64_t gtt_deficit() const { return amd_steer ? amdgpu::gtt_deficit(amd) : 0; }
        // What the budget steering treats as memory the card is short of: paged out, or GTT short.
        uint64_t steer_short() const { return std::max(not_resident(), gtt_deficit()); }
        uint64_t over_budget() const {
            if (!heap.valid)
                return 0;
            const uint64_t effective = card_bytes > heap.usage ? card_bytes : heap.usage;
            return effective > heap.budget ? effective - heap.budget : 0;
        }
    };

    ~CardMemory();

    // `priority`: VK_EXT_memory_priority is enabled on the device; `budget`: VK_EXT_memory_budget is.
    void init(VkPhysicalDevice physical_device, VkDevice device, bool priority, bool budget) HOST_EXCLUDES(mu_);
    void set_zero_initialize_memory(bool enabled) noexcept { zero_init_memory_ = enabled; }
    // Caps the video memory kept free for the driver (driver_reserve_of); 0, the default, keeps none. Set before the
    // first heap sample: a sample already cached keeps its budget until the next refresh.
    void set_driver_reserve_cap(uint64_t bytes) noexcept { driver_reserve_cap_.store(bytes, std::memory_order_release); }
    uint64_t driver_reserve_cap() const noexcept { return driver_reserve_cap_.load(std::memory_order_acquire); }
    // True when a device-local allocation of `bytes` in `memory_type` would take vkx's usage into the share kept free
    // for the driver. Callers with a system-memory fallback take it instead of calling the driver. Reads the cached
    // heap sample; false without a sample, without a reserve, or for host-only types.
    bool crosses_driver_reserve(uint32_t memory_type, uint64_t bytes) const HOST_EXCLUDES(mu_);
    bool zero_initialize_memory() const noexcept { return zero_init_memory_; }
    void start_async_free() HOST_EXCLUDES(mu_, free_mu_);
    void stop_async_free() HOST_EXCLUDES(mu_, free_mu_, driver_alloc_mu_);
    void flush_async_frees() HOST_EXCLUDES(free_mu_);

    // vkAllocateMemory for an allocation of class `cls`. Chains the class's priority on device-local types unless
    // the caller chained its own.
    VkResult allocate(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out)
        HOST_EXCLUDES(mu_, driver_alloc_mu_);
    // Same as allocate(), requesting VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT when
    // VK_EXT_zero_initialize_device_memory is enabled on the device (falls back to standard allocate() otherwise;
    // caller checks zero_initialize_memory()).
    VkResult allocate_zeroed(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out)
        HOST_EXCLUDES(mu_, driver_alloc_mu_);
    // Reserve optional device-local heap growth against max(heapUsage, card_bytes) + reserved + proposed + headroom.
    // Host-only memory types (not on device_heap_) always succeed with 0 device-heap bytes reserved.
    OptionalReservation try_reserve_optional(uint32_t memory_type, uint64_t proposed_bytes,
                                             uint64_t headroom_bytes = kDefaultOptionalHeadroom) HOST_EXCLUDES(mu_);
    // Execute vkAllocateMemory backed by an active OptionalReservation: atomically transfers the reservation into
    // card_bytes on success, or refunds it immediately on failure. When `cancel_before_alloc` is supplied, it is
    // checked after acquiring `driver_alloc_mu_` and immediately before `vkAllocateMemory`; if it returns true, the
    // reservation is released without issuing a driver allocation or logging an error, and VK_NOT_READY is returned.
    VkResult allocate_with_reservation(MemClass cls, const VkMemoryAllocateInfo& info, OptionalReservation& res,
                                       VkDeviceMemory* out, bool (*cancel_before_alloc)(void*) = nullptr,
                                       void* cancel_ctx = nullptr) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    // Convenience: try_reserve_optional() + allocate_with_reservation(). Returns VK_ERROR_OUT_OF_DEVICE_MEMORY when
    // headroom is insufficient (never calls vkAllocateMemory).
    VkResult allocate_optional(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out,
                               uint64_t headroom_bytes = kDefaultOptionalHeadroom) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    // Updates residency priority via VK_EXT_pageable_device_local_memory (`vkSetDeviceMemoryPriorityEXT`) when
    // available. Returns false (no-op) when the extension entry point is unavailable or `memory` is null.
    bool set_memory_priority(VkDeviceMemory memory, float priority) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    bool dynamic_memory_priority() const noexcept { return set_memory_priority_ != nullptr; }
    uint64_t priority_update_count() const noexcept { return priority_updates_.load(std::memory_order_relaxed); }
    uint64_t max_single_device_alloc_bytes() const noexcept {
        return (nvidia_ && device_heap_size_ > 0) ? (device_heap_size_ * 7ull) / 8ull : UINT64_MAX;
    }
    bool is_nvidia() const noexcept { return nvidia_; }
    // Stops loudly (DIAG_FATAL + abort) if a forked child process tries to allocate, import, or free Vulkan memory
    // on the parent's VkDevice — on NVIDIA, RM allocation ioctls from a forked child corrupt the parent's driver state.
    void assert_same_process(const char* op, MemClass cls = MemClass::Internal, uint64_t bytes = 0) const;
    uint32_t owner_pid() const noexcept { return owner_pid_; }
    // heapUsage counts device-local allocations whether resident or not: a WDDM driver (one reporting a device LUID,
    // which only Windows drivers do). Residency is then read against heapBudget (not_resident_of).
    bool usage_is_logical() const noexcept { return usage_is_logical_.load(std::memory_order_acquire); }
    uint64_t device_heap_size() const noexcept { return device_heap_size_; }
    // The amdgpu sampler (Linux, Radeon, VK_EXT_pci_bus_info): set up by init(), sampled with the driver's heap figures
    // (at most every 250 ms). Its eviction count and GTT use steer the budget only after set_amdgpu_steer(true);
    // otherwise they are reported (ledger().amd, ledger().paged_out()) and nothing else.
    bool has_amdgpu_sampler() const noexcept { return amd_ != nullptr; }
    const amdgpu::Sampler* amdgpu_sampler() const noexcept { return amd_.get(); }
    void set_amdgpu_steer(bool on) noexcept { amd_steer_.store(on, std::memory_order_release); }
    bool amdgpu_steer() const noexcept { return amd_steer_.load(std::memory_order_acquire); }
    // Tests only: replaces the sampler (null: none); its samples are taken at the next heap refresh.
    void set_amdgpu_sampler_for_test(std::unique_ptr<amdgpu::Sampler> s) noexcept { amd_ = std::move(s); }

    // One host-pointer import (VK_EXT_external_memory_host): `bytes` of this process's memory at `host`, for a buffer
    // whose memory requirements allow `type_bits`.
    struct HostImport {
        const char* site = ""; // the caller, named in events
        void* host = nullptr;
        uint64_t bytes = 0;
        uint32_t type_bits = 0;               // the buffer's memoryTypeBits
        uint32_t preferred_type = UINT32_MAX; // taken when the pointer and the buffer allow it
        bool trial = false;                   // a capability probe: its refusal is the answer, not an event
    };
    // Imports `in` as MemClass::SysMem with VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, into the preferred type, else a
    // HOST_VISIBLE|HOST_COHERENT|HOST_CACHED type, else a HOST_VISIBLE|HOST_COHERENT one. A refusal (the pointer query,
    // no type, the import) emits gfx.host_import_refused with whether the whole range was committed read-write then;
    // the first refusal of a type an earlier import took also gfx.host_import_poisoned (the device stopped importing
    // it: NVIDIA WDDM 617.42 after an import of uncommitted or protected pages).
    VkResult import_host(const HostImport& in, VkDeviceMemory* out, uint32_t* out_type = nullptr)
        HOST_EXCLUDES(mu_, driver_alloc_mu_);
    bool can_import_host() const noexcept { return get_host_ptr_props_ != nullptr; }

    // vkFreeMemory of an allocation made here (null: nothing).
    void free(VkDeviceMemory memory) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    // Updates the card ledger synchronously and offloads vkDestroyBuffer + vkFreeMemory (+ optional post-free cleanup
    // callback invoked strictly after vkFreeMemory returns) to the async free worker (off GpuMemory::mu and off the
    // submit thread). Falls back to synchronous free if the worker is not running.
    void free_async(VkDeviceMemory memory, VkBuffer buffer = VK_NULL_HANDLE, std::function<void()> on_freed = {})
        HOST_EXCLUDES(mu_, free_mu_, driver_alloc_mu_);
    bool on_free_worker() const noexcept;
    double free_worker_cpu_ms() const HOST_EXCLUDES(free_mu_);
    uint64_t async_free_count() const noexcept { return async_frees_.load(std::memory_order_relaxed); }

    // The driver's live figures for the main device-local heap. Seeded during init() / start_async_free(); when the
    // async free worker is active, refreshed purely in the background (never calls vkGetPhysicalDeviceMemoryProperties2
    // synchronously on caller threads). Without the async free worker, cached with a 100 ms TTL.
    HeapSample device_heap() const HOST_EXCLUDES(mu_);
    PressureState pressure_state() const HOST_EXCLUDES(mu_);
    // Lock-free cached pressure level updated on every heap sample observation: 0=normal, 1=tight, 2=critical.
    uint8_t pressure_level_hint() const noexcept { return pressure_level_.load(std::memory_order_acquire); }
    // Lock-free cached acute-pressure flag: true iff in_pressure_ || not_resident > 0 || avail < trigger_headroom.
    bool under_pressure_hint() const noexcept { return under_pressure_hint_.load(std::memory_order_acquire); }
    bool has_heap_probe_for_test() const noexcept { return has_heap_probe_.load(std::memory_order_acquire); }
    uint64_t card_bytes() const HOST_EXCLUDES(mu_);
    uint64_t pending_free_bytes() const HOST_EXCLUDES(mu_);
    uint64_t free_enqueued_seq() const HOST_EXCLUDES(mu_);
    uint64_t reserved_bytes() const HOST_EXCLUDES(mu_);
    Ledger ledger() const HOST_EXCLUDES(mu_);
    // Bounded ring of pressure transitions and new highs, returned in chronological order.
    std::vector<PressureSample> pressure_history() const HOST_EXCLUDES(mu_);
    uint64_t pressure_event_count() const HOST_EXCLUDES(mu_);
    // Independent retained snapshots for peak not_resident and peak over_budget (never lost to ring wrap).
    std::optional<PressureSample> peak_not_resident_snapshot() const HOST_EXCLUDES(mu_);
    std::optional<PressureSample> peak_over_budget_snapshot() const HOST_EXCLUDES(mu_);
    uint64_t init_time_ns() const noexcept { return init_ns_; }
    // Lock-free monotonic sequence and peak generation counters for opt-in placed VRAM census alignment (zero overhead
    // when census is unset; never acquires any lock or nests callbacks under CardMemory::mu_).
    uint64_t next_census_seq() noexcept { return census_seq_.fetch_add(1, std::memory_order_acq_rel) + 1; }
    uint64_t current_census_seq() const noexcept { return census_seq_.load(std::memory_order_acquire); }
    uint64_t peak_not_resident_gen() const noexcept { return peak_not_resident_gen_.load(std::memory_order_acquire); }
    uint64_t peak_over_budget_gen() const noexcept { return peak_over_budget_gen_.load(std::memory_order_acquire); }
    // Lock-free occupancy update from ImageHeap for pressure ring context (never acquires ImageHeap locks).
    void note_slab_occupancy(uint64_t used_bytes, uint64_t alloc_bytes, uint64_t dedicated_bytes,
                             uint64_t streamed_used_bytes = 0, uint64_t streamed_alloc_bytes = 0) noexcept;
    bool is_device_heap_type(uint32_t memory_type) const noexcept {
        return memory_type < props_.memoryTypeCount && props_.memoryTypes[memory_type].heapIndex == device_heap_;
    }
    uint32_t device_heap_index() const { return device_heap_; }
    const VkPhysicalDeviceMemoryProperties& properties() const { return props_; }

    // Tests only: replaces the driver's (heapUsage, heapBudget), as a driver whose heapUsage counts residency or, with
    // `usage_is_logical`, allocations (WDDM); null restores the query and the device's own model.
    void set_heap_probe_for_test(std::function<std::pair<uint64_t, uint64_t>()> probe, bool usage_is_logical = false)
        HOST_EXCLUDES(mu_);
    // Tests only: invoked on the async free worker outside every lock right before destroying a batch.
    void set_async_free_hook_for_test(std::function<void()> hook) HOST_EXCLUDES(free_mu_);
    // Tests only: invoked right before vkAllocateMemory (is_free=false) / vkFreeMemory (is_free=true), inside
    // driver_alloc_mu_ when device_local is true.
    void set_driver_alloc_hook_for_test(std::function<void(bool is_free, bool device_local)> hook) HOST_EXCLUDES(mu_);
    // Tests only: if returning true right before vkAllocateMemory, forces VK_ERROR_OUT_OF_DEVICE_MEMORY.
    void set_alloc_fail_hook_for_test(std::function<bool(MemClass, uint64_t)> hook) HOST_EXCLUDES(mu_);
    // Tests only: adds synthetic device-heap card_bytes without allocating real VRAM (0 restores normal).
    void set_card_bytes_offset_for_test(uint64_t extra_card_bytes) HOST_EXCLUDES(mu_);
    // Tests only: resets peak high-water counters and pressure ring history.
    void reset_pressure_telemetry_for_test() HOST_EXCLUDES(mu_);
    // Tests only: this card's clock (the budget sample's age and its 100 ms TTL) reads `ns` instead of the monotonic
    // clock; 0 restores it. Set before init() so the seeded sample is stamped by the same clock.
    void set_clock_for_test(uint64_t ns) noexcept { clock_for_test_.store(ns, std::memory_order_release); }
    uint64_t clock_now_ns() const noexcept { return now_ns(); }
    // Tests only: count of driver vkGetPhysicalDeviceMemoryProperties2 queries performed synchronously on caller
    // threads vs asynchronously on the free worker thread (excludes init/start_async_free/test-teardown seeding).
    uint64_t sync_budget_query_count_for_test() const noexcept {
        return sync_budget_queries_.load(std::memory_order_acquire);
    }
    uint64_t bg_budget_query_count_for_test() const noexcept {
        return bg_budget_queries_.load(std::memory_order_acquire);
    }
    void reset_budget_query_counts_for_test() noexcept {
        sync_budget_queries_.store(0, std::memory_order_release);
        bg_budget_queries_.store(0, std::memory_order_release);
    }

    // Internal fork hooks registered via os::at_fork while the async free worker is active.
    // POSIX pthread_atfork acquires locks in prepare() and releases them in separate parent()/child() callbacks.
    void atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS;
    void atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS;
    void atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS;

  private:
    struct Untracked {
        bool device_local = true;
        bool card = false;
        uint64_t bytes = 0;
        MemClass cls = MemClass::Internal;
    };
    Untracked untrack_locked(VkDeviceMemory memory) HOST_REQUIRES(mu_);
    void free_driver_memory(VkDeviceMemory memory, bool device_local) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    void free_worker_loop() HOST_EXCLUDES(mu_, free_mu_, driver_alloc_mu_);
    void release_reservation(uint64_t bytes) noexcept HOST_EXCLUDES(mu_);
    // Emits gfx.vk_alloc_failed for a refused vkAllocateMemory (not host-pointer imports: import_host reports those).
    void report_alloc_failed(MemClass cls, const VkMemoryAllocateInfo& info, VkResult r, const char* why) const
        HOST_EXCLUDES(mu_);
    VkResult allocate_impl(MemClass cls, const VkMemoryAllocateInfo& info, OptionalReservation* res,
                           VkDeviceMemory* out, bool zero_init = false, bool (*cancel_before_alloc)(void*) = nullptr,
                           void* cancel_ctx = nullptr) HOST_EXCLUDES(mu_, driver_alloc_mu_);
    uint64_t effective_card_bytes_locked() const noexcept HOST_REQUIRES(mu_) {
        return card_bytes_ + synthetic_card_offset_;
    }
    bool free_worker_active() const noexcept;
    bool try_get_cached_heap_locked(HeapSample& out, uint64_t& seq_before, uint64_t& free_done_before,
                                    bool& need_probe) const HOST_REQUIRES(mu_);
    HeapSample refresh_driver_heap_unlocked(uint64_t seq_before, uint64_t free_done_before, bool from_worker,
                                            bool count_query = true) const HOST_EXCLUDES(mu_);
    PressureState compute_pressure_state_locked(const HeapSample& h, bool usage_covers) const noexcept
        HOST_REQUIRES(mu_);
    void observe_sample_locked(const HeapSample& sample, uint64_t now, uint64_t sample_age_ns,
                               bool usage_covers_allocs) const HOST_REQUIRES(mu_);
    void push_pressure_sample_locked(const PressureSample& s) const HOST_REQUIRES(mu_);
    void init_amdgpu_sampler(uint32_t vendor_id);
    // Takes an amdgpu sample (rate-limited by the sampler) into cached_amd_.
    void sample_amdgpu_unlocked() const HOST_EXCLUDES(mu_);
    // The amdgpu eviction count the pressure figures take: 0 unless steering is on.
    uint64_t steer_evicted_locked() const noexcept HOST_REQUIRES(mu_) {
        return amd_steer_.load(std::memory_order_acquire) && cached_amd_.valid ? cached_amd_.evicted : 0;
    }
    struct PendingFree {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        bool device_local = false;
        bool card = false;
        uint64_t bytes = 0;
        std::function<void()> on_freed;
        MemClass cls = MemClass::Internal;
        uint64_t free_id = 0;
    };
    struct UnprobedFree {
        uint64_t free_id = 0;
        MemClass cls = MemClass::Internal;
        uint64_t bytes = 0;
    };
    uint64_t begin_device_free_locked(MemClass cls, uint64_t bytes, bool async_pending) HOST_REQUIRES(mu_);
    void complete_device_free_locked(uint64_t free_id, MemClass cls, uint64_t bytes, bool was_async_pending,
                                     uint64_t now) HOST_REQUIRES(mu_);
    uint64_t contiguous_free_completed_locked() const noexcept HOST_REQUIRES(mu_);
    std::array<uint32_t, 3> families_{UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t family_count_ = 0;
    struct Entry {
        MemClass cls;
        uint64_t bytes;
        bool card;
        bool device_local;
    };
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t owner_pid_ = 0;
    VkPhysicalDeviceMemoryProperties props_{};
    uint32_t device_heap_ = UINT32_MAX;
    uint64_t device_heap_size_ = 0;
    bool priority_ = false, budget_ = false, zero_init_memory_ = false, nvidia_ = false;
    std::atomic<bool> usage_is_logical_{false}; // the model in use
    std::atomic<uint64_t> driver_reserve_cap_{0};
    bool device_usage_is_logical_ = false;      // the device's own
    PFN_vkSetDeviceMemoryPriorityEXT set_memory_priority_ = nullptr;
    std::atomic<uint64_t> priority_updates_{0};
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_ptr_props_ = nullptr;
    std::atomic<uint32_t> imported_types_{0};         // memory types a host-pointer import has taken
    std::atomic<bool> import_poison_reported_{false}; // gfx.host_import_poisoned is said once

    // Serializes device-local vkAllocateMemory / vkFreeMemory calls across threads. Workaround for an NVIDIA driver
    // race (observed on 620.73.04 under VK_EXT_pageable_device_local_memory / VK_EXT_memory_priority) where
    // vkFreeMemory destroys internal VA mapping state across separate driver-lock windows before removing the
    // allocation from the pageable manager, allowing a concurrent vkFreeMemory/vkAllocateMemory to promote or evict
    // the half-freed handle and SIGFPE in page-size division. Host-only allocations (e.g., MemClass::SysMem staging
    // prepin workers) do not take this mutex.
    mutable host::os::CheckedMutex driver_alloc_mu_;

    mutable host::os::CheckedMutex mu_;
    std::unordered_map<VkDeviceMemory, Entry> live_ HOST_GUARDED_BY(mu_);
    std::array<uint64_t, kMemClasses> bytes_ HOST_GUARDED_BY(mu_){};
    std::array<uint64_t, kMemClasses> count_ HOST_GUARDED_BY(mu_){};
    std::array<uint64_t, kMemClasses> device_bytes_ HOST_GUARDED_BY(mu_){};
    std::array<uint64_t, kMemClasses> pending_free_device_bytes_ HOST_GUARDED_BY(mu_){};
    uint64_t card_bytes_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t synthetic_card_offset_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t pending_free_bytes_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t free_enqueued_seq_ HOST_GUARDED_BY(mu_) = 0;
    std::vector<uint64_t>
        inflight_free_ids_ HOST_GUARDED_BY(mu_); // sorted ascending; front()-1 is exact contiguous watermark
    mutable std::vector<UnprobedFree>
        unprobed_frees_ HOST_GUARDED_BY(mu_); // completed frees with free_id > cached_free_completed_seq_
    mutable uint64_t cached_free_completed_seq_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t reserved_bytes_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t peak_card_bytes_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t peak_not_resident_bytes_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t peak_over_budget_bytes_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t peak_reserved_bytes_ HOST_GUARDED_BY(mu_) = 0;
    mutable bool in_pressure_ HOST_GUARDED_BY(mu_) = false;
    mutable uint64_t last_budget_ HOST_GUARDED_BY(mu_) = 0;
    mutable std::array<PressureSample, kPressureRingCapacity> pressure_ring_ HOST_GUARDED_BY(mu_){};
    mutable size_t pressure_ring_head_ HOST_GUARDED_BY(mu_) = 0;
    mutable size_t pressure_ring_count_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t pressure_event_count_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t init_ns_ = 0;
    mutable bool has_peak_not_resident_snapshot_ HOST_GUARDED_BY(mu_) = false;
    mutable PressureSample peak_not_resident_snapshot_ HOST_GUARDED_BY(mu_){};
    mutable bool has_peak_over_budget_snapshot_ HOST_GUARDED_BY(mu_) = false;
    mutable PressureSample peak_over_budget_snapshot_ HOST_GUARDED_BY(mu_){};
    std::atomic<uint64_t> census_seq_{0};
    mutable std::atomic<uint64_t> peak_not_resident_gen_{0};
    mutable std::atomic<uint64_t> peak_over_budget_gen_{0};
    mutable std::atomic<uint8_t> pressure_level_{0};
    mutable std::atomic<bool> under_pressure_hint_{false};
    std::atomic<uint64_t> slab_used_bytes_{0};
    std::atomic<uint64_t> slab_alloc_bytes_{0};
    std::atomic<uint64_t> slab_dedicated_bytes_{0};
    std::atomic<uint64_t> streamed_slab_used_bytes_{0};
    std::atomic<uint64_t> streamed_slab_alloc_bytes_{0};
    std::function<std::pair<uint64_t, uint64_t>()> probe_ HOST_GUARDED_BY(mu_);
    std::atomic<bool> has_heap_probe_{false};
    std::function<void(bool is_free, bool device_local)> driver_alloc_hook_for_test_ HOST_GUARDED_BY(mu_);
    std::atomic<bool> has_driver_alloc_hook_{false};
    std::function<bool(MemClass, uint64_t)> alloc_fail_hook_for_test_ HOST_GUARDED_BY(mu_);
    std::atomic<bool> has_alloc_fail_hook_{false};
    mutable HeapSample cached_ HOST_GUARDED_BY(mu_);
    std::unique_ptr<amdgpu::Sampler> amd_;
    std::atomic<bool> amd_steer_{false};
    mutable amdgpu::Sample cached_amd_ HOST_GUARDED_BY(mu_);
    mutable uint64_t cached_ns_ HOST_GUARDED_BY(mu_) = 0;
    uint64_t alloc_seq_ HOST_GUARDED_BY(mu_) = 0;
    mutable uint64_t cached_alloc_seq_ HOST_GUARDED_BY(mu_) = 0;
    mutable std::atomic<bool> heap_dirty_{false};
    mutable std::atomic<uint64_t> sync_budget_queries_{0};
    mutable std::atomic<uint64_t> bg_budget_queries_{0};

    mutable host::os::CheckedMutex free_mu_;
    mutable std::condition_variable free_cv_;
    std::condition_variable free_done_cv_;
    std::vector<PendingFree> free_queue_ HOST_GUARDED_BY(free_mu_);
    bool free_inflight_ HOST_GUARDED_BY(free_mu_) = false;
    bool free_stop_ HOST_GUARDED_BY(free_mu_) = false;
    bool free_running_ HOST_GUARDED_BY(free_mu_) = false;
    std::atomic<uint32_t> free_pid_{0};
    os::JoinableThread free_thread_ HOST_GUARDED_BY(free_mu_);
    uint32_t free_tid_ HOST_GUARDED_BY(free_mu_) = 0; // the worker's OS thread id, for its CPU time
    std::function<void()> async_free_hook_for_test_ HOST_GUARDED_BY(free_mu_);
    std::atomic<uint64_t> clock_for_test_{0};
    uint64_t now_ns() const noexcept;
    std::atomic<uint64_t> async_frees_{0};
};

// One line for a stop report: bytes per class, ours on the card against the driver's usage and budget, and what of
// ours the driver holds elsewhere.
std::string format_ledger(const CardMemory::Ledger& ledger);
// One line for a stop report: retained peak pressure snapshot (timestamp, driver sample age, heap usage/budget,
// card/not_resident/over_budget, per-MemClass bytes, and ImageHeap slab occupancy/slack).
std::string format_pressure_snapshot(const char* label, const CardMemory::PressureSample& sample, uint64_t init_ns = 0);

} // namespace host::gfx::memory
