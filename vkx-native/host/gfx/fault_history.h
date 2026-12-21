#pragma once

// GPU virtual-address ownership and retirement history for device-lost diagnosis.
//
// Extends the host's existing VK_EXT_device_fault, VK_NV_device_diagnostic_checkpoints,
// VK_EXT_device_address_binding_report, RangeTable, Image, and DescriptorHeapStore paths so that at a GPU fault every
// live AND retired owner of the faulting GPU VA (buffer or image, purpose, guest span, allocation generation,
// descriptor/table generation, queue and serial of last use, and cross-queue completion at bind/unmap/retire) is named
// directly — even after unbind, destruction, VA reuse, or when GpuMemory's lock is held.
//
// Lock discipline: FaultHistory::mutex_ is a strict leaf lock. No method acquires GpuMemory, RangeTable,
// DescriptorHeapStore, or retire_mutex_, nor makes Vulkan calls while holding mutex_.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gfx/memory/gpu_memory.h"
#include "gfx/vk_config.h"

namespace host::gfx {

inline constexpr uint32_t kFaultMaxQueues = 5; // matches VkDeviceContext::kMaxQueues

struct QueueSnapshot {
    uint32_t queue_count = 0;
    uint64_t submitted[kFaultMaxQueues]{};
    uint64_t completed[kFaultMaxQueues]{};
    uint64_t enqueued_ticket = 0;
    uint64_t completed_ticket = 0;
};

struct LastUse {
    uint32_t vk_queue = UINT32_MAX;
    uint32_t rec_id = 0;
    uint64_t vk_serial = 0;
    uint64_t ticket = 0;
    const char* op = nullptr;
};

enum class OwnerKind : uint8_t {
    Buffer = 0,
    Image = 1,
    HostFixed = 2,
    DriverBind = 3,
};

enum class OwnerState : uint8_t {
    Live = 0,
    GuestUnmapped = 1, // unreachable by guest VA (or image last_release called), device backing still retiring
    Retired = 2,       // device VA unmapped / VkBuffer or VkImage destroyed
};

struct RangeOwnerRecord {
    uint64_t alloc_gen = 0;
    uint64_t image_id = 0;
    uint64_t dev_base = 0;
    uint64_t dev_size = 0;
    uint64_t guest_va = 0;
    uint64_t guest_bytes = 0;
    uint64_t vk_handle = 0;
    uint64_t vk_memory = 0;
    uint64_t vk_memory_offset = 0;
    uint64_t table_gen_bind = 0;
    uint64_t table_gen_unmap = 0;
    uint64_t table_gen_retire = 0;
    uint32_t desc_slot = 0;
    uint32_t desc_gen = 0;
    uint64_t bind_seq = 0;
    uint64_t unbind_seq = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t dxgi_format = 0;
    int32_t vk_format = 0;
    uint8_t rt_pool = 0;
    uint8_t sparse = 0;
    OwnerKind kind = OwnerKind::Buffer;
    OwnerState state = OwnerState::Live;
    char purpose[64]{};
    QueueSnapshot at_bind{};
    QueueSnapshot at_guest_unmap{};
    QueueSnapshot at_retire{};
    LastUse last_use{};
    uint64_t last_use_serial[kFaultMaxQueues]{}; // per-queue monotonic high-water vk_serial
};

struct DescriptorSlotRecord {
    uint32_t slot = 0;
    uint32_t slot_gen = 0;
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint64_t guest_bytes = 0;
    uint64_t vk_image = 0;
    uint64_t vk_memory = 0;
    uint64_t released_after_serial = 0;
    uint64_t table_gen_bind = 0;
    uint64_t table_gen_release = 0;
    bool storage = false;
    bool live = true;
    QueueSnapshot at_bind{};
    QueueSnapshot at_release{};
};

struct DriverBindingEvent {
    uint64_t seq = 0;
    uint64_t base = 0;
    uint64_t size = 0;
    uint64_t handle = 0;
    uint32_t binding_type = 0;
    uint32_t flags = 0;
    uint32_t object_type = 0;
    uint64_t owner_alloc_gen = 0;
    uint64_t enqueued_ticket = 0;
    uint64_t completed_ticket = 0;
    uint64_t q0_submitted = 0;
    uint64_t q0_completed = 0;
};

// When the driver bound or unbound a device VA range, and the queues then.
struct BindingStamp {
    uint64_t seq = 0; // 0: no such event seen
    uint64_t q0_submitted = 0;
    uint64_t q0_completed = 0;
    uint64_t enqueued_ticket = 0;
    uint64_t completed_ticket = 0;
};

// The last driver BIND and UNBIND of one device VA range (keyed by base and object type) and what owned it, kept after
// the bounded bindings ring forgets them, so a fault on a VA unmapped long ago still names what last lived there.
struct VaRangeRecord {
    uint64_t base = 0;
    uint64_t size = 0;
    uint64_t handle = 0;
    uint32_t object_type = 0;
    BindingStamp bind{};   // seq == 0: bound before tracking began
    BindingStamp unbind{}; // seq == 0: still bound (as far as the driver reported)
    uint64_t owner_alloc_gen = 0;
    uint64_t image_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t dxgi_format = 0;
    uint8_t rt_pool = 0;
    uint8_t sparse = 0;
    char purpose[64]{};
};

struct FaultQueryResult {
    uint64_t query_lo = 0;
    uint64_t query_hi = 0;
    std::vector<RangeOwnerRecord> owners;     // live + retired owners covering [query_lo, query_hi), sorted by gen
    std::vector<DriverBindingEvent> bindings; // matching driver BIND/UNBIND events (newest up to 32)
    std::vector<VaRangeRecord> va_history;    // every range ever reported over the query, newest event first (<= 8)
    size_t va_history_hits = 0;               // all such ranges (va_history keeps the newest 8)
    size_t va_history_entries = 0;            // ranges the index holds now
    uint64_t va_history_evicted = 0;          // ranges dropped from the index (oldest event first) to bound it
    uint64_t first_binding_seq = 0;           // the bindings ring's window [first, last]; last is every event seen
    uint64_t last_binding_seq = 0;
    size_t total_binding_hits = 0;
    size_t total_binding_events = 0;
    bool has_prev_binding = false;
    bool has_next_binding = false;
    DriverBindingEvent prev_binding{};
    DriverBindingEvent next_binding{};
};

struct ConsumerMatch {
    uint32_t vk_queue = UINT32_MAX;
    uint32_t rec_id = 0;
    uint64_t vk_serial = 0;
    uint64_t ticket = 0;
    uint32_t op_index = 0;
    const char* op_kind = nullptr; // "DrawIndexed", "Draw", "CopyBuf", "CopyMem", "WriteDword", "MeshIndirect", ...
    const char* access_role =
        nullptr; // "IB_fetch", "IB_range", "VB", "RootView", "RootTable", "CopySrc", "CopyDst", ...
    uint64_t access_guest_lo = 0;
    uint64_t access_guest_hi = 0;
    uint64_t fault_guest_va = 0;
    uint64_t owner_alloc_gen = 0;
    OwnerState owner_state = OwnerState::Live;
    bool retired_before_consumer = false;
    char owner_purpose[64]{};
};

class FaultHistory {
  public:
    // Compact always-on defaults (~272 KiB total) keep live/recent ownership history ready for VK_EXT_device_fault
    // without allocating ~19 MiB per device; full rings are opt-in via FaultHistoryConfig (GFX_FAULT_HISTORY=1 /
    // GFX_FAULT_CHECKPOINTS=1 / GFX_FAULT_STOP_PREMATURE=1) or configure_detailed(true).
    static constexpr size_t kCompactRetiredOwnersCap = 256;
    static constexpr size_t kCompactRetiredDescCap = 256;
    static constexpr size_t kCompactDriverBindingsCap = 1024;

    static constexpr size_t kRetiredOwnersCap = 16384;
    static constexpr size_t kRetiredDescCap = 16384;
    static constexpr size_t kDriverBindingsCap = 65536;
    // Distinct device VA ranges the detailed per-range index keeps (the driver reuses VAs, so this covers far more
    // history than kDriverBindingsCap events; ~20 MiB at capacity).
    static constexpr size_t kVaHistoryCap = 65536;

    FaultHistory();

    // Ring depth (detailed), lifecycle tracking enablement, and premature-retire stop, at device creation.
    // Standalone instances default to enabled() == true for unit tests; VkDeviceContext::initialize calls configure()
    // which disables hot lifecycle tracking unless GFX_FAULT_HISTORY / GFX_FAULT_CHECKPOINTS /
    // GFX_FAULT_STOP_PREMATURE or checking mode is active.
    void configure(const FaultHistoryConfig& cfg);
    void configure_detailed(bool on);
    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_release); }
    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    bool detailed() const noexcept { return detailed_.load(std::memory_order_acquire); }
    size_t ring_bytes() const noexcept;

    // ---- Buffer / RangeTable lifecycle (called via FaultRangeRegistry)
    uint64_t on_map_device(uint64_t dev_base, uint64_t dev_size, uint64_t table_gen, const QueueSnapshot& queues,
                           const char* purpose_hint = nullptr);
    void on_unmap_device(uint64_t dev_base, uint64_t dev_size, uint64_t table_gen, const QueueSnapshot& queues);
    void on_map_game(uint64_t game_va, uint64_t bytes, uint64_t dev_va, uint64_t table_gen, const QueueSnapshot& queues,
                     const char* purpose);
    void on_unmap_game(uint64_t game_va, uint64_t bytes, uint64_t table_gen, const QueueSnapshot& queues,
                       uint64_t dev_va = 0);

    // ---- Fixed host buffers (descriptor heaps, root tables, range table, staging)
    uint64_t on_host_fixed(uint64_t dev_base, uint64_t dev_size, uint64_t vk_handle, uint64_t vk_memory,
                           const char* purpose, const QueueSnapshot& queues);

    // ---- Image lifecycle (VkDeviceContext::create_image, retire_image, Image::~Image)
    struct ImageCreateInfo {
        uint64_t image_id = 0;
        uint64_t vk_image = 0;
        uint64_t vk_memory = 0;
        uint64_t vk_memory_offset = 0;
        uint64_t memory_bytes = 0;
        uint64_t guest_va = 0;
        uint64_t guest_bytes = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 0;
        uint32_t dxgi_format = 0;
        int32_t vk_format = 0;
        uint8_t rt_pool = 0;
        uint8_t sparse = 0;
        const char* purpose = nullptr;
    };
    uint64_t on_image_create(const ImageCreateInfo& info, uint64_t table_gen, const QueueSnapshot& queues);
    void on_image_update_guest(uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes, const char* purpose);
    void on_image_retire(uint64_t image_id, uint64_t table_gen, const QueueSnapshot& queues);
    void on_image_destroy(uint64_t image_id, uint64_t table_gen, const QueueSnapshot& queues);

    // ---- Bindless descriptor slot lifecycle (DescriptorHeapStore add_image / release_image)
    uint32_t on_desc_add(uint32_t slot, uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes, uint64_t vk_image,
                         uint64_t vk_memory, bool storage, uint64_t table_gen, const QueueSnapshot& queues);
    void on_desc_release(uint32_t slot, uint64_t after_serial, uint64_t table_gen, const QueueSnapshot& queues);

    // ---- Driver VK_EXT_device_address_binding_report callback
    void on_driver_binding(uint64_t base, uint64_t size, uint32_t binding_type, uint32_t flags, uint32_t object_type,
                           uint64_t handle, const QueueSnapshot& queues);

    // ---- Submission last-use stamping (cheap O(1)/O(log N) in vk_submit.cpp)
    struct DeviceUse {
        uint64_t dev_va = 0; // exact resolved VkDeviceAddress (inside the owning live buffer)
        uint64_t bytes = 0;
        const char* op = nullptr;
    };
    void note_image_use(uint64_t image_id, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket, uint32_t rec_id,
                        const char* op);
    void note_guest_use(uint64_t guest_va, uint64_t bytes, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                        uint32_t rec_id, const char* op);
    void note_device_use(uint64_t dev_va, uint64_t bytes, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                         uint32_t rec_id, const char* op);
    void note_device_uses(const DeviceUse* uses, size_t count, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                          uint32_t rec_id);

    // ---- Lifetime enforcement toggle (for checks and opt-in strict debugging)
    // When enabled, retiring a device range whose recorded `last_use` has not yet completed on its queue stops loudly.
    void set_stop_on_premature_retire(bool on) noexcept {
        if (on)
            enabled_.store(true, std::memory_order_release);
        stop_on_premature_retire_.store(on, std::memory_order_release);
    }
    bool stop_on_premature_retire() const noexcept { return stop_on_premature_retire_.load(std::memory_order_acquire); }
    uint64_t premature_retire_count() const noexcept { return premature_retires_.load(std::memory_order_relaxed); }

    // ---- Queries & fault-time reporting
    FaultQueryResult query_va(uint64_t fault_va, uint64_t precision = 1) const;
    std::vector<RangeOwnerRecord> query_guest_va(uint64_t guest_va, uint64_t bytes = 1) const;
    std::vector<DescriptorSlotRecord> query_desc_slot(uint32_t slot) const;

    void dump_for_va(uint64_t fault_va, uint64_t precision, const QueueSnapshot& current, FILE* out) const;

    static uint32_t first_pending_use_queue(const RangeOwnerRecord& rec) noexcept;
    static bool is_premature_retire(const RangeOwnerRecord& rec) noexcept;
    static std::string format_queues(const QueueSnapshot& q);

  private:
    struct GamePiece {
        uint64_t end = 0;
        uint64_t dev_base = 0;
        uint64_t alloc_gen = 0;
        bool unmapped = false;
    };

    void push_retired_owner_locked(RangeOwnerRecord&& rec);
    void push_retired_desc_locked(DescriptorSlotRecord&& rec);
    void push_driver_binding_locked(const DriverBindingEvent& ev);
    using VaKey = std::pair<uint64_t, uint32_t>; // (device base, VkObjectType)
    void note_va_history_locked(const DriverBindingEvent& ev);
    void note_va_owner_locked(uint64_t base, uint32_t object_type, const RangeOwnerRecord& owner);
    void check_premature_retire_and_report(const RangeOwnerRecord& rec, const QueueSnapshot& at_retire);
    RangeOwnerRecord* find_live_buffer_covering_dev_locked(uint64_t dev_va);
    RangeOwnerRecord* find_live_buffer_exact_dev_locked(uint64_t dev_base, uint64_t dev_size);
    static void set_purpose(char (&dst)[64], const char* src) noexcept;
    static void update_last_use(RangeOwnerRecord& rec, uint32_t vk_queue, uint64_t vk_serial, uint64_t ticket,
                                uint32_t rec_id, const char* op) noexcept;

    mutable std::mutex mutex_;
    uint64_t next_alloc_gen_ = 1;
    std::atomic<uint64_t> binding_seq_{0};
    std::atomic<bool> enabled_{true};
    std::atomic<bool> detailed_{false};
    std::atomic<bool> stop_on_premature_retire_{false};
    std::atomic<uint64_t> premature_retires_{0};

    // Live buffer/fixed owners keyed by dev_base (multimap handles nested ranges sharing a start).
    std::multimap<uint64_t, RangeOwnerRecord> live_buffers_;
    uint64_t max_live_buffer_size_ = 0;
    // Active game pieces mapped onto live buffers, keyed by game_va.
    std::map<uint64_t, GamePiece> live_game_pieces_;
    // Live image owners keyed by image_id, plus secondary handle lookup for driver binding correlation.
    std::unordered_map<uint64_t, RangeOwnerRecord> live_images_;
    std::unordered_map<uint64_t, uint64_t> vk_image_to_id_;
    // Live bindless descriptor slots and per-slot monotonic generation counter.
    std::unordered_map<uint32_t, DescriptorSlotRecord> live_desc_;
    std::unordered_map<uint32_t, uint32_t> desc_gen_;

    // Bounded ring buffers retaining retired history across unbinds and retirements.
    std::vector<RangeOwnerRecord> retired_owners_;
    size_t retired_owners_cap_ = kCompactRetiredOwnersCap;
    size_t retired_owners_head_ = 0;
    size_t retired_owners_count_ = 0;

    std::vector<DescriptorSlotRecord> retired_desc_;
    size_t retired_desc_cap_ = kCompactRetiredDescCap;
    size_t retired_desc_head_ = 0;
    size_t retired_desc_count_ = 0;

    std::vector<DriverBindingEvent> bindings_;
    size_t bindings_cap_ = kCompactDriverBindingsCap;
    size_t bindings_head_ = 0;
    size_t bindings_count_ = 0;

    // Detailed mode only: the last BIND/UNBIND per device VA range, and its newest event seq -> key for eviction.
    std::map<VaKey, VaRangeRecord> va_history_;
    std::map<uint64_t, VaKey> va_history_by_seq_;
    uint64_t va_history_evicted_ = 0;
};

} // namespace host::gfx
