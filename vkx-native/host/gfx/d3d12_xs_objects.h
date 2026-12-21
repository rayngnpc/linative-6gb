#pragma once

// Internal COM wrapper structs, vtables, and cross-unit declarations for the d3d12_xs COM layer.

#include "gfx/d3d12_xs_internal.h"
#include "gfx/memory/unmap_ranges.h"
#include "os/clock.h"
#include "os/thread.h"

#include <time.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace host::gfx {

void prepare_guest_image_metadata(Image* img); // vk_alias_and_recordings.cpp

namespace xs_detail {

inline constexpr char kNameDevice[] = "ID3D12Device_Xbox";
inline constexpr char kNameQueue[] = "ID3D12CommandQueue_Xbox";
inline constexpr char kNameAllocator[] = "ID3D12CommandAllocator_Xbox";
inline constexpr char kNameList[] = "XboxGraphicsCommandList";
inline constexpr char kNameDescHeap[] = "ID3D12DescriptorHeap_Xbox";
inline constexpr char kNameResource[] = "ID3D12Resource_Xbox";
inline constexpr char kNameFence[] = "ID3D12Fence_Xbox";
inline constexpr char kNameRootSig[] = "ID3D12RootSignature_Xbox";
inline constexpr char kNameQueryHeap[] = "ID3D12QueryHeap_Xbox";
inline constexpr char kNameCmdSig[] = "ID3D12CommandSignature_Xbox";
inline constexpr char kNameDxgiDev[] = "IDXGIDevice_Xbox";
inline constexpr char kNameDxgiAdapter[] = "IDXGIAdapter_Xbox";
inline constexpr char kNameDxgiOutput[] = "IDXGIOutput_Xbox";

// XMemAlloc attribute words the runtime uses for its own allocations (allocator id 0x80 in bits 16-23, q18).
inline constexpr uint64_t kAttrDescriptorHeap = 0x800004ull; // object type 4: the hook at 0x145eb2730 matches it (q18)
// A heap without D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE is never read by the GPU and never takes the first-heap hook
// (gfxDescriptorHeap_Create 0x141cf3280 pushes it only for a backed, shader-visible heap; read): plain CPU memory.
inline constexpr uint64_t descriptor_heap_attr(uint32_t flags) {
    return (flags & 1u) ? kAttrDescriptorHeap : memory::kAttrCpuDescriptorHeap;
}
inline constexpr uint64_t kAttrDisplayBuffer = 0x808000ull; // (attr & 0xc000) == 0x8000: the display-pool hook (q28)
inline constexpr uint64_t kAttrCommittedBuffer =
    0x800000ull; // host choice: a committed buffer's backing (CPU heap row)
// Fence completion words: memory type 0x140000000 is what the hook 0x1458865b0, pushed around device slot 36 at
// 0x141d0b2c7, serves from the uncached block; alignment 2^6.
inline constexpr uint64_t kAttrFenceWord = 0x140000000ull | (6ull << 24) | 0x800000ull;

inline constexpr int32_t kDxgiErrorNotFound = static_cast<int32_t>(0x887A0002u);
// Slot 133 callers that pass `out` = the game's resource descriptor + 0x20, whose CPU-access field is at +0x10
// bits 3-4 (grcResource_InitHeader 0x140320090), read:
// - grcTexture_CreateWithMemory (main placed path): `out` = rsi + 0x20 at 0x14193e286, call at 0x14193e2d4;
// - grcTexture_CreateWithMemory (alternate placed path, tex+0x44 & 0x10): `out` = rsi + 0x20 at 0x14193dfd0,
//   call at 0x14193dff8;
// - grcTexture_EnsurePlacedResource (lazy placement): `out` = rcx + 0x20 at 0x1456f7fd3, call at 0x1456f802b;
// - grcBuffer_CreateResource: field read at 0x14006dccb-0x14006dcdf (`[rsi+0x10]`, shifted by 3, masked by 3),
//   `out` = rsi + 0x20 at 0x14006dd13 and 0x14006dd6d, call at 0x14006dd85.
// The only other gfx_device_created slot-133 caller (sysMemManager_ReserveAndMapGraphicsRanges, call 0x141e8684c,
// return 0x141e86853) passes a stack local [rbp-0x38] as `out` and must not be probed.
inline constexpr uint64_t kSlot133TextureSiteReturn = 0x14193e2dbull;
inline constexpr uint64_t kSlot133TextureAltSiteReturn = 0x14193dffeull;
inline constexpr uint64_t kSlot133TextureLazySiteReturn = 0x1456f8031ull;
inline constexpr uint64_t kSlot133BufferSiteReturn = 0x14006dd8bull;

struct XsDxgi {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
};

struct XsCommandQueue {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    D3D12CommandQueueDesc desc{};
    uint32_t lane = 0; // 0: direct/copy, 1..4: async compute 0..3
    bool suspended = false;
    // Opt-in producer gap tracing (updated only when stutter_log_active() is true).
    std::atomic<uint64_t> last_execute_return_ns{0};
    std::atomic<uint64_t> last_execute_ticket{0};
    // The present frame of a PresentX on this queue not yet followed by a Signal: the next Signal is the frame fence
    // the game waits on (q34: the worker signals queue slot 16 after the present enqueue, 0x142482608; read).
    std::atomic<uint64_t> frame_fence{0};
    std::atomic<uint64_t> frame_fence_submit_seq{0};
};

struct XsCommandAllocator {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    uint32_t type = 0;
    void* callback = nullptr;
    void* callback_ctx = nullptr;
};

// q17 layout: +0x18 cursor, +0x28 draw limit, +0x30 state limit (all the list's no-access guard page),
// +0x544..+0x563 the pipeline copy.
struct XsCommandList {
    void* const* vtable;        // +0x00
    std::atomic<uint32_t> refs; // +0x08
    uint32_t type;              // +0x0c
    uint64_t reserved_10;       // +0x10
    uint8_t* cursor;            // +0x18
    uint64_t reserved_20;       // +0x20
    uint8_t* draw_limit;        // +0x28
    uint8_t* state_limit;       // +0x30
    uint8_t pad_38[0x544 - 0x38];
    uint8_t pso_copy[32]; // +0x544
    // ---- host fields
    XsDevice* dev = nullptr;
    XsCommandAllocator* alloc = nullptr;
    DirectRecorder* recorder = nullptr; // lazily created on first non-empty command; reused across Reset/Close
    bool recorder_begun = false;
    std::vector<Recording*> recordings;
    Recording* current = nullptr; // the last Close's recording (null: the list was empty)
    // Steady-state hint of how many slot-72 timestamps the last Close wrote (Recording::timestamps_reset_hint).
    uint32_t last_timestamps_hint = 0;
    // Retained streamed-texture Image* references used by CopyTextureRegion/CopyResource until Close/Reset/dtor.
    std::vector<Image*> retained_streamed_images;
    // Observe-only active gfxRenderPassId for RT-pool lifetime cross-checks (UINT32_MAX when unset), plus owning guest
    // gfxContext / gfxComputeContext captured from allocator->callback_ctx on Reset.
    uint32_t render_pass_id = UINT32_MAX;
    uint32_t initial_render_pass_id = UINT32_MAX;
    const void* owner_guest_ctx = nullptr;
    // Stage 3E-3A: Exact-repeat root-table setter deduplication on the recording stream.
    // Tracks the last validated (sig, bind_point, param, heap_gen, gpu_addr) recorded into `stream` so redundant
    // Set{Graphics,Compute}RootDescriptorTable calls skip appending duplicate stream records while never suppressing
    // invalid-parameter stops or changes across Reset / SetRootSignature / SetDescriptorHeaps.
    struct RootTableDedupState {
        const void* sig[2] = {};           // currently bound COM root signature pointer (0=gfx, 1=compute)
        uint64_t table_param_mask[2] = {}; // bit i set iff param i (< 64) is a descriptor table in sig
        uint64_t valid_mask[2] = {};       // bit i set iff last_handle[bp][i] is validated for current (sig, heap_gen)
        uint64_t res_heap_va = 0;          // bound shader-visible CBV/SRV/UAV heap start (0 if none/invalid)
        uint64_t res_heap_bytes = 0;       // bound shader-visible CBV/SRV/UAV heap extent in bytes
        uint32_t heap_gen = 0;             // incremented on every SetDescriptorHeaps / Reset
        uint64_t emitted = 0;              // SetRootTable records emitted since last Reset
        uint64_t suppressed = 0;           // exact-repeat SetRootTable calls elided since last Reset
        // Intentionally uninitialized: entries are only read when their bit in `valid_mask[bp]` is set.
        uint64_t last_handle[2][RootValues::kMaxParameters];

        void reset(bool clear_counts = false) noexcept {
            sig[0] = sig[1] = nullptr;
            table_param_mask[0] = table_param_mask[1] = 0;
            valid_mask[0] = valid_mask[1] = 0;
            res_heap_va = 0;
            res_heap_bytes = 0;
            ++heap_gen;
            if (clear_counts) {
                emitted = 0;
                suppressed = 0;
            }
        }
    } root_table_dedup;
    // Slot-70 texture lifetime pin: either an inline slot in dev->slot70_inline_epochs[slot70_slot] (fast lock-free
    // path) or slot70_overflow_epoch registered in dev->live_list_epochs when > 2048 lists exist simultaneously.
    uint32_t slot70_slot = UINT32_MAX;
    std::atomic<uint64_t> slot70_overflow_epoch{UINT64_MAX};
    bool open = true;
    uint32_t flags = 0;
    // Record-time tracking for background QSM prebuild (start_quad_sample_mask_pipeline on OMSetSampleMaskX).
    void* last_gfx_pso = nullptr;
    uint32_t last_gfx_static_sample_mask = 0xFFFFFFFFu;

    std::atomic<uint64_t>& slot70_pin() noexcept {
        return slot70_slot < XsDevice::kSlot70InlineSlots ? dev->slot70_inline_epochs[slot70_slot].epoch
                                                          : slot70_overflow_epoch;
    }

    XsCommandList() : vtable(nullptr), refs(1), type(0), reserved_10(0), reserved_20(0), pad_38{}, pso_copy{} {
        uint8_t* guard = GuardPages::acquire(this);
        cursor = draw_limit = state_limit = guard;
    }
    ~XsCommandList();
};
static_assert(offsetof(XsCommandList, cursor) == 0x18);
static_assert(offsetof(XsCommandList, draw_limit) == 0x28);
static_assert(offsetof(XsCommandList, state_limit) == 0x30);
static_assert(offsetof(XsCommandList, pso_copy) == 0x544);
static_assert(offsetof(XsCommandList, dev) >= 0x564);

struct XsDescriptorHeap {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    D3D12DescriptorHeapDesc desc{};
    uint64_t cpu_start = 0;
    uint64_t gpu_start = 0;
    uint64_t bytes = 0;
    uint64_t synthetic_gpu_bytes = 0;  // non-zero iff gpu_start was allocated from XsDevice's <4 GiB window
    bool registered = false;           // a resource to the memory component (a shader-visible heap in shared memory)
    bool from_host_heap = false;       // external shader-visible heap suballocated directly from GpuMemory::HostHeap
    bool borrowed_cpu_backing = false; // make_descriptor_heap_for_test: cpu_start not owned by host_XMemAlloc
};

enum class ResourceKind : uint8_t { Buffer, Texture };

struct XsResource {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    D3D12ResourceDesc desc{};
    ResourceKind kind = ResourceKind::Buffer;
    uint64_t gpu_va = 0; // the game GPU address (0 for a committed texture: textures have none)
    uint64_t bytes = 0;
    std::atomic<Image*> image{nullptr};     // textures (null until materialized for lazy_placed)
    bool placed = false;                    // slot 133: told the memory component at creation and release
    bool rt_pool_planned_buffer = false;    // host-planned RT-pool buffer registered as external buffer in GpuMemory
    bool rt_pool_planned_texture = false;   // host-planned RT-pool texture bound at on_commit_end
    RtAccessSlot* rt_access_slot = nullptr; // stable lock-free slot in RtRegistry when tracked (nullptr if untracked)
    bool lazy_placed = false;     // slot 133: guest-filled streamed arena texture deferred until pixel exposure
    bool has_clear_value = false; // saved optimized clear value for lazy materialization identity matching
    D3D12ClearValue clear_value{};
    uint64_t create_live_ret = 0;        // saved return address for census attribution on lazy materialization
    std::atomic<bool> map_logged{false}; // its first Map as a card-written texture has been logged
    std::atomic<bool> map_handed{false}; // its last Map returned host memory holding its read-back (map_card_written)
    struct DirectMapEntry {
        uint64_t thread_id = 0;
        bool write_only = false;
    };
    // Active overlapping Maps returning Pool-0 HostHeap guest_va directly for CPU readback (resource-owned so
    // cross-thread Map/Unmap handoffs and final release never drop write intent or leak entries).
    std::mutex direct_map_mutex;
    std::vector<DirectMapEntry> direct_map_entries;
    std::atomic<bool> unmap_logged{false}; // and its first Unmap
    uint64_t xmem_attr = 0;                // backing the runtime allocated through XMemAlloc (freed with the resource)
    void* xmem_ptr = nullptr;
    void* committed_buf = nullptr;      // GpuMemory committed buffer handle (slots 27/127 buffers)
    void* committed_cpu_ptr = nullptr;  // mapped CPU pointer for UPLOAD / READBACK committed buffers
    bool committed_device_only = false; // true for DEFAULT committed buffers (Map stops loudly)
    bool cpu_write_only_linear = false; // linear CPU-write-only texture uploaded directly via TexStagingSlab
    std::u16string name;
};

struct XsFence {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    FenceWord* word = nullptr; // in game memory (kAttrFenceWord)
    std::shared_ptr<FenceState> state;
};

struct XsQueryHeap {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    QueryPool* pool = nullptr;
};

struct IndirectArgument {
    uint32_t type;
    uint32_t a, b, c;
};
static_assert(sizeof(IndirectArgument) == 16);

inline constexpr uint32_t kConsoleIndirectArgument69 = 0x69;
inline constexpr uint32_t kIndirectArgumentDispatchMesh = 10; // D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH

struct XsCommandSignature {
    void* const* vtable;
    std::atomic<uint32_t> refs{1};
    XsDevice* dev = nullptr;
    uint32_t byte_stride = 0;
    std::vector<IndirectArgument> args; // owned: the game builds the descriptions on its stack (0x1424794d0)
    void* root = nullptr;               // retained XsRootSignature
};

const std::array<void*, 192>& device_vtable();
const std::array<void*, 48>& queue_vtable();
const std::array<void*, 16>& allocator_vtable();
const std::array<void*, 192>& list_vtable();
const std::array<void*, 16>& heap_vtable();
const std::array<void*, 24>& resource_vtable();
const std::array<void*, 16>& fence_vtable();
const std::array<void*, 16>& root_vtable();
const std::array<void*, 16>& query_vtable();
const std::array<void*, 16>& cmdsig_vtable();
const std::array<void*, 16>& dxgi_device_vtable();
const std::array<void*, 16>& dxgi_adapter_vtable();
const std::array<void*, 32>& dxgi_output_vtable();

inline VkDeviceContext& ctx_of(XsDevice* d) {
    return *d->ctx;
}

inline uint64_t xs_mono_ns() noexcept {
    return os::mono_ns();
}

inline uint64_t xs_tid() noexcept {
    return static_cast<uint64_t>(os::thread_id());
}

inline XsResource* as_resource(void* p) {
    return static_cast<XsResource*>(p);
}

// Per-VA reservation (N3): serializes placed-texture lookup, slot-70 adoption, one-time setup, publication, and
// last-owner detach for one VA without holding alias_mutex_ across allocation or GPU memory flushes.
struct ScopedPlacedVaLock {
    XsDevice* dev = nullptr;
    uint64_t va = 0;
    ScopedPlacedVaLock(XsDevice* d, uint64_t addr) : dev(d), va(addr) {
        if (!dev || !va)
            return;
        std::unique_lock<std::mutex> lk(dev->placed_va_mutex);
        dev->placed_va_cv.wait(lk, [&] { return dev->placed_va_inflight.count(va) == 0; });
        dev->placed_va_inflight.insert(va);
    }
    ~ScopedPlacedVaLock() {
        if (!dev || !va)
            return;
        {
            std::lock_guard<std::mutex> lk(dev->placed_va_mutex);
            dev->placed_va_inflight.erase(va);
        }
        dev->placed_va_cv.notify_all();
    }
    ScopedPlacedVaLock(const ScopedPlacedVaLock&) = delete;
    ScopedPlacedVaLock& operator=(const ScopedPlacedVaLock&) = delete;
};

// Cross-unit helpers (slot70, list, descriptors, resources)
void run_slot70_insert_hook_for_test(XsDevice* dev);
void run_slot70_build_hook_for_test(XsDevice* dev);
void note_address_texture(Image* img, bool arena_alias = false, uint64_t max_live_token_exclusive = 0);
Image* build_address_texture_image_offlock(VkDeviceContext* ctx, uint64_t va, const D3D12ResourceDesc& xg_desc,
                                           XgLayoutSpans spans, uint64_t bytes, bool arena_alias, std::string& why);

struct Slot70EvictedCleanup {
    Image* img = nullptr; // retained ref owned until flush_slot70_evicted_cleanup() runs off slot70_mutex
    bool note_replaced = false;
};

void flush_slot70_evicted_cleanup(XsDevice* dev, std::vector<Slot70EvictedCleanup>& cleanup);
std::vector<Image*> collect_unpinned_address_textures_locked(XsDevice* dev);
void reap_retired_address_textures(XsDevice* dev, bool defer_release = true);
void try_reap_retired_address_textures(XsDevice* dev);
void try_reap_retired_address_textures_nonblocking(XsDevice* dev);
void note_address_texture_replaced(XsDevice* dev, Image* old);
uint64_t evict_address_textures_in_range_locked_impl(XsDevice* dev, uint64_t va, uint64_t bytes, uint64_t& evict_epoch,
                                                     bool replaced, bool (*spare_fn)(Image*, void*), void* spare_ctx,
                                                     bool post_unmap, Slot70UnmapTiming* timing,
                                                     std::vector<XsDevice::Slot70IntervalEntry>* hits_scratch,
                                                     uint32_t incoming_view_dim = 0,
                                                     std::vector<Slot70EvictedCleanup>* cleanup = nullptr);

template <typename SpareFn>
inline uint64_t
evict_address_textures_in_range_locked(XsDevice* dev, uint64_t va, uint64_t bytes, uint64_t& evict_epoch, bool replaced,
                                       SpareFn&& spare, bool post_unmap = false, Slot70UnmapTiming* timing = nullptr,
                                       std::vector<XsDevice::Slot70IntervalEntry>* hits_scratch = nullptr,
                                       uint32_t incoming_view_dim = 0,
                                       std::vector<Slot70EvictedCleanup>* cleanup = nullptr) {
    auto thunk = [](Image* img, void* ctx) -> bool { return (*static_cast<decltype(&spare)>(ctx))(img); };
    return evict_address_textures_in_range_locked_impl(dev, va, bytes, evict_epoch, replaced, thunk, &spare, post_unmap,
                                                       timing, hits_scratch, incoming_view_dim, cleanup);
}

void evict_address_texture(XsDevice* dev, Image* target);
void on_slot70_map_tiles_unmap_applied(XsDevice* dev, uint64_t token);
void for_each_live_com_device(const std::function<void(XsDevice*)>& fn);
std::vector<XsDevice*> retain_live_com_devices();
void release_com_device(XsDevice* dev);
void evict_address_textures_in_index(XsDevice* dev, const memory::UnmapIntervalIndex& index, bool defer_release,
                                     Slot70UnmapTiming* timing = nullptr);
void evict_address_textures_in_ranges_batch(XsDevice* dev, const memory::GpuMemory::UnmapRange* unmapped, size_t count,
                                            bool defer_release, Slot70UnmapTiming* timing = nullptr,
                                            uint64_t* assigned_seqs = nullptr, uint64_t submit_epoch = 0);
void register_overflow_list_epoch(XsDevice* dev, XsCommandList* l);

uint64_t alloc_synthetic_heap_gpu_va(XsDevice* dev, uint64_t bytes, uint64_t& out_alloc_bytes);
void free_synthetic_heap_gpu_va(XsDevice* dev, uint64_t base, uint64_t alloc_bytes) noexcept;

void release_retained_streamed_images(XsCommandList* l);
void list_reset_common(XsCommandList* self, XsCommandAllocator* alloc, void* pso);
void list_set_initial_pso(XsCommandList* self, void* pso);

Image* ensure_placed_image(XsResource* r, uint64_t rip);
void record_placed_identity(Image* im, bool req_rt_pool, const D3D12ResourceDesc& desc,
                            const D3D12ClearValue* clear_value, uint64_t va, uint64_t bytes, uint64_t rip,
                            bool from_slot70);
void record_placed_census(XsDevice* self, Image* img, uint64_t live_ret, uint64_t va, uint64_t bytes,
                          const D3D12ResourceDesc& desc, bool shared_placed, bool from_slot70);

// Device COM slot handlers defined in descriptors/resources units
GFX_MS_ABI void device_create_cbv(XsDevice* self, const D3D12ConstantBufferViewDesc* desc, uint64_t dest);
GFX_MS_ABI void device_create_srv(XsDevice* self, XsResource* res, const D3D12ShaderResourceViewDesc* desc,
                                  uint64_t dest);
GFX_MS_ABI void device_create_uav(XsDevice* self, XsResource* res, XsResource* counter,
                                  const D3D12UnorderedAccessViewDesc* desc, uint64_t dest);
GFX_MS_ABI void device_create_rtv(XsDevice* self, XsResource* res, const D3D12RenderTargetViewDesc* desc,
                                  uint64_t dest);
GFX_MS_ABI void device_create_dsv(XsDevice* self, XsResource* res, const D3D12DepthStencilViewDesc* desc,
                                  uint64_t dest);
GFX_MS_ABI void device_copy_descriptors(XsDevice* self, uint32_t count, uint64_t dst, uint64_t src, uint32_t type);
template <bool Uav>
GFX_MS_ABI void device_create_view_at_address(XsDevice* self, const D3D12ResourceDesc* xg,
                                              const D3D12XboxAddressViewDesc* ext, uint64_t dest);
GFX_MS_ABI void device_create_sampler_61(XsDevice* self, const D3D12XboxSamplerDesc* desc, uint64_t dest, uint32_t);

GFX_MS_ABI D3D12ResourceAllocationInfo* device_allocation_info(D3D12ResourceAllocationInfo* out, XsDevice*, uint32_t,
                                                               uint32_t count, const D3D12ResourceDesc* descs);
GFX_MS_ABI D3D12ResourceAllocationInfo* device_allocation_info_108(D3D12ResourceAllocationInfo* out, XsDevice*,
                                                                   uint32_t, uint32_t count,
                                                                   const D3D12ResourceDesc* descs, uint64_t* details);
GFX_MS_ABI D3D12HeapProperties* device_custom_heap_properties(D3D12HeapProperties* out, XsDevice*, uint32_t node_mask,
                                                              uint32_t heap_type);
GFX_MS_ABI int32_t device_create_committed(XsDevice* self, const D3D12HeapProperties*, uint32_t,
                                           const D3D12ResourceDesc* desc, uint32_t, const D3D12ClearValue*, const Guid*,
                                           void** out);
GFX_MS_ABI int32_t device_create_committed_127(XsDevice* self, const D3D12HeapProperties*, uint32_t heap_flags,
                                               const D3D12ResourceDesc* desc, uint32_t, const D3D12ClearValue*, void*,
                                               uint32_t, const uint32_t*, const Guid*, void** out);
GFX_MS_ABI int32_t device_create_placed_133(XsDevice* self, uint64_t va, const D3D12ResourceDesc* desc, uint32_t,
                                            const D3D12ClearValue* clear_value, const Guid*, void** out);

} // namespace xs_detail

} // namespace host::gfx
