#pragma once

// CPU side of the host's console memory manager: the twelve xmem.dll functions the game imports (plus XMemVirtualQuery
// for XboxBvhBuilder.dll), d3d12_xs.dll!D3D12ConfigureVirtualMemoryX, the __XMemAllocationHooks__ dispatch, and one
// record per mapping that the GPU side attaches its own policy to.

#include "os/file.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace host {
class ImportRegistry;
}

namespace host::mem {

#define XMEM_MS_ABI __attribute__((ms_abi))

// ---------------------------------------------------------------- address-space layout (fixed, reserved at start)
// Low (3.5 GiB .. 4 GiB, 512 MiB): XMEM_GRAPHICS_32BIT_ADDRESS (0x7) / XALLOC_ATTRIBUTES::Address32BitMapping (bit 33)
// (the five-range graphics placeholder A-E, 185 MiB). Placed near the top of 4 GiB so NVIDIA's upward low-VA BDA walk
// (starting ~0x5000000) has 3.42 GiB of collision-free headroom instead of colliding at 2 GiB and pinning placeholders.
inline constexpr uint64_t kLowWindowBase = 0x0000'E000'0000ull;
inline constexpr uint64_t kLowWindowEnd = 0x0001'0000'0000ull;
// HostHeap arena (44 GiB .. 48 GiB, 4 GiB, 16 MiB aligned): Pool 0 and READBACK host-visible GPU buffers, strictly
// below 2^40, above the game image (~0x14b000000) and the low-VA band the driver/guest use, and below synthetic
// committed-buffer VAs (48..64 GiB) and the GPU window (64 GiB..1 TiB). Reserved by vkx-launch --mem-windows and
// claimed by gfx::memory::HostHeap (not an XMem window: host::mem::owns() excludes it).
inline constexpr uint64_t kHostHeapWindowBase = 0x000B'0000'0000ull;
inline constexpr uint64_t kHostHeapWindowEnd = 0x000C'0000'0000ull;
// GPU (64 GiB .. 1 TiB): XMEM_GRAPHICS (bit 0x2), any GPU protection bit, and every XMemAllocDefault block
// (unless Address32BitMapping bit 33 requests Low4G). Starts above the executable (0x140000000 .. ~0x14b000000) and
// stays below 1 TiB for the RTX 5080's buffer and sparse limits.
inline constexpr uint64_t kGpuWindowBase = 0x0010'0000'0000ull;
inline constexpr uint64_t kGpuWindowEnd = 0x0100'0000'0000ull;
// CPU (1 TiB .. 2 TiB): CPU-only reservations, keeping the GPU window holding only what the GPU may see.
inline constexpr uint64_t kCpuWindowBase = 0x0100'0000'0000ull;
inline constexpr uint64_t kCpuWindowEnd = 0x0200'0000'0000ull;

inline constexpr uint64_t kPageSize = 0x10000;       // 64 KiB: the unit of every page count and frame
inline constexpr uint64_t kLargePageSize = 0x200000; // 2 MiB page mode

// A frame identifier is the 4 KiB page number of the frame's offset in the host's frame file:
// a nonzero multiple of 16 below 2^25. strPagePool_InitPhysicalPool stores each frame as (id >> 4) (bextr at
// 0x141e6c35b) in 21-bit fields (mask 0x1fffff, 0x141e6c34a), and memPageCommandQueue_Apply rebuilds it as (field << 4)
// & 0x1fffff0 (0x140f2cbeb..0x140f2cbef), writing 0 for an unmap entry (0x140f2cbf8).
inline constexpr uint32_t kFrameIndexBits = 21;
inline constexpr uint64_t kMaxFrames = 1ull << kFrameIndexBits; // index 0 is never handed out
inline constexpr uint64_t frame_id(uint64_t index) {
    return index << 4;
}
inline constexpr uint64_t frame_index(uint64_t id) {
    return id >> 4;
}
inline constexpr bool frame_id_well_formed(uint64_t id) {
    return id != 0 && (id & 0xf) == 0 && id < (kMaxFrames << 4);
}

// External: outside the three windows, where the GPU side placed memory of its own (Backing::External).
enum class Window : uint8_t { Low4G, Gpu, Cpu, External };
enum class CpuAccess : uint8_t { None, Read, ReadWrite };
enum class GpuAccess : uint8_t { None, Read, ReadWrite, ExecuteRead };

// How a region gets its pages.
enum class Backing : uint8_t {
    Placeholder, // MEM_RESERVE_PLACEHOLDER: address space only, split by VirtualFree(MEM_PRESERVE_PLACEHOLDER)
    Reserved,    // reserve only: pages arrive by XMemMapPhysicalPages[Scatter] (attribute 0x20) or not at all
    Committed,   // reserve + commit: the region owns its frames, mapped for its whole life
    Heap,        // XMemAllocDefault: committed, attributes are the heap word
    // Committed memory the GPU side owns (GpuObserver::place_region), at the address it chose: no frames, nothing of
    // it in the frame file. Released whole only (MEM_RELEASE).
    External,
};

// The access the game asked for, decoded from a protection word (Windows PAGE_* and PAGE_GRAPHICS_* values).
struct Visibility {
    CpuAccess cpu = CpuAccess::None;
    bool cpu_write_combine = false; // 0x400: recorded; the host maps it cacheable
    GpuAccess gpu = GpuAccess::None;
    bool gpu_coherent = false; // 0x20000
    bool gpu_nocache = false;  // 0x40000
};

// One record per reservation. Fields are as the game passed them; the decoded forms are derived.
struct Region {
    uint64_t id = 0;
    uint64_t base = 0;
    uint64_t size = 0; // rounded up to the page size
    uint32_t alloc_type = 0;
    uint32_t attributes = 0;      // lower 32 bits of XMemVirtualAlloc argument 4 XMemFlags (0 for Heap regions)
    uint32_t tag = 0;             // upper 32 bits of XMemVirtualAlloc argument 4 (XMemMakeTag)
    uint32_t protect = 0;         // XMemVirtualAlloc argument 5 (for Heap regions: PAGE_READWRITE 0x4)
    uint64_t heap_attributes = 0; // XMemAlloc attribute word (Heap regions only)
    uint32_t page_size = kPageSize;
    Window window = Window::Cpu;
    Backing backing = Backing::Reserved;
    Visibility vis{};
    uint64_t caller = 0; // guest return address of the call that created it (0 when host code created it)
    // Owned by the GPU side: set it in on_region_created, read it in the other callbacks. This layer never reads it.
    std::atomic<void*> gpu_policy{nullptr};
    // Optional hint set by GpuObserver::on_region_created when the region's contiguous frame runs are always mapped
    // and released whole (never unmapped/replaced page-by-page, e.g. the streaming page pool Row::FrameSource). On
    // Windows this maps each contiguous run as a single os::map_view instead of one 64 KiB view per page.
    // Preconditions (enforced identically on Linux and Windows): Backing::Reserved with read-write initial protection,
    // and every mapped contiguous run may only be unmapped/replaced as a whole run (or via full region release).
    bool whole_run_views = false;
};

// A run of consecutive 64 KiB pages backed by consecutive frames: frame ids step by 16 per page.
struct FrameRun {
    uint64_t va = 0;
    uint64_t first_frame = 0;
    uint64_t pages = 0;
};

struct WritableAdmission {
    std::vector<uint64_t> frames;           // frames becoming CPU-writable
    std::vector<uint64_t> read_only_frames; // read-only CPU map / VirtualProtect frames needing pre-map host bytes
    std::function<void()> wait, finish;
    WritableAdmission() = default;
    WritableAdmission(const WritableAdmission&) = delete;
    WritableAdmission& operator=(const WritableAdmission&) = delete;
    ~WritableAdmission() {
        if (finish)
            finish();
    }
};

// The GPU side's view of every change. Called with this layer's (non-recursive) lock held, on the thread that made the
// call. From a callback, call nothing of this layer that takes its lock: every function below except frame_file(),
// frame_file_offset() and frame_host(). The record passed is complete (heap_attributes included) when on_region_created
// runs.
class GpuObserver {
  public:
    virtual ~GpuObserver() = default;
    virtual void on_region_created(Region&) {}
    virtual void on_region_released(Region&) {}
    // Reserve writable frames before a map or protection change. XMem drops its lock for wait.
    // finish runs under the lock after commit or rollback, while admission.frames is still valid.
    std::function<void(WritableAdmission&)> on_pre_map_writable;
    // Non-zero when the observer has frames whose host frame-file bytes must be restored off-lock before a read-only
    // CPU map or VirtualProtect (zero-cost atomic gate when 0).
    std::atomic<uint32_t> admit_read_only_count{0};
    // Frames now visible at these addresses (committed memory, XMemMapPhysicalPages, scatter). Runs replace whatever
    // was mapped there before.
    // A page mapped again carries the region's protection: a VirtualProtect override on it ends here.
    virtual void on_pages_mapped(Region&, std::span<const FrameRun>) {}
    virtual void on_pages_unmapped(Region&, uint64_t /*va*/, uint64_t /*pages*/) {}
    // Called right before xmem replaces or restores an existing mapping at [va, va+bytes) (before the OS mapping is
    // replaced), so the GPU side can vkUnmapMemory2(UNMAP_RESERVE) any placed device mapping first.
    virtual void on_before_unmap(Region&, uint64_t /*va*/, uint64_t /*bytes*/) {}
    // Old VA translations are gone. The old frame file bytes still exist until this call returns.
    std::function<void(Region&, uint64_t va, uint64_t bytes)> on_pages_detached;
    virtual void on_protect_changed(Region&, uint64_t /*va*/, uint64_t /*size*/, uint32_t /*new_protect*/) {}
    // Called right after host::mem zeroes the frame file's pages for [first_frame_index, first_frame_index + count)
    // (Linux punches them, Windows writes zeros: os::zero_frames), under host::mem's lock, before those frames can be
    // allocated again. Any import over these frame-file offsets now holds pre-punch pages and must be invalidated.
    virtual void on_frames_punched(uint64_t /*first_frame_index*/, uint64_t /*count*/) {}
    // A reserve+commit XMemVirtualAlloc with no base asks first: the GPU side may serve it with `size` bytes of its own
    // memory the CPU reaches at an address it chose (outside the windows, aligned to `align`). Returns that address,
    // which becomes a Backing::External region (on_region_created follows, on_region_released gives the memory back),
    // or 0 for host::mem to place it in a window as usual. Windows: slot 2 as one mapped ReBAR allocation, since no
    // driver there places a mapping at an address of ours (windows-port p6-slot2 FINDINGS.md).
    virtual uint64_t place_region(uint64_t /*size*/, uint64_t /*align*/, uint32_t /*attributes*/,
                                  uint32_t /*protect*/) {
        return 0;
    }
    // A MEM_RESERVE | MEM_RESERVE_PLACEHOLDER XMemVirtualAlloc with no base asks first: the GPU side may serve it
    // with `size` bytes of its own live-mapped memory (outside the windows, aligned to `align`). Returns that base
    // address, which becomes a Window::External placeholder that can be split, replaced, mapped/unmapped (accounting
    // frames without OS MapViewOfFile), and released; or 0 for host::mem to place it in a window as usual.
    virtual uint64_t place_placeholder(uint64_t /*size*/, uint64_t /*align*/, uint32_t /*attributes*/,
                                       uint32_t /*protect*/) {
        return 0;
    }
    // Called under host::mem's lock when the final region inside a Window::External placeholder span [base, base+size)
    // is released with MEM_RELEASE (never during MEM_PRESERVE_PLACEHOLDER split or MEM_REPLACE_PLACEHOLDER), so the GPU
    // side can immediately free an unattached placeholder buffer without waiting for shutdown.
    virtual void on_external_span_released(uint64_t /*base*/, uint64_t /*size*/) {}
};

// 13.5 GiB: Series X title memory (public figure; ~8 GiB on Series S). The crash-dump path checks
// (budget - used >= 0x6400001) at 0x142474553.
inline constexpr uint64_t kSeriesXTitleBytes = 0x360000000ull;

struct Config {
    // Kept at Series X as the deterministic default for unit tests; vkx-host passes parse_title_budget_spec() of its
    // launch configuration (default "auto": sized from host RAM).
    uint64_t title_budget_bytes = kSeriesXTitleBytes;
    uint64_t tools_budget_bytes = 0; // no tools partition on this host
};

// Derives the guest title-memory budget from host physical RAM, leaving max(4 GiB, 25%) for Linux/Vulkan,
// flooring at Series X (13.5 GiB) when host RAM >= 16 GiB, clamping to [8 GiB, 64 GiB], and aligning down
// to kPageSize (64 KiB). Falls back to Series X (0x360000000ull) when host_mem_total_bytes == 0.
uint64_t derive_title_budget_bytes(uint64_t host_mem_total_bytes) noexcept;
// The title budget a launch setting asks for: "auto" (derive_title_budget_bytes of /proc/meminfo MemTotal; Series X
// when it cannot be read), "stock" (Series X), or a whole positive number of MiB (clamped to 8..64 GiB, aligned down
// to kPageSize). Anything else (empty, "0", "12abc", "Auto", a sign or space) is false with out_bytes unchanged. Reads
// no environment variable.
bool parse_title_budget_spec(std::string_view spec, uint64_t& out_bytes) noexcept;

struct Stats {
    uint64_t regions = 0;
    uint64_t frames_in_use = 0; // physical + committed, in 64 KiB frames
    uint64_t title_used_bytes = 0;
    uint64_t title_budget_bytes = 0;
    uint64_t mmap_calls = 0; // map and release operations after initialize(): one per contiguous run (Linux: one mmap;
                             // Windows: one splittable view per run via os::map_view_granules, or os::map_view)
    uint64_t mprotect_calls = 0;
    uint64_t punch_calls = 0;    // zeroings of freed frames (os::zero_frames: Linux punches, Windows writes zeros)
    uint64_t pins = 0;           // frames pinned by pin_frames (cumulative)
    uint64_t deferred_frees = 0; // frames the game freed while pinned: freed at the last unpin (cumulative)
};

// Reserves the three windows and creates the frame file. Stops the process if a window is not free.
void initialize(const Config& config = {});
bool initialized();

// The main executable's __XMemAllocationHooks__ export (two entry points: alloc, free). Null disables dispatch.
void set_allocation_hooks(const void* table);
const void* allocation_hooks();

// Thread-scoped override for host_XMemAllocDefault(size, attributes) and paired host_XMemFreeDefault(ptr, attributes).
// Calls on this thread whose attributes match `match_attributes` bypass XMemAllocDefault (touching zero XMem VA/title
// budget) and call `fn(ctx, size, attributes)`. If `free_fn` is non-null, matching host_XMemFreeDefault calls invoke
// `free_fn(ctx, ptr, attributes)` first and return immediately when it returns true (reclaiming a tracked fallback
// allocation without tripping XMem's unknown-pointer stop). Title hooks installed via __XMemAllocationHooks__ still
// run first and may return their own pointer or nullptr.
using ScopedDefaultAllocFn = void* (*)(void* ctx, uint64_t size, uint64_t attributes);
using ScopedDefaultFreeFn = bool (*)(void* ctx, void* ptr, uint64_t attributes);
class ScopedDefaultAllocOverride {
  public:
    ScopedDefaultAllocOverride(uint64_t match_attributes, ScopedDefaultAllocFn fn, void* ctx,
                               ScopedDefaultFreeFn free_fn = nullptr) noexcept;
    ~ScopedDefaultAllocOverride() noexcept;
    ScopedDefaultAllocOverride(const ScopedDefaultAllocOverride&) = delete;
    ScopedDefaultAllocOverride& operator=(const ScopedDefaultAllocOverride&) = delete;

  private:
    const ScopedDefaultAllocOverride* prev_ = nullptr;
    uint64_t match_attributes_ = 0;
    ScopedDefaultAllocFn fn_ = nullptr;
    ScopedDefaultFreeFn free_fn_ = nullptr;
    void* ctx_ = nullptr;

    friend void* dispatch_scoped_default_alloc(uint64_t size, uint64_t attributes, bool& handled);
    friend bool dispatch_scoped_default_free(void* ptr, uint64_t attributes);
};
void set_observer(GpuObserver* observer);
// Turns a guest return address into text for the loud-stop messages (for example PeLoader::locate_address).
void set_caller_describer(std::function<std::string(uint64_t)> describe);
// Enables low-threshold xmem.slow_vm tracing (>= 1 ms instead of >= 50 ms) for diagnosing Windows VM stalls.
void set_trace_vm(bool enabled);

// Binds xmem.dll!* (13 names) and d3d12_xs.dll!D3D12ConfigureVirtualMemoryX.
void register_imports(ImportRegistry& registry);

// ---------------------------------------------------------------- calls the Win32 core forwards for our addresses
// initialize() claims all three windows (os::claim_window) so plain VirtualAlloc(NULL) never lands in them.
// Win32 VirtualFree/VirtualProtect must forward here whenever owns() is true (the game calls VirtualFree on XMem
// memory at 0x141e864cd..0x141e8655e and 0x141e6c2de).
enum class Handled { NotOurs, Ok, Failed };
// Inside a window, or a Backing::External region (at most kMaxExternalRegions live). Lock-free.
bool owns(uint64_t addr);
inline constexpr size_t kMaxExternalRegions = 16;
// VirtualFree on an address inside a window: MEM_RELEASE (0x8000), MEM_RELEASE|MEM_PRESERVE_PLACEHOLDER (0x8002),
// MEM_DECOMMIT (0x4000).
Handled virtual_free(uint64_t addr, uint64_t size, uint32_t free_type);
Handled virtual_protect(uint64_t addr, uint64_t size, uint32_t new_protect, uint32_t* old_protect);

// ---------------------------------------------------------------- for the GPU side
os::Fd frame_file();                           // the section holding every frame (Linux: a sealed memfd)
uint64_t frame_file_offset(uint64_t frame_id); // byte offset of a frame in frame_file()
// The frame's 64 KiB in the host's own read-write view of the whole frame file (os::FrameSection::host): what storage
// writes through. Lock-free; the frame id is not checked.
uint8_t* frame_host(uint64_t frame_id);
// Gives every frame in [offset, offset + bytes) of frame_file() memory, handed out or not, so a device can import the
// whole span (gfx/memory's frame-file staging chunks): a WDDM driver refuses an uncommitted page, and on NVIDIA 617.42
// every later HOST_CACHED import then fails. Linux: nothing to do. Windows: the pages stay committed, as freed frames'
// do. False (xmem.commit_refused) at the OS's commit limit. Lock-free; not callable from an observer callback.
bool commit_frame_span(uint64_t offset, uint64_t bytes);
// Discards the physical RAM backing [offset, offset + bytes) of frame_file() when no reader depends on its contents
// (dead pool frames whose next allocation writes before reading). Linux: fallocate(PUNCH_HOLE); Windows:
// MEM_RESET + VirtualUnlock on the shared host view. Lock-free; not callable from an observer callback.
bool discard_frame_span(uint64_t offset, uint64_t bytes);
// Runs fn on the region holding addr under the fast shared lookup lock (never waits on OS VM syscalls); false if none.
// fn must NOT call back into host::mem (re-acquiring lookup_mu recursively is UB and can self-deadlock on waiting
// writers).
bool with_region(uint64_t addr, const std::function<void(const Region&)>& fn);
// Copies `bytes` from guest address `va` into `dst` under a single shared lookup lock if `[va, va + bytes)` lies
// within one CPU-readable non-Placeholder region whose pages (for Reserved regions) are all mapped. Returns false
// without writing `dst` otherwise. Never waits on OS VM syscalls.
bool copy_readable_span(uint64_t va, void* dst, size_t bytes);
// Holds the shared lookup lock across `[va, va + bytes)` (preventing concurrent region release or page unmap while
// `fn` reads guest memory) and invokes `fn(chunk_va, chunk_bytes)` for each contiguous CPU-readable non-Placeholder
// region covering the range (checking all mapped pages for Reserved regions). Returns false immediately if any part
// of `[va, va + bytes)` is unmapped or unreadable; returns true if the full range is readable or `fn` stops early by
// returning false. `fn` must NOT call back into host::mem.
bool with_readable_range(uint64_t va, size_t bytes, const std::function<bool(uint64_t, size_t)>& fn);
// Frame currently at a 64 KiB page, 0 if none. Uses the fast shared lookup lock (never waits on OS VM syscalls).
uint64_t frame_at(uint64_t va);
// Batch lookup of `page_count` consecutive 64 KiB pages starting at `va` (rounded down to 64 KiB), writing each
// page's frame id (or 0 if unmapped/untracked) into `out_frames` under one shared lookup lock acquisition.
void frames_at(uint64_t va, size_t page_count, uint64_t* out_frames);
// Contiguous physical-page run allocated by XMemAllocatePhysicalPages containing `frame_id`, as [first_index, count).
bool physical_span_of(uint64_t frame_id, uint64_t& first_index, uint64_t& count);
// Write guard: makes the mapped pages of [va, va+size) read-only for the CPU (or restores the region protection).
bool set_cpu_write_guard(uint64_t va, uint64_t size, bool guard);
// A host writer (storage, through the GPU side's resolver) holds frames for a write in flight. A pinned frame the game
// frees (XMemFreePhysicalPages, region release, decommit) is freed for the game at once but is returned to the
// allocator and punched only at its last unpin, so the write can never land in a reused frame. pin_frames fails
// (pinning nothing) for a malformed, unallocated or already-freed frame. Not callable from an observer callback.
bool pin_frames(const uint64_t* ids, size_t n);
void unpin_frames(const uint64_t* ids, size_t n);
// The GPU side's hold on backing it reads through an import or the frame-file view: the same counter as
// pin_frames, but committed (region-owned) frames are accepted too. Taken when an import or upload source is created,
// dropped with unpin_frames once the last GPU submission using it has completed. Until then a release, decommit or
// XMemFreePhysicalPages frees the frame for the game but neither punches nor reuses it. The guest's own mapping is
// still replaced at once, as on the console. Fails (holding nothing) for a malformed, unallocated or already-freed
// frame. Not callable from an observer callback.
bool retain_backing(const uint64_t* ids, size_t n);
// Same as retain_backing, for use strictly from an Observer callback where xmem's internal mutex is already held.
bool retain_backing_in_observer(const uint64_t* ids, size_t n);
Stats stats();

// ---------------------------------------------------------------- the imported functions (Microsoft calling
// convention)
extern "C" {
XMEM_MS_ABI void* host_XMemVirtualAlloc(void* base, uint64_t size, uint32_t alloc_type, uint64_t attributes,
                                        uint32_t protect);
XMEM_MS_ABI int32_t host_XMemAllocatePhysicalPages(uint64_t flags, uint64_t* count, uint64_t* frames);
XMEM_MS_ABI int32_t host_XMemFreePhysicalPages(uint64_t count, const uint64_t* frames);
XMEM_MS_ABI void* host_XMemMapPhysicalPages(void* va, uint64_t count, const uint64_t* frames);
XMEM_MS_ABI int32_t host_XMemMapPhysicalPagesScatter(void* const* vas, uint64_t count, const uint64_t* frames);
XMEM_MS_ABI void* host_XMemAlloc(uint64_t size, uint64_t attributes);
XMEM_MS_ABI void host_XMemFree(void* ptr, uint64_t attributes);
XMEM_MS_ABI void* host_XMemAllocDefault(uint64_t size, uint64_t attributes);
XMEM_MS_ABI void host_XMemFreeDefault(void* ptr, uint64_t attributes);
XMEM_MS_ABI int32_t host_XMemGetWorkingSetStatistics(uint32_t selector, void* out);
XMEM_MS_ABI int32_t host_XMemIsToolsMemAvailable();
XMEM_MS_ABI int32_t host_XMemTransferMemory(uint32_t direction, uint64_t bytes);
XMEM_MS_ABI int32_t host_D3D12ConfigureVirtualMemoryX(void* config);
// imported by XboxBvhBuilder.dll only (its unimported validator ValidateRehydrateAccelerationStructureBuildDesc)
XMEM_MS_ABI int32_t host_XMemVirtualQuery(void* process, const void* address, void* out);
}

// The D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION block as last passed to D3D12ConfigureVirtualMemoryX.
struct VirtualMemoryConfig {
    bool set = false;
    uint32_t words[8] = {};
};
VirtualMemoryConfig virtual_memory_config();

} // namespace host::mem
