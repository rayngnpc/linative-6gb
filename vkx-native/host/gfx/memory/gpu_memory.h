#pragma once

// GPU side of the host's console memory manager. For every range of console memory the game shares with the GPU it
// decides where the bytes live on this machine's card and how they get there, and answers the graphics layer's one
// question: "which Vulkan buffer and offset, or which final device address, holds this game GPU address?".
//
// It attaches to the CPU side (native/host/mem) as its GpuObserver and to storage (native/host/platform/storage)
// through PhysicalPageResolver / GpuPagesFilledHook.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gfx/memory/address_directory.h"
#include "gfx/memory/arena_heap.h"
#include "gfx/memory/card_memory.h"
#include "gfx/memory/event_types.h"
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/host_heap.h"
#include "gfx/memory/image_heap.h"
#include "gfx/memory/slot2_checking.h"
#include "gfx/memory/submitter.h"
#include "mem/xmem.h"
#include "platform/storage/memory_interface.h"

namespace host::gfx::memory {

class HostStagingSlabPool;

// ---------------------------------------------------------------- the policy
// Where a kind of memory lives (one value per policy row).
enum class Row : uint8_t {
    NotGpu = 0,      // the GPU never sees it: plain memory
    Shared = 2,      // system memory / ReBAR / ArenaHeap shared with the GPU
    VideoOnly = 3,   // video memory only; no CPU copy exists
    CpuHeap = 4,     // CPU heap memory the GPU may be pointed into (HostHeap)
    FrameSource = 5, // the page pool: frames that appear in the GPU's view only through the arena alias
};
const char* row_name(Row);

// One row of the classification table (policy.cpp).
struct Classification {
    Row row = Row::NotGpu;
    const char* pool = "";   // the q20 pool or range this mapping is
    const char* source = ""; // where that pool is described (q20 row, q18, ...)
    bool arena_cpu_view =
        false;                // the streaming arena's CPU view (not mirrored; GPU mappings arrive via gpu_pages_mapped)
    bool arena_alias = false; // the streaming arena's GPU alias
    bool resource_heap = false; // the slot 2 resource heap: write-combined for the CPU and read-write for the GPU
    bool uncached_fence_block =
        false;         // 64 KiB uncached fence/flag/marker block (0x1424786b9): host memory, never eagerly GPU-imported
    bool known = true; // false: a GPU-visible flag combination the table does not cover (stops loudly)
};
// Pure function of the flags the game passed; no state.
Classification classify(const host::mem::Region& region);
// XMemAlloc attribute word of a descriptor heap the GPU never reads (D3D12 flags without SHADER_VISIBLE: RTV, DSV and
// CPU staging heaps). Host choice: allocator 0x80 like every runtime allocation, object type 5 so neither the title's
// first-heap hook (0x145eb2730 matches type 4, q18) nor the shared descriptor-heap row takes it; classified NotGpu.
inline constexpr uint64_t kAttrCpuDescriptorHeap = 0x800005ull;

// ---------------------------------------------------------------- the Vulkan device it runs on
// The graphics layer creates the device and its one queue; this component submits to it through the layer's
// submitter (submitter.h), which the graphics layer's own submissions go through too.
struct DeviceContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0; // must support transfer
    Submitter* submitter = nullptr;
    uint32_t compute_family = UINT32_MAX;
    // Optional dedicated VkQueue (in `mem_queue_family`, defaulting to `queue_family`) for GpuMemory uploads and
    // readbacks so a reader-blocked memory submission never stalls `q0`'s hardware FIFO (null: uses
    // `submitter`'s primary queue). When `mem_queue_family` is a transfer-only family (no GRAPHICS/COMPUTE),
    // `host_query_reset` enables Vulkan 1.2 host-side query pool reset for upload timestamps.
    VkQueue mem_queue = VK_NULL_HANDLE;
    uint32_t mem_queue_family = UINT32_MAX; // UINT32_MAX: same family as `queue_family`
    bool host_query_reset = false;
    bool zero_init_device_memory = false; // VK_EXT_zero_initialize_device_memory enabled on the device
};

// What the device must have enabled. Keep this object alive across vkCreateDevice: add() appends required and optional
// placement extensions and chains their feature structs onto `v12.pNext`.
struct DeviceRequirements {
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT priority{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageable{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
    void add(VkPhysicalDevice device, std::vector<const char*>& extensions, VkPhysicalDeviceFeatures& core,
             VkPhysicalDeviceVulkan12Features& v12);
};

// Sentinel for Options::vram_budget_bytes / set_vram_budget(): steer Tier 1 eviction and block return dynamically
// from live VK_EXT_memory_budget headroom (heapBudget - heapUsage), which already accounts for the desktop, VkImages,
// pipelines, and Tier 2/3 allocations. Falls back to a heap-derived cap when VK_EXT_memory_budget is unavailable.
inline constexpr uint64_t kLiveVramBudget = UINT64_MAX;

// Every policy, tuning and diagnostic switch of this component. GpuMemory reads no environment: the host
// (host/app) maps its command line and environment onto these fields.
struct Options {
    bool alias_history = false;              // record MapTiles provenance only for GPU resource history
    bool write_guard = false;                // the checking mode: copied pages are read-only for the CPU
    uint64_t vram_block_bytes = 16ull << 20; // video memory is allocated in blocks of this size, used in 64 KiB pages
    uint64_t staging_chunk_bytes = 32ull << 20; // the frame file is imported for copies in chunks of this size
    // Cap on Tier 2 Placed ReBAR allocations (UINT64_MAX: auto = min(rebar_heap - 64 MiB, 8% of current VRAM budget);
    // 0: disable Tier 2 placement and force safe fallbacks).
    uint64_t bar_budget_bytes = UINT64_MAX;
    // Turns a guest code address into "(module+rva)" for violation reports (PeLoader::locate_address).
    std::function<std::string(uint64_t)> describe_code;
    // Video memory budget for Tier 1 sparse pages/blocks:
    //   0               : no limit
    //   kLiveVramBudget : steer dynamically by live VK_EXT_memory_budget headroom (heapBudget - heapUsage) with
    //                     a fixed hysteresis (evict when headroom < 256 MiB, down to 512 MiB) and return wholly free
    //                     blocks above target; past the trigger the image heap's empty blocks go back too
    //   other non-zero  : explicit static byte cap on GpuMemory's Tier 1 pages/blocks
    uint64_t vram_budget_bytes = 0;
    // Time-aged idle StagingChunk retirement (default 15 s, proven in paired RTX 5080 A/B; 0 disables):
    // retire chunks untouched for >= staging_chunk_idle_ns with no in-flight copies or detile leases, unpinning their
    // host-import pages and re-queueing any dead-pool frames previously skipped inside them.
    uint64_t staging_chunk_idle_ns = 15'000'000'000ull;
    // One line per event for q36's live traces (pin, fill and its fate, abandon, bind, unbind, flush, completion,
    // host writes, faults); null: none.
    FILE* trace = nullptr;
    // Tests only: called inside resolve between the table lookup and the use of the record (contention checks).
    std::function<void(uint64_t va)> resolve_pause_for_test;
    // Include VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR on addressable guest buffers
    // (required when VK_KHR_acceleration_structure is enabled for GFX_NATIVE_RT=1).
    bool enable_rt_build_inputs = false;
    // One HostStagingSlabPool (non-DEVICE_LOCAL HOST_CACHED 8 MiB slabs) backs detile snapshots, direct
    // streamed-texture staging, copy-back, and video snapshots. 0: clamp(host RAM / 32, 256 MiB, 1 GiB).
    uint64_t staging_pool_cap_bytes = 0;
    // Read new mappings of DEVICE_LOCAL|HOST_VISIBLE memory in before their first copy (rebar_prefault.h): ArenaHeap
    // blocks and the FrameArena. amdgpu maps such memory a page per fault, upward only; the host's
    // GFX_REBAR_PREFAULT=0 turns it off.
    bool rebar_prefault = true;

    // Diagnostics (all off by default).
    bool write_census = false;  // per-class census of CPU writes the trackers see (stop report)
    bool event_compare = false; // compare published event bytes against the frame file after the event
    bool event_untrack = true;  // record cleared placed_chunks subpages for write attribution (never with compare)
    // Checking/compare-only proof mode: overwrite GPU mirror (never CPU view) with 0xCD on MapDataStore post-event
    // mutations; ignored unless write_guard or event_compare is active.
    bool poison_map_data_mutations = false;
    uint64_t poison_map_data_caller_pc = 0x1404659f2ull; // MapDataStore placed_chunks return PC (relocated by host/app)
    // Opt-in fine-grained memory diagnostic telemetry (state_mu per-holder hold/wait timings, RawView upload
    // class/caller attribution, flush listener timings). Default OFF for zero overhead on production hot paths.
    bool trace_memory_diag = false;
    double memory_audit_period_s = 0; // > 0: audit GPU-visible bytes against the frame file every this many seconds
    bool log_address_views = false;   // one stderr line per storage fill (with the graphics layer's view log)
    // Slow-staging subphase trace (TSV) for staging waits of at least staging_trace_min_us; empty: none.
    std::string staging_trace_out;
    uint64_t staging_trace_min_us = 2000;
    bool stop_on_alloc_refused = false; // diagnostics: a refused host allocation (gfx.alloc_refused) stops the run
    // amdgpu: the kernel's count of this process's evicted VRAM (DRM fdinfo) and the card's GTT use steer the live
    // budget like a page-out (CardMemory::Ledger::steer_short). Off: they are only reported (metrics.gpu_memory, the
    // HUD's paged-out figure). The host maps GFX_AMDGPU_STEER=1.
    bool amdgpu_steer = false;
    // Targeted memory watchpoint ranges (GFX_MEM_WATCH, up to kMaxMemWatchRanges; empty = zero overhead).
    std::vector<MemWatchRange> mem_watch_ranges;
};

// How a resource's memory is used, from its descriptor (the graphics layer reads these at creation).
// Slot 2 is split per allocation rather than imported wholesale because sequential shader reads through a host import
// measured ~20x slower than video memory on the RTX 5080 (43.7 vs 885 GiB/s).
enum ResourceAccess : uint32_t {
    kGpuReadOnly = 0,
    kGpuWrites = 1,      // render target, depth, UAV or copy destination: the card may hold newer bytes
    kCpuWrites = 2,      // descriptor +0x10 bits 3-4 == 1: the CPU rewrites it after creation (rotating inputs,
                         // 0x1456ff749 / 0x1456ff792 -> CPU copies at 0x14329a576 / 0x14329a9d5)
    kCpuReads = 4,       // bits 3-4 == 2: the CPU reads it after GPU work (read-back sets, 0x141d41012 -> 0x14082c84a)
    kImageBacked = 16,   // texture whose only copy is its host VkImage (render targets, depth, UAV textures the GPU
                         // writes): no card page of the mirror is bound, copied or pinned for it at resource_created
                         // (pages are bound on demand if the memory is later used as a buffer: note_address_view,
                         // resolve).
    kTextureSource = 32, // placed guest-backed texture whose only declared use is texture sampling/detile: on an arena
                         // alias, tracks texture-source coverage without allocating/restoring a raw VRAM mirror or
                         // setting raw cover (a late raw buffer/BDA consumer materializes on demand).
};
// The CPU-access field of a buffer descriptor (grcResource_InitHeader 0x140320090 packs it at +0x10 bits 3-4).
inline uint32_t access_from_descriptor_field(uint32_t bits3_4) {
    return ((bits3_4 & 1) ? kCpuWrites : 0) | ((bits3_4 & 2) ? kCpuReads : 0);
}

// ---------------------------------------------------------------- what the graphics layer gets back
struct GpuSpan {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;         // byte offset of the game address inside `buffer`
    uint64_t device_address = 0; // final address for descriptors and shaders (vkGetBufferDeviceAddress + offset)
    uint64_t bytes = 0;          // bytes from the address to the end of the range this buffer covers
    Row row = Row::NotGpu;
};

// The graphics layer's next submission waits on this (timeline semaphore, value).
struct SyncPoint {
    static constexpr uint8_t kTimelineCauseFresh = 1u << 0;
    static constexpr uint8_t kTimelineCauseVis = 1u << 2;
    static constexpr uint8_t kTimelineCauseCompact = 1u << 3;

    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t value = 0;
    // Bitmask of kTimelineCause* categories that advanced `timeline` since the last q0 timeline wait.
    uint8_t timeline_causes = 0;
};

// One graphics-layer reader queue whose submissions read buffers resolved from GpuMemory.
// `last_submitted` returns the value of its latest submission posted to the submitter (published after the post)
// and must not take locks.
struct Reader {
    VkSemaphore timeline = VK_NULL_HANDLE;
    std::function<uint64_t()> last_submitted;
    // Optional timeline target for deferred retirement on this queue; when unset, defaults to `last_submitted() + 1`.
    // Multi-queue callers return `last_submitted() + 1` only while this queue has queued/in-progress submissions and
    // `last_submitted()` when idle so an idle async compute queue never blocks retirement forever.
    std::function<uint64_t()> retire_target;
};

// One access the guard caught.
struct Violation {
    uint64_t address = 0;    // the byte the CPU wrote
    uint64_t writer = 0;     // the code address of the writing instruction
    std::string writer_text; // `writer` as "(module+rva)" when a describer is set
    const char* pool = "";   // the q20 pool of the page
    enum class Kind : uint8_t {
        LiveResource,          // inside a resource the host copied to video memory at its creation
        StorageFilled,         // a page storage filled and the host copied, with no resource over it yet
        Neighbour,             // a guarded 4 KiB page, outside any live resource (shares the page with one)
        CpuReadOfGpuData,      // a CPU read of a page the GPU may have written (served: read back from the card)
        CpuWriteOfGpuData,     // a CPU write to such a page (served: read back, written, copied up at the next flush)
        ReadOfGpuOnlyPayload,  // the first CPU read of an op-2 payload after its fill (served from the frame file)
        WriteOfGpuOnlyPayload, // a CPU write to one (copied up at the next flush)
    } kind = Kind::LiveResource;
    bool read = false;                             // the access was a read
    uint64_t resource_base = 0, resource_size = 0; // LiveResource only
};

enum class UploadSource : uint8_t {
    Other,
    StorageFill,
    VideoDecode,
    PlacedChunks,
    ExplicitWriteback,
    ColdFault,
    HotScan,
    HostWrite,
    Count
};
using UploadBytes = std::array<uint64_t, static_cast<size_t>(UploadSource::Count)>;

enum class UploadReason : uint8_t {
    BindRebind,
    ResourceCover,
    RawView,
    DetileSeedRestore,
    WatchRepair,
    Detach,
    ProducerDirect,
    Other,
    Count
};
using UploadReasonBytes = std::array<uint64_t, static_cast<size_t>(UploadReason::Count)>;

inline constexpr size_t kUploadSourceCount = static_cast<size_t>(UploadSource::Count);
inline constexpr size_t kUploadReasonCount = static_cast<size_t>(UploadReason::Count);
inline constexpr size_t kCopyWaitCauseMixed = kUploadSourceCount * kUploadReasonCount;

struct Stats {
    UploadBytes upload_bytes_by_source{};
    UploadReasonBytes upload_bytes_by_reason{};
    uint64_t upload_bytes = 0; // bytes copied frame file -> video memory by DMA
    uint64_t video_host_only_bytes_avoided = 0;
    uint64_t placed_host_only_bytes_avoided = 0;
    uint64_t upload_gpu_ns = 0;  // GPU time of those copies (timestamps)
    uint64_t cpu_copy_bytes = 0; // bytes this component copied with the CPU (stays 0 by design)
    uint64_t vram_pages = 0;     // video-memory pages in use
    uint64_t vram_blocks = 0;
    uint64_t staging_chunks = 0;      // imported chunks of the frame file (cumulative installs)
    uint64_t staging_pin_ns = 0;      // time flush() blocked importing/waiting on staging chunks
    uint64_t staging_prepin_hits = 0; // staging chunks already pre-pinned ahead of flush()
    uint64_t shared_imports = 0;      // imports of shared ranges and resources
    uint64_t dmabuf_runs_max = 0;     // dma-buf imports only: most runs of frames one gathered (the kernel takes 1024)
    uint64_t shared_resources = 0;    // CPU-accessed resources in a video region, shared instead of copied
    uint64_t guard_faults = 0;        // writes the guard caught on read-only pages
    uint64_t guard_rearmed_pages = 0;
    uint64_t violations_total = 0;      // total guard violations classified
    uint64_t violations_suppressed = 0; // repeated guard violations folded into per-site counts (repairs still run)
    // no-access faults (the guard seeing reads), served on the service thread
    uint64_t served_reads = 0, served_writes = 0;
    uint64_t gpu_only_payload_reads = 0; // q36: CPU reads of op-2 payloads
    uint64_t readbacks = 0;              // 64 KiB frames copied card -> frame file
    uint64_t card_write_ranges = 0;      // card_writes calls; frames they made card-owned
    // storage through the resolver and the hook (q36 lifetime trace)
    uint64_t pins = 0;             // frames resolved (pinned) for a write
    uint64_t resolver_refused = 0; // frame ids the resolver refused (malformed, unallocated, freed)
    uint64_t fills = 0, fills_abandoned = 0;
    uint64_t fills_unbound = 0;                                  // frame not bound in the alias when its fill completed
    uint64_t copy_back_bytes = 0;                                // record_copy_back: bytes copied back
    uint64_t copy_back_pool_calls = 0, copy_back_pool_bytes = 0; // HostStagingSlabPool-backed copy-back calls & bytes
    uint64_t fills_after_unmap = 0;       // frame mapped nowhere (unmapped or freed) at completion: not copied
    uint64_t fills_into_reused_frame = 0; // frame reused during the write (impossible while pins defer frees)
    uint64_t fills_outside_pool = 0;      // frame not in the page pool (q36: every destination frame is a pool frame)
    // storage writes by address
    uint64_t host_writes = 0, host_writes_tracked = 0;
    static constexpr size_t kHostWriteSources = static_cast<size_t>(HostWriteSource::Count);
    uint64_t host_writes_by_source[kHostWriteSources] = {};
    uint64_t flush_value = 0, completed_value = 0; // timeline: last submitted, last complete
    uint64_t guard_dropped = 0;                    // fault records lost (ring full): a checking run with any is invalid
    uint64_t protect_repairs = 0;            // copied pages the game re-protected: copied again, no longer watched
    uint64_t resolver_waits = 0;             // storage waited for the upload of an earlier fill of the frame (lease)
    uint64_t detile_prepared_waits = 0;      // wait_detile_writer blocked on detile_cv for a prepared detile
    uint64_t detile_q0_waits = 0;            // wait_detile_writer blocked on wait_q0(needed)
    uint64_t host_write_detile_waits = 0;    // wait_detile_writer waits triggered by host_write_begin
    uint64_t host_write_copy_flushes = 0;    // flush_copies() calls inside host_write_begin
    uint64_t host_write_lock_waits = 0;      // contended m.mu acquisitions in host_write_begin
    uint64_t host_write_lock_retries = 0;    // nonblocking try_host_write_begin calls that hit contended state_mu
    uint64_t host_write_lock_retry_hits = 0; // ... and acquired state_mu within the bounded pause spin
    uint64_t host_write_lock_retry_ns = 0;   // total monotonic ns spent in try_host_write_begin pause retries
    uint64_t host_write_pending_copies_elided = 0; // queued PendingCopy spans elided instead of nested flush_copies()
    uint64_t leases_released = 0;                  // frames unpinned after the upload reading them executed
    uint64_t retire_pending = 0; // objects and pages waiting for this queue and the readers to pass them
    uint64_t evictions = 0, budget_completed_queries = 0;
    uint64_t over_budget_reports = 0; // flushes that found the card over the driver's budget (reported, 5 s apart)
    uint64_t squeezed_reports = 0;    // ... the budget > 1 GiB under what the page pool was sized for (5 s apart)
    uint64_t detile_released_frames = 0, detile_restored_frames = 0; // release_detiled's, and brought back
    uint64_t staging_released = 0;                                   // chunks released by the pin limit
    uint64_t staging_pinned_bytes = 0;                               // live frame-file staging chunk imports
    uint64_t staging_transient_imports = 0;
    uint64_t staged_upload_bytes = 0;        // cumulative bytes uploaded via immutable staging (detach + hot sources)
    uint64_t staged_upload_copies = 0;       // cumulative copies uploaded via immutable staging
    uint64_t staged_staging_peak_bytes = 0;  // peak mapped upload slab capacity
    uint64_t staged_inflight_peak_bytes = 0; // peak live immutable payload bytes concurrently in flight
    uint64_t staged_cap_fallbacks = 0;       // copies that fell back to live-source exclusion at cap
    uint64_t staged_backing_fallbacks = 0;   // subset of cap_fallbacks with cap space but insufficient slot space
    uint64_t avoided_live_source_waits = 0;  // writer admissions that avoided a live-source wait via staged uploads
    uint64_t partitioned_fresh_batches = 0;  // wait-free fresh copy batches split ahead of visible overwrites/rebinds
    uint64_t partitioned_fresh_bytes = 0;    // cumulative bytes uploaded in partitioned wait-free fresh batches
    uint64_t pinned_bytes = 0;               // host memory pinned by imports (staging chunks, shared ranges, resources)
    uint64_t address_views = 0;              // note_address_view events
    uint64_t guard_mprotects = 0;
    uint64_t region_slots = 0;            // region record slots in use (reused after retirement)
    uint64_t seeds_deferred = 0;          // copies held because storage was writing their frame
    uint64_t reader_waits = 0;            // batches that waited for earlier readers before replacing or overwriting
    uint64_t reader_waits_all_queues = 0; // reader-wait flushes that waited on every submitted reader queue
    uint64_t reader_waits_narrowed = 0;   // reader-wait flushes that elided >= 1 submitted reader queue edge
    uint64_t reader_waits_elided_peer_edges = 0; // total submitted reader queue wait edges elided (completed/predating)
    uint64_t reader_waits_peer_queues = 0;       // reader-wait flushes that waited on any reader other than reader[0]
    enum ReaderWaitCause : uint32_t {
        kReaderWaitRebind = 0,
        kReaderWaitDirectPrefix = 1,
        kReaderWaitDirectSuffix = 2,
        kReaderWaitDirectMirror = 3,
        kReaderWaitOwned = 4,
        kReaderWaitOp2 = 5,
        kReaderWaitCopiesEpoch = 6,
        kReaderWaitCopiesFlags = 7,
        kReaderWaitCauseCount = 8
    };
    uint64_t reader_waits_by_cause[kReaderWaitCauseCount] = {};
    // Detailed Pillar 3 attribution for kReaderWaitCopiesEpoch and m.timeline submits / q0 waits.
    uint64_t reader_waits_copies_epoch_by_source[kUploadSourceCount] = {};
    uint64_t reader_waits_copies_epoch_by_reason[kUploadReasonCount] = {};
    uint64_t reader_waits_copies_epoch_q0 = 0;               // copies_epoch flushes waiting on reader[0] (q0)
    uint64_t reader_waits_copies_epoch_peer = 0;             // copies_epoch flushes waiting on any peer reader (q1..q4)
    uint64_t reader_waits_copies_epoch_unexposed_elided = 0; // copies promoted wait-free via unexposed subpages
    uint64_t reader_waits_copies_epoch_unbound_elided = 0;   // copies promoted wait-free via passed unbound_epoch
    uint64_t reader_waits_copies_epoch_retired_elided = 0;   // copies promoted wait-free via passed subpage retire
    uint64_t reader_waits_copies_epoch_watermark_narrowed = 0; // reader edges tightened below active_readers[i].value
    uint64_t narrow_rebind_quiescent_frames = 0; // idle frames whose vram_epoch advanced on quiescent rebind
    // where a flush's wall time goes, nanoseconds summed by phase in the order they run, and how many flushes
    enum FlushPhase : uint32_t {
        kFlushLock,      // waiting for the component's lock
        kFlushReclaim,   // freeing what earlier flushes retired
        kFlushBudget,    // eviction and the driver's figures
        kFlushPending,   // held copies, faults, re-armed pages, grants ending, map checks
        kFlushScan,      // the scans for CPU writes
        kFlushStaging,   // importing the frame-file chunks the copies read
        kFlushBinds,     // collecting sparse binds and posting them
        kFlushRingWait,  // waiting for the copy command buffer this flush reuses
        kFlushCopies,    // recording the copies and posting them
        kFlushRetire,    // what becomes free, and the change ranges collected
        kFlushGuardOps,  // page protections changed
        kFlushUnpin,     // storage leases released
        kFlushUnmaps,    // the graphics layer told what was unmapped (its unmap hooks)
        kFlushListeners, // the graphics layer told what changed
        kFlushTrim,      // the graphics layer asked to trim under budget pressure
        kFlushSpare,     // the spare video-memory block
        kFlushPhases
    };
    uint64_t flushes = 0, flush_ns[kFlushPhases] = {};
    uint64_t host_write_waits = 0;       // writes by address that waited for a copy of their frames
    uint64_t blocks_returned = 0;        // wholly free video-memory blocks returned past the budget
    uint64_t blocks_made_locked = 0;     // blocks allocated under the component's lock (no spare was ready)
    uint64_t spare_blocks = 0;           // 1 while a block is ready for the next one needed
    uint64_t guard_protect_failures = 0; // mprotect failures in the fault handler: a checking run with any fails
    uint64_t writes_without_commit = 0;  // --checking commit-contract violations (CPU write without subsequent commit)
    // Discrete placement counters (memory-placement.md)
    uint64_t tier2_placed_bytes = 0;  // currently live Tier 2 Placed ReBAR bytes
    uint64_t tier2_placed_count = 0;  // cumulative Tier 2 Placed ReBAR allocations
    uint64_t placed_sysmem_bytes = 0; // currently live Vulkan-native WB-sysmem placed bytes (0 VRAM)
    uint64_t placed_sysmem_count = 0; // cumulative WB-sysmem placed allocations
    // Demand-backed slot 2 (set_demand_resource_heap): the heap's reserved bytes (0: not demand-backed), the bytes of
    // its 64 MiB chunks on the card now and at most, and the spans committed and released (cumulative).
    uint64_t slot2_demand_virtual_bytes = 0;
    uint64_t slot2_demand_live_bytes = 0, slot2_demand_peak_bytes = 0;
    uint64_t slot2_demand_commits = 0, slot2_demand_releases = 0;
    uint64_t slot2_cpu_only_live_bytes = 0, slot2_cpu_only_peak_bytes = 0;
    uint64_t slot2_cpu_only_commits = 0, slot2_cpu_only_releases = 0;
    uint64_t vram_oom_recoveries = 0;        // VRAM allocations that succeeded on retry after make_room_locked recovery
    uint64_t slot2_vram_reclaim_retries = 0; // demand slot-2 VRAM retries attempted after active VRAM reclamation
    uint64_t slot2_sysmem_fallbacks = 0; // demand slot-2 spans placed in host-visible sysmem after VRAM recovery failed
    // FrameArena direct memcpy commit stats.
    uint64_t frame_commit_prefix_bytes = 0; // direct memcpy bytes committed to FrameArena prefix (Ranges A/B descs)
    uint64_t frame_commit_prefix_calls = 0; // direct memcpy commit calls on FrameArena prefix
    uint64_t frame_commit_suffix_bytes = 0; // direct memcpy bytes committed to FrameArena suffix (Range E + sub390)
    uint64_t frame_commit_suffix_calls = 0; // direct memcpy commit calls on FrameArena suffix
    // Checking-mode FrameArena Range A prefix & Range E suffix verification counters (0 when off).
    uint64_t frame_prefix_spot_checks = 0;
    uint64_t frame_prefix_spot_mismatches = 0;
    uint64_t frame_suffix_spot_checks = 0;
    uint64_t frame_suffix_spot_mismatches = 0;
    // Targeted memory watchpoint (GFX_MEM_WATCH) counters (0 when unset).
    uint64_t mem_watch_hits = 0;
    uint64_t mem_watch_suppressed = 0;
    uint64_t frame_suffix_ring_wrap_checks = 0;
    uint64_t frame_suffix_ring_wrap_hazards = 0;
    uint64_t frame_suffix_ring_cross_reads = 0; // of those: the next frame reading the slot (ring_hazard_kind.h)
    uint64_t frame_sub390_sweep_checks = 0;
    uint64_t frame_sub390_sweep_mismatches = 0;
    uint64_t frame_suffix_fixed_hazard_checks = 0;
    uint64_t frame_suffix_fixed_hazards = 0;
    uint64_t frame_suffix_gpu_write_checks = 0;
    uint64_t frame_suffix_gpu_write_violations = 0;
    // Checking-mode Slot 2 demand-free-while-in-flight verification counters (0 when --checking is off).
    uint64_t slot2_free_checks = 0;
    uint64_t slot2_free_hazards = 0;
    uint64_t slot2_active_intervals = 0;
    uint64_t host_heap_live_bytes =
        0; // live bytes suballocated from HostHeap (Pool 0 + READBACK committed buffers + external descriptor heaps)
    uint64_t host_heap_block_bytes = 0; // total Vulkan block bytes owned by HostHeap
    // ArenaHeap (per-chunk / per-subpage-page mapped device-local buffers).
    uint64_t arena_heap_blocks = 0;
    uint64_t arena_heap_block_bytes = 0;
    uint64_t arena_heap_live_chunks = 0;
    uint64_t arena_heap_live_bytes = 0;
    uint64_t arena_heap_peak_live_bytes = 0;
    uint64_t arena_heap_commit_calls = 0;
    uint64_t arena_heap_commit_bytes = 0;
    uint64_t arena_heap_bvh_skipped_chunks = 0;
    uint64_t arena_heap_bvh_skipped_bytes = 0;
    uint64_t ring_slots = 0;              // upload command-buffer ring capacity (grows on demand from initial 16)
    uint64_t ring_waits = 0;              // flushes that waited (outside mu) for an upload ring slot at the cap
    uint64_t budget_pressure_flushes = 0; // full flushes observed under live card budget pressure
    uint64_t budget_trim_calls = 0;       // Tier 1 budget-trim listener invocations outside mu
    // The pressure response by events (Impl::freeable_gen): walks of the idle frames made and skipped
    // (nothing that could make a frame evictable since a walk that left the target unmet), full responses (block
    // release and return) skipped, and graphics trims skipped.
    uint64_t budget_walks = 0, budget_walks_skipped = 0;
    uint64_t budget_pressure_skipped = 0, budget_trims_skipped = 0;
    uint64_t detile_host_pages = 0, detile_mirror_pages = 0, detile_zero_pages = 0;
    uint64_t detile_pages_skipped_unselected = 0; // nominal pages skipped outside DetilePageRequest::selected_pages
    uint64_t detile_host_leases_deduped = 0;      // duplicate host-lease arm requests avoided across a detile batch
    enum DetileMirrorReason : uint32_t {
        kMirrorNotArena = 0,
        kMirrorCpuView,
        kMirrorOtherCpu,
        kMirrorMultiVideo,
        kMirrorPinned,
        kMirrorGpuWritten,
        kMirrorPoolInactive,
        kMirrorNoChunkBda,
        kMirrorRace,
        kMirrorReasonCount
    };
    uint64_t detile_mirror_reasons[kMirrorReasonCount] = {};
    // Options::reclaim_dead_pool_ram: freed 64 KiB pages published by the game, page-pool frames marked dead, marks
    // dropped by reuse before the punch, frames and coalesced fallocate calls punched, and provenance records dropped
    // on a full ring.
    uint64_t dead_pool_freed_pages = 0, dead_pool_frames_marked = 0, dead_pool_reused = 0;
    uint64_t dead_pool_punched_frames = 0, dead_pool_punch_calls = 0;
    uint64_t dead_pool_provenance_dropped = 0;
    // HostStagingSlabPool (detile snapshots, op=2 ring pages, copy-back pages, video snapshots):
    // cap, mapped slabs, pages handed out by client (upload / detile / op=2 / copy-back / video_snapshot), slabs
    // created and freed, and refused requests.
    static constexpr size_t kStagingPoolClients = 5;
    uint64_t video_snapshot_pages = 0, video_snapshot_peak_pages = 0;
    uint64_t staging_pool_cap_bytes = 0, staging_pool_slab_bytes = 0, staging_pool_peak_slab_bytes = 0;
    uint64_t staging_pool_live_bytes = 0, staging_pool_peak_live_bytes = 0;
    uint64_t staging_pool_client_bytes[kStagingPoolClients] = {};
    uint64_t staging_pool_client_peak_bytes[kStagingPoolClients] = {};
    uint64_t staging_pool_reserve_bytes[kStagingPoolClients] = {}; // each client's guaranteed share
    uint64_t staging_pool_max_bytes[kStagingPoolClients] = {};     // each client's hard ceiling (0: pool cap)
    uint64_t staging_pool_slabs_created = 0, staging_pool_slabs_freed = 0, staging_pool_denials = 0;
    bool staging_pool_device_local = false; // the slabs' memory type is DEVICE_LOCAL (unified memory only)
    // Always-on silent-anomaly counters.
};

struct EventCompareStats {
    uint64_t published_spans = 0;
    uint64_t published_bytes = 0;
    uint64_t published_non_copied = 0;
    uint64_t published_rejected_retired = 0;
    uint64_t published_deferred = 0;
    uint64_t published_partial_pages = 0;
    uint64_t published_on_claimed_pages = 0;
    uint64_t retired_calls = 0;
    uint64_t retired_spans = 0;
    uint64_t retired_bytes = 0;
    uint64_t retire_queue_overflows = 0;
    uint64_t retire_queue_inline_fallbacks = 0;

    // Step 5 (cleared placed_chunks families removed from write tracking; active when !event_compare):
    uint64_t cleared_spans = 0;
    uint64_t cleared_bytes = 0;
    uint64_t untracked_pages_now = 0;
    uint64_t untracked_pages_peak = 0;
    uint64_t untracked_pages_total = 0;
    uint64_t retracked_on_retire = 0;
    uint64_t retracked_on_overwrite = 0;
    uint64_t retracked_on_unmap = 0;
    uint64_t retracked_on_card_write = 0;
    uint64_t cleared_candidate_scan_hits =
        0;                              // M2: dirty 4 KiB pages scanned inside placed_event_ranges (post-event write!)
    uint64_t retracked_on_scan_hit = 0; // M2: pages dropped from placed_event_ranges on scan hit
    uint64_t untracked_guard_violations =
        0; // M2: CPU writes faulting on live PROT_READ-guarded placed_untracked_ranges (contract violation!)
    uint64_t untracked_guard_retire_races =
        0;                               // M2: benign CPU writes hitting PROT_READ between lock-free retire and drain
    uint64_t retracked_on_violation = 0; // M2: pages dropped from placed_untracked_ranges on PROT_READ violation

    // Comparison mode (Options::event_compare): every scan-detected changed byte classified against live events.
    uint64_t scan_pages = 0;
    uint64_t scan_unchanged_pages = 0;
    uint64_t scan_pages_no_baseline = 0;
    uint64_t bytes_published_same_lifetime = 0;
    uint64_t bytes_published_then_retired = 0;
    uint64_t bytes_changed_after_event = 0;
    uint64_t bytes_never_named = 0;
    uint64_t bytes_never_named_declared = 0;
    uint64_t bytes_never_named_undeclared = 0;
    uint64_t bytes_scanned_before_event_undeclared = 0;
    uint64_t bytes_scanned_before_event_declared = 0;
    uint64_t ranges_published_same_lifetime = 0;
    uint64_t ranges_changed_after_event = 0;
    uint64_t ranges_never_named = 0;

    // Checking/compare-only MapDataStore mutation poison proof mode (Options::poison_map_data_mutations).
    uint64_t poisoned_subpages = 0;
    uint64_t poisoned_bytes = 0;
    uint64_t poisoned_ranges = 0;
    uint64_t poison_lifted = 0; // active poison spans cleared by a newer live publish or clean retirement
};

struct FrameFixedSpan {
    uint64_t lo = 0; // inclusive guest VA
    uint64_t hi = 0; // exclusive guest VA (lo < hi)
};

enum class RawViewClass : uint8_t {
    Op0 = 0,   // alias_binds && cpu_view_maps
    Op2 = 1,   // alias_binds && !cpu_view_maps
    Video = 2, // non-alias GPU-written / video mirror
    Other = 3,
    Count = 4,
};

enum class RawViewCaller : uint8_t {
    Unset = 0,
    Resolve,
    NoteAddressView,
    PrepareCardWriteDestinations,
    RecordCopyBack,
    MapChecks,
    Other,
    Count,
};

enum class StateMuHolder : uint8_t {
    Other = 0, // catch-all for direct acquisitions without a named tag scope
    FlushMain,
    FlushTier2Monitor,
    FlushBudgetTrim,
    Wait,
    HasPendingWork,
    ReleaseLeases,
    PreMapWritable,
    SettleColdFault,
    SettleDetileFault,
    ExclusiveTex,
    PrepareCardWrites,
    CopyBack,
    HostWriteBegin,
    TryHostWriteBegin,
    HostWriteEnd,
    CardWrites,
    SpareBlock,
    RestoreReleasedRange,
    BindVideoOnlyRange,
    FilledRunFallback,
    EventPublish,
    EventWritten,
    Resolve,
    Observer,
    Shutdown,
    Count,
};

enum class FlushListenerId : uint8_t {
    Unmap = 0,
    Change = 1,
    BudgetTrim = 2,
    Count = 3,
};

struct MemoryDiagStats {
    struct RawViewBucket {
        uint64_t bytes = 0;
        uint64_t copies = 0;
    };
    struct VramPagesByOwner {
        uint64_t op0 = 0;
        uint64_t op2 = 0;
        uint64_t op2_gpu = 0;
        uint64_t op2_raw_gpu = 0;
        uint64_t op2_view = 0;
        uint64_t op2_res = 0;
        uint64_t slot2 = 0;
        uint64_t video_only = 0;
        uint64_t idle = 0;
    };
    struct StateMuHolderSnapshot {
        uint64_t acquires = 0;
        uint64_t wait_ns = 0;
        uint64_t hold_ns = 0;
        uint64_t max_hold_ns = 0;
    };
    struct FlushListenerSnapshot {
        uint64_t calls = 0;
        uint64_t cb_ns = 0;
        uint64_t max_cb_ns = 0;
        uint64_t prep_ns = 0;
        uint64_t items = 0;
    };

    bool trace_enabled = false;
    uint64_t raw_view_total_bytes = 0;
    uint64_t raw_view_total_copies = 0;
    std::array<RawViewBucket, static_cast<size_t>(RawViewClass::Count)> raw_view_by_class{};
    std::array<RawViewBucket, static_cast<size_t>(RawViewCaller::Count)> raw_view_by_caller{};
    VramPagesByOwner vram_pages{};
    uint64_t state_mu_total_acquires = 0;
    uint64_t state_mu_total_wait_ns = 0;
    uint64_t state_mu_total_hold_ns = 0;
    std::array<StateMuHolderSnapshot, static_cast<size_t>(StateMuHolder::Count)> state_mu_by_holder{};
    std::array<FlushListenerSnapshot, static_cast<size_t>(FlushListenerId::Count)> flush_listeners{};
};

class CopyBackLease {
  public:
    ~CopyBackLease();
    // Optional for one-shot callers; call at each GPU submission of a replayable recording so `complete_to_host()`
    // runs once per submission while remaining idempotent on duplicate calls. Overlapping concurrent GPU executions of
    // the same pool-backed lease share its staging pages, so callers must serialize replay submissions on one queue or
    // wait for prior completion before re-submitting.
    void mark_submitted();
    // Copies GPU-written bytes from HostStagingSlabPool pages into the frame file (`m.view`). MUST be called from
    // `pre_fence_callbacks` strictly before fences/labels become visible to the game, and while this lease (holding
    // frame pins and `copy_back_leases` punch guards) is still alive. Safe and idempotent per submission, a no-op on
    // non-pool leases, and NEVER called by `~CopyBackLease()` (abandoned unsubmitted recordings never overwrite host
    // memory).
    void complete_to_host();
    // True when this lease staged into HostStagingSlabPool pages (requiring `complete_to_host()` after GPU execution).
    bool is_pool_backed() const noexcept;
    CopyBackLease(const CopyBackLease&) = delete;
    CopyBackLease& operator=(const CopyBackLease&) = delete;

  private:
    friend class GpuMemory;
    struct State;
    explicit CopyBackLease(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};
class DetileReadLease {
  public:
    ~DetileReadLease();
    void mark_submitted(uint64_t q0_serial);
    // True when this lease holds host-import staging reads (false when it pins only mirror VkBuffers, P0-06).
    bool has_host_reads() const;
    DetileReadLease(const DetileReadLease&) = delete;
    DetileReadLease& operator=(const DetileReadLease&) = delete;

  private:
    friend class GpuMemory;
    struct State;
    explicit DetileReadLease(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};
struct DetilePagePlan {
    uint64_t table_base_va = 0;
    std::vector<VkDeviceAddress> page_bdas;
    std::shared_ptr<DetileReadLease> lease;
    bool needs_flush = false, has_card_written_source = false;
};

struct DemandCpuOnlyIdentity {
    bool is_demand_cpu_only = false; // true when [va, va+bytes) was classified as Slot-2 demand (non-GPU-placed)
    bool live = false;               // true when live CpuOnly sub-extents covered [va, va+bytes) at snapshot time
    uint64_t region_gen = 0;         // RegionState::demand_gen
    uint64_t chunk_gen_hash = 0;     // combined hash of covering demand_cpu_only_gen[c0..c1]
    uint64_t extent_gen = 0;         // combined alloc_gen of covering live sub-extents
};

struct DetilePageRequest {
    uint64_t layout_va = 0;
    uint64_t layout_bytes = 0;
    uint64_t fallback_va = 0;
    uint64_t fallback_bytes = 0;
    // Optional sorted, coalesced half-open [first_page, last_page_excl) intervals relative to
    // (layout_va & ~(kPage - 1)). Empty selects all pages in [layout_va, layout_va + layout_bytes)
    // (or the fallback span) for backward compatibility.
    std::vector<std::pair<uint32_t, uint32_t>> selected_pages;
    // Optional expected Slot-2 demand CpuOnly backing identity captured at detile classification time so
    // whole-region teardown, chunk release/recommit, or same-VA replacement cleanly returns retired=1 instead
    // of falling through to strict resolve().
    bool expect_demand_cpu_only = false;
    uint64_t expected_region_gen = 0;
    uint64_t expected_chunk_gen_hash = 0;
    uint64_t expected_extent_gen = 0;
};

struct DetileBatchPlan {
    std::vector<bool> resolved;
    // Parallel to `resolved`: non-zero when a Slot-2 CpuOnly detile request's backing is already draining/released/
    // retired so vk_detile cleanly skips the freed texture instead of falling through to strict GPU resolve().
    std::vector<uint8_t> retired;
    std::vector<uint64_t> table_base_va;
    std::vector<std::vector<VkDeviceAddress>> page_bdas;
    std::shared_ptr<DetileReadLease> lease;
    bool needs_flush = false, has_card_written_source = false;
};

// ---------------------------------------------------------------- the component
class GpuMemory final : public host::mem::GpuObserver {
  public:
    GpuMemory();
    ~GpuMemory() override;
    GpuMemory(const GpuMemory&) = delete;
    GpuMemory& operator=(const GpuMemory&) = delete;

    // Creates the timeline, the command pool and the guard. Call before host::mem::set_observer(this) and before the
    // game reserves memory. False (with the reason on stderr) if the device lacks what DeviceRequirements adds.
    bool initialize(const DeviceContext& ctx, const Options& options = {});
    // Waits for this queue, releases every remaining storage lease, and frees everything. Caller must idle the
    // graphics layer's queues and stop guest/storage writers before calling shutdown().
    void shutdown();

    // ---- the graphics layer's calls
    // Resolves [game_gpu_va, +length) lock-free through AddressDirectory.
    // Arena addresses are the GPU alias (q21); every other pool's GPU address is its CPU address.
    // Stops loudly for an address the GPU cannot see.
    GpuSpan resolve(uint64_t game_gpu_va, uint64_t length);
    GpuSpan try_resolve(uint64_t game_gpu_va, uint64_t length);
    struct CaptureRange {
        uint64_t address, bytes;
    };
    // Supply resolved_guest to consider same-BDA RT pool aliases and fall back to reverse BDA lookup when
    // the capture's guest hint does not cover the requested extent.
    GpuSpan existing_capture_span(uint64_t guest, uint64_t device, uint64_t bytes, CaptureRange* backing = nullptr,
                                  uint64_t* resolved_guest = nullptr);
    uint64_t device_address(uint64_t game_gpu_va, uint64_t length) {
        return resolve(game_gpu_va, length).device_address;
    }
    uint64_t try_device_address(uint64_t game_gpu_va, uint64_t length) {
        return try_resolve(game_gpu_va, length).device_address;
    }
    // True when [va, va + bytes) targets a committed GPU-RO object (Tier-3 descriptor heap / Range A-B prefix /
    // Range E committed suffix, streamed arena alias, or a VideoAtEvent kGpuReadOnly resource with no GPU-writable
    // alias). Slot 71/72 GPU writes into committed GPU-RO storage stop loudly.
    bool is_gpu_readonly_committed(uint64_t va, uint64_t bytes) const;
    // True when `va` lies inside the 64 KiB uncached fence/flag/marker block (0x1424786b9) and no GPU resource or
    // explicit import has bound it (slot-71 writes retire on the CPU without importing the block into Vulkan).
    bool is_uncached_fence_block_unimported(uint64_t va) const noexcept;
    // A resource was created at this address (device slot 133 CreatePlacedResource, depth blocks, render targets):
    // the event at which created-at-address memory is copied to video memory or imported.
    // `access` (ResourceAccess bits): a resource the CPU writes or reads after creation is backed by its own pages,
    // shared (host-pointer import), never copied; kGpuWrites makes the CPU's view of a copied resource no-access in
    // checking mode, so CPU reads are served from the card.
    // `owner` tells apart placed resources that alias at one base (the layer passes its resource object).
    void resource_created(uint64_t game_gpu_va, uint64_t bytes, uint32_t access = kGpuReadOnly, uint64_t owner = 0);
    void resource_destroyed(uint64_t game_gpu_va, uint64_t owner = 0);
    // Idempotent teardown for resources (such as spanning descriptor heaps) whose underlying regions may already have
    // been released before COM Release runs (e.g. grcGpuHeap_ReleaseGraphicsRanges -> gfxDescriptorHeap_Release).
    void resource_destroyed_if_live(uint64_t game_gpu_va, uint64_t owner = 0);
    // Storage finished writing these frame bytes (frame ids, as XMemAllocatePhysicalPages returns them).
    // Returns false if a frame's generation changed while it was leased (it cannot, while leases defer frees; storage
    // should fail the request if it ever does).
    bool pages_filled(const host::storage::FilledPageSpan* spans, size_t count);
    // The same, in the request's own terms (q36): the frame array (one id per 64 KiB of destination), the byte offset
    // in the first page (DestinationPageOffset) and the output byte count.
    bool pages_filled(const uint64_t* frame_ids, size_t count, uint32_t first_page_offset, uint64_t bytes);
    // The copy queue's page-mapping operation (q36: op 2 maps GPU-only pages into the arena's GPU alias through the
    // copy queue, 0x140f2cc7f, never through the CPU scatter). Maps frames[i] at alias_va + i*64 KiB; a 0 entry (or
    // frames == nullptr) unmaps that page. Applied at the next flush.
    // Returns true when any page replaced an already-mapped distinct live frame (A -> B remap).
    bool gpu_pages_mapped(uint64_t alias_va, const uint64_t* frame_ids, size_t count, uint64_t unmap_seq = 0,
                          std::vector<std::pair<uint64_t, uint64_t>>* out_changed_mapped_runs = nullptr,
                          uint64_t submit_seq = 0);
    bool gpu_pages_mapped_scatter(const uint64_t* alias_vas, const uint64_t* frame_ids, size_t count,
                                  uint64_t unmap_seq = 0,
                                  std::vector<std::pair<uint64_t, uint64_t>>* out_changed_mapped_runs = nullptr,
                                  uint64_t submit_seq = 0);
    // Monotonic sequence bumped at each guest-time unmap (tile unmap, physical-page unmap, region release) so an
    // async flush delivering pending unmaps never evicts address views created at or after that unmap.
    uint64_t unmap_seq() const noexcept;
    uint64_t advance_unmap_seq() noexcept;
    // Highest `unmap_seq` for which every non-async unmap has completed `unmap_listener` (including
    // `evict_buffer_views_in_index`). Lock-free acquire read used by `ThreadPersistentDirectViewCache` so unrelated
    // streaming unmaps do not thrash persistent direct SSBO views once drained.
    uint64_t unmap_drained_seq() const noexcept;
    void set_async_unmap_pending_count(uint32_t count) noexcept;
    // Storage gave up on a request whose frames it resolved (I/O error, cancellation): releases them like a fill
    // would, without copying anything.
    void pages_abandoned(const host::storage::FilledPageSpan* spans, size_t count);
    // The game returned [cpu_va, cpu_va + bytes) of the streaming arena's CPU view to its page pool (its allocation
    // freed): with Options::reclaim_dead_pool_ram, the whole 64 KiB pages' frames lose their frame-file bytes once only
    // the pool maps them. Lock-free and wait-free (called under the guest's page-pool lock).
    void note_pool_pages_freed(uint64_t cpu_va, uint64_t bytes) noexcept;
    // Storage is about to write [va, va+bytes) by address (a request without DestinationIsPhysicalPages): the pages
    // become writable for the write (read back first where the card may hold newer bytes and the write covers a 4 KiB
    // page only in part). host_write_end after the write and before IsComplete: its completion is the event that
    // copies bytes the GPU sees. Untracked memory costs one table lookup per 64 KiB.
    struct HostWriteRange {
        uint64_t va = 0;
        uint64_t bytes = 0;
    };
    uint64_t host_write_begin(uint64_t va, uint64_t bytes, HostWriteSource src = HostWriteSource::Other);
    // Batched host_write_begin / host_write_end for bursts of non-overlapping VA writes (e.g. DirectStorage VA publish
    // workers): lock-free pre-filters all ranges, acquires state_mu once for the whole batch (coalescing any GPU wait
    // or flush_copies), and writes a token per range (0 for untracked ranges).
    void host_write_begin_batch(const HostWriteRange* ranges, uint64_t* out_tokens, size_t count,
                                HostWriteSource src = HostWriteSource::Other);
    // Non-blocking variant for DirectStorage raw file-to-VA reads: if taking the write bracket would require
    // waiting on m.mu, an active detile lease, a pending/in-flight copy, or a checking-mode readback, sets
    // `would_block = true` and returns 0 without opening a token. Otherwise sets `would_block = false` and opens
    // a token just like host_write_begin().
    uint64_t try_host_write_begin(uint64_t va, uint64_t bytes, bool& would_block,
                                  HostWriteSource src = HostWriteSource::Other);
    void host_write_end(uint64_t token, bool written);
    void host_write_end_batch(const uint64_t* tokens, size_t count, bool written);
    // Exact-byte CPU publication and lock-free retirement keyed by allocation lifetime (Steps 3–4).
    // Does not remove any pages from write tracking yet (Step 4 compares events alongside scans).
    static uint64_t next_event_seq() noexcept;
    void publish_event_spans(const EventPublishSpan* spans, size_t count, EventSource source,
                             EventTrackPolicy policy = EventTrackPolicy::KeepTracked, uint64_t caller_pc = 0,
                             uint64_t seq = 0, const char* origin_label = nullptr);
    void publish_event_bytes(uint64_t cpu_va, uint64_t bytes, EventSource source,
                             EventTrackPolicy policy = EventTrackPolicy::KeepTracked, uint64_t caller_pc = 0,
                             uint64_t seq = 0, const char* origin_label = nullptr);
    // ---- demand-backed slot 2 (demand_slot2, default ON; the game's allocator hooks in app/slot2_demand.h)
    // The slot 2 resource heap is created as a PROT_NONE reservation with nothing on the card. The allocator hooks
    // commit each span its live allocations cover (one 64 MiB chunk, or the whole-chunk run of one larger allocation)
    // before the game receives the address, and release it when the last allocation in it is freed. Each span is one
    // non-sparse buffer in the card's CPU-visible memory, mapped at the game's address (no allocation crosses a span,
    // so each has one contiguous device address). Call set_demand_resource_heap before the game creates the heap.
    // Caveats (demand_slot2): padded high-end requests can fail near an extent start where stock fits,
    // allocations > 64 MiB inside the 250 MiB BVH sub-heap round to whole aligned chunks, and the Committed
    // reservation counts 3,840 MiB against host::mem title_budget instead of stock 2,199 MiB.
    static constexpr uint64_t kDemandChunkBytes = 64ull << 20;
    // When `prefer_wpool` is true (discrete GPUs without VK_EXT_map_memory_placed), XMemVirtualAlloc attempts a
    // single mapped ReBAR W-pool first and falls back loudly to demand-backed chunks if W-pool is refused.
    void set_demand_resource_heap(bool on, bool prefer_wpool = false);
    void set_force_demand_resource_heap_for_test(bool on) noexcept;
    // True on discrete GPUs without VK_EXT_map_memory_placed (Windows) when a slot 2 heap of `bytes` fits one
    // contiguous ReBAR W-pool allocation (Backing::External) instead of host-imported demand chunks.
    bool can_place_wpool_bytes(uint64_t bytes, uint64_t align = 2ull << 20) const;
    // 40-bit, 256-byte-aligned key written into RT acceleration-structure SRVs (dim 11) and RtTlasTable.
    // Guest VAs below 2^40 pass through verbatim; W-pool guest VAs >= 2^40 (e.g. Windows WDDM vkMapMemory at
    // 0x280_0000_0000) translate lock-free to their < 2^40 Vulkan device VA via AddressDirectory.
    uint64_t rtas_srv_key(uint64_t guest_va) const noexcept;
    // The demand-backed heap's range; false while there is none.
    bool demand_resource_heap(uint64_t& base, uint64_t& bytes) const;
    // [va, va + bytes): whole chunks of the heap (the last may end at the heap's end), none on the card. Places one
    // buffer over them, zeroed (bytes the frame file held there before the heap was reserved are copied in at a
    // chunk's first commit). Returns false if the demand region is closing/torn down concurrently; stops loudly on
    // invalid arguments or unrecoverable OOM.
    bool commit_demand_span(uint64_t va, uint64_t bytes);
    // The span committed at `va`: unmapped (the reservation is PROT_NONE there again) and freed once the GPU work
    // queued so far has executed.
    void release_demand_span(uint64_t va);
    // P5: Commit/release CPU-only Slot 2 spans (BVH sub-heap + pipeline cache shader blobs + placed texture/shadow
    // backing) in anonymous system RAM with zero VRAM allocation and a StorageClass::CpuOnly marker in
    // AddressDirectory. `suballocated == false` (default) marks the entire committed span [va, va + bytes) as a live
    // sub-extent; `suballocated == true` leaves live sub-extents empty until `publish_demand_cpu_only_subrange()`
    // publishes each sub-allocation. Returns false if rejected because the demand region is closing/torn down.
    bool commit_demand_cpu_only_span(uint64_t va, uint64_t bytes, bool suballocated = false);
    void release_demand_cpu_only_span(uint64_t va);
    // Publishes a live CPU-only sub-allocation [va, va + bytes) inside a committed CPU-only chunk with a fresh
    // monotonic `alloc_gen` identity. Returns false if the demand region is closing/torn down or chunk not live.
    bool publish_demand_cpu_only_subrange(uint64_t va, uint64_t bytes);
    // Atomically retires [va, va + bytes) from live CPU-only sub-extents, drains active off-lock detile snapshot
    // readers on the covering chunk(s), and queues the exact freed extent into `pending_unmaps` before a sub-chunk
    // allocator returns [va, va + bytes) for reuse.
    void invalidate_demand_cpu_only_subrange(uint64_t va, uint64_t bytes);
    // Captures the exact Slot-2 demand CpuOnly region/chunk/sub-extent identity for [va, va + bytes) at detile
    // classification time so teardown or same-VA replacement before resolve_detile_pages_batch retires cleanly.
    DemandCpuOnlyIdentity snapshot_demand_cpu_only_identity(uint64_t va, uint64_t bytes) const;
    // Checking-mode-only Slot 2 demand-free-while-in-flight verifier (zero overhead when --checking is off).
    Slot2Checking& slot2_checking() noexcept;
    const Slot2Checking& slot2_checking() const noexcept;
    void check_slot2_free(uint64_t va, uint64_t bytes, uint64_t caller_pc = 0) noexcept;
    // Carves the GPU-read-only suffix [suffix_va, Range E end) of FrameArena (including RangeE_Sub390) back to
    // cached memfd, committing CPU writes directly into the ReBAR twin mapping on explicit commit hooks.
    // Safe to call before or after Ranges A-E are placed.
    bool carve_ae_tier3_suffix(uint64_t suffix_va, const Tier3SuffixRing* wait_free_rings = nullptr,
                               size_t wait_free_ring_count = 0);
    // Allocates a separate WB CPU RAM buffer [out_wb_va, out_wb_va + out_suffix_size) for Range E's GPU-read-only
    // suffix when Direct Live ReBAR is active, registers ONE AddressDirectory FrameArena alias mapping it onto the
    // existing 185 MiB FrameArena VkBuffer at offset (range_e_base - ae_placed->va) + p2_offset_in_range_e, and arms
    // the lock-free suffix commit path to stream explicit_writeback / sub390 commits into live WC BAR1. Returns false
    // (no-op) when Direct Live ReBAR is not active (e.g. Linux placed or coherent host-import) or on invalid arguments.
    bool allocate_direct_frame_arena_suffix(uint64_t range_e_base, uint64_t p2_offset_in_range_e, uint64_t& out_wb_va,
                                            uint64_t& out_suffix_size);
    // Checking-mode FrameArena Range A prefix, Range D/E ring-wrap & Range E suffix verification (inert when off):
    //  - is_frame_arena_va() / frame_arena_guest_for_device(): lock-free range/BDA check over all of FrameArena A..E.
    //  - is_frame_arena_prefix_va() / is_frame_arena_suffix_va(): lock-free prefix / suffix range checks.
    //  - verify_frame_arena_prefix_span() / _sampled() / sweep_frame_arena_prefix_step(): seqlock-guarded Range A
    //    memfd vs twin_map byte-parity checks, emitting mem.frame_arena_prefix_mismatch on confirmed divergence.
    //  - overlaps_frame_arena_suffix() / is_frame_arena_suffix_gpu_write_violation() /
    //    check_frame_arena_suffix_gpu_write[_device](): verifies Range E suffix GPU-RO assumption against exact GPU
    //    writes (any overlap) and shader UAVs (excluding the whole C+D+E raw UAV at 0x141e8684c).
    //  - register_sub390_check_layout(): records Sub390 bounds + 24 primary pools so live-slot byte-parity checks
    //    skip retired intrusive freelist slots while verifying every live payload byte.
    //  - register_frame_arena_check_ring() / check_frame_arena_ring_rotate(): registers Range D/E Pools 1..5 and
    //    Sub390 Pool 6 MeshArena 2-bank rings and verifies GPU reader completion on rotation.
    //  - verify_frame_arena_suffix_span(): compares up to 256 live guest bytes against the GPU VRAM twin with a
    //    stability confirm pass, emitting mem.frame_arena_suffix_mismatch on confirmed divergence.
    //  - note_frame_arena_ring_reader*(): records the GPU timeline serial reading a single tracked FrameArena ring slot
    //    on `vk_q` so subsequent slot-rotation hooks and suffix commits verify all queues retired before reuse.
    bool is_frame_arena_va(uint64_t va) const noexcept;
    bool is_frame_arena_prefix_va(uint64_t va) const noexcept;
    bool is_frame_arena_suffix_va(uint64_t va) const noexcept;
    bool overlaps_frame_arena_suffix(uint64_t va, uint64_t bytes) const noexcept;
    bool frame_arena_guest_for_device(uint64_t dev_va, uint64_t& out_guest_va) const noexcept;
    bool frame_arena_suffix_guest_for_device(uint64_t dev_va, uint64_t& out_guest_va) const noexcept;
    // Lock-free device-address range [out_lo, out_hi) of the single unified FrameArena VkBuffer (`ae_placed`) when
    // live and physically backed (false for synthetic check-only test layouts or when unplaced).
    bool frame_arena_device_range(uint64_t& out_lo, uint64_t& out_hi) const noexcept;
    bool frame_arena_guest_range(uint64_t& out_lo, uint64_t& out_hi) const noexcept;
    bool frame_arena_suffix_ranges(uint64_t& out_guest_lo, uint64_t& out_guest_hi, uint64_t& out_dev_lo,
                                   uint64_t& out_dev_hi) const noexcept;
    bool is_frame_arena_guest_span(uint64_t lo, uint64_t hi) const noexcept;
    // Lock-free notification callback invoked whenever FrameArena placement, suffix carving, teardown, or test
    // layout overrides mutate the FrameArena guest/device ranges (must be lock-free; called under state_mu).
    using FrameArenaChangedFn = void (*)(void*) noexcept;
    void set_frame_arena_changed_hook(FrameArenaChangedFn fn, void* ctx) noexcept;
    void set_frame_arena_backed_device_range_for_test(uint64_t lo, uint64_t hi) noexcept;
    void verify_frame_arena_prefix_span(uint64_t va, uint64_t bytes, const char* op) noexcept;
    void verify_frame_arena_prefix_span_sampled(uint64_t va, uint64_t bytes, const char* op) noexcept;
    void sweep_frame_arena_prefix_step(uint64_t chunk_bytes = 4096u, const char* op = "prefix_sweep") noexcept;
    bool is_frame_arena_suffix_gpu_write_violation(uint64_t va, uint64_t bytes,
                                                   bool allow_whole_cde_uav = false) const noexcept;
    bool check_frame_arena_suffix_gpu_write(uint64_t va, uint64_t bytes, const char* op,
                                            bool allow_whole_cde_uav = false, const char* pso = nullptr,
                                            const char* stage = nullptr) noexcept;
    bool check_frame_arena_suffix_gpu_write_device(uint64_t dev_va, uint64_t bytes, const char* op,
                                                   bool allow_whole_cde_uav = false, const char* pso = nullptr,
                                                   const char* stage = nullptr) noexcept;
    // Returns a single-bit mask `(1u << (ring * 4 + slot))` iff `[va, va + bytes)` is strictly contained within one
    // slot of any registered FrameArena checking ring (Pools 1..5, Sub390 Pool 6 VB/IB); returns 0 for whole-ring,
    // whole-C+D+E, or non-ring addresses.
    uint32_t frame_arena_ring_slot_bit(uint64_t va, uint64_t bytes) const noexcept;
    void register_frame_arena_check_ring(FrameArenaCheckRingId id, uint64_t base, uint64_t stride,
                                         uint32_t count) noexcept;
    void check_frame_arena_ring_rotate(FrameArenaCheckRingId id, uint32_t incoming_slot, uint64_t caller_pc) noexcept;
    void register_sub390_check_layout(uint64_t sub390_va, uint64_t sub390_size, const Sub390PrimaryPoolDesc* pools,
                                      size_t pool_count) noexcept;
    void verify_frame_arena_suffix_span(uint64_t va, uint64_t bytes, const char* op, const char* pso = nullptr,
                                        const char* stage = nullptr) noexcept;
    // Zero-overhead targeted memory watchpoint (GFX_MEM_WATCH): inert single relaxed atomic load when unset.
    void set_mem_watch_ranges(const MemWatchRange* ranges, size_t count) noexcept;
    void set_mem_watch_budget_for_test(uint64_t budget_per_kind) noexcept;
    bool has_mem_watch() const noexcept;
    bool mem_watch_overlaps_guest(uint64_t va, uint64_t bytes) const noexcept;
    bool mem_watch_overlaps_device(uint64_t dev_va, uint64_t bytes, uint64_t& out_guest_va) const noexcept;
    void note_mem_watch_hit(MemWatchKind kind, uint64_t va, uint64_t bytes, int32_t queue = -1, uint64_t serial = 0,
                            uint32_t rec = 0, const char* op = nullptr, const char* pso = nullptr,
                            uint64_t caller_pc = 0, const void* sample_ptr = nullptr,
                            bool allow_probe_guest = true) noexcept;
    void check_mem_watch_parity(uint64_t va, uint64_t bytes, int32_t queue = -1, uint64_t serial = 0, uint32_t rec = 0,
                                const char* op = nullptr, const char* pso = nullptr) noexcept;
    void check_mem_watch_all_parity(int32_t queue = -1, uint64_t serial = 0, uint32_t rec = 0, const char* op = nullptr,
                                    const char* pso = nullptr) noexcept;
    // Periodic rotating parity sweep across registered Sub390 primary pools (`used_flags[s] & 1`), catching unhooked
    // writes read indirectly via the 174 MiB C+D+E raw buffer (`t20`). Zero-cost no-op when checking is off.
    void sweep_frame_arena_sub390_parity(uint32_t max_slots_per_sweep = 256u) noexcept;
    // Checking-mode ring-reader lifecycle: `queued` at Execute (before worker assigns vk_serial; returns stamped
    // Pool 4 rotation generation if Pool 4 bit is set, else 0), `submitted` once vkQueueSubmit2 binds `(vk_q,
    // vk_serial)`, or `cancelled` if the batch aborts without submission.
    struct FrameArenaRingReaderInfo {
        uint64_t gva = 0;
        uint64_t bytes = 0;
        uint32_t slot_off = 0;
        char pso[96]{};
    };
    uint64_t note_frame_arena_ring_reader_queued(uint32_t slot_mask) noexcept;
    void note_frame_arena_ring_reader_submitted(uint32_t release_pending_mask, uint32_t reader_mask, uint32_t vk_q,
                                                uint64_t vk_serial, uint64_t pool4_gen = 0) noexcept;
    void note_frame_arena_ring_reader_cancelled(uint32_t slot_mask, uint64_t pool4_gen = 0) noexcept;
    void note_frame_arena_ring_reader(uint64_t va, uint64_t bytes, uint32_t vk_q, uint64_t vk_serial) noexcept;
    // Checking-mode diagnostic metadata: records the last reader's (gva, bytes, pso, slot_off) for `slot_bit`
    // so mem.frame_arena_ring_hazard immediately identifies the offending cross-frame VA and PSO.
    void note_frame_arena_ring_reader_info(uint32_t slot_bit, uint64_t reader_gva, uint64_t reader_bytes,
                                           const char* pso = nullptr, uint32_t slot_off = 0) const noexcept;
    FrameArenaRingReaderInfo last_frame_arena_ring_reader_info(FrameArenaCheckRingId id,
                                                               uint32_t slot_idx) const noexcept;
    // Checking-mode non-ring fixed-region Range E suffix reader tracking:
    //  - Subtracts Pool 2/3 wait-free rings & COW Sub390 intervals from mixed spans so fixed portions stay tracked.
    //  - Atomically resolves and pins spans under the table lock at Execute
    //  (`pin_frame_arena_fixed_readers_per_seg_queued`)
    //    so table slot indices can never recycle between recording and Execute.
    //  - Reserves bit 63 for a conservative overflow envelope when all 63 exact slots are live.
    bool clip_frame_arena_suffix_fixed_spans(uint64_t va, uint64_t bytes,
                                             std::vector<FrameFixedSpan>& out) const noexcept;
    void pin_frame_arena_fixed_readers_per_seg_queued(const std::vector<std::vector<FrameFixedSpan>>& per_seg_spans,
                                                      std::vector<uint64_t>& out_seg_masks,
                                                      uint64_t& out_union_mask) noexcept;
    void publish_frame_arena_fixed_readers_submitted(uint64_t release_pending_mask,
                                                     const FrameFixedSpan* admitted_spans, size_t admitted_count,
                                                     uint32_t vk_q, uint64_t vk_serial) noexcept;
    uint64_t frame_arena_suffix_fixed_reader_bit(uint64_t va, uint64_t bytes) noexcept;
    void note_frame_arena_fixed_reader_queued(uint64_t slot_mask) noexcept;
    void note_frame_arena_fixed_reader_submitted(uint64_t release_pending_mask, uint64_t reader_mask, uint32_t vk_q,
                                                 uint64_t vk_serial) noexcept;
    void note_frame_arena_fixed_reader_cancelled(uint64_t slot_mask) noexcept;
    void note_frame_arena_fixed_reader(uint64_t va, uint64_t bytes, uint32_t vk_q, uint64_t vk_serial) noexcept;
    void set_frame_arena_suffix_check_for_test(bool enabled) noexcept;
    struct FrameArenaCheckTestLayout {
        uint64_t arena_base = 0;
        uint64_t arena_size = 0;
        uint64_t arena_dev_base = 0;
        uint8_t* twin_map = nullptr;
        uint64_t prefix_lo = 0;
        uint64_t prefix_hi = 0;
        uint64_t range_c_base = 0;
        uint64_t range_cde_bytes = 0;
        uint64_t suffix_lo = 0;
        uint64_t suffix_hi = 0;
    };
    void set_frame_arena_check_layout_for_test(const FrameArenaCheckTestLayout& layout) noexcept;
    void set_frame_prefix_check_sample_mask_for_test(uint64_t mask) noexcept;
    void set_frame_prefix_commit_hook_for_test(std::function<void()> hook);
    // Strictly lock-free: copies [va, va + bytes) directly into the ReBAR twin mapping of FrameArena's committed
    // prefix (Ranges A/B on Linux placed_map).
    void note_descriptor_write_lockfree(uint64_t va, uint64_t bytes) noexcept;
    // True on discrete GPUs without VK_EXT_map_memory_placed (Windows WDDM) when FrameArena Ranges A..E can be placed
    // directly as one live mapped ReBAR VkBuffer via GpuObserver::place_placeholder() + Range A+B+C WB shadow.
    bool can_use_direct_frame_arena() const noexcept;
    // True when [va, va + bytes) lies inside direct-mapped WC BAR1 FrameArena: writes go straight to BAR1 without
    // `note_descriptor_write_lockfree` and must NEVER be pre-read with `memcmp` over PCIe.
    bool is_direct_bar1_descriptor_va(uint64_t va, uint64_t bytes) const noexcept;
    // Cold diagnostic reader: copies [va, va + bytes) from the FrameArena Range E suffix destination mapping when the
    // full range lies inside the active Range E suffix; returns false otherwise.
    bool read_frame_arena_twin_bytes(uint64_t va, void* dst, size_t bytes) const noexcept;
    // Batched strictly lock-free commit for FrameArena Range E suffix spans (Sub390 primary/aux spans on both Linux
    // placed_map and Windows Direct Live ReBAR WB suffix): copies all spans under one `frame_commit_writers` Dekker
    // bracket, zero heap/event-seq overhead, and one trailing `wc_sfence()` (plus `--checking`
    // `mark_sub390_slots_published` updates).
    void commit_frame_arena_spans_lockfree(const FrameArenaSpan* spans, size_t count, uint64_t caller_pc = 0) noexcept;
    // Read-only attribution of virtual chunks from stream.placed_chunks that land on op-0 subpage-pool pages.
    // Records caller PC + seq metadata only: never queues copies and never changes tracking.
    void note_virtual_placed_spans(const EventPublishSpan* spans, size_t count, uint64_t caller_pc = 0,
                                   uint64_t seq = 0, const char* origin_label = nullptr);
    // Strictly lock-free and wait-free (safe under the guest page-pool lock in stream.release_subpages).
    void retire_event_range_lockfree(uint64_t cpu_va, uint64_t bytes, uint64_t seq = 0) noexcept;
    void set_write_census(bool) noexcept {}
    bool write_census() const noexcept { return false; }
    void set_event_compare(bool) noexcept {}
    bool event_compare() const noexcept { return false; }
    void set_event_untrack(bool) noexcept {}
    bool event_untrack() const noexcept { return false; }
    void set_poison_map_data_mutations(bool, uint64_t = 0) noexcept {}
    bool poison_map_data_mutations() const noexcept { return false; }
    void set_trace_memory_diag(bool on);
    bool trace_memory_diag() const;
    MemoryDiagStats memory_diag_stats() const;
    EventCompareStats event_compare_stats() const noexcept { return {}; }
    std::vector<std::string> event_compare_report() const { return {}; }
    // Lightweight ordered submit-path notification delivery: drains pending unmaps, change ranges, deferred-destroy
    // handoffs, and storage unpins without polling VRAM budget, calling release_empty(), or reclaiming retired objects.
    void drain_submit_notifications();
    // Off-critical-path residency maintenance: polls live VRAM budget (card.ledger()), releases/trims empty slabs,
    // reclaims completed deferred objects/arena spans, trims idle staging/image reserves, and drives dead-pool reclaim.
    void maintain_residency();
    // Compatibility wrapper running maintain_residency() + drain_submit_notifications() with zero GPU submission.
    void drain_notifications();
    // --checking commit-contract check: drains pending write-guard faults and counts any mutated page not followed
    // by a subsequent commit. Returns total `writes_without_commit`.
    uint64_t verify_commit_contract();
    // Compatibility wrappers for tests; perform notification/reclaim delivery with zero GPU submission.
    SyncPoint flush(const SyncPoint* = nullptr, size_t = 0) {
        drain_notifications();
        return {};
    }
    SyncPoint flush_announcements() {
        drain_notifications();
        return {};
    }
    SyncPoint flush_copies() {
        drain_notifications();
        return {};
    }
    // The graphics layer's reader timelines (mandatory): without them, retirement waits only for this queue and a
    // shader read in flight over a released shared range can read 0 or lose the device. Retired pages and objects
    // (unbound video pages, imports, mirrors, region records) are released only after EVERY registered reader passes
    // the value of its submission that follows the retirement's flush, so a resolve result stays valid through the
    // next submission on every active queue (e.g. direct + compute).
    void set_readers(std::vector<Reader> readers);
    // Convenience single-reader wrapper around set_readers (null timeline clears all readers).
    void set_reader(VkSemaphore timeline, std::function<uint64_t()> last_submitted);
    // Optional global enqueue/completed submission ticket pair (e.g. VkDeviceContext's enqueued_serial_ and
    // completed_ticket_). When set, deferred retirements (including deferred VideoOnly unbinds)
    // wait until EVERY submission already queued across all lanes has completed on the GPU, not just the next single
    // batch. Pass empty functions to clear.
    void set_submission_fence(std::function<uint64_t()> enqueued, std::function<uint64_t()> completed,
                              bool gpu_staged_overwrites = false);
    void card_writes(uint64_t game_gpu_va, uint64_t bytes);
    std::shared_ptr<CopyBackLease> record_copy_back(VkCommandBuffer cmd, uint64_t game_gpu_va, uint64_t bytes);
    void card_writes(const std::pair<uint64_t, uint64_t>* ranges, size_t count, const std::function<void()>& submit);
    // Reverse lookup over live GPU allocations for an already-translated BDA `dev_va` and its rounded-down base
    // `aligned_va` (direct-root BUF-SSBO / CBV lowering / live OMM validation when no API BufferSlotMeta exists).
    enum class DeviceLookupResult : uint8_t { Found = 0, NotFound = 1, Underflow = 2 };
    DeviceLookupResult find_guest_for_device(uint64_t dev_va, uint64_t aligned_va,
                                             uint64_t& out_aligned_guest_va) const;
    // Optional diagnostic-only observer (e.g. FaultHistory) for GPU virtual-address ownership and retirement tracking.
    // Called under GpuMemory's lock; implementations must never call back into GpuMemory or invoke Vulkan APIs.
    struct DiagObserver {
        virtual ~DiagObserver() = default;
        virtual void on_map_device(uint64_t dev_va, uint64_t bytes, const char* purpose) = 0;
        virtual void on_unmap_device(uint64_t dev_va, uint64_t bytes) = 0;
        virtual void on_map_guest(uint64_t guest_va, uint64_t bytes, uint64_t dev_va, const char* purpose) = 0;
        virtual void on_unmap_guest(uint64_t guest_va, uint64_t bytes, uint64_t dev_va) = 0;
    };
    void set_diag_observer(DiagObserver* obs);
    // Before a stale texture at [va, +bytes) is detiled: applies the placement policy for its region (announces a
    // non-arena VideoAtEvent view, or quietly restores any host-only arena frames under the streaming arena's GPU
    // alias without firing the change listener, since the bytes come from the host's own frame file). Returns the
    // number of frames restored.
    uint64_t prepare_detile_source(uint64_t va, uint64_t bytes);
    // Each BDA addresses a full 64 KiB page. Keep the lease through q0 completion.
    bool resolve_detile_pages(uint64_t layout_va, uint64_t layout_bytes, DetilePagePlan& out);
    void resolve_detile_pages_batch(std::span<const DetilePageRequest> reqs, DetileBatchPlan& out);
    // Checking-mode helper: snapshots the exact 64 KiB tiled source pages `[first_page, last_page_excl)` referenced by
    // `page_bdas` (reading from `lease`'s snapshot slots, op2_ring slices, video snapshots, or host chunks, or from
    // clean non-GPU-authored mirror pages; zero-page entries map to `UINT32_MAX` in `out_page_offsets`). Returns false
    // without stalling if any required page is GPU-authored, VRAM-only, actively being written by storage, or (for
    // mirror-backed pages) already has unflushed CPU writes / write-guard faults / active event_write_begin diverging
    // `m.view` from VRAM (in which case `*out_raced` is set true).
    // Sets `*out_has_live_source = true` (and records page indices in `*out_live_pages`) whenever ANY snapshotted page
    // came from mutable live guest/mirror memory (`st->imports` or `mirror` pages) rather than immutable leased slots.
    bool snapshot_detile_source_pages(uint64_t origin_page_va, std::span<const VkDeviceAddress> page_bdas,
                                      const std::shared_ptr<DetileReadLease>& lease, uint32_t first_page,
                                      uint32_t last_page_excl, std::vector<uint8_t>& out_page_storage,
                                      std::vector<uint32_t>& out_page_offsets, bool* out_has_live_source = nullptr,
                                      std::vector<uint32_t>* out_live_pages = nullptr, bool* out_raced = nullptr) const;
    // Re-verifies at detile retirement that every mutable live source page recorded in `live_pages` is still mapped,
    // clean, and byte-for-byte identical to the prepare-time snapshot in `snap_page_storage` / `snap_page_offsets`.
    // Returns false if any live source page changed, was unmapped/rebound, or became GPU-owned/unreadable (raced).
    bool verify_detile_source_pages_unchanged(uint64_t origin_page_va, std::span<const uint32_t> live_pages,
                                              std::span<const uint8_t> snap_page_storage,
                                              std::span<const uint32_t> snap_page_offsets) const;
    void set_tier_handoff_hook_for_test(std::function<void(uint64_t)> fn);
    void set_q0_serial_waiter(std::function<uint64_t(uint64_t)> wait);
    uint64_t arena_live_token_snapshot() const noexcept;
    void note_exclusive_streamed_texture(uint64_t va, uint64_t bytes, uint64_t max_live_token_exclusive = 0);
    void unnote_exclusive_streamed_texture(uint64_t va, uint64_t bytes);
    void prepare_card_write_destinations(std::span<const std::pair<uint64_t, uint64_t>> ranges);
    bool has_pending_work() const;
    // Stop-report diagnostic (try-lock, returns 0 if busy): total bytes of distinct streaming-arena frames currently
    // holding a VRAM page (not released by release_detiled) under the given [va, bytes) ranges.
    uint64_t arena_resident_vram_bytes(const std::vector<std::pair<uint64_t, uint64_t>>& ranges) const;
    // Opt-in placed VRAM census diagnostics (never called when GFX_LOG_PLACED_CENSUS is unset).
    enum class MipCoverage : uint8_t { Unmapped = 0, MappedUnfilled = 1, Valid = 2, Unknown = 3 };
    struct PlacementMipSpan {
        uint64_t begin = 0;
        uint64_t end = 0;
        uint32_t mip = 0;
    };
    struct PlacementCoverageQuery {
        uint64_t va = 0;
        uint64_t layout_bytes = 0;
        uint32_t mip_count = 0;
        uint32_t expected_base_frame = 0;
        uint32_t expected_base_frame_gen = 0;
        std::span<const PlacementMipSpan> spans;
    };
    struct PlacementCoverageResult {
        bool locked = false;
        bool valid_region = false;
        bool is_arena_alias = false;
        uint32_t base_frame = 0;
        uint32_t base_frame_gen = 0;
        uint64_t contiguous_mapped_bytes = 0;
        uint64_t same_gen_mapped_bytes = 0;
        uint64_t filled_run_bytes = 0;
        uint64_t range_limit_bytes = 0;
        uint32_t mapped_pages = 0;
        uint32_t total_pages = 0;
        uint32_t mip_count = 0;
        std::array<MipCoverage, 16> mip_coverage{};
    };
    struct MirrorFrameBreakdown {
        bool locked = false;
        uint64_t total_unique_vram_frames = 0;
        uint64_t op0_frames = 0;
        uint64_t op2_frames = 0;
        uint64_t raw_cover_frames = 0;
        uint64_t gpu_owned_frames = 0;
        uint64_t cpu_written_or_cold_frames = 0;
        uint64_t pinned_frames = 0;
        uint64_t mixed_or_unknown_frames = 0;
        uint64_t pure_eligible_mirror_frames = 0;
    };
    bool query_placement_coverage_batch(std::span<const PlacementCoverageQuery> queries,
                                        std::vector<PlacementCoverageResult>& out, bool try_lock_only = false) const;
    MirrorFrameBreakdown query_mirror_intersection(std::span<const std::pair<uint64_t, uint64_t>> eligible_spans,
                                                   bool try_lock_only = false) const;
    bool bound_frame_and_gen(uint64_t va, uint32_t& out_frame, uint32_t& out_gen) const;
    // When storage last reported a fill of a frame bound at [va, +bytes) of the arena's GPU alias (CLOCK_MONOTONIC
    // nanoseconds); 0 outside the alias or with no fill.
    uint64_t last_fill_ns(uint64_t va, uint64_t bytes) const;
    // The video-memory budget at run time (0: none, kLiveVramBudget: live VK_EXT_memory_budget headroom, else static
    // byte cap).
    void set_vram_budget(uint64_t bytes);
    // Active Tier 1 video-memory block size in bytes (Options::vram_block_bytes).
    uint64_t vram_block_bytes() const;
    // The driver's budget the game's page pool was sized for at boot (legacy static mode only; when the live dynamic
    // budget controller is enabled via configure_live_budgets(), gfx.vram_squeezed fires only when squeezed past the
    // controller's floor).
    void set_sized_for_budget(uint64_t bytes);
    // Configures the live dynamic streaming-budget controller (game_budgets.h) driven by watch_card_locked().
    void configure_live_budgets(uint64_t boot_pool_bytes, bool enable);
    // Lock-free/leaf-locked snapshot of live dynamic budget telemetry (safe for stop reports).
    DynamicBudgetStats live_budget_stats() const;
    // Tests only: override the live VK_EXT_memory_budget (heapUsage, heapBudget) query; nullptr restores driver query.
    void set_vram_budget_probe_for_test(std::function<std::pair<uint64_t, uint64_t>()> fn);
    // Tests only: override Tier 2 BAR budget cap at run time (forces M1/M4 fallback paths on this card).
    void set_bar_budget_for_test(uint64_t bytes);
    // Tests only: whether a frame holds a card page now.
    bool test_frame_has_vram(uint64_t frame_id) const;
    bool test_readback_pool_is_distinct() const;
    // Tests only: see Options::resolve_pause_for_test.
    void set_resolve_pause_for_test(std::function<void(uint64_t)> fn);
    // Tests only: invoked in card_writes after releasing the lock.
    void set_card_writes_hook_for_test(std::function<void()> fn);
    bool try_lock_state_mu_for_test() const;
    // Dead-pool reclaim: the age a dead frame waits before its punch (default 2 s).
    void set_dead_pool_min_age_for_test(uint64_t ns);
    // Test hook: invoked between Phase 1 unlock and fallocate(PUNCH_HOLE) in reclaim_dead_pool_frames_unlocked.
    void set_dead_pool_punch_hook_for_test(std::function<void()> fn);
    // Wakes the background dead-pool reclaim worker and waits until its current + requested pass finishes.
    void wait_dead_pool_idle_for_test();
    // Tests only: overrides StagingClient::Detile's max_bytes ceiling in HostStagingSlabPool; returns previous value.
    uint64_t set_detile_max_bytes_for_test(uint64_t bytes);
    // Tests only: overrides StagingClient::VideoSnapshot's max_bytes ceiling (0 denies all allocations); returns prev.
    uint64_t set_video_snapshot_max_for_test(uint64_t bytes);
    // Checking mode on or off at run time.
    void set_checking(bool on);
    void wait(const SyncPoint& p);
    void note_q0_timeline_wait(uint8_t, uint64_t = 0) noexcept {}

    // What this component puts on the queue, for the timeline (gfx/gpu_timeline.h): `posted` at each post (kind
    // "COPY" or "COMPACT", its timeline value, bytes copied), and
    // `copied` when a copy that has GPU stamps is harvested (its value and stamps, raw device ticks; invoked strictly
    // off state_mu and upload_mu when completed query pools are drained).
    struct SubmissionListener {
        std::function<void(const char* kind, uint64_t value, uint64_t bytes)> posted;
        std::function<void(uint64_t value, uint64_t t0_ticks, uint64_t t1_ticks)> copied;
    };
    void set_submission_listener(SubmissionListener listener);
    // Optional thresholded stutter callback invoked outside the memory lock at the end of flush_impl() when total
    // flush wall time reaches `threshold_ns` (default 2 ms). Zero extra syscalls: reuses flush_impl's phase timers.
    using FlushStutterListener =
        std::function<void(uint64_t total_ns, const uint64_t (&phase_ns)[Stats::kFlushPhases])>;
    void set_flush_stutter_listener(FlushStutterListener listener, uint64_t threshold_ns = 2'000'000ull);
    void set_flush_stutter_threshold(uint64_t threshold_ns) noexcept;
    // Called like the change listener (outside every lock, at the end of a full flush, before it) with the game ranges
    // that stopped being mapped since the last one (pages unmapped, regions decommitted or released): what the layer
    // derived from the bytes there (a texture over an address) no longer stands for anything.
    struct UnmapRange {
        uint64_t va = 0;
        uint64_t bytes = 0;
        uint64_t seq = 0;
    };
    using UnmapListener = std::function<void(const std::vector<UnmapRange>& unmapped)>;
    void set_unmap_listener(UnmapListener listener);
    // Called once before the component stops on a wait for its own GPU work past the limit (gpu_wait.h): the card
    // made no progress, and the layer says what it had in flight. On the waiting thread, possibly with the
    // component's lock held: it must not call back into the component.
    using HangReporter = std::function<void(const char* what)>;
    void set_hang_reporter(HangReporter reporter);
    // Called outside every lock at the end of a full flush() while the card is under live budget pressure
    // (max(heapUsage, card_bytes) + headroom > heapBudget, or not_resident > 0), with the remaining deficit in bytes,
    // so the graphics layer can reclaim Tier 1 derived/retired holdings (retired address textures, empty image heap
    // blocks).
    // It is called again only after something that could make memory freeable has happened since the last call:
    // an image slab emptied, or the layer retired an image.
    using BudgetTrimListener = std::function<void(uint64_t deficit_bytes)>;
    void set_budget_trim_listener(BudgetTrimListener listener);
    // The graphics layer retired an image that the pressure response can now free. Any thread.
    void note_freeable();

    // ---- storage's two hooks (the frame-lease contract)
    // Storage must configure StorageConfig::page_resolver = &gm.storage_resolver() (never use its built-in resolver):
    //   1. At execution, after Submit (never at enqueue: q36 shows frame ids are assigned late), call
    //      map_writable_page(frame_id) once per 64 KiB page. This pins/leases the frame (deferring frees) and flushes/
    //      waits if an earlier fill's upload is still queued or in flight. Fail the request if it returns nullptr.
    //   2. Write bytes through the returned pointers only.
    //   3. On success, call pages_filled with the exact spans before publishing IsComplete (the lease ends when the
    //      upload executes, not when the hook returns; fail the request if pages_filled returns false).
    //   4. On failure or cancellation, after writes quiesce, call pages_abandoned with the spans resolved so far.
    //   5. For writes by address (bit 21 clear, and Win32 ReadFile into game memory), bracket the write with
    //      host_write_begin / host_write_end before IsComplete so guarded pages stay writable (no kernel EFAULT).
    host::storage::PhysicalPageResolver& storage_resolver();
    host::storage::GpuPagesFilledHook storage_hook();

    // ---- the write guard
    // Every write caught since the last call (also printed to stderr as it is classified).
    std::vector<Violation> take_violations();
    // The policy row of the range holding `va` (row NotGpu, pool "(none)" outside every range).
    Classification classification_of(uint64_t va) const;
    // Bytes from `va` to the end of the range holding it (UINT64_MAX outside every range).
    uint64_t bytes_to_range_end(uint64_t va) const;
    // Single-lookup check for compute UAV barrier elision: returns true iff `va` lies inside a non-aliased,
    // non-committed-pool, non-VideoOnly/FrameSource/NotGpu GPU region, writing its contiguous [out_lo, out_hi) bounds.
    bool safe_buffer_range_bounds(uint64_t va, uint64_t& out_lo, uint64_t& out_hi) const noexcept;
    // Device address of the eagerly allocated 64 KiB all-zero page (0 before initialize()).
    VkDeviceAddress zero_page_bda() const noexcept;
    // The frame bound at `va` on the card's side (0: none): what storage's fills name (diagnostics).
    uint32_t bound_frame(uint64_t va) const;
    // Exact contiguous filled byte coverage beginning at `va`, up to `max_bytes`, across storage fills (`pages_filled`,
    // direct staging), VA-dest host writes (`host_write_end(written=true)`), and live event publications
    // (`publish_event_spans` / `publish_event_bytes`), including mid-page/sub-page offsets and split or overlapping
    // fills. `stop_at(address)` true ends the run at a page or filled-interval boundary (something else begins there).
    // 0 when the byte at `va` has not been filled in its current frame generation (or was retired/remapped/reclaimed).
    uint64_t filled_run(uint64_t va, uint64_t max_bytes, const std::function<bool(uint64_t)>& stop_at) const;
    // Cold-path hang diagnostics: describe a game GPU VA or a final VkDeviceAddress (pool, row, tier, bound/vram
    // state).
    std::string describe_va(uint64_t game_va) const;
    std::string describe_device_va(uint64_t dev_va) const;
    // The guest memory a final VkDeviceAddress lies in (what describe_device_va prints). Try-locks only.
    struct DeviceVaOwner {
        enum class Kind : uint8_t {
            LockHeld,
            Null,
            Unmapped,
            SpanImport,
            Placed,
            Tier4Import,
            ResImport,
            HostHeap,
            Mirror
        };
        Kind kind = Kind::Unmapped;
        const char* pool = nullptr;
        uint64_t game_va = 0; // the guest address `dev_va` stands for (0 unless found)
        bool dead = false;
        bool reserved = false, pending = false; // a mirror's: its region's and the page's
        uint64_t owner_dev = 0;                 // a span import's device address
        uint64_t page = 0;
        uint32_t bound_f = 0, map_f = 0, pend_f = 0, vram = 0, released = 0, valid = 0;
    };
    DeviceVaOwner device_va_owner(uint64_t dev_va) const;
    // The bytes the card sees at [va, +bytes) of the streaming arena's GPU alias, copied from the frames bound there
    // (the frame file): what a CPU detile of a streamed texture reads. Stops on a page with no frame bound, or on
    // memory outside the alias.
    void read_alias_bytes(uint64_t va, uint64_t bytes, uint8_t* out);
    // Like read_alias_bytes, but returns false instead of stopping when [va, +bytes) lies outside the streaming
    // arena's GPU alias or touches any 64 KiB page with no frame bound.
    // When requested, describe the first missing page under the same lock as the read.
    bool try_read_alias_bytes(uint64_t va, uint64_t bytes, uint8_t* out, std::string* missing = nullptr);
    // Verifies that every 64 KiB page covering [va, +bytes) inside the streaming arena's GPU alias has a bound frame.
    // Returns true if all pages are bound; otherwise returns false and (if non-null) writes the first unbound page VA.
    bool check_alias_pages_bound(uint64_t va, uint64_t bytes, uint64_t* out_missing_page = nullptr) const;
    // Snapshot after a failed lock-free range check; current_frame may already show a rebind.
    std::string describe_alias_page(uint64_t va) const;
    // True when [va, +bytes) currently has live mapped backing (bound arena alias pages, live Slot-2 demand chunk,
    // mapped physical pages, or live committed region). False if unmapped, draining, or freed.
    // True when every byte of [va, va + bytes) has live backing right now. When `out_map_gen` is non-null and the
    // return value is true, writes the region's combined mapping generation (physical map_gen + arena mirror_bind_gen)
    // so Slot-70 cache hits spared across a pending unmap can detect in-place physical-page remaps.
    bool is_backing_mapped(uint64_t va, uint64_t bytes, uint64_t* out_map_gen = nullptr) const;
    Stats stats() const;
    // The fields of the periodic metrics.gpu_memory line: HostHeap (Pool 0/READBACK) and ArenaHeap used, free and
    // largest free span, and the card ledger against the driver's budget. Empty before initialize() / after
    // shutdown(). Takes each heap's lock briefly: call it from a monitor, never per frame.
    std::string memory_metrics() const;
    // Lock-free summary of FrameResolver and host_write_begin wait breakdowns (safe even if mu is held).
    std::string wait_breakdown_summary() const;
    // Whether the device's video memory is host memory (integrated/unified GPU: Tiers 2 and 3 do not apply).
    bool unified_memory() const;
    // The owner of every Vulkan memory allocation of the device (this component's and the graphics layer's): valid
    // from initialize() until shutdown().
    CardMemory& card();
    // External non-sparse Vulkan buffers owned by the graphics layer (host-planned RT-pool buffers): resolved lock-free
    // by resolve() without VideoOnly fallback buffers.
    struct ExternalBufferBinding {
        uint64_t va = 0;
        uint64_t bytes = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t device_address = 0;
    };
    void register_external_buffers(std::span<const ExternalBufferBinding> bindings);
    void unregister_external_buffers(std::span<const uint64_t> vas);
    bool has_external_buffer(uint64_t va, uint64_t bytes = 1) const noexcept;
    // Publishes committed RT-pool VA ranges [base, end) so any unplanned raw-VA access inside a committed pool stops
    // loudly.
    void set_committed_pool_ranges(std::span<const std::pair<uint64_t, uint64_t>> ranges);
    bool is_committed_pool_va(uint64_t va) const noexcept;
    VkBufferUsageFlags external_buffer_usage() const noexcept;
    const CardMemory& card() const;
    // Suballocated image memory, from the card's blocks.
    ImageHeap& images();
    const ImageHeap& images() const;
    // Suballocated streaming-arena chunk buffers (mapped device-local ReBAR blocks).
    ArenaHeap& arena_heap();
    const ArenaHeap& arena_heap() const;
    // Shared host-visible staging slab pool (8 MiB slabs, BDA-addressable, used by uploads & streamed textures).
    std::shared_ptr<HostStagingSlabPool> staging_pool() const;
    // Queried VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment (VM-04).
    uint64_t min_imported_host_pointer_alignment() const;
    // Test hook: override minImportedHostPointerAlignment validation check (0 restores device value).
    void set_min_host_ptr_alignment_for_test(uint64_t align);
    // Test hook: invoked right after resolve_detile_pages_batch unlocks mu for retain_backing().
    void set_detile_resolve_hook_for_test(std::function<void()> hook, bool every_attempt = false);
    // Test hook: invoked right after record_copy_back unlocks state_mu for retain_backing.
    void set_copy_back_hook_for_test(std::function<void()> hook);
    // Test hook: invoked right after DetileSnapshotArena memcpy before shadow verification.
    void set_detile_snapshot_hook_for_test(std::function<void(uint8_t* slot_map, uint32_t frame)> hook);
    // Test hook: invoked after each released DetileSnapshotArena copy chunk.
    void set_detile_snapshot_chunk_hook_for_test(std::function<void(size_t chunk_end, size_t total)> hook);
    // Test hook: push directly into LockFreeRetireQueue (for high-water event verification).
    bool push_retire_queue_for_test(uint64_t cpu_va, uint64_t bytes, uint64_t seq);
    uint64_t test_memcpy_pool_worker_chunks() const;
    // Test hook: invoke `fn` while holding Impl::state_mu so tests can prove lock-free / leaf-lock paths never take it.
    void run_with_state_mu_held_for_test(const std::function<void()>& fn);
    // Test hook: drive make_room_locked (and optional post-reclaim retry result handling) directly, including on
    // llvmpipe, to verify OOM recovery ordering.
    bool make_room_for_test(uint64_t need_bytes, bool for_tier1_page = false,
                            std::function<VkResult(uint64_t)> retry_alloc = {});
    // Test hook: snapshot build_live_vram_sample_locked under state_mu to verify direct arena page accounting.
    LiveVramSample sample_live_vram_for_test() const;
    // Validates discrete GPU requirements for the current platform (Linux: VK_EXT_map_memory_placed + full ReBAR +
    // vkGetMemoryFdKHR; Windows: VK_EXT_external_memory_host + full ReBAR); returns an empty string on success or a
    // diagnostic message naming the missing requirement.
    static std::string check_discrete_requirements(const char* device_name, bool has_placed_ext, uint64_t rebar_bytes,
                                                   uint64_t device_local_bytes, bool has_external_memory_fd,
                                                   bool has_external_memory_host = true, bool small_bar_host = false);
    // For a stop report: whether the component's lock comes free within `ms` (a component that stopped inside it
    // holds it for good, and stats() would wait forever). A free lock may be taken again at once; the report's own
    // backstop covers that.
    bool lock_free_within(int ms) const;

    enum class CommittedBufferHeap : uint8_t { Default = 1, Upload = 2, Readback = 3 };
    struct CommittedBufferInfo {
        void* handle = nullptr;
        uint64_t gpu_va = 0;
        void* cpu_ptr = nullptr;
        uint64_t bytes = 0;
        bool device_only = false;
    };
    // HostHeap (HOST_VISIBLE|HOST_CACHED|HOST_COHERENT, mapped below 2^40): backs Pool 0 & READBACK buffers.
    void* host_heap_alloc(uint64_t size, uint64_t align = 16, uint64_t device_align = 0);
    bool host_heap_free(void* ptr);
    bool host_heap_contains(const void* ptr) const noexcept;
    // Committed buffers (CreateCommittedResource slots 27/127): DEFAULT -> device, UPLOAD -> mapped, READBACK ->
    // HostHeap.
    CommittedBufferInfo create_committed_buffer(uint64_t bytes, CommittedBufferHeap heap);
    void destroy_committed_buffer(void* handle);

    // Streaming arena physical chunk placement/free hooks (memArena_PlaceResource 0x14014c640 / pool_free).
    // Registers exact ArenaChunk (>= 0xf002 B, 64 KiB-rounded) or SubpagePage (< 0xf002 B, 64 KiB) boundaries
    // in the lock-free AddressDirectory so any cross-chunk GPU span stops loudly with buffer.unowned_address.
    void arena_chunk_placed(uint64_t gpu_va, uint64_t bytes);
    void arena_chunk_freed(uint64_t gpu_va, uint64_t bytes);
    const AddressDirectory& address_directory() const noexcept;

    // ---- GpuObserver (called by host::mem under its lock; callbacks may only call frame_file / frame_file_offset on
    // host::mem, never re-entering locking host::mem APIs)
    void on_region_created(host::mem::Region&) override;
    uint64_t place_region(uint64_t size, uint64_t align, uint32_t attributes, uint32_t protect) override;
    uint64_t place_placeholder(uint64_t size, uint64_t align, uint32_t attributes, uint32_t protect) override;
    void on_external_span_released(uint64_t base, uint64_t size) override;
    void on_region_released(host::mem::Region&) override;
    void on_pages_mapped(host::mem::Region&, std::span<const host::mem::FrameRun>) override;
    void on_pages_unmapped(host::mem::Region&, uint64_t va, uint64_t pages) override;
    void on_before_unmap(host::mem::Region&, uint64_t va, uint64_t bytes) override;
    void on_protect_changed(host::mem::Region&, uint64_t va, uint64_t size, uint32_t new_protect) override;
    void on_frames_punched(uint64_t first_frame_index, uint64_t count) override;

    struct Impl;
    friend struct HostWriteBatchTestAccess;

  private:
    template <bool AllowMiss = false> GpuSpan resolve_impl(uint64_t va, uint64_t length);
    std::unique_ptr<Impl> impl_;
};

} // namespace host::gfx::memory
