#include "diag/diag.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/pipeline_capture.h"

#include "gfx/root_args.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "gfx/topology.h"
#include <cinttypes>
#include <fcntl.h>
#include <functional>

#include <sys/stat.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/desc/hw_descriptors.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/desc/root_signature.h"
#include "gfx/memory/unmap_ranges.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/xg_layout.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"

#include "gfx/d3d12_xs_objects.h"
#include "gfx/rt_registry.h"
#include "gfx/textures/texture_registry.h"

namespace host::gfx {

namespace xs_detail {

// Sharded registry of live host XsResource objects. Guest-read COM pointers (e.g. texture_commit_hooks reading
// grcTexture+0x20) are validated here under a shared lock before any dereference so stale, serialized, or corrupted
// guest pointers can never cause a raw-pointer access violation or UAF race against resource_release().
struct LiveResourceRegistry {
    static constexpr size_t kShards = 16;
    struct Shard {
        std::shared_mutex mu;
        std::unordered_set<const XsResource*> live;
    };
    std::array<Shard, kShards> shards;

    static size_t shard_index(const void* p) noexcept {
        const uintptr_t v = reinterpret_cast<uintptr_t>(p);
        return ((v >> 6) ^ (v >> 16)) & (kShards - 1u);
    }

    void add(const XsResource* r) {
        if (!r)
            return;
        Shard& s = shards[shard_index(r)];
        std::unique_lock<std::shared_mutex> lk(s.mu);
        s.live.insert(r);
    }

    void remove(const XsResource* r) noexcept {
        if (!r)
            return;
        Shard& s = shards[shard_index(r)];
        std::unique_lock<std::shared_mutex> lk(s.mu);
        s.live.erase(r);
    }

    bool query_info(const void* com_resource, uint64_t& out_gpu_va, uint64_t& out_bytes) noexcept {
        out_gpu_va = 0;
        out_bytes = 0;
        if (!com_resource)
            return false;
        const auto* r = static_cast<const XsResource*>(com_resource);
        Shard& s = shards[shard_index(r)];
        std::shared_lock<std::shared_mutex> lk(s.mu);
        if (s.live.find(r) == s.live.end())
            return false;
        out_gpu_va = r->gpu_va;
        out_bytes = r->bytes;
        return true;
    }

    Image* query_image(const void* com_resource) noexcept {
        if (!com_resource)
            return nullptr;
        const auto* r = static_cast<const XsResource*>(com_resource);
        Shard& s = shards[shard_index(r)];
        std::shared_lock<std::shared_mutex> lk(s.mu);
        if (s.live.find(r) == s.live.end())
            return nullptr;
        return r->image.load(std::memory_order_acquire);
    }
};

LiveResourceRegistry& live_resources() noexcept {
    static auto* const reg = new LiveResourceRegistry();
    return *reg;
}

inline void publish_live_resource(XsResource* r, void** out) {
    live_resources().add(r);
    *out = r;
}

inline void unregister_live_resource(const XsResource* r) noexcept {
    live_resources().remove(r);
}

// Bink2Scarlett cached-CPU-decode plane tracker: tracks guest plane VAs owned by video_events so Bink's
// one-time Map/Unmap setup never triggers spurious Unmap redetiles, and completed decoded frames upload cleanly once
// at frame commit. `mu` is a strict leaf lock (never held across GpuMemory or VkDeviceContext calls).
struct BinkPlaneTracker {
    std::mutex mu;
    std::unordered_map<uint64_t, uint32_t> registered_vas;
};

BinkPlaneTracker& bink_plane_tracker() {
    static BinkPlaneTracker tracker;
    return tracker;
}

thread_local uint32_t g_bink_register_scope_depth = 0;

bool bink_in_register_scope() noexcept {
    return g_bink_register_scope_depth > 0;
}

bool bink_plane_is_registered(uint64_t va) {
    if (!va)
        return false;
    auto& tr = bink_plane_tracker();
    std::lock_guard<std::mutex> lock(tr.mu);
    return tr.registered_vas.find(va) != tr.registered_vas.end();
}

// ---------------------------------------------------------------- resource
uint64_t current_direct_map_tid() noexcept {
    static std::atomic<uint64_t> next_tid{1};
    thread_local uint64_t tid = next_tid.fetch_add(1, std::memory_order_relaxed);
    return tid;
}

GFX_MS_ABI uint32_t resource_release(XsResource* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        Image* img = self->image.load(std::memory_order_acquire);
        if (self->rt_access_slot || (img && img->rt_access_slot))
            rt_registry().on_resource_released(self, img);
        if (img) {
            uint32_t leaked = 0;
            {
                std::lock_guard<std::mutex> lock(self->direct_map_mutex);
                leaked = static_cast<uint32_t>(self->direct_map_entries.size());
                self->direct_map_entries.clear();
            }
            if (leaked)
                ctx_of(self->dev).end_host_heap_direct_map(img, leaked);
            if (!self->placed)
                ctx_of(self->dev).forget_cpu_read(img, Image::CpuReadForgetReason::Release);
        }
        if (self->placed && !self->rt_pool_planned_buffer && !self->rt_pool_planned_texture)
            ctx_of(self->dev).gpu_memory().resource_destroyed(self->gpu_va, reinterpret_cast<uint64_t>(self));
        if (img) {
            if (self->placed) {
                ScopedPlacedVaLock va_lock(self->dev, img->guest_va);
                const uint32_t prev_owners = img->placed_owner.fetch_sub(1, std::memory_order_acq_rel);
                if (__builtin_expect(placed_census_enabled(), 0))
                    ctx_of(self->dev).placed_census().on_placed_owner_release(
                        *img, prev_owners > 0 ? prev_owners - 1u : 0u,
                        prev_owners == 1u ? CensusZeroOwnerReason::ComRelease : CensusZeroOwnerReason::None);
                if (prev_owners == 1) {
                    // Only tear down shared CpuRead registration when the last placed alias at this VA releases.
                    ctx_of(self->dev).forget_cpu_read(img, Image::CpuReadForgetReason::Release);
                    if (!self->rt_pool_planned_texture)
                        ctx_of(self->dev).unregister_placed(img); // no longer an alias of anything
                    evict_address_texture(self->dev, img);        // retire any slot-70 cache ref under epoch safety
                }
            }
            img->release(); // freed when the last recording using it has retired
        } else if (self->lazy_placed) {
            self->dev->lazy_placed_released_unmaterialized.fetch_add(1, std::memory_order_relaxed);
            if (__builtin_expect(placed_census_enabled(), 0))
                ctx_of(self->dev).placed_census().on_lazy_placed_released_unmaterialized();
        }
        if (self->committed_buf)
            ctx_of(self->dev).gpu_memory().destroy_committed_buffer(self->committed_buf);
        if (self->xmem_ptr)
            host::mem::host_XMemFree(self->xmem_ptr, self->xmem_attr);
        unregister_live_resource(self);
        delete self;
    }
    return r;
}
// Map of a texture (grcTexture_MapCpu 0x145121690, Bink q59 0x14442f7de): subresource 0, returning the
// texture's own placed memory (tiled or XG-linear bytes). For CPU-filled placed textures, the pointer stays
// CPU-writable after Unmap (Bink maps once, immediately calls Unmap, then writes every decoded frame into the saved
// pointer from worker threads); watching CPU writes ensures every decoded frame is detiled before use. For placed
// single-sampled color RT/UAV textures in CPU-accessible memory (e.g. slot 2 resource heap), re-tile any GPU-written
// contents back into guest memory before returning the pointer when the CPU read range is non-empty.
GFX_MS_ABI int32_t resource_map(XsResource* self, uint32_t subresource, const D3D12Range* read_range, void** out) {
    if (!out)
        return kE_POINTER;
    auto& ctx = ctx_of(self->dev);
    const bool track = __builtin_expect(ctx.stutter_log_active(), 0);
    const uint64_t t0 = track ? xs_mono_ns() : 0;
    const uint64_t caller_rip = track ? CALLER : 0;
    uint64_t ensure_ns = 0;
    auto& gm = ctx.gpu_memory();
    const memory::Classification c = gm.classification_of(self->gpu_va);
    if (self->kind == ResourceKind::Texture) {
        if (subresource != 0 || !self->placed)
            stopf(CALLER,
                  "ID3D12Resource::Map of a texture that is not a placed texture (subresource %u, placed %d, at 0x%llx "
                  "in %s)",
                  subresource, int(self->placed), static_cast<unsigned long long>(self->gpu_va), c.pool);
        const bool is_bink_plane = bink_plane_is_registered(self->gpu_va) || bink_in_register_scope();
        const uint64_t te0 = track ? xs_mono_ns() : 0;
        Image* img = ensure_placed_image(self, CALLER);
        if (track)
            ensure_ns = xs_mono_ns() - te0;
        if (!img)
            stopf(CALLER,
                  "ID3D12Resource::Map of a texture that is not a placed texture (subresource %u, placed %d, at 0x%llx "
                  "in %s)",
                  subresource, int(self->placed), static_cast<unsigned long long>(self->gpu_va), c.pool);
        if (__builtin_expect(placed_census_enabled(), 0))
            ctx.placed_census().on_exposure(*img, kCensusExpCpuMap, img->first_mip,
                                            img->mips ? img->first_mip + img->mips - 1u : img->first_mip);
        if (is_bink_plane) {
            self->map_handed.store(false, std::memory_order_release);
            *out = reinterpret_cast<void*>(self->gpu_va);
            if (__builtin_expect(track, 0)) {
                const uint64_t total_ns = xs_mono_ns() - t0;
                if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
                    char detail[256];
                    std::snprintf(
                        detail, sizeof detail, "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu tex=1 ensure=%llu",
                        static_cast<unsigned long long>(xs_tid()),
                        static_cast<unsigned long long>(ctx.submitted_serial()),
                        static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(self->gpu_va),
                        static_cast<unsigned long long>(self->bytes),
                        static_cast<unsigned long long>(ensure_ns / 1000));
                    ctx.log_stutter_event("RES_MAP", total_ns, detail);
                }
            }
            return kS_OK;
        }
        if (img->contents_from_guest) {
            // CPU-filled guest texture writes commit explicitly at ID3D12Resource::Unmap (or Bink plane hooks).
        } else {
            if (img->samples > 1 || (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0 ||
                c.row == memory::Row::VideoOnly || c.arena_alias)
                stopf(CALLER,
                      "ID3D12Resource::Map of an unmappable GPU texture (subresource %u, flags 0x%x, DXGI %u, %u "
                      "samples, at 0x%llx in %s)",
                      subresource, self->desc.flags, self->desc.format, img->samples,
                      static_cast<unsigned long long>(self->gpu_va), c.pool);
            const bool cpu_reads = !read_range || read_range->end > read_range->begin;
            // Linear CPU-write-only textures (e.g. CFireVolumeGpuGrid 32x32x36 / 64x64x1 R32_UINT 3D grids at
            // 0x145d5dea0 whose UAV at +0x40 is never bound) write linear rows directly on Map({0,0}) and stage via
            // vkCmdCopyBufferToImage on Unmap — never log as a card-written readback.
            if (!cpu_reads && self->cpu_write_only_linear) {
                self->map_handed.store(false, std::memory_order_release);
                *out = reinterpret_cast<void*>(self->gpu_va);
                return kS_OK;
            }
            if (!self->map_logged.exchange(true, std::memory_order_acq_rel)) { // once a resource
                std::fprintf(
                    stderr,
                    "[gfx] Map of a card-written texture: %ux%u, %u mips, DXGI %u, %llu bytes at 0x%llx in %s, "
                    "%s, called from 0x%llx\n",
                    img->width, img->height, img->mips, self->desc.format, static_cast<unsigned long long>(self->bytes),
                    static_cast<unsigned long long>(self->gpu_va), c.pool, cpu_reads ? "to read" : "not to read",
                    static_cast<unsigned long long>(CALLER));
            }
            if (self->bytes && img->host_heap_backed && img->direct_host_heap_read.load(std::memory_order_acquire) &&
                ctx.begin_host_heap_direct_map(img, self->gpu_va, self->bytes, cpu_reads)) {
                {
                    std::lock_guard<std::mutex> lock(self->direct_map_mutex);
                    self->direct_map_entries.push_back({current_direct_map_tid(), !cpu_reads});
                }
                *out = reinterpret_cast<void*>(self->gpu_va);
                if (__builtin_expect(track && ensure_ns >= ctx.stutter_threshold_ns(), 0)) {
                    char detail[256];
                    std::snprintf(
                        detail, sizeof detail, "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu tex=1 ensure=%llu",
                        static_cast<unsigned long long>(xs_tid()),
                        static_cast<unsigned long long>(ctx.submitted_serial()),
                        static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(self->gpu_va),
                        static_cast<unsigned long long>(self->bytes),
                        static_cast<unsigned long long>(ensure_ns / 1000));
                    ctx.log_stutter_event("RES_MAP", ensure_ns, detail);
                }
                return kS_OK;
            }
            if (cpu_reads && self->bytes) {
                // The game adds its offset to the pointer it is given and reads there (0x145121690): host memory.
                *out = ctx.map_card_written(img, self->gpu_va, self->bytes, CALLER);
                self->map_handed.store(true, std::memory_order_release);
                if (__builtin_expect(track && ensure_ns >= ctx.stutter_threshold_ns(), 0)) {
                    char detail[256];
                    std::snprintf(
                        detail, sizeof detail, "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu tex=1 ensure=%llu",
                        static_cast<unsigned long long>(xs_tid()),
                        static_cast<unsigned long long>(ctx.submitted_serial()),
                        static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(self->gpu_va),
                        static_cast<unsigned long long>(self->bytes),
                        static_cast<unsigned long long>(ensure_ns / 1000));
                    ctx.log_stutter_event("RES_MAP", ensure_ns, detail);
                }
                return kS_OK;
            }
        }
        self->map_handed.store(false, std::memory_order_release);
        *out = reinterpret_cast<void*>(self->gpu_va);
        if (__builtin_expect(track, 0)) {
            const uint64_t total_ns = xs_mono_ns() - t0;
            if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
                char detail[256];
                std::snprintf(
                    detail, sizeof detail, "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu tex=1 ensure=%llu",
                    static_cast<unsigned long long>(xs_tid()), static_cast<unsigned long long>(ctx.submitted_serial()),
                    static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(self->gpu_va),
                    static_cast<unsigned long long>(self->bytes), static_cast<unsigned long long>(ensure_ns / 1000));
                ctx.log_stutter_event("RES_MAP", total_ns, detail);
            }
        }
        return kS_OK;
    }
    if (subresource != 0)
        stopf(CALLER, "ID3D12Resource::Map of a buffer's subresource %u", subresource);
    if (self->committed_buf) {
        if (self->committed_device_only)
            stopf(CALLER, "ID3D12Resource::Map of a DEFAULT committed buffer at 0x%llx",
                  static_cast<unsigned long long>(self->gpu_va));
        *out = self->committed_cpu_ptr;
        return kS_OK;
    }
    if (c.arena_alias)
        stopf(CALLER, "ID3D12Resource::Map of a buffer at 0x%llx in the arena's GPU alias, which the CPU does not see",
              static_cast<unsigned long long>(self->gpu_va));
    *out = reinterpret_cast<void*>(self->gpu_va); // every non-arena pool: the CPU address is the GPU address
    if (__builtin_expect(track, 0)) {
        const uint64_t total_ns = xs_mono_ns() - t0;
        if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
            char detail[224];
            std::snprintf(detail, sizeof detail, "tid=%llu ticket=%llu rip=0x%llx va=0x%llx bytes=%llu tex=0",
                          static_cast<unsigned long long>(xs_tid()),
                          static_cast<unsigned long long>(ctx.submitted_serial()),
                          static_cast<unsigned long long>(caller_rip), static_cast<unsigned long long>(self->gpu_va),
                          static_cast<unsigned long long>(self->bytes));
            ctx.log_stutter_event("RES_MAP", total_ns, detail);
        }
    }
    return kS_OK;
}
GFX_MS_ABI void resource_unmap(XsResource* self, uint32_t, const D3D12Range* written) {
    if (self->kind == ResourceKind::Buffer) {
        if (written != nullptr && written->end <= written->begin)
            return;
        if (self->committed_buf) {
            if (!self->committed_device_only) {
#if defined(__x86_64__) || defined(_M_X64)
                // Flush WC write-combining store buffers on BAR1 Upload committed buffers before any GPU submission.
                _mm_sfence();
#else
                std::atomic_thread_fence(std::memory_order_release);
#endif
            }
            return;
        }
        if (self->placed && self->gpu_va && self->bytes) {
            uint64_t lo = 0;
            uint64_t hi = self->bytes;
            if (written != nullptr) {
                lo = std::min<uint64_t>(written->begin, self->bytes);
                hi = std::min<uint64_t>(written->end, self->bytes);
                if (lo >= hi)
                    return;
            }
            auto& ctx = ctx_of(self->dev);
            const uint64_t write_va = self->gpu_va + lo;
            const uint64_t write_bytes = hi - lo;
            if (ctx.needs_host_write_bracket(write_va)) {
                auto& gm = ctx.gpu_memory();
                const uint64_t tok = gm.host_write_begin(write_va, write_bytes);
                gm.host_write_end(tok, true);
            }
        }
        return;
    }
    Image* img = self->image.load(std::memory_order_acquire);
    if (self->kind == ResourceKind::Texture && img) {
        // Bink plane textures decode into host-owned cached CPU buffers and stage directly to their Vulkan VkImages
        // at frame commit (bink_upload_plane): never watch, readback, or schedule a detile on re-Map/Unmap.
        if (bink_plane_is_registered(self->gpu_va) || bink_in_register_scope()) {
            self->map_handed.store(false, std::memory_order_release);
            return;
        }
        auto& ctx = ctx_of(self->dev);
        // Release one active HostHeap direct/staging readback map ref BEFORE any `!cpu_wrote` early return so
        // explicit empty `written = {0, 0}` unmaps never leak `active_maps` on the shared `CpuRead`. Intents live on
        // the resource with same-thread LIFO preference and cross-thread handoff fallback so an overlapping reader's
        // Unmap(nullptr) never publishes a concurrent writer's partial bytes, cross-thread Map/Unmap handoffs never
        // drop writes or leak entries, and untouched write-only Maps preserve deferred GPU frames (S6/S10).
        const bool cpu_wrote = !written || written->end > written->begin;
        bool was_direct_readback = false;
        bool paired_write_only = false;
        {
            std::lock_guard<std::mutex> lock(self->direct_map_mutex);
            if (!self->direct_map_entries.empty()) {
                was_direct_readback = true;
                const uint64_t tid = current_direct_map_tid();
                size_t match = self->direct_map_entries.size();
                for (size_t i = self->direct_map_entries.size(); i > 0; --i) {
                    if (self->direct_map_entries[i - 1].thread_id == tid) {
                        match = i - 1;
                        break;
                    }
                }
                if (match == self->direct_map_entries.size())
                    match = self->direct_map_entries.size() - 1; // cross-thread Map -> Unmap handoff
                paired_write_only = self->direct_map_entries[match].write_only;
                self->direct_map_entries.erase(self->direct_map_entries.begin() + static_cast<ptrdiff_t>(match));
            }
        }
        bool direct_needs_redetile = false;
        if (was_direct_readback) {
            const bool force_write = written && cpu_wrote;
            const bool check_writes = !written && paired_write_only;
            ctx.end_host_heap_direct_map(img, 1u, check_writes, force_write, &direct_needs_redetile);
            if (direct_needs_redetile) {
                if (self->placed && self->bytes && ctx.needs_host_write_bracket(self->gpu_va)) {
                    auto& gm = ctx.gpu_memory();
                    const uint64_t tok = gm.host_write_begin(self->gpu_va, self->bytes);
                    gm.host_write_end(tok, true);
                }
                ctx.note_redetile(VkDeviceContext::RedetileSource::Unmap);
                ctx.mark_stale(img, Image::DetileCause::Redetile);
            }
        }
        if (!img->contents_from_guest && !self->cpu_write_only_linear &&
            !self->unmap_logged.exchange(true, std::memory_order_acq_rel)) {
            DIAG(gpu_card_written_unmap, "va=%#llx written=%s caller=%#llx",
                 static_cast<unsigned long long>(self->gpu_va),
                 !written ? "unspecified" : (cpu_wrote ? "given" : "empty"), static_cast<unsigned long long>(CALLER));
        }
        if (was_direct_readback)
            return;
        if (!img->contents_from_guest && !cpu_wrote) {
            self->map_handed.store(false, std::memory_order_release);
            return; // read-only Map/Unmap of a GPU-written texture: keep GPU pixels untouched
        }
        // No written range given, after a read: the console ignores the argument and the title passes none from
        // habit. The memory says whether anything was written: as delivered, nothing was, and the card's pixels
        // stay (copying the delivered bytes back over them each frame put the card's own newer values back a frame).
        // Even when the CPU modifies bytes, keep CpuRead alive so subsequent GPU writes still publish async
        // pre-fence readbacks without falling back to synchronous full-GPU-drain Maps.
        if (self->map_handed.exchange(false, std::memory_order_acq_rel)) {
            if (!ctx.unmap_card_written(img, written))
                return;
            // What the CPU wrote was copied to guest memory (with host_write_begin/end) and is detiled before the
            // texture's next use.
            textures::TextureCommitTracker::instance().on_image_unmap_write(img->image_id, self->gpu_va);
            textures::TextureCommitTracker::instance().on_unmap_redetile(CALLER);
            ctx.note_redetile(VkDeviceContext::RedetileSource::Unmap);
            ctx.mark_stale(img, Image::DetileCause::Redetile);
            return;
        }
        // Direct linear upload for CPU-written linear 2D/3D textures (e.g. CFireVolumeGpuGrid 32x32x36 / 64x64x1
        // R32_UINT 3D grids, mediaDecoder_UploadFramePlanes): copy straight from cached CPU backing into a pooled
        // TexStagingSlab -> vkCmdCopyBufferToImage on q0, eliminating host_write_begin/end, paged snapshots, and
        // detile.comp dispatches. Route both full and non-empty partial Unmaps through this single snapshot queue so
        // interleaved full/partial writes preserve each Unmap's exact data through its own Execute cutoff. Skip
        // StorageClass::MappedCard (write-combined ReBAR / W-pool VRAM): CPU memcpy from WC BAR1 stalls
        // renderThread_Entry for ~3.5 ms/frame, whereas falling through to mark_stale(Redetile) reads directly from
        // device-local VRAM on the GPU with zero PCIe readback.
        const bool has_written_bytes = (written == nullptr) || (written->end > written->begin &&
                                                                std::min<uint64_t>(written->begin, self->bytes) <
                                                                    std::min<uint64_t>(written->end, self->bytes));
        if (cpu_wrote && has_written_bytes && self->gpu_va && self->bytes &&
            (self->cpu_write_only_linear ||
             (img->xg_desc.layout == kXgLayoutLinear || img->xg_desc.layout == kXgLayoutRowMajor))) {
            const memory::Classification cls = ctx.gpu_memory().classification_of(self->gpu_va);
            memory::StorageObject dir_obj{};
            const bool mapped_card_wc = ctx.gpu_memory().address_directory().lookup(self->gpu_va, 1, dir_obj) &&
                                        dir_obj.storage_class == memory::StorageClass::MappedCard;
            if (!cls.arena_alias && cls.row != memory::Row::VideoOnly && !mapped_card_wc &&
                ctx.enqueue_direct_linear_texture_upload(img, reinterpret_cast<const void*>(self->gpu_va),
                                                         self->bytes)) {
                textures::TextureCommitTracker::instance().on_image_unmap_write(img->image_id, self->gpu_va);
                ctx.forget_cpu_read(img, Image::CpuReadForgetReason::UnmapGuest);
                return;
            }
        }
        // Guest-backed texture with !map_handed: respect explicit empty or narrower `written` ranges.
        if (img->contents_from_guest && written != nullptr) {
            if (written->end <= written->begin) {
                ctx.note_unmap_empty_skipped();
                return;
            }
            const uint64_t lo = std::min<uint64_t>(written->begin, self->bytes);
            const uint64_t hi = std::min<uint64_t>(written->end, self->bytes);
            if (lo >= hi) {
                ctx.note_unmap_empty_skipped();
                return;
            }
            const uint64_t write_va = self->gpu_va + lo;
            const uint64_t write_bytes = hi - lo;
            const bool narrower = (lo > 0 || hi < self->bytes);
            ctx.forget_cpu_read(img, Image::CpuReadForgetReason::UnmapGuest);
            if (self->placed && write_bytes) {
                auto& gm = ctx.gpu_memory();
                if (ctx.needs_host_write_bracket(write_va)) {
                    const uint64_t tok = gm.host_write_begin(write_va, write_bytes);
                    gm.host_write_end(tok, true);
                }
            }
            uint32_t mask = ~0u;
            if (narrower) {
                ctx.note_unmap_narrow_scoped();
                if (!img->xg_spans.spans.empty() && img->detiled_once.load(std::memory_order_acquire)) {
                    const std::vector<std::pair<uint64_t, uint64_t>> ranges{{write_va, write_bytes}};
                    mask = VkDeviceContext::xg_dirty_mip_mask(*img, ranges);
                }
            }
            if (mask) {
                textures::TextureCommitTracker::instance().on_image_unmap_write(img->image_id, self->gpu_va);
                textures::TextureCommitTracker::instance().on_unmap_redetile(CALLER);
                ctx.note_redetile(VkDeviceContext::RedetileSource::Unmap);
                ctx.mark_stale(img, Image::DetileCause::Redetile, mask);
            }
            return;
        }
        ctx.forget_cpu_read(img, Image::CpuReadForgetReason::UnmapGuest); // the CPU is its author from here
        if (self->placed && self->bytes) {
            auto& gm = ctx.gpu_memory();
            if (ctx.needs_host_write_bracket(self->gpu_va)) {
                const uint64_t tok = gm.host_write_begin(self->gpu_va, self->bytes);
                gm.host_write_end(tok, true);
            }
        }
        // What the CPU wrote is detiled before the texture's next use.
        textures::TextureCommitTracker::instance().on_image_unmap_write(img->image_id, self->gpu_va);
        textures::TextureCommitTracker::instance().on_unmap_redetile(CALLER);
        ctx.note_redetile(VkDeviceContext::RedetileSource::Unmap);
        ctx.mark_stale(img, Image::DetileCause::Redetile);
    }
}
// Slot 10 GetDesc: RCX = the resource, RDX = the output (0x14501f80b; amd_fidelityfx_upscaler_xbox.dll+0x3432,
// +0x3d6e). The output pointer comes back in RAX, as MSVC returns a hidden structure pointer.
GFX_MS_ABI D3D12ResourceDesc* resource_get_desc(XsResource* self, D3D12ResourceDesc* out) {
    if (__builtin_expect(placed_census_enabled(), 0))
        if (Image* img = self->image.load(std::memory_order_acquire))
            ctx_of(self->dev).placed_census().on_exposure(*img, kCensusExpMetaGetDesc);
    *out = self->desc;
    return out;
}
GFX_MS_ABI uint64_t resource_get_gpu_va(XsResource* self) {
    if (__builtin_expect(placed_census_enabled(), 0))
        if (Image* img = self->image.load(std::memory_order_acquire))
            ctx_of(self->dev).placed_census().on_exposure(*img, kCensusExpMetaGetGpuVa);
    return self->gpu_va;
}
const std::array<void*, 24>& resource_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameResource, 24>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsResource>);
        t[2] = reinterpret_cast<void*>(&resource_release);
        t[6] = reinterpret_cast<void*>(&set_name<XsResource>);
        t[8] = reinterpret_cast<void*>(&resource_map);
        t[9] = reinterpret_cast<void*>(&resource_unmap);
        t[10] = reinterpret_cast<void*>(&resource_get_desc);
        t[11] = reinterpret_cast<void*>(&resource_get_gpu_va);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- device: resources
D3D12ResourceAllocationInfo allocation_info(uint32_t count, const D3D12ResourceDesc* descs) {
    if (count == 0)
        return {0, 0x10000};
    D3D12ResourceAllocationInfo total{0, 0};
    for (uint32_t i = 0; i < count; ++i) {
        const D3D12ResourceAllocationInfo a = compute_resource_allocation_info(descs[i]);
        total.alignment = std::max(total.alignment, a.alignment);
        total.size_in_bytes = (total.size_in_bytes + a.alignment - 1) / a.alignment * a.alignment + a.size_in_bytes;
    }
    if (total.alignment)
        total.size_in_bytes = (total.size_in_bytes + total.alignment - 1) / total.alignment * total.alignment;
    return total;
}
// Slot 25: RCX = out, RDX = device (0x14034413f; amd_fidelityfx_upscaler_xbox.dll+0xde99)
GFX_MS_ABI D3D12ResourceAllocationInfo* device_allocation_info(D3D12ResourceAllocationInfo* out, XsDevice*, uint32_t,
                                                               uint32_t count, const D3D12ResourceDesc* descs) {
    *out = allocation_info(count, descs);
    return out;
}
// Slot 108: RCX = out, RDX = device (0x140abfda9), then (mask, count, descs, details). The detail output is never
// read by the game (q23); it receives {offset 0, alignment, size} per description, the PC analogue.
GFX_MS_ABI D3D12ResourceAllocationInfo* device_allocation_info_108(D3D12ResourceAllocationInfo* out, XsDevice*,
                                                                   uint32_t, uint32_t count,
                                                                   const D3D12ResourceDesc* descs, uint64_t* details) {
    *out = allocation_info(count, descs);
    if (details)
        for (uint32_t i = 0; i < count; ++i) {
            const D3D12ResourceAllocationInfo a = compute_resource_allocation_info(descs[i]);
            details[3 * i] = 0, details[3 * i + 1] = a.alignment, details[3 * i + 2] = a.size_in_bytes;
        }
    return out;
}
// Slot 26: RCX = out, RDX = device (0x14247870d)
GFX_MS_ABI D3D12HeapProperties* device_custom_heap_properties(D3D12HeapProperties* out, XsDevice*, uint32_t node,
                                                              uint32_t type) {
    D3D12HeapProperties p{};
    p.type = 4;
    p.creation_node_mask = p.visible_node_mask = node ? node : 1;
    if (type == 1)
        p.cpu_page_property = 1, p.memory_pool_preference = 2;
    else if (type == 2)
        p.cpu_page_property = 2, p.memory_pool_preference = 1;
    else if (type == 3)
        p.cpu_page_property = 3, p.memory_pool_preference = 1;
    else
        stopf(CALLER, "GetCustomHeapProperties of heap type %u", type);
    *out = p;
    return out;
}

uint32_t access_of(const D3D12ResourceDesc& d) {
    return (d.flags & 7u) ? memory::kGpuWrites : memory::kGpuReadOnly; // render target, depth or UAV
}

XsResource* new_resource(XsDevice* dev, const D3D12ResourceDesc& desc) {
    auto* r = new XsResource();
    r->vtable = resource_vtable().data();
    r->dev = dev;
    r->desc = desc;
    r->kind = desc.dimension == 1 ? ResourceKind::Buffer : ResourceKind::Texture;
    return r;
}

memory::GpuMemory::CommittedBufferHeap committed_heap_of(const D3D12HeapProperties* hp) noexcept {
    using H = memory::GpuMemory::CommittedBufferHeap;
    if (!hp)
        return H::Readback;
    switch (hp->type) {
    case 1: // D3D12_HEAP_TYPE_DEFAULT
        return H::Default;
    case 2: // D3D12_HEAP_TYPE_UPLOAD
        return H::Upload;
    case 3: // D3D12_HEAP_TYPE_READBACK
        return H::Readback;
    case 4: // D3D12_HEAP_TYPE_CUSTOM
        if (hp->cpu_page_property == 1)
            return H::Default;
        if (hp->cpu_page_property == 2)
            return H::Upload;
        return H::Readback;
    default:
        return H::Readback;
    }
}

// Committed resources: buffers allocate directly from Vulkan / HostHeap via GpuMemory (DEFAULT -> device memory,
// UPLOAD -> mapped device memory, READBACK -> HostHeap) with zero XMemAlloc or host-pointer imports; textures are
// host VkImages.
int32_t create_committed(XsDevice* self, const D3D12HeapProperties* hp, const D3D12ResourceDesc* desc, uint64_t rip,
                         void** out) {
    XsResource* r = new_resource(self, *desc);
    if (r->kind == ResourceKind::Buffer) {
        r->bytes = desc->width;
        const auto info = self->ctx->gpu_memory().create_committed_buffer(desc->width, committed_heap_of(hp));
        if (!info.handle) {
            DIAG(gpu_resource_failed, "type=committed_buffer bytes=%" PRIu64 " caller=%#" PRIx64, r->bytes, rip);
            delete r;
            *out = nullptr;
            return kE_OUTOFMEMORY;
        }
        r->committed_buf = info.handle;
        r->gpu_va = info.gpu_va;
        r->committed_cpu_ptr = info.cpu_ptr;
        r->committed_device_only = info.device_only;
    } else {
        std::string why;
        Image* img = self->ctx->create_image(*desc, why);
        if (!img) {
            char quoted[768];
            DIAG(gpu_resource_failed, "type=committed_texture caller=%#" PRIx64 " format=%u text=%s", rip, desc->format,
                 diag::quote(quoted, sizeof quoted, why.c_str()));
            delete r;
            return kE_INVALIDARG;
        }
        img->xg_desc = *desc;
        img->xg_desc.pad0 = 0;
        img->xg_desc.pad1 = 0;
        r->image.store(img, std::memory_order_release);
        if (__builtin_expect(placed_census_enabled(), 0))
            self->ctx->placed_census().on_committed_created(*img, resolve_guest_return_rip(rip), *desc);
    }
    publish_live_resource(r, out);
    return kS_OK;
}
// Slot 27 (0x142481bce: query read-back buffers)
GFX_MS_ABI int32_t device_create_committed(XsDevice* self, const D3D12HeapProperties* hp, uint32_t,
                                           const D3D12ResourceDesc* desc, uint32_t, const D3D12ClearValue*, const Guid*,
                                           void** out) {
    if (!desc || !out)
        return kE_POINTER;
    return create_committed(self, hp, desc, CALLER, out);
}
// Slot 127 (0x14193e1b4): console committed resource; display buffers pass heap flag 8 (ALLOW_DISPLAY). The
// runtime's backing goes through XMemAlloc with the display attribute, which the game's hook serves from its
// display pool (q28); the pixels are a host image.
GFX_MS_ABI int32_t device_create_committed_127(XsDevice* self, const D3D12HeapProperties* hp, uint32_t heap_flags,
                                               const D3D12ResourceDesc* desc, uint32_t, const D3D12ClearValue*, void*,
                                               uint32_t, const uint32_t*, const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    if (desc->dimension == 1)
        return create_committed(self, hp, desc, CALLER, out);
    const int32_t hr = create_committed(self, hp, desc, CALLER, out);
    if (hr == kS_OK && (heap_flags & 8u)) {
        auto* r = static_cast<XsResource*>(*out);
        const uint64_t bytes = (compute_resource_allocation_info(*desc).size_in_bytes + 0xFFFF) & ~0xFFFFull;
        r->xmem_attr = kAttrDisplayBuffer;
        r->xmem_ptr = host::mem::host_XMemAlloc(bytes, kAttrDisplayBuffer);
        if (!r->xmem_ptr) {
            DIAG(gpu_resource_failed, "type=committed_resource bytes=%" PRIu64, r->bytes);
            resource_release(r);
            *out = nullptr;
            return kE_OUTOFMEMORY;
        }
    }
    return hr;
}
void record_placed_identity(Image* im, bool req_rt_pool, const D3D12ResourceDesc& desc,
                            const D3D12ClearValue* clear_value) {
    im->placed_desc = desc;
    im->placed_desc.pad0 = 0;
    im->placed_desc.pad1 = 0;
    im->placed_rt_pool_requested = req_rt_pool;
    im->has_placed_clear_value = clear_value != nullptr;
    im->placed_clear_value = {};
    if (clear_value) {
        im->placed_clear_value.format = clear_value->format;
        if (dxgi_format_has_depth(clear_value->format)) {
            im->placed_clear_value.depth_stencil.depth = clear_value->depth_stencil.depth;
            im->placed_clear_value.depth_stencil.stencil =
                dxgi_format_has_stencil(clear_value->format) ? clear_value->depth_stencil.stencil : uint8_t(0);
        } else {
            for (int i = 0; i < 4; ++i)
                im->placed_clear_value.color[i] = clear_value->color[i];
        }
    }
}

void record_placed_census(XsDevice* self, Image* img, uint64_t live_ret, uint64_t va, uint64_t bytes,
                          const D3D12ResourceDesc& desc, bool wants_guest_pixels, bool arena_alias, bool shared_placed,
                          bool adopted_slot70) {
    if (!__builtin_expect(placed_census_enabled(), 0) || !img)
        return;
    const uint64_t rrip = resolve_guest_return_rip(live_ret);
    auto& census = self->ctx->placed_census();
    if (shared_placed) {
        census.on_slot133_shared(*img, rrip);
    } else if (adopted_slot70) {
        census.on_slot133_adopted(*img, rrip, desc);
    } else {
        memory::GpuMemory::PlacementCoverageResult creation_cov{};
        if (wants_guest_pixels && va && bytes && desc.sample_desc.count <= 1u) {
            std::vector<memory::GpuMemory::PlacementMipSpan> spans;
            if (!img->xg_spans.spans.empty()) {
                spans.reserve(img->xg_spans.spans.size());
                for (const XgMipSpan& s : img->xg_spans.spans)
                    spans.push_back({s.begin, s.end, s.mip});
            }
            const memory::GpuMemory::PlacementCoverageQuery q{
                va, bytes, desc.mip_levels ? desc.mip_levels : 1u,
                0u, 0u,    std::span<const memory::GpuMemory::PlacementMipSpan>(spans)};
            std::vector<memory::GpuMemory::PlacementCoverageResult> res;
            if (self->ctx->gpu_memory().query_placement_coverage_batch(
                    std::span<const memory::GpuMemory::PlacementCoverageQuery>(&q, 1), res) &&
                !res.empty()) {
                creation_cov = res[0];
            }
        }
        census.on_slot133_fresh(*img, rrip, va, bytes, desc, wants_guest_pixels, arena_alias,
                                self->ctx->gpu_memory().unmap_seq(), 0, creation_cov);
    }
}

struct PlacedImageReuse {
    Image* img = nullptr;
    bool shared_placed = false;
    bool adopted_slot70 = false;
};

// Look up an identical placed image or adopt a compatible guest-backed slot-70 address texture at `va_lock.va`.
// Caller holds ScopedPlacedVaLock; unlocks slot70_mutex before returning so subsequent register_placed (alias_mutex_)
// preserves lock order placed_va -> slot70_mutex -> alias_mutex_.
PlacedImageReuse try_reuse_placed_image_locked(const ScopedPlacedVaLock& va_lock, uint64_t bytes,
                                               const D3D12ResourceDesc& desc, const D3D12ClearValue* clear_value,
                                               bool is_rt_pool, bool wants_guest_pixels, bool is_bink_plane = false) {
    PlacedImageReuse res{};
    XsDevice* self = va_lock.dev;
    const uint64_t va = va_lock.va;
    if (!va)
        return res;
    // D3D12 defined inheritance: two placed resources at the same VA with an identical placement description
    // (including alignment and semantic optimized clear value) share one Image* so writes through one are directly
    // visible through the other across every heap.
    if (Image* same =
            self->ctx->acquire_identical_placed_image(va, desc, clear_value, is_rt_pool, wants_guest_pixels)) {
        self->placed_shared.fetch_add(1, std::memory_order_relaxed);
        res.img = same;
        res.shared_placed = true;
        return res;
    }
    // Bidirectional deduplication: if slot 70 already created a matching image at this VA before slot 133 / Map ran,
    // adopt it instead of allocating a second VkImage. Bink upload-only planes (wants_guest_pixels=false,
    // is_bink_plane=true) adopt matching upload-only slot-70 images so SRVs and direct uploads share one VkImage (S3).
    if (!wants_guest_pixels && !is_bink_plane)
        return res;
    std::lock_guard<std::mutex> lock(self->slot70_mutex);
    auto [lo, hi] = self->address_textures_by_va.equal_range(va);
    for (auto it = lo; it != hi; ++it) {
        Image* im = it->second.second;
        const bool contents_match = wants_guest_pixels ? im->contents_from_guest.load(std::memory_order_acquire)
                                                       : !im->contents_from_guest.load(std::memory_order_acquire);
        if (im->placed_owner.load(std::memory_order_acquire) == 0 && contents_match && !im->first_mip &&
            !im->rt_pool_planned && !im->freed_by_guest.load(std::memory_order_acquire) && im->guest_bytes == bytes &&
            (desc.layout != 0 || im->xg_desc.alignment == desc.alignment) &&
            self->ctx->image_view_compatible(*im, desc) && im->try_retain()) {
            record_placed_identity(im, is_rt_pool, desc, clear_value);
            // Publish into alias_.placed_by_va BEFORE setting placed_owner = 1 (preserving lock order
            // placed_va -> slot70_mutex -> alias_.mutex) so concurrent H1/H2 commit marking never sees a gap where
            // Slot-70 lookup skips placed_owner != 0 while placed_by_va has not registered `im` yet.
            self->ctx->register_placed(im);
            im->placed_owner.store(1, std::memory_order_release);
            res.img = im;
            res.adopted_slot70 = true;
            return res;
        }
    }
    return res;
}

// Stage 1A: Lazily materialize a metadata-only streamed arena slot-133 placement on first pixel exposure.
// Thread-safe: serialized per VA via ScopedPlacedVaLock (preserving lock order placed_va -> slot70_mutex ->
// alias_mutex_).
Image* ensure_placed_image(XsResource* r, uint64_t rip) {
    if (!r)
        return nullptr;
    if (r->kind == ResourceKind::Texture && r->gpu_va) {
        textures::TextureRegistry::BackingMatch match{};
        if (textures::TextureRegistry::instance().find_backing_overlap(r->gpu_va, r->bytes ? r->bytes : 1u, match)) {
            stopf(rip,
                  "ensure_placed_image reached registered streamed texture backing va=0x%llx (base=0x%llx tex=0x%llx)",
                  static_cast<unsigned long long>(r->gpu_va), static_cast<unsigned long long>(match.base_gpu_va),
                  static_cast<unsigned long long>(match.texture_ptr));
        }
    }
    if (Image* im = r->image.load(std::memory_order_acquire))
        return im;
    if (!r->lazy_placed)
        return nullptr;
    XsDevice* self = r->dev;
    const uint64_t va = r->gpu_va;
    const D3D12ClearValue* clear_ptr = r->has_clear_value ? &r->clear_value : nullptr;
    ScopedPlacedVaLock va_lock(self, va);
    if (Image* im = r->image.load(std::memory_order_acquire))
        return im;
    const bool is_bink_plane = bink_plane_is_registered(va) || bink_in_register_scope();
    const PlacedImageReuse reuse =
        try_reuse_placed_image_locked(va_lock, r->bytes, r->desc, clear_ptr, /*is_rt_pool=*/false,
                                      /*wants_guest_pixels=*/!is_bink_plane, is_bink_plane);
    Image* img = reuse.img;
    const bool shared_placed = reuse.shared_placed;
    const bool adopted_slot70 = reuse.adopted_slot70;
    if (!img) {
        std::string why;
        img = self->ctx->create_image(r->desc, why, /*streaming=*/true);
        if (!img)
            stopf(rip, "placed texture at 0x%llx: %s", static_cast<unsigned long long>(va), why.c_str());
        img->guest_va = va;
        img->xg_desc = r->desc;
        img->xg_desc.pad0 = 0;
        img->xg_desc.pad1 = 0;
        record_placed_identity(img, false, r->desc, clear_ptr);
        img->guest_bytes = r->bytes;
        img->placed_owner.store(1, std::memory_order_release);
        if (is_bink_plane) {
            // Bink plane materialized inside Bink_RegisterTexturePlanes (or already registered): pixels come
            // exclusively from cached CPU buffers via enqueue_direct_image_upload (never detile guest Map backing).
            img->contents_from_guest = false;
            img->newly_created_unpublished = false;
            self->ctx->needs_initialisation(img);
        } else {
            img->contents_from_guest = true;
            img->newly_created_unpublished = true;
            prepare_guest_image_metadata(img);
            self->ctx->mark_stale(img, Image::DetileCause::Initial);
            textures::TextureCommitTracker::instance().on_host_image_created(
                img->image_id, va, r->bytes, /*is_slot70=*/false, /*is_arena=*/true,
                static_cast<uint16_t>(r->desc.width), static_cast<uint16_t>(r->desc.height), r->desc.format,
                r->create_live_ret);
        }
    }
    if (!shared_placed && !adopted_slot70)
        self->ctx->register_placed(img); // publish only once setup & mark_stale are complete
    r->image.store(img, std::memory_order_release);
    self->lazy_placed_materialized.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(placed_census_enabled(), 0))
        self->ctx->placed_census().on_lazy_placed_materialized();
    record_placed_census(self, img, r->create_live_ret, va, r->bytes, r->desc, /*wants_guest_pixels=*/true,
                         /*arena_alias=*/true, shared_placed, adopted_slot70);
    return img;
}

// Slot 133: CreatePlacedResourceAtAddress(va, desc, state, clear, riid, out). As run: a buffer over ranges A-E at
// 0x80b00000 at set-up (0x141e86853). The memory component learns the resource now (copies or binds its pages).
GFX_MS_ABI int32_t device_create_placed_133(XsDevice* self, uint64_t va, const D3D12ResourceDesc* desc, uint32_t,
                                            const D3D12ClearValue* clear_value, const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    const uint64_t live_ret = CALLER;
    XsResource* r = new_resource(self, *desc);
    r->gpu_va = va;
    r->placed = true;
    if (r->kind == ResourceKind::Buffer) {
        r->bytes = desc->width;
        const uint64_t scope_obj = rt_registry().active_commit_guest_obj();
        if (scope_obj != 0) {
            r->rt_pool_planned_buffer = true;
            if (RtAccessSlot* slot =
                    rt_registry().on_commit_buffer_created(scope_obj, self->ctx, r, va, r->bytes, *desc, live_ret)) {
                r->rt_access_slot = slot;
            } else {
                DIAG(gpu_rt_pool_unplanned_access,
                     "op=slot133_commit_buffer va=%#" PRIx64 " bytes=%" PRIu64 " detail=unregistered_scope_obj", va,
                     r->bytes);
                stopf(live_ret,
                      "RT-pool buffer created inside CommitGroup for unregistered guest_obj 0x%llx at 0x%llx "
                      "(bytes=%llu)",
                      static_cast<unsigned long long>(scope_obj), static_cast<unsigned long long>(va),
                      static_cast<unsigned long long>(r->bytes));
            }
        } else {
            const uint32_t access = access_of(*desc) | slot133_descriptor_access(live_ret, out);
            self->ctx->gpu_memory().resource_created(va, r->bytes, access, reinterpret_cast<uint64_t>(r));
        }
    } else {
        r->bytes = compute_resource_allocation_info(*desc).size_in_bytes;
        const memory::Classification cls = self->ctx->gpu_memory().classification_of(va);
        const bool is_rt_pool =
            cls.row == memory::Row::VideoOnly && std::strcmp(cls.pool, "render-target page pool") == 0;
        const uint64_t scope_obj = rt_registry().active_commit_guest_obj();
        if (scope_obj != 0) {
            std::string why;
            Image* img = self->ctx->create_image_rt_pool_deferred(*desc, why);
            if (!img)
                stopf(live_ret, "placed RT-pool texture at 0x%llx: %s", static_cast<unsigned long long>(va),
                      why.c_str());
            img->guest_va = va;
            img->xg_desc = *desc;
            img->xg_desc.pad0 = 0;
            img->xg_desc.pad1 = 0;
            record_placed_identity(img, true, *desc, clear_value);
            img->guest_bytes = r->bytes;
            img->placed_owner.store(1, std::memory_order_release);
            img->contents_from_guest = false;
            img->newly_created_unpublished = false;
            r->rt_pool_planned_texture = true;
            r->image.store(img, std::memory_order_release);
            if (RtAccessSlot* slot = rt_registry().on_commit_texture_created(
                    scope_obj, self->ctx, r, img, img->image_id, va, r->bytes, *desc, live_ret)) {
                img->rt_access_slot = slot;
                r->rt_access_slot = slot;
            } else {
                DIAG(gpu_rt_pool_unplanned_access,
                     "op=slot133_commit_texture va=%#" PRIx64 " bytes=%" PRIu64 " detail=unregistered_scope_obj", va,
                     r->bytes);
                stopf(live_ret,
                      "RT-pool texture created inside CommitGroup for unregistered guest_obj 0x%llx at 0x%llx "
                      "(%llux%u dxgi=%u)",
                      static_cast<unsigned long long>(scope_obj), static_cast<unsigned long long>(va),
                      static_cast<unsigned long long>(desc->width), desc->height, desc->format);
            }
            publish_live_resource(r, out);
            return kS_OK;
        }
        uint32_t access = access_of(*desc) | slot133_descriptor_access(live_ret, out);
        const bool is_bink_plane = bink_plane_is_registered(va) || bink_in_register_scope();
        const bool is_cpu_readback_tex =
            !cls.arena_alias && (access & memory::kCpuReads) != 0 && (access & memory::kCpuWrites) == 0;
        const bool is_host_heap =
            va != 0 && self->ctx->gpu_memory().host_heap_contains(reinterpret_cast<const void*>(va));
        const bool wants_guest_pixels = !is_bink_plane && !is_cpu_readback_tex && (desc->flags & 7u) == 0 &&
                                        desc->sample_desc.count <= 1 && cls.row != memory::Row::VideoOnly;
        // Stage 1A: Eligible guest-filled, single-sample streamed arena placements stay metadata-only (no VkImage, no
        // VRAM allocation, no guest-image registration, no GPU detile) until first pixel exposure via
        // ensure_placed_image(). Bink planes (is_bink_plane) materialize eagerly as upload-only images so the
        // subsequent default slot-70 SRV in grcTexture_Create (0x14034c0b4) reuses the exact same VkImage with zero
        // initial detiles (S3). Non-arena, RT/DSV/UAV, MSAA, and VideoOnly placements also remain eager.
        if (wants_guest_pixels && cls.arena_alias && va != 0 && r->bytes != 0) {
            r->lazy_placed = true;
            r->create_live_ret = live_ret;
            r->has_clear_value = clear_value != nullptr;
            if (clear_value) {
                r->clear_value.format = clear_value->format;
                if (dxgi_format_has_depth(clear_value->format)) {
                    r->clear_value.depth_stencil.depth = clear_value->depth_stencil.depth;
                    r->clear_value.depth_stencil.stencil =
                        dxgi_format_has_stencil(clear_value->format) ? clear_value->depth_stencil.stencil : uint8_t(0);
                } else {
                    for (int i = 0; i < 4; ++i)
                        r->clear_value.color[i] = clear_value->color[i];
                }
            }
            access |= memory::kTextureSource;
            self->ctx->gpu_memory().resource_created(va, r->bytes, access, reinterpret_cast<uint64_t>(r));
            self->lazy_placed_deferred.fetch_add(1, std::memory_order_relaxed);
            if (__builtin_expect(placed_census_enabled(), 0))
                self->ctx->placed_census().on_lazy_placed_deferred();
            publish_live_resource(r, out);
            return kS_OK;
        }
        // Non-lazy placed texture creation (e.g. grcTexture_EnsurePlacedResource 0x1456f7fd7 or
        // gfxRenderTargetMappingContext_CreateDepthMapping 0x1457c11fe): must never alias a live streamed backing.
        if (va != 0) {
            textures::TextureRegistry::BackingMatch match{};
            if (textures::TextureRegistry::instance().find_backing_overlap(va, r->bytes ? r->bytes : 1u, match)) {
                stopf(live_ret,
                      "non-lazy slot 133 CreatePlacedResource targeted registered streamed texture backing "
                      "va=0x%llx (base=0x%llx tex=0x%llx flags=0x%x)",
                      static_cast<unsigned long long>(va), static_cast<unsigned long long>(match.base_gpu_va),
                      static_cast<unsigned long long>(match.texture_ptr), desc->flags);
            }
        }
        // Serialize lookup, slot-70 adoption, allocation, one-time setup (resource_created, mark_stale / MSAA flush),
        // and register_placed per VA (N3) so concurrent identical creates share one ready image and never observe an
        // image before its initial detile is queued or while its last owner is detaching.
        ScopedPlacedVaLock va_lock(self, va);
        const PlacedImageReuse reuse = try_reuse_placed_image_locked(va_lock, r->bytes, *desc, clear_value, is_rt_pool,
                                                                     wants_guest_pixels, is_bink_plane);
        Image* img = reuse.img;
        const bool shared_placed = reuse.shared_placed;
        const bool adopted_slot70 = reuse.adopted_slot70;
        uint64_t pa_va = 0, pa_bytes = 0;
        const bool is_placed_alias_shadow = !is_rt_pool && !wants_guest_pixels && desc->sample_desc.count <= 1 &&
                                            rt_registry().active_placed_alias_scope(pa_va, pa_bytes) && va == pa_va;
        if (!img) {
            std::string why;
            img = is_placed_alias_shadow ? self->ctx->create_image_placed_alias_nonsparse(*desc, va, pa_bytes, why)
                                         : self->ctx->create_image(*desc, why, cls.arena_alias);
            if (!img)
                stopf(live_ret, "placed texture at 0x%llx: %s", static_cast<unsigned long long>(va), why.c_str());
            img->guest_va = va;
            img->xg_desc = *desc;
            img->xg_desc.pad0 = 0;
            img->xg_desc.pad1 = 0;
            record_placed_identity(img, is_rt_pool, *desc, clear_value);
            img->guest_bytes = r->bytes;
            img->placed_owner.store(1, std::memory_order_release);
            // A texture the GPU writes (a render target, depth or UAV) or one in video-only memory has no pixels to
            // fetch; one the game filled has (q22 splash: the CPU writes tiled bytes, 0x14193df4b). Only those are
            // registered for change notifications (a bind's flush over a target's pages would otherwise queue a refresh
            // from game bytes, which stops on video memory or overwrites rendering).
            img->contents_from_guest = wants_guest_pixels;
            img->newly_created_unpublished = wants_guest_pixels;
            img->host_heap_backed = is_host_heap;
            img->cpu_readback_staging = is_cpu_readback_tex && (desc->flags & 7u) == 0 && img->samples <= 1 &&
                                        (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && va != 0 && r->bytes != 0;
        }
        if (img && !img->contents_from_guest)
            access |= memory::kImageBacked;
        else if (img && img->contents_from_guest && cls.arena_alias)
            access |= memory::kTextureSource;
        // Register the resource in GPU memory before publishing img to stale_ / change notifications /
        // placed_by_va_ so submit_worker_thread_ never detiles a slot-2 texture before its pages are bound in
        // rs->bound[p], and no second identical owner can return before mark_stale / MSAA flush have completed.
        self->ctx->gpu_memory().resource_created(va, r->bytes, access, reinterpret_cast<uint64_t>(r));
        if (img && !adopted_slot70 && !shared_placed) {
            if (is_bink_plane) {
                img->contents_from_guest = false;
                img->newly_created_unpublished = false;
                self->ctx->needs_initialisation(img);
            } else if (img->contents_from_guest) {
                prepare_guest_image_metadata(img);
                self->ctx->mark_stale(img, Image::DetileCause::Initial);
                textures::TextureCommitTracker::instance().on_host_image_created(
                    img->image_id, va, r->bytes, /*is_slot70=*/false, cls.arena_alias,
                    static_cast<uint16_t>(desc->width), static_cast<uint16_t>(desc->height), desc->format, live_ret);
            }
        }
        if (img && is_rt_pool &&
            rt_registry().on_untracked_rt_pool_image(img->image_id, va, r->bytes, *desc, live_ret)) {
            img->rt_pool_dedicated_subres_dsv = true;
        }
        if (!shared_placed && !adopted_slot70)
            self->ctx->register_placed(img); // publish only once setup & mark_stale are complete
        r->image.store(img, std::memory_order_release);
        // GPU-written linear or CPU-readable color textures in CPU-accessible heaps (e.g. water simulation grids
        // created via grcRenderTargetUav_CreateWithCpuAddress 0x142913410 and Water_CreateCpuMappedSimulationTarget
        // 0x141bc5950) are read directly through their guest VA via memArena_GetResourceBaseCpuVa without ever calling
        // ID3D12Resource::Map. Publish every GPU submission's retiled pixels straight back to `va` pre-fence.
        const bool is_linear_layout = (desc->layout == kXgLayoutLinear || desc->layout == kXgLayoutRowMajor);
        // CFireVolumeGpuGrid_Create3DTexture (0x145d5dea0, RE-verified) creates 32x32x36 and 64x64x1 linear 3D
        // R32_UINT (DXGI 42) textures with ALLOW_UNORDERED_ACCESS whose UAV is never bound; all other GPU-writable
        // linear color textures keep direct-VA readback enabled.
        const bool is_fire_volume_linear_grid =
            desc->dimension == 4 && desc->format == 42u && (desc->flags & 0x4u) != 0 && (desc->flags & 0x1u) == 0 &&
            ((desc->width == 32u && desc->height == 32u && desc->depth_or_array_size == 36u) ||
             (desc->width == 64u && desc->height == 64u && desc->depth_or_array_size == 1u));
        const bool gpu_write_allowed = (desc->flags & (0x1u | 0x4u)) != 0; // ALLOW_RENDER_TARGET | ALLOW_UAV
        r->cpu_write_only_linear = is_linear_layout && !is_bink_plane && !is_rt_pool && !cls.arena_alias &&
                                   cls.row != memory::Row::VideoOnly && (access & memory::kCpuWrites) != 0 &&
                                   (access & memory::kCpuReads) == 0 &&
                                   (!gpu_write_allowed || is_fire_volume_linear_grid) && img && img->samples <= 1 &&
                                   (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && img->mips == 1 &&
                                   img->layers == 1 && va != 0 && r->bytes != 0;
        if (img && !img->contents_from_guest && !is_bink_plane && !is_rt_pool && !cls.arena_alias &&
            cls.row != memory::Row::VideoOnly && cls.row != memory::Row::FrameSource &&
            !self->ctx->needs_host_write_bracket(va) && img->samples <= 1 &&
            (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && va != 0 && r->bytes != 0 &&
            ((access & memory::kCpuReads) != 0 || (is_linear_layout && !r->cpu_write_only_linear))) {
            self->ctx->register_direct_cpu_read(img, va, r->bytes);
        }
        if (img && !is_rt_pool && img->rt_pool_is_placed_alias) {
            rt_registry().on_placed_alias_texture_created(r, img, img->image_id, va, r->bytes, *desc);
        }
        record_placed_census(self, img, live_ret, va, r->bytes, *desc, wants_guest_pixels, cls.arena_alias,
                             shared_placed, adopted_slot70);
    }
    publish_live_resource(r, out);
    return kS_OK;
}

// Slot 36 (0x141d0b2fa): CreateFence(initial, flags, riid, out)

} // namespace xs_detail

using namespace xs_detail;

Image* resource_image(void* com_resource) noexcept {
    return live_resources().query_image(com_resource);
}
bool try_query_resource_info(const void* com_resource, uint64_t& out_gpu_va, uint64_t& out_bytes) noexcept {
    return live_resources().query_info(com_resource, out_gpu_va, out_bytes);
}
uint64_t resource_gpu_va(void* com_resource) noexcept {
    uint64_t va = 0;
    uint64_t bytes = 0;
    return live_resources().query_info(com_resource, va, bytes) ? va : 0;
}
uint64_t resource_bytes(void* com_resource) noexcept {
    uint64_t va = 0;
    uint64_t bytes = 0;
    return live_resources().query_info(com_resource, va, bytes) ? bytes : 0;
}
bool is_bink_register_scope_active() noexcept {
    return xs_detail::bink_in_register_scope();
}

void bink_register_plane(uint64_t guest_va, uint64_t bytes) {
    if (!guest_va || !bytes)
        return;
    {
        auto& tr = bink_plane_tracker();
        std::lock_guard<std::mutex> lock(tr.mu);
        ++tr.registered_vas[guest_va];
    }
    VkDeviceContext* ctx = active_device();
    if (!ctx)
        return;
    if (Image* img = ctx->find_placed_or_guest_image(guest_va)) {
        // Cancel any pending creation/first-Unmap stale detile: Bink plane pixels arrive directly from host cached
        // CPU buffers via vkCmdCopyBufferToImage at frame commit.
        img->contents_from_guest.store(false, std::memory_order_release);
        img->dirty_mip_mask.store(0, std::memory_order_release);
        if (!img->initialized.load(std::memory_order_acquire))
            ctx->needs_initialisation(img);
        img->release();
    }
}

void bink_enter_register_scope() noexcept {
    ++g_bink_register_scope_depth;
}

void bink_leave_register_scope() noexcept {
    if (g_bink_register_scope_depth > 0)
        --g_bink_register_scope_depth;
}

bool bink_upload_planes(const BinkPlaneUpload* planes, size_t count) {
    if (!planes || !count)
        return false;
    VkDeviceContext* ctx = active_device();
    if (!ctx) {
        DIAG(gpu_degraded, "what=bink_upload_no_device planes=%zu va0=0x%" PRIx64, count, planes[0].guest_va);
        return false;
    }
    std::vector<Image*> retained;
    std::vector<vk_detail::DirectImageUploadRequest> reqs;
    retained.reserve(count);
    reqs.reserve(count);
    auto release_all = [&]() {
        for (Image* im : retained)
            im->release();
        retained.clear();
    };
    for (size_t i = 0; i < count; ++i) {
        const BinkPlaneUpload& p = planes[i];
        if (!p.guest_va || !p.src_bytes || !p.bytes) {
            DIAG(gpu_degraded, "what=bink_upload_invalid_plane idx=%zu/%zu va=0x%" PRIx64 " bytes=%" PRIu64, i, count,
                 p.guest_va, p.bytes);
            release_all();
            return false;
        }
        Image* img = ctx->find_placed_or_guest_image(p.guest_va);
        if (!img) {
            DIAG(gpu_degraded, "what=bink_upload_missing_image idx=%zu/%zu va=0x%" PRIx64 " bytes=%" PRIu64, i, count,
                 p.guest_va, p.bytes);
            release_all();
            return false;
        }
        retained.push_back(img);
        reqs.push_back(vk_detail::DirectImageUploadRequest{img, p.src_bytes, p.width, p.height, p.pitch, p.bytes});
    }
    const bool ok = ctx->enqueue_direct_image_uploads(reqs.data(), reqs.size());
    release_all();
    if (!ok) {
        DIAG(gpu_degraded,
             "what=bink_upload_rejected planes=%zu va0=0x%" PRIx64 " w0=%u h0=%u pitch0=%u bytes0=%" PRIu64, count,
             planes[0].guest_va, planes[0].width, planes[0].height, planes[0].pitch, planes[0].bytes);
    }
    return ok;
}

bool bink_upload_plane(uint64_t guest_va, const void* src_bytes, uint32_t width, uint32_t height, uint32_t pitch,
                       uint64_t bytes) {
    const BinkPlaneUpload one{guest_va, src_bytes, width, height, pitch, bytes};
    return bink_upload_planes(&one, 1);
}

void bink_unregister_plane(uint64_t guest_va, uint64_t /*bytes*/) {
    if (!guest_va)
        return;
    auto& tr = bink_plane_tracker();
    std::lock_guard<std::mutex> lock(tr.mu);
    if (auto it = tr.registered_vas.find(guest_va); it != tr.registered_vas.end()) {
        if (--it->second == 0)
            tr.registered_vas.erase(it);
    }
}

} // namespace host::gfx
