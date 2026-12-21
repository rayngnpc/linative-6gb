#include "diag/diag.h"
#include "diag/timeline.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/pipeline_capture.h"

#include "gfx/root_args.h"
#include "gfx/texture_lod_bias.h"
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
#include <string>
#include <unordered_map>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/desc/hw_descriptors.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/desc/root_signature.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/textures/texture_registry.h"
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/xg_layout.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"

#include "gfx/d3d12_xs_objects.h"
#include "gfx/rt_registry.h"

namespace host::gfx {

namespace xs_detail {

// ---------------------------------------------------------------- descriptor heap (q18)
GFX_MS_ABI uint32_t heap_release(XsDescriptorHeap* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        if (self->desc.type == 0 && (self->desc.flags & 1u) && self->cpu_start && self->bytes && self->dev &&
            self->dev->ctx)
            ctx_of(self->dev).bindless_unregister_heap(self->cpu_start, self->bytes);
        // Drain tracked BufferSlotTable entries synchronously before freeing the backing (HostHeap or XMem) so any
        // slot-owned NativeBufferView references release promptly once the heap is destroyed.
        if (self->desc.type == 0 && self->cpu_start && self->bytes && self->dev && self->dev->ctx)
            ctx_of(self->dev).evict_buffer_views_in_range(self->cpu_start, self->bytes);
        // The game installs a free hook around this Release (0x14248b525) for its borrowed first heap.
        // Teardown order (0x14248ba19 -> 0x14248ba9f): grcGpuHeap_ReleaseGraphicsRanges runs before
        // gfxDescriptorHeap_Release, so on_region_released may already have torn down the FrameArena spanning
        // resource. Pass self->cpu_start (never synthetic gpu_start) and skip if the backing region is already gone.
        if (self->registered && self->dev && self->dev->ctx) {
            ctx_of(self->dev).gpu_memory().resource_destroyed_if_live(self->cpu_start,
                                                                      reinterpret_cast<uint64_t>(self));
        }
        if (self->synthetic_gpu_bytes && self->dev)
            free_synthetic_heap_gpu_va(self->dev, self->gpu_start, self->synthetic_gpu_bytes);
        if (self->cpu_start && !self->borrowed_cpu_backing) {
            if (self->from_host_heap) {
                if (self->dev && self->dev->ctx)
                    ctx_of(self->dev).gpu_memory().host_heap_free(reinterpret_cast<void*>(self->cpu_start));
            } else {
                host::mem::host_XMemFree(reinterpret_cast<void*>(self->cpu_start),
                                         descriptor_heap_attr(self->desc.flags));
            }
        }
        delete self;
    }
    return r;
}
// Slot 9 and 10 return the 8-byte handle in RAX (0x141cf3358, 0x141cf3392).
GFX_MS_ABI uint64_t heap_cpu_start(XsDescriptorHeap* self) {
    return self->cpu_start;
}
GFX_MS_ABI uint64_t heap_gpu_start(XsDescriptorHeap* self) {
    return self->gpu_start;
}
const std::array<void*, 16>& heap_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDescHeap, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsDescriptorHeap>);
        t[2] = reinterpret_cast<void*>(&heap_release);
        t[9] = reinterpret_cast<void*>(&heap_cpu_start);
        t[10] = reinterpret_cast<void*>(&heap_gpu_start);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- device: descriptors (q18, q21)
inline bool is_direct_bar1_descriptor(const XsDevice* self, uint64_t dest, size_t bytes) noexcept {
    return self && self->ctx && self->ctx->gpu_memory().is_direct_bar1_descriptor_va(dest, bytes);
}

void write_descriptor(XsDevice* self, uint64_t dest, const HostDescriptor& d) {
    // Range A/B/C WB shadows cover live WC BAR1 ranges strictly disjoint from `frame_prefix` (Direct Live ReBAR sets
    // `frame_prefix` empty; Linux placed_map puts `frame_prefix` in Range A [or A+B] while shadow covers Range B+C
    // [or C]), so `note_descriptor_write_lockfree` is a guaranteed no-op here. Immutable per-thread Range C skips the
    // 64-shard spinlock and per-32B `_mm_sfence()` when checking mode is off (flushed on list_close / Execute).
    if (const auto target = memory::range_c_shadow_write_target(dest, sizeof d); target.shadow) {
        if (__builtin_expect(target.immutable_rc && !memory::range_c_shadow_descriptor_checking_active(), 1)) {
            std::memcpy(target.shadow, &d, sizeof d);
            std::memcpy(reinterpret_cast<void*>(dest), &d, sizeof d);
        } else {
            memory::RangeCShadowWriteGuard lk(dest, sizeof d);
            std::memcpy(target.shadow, &d, sizeof d);
            std::memcpy(reinterpret_cast<void*>(dest), &d, sizeof d);
        }
        return;
    }
    auto* dst = reinterpret_cast<void*>(dest);
    if (__builtin_expect(is_direct_bar1_descriptor(self, dest, sizeof d), 1)) {
        memory::DescriptorCheckingWriteGuard lk(dest, sizeof d);
        std::memcpy(dst, &d, sizeof d);
        return;
    }
    if (std::memcmp(dst, &d, sizeof d) == 0)
        return;
    memory::DescriptorCheckingWriteGuard lk(dest, sizeof d);
    std::memcpy(dst, &d, sizeof d);
    if (self && self->ctx)
        self->ctx->gpu_memory().note_descriptor_write_lockfree(dest, sizeof d);
}
// Shader-visible descriptors are the console's own words (the settled binding contract; desc/hw_descriptors.h):
// one writer per kind below, each writing a whole 32-byte slot (buffers and samplers fill 16 bytes and zero the rest).
void write_hw(XsDevice* self, uint64_t dest, const HwDescriptorSlot& slot) {
    if (const auto target = memory::range_c_shadow_write_target(dest, sizeof slot); target.shadow) {
        if (__builtin_expect(target.immutable_rc && !memory::range_c_shadow_descriptor_checking_active(), 1)) {
            std::memcpy(target.shadow, &slot, sizeof slot);
            std::memcpy(reinterpret_cast<void*>(dest), &slot, sizeof slot);
        } else {
            memory::RangeCShadowWriteGuard lk(dest, sizeof slot);
            std::memcpy(target.shadow, &slot, sizeof slot);
            std::memcpy(reinterpret_cast<void*>(dest), &slot, sizeof slot);
        }
        return;
    }
    auto* dst = reinterpret_cast<void*>(dest);
    if (__builtin_expect(is_direct_bar1_descriptor(self, dest, sizeof slot), 1)) {
        memory::DescriptorCheckingWriteGuard lk(dest, sizeof slot);
        std::memcpy(dst, &slot, sizeof slot);
        return;
    }
    if (std::memcmp(dst, &slot, sizeof slot) == 0)
        return;
    memory::DescriptorCheckingWriteGuard lk(dest, sizeof slot);
    std::memcpy(dst, &slot, sizeof slot);
    if (self && self->ctx)
        self->ctx->gpu_memory().note_descriptor_write_lockfree(dest, sizeof slot);
}
// A sampler slot is the S# alone (kSamplerDescriptorStrideBytes): the next sixteen bytes are the next sampler's.
void write_hw_sampler(XsDevice* self, uint64_t dest, const HwSamplerDescriptor& smp) {
    static_assert(sizeof smp.words == kSamplerDescriptorStrideBytes);
    if (const auto target = memory::range_c_shadow_write_target(dest, sizeof smp.words); target.shadow) {
        if (__builtin_expect(target.immutable_rc && !memory::range_c_shadow_descriptor_checking_active(), 1)) {
            std::memcpy(target.shadow, smp.words, sizeof smp.words);
            std::memcpy(reinterpret_cast<void*>(dest), smp.words, sizeof smp.words);
        } else {
            memory::RangeCShadowWriteGuard lk(dest, sizeof smp.words);
            std::memcpy(target.shadow, smp.words, sizeof smp.words);
            std::memcpy(reinterpret_cast<void*>(dest), smp.words, sizeof smp.words);
        }
        return;
    }
    auto* dst = reinterpret_cast<void*>(dest);
    if (__builtin_expect(is_direct_bar1_descriptor(self, dest, sizeof smp.words), 1)) {
        memory::DescriptorCheckingWriteGuard lk(dest, sizeof smp.words);
        std::memcpy(dst, smp.words, sizeof smp.words);
        return;
    }
    if (std::memcmp(dst, smp.words, sizeof smp.words) == 0)
        return;
    memory::DescriptorCheckingWriteGuard lk(dest, sizeof smp.words);
    std::memcpy(dst, smp.words, sizeof smp.words);
    if (self && self->ctx)
        self->ctx->gpu_memory().note_descriptor_write_lockfree(dest, sizeof smp.words);
}
// Buffer-slot tracking feeds compute UAV barrier elision (vk_translate_barriers.cpp) and native-buffer-view witness
// staging (vk_translate_binding.cpp).
inline bool track_buffer_slots(const XsDevice* self) noexcept {
    return self && self->ctx;
}
// Publish a buffer descriptor (CBV, SRV, UAV, or address buffer) with seqlock validation against concurrent
// unmap/remap: samples `slot70_applied_unmap_seq`, `unmap_seq()`, and `slot70_pending_unmap_count` BEFORE resolving
// `device_address`, inserts into `BufferSlotTable`, writes the hardware descriptor, and verifies neither `unmap_seq()`
// nor `slot70_applied_unmap_seq` advanced. When an async copy-queue MapTiles unmap has already bumped `unmap_seq()`
// before the worker applied it (`pending_pre`), clamps `created_unmap_seq` to `1` (< every unmap seq >= 2) so the
// delayed sweep never spares a pre-unmap BDA. Retries on concurrent unmap/apply and fails closed to a null descriptor
// if retries are exhausted. Words 4..7 carry the native binding ABI's heap handles for the view (native_binding_abi.h:
// a CBV's UBO / arena window when `cbv`, else the buffer's SSBO or texel view), made inside the same seqlock window so
// a racing unmap that retires the view also republishes the slot.
// Metadata describing whether a buffer/CBV view is eligible for the lock-free FrameArena descriptor fast path
// (raw/structured SSBO or CBV window; typed texel buffers always take the tracked slow path).
struct FrameArenaFastDescInfo {
    bool eligible = false;
    bool writable = false;
    uint32_t kind = 0;   // native_abi::kNativeKindBufRaw or kNativeKindBufStructured (unused for CBVs)
    uint32_t stride = 0; // element stride in bytes (4 for raw, structure_byte_stride for structured)
};

template <typename ResolveFn, typename EncodeFn, typename FillMetaFn>
inline void publish_buffer_descriptor_seqlock(XsDevice* self, uint64_t dest, uint64_t view_va, uint64_t bytes,
                                              ResolveFn&& resolve_bda, EncodeFn&& encode_vsharp, FillMetaFn&& fill_meta,
                                              bool cbv = false, FrameArenaFastDescInfo fast_info = {}) {
    const bool track = track_buffer_slots(self);
    // FrameArena fast path (~99.6% of buffer/CBV descriptors): FrameArena is permanent (never partially unmapped)
    // and uses persistent arena SSBO / arena-window UBO descriptors without per-view NativeBufferView allocations,
    // so we resolve `final_dev_va` directly from cached FrameArena bounds, skip AddressDirectory / slot70_pending /
    // seqlock / note_buffer_slot, and clear any stale non-arena slot at `dest` via lock-free bloom rejection.
    if (__builtin_expect(track && fast_info.eligible && view_va && bytes && bytes <= UINT32_MAX, 1)) {
        uint64_t final_dev_va = 0;
        native_abi::NativeSlotWords native{};
        const bool fast_ok =
            cbv ? self->ctx->try_fast_frame_arena_cbv(view_va, bytes, final_dev_va, native)
                : self->ctx->try_fast_frame_arena_buffer(view_va, bytes, fast_info.kind, fast_info.writable,
                                                         fast_info.stride, final_dev_va, native);
        if (__builtin_expect(fast_ok, 1)) {
            if (__builtin_expect(self->ctx->frame_capture().tracks_buffer_views(), 0))
                self->ctx->frame_capture().note_buffer_view(final_dev_va, view_va, bytes);
            write_hw(self, dest, pack_native_buffer_slot(encode_vsharp(final_dev_va), native));
            self->ctx->clear_buffer_slot(dest);
            return;
        }
    }
    auto& gm = self->ctx->gpu_memory();
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t pre_applied = self->slot70_applied_unmap_seq.load(std::memory_order_seq_cst);
        const uint64_t pre_seq = gm.unmap_seq();
        const bool pending_pre = self->slot70_pending_unmap_count.load(std::memory_order_seq_cst) != 0;
        if (__builtin_expect(pending_pre && view_va && bytes, 0)) {
            const uint64_t view_end = (view_va <= UINT64_MAX - bytes) ? (view_va + bytes) : UINT64_MAX;
            if (self->slot70_pending_overlaps(view_va, view_end)) {
                if (self->ctx->submit_worker_paused_for_test()) {
                    // Test paused the submit worker while an overlapping MapTiles unmap is queued: fail closed to a
                    // null descriptor rather than publishing the pre-unmap BDA.
                    write_hw(self, dest, pack_buffer_descriptor_slot(encode_vsharp(0)));
                    if (track)
                        self->ctx->clear_buffer_slot(dest);
                    return;
                }
                self->ctx->flush_gpu_memory();
                continue;
            }
        }
        uint64_t final = 0;
        if (view_va && bytes) {
            if (attempt == 0 || gm.is_backing_mapped(view_va, bytes))
                final = resolve_bda(view_va, bytes);
        }
        const HwBufferDescriptor vsharp = encode_vsharp(final);
        native_abi::NativeSlotWords native{};
        BufferSlotMeta meta{};
        bool have_meta = false;
        bool permanent_arena_slot = false;
        NativeBufferView* hold_view = nullptr;
        if (track) {
            if (final && fill_meta(meta, final, vsharp)) {
                meta.dest = dest;
                meta.guest_va = view_va;
                meta.device_address = final;
                std::memcpy(meta.vsharp, vsharp.words, sizeof meta.vsharp);
                // Any overlapping pending MapTiles unmap was already flushed above (or failed closed), so `pre_seq`
                // accurately reflects the applied mapping and avoids aging freshly published metadata on disjoint VAs.
                // Stamp `dest_unmap_seq = pre_seq` too so `note_buffer_slot` skips an extra cross-TU `unmap_seq()`
                // load inside `shard.mutex` (if `unmap_seq` advances before completion, the seqlock retries anyway).
                meta.created_unmap_seq = pre_seq;
                meta.dest_unmap_seq = pre_seq;
                native = cbv ? self->ctx->native_cbv_slot_words(meta, &hold_view)
                             : self->ctx->native_buffer_slot_words(meta, &hold_view);
                meta.has_native_slot = (hold_view != nullptr) ? 1u : 0u;
                // Permanent FrameArena arena-SSBO / CBV-window slots hold no per-view `NativeBufferView` ref and are
                // never unmapped during gameplay (and UAV barrier elision decodes their exact bounds directly from
                // `kFlagArenaWindow` words 0..7). Skipping `note_buffer_slot` (and clearing any previously tracked slot
                // via lock-free 1-load bloom rejection) eliminates ~99% of `BufferSlotTable` writes and `nb.slot_mutex`
                // contention on subrender threads.
                const uint64_t meta_end =
                    (view_va <= UINT64_MAX - meta.byte_size) ? (view_va + meta.byte_size) : UINT64_MAX;
                if ((native.tag & native_abi::kFlagArenaWindow) != 0u && hold_view == nullptr &&
                    gm.is_frame_arena_guest_span(view_va, meta_end)) {
                    permanent_arena_slot = true;
                    self->ctx->clear_buffer_slot(dest);
                } else {
                    have_meta = true;
                }
            } else {
                self->ctx->clear_buffer_slot(dest);
            }
        }
        write_hw(self, dest, pack_native_buffer_slot(vsharp, native));
        if (have_meta)
            self->ctx->note_buffer_slot(meta);
        if (hold_view)
            hold_view->release();
        if (__builtin_expect(!view_va || !bytes, 0))
            return; // Null descriptor (zero BDA): no backing mapping to validate against concurrent unmaps.
        if (__builtin_expect(have_meta || permanent_arena_slot, 1)) {
            // `note_buffer_slot()` already finalized its Dekker bracket with `active_writers[stripe].fetch_sub(1,
            // seq_cst)` (or synchronized through `nb_.slot_mutex`), and permanent FrameArena spans are never unmapped
            // during gameplay. An acquire fence here prevents Load-Load hoisting of `unmap_seq` /
            // `slot70_applied_unmap_seq` above `resolve_bda()` at zero extra barrier cost on x86-64.
            std::atomic_thread_fence(std::memory_order_acquire);
        } else {
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        if (__builtin_expect(gm.unmap_seq() == pre_seq &&
                                 self->slot70_applied_unmap_seq.load(std::memory_order_seq_cst) == pre_applied,
                             1))
            return;
    }
    // Persistent concurrent unmap churn: fail closed to a null descriptor rather than risk publishing a stale BDA.
    DIAG(gpu_buffer_desc_seqlock_exhausted, "dest=%#" PRIx64 " va=%#" PRIx64 " bytes=%" PRIu64, dest, view_va, bytes);
    write_hw(self, dest, pack_buffer_descriptor_slot(encode_vsharp(0)));
    if (track)
        self->ctx->clear_buffer_slot(dest);
}
// The final device address a buffer descriptor carries: the memory component's, checked canonical in 48 bits.
uint64_t final_buffer_address(XsDevice* dev, uint64_t address, uint64_t bytes) {
    if (!address || !bytes)
        return 0;
    if (bytes > 0xFFFFFFFFull)
        stopf(0, "a buffer view of %llu bytes", static_cast<unsigned long long>(bytes));
    const uint64_t final = program_address(dev->ctx->gpu_memory().device_address(address, bytes), "a buffer view");
    if (__builtin_expect(final && dev->ctx->frame_capture().tracks_buffer_views(), 0))
        dev->ctx->frame_capture().note_buffer_view(final, address, bytes);
    return final;
}
// An acceleration-structure SRV: validates ownership of the guest TLAS allocation in GpuMemory (stopping loudly on
// unowned VAs rather than returning 0 on GPU) and encodes the canonical 48-bit device address of its persistent
// GPU-ordered native-address slot in RtManager (O(1) shader load, zero guest key, zero < 2^40 VA ceiling).
HwDescriptorSlot acceleration_structure_slot(XsDevice* dev, const D3D12ShaderResourceViewDesc& desc, uint64_t rip) {
    const uint64_t va = desc.acceleration_structure.location;
    if (va == 0u)
        return pack_buffer_descriptor_slot(encode_acceleration_structure_srv_descriptor(desc, 0u, rip));
    if ((va & (kAccelStructAlignment - 1u)) != 0u)
        stopf(rip, "acceleration-structure SRV guest VA 0x%llx is not 256-byte aligned",
              static_cast<unsigned long long>(va));
    if (dev && dev->ctx) {
        memory::GpuMemory& gm = dev->ctx->gpu_memory();
        // Verify guest TLAS allocation is owned in GpuMemory (stops loudly via buffer.unowned_address if unowned).
        const uint64_t pre_seq = gm.unmap_seq();
        (void)gm.device_address(va, kAccelStructAlignment);
        if (dev->ctx->rt_manager().ready()) {
            const uint64_t slot_bda =
                dev->ctx->rt_manager().resolve_or_alloc_tlas_slot(va, kAccelStructAlignment, pre_seq);
            if (!slot_bda)
                stopf(rip, "RtManager: native TLAS slot table exhausted resolving guest VA 0x%llx",
                      static_cast<unsigned long long>(va));
            return pack_native_buffer_slot(encode_acceleration_structure_srv_descriptor(desc, slot_bda, rip),
                                           dev->ctx->native_as_slot_words(slot_bda));
        }
    }
    return pack_buffer_descriptor_slot(encode_acceleration_structure_srv_descriptor(desc, 0u, rip));
}
// The view's bindless index, made on first use (vk_init.cpp heap_index).
uint32_t image_index(XsDevice* dev, Image* img, const ViewKey& key, bool storage, uint64_t rip) {
    std::string why;
    ImageView* v = dev->ctx->get_view(img, key, why);
    if (!v)
        stopf(rip, "view of an image: %s", why.c_str());
    return dev->ctx->heap_index(v, storage);
}
uint32_t element_bytes(uint32_t format, uint32_t stride, uint32_t flags) {
    if (flags & 1u)
        return 4; // raw
    if (stride)
        return stride;
    uint32_t block = 1;
    const uint32_t b = dxgi_format_bytes_per_block(format, &block);
    if (!b || block != 1)
        stopf(0, "a typed buffer view of DXGI format %u", format);
    return b;
}
HostDescriptor texture_descriptor(XsDevice* dev, DescriptorKind kind, Image* img, const ViewKey& key, uint32_t format,
                                  uint32_t dimension, uint64_t rip) {
    std::string why;
    ImageView* v = dev->ctx->get_view(img, key, why);
    if (!v)
        stopf(rip, "view of an image: %s", why.c_str());
    HostDescriptor d{};
    d.kind = kDescriptorTag | uint32_t(kind);
    d.payload = (uint64_t(v->table_generation) << 32) | v->table_index;
    d.format = format;
    d.stride = dimension;
    return d;
}
// The plane a shader view of a two-plane depth format reads: R32_FLOAT_X8X24_TYPELESS (21), R24_UNORM_X8_TYPELESS
// (46) and the console's R16_UNORM_X8_TYPELESS (119) the depth; X32_TYPELESS_G8X24_UINT (22), X24_TYPELESS_G8_UINT
// (47) and X16_TYPELESS_G8_UINT (120) the stencil. In Vulkan such a view keeps the image's own format and selects
// the aspect.
VkImageAspectFlags plane_of_view(uint32_t dxgi) {
    return dxgi == 21 || dxgi == 46 || dxgi == 119   ? VK_IMAGE_ASPECT_DEPTH_BIT
           : dxgi == 22 || dxgi == 47 || dxgi == 120 ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                     : 0;
}
// The two-plane depth format a plane view belongs to.
bool plane_view_of(uint32_t view, uint32_t image) {
    switch (view) {
    case 21:
    case 22:
        return image == 19 || image == 20;
    case 46:
    case 47:
        return image == 44 || image == 45;
    case 119:
    case 120:
        return image == 118;
    default:
        return false;
    }
}
struct SrvImageMeta {
    const VkDeviceContext* ctx = nullptr;
    uint32_t dxgi_format = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t first_mip = 0;
    uint32_t mips = 1;
    uint32_t layers = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t guest_va = 0;
};

SrvImageMeta meta_from_image(const Image* img) noexcept {
    SrvImageMeta m{};
    m.ctx = img->ctx;
    m.dxgi_format = img->dxgi_format;
    m.format = img->format;
    m.aspects = img->aspects;
    m.first_mip = img->first_mip;
    m.mips = img->mips;
    m.layers = img->layers;
    m.width = img->width;
    m.height = img->height;
    m.guest_va = img->guest_va;
    return m;
}

SrvImageMeta meta_from_streamed_layout(const VkDeviceContext* ctx, const textures::StreamedLayoutMeta& meta,
                                       uint64_t guest_va) noexcept {
    SrvImageMeta m{};
    m.ctx = ctx;
    m.dxgi_format = meta.xg_desc.format;
    m.format = map_dxgi_format_strict(meta.xg_desc.format);
    if (dxgi_format_has_depth(meta.xg_desc.format)) {
        m.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (dxgi_format_has_stencil(meta.xg_desc.format))
            m.aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    } else {
        m.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    }
    m.first_mip = 0;
    m.mips = std::max(1u, meta.mips);
    m.layers = std::max(1u, meta.layers);
    m.width = meta.width;
    m.height = meta.height;
    m.guest_va = guest_va;
    return m;
}

VkFormat view_format(const SrvImageMeta& img, uint32_t dxgi) {
    if (!dxgi)
        return img.format;
    if (const VkImageAspectFlags plane = plane_of_view(dxgi)) {
        if (!(img.aspects & plane) || !(img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ||
            !plane_view_of(dxgi, img.dxgi_format))
            stopf(0, "a view of DXGI format %u of an image of DXGI format %u", dxgi, img.dxgi_format);
        // The D16S8 stand-in (D24S8, decided 2026-11-24): an R16_UNORM_X8_TYPELESS view (119) is sampled as a
        // normalised depth, which the D24 depth plane gives as well, with more precision (run 65: the game samples
        // one). Only its raw bits would differ: a raw copy stops (vk_translate.cpp), and a storage view of a depth
        // image is refused when it is made (VkDeviceContext::heap_index).
        return img.format;
    }
    const VkFormat f = map_dxgi_format_strict(dxgi);
    if (f == VK_FORMAT_UNDEFINED)
        stopf(0, "a view of DXGI format %u", dxgi);
    if (f == map_dxgi_format_strict(img.dxgi_format))
        // The image's own format (a depth view of the D16S8 stand-in, a held render target; an R8_UNORM or A8_UNORM view
        // of an A8_UNORM render target held as VK_FORMAT_A8_UNORM, whose channel apply_srv_swizzle moves to where the
        // view's format reads it).
        return img.format;
    // Any other view of a render target held in another format, VK_FORMAT_A8_UNORM included: that format is alone in
    // its compatibility class (8-bit alpha), so no view of another format can be made of it.
    if (!(img.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && img.format != map_dxgi_format_strict(img.dxgi_format))
        stopf(0,
              "a view of DXGI format %u of a render target of DXGI format %u held in VkFormat %d on this card "
              "(VkDeviceContext::render_format): another format's view of its bytes is not built",
              dxgi, img.dxgi_format, int(img.format));
    // A colour view of a depth or depth-stencil image: Vulkan samples a single plane by keeping the image's own
    // format and selecting DEPTH_BIT or STENCIL_BIT in view_aspect (without requiring MUTABLE_FORMAT_BIT across
    // depth/colour). Handles R16_UNORM of D16 / D16S8 (stand-in D24S8), R32_FLOAT of D32 / D32S8, and R8_UINT of any
    // stencil-bearing depth-stencil image.
    if ((img.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && !dxgi_format_has_depth(dxgi)) {
        if (dxgi_format_bytes_per_block(dxgi) == dxgi_format_bytes_per_block(img.dxgi_format))
            return img.format;
        if (dxgi == 41u && (img.dxgi_format == 19u || img.dxgi_format == 20u)) // R32_FLOAT of D32S8
            return img.format;
        if (dxgi == 56u && img.dxgi_format == 118u) // R16_UNORM of D16S8 (or its D24S8 stand-in)
            return img.format;
        if (dxgi == 62u && (img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) // R8_UINT of stencil plane
            return img.format;
    }
    return f;
}
VkFormat view_format(Image* img, uint32_t dxgi) {
    return view_format(meta_from_image(img), dxgi);
}
VkImageAspectFlags view_aspect(const SrvImageMeta& img, uint32_t dxgi, VkFormat f, bool depth_view) {
    if (!(img.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
        return VK_IMAGE_ASPECT_COLOR_BIT;
    if (depth_view)
        return img.aspects;
    if (const VkImageAspectFlags plane = plane_of_view(dxgi))
        return plane;
    // A shader view of a depth format reads one aspect: stencil formats (X24_G8 / X32_G8 / R8_UINT) the stencil.
    if ((f == VK_FORMAT_S8_UINT || dxgi == 62u) && (img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    return VK_IMAGE_ASPECT_DEPTH_BIT;
}
VkImageAspectFlags view_aspect(Image* img, uint32_t dxgi, VkFormat f, bool depth_view) {
    return view_aspect(meta_from_image(img), dxgi, f, depth_view);
}
ViewKey whole_view(Image* img) {
    ViewKey k;
    k.format = img->format;
    k.aspect = img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT && img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT
                   ? VK_IMAGE_ASPECT_DEPTH_BIT
                   : img->aspects;
    k.mip_count = img->mips;
    k.layer_count = img->layers;
    k.type = img->type == VK_IMAGE_TYPE_3D   ? VK_IMAGE_VIEW_TYPE_3D
             : img->type == VK_IMAGE_TYPE_1D ? (img->layers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D)
             : img->layers > 1               ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                             : VK_IMAGE_VIEW_TYPE_2D;
    return k;
}

// Applies D3D12 Shader4ComponentMapping and format-specific logical channel bases (srv_channel_base: A8_UNORM held in
// R8_UNORM has logical {0,0,0,R}, R8_UNORM of an A8_UNORM render target held in VK_FORMAT_A8_UNORM {A,0,0,1}; G8
// stencil-plane SRVs DXGI 22/47/120 held in VK_IMAGE_ASPECT_STENCIL_BIT have logical {0,R,0,1}) onto a sampled
// ViewKey's VkComponentMapping. k.format is the view's format. Identity mapping stays all-zero so views share entries.
void apply_srv_swizzle(ViewKey& k, uint32_t dxgi_fmt, uint32_t mapping) {
    const std::array<VkComponentSwizzle, 4> base = srv_channel_base(dxgi_fmt, k.format);
    const uint32_t m = mapping ? mapping : 0x1688u; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    bool non_id = false;
    uint8_t out[4]{};
    const VkComponentSwizzle id[4] = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B,
                                      VK_COMPONENT_SWIZZLE_A};
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (m >> (i * 3)) & 7u;
        VkComponentSwizzle s = id[i];
        if (c < 4u)
            s = base[c];
        else if (c == 4u)
            s = VK_COMPONENT_SWIZZLE_ZERO;
        else if (c == 5u)
            s = VK_COMPONENT_SWIZZLE_ONE;
        out[i] = uint8_t(s);
        if (s != id[i])
            non_id = true;
    }
    if (non_id)
        for (int i = 0; i < 4; ++i)
            k.swizzle[i] = out[i];
}

inline uint32_t resolve_array_size(uint32_t first_slice, uint32_t array_size, uint32_t total_layers) noexcept {
    if (array_size == 0xFFFFFFFFu)
        return first_slice < total_layers ? total_layers - first_slice : 0u;
    return array_size;
}

// SRV texture key from the public D3D12 description.
ViewKey srv_key_from_meta(const SrvImageMeta& img, const D3D12ShaderResourceViewDesc& v, uint64_t rip,
                          bool keep_full_mip_coords = false) {
    ViewKey k;
    k.format = view_format(img, v.format);
    k.aspect = view_aspect(img, v.format, k.format, false);
    apply_srv_swizzle(k, v.format ? v.format : img.dxgi_format, v.component_mapping);
    // An image that holds only a texture's smaller mips (Image::first_mip) numbers them from 0, and a view that
    // starts above them gets the largest it holds: the bytes of the rest are not the texture's.
    const uint32_t eff_first_mip = keep_full_mip_coords ? 0u : img.first_mip;
    const uint32_t full_mips = img.first_mip + img.mips;
    const uint32_t eff_img_mips = keep_full_mip_coords ? full_mips : img.mips;
    const bool ranged = v.view_dimension != 6 && v.view_dimension != 7;
    uint32_t most = v.tex.most_detailed_mip, mips = v.tex.mip_levels;
    k.req_mip_ranged = ranged;
    if (ranged) {
        k.req_most_mip = most;
        k.req_mip_levels = (mips == 0xFFFFFFFFu || (most < full_mips && mips >= full_mips - most)) ? 0xFFFFFFFFu : mips;
        // R1 invariant: every non-placeholder ranged view with most > 0 is backed by an image with first_mip <= most.
        // Only initial most == 0 placement placeholders may carry first_mip > 0.
        if (most > 0 && most < eff_first_mip)
            stopf(rip, "srv_key: view most_detailed_mip %u < image first_mip %u at 0x%llx (%ux%u, mips %u)", most,
                  eff_first_mip, static_cast<unsigned long long>(img.guest_va), img.width, img.height, full_mips);
        const uint32_t start = std::max(most, eff_first_mip); // in the description's numbering
        if (mips != 0xFFFFFFFFu)
            mips = mips > start - most ? mips - (start - most) : 1u;
        most = start - eff_first_mip; // in the image's
    }
    if (mips == 0xFFFFFFFFu)
        mips = eff_img_mips - most;
    else if (ranged && (eff_first_mip || keep_full_mip_coords))
        mips = std::min(mips, eff_img_mips - most);
    k.base_mip = most;
    k.mip_count = mips;
    if (ranged) {
        // Both D3D12 ResourceMinLODClamp (and RDNA2 T# MIN_LOD) and Vulkan VkImageViewMinLodCreateInfoEXT::minLod count
        // from mip 0 of their respective image (not relative to MostDetailedMip / baseMipLevel). Account for
        // Image::first_mip (where VkImage mip 0 is full-resource mip first_mip), preserve req_min_lod_bits whenever
        // clamp > req_most_mip so streamed first_mip promotions recompute the exact clamp, and detect empty guest mip
        // ranges (MINLOD-1: ResourceMinLODClamp exceeding the coarsest accessible mip returns 0 via null descriptor).
        const float clamp = srv_min_lod_clamp(v);
        if (clamp > static_cast<float>(k.req_most_mip))
            k.req_min_lod_bits = ViewKey::canonical_min_lod_bits(clamp);
        k.empty_mip_range = ViewKey::is_empty_min_lod_range(clamp, k.req_most_mip, k.req_mip_levels, full_mips);
        k.min_lod_bits = k.empty_mip_range
                             ? 0u
                             : ViewKey::compute_effective_min_lod_bits(clamp, eff_first_mip, k.base_mip, k.mip_count);
        if (k.has_min_lod() && img.ctx && !img.ctx->supports_image_view_min_lod())
            stopf(rip,
                  "a shader resource view with ResourceMinLODClamp %g (dimension %u) requires "
                  "VK_EXT_image_view_min_lod",
                  clamp, v.view_dimension);
    }
    switch (v.view_dimension) {
    case 2: // tex1D
        k.type = VK_IMAGE_VIEW_TYPE_1D;
        break;
    case 3: // tex1D array
        k.type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        k.base_layer = v.tex.first_array_slice;
        k.layer_count = resolve_array_size(k.base_layer, v.tex.array_size, img.layers);
        break;
    case 4: // tex2D (PlaneSlice selects a plane of planar formats only)
        k.type = VK_IMAGE_VIEW_TYPE_2D;
        break;
    case 5: // tex2D array
        k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        k.base_layer = v.tex.first_array_slice;
        k.layer_count = resolve_array_size(k.base_layer, v.tex.array_size, img.layers);
        break;
    case 6: // tex2DMS
        k.type = VK_IMAGE_VIEW_TYPE_2D;
        k.base_mip = 0, k.mip_count = 1;
        break;
    case 7: // tex2DMS array: { FirstArraySlice, ArraySize }
        k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        k.base_mip = 0, k.mip_count = 1;
        k.base_layer = v.tex.most_detailed_mip;
        k.layer_count = resolve_array_size(k.base_layer, v.tex.mip_levels, img.layers);
        break;
    case 8:
        k.type = VK_IMAGE_VIEW_TYPE_3D;
        break;
    case 9:
        k.type = VK_IMAGE_VIEW_TYPE_CUBE;
        k.layer_count = 6;
        break;
    case 10: { // cube array: { most detailed, mips, first 2D face, cubes }
        // One cube is a cube: its T# spans six faces, from which the translated program samples it through a Cube
        // image (spv_image.cpp, cube_is_array), and Vulkan wants the view's type to be the image type's
        // (VUID-vkCmdDraw-viewType-07752). The console's sampler takes the slice from the coordinate either way.
        const uint32_t faces = srv_cube_array_faces(v.tex.first_array_slice, v.tex.array_size, img.layers);
        if (faces == 0 || faces % 6 != 0 || v.tex.first_array_slice > img.layers ||
            faces > img.layers - v.tex.first_array_slice)
            stopf(rip, "cube array SRV of faces %u from %u in an image of %u layers", faces, v.tex.first_array_slice,
                  img.layers);
        k.type = faces == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        k.base_layer = v.tex.first_array_slice;
        k.layer_count = faces;
        break;
    }
    default:
        stopf(rip, "shader resource view of dimension %u on a texture", v.view_dimension);
    }
    return k;
}

ViewKey srv_key(Image* img, const D3D12ShaderResourceViewDesc& v, uint64_t rip, bool keep_full_mip_coords = false) {
    return srv_key_from_meta(meta_from_image(img), v, rip, keep_full_mip_coords);
}

// Slot 17 (q21): CreateConstantBufferView(desc, dest). A CBV takes a raw GPU address without an ID3D12Resource
// (grcBuffer_CreateResource skips slot 133 for pure CBVs in slot 2), so the view itself is the memory event.
GFX_MS_ABI void device_create_cbv(XsDevice* self, const D3D12ConstantBufferViewDesc* desc, uint64_t dest) {
    const uint64_t rip = CALLER;
    const D3D12ConstantBufferViewDesc d = desc ? *desc : D3D12ConstantBufferViewDesc{};
    if (d.buffer_location)
        rt_registry().on_raw_va_reference(d.buffer_location, "CreateCBV", rip);
    publish_buffer_descriptor_seqlock(
        self, dest, d.buffer_location, d.size_in_bytes,
        [&](uint64_t va, uint64_t sz) {
            const uint64_t bda = program_address(self->ctx->gpu_memory().device_address(va, sz), "a buffer view");
            if (__builtin_expect(bda && self->ctx->frame_capture().tracks_buffer_views(), 0))
                self->ctx->frame_capture().note_buffer_view(bda, va, sz);
            return bda;
        },
        [&](uint64_t bda) { return encode_cbv_descriptor(d, bda, rip); },
        [&](BufferSlotMeta& meta, uint64_t, const HwBufferDescriptor& vsharp) {
            if (!vsharp.words[2])
                return false;
            meta.byte_size = uint64_t(vsharp.words[2]) * 16ull; // encoded 16-byte-rounded extent
            meta.elem_count = uint32_t(meta.byte_size / 4ull);
            meta.is_writable = 0;
            meta.is_raw = 0;
            meta.identity_swizzle = 1;
            return true;
        },
        /*cbv=*/true, FrameArenaFastDescInfo{/*eligible=*/true});
    if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
        self->ctx->bindless_note_slot_overwrite(dest);
}
// Slot 18: CreateShaderResourceView(resource, desc, dest). A null resource with a description is a null descriptor
// (the game makes five of these at set-up, as-run row 10).
GFX_MS_ABI void device_create_srv(XsDevice* self, XsResource* res, const D3D12ShaderResourceViewDesc* desc,
                                  uint64_t dest) {
    const uint64_t rip = CALLER;
    auto clear_tracked = [&] {
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
    };
    if (!res) {
        if (!desc)
            stopf(rip, "CreateShaderResourceView with neither a resource nor a description");
        if (desc->view_dimension == 11) { // the game's way (0x1456ac000): no resource, the address in the description
            write_hw(self, dest, acceleration_structure_slot(self, *desc, rip));
            if (track_buffer_slots(self))
                self->ctx->clear_buffer_slot(dest);
            clear_tracked();
            return;
        }
        if (desc->view_dimension == 1)
            write_hw(self, dest, pack_buffer_descriptor_slot(encode_buffer_srv_descriptor(*desc, 0, rip)));
        else
            write_hw(self, dest, HwDescriptorSlot{}); // a null texture: index 0, the null view
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        clear_tracked();
        return;
    }
    if (res->kind == ResourceKind::Buffer) {
        if (!desc)
            stopf(rip, "CreateShaderResourceView of a buffer without a description");
        if (desc->view_dimension == 11) {
            write_hw(self, dest, acceleration_structure_slot(self, *desc, rip));
            if (track_buffer_slots(self))
                self->ctx->clear_buffer_slot(dest);
            clear_tracked();
            return;
        }
        if (desc->view_dimension != 1)
            stopf(rip, "buffer SRV of dimension %u", desc->view_dimension);
        const uint32_t eb = element_bytes(desc->format, desc->buffer.structure_byte_stride, desc->buffer.flags);
        const uint64_t off = buffer_view_byte_offset(desc->buffer.first_element, desc->format,
                                                     desc->buffer.structure_byte_stride, desc->buffer.flags, rip);
        const uint64_t bytes = uint64_t(desc->buffer.num_elements) * eb;
        const bool is_raw = (desc->buffer.flags & 1u) != 0;
        const FrameArenaFastDescInfo fast_info{
            /*eligible=*/is_raw || desc->buffer.structure_byte_stride != 0u,
            /*writable=*/false,
            /*kind=*/is_raw ? native_abi::kNativeKindBufRaw : native_abi::kNativeKindBufStructured,
            /*stride=*/is_raw ? 4u : desc->buffer.structure_byte_stride,
        };
        publish_buffer_descriptor_seqlock(
            self, dest, res->gpu_va + off, bytes,
            [&](uint64_t va, uint64_t sz) { return final_buffer_address(self, va, sz); },
            [&](uint64_t bda) { return encode_buffer_srv_descriptor(*desc, bda, rip); },
            [&](BufferSlotMeta& meta, uint64_t, const HwBufferDescriptor& vsharp) {
                if (!bytes)
                    return false;
                meta.byte_size = bytes;
                meta.elem_count = desc->buffer.num_elements;
                meta.dxgi_format = desc->format;
                meta.structure_stride = desc->buffer.structure_byte_stride;
                meta.is_writable = 0;
                meta.is_raw = is_raw ? 1 : 0;
                // DXGI 65 (A8_UNORM) maps to VK_FORMAT_R8_UNORM with intrinsic swizzle (0,0,0,R); VkBufferView lacks
                // VkComponentMapping so mark identity_swizzle = 0 to force the software V# DST_SEL path.
                meta.identity_swizzle =
                    (desc->format != 65u && (desc->component_mapping == 0 || desc->component_mapping == 0x1688u)) ? 1
                                                                                                                  : 0;
                meta.gfx10_format = uint8_t((vsharp.words[3] >> 12u) & 0x7Fu);
                return true;
            },
            /*cbv=*/false, fast_info);
        clear_tracked();
        return;
    }
    const textures::ActiveViewContext& view_ctx = textures::TextureRegistry::active_view_context();
    if (view_ctx.kind == textures::ActiveViewContext::Kind::Publish) {
        stopf(rip,
              "streamed texture published via slot 18 CreateShaderResourceView instead of slot 70 "
              "(tex=0x%llx va=0x%llx min_mip=%u)",
              static_cast<unsigned long long>(view_ctx.texture_ptr), static_cast<unsigned long long>(res->gpu_va),
              view_ctx.min_mip);
    }
    Image* img = ensure_placed_image(res, rip);
    if (!img)
        stopf(rip, "CreateShaderResourceView of a texture without a backing image");
    ViewKey key = desc ? srv_key(img, *desc, rip) : whole_view(img);
    if (!desc)
        apply_srv_swizzle(key, img->dxgi_format, 0);
    const uint32_t index = image_index(self, img, key, false, rip);
    if (__builtin_expect(placed_census_enabled(), 0)) {
        const uint32_t mn = key.base_mip + img->first_mip;
        const uint32_t mx = mn + (key.mip_count ? key.mip_count - 1u : 0u);
        self->ctx->placed_census().on_exposure(*img, kCensusExpSlot18Srv, mn, mx);
    }
    write_hw(self, dest, pack_image_descriptor_slot(encode_image_srv_descriptor(res->desc, desc, index, rip)));
    if (track_buffer_slots(self))
        self->ctx->clear_buffer_slot(dest);
    clear_tracked();
}
// Slot 19: CreateUnorderedAccessView(resource, counter, desc, dest)
GFX_MS_ABI void device_create_uav(XsDevice* self, XsResource* res, XsResource* counter,
                                  const D3D12UnorderedAccessViewDesc* desc, uint64_t dest) {
    const uint64_t rip = CALLER;
    auto clear_tracked = [&] {
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
    };
    if (counter)
        stopf(rip, "CreateUnorderedAccessView with a counter resource");
    if (!res) {
        if (!desc)
            stopf(rip, "CreateUnorderedAccessView with neither a resource nor a description");
        if (desc->view_dimension == 1)
            write_hw(self, dest, pack_buffer_descriptor_slot(encode_buffer_uav_descriptor(*desc, 0, rip)));
        else
            write_hw(self, dest, HwDescriptorSlot{});
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        clear_tracked();
        return;
    }
    if (res->kind == ResourceKind::Buffer) {
        if (!desc || desc->view_dimension != 1)
            stopf(rip, "buffer UAV without a buffer description");
        const uint32_t eb = element_bytes(desc->format, desc->buffer.structure_byte_stride, desc->buffer.flags);
        const uint64_t off = buffer_view_byte_offset(desc->buffer.first_element, desc->format,
                                                     desc->buffer.structure_byte_stride, desc->buffer.flags, rip);
        const uint64_t bytes = uint64_t(desc->buffer.num_elements) * eb;
        const bool is_raw = (desc->buffer.flags & 1u) != 0;
        const FrameArenaFastDescInfo fast_info{
            /*eligible=*/is_raw || desc->buffer.structure_byte_stride != 0u,
            /*writable=*/true,
            /*kind=*/is_raw ? native_abi::kNativeKindBufRaw : native_abi::kNativeKindBufStructured,
            /*stride=*/is_raw ? 4u : desc->buffer.structure_byte_stride,
        };
        publish_buffer_descriptor_seqlock(
            self, dest, res->gpu_va + off, bytes,
            [&](uint64_t va, uint64_t sz) { return final_buffer_address(self, va, sz); },
            [&](uint64_t bda) { return encode_buffer_uav_descriptor(*desc, bda, rip); },
            [&](BufferSlotMeta& meta, uint64_t, const HwBufferDescriptor& vsharp) {
                if (!bytes)
                    return false;
                meta.byte_size = bytes;
                meta.elem_count = desc->buffer.num_elements;
                meta.dxgi_format = desc->format;
                meta.structure_stride = desc->buffer.structure_byte_stride;
                meta.is_writable = 1;
                meta.is_raw = is_raw ? 1 : 0;
                meta.identity_swizzle = (desc->format != 65u) ? 1 : 0;
                meta.gfx10_format = uint8_t((vsharp.words[3] >> 12u) & 0x7Fu);
                return true;
            },
            /*cbv=*/false, fast_info);
        clear_tracked();
        return;
    }
    Image* img = ensure_placed_image(res, rip);
    if (!img)
        stopf(rip, "CreateUnorderedAccessView of a texture without a backing image");
    ViewKey k = whole_view(img);
    if (desc) {
        k.format = view_format(img, desc->format);
        k.aspect = view_aspect(img, desc->format, k.format, false); // a depth-stencil's plane: its depth or stencil
        k.base_mip = desc->tex.mip_slice;
        k.mip_count = 1;
        switch (desc->view_dimension) {
        case 2:
            k.type = VK_IMAGE_VIEW_TYPE_1D;
            k.layer_count = 1;
            break;
        case 3:
            k.type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            k.base_layer = desc->tex.first_array_slice;
            k.layer_count = resolve_array_size(k.base_layer, desc->tex.array_size, img->layers);
            break;
        case 4:
            k.type = VK_IMAGE_VIEW_TYPE_2D;
            k.layer_count = 1;
            break;
        case 5:
            k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            k.base_layer = desc->tex.first_array_slice;
            k.layer_count = resolve_array_size(k.base_layer, desc->tex.array_size, img->layers);
            break;
        case 8:
            k.type = VK_IMAGE_VIEW_TYPE_3D;
            if (desc->tex.first_array_slice != 0 ||
                (desc->tex.array_size != 0xFFFFFFFFu && desc->tex.array_size != std::max(1u, img->depth >> k.base_mip)))
                stopf(rip, "a UAV of a slice range of a 3D texture");
            k.layer_count = 1;
            break;
        default:
            stopf(rip, "texture UAV of dimension %u", desc->view_dimension);
        }
    }
    // Design 5.3: the view's sampled and storage indices, and for 32_32_UINT the R64_UINT storage view of the same
    // image (one 64-bit class: the image is mutable) that 64-bit atomics take.
    HwUavIndices index;
    index.sampled = image_index(self, img, k, false, rip);
    index.storage = image_index(self, img, k, true, rip);
    if (__builtin_expect(placed_census_enabled(), 0)) {
        const uint32_t mn = k.base_mip + img->first_mip;
        const uint32_t mx = mn + (k.mip_count ? k.mip_count - 1u : 0u);
        self->ctx->placed_census().on_exposure(*img, kCensusExpSlot19Uav, mn, mx);
    }
    if (k.format == VK_FORMAT_R32G32_UINT) {
        ViewKey wide = k;
        wide.format = VK_FORMAT_R64_UINT;
        index.wide = image_index(self, img, wide, true, rip);
    }
    write_hw(self, dest, pack_image_descriptor_slot(encode_image_uav_descriptor(res->desc, desc, index, rip)));
    if (track_buffer_slots(self))
        self->ctx->clear_buffer_slot(dest);
    clear_tracked();
}
// Slot 20: CreateRenderTargetView(resource, desc, dest)
GFX_MS_ABI void device_create_rtv(XsDevice* self, XsResource* res, const D3D12RenderTargetViewDesc* desc,
                                  uint64_t dest) {
    const uint64_t rip = CALLER;
    if (!res) {
        HostDescriptor d{};
        d.kind = kDescriptorTag | uint32_t(DescriptorKind::Rtv);
        write_descriptor(self, dest, d);
        return;
    }
    Image* img = res->kind == ResourceKind::Texture ? ensure_placed_image(res, rip) : nullptr;
    if (!img)
        stopf(rip, "a render target view of a buffer");
    ViewKey k;
    k.format = view_format(img, desc ? desc->format : 0);
    k.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    k.type = VK_IMAGE_VIEW_TYPE_2D;
    if (desc) {
        switch (desc->view_dimension) {
        case 4: // tex2D
            k.base_mip = desc->tex.mip_slice;
            break;
        case 5: // tex2D array
        case 8: // tex3D: { mip, first W slice, W size } on a 2D-array-compatible volume
            k.base_mip = desc->tex.mip_slice;
            k.base_layer = desc->tex.first_array_slice;
            k.layer_count = desc->tex.array_size;
            k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            break;
        case 6: // tex2DMS
            break;
        default:
            stopf(rip, "render target view of dimension %u", desc->view_dimension);
        }
    }
    if (k.layer_count == 0xFFFFFFFFu) {
        const uint32_t total = img->layers * std::max(1u, img->depth >> k.base_mip);
        k.layer_count = resolve_array_size(k.base_layer, k.layer_count, total);
    }
    if (__builtin_expect(placed_census_enabled(), 0)) {
        const uint32_t mn = k.base_mip + img->first_mip;
        self->ctx->placed_census().on_exposure(*img, kCensusExpSlot20Rtv, mn, mn);
    }
    write_descriptor(self, dest,
                     texture_descriptor(self, DescriptorKind::Rtv, img, k, desc ? desc->format : res->desc.format,
                                        desc ? desc->view_dimension : 4, rip));
}
// Slot 21: CreateDepthStencilView(resource, desc, dest)
GFX_MS_ABI void device_create_dsv(XsDevice* self, XsResource* res, const D3D12DepthStencilViewDesc* desc,
                                  uint64_t dest) {
    const uint64_t rip = CALLER;
    if (!res) {
        HostDescriptor d{};
        d.kind = kDescriptorTag | uint32_t(DescriptorKind::Dsv);
        write_descriptor(self, dest, d);
        return;
    }
    Image* img = res->kind == ResourceKind::Texture ? ensure_placed_image(res, rip) : nullptr;
    if (!img || !(img->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
        stopf(rip, "a depth-stencil view of a resource without depth");
    ViewKey k;
    k.format = img->format;
    k.aspect = img->aspects;
    k.type = VK_IMAGE_VIEW_TYPE_2D;
    uint32_t dsv_flags = kDsvFlagNone;
    if (desc) {
        if (desc->flags & ~kDsvFlagMask)
            stopf(rip, "depth-stencil view with unknown flags 0x%x", desc->flags);
        dsv_flags = desc->flags;
        // In the format the card holds it in (D16S8 as D24S8 where the card lacks it: VkDeviceContext::device_format).
        if (desc->format && self->ctx->device_format(map_dxgi_format_strict(desc->format)) != img->format)
            stopf(rip, "a depth-stencil view in format %u of a resource in format %u", desc->format, res->desc.format);
        switch (desc->view_dimension) {
        case 3:
            k.base_mip = desc->mip_slice;
            break;
        case 4:
            k.base_mip = desc->mip_slice;
            k.base_layer = desc->first_array_slice;
            k.layer_count = desc->array_size;
            k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            break;
        case 5: // tex2DMS
            break;
        case 6: // tex2DMS array: { FirstArraySlice, ArraySize } at +0x0c/+0x10 (sub_1414a6940:0x1414a6a0f)
            k.base_mip = 0;
            k.base_layer = desc->mip_slice;
            k.layer_count = desc->first_array_slice;
            k.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            break;
        default:
            stopf(rip, "depth-stencil view of dimension %u", desc->view_dimension);
        }
    }
    if (k.layer_count == 0xFFFFFFFFu && k.base_layer < img->layers)
        k.layer_count = img->layers - k.base_layer;
    if (__builtin_expect(placed_census_enabled(), 0)) {
        const uint32_t mn = k.base_mip + img->first_mip;
        self->ctx->placed_census().on_exposure(*img, kCensusExpSlot21Dsv, mn, mn);
    }
    HostDescriptor d = texture_descriptor(self, DescriptorKind::Dsv, img, k, desc ? desc->format : res->desc.format,
                                          desc ? desc->view_dimension : 3, rip);
    d.flags = dsv_flags;
    write_descriptor(self, dest, d);
}
// A texture descriptor (word 5 carries PERF_MOD 4, encode_image_common; a buffer slot's word 5 is 0 or, native-tagged,
// a texel index or bias: native_abi::slot_is_image) whose sampled (word 0) or storage (word 7) index names a replaced
// address image's view.
__attribute__((noinline)) void count_replaced_view_copies(XsDevice* dev, uint32_t count, uint64_t src) {
    const DescriptorHeapStore& heaps = dev->ctx->descriptor_heaps();
    const auto* src_base = static_cast<const uint8_t*>(
        memory::descriptor_read_ptr(reinterpret_cast<const void*>(src), size_t(count) * 32u));
    uint64_t hits = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto* w = reinterpret_cast<const uint32_t*>(src_base + uint64_t(i) * 32);
        if (native_abi::slot_is_image(w) && (w[5] >> 20 & 0xFu) == 4u &&
            (heaps.replaced(w[0] & 0x7FFFFFu) || heaps.replaced(w[7] & 0x7FFFFFu)))
            ++hits;
    }
    if (hits)
        dev->slot70_replaced_copies.fetch_add(hits, std::memory_order_relaxed);
    if (dev->log_address_view_replacements) // which views of address textures the game copies into its tables
        for (uint32_t i = 0; i < count; ++i) {
            const auto* w = reinterpret_cast<const uint32_t*>(src_base + uint64_t(i) * 32);
            if (!native_abi::slot_is_image(w) || (w[5] >> 20 & 0xFu) != 4u)
                continue;
            // P0-07: Capture immutable diagnostic fields inside with_owner() so a concurrent unmap/replacement cannot
            // destroy the view/image between pointer load and dereference; format/log once unlocked.
            uint64_t guest_va = 0;
            uint32_t mips = 0, base_mip = 0, mip_count = 0;
            heaps.with_owner(w[0] & 0x7FFFFFu, [&](void* raw) {
                const auto* v = static_cast<const ImageView*>(raw);
                if (v && v->image && v->image->guest_va &&
                    v->image->contents_from_guest.load(std::memory_order_acquire)) {
                    guest_va = v->image->guest_va;
                    mips = v->image->mips;
                    base_mip = v->key.base_mip;
                    mip_count = v->key.mip_count;
                }
            });
            if (guest_va)
                logf("[gfx] address view copied: 0x%llx mips %u from %u count %u\n",
                     static_cast<unsigned long long>(guest_va), mips, base_mip, mip_count);
        }
}
// Slot 24 (q21): CopyDescriptorsSimple(count, dst, src, type): the 32 bytes are position-independent.
GFX_MS_ABI void device_copy_descriptors(XsDevice* self, uint32_t count, uint64_t dst, uint64_t src, uint32_t type) {
    if (__builtin_expect(self->track_replaced_view_copies.load(std::memory_order_relaxed) &&
                             self->slot70_any_replaced.load(std::memory_order_relaxed),
                         0) &&
        type != 1)
        count_replaced_view_copies(self, count, src); // type 1: samplers
    static_assert(descriptor_stride_bytes(0) == sizeof(HwDescriptorSlot),
                  "CBV/SRV/UAV descriptor stride must match HwDescriptorSlot");
    const size_t copy_bytes = size_t(count) * descriptor_stride_bytes(type);
    const bool check_bindless = (type == 0 && self && self->ctx && self->ctx->bindless_check_enabled());
    std::vector<HwDescriptorSlot> copied_slots;
    std::vector<uint8_t> src_freed;
    bool bindless_noted = false;
    const bool guard_copy = (type == 0 && copy_bytes != 0 && track_buffer_slots(self));
    bool copy_guard_global = false;
    uint32_t copy_guard_stripe = 0;
    if (guard_copy)
        copy_guard_stripe = self->ctx->begin_buffer_slot_copy_guard(dst, copy_guard_global);
    if (copy_bytes) {
        const void* read_src = memory::descriptor_read_ptr(reinterpret_cast<const void*>(src), copy_bytes);
        if (check_bindless) {
            // Capture source descriptor bytes AND source freed/uninitialized state together under bindless_check_mutex_
            // BEFORE writing any destination slots (safe for overlapping copies and concurrent persistent-slot reuse).
            self->ctx->bindless_snapshot_copy_sources(src, read_src, count, copied_slots, src_freed);
        }
        const void* copy_src = check_bindless ? static_cast<const void*>(copied_slots.data()) : read_src;
        if (const auto target = memory::range_c_shadow_write_target(dst, copy_bytes); target.shadow) {
            if (__builtin_expect(target.immutable_rc && !check_bindless &&
                                     !memory::range_c_shadow_descriptor_checking_active(),
                                 1)) {
                std::memmove(target.shadow, copy_src, copy_bytes);
                std::memcpy(reinterpret_cast<void*>(dst), target.shadow, copy_bytes);
            } else {
                // Serialize concurrent dual writes (shadow + live WC BAR1) and bindless-checker updates on mutable
                // Range A/B slots (or under checking mode) so the checker observes the exact bytes in total order.
                memory::RangeCShadowWriteGuard lk(dst, copy_bytes);
                std::memmove(target.shadow, copy_src, copy_bytes);
                std::memcpy(reinterpret_cast<void*>(dst), target.shadow, copy_bytes);
                if (check_bindless && !copied_slots.empty()) {
                    self->ctx->bindless_note_copy_descriptors(dst, copied_slots.data(), count, src, src_freed.data());
                    bindless_noted = true;
                }
            }
        } else {
            auto* dst_p = reinterpret_cast<void*>(dst);
            if (__builtin_expect(is_direct_bar1_descriptor(self, dst, copy_bytes), 0)) {
                memory::DescriptorCheckingWriteGuard lk(dst, copy_bytes);
                std::memmove(dst_p, copy_src, copy_bytes);
            } else if (std::memcmp(dst_p, copy_src, copy_bytes) != 0) {
                memory::DescriptorCheckingWriteGuard lk(dst, copy_bytes);
                std::memmove(dst_p, copy_src, copy_bytes);
                if (self && self->ctx)
                    self->ctx->gpu_memory().note_descriptor_write_lockfree(dst, copy_bytes);
            }
        }
    }
    if (guard_copy) {
        self->ctx->copy_buffer_slots(dst, src, count, /*caller_holds_writer_guard=*/true);
        self->ctx->end_buffer_slot_copy_guard(copy_guard_stripe, copy_guard_global);
    } else if (type == 0 && track_buffer_slots(self)) {
        self->ctx->copy_buffer_slots(dst, src, count);
    }
    if (check_bindless && !bindless_noted && !copied_slots.empty())
        self->ctx->bindless_note_copy_descriptors(dst, copied_slots.data(), count, src, src_freed.data());
}

// Slots 70 / 71 (0x144ecc81b): (xg resource description, view description + GPU address at +0x28, dest). As run,
// the first call (device set-up, 0x1424792f9) is a raw buffer SRV: format R32_TYPELESS, dimension 1, flags RAW,
// FirstElement/NumElements in dwords (0x145bdb96c..0x145bdb9c2).
template <bool Uav>
GFX_MS_ABI void device_create_view_at_address(XsDevice* self, const D3D12ResourceDesc* xg,
                                              const D3D12XboxAddressViewDesc* ext, uint64_t dest) {
    const uint64_t rip = CALLER;
    const uint64_t va = ext->gpu_va;
    if (!va) {
        DIAG(gpu_null_address_view, "site=%#" PRIx64 " slot=%u dest=%#" PRIx64 " dimension=%u format=%u", rip,
             Uav ? 71 : 70, dest, ext->view_dimension, ext->format);
        // Null address view (e.g. unbacked streaming texture placeholder in sub_14501f1a0 ->
        // grcTextureView_CreateSrv, which zeroes the texture's GPU address before pixels stream in): match
        // CreateShaderResourceView / CreateUnorderedAccessView with res == nullptr.
        if (xg->dimension == 1)
            write_hw(self, dest,
                     pack_buffer_descriptor_slot(Uav ? encode_address_buffer_uav(*ext, 0, rip)
                                                     : encode_address_buffer_srv(*ext, 0, rip)));
        else
            write_hw(self, dest, HwDescriptorSlot{}); // a null texture: index 0, the null view
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
        return;
    }
    if (xg->dimension == 1) {
        uint64_t first = 0;
        uint32_t num = 0, stride = 0, flags = 0;
        if (Uav) {
            const auto* v = reinterpret_cast<const D3D12UnorderedAccessViewDesc*>(ext);
            if (v->view_dimension != 1)
                stopf(rip, "slot 71 buffer of view dimension %u", v->view_dimension);
            first = v->buffer.first_element, num = v->buffer.num_elements;
            stride = v->buffer.structure_byte_stride, flags = v->buffer.flags;
        } else {
            const auto* v = reinterpret_cast<const D3D12ShaderResourceViewDesc*>(ext);
            if (v->view_dimension != 1)
                stopf(rip, "slot 70 buffer of view dimension %u", v->view_dimension);
            first = v->buffer.first_element, num = v->buffer.num_elements;
            stride = v->buffer.structure_byte_stride, flags = v->buffer.flags;
        }
        const uint32_t eb = element_bytes(ext->format, stride, flags);
        // No resource stands over a raw address: the view itself is the memory component's event.
        const uint64_t bytes = uint64_t(num) * eb;
        if (bytes > 0xFFFFFFFFull)
            stopf(rip, "a buffer view of %llu bytes", static_cast<unsigned long long>(bytes));
        const uint64_t view_va = va + first * eb;
        if (view_va)
            rt_registry().on_raw_va_reference(view_va, Uav ? "Slot71.buffer" : "Slot70.buffer", rip);
        if (bytes && __builtin_expect(rt_registry().is_pool_va(view_va), 0) &&
            !self->ctx->gpu_memory().has_external_buffer(view_va, bytes)) {
            DIAG(gpu_rt_pool_unplanned_access, "op=%s va=%#" PRIx64 " bytes=%" PRIu64 " detail=unplanned_pool_buffer",
                 Uav ? "slot71_buffer" : "slot70_buffer", view_va, bytes);
            stopf(rip, "%s buffer view at committed RT-pool VA 0x%llx (+0x%llx) has no host-planned pooled buffer",
                  Uav ? "slot 71" : "slot 70", static_cast<unsigned long long>(view_va),
                  static_cast<unsigned long long>(bytes));
        }
        const bool is_raw = (flags & 1u) != 0;
        const FrameArenaFastDescInfo fast_info{
            /*eligible=*/is_raw || stride != 0u,
            /*writable=*/Uav,
            /*kind=*/is_raw ? native_abi::kNativeKindBufRaw : native_abi::kNativeKindBufStructured,
            /*stride=*/is_raw ? 4u : stride,
        };
        publish_buffer_descriptor_seqlock(
            self, dest, view_va, bytes,
            [&](uint64_t bva, uint64_t bsz) {
                const uint64_t bda = program_address(self->ctx->gpu_memory().device_address(bva, bsz), "a buffer view");
                if (__builtin_expect(bda && self->ctx->frame_capture().tracks_buffer_views(), 0))
                    self->ctx->frame_capture().note_buffer_view(bda, bva, bsz);
                return bda;
            },
            [&](uint64_t bda) {
                return Uav ? encode_address_buffer_uav(*ext, bda, rip) : encode_address_buffer_srv(*ext, bda, rip);
            },
            [&](BufferSlotMeta& meta, uint64_t, const HwBufferDescriptor& vsharp) {
                if (!bytes)
                    return false;
                meta.byte_size = bytes;
                meta.elem_count = num;
                meta.dxgi_format = ext->format;
                meta.structure_stride = stride;
                meta.is_writable = Uav ? 1 : 0;
                meta.is_raw = is_raw ? 1 : 0;
                meta.identity_swizzle = (ext->format != 65u && (Uav || ext->shader4_component_mapping == 0 ||
                                                                ext->shader4_component_mapping == 0x1688u))
                                            ? 1
                                            : 0;
                meta.gfx10_format = uint8_t((vsharp.words[3] >> 12u) & 0x7Fu);
                return true;
            },
            /*cbv=*/false, fast_info);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
        return;
    }
    // A texture over game memory (the splash, q22): one image per (address, canonical description), kept until an
    // overlapping view replaces it; its pixels come from the game's tiled bytes, refreshed when the memory component
    // reports a change. Hash canonical fields only: the game's desc builders leave pad0/pad1 unwritten on the stack.
    const auto* view = reinterpret_cast<const D3D12ShaderResourceViewDesc*>(ext);
    if (self->log_address_view_replacements)
        logf("[gfx] address view: 0x%llx %llux%u mips %u format %u dim %u most %u levels %u words %08x %08x %08x %08x "
             "dest 0x%llx frame %llu +0x%x\n",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(xg->width), xg->height,
             unsigned(xg->mip_levels), unsigned(xg->format), ext->view_dimension, view->tex.most_detailed_mip,
             view->tex.mip_levels, ext->view_words[3], ext->view_words[4], ext->view_words[5], ext->view_words[6],
             static_cast<unsigned long long>(dest),
             static_cast<unsigned long long>(self->ctx->gpu_memory().bound_frame(va)), unsigned(va & 0xffffu));
    const uint64_t key = self->ctx->canonical_image_desc_hash(va, *xg);
    if (Uav)
        stopf(rip, "slot 71 on a texture over game memory");
    const auto* srv = reinterpret_cast<const D3D12ShaderResourceViewDesc*>(ext);
    const textures::ActiveViewContext& view_ctx = textures::TextureRegistry::active_view_context();
    if (view_ctx.kind == textures::ActiveViewContext::Kind::StreamCreate) {
        // Temporary SRV created inside UpdateResidency (grcTexture_CreateThunk / CreateTextureOnBlock) before the
        // first Publish: never sampled before Publish overwrites it, so emit a null descriptor with zero image work.
        write_hw(self, dest, HwDescriptorSlot{});
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
        return;
    }
    if (view_ctx.kind == textures::ActiveViewContext::Kind::Publish && self->ctx->streamed_textures()) {
        // Streamed texture owned by StreamedTextureManager (right-sized dense VkImage swapped on rank change;
        // zero vkCreateImage / vkAllocateMemory on the publish path). Even when no mips are resident yet, allocate a
        // tracked deferred descriptor slot via `publish_view_slot` so upload/copy completion rebinds it in place.
        auto pub = self->ctx->streamed_textures()->resolve_for_publish(view_ctx.texture_ptr, *srv, view_ctx.min_mip);
        if (!pub.live_entry || (!pub.img && !pub.meta)) {
            if (pub.img)
                pub.img->release();
            write_hw(self, dest, HwDescriptorSlot{});
            if (track_buffer_slots(self))
                self->ctx->clear_buffer_slot(dest);
            if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
                self->ctx->bindless_note_slot_overwrite(dest);
            return;
        }
        const ViewKey full_k =
            pub.img ? srv_key(pub.img, pub.effective_srv, rip, /*keep_full_mip_coords=*/true)
                    : srv_key_from_meta(meta_from_streamed_layout(self->ctx, *pub.meta, va), pub.effective_srv, rip,
                                        /*keep_full_mip_coords=*/true);
        const uint32_t idx =
            self->ctx->streamed_textures()->publish_view_slot(view_ctx.texture_ptr, pub, full_k, rip, dest);
        if (pub.img)
            pub.img->release();
        if (idx == 0) {
            write_hw(self, dest, HwDescriptorSlot{});
            if (track_buffer_slots(self))
                self->ctx->clear_buffer_slot(dest);
            if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
                self->ctx->bindless_note_slot_overwrite(dest);
            return;
        }
        write_hw(self, dest, pack_image_descriptor_slot(encode_image_srv_descriptor(*xg, srv, idx, rip)));
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot70_write(dest, idx);
        return;
    }
    if (__builtin_expect(rt_registry().is_pool_va(va), 0)) {
        rt_registry().on_raw_va_reference(va, "Slot70.texture", rip);
        Image* pm = rt_registry().find_committed_image_at_base_va(va);
        const bool ok = pm && (pm->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && self->ctx->image_view_compatible(*pm, *xg);
        if (!ok) {
            const char* reason = !pm ? "no_committed_pooled_image_at_base_va"
                                     : (!(pm->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ? "pooled_image_not_sampled"
                                                                                  : "pooled_image_view_incompatible");
            const uint64_t pm_id = pm ? pm->image_id : 0;
            const uint32_t pm_fmt = pm ? pm->dxgi_format : 0;
            if (pm)
                pm->release();
            DIAG(gpu_rt_pool_unplanned_access, "op=slot70_texture va=%#" PRIx64 " bytes=%" PRIu64 " detail=%s", va,
                 compute_resource_allocation_info(*xg).size_in_bytes, reason);
            stopf(rip,
                  "slot 70 texture view at committed RT-pool VA 0x%llx (%llux%ux%u dxgi=%u) failed registry "
                  "resolution (%s; target img=#%llu dxgi=%u)",
                  static_cast<unsigned long long>(va), static_cast<unsigned long long>(xg->width), xg->height,
                  unsigned(xg->depth_or_array_size), unsigned(xg->format), reason,
                  static_cast<unsigned long long>(pm_id), pm_fmt);
        }
        const ViewKey pk = srv_key(pm, *srv, rip);
        const uint32_t pool_index = image_index(self, pm, pk, false, rip);
        write_hw(self, dest, pack_image_descriptor_slot(encode_image_srv_descriptor(*xg, srv, pool_index, rip)));
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot70_write(dest, pool_index);
        pm->release();
        return;
    }
    // Non-streamed slot-70 texture over game memory (boot splash, pool-2, op-0 placed/dictionary textures):
    // full-mip (first_mip == 0) cache keyed by (va, canonical desc hash), retired under epoch safety on overlap/unmap.
    const auto va_cls = self->ctx->gpu_memory().classification_of(va);
    const uint64_t layout_bytes = compute_resource_allocation_info(*xg).size_in_bytes;
    const uint64_t range_limit = std::min(layout_bytes, self->ctx->gpu_memory().bytes_to_range_end(va));
    const uint64_t effective_bytes = range_limit ? range_limit : layout_bytes;
    const uint64_t req_end = (va <= UINT64_MAX - effective_bytes) ? (va + effective_bytes) : UINT64_MAX;
    uint64_t pre_unmap_seq = self->ctx->gpu_memory().unmap_seq();
    uint64_t pre_remap_gen = 0;
    uint64_t pre_applied_ep = 0;
    uint32_t pre_recent_head = 0;

    auto clamp_pending_unmap_seq = [&](Image* im) {
        if (__builtin_expect(self->slot70_pending_unmap_count.load(std::memory_order_relaxed) != 0, 0)) {
            self->slot70_pending_intervals.query_overlap(va, req_end, [&](uint64_t seq) {
                auto pit = self->slot70_pending_by_seq.find(seq);
                if (pit == self->slot70_pending_by_seq.end())
                    return;
                auto& p = pit->second;
                p.touched = true;
                if (p.seq > 0 && im->created_unmap_seq >= p.seq)
                    im->created_unmap_seq = p.seq - 1;
            });
        }
    };
    auto stamp_new_unmap_seq = [&](Image* im) {
        im->created_unmap_seq = pre_unmap_seq;
        clamp_pending_unmap_seq(im);
    };

    // Publish the hardware descriptor strictly under `slot70_mutex` while verifying `img` is still the live resident
    // entry for `key`, so no concurrent unmap/overlap eviction can remove `img` between residency verification and the
    // descriptor write.
    auto write_slot70_hw_locked = [&](uint32_t idx, const HwDescriptorSlot& hw_slot) {
        write_hw(self, dest, hw_slot);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot70_write(dest, idx);
    };
    auto commit_slot70_descriptor = [&](Image* img, uint32_t idx) -> bool {
        const HwDescriptorSlot hw_slot = pack_image_descriptor_slot(encode_image_srv_descriptor(*xg, srv, idx, rip));
        TL_LOCK_GUARD(self->slot70_mutex, "slot70_mutex:commit");
        auto it = self->address_textures.find(key);
        if (it == self->address_textures.end() || it->second != img)
            return false;
        write_slot70_hw_locked(idx, hw_slot);
        return true;
    };

    bool published = false;
    for (int slot70_attempt = 0; slot70_attempt < 4; ++slot70_attempt) {
        std::vector<Image*> ready_release;
        std::vector<Slot70EvictedCleanup> evict_cleanup;
        Image* hit_img = nullptr;
        bool hit_needs_live_check = false;
        uint64_t hit_expected_map_gen = 0;
        uint64_t pre_arena_token = 0;
        {
            TL_LOCK_GUARD(self->slot70_mutex, "slot70_mutex:lookup");
            pre_remap_gen = self->slot70_remap_applied_gen;
            pre_applied_ep = self->slot70_applied_unmap_seq.load(std::memory_order_relaxed);
            pre_recent_head = self->slot70_recent_applied_head;
            if (va_cls.arena_alias)
                pre_arena_token = self->ctx->gpu_memory().arena_live_token_snapshot();
            if (auto it = self->address_textures.find(key); it != self->address_textures.end()) {
                self->slot70_hits.fetch_add(1, std::memory_order_relaxed);
                hit_img = it->second;
                hit_expected_map_gen = hit_img->created_map_gen;
                if (pre_unmap_seq > hit_img->created_unmap_seq) {
                    hit_needs_live_check = true;
                } else {
                    clamp_pending_unmap_seq(hit_img);
                }
                hit_img->retain();
            }
        }
        if (hit_img) {
            // Check `is_backing_mapped` (which takes GpuMemory::state_mu), `mark_stale`, and `image_index` strictly
            // OFF `slot70_mutex` so unmap drains never stall on `slot70_mutex` behind a concurrent GpuMemory flush.
            // Queue `mark_stale` BEFORE publishing the updated `created_unmap_seq` / `created_map_gen` so no competing
            // thread can observe the updated generation and submit a draw ahead of the refresh.
            bool still_resident = true;
            bool retry_stale_gen = false;
            if (hit_needs_live_check) {
                uint64_t cur_map_gen = 0;
                const bool live_now = self->ctx->gpu_memory().is_backing_mapped(va, effective_bytes, &cur_map_gen);
                const bool backing_changed = live_now && cur_map_gen != 0 && cur_map_gen != hit_expected_map_gen;
                if (backing_changed && hit_img->contents_from_guest.load(std::memory_order_acquire))
                    self->ctx->mark_stale(hit_img, Image::DetileCause::Redetile);
                TL_LOCK_GUARD(self->slot70_mutex, "slot70_mutex:live_check");
                if (auto it = self->address_textures.find(key);
                    it != self->address_textures.end() && it->second == hit_img) {
                    if (live_now) {
                        if (hit_img->created_map_gen != hit_expected_map_gen &&
                            hit_img->created_map_gen != cur_map_gen) {
                            retry_stale_gen = true;
                        } else {
                            if (pre_unmap_seq > hit_img->created_unmap_seq)
                                stamp_new_unmap_seq(hit_img);
                            if (cur_map_gen != 0)
                                hit_img->created_map_gen = cur_map_gen;
                        }
                    } else {
                        clamp_pending_unmap_seq(hit_img);
                    }
                } else {
                    still_resident = false;
                }
            }
            if (!still_resident || retry_stale_gen) {
                hit_img->release();
                pre_unmap_seq = std::max(pre_unmap_seq, self->ctx->gpu_memory().unmap_seq());
                continue;
            }
            const ViewKey k = srv_key(hit_img, *srv, rip);
            const uint32_t hit_index = image_index(self, hit_img, k, false, rip);
            const bool committed = commit_slot70_descriptor(hit_img, hit_index);
            hit_img->release();
            if (!committed) {
                pre_unmap_seq = std::max(pre_unmap_seq, self->ctx->gpu_memory().unmap_seq());
                continue;
            }
            published = true;
            break;
        }
        Image* cand = nullptr;
        bool reused_placed = false;
        Image* pm = rt_registry().find_committed_image_at_base_va(va);
        if (pm && (!(pm->usage & VK_IMAGE_USAGE_SAMPLED_BIT) || !self->ctx->image_view_compatible(*pm, *xg))) {
            pm->release();
            pm = nullptr;
        }
        if (!pm)
            pm = self->ctx->find_matching_placed_image(va, *xg);
        if (pm) {
            if (pm->placed_owner.load(std::memory_order_acquire) != 0) {
                cand = pm;
                reused_placed = true;
            } else {
                pm->release();
            }
        }
        if (!cand) {
            if (__builtin_expect(self->slot70_build_hook_armed.load(std::memory_order_acquire), 0))
                run_slot70_build_hook_for_test(self);
            XgLayoutSpans spans;
            if (xg->dimension > 1u && xg->sample_desc.count <= 1)
                spans = xg_compute_layout_spans(*xg);
            std::string why;
            cand = build_address_texture_image_offlock(self->ctx, va, *xg, std::move(spans), effective_bytes,
                                                       va_cls.arena_alias, why);
            if (!cand)
                stopf(rip, "texture at address 0x%llx: %s", static_cast<unsigned long long>(va), why.c_str());
            uint64_t created_map_gen = 0;
            (void)self->ctx->gpu_memory().is_backing_mapped(va, effective_bytes, &created_map_gen);
            cand->created_map_gen = created_map_gen;
        }
        const ViewKey ck = srv_key(cand, *srv, rip);
        const uint32_t cand_index = image_index(self, cand, ck, false, rip);
        const HwDescriptorSlot cand_hw_slot =
            pack_image_descriptor_slot(encode_image_srv_descriptor(*xg, srv, cand_index, rip));

        if (__builtin_expect(self->slot70_insert_hook_armed.load(std::memory_order_acquire), 0))
            run_slot70_insert_hook_for_test(self);

        Image* winner = nullptr;
        Image* published_exclusive_tex = nullptr;
        bool winner_needs_live_check = false;
        uint64_t winner_expected_map_gen = 0;
        bool aborted_unmapped = false;
        const uint64_t cand_end = (va <= UINT64_MAX - cand->guest_bytes) ? (va + cand->guest_bytes) : UINT64_MAX;
        const uint64_t check_end = std::max(req_end, cand_end);
        for (int reval_attempt = 0;; ++reval_attempt) {
            uint64_t seen_remap_gen = 0;
            uint64_t seen_applied_ep = 0;
            uint32_t seen_recent_head = 0;
            bool need_reval = false;
            {
                TL_LOCK_GUARD(self->slot70_mutex, "slot70_mutex:insert");
                if (auto it = self->address_textures.find(key); it != self->address_textures.end()) {
                    self->slot70_hits.fetch_add(1, std::memory_order_relaxed);
                    winner = it->second;
                    winner_expected_map_gen = winner->created_map_gen;
                    if (pre_unmap_seq > winner->created_unmap_seq)
                        winner_needs_live_check = true;
                    else
                        clamp_pending_unmap_seq(winner);
                    winner->retain();
                    break;
                }
                bool overlapping_remap_applied = false;
                if (va_cls.arena_alias && !reused_placed && self->slot70_remap_applied_gen != pre_remap_gen) {
                    const uint64_t cur_applied_ep = self->slot70_applied_unmap_seq.load(std::memory_order_relaxed);
                    const uint64_t applied_delta =
                        (cur_applied_ep >= pre_applied_ep) ? (cur_applied_ep - pre_applied_ep) : UINT64_MAX;
                    if (applied_delta > XsDevice::kSlot70RecentAppliedCap) {
                        overlapping_remap_applied = true;
                    } else {
                        for (uint64_t k = 0; k < applied_delta; ++k) {
                            const auto& rec = self->slot70_recent_applied[(pre_recent_head + uint32_t(k)) %
                                                                          XsDevice::kSlot70RecentAppliedCap];
                            if (rec.va < check_end && va < rec.end) {
                                overlapping_remap_applied = true;
                                break;
                            }
                        }
                    }
                    if (!overlapping_remap_applied) {
                        pre_remap_gen = self->slot70_remap_applied_gen;
                        pre_applied_ep = cur_applied_ep;
                        pre_recent_head = self->slot70_recent_applied_head;
                    }
                }
                if (overlapping_remap_applied) {
                    // If a full-coverage paired remap is already queued for [va, check_end) with no newer unpaired
                    // unmap, the submit worker may momentarily be between that paired unmap and its queued remap.
                    // Defer revalidation to `on_slot70_map_tiles_unmap_applied(remap_token)` via `stamp_new_unmap_seq`
                    // instead of spuriously failing closed on `filled_run() == 0` mid-pair.
                    uint64_t max_paired_cover_seq = 0;
                    uint64_t max_unpaired_seq = 0;
                    if (self->slot70_pending_unmap_count.load(std::memory_order_relaxed) != 0) {
                        self->slot70_pending_intervals.query_overlap(va, check_end, [&](uint64_t seq) {
                            auto pit = self->slot70_pending_by_seq.find(seq);
                            if (pit == self->slot70_pending_by_seq.end())
                                return;
                            const auto& p = pit->second;
                            if (p.remap_token != 0) {
                                if (p.va <= va && p.end >= check_end)
                                    max_paired_cover_seq = std::max(max_paired_cover_seq, seq);
                            } else {
                                max_unpaired_seq = std::max(max_unpaired_seq, seq);
                            }
                        });
                    }
                    if (max_paired_cover_seq > max_unpaired_seq) {
                        overlapping_remap_applied = false;
                        pre_remap_gen = self->slot70_remap_applied_gen;
                        pre_applied_ep = self->slot70_applied_unmap_seq.load(std::memory_order_relaxed);
                        pre_recent_head = self->slot70_recent_applied_head;
                    }
                }
                if (overlapping_remap_applied) {
                    if (reval_attempt >= 2) {
                        aborted_unmapped = true;
                        break;
                    }
                    seen_remap_gen = self->slot70_remap_applied_gen;
                    seen_applied_ep = self->slot70_applied_unmap_seq.load(std::memory_order_relaxed);
                    seen_recent_head = self->slot70_recent_applied_head;
                    need_reval = true;
                } else {
                    uint64_t evict_epoch = 0;
                    auto spare = [&](Image* old) noexcept {
                        if (old->guest_va == va) {
                            const D3D12ResourceDesc& od = old->xg_desc;
                            if (od.width == xg->width && od.height == xg->height && od.layout == xg->layout &&
                                od.sample_desc.count == xg->sample_desc.count)
                                return true;
                        }
                        return false;
                    };
                    if (!reused_placed && __builtin_expect(self->ctx->bindless_check_enabled(), 0)) {
                        bindless_set_slot70_recreate_context(va, uint32_t(xg->width), xg->height,
                                                             uint32_t(xg->mip_levels), xg->format, va_cls.arena_alias);
                        self->ctx->bindless_on_slot70_recreate(va, cand->first_mip, 0u, 0u);
                    }
                    evict_address_textures_in_range_locked(self, va, cand->guest_bytes, evict_epoch, true, spare,
                                                           /*post_unmap=*/false, nullptr, nullptr, ext->view_dimension,
                                                           &evict_cleanup);
                    stamp_new_unmap_seq(cand);
                    self->address_textures.emplace(key, cand);
                    self->address_textures_by_va.emplace(va, std::make_pair(key, cand));
                    self->slot70_intervals.insert(va, cand->guest_bytes, XsDevice::Slot70IntervalEntry{key, cand});
                    ++self->slot70_mutation_gen;
                    if (!reused_placed) {
                        if (bink_plane_is_registered(va) || bink_in_register_scope()) {
                            cand->contents_from_guest = false;
                            cand->newly_created_unpublished = false;
                            self->ctx->needs_initialisation(cand);
                        } else {
                            prepare_guest_image_metadata(cand);
                            self->ctx->mark_stale(cand, Image::DetileCause::Initial);
                            textures::TextureCommitTracker::instance().on_host_image_created(
                                cand->image_id, va, cand->guest_bytes, /*is_slot70=*/true, va_cls.arena_alias,
                                static_cast<uint16_t>(xg->width), static_cast<uint16_t>(xg->height), xg->format, rip);
                            if (va_cls.arena_alias) {
                                published_exclusive_tex = cand;
                                published_exclusive_tex->retain();
                            }
                        }
                    } else {
                        self->placed_shared.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (__builtin_expect(placed_census_enabled(), 0)) {
                        if (!reused_placed) {
                            const uint32_t base_frame =
                                va_cls.arena_alias ? self->ctx->gpu_memory().bound_frame(va) : 0u;
                            self->ctx->placed_census().on_slot70_created(*cand, /*is_replacement=*/false, rip, va,
                                                                         cand->guest_bytes, *xg, cand->first_mip,
                                                                         /*is_placeholder=*/false, va_cls.arena_alias,
                                                                         base_frame, 0u, cand->created_unmap_seq, 0);
                        }
                        self->ctx->placed_census().on_slot70_key_added(*cand, key, reused_placed, rip);
                    }
                    if (evict_epoch) {
                        self->slot70_retired_count.store(uint32_t(self->retired_address_textures.size()),
                                                         std::memory_order_seq_cst);
                        ready_release = collect_unpinned_address_textures_locked(self);
                    }
                    // Publish the hardware descriptor while holding `slot70_mutex` so no eviction can race ahead.
                    write_slot70_hw_locked(cand_index, cand_hw_slot);
                    published = true;
                    cand = nullptr; // cache ownership transferred to address_textures
                    break;
                }
            }
            if (need_reval) {
                const uint64_t rl = std::min(cand->guest_bytes, self->ctx->gpu_memory().bytes_to_range_end(va));
                const bool live_now =
                    (rl >= cand->guest_bytes) && (self->ctx->gpu_memory().filled_run(va, rl, {}) >= cand->guest_bytes);
                if (!live_now) {
                    aborted_unmapped = true;
                    break;
                }
                pre_unmap_seq = std::max(pre_unmap_seq, self->ctx->gpu_memory().unmap_seq());
                pre_remap_gen = seen_remap_gen;
                pre_applied_ep = seen_applied_ep;
                pre_recent_head = seen_recent_head;
            }
        }
        flush_slot70_evicted_cleanup(self, evict_cleanup);
        if (published_exclusive_tex) {
            note_address_texture(published_exclusive_tex, va_cls.arena_alias, pre_arena_token);
            published_exclusive_tex->release();
        }
        if (cand)
            cand->release();
        if (!ready_release.empty())
            self->ctx->defer_image_release(std::move(ready_release));
        if (winner) {
            bool winner_still_resident = true;
            bool winner_retry_gen = false;
            if (winner_needs_live_check) {
                uint64_t cur_map_gen = 0;
                const bool live_now = self->ctx->gpu_memory().is_backing_mapped(va, effective_bytes, &cur_map_gen);
                const bool backing_changed = live_now && cur_map_gen != 0 && cur_map_gen != winner_expected_map_gen;
                if (backing_changed && winner->contents_from_guest.load(std::memory_order_acquire))
                    self->ctx->mark_stale(winner, Image::DetileCause::Redetile);
                std::lock_guard<std::mutex> lock(self->slot70_mutex);
                if (auto it = self->address_textures.find(key);
                    it != self->address_textures.end() && it->second == winner) {
                    if (live_now) {
                        if (winner->created_map_gen != winner_expected_map_gen &&
                            winner->created_map_gen != cur_map_gen) {
                            winner_retry_gen = true;
                        } else {
                            if (pre_unmap_seq > winner->created_unmap_seq)
                                stamp_new_unmap_seq(winner);
                            if (cur_map_gen != 0)
                                winner->created_map_gen = cur_map_gen;
                        }
                    } else {
                        clamp_pending_unmap_seq(winner);
                    }
                } else {
                    winner_still_resident = false;
                }
            }
            if (!winner_still_resident || winner_retry_gen) {
                winner->release();
                pre_unmap_seq = std::max(pre_unmap_seq, self->ctx->gpu_memory().unmap_seq());
                continue;
            }
            const ViewKey wk = srv_key(winner, *srv, rip);
            const uint32_t winner_index = image_index(self, winner, wk, false, rip);
            const bool committed = commit_slot70_descriptor(winner, winner_index);
            winner->release();
            if (!committed) {
                pre_unmap_seq = std::max(pre_unmap_seq, self->ctx->gpu_memory().unmap_seq());
                continue;
            }
            published = true;
            break;
        }
        if (aborted_unmapped) {
            write_hw(self, dest, HwDescriptorSlot{});
            if (track_buffer_slots(self))
                self->ctx->clear_buffer_slot(dest);
            if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
                self->ctx->bindless_note_slot_overwrite(dest);
            return;
        }
        break;
    }

    if (!published) {
        write_hw(self, dest, HwDescriptorSlot{});
        if (track_buffer_slots(self))
            self->ctx->clear_buffer_slot(dest);
        if (__builtin_expect(self->ctx->bindless_check_enabled(), 0))
            self->ctx->bindless_note_slot_overwrite(dest);
        return;
    }

    if (track_buffer_slots(self))
        self->ctx->clear_buffer_slot(dest);
}

// Slot 61 (0x1412b9818): the console sampler description (0x6c bytes, 0x1412b96b0), encoded as the console's S#
// with our sampler index in word 3 bits 11:0 (one host sampler per distinct state, from index 1; index 0 is never a
// real sampler).
GFX_MS_ABI void device_create_sampler_61(XsDevice* self, const D3D12XboxSamplerDesc* desc, uint64_t dest, uint32_t) {
    const uint64_t rip = CALLER;
    DecodedSamplerState st;
    decode_xbox_sampler_61(*desc, st, rip);
    note_title_sampler_bias(st); // the title's own bias, counted (texture_lod_bias.h)
    const HwSamplerDescriptor unindexed = encode_xbox_sampler_61(*desc, 0, nullptr, rip);
    const uint32_t index = install_sampler(self, unindexed, st, rip);
    write_hw_sampler(self, dest, encode_xbox_sampler_61(*desc, index, nullptr, rip));
}

template GFX_MS_ABI void device_create_view_at_address<false>(XsDevice* self, const D3D12ResourceDesc* xg,
                                                              const D3D12XboxAddressViewDesc* ext, uint64_t dest);
template GFX_MS_ABI void device_create_view_at_address<true>(XsDevice* self, const D3D12ResourceDesc* xg,
                                                             const D3D12XboxAddressViewDesc* ext, uint64_t dest);

} // namespace xs_detail

} // namespace host::gfx
