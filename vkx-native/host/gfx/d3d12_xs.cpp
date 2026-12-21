#include <thread>
#include "diag/diag.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/pipeline_capture.h"

#include "gfx/root_args.h"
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
#include "gfx/memory/unmap_ranges.h"
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/xg_layout.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"

#include "gfx/d3d12_xs_objects.h"

namespace host::gfx {

using namespace xs_detail;

namespace {

// ---------------------------------------------------------------- runtime state
std::mutex g_mutex;
GfxRuntimeConfig g_config{};
std::unique_ptr<VkDeviceContext> g_ctx;
std::unique_ptr<FramePacingPolicy> g_pacing;
CallerDescriber g_describer;
std::atomic<bool> g_started{false};
std::mutex g_com_devices_mutex;
std::vector<XsDevice*> g_live_com_devices;
std::atomic<void*> g_com_device{nullptr};

std::atomic<ReturnResolver> g_return_resolver{nullptr};

} // namespace

namespace xs_detail {

// ---------------------------------------------------------------- DXGI (display modes, q29)
GFX_MS_ABI int32_t dxgi_output_get_display_mode_list(XsDxgi* self, uint32_t, uint32_t, uint32_t* inout_count,
                                                     DxgiModeDesc* out) {
    if (!inout_count)
        return kE_POINTER;
    const auto modes = self->dev->pacing->display_modes();
    if (!out) {
        *inout_count = uint32_t(modes.size());
        return kS_OK;
    }
    const uint32_t cap = *inout_count;
    const uint32_t n = std::min<uint32_t>(cap, uint32_t(modes.size()));
    std::copy_n(modes.begin(), n, out);
    *inout_count = n;
    return cap < modes.size() ? kDXGI_ERROR_MORE_DATA : kS_OK;
}
GFX_MS_ABI uint32_t dxgi_release(XsDxgi* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        release_com(self->dev);
        delete self;
    }
    return r;
}
XsDxgi* make_dxgi(XsDevice* dev, void* const* vt) {
    auto* o = new XsDxgi();
    o->vtable = vt;
    o->dev = dev;
    add_ref_com(dev);
    return o;
}
GFX_MS_ABI int32_t dxgi_adapter_enum_outputs(XsDxgi* self, uint32_t index, void** out) {
    if (!out)
        return kE_POINTER;
    if (index != 0) {
        *out = nullptr;
        return kDxgiErrorNotFound;
    }
    *out = make_dxgi(self->dev, dxgi_output_vtable().data());
    return kS_OK;
}
GFX_MS_ABI int32_t dxgi_device_get_adapter(XsDxgi* self, void** out) {
    if (!out)
        return kE_POINTER;
    *out = make_dxgi(self->dev, dxgi_adapter_vtable().data());
    return kS_OK;
}
const std::array<void*, 32>& dxgi_output_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDxgiOutput, 32>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsDxgi>);
        t[2] = reinterpret_cast<void*>(&dxgi_release);
        t[8] = reinterpret_cast<void*>(&dxgi_output_get_display_mode_list);  // PC GetDisplayModeList
        t[21] = reinterpret_cast<void*>(&dxgi_output_get_display_mode_list); // console, 0x142481cd5 chain
        return t;
    }();
    return vt;
}
const std::array<void*, 16>& dxgi_adapter_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDxgiAdapter, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsDxgi>);
        t[2] = reinterpret_cast<void*>(&dxgi_release);
        t[7] = reinterpret_cast<void*>(&dxgi_adapter_enum_outputs);
        return t;
    }();
    return vt;
}
const std::array<void*, 16>& dxgi_device_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDxgiDev, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsDxgi>);
        t[2] = reinterpret_cast<void*>(&dxgi_release);
        t[7] = reinterpret_cast<void*>(&dxgi_device_get_adapter);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- fence (q34)
GFX_MS_ABI uint32_t fence_release(XsFence* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        ctx_of(self->dev).unregister_fence(self->state);
        host::mem::host_XMemFree(self->word, kAttrFenceWord);
        delete self;
    }
    return r;
}
GFX_MS_ABI uint64_t fence_get_completed_value(XsFence* self) {
    return self->word->load(std::memory_order_acquire);
}
// Slot 9: a null event blocks until the value is reached (D3D12); a real event is signalled on completion by the
// completion thread, through the Windows core's SetEvent.
GFX_MS_ABI int32_t fence_set_event_on_completion(XsFence* self, uint64_t value, void* event) {
    const GuestThread::CallScope in_call("Fence#9 SetEventOnCompletion");
    VkDeviceContext& ctx = ctx_of(self->dev);
    if (!event)
        return ctx.wait_fence(self->word, value) ? kS_OK : static_cast<int32_t>(0x887A0005u);
    MsSetEvent set_event = g_config.set_event;
    if (!set_event)
        stopf(CALLER, "ID3D12Fence::SetEventOnCompletion with an event, but the host gave no SetEvent");
    ctx.when_fence_reaches(self->word, value, [set_event, event] { set_event(event); });
    return kS_OK;
}
GFX_MS_ABI int32_t fence_signal(XsFence* self, uint64_t value) {
    ctx_of(self->dev).signal_fence_cpu(self->word, value);
    return kS_OK;
}
// Slot 12 (0x144fb0aec): the address of the completion word the game then polls with MONITORX/MWAITX.
GFX_MS_ABI const FenceWord* fence_completion_address(XsFence* self) {
    return self->word;
}
const std::array<void*, 16>& fence_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameFence, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsFence>);
        t[2] = reinterpret_cast<void*>(&fence_release);
        t[8] = reinterpret_cast<void*>(&fence_get_completed_value);
        t[9] = reinterpret_cast<void*>(&fence_set_event_on_completion);
        t[10] = reinterpret_cast<void*>(&fence_signal);
        t[12] = reinterpret_cast<void*>(&fence_completion_address);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- root signature, pipeline, query heap, signature
GFX_MS_ABI uint32_t root_release(XsRootSignature* self) {
    return release_delete(self);
}
const std::array<void*, 16>& root_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameRootSig, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsRootSignature>);
        t[2] = reinterpret_cast<void*>(&root_release);
        t[6] = reinterpret_cast<void*>(&set_name<XsRootSignature>); // XboxBvhBuilder.dll+0xc3a3
        return t;
    }();
    return vt;
}
GFX_MS_ABI uint32_t query_release(XsQueryHeap* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        self->pool->release();
        delete self;
    }
    return r;
}
const std::array<void*, 16>& query_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameQueryHeap, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsQueryHeap>);
        t[2] = reinterpret_cast<void*>(&query_release);
        return t;
    }();
    return vt;
}
GFX_MS_ABI uint32_t cmdsig_release(XsCommandSignature* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        if (self->root)
            release_com(self->root);
        delete self;
    }
    return r;
}
const std::array<void*, 16>& cmdsig_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameCmdSig, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsCommandSignature>);
        t[2] = reinterpret_cast<void*>(&cmdsig_release);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- allocator
GFX_MS_ABI int32_t allocator_reset(XsCommandAllocator*) {
    return kS_OK; // the lists keep their own streams; nothing to reclaim here
}
// Slot 9 (0x1401884fe): (allocator, callback 0x14555df10, context)
GFX_MS_ABI void allocator_set_callback(XsCommandAllocator* self, void* cb, void* ctx) {
    self->callback = cb;
    self->callback_ctx = ctx;
}
const std::array<void*, 16>& allocator_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameAllocator, 16>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsCommandAllocator>);
        t[2] = reinterpret_cast<void*>(&release_delete<XsCommandAllocator>);
        t[8] = reinterpret_cast<void*>(&allocator_reset);
        t[9] = reinterpret_cast<void*>(&allocator_set_callback);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- device: objects
GFX_MS_ABI int32_t device_query_interface(XsDevice* self, const Guid* riid, void** out) {
    if (!riid || !out)
        return kE_POINTER;
    if (*riid == kIID_IDXGIDevice) {
        *out = make_dxgi(self, dxgi_device_vtable().data());
        return kS_OK;
    }
    if (*riid == kIID_IUnknown || *riid == kIID_ID3D12Device || *riid == kIID_ID3D12Device11) {
        add_ref(self);
        *out = self;
        return kS_OK;
    }
    *out = nullptr;
    return kE_NOINTERFACE;
}
GFX_MS_ABI uint32_t device_release(XsDevice* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        {
            std::lock_guard<std::mutex> lock(g_com_devices_mutex);
            std::erase(g_live_com_devices, self);
            g_com_device.store(g_live_com_devices.empty() ? nullptr : g_live_com_devices.back(),
                               std::memory_order_release);
        }
        stop_compute_prewarm(self);
        self->ctx->wait_idle();
        if (self->vk_cache)
            save_pipeline_cache(self);    // the cache is the device context's: it outlives this object
        for (auto& [h, e] : self->psos) { // the store owns its pipelines
            if (e->pipeline)
                vkDestroyPipeline(self->ctx->device(), e->pipeline, nullptr);
            if (e->heap_trace && e->heap_trace->pipeline)
                vkDestroyPipeline(self->ctx->device(), e->heap_trace->pipeline, nullptr);
            if (const VkPipeline rr_pipe =
                    e->dlss_rr_bypass_pipeline.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel))
                vkDestroyPipeline(self->ctx->device(), rr_pipe, nullptr);
        }
        destroy_gpl_cache(self); // GPL libraries outlive all fast-linked pipelines created from them
        close_sampler_file(self);
        self->ctx->gpu_memory().set_budget_trim_listener({});
        self->ctx->remove_batch_unmap_hook(self->unmap_hook);
        self->ctx->remove_map_tiles_unmap_applied_hook(self->map_tiles_applied_hook);
        self->ctx->bindless_set_teardown(true);
        {
            std::lock_guard<std::mutex> lock(self->slot70_mutex);
            for (auto& [k, img] : self->address_textures) {
                if (__builtin_expect(placed_census_enabled(), 0))
                    self->ctx->placed_census().on_slot70_key_removed(*img, k, 0);
                img->release();
            }
            self->address_textures.clear();
            self->address_textures_by_va.clear();
            self->slot70_intervals.clear();
            self->slot70_pending_by_seq.clear();
            {
                std::unique_lock<std::shared_mutex> plk(self->slot70_pending_mutex);
                self->slot70_pending_intervals.clear();
                self->refresh_slot70_pending_bounds_locked();
            }
            self->slot70_pending_by_remap.clear();
            self->slot70_pending_unmap_count.store(0, std::memory_order_release);
            for (auto& [epoch, img] : self->retired_address_textures) {
                if (__builtin_expect(placed_census_enabled(), 0))
                    self->ctx->placed_census().on_slot70_epoch_retire_exit(*img);
                img->release();
            }
            self->retired_address_textures.clear();
            self->slot70_retired_count.store(0, std::memory_order_relaxed);
        }
        self->ctx->bindless_set_teardown(false);
        if (const uint64_t def = self->lazy_placed_deferred.load(std::memory_order_relaxed); def != 0) {
            const uint64_t mat = self->lazy_placed_materialized.load(std::memory_order_relaxed);
            const uint64_t rel = self->lazy_placed_released_unmaterialized.load(std::memory_order_relaxed);
            logf("[gfx] lazy_placed: deferred=%llu materialized=%llu released_unmaterialized=%llu "
                 "still_unmaterialized=%llu\n",
                 static_cast<unsigned long long>(def), static_cast<unsigned long long>(mat),
                 static_cast<unsigned long long>(rel),
                 static_cast<unsigned long long>(def > mat + rel ? def - mat - rel : 0ull));
        }
        if (const std::string bsum = self->ctx->format_enhanced_barrier_summary_lockfree(); !bsum.empty())
            logf("[gfx] %s\n", bsum.c_str());
        delete self;
    }
    return r;
}
GFX_MS_ABI int32_t device_create_queue(XsDevice* self, const D3D12CommandQueueDesc* desc, const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    auto* q = new XsCommandQueue();
    q->vtable = queue_vtable().data();
    q->dev = self;
    q->desc = *desc;
    q->lane = (desc->type == 2) ? (1u + (self->next_compute_lane.fetch_add(1, std::memory_order_relaxed) % 4u)) : 0u;
    *out = q;
    return kS_OK;
}
GFX_MS_ABI int32_t device_create_allocator(XsDevice* self, uint32_t type, const Guid*, void** out) {
    if (!out)
        return kE_POINTER;
    auto* a = new XsCommandAllocator();
    a->vtable = allocator_vtable().data();
    a->dev = self;
    a->type = type;
    *out = a;
    return kS_OK;
}
// Slot 15: 32 for types 0, 2 and 3, 16 for samplers (type 1); type 4 (SAMPLER_UNBOUNDED) answers 0, which startup
// discards (q23).
GFX_MS_ABI uint32_t device_descriptor_increment(XsDevice*, uint32_t type) {
    if (type <= 3)
        return descriptor_stride_bytes(type);
    if (type == 4)
        return 0;
    stopf(CALLER, "GetDescriptorHandleIncrementSize(%u)", type);
}
uint64_t alloc_synthetic_heap_gpu_va(XsDevice* dev, uint64_t bytes, uint64_t& out_alloc_bytes) {
    constexpr uint64_t kAlign = XsDevice::kSyntheticHeapGpuAlign;
    constexpr uint64_t kWindow = XsDevice::kSyntheticHeapGpuEnd - XsDevice::kSyntheticHeapGpuStart;
    if (bytes > UINT64_MAX - (kAlign - 1ull))
        stopf(0, "synthetic descriptor heap size overflow (%llu bytes)", static_cast<unsigned long long>(bytes));
    const uint64_t aligned = bytes ? ((bytes + kAlign - 1ull) & ~(kAlign - 1ull)) : kAlign;
    if (aligned > kWindow)
        stopf(0, "shader-visible descriptor heap (%llu bytes) exceeds synthetic <4 GiB handle window (%llu bytes)",
              static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(kWindow));
    std::lock_guard<std::mutex> lock(dev->synthetic_heap_gpu_mutex);
    for (auto it = dev->synthetic_heap_gpu_free.begin(); it != dev->synthetic_heap_gpu_free.end(); ++it) {
        if (it->bytes >= aligned) {
            const uint64_t base = it->base;
            if (it->bytes == aligned) {
                dev->synthetic_heap_gpu_free.erase(it);
            } else {
                it->base += aligned;
                it->bytes -= aligned;
            }
            out_alloc_bytes = aligned;
            return base;
        }
    }
    if (aligned > XsDevice::kSyntheticHeapGpuEnd - dev->synthetic_heap_gpu_next)
        stopf(0,
              "synthetic <4 GiB descriptor-heap GPU handle window [0x%llx, 0x%llx) exhausted for %llu bytes "
              "(next=0x%llx)",
              static_cast<unsigned long long>(XsDevice::kSyntheticHeapGpuStart),
              static_cast<unsigned long long>(XsDevice::kSyntheticHeapGpuEnd), static_cast<unsigned long long>(bytes),
              static_cast<unsigned long long>(dev->synthetic_heap_gpu_next));
    const uint64_t base = dev->synthetic_heap_gpu_next;
    dev->synthetic_heap_gpu_next += aligned;
    out_alloc_bytes = aligned;
    return base;
}

void free_synthetic_heap_gpu_va(XsDevice* dev, uint64_t base, uint64_t alloc_bytes) noexcept {
    if (!dev || !alloc_bytes)
        return;
    std::lock_guard<std::mutex> lock(dev->synthetic_heap_gpu_mutex);
    auto& free_list = dev->synthetic_heap_gpu_free;
    auto it = std::lower_bound(free_list.begin(), free_list.end(), base,
                               [](const XsDevice::SyntheticHeapGpuRange& r, uint64_t b) { return r.base < b; });
    it = free_list.insert(it, XsDevice::SyntheticHeapGpuRange{base, alloc_bytes});
    if (it != free_list.begin()) {
        auto prev = std::prev(it);
        if (prev->base + prev->bytes == it->base) {
            prev->bytes += it->bytes;
            it = free_list.erase(it);
            it = prev;
        }
    }
    auto next = std::next(it);
    if (next != free_list.end() && it->base + it->bytes == next->base) {
        it->bytes += next->bytes;
        free_list.erase(next);
    }
    if (!free_list.empty() && free_list.back().base + free_list.back().bytes == dev->synthetic_heap_gpu_next) {
        dev->synthetic_heap_gpu_next = free_list.back().base;
        free_list.pop_back();
    }
}

// Slot 14 (q18): NumDescriptors * stride. Shader-visible heaps call XMemAlloc(allocator 0x80, type 4) on the calling
// thread with a thread-scoped default-allocator override: the game's thread-scoped hook (gfxDescriptorHeap_AllocHook
// at 0x145eb2730) still runs first and hands back Range A for the main Ranges A..C heap (or preserves any hook failure
// / custom pointer), while any unhooked fallback to XMemAllocDefault routes directly to HostHeap (coherent WB SysMem,
// 256-byte BDA aligned & 64-byte CPU aligned, touching zero XMem budget and needing zero mirror/double-write).
// Non-shader-visible heaps (RTV, DSV, CPU staging) stay in CPU-only XMem (Row::NotGpu).
GFX_MS_ABI int32_t device_create_descriptor_heap(XsDevice* self, const D3D12DescriptorHeapDesc* desc, const Guid*,
                                                 void** out) {
    if (!desc || !out)
        return kE_POINTER;
    if (desc->type > 3)
        stopf(CALLER, "CreateDescriptorHeap of type %u", desc->type);
    const uint64_t bytes = uint64_t(desc->num_descriptors) * descriptor_stride_bytes(desc->type);
    void* p = nullptr;
    bool from_host_heap = false;
    if (desc->flags & 1u) {
        struct HostHeapFallback {
            VkDeviceContext* ctx;
            std::vector<void*> allocs;
        } hh{self->ctx, {}};
        auto fallback = [](void* raw, uint64_t sz, uint64_t) -> void* {
            auto* state = static_cast<HostHeapFallback*>(raw);
            if (sz == 0)
                return nullptr;
            const uint64_t alloc_bytes = std::max<uint64_t>(sz, 256);
            void* ptr = state->ctx->gpu_memory().host_heap_alloc(alloc_bytes, /*align=*/64, /*device_align=*/256);
            if (ptr) {
                std::memset(ptr, 0, alloc_bytes);
                state->allocs.push_back(ptr);
            }
            return ptr;
        };
        auto free_fallback = [](void* raw, void* ptr, uint64_t) -> bool {
            auto* state = static_cast<HostHeapFallback*>(raw);
            auto it = std::find(state->allocs.begin(), state->allocs.end(), ptr);
            if (it == state->allocs.end())
                return false;
            state->allocs.erase(it);
            state->ctx->gpu_memory().host_heap_free(ptr);
            return true;
        };
        {
            host::mem::ScopedDefaultAllocOverride scope(kAttrDescriptorHeap, fallback, &hh, free_fallback);
            p = host::mem::host_XMemAlloc(bytes, kAttrDescriptorHeap);
        }
        for (void* alloc : hh.allocs) {
            if (alloc == p)
                from_host_heap = true;
            else
                self->ctx->gpu_memory().host_heap_free(alloc);
        }
    } else {
        p = host::mem::host_XMemAlloc(bytes, memory::kAttrCpuDescriptorHeap);
    }
    if (!p) {
        DIAG(gpu_resource_failed, "type=descriptor_heap bytes=%" PRIu64, bytes);
        return kE_OUTOFMEMORY;
    }
    auto* h = new XsDescriptorHeap();
    h->vtable = heap_vtable().data();
    h->dev = self;
    h->desc = *desc;
    h->bytes = bytes;
    h->cpu_start = reinterpret_cast<uint64_t>(p);
    h->from_host_heap = from_host_heap;
    if (desc->flags & 1u) {
        // Shader-visible: the GPU reads the table where the CPU wrote it (shared row, no copy). Inline root-table
        // packets truncate GPU descriptor handles to 32 bits (0x140032286 / 0x14248c44e / 0x14248c80e), while
        // gfxDescriptorHeap_Create (0x141cf3280) stores wrapping `gpu_start - cpu_start` (0x1475e73b0) and adds it to
        // every CPU table pointer. Heaps below 4 GiB keep gpu_start == cpu_start; heaps at/above 4 GiB (e.g. 48-bit
        // Direct Live ReBAR FrameArena or HostHeap) receive a decoupled < 4 GiB synthetic gpu_start.
        const memory::Classification c = self->ctx->gpu_memory().classification_of(h->cpu_start);
        if (c.row == memory::Row::NotGpu || c.row == memory::Row::FrameSource)
            stopf(CALLER, "a shader-visible descriptor heap at 0x%llx is not GPU-visible memory (%s)",
                  static_cast<unsigned long long>(h->cpu_start), c.pool);
        if (h->cpu_start < (1ull << 32) && bytes <= (1ull << 32) - h->cpu_start) {
            h->gpu_start = h->cpu_start;
        } else {
            h->gpu_start = alloc_synthetic_heap_gpu_va(self, bytes, h->synthetic_gpu_bytes);
        }
        // The first heap spans ranges A, B and C (q18: floor((A+B+C)/stride) descriptors at A's base), which the
        // memory component keeps as three ranges: as a resource over its whole extent it gets one import that
        // reaches all of it (a spanning resource, like slot 133's buffer over C to E). HostHeap-backed heaps are
        // already registered directly in AddressDirectory.
        if (c.row == memory::Row::Shared && !h->from_host_heap) {
            self->ctx->gpu_memory().resource_created(h->cpu_start, bytes, memory::kGpuReadOnly,
                                                     reinterpret_cast<uint64_t>(h));
            h->registered = true;
        }
        if (desc->type == 0)
            self->ctx->bindless_register_heap(h->cpu_start, bytes);
    }
    *out = h;
    return kS_OK;
}

// Slot 16: CreateRootSignature(node, blob, size, riid, out). The blob is a DXBC container (PRIV and/or RTS0, from
// the game's programs or our serializer); host layouts are shared by the game's own key flags | id << 16 (q38).
GFX_MS_ABI int32_t device_create_root_signature(XsDevice* self, uint32_t, const void* blob, uint64_t size, const Guid*,
                                                void** out) {
    if (!blob || !size || !out)
        return kE_INVALIDARG;
    auto entry = std::make_shared<RootEntry>();
    if (!decode_root_signature_blob(blob, size_t(size), entry->layout))
        stopf(CALLER, "CreateRootSignature: the decoder cannot read this %llu-byte blob",
              static_cast<unsigned long long>(size));
    if (entry->layout.has_console_cache_key) {
        entry->key = entry->layout.console_cache_key;
        std::lock_guard<std::mutex> lock(self->root_mutex);
        auto [it, fresh] = self->roots.emplace(entry->key, entry);
        if (!fresh)
            entry = it->second; // the first signature under a key serves every later one, as on the console
    } else {
        // Non-console RTS0 signatures (e.g. XboxBvhBuilder.dll's root signatures with root UAVs or >5 params)
        // cannot be represented losslessly by compute_console_layout_id() and must never alias in self->roots.
        entry->key = (entry->layout.flags & 0xFFFFu) | (uint32_t(compute_console_layout_id(entry->layout)) << 16);
    }
    auto* rs = new XsRootSignature();
    rs->vtable = root_vtable().data();
    rs->dev = self;
    rs->blob.assign(static_cast<const uint8_t*>(blob), static_cast<const uint8_t*>(blob) + size);
    rs->blob_hash = hash_root_signature_blob(rs->blob.data(), rs->blob.size());
    rs->entry = std::move(entry);
    *out = rs;
    return kS_OK;
}

GFX_MS_ABI int32_t device_create_fence(XsDevice* self, uint64_t initial, uint32_t, const Guid*, void** out) {
    if (!out)
        return kE_POINTER;
    void* p = host::mem::host_XMemAlloc(64, kAttrFenceWord);
    if (!p) {
        DIAG(gpu_resource_failed, "type=fence bytes=%u", 64u);
        return kE_OUTOFMEMORY;
    }
    auto* f = new XsFence();
    f->vtable = fence_vtable().data();
    f->dev = self;
    f->word = new (p) FenceWord(initial);
    f->state = std::make_shared<FenceState>(FenceState{f->word});
    self->ctx->register_fence(f->state);
    *out = f;
    return kS_OK;
}
// Slot 39 (0x142481b2b)
GFX_MS_ABI int32_t device_create_query_heap(XsDevice* self, const D3D12QueryHeapDesc* desc, const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    QueryPool* qp = self->ctx->create_query_pool(desc->type, desc->count);
    if (!qp)
        stopf(CALLER, "CreateQueryHeap of type %u", desc->type);
    auto* q = new XsQueryHeap();
    q->vtable = query_vtable().data();
    q->dev = self;
    q->pool = qp;
    *out = q;
    return kS_OK;
}
// Slot 41 (0x14247954e): the descriptions and argument records live on the game's stack, so they are copied now.
GFX_MS_ABI int32_t device_create_command_signature(XsDevice* self, const D3D12CommandSignatureDesc* desc, void* root,
                                                   const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    auto* s = new XsCommandSignature();
    s->vtable = cmdsig_vtable().data();
    s->dev = self;
    s->byte_stride = desc->byte_stride;
    const auto* args = static_cast<const IndirectArgument*>(desc->argument_descs);
    s->args.assign(args, args + desc->num_argument_descs);
    // D3D12's types 0-11, and the console's 0x69: the third of the five set-up signatures (q21 row 12, 0x14247954e..
    // 0x142479646; stride 12, one argument, built at 0x1424794da), accepted and owned here and refused at execution
    // until its operands are decoded.
    for (const IndirectArgument& a : s->args)
        if (a.type > 11 && a.type != kConsoleIndirectArgument69)
            stopf(CALLER, "indirect argument type %u", a.type);
    if (root) {
        add_ref_com(root);
        s->root = root;
    }
    *out = s;
    return kS_OK;
}
// Slot 73 (0x1417f6c68 pools; as run 581 lists at set-up): no Vulkan objects until a Close with commands.
GFX_MS_ABI int32_t device_create_command_list(XsDevice* self, const D3D12XboxCommandListDesc* desc,
                                              XsCommandAllocator* alloc, void* pso, const Guid*, void** out) {
    if (!desc || !out)
        return kE_POINTER;
    auto* l = new XsCommandList();
    l->vtable = list_vtable().data();
    l->dev = self;
    add_ref_com(self);
    l->alloc = alloc;
    l->type = desc->type;
    l->flags = desc->flags;
    const uint32_t sidx = self->slot70_inline_next.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(sidx < XsDevice::kSlot70InlineSlots, 1)) {
        l->slot70_slot = sidx;
        self->slot70_inline_epochs[sidx].epoch.store(self->slot70_epoch.load(std::memory_order_seq_cst),
                                                     std::memory_order_seq_cst);
    } else {
        register_overflow_list_epoch(self, l);
    }
    if (pso)
        list_set_initial_pso(l, pso);
    *out = l;
    return kS_OK;
}
// Slot 74 (0x141e6c2bb): register the page pool (va, pages, &out)
GFX_MS_ABI int32_t device_register_page_pool(XsDevice*, void* va, uint64_t pages, uint64_t* out) {
    if (out)
        *out = reinterpret_cast<uint64_t>(va);
    (void)pages;
    return kS_OK;
}

// ---------------------------------------------------------------- device: pacing (q27, q29)
GFX_MS_ABI int32_t device_set_frame_interval(XsDevice* self, void*, uint32_t period, uint32_t count, uint32_t flags) {
    return self->pacing->set_frame_interval(period, count, flags);
}
GFX_MS_ABI int32_t device_schedule_frame_event(XsDevice* self, uint32_t type, uint32_t offset, void*, uint32_t flags) {
    return self->pacing->schedule_frame_event(type, offset, flags);
}
namespace {
// DIAGNOSTIC (perf-frametime): GFX_INJECT_STALL=<s>:<ms>[,<s>:<ms>...] blocks the game thread once at simulation
// origin when the run clock passes <s>, reproducing a recorded hitch (benchmark walk replay only).
struct InjectedStall {
    double at_s;
    uint32_t ms;
};
std::vector<InjectedStall> parse_injected_stalls() {
    std::vector<InjectedStall> out;
    if (const char* v = std::getenv("GFX_INJECT_STALL")) {
        std::string text(v);
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t end = std::min(text.find(',', pos), text.size());
            double at = 0;
            unsigned ms = 0;
            if (std::sscanf(text.substr(pos, end - pos).c_str(), "%lf:%u", &at, &ms) == 2 && at > 0 && ms > 0 &&
                ms <= 5000)
                out.push_back({at, ms});
            pos = end + 1;
        }
    }
    return out;
}
} // namespace
void diag_maybe_inject_stall() {
    static const std::vector<InjectedStall> stalls = parse_injected_stalls();
    static std::mutex mu;
    std::unique_lock<std::mutex> lk(mu);
    static size_t next = 0;
    if (next >= stalls.size())
        return;
    const double now_s = double(diag::now_us()) * 1e-6;
    if (now_s < stalls[next].at_s)
        return;
    const uint32_t ms = stalls[next].ms;
    std::fprintf(stderr, "[gfx] injected stall %u ms at %.3f s\n", ms, now_s);
    ++next;
    lk.unlock();
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

GFX_MS_ABI int32_t device_wait_frame_event(XsDevice* self, uint32_t type, uint32_t timeout, void*, uint32_t flags,
                                           uint64_t* token) {
    if (type == 0)
        diag_maybe_inject_stall(); // DIAGNOSTIC (perf-frametime)
    // Frame-rate cap pacing lives at simulation origin (phase 0x0b or blocking WaitFrameEventX(0)) whether Reflex is
    // on or off. When Reflex is active without phase 0x0b, vkLatencySleepNV handles the wait; when phase 0x0b already
    // owns sim-origin pacing, issue the token without double-sleeping; otherwise wait_frame_event(0) sleeps on the
    // host cadence grid and records the sim-origin pace so gfx_present never sleeps for the cap.
    if (type == 0 && timeout != 0 && (flags & 2u) == 0 && self->ctx) {
        if (self->ctx->low_latency().active() && !self->ctx->low_latency().game_markers_active()) {
            const bool fg_active = self->pacing->fg_multi_frame_count() > 0u;
            const uint32_t interval_us = fg_active ? 0u : self->pacing->sim_origin_interval_us();
            const uint64_t ll_id = self->ctx->low_latency().on_frame_origin(interval_us);
            if (fg_active) {
                // VK_NV_low_latency2's minimumIntervalUs gates consecutive vkQueuePresentKHR calls, which multiplies
                // across DLSS FG/MFG out-of-band presents. Keep Reflex sleep with minimumIntervalUs=0 for GPU queue
                // low latency and enforce the real-frame cap on the host pacing clock instead.
                self->pacing->pace_sim_origin(~0ull);
            } else if (ll_id != 0) {
                self->pacing->note_sim_origin_paced(~0ull);
            }
            return self->pacing->wait_frame_event(type, 0u, flags, token);
        }
        if (self->ctx->low_latency().game_markers_active() || self->pacing->sim_origin_active()) {
            return self->pacing->wait_frame_event(type, 0u, flags, token);
        }
    }
    return self->pacing->wait_frame_event(type, timeout, flags, token);
}
GFX_MS_ABI int32_t device_frame_statistics(XsDevice* self, uint64_t token, uint32_t mask, uint32_t* count,
                                           D3D12XboxFrameStatisticsEntry* entries) {
    return self->pacing->get_frame_statistics(token, mask, count, entries);
}

// ---------------------------------------------------------------- device: console diagnostics (q23)
GFX_MS_ABI int32_t device_option_49(XsDevice*, uint32_t, uint32_t) {
    return kS_OK;
}
GFX_MS_ABI int32_t device_diag_callbacks_50(XsDevice*, void*, void*, void*) {
    return kS_OK;
}
GFX_MS_ABI int32_t device_diag_payload_119(XsDevice*, const void*, uint64_t, uint64_t) {
    return kS_OK;
}
GFX_MS_ABI int32_t device_diag_finalize_132(XsDevice*, uint32_t) {
    return kS_OK;
}

const std::array<void*, 192>& device_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDevice, 192>();
        t[0] = reinterpret_cast<void*>(&device_query_interface);
        t[1] = reinterpret_cast<void*>(&add_ref<XsDevice>);
        t[2] = reinterpret_cast<void*>(&device_release);
        t[8] = reinterpret_cast<void*>(&device_create_queue);
        t[9] = reinterpret_cast<void*>(&device_create_allocator);
        t[14] = reinterpret_cast<void*>(&device_create_descriptor_heap);
        t[15] = reinterpret_cast<void*>(&device_descriptor_increment);
        t[16] = reinterpret_cast<void*>(&device_create_root_signature);
        t[17] = reinterpret_cast<void*>(&device_create_cbv);
        t[18] = reinterpret_cast<void*>(&device_create_srv);
        t[19] = reinterpret_cast<void*>(&device_create_uav);
        t[20] = reinterpret_cast<void*>(&device_create_rtv);
        t[21] = reinterpret_cast<void*>(&device_create_dsv);
        t[24] = reinterpret_cast<void*>(&device_copy_descriptors);
        t[25] = reinterpret_cast<void*>(&device_allocation_info);
        t[26] = reinterpret_cast<void*>(&device_custom_heap_properties);
        t[27] = reinterpret_cast<void*>(&device_create_committed);
        t[36] = reinterpret_cast<void*>(&device_create_fence);
        t[39] = reinterpret_cast<void*>(&device_create_query_heap);
        t[41] = reinterpret_cast<void*>(&device_create_command_signature);
        t[48] = reinterpret_cast<void*>(&device_create_queue);
        t[49] = reinterpret_cast<void*>(&device_option_49);
        t[50] = reinterpret_cast<void*>(&device_diag_callbacks_50);
        t[55] = reinterpret_cast<void*>(&device_derive_pso_55);
        t[57] = reinterpret_cast<void*>(&device_rehydrate_pso_57);
        t[61] = reinterpret_cast<void*>(&device_create_sampler_61);
        t[62] = reinterpret_cast<void*>(&device_create_compute_pipeline);
        t[67] = reinterpret_cast<void*>(&device_deserialize_compute_67);
        t[70] = reinterpret_cast<void*>(&device_create_view_at_address<false>);
        t[71] = reinterpret_cast<void*>(&device_create_view_at_address<true>);
        t[73] = reinterpret_cast<void*>(&device_create_command_list);
        t[74] = reinterpret_cast<void*>(&device_register_page_pool);
        t[78] = reinterpret_cast<void*>(&device_set_frame_interval);
        t[79] = reinterpret_cast<void*>(&device_schedule_frame_event);
        t[80] = reinterpret_cast<void*>(&device_wait_frame_event);
        t[81] = reinterpret_cast<void*>(&device_frame_statistics);
        t[86] = reinterpret_cast<void*>(&device_create_pipeline_state);
        t[101] = reinterpret_cast<void*>(&device_create_state_object_101);
        t[108] = reinterpret_cast<void*>(&device_allocation_info_108);
        t[119] = reinterpret_cast<void*>(&device_diag_payload_119);
        t[127] = reinterpret_cast<void*>(&device_create_committed_127);
        t[132] = reinterpret_cast<void*>(&device_diag_finalize_132);
        t[133] = reinterpret_cast<void*>(&device_create_placed_133);
        return t;
    }();
    return vt;
}

} // namespace xs_detail

uint32_t address_texture_first_mip_for_test(void* com_device, uint64_t va) {
    auto* dev = static_cast<XsDevice*>(com_device);
    std::lock_guard<std::mutex> lock(dev->slot70_mutex);
    const auto it = dev->address_textures_by_va.find(va);
    return it == dev->address_textures_by_va.end() ? UINT32_MAX : it->second.second->first_mip;
}

uint64_t list_address_view_pin_for_test(void* list) {
    return static_cast<XsCommandList*>(list)->slot70_pin().load(std::memory_order_seq_cst);
}

bool native_rt_enabled() noexcept {
    const auto* dev = active_device();
    return dev && dev->supports_native_rt();
}

bool rt_off() noexcept {
    static const bool off = [] {
        const char* v = std::getenv("NATIV64_VKX_RT");
        const bool o = v && std::strcmp(v, "off") == 0;
        if (o)
            DIAG_ALWAYS(gpu_rt_off, "what=on builds=none sizes=256 scene=empty");
        return o;
    }();
    return off;
}

bool native_rt_effective(const VkBackendConfig&) noexcept {
    if (const auto* dev = active_device())
        return dev->supports_native_rt();
    return true;
}

uint64_t effective_translator_version(uint64_t base_version, bool native_rt, uint32_t xlat_ext_mask,
                                      uint8_t xlat_fast_math) noexcept {
    uint64_t v = base_version;
    auto mix = [&](uint64_t salt) {
        uint64_t z = v ^ salt;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        if (z == v)
            z ^= 1ull;
        v = z ? z : 1ull;
    };
    if (native_rt)
        mix(0x517cc1b727220a95ull);
    if (xlat_ext_mask)
        mix(0x5431455854000000ull | uint64_t(xlat_ext_mask));
    if (xlat_fast_math)
        mix(0x584c4154464d0000ull | uint64_t(xlat_fast_math));
    return v;
}

bool dlss_sr_active() noexcept {
    const auto* dev = active_device();
    return dev && dev->dlss_sr_active();
}

bool dlss_fg_active() noexcept {
    const auto* dev = active_device();
    return dev && dev->dlss_fg_active();
}

bool dlss_rr_active() noexcept {
    const auto* dev = active_device();
    return dev && dev->dlss_sr_active() && dev->dlss_rr_available() && dev->config().dlss_rr;
}

bool dlss_nr_active() noexcept {
    const auto* dev = active_device();
    return dev && dev->dlss_nr_active();
}

bool dlss_sr_query_optimal(uint32_t output_w, uint32_t output_h, uint32_t& out_render_w, uint32_t& out_render_h,
                           float& out_sharpness) {
    const auto* dev = active_device();
    if (!dev) {
        out_render_w = output_w;
        out_render_h = output_h;
        out_sharpness = 0.0f;
        return false;
    }
    return dev->dlss_sr_query_optimal(output_w, output_h, out_render_w, out_render_h, out_sharpness);
}

uint64_t dlss_sr_vram_bytes() noexcept {
    const auto* dev = active_device();
    return dev ? dev->dlss_sr_vram_bytes() : 0;
}

bool dlss_sr_create_context(const DlssContextCreateDesc& desc) {
    auto* dev = active_device();
    return dev && dev->dlss_sr_create_context(desc);
}

void dlss_sr_destroy_context(uint64_t ctx_id) {
    if (auto* dev = active_device())
        dev->dlss_sr_destroy_context(ctx_id);
}

void stopf(uint64_t rip, const char* fmt, ...) {
    char buf[640];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    stop_loudly(buf, rip);
}

void logf(const char* fmt, ...) {
    FILE* f = g_config.log;
    if (!f)
        return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fflush(f);
}

uint64_t fnv1a(const void* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ static_cast<const uint8_t*>(p)[i]) * 0x100000001b3ull;
    return h;
}

uint32_t release_com(void* obj) {
    auto* vt = *static_cast<void* const* const*>(obj);
    return reinterpret_cast<uint32_t(GFX_MS_ABI*)(void*)>(vt[2])(obj);
}

void add_ref_com(void* obj) {
    auto* vt = *static_cast<void* const* const*>(obj);
    reinterpret_cast<uint32_t(GFX_MS_ABI*)(void*)>(vt[1])(obj);
}

std::u16string copy_wide(const char16_t* s) {
    std::u16string out;
    if (s)
        for (size_t i = 0; s[i] && i < 4096; ++i)
            out.push_back(s[i]);
    return out;
}

std::string narrow(const std::u16string& w) {
    std::string s;
    for (char16_t c : w)
        s.push_back(c < 0x80 ? char(c) : '?');
    return s;
}

void set_return_resolver(ReturnResolver fn) {
    g_return_resolver.store(fn, std::memory_order_release);
}

uint64_t resolve_guest_return_rip(uint64_t live_return) noexcept {
    const ReturnResolver resolve = g_return_resolver.load(std::memory_order_acquire);
    return resolve ? resolve(live_return) : live_return;
}

uint32_t slot133_descriptor_access(uint64_t live_return, void* const* out) {
    if (!out)
        return 0;
    const uint64_t ret = resolve_guest_return_rip(live_return);
    if (ret != kSlot133TextureSiteReturn && ret != kSlot133TextureAltSiteReturn &&
        ret != kSlot133TextureLazySiteReturn && ret != kSlot133BufferSiteReturn)
        return 0; // no other caller has `out` inside the descriptor
    const uintptr_t flags_addr = reinterpret_cast<uintptr_t>(out) - 0x10u;
    uint8_t flags_lo = 0;
    std::memcpy(&flags_lo, reinterpret_cast<const void*>(flags_addr), sizeof(flags_lo));
    return memory::access_from_descriptor_field((flags_lo >> 3u) & 3u);
}

// ---------------------------------------------------------------- loud stops
static StopHook g_stop_hook;

void set_caller_describer(CallerDescriber fn) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_describer = std::move(fn);
}

void set_stop_hook(StopHook fn) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop_hook = std::move(fn);
}

[[noreturn]] static void graphics_stop(const char* type, const char* component, const char* why, const char* what,
                                       uint64_t rip) {
    std::string where;
    if (rip && g_describer)
        where = g_describer(rip);
    if (VkDeviceContext* ctx = active_device(); ctx && ctx->bindless_check_enabled())
        ctx->report_bindless_check_summary_once();
    char quoted[900];
    const char* qwhat = diag::quote(quoted, sizeof quoted, what);
    if (g_stop_hook) {
        if (component && why)
            DIAG_ALWAYS(gpu_stop, "kind=%s component=%s why=%s text=%s caller=%#" PRIx64 " %s", type, component, why,
                        qwhat, rip, where.c_str());
        else
            DIAG_ALWAYS(gpu_stop, "kind=%s text=%s caller=%#" PRIx64 " %s", type, qwhat, rip, where.c_str());
        g_stop_hook(what);
    }
    if (component && why)
        DIAG_STOP(gpu_stop, host::kUnimplementedExitCode, "kind=%s component=%s why=%s text=%s caller=%#" PRIx64 " %s",
                  type, component, why, qwhat, rip, where.c_str());
    DIAG_STOP(gpu_stop, host::kUnimplementedExitCode, "kind=%s text=%s caller=%#" PRIx64 " %s", type, qwhat, rip,
              where.c_str());
}

void stop_loudly(const char* what, uint64_t rip) {
    graphics_stop("graphics", nullptr, nullptr, what, rip);
}

void stop_loudly_reason(const char* component, const char* why, const char* what, uint64_t rip) {
    graphics_stop("graphics", component, why, what, rip);
}

void stop_unimplemented_slot(const char* iface, uint32_t slot, uint64_t rip) {
    char buf[192];
    std::snprintf(buf, sizeof buf, "UNIMPLEMENTED COM slot: %s slot %u (+0x%x)", iface, slot, slot * 8u);
    stop_loudly(buf, rip);
}

void stop_deferred_feature(const char* feature, const char* slice, uint64_t rip) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "DEFERRED (%s): %s", slice, feature);
    graphics_stop("deferred", nullptr, nullptr, buf, rip);
}

uint32_t root_key_of(const void* com_root_signature) {
    const auto* r = static_cast<const XsRootSignature*>(com_root_signature);
    return r && r->entry ? r->entry->key : 0;
}
bool command_signature_has_argument(const void* com_signature, uint32_t type) {
    const auto* s = static_cast<const XsCommandSignature*>(com_signature);
    if (!s)
        return false;
    for (const IndirectArgument& a : s->args)
        if (a.type == type)
            return true;
    return false;
}
bool command_signature_single_arg(const void* com_signature, uint32_t& out_type, uint32_t& out_stride) {
    const auto* s = static_cast<const XsCommandSignature*>(com_signature);
    if (!s || s->args.size() != 1)
        return false;
    out_type = s->args[0].type;
    out_stride = s->byte_stride;
    return true;
}
uint32_t command_signature_mesh_stride(const void* com_signature) {
    uint32_t type = 0, stride = 0;
    return command_signature_single_arg(com_signature, type, stride) && type == kIndirectArgumentDispatchMesh ? stride
                                                                                                              : 0;
}
const RootLayout* root_layout_of(const void* com_root_signature) {
    const auto* r = static_cast<const XsRootSignature*>(com_root_signature);
    return r && r->entry ? &r->entry->layout : nullptr;
}
HeapBinding heap_binding_of(VkDeviceContext& ctx, const void* com_heap, bool* sampler) {
    const auto* h = static_cast<const XsDescriptorHeap*>(com_heap);
    *sampler = h->desc.type == 1; // D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
    if (h->desc.type > 1)
        stopf(0, "SetDescriptorHeaps with a heap of type %u (not shader visible)", h->desc.type);
    return {h->cpu_start, ctx.gpu_memory().device_address(h->cpu_start, h->bytes), h->bytes, h->gpu_start};
}

// ---------------------------------------------------------------- start / stop
bool start(const GfxRuntimeConfig& config) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_started.load())
        return true;
    g_config = config;
    apply_standalone_env(g_config);
    g_config.vk.pipeline_cache_file = pipeline_cache_path();
    g_config.vk.translator_version = g_config.translator_version;
    if (!g_config.vk.describe_code)
        g_config.vk.describe_code = [](uint64_t rip) { return g_describer ? g_describer(rip) : std::string(); };
    GuardPages::install();
    auto ctx = std::make_unique<VkDeviceContext>();
    if (!ctx->initialize(g_config.vk))
        return false;
    g_config.vk.rtx_compat = ctx->config().rtx_compat;
    const auto effective_version = [&](uint64_t version) {
        return effective_translator_version(version, ctx->supports_native_rt(), ctx->tier1_xlat_ext_mask(),
                                            ctx->xlat_fast_math_mode());
    };
    g_config.translator_version = effective_version(config.translator_version);
    if (config.base_translator_version)
        g_config.base_translator_version = effective_version(config.base_translator_version);
    g_config.vk.translator_version = g_config.translator_version;
    const uint64_t active_epoch = (g_config.vk.diag.shader_override && g_config.vk.diag.shader_override_scoped &&
                                   g_config.base_translator_version != 0)
                                      ? g_config.base_translator_version
                                      : g_config.translator_version;
    if (auto* store = ctx->binary_store(); store && active_epoch != 0)
        store->set_active_epoch(active_epoch);
    ctx->set_check_log(g_config.log);
    g_ctx = std::move(ctx);
    std::string line;
    uint64_t total = 0;
    for (const auto& [step, ns] : g_ctx->setup_timings()) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s%s %.1f ms", line.empty() ? "" : ", ", step, double(ns) / 1e6);
        line += buf;
        total += ns;
    }
    logf("[gfx] device set-up %.1f ms: %s\n", double(total) / 1e6, line.c_str());
    // The slot-78 period caps simulation, not each vkQueuePresentKHR. Both
    // Reflex origin hooks need the negotiated count to use a zero driver
    // minimum and apply that period just once per real frame on the host.
    g_config.pacing.fg_multi_frame_count = g_ctx->dlss_fg_active() ? g_ctx->dlss_fg_multi_frame_count() : 0;
    g_pacing = std::make_unique<FramePacingPolicy>(g_config.pacing);
    FramePacingPolicy* pacing = g_pacing.get();
    VkDeviceContext* ctx_ptr = g_ctx.get();
    const std::atomic<bool>* cancel = pacing->shutdown_flag();
    pacing->set_gpu_serial_waiter([ctx_ptr, cancel](uint64_t serial, uint64_t timeout_ns) {
        return ctx_ptr->wait_queue_serial_timeout(0, serial, timeout_ns, cancel);
    });
    g_ctx->set_present_feedback({[pacing](uint64_t id, uint64_t ns) { pacing->scanned_out(id, ns); },
                                 [pacing](DisplayTiming t) {
                                     pacing->set_display(t);
                                     logf("[frames] display: refresh %.4f ms%s\n", t.refresh_ns * 1e-6,
                                          t.variable ? ", variable" : "");
                                 },
                                 [pacing] { return pacing->queue_frames(); }});
    g_ctx->set_present_unaimed_callback([pacing](uint64_t id) { pacing->mark_unaimed(id); });
    VkDeviceContext::register_active_sync_ctx(g_ctx.get());
    g_started.store(true);
    return true;
}

void stop() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_started.exchange(false))
        return;
    if (g_pacing)
        g_pacing->shutdown();
    // g_ctx->shutdown() drains wait_idle() FIRST while FrameFlag admission stays open (so parked waiters can still be
    // woken), then closes/drains active sync-hook publishers before stopping submitter_ and destroying semaphores.
    g_ctx->shutdown();
    VkDeviceContext::unregister_active_sync_ctx(g_ctx.get());
    g_ctx.reset();
    g_pacing.reset();
}

XsDevice::~XsDevice() {
    close_sampler_file(this);
}

namespace xs_detail {
void for_each_live_com_device(const std::function<void(XsDevice*)>& fn) {
    std::lock_guard<std::mutex> lock(g_com_devices_mutex);
    for (XsDevice* dev : g_live_com_devices)
        if (dev)
            fn(dev);
}
std::vector<XsDevice*> retain_live_com_devices() {
    std::vector<XsDevice*> out;
    std::lock_guard<std::mutex> lock(g_com_devices_mutex);
    out.reserve(g_live_com_devices.size());
    for (XsDevice* dev : g_live_com_devices) {
        if (!dev)
            continue;
        uint32_t r = dev->refs.load(std::memory_order_acquire);
        while (r != 0) {
            if (dev->refs.compare_exchange_weak(r, r + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                out.push_back(dev);
                break;
            }
        }
    }
    return out;
}
void release_com_device(XsDevice* dev) {
    if (dev)
        device_release(dev);
}
} // namespace xs_detail

XsDevice* active_com_device() noexcept {
    return static_cast<XsDevice*>(g_com_device.load(std::memory_order_acquire));
}

bool started() noexcept {
    return g_started.load();
}
VkDeviceContext* active_device() noexcept {
    return g_ctx.get();
}
GplStats active_gpl_stats() noexcept {
    return device_gpl_stats(g_com_device.load(std::memory_order_acquire));
}
ImageStats active_image_stats() noexcept {
    ImageStats s{};
    std::unordered_set<uint64_t> counted_guest_ids;
    if (VkDeviceContext* ctx = active_device()) {
        const auto ms = ctx->image_memory_stats(&counted_guest_ids);
        s.live = ms.live;
        s.live_bytes = ms.live_bytes;
        s.guest = ms.guest;
        s.guest_bytes = ms.guest_bytes;
        s.placed = ms.placed;
        s.placed_bytes = ms.placed_bytes;
        s.placed_rt = ms.placed_rt;
        s.placed_rt_bytes = ms.placed_rt_bytes;
        s.aliased = ms.aliased;
        s.aliased_bytes = ms.aliased_bytes;
        s.aliased_own = ms.aliased_own;
        s.aliased_own_bytes = ms.aliased_own_bytes;
        s.dedicated_allocs = ms.dedicated_allocs;
        s.dedicated_bytes = ms.dedicated_bytes;
        s.slab_count = ms.slab_count;
        s.slab_alloc_bytes = ms.slab_alloc_bytes;
        s.slab_used_bytes = ms.slab_used_bytes;
        s.rt_pool_contig = ms.rt_pool_contig;
        s.rt_pool_sparse = ms.rt_pool_sparse;
        s.rt_pool_logical_bytes = ms.rt_pool_logical_bytes;
        s.rt_pool_backing_bytes = ms.rt_pool_backing_bytes;
        s.heap_usage_bytes = ms.heap_usage_bytes;
        s.heap_budget_bytes = ms.heap_budget_bytes;
        s.bindless_check = ctx->bindless_check_stats();
    }
    std::vector<std::pair<uint64_t, uint64_t>> all_ranges;
    {
        std::lock_guard<std::mutex> dev_lock(g_com_devices_mutex);
        XsDevice* dev = g_live_com_devices.empty() ? nullptr : g_live_com_devices.back();
        if (!dev)
            return s;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        s.slot70 = dev->address_textures.size();
        all_ranges.reserve(s.slot70);
        for (const auto& [k, im] : dev->address_textures) {
            s.slot70_bytes += im->memory_bytes;
            if (im->contents_from_guest && im->placed_owner.load(std::memory_order_relaxed) == 0 &&
                (!im->image_id || counted_guest_ids.insert(im->image_id).second)) {
                ++s.guest;
                s.guest_bytes += im->memory_bytes;
            }
            if (im->guest_va && im->guest_bytes)
                all_ranges.push_back({im->guest_va, im->guest_bytes});
        }
        s.slot70_unmap_evictions = dev->slot70_unmap_evictions.load(std::memory_order_relaxed);
        s.slot70_hits = dev->slot70_hits.load(std::memory_order_relaxed);
        s.slot70_replaced = dev->slot70_replaced.load(std::memory_order_relaxed);
        s.placed_shared = dev->placed_shared.load(std::memory_order_relaxed);
        s.lazy_placed_deferred = dev->lazy_placed_deferred.load(std::memory_order_relaxed);
        s.lazy_placed_materialized = dev->lazy_placed_materialized.load(std::memory_order_relaxed);
        s.lazy_placed_released_unmaterialized =
            dev->lazy_placed_released_unmaterialized.load(std::memory_order_relaxed);
        s.slot70_replaced_described = dev->slot70_replaced_described.load(std::memory_order_relaxed);
        s.slot70_replaced_copies = dev->slot70_replaced_copies.load(std::memory_order_relaxed);
        s.slot70_cube_same_va_evictions = dev->slot70_cube_same_va_evictions.load(std::memory_order_relaxed);
        s.slot70_unmap_seq_spared = dev->slot70_unmap_seq_spared.load(std::memory_order_relaxed);
        s.retired = dev->retired_address_textures.size();
        for (const auto& [ep, im] : dev->retired_address_textures)
            s.retired_bytes += im->memory_bytes;
        s.slot70_epoch = dev->slot70_epoch.load(std::memory_order_relaxed);
        uint64_t min_ep = UINT64_MAX;
        const uint32_t n_inline =
            std::min<uint32_t>(dev->slot70_inline_next.load(std::memory_order_relaxed), XsDevice::kSlot70InlineSlots);
        for (uint32_t i = 0; i < n_inline; ++i)
            min_ep = std::min(min_ep, dev->slot70_inline_epochs[i].epoch.load(std::memory_order_relaxed));
        for (const std::atomic<uint64_t>* ep : dev->live_list_epochs)
            min_ep = std::min(min_ep, ep->load(std::memory_order_relaxed));
        s.slot70_min_epoch = min_ep == UINT64_MAX ? s.slot70_epoch : min_ep;
    }
    if (VkDeviceContext* ctx = active_device()) {
        using Src = VkDeviceContext::RedetileSource;
        s.redetile_unmap = ctx->redetile_requests(Src::Unmap);
        s.slot70_double_held_vram_bytes = ctx->gpu_memory().arena_resident_vram_bytes(all_ranges);
    }
    return s;
}

BindlessCheckStats active_bindless_check_stats() noexcept {
    if (VkDeviceContext* ctx = active_device())
        return ctx->bindless_check_stats();
    return {};
}

std::string active_bindless_check_summary() {
    if (VkDeviceContext* ctx = active_device())
        return ctx->format_bindless_check_summary();
    return {};
}

std::string finalize_placed_vram_census(bool once) {
    if (!placed_census_enabled())
        return {};
    if (VkDeviceContext* ctx = active_device()) {
        const CensusReport rep = ctx->placed_census().finalize(*ctx, once);
        return rep.headline_summary;
    }
    return {};
}

void configure_placed_vram_census_for_test(const std::string& path) {
    if (VkDeviceContext* ctx = active_device())
        ctx->placed_census().configure(&ctx->gpu_memory().card(), path);
}

CensusReport finalize_placed_vram_census_for_test() {
    if (VkDeviceContext* ctx = active_device())
        return ctx->placed_census().finalize(*ctx, /*once=*/false);
    return {};
}

void set_slot70_insert_hook_for_test(std::function<void()> between) {
    auto* dev = active_com_device();
    if (!dev)
        return;
    std::lock_guard<std::mutex> lock(dev->slot70_insert_hook_mutex);
    dev->slot70_insert_hook = std::move(between);
    dev->slot70_insert_hook_armed.store(bool(dev->slot70_insert_hook), std::memory_order_release);
}

void set_slot70_replaced_copy_tracking_for_test(bool enabled) noexcept {
    if (auto* dev = active_com_device())
        dev->track_replaced_view_copies.store(enabled, std::memory_order_relaxed);
}

void set_slot70_build_hook_for_test(std::function<void()> during_build) {
    auto* dev = active_com_device();
    if (!dev)
        return;
    std::lock_guard<std::mutex> lock(dev->slot70_build_hook_mutex);
    dev->slot70_build_hook = std::move(during_build);
    dev->slot70_build_hook_armed.store(bool(dev->slot70_build_hook), std::memory_order_release);
}

uint64_t slot70_evict_query_visits_for_test() noexcept {
    const auto* dev = active_com_device();
    return dev ? dev->slot70_evict_query_visits.load(std::memory_order_relaxed) : 0;
}

FramePacingPolicy* active_pacing() noexcept {
    return g_pacing.get();
}
const GfxRuntimeConfig& runtime_config() noexcept {
    return g_config;
}

ListProbe probe_list(void* com_list) noexcept {
    auto* l = static_cast<XsCommandList*>(com_list);
    ListProbe p;
    p.recordings = uint32_t(l->recordings.size());
    p.has_pool = !l->recordings.empty();
    return p;
}

uint32_t probe_signature(void* com_signature, uint32_t* words, uint32_t max_args) noexcept {
    auto* s = static_cast<XsCommandSignature*>(com_signature);
    const uint32_t n = std::min<uint32_t>(max_args, uint32_t(s->args.size()));
    std::memcpy(words, s->args.data(), n * sizeof(IndirectArgument));
    return uint32_t(s->args.size());
}
void* make_descriptor_heap_for_test(void* com_device, uint32_t type, uint32_t descriptors, uint64_t address) {
    auto* h = new XsDescriptorHeap();
    h->vtable = heap_vtable().data();
    h->dev = static_cast<XsDevice*>(com_device);
    h->desc = {type, descriptors, 1, 1};
    h->bytes = uint64_t(descriptors) * descriptor_stride_bytes(type);
    h->cpu_start = address;
    h->borrowed_cpu_backing = true;
    if (address == 0 || (address < (1ull << 32) && h->bytes <= (1ull << 32) - address)) {
        h->gpu_start = address;
    } else if (h->dev) {
        h->gpu_start = alloc_synthetic_heap_gpu_va(h->dev, h->bytes, h->synthetic_gpu_bytes);
    } else {
        h->gpu_start = XsDevice::kSyntheticHeapGpuStart;
    }
    if (type == 0 && h->dev && h->dev->ctx && address && h->bytes)
        h->dev->ctx->bindless_register_heap(address, h->bytes);
    return h;
}
void* make_root_signature_for_test(void* com_device, const RootLayout& layout) {
    auto* self = static_cast<XsDevice*>(com_device);
    auto entry = std::make_shared<RootEntry>();
    entry->layout = layout;
    entry->key = (layout.flags & 0xFFFFu) | (uint32_t(compute_console_layout_id(layout)) << 16);
    auto* rs = new XsRootSignature();
    rs->vtable = root_vtable().data();
    rs->dev = self;
    rs->entry = std::move(entry);
    return rs;
}

extern "C" {
GFX_MS_ABI int32_t host_D3D12XboxCreateDevice(void*, const D3D12XboxCreateDeviceParams* params, const Guid*,
                                              void** out) {
    if (!out)
        return kE_POINTER;
    if (!g_started.load())
        stop_loudly("D3D12XboxCreateDevice before host::gfx::start(): the GPU memory component must observe every "
                    "reservation from the first one, so the host starts the graphics device before the game runs",
                    CALLER);
    auto* dev = new XsDevice();
    dev->vtable = device_vtable().data();
    dev->ctx = g_ctx.get();
    dev->pacing = g_pacing.get();
    const VkBackendConfig& vk = dev->ctx->config();
    dev->log_address_view_replacements = vk.diag.log_address_views;
    dev->track_replaced_view_copies.store(vk.diag.log_address_views || dev->ctx->checking_mode(),
                                          std::memory_order_relaxed);
    dev->stop_on_mip_underfill = vk.diag.stop_on_mip_underfill;
    if (params)
        dev->params = *params;
    // The device's one pipeline cache, loaded before its first pipeline (VkDeviceContext::load_pipeline_cache).
    dev->vk_cache = dev->ctx->pipeline_cache();
    dev->unmap_hook =
        dev->ctx->add_batch_unmap_hook([dev](const memory::UnmapIntervalIndex& index, Slot70UnmapTiming* timing) {
            evict_address_textures_in_index(dev, index, /*defer_release=*/true, timing);
        });
    dev->map_tiles_applied_hook = dev->ctx->add_map_tiles_unmap_applied_hook(
        [dev](uint64_t unmap_seq) { on_slot70_map_tiles_unmap_applied(dev, unmap_seq); });
    // Tier 1 budget trim: under live card budget pressure, reclaim unpinned retired address textures and streamed
    // sparse/dense textures, and return any newly-emptied image heap blocks to the driver immediately.
    dev->ctx->gpu_memory().set_budget_trim_listener([dev](uint64_t deficit) {
        try_reap_retired_address_textures(dev);
        if (auto* st = dev->ctx->streamed_textures())
            st->reclaim_completed();
        dev->ctx->gpu_memory().images().release_empty();
        if (deficit > (128ull << 20))
            dev->ctx->detiler().trim_buffer_pool();
    });
    install_recorded_samplers(dev); // before any sampler: the recorded order
    {
        std::lock_guard<std::mutex> lock(g_com_devices_mutex);
        g_live_com_devices.push_back(dev);
        g_com_device.store(dev, std::memory_order_release);
    }
    start_compute_prewarm(dev);
    *out = dev;
    return kS_OK;
}
} // extern "C"

void register_gfx_imports(ImportRegistry& registry) {
    registry.bind("d3d12_xs.dll", "D3D12XboxCreateDevice", reinterpret_cast<void*>(&host_D3D12XboxCreateDevice));
    register_desc_imports(registry);
    register_xg_imports(registry);
}

} // namespace host::gfx
