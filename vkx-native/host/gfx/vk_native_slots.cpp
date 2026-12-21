// The native binding ABI's host writer (contract: native_binding_abi.h; state: vk_native_slots.h): the heap indices a
// buffer, CBV or AS slot carries in words 4..7, a native-v1 pipeline's root-view words, and the per-heap
// resource-heap-words SSBO. Called where the descriptors are made (d3d12_xs_descriptors.cpp) and where root views and
// heaps are bound (RootBinder, Translator::set_heaps), never per draw: a view is made once and cached, and transient
// CBVs and root views in FrameArena reuse persistent arena descriptors.

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <string>

#include "diag/diag.h"
#include "gfx/native_binding_abi.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

namespace {

// The cache key of a view a root view needs has no console V#; this marks it (acquire_native_buffer_view wants a
// non-zero V# and keys on it, together with the address range and kind).
constexpr uint32_t kRootViewKeyMarker = 0x4e52564fu; // "NRVO"

uint32_t element_stride(const BufferSlotMeta& m) noexcept {
    if (m.is_raw)
        return 4u;
    if (m.structure_stride)
        return m.structure_stride;
    if (m.dxgi_format) {
        if (const HwFormatInfo* fi = lookup_dxgi_hw_format(m.dxgi_format))
            return fi->bytes_per_element;
    }
    return 0u;
}

} // namespace

uint32_t VkDeviceContext::native_ssbo_pin_cap() const noexcept {
    const uint32_t cap = heaps_.storage_buffer_persistent_capacity();
    // DirectBufferViewTable (v1) is deleted; reserve kNativePinSsboReserve (8,192) unpinned slots for transient
    // unpinned views (253,194 pins on RTX 5080, >2.2x open-world spawn), keeping half on small llvmpipe/test heaps.
    return cap > 2u * kNativePinSsboReserve ? cap - kNativePinSsboReserve : cap / 2u;
}

bool VkDeviceContext::pin_native_view_locked(NativeBufferView* view) noexcept {
    // Under nb_.view_mutex: an unmap evicts the view under the exclusive lock first, so it either sees this pin (and
    // drops it) or this thread never found the view. The pin is its own reference; the caller's stays the caller's.
    if (view->native_pin.load(std::memory_order_acquire) != 0u)
        return true;
    const bool ssbo = view->kind == NativeBufferViewKind::StorageBufferReadOnly ||
                      view->kind == NativeBufferViewKind::StorageBufferReadWrite;
    if (ssbo) {
        const uint32_t cap = native_ssbo_pin_cap();
        uint32_t n = ns_.ssbo_pins.load(std::memory_order_relaxed);
        do {
            if (n >= cap) {
                ns_.counters.pin_budget_refusals.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        } while (!ns_.ssbo_pins.compare_exchange_weak(n, n + 1u, std::memory_order_acq_rel));
    }
    if (view->native_pin.exchange(1u, std::memory_order_acq_rel) != 0u) {
        if (ssbo)
            ns_.ssbo_pins.fetch_sub(1u, std::memory_order_acq_rel); // pinned by a racing reader under the shared lock
        return true;
    }
    if (ssbo)
        heaps_.note_ssbo_pin(1);
    view->retain();
    return true;
}

void VkDeviceContext::unpin_native_view(NativeBufferView* view) noexcept {
    if (view->native_pin.exchange(0u, std::memory_order_acq_rel) == 0u)
        return;
    if (view->kind == NativeBufferViewKind::StorageBufferReadOnly ||
        view->kind == NativeBufferViewKind::StorageBufferReadWrite) {
        ns_.ssbo_pins.fetch_sub(1u, std::memory_order_acq_rel);
        heaps_.note_ssbo_pin(-1);
    }
    // The cache's reference outlives the pin here (the caller holds it), so dropping the pin never frees the view.
    if (view->release_live_only())
        stop_loudly("native buffer view: pin held the last reference at unmap", 0);
}

uint32_t VkDeviceContext::take_native_view_index(NativeBufferView* view, bool created,
                                                 NativeBufferView** out_hold_view) noexcept {
    if (!view)
        return 0;
    const uint32_t index = view->slot_index;
    if (created) {
        ns_.counters.views_created.fetch_add(1, std::memory_order_relaxed);
        ns_.counters.frame_views_created.fetch_add(1, std::memory_order_relaxed);
    }
    if (out_hold_view) {
        *out_hold_view = view;
        return index;
    }
    // The pin (made under the cache lock) holds the view; the caller's reference goes. Should an unmap have evicted
    // the view since, this is its last reference and it retires behind the GPU timeline, while the descriptor writer's
    // seqlock sees the unmap and writes the slot again.
    view->release();
    return index;
}

void VkDeviceContext::note_native_view_missing(const char* what, uint64_t guest_va, uint64_t bytes) noexcept {
    ns_.counters.view_missing.fetch_add(1, std::memory_order_relaxed);
    DIAG(gpu_native_slot_view_missing, "what=%s va=%#" PRIx64 " bytes=%" PRIu64, what, guest_va, bytes);
}

native_abi::NativeSlotWords VkDeviceContext::native_buffer_slot_words(BufferSlotMeta& meta,
                                                                      NativeBufferView** out_hold_view) {
    if (out_hold_view)
        *out_hold_view = nullptr;
    meta.view_lo = 0;
    meta.view_hi = 0;
    meta.native_view = nullptr;
    if (!meta.device_address || !meta.byte_size || meta.byte_size > UINT32_MAX)
        return {};
    ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()].buffer_slots.fetch_add(
        1, std::memory_order_relaxed);
    const bool writable = meta.is_writable != 0;
    const uint32_t stride = element_stride(meta);
    const bool typed = !meta.is_raw && !meta.structure_stride && meta.dxgi_format != 0;
    const uint32_t kind = meta.is_raw             ? native_abi::kNativeKindBufRaw
                          : meta.structure_stride ? native_abi::kNativeKindBufStructured
                                                  : native_abi::kNativeKindBufTyped;
    uint32_t ssbo = 0, texel = 0; // texel: w5 (the texel index, or an untyped view's byte bias)
    uint64_t arena_lo = 0, arena_hi = 0;
    const bool in_arena =
        native_arena_range(arena_lo, arena_hi) && meta.device_address >= arena_lo && meta.device_address < arena_hi;
    if (typed) {
        // A typed view is read through a texel buffer (3/2 or 3/3); its SSBO word stays 0. When `out_hold_view` is
        // provided (BufferSlotTable-tracked descriptor writes), every live slot and copy holds `slot_ref_count >= 1`
        // so pressure eviction never recycles a live descriptor, yet overwritten/cleared slots become eligible for
        // clock eviction without leaking pins until page unmap. Untracked callers (`out_hold_view == nullptr`, e.g.
        // synthetic tests) remain pinned until unmap.
        bool created = false;
        uint64_t interval_bytes = 0;
        NativeBufferView* v = acquire_native_buffer_view(
            meta, writable ? NativeBufferViewKind::StorageTexelBuffer : NativeBufferViewKind::UniformTexelBuffer, 0,
            &created, /*pin_native=*/(!in_arena && out_hold_view == nullptr), &interval_bytes);
        texel = take_native_view_index(v, created, out_hold_view);
        if (texel && v && meta.guest_va && interval_bytes) {
            meta.native_view = v;
            meta.view_lo = meta.guest_va;
            meta.view_hi = meta.guest_va <= UINT64_MAX - interval_bytes ? (meta.guest_va + interval_bytes) : UINT64_MAX;
        }
        if (!texel)
            note_native_view_missing(writable ? "typed_uav" : "typed_srv", meta.guest_va, meta.byte_size);
    } else {
        // A transient view (FrameArena, per draw): a window of the one arena SSBO, no descriptor of its own. w5 is its
        // byte offset in the arena, w6 its size, which the shader bounds every access by (native_binding.hlsli).
        uint32_t offset = 0;
        if (in_arena &&
            native_abi::arena_buffer_offset(arena_lo, arena_hi, meta.device_address, meta.byte_size, offset)) {
            if (const uint32_t idx = native_arena_ssbo()) {
                ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()].arena_buffer_slots.fetch_add(
                    1, std::memory_order_relaxed);
                return native_abi::buffer_words(idx, offset, uint32_t(meta.byte_size), kind, writable, stride,
                                                /*arena_window=*/true);
            }
        }
        // The SSBO starts at the view rounded down to the device's offset alignment; w5 says where the view starts.
        // When `out_hold_view` is non-null, `BufferSlotTable` tracks every live slot (and copy) via `slot_ref_count`
        // so we do not permanently pin the SSBO slot until page unmap — once all slots naming a suballocated buffer
        // are overwritten or cleared, clock eviction cleanly reclaims the SSBO slot under pressure instead of
        // exhausting the SSBO partition on long-lived page-pool slabs.
        const native_abi::RebasedRange r =
            native_abi::rebase_range(meta.device_address, meta.byte_size,
                                     std::max<uint64_t>(native_buffer_caps_.min_storage_buffer_offset_alignment, 4u));
        BufferSlotMeta m = meta;
        m.device_address = r.address;
        m.guest_va = meta.guest_va - r.bias;
        m.byte_size = r.bytes;
        bool created = false;
        uint64_t interval_bytes = 0;
        NativeBufferView* v = acquire_native_buffer_view(
            m, writable ? NativeBufferViewKind::StorageBufferReadWrite : NativeBufferViewKind::StorageBufferReadOnly, 0,
            &created, /*pin_native=*/(out_hold_view == nullptr), &interval_bytes);
        ssbo = take_native_view_index(v, created, out_hold_view);
        if (ssbo && v && m.guest_va && interval_bytes) {
            meta.native_view = v;
            meta.view_lo = m.guest_va;
            meta.view_hi = m.guest_va <= UINT64_MAX - interval_bytes ? (m.guest_va + interval_bytes) : UINT64_MAX;
        }
        texel = ssbo ? r.bias : 0u; // w5: the byte bias
        if (!ssbo)
            note_native_view_missing(writable ? "buffer_uav" : "buffer_srv", meta.guest_va, meta.byte_size);
    }
    // Zero the view byte length (w6) when no descriptor was acquired so native-v1 `BufInView` cleanly rejects accesses
    // instead of treating a missing slot (`w4 = 0`) as an in-bounds view of `meta.byte_size`.
    const uint32_t valid_bytes = (typed ? texel : ssbo) ? uint32_t(meta.byte_size) : 0u;
    return native_abi::buffer_words(ssbo, texel, valid_bytes, kind, writable, stride);
}

void VkDeviceContext::invalidate_frame_arena_cache_cb(void* ctx) noexcept {
    if (ctx)
        static_cast<VkDeviceContext*>(ctx)->invalidate_frame_arena_cache();
}

bool VkDeviceContext::refresh_frame_arena_fast_cache(vk_detail::FrameArenaFastSnapshot& out) {
    out = {};
    if (!gpu_memory_ready_)
        return false;
    // Lazily initialize arena CBV windows and the one persistent arena SSBO outside `ns_.mutex` lock scope below
    // (`native_arena_range` / `native_arena_ssbo` manage their own locking cleanly).
    uint64_t arena_dev_lo = 0, arena_dev_hi = 0;
    const bool have_native_arena = native_arena_range(arena_dev_lo, arena_dev_hi);
    const uint32_t ssbo_idx = have_native_arena ? native_arena_ssbo() : 0u;

    std::lock_guard<std::mutex> lk(ns_.mutex);
    auto& fc = ns_.fa_cache;
    const uint64_t target_gen = fc.layout_gen.load(std::memory_order_acquire);
    if (fc.cache_seq.load(std::memory_order_relaxed) == target_gen) {
        out.guest_lo = fc.guest_lo.load(std::memory_order_relaxed);
        out.guest_hi = fc.guest_hi.load(std::memory_order_relaxed);
        out.dev_lo = fc.dev_lo.load(std::memory_order_relaxed);
        out.dev_hi = fc.dev_hi.load(std::memory_order_relaxed);
        out.suffix_guest_lo = fc.suffix_guest_lo.load(std::memory_order_relaxed);
        out.suffix_guest_hi = fc.suffix_guest_hi.load(std::memory_order_relaxed);
        out.suffix_dev_lo = fc.suffix_dev_lo.load(std::memory_order_relaxed);
        out.arena_ssbo_idx = fc.arena_ssbo_idx.load(std::memory_order_relaxed);
        out.window_count = fc.window_count.load(std::memory_order_relaxed);
        return out.guest_lo < out.guest_hi && out.dev_lo < out.dev_hi;
    }

    uint64_t glo = 0, ghi = 0, dlo = 0, dhi = 0;
    uint64_t sglo = 0, sghi = 0, sdlo = 0, sdhi = 0;
    uint32_t valid_ssbo = 0;
    uint32_t valid_windows = 0;
    if (gpu_memory_.frame_arena_device_range(dlo, dhi) && dlo < dhi && ((dhi - 1u) >> 48) == 0u) {
        if (gpu_memory_.frame_arena_guest_range(glo, ghi) && glo < ghi && (ghi - glo) == (dhi - dlo)) {
            if (ns_.arena_checked.load(std::memory_order_relaxed) && ns_.arena_lo == dlo && ns_.arena_hi == dhi) {
                valid_ssbo = ssbo_idx ? ssbo_idx : ns_.arena_ssbo.load(std::memory_order_relaxed);
                valid_windows = ns_.window_count;
            }
            if (gpu_memory_.frame_arena_suffix_ranges(sglo, sghi, sdlo, sdhi) && (sghi - sglo) == (sdhi - sdlo) &&
                sdlo >= dlo && sdhi <= dhi && (sglo < glo || sghi > ghi)) {
                // Distinct WB Range E suffix mapping (Direct Live ReBAR): keep its guest -> device linear offset.
            } else {
                sglo = sghi = sdlo = 0;
            }
        } else {
            glo = ghi = 0;
        }
    } else {
        dlo = dhi = 0;
    }

    // Publish under monotonic seqlock (odd while writing, even `target_gen` on release).
    fc.cache_seq.store(target_gen - 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    fc.guest_lo.store(glo, std::memory_order_relaxed);
    fc.guest_hi.store(ghi, std::memory_order_relaxed);
    fc.dev_lo.store(dlo, std::memory_order_relaxed);
    fc.dev_hi.store(dhi, std::memory_order_relaxed);
    fc.suffix_guest_lo.store(sglo, std::memory_order_relaxed);
    fc.suffix_guest_hi.store(sghi, std::memory_order_relaxed);
    fc.suffix_dev_lo.store(sdlo, std::memory_order_relaxed);
    fc.arena_ssbo_idx.store(valid_ssbo, std::memory_order_relaxed);
    fc.window_count.store(valid_windows, std::memory_order_relaxed);
    fc.cache_seq.store(target_gen, std::memory_order_release);

    out = {glo, ghi, dlo, dhi, sglo, sghi, sdlo, valid_ssbo, valid_windows};
    return glo < ghi && dlo < dhi;
}

bool VkDeviceContext::native_arena_range(uint64_t& lo, uint64_t& hi) {
    // FrameArena is one VkBuffer over one device range, made before the first descriptor and kept to the end, so its
    // windows are laid out once, over the first range seen. Should the range ever differ (only tests move it), the
    // windows and the arena SSBO stay with the old range and views in the new one take exact descriptors.
    if (__builtin_expect(!ns_.arena_checked.load(std::memory_order_acquire), 0)) {
        uint64_t l = 0, h = 0;
        if (!gpu_memory_ready_ || !gpu_memory_.frame_arena_device_range(l, h) || l >= h)
            return false;
        std::lock_guard<std::mutex> lk(ns_.mutex);
        if (!ns_.arena_checked.load(std::memory_order_relaxed)) {
            ns_.arena_lo = l;
            ns_.arena_hi = h;
            // Window bases are kCbvWindowStride apart from the arena's start, so it must meet the UBO alignment, and
            // a window is kCbvWindowBytes long, which maxUniformBufferRange must cover (the minimum the Vulkan spec
            // guarantees is 16 KiB; every target here has 64 KiB). Otherwise arena CBVs take exact UBOs.
            const bool aligned = (l % std::max<uint64_t>(min_uniform_buffer_offset_alignment(), 4u)) == 0u;
            const bool range_ok = max_uniform_buffer_range() >= native_abi::kCbvWindowBytes;
            ns_.window_count = aligned && range_ok ? native_abi::cbv_window_count(l, h) : 0u;
            ns_.windows.reset(ns_.window_count ? new std::atomic<uint32_t>[ns_.window_count]() : nullptr);
            ns_.arena_checked.store(true, std::memory_order_release);
        }
    }
    lo = ns_.arena_lo;
    hi = ns_.arena_hi;
    // Fast path: when `fa_cache` matches the current `layout_gen`, validate against cached `dev_lo/dev_hi` with zero
    // cross-TU `gpu_memory_.frame_arena_device_range()` lookup.
    const auto& fc = ns_.fa_cache;
    const uint64_t gen = fc.layout_gen.load(std::memory_order_acquire);
    if (__builtin_expect(fc.cache_seq.load(std::memory_order_acquire) == gen, 1)) {
        const uint64_t dlo = fc.dev_lo.load(std::memory_order_relaxed);
        const uint64_t dhi = fc.dev_hi.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (__builtin_expect(fc.cache_seq.load(std::memory_order_relaxed) == gen, 1))
            return dlo == lo && dhi == hi && dlo < dhi;
    }
    uint64_t l = 0, h = 0;
    return gpu_memory_.frame_arena_device_range(l, h) && l == lo && h == hi;
}

uint32_t VkDeviceContext::native_cbv_window(uint32_t k, uint64_t base, uint32_t range) {
    if (k >= ns_.window_count)
        return 0;
    if (const uint32_t idx = ns_.windows[k].load(std::memory_order_acquire))
        return idx;
    std::lock_guard<std::mutex> lk(ns_.mutex);
    if (const uint32_t idx = ns_.windows[k].load(std::memory_order_relaxed))
        return idx;
    uint32_t idx = 0;
    {
        // add_uniform_buffer's pressure callback expects the view mutex held (descriptor_heap.h).
        std::unique_lock<std::shared_mutex> vlock(nb_.view_mutex);
        idx = heaps_.add_uniform_buffer(base, range, completed_serial());
    }
    if (idx) {
        ns_.windows[k].store(idx, std::memory_order_release);
        ns_.counters.windows_made.fetch_add(1, std::memory_order_relaxed);
        ns_.counters.views_created.fetch_add(1, std::memory_order_relaxed);
        ns_.counters.frame_views_created.fetch_add(1, std::memory_order_relaxed);
    }
    return idx;
}

uint32_t VkDeviceContext::native_arena_ssbo() {
    if (const uint32_t idx = ns_.arena_ssbo.load(std::memory_order_acquire))
        return idx;
    std::lock_guard<std::mutex> lk(ns_.mutex);
    if (const uint32_t idx = ns_.arena_ssbo.load(std::memory_order_relaxed))
        return idx;
    const uint64_t bytes = ns_.arena_hi - ns_.arena_lo;
    if (!native_buffer_caps_.supports_native_ssbo() || bytes > native_buffer_caps_.max_storage_buffer_range ||
        ns_.arena_lo % std::max<uint64_t>(native_buffer_caps_.min_storage_buffer_offset_alignment, 4u) != 0u)
        return 0;
    uint32_t idx = 0;
    {
        std::unique_lock<std::shared_mutex> vlock(nb_.view_mutex);
        idx = heaps_.add_storage_buffer(ns_.arena_lo, bytes & ~uint64_t(3), completed_serial());
    }
    if (idx) {
        ns_.arena_ssbo.store(idx, std::memory_order_release);
        ns_.counters.views_created.fetch_add(1, std::memory_order_relaxed);
    }
    return idx;
}

native_abi::NativeSlotWords VkDeviceContext::native_cbv_slot_words(BufferSlotMeta& meta,
                                                                   NativeBufferView** out_hold_view) {
    if (out_hold_view)
        *out_hold_view = nullptr;
    meta.view_lo = 0;
    meta.view_hi = 0;
    meta.native_view = nullptr;
    if (!meta.device_address || !meta.byte_size || meta.byte_size > UINT32_MAX)
        return {};
    uint64_t lo = 0, hi = 0;
    const bool in_arena =
        native_arena_range(lo, hi) && ns_.window_count && meta.device_address >= lo && meta.device_address < hi;
    if (in_arena) {
        native_abi::CbvWindowPlacement w{};
        if (native_abi::place_cbv_in_window(lo, hi, meta.device_address, meta.byte_size, w)) {
            const uint32_t idx = native_cbv_window(w.index, w.base, w.range);
            if (idx) {
                ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()].cbv_window_slots.fetch_add(
                    1, std::memory_order_relaxed);
                return native_abi::cbv_words(idx, w.bias_dwords, uint32_t(meta.byte_size), true);
            }
            note_native_view_missing("cbv_window", meta.guest_va, meta.byte_size);
            return native_abi::cbv_words(0, 0, uint32_t(meta.byte_size), true);
        }
        ns_.counters.cbv_exact_fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    // An exact UBO from the CBV rounded down to minUniformBufferOffsetAlignment (console CBVs are 16-byte aligned),
    // the CBV's place in it as the dword bias. The UBO must cover the full rebased view within maxUniformBufferRange;
    // any view that does not fit gets the null UBO (counted as cbv_exact_range) rather than being silently truncated.
    const uint64_t max_range = uint64_t(max_uniform_buffer_range()) & ~uint64_t(3);
    const native_abi::RebasedRange r = native_abi::rebase_range(
        meta.device_address, meta.byte_size, std::max<uint64_t>(min_uniform_buffer_offset_alignment(), 4u));
    if (r.bytes > max_range) {
        note_native_view_missing("cbv_exact_range", meta.guest_va, meta.byte_size);
        return native_abi::cbv_words(0, 0, uint32_t(meta.byte_size), false);
    }
    BufferSlotMeta m = meta;
    m.device_address = r.address;
    m.guest_va = meta.guest_va - r.bias;
    m.byte_size = r.bytes;
    bool created = false;
    uint64_t interval_bytes = 0;
    NativeBufferView* v =
        acquire_native_buffer_view(m, DescriptorHeapStore::kUniformBufferViewKind, 0, &created,
                                   /*pin_native=*/(!in_arena && out_hold_view == nullptr), &interval_bytes);
    const uint32_t idx = take_native_view_index(v, created, out_hold_view);
    if (idx && v && m.guest_va && interval_bytes) {
        meta.native_view = v;
        meta.view_lo = m.guest_va;
        meta.view_hi = m.guest_va <= UINT64_MAX - interval_bytes ? (m.guest_va + interval_bytes) : UINT64_MAX;
    }
    if (!idx)
        note_native_view_missing("cbv_exact", meta.guest_va, meta.byte_size);
    ns_.counters.cbv_exact_slots.fetch_add(1, std::memory_order_relaxed);
    return native_abi::cbv_words(idx, idx ? r.bias >> 2 : 0u, uint32_t(meta.byte_size), false);
}

native_abi::NativeSlotWords VkDeviceContext::native_as_slot_words(uint64_t tlas_slot_bda) noexcept {
    if (!tlas_slot_bda)
        return {};
    ns_.counters.as_slots.fetch_add(1, std::memory_order_relaxed);
    return native_abi::as_words(native_abi::tlas_element_of_slot_bda(ns_.tlas_buffer_address, tlas_slot_bda));
}

void VkDeviceContext::init_native_tlas_slots() {
    uint64_t address = 0, size = 0;
    rt_manager_.tlas_slot_buffer_range(address, size);
    ns_.tlas_buffer_address = address;
    heaps_.set_tlas_slots_buffer(address, size);
}

uint64_t VkDeviceContext::native_root_view_words(uint8_t param_type, uint64_t game_address, const memory::GpuSpan& s,
                                                 NativeBufferView** retain_out) {
    if (retain_out)
        *retain_out = nullptr;
    const bool cbv = param_type == 2u;
    if (!s.device_address || !s.bytes)
        return 0;
    ns_.counters.hot[vk_detail::NativeSlotCounters::hot_stripe_index()].root_views.fetch_add(1,
                                                                                             std::memory_order_relaxed);
    uint64_t lo = 0, hi = 0;
    if (native_arena_range(lo, hi) && s.device_address >= lo && s.device_address < hi) {
        // Transient root views: one arena descriptor, the view's offset in the argument's second dword.
        if (cbv) {
            native_abi::CbvWindowPlacement w{};
            // A root CBV has no size: give it the most every window guarantees (or what the arena has left). With a
            // 16-byte-aligned address the bias is at most kCbvWindowStride - 16, so the window holds the CBV's
            // kCbvWindowGuaranteedBytes (49,168 B: more than any constant buffer the game declares) and the shader
            // reads at most to the window's end (CbvRoot: no smaller bound exists).
            const uint64_t bytes = std::min<uint64_t>(hi - s.device_address, native_abi::kCbvWindowGuaranteedBytes);
            if (ns_.window_count && native_abi::place_cbv_in_window(lo, hi, s.device_address, bytes, w))
                if (const uint32_t idx = native_cbv_window(w.index, w.base, w.range))
                    return idx | (uint64_t(w.bias_dwords) * 4u) << 32;
        } else if (const uint32_t idx = native_arena_ssbo()) {
            return idx | (s.device_address - lo) << 32;
        }
    }
    // A view of a persistent buffer: an exact-start descriptor to the end of its owning range (D3D12 root views
    // carry no size; robust bounds stop at the allocation), cached and pinned like a slot's, and retained by the
    // caller's recording so an unmap between recording and completion cannot recycle the index.
    // The descriptor starts at the view rounded down to the device's offset alignment; dword 1 is the view's offset.
    const uint64_t align = cbv ? std::max<uint64_t>(min_uniform_buffer_offset_alignment(), 4u)
                               : std::max<uint64_t>(native_buffer_caps_.min_storage_buffer_offset_alignment, 4u);
    const uint64_t bias = s.device_address & (align - 1u);
    BufferSlotMeta m{};
    m.guest_va = game_address - bias;
    m.device_address = s.device_address - bias;
    m.vsharp[0] = kRootViewKeyMarker;
    m.vsharp[1] = param_type;
    m.is_writable = param_type == 4u;
    m.identity_swizzle = 1;
    m.is_raw = 1;
    const uint64_t cap = cbv ? uint64_t(std::min<uint32_t>(max_uniform_buffer_range(), native_abi::kCbvWindowBytes))
                             : uint64_t(native_buffer_caps_.max_storage_buffer_range);
    m.byte_size = std::min<uint64_t>(bias + s.bytes, cap) & ~uint64_t(3);
    if (m.byte_size <= bias)
        return 0;
    bool created = false;
    // A persistent root view is pushed per-command-buffer and never written to a persistent descriptor heap. When
    // `retain_out != nullptr`, the caller retains `v` on `Recording::retained` (`ref_count >= 2`) until GPU
    // completion, so it must NOT take a permanent `native_pin` (which would leak SSBO slots until page unmap).
    NativeBufferView* v = acquire_native_buffer_view(m,
                                                     cbv             ? DescriptorHeapStore::kUniformBufferViewKind
                                                     : m.is_writable ? NativeBufferViewKind::StorageBufferReadWrite
                                                                     : NativeBufferViewKind::StorageBufferReadOnly,
                                                     0, &created, /*pin_native=*/(retain_out == nullptr));
    if (!v) {
        note_native_view_missing(cbv ? "root_cbv" : "root_view", game_address, m.byte_size);
        return 0;
    }
    const uint32_t idx = v->slot_index;
    if (retain_out) {
        // The caller's reference goes to its recording.
        if (created) {
            ns_.counters.views_created.fetch_add(1, std::memory_order_relaxed);
            ns_.counters.frame_views_created.fetch_add(1, std::memory_order_relaxed);
        }
        *retain_out = v;
    } else {
        take_native_view_index(v, created);
    }
    return idx | bias << 32;
}

NativeHeapWords* VkDeviceContext::acquire_native_heap_words(const HeapBinding& heap) {
    if (!heap.game_va || !heap.final_va || !heap.bytes || !native_buffer_caps_.supports_native_ssbo() ||
        heap.bytes > native_buffer_caps_.max_storage_buffer_range)
        return nullptr;
    std::lock_guard<std::mutex> lk(ns_.mutex);
    auto it = ns_.heap_words.find(heap.game_va);
    if (it != ns_.heap_words.end()) {
        NativeHeapWords* h = it->second;
        if (h->device_address == heap.final_va && h->bytes == heap.bytes) {
            h->retain();
            return h;
        }
        // The heap moved: the old words SSBO goes when its recordings have completed (NativeHeapWords).
        ns_.heap_words.erase(it);
        h->release();
    }
    uint32_t idx = 0;
    {
        std::unique_lock<std::shared_mutex> vlock(nb_.view_mutex);
        idx = heaps_.add_storage_buffer(heap.final_va, heap.bytes & ~uint64_t(3), completed_serial());
    }
    if (!idx) {
        note_native_view_missing("heap_words", heap.game_va, heap.bytes);
        return nullptr;
    }
    auto* h = new NativeHeapWords(this);
    h->index = idx;
    h->device_address = heap.final_va;
    h->bytes = heap.bytes;
    ns_.heap_words.emplace(heap.game_va, h); // the map's reference
    ns_.counters.heap_words_made.fetch_add(1, std::memory_order_relaxed);
    ns_.counters.views_created.fetch_add(1, std::memory_order_relaxed);
    h->retain(); // the caller's
    return h;
}

void VkDeviceContext::release_native_heap_words(uint64_t heap_game_va) {
    NativeHeapWords* h = nullptr;
    {
        std::lock_guard<std::mutex> lk(ns_.mutex);
        auto it = ns_.heap_words.find(heap_game_va);
        if (it == ns_.heap_words.end())
            return;
        h = it->second;
        ns_.heap_words.erase(it);
    }
    // Recordings that pushed the index hold their own references; the slot goes when the last one does.
    h->release();
}

void NativeHeapWords::last_release() noexcept {
    // Every recording that named the index has been reset or destroyed, and work it submitted is at or below the
    // submitted serial now: the slot is reused (and nulled) once that completes.
    ctx->descriptor_heaps().release_buffer_descriptor(NativeBufferViewKind::StorageBufferReadOnly, index,
                                                      ctx->submitted_serial(), ctx->completed_serial());
    delete this;
}

void VkDeviceContext::note_native_slot_frame() noexcept {
    const uint64_t n = ns_.counters.frame_views_created.exchange(0, std::memory_order_relaxed);
    ns_.counters.frames.fetch_add(1, std::memory_order_relaxed);
    uint64_t prev = ns_.counters.max_frame_views_created.load(std::memory_order_relaxed);
    while (n > prev && !ns_.counters.max_frame_views_created.compare_exchange_weak(prev, n, std::memory_order_relaxed))
        ;
}

VkDeviceContext::NativeSlotStats VkDeviceContext::native_slot_stats() const noexcept {
    const vk_detail::NativeSlotCounters& c = ns_.counters;
    NativeSlotStats s;
    for (const auto& stripe : c.hot) {
        s.buffer_slots += stripe.buffer_slots.load(std::memory_order_relaxed);
        s.arena_buffer_slots += stripe.arena_buffer_slots.load(std::memory_order_relaxed);
        s.cbv_window_slots += stripe.cbv_window_slots.load(std::memory_order_relaxed);
        s.root_views += stripe.root_views.load(std::memory_order_relaxed);
    }
    s.cbv_exact_slots = c.cbv_exact_slots.load(std::memory_order_relaxed);
    s.cbv_exact_fallbacks = c.cbv_exact_fallbacks.load(std::memory_order_relaxed);
    s.as_slots = c.as_slots.load(std::memory_order_relaxed);
    s.view_missing = c.view_missing.load(std::memory_order_relaxed);
    s.views_created = c.views_created.load(std::memory_order_relaxed);
    s.max_frame_views_created = c.max_frame_views_created.load(std::memory_order_relaxed);
    s.frames = c.frames.load(std::memory_order_relaxed);
    s.windows_made = c.windows_made.load(std::memory_order_relaxed);
    s.heap_words_made = c.heap_words_made.load(std::memory_order_relaxed);
    s.pin_budget_refusals = c.pin_budget_refusals.load(std::memory_order_relaxed);
    s.window_count = ns_.window_count;
    s.ssbo_pins = ns_.ssbo_pins.load(std::memory_order_relaxed);
    s.ssbo_pin_cap = native_ssbo_pin_cap();
    return s;
}

std::string VkDeviceContext::format_native_slot_stats() const {
    const NativeSlotStats s = native_slot_stats();
    if (!(s.buffer_slots | s.cbv_window_slots | s.cbv_exact_slots | s.as_slots | s.root_views | s.heap_words_made))
        return {};
    // Peak live views per partition against capacity (design 6 unknown 1: RTX 5080 UBO 57,344, storage texel 4,096).
    std::string out;
    char buf[256];
    for (const auto& [name, kind] : {std::pair{"ssbo", NativeBufferViewKind::StorageBufferReadOnly},
                                     std::pair{"ubo", DescriptorHeapStore::kUniformBufferViewKind},
                                     std::pair{"utexel", NativeBufferViewKind::UniformTexelBuffer},
                                     std::pair{"stexel", NativeBufferViewKind::StorageTexelBuffer}}) {
        const DescriptorHeapStore::BufferPartitionStats p = heaps_.buffer_partition_stats(kind);
        std::snprintf(buf, sizeof buf, "%s%s live=%u peak=%u cap=%u", out.empty() ? "" : "; ", name, p.live, p.peak,
                      p.capacity);
        out += buf;
    }
    std::snprintf(buf, sizeof buf,
                  "; slots buf=%" PRIu64 " arena_buf=%" PRIu64 " cbv_window=%" PRIu64 " cbv_exact=%" PRIu64
                  " cbv_exact_fallback=%" PRIu64 " as=%" PRIu64 " root_views=%" PRIu64 " missing=%" PRIu64,
                  s.buffer_slots, s.arena_buffer_slots, s.cbv_window_slots, s.cbv_exact_slots, s.cbv_exact_fallbacks,
                  s.as_slots, s.root_views, s.view_missing);
    out += buf;
    std::snprintf(buf, sizeof buf,
                  "; views_created=%" PRIu64 " max_per_frame=%" PRIu64 " frames=%" PRIu64 " windows=%" PRIu64
                  "/%u heap_words=%" PRIu64 " ssbo_pins=%u/%u pin_refused=%" PRIu64,
                  s.views_created, s.max_frame_views_created, s.frames, s.windows_made, s.window_count,
                  s.heap_words_made, s.ssbo_pins, s.ssbo_pin_cap, s.pin_budget_refusals);
    out += buf;
    return out;
}

} // namespace host::gfx
