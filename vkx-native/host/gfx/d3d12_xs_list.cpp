#include "gfx/d3d12_xs_internal.h"
#include "gfx/pipeline_capture.h"

#include "gfx/root_args.h"
#include "gfx/topology.h"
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
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include "gfx/translate.h"
#include "gfx/translation_provider.h"
#include "gfx/xg_layout.h"
#include "loader/import_registry.h"
#include "mem/xmem.h"
#include "os/fault.h"
#include "os/file.h"
#include "os/vm.h"

#include "gfx/d3d12_xs_objects.h"
#include "gfx/rt_registry.h"
#include "gfx/textures/streamed_texture_manager.h"

namespace host::gfx {

// ---------------------------------------------------------------- guard pages for the game's cursor (+0x18)
namespace {

constexpr size_t kGuardPage = 4096;
constexpr size_t kGuardSlots = 1u << 16; // 65,536 lists (the game creates 581 at set-up)
uint8_t* g_guard_base = nullptr;
std::atomic<const void*> g_guard_owner[kGuardSlots];
std::mutex g_guard_mutex;
std::vector<uint32_t> g_guard_free;
uint32_t g_guard_next = 0;
std::once_flag g_guard_once;

// A fault in a list's guard page: name the list and the writing instruction, then stop. Faults elsewhere are not ours.
bool on_guard_fault(uint64_t addr, uint64_t rip) {
    if (!g_guard_base || addr < reinterpret_cast<uint64_t>(g_guard_base) ||
        addr >= reinterpret_cast<uint64_t>(g_guard_base) + kGuardSlots * kGuardPage)
        return false;
    const size_t slot = (addr - reinterpret_cast<uint64_t>(g_guard_base)) / kGuardPage;
    const void* list = g_guard_owner[slot].load(std::memory_order_relaxed);
    if (!list)
        return false;
    char msg[320];
    const int n = std::snprintf(msg, sizeof msg,
                                "[gfx] FATAL: an access through command list %p's cursor (+0x18, no-access page "
                                "0x%llx) by the instruction at 0x%llx, without a room test: lists have no room "
                                "(q17), so every inline packet write must test cursor < limit first\n",
                                list, static_cast<unsigned long long>(addr), static_cast<unsigned long long>(rip));
    (void)os::write_all(os::standard_error(), msg, size_t(n));
    stop_loudly("inline command-list write without a room test (see the line above)", rip);
}

} // namespace

void GuardPages::install() {
    std::call_once(g_guard_once, [] {
        void* p = os::reserve_inaccessible(0, kGuardSlots * kGuardPage);
        if (!p)
            stop_loudly("cannot reserve the command lists' guard pages", 0);
        g_guard_base = static_cast<uint8_t*>(p);
        os::add_fault_observer(&on_guard_fault);
    });
}

uint8_t* GuardPages::acquire(const void* list) {
    install();
    std::lock_guard<std::mutex> lock(g_guard_mutex);
    uint32_t slot;
    if (!g_guard_free.empty()) {
        slot = g_guard_free.back();
        g_guard_free.pop_back();
    } else {
        if (g_guard_next >= kGuardSlots)
            stop_loudly("more than 65,536 command lists alive", 0);
        slot = g_guard_next++;
    }
    g_guard_owner[slot].store(list, std::memory_order_relaxed);
    return g_guard_base + size_t(slot) * kGuardPage;
}

void GuardPages::release(uint8_t* page) {
    if (!page)
        return;
    const size_t slot = size_t(page - g_guard_base) / kGuardPage;
    std::lock_guard<std::mutex> lock(g_guard_mutex);
    g_guard_owner[slot].store(nullptr, std::memory_order_relaxed);
    g_guard_free.push_back(uint32_t(slot));
}

bool GuardPages::contains(uint64_t addr) noexcept {
    return g_guard_base && addr >= reinterpret_cast<uint64_t>(g_guard_base) &&
           addr < reinterpret_cast<uint64_t>(g_guard_base) + kGuardSlots * kGuardPage;
}

namespace xs_detail {

inline uint32_t effective_render_pass_id(XsCommandList* self) noexcept;

void release_retained_streamed_images(XsCommandList* l) {
    for (Image* img : l->retained_streamed_images)
        if (img)
            img->release();
    l->retained_streamed_images.clear();
}

Recording* acquire_recording_for_list(void* raw) {
    auto* self = static_cast<XsCommandList*>(raw);
    VkDeviceContext& ctx = ctx_of(self->dev);
    Recording* rec = nullptr;
    for (Recording* r : self->recordings) {
        if (r->idle()) {
            rec = r;
            break;
        }
    }
    if (!rec) {
        rec = ctx.create_recording(self->type == 2);
        if (!rec)
            stopf(0, "List: could not create a Vulkan Recording");
        self->recordings.push_back(rec);
    } else {
        ctx.reset_recording(rec);
    }
    rec->timestamps_reset_hint = self->last_timestamps_hint;
    return rec;
}

inline DirectRecorder& ensure_recorder(XsCommandList* self) {
    if (__builtin_expect(!self->recorder_begun, 0)) {
        if (!self->recorder)
            self->recorder = new DirectRecorder(ctx_of(self->dev));
        const uint32_t init_pass_id = (self->initial_render_pass_id != UINT32_MAX) ? self->initial_render_pass_id
                                                                                   : effective_render_pass_id(self);
        self->recorder->begin(nullptr, self->type == 2, init_pass_id, &acquire_recording_for_list, self);
        self->recorder_begun = true;
    }
    return *self->recorder;
}

Image* resolve_copy_texture_image(XsCommandList* self, XsResource* r, uint32_t& out_mip_offset, bool& out_shrunk_desc,
                                  uint64_t rip) {
    out_mip_offset = 0;
    out_shrunk_desc = false;
    if (!r || r->kind != ResourceKind::Texture)
        return nullptr;
    if (r->gpu_va && self->dev->ctx->streamed_textures()) {
        if (Image* simg = self->dev->ctx->streamed_textures()->lookup_copy_image(
                r->gpu_va, r->bytes ? r->bytes : 1u, r->desc, out_mip_offset, out_shrunk_desc, rip)) {
            self->retained_streamed_images.push_back(simg);
            return simg;
        }
    }
    return ensure_placed_image(r, rip);
}

XsCommandList::~XsCommandList() {
    if (recorder_begun && recorder) {
        recorder->abort();
        recorder_begun = false;
    }
    delete recorder;
    recorder = nullptr;
    release_retained_streamed_images(this);
    GuardPages::release(cursor);
    if (dev) {
        for (Recording* r : recordings)
            dev->ctx->release_list(r);
        slot70_pin().store(UINT64_MAX, std::memory_order_seq_cst);
        std::vector<Image*> ready;
        {
            std::lock_guard<std::mutex> lock(dev->slot70_mutex);
            if (slot70_slot < XsDevice::kSlot70InlineSlots) {
                dev->slot70_free_slots.push_back(slot70_slot);
            } else {
                auto it = std::find(dev->live_list_epochs.begin(), dev->live_list_epochs.end(), &slot70_overflow_epoch);
                if (it != dev->live_list_epochs.end()) {
                    *it = dev->live_list_epochs.back();
                    dev->live_list_epochs.pop_back();
                }
            }
            ready = collect_unpinned_address_textures_locked(dev);
        }
        if (!ready.empty()) {
            if (dev->ctx)
                dev->ctx->defer_image_release(std::move(ready));
            else
                for (Image* img : ready)
                    img->release();
        }
        release_com(dev); // a list holds its device (D3D12 device children do), released last
    }
}

GFX_MS_ABI int32_t list_close(XsCommandList* self) {
    const GuestThread::CallScope in_call("List#9 Close");
    if (!self->open)
        return kE_FAIL; // D3D12: Close of a closed list
    self->open = false;
    self->render_pass_id = UINT32_MAX;
    self->initial_render_pass_id = UINT32_MAX;
    self->owner_guest_ctx = nullptr;
    self->current = nullptr;
    VkDeviceContext& ctx = ctx_of(self->dev);
    const bool track = __builtin_expect(ctx.stutter_log_active(), 0);
    const uint64_t t0 = track ? xs_mono_ns() : 0;
    const uint64_t caller_rip = track ? CALLER : 0;
    uint64_t announce_ns = 0, xlat_ns = 0, reap_ns = 0;

    if (!self->recorder_begun || !self->recorder || !self->recorder->has_any_commands()) {
        // An empty closed list cannot execute draws; drop its slot-70 lifetime pin immediately so the ~576 lists closed
        // empty at set-up never pin evicted slot-70 textures or touch Vulkan command pools.
        if (self->recorder_begun && self->recorder) {
            self->recorder->abort();
            self->recorder_begun = false;
        }
        if (self->slot70_pin().load(std::memory_order_relaxed) != UINT64_MAX)
            self->slot70_pin().store(UINT64_MAX, std::memory_order_seq_cst);
        if (__builtin_expect(self->dev->slot70_retired_count.load(std::memory_order_seq_cst) != 0, 0)) {
            const uint64_t tr0 = track ? xs_mono_ns() : 0;
            try_reap_retired_address_textures_nonblocking(self->dev);
            if (track)
                reap_ns = xs_mono_ns() - tr0;
        }
        ctx.record_empty_list_close();
        if (__builtin_expect(track, 0)) {
            const uint64_t total_ns = xs_mono_ns() - t0;
            if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
                char detail[256];
                std::snprintf(detail, sizeof detail,
                              "tid=%llu ticket=%llu rip=0x%llx type=%u empty=1 draws=0 disps=0 segs=0 announce=0 "
                              "prep=0 xlat=0 reap=%llu",
                              static_cast<unsigned long long>(xs_tid()),
                              static_cast<unsigned long long>(ctx.submitted_serial()),
                              static_cast<unsigned long long>(caller_rip), self->type,
                              static_cast<unsigned long long>(reap_ns / 1000));
                ctx.log_stutter_event("CLOSE", total_ns, detail);
            }
        }
        return kS_OK; // nothing to execute: no Vulkan objects (576 lists are closed empty at set-up, as-run row 5)
    }

    self->root_table_dedup.reset(false);
#if defined(__x86_64__)
    // Defense-in-depth WC write-combining fence: flush any streaming Range C BAR1 descriptor stores recorded on this
    // thread before the closed command list can be submitted to the GPU.
    if (memory::range_c_shadow_active())
        _mm_sfence();
#endif
    const uint64_t tx0 = track ? xs_mono_ns() : 0;
    TranslateStats ts{};
    Recording* rec = self->recorder->finish(ts);
    self->recorder_begun = false;
    if (track)
        xlat_ns = xs_mono_ns() - tx0;
    self->last_timestamps_hint = rec ? rec->timestamps_used : 0;
    release_retained_streamed_images(self);
    ctx.record_close_stats(ts, false);

    if (ts.draws == 0 && ts.dispatches == 0) {
        // A closed list with no draws or dispatches (barriers/copies/clears/markers only) cannot sample any bindless
        // slot-70 descriptor, so it does not pin evicted slot-70 images.
        if (self->slot70_pin().load(std::memory_order_relaxed) != UINT64_MAX)
            self->slot70_pin().store(UINT64_MAX, std::memory_order_seq_cst);
        if (__builtin_expect(self->dev->slot70_retired_count.load(std::memory_order_seq_cst) != 0, 0)) {
            const uint64_t tr0 = track ? xs_mono_ns() : 0;
            try_reap_retired_address_textures_nonblocking(self->dev);
            if (track)
                reap_ns = xs_mono_ns() - tr0;
        }
    }

    self->current = rec;
    if (__builtin_expect(track, 0)) {
        const uint64_t total_ns = xs_mono_ns() - t0;
        if (__builtin_expect(total_ns >= ctx.stutter_threshold_ns(), 0)) {
            char detail[288];
            std::snprintf(
                detail, sizeof detail,
                "tid=%llu ticket=%llu rip=0x%llx type=%u empty=0 draws=%llu disps=%llu segs=%zu announce=%llu "
                "prep=0 xlat=%llu reap=%llu",
                static_cast<unsigned long long>(xs_tid()), static_cast<unsigned long long>(ctx.submitted_serial()),
                static_cast<unsigned long long>(caller_rip), self->type, static_cast<unsigned long long>(ts.draws),
                static_cast<unsigned long long>(ts.dispatches), rec ? rec->segments.size() : size_t(0),
                static_cast<unsigned long long>(announce_ns / 1000), static_cast<unsigned long long>(xlat_ns / 1000),
                static_cast<unsigned long long>(reap_ns / 1000));
            ctx.log_stutter_event("CLOSE", total_ns, detail);
        }
    }
    return kS_OK;
}

std::atomic<GuestContextPassIdReader> g_guest_ctx_pass_reader{nullptr};

inline uint32_t read_owner_ctx_pass_id(const void* owner_ctx, uint32_t list_type) noexcept {
    if (!owner_ctx)
        return UINT32_MAX;
    const GuestContextPassIdReader fn = g_guest_ctx_pass_reader.load(std::memory_order_acquire);
    return fn ? fn(owner_ctx, list_type) : UINT32_MAX;
}

inline uint32_t effective_render_pass_id(XsCommandList* self) noexcept {
    if (self->render_pass_id != UINT32_MAX)
        return self->render_pass_id;
    if (self->owner_guest_ctx) {
        const uint32_t p = read_owner_ctx_pass_id(self->owner_guest_ctx, self->type);
        if (p != UINT32_MAX)
            self->render_pass_id = p;
        return p;
    }
    return UINT32_MAX;
}

inline void record_rt_access(XsCommandList* self, RtAccessSlot* slot, const char* op, uint64_t caller) noexcept {
    if (__builtin_expect(!rt_registry().checking_enabled(), 1))
        return;
    rt_registry().on_target_access(slot, effective_render_pass_id(self), op, caller, self->owner_guest_ctx != nullptr,
                                   self->type);
}

inline const void* owner_ctx_for_reset(uint32_t list_type, void* alloc_cb, void* alloc_cb_ctx) noexcept {
    return (alloc_cb && (list_type == 0u || list_type == 2u)) ? alloc_cb_ctx : nullptr;
}

void list_set_initial_pso(XsCommandList* self, void* pso) {
    if (!pso)
        return;
    const auto* ps = static_cast<const XsPipelineState*>(pso);
    const PipelineEntry* e = ps ? ps->entry.get() : nullptr;
    const bool is_gfx = (e != nullptr && !e->compute);
    const uint32_t sm = is_gfx ? e->static_sample_mask : 0xFFFFFFFFu;
    ensure_recorder(self).cmd_set_pipeline_state_known(pso, is_gfx, sm);
    if (is_gfx) {
        self->last_gfx_pso = pso;
        self->last_gfx_static_sample_mask = sm;
    }
}

void list_reset_common(XsCommandList* self, XsCommandAllocator* alloc, void* pso) {
    if (self->recorder_begun && self->recorder) {
        self->recorder->abort();
        self->recorder_begun = false;
    }
    // The list gives up what its recordings hold: after a Reset none of them can be
    // executed again, so their root tables, uploads and retained objects go back now, or when their last submission
    // retires.
    for (Recording* r : self->recordings)
        self->dev->ctx->abandon_recording(r);
    release_retained_streamed_images(self);
    self->alloc = alloc;
    self->root_table_dedup.reset(true);
    self->open = true;
    self->owner_guest_ctx = alloc ? owner_ctx_for_reset(self->type, alloc->callback, alloc->callback_ctx) : nullptr;
    self->render_pass_id = read_owner_ctx_pass_id(self->owner_guest_ctx, self->type);
    self->initial_render_pass_id = self->render_pass_id;
    self->current = nullptr;
    self->last_gfx_pso = nullptr;
    self->last_gfx_static_sample_mask = 0xFFFFFFFFu;
    // Advance this list's slot-70 pin to the current epoch (lock-free when nothing is retired). Any recording from this
    // list that was already submitted has already incremented submitted_serial(), so retiring an evicted image now
    // still defers its Vulkan destruction past that submission. When our pin already equals `ep` (99.9%+ of
    // steady-state resets), skip the redundant `seq_cst` store: any concurrent eviction bumps `slot70_epoch` strictly
    // above `ep`, so keeping `ep` remains conservative until the next reset.
    const uint64_t ep = self->dev->slot70_epoch.load(std::memory_order_seq_cst);
    if (__builtin_expect(self->slot70_pin().load(std::memory_order_relaxed) != ep, 0))
        self->slot70_pin().store(ep, std::memory_order_seq_cst);
    if (__builtin_expect(self->dev->slot70_retired_count.load(std::memory_order_seq_cst) != 0, 0))
        try_reap_retired_address_textures_nonblocking(self->dev);
    if (pso)
        list_set_initial_pso(self, pso);
}
GFX_MS_ABI int32_t list_reset_pc(XsCommandList* self, XsCommandAllocator* alloc, void* pso) {
    list_reset_common(self, alloc, pso);
    return kS_OK;
}
// Slot 139 (0x142474cce): console Reset(allocator, pso, flags)
GFX_MS_ABI int32_t list_reset_console(XsCommandList* self, XsCommandAllocator* alloc, void* pso, uint64_t) {
    list_reset_common(self, alloc, pso);
    return kS_OK;
}

GFX_MS_ABI void list_draw_instanced(XsCommandList* self, uint32_t v, uint32_t i, uint32_t sv, uint32_t si) {
    ensure_recorder(self).cmd_draw_instanced(v, i, sv, si);
}
GFX_MS_ABI void list_draw_indexed(XsCommandList* self, uint32_t n, uint32_t i, uint32_t si, int32_t bv, uint32_t st) {
    ensure_recorder(self).cmd_draw_indexed(n, i, si, bv, st);
}
GFX_MS_ABI void list_dispatch(XsCommandList* self, uint32_t x, uint32_t y, uint32_t z) {
    ensure_recorder(self).cmd_dispatch(14u, x, y, z, 0u);
}
// Slot 80 (XboxBvhBuilder.dll+0x149ba): extended dispatch (x, 1, 1, word). The word's meaning is unnamed (q37).
GFX_MS_ABI void list_dispatch_ex_80(XsCommandList* self, uint32_t x, uint32_t y, uint32_t z, uint32_t word) {
    ensure_recorder(self).cmd_dispatch(80u, x, y, z, word);
}

// Slot 148 (retired: only used by XboxBvhBuilder.dll under legacy SW BVH; buffers/design.md §8 P1).
GFX_MS_ABI void* list_upload_allocate_148(XsCommandList*, uint32_t bytes, uint32_t alignment) {
    stopf(CALLER, "list slot 148 (UploadAllocate, %u bytes align %u) is retired", bytes, alignment);
}

// Slot 15: CopyBufferRegion(dst, dst_offset, src, src_offset, bytes)
GFX_MS_ABI void list_copy_buffer_region(XsCommandList* self, void* dst, uint64_t dst_off, void* src, uint64_t src_off,
                                        uint64_t bytes) {
    XsResource* d = as_resource(dst);
    XsResource* s = as_resource(src);
    if (!d || !s || d->kind != ResourceKind::Buffer || s->kind != ResourceKind::Buffer)
        stopf(CALLER, "CopyBufferRegion between non-buffers");
    if (dst_off + bytes > d->bytes || src_off + bytes > s->bytes)
        stopf(CALLER, "CopyBufferRegion of %llu bytes outside its buffers", static_cast<unsigned long long>(bytes));
    if (__builtin_expect(d->rt_access_slot != nullptr, 0))
        record_rt_access(self, d->rt_access_slot, "CopyBufferRegion.dst", CALLER);
    if (__builtin_expect(s->rt_access_slot != nullptr, 0))
        record_rt_access(self, s->rt_access_slot, "CopyBufferRegion.src", CALLER);
    ensure_recorder(self).cmd_copy_buffer_region(d->gpu_va + dst_off, s->gpu_va + src_off, bytes);
}

GFX_MS_ABI void list_ia_set_topology(XsCommandList* self, uint32_t topo) {
    ensure_recorder(self).cmd_ia_set_topology(topo);
}
GFX_MS_ABI void list_rs_set_viewports(XsCommandList* self, uint32_t count, const D3D12Viewport* vps) {
    if (!count)
        return;
    ensure_recorder(self).cmd_rs_set_viewports(count, vps);
}
GFX_MS_ABI void list_rs_set_scissors(XsCommandList* self, uint32_t count, const D3D12Rect* rects) {
    if (!count)
        return;
    ensure_recorder(self).cmd_rs_set_scissors(count, rects);
}
GFX_MS_ABI void list_om_set_blend_factor(XsCommandList* self, const float* f) {
    static constexpr float kDefaultBlendFactor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    ensure_recorder(self).cmd_om_set_blend_factor(f ? f : kDefaultBlendFactor);
}
GFX_MS_ABI void list_om_set_stencil_ref(XsCommandList* self, uint32_t ref) {
    ensure_recorder(self).cmd_om_set_stencil_ref(ref);
}
GFX_MS_ABI void list_set_pipeline_state(XsCommandList* self, void* pso) {
    const auto* ps = static_cast<const XsPipelineState*>(pso);
    const PipelineEntry* e = ps ? ps->entry.get() : nullptr;
    const bool is_gfx = (e != nullptr && !e->compute);
    const uint32_t sm = is_gfx ? e->static_sample_mask : 0xFFFFFFFFu;
    ensure_recorder(self).cmd_set_pipeline_state_known(pso, is_gfx, sm);
    if (is_gfx) {
        self->last_gfx_pso = pso;
        self->last_gfx_static_sample_mask = sm;
        if (__builtin_expect(e->gfx_deferred && !e->ready.load(std::memory_order_acquire), 0))
            start_graphics_pipeline(pso);
    }
}

// Slot 26: legacy ResourceBarrier.
static CmdBarrierResKind classify_barrier_resource(const XsResource* r) noexcept {
    if (!r)
        return CmdBarrierResKind::Null;
    Image* img = r->image.load(std::memory_order_acquire);
    if (img || r->kind == ResourceKind::Texture) {
        if (img && img->has_aliased_backing())
            return CmdBarrierResKind::Aliased;
        return CmdBarrierResKind::Image;
    }
    if (r->kind == ResourceKind::Buffer)
        return CmdBarrierResKind::Buffer;
    return CmdBarrierResKind::Unknown;
}

GFX_MS_ABI void list_resource_barrier(XsCommandList* self, uint32_t count, const D3D12ResourceBarrier* b) {
    if (!count)
        return;
    DirectRecorder& rec = ensure_recorder(self);
    for (uint32_t i = 0; i < count; ++i) {
        const XsResource* r = b[i].type == 0 ? as_resource(b[i].transition.resource) : nullptr;
        Image* img = r ? r->image.load(std::memory_order_acquire) : nullptr;
        if (r && img) {
            if (__builtin_expect(placed_census_enabled(), 0))
                ctx_of(self->dev).placed_census().on_exposure(*img, kCensusExpAliasBarrier);
            CmdImageBarrier c{};
            c.aux = 0;
            c.image = img;
            c.access_before = b[i].flags;
            c.layout_before = b[i].transition.state_before;
            c.layout_after = b[i].transition.state_after;
            const uint32_t sub = b[i].transition.subresource;
            c.first_mip = sub == 0xFFFFFFFFu ? 0 : sub % img->mips;
            c.mip_count = sub == 0xFFFFFFFFu ? img->mips : 1;
            c.first_layer = sub == 0xFFFFFFFFu ? 0 : sub / img->mips;
            c.layer_count = sub == 0xFFFFFFFFu ? img->layers : 1;
            c.first_plane = 0;
            c.plane_count = 1;
            rec.cmd_image_barrier(c);
        } else if (b[i].type == 0) {
            const CmdBarrierResKind rkind = classify_barrier_resource(r);
            const uint64_t va = (r && rkind == CmdBarrierResKind::Buffer) ? r->gpu_va : 0;
            const uint64_t sz = (r && rkind == CmdBarrierResKind::Buffer) ? r->bytes : 0;
            const bool has_extent = (va != 0 && sz != 0);
            CmdBarrier c{};
            c.aux = pack_cmd_barrier_aux(CmdBarrierKind::LegacyTransition, rkind, has_extent);
            c.sync_before = b[i].transition.state_before;
            c.sync_after = b[i].transition.state_after;
            c.access_before = b[i].flags;
            c.address = va;
            c.size = sz;
            rec.cmd_barrier(c);
        } else if (b[i].type == 2u) {
            const XsResource* uav_r = as_resource(b[i].uav.resource);
            const CmdBarrierResKind rkind = classify_barrier_resource(uav_r);
            const uint64_t va = uav_r ? uav_r->gpu_va : 0;
            const uint64_t sz = uav_r ? uav_r->bytes : 0;
            const bool has_extent = (rkind == CmdBarrierResKind::Buffer && va != 0 && sz != 0);
            CmdBarrier c{};
            c.aux = pack_cmd_barrier_aux(CmdBarrierKind::LegacyUav, rkind, has_extent);
            c.sync_before = c.sync_after = c.access_before = c.access_after = b[i].type;
            c.address = va;
            c.size = sz;
            rec.cmd_barrier(c);
        } else {
            const CmdBarrierKind bkind =
                b[i].type == 1u ? CmdBarrierKind::LegacyAliasing : CmdBarrierKind::EnhancedGlobal;
            const CmdBarrierResKind rkind = b[i].type == 1u ? CmdBarrierResKind::Aliased : CmdBarrierResKind::Unknown;
            CmdBarrier c{};
            c.aux = pack_cmd_barrier_aux(bkind, rkind, false);
            c.sync_before = c.sync_after = c.access_before = c.access_after = b[i].type;
            rec.cmd_barrier(c);
        }
    }
}

// Slot 146: enhanced Barrier(count, groups) (Q22 step 20; the game's own tracker, 0x144e34010)
GFX_MS_ABI void list_barrier(XsCommandList* self, uint32_t groups, const D3D12BarrierGroup* g) {
    if (!groups)
        return;
    DirectRecorder& rec = ensure_recorder(self);
    for (uint32_t k = 0; k < groups; ++k) {
        for (uint32_t i = 0; i < g[k].num_barriers; ++i) {
            if (g[k].type == 1) {
                const D3D12TextureBarrier& t = g[k].texture_barriers[i];
                const XsResource* r = as_resource(t.resource);
                Image* img = r ? r->image.load(std::memory_order_acquire) : nullptr;
                if (!r || (!img && !(r->kind == ResourceKind::Texture && r->lazy_placed)))
                    stopf(CALLER, "enhanced texture barrier on a resource that is not a texture (%p)", t.resource);
                if (!img) {
                    const bool lazy_discard = (t.flags & 1u) != 0u;
                    CmdBarrier c{};
                    c.aux =
                        pack_cmd_barrier_aux(CmdBarrierKind::EnhancedGlobal, CmdBarrierResKind::Image, lazy_discard);
                    c.sync_before = t.sync_before;
                    c.sync_after = t.sync_after;
                    c.access_before = t.access_before;
                    c.access_after = t.access_after;
                    rec.cmd_barrier(c);
                    continue;
                }
                if (__builtin_expect(placed_census_enabled(), 0))
                    ctx_of(self->dev).placed_census().on_exposure(*img, kCensusExpAliasBarrier);
                if (__builtin_expect(img->rt_access_slot != nullptr &&
                                         rt_texture_barrier_is_active_access(t.access_after, t.layout_after),
                                     0)) {
                    record_rt_access(self, img->rt_access_slot, "Barrier.texture", CALLER);
                }
                CmdImageBarrier c{};
                c.aux = static_cast<uint32_t>(1u | ((t.flags & 1u) ? 2u : 0u));
                c.image = img;
                c.sync_before = t.sync_before;
                c.sync_after = t.sync_after;
                c.access_before = t.access_before;
                c.access_after = t.access_after;
                c.layout_before = t.layout_before;
                c.layout_after = t.layout_after;
                c.first_mip = t.subresources.index_or_first_mip_level;
                c.mip_count = t.subresources.num_mip_levels;
                c.first_layer = t.subresources.first_array_slice;
                c.layer_count = t.subresources.num_array_slices;
                c.first_plane = t.subresources.first_plane;
                c.plane_count = t.subresources.num_planes;
                rec.cmd_image_barrier(c);
            } else if (g[k].type == 0) {
                const D3D12GlobalBarrier& gb = g[k].global_barriers[i];
                CmdBarrier c{};
                c.aux = pack_cmd_barrier_aux(CmdBarrierKind::EnhancedGlobal, CmdBarrierResKind::Null, false);
                c.sync_before = gb.sync_before;
                c.sync_after = gb.sync_after;
                c.access_before = gb.access_before;
                c.access_after = gb.access_after;
                rec.cmd_barrier(c);
            } else if (g[k].type == 2) {
                const D3D12BufferBarrier& bb = g[k].buffer_barriers[i];
                const XsResource* r = as_resource(bb.resource);
                if (__builtin_expect(
                        r && r->rt_access_slot != nullptr && rt_buffer_barrier_is_active_access(bb.access_after), 0)) {
                    record_rt_access(self, r->rt_access_slot, "Barrier.buffer", CALLER);
                }
                const CmdBarrierResKind rkind = classify_barrier_resource(r);
                uint64_t va = 0;
                uint64_t sz = 0;
                if (r && rkind == CmdBarrierResKind::Buffer && r->gpu_va != 0 && bb.offset <= UINT64_MAX - r->gpu_va) {
                    if (r->bytes != 0 && bb.offset < r->bytes) {
                        va = r->gpu_va + bb.offset;
                        const uint64_t rem = r->bytes - bb.offset;
                        if (bb.size == UINT64_MAX)
                            sz = rem;
                        else if (bb.size != 0 && bb.size <= rem)
                            sz = bb.size;
                    } else if (r->bytes == 0 && bb.offset == 0 && bb.size != 0 && bb.size != UINT64_MAX) {
                        va = r->gpu_va;
                        sz = bb.size;
                    }
                }
                const bool has_extent = (rkind == CmdBarrierResKind::Buffer && va != 0 && sz != 0);
                CmdBarrier c{};
                c.aux = pack_cmd_barrier_aux(CmdBarrierKind::EnhancedBuffer, rkind, has_extent);
                c.sync_before = bb.sync_before;
                c.sync_after = bb.sync_after;
                c.access_before = bb.access_before;
                c.access_after = bb.access_after;
                c.address = va;
                c.size = sz;
                rec.cmd_barrier(c);
            } else {
                stopf(CALLER, "enhanced barrier group type %u", g[k].type);
            }
        }
    }
}

// Slots 28, 29, 30 (q23)
QueryPool* pool_of(void* heap) {
    return heap ? static_cast<XsQueryHeap*>(heap)->pool : nullptr;
}
GFX_MS_ABI void list_begin_query(XsCommandList* self, void* heap, uint32_t type, uint32_t index) {
    QueryPool* qp = pool_of(heap);
    if (!qp)
        stopf(CALLER, "BeginQuery on a null query heap");
    ensure_recorder(self).cmd_begin_query(qp, type, index);
}
GFX_MS_ABI void list_end_query(XsCommandList* self, void* heap, uint32_t type, uint32_t index) {
    QueryPool* qp = pool_of(heap);
    if (!qp)
        stopf(CALLER, "EndQuery on a null query heap");
    ensure_recorder(self).cmd_end_query(qp, type, index);
}
GFX_MS_ABI void list_resolve_query(XsCommandList* self, void* heap, uint32_t type, uint32_t start, uint32_t count,
                                   void* dst, uint64_t offset) {
    XsResource* d = as_resource(dst);
    QueryPool* qp = pool_of(heap);
    if (!d || d->kind != ResourceKind::Buffer || !qp)
        stopf(CALLER, "ResolveQueryData into a non-buffer or from a null heap");
    ensure_recorder(self).cmd_resolve_query(qp, type, start, count, d->gpu_va + offset);
}

// Stage 3E-3A: Opt-out toggle for differential unit tests / A-B microbenchmarks (default ON, zero getenv on hot path).
bool g_root_table_dedup_enabled = true;

void note_root_sig_for_dedup(XsCommandList* self, uint32_t bp, void* rs) noexcept {
    auto& d = self->root_table_dedup;
    if (rs && rs == d.sig[bp])
        return; // D3D12 preserves bound arguments when re-setting the identical root signature
    d.valid_mask[bp] = 0;
    d.sig[bp] = nullptr;
    d.table_param_mask[bp] = 0;
    if (!rs)
        return;
    const auto* r = static_cast<const XsRootSignature*>(rs);
    if (!r->entry)
        return;
    const RootLayout& layout = r->entry->layout;
    if (layout.parameters.size() > RootValues::kMaxParameters)
        return;
    uint64_t mask = 0;
    for (size_t i = 0; i < layout.parameters.size(); ++i)
        if (layout.parameters[i].parameter_type == 0)
            mask |= 1ull << i;
    d.sig[bp] = rs;
    d.table_param_mask[bp] = mask;
}

// Slot 32 (PC 28 + 4)
GFX_MS_ABI void list_set_descriptor_heaps(XsCommandList* self, uint32_t count, void* const* heaps) {
    const uint32_t n = std::min(count, 2u);
    void* hs[2] = {n > 0 ? heaps[0] : nullptr, n > 1 ? heaps[1] : nullptr};
    ensure_recorder(self).cmd_set_descriptor_heaps(n, hs);
    auto& d = self->root_table_dedup;
    d.valid_mask[0] = 0;
    d.valid_mask[1] = 0;
    ++d.heap_gen;
    d.res_heap_va = 0;
    d.res_heap_bytes = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!hs[i])
            continue;
        const auto* h = static_cast<const XsDescriptorHeap*>(hs[i]);
        if (h->desc.type > 1) {
            d.res_heap_va = 0;
            d.res_heap_bytes = 0;
            break;
        }
        if (h->desc.type == 0) {
            if ((h->desc.flags & 1u) != 0 && h->gpu_start != 0 && (h->gpu_start >> 32) == 0 && h->bytes != 0 &&
                h->gpu_start + h->bytes <= (1ull << 32)) {
                d.res_heap_va = h->gpu_start;
                d.res_heap_bytes = h->bytes;
            } else {
                d.res_heap_va = 0;
                d.res_heap_bytes = 0;
            }
        }
    }
}
GFX_MS_ABI void list_set_compute_root_sig(XsCommandList* self, void* rs) {
    ensure_recorder(self).cmd_set_root_signature(true, rs);
    note_root_sig_for_dedup(self, 1u, rs);
}
GFX_MS_ABI void list_set_graphics_root_sig(XsCommandList* self, void* rs) {
    ensure_recorder(self).cmd_set_root_signature(false, rs);
    note_root_sig_for_dedup(self, 0u, rs);
}
template <bool Compute> GFX_MS_ABI void list_set_root_table(XsCommandList* self, uint32_t index, uint64_t handle) {
    constexpr uint32_t bp = Compute ? 1u : 0u;
    auto& d = self->root_table_dedup;
    const bool param_ok = (index < RootValues::kMaxParameters) && ((d.table_param_mask[bp] & (1ull << index)) != 0);
    const bool handle_ok = (handle >> 32) == 0 && d.res_heap_bytes != 0 && handle >= d.res_heap_va &&
                           (handle - d.res_heap_va) < d.res_heap_bytes;
    if (__builtin_expect(g_root_table_dedup_enabled && param_ok && handle_ok, 1)) {
        const uint64_t bit = 1ull << index;
        if ((d.valid_mask[bp] & bit) != 0 && d.last_handle[bp][index] == handle) {
            ++d.suppressed;
            return;
        }
        d.valid_mask[bp] |= bit;
        d.last_handle[bp][index] = handle;
    } else if (!param_ok) {
        d.valid_mask[bp] = 0;
    } else if (index < RootValues::kMaxParameters) {
        d.valid_mask[bp] &= ~(1ull << index);
    }
    ++d.emitted;
    ensure_recorder(self).cmd_set_root_table(Compute, index, handle);
}
template <bool Compute>
GFX_MS_ABI void list_set_root_constants(XsCommandList* self, uint32_t index, uint32_t count, const void* src,
                                        uint32_t dest_offset) {
    ensure_recorder(self).cmd_set_root_constants(Compute, index, dest_offset, count, static_cast<const uint32_t*>(src));
}
// Slot 37 (XboxBvhBuilder.dll+0xc6b2): SetComputeRoot32BitConstant(index, value, dest_offset)
GFX_MS_ABI void list_set_compute_root_constant(XsCommandList* self, uint32_t index, uint32_t value, uint32_t offset) {
    ensure_recorder(self).cmd_set_root_constants(true, index, offset, 1u, &value);
}
template <bool Compute, uint32_t Kind>
GFX_MS_ABI void list_set_root_view(XsCommandList* self, uint32_t index, uint64_t va) {
    if (__builtin_expect(va != 0 && rt_registry().checking_enabled(), 0))
        rt_registry().on_raw_va_reference(va, Compute ? "SetComputeRootView" : "SetGraphicsRootView", CALLER);
    ensure_recorder(self).cmd_set_root_view(Compute, Kind, index, va);
}

// Slots 47, 48, 50 (PC 43, 44, 46 + 4)
GFX_MS_ABI void list_ia_set_index_buffer(XsCommandList* self, const D3D12IndexBufferView* view) {
    if (__builtin_expect(view != nullptr && view->buffer_location != 0 && rt_registry().checking_enabled(), 0))
        rt_registry().on_raw_va_reference(view->buffer_location, "IASetIndexBuffer", CALLER);
    const D3D12IndexBufferView v = view ? *view : D3D12IndexBufferView{};
    ensure_recorder(self).cmd_ia_set_index_buffer(view != nullptr, v);
}
GFX_MS_ABI void list_ia_set_vertex_buffers(XsCommandList* self, uint32_t start, uint32_t count,
                                           const D3D12VertexBufferView* views) {
    if (views) {
        if (__builtin_expect(rt_registry().checking_enabled(), 0)) {
            const uint64_t rip = CALLER;
            for (uint32_t i = 0; i < count; ++i)
                if (views[i].buffer_location)
                    rt_registry().on_raw_va_reference(views[i].buffer_location, "IASetVertexBuffers", rip);
        }
        ensure_recorder(self).cmd_ia_set_vertex_buffers(start, count, views);
        return;
    }
    // D3D12: pViews == nullptr with NumViews > 0 unbinds [start, start + count). Translator checks start + count <= 32
    // before reading views, so passing kZeroViews safely clears slots or stops loudly on out-of-range counts.
    static constexpr D3D12VertexBufferView kZeroViews[32]{};
    ensure_recorder(self).cmd_ia_set_vertex_buffers(start, count, kZeroViews);
}
// Slot 50 (verified at 0x140033311): CPU handles are read now (D3D12 consumes them at the call).
GFX_MS_ABI void list_om_set_render_targets(XsCommandList* self, uint32_t count, const uint64_t* rtvs,
                                           int32_t single_range, const uint64_t* dsv) {
    const uint32_t n = std::min(count, 8u);
    HostDescriptor hd_rtvs[8]{};
    HostDescriptor hd_dsv{};
    const bool rt_chk = __builtin_expect(rt_registry().checking_enabled(), 0);
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t h = single_range ? rtvs[0] + i * kDescriptorStrideBytes : rtvs[i];
        hd_rtvs[i] = *reinterpret_cast<const HostDescriptor*>(h);
        if (__builtin_expect(rt_chk, 0) && hd_rtvs[i].descriptor_kind() == DescriptorKind::Rtv)
            if (ImageView* v = ctx_of(self->dev).views().lookup(hd_rtvs[i].payload);
                v && v->image && v->image->rt_access_slot != nullptr)
                record_rt_access(self, v->image->rt_access_slot, "OMSetRenderTargets.rtv", CALLER);
    }
    if (dsv) {
        hd_dsv = *reinterpret_cast<const HostDescriptor*>(*dsv);
        if (__builtin_expect(rt_chk, 0) && hd_dsv.descriptor_kind() == DescriptorKind::Dsv)
            if (ImageView* v = ctx_of(self->dev).views().lookup(hd_dsv.payload);
                v && v->image && v->image->rt_access_slot != nullptr)
                record_rt_access(self, v->image->rt_access_slot, "OMSetRenderTargets.dsv", CALLER);
    }
    ensure_recorder(self).cmd_om_set_render_targets(n, hd_rtvs, dsv != nullptr, hd_dsv);
}
// Slot 51 (0x1450a6497: flags in R8D, a byte stencil and a dword rectangle count on the stack)
GFX_MS_ABI void list_clear_dsv(XsCommandList* self, uint64_t dsv, uint32_t flags, float depth, uint8_t stencil,
                               uint32_t num_rects, const D3D12Rect* rects) {
    CmdClearDsv c{};
    c.dsv = *reinterpret_cast<const HostDescriptor*>(dsv);
    if (__builtin_expect(rt_registry().checking_enabled(), 0) && c.dsv.descriptor_kind() == DescriptorKind::Dsv)
        if (ImageView* v = ctx_of(self->dev).views().lookup(c.dsv.payload);
            v && v->image && v->image->rt_access_slot != nullptr)
            record_rt_access(self, v->image->rt_access_slot, "ClearDepthStencilView", CALLER);
    c.clear_flags = flags;
    c.depth = depth;
    c.stencil = stencil;
    c.num_rects = rects ? num_rects : 0;
    c.rects = rects;
    ensure_recorder(self).cmd_clear_dsv(c);
}
// Slot 52 (0x1450a62d8)
GFX_MS_ABI void list_clear_rtv(XsCommandList* self, uint64_t rtv, const float* color, uint32_t num_rects,
                               const D3D12Rect* rects) {
    CmdClearRtv c{};
    c.rtv = *reinterpret_cast<const HostDescriptor*>(rtv);
    if (__builtin_expect(rt_registry().checking_enabled(), 0) && c.rtv.descriptor_kind() == DescriptorKind::Rtv)
        if (ImageView* v = ctx_of(self->dev).views().lookup(c.rtv.payload);
            v && v->image && v->image->rt_access_slot != nullptr)
            record_rt_access(self, v->image->rt_access_slot, "ClearRenderTargetView", CALLER);
    std::memcpy(c.color, color, 16);
    c.num_rects = rects ? num_rects : 0;
    c.rects = rects;
    ensure_recorder(self).cmd_clear_rtv(c);
}
// Slot 61: ExecuteIndirect(signature, max_count, args, args_offset, count_buffer, count_offset)
GFX_MS_ABI void list_execute_indirect(XsCommandList* self, void* sig, uint32_t max_count, void* args, uint64_t args_off,
                                      void* count_buf, uint64_t count_off) {
    XsResource* ar = as_resource(args);
    XsResource* cr = as_resource(count_buf);
    if (__builtin_expect(ar && ar->rt_access_slot != nullptr, 0))
        record_rt_access(self, ar->rt_access_slot, "ExecuteIndirect.args", CALLER);
    if (__builtin_expect(cr && cr->rt_access_slot != nullptr, 0))
        record_rt_access(self, cr->rt_access_slot, "ExecuteIndirect.count", CALLER);
    CmdExecuteIndirect c{};
    c.signature = sig;
    c.max_count = max_count;
    c.arg_address = ar ? ar->gpu_va + args_off : 0;
    c.count_address = cr ? cr->gpu_va + count_off : 0;
    ensure_recorder(self).cmd_execute_indirect(c);
}
// Slot 70 (q23): OMSetDepthBoundsX(min, max) in XMM1/XMM2
GFX_MS_ABI void list_set_depth_bounds(XsCommandList* self, float lo, float hi) {
    ensure_recorder(self).cmd_set_depth_bounds(lo, hi);
}
// Slot 71 (0x144ed46a3): (address, dword value R8D, dword R9D, dword [rsp+0x20])
GFX_MS_ABI void list_write_dword_71(XsCommandList* self, uint64_t address, uint32_t value, uint32_t mode, uint32_t) {
    CmdWriteDword c{};
    c.slot = 71;
    c.address = address;
    c.value = value;
    c.mode = mode;
    ensure_recorder(self).cmd_write_dword(c);
}
// Slot 72 (0x142482b31, 0x1406c6672): Write64BitValueBottomOfPipeX(Destination, UINT64 Value, Flush, Flags).
GFX_MS_ABI void list_write_event_72(XsCommandList* self, uint64_t address, uint64_t value, uint32_t mode,
                                    uint32_t flag) {
    if (flag == 1) {
        CmdWriteTimestamp c{};
        c.address = address;
        ensure_recorder(self).cmd_write_timestamp(c);
    } else if (flag == 0) {
        CmdWriteQword c{};
        c.slot = 72;
        c.address = address;
        c.value = value;
        c.mode = mode;
        ensure_recorder(self).cmd_write_qword(c);
    } else {
        stopf(CALLER, "list slot 72 with flag %u (0 marker and 1 timestamp are read)", flag);
    }
}
// Slot 74 (0x142484b0c): (address, dword selector R8D, qword datum R9, dword flags)
GFX_MS_ABI void list_wait_memory_74(XsCommandList* self, uint64_t address, uint32_t selector, uint64_t datum,
                                    uint32_t flags) {
    CmdWaitMemory c{};
    c.selector = selector;
    c.address = address;
    c.datum = datum;
    c.flags = flags;
    c.caller = CALLER;
    ensure_recorder(self).cmd_wait_memory(c);
}
GFX_MS_ABI void list_set_pipeline_bool_75(XsCommandList* self, uint32_t flag) {
    ensure_recorder(self).cmd_set_pipeline_bool_75(flag & 1u);
}

// Slot 85: CopyTextureRegion(dst location, x, y, z, src location, box)
GFX_MS_ABI void list_copy_texture_region(XsCommandList* self, const D3D12TextureCopyLocation* dst, uint32_t x,
                                         uint32_t y, uint32_t z, const D3D12TextureCopyLocation* src,
                                         const D3D12Box* box) {
    XsResource* dr = as_resource(dst->resource);
    XsResource* sr = as_resource(src->resource);
    if (!dr || !sr)
        stopf(CALLER, "CopyTextureRegion with a null resource");
    auto sub_of = [](const Image* img, const D3D12ResourceDesc& guest_desc, uint32_t mip_offset, uint32_t index,
                     uint32_t& mip, uint32_t& layer, uint32_t* aspect) {
        const uint32_t guest_mips = mip_offset ? std::max<uint32_t>(1u, guest_desc.mip_levels) : img->mips;
        mip = (index % guest_mips) + mip_offset;
        layer = (index / guest_mips) % img->layers;
        const uint32_t plane = index / (guest_mips * img->layers);
        const bool ds = img->aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        if (mip >= img->mips || plane > (ds && (img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 0u))
            stopf(0, "CopyTextureRegion subresource %u outside the texture", index);
        if (aspect)
            *aspect = !ds ? VK_IMAGE_ASPECT_COLOR_BIT
                          : (plane == 1 || !(img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                                                       : VK_IMAGE_ASPECT_DEPTH_BIT);
    };
    if (dst->type == 0 && src->type == 0) {
        uint32_t d_mip_off = 0, s_mip_off = 0;
        bool d_shrunk = false, s_shrunk = false;
        Image* dimg = resolve_copy_texture_image(self, dr, d_mip_off, d_shrunk, CALLER);
        Image* simg = resolve_copy_texture_image(self, sr, s_mip_off, s_shrunk, CALLER);
        if (!dimg || !simg)
            stopf(CALLER, "CopyTextureRegion by subresource index between non-textures");
        if (__builtin_expect(dimg->rt_access_slot != nullptr, 0))
            record_rt_access(self, dimg->rt_access_slot, "CopyTextureRegion.dst", CALLER);
        if (__builtin_expect(simg->rt_access_slot != nullptr, 0))
            record_rt_access(self, simg->rt_access_slot, "CopyTextureRegion.src", CALLER);
        uint32_t dst_mip = 0, dst_layer = 0, src_mip = 0, src_layer = 0, da = 0, sa = 0;
        sub_of(dimg, dr->desc, d_mip_off, dst->subresource_index, dst_mip, dst_layer, &da);
        sub_of(simg, sr->desc, s_mip_off, src->subresource_index, src_mip, src_layer, &sa);
        const uint32_t sw = std::max(1u, simg->width >> src_mip);
        const uint32_t sh = std::max(1u, simg->height >> src_mip);
        const uint32_t sd = std::max(1u, simg->depth >> src_mip);
        const uint32_t cw = box ? box->right - box->left : sw;
        const uint32_t ch = box ? box->bottom - box->top : sh;
        const uint32_t cd = box ? box->back - box->front : sd;
        const uint32_t dw = std::max(1u, dimg->width >> dst_mip);
        const uint32_t dh = std::max(1u, dimg->height >> dst_mip);
        const uint32_t dd = std::max(1u, dimg->depth >> dst_mip);
        const bool is_boxed = (x != 0 || y != 0 || z != 0 || cw < dw || ch < dh || cd < dd);
        uint32_t aux = 0;
        if (d_shrunk)
            aux |= kCopyAuxDstShrunkDesc;
        if (s_shrunk)
            aux |= kCopyAuxSrcShrunkDesc;
        if (is_boxed)
            aux |= kCopyAuxBoxed;
        CmdCopyImage c{};
        c.aux = aux;
        c.dst = dimg;
        c.src = simg;
        c.dst_mip = dst_mip;
        c.dst_layer = dst_layer;
        c.src_mip = src_mip;
        c.src_layer = src_layer;
        if (__builtin_expect(placed_census_enabled(), 0)) {
            auto& census = ctx_of(self->dev).placed_census();
            census.on_exposure(*dimg, kCensusExpResCopyWrite, c.dst_mip + dimg->first_mip, c.dst_mip + dimg->first_mip);
            census.on_exposure(*simg, kCensusExpResCopyRead, c.src_mip + simg->first_mip, c.src_mip + simg->first_mip);
        }
        c.aspects = sa | (da << 16);
        c.dx = int32_t(x), c.dy = int32_t(y), c.dz = int32_t(z);
        c.sx = box ? int32_t(box->left) : 0;
        c.sy = box ? int32_t(box->top) : 0;
        c.sz = box ? int32_t(box->front) : 0;
        c.w = cw;
        c.h = ch;
        c.d = cd;
        ensure_recorder(self).cmd_copy_image(c);
        return;
    }
    const bool to_image = dst->type == 0 && src->type == 1;
    if (!to_image && !(dst->type == 1 && src->type == 0))
        stopf(CALLER, "CopyTextureRegion between two placed footprints");
    const D3D12TextureCopyLocation& img_loc = to_image ? *dst : *src;
    const D3D12TextureCopyLocation& buf_loc = to_image ? *src : *dst;
    XsResource* ir = as_resource(img_loc.resource);
    XsResource* br = as_resource(buf_loc.resource);
    uint32_t i_mip_off = 0;
    bool i_shrunk = false;
    Image* iimg = resolve_copy_texture_image(self, ir, i_mip_off, i_shrunk, CALLER);
    if (!iimg || !br || br->kind != ResourceKind::Buffer)
        stopf(CALLER, "CopyTextureRegion footprint side is not a buffer or image side not a texture");
    if (__builtin_expect(iimg->rt_access_slot != nullptr, 0))
        record_rt_access(self, iimg->rt_access_slot,
                         to_image ? "CopyTextureRegion.to_img" : "CopyTextureRegion.from_img", CALLER);
    if (__builtin_expect(br->rt_access_slot != nullptr, 0))
        record_rt_access(self, br->rt_access_slot, "CopyTextureRegion.buf", CALLER);
    const D3D12SubresourceFootprint& fp = buf_loc.placed_footprint.footprint;
    uint32_t mip = 0, layer = 0, aspect = 0;
    sub_of(iimg, ir->desc, i_mip_off, img_loc.subresource_index, mip, layer, &aspect);
    const uint32_t cw = box ? box->right - box->left : fp.width;
    const uint32_t ch = box ? box->bottom - box->top : fp.height;
    const uint32_t cd = box ? box->back - box->front : std::max(1u, fp.depth);
    const int32_t ix = to_image ? int32_t(x) : (box ? int32_t(box->left) : 0);
    const int32_t iy = to_image ? int32_t(y) : (box ? int32_t(box->top) : 0);
    const int32_t iz = to_image ? int32_t(z) : (box ? int32_t(box->front) : 0);
    const uint32_t mw = std::max(1u, iimg->width >> mip);
    const uint32_t mh = std::max(1u, iimg->height >> mip);
    const uint32_t md = std::max(1u, iimg->depth >> mip);
    const bool is_boxed = (ix != 0 || iy != 0 || iz != 0 || cw < mw || ch < mh || cd < md);
    uint32_t aux = 0;
    if (i_shrunk)
        aux |= kCopyAuxDstShrunkDesc;
    if (is_boxed)
        aux |= kCopyAuxBoxed;
    if (to_image) {
        if (box && (box->left || box->top || box->front))
            stopf(CALLER, "CopyTextureRegion from a footprint with a non-zero box origin");
    } else {
        if (x || y || z)
            stopf(CALLER, "CopyTextureRegion into a footprint at a non-zero offset");
    }
    CmdCopyBufferImage c{};
    c.aux = aux;
    c.image = iimg;
    c.mip = mip;
    c.layer = layer;
    c.aspect = aspect;
    if (__builtin_expect(placed_census_enabled(), 0))
        ctx_of(self->dev).placed_census().on_exposure(*iimg, to_image ? kCensusExpResCopyWrite : kCensusExpResCopyRead,
                                                      c.mip + iimg->first_mip, c.mip + iimg->first_mip);
    c.buffer_address = br->gpu_va + buf_loc.placed_footprint.offset;
    c.buffer_row_pitch = fp.row_pitch;
    c.buffer_format = fp.format;
    c.buffer_width = fp.width;
    c.buffer_height = fp.height;
    c.buffer_depth = std::max(1u, fp.depth);
    c.x = ix;
    c.y = iy;
    c.z = iz;
    c.w = cw;
    c.h = ch;
    c.d = cd;
    ensure_recorder(self).cmd_copy_buffer_image(to_image, c);
}
// Slot 62 (0x140979699, q64): CopyMemoryToMemory(dst_va, src_va, bytes, flags).
GFX_MS_ABI void list_copy_memory_62(XsCommandList* self, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                                    uint32_t flags) {
    const uint64_t rip = CALLER;
    if (dst_va)
        rt_registry().on_raw_va_reference(dst_va, "CopyMemory.dst", rip);
    if (src_va)
        rt_registry().on_raw_va_reference(src_va, "CopyMemory.src", rip);
    ensure_recorder(self).cmd_copy_memory(dst_va, src_va, bytes, flags, rip);
}
// Slot 86: CopyResource(dst, src, flags)
GFX_MS_ABI void list_copy_resource(XsCommandList* self, void* dst, void* src, uint32_t flags) {
    XsResource* d = as_resource(dst);
    XsResource* s = as_resource(src);
    if (!d || !s)
        stopf(CALLER, "CopyResource with a null resource");
    if (d == s && flags == 0x10u && d->kind == ResourceKind::Texture &&
        (d->image.load(std::memory_order_acquire) || d->lazy_placed)) {
        // In-place console metadata/HTILE decompress: preserve execution/memory ordering without an overlapping copy.
        CmdBarrier b{};
        ensure_recorder(self).cmd_barrier(b);
        return;
    }
    if (flags != 0 || d == s) {
        stopf(CALLER, "CopyResource(dst=0x%llx, src=0x%llx, flags=0x%x): %s",
              static_cast<unsigned long long>(d->gpu_va), static_cast<unsigned long long>(s->gpu_va), flags,
              d == s ? "same-resource operation is not an ordinary Vulkan copy"
                     : "non-zero CopyResource flags are not understood");
    }
    if (d->kind == ResourceKind::Texture && s->kind == ResourceKind::Texture) {
        uint32_t d_mip_off = 0, s_mip_off = 0;
        bool d_shrunk = false, s_shrunk = false;
        Image* dimg = resolve_copy_texture_image(self, d, d_mip_off, d_shrunk, CALLER);
        Image* simg = resolve_copy_texture_image(self, s, s_mip_off, s_shrunk, CALLER);
        if (!dimg || !simg)
            stopf(CALLER, "CopyResource between textures without backing images");
        if (__builtin_expect(dimg->rt_access_slot != nullptr, 0))
            record_rt_access(self, dimg->rt_access_slot, "CopyResource.dst", CALLER);
        if (__builtin_expect(simg->rt_access_slot != nullptr, 0))
            record_rt_access(self, simg->rt_access_slot, "CopyResource.src", CALLER);
        if (__builtin_expect(placed_census_enabled(), 0)) {
            auto& census = ctx_of(self->dev).placed_census();
            census.on_exposure(*dimg, kCensusExpResCopyWrite, dimg->first_mip,
                               dimg->mips ? dimg->first_mip + dimg->mips - 1u : dimg->first_mip);
            census.on_exposure(*simg, kCensusExpResCopyRead, simg->first_mip,
                               simg->mips ? simg->first_mip + simg->mips - 1u : simg->first_mip);
        }
        uint32_t aux = kCopyAuxWholeResource;
        if (d_shrunk)
            aux |= kCopyAuxDstShrunkDesc;
        if (s_shrunk)
            aux |= kCopyAuxSrcShrunkDesc;
        CmdCopyImage c{};
        c.aux = aux;
        c.dst = dimg;
        c.src = simg;
        ensure_recorder(self).cmd_copy_image(c);
    } else if (d->kind == ResourceKind::Buffer && s->kind == ResourceKind::Buffer) {
        if (__builtin_expect(d->rt_access_slot != nullptr, 0))
            record_rt_access(self, d->rt_access_slot, "CopyResource.buf_dst", CALLER);
        if (__builtin_expect(s->rt_access_slot != nullptr, 0))
            record_rt_access(self, s->rt_access_slot, "CopyResource.buf_src", CALLER);
        ensure_recorder(self).cmd_copy_buffer_region(d->gpu_va, s->gpu_va, std::min(d->bytes, s->bytes));
    } else {
        stopf(CALLER, "CopyResource between a buffer and a texture");
    }
}
GFX_MS_ABI void list_clear_batch_scope_101(XsCommandList* self, uint32_t /*tag*/, uint32_t enable) {
    ensure_recorder(self).cmd_clear_batch_scope_101(enable);
}
GFX_MS_ABI void list_set_shading_rate_126(XsCommandList* self, uint32_t rate, const uint32_t* combiners) {
    ensure_recorder(self).cmd_set_shading_rate(rate, combiners ? combiners[0] : 0u, combiners ? combiners[1] : 0u);
}
GFX_MS_ABI void list_set_vrs_image_127(XsCommandList* self, void* resource) {
    if (XsResource* vr = as_resource(resource))
        if (Image* vimg = vr->image.load(std::memory_order_acquire);
            vimg && __builtin_expect(vimg->rt_access_slot != nullptr, 0))
            record_rt_access(self, vimg->rt_access_slot, "RSSetShadingRateImage", CALLER);
    ensure_recorder(self).cmd_set_shading_rate_image(resource);
}
// Slot 129 (+0x408, 0x14555e799): DispatchMesh(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ).
GFX_MS_ABI void list_dispatch_mesh_129(XsCommandList* self, uint32_t x, uint32_t y, uint32_t z) {
    ensure_recorder(self).cmd_dispatch_mesh(x, y, z);
}
template <bool Is131>
GFX_MS_ABI void list_config_words(XsCommandList* self, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    const uint64_t q[4] = {a, b, c, d};
    ensure_recorder(self).cmd_list_config_sync(Is131, q);
}
GFX_MS_ABI void list_set_sample_mask_142(XsCommandList* self, uint64_t mask) {
    ensure_recorder(self).cmd_set_sample_mask(mask);
    if (self->last_gfx_pso && mask != replicate_sample_mask_quad(self->last_gfx_static_sample_mask))
        start_quad_sample_mask_pipeline(self->last_gfx_pso);
}
GFX_MS_ABI uint32_t list_release(XsCommandList* self) {
    return release_delete(self);
}

const std::array<void*, 192>& list_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameList, 192>();
        t[1] = reinterpret_cast<void*>(&add_ref<XsCommandList>);
        t[2] = reinterpret_cast<void*>(&list_release);
        t[9] = reinterpret_cast<void*>(&list_close);
        t[10] = reinterpret_cast<void*>(&list_reset_pc);
        t[12] = reinterpret_cast<void*>(&list_draw_instanced);
        t[13] = reinterpret_cast<void*>(&list_draw_indexed);
        t[14] = reinterpret_cast<void*>(&list_dispatch);
        t[15] = reinterpret_cast<void*>(&list_copy_buffer_region);
        t[20] = reinterpret_cast<void*>(&list_ia_set_topology);
        t[21] = reinterpret_cast<void*>(&list_rs_set_viewports);
        t[22] = reinterpret_cast<void*>(&list_rs_set_scissors);
        t[23] = reinterpret_cast<void*>(&list_om_set_blend_factor);
        t[24] = reinterpret_cast<void*>(&list_om_set_stencil_ref);
        t[25] = reinterpret_cast<void*>(&list_set_pipeline_state);
        t[26] = reinterpret_cast<void*>(&list_resource_barrier);
        t[28] = reinterpret_cast<void*>(&list_begin_query);
        t[29] = reinterpret_cast<void*>(&list_end_query);
        t[30] = reinterpret_cast<void*>(&list_resolve_query);
        t[32] = reinterpret_cast<void*>(&list_set_descriptor_heaps);
        t[33] = reinterpret_cast<void*>(&list_set_compute_root_sig);
        t[34] = reinterpret_cast<void*>(&list_set_graphics_root_sig);
        t[35] = reinterpret_cast<void*>(&list_set_root_table<true>);
        t[36] = reinterpret_cast<void*>(&list_set_root_table<false>);
        t[37] = reinterpret_cast<void*>(&list_set_compute_root_constant);
        t[39] = reinterpret_cast<void*>(&list_set_root_constants<true>);
        t[40] = reinterpret_cast<void*>(&list_set_root_constants<false>);
        t[43] = reinterpret_cast<void*>(&list_set_root_view<true, 1>);
        t[44] = reinterpret_cast<void*>(&list_set_root_view<false, 1>);
        t[45] = reinterpret_cast<void*>(&list_set_root_view<true, 2>);
        t[46] = reinterpret_cast<void*>(&list_set_root_view<false, 2>);
        t[47] = reinterpret_cast<void*>(&list_ia_set_index_buffer);
        t[48] = reinterpret_cast<void*>(&list_ia_set_vertex_buffers);
        t[50] = reinterpret_cast<void*>(&list_om_set_render_targets);
        t[51] = reinterpret_cast<void*>(&list_clear_dsv);
        t[52] = reinterpret_cast<void*>(&list_clear_rtv);
        t[61] = reinterpret_cast<void*>(&list_execute_indirect);
        t[62] = reinterpret_cast<void*>(&list_copy_memory_62);
        t[70] = reinterpret_cast<void*>(&list_set_depth_bounds);
        t[71] = reinterpret_cast<void*>(&list_write_dword_71);
        t[72] = reinterpret_cast<void*>(&list_write_event_72);
        t[74] = reinterpret_cast<void*>(&list_wait_memory_74);
        t[75] = reinterpret_cast<void*>(&list_set_pipeline_bool_75);
        t[80] = reinterpret_cast<void*>(&list_dispatch_ex_80);
        t[85] = reinterpret_cast<void*>(&list_copy_texture_region);
        t[86] = reinterpret_cast<void*>(&list_copy_resource);
        t[101] = reinterpret_cast<void*>(&list_clear_batch_scope_101);
        t[126] = reinterpret_cast<void*>(&list_set_shading_rate_126);
        t[127] = reinterpret_cast<void*>(&list_set_vrs_image_127);
        t[129] = reinterpret_cast<void*>(&list_dispatch_mesh_129);
        t[131] = reinterpret_cast<void*>(&list_config_words<true>);
        t[132] = reinterpret_cast<void*>(&list_config_words<false>);
        t[139] = reinterpret_cast<void*>(&list_reset_console);
        t[142] = reinterpret_cast<void*>(&list_set_sample_mask_142);
        t[146] = reinterpret_cast<void*>(&list_barrier);
        t[148] = reinterpret_cast<void*>(&list_upload_allocate_148);
        return t;
    }();
    return vt;
}

} // namespace xs_detail

using namespace xs_detail;

void note_card_copy_back(void* com_list, uint64_t game_gpu_va, uint64_t bytes) {
    if (com_list && game_gpu_va && bytes)
        ensure_recorder(static_cast<XsCommandList*>(com_list)).cmd_copy_back(game_gpu_va, bytes);
}
void note_card_writes(void* com_list, uint64_t game_gpu_va, uint64_t bytes) {
    if (com_list && game_gpu_va && bytes)
        ensure_recorder(static_cast<XsCommandList*>(com_list)).cmd_note_card_writes(game_gpu_va, bytes);
}

void record_qword_write(void* com_list, uint64_t game_gpu_va, uint64_t value) {
    if (!com_list || !game_gpu_va)
        return;
    CmdWriteQword c{};
    c.address = game_gpu_va;
    c.value = value;
    ensure_recorder(static_cast<XsCommandList*>(com_list)).cmd_write_qword(c);
}

void record_rt_build(void* com_list, RtBuildDesc desc) {
    auto* dev = active_device();
    if (!com_list || !dev || !dev->supports_native_rt())
        return;
    ensure_recorder(static_cast<XsCommandList*>(com_list)).cmd_rt_op(RtOpPayload::make_build(std::move(desc)));
}

void record_rt_rebuild_from_geometry(void* com_list, RtBuildDesc desc) {
    auto* dev = active_device();
    if (!com_list || !dev || !dev->supports_native_rt())
        return;
    ensure_recorder(static_cast<XsCommandList*>(com_list))
        .cmd_rt_op(RtOpPayload::make_rebuild_from_geometry(std::move(desc)));
}

void record_rt_copy(void* com_list, RtCopyDesc desc) {
    auto* dev = active_device();
    if (!com_list || !dev || !dev->supports_native_rt())
        return;
    ensure_recorder(static_cast<XsCommandList*>(com_list)).cmd_rt_op(RtOpPayload::make_copy(desc));
}

bool record_dlss_evaluate(void* com_list, DlssEvaluateDesc desc) {
    auto* dev = active_device();
    if (!com_list || !dev || !dev->dlss_sr_active())
        return false;
    if (!desc.color || !desc.depth || !desc.motion_vectors || !desc.output)
        return false;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    ensure_recorder(l).cmd_dlss_evaluate(desc);
    return true;
}

bool record_dlss_rr_capture(void* com_list, DlssRrCaptureDesc desc) {
    auto* dev = active_device();
    if (!com_list || !dev || !dev->dlss_sr_active() || !dev->dlss_rr_available() || !dev->config().dlss_rr)
        return false;
    if (!desc.gbuf0_albedo || !desc.gbuf1_normal_rough || !desc.gbuf2_specular || !desc.depth)
        return false;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    desc.kind = DlssRrCaptureDesc::Kind::RrGbufferAndHitDist;
    ensure_recorder(l).cmd_dlss_rr_capture(desc);
    return true;
}

bool record_dlss_fg_hudless_capture(void* com_list, Image* display_buf, const DlssHudlessHdrParams* hdr) {
    auto* dev = active_device();
    if (!com_list || !display_buf || !dev || !dev->dlss_fg_active())
        return false;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    DlssRrCaptureDesc desc{};
    desc.kind = DlssRrCaptureDesc::Kind::FgHudless;
    desc.source = display_buf;
    if (hdr && hdr->enabled)
        desc.hdr = *hdr;
    ensure_recorder(l).cmd_dlss_rr_capture(desc);
    return true;
}

bool record_dlss_nr_evaluate(void* com_list, Image* display_buf, const DlssHudlessHdrParams* hdr) {
    auto* dev = active_device();
    if (!com_list || !display_buf || !dev || !dev->dlss_nr_active())
        return false;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    DlssRrCaptureDesc desc{};
    desc.kind = DlssRrCaptureDesc::Kind::NrEvaluate;
    desc.source = display_buf;
    if (hdr && hdr->enabled)
        desc.hdr = *hdr;
    ensure_recorder(l).cmd_dlss_rr_capture(desc);
    return true;
}

bool record_dlss_rr_pre_transp_capture(void* com_list, Image* hdr_color) {
    auto* dev = active_device();
    if (!com_list || !hdr_color || !dev || !dev->dlss_sr_active() || !dev->config().display.dlss_rr_pretransp) {
        return false;
    }
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    DlssRrCaptureDesc desc{};
    desc.kind = DlssRrCaptureDesc::Kind::RrPreTransparency;
    desc.source = hdr_color;
    ensure_recorder(l).cmd_dlss_rr_capture(desc);
    return true;
}

bool record_rt_local_shadow_unpack(void* com_list, Image* src_6bit, Image* dst_8bit, Image* prim_tilemap,
                                   Image* sec_tilemap, Image* sec_atlas) {
    auto* dev = active_device();
    if (!com_list || !src_6bit || !dst_8bit || src_6bit == dst_8bit || !dev)
        return false;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open)
        return false;
    if (src_6bit->samples != 1 || dst_8bit->samples != 1 || src_6bit->format != VK_FORMAT_R8_UINT ||
        dst_8bit->format != VK_FORMAT_R8_UINT || src_6bit->width == 0 || src_6bit->height == 0 ||
        dst_8bit->width < src_6bit->width || dst_8bit->height < src_6bit->height) {
        return false;
    }
    if (prim_tilemap || sec_tilemap || sec_atlas) {
        if (!prim_tilemap || !sec_tilemap || !sec_atlas || prim_tilemap == sec_tilemap || prim_tilemap->samples != 1 ||
            sec_tilemap->samples != 1 || sec_atlas->samples != 1 || prim_tilemap->format != VK_FORMAT_R32_UINT ||
            sec_tilemap->format != VK_FORMAT_R32_UINT || sec_atlas->format != VK_FORMAT_R8_UINT ||
            prim_tilemap->width == 0 || prim_tilemap->height == 0 || sec_tilemap->width < prim_tilemap->width ||
            sec_tilemap->height < prim_tilemap->height || sec_atlas->width < src_6bit->width ||
            sec_atlas->height < src_6bit->height) {
            prim_tilemap = nullptr;
            sec_tilemap = nullptr;
            sec_atlas = nullptr;
        }
    }
    ensure_recorder(l).cmd_rt_local_shadow_unpack(src_6bit, dst_8bit, prim_tilemap, sec_tilemap, sec_atlas);
    return true;
}

void set_root_table_dedup_enabled_for_test(bool enabled) noexcept {
    g_root_table_dedup_enabled = enabled;
}
void list_root_table_dedup_stats_for_test(void* com_list, uint64_t& out_emitted, uint64_t& out_suppressed) noexcept {
    const auto* l = static_cast<const XsCommandList*>(com_list);
    out_emitted = l ? l->root_table_dedup.emitted : 0;
    out_suppressed = l ? l->root_table_dedup.suppressed : 0;
}

void set_guest_context_pass_id_reader(GuestContextPassIdReader fn) noexcept {
    g_guest_ctx_pass_reader.store(fn, std::memory_order_release);
}

void set_command_list_render_pass_id(void* com_list, uint32_t pass_id) noexcept {
    if (auto* l = static_cast<XsCommandList*>(com_list)) {
        l->render_pass_id = pass_id;
        if (l->open) {
            if (!l->recorder_begun || !l->recorder || !l->recorder->has_any_commands()) {
                l->initial_render_pass_id = pass_id;
            } else if (diag::tl::enabled(diag::tl::Ch::gpu_op) || rt_registry().checking_enabled()) {
                ensure_recorder(l).cmd_set_render_pass_id(uint16_t(pass_id));
            }
        }
    }
}

uint32_t command_list_render_pass_id_for_test(const void* com_list) noexcept {
    const auto* l = static_cast<const XsCommandList*>(com_list);
    return l ? l->render_pass_id : UINT32_MAX;
}

uint32_t resolve_reset_render_pass_id_for_test(uint32_t list_type, void* alloc_cb, void* alloc_cb_ctx) noexcept {
    return read_owner_ctx_pass_id(owner_ctx_for_reset(list_type, alloc_cb, alloc_cb_ctx), list_type);
}

void* record_raw_texture_readback(void* com_list, uint64_t guest_readback, void* com_resource, uint64_t src_va,
                                  uint64_t byte_size, uint32_t mip, uint64_t caller, bool* out_cpu_authoritative) {
    if (out_cpu_authoritative)
        *out_cpu_authoritative = false;
    if (!com_list || !guest_readback)
        return nullptr;
    auto* l = static_cast<XsCommandList*>(com_list);
    if (!l->open || !l->dev || !l->dev->ctx) {
        DIAG(gpu_texture_readback_fallback,
             "kind=closed_list rb=0x%" PRIx64 " res=0x%" PRIx64 " va=0x%" PRIx64 " bytes=%" PRIu64 " caller=0x%" PRIx64,
             guest_readback, reinterpret_cast<uint64_t>(com_resource), src_va, byte_size, caller);
        return nullptr;
    }
    VkDeviceContext& ctx = *l->dev->ctx;
    uint32_t readback_mip_mask = ~0u;
    uint64_t streamed_base_va = 0;
    bool release_img = false;
    Image* img = nullptr;
    if (com_resource) {
        uint32_t mip_off = 0;
        bool shrunk = false;
        img = resolve_copy_texture_image(l, as_resource(com_resource), mip_off, shrunk, caller);
    }
    if (!img && src_va) {
        if (ctx.streamed_textures()) {
            img = ctx.streamed_textures()->find_image_by_backing_va(src_va, byte_size ? byte_size : 1u,
                                                                    readback_mip_mask, streamed_base_va);
        }
        if (!img) {
            readback_mip_mask = ~0u;
            streamed_base_va = 0;
            img = ctx.find_placed_or_guest_image(src_va);
        }
        release_img = (img != nullptr);
    }
    if (!img) {
        // Static CPU-resident streamed disk textures (e.g. wind-field BC7 textures sampled by sub_14514f550) have no
        // D3D12 resource and no GPU render-target VkImage: their authoritative bytes already live in CPU-readable
        // streaming arena memory at `rb->sample_data`, so no GPU transfer is required.
        if (!com_resource && src_va != 0 && !rt_registry().is_pool_va(src_va) &&
            ctx.gpu_memory().classification_of(src_va).row != memory::Row::VideoOnly) {
            if (out_cpu_authoritative)
                *out_cpu_authoritative = true;
            return nullptr;
        }
        DIAG(gpu_texture_readback_fallback,
             "kind=image_not_found rb=0x%" PRIx64 " res=0x%" PRIx64 " va=0x%" PRIx64 " bytes=%" PRIu64
             " caller=0x%" PRIx64,
             guest_readback, reinterpret_cast<uint64_t>(com_resource), src_va, byte_size, caller);
        return nullptr;
    }
    // A read-only CPU-sourced sampled texture (never attached as RT/DSV/UAV) already has its authoritative bytes in
    // guest CPU memory; skip the unnecessary GPU->host round-trip and preserve `rb->sample_data`.
    if (!com_resource && img->contents_from_guest.load(std::memory_order_acquire) &&
        (img->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_STORAGE_BIT)) == 0) {
        if (release_img)
            img->release();
        if (out_cpu_authoritative)
            *out_cpu_authoritative = true;
        return nullptr;
    }
    const uint64_t alloc_bytes = compute_resource_allocation_info(img->xg_desc).size_in_bytes;
    const uint64_t required_bytes = std::max(byte_size, alloc_bytes);
    if (required_bytes == 0) {
        if (release_img)
            img->release();
        return nullptr;
    }
    if (streamed_base_va == 0) {
        if (img->mips > 1 && mip < img->mips && img->first_mip + mip < 32u)
            readback_mip_mask = 1u << (img->first_mip + mip);
        else
            readback_mip_mask = ~0u;
    }
    const uint64_t src_offset = (streamed_base_va != 0 && src_va > streamed_base_va) ? (src_va - streamed_base_va) : 0;
    auto lease = ctx.texture_readbacks().begin_copy(guest_readback, required_bytes);
    if (!lease.buffer) {
        if (release_img)
            img->release();
        return nullptr;
    }
    void* const cpu_ptr = lease.buffer->cpu_ptr();
    ensure_recorder(l).cmd_texture_readback(img, std::move(lease.buffer), lease.gen, readback_mip_mask, src_offset,
                                            caller);
    if (release_img)
        img->release();
    return cpu_ptr;
}

bool wait_raw_texture_readback(uint64_t guest_readback) {
    VkDeviceContext* dev = active_device();
    if (!dev)
        return true;
    return dev->texture_readbacks().wait_ready(guest_readback, dev);
}

void release_raw_texture_readback(uint64_t guest_readback) {
    if (VkDeviceContext* dev = active_device())
        dev->texture_readbacks().release(guest_readback);
}

} // namespace host::gfx
