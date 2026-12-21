// Console textures over video memory into their images: the GPU detile (gpu_detile.h) at the refresh of stale images
// (execute), for textures whose tiled bytes live on the card (the streaming arena's GPU alias, slot 2's resource heap,
// and video-only memory). The submission that carries it waits on GPU memory's flush, so the uploads come first.
//
// Companion translation units:
//   - vk_detile_diag.cpp: checking-mode GPU-vs-CPU spot-checker, paged-detile invariant checks, and texture audit
//   - vk_detile_retile.cpp: GPU-to-CPU console-layout retile readback & async submission-tail readbacks
//   - vk_detile_cpu_map.cpp: CPU-mapped card-written texture tracking, HostHeap direct-VA maps, & unmap disarm

#include <algorithm>
#include <cstdio>

#include "diag/diag.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/gfx_auditor.h"
#include "gfx/runtime_invariants.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_detile_internal.h"
#include "gfx/xg_layout.h"
#include "mem/xmem.h"
#include "os/clock.h"

namespace host::gfx {

namespace {

struct PreparedDetileEntryMeta {
    uint64_t range_bytes = 0;
    uint64_t filled_ns = 0;
};

struct PreparedBufferCopySpan {
    VkImage image = VK_NULL_HANDLE;
    uint32_t first = 0;
    uint32_t count = 0;
};

struct PreparedDetileTls {
    const VkDeviceContext* owner = nullptr;
    VkDeviceAddress jobs_addr[2] = {0, 0};
    size_t set_size[2] = {0, 0};
    std::vector<PreparedDetileEntryMeta> meta[2];
    std::vector<PreparedBufferCopySpan> copy_spans;
    std::vector<VkBufferImageCopy> copy_regions;

    // Reusable scratch for prepare_fixup_detiles() (keeps selected_pages vector capacities warm across batches).
    std::vector<memory::DetilePageRequest> paged_reqs;
    struct PagedTarget {
        int storage = 0;
        size_t idx = 0;
        Image* img = nullptr;
        uint32_t mask = 0;
        uint64_t origin = 0;
    };
    std::vector<PagedTarget> paged_targets;
    std::vector<uint8_t> is_arena_alias[2];
    std::vector<DetileSourceKind> audit_src_kind[2];
    std::vector<uint8_t> audit_page_buf;
    struct MissingDetileView {
        size_t out_idx = 0;
        size_t vidx = 0;
        uint32_t mip = 0;
        uint32_t eff_layer = 0;
        uint32_t bpe = 0;
        bool volume = false;
        VkImageView created = VK_NULL_HANDLE;
    };
    std::vector<MissingDetileView> missing_views;
    std::vector<VkImageView> dup_views;
    std::vector<VkImageViewUsageCreateInfo> heap_view_usages;
    std::vector<VkImageViewCreateInfo> heap_view_cis;
};

thread_local PreparedDetileTls g_detile_tls{};

struct FillStatsBatch {
    uint64_t submit_ns = 0;
    uint64_t total_n = 0;
    uint64_t cause_n[4]{};
    uint64_t cause_sum_f2s[4]{};
    uint64_t cause_max_f2s[4]{};
    uint64_t f2m_n = 0;
    uint64_t f2m_sum = 0;
    uint64_t f2m_max = 0;
    uint64_t mbf_n = 0;
    uint64_t m2s_n = 0;
    uint64_t m2s_sum = 0;
    uint64_t m2s_max = 0;
};

// Counts how many cold storage VkImageViews a direct-detile image needs for the mips selected by `mask`.
// Returns 0 lock-free when detile_views_ready is already set; uses a lock-free count on never-detiled images.
uint32_t count_missing_detile_views(Image* img, uint32_t mask) {
    if (!img || !img->direct_detile || img->detile_views_ready.load(std::memory_order_acquire))
        return 0;
    const uint32_t first_mip = img->first_mip;
    const uint32_t mips = std::max(1u, img->mips);
    const bool volume = img->type == VK_IMAGE_TYPE_3D || img->xg_desc.dimension == 4u;
    const uint32_t layers = volume ? 1u : std::max(1u, img->layers);
    uint32_t selected_mips = 0;
    uint32_t selected_mask = 0;
    for (uint32_t rel = 0; rel < mips; ++rel) {
        const uint32_t full = first_mip + rel;
        if (full < 32u && (mask & (1u << full)) == 0u)
            continue;
        ++selected_mips;
        if (rel < 32u)
            selected_mask |= (1u << rel);
    }
    if (!selected_mips)
        return 0;
    if (!img->detiled_once.load(std::memory_order_acquire))
        return selected_mips * layers;
    std::lock_guard<std::mutex> lk(img->views_mutex);
    if (img->detile_views.empty())
        return selected_mips * layers;
    uint32_t missing = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t rel = 0; rel < mips; ++rel) {
            if (rel < 32u && (selected_mask & (1u << rel)) == 0u)
                continue;
            const size_t idx = static_cast<size_t>(l) * mips + rel;
            if (idx >= img->detile_views.size() || img->detile_views[idx] == VK_NULL_HANDLE)
                ++missing;
        }
    }
    return missing;
}

} // namespace

bool VkDeviceContext::detiled_on_gpu(const Image* img) const {
    if (img->samples > 1)
        return false; // refresh_guest_image_locked stops on it by name
    const memory::Classification cls = gpu_memory_.classification_of(img->guest_va);
    return cls.arena_alias || cls.row == memory::Row::VideoOnly || cls.resource_heap;
}

uint32_t VkDeviceContext::xg_dirty_mip_mask(const Image& img,
                                            const std::vector<std::pair<uint64_t, uint64_t>>& changed) {
    if (!img.guest_va || !img.guest_bytes || changed.empty())
        return 0;
    const XgLayoutSpans& ls = img.xg_spans;
    if (ls.spans.empty() || !ls.layout_mips || ls.layout_mips > 32u)
        return ~0u;
    const uint64_t layout_va = img.guest_va - img.guest_layout_offset;
    uint32_t mask = 0;
    // `changed` is sorted and coalesced (GpuMemory::flush): a span overlaps a range only if the last range starting at
    // or before it reaches into it, or the next one starts inside it.
    for (const XgMipSpan& sp : ls.spans) {
        if (sp.mip < img.first_mip || (mask & (1u << sp.mip)))
            continue;
        const uint64_t sb = layout_va + sp.begin;
        const uint64_t se = layout_va + sp.end;
        auto it = std::upper_bound(changed.begin(), changed.end(), sb,
                                   [](uint64_t v, const std::pair<uint64_t, uint64_t>& r) { return v < r.first; });
        const bool before = it != changed.begin() && std::prev(it)->first + std::prev(it)->second > sb;
        if (before || (it != changed.end() && it->first < se))
            mask |= (1u << sp.mip);
    }
    return mask;
}

std::pair<uint64_t, uint64_t> VkDeviceContext::xg_mip_mask_byte_range(const Image& img, uint32_t mip_mask) {
    if (!img.guest_va || !img.guest_bytes || mip_mask == ~0u || mip_mask == 0u || img.mips <= 1)
        return {img.guest_va, img.guest_bytes};
    const XgLayoutSpans& ls = img.xg_spans;
    if (ls.spans.empty() || !ls.layout_mips || ls.layout_mips > 32u)
        return {img.guest_va, img.guest_bytes};
    const uint64_t layout_va = img.guest_va - img.guest_layout_offset;
    uint64_t lo = UINT64_MAX, hi = 0;
    for (const XgMipSpan& sp : ls.spans) {
        if (sp.mip < img.first_mip || (mip_mask & (1u << sp.mip)) == 0u)
            continue;
        lo = std::min(lo, layout_va + sp.begin);
        hi = std::max(hi, layout_va + sp.end);
    }
    if (lo >= hi)
        return {img.guest_va, img.guest_bytes};
    lo = std::max(lo, img.guest_va);
    hi = std::min(hi, img.guest_va + img.guest_bytes);
    if (lo >= hi)
        return {img.guest_va, img.guest_bytes};
    return {lo, hi - lo};
}

void VkDeviceContext::set_detile_plan_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> lk(test_seams_.detile_hook_mutex);
    test_seams_.detile_plan_hook = std::move(hook);
}

bool VkDeviceContext::try_lock_q0_submit_for_test() {
    if (q0_submit_mutex_.try_lock()) {
        q0_submit_mutex_.unlock();
        return true;
    }
    return false;
}

void VkDeviceContext::precreate_detile_views(Image* img) {
    if (!img || !img->direct_detile || !img->image || img->detile_views_ready.load(std::memory_order_acquire))
        return;
    ensure_detiler();
    if (detiler_.descriptor_heap_enabled()) {
        // Descriptor-heap detile writes storage descriptors directly into a timeline-retired ring with zero VkImageView
        // handles, so there is nothing to precreate on the Image.
        img->detile_views_ready.store(true, std::memory_order_release);
        return;
    }
    const uint32_t bpe = format_metrics(img->dxgi_format).bytes_per_element;
    if (bpe != 1u && bpe != 2u && bpe != 4u && bpe != 8u && bpe != 16u)
        return;
    const bool volume = img->type == VK_IMAGE_TYPE_3D;
    const uint32_t mips = std::max(1u, img->mips);
    const uint32_t layers = volume ? 1u : std::max(1u, img->layers);
    const size_t total = static_cast<size_t>(layers) * mips;
    std::lock_guard<std::mutex> lk(img->views_mutex);
    if (img->detile_views_ready.load(std::memory_order_relaxed))
        return;
    if (img->detile_views.size() < total)
        img->detile_views.resize(total, VK_NULL_HANDLE);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t mip = 0; mip < mips; ++mip) {
            const size_t idx = static_cast<size_t>(layer) * mips + mip;
            if (img->detile_views[idx] != VK_NULL_HANDLE)
                continue;
            const VkImageView v = detiler_.create_storage_view(img->image, volume, bpe, mip, layer);
            if (v == VK_NULL_HANDLE)
                return; // fall back to lazy creation if a view cannot be precreated
            img->detile_views[idx] = v;
            detile_view_creates_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    img->detile_views_ready.store(true, std::memory_order_release);
}

VkImageView VkDeviceContext::get_or_create_detile_view(Image* img, bool volume, uint32_t bytes_per_element,
                                                       uint32_t mip, uint32_t layer) {
    const uint32_t eff_layer = volume ? 0u : layer;
    const uint32_t mips = std::max(1u, img->mips);
    const size_t idx = static_cast<size_t>(eff_layer) * mips + mip;
    if (img->detile_views_ready.load(std::memory_order_acquire) && idx < img->detile_views.size() &&
        img->detile_views[idx] != VK_NULL_HANDLE) {
        detile_view_reuses_.fetch_add(1, std::memory_order_relaxed);
        return img->detile_views[idx];
    }
    {
        std::lock_guard<std::mutex> lk(img->views_mutex);
        if (idx < img->detile_views.size() && img->detile_views[idx] != VK_NULL_HANDLE) {
            detile_view_reuses_.fetch_add(1, std::memory_order_relaxed);
            return img->detile_views[idx];
        }
    }
    // Run vkCreateImageView OUTSIDE img->views_mutex so concurrent render-thread view lookups never stall.
    const VkImageView created = detiler_.create_storage_view(img->image, volume, bytes_per_element, mip, eff_layer);
    if (created == VK_NULL_HANDLE)
        stop_loudly("gpu detile: an image view for the storage path could not be made", 0);
    VkImageView winner = created;
    bool duplicate = false;
    {
        std::lock_guard<std::mutex> lk(img->views_mutex);
        if (idx < img->detile_views.size() && img->detile_views[idx] != VK_NULL_HANDLE) {
            winner = img->detile_views[idx];
            duplicate = true;
        } else {
            const size_t total = static_cast<size_t>(volume ? 1u : std::max(1u, img->layers)) * mips;
            const size_t need = std::max(total, idx + 1);
            if (img->detile_views.size() < need)
                img->detile_views.resize(need, VK_NULL_HANDLE);
            img->detile_views[idx] = created;
            if (img->detile_views.size() == total && !img->detile_views_ready.load(std::memory_order_relaxed)) {
                bool all_populated = true;
                for (size_t k = 0; k < total; ++k) {
                    if (img->detile_views[k] == VK_NULL_HANDLE) {
                        all_populated = false;
                        break;
                    }
                }
                if (all_populated)
                    img->detile_views_ready.store(true, std::memory_order_release);
            }
        }
    }
    if (duplicate) {
        vkDestroyImageView(device_, created, nullptr);
        detile_view_reuses_.fetch_add(1, std::memory_order_relaxed);
    } else {
        detile_view_creates_.fetch_add(1, std::memory_order_relaxed);
    }
    return winner;
}

vk_detail::PreparedFixup::~PreparedFixup() {
    if (ctx && !direct_uploads.empty())
        ctx->discard_unsubmitted_direct_uploads(direct_uploads);
}

vk_detail::PreparedFixup::PreparedFixup(PreparedFixup&& other) noexcept
    : ctx(other.ctx), leases(std::move(other.leases)), spot_check(std::move(other.spot_check)),
      needs_flush(other.needs_flush), has_card_written_source(other.has_card_written_source),
      resolve_ns(other.resolve_ns), plan_ns(other.plan_ns), buf_ns(other.buf_ns), view_ns(other.view_ns),
      cpu_refresh(std::move(other.cpu_refresh)), cpu_write_gens(std::move(other.cpu_write_gens)),
      gpu_batches{std::move(other.gpu_batches[0]), std::move(other.gpu_batches[1])},
      direct_uploads(std::move(other.direct_uploads)) {
    other.ctx = nullptr;
    other.direct_uploads.clear();
}

vk_detail::PreparedFixup& vk_detail::PreparedFixup::operator=(PreparedFixup&& other) noexcept {
    if (this == &other)
        return *this;
    if (ctx && !direct_uploads.empty())
        ctx->discard_unsubmitted_direct_uploads(direct_uploads);
    ctx = other.ctx;
    leases = std::move(other.leases);
    spot_check = std::move(other.spot_check);
    needs_flush = other.needs_flush;
    has_card_written_source = other.has_card_written_source;
    resolve_ns = other.resolve_ns;
    plan_ns = other.plan_ns;
    buf_ns = other.buf_ns;
    view_ns = other.view_ns;
    cpu_refresh = std::move(other.cpu_refresh);
    cpu_write_gens = std::move(other.cpu_write_gens);
    gpu_batches[0] = std::move(other.gpu_batches[0]);
    gpu_batches[1] = std::move(other.gpu_batches[1]);
    direct_uploads = std::move(other.direct_uploads);
    other.ctx = nullptr;
    other.direct_uploads.clear();
    return *this;
}

void vk_detail::PreparedFixup::submitted(uint64_t serial, Retire& entry) {
    if (!leases.empty()) {
        for (const auto& lease : leases)
            lease->mark_submitted(serial);
        entry.pre_fence_callbacks.emplace_back([held = std::move(leases)]() mutable { held.clear(); });
    }
    if (ctx && !direct_uploads.empty())
        ctx->note_direct_uploads_submitted_locked(direct_uploads, serial);
}

VkDeviceContext::PreparedFixup
VkDeviceContext::prepare_fixup_detiles(const std::vector<std::pair<Image*, uint32_t>>& stale) {
    PreparedFixup out;
    out.ctx = this;
    auto mono_ns = []() -> uint64_t { return os::mono_ns(); };
    const uint64_t t_resolve0 = mono_ns();

    auto& tls = g_detile_tls;
    tls.owner = nullptr;
    tls.jobs_addr[0] = tls.jobs_addr[1] = 0;
    tls.set_size[0] = tls.set_size[1] = 0;
    tls.paged_targets.clear();
    const bool audit_on = GfxAuditor::audit_textures_enabled();
    tls.is_arena_alias[0].clear();
    tls.is_arena_alias[1].clear();
    if (__builtin_expect(audit_on, 0)) {
        tls.audit_src_kind[0].clear();
        tls.audit_src_kind[1].clear();
    }
    detile_detail::invalidate_prepared_jobs_off_lock();

    // Count direct vs buffer-path candidates upfront to pre-size batch vectors with zero reallocations.
    size_t est_direct = 0, est_buf = 0;
    for (const auto& [img, mask] : stale) {
        (void)mask;
        if (img->direct_detile)
            ++est_direct;
        else
            ++est_buf;
    }
    if (est_buf) {
        out.gpu_batches[0].set.reserve(est_buf);
        out.gpu_batches[0].src.reserve(est_buf);
        tls.is_arena_alias[0].reserve(est_buf);
    }
    if (est_direct) {
        out.gpu_batches[1].set.reserve(est_direct);
        out.gpu_batches[1].src.reserve(est_direct);
        tls.is_arena_alias[1].reserve(est_direct);
    }
    if (tls.paged_targets.capacity() < stale.size())
        tls.paged_targets.reserve(stale.size());

    if (!stale.empty())
        ensure_detiler();
    const bool use_heap_detile = detiler_.descriptor_heap_enabled();
    const int32_t cold_budget_override = detile_fixup_max_cold_views_override_.load(std::memory_order_relaxed);
    // Descriptor-heap detile creates zero VkImageView handles (40 ns stack-buffered descriptor writes in a lock-free
    // ring), so in production never degrade cold streamed textures to the 4x slower linear-buffer-and-copy path.
    // Still honor explicit test overrides (`set_detile_fixup_max_cold_views_for_test`).
    const uint32_t cold_view_budget = use_heap_detile
                                          ? (cold_budget_override >= 0 ? uint32_t(cold_budget_override) : 0u)
                                          : detile_fixup_max_cold_views();
    uint32_t cold_views_used = 0;
    uint64_t cold_view_buffer_fallbacks = 0;
    size_t paged_count = 0;
    for (auto [img, mask] : stale) {
        if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
            char buf[280];
            std::snprintf(buf, sizeof buf,
                          "gpu detile of a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): raw bpe "
                          "conversion is not built",
                          static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
            stop_loudly_reason("gfx", "standin_detile", buf, 0);
        }
        if (img->samples > 1) {
            out.cpu_refresh.push_back(img);
            continue;
        }
        // Single classification lookup per image (reused for arena_alias / telemetry).
        const memory::Classification cls = gpu_memory_.classification_of(img->guest_va);
        const bool on_gpu = cls.arena_alias || cls.row == memory::Row::VideoOnly || cls.resource_heap;
        if (!on_gpu) {
            out.cpu_refresh.push_back(img);
            continue;
        }
        // Skip provably empty mip selections before range computation, page resolution, and planning.
        const uint32_t first_mip = img->first_mip;
        const uint32_t img_mips = std::max(1u, img->mips);
        if (first_mip < 32u && first_mip + img_mips <= 32u) {
            const uint32_t end_mip = first_mip + img_mips;
            const uint32_t hi = (end_mip < 32u) ? ((1u << end_mip) - 1u) : ~0u;
            const uint32_t lo = (1u << first_mip) - 1u;
            if ((mask & (hi & ~lo)) == 0u)
                continue;
        }

        // Bound cold vkCreateImageView storms on gfx_submit: once a fixup batch has used its per-fixup cold storage
        // view budget, route remaining mandatory cold textures through the zero-view linear-buffer-and-copy path
        // (bit-exact identical pixels, zero skipped detiles, zero NVIDIA allocator mutex storm).
        int storage = img->direct_detile ? 1 : 0;
        if (storage && cold_view_budget != 0) {
            const uint32_t missing = count_missing_detile_views(img, mask);
            if (missing > 0) {
                if (cold_views_used + missing <= cold_view_budget) {
                    cold_views_used += missing;
                } else {
                    storage = 0;
                    ++cold_view_buffer_fallbacks;
                }
            }
        }
        auto& batch = out.gpu_batches[storage];
        const size_t idx = batch.set.size();
        batch.set.emplace_back(img, mask);
        tls.is_arena_alias[storage].push_back(cls.arena_alias ? 1u : 0u);
        if (__builtin_expect(audit_on, 0))
            tls.audit_src_kind[storage].push_back(cls.arena_alias ? DetileSourceKind::Unknown
                                                                  : DetileSourceKind::Mirror);
        auto& src = batch.src.emplace_back();
        src.desc = img->xg_desc;
        src.first_mip = first_mip;
        src.mip_mask = mask;
        if (img->guest_layout_offset > img->guest_va || img->guest_bytes > UINT64_MAX - img->guest_va)
            stop_loudly("detile source layout range overflow", 0);
        const uint64_t origin = img->guest_va - img->guest_layout_offset;
        bool use_paged = cls.arena_alias;
        memory::DemandCpuOnlyIdentity demand_id{};
        if (!use_paged && (cls.row == memory::Row::VideoOnly || cls.resource_heap)) {
            const auto sp = gpu_memory_.try_resolve(img->guest_va, img->guest_bytes);
            if (sp.device_address) {
                src.tiled = sp.device_address - img->guest_layout_offset;
                out.has_card_written_source |= true;
            } else {
                if (cls.resource_heap) {
                    demand_id = gpu_memory_.snapshot_demand_cpu_only_identity(img->guest_va, img->guest_bytes);
                    if (demand_id.is_demand_cpu_only && !demand_id.live) {
                        // Slot-2 demand CpuOnly texture was already freed/invalidated/torn down before batch resolve:
                        // drop cleanly instead of falling through to strict GPU resolve().
                        batch.set.pop_back();
                        batch.src.pop_back();
                        tls.is_arena_alias[storage].pop_back();
                        if (__builtin_expect(audit_on, 0))
                            tls.audit_src_kind[storage].pop_back();
                        continue;
                    }
                }
                // VideoOnly mirror or live CPU-only Slot-2 demand chunk: detile through paged snapshots.
                use_paged = true;
            }
        }
        if (use_paged) {
            // Reuse paged_reqs[paged_count].selected_pages buffer in-place: zero per-image vector heap churn and zero
            // duplicate copy of selected_pages between paged_reqs and paged_targets.
            if (paged_count == tls.paged_reqs.size())
                tls.paged_reqs.emplace_back();
            auto& req = tls.paged_reqs[paged_count];
            detiler_.selected_page_ranges(src, origin % host::mem::kPageSize, req.selected_pages);
            if (!req.selected_pages.empty()) {
                req.layout_va = origin;
                req.layout_bytes = img->guest_layout_offset + img->guest_bytes;
                req.fallback_va = img->guest_layout_offset ? img->guest_va : 0;
                req.fallback_bytes = img->guest_layout_offset ? img->guest_bytes : 0;
                req.expect_demand_cpu_only = demand_id.is_demand_cpu_only;
                req.expected_region_gen = demand_id.region_gen;
                req.expected_chunk_gen_hash = demand_id.chunk_gen_hash;
                req.expected_extent_gen = demand_id.extent_gen;
                tls.paged_targets.push_back({storage, idx, img, mask, origin});
                ++paged_count;
            }
        } else if (cls.row != memory::Row::VideoOnly && !cls.resource_heap) {
            out.has_card_written_source |= (cls.row == memory::Row::Shared);
            src.tiled = gpu_memory_.device_address(img->guest_va, img->guest_bytes) - img->guest_layout_offset;
        }
    }
    if (paged_count > 0) {
        memory::DetileBatchPlan batch_plan;
        gpu_memory_.resolve_detile_pages_batch(
            std::span<const memory::DetilePageRequest>(tls.paged_reqs.data(), paged_count), batch_plan);
        out.needs_flush |= batch_plan.needs_flush;
        out.has_card_written_source |= batch_plan.has_card_written_source;
        const bool batch_has_host_chunk_reads = batch_plan.lease && batch_plan.lease->has_host_reads();
        constexpr uint64_t page = host::mem::kPageSize;
        bool any_retired[2] = {false, false};
        for (size_t i = 0; i < paged_count; ++i) {
            const auto& t = tls.paged_targets[i];
            const auto& selected_pages = tls.paged_reqs[i].selected_pages;
            auto& src = out.gpu_batches[t.storage].src[t.idx];
            if (!batch_plan.resolved[i]) {
                if (i < batch_plan.retired.size() && batch_plan.retired[i] != 0) {
                    // Slot-2 CpuOnly texture backing is already draining/released: skip cleanly instead of stopping
                    // in strict GPU resolve().
                    src.mip_mask = 0;
                    any_retired[t.storage] = true;
                    continue;
                }
                // A CPU-visible slot-2 resource can have one shared import instead of mirror pages.
                const auto span = gpu_memory_.resolve(t.img->guest_va, t.img->guest_bytes);
                src.tiled = span.device_address - t.img->guest_layout_offset;
                out.has_card_written_source = true;
                if (__builtin_expect(audit_on, 0) && t.idx < tls.audit_src_kind[t.storage].size())
                    tls.audit_src_kind[t.storage][t.idx] = DetileSourceKind::Mirror;
                continue;
            }
            src.layout_va_offset = t.origin % page;
            src.page_bdas = std::move(batch_plan.page_bdas[i]);
            const auto prefix = (batch_plan.table_base_va[i] - (t.origin - src.layout_va_offset)) / page;
            if (prefix) {
                const auto& spans = t.img->xg_spans.spans;
                const bool before_prefix =
                    selected_pages.empty() ? (prefix != 0) : (selected_pages.front().first < prefix);
                if (prefix > UINT32_MAX || before_prefix || spans.empty() ||
                    std::any_of(spans.begin(), spans.end(), [&](const auto& sp) {
                        return sp.mip >= t.img->first_mip && (sp.mip >= 32 || (t.mask & (1u << sp.mip))) &&
                               sp.begin < t.img->guest_layout_offset;
                    }))
                    stop_loudly("paged detile reads before the mapped texture", 0);
                src.page_bdas.insert(src.page_bdas.begin(), prefix, 0);
            }
            // Region-end clamp guard: slot 70's `frame_id == 0` / `most > 0` paths clamp `guest_bytes` to
            // `range_limit = bytes_to_range_end(va)` so GpuMemory never tracks past the region boundary. For a
            // slice-major array/cubemap near the end of its region, coarse mips on trailing layers can sit past
            // `range_limit` (`need > guest_bytes` with `range_limit <= guest_bytes`). Pad strictly those trailing
            // out-of-region slots with the hardware zero page and emit a diagnostic warning; in-region short tables
            // remain unpadded so `GpuDetiler::plan()` still stops loudly on real bugs.
            const uint64_t required_pages =
                !selected_pages.empty()
                    ? uint64_t(selected_pages.back().second)
                    : ((src.layout_va_offset + t.img->xg_spans.bytes_from_mip(t.img->first_mip) + page - 1) / page);
            if (required_pages > src.page_bdas.size()) {
                const uint64_t rlim = gpu_memory_.bytes_to_range_end(t.img->guest_va);
                const uint64_t need = t.img->xg_spans.bytes_from_mip(t.img->first_mip);
                const VkDeviceAddress zpage = gpu_memory_.zero_page_bda();
                if (need > t.img->guest_bytes && rlim <= t.img->guest_bytes && zpage != 0) {
                    const uint64_t old_pages = src.page_bdas.size();
                    src.page_bdas.resize(static_cast<size_t>(required_pages), zpage);
                    DIAG(gpu_detile_region_end_pad,
                         "va=0x%llx guest_bytes=0x%llx need_bytes=0x%llx range_end=0x%llx pages=%llu "
                         "required_pages=%llu first_mip=%u placeholder=%u slices=%u",
                         static_cast<unsigned long long>(t.img->guest_va),
                         static_cast<unsigned long long>(t.img->guest_bytes), static_cast<unsigned long long>(need),
                         static_cast<unsigned long long>(rlim), static_cast<unsigned long long>(old_pages),
                         static_cast<unsigned long long>(required_pages), t.img->first_mip, 0u,
                         unsigned(t.img->xg_desc.depth_or_array_size));
                }
            }
            if (__builtin_expect(audit_on, 0) && t.idx < tls.audit_src_kind[t.storage].size()) {
                tls.audit_src_kind[t.storage][t.idx] = detile_detail::classify_paged_detile_audit_source(
                    src, selected_pages, tls.is_arena_alias[t.storage][t.idx] != 0, batch_plan.has_card_written_source,
                    batch_has_host_chunk_reads, batch_plan.lease != nullptr);
            }
            if (__builtin_expect(RuntimeInvariants::enabled(), 0))
                detile_detail::check_paged_detile_invariants(t.img, t.mask, src, selected_pages);
        }
        for (int storage = 0; storage < 2; ++storage) {
            if (!any_retired[storage])
                continue;
            auto& batch = out.gpu_batches[storage];
            size_t dst = 0;
            for (size_t k = 0; k < batch.set.size(); ++k) {
                if (batch.src[k].mip_mask == 0)
                    continue;
                if (dst != k) {
                    batch.set[dst] = batch.set[k];
                    batch.src[dst] = std::move(batch.src[k]);
                    if (k < tls.is_arena_alias[storage].size())
                        tls.is_arena_alias[storage][dst] = tls.is_arena_alias[storage][k];
                    if (audit_on && k < tls.audit_src_kind[storage].size())
                        tls.audit_src_kind[storage][dst] = tls.audit_src_kind[storage][k];
                }
                ++dst;
            }
            batch.set.resize(dst);
            batch.src.resize(dst);
            if (tls.is_arena_alias[storage].size() > dst)
                tls.is_arena_alias[storage].resize(dst);
            if (audit_on && tls.audit_src_kind[storage].size() > dst)
                tls.audit_src_kind[storage].resize(dst);
        }
        if (batch_plan.lease)
            out.leases.push_back(std::move(batch_plan.lease));
    }
    if (cold_view_buffer_fallbacks)
        detile_cold_view_buffer_fallbacks_.fetch_add(cold_view_buffer_fallbacks, std::memory_order_relaxed);
    if (tls.paged_reqs.size() > 2048 && paged_count < 256)
        tls.paged_reqs.resize(2048);
    out.resolve_ns = mono_ns() - t_resolve0;
    if (out.gpu_batches[0].set.empty() && out.gpu_batches[1].set.empty()) {
        out.leases.clear();
        return out;
    }
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> lk(test_seams_.detile_hook_mutex);
        hook = test_seams_.detile_plan_hook;
    }
    if (hook)
        hook();
    ensure_detiler();
    bool any_outputs = false;
    for (int storage = 0; storage < 2; ++storage) {
        PreparedDetileBatch& batch = out.gpu_batches[storage];
        if (batch.set.empty())
            continue;
        const uint64_t tp0 = mono_ns();
        batch.plan = detiler_.plan(batch.src);
        out.plan_ns += mono_ns() - tp0;
        if (batch.plan.outputs.empty()) {
            batch.leases.clear();
            continue;
        }
        any_outputs = true;
        const uint64_t tb0 = mono_ns();
        if (!detiler_.acquire_slice(batch.plan.jobs.size(), true, batch.jobs) ||
            (!storage && !detiler_.acquire_slice(batch.plan.linear_bytes, false, batch.linear)))
            stop_loudly("gpu detile: out of memory for a batch's job table or rows", 0);
        const uint64_t tb1 = mono_ns();
        out.buf_ns += tb1 - tb0;
        auto validate_output_extent = [](const Image* img, const DetileOutput& o) {
            const uint32_t w = (std::max(1u, img->width >> o.mip) + o.block_width - 1) / o.block_width;
            const uint32_t h = (std::max(1u, img->height >> o.mip) + o.block_height - 1) / o.block_height;
            const uint32_t d = img->type == VK_IMAGE_TYPE_3D ? std::max(1u, img->depth >> o.mip) : 1u;
            if (__builtin_expect(w != o.width || h != o.height || d != o.depth, 0)) {
                char buf[300];
                std::snprintf(buf, sizeof buf,
                              "gpu detile: the texture at 0x%llx (DXGI format %u) has mip %u of %ux%ux%u elements, "
                              "XG lays out %ux%ux%u",
                              static_cast<unsigned long long>(img->guest_va), img->dxgi_format, o.mip, w, h, d, o.width,
                              o.height, o.depth);
                stop_loudly(buf, 0);
            }
        };
        if (storage) {
            if (use_heap_detile) {
                // Descriptor-heap storage detile: zero VkImageView handles, single batched stack-buffered write into
                // GpuDetiler's timeline-retired 4,096-slot ring (or overflow slots from heaps_), and ONE compute
                // dispatch for the entire batch.
                const size_t n_out = batch.plan.outputs.size();
                tls.heap_view_usages.resize(n_out);
                tls.heap_view_cis.resize(n_out);
                for (size_t i = 0; i < n_out; ++i) {
                    const DetileOutput& o = batch.plan.outputs[i];
                    const Image* cur_img = batch.set[o.texture].first;
                    validate_output_extent(cur_img, o);
                    const bool volume = o.depth > 1 || batch.src[o.texture].desc.dimension == 4u;
                    const uint32_t eff_layer = volume ? 0u : o.layer;
                    if (!GpuDetiler::fill_storage_view_ci(cur_img->image, volume, o.bytes_per_element, o.mip, eff_layer,
                                                          tls.heap_view_usages[i], tls.heap_view_cis[i]))
                        stop_loudly("gpu detile: unsupported element size for descriptor-heap storage view", 0);
                }
                batch.output_heap_slots.resize(n_out);
                if (n_out <= UINT32_MAX && detiler_.acquire_heap_slots(uint32_t(n_out), batch.heap_slot_lease)) {
                    heaps_.write_storage_images_batch(batch.heap_slot_lease.first_slot, tls.heap_view_cis.data(),
                                                      n_out);
                    for (size_t i = 0; i < n_out; ++i)
                        batch.output_heap_slots[i] = batch.heap_slot_lease.first_slot + uint32_t(i);
                    batch.output_heap_slots_overflow = false;
                } else {
                    const uint64_t comp = q_completed_[0].load(std::memory_order_acquire);
                    heaps_.add_storage_images_batch(tls.heap_view_cis.data(), n_out, comp,
                                                    batch.output_heap_slots.data(), nullptr);
                    batch.output_heap_slots_overflow = true;
                }
                out.view_ns += mono_ns() - tb1;
                detile_detail::prepare_storage_heap_jobs_off_lock(batch.plan, batch.src, batch.output_heap_slots,
                                                                  batch.jobs);
            } else {
                // Legacy non-heap fallback: resolve cached detile_views and build 16-view push-descriptor chunks.
                const size_t n_out = batch.plan.outputs.size();
                batch.output_views.resize(n_out, VK_NULL_HANDLE);
                uint64_t local_reuses = 0;
                uint64_t local_creates = 0;
                size_t run_begin = 0;
                while (run_begin < n_out) {
                    const uint32_t cur_tex = batch.plan.outputs[run_begin].texture;
                    size_t run_end = run_begin + 1;
                    while (run_end < n_out && batch.plan.outputs[run_end].texture == cur_tex)
                        ++run_end;

                    Image* cur_img = batch.set[cur_tex].first;
                    const bool cur_ready = cur_img->detile_views_ready.load(std::memory_order_acquire);
                    const uint32_t cur_mips = std::max(1u, cur_img->mips);
                    const bool cur_dim3d = batch.src[cur_tex].desc.dimension == 4u;
                    const bool img_volume = cur_img->type == VK_IMAGE_TYPE_3D || cur_dim3d;
                    const size_t total =
                        static_cast<size_t>(img_volume ? 1u : std::max(1u, cur_img->layers)) * cur_mips;

                    if (cur_ready) {
                        for (size_t i = run_begin; i < run_end; ++i) {
                            const DetileOutput& o = batch.plan.outputs[i];
                            validate_output_extent(cur_img, o);
                            const bool volume = o.depth > 1 || cur_dim3d;
                            const uint32_t eff_layer = volume ? 0u : o.layer;
                            const size_t vidx = static_cast<size_t>(eff_layer) * cur_mips + o.mip;
                            if (vidx < cur_img->detile_views.size() && cur_img->detile_views[vidx] != VK_NULL_HANDLE) {
                                batch.output_views[i] = cur_img->detile_views[vidx];
                                ++local_reuses;
                            } else {
                                batch.output_views[i] =
                                    get_or_create_detile_view(cur_img, volume, o.bytes_per_element, o.mip, o.layer);
                            }
                        }
                    } else {
                        tls.missing_views.clear();
                        for (size_t i = run_begin; i < run_end; ++i)
                            validate_output_extent(cur_img, batch.plan.outputs[i]);
                        {
                            std::lock_guard<std::mutex> lk(cur_img->views_mutex);
                            for (size_t i = run_begin; i < run_end; ++i) {
                                const DetileOutput& o = batch.plan.outputs[i];
                                const bool volume = o.depth > 1 || cur_dim3d;
                                const uint32_t eff_layer = volume ? 0u : o.layer;
                                const size_t vidx = static_cast<size_t>(eff_layer) * cur_mips + o.mip;
                                if (vidx < cur_img->detile_views.size() &&
                                    cur_img->detile_views[vidx] != VK_NULL_HANDLE) {
                                    batch.output_views[i] = cur_img->detile_views[vidx];
                                    ++local_reuses;
                                } else {
                                    tls.missing_views.push_back(
                                        {i, vidx, o.mip, eff_layer, o.bytes_per_element, volume, VK_NULL_HANDLE});
                                }
                            }
                        }
                        if (!tls.missing_views.empty()) {
                            for (auto& m : tls.missing_views) {
                                m.created =
                                    detiler_.create_storage_view(cur_img->image, m.volume, m.bpe, m.mip, m.eff_layer);
                                if (m.created == VK_NULL_HANDLE)
                                    stop_loudly("gpu detile: an image view for the storage path could not be made", 0);
                            }
                            tls.dup_views.clear();
                            {
                                std::lock_guard<std::mutex> lk(cur_img->views_mutex);
                                size_t max_vidx = 0;
                                for (const auto& m : tls.missing_views)
                                    max_vidx = std::max(max_vidx, m.vidx);
                                const size_t need = std::max(total, max_vidx + 1);
                                if (cur_img->detile_views.size() < need)
                                    cur_img->detile_views.resize(need, VK_NULL_HANDLE);
                                for (const auto& m : tls.missing_views) {
                                    if (cur_img->detile_views[m.vidx] != VK_NULL_HANDLE) {
                                        batch.output_views[m.out_idx] = cur_img->detile_views[m.vidx];
                                        tls.dup_views.push_back(m.created);
                                        ++local_reuses;
                                    } else {
                                        cur_img->detile_views[m.vidx] = m.created;
                                        batch.output_views[m.out_idx] = m.created;
                                        ++local_creates;
                                    }
                                }
                                if (cur_img->detile_views.size() == total &&
                                    !cur_img->detile_views_ready.load(std::memory_order_relaxed)) {
                                    bool all_populated = true;
                                    for (size_t k = 0; k < total; ++k) {
                                        if (cur_img->detile_views[k] == VK_NULL_HANDLE) {
                                            all_populated = false;
                                            break;
                                        }
                                    }
                                    if (all_populated)
                                        cur_img->detile_views_ready.store(true, std::memory_order_release);
                                }
                            }
                            for (VkImageView dv : tls.dup_views)
                                vkDestroyImageView(device_, dv, nullptr);
                        }
                    }
                    run_begin = run_end;
                }
                if (local_reuses)
                    detile_view_reuses_.fetch_add(local_reuses, std::memory_order_relaxed);
                if (local_creates)
                    detile_view_creates_.fetch_add(local_creates, std::memory_order_relaxed);
                out.view_ns += mono_ns() - tb1;

                // Pre-fill jobs.map and build 16-view dispatch descriptor chunks OFF q0_submit_mutex_.
                detile_detail::prepare_storage_jobs_off_lock(batch.plan, batch.src, batch.output_views, batch.jobs);
            }
        } else {
            // Buffer path: validate XG extents, pre-fill jobs.map, and build flat contiguous VkBufferImageCopy
            // regions OFF q0_submit_mutex_.
            detile_detail::prepare_buffer_jobs_off_lock(batch.plan, batch.src, batch.jobs, batch.linear.address);
            tls.copy_regions.clear();
            tls.copy_spans.clear();
            tls.copy_regions.reserve(batch.plan.outputs.size());
            tls.copy_spans.reserve(batch.set.size());
            uint32_t cur_tex = UINT32_MAX;
            for (const DetileOutput& o : batch.plan.outputs) {
                const Image* img = batch.set[o.texture].first;
                if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
                    char buf[280];
                    std::snprintf(buf, sizeof buf,
                                  "gpu detile buffer copy into a stand-in image at 0x%llx (DXGI format %u held in "
                                  "VkFormat %d): raw bpe conversion is not built",
                                  static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
                    stop_loudly_reason("gfx", "standin_detile", buf, 0);
                }
                validate_output_extent(img, o);
                VkBufferImageCopy r =
                    o.region({std::max(1u, img->width >> o.mip), std::max(1u, img->height >> o.mip),
                              img->type == VK_IMAGE_TYPE_3D ? std::max(1u, img->depth >> o.mip) : 1u});
                r.bufferOffset += batch.linear.offset;
                if (o.texture != cur_tex) {
                    cur_tex = o.texture;
                    tls.copy_spans.push_back({img->image, uint32_t(tls.copy_regions.size()), 0u});
                }
                tls.copy_regions.push_back(r);
                ++tls.copy_spans.back().count;
            }
        }

        // Pre-compute byte ranges & last_fill_ns off q0_submit_mutex_ (pages are already leased for this batch).
        auto& meta = tls.meta[storage];
        meta.resize(batch.set.size());
        const auto& alias_flags = tls.is_arena_alias[storage];
        for (size_t i = 0; i < batch.set.size(); ++i) {
            const auto& [img, mask] = batch.set[i];
            const auto [range_va, range_bytes] = xg_mip_mask_byte_range(*img, mask);
            const uint64_t filled = alias_flags[i] ? gpu_memory_.last_fill_ns(range_va, range_bytes) : 0ull;
            meta[i] = {range_bytes, filled};
        }
        tls.owner = this;
        tls.jobs_addr[storage] = batch.jobs.address;
        tls.set_size[storage] = batch.set.size();
    }

    // Checking-mode sampled GPU-vs-CPU texture detile spot-checker: single relaxed atomic load when off (zero cost).
    const uint32_t spot_interval = detile_spot_check_interval_.load(std::memory_order_relaxed);
    if (__builtin_expect(spot_interval != 0u && any_outputs, 0))
        prepare_detile_spot_check(out, spot_interval);

    if (!any_outputs) {
        out.leases.clear();
        out.spot_check.reset();
    }
    return out;
}

void VkDeviceContext::record_prepared_detile_locked(PreparedFixup& prepared, VkCommandBuffer cmd, Retire& entry,
                                                    uint64_t q0_serial) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    auto barrier = [&](VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
        mb.srcStageMask = ss;
        mb.srcAccessMask = sa;
        mb.dstStageMask = ds;
        mb.dstAccessMask = da;
        vkCmdPipelineBarrier2(cmd, &dep);
    };
    GpuDetiler::record_entry_barrier(cmd);
    const bool heap_detile = detiler_.descriptor_heap_enabled();
    if (heap_detile)
        heaps_.bind(cmd);
    auto& tls = g_detile_tls;
    for (int storage = 0; storage < 2; ++storage) {
        PreparedDetileBatch& batch = prepared.gpu_batches[storage];
        if (batch.plan.outputs.empty())
            continue;
        const auto& set = batch.set;
        const DetilePlan& plan = batch.plan;
        const bool have_tls_meta = tls.owner == this && batch.jobs.address != 0 &&
                                   tls.jobs_addr[storage] == batch.jobs.address && tls.set_size[storage] == set.size();
        if (storage) {
            if (heap_detile) {
                detiler_.record_into_images_heap(cmd, plan, batch.src, batch.output_heap_slots, batch.jobs);
            } else {
                detiler_.record_into_images_with_views(cmd, plan, batch.src, batch.output_views, batch.jobs);
            }
        } else {
            detiler_.record(cmd, plan, batch.src, batch.jobs, batch.linear.address);
            barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            if (have_tls_meta && tls.copy_regions.size() == plan.outputs.size()) {
                for (const PreparedBufferCopySpan& sp : tls.copy_spans) {
                    vkCmdCopyBufferToImage(cmd, batch.linear.buffer, sp.image, VK_IMAGE_LAYOUT_GENERAL, sp.count,
                                           tls.copy_regions.data() + sp.first);
                }
            } else {
                // Flat contiguous grouping fallback (plan.outputs is ordered by o.texture): zero nested vectors.
                tls.copy_regions.clear();
                tls.copy_regions.reserve(plan.outputs.size());
                uint32_t cur_tex = UINT32_MAX;
                size_t run_start = 0;
                for (const DetileOutput& o : plan.outputs) {
                    const Image* img = set[o.texture].first;
                    if (o.texture != cur_tex) {
                        if (cur_tex != UINT32_MAX && tls.copy_regions.size() > run_start)
                            vkCmdCopyBufferToImage(
                                cmd, batch.linear.buffer, set[cur_tex].first->image, VK_IMAGE_LAYOUT_GENERAL,
                                uint32_t(tls.copy_regions.size() - run_start), tls.copy_regions.data() + run_start);
                        cur_tex = o.texture;
                        run_start = tls.copy_regions.size();
                    }
                    VkBufferImageCopy r =
                        o.region({std::max(1u, img->width >> o.mip), std::max(1u, img->height >> o.mip),
                                  img->type == VK_IMAGE_TYPE_3D ? std::max(1u, img->depth >> o.mip) : 1u});
                    r.bufferOffset += batch.linear.offset;
                    tls.copy_regions.push_back(r);
                }
                if (cur_tex != UINT32_MAX && tls.copy_regions.size() > run_start)
                    vkCmdCopyBufferToImage(cmd, batch.linear.buffer, set[cur_tex].first->image, VK_IMAGE_LAYOUT_GENERAL,
                                           uint32_t(tls.copy_regions.size() - run_start),
                                           tls.copy_regions.data() + run_start);
            }
        }
        const uint64_t submit_ns = os::mono_ns();
        uint64_t batch_bytes = 0;
        uint64_t batch_by_cause[4]{};
        uint64_t batch_over_freed = 0;
        uint64_t batch_partial_mip = 0;
        FillStatsBatch fill_batch{};
        fill_batch.submit_ns = submit_ns;
        const bool log_refresh = config_.diag.log_address_views;
        const bool census_on = __builtin_expect(placed_census_enabled(), 0);
        const bool audit_on = GfxAuditor::audit_textures_enabled();
        const auto* meta_ptr = have_tls_meta ? tls.meta[storage].data() : nullptr;
        for (size_t i = 0; i < set.size(); ++i) {
            const auto& [img, mask] = set[i];
            if (__builtin_expect(census_on, 0))
                placed_census_.on_host_detile(img->image_id, mask);
            if (__builtin_expect(audit_on, 0)) {
                const DetileSourceKind src_kind = (have_tls_meta && i < tls.audit_src_kind[storage].size())
                                                      ? tls.audit_src_kind[storage][i]
                                                      : DetileSourceKind::Mirror;
                const bool is_alias = (have_tls_meta && i < tls.is_arena_alias[storage].size())
                                          ? (tls.is_arena_alias[storage][i] != 0)
                                          : gpu_memory_.classification_of(img->guest_va).arena_alias;
                detile_detail::audit_detiled_texture(gpu_memory_, img, src_kind, is_alias, tls.audit_page_buf);
            }
            bool was_detiled = img->detiled_once.load(std::memory_order_relaxed);
            if (!was_detiled) {
                was_detiled = img->detiled_once.exchange(true, std::memory_order_acq_rel);
                if (!was_detiled && __builtin_expect(checking_mode(), 0) &&
                    img->contents_from_guest.load(std::memory_order_relaxed) &&
                    !img->commit_first_use_checked.exchange(1u, std::memory_order_acq_rel)) {
                    textures::TextureCommitTracker::instance().on_first_gpu_use(img->image_id, img->guest_va,
                                                                                img->guest_bytes);
                }
            }
            const uint8_t raw_cause = img->detile_cause.load(std::memory_order_acquire);
            const uint8_t cause =
                was_detiled ? uint8_t(Image::DetileCause::Redetile) : (raw_cause < 4u ? raw_cause : uint8_t(0));
            ++batch_by_cause[cause];
            const bool over_freed = img->freed_by_guest.load(std::memory_order_relaxed);
            if (over_freed)
                ++batch_over_freed;
            const uint32_t full_mips = img->first_mip + img->mips;
            const uint32_t all_res_mask =
                full_mips < 32u ? (((1u << full_mips) - 1u) & ~((1u << img->first_mip) - 1u)) : ~0u;
            const bool is_partial_mip = mask != ~0u && (mask & all_res_mask) != all_res_mask;
            if (is_partial_mip)
                ++batch_partial_mip;

            uint64_t range_bytes = 0;
            uint64_t filled = 0;
            if (meta_ptr) {
                range_bytes = meta_ptr[i].range_bytes;
                filled = meta_ptr[i].filled_ns;
            } else {
                const auto [rva, rbytes] = xg_mip_mask_byte_range(*img, mask);
                range_bytes = rbytes;
                const memory::Classification cls = gpu_memory_.classification_of(img->guest_va);
                if (cls.arena_alias)
                    filled = gpu_memory_.last_fill_ns(rva, rbytes);
            }
            batch_bytes += range_bytes;

            // Aggregate per-image fill-to-sampled timing into one batch record (eliminates per-image heap-allocated
            // std::function callbacks and per-image clock_gettime syscalls on retirement).
            if (filled) {
                const uint64_t f2s = submit_ns > filled ? (submit_ns - filled) : 0;
                ++fill_batch.total_n;
                ++fill_batch.cause_n[cause];
                fill_batch.cause_sum_f2s[cause] += f2s;
                if (f2s > fill_batch.cause_max_f2s[cause])
                    fill_batch.cause_max_f2s[cause] = f2s;
                if (const uint64_t marked = img->stale_marked_ns.load(std::memory_order_acquire)) {
                    if (marked >= filled) {
                        const uint64_t f2m = marked - filled;
                        ++fill_batch.f2m_n;
                        fill_batch.f2m_sum += f2m;
                        if (f2m > fill_batch.f2m_max)
                            fill_batch.f2m_max = f2m;
                    } else {
                        ++fill_batch.mbf_n;
                    }
                    const uint64_t m2s = submit_ns > marked ? (submit_ns - marked) : 0;
                    ++fill_batch.m2s_n;
                    fill_batch.m2s_sum += m2s;
                    if (m2s > fill_batch.m2s_max)
                        fill_batch.m2s_max = m2s;
                }
            }
            if (__builtin_expect(log_refresh, 0))
                std::fprintf(
                    stderr, "[gfx] converted: 0x%llx +0x%llx %ux%u mips %u from %u cause=%u freed=%d mask=0x%x\n",
                    static_cast<unsigned long long>(img->guest_va), static_cast<unsigned long long>(range_bytes),
                    img->width, img->height, img->mips, img->first_mip, unsigned(cause), int(over_freed), mask);
        }
        if (have_tls_meta)
            tls.jobs_addr[storage] = 0;
        {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            stats_.texture_refreshes += set.size();
            stats_.gpu_detiles += set.size();
            stats_.gpu_detile_bytes += batch_bytes;
            for (int c = 0; c < 4; ++c)
                stats_.gpu_detiles_by_cause[c] += batch_by_cause[c];
            stats_.gpu_detiles_over_freed += batch_over_freed;
            stats_.gpu_detiles_partial_mip += batch_partial_mip;
        }
        DetileBuffer jobs = batch.jobs;
        DetileBuffer linear = batch.linear;
        GpuDetiler::HeapSlotLease heap_lease = batch.heap_slot_lease;
        batch.jobs = {};
        batch.linear = {};
        batch.heap_slot_lease = {};
        std::vector<uint32_t> overflow_slots;
        if (batch.output_heap_slots_overflow) {
            // Defer overflow slot release + null poisoning until q0_serial completes so the in-flight detile dispatch
            // never reads a prematurely nulled storage descriptor.
            overflow_slots.swap(batch.output_heap_slots);
            batch.output_heap_slots_overflow = false;
        }
        if (q0_serial) {
            detiler_.commit_slice(jobs, q0_serial);
            detiler_.commit_slice(linear, q0_serial);
            detiler_.commit_heap_slots(heap_lease, q0_serial);
        }
        if (fill_batch.total_n) {
            entry.callbacks.push_back([this, jobs, linear, heap_lease, overflow_slots = std::move(overflow_slots),
                                       q0_serial, fill_batch]() mutable {
                detiler_.release_slice(jobs);
                detiler_.release_slice(linear);
                detiler_.release_heap_slots(heap_lease);
                for (uint32_t slot : overflow_slots)
                    if (slot)
                        heaps_.release_image(slot, q0_serial);
                const uint64_t now = os::mono_ns();
                const uint64_t s2d = now > fill_batch.submit_ns ? (now - fill_batch.submit_ns) : 0;
                auto add_max = [](std::atomic<uint64_t>& dst, uint64_t v) {
                    uint64_t cur = dst.load(std::memory_order_relaxed);
                    while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
                    }
                };
                uint64_t sum_d_all = 0;
                uint64_t max_d_all = 0;
                for (int c = 0; c < 4; ++c) {
                    const uint64_t cn = fill_batch.cause_n[c];
                    if (!cn)
                        continue;
                    const uint64_t csum = fill_batch.cause_sum_f2s[c] + cn * s2d;
                    const uint64_t cmax = fill_batch.cause_max_f2s[c] + s2d;
                    auto& bc = detile_telemetry_.fill_to_sampled_cause[c];
                    bc.n.fetch_add(cn, std::memory_order_relaxed);
                    bc.sum_ns.fetch_add(csum, std::memory_order_relaxed);
                    add_max(bc.max_ns, cmax);
                    sum_d_all += csum;
                    if (cmax > max_d_all)
                        max_d_all = cmax;
                }
                detile_telemetry_.fill_to_sampled_n.fetch_add(fill_batch.total_n, std::memory_order_relaxed);
                detile_telemetry_.fill_to_sampled_sum_ns.fetch_add(sum_d_all, std::memory_order_relaxed);
                add_max(detile_telemetry_.fill_to_sampled_max_ns, max_d_all);
                if (fill_batch.f2m_n) {
                    detile_telemetry_.fill_to_mark_n.fetch_add(fill_batch.f2m_n, std::memory_order_relaxed);
                    detile_telemetry_.fill_to_mark_sum_ns.fetch_add(fill_batch.f2m_sum, std::memory_order_relaxed);
                    add_max(detile_telemetry_.fill_to_mark_max_ns, fill_batch.f2m_max);
                }
                if (fill_batch.mbf_n)
                    detile_telemetry_.mark_before_fill_n.fetch_add(fill_batch.mbf_n, std::memory_order_relaxed);
                if (fill_batch.m2s_n) {
                    detile_telemetry_.mark_to_submit_n.fetch_add(fill_batch.m2s_n, std::memory_order_relaxed);
                    detile_telemetry_.mark_to_submit_sum_ns.fetch_add(fill_batch.m2s_sum, std::memory_order_relaxed);
                    add_max(detile_telemetry_.mark_to_submit_max_ns, fill_batch.m2s_max);
                }
                detile_telemetry_.submit_to_done_n.fetch_add(fill_batch.total_n, std::memory_order_relaxed);
                detile_telemetry_.submit_to_done_sum_ns.fetch_add(fill_batch.total_n * s2d, std::memory_order_relaxed);
                add_max(detile_telemetry_.submit_to_done_max_ns, s2d);
            });
        } else {
            entry.callbacks.push_back(
                [this, jobs, linear, heap_lease, overflow_slots = std::move(overflow_slots), q0_serial]() mutable {
                    detiler_.release_slice(jobs);
                    detiler_.release_slice(linear);
                    detiler_.release_heap_slots(heap_lease);
                    for (uint32_t slot : overflow_slots)
                        if (slot)
                            heaps_.release_image(slot, q0_serial);
                });
        }
    }
    if (__builtin_expect(prepared.spot_check != nullptr, 0))
        record_detile_spot_check_locked(std::move(prepared.spot_check), cmd, entry, q0_serial);
    barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

} // namespace host::gfx
