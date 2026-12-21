// Checking-mode GPU-vs-CPU texture detile spot-checker, paged-detile invariant checks, and texture audit helpers.
// Strictly cold paths gated by relaxed atomic fast-exits in vk_detile.cpp.

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "diag/diag.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/frame_capture_internal.h"
#include "gfx/gfx_auditor.h"
#include "gfx/runtime_invariants.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_detile_internal.h"
#include "gfx/xg_layout.h"
#include "mem/xmem.h"

namespace host::gfx {

struct VkDeviceContext::DetileSpotCheckState {
    std::atomic<uint64_t> seq{0};
    std::atomic<bool> in_flight{false};
    std::atomic<bool> tamper_once_for_test{false};
    std::atomic<uint64_t> checks_run{0};
    std::atomic<uint64_t> mismatches{0};
    std::atomic<uint64_t> skipped_ineligible{0};
    std::atomic<uint64_t> skipped_busy{0};
    std::atomic<uint64_t> skipped_raced{0};
    std::atomic<uint64_t> staging_failed{0};
    std::atomic<uint64_t> staging_cap_atomic{0};
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void* staging_map = nullptr;
    uint64_t staging_cap = 0;
    std::vector<uint8_t> src_pages;
    std::vector<uint32_t> page_offsets;
    std::vector<uint8_t> cpu_linear;
};

template <>
void VkDeviceContext::PimplDeleter<VkDeviceContext::DetileSpotCheckState>::operator()(
    DetileSpotCheckState* p) const noexcept {
    delete p;
}

VkDeviceContext::PimplPtr<VkDeviceContext::DetileSpotCheckState> VkDeviceContext::make_detile_spot_check_state() {
    return PimplPtr<DetileSpotCheckState>(new DetileSpotCheckState{});
}

void VkDeviceContext::tamper_next_detile_spot_check_for_test() noexcept {
    detile_spot_->tamper_once_for_test.store(true, std::memory_order_release);
}

void VkDeviceContext::release_detile_spot_check_in_flight() noexcept {
    detile_spot_->in_flight.store(false, std::memory_order_release);
}

void VkDeviceContext::set_detile_spot_check_after_prepare_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> lk(test_seams_.detile_hook_mutex);
    test_seams_.detile_spot_check_after_prepare_hook = std::move(hook);
}

vk_detail::DetileSpotCheckJob::~DetileSpotCheckJob() {
    if (owner)
        owner->release_detile_spot_check_in_flight();
}

void VkDeviceContext::prepare_detile_spot_check(PreparedFixup& out, uint32_t spot_interval) {
    const std::shared_ptr<memory::DetileReadLease> batch_lease =
        out.leases.empty() ? std::shared_ptr<memory::DetileReadLease>{} : out.leases.back();
    for (int storage = 0; storage < 2 && !out.spot_check; ++storage) {
        const PreparedDetileBatch& batch = out.gpu_batches[storage];
        if (batch.plan.outputs.empty())
            continue;
        size_t out_idx = 0;
        const size_t n_out = batch.plan.outputs.size();
        for (size_t t = 0; t < batch.set.size() && !out.spot_check; ++t) {
            while (out_idx < n_out && batch.plan.outputs[out_idx].texture < t)
                ++out_idx;
            if (out_idx >= n_out || batch.plan.outputs[out_idx].texture != t)
                continue;
            const size_t t_out_begin = out_idx;
            while (out_idx < n_out && batch.plan.outputs[out_idx].texture == t)
                ++out_idx;
            const size_t t_out_end = out_idx;

            const uint64_t seq = detile_spot_->seq.fetch_add(1, std::memory_order_relaxed);
            if ((seq % spot_interval) != 0u)
                continue;
            if (detile_spot_->in_flight.exchange(true, std::memory_order_acq_rel)) {
                detile_spot_->skipped_busy.fetch_add(1, std::memory_order_relaxed);
                break;
            }

            auto job = std::make_shared<DetileSpotCheckJob>();
            job->owner = this;

            const Image* img = batch.set[t].first;
            const DetileSource& src = batch.src[t];
            bool eligible = img && img->image && img->samples == 1u && img->aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
                            !dxgi_format_has_depth(img->dxgi_format) && !dxgi_format_has_stencil(img->dxgi_format) &&
                            (img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u &&
                            img->format != VK_FORMAT_UNDEFINED &&
                            vk_format_holds_dxgi_bytes(img->format, img->dxgi_format) && !src.page_bdas.empty();
            const DetileOutput* picked = nullptr;
            uint64_t picked_linear_bytes = 0;
            uint32_t sub_p0 = 0, sub_p1 = 0;
            if (eligible) {
                const FormatMetrics fm = format_metrics(img->dxgi_format);
                const bool is_3d = img->type == VK_IMAGE_TYPE_3D || src.desc.dimension == 4u;
                struct EligibleOutput {
                    const DetileOutput* out = nullptr;
                    uint64_t linear_bytes = 0;
                    uint32_t p0 = 0;
                    uint32_t p1 = 0;
                };
                std::vector<EligibleOutput> eligible_outputs;
                eligible_outputs.reserve(t_out_end - t_out_begin);
                for (size_t oi = t_out_begin; oi < t_out_end; ++oi) {
                    const DetileOutput& o = batch.plan.outputs[oi];
                    if (o.bytes_per_element == 0u || o.bytes_per_element != fm.bytes_per_element)
                        continue;
                    if (o.mip >= img->mips)
                        continue;
                    if (is_3d ? (o.layer != 0u) : (o.layer >= img->layers))
                        continue;
                    const uint64_t lb = static_cast<uint64_t>(o.width) * o.bytes_per_element * o.height * o.depth;
                    if (lb == 0u || lb > kMaxDetileSpotCheckBytes)
                        continue;
                    uint32_t p0 = 0, p1 = 0;
                    if (!xg_subresource_page_range(src.desc, o.subresource, src.layout_va_offset, p0, p1) ||
                        p1 > src.page_bdas.size() || (p1 - p0) > kMaxDetileSpotCheckPages)
                        continue;
                    eligible_outputs.push_back({&o, lb, p0, p1});
                }
                if (eligible_outputs.empty()) {
                    eligible = false;
                } else {
                    const uint64_t sample_idx = seq / spot_interval;
                    const EligibleOutput& chosen = eligible_outputs[sample_idx % eligible_outputs.size()];
                    picked = chosen.out;
                    picked_linear_bytes = chosen.linear_bytes;
                    sub_p0 = chosen.p0;
                    sub_p1 = chosen.p1;
                }
            }
            uint64_t origin_page = 0;
            bool has_live_source = false;
            bool snapshot_raced = false;
            std::vector<uint32_t> live_pages;
            if (eligible) {
                constexpr uint64_t kPage = host::mem::kPageSize;
                const uint64_t origin = img->guest_va - img->guest_layout_offset;
                origin_page = origin & ~(kPage - 1);
                if (!gpu_memory_.snapshot_detile_source_pages(origin_page, src.page_bdas, batch_lease, sub_p0, sub_p1,
                                                              detile_spot_->src_pages, detile_spot_->page_offsets,
                                                              &has_live_source, &live_pages, &snapshot_raced)) {
                    eligible = false;
                }
            }
            if (!eligible) {
                if (snapshot_raced)
                    detile_spot_->skipped_raced.fetch_add(1, std::memory_order_relaxed);
                else
                    detile_spot_->skipped_ineligible.fetch_add(1, std::memory_order_relaxed);
                job.reset(); // releases detile_spot_->in_flight
                continue;
            }

            job->image = img->image;
            job->xg_desc = src.desc;
            job->image_id = img->image_id;
            job->guest_va = img->guest_va;
            job->origin_page_va = origin_page;
            job->layout_va_offset = src.layout_va_offset;
            job->linear_bytes = picked_linear_bytes;
            job->subresource = picked->subresource;
            job->image_mip = picked->mip;
            job->full_mip = img->first_mip + picked->mip;
            job->layer = picked->layer;
            job->dxgi_fmt = img->dxgi_format;
            job->mip_w = std::max(1u, img->width >> picked->mip);
            job->mip_h = std::max(1u, img->height >> picked->mip);
            job->mip_d = (img->type == VK_IMAGE_TYPE_3D) ? std::max(1u, img->depth >> picked->mip) : 1u;
            job->storage_path = (storage == 1);
            job->has_live_source = has_live_source;
            job->live_pages = std::move(live_pages);
            out.spot_check = std::move(job);
            {
                std::function<void()> after_prep;
                {
                    std::lock_guard<std::mutex> lk(test_seams_.detile_hook_mutex);
                    after_prep = test_seams_.detile_spot_check_after_prepare_hook;
                }
                if (after_prep)
                    after_prep();
            }
        }
    }
}

void VkDeviceContext::record_detile_spot_check_locked(std::shared_ptr<DetileSpotCheckJob> job, VkCommandBuffer cmd,
                                                      Retire& entry, uint64_t q0_serial) {
    const bool can_record = q0_serial != 0u && !device_lost_.load(std::memory_order_acquire);
    if (can_record && ensure_detile_spot_check_staging(job->linear_bytes)) {
        VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        ib.srcStageMask = job->storage_path ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
        ib.srcAccessMask = job->storage_path ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        ib.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = job->image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, job->image_mip, 1u, job->layer, 1u};

        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.imageMemoryBarrierCount = 1;
        pre_dep.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, job->image_mip, job->layer, 1u};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {job->mip_w, job->mip_h, job->mip_d};
        vkCmdCopyImageToBuffer(cmd, job->image, VK_IMAGE_LAYOUT_GENERAL, detile_spot_->staging_buf, 1, &region);

        VkBufferMemoryBarrier2 post_bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        post_bb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        post_bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        post_bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        post_bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        post_bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_bb.buffer = detile_spot_->staging_buf;
        post_bb.offset = 0;
        post_bb.size = job->linear_bytes;

        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.bufferMemoryBarrierCount = 1;
        post_dep.pBufferMemoryBarriers = &post_bb;
        vkCmdPipelineBarrier2(cmd, &post_dep);

        entry.callbacks.push_back([this, job = std::move(job)]() mutable {
            finish_detile_spot_check(*job);
            job.reset(); // releases detile_spot_->in_flight strictly after readback & compare
        });
    } else {
        if (can_record)
            detile_spot_->staging_failed.fetch_add(1, std::memory_order_relaxed);
        job.reset(); // releases detile_spot_->in_flight immediately
    }
}

void VkDeviceContext::set_detile_spot_check_interval_for_test(uint32_t interval) noexcept {
    detile_spot_check_interval_.store(interval, std::memory_order_release);
}

void VkDeviceContext::reset_detile_spot_check_stats_for_test() noexcept {
    detile_spot_->seq.store(0, std::memory_order_relaxed);
    detile_spot_->checks_run.store(0, std::memory_order_relaxed);
    detile_spot_->mismatches.store(0, std::memory_order_relaxed);
    detile_spot_->skipped_ineligible.store(0, std::memory_order_relaxed);
    detile_spot_->skipped_busy.store(0, std::memory_order_relaxed);
    detile_spot_->skipped_raced.store(0, std::memory_order_relaxed);
    detile_spot_->staging_failed.store(0, std::memory_order_relaxed);
    detile_spot_->tamper_once_for_test.store(false, std::memory_order_release);
}

VkDeviceContext::DetileSpotCheckStats VkDeviceContext::detile_spot_check_stats() const noexcept {
    DetileSpotCheckStats s{};
    s.checks_run = detile_spot_->checks_run.load(std::memory_order_relaxed);
    s.mismatches = detile_spot_->mismatches.load(std::memory_order_relaxed);
    s.skipped_ineligible = detile_spot_->skipped_ineligible.load(std::memory_order_relaxed);
    s.skipped_busy = detile_spot_->skipped_busy.load(std::memory_order_relaxed);
    s.skipped_raced = detile_spot_->skipped_raced.load(std::memory_order_relaxed);
    s.staging_failed = detile_spot_->staging_failed.load(std::memory_order_relaxed);
    s.staging_capacity_bytes = detile_spot_->staging_cap_atomic.load(std::memory_order_relaxed);
    return s;
}

std::string VkDeviceContext::format_detile_spot_check_summary() const {
    const DetileSpotCheckStats s = detile_spot_check_stats();
    const uint32_t interval = detile_spot_check_interval_.load(std::memory_order_relaxed);
    if (interval == 0u && s.checks_run == 0 && s.mismatches == 0 && s.skipped_ineligible == 0 && s.skipped_busy == 0 &&
        s.skipped_raced == 0 && s.staging_failed == 0)
        return {};
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "detile_spot_check(checks=%llu mismatches=%llu skipped_ineligible=%llu skipped_busy=%llu "
                  "skipped_raced=%llu staging_failed=%llu)",
                  static_cast<unsigned long long>(s.checks_run), static_cast<unsigned long long>(s.mismatches),
                  static_cast<unsigned long long>(s.skipped_ineligible),
                  static_cast<unsigned long long>(s.skipped_busy), static_cast<unsigned long long>(s.skipped_raced),
                  static_cast<unsigned long long>(s.staging_failed));
    return buf;
}

bool VkDeviceContext::ensure_detile_spot_check_staging(uint64_t bytes) {
    if (!device_ || bytes == 0 || bytes > kMaxDetileSpotCheckBytes)
        return false;
    if (detile_spot_->staging_buf != VK_NULL_HANDLE && detile_spot_->staging_map != nullptr &&
        detile_spot_->staging_cap >= bytes)
        return true;

    // Safe to destroy the old buffer because `detile_spot_->in_flight` excludes any concurrent GPU copy.
    // Never clear `detile_spot_->src_pages` / `detile_spot_->page_offsets` here: they hold the current job's snapshot.
    free_detile_spot_check_staging_buffer();

    const uint64_t cap = std::min<uint64_t>(kMaxDetileSpotCheckBytes, (bytes + 0xffffull) & ~0xffffull);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    gpu_memory_.card().share_between_queues(bci);
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf, &req);
    uint32_t mt = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX)
        mt = find_memory_type(req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(device_, buf, nullptr);
        return false;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        return false;
    }
    void* map = nullptr;
    if (vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS ||
        vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        gpu_memory_.card().free(mem);
        return false;
    }
    detile_spot_->staging_buf = buf;
    detile_spot_->staging_mem = mem;
    detile_spot_->staging_map = map;
    detile_spot_->staging_cap = cap;
    detile_spot_->staging_cap_atomic.store(cap, std::memory_order_release);
    return true;
}

void VkDeviceContext::free_detile_spot_check_staging_buffer() noexcept {
    if (device_) {
        if (detile_spot_->staging_map && detile_spot_->staging_mem)
            vkUnmapMemory(device_, detile_spot_->staging_mem);
        if (detile_spot_->staging_buf)
            vkDestroyBuffer(device_, detile_spot_->staging_buf, nullptr);
        if (detile_spot_->staging_mem)
            gpu_memory_.card().free(detile_spot_->staging_mem);
    }
    detile_spot_->staging_map = nullptr;
    detile_spot_->staging_buf = VK_NULL_HANDLE;
    detile_spot_->staging_mem = VK_NULL_HANDLE;
    detile_spot_->staging_cap = 0;
    detile_spot_->staging_cap_atomic.store(0, std::memory_order_release);
}

void VkDeviceContext::destroy_detile_spot_check_resources() noexcept {
    free_detile_spot_check_staging_buffer();
    std::vector<uint8_t>().swap(detile_spot_->src_pages);
    std::vector<uint32_t>().swap(detile_spot_->page_offsets);
    std::vector<uint8_t>().swap(detile_spot_->cpu_linear);
}

bool VkDeviceContext::verify_detile_spot_check_bytes(uint64_t image_id, uint64_t guest_va, uint32_t mip, uint32_t slice,
                                                     uint32_t dxgi_fmt, uint32_t width, uint32_t height, uint32_t depth,
                                                     const uint8_t* gpu_bytes, const uint8_t* cpu_bytes, size_t nbytes,
                                                     size_t* out_diff_off, uint8_t* out_got, uint8_t* out_want) {
    if (!gpu_bytes || !cpu_bytes || nbytes == 0)
        return true;
    if (std::memcmp(gpu_bytes, cpu_bytes, nbytes) == 0)
        return true;
    size_t diff_off = 0;
    while (diff_off < nbytes && gpu_bytes[diff_off] == cpu_bytes[diff_off])
        ++diff_off;
    const uint8_t got = gpu_bytes[diff_off];
    const uint8_t want = cpu_bytes[diff_off];
    if (out_diff_off)
        *out_diff_off = diff_off;
    if (out_got)
        *out_got = got;
    if (out_want)
        *out_want = want;
    DIAG(gpu_detile_mismatch,
         "img=%llu va=0x%llx mip=%u slice=%u fmt=%u dims=%ux%ux%u diff_off=%zu got=0x%02x want=0x%02x",
         static_cast<unsigned long long>(image_id), static_cast<unsigned long long>(guest_va), mip, slice, dxgi_fmt,
         width, height, depth, diff_off, unsigned(got), unsigned(want));
    return false;
}

void VkDeviceContext::finish_detile_spot_check(const DetileSpotCheckJob& job) {
    if (device_lost_.load(std::memory_order_acquire) || !detile_spot_->staging_map || job.linear_bytes == 0 ||
        job.linear_bytes > detile_spot_->staging_cap)
        return;

    std::vector<const uint8_t*> page_ptrs(detile_spot_->page_offsets.size(), nullptr);
    constexpr size_t kPage = host::mem::kPageSize;
    for (size_t p = 0; p < detile_spot_->page_offsets.size(); ++p) {
        const uint32_t off = detile_spot_->page_offsets[p];
        if (off != UINT32_MAX && static_cast<size_t>(off) + kPage <= detile_spot_->src_pages.size())
            page_ptrs[p] = detile_spot_->src_pages.data() + off;
    }

    if (!xg_cpu_detile_subresource_paged(job.xg_desc, job.subresource, page_ptrs.data(), page_ptrs.size(),
                                         job.layout_va_offset, detile_spot_->cpu_linear) ||
        detile_spot_->cpu_linear.size() != job.linear_bytes) {
        detile_spot_->skipped_ineligible.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (__builtin_expect(detile_spot_->tamper_once_for_test.exchange(false, std::memory_order_acq_rel), 0) &&
        !detile_spot_->cpu_linear.empty()) {
        detile_spot_->cpu_linear[0] ^= 0x5Au;
    }

    const auto* gpu_bytes = static_cast<const uint8_t*>(detile_spot_->staging_map);
    const size_t nbytes = static_cast<size_t>(job.linear_bytes);
    if (std::memcmp(gpu_bytes, detile_spot_->cpu_linear.data(), nbytes) == 0) {
        detile_spot_->checks_run.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (job.has_live_source &&
        !gpu_memory_.verify_detile_source_pages_unchanged(job.origin_page_va, job.live_pages, detile_spot_->src_pages,
                                                          detile_spot_->page_offsets)) {
        detile_spot_->skipped_raced.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    detile_spot_->checks_run.fetch_add(1, std::memory_order_relaxed);
    if (!verify_detile_spot_check_bytes(job.image_id, job.guest_va, job.full_mip, job.layer, job.dxgi_fmt, job.mip_w,
                                        job.mip_h, job.mip_d, gpu_bytes, detile_spot_->cpu_linear.data(), nbytes)) {
        detile_spot_->mismatches.fetch_add(1, std::memory_order_relaxed);
    }
}

namespace detile_detail {

DetileSourceKind classify_paged_detile_audit_source(const DetileSource& src,
                                                    std::span<const std::pair<uint32_t, uint32_t>> selected_pages,
                                                    bool is_arena_alias, bool has_card_written_source,
                                                    bool batch_has_host_chunk_reads, bool has_lease) noexcept {
    // Read-only classification strictly from DetileBatchPlan page BDAs (never calls gpu_memory_.stats(),
    // avoiding lock/drain/reclaim side effects under audit). Arena-alias VAs are not in
    // host::mem::frame_at, so rely on `page_bdas[p] != 0` which GpuMemory already zeroes for unmapped/zero
    // pages.
    bool any_selected = false;
    bool all_zero_pages = true;
    auto check_range = [&](uint64_t p0, uint64_t p1) {
        for (uint64_t p = p0; p < p1; ++p) {
            any_selected = true;
            if (p < src.page_bdas.size() && src.page_bdas[p] != 0) {
                all_zero_pages = false;
                return;
            }
        }
    };
    if (selected_pages.empty()) {
        check_range(0, src.page_bdas.size());
    } else {
        for (const auto& [p0, p1] : selected_pages) {
            check_range(p0, p1);
            if (!all_zero_pages)
                break;
        }
    }
    if (any_selected && all_zero_pages)
        return DetileSourceKind::Zero;
    if (!is_arena_alias || has_card_written_source)
        return DetileSourceKind::Mirror;
    if (batch_has_host_chunk_reads)
        return DetileSourceKind::HostChunk;
    if (has_lease)
        return DetileSourceKind::HostSnap;
    return DetileSourceKind::Mirror;
}

void check_paged_detile_invariants(const Image* img, uint32_t mask, const DetileSource& src,
                                   std::span<const std::pair<uint32_t, uint32_t>> selected_pages) noexcept {
    constexpr uint64_t page = host::mem::kPageSize;
    auto& inv = RuntimeInvariants::instance();
    auto check_inv_range = [&](uint64_t p0, uint64_t p1) {
        for (uint64_t p = p0; p < p1; ++p) {
            if (p >= src.page_bdas.size() || src.page_bdas[p] == 0) {
                const uint64_t page_off = p * page >= src.layout_va_offset ? (p * page - src.layout_va_offset) : 0;
                inv.note_detile_unmapped_page(img->image_id, img->guest_va, img->first_mip, mask, p, page_off,
                                              src.page_bdas.size());
            }
        }
    };
    if (selected_pages.empty())
        check_inv_range(0, src.page_bdas.size());
    else
        for (const auto& [p0, p1] : selected_pages)
            check_inv_range(p0, p1);
}

void audit_detiled_texture(memory::GpuMemory& gpu_memory, const Image* img, DetileSourceKind src_kind,
                           bool is_arena_alias, std::vector<uint8_t>& audit_page_buf) {
    bool has_crc = false;
    uint32_t crc = 0;
    bool source_first_page_zero = false;
    const bool skip_cpu_zero_check = src_kind == DetileSourceKind::Mirror || src_kind == DetileSourceKind::Zero;
    if (img->guest_va != 0 && img->guest_bytes != 0) {
        const size_t n = size_t(std::min<uint64_t>(img->guest_bytes, host::mem::kPageSize));
        audit_page_buf.resize(n);
        const bool read_ok = is_arena_alias
                                 ? gpu_memory.try_read_alias_bytes(img->guest_va, n, audit_page_buf.data())
                                 : frame_capture_detail::read_memory(img->guest_va, audit_page_buf.data(), n);
        if (read_ok) {
            has_crc = true;
            crc = crc32_bytes(audit_page_buf.data(), n);
            if (!skip_cpu_zero_check)
                source_first_page_zero = bytes_all_zero(audit_page_buf.data(), n);
        }
    }
    GfxAuditor::TextureInfo ti{};
    ti.image_id = img->image_id;
    ti.gpu_va = img->guest_va;
    ti.guest_bytes = img->guest_bytes;
    ti.width = img->width;
    ti.height = img->height;
    ti.mips = img->mips;
    ti.first_mip = img->first_mip;
    ti.total_mips = img->xg_desc.mip_levels ? uint32_t(img->xg_desc.mip_levels) : (img->first_mip + img->mips);
    ti.dxgi_fmt = img->dxgi_format;
    ti.streamed = img->memory_class == memory::MemClass::Streamed || img->streamed_managed ||
                  img->contents_from_guest.load(std::memory_order_relaxed);
    GfxAuditor::instance().on_detile(ti, src_kind, has_crc, crc, source_first_page_zero);
}

} // namespace detile_detail

} // namespace host::gfx
