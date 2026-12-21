#include "gfx/native_binding_abi.h"
#include "gfx/vk_translate_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

bool host::gfx::VkDeviceContext::zrop_cbv_backing_live(uint64_t address, uint64_t bytes) {
    uint64_t guest_va = 0;
    if (gpu_memory_.find_guest_for_device(address, address, guest_va) != memory::GpuMemory::DeviceLookupResult::Found)
        return false;
    memory::GpuMemory::CaptureRange backing{};
    const memory::GpuSpan span = gpu_memory_.existing_capture_span(guest_va, address, bytes, &backing);
    return span.buffer && span.device_address == address && span.bytes >= bytes && address >= backing.address;
}

namespace host::gfx::xlat_detail {

namespace {

struct ImageRefGuard {
    Image* img = nullptr;
    ~ImageRefGuard() {
        if (img)
            img->release();
    }
};

constexpr bool is_exact_depth_fmt(VkFormat f) noexcept {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

constexpr bool is_float_depth_fmt(VkFormat f) noexcept {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

constexpr bool is_2d_view(VkImageViewType t) noexcept {
    return t == VK_IMAGE_VIEW_TYPE_2D_ARRAY || t == VK_IMAGE_VIEW_TYPE_2D;
}

bool subresources_overlap(const Image* a, uint32_t a_mip, uint32_t a_layer, uint32_t a_layers, const Image* b,
                          uint32_t b_mip, uint32_t b_layer, uint32_t b_layers) noexcept {
    if (a != b)
        return false;
    return a_mip == b_mip && a_layer < b_layer + b_layers && b_layer < a_layer + a_layers;
}

// Validates a buffer V# CBV descriptor slot, checks live physical VkBuffer backing (FrameArena fast path or GpuMemory
// capture span), and extracts its live GPU BDA without touching guest CBV payload memory.
bool parse_cbv_slot_bda(VkDeviceContext& ctx, uint64_t& cached_fa_lo, uint64_t& cached_fa_hi, uint64_t cbv_slot_va,
                        uint64_t req_bytes, uint64_t& out_dev_va, uint32_t out_slot_words[8], bool& out_is_persistent,
                        uint64_t& out_pre_unmap_seq, uint32_t& out_mapping_gen,
                        DepthCopyFallbackReason& out_reason) noexcept {
    out_is_persistent = false;
    out_pre_unmap_seq = 0;
    if (__builtin_expect(ctx.descriptor_heaps().is_guest_range_gpu_written(cbv_slot_va, 16), 0)) {
        out_reason = DepthCopyFallbackReason::CbvDescriptor;
        return false;
    }
    std::memcpy(out_slot_words, memory::descriptor_read_ptr(reinterpret_cast<const void*>(cbv_slot_va), 32), 32);
    // Reject non-buffer descriptors (TYPE != 0 in w3[31:30]); sign-extend bit 47 for canonical 48-bit BDAs
    // (RADV can place buffers in the upper half 0xffff8...).
    if ((out_slot_words[3] >> 30u) != 0u) {
        out_reason = DepthCopyFallbackReason::CbvDescriptor;
        return false;
    }
    const uint64_t dev_va =
        uint64_t(int64_t((uint64_t(out_slot_words[0]) | (uint64_t(out_slot_words[1] & 0xFFFFu) << 32u)) << 16) >> 16);
    if (!dev_va || (dev_va & 3ull) != 0ull || dev_va > UINT64_MAX - req_bytes) {
        out_reason = DepthCopyFallbackReason::CbvDescriptor;
        return false;
    }
    const uint32_t stride = (out_slot_words[1] >> 16u) & 0x3FFFu;
    const uint64_t bytes = stride ? uint64_t(out_slot_words[2]) * stride : uint64_t(out_slot_words[2]);
    if (bytes < req_bytes) {
        out_reason = DepthCopyFallbackReason::CbvDescriptor;
        return false;
    }
    uint64_t fa_lo = cached_fa_lo;
    uint64_t fa_hi = cached_fa_hi;
    if (__builtin_expect(fa_hi == 0, 0)) {
        if (ctx.gpu_memory().frame_arena_device_range(fa_lo, fa_hi)) {
            cached_fa_lo = fa_lo;
            cached_fa_hi = fa_hi;
        }
    }
    if (__builtin_expect(dev_va >= fa_lo && dev_va < fa_hi && req_bytes <= fa_hi - dev_va, 1)) {
        out_dev_va = dev_va;
        out_is_persistent = false;
        return true;
    }
    // Capture the unmap sequence before resolving residency so Execute can detect an intervening unmap.
    out_pre_unmap_seq = ctx.gpu_memory().unmap_seq();
    out_mapping_gen = ctx.native_buffer_mapping_gen();
    if (!ctx.zrop_cbv_backing_live(dev_va, req_bytes)) {
        out_reason = DepthCopyFallbackReason::CbvDescriptor;
        return false;
    }
    out_dev_va = dev_va;
    out_is_persistent = true;
    return true;
}

VkMemoryBarrier2 make_cbv_bda_pre_barrier(bool vs_reads_cbv) noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask =
        (vs_reads_cbv ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT : 0ull) | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    return mb;
}

VkMemoryBarrier2 make_cbv_bda_post_barrier(bool vs_reads_cbv) noexcept {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask =
        (vs_reads_cbv ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT : 0ull) | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    mb.srcAccessMask = 0;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    return mb;
}

VkImageMemoryBarrier2 make_zrop_src_pre_barrier(const Image* img, uint32_t mip, uint32_t base_layer,
                                                uint32_t layer_count) noexcept {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img->image;
    b.subresourceRange = {img->aspects, mip, 1u, base_layer, layer_count};
    return b;
}

VkImageMemoryBarrier2 make_zrop_src_post_barrier(const Image* img, uint32_t mip, uint32_t base_layer,
                                                 uint32_t layer_count) noexcept {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    b.srcAccessMask = 0;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img->image;
    b.subresourceRange = {img->aspects, mip, 1u, base_layer, layer_count};
    return b;
}

VkImageMemoryBarrier2 make_zrop_dst_pre_barrier(const Image* img, uint32_t mip, uint32_t base_layer,
                                                uint32_t layer_count) noexcept {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                      VK_ACCESS_2_SHADER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img->image;
    b.subresourceRange = {img->aspects, mip, 1u, base_layer, layer_count};
    return b;
}

VkImageMemoryBarrier2 make_zrop_dst_post_barrier(const Image* img, uint32_t mip, uint32_t base_layer,
                                                 uint32_t layer_count) noexcept {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    b.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                      VK_ACCESS_2_SHADER_WRITE_BIT;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img->image;
    b.subresourceRange = {img->aspects, mip, 1u, base_layer, layer_count};
    return b;
}

bool is_valid_gather_src_view(const Image* src_img, const ViewKey& sk) noexcept {
    const bool src_is_depth = sk.aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
                              (src_img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 && sk.format == src_img->format;
    const bool src_is_r32_or_r16 = sk.aspect == VK_IMAGE_ASPECT_COLOR_BIT && sk.format == src_img->format &&
                                   (sk.format == VK_FORMAT_R32_SFLOAT || sk.format == VK_FORMAT_R16_UNORM);
    return !sk.empty_mip_range && is_2d_view(sk.type) && (src_is_depth || src_is_r32_or_r16) && sk.mip_count != 0u &&
           !sk.has_min_lod() && (sk.swizzle[0] == 0u || sk.swizzle[0] == uint8_t(VK_COMPONENT_SWIZZLE_R));
}

// Element byte size for GFX10 unified buffer format ids 1..77 (exact parity with TexelElementBytes / kBufFmt[78]).
// Returns 0 for invalid format id 0 or > 77.
constexpr uint32_t gfx10_buf_format_esize(uint32_t fmt) noexcept {
    if (fmt == 0u || fmt > 77u)
        return 0u;
    if (fmt <= 6u)
        return 1u; // FL_8
    if (fmt <= 19u)
        return 2u; // FL_16, FL_8_8
    if (fmt <= 61u)
        return 4u; // FL_32, FL_16_16, FL_10_11_11, FL_11_11_10, FL_10_10_10_2, FL_2_10_10_10, FL_8_8_8_8
    if (fmt <= 71u)
        return 8u; // FL_32_32, FL_16_16_16_16
    if (fmt <= 74u)
        return 12u; // FL_32_32_32
    return 16u;     // FL_32_32_32_32
}

bool guest_va_ranges_overlap(const GuestVaRanges& ranges, uint64_t lo, uint64_t hi) noexcept {
    for (uint8_t i = 0; i < ranges.count; ++i)
        if (ranges.ranges[i].lo < hi && lo < ranges.ranges[i].hi)
            return true;
    return false;
}

struct ZeroFillCounters {
    std::atomic<uint64_t> lowered_fills{0};
    std::atomic<uint64_t> lowered_noops{0};
    std::atomic<uint64_t> lowered_bytes{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> fb_precondition{0};
    std::atomic<uint64_t> fb_binder_or_layout{0};
    std::atomic<uint64_t> fb_table_or_witness{0};
    std::atomic<uint64_t> fb_descriptor{0};
    std::atomic<uint64_t> fb_split_span{0};
    std::atomic<uint64_t> fb_index_overflow{0};
    std::atomic<uint64_t> fb_alignment{0};
    std::atomic<uint64_t> fb_backing_span{0};
};
ZeroFillCounters g_zero_fill_counters{};

} // namespace

ZeroFillPlan plan_compute_graph_zero_fill(const uint32_t slot_w[8], uint32_t c0, uint32_t c1, uint32_t gx, uint32_t gy,
                                          uint32_t gz) noexcept {
    ZeroFillPlan plan{};
    // Zero active lanes: shader branches over descriptor load and store (`s_cbranch_execz -> s_endpgm`).
    if (!gx || !gy || !gz || !c1) {
        plan.status = ZeroFillPlan::Status::NoOp;
        plan.needs_slot_witness = false;
        return plan;
    }

    const bool native_tagged = native_abi::is_native_tagged(slot_w);
    plan.is_native_tagged = native_tagged;
    if (native_tagged) {
        // Modern native-v1 typed buffer UAV: Tensor(0) writes through `gNativeTexelRw*[view.texel]` where
        // `view.texel = SlotKind(w7) == BufTyped ? w5 : 0`. Require writable BufTyped with non-zero texel view.
        if (native_abi::slot_kind(slot_w) != native_abi::SlotKind::BufTyped ||
            (slot_w[native_abi::kWordTag] & native_abi::kFlagWritable) == 0u ||
            (slot_w[native_abi::kWordTag] & native_abi::kFlagArenaWindow) != 0u || slot_w[native_abi::kWordAux] == 0u) {
            plan.status = ZeroFillPlan::Status::FallbackDescriptor;
            return plan;
        }
    } else if ((slot_w[4] | slot_w[5] | slot_w[6] | slot_w[7]) != 0u) {
        // Reject image T# descriptors (untagged with non-zero w4..w7).
        plan.status = ZeroFillPlan::Status::FallbackDescriptor;
        return plan;
    }

    const uint32_t w0 = slot_w[0];
    const uint32_t w1 = slot_w[1];
    const uint32_t w2 = slot_w[2];
    const uint32_t w3 = slot_w[3];

    // Reject bit-47 split-span descriptors (cross-VkBuffer spans require shader-side resolution).
    if ((w1 & 0x8000u) != 0u) {
        plan.status = ZeroFillPlan::Status::FallbackSplitSpan;
        return plan;
    }

    // Verify canonical typed/structured buffer V#: TYPE=0, ADD_TID=0, INDEX_STRIDE=0, SWIZZLE/CACHE_SWIZZLE=0,
    // OOB_SELECT in {0, 1}.
    if ((w3 >> 30u) != 0u || ((w3 >> 23u) & 1u) != 0u || ((w3 >> 21u) & 3u) != 0u || (w1 >> 30u) != 0u) {
        plan.status = ZeroFillPlan::Status::FallbackDescriptor;
        return plan;
    }
    const uint32_t oob_select = (w3 >> 28u) & 3u;
    if (oob_select != 0u && oob_select != 1u) {
        plan.status = ZeroFillPlan::Status::FallbackDescriptor;
        return plan;
    }

    const uint32_t fmt = (w3 >> 12u) & 0x7Fu;
    const uint32_t esize = gfx10_buf_format_esize(fmt);
    const uint32_t stride = (w1 >> 16u) & 0x3FFFu;
    const uint64_t base_dev_va = uint64_t(w0) | (uint64_t(w1 & 0xFFFFu) << 32u);
    // Require stride == esize > 0 for contiguous non-overlapping elements (also guarantees esize <= stride for OOB 0).
    if (!esize || stride != esize || !base_dev_va) {
        plan.status = ZeroFillPlan::Status::FallbackDescriptor;
        return plan;
    }
    if (native_tagged) {
        const uint32_t tag_stride = slot_w[native_abi::kWordTag] & native_abi::kStrideMask;
        const uint64_t view_bytes = uint64_t(w2) * uint64_t(stride);
        if (tag_stride != stride || uint64_t(slot_w[native_abi::kWordBytes]) != view_bytes) {
            plan.status = ZeroFillPlan::Status::FallbackDescriptor;
            return plan;
        }
    }

    // Verify no 32-bit wrap in (GroupID.x << 6) or ((c0 << 3) + (tid << 2)).
    if (uint64_t(gx) > 0x04000000ull) {
        plan.status = ZeroFillPlan::Status::FallbackIndexOverflow;
        return plan;
    }
    const uint64_t grid_threads = uint64_t(gx) * 64ull;
    const uint64_t active_count = std::min<uint64_t>(uint64_t(c1), grid_threads);
    // c0 = GraphOutputOffset() is in 2-element (8-halfword = 16 B for half4) units:
    // ((c0 << 3) + (tid << 2)) >> 2 == (c0 << 1) + tid when 4 * ((c0 << 1) + active_count - 1) <= UINT32_MAX.
    const uint64_t start_idx = uint64_t(c0) * 2ull;
    if (start_idx >= 0x40000000ull || active_count > 0x40000000ull - start_idx) {
        plan.status = ZeroFillPlan::Status::FallbackIndexOverflow;
        return plan;
    }

    // Clamp to V# NUM_RECORDS (w2): for OOB_SELECT 0/1 with boff=0 and stride==esize, lane writes iff index < w2.
    const uint64_t num_records = uint64_t(w2);
    const uint64_t written_elems =
        (start_idx < num_records) ? std::min<uint64_t>(active_count, num_records - start_idx) : 0ull;

    plan.esize = esize;
    plan.base_dev_va = base_dev_va;
    plan.written_elems = written_elems;

    if (written_elems == 0ull) {
        plan.status = ZeroFillPlan::Status::NoOp;
        plan.needs_slot_witness = true;
        return plan;
    }

    const uint64_t byte_offset = start_idx * uint64_t(esize);
    const uint64_t fill_bytes = written_elems * uint64_t(esize);
    if (base_dev_va > UINT64_MAX - byte_offset || base_dev_va + byte_offset > UINT64_MAX - fill_bytes) {
        plan.status = ZeroFillPlan::Status::FallbackIndexOverflow;
        return plan;
    }
    const uint64_t fill_dev_va = base_dev_va + byte_offset;

    // vkCmdFillBuffer requires 4-byte aligned offset and size (VUID-vkCmdFillBuffer-dstOffset-00025 / -size-00028).
    if ((fill_dev_va & 3ull) != 0ull || (fill_bytes & 3ull) != 0ull) {
        plan.status = ZeroFillPlan::Status::FallbackAlignment;
        return plan;
    }

    plan.status = ZeroFillPlan::Status::Fill;
    plan.needs_slot_witness = true;
    plan.byte_offset = byte_offset;
    plan.fill_dev_va = fill_dev_va;
    plan.fill_bytes = fill_bytes;
    return plan;
}

bool Translator::try_lower_depth_copy(const CmdDraw* c, const DispatchShape& shape, uint64_t prog_hash,
                                      DepthCopyFallbackReason& out_reason) {
    if (prog_hash == kComputeGraphZeroOpHash)
        return try_lower_zero_fill(c, shape, out_reason);
    if (prog_hash == kImCopyDepthHash || prog_hash == kImCopyDepthStencilHash)
        return try_lower_im_depth_copy(c, shape, prog_hash, out_reason);
    if (prog_hash != kShadowDepthCopyHash)
        return try_lower_im_depth_downsample(c, shape, prog_hash, out_reason);

    using R = DepthCopyFallbackReason;
    auto fallback = [&](R reason) noexcept -> bool {
        out_reason = reason;
        count_depth_copy_native_fallback(reason);
        return false;
    };

    // Environment & dispatch-shape preconditions (keep lowering active during capturing_ so F9/FrameCapture never
    // falls back to forbidden depth-UAV compute dispatches).
    if (ctx_.config().diag.shader_is_overridden(kShadowDepthCopyHash) || active_queries_ != 0 ||
        statistics_queries_ != 0 || !shape.ok || shape.by_threads ||
        compute_info_.launch != LaunchLayout::RootRegisters || compute_info_.console_group[0] != 16u ||
        compute_info_.console_group[1] != 16u || compute_info_.console_group[2] != 1u ||
        (bind_flags_ & kBindRootBeforeSig) != 0 || !ctx_.shader_output_layer_enabled())
        return fallback(R::Precondition);

    const uint32_t gx = shape.count[0];
    const uint32_t gy = shape.count[1];
    const uint32_t gz = shape.count[2];
    if (!gx || !gy || !gz)
        return fallback(R::Precondition);

    ensure_binder();
    if (!binder_ || binder_->table_form())
        return fallback(R::BinderOrLayout);
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    if (compute_info_.root_key != 0 && compute_info_.root_key != binder_->bound_key(true))
        return fallback(R::BinderOrLayout);

    const RootLayout* layout = binder_->layout(true);
    if (!layout || layout->parameters.empty() || layout->parameters[0].parameter_type != 0u)
        return fallback(R::BinderOrLayout);

    // shadowSmartBlit:CS_DepthCopy (shader 23554, hash 0xe111bb0e6b75de59) table0 layout:
    //   +0x00 t71 SRV Texture2DArray (32B T#)
    //   +0x20 u6  UAV Texture2DArray (32B T#)
    //   +0x40 b5  CBV CBuffer        (16B V# in 32B slot): {float inv_w, float inv_h, uint src_base, uint dst_base}
    constexpr uint64_t kTableBytes = 96ull;
    const uint64_t table0 = binder_->view_value(true, 0) & RootValues::kValueMask;
    const HeapBinding& heap = binder_->resource_heap();
    if (!table0 || !heap.game_va || table0 < heap.game_va || heap.bytes < kTableBytes ||
        (table0 - heap.game_va) > heap.bytes - kTableBytes)
        return fallback(R::TableBoundsOrUnwitnessable);

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    if (heaps.is_guest_slot_unwitnessable(table0, kTableBytes) ||
        same_cl_write_ranges_.overlaps(table0, table0 + kTableBytes))
        return fallback(R::TableBoundsOrUnwitnessable);

    uint32_t srv_w[8];
    std::memcpy(srv_w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(table0), 32), 32);
    if (!native_abi::slot_is_image(srv_w))
        return fallback(R::SrvDescriptor);
    const uint32_t srv_idx = srv_w[0] & (DescriptorHeapStore::kMaxImageIndex - 1u);
    if (!srv_idx || srv_idx >= heaps.image_capacity() || heaps.replaced(srv_idx) || heaps.rebind_inflight(srv_idx))
        return fallback(R::SrvDescriptor);
    const uint64_t srv_slot_gen = heaps.image_slot_gen(srv_idx);

    const auto* uav_word7 = reinterpret_cast<const uint32_t*>(table0 + 0x20u + 28u);
    const uint32_t uav_idx = read_uav_word7_cached(uav_word7);
    if (!uav_idx || !heaps.storage_twin(uav_idx))
        return fallback(R::UavNotTwin);

    uint64_t cbv_dev_va = 0;
    uint32_t cbv_slot_words[8]{};
    bool cbv_is_persistent = false;
    uint64_t cbv_pre_unmap_seq = 0;
    uint32_t cbv_mapping_gen = 0;
    {
        R cbv_fail = R::CbvDescriptor;
        if (!parse_cbv_slot_bda(ctx_, cached_fa_dev_lo_, cached_fa_dev_hi_, table0 + 0x40u, 16ull, cbv_dev_va,
                                cbv_slot_words, cbv_is_persistent, cbv_pre_unmap_seq, cbv_mapping_gen, cbv_fail))
            return fallback(cbv_fail);
    }

    ImageView* src_view = nullptr;
    ImageView* dst_view = nullptr;
    ImageRefGuard src_guard, dst_guard;
    heaps.with_owner(srv_idx, [&](void* raw) {
        auto* sv = static_cast<ImageView*>(raw);
        if (sv && sv->image && sv->image->try_retain()) {
            src_view = sv;
            src_guard.img = sv->image;
        }
    });
    heaps.with_owner(uav_idx, [&](void* raw) {
        auto* dv = static_cast<ImageView*>(raw);
        if (dv && dv->image && dv->image->try_retain()) {
            dst_view = dv;
            dst_guard.img = dv->image;
        }
    });
    if (!src_view || !dst_view)
        return fallback(R::ImageOrFormatMismatch);
    Image* src_img = src_guard.img;
    Image* dst_img = dst_guard.img;
    if (!src_img->image || !dst_img->image || src_img->type != VK_IMAGE_TYPE_2D || dst_img->type != VK_IMAGE_TYPE_2D ||
        src_img->samples != 1u || dst_img->samples != 1u)
        return fallback(R::ImageOrFormatMismatch);

    if (!is_exact_depth_fmt(dst_img->format) || !(dst_img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        !(dst_img->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !(src_img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        return fallback(R::ImageOrFormatMismatch);
    if (is_float_depth_fmt(dst_img->format) && !ctx_.unrestricted_float_depth_zrop_enabled())
        return fallback(R::ImageOrFormatMismatch);

    const ViewKey& sk = src_view->key;
    const ViewKey& dk = dst_view->key;
    if (!is_valid_gather_src_view(src_img, sk) || dk.empty_mip_range || !is_2d_view(dk.type) ||
        dk.aspect != VK_IMAGE_ASPECT_DEPTH_BIT || dk.format != dst_img->format || dk.mip_count != 1u)
        return fallback(R::ViewMismatch);

    const uint32_t src_mip = sk.base_mip;
    const uint32_t dst_mip = dk.base_mip;
    if (src_mip >= src_img->mips || dst_mip >= dst_img->mips || sk.layer_count == 0u || dk.layer_count == 0u ||
        sk.base_layer > src_img->layers || sk.layer_count > src_img->layers - sk.base_layer ||
        dk.base_layer > dst_img->layers || dk.layer_count > dst_img->layers - dk.base_layer ||
        dk.layer_count > ctx_.max_framebuffer_layers())
        return fallback(R::LayerBounds);

    if (subresources_overlap(src_img, src_mip, sk.base_layer, sk.layer_count, dst_img, dst_mip, dk.base_layer,
                             dk.layer_count) ||
        (src_img != dst_img && images_may_alias(src_img, dst_img)))
        return fallback(R::SelfOrAliasOverlap);

    const uint32_t src_w = std::max(1u, src_img->width >> src_mip);
    const uint32_t src_h = std::max(1u, src_img->height >> src_mip);
    const uint32_t dst_w = std::max(1u, dst_img->width >> dst_mip);
    const uint32_t dst_h = std::max(1u, dst_img->height >> dst_mip);
    const uint32_t render_w = uint32_t(std::min<uint64_t>(uint64_t(gx) * 32ull, dst_w));
    const uint32_t render_h = uint32_t(std::min<uint64_t>(uint64_t(gy) * 32ull, dst_h));
    if (!render_w || !render_h)
        return fallback(R::ExtentMismatch);

    const bool inputs_immutable_rc = memory::is_immutable_range_c(table0, kTableBytes);

    ViewKey pass_sk{};
    pass_sk.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    pass_sk.format = src_img->format;
    pass_sk.aspect = sk.aspect;
    pass_sk.base_mip = src_mip;
    pass_sk.mip_count = 1u;
    pass_sk.base_layer = sk.base_layer;
    pass_sk.layer_count = sk.layer_count;
    ViewKey pass_dk{};
    pass_dk.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    pass_dk.format = dst_img->format;
    pass_dk.aspect = dst_img->aspects;
    pass_dk.base_mip = dst_mip;
    pass_dk.mip_count = 1u;
    pass_dk.base_layer = dk.base_layer;
    pass_dk.layer_count = dk.layer_count;
    std::string why;
    ImageView* pass_src_view = ctx_.get_view(src_img, pass_sk, why);
    ImageView* pass_dst_view = ctx_.get_view(dst_img, pass_dk, why);
    if (!pass_src_view || !pass_dst_view)
        return fallback(R::ViewMismatch);

    const uint32_t src_heap_idx = ctx_.heap_index(pass_src_view, false);
    const VkImageView dst_vk_view = ctx_.ensure_image_view(pass_dst_view);
    uint32_t sampler_idx = 0;
    const VkPipeline zrop_pipe =
        ctx_.depth_zrop_pipeline(VkDeviceContext::DepthZropKind::ShadowCopyArray23554, dst_img->format, sampler_idx);
    if (!src_heap_idx || !dst_vk_view || !zrop_pipe)
        return fallback(R::ViewMismatch);

    // Lower directly to a layered fullscreen Z-ROP pass reading live GPU SRV + live GPU CBV b5.
    if (__builtin_expect(compute_family_, 0))
        split_segment(true);
    ensure_cb_open();

    const uint8_t need_domains = uint8_t(kDomGfxShader | kDomAttachment);
    end_rendering();
    use_image(src_img);
    use_image(dst_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
    if (__builtin_expect(pending_twin_count_ != 0, 0)) {
        if (inputs_immutable_rc) {
            flush_pending_twins_for_image(src_img);
            flush_pending_twins_for_image(dst_img);
        } else {
            flush_pending_twins(TwinFlush::kImageOp);
        }
    }
    (void)note_intralist_pool_handoff(src_img);
    trigger_intralist_pool_handoff(dst_img, need_domains);
    record_uav_word7_in_segment(uav_word7, uav_idx);

    if (__builtin_expect(deferred_cs_pending_, 0) && uav_barrier_elision_) {
        promote_deferred_cs_into_pending();
        if (pb_.pending)
            flush_barrier(ConsumerInfo{.domains = need_domains});
    }
    if (__builtin_expect(
            (seg_entry_owed_ & need_domains) || owed_prods_[kDomIdxGfxShader] || owed_prods_[kDomIdxAttachment], 0))
        settle_owed_dependency(ConsumerInfo{.domains = need_domains});

    invalidate_twin_depth_seed(dst_img);
    alias_event(src_img, Recording::AliasEvent::Read, "native depth copy (CS_DepthCopy Z-ROP) reading",
                {uint16_t(src_mip), 1, uint16_t(sk.base_layer), uint16_t(sk.layer_count), 0, 0, src_w, src_h,
                 uint8_t(sk.aspect)});
    // Written destination layers depend on live GPU CBV b5.dst_base (and gz may cover fewer than dk.layer_count
    // layers); record Write rather than Init so untouched aliased layers are never falsely marked initialized.
    alias_event(dst_img, Recording::AliasEvent::Write, "native depth copy (CS_DepthCopy Z-ROP) writing",
                {uint16_t(dst_mip), 1, uint16_t(dk.base_layer), uint16_t(dk.layer_count), 0, 0, render_w, render_h,
                 uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT)});

    auto emit_zrop = [&]() {
        const VkMemoryBarrier2 cbv_pre = make_cbv_bda_pre_barrier(/*vs_reads_cbv=*/true);
        const VkImageMemoryBarrier2 img_pre[2] = {
            make_zrop_src_pre_barrier(src_img, src_mip, sk.base_layer, sk.layer_count),
            make_zrop_dst_pre_barrier(dst_img, dst_mip, dk.base_layer, dk.layer_count),
        };
        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.memoryBarrierCount = 1;
        pre_dep.pMemoryBarriers = &cbv_pre;
        pre_dep.imageMemoryBarrierCount = 2;
        pre_dep.pImageMemoryBarriers = img_pre;
        record_cmd(vkCmdPipelineBarrier2, &pre_dep);

        if (!heaps_bound_)
            bind_descriptor_heaps();

        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = dst_vk_view;
        att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo stencil = att;
        stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
        stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
        VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        info.renderArea = {{0, 0}, {render_w, render_h}};
        info.layerCount = dk.layer_count;
        info.pDepthAttachment = &att;
        if (dst_img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
            info.pStencilAttachment = &stencil;
        record_cmd(vkCmdBeginRendering, &info);
        record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, zrop_pipe);
        const VkViewport vp{0.0f, 0.0f, float(render_w), float(render_h), 0.0f, 1.0f};
        record_cmd(vkCmdSetViewport, 0, 1, &vp);
        record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
        struct DepthCopyArrayPush {
            uint64_t cbv_va;
            uint32_t image_index;
            uint32_t sampler_index;
            uint32_t dst_layer_count;
        } pc{cbv_dev_va, src_heap_idx, sampler_idx, dk.layer_count};
        static_assert(offsetof(DepthCopyArrayPush, dst_layer_count) + sizeof(uint32_t) == 20u);
        push_data(0, &pc, 20u);
        record_cmd(vkCmdDraw, 3, gz, 0, 0);
        record_cmd(vkCmdEndRendering);

        const VkMemoryBarrier2 cbv_post = make_cbv_bda_post_barrier(/*vs_reads_cbv=*/true);
        const VkImageMemoryBarrier2 img_post[2] = {
            make_zrop_src_post_barrier(src_img, src_mip, sk.base_layer, sk.layer_count),
            make_zrop_dst_post_barrier(dst_img, dst_mip, dk.base_layer, dk.layer_count),
        };
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.memoryBarrierCount = 1;
        post_dep.pMemoryBarriers = &cbv_post;
        post_dep.imageMemoryBarrierCount = 2;
        post_dep.pImageMemoryBarriers = img_post;
        record_cmd(vkCmdPipelineBarrier2, &post_dep);
    };

    const uint64_t texels = uint64_t(render_w) * render_h * std::min(gz, dk.layer_count);
    if (cbv_is_persistent)
        rec_->segments[seg_idx_].zrop_constant_buffers.push_back(
            {cbv_dev_va, 16ull, cbv_pre_unmap_seq, cbv_mapping_gen});

    const uint32_t span_q = profile_span_begin();
    emit_zrop();
    profile_span_end(span_q, Recording::kProfileCopy, texels);
    if (!inputs_immutable_rc) {
        DescriptorHeapStore::RecordingImageWitness wits[2]{};
        wits[0].guest_slot_va = table0;
        wits[0].word0_ptr = reinterpret_cast<const uint32_t*>(table0);
        wits[0].expected_heap_index = srv_idx;
        wits[0].expected_slot_gen = srv_slot_gen;
        std::memcpy(wits[0].expected_words, srv_w, sizeof wits[0].expected_words);

        wits[1].guest_slot_va = table0 + 0x40u;
        wits[1].word0_ptr = reinterpret_cast<const uint32_t*>(table0 + 0x40u);
        wits[1].expected_heap_index = 0u;
        std::memcpy(wits[1].expected_words, cbv_slot_words, sizeof wits[1].expected_words);
        commit_lowered_descriptor_witnesses(wits, 2u);
    }
    forget_bound_state();
    known_push_bytes_ = 0;
    record_stored(dst_img, false);
    unbarriered_prods_ |= kProdDepthAtt | kProdGfxShader;

    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
    count_depth_copy_native_lowered(texels);
    return true;
}

bool Translator::try_lower_im_depth_copy(const CmdDraw* c, const DispatchShape& shape, uint64_t prog_hash,
                                         DepthCopyFallbackReason& out_reason) {
    using R = DepthCopyFallbackReason;
    auto fallback = [&](R reason) noexcept -> bool {
        out_reason = reason;
        count_depth_copy_native_fallback(reason);
        return false;
    };

    struct ImCopySpec {
        uint64_t table_bytes = 0;
        uint32_t depth_srv_off = 0;
        uint32_t depth_uav_off = 0;
        bool has_stencil = false;
        uint32_t stencil_srv_off = 0;
        uint32_t stencil_uav_off = 0;
        const char* read_label = nullptr;
        const char* write_label = nullptr;
    };

    ImCopySpec spec{};
    if (prog_hash == kImCopyDepthHash) {
        // im:CS_CopyDepth (shader 26688): +0x00 t260 SRV Texture2D, +0x20 u51 UAV Texture2D (8x8 threads, 1x1/thread).
        spec = {0x40ull,
                0x00u,
                0x20u,
                false,
                0u,
                0u,
                "native depth copy (im:CS_CopyDepth) reading",
                "native depth copy (im:CS_CopyDepth) writing"};
    } else if (prog_hash == kImCopyDepthStencilHash) {
        // im:CS_CopyDepthStencil (shader 26689): +0x00 t260 depth SRV (.r), +0x20 t278 stencil SRV (.g),
        // +0x40 u52 stencil UAV, +0x60 u51 depth UAV (8x8 threads, 1x1/thread).
        spec = {0x80ull,
                0x00u,
                0x60u,
                true,
                0x20u,
                0x40u,
                "native depth+stencil copy (im:CS_CopyDepthStencil) reading",
                "native depth+stencil copy (im:CS_CopyDepthStencil) writing"};
    } else {
        return fallback(R::Precondition);
    }

    if (ctx_.config().diag.shader_is_overridden(prog_hash) || active_queries_ != 0 || statistics_queries_ != 0 ||
        !shape.ok || shape.by_threads || compute_info_.launch != LaunchLayout::RootRegisters ||
        compute_info_.console_group[0] != 8u || compute_info_.console_group[1] != 8u ||
        compute_info_.console_group[2] != 1u || (bind_flags_ & kBindRootBeforeSig) != 0)
        return fallback(R::Precondition);

    const uint32_t gx = shape.count[0];
    const uint32_t gy = shape.count[1];
    const uint32_t gz = shape.count[2];
    if (!gx || !gy || gz != 1u)
        return fallback(R::Precondition);

    ensure_binder();
    if (!binder_ || binder_->table_form())
        return fallback(R::BinderOrLayout);
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    if (compute_info_.root_key != 0 && compute_info_.root_key != binder_->bound_key(true))
        return fallback(R::BinderOrLayout);

    const RootLayout* layout = binder_->layout(true);
    if (!layout || layout->parameters.empty() || layout->parameters[0].parameter_type != 0u)
        return fallback(R::BinderOrLayout);

    const uint64_t table0 = binder_->view_value(true, 0) & RootValues::kValueMask;
    const HeapBinding& heap = binder_->resource_heap();
    if (!table0 || !heap.game_va || table0 < heap.game_va || heap.bytes < spec.table_bytes ||
        (table0 - heap.game_va) > heap.bytes - spec.table_bytes)
        return fallback(R::TableBoundsOrUnwitnessable);

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    if (heaps.is_guest_slot_unwitnessable(table0, spec.table_bytes) ||
        same_cl_write_ranges_.overlaps(table0, table0 + spec.table_bytes))
        return fallback(R::TableBoundsOrUnwitnessable);

    struct PlaneCopy {
        Image* src_img = nullptr;
        Image* dst_img = nullptr;
        ImageView* dst_view = nullptr;
        uint64_t srv_slot_va = 0;
        uint32_t srv_words[8]{};
        uint32_t srv_idx = 0;
        uint64_t srv_slot_gen = 0;
        const uint32_t* uav_word7 = nullptr;
        uint32_t uav_idx = 0;
        uint32_t src_mip = 0;
        uint32_t dst_mip = 0;
        uint32_t abs_src_layer = 0;
        uint32_t abs_dst_layer = 0;
        uint32_t src_w = 0;
        uint32_t src_h = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
    };

    ImageRefGuard guards[4]{};
    PlaneCopy planes[2]{};
    uint32_t plane_count = 0;

    const auto depth_bits = [](VkFormat f) noexcept -> uint32_t {
        if (f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D16_UNORM_S8_UINT)
            return 16u;
        if (f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT)
            return 32u;
        return 0u;
    };
    const auto is_exact_stencil_fmt = [](VkFormat f) noexcept {
        return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
               f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
    };

    auto validate_plane = [&](uint32_t slot_pair, uint32_t srv_off, uint32_t uav_off, VkImageAspectFlags aspect,
                              R& fail_reason) -> bool {
        const uint64_t srv_slot_va = table0 + srv_off;
        uint32_t srv_w[8];
        std::memcpy(srv_w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(srv_slot_va), 32), 32);
        if (!native_abi::slot_is_image(srv_w)) {
            fail_reason = R::SrvDescriptor;
            return false;
        }
        const uint32_t srv_idx = srv_w[0] & (DescriptorHeapStore::kMaxImageIndex - 1u);
        if (!srv_idx || srv_idx >= heaps.image_capacity() || heaps.replaced(srv_idx) ||
            heaps.rebind_inflight(srv_idx)) {
            fail_reason = R::SrvDescriptor;
            return false;
        }
        const uint64_t srv_slot_gen = heaps.image_slot_gen(srv_idx);

        const auto* uav_word7 = reinterpret_cast<const uint32_t*>(table0 + uav_off + 28u);
        const uint32_t uav_idx = read_uav_word7_cached(uav_word7);
        if (!uav_idx || !heaps.storage_twin(uav_idx)) {
            fail_reason = R::UavNotTwin;
            return false;
        }

        ImageView* src_view = nullptr;
        ImageView* dst_view = nullptr;
        ImageRefGuard& src_guard = guards[slot_pair * 2u + 0u];
        ImageRefGuard& dst_guard = guards[slot_pair * 2u + 1u];
        heaps.with_owner(srv_idx, [&](void* raw) {
            auto* sv = static_cast<ImageView*>(raw);
            if (sv && sv->image && sv->image->try_retain()) {
                src_view = sv;
                src_guard.img = sv->image;
            }
        });
        heaps.with_owner(uav_idx, [&](void* raw) {
            auto* dv = static_cast<ImageView*>(raw);
            if (dv && dv->image && dv->image->try_retain()) {
                dst_view = dv;
                dst_guard.img = dv->image;
            }
        });
        if (!src_view || !dst_view) {
            fail_reason = R::ImageOrFormatMismatch;
            return false;
        }

        Image* src_img = src_view->image;
        Image* dst_img = dst_view->image;
        if (!src_img || !dst_img || !src_img->image || !dst_img->image || src_img->samples != VK_SAMPLE_COUNT_1_BIT ||
            dst_img->samples != VK_SAMPLE_COUNT_1_BIT || !(src_img->aspects & aspect) || !(dst_img->aspects & aspect)) {
            fail_reason = R::ImageOrFormatMismatch;
            return false;
        }
        if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
            const uint32_t sb = depth_bits(src_img->format);
            const uint32_t db = depth_bits(dst_img->format);
            if (sb == 0u || sb != db) {
                fail_reason = R::ImageOrFormatMismatch;
                return false;
            }
        } else {
            if (!is_exact_stencil_fmt(src_img->format) || !is_exact_stencil_fmt(dst_img->format)) {
                fail_reason = R::ImageOrFormatMismatch;
                return false;
            }
        }

        const ViewKey& sk = src_view->key;
        const ViewKey& dk = dst_view->key;
        const bool swizzle_ok = aspect == VK_IMAGE_ASPECT_DEPTH_BIT
                                    ? (sk.swizzle[0] == 0u || sk.swizzle[0] == uint8_t(VK_COMPONENT_SWIZZLE_R))
                                    : (sk.swizzle[1] == uint8_t(VK_COMPONENT_SWIZZLE_R));
        if (sk.empty_mip_range || dk.empty_mip_range || !is_2d_view(sk.type) || !is_2d_view(dk.type) ||
            sk.aspect != aspect || dk.aspect != aspect || sk.format != src_img->format ||
            dk.format != dst_img->format || sk.mip_count == 0u || dk.mip_count != 1u || sk.has_min_lod() ||
            !swizzle_ok) {
            fail_reason = R::ViewMismatch;
            return false;
        }

        const uint32_t src_mip = sk.base_mip;
        const uint32_t dst_mip = dk.base_mip;
        if (src_mip >= src_img->mips || dst_mip >= dst_img->mips) {
            fail_reason = R::LayerBounds;
            return false;
        }
        const uint32_t src_w = std::max(1u, src_img->width >> src_mip);
        const uint32_t src_h = std::max(1u, src_img->height >> src_mip);
        const uint32_t dst_w = std::max(1u, dst_img->width >> dst_mip);
        const uint32_t dst_h = std::max(1u, dst_img->height >> dst_mip);
        if (src_w != dst_w || src_h != dst_h) {
            fail_reason = R::ExtentMismatch;
            return false;
        }
        if (sk.layer_count < 1u || dk.layer_count < 1u || sk.base_layer >= src_img->layers ||
            dk.base_layer >= dst_img->layers) {
            fail_reason = R::LayerBounds;
            return false;
        }

        const uint32_t copy_w = uint32_t(std::min<uint64_t>(uint64_t(gx) * 8u, src_w));
        const uint32_t copy_h = uint32_t(std::min<uint64_t>(uint64_t(gy) * 8u, src_h));
        if (!copy_w || !copy_h) {
            fail_reason = R::LayerBounds;
            return false;
        }

        PlaneCopy& pc = planes[slot_pair];
        pc.src_img = src_img;
        pc.dst_img = dst_img;
        pc.dst_view = dst_view;
        pc.srv_slot_va = srv_slot_va;
        std::memcpy(pc.srv_words, srv_w, sizeof srv_w);
        pc.srv_idx = srv_idx;
        pc.srv_slot_gen = srv_slot_gen;
        pc.uav_word7 = uav_word7;
        pc.uav_idx = uav_idx;
        pc.src_mip = src_mip;
        pc.dst_mip = dst_mip;
        pc.abs_src_layer = sk.base_layer;
        pc.abs_dst_layer = dk.base_layer;
        pc.src_w = src_w;
        pc.src_h = src_h;
        pc.copy_w = copy_w;
        pc.copy_h = copy_h;
        return true;
    };

    R plane_fail = R::Precondition;
    if (!validate_plane(0u, spec.depth_srv_off, spec.depth_uav_off, VK_IMAGE_ASPECT_DEPTH_BIT, plane_fail))
        return fallback(plane_fail);
    plane_count = 1u;

    if (spec.has_stencil) {
        if (!validate_plane(1u, spec.stencil_srv_off, spec.stencil_uav_off, VK_IMAGE_ASPECT_STENCIL_BIT, plane_fail))
            return fallback(plane_fail);
        plane_count = 2u;
        const bool coalesce_ds = planes[0].src_img == planes[1].src_img && planes[0].dst_img == planes[1].dst_img &&
                                 planes[0].src_mip == planes[1].src_mip && planes[0].dst_mip == planes[1].dst_mip &&
                                 planes[0].abs_src_layer == planes[1].abs_src_layer &&
                                 planes[0].abs_dst_layer == planes[1].abs_dst_layer &&
                                 planes[0].copy_w == planes[1].copy_w && planes[0].copy_h == planes[1].copy_h &&
                                 planes[0].src_img->format == planes[0].dst_img->format;
        if (!coalesce_ds)
            return fallback(R::ViewMismatch);
    }

    const PlaneCopy& p = planes[0];
    if (p.src_img == p.dst_img) {
        if (p.src_mip == p.dst_mip && p.abs_src_layer == p.abs_dst_layer)
            return fallback(R::SelfOrAliasOverlap);
    } else if (images_may_alias(p.src_img, p.dst_img)) {
        return fallback(R::SelfOrAliasOverlap);
    }

    // Use vkCmdCopyImage2 when copying ALL aspects of a same-format image (depth-only dst, or coalesced depth+stencil
    // 26689). When copying ONLY depth into a combined depth-stencil target or across matching-precision depth formats,
    // use the fullscreen Z-ROP depth_copy_pipeline (stencil LOAD_OP_NONE/STORE_OP_NONE) so stencil is preserved on
    // every driver (including llvmpipe) and Hi-Z stays intact on RTX 5080.
    const bool use_zrop_pass = plane_count == 1u && ((p.dst_img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u ||
                                                     p.src_img->format != p.dst_img->format);

    const bool inputs_immutable_rc = memory::is_immutable_range_c(table0, spec.table_bytes);

    uint32_t src_index = 0;
    VkImageView dst_vk_view = VK_NULL_HANDLE;
    VkPipeline zrop_pipe = VK_NULL_HANDLE;
    if (use_zrop_pass) {
        if (is_float_depth_fmt(p.dst_img->format) && !ctx_.unrestricted_float_depth_zrop_enabled())
            return fallback(R::ImageOrFormatMismatch);
        if (!(p.src_img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
            !(p.dst_img->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return fallback(R::ImageOrFormatMismatch);
        if (p.src_img == p.dst_img)
            return fallback(R::SelfOrAliasOverlap);

        ViewKey pass_sk{};
        pass_sk.type = VK_IMAGE_VIEW_TYPE_2D;
        pass_sk.format = p.src_img->format;
        pass_sk.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        pass_sk.base_mip = p.src_mip;
        pass_sk.mip_count = 1u;
        pass_sk.base_layer = p.abs_src_layer;
        pass_sk.layer_count = 1u;
        ViewKey pass_dk{};
        pass_dk.type = VK_IMAGE_VIEW_TYPE_2D;
        pass_dk.format = p.dst_img->format;
        pass_dk.aspect = p.dst_img->aspects;
        pass_dk.base_mip = p.dst_mip;
        pass_dk.mip_count = 1u;
        pass_dk.base_layer = p.abs_dst_layer;
        pass_dk.layer_count = 1u;
        std::string why;
        ImageView* pass_src_view = ctx_.get_view(p.src_img, pass_sk, why);
        ImageView* pass_dst_view = ctx_.get_view(p.dst_img, pass_dk, why);
        if (!pass_src_view || !pass_dst_view)
            return fallback(R::ViewMismatch);
        src_index = ctx_.heap_index(pass_src_view, false);
        dst_vk_view = ctx_.ensure_image_view(pass_dst_view);
        zrop_pipe = ctx_.depth_copy_pipeline(p.dst_img->format, VK_SAMPLE_COUNT_1_BIT);
    } else {
        if (!(p.src_img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            !(p.dst_img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
            return fallback(R::ImageOrFormatMismatch);
    }

    if (__builtin_expect(compute_family_, 0))
        split_segment(true);
    ensure_cb_open();

    const uint8_t need_domains = uint8_t(use_zrop_pass ? (kDomGfxShader | kDomAttachment) : kDomTransfer);
    end_rendering();
    use_image(p.src_img);
    use_image(p.dst_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
    if (__builtin_expect(pending_twin_count_ != 0, 0)) {
        if (inputs_immutable_rc) {
            flush_pending_twins_for_image(p.src_img);
            flush_pending_twins_for_image(p.dst_img);
        } else {
            flush_pending_twins(TwinFlush::kImageOp);
        }
    }
    (void)note_intralist_pool_handoff(p.src_img);
    trigger_intralist_pool_handoff(p.dst_img, need_domains);
    for (uint32_t i = 0; i < plane_count; ++i)
        record_uav_word7_in_segment(planes[i].uav_word7, planes[i].uav_idx);
    if (__builtin_expect(deferred_cs_pending_, 0) && uav_barrier_elision_) {
        promote_deferred_cs_into_pending();
        if (pb_.pending)
            flush_barrier(ConsumerInfo{.domains = need_domains});
    }
    if (__builtin_expect((seg_entry_owed_ & need_domains) ||
                             (use_zrop_pass && (owed_prods_[kDomIdxGfxShader] || owed_prods_[kDomIdxAttachment])) ||
                             (!use_zrop_pass && owed_prods_[kDomIdxTransfer]),
                         0))
        settle_owed_dependency(ConsumerInfo{.domains = need_domains});

    if (!use_zrop_pass) {
        const CopyTouch touched[2] = {image_touch(p.src_img, false), image_touch(p.dst_img, true)};
        order_copy(touched, 2);
    }

    invalidate_twin_depth_seed(p.dst_img);
    const VkImageAspectFlags copy_aspect =
        plane_count == 2u ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_DEPTH_BIT;
    alias_event(p.src_img, Recording::AliasEvent::Read, spec.read_label,
                {uint16_t(p.src_mip), 1, uint16_t(p.abs_src_layer), 1, 0, 0, p.copy_w, p.copy_h, uint8_t(copy_aspect)});
    alias_event(p.dst_img, Recording::AliasEvent::Init, spec.write_label,
                {uint16_t(p.dst_mip), 1, uint16_t(p.abs_dst_layer), 1, 0, 0, p.copy_w, p.copy_h, uint8_t(copy_aspect)});

    auto emit_native_lowered = [&]() {
        if (use_zrop_pass) {
            const VkImageMemoryBarrier2 pre[2] = {
                make_zrop_src_pre_barrier(p.src_img, p.src_mip, p.abs_src_layer, 1u),
                make_zrop_dst_pre_barrier(p.dst_img, p.dst_mip, p.abs_dst_layer, 1u),
            };
            VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            pre_dep.imageMemoryBarrierCount = 2;
            pre_dep.pImageMemoryBarriers = pre;
            record_cmd(vkCmdPipelineBarrier2, &pre_dep);

            if (!heaps_bound_)
                bind_descriptor_heaps();

            const bool full_rect = p.copy_w == p.src_w && p.copy_h == p.src_h;
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = dst_vk_view;
            att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            att.loadOp = full_rect ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo stencil = att;
            stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
            stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
            info.renderArea = {{0, 0}, {p.copy_w, p.copy_h}};
            info.layerCount = 1;
            info.pDepthAttachment = &att;
            if (p.dst_img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
                info.pStencilAttachment = &stencil;
            record_cmd(vkCmdBeginRendering, &info);
            record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, zrop_pipe);
            const VkViewport vp{0.0f, 0.0f, float(p.copy_w), float(p.copy_h), 0.0f, 1.0f};
            record_cmd(vkCmdSetViewport, 0, 1, &vp);
            record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
            struct DepthCopyPush {
                uint32_t index;
                int32_t dx;
                int32_t dy;
            } pc{src_index, 0, 0};
            push_data(0, &pc, sizeof pc);
            record_cmd(vkCmdDraw, 3, 1, 0, 0);
            record_cmd(vkCmdEndRendering);

            const VkImageMemoryBarrier2 post[2] = {
                make_zrop_src_post_barrier(p.src_img, p.src_mip, p.abs_src_layer, 1u),
                make_zrop_dst_post_barrier(p.dst_img, p.dst_mip, p.abs_dst_layer, 1u),
            };
            VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            post_dep.imageMemoryBarrierCount = 2;
            post_dep.pImageMemoryBarriers = post;
            record_cmd(vkCmdPipelineBarrier2, &post_dep);
        } else {
            VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            region.srcSubresource = {copy_aspect, p.src_mip, p.abs_src_layer, 1};
            region.srcOffset = {0, 0, 0};
            region.dstSubresource = {copy_aspect, p.dst_mip, p.abs_dst_layer, 1};
            region.dstOffset = {0, 0, 0};
            region.extent = {p.copy_w, p.copy_h, 1};

            VkCopyImageInfo2 info{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
            info.srcImage = p.src_img->image;
            info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.dstImage = p.dst_img->image;
            info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            info.regionCount = 1;
            info.pRegions = &region;
            record_cmd(vkCmdCopyImage2, &info);
        }
    };

    const uint64_t texels = uint64_t(p.copy_w) * p.copy_h;

    const uint32_t span_q = profile_span_begin();
    emit_native_lowered();
    profile_span_end(span_q, Recording::kProfileCopy, texels);
    if (!inputs_immutable_rc) {
        DescriptorHeapStore::RecordingImageWitness wits[2]{};
        for (uint32_t i = 0; i < plane_count; ++i) {
            auto& w = wits[i];
            w.guest_slot_va = planes[i].srv_slot_va;
            w.word0_ptr = reinterpret_cast<const uint32_t*>(planes[i].srv_slot_va);
            w.expected_heap_index = planes[i].srv_idx;
            w.expected_slot_gen = planes[i].srv_slot_gen;
            std::memcpy(w.expected_words, planes[i].srv_words, sizeof w.expected_words);
        }
        commit_lowered_descriptor_witnesses(wits, plane_count);
    }
    if (use_zrop_pass) {
        forget_bound_state();
        known_push_bytes_ = 0;
        record_stored(p.dst_img, false);
        unbarriered_prods_ |= kProdDepthAtt | kProdGfxShader;
    } else {
        copy_ran_since_barrier_ = true;
        unbarriered_prods_ |= kProdTransfer;
    }

    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
    count_depth_copy_native_lowered(texels);
    return true;
}

bool Translator::try_lower_im_depth_downsample(const CmdDraw* c, const DispatchShape& shape, uint64_t prog_hash,
                                               DepthCopyFallbackReason& out_reason) {
    using R = DepthCopyFallbackReason;
    using K = VkDeviceContext::DepthZropKind;
    auto fallback = [&](R reason) noexcept -> bool {
        out_reason = reason;
        count_depth_copy_native_fallback(reason);
        return false;
    };

    struct OutputSpec {
        uint32_t uav_off = 0;
        uint32_t tile_w = 0;
        uint32_t tile_h = 0;
        K kind = K::ImCopy26690;
    };
    OutputSpec specs[3]{};
    uint32_t out_count = 0;
    const char* read_label = nullptr;
    const char* write_label = nullptr;

    // im:CS_DepthCopy* (shaders 26690..26693, group 16x16x1) table0 (5 slots = 0xA0 B):
    //   +0x00 t260 SRV Texture2D, +0x20 u53 UAV, +0x40 u54 UAV, +0x60 u51 UAV, +0x80 b27 CBV {float inv_w, inv_h}
    if (prog_hash == kImDepthCopyHash) {
        specs[out_count++] = {0x60u, 32u, 32u, K::ImCopy26690};
        read_label = "native depth copy (im:CS_DepthCopy Z-ROP) reading";
        write_label = "native depth copy (im:CS_DepthCopy Z-ROP) writing";
    } else if (prog_hash == kImDepthCopyDownsampleHash) {
        specs[out_count++] = {0x60u, 32u, 32u, K::ImCopy26690};
        specs[out_count++] = {0x20u, 16u, 16u, K::ImDownsample1};
        read_label = "native depth downsample (im:CS_DepthCopyDownsample Z-ROP) reading";
        write_label = "native depth downsample (im:CS_DepthCopyDownsample Z-ROP) writing";
    } else if (prog_hash == kImDepthCopyDoubleDownsampleHash) {
        specs[out_count++] = {0x60u, 32u, 32u, K::ImCopy26690};
        specs[out_count++] = {0x20u, 16u, 16u, K::ImDownsample1};
        specs[out_count++] = {0x40u, 8u, 8u, K::ImDownsample2};
        read_label = "native depth double downsample (im:CS_DepthCopyDoubleDownsample Z-ROP) reading";
        write_label = "native depth double downsample (im:CS_DepthCopyDoubleDownsample Z-ROP) writing";
    } else if (prog_hash == kImDepthCopyDoubleDownsampleHalfWidthHash) {
        specs[out_count++] = {0x60u, 32u, 32u, K::ImCopy26690};
        specs[out_count++] = {0x20u, 16u, 16u, K::ImDownsample1};
        specs[out_count++] = {0x40u, 16u, 8u, K::ImDownsample2HalfWidth};
        read_label = "native depth double downsample hw (im:CS_DepthCopyDoubleDownsampleHalfWidth Z-ROP) reading";
        write_label = "native depth double downsample hw (im:CS_DepthCopyDoubleDownsampleHalfWidth Z-ROP) writing";
    } else {
        return fallback(R::Precondition);
    }

    if (ctx_.config().diag.shader_is_overridden(prog_hash) || active_queries_ != 0 || statistics_queries_ != 0 ||
        !shape.ok || shape.by_threads || compute_info_.launch != LaunchLayout::RootRegisters ||
        compute_info_.console_group[0] != 16u || compute_info_.console_group[1] != 16u ||
        compute_info_.console_group[2] != 1u || (bind_flags_ & kBindRootBeforeSig) != 0)
        return fallback(R::Precondition);

    const uint32_t gx = shape.count[0];
    const uint32_t gy = shape.count[1];
    const uint32_t gz = shape.count[2];
    if (!gx || !gy || gz != 1u)
        return fallback(R::Precondition);

    ensure_binder();
    if (!binder_ || binder_->table_form())
        return fallback(R::BinderOrLayout);
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    if (compute_info_.root_key != 0 && compute_info_.root_key != binder_->bound_key(true))
        return fallback(R::BinderOrLayout);

    const RootLayout* layout = binder_->layout(true);
    if (!layout || layout->parameters.empty() || layout->parameters[0].parameter_type != 0u)
        return fallback(R::BinderOrLayout);

    constexpr uint64_t kTableBytes = 0xA0ull;
    const uint64_t table0 = binder_->view_value(true, 0) & RootValues::kValueMask;
    const HeapBinding& heap = binder_->resource_heap();
    if (!table0 || !heap.game_va || table0 < heap.game_va || heap.bytes < kTableBytes ||
        (table0 - heap.game_va) > heap.bytes - kTableBytes)
        return fallback(R::TableBoundsOrUnwitnessable);

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    if (heaps.is_guest_slot_unwitnessable(table0, kTableBytes) ||
        same_cl_write_ranges_.overlaps(table0, table0 + kTableBytes))
        return fallback(R::TableBoundsOrUnwitnessable);

    // Validate t260 SRV (+0x00) and b27 CBV (+0x80).
    uint32_t srv_w[8];
    std::memcpy(srv_w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(table0), 32), 32);
    if (!native_abi::slot_is_image(srv_w))
        return fallback(R::SrvDescriptor);
    const uint32_t srv_idx = srv_w[0] & (DescriptorHeapStore::kMaxImageIndex - 1u);
    if (!srv_idx || srv_idx >= heaps.image_capacity() || heaps.replaced(srv_idx) || heaps.rebind_inflight(srv_idx))
        return fallback(R::SrvDescriptor);
    const uint64_t srv_slot_gen = heaps.image_slot_gen(srv_idx);

    uint64_t cbv_dev_va = 0;
    uint32_t cbv_slot_words[8]{};
    bool cbv_is_persistent = false;
    uint64_t cbv_pre_unmap_seq = 0;
    uint32_t cbv_mapping_gen = 0;
    {
        R cbv_fail = R::CbvDescriptor;
        if (!parse_cbv_slot_bda(ctx_, cached_fa_dev_lo_, cached_fa_dev_hi_, table0 + 0x80u, 8ull, cbv_dev_va,
                                cbv_slot_words, cbv_is_persistent, cbv_pre_unmap_seq, cbv_mapping_gen, cbv_fail))
            return fallback(cbv_fail);
    }

    ImageView* src_view = nullptr;
    ImageRefGuard src_guard;
    heaps.with_owner(srv_idx, [&](void* raw) {
        auto* sv = static_cast<ImageView*>(raw);
        if (sv && sv->image && sv->image->try_retain()) {
            src_view = sv;
            src_guard.img = sv->image;
        }
    });
    if (!src_view)
        return fallback(R::ImageOrFormatMismatch);
    Image* src_img = src_guard.img;
    if (!src_img->image || src_img->type != VK_IMAGE_TYPE_2D || src_img->samples != 1u ||
        !(src_img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        return fallback(R::ImageOrFormatMismatch);

    const ViewKey& sk = src_view->key;
    if (!is_valid_gather_src_view(src_img, sk))
        return fallback(R::ViewMismatch);
    if (sk.base_mip >= src_img->mips || sk.layer_count < 1u || sk.base_layer >= src_img->layers)
        return fallback(R::LayerBounds);

    const uint32_t src_w = std::max(1u, src_img->width >> sk.base_mip);
    const uint32_t src_h = std::max(1u, src_img->height >> sk.base_mip);

    struct OutputPass {
        Image* dst_img = nullptr;
        ImageView* dst_view = nullptr;
        const uint32_t* uav_word7 = nullptr;
        uint32_t uav_idx = 0;
        uint32_t dst_mip = 0;
        uint32_t dst_layer = 0;
        uint32_t dst_w = 0;
        uint32_t dst_h = 0;
        uint32_t render_w = 0;
        uint32_t render_h = 0;
        VkImageView dst_vk_view = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        K kind = K::ImCopy26690;
    };

    ImageRefGuard dst_guards[3]{};
    OutputPass outs[3]{};
    for (uint32_t i = 0; i < out_count; ++i) {
        const auto* uav_word7 = reinterpret_cast<const uint32_t*>(table0 + specs[i].uav_off + 28u);
        const uint32_t uav_idx = read_uav_word7_cached(uav_word7);
        if (!uav_idx || !heaps.storage_twin(uav_idx))
            return fallback(R::UavNotTwin);

        ImageView* dv = nullptr;
        heaps.with_owner(uav_idx, [&](void* raw) {
            auto* v = static_cast<ImageView*>(raw);
            if (v && v->image && v->image->try_retain()) {
                dv = v;
                dst_guards[i].img = v->image;
            }
        });
        if (!dv)
            return fallback(R::ImageOrFormatMismatch);
        Image* dimg = dst_guards[i].img;
        if (!dimg->image || dimg->type != VK_IMAGE_TYPE_2D || dimg->samples != 1u ||
            !is_exact_depth_fmt(dimg->format) || !(dimg->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ||
            !(dimg->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
            return fallback(R::ImageOrFormatMismatch);
        if (is_float_depth_fmt(dimg->format) && !ctx_.unrestricted_float_depth_zrop_enabled())
            return fallback(R::ImageOrFormatMismatch);

        const ViewKey& dk = dv->key;
        const bool dst_type_ok =
            dk.type == VK_IMAGE_VIEW_TYPE_2D || (dk.type == VK_IMAGE_VIEW_TYPE_2D_ARRAY && dk.layer_count == 1u);
        if (dk.empty_mip_range || !dst_type_ok || dk.aspect != VK_IMAGE_ASPECT_DEPTH_BIT || dk.format != dimg->format ||
            dk.mip_count != 1u || dk.layer_count != 1u)
            return fallback(R::ViewMismatch);
        if (dk.base_mip >= dimg->mips || dk.base_layer >= dimg->layers)
            return fallback(R::LayerBounds);

        if (subresources_overlap(src_img, sk.base_mip, sk.base_layer, 1u, dimg, dk.base_mip, dk.base_layer, 1u) ||
            (src_img != dimg && images_may_alias(src_img, dimg)))
            return fallback(R::SelfOrAliasOverlap);
        for (uint32_t j = 0; j < i; ++j) {
            if (subresources_overlap(outs[j].dst_img, outs[j].dst_mip, outs[j].dst_layer, 1u, dimg, dk.base_mip,
                                     dk.base_layer, 1u) ||
                (outs[j].dst_img != dimg && images_may_alias(outs[j].dst_img, dimg)))
                return fallback(R::SelfOrAliasOverlap);
        }

        const uint32_t dst_w = std::max(1u, dimg->width >> dk.base_mip);
        const uint32_t dst_h = std::max(1u, dimg->height >> dk.base_mip);
        const uint32_t render_w = uint32_t(std::min<uint64_t>(uint64_t(gx) * specs[i].tile_w, dst_w));
        const uint32_t render_h = uint32_t(std::min<uint64_t>(uint64_t(gy) * specs[i].tile_h, dst_h));
        if (!render_w || !render_h)
            return fallback(R::ExtentMismatch);

        outs[i].dst_img = dimg;
        outs[i].dst_view = dv;
        outs[i].uav_word7 = uav_word7;
        outs[i].uav_idx = uav_idx;
        outs[i].dst_mip = dk.base_mip;
        outs[i].dst_layer = dk.base_layer;
        outs[i].dst_w = dst_w;
        outs[i].dst_h = dst_h;
        outs[i].render_w = render_w;
        outs[i].render_h = render_h;
        outs[i].kind = specs[i].kind;
    }

    const bool inputs_immutable_rc = memory::is_immutable_range_c(table0, kTableBytes);

    ViewKey pass_sk{};
    pass_sk.type = VK_IMAGE_VIEW_TYPE_2D;
    pass_sk.format = src_img->format;
    pass_sk.aspect = sk.aspect;
    pass_sk.base_mip = sk.base_mip;
    pass_sk.mip_count = 1u;
    pass_sk.base_layer = sk.base_layer;
    pass_sk.layer_count = 1u;
    std::string why;
    ImageView* pass_src_view = ctx_.get_view(src_img, pass_sk, why);
    if (!pass_src_view)
        return fallback(R::ViewMismatch);

    uint32_t sampler_idx = 0;
    for (uint32_t i = 0; i < out_count; ++i) {
        ViewKey pass_dk{};
        pass_dk.type = VK_IMAGE_VIEW_TYPE_2D;
        pass_dk.format = outs[i].dst_img->format;
        pass_dk.aspect = outs[i].dst_img->aspects;
        pass_dk.base_mip = outs[i].dst_mip;
        pass_dk.mip_count = 1u;
        pass_dk.base_layer = outs[i].dst_layer;
        pass_dk.layer_count = 1u;
        ImageView* pass_dst_view = ctx_.get_view(outs[i].dst_img, pass_dk, why);
        if (!pass_dst_view)
            return fallback(R::ViewMismatch);
        outs[i].dst_vk_view = ctx_.ensure_image_view(pass_dst_view);
        outs[i].pipe = ctx_.depth_zrop_pipeline(outs[i].kind, outs[i].dst_img->format, sampler_idx);
        if (!outs[i].dst_vk_view || !outs[i].pipe)
            return fallback(R::ViewMismatch);
    }
    const uint32_t src_heap_idx = ctx_.heap_index(pass_src_view, false);
    if (!src_heap_idx)
        return fallback(R::ViewMismatch);

    if (__builtin_expect(compute_family_, 0))
        split_segment(true);
    ensure_cb_open();

    const uint8_t need_domains = uint8_t(kDomGfxShader | kDomAttachment);
    end_rendering();
    use_image(src_img);
    if (__builtin_expect(pending_twin_count_ != 0, 0)) {
        if (inputs_immutable_rc) {
            flush_pending_twins_for_image(src_img);
            for (uint32_t i = 0; i < out_count; ++i)
                flush_pending_twins_for_image(outs[i].dst_img);
        } else {
            flush_pending_twins(TwinFlush::kImageOp);
        }
    }
    (void)note_intralist_pool_handoff(src_img);
    for (uint32_t i = 0; i < out_count; ++i) {
        use_image(outs[i].dst_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
        trigger_intralist_pool_handoff(outs[i].dst_img, need_domains);
        record_uav_word7_in_segment(outs[i].uav_word7, outs[i].uav_idx);
    }

    if (__builtin_expect(deferred_cs_pending_, 0) && uav_barrier_elision_) {
        promote_deferred_cs_into_pending();
        if (pb_.pending)
            flush_barrier(ConsumerInfo{.domains = need_domains});
    }
    if (__builtin_expect(
            (seg_entry_owed_ & need_domains) || owed_prods_[kDomIdxGfxShader] || owed_prods_[kDomIdxAttachment], 0))
        settle_owed_dependency(ConsumerInfo{.domains = need_domains});

    alias_event(src_img, Recording::AliasEvent::Read, read_label,
                {uint16_t(sk.base_mip), 1, uint16_t(sk.base_layer), 1, 0, 0, src_w, src_h, uint8_t(sk.aspect)});
    uint64_t texels = 0;
    for (uint32_t i = 0; i < out_count; ++i) {
        invalidate_twin_depth_seed(outs[i].dst_img);
        alias_event(outs[i].dst_img, Recording::AliasEvent::Init, write_label,
                    {uint16_t(outs[i].dst_mip), 1, uint16_t(outs[i].dst_layer), 1, 0, 0, outs[i].render_w,
                     outs[i].render_h, uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT)});
        texels += uint64_t(outs[i].render_w) * outs[i].render_h;
    }

    auto emit_zrop_passes = [&]() {
        const VkMemoryBarrier2 cbv_pre = make_cbv_bda_pre_barrier(/*vs_reads_cbv=*/false);
        VkImageMemoryBarrier2 img_pre[4]{};
        img_pre[0] = make_zrop_src_pre_barrier(src_img, sk.base_mip, sk.base_layer, 1u);
        for (uint32_t i = 0; i < out_count; ++i)
            img_pre[1u + i] = make_zrop_dst_pre_barrier(outs[i].dst_img, outs[i].dst_mip, outs[i].dst_layer, 1u);
        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.memoryBarrierCount = 1;
        pre_dep.pMemoryBarriers = &cbv_pre;
        pre_dep.imageMemoryBarrierCount = 1u + out_count;
        pre_dep.pImageMemoryBarriers = img_pre;
        record_cmd(vkCmdPipelineBarrier2, &pre_dep);

        if (!heaps_bound_)
            bind_descriptor_heaps();

        struct ImDepthPush {
            uint64_t cbv_va;
            uint32_t image_index;
            uint32_t sampler_index;
        } pc{cbv_dev_va, src_heap_idx, sampler_idx};

        for (uint32_t i = 0; i < out_count; ++i) {
            const OutputPass& o = outs[i];
            const bool full_rect = o.render_w == o.dst_w && o.render_h == o.dst_h;
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = o.dst_vk_view;
            att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            att.loadOp = full_rect ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo stencil = att;
            stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
            stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
            VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
            info.renderArea = {{0, 0}, {o.render_w, o.render_h}};
            info.layerCount = 1;
            info.pDepthAttachment = &att;
            if (o.dst_img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
                info.pStencilAttachment = &stencil;
            record_cmd(vkCmdBeginRendering, &info);
            record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, o.pipe);
            const VkViewport vp{0.0f, 0.0f, float(o.render_w), float(o.render_h), 0.0f, 1.0f};
            record_cmd(vkCmdSetViewport, 0, 1, &vp);
            record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
            push_data(0, &pc, sizeof pc);
            record_cmd(vkCmdDraw, 3, 1, 0, 0);
            record_cmd(vkCmdEndRendering);
        }

        const VkMemoryBarrier2 cbv_post = make_cbv_bda_post_barrier(/*vs_reads_cbv=*/false);
        VkImageMemoryBarrier2 img_post[4]{};
        img_post[0] = make_zrop_src_post_barrier(src_img, sk.base_mip, sk.base_layer, 1u);
        for (uint32_t i = 0; i < out_count; ++i)
            img_post[1u + i] = make_zrop_dst_post_barrier(outs[i].dst_img, outs[i].dst_mip, outs[i].dst_layer, 1u);
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.memoryBarrierCount = 1;
        post_dep.pMemoryBarriers = &cbv_post;
        post_dep.imageMemoryBarrierCount = 1u + out_count;
        post_dep.pImageMemoryBarriers = img_post;
        record_cmd(vkCmdPipelineBarrier2, &post_dep);
    };

    if (cbv_is_persistent)
        rec_->segments[seg_idx_].zrop_constant_buffers.push_back(
            {cbv_dev_va, 8ull, cbv_pre_unmap_seq, cbv_mapping_gen});

    const uint32_t span_q = profile_span_begin();
    emit_zrop_passes();
    profile_span_end(span_q, Recording::kProfileCopy, texels);
    if (!inputs_immutable_rc) {
        DescriptorHeapStore::RecordingImageWitness wits[2]{};
        wits[0].guest_slot_va = table0;
        wits[0].word0_ptr = reinterpret_cast<const uint32_t*>(table0);
        wits[0].expected_heap_index = srv_idx;
        wits[0].expected_slot_gen = srv_slot_gen;
        std::memcpy(wits[0].expected_words, srv_w, sizeof wits[0].expected_words);

        wits[1].guest_slot_va = table0 + 0x80u;
        wits[1].word0_ptr = reinterpret_cast<const uint32_t*>(table0 + 0x80u);
        wits[1].expected_heap_index = 0u;
        std::memcpy(wits[1].expected_words, cbv_slot_words, sizeof wits[1].expected_words);
        commit_lowered_descriptor_witnesses(wits, 2u);
    }
    forget_bound_state();
    known_push_bytes_ = 0;
    for (uint32_t i = 0; i < out_count; ++i)
        record_stored(outs[i].dst_img, false);
    unbarriered_prods_ |= kProdDepthAtt | kProdGfxShader;

    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
    count_depth_copy_native_lowered(texels);
    return true;
}

bool Translator::try_lower_depth_upscale(const CmdDraw* c, const DispatchShape& shape,
                                         DepthCopyFallbackReason& out_reason) {
    using R = DepthCopyFallbackReason;
    auto fallback = [&](R reason) noexcept -> bool {
        out_reason = reason;
        count_depth_upscale_native_fallback(reason);
        return false;
    };

    // Environment & dispatch-shape preconditions (keep lowering active during capturing_ so F9/FrameCapture never
    // falls back to forbidden depth-UAV compute dispatches).
    if (ctx_.config().diag.shader_is_overridden(kPostfxDepthUpscaleHash) || active_queries_ != 0 ||
        statistics_queries_ != 0 || !shape.ok || shape.by_threads ||
        compute_info_.launch != LaunchLayout::RootRegisters || compute_info_.console_group[0] != 8u ||
        compute_info_.console_group[1] != 8u || compute_info_.console_group[2] != 1u ||
        (bind_flags_ & kBindRootBeforeSig) != 0)
        return fallback(R::Precondition);

    const uint32_t gx = shape.count[0];
    const uint32_t gy = shape.count[1];
    const uint32_t gz = shape.count[2];
    if (!gx || !gy || gz != 1u)
        return fallback(R::Precondition);

    ensure_binder();
    if (!binder_ || binder_->table_form())
        return fallback(R::BinderOrLayout);
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    if (compute_info_.root_key != 0 && compute_info_.root_key != binder_->bound_key(true))
        return fallback(R::BinderOrLayout);

    const RootLayout* layout = binder_->layout(true);
    if (!layout || layout->parameters.size() < 2u || layout->parameters[0].parameter_type != 0u ||
        layout->parameters[1].parameter_type != 0u)
        return fallback(R::BinderOrLayout);

    // postfx:CS_DepthUpscale (shader 23219, hash 0x5d0974796c6d4a74) table1 layout:
    //   +0x00 t87 SRV Texture2D (32B T#)
    //   +0x20 u6  UAV Texture2D (32B T#)
    //   +0x40 b7  CBV CBuffer   (16B V# in 32B slot): {uint32_t dst_w, uint32_t dst_h}
    constexpr uint64_t kTableBytes = 96ull;
    const uint64_t table1 = binder_->view_value(true, 1u) & RootValues::kValueMask;
    const HeapBinding& heap = binder_->resource_heap();
    if (!table1 || !heap.game_va || table1 < heap.game_va || heap.bytes < kTableBytes ||
        (table1 - heap.game_va) > heap.bytes - kTableBytes)
        return fallback(R::TableBoundsOrUnwitnessable);

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    if (heaps.is_guest_slot_unwitnessable(table1, kTableBytes) ||
        same_cl_write_ranges_.overlaps(table1, table1 + kTableBytes))
        return fallback(R::TableBoundsOrUnwitnessable);

    uint32_t srv_w[8];
    std::memcpy(srv_w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(table1), 32), 32);
    if (!native_abi::slot_is_image(srv_w))
        return fallback(R::SrvDescriptor);
    const uint32_t srv_idx = srv_w[0] & (DescriptorHeapStore::kMaxImageIndex - 1u);
    if (!srv_idx || srv_idx >= heaps.image_capacity() || heaps.replaced(srv_idx) || heaps.rebind_inflight(srv_idx))
        return fallback(R::SrvDescriptor);
    const uint64_t srv_slot_gen = heaps.image_slot_gen(srv_idx);

    const auto* uav_word7 = reinterpret_cast<const uint32_t*>(table1 + 0x20u + 28u);
    const uint32_t uav_idx = read_uav_word7_cached(uav_word7);
    if (!uav_idx || !heaps.storage_twin(uav_idx))
        return fallback(R::UavNotTwin);

    uint64_t cbv_dev_va = 0;
    uint32_t cbv_slot_words[8]{};
    bool cbv_is_persistent = false;
    uint64_t cbv_pre_unmap_seq = 0;
    uint32_t cbv_mapping_gen = 0;
    {
        R cbv_fail = R::CbvDescriptor;
        if (!parse_cbv_slot_bda(ctx_, cached_fa_dev_lo_, cached_fa_dev_hi_, table1 + 0x40u, 8ull, cbv_dev_va,
                                cbv_slot_words, cbv_is_persistent, cbv_pre_unmap_seq, cbv_mapping_gen, cbv_fail))
            return fallback(cbv_fail);
    }

    ImageView* src_view = nullptr;
    ImageView* dst_view = nullptr;
    ImageRefGuard src_guard, dst_guard;
    heaps.with_owner(srv_idx, [&](void* raw) {
        auto* sv = static_cast<ImageView*>(raw);
        if (sv && sv->image && sv->image->try_retain()) {
            src_view = sv;
            src_guard.img = sv->image;
        }
    });
    heaps.with_owner(uav_idx, [&](void* raw) {
        auto* dv = static_cast<ImageView*>(raw);
        if (dv && dv->image && dv->image->try_retain()) {
            dst_view = dv;
            dst_guard.img = dv->image;
        }
    });
    if (!src_view || !dst_view)
        return fallback(R::ImageOrFormatMismatch);
    Image* src_img = src_guard.img;
    Image* dst_img = dst_guard.img;
    if (!src_img->image || !dst_img->image || src_img->type != VK_IMAGE_TYPE_2D || dst_img->type != VK_IMAGE_TYPE_2D ||
        src_img->samples != 1u || dst_img->samples != 1u)
        return fallback(R::ImageOrFormatMismatch);

    if (!is_exact_depth_fmt(dst_img->format) || !(dst_img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        !(dst_img->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
        !(src_img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        return fallback(R::ImageOrFormatMismatch);
    if (is_float_depth_fmt(dst_img->format) && !ctx_.unrestricted_float_depth_zrop_enabled())
        return fallback(R::ImageOrFormatMismatch);

    const ViewKey& sk = src_view->key;
    const ViewKey& dk = dst_view->key;
    const bool dst_type_ok =
        dk.type == VK_IMAGE_VIEW_TYPE_2D || (dk.type == VK_IMAGE_VIEW_TYPE_2D_ARRAY && dk.layer_count == 1u);
    if (!is_valid_gather_src_view(src_img, sk) || dk.empty_mip_range || !dst_type_ok ||
        dk.aspect != VK_IMAGE_ASPECT_DEPTH_BIT || dk.format != dst_img->format || dk.mip_count != 1u ||
        dk.layer_count != 1u)
        return fallback(R::ViewMismatch);

    if (sk.base_mip >= src_img->mips || sk.layer_count < 1u || sk.base_layer >= src_img->layers ||
        dk.base_mip >= dst_img->mips || dk.base_layer >= dst_img->layers)
        return fallback(R::LayerBounds);

    if (subresources_overlap(src_img, sk.base_mip, sk.base_layer, 1u, dst_img, dk.base_mip, dk.base_layer, 1u) ||
        (src_img != dst_img && images_may_alias(src_img, dst_img)))
        return fallback(R::SelfOrAliasOverlap);

    const uint32_t src_w = std::max(1u, src_img->width >> sk.base_mip);
    const uint32_t src_h = std::max(1u, src_img->height >> sk.base_mip);
    const uint32_t dst_w = std::max(1u, dst_img->width >> dk.base_mip);
    const uint32_t dst_h = std::max(1u, dst_img->height >> dk.base_mip);
    const uint32_t render_w = uint32_t(std::min<uint64_t>(uint64_t(gx) * 8ull, dst_w));
    const uint32_t render_h = uint32_t(std::min<uint64_t>(uint64_t(gy) * 8ull, dst_h));
    if (!render_w || !render_h)
        return fallback(R::ExtentMismatch);

    const bool inputs_immutable_rc = memory::is_immutable_range_c(table1, kTableBytes);

    ViewKey pass_sk{};
    pass_sk.type = VK_IMAGE_VIEW_TYPE_2D;
    pass_sk.format = src_img->format;
    pass_sk.aspect = sk.aspect;
    pass_sk.base_mip = sk.base_mip;
    pass_sk.mip_count = 1u;
    pass_sk.base_layer = sk.base_layer;
    pass_sk.layer_count = 1u;
    ViewKey pass_dk{};
    pass_dk.type = VK_IMAGE_VIEW_TYPE_2D;
    pass_dk.format = dst_img->format;
    pass_dk.aspect = dst_img->aspects;
    pass_dk.base_mip = dk.base_mip;
    pass_dk.mip_count = 1u;
    pass_dk.base_layer = dk.base_layer;
    pass_dk.layer_count = 1u;
    std::string why;
    ImageView* pass_src_view = ctx_.get_view(src_img, pass_sk, why);
    ImageView* pass_dst_view = ctx_.get_view(dst_img, pass_dk, why);
    if (!pass_src_view || !pass_dst_view)
        return fallback(R::ViewMismatch);

    const uint32_t src_heap_idx = ctx_.heap_index(pass_src_view, false);
    const VkImageView dst_vk_view = ctx_.ensure_image_view(pass_dst_view);
    uint32_t sampler_idx = 0;
    const VkPipeline pipe =
        ctx_.depth_zrop_pipeline(VkDeviceContext::DepthZropKind::Upscale23219, dst_img->format, sampler_idx);
    if (!src_heap_idx || !dst_vk_view || !pipe)
        return fallback(R::ViewMismatch);

    if (__builtin_expect(compute_family_, 0))
        split_segment(true);
    ensure_cb_open();

    const uint8_t need_domains = uint8_t(kDomGfxShader | kDomAttachment);
    end_rendering();
    use_image(src_img);
    use_image(dst_img, /*volatile_uav_ref=*/false, /*is_write=*/true);
    if (__builtin_expect(pending_twin_count_ != 0, 0)) {
        if (inputs_immutable_rc) {
            flush_pending_twins_for_image(src_img);
            flush_pending_twins_for_image(dst_img);
        } else {
            flush_pending_twins(TwinFlush::kImageOp);
        }
    }
    (void)note_intralist_pool_handoff(src_img);
    trigger_intralist_pool_handoff(dst_img, need_domains);
    record_uav_word7_in_segment(uav_word7, uav_idx);

    if (__builtin_expect(deferred_cs_pending_, 0) && uav_barrier_elision_) {
        promote_deferred_cs_into_pending();
        if (pb_.pending)
            flush_barrier(ConsumerInfo{.domains = need_domains});
    }
    if (__builtin_expect(
            (seg_entry_owed_ & need_domains) || owed_prods_[kDomIdxGfxShader] || owed_prods_[kDomIdxAttachment], 0))
        settle_owed_dependency(ConsumerInfo{.domains = need_domains});

    invalidate_twin_depth_seed(dst_img);
    alias_event(src_img, Recording::AliasEvent::Read, "native depth upscale (CS_DepthUpscale Z-ROP) reading",
                {uint16_t(sk.base_mip), 1, uint16_t(sk.base_layer), 1, 0, 0, src_w, src_h, uint8_t(sk.aspect)});
    // Written pixel coverage depends on live GPU CBV b7 dims (depth_upscale.frag discards px >= dims); record Write
    // rather than Init so untouched aliased pixels are never falsely marked initialized.
    alias_event(dst_img, Recording::AliasEvent::Write, "native depth upscale (CS_DepthUpscale Z-ROP) writing",
                {uint16_t(dk.base_mip), 1, uint16_t(dk.base_layer), 1, 0, 0, render_w, render_h,
                 uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT)});

    auto emit_zrop = [&]() {
        const VkMemoryBarrier2 cbv_pre = make_cbv_bda_pre_barrier(/*vs_reads_cbv=*/false);
        const VkImageMemoryBarrier2 img_pre[2] = {
            make_zrop_src_pre_barrier(src_img, sk.base_mip, sk.base_layer, 1u),
            make_zrop_dst_pre_barrier(dst_img, dk.base_mip, dk.base_layer, 1u),
        };
        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.memoryBarrierCount = 1;
        pre_dep.pMemoryBarriers = &cbv_pre;
        pre_dep.imageMemoryBarrierCount = 2;
        pre_dep.pImageMemoryBarriers = img_pre;
        record_cmd(vkCmdPipelineBarrier2, &pre_dep);

        if (!heaps_bound_)
            bind_descriptor_heaps();

        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = dst_vk_view;
        att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo stencil = att;
        stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
        stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
        VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
        info.renderArea = {{0, 0}, {render_w, render_h}};
        info.layerCount = 1;
        info.pDepthAttachment = &att;
        if (dst_img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
            info.pStencilAttachment = &stencil;
        record_cmd(vkCmdBeginRendering, &info);
        record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        const VkViewport vp{0.0f, 0.0f, float(render_w), float(render_h), 0.0f, 1.0f};
        record_cmd(vkCmdSetViewport, 0, 1, &vp);
        record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
        struct DepthUpscalePush {
            uint64_t cbv_va;
            uint32_t image_index;
            uint32_t sampler_index;
        } pc{cbv_dev_va, src_heap_idx, sampler_idx};
        push_data(0, &pc, sizeof pc);
        record_cmd(vkCmdDraw, 3, 1, 0, 0);
        record_cmd(vkCmdEndRendering);

        const VkMemoryBarrier2 cbv_post = make_cbv_bda_post_barrier(/*vs_reads_cbv=*/false);
        const VkImageMemoryBarrier2 img_post[2] = {
            make_zrop_src_post_barrier(src_img, sk.base_mip, sk.base_layer, 1u),
            make_zrop_dst_post_barrier(dst_img, dk.base_mip, dk.base_layer, 1u),
        };
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.memoryBarrierCount = 1;
        post_dep.pMemoryBarriers = &cbv_post;
        post_dep.imageMemoryBarrierCount = 2;
        post_dep.pImageMemoryBarriers = img_post;
        record_cmd(vkCmdPipelineBarrier2, &post_dep);
    };

    const uint64_t texels = uint64_t(render_w) * render_h;
    if (cbv_is_persistent)
        rec_->segments[seg_idx_].zrop_constant_buffers.push_back(
            {cbv_dev_va, 8ull, cbv_pre_unmap_seq, cbv_mapping_gen});

    const uint32_t span_q = profile_span_begin();
    emit_zrop();
    profile_span_end(span_q, Recording::kProfileCopy, texels);
    if (!inputs_immutable_rc) {
        DescriptorHeapStore::RecordingImageWitness wits[2]{};
        wits[0].guest_slot_va = table1;
        wits[0].word0_ptr = reinterpret_cast<const uint32_t*>(table1);
        wits[0].expected_heap_index = srv_idx;
        wits[0].expected_slot_gen = srv_slot_gen;
        std::memcpy(wits[0].expected_words, srv_w, sizeof wits[0].expected_words);

        wits[1].guest_slot_va = table1 + 0x40u;
        wits[1].word0_ptr = reinterpret_cast<const uint32_t*>(table1 + 0x40u);
        wits[1].expected_heap_index = 0u;
        std::memcpy(wits[1].expected_words, cbv_slot_words, sizeof wits[1].expected_words);
        commit_lowered_descriptor_witnesses(wits, 2u);
    }
    forget_bound_state();
    known_push_bytes_ = 0;
    record_stored(dst_img, false);
    unbarriered_prods_ |= kProdDepthAtt | kProdGfxShader;

    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
    count_depth_upscale_native_lowered(texels);
    return true;
}

bool Translator::try_lower_zero_fill(const CmdDraw* c, const DispatchShape& shape,
                                     DepthCopyFallbackReason& out_reason) {
    (void)c;
    using R = DepthCopyFallbackReason;
    auto fallback = [&](R reason, std::atomic<uint64_t>& bucket) noexcept -> bool {
        out_reason = reason;
        g_zero_fill_counters.fallbacks.fetch_add(1, std::memory_order_relaxed);
        bucket.fetch_add(1, std::memory_order_relaxed);
        return false;
    };

    // Environment & dispatch-shape preconditions (shader #22570: group=64x1x1, root registers, no queries/capture).
    // Do NOT reject `shader_is_overridden(kComputeGraphZeroOpHash)`: compute_graph_ops/manifest.toml ships #22570 in
    // the built-in override pack, and vkCmdFillBuffer is 0-ULP bit-identical on both graphics and async compute queues.
    if (capturing_ || active_queries_ != 0 || statistics_queries_ != 0 || !shape.ok || shape.by_threads ||
        compute_info_.launch != LaunchLayout::RootRegisters || compute_info_.console_group[0] != 64u ||
        compute_info_.console_group[1] != 1u || compute_info_.console_group[2] != 1u ||
        (bind_flags_ & kBindRootBeforeSig) != 0)
        return fallback(R::Precondition, g_zero_fill_counters.fb_precondition);

    ensure_binder();
    if (!binder_ || binder_->table_form())
        return fallback(R::BinderOrLayout, g_zero_fill_counters.fb_binder_or_layout);
    if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
        set_heaps();
        bind_flags_ &= ~kBindHeapsChanged;
    }
    if (compute_info_.root_key != 0 && compute_info_.root_key != binder_->bound_key(true))
        return fallback(R::BinderOrLayout, g_zero_fill_counters.fb_binder_or_layout);

    // compute_graph_ops:CS_ZeroOperation_63bfc116_Wrapped (shader #22570, hash 0x85a2567b29ca0834):
    //   param0 (s4):     DescriptorTable (space1): +0x00 u12 UAV TypedBuffer Tensor(0) (32B slot: V# w0..3 + native
    //   w4..7) param1 (s5, s6): RootConstants (b501): c0 = GraphOutputOffset (2-elem units), c1 = GraphElementCount
    //   (elems)
    const RootLayout* layout = binder_->layout(true);
    if (!layout || layout->parameters.size() < 2u || layout->parameters[0].parameter_type != 0u ||
        layout->parameters[1].parameter_type != 1u || layout->parameters[1].constants.num_32bit_values < 2u)
        return fallback(R::BinderOrLayout, g_zero_fill_counters.fb_binder_or_layout);

    const uint32_t* constants = binder_->constants_data(true, 1u);
    if (!constants)
        return fallback(R::BinderOrLayout, g_zero_fill_counters.fb_binder_or_layout);
    const uint32_t c0 = constants[0];
    const uint32_t c1 = constants[1];
    const uint32_t gx = shape.count[0];
    const uint32_t gy = shape.count[1];
    const uint32_t gz = shape.count[2];

    auto finish_noop = [&]() noexcept -> bool {
        // `cmd_dispatch` calls `finish_work_op()` after a lowered dispatch returns true, setting
        // `work_since_barrier_ = true`. If no producer bit is active yet, classify as kProdCompute so an immediately
        // following barrier stays on the narrow path instead of falling back to FullBarrierCause::Unclass.
        if (unbarriered_prods_ == 0 && !work_since_barrier_)
            unbarriered_prods_ |= kProdCompute;
        g_zero_fill_counters.lowered_noops.fetch_add(1, std::memory_order_relaxed);
        return true;
    };

    // Zero active lanes: shader branches over descriptor load and store (`s_cbranch_execz -> s_endpgm`).
    if (!gx || !gy || !gz || !c1)
        return finish_noop();

    // Validate table0 bounds and witnessability (reject volatile/GPU-written/same-CL-written descriptor slots).
    constexpr uint64_t kSlotBytes = 32ull;
    const uint64_t table0 = binder_->view_value(true, 0u) & RootValues::kValueMask;
    const HeapBinding& heap = binder_->resource_heap();
    if (!table0 || !heap.game_va || table0 < heap.game_va || heap.bytes < kSlotBytes ||
        (table0 - heap.game_va) > heap.bytes - kSlotBytes)
        return fallback(R::TableBoundsOrUnwitnessable, g_zero_fill_counters.fb_table_or_witness);

    const DescriptorHeapStore& heaps = ctx_.descriptor_heaps();
    if (heaps.is_guest_slot_unwitnessable(table0, kSlotBytes) ||
        same_cl_write_ranges_.overlaps(table0, table0 + kSlotBytes) ||
        guest_va_ranges_overlap(pb_uav_guest_ranges_, table0, table0 + kSlotBytes) ||
        guest_va_ranges_overlap(deferred_cs_write_ranges_, table0, table0 + kSlotBytes) ||
        guest_va_ranges_overlap(unbarriered_cs_write_ranges_, table0, table0 + kSlotBytes))
        return fallback(R::TableBoundsOrUnwitnessable, g_zero_fill_counters.fb_table_or_witness);

    uint32_t slot_w[8];
    std::memcpy(slot_w, memory::descriptor_read_ptr(reinterpret_cast<const void*>(table0), kSlotBytes), kSlotBytes);

    const ZeroFillPlan plan = plan_compute_graph_zero_fill(slot_w, c0, c1, gx, gy, gz);
    switch (plan.status) {
    case ZeroFillPlan::Status::Fill:
        break;
    case ZeroFillPlan::Status::NoOp:
        if (plan.needs_slot_witness && !memory::is_immutable_range_c(table0, kSlotBytes)) {
            DescriptorHeapStore::RecordingImageWitness wit{};
            wit.guest_slot_va = table0;
            wit.word0_ptr = reinterpret_cast<const uint32_t*>(table0);
            wit.expected_heap_index = 0u;
            std::memcpy(wit.expected_words, slot_w, sizeof wit.expected_words);
            commit_lowered_descriptor_witnesses(&wit, 1u);
        }
        return finish_noop();
    case ZeroFillPlan::Status::FallbackSplitSpan:
        return fallback(R::SrvDescriptor, g_zero_fill_counters.fb_split_span);
    case ZeroFillPlan::Status::FallbackIndexOverflow:
        return fallback(R::ExtentMismatch, g_zero_fill_counters.fb_index_overflow);
    case ZeroFillPlan::Status::FallbackAlignment:
        return fallback(R::ViewMismatch, g_zero_fill_counters.fb_alignment);
    case ZeroFillPlan::Status::FallbackDescriptor:
    default:
        return fallback(R::SrvDescriptor, g_zero_fill_counters.fb_descriptor);
    }

    // Resolve base guest VA via API-tracked BufferSlotMeta first; fall back to GpuMemory reverse lookup for raw
    // CPU-copied Range C descriptors.
    uint64_t base_guest_va = 0;
    BufferSlotMeta meta{};
    if (ctx_.lookup_buffer_slot(table0, meta) && std::memcmp(meta.vsharp, slot_w, sizeof meta.vsharp) == 0 &&
        meta.device_address == plan.base_dev_va && meta.guest_va != 0) {
        if (!meta.is_writable)
            return fallback(R::SrvDescriptor, g_zero_fill_counters.fb_descriptor);
        base_guest_va = meta.guest_va;
    } else if (ctx_.gpu_memory().find_guest_for_device(plan.base_dev_va, plan.base_dev_va, base_guest_va) !=
               memory::GpuMemory::DeviceLookupResult::Found) {
        return fallback(R::ViewMismatch, g_zero_fill_counters.fb_backing_span);
    }
    if (base_guest_va > UINT64_MAX - plan.byte_offset ||
        base_guest_va + plan.byte_offset > UINT64_MAX - plan.fill_bytes)
        return fallback(R::ExtentMismatch, g_zero_fill_counters.fb_backing_span);
    const uint64_t fill_guest_va = base_guest_va + plan.byte_offset;

    if (ctx_.gpu_memory().is_gpu_readonly_committed(fill_guest_va, plan.fill_bytes))
        return fallback(R::ViewMismatch, g_zero_fill_counters.fb_backing_span);
    // Reject self-modifying descriptor slot fill.
    if (fill_guest_va < table0 + kSlotBytes && table0 < fill_guest_va + plan.fill_bytes)
        return fallback(R::TableBoundsOrUnwitnessable, g_zero_fill_counters.fb_table_or_witness);

    uint64_t fa_lo = cached_fa_dev_lo_;
    uint64_t fa_hi = cached_fa_dev_hi_;
    if (__builtin_expect(fa_hi == 0, 0)) {
        if (ctx_.gpu_memory().frame_arena_device_range(fa_lo, fa_hi)) {
            cached_fa_dev_lo_ = fa_lo;
            cached_fa_dev_hi_ = fa_hi;
        }
    }
    const bool in_frame_arena =
        plan.fill_dev_va >= fa_lo && plan.fill_dev_va < fa_hi && plan.fill_bytes <= fa_hi - plan.fill_dev_va;

    // Capture unmap/mapping generations before resolving residency so Execute can detect an intervening unmap.
    const uint64_t pre_unmap_seq = in_frame_arena ? 0ull : ctx_.gpu_memory().unmap_seq();
    const uint32_t pre_mapping_gen = in_frame_arena ? 0u : ctx_.native_buffer_mapping_gen();

    memory::GpuMemory::CaptureRange backing{};
    const memory::GpuSpan span =
        ctx_.gpu_memory().existing_capture_span(fill_guest_va, plan.fill_dev_va, plan.fill_bytes, &backing);
    if (!span.buffer || span.device_address != plan.fill_dev_va || span.bytes < plan.fill_bytes ||
        plan.fill_dev_va < backing.address)
        return fallback(R::ViewMismatch, g_zero_fill_counters.fb_backing_span);
    if ((span.offset & 3ull) != 0ull)
        return fallback(R::ViewMismatch, g_zero_fill_counters.fb_alignment);

    const bool inputs_immutable_rc = memory::is_immutable_range_c(table0, kSlotBytes);

    // Synchronize prior producers/readers and aliased depth twins into VK_PIPELINE_STAGE_2_CLEAR_BIT / TRANSFER_WRITE.
    // Note: vkCmdFillBuffer is valid on both graphics and dedicated compute queues (no segment split needed).
    ensure_cb_open();
    end_rendering();
    sync_before_copy_if_needed();
    if (__builtin_expect(pending_twin_count_ != 0, 0))
        flush_aliased_pending_twins();
    if (__builtin_expect(deferred_cs_pending_, 0) && uav_barrier_elision_) {
        promote_deferred_cs_into_pending();
        if (pb_.pending)
            flush_barrier(ConsumerInfo{.domains = kDomClear});
    }
    if (__builtin_expect((seg_entry_owed_ & kDomClear) || owed_prods_[kDomIdxClear], 0)) {
        settle_owed_dependency(ConsumerInfo{.domains = kDomClear},
                               indirect_read_since_barrier_ ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0ull);
    } else if (__builtin_expect(indirect_read_since_barrier_, 0)) {
        emit_dep(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, 0);
        ++stats_.barriers_emitted;
    }

    const CopyTouch touched = buffer_touch(span, plan.fill_bytes, true, fill_guest_va);
    order_copy(&touched, 1);

    note_same_cl_guest_write(fill_guest_va, plan.fill_bytes);
    note_seg_buffer_use();
    note_pool_buffer_write_if_checking(fill_guest_va, "ZeroFill");
    check_frame_suffix_gpu_write_if_checking(fill_guest_va, plan.fill_bytes, "ZeroFill");
    if (__builtin_expect(ctx_.gpu_memory().has_mem_watch(), 0))
        note_mem_watch_bind_cold(fill_guest_va, plan.fill_bytes, "ZeroFill", /*is_write=*/true);
    if (__builtin_expect(detailed_fault_, 0))
        note_segment_buffer_use_cold(span.device_address, plan.fill_bytes);
    if (__builtin_expect(ctx_.checking_mode(), 0))
        note_slot2_access_cold(fill_guest_va, plan.fill_bytes);

    if (!in_frame_arena)
        rec_->segments[seg_idx_].zrop_constant_buffers.push_back(
            {plan.fill_dev_va, plan.fill_bytes, pre_unmap_seq, pre_mapping_gen});

    const uint32_t span_q = profile_span_begin();
    record_cmd(vkCmdFillBuffer, span.buffer, span.offset, plan.fill_bytes, 0u);
    profile_span_end(span_q, Recording::kProfileClear, plan.fill_bytes);

    if (!inputs_immutable_rc) {
        DescriptorHeapStore::RecordingImageWitness wit{};
        wit.guest_slot_va = table0;
        wit.word0_ptr = reinterpret_cast<const uint32_t*>(table0);
        wit.expected_heap_index = 0u;
        std::memcpy(wit.expected_words, slot_w, sizeof wit.expected_words);
        commit_lowered_descriptor_witnesses(&wit, 1u);
    }

    copy_ran_since_barrier_ = true;
    // Publish kProdTransfer so every downstream barrier (including compute UAV barriers) emits
    // VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT / VK_ACCESS_2_TRANSFER_WRITE_BIT instead of compute-only masks, and
    // disable closed-world CS-only UAV barrier elision across this transfer write.
    unbarriered_prods_ |= kProdTransfer;
    if (__builtin_expect(uav_barrier_elision_, 1))
        unbarriered_cs_unknown_ = true;
    if (span.row == memory::Row::Shared || span.row == memory::Row::CpuHeap)
        host_write_follows();
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_seg_meta_.wrote_storage = true;
        inv_record_write_cold(span.device_address, plan.fill_bytes, kProdTransfer);
    }
    g_zero_fill_counters.lowered_fills.fetch_add(1, std::memory_order_relaxed);
    g_zero_fill_counters.lowered_bytes.fetch_add(plan.fill_bytes, std::memory_order_relaxed);
    return true;
}

} // namespace host::gfx::xlat_detail

namespace host::gfx {

ZeroFillLoweringStats zero_fill_lowering_stats() noexcept {
    using xlat_detail::g_zero_fill_counters;
    return {
        g_zero_fill_counters.lowered_fills.load(std::memory_order_relaxed),
        g_zero_fill_counters.lowered_noops.load(std::memory_order_relaxed),
        g_zero_fill_counters.lowered_bytes.load(std::memory_order_relaxed),
        g_zero_fill_counters.fallbacks.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_precondition.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_binder_or_layout.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_table_or_witness.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_descriptor.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_split_span.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_index_overflow.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_alignment.load(std::memory_order_relaxed),
        g_zero_fill_counters.fb_backing_span.load(std::memory_order_relaxed),
    };
}

void reset_zero_fill_lowering_stats() noexcept {
    using xlat_detail::g_zero_fill_counters;
    g_zero_fill_counters.lowered_fills.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.lowered_noops.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.lowered_bytes.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fallbacks.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_precondition.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_binder_or_layout.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_table_or_witness.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_descriptor.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_split_span.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_index_overflow.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_alignment.store(0, std::memory_order_relaxed);
    g_zero_fill_counters.fb_backing_span.store(0, std::memory_order_relaxed);
}

} // namespace host::gfx
