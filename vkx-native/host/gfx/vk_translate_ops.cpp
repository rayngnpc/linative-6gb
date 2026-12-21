#include <cinttypes>

#include "diag/diag.h"
#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/vk_translate_internal.h"

namespace host::gfx::xlat_detail {

void Translator::record_local_streamed_write(const Image* img, uint32_t full_mip_mask, uint32_t first_layer,
                                             uint32_t layer_count) {
    if (!img || full_mip_mask == 0 || layer_count == 0)
        return;
    streamed_local_writes_.push_back({img->image_id, full_mip_mask, first_layer, layer_count});
}

void Translator::fill_local_streamed_slice_masks(const Image* img, std::vector<uint32_t>& out) const {
    out.clear();
    if (!img || streamed_local_writes_.empty() || img->layers <= 1)
        return;
    bool any = false;
    for (const auto& w : streamed_local_writes_) {
        if (w.image_id == img->image_id) {
            any = true;
            break;
        }
    }
    if (!any)
        return;
    out.assign(img->layers, 0u);
    for (const auto& w : streamed_local_writes_) {
        if (w.image_id != img->image_id)
            continue;
        const uint32_t end_l = std::min<uint32_t>(w.first_layer + w.layer_count, img->layers);
        for (uint32_t l = w.first_layer; l < end_l; ++l)
            out[l] |= w.mip_mask;
    }
}

uint32_t Translator::local_streamed_written_mask(const Image* img, uint32_t layer, bool whole_resource) const noexcept {
    if (!img || streamed_local_writes_.empty())
        return 0;
    if (!whole_resource) {
        uint32_t mask = 0;
        for (const auto& w : streamed_local_writes_) {
            if (w.image_id == img->image_id && layer >= w.first_layer && layer < w.first_layer + w.layer_count)
                mask |= w.mip_mask;
        }
        return mask;
    }
    // Whole-resource read: a mip is locally available across all layers if every layer [0..img->layers) received it.
    const uint32_t layers = std::max(1u, img->layers);
    uint32_t all_layers = ~0u;
    for (uint32_t l = 0; l < layers; ++l) {
        uint32_t lmask = 0;
        for (const auto& w : streamed_local_writes_) {
            if (w.image_id == img->image_id && l >= w.first_layer && l < w.first_layer + w.layer_count)
                lmask |= w.mip_mask;
        }
        all_layers &= lmask;
        if (all_layers == 0)
            break;
    }
    return all_layers;
}

void Translator::emit_buffer_copy(uint64_t src_va, uint64_t dst_va, uint64_t bytes) {
    const memory::GpuSpan src = resolve(src_va, bytes);
    const memory::GpuSpan dst = resolve(dst_va, bytes, /*for_read=*/false);
    const CopyTouch touched[2] = {buffer_touch(src, bytes, false, src_va), buffer_touch(dst, bytes, true, dst_va)};
    order_copy(touched, 2);
    VkBufferCopy2 r{VK_STRUCTURE_TYPE_BUFFER_COPY_2, nullptr, src.offset, dst.offset, bytes};
    VkCopyBufferInfo2 i{VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, nullptr, src.buffer, dst.buffer, 1, &r};
    const uint32_t span_q = profile_span_begin();
    record_cmd(vkCmdCopyBuffer2, &i);
    profile_span_end(span_q, Recording::kProfileCopy, bytes);
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_seg_meta_.wrote_storage = true;
        inv_record_write_cold(dst.device_address, bytes, kProdTransfer);
    }
}

namespace {
bool is_full_clear_rects(const D3D12Rect* rects, uint32_t num_rects, VkExtent2D ext) noexcept {
    if (num_rects == 0)
        return true;
    if (num_rects == 1)
        return rects[0].left <= 0 && rects[0].top <= 0 && rects[0].right >= int32_t(ext.width) &&
               rects[0].bottom >= int32_t(ext.height);
    return false;
}
void emit_clear_rects(VkCommandBuffer cmd, const VkClearAttachment& ca, const D3D12Rect* rects, uint32_t num_rects,
                      VkExtent2D ext, uint32_t layers) {
    VkClearRect batch[16];
    uint32_t n = 0;
    for (uint32_t i = 0; i < num_rects; ++i) {
        const int32_t x0 = std::max(0, rects[i].left), y0 = std::max(0, rects[i].top);
        const int32_t x1 = std::min<int32_t>(int32_t(ext.width), rects[i].right);
        const int32_t y1 = std::min<int32_t>(int32_t(ext.height), rects[i].bottom);
        if (x1 <= x0 || y1 <= y0)
            continue;
        batch[n++] = {{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}}, 0, layers};
        if (n == 16) {
            vkCmdClearAttachments(cmd, 1, &ca, n, batch);
            n = 0;
        }
    }
    if (n)
        vkCmdClearAttachments(cmd, 1, &ca, n, batch);
}

uint32_t float_to_clear_uint(float f, uint32_t max_val) noexcept {
    if (!(f > 0.0f)) // NaN, -inf, negative, -0.0f, +0.0f -> 0
        return 0u;
    if (max_val == UINT32_MAX) {
        if (f >= 4294967296.0f) // 2^32 (also catches +inf)
            return UINT32_MAX;
        return static_cast<uint32_t>(f);
    }
    const float fmax = static_cast<float>(max_val); // exact for <= 24-bit ranges (3, 255, 1023, 65535)
    if (f >= fmax)
        return max_val;
    return static_cast<uint32_t>(f);
}

int32_t float_to_clear_sint(float f, int32_t min_val, int32_t max_val) noexcept {
    if (std::isnan(f))
        return 0;
    if (min_val == INT32_MIN && max_val == INT32_MAX) {
        if (f <= -2147483648.0f) // -2^31 (exact, also catches -inf)
            return INT32_MIN;
        if (f >= 2147483648.0f) // +2^31 (also catches +inf)
            return INT32_MAX;
        return static_cast<int32_t>(f);
    }
    if (f <= static_cast<float>(min_val))
        return min_val;
    if (f >= static_cast<float>(max_val))
        return max_val;
    return static_cast<int32_t>(f);
}

// Per D3D12 ClearRenderTargetView, ColorRGBA[4] is always FLOAT[4]; integer RTV formats convert each channel
// (NaN -> 0, truncate toward zero, saturate to component range) into VkClearColorValue::uint32/int32.
VkClearValue make_rtv_clear_value(VkFormat fmt, const float color[4]) noexcept {
    VkClearValue value{};
    auto fill_uint = [&](uint32_t max_rgb, uint32_t max_a) {
        value.color.uint32[0] = float_to_clear_uint(color[0], max_rgb);
        value.color.uint32[1] = float_to_clear_uint(color[1], max_rgb);
        value.color.uint32[2] = float_to_clear_uint(color[2], max_rgb);
        value.color.uint32[3] = float_to_clear_uint(color[3], max_a);
    };
    auto fill_sint = [&](int32_t min_rgb, int32_t max_rgb, int32_t min_a, int32_t max_a) {
        value.color.int32[0] = float_to_clear_sint(color[0], min_rgb, max_rgb);
        value.color.int32[1] = float_to_clear_sint(color[1], min_rgb, max_rgb);
        value.color.int32[2] = float_to_clear_sint(color[2], min_rgb, max_rgb);
        value.color.int32[3] = float_to_clear_sint(color[3], min_a, max_a);
    };
    switch (fmt) {
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8B8_UINT:
    case VK_FORMAT_B8G8R8_UINT:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_B8G8R8A8_UINT:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        fill_uint(0xFFu, 0xFFu);
        return value;
    case VK_FORMAT_A2R10G10B10_UINT_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        fill_uint(0x3FFu, 0x3u);
        return value;
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16A16_UINT:
        fill_uint(0xFFFFu, 0xFFFFu);
        return value;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT:
        fill_uint(UINT32_MAX, UINT32_MAX);
        return value;
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8_SINT:
    case VK_FORMAT_B8G8R8_SINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_SINT:
    case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        fill_sint(INT8_MIN, INT8_MAX, INT8_MIN, INT8_MAX);
        return value;
    case VK_FORMAT_A2R10G10B10_SINT_PACK32:
    case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        fill_sint(-512, 511, -2, 1);
        return value;
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16A16_SINT:
        fill_sint(INT16_MIN, INT16_MAX, INT16_MIN, INT16_MAX);
        return value;
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32A32_SINT:
        fill_sint(INT32_MIN, INT32_MAX, INT32_MIN, INT32_MAX);
        return value;
    default:
        std::memcpy(value.color.float32, color, 16);
        return value;
    }
}
} // namespace

void Translator::flush_pending_clears() {
    if (!pending_clear_count_)
        return;
    ensure_cb_open();
    settle_owed_dependency(ConsumerInfo{.domains = kDomClear | kDomAttachment});
    for (uint32_t i = 0; i < pending_clear_count_; ++i) {
        const PendingClear& pc = pending_clears_[i];
        ImageView* v = pc.view;
        Image* img = v->image;
        if (!pc.is_dsv) {
            if (img->type != VK_IMAGE_TYPE_3D && v->key.format == img->format &&
                (img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                order_attachments(&img, 1);
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, v->key.base_mip, v->key.mip_count,
                                                    v->key.base_layer, v->key.layer_count};
                const uint32_t span_q = profile_span_begin();
                record_cmd(vkCmdClearColorImage, img->image, VK_IMAGE_LAYOUT_GENERAL, &pc.value.color, 1, &range);
                profile_span_end(span_q, Recording::kProfileClear, uint64_t(img->width) * img->height);
                record_stored(img, true);
                unbarriered_prods_ |= kProdTransfer;
            } else {
                const VkExtent2D ext = view_extent(v);
                VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                att.imageView = ctx_.ensure_image_view(v);
                att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                att.clearValue = pc.value;
                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                ri.renderArea = {{0, 0}, ext};
                ri.layerCount = v->key.layer_count;
                ri.colorAttachmentCount = 1;
                ri.pColorAttachments = &att;
                order_attachments(&img, 1);
                record_cmd(vkCmdBeginRendering, &ri);
                record_cmd(vkCmdEndRendering);
                record_stored(img, false);
                unbarriered_prods_ |= kProdColorAtt;
            }
        } else {
            const VkExtent2D ext = view_extent(v);
            VkRenderingAttachmentInfo d{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            d.imageView = ctx_.ensure_image_view(v);
            d.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            d.clearValue = pc.value;
            VkRenderingAttachmentInfo s = d;
            d.loadOp = pc.clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_NONE;
            d.storeOp = pc.clear_depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
            s.loadOp = pc.clear_stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_NONE;
            s.storeOp = pc.clear_stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, ext};
            ri.layerCount = v->key.layer_count;
            if (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
                ri.pDepthAttachment = &d;
            if (img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
                ri.pStencilAttachment = &s;
            order_attachments(&img, 1);
            record_cmd(vkCmdBeginRendering, &ri);
            record_cmd(vkCmdEndRendering);
            record_stored(img, false);
            unbarriered_prods_ |= kProdDepthAtt;
            if (__builtin_expect(RuntimeInvariants::enabled(), 0))
                inv_seg_meta_.wrote_depth = true;
        }
    }
    pending_clear_count_ = 0;
}

void Translator::clear_rtv(const CmdClearRtv* c) {
    ImageView* v = view_of(c->rtv, DescriptorKind::Rtv, "ClearRenderTargetView");
    use_image(v->image, /*volatile_uav_ref=*/false, /*is_write=*/true);
    Recording::p3_note(rec_->p3_rt_images, reinterpret_cast<uint64_t>(v->image->image)); // gate 79
    if (__builtin_expect(pending_twin_count_ != 0, 0))
        flush_pending_twins_for_image(v->image);
    trigger_intralist_pool_handoff(v->image, kDomClear | kDomAttachment);
    // Record initialisation at the subresource and rectangle grain cleared (A03).
    const VkExtent2D rtv_ext = view_extent(v);
    const D3D12Rect* rects = c->num_rects ? c->rects : nullptr;
    const bool full_clear = is_full_clear_rects(rects, c->num_rects, rtv_ext);
    const uint16_t bm = uint16_t(v->key.base_mip), mc = uint16_t(v->key.mip_count);
    const uint16_t bl = uint16_t(v->key.base_layer), lc = uint16_t(v->key.layer_count);
    if (full_clear) {
        alias_event(v->image, Recording::AliasEvent::Init, "ClearRenderTargetView", {bm, mc, bl, lc, 0, 0, 0, 0});
    } else {
        for (uint32_t i = 0; i < c->num_rects; ++i) {
            const int32_t x0 = std::clamp(rects[i].left, 0, int32_t(rtv_ext.width));
            const int32_t y0 = std::clamp(rects[i].top, 0, int32_t(rtv_ext.height));
            const int32_t x1 = std::clamp(rects[i].right, 0, int32_t(rtv_ext.width));
            const int32_t y1 = std::clamp(rects[i].bottom, 0, int32_t(rtv_ext.height));
            if (x0 < x1 && y0 < y1)
                alias_event(v->image, Recording::AliasEvent::Init, "ClearRenderTargetView",
                            {bm, mc, bl, lc, uint32_t(x0), uint32_t(y0), uint32_t(x1), uint32_t(y1)});
        }
    }
    const VkClearValue value = make_rtv_clear_value(v->key.format, c->color);
    clear_discarded_attachment(v, VK_IMAGE_ASPECT_COLOR_BIT);
    if (full_clear) {
        end_rendering();
        if (!pending_handoff_images_.empty()) {
            flush_pending_clears();
            flush_barrier(ConsumerInfo{.domains = kDomClear | kDomAttachment});
        }
        for (uint32_t i = 0; i < pending_clear_count_; ++i) {
            if (pending_clears_[i].view == v && !pending_clears_[i].is_dsv) {
                pending_clears_[i].value = value;
                return;
            }
            if (pending_clears_[i].view->image == v->image) {
                flush_pending_clears();
                break;
            }
        }
        if (pending_clear_count_ == 9)
            flush_pending_clears();
        pending_clears_[pending_clear_count_++] = {v, value, false, false, false};
        return;
    }
    // Partial-rect clear: flush any deferred clear touching this image first, settle owed attachment/clear
    // dependencies, then clear in-place if this view is an active attachment of an already-open rendering instance.
    for (uint32_t i = 0; i < pending_clear_count_; ++i)
        if (pending_clears_[i].view->image == v->image) {
            flush_pending_clears();
            break;
        }
    if (!pending_handoff_images_.empty()) {
        end_rendering();
        flush_pending_clears();
        flush_barrier(ConsumerInfo{.domains = kDomClear | kDomAttachment});
    }
    ensure_cb_open();
    settle_owed_dependency(ConsumerInfo{.domains = kDomClear | kDomAttachment});
    const VkExtent2D ext = rtv_ext;
    if (rendering_ && !st_.targets_changed && active_ext_.width == ext.width && active_ext_.height == ext.height &&
        active_layers_ == v->key.layer_count) {
        for (uint32_t i = 0; i < active_rtv_count_; ++i)
            if (active_rtvs_[i] == v) {
                const VkClearAttachment ca{VK_IMAGE_ASPECT_COLOR_BIT, i, value};
                record_cmd(emit_clear_rects, ca, rects, c->num_rects, ext, v->key.layer_count);
                unbarriered_prods_ |= kProdColorAtt;
                return;
            }
    }
    end_rendering();
    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = ctx_.ensure_image_view(v);
    att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.clearValue = value;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = v->key.layer_count;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;
    order_attachments(&v->image, 1);
    record_cmd(vkCmdBeginRendering, &ri);
    const VkClearAttachment ca{VK_IMAGE_ASPECT_COLOR_BIT, 0, value};
    record_cmd(emit_clear_rects, ca, rects, c->num_rects, ext, v->key.layer_count);
    record_cmd(vkCmdEndRendering);
    record_stored(v->image, false);
    unbarriered_prods_ |= kProdColorAtt;
}

void Translator::clear_dsv(const CmdClearDsv* c) {
    ImageView* v = view_of(c->dsv, DescriptorKind::Dsv, "ClearDepthStencilView");
    use_image(v->image, /*volatile_uav_ref=*/false, /*is_write=*/true);
    if (rec_->p3_dsv_clears.size() < 32) // gate 79
        rec_->p3_dsv_clears.push_back(
            {reinterpret_cast<uint64_t>(v->image->image),
             {uint8_t(c->clear_flags), uint8_t(c->stencil & 0xFFu), uint16_t(c->num_rects), c->depth,
              uint16_t(v->key.base_mip), uint16_t(v->key.mip_count), uint16_t(v->key.base_layer),
              uint16_t(v->key.layer_count)}});
    else
        Recording::p3_note(rec_->p3_ds_written, reinterpret_cast<uint64_t>(v->image->image)); // too many: a write
    const bool depth = (c->clear_flags & 1u) && (v->image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT);
    const bool stencil = (c->clear_flags & 2u) && (v->image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT);
    if (!depth && !stencil)
        return;
    if (__builtin_expect(pending_twin_count_ != 0, 0))
        flush_pending_twins_for_image(v->image);
    trigger_intralist_pool_handoff(v->image, kDomClear | kDomAttachment);
    const VkExtent2D dsv_ext = view_extent(v);
    const D3D12Rect* rects = c->num_rects ? c->rects : nullptr;
    const bool full_clear = is_full_clear_rects(rects, c->num_rects, dsv_ext);
    const uint8_t clr_aspects =
        uint8_t((depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u));
    clear_discarded_attachment(v, clr_aspects);
    if (depth)
        invalidate_twin_depth_seed(v->image);
    const uint16_t bm = uint16_t(v->key.base_mip), mc = uint16_t(v->key.mip_count);
    const uint16_t bl = uint16_t(v->key.base_layer), lc = uint16_t(v->key.layer_count);
    if (full_clear) {
        alias_event(v->image, Recording::AliasEvent::Init, "ClearDepthStencilView",
                    {bm, mc, bl, lc, 0, 0, 0, 0, clr_aspects});
    } else {
        for (uint32_t i = 0; i < c->num_rects; ++i) {
            const int32_t x0 = std::clamp(rects[i].left, 0, int32_t(dsv_ext.width));
            const int32_t y0 = std::clamp(rects[i].top, 0, int32_t(dsv_ext.height));
            const int32_t x1 = std::clamp(rects[i].right, 0, int32_t(dsv_ext.width));
            const int32_t y1 = std::clamp(rects[i].bottom, 0, int32_t(dsv_ext.height));
            if (x0 < x1 && y0 < y1)
                alias_event(v->image, Recording::AliasEvent::Init, "ClearDepthStencilView",
                            {bm, mc, bl, lc, uint32_t(x0), uint32_t(y0), uint32_t(x1), uint32_t(y1), clr_aspects});
        }
    }
    VkClearValue value{};
    value.depthStencil = {c->depth, c->stencil & 0xFFu};
    if (full_clear) {
        end_rendering();
        if (!pending_handoff_images_.empty()) {
            flush_pending_clears();
            flush_barrier(ConsumerInfo{.domains = kDomClear | kDomAttachment});
        }
        for (uint32_t i = 0; i < pending_clear_count_; ++i) {
            if (pending_clears_[i].view == v && pending_clears_[i].is_dsv) {
                if (depth) {
                    pending_clears_[i].clear_depth = true;
                    pending_clears_[i].value.depthStencil.depth = value.depthStencil.depth;
                }
                if (stencil) {
                    pending_clears_[i].clear_stencil = true;
                    pending_clears_[i].value.depthStencil.stencil = value.depthStencil.stencil;
                }
                return;
            }
            if (pending_clears_[i].view->image == v->image) {
                flush_pending_clears();
                break;
            }
        }
        if (pending_clear_count_ == 9)
            flush_pending_clears();
        pending_clears_[pending_clear_count_++] = {v, value, true, depth, stencil};
        return;
    }
    for (uint32_t i = 0; i < pending_clear_count_; ++i)
        if (pending_clears_[i].view->image == v->image) {
            flush_pending_clears();
            break;
        }
    if (!pending_handoff_images_.empty()) {
        end_rendering();
        flush_pending_clears();
        flush_barrier(ConsumerInfo{.domains = kDomClear | kDomAttachment});
    }
    ensure_cb_open();
    settle_owed_dependency(ConsumerInfo{.domains = kDomClear | kDomAttachment});
    const VkExtent2D ext = dsv_ext;
    const VkClearAttachment ca{
        VkImageAspectFlags((depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)), 0,
        value};
    if (rendering_ && !st_.targets_changed && active_dsv_ == v &&
        (!depth || !(active_dsv_flags_ & kDsvFlagReadOnlyDepth)) &&
        (!stencil || !(active_dsv_flags_ & kDsvFlagReadOnlyStencil)) && active_ext_.width == ext.width &&
        active_ext_.height == ext.height && active_layers_ == v->key.layer_count) {
        record_cmd(emit_clear_rects, ca, rects, c->num_rects, ext, v->key.layer_count);
        unbarriered_prods_ |= kProdDepthAtt;
        if (__builtin_expect(RuntimeInvariants::enabled(), 0))
            inv_seg_meta_.wrote_depth = true;
        return;
    }
    end_rendering();
    VkRenderingAttachmentInfo d{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    d.imageView = ctx_.ensure_image_view(v);
    d.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    d.clearValue = value;
    d.loadOp = depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_NONE;
    VkRenderingAttachmentInfo s = d;
    s.loadOp = stencil ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_NONE;
    d.storeOp = depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
    s.storeOp = stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = v->key.layer_count;
    if (v->image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
        ri.pDepthAttachment = &d;
    if (v->image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
        ri.pStencilAttachment = &s;
    order_attachments(&v->image, 1);
    record_cmd(vkCmdBeginRendering, &ri);
    record_cmd(emit_clear_rects, ca, rects, c->num_rects, ext, v->key.layer_count);
    record_cmd(vkCmdEndRendering);
    record_stored(v->image, false);
    unbarriered_prods_ |= kProdDepthAtt;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_depth = true;
}

// An image held in another format than the console's (the D16S8 stand-in, D24S8; a render target the card cannot
// render to in its own format, VkDeviceContext::render_format): its bytes are not the console's, so a raw copy of them
// would need a conversion that is not built.
bool held_in_standin(const Image* img) {
    return !vk_format_holds_dxgi_bytes(img->format, img->dxgi_format);
}

void Translator::copy_buffer_image(const CmdCopyBufferImage* c, bool to_image) {
    Image* img = c->image;
    use_image(img, /*volatile_uav_ref=*/false, /*is_write=*/to_image);
    const uint8_t copy_asp = uint8_t(c->aspect ? c->aspect : img->aspects);
    if (to_image) {
        trigger_intralist_pool_handoff(img);
        if (copy_asp & VK_IMAGE_ASPECT_DEPTH_BIT)
            invalidate_twin_depth_seed(img);
        if (!pending_handoff_images_.empty())
            flush_barrier(ConsumerInfo{.domains = kDomTransfer});
        clear_discarded_attachment(img, c->mip, 1u, c->layer, 1u, copy_asp);
    } else {
        (void)note_intralist_pool_handoff(img);
    }
    const Image::AliasRegion copy_reg{
        uint16_t(c->mip),      1,       uint16_t(c->layer), 1, uint32_t(c->x), uint32_t(c->y), uint32_t(c->x + c->w),
        uint32_t(c->y + c->h), copy_asp};
    const bool full_z = c->z == 0 && c->d >= std::max(1u, img->depth >> c->mip);
    alias_event(img,
                to_image ? (full_z ? Recording::AliasEvent::Init : Recording::AliasEvent::Write)
                         : Recording::AliasEvent::Read,
                to_image ? "a copy from a buffer into" : "a copy to a buffer out of", copy_reg);
    if (held_in_standin(img) && !(img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
        stop_close(to_image
                       ? "a raw copy into a render target of DXGI format %llu held in VkFormat %llu on this card: "
                         "the conversion is not built"
                       : "a raw copy out of a render target of DXGI format %llu held in VkFormat %llu on this card: "
                         "the conversion is not built",
                   img->dxgi_format, uint64_t(img->format));
    if (held_in_standin(img) && ((c->aspect ? c->aspect : img->aspects) & VK_IMAGE_ASPECT_DEPTH_BIT))
        stop_close(to_image
                       ? "a raw copy into the depth plane of a D16_UNORM_S8_UINT image held as D24_UNORM_S8_UINT on "
                         "this card: the 24/16-bit conversion is not built (format %llu)"
                       : "a raw copy out of the depth plane of a D16_UNORM_S8_UINT image held as D24_UNORM_S8_UINT "
                         "on this card: the 24/16-bit conversion is not built (format %llu)",
                   img->dxgi_format);
    if (!to_image)
        check_fresh(img, "copy source");
    if (img->streamed_managed && ctx_.streamed_textures()) {
        textures::StreamedCopyOp op{};
        op.dir =
            to_image ? textures::StreamedCopyOp::Dir::CpuToStreamed : textures::StreamedCopyOp::Dir::StreamedToOther;
        op.dst_texture_ptr = to_image ? img->streamed_texture_ptr : 0u;
        op.src_texture_ptr = to_image ? 0u : img->streamed_texture_ptr;
        op.dst_img = to_image ? img : nullptr;
        op.src_img = to_image ? nullptr : img;
        op.whole_resource = false;
        op.is_boxed = (c->aux & kCopyAuxBoxed) != 0;
        op.dst_shrunk_desc = to_image && ((c->aux & kCopyAuxDstShrunkDesc) != 0);
        op.src_shrunk_desc = !to_image && ((c->aux & kCopyAuxDstShrunkDesc) != 0);
        op.dst_mip = to_image ? c->mip : 0u;
        op.dst_layer = to_image ? c->layer : 0u;
        op.src_mip = to_image ? 0u : c->mip;
        op.src_layer = to_image ? 0u : c->layer;
        if (!to_image)
            op.src_local_written_mask = local_streamed_written_mask(img, op.src_layer, false);
        auto res = ctx_.streamed_textures()->on_translate_copy(op);
        if (to_image)
            rec_->streamed_written_images.push_back(img);
        if (to_image && res.written_full_mip_mask != 0)
            record_local_streamed_write(img, res.written_full_mip_mask, res.written_first_layer,
                                        res.written_layer_count);
        if (res.wait_semaphore != VK_NULL_HANDLE && res.wait_value > 0)
            rec_->extra_sem_waits.emplace_back(res.wait_semaphore, res.wait_value);
        if (res.on_complete)
            rec_->on_complete.push_back(std::move(res.on_complete));
    }
    uint32_t block = 1;
    const uint32_t bpb = dxgi_format_bytes_per_block(c->buffer_format ? c->buffer_format : img->dxgi_format, &block);
    if (bpb == 0 || c->buffer_row_pitch % bpb)
        stop_close("texture copy: row pitch %llu is not a whole number of %llu-byte blocks", c->buffer_row_pitch, bpb);
    const uint64_t rows = (uint64_t(c->buffer_height) + block - 1) / block;
    const uint64_t bytes = uint64_t(c->buffer_row_pitch) * rows * std::max(1u, c->buffer_depth);
    const memory::GpuSpan span = resolve(c->buffer_address, bytes, /*for_read=*/to_image);
    const CopyTouch touched[2] = {buffer_touch(span, bytes, !to_image, c->buffer_address), image_touch(img, to_image)};
    order_copy(touched, 2);
    VkBufferImageCopy2 r{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
    r.bufferOffset = span.offset;
    r.bufferRowLength = (c->buffer_row_pitch / bpb) * block;
    r.bufferImageHeight = uint32_t(rows * block);
    r.imageSubresource = {c->aspect ? c->aspect : img->aspects, c->mip, c->layer, 1};
    r.imageOffset = {c->x, c->y, c->z};
    r.imageExtent = {c->w, c->h, c->d};
    const uint32_t span_q = profile_span_begin();
    if (to_image) {
        VkCopyBufferToImageInfo2 i{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
        i.srcBuffer = span.buffer;
        i.dstImage = img->image;
        i.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        i.regionCount = 1;
        i.pRegions = &r;
        record_cmd(vkCmdCopyBufferToImage2, &i);
    } else {
        note_same_cl_guest_write(c->buffer_address, bytes);
        note_pool_buffer_write_if_checking(c->buffer_address, "CopyImgToBuf");
        check_frame_suffix_gpu_write_if_checking(c->buffer_address, bytes, "CopyImageToBuffer");
        VkCopyImageToBufferInfo2 i{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        i.srcImage = img->image;
        i.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        i.dstBuffer = span.buffer;
        i.regionCount = 1;
        i.pRegions = &r;
        record_cmd(vkCmdCopyImageToBuffer2, &i);
        host_write_follows();
    }
    profile_span_end(span_q, Recording::kProfileCopy, bytes);
    unbarriered_prods_ |= kProdTransfer;
}

void Translator::copy_image(const CmdCopyImage* c) {
    use_image(c->dst, /*volatile_uav_ref=*/false, /*is_write=*/true);
    use_image(c->src);
    (void)note_intralist_pool_handoff(c->src);
    trigger_intralist_pool_handoff(c->dst);
    const bool whole_dst_depth =
        (c->aux & kCopyAuxWholeResource) != 0
            ? ((c->dst->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0)
            : ((((c->aspects >> 16) ? (c->aspects >> 16) : c->dst->aspects) & VK_IMAGE_ASPECT_DEPTH_BIT) != 0);
    if (whole_dst_depth)
        invalidate_twin_depth_seed(c->dst);
    if (!pending_handoff_images_.empty())
        flush_barrier(ConsumerInfo{.domains = kDomTransfer});
    const bool whole = (c->aux & kCopyAuxWholeResource) != 0;
    if (whole) {
        clear_discarded_attachment(c->dst);
        alias_event(c->src, Recording::AliasEvent::Read, "a copy out of");
        alias_event(c->dst, Recording::AliasEvent::Init, "a copy into");
    } else {
        const uint8_t sa = uint8_t((c->aspects & 0xFFFFu) ? (c->aspects & 0xFFFFu) : c->src->aspects);
        const uint8_t da = uint8_t((c->aspects >> 16) ? (c->aspects >> 16) : c->dst->aspects);
        clear_discarded_attachment(c->dst, c->dst_mip, 1u, c->dst_layer, 1u, da);
        const bool dst_full_z = c->dz == 0 && c->d >= std::max(1u, c->dst->depth >> c->dst_mip);
        alias_event(c->src, Recording::AliasEvent::Read, "a copy out of",
                    {uint16_t(c->src_mip), 1, uint16_t(c->src_layer), 1, uint32_t(c->sx), uint32_t(c->sy),
                     uint32_t(c->sx + c->w), uint32_t(c->sy + c->h), sa});
        alias_event(c->dst, dst_full_z ? Recording::AliasEvent::Init : Recording::AliasEvent::Write, "a copy into",
                    {uint16_t(c->dst_mip), 1, uint16_t(c->dst_layer), 1, uint32_t(c->dx), uint32_t(c->dy),
                     uint32_t(c->dx + c->w), uint32_t(c->dy + c->h), da});
    }
    if ((held_in_standin(c->src) || held_in_standin(c->dst)) && c->src->format != c->dst->format)
        stop_close("a copy between an image held in another format than the console's on this card (D16S8 as D24S8, "
                   "or a render target, VkDeviceContext::render_format) and one of another format (DXGI %llu to %llu): "
                   "the conversion is not built",
                   c->src->dxgi_format, c->dst->dxgi_format);
    check_fresh(c->src, "copy source");
    uint32_t whole_mip_mask = ~0u;
    if ((c->dst->streamed_managed || c->src->streamed_managed) && ctx_.streamed_textures()) {
        textures::StreamedCopyOp op{};
        if (c->dst->streamed_managed && c->src->streamed_managed)
            op.dir = textures::StreamedCopyOp::Dir::StreamedToStreamed;
        else if (c->dst->streamed_managed)
            op.dir = textures::StreamedCopyOp::Dir::OtherToStreamed;
        else
            op.dir = textures::StreamedCopyOp::Dir::StreamedToOther;
        op.dst_texture_ptr = c->dst->streamed_managed ? c->dst->streamed_texture_ptr : 0u;
        op.src_texture_ptr = c->src->streamed_managed ? c->src->streamed_texture_ptr : 0u;
        op.dst_img = c->dst->streamed_managed ? c->dst : nullptr;
        op.src_img = c->src->streamed_managed ? c->src : nullptr;
        op.whole_resource = whole;
        op.is_boxed = !whole && ((c->aux & kCopyAuxBoxed) != 0);
        op.dst_shrunk_desc = (c->aux & kCopyAuxDstShrunkDesc) != 0;
        op.src_shrunk_desc = (c->aux & kCopyAuxSrcShrunkDesc) != 0;
        op.dst_mip = c->dst_mip;
        op.dst_layer = c->dst_layer;
        op.src_mip = c->src_mip;
        op.src_layer = c->src_layer;
        if (op.src_img) {
            op.src_local_written_mask = local_streamed_written_mask(op.src_img, op.src_layer, whole);
            if (whole && op.src_img->layers > 1)
                fill_local_streamed_slice_masks(op.src_img, op.src_local_slice_written_mask);
        }
        auto res = ctx_.streamed_textures()->on_translate_copy(op);
        if (op.dst_img)
            rec_->streamed_written_images.push_back(op.dst_img);
        if (op.dst_img && res.written_full_mip_mask != 0)
            record_local_streamed_write(op.dst_img, res.written_full_mip_mask, res.written_first_layer,
                                        res.written_layer_count);
        if (res.wait_semaphore != VK_NULL_HANDLE && res.wait_value > 0)
            rec_->extra_sem_waits.emplace_back(res.wait_semaphore, res.wait_value);
        if (res.on_complete)
            rec_->on_complete.push_back(std::move(res.on_complete));
        if (whole)
            whole_mip_mask = res.effective_mip_mask;
    }
    std::vector<VkImageCopy2> regions;
    if (whole) { // CopyResource: every subresource (filtered to resident mips for streamed images)
        const uint32_t mips = std::min(c->src->mips, c->dst->mips);
        for (uint32_t m = 0; m < mips; ++m) {
            if (m < 32u && (whole_mip_mask & (1u << m)) == 0)
                continue;
            VkImageCopy2 r{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            r.srcSubresource = {c->src->aspects, m, 0, std::min(c->src->layers, c->dst->layers)};
            r.dstSubresource = {c->dst->aspects, m, 0, r.srcSubresource.layerCount};
            r.extent = {std::max(1u, c->src->width >> m), std::max(1u, c->src->height >> m),
                        std::max(1u, c->src->depth >> m)};
            regions.push_back(r);
        }
        if (regions.empty())
            return;
    } else {
        VkImageCopy2 r{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
        // The planes the record names; 0 only from older records: every aspect.
        const VkImageAspectFlags sa = (c->aspects & 0xFFFF) ? (c->aspects & 0xFFFF) : c->src->aspects;
        const VkImageAspectFlags da = (c->aspects >> 16) ? (c->aspects >> 16) : c->dst->aspects;
        r.srcSubresource = {sa, c->src_mip, c->src_layer, 1};
        r.srcOffset = {c->sx, c->sy, c->sz};
        r.dstSubresource = {da, c->dst_mip, c->dst_layer, 1};
        r.dstOffset = {c->dx, c->dy, c->dz};
        r.extent = {c->w, c->h, c->d};
        regions.push_back(r);
    }
    if (c->src->samples > 1 && c->dst->samples == 1)
        stop_close("multisampled -> single-sampled copy (a resolve) is not translated yet");
    const CopyTouch touched[2] = {image_touch(c->src, false), image_touch(c->dst, true)};
    order_copy(touched, 2);
    // Two depth formats are never size-compatible in Vulkan, so an image copy between them is undefined
    // (VUID-VkCopyImageInfo2-srcImage-01548; formats.adoc, Size Compatibility): D3D's copy of a D32_FLOAT_S8X24 depth
    // plane to D32_FLOAT goes through a buffer instead, both depth aspects four bytes a texel of the same float.
    if (c->src->format != c->dst->format && (c->src->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
        (c->dst->aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        copy_depth_through_buffer(c, regions);
        unbarriered_prods_ |= kProdTransfer;
        return;
    }
    VkCopyImageInfo2 i{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
    i.srcImage = c->src->image;
    i.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    i.dstImage = c->dst->image;
    i.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    i.regionCount = uint32_t(regions.size());
    i.pRegions = regions.data();
    const uint32_t span_q = profile_span_begin();
    record_cmd(vkCmdCopyImage2, &i);
    uint64_t texels = 0;
    for (const VkImageCopy2& r : regions)
        texels += uint64_t(r.extent.width) * r.extent.height * r.extent.depth;
    profile_span_end(span_q, Recording::kProfileCopy, texels);
    unbarriered_prods_ |= kProdTransfer;
}

void Translator::copy_depth_through_buffer(const CmdCopyImage* c, const std::vector<VkImageCopy2>& regions) {
    auto float32 = [](VkFormat f) { return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT; };
    if (!float32(c->src->format) || !float32(c->dst->format))
        stop_close("a copy between the depth images of DXGI %llu and %llu: only the 32-bit float depth planes share a "
                   "texel; the conversion is not built",
                   c->src->dxgi_format, c->dst->dxgi_format);
    for (const VkImageCopy2& r : regions) {
        if (r.srcSubresource.aspectMask != VK_IMAGE_ASPECT_DEPTH_BIT ||
            r.dstSubresource.aspectMask != VK_IMAGE_ASPECT_DEPTH_BIT)
            stop_close("a copy between the depth images of DXGI %llu and %llu that takes the stencil plane (aspects "
                       "0x%llx, source low, destination high)",
                       c->src->dxgi_format, c->dst->dxgi_format,
                       uint64_t(r.srcSubresource.aspectMask) | uint64_t(r.dstSubresource.aspectMask) << 16);
    }

    // Fast path on graphics queues: a single-pass fullscreen depth-copy draw reads D32 via TMU and writes D32 via
    // Z-ROP (~25 us at 2560x1440 on RTX 5080 vs ~228 us through a DEVICE_LOCAL linear buffer and ~520 us through
    // SysRAM), keeps Z-compression intact, leaves any stencil plane untouched (LOAD_OP_NONE / STORE_OP_NONE),
    // supports multi-layer and matching MSAA sample counts, and uses 0 bytes of scratch VRAM.
    bool can_draw_depth = !compute_family_ && active_queries_ == 0 && c->src->type == VK_IMAGE_TYPE_2D &&
                          c->dst->type == VK_IMAGE_TYPE_2D && c->src->samples == c->dst->samples &&
                          c->src->samples >= 1 && (c->src->usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
                          (c->dst->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) && !regions.empty();
    uint64_t total_texels = 0;
    for (const VkImageCopy2& r : regions) {
        total_texels += uint64_t(r.extent.width) * r.extent.height * r.extent.depth * r.srcSubresource.layerCount;
        if (r.extent.depth != 1 || r.srcSubresource.layerCount == 0 ||
            r.srcSubresource.layerCount != r.dstSubresource.layerCount)
            can_draw_depth = false;
    }
    if (total_texels == 0)
        return;

    if (can_draw_depth) {
        end_rendering();
        settle_owed_dependency(ConsumerInfo{.domains = kDomGfxShader | kDomAttachment});
        const uint32_t span_q = profile_span_begin();
        // Pre-barrier: make any prior writes (including COPY / DEPTH_WRITE / COMPUTE) visible to the fragment-shader
        // depth read on src and the depth/stencil attachment pass on dst.
        VkImageMemoryBarrier2 pre[2]{};
        pre[0].sType = pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre[0].srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre[0].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                               VK_ACCESS_2_SHADER_WRITE_BIT;
        pre[0].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        pre[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        pre[0].oldLayout = pre[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        pre[0].srcQueueFamilyIndex = pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[0].image = c->src->image;
        pre[0].subresourceRange = {c->src->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};

        pre[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre[1].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                               VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                               VK_ACCESS_2_SHADER_WRITE_BIT;
        pre[1].dstStageMask =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        pre[1].dstAccessMask =
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        pre[1].oldLayout = pre[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        pre[1].srcQueueFamilyIndex = pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[1].image = c->dst->image;
        pre[1].subresourceRange = {c->dst->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        pre_dep.imageMemoryBarrierCount = 2;
        pre_dep.pImageMemoryBarriers = pre;
        record_cmd(vkCmdPipelineBarrier2, &pre_dep);

        if (!heaps_bound_)
            bind_descriptor_heaps();
        const VkPipeline pipe =
            ctx_.depth_copy_pipeline(c->dst->format, static_cast<VkSampleCountFlagBits>(c->dst->samples));
        for (size_t k = 0; k < regions.size(); ++k) {
            const VkImageCopy2& r = regions[k];
            if (r.extent.width == 0 || r.extent.height == 0)
                continue;
            if (k > 0) {
                VkImageMemoryBarrier2 mid{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                mid.srcStageMask =
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                mid.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                mid.dstStageMask =
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                mid.dstAccessMask =
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                mid.oldLayout = mid.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                mid.srcQueueFamilyIndex = mid.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                mid.image = c->dst->image;
                mid.subresourceRange = {c->dst->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
                VkDependencyInfo mid_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                mid_dep.imageMemoryBarrierCount = 1;
                mid_dep.pImageMemoryBarriers = &mid;
                record_cmd(vkCmdPipelineBarrier2, &mid_dep);
            }
            const uint32_t dst_w = std::max(1u, c->dst->width >> r.dstSubresource.mipLevel);
            const uint32_t dst_h = std::max(1u, c->dst->height >> r.dstSubresource.mipLevel);
            const bool full_rect =
                r.dstOffset.x == 0 && r.dstOffset.y == 0 && r.extent.width == dst_w && r.extent.height == dst_h;
            for (uint32_t layer = 0; layer < r.srcSubresource.layerCount; ++layer) {
                ViewKey sk{};
                sk.type = VK_IMAGE_VIEW_TYPE_2D;
                sk.format = c->src->format;
                sk.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                sk.base_mip = r.srcSubresource.mipLevel;
                sk.mip_count = 1;
                sk.base_layer = r.srcSubresource.baseArrayLayer + layer;
                sk.layer_count = 1;
                ViewKey dk{};
                dk.type = VK_IMAGE_VIEW_TYPE_2D;
                dk.format = c->dst->format;
                dk.aspect = c->dst->aspects;
                dk.base_mip = r.dstSubresource.mipLevel;
                dk.mip_count = 1;
                dk.base_layer = r.dstSubresource.baseArrayLayer + layer;
                dk.layer_count = 1;
                std::string why;
                ImageView* src_view = ctx_.get_view(c->src, sk, why);
                if (!src_view)
                    stop_loudly(("direct depth copy source view: " + why).c_str(), 0);
                ImageView* dst_view = ctx_.get_view(c->dst, dk, why);
                if (!dst_view)
                    stop_loudly(("direct depth copy target view: " + why).c_str(), 0);
                const uint32_t src_idx = ctx_.heap_index(src_view, false);
                VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                att.imageView = ctx_.ensure_image_view(dst_view);
                att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                att.loadOp = full_rect ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
                att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingAttachmentInfo stencil = att;
                stencil.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
                stencil.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                info.renderArea = {{r.dstOffset.x, r.dstOffset.y}, {r.extent.width, r.extent.height}};
                info.layerCount = 1;
                info.pDepthAttachment = &att;
                if (c->dst->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
                    info.pStencilAttachment = &stencil;
                record_cmd(vkCmdBeginRendering, &info);
                record_cmd(vkCmdBindPipeline, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                const VkViewport vp{float(r.dstOffset.x),
                                    float(r.dstOffset.y),
                                    float(r.extent.width),
                                    float(r.extent.height),
                                    0.0f,
                                    1.0f};
                record_cmd(vkCmdSetViewport, 0, 1, &vp);
                record_cmd(vkCmdSetScissor, 0, 1, &info.renderArea);
                struct DepthCopyPush {
                    uint32_t index;
                    int32_t dx;
                    int32_t dy;
                } pc{src_idx, r.srcOffset.x - r.dstOffset.x, r.srcOffset.y - r.dstOffset.y};
                push_data(0, &pc, sizeof pc);
                record_cmd(vkCmdDraw, 3, 1, 0, 0);
                record_cmd(vkCmdEndRendering);
            }
        }

        // Post-barrier: make the depth attachment write on dst visible and order the fragment-shader read on src so
        // downstream guest barriers (which expect a COPY producer/consumer) remain 100% SyncVal-clean.
        VkImageMemoryBarrier2 post[2]{};
        post[0].sType = post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        post[0].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        post[0].srcAccessMask = 0;
        post[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        post[0].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                VK_ACCESS_2_SHADER_WRITE_BIT;
        post[0].oldLayout = post[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        post[0].srcQueueFamilyIndex = post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post[0].image = c->src->image;
        post[0].subresourceRange = {c->src->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};

        post[1].srcStageMask =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        post[1].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        post[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        post[1].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                                VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                                VK_ACCESS_2_SHADER_WRITE_BIT;
        post[1].oldLayout = post[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        post[1].srcQueueFamilyIndex = post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post[1].image = c->dst->image;
        post[1].subresourceRange = {c->dst->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        post_dep.imageMemoryBarrierCount = 2;
        post_dep.pImageMemoryBarriers = post;
        record_cmd(vkCmdPipelineBarrier2, &post_dep);

        forget_bound_state();
        record_stored(c->dst, false);
        inv_seg_meta_.wrote_depth = true;
        ctx_.count_direct_depth_copy();
        profile_span_end(span_q, Recording::kProfileCopy, total_texels);
        return;
    }

    // Fallback (async compute queues, non-2D, multi-layer, or non-sampled/non-DSV images): copy through a pooled
    // DEVICE_LOCAL GDDR scratch buffer (0 bytes PCIe traffic).
    std::vector<VkBufferImageCopy2> out(regions.size()), in(regions.size());
    uint64_t total = 0;
    for (size_t k = 0; k < regions.size(); ++k) {
        const VkImageCopy2& r = regions[k];
        out[k] = {VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        out[k].bufferOffset = total;
        out[k].imageSubresource = r.srcSubresource;
        out[k].imageOffset = r.srcOffset;
        out[k].imageExtent = r.extent;
        in[k] = out[k];
        in[k].imageSubresource = r.dstSubresource;
        in[k].imageOffset = r.dstOffset;
        total += uint64_t(r.extent.width) * r.extent.height * r.extent.depth * r.srcSubresource.layerCount * 4;
    }
    if (total == 0)
        return;
    uint64_t base = 0;
    const VkBuffer buf = ctx_.recording_transfer_buffer(*rec_, total, base);
    for (size_t k = 0; k < regions.size(); ++k)
        out[k].bufferOffset += base, in[k].bufferOffset += base;
    const uint32_t span_q = profile_span_begin();
    VkCopyImageToBufferInfo2 to{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
    to.srcImage = c->src->image;
    to.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    to.dstBuffer = buf;
    to.regionCount = uint32_t(out.size());
    to.pRegions = out.data();
    record_cmd(vkCmdCopyImageToBuffer2, &to);
    VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    bb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    bb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    bb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = buf;
    bb.offset = base;
    bb.size = total;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bb;
    record_cmd(vkCmdPipelineBarrier2, &dep);
    VkCopyBufferToImageInfo2 from{VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2};
    from.srcBuffer = buf;
    from.dstImage = c->dst->image;
    from.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    from.regionCount = uint32_t(in.size());
    from.pRegions = in.data();
    record_cmd(vkCmdCopyBufferToImage2, &from);
    profile_span_end(span_q, Recording::kProfileCopy, total / 4);
}

void Translator::write_dword(const CmdWriteDword* c) {
    // Slots 71 and 72 flag 0: a dword (R8D at 0x144ed4695 / 0x142482b1b) written after the preceding work.
    if (c->address & 3u)
        stop_close("list slot %llu writes a dword at unaligned address 0x%llx", c->slot, c->address);
    if (ctx_.is_host_marker_cell(c->address)) {
        // Positively identified CPU-only breadcrumb marker (`gfx_gpu_marker_frames` 0x1475df268, 0xd8 bytes, never
        // GPU-consumed): store on gfx_completion at GPU retirement before fences publish without GPU-importing the
        // uncached block. Any other buffer keeps the GPU-ordered write path so later GPU consumers never see stale
        // data.
        rec_->segments[seg_idx_].host_dword_writes.push_back({c->address, c->value});
        return;
    }
    ctx_.note_slot71_fallback_dword_write();
    if (__builtin_expect(ctx_.has_marker_frames_registration(), 0)) {
        DIAG(gpu_sync_fallback, "op=slot71_write_dword va=0x%" PRIx64 " val=0x%x slot=%u", c->address, c->value,
             c->slot);
        if (ctx_.checking_mode()) {
            stop_close("unregistered slot 71 marker write at 0x%llx (val=0x%llx) while marker frames are registered",
                       c->address, uint64_t(c->value));
        }
    }
    // Standalone non-sync WriteBufferImmediate path (only when marker frames are unregistered): strictly requires an
    // already-owned GPU buffer in AddressDirectory (never hijacks Row::CpuHeap guest RAM; stops loudly on unowned).
    check_frame_suffix_gpu_write_if_checking(c->address, 4, "WriteDword");
    if (ctx_.gpu_memory().is_gpu_readonly_committed(c->address, 4))
        stop_close("list slot %llu writes a dword into committed GPU-RO memory at 0x%llx", c->slot, c->address);
    ensure_cb_open();
    note_same_cl_guest_write(c->address, 4);
    if (pending_clear_count_)
        flush_pending_clears();
    const memory::GpuSpan dst = resolve(c->address, 4, /*for_read=*/false);
    seg_cb_content_ |= Recording::kSegCbMarker;
    if (auto fn = ctx_.cmd_write_buffer_marker()) {
        bool need_sync = copy_ran_since_barrier_ || written_marker_overflow_;
        for (uint32_t i = 0; !need_sync && i < written_marker_count_; ++i)
            if (written_markers_[i].buffer == dst.buffer && written_markers_[i].offset == dst.offset)
                need_sync = true;
        if (__builtin_expect(need_sync, 0)) {
            end_rendering();
            emit_dep(VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            copy_ran_since_barrier_ = false;
            written_marker_count_ = 0;
            written_marker_overflow_ = false;
        }
        record_cmd(fn, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dst.buffer, dst.offset, c->value);
        if (written_marker_count_ < 8)
            written_markers_[written_marker_count_++] = {dst.buffer, dst.offset};
        else
            written_marker_overflow_ = true;
        marker_written_ = true;
        unbarriered_prods_ |= kProdTransfer;
        if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
            inv_seg_meta_.wrote_storage = true;
            inv_record_write_cold(dst.device_address, 4, kProdTransfer);
        }
        host_write_follows();
        rec_->segments[seg_idx_].signals.push_back({c->address, c->value, -1});
        if (c->slot == 72)
            split_before_next_work_ = true;
        return;
    }
    end_rendering();
    emit_dep(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT,
             VK_ACCESS_2_TRANSFER_WRITE_BIT);
    record_cmd(vkCmdFillBuffer, dst.buffer, dst.offset, 4, c->value);
    VkPipelineStageFlags2 post_dst = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                     (compute_family_ ? 0ull : VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
    VkAccessFlags2 post_access =
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
        (compute_family_ ? 0ull : (VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT));
    emit_dep(VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, post_dst, post_access);
    unbarriered_prods_ |= kProdTransfer;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0))
        inv_seg_meta_.wrote_storage = true;
    host_write_follows();
    rec_->segments[seg_idx_].signals.push_back({c->address, c->value, -1});
    if (c->slot == 72)
        split_before_next_work_ = true;
}

void Translator::write_qword(const CmdWriteQword* c) {
    // Slot 72 flag 0 (Write64BitValueBottomOfPipeX):
    //   - On a registered gfxGpuSync cell (`gfx_gpu_sync_cells` 0x1475e6ef8): signal the cell's Vulkan timeline
    //     semaphore in vkQueueSubmit2 and store the value into plain game memory on gfx_completion at retirement
    //     (never GPU-importing or GPU-writing game memory).
    //   - On a mapped/host-heap GPU buffer: emit vkCmdUpdateBuffer (8 bytes) cleanly; stop loudly on committed GPU-RO.
    if (c->address & 7u)
        stop_close("list slot %llu writes a qword at unaligned address 0x%llx", c->slot, c->address);
    const int32_t cell_idx = ctx_.sync_cell_index(c->address);
    if (cell_idx >= 0) {
        if (c->mode != 0) {
            // Slot 72 flag 0 non-zero flush mode (e.g. 0x800 BOP cache flush): flush any deferred clears/twins first
            // so their producers enter tracking, then check the combined producer mask (unbarriered, deferred indirect,
            // AND owed to other consumer domains after a narrow guest barrier such as a transfer-only flush) before
            // splitting the segment so same-queue `in_batch` merges preserve explicit GPU memory visibility.
            if (pending_clear_count_)
                flush_pending_clears();
            flush_pending_twins(TwinFlush::kSyncPoint);
            uint8_t src_prods = unbarriered_prods_ | deferred_indirect_prods_;
            for (uint32_t d = 0; d < kNumDoms; ++d)
                src_prods |= owed_prods_[d];
            if (__builtin_expect(src_prods != 0, 0)) {
                end_rendering();
                ensure_cb_open();
                VkPipelineStageFlags2 ss = 0;
                VkAccessFlags2 sa = 0;
                producers_to_src(src_prods, compute_family_, ss, sa);
                VkPipelineStageFlags2 ds = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                VkAccessFlags2 da = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                if (!conservative_barriers_) {
                    consumer_to_dst(ConsumerInfo{.domains = kDomAll}, compute_family_, supports_native_rt_, ds, da);
                    if (supports_native_rt_) {
                        ds |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                        if (ctx_.supports_native_rt_maintenance1())
                            ds |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
                        da |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                    }
                }
                emit_dep(ss, sa, ds, da);
                retire_covered_aux_state(ss, sa, ds, da);
                dependency_is_full();
                ++stats_.barriers_emitted;
            }
        }
        const uint64_t cell_gen = ctx_.sync_cell_generation(uint32_t(cell_idx));
        rec_->segments[seg_idx_].signals.push_back({c->address, c->value, cell_idx, cell_gen});
        split_before_next_work_ = true;
        return;
    }
    ctx_.note_slot72_fallback_qword_write();
    if (__builtin_expect(ctx_.has_sync_cell_registration(), 0)) {
        DIAG(gpu_sync_fallback, "op=slot72_write_qword va=0x%" PRIx64 " val=%" PRIu64 " mode=0x%x", c->address,
             c->value, c->mode);
        if (ctx_.checking_mode()) {
            stop_close("unregistered slot 72 sync cell write at 0x%llx (val=%llu) while sync cells are registered",
                       c->address, c->value);
        }
    }
    // Standalone non-sync 64-bit write path (only when sync cells are unregistered): strictly requires an
    // already-owned GPU buffer in AddressDirectory (never hijacks Row::CpuHeap guest RAM; stops loudly on unowned).
    check_frame_suffix_gpu_write_if_checking(c->address, 8, "WriteQword");
    if (ctx_.gpu_memory().is_gpu_readonly_committed(c->address, 8))
        stop_close("list slot %llu writes a qword into committed GPU-RO memory at 0x%llx", c->slot, c->address);
    ensure_cb_open();
    note_same_cl_guest_write(c->address, 8);
    if (pending_clear_count_)
        flush_pending_clears();
    end_rendering();
    const memory::GpuSpan dst = resolve(c->address, 8, /*for_read=*/false);
    seg_cb_content_ |= Recording::kSegCbMarker;
    emit_dep(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
             VK_ACCESS_2_TRANSFER_WRITE_BIT);
    marker_written_ = false;
    written_marker_count_ = 0;
    written_marker_overflow_ = false;
    record_cmd(vkCmdUpdateBuffer, dst.buffer, dst.offset, 8, &c->value);
    if (conservative_barriers_) {
        emit_full_dep();
    } else if (!tight_indirect_barriers_) {
        VkPipelineStageFlags2 post_dst = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                         (compute_family_ ? 0ull : VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
        VkAccessFlags2 post_access =
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
            (compute_family_ ? 0ull : (VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT));
        emit_dep(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, post_dst, post_access);
    }
    copy_ran_since_barrier_ = true;
    unbarriered_prods_ |= kProdTransfer;
    if (__builtin_expect(RuntimeInvariants::enabled(), 0)) {
        inv_seg_meta_.wrote_storage = true;
        inv_record_write_cold(dst.device_address, 8, kProdTransfer);
    }
    host_write_follows();
    rec_->segments[seg_idx_].signals.push_back({c->address, c->value, -1});
    split_before_next_work_ = true;
}

void Translator::write_timestamp(const CmdWriteTimestamp* c) {
    // Slot 72 flag 1 (64-bit GPU timestamp into gfx_frame_timestamp_query_ring 0x14a943a18 / host pointer):
    // record vkCmdWriteTimestamp2 into the recording's host VkQueryPool (valid inside dynamic rendering) and have
    // gfx_completion read the query results and store them into c->address at retirement BEFORE fences publish —
    // timestamp storage is NEVER GPU-visible and NEVER GPU-imported.
    const uint32_t q = rec_->timestamps_used++;
    const uint32_t pool_idx = q / Recording::kTimestampsPerPool;
    if (pool_idx == rec_->timestamp_pools.size()) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = Recording::kTimestampsPerPool;
        VkQueryPool qp = VK_NULL_HANDLE;
        if (vkCreateQueryPool(ctx_.device(), &qci, nullptr, &qp) != VK_SUCCESS)
            stop_close("timestamp query pool creation failed");
        rec_->timestamp_pools.push_back(qp);
    }
    VkQueryPool pool = rec_->timestamp_pools[pool_idx];
    const uint32_t index = q % Recording::kTimestampsPerPool;
    if (q >= ts_reset_end_) {
        // Past what the recording reset up front (its first Close, or more timestamps than the last one): outside
        // rendering, reset just this query inline; inside dynamic rendering, hoist the reset to the segment's
        // pre-segment query-reset CB so WriteTimestamp never breaks an active render pass.
        if (rendering_) {
            queue_seg_query_reset(pool, index);
            ts_reset_end_ = q + 1u;
            ++stats_.timestamp_queries_reset;
        } else {
            record_cmd(vkCmdResetQueryPool, pool, index, 1u);
            ts_reset_end_ = q + 1u;
            ++stats_.timestamp_queries_reset;
        }
    }
    rec_->per_use_queries = true;
    record_cmd(vkCmdWriteTimestamp2, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, index);
    rec_->segments[seg_idx_].timestamp_writes.push_back({pool, index, c->address});
}

DrawTopology Translator::check_topology(const CmdDraw* c) {
    const DrawTopology t = draw_topology(st_.topology);
    if (!t.ok)
        stop_close("draw (list slot %llu) with list topology %llu, which no list can draw", c->slot, st_.topology);
    const uint32_t type = info_.topology_type;
    if (type && type != t.type)
        stop_close("draw with list topology 0x%llx under a pipeline of topology type 0x%llx", st_.topology, type);
    return t;
}

} // namespace host::gfx::xlat_detail
