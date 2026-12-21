#include "gfx/frame_capture.h"
#include "gfx/frame_capture_internal.h"

#include "gfx/desc/pipeline_desc.h"
#include "gfx/native_binding_abi.h"
#include "gfx/root_binding.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vulkan/vulkan_format_traits.hpp>

namespace host::gfx {

using namespace frame_capture_detail;

void FrameCapture::note_index_source(FrameCaptureOp& op, const uint32_t words[8]) {
    if (!native_abi::slot_is_image(words))
        return;
    const uint32_t slot = words[0] & (DescriptorHeapStore::kMaxImageIndex - 1);
    ctx_->descriptor_heaps().with_owner(slot, [&](void* owner) {
        const auto* view = static_cast<const ImageView*>(owner);
        Image* img = view ? view->image : nullptr;
        if (!img || img->type != VK_IMAGE_TYPE_2D || img->aspects != VK_IMAGE_ASPECT_COLOR_BIT || img->samples != 1 ||
            !(img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return;
        std::lock_guard<std::mutex> lock(source_mutex_);
        if (source_images_.contains(img->image_id) || !img->try_retain())
            return;
        source_images_.insert(img->image_id);
        op.sources.emplace_back().image = img;
    });
}

const char* FrameCapture::image_type_name(VkImageType type) noexcept {
    switch (type) {
    case VK_IMAGE_TYPE_1D:
        return "1d";
    case VK_IMAGE_TYPE_2D:
        return "2d";
    case VK_IMAGE_TYPE_3D:
        return "3d";
    default:
        return "unknown";
    }
}

const char* FrameCapture::image_aspect_name(VkImageAspectFlags aspect) noexcept {
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
        return "depth";
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
        return "stencil";
    return "color";
}

bool FrameCapture::packet_image_supported(VkImageType type, VkImageAspectFlags aspects, uint32_t samples,
                                          VkImageUsageFlags usage) noexcept {
    const bool color = aspects == VK_IMAGE_ASPECT_COLOR_BIT &&
                       (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D || type == VK_IMAGE_TYPE_3D);
    const bool depth_stencil = (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D) && aspects != 0 &&
                               (aspects & ~(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) == 0;
    return (color || depth_stencil) && samples == 1 && (usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
}

void FrameCapture::copy_mips(VkCommandBuffer cmd, Image& img, FrameCaptureSlice& dst, VkImageAspectFlags aspect) {
    FormatMetrics fmt{};
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
        if ((img.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
            dst.skipped_format = true;
            return;
        }
        switch (img.format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT:
            fmt = {2, 1, 1, false};
            break;
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            fmt = {4, 1, 1, false};
            break;
        default:
            dst.skipped_format = true;
            return;
        }
    } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
        if ((img.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) == 0) {
            dst.skipped_format = true;
            return;
        }
        switch (img.format) {
        case VK_FORMAT_S8_UINT:
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            fmt = {1, 1, 1, false};
            break;
        default:
            dst.skipped_format = true;
            return;
        }
    } else if (aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
        const auto vk_format = vk::Format(img.format);
        const auto block = vk::blockExtent(vk_format);
        if (img.aspects != VK_IMAGE_ASPECT_COLOR_BIT || vk::planeCount(vk_format) != 1 || block[2] != 1) {
            dst.skipped_format = true;
            return;
        }
        fmt = {vk::blockSize(vk_format), block[0], block[1], vk::isCompressed(vk_format)};
    } else {
        dst.skipped_format = true;
        return;
    }
    const bool is_3d = img.type == VK_IMAGE_TYPE_3D;
    if (!fmt.bytes_per_element || img.mips == 0 || img.width == 0 || img.height == 0 ||
        (is_3d ? img.depth == 0 : img.layers == 0)) {
        dst.skipped_format = true;
        return;
    }
    const uint32_t layer_count = is_3d ? 1u : img.layers;
    uint64_t bytes = 0;
    std::vector<VkBufferImageCopy> regions;
    std::vector<std::pair<uint64_t, uint64_t>> padding;
    regions.reserve(img.mips);
    for (uint32_t m = 0; m < img.mips; ++m) {
        const uint32_t w = std::max(1u, img.width >> m), h = std::max(1u, img.height >> m);
        const uint32_t d = is_3d ? std::max(1u, img.depth >> m) : 1u;
        const uint64_t alignment = std::lcm(4u, fmt.bytes_per_element);
        const uint64_t aligned = (bytes + alignment - 1) / alignment * alignment;
        if (aligned != bytes)
            padding.emplace_back(bytes, aligned - bytes);
        bytes = aligned;
        const uint64_t bw = (uint64_t(w) + fmt.block_width - 1) / fmt.block_width;
        const uint64_t bh = (uint64_t(h) + fmt.block_height - 1) / fmt.block_height;
        const uint64_t slice_bytes = bw * bh * fmt.bytes_per_element;
        const uint64_t slices = uint64_t(d) * uint64_t(layer_count);
        if (slice_bytes > cfg_.max_staging_bytes ||
            slices > cfg_.max_staging_bytes / std::max<uint64_t>(1, slice_bytes)) {
            dst.skipped_budget = true;
            return;
        }
        const uint64_t mip_bytes = slice_bytes * slices;
        if (mip_bytes > cfg_.max_staging_bytes || bytes > cfg_.max_staging_bytes - mip_bytes) {
            dst.skipped_budget = true;
            return;
        }
        VkBufferImageCopy r{};
        r.bufferOffset = bytes;
        r.imageSubresource = {aspect, m, 0, layer_count};
        r.imageExtent = {w, h, d};
        regions.push_back(r);
        bytes += mip_bytes;
    }
    if (!allocate_bounded_slice(dst, bytes)) {
        dst.skipped_budget = true;
        return;
    }
    // Copies leave the gaps untouched. Replay preserves these bytes from the pre snapshot.
    for (const auto& [offset, size] : padding)
        std::memset(static_cast<uint8_t*>(dst.map) + offset, 0, size);
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer, uint32_t(regions.size()),
                           regions.data());
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
}

void FrameCapture::copy_source(VkCommandBuffer cmd, FrameCaptureOp::TextureSource& src) {
    Image& img = *src.image;
    copy_mips(cmd, img, src.gpu);
    if (!src.gpu.map)
        return;
    if (img.guest_va && img.guest_bytes && img.guest_bytes <= cfg_.max_staging_bytes) {
        src.guest.resize(img.guest_bytes);
        if (!read_guest_bytes(img.guest_va, src.guest.data(), src.guest.size()))
            src.guest.clear();
    }
}

FrameCaptureSlice FrameCapture::capture_view(VkCommandBuffer cmd, FrameCaptureSlice::Role role, uint32_t slot,
                                             ImageView* v, bool force_capture) {
    FrameCaptureSlice s{};
    s.role = role;
    s.slot = slot;
    if (!v || !v->image || !ctx_)
        return s;
    Image* img = v->image;
    const uint32_t mip = v->key.base_mip;
    const uint32_t layer = v->key.base_layer;
    const uint32_t w = std::max(1u, img->width >> mip);
    const uint32_t h = std::max(1u, img->height >> mip);
    s.image_id = img->image_id;
    s.guest_va = img->guest_va;
    s.dxgi_format = img->dxgi_format;
    // The GPU copy transfers raw texels in the image's own VkFormat (not the view's reinterpreted format).
    s.vk_format = img->format;
    s.view_vk_format = v->key.format;
    std::memcpy(s.view_swizzle, v->key.swizzle, 4);
    s.width = w;
    s.height = h;
    s.mip = mip;
    s.layer = layer;

    // The watched pixel's patch in this image, if it is one of the watched size's family.
    uint32_t ox = 0, oy = 0, cw = w, ch = h;
    bool watched = false;
    if (cfg_.row_step) {
        ch = 1 + (h - 1) / cfg_.row_step;
        s.height = ch;
        watched = true;
    } else if (cfg_.watch_w && img->width && cfg_.watch_w % img->width == 0 && cfg_.watch_h % img->height == 0 &&
               cfg_.watch_w / img->width == cfg_.watch_h / img->height && cfg_.watch_w / img->width <= 8) {
        const uint32_t scale = (cfg_.watch_w / img->width) << mip, rx = cfg_.watch_rx, ry = cfg_.watch_ry;
        const uint32_t px = std::min(cfg_.watch_x / scale, w - 1), py = std::min(cfg_.watch_y / scale, h - 1);
        ox = px > rx ? px - rx : 0;
        oy = py > ry ? py - ry : 0;
        cw = std::min(w, px + rx + 1) - ox;
        ch = std::min(h, py + ry + 1) - oy;
        watched = true;
        s.width = cw;
        s.height = ch;
        s.patch_x = int32_t(ox);
        s.patch_y = int32_t(oy);
    }
    if (!force_capture && !watched && std::max(w, h) < cfg_.min_dim) {
        s.skipped_format = true;
        return s;
    }
    if (!force_capture && !cfg_.include_uint && is_integer_format(img->format)) {
        s.skipped_format = true;
        return s;
    }
    const uint32_t bpp = format_texel_bytes(img->format);
    if (!bpp || img->samples > 1 || img->aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
        !(img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        s.skipped_format = true;
        return s;
    }
    const uint64_t bytes = uint64_t(cw) * uint64_t(ch) * uint64_t(bpp);
    if (!force_capture && !watched) {
        if (slices_taken_.load(std::memory_order_relaxed) >= cfg_.max_slices) {
            s.skipped_budget = true;
            return s;
        }
        // When packet capture is also active alongside full-frame image capture, reserve headroom for late-frame
        // closed dispatch/draw packets (`#24470`, `#24478`, `#23577`) so generic slices never starve them.
        const uint64_t packet_reserve =
            cfg_.dispatch_packet ? std::min<uint64_t>(cfg_.max_staging_bytes / 4u, 768ull * 1024ull * 1024ull) : 0ull;
        const uint64_t slice_staging_cap = cfg_.max_staging_bytes - packet_reserve;
        if (!allocate_bounded_slice(s, bytes, 0, slice_staging_cap))
            return s;
    } else if (!allocate_slice(s, bytes)) {
        return s;
    }
    s.bpp = bpp;
    if (!watched)
        slices_taken_.fetch_add(1, std::memory_order_relaxed);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = mip;
    if (img->type == VK_IMAGE_TYPE_3D) {
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {int32_t(ox), int32_t(oy), int32_t(layer)};
    } else {
        region.imageSubresource.baseArrayLayer = layer;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {int32_t(ox), int32_t(oy), 0};
    }
    region.imageExtent = {cw, ch, 1};
    std::vector<VkBufferImageCopy> rows;
    if (cfg_.row_step > 1) {
        region.imageExtent.height = 1;
        rows.assign(ch, region);
        for (uint32_t i = 0; i < ch; ++i) {
            rows[i].bufferOffset = VkDeviceSize(i) * cw * bpp;
            rows[i].imageOffset.y = int32_t(i * cfg_.row_step);
        }
    }
    auto emit_copy = [&](VkCommandBuffer cb) {
        emit_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        if (cfg_.row_step > 1)
            vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, s.buffer, ch, rows.data());
        else
            vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, s.buffer, 1, &region);
        emit_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    };
    emit_copy(cmd);
    return s;
}

void FrameCapture::record_render_pass(Recording& rec, VkCommandBuffer cmd, uint64_t frame, uint32_t draw_count,
                                      const PipelineProfileInfo& first_pi, const uint64_t* extra_ps,
                                      uint32_t extra_ps_count, ImageView* const* rtvs, uint32_t rtv_count,
                                      ImageView* dsv, VkExtent2D ext, const FrameCaptureExecMeta* exec_meta) {
    if (!cfg_.capture_images && !cfg_.row_step)
        return;
    if (!cfg_.cull_draws.empty() && !cfg_.row_step)
        return;
    if (cfg_.row_step && !watches_draws_into(rtvs, rtv_count))
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    FrameCaptureOp op{};
    op.kind = FrameCaptureOp::Kind::RenderPass;
    op.frame = frame;
    op.draw_count = draw_count;
    op.pso_hash = first_pi.pso_hash;
    for (int i = 0; i < 3; ++i)
        op.stage_hash[i] = first_pi.stage_hash[i];
    op.extra_ps_count = std::min<uint32_t>(extra_ps_count, 4u);
    for (uint32_t i = 0; i < op.extra_ps_count; ++i)
        op.extra_ps_hash[i] = extra_ps[i];
    if (cfg_.index_sources && !rec.capture->ops.empty()) {
        FrameCaptureOp& inputs = rec.capture->ops.back();
        if (inputs.kind == FrameCaptureOp::Kind::DrawInputs)
            for (auto& source : inputs.sources) {
                copy_source(cmd, source);
                inputs.focus_inputs_text += "source_snapshot img=#" + std::to_string(source.image->image_id) +
                                            " gpu_bytes=" + std::to_string(source.gpu.bytes) +
                                            " guest_bytes=" + std::to_string(source.guest.size()) + "\n";
            }
    }
    op.ext_w = ext.width;
    op.ext_h = ext.height;
    op.rtv_count = rtv_count;
    op.has_dsv = dsv != nullptr;
    op.focus_match = matches_focus(first_pi);
    for (uint32_t i = 0; i < op.extra_ps_count && !op.focus_match; ++i)
        if (cfg_.focus_shader && op.extra_ps_hash[i] == cfg_.focus_shader)
            op.focus_match = true;

    if (exec_meta)
        op.exec_meta = *exec_meta;

    for (uint32_t i = 0; i < rtv_count; ++i) {
        if (!rtvs[i] || !rtvs[i]->image || (cfg_.row_step && i != cfg_.rows_slot))
            continue;
        FrameCaptureSlice s = capture_view(cmd, FrameCaptureSlice::Role::Rtv, i, rtvs[i], op.focus_match);
        if (s.buffer != VK_NULL_HANDLE || s.skipped_budget)
            op.slices.push_back(s);
    }
    rec.capture->ops.push_back(std::move(op));
}

void FrameCapture::note_buffer_view(uint64_t final_address, uint64_t game_va, uint64_t bytes) {
    if (!bytes)
        return;
    std::lock_guard<std::mutex> lock(views_mutex_);
    // Avoid unbounded map growth when many sub-views fall inside an already-recorded view with the same delta.
    auto it = buffer_views_.upper_bound(final_address);
    if (it != buffer_views_.begin()) {
        auto prev = std::prev(it);
        const uint64_t prev_delta = prev->first - prev->second.first;
        const uint64_t cur_delta = final_address - game_va;
        const uint64_t off = final_address - prev->first;
        if (prev_delta == cur_delta && off <= prev->second.second && prev->second.second - off >= bytes)
            return;
    }
    buffer_views_[final_address] = {game_va, bytes};
}

bool FrameCapture::read_guest_bytes(uint64_t va, uint8_t* out, size_t bytes) const {
    // Streamed tiles have no CPU mapping at their GPU alias. Read the guest frames currently bound there.
    if (ctx_->gpu_memory().classification_of(va).arena_alias)
        return ctx_->gpu_memory().try_read_alias_bytes(va, bytes, out);
    return read_memory(va, out, bytes);
}

uint64_t FrameCapture::game_address_of(uint64_t final_address) const {
    std::lock_guard<std::mutex> lock(views_mutex_);
    auto it = buffer_views_.upper_bound(final_address);
    if (it == buffer_views_.begin())
        return 0;
    --it;
    return final_address - it->first < it->second.second ? it->second.first + (final_address - it->first) : 0;
}

bool FrameCapture::watches_draws_into(ImageView* const* rtvs, uint32_t count) const noexcept {
    if (cfg_.row_step) {
        const ImageView* view = cfg_.rows_slot < count ? rtvs[cfg_.rows_slot] : nullptr;
        return view && view->image && !view->key.base_mip && view->image->width == cfg_.rows_w &&
               view->image->height == cfg_.rows_h;
    }
    if (!cfg_.watch_draws || !cfg_.watch_w)
        return false;
    for (uint32_t i = 0; i < count; ++i)
        if (rtvs[i] && rtvs[i]->image) {
            const Image* img = rtvs[i]->image;
            if (img->width && cfg_.watch_w % img->width == 0 && cfg_.watch_h % img->height == 0 &&
                cfg_.watch_w / img->width == cfg_.watch_h / img->height && cfg_.watch_w / img->width <= 8)
                return true;
        }
    return false;
}

void FrameCapture::record_draw_inputs(Recording& rec, uint64_t frame, const PipelineProfileInfo& pi,
                                      const RootBinder* binder, bool every) {
    if (!cfg_.capture_images && !cfg_.row_step && !cfg_.focus_shader)
        return;
    if (cfg_.survey && !cfg_.capture_images && !cfg_.row_step)
        return;
    if (cfg_.row_step && (!every || (cfg_.focus_shader ? !matches_focus(pi) : !cfg_.index_count)))
        return;
    if (!every && !matches_focus(pi))
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    uint32_t have = 0;
    for (const FrameCaptureOp& o : rec.capture->ops)
        have += o.kind == FrameCaptureOp::Kind::DrawInputs;
    if (have >= (every ? 4096u : kFocusDrawsARecording))
        return;
    FrameCaptureOp op{};
    op.kind = FrameCaptureOp::Kind::DrawInputs;
    op.frame = frame;
    op.draw_count = 1;
    op.pso_hash = pi.pso_hash;
    for (int i = 0; i < 3; ++i)
        op.stage_hash[i] = pi.stage_hash[i];
    op.focus_match = true;
    op.focus_inputs_text =
        format_focus_inputs(binder, false, true, matches_focus(pi) ? &op.focus_buffers : nullptr, this, &op);
    rec.capture->ops.push_back(std::move(op));
}

bool FrameCapture::captures_mesh_args(const PipelineProfileInfo& pi) const {
    for (uint64_t hash : cfg_.cull_draws)
        if (hash == pi.pso_hash || hash == pi.stage_hash[0] || hash == pi.stage_hash[1] || hash == pi.stage_hash[2])
            return true;
    return false;
}

void FrameCapture::copy_cull_buffer(VkCommandBuffer cmd, FrameCaptureOp::GpuDump& d) {
    if (!d.source || !allocate_bounded_slice(d.staging, d.bytes))
        return;
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy region{d.offset, 0, d.bytes};
    vkCmdCopyBuffer(cmd, d.source, d.staging.buffer, 1, &region);
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void FrameCapture::record_mesh_args(Recording& rec, VkCommandBuffer cmd, uint64_t frame, const PipelineProfileInfo& pi,
                                    const FrameCaptureIndirectArgs& args, uint32_t list_op) {
    if (!args.count || !captures_mesh_args(pi))
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    auto& op = rec.capture->ops.emplace_back();
    op.kind = FrameCaptureOp::Kind::MeshArguments;
    op.frame = frame;
    op.pso_hash = pi.pso_hash;
    std::copy_n(pi.stage_hash, 3, op.stage_hash);
    op.draw_count = args.count;
    op.dim[0] = args.count;
    op.dim[1] = args.stride;
    op.list_op = list_op;
    copy_indirect_args(cmd, op, "mesh_args", args);
}

void FrameCapture::copy_indirect_args(VkCommandBuffer cmd, FrameCaptureOp& op, const char* name,
                                      const FrameCaptureIndirectArgs& args) {
    auto& d = op.gpu_dumps.emplace_back();
    d.name = name;
    d.guest = args.guest;
    d.device = args.device;
    d.source = args.buffer;
    d.offset = args.offset;
    d.bytes = uint64_t(args.count - 1) * args.stride + 3 * sizeof(uint32_t);
    copy_cull_buffer(cmd, d);
}

bool FrameCapture::init_cull_refs() {
    static constexpr uint32_t spirv[] = {
#include "frame_capture_refs_comp.inc"
    };
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader.pCode = spirv;
    shader.codeSize = sizeof spirv;
    VkComputePipelineCreateInfo pipe{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipe.layout = ctx_->program_layout();
    pipe.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipe.stage.pName = "main";
    if (vkCreateShaderModule(ctx_->device(), &shader, nullptr, &pipe.stage.module) != VK_SUCCESS)
        return false;
    auto result = vkCreateComputePipelines(ctx_->device(), VK_NULL_HANDLE, 1, &pipe, nullptr, &refs_pipeline_);
    vkDestroyShaderModule(ctx_->device(), pipe.stage.module, nullptr);
    return result == VK_SUCCESS;
}

// The diagnostic never dereferences raw memory on the strength of a guest descriptor alone. Keep a sorted table
// of the actual buffer addresses and sizes, validated against live backing and held for this recording.
void FrameCapture::prepare_readable_views(FrameCaptureRecording& rec, const RootBinder& binder) {
    if (rec.readable_views.buffer)
        return;
    using Range = memory::GpuMemory::CaptureRange;
    std::vector<Range> ranges;
    decltype(buffer_views_) views;
    {
        std::lock_guard lock(views_mutex_);
        views = buffer_views_;
    }
    const auto& heap = binder.resource_heap();
    views[heap.final_va] = {heap.game_va, heap.bytes};
    for (const auto& [device, view] : views) {
        const auto [guest, bytes] = view;
        if (!ranges.empty()) {
            const auto& last = ranges.back();
            if (device >= last.address && last.bytes >= 4 && device - last.address <= last.bytes - 4)
                continue;
        }
        Range r{};
        if (bytes >= 4 && ctx_->gpu_memory().existing_capture_span(guest, device, 4, &r).buffer)
            ranges.push_back(r);
    }
    // Multiple narrow views can name the same buffer. Keep separate allocations separate even when adjacent.
    std::sort(ranges.begin(), ranges.end(), [](Range a, Range b) { return a.address < b.address; });
    size_t n = 0;
    for (Range r : ranges) {
        if (n && r.address - ranges[n - 1].address < ranges[n - 1].bytes)
            ranges[n - 1].bytes = std::max(ranges[n - 1].bytes, r.address - ranges[n - 1].address + r.bytes);
        else
            ranges[n++] = r;
    }
    ranges.resize(n);
    rec.readable_count = uint32_t(ranges.size());
    if (!allocate_bounded_slice(rec.readable_views, std::max<size_t>(1, ranges.size()) * sizeof(Range),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT))
        return;
    if (!ranges.empty())
        std::memcpy(rec.readable_views.map, ranges.data(), ranges.size() * sizeof(Range));
}

void FrameCapture::capture_refs(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd,
                                const RootBinder& binder, const FrameCaptureIndirectArgs* args) {
    auto& d = op.gpu_dumps.emplace_back();
    d.name = "refs";
    d.packed_refs = true;
    const auto& r = cfg_.refs;
    const auto& heap = binder.resource_heap();
    const auto* layout = binder.layout(true);
    const uint64_t off = (binder.view_value(true, r.table) & RootValues::kValueMask) - heap.game_va;
    if (!layout || r.param >= layout->parameters.size() || layout->parameters[r.param].parameter_type != 1 ||
        r.word >= layout->parameters[r.param].constants.num_32bit_values || !heap.final_va || off >= heap.bytes ||
        off % 32 || r.slot >= (heap.bytes - off) / 32 || (args && (!args->device || !args->count || args->stride % 4)))
        return;
    prepare_readable_views(rec, binder);
    if (!rec.readable_views.buffer ||
        !allocate_bounded_slice(d.staging, uint64_t(r.mib) << 20,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT))
        return;
    auto address = [&](VkBuffer b) {
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = b;
        return vkGetBufferDeviceAddress(ctx_->device(), &info);
    };
    struct Params {
        uint64_t heap, args, spans, result;
        uint32_t descriptors, span_count, groups, arg_count, arg_stride, record_stride, mask, capacity, copy_payload;
        uint32_t start_slot, batch_slot;
    };
    Params pc{heap.final_va,
              args ? args->device : 0,
              address(rec.readable_views.buffer),
              address(d.staging.buffer),
              uint32_t(heap.bytes / 32),
              rec.readable_count,
              !args && op.dim[1] && op.dim[2] ? op.dim[0] : 0,
              args ? args->count : 0,
              args ? args->stride / 4 : 0,
              r.stride,
              r.mask,
              uint32_t(d.staging.bytes / 4),
              0,
              uint32_t(off / 32 + r.slot),
              binder.constant(true, r.param, r.word)};
    // The first dispatch decodes and validates the actual GPU group selections, plans payloads and records omissions.
    // The second copies just those payloads. The caller rebinds the guest's compute pipeline and full push block.
    constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr auto rw = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    emit_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, compute, rw);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, refs_pipeline_);
    vkCmdPushConstants(cmd, ctx_->program_layout(), VK_SHADER_STAGE_ALL, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, 1, 1, 1);
    emit_barrier(cmd, compute, VK_ACCESS_2_SHADER_WRITE_BIT, compute, rw);
    pc.copy_payload = 1;
    vkCmdPushConstants(cmd, ctx_->program_layout(), VK_SHADER_STAGE_ALL, offsetof(Params, copy_payload), 4,
                       &pc.copy_payload);
    vkCmdDispatch(cmd, 64, 1, 1);
    emit_barrier(cmd, compute, rw, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
    op.focus_inputs_text +=
        "refs: header u32 [total_words,group_x,records,start_byte]; 10-word rows for start buffer, batch buffer, then "
        "each record: "
        "[heap_index,status,device_lo,device_hi,bytes_lo,bytes_hi,payload_word_or_prior_row,control,first_byte,copied_"
        "bytes]. "
        "Status 0=payload 1=duplicate 2=invalid_descriptor 3=unverified_backing 4=over_budget 5=resident_window. "
        "records<group_x marks "
        "incomplete inputs.\n";
}

FrameCaptureOp::GpuDump FrameCapture::buffer_dump(FrameCaptureRecording& rec, const uint32_t w[8], std::string name) {
    FrameCaptureOp::GpuDump d;
    d.name = std::move(name);
    const uint64_t low48 = uint64_t(w[0]) | uint64_t(w[1] & 0xffff) << 32;
    d.device = (low48 ^ (1ull << 47)) - (1ull << 47);
    d.guest = game_address_of(d.device);
    d.bytes = uint64_t(w[2]) * std::max(1u, (w[1] >> 16) & 0x3fffu);
    if (d.guest && d.bytes) {
        const auto span = ctx_->gpu_memory().existing_capture_span(d.guest, d.device, d.bytes);
        d.source = span.buffer;
        d.offset = span.offset;
    }
    return d;
}

void FrameCapture::note_cull_buffers(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd,
                                     const RootBinder* binder, const TableUavSlots* shader_uavs) {
    const auto* layout = binder ? binder->layout(true) : nullptr;
    if (!layout)
        return;
    const auto slots = shader_uavs && shader_uavs->known ? *shader_uavs : table_uav_slots(*layout);
    const auto& heap = binder->resource_heap();
    for (uint32_t p = 0; p < layout->parameters.size(); ++p) {
        if (layout->parameters[p].parameter_type != 0)
            continue;
        uint32_t end = std::min(192u, table_slots(layout->parameters[p]));
        for (unsigned i = 0; i < slots.runs; ++i)
            if (slots.run[i].parameter == p)
                end = std::max(end, uint32_t(slots.run[i].first + slots.run[i].count));
        const uint64_t table = binder->view_value(true, p) & RootValues::kValueMask;
        const uint64_t off = table - heap.game_va;
        if (off >= heap.bytes)
            continue;
        end = std::min<uint64_t>(end, (heap.bytes - off) / 32);
        for (uint32_t slot = 0; slot < end; ++slot) {
            uint32_t w[8];
            const uint64_t slot_read_va = reinterpret_cast<uintptr_t>(
                memory::descriptor_read_ptr(reinterpret_cast<const void*>(table + uint64_t(slot) * 32), sizeof w));
            if (!read_memory(slot_read_va, w, sizeof w) || !native_abi::slot_is_buffer(w) || !w[2] || !w[3] ||
                w[3] >> 30)
                continue;
            bool output = false;
            for (unsigned i = 0; i < slots.runs; ++i) {
                const auto& r = slots.run[i];
                output |= r.parameter == p && slot >= r.first && slot - r.first < r.count;
            }
            auto& d = op.gpu_dumps.emplace_back(buffer_dump(
                rec, w, std::string(output ? "uav_" : "input_") + std::to_string(p) + "_" + std::to_string(slot)));
            d.after_dispatch = output;
            if (!output)
                copy_cull_buffer(cmd, d);
        }
    }
}

uint32_t FrameCapture::record_compute_pre(Recording& rec, VkCommandBuffer cmd, uint64_t frame, bool indirect,
                                          const PipelineProfileInfo& pi, const uint32_t dim[3], const uint32_t wg[3],
                                          const std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                                          const std::vector<std::pair<uint32_t, ImageView*>>& srvs,
                                          const RootBinder* binder, const TableUavSlots* shader_uavs, uint32_t list_op,
                                          const FrameCaptureIndirectArgs* args, const RootLayout* own_layout,
                                          const ShaderUsedTableSlots* used_slots,
                                          const FrameCaptureExecMeta* exec_meta) {
    if (cfg_.survey)
        record_survey_compute(rec, frame, indirect, pi, dim, wg, binder, shader_uavs, list_op);
    const uint64_t budget_key = pi.stage_hash[0] ? pi.stage_hash[0] : pi.pso_hash;
    const bool take_packet = cfg_.dispatch_packet && matches_packet_target(pi) &&
                             (cfg_.packet_op == UINT32_MAX || list_op == cfg_.packet_op) &&
                             claim_packet_slot(budget_key);
    if (take_packet) {
        FrameCaptureOp op{};
        op.kind = indirect ? FrameCaptureOp::Kind::DispatchIndirect : FrameCaptureOp::Kind::Dispatch;
        op.frame = frame;
        op.draw_count = 1;
        op.pso_hash = pi.pso_hash;
        for (int i = 0; i < 3; ++i) {
            op.stage_hash[i] = pi.stage_hash[i];
            op.dim[i] = dim[i];
            op.wg[i] = wg[i];
        }
        op.list_op = list_op;
        op.focus_match = true;
        op.packet = std::make_unique<DispatchPacketData>();
        op.packet->trace.slot_budget_key = budget_key;
        if (prepare_packet_trace(*op.packet, cmd, pi.pso_hash, binder, own_layout)) {
            if (!rec.capture)
                rec.capture = std::make_unique<FrameCaptureRecording>();
            rec.requires_readback = true;
            capture_packet_pre(*rec.capture, op, cmd, indirect, binder, shader_uavs, args, own_layout, used_slots);
            const uint32_t idx = uint32_t(rec.capture->ops.size());
            rec.capture->ops.push_back(std::move(op));
            return idx;
        }
        release_packet_slot(budget_key);
    }
    const bool cull = !cfg_.cull_draws.empty();
    if (!cfg_.capture_images && !cull)
        return UINT32_MAX;
    if ((cfg_.row_step && !cull) || !matches_focus(pi))
        return UINT32_MAX;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    FrameCaptureOp op{};
    op.kind = indirect ? FrameCaptureOp::Kind::DispatchIndirect : FrameCaptureOp::Kind::Dispatch;
    op.frame = frame;
    op.draw_count = 1;
    op.pso_hash = pi.pso_hash;
    for (int i = 0; i < 3; ++i) {
        op.stage_hash[i] = pi.stage_hash[i];
        op.dim[i] = dim[i];
        op.wg[i] = wg[i];
    }
    op.focus_match = true;
    if (exec_meta)
        op.exec_meta = *exec_meta;
    op.focus_inputs_text = format_focus_inputs(binder, true, false, nullptr, this);
    if (cull) {
        op.list_op = list_op;
        if (args && args->count)
            copy_indirect_args(cmd, op, "dispatch_args", *args);
        note_cull_buffers(*rec.capture, op, cmd, binder, shader_uavs);
        if (binder && captures_refs_at(list_op))
            capture_refs(*rec.capture, op, cmd, *binder, args);
        for (const auto& [slot, view] : srvs) {
            auto* img = view ? view->image : nullptr;
            if (!img)
                continue;
            auto& d = op.gpu_dumps.emplace_back();
            d.name = "srv_" + std::to_string(slot);
            d.guest = img->guest_va;
            char desc[256];
            std::snprintf(desc, sizeof desc,
                          "%s img=#%llu width=%u height=%u layers=%u mips=%u dxgi=%u vk=%u "
                          "view_mips=%u+%u view_layers=%u+%u\n",
                          d.name.c_str(), static_cast<unsigned long long>(img->image_id), img->width, img->height,
                          img->layers, img->mips, img->dxgi_format, unsigned(img->format), view->key.base_mip,
                          view->key.mip_count, view->key.base_layer, view->key.layer_count);
            op.focus_inputs_text += desc;
            if (img->type == VK_IMAGE_TYPE_2D && img->aspects == VK_IMAGE_ASPECT_COLOR_BIT && img->samples == 1 &&
                (img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
                copy_mips(cmd, *img, d.staging);
        }
        rec.capture->ops.push_back(std::move(op));
        return uint32_t(rec.capture->ops.size() - 1);
    }
    for (const auto& [slot, v] : srvs) {
        if (!v || !v->image)
            continue;
        Image* img = v->image;
        const uint32_t w = std::max(1u, img->width >> v->key.base_mip);
        const uint32_t h = std::max(1u, img->height >> v->key.base_mip);
        op.srvs.push_back({slot, img->image_id, img->guest_va, img->dxgi_format, img->format, w, h, v->key.base_mip,
                           v->key.base_layer});
        if (op.slices.size() < 20) {
            FrameCaptureSlice s = capture_view(cmd, FrameCaptureSlice::Role::Srv, slot, v, true);
            if (s.buffer != VK_NULL_HANDLE)
                op.slices.push_back(s);
        }
    }
    for (const auto& [slot, v] : uavs) {
        if (!v || !v->image)
            continue;
        FrameCaptureSlice s = capture_view(cmd, FrameCaptureSlice::Role::UavPre, slot, v, true);
        if (s.buffer != VK_NULL_HANDLE)
            op.slices.push_back(s);
    }
    const uint32_t idx = uint32_t(rec.capture->ops.size());
    rec.capture->ops.push_back(std::move(op));
    return idx;
}

void FrameCapture::record_compute_post(Recording& rec, VkCommandBuffer cmd, uint32_t pre_op_idx, uint64_t frame,
                                       bool indirect, const PipelineProfileInfo& pi, const uint32_t dim[3],
                                       const uint32_t wg[3], const std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                                       const std::vector<std::pair<uint32_t, ImageView*>>& srvs,
                                       const FrameCaptureExecMeta* exec_meta) {
    if (pre_op_idx != UINT32_MAX && rec.capture && pre_op_idx < rec.capture->ops.size() &&
        rec.capture->ops[pre_op_idx].packet) {
        if (exec_meta)
            rec.capture->ops[pre_op_idx].exec_meta = *exec_meta;
        capture_packet_post(rec.capture->ops[pre_op_idx], cmd);
        return;
    }
    if (!cfg_.cull_draws.empty()) {
        if (pre_op_idx != UINT32_MAX && rec.capture && pre_op_idx < rec.capture->ops.size()) {
            if (exec_meta)
                rec.capture->ops[pre_op_idx].exec_meta = *exec_meta;
            for (auto& d : rec.capture->ops[pre_op_idx].gpu_dumps)
                if (d.after_dispatch)
                    copy_cull_buffer(cmd, d);
        }
        return;
    }
    if (cfg_.row_step || !cfg_.capture_images)
        return;
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    FrameCaptureOp* op = nullptr;
    if (pre_op_idx != UINT32_MAX && pre_op_idx < rec.capture->ops.size()) {
        op = &rec.capture->ops[pre_op_idx];
    } else {
        FrameCaptureOp fresh{};
        fresh.kind = indirect ? FrameCaptureOp::Kind::DispatchIndirect : FrameCaptureOp::Kind::Dispatch;
        fresh.frame = frame;
        fresh.draw_count = 1;
        fresh.pso_hash = pi.pso_hash;
        for (int i = 0; i < 3; ++i) {
            fresh.stage_hash[i] = pi.stage_hash[i];
            fresh.dim[i] = dim[i];
            fresh.wg[i] = wg[i];
        }
        fresh.focus_match = matches_focus(pi);
        for (const auto& [slot, v] : srvs) {
            if (!v || !v->image)
                continue;
            Image* img = v->image;
            const uint32_t w = std::max(1u, img->width >> v->key.base_mip);
            const uint32_t h = std::max(1u, img->height >> v->key.base_mip);
            fresh.srvs.push_back({slot, img->image_id, img->guest_va, img->dxgi_format, img->format, w, h,
                                  v->key.base_mip, v->key.base_layer});
        }
        rec.capture->ops.push_back(std::move(fresh));
        op = &rec.capture->ops.back();
    }
    if (exec_meta)
        op->exec_meta = *exec_meta;
    for (const auto& [slot, v] : uavs) {
        if (!v || !v->image)
            continue;
        FrameCaptureSlice s = capture_view(cmd, FrameCaptureSlice::Role::Uav, slot, v, op->focus_match);
        if (s.buffer != VK_NULL_HANDLE || s.skipped_budget)
            op->slices.push_back(s);
    }
}

} // namespace host::gfx
