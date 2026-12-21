// Console-layout GPU-to-CPU texture retile readback (prepare/record/finish/release) and async submission-tail
// readbacks for CPU-mapped card-written textures.

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "gfx/desc/pipeline_desc.h"
#include "gfx/vk_backend.h"
#include "gfx/xg_layout.h"

namespace host::gfx {

namespace {

std::shared_ptr<void> make_cached_xg_computer(const D3D12ResourceDesc& desc) {
    void* raw = nullptr;
    if (host_XGCreateTextureComputer(&desc, &raw) != kS_OK || !raw)
        return {};
    return std::shared_ptr<void>(raw, [](void* p) noexcept {
        if (!p)
            return;
        auto* vt = *static_cast<void* const* const*>(p);
        reinterpret_cast<uint32_t(GFX_MS_ABI*)(void*)>(vt[1])(p);
    });
}

void copy_linear_retile(const RetileReadback& r, uint8_t* dst) noexcept {
    const auto* src_base = static_cast<const uint8_t*>(r.staging.map);
    for (const RetileReadback::LinearSubresCopy& lc : r.linear_copies) {
        if (lc.src_row_pitch == lc.dst_row_pitch && lc.row_bytes == lc.dst_row_pitch &&
            (lc.slices == 1u || lc.src_slice_pitch == lc.dst_slice_pitch)) {
            std::memcpy(dst + lc.dst_off, src_base + lc.staging_off,
                        static_cast<size_t>(lc.row_bytes) * lc.rows * lc.slices);
            continue;
        }
        for (uint32_t z = 0; z < lc.slices; ++z) {
            uint8_t* const d_slice = dst + lc.dst_off + static_cast<uint64_t>(z) * lc.dst_slice_pitch;
            const uint8_t* const s_slice = src_base + lc.staging_off + static_cast<uint64_t>(z) * lc.src_slice_pitch;
            if (lc.src_row_pitch == lc.dst_row_pitch && lc.row_bytes == lc.dst_row_pitch) {
                std::memcpy(d_slice, s_slice, static_cast<size_t>(lc.row_bytes) * lc.rows);
            } else {
                for (uint32_t y = 0; y < lc.rows; ++y)
                    std::memcpy(d_slice + static_cast<uint64_t>(y) * lc.dst_row_pitch,
                                s_slice + static_cast<uint64_t>(y) * lc.src_row_pitch, lc.row_bytes);
            }
        }
    }
}

} // namespace

void VkDeviceContext::set_cpu_read_retile_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> lk(test_seams_.detile_hook_mutex);
    test_seams_.cpu_read_retile_hook = std::move(hook);
}

RetileReadback VkDeviceContext::prepare_retile_readback(Image* img, uint32_t mip_mask) {
    if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
        char buf[280];
        std::snprintf(buf, sizeof buf,
                      "re-tile readback of a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): raw bpe "
                      "conversion is not built",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
        stop_loudly_reason("gfx", "standin_retile_readback", buf, 0);
    }
    if (img->samples > 1) {
        char buf[240];
        std::snprintf(buf, sizeof buf,
                      "re-tile readback of a multisampled texture at 0x%llx (DXGI %u, %ux%u, %u samples): its layout "
                      "on the console is unknown (q24) and the layer never reads or writes its bytes raw",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width, img->height,
                      img->samples);
        stop_loudly(buf, 0);
    }
    const uint32_t full_mips =
        img->xg_desc.mip_levels ? uint32_t(img->xg_desc.mip_levels) : (img->first_mip + img->mips);
    if (full_mips == 0u || img->first_mip >= full_mips || img->first_mip + img->mips > full_mips)
        stop_loudly("re-tile readback: invalid first_mip / mip count", 0);
    ensure_detiler();
    RetileReadback r;
    r.desc = img->xg_desc;
    DetileSource src{};
    src.desc = img->xg_desc;
    src.first_mip = img->first_mip;
    if (full_mips <= 32u) {
        const uint32_t end_mip = img->first_mip + img->mips;
        const uint32_t hi = (end_mip < 32u) ? ((1u << end_mip) - 1u) : ~0u;
        const uint32_t lo = (img->first_mip == 0u) ? 0u : ((1u << img->first_mip) - 1u);
        src.mip_mask = mip_mask & (hi & ~lo);
    } else {
        src.mip_mask = mip_mask;
    }
    r.outputs = detiler_.plan({&src, 1}).outputs;
    uint64_t total = 0;
    for (DetileOutput& o : r.outputs) {
        o.offset = total;
        o.row_pitch = o.width * o.bytes_per_element;
        total += (static_cast<uint64_t>(o.row_pitch) * o.height * o.depth + 15) & ~15ull;
    }
    if (total == 0)
        return r;
    if (!detiler_.make_buffer(total, true, r.staging, /*host_cached=*/true))
        stop_loudly("re-tile: out of memory for a texture's read-back", 0);
    // Precompute allocation size, reusable XGTextureAddressComputer, and direct linear subresource copy descriptors
    // ONCE per RetileReadback so steady-state pre-fence completions avoid per-retire build_texture_layout + heap churn.
    r.alloc_bytes = compute_resource_allocation_info(r.desc).size_in_bytes;
    const uint32_t full_mask = (full_mips < 32u) ? ((1u << full_mips) - 1u) : ~0u;
    r.covers_all_subresources =
        (img->first_mip == 0u && img->mips == full_mips && (src.mip_mask & full_mask) == full_mask);
    r.xg_computer = make_cached_xg_computer(r.desc);
    if (r.xg_computer) {
        auto* vt = *static_cast<void* const* const*>(r.xg_computer.get());
        using GetLayout = int32_t(GFX_MS_ABI*)(void*, XgResourceLayout*);
        XgResourceLayout layout{};
        if (reinterpret_cast<GetLayout>(vt[2])(r.xg_computer.get(), &layout) == kS_OK) {
            const auto& plane = layout.plane[0];
            const bool is_3d = (r.desc.dimension == 4u);
            const uint32_t bpe = plane.bytes_per_element;
            if (bpe > 0u && full_mips > 0u && full_mips <= 15u && plane.mip_layout[0].swizzle_mode == 0u) {
                bool all_linear_ok = true;
                std::vector<RetileReadback::LinearSubresCopy> copies;
                copies.reserve(r.outputs.size());
                for (const DetileOutput& o : r.outputs) {
                    const uint32_t slice = is_3d ? 0u : (o.subresource / full_mips);
                    const uint32_t mip = is_3d ? o.subresource : (o.subresource % full_mips);
                    if (mip >= full_mips) {
                        all_linear_ok = false;
                        break;
                    }
                    const XgMipLayout& ml = plane.mip_layout[mip];
                    if (ml.swizzle_mode != 0u || ml.pitch_bytes == 0u) {
                        all_linear_ok = false;
                        break;
                    }
                    const uint32_t src_row_pitch = o.row_pitch;
                    const uint32_t src_slice_pitch = o.row_pitch * o.height;
                    uint32_t w_elem = ml.width_elements;
                    uint32_t h_elem = ml.height_elements;
                    if (src_row_pitch > 0u) {
                        w_elem = std::min(w_elem, src_row_pitch / bpe);
                        if (src_slice_pitch > 0u)
                            h_elem = std::min(h_elem, src_slice_pitch / src_row_pitch);
                    }
                    const uint32_t row_bytes = w_elem * bpe;
                    const uint32_t z_count = is_3d ? std::min(ml.depth_or_slices, o.depth) : 1u;
                    const uint64_t dst_off = static_cast<uint64_t>(slice) * plane.array_slice_stride + ml.offset_bytes;
                    const uint64_t dst_slice_pitch = is_3d ? plane.array_slice_stride : 0ull;
                    const uint64_t max_src_end = o.offset + static_cast<uint64_t>(src_slice_pitch) * z_count;
                    const uint64_t max_dst_end =
                        (z_count > 0u && h_elem > 0u)
                            ? (dst_off + static_cast<uint64_t>(z_count - 1u) * dst_slice_pitch +
                               static_cast<uint64_t>(h_elem - 1u) * ml.pitch_bytes + row_bytes)
                            : dst_off;
                    if (max_src_end > total || max_dst_end > r.alloc_bytes) {
                        all_linear_ok = false;
                        break;
                    }
                    copies.push_back({o.offset, dst_off, src_row_pitch, ml.pitch_bytes, row_bytes, h_elem, z_count,
                                      static_cast<uint64_t>(src_slice_pitch), dst_slice_pitch});
                }
                if (all_linear_ok) {
                    r.is_linear_layout = true;
                    r.linear_copies = std::move(copies);
                }
            }
        }
    }
    return r;
}

void VkDeviceContext::record_retile_copy(Image* img, const RetileReadback& r, VkCommandBuffer cmd) {
    if (r.outputs.empty() || r.staging.buffer == VK_NULL_HANDLE)
        return;
    if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
        char buf[280];
        std::snprintf(buf, sizeof buf,
                      "re-tile copy out of a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): raw bpe "
                      "conversion is not built",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
        stop_loudly_reason("gfx", "standin_retile_readback", buf, 0);
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(r.outputs.size());
    for (const DetileOutput& o : r.outputs) {
        VkBufferImageCopy c{};
        c.bufferOffset = o.offset;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, o.mip, o.layer, 1};
        c.imageExtent = {std::max(1u, img->width >> o.mip), std::max(1u, img->height >> o.mip),
                         img->type == VK_IMAGE_TYPE_3D ? std::max(1u, img->depth >> o.mip) : 1u};
        regions.push_back(c);
    }
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,   nullptr,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COPY_BIT,         VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep); // what wrote the image first
    vkCmdCopyImageToBuffer(cmd, img->image, VK_IMAGE_LAYOUT_GENERAL, r.staging.buffer, uint32_t(regions.size()),
                           regions.data());
    mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
          VK_PIPELINE_STAGE_2_COPY_BIT,       VK_ACCESS_2_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_2_HOST_BIT,       VK_ACCESS_2_HOST_READ_BIT};
    vkCmdPipelineBarrier2(cmd, &dep);
}

RetileReadback VkDeviceContext::record_retile_readback(Image* img, VkCommandBuffer cmd, uint32_t mip_mask) {
    RetileReadback r = prepare_retile_readback(img, mip_mask);
    record_retile_copy(img, r, cmd);
    return r;
}

void VkDeviceContext::finish_retile_into(const RetileReadback& r, uint64_t dst_va, uint64_t dst_bytes,
                                         std::vector<uint8_t>* written, bool host_write_bracket, uint64_t src_offset) {
    if (!dst_va || !dst_bytes)
        return;
    const uint64_t alloc_bytes = r.alloc_bytes ? r.alloc_bytes : compute_resource_allocation_info(r.desc).size_in_bytes;
    if (src_offset >= alloc_bytes)
        return;
    const uint64_t copy_bytes = std::min(dst_bytes, alloc_bytes - src_offset);
    auto* dst = reinterpret_cast<void*>(dst_va);
    const bool bracket = host_write_bracket && needs_host_write_bracket(dst_va);
    const uint64_t tok = bracket ? gpu_memory_.host_write_begin(dst_va, copy_bytes) : 0;
    // Linear fast path: copy directly from host-cached staging into `dst` without XG COM vtable dispatch or layout
    // rebuilds (collapses contiguous packed rows into a single memcpy).
    if (r.is_linear_layout && !r.linear_copies.empty() && r.staging.map != nullptr && src_offset == 0 &&
        dst_bytes >= alloc_bytes) {
        copy_linear_retile(r, static_cast<uint8_t*>(dst));
        if (written)
            written->assign(static_cast<const uint8_t*>(dst), static_cast<const uint8_t*>(dst) + copy_bytes);
        if (bracket)
            gpu_memory_.host_write_end(tok, true);
        return;
    }

    auto stop_copy_into = [&](int32_t hr, uint32_t subresource, std::shared_ptr<void>* owned) {
        if (bracket)
            gpu_memory_.host_write_end(tok, false);
        if (owned)
            owned->reset();
        char buf[224];
        std::snprintf(buf, sizeof buf,
                      "re-tile: XG CopyIntoSubresource failed (hr=0x%08x) for texture at 0x%llx (DXGI %u, "
                      "subresource %u)",
                      static_cast<uint32_t>(hr), static_cast<unsigned long long>(dst_va), r.desc.format, subresource);
        stop_loudly(buf, 0);
    };
    if (src_offset == 0 && dst_bytes >= alloc_bytes) {
        std::shared_ptr<void> owned_comp = r.xg_computer;
        if (!owned_comp) {
            owned_comp = make_cached_xg_computer(r.desc);
            if (!owned_comp) {
                if (bracket)
                    gpu_memory_.host_write_end(tok, false);
                stop_loudly("re-tile: XGCreateTextureComputer refused the texture", 0);
            }
        }
        void* const comp = owned_comp.get();
        auto* vt = *static_cast<void* const* const*>(comp);
        using CopyInto = int32_t(GFX_MS_ABI*)(void*, void*, uint32_t, uint32_t, const void*, uint32_t, uint32_t);
        for (const DetileOutput& o : r.outputs) {
            const int32_t hr = reinterpret_cast<CopyInto>(vt[8])(comp, dst, 0, o.subresource,
                                                                 static_cast<const uint8_t*>(r.staging.map) + o.offset,
                                                                 o.row_pitch, o.row_pitch * o.height);
            if (hr != kS_OK)
                stop_copy_into(hr, o.subresource, &owned_comp);
        }
    } else if (!r.outputs.empty()) {
        // Partial sub-range retile (`src_offset != 0` or `dst_bytes < alloc_bytes`): tile directly into
        // `[dst, dst + copy_bytes)` using `xg_subresource_addressing`, skipping disjoint subresources in O(1) and
        // avoiding a full-resource `std::vector<uint8_t>(alloc_bytes)` allocation and double-copy.
        std::vector<XgSubresourceAddressing> subs;
        xg_subresource_addressing(r.desc, subs);
        const std::vector<uint32_t>& luts = xg_swizzle_luts();
        const uint64_t range_end = src_offset + copy_bytes;
        auto* dst_u8 = static_cast<uint8_t*>(dst);
        for (const DetileOutput& o : r.outputs) {
            if (!r.staging.map)
                stop_copy_into(kE_POINTER, o.subresource, nullptr);
            if (o.subresource >= subs.size())
                stop_copy_into(kE_INVALIDARG, o.subresource, nullptr);
            const XgSubresourceAddressing& a = subs[o.subresource];
            const auto [rel_lo, rel_hi] = xg_subresource_read_bounds(a, luts);
            if (rel_lo >= rel_hi || a.base + rel_hi <= src_offset || a.base + rel_lo >= range_end)
                continue;
            const uint32_t bpe = a.bytes_per_element;
            if (bpe == 0u)
                continue;
            uint32_t w_elem = a.width_elements;
            uint32_t h_elem = a.height_elements;
            const uint32_t lin_row_pitch = o.row_pitch;
            const uint32_t lin_slice_pitch = o.row_pitch * o.height;
            if (lin_row_pitch > 0u) {
                w_elem = std::min(w_elem, lin_row_pitch / bpe);
                if (lin_slice_pitch > 0u)
                    h_elem = std::min(h_elem, lin_slice_pitch / lin_row_pitch);
            }
            const auto* lin_base = static_cast<const uint8_t*>(r.staging.map) + o.offset;
            if (a.linear) {
                const uint64_t row_bytes = uint64_t(w_elem) * bpe;
                for (uint32_t z = 0; z < a.depth; ++z) {
                    const uint64_t z_base = a.base + uint64_t(z) * a.z_stride;
                    const uint8_t* src_slice = lin_base + uint64_t(z) * lin_slice_pitch;
                    for (uint32_t y = 0; y < h_elem; ++y) {
                        const uint64_t row_lo = z_base + uint64_t(y) * a.row_pitch;
                        const uint64_t row_hi = row_lo + row_bytes;
                        if (row_hi <= src_offset || row_lo >= range_end)
                            continue;
                        const uint64_t lo = std::max(row_lo, src_offset);
                        const uint64_t hi = std::min(row_hi, range_end);
                        const uint8_t* src_row = src_slice + uint64_t(y) * lin_row_pitch;
                        std::memcpy(dst_u8 + (lo - src_offset), src_row + (lo - row_lo), static_cast<size_t>(hi - lo));
                    }
                }
            } else {
                const uint32_t tw_mask = (1u << a.log2_tile_w) - 1u;
                const uint32_t th_mask = (1u << a.log2_tile_h) - 1u;
                const uint32_t td_mask = (1u << a.log2_tile_d) - 1u;
                const uint64_t tile_row_stride = uint64_t(a.tiles_x) * a.tile_bytes;
                for (uint32_t z = 0; z < a.depth; ++z) {
                    const uint64_t z_off =
                        a.base + uint64_t(z >> a.log2_tile_d) * a.z_stride + luts[a.lut_z + (z & td_mask) + a.origin_z];
                    const uint8_t* src_slice = lin_base + uint64_t(z) * lin_slice_pitch;
                    for (uint32_t y = 0; y < h_elem; ++y) {
                        const uint64_t y_off = z_off + uint64_t(y >> a.log2_tile_h) * tile_row_stride +
                                               luts[a.lut_y + (y & th_mask) + a.origin_y];
                        const uint8_t* src_row = src_slice + uint64_t(y) * lin_row_pitch;
                        for (uint32_t x = 0; x < w_elem; ++x) {
                            const uint64_t byte_off = y_off + uint64_t(x >> a.log2_tile_w) * a.tile_bytes +
                                                      luts[a.lut_x + (x & tw_mask) + a.origin_x];
                            if (byte_off >= src_offset && byte_off + bpe <= range_end) {
                                std::memcpy(dst_u8 + (byte_off - src_offset), src_row + uint64_t(x) * bpe, bpe);
                            } else if (byte_off < range_end && byte_off + bpe > src_offset) {
                                const uint64_t lo = std::max(byte_off, src_offset);
                                const uint64_t hi = std::min(byte_off + bpe, range_end);
                                std::memcpy(dst_u8 + (lo - src_offset), src_row + uint64_t(x) * bpe + (lo - byte_off),
                                            static_cast<size_t>(hi - lo));
                            }
                        }
                    }
                }
            }
        }
    }
    if (written) // the bytes as they now stand in the game's memory
        written->assign(static_cast<const uint8_t*>(dst), static_cast<const uint8_t*>(dst) + copy_bytes);
    if (bracket)
        gpu_memory_.host_write_end(tok, true);
}

void VkDeviceContext::release_retile(RetileReadback& r) {
    detiler_.release(r.staging);
    r.outputs.clear();
    r.linear_copies.clear();
    r.xg_computer.reset();
    r.alloc_bytes = 0;
    r.covers_all_subresources = false;
    r.is_linear_layout = false;
}

void VkDeviceContext::finish_retile(RetileReadback& r, void* dst) {
    finish_retile_into(r, reinterpret_cast<uint64_t>(dst), compute_resource_allocation_info(r.desc).size_in_bytes);
    release_retile(r);
}

// The read-backs of the mapped textures a submission uses, in one command buffer after its lists. Each is finished
// into a slot-owned private buffer outside cpu_read_.mutex when the submission has completed, then briefly verified
// and published under cpu_read_.mutex strictly before the submission's fences are published.
VkCommandBuffer VkDeviceContext::record_cpu_reads_tail_locked(uint32_t vk_q, uint64_t vk_serial,
                                                              const std::vector<Image*>& images, Retire& entry) {
    struct CpuReadOp {
        std::shared_ptr<CpuRead> read;
        std::shared_ptr<Image> retained_image;
        CpuRead::Slot* slot = nullptr;
        uint64_t slot_gen = 0;
        uint64_t submit_seq = 0;
    };
    struct NeedSlot {
        std::shared_ptr<CpuRead> read;
        std::shared_ptr<Image> retained_image;
    };
    std::vector<CpuReadOp> ops;
    std::vector<NeedSlot> need_slots;
    {
        std::lock_guard<std::mutex> cl(cpu_read_.mutex);
        for (Image* img : images)
            for (auto& c : cpu_read_.entries)
                if (c->image == img && !c->dead) {
                    CpuRead::Slot* slot = nullptr;
                    for (auto& s : c->slots)
                        if (!s->busy) {
                            slot = s.get();
                            break;
                        }
                    img->retain();
                    std::shared_ptr<Image> keep(img, [](Image* p) { p->release(); });
                    if (slot) {
                        slot->busy = true;
                        const uint64_t gen = ++slot->gen;
                        const uint64_t seq = ++c->next_submit_seq;
                        slot->submit_seq = seq;
                        ops.push_back({c, std::move(keep), slot, gen, seq});
                    } else {
                        need_slots.push_back({c, std::move(keep)});
                    }
                    break;
                }
    }
    if (!need_slots.empty()) {
        std::vector<std::unique_ptr<CpuRead::Slot>> built;
        built.reserve(need_slots.size());
        for (auto& ns : need_slots) {
            auto s = std::make_unique<CpuRead::Slot>();
            s->rb = prepare_retile_readback(ns.retained_image.get());
            built.push_back(std::move(s));
        }
        std::vector<std::unique_ptr<CpuRead::Slot>> discard;
        {
            std::lock_guard<std::mutex> cl(cpu_read_.mutex);
            for (size_t i = 0; i < need_slots.size(); ++i) {
                auto& c = need_slots[i].read;
                auto& keep = need_slots[i].retained_image;
                if (!c->dead && c->image == keep.get()) {
                    c->slots.push_back(std::move(built[i]));
                    CpuRead::Slot* slot = c->slots.back().get();
                    slot->busy = true;
                    slot->gen = 1;
                    const uint64_t seq = ++c->next_submit_seq;
                    slot->submit_seq = seq;
                    ops.push_back({c, std::move(keep), slot, slot->gen, seq});
                } else {
                    discard.push_back(std::move(built[i]));
                }
            }
        }
        for (auto& s : discard)
            release_retile(s->rb);
        need_slots.clear();
    }
    if (ops.empty())
        return VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    for (auto& t : cpu_read_.tails)
        if (t.serial <= q_completed_[t.queue].load(std::memory_order_acquire)) {
            vkResetCommandBuffer(t.cmd, 0);
            t.queue = vk_q;
            t.serial = vk_serial;
            cmd = t.cmd;
            break;
        }
    if (!cmd) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = submit_bufs_.submit_pool;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &ai, &cmd) != VK_SUCCESS)
            stop_loudly("submit_worker: vkAllocateCommandBuffers failed for a read-back", 0);
        cpu_read_.tails.push_back({cmd, vk_q, vk_serial});
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    for (auto& op : ops)
        record_retile_copy(op.retained_image.get(), op.slot->rb, cmd);
    vkEndCommandBuffer(cmd);
    entry.pre_fence_callbacks.push_back([this, ops = std::move(ops)]() mutable {
        uint64_t completed = 0;
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> hl(test_seams_.detile_hook_mutex);
            hook = test_seams_.cpu_read_retile_hook;
        }
        for (auto& op : ops) {
            bool do_retile = false;
            std::vector<std::unique_ptr<CpuRead::Slot>> dead_slots;
            {
                std::lock_guard<std::mutex> cl(cpu_read_.mutex);
                if (!op.read->dead && op.read->image == op.retained_image.get() && op.slot->gen == op.slot_gen &&
                    !device_lost_.load(std::memory_order_acquire)) {
                    // Direct single-copy linear fast path: for unmapped HostHeap direct-VA linear textures, copy
                    // straight from host-cached `r.staging.map` into `op.read->va` (eliminates `slot->output`
                    // zero-fill/double-copy while respecting `cpu_owns`, `active_maps`, `staging_promote_on_map`, and
                    // test hooks).
                    const bool can_direct_linear =
                        !hook && op.slot->rb.is_linear_layout && !op.slot->rb.linear_copies.empty() &&
                        op.slot->rb.covers_all_subresources && op.slot->rb.staging.map != nullptr &&
                        op.read->host_heap_direct && !op.read->staging_promote_on_map && op.read->write_to_guest_va &&
                        op.read->va && op.read->active_maps == 0 && op.read->bytes >= op.slot->rb.alloc_bytes;
                    if (can_direct_linear) {
                        if (op.submit_seq >= op.read->published_seq) {
                            const bool cpu_owns = op.read->image->cpu_write_gen.load(std::memory_order_acquire) >
                                                  op.read->image->cpu_upload_done_gen.load(std::memory_order_acquire);
                            if (cpu_owns) {
                                op.read->newest_valid = false;
                            } else {
                                copy_linear_retile(op.slot->rb, reinterpret_cast<uint8_t*>(op.read->va));
                                op.read->image->direct_host_heap_published.store(true, std::memory_order_release);
                            }
                            op.read->published_seq = op.submit_seq;
                        }
                        ++completed;
                        op.slot->busy = false;
                    } else {
                        if (op.read->host_heap_direct) {
                            if (op.slot->output.size() != op.read->bytes)
                                op.slot->output.assign(op.read->bytes, 0);
                        } else if (!op.slot->rb.covers_all_subresources || op.slot->output.size() != op.read->bytes ||
                                   op.read->bytes != op.slot->rb.alloc_bytes) {
                            // Snapshot baseline bytes into slot-owned private output so bytes outside the copied
                            // subresource stay identical to handed without holding cpu_read_.mutex during XG retile.
                            // When `covers_all_subresources` and `slot->output` is already warm at `bytes`, reuse it
                            // directly without redundant full-texture memcpy under `cpu_read_.mutex`.
                            op.slot->output.assign(op.read->handed.begin(), op.read->handed.end());
                        }
                        do_retile = true;
                    }
                } else {
                    op.slot->busy = false;
                    if (op.read->dead)
                        detach_dead_cpu_read_slots_locked(*op.read, dead_slots);
                }
            }
            if (do_retile) {
                if (hook)
                    hook();
                // `op.slot->output` is a private host heap vector, never guest GPU memory: skip `classification_of`.
                finish_retile_into(op.slot->rb, reinterpret_cast<uint64_t>(op.slot->output.data()), op.read->bytes,
                                   nullptr, /*host_write_bracket=*/false);
                {
                    std::lock_guard<std::mutex> cl(cpu_read_.mutex);
                    if (!op.read->dead && op.read->image == op.retained_image.get() && op.slot->gen == op.slot_gen &&
                        !device_lost_.load(std::memory_order_acquire)) {
                        if (op.submit_seq >= op.read->published_seq) {
                            const bool cpu_owns = op.read->image->cpu_write_gen.load(std::memory_order_acquire) >
                                                  op.read->image->cpu_upload_done_gen.load(std::memory_order_acquire);
                            if (op.read->host_heap_direct && cpu_owns) {
                                // Uncommitted CPU writes live in `va` waiting for fixup (`refresh_guest_image_locked`)
                                // to capture them: never let a GPU readback overwrite `va` or stage a stale snapshot.
                                op.read->newest_valid = false;
                            } else if (op.read->staging_promote_on_map ||
                                       (op.read->host_heap_direct && op.read->active_maps > 0)) {
                                // Keep any actively mapped HostHeap CPU snapshot intact: staging promotes on next Map,
                                // and direct-VA RT/UAV promotes once the last active Map closes.
                                op.read->newest.swap(op.slot->output);
                                op.read->newest_valid = true;
                                op.read->image->direct_host_heap_published.store(true, std::memory_order_release);
                            } else {
                                if (op.read->write_to_guest_va && op.read->va &&
                                    op.slot->output.size() >= op.read->bytes) {
                                    cpu_read_.readback_publish_seq.fetch_add(1u, std::memory_order_acq_rel);
                                    std::memcpy(reinterpret_cast<void*>(op.read->va), op.slot->output.data(),
                                                op.read->bytes);
                                    cpu_read_.readback_publish_seq.fetch_add(1u, std::memory_order_release);
                                }
                                if (op.read->host_heap_direct) {
                                    op.read->image->direct_host_heap_published.store(true, std::memory_order_release);
                                } else {
                                    op.read->newest.swap(op.slot->output);
                                    op.read->newest_valid = true;
                                }
                            }
                            op.read->published_seq = op.submit_seq;
                        }
                        ++completed;
                    }
                    op.slot->busy = false;
                    if (op.read->dead)
                        detach_dead_cpu_read_slots_locked(*op.read, dead_slots);
                }
            }
            for (auto& ds : dead_slots)
                release_retile(ds->rb);
        }
        if (completed) {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            stats_.retile_readbacks += completed;
        }
        ops.clear();
    });
    return cmd;
}

} // namespace host::gfx
